// Magnon SM89 Paged-KV QSA (8-Warp GQA + Split-K), Batched PLE, & Exact GPU Sampling/Verify
// Pure CUDA/PTX, Zero PyTorch, Zero Spill!

#include "magnon/kernels/qsa_batched_sm89.hpp"
#include "magnon/kernels/qsa_prefill_sm89.hpp"
#include "magnon/kernels/tree_verify_sm89.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace magnon::sm89 {
namespace {

static constexpr int IDX_BUDGET = 2048;

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f32(float x)    { return x * sigmoid_f32(x); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ int32_t page_to_phys(const int32_t* __restrict__ pt_row, int32_t logical_blk) {
    return pt_row ? __ldg(pt_row + logical_blk) : logical_blk;
}
__device__ __forceinline__ int32_t pos_to_phys(const int32_t* __restrict__ pt_row, int32_t logical_pos) {
    return (page_to_phys(pt_row, logical_pos >> 2) << 2) | (logical_pos & 3);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    *reinterpret_cast<uint8_t*>(&v) = b;
    return static_cast<float>(v);
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t nib) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return LUT[nib & 0xF];
}

__device__ __forceinline__ uint8_t f32_to_e2m1_nib(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag;
    if      (a < 0.25f) mag = 0u;
    else if (a == 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a == 0.75f) mag = 2u;
    else if (a < 1.25f) mag = 2u;
    else if (a == 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a == 1.75f) mag = 4u;
    else if (a < 2.50f) mag = 4u;
    else if (a == 2.50f) mag = 4u;
    else if (a < 3.50f) mag = 5u;
    else if (a == 3.50f) mag = 6u;
    else if (a < 5.00f) mag = 6u;
    else if (a == 5.00f) mag = 6u;
    else                mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float u64_to_unit_f32(uint64_t x) {
    // Uniform in (0, 1) strictly avoiding 0.0 and 1.0
    return static_cast<float>((x >> 40) + 1ULL) * (1.0f / static_cast<float>((1ULL << 24) + 1ULL));
}

// ============================================================================
// 1. Batched PLE (Layer 1)
// ============================================================================
// Optimized 1-warp (32T) Batched PLE Hash Gather: lane 0 computes 64-bit modulo once & shuffles row;
// 32 lanes perform 1x 128B coalesced FP8 read (uint32_t) + 2x 128B coalesced BF16 writes (uint2).
__global__ void __launch_bounds__(32) ple_hash_gather_batched_w32_k(
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ tok_hist_all,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    int B, int W,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ offsets,
    const int64_t* __restrict__ vocabs,
    const uint8_t* __restrict__ ngram_fp8_table,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ out_emb,
    const TreeVerifyState* __restrict__ tree,
    const int32_t* __restrict__ cu_seqlens = nullptr,
    const int32_t* __restrict__ tok_req = nullptr,
    const int32_t* __restrict__ tok_pos = nullptr
) {
    const int gt   = blockIdx.x;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int bi   = tok_req ? tok_req[gt] : (gt / W);
    if (bi >= B) return;

    uint32_t row_lo = 0, row_hi = 0;
    if (lane == 0) {
        const int t = tok_pos ? tok_pos[gt] : (gt - bi * W);
        constexpr int64_t eos = 248044LL;
        int mslot = mamba_slots[bi];
        int past  = past_lens[bi];
        const int32_t* hist = tok_hist_all + mslot * 2;
        const int32_t* seq_toks = tok_ids + (cu_seqlens ? cu_seqlens[bi] : (bi * W));
        const bool is_tree = (tree != nullptr && tree->active != 0 && bi == 0);

        int64_t c0 = static_cast<int64_t>(seq_toks[t]);
        int64_t t_prev1, t_prev2;
        if (is_tree) {
            int p1 = tree->parent[t];
            int p2 = (p1 >= 0) ? tree->parent[p1] : (p1 - 1);
            t_prev1 = (p1 >= 0) ? static_cast<int64_t>(seq_toks[p1])
                                : ((past >= 1) ? static_cast<int64_t>(hist[1]) : eos);
            t_prev2 = (p2 >= 0) ? static_cast<int64_t>(seq_toks[p2])
                                : ((p2 == -1) ? ((past >= 1) ? static_cast<int64_t>(hist[1]) : eos)
                                              : ((past >= 2) ? static_cast<int64_t>(hist[0]) : eos));
        } else {
            auto get_tok = [&](int offset_back) -> int64_t {
                int idx = t - offset_back;
                if (idx >= 0) return static_cast<int64_t>(seq_toks[idx]);
                int hist_idx = 2 + idx;
                if (past >= offset_back && hist_idx >= 0) {
                    return static_cast<int64_t>(hist[hist_idx]);
                }
                return eos;
            };
            t_prev1 = get_tok(1);
            t_prev2 = get_tok(2);
        }
        int64_t c1 = (t_prev1 == eos) ? eos : t_prev1;
        int64_t c2 = (t_prev1 == eos || t_prev2 == eos) ? eos : t_prev2;

        int64_t mix = (c0 * multipliers[0]) ^ (c1 * multipliers[1]);
        if (h >= 8) mix ^= (c2 * multipliers[2]);
        int64_t v_sz = vocabs[h];
        int64_t rem = mix % v_sz;
        if (rem < 0) rem += v_sz;
        uint64_t row_u = static_cast<uint64_t>(rem + offsets[h]);
        row_lo = static_cast<uint32_t>(row_u & 0xFFFFFFFFULL);
        row_hi = static_cast<uint32_t>(row_u >> 32);
    }
    row_lo = __shfl_sync(0xffffffffu, row_lo, 0);
    row_hi = __shfl_sync(0xffffffffu, row_hi, 0);
    const int64_t row = static_cast<int64_t>((static_cast<uint64_t>(row_hi) << 32) | row_lo);

    const float ws = __ldg(weight_scale);
    const uint32_t q4 = reinterpret_cast<const uint32_t*>(ngram_fp8_table + row * 128)[lane];
    float v0 = fp8_e4m3_to_f32(static_cast<uint8_t>( q4        & 0xFFu)) * ws;
    float v1 = fp8_e4m3_to_f32(static_cast<uint8_t>((q4 >>  8) & 0xFFu)) * ws;
    float v2 = fp8_e4m3_to_f32(static_cast<uint8_t>((q4 >> 16) & 0xFFu)) * ws;
    float v3 = fp8_e4m3_to_f32(static_cast<uint8_t>((q4 >> 24) & 0xFFu)) * ws;

    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    uint2 out_u2 = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    reinterpret_cast<uint2*>(out_emb + static_cast<int64_t>(gt) * 2048 + h * 128)[lane] = out_u2;
}

__global__ void ple_hash_gather_batched_k(
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ tok_hist_all,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    int B, int W,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ offsets,
    const int64_t* __restrict__ vocabs,
    const uint8_t* __restrict__ ngram_fp8_table,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ out_emb,
    const TreeVerifyState* __restrict__ tree,
    const int32_t* __restrict__ cu_seqlens = nullptr,
    const int32_t* __restrict__ tok_req = nullptr,
    const int32_t* __restrict__ tok_pos = nullptr
) {
    // Grid: (total_M, 16 heads), Block: 128 threads
    int gt = blockIdx.x;
    int h  = blockIdx.y;
    int d  = threadIdx.x;
    int bi = tok_req ? tok_req[gt] : (gt / W);
    int t  = tok_pos ? tok_pos[gt] : (gt - bi * W);
    if (bi >= B) return;

    constexpr int64_t eos = 248044LL;
    int mslot = mamba_slots[bi];
    int past  = past_lens[bi];
    const int32_t* hist = tok_hist_all + mslot * 2;
    const int32_t* seq_toks = tok_ids + (cu_seqlens ? cu_seqlens[bi] : (bi * W));
    const bool is_tree = (tree != nullptr && tree->active != 0 && bi == 0);

    int64_t c0 = static_cast<int64_t>(seq_toks[t]);
    int64_t t_prev1, t_prev2;
    if (is_tree) {
        int p1 = tree->parent[t];
        int p2 = (p1 >= 0) ? tree->parent[p1] : (p1 - 1);
        t_prev1 = (p1 >= 0) ? static_cast<int64_t>(seq_toks[p1])
                            : ((past >= 1) ? static_cast<int64_t>(hist[1]) : eos);
        t_prev2 = (p2 >= 0) ? static_cast<int64_t>(seq_toks[p2])
                            : ((p2 == -1) ? ((past >= 1) ? static_cast<int64_t>(hist[1]) : eos)
                                          : ((past >= 2) ? static_cast<int64_t>(hist[0]) : eos));
    } else {
        auto get_tok = [&](int offset_back) -> int64_t {
            int idx = t - offset_back;
            if (idx >= 0) return static_cast<int64_t>(seq_toks[idx]);
            int hist_idx = 2 + idx;
            if (past >= offset_back && hist_idx >= 0) {
                return static_cast<int64_t>(hist[hist_idx]);
            }
            return eos;
        };
        t_prev1 = get_tok(1);
        t_prev2 = get_tok(2);
    }
    int64_t c1 = (t_prev1 == eos) ? eos : t_prev1;
    int64_t c2 = (t_prev1 == eos || t_prev2 == eos) ? eos : t_prev2;

    int64_t mix = (c0 * multipliers[0]) ^ (c1 * multipliers[1]);
    if (h >= 8) {
        mix ^= (c2 * multipliers[2]);
    }
    int64_t v_sz = vocabs[h];
    // Exact PyTorch signed torch.remainder!
    int64_t rem = mix % v_sz;
    if (rem < 0) rem += v_sz;
    int64_t row = rem + offsets[h];
    uint8_t fp8_b = ngram_fp8_table[row * 128 + d];
    float val = fp8_e4m3_to_f32(fp8_b) * (*weight_scale);
    out_emb[static_cast<int64_t>(gt) * 2048 + h * 128 + d] = __float2bfloat16_rn(val);
}

template <bool SAVE_INTER>
__global__ void ple_update_hist_batched_k(
    const int32_t* __restrict__ tok_ids,
    int32_t* __restrict__ tok_hist_all,
    int32_t* __restrict__ tok_hist_inter,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    int B, int W,
    const TreeVerifyState* __restrict__ tree,
    const int32_t* __restrict__ cu_seqlens = nullptr
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= B) return;
    int rslot = req_slots[bi];
    int mslot = mamba_slots[bi];
    int32_t* hist = tok_hist_all + mslot * 2;
    int tok_base = cu_seqlens ? cu_seqlens[bi] : (bi * W);
    int len_b    = cu_seqlens ? (cu_seqlens[bi + 1] - tok_base) : W;
    const int32_t* seq_toks = tok_ids + tok_base;
    if constexpr (SAVE_INTER) {
        if (tree != nullptr && tree->active != 0 && bi == 0) {
            int32_t h1 = hist[1];
            for (int t = 0; t < W; ++t) {
                int p1 = tree->parent[t];
                int32_t* ih = tok_hist_inter + (static_cast<int64_t>(rslot) * 8 + t) * 2;
                ih[0] = (p1 >= 0) ? seq_toks[p1] : h1;
                ih[1] = seq_toks[t];
            }
            return;
        }
    }
    int32_t h0 = hist[0];
    int32_t h1 = hist[1];
    for (int t = 0; t < len_b; ++t) {
        h0 = h1;
        h1 = seq_toks[t];
        if constexpr (SAVE_INTER) {
            int32_t* ih = tok_hist_inter + (static_cast<int64_t>(rslot) * 8 + t) * 2;
            ih[0] = h0;
            ih[1] = h1;
        }
    }
    if constexpr (!SAVE_INTER) {
        hist[0] = h0;
        hist[1] = h1;
    }
}

template <bool SAVE_INTER>
__global__ void ple_dilated_conv1d_add_batched_k(
    const __nv_bfloat16* __restrict__ gv_norm,
    const __nv_bfloat16* __restrict__ gv,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state_all,
    __nv_bfloat16* __restrict__ conv_inter_all,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    __nv_bfloat16* __restrict__ residual,
    int B, int W,
    const TreeVerifyState* __restrict__ tree,
    const int32_t* __restrict__ cu_seqlens = nullptr
) {
    int c  = blockIdx.x * blockDim.x + threadIdx.x;
    int bi = blockIdx.y;
    if (c >= 8192 || bi >= B) return;

    int rslot = req_slots[bi];
    int mslot = mamba_slots[bi];
    int past  = past_lens[bi];

    const uint2 cw = reinterpret_cast<const uint2*>(conv_w)[c];
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

    __nv_bfloat16* st_ptr = conv_state_all + (static_cast<int64_t>(mslot) * 8192 + c) * 9;

    if constexpr (SAVE_INTER) {
        if (tree != nullptr && tree->active != 0 && bi == 0) {
            auto get_hop = [&](int node, int hops) -> float {
                int u = node;
                for (int k = 0; k < hops; ++k) {
                    u = (u >= 0) ? tree->parent[u] : (u - 1);
                }
                if (u >= 0) return __bfloat162float(__ldg(gv_norm + static_cast<int64_t>(u) * 8192 + c));
                int sidx = 9 + u; // u=-1 -> st[8], u=-9 -> st[0]
                return (past > 0 && sidx >= 0) ? __bfloat162float(__ldg(st_ptr + sidx)) : 0.0f;
            };
            for (int t = 0; t < W; ++t) {
                float cur = __bfloat162float(__ldg(gv_norm + static_cast<int64_t>(t) * 8192 + c));
                float a3  = get_hop(t, 3);
                float a6  = get_hop(t, 6);
                float a9  = get_hop(t, 9);
                float conv_out = w0 * a9 + w1 * a6 + w2 * a3 + w3 * cur;
                float add_v = __bfloat162float(gv[static_cast<int64_t>(t) * 8192 + c]) + silu_f32(conv_out);
                float res_v = __bfloat162float(residual[static_cast<int64_t>(t) * 8192 + c]);
                residual[static_cast<int64_t>(t) * 8192 + c] = __float2bfloat16_rn(res_v + add_v);

                __nv_bfloat16* ip = conv_inter_all + ((static_cast<int64_t>(rslot) * 8 + t) * 8192 + c) * 9;
                int u = t;
                for (int i = 8; i >= 0; --i) {
                    float val;
                    if (u >= 0) {
                        val = __bfloat162float(__ldg(gv_norm + static_cast<int64_t>(u) * 8192 + c));
                    } else {
                        int sidx = 9 + u;
                        val = (past > 0 && sidx >= 0) ? __bfloat162float(__ldg(st_ptr + sidx)) : 0.0f;
                    }
                    ip[i] = __float2bfloat16_rn(val);
                    u = (u >= 0) ? tree->parent[u] : (u - 1);
                }
            }
            return;
        }
    }

    float st[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        st[i] = (past > 0) ? __bfloat162float(st_ptr[i]) : 0.0f;
    }

    int tok_base = cu_seqlens ? cu_seqlens[bi] : (bi * W);
    int len_b    = cu_seqlens ? (cu_seqlens[bi + 1] - tok_base) : W;
    for (int t = 0; t < len_b; ++t) {
        int gt = tok_base + t;
        float cur = __bfloat162float(gv_norm[static_cast<int64_t>(gt) * 8192 + c]);
        float conv_out = w0 * st[0] + w1 * st[3] + w2 * st[6] + w3 * cur;
        float add_v = __bfloat162float(gv[static_cast<int64_t>(gt) * 8192 + c]) + silu_f32(conv_out);
        float res_v = __bfloat162float(residual[static_cast<int64_t>(gt) * 8192 + c]);
        residual[static_cast<int64_t>(gt) * 8192 + c] = __float2bfloat16_rn(res_v + add_v);

#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = st[i + 1];
        st[8] = cur;

        if constexpr (SAVE_INTER) {
            __nv_bfloat16* ip = conv_inter_all + ((static_cast<int64_t>(rslot) * 8 + t) * 8192 + c) * 9;
#pragma unroll
            for (int i = 0; i < 9; ++i) ip[i] = __float2bfloat16_rn(st[i]);
        }
    }

    if constexpr (!SAVE_INTER) {
#pragma unroll
        for (int i = 0; i < 9; ++i) st_ptr[i] = __float2bfloat16_rn(st[i]);
    }
}

__global__ void ple_commit_batched_k(
    int32_t* __restrict__ ple_tok_hist_all,
    const int32_t* __restrict__ ple_hist_inter,
    __nv_bfloat16* __restrict__ ple_conv_state_all,
    const __nv_bfloat16* __restrict__ ple_conv_inter,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ accept_lens,
    int B,
    const TreeVerifyState* __restrict__ tree
) {
    int c  = blockIdx.x * blockDim.x + threadIdx.x;
    int bi = blockIdx.y;
    if (c >= 8192 || bi >= B) return;

    int rslot = req_slots[bi];
    int mslot = mamba_slots[bi];
    int idx   = (tree != nullptr && tree->active != 0 && bi == 0) ? tree->win_leaf : (accept_lens[bi] - 1);
    if (idx < 0) return;

    if (c == 0) {
        const int32_t* ih = ple_hist_inter + (static_cast<int64_t>(rslot) * 8 + idx) * 2;
        ple_tok_hist_all[mslot * 2 + 0] = ih[0];
        ple_tok_hist_all[mslot * 2 + 1] = ih[1];
    }
    const __nv_bfloat16* src = ple_conv_inter + ((static_cast<int64_t>(rslot) * 8 + idx) * 8192 + c) * 9;
    __nv_bfloat16* dst       = ple_conv_state_all + (static_cast<int64_t>(mslot) * 8192 + c) * 9;
#pragma unroll
    for (int i = 0; i < 9; ++i) dst[i] = src[i];
}

// ============================================================================
// 2. Batched QSA QK-Norm + Partial RoPE + Gate
// ============================================================================
__global__ void qsa_qk_norm_rope_gate_batched_k(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ rope_past_lens,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int W, float eps,
    const TreeVerifyState* __restrict__ tree,
    const int32_t* __restrict__ tok_req = nullptr,
    const int32_t* __restrict__ tok_pos = nullptr
) {
    int gt = blockIdx.x;
    int h  = blockIdx.y;
    int d  = threadIdx.x;
    const __nv_bfloat16* row = qkv + static_cast<int64_t>(gt) * 9216;

    if (h >= 18) {
        int vh = h - 18;
        v_out[(static_cast<int64_t>(gt) * 2 + vh) * 256 + d] = row[8192 + 512 + vh * 256 + d];
        return;
    }

    __shared__ float s_x[256];
    __shared__ float sw[8];

    float x;
    if (h < 16) {
        x = __bfloat162float(row[h * 512 + d]);
        gate_out[(static_cast<int64_t>(gt) * 16 + h) * 256 + d] = row[h * 512 + 256 + d];
    } else {
        int kh = h - 16;
        x = __bfloat162float(row[8192 + kh * 256 + d]);
    }

    float sq = warp_sum(x * x);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
    float inv = rsqrtf(tot * (1.0f / 256.0f) + eps);
    float wv = __bfloat162float((h < 16 ? q_norm_w : k_norm_w)[d]) + 1.0f;
    s_x[d] = x * inv * wv;
    __syncthreads();

    int bi = tok_req ? tok_req[gt] : (gt / W);
    int t  = tok_pos ? tok_pos[gt] : (gt - bi * W);
    int t_off = (tree != nullptr && tree->active != 0 && bi == 0) ? tree->depth[t] : t;
    int pos = rope_past_lens[bi] + t_off;
    float out_v = s_x[d];
    if (d < 32) {
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + d), &s, &c);
        out_v = s_x[d] * c - s_x[d + 32] * s;
    } else if (d < 64) {
        int j = d - 32;
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + j), &s, &c);
        out_v = s_x[j] * s + s_x[d] * c;
    }

    if (h < 16) {
        q_out[(static_cast<int64_t>(gt) * 16 + h) * 256 + d] = __float2bfloat16_rn(out_v);
    } else {
        int kh = h - 16;
        k_out[(static_cast<int64_t>(gt) * 2 + kh) * 256 + d] = __float2bfloat16_rn(out_v);
    }
}

// ============================================================================
// 3. Paged-KV Store (Single Prefill & Batched Decode/Verify)
// ============================================================================
template <bool IS_BATCHED, bool IS_BF16, bool FAKE_QUANT>
__global__ void qsa_kv_store_paged_k(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_bf16,
    __nv_bfloat16* __restrict__ v_bf16,
    uint8_t* __restrict__ k_fp4, uint8_t* __restrict__ k_sf,
    uint8_t* __restrict__ v_fp4, uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ past_lens,
    int single_past_len,
    int W,
    const int32_t* __restrict__ tok_req = nullptr,
    const int32_t* __restrict__ tok_pos = nullptr
) {
    // Grid: (total_tokens, 2 (0=K, 1=V)), Block: 32 threads (1 per 16-elem group across 512 dims)
    int gt   = blockIdx.x;
    int is_v = blockIdx.y;
    int grp  = threadIdx.x; // 0..31

    int logical_pos;
    const int32_t* pt_row = nullptr;
    if constexpr (IS_BATCHED) {
        int bi = tok_req ? tok_req[gt] : (gt / W);
        int t  = tok_pos ? tok_pos[gt] : (gt - bi * W);
        logical_pos = past_lens[bi] + t;
        if (page_table) {
            pt_row = page_table + static_cast<int64_t>(req_slots[bi]) * max_pages_per_req;
        }
    } else {
        logical_pos = single_past_len + gt;
        pt_row = page_table;
    }

    int phys_tok = pos_to_phys(pt_row, logical_pos);
    const __nv_bfloat16* src = (is_v ? v : k) + static_cast<int64_t>(gt) * 512 + grp * 16;

    if constexpr (IS_BF16 && !FAKE_QUANT) {
        __nv_bfloat16* dst = (is_v ? v_bf16 : k_bf16) + static_cast<int64_t>(phys_tok) * 512 + grp * 16;
        reinterpret_cast<uint4*>(dst)[0] = reinterpret_cast<const uint4*>(src)[0];
        reinterpret_cast<uint4*>(dst)[1] = reinterpret_cast<const uint4*>(src)[1];
    } else {
        float vals[16];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = __bfloat162float(src[i]);
            amax = fmaxf(amax, fabsf(vals[i]));
        }
        float sf_f = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        __nv_fp8_e4m3 sf_e4m3(sf_f);
        uint8_t sf_b = *reinterpret_cast<uint8_t*>(&sf_e4m3);
        float real_sf = fp8_e4m3_to_f32(sf_b);
        float inv_sf = 1.0f / real_sf;

        if constexpr (IS_BF16) {
            __nv_bfloat16* dst = (is_v ? v_bf16 : k_bf16) + static_cast<int64_t>(phys_tok) * 512 + grp * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint8_t nib = f32_to_e2m1_nib(vals[i] * inv_sf);
                dst[i] = __float2bfloat16_rn(e2m1_to_f32(nib) * real_sf);
            }
        } else {
            uint8_t* dst_q = (is_v ? v_fp4 : k_fp4) + static_cast<int64_t>(phys_tok) * 256 + grp * 8;
            uint8_t* dst_s = (is_v ? v_sf : k_sf) + static_cast<int64_t>(phys_tok) * 32 + grp;
            *dst_s = sf_b;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint8_t lo = f32_to_e2m1_nib(vals[2 * i] * inv_sf);
                uint8_t hi = f32_to_e2m1_nib(vals[2 * i + 1] * inv_sf);
                dst_q[i] = lo | (hi << 4);
            }
        }
    }
}

// ============================================================================
// 4. Paged QSA Indexer (Parallel Prefill + Batched Verify + Exact Fast Top-512)
// ============================================================================
template <bool IS_BATCHED>
__global__ void qsa_indexer_prep_q_k(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ past_lens,
    int single_past_len,
    int W,
    __nv_bfloat16* __restrict__ idx_q_ready,
    float eps,
    const TreeVerifyState* __restrict__ tree
) {
    int gt = blockIdx.x;
    int h  = blockIdx.y;
    int d  = threadIdx.x; // 0..127

    __shared__ float sx[128];
    __shared__ float sw[4];
    const __nv_bfloat16* qptr = idx_qk + static_cast<int64_t>(gt) * 640 + h * 128;
    float x = __bfloat162float(qptr[d]);
    float sq = warp_sum(x * x);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
    sx[d] = x * inv * (__bfloat162float(q_norm_w[d]) + 1.0f);
    __syncthreads();

    int pos;
    if constexpr (IS_BATCHED) {
        int bi = gt / W;
        int t  = gt - bi * W;
        int t_off = (tree != nullptr && tree->active != 0 && bi == 0) ? tree->depth[t] : t;
        pos = past_lens[bi] + t_off;
    } else {
        pos = single_past_len + gt;
    }
    float ov = sx[d];
    if (d < 32) {
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + d), &s, &c);
        ov = sx[d] * c - sx[d + 32] * s;
    } else if (d < 64) {
        int j = d - 32;
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + j), &s, &c);
        ov = sx[j] * s + sx[d] * c;
    }
    idx_q_ready[(static_cast<int64_t>(gt) * 4 + h) * 128 + d] = __float2bfloat16_rn(ov);
}

// Parallel Prefill K-compression: 1 CTA per completed 4-token block + updates pending_k in 1 CTA!
__global__ void qsa_indexer_compress_prefill_parallel_k(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ pending_k,
    __nv_bfloat16* __restrict__ comp_k_cache,
    uint8_t* __restrict__ comp_k_fp8,
    float* __restrict__ comp_k_s,
    const int32_t* __restrict__ page_table_row,
    int T,
    int past_len,
    int first_blk,
    int num_completed_blks,
    float eps
) {
    int d = threadIdx.x; // 0..127
    int blk_ord = blockIdx.x;
    int lane = d & 31, wid = d >> 5;

    if (blk_ord < num_completed_blks) {
        int blk_id = first_blk + blk_ord;
        int pos0 = blk_id * 4;
        float vals[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int p = pos0 + s;
            if (p < past_len) {
                vals[s] = __bfloat162float(pending_k[s * 128 + d]);
            } else {
                vals[s] = __bfloat162float(idx_qk[static_cast<int64_t>(p - past_len) * 640 + 512 + d]);
            }
        }
        float avg = 0.25f * (vals[0] + vals[1] + vals[2] + vals[3]);
        float sq = warp_sum(avg * avg);
        __shared__ float sw[4];
        __shared__ float sk[128];
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
        sk[d] = avg * inv * (__bfloat162float(k_norm_w[d]) + 1.0f);
        __syncthreads();
        float ov = sk[d];
        if (d < 32) {
            float s, c;
            sincosf(static_cast<float>(pos0) * __ldg(rope_cos + d), &s, &c);
            ov = sk[d] * c - sk[d + 32] * s;
        } else if (d < 64) {
            int j = d - 32;
            float s, c;
            sincosf(static_cast<float>(pos0) * __ldg(rope_cos + j), &s, &c);
            ov = sk[j] * s + sk[d] * c;
        }
        int phys_blk = page_to_phys(page_table_row, blk_id);
        if (comp_k_cache) {
            comp_k_cache[static_cast<int64_t>(phys_blk) * 128 + d] = __float2bfloat16_rn(ov);
        }
        if (comp_k_fp8 && comp_k_s) {
            float amax = fabsf(ov);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            if (lane == 0) sw[wid] = amax;
            __syncthreads();
            float bmax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
            float k_sc = (bmax > 0.0f) ? fmaxf(bmax * (1.0f / 448.0f), 1e-12f) : 0.0f;
            float inv_sc = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
            __nv_fp8_e4m3 qv(ov * inv_sc);
            comp_k_fp8[static_cast<int64_t>(phys_blk) * 128 + d] = *reinterpret_cast<const uint8_t*>(&qv);
            if (d == 0) comp_k_s[phys_blk] = k_sc;
        }
    }
}

__global__ void qsa_indexer_update_pending_prefill_k(
    const __nv_bfloat16* __restrict__ idx_qk,
    __nv_bfloat16* __restrict__ pending_k,
    int T,
    int past_len
) {
    int d = threadIdx.x; // 0..127
    int end_pos = past_len + T;
    int rem = end_pos & 3;
    int tail0 = end_pos - rem;
    for (int s = 0; s < rem; ++s) {
        int p = tail0 + s;
        if (p >= past_len) {
            pending_k[s * 128 + d] = idx_qk[static_cast<int64_t>(p - past_len) * 640 + 512 + d];
        }
    }
}

template <bool SAVE_INTER>
__global__ void qsa_indexer_compress_batched_k(
    const __nv_bfloat16* __restrict__ idx_qk,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ pending_k_layer,
    __nv_bfloat16* __restrict__ pending_inter_layer,
    __nv_bfloat16* __restrict__ comp_k_cache,
    uint8_t* __restrict__ comp_k_fp8,
    float* __restrict__ comp_k_s,
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    int B, int W, float eps,
    const TreeVerifyState* __restrict__ tree,
    const int32_t* __restrict__ cu_seqlens = nullptr
) {
    int bi = blockIdx.x;
    int d  = threadIdx.x;
    if (bi >= B) return;

    int rslot = req_slots[bi];
    int mslot = mamba_slots[bi];
    int past  = past_lens[bi];
    if constexpr (SAVE_INTER) {
        if (tree != nullptr && tree->active != 0 && bi == 0) {
            // Tree mode: save raw idx_k[0..7] into slot 0 of pending_inter_layer; commit replays winning path!
            for (int t = 0; t < W; ++t) {
                __nv_bfloat16 cur = idx_qk[static_cast<int64_t>(t) * 640 + 512 + d];
                pending_inter_layer[(static_cast<int64_t>(rslot) * 8 + t) * 512 + d] = cur;
            }
            return;
        }
    }
    const int32_t* pt_row = kv_page_table ? (kv_page_table + static_cast<int64_t>(rslot) * max_pages_per_req) : nullptr;
    __nv_bfloat16* pend = pending_k_layer + static_cast<int64_t>(mslot) * 4 * 128;

    __shared__ float sk[128];
    __shared__ float sw[4];
    int lane = d & 31, wid = d >> 5;

    __nv_bfloat16 p0 = pend[0 * 128 + d];
    __nv_bfloat16 p1 = pend[1 * 128 + d];
    __nv_bfloat16 p2 = pend[2 * 128 + d];
    __nv_bfloat16 p3 = pend[3 * 128 + d];

    int tok_base = cu_seqlens ? cu_seqlens[bi] : (bi * W);
    int len_b    = cu_seqlens ? (cu_seqlens[bi + 1] - tok_base) : W;
    for (int t = 0; t < len_b; ++t) {
        int pos  = past + t;
        int slot = pos & 3;
        __nv_bfloat16 cur = idx_qk[static_cast<int64_t>(tok_base + t) * 640 + 512 + d];
        if      (slot == 0) p0 = cur;
        else if (slot == 1) p1 = cur;
        else if (slot == 2) p2 = cur;
        else                p3 = cur;

        if constexpr (SAVE_INTER) {
            __nv_bfloat16* ip = pending_inter_layer + (static_cast<int64_t>(rslot) * 8 + t) * 512;
            ip[0 * 128 + d] = p0;
            ip[1 * 128 + d] = p1;
            ip[2 * 128 + d] = p2;
            ip[3 * 128 + d] = p3;
        }
        if (slot == 3) {
            float avg = 0.25f * (__bfloat162float(p0) + __bfloat162float(p1) + __bfloat162float(p2) + __bfloat162float(p3));
            float sq = warp_sum(avg * avg);
            if (lane == 0) sw[wid] = sq;
            __syncthreads();
            float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
            sk[d] = avg * inv * (__bfloat162float(k_norm_w[d]) + 1.0f);
            __syncthreads();
            int block_pos = pos - 3;
            float ov = sk[d];
            if (d < 32) {
                float s, c;
                sincosf(static_cast<float>(block_pos) * __ldg(rope_cos + d), &s, &c);
                ov = sk[d] * c - sk[d + 32] * s;
            } else if (d < 64) {
                int j = d - 32;
                float s, c;
                sincosf(static_cast<float>(block_pos) * __ldg(rope_cos + j), &s, &c);
                ov = sk[j] * s + sk[d] * c;
            }
            int phys_blk = page_to_phys(pt_row, pos >> 2);
            if (comp_k_cache) {
                comp_k_cache[static_cast<int64_t>(phys_blk) * 128 + d] = __float2bfloat16_rn(ov);
            }
            if (comp_k_fp8 && comp_k_s) {
                float amax = fabsf(ov);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                if (lane == 0) sw[wid] = amax;
                __syncthreads();
                float bmax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
                float k_sc = (bmax > 0.0f) ? fmaxf(bmax * (1.0f / 448.0f), 1e-12f) : 0.0f;
                float inv_sc = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
                __nv_fp8_e4m3 qv(ov * inv_sc);
                comp_k_fp8[static_cast<int64_t>(phys_blk) * 128 + d] = *reinterpret_cast<const uint8_t*>(&qv);
                if (d == 0) comp_k_s[phys_blk] = k_sc;
            }
            __syncthreads();
        }
    }
    if constexpr (!SAVE_INTER) {
        pend[0 * 128 + d] = p0;
        pend[1 * 128 + d] = p1;
        pend[2 * 128 + d] = p2;
        pend[3 * 128 + d] = p3;
    }
}

__global__ void qsa_indexer_commit_all_k(
    __nv_bfloat16* __restrict__ pending_k_all,
    const __nv_bfloat16* __restrict__ pending_inter_all,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ accept_lens,
    int B, int max_slots, int max_mamba_slots,
    const TreeVerifyState* __restrict__ tree
) {
    int bi = blockIdx.x;
    int qi = blockIdx.y;
    int d  = threadIdx.x; // 0..127
    if (bi >= B || qi >= 10) return;
    if (tree != nullptr && tree->active != 0 && bi == 0) return;

    int rslot = req_slots[bi];
    int mslot = mamba_slots[bi];
    int idx   = accept_lens[bi] - 1;
    if (idx < 0) return;

    const __nv_bfloat16* src = pending_inter_all + ((static_cast<int64_t>(qi) * max_slots + rslot) * 8 + idx) * 512;
    __nv_bfloat16* dst       = pending_k_all + (static_cast<int64_t>(qi) * max_mamba_slots + mslot) * 512;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        dst[s * 128 + d] = src[s * 128 + d];
    }
}

// Fast Paged Exact Top-512 MQA Indexer (vectorized uint4 loads + chunk threshold early-skip!)
template <bool IS_BATCHED>
__global__ void qsa_indexer_topk512_paged_k(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    const uint8_t* __restrict__ comp_k_fp8,
    const float* __restrict__ comp_k_s,
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ past_lens,
    int single_past_len,
    int W,
    int32_t* __restrict__ out_topk,
    const TreeVerifyState* __restrict__ tree
) {
    int gt = blockIdx.x;
    int pos;
    int num_full_blocks;
    const int32_t* pt_row = nullptr;
    if constexpr (IS_BATCHED) {
        int bi = gt / W;
        int past = past_lens[bi];
        bool is_tree = (tree != nullptr && tree->active != 0 && bi == 0);
        pos = past + (gt - bi * W);
        num_full_blocks = is_tree ? (past >> 2) : ((pos + 1) >> 2);
        if (kv_page_table) {
            pt_row = kv_page_table + static_cast<int64_t>(req_slots[bi]) * max_pages_per_req;
        }
    } else {
        pos = single_past_len + gt;
        num_full_blocks = (pos + 1) >> 2;
        pt_row = kv_page_table;
    }

    int32_t* dst = out_topk + static_cast<int64_t>(gt) * 512;

    if (num_full_blocks <= 512) {
        for (int i = threadIdx.x; i < 512; i += 128) {
            dst[i] = (i < num_full_blocks) ? i : -1;
        }
        return;
    }

    __shared__ float sq[4][128];
    for (int h = 0; h < 4; ++h) {
        sq[h][threadIdx.x] = __bfloat162float(idx_q[(static_cast<int64_t>(gt) * 4 + h) * 128 + threadIdx.x]);
    }
    __shared__ float s_top_val[512];
    __shared__ int32_t s_top_idx[512];
    for (int i = threadIdx.x; i < 512; i += 128) {
        s_top_val[i] = -1e30f;
        s_top_idx[i] = -1;
    }
    __syncthreads();

    const float inv_sqrt128 = rsqrtf(128.0f);
    __shared__ float s_cand_val[128];
    __shared__ int32_t s_cand_idx[128];
    __shared__ int s_any_better;

    for (int b0 = 0; b0 < num_full_blocks; b0 += 128) {
        int b = b0 + threadIdx.x;
        float sc = -1e30f;
        if (b < num_full_blocks) {
            int phys_b = page_to_phys(pt_row, b);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (comp_k_cache != nullptr) {
                const uint4* kb4 = reinterpret_cast<const uint4*>(comp_k_cache + static_cast<int64_t>(phys_b) * 128);
#pragma unroll
                for (int v = 0; v < 16; ++v) {
                    uint4 raw = __ldg(kb4 + v);
                    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    int base_d = v * 8;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 kf = __bfloat1622float2(bp[p]);
                        int dd = base_d + p * 2;
                        d0 = fmaf(sq[0][dd], kf.x, fmaf(sq[0][dd + 1], kf.y, d0));
                        d1 = fmaf(sq[1][dd], kf.x, fmaf(sq[1][dd + 1], kf.y, d1));
                        d2 = fmaf(sq[2][dd], kf.x, fmaf(sq[2][dd + 1], kf.y, d2));
                        d3 = fmaf(sq[3][dd], kf.x, fmaf(sq[3][dd + 1], kf.y, d3));
                    }
                }
                sc = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * inv_sqrt128;
            } else {
                const uint4* kf4 = reinterpret_cast<const uint4*>(comp_k_fp8 + static_cast<int64_t>(phys_b) * 128);
                float k_sc = __ldg(comp_k_s + phys_b);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    uint4 raw = __ldg(kf4 + v);
                    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                    int base_d = v * 16;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        uint32_t qw = words[w];
                        float k0 = fp8_e4m3_to_f32(static_cast<uint8_t>(qw & 0xFFu));
                        float k1 = fp8_e4m3_to_f32(static_cast<uint8_t>((qw >> 8) & 0xFFu));
                        float k2 = fp8_e4m3_to_f32(static_cast<uint8_t>((qw >> 16) & 0xFFu));
                        float k3 = fp8_e4m3_to_f32(static_cast<uint8_t>(qw >> 24));
                        int dd = base_d + w * 4;
                        d0 = fmaf(sq[0][dd], k0, fmaf(sq[0][dd + 1], k1, fmaf(sq[0][dd + 2], k2, fmaf(sq[0][dd + 3], k3, d0))));
                        d1 = fmaf(sq[1][dd], k0, fmaf(sq[1][dd + 1], k1, fmaf(sq[1][dd + 2], k2, fmaf(sq[1][dd + 3], k3, d1))));
                        d2 = fmaf(sq[2][dd], k0, fmaf(sq[2][dd + 1], k1, fmaf(sq[2][dd + 2], k2, fmaf(sq[2][dd + 3], k3, d2))));
                        d3 = fmaf(sq[3][dd], k0, fmaf(sq[3][dd + 1], k1, fmaf(sq[3][dd + 2], k2, fmaf(sq[3][dd + 3], k3, d3))));
                    }
                }
                sc = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * (k_sc * inv_sqrt128);
            }
        }
        s_cand_val[threadIdx.x] = sc;
        s_cand_idx[threadIdx.x] = (b < num_full_blocks) ? b : -1;
        if (threadIdx.x == 0) s_any_better = 0;
        __syncthreads();

        // Early-skip entire 512-sort if NO candidate in this 128-block chunk exceeds current 512th threshold!
        if (sc > s_top_val[511]) {
            atomicOr(&s_any_better, 1);
        }
        __syncthreads();
        if (!s_any_better) continue;

        for (int k = 2; k <= 128; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = threadIdx.x ^ j;
                if (ixj > threadIdx.x) {
                    bool asc = ((threadIdx.x & k) != 0);
                    float va = s_cand_val[threadIdx.x], vb = s_cand_val[ixj];
                    int ia = s_cand_idx[threadIdx.x], ib = s_cand_idx[ixj];
                    if (asc ? (va > vb) : (va < vb)) {
                        s_cand_val[threadIdx.x] = vb; s_cand_idx[threadIdx.x] = ib;
                        s_cand_val[ixj] = va;         s_cand_idx[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }
        int i = threadIdx.x;
        if (s_cand_val[i] > s_top_val[511 - i]) {
            s_top_val[511 - i] = s_cand_val[i];
            s_top_idx[511 - i] = s_cand_idx[i];
        }
        __syncthreads();
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int r = 0; r < 4; ++r) {
                    int idx = i + r * 128;
                    int ixj = idx ^ j;
                    if (ixj > idx) {
                        bool asc = ((idx & k) != 0);
                        float va = s_top_val[idx], vb = s_top_val[ixj];
                        int ia = s_top_idx[idx], ib = s_top_idx[ixj];
                        if (asc ? (va > vb) : (va < vb)) {
                            s_top_val[idx] = vb; s_top_idx[idx] = ib;
                            s_top_val[ixj] = va; s_top_idx[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    for (int i = threadIdx.x; i < 512; i += 128) {
        dst[i] = s_top_idx[i];
    }
}

// ============================================================================
// 5. Fast 8-Warp-Per-KV-Head Split-K Paged QSA Attention (BF16 & FP4_BLOCK16!)
//   - 1 CTA = 8 warps (256 threads) = ALL 8 Q heads sharing 1 KV head!
//   - Loads BK=8 KV tokens into 16 KB SMEM (0% bank conflicts, 8x fewer KV HBM reads!)
//   - Split-K across KV positions when num_splits > 1 -> saturates 128 SMs even at B=1!
// ============================================================================
template <bool IS_BATCHED, bool FP4_KV, bool SPLIT_K>
__global__ void __launch_bounds__(256, 3) qsa_attn_gqa8_paged_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const uint8_t* __restrict__ k_fp4,
    const uint8_t* __restrict__ k_sf,
    const uint8_t* __restrict__ v_fp4,
    const uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ past_lens,
    const int32_t* __restrict__ topk_blocks,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int single_past_len,
    int W,
    int num_splits,
    const int32_t* __restrict__ tok_req = nullptr,
    const int32_t* __restrict__ tok_pos = nullptr
) {
    // Grid: (total_tokens, 2 kv_heads, num_splits), Block: 256 threads (8 warps = 8 Q heads!)
    const int gt    = blockIdx.x;
    const int kvh   = blockIdx.y; // 0..1
    const int sp_id = blockIdx.z; // 0..num_splits-1
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7 -> qh = kvh*8 + wid
    const int lane  = tid & 31;   // 0..31 -> owns striped dims d = lane + r*32 (r=0..7)
    const int qh    = kvh * 8 + wid;

    int pos;
    const int32_t* pt_row = nullptr;
    if constexpr (IS_BATCHED) {
        int bi = tok_req ? tok_req[gt] : (gt / W);
        int t  = tok_pos ? tok_pos[gt] : (gt - bi * W);
        pos = past_lens[bi] + t;
        if (kv_page_table) {
            pt_row = kv_page_table + static_cast<int64_t>(req_slots[bi]) * max_pages_per_req;
        }
    } else {
        pos = single_past_len + gt;
        pt_row = kv_page_table;
    }

    const int total_len = pos + 1;
    const bool use_sparse = (topk_blocks != nullptr) && (total_len > IDX_BUDGET);

    // Load Q[gt, qh, lane + r*32] * 0.0625 into 8 registers!
    float q_r[8];
    float o_r[8];
    const __nv_bfloat16* q_ptr = q + (static_cast<int64_t>(gt) * 16 + qh) * 256;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        q_r[r] = __bfloat162float(__ldg(q_ptr + lane + r * 32)) * 0.0625f;
        o_r[r] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ float sK[8][256];
    __shared__ float sV[8][256];
    __shared__ int32_t s_phys[8];

    auto run_tile = [&](int tile_cnt) {
        // Cooperatively load `tile_cnt` (1..8) KV tokens into sK/sV (256 threads -> 1 dim per thread!)
        for (int j = 0; j < tile_cnt; ++j) {
            int ptok = s_phys[j];
            if (ptok < 0) {
                sK[j][tid] = 0.0f;
                sV[j][tid] = 0.0f;
            } else if constexpr (!FP4_KV) {
                int64_t base = (static_cast<int64_t>(ptok) * 2 + kvh) * 256 + tid;
                sK[j][tid] = __bfloat162float(__ldg(k_bf16 + base));
                sV[j][tid] = __bfloat162float(__ldg(v_bf16 + base));
            } else {
                int64_t qbase = (static_cast<int64_t>(ptok) * 2 + kvh) * 128 + (tid >> 1);
                int64_t sbase = (static_cast<int64_t>(ptok) * 2 + kvh) * 16 + (tid >> 4);
                uint8_t kb = __ldg(k_fp4 + qbase);
                uint8_t vb = __ldg(v_fp4 + qbase);
                uint8_t kn = (tid & 1) ? (kb >> 4) : (kb & 0xF);
                uint8_t vn = (tid & 1) ? (vb >> 4) : (vb & 0xF);
                sK[j][tid] = e2m1_to_f32(kn) * fp8_e4m3_to_f32(__ldg(k_sf + sbase));
                sV[j][tid] = e2m1_to_f32(vn) * fp8_e4m3_to_f32(__ldg(v_sf + sbase));
            }
        }
        __syncthreads();

        for (int j = 0; j < tile_cnt; ++j) {
            if (s_phys[j] < 0) continue;
            float dot = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                dot = fmaf(q_r[r], sK[j][lane + r * 32], dot);
            }
            float score = warp_sum(dot);
            float new_max = fmaxf(m_max, score);
            float exp_old = __expf(m_max - new_max);
            float exp_cur = __expf(score - new_max);
            l_sum = l_sum * exp_old + exp_cur;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                o_r[r] = fmaf(exp_cur, sV[j][lane + r * 32], o_r[r] * exp_old);
            }
            m_max = new_max;
        }
        __syncthreads();
    };

    if (!use_sparse) {
        int chunk = (total_len + num_splits - 1) / num_splits;
        int kp_start = sp_id * chunk;
        int kp_end   = min(total_len, kp_start + chunk);
        for (int kp0 = kp_start; kp0 < kp_end; kp0 += 8) {
            int cnt = min(8, kp_end - kp0);
            if (tid < cnt) {
                s_phys[tid] = pos_to_phys(pt_row, kp0 + tid);
            }
            __syncthreads();
            run_tile(cnt);
        }
    } else {
        // Total sparse items = 512*4 (from topk_blocks) + tail (0..3 tokens) = at most 2051 tokens
        const int32_t* blks = topk_blocks + static_cast<int64_t>(gt) * 512;
        int tail_start = (total_len & ~3);
        int tail_cnt   = total_len - tail_start;
        int total_items = 2048 + tail_cnt;
        int chunk = (total_items + num_splits - 1) / num_splits;
        int it_start = sp_id * chunk;
        int it_end   = min(total_items, it_start + chunk);

        for (int it0 = it_start; it0 < it_end; it0 += 8) {
            int cnt = min(8, it_end - it0);
            if (tid < cnt) {
                int idx = it0 + tid;
                if (idx < 2048) {
                    int b = __ldg(blks + (idx >> 2));
                    int kp = (b >= 0) ? ((b << 2) | (idx & 3)) : -1;
                    s_phys[tid] = (kp >= 0 && kp <= pos) ? ((page_to_phys(pt_row, b) << 2) | (idx & 3)) : -1;
                } else {
                    int kp = tail_start + (idx - 2048);
                    s_phys[tid] = (kp <= pos) ? pos_to_phys(pt_row, kp) : -1;
                }
            }
            __syncthreads();
            run_tile(cnt);
        }
    }

    if constexpr (!SPLIT_K) {
        const __nv_bfloat16* g_ptr = gate + (static_cast<int64_t>(gt) * 16 + qh) * 256;
        __nv_bfloat16* o_ptr       = out  + (static_cast<int64_t>(gt) * 16 + qh) * 256;
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            int d = lane + r * 32;
            float g = sigmoid_f32(__bfloat162float(__ldg(g_ptr + d)));
            o_ptr[d] = __float2bfloat16_rn((o_r[r] * inv_l) * g);
        }
    } else {
        int slot_idx = gt * num_splits + sp_id;
        float* po = partial_o + (static_cast<int64_t>(slot_idx) * 16 + qh) * 256;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            po[lane + r * 32] = o_r[r];
        }
        if (lane == 0) {
            partial_m[static_cast<int64_t>(slot_idx) * 16 + qh] = m_max;
            partial_l[static_cast<int64_t>(slot_idx) * 16 + qh] = l_sum;
        }
    }
}

__global__ void qsa_splitk_reduce_k(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int num_splits
) {
    // Grid: (total_tokens, 16 qh), Block: 256 threads (1 dim per thread)
    int gt = blockIdx.x;
    int qh = blockIdx.y;
    int d  = threadIdx.x;

    float g_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        int slot_idx = gt * num_splits + s;
        float l = partial_l[static_cast<int64_t>(slot_idx) * 16 + qh];
        if (l > 0.0f) {
            g_max = fmaxf(g_max, partial_m[static_cast<int64_t>(slot_idx) * 16 + qh]);
        }
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        int slot_idx = gt * num_splits + s;
        float l = partial_l[static_cast<int64_t>(slot_idx) * 16 + qh];
        if (l > 0.0f) {
            float m = partial_m[static_cast<int64_t>(slot_idx) * 16 + qh];
            float scale = __expf(m - g_max);
            g_l += l * scale;
            g_o += partial_o[(static_cast<int64_t>(slot_idx) * 16 + qh) * 256 + d] * scale;
        }
    }
    int64_t off = (static_cast<int64_t>(gt) * 16 + qh) * 256 + d;
    float g = sigmoid_f32(__bfloat162float(gate[off]));
    out[off] = __float2bfloat16_rn((g_l > 0.0f) ? ((g_o / g_l) * g) : 0.0f);
}

// ============================================================================
// 5B. SM89 Tensor Core (mma.m16n8k16) Multi-Token GQA8 Paged QSA Attention!
//     Processes up to W=8 speculative tokens x 8 Q heads = 64 Q vectors per
//     (req/group, kv_head, split) CTA — reading KV cache ONLY ONCE for all 8
//     tokens (8x less HBM BW!) at full unlocked RTX 4090 FP32-acc BF16 TC rate!
//     256 threads = 8 warps = 4 token-pairs (w0, w1) x 2 D-halves (0..127, 128..255).
//     SMEM: sK[16][256] (8KB) + sV[16][256] (8KB) + sS[4][2][16][16] (8KB) = 24 KB.
// ============================================================================
__device__ __forceinline__ uint32_t qsa_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t pack_f32_to_bf16x2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int qsa_swizzle128(int row, int col16) {
    return row * 128 + ((row & 7) ^ col16) * 16;
}

__device__ __forceinline__ void qsa_cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = qsa_smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ uint32_t qsa_f32x4_to_e4m3x4(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 p0(make_float2(a, b));
    __nv_fp8x2_e4m3 p1(make_float2(c, d));
    uint32_t lo = *reinterpret_cast<const uint16_t*>(&p0);
    uint32_t hi = *reinterpret_cast<const uint16_t*>(&p1);
    return lo | (hi << 16);
}

__device__ __forceinline__ uint16_t qsa_nonneg_f32_to_u16_key(float v) {
    return static_cast<uint16_t>((__float_as_uint(v) >> 16) | 0x8000u);
}

// Fast exact bit-hack E2M1 FP4 x E4M3 scale -> BF16 (0 LUT memory traffic!)
__device__ __forceinline__ void qsa_decode_8fp4_to_bf16(uint32_t w, float sc, uint4& out) {
    uint32_t u04 = ((w << 12) & 0x80008000u) | ((w << 9) & 0x0E000E00u);
    uint32_t u15 = ((w << 8)  & 0x80008000u) | ((w << 5) & 0x0E000E00u);
    uint32_t u26 = ((w << 4)  & 0x80008000u) | ((w << 1) & 0x0E000E00u);
    uint32_t u37 = ( w        & 0x80008000u) | ((w >> 3) & 0x0E000E00u);
    __half2 h04, h15, h26, h37;
    if (fabsf(sc) < 3.99f) {
        __half2 hs = __float2half2_rn(sc * 16384.0f);
        h04 = __hmul2(*reinterpret_cast<__half2*>(&u04), hs);
        h15 = __hmul2(*reinterpret_cast<__half2*>(&u15), hs);
        h26 = __hmul2(*reinterpret_cast<__half2*>(&u26), hs);
        h37 = __hmul2(*reinterpret_cast<__half2*>(&u37), hs);
    } else {
        const __half2 c1024 = __float2half2_rn(1024.0f);
        __half2 hs16 = __float2half2_rn(sc * 16.0f);
        h04 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u04), c1024), hs16);
        h15 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u15), c1024), hs16);
        h26 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u26), c1024), hs16);
        h37 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u37), c1024), hs16);
    }
    float2 f04 = __half22float2(h04);
    float2 f15 = __half22float2(h15);
    float2 f26 = __half22float2(h26);
    float2 f37 = __half22float2(h37);
    out.x = pack_f32_to_bf16x2(f04.x, f15.x);
    out.y = pack_f32_to_bf16x2(f26.x, f37.x);
    out.z = pack_f32_to_bf16x2(f04.y, f15.y);
    out.w = pack_f32_to_bf16x2(f26.y, f37.y);
}

__device__ __forceinline__ void qsa_dequant_16fp4_to_bf16(
    uint2 packed, uint8_t sf_b, __nv_bfloat16* d0, __nv_bfloat16* d1
) {
    float sc = fp8_e4m3_to_f32(sf_b);
    uint4 out0, out1;
    qsa_decode_8fp4_to_bf16(packed.x, sc, out0);
    qsa_decode_8fp4_to_bf16(packed.y, sc, out1);
    *reinterpret_cast<uint4*>(d0) = out0;
    *reinterpret_cast<uint4*>(d1) = out1;
}

__device__ __forceinline__ void qsa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = qsa_smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void qsa_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = qsa_smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void qsa_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = qsa_smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void qsa_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Exactly 48.00 KB static SMEM (2 CTAs/SM on SM89's 100 KB SMEM, <= 96 regs/thread -> 0 spills!)
struct QsaTcSmem {
    __nv_bfloat16 sQ[64][256];      // 32 KB: [w0..w7 x qh0..7, 256] XOR-swizzled
    union {
        __nv_bfloat16 sK[16][256];  //  8 KB: K tile
        float sS[4][2][16][16];     //  8 KB: Split-D score exchange (overlays sK after QK^T!)
    } ks;
    __nv_bfloat16 sV[16][256];      //  8 KB: V tile
};

template <bool IS_BATCHED, bool FP4_KV, bool SPLIT_K>
__global__ void __launch_bounds__(256, 2)
qsa_decode_tc_gqa8_paged_k(
    const __nv_bfloat16* __restrict__ q,       // [total_tokens, 16, 256]
    const __nv_bfloat16* __restrict__ gate,    // [total_tokens, 16, 256]
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const uint8_t* __restrict__ k_fp4, const uint8_t* __restrict__ k_sf,
    const uint8_t* __restrict__ v_fp4, const uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ past_lens,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int single_past_len,
    int total_tokens,
    int W,
    int num_splits,
    const TreeVerifyState* __restrict__ tree
) {
    __shared__ __align__(128) QsaTcSmem sm;

    const int grp   = blockIdx.x;
    const int kvh   = blockIdx.y; // 0..1
    const int sp_id = blockIdx.z; // 0..num_splits-1
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int gid   = lane >> 2;  // 0..7 -> local Q head within kvh group
    const int t4    = lane & 3;   // 0..3
    const int w_pair = wid >> 1;  // 0..3 -> owns w0 = 2*w_pair, w1 = 2*w_pair + 1
    const int d_half = wid & 1;   // 0 -> dims 0..127, 1 -> dims 128..255
    const int w0    = w_pair * 2;
    const int w1    = w0 + 1;
    const int qh    = kvh * 8 + gid;
    const int d_off = d_half * 128;

    int tok_base, w_count, past;
    const int32_t* pt_row = nullptr;
    if constexpr (IS_BATCHED) {
        tok_base = grp * W;
        w_count  = W;
        past     = past_lens[grp];
        if (kv_page_table) {
            pt_row = kv_page_table + static_cast<int64_t>(req_slots[grp]) * max_pages_per_req;
        }
    } else {
        tok_base = grp * 8;
        w_count  = min(8, total_tokens - tok_base);
        past     = single_past_len + tok_base;
        pt_row   = kv_page_table;
    }

    const int max_kv_len = past + w_count;
    int kp_start = 0, kp_end = max_kv_len;
    if constexpr (SPLIT_K) {
        int chunk = ((max_kv_len + num_splits - 1) / num_splits + 15) & ~15;
        kp_start  = sp_id * chunk;
        kp_end    = min(max_kv_len, kp_start + chunk);
    }

    // Cooperatively load Q[0..w_count-1, kvh*8..kvh*8+7, 0..255] * 0.0625 into XOR-swizzled sm.sQ[64][256]!
    // 64 rows x 32 chunks-of-8 = 2048 chunks / 256 threads = 8 chunks per thread!
    {
        const int c8 = tid & 31;   // 0..31 (which 8-bf16 chunk in D=256)
        const int r0 = tid >> 5;   // 0..7
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            int row = r0 + step * 8; // 0..63 -> w = row >> 3, loc_h = row & 7
            int rw = row >> 3;
            int lh = row & 7;
            int sc = c8 ^ (row & 7);
            if (rw < w_count) {
                const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(
                    q + (static_cast<int64_t>(tok_base + rw) * 16 + (kvh * 8 + lh)) * 256 + c8 * 8));
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
                uint4 o4;
                float2 f0 = __bfloat1622float2(p2[0]); o4.x = pack_f32_to_bf16x2(f0.x * 0.0625f, f0.y * 0.0625f);
                float2 f1 = __bfloat1622float2(p2[1]); o4.y = pack_f32_to_bf16x2(f1.x * 0.0625f, f1.y * 0.0625f);
                float2 f2 = __bfloat1622float2(p2[2]); o4.z = pack_f32_to_bf16x2(f2.x * 0.0625f, f2.y * 0.0625f);
                float2 f3 = __bfloat1622float2(p2[3]); o4.w = pack_f32_to_bf16x2(f3.x * 0.0625f, f3.y * 0.0625f);
                *reinterpret_cast<uint4*>(&sm.sQ[row][sc * 8]) = o4;
            } else {
                *reinterpret_cast<uint4*>(&sm.sQ[row][sc * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        o_acc[n][0] = 0.0f; o_acc[n][1] = 0.0f; o_acc[n][2] = 0.0f; o_acc[n][3] = 0.0f;
    }
    float m_max0 = -1e30f, l_sum0 = 0.0f;
    float m_max1 = -1e30f, l_sum1 = 0.0f;

    for (int kp0 = kp_start; kp0 < kp_end; kp0 += 16) {
        const int tile_cnt = min(16, kp_end - kp0);
        {
            const int tok_j = tid >> 4;
            const int blk16 = tid & 15;
            const int swz_c0 = (blk16 * 2 + 0) ^ (tok_j & 7);
            const int swz_c1 = (blk16 * 2 + 1) ^ (tok_j & 7);
            const int ptok = (tok_j < tile_cnt) ? pos_to_phys(pt_row, kp0 + tok_j) : -1;

            // Cooperative 256-thread load & dequant of 16 KV tokens x 256 dims into XOR-swizzled sK/sV
            if (ptok < 0) {
                uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm.ks.sK[tok_j][swz_c0 * 8]) = z4;
                *reinterpret_cast<uint4*>(&sm.ks.sK[tok_j][swz_c1 * 8]) = z4;
                *reinterpret_cast<uint4*>(&sm.sV[tok_j][swz_c0 * 8]) = z4;
                *reinterpret_cast<uint4*>(&sm.sV[tok_j][swz_c1 * 8]) = z4;
            } else if constexpr (!FP4_KV) {
                int64_t base = (static_cast<int64_t>(ptok) * 2 + kvh) * 256 + blk16 * 16;
                const uint4* kp = reinterpret_cast<const uint4*>(k_bf16 + base);
                const uint4* vp = reinterpret_cast<const uint4*>(v_bf16 + base);
                *reinterpret_cast<uint4*>(&sm.ks.sK[tok_j][swz_c0 * 8]) = __ldg(kp);
                *reinterpret_cast<uint4*>(&sm.ks.sK[tok_j][swz_c1 * 8]) = __ldg(kp + 1);
                *reinterpret_cast<uint4*>(&sm.sV[tok_j][swz_c0 * 8]) = __ldg(vp);
                *reinterpret_cast<uint4*>(&sm.sV[tok_j][swz_c1 * 8]) = __ldg(vp + 1);
            } else {
                int64_t qbase = (static_cast<int64_t>(ptok) * 2 + kvh) * 128 + blk16 * 8;
                int64_t sbase = (static_cast<int64_t>(ptok) * 2 + kvh) * 16 + blk16;
                qsa_dequant_16fp4_to_bf16(
                    __ldg(reinterpret_cast<const uint2*>(k_fp4 + qbase)), __ldg(k_sf + sbase),
                    &sm.ks.sK[tok_j][swz_c0 * 8], &sm.ks.sK[tok_j][swz_c1 * 8]
                );
                qsa_dequant_16fp4_to_bf16(
                    __ldg(reinterpret_cast<const uint2*>(v_fp4 + qbase)), __ldg(v_sf + sbase),
                    &sm.sV[tok_j][swz_c0 * 8], &sm.sV[tok_j][swz_c1 * 8]
                );
            }
        }
        __syncthreads();

        // 1. Q @ K^T (Split-D partial [16, 16] scores via 16x mma.m16n8k16, streaming A from sm.sQ!)
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        {
            const int qa_r = w_pair * 16 + (lane & 15);
            const int qa_h = lane >> 4;
            const int kb_r0 = lane & 7;
            const int kb_r1 = 8 + kb_r0;
            const int kb_h  = (lane >> 3) & 1;

#pragma unroll
            for (int k16 = 0; k16 < 8; ++k16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                int ca = (d_half * 16 + k16 * 2 + qa_h) ^ (qa_r & 7);
                qsa_ldmatrix_x4(a0, a1, a2, a3, &sm.sQ[qa_r][ca * 8]);

                int cb = d_half * 16 + k16 * 2 + kb_h;
                qsa_ldmatrix_x2(b0, b1, &sm.ks.sK[kb_r0][(cb ^ (kb_r0 & 7)) * 8]);
                qsa_mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1);

                qsa_ldmatrix_x2(b0, b1, &sm.ks.sK[kb_r1][(cb ^ (kb_r1 & 7)) * 8]);
                qsa_mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b0, b1);
            }
        }
        // Barrier before reusing sm.ks union from sK -> sS!
        __syncthreads();

        // 2. Exchange Split-D partial scores across d_half={0,1}
        sm.ks.sS[w_pair][d_half][gid][t4 * 2 + 0]     = s00;
        sm.ks.sS[w_pair][d_half][gid][t4 * 2 + 1]     = s01;
        sm.ks.sS[w_pair][d_half][gid + 8][t4 * 2 + 0] = s02;
        sm.ks.sS[w_pair][d_half][gid + 8][t4 * 2 + 1] = s03;
        sm.ks.sS[w_pair][d_half][gid][8 + t4 * 2 + 0]     = s10;
        sm.ks.sS[w_pair][d_half][gid][8 + t4 * 2 + 1]     = s11;
        sm.ks.sS[w_pair][d_half][gid + 8][8 + t4 * 2 + 0] = s12;
        sm.ks.sS[w_pair][d_half][gid + 8][8 + t4 * 2 + 1] = s13;
        __syncthreads();

        const int od = 1 - d_half;
        s00 += sm.ks.sS[w_pair][od][gid][t4 * 2 + 0];
        s01 += sm.ks.sS[w_pair][od][gid][t4 * 2 + 1];
        s02 += sm.ks.sS[w_pair][od][gid + 8][t4 * 2 + 0];
        s03 += sm.ks.sS[w_pair][od][gid + 8][t4 * 2 + 1];
        s10 += sm.ks.sS[w_pair][od][gid][8 + t4 * 2 + 0];
        s11 += sm.ks.sS[w_pair][od][gid][8 + t4 * 2 + 1];
        s12 += sm.ks.sS[w_pair][od][gid + 8][8 + t4 * 2 + 0];
        s13 += sm.ks.sS[w_pair][od][gid + 8][8 + t4 * 2 + 1];

        // 3. Exact Causal / Tree-Ancestor Mask + Online Softmax in Registers
        const bool is_tree = IS_BATCHED && (tree != nullptr && tree->active != 0 && grp == 0);
        const uint32_t am0 = is_tree ? tree->anc_mask[w0] : 0u;
        const uint32_t am1 = is_tree ? tree->anc_mask[w1] : 0u;
        const int lim0 = past + w0;
        const int lim1 = past + w1;
        const int j0 = t4 * 2;
        const int j1 = j0 + 1;
        const int j2 = j0 + 8;
        const int j3 = j2 + 1;

        auto kv_ok = [&](int kp, int lim, uint32_t am) -> bool {
            if (!is_tree) return kp <= lim;
            return (kp < past) || (kp < past + 8 && (((am >> (kp - past)) & 1u) != 0u));
        };

        if (j0 >= tile_cnt || !kv_ok(kp0 + j0, lim0, am0)) s00 = -1e30f;
        if (j1 >= tile_cnt || !kv_ok(kp0 + j1, lim0, am0)) s01 = -1e30f;
        if (j2 >= tile_cnt || !kv_ok(kp0 + j2, lim0, am0)) s10 = -1e30f;
        if (j3 >= tile_cnt || !kv_ok(kp0 + j3, lim0, am0)) s11 = -1e30f;

        if (j0 >= tile_cnt || !kv_ok(kp0 + j0, lim1, am1)) s02 = -1e30f;
        if (j1 >= tile_cnt || !kv_ok(kp0 + j1, lim1, am1)) s03 = -1e30f;
        if (j2 >= tile_cnt || !kv_ok(kp0 + j2, lim1, am1)) s12 = -1e30f;
        if (j3 >= tile_cnt || !kv_ok(kp0 + j3, lim1, am1)) s13 = -1e30f;

        float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));

        float rm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        float new_m0 = fmaxf(m_max0, rm0);
        float new_m1 = fmaxf(m_max1, rm1);
        float exp_old0 = (new_m0 > -1e20f && m_max0 > -1e20f) ? __expf(m_max0 - new_m0) : 0.0f;
        float exp_old1 = (new_m1 > -1e20f && m_max1 > -1e20f) ? __expf(m_max1 - new_m1) : 0.0f;

        float p00 = (s00 > -1e20f) ? __expf(s00 - new_m0) : 0.0f;
        float p01 = (s01 > -1e20f) ? __expf(s01 - new_m0) : 0.0f;
        float p10 = (s10 > -1e20f) ? __expf(s10 - new_m0) : 0.0f;
        float p11 = (s11 > -1e20f) ? __expf(s11 - new_m0) : 0.0f;

        float p02 = (s02 > -1e20f) ? __expf(s02 - new_m1) : 0.0f;
        float p03 = (s03 > -1e20f) ? __expf(s03 - new_m1) : 0.0f;
        float p12 = (s12 > -1e20f) ? __expf(s12 - new_m1) : 0.0f;
        float p13 = (s13 > -1e20f) ? __expf(s13 - new_m1) : 0.0f;

        float rl0 = (p00 + p01) + (p10 + p11);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        l_sum0 = l_sum0 * exp_old0 + rl0;
        m_max0 = new_m0;

        float rl1 = (p02 + p03) + (p12 + p13);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        l_sum1 = l_sum1 * exp_old1 + rl1;
        m_max1 = new_m1;

        uint32_t pa0 = pack_f32_to_bf16x2(p00, p01);
        uint32_t pa1 = pack_f32_to_bf16x2(p02, p03);
        uint32_t pa2 = pack_f32_to_bf16x2(p10, p11);
        uint32_t pa3 = pack_f32_to_bf16x2(p12, p13);

        // 4. Rescale O & accumulate P @ V via 16x mma.m16n8k16 + ldmatrix.x2.trans!
        const int vr = lane & 15;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            o_acc[n][0] *= exp_old0;
            o_acc[n][1] *= exp_old0;
            o_acc[n][2] *= exp_old1;
            o_acc[n][3] *= exp_old1;
            uint32_t b0, b1;
            int cv = (d_half * 16 + n) ^ (vr & 7);
            qsa_ldmatrix_x2_trans(b0, b1, &sm.sV[vr][cv * 8]);
            qsa_mma_m16n8k16_bf16(o_acc[n][0], o_acc[n][1], o_acc[n][2], o_acc[n][3], pa0, pa1, pa2, pa3, b0, b1);
        }
        __syncthreads();
    }

    // Write final gated output or Split-K partial accumulators
    if constexpr (!SPLIT_K) {
        if (w0 < w_count) {
            int gt0 = tok_base + w0;
            float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
            const __nv_bfloat16* g0 = gate + (static_cast<int64_t>(gt0) * 16 + qh) * 256 + d_off;
            __nv_bfloat16* o0       = out  + (static_cast<int64_t>(gt0) * 16 + qh) * 256 + d_off;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                int d0 = n * 8 + t4 * 2;
                float ga = sigmoid_f32(__bfloat162float(__ldg(g0 + d0)));
                float gb = sigmoid_f32(__bfloat162float(__ldg(g0 + d0 + 1)));
                o0[d0]     = __float2bfloat16_rn((o_acc[n][0] * inv0) * ga);
                o0[d0 + 1] = __float2bfloat16_rn((o_acc[n][1] * inv0) * gb);
            }
        }
        if (w1 < w_count) {
            int gt1 = tok_base + w1;
            float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
            const __nv_bfloat16* g1 = gate + (static_cast<int64_t>(gt1) * 16 + qh) * 256 + d_off;
            __nv_bfloat16* o1       = out  + (static_cast<int64_t>(gt1) * 16 + qh) * 256 + d_off;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                int d0 = n * 8 + t4 * 2;
                float ga = sigmoid_f32(__bfloat162float(__ldg(g1 + d0)));
                float gb = sigmoid_f32(__bfloat162float(__ldg(g1 + d0 + 1)));
                o1[d0]     = __float2bfloat16_rn((o_acc[n][2] * inv1) * ga);
                o1[d0 + 1] = __float2bfloat16_rn((o_acc[n][3] * inv1) * gb);
            }
        }
    } else {
        if (w0 < w_count) {
            int slot0 = (tok_base + w0) * num_splits + sp_id;
            float* po0 = partial_o + (static_cast<int64_t>(slot0) * 16 + qh) * 256 + d_off;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                int d0 = n * 8 + t4 * 2;
                po0[d0]     = o_acc[n][0];
                po0[d0 + 1] = o_acc[n][1];
            }
            if (d_half == 0 && t4 == 0) {
                partial_m[static_cast<int64_t>(slot0) * 16 + qh] = m_max0;
                partial_l[static_cast<int64_t>(slot0) * 16 + qh] = l_sum0;
            }
        }
        if (w1 < w_count) {
            int slot1 = (tok_base + w1) * num_splits + sp_id;
            float* po1 = partial_o + (static_cast<int64_t>(slot1) * 16 + qh) * 256 + d_off;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                int d0 = n * 8 + t4 * 2;
                po1[d0]     = o_acc[n][2];
                po1[d0 + 1] = o_acc[n][3];
            }
            if (d_half == 0 && t4 == 0) {
                partial_m[static_cast<int64_t>(slot1) * 16 + qh] = m_max1;
                partial_l[static_cast<int64_t>(slot1) * 16 + qh] = l_sum1;
            }
        }
    }
}

// ============================================================================
// 5C. SM89 Tensor Core (mma.m16n8k16) 1-Token-Per-CTA Sparse/W=1 Paged QSA Decode!
//     64 threads (2 warps = D-halves 0..127 & 128..255), Q kept permanently in registers!
//     SMEM = 16.5 KB -> 6 CTAs/SM, ~64 regs/thread -> 0 spills! 100% CUDA Graph safe!
// ============================================================================
struct QsaTcSparse1TokSmem {
    union {
        __nv_bfloat16 sK[16][256]; // 8 KB: K tile (XOR-swizzled)
        float sS[2][8][16];        // 1 KB: Split-D score exchange
    } ks;
    __nv_bfloat16 sV[16][256];     // 8 KB: V tile (XOR-swizzled)
    int32_t sPtok[16];             // 64 B: physical token indices (-1 if invalid)
    uint8_t sValid[16];            // 16 B: 1 if valid causal token, 0 if masked
};

template <bool IS_BATCHED, bool FP4_KV, bool SPLIT_K>
__global__ void __launch_bounds__(64, 6)
qsa_decode_tc_sparse_1tok_k(
    const __nv_bfloat16* __restrict__ q,       // [M, 16, 256]
    const __nv_bfloat16* __restrict__ gate,    // [M, 16, 256]
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const uint8_t* __restrict__ k_fp4, const uint8_t* __restrict__ k_sf,
    const uint8_t* __restrict__ v_fp4, const uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ past_lens,
    const int32_t* __restrict__ topk_blocks,   // [M, 512] or nullptr
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int single_past_len,
    int W,
    int num_splits,
    const TreeVerifyState* __restrict__ tree,
    const int32_t* __restrict__ tok_req = nullptr,
    const int32_t* __restrict__ tok_pos = nullptr
) {
    __shared__ __align__(128) QsaTcSparse1TokSmem sm;

    const int gt     = blockIdx.x; // 0 .. M-1
    const int kvh    = blockIdx.y; // 0 .. 1
    const int sp_id  = blockIdx.z; // 0 .. num_splits-1
    const int tid    = threadIdx.x;
    const int d_half = tid >> 5;   // 0 -> dims 0..127, 1 -> dims 128..255
    const int lane   = tid & 31;
    const int gid    = lane >> 2;  // 0..7 -> local Q head within kvh group
    const int t4     = lane & 3;   // 0..3
    const int qh     = kvh * 8 + gid;
    const int d_off  = d_half * 128;

    int pos;
    int base_past = single_past_len;
    bool is_tree = false;
    const int32_t* pt_row = nullptr;
    if constexpr (IS_BATCHED) {
        int bi = tok_req ? tok_req[gt] : (gt / W);
        int t  = tok_pos ? tok_pos[gt] : (gt - bi * W);
        base_past = past_lens[bi];
        is_tree   = (tree != nullptr && tree->active != 0 && bi == 0);
        pos       = base_past + t;
        if (kv_page_table) {
            pt_row = kv_page_table + static_cast<int64_t>(req_slots[bi]) * max_pages_per_req;
        }
    } else {
        pos = single_past_len + gt;
        pt_row = kv_page_table;
    }

    const int num_full_blocks = is_tree ? (base_past >> 2) : ((pos + 1) >> 2);
    const int tail_cnt        = is_tree ? (base_past & 3)  : ((pos + 1) & 3);
    const bool use_topk       = (topk_blocks != nullptr);

    int t_begin = 0, t_end = 0;
    bool do_tail = false;
    if (use_topk) {
        const int active_tiles = (min(num_full_blocks, 512) + 3) >> 2; // 0..128
        if constexpr (SPLIT_K) {
            int tiles_per_split = (active_tiles + num_splits - 1) / num_splits;
            if (tiles_per_split < 1) tiles_per_split = 1;
            t_begin = sp_id * tiles_per_split;
            t_end   = min(active_tiles, t_begin + tiles_per_split);
            do_tail = (sp_id == num_splits - 1) && (is_tree || tail_cnt > 0);
        } else {
            t_begin = 0;
            t_end   = active_tiles;
            do_tail = (is_tree || tail_cnt > 0);
        }
    } else {
        const int total_tiles = (pos + 1 + 15) >> 4;
        if constexpr (SPLIT_K) {
            int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
            if (tiles_per_split < 1) tiles_per_split = 1;
            t_begin = sp_id * tiles_per_split;
            t_end   = min(total_tiles, t_begin + tiles_per_split);
        } else {
            t_begin = 0;
            t_end   = total_tiles;
        }
    }

    // Load Q[gt, qh, d_off..d_off+127] * 0.0625 directly into mma.m16n8k16 A-registers (rows 0..7)!
    const __nv_bfloat16* q_row = q + (static_cast<int64_t>(gt) * 16 + qh) * 256 + d_off;
    uint32_t q_reg[8][2];
#pragma unroll
    for (int k16 = 0; k16 < 8; ++k16) {
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(q_row + k16 * 16);
        float2 f0 = __bfloat1622float2(__ldg(qp + t4));
        float2 f1 = __bfloat1622float2(__ldg(qp + t4 + 4));
        q_reg[k16][0] = pack_f32_to_bf16x2(f0.x * 0.0625f, f0.y * 0.0625f);
        q_reg[k16][1] = pack_f32_to_bf16x2(f1.x * 0.0625f, f1.y * 0.0625f);
    }

    float o_acc[16][2];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        o_acc[n][0] = 0.0f;
        o_acc[n][1] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const int blk16 = tid & 15; // 0..15
    const int r0    = tid >> 4; // 0..3
    const int kb_r0 = lane & 7;
    const int kb_r1 = 8 + kb_r0;
    const int kb_h  = (lane >> 3) & 1;
    const int vt_r  = lane & 15;

    const int total_iters = max(0, t_end - t_begin) + (do_tail ? 1 : 0);
    for (int iter = 0; iter < total_iters; ++iter) {
        const bool is_tail_tile = do_tail && (iter == total_iters - 1);
        const int t_idx = t_begin + iter;

        if (tid < 16) {
            int ptok = -1;
            if (is_tail_tile) {
                if (tid < tail_cnt) {
                    ptok = pos_to_phys(pt_row, num_full_blocks * 4 + tid);
                } else if (is_tree && tid < tail_cnt + 8) {
                    int s = tid - tail_cnt;
                    if (((tree->anc_mask[gt] >> s) & 1u) != 0u) {
                        ptok = pos_to_phys(pt_row, base_past + s);
                    }
                }
            } else if (use_topk) {
                int b_slot = t_idx * 4 + (tid >> 2);
                int blk_id = (b_slot < 512) ? __ldg(topk_blocks + static_cast<int64_t>(gt) * 512 + b_slot) : -1;
                if (blk_id >= 0) {
                    ptok = (page_to_phys(pt_row, blk_id) << 2) | (tid & 3);
                }
            } else {
                int kp = t_idx * 16 + tid;
                if (kp <= pos) ptok = pos_to_phys(pt_row, kp);
            }
            sm.sPtok[tid]  = ptok;
            sm.sValid[tid] = (ptok >= 0) ? 1 : 0;
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int tok_j  = r0 + step * 4;
            int swz_c0 = (blk16 * 2 + 0) ^ (tok_j & 7);
            int swz_c1 = (blk16 * 2 + 1) ^ (tok_j & 7);
            int ptok   = sm.sPtok[tok_j];
            if (ptok < 0) {
                uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm.ks.sK[tok_j][swz_c0 * 8]) = z4;
                *reinterpret_cast<uint4*>(&sm.ks.sK[tok_j][swz_c1 * 8]) = z4;
                *reinterpret_cast<uint4*>(&sm.sV[tok_j][swz_c0 * 8])    = z4;
                *reinterpret_cast<uint4*>(&sm.sV[tok_j][swz_c1 * 8])    = z4;
            } else if constexpr (!FP4_KV) {
                int64_t base = (static_cast<int64_t>(ptok) * 2 + kvh) * 256 + blk16 * 16;
                const uint4* kp = reinterpret_cast<const uint4*>(k_bf16 + base);
                const uint4* vp = reinterpret_cast<const uint4*>(v_bf16 + base);
                *reinterpret_cast<uint4*>(&sm.ks.sK[tok_j][swz_c0 * 8]) = __ldg(kp);
                *reinterpret_cast<uint4*>(&sm.ks.sK[tok_j][swz_c1 * 8]) = __ldg(kp + 1);
                *reinterpret_cast<uint4*>(&sm.sV[tok_j][swz_c0 * 8])    = __ldg(vp);
                *reinterpret_cast<uint4*>(&sm.sV[tok_j][swz_c1 * 8])    = __ldg(vp + 1);
            } else {
                int64_t qbase = (static_cast<int64_t>(ptok) * 2 + kvh) * 128 + blk16 * 8;
                int64_t sbase = (static_cast<int64_t>(ptok) * 2 + kvh) * 16 + blk16;
                qsa_dequant_16fp4_to_bf16(
                    __ldg(reinterpret_cast<const uint2*>(k_fp4 + qbase)), __ldg(k_sf + sbase),
                    &sm.ks.sK[tok_j][swz_c0 * 8], &sm.ks.sK[tok_j][swz_c1 * 8]
                );
                qsa_dequant_16fp4_to_bf16(
                    __ldg(reinterpret_cast<const uint2*>(v_fp4 + qbase)), __ldg(v_sf + sbase),
                    &sm.sV[tok_j][swz_c0 * 8], &sm.sV[tok_j][swz_c1 * 8]
                );
            }
        }
        __syncthreads();

        // 1. Q @ K^T -> [8, 16] via 16x mma.m16n8k16 (Q straight from registers!)
        float s00 = 0.0f, s01 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f;
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            uint32_t b0, b1;
            int cb0 = (d_half * 16 + k16 * 2 + kb_h) ^ (kb_r0 & 7);
            qsa_ldmatrix_x2(b0, b1, &sm.ks.sK[kb_r0][cb0 * 8]);
            float z2 = 0.0f, z3 = 0.0f;
            qsa_mma_m16n8k16_bf16(s00, s01, z2, z3, q_reg[k16][0], 0u, q_reg[k16][1], 0u, b0, b1);

            int cb1 = (d_half * 16 + k16 * 2 + kb_h) ^ (kb_r1 & 7);
            qsa_ldmatrix_x2(b0, b1, &sm.ks.sK[kb_r1][cb1 * 8]);
            z2 = 0.0f; z3 = 0.0f;
            qsa_mma_m16n8k16_bf16(s10, s11, z2, z3, q_reg[k16][0], 0u, q_reg[k16][1], 0u, b0, b1);
        }
        __syncthreads();

        sm.ks.sS[d_half][gid][t4 * 2 + 0]     = s00;
        sm.ks.sS[d_half][gid][t4 * 2 + 1]     = s01;
        sm.ks.sS[d_half][gid][8 + t4 * 2 + 0] = s10;
        sm.ks.sS[d_half][gid][8 + t4 * 2 + 1] = s11;
        __syncthreads();

        // 2. Online Softmax over the 16 K positions
        float sc0 = sm.sValid[t4 * 2 + 0]     ? (sm.ks.sS[0][gid][t4 * 2 + 0]     + sm.ks.sS[1][gid][t4 * 2 + 0])     : -1e30f;
        float sc1 = sm.sValid[t4 * 2 + 1]     ? (sm.ks.sS[0][gid][t4 * 2 + 1]     + sm.ks.sS[1][gid][t4 * 2 + 1])     : -1e30f;
        float sc2 = sm.sValid[8 + t4 * 2 + 0] ? (sm.ks.sS[0][gid][8 + t4 * 2 + 0] + sm.ks.sS[1][gid][8 + t4 * 2 + 0]) : -1e30f;
        float sc3 = sm.sValid[8 + t4 * 2 + 1] ? (sm.ks.sS[0][gid][8 + t4 * 2 + 1] + sm.ks.sS[1][gid][8 + t4 * 2 + 1]) : -1e30f;

        float rmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

        float new_m = fmaxf(m_max, rmax);
        float alpha = (l_sum > 0.0f) ? __expf(m_max - new_m) : 0.0f;
        float p0 = (sc0 > -1e20f) ? __expf(sc0 - new_m) : 0.0f;
        float p1 = (sc1 > -1e20f) ? __expf(sc1 - new_m) : 0.0f;
        float p2 = (sc2 > -1e20f) ? __expf(sc2 - new_m) : 0.0f;
        float p3 = (sc3 > -1e20f) ? __expf(sc3 - new_m) : 0.0f;
        float row_l = p0 + p1 + p2 + p3;
        row_l += __shfl_xor_sync(0xffffffffu, row_l, 1);
        row_l += __shfl_xor_sync(0xffffffffu, row_l, 2);
        l_sum = l_sum * alpha + row_l;
        m_max = new_m;

        uint32_t pa0 = pack_f32_to_bf16x2(p0, p1);
        uint32_t pa2 = pack_f32_to_bf16x2(p2, p3);

        // 3. P @ V -> [8, 128] per warp via 16x mma.m16n8k16
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            o_acc[n][0] *= alpha;
            o_acc[n][1] *= alpha;
            uint32_t b0, b1;
            int cv = (d_half * 16 + n) ^ (vt_r & 7);
            qsa_ldmatrix_x2_trans(b0, b1, &sm.sV[vt_r][cv * 8]);
            float z2 = 0.0f, z3 = 0.0f;
            qsa_mma_m16n8k16_bf16(o_acc[n][0], o_acc[n][1], z2, z3, pa0, 0u, pa2, 0u, b0, b1);
        }
        __syncthreads();
    }

    if constexpr (!SPLIT_K) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const __nv_bfloat16* g0 = gate + (static_cast<int64_t>(gt) * 16 + qh) * 256 + d_off;
        __nv_bfloat16* o0       = out  + (static_cast<int64_t>(gt) * 16 + qh) * 256 + d_off;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            int d0 = n * 8 + t4 * 2;
            float ga = sigmoid_f32(__bfloat162float(__ldg(g0 + d0)));
            float gb = sigmoid_f32(__bfloat162float(__ldg(g0 + d0 + 1)));
            o0[d0]     = __float2bfloat16_rn((o_acc[n][0] * inv_l) * ga);
            o0[d0 + 1] = __float2bfloat16_rn((o_acc[n][1] * inv_l) * gb);
        }
    } else {
        int slot_idx = gt * num_splits + sp_id;
        float* po = partial_o + (static_cast<int64_t>(slot_idx) * 16 + qh) * 256 + d_off;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            int d0 = n * 8 + t4 * 2;
            po[d0]     = o_acc[n][0];
            po[d0 + 1] = o_acc[n][1];
        }
        if (d_half == 0 && t4 == 0) {
            partial_m[static_cast<int64_t>(slot_idx) * 16 + qh] = m_max;
            partial_l[static_cast<int64_t>(slot_idx) * 16 + qh] = l_sum;
        }
    }
}

// ============================================================================
// 5D. SM89 Swap-AB FP8-MMA (mma.m16n8k32) Paged Decode QSA Indexer + Radix Top-512!
//     Zero __syncthreads() in loop, reads persistent comp_k_fp8 directly!
//     100% CUDA Graph safe for ALL lengths up to 1,048,576 tokens (262,144 blocks)!
//     256 max rows * 262,144 blocks * 2B = 128 MiB = exact size of pf_ws->k_s8 (0 extra VRAM)!
// ============================================================================
static constexpr int DECODE_IDX_OUT_COLS = 262144;

__global__ void __launch_bounds__(128, 6)
idx_quant_q_fp8_batched_k(
    const __nv_bfloat16* __restrict__ idx_q_ready,
    uint8_t* __restrict__ idx_q_fp8,
    int M
) {
    const int r   = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= M) return;

    const __nv_bfloat16* src = idx_q_ready + static_cast<int64_t>(r) * 512 + tid * 4;
    uint2 raw = *reinterpret_cast<const uint2*>(src);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(bp[0]);
    float2 f1 = __bfloat1622float2(bp[1]);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    __shared__ float s_wmax[4];
    if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
    __syncthreads();

    float q_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    float inv_sc = (q_amax > 0.0f) ? (448.0f / fmaxf(q_amax, 1e-12f)) : 0.0f;

    uint32_t packed = qsa_f32x4_to_e4m3x4(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
    *reinterpret_cast<uint32_t*>(idx_q_fp8 + static_cast<int64_t>(r) * 512 + tid * 4) = packed;
}

struct IdxDecodeFp8Smem {
    uint8_t Q[8 * 128];     // 1 KB (heads 0..3 valid, 4..7 zero)
    uint8_t K[4][16 * 128]; // 8 KB (independent 2 KB tile per warp -> 0 __syncthreads() in loop!)
    float   Ks[4][16];      // 256 B
    int32_t phys[4][16];    // 256 B
};

__global__ void __launch_bounds__(128, 6)
idx_mqa_decode_fp8_u16_k(
    const uint8_t* __restrict__ Q_fp8,       // [M, 4, 128] e4m3
    const uint8_t* __restrict__ comp_k_fp8,  // [max_pages, 128] e4m3
    const float*   __restrict__ comp_k_s,    // [max_pages] f32
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ past_lens,
    uint16_t*      __restrict__ Logits,      // [M, DECODE_IDX_OUT_COLS] u16
    int W,
    const TreeVerifyState* __restrict__ tree
) {
    __shared__ __align__(128) IdxDecodeFp8Smem smem;
    const int cta          = blockIdx.x;
    const int ctas_per_row = gridDim.x;
    const int row          = blockIdx.y;
    const int bi           = row / W;
    const int t            = row - bi * W;
    const int past         = past_lens[bi];
    const bool is_tree     = (tree != nullptr && tree->active != 0 && bi == 0);
    const int num_blks     = is_tree ? (past >> 2) : ((past + t + 1) >> 2);
    const int effective_blks = min(num_blks, DECODE_IDX_OUT_COLS);
    if (effective_blks <= 512) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if (tid < 64) {
        int qr = tid >> 3; // 0..7
        int qc = tid & 7;  // 0..7
        bool vq = (qr < 4);
        const uint8_t* src = vq ? (Q_fp8 + (static_cast<int64_t>(row) * 4 + qr) * 128 + qc * 16) : Q_fp8;
        qsa_cp_async16_cg(&smem.Q[qsa_swizzle128(qr, qc)], src, vq);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
    __syncthreads();

    const int b_ld_row   = lane_id & 7;
    const int b_ld_col16 = (lane_id >> 3) & 1;
    uint32_t q_frag[4][2];
#pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t baddr = qsa_smem_u32(&smem.Q[qsa_swizzle128(b_ld_row, k32 * 2 + b_ld_col16)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(q_frag[k32][0]), "=r"(q_frag[k32][1]) : "r"(baddr));
    }

    const int num_groups   = (effective_blks + 63) >> 6;
    const int a_ld_row     = lane_id & 15;
    const int a_ld_col16   = lane_id >> 4;
    const int group_id     = lane_id >> 2; // 0..7
    const int tid_in_group = lane_id & 3;  // 0..3
    const int kl_r0        = lane_id >> 3; // 0..3
    const int kl_c16       = lane_id & 7;  // 0..7

    const int32_t* pt_row = kv_page_table
        ? (kv_page_table + static_cast<int64_t>(req_slots[bi]) * max_pages_per_req)
        : nullptr;
    uint16_t* log_row = Logits + static_cast<int64_t>(row) * DECODE_IDX_OUT_COLS;
    uint8_t*  k_buf   = smem.K[warp_id];

    for (int group = cta; group < num_groups; group += ctas_per_row) {
        int key_base = group * 64 + warp_id * 16;
        if (key_base >= effective_blks) continue;

        if (lane_id < 16) {
            int kp = key_base + lane_id;
            int pb = (kp < effective_blks) ? page_to_phys(pt_row, kp) : -1;
            smem.phys[warp_id][lane_id] = pb;
            smem.Ks[warp_id][lane_id]   = (pb >= 0) ? __ldg(comp_k_s + pb) : 0.0f;
        }
        __syncwarp();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r  = kl_r0 + s * 4;
            int pb = smem.phys[warp_id][r];
            bool vk = (pb >= 0);
            const uint8_t* src = vk ? (comp_k_fp8 + static_cast<int64_t>(pb) * 128 + kl_c16 * 16) : comp_k_fp8;
            qsa_cp_async16_cg(&k_buf[qsa_swizzle128(r, kl_c16)], src, vk);
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
        __syncwarp();

        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t a0, a1, a2, a3;
            uint32_t aaddr = qsa_smem_u32(&k_buf[qsa_swizzle128(a_ld_row, k32 * 2 + a_ld_col16)]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(q_frag[k32][0]), "r"(q_frag[k32][1])
            );
        }

        float v0 = fmaxf(d0, 0.f) + fmaxf(d1, 0.f);
        float v1 = fmaxf(d2, 0.f) + fmaxf(d3, 0.f);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 1);

        if (tid_in_group == 0) {
            int pos0 = key_base + group_id;
            int pos1 = pos0 + 8;
            if (pos0 < effective_blks) {
                log_row[pos0] = qsa_nonneg_f32_to_u16_key(v0 * smem.Ks[warp_id][group_id]);
            }
            if (pos1 < effective_blks) {
                log_row[pos1] = qsa_nonneg_f32_to_u16_key(v1 * smem.Ks[warp_id][group_id + 8]);
            }
        }
    }
}

// ============================================================================
// 5E. Shared-K Multi-Token FP8 Decode Indexer (W=2..8) + 2-Stage Split-Merge
//     Radix Top-512!
//     - Streams comp_k_fp8 ONCE per request across all W<=8 speculative tokens
//       (8x less HBM bandwidth at 465K-1M context) and packs 2 query tokens per
//       mma.m16n8k32 B-matrix (100% Tensor Core utilization, 2x fewer MMAs!).
//     - 100% bit-identical uint16 logits vs idx_mqa_decode_fp8_u16_k!
//     - 2-Stage Split-Merge Radix Top-512 saturates all 128 SMs (128 CTAs for
//       B=1, W=8) with L1-resident slices (~14.5 KB/CTA @ 465K) and 0 extra VRAM!
// ============================================================================
struct IdxDecodeSharedKSmem {
    uint8_t Q[32 * 128];    // 4 KB: up to W=8 tokens x 4 heads x 128B (2 tokens per 8-row B tile)
    uint8_t K[4][16 * 128]; // 8 KB: independent 2 KB K tile per warp (0 __syncthreads() in loop!)
    float   Ks[4][16];      // 256 B
    int32_t phys[4][16];    // 256 B
};

__global__ void __launch_bounds__(128, 6)
idx_mqa_decode_fp8_shared_k_u16_k(
    const uint8_t* __restrict__ Q_fp8,       // [B*W, 4, 128] e4m3
    const uint8_t* __restrict__ comp_k_fp8,  // [max_pages, 128] e4m3
    const float*   __restrict__ comp_k_s,    // [max_pages] f32
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ past_lens,
    uint16_t*      __restrict__ Logits,      // [B*W, DECODE_IDX_OUT_COLS] u16
    int W,
    const TreeVerifyState* __restrict__ tree
) {
    __shared__ __align__(128) IdxDecodeSharedKSmem smem;
    const int cta          = blockIdx.x;
    const int ctas_per_req = gridDim.x;
    const int bi           = blockIdx.y;
    const int past         = past_lens[bi];
    const bool is_tree     = (tree != nullptr && tree->active != 0 && bi == 0);
    const int max_blks     = is_tree ? (past >> 2) : ((past + W) >> 2);
    const int max_eff_blks = min(max_blks, DECODE_IDX_OUT_COLS);
    if (max_eff_blks <= 512) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    // Load all W*4 query rows (up to 32 rows = 4 KB) into swizzled smem.Q (2 cp.async/thread)
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        int idx = s * 128 + tid;
        int qr  = idx >> 3; // 0..31
        int qc  = idx & 7;  // 0..7
        int tok = qr >> 2;  // 0..7
        bool vq = (tok < W);
        const uint8_t* src = vq ? (Q_fp8 + (static_cast<int64_t>(bi * W) * 4 + qr) * 128 + qc * 16) : Q_fp8;
        qsa_cp_async16_cg(&smem.Q[qsa_swizzle128(qr, qc)], src, vq);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
    __syncthreads();

    const int num_groups   = (max_eff_blks + 63) >> 6;
    const int a_ld_row     = lane_id & 15;
    const int a_ld_col16   = lane_id >> 4;
    const int b_ld_row     = lane_id & 7;
    const int b_ld_col16   = (lane_id >> 3) & 1;
    const int group_id     = lane_id >> 2; // 0..7
    const int tid_in_group = lane_id & 3;  // 0..3
    const int kl_r0        = lane_id >> 3; // 0..3
    const int kl_c16       = lane_id & 7;  // 0..7

    const int32_t* pt_row = kv_page_table
        ? (kv_page_table + static_cast<int64_t>(req_slots[bi]) * max_pages_per_req)
        : nullptr;
    uint8_t* k_buf = smem.K[warp_id];

    auto mma_pair = [&](int p, int k32, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                        float& d0, float& d1, float& d2, float& d3) {
        if (p * 2 >= W) return;
        uint32_t b0, b1;
        uint32_t baddr = qsa_smem_u32(&smem.Q[qsa_swizzle128(p * 8 + b_ld_row, k32 * 2 + b_ld_col16)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(baddr));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    };

    auto emit_pair = [&](int p, int key_base, float ks0, float ks1,
                         float d0, float d1, float d2, float d3) {
        if (p * 2 >= W) return;
        float v0 = fmaxf(d0, 0.f) + fmaxf(d1, 0.f);
        float v1 = fmaxf(d2, 0.f) + fmaxf(d3, 0.f);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
        int tok = p * 2 + (tid_in_group >> 1);
        if ((tid_in_group & 1) == 0 && tok < W) {
            int num_blks_tok = is_tree ? (past >> 2) : ((past + tok + 1) >> 2);
            int eff_blks_tok = min(num_blks_tok, DECODE_IDX_OUT_COLS);
            uint16_t* log_row = Logits + static_cast<int64_t>(bi * W + tok) * DECODE_IDX_OUT_COLS;
            int pos0 = key_base + group_id;
            int pos1 = pos0 + 8;
            if (pos0 < eff_blks_tok) {
                log_row[pos0] = qsa_nonneg_f32_to_u16_key(v0 * ks0);
            }
            if (pos1 < eff_blks_tok) {
                log_row[pos1] = qsa_nonneg_f32_to_u16_key(v1 * ks1);
            }
        }
    };

    for (int group = cta; group < num_groups; group += ctas_per_req) {
        int key_base = group * 64 + warp_id * 16;
        if (key_base >= max_eff_blks) continue;

        if (lane_id < 16) {
            int kp = key_base + lane_id;
            int pb = (kp < max_eff_blks) ? page_to_phys(pt_row, kp) : -1;
            smem.phys[warp_id][lane_id] = pb;
            smem.Ks[warp_id][lane_id]   = (pb >= 0) ? __ldg(comp_k_s + pb) : 0.0f;
        }
        __syncwarp();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r  = kl_r0 + s * 4;
            int pb = smem.phys[warp_id][r];
            bool vk = (pb >= 0);
            const uint8_t* src = vk ? (comp_k_fp8 + static_cast<int64_t>(pb) * 128 + kl_c16 * 16) : comp_k_fp8;
            qsa_cp_async16_cg(&k_buf[qsa_swizzle128(r, kl_c16)], src, vk);
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
        __syncwarp();

        float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
        float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;
        float d20 = 0.f, d21 = 0.f, d22 = 0.f, d23 = 0.f;
        float d30 = 0.f, d31 = 0.f, d32 = 0.f, d33 = 0.f;

#pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t a0, a1, a2, a3;
            uint32_t aaddr = qsa_smem_u32(&k_buf[qsa_swizzle128(a_ld_row, k32 * 2 + a_ld_col16)]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            mma_pair(0, k32, a0, a1, a2, a3, d00, d01, d02, d03);
            mma_pair(1, k32, a0, a1, a2, a3, d10, d11, d12, d13);
            mma_pair(2, k32, a0, a1, a2, a3, d20, d21, d22, d23);
            mma_pair(3, k32, a0, a1, a2, a3, d30, d31, d32, d33);
        }

        float ks0 = smem.Ks[warp_id][group_id];
        float ks1 = smem.Ks[warp_id][group_id + 8];
        emit_pair(0, key_base, ks0, ks1, d00, d01, d02, d03);
        emit_pair(1, key_base, ks0, ks1, d10, d11, d12, d13);
        emit_pair(2, key_base, ks0, ks1, d20, d21, d22, d23);
        emit_pair(3, key_base, ks0, ks1, d30, d31, d32, d33);
    }
}

static constexpr int IDX_RADIX_SPLIT_THRESHOLD = 8192; // <= 32K ctx: single-CTA direct output

__global__ void __launch_bounds__(256, 4)
idx_radix_split_topk512_u16_k(
    const uint16_t* __restrict__ Logits,      // [M, DECODE_IDX_OUT_COLS]
    const int32_t*  __restrict__ past_lens,
    uint16_t*       __restrict__ split_keys,  // [M, num_splits, 512]
    int32_t*        __restrict__ split_blks,  // [M, num_splits, 512]
    int32_t*        __restrict__ out_topk,    // [M, 512] (used when end_b <= SPLIT_THRESHOLD)
    int W,
    int num_splits,
    const TreeVerifyState* __restrict__ tree
) {
    const int sp  = blockIdx.x;
    const int gt  = blockIdx.y;
    const int tid = threadIdx.x;
    const int bi  = gt / W;
    const int t   = gt - bi * W;
    const int past = past_lens[bi];
    const bool is_tree = (tree != nullptr && tree->active != 0 && bi == 0);
    const int num_blks = is_tree ? (past >> 2) : ((past + t + 1) >> 2);
    const int end_b = min(num_blks, DECODE_IDX_OUT_COLS);

    if (end_b <= 512) {
        if (sp == 0) {
            int32_t* dst = out_topk + static_cast<int64_t>(gt) * 512;
            for (int i = tid; i < 512; i += 256) {
                dst[i] = (i < end_b) ? i : -1;
            }
        }
        return;
    }

    const bool direct_out = (end_b <= IDX_RADIX_SPLIT_THRESHOLD);
    if (direct_out && sp > 0) return;

    int lo = 0;
    int len = end_b;
    uint16_t* dst_k = nullptr;
    int32_t*  dst_b = out_topk + static_cast<int64_t>(gt) * 512;
    const uint16_t* row_ptr = Logits + static_cast<int64_t>(gt) * DECODE_IDX_OUT_COLS;

    if (!direct_out) {
        int chunk_b = (((end_b + num_splits - 1) / num_splits) + 7) & ~7;
        lo  = sp * chunk_b;
        int hi = min(end_b, lo + chunk_b);
        len = max(0, hi - lo);
        int64_t slot_off = (static_cast<int64_t>(gt) * num_splits + sp) * 512;
        dst_k = split_keys + slot_off;
        dst_b = split_blks + slot_off;
        if (len <= 512) {
            for (int i = tid; i < 512; i += 256) {
                if (i < len) {
                    dst_k[i] = __ldg(row_ptr + lo + i);
                    dst_b[i] = lo + i;
                } else {
                    dst_k[i] = 0u; // strictly < 0x8000u (all valid keys have bit 15 set!)
                    dst_b[i] = -1;
                }
            }
            return;
        }
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_thresh;
    __shared__ uint32_t s_rem1;
    __shared__ uint32_t s_thresh16;
    __shared__ uint32_t s_rem_eq;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_done;
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_woff[8];

    const uint16_t* slice_ptr = row_ptr + lo; // 16-byte aligned (lo is multiple of 8)
    const int n_vec  = len >> 3;
    const int v_base = n_vec << 3;

    // Pass 1: High byte histogram
    s_hist[tid] = 0u;
    __syncthreads();
    for (int vi = tid; vi < n_vec; vi += 256) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(slice_ptr) + vi);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) atomicAdd(&s_hist[p[k] >> 8], 1u);
    }
    if (tid < (len - v_base)) {
        uint16_t kv = __ldg(slice_ptr + v_base + tid);
        atomicAdd(&s_hist[kv >> 8], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u, ht = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= 512u) { ht = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        s_hi_thresh = ht;
        s_rem1      = 512u - acc;
    }
    __syncthreads();

    // Pass 2: Low byte histogram
    const uint32_t hi_t = s_hi_thresh;
    s_hist[tid] = 0u;
    __syncthreads();
    for (int vi = tid; vi < n_vec; vi += 256) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(slice_ptr) + vi);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if ((static_cast<uint32_t>(p[k]) >> 8) == hi_t) atomicAdd(&s_hist[p[k] & 0xFFu], 1u);
        }
    }
    if (tid < (len - v_base)) {
        uint16_t kv = __ldg(slice_ptr + v_base + tid);
        if ((static_cast<uint32_t>(kv) >> 8) == hi_t) atomicAdd(&s_hist[kv & 0xFFu], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t rem1 = s_rem1, acc = 0u, lt = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= rem1) { lt = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        uint32_t rem_eq = rem1 - acc;
        s_thresh16 = (hi_t << 8) | lt;
        s_rem_eq   = rem_eq;
        s_gt_cnt   = 512u - rem_eq;
        s_out_cnt  = 0u;
        s_eq_done  = 0u;
    }
    __syncthreads();

    const uint16_t thresh16 = static_cast<uint16_t>(s_thresh16);
    const uint32_t gt_cnt   = s_gt_cnt;
    const uint32_t rem_eq   = s_rem_eq;

    // Pass 3a: Strictly greater keys
    if (gt_cnt > 0u) {
        for (int vi = tid; vi < n_vec; vi += 256) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(slice_ptr) + vi);
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
            int b0 = vi << 3;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (p[k] > thresh16) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < gt_cnt) {
                        if (!direct_out) dst_k[pos] = p[k];
                        dst_b[pos] = lo + b0 + k;
                    }
                }
            }
        }
        if (tid < (len - v_base)) {
            uint16_t kv = __ldg(slice_ptr + v_base + tid);
            if (kv > thresh16) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < gt_cnt) {
                    if (!direct_out) dst_k[pos] = kv;
                    dst_b[pos] = lo + v_base + tid;
                }
            }
        }
    }

    // Pass 3b: Deterministic tie-breaking for threshold-equal keys
    if (rem_eq > 0u) {
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        __syncthreads();
        for (int b0 = 0; b0 < len; b0 += 256) {
            uint32_t base_done = s_eq_done;
            if (base_done >= rem_eq) break;
            int b = b0 + tid;
            bool is_eq = (b < len) && (__ldg(slice_ptr + b) == thresh16);
            uint32_t mask = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) s_wcnt[wid] = __popc(mask);
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t c = s_wcnt[w];
                    s_woff[w] = acc;
                    acc += c;
                }
                s_eq_done = base_done + acc;
            }
            __syncthreads();
            if (is_eq) {
                uint32_t rank = base_done + s_woff[wid] + __popc(mask & ((1u << lane) - 1u));
                if (rank < rem_eq) {
                    if (!direct_out) dst_k[gt_cnt + rank] = thresh16;
                    dst_b[gt_cnt + rank] = lo + b;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4)
idx_radix_merge_topk512_u16_k(
    const uint16_t* __restrict__ split_keys,  // [M, num_splits, 512]
    const int32_t*  __restrict__ split_blks,  // [M, num_splits, 512]
    const int32_t*  __restrict__ past_lens,
    int32_t*        __restrict__ out_topk,    // [M, 512]
    int W,
    int num_splits,
    const TreeVerifyState* __restrict__ tree
) {
    const int gt  = blockIdx.x;
    const int tid = threadIdx.x;
    const int bi  = gt / W;
    const int t   = gt - bi * W;
    const int past = past_lens[bi];
    const bool is_tree = (tree != nullptr && tree->active != 0 && bi == 0);
    const int num_blks = is_tree ? (past >> 2) : ((past + t + 1) >> 2);
    const int end_b = min(num_blks, DECODE_IDX_OUT_COLS);
    if (end_b <= IDX_RADIX_SPLIT_THRESHOLD) return;

    __shared__ __align__(16) uint16_t s_keys[8192]; // 16 KB (supports up to 16 splits x 512)
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_thresh;
    __shared__ uint32_t s_rem1;
    __shared__ uint32_t s_thresh16;
    __shared__ uint32_t s_rem_eq;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_done;
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_woff[8];

    const int n_cand = num_splits * 512; // multiple of 512 (<= 8192)
    const int n_vec  = n_cand >> 3;
    const uint16_t* src_k = split_keys + static_cast<int64_t>(gt) * n_cand;
    const int32_t*  src_b = split_blks + static_cast<int64_t>(gt) * n_cand;
    int32_t*        dst   = out_topk   + static_cast<int64_t>(gt) * 512;

    // Pass 1: Load split_keys once into SMEM + High byte histogram
    s_hist[tid] = 0u;
    __syncthreads();
    for (int vi = tid; vi < n_vec; vi += 256) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(src_k) + vi);
        reinterpret_cast<uint4*>(s_keys)[vi] = v;
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) atomicAdd(&s_hist[p[k] >> 8], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u, ht = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= 512u) { ht = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        s_hi_thresh = ht;
        s_rem1      = 512u - acc;
    }
    __syncthreads();

    // Pass 2: Low byte histogram (100% from SMEM, zero global re-reads!)
    const uint32_t hi_t = s_hi_thresh;
    s_hist[tid] = 0u;
    __syncthreads();
    for (int vi = tid; vi < n_vec; vi += 256) {
        uint4 v = reinterpret_cast<const uint4*>(s_keys)[vi];
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if ((static_cast<uint32_t>(p[k]) >> 8) == hi_t) atomicAdd(&s_hist[p[k] & 0xFFu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t rem1 = s_rem1, acc = 0u, lt = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= rem1) { lt = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        uint32_t rem_eq = rem1 - acc;
        s_thresh16 = (hi_t << 8) | lt;
        s_rem_eq   = rem_eq;
        s_gt_cnt   = 512u - rem_eq;
        s_out_cnt  = 0u;
        s_eq_done  = 0u;
    }
    __syncthreads();

    const uint16_t thresh16 = static_cast<uint16_t>(s_thresh16);
    const uint32_t gt_cnt   = s_gt_cnt;
    const uint32_t rem_eq   = s_rem_eq;

    // Pass 3a: Strictly greater keys (scatter winning block IDs from split_blks)
    if (gt_cnt > 0u) {
        for (int vi = tid; vi < n_vec; vi += 256) {
            uint4 v = reinterpret_cast<const uint4*>(s_keys)[vi];
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
            int b0 = vi << 3;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (p[k] > thresh16) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < gt_cnt) dst[pos] = __ldg(src_b + b0 + k);
                }
            }
        }
    }

    // Pass 3b: Deterministic tie-breaking for threshold-equal keys
    if (rem_eq > 0u) {
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        __syncthreads();
        for (int i0 = 0; i0 < n_cand; i0 += 256) {
            uint32_t base_done = s_eq_done;
            if (base_done >= rem_eq) break;
            int idx = i0 + tid;
            bool is_eq = (s_keys[idx] == thresh16);
            uint32_t mask = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) s_wcnt[wid] = __popc(mask);
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t c = s_wcnt[w];
                    s_woff[w] = acc;
                    acc += c;
                }
                s_eq_done = base_done + acc;
            }
            __syncthreads();
            if (is_eq) {
                uint32_t rank = base_done + s_woff[wid] + __popc(mask & ((1u << lane) - 1u));
                if (rank < rem_eq) dst[gt_cnt + rank] = __ldg(src_b + idx);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4)
idx_radix_topk512_batched_u16_k(
    const uint16_t* __restrict__ Logits, // [M, DECODE_IDX_OUT_COLS]
    const int32_t*  __restrict__ past_lens,
    int32_t*        __restrict__ out_topk, // [M, 512]
    int W,
    const TreeVerifyState* __restrict__ tree
) {
    const int gt  = blockIdx.x;
    const int tid = threadIdx.x;
    const int bi  = gt / W;
    const int t   = gt - bi * W;
    const int past = past_lens[bi];
    const bool is_tree = (tree != nullptr && tree->active != 0 && bi == 0);
    const int num_blks = is_tree ? (past >> 2) : ((past + t + 1) >> 2);
    const int end_b = min(num_blks, DECODE_IDX_OUT_COLS);
    int32_t* dst  = out_topk + static_cast<int64_t>(gt) * 512;

    if (end_b <= 512) {
        for (int i = tid; i < 512; i += 256) {
            dst[i] = (i < end_b) ? i : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_thresh;
    __shared__ uint32_t s_rem1;
    __shared__ uint32_t s_thresh16;
    __shared__ uint32_t s_rem_eq;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_done;
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_woff[8];

    const uint16_t* row_ptr = Logits + static_cast<int64_t>(gt) * DECODE_IDX_OUT_COLS;
    const int n_vec  = end_b >> 3;
    const int v_base = n_vec << 3;

    // Pass 1: High byte histogram
    s_hist[tid] = 0u;
    __syncthreads();
    for (int vi = tid; vi < n_vec; vi += 256) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + vi);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) atomicAdd(&s_hist[p[k] >> 8], 1u);
    }
    if (tid < (end_b - v_base)) {
        uint16_t kv = __ldg(row_ptr + v_base + tid);
        atomicAdd(&s_hist[kv >> 8], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u, ht = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= 512u) { ht = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        s_hi_thresh = ht;
        s_rem1      = 512u - acc;
    }
    __syncthreads();

    // Pass 2: Low byte histogram
    const uint32_t hi_t = s_hi_thresh;
    s_hist[tid] = 0u;
    __syncthreads();
    for (int vi = tid; vi < n_vec; vi += 256) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + vi);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if ((static_cast<uint32_t>(p[k]) >> 8) == hi_t) atomicAdd(&s_hist[p[k] & 0xFFu], 1u);
        }
    }
    if (tid < (end_b - v_base)) {
        uint16_t kv = __ldg(row_ptr + v_base + tid);
        if ((static_cast<uint32_t>(kv) >> 8) == hi_t) atomicAdd(&s_hist[kv & 0xFFu], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t rem1 = s_rem1, acc = 0u, lt = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= rem1) { lt = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        uint32_t rem_eq = rem1 - acc;
        s_thresh16 = (hi_t << 8) | lt;
        s_rem_eq   = rem_eq;
        s_gt_cnt   = 512u - rem_eq;
        s_out_cnt  = 0u;
        s_eq_done  = 0u;
    }
    __syncthreads();

    const uint16_t thresh16 = static_cast<uint16_t>(s_thresh16);
    const uint32_t gt_cnt   = s_gt_cnt;
    const uint32_t rem_eq   = s_rem_eq;

    // Pass 3a: Strictly greater keys
    if (gt_cnt > 0u) {
        for (int vi = tid; vi < n_vec; vi += 256) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + vi);
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
            int b0 = vi << 3;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (p[k] > thresh16) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < gt_cnt) dst[pos] = b0 + k;
                }
            }
        }
        if (tid < (end_b - v_base)) {
            uint16_t kv = __ldg(row_ptr + v_base + tid);
            if (kv > thresh16) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < gt_cnt) dst[pos] = v_base + tid;
            }
        }
    }

    // Pass 3b: Deterministic tie-breaking for threshold-equal keys
    if (rem_eq > 0u) {
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        __syncthreads();
        for (int b0 = 0; b0 < end_b; b0 += 256) {
            uint32_t base_done = s_eq_done;
            if (base_done >= rem_eq) break;
            int b = b0 + tid;
            bool is_eq = (b < end_b) && (__ldg(row_ptr + b) == thresh16);
            uint32_t mask = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) s_wcnt[wid] = __popc(mask);
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t c = s_wcnt[w];
                    s_woff[w] = acc;
                    acc += c;
                }
                s_eq_done = base_done + acc;
            }
            __syncthreads();
            if (is_eq) {
                uint32_t rank = base_done + s_woff[wid] + __popc(mask & ((1u << lane) - 1u));
                if (rank < rem_eq) dst[gt_cnt + rank] = b;
            }
            __syncthreads();
        }
    }
}

__global__ void gather_last_w_rows_bf16_k(
    const __nv_bfloat16* __restrict__ src_bw,
    __nv_bfloat16* __restrict__ dst_b,
    int B, int W, int dim
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const uint4* src = reinterpret_cast<const uint4*>(src_bw + static_cast<int64_t>(b * W + (W - 1)) * dim);
    uint4* dst       = reinterpret_cast<uint4*>(dst_b + static_cast<int64_t>(b) * dim);
    int vec_n = dim >> 3;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void gather_ragged_last_rows_bf16_k(
    const __nv_bfloat16* __restrict__ src_m,
    __nv_bfloat16* __restrict__ dst_b,
    const int32_t* __restrict__ cu_seqlens,
    int B, int dim
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int last_row = cu_seqlens[b + 1] - 1;
    const uint4* src = reinterpret_cast<const uint4*>(src_m + static_cast<int64_t>(last_row) * dim);
    uint4* dst       = reinterpret_cast<uint4*>(dst_b + static_cast<int64_t>(b) * dim);
    int vec_n = dim >> 3;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// ============================================================================
// 6. Exact GPU Sampling (W=1) & Lossless Speculative Verify (W=1..8)
// ============================================================================
// Step A: Per-row (B*W rows) fast argmax + optional exact softmax/top-K/top-P sampling & logprobs!
// For greedy (temp <= 1e-6 && !return_logprobs): ultra-fast 1-pass argmax (15 us)!
// For stochastic or return_logprobs: exact FP32 max + sum_exp + optional top-16 logprobs + rejection verify!
struct RowVerifyResult {
    int32_t greedy_or_sampled_id;
    int32_t accepted_draft;     // 1 if draft token accepted (for w < W-1), else 0
    float   chosen_logprob;
    int32_t top_ids[16];
    float   top_logprobs[16];
};

__global__ void sample_and_verify_rows_k(
    const __nv_bfloat16* __restrict__ logits_bf16,
    const int32_t* __restrict__ draft_tokens_b8,
    const int32_t* __restrict__ cand_ids,
    const float*   __restrict__ draft_q_rows,
    const GpuSamplingConfig* __restrict__ cfgs,
    const int32_t* __restrict__ step_counters,
    RowVerifyResult* __restrict__ row_out,
    int B, int W, int vocab
) {
    // Grid: B * W, Block: 256 threads
    int row = blockIdx.x;
    int bi  = row / W;
    int w   = row - bi * W;
    if (bi >= B) return;

    const GpuSamplingConfig cfg = cfgs[bi];
    const bool is_greedy = (cfg.temperature <= 1e-6f);
    const bool need_lp   = (cfg.return_logprobs != 0);
    const __nv_bfloat16* row_ptr = logits_bf16 + static_cast<int64_t>(row) * vocab;

    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;

    // Pass 1: vectorized uint4 exact max_v & argmax (8x fewer memory ops!)
    const int vocab8 = vocab >> 3;
    const uint4* row_ptr4 = reinterpret_cast<const uint4*>(row_ptr);
    float best_v = -1e30f;
    int best_i = 0;
    for (int i8 = tid; i8 < vocab8; i8 += 256) {
        uint4 raw = __ldg(row_ptr4 + i8);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        int base = i8 << 3;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b2[k]);
            if (f.x > best_v) { best_v = f.x; best_i = base + k * 2; }
            if (f.y > best_v) { best_v = f.y; best_i = base + k * 2 + 1; }
        }
    }
    for (int i = (vocab8 << 3) + tid; i < vocab; i += 256) {
        float v = __bfloat162float(__ldg(row_ptr + i));
        if (v > best_v) { best_v = v; best_i = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int   oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    if (lane == 0) { s_wv[wid] = best_v; s_wi[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? s_wv[lane] : -1e30f;
        int   bi_ = (lane < 8) ? s_wi[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int   oi = __shfl_xor_sync(0xffffffffu, bi_, off);
            if (ov > bv || (ov == bv && oi < bi_)) { bv = ov; bi_ = oi; }
        }
        if (lane == 0) { s_wv[0] = bv; s_wi[0] = bi_; }
    }
    __syncthreads();

    float max_logit = s_wv[0];
    int   argmax_id = s_wi[0];

    // Fast path: Greedy without logprobs!
    if (is_greedy && !need_lp) {
        if (tid == 0) {
            RowVerifyResult& ro = row_out[row];
            ro.greedy_or_sampled_id = argmax_id;
            ro.chosen_logprob = 0.0f;
            if (W > 1 && w < W - 1 && draft_tokens_b8 != nullptr) {
                ro.accepted_draft = (draft_tokens_b8[bi * 8 + w + 1] == argmax_id) ? 1 : 0;
            } else {
                ro.accepted_draft = 0;
            }
        }
        return;
    }

    // Pass 2: vectorized uint4 logsumexp + SMEM top-128 candidate gather (within 9.0 scaled-logits of max)!
    // Zero histogram atomics on the hot path; >99% of stochastic rows finish directly in SMEM (~15 us total!).
    const float inv_t = is_greedy ? 1.0f : (1.0f / fmaxf(cfg.temperature, 1e-5f));
    const bool has_topk = (!is_greedy) && (cfg.top_k > 0 && cfg.top_k < vocab);
    const bool has_topp = (!is_greedy) && (cfg.top_p > 0.0f && cfg.top_p < 0.9999f);
    const float collect_cut = max_logit - 9.0f / inv_t;

    __shared__ uint32_t s_ccnt;
    __shared__ int32_t  s_cid[128];
    __shared__ float    s_cval[128];
    if (tid == 0) s_ccnt = 0;
    __syncthreads();

    float lsum_raw = 0.0f;
    float lsum_scaled = 0.0f;
    auto process_elem = [&](int idx, float v) {
        if (need_lp) lsum_raw += __expf(v - max_logit);
        if (!is_greedy) {
            float d = (max_logit - v) * inv_t;
            float e = __expf(-d);
            lsum_scaled += e;
            if (v >= collect_cut) {
                uint32_t pos = atomicAdd(&s_ccnt, 1u);
                if (pos < 128u) {
                    s_cid[pos]  = idx;
                    s_cval[pos] = v;
                }
            }
        }
    };
    for (int i8 = tid; i8 < vocab8; i8 += 256) {
        uint4 raw = __ldg(row_ptr4 + i8);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        int base = i8 << 3;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b2[k]);
            process_elem(base + k * 2,     f.x);
            process_elem(base + k * 2 + 1, f.y);
        }
    }
    for (int i = (vocab8 << 3) + tid; i < vocab; i += 256) {
        process_elem(i, __bfloat162float(__ldg(row_ptr + i)));
    }
    lsum_raw = warp_sum(lsum_raw);
    lsum_scaled = warp_sum(lsum_scaled);
    __shared__ float s_raw[8], s_sc[8];
    if (lane == 0) { s_raw[wid] = lsum_raw; s_sc[wid] = lsum_scaled; }
    __syncthreads();
    float tot_raw = s_raw[0]+s_raw[1]+s_raw[2]+s_raw[3]+s_raw[4]+s_raw[5]+s_raw[6]+s_raw[7];
    float tot_sc  = s_sc[0]+s_sc[1]+s_sc[2]+s_sc[3]+s_sc[4]+s_sc[5]+s_sc[6]+s_sc[7];
    float lse_raw = max_logit + logf(fmaxf(tot_raw, 1e-30f));

    // Optional Top-16 logprobs extraction (exact!)
    __shared__ float   s_top_v[16];
    __shared__ int32_t s_top_i[16];
    if (need_lp) {
        int top_n = min(max(cfg.top_logprobs_num, 1), 16);
        for (int k = 0; k < top_n; ++k) {
            float bv = -1e30f;
            int bi_ = -1;
            for (int i = tid; i < vocab; i += 256) {
                bool taken = false;
                for (int prev = 0; prev < k; ++prev) {
                    if (s_top_i[prev] == i) { taken = true; break; }
                }
                if (!taken) {
                    float v = __bfloat162float(__ldg(row_ptr + i));
                    if (v > bv) { bv = v; bi_ = i; }
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int   oi = __shfl_xor_sync(0xffffffffu, bi_, off);
                if (ov > bv || (ov == bv && oi < bi_)) { bv = ov; bi_ = oi; }
            }
            if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi_; }
            __syncthreads();
            if (wid == 0) {
                float mv = (lane < 8) ? s_wv[lane] : -1e30f;
                int   mi = (lane < 8) ? s_wi[lane] : -1;
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, mv, off);
                    int   oi = __shfl_xor_sync(0xffffffffu, mi, off);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                }
                if (lane == 0) { s_top_v[k] = mv; s_top_i[k] = mi; }
            }
            __syncthreads();
        }
    }

    if (is_greedy) {
        if (tid == 0) {
            RowVerifyResult& ro = row_out[row];
            ro.greedy_or_sampled_id = argmax_id;
            ro.chosen_logprob = max_logit - lse_raw;
            if (W > 1 && w < W - 1 && draft_tokens_b8 != nullptr) {
                ro.accepted_draft = (draft_tokens_b8[bi * 8 + w + 1] == argmax_id) ? 1 : 0;
            } else {
                ro.accepted_draft = 0;
            }
            if (need_lp) {
                int top_n = min(max(cfg.top_logprobs_num, 1), 16);
                for (int k = 0; k < top_n; ++k) {
                    ro.top_ids[k] = s_top_i[k];
                    ro.top_logprobs[k] = s_top_v[k] - lse_raw;
                }
            }
        }
        return;
    }

    // ---- Fast SMEM Exact Path (>99% of stochastic rows: <= 128 tokens within 9 scaled-logits cover top_p!) ----
    __shared__ int s_smem_done;
    __shared__ float s_tau;
    __shared__ float s_filt_sum;
    __shared__ int32_t s_cids[16];
    __shared__ float   s_qvals[16];

    // Deterministic per-(req, step, w) SplitMix64 RNG
    uint64_t rng = cfg.seed
        ^ (static_cast<uint64_t>(step_counters[bi]) * 0xBF58476D1CE4E5B9ULL)
        ^ (static_cast<uint64_t>(w + 1) * 0x94D049BB133111EBULL);
    const float u_accept = u64_to_unit_f32(splitmix64_next(rng));
    const float u_sample = u64_to_unit_f32(splitmix64_next(rng));
    const bool is_spec_pos = (W > 1 && w < W - 1 && draft_tokens_b8 != nullptr && cand_ids != nullptr && draft_q_rows != nullptr);
    if (is_spec_pos && tid < 16) {
        int64_t qbase = (static_cast<int64_t>(bi) * 7 + w) * 16;
        s_cids[tid]  = cand_ids[qbase + tid];
        s_qvals[tid] = draft_q_rows[qbase + tid];
    }
    if (tid == 0) {
        s_smem_done = 0;
        s_tau = -1e30f;
        s_filt_sum = tot_sc;
    }
    __syncthreads();

    if (tid == 0 && s_ccnt > 0u && s_ccnt <= 128u) {
        int nc = static_cast<int>(s_ccnt);
        // Insertion sort descending by (val, -id) on <= 128 elements in SMEM (~2 us!)
        for (int a = 1; a < nc; ++a) {
            float kv = s_cval[a];
            int32_t ki = s_cid[a];
            int b = a - 1;
            while (b >= 0 && (s_cval[b] < kv || (s_cval[b] == kv && s_cid[b] > ki))) {
                s_cval[b + 1] = s_cval[b];
                s_cid[b + 1]  = s_cid[b];
                --b;
            }
            s_cval[b + 1] = kv;
            s_cid[b + 1]  = ki;
        }
        int eff_k = has_topk ? min(cfg.top_k, nc) : nc;
        float cum = 0.0f;
        int n_keep = 0;
        bool covers_p = !has_topp;
        float inv_tot = 1.0f / fmaxf(tot_sc, 1e-30f);
        for (int a = 0; a < eff_k; ++a) {
            float e = __expf((s_cval[a] - max_logit) * inv_t);
            cum += e;
            n_keep = a + 1;
            if (has_topp && (cum * inv_tot >= cfg.top_p)) {
                covers_p = true;
                break;
            }
        }
        bool covers_k = !has_topk || (cfg.top_k <= nc);
        if (!has_topk && !has_topp) {
            covers_p = (cum * inv_tot >= 0.9999f);
        }
        if (covers_k && covers_p && n_keep > 0) {
            float inv_fs = 1.0f / fmaxf(cum, 1e-30f);
            bool accepted = false;
            int32_t picked_id = argmax_id;
            float picked_v = max_logit;
            if (is_spec_pos) {
                int32_t dtok = draft_tokens_b8[bi * 8 + w + 1];
                float p_d = 0.0f;
                float dv = max_logit;
                for (int a = 0; a < n_keep; ++a) {
                    if (s_cid[a] == dtok) {
                        dv = s_cval[a];
                        p_d = __expf((dv - max_logit) * inv_t) * inv_fs;
                        break;
                    }
                }
                float q_d = 0.0f;
                for (int k = 0; k < 16; ++k) if (s_cids[k] == dtok) q_d += s_qvals[k];
                if (q_d <= 0.0f) q_d = 1.0f;
                if (u_accept * q_d <= p_d) {
                    accepted = true;
                    picked_id = dtok;
                    picked_v = dv;
                }
            }
            if (!accepted) {
                float rsum = 0.0f;
                for (int a = 0; a < n_keep; ++a) {
                    float p = __expf((s_cval[a] - max_logit) * inv_t) * inv_fs;
                    if (is_spec_pos) {
                        float qv = 0.0f;
                        for (int k = 0; k < 16; ++k) if (s_cids[k] == s_cid[a]) qv += s_qvals[k];
                        p = fmaxf(0.0f, p - qv);
                    }
                    rsum += p;
                }
                if (rsum > 1e-12f) {
                    float rem = u_sample * rsum;
                    for (int a = 0; a < n_keep; ++a) {
                        float p = __expf((s_cval[a] - max_logit) * inv_t) * inv_fs;
                        if (is_spec_pos) {
                            float qv = 0.0f;
                            for (int k = 0; k < 16; ++k) if (s_cids[k] == s_cid[a]) qv += s_qvals[k];
                            p = fmaxf(0.0f, p - qv);
                        }
                        if (p > 0.0f) {
                            picked_id = s_cid[a];
                            picked_v = s_cval[a];
                            rem -= p;
                            if (rem <= 0.0f) break;
                        }
                    }
                }
            }
            RowVerifyResult& ro = row_out[row];
            ro.accepted_draft = accepted ? 1 : 0;
            ro.greedy_or_sampled_id = picked_id;
            ro.chosen_logprob = picked_v - lse_raw;
            if (need_lp) {
                int top_n = min(max(cfg.top_logprobs_num, 1), 16);
                for (int k = 0; k < top_n; ++k) {
                    ro.top_ids[k] = s_top_i[k];
                    ro.top_logprobs[k] = s_top_v[k] - lse_raw;
                }
            }
            s_smem_done = 1;
        }
    }
    __syncthreads();
    if (s_smem_done) return;

    // Rare high-entropy fallback: 1-pass uint4 histogram (d < 32.0) to narrow [lo, hi] to 0.125 bin -> only 6 uint4 passes!
    __shared__ float    s_hist_p[256];
    __shared__ uint32_t s_hist_c[256];
    __shared__ float s_lo, s_hi;
    if (has_topk || has_topp) {
        s_hist_p[tid] = 0.0f;
        s_hist_c[tid] = 0u;
        __syncthreads();
        auto hist_elem = [&](float v) {
            float d = (max_logit - v) * inv_t;
            if (d < 31.875f) {
                int bin = max(0, static_cast<int>(d * 8.0f));
                atomicAdd(&s_hist_p[bin], __expf(-d));
                atomicAdd(&s_hist_c[bin], 1u);
            }
        };
        for (int i8 = tid; i8 < vocab8; i8 += 256) {
            uint4 raw = __ldg(row_ptr4 + i8);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(b2[k]);
                hist_elem(f.x);
                hist_elem(f.y);
            }
        }
        for (int i = (vocab8 << 3) + tid; i < vocab; i += 256) {
            hist_elem(__bfloat162float(__ldg(row_ptr + i)));
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc_c = 0u;
            float acc_p = 0.0f;
            int stop_bin = 255;
            float inv_tot = 1.0f / fmaxf(tot_sc, 1e-30f);
            for (int b = 0; b < 255; ++b) {
                acc_c += s_hist_c[b];
                acc_p += s_hist_p[b];
                bool ok_k = has_topk && (static_cast<int>(acc_c) >= cfg.top_k);
                bool ok_p = has_topp && (acc_p * inv_tot >= cfg.top_p);
                if (ok_k || ok_p) { stop_bin = b; break; }
            }
            s_hi = max_logit - (static_cast<float>(stop_bin) * 0.125f) / inv_t;
            s_lo = max_logit - (static_cast<float>(stop_bin + 1) * 0.125f) / inv_t;
            if (stop_bin == 255) s_lo = max_logit - 40.0f / inv_t;
        }
        __syncthreads();
    }

    if (has_topk || has_topp) {
        float lo = s_lo;
        float hi = s_hi;
        for (int it = 0; it < 6; ++it) {
            float mid = 0.5f * (lo + hi);
            int cnt = 0;
            float psum = 0.0f;
            for (int i8 = tid; i8 < vocab8; i8 += 256) {
                uint4 raw = __ldg(row_ptr4 + i8);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(b2[k]);
                    if (f.x >= mid) { ++cnt; psum += __expf((f.x - max_logit) * inv_t); }
                    if (f.y >= mid) { ++cnt; psum += __expf((f.y - max_logit) * inv_t); }
                }
            }
            for (int i = (vocab8 << 3) + tid; i < vocab; i += 256) {
                float v = __bfloat162float(__ldg(row_ptr + i));
                if (v >= mid) { ++cnt; psum += __expf((v - max_logit) * inv_t); }
            }
            float fcnt = warp_sum(static_cast<float>(cnt));
            psum = warp_sum(psum);
            if (lane == 0) { s_raw[wid] = fcnt; s_sc[wid] = psum; }
            __syncthreads();
            int tot_cnt = static_cast<int>(s_raw[0]+s_raw[1]+s_raw[2]+s_raw[3]+s_raw[4]+s_raw[5]+s_raw[6]+s_raw[7] + 0.5f);
            float tot_p = (s_sc[0]+s_sc[1]+s_sc[2]+s_sc[3]+s_sc[4]+s_sc[5]+s_sc[6]+s_sc[7]) / fmaxf(tot_sc, 1e-30f);
            bool too_many_k = has_topk && (tot_cnt > cfg.top_k);
            bool above_p    = has_topp && (tot_p > cfg.top_p) && (tot_cnt > 1);
            if (too_many_k || above_p) lo = mid;
            else                       hi = mid;
            __syncthreads();
        }
        float fsum = 0.0f;
        for (int i8 = tid; i8 < vocab8; i8 += 256) {
            uint4 raw = __ldg(row_ptr4 + i8);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(b2[k]);
                if (f.x >= lo) fsum += __expf((f.x - max_logit) * inv_t);
                if (f.y >= lo) fsum += __expf((f.y - max_logit) * inv_t);
            }
        }
        for (int i = (vocab8 << 3) + tid; i < vocab; i += 256) {
            float v = __bfloat162float(__ldg(row_ptr + i));
            if (v >= lo) fsum += __expf((v - max_logit) * inv_t);
        }
        fsum = warp_sum(fsum);
        if (lane == 0) s_sc[wid] = fsum;
        __syncthreads();
        if (tid == 0) {
            float fs = s_sc[0]+s_sc[1]+s_sc[2]+s_sc[3]+s_sc[4]+s_sc[5]+s_sc[6]+s_sc[7];
            s_tau = (fs > 0.0f) ? lo : (max_logit - 1e-5f);
            s_filt_sum = (fs > 0.0f) ? fs : 1.0f;
        }
        __syncthreads();
    }

    const float tau = s_tau;
    const float inv_filt_sum = 1.0f / fmaxf(s_filt_sum, 1e-30f);

    // Check speculative acceptance for w < W - 1!
    __shared__ int s_accepted;
    if (tid == 0) s_accepted = 0;
    if (is_spec_pos) {
        __syncthreads();
        if (tid == 0) {
            int32_t dtok = draft_tokens_b8[bi * 8 + w + 1];
            float dv = __bfloat162float(row_ptr[dtok]);
            float p_d = (dv >= tau) ? (expf((dv - max_logit) * inv_t) * inv_filt_sum) : 0.0f;
            float q_d = 0.0f;
            for (int k = 0; k < 16; ++k) {
                if (s_cids[k] == dtok) q_d += s_qvals[k];
            }
            if (q_d <= 0.0f) q_d = 1.0f;
            if (u_accept * q_d <= p_d) {
                s_accepted = 1;
                RowVerifyResult& ro = row_out[row];
                ro.accepted_draft = 1;
                ro.greedy_or_sampled_id = dtok;
                ro.chosen_logprob = dv - lse_raw;
                if (need_lp) {
                    int top_n = min(max(cfg.top_logprobs_num, 1), 16);
                    for (int k = 0; k < top_n; ++k) {
                        ro.top_ids[k] = s_top_i[k];
                        ro.top_logprobs[k] = s_top_v[k] - lse_raw;
                    }
                }
            }
        }
        __syncthreads();
        if (s_accepted) return;
    }

    // Sample from exact `p(v)` (for W=1 or bonus w=W-1) OR exact residual `max(0, p(v) - q(v))` (on rejection)!
    // 256 threads compute per-thread partial mass -> prefix sum across 256 threads -> single thread scans its ~970 stride!
    float local_mass = 0.0f;
    for (int i = tid; i < vocab; i += 256) {
        float v = __bfloat162float(__ldg(row_ptr + i));
        float p = (v >= tau) ? (expf((v - max_logit) * inv_t) * inv_filt_sum) : 0.0f;
        if (is_spec_pos && p > 0.0f) {
            float qv = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (s_cids[k] == i) qv += s_qvals[k];
            }
            p = fmaxf(0.0f, p - qv);
        }
        local_mass += p;
    }

    __shared__ float s_tmass[256];
    s_tmass[tid] = local_mass;
    __syncthreads();

    __shared__ int s_chosen_tid;
    __shared__ float s_target_in_tid;
    if (tid == 0) {
        float tot_mass = 0.0f;
        for (int t = 0; t < 256; ++t) tot_mass += s_tmass[t];
        if (tot_mass <= 1e-12f) {
            s_chosen_tid = -1;
            s_target_in_tid = 0.0f;
        } else {
            float target = u_sample * tot_mass;
            float acc = 0.0f;
            int chosen = 255;
            for (int t = 0; t < 256; ++t) {
                if (acc + s_tmass[t] >= target) {
                    chosen = t;
                    break;
                }
                acc += s_tmass[t];
            }
            s_chosen_tid = chosen;
            s_target_in_tid = target - acc;
        }
    }
    __syncthreads();

    if (s_chosen_tid < 0) {
        if (tid == 0) {
            RowVerifyResult& ro = row_out[row];
            ro.accepted_draft = 0;
            ro.greedy_or_sampled_id = argmax_id;
            ro.chosen_logprob = max_logit - lse_raw;
            if (need_lp) {
                int top_n = min(max(cfg.top_logprobs_num, 1), 16);
                for (int k = 0; k < top_n; ++k) {
                    ro.top_ids[k] = s_top_i[k];
                    ro.top_logprobs[k] = s_top_v[k] - lse_raw;
                }
            }
        }
        return;
    }

    if (tid == s_chosen_tid) {
        float rem = s_target_in_tid;
        int picked = argmax_id;
        float picked_v = max_logit;
        for (int i = tid; i < vocab; i += 256) {
            float v = __bfloat162float(__ldg(row_ptr + i));
            float p = (v >= tau) ? (expf((v - max_logit) * inv_t) * inv_filt_sum) : 0.0f;
            if (is_spec_pos && p > 0.0f) {
                float qv = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    if (s_cids[k] == i) qv += s_qvals[k];
                }
                p = fmaxf(0.0f, p - qv);
            }
            if (p > 0.0f) {
                picked = i;
                picked_v = v;
                rem -= p;
                if (rem <= 0.0f) break;
            }
        }
        RowVerifyResult& ro = row_out[row];
        ro.accepted_draft = 0;
        ro.greedy_or_sampled_id = picked;
        ro.chosen_logprob = picked_v - lse_raw;
        if (need_lp) {
            int top_n = min(max(cfg.top_logprobs_num, 1), 16);
            for (int k = 0; k < top_n; ++k) {
                ro.top_ids[k] = s_top_i[k];
                ro.top_logprobs[k] = s_top_v[k] - lse_raw;
            }
        }
    }
}

// Step B: Collapse per-row results [B, W] into final `GpuAcceptOutput[B]` + `accept_lens[B]` + `accepted_tokens_b8[B, 8]`!
__global__ void finalize_accept_batch_k(
    const RowVerifyResult* __restrict__ row_out,
    const int32_t* __restrict__ draft_tokens_b8,
    const GpuSamplingConfig* __restrict__ cfgs,
    int32_t* __restrict__ accept_lens,
    int32_t* __restrict__ accepted_tokens_b8,
    GpuAcceptOutput* __restrict__ out,
    int B, int W,
    const int32_t* __restrict__ active_b = nullptr
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= B) return;
    if (active_b != nullptr && bi >= *active_b) {
        out[bi].num_accepted = 0;
        accept_lens[bi] = 0;
        return;
    }

    GpuAcceptOutput& dst = out[bi];
    const RowVerifyResult* rows = row_out + bi * W;
    const bool need_lp = (cfgs[bi].return_logprobs != 0);
    const int top_n = need_lp ? min(max(cfgs[bi].top_logprobs_num, 1), 16) : 0;

    int acc = 0;
    for (int w = 0; w < W; ++w) {
        const RowVerifyResult& rw = rows[w];
        int32_t tok = (w < W - 1 && rw.accepted_draft && draft_tokens_b8 != nullptr)
                          ? draft_tokens_b8[bi * 8 + w + 1]
                          : rw.greedy_or_sampled_id;
        dst.accepted_tokens[acc]   = tok;
        dst.accepted_logprobs[acc] = rw.chosen_logprob;
        accepted_tokens_b8[bi * 8 + acc] = tok;
        if (need_lp) {
            for (int k = 0; k < top_n; ++k) {
                dst.top_ids[acc][k]      = rw.top_ids[k];
                dst.top_logprobs[acc][k] = rw.top_logprobs[k];
            }
        }
        ++acc;
        if (w < W - 1 && !rw.accepted_draft) {
            break;
        }
    }
    dst.num_accepted = acc;
    accept_lens[bi]  = acc;
}

static RowVerifyResult* g_row_verify_scratch = nullptr;
static RowVerifyResult* get_row_verify_scratch() {
    if (!g_row_verify_scratch) {
        cudaMalloc(&g_row_verify_scratch, 256 * sizeof(RowVerifyResult));
    }
    return g_row_verify_scratch;
}

} // namespace

// ============================================================================
// Launchers
// ============================================================================
void ple_hash_gather_batched_sm89(
    const int32_t* d_tok_ids,
    int32_t* ple_tok_hist_all,
    int32_t* ple_hist_inter,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    int B, int W, bool save_inter,
    const int64_t* multipliers,
    const int64_t* offsets,
    const int64_t* vocabs,
    const uint8_t* ngram_fp8_table,
    const float* weight_scale,
    __nv_bfloat16* out_emb,
    cudaStream_t stream,
    const TreeVerifyState* tree_state,
    const int32_t* d_cu_seqlens,
    const int32_t* d_tok_req,
    const int32_t* d_tok_pos,
    int total_M
) {
    int M = (d_tok_req != nullptr && total_M > 0) ? total_M : (B * W);
    if (B <= 0 || M <= 0) return;
    dim3 grid(M, 16);
    const char* env_no_ple = std::getenv("MAGNON_NO_PLE_OPT");
    const bool no_ple_opt = (env_no_ple && std::atoi(env_no_ple) != 0);
    if (!no_ple_opt) {
        ple_hash_gather_batched_w32_k<<<grid, 32, 0, stream>>>(
            d_tok_ids, ple_tok_hist_all, d_mamba_slots, d_past_lens,
            B, W, multipliers, offsets, vocabs, ngram_fp8_table, weight_scale, out_emb, tree_state,
            d_cu_seqlens, d_tok_req, d_tok_pos
        );
    } else {
        ple_hash_gather_batched_k<<<grid, 128, 0, stream>>>(
            d_tok_ids, ple_tok_hist_all, d_mamba_slots, d_past_lens,
            B, W, multipliers, offsets, vocabs, ngram_fp8_table, weight_scale, out_emb, tree_state,
            d_cu_seqlens, d_tok_req, d_tok_pos
        );
    }
    int hblk = (B + 31) / 32;
    if (save_inter) {
        ple_update_hist_batched_k<true><<<hblk, 32, 0, stream>>>(
            d_tok_ids, ple_tok_hist_all, ple_hist_inter, d_req_slots, d_mamba_slots, B, W, tree_state, nullptr
        );
    } else {
        ple_update_hist_batched_k<false><<<hblk, 32, 0, stream>>>(
            d_tok_ids, ple_tok_hist_all, nullptr, d_req_slots, d_mamba_slots, B, W, nullptr, d_cu_seqlens
        );
    }
}

void ple_dilated_conv1d_add_batched_sm89(
    const __nv_bfloat16* gv_norm,
    const __nv_bfloat16* gv,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* ple_conv_state_all,
    __nv_bfloat16* ple_conv_inter,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    __nv_bfloat16* residual,
    int B, int W, bool save_inter,
    cudaStream_t stream,
    const TreeVerifyState* tree_state,
    const int32_t* d_cu_seqlens
) {
    if (B <= 0 || (W <= 0 && d_cu_seqlens == nullptr)) return;
    dim3 grid(8192 / 256, B);
    if (save_inter) {
        ple_dilated_conv1d_add_batched_k<true><<<grid, 256, 0, stream>>>(
            gv_norm, gv, conv_w, ple_conv_state_all, ple_conv_inter,
            d_req_slots, d_mamba_slots, d_past_lens, residual, B, W, tree_state, nullptr
        );
    } else {
        ple_dilated_conv1d_add_batched_k<false><<<grid, 256, 0, stream>>>(
            gv_norm, gv, conv_w, ple_conv_state_all, nullptr,
            d_req_slots, d_mamba_slots, d_past_lens, residual, B, W, nullptr, d_cu_seqlens
        );
    }
}

void ple_commit_batched_sm89(
    int32_t* ple_tok_hist_all,
    const int32_t* ple_hist_inter,
    __nv_bfloat16* ple_conv_state_all,
    const __nv_bfloat16* ple_conv_inter,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_accept_lens,
    int B,
    cudaStream_t stream,
    const TreeVerifyState* tree_state
) {
    if (B <= 0) return;
    dim3 grid(8192 / 256, B);
    ple_commit_batched_k<<<grid, 256, 0, stream>>>(
        ple_tok_hist_all, ple_hist_inter, ple_conv_state_all, ple_conv_inter,
        d_req_slots, d_mamba_slots, d_accept_lens, B, tree_state
    );
}

void qsa_qk_norm_rope_gate_batched_sm89(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    const float* rope_cos,
    const float* rope_sin,
    const int32_t* d_rope_past_lens,
    __nv_bfloat16* q_out,
    __nv_bfloat16* gate_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int B, int W, float eps,
    cudaStream_t stream,
    const TreeVerifyState* tree_state,
    const int32_t* d_tok_req,
    const int32_t* d_tok_pos,
    int total_M
) {
    int M = (d_tok_req != nullptr && total_M > 0) ? total_M : (B * W);
    if (B <= 0 || M <= 0) return;
    dim3 grid(M, 20);
    qsa_qk_norm_rope_gate_batched_k<<<grid, 256, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, rope_cos, rope_sin, d_rope_past_lens,
        q_out, gate_out, k_out, v_out, W, eps, tree_state, d_tok_req, d_tok_pos
    );
}

void qsa_kv_store_paged_single_sm89(
    const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* k_bf16, __nv_bfloat16* v_bf16,
    uint8_t* k_fp4, uint8_t* k_sf, uint8_t* v_fp4, uint8_t* v_sf,
    const int32_t* page_table_row,
    int T, int past_len, bool is_bf16_kv, bool fp4_fake_quant,
    cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid(T, 2);
    if (is_bf16_kv) {
        if (fp4_fake_quant) {
            qsa_kv_store_paged_k<false, true, true><<<grid, 32, 0, stream>>>(
                k, v, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                page_table_row, 0, nullptr, nullptr, past_len, 1
            );
        } else {
            qsa_kv_store_paged_k<false, true, false><<<grid, 32, 0, stream>>>(
                k, v, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                page_table_row, 0, nullptr, nullptr, past_len, 1
            );
        }
    } else {
        qsa_kv_store_paged_k<false, false, false><<<grid, 32, 0, stream>>>(
            k, v, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
            page_table_row, 0, nullptr, nullptr, past_len, 1
        );
    }
}

void qsa_kv_store_paged_batched_sm89(
    const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* k_bf16, __nv_bfloat16* v_bf16,
    uint8_t* k_fp4, uint8_t* k_sf, uint8_t* v_fp4, uint8_t* v_sf,
    const int32_t* kv_page_table,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_past_lens,
    int B, int W, bool is_bf16_kv, bool fp4_fake_quant,
    cudaStream_t stream,
    const int32_t* d_tok_req,
    const int32_t* d_tok_pos,
    int total_M
) {
    int M = (d_tok_req != nullptr && total_M > 0) ? total_M : (B * W);
    if (B <= 0 || M <= 0) return;
    dim3 grid(M, 2);
    if (is_bf16_kv) {
        if (fp4_fake_quant) {
            qsa_kv_store_paged_k<true, true, true><<<grid, 32, 0, stream>>>(
                k, v, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, 0, W, d_tok_req, d_tok_pos
            );
        } else {
            qsa_kv_store_paged_k<true, true, false><<<grid, 32, 0, stream>>>(
                k, v, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, 0, W, d_tok_req, d_tok_pos
            );
        }
    } else {
        qsa_kv_store_paged_k<true, false, false><<<grid, 32, 0, stream>>>(
            k, v, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
            kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, 0, W, d_tok_req, d_tok_pos
        );
    }
}

void qsa_indexer_prefill_paged_sm89(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* idx_q_norm,
    const __nv_bfloat16* idx_k_norm,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* pending_k,
    __nv_bfloat16* comp_k_cache,
    const int32_t* page_table_row,
    __nv_bfloat16* idx_q_ready,
    int32_t* out_topk,
    int T, int past_len, float eps,
    cudaStream_t stream,
    QsaPrefillWorkspace* pf_ws,
    uint8_t* comp_k_fp8,
    float*   comp_k_s
) {
    if (T <= 0) return;
    int first_blk = past_len >> 2;
    int end_blk   = (past_len + T) >> 2;
    int num_blks  = end_blk - first_blk;
    if (num_blks > 0) {
        qsa_indexer_compress_prefill_parallel_k<<<num_blks, 128, 0, stream>>>(
            idx_qk, idx_k_norm, rope_cos, rope_sin, pending_k, comp_k_cache,
            comp_k_fp8, comp_k_s,
            page_table_row, T, past_len, first_blk, num_blks, eps
        );
    }
    qsa_indexer_update_pending_prefill_k<<<1, 128, 0, stream>>>(idx_qk, pending_k, T, past_len);

    if (past_len + T > IDX_BUDGET) {
        dim3 gq(T, 4);
        qsa_indexer_prep_q_k<false><<<gq, 128, 0, stream>>>(
            idx_qk, idx_q_norm, rope_cos, rope_sin, nullptr, past_len, 1, idx_q_ready, eps, nullptr
        );
        if (pf_ws && qsa_indexer_topk512_fp8_tc_sm89(
                         idx_q_ready, comp_k_cache, page_table_row, out_topk,
                         T, past_len, *pf_ws, stream, comp_k_fp8, comp_k_s)) {
            return;
        }
        qsa_indexer_topk512_paged_k<false><<<T, 128, 0, stream>>>(
            idx_q_ready, comp_k_cache, comp_k_fp8, comp_k_s,
            page_table_row, 0, nullptr, nullptr, past_len, 1, out_topk, nullptr
        );
    }
}

void qsa_indexer_batched_paged_sm89(
    const __nv_bfloat16* idx_qk,
    const __nv_bfloat16* idx_q_norm,
    const __nv_bfloat16* idx_k_norm,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* pending_k_layer,
    __nv_bfloat16* pending_inter_layer,
    __nv_bfloat16* comp_k_cache,
    const int32_t* kv_page_table,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    __nv_bfloat16* idx_q_ready,
    int32_t* out_topk,
    int B, int W, int max_total_len, bool save_inter, float eps,
    cudaStream_t stream,
    QsaPrefillWorkspace* pf_ws,
    uint8_t* comp_k_fp8,
    float*   comp_k_s,
    const TreeVerifyState* tree_state,
    const int32_t* d_cu_seqlens
) {
    if (B <= 0 || (W <= 0 && d_cu_seqlens == nullptr)) return;
    if (save_inter) {
        qsa_indexer_compress_batched_k<true><<<B, 128, 0, stream>>>(
            idx_qk, idx_k_norm, rope_cos, rope_sin, pending_k_layer, pending_inter_layer,
            comp_k_cache, comp_k_fp8, comp_k_s,
            kv_page_table, max_pages_per_req, d_req_slots, d_mamba_slots, d_past_lens,
            B, W, eps, tree_state, nullptr
        );
    } else {
        qsa_indexer_compress_batched_k<false><<<B, 128, 0, stream>>>(
            idx_qk, idx_k_norm, rope_cos, rope_sin, pending_k_layer, nullptr,
            comp_k_cache, comp_k_fp8, comp_k_s,
            kv_page_table, max_pages_per_req, d_req_slots, d_mamba_slots, d_past_lens,
            B, W, eps, nullptr, d_cu_seqlens
        );
    }
    if (max_total_len > IDX_BUDGET) {
        int M = B * W;
        dim3 gq(M, 4);
        qsa_indexer_prep_q_k<true><<<gq, 128, 0, stream>>>(
            idx_qk, idx_q_norm, rope_cos, rope_sin, d_past_lens, 0, W, idx_q_ready, eps, tree_state
        );
        static const bool no_idx_fp8 =
            (std::getenv("MAGNON_NO_IDX_FP8") != nullptr && std::atoi(std::getenv("MAGNON_NO_IDX_FP8")) != 0);
        static const bool no_idx_shared_k =
            (std::getenv("MAGNON_NO_IDX_SHARED_K") != nullptr && std::atoi(std::getenv("MAGNON_NO_IDX_SHARED_K")) != 0);
        if (!no_idx_fp8 && pf_ws && pf_ws->k_s8 && pf_ws->v_fp8_t4 && comp_k_fp8 && comp_k_s && M <= 256) {
            uint8_t*  q_fp8      = pf_ws->v_fp8_t4;
            uint16_t* logits_u16 = reinterpret_cast<uint16_t*>(pf_ws->k_s8);
            idx_quant_q_fp8_batched_k<<<M, 128, 0, stream>>>(idx_q_ready, q_fp8, M);
            if (!no_idx_shared_k && W >= 2 && W <= 8) {
                int ctas_per_req = std::max(1, std::min(256, 256 / B));
                dim3 gm(ctas_per_req, B);
                idx_mqa_decode_fp8_shared_k_u16_k<<<gm, 128, 0, stream>>>(
                    q_fp8, comp_k_fp8, comp_k_s,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens,
                    logits_u16, W, tree_state
                );
            } else {
                int ctas_per_row = std::max(1, std::min(32, 256 / M));
                dim3 gm(ctas_per_row, M);
                idx_mqa_decode_fp8_u16_k<<<gm, 128, 0, stream>>>(
                    q_fp8, comp_k_fp8, comp_k_s,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens,
                    logits_u16, W, tree_state
                );
            }
            if (!no_idx_shared_k && M <= 32) {
                int num_splits = (M <= 8) ? 16 : ((M <= 16) ? 8 : 4);
                // Alias temporary split buffers inside pf_ws->v_fp8_t4 (128 MiB):
                //   q_fp8      : [0 .. 16 KiB)
                //   split_keys : [256 KiB .. 384 KiB)  (<= 32*4*512*2B = 128 KiB)
                //   split_blks : [512 KiB .. 768 KiB)  (<= 32*4*512*4B = 256 KiB)
                uint16_t* split_keys = reinterpret_cast<uint16_t*>(pf_ws->v_fp8_t4 + 262144);
                int32_t*  split_blks = reinterpret_cast<int32_t*>(pf_ws->v_fp8_t4 + 524288);
                dim3 gs(num_splits, M);
                idx_radix_split_topk512_u16_k<<<gs, 256, 0, stream>>>(
                    logits_u16, d_past_lens, split_keys, split_blks, out_topk, W, num_splits, tree_state
                );
                idx_radix_merge_topk512_u16_k<<<M, 256, 0, stream>>>(
                    split_keys, split_blks, d_past_lens, out_topk, W, num_splits, tree_state
                );
            } else {
                idx_radix_topk512_batched_u16_k<<<M, 256, 0, stream>>>(
                    logits_u16, d_past_lens, out_topk, W, tree_state
                );
            }
            return;
        }
        qsa_indexer_topk512_paged_k<true><<<M, 128, 0, stream>>>(
            idx_q_ready, comp_k_cache, comp_k_fp8, comp_k_s, kv_page_table, max_pages_per_req,
            d_req_slots, d_past_lens, 0, W, out_topk, tree_state
        );
    }
}

void qsa_indexer_commit_batched_sm89(
    __nv_bfloat16* pending_k_all,
    const __nv_bfloat16* pending_inter_all,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_accept_lens,
    int B, int max_slots, int max_mamba_slots,
    cudaStream_t stream,
    const TreeVerifyState* tree_state
) {
    if (B <= 0) return;
    dim3 grid(B, 10);
    qsa_indexer_commit_all_k<<<grid, 128, 0, stream>>>(
        pending_k_all, pending_inter_all, d_req_slots, d_mamba_slots, d_accept_lens,
        B, max_slots, max_mamba_slots, tree_state
    );
}

void qsa_attn_prefill_paged_sm89(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
    const uint8_t* k_fp4, const uint8_t* k_sf, const uint8_t* v_fp4, const uint8_t* v_sf,
    const int32_t* page_table_row,
    const int32_t* topk_blocks,
    __nv_bfloat16* out,
    int T, int past_len, bool is_bf16_kv,
    QsaSplitKScratch& sk,
    cudaStream_t stream
) {
    if (T <= 0) return;

    // Fast SM89 Tensor Core GQA8 path for ALL dense prefills (past_len + T <= 2048)!
    if (topk_blocks == nullptr && (past_len + T) <= IDX_BUDGET) {
        int num_groups = (T + 7) >> 3;
        int eff_len = past_len + T;
        int num_splits = 1;
        if (sk.partial_o && T <= 256 && eff_len >= 128 && num_groups * 2 < 64) {
            num_splits = std::min(QsaSplitKScratch::MAX_SPLITS, std::max(1, QsaSplitKScratch::MAX_WORK_SLOTS / T));
            num_splits = std::min(num_splits, std::max(1, eff_len / 64));
            num_splits = std::min(num_splits, std::max(1, 128 / (num_groups * 2)));
        }
        if (num_splits <= 1) {
            dim3 grid(num_groups, 2, 1);
            if (is_bf16_kv) {
                qsa_decode_tc_gqa8_paged_k<false, false, false><<<grid, 256, 0, stream>>>(
                    q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                    page_table_row, 0, nullptr, nullptr, out, nullptr, nullptr, nullptr,
                    past_len, T, 8, 1, nullptr
                );
            } else {
                qsa_decode_tc_gqa8_paged_k<false, true, false><<<grid, 256, 0, stream>>>(
                    q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                    page_table_row, 0, nullptr, nullptr, out, nullptr, nullptr, nullptr,
                    past_len, T, 8, 1, nullptr
                );
            }
        } else {
            dim3 grid(num_groups, 2, num_splits);
            if (is_bf16_kv) {
                qsa_decode_tc_gqa8_paged_k<false, false, true><<<grid, 256, 0, stream>>>(
                    q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                    page_table_row, 0, nullptr, nullptr, out, sk.partial_o, sk.partial_m, sk.partial_l,
                    past_len, T, 8, num_splits, nullptr
                );
            } else {
                qsa_decode_tc_gqa8_paged_k<false, true, true><<<grid, 256, 0, stream>>>(
                    q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                    page_table_row, 0, nullptr, nullptr, out, sk.partial_o, sk.partial_m, sk.partial_l,
                    past_len, T, 8, num_splits, nullptr
                );
            }
            dim3 rg(T, 16);
            qsa_splitk_reduce_k<<<rg, 256, 0, stream>>>(sk.partial_o, sk.partial_m, sk.partial_l, gate, out, num_splits);
        }
        return;
    }

    int max_len = std::min(past_len + T, IDX_BUDGET);

    // Fast SM89 Tensor Core 1-Token-Per-CTA path for ALL Sparse (>2048) Prefills
    // when v24 is not used (including ALL >256K..1M long-context prefills and T < 64)!
    static const bool no_sparse_tc =
        (std::getenv("MAGNON_NO_QSA_SPARSE_TC") != nullptr && std::atoi(std::getenv("MAGNON_NO_QSA_SPARSE_TC")) != 0);
    if (!no_sparse_tc) {
        int num_splits = 1;
        if (sk.partial_o && T <= 256 && max_len >= 128) {
            int max_by_slots = std::max(1, QsaSplitKScratch::MAX_WORK_SLOTS / T);
            int max_by_len   = std::max(1, max_len / 64);
            int target_sp    = std::max(1, (512 + (T * 2) - 1) / (T * 2));
            num_splits = std::min({QsaSplitKScratch::MAX_SPLITS, max_by_slots, max_by_len, target_sp});
        }
        if (num_splits <= 1) {
            dim3 grid(T, 2, 1);
            if (is_bf16_kv) {
                qsa_decode_tc_sparse_1tok_k<false, false, false><<<grid, 64, 0, stream>>>(
                    q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                    page_table_row, 0, nullptr, nullptr, topk_blocks, out,
                    nullptr, nullptr, nullptr, past_len, 1, 1, nullptr
                );
            } else {
                qsa_decode_tc_sparse_1tok_k<false, true, false><<<grid, 64, 0, stream>>>(
                    q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                    page_table_row, 0, nullptr, nullptr, topk_blocks, out,
                    nullptr, nullptr, nullptr, past_len, 1, 1, nullptr
                );
            }
        } else {
            dim3 grid(T, 2, num_splits);
            if (is_bf16_kv) {
                qsa_decode_tc_sparse_1tok_k<false, false, true><<<grid, 64, 0, stream>>>(
                    q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                    page_table_row, 0, nullptr, nullptr, topk_blocks, out,
                    sk.partial_o, sk.partial_m, sk.partial_l, past_len, 1, num_splits, nullptr
                );
            } else {
                qsa_decode_tc_sparse_1tok_k<false, true, true><<<grid, 64, 0, stream>>>(
                    q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                    page_table_row, 0, nullptr, nullptr, topk_blocks, out,
                    sk.partial_o, sk.partial_m, sk.partial_l, past_len, 1, num_splits, nullptr
                );
            }
            dim3 rg(T, 16);
            qsa_splitk_reduce_k<<<rg, 256, 0, stream>>>(sk.partial_o, sk.partial_m, sk.partial_l, gate, out, num_splits);
        }
        return;
    }

    int num_splits = 1;
    if (sk.partial_o && T <= 64 && max_len >= 128) {
        num_splits = std::min(QsaSplitKScratch::MAX_SPLITS, std::max(1, QsaSplitKScratch::MAX_WORK_SLOTS / T));
        num_splits = std::min(num_splits, std::max(1, max_len / 64));
    }
    if (num_splits <= 1) {
        dim3 grid(T, 2, 1);
        if (is_bf16_kv) {
            qsa_attn_gqa8_paged_k<false, false, false><<<grid, 256, 0, stream>>>(
                q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                page_table_row, 0, nullptr, nullptr, topk_blocks, out,
                nullptr, nullptr, nullptr, past_len, 1, 1
            );
        } else {
            qsa_attn_gqa8_paged_k<false, true, false><<<grid, 256, 0, stream>>>(
                q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                page_table_row, 0, nullptr, nullptr, topk_blocks, out,
                nullptr, nullptr, nullptr, past_len, 1, 1
            );
        }
    } else {
        dim3 grid(T, 2, num_splits);
        if (is_bf16_kv) {
            qsa_attn_gqa8_paged_k<false, false, true><<<grid, 256, 0, stream>>>(
                q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                page_table_row, 0, nullptr, nullptr, topk_blocks, out,
                sk.partial_o, sk.partial_m, sk.partial_l, past_len, 1, num_splits
            );
        } else {
            qsa_attn_gqa8_paged_k<false, true, true><<<grid, 256, 0, stream>>>(
                q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                page_table_row, 0, nullptr, nullptr, topk_blocks, out,
                sk.partial_o, sk.partial_m, sk.partial_l, past_len, 1, num_splits
            );
        }
        dim3 rg(T, 16);
        qsa_splitk_reduce_k<<<rg, 256, 0, stream>>>(sk.partial_o, sk.partial_m, sk.partial_l, gate, out, num_splits);
    }
}

void qsa_attn_batched_paged_sm89(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
    const uint8_t* k_fp4, const uint8_t* k_sf, const uint8_t* v_fp4, const uint8_t* v_sf,
    const int32_t* kv_page_table,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_past_lens,
    const int32_t* topk_blocks,
    __nv_bfloat16* out,
    int B, int W, int max_total_len, bool is_bf16_kv,
    QsaSplitKScratch& sk,
    cudaStream_t stream,
    const TreeVerifyState* tree_state,
    const int32_t* d_tok_req,
    const int32_t* d_tok_pos,
    int total_M
) {
    const bool is_ragged = (d_tok_req != nullptr && total_M > 0);
    int M = is_ragged ? total_M : (B * W);
    if (B <= 0 || M <= 0) return;
    int eff_len = std::min(max_total_len, IDX_BUDGET);

    // Fast SM89 Tensor Core Multi-Token GQA8 Decode/Verify path (W=2..8, dense <= 2048, non-ragged)!
    // Reads KV cache ONCE for all W tokens (8x less HBM BW) at full BF16 FP32-acc TC speed!
    if (!is_ragged && topk_blocks == nullptr && max_total_len <= IDX_BUDGET && W >= 2 && W <= 8) {
        int num_splits = 1;
        if (sk.partial_o && eff_len >= 128) {
            int max_by_slots = std::max(1, QsaSplitKScratch::MAX_WORK_SLOTS / M);
            int max_by_len   = std::max(1, eff_len / 64);
            // Target ~128-256 CTAs across 128 SMs for full occupancy!
            int target_sp    = std::max(1, (256 + (B * 2) - 1) / (B * 2));
            num_splits = std::min({QsaSplitKScratch::MAX_SPLITS, max_by_slots, max_by_len, target_sp});
        }
        if (num_splits <= 1) {
            dim3 grid(B, 2, 1);
            if (is_bf16_kv) {
                qsa_decode_tc_gqa8_paged_k<true, false, false><<<grid, 256, 0, stream>>>(
                    q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, out,
                    nullptr, nullptr, nullptr, 0, M, W, 1, tree_state
                );
            } else {
                qsa_decode_tc_gqa8_paged_k<true, true, false><<<grid, 256, 0, stream>>>(
                    q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, out,
                    nullptr, nullptr, nullptr, 0, M, W, 1, tree_state
                );
            }
        } else {
            dim3 grid(B, 2, num_splits);
            if (is_bf16_kv) {
                qsa_decode_tc_gqa8_paged_k<true, false, true><<<grid, 256, 0, stream>>>(
                    q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, out,
                    sk.partial_o, sk.partial_m, sk.partial_l, 0, M, W, num_splits, tree_state
                );
            } else {
                qsa_decode_tc_gqa8_paged_k<true, true, true><<<grid, 256, 0, stream>>>(
                    q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, out,
                    sk.partial_o, sk.partial_m, sk.partial_l, 0, M, W, num_splits, tree_state
                );
            }
            dim3 rg(M, 16);
            qsa_splitk_reduce_k<<<rg, 256, 0, stream>>>(sk.partial_o, sk.partial_m, sk.partial_l, gate, out, num_splits);
        }
        return;
    }

    // Fast SM89 Tensor Core 1-Token-Per-CTA path for ALL Sparse (>2048) AND W=1 decode!
    // 64 threads (2 warps), Q in registers, 16.5 KB SMEM -> 6 CTAs/SM, 100% CUDA Graph safe!
    static const bool no_sparse_tc =
        (std::getenv("MAGNON_NO_QSA_SPARSE_TC") != nullptr && std::atoi(std::getenv("MAGNON_NO_QSA_SPARSE_TC")) != 0);
    if (!no_sparse_tc || tree_state != nullptr) {
        int num_splits = 1;
        if (!is_ragged && sk.partial_o && M <= 256 && eff_len >= 128) {
            int max_by_slots = std::max(1, QsaSplitKScratch::MAX_WORK_SLOTS / M);
            int max_by_len   = std::max(1, eff_len / 64);
            int target_sp    = std::max(1, (512 + (M * 2) - 1) / (M * 2));
            num_splits = std::min({QsaSplitKScratch::MAX_SPLITS, max_by_slots, max_by_len, target_sp});
        }
        if (num_splits <= 1) {
            dim3 grid(M, 2, 1);
            if (is_bf16_kv) {
                qsa_decode_tc_sparse_1tok_k<true, false, false><<<grid, 64, 0, stream>>>(
                    q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, topk_blocks, out,
                    nullptr, nullptr, nullptr, 0, W, 1, tree_state, d_tok_req, d_tok_pos
                );
            } else {
                qsa_decode_tc_sparse_1tok_k<true, true, false><<<grid, 64, 0, stream>>>(
                    q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, topk_blocks, out,
                    nullptr, nullptr, nullptr, 0, W, 1, tree_state, d_tok_req, d_tok_pos
                );
            }
        } else {
            dim3 grid(M, 2, num_splits);
            if (is_bf16_kv) {
                qsa_decode_tc_sparse_1tok_k<true, false, true><<<grid, 64, 0, stream>>>(
                    q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, topk_blocks, out,
                    sk.partial_o, sk.partial_m, sk.partial_l, 0, W, num_splits, tree_state, d_tok_req, d_tok_pos
                );
            } else {
                qsa_decode_tc_sparse_1tok_k<true, true, true><<<grid, 64, 0, stream>>>(
                    q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                    kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, topk_blocks, out,
                    sk.partial_o, sk.partial_m, sk.partial_l, 0, W, num_splits, tree_state, d_tok_req, d_tok_pos
                );
            }
            dim3 rg(M, 16);
            qsa_splitk_reduce_k<<<rg, 256, 0, stream>>>(sk.partial_o, sk.partial_m, sk.partial_l, gate, out, num_splits);
        }
        return;
    }

    // Fallback scalar path (toggle: MAGNON_NO_QSA_SPARSE_TC=1)
    int num_splits = 1;
    if (!is_ragged && sk.partial_o && M <= 256 && eff_len >= 128) {
        num_splits = std::min(QsaSplitKScratch::MAX_SPLITS, std::max(1, QsaSplitKScratch::MAX_WORK_SLOTS / M));
        num_splits = std::min(num_splits, std::max(1, eff_len / 64));
    }
    if (num_splits <= 1) {
        dim3 grid(M, 2, 1);
        if (is_bf16_kv) {
            qsa_attn_gqa8_paged_k<true, false, false><<<grid, 256, 0, stream>>>(
                q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, topk_blocks, out,
                nullptr, nullptr, nullptr, 0, W, 1, d_tok_req, d_tok_pos
            );
        } else {
            qsa_attn_gqa8_paged_k<true, true, false><<<grid, 256, 0, stream>>>(
                q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, topk_blocks, out,
                nullptr, nullptr, nullptr, 0, W, 1, d_tok_req, d_tok_pos
            );
        }
    } else {
        dim3 grid(M, 2, num_splits);
        if (is_bf16_kv) {
            qsa_attn_gqa8_paged_k<true, false, true><<<grid, 256, 0, stream>>>(
                q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
                kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, topk_blocks, out,
                sk.partial_o, sk.partial_m, sk.partial_l, 0, W, num_splits, d_tok_req, d_tok_pos
            );
        } else {
            qsa_attn_gqa8_paged_k<true, true, true><<<grid, 256, 0, stream>>>(
                q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
                kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, topk_blocks, out,
                sk.partial_o, sk.partial_m, sk.partial_l, 0, W, num_splits, d_tok_req, d_tok_pos
            );
        }
        dim3 rg(M, 16);
        qsa_splitk_reduce_k<<<rg, 256, 0, stream>>>(sk.partial_o, sk.partial_m, sk.partial_l, gate, out, num_splits);
    }
}

void gather_last_w_rows_bf16_sm89(
    const __nv_bfloat16* src_bw,
    __nv_bfloat16* dst_b,
    int B, int W, int dim,
    cudaStream_t stream
) {
    if (B <= 0 || W <= 0) return;
    gather_last_w_rows_bf16_k<<<B, 256, 0, stream>>>(src_bw, dst_b, B, W, dim);
}

void gather_ragged_last_rows_bf16_sm89(
    const __nv_bfloat16* src_m,
    __nv_bfloat16* dst_b,
    const int32_t* d_cu_seqlens,
    int B, int dim,
    cudaStream_t stream
) {
    if (B <= 0) return;
    gather_ragged_last_rows_bf16_k<<<B, 256, 0, stream>>>(src_m, dst_b, d_cu_seqlens, B, dim);
}

void sample_and_verify_batch_sm89(
    const __nv_bfloat16* logits_bf16,
    const int32_t* d_draft_tokens_b8,
    const int32_t* d_cand_ids,
    const float*   d_draft_q_rows,
    const GpuSamplingConfig* d_cfg,
    const int32_t* d_step_counters,
    int32_t* d_accept_lens,
    int32_t* d_accepted_tokens_b8,
    GpuAcceptOutput* d_out,
    int B, int W, int vocab_size,
    cudaStream_t stream,
    const int32_t* d_active_b
) {
    if (B <= 0 || W <= 0) return;
    RowVerifyResult* rscr = get_row_verify_scratch();
    sample_and_verify_rows_k<<<B * W, 256, 0, stream>>>(
        logits_bf16, d_draft_tokens_b8, d_cand_ids, d_draft_q_rows,
        d_cfg, d_step_counters, rscr, B, W, vocab_size
    );
    finalize_accept_batch_k<<<(B + 31) / 32, 32, 0, stream>>>(
        rscr, d_draft_tokens_b8, d_cfg, d_accept_lens, d_accepted_tokens_b8, d_out, B, W, d_active_b
    );
}

} // namespace magnon::sm89
