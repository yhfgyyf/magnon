// Magnon Qwen4-35B-A3B Tiered Sparse KV Cache Kernels (SM89 & SM120)
//   - 0-spill verified across ALL kernels (-Xptxas=-v,-warn-spills)
//   - Bit-Exact EXP4-EX Lossless BF16 Codec (independent Top-15 LUT for K-half & V-half,
//     coalesced 128-bit uint4 SMEM staging, 100% lossless across all 65,536 BF16 patterns)
//   - Lock-Free Strided Clock-Sweep victim allocator (1 atomicAdd per miss CTA, coprime stride 131/137)
//   - Page-table virtualization (`d_tiered_pt_all`) so ALL existing QSA kernels run 100% unchanged!

#include "magnon/kv/qwen4_tiered_kv.hpp"
#include "magnon/kernels/tree_verify_sm89.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace magnon::kv {

namespace {

// ============================================================================
// 0. Common Helpers (Exact Bit-Level BF16 Split/Merge + Qwen4 FP4_BLOCK16 Quant)
// ============================================================================

__device__ __forceinline__ int q4_page_to_phys(const int32_t* pt_row, int logical_blk) {
    return pt_row ? __ldg(pt_row + logical_blk) : logical_blk;
}

__device__ __forceinline__ void q4_bf16_split_raw(uint16_t u, uint8_t& exp_out, uint8_t& sm_out) {
    exp_out = static_cast<uint8_t>((u >> 7) & 0xFFu);
    sm_out  = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
}

__device__ __forceinline__ uint16_t q4_bf16_merge_raw(uint8_t exp_in, uint8_t sm_in) {
    return static_cast<uint16_t>((static_cast<uint32_t>(sm_in & 0x80u) << 8)
                               | (static_cast<uint32_t>(exp_in) << 7)
                               | static_cast<uint32_t>(sm_in & 0x7Fu));
}

// Exact match with qsa_batched_sm89.cu FP4 E2M1 + FP8 E4M3 quantization!
__device__ __forceinline__ float q4_e2m1_to_f32(uint8_t nib) {
    uint8_t sign = nib >> 3;
    uint8_t mag  = nib & 7;
    float v = 0.0f;
    if      (mag == 1) v = 0.5f;
    else if (mag == 2) v = 1.0f;
    else if (mag == 3) v = 1.5f;
    else if (mag == 4) v = 2.0f;
    else if (mag == 5) v = 3.0f;
    else if (mag == 6) v = 4.0f;
    else if (mag == 7) v = 6.0f;
    return sign ? -v : v;
}

__device__ __forceinline__ uint8_t q4_f32_to_e2m1_nib(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t m;
    if      (a <= 0.25f) m = 0u;
    else if (a <  0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a <  1.75f) m = 3u;
    else if (a <= 2.50f) m = 4u;
    else if (a <  3.50f) m = 5u;
    else if (a <= 5.00f) m = 6u;
    else                 m = 7u;
    return sign | m;
}

__device__ __forceinline__ float q4_fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    *reinterpret_cast<uint8_t*>(&v) = b;
    return static_cast<float>(v);
}

// Copy 1 BF16 half = 4,096 B = 256 uint4 (128 threads = 2 uint4/thread)
__device__ __forceinline__ void q4_copy_bf16_half_cta128(const void* __restrict__ src, void* __restrict__ dst) {
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4*       d4 = reinterpret_cast<uint4*>(dst);
    const int tid = threadIdx.x;
    d4[tid]       = s4[tid];
    d4[tid + 128] = s4[tid + 128];
}

// Copy 1 BF16 block (K + V = 8,192 B) between packed host slot and GPU slab block
__device__ __forceinline__ void q4_copy_bf16_blk_host_to_slab(
    const uint8_t* __restrict__ src_blk,
    const Q4TieredLayerDev& ld,
    int32_t gpu_blk
) {
    const int64_t tok0 = static_cast<int64_t>(gpu_blk) * 4;
    q4_copy_bf16_half_cta128(src_blk,                        ld.kv_k_bf16 + tok0 * Q4_KV_DIM);
    q4_copy_bf16_half_cta128(src_blk + Q4_BF16_HALF_BYTES,   ld.kv_v_bf16 + tok0 * Q4_KV_DIM);
}

__device__ __forceinline__ void q4_copy_bf16_blk_slab_to_host(
    const Q4TieredLayerDev& ld,
    int32_t gpu_blk,
    uint8_t* __restrict__ dst_blk
) {
    const int64_t tok0 = static_cast<int64_t>(gpu_blk) * 4;
    q4_copy_bf16_half_cta128(ld.kv_k_bf16 + tok0 * Q4_KV_DIM, dst_blk);
    q4_copy_bf16_half_cta128(ld.kv_v_bf16 + tok0 * Q4_KV_DIM, dst_blk + Q4_BF16_HALF_BYTES);
}

// Copy 1 FP4_BLOCK16 block (2,304 B = 144 uint4) between packed host slot and GPU slab block
// Layout in packed host slot: K_fp4[1024] | K_sf[128] | V_fp4[1024] | V_sf[128]
__device__ __forceinline__ void q4_copy_fp4_blk_host_to_slab(
    const uint8_t* __restrict__ src_blk,
    const Q4TieredLayerDev& ld,
    int32_t gpu_blk
) {
    const int tid = threadIdx.x;
    const int64_t g = static_cast<int64_t>(gpu_blk);
    const uint4* s4 = reinterpret_cast<const uint4*>(src_blk);
    if (tid < 64) {
        reinterpret_cast<uint4*>(ld.kv_k_fp4 + g * 1024)[tid] = s4[tid];
        reinterpret_cast<uint4*>(ld.kv_v_fp4 + g * 1024)[tid] = s4[72 + tid];
    } else if (tid < 72) {
        int i = tid - 64;
        reinterpret_cast<uint4*>(ld.kv_k_sf + g * 128)[i] = s4[64 + i];
        reinterpret_cast<uint4*>(ld.kv_v_sf + g * 128)[i] = s4[136 + i];
    }
}

__device__ __forceinline__ void q4_copy_fp4_blk_slab_to_host(
    const Q4TieredLayerDev& ld,
    int32_t gpu_blk,
    uint8_t* __restrict__ dst_blk
) {
    const int tid = threadIdx.x;
    const int64_t g = static_cast<int64_t>(gpu_blk);
    uint4* d4 = reinterpret_cast<uint4*>(dst_blk);
    if (tid < 64) {
        d4[tid]      = reinterpret_cast<const uint4*>(ld.kv_k_fp4 + g * 1024)[tid];
        d4[72 + tid] = reinterpret_cast<const uint4*>(ld.kv_v_fp4 + g * 1024)[tid];
    } else if (tid < 72) {
        int i = tid - 64;
        d4[64 + i]  = reinterpret_cast<const uint4*>(ld.kv_k_sf + g * 128)[i];
        d4[136 + i] = reinterpret_cast<const uint4*>(ld.kv_v_sf + g * 128)[i];
    }
}

// Copy 1 single token between two GPU slab token indices (BF16 or FP4_BLOCK16)
__device__ __forceinline__ void q4_copy_token_slab(
    const Q4TieredLayerDev& ld, int64_t src_tok, int64_t dst_tok
) {
    const int tid = threadIdx.x;
    if (ld.is_bf16_kv) {
        // 512 BF16 = 64 uint4 for K + 64 uint4 for V -> 128 threads = 1 uint4/thread!
        if (tid < 64) {
            reinterpret_cast<uint4*>(ld.kv_k_bf16 + dst_tok * 512)[tid] =
                reinterpret_cast<const uint4*>(ld.kv_k_bf16 + src_tok * 512)[tid];
        } else {
            int i = tid - 64;
            reinterpret_cast<uint4*>(ld.kv_v_bf16 + dst_tok * 512)[i] =
                reinterpret_cast<const uint4*>(ld.kv_v_bf16 + src_tok * 512)[i];
        }
    } else {
        if (tid < 16) {
            reinterpret_cast<uint4*>(ld.kv_k_fp4 + dst_tok * 256)[tid] =
                reinterpret_cast<const uint4*>(ld.kv_k_fp4 + src_tok * 256)[tid];
        } else if (tid < 32) {
            int i = tid - 16;
            reinterpret_cast<uint4*>(ld.kv_v_fp4 + dst_tok * 256)[i] =
                reinterpret_cast<const uint4*>(ld.kv_v_fp4 + src_tok * 256)[i];
        } else if (tid < 34) {
            int i = tid - 32;
            reinterpret_cast<uint4*>(ld.kv_k_sf + dst_tok * 32)[i] =
                reinterpret_cast<const uint4*>(ld.kv_k_sf + src_tok * 32)[i];
        } else if (tid < 36) {
            int i = tid - 34;
            reinterpret_cast<uint4*>(ld.kv_v_sf + dst_tok * 32)[i] =
                reinterpret_cast<const uint4*>(ld.kv_v_sf + src_tok * 32)[i];
        }
    }
}

// Copy entire 4-token block between two GPU slab block indices
__device__ __forceinline__ void q4_copy_blk_slab(
    const Q4TieredLayerDev& ld, int32_t src_blk, int32_t dst_blk
) {
    const int tid = threadIdx.x;
    if (ld.is_bf16_kv) {
        const int64_t s0 = static_cast<int64_t>(src_blk) * 4;
        const int64_t d0 = static_cast<int64_t>(dst_blk) * 4;
        q4_copy_bf16_half_cta128(ld.kv_k_bf16 + s0 * 512, ld.kv_k_bf16 + d0 * 512);
        q4_copy_bf16_half_cta128(ld.kv_v_bf16 + s0 * 512, ld.kv_v_bf16 + d0 * 512);
    } else {
        const int64_t sg = static_cast<int64_t>(src_blk);
        const int64_t dg = static_cast<int64_t>(dst_blk);
        if (tid < 64) {
            reinterpret_cast<uint4*>(ld.kv_k_fp4 + dg * 1024)[tid] =
                reinterpret_cast<const uint4*>(ld.kv_k_fp4 + sg * 1024)[tid];
            reinterpret_cast<uint4*>(ld.kv_v_fp4 + dg * 1024)[tid] =
                reinterpret_cast<const uint4*>(ld.kv_v_fp4 + sg * 1024)[tid];
        } else if (tid < 72) {
            int i = tid - 64;
            reinterpret_cast<uint4*>(ld.kv_k_sf + dg * 128)[i] =
                reinterpret_cast<const uint4*>(ld.kv_k_sf + sg * 128)[i];
            reinterpret_cast<uint4*>(ld.kv_v_sf + dg * 128)[i] =
                reinterpret_cast<const uint4*>(ld.kv_v_sf + sg * 128)[i];
        }
    }
}

// ============================================================================
// 1. Bit-Exact Qwen4 EXP4-EX Lossless BF16 Half Codec (2,048 BF16 -> 3,264 B)
//    Coalesced 128-bit uint4 SMEM staging (3,264 B), 0 register spills!
// ============================================================================

__device__ __forceinline__ uint32_t q4_exp4_encode_half_cta128(
    const uint16_t* __restrict__ src_u16,   // [2,048] BF16 (4 tokens x 512)
    uint8_t*        __restrict__ dst_slot,  // [Q4_EXP4_HALF_STRIDE = 3,264 B] (16B aligned)
    uint8_t*        __restrict__ raw_ov_pool,
    uint32_t*       __restrict__ raw_ov_ctr,
    int32_t                      raw_ov_cap,
    uint32_t&                    out_is_raw,
    uint32_t&                    out_total_esc
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..3 -> token 0..3
    const int lane = tid & 31;

    __shared__ uint32_t s_hist[256];
    __shared__ uint8_t  s_lut[16];
    __shared__ uint8_t  s_e2c[256];
    __shared__ uint16_t s_tok_esc[4];
    __shared__ uint16_t s_tok_off[4];
    __shared__ uint32_t s_total_esc;
    __shared__ uint32_t s_ov_idx;
    __shared__ Exp4GroupHeader s_hdr;
    __shared__ uint4 s_out[Q4_EXP4_HALF_STRIDE / 16]; // 3,264 B = 204 uint4

    s_hist[tid]       = 0u;
    s_hist[tid + 128] = 0u;
    s_e2c[tid]        = 15u;
    s_e2c[tid + 128]  = 15u;
    __syncthreads();

    // Pass 1: 256-bin exponent histogram across 4 tokens x 512 elems (16 warp-steps/token)
    const uint16_t* tok_src = src_u16 + wid * Q4_KV_DIM;
    #pragma unroll 2
    for (int s = 0; s < 16; ++s) {
        uint16_t u = tok_src[s * 32 + lane];
        uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
        atomicAdd(&s_hist[e], 1u);
    }
    __syncthreads();

    // Pass 2: Warp 0 selects Top-15 exponents via warp-argmax (0 local arrays, 0 spills!)
    if (wid == 0) {
        uint32_t c0 = s_hist[lane * 8 + 0], c1 = s_hist[lane * 8 + 1];
        uint32_t c2 = s_hist[lane * 8 + 2], c3 = s_hist[lane * 8 + 3];
        uint32_t c4 = s_hist[lane * 8 + 4], c5 = s_hist[lane * 8 + 5];
        uint32_t c6 = s_hist[lane * 8 + 6], c7 = s_hist[lane * 8 + 7];

        #pragma unroll
        for (int r = 0; r < 15; ++r) {
            uint32_t best_c = c0; int best_e = lane * 8 + 0;
            if (c1 > best_c) { best_c = c1; best_e = lane * 8 + 1; }
            if (c2 > best_c) { best_c = c2; best_e = lane * 8 + 2; }
            if (c3 > best_c) { best_c = c3; best_e = lane * 8 + 3; }
            if (c4 > best_c) { best_c = c4; best_e = lane * 8 + 4; }
            if (c5 > best_c) { best_c = c5; best_e = lane * 8 + 5; }
            if (c6 > best_c) { best_c = c6; best_e = lane * 8 + 6; }
            if (c7 > best_c) { best_c = c7; best_e = lane * 8 + 7; }

            uint32_t key = (best_c << 8) | static_cast<uint32_t>(255 - best_e);
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                uint32_t o = __shfl_xor_sync(0xffffffffu, key, off);
                if (o > key) key = o;
            }
            int win_e = 255 - static_cast<int>(key & 0xFFu);
            if (lane == 0) {
                s_lut[r]     = static_cast<uint8_t>(win_e);
                s_e2c[win_e] = static_cast<uint8_t>(r);
            }
            if ((win_e >> 3) == lane) {
                int lo = win_e & 7;
                if (lo == 0) c0 = 0u; else if (lo == 1) c1 = 0u;
                else if (lo == 2) c2 = 0u; else if (lo == 3) c3 = 0u;
                else if (lo == 4) c4 = 0u; else if (lo == 5) c5 = 0u;
                else if (lo == 6) c6 = 0u; else c7 = 0u;
            }
        }
        if (lane == 0) s_lut[15] = 0u;
    }
    __syncthreads();

    // Pass 3: Count escapes per token via __ballot_sync
    uint32_t my_esc_cnt = 0u;
    #pragma unroll 2
    for (int s = 0; s < 16; ++s) {
        uint16_t u = tok_src[s * 32 + lane];
        uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
        uint8_t code = s_e2c[e];
        uint32_t mask = __ballot_sync(0xffffffffu, code == 15u);
        my_esc_cnt += static_cast<uint32_t>(__popc(mask));
    }
    if (lane == 0) s_tok_esc[wid] = static_cast<uint16_t>(my_esc_cnt);
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < 4; ++w) {
            s_tok_off[w] = static_cast<uint16_t>(acc);
            acc += s_tok_esc[w];
        }
        s_total_esc = acc;
        if (acc > static_cast<uint32_t>(Q4_EXP4_MAX_ESC_INLINE)) {
            if (raw_ov_pool && raw_ov_ctr && raw_ov_cap > 0) {
                uint32_t idx = atomicAdd(raw_ov_ctr, 1u);
                s_ov_idx = (idx < static_cast<uint32_t>(raw_ov_cap)) ? idx : (idx % static_cast<uint32_t>(raw_ov_cap));
            } else {
                s_ov_idx = 0xFFFFFFFFu;
            }
        }
    }
    __syncthreads();

    const uint32_t total_esc = s_total_esc;
    out_total_esc = total_esc;
    if (total_esc > static_cast<uint32_t>(Q4_EXP4_MAX_ESC_INLINE)) {
        // Rare verbatim raw fallback (100% lossless!)
        out_is_raw = 1u;
        uint32_t ov_idx = s_ov_idx;
        if (tid == 0) {
            s_hdr.flag = EXP4_FLAG_RAW;
            s_hdr.rsv0 = 0u;
            s_hdr.total_bytes = static_cast<uint16_t>(Q4_BF16_HALF_BYTES);
            s_hdr.tok_esc_off[0] = static_cast<uint16_t>(ov_idx & 0xFFFFu);
            s_hdr.tok_esc_off[1] = static_cast<uint16_t>((ov_idx >> 16) & 0xFFFFu);
            s_hdr.tok_esc_off[2] = 0u;
            s_hdr.tok_esc_off[3] = 0u;
            s_hdr.total_esc = 0u;
            s_hdr.rsv1 = 0u;
            s_hdr.rsv2 = 0u;
        }
        __syncthreads();
        if (tid < 2) {
            reinterpret_cast<uint4*>(dst_slot)[tid] = reinterpret_cast<const uint4*>(&s_hdr)[tid];
        }
        if (raw_ov_pool && ov_idx != 0xFFFFFFFFu) {
            q4_copy_bf16_half_cta128(src_u16, raw_ov_pool + static_cast<int64_t>(ov_idx) * Q4_BF16_HALF_BYTES);
        }
        __syncthreads();
        return Q4_BF16_HALF_BYTES;
    }

    out_is_raw = 0u;
    const uint32_t raw_comp_b = static_cast<uint32_t>(Q4_EXP4_ESC_OFF) + total_esc;
    const uint32_t aligned_b  = (raw_comp_b + 15u) & ~15u;

    // Pass 4: Assemble compressed half in SMEM s_out[204] then flush via coalesced 128-bit uint4 bursts!
    if (tid == 0) {
        s_hdr.flag        = EXP4_FLAG_COMP;
        s_hdr.rsv0        = 0u;
        s_hdr.total_bytes = static_cast<uint16_t>(aligned_b);
        s_hdr.tok_esc_off[0] = s_tok_off[0];
        s_hdr.tok_esc_off[1] = s_tok_off[1];
        s_hdr.tok_esc_off[2] = s_tok_off[2];
        s_hdr.tok_esc_off[3] = s_tok_off[3];
        s_hdr.total_esc   = static_cast<uint16_t>(total_esc);
        s_hdr.rsv1 = 0u;
        s_hdr.rsv2 = 0u;
    }
    if (tid < 15) {
        s_hdr.lut[tid] = s_lut[tid];
    }
    if (tid < 10) {
        s_out[(Q4_EXP4_ESC_OFF / 16) + tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    if (tid < 2) {
        s_out[tid] = reinterpret_cast<const uint4*>(&s_hdr)[tid];
    }

    uint8_t* s_bytes = reinterpret_cast<uint8_t*>(s_out);
    uint8_t* dst_sm  = s_bytes + Q4_EXP4_SM_OFF  + wid * Q4_KV_DIM;
    uint8_t* dst_nib = s_bytes + Q4_EXP4_NIB_OFF + wid * (Q4_KV_DIM / 2);
    uint8_t* dst_esc = s_bytes + Q4_EXP4_ESC_OFF + s_tok_off[wid];

    uint32_t cur_esc = 0u;
    const uint32_t lt_mask = (1u << lane) - 1u;
    #pragma unroll 2
    for (int s = 0; s < 16; ++s) {
        uint16_t u = tok_src[s * 32 + lane];
        uint8_t e, sm;
        q4_bf16_split_raw(u, e, sm);
        dst_sm[s * 32 + lane] = sm;

        uint8_t code = s_e2c[e];
        uint8_t peer_code = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(code), 1));
        if ((lane & 1) == 0) {
            dst_nib[s * 16 + (lane >> 1)] = static_cast<uint8_t>((code & 0x0Fu) | ((peer_code & 0x0Fu) << 4));
        }

        bool is_esc = (code == 15u);
        uint32_t mask = __ballot_sync(0xffffffffu, is_esc);
        if (is_esc) {
            int rank = __popc(mask & lt_mask);
            dst_esc[cur_esc + rank] = e;
        }
        cur_esc += static_cast<uint32_t>(__popc(mask));
    }
    __syncthreads();

    const int n_u4 = static_cast<int>(aligned_b >> 4);
    uint4* d4 = reinterpret_cast<uint4*>(dst_slot);
    if (tid < n_u4)       d4[tid] = s_out[tid];
    if (tid + 128 < n_u4) d4[tid + 128] = s_out[tid + 128];
    __syncthreads();
    return aligned_b;
}

template <bool FIXED_STRIDE = true>
__device__ __forceinline__ void q4_exp4_decode_half_cta128(
    const uint8_t* __restrict__ src_slot,
    const uint8_t* __restrict__ raw_ov_pool,
    uint16_t*      __restrict__ dst_u16
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint4 s_comp[Q4_EXP4_HALF_STRIDE / 16]; // 3,264 B = 204 uint4
    const uint4* src4 = reinterpret_cast<const uint4*>(src_slot);

    if constexpr (FIXED_STRIDE) {
        // Single coalesced 128-bit PCIe burst of 204 uint4 (1 PCIe RTT, 20.3% smaller than 256 uint4 raw!)
        s_comp[tid] = src4[tid];
        if (tid < (Q4_EXP4_HALF_STRIDE / 16) - 128) {
            s_comp[tid + 128] = src4[tid + 128];
        }
        __syncthreads();
    } else {
        // Variable-length DMA HBM bounce: always >= 3,104 B (194 uint4)
        s_comp[tid] = src4[tid];
        if (tid < (Q4_EXP4_ESC_OFF / 16) - 128) {
            s_comp[tid + 128] = src4[tid + 128];
        }
        __syncthreads();
    }

    const Exp4GroupHeader* hdr = reinterpret_cast<const Exp4GroupHeader*>(s_comp);
    if (hdr->flag != EXP4_FLAG_COMP) {
        uint32_t ov_idx = static_cast<uint32_t>(hdr->tok_esc_off[0])
                        | (static_cast<uint32_t>(hdr->tok_esc_off[1]) << 16);
        if (raw_ov_pool) {
            q4_copy_bf16_half_cta128(raw_ov_pool + static_cast<int64_t>(ov_idx) * Q4_BF16_HALF_BYTES, dst_u16);
        }
        __syncthreads();
        return;
    }

    if constexpr (!FIXED_STRIDE) {
        const int n_u4 = min(static_cast<int>((static_cast<uint32_t>(hdr->total_bytes) + 15u) >> 4),
                             Q4_EXP4_HALF_STRIDE / 16);
        const int extra = n_u4 - (Q4_EXP4_ESC_OFF / 16);
        if (extra > 0) {
            if (tid < extra) {
                s_comp[(Q4_EXP4_ESC_OFF / 16) + tid] = src4[(Q4_EXP4_ESC_OFF / 16) + tid];
            }
            __syncthreads();
        }
    }

    const uint8_t* s_bytes = reinterpret_cast<const uint8_t*>(s_comp);
    const uint8_t* src_sm  = s_bytes + Q4_EXP4_SM_OFF  + wid * Q4_KV_DIM;
    const uint8_t* src_nib = s_bytes + Q4_EXP4_NIB_OFF + wid * (Q4_KV_DIM / 2);
    const uint8_t* src_esc = s_bytes + Q4_EXP4_ESC_OFF + hdr->tok_esc_off[wid];
    uint16_t*      tok_dst = dst_u16 + wid * Q4_KV_DIM;

    uint32_t cur_esc = 0u;
    const uint32_t lt_mask = (1u << lane) - 1u;
    #pragma unroll 2
    for (int s = 0; s < 16; ++s) {
        uint8_t sm = src_sm[s * 32 + lane];
        uint8_t pk = src_nib[s * 16 + (lane >> 1)];
        uint8_t code = ((lane & 1) == 0) ? (pk & 0x0Fu) : (pk >> 4);
        bool is_esc = (code == 15u);
        uint32_t mask = __ballot_sync(0xffffffffu, is_esc);
        uint8_t exp_val;
        if (is_esc) {
            int rank = __popc(mask & lt_mask);
            exp_val = src_esc[cur_esc + rank];
        } else {
            exp_val = hdr->lut[code];
        }
        cur_esc += static_cast<uint32_t>(__popc(mask));
        tok_dst[s * 32 + lane] = q4_bf16_merge_raw(exp_val, sm);
    }
    __syncthreads();
}

// ============================================================================
// 2. Lock-Free Strided Clock-Sweep Victim Allocator (E1 LRU / E2 Freq / E3 Fair)
//    EXACTLY ONE atomicAdd(clock_hand, 1u) per miss CTA (zero spin contention!)
// ============================================================================

__device__ __forceinline__ uint32_t q4_allocate_victim_slot_dev(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    uint32_t cur_step,
    int32_t new_gid,
    int32_t req_slot,
    int active_batch_size,
    int evict_policy,
    bool is_prefill,
    uint32_t& did_evict
) {
    did_evict = 0u;
    if (is_prefill && evict_policy == static_cast<int>(EvictPolicy::FreqDecayBypass)) {
        if (ld.overflow_cap > 0) {
            uint32_t ov = atomicAdd(sc.ov_cursor, 1u);
            if (ov < static_cast<uint32_t>(ld.overflow_cap)) {
                return DIR_OVERFLOW_BIT | ov;
            }
        }
    }

    int pool_beg = 0;
    int pool_cap = ld.hot_cap;
    if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) &&
        ld.decode_hot_cap > 0 && ld.decode_hot_cap < ld.hot_cap) {
        if (is_prefill) {
            pool_beg = ld.decode_hot_cap;
            pool_cap = ld.hot_cap - ld.decode_hot_cap;
        } else {
            pool_beg = 0;
            pool_cap = ld.decode_hot_cap;
        }
    }
    if (pool_cap <= 0) {
        uint32_t ov = atomicAdd(sc.ov_cursor, 1u) % static_cast<uint32_t>(max(1, ld.overflow_cap));
        return DIR_OVERFLOW_BIT | ov;
    }

    const int fair_floor = (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) && !is_prefill && active_batch_size > 1)
                         ? min(512, max(64, pool_cap / (active_batch_size * 2)))
                         : 0;

    const int max_probes = min(pool_cap, 256);
    const uint32_t h0 = atomicAdd(ld.clock_hand, 1u);
    const uint32_t stride = (pool_cap % 131 == 0) ? 137u : 131u;
    const uint32_t u_cap = static_cast<uint32_t>(pool_cap);
    const int pass0_limit = min(pool_cap, 64);

    for (int p = 0; p < max_probes; ++p) {
        uint32_t slot = static_cast<uint32_t>(pool_beg) + ((h0 + static_cast<uint32_t>(p) * stride) % u_cap);
        uint32_t prev_pin = ld.slot_pin_step[slot];
        if (prev_pin == cur_step) continue;

        int32_t old_gid = ld.slot_owner_gid[slot];
        if (old_gid >= 0 && p < pass0_limit) {
            uint8_t fr = ld.slot_freq[slot];
            if (evict_policy == static_cast<int>(EvictPolicy::FreqDecayBypass) && fr > 1u) {
                ld.slot_freq[slot] = fr - 1u;
                continue;
            }
            if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos)) {
                int32_t owner_req = ld.slot_owner_req[slot];
                if (owner_req >= 0 && owner_req != req_slot && ld.req_hot_counts) {
                    if (ld.req_hot_counts[owner_req] <= fair_floor) continue;
                }
                if (fr > 2u) {
                    ld.slot_freq[slot] = fr - 1u;
                    continue;
                }
            }
        }

        if (atomicCAS(&ld.slot_pin_step[slot], prev_pin, cur_step) != prev_pin) {
            continue;
        }

        old_gid = ld.slot_owner_gid[slot];
        if (old_gid >= 0 && old_gid < ld.max_host_blocks) {
            atomicCAS(&ld.dir[old_gid], slot, DIR_INVALID);
            if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) && ld.req_hot_counts) {
                int32_t old_req = ld.slot_owner_req[slot];
                if (old_req >= 0) atomicSub(&ld.req_hot_counts[old_req], 1);
            }
            did_evict = 1u;
        }
        ld.slot_owner_gid[slot] = new_gid;
        ld.slot_owner_req[slot] = req_slot;
        ld.slot_freq[slot]      = 1u;
        if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) && ld.req_hot_counts && req_slot >= 0) {
            atomicAdd(&ld.req_hot_counts[req_slot], 1);
        }
        return slot;
    }

    uint32_t ov = atomicAdd(sc.ov_cursor, 1u);
    if (ld.overflow_cap > 0 && ov < static_cast<uint32_t>(ld.overflow_cap)) {
        return DIR_OVERFLOW_BIT | ov;
    }
    // If a partitioned policy (E3 FairQuotaQos) exhausted its partition + overflow, borrow any unpinned slot in [0, hot_cap) before wrapping!
    if (pool_cap < ld.hot_cap && ld.hot_cap > 0) {
        const uint32_t full_cap = static_cast<uint32_t>(ld.hot_cap);
        const uint32_t full_stride = (ld.hot_cap % 131 == 0) ? 137u : 131u;
        const int extra_probes = min(ld.hot_cap, 256);
        for (int p = 0; p < extra_probes; ++p) {
            uint32_t slot = (h0 + static_cast<uint32_t>(p) * full_stride) % full_cap;
            uint32_t prev_pin = ld.slot_pin_step[slot];
            if (prev_pin == cur_step) continue;
            if (atomicCAS(&ld.slot_pin_step[slot], prev_pin, cur_step) != prev_pin) continue;
            int32_t old_gid = ld.slot_owner_gid[slot];
            if (old_gid >= 0 && old_gid < ld.max_host_blocks) {
                atomicCAS(&ld.dir[old_gid], slot, DIR_INVALID);
                if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) && ld.req_hot_counts) {
                    int32_t old_req = ld.slot_owner_req[slot];
                    if (old_req >= 0) atomicSub(&ld.req_hot_counts[old_req], 1);
                }
                did_evict = 1u;
            }
            ld.slot_owner_gid[slot] = new_gid;
            ld.slot_owner_req[slot] = req_slot;
            ld.slot_freq[slot]      = 1u;
            if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) && ld.req_hot_counts && req_slot >= 0) {
                atomicAdd(&ld.req_hot_counts[req_slot], 1);
            }
            return slot;
        }
    }
    return DIR_OVERFLOW_BIT | (ov % static_cast<uint32_t>(max(1, ld.overflow_cap)));
}

// Helper: Commit one completed block (already resident in GPU slab at `src_gpu_blk` OR in SMEM) to Host L2
// and optionally warm Hot Pool. Note: for BF16/FP4 commit from GPU slab -> UVA / DMA!
template <bool IS_BF16, bool WRITE_UVA, bool IS_COMP>
__device__ __forceinline__ void q4_commit_blk_from_slab_to_host(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    int32_t src_gpu_blk,
    int32_t host_gid,
    uint8_t* dma_dst_slot
) {
    const int tid = threadIdx.x;
    const int64_t tok0 = static_cast<int64_t>(src_gpu_blk) * 4;
    if constexpr (!IS_BF16) {
        if constexpr (WRITE_UVA) {
            q4_copy_fp4_blk_slab_to_host(ld, src_gpu_blk, ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * Q4_FP4_BLK_BYTES);
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_FP4_BLK_BYTES);
        } else if (dma_dst_slot) {
            q4_copy_fp4_blk_slab_to_host(ld, src_gpu_blk, dma_dst_slot);
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_FP4_BLK_BYTES);
        }
    } else if constexpr (!IS_COMP) {
        if constexpr (WRITE_UVA) {
            q4_copy_bf16_blk_slab_to_host(ld, src_gpu_blk, ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * Q4_BF16_BLK_BYTES);
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_BF16_BLK_BYTES);
        } else if (dma_dst_slot) {
            q4_copy_bf16_blk_slab_to_host(ld, src_gpu_blk, dma_dst_slot);
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_BF16_BLK_BYTES);
        }
    } else {
        // Bit-exact EXP4-EX: encode K-half then V-half independently!
        const uint16_t* src_k = reinterpret_cast<const uint16_t*>(ld.kv_k_bf16 + tok0 * Q4_KV_DIM);
        const uint16_t* src_v = reinterpret_cast<const uint16_t*>(ld.kv_v_bf16 + tok0 * Q4_KV_DIM);
        if constexpr (WRITE_UVA) {
            uint8_t* dst = ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * Q4_EXP4_BLK_STRIDE;
            uint32_t r0 = 0u, e0 = 0u, r1 = 0u, e1 = 0u;
            uint32_t b0 = q4_exp4_encode_half_cta128(src_k, dst,                        ld.d_host_raw_ov_uva, ld.d_raw_ov_alloc_ctr, ld.raw_ov_cap, r0, e0);
            uint32_t b1 = q4_exp4_encode_half_cta128(src_v, dst + Q4_EXP4_HALF_STRIDE,  ld.d_host_raw_ov_uva, ld.d_raw_ov_alloc_ctr, ld.raw_ov_cap, r1, e1);
            if (tid == 0 && sc.cum_stats) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), b0 + b1);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 2ull);
                if (r0 + r1) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), static_cast<unsigned long long>(r0 + r1));
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), b0 + b1);
            }
        } else if (dma_dst_slot) {
            uint32_t r0 = 0u, e0 = 0u, r1 = 0u, e1 = 0u;
            uint32_t b0 = q4_exp4_encode_half_cta128(src_k, dma_dst_slot,                           nullptr, nullptr, 0, r0, e0);
            if (r0) q4_copy_bf16_half_cta128(src_k, dma_dst_slot + EXP4_HDR_BYTES);
            uint32_t b1 = q4_exp4_encode_half_cta128(src_v, dma_dst_slot + Q4_EXP4_DMA_HALF_STRIDE, nullptr, nullptr, 0, r1, e1);
            if (r1) q4_copy_bf16_half_cta128(src_v, dma_dst_slot + Q4_EXP4_DMA_HALF_STRIDE + EXP4_HDR_BYTES);
            if (tid == 0 && sc.cum_stats) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), b0 + b1);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 2ull);
                if (r0 + r1) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), static_cast<unsigned long long>(r0 + r1));
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), b0 + b1);
            }
        }
    }
}

// ============================================================================
// 3. Reset, Invalidation, Freq Decay & Begin Step Kernels
// ============================================================================

__global__ void __launch_bounds__(256) q4_tiered_reset_dir_k(uint32_t* dir, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dir[i] = DIR_INVALID;
}

__global__ void __launch_bounds__(256) q4_tiered_reset_slots_k(Q4TieredLayerDev ld) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < ld.hot_cap) {
        ld.slot_owner_gid[i] = -1;
        ld.slot_pin_step[i]  = 0u;
        ld.slot_freq[i]      = 0u;
        ld.slot_owner_req[i] = -1;
    }
    if (i == 0 && ld.clock_hand) *ld.clock_hand = 0u;
    if (i == 0 && ld.d_raw_ov_alloc_ctr) *ld.d_raw_ov_alloc_ctr = 0u;
}

__global__ void __launch_bounds__(256) q4_tiered_invalidate_pages_k(
    const Q4TieredLayerDev* __restrict__ layers, // [10]
    const int32_t*          __restrict__ host_pages,
    int num_pages
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = num_pages * Q4_NUM_QSA_LAYERS;
    if (idx >= total) return;
    int l   = idx % Q4_NUM_QSA_LAYERS;
    int p_i = idx / Q4_NUM_QSA_LAYERS;
    int gid = host_pages[p_i];
    if (gid < 0) return;
    const Q4TieredLayerDev& ld = layers[l];
    if (gid < ld.max_host_blocks) {
        uint32_t old = atomicExch(&ld.dir[gid], DIR_INVALID);
        if (old != DIR_INVALID && old != DIR_CLAIMED && (old & DIR_OVERFLOW_BIT) == 0u) {
            uint32_t slot = old & DIR_SLOT_MASK;
            if (slot < static_cast<uint32_t>(ld.hot_cap) && ld.slot_owner_gid[slot] == gid) {
                ld.slot_owner_gid[slot] = -1;
                ld.slot_freq[slot]      = 0u;
                int32_t oreq = ld.slot_owner_req[slot];
                ld.slot_owner_req[slot] = -1;
                if (oreq >= 0 && ld.req_hot_counts) atomicSub(&ld.req_hot_counts[oreq], 1);
            }
        }
    }
}

__global__ void __launch_bounds__(256) q4_tiered_decay_freq_k(uint8_t* slot_freq, int hot_cap) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < hot_cap) slot_freq[i] = static_cast<uint8_t>(slot_freq[i] >> 1);
}

__global__ void __launch_bounds__(32) q4_tiered_begin_step_k(Q4TieredScratchDev sc) {
    if (threadIdx.x == 0) {
        *sc.step_counter += 1u;
        if (*sc.step_counter == 0u) *sc.step_counter = 1u;
        *sc.num_misses    = 0u;
        *sc.num_hits      = 0u;
        *sc.num_evicts    = 0u;
        *sc.num_overflows = 0u;
        *sc.ov_cursor     = 0u;
    }
}

// Helper: Pin hit OR dedup miss for one `host_gid`
__device__ __forceinline__ void q4_touch_gid(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    int32_t host_gid,
    int32_t rs,
    uint32_t cur_step,
    int evict_policy,
    uint32_t& local_hits
) {
    if (host_gid < 0 || host_gid >= ld.max_host_blocks) return;
    uint32_t entry = ld.dir[host_gid];
    if (entry < static_cast<uint32_t>(ld.hot_cap)) {
        uint32_t prev_p = atomicExch(&ld.slot_pin_step[entry], cur_step);
        if (prev_p == PIN_PREFETCHED && sc.cum_stats) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[10]), 1ull);
        }
        if (evict_policy != static_cast<int>(EvictPolicy::GlobalLru)) {
            uint8_t fr = ld.slot_freq[entry];
            if (fr < 15u) ld.slot_freq[entry] = fr + 1u;
        }
        local_hits += 1u;
    } else if (entry == DIR_INVALID) {
        uint32_t old = atomicCAS(&ld.dir[host_gid], DIR_INVALID, DIR_CLAIMED);
        if (old == DIR_INVALID) {
            uint32_t m_idx = atomicAdd(sc.num_misses, 1u);
            if (m_idx < static_cast<uint32_t>(sc.max_misses)) {
                sc.miss_gids[m_idx]      = host_gid;
                sc.miss_req_slots[m_idx] = rs;
            } else {
                atomicCAS(&ld.dir[host_gid], DIR_CLAIMED, DIR_INVALID);
            }
        } else if (old < static_cast<uint32_t>(ld.hot_cap)) {
            ld.slot_pin_step[old] = cur_step;
            local_hits += 1u;
        }
    }
}

// ============================================================================
// 4. Phase 1: Pin Hits + Lock-Free Miss Deduplication (Prefill & Batched)
// ============================================================================

__global__ void __launch_bounds__(256) q4_tiered_pin_collect_prefill_k(
    Q4TieredLayerDev ld,
    Q4TieredScratchDev sc,
    const int32_t* __restrict__ topk_blocks, // [T, 512] or nullptr
    const int32_t* __restrict__ pt_row,
    int req_slot, int past_len, int T,
    int evict_policy
) {
    const int end_blk   = (past_len + T) >> 2;
    const int first_blk = past_len >> 2;
    if (end_blk <= 0) return;

    const uint32_t cur_step = *sc.step_counter;
    uint32_t local_hits = 0u;

    if (!topk_blocks) {
        // Dense prefill (<= 512 blocks): 1 CTA sweeps 0 .. end_blk - 1
        if (blockIdx.x > 0) return;
        for (int b = threadIdx.x; b < end_blk; b += 256) {
            q4_touch_gid(ld, sc, q4_page_to_phys(pt_row, b), req_slot, cur_step, evict_policy, local_hits);
        }
    } else {
        const int r = blockIdx.x;
        if (r < T) {
            const int32_t* row = topk_blocks + static_cast<int64_t>(r) * 512;
            const int pos_blk  = (past_len + r) >> 2;
            for (int k = threadIdx.x; k < 512; k += 256) {
                int b = __ldg(row + k);
                if (b >= 0 && b < end_blk) {
                    q4_touch_gid(ld, sc, q4_page_to_phys(pt_row, b), req_slot, cur_step, evict_policy, local_hits);
                }
            }
            // Also pin own causal completed block (for V24 local tail block coverage!)
            if (threadIdx.x == 0 && pos_blk >= first_blk && pos_blk < end_blk) {
                q4_touch_gid(ld, sc, q4_page_to_phys(pt_row, pos_blk), req_slot, cur_step, evict_policy, local_hits);
            }
        }
    }
    if (local_hits > 0u) atomicAdd(sc.num_hits, local_hits);
}

__global__ void __launch_bounds__(256) q4_tiered_pin_collect_batched_k(
    Q4TieredLayerDev ld,
    Q4TieredScratchDev sc,
    const int32_t* __restrict__ topk_blocks, // [B*W, 512] or nullptr
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_past_lens,
    int B, int W, int max_total_len,
    int evict_policy,
    bool is_ragged,
    const int32_t* __restrict__ d_cu_seqlens
) {
    const uint32_t cur_step = *sc.step_counter;
    uint32_t local_hits = 0u;

    if (!topk_blocks || max_total_len <= 2048) {
        // Dense batched (1 CTA per request bi = 0..B-1)
        const int bi = blockIdx.x;
        if (bi >= B) return;
        const int rs = d_req_slots[bi];
        if (rs < 0 || rs == ld.dummy_req_slot) return;
        const int end_len = is_ragged
            ? (d_past_lens[bi] + (d_cu_seqlens[bi + 1] - d_cu_seqlens[bi]))
            : d_past_lens[bi];
        const int comm_blks = end_len >> 2;
        const int32_t* pt_row = kv_page_table ? (kv_page_table + static_cast<int64_t>(rs) * max_pages_per_req) : nullptr;
        for (int b = threadIdx.x; b < comm_blks; b += 256) {
            q4_touch_gid(ld, sc, q4_page_to_phys(pt_row, b), rs, cur_step, evict_policy, local_hits);
        }
    } else {
        // Sparse batched (1 CTA per query row r = 0..B*W-1)
        const int r = blockIdx.x;
        if (r >= B * W) return;
        const int bi = r / W;
        const int rs = d_req_slots[bi];
        if (rs < 0 || rs == ld.dummy_req_slot) return;
        const int comm_blks = d_past_lens[bi] >> 2;
        if (comm_blks <= 0) return;
        const int32_t* pt_row = kv_page_table ? (kv_page_table + static_cast<int64_t>(rs) * max_pages_per_req) : nullptr;
        const int32_t* row    = topk_blocks + static_cast<int64_t>(r) * 512;
        for (int k = threadIdx.x; k < 512; k += 256) {
            int b = __ldg(row + k);
            if (b >= 0 && b < comm_blks) {
                q4_touch_gid(ld, sc, q4_page_to_phys(pt_row, b), rs, cur_step, evict_policy, local_hits);
            }
        }
    }
    if (local_hits > 0u) atomicAdd(sc.num_hits, local_hits);
}

// ============================================================================
// 5. Phase 2a (S1 / S3a UVA) & Phase 2b (S2 / S3b DMA)
// ============================================================================

template <bool IS_BF16, bool IS_COMP>
__global__ void __launch_bounds__(128, 4) q4_tiered_alloc_fetch_uva_k(
    Q4TieredLayerDev ld,
    Q4TieredScratchDev sc,
    int active_batch_size,
    int evict_policy,
    bool is_prefill
) {
    const uint32_t n_miss = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
    if (blockIdx.x >= n_miss) return;

    const int tid = threadIdx.x;
    const uint32_t cur_step = *sc.step_counter;
    __shared__ uint32_t s_dst_entry;
    __shared__ int32_t  s_host_gid;

    for (uint32_t m = blockIdx.x; m < n_miss; m += gridDim.x) {
        if (tid == 0) {
            int32_t gid = sc.miss_gids[m];
            int32_t rs  = sc.miss_req_slots[m];
            uint32_t did_evict = 0u;
            uint32_t dst_entry = q4_allocate_victim_slot_dev(
                ld, sc, cur_step, gid, rs, active_batch_size, evict_policy, is_prefill, did_evict
            );
            sc.miss_dst_slots[m] = static_cast<int32_t>(dst_entry);
            ld.dir[gid] = dst_entry;
            if (did_evict) atomicAdd(sc.num_evicts, 1u);
            if ((dst_entry & DIR_OVERFLOW_BIT) != 0u) atomicAdd(sc.num_overflows, 1u);
            s_dst_entry = dst_entry;
            s_host_gid  = gid;
        }
        __syncthreads();

        const uint32_t dst_entry = s_dst_entry;
        const int32_t  gid       = s_host_gid;
        const int32_t  gpu_blk   = ((dst_entry & DIR_OVERFLOW_BIT) != 0u)
                                 ? (ld.overflow_blk_base + static_cast<int32_t>(dst_entry & DIR_SLOT_MASK))
                                 : static_cast<int32_t>(dst_entry & DIR_SLOT_MASK);

        if constexpr (!IS_BF16) {
            q4_copy_fp4_blk_host_to_slab(ld.d_host_kv_uva + static_cast<int64_t>(gid) * Q4_FP4_BLK_BYTES, ld, gpu_blk);
        } else if constexpr (!IS_COMP) {
            q4_copy_bf16_blk_host_to_slab(ld.d_host_kv_uva + static_cast<int64_t>(gid) * Q4_BF16_BLK_BYTES, ld, gpu_blk);
        } else {
            const uint8_t* src = ld.d_host_kv_uva + static_cast<int64_t>(gid) * Q4_EXP4_BLK_STRIDE;
            const int64_t tok0 = static_cast<int64_t>(gpu_blk) * 4;
            q4_exp4_decode_half_cta128<true>(src,                       ld.d_host_raw_ov_uva, reinterpret_cast<uint16_t*>(ld.kv_k_bf16 + tok0 * Q4_KV_DIM));
            q4_exp4_decode_half_cta128<true>(src + Q4_EXP4_HALF_STRIDE, ld.d_host_raw_ov_uva, reinterpret_cast<uint16_t*>(ld.kv_v_bf16 + tok0 * Q4_KV_DIM));
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(32) q4_tiered_accum_stats_k(
    Q4TieredScratchDev sc, uint32_t bytes_per_miss_est
) {
    if (threadIdx.x == 0 && sc.cum_stats) {
        uint32_t h  = *sc.num_hits;
        uint32_t m  = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
        uint32_t ev = *sc.num_evicts;
        uint32_t ov = *sc.num_overflows;
        sc.cum_stats[0] += h;
        sc.cum_stats[1] += m;
        sc.cum_stats[2] += ev;
        sc.cum_stats[3] += ov;
        sc.cum_stats[4] += (bytes_per_miss_est > 0u) ? (static_cast<uint64_t>(m) * bytes_per_miss_est) : 0ull;
    }
}

__global__ void __launch_bounds__(32) q4_tiered_accum_stats_exact_k(
    Q4TieredScratchDev sc, uint64_t exact_h2d_bytes
) {
    if (threadIdx.x == 0 && sc.cum_stats) {
        uint32_t h  = *sc.num_hits;
        uint32_t m  = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
        uint32_t ev = *sc.num_evicts;
        uint32_t ov = *sc.num_overflows;
        sc.cum_stats[0] += h;
        sc.cum_stats[1] += m;
        sc.cum_stats[2] += ev;
        sc.cum_stats[3] += ov;
        sc.cum_stats[4] += exact_h2d_bytes;
    }
}

__global__ void __launch_bounds__(128) q4_tiered_alloc_victims_only_k(
    Q4TieredLayerDev ld,
    Q4TieredScratchDev sc,
    int active_batch_size,
    int evict_policy,
    bool is_prefill
) {
    const uint32_t n_miss = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
    const uint32_t cur_step = *sc.step_counter;
    for (uint32_t m = blockIdx.x * blockDim.x + threadIdx.x; m < n_miss; m += gridDim.x * blockDim.x) {
        int32_t gid = sc.miss_gids[m];
        int32_t rs  = sc.miss_req_slots[m];
        uint32_t did_evict = 0u;
        uint32_t dst_entry = q4_allocate_victim_slot_dev(
            ld, sc, cur_step, gid, rs, active_batch_size, evict_policy, is_prefill, did_evict
        );
        sc.miss_dst_slots[m] = static_cast<int32_t>(dst_entry);
        ld.dir[gid] = dst_entry;
        if (did_evict) atomicAdd(sc.num_evicts, 1u);
        if ((dst_entry & DIR_OVERFLOW_BIT) != 0u) atomicAdd(sc.num_overflows, 1u);
    }
}

template <bool IS_BF16, bool IS_COMP>
__global__ void __launch_bounds__(128, 4) q4_tiered_unpack_dma_k(
    Q4TieredLayerDev ld,
    Q4TieredScratchDev sc,
    const uint8_t*  __restrict__ d_bounce,
    const uint32_t* __restrict__ d_dma_offsets,
    int num_misses
) {
    const int m = blockIdx.x;
    if (m >= num_misses) return;
    const uint32_t dst_entry = static_cast<uint32_t>(sc.miss_dst_slots[m]);
    const int32_t  gpu_blk   = ((dst_entry & DIR_OVERFLOW_BIT) != 0u)
                             ? (ld.overflow_blk_base + static_cast<int32_t>(dst_entry & DIR_SLOT_MASK))
                             : static_cast<int32_t>(dst_entry & DIR_SLOT_MASK);

    if constexpr (!IS_BF16) {
        q4_copy_fp4_blk_host_to_slab(d_bounce + static_cast<int64_t>(m) * Q4_FP4_BLK_BYTES, ld, gpu_blk);
    } else if constexpr (!IS_COMP) {
        q4_copy_bf16_blk_host_to_slab(d_bounce + static_cast<int64_t>(m) * Q4_BF16_BLK_BYTES, ld, gpu_blk);
    } else {
        // Variable-length compressed bounce: d_dma_offsets[2*m + 0] = K half offset, [2*m + 1] = V half offset
        const int64_t tok0 = static_cast<int64_t>(gpu_blk) * 4;
        const uint8_t* src_k = d_dma_offsets
            ? (d_bounce + static_cast<int64_t>(d_dma_offsets[m * 2 + 0]))
            : (d_bounce + static_cast<int64_t>(m) * Q4_EXP4_DMA_BLK_STRIDE);
        const uint8_t* src_v = d_dma_offsets
            ? (d_bounce + static_cast<int64_t>(d_dma_offsets[m * 2 + 1]))
            : (d_bounce + static_cast<int64_t>(m) * Q4_EXP4_DMA_BLK_STRIDE + Q4_EXP4_DMA_HALF_STRIDE);
        if (src_k[0] == EXP4_FLAG_COMP) {
            q4_exp4_decode_half_cta128<false>(src_k, nullptr, reinterpret_cast<uint16_t*>(ld.kv_k_bf16 + tok0 * Q4_KV_DIM));
        } else {
            q4_copy_bf16_half_cta128(src_k + EXP4_HDR_BYTES, ld.kv_k_bf16 + tok0 * Q4_KV_DIM);
        }
        if (src_v[0] == EXP4_FLAG_COMP) {
            q4_exp4_decode_half_cta128<false>(src_v, nullptr, reinterpret_cast<uint16_t*>(ld.kv_v_bf16 + tok0 * Q4_KV_DIM));
        } else {
            q4_copy_bf16_half_cta128(src_v + EXP4_HDR_BYTES, ld.kv_v_bf16 + tok0 * Q4_KV_DIM);
        }
    }
}

__global__ void __launch_bounds__(256) q4_tiered_clear_overflow_dir_k(
    Q4TieredLayerDev ld, Q4TieredScratchDev sc
) {
    const uint32_t n_miss = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
    for (uint32_t m = blockIdx.x * 256 + threadIdx.x; m < n_miss; m += gridDim.x * 256) {
        uint32_t dst_entry = static_cast<uint32_t>(sc.miss_dst_slots[m]);
        if ((dst_entry & DIR_OVERFLOW_BIT) != 0u) {
            int32_t gid = sc.miss_gids[m];
            atomicCAS(&ld.dir[gid], dst_entry, DIR_INVALID);
        }
    }
}

// ============================================================================
// 6. Phase 3: Build Virtualized GPU Slab Page Table (`d_tiered_pt_all`)
// ============================================================================

__device__ __forceinline__ int32_t q4_dir_to_gpu_blk(const Q4TieredLayerDev& ld, int32_t host_gid) {
    if (host_gid < 0 || host_gid >= ld.max_host_blocks) return 0;
    uint32_t entry = ld.dir[host_gid];
    if (entry == DIR_INVALID || entry == DIR_CLAIMED) return 0;
    return ((entry & DIR_OVERFLOW_BIT) != 0u)
         ? (ld.overflow_blk_base + static_cast<int32_t>(entry & DIR_SLOT_MASK))
         : static_cast<int32_t>(entry & DIR_SLOT_MASK);
}

__global__ void __launch_bounds__(256) q4_tiered_build_phys_pt_prefill_k(
    Q4TieredLayerDev ld,
    const int32_t* __restrict__ topk_blocks,
    const int32_t* __restrict__ pt_row,
    int32_t*       __restrict__ d_tiered_pt_row,
    int mamba_slot, int past_len, int T
) {
    const int end_len   = past_len + T;
    const int end_blk   = end_len >> 2;
    const int first_blk = past_len >> 2;

    if (!topk_blocks) {
        if (blockIdx.x > 0) return;
        for (int b = threadIdx.x; b < end_blk; b += 256) {
            d_tiered_pt_row[b] = q4_dir_to_gpu_blk(ld, q4_page_to_phys(pt_row, b));
        }
        if (threadIdx.x == 0 && (end_len & 3) != 0) {
            d_tiered_pt_row[end_blk] = ld.tail_blk_base + mamba_slot;
        }
    } else {
        const int r = blockIdx.x;
        if (r < T) {
            const int32_t* row = topk_blocks + static_cast<int64_t>(r) * 512;
            for (int k = threadIdx.x; k < 512; k += 256) {
                int b = __ldg(row + k);
                if (b >= 0 && b < end_blk) {
                    d_tiered_pt_row[b] = q4_dir_to_gpu_blk(ld, q4_page_to_phys(pt_row, b));
                }
            }
            const int pos_blk = (past_len + r) >> 2;
            if (threadIdx.x == 0 && pos_blk >= first_blk && pos_blk < end_blk) {
                d_tiered_pt_row[pos_blk] = q4_dir_to_gpu_blk(ld, q4_page_to_phys(pt_row, pos_blk));
            }
            if (r == 0 && threadIdx.x == 0 && (end_len & 3) != 0) {
                d_tiered_pt_row[end_blk] = ld.tail_blk_base + mamba_slot;
            }
        }
    }
}

__global__ void __launch_bounds__(256) q4_tiered_build_phys_pt_batched_k(
    Q4TieredLayerDev ld,
    const int32_t* __restrict__ topk_blocks,
    const int32_t* __restrict__ kv_page_table,
    int32_t*       __restrict__ d_tiered_pt_all,
    int max_pages_per_req,
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_mamba_slots,
    const int32_t* __restrict__ d_past_lens,
    int B, int W, int max_total_len,
    bool is_ragged,
    const int32_t* __restrict__ d_cu_seqlens
) {
    if (!topk_blocks || max_total_len <= 2048) {
        const int bi = blockIdx.x;
        if (bi >= B) return;
        const int rs = d_req_slots[bi];
        const int ms = d_mamba_slots[bi];
        if (rs < 0 || ms < 0) return;
        const int end_len = is_ragged
            ? (d_past_lens[bi] + (d_cu_seqlens[bi + 1] - d_cu_seqlens[bi]))
            : d_past_lens[bi];
        const int comm_blks = end_len >> 2;
        const int32_t* pt_row = kv_page_table ? (kv_page_table + static_cast<int64_t>(rs) * max_pages_per_req) : nullptr;
        int32_t* dst_row = d_tiered_pt_all + static_cast<int64_t>(rs) * max_pages_per_req;
        for (int b = threadIdx.x; b < comm_blks; b += 256) {
            dst_row[b] = q4_dir_to_gpu_blk(ld, q4_page_to_phys(pt_row, b));
        }
        if (threadIdx.x == 0) {
            if (is_ragged) {
                if ((end_len & 3) != 0 && comm_blks < max_pages_per_req) {
                    dst_row[comm_blks] = ld.tail_blk_base + ms;
                }
            } else {
                for (int k = 0; k < 3; ++k) {
                    if (comm_blks + k < max_pages_per_req) {
                        dst_row[comm_blks + k] = ld.verify_blk_base + rs * 3 + k;
                    }
                }
            }
        }
    } else {
        const int r = blockIdx.x;
        if (r >= B * W) return;
        const int bi = r / W;
        const int rs = d_req_slots[bi];
        if (rs < 0 || rs == ld.dummy_req_slot) return;
        const int comm_blks = d_past_lens[bi] >> 2;
        const int32_t* pt_row = kv_page_table ? (kv_page_table + static_cast<int64_t>(rs) * max_pages_per_req) : nullptr;
        int32_t* dst_row = d_tiered_pt_all + static_cast<int64_t>(rs) * max_pages_per_req;
        const int32_t* row = topk_blocks + static_cast<int64_t>(r) * 512;
        for (int k = threadIdx.x; k < 512; k += 256) {
            int b = __ldg(row + k);
            if (b >= 0 && b < comm_blks) {
                dst_row[b] = q4_dir_to_gpu_blk(ld, q4_page_to_phys(pt_row, b));
            }
        }
        if ((r % W) == 0 && threadIdx.x == 0) {
            for (int k = 0; k < 3; ++k) {
                if (comm_blks + k < max_pages_per_req) {
                    dst_row[comm_blks + k] = ld.verify_blk_base + rs * 3 + k;
                }
            }
        }
    }
}

// ============================================================================
// 7. Commit Prefill, Stage Tail/Verify, Commit Verify (W=1/W=8/Tree), Commit Ragged
// ============================================================================

// Convert one BF16 [512] token vector into either BF16 (optional FP4 fake-quant) or FP4_BLOCK16!
// Runs on 1 warp (32 lanes = 32 groups of 16 dims = 512 dims)!
template <bool IS_BF16, bool FAKE_QUANT>
__device__ __forceinline__ void q4_store_one_vec_warp32(
    const __nv_bfloat16* __restrict__ src_512,
    __nv_bfloat16* dst_bf16_512,
    uint8_t* dst_fp4_256,
    uint8_t* dst_sf_32,
    int lane
) {
    const __nv_bfloat16* sp = src_512 + lane * 16;
    if constexpr (IS_BF16 && !FAKE_QUANT) {
        reinterpret_cast<uint4*>(dst_bf16_512 + lane * 16)[0] = reinterpret_cast<const uint4*>(sp)[0];
        reinterpret_cast<uint4*>(dst_bf16_512 + lane * 16)[1] = reinterpret_cast<const uint4*>(sp)[1];
    } else {
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = __bfloat162float(sp[i]);
            amax = fmaxf(amax, fabsf(vals[i]));
        }
        float sf_f = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
        __nv_fp8_e4m3 sf_e4m3(sf_f);
        uint8_t sf_b = *reinterpret_cast<const uint8_t*>(&sf_e4m3);
        float real_sf = q4_fp8_e4m3_to_f32(sf_b);
        float inv_sf  = 1.0f / real_sf;

        if constexpr (IS_BF16) {
            __nv_bfloat16* dp = dst_bf16_512 + lane * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint8_t nib = q4_f32_to_e2m1_nib(vals[i] * inv_sf);
                dp[i] = __float2bfloat16_rn(q4_e2m1_to_f32(nib) * real_sf);
            }
        } else {
            uint8_t* dq = dst_fp4_256 + lane * 8;
            dst_sf_32[lane] = sf_b;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint8_t lo = q4_f32_to_e2m1_nib(vals[2 * i] * inv_sf);
                uint8_t hi = q4_f32_to_e2m1_nib(vals[2 * i + 1] * inv_sf);
                dq[i] = lo | (hi << 4);
            }
        }
    }
}

template <bool IS_BF16, bool WRITE_UVA, bool IS_COMP, bool FAKE_QUANT>
__global__ void __launch_bounds__(128, 4) q4_tiered_commit_prefill_k(
    Q4TieredLayerDev ld,
    Q4TieredScratchDev sc,
    const __nv_bfloat16* __restrict__ qsa_k, // [T, 512]
    const __nv_bfloat16* __restrict__ qsa_v, // [T, 512]
    int T, int past_len, int req_slot, int mamba_slot,
    const int32_t* __restrict__ pt_row,
    uint8_t* __restrict__ d_dma_out,
    int first_blk, int num_blks, int evict_policy
) {
    const int bi = blockIdx.x;
    if (bi >= num_blks) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..3 -> token 0..3
    const int lane = tid & 31;
    const int blk  = first_blk + bi;
    const int pos0 = blk * 4;
    const int host_gid = q4_page_to_phys(pt_row, blk);
    const uint32_t cur_step = max(1u, *sc.step_counter);

    // Step 1: Acquire a Hot Pool slot (or fallback to SMEM staging if hot pool saturated)
    __shared__ uint32_t s_dst_entry;
    if (tid == 0) {
        uint32_t existing = ld.dir[host_gid];
        if (existing < static_cast<uint32_t>(ld.hot_cap)) {
            ld.slot_pin_step[existing] = cur_step;
            s_dst_entry = existing;
        } else {
            uint32_t did_ev = 0u;
            const bool use_pf_part = (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos));
            uint32_t slot = q4_allocate_victim_slot_dev(
                ld, sc, cur_step, host_gid, req_slot, 1, evict_policy, use_pf_part, did_ev
            );
            if ((slot & DIR_OVERFLOW_BIT) == 0u) {
                ld.dir[host_gid] = slot;
                if (did_ev) atomicAdd(sc.num_evicts, 1u);
                s_dst_entry = slot;
            } else {
                s_dst_entry = DIR_INVALID;
            }
        }
    }
    __syncthreads();

    // Assemble the 4-token block into SMEM (for BF16: 8,192 B; for FP4: 2,304 B) so Host L2 commit ALWAYS succeeds
    // even when hot_cap is tiny and s_dst_entry == DIR_INVALID!
    const int tok_p = pos0 + wid;
    const int64_t tail_tok = static_cast<int64_t>(ld.tail_blk_base + mamba_slot) * 4 + wid;
    if constexpr (IS_BF16) {
        __shared__ uint4 s_k[Q4_BF16_HALF_U4]; // 4,096 B
        __shared__ uint4 s_v[Q4_BF16_HALF_U4]; // 4,096 B
        __nv_bfloat16* sk_tok = reinterpret_cast<__nv_bfloat16*>(s_k) + wid * 512;
        __nv_bfloat16* sv_tok = reinterpret_cast<__nv_bfloat16*>(s_v) + wid * 512;
        if (tok_p < past_len) {
            const uint4* tk4 = reinterpret_cast<const uint4*>(ld.kv_k_bf16 + tail_tok * 512);
            const uint4* tv4 = reinterpret_cast<const uint4*>(ld.kv_v_bf16 + tail_tok * 512);
            reinterpret_cast<uint4*>(sk_tok)[lane]      = tk4[lane];
            reinterpret_cast<uint4*>(sk_tok)[lane + 32] = tk4[lane + 32];
            reinterpret_cast<uint4*>(sv_tok)[lane]      = tv4[lane];
            reinterpret_cast<uint4*>(sv_tok)[lane + 32] = tv4[lane + 32];
        } else {
            int64_t off = static_cast<int64_t>(tok_p - past_len) * 512;
            q4_store_one_vec_warp32<true, FAKE_QUANT>(qsa_k + off, sk_tok, nullptr, nullptr, lane);
            q4_store_one_vec_warp32<true, FAKE_QUANT>(qsa_v + off, sv_tok, nullptr, nullptr, lane);
        }
        __syncthreads();

        // Warm GPU Hot Pool if slot acquired
        if (s_dst_entry < static_cast<uint32_t>(ld.hot_cap)) {
            const int64_t dst_tok0 = static_cast<int64_t>(s_dst_entry) * 4;
            q4_copy_bf16_half_cta128(s_k, ld.kv_k_bf16 + dst_tok0 * 512);
            q4_copy_bf16_half_cta128(s_v, ld.kv_v_bf16 + dst_tok0 * 512);
        }
        // ALWAYS commit to Host L2 (UVA or DMA bounce)
        const uint16_t* sk_u16 = reinterpret_cast<const uint16_t*>(s_k);
        const uint16_t* sv_u16 = reinterpret_cast<const uint16_t*>(s_v);
        if constexpr (WRITE_UVA) {
            if constexpr (!IS_COMP) {
                uint8_t* dst = ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * Q4_BF16_BLK_BYTES;
                q4_copy_bf16_half_cta128(s_k, dst);
                q4_copy_bf16_half_cta128(s_v, dst + Q4_BF16_HALF_BYTES);
                if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_BF16_BLK_BYTES);
            } else {
                uint8_t* dst = ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * Q4_EXP4_BLK_STRIDE;
                uint32_t r0 = 0u, e0 = 0u, r1 = 0u, e1 = 0u;
                uint32_t b0 = q4_exp4_encode_half_cta128(sk_u16, dst,                       ld.d_host_raw_ov_uva, ld.d_raw_ov_alloc_ctr, ld.raw_ov_cap, r0, e0);
                uint32_t b1 = q4_exp4_encode_half_cta128(sv_u16, dst + Q4_EXP4_HALF_STRIDE, ld.d_host_raw_ov_uva, ld.d_raw_ov_alloc_ctr, ld.raw_ov_cap, r1, e1);
                if (tid == 0 && sc.cum_stats) {
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), b0 + b1);
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 2ull);
                    if (r0 + r1) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), static_cast<unsigned long long>(r0 + r1));
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), b0 + b1);
                }
            }
        } else if (d_dma_out) {
            if constexpr (!IS_COMP) {
                uint8_t* dst = d_dma_out + static_cast<int64_t>(bi) * Q4_BF16_BLK_BYTES;
                q4_copy_bf16_half_cta128(s_k, dst);
                q4_copy_bf16_half_cta128(s_v, dst + Q4_BF16_HALF_BYTES);
                if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_BF16_BLK_BYTES);
            } else {
                uint8_t* dst = d_dma_out + static_cast<int64_t>(bi) * Q4_EXP4_DMA_BLK_STRIDE;
                uint32_t r0 = 0u, e0 = 0u, r1 = 0u, e1 = 0u;
                uint32_t b0 = q4_exp4_encode_half_cta128(sk_u16, dst,                           nullptr, nullptr, 0, r0, e0);
                if (r0) q4_copy_bf16_half_cta128(s_k, dst + EXP4_HDR_BYTES);
                uint32_t b1 = q4_exp4_encode_half_cta128(sv_u16, dst + Q4_EXP4_DMA_HALF_STRIDE, nullptr, nullptr, 0, r1, e1);
                if (r1) q4_copy_bf16_half_cta128(s_v, dst + Q4_EXP4_DMA_HALF_STRIDE + EXP4_HDR_BYTES);
                if (tid == 0 && sc.cum_stats) {
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), b0 + b1);
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 2ull);
                    if (r0 + r1) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), static_cast<unsigned long long>(r0 + r1));
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), b0 + b1);
                }
            }
        }
    } else {
        // FP4_BLOCK16: packed 2,304 B = 144 uint4 in SMEM!
        __shared__ uint4 s_fp4[Q4_FP4_BLK_U4];
        uint8_t* sb = reinterpret_cast<uint8_t*>(s_fp4);
        uint8_t* skq = sb + Q4_FP4_K_Q_OFF + wid * 256;
        uint8_t* sks = sb + Q4_FP4_K_S_OFF + wid * 32;
        uint8_t* svq = sb + Q4_FP4_V_Q_OFF + wid * 256;
        uint8_t* svs = sb + Q4_FP4_V_S_OFF + wid * 32;
        if (tok_p < past_len) {
            if (lane < 16) {
                reinterpret_cast<uint4*>(skq)[lane] = reinterpret_cast<const uint4*>(ld.kv_k_fp4 + tail_tok * 256)[lane];
                reinterpret_cast<uint4*>(svq)[lane] = reinterpret_cast<const uint4*>(ld.kv_v_fp4 + tail_tok * 256)[lane];
            }
            if (lane < 2) {
                reinterpret_cast<uint4*>(sks)[lane] = reinterpret_cast<const uint4*>(ld.kv_k_sf + tail_tok * 32)[lane];
                reinterpret_cast<uint4*>(svs)[lane] = reinterpret_cast<const uint4*>(ld.kv_v_sf + tail_tok * 32)[lane];
            }
        } else {
            int64_t off = static_cast<int64_t>(tok_p - past_len) * 512;
            q4_store_one_vec_warp32<false, false>(qsa_k + off, nullptr, skq, sks, lane);
            q4_store_one_vec_warp32<false, false>(qsa_v + off, nullptr, svq, svs, lane);
        }
        __syncthreads();

        if (s_dst_entry < static_cast<uint32_t>(ld.hot_cap)) {
            q4_copy_fp4_blk_host_to_slab(sb, ld, static_cast<int32_t>(s_dst_entry));
        }
        if constexpr (WRITE_UVA) {
            uint4* d4 = reinterpret_cast<uint4*>(ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * Q4_FP4_BLK_BYTES);
            d4[tid] = s_fp4[tid];
            if (tid < Q4_FP4_BLK_U4 - 128) d4[tid + 128] = s_fp4[tid + 128];
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_FP4_BLK_BYTES);
        } else if (d_dma_out) {
            uint4* d4 = reinterpret_cast<uint4*>(d_dma_out + static_cast<int64_t>(bi) * Q4_FP4_BLK_BYTES);
            d4[tid] = s_fp4[tid];
            if (tid < Q4_FP4_BLK_U4 - 128) d4[tid + 128] = s_fp4[tid + 128];
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_FP4_BLK_BYTES);
        }
    }
}

template <bool IS_BF16, bool FAKE_QUANT>
__global__ void __launch_bounds__(128) q4_tiered_save_prefill_tail_k(
    Q4TieredLayerDev ld,
    const __nv_bfloat16* __restrict__ qsa_k,
    const __nv_bfloat16* __restrict__ qsa_v,
    int T, int past_len, int mamba_slot
) {
    const int end_len    = past_len + T;
    const int tail_start = max(past_len, end_len & ~3);
    const int tail_n     = end_len - tail_start;
    const int wid        = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    if (wid >= tail_n) return;
    const int pos = tail_start + wid;
    const int64_t src_off = static_cast<int64_t>(pos - past_len) * 512;
    const int64_t dst_tok = static_cast<int64_t>(ld.tail_blk_base + mamba_slot) * 4 + (pos & 3);
    if constexpr (IS_BF16) {
        q4_store_one_vec_warp32<true, FAKE_QUANT>(qsa_k + src_off, ld.kv_k_bf16 + dst_tok * 512, nullptr, nullptr, lane);
        q4_store_one_vec_warp32<true, FAKE_QUANT>(qsa_v + src_off, ld.kv_v_bf16 + dst_tok * 512, nullptr, nullptr, lane);
    } else {
        q4_store_one_vec_warp32<false, false>(qsa_k + src_off, nullptr, ld.kv_k_fp4 + dst_tok * 256, ld.kv_k_sf + dst_tok * 32, lane);
        q4_store_one_vec_warp32<false, false>(qsa_v + src_off, nullptr, ld.kv_v_fp4 + dst_tok * 256, ld.kv_v_sf + dst_tok * 32, lane);
    }
}

// Stage open tail (0..3 tokens) -> verify_blk_base[rs*3 + 0] and map d_tiered_pt_all[rs, comm_blk + 0..2]
__global__ void __launch_bounds__(128) q4_tiered_stage_tail_verify_k(
    Q4TieredLayerDev ld,
    int32_t*       __restrict__ d_tiered_pt_all,
    int max_pages_per_req,
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_mamba_slots,
    const int32_t* __restrict__ d_past_lens,
    int B
) {
    const int bi = blockIdx.x;
    if (bi >= B) return;
    const int rs = d_req_slots[bi];
    const int ms = d_mamba_slots[bi];
    if (rs < 0 || ms < 0) return;
    const int past = d_past_lens[bi];
    const int comm_blks = past >> 2;
    const int tail_n = past & 3;
    const int32_t tail_blk = ld.tail_blk_base + ms;
    const int32_t ver_blk0 = ld.verify_blk_base + rs * 3;

    for (int t = 0; t < tail_n; ++t) {
        q4_copy_token_slab(ld, static_cast<int64_t>(tail_blk) * 4 + t, static_cast<int64_t>(ver_blk0) * 4 + t);
    }
    if (threadIdx.x == 0) {
        int32_t* dst_row = d_tiered_pt_all + static_cast<int64_t>(rs) * max_pages_per_req;
        for (int k = 0; k < 3; ++k) {
            if (comm_blks + k < max_pages_per_req) {
                dst_row[comm_blks + k] = ver_blk0 + k;
            }
        }
    }
}

// Commit accepted tokens across ALL 10 QSA layers (grid = (B, 10), block = 128)!
// Handles Decode W=1, Linear Verify W=8, AND Tree Verify (st->win_path[k])!
template <bool IS_BF16, bool WRITE_UVA, bool IS_COMP>
__global__ void __launch_bounds__(128, 4) q4_tiered_commit_verify_all_k(
    const Q4TieredLayerDev* __restrict__ layers, // [10]
    Q4TieredScratchDev sc,
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_mamba_slots,
    const int32_t* __restrict__ d_past_lens,
    const int32_t* __restrict__ d_accept_lens,
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    int B, int W, int max_slots,
    uint8_t* __restrict__ d_dma_out,
    int32_t* __restrict__ d_dma_gids,
    int evict_policy,
    const sm89::TreeVerifyState* __restrict__ tree_state
) {
    const int bi = blockIdx.x;
    const int qi = blockIdx.y;
    if (bi >= B || qi >= Q4_NUM_QSA_LAYERS) return;

    const int tid = threadIdx.x;
    const int rs  = d_req_slots[bi];
    const int ms  = d_mamba_slots[bi];
    const int dma_idx_base = (qi * B + bi) * 2;
    if (tid == 0 && d_dma_gids) {
        d_dma_gids[dma_idx_base + 0] = -1;
        d_dma_gids[dma_idx_base + 1] = -1;
    }
    if (rs < 0 || ms < 0) return;

    const Q4TieredLayerDev& ld = layers[qi];
    if (rs == ld.dummy_req_slot) return;
    const int start_pos = d_past_lens[bi];
    if (start_pos < 0) return;

    const int n_acc = (d_accept_lens != nullptr && W > 1)
        ? max(1, min(d_accept_lens[bi], W))
        : 1;
    const bool use_tree = (tree_state != nullptr && tree_state->active != 0 && bi == 0);
    const int32_t* pt_row = kv_page_table ? (kv_page_table + static_cast<int64_t>(rs) * max_pages_per_req) : nullptr;
    const uint32_t cur_step = max(1u, *sc.step_counter);

    const int32_t tail_blk = ld.tail_blk_base + ms;
    const int32_t ver_blk0 = ld.verify_blk_base + rs * 3;
    const int comm_blks0   = start_pos >> 2;

    __shared__ uint32_t s_dst_entry;
    int comp_idx = 0;

    for (int k = 0; k < n_acc; ++k) {
        const int src_k = use_tree ? tree_state->win_path[k] : k;
        const int src_pos = start_pos + src_k;
        const int src_rel_blk = (src_pos >> 2) - comm_blks0;
        const int64_t src_tok = static_cast<int64_t>(ver_blk0 + src_rel_blk) * 4 + (src_pos & 3);

        const int dst_pos = start_pos + k;
        const int off4    = dst_pos & 3;
        const int64_t dst_tok = static_cast<int64_t>(tail_blk) * 4 + off4;

        q4_copy_token_slab(ld, src_tok, dst_tok);
        __syncthreads();

        if (off4 == 3) {
            const int blk      = dst_pos >> 2;
            const int host_gid = q4_page_to_phys(pt_row, blk);
            if (tid == 0) {
                uint32_t existing = ld.dir[host_gid];
                if (existing < static_cast<uint32_t>(ld.hot_cap)) {
                    ld.slot_pin_step[existing] = cur_step;
                    s_dst_entry = existing;
                } else {
                    uint32_t did_ev = 0u;
                    uint32_t slot = q4_allocate_victim_slot_dev(
                        ld, sc, cur_step, host_gid, rs, B, evict_policy, /*is_prefill=*/false, did_ev
                    );
                    if ((slot & DIR_OVERFLOW_BIT) == 0u) {
                        ld.dir[host_gid] = slot;
                        if (did_ev) atomicAdd(sc.num_evicts, 1u);
                        s_dst_entry = slot;
                    } else {
                        s_dst_entry = DIR_INVALID;
                    }
                }
                if (d_dma_gids && comp_idx < 2) d_dma_gids[dma_idx_base + comp_idx] = host_gid;
            }
            __syncthreads();

            if (s_dst_entry < static_cast<uint32_t>(ld.hot_cap)) {
                q4_copy_blk_slab(ld, tail_blk, static_cast<int32_t>(s_dst_entry));
            }
            constexpr size_t dma_rec_b = (!IS_BF16) ? Q4_FP4_BLK_BYTES
                                       : (IS_COMP ? Q4_EXP4_DMA_BLK_STRIDE : Q4_BF16_BLK_BYTES);
            uint8_t* dma_slot = (d_dma_out && comp_idx < 2)
                ? (d_dma_out + static_cast<size_t>(dma_idx_base + comp_idx) * dma_rec_b)
                : nullptr;
            q4_commit_blk_from_slab_to_host<IS_BF16, WRITE_UVA, IS_COMP>(ld, sc, tail_blk, host_gid, dma_slot);
            comp_idx += 1;
            __syncthreads();
        }
    }
}

// Commit newly completed 4-token blocks during Ragged Batched Short Prefill + save open tails
// Grid: (B, max_new_blks_per_req), Block: 128
template <bool IS_BF16, bool WRITE_UVA, bool IS_COMP, bool FAKE_QUANT>
__global__ void __launch_bounds__(128, 4) q4_tiered_commit_ragged_k(
    Q4TieredLayerDev ld,
    Q4TieredScratchDev sc,
    const __nv_bfloat16* __restrict__ qsa_k,
    const __nv_bfloat16* __restrict__ qsa_v,
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_mamba_slots,
    const int32_t* __restrict__ d_past_lens,
    const int32_t* __restrict__ d_cu_seqlens,
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    int B, int max_new_blks_per_req,
    uint8_t* __restrict__ d_dma_out,
    int32_t* __restrict__ d_dma_gids,
    int evict_policy
) {
    const int bi  = blockIdx.x;
    const int kbi = blockIdx.y;
    if (bi >= B || kbi >= max_new_blks_per_req) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int dma_idx = bi * max_new_blks_per_req + kbi;
    if (tid == 0 && d_dma_gids) d_dma_gids[dma_idx] = -1;

    const int rs = d_req_slots[bi];
    const int ms = d_mamba_slots[bi];
    if (rs < 0 || ms < 0) return;

    const int tok_beg = d_cu_seqlens[bi];
    const int tok_end = d_cu_seqlens[bi + 1];
    const int L       = tok_end - tok_beg;
    const int past    = d_past_lens[bi];
    const int end_len = past + L;
    const int first_blk = past >> 2;
    const int end_blk   = end_len >> 2;
    const int num_blks  = end_blk - first_blk;
    if (kbi >= num_blks) return;

    const int blk  = first_blk + kbi;
    const int pos0 = blk * 4;
    const int32_t* pt_row = kv_page_table ? (kv_page_table + static_cast<int64_t>(rs) * max_pages_per_req) : nullptr;
    const int host_gid = q4_page_to_phys(pt_row, blk);
    const uint32_t cur_step = max(1u, *sc.step_counter);

    __shared__ uint32_t s_dst_entry;
    if (tid == 0) {
        uint32_t existing = ld.dir[host_gid];
        if (existing < static_cast<uint32_t>(ld.hot_cap)) {
            ld.slot_pin_step[existing] = cur_step;
            s_dst_entry = existing;
        } else {
            uint32_t did_ev = 0u;
            uint32_t slot = q4_allocate_victim_slot_dev(
                ld, sc, cur_step, host_gid, rs, B, evict_policy, /*is_prefill=*/false, did_ev
            );
            if ((slot & DIR_OVERFLOW_BIT) == 0u) {
                ld.dir[host_gid] = slot;
                if (did_ev) atomicAdd(sc.num_evicts, 1u);
                s_dst_entry = slot;
            } else {
                s_dst_entry = DIR_INVALID;
            }
        }
        if (d_dma_gids) d_dma_gids[dma_idx] = host_gid;
    }
    __syncthreads();

    const int tok_p = pos0 + wid;
    const int64_t tail_tok = static_cast<int64_t>(ld.tail_blk_base + ms) * 4 + wid;
    if constexpr (IS_BF16) {
        __shared__ uint4 s_k[Q4_BF16_HALF_U4];
        __shared__ uint4 s_v[Q4_BF16_HALF_U4];
        __nv_bfloat16* sk_tok = reinterpret_cast<__nv_bfloat16*>(s_k) + wid * 512;
        __nv_bfloat16* sv_tok = reinterpret_cast<__nv_bfloat16*>(s_v) + wid * 512;
        if (tok_p < past) {
            const uint4* tk4 = reinterpret_cast<const uint4*>(ld.kv_k_bf16 + tail_tok * 512);
            const uint4* tv4 = reinterpret_cast<const uint4*>(ld.kv_v_bf16 + tail_tok * 512);
            reinterpret_cast<uint4*>(sk_tok)[lane]      = tk4[lane];
            reinterpret_cast<uint4*>(sk_tok)[lane + 32] = tk4[lane + 32];
            reinterpret_cast<uint4*>(sv_tok)[lane]      = tv4[lane];
            reinterpret_cast<uint4*>(sv_tok)[lane + 32] = tv4[lane + 32];
        } else {
            int64_t off = static_cast<int64_t>(tok_beg + (tok_p - past)) * 512;
            q4_store_one_vec_warp32<true, FAKE_QUANT>(qsa_k + off, sk_tok, nullptr, nullptr, lane);
            q4_store_one_vec_warp32<true, FAKE_QUANT>(qsa_v + off, sv_tok, nullptr, nullptr, lane);
        }
        __syncthreads();

        if (s_dst_entry < static_cast<uint32_t>(ld.hot_cap)) {
            const int64_t dst_tok0 = static_cast<int64_t>(s_dst_entry) * 4;
            q4_copy_bf16_half_cta128(s_k, ld.kv_k_bf16 + dst_tok0 * 512);
            q4_copy_bf16_half_cta128(s_v, ld.kv_v_bf16 + dst_tok0 * 512);
        }
        const uint16_t* sk_u16 = reinterpret_cast<const uint16_t*>(s_k);
        const uint16_t* sv_u16 = reinterpret_cast<const uint16_t*>(s_v);
        if constexpr (WRITE_UVA) {
            if constexpr (!IS_COMP) {
                uint8_t* dst = ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * Q4_BF16_BLK_BYTES;
                q4_copy_bf16_half_cta128(s_k, dst);
                q4_copy_bf16_half_cta128(s_v, dst + Q4_BF16_HALF_BYTES);
                if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_BF16_BLK_BYTES);
            } else {
                uint8_t* dst = ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * Q4_EXP4_BLK_STRIDE;
                uint32_t r0 = 0u, e0 = 0u, r1 = 0u, e1 = 0u;
                uint32_t b0 = q4_exp4_encode_half_cta128(sk_u16, dst,                       ld.d_host_raw_ov_uva, ld.d_raw_ov_alloc_ctr, ld.raw_ov_cap, r0, e0);
                uint32_t b1 = q4_exp4_encode_half_cta128(sv_u16, dst + Q4_EXP4_HALF_STRIDE, ld.d_host_raw_ov_uva, ld.d_raw_ov_alloc_ctr, ld.raw_ov_cap, r1, e1);
                if (tid == 0 && sc.cum_stats) {
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), b0 + b1);
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 2ull);
                    if (r0 + r1) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), static_cast<unsigned long long>(r0 + r1));
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), b0 + b1);
                }
            }
        } else if (d_dma_out) {
            if constexpr (!IS_COMP) {
                uint8_t* dst = d_dma_out + static_cast<int64_t>(dma_idx) * Q4_BF16_BLK_BYTES;
                q4_copy_bf16_half_cta128(s_k, dst);
                q4_copy_bf16_half_cta128(s_v, dst + Q4_BF16_HALF_BYTES);
                if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_BF16_BLK_BYTES);
            } else {
                uint8_t* dst = d_dma_out + static_cast<int64_t>(dma_idx) * Q4_EXP4_DMA_BLK_STRIDE;
                uint32_t r0 = 0u, e0 = 0u, r1 = 0u, e1 = 0u;
                uint32_t b0 = q4_exp4_encode_half_cta128(sk_u16, dst,                           nullptr, nullptr, 0, r0, e0);
                if (r0) q4_copy_bf16_half_cta128(s_k, dst + EXP4_HDR_BYTES);
                uint32_t b1 = q4_exp4_encode_half_cta128(sv_u16, dst + Q4_EXP4_DMA_HALF_STRIDE, nullptr, nullptr, 0, r1, e1);
                if (r1) q4_copy_bf16_half_cta128(s_v, dst + Q4_EXP4_DMA_HALF_STRIDE + EXP4_HDR_BYTES);
                if (tid == 0 && sc.cum_stats) {
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), b0 + b1);
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 2ull);
                    if (r0 + r1) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), static_cast<unsigned long long>(r0 + r1));
                    atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), b0 + b1);
                }
            }
        }
    } else {
        __shared__ uint4 s_fp4[Q4_FP4_BLK_U4];
        uint8_t* sb = reinterpret_cast<uint8_t*>(s_fp4);
        uint8_t* skq = sb + Q4_FP4_K_Q_OFF + wid * 256;
        uint8_t* sks = sb + Q4_FP4_K_S_OFF + wid * 32;
        uint8_t* svq = sb + Q4_FP4_V_Q_OFF + wid * 256;
        uint8_t* svs = sb + Q4_FP4_V_S_OFF + wid * 32;
        if (tok_p < past) {
            if (lane < 16) {
                reinterpret_cast<uint4*>(skq)[lane] = reinterpret_cast<const uint4*>(ld.kv_k_fp4 + tail_tok * 256)[lane];
                reinterpret_cast<uint4*>(svq)[lane] = reinterpret_cast<const uint4*>(ld.kv_v_fp4 + tail_tok * 256)[lane];
            }
            if (lane < 2) {
                reinterpret_cast<uint4*>(sks)[lane] = reinterpret_cast<const uint4*>(ld.kv_k_sf + tail_tok * 32)[lane];
                reinterpret_cast<uint4*>(svs)[lane] = reinterpret_cast<const uint4*>(ld.kv_v_sf + tail_tok * 32)[lane];
            }
        } else {
            int64_t off = static_cast<int64_t>(tok_beg + (tok_p - past)) * 512;
            q4_store_one_vec_warp32<false, false>(qsa_k + off, nullptr, skq, sks, lane);
            q4_store_one_vec_warp32<false, false>(qsa_v + off, nullptr, svq, svs, lane);
        }
        __syncthreads();

        if (s_dst_entry < static_cast<uint32_t>(ld.hot_cap)) {
            q4_copy_fp4_blk_host_to_slab(sb, ld, static_cast<int32_t>(s_dst_entry));
        }
        if constexpr (WRITE_UVA) {
            uint4* d4 = reinterpret_cast<uint4*>(ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * Q4_FP4_BLK_BYTES);
            d4[tid] = s_fp4[tid];
            if (tid < Q4_FP4_BLK_U4 - 128) d4[tid + 128] = s_fp4[tid + 128];
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_FP4_BLK_BYTES);
        } else if (d_dma_out) {
            uint4* d4 = reinterpret_cast<uint4*>(d_dma_out + static_cast<int64_t>(dma_idx) * Q4_FP4_BLK_BYTES);
            d4[tid] = s_fp4[tid];
            if (tid < Q4_FP4_BLK_U4 - 128) d4[tid + 128] = s_fp4[tid + 128];
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), Q4_FP4_BLK_BYTES);
        }
    }
}

template <bool IS_BF16, bool FAKE_QUANT>
__global__ void __launch_bounds__(128) q4_tiered_save_ragged_tail_k(
    Q4TieredLayerDev ld,
    const __nv_bfloat16* __restrict__ qsa_k,
    const __nv_bfloat16* __restrict__ qsa_v,
    const int32_t* __restrict__ d_mamba_slots,
    const int32_t* __restrict__ d_past_lens,
    const int32_t* __restrict__ d_cu_seqlens,
    int B
) {
    const int bi = blockIdx.x;
    if (bi >= B) return;
    const int ms = d_mamba_slots[bi];
    if (ms < 0) return;
    const int tok_beg = d_cu_seqlens[bi];
    const int L       = d_cu_seqlens[bi + 1] - tok_beg;
    const int past    = d_past_lens[bi];
    const int end_len = past + L;
    const int tail_start = max(past, end_len & ~3);
    const int tail_n     = end_len - tail_start;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= tail_n) return;
    const int pos = tail_start + wid;
    const int64_t src_off = static_cast<int64_t>(tok_beg + (pos - past)) * 512;
    const int64_t dst_tok = static_cast<int64_t>(ld.tail_blk_base + ms) * 4 + (pos & 3);
    if constexpr (IS_BF16) {
        q4_store_one_vec_warp32<true, FAKE_QUANT>(qsa_k + src_off, ld.kv_k_bf16 + dst_tok * 512, nullptr, nullptr, lane);
        q4_store_one_vec_warp32<true, FAKE_QUANT>(qsa_v + src_off, ld.kv_v_bf16 + dst_tok * 512, nullptr, nullptr, lane);
    } else {
        q4_store_one_vec_warp32<false, false>(qsa_k + src_off, nullptr, ld.kv_k_fp4 + dst_tok * 256, ld.kv_k_sf + dst_tok * 32, lane);
        q4_store_one_vec_warp32<false, false>(qsa_v + src_off, nullptr, ld.kv_v_fp4 + dst_tok * 256, ld.kv_v_sf + dst_tok * 32, lane);
    }
}

__global__ void __launch_bounds__(128) q4_tiered_clone_tail_k(
    const Q4TieredLayerDev* __restrict__ layers,
    int src_ms, int dst_ms
) {
    const int qi = blockIdx.x;
    if (qi >= Q4_NUM_QSA_LAYERS) return;
    const Q4TieredLayerDev& ld = layers[qi];
    q4_copy_blk_slab(ld, ld.tail_blk_base + src_ms, ld.tail_blk_base + dst_ms);
}

// ============================================================================
// 8. S4 Cross-Layer Predictive Prefetch Kernels
// ============================================================================

__global__ void __launch_bounds__(256) q4_tiered_record_topk_hist_k(
    Q4TieredScratchDev sc,
    int qsa_layer,
    const int32_t* __restrict__ topk_blocks,
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_past_lens,
    int B, int W
) {
    const int bi = blockIdx.x;
    if (bi >= B) return;
    const int rs = d_req_slots[bi];
    if (rs < 0 || rs >= sc.max_pref_reqs) return;
    const int comm_blks = d_past_lens[bi] >> 2;
    const int32_t* pt_row = kv_page_table ? (kv_page_table + static_cast<int64_t>(rs) * max_pages_per_req) : nullptr;
    const int32_t* row    = topk_blocks + static_cast<int64_t>(bi * W) * 512;
    int32_t* dst = sc.last_topk_gids + (static_cast<int64_t>(qsa_layer) * sc.max_pref_reqs + rs) * 512;
    if (threadIdx.x == 0) sc.last_topk_cnt[static_cast<int64_t>(qsa_layer) * sc.max_pref_reqs + rs] = 512;
    for (int k = threadIdx.x; k < 512; k += 256) {
        int b = __ldg(row + k);
        dst[k] = (b >= 0 && b < comm_blks) ? q4_page_to_phys(pt_row, b) : -1;
    }
}

__global__ void __launch_bounds__(32) q4_tiered_pref_reset_k(uint32_t* cnt) {
    if (threadIdx.x == 0) *cnt = 0u;
}

__global__ void __launch_bounds__(256) q4_tiered_pref_collect_k(
    Q4TieredLayerDev next_ld,
    Q4TieredScratchDev sc,
    int next_layer,
    const int32_t* __restrict__ d_req_slots,
    int B, int max_pref
) {
    const int bi = blockIdx.x;
    if (bi >= B) return;
    const int rs = d_req_slots[bi];
    if (rs < 0 || rs >= sc.max_pref_reqs) return;
    const int n = sc.last_topk_cnt[static_cast<int64_t>(next_layer) * sc.max_pref_reqs + rs];
    const int32_t* gids = sc.last_topk_gids + (static_cast<int64_t>(next_layer) * sc.max_pref_reqs + rs) * 512;
    for (int k = threadIdx.x; k < n; k += 256) {
        int32_t g = gids[k];
        if (g < 0 || g >= next_ld.max_host_blocks) continue;
        if (next_ld.dir[g] == DIR_INVALID) {
            if (atomicCAS(&next_ld.dir[g], DIR_INVALID, DIR_CLAIMED) == DIR_INVALID) {
                uint32_t idx = atomicAdd(sc.pref_cnt, 1u);
                if (idx < static_cast<uint32_t>(max_pref)) {
                    sc.pref_gids[idx]      = g;
                    sc.pref_req_slots[idx] = rs;
                } else {
                    atomicCAS(&next_ld.dir[g], DIR_CLAIMED, DIR_INVALID);
                }
            }
        }
    }
}

template <bool IS_BF16, bool IS_COMP>
__global__ void __launch_bounds__(128, 4) q4_tiered_pref_fetch_uva_k(
    Q4TieredLayerDev next_ld,
    Q4TieredScratchDev sc,
    int max_pref
) {
    const uint32_t n = min(*sc.pref_cnt, static_cast<uint32_t>(max_pref));
    if (blockIdx.x >= n) return;
    const int tid = threadIdx.x;
    __shared__ uint32_t s_slot;
    __shared__ int32_t  s_gid;

    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
        if (tid == 0) {
            int32_t gid = sc.pref_gids[i];
            int32_t rs  = sc.pref_req_slots[i];
            uint32_t did_ev = 0u;
            uint32_t slot = q4_allocate_victim_slot_dev(
                next_ld, sc, PIN_PREFETCHED, gid, rs, 1, static_cast<int>(EvictPolicy::GlobalLru), false, did_ev
            );
            if ((slot & DIR_OVERFLOW_BIT) == 0u) {
                next_ld.dir[gid] = slot;
                if (sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[9]), 1ull);
                s_slot = slot;
            } else {
                atomicCAS(&next_ld.dir[gid], DIR_CLAIMED, DIR_INVALID);
                s_slot = DIR_INVALID;
            }
            s_gid = gid;
        }
        __syncthreads();
        if (s_slot < static_cast<uint32_t>(next_ld.hot_cap)) {
            const int32_t gid = s_gid;
            const int32_t gpu_blk = static_cast<int32_t>(s_slot);
            if constexpr (!IS_BF16) {
                q4_copy_fp4_blk_host_to_slab(next_ld.d_host_kv_uva + static_cast<int64_t>(gid) * Q4_FP4_BLK_BYTES, next_ld, gpu_blk);
            } else if constexpr (!IS_COMP) {
                q4_copy_bf16_blk_host_to_slab(next_ld.d_host_kv_uva + static_cast<int64_t>(gid) * Q4_BF16_BLK_BYTES, next_ld, gpu_blk);
            } else {
                const uint8_t* src = next_ld.d_host_kv_uva + static_cast<int64_t>(gid) * Q4_EXP4_BLK_STRIDE;
                const int64_t tok0 = static_cast<int64_t>(gpu_blk) * 4;
                q4_exp4_decode_half_cta128<true>(src,                       next_ld.d_host_raw_ov_uva, reinterpret_cast<uint16_t*>(next_ld.kv_k_bf16 + tok0 * Q4_KV_DIM));
                q4_exp4_decode_half_cta128<true>(src + Q4_EXP4_HALF_STRIDE, next_ld.d_host_raw_ov_uva, reinterpret_cast<uint16_t*>(next_ld.kv_v_bf16 + tok0 * Q4_KV_DIM));
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 9. L3 NVMe (S5) IndexPool Pack/Unpack & Standalone EXP4-EX Codec Batch Kernels
// ============================================================================

template <bool IS_PACK>
__global__ void __launch_bounds__(128) q4_tiered_idx_pages_xfer_k(
    uint8_t* idx_comp_k_fp8, // [10, max_kv_pages, 128]
    float*   idx_comp_k_s,   // [10, max_kv_pages]
    int max_kv_pages,
    const int32_t* __restrict__ page_ids,
    int num_pages,
    uint8_t* __restrict__ packed_buf // [num_pages, 10, 144]
) {
    const int p_i = blockIdx.x;
    const int qi  = blockIdx.y;
    if (p_i >= num_pages || qi >= Q4_NUM_QSA_LAYERS) return;
    const int32_t pg = page_ids[p_i];
    if (pg < 0 || pg >= max_kv_pages) return;

    const int tid = threadIdx.x;
    const int64_t idx = static_cast<int64_t>(qi) * max_kv_pages + pg;
    uint8_t* rec = packed_buf + (static_cast<int64_t>(p_i) * Q4_NUM_QSA_LAYERS + qi) * 144;
    if constexpr (IS_PACK) {
        if (tid < 8) {
            reinterpret_cast<uint4*>(rec)[tid] =
                reinterpret_cast<const uint4*>(idx_comp_k_fp8 + idx * 128)[tid];
        } else if (tid == 8) {
            *reinterpret_cast<float*>(rec + 128) = idx_comp_k_s[idx];
            *reinterpret_cast<uint32_t*>(rec + 132) = 0u;
            *reinterpret_cast<uint64_t*>(rec + 136) = 0ull;
        }
    } else {
        if (tid < 8) {
            reinterpret_cast<uint4*>(idx_comp_k_fp8 + idx * 128)[tid] =
                reinterpret_cast<const uint4*>(rec)[tid];
        } else if (tid == 8) {
            idx_comp_k_s[idx] = *reinterpret_cast<const float*>(rec + 128);
        }
    }
}

__global__ void __launch_bounds__(128, 4) q4_exp4_encode_batch_k(
    const uint16_t* __restrict__ src_kv,
    uint8_t*        __restrict__ dst_slots,
    uint8_t*        __restrict__ raw_ov,
    uint32_t*       __restrict__ raw_ov_ctr,
    int32_t raw_ov_cap,
    uint64_t*       __restrict__ out_stats_3,
    int N
) {
    const int i = blockIdx.x;
    if (i >= N) return;
    const uint16_t* sk = src_kv + static_cast<int64_t>(i) * 4096;
    const uint16_t* sv = sk + 2048;
    uint8_t* dst = dst_slots + static_cast<int64_t>(i) * Q4_EXP4_BLK_STRIDE;
    uint32_t r0 = 0u, e0 = 0u, r1 = 0u, e1 = 0u;
    uint32_t b0 = q4_exp4_encode_half_cta128(sk, dst,                       raw_ov, raw_ov_ctr, raw_ov_cap, r0, e0);
    uint32_t b1 = q4_exp4_encode_half_cta128(sv, dst + Q4_EXP4_HALF_STRIDE, raw_ov, raw_ov_ctr, raw_ov_cap, r1, e1);
    if (threadIdx.x == 0 && out_stats_3) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&out_stats_3[0]), static_cast<unsigned long long>(b0 + b1));
        atomicAdd(reinterpret_cast<unsigned long long*>(&out_stats_3[1]), static_cast<unsigned long long>(r0 + r1));
        atomicAdd(reinterpret_cast<unsigned long long*>(&out_stats_3[2]), static_cast<unsigned long long>(e0 + e1));
    }
}

__global__ void __launch_bounds__(128, 4) q4_exp4_decode_batch_k(
    const uint8_t* __restrict__ src_slots,
    const uint8_t* __restrict__ raw_ov,
    uint16_t*      __restrict__ dst_kv,
    int N
) {
    const int i = blockIdx.x;
    if (i >= N) return;
    const uint8_t* src = src_slots + static_cast<int64_t>(i) * Q4_EXP4_BLK_STRIDE;
    uint16_t* dk = dst_kv + static_cast<int64_t>(i) * 4096;
    uint16_t* dv = dk + 2048;
    q4_exp4_decode_half_cta128<true>(src,                       raw_ov, dk);
    q4_exp4_decode_half_cta128<true>(src + Q4_EXP4_HALF_STRIDE, raw_ov, dv);
}

} // namespace

// ============================================================================
// Public Host Launchers
// ============================================================================

void qwen4_tiered_reset_layer_sm89(const Q4TieredLayerDev& ld, cudaStream_t s) {
    if (ld.dir && ld.max_host_blocks > 0) {
        q4_tiered_reset_dir_k<<<(ld.max_host_blocks + 255) / 256, 256, 0, s>>>(ld.dir, ld.max_host_blocks);
    }
    if (ld.hot_cap > 0) {
        q4_tiered_reset_slots_k<<<(ld.hot_cap + 255) / 256, 256, 0, s>>>(ld);
    }
}

void qwen4_tiered_invalidate_pages_sm89(
    const Q4TieredLayerDev* d_layers_10,
    const int32_t* d_host_pages,
    int num_pages,
    cudaStream_t s
) {
    if (!d_layers_10 || !d_host_pages || num_pages <= 0) return;
    int total = num_pages * Q4_NUM_QSA_LAYERS;
    q4_tiered_invalidate_pages_k<<<(total + 255) / 256, 256, 0, s>>>(d_layers_10, d_host_pages, num_pages);
}

void qwen4_tiered_decay_freq_sm89(const Q4TieredLayerDev& ld, cudaStream_t s) {
    if (ld.slot_freq && ld.hot_cap > 0) {
        q4_tiered_decay_freq_k<<<(ld.hot_cap + 255) / 256, 256, 0, s>>>(ld.slot_freq, ld.hot_cap);
    }
}

void qwen4_tiered_pin_collect_prefill_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const int32_t* topk_blocks,
    const int32_t* pt_row,
    int req_slot, int past_len, int T,
    int evict_policy,
    cudaStream_t s
) {
    if (T <= 0) return;
    q4_tiered_begin_step_k<<<1, 32, 0, s>>>(sc);
    int grid = topk_blocks ? T : 1;
    q4_tiered_pin_collect_prefill_k<<<grid, 256, 0, s>>>(
        ld, sc, topk_blocks, pt_row, req_slot, past_len, T, evict_policy
    );
}

void qwen4_tiered_pin_collect_batched_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const int32_t* topk_blocks,
    const int32_t* kv_page_table,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_past_lens,
    int B, int W, int max_total_len,
    int evict_policy,
    bool is_ragged,
    const int32_t* d_cu_seqlens,
    cudaStream_t s
) {
    if (B <= 0) return;
    q4_tiered_begin_step_k<<<1, 32, 0, s>>>(sc);
    int grid = (!topk_blocks || max_total_len <= 2048) ? B : (B * W);
    q4_tiered_pin_collect_batched_k<<<grid, 256, 0, s>>>(
        ld, sc, topk_blocks, kv_page_table, max_pages_per_req,
        d_req_slots, d_past_lens, B, W, max_total_len, evict_policy, is_ragged, d_cu_seqlens
    );
}

void qwen4_tiered_alloc_fetch_uva_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    int max_grid_blocks,
    int active_batch_size,
    int evict_policy,
    bool is_comp,
    bool is_prefill,
    cudaStream_t s
) {
    int g = std::max(1, max_grid_blocks);
    uint32_t est_b = 0u;
    if (!ld.is_bf16_kv) {
        q4_tiered_alloc_fetch_uva_k<false, false><<<g, 128, 0, s>>>(ld, sc, active_batch_size, evict_policy, is_prefill);
        est_b = static_cast<uint32_t>(Q4_FP4_BLK_BYTES);
    } else if (!is_comp) {
        q4_tiered_alloc_fetch_uva_k<true, false><<<g, 128, 0, s>>>(ld, sc, active_batch_size, evict_policy, is_prefill);
        est_b = static_cast<uint32_t>(Q4_BF16_BLK_BYTES);
    } else {
        q4_tiered_alloc_fetch_uva_k<true, true><<<g, 128, 0, s>>>(ld, sc, active_batch_size, evict_policy, is_prefill);
        est_b = static_cast<uint32_t>(Q4_EXP4_BLK_STRIDE);
    }
    q4_tiered_accum_stats_k<<<1, 32, 0, s>>>(sc, est_b);
}

void qwen4_tiered_alloc_victims_only_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    int active_batch_size,
    int evict_policy,
    bool is_prefill,
    cudaStream_t s
) {
    q4_tiered_alloc_victims_only_k<<<64, 128, 0, s>>>(ld, sc, active_batch_size, evict_policy, is_prefill);
}

void qwen4_tiered_unpack_dma_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const uint8_t* d_bounce,
    const uint32_t* d_dma_offsets,
    int num_misses,
    bool is_comp,
    uint64_t exact_h2d_bytes,
    cudaStream_t s
) {
    if (num_misses > 0 && d_bounce) {
        if (!ld.is_bf16_kv) {
            q4_tiered_unpack_dma_k<false, false><<<num_misses, 128, 0, s>>>(ld, sc, d_bounce, nullptr, num_misses);
        } else if (!is_comp) {
            q4_tiered_unpack_dma_k<true, false><<<num_misses, 128, 0, s>>>(ld, sc, d_bounce, nullptr, num_misses);
        } else {
            q4_tiered_unpack_dma_k<true, true><<<num_misses, 128, 0, s>>>(ld, sc, d_bounce, d_dma_offsets, num_misses);
        }
    }
    if (sc.cum_stats) {
        q4_tiered_accum_stats_exact_k<<<1, 32, 0, s>>>(sc, exact_h2d_bytes);
    }
}

void qwen4_tiered_build_phys_pt_prefill_sm89(
    const Q4TieredLayerDev& ld,
    const int32_t* topk_blocks,
    const int32_t* pt_row,
    int32_t* d_tiered_pt_row,
    int mamba_slot, int past_len, int T,
    cudaStream_t s
) {
    if (T <= 0) return;
    int grid = topk_blocks ? T : 1;
    q4_tiered_build_phys_pt_prefill_k<<<grid, 256, 0, s>>>(
        ld, topk_blocks, pt_row, d_tiered_pt_row, mamba_slot, past_len, T
    );
}

void qwen4_tiered_build_phys_pt_batched_sm89(
    const Q4TieredLayerDev& ld,
    const int32_t* topk_blocks,
    const int32_t* kv_page_table,
    int32_t* d_tiered_pt_all,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    int B, int W, int max_total_len,
    bool is_ragged,
    const int32_t* d_cu_seqlens,
    cudaStream_t s
) {
    if (B <= 0) return;
    int grid = (!topk_blocks || max_total_len <= 2048) ? B : (B * W);
    q4_tiered_build_phys_pt_batched_k<<<grid, 256, 0, s>>>(
        ld, topk_blocks, kv_page_table, d_tiered_pt_all, max_pages_per_req,
        d_req_slots, d_mamba_slots, d_past_lens, B, W, max_total_len, is_ragged, d_cu_seqlens
    );
}

void qwen4_tiered_clear_overflow_dir_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    cudaStream_t s
) {
    q4_tiered_clear_overflow_dir_k<<<32, 256, 0, s>>>(ld, sc);
}

void qwen4_tiered_commit_prefill_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const __nv_bfloat16* qsa_k,
    const __nv_bfloat16* qsa_v,
    int T, int past_len, int req_slot, int mamba_slot,
    const int32_t* pt_row,
    bool write_uva, bool is_comp, bool fp4_fake_quant,
    uint8_t* d_dma_out,
    int evict_policy,
    cudaStream_t s
) {
    if (T <= 0) return;
    const int first_blk = past_len >> 2;
    const int end_len   = past_len + T;
    const int end_blk   = end_len >> 2;
    const int num_blks  = end_blk - first_blk;

    if (num_blks > 0) {
        if (!ld.is_bf16_kv) {
            if (write_uva)
                q4_tiered_commit_prefill_k<false, true, false, false><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, nullptr, first_blk, num_blks, evict_policy);
            else
                q4_tiered_commit_prefill_k<false, false, false, false><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, d_dma_out, first_blk, num_blks, evict_policy);
        } else if (fp4_fake_quant) {
            if (write_uva && !is_comp)
                q4_tiered_commit_prefill_k<true, true, false, true><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, nullptr, first_blk, num_blks, evict_policy);
            else if (write_uva && is_comp)
                q4_tiered_commit_prefill_k<true, true, true, true><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, nullptr, first_blk, num_blks, evict_policy);
            else if (!write_uva && !is_comp)
                q4_tiered_commit_prefill_k<true, false, false, true><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, d_dma_out, first_blk, num_blks, evict_policy);
            else
                q4_tiered_commit_prefill_k<true, false, true, true><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, d_dma_out, first_blk, num_blks, evict_policy);
        } else {
            if (write_uva && !is_comp)
                q4_tiered_commit_prefill_k<true, true, false, false><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, nullptr, first_blk, num_blks, evict_policy);
            else if (write_uva && is_comp)
                q4_tiered_commit_prefill_k<true, true, true, false><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, nullptr, first_blk, num_blks, evict_policy);
            else if (!write_uva && !is_comp)
                q4_tiered_commit_prefill_k<true, false, false, false><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, d_dma_out, first_blk, num_blks, evict_policy);
            else
                q4_tiered_commit_prefill_k<true, false, true, false><<<num_blks, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, T, past_len, req_slot, mamba_slot, pt_row, d_dma_out, first_blk, num_blks, evict_policy);
        }
    }
    if ((end_len & 3) != 0) {
        if (!ld.is_bf16_kv)
            q4_tiered_save_prefill_tail_k<false, false><<<1, 128, 0, s>>>(ld, qsa_k, qsa_v, T, past_len, mamba_slot);
        else if (fp4_fake_quant)
            q4_tiered_save_prefill_tail_k<true, true><<<1, 128, 0, s>>>(ld, qsa_k, qsa_v, T, past_len, mamba_slot);
        else
            q4_tiered_save_prefill_tail_k<true, false><<<1, 128, 0, s>>>(ld, qsa_k, qsa_v, T, past_len, mamba_slot);
    }
}

void qwen4_tiered_stage_tail_verify_sm89(
    const Q4TieredLayerDev& ld,
    int32_t* d_tiered_pt_all,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    int B,
    cudaStream_t s
) {
    if (B <= 0) return;
    q4_tiered_stage_tail_verify_k<<<B, 128, 0, s>>>(
        ld, d_tiered_pt_all, max_pages_per_req, d_req_slots, d_mamba_slots, d_past_lens, B
    );
}

void qwen4_tiered_commit_verify_all_layers_sm89(
    const Q4TieredLayerDev* d_layers_10,
    const Q4TieredScratchDev& sc,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_accept_lens,
    const int32_t* kv_page_table,
    int max_pages_per_req,
    int B, int W, int max_slots,
    bool is_bf16_kv, bool write_uva, bool is_comp,
    uint8_t* d_dma_out,
    int32_t* d_dma_gids,
    int evict_policy,
    const sm89::TreeVerifyState* tree_state,
    cudaStream_t s
) {
    if (B <= 0) return;
    dim3 grid(B, Q4_NUM_QSA_LAYERS);
    if (!is_bf16_kv) {
        if (write_uva)
            q4_tiered_commit_verify_all_k<false, true, false><<<grid, 128, 0, s>>>(
                d_layers_10, sc, d_req_slots, d_mamba_slots, d_past_lens, d_accept_lens,
                kv_page_table, max_pages_per_req, B, W, max_slots, nullptr, nullptr, evict_policy, tree_state);
        else
            q4_tiered_commit_verify_all_k<false, false, false><<<grid, 128, 0, s>>>(
                d_layers_10, sc, d_req_slots, d_mamba_slots, d_past_lens, d_accept_lens,
                kv_page_table, max_pages_per_req, B, W, max_slots, d_dma_out, d_dma_gids, evict_policy, tree_state);
    } else if (write_uva && !is_comp) {
        q4_tiered_commit_verify_all_k<true, true, false><<<grid, 128, 0, s>>>(
            d_layers_10, sc, d_req_slots, d_mamba_slots, d_past_lens, d_accept_lens,
            kv_page_table, max_pages_per_req, B, W, max_slots, nullptr, nullptr, evict_policy, tree_state);
    } else if (write_uva && is_comp) {
        q4_tiered_commit_verify_all_k<true, true, true><<<grid, 128, 0, s>>>(
            d_layers_10, sc, d_req_slots, d_mamba_slots, d_past_lens, d_accept_lens,
            kv_page_table, max_pages_per_req, B, W, max_slots, nullptr, nullptr, evict_policy, tree_state);
    } else if (!write_uva && !is_comp) {
        q4_tiered_commit_verify_all_k<true, false, false><<<grid, 128, 0, s>>>(
            d_layers_10, sc, d_req_slots, d_mamba_slots, d_past_lens, d_accept_lens,
            kv_page_table, max_pages_per_req, B, W, max_slots, d_dma_out, d_dma_gids, evict_policy, tree_state);
    } else {
        q4_tiered_commit_verify_all_k<true, false, true><<<grid, 128, 0, s>>>(
            d_layers_10, sc, d_req_slots, d_mamba_slots, d_past_lens, d_accept_lens,
            kv_page_table, max_pages_per_req, B, W, max_slots, d_dma_out, d_dma_gids, evict_policy, tree_state);
    }
}

void qwen4_tiered_commit_ragged_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const __nv_bfloat16* qsa_k,
    const __nv_bfloat16* qsa_v,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_cu_seqlens,
    const int32_t* kv_page_table,
    int max_pages_per_req,
    int B, int max_new_blks_per_req,
    bool write_uva, bool is_comp, bool fp4_fake_quant,
    uint8_t* d_dma_out,
    int32_t* d_dma_gids,
    int evict_policy,
    cudaStream_t s
) {
    if (B <= 0) return;
    if (max_new_blks_per_req > 0) {
        dim3 grid(B, max_new_blks_per_req);
        if (!ld.is_bf16_kv) {
            if (write_uva)
                q4_tiered_commit_ragged_k<false, true, false, false><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, nullptr, nullptr, evict_policy);
            else
                q4_tiered_commit_ragged_k<false, false, false, false><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, d_dma_out, d_dma_gids, evict_policy);
        } else if (fp4_fake_quant) {
            if (write_uva && !is_comp)
                q4_tiered_commit_ragged_k<true, true, false, true><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, nullptr, nullptr, evict_policy);
            else if (write_uva && is_comp)
                q4_tiered_commit_ragged_k<true, true, true, true><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, nullptr, nullptr, evict_policy);
            else if (!write_uva && !is_comp)
                q4_tiered_commit_ragged_k<true, false, false, true><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, d_dma_out, d_dma_gids, evict_policy);
            else
                q4_tiered_commit_ragged_k<true, false, true, true><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, d_dma_out, d_dma_gids, evict_policy);
        } else {
            if (write_uva && !is_comp)
                q4_tiered_commit_ragged_k<true, true, false, false><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, nullptr, nullptr, evict_policy);
            else if (write_uva && is_comp)
                q4_tiered_commit_ragged_k<true, true, true, false><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, nullptr, nullptr, evict_policy);
            else if (!write_uva && !is_comp)
                q4_tiered_commit_ragged_k<true, false, false, false><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, d_dma_out, d_dma_gids, evict_policy);
            else
                q4_tiered_commit_ragged_k<true, false, true, false><<<grid, 128, 0, s>>>(
                    ld, sc, qsa_k, qsa_v, d_req_slots, d_mamba_slots, d_past_lens, d_cu_seqlens,
                    kv_page_table, max_pages_per_req, B, max_new_blks_per_req, d_dma_out, d_dma_gids, evict_policy);
        }
    }
    if (!ld.is_bf16_kv)
        q4_tiered_save_ragged_tail_k<false, false><<<B, 128, 0, s>>>(ld, qsa_k, qsa_v, d_mamba_slots, d_past_lens, d_cu_seqlens, B);
    else if (fp4_fake_quant)
        q4_tiered_save_ragged_tail_k<true, true><<<B, 128, 0, s>>>(ld, qsa_k, qsa_v, d_mamba_slots, d_past_lens, d_cu_seqlens, B);
    else
        q4_tiered_save_ragged_tail_k<true, false><<<B, 128, 0, s>>>(ld, qsa_k, qsa_v, d_mamba_slots, d_past_lens, d_cu_seqlens, B);
}

void qwen4_tiered_clone_tail_sm89(
    const Q4TieredLayerDev* d_layers_10,
    int src_mamba_slot, int dst_mamba_slot,
    bool /*is_bf16_kv*/,
    cudaStream_t s
) {
    if (!d_layers_10 || src_mamba_slot < 0 || dst_mamba_slot < 0) return;
    q4_tiered_clone_tail_k<<<Q4_NUM_QSA_LAYERS, 128, 0, s>>>(d_layers_10, src_mamba_slot, dst_mamba_slot);
}

void qwen4_tiered_record_topk_hist_sm89(
    const Q4TieredScratchDev& sc,
    int qsa_layer,
    const int32_t* topk_blocks,
    const int32_t* kv_page_table,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_past_lens,
    int B, int W,
    cudaStream_t s
) {
    if (B <= 0 || !topk_blocks || !sc.last_topk_gids) return;
    q4_tiered_record_topk_hist_k<<<B, 256, 0, s>>>(
        sc, qsa_layer, topk_blocks, kv_page_table, max_pages_per_req, d_req_slots, d_past_lens, B, W
    );
}

void qwen4_tiered_prefetch_next_uva_sm89(
    const Q4TieredLayerDev& next_ld,
    const Q4TieredScratchDev& sc,
    int next_qsa_layer,
    const int32_t* d_req_slots,
    int B, int max_pref, bool is_comp,
    cudaStream_t pref_stream
) {
    if (B <= 0 || max_pref <= 0 || !sc.pref_cnt) return;
    q4_tiered_pref_reset_k<<<1, 32, 0, pref_stream>>>(sc.pref_cnt);
    q4_tiered_pref_collect_k<<<B, 256, 0, pref_stream>>>(next_ld, sc, next_qsa_layer, d_req_slots, B, max_pref);
    int g = std::min(max_pref, 64);
    if (!next_ld.is_bf16_kv) {
        q4_tiered_pref_fetch_uva_k<false, false><<<g, 128, 0, pref_stream>>>(next_ld, sc, max_pref);
    } else if (!is_comp) {
        q4_tiered_pref_fetch_uva_k<true, false><<<g, 128, 0, pref_stream>>>(next_ld, sc, max_pref);
    } else {
        q4_tiered_pref_fetch_uva_k<true, true><<<g, 128, 0, pref_stream>>>(next_ld, sc, max_pref);
    }
}

void qwen4_tiered_pack_idx_pages_sm89(
    const uint8_t* idx_comp_k_fp8,
    const float*   idx_comp_k_s,
    int max_kv_pages,
    const int32_t* d_page_ids,
    int num_pages,
    uint8_t* d_out_idx_144,
    cudaStream_t s
) {
    if (num_pages <= 0) return;
    dim3 grid(num_pages, Q4_NUM_QSA_LAYERS);
    q4_tiered_idx_pages_xfer_k<true><<<grid, 128, 0, s>>>(
        const_cast<uint8_t*>(idx_comp_k_fp8), const_cast<float*>(idx_comp_k_s),
        max_kv_pages, d_page_ids, num_pages, d_out_idx_144
    );
}

void qwen4_tiered_unpack_idx_pages_sm89(
    uint8_t* idx_comp_k_fp8,
    float*   idx_comp_k_s,
    int max_kv_pages,
    const int32_t* d_page_ids,
    int num_pages,
    const uint8_t* d_in_idx_144,
    cudaStream_t s
) {
    if (num_pages <= 0) return;
    dim3 grid(num_pages, Q4_NUM_QSA_LAYERS);
    q4_tiered_idx_pages_xfer_k<false><<<grid, 128, 0, s>>>(
        idx_comp_k_fp8, idx_comp_k_s, max_kv_pages, d_page_ids, num_pages, const_cast<uint8_t*>(d_in_idx_144)
    );
}

void qwen4_exp4_encode_batch_sm89(
    const __nv_bfloat16* d_src_kv,
    uint8_t* d_dst_slots,
    uint8_t* d_raw_ov,
    uint32_t* d_raw_ov_ctr,
    int32_t raw_ov_cap,
    uint64_t* d_out_stats_3,
    int N,
    cudaStream_t s
) {
    if (N <= 0) return;
    q4_exp4_encode_batch_k<<<N, 128, 0, s>>>(
        reinterpret_cast<const uint16_t*>(d_src_kv), d_dst_slots, d_raw_ov, d_raw_ov_ctr, raw_ov_cap, d_out_stats_3, N
    );
}

void qwen4_exp4_decode_batch_sm89(
    const uint8_t* d_src_slots,
    const uint8_t* d_raw_ov,
    __nv_bfloat16* d_dst_kv,
    int N,
    cudaStream_t s
) {
    if (N <= 0) return;
    q4_exp4_decode_batch_k<<<N, 128, 0, s>>>(
        d_src_slots, d_raw_ov, reinterpret_cast<uint16_t*>(d_dst_kv), N
    );
}

} // namespace magnon::kv
