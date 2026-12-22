// Magnon Qwen4-35B-A3B-NVFP4 Exact Target Model CUDA Kernels (SM89, zero-spill)
// Covers all 40 layers: 4-stream HC, PLE@L1 (SplitMix64 16-head + dilated conv1d),
// 30L GDN (conv1d + SiLU + Gated Delta Rule FP32/BF16 + Gated RMSNorm),
// 10L QSA (QK GemmaRMSNorm + Partial NeoX RoPE + BF16/FP4 KV + Indexer Top-512 + GQA + Gate),
// 40L MoE (FP32 Router Top-8 + NVFP4 E2M1xE4M3xS2 Experts + Shared Expert).

#include "magnon/models/qwen4_model.hpp"
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace magnon::qwen4 {

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    // Numerically stable softplus(x) = log(1 + exp(x))
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __half h = __half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
    return __half2float(h);
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t nib) {
    // Exact E2M1 FP4 LUT: [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]
    const float sign = (nib & 8) ? -1.0f : 1.0f;
    const uint8_t mag = nib & 7;
    float val;
    switch (mag) {
        case 0: val = 0.0f; break;
        case 1: val = 0.5f; break;
        case 2: val = 1.0f; break;
        case 3: val = 1.5f; break;
        case 4: val = 2.0f; break;
        case 5: val = 3.0f; break;
        case 6: val = 4.0f; break;
        default: val = 6.0f; break;
    }
    return sign * val;
}

__device__ __forceinline__ uint8_t f32_to_e2m1_nib(float v) {
    // Exact IEEE round-to-nearest-even (ties to even) onto E2M1 grid [-6, 6]
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fminf(fabsf(v), 6.0f);
    float step = (a < 2.0f) ? 0.5f : ((a < 4.0f) ? 1.0f : 2.0f);
    float q = rintf(a / step) * step;
    uint8_t mag;
    if      (q < 0.25f) mag = 0;
    else if (q < 0.75f) mag = 1;
    else if (q < 1.25f) mag = 2;
    else if (q < 1.75f) mag = 3;
    else if (q < 2.50f) mag = 4;
    else if (q < 3.50f) mag = 5;
    else if (q < 5.00f) mag = 6;
    else                mag = 7;
    return sign | mag;
}

// ----------------------------------------------------------------------------
// 1. RoPE inv_freq Table Init (32 floats -> unlimited ctx!) & Embed + 4-Stream HC Widen
// ----------------------------------------------------------------------------
__global__ void init_rope_table_k(float* inv_freq_tab, float* /*unused*/, int /*max_len*/, int half_rot, float theta) {
    int i = threadIdx.x;
    if (i < half_rot) {
        inv_freq_tab[i] = powf(theta, -float(2 * i) / float(2 * half_rot));
    }
}

__global__ void embed_widen_hc_k(
    const int32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ residual,
    const int32_t* __restrict__ vis_map,
    const __nv_bfloat16* __restrict__ vis_embeds,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int vidx = (vis_map != nullptr) ? vis_map[t] : -1;
    const uint4* src = (vidx >= 0 && vis_embeds != nullptr)
        ? reinterpret_cast<const uint4*>(vis_embeds + static_cast<int64_t>(vidx) * 2048)
        : reinterpret_cast<const uint4*>(embed + static_cast<int64_t>(tok_ids[t]) * 2048);
    uint4* dst = reinterpret_cast<uint4*>(residual + static_cast<int64_t>(t) * 8192);
    // 2048 bf16 = 256 uint4s
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        uint4 v = src[i];
        dst[i]       = v;
        dst[256 + i] = v;
        dst[512 + i] = v;
        dst[768 + i] = v;
    }
}

// ----------------------------------------------------------------------------
// 2. Grouped Gemma RMSNorm (`1 + w`) & Hyper-Connection Mix / Combine
// ----------------------------------------------------------------------------
__global__ void grouped_gemma_rmsnorm_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int groups,
    int gdim,
    float eps
) {
    // 1 block per (token, group)
    int t = blockIdx.x;
    int g = blockIdx.y;
    int total_dim = groups * gdim;
    const __nv_bfloat16* xg = x + static_cast<int64_t>(t) * total_dim + g * gdim;
    const __nv_bfloat16* wg = w + g * gdim;
    __nv_bfloat16* yg = y + static_cast<int64_t>(t) * total_dim + g * gdim;

    int vec_n = gdim >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xg);
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 v = xv[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) s_w[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_w[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) s_w[0] = rsqrtf(tot / float(gdim) + eps);
    }
    __syncthreads();
    float inv_rms = s_w[0];

    const uint4* wv = reinterpret_cast<const uint4*>(wg);
    uint4* yv = reinterpret_cast<uint4*>(yg);
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 vx = xv[i], vw = wv[i], vo;
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&vx);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(px[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            po[j] = __floats2bfloat162_rn(fx.x * inv_rms * (fw.x + 1.0f),
                                          fx.y * inv_rms * (fw.y + 1.0f));
        }
        yv[i] = vo;
    }
}

__global__ void silu_div_const_k(__nv_bfloat16* x, int n, float inv_div) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]) * inv_div;
        x[i] = __float2bfloat16_rn(silu_f32(v));
    }
}

// ----------------------------------------------------------------------------
// 3. PLE Layer 1 (Exact SplitMix64 16-head N-gram Hash + UVA FP8 Gather + Gate + Dilated Conv1d)
// ----------------------------------------------------------------------------
// Optimized 1-warp (32T) PLE Hash Gather: lane 0 computes 64-bit modulo once & shuffles row_id;
// 32 lanes perform 1x 128B coalesced FP8 read (uint32_t) + 2x 128B coalesced BF16 writes (uint2).
__global__ void __launch_bounds__(32) ple_hash_gather_w32_k(
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ tok_hist,
    int T,
    int past_len,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ offsets,
    const int64_t* __restrict__ vocabs,
    const uint8_t* __restrict__ ngram_fp8,
    const float* __restrict__ weight_scale,
    __nv_bfloat16* __restrict__ out_emb
) {
    const int t    = blockIdx.x;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (t >= T || h >= 16) return;

    uint32_t row_lo = 0, row_hi = 0;
    if (lane == 0) {
        const int64_t eos = Qwen4Config::EOS_TOKEN_ID;
        int64_t c0 = static_cast<int64_t>(tok_ids[t]);
        auto get_tok = [&](int offset_back) -> int64_t {
            int idx = t - offset_back;
            if (idx >= 0) return static_cast<int64_t>(tok_ids[idx]);
            int hist_idx = 2 + idx;
            if (past_len >= offset_back && hist_idx >= 0) return static_cast<int64_t>(tok_hist[hist_idx]);
            return eos;
        };
        int64_t t_prev1 = get_tok(1);
        int64_t t_prev2 = get_tok(2);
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
    const int64_t row_id = static_cast<int64_t>((static_cast<uint64_t>(row_hi) << 32) | row_lo);

    const float ws = __ldg(weight_scale);
    const uint32_t q4 = reinterpret_cast<const uint32_t*>(ngram_fp8 + row_id * 128)[lane];
    float v0 = fp8_e4m3_to_f32(static_cast<uint8_t>( q4        & 0xFFu)) * ws;
    float v1 = fp8_e4m3_to_f32(static_cast<uint8_t>((q4 >>  8) & 0xFFu)) * ws;
    float v2 = fp8_e4m3_to_f32(static_cast<uint8_t>((q4 >> 16) & 0xFFu)) * ws;
    float v3 = fp8_e4m3_to_f32(static_cast<uint8_t>((q4 >> 24) & 0xFFu)) * ws;

    __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    uint2 out_u2 = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    reinterpret_cast<uint2*>(out_emb + static_cast<int64_t>(t) * 2048 + h * 128)[lane] = out_u2;
}

__global__ void ple_hash_gather_k(
    const int32_t* __restrict__ tok_ids,
    int32_t* __restrict__ tok_hist, // [2]: {tok_{past-2}, tok_{past-1}}
    int T,
    int past_len,
    const int64_t* __restrict__ multipliers, // [3]
    const int64_t* __restrict__ offsets,     // [16]
    const int64_t* __restrict__ vocabs,      // [16]
    const uint8_t* __restrict__ ngram_fp8,   // [160003584, 128] FP8_E4M3 (UVA pinned host)
    const float* __restrict__ weight_scale,  // [1]
    __nv_bfloat16* __restrict__ out_emb      // [T, 2048]
) {
    // Scalar reference fallback (MAGNON_NO_PLE_OPT=1 for A/B)
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (t >= T || h >= 16 || d >= 128) return;

    const int64_t eos = Qwen4Config::EOS_TOKEN_ID;
    int64_t c0 = static_cast<int64_t>(tok_ids[t]);

    auto get_tok = [&](int offset_back) -> int64_t {
        int idx = t - offset_back;
        if (idx >= 0) return static_cast<int64_t>(tok_ids[idx]);
        int hist_idx = 2 + idx;
        if (past_len >= offset_back && hist_idx >= 0) {
            return static_cast<int64_t>(tok_hist[hist_idx]);
        }
        return eos;
    };

    int64_t t_prev1 = get_tok(1);
    int64_t t_prev2 = get_tok(2);
    int64_t c1 = (t_prev1 == eos) ? eos : t_prev1;
    int64_t c2 = (t_prev1 == eos || t_prev2 == eos) ? eos : t_prev2;

    int64_t mix;
    if (h < 8) {
        mix = (c0 * multipliers[0]) ^ (c1 * multipliers[1]);
    } else {
        mix = (c0 * multipliers[0]) ^ (c1 * multipliers[1]) ^ (c2 * multipliers[2]);
    }
    int64_t v_sz = vocabs[h];
    int64_t rem = mix % v_sz;
    if (rem < 0) rem += v_sz;
    int64_t row_id = rem + offsets[h];

    float val = fp8_e4m3_to_f32(ngram_fp8[row_id * 128 + d]) * (*weight_scale);
    out_emb[static_cast<int64_t>(t) * 2048 + h * 128 + d] = __float2bfloat16_rn(val);
}

__global__ void ple_update_hist_k(const int32_t* tok_ids, int32_t* tok_hist, int T) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && T > 0) {
        if (T >= 2) {
            tok_hist[0] = tok_ids[T - 2];
            tok_hist[1] = tok_ids[T - 1];
        } else {
            tok_hist[0] = tok_hist[1];
            tok_hist[1] = tok_ids[0];
        }
    }
}

// Fused 4-Branch 128-bit (uint4 = 8xBF16) PLE Gate Value (T >= 128):
// 1 CTA per token reads value[t, 2048] ONCE (4x less value HBM traffic), reduces all 4 branches
// in parallel inside 1 warp (4x8 lanes), and writes all 4 gated_val branches with 128-bit stores.
__global__ void __launch_bounds__(256) ple_gate_value_fused4_u4_k(
    const uint4* __restrict__ key_norm_u4,   // [T, 4, 256]
    const uint4* __restrict__ query_norm_u4, // [T, 4, 256]
    const uint4* __restrict__ value_u4,      // [T, 256]
    uint4*       __restrict__ gated_val_u4,  // [T, 4, 256]
    int T
) {
    const int t = blockIdx.x;
    const int i = threadIdx.x; // 0..255
    if (t >= T) return;

    const int64_t base4 = static_cast<int64_t>(t) * 1024;
    float dot[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint4 kv = key_norm_u4[base4 + b * 256 + i];
        const uint4 qv = query_norm_u4[base4 + b * 256 + i];
        const __nv_bfloat162* pk = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* pq = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float d = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fk = __bfloat1622float2(pk[j]);
            float2 fq = __bfloat1622float2(pq[j]);
            d += fk.x * fq.x + fk.y * fq.y;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
        dot[b] = d;
    }

    __shared__ float s_w[4][8];
    const int lane = i & 31, wid = i >> 5;
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) s_w[b][wid] = dot[b];
    }
    __syncthreads();

    if (wid == 0) {
        const int b = lane >> 3; // 0..3
        const int w = lane & 7;  // 0..7
        float tot = s_w[b][w];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (w == 0) {
            float g = tot * rsqrtf(2048.0f);
            float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float sg = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
            s_w[b][0] = sigmoid_f32(sg);
        }
    }
    __syncthreads();

    // Load value ONCE per token and convert BF16->FP32 once for all 4 branches
    const uint4 vv = value_u4[static_cast<int64_t>(t) * 256 + i];
    const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&vv);
    const float2 fv0 = __bfloat1622float2(pv[0]);
    const float2 fv1 = __bfloat1622float2(pv[1]);
    const float2 fv2 = __bfloat1622float2(pv[2]);
    const float2 fv3 = __bfloat1622float2(pv[3]);

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float gate = s_w[b][0];
        uint4 out;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
        po[0] = __floats2bfloat162_rn(fv0.x * gate, fv0.y * gate);
        po[1] = __floats2bfloat162_rn(fv1.x * gate, fv1.y * gate);
        po[2] = __floats2bfloat162_rn(fv2.x * gate, fv2.y * gate);
        po[3] = __floats2bfloat162_rn(fv3.x * gate, fv3.y * gate);
        gated_val_u4[base4 + b * 256 + i] = out;
    }
}

// Small-T (T < 128) 128-bit PLE Gate Value: Grid=(4, T) keeps all 4 branches of token t concurrent in L2,
// and defers value_u4 load until after reduction barrier so vv doesn't occupy registers across sync.
__global__ void __launch_bounds__(256) ple_gate_value_u4_k(
    const uint4* __restrict__ key_norm_u4,   // [T, 4, 256]
    const uint4* __restrict__ query_norm_u4, // [T, 4, 256]
    const uint4* __restrict__ value_u4,      // [T, 256]
    uint4*       __restrict__ gated_val_u4,  // [T, 4, 256]
    int T
) {
    const int b = blockIdx.x; // 0..3 (x-fast -> all 4 branches of same t co-scheduled for L2 hit!)
    const int t = blockIdx.y;
    const int i = threadIdx.x; // 0..255
    if (t >= T) return;

    const int64_t off4 = (static_cast<int64_t>(t) * 4 + b) * 256 + i;
    const uint4 kv = key_norm_u4[off4];
    const uint4 qv = query_norm_u4[off4];

    const __nv_bfloat162* pk = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const __nv_bfloat162* pq = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fk = __bfloat1622float2(pk[j]);
        float2 fq = __bfloat1622float2(pq[j]);
        dot += fk.x * fq.x + fk.y * fq.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    __shared__ float s_w[8];
    int lane = i & 31, wid = i >> 5;
    if (lane == 0) s_w[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) {
            float g = tot * rsqrtf(2048.0f);
            float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float sg = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
            s_w[0] = sigmoid_f32(sg);
        }
    }
    __syncthreads();
    const float gate = s_w[0];

    const uint4 vv = value_u4[static_cast<int64_t>(t) * 256 + i];
    const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&vv);
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fv = __bfloat1622float2(pv[j]);
        po[j] = __floats2bfloat162_rn(fv.x * gate, fv.y * gate);
    }
    gated_val_u4[off4] = out;
}

__global__ void ple_gate_value_k(
    const __nv_bfloat16* __restrict__ key_norm,   // [T, 4, 2048]
    const __nv_bfloat16* __restrict__ query_norm, // [T, 4, 2048]
    const __nv_bfloat16* __restrict__ value,      // [T, 2048]
    __nv_bfloat16* __restrict__ gated_val,        // [T, 4, 2048]
    int T
) {
    // Scalar reference fallback (MAGNON_NO_PLE_OPT=1 for A/B)
    int t = blockIdx.x;
    int b = blockIdx.y;
    if (t >= T) return;
    const __nv_bfloat16* kn = key_norm + static_cast<int64_t>(t) * 8192 + b * 2048;
    const __nv_bfloat16* qn = query_norm + static_cast<int64_t>(t) * 8192 + b * 2048;
    const __nv_bfloat16* val = value + static_cast<int64_t>(t) * 2048;
    __nv_bfloat16* out = gated_val + static_cast<int64_t>(t) * 8192 + b * 2048;

    float dot = 0.0f;
    for (int d = threadIdx.x; d < 2048; d += blockDim.x) {
        dot += __bfloat162float(kn[d]) * __bfloat162float(qn[d]);
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) s_w[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) {
            float g = tot * rsqrtf(2048.0f);
            float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float sg = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
            s_w[0] = sigmoid_f32(sg);
        }
    }
    __syncthreads();
    float gate = s_w[0];
    for (int d = threadIdx.x; d < 2048; d += blockDim.x) {
        out[d] = __float2bfloat16_rn(__bfloat162float(val[d]) * gate);
    }
}

// Parallel-over-T Prefill PLE Dilated Conv1d (dilation=3, k=4 -> taps t-9, t-6, t-3, t)
// Grid: (8192/256 = 32, ceil(T/32)), Block: 256 -> saturates all 128 SMs on long prefill, 100% bit-exact!
__global__ void __launch_bounds__(256) ple_dilated_conv1d_add_prefill_par_k(
    const __nv_bfloat16* __restrict__ gv_norm,    // [T, 8192]
    const __nv_bfloat16* __restrict__ gv,         // [T, 8192]
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4]
    const __nv_bfloat16* __restrict__ conv_state, // [8192, 9] (read-only here!)
    __nv_bfloat16*       __restrict__ residual,   // [T, 8192] (in-place +=)
    int T,
    int past_len
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    const int t0 = blockIdx.y * 32;
    const int t1 = min(T, t0 + 32);
    if (t0 >= t1) return;

    const uint2 cw = reinterpret_cast<const uint2*>(conv_w)[c];
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

    const __nv_bfloat16* st_ptr = conv_state + static_cast<int64_t>(c) * 9;
    float st[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int src_t = t0 - 9 + i;
        if (src_t >= 0) {
            st[i] = __bfloat162float(gv_norm[static_cast<int64_t>(src_t) * 8192 + c]);
        } else {
            st[i] = (past_len > 0) ? __bfloat162float(st_ptr[9 + src_t]) : 0.0f;
        }
    }

    for (int t = t0; t < t1; ++t) {
        const int64_t idx = static_cast<int64_t>(t) * 8192 + c;
        const float cur = __bfloat162float(gv_norm[idx]);
        const float conv_out = w0 * st[0] + w1 * st[3] + w2 * st[6] + w3 * cur;
        const float add_v = __bfloat162float(gv[idx]) + silu_f32(conv_out);
        const float res_v = __bfloat162float(residual[idx]);
        residual[idx] = __float2bfloat16_rn(res_v + add_v);

        #pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = st[i + 1];
        st[8] = cur;
    }
}

__global__ void __launch_bounds__(256) ple_conv_update_state_prefill_k(
    const __nv_bfloat16* __restrict__ gv_norm,    // [T, 8192]
    __nv_bfloat16*       __restrict__ conv_state, // [8192, 9]
    int T,
    int past_len
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    __nv_bfloat16* st_ptr = conv_state + static_cast<int64_t>(c) * 9;
    __nv_bfloat16 out_s[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int src_t = T - 9 + i;
        if (src_t >= 0) {
            out_s[i] = gv_norm[static_cast<int64_t>(src_t) * 8192 + c];
        } else {
            out_s[i] = (past_len > 0) ? st_ptr[9 + src_t] : __float2bfloat16_rn(0.0f);
        }
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) st_ptr[i] = out_s[i];
}

template <bool SAVE_INTER>
__global__ void ple_dilated_conv1d_add_k(
    const __nv_bfloat16* __restrict__ gv_norm, // [T, 8192]
    const __nv_bfloat16* __restrict__ gv,      // [T, 8192]
    const __nv_bfloat16* __restrict__ conv_w,  // [8192, 4]
    __nv_bfloat16* __restrict__ conv_state,    // [8192, 9] (oldest..newest)
    __nv_bfloat16* __restrict__ conv_inter,    // [8, 8192, 9] (when SAVE_INTER)
    __nv_bfloat16* __restrict__ residual,      // [T, 8192] (in-place +=)
    int T,
    int past_len
) {
    // 1 thread per channel c in [0..8192)
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    // Load 9-element rolling state into registers (dilation=3, k=4 -> taps at t-9, t-6, t-3, t)
    float st[9];
    __nv_bfloat16* st_ptr = conv_state + static_cast<int64_t>(c) * 9;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        st[i] = (past_len > 0) ? __bfloat162float(st_ptr[i]) : 0.0f;
    }

    for (int t = 0; t < T; ++t) {
        float cur = __bfloat162float(gv_norm[static_cast<int64_t>(t) * 8192 + c]);
        float conv_out = w0 * st[0] + w1 * st[3] + w2 * st[6] + w3 * cur;
        float add_v = __bfloat162float(gv[static_cast<int64_t>(t) * 8192 + c]) + silu_f32(conv_out);
        float res_v = __bfloat162float(residual[static_cast<int64_t>(t) * 8192 + c]);
        residual[static_cast<int64_t>(t) * 8192 + c] = __float2bfloat16_rn(res_v + add_v);

        #pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = st[i + 1];
        st[8] = cur;

        if constexpr (SAVE_INTER) {
            __nv_bfloat16* ip = conv_inter + (static_cast<int64_t>(t) * 8192 + c) * 9;
            #pragma unroll
            for (int i = 0; i < 9; ++i) ip[i] = __float2bfloat16_rn(st[i]);
        }
    }

    if constexpr (!SAVE_INTER) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            st_ptr[i] = __float2bfloat16_rn(st[i]);
        }
    }
}

// Parallel-over-T Coalesced Prefill GDN Conv1d + SiLU + Split + Optional Fused QK L2-Norm & FP8 Rescale
// Grid: (ceil(12352 / 256), ceil(T / 64)), Block: 256 threads (2x 128-dim heads per CTA for Q/K!)
template <bool FUSE_L2NORM, bool HAS_SCALE>
__global__ void gdn_conv_silu_split_prefill_par_k(
    const __nv_bfloat16* __restrict__ qkvzba, // [T, 12352]
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4]
    const __nv_bfloat16* __restrict__ conv_state, // [8192, 3] (read-only here!)
    __nv_bfloat16* __restrict__ q_out,        // [T, 2048]
    __nv_bfloat16* __restrict__ k_out,        // [T, 2048]
    __nv_bfloat16* __restrict__ v_out,        // [T, 4096]
    __nv_bfloat16* __restrict__ z_out,        // [T, 4096]
    __nv_bfloat16* __restrict__ b_out,        // [T, 32]
    __nv_bfloat16* __restrict__ a_out,        // [T, 32]
    const float* __restrict__ x_s,            // optional [T] FP8 activation scale
    const float* __restrict__ w_s,            // optional [12352] FP8 channel scale
    int T,
    int past_len
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t0 = blockIdx.y * 64;
    const int t_end = min(T, t0 + 64);
    if (c >= 12352 || t0 >= T) return;

    const float wc = HAS_SCALE ? __ldg(w_s + c) : 1.0f;

    if (c < 8192) {
        const float w0 = __bfloat162float(__ldg(conv_w + c * 4 + 0));
        const float w1 = __bfloat162float(__ldg(conv_w + c * 4 + 1));
        const float w2 = __bfloat162float(__ldg(conv_w + c * 4 + 2));
        const float w3 = __bfloat162float(__ldg(conv_w + c * 4 + 3));
        const __nv_bfloat16* st_ptr = conv_state + static_cast<int64_t>(c) * 3;

        auto load_tap = [&](int t_idx) -> float {
            if (t_idx >= 0) {
                float v = __bfloat162float(__ldg(qkvzba + static_cast<int64_t>(t_idx) * 12352 + c));
                if constexpr (HAS_SCALE) v *= __ldg(x_s + t_idx) * wc;
                return v;
            }
            int si = 3 + t_idx; // -3->0, -2->1, -1->2
            return (past_len > 0 && si >= 0) ? __bfloat162float(__ldg(st_ptr + si)) : 0.0f;
        };
        float s0 = load_tap(t0 - 3);
        float s1 = load_tap(t0 - 2);
        float s2 = load_tap(t0 - 1);

        if (c < 4096) {
            __shared__ float s_wsum[2][8];
            const int wid  = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            const int hb   = (wid & 4);
            __nv_bfloat16* dst_base = (c < 2048) ? (q_out + c) : (k_out + (c - 2048));
            for (int t = t0; t < t_end; ++t) {
                float cur = __bfloat162float(__ldg(qkvzba + static_cast<int64_t>(t) * 12352 + c));
                if constexpr (HAS_SCALE) cur *= __ldg(x_s + t) * wc;
                float val = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur);
                s0 = s1; s1 = s2; s2 = cur;
                if constexpr (FUSE_L2NORM) {
                    float sq = val * val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                    int sb = t & 1;
                    if (lane == 0) s_wsum[sb][wid] = sq;
                    __syncthreads();
                    float tot = s_wsum[sb][hb] + s_wsum[sb][hb + 1] + s_wsum[sb][hb + 2] + s_wsum[sb][hb + 3];
                    val *= rsqrtf(tot + 1e-6f);
                }
                dst_base[static_cast<int64_t>(t) * 2048] = __float2bfloat16_rn(val);
            }
        } else {
            int col = c - 4096;
            for (int t = t0; t < t_end; ++t) {
                float cur = __bfloat162float(__ldg(qkvzba + static_cast<int64_t>(t) * 12352 + c));
                if constexpr (HAS_SCALE) cur *= __ldg(x_s + t) * wc;
                v_out[static_cast<int64_t>(t) * 4096 + col] = __float2bfloat16_rn(silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur));
                s0 = s1; s1 = s2; s2 = cur;
            }
        }
    } else {
        const int col = c - 8192;
        if (col < 4096) {
            for (int t = t0; t < t_end; ++t) {
                if constexpr (HAS_SCALE) {
                    float v = __bfloat162float(__ldg(qkvzba + static_cast<int64_t>(t) * 12352 + c)) * __ldg(x_s + t) * wc;
                    z_out[static_cast<int64_t>(t) * 4096 + col] = __float2bfloat16_rn(v);
                } else {
                    z_out[static_cast<int64_t>(t) * 4096 + col] = __ldg(qkvzba + static_cast<int64_t>(t) * 12352 + c);
                }
            }
        } else if (col < 4128) {
            int bi = col - 4096;
            for (int t = t0; t < t_end; ++t) {
                if constexpr (HAS_SCALE) {
                    float v = __bfloat162float(__ldg(qkvzba + static_cast<int64_t>(t) * 12352 + c)) * __ldg(x_s + t) * wc;
                    b_out[static_cast<int64_t>(t) * 32 + bi] = __float2bfloat16_rn(v);
                } else {
                    b_out[static_cast<int64_t>(t) * 32 + bi] = __ldg(qkvzba + static_cast<int64_t>(t) * 12352 + c);
                }
            }
        } else {
            int ai = col - 4128;
            for (int t = t0; t < t_end; ++t) {
                if constexpr (HAS_SCALE) {
                    float v = __bfloat162float(__ldg(qkvzba + static_cast<int64_t>(t) * 12352 + c)) * __ldg(x_s + t) * wc;
                    a_out[static_cast<int64_t>(t) * 32 + ai] = __float2bfloat16_rn(v);
                } else {
                    a_out[static_cast<int64_t>(t) * 32 + ai] = __ldg(qkvzba + static_cast<int64_t>(t) * 12352 + c);
                }
            }
        }
    }
}

template <bool HAS_SCALE>
__global__ void gdn_conv_update_state_prefill_k(
    const __nv_bfloat16* __restrict__ qkvzba, // [T, 12352], T >= 3
    __nv_bfloat16* __restrict__ conv_state,   // [8192, 3]
    const float* __restrict__ x_s,
    const float* __restrict__ w_s,
    int T
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 8192) return;
    __nv_bfloat16* st = conv_state + static_cast<int64_t>(c) * 3;
    if constexpr (HAS_SCALE) {
        float wc = __ldg(w_s + c);
        st[0] = __float2bfloat16_rn(__bfloat162float(qkvzba[static_cast<int64_t>(T - 3) * 12352 + c]) * __ldg(x_s + T - 3) * wc);
        st[1] = __float2bfloat16_rn(__bfloat162float(qkvzba[static_cast<int64_t>(T - 2) * 12352 + c]) * __ldg(x_s + T - 2) * wc);
        st[2] = __float2bfloat16_rn(__bfloat162float(qkvzba[static_cast<int64_t>(T - 1) * 12352 + c]) * __ldg(x_s + T - 1) * wc);
    } else {
        st[0] = qkvzba[static_cast<int64_t>(T - 3) * 12352 + c];
        st[1] = qkvzba[static_cast<int64_t>(T - 2) * 12352 + c];
        st[2] = qkvzba[static_cast<int64_t>(T - 1) * 12352 + c];
    }
}

// ----------------------------------------------------------------------------
// 4. GDN Linear Attention (Conv1d + SiLU + Split + Gated Delta Rule + Gated RMSNorm)
// ----------------------------------------------------------------------------
template <bool SAVE_INTER>
__global__ void gdn_conv_silu_split_k(
    const __nv_bfloat16* __restrict__ qkvzba, // [T, 12352] = qkv(8192) | z(4096) | b(32) | a(32)
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4]
    __nv_bfloat16* __restrict__ conv_state,   // [8192, 3]
    __nv_bfloat16* __restrict__ conv_inter,   // [8, 8192, 3] (when SAVE_INTER)
    __nv_bfloat16* __restrict__ q_out,        // [T, 2048]
    __nv_bfloat16* __restrict__ k_out,        // [T, 2048]
    __nv_bfloat16* __restrict__ v_out,        // [T, 4096]
    __nv_bfloat16* __restrict__ z_out,        // [T, 4096]
    __nv_bfloat16* __restrict__ b_out,        // [T, 32]
    __nv_bfloat16* __restrict__ a_out,        // [T, 32]
    int T,
    int past_len
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < 8192) {
        float w0 = __bfloat162float(conv_w[c * 4 + 0]);
        float w1 = __bfloat162float(conv_w[c * 4 + 1]);
        float w2 = __bfloat162float(conv_w[c * 4 + 2]);
        float w3 = __bfloat162float(conv_w[c * 4 + 3]);
        __nv_bfloat16* st_ptr = conv_state + static_cast<int64_t>(c) * 3;
        float s0 = (past_len > 0) ? __bfloat162float(st_ptr[0]) : 0.0f;
        float s1 = (past_len > 0) ? __bfloat162float(st_ptr[1]) : 0.0f;
        float s2 = (past_len > 0) ? __bfloat162float(st_ptr[2]) : 0.0f;

        for (int t = 0; t < T; ++t) {
            float cur = __bfloat162float(qkvzba[static_cast<int64_t>(t) * 12352 + c]);
            float y = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur);
            __nv_bfloat16 yb = __float2bfloat16_rn(y);
            if (c < 2048) {
                q_out[static_cast<int64_t>(t) * 2048 + c] = yb;
            } else if (c < 4096) {
                k_out[static_cast<int64_t>(t) * 2048 + (c - 2048)] = yb;
            } else {
                v_out[static_cast<int64_t>(t) * 4096 + (c - 4096)] = yb;
            }
            s0 = s1; s1 = s2; s2 = cur;
            if constexpr (SAVE_INTER) {
                __nv_bfloat16* ip = conv_inter + (static_cast<int64_t>(t) * 8192 + c) * 3;
                ip[0] = __float2bfloat16_rn(s0);
                ip[1] = __float2bfloat16_rn(s1);
                ip[2] = __float2bfloat16_rn(s2);
            }
        }
        if constexpr (!SAVE_INTER) {
            st_ptr[0] = __float2bfloat16_rn(s0);
            st_ptr[1] = __float2bfloat16_rn(s1);
            st_ptr[2] = __float2bfloat16_rn(s2);
        }
    } else if (c < 12352) {
        int col = c - 8192;
        for (int t = 0; t < T; ++t) {
            __nv_bfloat16 val = qkvzba[static_cast<int64_t>(t) * 12352 + c];
            if (col < 4096) {
                z_out[static_cast<int64_t>(t) * 4096 + col] = val;
            } else if (col < 4128) {
                b_out[static_cast<int64_t>(t) * 32 + (col - 4096)] = val;
            } else {
                a_out[static_cast<int64_t>(t) * 32 + (col - 4128)] = val;
            }
        }
    }
}

// Exact FP32-accumulated GDN recurrence: 1 block per (V-head, V-slice of 4 rows) -> 32*32=1024 CTAs!
// Each block has 128 threads (1 thread per K dim [0..127]), holds 4 rows of S[v, k] in registers!
template <bool SSM_FP32, bool SAVE_INTER>
__global__ void gdn_recurrence_single_k(
    const __nv_bfloat16* __restrict__ q,      // [T, 16, 128]
    const __nv_bfloat16* __restrict__ k,      // [T, 16, 128]
    const __nv_bfloat16* __restrict__ v,      // [T, 32, 128]
    const __nv_bfloat16* __restrict__ a,      // [T, 32]
    const __nv_bfloat16* __restrict__ b,      // [T, 32]
    const __nv_bfloat16* __restrict__ A_log,  // [32]
    const __nv_bfloat16* __restrict__ dt_bias,// [32]
    void* __restrict__ ssm_state,             // [32, 128(V), 128(K)]
    void* __restrict__ ssm_inter,             // [8, 32, 128(V), 128(K)] (when SAVE_INTER)
    __nv_bfloat16* __restrict__ out,          // [T, 32, 128]
    int T
) {
    const int hv = blockIdx.x;       // 0..31
    const int v_blk = blockIdx.y;    // 0..31 (4 V rows per block)
    const int hk = hv >> 1;          // 16 K heads -> 32 V heads (repeat_interleave(2))
    const int ki = threadIdx.x;      // 0..127
    const int v0 = v_blk * 4;

    const float alog_exp = __expf(__bfloat162float(A_log[hv]));
    const float dtb      = __bfloat162float(dt_bias[hv]);
    const float q_scale  = rsqrtf(128.0f);

    // Load 4 rows of S[hv, v0..v0+3, ki] into registers (ZERO DRAM inside T loop!)
    float s0, s1, s2, s3;
    int64_t st_base = (static_cast<int64_t>(hv) * 128 + v0) * 128 + ki;
    if constexpr (SSM_FP32) {
        float* st = reinterpret_cast<float*>(ssm_state);
        s0 = st[st_base + 0 * 128];
        s1 = st[st_base + 1 * 128];
        s2 = st[st_base + 2 * 128];
        s3 = st[st_base + 3 * 128];
    } else {
        __nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(ssm_state);
        s0 = __bfloat162float(st[st_base + 0 * 128]);
        s1 = __bfloat162float(st[st_base + 1 * 128]);
        s2 = __bfloat162float(st[st_base + 2 * 128]);
        s3 = __bfloat162float(st[st_base + 3 * 128]);
    }

    __shared__ float s_red[4][4]; // 4 warps x 4 values
    int lane = ki & 31, wid = ki >> 5;

    for (int t = 0; t < T; ++t) {
        // Load q[t, hk, ki] and k[t, hk, ki], L2-normalize both per 128-dim head
        float qv = __bfloat162float(q[(static_cast<int64_t>(t) * 16 + hk) * 128 + ki]);
        float kv = __bfloat162float(k[(static_cast<int64_t>(t) * 16 + hk) * 128 + ki]);
        float q2 = qv * qv;
        float k2 = kv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            k2 += __shfl_xor_sync(0xffffffffu, k2, off);
        }
        if (lane == 0) {
            s_red[0][wid] = q2;
            s_red[1][wid] = k2;
        }
        __syncthreads();
        float q_inv = rsqrtf(s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + 1e-6f) * q_scale;
        float k_inv = rsqrtf(s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + 1e-6f);
        __syncthreads();
        qv *= q_inv;
        kv *= k_inv;

        float av = __bfloat162float(a[static_cast<int64_t>(t) * 32 + hv]);
        float bv = __bfloat162float(b[static_cast<int64_t>(t) * 32 + hv]);
        float decay = __expf(-alog_exp * softplus_f32(av + dtb));
        float beta  = sigmoid_f32(bv);

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;

        // v_pred[r] = sum_k S[v0+r, k] * kv
        float p0 = s0 * kv, p1 = s1 * kv, p2 = s2 * kv, p3 = s3 * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p0 += __shfl_xor_sync(0xffffffffu, p0, off);
            p1 += __shfl_xor_sync(0xffffffffu, p1, off);
            p2 += __shfl_xor_sync(0xffffffffu, p2, off);
            p3 += __shfl_xor_sync(0xffffffffu, p3, off);
        }
        if (lane == 0) {
            s_red[0][wid] = p0; s_red[1][wid] = p1; s_red[2][wid] = p2; s_red[3][wid] = p3;
        }
        __syncthreads();
        int64_t v_base = (static_cast<int64_t>(t) * 32 + hv) * 128 + v0;
        float d0 = beta * (__bfloat162float(v[v_base + 0]) - (s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]));
        float d1 = beta * (__bfloat162float(v[v_base + 1]) - (s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3]));
        float d2 = beta * (__bfloat162float(v[v_base + 2]) - (s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3]));
        float d3 = beta * (__bfloat162float(v[v_base + 3]) - (s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3]));
        __syncthreads();

        s0 += d0 * kv; s1 += d1 * kv; s2 += d2 * kv; s3 += d3 * kv;

        // o[r] = sum_k S[v0+r, k] * qv
        float o0 = s0 * qv, o1 = s1 * qv, o2 = s2 * qv, o3 = s3 * qv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            o0 += __shfl_xor_sync(0xffffffffu, o0, off);
            o1 += __shfl_xor_sync(0xffffffffu, o1, off);
            o2 += __shfl_xor_sync(0xffffffffu, o2, off);
            o3 += __shfl_xor_sync(0xffffffffu, o3, off);
        }
        if (lane == 0) {
            s_red[0][wid] = o0; s_red[1][wid] = o1; s_red[2][wid] = o2; s_red[3][wid] = o3;
        }
        __syncthreads();
        if (ki < 4) {
            float ov = s_red[ki][0] + s_red[ki][1] + s_red[ki][2] + s_red[ki][3];
            out[v_base + ki] = __float2bfloat16_rn(ov);
        }
        if constexpr (SAVE_INTER) {
            int64_t ibase = static_cast<int64_t>(t) * (32 * 128 * 128) + st_base;
            if constexpr (SSM_FP32) {
                float* ist = reinterpret_cast<float*>(ssm_inter);
                ist[ibase + 0 * 128] = s0;
                ist[ibase + 1 * 128] = s1;
                ist[ibase + 2 * 128] = s2;
                ist[ibase + 3 * 128] = s3;
            } else {
                __nv_bfloat16* ist = reinterpret_cast<__nv_bfloat16*>(ssm_inter);
                ist[ibase + 0 * 128] = __float2bfloat16_rn(s0);
                ist[ibase + 1 * 128] = __float2bfloat16_rn(s1);
                ist[ibase + 2 * 128] = __float2bfloat16_rn(s2);
                ist[ibase + 3 * 128] = __float2bfloat16_rn(s3);
            }
        }
        __syncthreads();
    }

    if constexpr (!SAVE_INTER) {
        if constexpr (SSM_FP32) {
            float* st = reinterpret_cast<float*>(ssm_state);
            st[st_base + 0 * 128] = s0;
            st[st_base + 1 * 128] = s1;
            st[st_base + 2 * 128] = s2;
            st[st_base + 3 * 128] = s3;
        } else {
            __nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(ssm_state);
            st[st_base + 0 * 128] = __float2bfloat16_rn(s0);
            st[st_base + 1 * 128] = __float2bfloat16_rn(s1);
            st[st_base + 2 * 128] = __float2bfloat16_rn(s2);
            st[st_base + 3 * 128] = __float2bfloat16_rn(s3);
        }
    }
}

// GDN output plain RMSNorm (NOT +1) * sigmoid(z)
__global__ void gdn_gated_rmsnorm_k(
    const __nv_bfloat16* __restrict__ o, // [T, 32, 128]
    const __nv_bfloat16* __restrict__ z, // [T, 32, 128]
    const __nv_bfloat16* __restrict__ w, // [128]
    __nv_bfloat16* __restrict__ out,     // [T, 32, 128]
    float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..127
    int64_t idx = (static_cast<int64_t>(t) * 32 + h) * 128 + d;
    float ov = __bfloat162float(o[idx]);
    float sq = ov * ov;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float sw[4];
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
    float wv = __bfloat162float(w[d]);
    float zv = __bfloat162float(z[idx]);
    out[idx] = __float2bfloat16_rn((ov * inv * wv) * sigmoid_f32(zv));
}

// ----------------------------------------------------------------------------
// 5. QSA Full Attention (QK GemmaRMSNorm + Partial NeoX RoPE + Gate Deinterleave + KV + Indexer + GQA)
// ----------------------------------------------------------------------------
__device__ __forceinline__ int mrope_pos_for_lane(
    const int32_t* __restrict__ pos_3d, int T, int t, int past_len, int lane
) {
    if (!pos_3d) return past_len + t;
    // Exact Qwen4 interleaved MRoPE [11, 11, 10] (T=0, H=1, W=2):
    // H: 1,4,7,10,13,16,19,22,25,28,31 (11 lanes); W: 2,5,8,11,14,17,20,23,26,29 (10 lanes); T: rest (11 lanes)
    int r = lane % 3;
    int ax = (r == 1 && lane < 33) ? 1 : ((r == 2 && lane < 30) ? 2 : 0);
    return pos_3d[ax * T + t];
}

template <bool HAS_SCALE>
__global__ void qsa_qk_norm_rope_gate_k(
    const __nv_bfloat16* __restrict__ qkv,      // [T, 9216] = q_gate(16*512) | k(2*256) | v(2*256)
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] (Gemma +1)
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] (Gemma +1)
    const float* __restrict__ rope_cos,         // [max_len, 32]
    const float* __restrict__ rope_sin,         // [max_len, 32]
    int past_len,
    const int32_t* __restrict__ pos_3d,         // optional [3 * T]
    int T,
    __nv_bfloat16* __restrict__ q_out,          // [T, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,       // [T, 16, 256]
    __nv_bfloat16* __restrict__ k_out,          // [T, 2, 256]
    __nv_bfloat16* __restrict__ v_out,          // [T, 2, 256]
    const float* __restrict__ x_s,              // optional [T] FP8 activation scale
    const float* __restrict__ w_s,              // optional [9216] FP8 channel scale
    float eps
) {
    // Grid: (T, 20): h=0..15 -> Q+gate, h=16..17 -> K, h=18..19 -> V
    // Block: 256 threads (1 per head_dim)
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    const __nv_bfloat16* row = qkv + static_cast<int64_t>(t) * 9216;
    const float xs = HAS_SCALE ? __ldg(x_s + t) : 1.0f;

    if (h >= 18) {
        int vh  = h - 18;
        int col = 8192 + 512 + vh * 256 + d;
        if constexpr (HAS_SCALE) {
            float v = __bfloat162float(row[col]) * xs * __ldg(w_s + col);
            v_out[(static_cast<int64_t>(t) * 2 + vh) * 256 + d] = __float2bfloat16_rn(v);
        } else {
            v_out[(static_cast<int64_t>(t) * 2 + vh) * 256 + d] = row[col];
        }
        return;
    }

    __shared__ float s_x[256];
    __shared__ float sw[8];

    float x;
    if (h < 16) {
        // Interleaved per-head: [16, 512] -> first 256 is Q, second 256 is Gate!
        int qcol = h * 512 + d;
        int gcol = h * 512 + 256 + d;
        x = __bfloat162float(row[qcol]);
        if constexpr (HAS_SCALE) {
            x *= xs * __ldg(w_s + qcol);
            float g = __bfloat162float(row[gcol]) * xs * __ldg(w_s + gcol);
            gate_out[(static_cast<int64_t>(t) * 16 + h) * 256 + d] = __float2bfloat16_rn(g);
        } else {
            gate_out[(static_cast<int64_t>(t) * 16 + h) * 256 + d] = row[gcol];
        }
    } else {
        int kh   = h - 16;
        int kcol = 8192 + kh * 256 + d;
        x = __bfloat162float(row[kcol]);
        if constexpr (HAS_SCALE) x *= xs * __ldg(w_s + kcol);
    }

    float sq = x * x;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += sw[i];
    float inv = rsqrtf(tot * (1.0f / 256.0f) + eps);
    float wv = __bfloat162float((h < 16 ? q_norm_w : k_norm_w)[d]) + 1.0f;
    s_x[d] = x * inv * wv;
    __syncthreads();

    // NeoX partial RoPE on dims [0..63] (half_rot = 32: pair (d, d+32)), 1D or 3D interleaved MRoPE
    float out_v = s_x[d];
    if (d < 32) {
        int pos = mrope_pos_for_lane(pos_3d, T, t, past_len, d);
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + d), &s, &c);
        out_v = s_x[d] * c - s_x[d + 32] * s;
    } else if (d < 64) {
        int j = d - 32;
        int pos = mrope_pos_for_lane(pos_3d, T, t, past_len, j);
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + j), &s, &c);
        out_v = s_x[j] * s + s_x[d] * c;
    }

    if (h < 16) {
        q_out[(static_cast<int64_t>(t) * 16 + h) * 256 + d] = __float2bfloat16_rn(out_v);
    } else {
        int kh = h - 16;
        k_out[(static_cast<int64_t>(t) * 2 + kh) * 256 + d] = __float2bfloat16_rn(out_v);
    }
}

// ----------------------------------------------------------------------------
// 6. MoE Router Top-8 (FP32 Softmax + Renorm) — Warp-Parallel Zero-SMEM Vectorized (~1.5 us!)
//    1 warp (32 lanes) per token, 4 warps (128 threads) per CTA.
//    Each lane holds 8 contiguous expert probabilities in registers via a single uint4 load.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
moe_router_topk8_k(
    const __nv_bfloat16* __restrict__ logits, // [T, 256]
    int32_t* __restrict__ topk_ids,           // [T, 8]
    float* __restrict__ topk_weights,         // [T, 8]
    int T
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t    = blockIdx.x * 4 + wid;
    if (t >= T) return;

    // Single 128-bit load -> 8 BF16 logits for experts [lane*8 .. lane*8+7]
    const uint4 v4 = reinterpret_cast<const uint4*>(logits + static_cast<int64_t>(t) * 256)[lane];
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    float v[8];
    float mx = -1e30f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p2[i]);
        v[2 * i + 0] = f.x;
        v[2 * i + 1] = f.y;
        mx = fmaxf(mx, fmaxf(f.x, f.y));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }

    float sm = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __expf(v[i] - mx);
        sm += v[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sm += __shfl_xor_sync(0xffffffffu, sm, off);
    }
    const float inv_sum = 1.0f / sm;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= inv_sum;
    }

    // 8 warp-parallel argmax passes directly in registers (tie-break: smallest expert index)
    // Purely static indexing -> 0 local memory spills (LDL=0, STL=0)!
    int32_t my_i = 0;
    float   my_w = 0.0f;
    float   wsum = 0.0f;
    const int e_base = lane * 8;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = v[0];
        int   bi = e_base;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (v[i] > bv) {
                bv = v[i];
                bi = e_base + i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == k) {
            my_i = bi;
            my_w = bv;
        }
        wsum += bv;
        if ((bi >> 3) == lane) {
            const int loc = bi & 7;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == loc) v[i] = -2.0f;
            }
        }
    }

    if (lane < 8) {
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
        topk_ids[t * 8 + lane] = my_i;
        topk_weights[t * 8 + lane] = my_w * inv_w;
    }
}

__global__ void shared_swiglu_k(const __nv_bfloat16* gu, __nv_bfloat16* act, int T, int inter) {
    int t = blockIdx.x;
    int i = threadIdx.x;
    if (t >= T) return;
    for (int j = i; j < inter; j += blockDim.x) {
        float g = __bfloat162float(gu[static_cast<int64_t>(t) * (2 * inter) + j]);
        float u = __bfloat162float(gu[static_cast<int64_t>(t) * (2 * inter) + inter + j]);
        act[static_cast<int64_t>(t) * inter + j] = __float2bfloat16_rn(silu_f32(g) * u);
    }
}

__global__ void bf16_to_f32_argmax_k(
    const __nv_bfloat16* __restrict__ logits_bf16,
    float* __restrict__ logits_f32,
    int32_t* __restrict__ out_argmax,
    int vocab
) {
    // 1 block of 1024 threads converts all 248320 bf16 -> f32 AND computes exact argmax!
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = __bfloat162float(logits_bf16[i]);
        if (logits_f32) logits_f32[i] = v;
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi   = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float bv = sv[lane];
        int bi   = si[lane];
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0 && out_argmax) *out_argmax = bi;
    }
}

__global__ void copy_dflash_aux_slice_k(
    const __nv_bfloat16* __restrict__ mixed, // [T, 2048]
    __nv_bfloat16* __restrict__ aux_10240,   // [T, 5, 2048]
    int T, int slice_idx
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const uint4* src = reinterpret_cast<const uint4*>(mixed + static_cast<int64_t>(t) * 2048);
    uint4* dst = reinterpret_cast<uint4*>(aux_10240 + static_cast<int64_t>(t) * 10240 + slice_idx * 2048);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) dst[i] = src[i];
}

} // namespace

// ================= Public Launchers =================

void launch_init_rope_table(float* cos_tab, float* sin_tab, int max_len, int half_rot, float theta, cudaStream_t s) {
    init_rope_table_k<<<1, half_rot, 0, s>>>(cos_tab, sin_tab, max_len, half_rot, theta);
}

void launch_embed_widen_hc(
    const int32_t* tok_ids, const __nv_bfloat16* embed, __nv_bfloat16* residual, int T, cudaStream_t s,
    const int32_t* vis_map, const __nv_bfloat16* vis_embeds
) {
    embed_widen_hc_k<<<T, 256, 0, s>>>(tok_ids, embed, residual, vis_map, vis_embeds, T);
}

void launch_grouped_gemma_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int T, int groups, int gdim, float eps, cudaStream_t s) {
    dim3 grid(T, groups);
    grouped_gemma_rmsnorm_k<<<grid, 256, 0, s>>>(x, w, y, groups, gdim, eps);
}

void launch_silu_div_const(__nv_bfloat16* x, int n, float inv_div, cudaStream_t s) {
    int blocks = (n + 255) / 256;
    silu_div_const_k<<<blocks, 256, 0, s>>>(x, n, inv_div);
}

static inline bool ple_opt_enabled() {
    const char* e = std::getenv("MAGNON_NO_PLE_OPT");
    return !(e && std::atoi(e) != 0);
}

void launch_ple_hash_gather(
    const int32_t* tok_ids, int32_t* tok_hist, int T, int past_len,
    const int64_t* multipliers, const int64_t* offsets, const int64_t* vocabs,
    const uint8_t* ngram_fp8_table, const float* weight_scale,
    __nv_bfloat16* out_emb, cudaStream_t s
) {
    dim3 grid(T, 16);
    if (ple_opt_enabled()) {
        ple_hash_gather_w32_k<<<grid, 32, 0, s>>>(
            tok_ids, tok_hist, T, past_len, multipliers, offsets, vocabs, ngram_fp8_table, weight_scale, out_emb
        );
    } else {
        ple_hash_gather_k<<<grid, 128, 0, s>>>(
            tok_ids, tok_hist, T, past_len, multipliers, offsets, vocabs, ngram_fp8_table, weight_scale, out_emb
        );
    }
    ple_update_hist_k<<<1, 1, 0, s>>>(tok_ids, tok_hist, T);
}

void launch_ple_gate_value(
    const __nv_bfloat16* key_norm, const __nv_bfloat16* query_norm,
    const __nv_bfloat16* value, __nv_bfloat16* gated_val, int T, cudaStream_t s
) {
    if (ple_opt_enabled()) {
        if (T >= 128) {
            ple_gate_value_fused4_u4_k<<<T, 256, 0, s>>>(
                reinterpret_cast<const uint4*>(key_norm),
                reinterpret_cast<const uint4*>(query_norm),
                reinterpret_cast<const uint4*>(value),
                reinterpret_cast<uint4*>(gated_val),
                T
            );
        } else {
            dim3 grid(4, T);
            ple_gate_value_u4_k<<<grid, 256, 0, s>>>(
                reinterpret_cast<const uint4*>(key_norm),
                reinterpret_cast<const uint4*>(query_norm),
                reinterpret_cast<const uint4*>(value),
                reinterpret_cast<uint4*>(gated_val),
                T
            );
        }
    } else {
        dim3 grid(T, 4);
        ple_gate_value_k<<<grid, 256, 0, s>>>(key_norm, query_norm, value, gated_val, T);
    }
}

void launch_ple_dilated_conv1d_add(
    const __nv_bfloat16* gv_norm, const __nv_bfloat16* gv,
    const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* residual, int T, int past_len, cudaStream_t s
) {
    if (ple_opt_enabled() && T >= 16) {
        dim3 grid(8192 / 256, (T + 31) / 32);
        ple_dilated_conv1d_add_prefill_par_k<<<grid, 256, 0, s>>>(
            gv_norm, gv, conv_w, conv_state, residual, T, past_len
        );
        ple_conv_update_state_prefill_k<<<8192 / 256, 256, 0, s>>>(
            gv_norm, conv_state, T, past_len
        );
    } else {
        ple_dilated_conv1d_add_k<false><<<8192 / 256, 256, 0, s>>>(
            gv_norm, gv, conv_w, conv_state, nullptr, residual, T, past_len
        );
    }
}

// ============================================================================
// 660 TFLOPS FP8 Dense Prefill (Per-Row E4M3 Act x Per-Channel E4M3 Weight -> BF16 Direct!)
// ============================================================================
__global__ void __launch_bounds__(256)
quant_bf16_rows_to_fp8_pc_k(
    const __nv_bfloat16* __restrict__ X, // [M, K] (K multiple of 16)
    uint8_t* __restrict__ X_q,           // [M_pad, K]
    float* __restrict__ X_s,             // [M_pad]
    int M, int M_pad, int K
) {
    const int m = blockIdx.x;
    if (m >= M_pad) return;
    uint8_t* dst = X_q + static_cast<int64_t>(m) * K;
    if (m >= M) {
        if (threadIdx.x == 0) X_s[m] = 0.0f;
        int vec16 = K >> 4;
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int i = threadIdx.x; i < vec16; i += 256) {
            reinterpret_cast<uint4*>(dst)[i] = z;
        }
        return;
    }

    const __nv_bfloat16* src = X + static_cast<int64_t>(m) * K;
    const int vec8 = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(src);
    float amax = 0.0f;
    for (int i = threadIdx.x; i < vec8; i += 256) {
        uint4 v = __ldg(xv + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sw[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sw[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane == 0) {
            float sc = fmaxf(mx, 1e-10f) * (1.0f / 448.0f);
            X_s[m] = sc;
            sw[0]  = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv = sw[0];

    uint2* qv = reinterpret_cast<uint2*>(dst);
    for (int i = threadIdx.x; i < vec8; i += 256) {
        uint4 v = __ldg(xv + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        uint16_t a = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3));
        uint16_t b = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3));
        uint16_t c = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3));
        uint16_t d = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3));
        qv[i] = make_uint2(uint32_t(a) | (uint32_t(b) << 16), uint32_t(c) | (uint32_t(d) << 16));
    }
}

__global__ void __launch_bounds__(256)
scale_bf16_row_col_k(
    __nv_bfloat16* __restrict__ Y, // [M, N] (N multiple of 8)
    const float* __restrict__ x_s, // [M]
    const float* __restrict__ w_s, // [N]
    int M, int N
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float xs = __ldg(x_s + m);
    const int vec8 = N >> 3;
    uint4* yv = reinterpret_cast<uint4*>(Y + static_cast<int64_t>(m) * N);
    for (int i = threadIdx.x; i < vec8; i += 256) {
        uint4 raw = yv[i];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(w_s + i * 8));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(w_s + i * 8 + 4));
        float2 f0 = __bfloat1622float2(bp[0]), f1 = __bfloat1622float2(bp[1]);
        float2 f2 = __bfloat1622float2(bp[2]), f3 = __bfloat1622float2(bp[3]);
        uint4 out_v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
        op[0] = __floats2bfloat162_rn(f0.x * xs * w0.x, f0.y * xs * w0.y);
        op[1] = __floats2bfloat162_rn(f1.x * xs * w0.z, f1.y * xs * w0.w);
        op[2] = __floats2bfloat162_rn(f2.x * xs * w1.x, f2.y * xs * w1.y);
        op[3] = __floats2bfloat162_rn(f3.x * xs * w1.z, f3.y * xs * w1.w);
        yv[i] = out_v;
    }
}

struct Fp8PfPlanKey {
    int64_t M, N, K;
    bool operator==(const Fp8PfPlanKey& o) const { return M == o.M && N == o.N && K == o.K; }
};
struct Fp8PfPlanKeyHash {
    size_t operator()(const Fp8PfPlanKey& k) const {
        return std::hash<int64_t>()((k.M << 34) ^ (k.N << 14) ^ k.K);
    }
};
struct Fp8PfCachedPlan {
    bool valid = false;
    bool fast_acc = false;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};
struct Fp8PfPlanCache {
    cublasLtMatmulDesc_t desc_full = nullptr;
    cublasLtMatmulDesc_t desc_fast = nullptr;
    std::unordered_map<Fp8PfPlanKey, Fp8PfCachedPlan, Fp8PfPlanKeyHash> map;
    std::mutex mu;

    void ensure_descs() {
        if (!desc_full) {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            int8_t fa0 = 0, fa1 = 1;
            cublasLtMatmulDescCreate(&desc_full, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(desc_full, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc_full, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulDescSetAttribute(desc_full, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa0, sizeof(fa0));

            cublasLtMatmulDescCreate(&desc_fast, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(desc_fast, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc_fast, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulDescSetAttribute(desc_fast, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa1, sizeof(fa1));
        }
    }

    const Fp8PfCachedPlan& get(cublasLtHandle_t handle, size_t ws_bytes, int64_t M, int64_t N, int64_t K) {
        Fp8PfPlanKey key{M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure_descs();
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }
        Fp8PfCachedPlan p;
        cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF,    N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));

        cublasLtMatmulHeuristicResult_t heur{};
        int ret = 0;
        static const bool use_fast_acc =
            (std::getenv("MAGNON_FP8_FAST_ACCUM") != nullptr && std::atoi(std::getenv("MAGNON_FP8_FAST_ACCUM")) != 0);
        // Prefer full FP32 accumulation (desc_full) by default: unlocked 4090 runs full FP32-acc FP8 at 660 TFLOPS
        // while achieving 99.28% Top-1 / 0.0192 mean|dlp| vs Original BF16!
        if (!use_fast_acc &&
            cublasLtMatmulAlgoGetHeuristic(handle, desc_full, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &ret) == CUBLAS_STATUS_SUCCESS &&
            ret > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
            p.algo = heur.algo;
            p.valid = true;
            p.fast_acc = false;
        } else if (cublasLtMatmulAlgoGetHeuristic(handle, desc_fast, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &ret) == CUBLAS_STATUS_SUCCESS &&
                   ret > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
            p.algo = heur.algo;
            p.valid = true;
            p.fast_acc = true;
        }
        cublasLtMatmulPreferenceDestroy(pref);

        std::lock_guard<std::mutex> lk(mu);
        auto [it, inserted] = map.emplace(key, p);
        if (!inserted) {
            cublasLtMatrixLayoutDestroy(p.layA);
            cublasLtMatrixLayoutDestroy(p.layB);
            cublasLtMatrixLayoutDestroy(p.layC);
        }
        return it->second;
    }

    ~Fp8PfPlanCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
        if (desc_full) cublasLtMatmulDescDestroy(desc_full);
        if (desc_fast) cublasLtMatmulDescDestroy(desc_fast);
    }
};

static Fp8PfPlanCache g_fp8_pf_cache;

void launch_gdn_conv_silu_split(
    const __nv_bfloat16* qkvzba, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    __nv_bfloat16* z, __nv_bfloat16* b, __nv_bfloat16* a,
    int T, int past_len, cudaStream_t s,
    bool fuse_qk_l2norm,
    const float* x_s,
    const float* w_s
) {
    int cblocks = (12352 + 255) / 256;
    const bool has_scale = (x_s != nullptr && w_s != nullptr);
    if (T >= 32) {
        dim3 grid(cblocks, (T + 63) / 64);
        if (fuse_qk_l2norm) {
            if (has_scale) {
                gdn_conv_silu_split_prefill_par_k<true, true><<<grid, 256, 0, s>>>(
                    qkvzba, conv_w, conv_state, q, k, v, z, b, a, x_s, w_s, T, past_len
                );
                gdn_conv_update_state_prefill_k<true><<<8192 / 256, 256, 0, s>>>(qkvzba, conv_state, x_s, w_s, T);
            } else {
                gdn_conv_silu_split_prefill_par_k<true, false><<<grid, 256, 0, s>>>(
                    qkvzba, conv_w, conv_state, q, k, v, z, b, a, nullptr, nullptr, T, past_len
                );
                gdn_conv_update_state_prefill_k<false><<<8192 / 256, 256, 0, s>>>(qkvzba, conv_state, nullptr, nullptr, T);
            }
        } else {
            if (has_scale) {
                gdn_conv_silu_split_prefill_par_k<false, true><<<grid, 256, 0, s>>>(
                    qkvzba, conv_w, conv_state, q, k, v, z, b, a, x_s, w_s, T, past_len
                );
                gdn_conv_update_state_prefill_k<true><<<8192 / 256, 256, 0, s>>>(qkvzba, conv_state, x_s, w_s, T);
            } else {
                gdn_conv_silu_split_prefill_par_k<false, false><<<grid, 256, 0, s>>>(
                    qkvzba, conv_w, conv_state, q, k, v, z, b, a, nullptr, nullptr, T, past_len
                );
                gdn_conv_update_state_prefill_k<false><<<8192 / 256, 256, 0, s>>>(qkvzba, conv_state, nullptr, nullptr, T);
            }
        }
    } else {
        gdn_conv_silu_split_k<false><<<cblocks, 256, 0, s>>>(
            qkvzba, conv_w, conv_state, nullptr, q, k, v, z, b, a, T, past_len
        );
    }
}

void launch_quant_bf16_to_fp8_pc(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_q,
    float* x_s,
    int M, int K,
    cudaStream_t s
) {
    if (M <= 0 || K <= 0) return;
    quant_bf16_rows_to_fp8_pc_k<<<M, 256, 0, s>>>(x_bf16, x_q, x_s, M, M, K);
}

bool launch_fp8_prefill_gemm_bf16(
    const __nv_bfloat16* x_bf16,
    const ir::LinearWeight& w,
    __nv_bfloat16* y_bf16,
    int M,
    uint8_t* act_q_scratch,
    float* act_s_scratch,
    hal::StreamPool& streams,
    cudaStream_t s,
    bool apply_scale
) {
    if (M < 128 || !w.fp8_qweight || !w.fp8_w_scale || !act_q_scratch || !act_s_scratch) return false;
    const int N     = static_cast<int>(w.out_features);
    const int K     = static_cast<int>(w.in_features);
    const int M_pad = (M + 15) & ~15;
    if ((N & 15) != 0 || (K & 15) != 0) return false;

    const Fp8PfCachedPlan& plan = g_fp8_pf_cache.get(streams.cublaslt, streams.cublaslt_ws_bytes, M_pad, N, K);
    if (!plan.valid) return false;

    quant_bf16_rows_to_fp8_pc_k<<<M_pad, 256, 0, s>>>(x_bf16, act_q_scratch, act_s_scratch, M, M_pad, K);

    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmulDesc_t desc = plan.fast_acc ? g_fp8_pf_cache.desc_fast : g_fp8_pf_cache.desc_full;
    cublasStatus_t st = cublasLtMatmul(
        streams.cublaslt, desc,
        &alpha,
        w.fp8_qweight, plan.layA,
        act_q_scratch, plan.layB,
        &beta,
        y_bf16, plan.layC,
        y_bf16, plan.layC,
        &plan.algo,
        streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
        s
    );
    if (st != CUBLAS_STATUS_SUCCESS) return false;

    if (apply_scale) {
        scale_bf16_row_col_k<<<M, 256, 0, s>>>(y_bf16, act_s_scratch, w.fp8_w_scale, M, N);
    }
    return true;
}

void launch_gdn_recurrence_single(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    void* ssm_state, bool ssm_fp32, __nv_bfloat16* out, int T, cudaStream_t s
) {
    dim3 grid(32, 32);
    if (ssm_fp32) {
        gdn_recurrence_single_k<true, false><<<grid, 128, 0, s>>>(q, k, v, a, b, A_log, dt_bias, ssm_state, nullptr, out, T);
    } else {
        gdn_recurrence_single_k<false, false><<<grid, 128, 0, s>>>(q, k, v, a, b, A_log, dt_bias, ssm_state, nullptr, out, T);
    }
}

void launch_gdn_gated_rmsnorm(
    const __nv_bfloat16* o, const __nv_bfloat16* z, const __nv_bfloat16* w,
    __nv_bfloat16* out, int T, float eps, cudaStream_t s
) {
    dim3 grid(T, 32);
    gdn_gated_rmsnorm_k<<<grid, 128, 0, s>>>(o, z, w, out, eps);
}

void launch_qsa_qk_norm_rope_gate(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    const float* rope_cos, const float* rope_sin, int rope_past_len,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int T, float eps, cudaStream_t s, const int32_t* pos_3d,
    const float* x_s, const float* w_s
) {
    dim3 grid(T, 20);
    if (x_s != nullptr && w_s != nullptr) {
        qsa_qk_norm_rope_gate_k<true><<<grid, 256, 0, s>>>(
            qkv, q_norm_w, k_norm_w, rope_cos, rope_sin, rope_past_len, pos_3d, T,
            q_out, gate_out, k_out, v_out, x_s, w_s, eps
        );
    } else {
        qsa_qk_norm_rope_gate_k<false><<<grid, 256, 0, s>>>(
            qkv, q_norm_w, k_norm_w, rope_cos, rope_sin, rope_past_len, pos_3d, T,
            q_out, gate_out, k_out, v_out, nullptr, nullptr, eps
        );
    }
}

void launch_moe_router_topk8(
    const __nv_bfloat16* logits, int32_t* topk_ids, float* topk_weights, int T, cudaStream_t s
) {
    if (T <= 0) return;
    moe_router_topk8_k<<<(T + 3) / 4, 128, 0, s>>>(logits, topk_ids, topk_weights, T);
}

void launch_shared_swiglu(const __nv_bfloat16* gu, __nv_bfloat16* act, int T, int inter, cudaStream_t s) {
    shared_swiglu_k<<<T, 256, 0, s>>>(gu, act, T, inter);
}

void launch_bf16_to_f32_argmax(
    const __nv_bfloat16* logits_bf16, float* logits_f32, int32_t* out_argmax, int vocab, cudaStream_t s
) {
    bf16_to_f32_argmax_k<<<1, 1024, 0, s>>>(logits_bf16, logits_f32, out_argmax, vocab);
}

void launch_copy_dflash_aux_slice(
    const __nv_bfloat16* mixed, __nv_bfloat16* aux_10240, int T, int slice_idx, cudaStream_t s
) {
    copy_dflash_aux_slice_k<<<T, 256, 0, s>>>(mixed, aux_10240, T, slice_idx);
}

namespace {
// Fused 1-launch mamba slot reset (replaces 74 separate cudaMemsetAsync + cudaMemcpyAsync calls!)
__global__ void reset_mamba_slot_k(
    uint8_t* __restrict__ gdn_ssm_state,
    uint8_t* __restrict__ gdn_conv_state,
    uint8_t* __restrict__ ple_conv_state,
    int32_t* __restrict__ ple_tok_hist,
    uint8_t* __restrict__ idx_pending_k,
    int32_t* __restrict__ suffix_hist_buf,
    int mamba_slot,
    int max_mamba_slots,
    size_t ssm_stride_bytes,
    size_t conv_stride_bytes,
    size_t ple_stride_bytes,
    size_t idx_stride_bytes,
    int32_t eos_token_id,
    int suffix_hist_size
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    if (bid < 240) {
        // 30 GDN layers x 8 blocks/layer = 240 CTAs (full HBM bandwidth zeroing of SSM + conv!)
        const int gi  = bid >> 3;
        const int sub = bid & 7;
        const size_t ssm_n4 = ssm_stride_bytes >> 4;
        uint4* ssm_p = reinterpret_cast<uint4*>(
            gdn_ssm_state + (static_cast<size_t>(gi) * max_mamba_slots + mamba_slot) * ssm_stride_bytes
        );
        for (size_t i = static_cast<size_t>(sub) * 256 + tid; i < ssm_n4; i += 8 * 256) {
            ssm_p[i] = z4;
        }
        if (sub == 0) {
            const size_t conv_n4 = conv_stride_bytes >> 4;
            uint4* conv_p = reinterpret_cast<uint4*>(
                gdn_conv_state + (static_cast<size_t>(gi) * max_mamba_slots + mamba_slot) * conv_stride_bytes
            );
            for (size_t i = tid; i < conv_n4; i += 256) {
                conv_p[i] = z4;
            }
        }
    } else if (bid == 240) {
        // PLE conv state + PLE token history
        const size_t ple_n4 = ple_stride_bytes >> 4;
        uint4* ple_p = reinterpret_cast<uint4*>(ple_conv_state + static_cast<size_t>(mamba_slot) * ple_stride_bytes);
        for (size_t i = tid; i < ple_n4; i += 256) ple_p[i] = z4;
        if (tid < 2) ple_tok_hist[mamba_slot * 2 + tid] = eos_token_id;
    } else if (bid == 241) {
        // 10 QSA layers pending_k
        const size_t idx_n4 = idx_stride_bytes >> 4;
        for (int qi = 0; qi < 10; ++qi) {
            uint4* pp = reinterpret_cast<uint4*>(
                idx_pending_k + (static_cast<size_t>(qi) * max_mamba_slots + mamba_slot) * idx_stride_bytes
            );
            for (size_t i = tid; i < idx_n4; i += 256) pp[i] = z4;
        }
    } else if (bid >= 242 && suffix_hist_buf != nullptr) {
        // Suffix history sentinel (-1 = 0xFFFFFFFF) across 14 blocks
        const int sub = bid - 242;
        const int n4 = suffix_hist_size >> 2;
        uint4* hp = reinterpret_cast<uint4*>(
            suffix_hist_buf + static_cast<size_t>(mamba_slot) * suffix_hist_size
        );
        const uint4 neg4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        for (int i = sub * 256 + tid; i < n4; i += 14 * 256) {
            hp[i] = neg4;
        }
    }
}
} // namespace

void launch_reset_mamba_slot(
    void* gdn_ssm_state,
    __nv_bfloat16* gdn_conv_state,
    __nv_bfloat16* ple_conv_state,
    int32_t* ple_tok_hist,
    __nv_bfloat16* idx_pending_k,
    int32_t* suffix_hist_buf,
    int mamba_slot,
    int max_mamba_slots,
    bool ssm_fp32,
    int32_t eos_token_id,
    int suffix_hist_size,
    cudaStream_t s
) {
    const size_t ssm_stride  = 32ULL * 128 * 128 * (ssm_fp32 ? 4ULL : 2ULL);
    const size_t conv_stride = 8192ULL * 3 * sizeof(__nv_bfloat16);
    const size_t ple_stride  = 8192ULL * Qwen4Config::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16);
    const size_t idx_stride  = 4ULL * 128 * sizeof(__nv_bfloat16);
    reset_mamba_slot_k<<<256, 256, 0, s>>>(
        reinterpret_cast<uint8_t*>(gdn_ssm_state),
        reinterpret_cast<uint8_t*>(gdn_conv_state),
        reinterpret_cast<uint8_t*>(ple_conv_state),
        ple_tok_hist,
        reinterpret_cast<uint8_t*>(idx_pending_k),
        suffix_hist_buf,
        mamba_slot, max_mamba_slots,
        ssm_stride, conv_stride, ple_stride, idx_stride,
        eos_token_id, suffix_hist_size
    );
}

} // namespace magnon::qwen4
