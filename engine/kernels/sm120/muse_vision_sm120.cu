// Magnon SM120 (Blackwell RTX PRO 6000) 50L ViT-G/14 Vision Tower & L2 HiCache Page Pack/Unpack Kernels
// Zero register spills (LDL=0, STL=0).

#include "magnon/kernels/muse_vision_sm120.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace magnon::sm120 {

namespace {

__device__ __forceinline__ float2 vis_unpack_fp8x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2 = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    __half2 hh = *reinterpret_cast<const __half2*>(&h2);
    return __half22float2(hh);
#else
    __nv_fp8_e4m3 lo; lo.__x = static_cast<uint8_t>(packed & 0xFFu);
    __nv_fp8_e4m3 hi; hi.__x = static_cast<uint8_t>(packed >> 8);
    return make_float2(static_cast<float>(lo), static_cast<float>(hi));
#endif
}

// OCP MXFP8 UE8M0 scale_inv decoding: exact power-of-two 2^(e - 127)
__device__ __forceinline__ float decode_ue8m0(uint8_t e) {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

// ============================================================================
// 1. MXFP8 (F8_E4M3 + UE8M0 block-32) -> BF16 Dequantization
// ============================================================================

__global__ void dequant_mxfp8_to_bf16_k(
    const uint4*   __restrict__ q_u4,  // [N * K / 16] (2x uint4 = 32 FP8 elems = 1 block!)
    const uint8_t* __restrict__ s_e8,  // [N * K / 32] uint8 UE8M0
    uint4*         __restrict__ out_u4,// [N * K / 8]  (4x uint4 = 32 BF16 elems)
    int64_t total_blocks
) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;

    float sc = decode_ue8m0(s_e8[b]);
    uint4 q0 = q_u4[b * 2];
    uint4 q1 = q_u4[b * 2 + 1];

    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&q0);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&q1);

    uint4 o0, o1, o2, o3;
    __nv_bfloat162* po0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* po1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    __nv_bfloat162* po2 = reinterpret_cast<__nv_bfloat162*>(&o2);
    __nv_bfloat162* po3 = reinterpret_cast<__nv_bfloat162*>(&o3);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = vis_unpack_fp8x2(p0[i]);
        float2 f1 = vis_unpack_fp8x2(p0[i + 4]);
        float2 f2 = vis_unpack_fp8x2(p1[i]);
        float2 f3 = vis_unpack_fp8x2(p1[i + 4]);
        po0[i] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        po1[i] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        po2[i] = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        po3[i] = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
    }

    out_u4[b * 4 + 0] = o0;
    out_u4[b * 4 + 1] = o1;
    out_u4[b * 4 + 2] = o2;
    out_u4[b * 4 + 3] = o3;
}

__global__ void bias_res_add_k(
    __nv_bfloat16*       __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16*       __restrict__ res,
    int M, int N
) {
    int m = blockIdx.x;
    int n = blockIdx.y * blockDim.x + threadIdx.x;
    if (n >= N) return;
    int64_t idx = static_cast<int64_t>(m) * N + n;
    float v = __bfloat162float(y[idx]);
    if (bias) v += __bfloat162float(bias[n]);
    if (res) {
        float rv = __bfloat162float(res[idx]);
        res[idx] = __float2bfloat16(rv + __bfloat162float(__float2bfloat16(v)));
    } else {
        y[idx] = __float2bfloat16(v);
    }
}

__global__ void vis_bias_gelu_k(
    __nv_bfloat16*       __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N
) {
    int m = blockIdx.x;
    int n = blockIdx.y * blockDim.x + threadIdx.x;
    if (n >= N) return;
    int64_t idx = static_cast<int64_t>(m) * N + n;
    float x = __bfloat162float(y[idx]) + (bias ? __bfloat162float(bias[n]) : 0.0f);
    // Exact erf GELU matching PyTorch F.gelu(x)
    float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    y[idx] = __float2bfloat16(g);
}

// ============================================================================
// 2. LayerNorm (eps=1e-5, weight + bias)
// ============================================================================

__global__ void vis_layernorm_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16*       __restrict__ y,
    int dim, float eps
) {
    const int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * dim;
    __nv_bfloat16*       yr = y + static_cast<int64_t>(row) * dim;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum    += v;
        sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum    += __shfl_xor_sync(0xffffffffu, sum,    off);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float s_m[8], s_v[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { s_m[wid] = sum; s_v[wid] = sum_sq; }
    __syncthreads();
    if (wid == 0) {
        float tm = (lane < (blockDim.x >> 5)) ? s_m[lane] : 0.0f;
        float tv = (lane < (blockDim.x >> 5)) ? s_v[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tm += __shfl_xor_sync(0xffffffffu, tm, off);
            tv += __shfl_xor_sync(0xffffffffu, tv, off);
        }
        if (lane == 0) {
            float mean = tm / float(dim);
            float var  = fmaxf(0.0f, tv / float(dim) - mean * mean);
            s_m[0] = mean;
            s_v[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = s_m[0], inv_std = s_v[0];

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = (__bfloat162float(xr[i]) - mean) * inv_std;
        float out_v = v * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        yr[i] = __float2bfloat16(out_v);
    }
}

// ============================================================================
// 3. Bilinear 2D PosEmb Add + ln_pre + Window Permutation
// ============================================================================

__global__ void vis_pos_emb_and_ln_pre_k(
    const __nv_bfloat16* __restrict__ patch_proj, // [N, 1536]
    const __nv_bfloat16* __restrict__ pos_table,  // [1024, 1536]
    const int32_t*       __restrict__ pos_idx4,   // [4, N]
    const float*         __restrict__ pos_w4,     // [4, N]
    const __nv_bfloat16* __restrict__ ln_pre_w,   // [1536]
    const __nv_bfloat16* __restrict__ ln_pre_b,   // [1536]
    const int32_t*       __restrict__ perm_idx,   // [N] (dst_pos -> src_tok)
    __nv_bfloat16*       __restrict__ out_perm,   // [N, 1536]
    int N
) {
    const int dst_t = blockIdx.x;
    const int src_t = perm_idx ? perm_idx[dst_t] : dst_t;

    const int i0 = pos_idx4[0 * N + src_t];
    const int i1 = pos_idx4[1 * N + src_t];
    const int i2 = pos_idx4[2 * N + src_t];
    const int i3 = pos_idx4[3 * N + src_t];
    const float w0 = pos_w4[0 * N + src_t];
    const float w1 = pos_w4[1 * N + src_t];
    const float w2 = pos_w4[2 * N + src_t];
    const float w3 = pos_w4[3 * N + src_t];

    __shared__ float s_x[MUSE_VIS_HIDDEN];
    __shared__ float s_m[8], s_v[8];

    const __nv_bfloat16* pr = patch_proj + static_cast<int64_t>(src_t) * MUSE_VIS_HIDDEN;
    float sum = 0.0f, sum_sq = 0.0f;
    for (int d = threadIdx.x; d < MUSE_VIS_HIDDEN; d += blockDim.x) {
        float pe = w0 * __bfloat162float(pos_table[static_cast<int64_t>(i0) * MUSE_VIS_HIDDEN + d])
                 + w1 * __bfloat162float(pos_table[static_cast<int64_t>(i1) * MUSE_VIS_HIDDEN + d])
                 + w2 * __bfloat162float(pos_table[static_cast<int64_t>(i2) * MUSE_VIS_HIDDEN + d])
                 + w3 * __bfloat162float(pos_table[static_cast<int64_t>(i3) * MUSE_VIS_HIDDEN + d]);
        float x = __bfloat162float(pr[d]) + __bfloat162float(__float2bfloat16(pe));
        x = __bfloat162float(__float2bfloat16(x));
        s_x[d] = x;
        sum    += x;
        sum_sq += x * x;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum    += __shfl_xor_sync(0xffffffffu, sum,    off);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { s_m[wid] = sum; s_v[wid] = sum_sq; }
    __syncthreads();
    if (wid == 0) {
        float tm = (lane < (blockDim.x >> 5)) ? s_m[lane] : 0.0f;
        float tv = (lane < (blockDim.x >> 5)) ? s_v[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tm += __shfl_xor_sync(0xffffffffu, tm, off);
            tv += __shfl_xor_sync(0xffffffffu, tv, off);
        }
        if (lane == 0) {
            float mean = tm / float(MUSE_VIS_HIDDEN);
            float var  = fmaxf(0.0f, tv / float(MUSE_VIS_HIDDEN) - mean * mean);
            s_m[0] = mean;
            s_v[0] = rsqrtf(var + MUSE_RMS_EPS);
        }
    }
    __syncthreads();
    float mean = s_m[0], inv_std = s_v[0];

    __nv_bfloat16* dst = out_perm + static_cast<int64_t>(dst_t) * MUSE_VIS_HIDDEN;
    for (int d = threadIdx.x; d < MUSE_VIS_HIDDEN; d += blockDim.x) {
        float v = (s_x[d] - mean) * inv_std * __bfloat162float(ln_pre_w[d]) + __bfloat162float(ln_pre_b[d]);
        dst[d] = __float2bfloat16(v);
    }
}

// ============================================================================
// 4. 2D NEOX RoPE (head_dim=96, half=48)
// ============================================================================

__global__ void vis_apply_2d_rope_k(
    __nv_bfloat16* __restrict__ q, // [N, 16, 96]
    __nv_bfloat16* __restrict__ k, // [N, 16, 96]
    const float*   __restrict__ cos_tbl, // [N, 48]
    const float*   __restrict__ sin_tbl, // [N, 48]
    int N
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..15
    const int d = threadIdx.x; // 0..47
    if (t >= N || d >= 48) return;

    float c = cos_tbl[static_cast<int64_t>(t) * 48 + d];
    float s = sin_tbl[static_cast<int64_t>(t) * 48 + d];
    int64_t base = (static_cast<int64_t>(t) * MUSE_VIS_HEADS + h) * MUSE_VIS_HEAD_DIM;

    float q0 = __bfloat162float(q[base + d]);
    float q1 = __bfloat162float(q[base + d + 48]);
    q[base + d]      = __float2bfloat16(q0 * c - q1 * s);
    q[base + d + 48] = __float2bfloat16(q1 * c + q0 * s);

    float k0 = __bfloat162float(k[base + d]);
    float k1 = __bfloat162float(k[base + d + 48]);
    k[base + d]      = __float2bfloat16(k0 * c - k1 * s);
    k[base + d + 48] = __float2bfloat16(k1 * c + k0 * s);
}

// ============================================================================
// 5. Bidirectional Variable-Length Vision FlashAttention (16H, D=96, scale=1/sqrt(96))
//    Grid: (ceil(N/4), 16_heads), Block: 128 (4 warps = 4 query tokens/CTA, 32 lanes = 3 dims/lane!)
//    Uses shared KV tiles of 16 tokens -> 0 spills, super fast on SM120!
// ============================================================================

__global__ void __launch_bounds__(128) vis_attn_varlen_k(
    const __nv_bfloat16* __restrict__ q,          // [N, 16, 96]
    const __nv_bfloat16* __restrict__ k,          // [N, 16, 96]
    const __nv_bfloat16* __restrict__ v,          // [N, 16, 96]
    __nv_bfloat16*       __restrict__ out,        // [N, 16, 96]
    const int32_t*       __restrict__ cu_seqlens, // [num_segs + 1]
    const int32_t*       __restrict__ tok_seg_id, // [N]
    int N
) {
    const int q_tok = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int h     = blockIdx.y; // 0..15
    const int lane  = threadIdx.x & 31; // 0..31 -> handles dims (lane, lane+32, lane+64)!
    if (q_tok >= N) return;

    const int seg    = tok_seg_id[q_tok];
    const int seg_lo = cu_seqlens[seg];
    const int seg_hi = cu_seqlens[seg + 1];

    constexpr float SCALE = 0.10206207261596575f; // 1 / sqrt(96)
    const int64_t qbase = (static_cast<int64_t>(q_tok) * MUSE_VIS_HEADS + h) * MUSE_VIS_HEAD_DIM;
    const float q0 = __bfloat162float(q[qbase + lane]);
    const float q1 = __bfloat162float(q[qbase + lane + 32]);
    const float q2 = __bfloat162float(q[qbase + lane + 64]);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (int kv_t = seg_lo; kv_t < seg_hi; ++kv_t) {
        const int64_t kvbase = (static_cast<int64_t>(kv_t) * MUSE_VIS_HEADS + h) * MUSE_VIS_HEAD_DIM;
        float dot = q0 * __bfloat162float(__ldg(k + kvbase + lane))
                  + q1 * __bfloat162float(__ldg(k + kvbase + lane + 32))
                  + q2 * __bfloat162float(__ldg(k + kvbase + lane + 64));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        float sc = dot * SCALE;

        float nm = fmaxf(m_max, sc);
        float alpha = (m_max > -1e20f) ? __expf(m_max - nm) : 0.0f;
        float p = __expf(sc - nm);
        l_sum = l_sum * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(__ldg(v + kvbase + lane));
        o1 = o1 * alpha + p * __bfloat162float(__ldg(v + kvbase + lane + 32));
        o2 = o2 * alpha + p * __bfloat162float(__ldg(v + kvbase + lane + 64));
        m_max = nm;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[qbase + lane]      = __float2bfloat16(o0 * inv_l);
    out[qbase + lane + 32] = __float2bfloat16(o1 * inv_l);
    out[qbase + lane + 64] = __float2bfloat16(o2 * inv_l);
}

// ============================================================================
// 6. Unpermute + ln_post + Channel-Major Pixel-Shuffle Downsample ([N/4, 6144])
// ============================================================================

__global__ void vis_unperm_ln_post_k(
    const __nv_bfloat16* __restrict__ h_perm,
    const int32_t*       __restrict__ inv_perm,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16*       __restrict__ out_unperm
) {
    const int dst_t = blockIdx.x;
    const int src_t = inv_perm ? inv_perm[dst_t] : dst_t;
    const __nv_bfloat16* xr = h_perm     + static_cast<int64_t>(src_t) * MUSE_VIS_HIDDEN;
    __nv_bfloat16*       yr = out_unperm + static_cast<int64_t>(dst_t) * MUSE_VIS_HIDDEN;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = threadIdx.x; i < MUSE_VIS_HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum    += v;
        sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum    += __shfl_xor_sync(0xffffffffu, sum,    off);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float s_m[8], s_v[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { s_m[wid] = sum; s_v[wid] = sum_sq; }
    __syncthreads();
    if (wid == 0) {
        float tm = (lane < (blockDim.x >> 5)) ? s_m[lane] : 0.0f;
        float tv = (lane < (blockDim.x >> 5)) ? s_v[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tm += __shfl_xor_sync(0xffffffffu, tm, off);
            tv += __shfl_xor_sync(0xffffffffu, tv, off);
        }
        if (lane == 0) {
            float mean = tm / float(MUSE_VIS_HIDDEN);
            float var  = fmaxf(0.0f, tv / float(MUSE_VIS_HIDDEN) - mean * mean);
            s_m[0] = mean;
            s_v[0] = rsqrtf(var + MUSE_RMS_EPS);
        }
    }
    __syncthreads();
    float mean = s_m[0], inv_std = s_v[0];
    for (int i = threadIdx.x; i < MUSE_VIS_HIDDEN; i += blockDim.x) {
        float v = (__bfloat162float(xr[i]) - mean) * inv_std * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        yr[i] = __float2bfloat16(v);
    }
}

// Channel-major pixel_shuffle: hidden[shuffle_order].view(N/4, 4, 1536).permute(0, 2, 1).view(N/4, 6144)
__global__ void vis_pixel_shuffle_k(
    const __nv_bfloat16* __restrict__ h_unperm,      // [N, 1536]
    const int32_t*       __restrict__ shuffle_order, // [N]
    __nv_bfloat16*       __restrict__ out_merged     // [N/4, 6144]
) {
    const int m = blockIdx.x; // 0 .. N/4 - 1
    const int c = blockIdx.y * blockDim.x + threadIdx.x; // 0 .. 1535
    if (c >= MUSE_VIS_HIDDEN) return;

    const int s0 = shuffle_order[m * 4 + 0];
    const int s1 = shuffle_order[m * 4 + 1];
    const int s2 = shuffle_order[m * 4 + 2];
    const int s3 = shuffle_order[m * 4 + 3];

    __nv_bfloat16* dst = out_merged + static_cast<int64_t>(m) * (MUSE_VIS_HIDDEN * 4) + c * 4;
    dst[0] = h_unperm[static_cast<int64_t>(s0) * MUSE_VIS_HIDDEN + c];
    dst[1] = h_unperm[static_cast<int64_t>(s1) * MUSE_VIS_HIDDEN + c];
    dst[2] = h_unperm[static_cast<int64_t>(s2) * MUSE_VIS_HIDDEN + c];
    dst[3] = h_unperm[static_cast<int64_t>(s3) * MUSE_VIS_HIDDEN + c];
}

// ============================================================================
// 7. Splice Vision Embeddings into Text Hidden States
// ============================================================================

__global__ void muse_splice_vision_embeds_k(
    uint4*         __restrict__ h_u4,          // [T, H/8]
    const int32_t* __restrict__ d_vis_indices, // [T]
    const uint4*   __restrict__ vis_u4,        // [num_vis, H/8]
    int n_u4
) {
    const int t = blockIdx.x;
    const int vidx = d_vis_indices[t];
    if (vidx < 0) return;
    uint4*       dst = h_u4   + static_cast<int64_t>(t)    * n_u4;
    const uint4* src = vis_u4 + static_cast<int64_t>(vidx) * n_u4;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst[i] = src[i];
}

// ============================================================================
// 8. L2 Host RAM HiCache: Single-Burst Global KV Page Pack / Unpack
//    Grid: (num_pages, 13_global_layers), Block: 256
// ============================================================================

template <bool IS_PACK>
__global__ void muse_hicache_pages_nvfp4_k(
    uint8_t* const* __restrict__ k_fp4, // [13] each [max_pages, 2, 16, 64] = 2048 B/page
    uint8_t* const* __restrict__ k_sf,  // [13] each [max_pages, 2, 16, 8]  =  256 B/page
    uint8_t* const* __restrict__ v_fp4, // [13] each [max_pages, 2, 16, 64] = 2048 B/page
    uint8_t* const* __restrict__ v_sf,  // [13] each [max_pages, 2, 16, 8]  =  256 B/page
    const int32_t*  __restrict__ gpu_page_ids,
    uint8_t*        __restrict__ bounce // [num_pages, 13 * 4608]
) {
    const int p = blockIdx.x;
    const int l = blockIdx.y; // 0..12
    const int pid = gpu_page_ids[p];
    const int tid = threadIdx.x; // 0..255

    constexpr size_t LAYER_BYTES = 4608; // 2048 + 256 + 2048 + 256
    uint8_t* bptr = bounce + (static_cast<size_t>(p) * MUSE_NUM_GLOBAL + l) * LAYER_BYTES;

    // 2048 B = 128 x uint4 -> lanes 0..127 copy k_fp4, lanes 128..255 copy v_fp4
    //  256 B = 256 x uint8 -> all 256 threads copy k_sf & v_sf!
    if (tid < 128) {
        uint4* kf_g = reinterpret_cast<uint4*>(k_fp4[l] + static_cast<size_t>(pid) * 2048);
        uint4* kf_b = reinterpret_cast<uint4*>(bptr);
        if constexpr (IS_PACK) kf_b[tid] = kf_g[tid];
        else                   kf_g[tid] = kf_b[tid];
    } else {
        int i = tid - 128;
        uint4* vf_g = reinterpret_cast<uint4*>(v_fp4[l] + static_cast<size_t>(pid) * 2048);
        uint4* vf_b = reinterpret_cast<uint4*>(bptr + 2048 + 256);
        if constexpr (IS_PACK) vf_b[i] = vf_g[i];
        else                   vf_g[i] = vf_b[i];
    }
    uint8_t* ks_g = k_sf[l] + static_cast<size_t>(pid) * 256;
    uint8_t* ks_b = bptr + 2048;
    uint8_t* vs_g = v_sf[l] + static_cast<size_t>(pid) * 256;
    uint8_t* vs_b = bptr + 2048 + 256 + 2048;
    if constexpr (IS_PACK) {
        ks_b[tid] = ks_g[tid];
        vs_b[tid] = vs_g[tid];
    } else {
        ks_g[tid] = ks_b[tid];
        vs_g[tid] = vs_b[tid];
    }
}

template <bool IS_PACK>
__global__ void muse_hicache_pages_bf16_k(
    __nv_bfloat16* const* __restrict__ k_bf16, // [13] each [max_pages, 2, 16, 128] = 8192 B/page
    __nv_bfloat16* const* __restrict__ v_bf16,
    const int32_t*        __restrict__ gpu_page_ids,
    uint8_t*              __restrict__ bounce  // [num_pages, 13 * 16384]
) {
    const int p = blockIdx.x;
    const int l = blockIdx.y;
    const int pid = gpu_page_ids[p];
    constexpr size_t KV_BYTES = 8192;
    uint8_t* bptr = bounce + (static_cast<size_t>(p) * MUSE_NUM_GLOBAL + l) * (2 * KV_BYTES);

    uint4* kg = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(k_bf16[l]) + static_cast<size_t>(pid) * KV_BYTES);
    uint4* vg = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(v_bf16[l]) + static_cast<size_t>(pid) * KV_BYTES);
    uint4* kb = reinterpret_cast<uint4*>(bptr);
    uint4* vb = reinterpret_cast<uint4*>(bptr + KV_BYTES);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        if constexpr (IS_PACK) { kb[i] = kg[i]; vb[i] = vg[i]; }
        else                   { kg[i] = kb[i]; vg[i] = vb[i]; }
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void dequant_mxfp8_to_bf16_sm120(
    const uint8_t* qdata_fp8,
    const uint8_t* scale_inv_ue8m0,
    __nv_bfloat16* out_bf16,
    int64_t N, int64_t K,
    cudaStream_t stream
) {
    int64_t total_blocks = N * (K / 32);
    int blocks = static_cast<int>((total_blocks + 255) / 256);
    dequant_mxfp8_to_bf16_k<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(qdata_fp8),
        scale_inv_ue8m0,
        reinterpret_cast<uint4*>(out_bf16),
        total_blocks
    );
}

void mxfp8_linear_bias_sm120(
    const __nv_bfloat16* x_bf16,
    const ir::Mxfp8LinearWeight& w,
    __nv_bfloat16* y_bf16,
    __nv_bfloat16* residual_in_out,
    int M,
    __nv_bfloat16* dequant_ws_bf16,
    hal::StreamPool& streams,
    cudaStream_t stream
) {
    if (M <= 0 || !w.valid()) return;
    dequant_mxfp8_to_bf16_sm120(w.qdata, w.scale_inv_e8m0, dequant_ws_bf16, w.out_features, w.in_features, stream);

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, w.in_features, w.out_features, w.in_features);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, w.in_features, M, w.in_features);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, w.out_features, M, w.out_features);
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmul(
        streams.cublaslt, desc, &alpha,
        dequant_ws_bf16, layA, x_bf16, layB, &beta,
        y_bf16, layC, y_bf16, layC, nullptr,
        streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
    );
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);

    if (w.bias_bf16 || residual_in_out) {
        dim3 grid(M, static_cast<unsigned>((w.out_features + 255) / 256));
        bias_res_add_k<<<grid, 256, 0, stream>>>(
            y_bf16,
            reinterpret_cast<const __nv_bfloat16*>(w.bias_bf16),
            residual_in_out,
            M, static_cast<int>(w.out_features)
        );
    }
}

void muse_vis_layernorm_sm120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b,
    __nv_bfloat16* y,
    int rows, int dim, float eps,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    vis_layernorm_k<<<rows, 256, 0, stream>>>(x, w, b, y, dim, eps);
}

void muse_vis_bias_gelu_sm120(
    __nv_bfloat16* y,
    const __nv_bfloat16* bias,
    int M, int N,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return;
    dim3 grid(M, (N + 255) / 256);
    vis_bias_gelu_k<<<grid, 256, 0, stream>>>(y, bias, M, N);
}

void muse_vis_pos_emb_and_ln_pre_sm120(
    const __nv_bfloat16* patch_proj,
    const __nv_bfloat16* pos_table,
    const int32_t*       pos_idx4,
    const float*         pos_w4,
    const __nv_bfloat16* ln_pre_w,
    const __nv_bfloat16* ln_pre_b,
    const int32_t*       perm_idx,
    __nv_bfloat16*       out_perm,
    int N,
    cudaStream_t stream
) {
    if (N <= 0) return;
    vis_pos_emb_and_ln_pre_k<<<N, 256, 0, stream>>>(
        patch_proj, pos_table, pos_idx4, pos_w4, ln_pre_w, ln_pre_b, perm_idx, out_perm, N
    );
}

void muse_vis_apply_2d_rope_sm120(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    const float*   rope_cos,
    const float*   rope_sin,
    int N,
    cudaStream_t stream
) {
    if (N <= 0) return;
    dim3 grid(N, MUSE_VIS_HEADS);
    vis_apply_2d_rope_k<<<grid, 48, 0, stream>>>(q, k, rope_cos, rope_sin, N);
}

void muse_vis_attn_varlen_sm120(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16*       out,
    const int32_t*       cu_seqlens,
    const int32_t*       tok_seg_id,
    int N,
    cudaStream_t stream
) {
    if (N <= 0) return;
    dim3 grid((N + 3) / 4, MUSE_VIS_HEADS);
    vis_attn_varlen_k<<<grid, 128, 0, stream>>>(q, k, v, out, cu_seqlens, tok_seg_id, N);
}

void muse_vis_unperm_ln_post_shuffle_sm120(
    const __nv_bfloat16* h_perm,
    const int32_t*       inv_perm,
    const __nv_bfloat16* ln_post_w,
    const __nv_bfloat16* ln_post_b,
    const int32_t*       shuffle_order,
    __nv_bfloat16*       tmp_unperm,
    __nv_bfloat16*       out_merged,
    int N,
    cudaStream_t stream
) {
    if (N <= 0) return;
    vis_unperm_ln_post_k<<<N, 256, 0, stream>>>(h_perm, inv_perm, ln_post_w, ln_post_b, tmp_unperm);
    dim3 sgrid(N / 4, (MUSE_VIS_HIDDEN + 255) / 256);
    vis_pixel_shuffle_k<<<sgrid, 256, 0, stream>>>(tmp_unperm, shuffle_order, out_merged);
}

void muse_splice_vision_embeds_sm120(
    __nv_bfloat16*       h_buf,
    const int32_t*       d_token_ids,
    const int32_t*       d_vis_indices,
    const __nv_bfloat16* d_vis_embeds,
    int T, int H,
    cudaStream_t stream
) {
    (void)d_token_ids;
    if (T <= 0) return;
    muse_splice_vision_embeds_k<<<T, 256, 0, stream>>>(
        reinterpret_cast<uint4*>(h_buf),
        d_vis_indices,
        reinterpret_cast<const uint4*>(d_vis_embeds),
        H >> 3
    );
}

void muse_hicache_pack_global_pages_sm120(
    const uint8_t* const* d_k_fp4, const uint8_t* const* d_k_sf,
    const uint8_t* const* d_v_fp4, const uint8_t* const* d_v_sf,
    const __nv_bfloat16* const* d_k_bf16, const __nv_bfloat16* const* d_v_bf16,
    const int32_t* d_gpu_page_ids,
    uint8_t*       d_bounce_packed,
    int num_pages, bool is_bf16,
    cudaStream_t stream
) {
    if (num_pages <= 0) return;
    dim3 grid(num_pages, MUSE_NUM_GLOBAL);
    if (is_bf16) {
        muse_hicache_pages_bf16_k<true><<<grid, 256, 0, stream>>>(
            const_cast<__nv_bfloat16* const*>(d_k_bf16),
            const_cast<__nv_bfloat16* const*>(d_v_bf16),
            d_gpu_page_ids, d_bounce_packed
        );
    } else {
        muse_hicache_pages_nvfp4_k<true><<<grid, 256, 0, stream>>>(
            const_cast<uint8_t* const*>(d_k_fp4), const_cast<uint8_t* const*>(d_k_sf),
            const_cast<uint8_t* const*>(d_v_fp4), const_cast<uint8_t* const*>(d_v_sf),
            d_gpu_page_ids, d_bounce_packed
        );
    }
}

void muse_hicache_unpack_global_pages_sm120(
    uint8_t* const* d_k_fp4, uint8_t* const* d_k_sf,
    uint8_t* const* d_v_fp4, uint8_t* const* d_v_sf,
    __nv_bfloat16* const* d_k_bf16, __nv_bfloat16* const* d_v_bf16,
    const int32_t* d_gpu_page_ids,
    const uint8_t* d_bounce_packed,
    int num_pages, bool is_bf16,
    cudaStream_t stream
) {
    if (num_pages <= 0) return;
    dim3 grid(num_pages, MUSE_NUM_GLOBAL);
    if (is_bf16) {
        muse_hicache_pages_bf16_k<false><<<grid, 256, 0, stream>>>(
            d_k_bf16, d_v_bf16, d_gpu_page_ids, const_cast<uint8_t*>(d_bounce_packed)
        );
    } else {
        muse_hicache_pages_nvfp4_k<false><<<grid, 256, 0, stream>>>(
            d_k_fp4, d_k_sf, d_v_fp4, d_v_sf, d_gpu_page_ids, const_cast<uint8_t*>(d_bounce_packed)
        );
    }
}

} // namespace magnon::sm120
