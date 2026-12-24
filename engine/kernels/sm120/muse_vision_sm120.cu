// Magnon SM120 (Blackwell RTX PRO 6000) 50L ViT-G/14 Vision Tower & L2 HiCache Page Pack/Unpack Kernels
// - Native SM120 MXFP8 Tensor Core (VEC32_UE8M0, 966 TF) with cached cuBLASLt plans & QKV activation reuse
// - SM120 BF16 Tensor Core Bidirectional Variable-Length FlashAttention-2 (mma.m16n8k16, Br=64, Bc=32, D=96)
// - Vectorized 128-bit (uint4) 1-pass LayerNorm, Bias+Residual, Bias+GELU, Warp-Aligned 2D RoPE & PixelShuffle
// - Zero register spills (LDL=0, STL=0).

#include "magnon/kernels/muse_vision_sm120.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace magnon::sm120 {

namespace {

__device__ __forceinline__ int64_t vis_swizzle_128x4_offset(int64_t r, int64_t c, int64_t padded_cols) {
    return ((r >> 7) * (padded_cols >> 2) + (c >> 2)) * 512
         + (r & 31) * 16
         + ((r & 127) >> 5) * 4
         + (c & 3);
}

__device__ __forceinline__ uint8_t vis_f32_to_ue8m0_ceil(float amax) {
    if (amax <= 0.0f) return 127u;
    float s = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(s);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & 0x7FFFFFu) ++exp;
    if (exp < 2) exp = 2;
    if (exp > 253) exp = 253;
    return static_cast<uint8_t>(exp);
}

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

inline int64_t vis_round_up(int64_t x, int64_t a) {
    return (x + a - 1) & ~(a - 1);
}

// ============================================================================
// 1. MXFP8 Scale Swizzle, BF16->MXFP8 Quantization & MXFP8->BF16 Dequant
// ============================================================================

__global__ void vis_swizzle_mxfp8_scales_k(
    const uint8_t* __restrict__ lin_sf,  // [N, num_cols]
    uint8_t*       __restrict__ swiz_sf, // [pN, pC]
    int64_t N, int64_t num_cols, int64_t pN, int64_t pC
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = pN * pC;
    if (idx >= total) return;
    int64_t r = idx / pC;
    int64_t c = idx - r * pC;
    uint8_t val = (r < N && c < num_cols) ? lin_sf[r * num_cols + c] : 127u;
    swiz_sf[vis_swizzle_128x4_offset(r, c, pC)] = val;
}

// Quantize BF16 [M, K] -> MXFP8-E4M3 [M, K] + 128x4 swizzled UE8M0 block-32 scales
// 4 threads per 32-element block -> 100% coalesced 16B loads + 8B stores, 0 SMEM, 0 spills!
__global__ void __launch_bounds__(256) vis_quantize_bf16_to_mxfp8_k(
    const uint4* __restrict__ X_u4,        // [M, K/8]
    uint2*       __restrict__ out_q_u2,    // [M, K/8]
    uint8_t*     __restrict__ out_sf_swiz, // [round_up(M,128), round_up(K/32,4)]
    int64_t M, int64_t num_cols, int64_t padded_M, int64_t padded_cols
) {
    const int64_t blk_id = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
    const int sub = threadIdx.x & 3;
    const int64_t total_blks = padded_M * padded_cols;
    if (blk_id >= total_blks) return;

    const int64_t m = blk_id / padded_cols;
    const int64_t b = blk_id - m * padded_cols;
    if (m >= M || b >= num_cols) {
        if (sub == 0) out_sf_swiz[vis_swizzle_128x4_offset(m, b, padded_cols)] = 127u;
        return;
    }

    const int64_t idx4 = (m * num_cols + b) * 4 + sub;
    const uint4 xv = X_u4[idx4];
    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(bf2[0]);
    float2 f1 = __bfloat1622float2(bf2[1]);
    float2 f2 = __bfloat1622float2(bf2[2]);
    float2 f3 = __bfloat1622float2(bf2[3]);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))
    );
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t e = vis_f32_to_ue8m0_ceil(amax);
    const float inv = __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);

    uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3));

    out_q_u2[idx4] = make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
    );
    if (sub == 0) out_sf_swiz[vis_swizzle_128x4_offset(m, b, padded_cols)] = e;
}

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

// Vectorized 128-bit (uint4 = 8xBF16) Bias + Optional Residual Add
__global__ void bias_res_add_u4_k(
    uint4*       __restrict__ y_u4,
    const uint4* __restrict__ bias_u4,
    uint4*       __restrict__ res_u4,
    int M, int n_u4
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * n_u4;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % n_u4);

    uint4 yv = y_u4[idx];
    const __nv_bfloat162* py = reinterpret_cast<const __nv_bfloat162*>(&yv);
    uint4 bv = bias_u4 ? bias_u4[col] : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);

    if (res_u4) {
        uint4 rv = res_u4[idx];
        const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&rv);
        uint4 out;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fy = __bfloat1622float2(py[i]);
            if (bias_u4) {
                float2 fb = __bfloat1622float2(pb[i]);
                fy.x = __bfloat162float(__float2bfloat16(fy.x + fb.x));
                fy.y = __bfloat162float(__float2bfloat16(fy.y + fb.y));
            }
            float2 fr = __bfloat1622float2(pr[i]);
            po[i] = __floats2bfloat162_rn(fr.x + fy.x, fr.y + fy.y);
        }
        res_u4[idx] = out;
    } else if (bias_u4) {
        uint4 out;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fy = __bfloat1622float2(py[i]);
            float2 fb = __bfloat1622float2(pb[i]);
            po[i] = __floats2bfloat162_rn(fy.x + fb.x, fy.y + fb.y);
        }
        y_u4[idx] = out;
    }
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

// Vectorized 128-bit (uint4 = 8xBF16) Bias + Exact GELU (erf)
__global__ void vis_bias_gelu_u4_k(
    uint4*       __restrict__ y_u4,
    const uint4* __restrict__ bias_u4,
    int M, int n_u4
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * n_u4;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % n_u4);

    uint4 yv = y_u4[idx];
    const __nv_bfloat162* py = reinterpret_cast<const __nv_bfloat162*>(&yv);
    uint4 bv = bias_u4 ? bias_u4[col] : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);

    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fy = __bfloat1622float2(py[i]);
        if (bias_u4) {
            float2 fb = __bfloat1622float2(pb[i]);
            fy.x += fb.x;
            fy.y += fb.y;
        }
        float gx = 0.5f * fy.x * (1.0f + erff(fy.x * 0.7071067811865475f));
        float gy = 0.5f * fy.y * (1.0f + erff(fy.y * 0.7071067811865475f));
        po[i] = __floats2bfloat162_rn(gx, gy);
    }
    y_u4[idx] = out;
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
    float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    y[idx] = __float2bfloat16(g);
}

// ============================================================================
// 2. Vectorized 1-Pass LayerNorm (uint4 + SMEM cache -> reads HBM once!)
// ============================================================================

__global__ void __launch_bounds__(256) vis_layernorm_u4_k(
    const uint4* __restrict__ x_u4,
    const uint4* __restrict__ w_u4,
    const uint4* __restrict__ b_u4,
    uint4*       __restrict__ y_u4,
    int dim, float eps
) {
    const int row = blockIdx.x;
    const int n_u4 = dim >> 3;
    const uint4* xr = x_u4 + static_cast<int64_t>(row) * n_u4;
    uint4*       yr = y_u4 + static_cast<int64_t>(row) * n_u4;

    // Cache row in SMEM (dim=1536 -> 192 uint4 = 3 KB) -> single HBM read!
    __shared__ __align__(16) uint4 s_x[512]; // up to dim=4096
    const bool use_smem = (n_u4 <= 512);

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 v = xr[i];
        if (use_smem) s_x[i] = v;
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sum    += f.x + f.y;
            sum_sq += f.x * f.x + f.y * f.y;
        }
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
    const float mean = s_m[0], inv_std = s_v[0];
    const uint4* xsrc = use_smem ? s_x : xr;

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 xv = xsrc[i];
        uint4 wv = w_u4[i];
        uint4 bv = b_u4[i];
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
        uint4 out;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(px[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            float2 fb = __bfloat1622float2(pb[j]);
            float ox = (fx.x - mean) * inv_std * fw.x + fb.x;
            float oy = (fx.y - mean) * inv_std * fw.y + fb.y;
            po[j] = __floats2bfloat162_rn(ox, oy);
        }
        yr[i] = out;
    }
}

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
// 3. Vectorized Bilinear 2D PosEmb Add + ln_pre + Window Permutation
// ============================================================================

__global__ void __launch_bounds__(192) vis_pos_emb_and_ln_pre_k(
    const uint4*   __restrict__ patch_proj, // [N, 192]
    const uint4*   __restrict__ pos_table,  // [1024, 192]
    const int32_t* __restrict__ pos_idx4,   // [4, N]
    const float*   __restrict__ pos_w4,     // [4, N]
    const uint4*   __restrict__ ln_pre_w,   // [192]
    const uint4*   __restrict__ ln_pre_b,   // [192]
    const int32_t* __restrict__ perm_idx,   // [N]
    uint4*         __restrict__ out_perm,   // [N, 192]
    int N
) {
    constexpr int N_U4 = MUSE_VIS_HIDDEN / 8; // 192 -> exactly 1 uint4 per thread!
    const int dst_t = blockIdx.x;
    const int src_t = perm_idx ? perm_idx[dst_t] : dst_t;
    const int tid   = threadIdx.x; // 0..191

    const int i0 = pos_idx4[0 * N + src_t];
    const int i1 = pos_idx4[1 * N + src_t];
    const int i2 = pos_idx4[2 * N + src_t];
    const int i3 = pos_idx4[3 * N + src_t];
    const float w0 = pos_w4[0 * N + src_t];
    const float w1 = pos_w4[1 * N + src_t];
    const float w2 = pos_w4[2 * N + src_t];
    const float w3 = pos_w4[3 * N + src_t];

    const uint4 vp  = patch_proj[static_cast<int64_t>(src_t) * N_U4 + tid];
    const uint4 vt0 = pos_table[static_cast<int64_t>(i0) * N_U4 + tid];
    const uint4 vt1 = pos_table[static_cast<int64_t>(i1) * N_U4 + tid];
    const uint4 vt2 = pos_table[static_cast<int64_t>(i2) * N_U4 + tid];
    const uint4 vt3 = pos_table[static_cast<int64_t>(i3) * N_U4 + tid];

    const __nv_bfloat162* pp  = reinterpret_cast<const __nv_bfloat162*>(&vp);
    const __nv_bfloat162* pt0 = reinterpret_cast<const __nv_bfloat162*>(&vt0);
    const __nv_bfloat162* pt1 = reinterpret_cast<const __nv_bfloat162*>(&vt1);
    const __nv_bfloat162* pt2 = reinterpret_cast<const __nv_bfloat162*>(&vt2);
    const __nv_bfloat162* pt3 = reinterpret_cast<const __nv_bfloat162*>(&vt3);

    float xv[8];
    float sum = 0.0f, sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fp  = __bfloat1622float2(pp[j]);
        float2 f0  = __bfloat1622float2(pt0[j]);
        float2 f1  = __bfloat1622float2(pt1[j]);
        float2 f2  = __bfloat1622float2(pt2[j]);
        float2 f3  = __bfloat1622float2(pt3[j]);
        float pe_x = w0 * f0.x + w1 * f1.x + w2 * f2.x + w3 * f3.x;
        float pe_y = w0 * f0.y + w1 * f1.y + w2 * f2.y + w3 * f3.y;
        float rx = __bfloat162float(__float2bfloat16(fp.x + __bfloat162float(__float2bfloat16(pe_x))));
        float ry = __bfloat162float(__float2bfloat16(fp.y + __bfloat162float(__float2bfloat16(pe_y))));
        xv[j * 2 + 0] = rx;
        xv[j * 2 + 1] = ry;
        sum    += rx + ry;
        sum_sq += rx * rx + ry * ry;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum    += __shfl_xor_sync(0xffffffffu, sum,    off);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float s_m[6], s_v[6];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_m[wid] = sum; s_v[wid] = sum_sq; }
    __syncthreads();
    if (wid == 0) {
        float tm = (lane < 6) ? s_m[lane] : 0.0f;
        float tv = (lane < 6) ? s_v[lane] : 0.0f;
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
    const float mean = s_m[0], inv_std = s_v[0];

    const uint4 wv = ln_pre_w[tid];
    const uint4 bv = ln_pre_b[tid];
    const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(pw[j]);
        float2 fb = __bfloat1622float2(pb[j]);
        float ox = (xv[j * 2 + 0] - mean) * inv_std * fw.x + fb.x;
        float oy = (xv[j * 2 + 1] - mean) * inv_std * fw.y + fb.y;
        po[j] = __floats2bfloat162_rn(ox, oy);
    }
    out_perm[static_cast<int64_t>(dst_t) * N_U4 + tid] = out;
}

// ============================================================================
// 4. Warp-Aligned 2D NEOX RoPE (192 threads = 6 full warps = 4 heads x 48 dims!)
// ============================================================================

__global__ void __launch_bounds__(192) vis_apply_2d_rope_k(
    __nv_bfloat16* __restrict__ q,       // [N, 16, 96]
    __nv_bfloat16* __restrict__ k,       // [N, 16, 96]
    const float*   __restrict__ cos_tbl, // [N, 48]
    const float*   __restrict__ sin_tbl, // [N, 48]
    int N
) {
    const int t = blockIdx.x;
    const int local_h = threadIdx.x / 48; // 0..3
    const int d       = threadIdx.x - local_h * 48; // 0..47
    const int h       = blockIdx.y * 4 + local_h; // 0..15
    if (t >= N) return;

    const float c = __ldg(cos_tbl + static_cast<int64_t>(t) * 48 + d);
    const float s = __ldg(sin_tbl + static_cast<int64_t>(t) * 48 + d);
    const int64_t base = (static_cast<int64_t>(t) * MUSE_VIS_HEADS + h) * MUSE_VIS_HEAD_DIM;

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
// 5A. SM120 BF16 Tensor Core Bidirectional Variable-Length FlashAttention-2
//     Grid: (ceil(N/64), 16_heads), Block: 128 (4 warps x 16 queries = 64 Q/CTA)
//     mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, Br=64, Bc=32, D=96
//     13.3 KB SMEM (zero bank conflict on V transpose), 0 register spills!
// ============================================================================

__global__ void __launch_bounds__(128, 2) vis_attn_varlen_tc_k(
    const __nv_bfloat16* __restrict__ q,          // [N, 16, 96]
    const __nv_bfloat16* __restrict__ k,          // [N, 16, 96]
    const __nv_bfloat16* __restrict__ v,          // [N, 16, 96]
    __nv_bfloat16*       __restrict__ out,        // [N, 16, 96]
    const int32_t*       __restrict__ cu_seqlens, // [num_segs + 1]
    const int32_t*       __restrict__ tok_seg_id, // [N]
    int N
) {
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int D  = 96;
    constexpr int DP = 104; // +8 BF16 padding (16B aligned, bank-conflict-free V transpose)
    constexpr int64_t ROW_STRIDE = 16 * D; // 1536
    constexpr float SCALE = 0.10206207261596575f; // 1 / sqrt(96)

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3
    const int h    = blockIdx.y;

    const int q_base = blockIdx.x * BR + wid * 16;
    const int r0 = q_base + g;
    const int r1 = q_base + g + 8;

    int lo0 = 0, hi0 = 0;
    int lo1 = 0, hi1 = 0;
    if (r0 < N) {
        int seg = tok_seg_id[r0];
        lo0 = cu_seqlens[seg];
        hi0 = cu_seqlens[seg + 1];
    }
    if (r1 < N) {
        int seg = tok_seg_id[r1];
        lo1 = cu_seqlens[seg];
        hi1 = cu_seqlens[seg + 1];
    }

    __shared__ int s_cta_lo, s_cta_hi;
    if (tid == 0) { s_cta_lo = N; s_cta_hi = 0; }
    __syncthreads();

    int my_lo = N, my_hi = 0;
    if (r0 < N) { my_lo = min(my_lo, lo0); my_hi = max(my_hi, hi0); }
    if (r1 < N) { my_lo = min(my_lo, lo1); my_hi = max(my_hi, hi1); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_lo = min(my_lo, __shfl_xor_sync(0xffffffffu, my_lo, off));
        my_hi = max(my_hi, __shfl_xor_sync(0xffffffffu, my_hi, off));
    }
    if (lane == 0) {
        atomicMin(&s_cta_lo, my_lo);
        atomicMax(&s_cta_hi, my_hi);
    }
    __syncthreads();

    const int cta_lo = s_cta_lo;
    const int cta_hi = s_cta_hi;
    if (cta_lo >= cta_hi) return;

    __shared__ __align__(16) uint16_t sK[BC][DP];
    __shared__ __align__(16) uint16_t sV[BC][DP];

    // Load Q [16 x 96] once into registers (6 k-tiles of 16)
    uint32_t q_reg[6][4];
    auto load_q_pair = [&](int row, int col) -> uint32_t {
        if (row < N) {
            return *reinterpret_cast<const uint32_t*>(q + static_cast<int64_t>(row) * ROW_STRIDE + h * D + col);
        }
        return 0u;
    };
    #pragma unroll
    for (int kt = 0; kt < 6; ++kt) {
        const int k0 = kt * 16;
        q_reg[kt][0] = load_q_pair(r0, k0 + 2 * t);
        q_reg[kt][1] = load_q_pair(r1, k0 + 2 * t);
        q_reg[kt][2] = load_q_pair(r0, k0 + 2 * t + 8);
        q_reg[kt][3] = load_q_pair(r1, k0 + 2 * t + 8);
    }

    float o_reg[12][4];
    #pragma unroll
    for (int nt = 0; nt < 12; ++nt) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f;
        o_reg[nt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int j0 = cta_lo; j0 < cta_hi; j0 += BC) {
        // Cooperative 16B vectorized load of sK[32][96] & sV[32][96] (32 * 12 = 384 uint4 = exact 3 passes!)
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int idx = tid + pass * 128;
            const int rr = idx / 12;
            const int c8 = (idx - rr * 12) * 8;
            const int j = j0 + rr;
            if (j < cta_hi) {
                const int64_t off = static_cast<int64_t>(j) * ROW_STRIDE + h * D + c8;
                *reinterpret_cast<uint4*>(&sK[rr][c8]) = *reinterpret_cast<const uint4*>(k + off);
                *reinterpret_cast<uint4*>(&sV[rr][c8]) = *reinterpret_cast<const uint4*>(v + off);
            } else {
                *reinterpret_cast<uint4*>(&sK[rr][c8]) = zero4;
                *reinterpret_cast<uint4*>(&sV[rr][c8]) = zero4;
            }
        }
        __syncthreads();

        // 1. S = Q @ K^T [16 x 32] via 24 x mma.m16n8k16
        float s_reg[4][4];
        #pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
            s_reg[jt][0] = 0.0f;
            s_reg[jt][1] = 0.0f;
            s_reg[jt][2] = 0.0f;
            s_reg[jt][3] = 0.0f;
            const int n0 = jt * 8;
            #pragma unroll
            for (int kt = 0; kt < 6; ++kt) {
                const int k0 = kt * 16;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n0 + g][k0 + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n0 + g][k0 + 2 * t + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s_reg[jt][0]), "+f"(s_reg[jt][1]), "+f"(s_reg[jt][2]), "+f"(s_reg[jt][3])
                    : "r"(q_reg[kt][0]), "r"(q_reg[kt][1]), "r"(q_reg[kt][2]), "r"(q_reg[kt][3]),
                      "r"(b0), "r"(b1)
                );
            }
        }

        // 2. Scale, per-row segment masking [lo, hi), online softmax row max
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
            const int col0 = j0 + jt * 8 + 2 * t;
            const int col1 = col0 + 1;
            const bool v00 = (col0 >= lo0 && col0 < hi0);
            const bool v01 = (col1 >= lo0 && col1 < hi0);
            const bool v10 = (col0 >= lo1 && col0 < hi1);
            const bool v11 = (col1 >= lo1 && col1 < hi1);
            s_reg[jt][0] = v00 ? (s_reg[jt][0] * SCALE) : -1e30f;
            s_reg[jt][1] = v01 ? (s_reg[jt][1] * SCALE) : -1e30f;
            s_reg[jt][2] = v10 ? (s_reg[jt][2] * SCALE) : -1e30f;
            s_reg[jt][3] = v11 ? (s_reg[jt][3] * SCALE) : -1e30f;
            rm0 = fmaxf(rm0, fmaxf(s_reg[jt][0], s_reg[jt][1]));
            rm1 = fmaxf(rm1, fmaxf(s_reg[jt][2], s_reg[jt][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        const float alpha0 = (m0 > -1e20f && nm0 > -1e20f) ? __expf(m0 - nm0) : 0.0f;
        const float alpha1 = (m1 > -1e20f && nm1 > -1e20f) ? __expf(m1 - nm1) : 0.0f;

        #pragma unroll
        for (int nt = 0; nt < 12; ++nt) {
            o_reg[nt][0] *= alpha0;
            o_reg[nt][1] *= alpha0;
            o_reg[nt][2] *= alpha1;
            o_reg[nt][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = nm0;
        m1 = nm1;

        // 3. P = exp(S - m), accumulate l_sum, pack P -> BF16 MMA fragments in registers
        float rl0 = 0.0f, rl1 = 0.0f;
        #pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
            const int col0 = j0 + jt * 8 + 2 * t;
            const int col1 = col0 + 1;
            const bool v00 = (col0 >= lo0 && col0 < hi0);
            const bool v01 = (col1 >= lo0 && col1 < hi0);
            const bool v10 = (col0 >= lo1 && col0 < hi1);
            const bool v11 = (col1 >= lo1 && col1 < hi1);
            s_reg[jt][0] = v00 ? __expf(s_reg[jt][0] - m0) : 0.0f;
            s_reg[jt][1] = v01 ? __expf(s_reg[jt][1] - m0) : 0.0f;
            s_reg[jt][2] = v10 ? __expf(s_reg[jt][2] - m1) : 0.0f;
            s_reg[jt][3] = v11 ? __expf(s_reg[jt][3] - m1) : 0.0f;
            rl0 += s_reg[jt][0] + s_reg[jt][1];
            rl1 += s_reg[jt][2] + s_reg[jt][3];
        }
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        l0 += rl0;
        l1 += rl1;

        auto pack_bf2 = [](float a, float b) -> uint32_t {
            __nv_bfloat162 v2 = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<uint32_t*>(&v2);
        };
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            p_reg[kt][0] = pack_bf2(s_reg[2 * kt][0],     s_reg[2 * kt][1]);
            p_reg[kt][1] = pack_bf2(s_reg[2 * kt][2],     s_reg[2 * kt][3]);
            p_reg[kt][2] = pack_bf2(s_reg[2 * kt + 1][0], s_reg[2 * kt + 1][1]);
            p_reg[kt][3] = pack_bf2(s_reg[2 * kt + 1][2], s_reg[2 * kt + 1][3]);
        }

        // 4. O += P @ V [16 x 96] via 24 x mma.m16n8k16
        #pragma unroll
        for (int nt = 0; nt < 12; ++nt) {
            const int dcol = nt * 8 + g;
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int k0 = kt * 16;
                const uint32_t b0 = static_cast<uint32_t>(sV[k0 + 2 * t][dcol])
                                  | (static_cast<uint32_t>(sV[k0 + 2 * t + 1][dcol]) << 16);
                const uint32_t b1 = static_cast<uint32_t>(sV[k0 + 2 * t + 8][dcol])
                                  | (static_cast<uint32_t>(sV[k0 + 2 * t + 9][dcol]) << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o_reg[nt][0]), "+f"(o_reg[nt][1]), "+f"(o_reg[nt][2]), "+f"(o_reg[nt][3])
                    : "r"(p_reg[kt][0]), "r"(p_reg[kt][1]), "r"(p_reg[kt][2]), "r"(p_reg[kt][3]),
                      "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    // 5. Normalize and store Out [16 x 96]
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 12; ++nt) {
        const int col = nt * 8 + 2 * t;
        if (r0 < N) {
            __nv_bfloat162 v2 = __floats2bfloat162_rn(o_reg[nt][0] * inv0, o_reg[nt][1] * inv0);
            *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(r0) * ROW_STRIDE + h * D + col) =
                *reinterpret_cast<uint32_t*>(&v2);
        }
        if (r1 < N) {
            __nv_bfloat162 v2 = __floats2bfloat162_rn(o_reg[nt][2] * inv1, o_reg[nt][3] * inv1);
            *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(r1) * ROW_STRIDE + h * D + col) =
                *reinterpret_cast<uint32_t*>(&v2);
        }
    }
}

// 5B. Scalar Reference Fallback (enabled via MAGNON_NO_VIS_TC_ATTN=1 for A/B verification)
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
    const int lane  = threadIdx.x & 31;
    if (q_tok >= N) return;

    const int seg    = tok_seg_id[q_tok];
    const int seg_lo = cu_seqlens[seg];
    const int seg_hi = cu_seqlens[seg + 1];

    constexpr float SCALE = 0.10206207261596575f;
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
// 6. Vectorized Unpermute + ln_post + Channel-Major Pixel-Shuffle ([N/4, 6144])
// ============================================================================

__global__ void __launch_bounds__(192) vis_unperm_ln_post_k(
    const uint4*   __restrict__ h_perm,     // [N, 192]
    const int32_t* __restrict__ inv_perm,   // [N]
    const uint4*   __restrict__ w_u4,       // [192]
    const uint4*   __restrict__ b_u4,       // [192]
    uint4*         __restrict__ out_unperm  // [N, 192]
) {
    constexpr int N_U4 = MUSE_VIS_HIDDEN / 8; // 192 -> 1 uint4 per thread (0 SMEM for x!)
    const int dst_t = blockIdx.x;
    const int src_t = inv_perm ? inv_perm[dst_t] : dst_t;
    const int tid   = threadIdx.x;

    const uint4 xv = h_perm[static_cast<int64_t>(src_t) * N_U4 + tid];
    const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float f[8];
    float sum = 0.0f, sum_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(px[j]);
        f[j * 2 + 0] = fx.x;
        f[j * 2 + 1] = fx.y;
        sum    += fx.x + fx.y;
        sum_sq += fx.x * fx.x + fx.y * fx.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum    += __shfl_xor_sync(0xffffffffu, sum,    off);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float s_m[6], s_v[6];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_m[wid] = sum; s_v[wid] = sum_sq; }
    __syncthreads();
    if (wid == 0) {
        float tm = (lane < 6) ? s_m[lane] : 0.0f;
        float tv = (lane < 6) ? s_v[lane] : 0.0f;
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
    const float mean = s_m[0], inv_std = s_v[0];

    const uint4 wv = w_u4[tid];
    const uint4 bv = b_u4[tid];
    const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(pw[j]);
        float2 fb = __bfloat1622float2(pb[j]);
        float ox = (f[j * 2 + 0] - mean) * inv_std * fw.x + fb.x;
        float oy = (f[j * 2 + 1] - mean) * inv_std * fw.y + fb.y;
        po[j] = __floats2bfloat162_rn(ox, oy);
    }
    out_unperm[static_cast<int64_t>(dst_t) * N_U4 + tid] = out;
}

// Channel-major pixel_shuffle with vectorized 64-bit (uint2 = 4xBF16) stores!
__global__ void vis_pixel_shuffle_k(
    const __nv_bfloat16* __restrict__ h_unperm,      // [N, 1536]
    const int32_t*       __restrict__ shuffle_order, // [N]
    uint2*               __restrict__ out_merged_u2  // [N/4, 1536] (each uint2 = 4xBF16!)
) {
    const int m = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x; // 0 .. 1535
    if (c >= MUSE_VIS_HIDDEN) return;

    const int s0 = shuffle_order[m * 4 + 0];
    const int s1 = shuffle_order[m * 4 + 1];
    const int s2 = shuffle_order[m * 4 + 2];
    const int s3 = shuffle_order[m * 4 + 3];

    uint16_t b0 = *reinterpret_cast<const uint16_t*>(h_unperm + static_cast<int64_t>(s0) * MUSE_VIS_HIDDEN + c);
    uint16_t b1 = *reinterpret_cast<const uint16_t*>(h_unperm + static_cast<int64_t>(s1) * MUSE_VIS_HIDDEN + c);
    uint16_t b2 = *reinterpret_cast<const uint16_t*>(h_unperm + static_cast<int64_t>(s2) * MUSE_VIS_HIDDEN + c);
    uint16_t b3 = *reinterpret_cast<const uint16_t*>(h_unperm + static_cast<int64_t>(s3) * MUSE_VIS_HIDDEN + c);

    uint2 packed = make_uint2(
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
        static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16)
    );
    out_merged_u2[static_cast<int64_t>(m) * MUSE_VIS_HIDDEN + c] = packed;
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
// ============================================================================

template <bool IS_PACK>
__global__ void muse_hicache_pages_nvfp4_k(
    uint8_t* const* __restrict__ k_fp4,
    uint8_t* const* __restrict__ k_sf,
    uint8_t* const* __restrict__ v_fp4,
    uint8_t* const* __restrict__ v_sf,
    const int32_t*  __restrict__ gpu_page_ids,
    uint8_t*        __restrict__ bounce
) {
    const int p = blockIdx.x;
    const int l = blockIdx.y;
    const int pid = gpu_page_ids[p];
    const int tid = threadIdx.x;

    constexpr size_t LAYER_BYTES = 4608;
    uint8_t* bptr = bounce + (static_cast<size_t>(p) * MUSE_NUM_GLOBAL + l) * LAYER_BYTES;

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
    __nv_bfloat16* const* __restrict__ k_bf16,
    __nv_bfloat16* const* __restrict__ v_bf16,
    const int32_t*        __restrict__ gpu_page_ids,
    uint8_t*              __restrict__ bounce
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

// ============================================================================
// Cached cuBLASLt Plans for Vision MXFP8 (966 TF) & BF16 Fallback (483 TF)
// ============================================================================

struct VisLtKey {
    int64_t M, N, K;
    bool operator==(const VisLtKey& o) const { return M == o.M && N == o.N && K == o.K; }
};
struct VisLtHash {
    size_t operator()(const VisLtKey& k) const {
        return (static_cast<size_t>(k.M) * 1315423911ULL)
             ^ (static_cast<size_t>(k.N) * 2654435761ULL)
             ^ (static_cast<size_t>(k.K) * 97531ULL);
    }
};
struct VisLtPlan {
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    bool has_algo = false;
};

struct VisBf16LtCache {
    cublasLtMatmulDesc_t desc = nullptr;
    std::unordered_map<VisLtKey, VisLtPlan, VisLtHash> map;
    std::mutex mu;

    void ensure_desc() {
        if (!desc) {
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        }
    }

    const VisLtPlan& get(cublasLtHandle_t handle, size_t ws_bytes, int64_t M, int64_t N, int64_t K) {
        VisLtKey key{M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure_desc();
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }
        VisLtPlan plan{};
        cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_16BF, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_16BF, N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur[4];
        int ret = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, plan.layA, plan.layB, plan.layC, plan.layC, pref, 4, heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        for (int h = 0; h < ret; ++h) {
            if (heur[h].state == CUBLAS_STATUS_SUCCESS) {
                plan.algo = heur[h].algo;
                plan.has_algo = true;
                break;
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        auto [it, ins] = map.emplace(key, plan);
        if (!ins) {
            cublasLtMatrixLayoutDestroy(plan.layA);
            cublasLtMatrixLayoutDestroy(plan.layB);
            cublasLtMatrixLayoutDestroy(plan.layC);
        }
        return it->second;
    }

    ~VisBf16LtCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
};

struct VisMxfp8LtCache {
    std::unordered_map<VisLtKey, VisLtPlan, VisLtHash> map;
    std::mutex mu;

    const VisLtPlan& get(cublasLtHandle_t handle, cublasLtMatmulDesc_t desc, size_t ws_bytes, int64_t M, int64_t N, int64_t K) {
        VisLtKey key{M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }
        VisLtPlan plan{};
        cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_16BF,    N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur[8];
        int ret = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, plan.layA, plan.layB, plan.layC, plan.layC, pref, 8, heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        for (int h = 0; h < ret; ++h) {
            if (heur[h].state == CUBLAS_STATUS_SUCCESS) {
                plan.algo = heur[h].algo;
                plan.has_algo = true;
                break;
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        auto [it, ins] = map.emplace(key, plan);
        if (!ins) {
            cublasLtMatrixLayoutDestroy(plan.layA);
            cublasLtMatrixLayoutDestroy(plan.layB);
            cublasLtMatrixLayoutDestroy(plan.layC);
        }
        return it->second;
    }

    ~VisMxfp8LtCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
    }
};

// SM89 Per-Row BF16 -> FP8-E4M3 quantization + Per-Row MXFP8 -> FP8-E4M3 re-quantization
// Enables 660 TF Unlocked FP8-TC (desc_full FP32-acc) for 50L ViT on RTX 4090!
__global__ void __launch_bounds__(256) vis_quant_bf16_to_fp8_pc_sm89_k(
    const uint4* __restrict__ X_u4,   // [M, K/8]
    uint2*       __restrict__ X_q_u2, // [M_pad, K/8]
    float*       __restrict__ X_s,    // [M_pad]
    int M, int M_pad, int K
) {
    const int m = blockIdx.x;
    if (m >= M_pad) return;
    const int vec8 = K >> 3;
    uint2* dst = X_q_u2 + static_cast<int64_t>(m) * vec8;
    if (m >= M) {
        if (threadIdx.x == 0) X_s[m] = 0.0f;
        uint2 z = make_uint2(0u, 0u);
        for (int i = threadIdx.x; i < vec8; i += 256) dst[i] = z;
        return;
    }
    const uint4* src = X_u4 + static_cast<int64_t>(m) * vec8;
    __shared__ __align__(16) uint4 s_x[1024]; // 16 KB (covers K <= 8192; K=1536 -> 3 KB!)
    const bool use_smem = (vec8 <= 1024);

    float amax = 0.0f;
    for (int i = threadIdx.x; i < vec8; i += 256) {
        uint4 v = src[i];
        if (use_smem) s_x[i] = v;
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
    const uint4* xsrc = use_smem ? s_x : src;
    for (int i = threadIdx.x; i < vec8; i += 256) {
        uint4 v = xsrc[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        uint16_t a = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3));
        uint16_t b = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3));
        uint16_t c = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3));
        uint16_t d = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3));
        dst[i] = make_uint2(uint32_t(a) | (uint32_t(b) << 16), uint32_t(c) | (uint32_t(d) << 16));
    }
}

__global__ void __launch_bounds__(256) vis_mxfp8_to_fp8_pc_sm89_k(
    const uint4*   __restrict__ W_q_u4, // [N, K/16] (2 uint4 = 32 FP8 = 1 block)
    const uint8_t* __restrict__ W_sf,   // [N, K/32] UE8M0
    uint4*         __restrict__ out_u4, // [N, K/16] per-channel FP8
    float*         __restrict__ W_s,    // [N] per-channel FP32 scale
    int N, int K
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int nblks = K >> 5; // K / 32 (48 for 1536, 280 for 8960)
    const uint8_t* s_row = W_sf + static_cast<int64_t>(n) * nblks;

    uint32_t max_e = 0u;
    for (int b = threadIdx.x; b < nblks; b += 256) {
        uint32_t e = static_cast<uint32_t>(s_row[b]);
        if (e > max_e) max_e = e;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) max_e = max(max_e, __shfl_xor_sync(0xffffffffu, max_e, off));
    __shared__ uint32_t sw[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sw[wid] = max_e;
    __syncthreads();
    if (wid == 0) {
        uint32_t mx = (lane < 8) ? sw[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane == 0) {
            sw[0] = mx;
            W_s[n] = decode_ue8m0(static_cast<uint8_t>(mx));
        }
    }
    __syncthreads();
    const int emax = static_cast<int>(sw[0]);
    const float inv_max = (emax > 0) ? __uint_as_float((254u - static_cast<uint32_t>(emax)) << 23) : 0.0f;

    const uint4* q_row = W_q_u4 + static_cast<int64_t>(n) * (nblks * 2);
    uint4*       o_row = out_u4 + static_cast<int64_t>(n) * (nblks * 2);
    for (int b = threadIdx.x; b < nblks; b += 256) {
        const uint8_t eb = s_row[b];
        if (static_cast<int>(eb) == emax) {
            // Exact power-of-2 match -> zero re-quantization loss, direct copy!
            o_row[b * 2]     = q_row[b * 2];
            o_row[b * 2 + 1] = q_row[b * 2 + 1];
        } else {
            const float rel = decode_ue8m0(eb) * inv_max;
            uint4 q0 = q_row[b * 2], q1 = q_row[b * 2 + 1];
            const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&q0);
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&q1);
            uint4 r0, r1;
            uint16_t* d0 = reinterpret_cast<uint16_t*>(&r0);
            uint16_t* d1 = reinterpret_cast<uint16_t*>(&r1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 f0 = vis_unpack_fp8x2(p0[i]);
                float2 f1 = vis_unpack_fp8x2(p1[i]);
                d0[i] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * rel, f0.y * rel), __NV_SATFINITE, __NV_E4M3));
                d1[i] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * rel, f1.y * rel), __NV_SATFINITE, __NV_E4M3));
            }
            o_row[b * 2]     = r0;
            o_row[b * 2 + 1] = r1;
        }
    }
}

__global__ void __launch_bounds__(256) vis_scale_bias_res_u4_k(
    uint4*       __restrict__ y_u4,
    const float* __restrict__ x_s,
    const float* __restrict__ w_s,
    const uint4* __restrict__ bias_u4,
    uint4*       __restrict__ res_u4,
    int M, int n_u4
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float xs = __ldg(x_s + m);
    uint4* yr = y_u4 + static_cast<int64_t>(m) * n_u4;
    uint4* rr = res_u4 ? (res_u4 + static_cast<int64_t>(m) * n_u4) : nullptr;
    for (int i = threadIdx.x; i < n_u4; i += 256) {
        uint4 yv = yr[i];
        const __nv_bfloat162* py = reinterpret_cast<const __nv_bfloat162*>(&yv);
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(w_s + i * 8));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(w_s + i * 8 + 4));
        float2 f0 = __bfloat1622float2(py[0]), f1 = __bfloat1622float2(py[1]);
        float2 f2 = __bfloat1622float2(py[2]), f3 = __bfloat1622float2(py[3]);
        f0.x *= xs * w0.x; f0.y *= xs * w0.y;
        f1.x *= xs * w0.z; f1.y *= xs * w0.w;
        f2.x *= xs * w1.x; f2.y *= xs * w1.y;
        f3.x *= xs * w1.z; f3.y *= xs * w1.w;
        if (bias_u4) {
            uint4 bv = bias_u4[i];
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 b0 = __bfloat1622float2(pb[0]), b1 = __bfloat1622float2(pb[1]);
            float2 b2 = __bfloat1622float2(pb[2]), b3 = __bfloat1622float2(pb[3]);
            f0.x += b0.x; f0.y += b0.y; f1.x += b1.x; f1.y += b1.y;
            f2.x += b2.x; f2.y += b2.y; f3.x += b3.x; f3.y += b3.y;
        }
        if (rr) {
            uint4 rv = rr[i];
            const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&rv);
            float2 r0 = __bfloat1622float2(pr[0]), r1 = __bfloat1622float2(pr[1]);
            float2 r2 = __bfloat1622float2(pr[2]), r3 = __bfloat1622float2(pr[3]);
            uint4 out;
            __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
            po[0] = __floats2bfloat162_rn(r0.x + __bfloat162float(__float2bfloat16(f0.x)), r0.y + __bfloat162float(__float2bfloat16(f0.y)));
            po[1] = __floats2bfloat162_rn(r1.x + __bfloat162float(__float2bfloat16(f1.x)), r1.y + __bfloat162float(__float2bfloat16(f1.y)));
            po[2] = __floats2bfloat162_rn(r2.x + __bfloat162float(__float2bfloat16(f2.x)), r2.y + __bfloat162float(__float2bfloat16(f2.y)));
            po[3] = __floats2bfloat162_rn(r3.x + __bfloat162float(__float2bfloat16(f3.x)), r3.y + __bfloat162float(__float2bfloat16(f3.y)));
            rr[i] = out;
        } else {
            uint4 out;
            __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
            po[0] = __floats2bfloat162_rn(f0.x, f0.y);
            po[1] = __floats2bfloat162_rn(f1.x, f1.y);
            po[2] = __floats2bfloat162_rn(f2.x, f2.y);
            po[3] = __floats2bfloat162_rn(f3.x, f3.y);
            yr[i] = out;
        }
    }
}

// Tiny FP8 tail GEMV for M_tail in [1..15] rows (e.g. 1x1024x1024 has M=5329 -> M_main=5328, M_tail=1!)
// Multiplies already-quantized X_q[M_main..M-1] x W_q -> raw unscaled Y_bf16[M_main..M-1],
// so vis_scale_bias_res_u4_k applies exact per-row X_s and per-channel W_s uniformly across all M rows!
__global__ void __launch_bounds__(128) vis_fp8_tail_gemm_sm89_k(
    const uint4*   __restrict__ x_q_u4, // [M_tail, K/16]
    const uint4*   __restrict__ w_q_u4, // [N, K/16]
    __nv_bfloat16* __restrict__ y_out,  // [M_tail, N]
    int M_tail, int N, int K
) {
    const int wid  = threadIdx.x >> 5; // 0..3 -> 4 N-rows/CTA
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * 4 + wid;
    if (n >= N) return;
    const int k_u4 = K >> 4;
    const uint4* w_row = w_q_u4 + static_cast<int64_t>(n) * k_u4;
    for (int m = 0; m < M_tail; ++m) {
        const uint4* x_row = x_q_u4 + static_cast<int64_t>(m) * k_u4;
        float acc = 0.0f;
        for (int i = lane; i < k_u4; i += 32) {
            uint4 xv = __ldg(x_row + i);
            uint4 wv = w_row[i];
            const uint16_t* px = reinterpret_cast<const uint16_t*>(&xv);
            const uint16_t* pw = reinterpret_cast<const uint16_t*>(&wv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 fx = vis_unpack_fp8x2(px[j]);
                float2 fw = vis_unpack_fp8x2(pw[j]);
                acc += fx.x * fw.x + fx.y * fw.y;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) y_out[static_cast<int64_t>(m) * N + n] = __float2bfloat16(acc);
    }
}

struct VisSm89Fp8LtCache {
    cublasLtMatmulDesc_t desc = nullptr;
    std::unordered_map<VisLtKey, VisLtPlan, VisLtHash> map;
    std::mutex mu;

    void ensure_desc() {
        if (!desc) {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            int8_t fa0 = 0; // Full FP32 accumulation (660 TF on unlocked RTX 4090!)
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa0, sizeof(fa0));
        }
    }

    const VisLtPlan& get(
        cublasLtHandle_t handle, void* ws, size_t ws_bytes,
        int64_t M, int64_t N, int64_t K,
        const void* sample_a, const void* sample_b, void* sample_c,
        cudaStream_t stream
    ) {
        VisLtKey key{M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure_desc();
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }
        VisLtPlan plan{};
        cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_16BF,    N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur[8];
        int ret = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, plan.layA, plan.layB, plan.layC, plan.layC, pref, 8, heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);

        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        const bool can_tune = (cap_st == cudaStreamCaptureStatusNone) && sample_a && sample_b && sample_c && (ret > 1);
        if (can_tune) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            float best_ms = 1e30f;
            const float alpha = 1.0f, beta = 0.0f;
            for (int h = 0; h < ret; ++h) {
                if (heur[h].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasStatus_t st = cublasLtMatmul(
                    handle, desc, &alpha, sample_a, plan.layA, sample_b, plan.layB, &beta,
                    sample_c, plan.layC, sample_c, plan.layC, &heur[h].algo, ws, ws_bytes, stream
                );
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(ev0, stream);
                for (int r = 0; r < 3; ++r) {
                    cublasLtMatmul(
                        handle, desc, &alpha, sample_a, plan.layA, sample_b, plan.layB, &beta,
                        sample_c, plan.layC, sample_c, plan.layC, &heur[h].algo, ws, ws_bytes, stream
                    );
                }
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 1e30f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) {
                    best_ms = ms;
                    plan.algo = heur[h].algo;
                    plan.has_algo = true;
                }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
        if (!plan.has_algo) {
            for (int h = 0; h < ret; ++h) {
                if (heur[h].state == CUBLAS_STATUS_SUCCESS) {
                    plan.algo = heur[h].algo;
                    plan.has_algo = true;
                    break;
                }
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        auto [it, ins] = map.emplace(key, plan);
        if (!ins) {
            cublasLtMatrixLayoutDestroy(plan.layA);
            cublasLtMatrixLayoutDestroy(plan.layB);
            cublasLtMatrixLayoutDestroy(plan.layC);
        }
        return it->second;
    }

    ~VisSm89Fp8LtCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
};

static VisBf16LtCache    g_vis_bf16_lt_cache;
static VisMxfp8LtCache   g_vis_mxfp8_lt_cache;
static VisSm89Fp8LtCache g_vis_sm89_fp8_lt_cache;

static cublasLtMatmulDesc_t get_tls_vis_mxfp8_desc() {
    thread_local struct Holder {
        cublasLtMatmulDesc_t d = nullptr;
        Holder() {
            cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        }
        ~Holder() { if (d) cublasLtMatmulDescDestroy(d); }
    } holder;
    return holder.d;
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void swizzle_mxfp8_scales_sm120(
    const uint8_t* linear_sf,
    uint8_t*       swizzled_sf,
    int64_t N, int64_t K,
    cudaStream_t stream
) {
    int64_t num_cols = K >> 5;
    int64_t pN = vis_round_up(N, 128);
    int64_t pC = vis_round_up(num_cols, 4);
    int64_t total = pN * pC;
    int blocks = static_cast<int>((total + 255) / 256);
    vis_swizzle_mxfp8_scales_k<<<blocks, 256, 0, stream>>>(
        linear_sf, swizzled_sf, N, num_cols, pN, pC
    );
}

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
    cudaStream_t stream,
    bool x_already_quantized
) {
    if (M <= 0 || !w.valid()) return;

    const char* env_no_mx = std::getenv("MAGNON_NO_VIS_MXFP8_TC");
    const int no_mx = env_no_mx ? std::atoi(env_no_mx) : 0;

    bool done_gemm = false;
    const int64_t N = w.out_features;
    const int64_t K = w.in_features;

    // Fast path: Native Blackwell SM120 MXFP8 Tensor Core (966 TF, 0 weight HBM dequant!)
    if (no_mx == 0 && w.sf_swizzled != nullptr && M >= 32 && (M & 15) == 0 && (N & 127) == 0 && (K & 31) == 0) {
        const int64_t num_cols = K >> 5;
        const int64_t pcols    = vis_round_up(num_cols, 4);
        const int64_t pM       = vis_round_up(M, 128);
        const size_t x_q_bytes  = static_cast<size_t>(vis_round_up(static_cast<int64_t>(M) * K, 256));
        const size_t x_sf_bytes = static_cast<size_t>(vis_round_up(pM * pcols, 256));
        // Bound safely within 128 MiB d_dequant_ws_
        if (x_q_bytes + x_sf_bytes <= 120ULL * 1024 * 1024) {
            uint8_t* x_q  = reinterpret_cast<uint8_t*>(dequant_ws_bf16);
            uint8_t* x_sf = x_q + x_q_bytes;
            if (!x_already_quantized) {
                int64_t x_blks = pM * pcols;
                vis_quantize_bf16_to_mxfp8_k<<<static_cast<int>((x_blks + 63) / 64), 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x_bf16),
                    reinterpret_cast<uint2*>(x_q),
                    x_sf, M, num_cols, pM, pcols
                );
            }
            cublasLtMatmulDesc_t desc = get_tls_vis_mxfp8_desc();
            const void* pA = w.sf_swizzled;
            const void* pB = x_sf;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pA, sizeof(pA));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pB, sizeof(pB));

            const VisLtPlan& plan = g_vis_mxfp8_lt_cache.get(
                streams.cublaslt, desc, streams.cublaslt_ws_bytes, M, N, K
            );
            if (plan.has_algo) {
                const float alpha = 1.0f, beta = 0.0f;
                cublasStatus_t st = cublasLtMatmul(
                    streams.cublaslt, desc,
                    &alpha,
                    w.qdata, plan.layA,
                    x_q, plan.layB,
                    &beta,
                    y_bf16, plan.layC,
                    y_bf16, plan.layC,
                    &plan.algo,
                    streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
                    stream
                );
                if (st == CUBLAS_STATUS_SUCCESS) done_gemm = true;
            }
        }
    }

    // SM89 Fast Path: Per-Channel FP8-TC (660 TF FP32-acc on unlocked RTX 4090!)
    // Handles ANY M >= 64 via M_main = M & ~15 (FP8-TC) + M_tail = 0..15 (vis_fp8_tail_gemm_sm89_k)!
    if (!done_gemm && no_mx == 0 && w.sf_swizzled == nullptr && M >= 64 && (N & 15) == 0 && (K & 31) == 0) {
        const int M_main = M & ~15;
        const int M_tail = M - M_main;
        const size_t x_q_b  = static_cast<size_t>(vis_round_up(static_cast<int64_t>(M) * K, 256));
        const size_t x_s_b  = static_cast<size_t>(vis_round_up(static_cast<int64_t>(M) * sizeof(float), 256));
        const size_t w_q_b  = static_cast<size_t>(vis_round_up(N * K, 256));
        const size_t w_s_b  = static_cast<size_t>(vis_round_up(N * sizeof(float), 256));
        if (M_main >= 64 && x_q_b + x_s_b + w_q_b + w_s_b <= 120ULL * 1024 * 1024) {
            uint8_t* base = reinterpret_cast<uint8_t*>(dequant_ws_bf16);
            uint8_t* x_q  = base;
            float*   x_s  = reinterpret_cast<float*>(x_q + x_q_b);
            uint8_t* w_q  = reinterpret_cast<uint8_t*>(x_s) + x_s_b;
            float*   w_s  = reinterpret_cast<float*>(w_q + w_q_b);

            if (!x_already_quantized) {
                vis_quant_bf16_to_fp8_pc_sm89_k<<<M, 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x_bf16), reinterpret_cast<uint2*>(x_q),
                    x_s, M, M, static_cast<int>(K)
                );
            }
            vis_mxfp8_to_fp8_pc_sm89_k<<<static_cast<int>(N), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(w.qdata), w.scale_inv_e8m0,
                reinterpret_cast<uint4*>(w_q), w_s, static_cast<int>(N), static_cast<int>(K)
            );
            const VisLtPlan& plan = g_vis_sm89_fp8_lt_cache.get(
                streams.cublaslt, streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
                M_main, N, K, w_q, x_q, y_bf16, stream
            );
            if (plan.has_algo) {
                const float alpha = 1.0f, beta = 0.0f;
                cublasStatus_t st = cublasLtMatmul(
                    streams.cublaslt, g_vis_sm89_fp8_lt_cache.desc,
                    &alpha, w_q, plan.layA, x_q, plan.layB, &beta,
                    y_bf16, plan.layC, y_bf16, plan.layC,
                    &plan.algo, streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
                );
                if (st == CUBLAS_STATUS_SUCCESS) {
                    if (M_tail > 0) {
                        vis_fp8_tail_gemm_sm89_k<<<static_cast<int>((N + 3) / 4), 128, 0, stream>>>(
                            reinterpret_cast<const uint4*>(x_q + static_cast<int64_t>(M_main) * K),
                            reinterpret_cast<const uint4*>(w_q),
                            y_bf16 + static_cast<int64_t>(M_main) * N,
                            M_tail, static_cast<int>(N), static_cast<int>(K)
                        );
                    }
                    vis_scale_bias_res_u4_k<<<M, 256, 0, stream>>>(
                        reinterpret_cast<uint4*>(y_bf16), x_s, w_s,
                        reinterpret_cast<const uint4*>(w.bias_bf16),
                        reinterpret_cast<uint4*>(residual_in_out),
                        M, static_cast<int>(N >> 3)
                    );
                    return;
                }
            }
        }
    }

    if (!done_gemm) {
        dequant_mxfp8_to_bf16_sm120(w.qdata, w.scale_inv_e8m0, dequant_ws_bf16, N, K, stream);
        const float alpha = 1.0f, beta = 0.0f;
        if (no_mx >= 2) {
            // Legacy uncached path for A/B benchmarking only (MAGNON_NO_VIS_MXFP8_TC=2)
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K, N, K);
            cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K, M, K);
            cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, N, M, N);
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
        } else {
            // Cached BF16 cuBLASLt plan (zero per-call desc create/destroy!)
            const VisLtPlan& plan = g_vis_bf16_lt_cache.get(
                streams.cublaslt, streams.cublaslt_ws_bytes, M, N, K
            );
            cublasLtMatmul(
                streams.cublaslt, g_vis_bf16_lt_cache.desc, &alpha,
                dequant_ws_bf16, plan.layA, x_bf16, plan.layB, &beta,
                y_bf16, plan.layC, y_bf16, plan.layC,
                plan.has_algo ? &plan.algo : nullptr,
                streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
            );
        }
    }

    if (w.bias_bf16 || residual_in_out) {
        if ((N & 7) == 0 && no_mx < 2) {
            const int n_u4 = static_cast<int>(N >> 3);
            const int64_t total = static_cast<int64_t>(M) * n_u4;
            const int blocks = static_cast<int>((total + 255) / 256);
            bias_res_add_u4_k<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<uint4*>(y_bf16),
                reinterpret_cast<const uint4*>(w.bias_bf16),
                reinterpret_cast<uint4*>(residual_in_out),
                M, n_u4
            );
        } else {
            dim3 grid(M, static_cast<unsigned>((N + 255) / 256));
            bias_res_add_k<<<grid, 256, 0, stream>>>(
                y_bf16,
                reinterpret_cast<const __nv_bfloat16*>(w.bias_bf16),
                residual_in_out,
                M, static_cast<int>(N)
            );
        }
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
    const char* env_no_opt = std::getenv("MAGNON_NO_VIS_OPT");
    const bool no_opt = (env_no_opt && std::atoi(env_no_opt) != 0);
    if (!no_opt && (dim & 7) == 0) {
        vis_layernorm_u4_k<<<rows, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x),
            reinterpret_cast<const uint4*>(w),
            reinterpret_cast<const uint4*>(b),
            reinterpret_cast<uint4*>(y),
            dim, eps
        );
    } else {
        vis_layernorm_k<<<rows, 256, 0, stream>>>(x, w, b, y, dim, eps);
    }
}

void muse_vis_bias_gelu_sm120(
    __nv_bfloat16* y,
    const __nv_bfloat16* bias,
    int M, int N,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return;
    const char* env_no_opt = std::getenv("MAGNON_NO_VIS_OPT");
    const bool no_opt = (env_no_opt && std::atoi(env_no_opt) != 0);
    if (!no_opt && (N & 7) == 0) {
        const int n_u4 = N >> 3;
        const int64_t total = static_cast<int64_t>(M) * n_u4;
        const int blocks = static_cast<int>((total + 255) / 256);
        vis_bias_gelu_u4_k<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<uint4*>(y),
            reinterpret_cast<const uint4*>(bias),
            M, n_u4
        );
    } else {
        dim3 grid(M, (N + 255) / 256);
        vis_bias_gelu_k<<<grid, 256, 0, stream>>>(y, bias, M, N);
    }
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
    vis_pos_emb_and_ln_pre_k<<<N, 192, 0, stream>>>(
        reinterpret_cast<const uint4*>(patch_proj),
        reinterpret_cast<const uint4*>(pos_table),
        pos_idx4, pos_w4,
        reinterpret_cast<const uint4*>(ln_pre_w),
        reinterpret_cast<const uint4*>(ln_pre_b),
        perm_idx,
        reinterpret_cast<uint4*>(out_perm),
        N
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
    dim3 grid(N, MUSE_VIS_HEADS / 4); // 4 heads per CTA x 48 dims = 192 threads (6 full warps!)
    vis_apply_2d_rope_k<<<grid, 192, 0, stream>>>(q, k, rope_cos, rope_sin, N);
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
    const char* env_no_tc = std::getenv("MAGNON_NO_VIS_TC_ATTN");
    const bool no_tc = (env_no_tc && std::atoi(env_no_tc) != 0);
    if (!no_tc) {
        dim3 grid((N + 63) / 64, MUSE_VIS_HEADS);
        vis_attn_varlen_tc_k<<<grid, 128, 0, stream>>>(q, k, v, out, cu_seqlens, tok_seg_id, N);
    } else {
        dim3 grid((N + 3) / 4, MUSE_VIS_HEADS);
        vis_attn_varlen_k<<<grid, 128, 0, stream>>>(q, k, v, out, cu_seqlens, tok_seg_id, N);
    }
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
    vis_unperm_ln_post_k<<<N, 192, 0, stream>>>(
        reinterpret_cast<const uint4*>(h_perm),
        inv_perm,
        reinterpret_cast<const uint4*>(ln_post_w),
        reinterpret_cast<const uint4*>(ln_post_b),
        reinterpret_cast<uint4*>(tmp_unperm)
    );
    dim3 sgrid(N / 4, (MUSE_VIS_HIDDEN + 255) / 256);
    vis_pixel_shuffle_k<<<sgrid, 256, 0, stream>>>(
        tmp_unperm, shuffle_order, reinterpret_cast<uint2*>(out_merged)
    );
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
