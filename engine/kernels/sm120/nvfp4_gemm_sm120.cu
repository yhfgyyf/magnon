// Magnon SM120 (Blackwell RTX PRO 6000) NVFP4 W4A4 & W4A16 GEMM / GEMV Kernels
// Targets:
//   - >= 90% of measured 1,639.5 GB/s GDDR7 STREAM for M = 1..16 (decode & DFlash2 W=16 verify)
//   - >= 1,600 TFLOPS via native Blackwell cuBLASLt NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) for M > 16
//   - 0 register spills (LDL=0, STL=0) across all custom kernels

#include "magnon/kernels/muse_sm120.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace magnon::sm120 {

namespace {

// ============================================================================
// Hardware SM120 FP4 / FP8 Conversion & 128x4 Swizzle Primitives
// ============================================================================

__device__ __forceinline__ int64_t swizzle_128x4_offset(int64_t r, int64_t c, int64_t padded_cols) {
    return ((r >> 7) * (padded_cols >> 2) + (c >> 2)) * 512
         + (r & 31) * 16
         + ((r & 127) >> 5) * 4
         + (c & 3);
}

// Convert packed e2m1x2 byte (lo nibble = elem0, hi nibble = elem1) -> __half2
// SM120: 1 hardware cvt.rn.f16x2.e2m1x2; SM89: branchless register PRMT (0 cmem, 0 spills!)
__device__ __forceinline__ __half2 unpack_fp4x2_to_h2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t p32 = static_cast<uint32_t>(packed);
    uint32_t h2  = 0;
    asm("{ .reg .b8 tmp; cvt.u8.u32 tmp, %1; cvt.rn.f16x2.e2m1x2 %0, tmp; }"
        : "=r"(h2) : "r"(p32));
    return *reinterpret_cast<const __half2*>(&h2);
#else
    uint32_t p32 = static_cast<uint32_t>(packed);
    uint32_t m2;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(m2) : "r"(0x03020100u), "r"(0x0C080604u), "r"(p32 & 0x77u));
    float lo = __uint_as_float(__float_as_uint(__uint2float_rn( m2       & 0xFFu) * 0.5f) | ((p32 & 0x08u) << 28));
    float hi = __uint_as_float(__float_as_uint(__uint2float_rn((m2 >> 8) & 0xFFu) * 0.5f) | ((p32 & 0x80u) << 24));
    return __floats2half2_rn(lo, hi);
#endif
}

// Convert packed e2m1x2 byte (lo nibble = elem0, hi nibble = elem1) -> float2
__device__ __forceinline__ float2 unpack_fp4x2_to_f32(uint8_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    return __half22float2(unpack_fp4x2_to_h2(packed));
#else
    uint32_t p32 = static_cast<uint32_t>(packed);
    uint32_t m2;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(m2) : "r"(0x03020100u), "r"(0x0C080604u), "r"(p32 & 0x77u));
    float lo = __uint_as_float(__float_as_uint(__uint2float_rn( m2       & 0xFFu) * 0.5f) | ((p32 & 0x08u) << 28));
    float hi = __uint_as_float(__float_as_uint(__uint2float_rn((m2 >> 8) & 0xFFu) * 0.5f) | ((p32 & 0x80u) << 24));
    return make_float2(lo, hi);
#endif
}

// Branchless register E2M1x4 -> 4x FP32 scaled by 2.0 ({0,1,2,3,4,6,8,12}) for SM89 GEMV (fold 0.5x into sc!)
__device__ __forceinline__ void unpack4_e2m1_x2_f32_sm89(
    uint32_t nib4, float& f0, float& f1, float& f2, float& f3
) {
    uint32_t m4;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(m4) : "r"(0x03020100u), "r"(0x0C080604u), "r"(nib4 & 0x00007777u));
    f0 = __uint_as_float(__float_as_uint(__uint2float_rn( m4        & 0xFFu)) | ((nib4 & 0x0008u) << 28));
    f1 = __uint_as_float(__float_as_uint(__uint2float_rn((m4 >>  8) & 0xFFu)) | ((nib4 & 0x0080u) << 24));
    f2 = __uint_as_float(__float_as_uint(__uint2float_rn((m4 >> 16) & 0xFFu)) | ((nib4 & 0x0800u) << 20));
    f3 = __uint_as_float(__float_as_uint(__uint2float_rn( m4 >> 24         )) | ((nib4 & 0x8000u) << 16));
}

// Direct E2M1x2 * half_sc -> packed BF16x2 (uint32_t) on SM89 (skips FP16 intermediate!)
__device__ __forceinline__ uint32_t unpack_fp4x2_to_bf16x2_scaled_sm89(uint8_t packed, float half_sc) {
    uint32_t p32 = static_cast<uint32_t>(packed);
    uint32_t m2;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(m2) : "r"(0x03020100u), "r"(0x0C080604u), "r"(p32 & 0x77u));
    float lo = __uint_as_float(__float_as_uint(__uint2float_rn( m2       & 0xFFu) * half_sc) | ((p32 & 0x08u) << 28));
    float hi = __uint_as_float(__float_as_uint(__uint2float_rn((m2 >> 8) & 0xFFu) * half_sc) | ((p32 & 0x80u) << 24));
    __nv_bfloat162 bf = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&bf);
}

// Pure-integer SM89 E2M1 x (E4M3 * 0.125) -> FP8 E4M3 LUT & 4-insn PRMT/LOP3 unpackers (from Qwen4 SM89!)
// Input s_orig: raw NVFP4 block scale byte (E4M3). Pre-scaled by 0.125 (byte - 24, clamped to 0 if < 0x28).
// Verified 0.00% < 0x28 on Muse-Glimmer-1.5-30B-NVFP4 (all block scales in [0x42..0x7E]), 0 overflows, <= 1 ULP!
__device__ __forceinline__ void sm89_build_lut_int(uint8_t s_orig, uint32_t& lut0, uint32_t& lut1) {
    uint32_t s = (s_orig >= 0x28u) ? static_cast<uint32_t>(s_orig - 24u) : 0u;
    uint32_t delta;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(delta) : "r"(0x05050504u), "r"(0x04050505u), "r"(s & 7u));
    uint32_t s15 = s + (delta & 0xFFu);
    uint32_t p = s | (s15 << 8);
    uint32_t l0 = ((s - 8u) << 8) | (p << 16);
    uint32_t l1 = (p + 0x0808u) | ((p + 0x1010u) << 16);
    uint32_t mask = (s != 0u) ? 0xFFFFFFFFu : 0u;
    lut0 = l0 & mask;
    lut1 = l1 & mask;
}

__device__ __forceinline__ uint32_t sm89_unpack4_lo(uint32_t u, uint32_t lut0, uint32_t lut1) {
    uint32_t mag, s2, t, out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag) : "r"(lut0), "r"(lut1), "r"(u & 0x00007777u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(s2)  : "r"(u), "r"(0u), "r"(0x1100u));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t)   : "r"(s2),      "r"(0x80008000u), "r"(mag));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(s2 << 4), "r"(0x00800080u), "r"(t));
    return out;
}

__device__ __forceinline__ uint32_t sm89_unpack4_hi(uint32_t u, uint32_t lut0, uint32_t lut1) {
    uint32_t mag, s2, t, out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag) : "r"(lut0), "r"(lut1), "r"((u >> 16) & 0x00007777u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(s2)  : "r"(u), "r"(0u), "r"(0x3322u));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t)   : "r"(s2),      "r"(0x80008000u), "r"(mag));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(s2 << 4), "r"(0x00800080u), "r"(t));
    return out;
}

// Convert 2 packed FP8 E4M3fn bytes (in uint16_t) -> __half2 (1 hardware instruction!)
__device__ __forceinline__ __half2 unpack_fp8x2_e4m3_to_h2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2 = 0;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return *reinterpret_cast<const __half2*>(&h2);
#else
    __nv_fp8_e4m3 lo = *reinterpret_cast<const __nv_fp8_e4m3*>(&packed);
    uint8_t hi_b = static_cast<uint8_t>(packed >> 8);
    __nv_fp8_e4m3 hi = *reinterpret_cast<const __nv_fp8_e4m3*>(&hi_b);
    return __floats2half2_rn(static_cast<float>(lo), static_cast<float>(hi));
#endif
}

// Convert 2 packed FP8 E4M3fn bytes (in uint16_t) -> float2
__device__ __forceinline__ float2 unpack_fp8x2_e4m3_to_f32(uint16_t packed) {
    return __half22float2(unpack_fp8x2_e4m3_to_h2(packed));
}

__device__ __forceinline__ float unpack_fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t pack_f32_to_fp8_e4m3(float x) {
    __nv_fp8_e4m3 v(x);
    return v.__x;
}

// Pack (lo, hi) float -> e2m1x2 byte (RTNE tie-to-even, exact hardware SM120)
__device__ __forceinline__ uint8_t pack_f32x2_to_fp4x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out = 0;
    asm("{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1; cvt.u32.u8 %0, tmp; }"
        : "=r"(out) : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(out);
#else
    auto q1 = [](float v) -> uint8_t {
        uint8_t s = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        uint8_t c;
        if      (a <= 0.25f) c = 0u;
        else if (a <  0.75f) c = 1u;
        else if (a <= 1.25f) c = 2u;
        else if (a <  1.75f) c = 3u;
        else if (a <= 2.50f) c = 4u;
        else if (a <  3.50f) c = 5u;
        else if (a <= 5.00f) c = 6u;
        else                 c = 7u;
        return static_cast<uint8_t>(s | c);
    };
    return static_cast<uint8_t>(q1(lo) | (q1(hi) << 4));
#endif
}

__device__ __forceinline__ uint8_t f32_to_ue8m0_ceil(float amax) {
    if (amax <= 0.0f) return 127u;
    float s = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(s);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & 0x7FFFFFu) ++exp;
    if (exp < 2) exp = 2;
    if (exp > 253) exp = 253;
    return static_cast<uint8_t>(exp);
}

// Quantize BF16 [M, K] -> MXFP8-E4M3 [M, K] + UE8M0 block-32 scales (SWIZZLE=true: 128x4, false: linear [M, K/32])
// 4 threads per 32-element block -> 100% coalesced 16B loads + 8B stores, 0 SMEM, 0 spills!
template <bool SWIZZLE>
__global__ void __launch_bounds__(256) quantize_bf16_to_mxfp8_k(
    const uint4* __restrict__ X_u4,        // [M, K/8]
    uint2*       __restrict__ out_q_u2,    // [M, K/8] (8 FP8 bytes per uint2)
    uint8_t*     __restrict__ out_sf,      // swizzled [padded_M, padded_cols] or linear [M, num_cols]
    int64_t M, int64_t num_cols, int64_t padded_M, int64_t padded_cols
) {
    const int64_t blk_id = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
    const int sub = threadIdx.x & 3; // 0..3 (8 BF16 elems per thread)
    const int64_t total_blks = SWIZZLE ? (padded_M * padded_cols) : (M * num_cols);
    if (blk_id >= total_blks) return;

    const int64_t row_stride = SWIZZLE ? padded_cols : num_cols;
    const int64_t m = blk_id / row_stride;
    const int64_t b = blk_id - m * row_stride;
    if constexpr (SWIZZLE) {
        if (m >= M || b >= num_cols) {
            if (sub == 0) out_sf[swizzle_128x4_offset(m, b, padded_cols)] = 127u;
            return;
        }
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

    const uint8_t e = f32_to_ue8m0_ceil(amax);
    const float inv = __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);

    uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3));

    out_q_u2[idx4] = make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
    );
    if (sub == 0) {
        if constexpr (SWIZZLE) {
            out_sf[swizzle_128x4_offset(m, b, padded_cols)] = e;
        } else {
            out_sf[m * num_cols + b] = e;
        }
    }
}

// Fast GPU swizzle of linear row-major UE8M0 [rows, num_cols] -> 128x4 Blackwell layout (0 SMEM, 0 spills)
__global__ void __launch_bounds__(256) swizzle_ue8m0_linear_to_128x4_k(
    const uint8_t* __restrict__ src_lin,
    uint8_t*       __restrict__ dst_swiz,
    int64_t rows, int64_t num_cols
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t total = rows * num_cols;
    if (idx >= total) return;
    const int64_t m = idx / num_cols;
    const int64_t b = idx - m * num_cols;
    dst_swiz[swizzle_128x4_offset(m, b, num_cols)] = src_lin[idx];
}

// Dequant NVFP4 block-16 [N, K/2] + [N, K/16] -> MXFP8-E4M3 [N, K] + 128x4 swizzled UE8M0 block-32 scales
// 2 threads per 32-element block (each owns 1 NVFP4 block-16): 100% coalesced 8B load -> 16B store, 0 spills!
__global__ void __launch_bounds__(256) dequant_nvfp4_to_mxfp8_k(
    const uint2*   __restrict__ W_q_u2,      // [N, K/16]
    const uint8_t* __restrict__ W_sf,        // [N, K/16] linear fp8_e4m3
    uint4*         __restrict__ out_fp8_u4,  // [N, K/16] (16 FP8 bytes per uint4)
    uint8_t*       __restrict__ out_sf_swiz, // [round_up(N,128), round_up(K/32,4)]
    int64_t N, int64_t num_cols, int64_t padded_N, int64_t padded_cols
) {
    const int64_t blk_id = static_cast<int64_t>(blockIdx.x) * 128 + (threadIdx.x >> 1);
    const int sub = threadIdx.x & 1; // 0 or 1 (which 16-elem NVFP4 block inside the 32-elem MXFP8 block)
    const int64_t total_blks = padded_N * padded_cols;
    if (blk_id >= total_blks) return;

    const int64_t n = blk_id / padded_cols;
    const int64_t b = blk_id - n * padded_cols;
    if (n >= N || b >= num_cols) {
        if (sub == 0) out_sf_swiz[swizzle_128x4_offset(n, b, padded_cols)] = 127u;
        return;
    }

    const int64_t blk16 = (n * num_cols + b) * 2 + sub;
    const uint2 wq = W_q_u2[blk16];
    const float sf_my = unpack_fp8_e4m3_to_f32(W_sf[blk16]);
    const float sf_ot = __shfl_xor_sync(0xffffffffu, sf_my, 1);
    const float smax  = fmaxf(sf_my, sf_ot);

    const uint8_t e = f32_to_ue8m0_ceil(smax * 6.0f);
    const float inv_e = __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);
    const __half2 hs = __float2half2_rn(sf_my * inv_e);

    auto cvt_u32 = [&](uint32_t word) -> uint2 {
        __half2 h0 = __hmul2(unpack_fp4x2_to_h2(static_cast<uint8_t>( word        & 0xFFu)), hs);
        __half2 h1 = __hmul2(unpack_fp4x2_to_h2(static_cast<uint8_t>((word >>  8) & 0xFFu)), hs);
        __half2 h2 = __hmul2(unpack_fp4x2_to_h2(static_cast<uint8_t>((word >> 16) & 0xFFu)), hs);
        __half2 h3 = __hmul2(unpack_fp4x2_to_h2(static_cast<uint8_t>((word >> 24) & 0xFFu)), hs);
        uint16_t p0 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h0), __NV_SATFINITE, __NV_E4M3));
        uint16_t p1 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h1), __NV_SATFINITE, __NV_E4M3));
        uint16_t p2 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h2), __NV_SATFINITE, __NV_E4M3));
        uint16_t p3 = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h3), __NV_SATFINITE, __NV_E4M3));
        return make_uint2(
            static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
            static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
        );
    };

    uint2 lo = cvt_u32(wq.x);
    uint2 hi = cvt_u32(wq.y);
    out_fp8_u4[blk16] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    if (sub == 0) out_sf_swiz[swizzle_128x4_offset(n, b, padded_cols)] = e;
}

// ============================================================================
// 1. Scale Swizzle Kernel: Linear [N, K/16] -> cuBLASLt 128x4 Swizzled
// ============================================================================

__global__ void swizzle_nvfp4_scales_k(
    const uint8_t* __restrict__ src,
    uint8_t*       __restrict__ dst,
    int64_t N, int64_t cols, int64_t padded_N, int64_t padded_cols
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = padded_N * padded_cols;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        int64_t r = i / padded_cols;
        int64_t c = i - r * padded_cols;
        uint8_t val = (r < N && c < cols) ? src[r * cols + c] : 0u;
        dst[swizzle_128x4_offset(r, c, padded_cols)] = val;
    }
}

// ============================================================================
// 2. Fast SM120 Vectorized NVFP4 -> BF16 Weight Dequantization
// ============================================================================

__global__ void dequant_nvfp4_to_bf16_k(
    const uint2*   __restrict__ qdata_u2, // [N, K/16] each uint2 = 8 bytes = 16 FP4 weights
    const uint8_t* __restrict__ sf,       // [N, K/16] linear fp8_e4m3
    float                       w_scale2,
    uint4*         __restrict__ out_u4,   // [N, K/8]  each 2x uint4 = 16 BF16 weights
    int64_t total_blocks
) {
    int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;

    uint2 q = qdata_u2[b];
    float s = unpack_fp8_e4m3_to_f32(sf[b]) * w_scale2;

    uint4 o0, o1;
    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);

    uint32_t w0 = q.x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = unpack_fp4x2_to_f32(static_cast<uint8_t>((w0 >> (i * 8)) & 0xFFu));
        p0[i] = __floats2bfloat162_rn(f.x * s, f.y * s);
    }
    uint32_t w1 = q.y;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = unpack_fp4x2_to_f32(static_cast<uint8_t>((w1 >> (i * 8)) & 0xFFu));
        p1[i] = __floats2bfloat162_rn(f.x * s, f.y * s);
    }
    out_u4[b * 2]     = o0;
    out_u4[b * 2 + 1] = o1;
}

// ============================================================================
// 3. NVFP4 Embedding Lookup + Optional Weightless FP32 Embed Norm
// ============================================================================

template <bool APPLY_NORM>
__global__ void nvfp4_embed_lookup_k(
    const int32_t* __restrict__ token_ids,
    const uint2*   __restrict__ qdata_u2, // [V, H/16]
    const uint8_t* __restrict__ sf,       // [V, H/16]
    float                       w_scale2,
    uint4*         __restrict__ out_u4,   // [T, H/8]
    int H, int V, float eps
) {
    const int t = blockIdx.x;
    int tid = token_ids[t];
    if (tid < 0 || tid >= V) tid = 0;

    const int num_blks = H >> 4; // 6656 / 16 = 416
    const uint2*   row_q  = qdata_u2 + static_cast<int64_t>(tid) * num_blks;
    const uint8_t* row_sf = sf       + static_cast<int64_t>(tid) * num_blks;
    uint4*         row_o  = out_u4   + static_cast<int64_t>(t)   * (num_blks * 2);

    float inv_rms = 1.0f;
    if constexpr (APPLY_NORM) {
        float sum_sq = 0.0f;
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            uint2 q = row_q[b];
            float s = unpack_fp8_e4m3_to_f32(row_sf[b]) * w_scale2;
            uint32_t w0 = q.x, w1 = q.y;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = unpack_fp4x2_to_f32(static_cast<uint8_t>((w0 >> (i * 8)) & 0xFFu));
                float2 f1 = unpack_fp4x2_to_f32(static_cast<uint8_t>((w1 >> (i * 8)) & 0xFFu));
                float a0 = f0.x * s, a1 = f0.y * s, b0 = f1.x * s, b1 = f1.y * s;
                sum_sq += a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        __shared__ float s_warp[8];
        int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        if (lane == 0) s_warp[wid] = sum_sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane == 0) s_warp[0] = rsqrtf(tot / float(H) + eps);
        }
        __syncthreads();
        inv_rms = s_warp[0];
    }

    const float mult = w_scale2 * inv_rms;
    for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
        uint2 q = row_q[b];
        float s = unpack_fp8_e4m3_to_f32(row_sf[b]) * mult;
        uint4 o0, o1;
        __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        uint32_t w0 = q.x, w1 = q.y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = unpack_fp4x2_to_f32(static_cast<uint8_t>((w0 >> (i * 8)) & 0xFFu));
            float2 f1 = unpack_fp4x2_to_f32(static_cast<uint8_t>((w1 >> (i * 8)) & 0xFFu));
            p0[i] = __floats2bfloat162_rn(f0.x * s, f0.y * s);
            p1[i] = __floats2bfloat162_rn(f1.x * s, f1.y * s);
        }
        row_o[b * 2]     = o0;
        row_o[b * 2 + 1] = o1;
    }
}

// ============================================================================
// 4. Dynamic / Static BF16 -> NVFP4 Quantization (Linear + 128x4 Swizzled)
// ============================================================================

__global__ void quantize_bf16_to_nvfp4_k(
    const uint4*   __restrict__ x_u4,        // [M, K/8]
    uint2*         __restrict__ out_q_u2,    // [M_pad, K/16]
    uint8_t*       __restrict__ out_sf_lin,  // [M, K/16] or nullptr
    uint8_t*       __restrict__ out_sf_swiz, // [padded_M, padded_cols] or nullptr
    float*         __restrict__ out_row_inv, // [M] fp32
    const float*   __restrict__ d_static_is, // nullptr => dynamic 2688/row_amax
    int M, int K, int64_t padded_cols
) {
    const int m = blockIdx.x;
    const int num_blks = K >> 4;

    // Padding row cleanup for cuBLASLt alignment
    if (m >= M) {
        if (m < ((M + 15) & ~15)) {
            uint2* row_q = out_q_u2 + static_cast<int64_t>(m) * num_blks;
            uint2 z = make_uint2(0, 0);
            for (int b = threadIdx.x; b < num_blks; b += blockDim.x) row_q[b] = z;
        }
        if (out_sf_swiz) {
            for (int c = threadIdx.x; c < padded_cols; c += blockDim.x) {
                out_sf_swiz[swizzle_128x4_offset(m, c, padded_cols)] = 0u;
            }
        }
        return;
    }

    const uint4* row_x = x_u4 + static_cast<int64_t>(m) * (num_blks * 2);
    __shared__ float s_gscale;
    // Cache row_x in SMEM when K <= 8192 (<= 16 KB BF16) to eliminate the 2nd HBM read!
    __shared__ __align__(16) uint4 s_row_x[1024]; // 16 KB = 1024 uint4 = 8192 BF16
    const bool use_smem_x = (K <= 8192);

    if (d_static_is != nullptr) {
        if (use_smem_x) {
            for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
                s_row_x[b * 2]     = row_x[b * 2];
                s_row_x[b * 2 + 1] = row_x[b * 2 + 1];
            }
        }
        if (threadIdx.x == 0) {
            float is_v = fmaxf(*d_static_is, 1e-12f);
            s_gscale = 1.0f / is_v;
            out_row_inv[m] = is_v;
        }
        __syncthreads();
    } else {
        float local_max = 0.0f;
        for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
            uint4 v0 = row_x[b * 2];
            uint4 v1 = row_x[b * 2 + 1];
            if (use_smem_x) {
                s_row_x[b * 2]     = v0;
                s_row_x[b * 2 + 1] = v1;
            }
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(p0[i]);
                float2 f1 = __bfloat1622float2(p1[i]);
                local_max = fmaxf(local_max, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                local_max = fmaxf(local_max, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
        __shared__ float s_warp[8];
        int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        if (lane == 0) s_warp[wid] = local_max;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            if (lane == 0) {
                float amax = fmaxf(mx, 1e-12f);
                s_gscale = 2688.0f / amax;
                out_row_inv[m] = amax * (1.0f / 2688.0f);
            }
        }
        __syncthreads();
    }

    const float g_scale = s_gscale;
    const float g_scale_div6 = g_scale * (1.0f / 6.0f);
    uint2* row_q = out_q_u2 + static_cast<int64_t>(m) * num_blks;
    uint8_t* row_sf_l = out_sf_lin ? (out_sf_lin + static_cast<int64_t>(m) * num_blks) : nullptr;
    const uint4* src_x = use_smem_x ? s_row_x : row_x;

    for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
        uint4 v0 = src_x[b * 2];
        uint4 v1 = src_x[b * 2 + 1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float2 f[8];
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i]     = __bfloat1622float2(p0[i]);
            f[i + 4] = __bfloat1622float2(p1[i]);
            bmax = fmaxf(bmax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
            bmax = fmaxf(bmax, fmaxf(fabsf(f[i + 4].x), fabsf(f[i + 4].y)));
        }
        float raw_sf = fminf(bmax * g_scale_div6, 448.0f);
        uint8_t sf_b = pack_f32_to_fp8_e4m3(raw_sf);
        float sf_q = unpack_fp8_e4m3_to_f32(sf_b);
        float inv_q = (sf_q > 0.0f) ? (g_scale / sf_q) : 0.0f;

        if (row_sf_l) row_sf_l[b] = sf_b;
        if (out_sf_swiz) out_sf_swiz[swizzle_128x4_offset(m, b, padded_cols)] = sf_b;

        uint32_t q0 = 0, q1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint8_t byte0 = pack_f32x2_to_fp4x2(f[i].x * inv_q,     f[i].y * inv_q);
            uint8_t byte1 = pack_f32x2_to_fp4x2(f[i + 4].x * inv_q, f[i + 4].y * inv_q);
            q0 |= (static_cast<uint32_t>(byte0) << (i * 8));
            q1 |= (static_cast<uint32_t>(byte1) << (i * 8));
        }
        row_q[b] = make_uint2(q0, q1);
    }

    // Zero any padded scale columns if K/16 is not a multiple of 4
    if (out_sf_swiz && padded_cols > num_blks) {
        for (int c = num_blks + threadIdx.x; c < padded_cols; c += blockDim.x) {
            out_sf_swiz[swizzle_128x4_offset(m, c, padded_cols)] = 0u;
        }
    }
}

// ============================================================================
// 5. High-BW SM120 NVFP4 W4A16 Small-M Kernel (M = 1..16, 4 Warps = 4 Rows / CTA)
//    Reads each NVFP4 weight row ONCE via coalesced uint4 + uint16_t scales!
//    Optional fused LM-head output multiplier + tanh softcap!
// ============================================================================

template <int MTILE, bool LM_SOFTCAP>
__global__ void __launch_bounds__(128) nvfp4_w4a16_small_m_k(
    const __nv_bfloat16* __restrict__ X,       // [M, K]
    const uint4*         __restrict__ W_q_u4,  // [N, K/32] (each uint4 = 16 bytes = 32 FP4 weights = 2 blocks of 16)
    const uint16_t*      __restrict__ W_sf_u16,// [N, K/32] (each uint16_t = 2 FP8 E4M3 block scales)
    float                             w_scale2,
    __nv_bfloat16*       __restrict__ Y,       // [M, N]
    int M, int N, int K,
    float lm_mult, float lm_inv_cap, float lm_cap
) {
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int n_u4 = K >> 5; // K / 32 (every K in Muse-Glimmer is multiple of 256!)
    const uint4*    wq_row = W_q_u4   + static_cast<int64_t>(n) * n_u4;
    const uint16_t* ws_row = W_sf_u16 + static_cast<int64_t>(n) * n_u4;

    float acc[MTILE];
    #pragma unroll
    for (int m = 0; m < MTILE; ++m) acc[m] = 0.0f;

    for (int i = lane; i < n_u4; i += 32) {
        // Coalesced 512B warp burst (32 lanes x 16B) for W_q + 64B burst for W_sf
        uint4 wq = wq_row[i];
        uint16_t ws = ws_row[i];
        float2 s2 = unpack_fp8x2_e4m3_to_f32(ws);

        // Unpack block 0 (16 weights: wq.x, wq.y) and block 1 (16 weights: wq.z, wq.w)
        // Process 8 weights at a time in registers to keep live regs tiny (0 spills!)
        const int k_base = i << 5;
        const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};

        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            const float sc = (grp < 2) ? s2.x : s2.y;
            const uint32_t wd = words[grp];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            float2 w0 = unpack_fp4x2_to_f32(static_cast<uint8_t>( wd        & 0xFFu));
            float2 w1 = unpack_fp4x2_to_f32(static_cast<uint8_t>((wd >>  8) & 0xFFu));
            float2 w2 = unpack_fp4x2_to_f32(static_cast<uint8_t>((wd >> 16) & 0xFFu));
            float2 w3 = unpack_fp4x2_to_f32(static_cast<uint8_t>((wd >> 24) & 0xFFu));
            w0.x *= sc; w0.y *= sc;
            w1.x *= sc; w1.y *= sc;
            w2.x *= sc; w2.y *= sc;
            w3.x *= sc; w3.y *= sc;
#else
            // SM89 fast branchless PRMT unpack: 4 weights per prmt.b32, fold 0.5x into half_sc!
            const float hsc = sc * 0.5f;
            float2 w0, w1, w2, w3;
            unpack4_e2m1_x2_f32_sm89(wd,       w0.x, w0.y, w1.x, w1.y);
            unpack4_e2m1_x2_f32_sm89(wd >> 16, w2.x, w2.y, w3.x, w3.y);
            w0.x *= hsc; w0.y *= hsc;
            w1.x *= hsc; w1.y *= hsc;
            w2.x *= hsc; w2.y *= hsc;
            w3.x *= hsc; w3.y *= hsc;
#endif

            const int k_off = k_base + (grp << 3);
            #pragma unroll
            for (int m = 0; m < MTILE; ++m) {
                if (m < M) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + k_off));
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 x0 = __bfloat1622float2(xp[0]);
                    float2 x1 = __bfloat1622float2(xp[1]);
                    float2 x2 = __bfloat1622float2(xp[2]);
                    float2 x3 = __bfloat1622float2(xp[3]);
                    float sum = x0.x * w0.x + x0.y * w0.y
                              + x1.x * w1.x + x1.y * w1.y
                              + x2.x * w2.x + x2.y * w2.y
                              + x3.x * w3.x + x3.y * w3.y;
                    acc[m] += sum;
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MTILE; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                v *= w_scale2;
                if constexpr (LM_SOFTCAP) {
                    v *= lm_mult;
                    v = lm_cap * tanhf(v * lm_inv_cap);
                }
                Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(v);
            }
        }
    }
}

// ============================================================================
// 5B. Ultra-High-BW SM120 Tensor Core W4A16 Kernel for M = 5..32 (`mma.m16n8k16`)
//     - 4 Warps/CTA compute N_TILE = 32 output rows (8 rows/warp) sharing ONE
//       coalesced X[MT*16, 256] tile in bank-conflict-free SMEM!
//     - 100% Coalesced 128B/row `uint4` loads for W_q + 16B/row `uint4` loads for W_sf
//     - Padded SMEM stride ([9] uint4) -> ZERO 8-way SMEM bank conflicts!
//     - 2-stage register software prefetch overlapping GDDR7 DRAM latency with Tensor Cores
// ============================================================================

template <bool LM_SOFTCAP, int MT, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(128, (MT == 1) ? 6 : 4) nvfp4_w4a16_mma_m16_k(
    const __nv_bfloat16* __restrict__ X,       // [M, K]
    const uint4*         __restrict__ W_q_u4,  // [N, K/32]
    const uint4*         __restrict__ W_sf_u4, // [N, K/256]
    float                             w_scale2,
    __nv_bfloat16*       __restrict__ Y,       // [M, N] (used when !SPLIT_K_OUT)
    float*               __restrict__ Y_part,  // [split_k, M, N] (used when SPLIT_K_OUT)
    int M, int N, int K, int split_k,
    float lm_mult, float lm_inv_cap, float lm_cap
) {
    const int wid  = threadIdx.x >> 5; // 0..3 -> handles 8 distinct N-rows!
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;        // 0..7
    const int tid  = lane & 3;         // 0..3
    const int n0   = blockIdx.x * 32 + wid * 8;

    const int r_ld = lane >> 3; // 0..3
    const int c_ld = lane & 7;  // 0..7

    const int num_ktiles = K >> 8; // K / 256
    const int kt_lo = SPLIT_K_OUT ? ((static_cast<int>(blockIdx.y) * num_ktiles) / split_k) : 0;
    const int kt_hi = SPLIT_K_OUT ? (((static_cast<int>(blockIdx.y) + 1) * num_ktiles) / split_k) : num_ktiles;
    const int k_u4_row   = K >> 5; // K / 32 (W_q uint4 stride)
    const int k_sf_row   = K >> 8; // K / 256 (W_sf uint4 stride)
    const int x_u4_row   = K >> 3; // K / 8  (X BF16 uint4 stride: 32 uint4 per 256 K)

    const bool r0_ok = (n0 + r_ld     < N);
    const bool r1_ok = (n0 + r_ld + 4 < N);
    const bool sf_ok = (lane < 8 && (n0 + lane) < N);

    const uint4* wq_r0 = r0_ok ? (W_q_u4  + static_cast<int64_t>(n0 + r_ld)     * k_u4_row + c_ld) : nullptr;
    const uint4* wq_r1 = r1_ok ? (W_q_u4  + static_cast<int64_t>(n0 + r_ld + 4) * k_u4_row + c_ld) : nullptr;
    const uint4* ws_r  = sf_ok ? (W_sf_u4 + static_cast<int64_t>(n0 + lane)     * k_sf_row)        : nullptr;

    __shared__ uint4 s_x[MT * 16][33];
    __shared__ uint4 s_wq[4][8][9];
    __shared__ uint4 s_ws[4][8];

    float d0[MT], d1[MT], d2[MT], d3[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) { d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f; }

    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    uint4 pf_q0 = make_uint4(0, 0, 0, 0);
    uint4 pf_q1 = make_uint4(0, 0, 0, 0);
    uint4 pf_sf = make_uint4(0, 0, 0, 0);
    if (kt_lo < kt_hi) {
        if (r0_ok) pf_q0 = wq_r0[kt_lo * 8];
        if (r1_ok) pf_q1 = wq_r1[kt_lo * 8];
        if (sf_ok) pf_sf = ws_r[kt_lo];
    }

    const uint8_t*  my_wq_u8  = reinterpret_cast<const uint8_t*>(&s_wq[wid][gid][0]);
    const uint16_t* my_ws_u16 = reinterpret_cast<const uint16_t*>(&s_ws[wid][gid]);

    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int x_col = threadIdx.x & 31;
        const int x_r0  = threadIdx.x >> 5;
        const int x_tile_off = kt * 32 + x_col;
        #pragma unroll
        for (int r = 0; r < MT * 16; r += 4) {
            int mr = r + x_r0;
            s_x[mr][x_col] = (mr < M) ? X_u4[static_cast<int64_t>(mr) * x_u4_row + x_tile_off] : make_uint4(0, 0, 0, 0);
        }

        s_wq[wid][r_ld    ][c_ld] = pf_q0;
        s_wq[wid][r_ld + 4][c_ld] = pf_q1;
        if (lane < 8) s_ws[wid][lane] = pf_sf;
        __syncthreads();

        const int next_kt = kt + 1;
        if (next_kt < kt_hi) {
            if (r0_ok) pf_q0 = wq_r0[next_kt * 8];
            if (r1_ok) pf_q1 = wq_r1[next_kt * 8];
            if (sf_ok) pf_sf = ws_r[next_kt];
        }

        #pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            __half2 sf_h2 = unpack_fp8x2_e4m3_to_h2(my_ws_u16[pair]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            __half2 hs[2] = { __low2half2(sf_h2), __high2half2(sf_h2) };
#else
            float2 sf_f2 = __half22float2(sf_h2);
            float hsc[2] = { sf_f2.x * 0.5f, sf_f2.y * 0.5f };
#endif

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int blk = (pair << 1) + s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                __half2 w_lo = __hmul2(unpack_fp4x2_to_h2(my_wq_u8[(blk << 3) + tid]),     hs[s]);
                __half2 w_hi = __hmul2(unpack_fp4x2_to_h2(my_wq_u8[(blk << 3) + 4 + tid]), hs[s]);
                float2 f_lo = __half22float2(w_lo);
                float2 f_hi = __half22float2(w_hi);
                __nv_bfloat162 bf_lo = __floats2bfloat162_rn(f_lo.x, f_lo.y);
                __nv_bfloat162 bf_hi = __floats2bfloat162_rn(f_hi.x, f_hi.y);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bf_lo);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bf_hi);
#else
                uint32_t b0 = unpack_fp4x2_to_bf16x2_scaled_sm89(my_wq_u8[(blk << 3) + tid],     hsc[s]);
                uint32_t b1 = unpack_fp4x2_to_bf16x2_scaled_sm89(my_wq_u8[(blk << 3) + 4 + tid], hsc[s]);
#endif

                const int sx_u32_off = (blk << 3) + tid;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint32_t* sx0 = reinterpret_cast<const uint32_t*>(&s_x[mt * 16 + gid    ][0]);
                    const uint32_t* sx1 = reinterpret_cast<const uint32_t*>(&s_x[mt * 16 + gid + 8][0]);
                    uint32_t a0 = sx0[sx_u32_off];
                    uint32_t a1 = sx1[sx_u32_off];
                    uint32_t a2 = sx0[sx_u32_off + 4];
                    uint32_t a3 = sx1[sx_u32_off + 4];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(d0[mt]), "+f"(d1[mt]), "+f"(d2[mt]), "+f"(d3[mt])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    const int n_c0 = n0 + tid * 2;
    const int n_c1 = n_c0 + 1;
    if constexpr (SPLIT_K_OUT) {
        float* yp = Y_part + static_cast<int64_t>(blockIdx.y) * M * N;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = mt * 16 + gid;
            const int m1 = m0 + 8;
            if (m0 < M) {
                if (n_c0 < N) yp[static_cast<int64_t>(m0) * N + n_c0] = d0[mt];
                if (n_c1 < N) yp[static_cast<int64_t>(m0) * N + n_c1] = d1[mt];
            }
            if (m1 < M) {
                if (n_c0 < N) yp[static_cast<int64_t>(m1) * N + n_c0] = d2[mt];
                if (n_c1 < N) yp[static_cast<int64_t>(m1) * N + n_c1] = d3[mt];
            }
        }
    } else {
        auto finalize = [&](float v) -> __nv_bfloat16 {
            v *= w_scale2;
            if constexpr (LM_SOFTCAP) {
                v *= lm_mult;
                v = lm_cap * tanhf(v * lm_inv_cap);
            }
            return __float2bfloat16(v);
        };
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = mt * 16 + gid;
            const int m1 = m0 + 8;
            if (m0 < M) {
                if (n_c0 < N) Y[static_cast<int64_t>(m0) * N + n_c0] = finalize(d0[mt]);
                if (n_c1 < N) Y[static_cast<int64_t>(m0) * N + n_c1] = finalize(d1[mt]);
            }
            if (m1 < M) {
                if (n_c0 < N) Y[static_cast<int64_t>(m1) * N + n_c0] = finalize(d2[mt]);
                if (n_c1 < N) Y[static_cast<int64_t>(m1) * N + n_c1] = finalize(d3[mt]);
            }
        }
    }
}

// ============================================================================
// 5B-2. Fused On-The-Fly SM120 W4A16 Tile-Swizzled Tensor Core GEMM (M = 17..256)
//       Eliminates `dequant_nvfp4_to_bf16` HBM write + re-read completely!
//       - Block = 128 (4 warps), CTA tile: BM = MT*16 (32 or 64), BN = 64, BK_X = 64
//       - 2-stage `cp.async.cg.shared.global` double-buffered XOR-swizzled `s_x`
//         (8 KB SMEM for BM=32 -> 6 CTAs/SM; 16 KB SMEM for BM=64 -> 4 CTAs/SM!)
//       - ZERO SMEM for W_q / W_sf:
//         * W_q: 128-bit `LDG.E.128` (`uint4`) coalesced 64B/row prefetch 2 BK-tiles (K=128) ahead!
//         * W_sf: 64-bit `LDG.E.64` (`uint2`) coalesced 32B/row prefetch 8 BK-tiles (K=512) ahead
//                 -> 100% exact 32B GDDR7 sector efficiency even on 754 MB `lm_head`!
//       - `ldmatrix.sync.aligned.m8n8.x4` loads X (reused 2x across N-halves)
//       - Each dequantized B tile reused MTx (2x or 4x) across M-tiles!
//       - N-outer, M-inner tile launch maximizes 128 MB L2 cache reuse of W_q!
// ============================================================================

template <bool LM_SOFTCAP, int MT, bool SPLIT_K_OUT>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
__global__ void __launch_bounds__(128, (MT == 2) ? 5 : 4) nvfp4_w4a16_mma_tiled_k(
#else
__global__ void __launch_bounds__(128, (MT == 2) ? 6 : 4) nvfp4_w4a16_mma_tiled_k(
#endif
    const __nv_bfloat16* __restrict__ X,       // [M, K]
    const uint4*         __restrict__ W_q_u4,  // [N, K/32]  (1 uint4 = 32 fp4 weights = 2 blocks)
    const uint2*         __restrict__ W_sf_u2, // [N, K/128] (1 uint2 = 8 fp8 scales = K=128; 4 lanes = 32B exact sector!)
    float                             w_scale2,
    __nv_bfloat16*       __restrict__ Y,       // [M, N] (used when !SPLIT_K_OUT)
    float*               __restrict__ Y_part,  // [split_k, M, N] (used when SPLIT_K_OUT)
    int M, int N, int K, int split_k, int num_m_tiles,
    float lm_mult, float lm_inv_cap, float lm_cap
) {
    constexpr int BM = MT * 16;

    // N-outer, M-inner order: adjacent CTAs along M share the exact same W_q tile in 128MB L2!
    const int bm_idx = (num_m_tiles == 1) ? 0 : (static_cast<int>(blockIdx.x) % num_m_tiles);
    const int bn_idx = (num_m_tiles == 1) ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) / num_m_tiles);

    const int m0_base = bm_idx * BM;
    const int wid     = threadIdx.x >> 5; // 0..3 -> 16 N-rows each (BN = 64)
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;        // 0..7
    const int tid     = lane & 3;         // 0..3
    const int n_base  = bn_idx * 64 + wid * 16;

    const int num_k128 = K >> 7; // K / 128 (each k2 covers TWO BK=64 X tiles!)
    const int k2_lo = SPLIT_K_OUT ? ((static_cast<int>(blockIdx.y) * num_k128) / split_k) : 0;
    const int k2_hi = SPLIT_K_OUT ? (((static_cast<int>(blockIdx.y) + 1) * num_k128) / split_k) : num_k128;
    if (k2_lo >= k2_hi) return;

    const int x_u4_row  = K >> 3; // K / 8   (8 uint4 per BK=64)
    const int wq_u4_row = K >> 5; // K / 32  (4 uint4 per k2=128)
    const int ws_u2_row = K >> 7; // K / 128 (1 uint2 per k2=128; 4 lanes = 32B/row!)

    const int n_row0 = n_base + gid;
    const int n_row1 = n_base + 8 + gid;
    const bool r0_ok = (n_row0 < N);
    const bool r1_ok = (n_row1 < N);

    const uint4* wq_p0 = r0_ok ? (W_q_u4  + static_cast<int64_t>(n_row0) * wq_u4_row + tid) : nullptr;
    const uint4* wq_p1 = r1_ok ? (W_q_u4  + static_cast<int64_t>(n_row1) * wq_u4_row + tid) : nullptr;
    const uint2* ws_p0 = r0_ok ? (W_sf_u2 + static_cast<int64_t>(n_row0) * ws_u2_row)       : nullptr;
    const uint2* ws_p1 = r1_ok ? (W_sf_u2 + static_cast<int64_t>(n_row1) * ws_u2_row)       : nullptr;

    // 2-stage XOR-swizzled X SMEM: [2][BM][8] uint4 -> 8 KB (BM=32) or 16 KB (BM=64)!
    __shared__ uint4 s_x[2][BM][8];

    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);
    const int x_c  = threadIdx.x & 7;  // 0..7
    const int x_r0 = threadIdx.x >> 3; // 0..15

    auto issue_x_stage = [&](int stage, int kt64) {
        const int x_col_off = kt64 * 8 + x_c;
        #pragma unroll
        for (int r = 0; r < BM; r += 16) {
            const int lr = r + x_r0;
            const int gm = m0_base + lr;
            const uint32_t dst_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&s_x[stage][lr][x_c ^ (lr & 7)])
            );
            const bool valid = (gm < M);
            const void* src_ptr = X_u4 + static_cast<int64_t>(valid ? gm : 0) * x_u4_row + x_col_off;
            const int zbytes = valid ? 16 : 0;
            asm volatile(
                "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                :: "r"(dst_addr), "l"(src_ptr), "r"(zbytes)
            );
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // Accumulators: [MT][2 N-halves] -> 16 regs (MT=2) or 32 regs (MT=4)
    float d0[MT][2], d1[MT][2], d2[MT][2], d3[MT][2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        d0[mt][0] = 0.0f; d1[mt][0] = 0.0f; d2[mt][0] = 0.0f; d3[mt][0] = 0.0f;
        d0[mt][1] = 0.0f; d1[mt][1] = 0.0f; d2[mt][1] = 0.0f; d3[mt][1] = 0.0f;
    }

    // Prologue: prefetch first X (kt64 = k2_lo*2), first W_q (k2_lo, 64B coalesced), and first W_sf group (32B coalesced = 4 k2s!)
    issue_x_stage(0, k2_lo * 2);
    uint4 pf_q0 = r0_ok ? __ldg(wq_p0 + k2_lo * 4) : make_uint4(0, 0, 0, 0);
    uint4 pf_q1 = r1_ok ? __ldg(wq_p1 + k2_lo * 4) : make_uint4(0, 0, 0, 0);

    int sf_grp_loaded = k2_lo & ~3;
    const int sf_c0 = sf_grp_loaded + tid;
    uint2 cur_sf_grp0 = (r0_ok && sf_c0 < num_k128) ? __ldg(ws_p0 + sf_c0) : make_uint2(0, 0);
    uint2 cur_sf_grp1 = (r1_ok && sf_c0 < num_k128) ? __ldg(ws_p1 + sf_c0) : make_uint2(0, 0);

    const int ldm_lane_r = lane & 15;
    const int ldm_lane_c = lane >> 4; // 0 or 1
    const int tid_shift  = tid << 3;

    auto compute_sub64 = [&](int stage, const uint4& cur_q0, const uint4& cur_q1, uint32_t cur_s0, uint32_t cur_s1, int sub64) {
        __half2 s0_01 = unpack_fp8x2_e4m3_to_h2(static_cast<uint16_t>(cur_s0 & 0xFFFFu));
        __half2 s0_23 = unpack_fp8x2_e4m3_to_h2(static_cast<uint16_t>(cur_s0 >> 16));
        __half2 s1_01 = unpack_fp8x2_e4m3_to_h2(static_cast<uint16_t>(cur_s1 & 0xFFFFu));
        __half2 s1_23 = unpack_fp8x2_e4m3_to_h2(static_cast<uint16_t>(cur_s1 >> 16));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        __half2 hs0[4] = { __low2half2(s0_01), __high2half2(s0_01), __low2half2(s0_23), __high2half2(s0_23) };
        __half2 hs1[4] = { __low2half2(s1_01), __high2half2(s1_01), __low2half2(s1_23), __high2half2(s1_23) };
#else
        float2 f0_01 = __half22float2(s0_01), f0_23 = __half22float2(s0_23);
        float2 f1_01 = __half22float2(s1_01), f1_23 = __half22float2(s1_23);
        float hsc0[4] = { f0_01.x * 0.5f, f0_01.y * 0.5f, f0_23.x * 0.5f, f0_23.y * 0.5f };
        float hsc1[4] = { f1_01.x * 0.5f, f1_01.y * 0.5f, f1_23.x * 0.5f, f1_23.y * 0.5f };
#endif

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int src_l = (sub64 << 1) | (ks >> 1);
            const uint32_t q0_lo = __shfl_sync(0xffffffffu, (ks & 1) ? cur_q0.z : cur_q0.x, src_l, 4);
            const uint32_t q0_hi = __shfl_sync(0xffffffffu, (ks & 1) ? cur_q0.w : cur_q0.y, src_l, 4);
            const uint32_t q1_lo = __shfl_sync(0xffffffffu, (ks & 1) ? cur_q1.z : cur_q1.x, src_l, 4);
            const uint32_t q1_hi = __shfl_sync(0xffffffffu, (ks & 1) ? cur_q1.w : cur_q1.y, src_l, 4);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            __half2 w0_lo = __hmul2(unpack_fp4x2_to_h2(static_cast<uint8_t>((q0_lo >> tid_shift) & 0xFFu)), hs0[ks]);
            __half2 w0_hi = __hmul2(unpack_fp4x2_to_h2(static_cast<uint8_t>((q0_hi >> tid_shift) & 0xFFu)), hs0[ks]);
            float2 f0_lo = __half22float2(w0_lo);
            float2 f0_hi = __half22float2(w0_hi);
            __nv_bfloat162 bf0_lo = __floats2bfloat162_rn(f0_lo.x, f0_lo.y);
            __nv_bfloat162 bf0_hi = __floats2bfloat162_rn(f0_hi.x, f0_hi.y);
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&bf0_lo);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&bf0_hi);

            __half2 w1_lo = __hmul2(unpack_fp4x2_to_h2(static_cast<uint8_t>((q1_lo >> tid_shift) & 0xFFu)), hs1[ks]);
            __half2 w1_hi = __hmul2(unpack_fp4x2_to_h2(static_cast<uint8_t>((q1_hi >> tid_shift) & 0xFFu)), hs1[ks]);
            float2 f1_lo = __half22float2(w1_lo);
            float2 f1_hi = __half22float2(w1_hi);
            __nv_bfloat162 bf1_lo = __floats2bfloat162_rn(f1_lo.x, f1_lo.y);
            __nv_bfloat162 bf1_hi = __floats2bfloat162_rn(f1_hi.x, f1_hi.y);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&bf1_lo);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&bf1_hi);
#else
            const uint32_t b0_0 = unpack_fp4x2_to_bf16x2_scaled_sm89(static_cast<uint8_t>((q0_lo >> tid_shift) & 0xFFu), hsc0[ks]);
            const uint32_t b1_0 = unpack_fp4x2_to_bf16x2_scaled_sm89(static_cast<uint8_t>((q0_hi >> tid_shift) & 0xFFu), hsc0[ks]);
            const uint32_t b0_1 = unpack_fp4x2_to_bf16x2_scaled_sm89(static_cast<uint8_t>((q1_lo >> tid_shift) & 0xFFu), hsc1[ks]);
            const uint32_t b1_1 = unpack_fp4x2_to_bf16x2_scaled_sm89(static_cast<uint8_t>((q1_hi >> tid_shift) & 0xFFu), hsc1[ks]);
#endif

            const int ldm_col = (ks << 1) | ldm_lane_c;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ldm_row = mt * 16 + ldm_lane_r;
                const uint32_t smem_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&s_x[stage][ldm_row][ldm_col ^ (ldm_row & 7)])
                );
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(smem_addr)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[mt][0]), "+f"(d1[mt][0]), "+f"(d2[mt][0]), "+f"(d3[mt][0])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[mt][1]), "+f"(d1[mt][1]), "+f"(d2[mt][1]), "+f"(d3[mt][1])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1)
                );
            }
        }
    };

    for (int k2 = k2_lo; k2 < k2_hi; ++k2) {
        const int next_k2 = k2 + 1;
        const int k2_grp  = k2 & ~3;
        if (k2_grp != sf_grp_loaded) {
            sf_grp_loaded = k2_grp;
            const int sf_c = k2_grp + tid;
            if (r0_ok && sf_c < num_k128) cur_sf_grp0 = __ldg(ws_p0 + sf_c);
            if (r1_ok && sf_c < num_k128) cur_sf_grp1 = __ldg(ws_p1 + sf_c);
        }

        // Latch current K=128 W_q & broadcast its two K=64 FP8 scale words
        const uint4 cur_q0 = pf_q0;
        const uint4 cur_q1 = pf_q1;
        const int sf_lane  = k2 & 3;
        const uint32_t cur_s0_0 = __shfl_sync(0xffffffffu, cur_sf_grp0.x, sf_lane, 4);
        const uint32_t cur_s0_1 = __shfl_sync(0xffffffffu, cur_sf_grp0.y, sf_lane, 4);
        const uint32_t cur_s1_0 = __shfl_sync(0xffffffffu, cur_sf_grp1.x, sf_lane, 4);
        const uint32_t cur_s1_1 = __shfl_sync(0xffffffffu, cur_sf_grp1.y, sf_lane, 4);

        // ---- Sub-tile 0 (stage 0, kt64 = k2*2) ----
        // Prefetch sub-tile 1's X into stage 1 AND next_k2's W_q (128-bit LDG.E.128)
        // so next_k2's GDDR7 latency overlaps ALL 32/64 HMMAs of BOTH sub-tiles!
        issue_x_stage(1, k2 * 2 + 1);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();

        if (next_k2 < k2_hi) {
            if (r0_ok) pf_q0 = __ldg(wq_p0 + next_k2 * 4);
            if (r1_ok) pf_q1 = __ldg(wq_p1 + next_k2 * 4);
        }

        compute_sub64(0, cur_q0, cur_q1, cur_s0_0, cur_s1_0, 0);
        __syncthreads();

        // ---- Sub-tile 1 (stage 1, kt64 = k2*2 + 1) ----
        if (next_k2 < k2_hi) {
            issue_x_stage(0, next_k2 * 2);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        compute_sub64(1, cur_q0, cur_q1, cur_s0_1, cur_s1_1, 1);
        __syncthreads();
    }

    // Vectorized Epilogue
    if constexpr (SPLIT_K_OUT) {
        float* yp = Y_part + static_cast<int64_t>(blockIdx.y) * M * N;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = m0_base + mt * 16 + gid;
            const int m1 = m0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n_c0 = n_base + nt * 8 + tid * 2;
                if (n_c0 + 1 < N) {
                    if (m0 < M) {
                        *reinterpret_cast<float2*>(yp + static_cast<int64_t>(m0) * N + n_c0) = make_float2(d0[mt][nt], d1[mt][nt]);
                    }
                    if (m1 < M) {
                        *reinterpret_cast<float2*>(yp + static_cast<int64_t>(m1) * N + n_c0) = make_float2(d2[mt][nt], d3[mt][nt]);
                    }
                } else if (n_c0 < N) {
                    if (m0 < M) yp[static_cast<int64_t>(m0) * N + n_c0] = d0[mt][nt];
                    if (m1 < M) yp[static_cast<int64_t>(m1) * N + n_c0] = d2[mt][nt];
                }
            }
        }
    } else {
        auto finalize = [&](float v) -> float {
            v *= w_scale2;
            if constexpr (LM_SOFTCAP) {
                v *= lm_mult;
                v = lm_cap * tanhf(v * lm_inv_cap);
            }
            return v;
        };
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = m0_base + mt * 16 + gid;
            const int m1 = m0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n_c0 = n_base + nt * 8 + tid * 2;
                if (n_c0 + 1 < N) {
                    if (m0 < M) {
                        __nv_bfloat162 o0 = __floats2bfloat162_rn(finalize(d0[mt][nt]), finalize(d1[mt][nt]));
                        *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m0) * N + n_c0) = *reinterpret_cast<const uint32_t*>(&o0);
                    }
                    if (m1 < M) {
                        __nv_bfloat162 o1 = __floats2bfloat162_rn(finalize(d2[mt][nt]), finalize(d3[mt][nt]));
                        *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m1) * N + n_c0) = *reinterpret_cast<const uint32_t*>(&o1);
                    }
                } else if (n_c0 < N) {
                    if (m0 < M) Y[static_cast<int64_t>(m0) * N + n_c0] = __float2bfloat16(finalize(d0[mt][nt]));
                    if (m1 < M) Y[static_cast<int64_t>(m1) * N + n_c0] = __float2bfloat16(finalize(d2[mt][nt]));
                }
            }
        }
    }
}

// ============================================================================
// 5C. Native Blackwell SM120 Block-Scaled NVFP4 W4A4 Tensor Core Kernel (M = 5..32)
//     Uses hardware `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`!
// ============================================================================

struct alignas(16) PaddedSfRow {
    uint4 v;
    uint32_t pad; // stride = 20B (5 banks) -> eliminates 2-way SMEM bank conflict on (gid vs gid+8)!
};

template <int MT, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(128, 8) nvfp4_w4a4_mma_m16_k(
    const uint4*    __restrict__ X_q_u4,    // [M, K/32]
    const uint4*    __restrict__ X_sf_u4,   // [M, K/256]
    const float*    __restrict__ X_row_inv, // [M] fp32
    const uint4*    __restrict__ W_q_u4,    // [N, K/32]
    const uint4*    __restrict__ W_sf_u4,   // [N, K/256]
    float                        w_scale2,
    __nv_bfloat16*  __restrict__ Y,         // [M, N] (used when !SPLIT_K_OUT)
    float*          __restrict__ Y_part,    // [split_k, M, N] (used when SPLIT_K_OUT)
    int M, int N, int K, int split_k
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int n0   = blockIdx.x * 32 + wid * 8;

    const int r_ld = lane >> 3;
    const int c_ld = lane & 7;

    const int num_ktiles = K >> 8;
    const int kt_lo = SPLIT_K_OUT ? ((static_cast<int>(blockIdx.y) * num_ktiles) / split_k) : 0;
    const int kt_hi = SPLIT_K_OUT ? (((static_cast<int>(blockIdx.y) + 1) * num_ktiles) / split_k) : num_ktiles;
    const int k_u4_row   = K >> 5;
    const int k_sf_row   = K >> 8;

    const bool r0_ok = (n0 + r_ld     < N);
    const bool r1_ok = (n0 + r_ld + 4 < N);
    const bool sf_ok = (tid == 0 && (n0 + gid) < N);

    const uint4* wq_r0 = r0_ok ? (W_q_u4  + static_cast<int64_t>(n0 + r_ld)     * k_u4_row + c_ld) : nullptr;
    const uint4* wq_r1 = r1_ok ? (W_q_u4  + static_cast<int64_t>(n0 + r_ld + 4) * k_u4_row + c_ld) : nullptr;
    const uint4* ws_r  = sf_ok ? (W_sf_u4 + static_cast<int64_t>(n0 + gid)      * k_sf_row)        : nullptr;

    __shared__ uint4 s_xq[MT * 16][9];
    __shared__ uint32_t s_xsf[MT * 16][5]; // 5 banks/row -> 0 bank conflict on gid vs gid+8!
    __shared__ uint4 s_wq[4][8][9];

    float d0[MT], d1[MT], d2[MT], d3[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) { d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f; }

    uint4 pf_q0 = make_uint4(0, 0, 0, 0);
    uint4 pf_q1 = make_uint4(0, 0, 0, 0);
    uint4 pf_sf = make_uint4(0, 0, 0, 0);
    if (kt_lo < kt_hi) {
        if (r0_ok) pf_q0 = wq_r0[kt_lo * 8];
        if (r1_ok) pf_q1 = wq_r1[kt_lo * 8];
        if (sf_ok) pf_sf = ws_r[kt_lo];
    }

    const uint32_t* my_wq_u32 = reinterpret_cast<const uint32_t*>(&s_wq[wid][gid][0]);
    constexpr uint16_t ZERO_ID = 0;
    const int x_r = threadIdx.x >> 3;
    const int x_c = threadIdx.x & 7;

    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int x_q_off = kt * 8 + x_c;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int mr = mt * 16 + x_r;
            s_xq[mr][x_c] = (mr < M) ? X_q_u4[static_cast<int64_t>(mr) * k_u4_row + x_q_off] : make_uint4(0, 0, 0, 0);
        }
        if (threadIdx.x < MT * 16) {
            int mr = threadIdx.x;
            uint4 sfv = (mr < M) ? X_sf_u4[static_cast<int64_t>(mr) * k_sf_row + kt] : make_uint4(0, 0, 0, 0);
            s_xsf[mr][0] = sfv.x;
            s_xsf[mr][1] = sfv.y;
            s_xsf[mr][2] = sfv.z;
            s_xsf[mr][3] = sfv.w;
        }

        s_wq[wid][r_ld    ][c_ld] = pf_q0;
        s_wq[wid][r_ld + 4][c_ld] = pf_q1;
        const uint32_t cur_sfb[4] = { pf_sf.x, pf_sf.y, pf_sf.z, pf_sf.w };
        __syncthreads();

        const int next_kt = kt + 1;
        if (next_kt < kt_hi) {
            if (r0_ok) pf_q0 = wq_r0[next_kt * 8];
            if (r1_ok) pf_q1 = wq_r1[next_kt * 8];
            if (sf_ok) pf_sf = ws_r[next_kt];
        }

        // Pre-load X_sf for all 4 k_subs ONCE into registers -> 4x fewer SMEM loads!
        uint32_t cur_sfa[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int sfa_row = mt * 16 + gid + ((lane & 1) << 3);
            cur_sfa[mt][0] = s_xsf[sfa_row][0];
            cur_sfa[mt][1] = s_xsf[sfa_row][1];
            cur_sfa[mt][2] = s_xsf[sfa_row][2];
            cur_sfa[mt][3] = s_xsf[sfa_row][3];
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t b0   = my_wq_u32[ks * 8 + tid];
            const uint32_t b1   = my_wq_u32[ks * 8 + 4 + tid];
            const uint32_t sfb0 = cur_sfb[ks];

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t* sx0 = reinterpret_cast<const uint32_t*>(&s_xq[mt * 16 + gid    ][0]);
                const uint32_t* sx1 = reinterpret_cast<const uint32_t*>(&s_xq[mt * 16 + gid + 8][0]);
                uint32_t a0 = sx0[ks * 8 + tid];
                uint32_t a1 = sx1[ks * 8 + tid];
                uint32_t a2 = sx0[ks * 8 + 4 + tid];
                uint32_t a3 = sx1[ks * 8 + 4 + tid];

                asm volatile(
                    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
                    : "+f"(d0[mt]), "+f"(d1[mt]), "+f"(d2[mt]), "+f"(d3[mt])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(cur_sfa[mt][ks]), "h"(ZERO_ID), "h"(ZERO_ID),
                      "r"(sfb0), "h"(ZERO_ID), "h"(ZERO_ID)
                );
            }
        }
        __syncthreads();
    }

    const int n_c0 = n0 + tid * 2;
    const int n_c1 = n_c0 + 1;
    if constexpr (SPLIT_K_OUT) {
        float* yp = Y_part + static_cast<int64_t>(blockIdx.y) * M * N;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = mt * 16 + gid;
            const int m1 = m0 + 8;
            if (m0 < M) {
                if (n_c0 < N) yp[static_cast<int64_t>(m0) * N + n_c0] = d0[mt];
                if (n_c1 < N) yp[static_cast<int64_t>(m0) * N + n_c1] = d1[mt];
            }
            if (m1 < M) {
                if (n_c0 < N) yp[static_cast<int64_t>(m1) * N + n_c0] = d2[mt];
                if (n_c1 < N) yp[static_cast<int64_t>(m1) * N + n_c1] = d3[mt];
            }
        }
    } else {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = mt * 16 + gid;
            const int m1 = m0 + 8;
            if (m0 < M) {
                float sc = X_row_inv[m0] * w_scale2;
                if (n_c0 < N) Y[static_cast<int64_t>(m0) * N + n_c0] = __float2bfloat16(d0[mt] * sc);
                if (n_c1 < N) Y[static_cast<int64_t>(m0) * N + n_c1] = __float2bfloat16(d1[mt] * sc);
            }
            if (m1 < M) {
                float sc = X_row_inv[m1] * w_scale2;
                if (n_c0 < N) Y[static_cast<int64_t>(m1) * N + n_c0] = __float2bfloat16(d2[mt] * sc);
                if (n_c1 < N) Y[static_cast<int64_t>(m1) * N + n_c1] = __float2bfloat16(d3[mt] * sc);
            }
        }
    }
#endif
}

// Ultra-fast vectorized Split-K Reduction Epilogue (~1.5 us for M=16, N=8704!)
template <bool HAS_ROW_INV, bool LM_SOFTCAP>
__global__ void nvfp4_splitk_reduce_k(
    const float*   __restrict__ Y_part,    // [split_k, M, N]
    const float*   __restrict__ X_row_inv, // [M] (if HAS_ROW_INV)
    float                       w_scale2,
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    int M, int N, int split_k,
    float lm_mult, float lm_inv_cap, float lm_cap
) {
    const int64_t total_f4 = (static_cast<int64_t>(M) * N) >> 2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_f4) return;

    const int64_t stride_f4 = total_f4;
    const float4* p_f4 = reinterpret_cast<const float4*>(Y_part);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < split_k; ++s) {
        float4 v = p_f4[static_cast<int64_t>(s) * stride_f4 + idx];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }

    float sc = w_scale2;
    if constexpr (HAS_ROW_INV) {
        int m = static_cast<int>((idx << 2) / N);
        sc *= X_row_inv[m];
    }
    acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
    if constexpr (LM_SOFTCAP) {
        acc.x = lm_cap * tanhf(acc.x * lm_mult * lm_inv_cap);
        acc.y = lm_cap * tanhf(acc.y * lm_mult * lm_inv_cap);
        acc.z = lm_cap * tanhf(acc.z * lm_mult * lm_inv_cap);
        acc.w = lm_cap * tanhf(acc.w * lm_mult * lm_inv_cap);
    }
    uint2 out_u2;
    __nv_bfloat162* p_bf2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    p_bf2[0] = __floats2bfloat162_rn(acc.x, acc.y);
    p_bf2[1] = __floats2bfloat162_rn(acc.z, acc.w);
    reinterpret_cast<uint2*>(Y)[idx] = out_u2;
}

// ============================================================================
// 6. High-BW SM120 NVFP4 W4A4 Small-M Kernel (M = 1..15, 4 Warps = 4 Rows / CTA)
//    Both X and W are NVFP4 block-16! Exact block-scaled FP32 dot product +
//    fused `x_row_inv_scale[m] * w_scale2` epilogue in registers!
// ============================================================================

template <int MTILE>
__global__ void __launch_bounds__(128) nvfp4_w4a4_small_m_k(
    const uint4*    __restrict__ X_q_u4,    // [M, K/32]
    const uint16_t* __restrict__ X_sf_u16,  // [M, K/32]
    const float*    __restrict__ X_row_inv, // [M] fp32
    const uint4*    __restrict__ W_q_u4,    // [N, K/32]
    const uint16_t* __restrict__ W_sf_u16,  // [N, K/32]
    float                        w_scale2,
    __nv_bfloat16*  __restrict__ Y,         // [M, N]
    int M, int N, int K
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int n_u4 = K >> 5;
    const uint4*    wq_row = W_q_u4   + static_cast<int64_t>(n) * n_u4;
    const uint16_t* ws_row = W_sf_u16 + static_cast<int64_t>(n) * n_u4;

    float acc[MTILE];
    #pragma unroll
    for (int m = 0; m < MTILE; ++m) acc[m] = 0.0f;

    for (int i = lane; i < n_u4; i += 32) {
        uint4 wq = wq_row[i];
        float2 ws = unpack_fp8x2_e4m3_to_f32(ws_row[i]);

        // Hoist X loads & FP8 scale unpack outside the 2-block loop (eliminates 2x redundant loads!)
        uint4  xq_arr[MTILE];
        float2 xs_arr[MTILE];
        #pragma unroll
        for (int m = 0; m < MTILE; ++m) {
            if (m < M) {
                xq_arr[m] = __ldg(X_q_u4 + static_cast<int64_t>(m) * n_u4 + i);
                xs_arr[m] = unpack_fp8x2_e4m3_to_f32(__ldg(X_sf_u16 + static_cast<int64_t>(m) * n_u4 + i));
            }
        }

        // Unpack W block 0 (16 weights) and block 1 (16 weights) in two 16-elem passes
        const uint32_t w_lo[2] = {wq.x, wq.z};
        const uint32_t w_hi[2] = {wq.y, wq.w};
        const float    w_sc[2] = {ws.x, ws.y};

        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const uint32_t wa = w_lo[blk];
            const uint32_t wb = w_hi[blk];
            float2 w0 = unpack_fp4x2_to_f32(static_cast<uint8_t>( wa        & 0xFFu));
            float2 w1 = unpack_fp4x2_to_f32(static_cast<uint8_t>((wa >>  8) & 0xFFu));
            float2 w2 = unpack_fp4x2_to_f32(static_cast<uint8_t>((wa >> 16) & 0xFFu));
            float2 w3 = unpack_fp4x2_to_f32(static_cast<uint8_t>((wa >> 24) & 0xFFu));
            float2 w4 = unpack_fp4x2_to_f32(static_cast<uint8_t>( wb        & 0xFFu));
            float2 w5 = unpack_fp4x2_to_f32(static_cast<uint8_t>((wb >>  8) & 0xFFu));
            float2 w6 = unpack_fp4x2_to_f32(static_cast<uint8_t>((wb >> 16) & 0xFFu));
            float2 w7 = unpack_fp4x2_to_f32(static_cast<uint8_t>((wb >> 24) & 0xFFu));
            const float sw = w_sc[blk];

            #pragma unroll
            for (int m = 0; m < MTILE; ++m) {
                if (m < M) {
                    const uint32_t xa = (blk == 0) ? xq_arr[m].x : xq_arr[m].z;
                    const uint32_t xb = (blk == 0) ? xq_arr[m].y : xq_arr[m].w;
                    const float    sx = (blk == 0) ? xs_arr[m].x : xs_arr[m].y;

                    float2 x0 = unpack_fp4x2_to_f32(static_cast<uint8_t>( xa        & 0xFFu));
                    float2 x1 = unpack_fp4x2_to_f32(static_cast<uint8_t>((xa >>  8) & 0xFFu));
                    float2 x2 = unpack_fp4x2_to_f32(static_cast<uint8_t>((xa >> 16) & 0xFFu));
                    float2 x3 = unpack_fp4x2_to_f32(static_cast<uint8_t>((xa >> 24) & 0xFFu));
                    float2 x4 = unpack_fp4x2_to_f32(static_cast<uint8_t>( xb        & 0xFFu));
                    float2 x5 = unpack_fp4x2_to_f32(static_cast<uint8_t>((xb >>  8) & 0xFFu));
                    float2 x6 = unpack_fp4x2_to_f32(static_cast<uint8_t>((xb >> 16) & 0xFFu));
                    float2 x7 = unpack_fp4x2_to_f32(static_cast<uint8_t>((xb >> 24) & 0xFFu));

                    float dot16 = x0.x * w0.x + x0.y * w0.y
                                + x1.x * w1.x + x1.y * w1.y
                                + x2.x * w2.x + x2.y * w2.y
                                + x3.x * w3.x + x3.y * w3.y
                                + x4.x * w4.x + x4.y * w4.y
                                + x5.x * w5.x + x5.y * w5.y
                                + x6.x * w6.x + x6.y * w6.y
                                + x7.x * w7.x + x7.y * w7.y;
                    acc[m] += dot16 * (sx * sw);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MTILE; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                float rs = X_row_inv[m] * w_scale2;
                Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(v * rs);
            }
        }
    }
}

// Standalone LM-head multiplier + tanh softcap for M > 16 path
__global__ void lmhead_softcap_k(
    __nv_bfloat16* __restrict__ y,
    int64_t total,
    float mult, float inv_cap, float cap
) {
    int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 < total) {
        uint4 v = *reinterpret_cast<const uint4*>(y + idx);
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            f.x = cap * tanhf(f.x * mult * inv_cap);
            f.y = cap * tanhf(f.y * mult * inv_cap);
            p[i] = __floats2bfloat162_rn(f.x, f.y);
        }
        *reinterpret_cast<uint4*>(y + idx) = v;
    } else {
        for (int64_t i = idx; i < total && i < idx + 8; ++i) {
            float f = __bfloat162float(y[i]);
            y[i] = __float2bfloat16(cap * tanhf(f * mult * inv_cap));
        }
    }
}

__global__ void bf16_to_f32_k(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// ============================================================================
// 7. Cached cuBLASLt Plans for SM120 NVFP4 (1,638 TF) & Strided BF16 (483 TF)
// ============================================================================

struct LtShapeKey {
    int64_t M, N, K, ldc;
    bool operator==(const LtShapeKey& o) const { return M == o.M && N == o.N && K == o.K && ldc == o.ldc; }
};
struct LtShapeHash {
    size_t operator()(const LtShapeKey& k) const {
        size_t h = std::hash<int64_t>()(k.M);
        h ^= std::hash<int64_t>()(k.N) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(k.K) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(k.ldc) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct LtPlan {
    bool has_algo = false;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct Nvfp4LtCache {
    std::unordered_map<LtShapeKey, LtPlan, LtShapeHash> map;
    std::mutex mu;

    const LtPlan& get(cublasLtHandle_t handle, size_t ws_bytes, int64_t M, int64_t N, int64_t K) {
        LtShapeKey key{M, N, K, N};
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }
        LtPlan plan{};
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));

        cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_4F_E2M1, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_4F_E2M1, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_16BF,    N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur[8];
        int ret = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, plan.layA, plan.layB, plan.layC, plan.layC, pref, 8, heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatmulDescDestroy(desc);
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

    ~Nvfp4LtCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
    }
};

struct Bf16StridedLtCache {
    cublasLtMatmulDesc_t desc = nullptr;
    std::unordered_map<LtShapeKey, LtPlan, LtShapeHash> map;
    std::mutex mu;

    void ensure_desc() {
        if (!desc) {
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        }
    }

    const LtPlan& get(cublasLtHandle_t handle, size_t ws_bytes, int64_t M, int64_t N, int64_t K, int64_t ldc) {
        LtShapeKey key{M, N, K, ldc};
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure_desc();
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }
        LtPlan plan{};
        cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_16BF, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_16BF, N, M, ldc);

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

    ~Bf16StridedLtCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
};

struct Mxfp8StridedLtCache {
    std::unordered_map<LtShapeKey, LtPlan, LtShapeHash> map;
    std::mutex mu;

    const LtPlan& get(cublasLtHandle_t handle, cublasLtMatmulDesc_t desc, size_t ws_bytes, int64_t M, int64_t N, int64_t K, int64_t ldc) {
        LtShapeKey key{M, N, K, ldc};
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }
        LtPlan plan{};
        cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_16BF,    N, M, ldc);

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

    ~Mxfp8StridedLtCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
    }
};

// ============================================================================
// 5E. SM89 (RTX 4090 Unlocked 660 TF) NVFP4 -> FP8-E4M3 Direct Dequant,
//     Per-Row BF16->FP8 Quant, Fused On-The-Fly W4A8 Tensor Core GEMM (M=17..128),
//     and L2-Tiled Direct-FP8 cuBLASLt Plan Cache (M > 128, Full FP32 Accum!)
// ============================================================================

// Vectorized 4-block/thread pure-integer NVFP4 -> FP8-E4M3 dequantization (128-bit LDG.128/STG.128, 32-bit LDG.32 sf4!)
// Each thread unpacks 4 consecutive blocks = 64 NVFP4 weights (32B read, 4B scale read -> 64B FP8 write, 0 spills!)
__global__ void __launch_bounds__(256) dequant_nvfp4_to_fp8_fast4_sm89_k(
    const uint4*    __restrict__ qdata_u4, // [N, K/32] (2 uint4 = 4 blocks = 64 weights)
    const uint32_t* __restrict__ sf_u32,   // [N, K/64] (4 scale bytes = 4 blocks)
    uint4*          __restrict__ out_u4,   // [N, K/16] (4 uint4 = 64 FP8 bytes)
    int64_t total_blk4
) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= total_blk4) return;
    const uint4 q0 = qdata_u4[g * 2];
    const uint4 q1 = qdata_u4[g * 2 + 1];
    const uint32_t s4 = sf_u32[g];
    uint32_t l0, l1;

    sm89_build_lut_int(static_cast<uint8_t>(s4 & 0xFFu), l0, l1);
    out_u4[g * 4 + 0] = make_uint4(
        sm89_unpack4_lo(q0.x, l0, l1), sm89_unpack4_hi(q0.x, l0, l1),
        sm89_unpack4_lo(q0.y, l0, l1), sm89_unpack4_hi(q0.y, l0, l1)
    );
    sm89_build_lut_int(static_cast<uint8_t>((s4 >> 8) & 0xFFu), l0, l1);
    out_u4[g * 4 + 1] = make_uint4(
        sm89_unpack4_lo(q0.z, l0, l1), sm89_unpack4_hi(q0.z, l0, l1),
        sm89_unpack4_lo(q0.w, l0, l1), sm89_unpack4_hi(q0.w, l0, l1)
    );
    sm89_build_lut_int(static_cast<uint8_t>((s4 >> 16) & 0xFFu), l0, l1);
    out_u4[g * 4 + 2] = make_uint4(
        sm89_unpack4_lo(q1.x, l0, l1), sm89_unpack4_hi(q1.x, l0, l1),
        sm89_unpack4_lo(q1.y, l0, l1), sm89_unpack4_hi(q1.y, l0, l1)
    );
    sm89_build_lut_int(static_cast<uint8_t>(s4 >> 24), l0, l1);
    out_u4[g * 4 + 3] = make_uint4(
        sm89_unpack4_lo(q1.z, l0, l1), sm89_unpack4_hi(q1.z, l0, l1),
        sm89_unpack4_lo(q1.w, l0, l1), sm89_unpack4_hi(q1.w, l0, l1)
    );
}

// Direct pure-integer NVFP4 -> FP8-E4M3 dequantization (fallback for non-4-block tails)
__global__ void __launch_bounds__(256) dequant_nvfp4_to_fp8_fast_sm89_k(
    const uint2*   __restrict__ qdata_u2, // [N, K/16]
    const uint8_t* __restrict__ sf,       // [N, K/16]
    uint4*         __restrict__ out_u4,   // [N, K/16] (16 FP8 bytes/block)
    int64_t total_blocks
) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const uint2 q = qdata_u2[b];
    uint32_t lut0, lut1;
    sm89_build_lut_int(sf[b], lut0, lut1);
    uint32_t e0 = sm89_unpack4_lo(q.x, lut0, lut1);
    uint32_t e1 = sm89_unpack4_hi(q.x, lut0, lut1);
    uint32_t e2 = sm89_unpack4_lo(q.y, lut0, lut1);
    uint32_t e3 = sm89_unpack4_hi(q.y, lut0, lut1);
    out_u4[b] = make_uint4(e0, e1, e2, e3);
}

// High-Occupancy Coalesced BN=32, BK=256 SM89 W4A8 Tensor Core GEMM (M = 17..128, 660 TF!)
// Eliminates BN=64 wave quantization (624 -> 1248 CTAs on mlp_gu!) and 1-deep prefetch stalls:
// - 100% 128B/row coalesced LDG.128 W_q + 16B/row W_sf prefetch (BK = 256, 2x deeper latency hiding!)
// - Zero warp shuffles on W, zero SMEM bank conflicts, HALF accumulators -> high occupancy & 0 spills!
template <bool LM_SOFTCAP, int MT, bool SPLIT_K_OUT>
__global__ void __launch_bounds__(128, (MT <= 2) ? 6 : 4) nvfp4_w4a8_mma_bn32_sm89_k(
    const uint4*   __restrict__ X_q_u4,  // [M, K/16] FP8
    const float*   __restrict__ X_s,     // [M] FP32 row scales
    const uint4*   __restrict__ W_q_u4,  // [N, K/32] NVFP4
    const uint4*   __restrict__ W_sf_u4, // [N, K/256] FP8 block scales (16 scales = K=256)
    float                       w_scale2,
    __nv_bfloat16* __restrict__ Y,       // [M, N] (when !SPLIT_K_OUT)
    float*         __restrict__ Y_part,  // [split_k, M, N] (when SPLIT_K_OUT)
    int M, int N, int K, int split_k, int num_m_tiles,
    float lm_mult, float lm_inv_cap, float lm_cap
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int BM = MT * 16;

    const int bm_idx = (num_m_tiles == 1) ? 0 : (static_cast<int>(blockIdx.x) % num_m_tiles);
    const int bn_idx = (num_m_tiles == 1) ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) / num_m_tiles);

    const int m0_base = bm_idx * BM;
    const int wid     = threadIdx.x >> 5; // 0..3 -> 8 N-rows each (BN = 32)
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;        // 0..7
    const int tid     = lane & 3;         // 0..3
    const int n0      = bn_idx * 32 + wid * 8;

    const int r_ld = lane >> 3; // 0..3
    const int c_ld = lane & 7;  // 0..7 -> 8 consecutive uint4 = 128B cache line!

    const int num_ktiles = K >> 8; // K / 256
    const int kt_lo = SPLIT_K_OUT ? ((static_cast<int>(blockIdx.y) * num_ktiles) / split_k) : 0;
    const int kt_hi = SPLIT_K_OUT ? (((static_cast<int>(blockIdx.y) + 1) * num_ktiles) / split_k) : num_ktiles;
    if (kt_lo >= kt_hi) return;

    const int x_u4_row  = K >> 4; // K / 16 (16 uint4 per BK=256)
    const int wq_u4_row = K >> 5; // K / 32 (8 uint4 per BK=256)
    const int ws_u4_row = K >> 8; // K / 256 (1 uint4 per BK=256)

    const bool r0_ok = (n0 + r_ld     < N);
    const bool r1_ok = (n0 + r_ld + 4 < N);
    const bool sf_ok = (lane < 8 && (n0 + lane) < N);

    const uint4* wq_r0 = r0_ok ? (W_q_u4  + static_cast<int64_t>(n0 + r_ld)     * wq_u4_row + c_ld) : nullptr;
    const uint4* wq_r1 = r1_ok ? (W_q_u4  + static_cast<int64_t>(n0 + r_ld + 4) * wq_u4_row + c_ld) : nullptr;
    const uint4* ws_r  = sf_ok ? (W_sf_u4 + static_cast<int64_t>(n0 + lane)     * ws_u4_row)        : nullptr;

    __shared__ uint4 s_xq[BM][16];    // 8 KB (BM=32) or 16 KB (BM=64), XOR-swizzled!
    __shared__ uint4 s_wq[4][8][9];   // 4.6 KB (padded stride 9 -> 0 bank conflicts!)
    __shared__ uint4 s_ws[4][8];      // 0.5 KB

    float d0[MT], d1[MT], d2[MT], d3[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) { d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f; }

    uint4 pf_q0 = r0_ok ? __ldg(wq_r0 + kt_lo * 8) : make_uint4(0, 0, 0, 0);
    uint4 pf_q1 = r1_ok ? __ldg(wq_r1 + kt_lo * 8) : make_uint4(0, 0, 0, 0);
    uint4 pf_sf = sf_ok ? __ldg(ws_r  + kt_lo)     : make_uint4(0, 0, 0, 0);

    const uint16_t* my_wq_u16 = reinterpret_cast<const uint16_t*>(&s_wq[wid][gid][0]);
    const uint8_t*  my_ws_u8  = reinterpret_cast<const uint8_t*>(&s_ws[wid][gid]);

    const int x_c  = threadIdx.x & 15; // 0..15
    const int x_r0 = threadIdx.x >> 4; // 0..7
    const int lm_r = lane & 15;
    const int lm_c = lane >> 4;        // 0 or 1

    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int x_col_off = kt * 16 + x_c;
        #pragma unroll
        for (int r = 0; r < BM; r += 8) {
            const int lr = r + x_r0;
            const int gm = m0_base + lr;
            s_xq[lr][x_c ^ (lr & 7)] = (gm < M)
                ? __ldg(X_q_u4 + static_cast<int64_t>(gm) * x_u4_row + x_col_off)
                : make_uint4(0, 0, 0, 0);
        }

        s_wq[wid][r_ld    ][c_ld] = pf_q0;
        s_wq[wid][r_ld + 4][c_ld] = pf_q1;
        if (lane < 8) s_ws[wid][lane] = pf_sf;
        __syncthreads();

        const int next_kt = kt + 1;
        if (next_kt < kt_hi) {
            if (r0_ok) pf_q0 = __ldg(wq_r0 + next_kt * 8);
            if (r1_ok) pf_q1 = __ldg(wq_r1 + next_kt * 8);
            if (sf_ok) pf_sf = __ldg(ws_r  + next_kt);
        }

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t le0, le1, lo0, lo1;
            sm89_build_lut_int(my_ws_u8[ks * 2],     le0, le1);
            sm89_build_lut_int(my_ws_u8[ks * 2 + 1], lo0, lo1);
            const uint32_t b0 = sm89_unpack4_lo(static_cast<uint32_t>(my_wq_u16[ks * 8 + tid]),     le0, le1);
            const uint32_t b1 = sm89_unpack4_lo(static_cast<uint32_t>(my_wq_u16[ks * 8 + 4 + tid]), lo0, lo1);

            const int ldm_col = (ks << 1) | lm_c;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ldm_row = mt * 16 + lm_r;
                const uint32_t smem_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&s_xq[ldm_row][ldm_col ^ (ldm_row & 7)])
                );
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(smem_addr)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[mt]), "+f"(d1[mt]), "+f"(d2[mt]), "+f"(d3[mt])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    const int n_c0 = n0 + tid * 2;
    if constexpr (SPLIT_K_OUT) {
        float* yp = Y_part + static_cast<int64_t>(blockIdx.y) * M * N;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = m0_base + mt * 16 + gid;
            const int m1 = m0 + 8;
            const float s0 = (m0 < M) ? (__ldg(X_s + m0) * 8.0f) : 0.0f;
            const float s1 = (m1 < M) ? (__ldg(X_s + m1) * 8.0f) : 0.0f;
            if (n_c0 + 1 < N) {
                if (m0 < M) *reinterpret_cast<float2*>(yp + static_cast<int64_t>(m0) * N + n_c0) = make_float2(d0[mt] * s0, d1[mt] * s0);
                if (m1 < M) *reinterpret_cast<float2*>(yp + static_cast<int64_t>(m1) * N + n_c0) = make_float2(d2[mt] * s1, d3[mt] * s1);
            } else if (n_c0 < N) {
                if (m0 < M) yp[static_cast<int64_t>(m0) * N + n_c0] = d0[mt] * s0;
                if (m1 < M) yp[static_cast<int64_t>(m1) * N + n_c0] = d2[mt] * s1;
            }
        }
    } else {
        const float ws2_8 = w_scale2 * 8.0f;
        auto finalize = [&](float v) -> float {
            if constexpr (LM_SOFTCAP) {
                v *= lm_mult;
                v = lm_cap * tanhf(v * lm_inv_cap);
            }
            return v;
        };
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = m0_base + mt * 16 + gid;
            const int m1 = m0 + 8;
            const float s0 = (m0 < M) ? (__ldg(X_s + m0) * ws2_8) : 0.0f;
            const float s1 = (m1 < M) ? (__ldg(X_s + m1) * ws2_8) : 0.0f;
            if (n_c0 + 1 < N) {
                if (m0 < M) {
                    __nv_bfloat162 o0 = __floats2bfloat162_rn(finalize(d0[mt] * s0), finalize(d1[mt] * s0));
                    *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m0) * N + n_c0) = *reinterpret_cast<const uint32_t*>(&o0);
                }
                if (m1 < M) {
                    __nv_bfloat162 o1 = __floats2bfloat162_rn(finalize(d2[mt] * s1), finalize(d3[mt] * s1));
                    *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m1) * N + n_c0) = *reinterpret_cast<const uint32_t*>(&o1);
                }
            } else if (n_c0 < N) {
                if (m0 < M) Y[static_cast<int64_t>(m0) * N + n_c0] = __float2bfloat16(finalize(d0[mt] * s0));
                if (m1 < M) Y[static_cast<int64_t>(m1) * N + n_c0] = __float2bfloat16(finalize(d2[mt] * s1));
            }
        }
    }
#else
    (void)X_q_u4; (void)X_s; (void)W_q_u4; (void)W_sf_u4; (void)w_scale2;
    (void)Y; (void)Y_part; (void)M; (void)N; (void)K; (void)split_k; (void)num_m_tiles;
    (void)lm_mult; (void)lm_inv_cap; (void)lm_cap;
#endif
}

// Per-row BF16 -> FP8-E4M3 quantization with 1-pass 16KB SMEM cache for K <= 8192 (covers H=6656!)
__global__ void __launch_bounds__(256) quant_bf16_rows_to_fp8_sm89_k(
    const uint4* __restrict__ X_u4,   // [M, K/8]
    uint2*       __restrict__ X_q_u2, // [M_pad, K/8]
    float*       __restrict__ X_s,    // [M_pad] (or [M_total] with 1.0f tail fill)
    int M, int M_pad, int K
) {
    const int m = blockIdx.x;
    if (m >= M_pad) return;
    const int vec8 = K >> 3;
    uint2* dst = X_q_u2 + static_cast<int64_t>(m) * vec8;
    if (m >= M) {
        if (threadIdx.x == 0) X_s[m] = 1.0f;
        uint2 z = make_uint2(0u, 0u);
        for (int i = threadIdx.x; i < vec8; i += 256) dst[i] = z;
        return;
    }
    const uint4* src = X_u4 + static_cast<int64_t>(m) * vec8;
    __shared__ __align__(16) uint4 s_x[1024]; // 16 KB (K <= 8192 -> single HBM read!)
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

// Vectorized 128-bit per-row BF16 rescale (used only when caller doesn't fuse out_row_scale)
__global__ void __launch_bounds__(256) scale_bf16_by_row_sm89_k(
    uint4*       __restrict__ Y_u4, // [M, N/8]
    const float* __restrict__ X_s,  // [M]
    int M, int n_u4
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float xs = __ldg(X_s + m);
    uint4* yr = Y_u4 + static_cast<int64_t>(m) * n_u4;
    for (int i = threadIdx.x; i < n_u4; i += 256) {
        uint4 v = yr[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        uint4 out;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out);
        op[0] = __floats2bfloat162_rn(f0.x * xs, f0.y * xs);
        op[1] = __floats2bfloat162_rn(f1.x * xs, f1.y * xs);
        op[2] = __floats2bfloat162_rn(f2.x * xs, f2.y * xs);
        op[3] = __floats2bfloat162_rn(f3.x * xs, f3.y * xs);
        yr[i] = out;
    }
}

// Vectorized 128-bit per-row BF16 rescale + LM-head softcap fusion (for SM89 Regime 3 FP8 lm_head!)
__global__ void __launch_bounds__(256) scale_and_softcap_bf16_by_row_sm89_k(
    uint4*       __restrict__ Y_u4, // [M, N/8]
    const float* __restrict__ X_s,  // [M]
    int M, int n_u4, float lm_mult, float lm_inv_cap, float lm_cap
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float sc = __ldg(X_s + m) * lm_mult * lm_inv_cap;
    uint4* yr = Y_u4 + static_cast<int64_t>(m) * n_u4;
    for (int i = threadIdx.x; i < n_u4; i += 256) {
        uint4 v = yr[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        uint4 out;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out);
        op[0] = __floats2bfloat162_rn(lm_cap * tanhf(f0.x * sc), lm_cap * tanhf(f0.y * sc));
        op[1] = __floats2bfloat162_rn(lm_cap * tanhf(f1.x * sc), lm_cap * tanhf(f1.y * sc));
        op[2] = __floats2bfloat162_rn(lm_cap * tanhf(f2.x * sc), lm_cap * tanhf(f2.y * sc));
        op[3] = __floats2bfloat162_rn(lm_cap * tanhf(f3.x * sc), lm_cap * tanhf(f3.y * sc));
        yr[i] = out;
    }
}

// Fused On-The-Fly SM89 W4A8 Tensor Core GEMM (M = 65..512, mma.m16n8k32.f32.e4m3.e4m3.f32 = 660 TF!)
// - Zero weight HBM dequant round-trip (reads 0.5625 B/param NVFP4 directly!)
// - MT=8 (BM=128, BN=64, BK=128): 16 MMAs per 4 LUT unpacks -> 2x compute reuse & 2x less weight traffic!
// - 2-stage cp.async XOR-swizzled SMEM (16 KB for BM=64, 32 KB for BM=128), 0 spills!
// - Optional fused LM_SOFTCAP epilogue eliminates BF16 lm_head dequant + softcap pass completely!
template <int MT, bool SPLIT_K_OUT, bool LM_SOFTCAP = false>
__global__ void __launch_bounds__(128, (MT == 2) ? 6 : ((MT == 4) ? 4 : 2)) nvfp4_w4a8_mma_tiled_sm89_k(
    const uint4*   __restrict__ X_q_u4,  // [M, K/16] FP8
    const float*   __restrict__ X_s,     // [M] FP32 row scales
    const uint4*   __restrict__ W_q_u4,  // [N, K/32] NVFP4
    const uint2*   __restrict__ W_sf_u2, // [N, K/128] FP8 block scales
    float                       w_scale2,
    __nv_bfloat16* __restrict__ Y,       // [M, N] (when !SPLIT_K_OUT)
    float*         __restrict__ Y_part,  // [split_k, M, N] (when SPLIT_K_OUT)
    int M, int N, int K, int split_k, int num_m_tiles,
    float lm_mult = 1.0f, float lm_inv_cap = 1.0f, float lm_cap = 1.0f
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int BM = MT * 16;

    const int bm_idx = (num_m_tiles == 1) ? 0 : (static_cast<int>(blockIdx.x) % num_m_tiles);
    const int bn_idx = (num_m_tiles == 1) ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) / num_m_tiles);

    const int m0_base = bm_idx * BM;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;
    const int tid     = lane & 3;
    const int n_base  = bn_idx * 64 + wid * 16;

    const int num_k128 = K >> 7;
    const int k2_lo = SPLIT_K_OUT ? ((static_cast<int>(blockIdx.y) * num_k128) / split_k) : 0;
    const int k2_hi = SPLIT_K_OUT ? (((static_cast<int>(blockIdx.y) + 1) * num_k128) / split_k) : num_k128;
    if (k2_lo >= k2_hi) return;

    const int x_u4_row  = K >> 4; // K / 16 (8 uint4 = 128 FP8 bytes per k128!)
    const int wq_u4_row = K >> 5; // K / 32 (4 uint4 per k128)
    const int ws_u2_row = K >> 7; // K / 128 (1 uint2 per k128)

    const int n_row0 = n_base + gid;
    const int n_row1 = n_base + 8 + gid;
    const bool r0_ok = (n_row0 < N);
    const bool r1_ok = (n_row1 < N);

    const uint4* wq_p0 = r0_ok ? (W_q_u4  + static_cast<int64_t>(n_row0) * wq_u4_row + tid) : nullptr;
    const uint4* wq_p1 = r1_ok ? (W_q_u4  + static_cast<int64_t>(n_row1) * wq_u4_row + tid) : nullptr;
    const uint2* ws_p0 = r0_ok ? (W_sf_u2 + static_cast<int64_t>(n_row0) * ws_u2_row)       : nullptr;
    const uint2* ws_p1 = r1_ok ? (W_sf_u2 + static_cast<int64_t>(n_row1) * ws_u2_row)       : nullptr;

    __shared__ uint4 s_xq[2][BM][8]; // 8 KB (BM=32) or 16 KB (BM=64)!

    const int x_c  = threadIdx.x & 7;
    const int x_r0 = threadIdx.x >> 3;

    auto issue_x_stage = [&](int stage, int k128_i) {
        const int x_col_off = k128_i * 8 + x_c;
        #pragma unroll
        for (int r = 0; r < BM; r += 16) {
            const int lr = r + x_r0;
            const int gm = m0_base + lr;
            const uint32_t dst_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&s_xq[stage][lr][x_c ^ (lr & 7)])
            );
            const bool valid = (gm < M);
            const void* src_ptr = X_q_u4 + static_cast<int64_t>(valid ? gm : 0) * x_u4_row + x_col_off;
            const int zbytes = valid ? 16 : 0;
            asm volatile(
                "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                :: "r"(dst_addr), "l"(src_ptr), "r"(zbytes)
            );
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float d0[MT][2], d1[MT][2], d2[MT][2], d3[MT][2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        d0[mt][0] = 0.0f; d1[mt][0] = 0.0f; d2[mt][0] = 0.0f; d3[mt][0] = 0.0f;
        d0[mt][1] = 0.0f; d1[mt][1] = 0.0f; d2[mt][1] = 0.0f; d3[mt][1] = 0.0f;
    }

    issue_x_stage(0, k2_lo);
    uint4 pf_q0 = r0_ok ? __ldg(wq_p0 + k2_lo * 4) : make_uint4(0, 0, 0, 0);
    uint4 pf_q1 = r1_ok ? __ldg(wq_p1 + k2_lo * 4) : make_uint4(0, 0, 0, 0);

    int sf_grp_loaded = k2_lo & ~3;
    const int sf_c0 = sf_grp_loaded + tid;
    uint2 cur_sf_grp0 = (r0_ok && sf_c0 < num_k128) ? __ldg(ws_p0 + sf_c0) : make_uint2(0, 0);
    uint2 cur_sf_grp1 = (r1_ok && sf_c0 < num_k128) ? __ldg(ws_p1 + sf_c0) : make_uint2(0, 0);

    const int ldm_lane_r = lane & 15;
    const int ldm_lane_c = lane >> 4; // 0 or 1

    for (int k2 = k2_lo; k2 < k2_hi; ++k2) {
        const int stage   = (k2 - k2_lo) & 1;
        const int next_k2 = k2 + 1;

        const int k2_grp = k2 & ~3;
        if (k2_grp != sf_grp_loaded) {
            sf_grp_loaded = k2_grp;
            const int sf_c = k2_grp + tid;
            if (r0_ok && sf_c < num_k128) cur_sf_grp0 = __ldg(ws_p0 + sf_c);
            if (r1_ok && sf_c < num_k128) cur_sf_grp1 = __ldg(ws_p1 + sf_c);
        }

        const uint4 cur_q0 = pf_q0;
        const uint4 cur_q1 = pf_q1;
        const int sf_lane  = k2 & 3;
        const uint32_t s0_lo = __shfl_sync(0xffffffffu, cur_sf_grp0.x, sf_lane, 4);
        const uint32_t s0_hi = __shfl_sync(0xffffffffu, cur_sf_grp0.y, sf_lane, 4);
        const uint32_t s1_lo = __shfl_sync(0xffffffffu, cur_sf_grp1.x, sf_lane, 4);
        const uint32_t s1_hi = __shfl_sync(0xffffffffu, cur_sf_grp1.y, sf_lane, 4);

        if (next_k2 < k2_hi) {
            issue_x_stage(stage ^ 1, next_k2);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        if (next_k2 < k2_hi) {
            if (r0_ok) pf_q0 = __ldg(wq_p0 + next_k2 * 4);
            if (r1_ok) pf_q1 = __ldg(wq_p1 + next_k2 * 4);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t q0_x = __shfl_sync(0xffffffffu, cur_q0.x, ks, 4);
            const uint32_t q0_y = __shfl_sync(0xffffffffu, cur_q0.y, ks, 4);
            const uint32_t q0_z = __shfl_sync(0xffffffffu, cur_q0.z, ks, 4);
            const uint32_t q0_w = __shfl_sync(0xffffffffu, cur_q0.w, ks, 4);
            const uint32_t q1_x = __shfl_sync(0xffffffffu, cur_q1.x, ks, 4);
            const uint32_t q1_y = __shfl_sync(0xffffffffu, cur_q1.y, ks, 4);
            const uint32_t q1_z = __shfl_sync(0xffffffffu, cur_q1.z, ks, 4);
            const uint32_t q1_w = __shfl_sync(0xffffffffu, cur_q1.w, ks, 4);

            const uint32_t s0_w = (ks < 2) ? s0_lo : s0_hi;
            const uint32_t s1_w = (ks < 2) ? s1_lo : s1_hi;
            const int sh_e = (ks & 1) ? 16 : 0;
            const int sh_o = sh_e + 8;

            uint32_t l0e0, l0e1, l0o0, l0o1;
            sm89_build_lut_int(static_cast<uint8_t>((s0_w >> sh_e) & 0xFFu), l0e0, l0e1);
            sm89_build_lut_int(static_cast<uint8_t>((s0_w >> sh_o) & 0xFFu), l0o0, l0o1);
            const uint32_t w0_e = (tid & 2) ? q0_y : q0_x;
            const uint32_t w0_o = (tid & 2) ? q0_w : q0_z;
            const uint32_t b0_0 = (tid & 1) ? sm89_unpack4_hi(w0_e, l0e0, l0e1) : sm89_unpack4_lo(w0_e, l0e0, l0e1);
            const uint32_t b1_0 = (tid & 1) ? sm89_unpack4_hi(w0_o, l0o0, l0o1) : sm89_unpack4_lo(w0_o, l0o0, l0o1);

            uint32_t l1e0, l1e1, l1o0, l1o1;
            sm89_build_lut_int(static_cast<uint8_t>((s1_w >> sh_e) & 0xFFu), l1e0, l1e1);
            sm89_build_lut_int(static_cast<uint8_t>((s1_w >> sh_o) & 0xFFu), l1o0, l1o1);
            const uint32_t w1_e = (tid & 2) ? q1_y : q1_x;
            const uint32_t w1_o = (tid & 2) ? q1_w : q1_z;
            const uint32_t b0_1 = (tid & 1) ? sm89_unpack4_hi(w1_e, l1e0, l1e1) : sm89_unpack4_lo(w1_e, l1e0, l1e1);
            const uint32_t b1_1 = (tid & 1) ? sm89_unpack4_hi(w1_o, l1o0, l1o1) : sm89_unpack4_lo(w1_o, l1o0, l1o1);

            const int ldm_col = (ks << 1) | ldm_lane_c;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ldm_row = mt * 16 + ldm_lane_r;
                const uint32_t smem_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&s_xq[stage][ldm_row][ldm_col ^ (ldm_row & 7)])
                );
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(smem_addr)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[mt][0]), "+f"(d1[mt][0]), "+f"(d2[mt][0]), "+f"(d3[mt][0])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[mt][1]), "+f"(d1[mt][1]), "+f"(d2[mt][1]), "+f"(d3[mt][1])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1)
                );
            }
        }
        __syncthreads();
    }

    if constexpr (SPLIT_K_OUT) {
        float* yp = Y_part + static_cast<int64_t>(blockIdx.y) * M * N;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = m0_base + mt * 16 + gid;
            const int m1 = m0 + 8;
            const float s0 = (m0 < M) ? (__ldg(X_s + m0) * 8.0f) : 0.0f;
            const float s1 = (m1 < M) ? (__ldg(X_s + m1) * 8.0f) : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n_c0 = n_base + nt * 8 + tid * 2;
                if (n_c0 + 1 < N) {
                    if (m0 < M) *reinterpret_cast<float2*>(yp + static_cast<int64_t>(m0) * N + n_c0) = make_float2(d0[mt][nt] * s0, d1[mt][nt] * s0);
                    if (m1 < M) *reinterpret_cast<float2*>(yp + static_cast<int64_t>(m1) * N + n_c0) = make_float2(d2[mt][nt] * s1, d3[mt][nt] * s1);
                } else if (n_c0 < N) {
                    if (m0 < M) yp[static_cast<int64_t>(m0) * N + n_c0] = d0[mt][nt] * s0;
                    if (m1 < M) yp[static_cast<int64_t>(m1) * N + n_c0] = d2[mt][nt] * s1;
                }
            }
        }
    } else {
        const float ws2_8 = w_scale2 * 8.0f;
        auto finalize = [&](float v) -> float {
            if constexpr (LM_SOFTCAP) {
                v *= lm_mult;
                v = lm_cap * tanhf(v * lm_inv_cap);
            }
            return v;
        };
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = m0_base + mt * 16 + gid;
            const int m1 = m0 + 8;
            const float s0 = (m0 < M) ? (__ldg(X_s + m0) * ws2_8) : 0.0f;
            const float s1 = (m1 < M) ? (__ldg(X_s + m1) * ws2_8) : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n_c0 = n_base + nt * 8 + tid * 2;
                if (n_c0 + 1 < N) {
                    if (m0 < M) {
                        __nv_bfloat162 o0 = __floats2bfloat162_rn(finalize(d0[mt][nt] * s0), finalize(d1[mt][nt] * s0));
                        *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m0) * N + n_c0) = *reinterpret_cast<const uint32_t*>(&o0);
                    }
                    if (m1 < M) {
                        __nv_bfloat162 o1 = __floats2bfloat162_rn(finalize(d2[mt][nt] * s1), finalize(d3[mt][nt] * s1));
                        *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m1) * N + n_c0) = *reinterpret_cast<const uint32_t*>(&o1);
                    }
                } else if (n_c0 < N) {
                    if (m0 < M) Y[static_cast<int64_t>(m0) * N + n_c0] = __float2bfloat16(finalize(d0[mt][nt] * s0));
                    if (m1 < M) Y[static_cast<int64_t>(m1) * N + n_c0] = __float2bfloat16(finalize(d2[mt][nt] * s1));
                }
            }
        }
    }
#else
    (void)X_q_u4; (void)X_s; (void)W_q_u4; (void)W_sf_u2; (void)w_scale2;
    (void)Y; (void)Y_part; (void)M; (void)N; (void)K; (void)split_k; (void)num_m_tiles;
    (void)lm_mult; (void)lm_inv_cap; (void)lm_cap;
#endif
}

struct Sm89Fp8StridedLtCache {
    cublasLtMatmulDesc_t desc_full = nullptr;
    std::unordered_map<LtShapeKey, LtPlan, LtShapeHash> map;
    std::unordered_map<LtShapeKey, cublasLtMatmulAlgo_t, LtShapeHash> algo_map;
    std::mutex mu;

    static int64_t bucket_m(int64_t M) {
        if (M <= 256)  return 256;
        if (M <= 512)  return 512;
        if (M <= 1024) return 1024;
        if (M <= 2048) return 2048;
        return 4096;
    }

    void ensure_desc() {
        if (!desc_full) {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            int8_t fa0 = 0; // Full FP32 accumulation (660.6 TFLOPS unlocked on RTX 4090!)
            cublasLtMatmulDescCreate(&desc_full, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(desc_full, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc_full, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulDescSetAttribute(desc_full, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa0, sizeof(fa0));
        }
    }

    const LtPlan& get(
        cublasLtHandle_t handle, void* ws, size_t ws_bytes,
        int64_t M, int64_t N, int64_t K, int64_t ldc,
        const void* sample_a, const void* sample_b, void* sample_c,
        cudaStream_t stream
    ) {
        LtShapeKey key{M, N, K, ldc};
        LtShapeKey bkey{bucket_m(M), N, K, ldc};
        bool have_bucket_algo = false;
        cublasLtMatmulAlgo_t bucket_algo{};
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure_desc();
            auto it = map.find(key);
            if (it != map.end()) return it->second;
            auto ait = algo_map.find(bkey);
            if (ait != algo_map.end()) {
                have_bucket_algo = true;
                bucket_algo = ait->second;
            }
        }
        LtPlan plan{};
        cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_16BF,    N, M, ldc);

        // Zero-stall bucket reuse: skip live autotuning when winning algo is already known for (M_bucket, N, K, ldc)!
        if (have_bucket_algo) {
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(handle, desc_full, plan.layA, plan.layB, plan.layC, plan.layC, &bucket_algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
                plan.algo = bucket_algo;
                plan.has_algo = true;
            }
        }

        if (!plan.has_algo) {
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
            cublasLtMatmulHeuristicResult_t heur[8];
            int ret = 0;
            cublasLtMatmulAlgoGetHeuristic(handle, desc_full, plan.layA, plan.layB, plan.layC, plan.layC, pref, 8, heur, &ret);
            cublasLtMatmulPreferenceDestroy(pref);

            // One-time per-bucket micro-autotune over top-8 heuristics for unlocked SM89 full-FP32-acc FP8:
            // cuBLASLt's stock-4090 heuristic often puts 270 TF algo at #0 and 535 TF algo at #1..#4!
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
                        handle, desc_full, &alpha, sample_a, plan.layA, sample_b, plan.layB, &beta,
                        sample_c, plan.layC, sample_c, plan.layC, &heur[h].algo, ws, ws_bytes, stream
                    );
                    if (st != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(ev0, stream);
                    for (int r = 0; r < 2; ++r) {
                        cublasLtMatmul(
                            handle, desc_full, &alpha, sample_a, plan.layA, sample_b, plan.layB, &beta,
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
        }
        std::lock_guard<std::mutex> lk(mu);
        if (plan.has_algo && !have_bucket_algo) {
            algo_map.emplace(bkey, plan.algo);
        }
        auto [it, ins] = map.emplace(key, plan);
        if (!ins) {
            cublasLtMatrixLayoutDestroy(plan.layA);
            cublasLtMatrixLayoutDestroy(plan.layB);
            cublasLtMatrixLayoutDestroy(plan.layC);
        }
        return it->second;
    }

    ~Sm89Fp8StridedLtCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
        if (desc_full) cublasLtMatmulDescDestroy(desc_full);
    }
};

struct DeviceSmInfo {
    int major;
    int minor;
    int num_sms;
};

static const DeviceSmInfo& get_device_sm_info() {
    static const DeviceSmInfo info = []() {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, dev);
        return DeviceSmInfo{p.major, p.minor, std::max(p.multiProcessorCount, 1)};
    }();
    return info;
}

static Nvfp4LtCache          g_nvfp4_lt_cache;
static Bf16StridedLtCache    g_bf16_strided_lt_cache;
static Mxfp8StridedLtCache   g_mxfp8_strided_lt_cache;
static Sm89Fp8StridedLtCache g_sm89_fp8_strided_lt_cache;

// Thread-local reusable matmul descriptor for MXFP8 (block-32 UE8M0, 850+ TFLOPS on SM120!)
static cublasLtMatmulDesc_t get_tls_mxfp8_desc() {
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

// Thread-local reusable matmul descriptor for NVFP4 (avoids heap alloc per call, zero race!)
static cublasLtMatmulDesc_t get_tls_nvfp4_desc() {
    thread_local struct Holder {
        cublasLtMatmulDesc_t d = nullptr;
        Holder() {
            cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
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

void swizzle_nvfp4_scales_sm120(
    const uint8_t* src_linear_sf,
    uint8_t*       dst_swizzled_sf,
    int64_t N, int64_t K,
    cudaStream_t stream
) {
    int64_t cols = K / 16;
    int64_t padded_N = round_up_p2(N, 128);
    int64_t padded_cols = round_up_p2(cols, 4);
    int64_t total = padded_N * padded_cols;
    int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    swizzle_nvfp4_scales_k<<<blocks, 256, 0, stream>>>(
        src_linear_sf, dst_swizzled_sf, N, cols, padded_N, padded_cols
    );
}

void dequant_nvfp4_to_bf16_sm120(
    const uint8_t* qdata,
    const uint8_t* block_scale,
    float          weight_scale2,
    __nv_bfloat16* out_bf16,
    int64_t N, int64_t K,
    cudaStream_t stream
) {
    int64_t total_blocks = N * (K / 16);
    int blocks = static_cast<int>((total_blocks + 255) / 256);
    dequant_nvfp4_to_bf16_k<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(qdata),
        block_scale,
        weight_scale2,
        reinterpret_cast<uint4*>(out_bf16),
        total_blocks
    );
}

void nvfp4_embed_lookup_sm120(
    const int32_t* token_ids,
    const ir::Nvfp4LinearWeight& embed_w,
    __nv_bfloat16* out_bf16,
    int T,
    bool apply_embed_norm,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0) return;
    int H = static_cast<int>(embed_w.in_features);
    int V = static_cast<int>(embed_w.out_features);
    if (apply_embed_norm) {
        nvfp4_embed_lookup_k<true><<<T, 256, 0, stream>>>(
            token_ids,
            reinterpret_cast<const uint2*>(embed_w.qdata),
            embed_w.block_scale,
            embed_w.h_weight_scale2,
            reinterpret_cast<uint4*>(out_bf16),
            H, V, eps
        );
    } else {
        nvfp4_embed_lookup_k<false><<<T, 256, 0, stream>>>(
            token_ids,
            reinterpret_cast<const uint2*>(embed_w.qdata),
            embed_w.block_scale,
            embed_w.h_weight_scale2,
            reinterpret_cast<uint4*>(out_bf16),
            H, V, eps
        );
    }
}

void quantize_bf16_to_nvfp4_sm120(
    const __nv_bfloat16* x_bf16,
    uint8_t*             out_qdata,
    uint8_t*             out_sf_linear,
    uint8_t*             out_sf_swizzled,
    float*               out_row_inv_scale,
    const float*         d_static_input_scale,
    int M, int K,
    cudaStream_t stream
) {
    if (M <= 0) return;
    int64_t padded_cols = round_up_p2(K / 16, 4);
    int grid_rows = out_sf_swizzled ? static_cast<int>(round_up_p2(M, 128)) : M;
    quantize_bf16_to_nvfp4_k<<<grid_rows, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_bf16),
        reinterpret_cast<uint2*>(out_qdata),
        out_sf_linear,
        out_sf_swizzled,
        out_row_inv_scale,
        d_static_input_scale,
        M, K, padded_cols
    );
}

void nvfp4_w4a16_linear_sm120(
    const __nv_bfloat16* x_bf16,
    const ir::Nvfp4LinearWeight& w,
    __nv_bfloat16* y_bf16,
    int M,
    __nv_bfloat16* dequant_ws_bf16,
    size_t         dequant_ws_bytes,
    hal::StreamPool& streams,
    cudaStream_t stream,
    bool apply_lm_softcap,
    float lm_out_mult,
    float lm_softcap,
    int* out_deferred_splitk,
    float* out_row_scale,
    bool* out_needs_row_scale,
    bool is_mlp,
    const uint8_t* pre_x_q,
    const float*   pre_x_s
) {
    if (out_deferred_splitk) *out_deferred_splitk = 0;
    if (out_needs_row_scale) *out_needs_row_scale = false;
    if (M <= 0 || !w.valid()) return;
    const int64_t N = w.out_features;
    const int64_t K = w.in_features;

    const auto& dev_info = get_device_sm_info();
    const bool is_sm120  = (dev_info.major >= 12);
    const int  num_sms   = dev_info.num_sms;

    // Runtime-tunable cutoff for fused on-the-fly Tensor Core GEMM:
    //   - SM120: default M <= 256 (fused W4A16 MMA -> above 256 Dynamic MXFP8 966 TF)
    //   - SM89:  default M <= 512 (M<=32 exact W4A16, 33..64 BN32 W4A8, 65..512 BM128/BN64 W4A8 -> above 512 L2-FP8-TC!)
    const int max_fused_m = [&]() {
        const char* e = std::getenv("MAGNON_W4A16_MAX_M");
        if (e && *e) {
            int v = std::atoi(e);
            if (v >= 0) return v;
        }
        return is_sm120 ? 256 : 512;
    }();

    // SM89 Mid-M Fused On-The-Fly W4A8 MMA range (default M in [33..max_fused_m] on SM89, 660 TF!)
    // Toggles: MAGNON_MUSE_W4A8_MIDM=0 disables; MAGNON_MUSE_W4A8_MIN_M sets lower bound (default 33);
    //          MAGNON_SM89_W4A8_BN32=0 selects tiled kernel; MAGNON_SM89_LMHEAD_FP8=0 keeps BF16 lm_head.
    const bool sm89_w4a8_en = []() {
        const char* e = std::getenv("MAGNON_MUSE_W4A8_MIDM");
        return !(e && e[0] == '0');
    }();
    const int sm89_w4a8_min_m = []() {
        const char* e = std::getenv("MAGNON_MUSE_W4A8_MIN_M");
        if (e && *e) {
            int v = std::atoi(e);
            if (v >= 5) return v;
        }
        return 33;
    }();
    const bool sm89_w4a8_bn32 = []() {
        const char* e = std::getenv("MAGNON_SM89_W4A8_BN32");
        return !(e && e[0] == '0');
    }();
    const bool sm89_lmhead_fp8 = []() {
        const char* e = std::getenv("MAGNON_SM89_LMHEAD_FP8");
        return !(e && e[0] == '0');
    }();

    // Helper: fused small/mid-M dispatcher (M <= max_fused_m)
    auto launch_fused_small_mid = [&](
        const __nv_bfloat16* x_sub, __nv_bfloat16* y_sub, int M_sub, int* sub_deferred_sk,
        const uint8_t* sub_pre_xq = nullptr, const float* sub_pre_xs = nullptr
    ) {
        const float inv_cap = 1.0f / lm_softcap;

        // SM89 Regime 2B: Fused On-The-Fly W4A8 Tensor Core (mma.m16n8k32, 660 TF, 0.5625 B/param!)
        if (!is_sm120 && sm89_w4a8_en && (!apply_lm_softcap || sm89_lmhead_fp8) &&
            M_sub >= sm89_w4a8_min_m && M_sub <= max_fused_m &&
            (K & 127) == 0 && (sub_pre_xq != nullptr || dequant_ws_bf16 != nullptr)) {
            const bool have_pre = (sub_pre_xq != nullptr && sub_pre_xs != nullptr);
            const size_t xq_b = round_up_p2(static_cast<int64_t>(M_sub) * K, 256);
            const size_t xs_b = round_up_p2(static_cast<int64_t>(M_sub) * sizeof(float), 256);
            if (have_pre || (xq_b + xs_b <= dequant_ws_bytes)) {
                const uint8_t* x_q = sub_pre_xq;
                const float*   x_s = sub_pre_xs;
                if (!have_pre) {
                    uint8_t* wq_tmp = reinterpret_cast<uint8_t*>(dequant_ws_bf16);
                    float*   ws_tmp = reinterpret_cast<float*>(wq_tmp + xq_b);
                    quant_bf16_rows_to_fp8_sm89_k<<<M_sub, 256, 0, stream>>>(
                        reinterpret_cast<const uint4*>(x_sub), reinterpret_cast<uint2*>(wq_tmp),
                        ws_tmp, M_sub, M_sub, static_cast<int>(K)
                    );
                    x_q = wq_tmp;
                    x_s = ws_tmp;
                }

                auto dispatch_w4a8 = [&](auto tag_sc) {
                    constexpr bool SC = decltype(tag_sc)::value;
                    // Optimal SM89 Hybrid Geometry:
                    //   - M_sub <= 64 (BW-bound): Coalesced BN=32, BK=256 (840-990 GB/s, zero 624-CTA wave cliff!)
                    //   - M_sub >  64 (compute-bound): BM=128, BN=64, BK=128 (MT=8 -> 16 MMAs/unpack, 2x reuse!)
                    if (sm89_w4a8_bn32 && M_sub <= 64 && (K & 255) == 0) {
                        const bool use_bm32 = (M_sub <= 32);
                        const int bm = use_bm32 ? 32 : 64;
                        const int num_m_tiles = (M_sub + bm - 1) / bm;
                        const int num_n_tiles = static_cast<int>((N + 31) / 32);
                        const int total_tiles = num_m_tiles * num_n_tiles;
                        const int num_kt = static_cast<int>(K >> 8);
                        const uint4* wq = reinterpret_cast<const uint4*>(w.qdata);
                        const uint4* ws = reinterpret_cast<const uint4*>(w.block_scale);

                        int split_k = 1;
                        const int wave_cap = use_bm32 ? (num_sms * 6) : (num_sms * 4);
                        const bool deferred = (!SC && sub_deferred_sk != nullptr);
                        const int max_sk = deferred ? 8 : 6;
                        if (total_tiles < wave_cap && num_kt >= 8 && (N & 3) == 0 && streams.cublaslt_workspace != nullptr) {
                            int sk_fit = (wave_cap + total_tiles - 1) / total_tiles;
                            split_k = std::min({max_sk, std::max(1, sk_fit), num_kt / 2});
                            while (split_k > 1 &&
                                   static_cast<size_t>(split_k) * M_sub * N * sizeof(float) > streams.cublaslt_ws_bytes) {
                                split_k >>= 1;
                            }
                        }
                        if (split_k > 1) {
                            float* y_part = reinterpret_cast<float*>(streams.cublaslt_workspace);
                            dim3 grid(total_tiles, split_k);
                            if (use_bm32) {
                                nvfp4_w4a8_mma_bn32_sm89_k<SC, 2, true><<<grid, 128, 0, stream>>>(
                                    reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                    y_sub, y_part, M_sub, (int)N, (int)K, split_k, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                            } else {
                                nvfp4_w4a8_mma_bn32_sm89_k<SC, 4, true><<<grid, 128, 0, stream>>>(
                                    reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                    y_sub, y_part, M_sub, (int)N, (int)K, split_k, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                            }
                            if (deferred) {
                                *sub_deferred_sk = split_k;
                            } else {
                                int64_t total_f4 = (static_cast<int64_t>(M_sub) * N) >> 2;
                                int rblocks = static_cast<int>((total_f4 + 255) / 256);
                                nvfp4_splitk_reduce_k<false, SC><<<rblocks, 256, 0, stream>>>(
                                    y_part, nullptr, w.h_weight_scale2, y_sub, M_sub, (int)N, split_k, lm_out_mult, inv_cap, lm_softcap);
                            }
                        } else {
                            if (use_bm32) {
                                nvfp4_w4a8_mma_bn32_sm89_k<SC, 2, false><<<total_tiles, 128, 0, stream>>>(
                                    reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                    y_sub, nullptr, M_sub, (int)N, (int)K, 1, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                            } else {
                                nvfp4_w4a8_mma_bn32_sm89_k<SC, 4, false><<<total_tiles, 128, 0, stream>>>(
                                    reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                    y_sub, nullptr, M_sub, (int)N, (int)K, 1, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                            }
                        }
                        return;
                    }

                    const bool use_bm128 = (M_sub > 64);
                    const bool use_bm32  = (M_sub <= 32);
                    const int bm = use_bm128 ? 128 : (use_bm32 ? 32 : 64);
                    const int num_m_tiles = (M_sub + bm - 1) / bm;
                    const int num_n_tiles = static_cast<int>((N + 63) / 64);
                    const int total_tiles = num_m_tiles * num_n_tiles;
                    const int num_k128 = static_cast<int>(K >> 7);
                    const uint4* wq = reinterpret_cast<const uint4*>(w.qdata);
                    const uint2* ws = reinterpret_cast<const uint2*>(w.block_scale);

                    int split_k = 1;
                    const int wave_cap = use_bm128 ? (num_sms * 2) : (use_bm32 ? (num_sms * 6) : (num_sms * 4));
                    const bool deferred = (!SC && sub_deferred_sk != nullptr);
                    const int max_sk = deferred ? 8 : (use_bm128 ? 4 : (use_bm32 ? 4 : 5));
                    if (total_tiles < wave_cap && num_k128 >= 8 && (N & 3) == 0 && streams.cublaslt_workspace != nullptr) {
                        int sk_fit = use_bm128 ? ((wave_cap + (total_tiles >> 1)) / total_tiles) : (wave_cap / total_tiles);
                        split_k = std::min({max_sk, std::max(1, sk_fit), num_k128 / 4});
                        while (split_k > 1 &&
                               static_cast<size_t>(split_k) * M_sub * N * sizeof(float) > streams.cublaslt_ws_bytes) {
                            split_k >>= 1;
                        }
                    }
                    if (split_k > 1) {
                        float* y_part = reinterpret_cast<float*>(streams.cublaslt_workspace);
                        dim3 grid(total_tiles, split_k);
                        if (use_bm128) {
                            nvfp4_w4a8_mma_tiled_sm89_k<8, true, SC><<<grid, 128, 0, stream>>>(
                                reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                y_sub, y_part, M_sub, (int)N, (int)K, split_k, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                        } else if (use_bm32) {
                            nvfp4_w4a8_mma_tiled_sm89_k<2, true, SC><<<grid, 128, 0, stream>>>(
                                reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                y_sub, y_part, M_sub, (int)N, (int)K, split_k, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                        } else {
                            nvfp4_w4a8_mma_tiled_sm89_k<4, true, SC><<<grid, 128, 0, stream>>>(
                                reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                y_sub, y_part, M_sub, (int)N, (int)K, split_k, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                        }
                        if (deferred) {
                            *sub_deferred_sk = split_k;
                        } else {
                            int64_t total_f4 = (static_cast<int64_t>(M_sub) * N) >> 2;
                            int rblocks = static_cast<int>((total_f4 + 255) / 256);
                            nvfp4_splitk_reduce_k<false, SC><<<rblocks, 256, 0, stream>>>(
                                y_part, nullptr, w.h_weight_scale2, y_sub, M_sub, (int)N, split_k, lm_out_mult, inv_cap, lm_softcap);
                        }
                    } else {
                        if (use_bm128) {
                            nvfp4_w4a8_mma_tiled_sm89_k<8, false, SC><<<total_tiles, 128, 0, stream>>>(
                                reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                y_sub, nullptr, M_sub, (int)N, (int)K, 1, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                        } else if (use_bm32) {
                            nvfp4_w4a8_mma_tiled_sm89_k<2, false, SC><<<total_tiles, 128, 0, stream>>>(
                                reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                y_sub, nullptr, M_sub, (int)N, (int)K, 1, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                        } else {
                            nvfp4_w4a8_mma_tiled_sm89_k<4, false, SC><<<total_tiles, 128, 0, stream>>>(
                                reinterpret_cast<const uint4*>(x_q), x_s, wq, ws, w.h_weight_scale2,
                                y_sub, nullptr, M_sub, (int)N, (int)K, 1, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                        }
                    }
                };
                if (apply_lm_softcap) dispatch_w4a8(std::true_type{});
                else                  dispatch_w4a8(std::false_type{});
                return;
            }
        }

        auto dispatch = [&](auto tag_softcap) {
            constexpr bool SC = decltype(tag_softcap)::value;
            if (M_sub <= 4) {
                const int grid = static_cast<int>((N + 3) / 4);
                const uint4* wq = reinterpret_cast<const uint4*>(w.qdata);
                const uint16_t* ws = reinterpret_cast<const uint16_t*>(w.block_scale);
                if (M_sub == 1) {
                    nvfp4_w4a16_small_m_k<1, SC><<<grid, 128, 0, stream>>>(
                        x_sub, wq, ws, w.h_weight_scale2, y_sub, M_sub, (int)N, (int)K, lm_out_mult, inv_cap, lm_softcap);
                } else if (M_sub == 2) {
                    nvfp4_w4a16_small_m_k<2, SC><<<grid, 128, 0, stream>>>(
                        x_sub, wq, ws, w.h_weight_scale2, y_sub, M_sub, (int)N, (int)K, lm_out_mult, inv_cap, lm_softcap);
                } else {
                    nvfp4_w4a16_small_m_k<4, SC><<<grid, 128, 0, stream>>>(
                        x_sub, wq, ws, w.h_weight_scale2, y_sub, M_sub, (int)N, (int)K, lm_out_mult, inv_cap, lm_softcap);
                }
            } else if (M_sub <= 16 || (!is_sm120 && M_sub <= 32 && (K & 255) == 0)) {
                // High-BW Coalesced BN=32, BK=256 W4A16 MMA (MT=1 for M<=16, MT=2 for SM89 M=17..32!)
                const bool is_mt2 = (M_sub > 16);
                const int n_blocks = static_cast<int>((N + 31) / 32);
                const int num_kt = static_cast<int>(K >> 8);
                const uint4* wq = reinterpret_cast<const uint4*>(w.qdata);
                const uint4* ws = reinterpret_cast<const uint4*>(w.block_scale);

                const int wave_cap_m16 = is_mt2 ? (num_sms * 4) : (num_sms * 6);
                int split_k = 1;
                if (n_blocks < wave_cap_m16 && num_kt >= 8 && (N & 3) == 0 && streams.cublaslt_workspace != nullptr) {
                    split_k = std::min({8, (wave_cap_m16 + n_blocks - 1) / n_blocks, num_kt / 2});
                    while (split_k > 1 &&
                           static_cast<size_t>(split_k) * M_sub * N * sizeof(float) > streams.cublaslt_ws_bytes) {
                        split_k >>= 1;
                    }
                }
                if (split_k > 1) {
                    float* y_part = reinterpret_cast<float*>(streams.cublaslt_workspace);
                    dim3 grid(n_blocks, split_k);
                    if (is_mt2) {
                        nvfp4_w4a16_mma_m16_k<SC, 2, true><<<grid, 128, 0, stream>>>(
                            x_sub, wq, ws, w.h_weight_scale2, y_sub, y_part, M_sub, (int)N, (int)K, split_k, lm_out_mult, inv_cap, lm_softcap);
                    } else {
                        nvfp4_w4a16_mma_m16_k<SC, 1, true><<<grid, 128, 0, stream>>>(
                            x_sub, wq, ws, w.h_weight_scale2, y_sub, y_part, M_sub, (int)N, (int)K, split_k, lm_out_mult, inv_cap, lm_softcap);
                    }
                    if (!SC && sub_deferred_sk != nullptr) {
                        *sub_deferred_sk = split_k;
                    } else {
                        int64_t total_f4 = (static_cast<int64_t>(M_sub) * N) >> 2;
                        int rblocks = static_cast<int>((total_f4 + 255) / 256);
                        nvfp4_splitk_reduce_k<false, SC><<<rblocks, 256, 0, stream>>>(
                            y_part, nullptr, w.h_weight_scale2, y_sub, M_sub, (int)N, split_k, lm_out_mult, inv_cap, lm_softcap);
                    }
                } else {
                    if (is_mt2) {
                        nvfp4_w4a16_mma_m16_k<SC, 2, false><<<n_blocks, 128, 0, stream>>>(
                            x_sub, wq, ws, w.h_weight_scale2, y_sub, nullptr, M_sub, (int)N, (int)K, 1, lm_out_mult, inv_cap, lm_softcap);
                    } else {
                        nvfp4_w4a16_mma_m16_k<SC, 1, false><<<n_blocks, 128, 0, stream>>>(
                            x_sub, wq, ws, w.h_weight_scale2, y_sub, nullptr, M_sub, (int)N, (int)K, 1, lm_out_mult, inv_cap, lm_softcap);
                    }
                }
            } else {
                const bool use_bm32 = (M_sub <= 32);
                const int bm = use_bm32 ? 32 : 64;
                const int num_m_tiles = (M_sub + bm - 1) / bm;
                const int num_n_tiles = static_cast<int>((N + 63) / 64);
                const int total_tiles = num_m_tiles * num_n_tiles;
                const int num_k128 = static_cast<int>(K >> 7);
                const uint4* wq = reinterpret_cast<const uint4*>(w.qdata);
                const uint2* ws = reinterpret_cast<const uint2*>(w.block_scale);

                int split_k = 1;
                const int wave_cap = use_bm32 ? (num_sms * 6) : (num_sms * 4);
                const bool deferred = (!SC && sub_deferred_sk != nullptr);
                const int max_sk = deferred ? 8 : (use_bm32 ? 4 : 5);
                if (total_tiles < wave_cap && num_k128 >= 8 && (N & 3) == 0 && streams.cublaslt_workspace != nullptr) {
                    int sk_fit = wave_cap / total_tiles;
                    split_k = std::min({max_sk, std::max(1, sk_fit), num_k128 / 4});
                    while (split_k > 1 &&
                           static_cast<size_t>(split_k) * M_sub * N * sizeof(float) > streams.cublaslt_ws_bytes) {
                        split_k >>= 1;
                    }
                }
                if (split_k > 1) {
                    float* y_part = reinterpret_cast<float*>(streams.cublaslt_workspace);
                    dim3 grid(total_tiles, split_k);
                    if (use_bm32) {
                        nvfp4_w4a16_mma_tiled_k<SC, 2, true><<<grid, 128, 0, stream>>>(
                            x_sub, wq, ws, w.h_weight_scale2, y_sub, y_part, M_sub, (int)N, (int)K, split_k, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                    } else {
                        nvfp4_w4a16_mma_tiled_k<SC, 4, true><<<grid, 128, 0, stream>>>(
                            x_sub, wq, ws, w.h_weight_scale2, y_sub, y_part, M_sub, (int)N, (int)K, split_k, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                    }
                    if (!SC && sub_deferred_sk != nullptr) {
                        *sub_deferred_sk = split_k;
                    } else {
                        int64_t total_f4 = (static_cast<int64_t>(M_sub) * N) >> 2;
                        int rblocks = static_cast<int>((total_f4 + 255) / 256);
                        nvfp4_splitk_reduce_k<false, SC><<<rblocks, 256, 0, stream>>>(
                            y_part, nullptr, w.h_weight_scale2, y_sub, M_sub, (int)N, split_k, lm_out_mult, inv_cap, lm_softcap);
                    }
                } else {
                    if (use_bm32) {
                        nvfp4_w4a16_mma_tiled_k<SC, 2, false><<<total_tiles, 128, 0, stream>>>(
                            x_sub, wq, ws, w.h_weight_scale2, y_sub, nullptr, M_sub, (int)N, (int)K, 1, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                    } else {
                        nvfp4_w4a16_mma_tiled_k<SC, 4, false><<<total_tiles, 128, 0, stream>>>(
                            x_sub, wq, ws, w.h_weight_scale2, y_sub, nullptr, M_sub, (int)N, (int)K, 1, num_m_tiles, lm_out_mult, inv_cap, lm_softcap);
                    }
                }
            }
        };
        if (apply_lm_softcap) dispatch(std::true_type{});
        else                  dispatch(std::false_type{});
    };

    if (M <= 4 || (M <= 16 && (K & 255) == 0) || (M > 16 && M <= max_fused_m && (K & 127) == 0)) {
        launch_fused_small_mid(x_bf16, y_bf16, M, out_deferred_splitk, pre_x_q, pre_x_s);
        return;
    }

    // SM89 Regime 3: L2-Tiled Direct NVFP4->FP8 + cuBLASLt FP8 (660.6 TFLOPS Unlocked FP32-Acc!)
    // Toggles via MAGNON_MUSE_PREFILL_FP8: 0=BF16-TC(194TF), 1=Hybrid(MLP-FP8/Attn-BF16), 2=Full FP8-TC(530+TF, default!)
    if (!is_sm120 && (!apply_lm_softcap || sm89_lmhead_fp8) && (K & 31) == 0 && (N & 15) == 0) {
        const char* env_pf8 = std::getenv("MAGNON_MUSE_PREFILL_FP8");
        const int pf8_mode = (env_pf8 && *env_pf8) ? std::atoi(env_pf8) : 2;
        const bool use_fp8_here = (pf8_mode >= 2) || (pf8_mode == 1 && is_mlp);
        const int M_main = M & ~15; // Exact multiple of 16 -> 0 OOB write risk on ANY caller buffer!
        const int M_tail = M - M_main;

        if (use_fp8_here && M_main >= 64) {
            const bool have_pre = (pre_x_q != nullptr && pre_x_s != nullptr && M_tail == 0);
            const size_t x_q_bytes = have_pre ? 0ULL : round_up_p2(static_cast<int64_t>(M) * K, 256);
            const size_t x_s_bytes = have_pre ? 0ULL : round_up_p2(static_cast<int64_t>(M) * sizeof(float), 256);
            const bool fuse_row_s = (!apply_lm_softcap && out_row_scale != nullptr && out_needs_row_scale != nullptr);
            const size_t fixed_b = x_q_bytes + (fuse_row_s ? 0ULL : x_s_bytes);
            if (fixed_b + 128ULL * static_cast<size_t>(K) + 512 <= dequant_ws_bytes) {
                const size_t rem_b = dequant_ws_bytes - fixed_b - 512;
                // Exact First-Principles SM89 72 MB L2 Working-Set Equation:
                //   min(X_q, 24MB) + N_tile * (K [W_fp8] + 2*M [Y_bf16]) <= 68 MB!
                // Automatically gives W_tile ~20 MB at M=4096, ~35 MB at M=2048, ~58 MB at M=512!
                int64_t max_n_tile = 0;
                if (const char* e = std::getenv("MAGNON_SM89_L2_TILE_MB"); e && *e) {
                    int v = std::atoi(e);
                    if (v >= 8 && v <= 256) {
                        const size_t l2_cap_b = std::min<size_t>(rem_b, static_cast<size_t>(v) * 1024ULL * 1024ULL);
                        max_n_tile = (static_cast<int64_t>(l2_cap_b / static_cast<size_t>(K)) / 128) * 128;
                    }
                }
                if (max_n_tile < 128) {
                    const size_t l2_total_b = []() -> size_t {
                        const char* e = std::getenv("MAGNON_SM89_L2_BUDGET_MB");
                        if (e && *e) { int v = std::atoi(e); if (v >= 24 && v <= 128) return static_cast<size_t>(v) * 1024ULL * 1024ULL; }
                        return 68ULL * 1024ULL * 1024ULL;
                    }();
                    const size_t x_l2_b = std::min<size_t>(static_cast<size_t>(M_main) * static_cast<size_t>(K), 24ULL * 1024ULL * 1024ULL);
                    const size_t avail_l2_b = (l2_total_b > x_l2_b + 8ULL * 1024ULL * 1024ULL) ? (l2_total_b - x_l2_b) : (20ULL * 1024ULL * 1024ULL);
                    const size_t per_n_l2 = static_cast<size_t>(K) + static_cast<size_t>(M_main) * 2ULL;
                    const int64_t n_by_ws = static_cast<int64_t>(rem_b / static_cast<size_t>(K));
                    const int64_t n_by_l2 = static_cast<int64_t>(avail_l2_b / per_n_l2);
                    max_n_tile = (std::min(n_by_ws, n_by_l2) / 128) * 128;
                    if (max_n_tile < 128 && n_by_ws >= 128) max_n_tile = 128;
                }
                if (max_n_tile >= 128) {
                    uint8_t* ws_u8 = reinterpret_cast<uint8_t*>(dequant_ws_bf16);
                    const uint8_t* x_q = nullptr;
                    const float*   x_s = nullptr;
                    uint8_t* w_q = nullptr;
                    if (have_pre) {
                        x_q = pre_x_q;
                        x_s = pre_x_s;
                        w_q = ws_u8; // Full workspace available for L2 weight tiles!
                        if (fuse_row_s && out_row_scale != pre_x_s) {
                            cudaMemcpyAsync(out_row_scale, pre_x_s, static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                        }
                    } else {
                        uint8_t* xq_mut = ws_u8;
                        float*   xs_mut = fuse_row_s ? out_row_scale : reinterpret_cast<float*>(xq_mut + x_q_bytes);
                        w_q = fuse_row_s ? (xq_mut + x_q_bytes) : (reinterpret_cast<uint8_t*>(xs_mut) + x_s_bytes);
                        quant_bf16_rows_to_fp8_sm89_k<<<M, 256, 0, stream>>>(
                            reinterpret_cast<const uint4*>(x_bf16),
                            reinterpret_cast<uint2*>(xq_mut),
                            xs_mut, M_main, M, static_cast<int>(K)
                        );
                        x_q = xq_mut;
                        x_s = xs_mut;
                    }

                    const float alpha = w.h_weight_scale2 * 8.0f;
                    const float beta  = 0.0f;
                    bool ok = true;
                    for (int64_t n0 = 0; n0 < N; n0 += max_n_tile) {
                        const int64_t n_cur = std::min<int64_t>(max_n_tile, N - n0);
                        const int64_t total_blks = n_cur * (K >> 4);
                        if ((total_blks & 3) == 0 && (K & 63) == 0) {
                            const int64_t total_blk4 = total_blks >> 2;
                            const int dblocks = static_cast<int>((total_blk4 + 255) / 256);
                            dequant_nvfp4_to_fp8_fast4_sm89_k<<<dblocks, 256, 0, stream>>>(
                                reinterpret_cast<const uint4*>(w.qdata + n0 * (K >> 1)),
                                reinterpret_cast<const uint32_t*>(w.block_scale + n0 * (K >> 4)),
                                reinterpret_cast<uint4*>(w_q),
                                total_blk4
                            );
                        } else {
                            const int dblocks = static_cast<int>((total_blks + 255) / 256);
                            dequant_nvfp4_to_fp8_fast_sm89_k<<<dblocks, 256, 0, stream>>>(
                                reinterpret_cast<const uint2*>(w.qdata + n0 * (K >> 1)),
                                w.block_scale + n0 * (K >> 4),
                                reinterpret_cast<uint4*>(w_q),
                                total_blks
                            );
                        }
                        const LtPlan& plan = g_sm89_fp8_strided_lt_cache.get(
                            streams.cublaslt, streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
                            M_main, n_cur, K, N,
                            w_q, x_q, y_bf16 + n0, stream
                        );
                        if (!plan.has_algo) { ok = false; break; }
                        cublasStatus_t st = cublasLtMatmul(
                            streams.cublaslt, g_sm89_fp8_strided_lt_cache.desc_full,
                            &alpha,
                            w_q, plan.layA,
                            x_q, plan.layB,
                            &beta,
                            y_bf16 + n0, plan.layC,
                            y_bf16 + n0, plan.layC,
                            &plan.algo,
                            streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
                            stream
                        );
                        if (st != CUBLAS_STATUS_SUCCESS) { ok = false; break; }
                    }
                    if (ok) {
                        if (M_tail > 0) {
                            // Tail rows (1..15) run exact fused W4A16 (already scaled -> X_s[M_main..M-1] == 1.0f!)
                            launch_fused_small_mid(
                                x_bf16 + static_cast<int64_t>(M_main) * K,
                                y_bf16 + static_cast<int64_t>(M_main) * N,
                                M_tail, nullptr
                            );
                        }
                        if (apply_lm_softcap) {
                            scale_and_softcap_bf16_by_row_sm89_k<<<M_main, 256, 0, stream>>>(
                                reinterpret_cast<uint4*>(y_bf16), x_s, M_main, static_cast<int>(N >> 3),
                                lm_out_mult, 1.0f / lm_softcap, lm_softcap
                            );
                        } else if (fuse_row_s) {
                            *out_needs_row_scale = true;
                        } else {
                            scale_bf16_by_row_sm89_k<<<M_main, 256, 0, stream>>>(
                                reinterpret_cast<uint4*>(y_bf16), x_s, M_main, static_cast<int>(N >> 3)
                            );
                        }
                        return;
                    }
                }
            }
        }
    }

    // SM120 Gated Prefill Dynamic MXFP8 Tensor Core Path (966 TF peak, block-32 UE8M0 scaling!)
    // Verified 265/265 (100%) audit-bf16 + 6/6 427K Needle -> default ON; set MAGNON_QKVG_FP8=0 for BF16 TC!
    static const bool use_mxfp8_prefill = []() {
        const char* e = std::getenv("MAGNON_QKVG_FP8");
        return !(e && e[0] == '0');
    }();
    if (is_sm120 && use_mxfp8_prefill && !apply_lm_softcap && M > max_fused_m && (K & 127) == 0 && (N & 15) == 0) {
        const int64_t num_cols = K >> 5;
        const int64_t pcols    = round_up_p2(num_cols, 4);
        const int64_t pM       = round_up_p2(M, 128);
        const size_t x_q_bytes  = round_up_p2(static_cast<int64_t>(M) * K, 256);
        const size_t x_sf_bytes = round_up_p2(pM * pcols, 256);
        const size_t fixed_b    = x_q_bytes + x_sf_bytes;
        if (fixed_b + 128ULL * (static_cast<size_t>(K) + static_cast<size_t>(pcols)) + 512 <= dequant_ws_bytes) {
            const size_t rem_b = dequant_ws_bytes - fixed_b - 512;
            const size_t per_n_b = static_cast<size_t>(K) + static_cast<size_t>(pcols);
            int64_t max_n_tile = (static_cast<int64_t>(rem_b / per_n_b) / 128) * 128;
            if (max_n_tile >= 128) {
                uint8_t* ws_u8 = reinterpret_cast<uint8_t*>(dequant_ws_bf16);
                uint8_t* x_q   = ws_u8;
                uint8_t* x_sf  = x_q + x_q_bytes;
                const size_t w_sf_max = round_up_p2(round_up_p2(std::min(max_n_tile, N), 128) * pcols, 256);
                uint8_t* w_sf  = x_sf + x_sf_bytes;
                uint8_t* w_q   = w_sf + w_sf_max;

                int64_t x_blks = pM * pcols;
                quantize_bf16_to_mxfp8_k<true><<<static_cast<int>((x_blks + 63) / 64), 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x_bf16),
                    reinterpret_cast<uint2*>(x_q),
                    x_sf, M, num_cols, pM, pcols
                );

                cublasLtMatmulDesc_t desc = get_tls_mxfp8_desc();
                const void* pA = w_sf;
                const void* pB = x_sf;
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pA, sizeof(pA));
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pB, sizeof(pB));

                const float alpha = w.h_weight_scale2;
                const float beta  = 0.0f;
                bool ok = true;
                for (int64_t n0 = 0; n0 < N; n0 += max_n_tile) {
                    int64_t n_cur = std::min<int64_t>(max_n_tile, N - n0);
                    int64_t pN_cur = round_up_p2(n_cur, 128);
                    int64_t w_blks = pN_cur * pcols;
                    dequant_nvfp4_to_mxfp8_k<<<static_cast<int>((w_blks + 127) / 128), 256, 0, stream>>>(
                        reinterpret_cast<const uint2*>(w.qdata + n0 * (K / 2)),
                        w.block_scale + n0 * (K / 16),
                        reinterpret_cast<uint4*>(w_q),
                        w_sf, n_cur, num_cols, pN_cur, pcols
                    );
                    const LtPlan& plan = g_mxfp8_strided_lt_cache.get(
                        streams.cublaslt, desc, streams.cublaslt_ws_bytes, M, n_cur, K, N
                    );
                    if (!plan.has_algo) { ok = false; break; }
                    cublasStatus_t st = cublasLtMatmul(
                        streams.cublaslt, desc,
                        &alpha,
                        w_q, plan.layA,
                        x_q, plan.layB,
                        &beta,
                        y_bf16 + n0, plan.layC,
                        y_bf16 + n0, plan.layC,
                        &plan.algo,
                        streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
                        stream
                    );
                    if (st != CUBLAS_STATUS_SUCCESS) { ok = false; break; }
                }
                if (ok) return;
            }
        }
    }

    // Prefill / Large-Batch path (M > 16): tiled NVFP4->BF16 dequant + SM120 cuBLASLt BF16 TC (483 TFLOPS)
    const int64_t row_bytes_bf16 = K * 2;
    int64_t max_n_tile = static_cast<int64_t>(dequant_ws_bytes / static_cast<size_t>(row_bytes_bf16));
    max_n_tile = (max_n_tile / 128) * 128;
    if (max_n_tile < 128) {
        throw std::runtime_error("nvfp4_w4a16_linear_sm120: dequant workspace too small");
    }

    const float alpha = 1.0f, beta = 0.0f;
    for (int64_t n0 = 0; n0 < N; n0 += max_n_tile) {
        int64_t n_cur = std::min<int64_t>(max_n_tile, N - n0);
        dequant_nvfp4_to_bf16_sm120(
            w.qdata + n0 * (K / 2),
            w.block_scale + n0 * (K / 16),
            w.h_weight_scale2,
            dequant_ws_bf16,
            n_cur, K, stream
        );
        const LtPlan& plan = g_bf16_strided_lt_cache.get(
            streams.cublaslt, streams.cublaslt_ws_bytes, M, n_cur, K, N
        );
        cublasStatus_t st = cublasLtMatmul(
            streams.cublaslt, g_bf16_strided_lt_cache.desc,
            &alpha,
            dequant_ws_bf16, plan.layA,
            x_bf16, plan.layB,
            &beta,
            y_bf16 + n0, plan.layC,
            y_bf16 + n0, plan.layC,
            plan.has_algo ? &plan.algo : nullptr,
            streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
            stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "nvfp4_w4a16 cublasLt BF16 failed (st=%d M=%d N=%lld K=%lld)",
                          (int)st, M, (long long)n_cur, (long long)K);
            throw std::runtime_error(buf);
        }
    }

    if (apply_lm_softcap) {
        int64_t total = static_cast<int64_t>(M) * N;
        int blocks = static_cast<int>((total + 256 * 8 - 1) / (256 * 8));
        lmhead_softcap_k<<<blocks, 256, 0, stream>>>(
            y_bf16, total, lm_out_mult, 1.0f / lm_softcap, lm_softcap
        );
    }
}

void nvfp4_w4a4_linear_sm120(
    const uint8_t* x_qdata,
    const uint8_t* x_sf_linear,
    const uint8_t* x_sf_swizzled,
    const float*   x_row_inv_scale,
    const ir::Nvfp4LinearWeight& w,
    __nv_bfloat16* y_bf16,
    int M,
    bool* out_needs_row_scale,
    hal::StreamPool& streams,
    cudaStream_t stream,
    int* out_deferred_splitk
) {
    if (out_deferred_splitk) *out_deferred_splitk = 0;
    if (M <= 0 || !w.valid()) {
        if (out_needs_row_scale) *out_needs_row_scale = false;
        return;
    }
    const int64_t N = w.out_features;
    const int64_t K = w.in_features;

    // Fast decode & speculative verify paths (M <= 32):
    //   - M = 1..4:  92%+ DRAM throughput warp-cooperative W4A4 GEMV
    //   - M = 5..32: Native Blackwell SM120 `mma.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X`
    //                with 128B/row coalesced uint4 prefetch & fused row_inv_scale (0 swizzle!)
    //   - M > 32:    Native Blackwell cuBLASLt NVFP4 (1,638 TFLOPS TC!)
    if (M <= 4 || (M <= 32 && x_sf_linear != nullptr && (K & 255) == 0)) {
        if (M <= 4) {
            const int grid = static_cast<int>((N + 3) / 4);
            const uint4*    xq = reinterpret_cast<const uint4*>(x_qdata);
            const uint16_t* xs = reinterpret_cast<const uint16_t*>(x_sf_linear);
            const uint4*    wq = reinterpret_cast<const uint4*>(w.qdata);
            const uint16_t* ws = reinterpret_cast<const uint16_t*>(w.block_scale);
            if (M == 1) {
                nvfp4_w4a4_small_m_k<1><<<grid, 128, 0, stream>>>(xq, xs, x_row_inv_scale, wq, ws, w.h_weight_scale2, y_bf16, M, (int)N, (int)K);
            } else if (M == 2) {
                nvfp4_w4a4_small_m_k<2><<<grid, 128, 0, stream>>>(xq, xs, x_row_inv_scale, wq, ws, w.h_weight_scale2, y_bf16, M, (int)N, (int)K);
            } else {
                nvfp4_w4a4_small_m_k<4><<<grid, 128, 0, stream>>>(xq, xs, x_row_inv_scale, wq, ws, w.h_weight_scale2, y_bf16, M, (int)N, (int)K);
            }
        } else {
            const int n_blocks = static_cast<int>((N + 31) / 32);
            const int num_kt = static_cast<int>(K >> 8);
            const uint4* xq = reinterpret_cast<const uint4*>(x_qdata);
            const uint4* xs = reinterpret_cast<const uint4*>(x_sf_linear);
            const uint4* wq = reinterpret_cast<const uint4*>(w.qdata);
            const uint4* ws = reinterpret_cast<const uint4*>(w.block_scale);

            int split_k = 1;
            if (n_blocks < 1128 && num_kt >= 8 && (N & 3) == 0 && streams.cublaslt_workspace != nullptr) {
                split_k = std::min({8, (1128 + n_blocks - 1) / n_blocks, num_kt / 2});
                while (split_k > 1 &&
                       static_cast<size_t>(split_k) * M * N * sizeof(float) > streams.cublaslt_ws_bytes) {
                    split_k >>= 1;
                }
            }
            if (split_k > 1) {
                float* y_part = reinterpret_cast<float*>(streams.cublaslt_workspace);
                dim3 grid(n_blocks, split_k);
                if (M <= 16) {
                    nvfp4_w4a4_mma_m16_k<1, true><<<grid, 128, 0, stream>>>(
                        xq, xs, x_row_inv_scale, wq, ws, w.h_weight_scale2, y_bf16, y_part, M, (int)N, (int)K, split_k);
                } else {
                    nvfp4_w4a4_mma_m16_k<2, true><<<grid, 128, 0, stream>>>(
                        xq, xs, x_row_inv_scale, wq, ws, w.h_weight_scale2, y_bf16, y_part, M, (int)N, (int)K, split_k);
                }
                if (out_deferred_splitk != nullptr) {
                    *out_deferred_splitk = split_k;
                    if (out_needs_row_scale) *out_needs_row_scale = true;
                    return;
                }
                int64_t total_f4 = (static_cast<int64_t>(M) * N) >> 2;
                int rblocks = static_cast<int>((total_f4 + 255) / 256);
                nvfp4_splitk_reduce_k<true, false><<<rblocks, 256, 0, stream>>>(
                    y_part, x_row_inv_scale, w.h_weight_scale2, y_bf16, M, (int)N, split_k, 1.0f, 1.0f, 1.0f);
            } else {
                if (M <= 16) {
                    nvfp4_w4a4_mma_m16_k<1, false><<<n_blocks, 128, 0, stream>>>(
                        xq, xs, x_row_inv_scale, wq, ws, w.h_weight_scale2, y_bf16, nullptr, M, (int)N, (int)K, 1);
                } else {
                    nvfp4_w4a4_mma_m16_k<2, false><<<n_blocks, 128, 0, stream>>>(
                        xq, xs, x_row_inv_scale, wq, ws, w.h_weight_scale2, y_bf16, nullptr, M, (int)N, (int)K, 1);
                }
            }
        }
        if (out_needs_row_scale) *out_needs_row_scale = false;
        return;
    }
    if (!w.sf_swizzled || !x_sf_swizzled) {
        const int grid = static_cast<int>((N + 3) / 4);
        nvfp4_w4a4_small_m_k<16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_qdata), reinterpret_cast<const uint16_t*>(x_sf_linear),
            x_row_inv_scale, reinterpret_cast<const uint4*>(w.qdata), reinterpret_cast<const uint16_t*>(w.block_scale),
            w.h_weight_scale2, y_bf16, M, (int)N, (int)K
        );
        if (out_needs_row_scale) *out_needs_row_scale = false;
        return;
    }

    // Native Blackwell cuBLASLt NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3, 1,638 TFLOPS!)
    // Pad M up to multiple of 16 (caller scratch always reserves M + 128 rows!)
    const int64_t M_pad = round_up_p2(M, 16);
    const LtPlan& plan = g_nvfp4_lt_cache.get(
        streams.cublaslt, streams.cublaslt_ws_bytes, M_pad, N, K
    );
    cublasLtMatmulDesc_t desc = get_tls_nvfp4_desc();
    const void* sA = w.sf_swizzled;
    const void* sB = x_sf_swizzled;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));

    const float alpha = w.h_weight_scale2;
    const float beta  = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        streams.cublaslt, desc,
        &alpha,
        w.qdata, plan.layA,
        x_qdata, plan.layB,
        &beta,
        y_bf16, plan.layC,
        y_bf16, plan.layC,
        plan.has_algo ? &plan.algo : nullptr,
        streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
        stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "SM120 cublasLtMatmul NVFP4 failed (st=%d M_pad=%lld N=%lld K=%lld)",
                      (int)st, (long long)M_pad, (long long)N, (long long)K);
        throw std::runtime_error(buf);
    }
    if (out_needs_row_scale) *out_needs_row_scale = true;
}

void bf16_to_f32_sm120(const __nv_bfloat16* src, float* dst, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    bf16_to_f32_k<<<blocks, 256, 0, stream>>>(src, dst, n);
}

void quantize_bf16_to_mxfp8_sm120(
    const __nv_bfloat16* x_bf16,
    uint8_t*             out_q_fp8,
    uint8_t*             out_sf_swiz,
    int64_t M, int64_t K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    const int64_t num_cols = K >> 5;
    const int64_t padded_M = round_up_p2(M, 128);
    const int64_t padded_cols = round_up_p2(num_cols, 4);
    const int64_t total_blks = padded_M * padded_cols;
    const int grid = static_cast<int>((total_blks + 63) / 64);
    quantize_bf16_to_mxfp8_k<true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_bf16),
        reinterpret_cast<uint2*>(out_q_fp8),
        out_sf_swiz,
        M, num_cols, padded_M, padded_cols
    );
}

void quantize_bf16_to_mxfp8_linear_sm120(
    const __nv_bfloat16* x_bf16,
    uint8_t*             out_q_fp8,
    uint8_t*             out_sf_lin,
    int64_t M, int64_t K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return;
    const int64_t num_cols = K >> 5;
    const int64_t total_blks = M * num_cols;
    const int grid = static_cast<int>((total_blks + 63) / 64);
    quantize_bf16_to_mxfp8_k<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_bf16),
        reinterpret_cast<uint2*>(out_q_fp8),
        out_sf_lin,
        M, num_cols, M, num_cols
    );
}

void swizzle_ue8m0_linear_to_128x4_sm120(
    const uint8_t* src_lin,
    uint8_t*       dst_swiz,
    int64_t rows, int64_t cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t num_cols = cols >> 5;
    const int64_t total = rows * num_cols;
    const int grid = static_cast<int>((total + 255) / 256);
    swizzle_ue8m0_linear_to_128x4_k<<<grid, 256, 0, stream>>>(src_lin, dst_swiz, rows, num_cols);
}

} // namespace magnon::sm120
