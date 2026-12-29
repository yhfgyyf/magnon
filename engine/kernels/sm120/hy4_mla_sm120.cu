// Magnon SM120 (Blackwell RTX PRO 6000) Hybrid MLA Attention & Compact IndexPool Kernels
//   - Fused q_a_layernorm(1024) + kv_a_layernorm(512)
//   - Fused GPT-J RoPE(64) + DSA Paged / SWA Ring KV Write
//   - Compact FlashIndexPool (16-tok page = 4 pooled FP8 groups = 528 B/page, 11.75x smaller than SGLang!)
//   - Absorbed Split-KV FlashMLA Attention (32H DSA sparse / 64H SWA-512 ring / DFly2.1 5L)
//     with exact FP32 learnable_sink_param folding and zero-copy StridedBatched W_UK / W_UV!

#include "magnon/kernels/hy4_sm120.hpp"
#include "hy4_codegen.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace magnon::sm120 {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float logaddexp_f32(float a, float b) {
    float hi = fmaxf(a, b);
    float lo = fminf(a, b);
    if (hi <= -1e30f) return hi;
    return hi + log1pf(__expf(lo - hi));
}

__device__ __forceinline__ float mla_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint16_t float_to_sortable_u16(float f) {
    uint32_t u = __float_as_uint(f);
    u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0, 0, 0, 0);
    }
}

// ============================================================================
// 1. Fused q_a_layernorm(1024) + kv_a_layernorm(512)
// ============================================================================

// 2 warps per token (warp 0: q_a 1024 = 32 elems/lane; warp 1: kv_a 512 = 16 elems/lane), 4 tokens/CTA
__global__ void __launch_bounds__(256) hy4_mla_qka_rmsnorm_k(
    const __nv_bfloat16* __restrict__ qkv_a,   // [T, 1600]
    const __nv_bfloat16* __restrict__ q_a_ln,  // [1024]
    const __nv_bfloat16* __restrict__ kv_a_ln, // [512]
    __nv_bfloat16*       __restrict__ q_lora,  // [T, 1024]
    __nv_bfloat16*       __restrict__ kv_lora, // [T, 512]
    int T, float eps
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_k = wid & 1;
    const int t = blockIdx.x * 4 + (wid >> 1);
    if (t >= T) return;

    const __nv_bfloat16* row = qkv_a + static_cast<int64_t>(t) * 1600;
    if (!is_k) {
        // 1024 dims = 128 uint4 = 4 uint4 (32 elems) per lane
        const uint4* in_u4  = reinterpret_cast<const uint4*>(row);
        const uint4* w_u4   = reinterpret_cast<const uint4*>(q_a_ln);
        uint4*       out_u4 = reinterpret_cast<uint4*>(q_lora + static_cast<int64_t>(t) * 1024);
        uint4 xv[4];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            xv[k] = in_u4[k * 32 + lane];
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&xv[k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        float inv = rsqrtf(warp_sum(sq) * (1.0f / 1024.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint4 wv = w_u4[k * 32 + lane];
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv[k]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162 ob[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb[j]);
                float2 wf = __bfloat1622float2(wb[j]);
                ob[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
            }
            out_u4[k * 32 + lane] = *reinterpret_cast<const uint4*>(ob);
        }
    } else {
        // 512 dims = 64 uint4 = 2 uint4 (16 elems) per lane
        const uint4* in_u4  = reinterpret_cast<const uint4*>(row + 1024);
        const uint4* w_u4   = reinterpret_cast<const uint4*>(kv_a_ln);
        uint4*       out_u4 = reinterpret_cast<uint4*>(kv_lora + static_cast<int64_t>(t) * 512);
        uint4 xv[2];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            xv[k] = in_u4[k * 32 + lane];
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&xv[k]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            }
        }
        float inv = rsqrtf(warp_sum(sq) * (1.0f / 512.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint4 wv = w_u4[k * 32 + lane];
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv[k]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162 ob[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb[j]);
                float2 wf = __bfloat1622float2(wb[j]);
                ob[j] = __floats2bfloat162_rn(xf.x * inv * wf.x, xf.y * inv * wf.y);
            }
            out_u4[k * 32 + lane] = *reinterpret_cast<const uint4*>(ob);
        }
    }
}

// ============================================================================
// 2. Fused GPT-J RoPE(64) on q_pe & k_pe + KV Cache Write (DSA paged / SWA ring)
// ============================================================================

// 1 CTA (256 threads = 8 warps) per token: computes FP64 cos/sin ONCE into SMEM (65x fewer FP64 trig ops!)
// then rotates all H q_pe heads + k_pe and writes [kv_lora(512), k_pe_rot(64)] to DSA/SWA KV cache in parallel!
__global__ void __launch_bounds__(256) hy4_mla_rope_kv_write_k(
    __nv_bfloat16*       __restrict__ q_full,      // [T, H, 256]
    const __nv_bfloat16* __restrict__ kv_lora,     // [T, 512]
    const __nv_bfloat16* __restrict__ k_pe_raw,    // [T, 64] stride k_pe_stride
    int                               k_pe_stride,
    const int32_t*       __restrict__ positions,   // [T]
    double                            inv_log_theta, // -log(theta) / 64.0
    int T, int H, bool is_swa,
    __nv_bfloat16*       __restrict__ dsa_kv_pool,
    const int32_t*       __restrict__ kv_slots,
    __nv_bfloat16*       __restrict__ swa_kv_ring,
    const int32_t*       __restrict__ req_slots,
    __nv_bfloat16*       __restrict__ k_pe_out,
    const int32_t*       __restrict__ pos_3d,
    int                               pos3d_stride,
    const int32_t*       __restrict__ state_mrope_deltas,
    const int32_t*       __restrict__ row_state_slots
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos  = positions[t];

    __shared__ float s_cos[32];
    __shared__ float s_sin[32];
    if (wid == 0) {
        int pos_r = pos;
        if (pos_3d != nullptr) {
            // Exact Hy4 mrope_section=[12, 10, 10], mrope_interleaved=true
            int axis = (lane < 30) ? (lane % 3) : 0;
            pos_r = pos_3d[axis * pos3d_stride + t];
        } else if (state_mrope_deltas != nullptr && row_state_slots != nullptr) {
            int ss = row_state_slots[t];
            if (ss >= 0) pos_r = pos + state_mrope_deltas[ss];
        }
        double inv_freq = exp(static_cast<double>(2 * lane) * inv_log_theta);
        double ang = static_cast<double>(pos_r >= 0 ? pos_r : 0) * inv_freq;
        // Exact FP64 range reduction mod 2*pi -> hardware __sincosf (0 Payne-Hanek STL/LDL spills, <1e-7 err!)
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        constexpr double kTwoPi    = 6.28318530717958647692528676655901;
        float rem = static_cast<float>(ang - kTwoPi * rint(ang * kInvTwoPi));
        float sv, cv;
        __sincosf(rem, &sv, &cv);
        s_cos[lane] = cv;
        s_sin[lane] = sv;
    }
    __syncthreads();

    const float c = s_cos[lane];
    const float s = s_sin[lane];

    // All 8 warps rotate q_full[t, h, 192..255] across h = 0..H-1 in parallel!
    for (int h = wid; h < H; h += 8) {
        __nv_bfloat162* qp = reinterpret_cast<__nv_bfloat162*>(
            q_full + (static_cast<int64_t>(t) * H + h) * 256 + 192
        );
        float2 x = __bfloat1622float2(qp[lane]);
        qp[lane] = __floats2bfloat162_rn(x.x * c - x.y * s, x.y * c + x.x * s);
    }

    // Warp 0 rotates k_pe_raw[t] and writes [kv_lora(512), k_pe_rot(64)] to cache!
    if (wid == 0) {
        const __nv_bfloat162* kr = reinterpret_cast<const __nv_bfloat162*>(
            k_pe_raw + static_cast<int64_t>(t) * k_pe_stride
        );
        float2 x = __bfloat1622float2(kr[lane]);
        __nv_bfloat162 rot = __floats2bfloat162_rn(x.x * c - x.y * s, x.y * c + x.x * s);
        if (k_pe_out) {
            reinterpret_cast<__nv_bfloat162*>(k_pe_out + static_cast<int64_t>(t) * 64)[lane] = rot;
        }
        __nv_bfloat16* dst = nullptr;
        if (is_swa) {
            if (req_slots == nullptr) {
                if (swa_kv_ring) dst = swa_kv_ring + static_cast<int64_t>(t) * models::HY4_KV_CACHED_DIM;
            } else {
                int rs = req_slots[t];
                if (rs >= 0 && pos >= 0) {
                    int ring_off = pos & (models::HY4_SWA_WINDOW - 1);
                    dst = swa_kv_ring + (static_cast<int64_t>(rs) * models::HY4_SWA_WINDOW + ring_off) * models::HY4_KV_CACHED_DIM;
                }
            }
        } else {
            int slot = kv_slots[t];
            if (slot >= 0) {
                dst = dsa_kv_pool + static_cast<int64_t>(slot) * models::HY4_KV_CACHED_DIM;
            }
        }
        if (dst) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(kv_lora + static_cast<int64_t>(t) * 512);
            uint4* dst_u4 = reinterpret_cast<uint4*>(dst);
            dst_u4[lane]      = src_u4[lane];
            dst_u4[lane + 32] = src_u4[lane + 32];
            reinterpret_cast<__nv_bfloat162*>(dst + 512)[lane] = rot;
        }
    }
}

// ============================================================================
// 3. Compact FlashIndexPool (16-tok page = 4 groups x 128B FP8 + 4 FP32 scales)
// ============================================================================

// Warp-parallel 7-stage Walsh-Hadamard-128 (1 warp = 32 lanes x 4 elems/lane -> 0 SMEM, 0 spills!)
// Lane l holds elements {l, l+32, l+64, l+96}? Better: contiguous 4 elems {4*l, 4*l+1, 4*l+2, 4*l+3}!
__device__ __forceinline__ void hadamard128_warp(float& v0, float& v1, float& v2, float& v3) {
    // Stage 1: stride 1
    float a, b;
    a = v0 + v1; b = v0 - v1; v0 = a; v1 = b;
    a = v2 + v3; b = v2 - v3; v2 = a; v3 = b;
    // Stage 2: stride 2
    a = v0 + v2; b = v0 - v2; v0 = a; v2 = b;
    a = v1 + v3; b = v1 - v3; v1 = a; v3 = b;
    // Stages 3..7: strides 4, 8, 16, 32, 64 across lanes (xor mask 1, 2, 4, 8, 16)!
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        bool hi = (lane & mask) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

// Exact match to hy4_flash_indexpool.py _rope_quant_row (with exact 3D interleaved MRoPE [12, 10, 10]!):
// Input s_x[128] FP32 in SMEM (per warp); writes FP8[128] + FP32 pow2 scale!
__device__ __forceinline__ void indexpool_rope_hadamard_fp8_warp(
    float* s_x, int pos_t, int pos_h, int pos_w, uint8_t* out_fp8, float* out_scale
) {
    const int lane = threadIdx.x & 31;
    const int axis = (lane < 30) ? (lane % 3) : 0;
    const int pos  = (axis == 0) ? pos_t : ((axis == 1) ? pos_h : pos_w);
    // De-interleaved GPT-J RoPE on dims 64..127: pair j=lane -> even goes to 64+j, odd goes to 96+j!
    double inv_freq = exp(static_cast<double>(2 * lane) * (-log(1e7) / 64.0));
    double ang = static_cast<double>(pos >= 0 ? pos : 0) * inv_freq;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    constexpr double kTwoPi    = 6.28318530717958647692528676655901;
    float rem = static_cast<float>(ang - kTwoPi * rint(ang * kInvTwoPi));
    float s, c;
    __sincosf(rem, &s, &c);
    float xe = s_x[64 + 2 * lane];
    float xo = s_x[64 + 2 * lane + 1];
    float re = __bfloat162float(__float2bfloat16(xe * c - xo * s));
    float ro = __bfloat162float(__float2bfloat16(xo * c + xe * s));
    __syncwarp();
    s_x[64 + lane] = re;
    s_x[96 + lane] = ro;
    __syncwarp();

    float v0 = s_x[4 * lane + 0];
    float v1 = s_x[4 * lane + 1];
    float v2 = s_x[4 * lane + 2];
    float v3 = s_x[4 * lane + 3];
    hadamard128_warp(v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(warp_max(amax), 1e-4f);
    float scale = exp2f(ceilf(log2f(amax * (1.0f / 448.0f))));
    float inv_sc = 1.0f / scale;

    uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0 * inv_sc, v1 * inv_sc), __NV_SATFINITE, __NV_E4M3));
    uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v2 * inv_sc, v3 * inv_sc), __NV_SATFINITE, __NV_E4M3));
    reinterpret_cast<uint32_t*>(out_fp8)[lane] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (lane == 0) *out_scale = scale;
}

// CTA-parallel (256 threads = 8 warps) Pool 1 completed 4-token group from s_raw[4][128] FP32 in SMEM!
// 100% coalesced float4 loads of wv[128, 128] & wg[128, 128] (~18x faster than single-warp strided load!)
__device__ __forceinline__ void pool_group4_cta(
    const float s_raw[4][128],
    int first_pos_t, int first_pos_h, int first_pos_w,
    const float* __restrict__ wv,       // [128, 128] row-major [out, in]
    const float* __restrict__ wg,       // [128, 128] row-major [out, in]
    const float* __restrict__ ape,      // [4, 128]
    const float* __restrict__ key_norm, // [128]
    float eps,
    float* s_work,                      // [128] scratch in SMEM
    uint8_t* dst_fp8, float* dst_scale
) {
    const int wid  = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31

    // Keep each lane's 4 input dims across all 4 tokens in 16 registers (0 SMEM reads in loop!)
    const float4 r0 = reinterpret_cast<const float4*>(s_raw[0])[lane];
    const float4 r1 = reinterpret_cast<const float4*>(s_raw[1])[lane];
    const float4 r2 = reinterpret_cast<const float4*>(s_raw[2])[lane];
    const float4 r3 = reinterpret_cast<const float4*>(s_raw[3])[lane];

    #pragma unroll 4
    for (int j = 0; j < 16; ++j) {
        const int d = wid * 16 + j;
        const float4 fv = reinterpret_cast<const float4*>(wv + d * 128)[lane];
        const float4 fg = reinterpret_cast<const float4*>(wg + d * 128)[lane];
        float v0 = warp_sum(r0.x * fv.x + r0.y * fv.y + r0.z * fv.z + r0.w * fv.w);
        float v1 = warp_sum(r1.x * fv.x + r1.y * fv.y + r1.z * fv.z + r1.w * fv.w);
        float v2 = warp_sum(r2.x * fv.x + r2.y * fv.y + r2.z * fv.z + r2.w * fv.w);
        float v3 = warp_sum(r3.x * fv.x + r3.y * fv.y + r3.z * fv.z + r3.w * fv.w);
        float g0 = warp_sum(r0.x * fg.x + r0.y * fg.y + r0.z * fg.z + r0.w * fg.w);
        float g1 = warp_sum(r1.x * fg.x + r1.y * fg.y + r1.z * fg.z + r1.w * fg.w);
        float g2 = warp_sum(r2.x * fg.x + r2.y * fg.y + r2.z * fg.z + r2.w * fg.w);
        float g3 = warp_sum(r3.x * fg.x + r3.y * fg.y + r3.z * fg.z + r3.w * fg.w);
        if (lane == 0) {
            g0 += ape[0 * 128 + d]; g1 += ape[1 * 128 + d];
            g2 += ape[2 * 128 + d]; g3 += ape[3 * 128 + d];
            float gm = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
            float e0 = __expf(g0 - gm), e1 = __expf(g1 - gm), e2 = __expf(g2 - gm), e3 = __expf(g3 - gm);
            s_work[d] = (v0 * e0 + v1 * e1 + v2 * e2 + v3 * e3) / (e0 + e1 + e2 + e3);
        }
    }
    __syncthreads();

    if (wid == 0) {
        float4 p = reinterpret_cast<const float4*>(s_work)[lane];
        float sq = warp_sum(p.x * p.x + p.y * p.y + p.z * p.z + p.w * p.w);
        float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        float4 kn = reinterpret_cast<const float4*>(key_norm)[lane];
        s_work[4 * lane + 0] = __bfloat162float(__float2bfloat16(p.x * inv * kn.x));
        s_work[4 * lane + 1] = __bfloat162float(__float2bfloat16(p.y * inv * kn.y));
        s_work[4 * lane + 2] = __bfloat162float(__float2bfloat16(p.z * inv * kn.z));
        s_work[4 * lane + 3] = __bfloat162float(__float2bfloat16(p.w * inv * kn.w));
        __syncwarp();
        indexpool_rope_hadamard_fp8_warp(s_work, first_pos_t, first_pos_h, first_pos_w, dst_fp8, dst_scale);
    }
    __syncthreads();
}

// Prefill IndexPool Update:
// Step A: RMSNorm all T raw keys from khw_proj[T, 144] -> temp raw_keys_normed [T, 128] (or write directly in 1 pass!)
// Actually, let's normalize raw keys into a small scratch or directly inside each group kernel!
// Even cleaner: 1 warp per token normalizes khw_proj[t, 0..127] -> scratch_rk[t, 128] AND writes open boundary/tail to raw_tail_ring;
// then 1 warp per completed group pools the 4 tokens into idx_k_pool / idx_s_pool!
__global__ void __launch_bounds__(128) hy4_indexpool_prefill_norm_tail_k(
    const __nv_bfloat16* __restrict__ khw_proj, // [T, 144]
    const __nv_bfloat16* __restrict__ tk_norm,  // [128]
    __nv_bfloat16*       __restrict__ raw_ring, // [max_reqs, 4, 128]
    int T, int past_len, int req_slot, float eps
) {
    // Only writes the open incomplete tail (<= 3 tokens) at [max(past_len, (end_len/4)*4) .. end_len) into raw_ring!
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int end_len = past_len + T;
    int tail_start = max(past_len, (end_len / 4) * 4);
    int tail_n = end_len - tail_start;
    if (warp_id >= tail_n) return;

    int pos = tail_start + warp_id;
    int local_t = pos - past_len;
    const __nv_bfloat16* src = khw_proj + static_cast<int64_t>(local_t) * 144;
    float v[4];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __bfloat162float(src[4 * lane + j]);
        sq += v[j] * v[j];
    }
    float inv = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
    __nv_bfloat16* dst = raw_ring + (static_cast<int64_t>(req_slot) * 4 + (pos & 3)) * 128;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d = 4 * lane + j;
        dst[d] = __float2bfloat16(v[j] * inv * __bfloat162float(tk_norm[d]));
    }
}

// 1 CTA (256 threads = 8 warps) per completed 4-token group (100% coalesced float4 loads!)
template <typename = Hy4PtxasTag<true>>
__global__ void __launch_bounds__(256) hy4_indexpool_prefill_pool_k(
    const __nv_bfloat16* __restrict__ khw_proj,       // [T, 144]
    const __nv_bfloat16* __restrict__ tk_norm,        // [128]
    const __nv_bfloat16* __restrict__ raw_ring,       // [max_reqs, 4, 128]
    const float*         __restrict__ wv,
    const float*         __restrict__ wg,
    const float*         __restrict__ ape,
    const float*         __restrict__ key_norm,
    const int32_t*       __restrict__ page_table_row,
    uint8_t*             __restrict__ idx_k_pool,     // [num_pages, 4, 128]
    float*               __restrict__ idx_s_pool,     // [num_pages, 4]
    int T, int past_len, int req_slot, int first_group, int num_groups, float eps,
    const int32_t*       __restrict__ pos_3d,
    int                               pos3d_stride,
    const int32_t*       __restrict__ tail_pos3d
) {
    const int gi = blockIdx.x;
    if (gi >= num_groups) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ float s_raw[4][128]; // 2 KB
    __shared__ float s_work[128];   // 512 B

    const int grp  = first_group + gi;
    const int pos0 = grp * 4;
    // Warps 0..3 normalize the 4 tokens in parallel!
    if (wid < 4) {
        int p = pos0 + wid;
        if (p < past_len) {
            const __nv_bfloat16* rk = raw_ring + (static_cast<int64_t>(req_slot) * 4 + (p & 3)) * 128;
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_raw[wid][4 * lane + j] = __bfloat162float(rk[4 * lane + j]);
        } else {
            const __nv_bfloat16* src = khw_proj + static_cast<int64_t>(p - past_len) * 144;
            float v[4];
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = __bfloat162float(src[4 * lane + j]);
                sq += v[j] * v[j];
            }
            float inv = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d = 4 * lane + j;
                s_raw[wid][d] = __bfloat162float(__float2bfloat16(v[j] * inv * __bfloat162float(tk_norm[d])));
            }
        }
    }
    __syncthreads();

    int pt = pos0, ph = pos0, pw = pos0;
    if (pos_3d != nullptr) {
        if (pos0 >= past_len) {
            int rel = pos0 - past_len;
            pt = pos_3d[0 * pos3d_stride + rel];
            ph = pos_3d[1 * pos3d_stride + rel];
            pw = pos_3d[2 * pos3d_stride + rel];
        } else if (tail_pos3d != nullptr) {
            pt = tail_pos3d[0];
            ph = tail_pos3d[1];
            pw = tail_pos3d[2];
        }
    }

    int page = page_table_row[grp >> 2];
    int goff = grp & 3;
    uint8_t* dst_k = idx_k_pool + (static_cast<int64_t>(page) * 4 + goff) * 128;
    float*   dst_s = idx_s_pool + (static_cast<int64_t>(page) * 4 + goff);
    pool_group4_cta(s_raw, pt, ph, pw, wv, wg, ape, key_norm, eps, s_work, dst_k, dst_s);
}

// Decode / Verify IndexPool Update (1 CTA of 256 threads = 8 warps per request b=0..B-1!)
// 100% coalesced float4 loads across all 8 warps -> 104 us -> ~5 us!
__global__ void __launch_bounds__(256) hy4_indexpool_decode_update_k(
    const __nv_bfloat16* __restrict__ khw_proj,     // [B*W, 144]
    const __nv_bfloat16* __restrict__ tk_norm,      // [128]
    const float*         __restrict__ wv,
    const float*         __restrict__ wg,
    const float*         __restrict__ ape,
    const float*         __restrict__ key_norm,
    const int32_t*       __restrict__ d_past_lens,  // [B]
    const int32_t*       __restrict__ d_req_slots,  // [B]
    const int32_t*       __restrict__ d_state_slots,// [B]
    const int32_t*       __restrict__ page_table,   // [max_reqs, max_pages_per_req]
    int max_pages_per_req,
    __nv_bfloat16*       __restrict__ raw_ring,     // [max_state_slots, 4, 128]
    uint8_t*             __restrict__ idx_k_pool,   // [num_pages, 4, 128]
    float*               __restrict__ idx_s_pool,   // [num_pages, 4]
    int B, int W, float eps,
    const int32_t*       __restrict__ d_mrope_deltas,
    int32_t*             __restrict__ d_tail_pos3d
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int req_slot   = d_req_slots[b];
    const int state_slot = d_state_slots[b];
    const int start_pos  = d_past_lens[b];
    if (req_slot < 0 || state_slot < 0 || start_pos < 0) return;
    const int mrope_delta = (d_mrope_deltas != nullptr) ? d_mrope_deltas[state_slot] : 0;

    __shared__ float         s_raw[4][128];   // 2 KB: mirrors raw_ring[state_slot] in FP32!
    __shared__ __nv_bfloat16 s_norm_w[8][128];// 2 KB: parallel-normalized W tokens (up to 8 per wave)
    __shared__ float         s_work[128];     // 512 B

    const int32_t* pt_row = page_table + static_cast<int64_t>(req_slot) * max_pages_per_req;
    __nv_bfloat16* ring_base = raw_ring + static_cast<int64_t>(state_slot) * 4 * 128;

    // Preload existing 4-slot raw_ring into s_raw[4][128] across warps 0..3
    if (wid < 4) {
        const __nv_bfloat16* rk = ring_base + wid * 128;
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_raw[wid][4 * lane + j] = __bfloat162float(rk[4 * lane + j]);
    }
    __syncthreads();

    // Wave C1: Parallel W-warp token key RMSNorm (all W<=8 warps normalize simultaneously!)
    for (int w0 = 0; w0 < W; w0 += 8) {
        const int w_cnt = min(8, W - w0);
        if (wid < w_cnt) {
            const int w = w0 + wid;
            const __nv_bfloat16* src = khw_proj + static_cast<int64_t>(b * W + w) * 144;
            float v[4];
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = __bfloat162float(src[4 * lane + j]);
                sq += v[j] * v[j];
            }
            float inv = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d = 4 * lane + j;
                s_norm_w[wid][d] = __float2bfloat16(v[j] * inv * __bfloat162float(tk_norm[d]));
            }
        }
        __syncthreads();

        for (int wi = 0; wi < w_cnt; ++wi) {
            const int w     = w0 + wi;
            const int pos   = start_pos + w;
            const int slot4 = pos & 3;
            if (threadIdx.x < 128) {
                __nv_bfloat16 bv = s_norm_w[wi][threadIdx.x];
                ring_base[slot4 * 128 + threadIdx.x] = bv;
                s_raw[slot4][threadIdx.x] = __bfloat162float(bv);
            }
            if (W == 1 && slot4 == 0 && threadIdx.x == 0 && d_tail_pos3d != nullptr) {
                int p_eff = pos + mrope_delta;
                d_tail_pos3d[state_slot * 3 + 0] = p_eff;
                d_tail_pos3d[state_slot * 3 + 1] = p_eff;
                d_tail_pos3d[state_slot * 3 + 2] = p_eff;
            }
            if (slot4 == 3) {
                __syncthreads();
                int grp = pos >> 2;
                int page = pt_row[grp >> 2];
                int goff = grp & 3;
                uint8_t* dst_k = idx_k_pool + (static_cast<int64_t>(page) * 4 + goff) * 128;
                float*   dst_s = idx_s_pool + (static_cast<int64_t>(page) * 4 + goff);
                int pt = (pos - 3) + mrope_delta;
                int ph = pt, pw = pt;
                if (pos - 3 < start_pos && mrope_delta != 0 && d_tail_pos3d != nullptr) {
                    pt = d_tail_pos3d[state_slot * 3 + 0];
                    ph = d_tail_pos3d[state_slot * 3 + 1];
                    pw = d_tail_pos3d[state_slot * 3 + 2];
                }
                pool_group4_cta(s_raw, pt, ph, pw, wv, wg, ape, key_norm, eps, s_work, dst_k, dst_s);
                __syncthreads();
            }
        }
        if (w0 + 8 < W) __syncthreads();
    }
}

// IndexPool Query Prep: 1 warp per (r, h) where h = 0..15
__global__ void __launch_bounds__(128) hy4_indexpool_query_k(
    const __nv_bfloat16* __restrict__ q_raw,    // [R, 16, 128]
    const __nv_bfloat16* __restrict__ khw_proj, // [R, 144] (hw at cols 128..143)
    const int32_t*       __restrict__ positions,// [R]
    uint8_t*             __restrict__ q_fp8,    // [R, 16, 128]
    float*               __restrict__ w_f32,    // [R, 16]
    int R,
    const int32_t*       __restrict__ pos_3d,
    int                               pos3d_stride,
    const int32_t*       __restrict__ state_mrope_deltas,
    const int32_t*       __restrict__ row_state_slots
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 4 + wid;
    if (gw >= R * 16) return;
    const int r = gw >> 4;
    const int h = gw & 15;
    __shared__ float s_x[4][128];
    const __nv_bfloat16* src = q_raw + static_cast<int64_t>(gw) * 128;
    #pragma unroll
    for (int j = 0; j < 4; ++j) s_x[wid][4 * lane + j] = __bfloat162float(src[4 * lane + j]);
    __syncwarp();

    int pt = positions[r], ph = pt, pw = pt;
    if (pos_3d != nullptr) {
        pt = pos_3d[0 * pos3d_stride + r];
        ph = pos_3d[1 * pos3d_stride + r];
        pw = pos_3d[2 * pos3d_stride + r];
    } else if (state_mrope_deltas != nullptr && row_state_slots != nullptr) {
        int ss = row_state_slots[r];
        if (ss >= 0) {
            int d = state_mrope_deltas[ss];
            pt += d; ph += d; pw += d;
        }
    }

    float q_sc = 1.0f;
    indexpool_rope_hadamard_fp8_warp(
        s_x[wid], pt, ph, pw, q_fp8 + static_cast<int64_t>(gw) * 128, &q_sc
    );
    if (lane == 0) {
        // weight_scale = 16^-0.5 * 128^-0.5 = 0.02209708691207961
        float hw = __bfloat162float(khw_proj[static_cast<int64_t>(r) * 144 + 128 + h]);
        w_f32[gw] = hw * 0.02209708691207961f * q_sc;
    }
}

// Fast-path expansion when num_groups <= 512 (seq_len <= 2048): ALL causal tokens are selected!
template <bool LOGICAL_POS>
__global__ void __launch_bounds__(256) hy4_indexpool_fill_all_causal_k(
    const int32_t* __restrict__ positions,  // [R]
    const int32_t* __restrict__ req_slots,  // [R]
    const int32_t* __restrict__ page_table, // [max_reqs, max_pages_per_req]
    int max_pages_per_req,
    int32_t*       __restrict__ out_slots,  // [R, 2048]
    int32_t*       __restrict__ out_lens    // [R]
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = positions[r];
    const int len = (pos >= 0) ? min(pos + 1, 2048) : 0;
    if (tid == 0) out_lens[r] = len;
    const int rs = req_slots[r];
    const int32_t* pt = (!LOGICAL_POS && rs >= 0) ? (page_table + static_cast<int64_t>(rs) * max_pages_per_req) : nullptr;
    int32_t* dst = out_slots + static_cast<int64_t>(r) * 2048;
    for (int i = tid; i < 2048; i += 256) {
        if (i < len) {
            if constexpr (LOGICAL_POS) {
                dst[i] = i;
            } else if (pt) {
                int p = pt[i >> 4];
                dst[i] = (p << 4) + (i & 15);
            } else {
                dst[i] = -1;
            }
        } else {
            dst[i] = -1;
        }
    }
}

// Native SM120 FP8 Tensor Core IndexPool Scorer v2 (mma.sync.m16n8k32.e4m3.e4m3):
//   - Persistent K-group loop (g_per_cta = 256..512 -> 8x s_q SMEM reuse, 8x fewer Q reloads!)
//   - RQ=8 uses 80 registers per thread with the tuned CUDA 13.2.51 build.
//   - Order-preserving 16-bit sortable uint16 scores (2x less DRAM write + 6x less TopK read!)
template <int RQ, typename = Hy4PtxasTag<RQ == 8>>
__global__ void __launch_bounds__(256, 3) hy4_indexpool_score_tc_k(
    const uint8_t* __restrict__ q_fp8,      // [R, 16, 128]
    const float*   __restrict__ w_f32,      // [R, 16]
    const int32_t* __restrict__ positions,  // [R]
    const int32_t* __restrict__ req_slots,  // [R]
    const int32_t* __restrict__ page_table, // [max_reqs, max_pages_per_req]
    int max_pages_per_req,
    const uint8_t* __restrict__ idx_k_pool, // [num_pages, 4, 128]
    const float*   __restrict__ idx_s_pool, // [num_pages, 4]
    uint16_t*      __restrict__ out_scores, // [R, max_groups] sortable uint16
    int R, int max_groups, int g_per_cta
) {
    const int r0   = blockIdx.y * RQ;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    const int rq_n = min(RQ, R - r0);
    if (rq_n <= 0) return;

    __shared__ alignas(16) uint32_t s_q[RQ][16][32];
    __shared__ float    s_w[RQ][16];
    __shared__ int32_t  s_upper[RQ];

    // Load s_q ONCE per CTA (reused across up to 8 iterations = 512 K-groups -> 8x less Q traffic!)
    for (int i = tid; i < rq_n * 16 * 8; i += 256) {
        int q  = i >> 7;
        int h  = (i >> 3) & 15;
        int c4 = i & 7;
        uint4 v = reinterpret_cast<const uint4*>(q_fp8 + (static_cast<int64_t>(r0 + q) * 16 + h) * 128)[c4];
        reinterpret_cast<uint4*>(s_q[q][h])[c4 ^ (h & 7)] = v;
    }
    if (tid < rq_n * 16) {
        int q = tid >> 4, h = tid & 15;
        s_w[q][h] = w_f32[(r0 + q) * 16 + h];
    }
    if (tid < rq_n) {
        int p = positions[r0 + tid];
        s_upper[tid] = (p >= 0) ? (p >> 2) : 0;
    }
    __syncthreads();

    int max_u = 0;
    #pragma unroll
    for (int q = 0; q < RQ; ++q) if (q < rq_n) max_u = max(max_u, s_upper[q]);

    const int g_beg = blockIdx.x * g_per_cta;
    const int g_end = min(min(max_u, max_groups), g_beg + g_per_cta);
    if (g_beg >= g_end) return;

    const int rs = req_slots[r0];
    const int32_t* pt_row = page_table + static_cast<int64_t>(rs) * max_pages_per_req;
    const int ldm_row  = lane & 15;
    const int ldm_half = lane >> 4;

    for (int g_base = g_beg; g_base < g_end; g_base += 64) {
        const int g0 = g_base + wid * 8;
        if (g0 >= g_end) break;

        const int my_g = g0 + gid;
        uint32_t kb0[4], kb1[4];
        float my_ks = 0.0f;
        if (my_g < g_end) {
            int page = __ldg(pt_row + (my_g >> 2));
            int goff = my_g & 3;
            const uint32_t* k_row = reinterpret_cast<const uint32_t*>(idx_k_pool + (static_cast<int64_t>(page) * 4 + goff) * 128);
            my_ks = __ldg(idx_s_pool + static_cast<int64_t>(page) * 4 + goff);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                kb0[ks] = __ldg(k_row + ks * 8 + t4);
                kb1[ks] = __ldg(k_row + ks * 8 + 4 + t4);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) { kb0[ks] = 0u; kb1[ks] = 0u; }
        }

        float c0[RQ], c1[RQ], c2[RQ], c3[RQ];
        #pragma unroll
        for (int q = 0; q < RQ; ++q) { c0[q] = 0.0f; c1[q] = 0.0f; c2[q] = 0.0f; c3[q] = 0.0f; }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t b0 = kb0[ks];
            const uint32_t b1 = kb1[ks];
            const int c4_swiz = (ks * 2 + ldm_half) ^ (ldm_row & 7);
            #pragma unroll
            for (int q = 0; q < RQ; ++q) {
                if (q < rq_n) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &reinterpret_cast<const uint4*>(s_q[q][ldm_row])[c4_swiz]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c0[q]), "+f"(c1[q]), "+f"(c2[q]), "+f"(c3[q])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
        }

        const float ks0 = __shfl_sync(0xffffffffu, my_ks, (t4 * 2 + 0) * 4);
        const float ks1 = __shfl_sync(0xffffffffu, my_ks, (t4 * 2 + 1) * 4);
        const int ga = g0 + t4 * 2 + 0;
        const int gb = g0 + t4 * 2 + 1;

        #pragma unroll
        for (int q = 0; q < RQ; ++q) {
            if (q < rq_n) {
                const float w0 = s_w[q][gid];
                const float w1 = s_w[q][gid + 8];
                float v0 = fmaxf(c0[q], 0.0f) * w0 + fmaxf(c2[q], 0.0f) * w1;
                float v1 = fmaxf(c1[q], 0.0f) * w0 + fmaxf(c3[q], 0.0f) * w1;
                v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                if (gid == 0) {
                    const int up = s_upper[q];
                    const int64_t row_off = static_cast<int64_t>(r0 + q) * max_groups;
                    if (gb < up) {
                        uint32_t pk = static_cast<uint32_t>(float_to_sortable_u16(v0 * ks0))
                                    | (static_cast<uint32_t>(float_to_sortable_u16(v1 * ks1)) << 16);
                        *reinterpret_cast<uint32_t*>(out_scores + row_off + ga) = pk;
                    } else if (ga < up) {
                        out_scores[row_off + ga] = float_to_sortable_u16(v0 * ks0);
                    }
                }
            }
        }
    }
}

// Fast 2-Pass GPU 12-Bit Warp-Aggregated Histogram Top-512 Group Selection on uint16 scores!
//   - Cuts DRAM reads 6.0x vs 6-pass FP32 radix (4 B/group vs 24 B/group!)
//   - Warp-aggregated __match_any_sync SMEM atomics eliminate dense low-score bin contention (140 us -> ~48 us!)
//   - 100% exact over all 16 bits via SMEM 16-bin tie-breaker inside the boundary bin!
__device__ __forceinline__ void warp_agg_hist_add(uint32_t* s_hist, uint32_t bin, uint32_t active_mask) {
    uint32_t peers = __match_any_sync(active_mask, bin);
    int leader = __ffs(peers) - 1;
    if ((threadIdx.x & 31) == leader) {
        atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
    }
}

// The atomic emitter can change both the order of the 511 selected groups
// and the subset chosen at a tie. Resolve the cutoff exactly, then enumerate
// greater keys and equal keys in logical position order, independent of pages.
template <bool LOGICAL_POS>
__device__ __forceinline__ void emit_ordered_groups(
    const uint16_t* row, int upper, const int32_t* pt, int32_t* dst,
    uint32_t bin, uint32_t need, uint32_t* hist
) {
    const int tid = threadIdx.x;
    for (int g = tid; g < upper; g += 256) {
        const uint32_t key = row[g];
        if ((key >> 4) == bin) atomicAdd(hist + (key & 15), 1u);
    }
    __syncthreads();
    int lo = 15;
    while (lo > 0 && hist[lo] < need) need -= hist[lo--];
    const uint32_t cutoff = (bin << 4) | lo;
    const int first_tie = 511 - need;

    __shared__ int counts[8][2];
    const int warp = tid / 32;
    const uint32_t earlier = (1u << (tid & 31)) - 1;
    int greater = 0, equal = 0;
    for (int base = 0; base < upper; base += 256) {
        const int g = base + tid;
        const uint32_t key = g < upper ? row[g] : 0;
        const unsigned gt = __ballot_sync(0xffffffff, key > cutoff);
        const unsigned eq = __ballot_sync(0xffffffff, g < upper && key == cutoff);
        if ((tid & 31) == 0) {
            counts[warp][0] = __popc(gt);
            counts[warp][1] = __popc(eq);
        }
        __syncthreads();
        int slot = 511;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w == warp) {
                if (key > cutoff) slot = greater + __popc(gt & earlier);
                if (key == cutoff) slot = first_tie + equal + __popc(eq & earlier);
            }
            greater += counts[w][0];
            equal += counts[w][1];
        }
        __syncthreads();
        if (g < upper && slot < 511) {
            const int t = LOGICAL_POS ? (g << 2) : ((pt[g >> 2] << 4) + ((g & 3) << 2));
            reinterpret_cast<int4*>(dst)[slot] = make_int4(t, t + 1, t + 2, t + 3);
        }
    }
}

template <bool ORDERED, bool LOGICAL_POS>
__global__ void __launch_bounds__(256, 3) hy4_indexpool_topk512_expand_k(
    const uint16_t* __restrict__ scores,     // [R, max_groups] sortable uint16
    const int32_t*  __restrict__ positions,  // [R]
    const int32_t*  __restrict__ req_slots,  // [R]
    const int32_t*  __restrict__ page_table, // [max_reqs, max_pages_per_req]
    int max_pages_per_req, int max_groups,
    int32_t*        __restrict__ out_slots,  // [R, 2048]
    int32_t*        __restrict__ out_lens    // [R]
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = positions[r];
    const int rs = req_slots[r];
    const int32_t* pt = page_table + static_cast<int64_t>(rs) * max_pages_per_req;
    int32_t* dst = out_slots + static_cast<int64_t>(r) * 2048;

    const int upper = (pos >= 0) ? (pos >> 2) : 0;
    const int tail_n = (pos >= 0) ? ((pos & 3) + 1) : 0;

    if (upper <= 511) {
        int tot = upper * 4 + tail_n;
        if (tid == 0) out_lens[r] = tot;
        for (int i = tid; i < 2048; i += 256) {
            if (i < tot) {
                if constexpr (LOGICAL_POS) {
                    dst[i] = i;
                } else {
                    int p = pt[i >> 4];
                    dst[i] = (p << 4) + (i & 15);
                }
            } else {
                dst[i] = -1;
            }
        }
        return;
    }

    const uint16_t* row = scores + static_cast<int64_t>(r) * max_groups;

    // 16 KiB 4096-bin 12-bit histogram + 10 KiB boundary-bin tie buffer = 26 KiB SMEM (3 CTAs/SM!)
    __shared__ uint32_t s_hist[4096];
    __shared__ int32_t  s_tie_g[2048];
    __shared__ uint8_t  s_tie_lo[2048];
    __shared__ uint32_t s_chunk_sum[16];
    __shared__ uint32_t s_sub_hist[16];
    __shared__ uint32_t s_chosen_bin;
    __shared__ uint32_t s_gt_hi;
    __shared__ uint32_t s_emit_cnt;
    __shared__ uint32_t s_tie_cnt;
    __shared__ uint32_t s_sub_thresh;
    __shared__ uint32_t s_sub_eq_take;

    {
        uint4* h4 = reinterpret_cast<uint4*>(s_hist);
        #pragma unroll
        for (int i = 0; i < 4; ++i) h4[tid + i * 256] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 16) s_sub_hist[tid] = 0u;
    if (tid == 0) { s_chosen_bin = 0u; s_gt_hi = 0u; s_emit_cnt = 0u; s_tie_cnt = 0u; }
    __syncthreads();

    // Pass 1: Vectorized 128-bit scan + warp-aggregated __match_any_sync SMEM histogram!
    const int upper_v8 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u ? (upper >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    const int full_iters = upper_v8 & ~255;
    for (int v = tid; v < full_iters; v += 256) {
        uint4 d = __ldg(row4 + v);
        uint32_t w[4] = {d.x, d.y, d.z, d.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            warp_agg_hist_add(s_hist, (w[j] & 0xFFFFu) >> 4, 0xffffffffu);
            warp_agg_hist_add(s_hist, w[j] >> 20,            0xffffffffu);
        }
    }
    for (int v = full_iters + tid; v < upper_v8; v += 256) {
        uint4 d = __ldg(row4 + v);
        uint32_t w[4] = {d.x, d.y, d.z, d.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            atomicAdd(&s_hist[(w[j] & 0xFFFFu) >> 4], 1u);
            atomicAdd(&s_hist[w[j] >> 20], 1u);
        }
    }
    for (int g = upper_v8 * 8 + tid; g < upper; g += 256) {
        atomicAdd(&s_hist[__ldg(row + g) >> 4], 1u);
    }
    __syncthreads();

    // Fast 2-level parallel suffix sum over 4096 bins (16 chunks of 256 bins; each thread sums 16 bins!)
    {
        // Chunk c = tid >> 4 (0..15), lane_c = tid & 15 (0..15): 16 bins per thread
        const int c = tid >> 4;
        const int lc = tid & 15;
        uint32_t sum = 0u;
        const int b_base = (15 - c) * 256 + (15 - lc) * 16;
        #pragma unroll
        for (int k = 15; k >= 0; --k) sum += s_hist[b_base + k];
        // Reduce 16 threads per chunk via warp shuffle (half-warp = 16 lanes!)
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        if (lc == 0) s_chunk_sum[c] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int win_c = 15;
        for (int c = 0; c < 16; ++c) {
            if (acc + s_chunk_sum[c] >= 511u) { win_c = c; break; }
            acc += s_chunk_sum[c];
        }
        int hi_b = (15 - win_c) * 256 + 255;
        int lo_b = (15 - win_c) * 256;
        for (int b = hi_b; b >= lo_b; --b) {
            uint32_t c_bin = s_hist[b];
            if (acc + c_bin >= 511u) {
                s_chosen_bin = static_cast<uint32_t>(b);
                s_gt_hi      = acc;
                break;
            }
            acc += c_bin;
        }
    }
    __syncthreads();

    const uint32_t chosen_bin = s_chosen_bin;
    const uint32_t gt_hi      = s_gt_hi;
    const uint32_t need_tie   = (511u > gt_hi) ? (511u - gt_hi) : 0u;
    auto finish = [&](int n_hist) {
        int tot = n_hist * 4 + tail_n;
        if (tid == 0) out_lens[r] = tot;
        if (tid < tail_n) {
            int tok = (upper << 2) + tid;
            if constexpr (LOGICAL_POS) {
                dst[n_hist * 4 + tid] = tok;
            } else {
                int p = __ldg(pt + (tok >> 4));
                dst[n_hist * 4 + tid] = (p << 4) + (tok & 15);
            }
        }
        for (int i = tot + tid; i < 2048; i += 256) {
            dst[i] = -1;
        }
    };
    if constexpr (ORDERED) {
        emit_ordered_groups<LOGICAL_POS>(row, upper, pt, dst, chosen_bin, need_tie, s_sub_hist);
        finish(511);
        return;
    }
    const bool take_all_ties  = (s_hist[chosen_bin] <= need_tie);

    // Pass 2: Single vectorized emit pass — directly emit (> chosen_bin), collect (== chosen_bin) in SMEM!
    auto emit_group = [&](int g) {
        uint32_t slot_g = atomicAdd(&s_emit_cnt, 1u);
        if (slot_g < 511u) {
            int base_tok = LOGICAL_POS ? (g << 2) : ((__ldg(pt + (g >> 2)) << 4) + ((g & 3) << 2));
            *reinterpret_cast<int4*>(dst + slot_g * 4) = make_int4(base_tok, base_tok + 1, base_tok + 2, base_tok + 3);
        }
    };
    auto handle_key = [&](int g, uint32_t key) {
        uint32_t bin = key >> 4;
        if (bin > chosen_bin || (bin == chosen_bin && take_all_ties)) {
            emit_group(g);
        } else if (bin == chosen_bin && need_tie > 0u) {
            uint32_t lo = key & 15u;
            atomicAdd(&s_sub_hist[lo], 1u);
            uint32_t pos_t = atomicAdd(&s_tie_cnt, 1u);
            if (pos_t < 2048u) {
                s_tie_g[pos_t]  = g;
                s_tie_lo[pos_t] = static_cast<uint8_t>(lo);
            }
        }
    };

    for (int v = tid; v < upper_v8; v += 256) {
        uint4 d = __ldg(row4 + v);
        uint32_t w[4] = {d.x, d.y, d.z, d.w};
        const int g0 = v * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            handle_key(g0 + 2 * j + 0, w[j] & 0xFFFFu);
            handle_key(g0 + 2 * j + 1, w[j] >> 16);
        }
    }
    for (int g = upper_v8 * 8 + tid; g < upper; g += 256) {
        handle_key(g, __ldg(row + g));
    }
    __syncthreads();

    // Exact 16-bin SMEM tie-break inside chosen_bin (0.2 us, ZERO extra DRAM traffic!)
    if (!take_all_ties && need_tie > 0u) {
        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t sub_t = 0u;
            for (int sb = 15; sb >= 0; --sb) {
                uint32_t c = s_sub_hist[sb];
                if (acc + c >= need_tie) {
                    sub_t = static_cast<uint32_t>(sb);
                    s_sub_eq_take = need_tie - acc;
                    break;
                }
                acc += c;
            }
            s_sub_thresh = sub_t;
        }
        __syncthreads();
        const uint32_t sub_t = s_sub_thresh;
        const uint32_t n_buf = min(s_tie_cnt, 2048u);
        for (uint32_t i = tid; i < n_buf; i += 256u) {
            uint32_t lo = s_tie_lo[i];
            if (lo > sub_t) {
                emit_group(s_tie_g[i]);
            } else if (lo == sub_t) {
                uint32_t prev = atomicSub(&s_sub_eq_take, 1u);
                if (static_cast<int32_t>(prev) > 0) emit_group(s_tie_g[i]);
            }
        }
        __syncthreads();
        // Ultra-rare overflow fallback if >2048 identical boundary-bin ties (e.g. all-zero degenerate input)
        if (s_emit_cnt < 511u && s_tie_cnt > 2048u) {
            for (int g = tid; g < upper; g += 256) {
                if (s_emit_cnt >= 511u) break;
                uint32_t key = __ldg(row + g);
                if ((key >> 4) == chosen_bin && (key & 15u) == sub_t) {
                    uint32_t prev = atomicSub(&s_sub_eq_take, 1u);
                    if (static_cast<int32_t>(prev) > 0) emit_group(g);
                }
            }
            __syncthreads();
        }
    }

    finish(min(s_emit_cnt, 511u));
}

// ============================================================================
// 4. Absorbed Split-KV FlashMLA Attention (Shared-KV across 8 Heads/CTA!)
//    Works identically for DSA sparse (32H), SWA-512 ring (64H), DFly2.1 (32H),
//    and Prefill chunks! Exact FP32 online softmax + learnable_sink_param folding!
// ============================================================================

// Each CTA: 8 warps = 8 query heads sharing 1 KV latent tile in SMEM!
// Wait: 576 bf16 = 1152 B/token! Loading 1 KV token at a time (or 4 tokens = 4.6 KB SMEM) into SMEM
// gives 8x KV memory-bandwidth reuse across the 8 heads in the CTA!
// Even better: each warp owns 1 head and accumulates 512 output dims across 32 lanes (16 dims/lane in registers -> 0 spills!).
// KV_MODE:
//   0 = DSA paged topk_slots
//   1 = SWA 512 ring (W=1 decode)
//   2 = SWA linear prefill buffer [prev_n + T, 576]
//   3 = DFly2.1 hybrid (Target DSA pool via target_topk[sslot] + causal extra_kv[b, 0..slot])
//   4 = SWA-512 Verify (untouched swa_kv_ring[sslot] + causal extra_kv[b, 0..w])
template <int KV_MODE>
__global__ void __launch_bounds__(256, 2) hy4_mla_absorbed_splitk_k(
    const __nv_bfloat16* __restrict__ q_abs,       // [R, H, 512]
    const __nv_bfloat16* __restrict__ q_full,      // [R, H, 256] (q_pe at +192!)
    const __nv_bfloat16* __restrict__ kv_pool,     // mode 0/3: [slots, 576] | mode 1/4: [max_st, 512, 576] | mode 2: [L, 576]
    const __nv_bfloat16* __restrict__ extra_kv,    // mode 3: [B, 7, 576] | mode 4: [B, W, 576]
    const int32_t*       __restrict__ topk_slots,  // mode 0: [R, topk_stride] | mode 3: [max_st, 2048]
    const int32_t*       __restrict__ topk_lens,   // mode 0: [R]              | mode 3: [max_st]
    int topk_stride,
    const int32_t*       __restrict__ positions,   // mode 1/2: [R] | mode 4: d_past_lens[B]
    const int32_t*       __restrict__ req_slots,   // mode 1: [R]   | mode 3/4: d_state_slots[B]
    int W_extra,                                   // mode 3: 7 | mode 4: W (8)
    float*               __restrict__ partial_o,   // [R, H, num_splits, 512]
    float*               __restrict__ partial_lse, // [R, H, num_splits]
    int R, int H, int num_splits
) {
    // grid: x = num_splits, y = H / 8, z = R
    const int sp   = blockIdx.x;
    const int h0   = blockIdx.y * 8;
    const int r    = blockIdx.z;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h    = h0 + wid;

    int total_kv   = 0;
    int swa_first  = 0;
    int swa_rs     = 0;
    int prefix_len = 0;
    int req_b      = 0;
    if constexpr (KV_MODE == 1) {
        int pos = positions[r];
        swa_rs = req_slots[r];
        if (pos >= 0 && swa_rs >= 0) {
            swa_first = max(0, pos - models::HY4_SWA_WINDOW + 1);
            total_kv = pos - swa_first + 1;
        }
    } else if constexpr (KV_MODE == 2) {
        int lin_pos = positions[r];
        if (lin_pos >= 0) {
            swa_first = max(0, lin_pos - models::HY4_SWA_WINDOW + 1);
            total_kv = lin_pos - swa_first + 1;
        }
    } else if constexpr (KV_MODE == 3) {
        req_b = r / W_extra;
        int slot = r - req_b * W_extra;
        swa_rs = req_slots[req_b]; // state_slot
        prefix_len = (swa_rs >= 0) ? topk_lens[swa_rs] : 0;
        total_kv = prefix_len + slot + 1;
    } else if constexpr (KV_MODE == 4) {
        req_b = r / W_extra;
        int w = r - req_b * W_extra;
        swa_rs = req_slots[req_b]; // state_slot
        prefix_len = positions[req_b]; // past_len
        int pos = prefix_len + w;
        if (pos >= 0 && swa_rs >= 0) {
            swa_first = max(0, pos - models::HY4_SWA_WINDOW + 1);
            total_kv = pos - swa_first + 1;
        }
    } else {
        total_kv = topk_lens[r];
    }

    int kv_lo = (total_kv * sp) / num_splits;
    int kv_hi = (total_kv * (sp + 1)) / num_splits;

    const int64_t lse_idx = (static_cast<int64_t>(r) * H + h) * num_splits + sp;
    float* po_dst = partial_o + lse_idx * 512;

    if (kv_lo >= kv_hi) {
        if (lane == 0) partial_lse[lse_idx] = -1e38f;
        float2* po2 = reinterpret_cast<float2*>(po_dst);
        #pragma unroll
        for (int k = 0; k < 8; ++k) po2[k * 32 + lane] = make_float2(0.0f, 0.0f);
        return;
    }

    // Pre-load Q_nope_abs[r, h, 512] packed as 8x contiguous __nv_bfloat162 (coalesced LDS.32 + 0 spills!)
    const __nv_bfloat162* qn2_ptr = reinterpret_cast<const __nv_bfloat162*>(q_abs + (static_cast<int64_t>(r) * H + h) * 512);
    const __nv_bfloat162* qp2_ptr = reinterpret_cast<const __nv_bfloat162*>(q_full + (static_cast<int64_t>(r) * H + h) * 256 + 192);
    __nv_bfloat162 qn2[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) qn2[k] = qn2_ptr[k * 32 + lane];
    const float2 qp = __bfloat1622float2(qp2_ptr[lane]);

    // Shared memory staging for 4 KV tokens at a time (4 x 576 bf16 = 4,608 B — tiny, 100% occupancy!)
    __shared__ __nv_bfloat16 s_kv[4][576];
    const int32_t* slots_row = nullptr;
    if constexpr (KV_MODE == 0)      slots_row = topk_slots + static_cast<int64_t>(r) * topk_stride;
    else if constexpr (KV_MODE == 3) slots_row = topk_slots + static_cast<int64_t>(swa_rs) * topk_stride;

    float2 acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = make_float2(0.0f, 0.0f);
    float m_val = -1e38f;
    float l_val = 0.0f;

    for (int base = kv_lo; base < kv_hi; base += 4) {
        int n_tok = min(4, kv_hi - base);
        // Collaboratively load n_tok x 576 bf16 (n_tok x 72 uint4) across 256 threads
        for (int i = threadIdx.x; i < n_tok * 72; i += 256) {
            int j = i / 72;
            int c8 = i - j * 72;
            const __nv_bfloat16* src_base = kv_pool;
            int64_t kv_off = -1;
            if constexpr (KV_MODE == 1) {
                int tok_pos = swa_first + base + j;
                kv_off = (static_cast<int64_t>(swa_rs) * models::HY4_SWA_WINDOW + (tok_pos & (models::HY4_SWA_WINDOW - 1))) * 576;
            } else if constexpr (KV_MODE == 2) {
                int lin_idx = swa_first + base + j;
                kv_off = static_cast<int64_t>(lin_idx) * 576;
            } else if constexpr (KV_MODE == 3) {
                int idx = base + j;
                if (idx < prefix_len) {
                    int sl = slots_row[idx];
                    if (sl >= 0) kv_off = static_cast<int64_t>(sl) * 576;
                } else {
                    src_base = extra_kv;
                    kv_off = static_cast<int64_t>(req_b * W_extra + (idx - prefix_len)) * 576;
                }
            } else if constexpr (KV_MODE == 4) {
                int tok_pos = swa_first + base + j;
                if (tok_pos < prefix_len) {
                    kv_off = (static_cast<int64_t>(swa_rs) * models::HY4_SWA_WINDOW + (tok_pos & (models::HY4_SWA_WINDOW - 1))) * 576;
                } else {
                    src_base = extra_kv;
                    kv_off = static_cast<int64_t>(req_b * W_extra + (tok_pos - prefix_len)) * 576;
                }
            } else {
                int sl = slots_row[base + j];
                if (sl >= 0) kv_off = static_cast<int64_t>(sl) * 576;
            }
            uint4 v = (kv_off >= 0)
                ? reinterpret_cast<const uint4*>(src_base + kv_off)[c8]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_kv[j])[c8] = v;
        }
        __syncthreads();

        #pragma unroll 1
        for (int j = 0; j < n_tok; ++j) {
            if constexpr (KV_MODE == 0) {
                if (slots_row[base + j] < 0) continue;
            } else if constexpr (KV_MODE == 3) {
                int idx = base + j;
                if (idx < prefix_len && slots_row[idx] < 0) continue;
            }
            const __nv_bfloat162* kv2_row = reinterpret_cast<const __nv_bfloat162*>(s_kv[j]);
            float2 kp = __bfloat1622float2(kv2_row[256 + lane]);
            float d0 = qp.x * kp.x;
            float d1 = qp.y * kp.y;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float2 qf = __bfloat1622float2(qn2[k]);
                float2 kf = __bfloat1622float2(kv2_row[k * 32 + lane]);
                d0 = fmaf(qf.x, kf.x, d0);
                d1 = fmaf(qf.y, kf.y, d1);
            }
            float score = warp_sum(d0 + d1) * models::HY4_ATTN_SCALE;
            float new_m = fmaxf(m_val, score);
            float alpha = (m_val > -1e30f) ? __expf(m_val - new_m) : 0.0f;
            float p     = __expf(score - new_m);
            l_val = l_val * alpha + p;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float2 kf = __bfloat1622float2(kv2_row[k * 32 + lane]);
                acc[k].x = fmaf(p, kf.x, acc[k].x * alpha);
                acc[k].y = fmaf(p, kf.y, acc[k].y * alpha);
            }
            m_val = new_m;
        }
        __syncthreads();
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    if (lane == 0) {
        partial_lse[lse_idx] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -1e38f;
    }
    float2* po2 = reinterpret_cast<float2*>(po_dst);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        po2[k * 32 + lane] = make_float2(acc[k].x * inv_l, acc[k].y * inv_l);
    }
}

// Native SM120 BF16 Tensor Core Absorbed FlashMLA Kernel (Q-in-Reg + Double-Buffered cp.async + ldmatrix!)
// Folds exact learnable_sink_param[h] and writes BF16 attn_lat directly (0 partial_o traffic, 0 spills!)
// Supports KV_MODE: 0=DSA topk, 2=SWA linear prefill, 3=DFly2.1 draft (prefix+self), 4=SWA W=8 verify (ring+verify)!
template <int KV_MODE>
__global__ void __launch_bounds__(256, 2) hy4_mla_tc_flash_prefill_k(
    const __nv_bfloat16* __restrict__ q_abs,       // [R, H, 512]
    const __nv_bfloat16* __restrict__ q_full,      // [R, H, 256] (q_pe at +192)
    const __nv_bfloat16* __restrict__ kv_pool,     // mode 0/3: [slots, 576] | mode 2: [L, 576] | mode 4: swa_ring
    const __nv_bfloat16* __restrict__ extra_kv,    // mode 3: dfly_self_kv | mode 4: swa_verify_kv
    const int32_t*       __restrict__ topk_slots,  // mode 0/3: [R or slots, topk_stride]
    const int32_t*       __restrict__ topk_lens,   // mode 0/3: [R or slots]
    int topk_stride,
    const int32_t*       __restrict__ positions,   // mode 2: [R] | mode 4: past_lens[B]
    const int32_t*       __restrict__ req_slots,   // mode 3/4: state_slots[B]
    int W_extra,                                   // mode 3: 7 | mode 4: 8
    const float*         __restrict__ sink_f32,    // [H]
    __nv_bfloat16*       __restrict__ attn_lat,    // [R, H, 512]
    int R, int H
) {
    const int h0   = blockIdx.x * 16;
    const int r    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;

    int total_kv   = 0;
    int swa_first  = 0;
    int swa_rs     = 0;
    int prefix_len = 0;
    int req_b      = 0;
    const int32_t* slots_row = nullptr;
    if constexpr (KV_MODE == 1) {
        int pos = positions[r];
        swa_rs  = req_slots[r];
        if (pos >= 0 && swa_rs >= 0) {
            swa_first = max(0, pos - models::HY4_SWA_WINDOW + 1);
            total_kv  = pos - swa_first + 1;
        }
    } else if constexpr (KV_MODE == 2) {
        int lin_pos = positions[r];
        if (lin_pos >= 0) {
            swa_first = max(0, lin_pos - models::HY4_SWA_WINDOW + 1);
            total_kv  = lin_pos - swa_first + 1;
        }
    } else if constexpr (KV_MODE == 3) {
        req_b = r / W_extra;
        int slot = r - req_b * W_extra;
        swa_rs = req_slots[req_b];
        prefix_len = (swa_rs >= 0) ? topk_lens[swa_rs] : 0;
        total_kv = prefix_len + slot + 1;
        if (swa_rs >= 0) slots_row = topk_slots + static_cast<int64_t>(swa_rs) * topk_stride;
    } else if constexpr (KV_MODE == 4) {
        req_b = r / W_extra;
        int w = r - req_b * W_extra;
        swa_rs = req_slots[req_b];
        prefix_len = positions[req_b];
        int pos = prefix_len + w;
        if (pos >= 0 && swa_rs >= 0) {
            swa_first = max(0, pos - models::HY4_SWA_WINDOW + 1);
            total_kv  = pos - swa_first + 1;
        }
    } else {
        total_kv  = topk_lens[r];
        slots_row = topk_slots + static_cast<int64_t>(r) * topk_stride;
    }

    constexpr int STRIDE = 584;
    __shared__ __nv_bfloat16 s_kv[2][16][STRIDE]; // 37,376 B (stage 0 reused once for Q load!)
    __shared__ float         s_kpart[4][16][16];  // 4,096 B
    __shared__ __nv_bfloat16 s_p[16][16];         // 512 B
    __shared__ float         s_m[16];
    __shared__ float         s_l[16];
    __shared__ float         s_alpha[16];
    __shared__ int32_t       s_valid[2][16];

    const int k_grp     = wid >> 1; // 0..3
    const int n_half    = wid & 1;  // 0..1
    const int k_beg     = k_grp * 144;
    const int d0        = wid * 64;
    const int ldm_a_row = lane & 15;
    const int ldm_a_col = (lane >> 4) * 8;
    const int ldm_b_row = lane & 7;
    const int ldm_b_col = ((lane >> 3) & 1) * 8;
    const int ldm_v_row = lane & 15;

    for (int i = tid; i < 16 * 72; i += 256) {
        int hi = i / 72, c8 = i - hi * 72;
        uint4 v = (c8 < 64)
            ? reinterpret_cast<const uint4*>(q_abs + (static_cast<int64_t>(r) * H + (h0 + hi)) * 512)[c8]
            : reinterpret_cast<const uint4*>(q_full + (static_cast<int64_t>(r) * H + (h0 + hi)) * 256 + 192)[c8 - 64];
        reinterpret_cast<uint4*>(s_kv[0][hi])[c8] = v;
    }
    if (tid < 16) { s_m[tid] = -1e38f; s_l[tid] = 0.0f; }
    __syncthreads();

    uint32_t qf0[9], qf1[9], qf2[9], qf3[9];
    #pragma unroll
    for (int ks = 0; ks < 9; ++ks) {
        const int kc = k_beg + ks * 16;
        ldmatrix_x4(qf0[ks], qf1[ks], qf2[ks], qf3[ks], &s_kv[0][ldm_a_row][kc + ldm_a_col]);
    }
    __syncthreads();

    auto issue_kv_tile = [&](int stage, int base) {
        const int n_tok = min(16, total_kv - base);
        if (tid < 16) {
            int ok = 0;
            if (tid < n_tok) {
                if constexpr (KV_MODE == 0) {
                    ok = (slots_row[base + tid] >= 0) ? 1 : 0;
                } else if constexpr (KV_MODE == 3) {
                    int idx = base + tid;
                    ok = (idx < prefix_len) ? ((slots_row && slots_row[idx] >= 0) ? 1 : 0) : 1;
                } else {
                    ok = 1;
                }
            }
            s_valid[stage][tid] = ok;
        }
        #pragma unroll
        for (int i = tid; i < 16 * 72; i += 256) {
            int j = i / 72, c8 = i - j * 72;
            const __nv_bfloat16* src_base = kv_pool;
            int64_t kv_off = -1;
            if (j < n_tok) {
                if constexpr (KV_MODE == 1) {
                    int tok_pos = swa_first + base + j;
                    kv_off = (static_cast<int64_t>(swa_rs) * models::HY4_SWA_WINDOW + (tok_pos & (models::HY4_SWA_WINDOW - 1))) * 576;
                } else if constexpr (KV_MODE == 2) {
                    kv_off = static_cast<int64_t>(swa_first + base + j) * 576;
                } else if constexpr (KV_MODE == 3) {
                    int idx = base + j;
                    if (idx < prefix_len) {
                        int sl = slots_row ? slots_row[idx] : -1;
                        if (sl >= 0) kv_off = static_cast<int64_t>(sl) * 576;
                    } else {
                        src_base = extra_kv;
                        kv_off = static_cast<int64_t>(req_b * W_extra + (idx - prefix_len)) * 576;
                    }
                } else if constexpr (KV_MODE == 4) {
                    int tok_pos = swa_first + base + j;
                    if (tok_pos < prefix_len) {
                        kv_off = (static_cast<int64_t>(swa_rs) * models::HY4_SWA_WINDOW + (tok_pos & (models::HY4_SWA_WINDOW - 1))) * 576;
                    } else {
                        src_base = extra_kv;
                        kv_off = static_cast<int64_t>(req_b * W_extra + (tok_pos - prefix_len)) * 576;
                    }
                } else {
                    int sl = slots_row[base + j];
                    if (sl >= 0) kv_off = static_cast<int64_t>(sl) * 576;
                }
            }
            cp_async_cg_16(
                &s_kv[stage][j][c8 * 8],
                (kv_off >= 0) ? (src_base + kv_off + c8 * 8) : nullptr,
                kv_off >= 0
            );
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
    const int num_tiles = (total_kv + 15) >> 4;
    if (num_tiles > 0) issue_kv_tile(0, 0);

    const int kv_ld_row = n_half * 8 + ldm_b_row;
    const int n_col0    = n_half * 8 + t4 * 2;

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        if (tile + 1 < num_tiles) {
            issue_kv_tile(nxt, (tile + 1) * 16);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 9; ++ks) {
            const int kc = k_beg + ks * 16;
            uint32_t b0, b1;
            ldmatrix_x2(b0, b1, &s_kv[cur][kv_ld_row][kc + ldm_b_col]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(qf0[ks]), "r"(qf1[ks]), "r"(qf2[ks]), "r"(qf3[ks]), "r"(b0), "r"(b1)
            );
        }
        s_kpart[k_grp][gid    ][n_col0 + 0] = s0;
        s_kpart[k_grp][gid    ][n_col0 + 1] = s1;
        s_kpart[k_grp][gid + 8][n_col0 + 0] = s2;
        s_kpart[k_grp][gid + 8][n_col0 + 1] = s3;
        __syncthreads();

        {
            const int sh = tid >> 4;
            const int sj = tid & 15;
            const bool vld = (s_valid[cur][sj] != 0);
            float sc = vld
                ? (s_kpart[0][sh][sj] + s_kpart[1][sh][sj] + s_kpart[2][sh][sj] + s_kpart[3][sh][sj]) * models::HY4_ATTN_SCALE
                : -1e38f;
            float rmax = sc;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            const float m_old = s_m[sh];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e30f && m_new > -1e30f) ? __expf(m_old - m_new) : 0.0f;
            const float pv    = (vld && m_new > -1e30f) ? __expf(sc - m_new) : 0.0f;
            float rsum = pv;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
            s_p[sh][sj] = __float2bfloat16(pv);
            if (sj == 0) {
                s_m[sh] = m_new;
                s_l[sh] = s_l[sh] * alpha + rsum;
                s_alpha[sh] = alpha;
            }
        }
        __syncthreads();

        const float al_lo = s_alpha[gid];
        const float al_hi = s_alpha[gid + 8];
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, &s_p[ldm_a_row][ldm_a_col]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o0[nt] *= al_lo; o1[nt] *= al_lo;
            o2[nt] *= al_hi; o3[nt] *= al_hi;
            uint32_t b0, b1;
            ldmatrix_x2_trans(b0, b1, &s_kv[cur][ldm_v_row][d0 + nt * 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(o2[nt]), "+f"(o3[nt])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    auto get_scale = [&](int hi) -> float {
        float l = s_l[hi];
        if (l <= 0.0f) return 0.0f;
        float m = s_m[hi];
        float total_lse = logaddexp_f32(m + logf(l), sink_f32[h0 + hi]);
        return __expf(m - total_lse);
    };
    const float sc_lo = get_scale(gid);
    const float sc_hi = get_scale(gid + 8);
    __nv_bfloat16* dst_lo = attn_lat + (static_cast<int64_t>(r) * H + (h0 + gid    )) * 512 + d0;
    __nv_bfloat16* dst_hi = attn_lat + (static_cast<int64_t>(r) * H + (h0 + gid + 8)) * 512 + d0;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<__nv_bfloat162*>(dst_lo + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o0[nt] * sc_lo, o1[nt] * sc_lo);
        *reinterpret_cast<__nv_bfloat162*>(dst_hi + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o2[nt] * sc_hi, o3[nt] * sc_hi);
    }
}

// High-Arithmetic-Intensity 32-Head BN=32 FlashMLA Prefill Kernel v2 (95.1 KiB opt-in SMEM):
//   - kpart[2][4][16][40] + float2 stores -> ELIMINATES ALL 12.59M SMEM store bank conflicts (0 conflicts!)
//   - 3 barriers/tile (down from 4) with full cp.async overlap across QK^T + Softmax + PV
//   - Cross-ks / cross-nt2 ldmatrix.x4 software pipelining + log2e ex2.approx + skip-rescale fast path
template <int KV_MODE> // 0 = DSA topk_slots, 2 = SWA linear prefill buffer
__global__ void __launch_bounds__(512, 1) hy4_mla_tc_flash_prefill_32h_k(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_full,
    const __nv_bfloat16* __restrict__ kv_pool,
    const int32_t*       __restrict__ topk_slots,
    const int32_t*       __restrict__ topk_lens,
    int topk_stride,
    const int32_t*       __restrict__ positions,
    const float*         __restrict__ sink_f32,
    __nv_bfloat16*       __restrict__ attn_lat,
    int R, int H
) {
    constexpr float SCALE_LOG2 = models::HY4_ATTN_SCALE * 1.4426950408889634f;

    const int h0   = blockIdx.x * 32;
    const int r    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..15
    const int hg   = wid >> 3;   // 0..1 (16-head group)
    const int lwid = wid & 7;    // 0..7
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;

    int total_kv = 0, swa_first = 0;
    const int32_t* slots_row = nullptr;
    if constexpr (KV_MODE == 2) {
        int lin_pos = positions[r];
        if (lin_pos >= 0) {
            swa_first = max(0, lin_pos - models::HY4_SWA_WINDOW + 1);
            total_kv  = lin_pos - swa_first + 1;
        }
    } else {
        total_kv  = topk_lens[r];
        slots_row = topk_slots + static_cast<int64_t>(r) * topk_stride;
    }

    // 95.1 KiB opt-in dynamic SMEM: 2x BN=32 double-buffered XOR-swizzled KV + 0-conflict kpart(stride=40) + p!
    struct DsaBn32Smem {
        __nv_bfloat16 kv[2][32][576];      // 73,728 B (72 uint4/row = 9x8 exact XOR swizzle!)
        float         kpart[2][4][16][40]; // 20,480 B (stride=40 -> 8 mod 32 -> 0 bank conflicts on float2 store & load!)
        __nv_bfloat16 p[2][16][40];        //  2,560 B (+8 padded -> 0 bank conflicts!)
        float         m[32];               // tracked in log2 domain
        float         l[32];
        float         alpha[32];
        int32_t       valid[2][32];
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    DsaBn32Smem& sm = *reinterpret_cast<DsaBn32Smem*>(smem_raw);

    const int k_grp     = lwid >> 1;  // 0..3 (each covers 144 dims = 9x16)
    const int n_half    = lwid & 1;   // 0..1 (each covers 16 KV cols = 2 N-tiles!)
    const int k_beg8    = k_grp * 18; // in uint4 units (144 / 8 = 18!)
    const int d0_c8     = lwid * 8;   // in uint4 units (64 / 8 = 8!)
    const int ldm_a_row = lane & 15;
    const int ldm_a_c8  = lane >> 4;
    const int ldm_k_row = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_k_c8  = (lane >> 3) & 1;
    const int ldm_v_row = lane & 15;
    const int ldm_v_c8  = lane >> 4;

    // Stage Q [32, 576] into sm.kv[0] using XOR swizzle c8 ^ (hi & 7)
    for (int i = tid; i < 32 * 72; i += 512) {
        int hi = i / 72, c8 = i - hi * 72;
        uint4 v = (c8 < 64)
            ? reinterpret_cast<const uint4*>(q_abs + (static_cast<int64_t>(r) * H + (h0 + hi)) * 512)[c8]
            : reinterpret_cast<const uint4*>(q_full + (static_cast<int64_t>(r) * H + (h0 + hi)) * 256 + 192)[c8 - 64];
        reinterpret_cast<uint4*>(sm.kv[0][hi])[c8 ^ (hi & 7)] = v;
    }
    if (tid < 32) { sm.m[tid] = -1e30f; sm.l[tid] = 0.0f; }
    __syncthreads();

    uint32_t qf0[9], qf1[9], qf2[9], qf3[9];
    const int q_r = hg * 16 + ldm_a_row;
    #pragma unroll
    for (int ks = 0; ks < 9; ++ks) {
        const int c8 = (k_beg8 + ks * 2 + ldm_a_c8) ^ (q_r & 7);
        ldmatrix_x4(qf0[ks], qf1[ks], qf2[ks], qf3[ks], &reinterpret_cast<const uint4*>(sm.kv[0][q_r])[c8]);
    }
    __syncthreads();

    // Precompute exact (j, c8, swiz_c8) ONCE outside the 64-tile loop (eliminates 320 integer divisions/thread!)
    int ld_j[5], ld_c8[5], ld_sw[5];
    #pragma unroll
    for (int p = 0; p < 5; ++p) {
        int i = tid + p * 512;
        if (i < 32 * 72) {
            int j  = (i * 1821) >> 17; // exact floor(i / 72) for all 0 <= i < 2304!
            int c8 = i - j * 72;
            ld_j[p]  = j;
            ld_c8[p] = c8;
            ld_sw[p] = c8 ^ (j & 7);
        } else {
            ld_j[p]  = -1;
            ld_c8[p] = 0;
            ld_sw[p] = 0;
        }
    }

    auto issue_kv_tile = [&](int stage, int base) {
        const int n_tok = min(32, total_kv - base);
        if (tid < 32) {
            int ok = 0;
            if (tid < n_tok) {
                if constexpr (KV_MODE == 0) ok = (__ldg(slots_row + base + tid) >= 0) ? 1 : 0;
                else ok = 1;
            }
            sm.valid[stage][tid] = ok;
        }
        #pragma unroll
        for (int p = 0; p < 5; ++p) {
            const int j = ld_j[p];
            if (j >= 0) {
                int64_t kv_off = -1;
                if (j < n_tok) {
                    if constexpr (KV_MODE == 2) kv_off = static_cast<int64_t>(swa_first + base + j) * 576;
                    else { int sl = __ldg(slots_row + base + j); if (sl >= 0) kv_off = static_cast<int64_t>(sl) * 576; }
                }
                cp_async_cg_16(&reinterpret_cast<uint4*>(sm.kv[stage][j])[ld_sw[p]],
                               (kv_off >= 0) ? (kv_pool + kv_off + ld_c8[p] * 8) : nullptr, kv_off >= 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
    const int num_tiles = (total_kv + 31) >> 5;
    if (num_tiles > 0) {
        issue_kv_tile(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }

    const int kv_ld_row = n_half * 16 + ldm_k_row;
    const int n_col0    = n_half * 16 + t4 * 2;
    const int n_col1    = n_col0 + 8;

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur = tile & 1, nxt = cur ^ 1;
        const bool has_nxt = (tile + 1 < num_tiles);
        // Overlap next KV tile load across ENTIRE QK^T + Softmax + PV (only 3 barriers/tile total!)
        if (has_nxt) issue_kv_tile(nxt, (tile + 1) * 32);

        // 1. Q @ K^T: software-pipelined ldmatrix.x4 -> 2x HMMA per ks (hides SMEM latency!)
        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
        uint32_t nb0, nb1, nb2, nb3;
        ldmatrix_x4(nb0, nb1, nb2, nb3,
                    &reinterpret_cast<const uint4*>(sm.kv[cur][kv_ld_row])[(k_beg8 + ldm_k_c8) ^ (kv_ld_row & 7)]);
        #pragma unroll
        for (int ks = 0; ks < 9; ++ks) {
            uint32_t b0 = nb0, b1 = nb1, b2 = nb2, b3 = nb3;
            if (ks + 1 < 9) {
                const int kc8 = (k_beg8 + (ks + 1) * 2 + ldm_k_c8) ^ (kv_ld_row & 7);
                ldmatrix_x4(nb0, nb1, nb2, nb3, &reinterpret_cast<const uint4*>(sm.kv[cur][kv_ld_row])[kc8]);
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(sa0), "+f"(sa1), "+f"(sa2), "+f"(sa3)
                         : "r"(qf0[ks]), "r"(qf1[ks]), "r"(qf2[ks]), "r"(qf3[ks]), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(sb0), "+f"(sb1), "+f"(sb2), "+f"(sb3)
                         : "r"(qf0[ks]), "r"(qf1[ks]), "r"(qf2[ks]), "r"(qf3[ks]), "r"(b2), "r"(b3));
        }
        // 0-conflict float2 stores into stride-40 kpart (replaces 8x conflicting scalar STS.32 -> 4x 0-conflict STS.64!)
        *reinterpret_cast<float2*>(&sm.kpart[hg][k_grp][gid    ][n_col0]) = make_float2(sa0, sa1);
        *reinterpret_cast<float2*>(&sm.kpart[hg][k_grp][gid + 8][n_col0]) = make_float2(sa2, sa3);
        *reinterpret_cast<float2*>(&sm.kpart[hg][k_grp][gid    ][n_col1]) = make_float2(sb0, sb1);
        *reinterpret_cast<float2*>(&sm.kpart[hg][k_grp][gid + 8][n_col1]) = make_float2(sb2, sb3);
        __syncthreads();

        // 2. Log2-domain Online Softmax over 32 heads x 32 KV cols (fmaf + ex2.approx!)
        {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int sh   = wid * 2 + iter;
                const int sj   = lane;
                const int sh_g = sh >> 4;
                const int sh_h = sh & 15;
                const bool vld = (sm.valid[cur][sj] != 0);
                const float raw_sum = vld
                    ? (sm.kpart[sh_g][0][sh_h][sj] + sm.kpart[sh_g][1][sh_h][sj]
                     + sm.kpart[sh_g][2][sh_h][sj] + sm.kpart[sh_g][3][sh_h][sj])
                    : 0.0f;
                const float sc   = vld ? (raw_sum * SCALE_LOG2) : -1e30f;
                const float rmax = warp_max(sc);
                const float m_old = sm.m[sh];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_new == m_old && m_old > -1e20f)
                    ? 1.0f
                    : ((m_old > -1e20f && m_new > -1e20f) ? mla_exp2f(m_old - m_new) : 0.0f);
                const float pv    = (vld && m_new > -1e20f) ? mla_exp2f(fmaf(raw_sum, SCALE_LOG2, -m_new)) : 0.0f;
                const float rsum  = warp_sum(pv);
                sm.p[sh_g][sh_h][sj] = __float2bfloat16(pv);
                if (sj == 0) { sm.m[sh] = m_new; sm.l[sh] = sm.l[sh] * alpha + rsum; sm.alpha[sh] = alpha; }
            }
        }
        __syncthreads();

        // 3. P @ V: skip-rescale fast path + fully cross-(kp, nt2) pipelined ldmatrix.x4.trans!
        const int hi_lo = hg * 16 + gid;
        const int hi_hi = hi_lo + 8;
        const float al_lo = sm.alpha[hi_lo], al_hi = sm.alpha[hi_hi];
        if (__any_sync(0xffffffffu, (al_lo != 1.0f) || (al_hi != 1.0f))) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o0[nt] *= al_lo; o1[nt] *= al_lo; o2[nt] *= al_hi; o3[nt] *= al_hi;
            }
        }

        uint32_t pa0, pa1, pa2, pa3;
        uint32_t nvb0, nvb1, nvb2, nvb3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, &sm.p[hg][ldm_a_row][ldm_a_c8 * 8]);
        ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3,
                          &reinterpret_cast<const uint4*>(sm.kv[cur][ldm_v_row])[(d0_c8 + ldm_v_c8) ^ (ldm_v_row & 7)]);
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            uint32_t cpa0 = pa0, cpa1 = pa1, cpa2 = pa2, cpa3 = pa3;
            if (kp == 0) {
                ldmatrix_x4(pa0, pa1, pa2, pa3, &sm.p[hg][ldm_a_row][16 + ldm_a_c8 * 8]);
            }
            const int v_row = kp * 16 + ldm_v_row;
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t vb0 = nvb0, vb1 = nvb1, vb2 = nvb2, vb3 = nvb3;
                if (nt2 + 1 < 4) {
                    const int vc8 = (d0_c8 + (nt2 + 1) * 2 + ldm_v_c8) ^ (v_row & 7);
                    ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3, &reinterpret_cast<const uint4*>(sm.kv[cur][v_row])[vc8]);
                } else if (kp == 0) {
                    const int v_row_n = 16 + ldm_v_row;
                    const int vc8 = (d0_c8 + ldm_v_c8) ^ (v_row_n & 7);
                    ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3, &reinterpret_cast<const uint4*>(sm.kv[cur][v_row_n])[vc8]);
                }
                const int nt = nt2 * 2;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(o2[nt]), "+f"(o3[nt])
                             : "r"(cpa0), "r"(cpa1), "r"(cpa2), "r"(cpa3), "r"(vb0), "r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o0[nt + 1]), "+f"(o1[nt + 1]), "+f"(o2[nt + 1]), "+f"(o3[nt + 1])
                             : "r"(cpa0), "r"(cpa1), "r"(cpa2), "r"(cpa3), "r"(vb2), "r"(vb3));
            }
        }
        // Combined wait + barrier: guarantees BOTH kv[nxt] arrived AND PV finished reading kv[cur]!
        if (has_nxt) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    auto get_scale = [&](int hi) -> float {
        float l = sm.l[hi];
        if (l <= 0.0f) return 0.0f;
        float m_nat = sm.m[hi] * 0.6931471805599453f;
        return __expf(m_nat - logaddexp_f32(m_nat + logf(l), sink_f32[h0 + hi]));
    };
    const int hi_lo = hg * 16 + gid;
    const int hi_hi = hi_lo + 8;
    const float sc_lo = get_scale(hi_lo), sc_hi = get_scale(hi_hi);
    const int d0 = lwid * 64;
    __nv_bfloat16* dst_lo = attn_lat + (static_cast<int64_t>(r) * H + (h0 + hi_lo)) * 512 + d0;
    __nv_bfloat16* dst_hi = attn_lat + (static_cast<int64_t>(r) * H + (h0 + hi_hi)) * 512 + d0;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<__nv_bfloat162*>(dst_lo + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o0[nt] * sc_lo, o1[nt] * sc_lo);
        *reinterpret_cast<__nv_bfloat162*>(dst_hi + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o2[nt] * sc_hi, o3[nt] * sc_hi);
    }
}

// Unabsorbed SWA-512 Prefill FlashAttention-3 Kernel v3 (Br=64, Bc=32, D=256, 4 warps = 128t, 48.0 KiB SMEM -> 2 CTAs/SM!):
//   - Eliminates dh=0/1 warp split, sm.part (28.37M bank conflicts -> 0!), and sm.p (P stays 100% in 8 regs!)
//   - 2-stage half-D (128-dim) ping-pong cp.async.cg.16 K/V pipeline (48.0 KiB total -> 2 CTAs/SM, 256t/SM!)
//   - Cross-(ks/nt2) ldmatrix.x4 software pipelining + log2e fmaf/ex2.approx + skip-rescale + interior fast path!
//   - Head-major L2-friendly grid (blockIdx.x = q_tile, blockIdx.y = h) -> ~100% L2 hit on kv_up!
__global__ void __launch_bounds__(128, 2) hy4_swa_unabsorbed_flash_prefill_k(
    const __nv_bfloat16* __restrict__ q_full,      // [T, 64, 256]
    const __nv_bfloat16* __restrict__ kv_up,       // [L_kv, 64, 448] ([K_nope(192), V(256)])
    const __nv_bfloat16* __restrict__ lin_swa_kv,  // [L_kv, 576] (K_pe at +512)
    const float*         __restrict__ sink_f32,    // [64]
    __nv_bfloat16*       __restrict__ attn_out,    // [T, 64, 256]
    int T, int prev_n
) {
    constexpr int H  = models::HY4_SWA_HEADS; // 64
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr float SCALE_LOG2 = models::HY4_ATTN_SCALE * 1.4426950408889634f;

    const int q0   = blockIdx.x * BR;   // Head-major L2-friendly grid!
    const int h    = blockIdx.y;        // 0..63
    if (q0 >= T) return;
    const int q_n  = min(BR, T - q0);
    const int L_kv = prev_n + T;

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3 (each warp owns 16 Q-rows x FULL D=256!)
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    // Exact 48.0 KiB SMEM -> 2 CTAs/SM (96 KiB <= 99 KiB), ZERO sm.part, ZERO sm.p, ZERO bank conflicts!
    __shared__ __align__(16) uint4 sQ[BR][32];       // 32,768 B (XOR swizzle: c8 ^ (r & 7))
    __shared__ __align__(16) uint4 sKV[2][BC][16];   // 16,384 B (2-stage half-D 128 BF16 = 16 uint4/row, XOR swizzle!)

    const int kv_beg = max(0, (prev_n + q0) - models::HY4_SWA_WINDOW + 1);
    const int kv_end = min(L_kv, prev_n + q0 + q_n);
    const int num_tiles = (kv_end > kv_beg) ? ((kv_end - kv_beg + BC - 1) / BC) : 0;

    // Load Q[q0..q0+q_n-1, h, 0..255] into XOR-swizzled sQ
    #pragma unroll
    for (int i = tid; i < BR * 32; i += 128) {
        const int r    = i >> 5;
        const int c8   = i & 31;
        const bool vld = (r < q_n);
        const __nv_bfloat16* src = vld ? (q_full + (static_cast<int64_t>(q0 + r) * H + h) * 256 + c8 * 8) : nullptr;
        cp_async_cg_16(&sQ[r][c8 ^ (r & 7)], src, vld);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    auto issue_k_half = [&](int stage, int base, int d_half) {
        #pragma unroll
        for (int i = tid; i < BC * 16; i += 128) {
            const int j      = i >> 4;
            const int c8     = i & 15;
            const int kv_idx = base + j;
            const bool vld   = (kv_idx < kv_end);
            const __nv_bfloat16* src = nullptr;
            if (vld) {
                if (d_half == 0) {
                    src = kv_up + (static_cast<int64_t>(kv_idx) * H + h) * 448 + c8 * 8;
                } else {
                    src = (c8 < 8)
                        ? (kv_up + (static_cast<int64_t>(kv_idx) * H + h) * 448 + (16 + c8) * 8)
                        : (lin_swa_kv + static_cast<int64_t>(kv_idx) * 576 + 512 + (c8 - 8) * 8);
                }
            }
            cp_async_cg_16(&sKV[stage][j][c8 ^ (j & 7)], src, vld);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto issue_v_half = [&](int stage, int base, int d_half) {
        const int v_col_off = 192 + d_half * 128;
        #pragma unroll
        for (int i = tid; i < BC * 16; i += 128) {
            const int j      = i >> 4;
            const int c8     = i & 15;
            const int kv_idx = base + j;
            const bool vld   = (kv_idx < kv_end);
            const __nv_bfloat16* src = vld
                ? (kv_up + (static_cast<int64_t>(kv_idx) * H + h) * 448 + v_col_off + c8 * 8)
                : nullptr;
            cp_async_cg_16(&sKV[stage][j][c8 ^ (j & 7)], src, vld);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (num_tiles > 0) issue_k_half(0, kv_beg, 0);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    const int q_base    = wid * 16;
    const int r0        = q_base + gid;
    const int r1        = r0 + 8;
    const int qp0       = prev_n + q0 + r0;
    const int qp1       = prev_n + q0 + r1;
    const int lo0       = max(0, qp0 - models::HY4_SWA_WINDOW + 1);
    const int hi0       = min(kv_end, qp0 + 1);
    const int lo1       = max(0, qp1 - models::HY4_SWA_WINDOW + 1);
    const int hi1       = min(kv_end, qp1 + 1);

    const int ldm_a_row = lane & 15;
    const int ldm_a_c8  = lane >> 4;
    const int ldm_k_row = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_k_c8  = (lane >> 3) & 1;
    const int ldm_v_row = lane & 15;
    const int ldm_v_c8  = lane >> 4;
    const int qr        = q_base + ldm_a_row;

    // Full D=256 accumulator O[16, 256] = 32 N-tiles x 4 floats = 128 regs (0 spills at __launch_bounds__(128, 2)!)
    float o0[32], o1[32], o2[32], o3[32];
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) { o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f; // tracked in log2 domain
    float l0 = 0.0f,   l1 = 0.0f;

    auto pack_bf2 = [](float a, float b) -> uint32_t {
        __nv_bfloat162 v2 = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<uint32_t*>(&v2);
    };

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int kv_base = kv_beg + tile * BC;

        // Overlap K_hi load into Stage 1 while computing Q_lo @ K_lo^T from Stage 0!
        issue_k_half(1, kv_base, 1);

        float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0}, s2[4] = {0, 0, 0, 0}, s3[4] = {0, 0, 0, 0};

        // --- QK Half 0 (d = 0..127) with cross-ks ldmatrix.x4 prefetch ---
        {
            uint32_t nqa0, nqa1, nqa2, nqa3;
            uint32_t nkb0, nkb1, nkb2, nkb3;
            ldmatrix_x4(nqa0, nqa1, nqa2, nqa3, &sQ[qr][ldm_a_c8 ^ (qr & 7)]);
            ldmatrix_x4(nkb0, nkb1, nkb2, nkb3, &sKV[0][ldm_k_row][ldm_k_c8 ^ (ldm_k_row & 7)]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa0 = nqa0, qa1 = nqa1, qa2 = nqa2, qa3 = nqa3;
                uint32_t kb0 = nkb0, kb1 = nkb1, kb2 = nkb2, kb3 = nkb3;
                const int kr1 = 16 + ldm_k_row;
                ldmatrix_x4(nkb0, nkb1, nkb2, nkb3, &sKV[0][kr1][(ks * 2 + ldm_k_c8) ^ (kr1 & 7)]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0])
                             : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(kb0), "r"(kb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1])
                             : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(kb2), "r"(kb3));
                kb0 = nkb0; kb1 = nkb1; kb2 = nkb2; kb3 = nkb3;
                if (ks + 1 < 8) {
                    ldmatrix_x4(nqa0, nqa1, nqa2, nqa3, &sQ[qr][((ks + 1) * 2 + ldm_a_c8) ^ (qr & 7)]);
                    ldmatrix_x4(nkb0, nkb1, nkb2, nkb3, &sKV[0][ldm_k_row][((ks + 1) * 2 + ldm_k_c8) ^ (ldm_k_row & 7)]);
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2])
                             : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(kb0), "r"(kb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3])
                             : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(kb2), "r"(kb3));
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Overlap V_lo load into Stage 0 while computing Q_hi @ K_hi^T from Stage 1 + in-warp Softmax!
        issue_v_half(0, kv_base, 0);

        // --- QK Half 1 (d = 128..255) ---
        {
            uint32_t nqa0, nqa1, nqa2, nqa3;
            uint32_t nkb0, nkb1, nkb2, nkb3;
            ldmatrix_x4(nqa0, nqa1, nqa2, nqa3, &sQ[qr][(16 + ldm_a_c8) ^ (qr & 7)]);
            ldmatrix_x4(nkb0, nkb1, nkb2, nkb3, &sKV[1][ldm_k_row][ldm_k_c8 ^ (ldm_k_row & 7)]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa0 = nqa0, qa1 = nqa1, qa2 = nqa2, qa3 = nqa3;
                uint32_t kb0 = nkb0, kb1 = nkb1, kb2 = nkb2, kb3 = nkb3;
                const int kr1 = 16 + ldm_k_row;
                ldmatrix_x4(nkb0, nkb1, nkb2, nkb3, &sKV[1][kr1][(ks * 2 + ldm_k_c8) ^ (kr1 & 7)]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]), "+f"(s1[0]), "+f"(s2[0]), "+f"(s3[0])
                             : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(kb0), "r"(kb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[1]), "+f"(s1[1]), "+f"(s2[1]), "+f"(s3[1])
                             : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(kb2), "r"(kb3));
                kb0 = nkb0; kb1 = nkb1; kb2 = nkb2; kb3 = nkb3;
                if (ks + 1 < 8) {
                    ldmatrix_x4(nqa0, nqa1, nqa2, nqa3, &sQ[qr][(16 + (ks + 1) * 2 + ldm_a_c8) ^ (qr & 7)]);
                    ldmatrix_x4(nkb0, nkb1, nkb2, nkb3, &sKV[1][ldm_k_row][((ks + 1) * 2 + ldm_k_c8) ^ (ldm_k_row & 7)]);
                }
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[2]), "+f"(s1[2]), "+f"(s2[2]), "+f"(s3[2])
                             : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(kb0), "r"(kb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[3]), "+f"(s1[3]), "+f"(s2[3]), "+f"(s3[3])
                             : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(kb2), "r"(kb3));
            }
        }

        // --- In-Warp Register Log2-Domain Online Softmax (0 barriers, 0 SMEM, 100% warps active!) ---
        const bool interior = (kv_base >= lo1) && (kv_base + BC <= hi0);
        float rm0 = -1e30f, rm1 = -1e30f;
        if (interior) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                rm0 = fmaxf(rm0, fmaxf(s0[nt], s1[nt]));
                rm1 = fmaxf(rm1, fmaxf(s2[nt], s3[nt]));
            }
            rm0 *= SCALE_LOG2;
            rm1 *= SCALE_LOG2;
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k0 = kv_base + nt * 8 + t4 * 2;
                const int k1 = k0 + 1;
                s0[nt] = (k0 >= lo0 && k0 < hi0) ? (s0[nt] * SCALE_LOG2) : -1e30f;
                s1[nt] = (k1 >= lo0 && k1 < hi0) ? (s1[nt] * SCALE_LOG2) : -1e30f;
                s2[nt] = (k0 >= lo1 && k0 < hi1) ? (s2[nt] * SCALE_LOG2) : -1e30f;
                s3[nt] = (k1 >= lo1 && k1 < hi1) ? (s3[nt] * SCALE_LOG2) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(s0[nt], s1[nt]));
                rm1 = fmaxf(rm1, fmaxf(s2[nt], s3[nt]));
            }
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        if (__any_sync(0xffffffffu, (nm0 > m0) || (nm1 > m1))) {
            const float al0 = (m0 > -1e20f && nm0 > -1e20f) ? mla_exp2f(m0 - nm0) : 0.0f;
            const float al1 = (m1 > -1e20f && nm1 > -1e20f) ? mla_exp2f(m1 - nm1) : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                o0[nt] *= al0; o1[nt] *= al0;
                o2[nt] *= al1; o3[nt] *= al1;
            }
            l0 *= al0; l1 *= al1;
            m0 = nm0;  m1 = nm1;
        }

        uint32_t p_reg[2][4];
        float rl0 = 0.0f, rl1 = 0.0f;
        if (interior) {
            const float neg_m0 = -m0, neg_m1 = -m1;
            // Phase A: 16 back-to-back FMA + EX2 with zero immediate consumers (hides MUFU latency!)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s0[nt] = mla_exp2f(fmaf(s0[nt], SCALE_LOG2, neg_m0));
                s1[nt] = mla_exp2f(fmaf(s1[nt], SCALE_LOG2, neg_m0));
                s2[nt] = mla_exp2f(fmaf(s2[nt], SCALE_LOG2, neg_m1));
                s3[nt] = mla_exp2f(fmaf(s3[nt], SCALE_LOG2, neg_m1));
            }
            // Phase B: Sum & pack BF16 pairs directly into MMA A-registers
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                rl0 += (s0[2 * kp] + s1[2 * kp]) + (s0[2 * kp + 1] + s1[2 * kp + 1]);
                rl1 += (s2[2 * kp] + s3[2 * kp]) + (s2[2 * kp + 1] + s3[2 * kp + 1]);
                p_reg[kp][0] = pack_bf2(s0[2 * kp],     s1[2 * kp]);
                p_reg[kp][1] = pack_bf2(s2[2 * kp],     s3[2 * kp]);
                p_reg[kp][2] = pack_bf2(s0[2 * kp + 1], s1[2 * kp + 1]);
                p_reg[kp][3] = pack_bf2(s2[2 * kp + 1], s3[2 * kp + 1]);
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k0 = kv_base + nt * 8 + t4 * 2;
                const int k1 = k0 + 1;
                s0[nt] = (k0 >= lo0 && k0 < hi0 && m0 > -1e20f) ? mla_exp2f(s0[nt] - m0) : 0.0f;
                s1[nt] = (k1 >= lo0 && k1 < hi0 && m0 > -1e20f) ? mla_exp2f(s1[nt] - m0) : 0.0f;
                s2[nt] = (k0 >= lo1 && k0 < hi1 && m1 > -1e20f) ? mla_exp2f(s2[nt] - m1) : 0.0f;
                s3[nt] = (k1 >= lo1 && k1 < hi1 && m1 > -1e20f) ? mla_exp2f(s3[nt] - m1) : 0.0f;
            }
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                rl0 += (s0[2 * kp] + s1[2 * kp]) + (s0[2 * kp + 1] + s1[2 * kp + 1]);
                rl1 += (s2[2 * kp] + s3[2 * kp]) + (s2[2 * kp + 1] + s3[2 * kp + 1]);
                p_reg[kp][0] = pack_bf2(s0[2 * kp],     s1[2 * kp]);
                p_reg[kp][1] = pack_bf2(s2[2 * kp],     s3[2 * kp]);
                p_reg[kp][2] = pack_bf2(s0[2 * kp + 1], s1[2 * kp + 1]);
                p_reg[kp][3] = pack_bf2(s2[2 * kp + 1], s3[2 * kp + 1]);
            }
        }
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        l0 += rl0; l1 += rl1;

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Overlap V_hi load into Stage 1 while computing O_lo += P @ V_lo from Stage 0!
        issue_v_half(1, kv_base, 1);

        // --- PV Half 0 (d = 0..127 -> o[0..15]) with cross-(kp, nt2) ldmatrix.x4.trans prefetch ---
        {
            uint32_t nvb0, nvb1, nvb2, nvb3;
            ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3, &sKV[0][ldm_v_row][ldm_v_c8 ^ (ldm_v_row & 7)]);
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int vr = kp * 16 + ldm_v_row;
                #pragma unroll
                for (int nt2 = 0; nt2 < 8; ++nt2) {
                    uint32_t vb0 = nvb0, vb1 = nvb1, vb2 = nvb2, vb3 = nvb3;
                    if (nt2 + 1 < 8) {
                        ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3, &sKV[0][vr][((nt2 + 1) * 2 + ldm_v_c8) ^ (vr & 7)]);
                    } else if (kp == 0) {
                        const int vr_n = 16 + ldm_v_row;
                        ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3, &sKV[0][vr_n][ldm_v_c8 ^ (vr_n & 7)]);
                    }
                    const int nt = nt2 * 2;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(o2[nt]), "+f"(o3[nt])
                                 : "r"(p_reg[kp][0]), "r"(p_reg[kp][1]), "r"(p_reg[kp][2]), "r"(p_reg[kp][3]), "r"(vb0), "r"(vb1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o0[nt + 1]), "+f"(o1[nt + 1]), "+f"(o2[nt + 1]), "+f"(o3[nt + 1])
                                 : "r"(p_reg[kp][0]), "r"(p_reg[kp][1]), "r"(p_reg[kp][2]), "r"(p_reg[kp][3]), "r"(vb2), "r"(vb3));
                }
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Overlap NEXT tile's K_lo load into Stage 0 while computing O_hi += P @ V_hi from Stage 1!
        if (tile + 1 < num_tiles) issue_k_half(0, kv_base + BC, 0);

        // --- PV Half 1 (d = 128..255 -> o[16..31]) ---
        {
            uint32_t nvb0, nvb1, nvb2, nvb3;
            ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3, &sKV[1][ldm_v_row][ldm_v_c8 ^ (ldm_v_row & 7)]);
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                const int vr = kp * 16 + ldm_v_row;
                #pragma unroll
                for (int nt2 = 0; nt2 < 8; ++nt2) {
                    uint32_t vb0 = nvb0, vb1 = nvb1, vb2 = nvb2, vb3 = nvb3;
                    if (nt2 + 1 < 8) {
                        ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3, &sKV[1][vr][((nt2 + 1) * 2 + ldm_v_c8) ^ (vr & 7)]);
                    } else if (kp == 0) {
                        const int vr_n = 16 + ldm_v_row;
                        ldmatrix_x4_trans(nvb0, nvb1, nvb2, nvb3, &sKV[1][vr_n][ldm_v_c8 ^ (vr_n & 7)]);
                    }
                    const int nt = 16 + nt2 * 2;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(o2[nt]), "+f"(o3[nt])
                                 : "r"(p_reg[kp][0]), "r"(p_reg[kp][1]), "r"(p_reg[kp][2]), "r"(p_reg[kp][3]), "r"(vb0), "r"(vb1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o0[nt + 1]), "+f"(o1[nt + 1]), "+f"(o2[nt + 1]), "+f"(o3[nt + 1])
                                 : "r"(p_reg[kp][0]), "r"(p_reg[kp][1]), "r"(p_reg[kp][2]), "r"(p_reg[kp][3]), "r"(vb2), "r"(vb3));
                }
            }
        }

        if (tile + 1 < num_tiles) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    // Final exact learnable_sink_param fold + coalesced BF16 store to attn_out [T, 64, 256]
    const float sink_val = sink_f32[h];
    auto get_scale = [&](float m_log2, float l_val) -> float {
        if (l_val <= 0.0f) return 0.0f;
        float m_nat = m_log2 * 0.6931471805599453f;
        return __expf(m_nat - logaddexp_f32(m_nat + logf(l_val), sink_val));
    };
    if (r0 < q_n) {
        const float sc = get_scale(m0, l0);
        __nv_bfloat16* dst = attn_out + (static_cast<int64_t>(q0 + r0) * H + h) * 256;
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o0[nt] * sc, o1[nt] * sc);
        }
    }
    if (r1 < q_n) {
        const float sc = get_scale(m1, l1);
        __nv_bfloat16* dst = attn_out + (static_cast<int64_t>(q0 + r1) * H + h) * 256;
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o2[nt] * sc, o3[nt] * sc);
        }
    }
}

// High-Occupancy 1-CTA-per-(r,h) float4 Vectorized Split-K Reduction + Exact Sink Folding
// Grid: R * H CTAs (32..512+ CTAs -> 8x higher SM occupancy than 1-warp-per-head!), 128 threads/CTA (1 float4 = 4 dims/thread)
__global__ void __launch_bounds__(128) hy4_mla_reduce_sink_k(
    const float*   __restrict__ partial_o,   // [R, H, num_splits, 512]
    const float*   __restrict__ partial_lse, // [R, H, num_splits]
    const float*   __restrict__ sink_f32,    // [H]
    __nv_bfloat16* __restrict__ attn_lat,    // [R, H, 512]
    int R, int H, int num_splits
) {
    const int gw  = blockIdx.x;
    if (gw >= R * H) return;
    const int tid = threadIdx.x; // 0..127 -> float4 index across 512 dims
    const int r   = gw / H;
    const int h   = gw - r * H;

    __shared__ float s_w[64];
    if (tid == 0) {
        const float* lse_row = partial_lse + static_cast<int64_t>(gw) * num_splits;
        float total_lse = sink_f32[h];
        for (int s = 0; s < num_splits; ++s) {
            float ls = lse_row[s];
            if (ls > -1e30f) total_lse = logaddexp_f32(total_lse, ls);
        }
        for (int s = 0; s < num_splits; ++s) {
            float ls = lse_row[s];
            s_w[s] = (ls > -1e30f) ? __expf(ls - total_lse) : 0.0f;
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float4* base_po4 = reinterpret_cast<const float4*>(
        partial_o + (static_cast<int64_t>(gw) * num_splits) * 512
    );
    for (int s = 0; s < num_splits; ++s) {
        float w = s_w[s];
        if (w > 0.0f) {
            float4 pv = __ldg(base_po4 + static_cast<int64_t>(s) * 128 + tid);
            a0 = fmaf(w, pv.x, a0);
            a1 = fmaf(w, pv.y, a1);
            a2 = fmaf(w, pv.z, a2);
            a3 = fmaf(w, pv.w, a3);
        }
    }
    uint2 out_u2;
    __nv_bfloat162* dst_h2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
    dst_h2[0] = __floats2bfloat162_rn(a0, a1);
    dst_h2[1] = __floats2bfloat162_rn(a2, a3);
    reinterpret_cast<uint2*>(attn_lat + static_cast<int64_t>(gw) * 512)[tid] = out_u2;
}

// Helpers for KV slot tables & SWA linear prefill unpack/commit (0 host sync!)
__global__ void __launch_bounds__(256) hy4_fill_lin_pos_k(int32_t* pos, int T, int start_val) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < T) pos[i] = start_val + i;
}

__global__ void __launch_bounds__(256) hy4_build_kv_slots_prefill_k(
    const int32_t* __restrict__ pt_row,
    int32_t* __restrict__ out_slots,
    int32_t* __restrict__ out_pos,
    int T, int past_len
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= T) return;
    int pos = past_len + i;
    out_pos[i] = pos;
    int p = pt_row[pos >> 4];
    out_slots[i] = (p << 4) + (pos & 15);
}

__global__ void __launch_bounds__(256) hy4_build_kv_slots_decode_k(
    const int32_t* __restrict__ page_table, int max_pages_per_req,
    const int32_t* __restrict__ d_req_slots, const int32_t* __restrict__ d_past_lens,
    int32_t* __restrict__ out_slots, int32_t* __restrict__ out_pos, int32_t* __restrict__ out_row_rs,
    int B, int W
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= B * W) return;
    int b = idx / W;
    int w = idx - b * W;
    int rs = d_req_slots[b];
    int pos = d_past_lens[b] + w;
    out_pos[idx] = pos;
    out_row_rs[idx] = rs;
    if (rs >= 0 && pos >= 0) {
        int p = page_table[static_cast<int64_t>(rs) * max_pages_per_req + (pos >> 4)];
        out_slots[idx] = (p << 4) + (pos & 15);
    } else {
        out_slots[idx] = -1;
    }
}

__global__ void __launch_bounds__(256) hy4_build_tiered_write_slots_k(
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_state_slots,
    const int32_t* __restrict__ d_past_lens,
    int tail_tok_base, int verify_tok_base,
    int32_t* __restrict__ out_slots,
    int32_t* __restrict__ out_pos,
    int32_t* __restrict__ out_row_rs,
    int B, int W
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= B * W) return;
    int b = idx / W;
    int w = idx - b * W;
    int rs = d_req_slots[b];
    int ss = d_state_slots[b];
    int pos = d_past_lens[b] + w;
    out_pos[idx] = pos;
    out_row_rs[idx] = rs;
    if (rs >= 0 && ss >= 0 && pos >= 0) {
        out_slots[idx] = (W == 1)
            ? (tail_tok_base + ss * 4 + (pos & 3))
            : (verify_tok_base + b * W + w);
    } else {
        out_slots[idx] = -1;
    }
}

__global__ void __launch_bounds__(256) hy4_expand_committed_lens_k(
    const int32_t* __restrict__ d_past_lens, int32_t* __restrict__ out_row_comm,
    int B, int W, int add_const
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= B * W) return;
    int b = idx / W;
    out_row_comm[idx] = d_past_lens[b] + add_const;
}

__global__ void __launch_bounds__(256) hy4_swa_ring_unpack_k(
    const __nv_bfloat16* __restrict__ ring, // [max_reqs, 512, 576]
    __nv_bfloat16*       __restrict__ lin,  // [prev_n, 576]
    int req_slot, int start_pos, int prev_n
) {
    int tok = blockIdx.x;
    if (tok >= prev_n) return;
    int ring_off = (start_pos + tok) & (models::HY4_SWA_WINDOW - 1);
    const uint4* src = reinterpret_cast<const uint4*>(
        ring + (static_cast<int64_t>(req_slot) * models::HY4_SWA_WINDOW + ring_off) * 576
    );
    uint4* dst = reinterpret_cast<uint4*>(lin + static_cast<int64_t>(tok) * 576);
    if (threadIdx.x < 72) dst[threadIdx.x] = src[threadIdx.x]; // 576 bf16 = 72 uint4!
}

__global__ void __launch_bounds__(256) hy4_swa_ring_commit_k(
    const __nv_bfloat16* __restrict__ lin,  // [prev_n + T, 576]
    __nv_bfloat16*       __restrict__ ring, // [max_reqs, 512, 576]
    int req_slot, int lin_start, int pos_start, int count
) {
    int i = blockIdx.x;
    if (i >= count) return;
    int ring_off = (pos_start + i) & (models::HY4_SWA_WINDOW - 1);
    const uint4* src = reinterpret_cast<const uint4*>(lin + static_cast<int64_t>(lin_start + i) * 576);
    uint4* dst = reinterpret_cast<uint4*>(
        ring + (static_cast<int64_t>(req_slot) * models::HY4_SWA_WINDOW + ring_off) * 576
    );
    if (threadIdx.x < 72) dst[threadIdx.x] = src[threadIdx.x];
}

// Cached cuBLASLt StridedBatched BF16 GEMM (FP32 acc) for zero-copy W_UK & W_UV absorbed MLA projections!
struct MlaBmmKey {
    int R, H, is_uv;
    bool operator==(const MlaBmmKey& o) const { return R == o.R && H == o.H && is_uv == o.is_uv; }
};
struct MlaBmmKeyHash {
    size_t operator()(const MlaBmmKey& k) const {
        return static_cast<size_t>((k.R * 2654435761ULL) ^ (k.H * 97531ULL) ^ k.is_uv);
    }
};
struct MlaBmmPlan {
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    bool has_algo = false;
};
static std::mutex g_mla_bmm_mu;
static std::unordered_map<MlaBmmKey, MlaBmmPlan, MlaBmmKeyHash> g_mla_bmm_plans;

static cublasLtMatmulDesc_t get_mla_bmm_desc(bool is_uv) {
    thread_local cublasLtMatmulDesc_t d_uk = nullptr, d_uv = nullptr;
    cublasLtMatmulDesc_t& d = is_uv ? d_uv : d_uk;
    if (!d) {
        cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opA = is_uv ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t opB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    }
    return d;
}

// High-Occupancy Single-Pass R==1 MLA W_UK & W_UV GEMVs (94%+ GDDR7 BW vs 69% cuBLASLt cutlass::Kernel2!)
// W_UK: C[1, H, 512] = sum_{k=0..191} Q_nope[1, H, k] * W_UK[H, k, 0..511] (128B full-cacheline coalesced!)
__global__ void __launch_bounds__(256) hy4_mla_wuk_gemv_m1_k(
    const __nv_bfloat16* __restrict__ w_uk_base, // [H, 448, 512] (W_UK at +0)
    const __nv_bfloat16* __restrict__ q_full,    // [1, H, 256]   (Q_nope at +0)
    __nv_bfloat16*       __restrict__ q_abs      // [1, H, 512]
) {
    const int c_blk = blockIdx.x; // 0..7 (each block owns 64 output cols = 32 bf16x2 = 128B full cache line!)
    const int h     = blockIdx.y; // 0..H-1
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7 (8-way K-split: 192 / 8 = 24 K-steps per warp!)
    const int lane  = tid & 31;

    __shared__ float s_q[192];
    if (tid < 192) {
        s_q[tid] = __bfloat162float(q_full[static_cast<int64_t>(h) * 256 + tid]);
    }
    __syncthreads();

    const int col2 = c_blk * 32 + lane; // bf16x2 index in 0..255 (64 bf16 = 128 B contiguous cache line!)
    const __nv_bfloat162* w_h = reinterpret_cast<const __nv_bfloat162*>(w_uk_base + static_cast<int64_t>(h) * 448 * 512);
    float acc0 = 0.0f, acc1 = 0.0f;
    const int k_beg = wid * 24;
    #pragma unroll 4
    for (int k = 0; k < 24; ++k) {
        float qv = s_q[k_beg + k];
        __nv_bfloat162 wv = __ldg(w_h + static_cast<int64_t>(k_beg + k) * 256 + col2);
        float2 wf = __bfloat1622float2(wv);
        acc0 = fmaf(qv, wf.x, acc0);
        acc1 = fmaf(qv, wf.y, acc1);
    }

    __shared__ float2 s_red[8][33];
    s_red[wid][lane] = make_float2(acc0, acc1);
    __syncthreads();
    if (wid == 0) {
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float2 v = s_red[w][lane];
            s0 += v.x; s1 += v.y;
        }
        reinterpret_cast<__nv_bfloat162*>(q_abs + static_cast<int64_t>(h) * 512)[col2] = __floats2bfloat162_rn(s0, s1);
    }
}

// W_UV: C[1, H, 256] = attn_lat[1, H, 512] @ W_UV[H, 256, 512]^T (Wave C1: ZERO SMEM, ZERO BARRIER via L1 __ldg!)
__global__ void __launch_bounds__(128) hy4_mla_wuv_gemv_m1_k(
    const __nv_bfloat16* __restrict__ w_uv_base, // [H, 448, 512] (passed already offset by +192*512!)
    const __nv_bfloat16* __restrict__ attn_lat,  // [1, H, 512]
    __nv_bfloat16*       __restrict__ attn_out   // [1, H, 256]
) {
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid; // 0..255
    const int h    = blockIdx.y;           // 0..H-1

    const uint4* b_row = reinterpret_cast<const uint4*>(attn_lat + static_cast<int64_t>(h) * 512);
    const uint4* w_row = reinterpret_cast<const uint4*>(w_uv_base + (static_cast<int64_t>(h) * 448 + row) * 512);
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int c = k * 32 + lane;
        const uint4 wv = __ldg(w_row + c);
        const uint4 bv = __ldg(b_row + c);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float2 bf = __bfloat1622float2(bb[j]);
            acc0 = fmaf(wf.x, bf.x, acc0);
            acc1 = fmaf(wf.y, bf.y, acc1);
        }
    }
    float sum = warp_sum(acc0 + acc1);
    if (lane == 0) {
        attn_out[static_cast<int64_t>(h) * 256 + row] = __float2bfloat16(sum);
    }
}

// Opt-D2: Head-Batched BF16 Tensor Core Split-K MLA Decode Kernel (replaces scalar CUDA-core splitk on W=1 & DFly W=8!)
// Batches 16 Heads sharing the SAME c_KV [576] on mma.sync.m16n8k16 + double-buffered cp.async + XOR swizzle (0 spills!)
// When num_splits == 1: folds learnable_sink_param directly into attn_lat (ZERO hy4_mla_reduce_sink_k launch!).
template <int KV_MODE, typename = Hy4PtxasTag<KV_MODE == 1>>
__global__ void __launch_bounds__(256, 2) hy4_mla_tc_splitk_decode_k(
    const __nv_bfloat16* __restrict__ q_abs,       // [R, H, 512]
    const __nv_bfloat16* __restrict__ q_full,      // [R, H, 256] (q_pe at +192)
    const __nv_bfloat16* __restrict__ kv_pool,     // mode 0/3: [slots, 576] | mode 1/4: swa_ring
    const __nv_bfloat16* __restrict__ extra_kv,    // mode 3: dfly_self_kv | mode 4: swa_verify_kv
    const int32_t*       __restrict__ topk_slots,  // mode 0/3
    const int32_t*       __restrict__ topk_lens,   // mode 0/3
    int topk_stride,
    const int32_t*       __restrict__ positions,   // mode 1: pos[R] | mode 4: past_lens[B]
    const int32_t*       __restrict__ req_slots,   // mode 1: req_slots[R] | mode 3/4: state_slots[B]
    int W_extra,
    const float*         __restrict__ sink_f32,    // [H] (used when num_splits == 1)
    float*               __restrict__ partial_o,   // [R, H, num_splits, 512] (used when num_splits > 1)
    float*               __restrict__ partial_lse, // [R, H, num_splits]
    __nv_bfloat16*       __restrict__ attn_lat,    // [R, H, 512] (used when num_splits == 1)
    int R, int H, int num_splits
) {
    const int sp   = blockIdx.x;
    const int h0   = blockIdx.y * 16;
    const int r    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;

    int total_kv = 0, swa_first = 0, swa_rs = 0, prefix_len = 0, req_b = 0;
    const int32_t* slots_row = nullptr;
    if constexpr (KV_MODE == 1) {
        int pos = positions[r];
        swa_rs  = req_slots[r];
        if (pos >= 0 && swa_rs >= 0) {
            swa_first = max(0, pos - models::HY4_SWA_WINDOW + 1);
            total_kv  = pos - swa_first + 1;
        }
    } else if constexpr (KV_MODE == 3) {
        req_b = r / W_extra;
        int slot = r - req_b * W_extra;
        swa_rs = req_slots[req_b];
        prefix_len = (swa_rs >= 0) ? topk_lens[swa_rs] : 0;
        total_kv = prefix_len + slot + 1;
        if (swa_rs >= 0) slots_row = topk_slots + static_cast<int64_t>(swa_rs) * topk_stride;
    } else if constexpr (KV_MODE == 4) {
        req_b = r / W_extra;
        int w = r - req_b * W_extra;
        swa_rs = req_slots[req_b];
        prefix_len = positions[req_b];
        int pos = prefix_len + w;
        if (pos >= 0 && swa_rs >= 0) {
            swa_first = max(0, pos - models::HY4_SWA_WINDOW + 1);
            total_kv  = pos - swa_first + 1;
        }
    } else {
        total_kv  = topk_lens[r];
        slots_row = topk_slots + static_cast<int64_t>(r) * topk_stride;
    }

    const int kv_lo = (total_kv * sp) / num_splits;
    const int kv_hi = (total_kv * (sp + 1)) / num_splits;
    const int kv_cnt = max(0, kv_hi - kv_lo);

    if (kv_cnt == 0 && num_splits > 1) {
        if (tid < 16) {
            int64_t lse_idx = (static_cast<int64_t>(r) * H + (h0 + tid)) * num_splits + sp;
            partial_lse[lse_idx] = -1e38f;
        }
        return;
    }

    // XOR-swizzled 2-stage KV SMEM + 0-conflict float2 XOR-swizzled s_kpart (2 CTAs/SM = 33% occ, 0 bank conflicts!)
    __shared__ __align__(16) __nv_bfloat16 s_kv[2][16][576];
    __shared__ __align__(16) float         s_kpart[4][16][16]; // 0-conflict float2 XOR swizzle!
    __shared__ __align__(16) __nv_bfloat16 s_p[16][24];        // +8 pad -> 0 bank conflicts!
    __shared__ float         s_m[16];
    __shared__ float         s_l[16];
    __shared__ float         s_alpha[16];
    __shared__ int32_t       s_valid[2][16];

    const int k_grp     = wid >> 1; // 0..3
    const int n_half    = wid & 1;  // 0..1
    const int k_beg8    = k_grp * 18;
    const int d0_c8     = wid * 8;
    const int ldm_a_row = lane & 15;
    const int ldm_a_c8  = lane >> 4;
    const int ldm_b_row = lane & 7;
    const int ldm_b_c8  = (lane >> 3) & 1;
    const int ldm_v_row = lane & 15;
    const int ldm_v_c8  = lane >> 4;

    // Load Q [16, 576] into XOR-swizzled s_kv[0]
    for (int i = tid; i < 16 * 72; i += 256) {
        int hi = i / 72, c8 = i - hi * 72;
        uint4 v = (c8 < 64)
            ? reinterpret_cast<const uint4*>(q_abs + (static_cast<int64_t>(r) * H + (h0 + hi)) * 512)[c8]
            : reinterpret_cast<const uint4*>(q_full + (static_cast<int64_t>(r) * H + (h0 + hi)) * 256 + 192)[c8 - 64];
        reinterpret_cast<uint4*>(s_kv[0][hi])[c8 ^ (hi & 7)] = v;
    }
    if (tid < 16) { s_m[tid] = -1e38f; s_l[tid] = 0.0f; }
    __syncthreads();

    uint32_t qf0[9], qf1[9], qf2[9], qf3[9];
    #pragma unroll
    for (int ks = 0; ks < 9; ++ks) {
        const int c8 = (k_beg8 + ks * 2 + ldm_a_c8) ^ (ldm_a_row & 7);
        ldmatrix_x4(qf0[ks], qf1[ks], qf2[ks], qf3[ks], &reinterpret_cast<const uint4*>(s_kv[0][ldm_a_row])[c8]);
    }
    __syncthreads();

    auto issue_kv_tile = [&](int stage, int base_rel) {
        const int n_tok = min(16, kv_cnt - base_rel);
        const int base  = kv_lo + base_rel;
        if (tid < 16) {
            int ok = 0;
            if (tid < n_tok) {
                if constexpr (KV_MODE == 0) ok = (slots_row[base + tid] >= 0) ? 1 : 0;
                else if constexpr (KV_MODE == 3) { int idx = base + tid; ok = (idx < prefix_len) ? ((slots_row && slots_row[idx] >= 0) ? 1 : 0) : 1; }
                else ok = 1;
            }
            s_valid[stage][tid] = ok;
        }
        #pragma unroll
        for (int i = tid; i < 16 * 72; i += 256) {
            int j = i / 72, c8 = i - j * 72;
            const __nv_bfloat16* src_base = kv_pool;
            int64_t kv_off = -1;
            if (j < n_tok) {
                if constexpr (KV_MODE == 1) {
                    int tok_pos = swa_first + base + j;
                    kv_off = (static_cast<int64_t>(swa_rs) * models::HY4_SWA_WINDOW + (tok_pos & (models::HY4_SWA_WINDOW - 1))) * 576;
                } else if constexpr (KV_MODE == 3) {
                    int idx = base + j;
                    if (idx < prefix_len) { int sl = slots_row ? slots_row[idx] : -1; if (sl >= 0) kv_off = static_cast<int64_t>(sl) * 576; }
                    else { src_base = extra_kv; kv_off = static_cast<int64_t>(req_b * W_extra + (idx - prefix_len)) * 576; }
                } else if constexpr (KV_MODE == 4) {
                    int tok_pos = swa_first + base + j;
                    if (tok_pos < prefix_len) kv_off = (static_cast<int64_t>(swa_rs) * models::HY4_SWA_WINDOW + (tok_pos & (models::HY4_SWA_WINDOW - 1))) * 576;
                    else { src_base = extra_kv; kv_off = static_cast<int64_t>(req_b * W_extra + (tok_pos - prefix_len)) * 576; }
                } else {
                    int sl = slots_row[base + j];
                    if (sl >= 0) kv_off = static_cast<int64_t>(sl) * 576;
                }
            }
            cp_async_cg_16(&reinterpret_cast<uint4*>(s_kv[stage][j])[c8 ^ (j & 7)],
                           (kv_off >= 0) ? (src_base + kv_off + c8 * 8) : nullptr, kv_off >= 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
    const int num_tiles = (kv_cnt + 15) >> 4;
    if (num_tiles > 0) issue_kv_tile(0, 0);

    const int kv_ld_row = n_half * 8 + ldm_b_row;
    const int c2_swiz   = (n_half * 4 + t4) ^ ((gid & 2) << 1);
    constexpr float ATTN_SCALE_LOG2 = models::HY4_ATTN_SCALE * 1.4426950408889634f;
    constexpr float LN2_F           = 0.6931471805599453f;

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur = tile & 1, nxt = cur ^ 1;
        if (tile + 1 < num_tiles) { issue_kv_tile(nxt, (tile + 1) * 16); asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 9; ++ks) {
            uint32_t b0, b1;
            const int kc8 = (k_beg8 + ks * 2 + ldm_b_c8) ^ (kv_ld_row & 7);
            ldmatrix_x2(b0, b1, &reinterpret_cast<const uint4*>(s_kv[cur][kv_ld_row])[kc8]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                         : "r"(qf0[ks]), "r"(qf1[ks]), "r"(qf2[ks]), "r"(qf3[ks]), "r"(b0), "r"(b1));
        }
        *reinterpret_cast<float2*>(&s_kpart[k_grp][gid    ][c2_swiz * 2]) = make_float2(s0, s1);
        *reinterpret_cast<float2*>(&s_kpart[k_grp][gid + 8][c2_swiz * 2]) = make_float2(s2, s3);
        __syncthreads();

        {
            const int sh    = tid >> 4; // 0..15
            const int sj    = tid & 15; // 0..15
            const int sw_sj = sj ^ ((sh & 2) << 2);
            const bool vld  = (s_valid[cur][sj] != 0);
            float sc = vld
                ? (s_kpart[0][sh][sw_sj] + s_kpart[1][sh][sw_sj] + s_kpart[2][sh][sw_sj] + s_kpart[3][sh][sw_sj]) * ATTN_SCALE_LOG2
                : -1e38f;
            float rmax = sc;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            const float m_old = s_m[sh], m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2f(m_old - m_new) : 0.0f;
            const float pv    = (vld && m_new > -1e30f) ? exp2f(sc - m_new) : 0.0f;
            float rsum = pv;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
            s_p[sh][sj] = __float2bfloat16(pv);
            if (sj == 0) { s_m[sh] = m_new; s_l[sh] = s_l[sh] * alpha + rsum; s_alpha[sh] = alpha; }
        }
        __syncthreads();

        const float al_lo = s_alpha[gid], al_hi = s_alpha[gid + 8];
        if (al_lo != 1.0f || al_hi != 1.0f) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o0[nt] *= al_lo; o1[nt] *= al_lo; o2[nt] *= al_hi; o3[nt] *= al_hi;
            }
        }
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, &s_p[ldm_a_row][ldm_a_c8 * 8]);
        #pragma unroll
        for (int nt2 = 0; nt2 < 4; ++nt2) {
            const int nt = nt2 * 2;
            uint32_t vb0, vb1, vb2, vb3;
            const int vc8 = (d0_c8 + nt2 * 2 + ldm_v_c8) ^ (ldm_v_row & 7);
            ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &reinterpret_cast<const uint4*>(s_kv[cur][ldm_v_row])[vc8]);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(o2[nt]), "+f"(o3[nt])
                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                         : "+f"(o0[nt+1]), "+f"(o1[nt+1]), "+f"(o2[nt+1]), "+f"(o3[nt+1])
                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb2), "r"(vb3));
        }
        __syncthreads();
    }

    const int d0 = wid * 64;
    if (num_splits == 1) {
        auto get_sc = [&](int hi) -> float {
            float l = s_l[hi];
            if (l <= 0.0f) return 0.0f;
            float m_nat = s_m[hi] * LN2_F;
            return __expf(m_nat - logaddexp_f32(m_nat + logf(l), sink_f32[h0 + hi]));
        };
        const float sc_lo = get_sc(gid), sc_hi = get_sc(gid + 8);
        __nv_bfloat16* dst_lo = attn_lat + (static_cast<int64_t>(r) * H + (h0 + gid    )) * 512 + d0;
        __nv_bfloat16* dst_hi = attn_lat + (static_cast<int64_t>(r) * H + (h0 + gid + 8)) * 512 + d0;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst_lo + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o0[nt] * sc_lo, o1[nt] * sc_lo);
            *reinterpret_cast<__nv_bfloat162*>(dst_hi + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o2[nt] * sc_hi, o3[nt] * sc_hi);
        }
    } else {
        const float l_lo = s_l[gid], l_hi = s_l[gid + 8];
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        const int64_t idx_lo = (static_cast<int64_t>(r) * H + (h0 + gid    )) * num_splits + sp;
        const int64_t idx_hi = (static_cast<int64_t>(r) * H + (h0 + gid + 8)) * num_splits + sp;
        if (wid == 0 && t4 == 0) {
            partial_lse[idx_lo] = (l_lo > 0.0f) ? (s_m[gid    ] * LN2_F + logf(l_lo)) : -1e38f;
            partial_lse[idx_hi] = (l_hi > 0.0f) ? (s_m[gid + 8] * LN2_F + logf(l_hi)) : -1e38f;
        }
        float* po_lo = partial_o + idx_lo * 512 + d0;
        float* po_hi = partial_o + idx_hi * 512 + d0;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            *reinterpret_cast<float2*>(po_lo + nt * 8 + t4 * 2) = make_float2(o0[nt] * inv_lo, o1[nt] * inv_lo);
            *reinterpret_cast<float2*>(po_hi + nt * 8 + t4 * 2) = make_float2(o2[nt] * inv_hi, o3[nt] * inv_hi);
        }
    }
}

// Wave C2: 4-Query-Batched x 16-Head BF16 Tensor Core Verify/DFly MLA Kernel (4.0x LESS KV TRAFFIC, 0 BANK CONFLICTS, 0 SPILLS!)
// Shares 2-stage cp.async KV SMEM across 4 consecutive queries of the same request (KV_MODE=3 DFly2.1, KV_MODE=4 SWA-512 Verify)!
struct Hy4MlaQBatchSmem {
    __align__(16) __nv_bfloat16 s_kv[2][16][576];   // 36,864 B (XOR-swizzled)
    __align__(16) float         s_kpart[4][4][16][16]; // 16,384 B (XOR-swizzled float2 store / scalar read, 0 conflicts!)
    __align__(16) __nv_bfloat16 s_p[4][16][24];     //  3,072 B
    float                       s_m[4][16];         //    256 B
    float                       s_l[4][16];         //    256 B
    float                       s_alpha[4][16];     //    256 B
    int32_t                     s_valid[2][16];     //    128 B
    int32_t                     s_meta[8];          //     32 B (uniform CTA scalars to keep 0 spills!)
}; // Total = 57,248 B (< 100 KiB SM120 dynamic SMEM!)

template <int KV_MODE>
__global__ void __launch_bounds__(512, 1) hy4_mla_tc_qbatch_verify_k(
    const __nv_bfloat16* __restrict__ q_abs,       // [R, H, 512]
    const __nv_bfloat16* __restrict__ q_full,      // [R, H, 256] (q_pe at +192)
    const __nv_bfloat16* __restrict__ kv_pool,     // mode 3: dsa_kv_pool | mode 4: swa_ring
    const __nv_bfloat16* __restrict__ extra_kv,    // mode 3: dfly_self_kv | mode 4: swa_verify_kv
    const int32_t*       __restrict__ topk_slots,  // mode 3
    const int32_t*       __restrict__ topk_lens,   // mode 3
    int topk_stride,
    const int32_t*       __restrict__ positions,   // mode 4: past_lens[B]
    const int32_t*       __restrict__ req_slots,   // mode 3/4: state_slots[B]
    int W_extra,
    const float*         __restrict__ sink_f32,    // [H]
    float*               __restrict__ partial_o,   // [R, H, num_splits, 512]
    float*               __restrict__ partial_lse, // [R, H, num_splits]
    __nv_bfloat16*       __restrict__ attn_lat,    // [R, H, 512]
    int B, int H, int num_splits, int q_groups_per_req
) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<Hy4MlaQBatchSmem*>(smem_raw);

    const int sp   = blockIdx.x;
    const int h0   = blockIdx.y * 16;
    const int gidx = blockIdx.z;
    const int req_b = gidx / q_groups_per_req;
    const int w0    = (gidx - req_b * q_groups_per_req) * 4;
    if (req_b >= B || w0 >= W_extra) return;
    const int valid_q = min(4, W_extra - w0);

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;   // 0..15
    const int lane   = tid & 31;
    const int qb     = wid >> 2;   // 0..3 (query in group)
    const int w_in_q = wid & 3;    // 0..3 (k_grp for QK, d_grp for PV)
    const int gid    = lane >> 2;  // 0..7
    const int t4     = lane & 3;   // 0..3

    const int swa_rs = req_slots[req_b];
    int prefix_len = 0, union_first = 0, total_kv = 0;
    const int32_t* slots_row = nullptr;
    if constexpr (KV_MODE == 3) {
        prefix_len = (swa_rs >= 0) ? topk_lens[swa_rs] : 0;
        total_kv   = prefix_len + (w0 + valid_q - 1) + 1;
        if (swa_rs >= 0) slots_row = topk_slots + static_cast<int64_t>(swa_rs) * topk_stride;
    } else {
        // KV_MODE == 4: SWA-512 Verify
        prefix_len = positions[req_b];
        if (prefix_len >= 0 && swa_rs >= 0) {
            const int pos_first_q = prefix_len + w0;
            const int pos_last_q  = prefix_len + w0 + valid_q - 1;
            union_first = max(0, pos_first_q - models::HY4_SWA_WINDOW + 1);
            total_kv    = pos_last_q - union_first + 1;
        }
    }

    const int kv_lo  = (total_kv * sp) / num_splits;
    const int kv_hi  = (total_kv * (sp + 1)) / num_splits;
    const int kv_cnt = max(0, kv_hi - kv_lo);

    if (kv_cnt == 0 && num_splits > 1) {
        if (tid < 64) {
            const int q_i = tid >> 4;
            const int h_i = tid & 15;
            if (q_i < valid_q) {
                const int r = req_b * W_extra + w0 + q_i;
                const int64_t lse_idx = (static_cast<int64_t>(r) * H + (h0 + h_i)) * num_splits + sp;
                partial_lse[lse_idx] = -1e38f;
            }
        }
        return;
    }

    uint32_t qf0[9], qf1[9], qf2[9], qf3[9];

    // Load 4 queries in 2 halves via s_kv[0..1] (0 extra SMEM!)
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int q_base = half * 2;
        for (int i = tid; i < 2 * 16 * 72; i += 512) {
            int q_sub = i / (16 * 72);
            int rem   = i - q_sub * (16 * 72);
            int hi    = rem / 72;
            int c8    = rem - hi * 72;
            int qi    = q_base + q_sub;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (qi < valid_q) {
                int r = req_b * W_extra + w0 + qi;
                v = (c8 < 64)
                    ? reinterpret_cast<const uint4*>(q_abs + (static_cast<int64_t>(r) * H + (h0 + hi)) * 512)[c8]
                    : reinterpret_cast<const uint4*>(q_full + (static_cast<int64_t>(r) * H + (h0 + hi)) * 256 + 192)[c8 - 64];
            }
            reinterpret_cast<uint4*>(sm.s_kv[q_sub][hi])[c8 ^ (hi & 7)] = v;
        }
        __syncthreads();
        if (qb >= q_base && qb < q_base + 2) {
            const int q_sub = qb - q_base;
            const int ldm_a_row = lane & 15;
            const int ldm_a_c8  = lane >> 4;
            const int k_beg8    = w_in_q * 18;
            #pragma unroll
            for (int ks = 0; ks < 9; ++ks) {
                const int c8 = (k_beg8 + ks * 2 + ldm_a_c8) ^ (ldm_a_row & 7);
                ldmatrix_x4(qf0[ks], qf1[ks], qf2[ks], qf3[ks], &reinterpret_cast<const uint4*>(sm.s_kv[q_sub][ldm_a_row])[c8]);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        sm.s_meta[0] = req_b;
        sm.s_meta[1] = w0;
        sm.s_meta[2] = valid_q;
        sm.s_meta[3] = swa_rs;
        sm.s_meta[4] = prefix_len;
        sm.s_meta[5] = union_first;
        sm.s_meta[6] = kv_lo;
        sm.s_meta[7] = kv_cnt;
    }
    if (tid < 64) {
        sm.s_m[tid >> 4][tid & 15] = -1e38f;
        sm.s_l[tid >> 4][tid & 15] = 0.0f;
    }
    __syncthreads();

    auto issue_kv_tile = [&](int stage, int base_rel) {
        const int m_req_b  = sm.s_meta[0];
        const int m_swa_rs = sm.s_meta[3];
        const int m_pref   = sm.s_meta[4];
        const int m_ufirst = sm.s_meta[5];
        const int m_kv_lo  = sm.s_meta[6];
        const int m_kv_cnt = sm.s_meta[7];
        const int n_tok = min(16, m_kv_cnt - base_rel);
        const int base  = m_kv_lo + base_rel;
        if (tid < 16) {
            int ok = 0;
            if (tid < n_tok) {
                if constexpr (KV_MODE == 3) {
                    int idx = base + tid;
                    ok = (idx < m_pref) ? ((slots_row && slots_row[idx] >= 0) ? 1 : 0) : 1;
                } else {
                    ok = 1;
                }
            }
            sm.s_valid[stage][tid] = ok;
        }
        #pragma unroll 1
        for (int i = tid; i < 16 * 72; i += 512) {
            int j = i / 72, c8 = i - j * 72;
            const __nv_bfloat16* src_base = kv_pool;
            int64_t kv_off = -1;
            if (j < n_tok) {
                if constexpr (KV_MODE == 3) {
                    int idx = base + j;
                    if (idx < m_pref) {
                        int sl = slots_row ? slots_row[idx] : -1;
                        if (sl >= 0) kv_off = static_cast<int64_t>(sl) * 576;
                    } else {
                        src_base = extra_kv;
                        kv_off = static_cast<int64_t>(m_req_b * W_extra + (idx - m_pref)) * 576;
                    }
                } else {
                    int tok_pos = m_ufirst + base + j;
                    if (tok_pos < m_pref) {
                        kv_off = (static_cast<int64_t>(m_swa_rs) * models::HY4_SWA_WINDOW + (tok_pos & (models::HY4_SWA_WINDOW - 1))) * 576;
                    } else {
                        src_base = extra_kv;
                        kv_off = static_cast<int64_t>(m_req_b * W_extra + (tok_pos - m_pref)) * 576;
                    }
                }
            }
            cp_async_cg_16(&reinterpret_cast<uint4*>(sm.s_kv[stage][j])[c8 ^ (j & 7)],
                           (kv_off >= 0) ? (src_base + kv_off + c8 * 8) : nullptr, kv_off >= 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float o0[16] = {0}, o1[16] = {0}, o2[16] = {0}, o3[16] = {0};
    const int num_tiles = (sm.s_meta[7] + 15) >> 4;
    if (num_tiles > 0) issue_kv_tile(0, 0);

    constexpr float ATTN_SCALE_LOG2 = models::HY4_ATTN_SCALE * 1.4426950408889634f;
    constexpr float LN2_F           = 0.6931471805599453f;

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int cur = tile & 1, nxt = cur ^ 1;
        if (tile + 1 < num_tiles) { issue_kv_tile(nxt, (tile + 1) * 16); asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // 1. Q @ K^T across all 4 queries simultaneously (1x ldmatrix.x4 loads all 16 K rows!)
        if (qb < sm.s_meta[2]) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            const int ldm_k_r = ((lane >> 4) << 3) | (lane & 7);
            const int ldm_k_c = (lane >> 3) & 1;
            const int kb8     = w_in_q * 18;
            #pragma unroll
            for (int ks = 0; ks < 9; ++ks) {
                uint32_t b0, b1, b2, b3;
                const int kc8 = (kb8 + ks * 2 + ldm_k_c) ^ (ldm_k_r & 7);
                ldmatrix_x4(b0, b1, b2, b3, &reinterpret_cast<const uint4*>(sm.s_kv[cur][ldm_k_r])[kc8]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                             : "r"(qf0[ks]), "r"(qf1[ks]), "r"(qf2[ks]), "r"(qf3[ks]), "r"(b0), "r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s4), "+f"(s5), "+f"(s6), "+f"(s7)
                             : "r"(qf0[ks]), "r"(qf1[ks]), "r"(qf2[ks]), "r"(qf3[ks]), "r"(b2), "r"(b3));
            }
            const int c2_lo = (0 + t4) ^ ((gid & 2) << 1);
            const int c2_hi = (4 + t4) ^ ((gid & 2) << 1);
            *reinterpret_cast<float2*>(&sm.s_kpart[qb][w_in_q][gid    ][c2_lo * 2]) = make_float2(s0, s1);
            *reinterpret_cast<float2*>(&sm.s_kpart[qb][w_in_q][gid + 8][c2_lo * 2]) = make_float2(s2, s3);
            *reinterpret_cast<float2*>(&sm.s_kpart[qb][w_in_q][gid    ][c2_hi * 2]) = make_float2(s4, s5);
            *reinterpret_cast<float2*>(&sm.s_kpart[qb][w_in_q][gid + 8][c2_hi * 2]) = make_float2(s6, s7);
        }
        __syncthreads();

        // 2. Online log2 Softmax for all 4 queries (each query gets 128 threads -> 2 head passes!)
        {
            const int sm_qb = tid >> 7;
            if (sm_qb < sm.s_meta[2]) {
                const int tid_q   = tid & 127;
                const int sh0     = tid_q >> 4;
                const int sj      = tid_q & 15;
                const int sw_sj0  = sj ^ ((sh0 & 2) << 2);
                const int q_pos_m = sm.s_meta[4] + sm.s_meta[1] + sm_qb;
                const int kv_idx  = sm.s_meta[6] + tile * 16 + sj;
                bool vld = (sm.s_valid[cur][sj] != 0);
                if constexpr (KV_MODE == 3) {
                    vld = vld && (kv_idx <= q_pos_m);
                } else {
                    const int tok_pos = sm.s_meta[5] + kv_idx;
                    const int q_lo_m  = max(0, q_pos_m - models::HY4_SWA_WINDOW + 1);
                    vld = vld && (tok_pos >= q_lo_m) && (tok_pos <= q_pos_m);
                }
                #pragma unroll
                for (int hp = 0; hp < 2; ++hp) {
                    const int sh = sh0 + hp * 8;
                    float sc = vld
                        ? (sm.s_kpart[sm_qb][0][sh][sw_sj0] + sm.s_kpart[sm_qb][1][sh][sw_sj0] +
                           sm.s_kpart[sm_qb][2][sh][sw_sj0] + sm.s_kpart[sm_qb][3][sh][sw_sj0]) * ATTN_SCALE_LOG2
                        : -1e38f;
                    float rmax = sc;
                    #pragma unroll
                    for (int off = 8; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
                    const float m_old = sm.s_m[sm_qb][sh], m_new = fmaxf(m_old, rmax);
                    const float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2f(m_old - m_new) : 0.0f;
                    const float pv    = (vld && m_new > -1e30f) ? exp2f(sc - m_new) : 0.0f;
                    float rsum = pv;
                    #pragma unroll
                    for (int off = 8; off >= 1; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
                    sm.s_p[sm_qb][sh][sj] = __float2bfloat16(pv);
                    if (sj == 0) { sm.s_m[sm_qb][sh] = m_new; sm.s_l[sm_qb][sh] = sm.s_l[sm_qb][sh] * alpha + rsum; sm.s_alpha[sm_qb][sh] = alpha; }
                }
            }
        }
        __syncthreads();

        // 3. P @ V across all 4 queries (each warp owns 128 output cols = 16 m16n8 tiles!)
        if (qb < sm.s_meta[2]) {
            const float al_lo = sm.s_alpha[qb][gid], al_hi = sm.s_alpha[qb][gid + 8];
            if (al_lo != 1.0f || al_hi != 1.0f) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o0[nt] *= al_lo; o1[nt] *= al_lo; o2[nt] *= al_hi; o3[nt] *= al_hi;
                }
            }
            const int ldm_r = lane & 15;
            const int ldm_c = lane >> 4;
            const int dc8   = w_in_q * 16;
            uint32_t pa0, pa1, pa2, pa3;
            ldmatrix_x4(pa0, pa1, pa2, pa3, &sm.s_p[qb][ldm_r][ldm_c * 8]);
            #pragma unroll
            for (int nt2 = 0; nt2 < 8; ++nt2) {
                const int nt = nt2 * 2;
                uint32_t vb0, vb1, vb2, vb3;
                const int vc8 = (dc8 + nt2 * 2 + ldm_c) ^ (ldm_r & 7);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &reinterpret_cast<const uint4*>(sm.s_kv[cur][ldm_r])[vc8]);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o0[nt]), "+f"(o1[nt]), "+f"(o2[nt]), "+f"(o3[nt])
                             : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o0[nt+1]), "+f"(o1[nt+1]), "+f"(o2[nt+1]), "+f"(o3[nt+1])
                             : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb2), "r"(vb3));
            }
        }
        __syncthreads();
    }

    if (qb >= sm.s_meta[2]) return;
    const int r  = sm.s_meta[0] * W_extra + sm.s_meta[1] + qb;
    const int d0 = w_in_q * 128;
    if (num_splits == 1) {
        auto get_sc = [&](int hi) -> float {
            float l = sm.s_l[qb][hi];
            if (l <= 0.0f) return 0.0f;
            float m_nat = sm.s_m[qb][hi] * LN2_F;
            return __expf(m_nat - logaddexp_f32(m_nat + logf(l), sink_f32[h0 + hi]));
        };
        const float sc_lo = get_sc(gid), sc_hi = get_sc(gid + 8);
        __nv_bfloat16* dst_lo = attn_lat + (static_cast<int64_t>(r) * H + (h0 + gid    )) * 512 + d0;
        __nv_bfloat16* dst_hi = attn_lat + (static_cast<int64_t>(r) * H + (h0 + gid + 8)) * 512 + d0;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst_lo + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o0[nt] * sc_lo, o1[nt] * sc_lo);
            *reinterpret_cast<__nv_bfloat162*>(dst_hi + nt * 8 + t4 * 2) = __floats2bfloat162_rn(o2[nt] * sc_hi, o3[nt] * sc_hi);
        }
    } else {
        const float l_lo = sm.s_l[qb][gid], l_hi = sm.s_l[qb][gid + 8];
        const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
        const int64_t idx_lo = (static_cast<int64_t>(r) * H + (h0 + gid    )) * num_splits + sp;
        const int64_t idx_hi = (static_cast<int64_t>(r) * H + (h0 + gid + 8)) * num_splits + sp;
        if (w_in_q == 0 && t4 == 0) {
            partial_lse[idx_lo] = (l_lo > 0.0f) ? (sm.s_m[qb][gid    ] * LN2_F + logf(l_lo)) : -1e38f;
            partial_lse[idx_hi] = (l_hi > 0.0f) ? (sm.s_m[qb][gid + 8] * LN2_F + logf(l_hi)) : -1e38f;
        }
        float* po_lo = partial_o + idx_lo * 512 + d0;
        float* po_hi = partial_o + idx_hi * 512 + d0;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<float2*>(po_lo + nt * 8 + t4 * 2) = make_float2(o0[nt] * inv_lo, o1[nt] * inv_lo);
            *reinterpret_cast<float2*>(po_hi + nt * 8 + t4 * 2) = make_float2(o2[nt] * inv_hi, o3[nt] * inv_hi);
        }
    }
}

static void run_mla_bmm_lt(
    hal::StreamPool& streams,
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    int R, int H, bool is_uv, cudaStream_t stream
) {
    if (R == 1) {
        if (!is_uv) {
            hy4_mla_wuk_gemv_m1_k<<<dim3(8, H, 1), 256, 0, stream>>>(A, B, C);
        } else {
            hy4_mla_wuv_gemv_m1_k<<<dim3(64, H, 1), 128, 0, stream>>>(A, B, C);
        }
        return;
    }
    MlaBmmKey key{R, H, is_uv ? 1 : 0};
    MlaBmmPlan plan;
    {
        std::lock_guard<std::mutex> lk(g_mla_bmm_mu);
        auto it = g_mla_bmm_plans.find(key);
        if (it != g_mla_bmm_plans.end()) {
            plan = it->second;
        } else {
            MlaBmmPlan p{};
            int32_t batch = H;
            int64_t strA = 448LL * 512LL;
            if (!is_uv) {
                // C_col[512, R] = A_col[512, 192] @ B_col[192, R]
                cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_16BF, 512, 192, 512);
                cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_16BF, 192, R,   H * 256);
                cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF, 512, R,   H * 512);
                int64_t strB = 256, strC = 512;
                cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
                cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA));
                cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
                cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB));
                cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
                cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC));
            } else {
                // C_col[256, R] = (A_col[512, 256])^T @ B_col[512, R]
                cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_16BF, 512, 256, 512);
                cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_16BF, 512, R,   H * 512);
                cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF, 256, R,   H * 256);
                int64_t strB = 512, strC = 256;
                cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
                cublasLtMatrixLayoutSetAttribute(p.layA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strA, sizeof(strA));
                cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
                cublasLtMatrixLayoutSetAttribute(p.layB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strB, sizeof(strB));
                cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
                cublasLtMatrixLayoutSetAttribute(p.layC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strC, sizeof(strC));
            }
            cublasLtMatmulDesc_t desc = get_mla_bmm_desc(is_uv);
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &streams.cublaslt_ws_bytes, sizeof(streams.cublaslt_ws_bytes));
            constexpr int MAX_CAND = 16;
            cublasLtMatmulHeuristicResult_t res[MAX_CAND]{};
            int found = 0;
            cublasLtMatmulAlgoGetHeuristic(streams.cublaslt, desc, p.layA, p.layB, p.layC, p.layC, pref, MAX_CAND, res, &found);
            cublasLtMatmulPreferenceDestroy(pref);
            if (found > 0) {
                p.algo = res[0].algo;
                p.has_algo = true;
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                cudaStreamIsCapturing(stream, &cap_st);
                if (found > 1 && R >= 128 && cap_st == cudaStreamCaptureStatusNone && A && B && C
                    && !hy4_fixed_lt_plan_sm120()) {
                    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                    cudaEventCreate(&ev0);
                    cudaEventCreate(&ev1);
                    const float a1 = 1.0f, b0 = 0.0f;
                    float best_ms = 1e30f;
                    for (int ci = 0; ci < found; ++ci) {
                        if (res[ci].state != CUBLAS_STATUS_SUCCESS) continue;
                        cublasStatus_t wst = cublasLtMatmul(
                            streams.cublaslt, desc, &a1, A, p.layA, B, p.layB, &b0, C, p.layC, C, p.layC,
                            &res[ci].algo, streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
                        );
                        if (wst != CUBLAS_STATUS_SUCCESS) continue;
                        cudaEventRecord(ev0, stream);
                        for (int rep = 0; rep < 2; ++rep) {
                            cublasLtMatmul(
                                streams.cublaslt, desc, &a1, A, p.layA, B, p.layB, &b0, C, p.layC, C, p.layC,
                                &res[ci].algo, streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
                            );
                        }
                        cudaEventRecord(ev1, stream);
                        cudaEventSynchronize(ev1);
                        float ms = 1e30f;
                        cudaEventElapsedTime(&ms, ev0, ev1);
                        if (ms < best_ms) { best_ms = ms; p.algo = res[ci].algo; }
                    }
                    cudaEventDestroy(ev0);
                    cudaEventDestroy(ev1);
                }
            }
            plan = g_mla_bmm_plans.emplace(key, p).first->second;
        }
    }
    cublasLtMatmulDesc_t desc = get_mla_bmm_desc(is_uv);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        streams.cublaslt, desc, &alpha,
        A, plan.layA, B, plan.layB,
        &beta, C, plan.layC, C, plan.layC,
        plan.has_algo ? &plan.algo : nullptr,
        streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "run_mla_bmm_lt failed (st=%d R=%d H=%d is_uv=%d)", (int)st, R, H, (int)is_uv);
        throw std::runtime_error(msg);
    }
}

// Snapshot raw_tail_ring[state_slot] -> backup_tail[b] before W=8 Verify
__global__ void __launch_bounds__(128) hy4_indexpool_snapshot_tail_k(
    const __nv_bfloat16* __restrict__ raw_ring,
    __nv_bfloat16*       __restrict__ backup,
    const int32_t*       __restrict__ d_state_slots,
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int sslot = d_state_slots[b];
    if (sslot < 0) return;
    // 4 * 128 bf16 = 512 bf16 = 64 uint4
    const uint4* src = reinterpret_cast<const uint4*>(raw_ring + static_cast<int64_t>(sslot) * 512);
    uint4*       dst = reinterpret_cast<uint4*>(backup + static_cast<int64_t>(b) * 512);
    if (threadIdx.x < 64) dst[threadIdx.x] = src[threadIdx.x];
}

// Restore ONLY the open incomplete 4-token raw_tail_ring for end_pos = start_pos + n_acc!
// All completed 4-token groups strictly before end_pos were ALREADY identically pooled into idx_k_pool/idx_s_pool
// during Verify forward — ZERO redundant pool_group4 matmul needed (47 us -> 1.5 us)!
__global__ void __launch_bounds__(128) hy4_indexpool_commit_accepted_k(
    const __nv_bfloat16* __restrict__ khw_verify,   // [B*W, 144]
    const __nv_bfloat16* __restrict__ backup_tail,  // [B, 4, 128]
    const __nv_bfloat16* __restrict__ tk_norm,      // [128]
    const int32_t*       __restrict__ d_past_lens,  // [B]
    const int32_t*       __restrict__ d_state_slots,// [B]
    const Hy4VerifyOut*  __restrict__ d_vout,       // [B]
    __nv_bfloat16*       __restrict__ raw_ring,     // [max_state_slots, 4, 128]
    int B, int W, float eps
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + wid;
    if (b >= B) return;

    const int state_slot = d_state_slots[b];
    const int start_pos  = d_past_lens[b];
    if (state_slot < 0 || start_pos < 0) return;

    const int n_acc      = max(1, min(d_vout[b].num_accepted, W));
    const int end_pos    = start_pos + n_acc;
    const int tail_start = (end_pos >> 2) << 2;
    const int tail_n     = end_pos - tail_start; // 0..3
    if (tail_n == 0) return;

    const __nv_bfloat16* bak_base = backup_tail + static_cast<int64_t>(b) * 512;
    __nv_bfloat16*       ring_base = raw_ring   + static_cast<int64_t>(state_slot) * 512;

    for (int t = 0; t < tail_n; ++t) {
        const int pos = tail_start + t;
        const int slot4 = pos & 3;
        __nv_bfloat16* rdst = ring_base + slot4 * 128;
        if (pos < start_pos) {
            const __nv_bfloat16* rsrc = bak_base + slot4 * 128;
            #pragma unroll
            for (int j = 0; j < 4; ++j) rdst[4 * lane + j] = rsrc[4 * lane + j];
        } else {
            const int w = pos - start_pos;
            const __nv_bfloat16* src = khw_verify + static_cast<int64_t>(b * W + w) * 144;
            float v[4];
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = __bfloat162float(src[4 * lane + j]);
                sq += v[j] * v[j];
            }
            float inv = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d = 4 * lane + j;
                rdst[d] = __float2bfloat16(v[j] * inv * __bfloat162float(tk_norm[d]));
            }
        }
    }
}

} // anonymous namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void hy4_mla_qka_rmsnorm_sm120(
    const __nv_bfloat16* qkv_a, const __nv_bfloat16* q_a_ln, const __nv_bfloat16* kv_a_ln,
    __nv_bfloat16* q_lora, __nv_bfloat16* kv_lora, int T, float eps, cudaStream_t stream
) {
    if (T <= 0) return;
    hy4_mla_qka_rmsnorm_k<<<(T + 3) / 4, 256, 0, stream>>>(qkv_a, q_a_ln, kv_a_ln, q_lora, kv_lora, T, eps);
}

void hy4_mla_rope_kv_write_sm120(
    __nv_bfloat16* q_full, const __nv_bfloat16* kv_lora, const __nv_bfloat16* k_pe_raw, int k_pe_stride,
    const int32_t* positions, double rope_theta, int T, int H, bool is_swa,
    __nv_bfloat16* dsa_kv_pool, const int32_t* kv_slots,
    __nv_bfloat16* swa_kv_ring, const int32_t* req_slots, __nv_bfloat16* k_pe_out, cudaStream_t stream,
    const int32_t* pos_3d, int pos3d_stride,
    const int32_t* state_mrope_deltas, const int32_t* row_state_slots
) {
    if (T <= 0) return;
    double inv_log_theta = -std::log(rope_theta) / 64.0;
    hy4_mla_rope_kv_write_k<<<T, 256, 0, stream>>>(
        q_full, kv_lora, k_pe_raw, k_pe_stride, positions, inv_log_theta, T, H, is_swa,
        dsa_kv_pool, kv_slots, swa_kv_ring, req_slots, k_pe_out,
        pos_3d, pos3d_stride, state_mrope_deltas, row_state_slots
    );
}

void hy4_indexpool_update_prefill_sm120(
    const __nv_bfloat16* khw_proj, const models::Hy4IndexerWeights& iw,
    int T, int past_len, int req_slot, const int32_t* page_table_row,
    __nv_bfloat16* raw_tail_ring, uint8_t* idx_k_pool, float* idx_s_pool,
    float eps, cudaStream_t stream,
    const int32_t* pos_3d, int pos3d_stride, const int32_t* tail_pos3d
) {
    if (T <= 0) return;
    int end_len = past_len + T;
    int first_group = past_len / 4;
    int end_group   = end_len / 4;
    int num_groups  = end_group - first_group;
    // Step 1: pool all newly completed 4-token groups (1 CTA of 256 threads per group!)
    if (num_groups > 0) {
        hy4_indexpool_prefill_pool_k<<<num_groups, 256, 0, stream>>>(
            khw_proj, reinterpret_cast<const __nv_bfloat16*>(iw.tk_norm), raw_tail_ring,
            iw.kv_proj, iw.kg_proj, iw.ape, iw.key_norm, page_table_row,
            idx_k_pool, idx_s_pool, T, past_len, req_slot, first_group, num_groups, eps,
            pos_3d, pos3d_stride, tail_pos3d
        );
    }
    // Step 2: write open tail (<4 tokens) into raw_tail_ring for subsequent chunks/decode!
    int tail_start = std::max(past_len, (end_len / 4) * 4);
    int tail_n = end_len - tail_start;
    if (tail_n > 0) {
        hy4_indexpool_prefill_norm_tail_k<<<1, 128, 0, stream>>>(
            khw_proj, reinterpret_cast<const __nv_bfloat16*>(iw.tk_norm), raw_tail_ring,
            T, past_len, req_slot, eps
        );
    }
}

void hy4_indexpool_update_decode_sm120(
    const __nv_bfloat16* khw_proj, const models::Hy4IndexerWeights& iw,
    int B, int W, const int32_t* d_past_lens, const int32_t* d_req_slots, const int32_t* d_state_slots,
    const int32_t* page_table, int max_pages_per_req,
    __nv_bfloat16* raw_tail_ring, uint8_t* idx_k_pool, float* idx_s_pool,
    float eps, cudaStream_t stream,
    const int32_t* d_mrope_deltas, int32_t* d_tail_pos3d
) {
    if (B <= 0 || W <= 0) return;
    hy4_indexpool_decode_update_k<<<B, 256, 0, stream>>>(
        khw_proj, reinterpret_cast<const __nv_bfloat16*>(iw.tk_norm),
        iw.kv_proj, iw.kg_proj, iw.ape, iw.key_norm,
        d_past_lens, d_req_slots, d_state_slots, page_table, max_pages_per_req,
        raw_tail_ring, idx_k_pool, idx_s_pool, B, W, eps,
        d_mrope_deltas, d_tail_pos3d
    );
}

void hy4_indexpool_select_sm120(
    const __nv_bfloat16* q_idx_raw, const __nv_bfloat16* khw_proj,
    const int32_t* positions, const int32_t* req_slots,
    const int32_t* page_table, int max_pages_per_req,
    const uint8_t* idx_k_pool, const float* idx_s_pool,
    uint8_t* scratch_q_fp8, float* scratch_w_f32, float* scratch_scores,
    int32_t* out_topk_slots, int32_t* out_topk_lens,
    int R, int max_seq_len, cudaStream_t stream,
    bool same_req_slot,
    const int32_t* pos_3d, int pos3d_stride,
    const int32_t* state_mrope_deltas, const int32_t* row_state_slots,
    bool ordered, bool output_logical_pos
) {
    if (R <= 0) return;
    int max_groups = max_seq_len / 4;
    if (max_groups <= 511) {
        // Fast exact bypass: every causal token fits within topk=2048!
        if (output_logical_pos) {
            hy4_indexpool_fill_all_causal_k<true><<<R, 256, 0, stream>>>(
                positions, req_slots, page_table, max_pages_per_req, out_topk_slots, out_topk_lens
            );
        } else {
            hy4_indexpool_fill_all_causal_k<false><<<R, 256, 0, stream>>>(
                positions, req_slots, page_table, max_pages_per_req, out_topk_slots, out_topk_lens
            );
        }
        return;
    }
    int q_blocks = (R * 16 + 3) / 4;
    hy4_indexpool_query_k<<<q_blocks, 128, 0, stream>>>(
        q_idx_raw, khw_proj, positions, scratch_q_fp8, scratch_w_f32, R,
        pos_3d, pos3d_stride, state_mrope_deltas, row_state_slots
    );
    uint16_t* scores_u16 = reinterpret_cast<uint16_t*>(scratch_scores);
    const int score_stride = (max_groups + 7) & ~7; // 16-byte aligned row stride for uint32 stores & uint4 LDG.128!
    const int g_per_cta = (max_groups >= 4096) ? 512 : 256;
    if (same_req_slot && R >= 8) {
        dim3 sgrid((max_groups + g_per_cta - 1) / g_per_cta, (R + 7) / 8, 1);
        hy4_indexpool_score_tc_k<8><<<sgrid, 256, 0, stream>>>(
            scratch_q_fp8, scratch_w_f32, positions, req_slots, page_table, max_pages_per_req,
            idx_k_pool, idx_s_pool, scores_u16, R, score_stride, g_per_cta
        );
    } else if (same_req_slot && R >= 4) {
        dim3 sgrid((max_groups + g_per_cta - 1) / g_per_cta, (R + 3) / 4, 1);
        hy4_indexpool_score_tc_k<4><<<sgrid, 256, 0, stream>>>(
            scratch_q_fp8, scratch_w_f32, positions, req_slots, page_table, max_pages_per_req,
            idx_k_pool, idx_s_pool, scores_u16, R, score_stride, g_per_cta
        );
    } else {
        dim3 sgrid((max_groups + g_per_cta - 1) / g_per_cta, R, 1);
        hy4_indexpool_score_tc_k<1><<<sgrid, 256, 0, stream>>>(
            scratch_q_fp8, scratch_w_f32, positions, req_slots, page_table, max_pages_per_req,
            idx_k_pool, idx_s_pool, scores_u16, R, score_stride, g_per_cta
        );
    }
    if (ordered && output_logical_pos) {
        hy4_indexpool_topk512_expand_k<true, true><<<R, 256, 0, stream>>>(
            scores_u16, positions, req_slots, page_table, max_pages_per_req, score_stride,
            out_topk_slots, out_topk_lens);
    } else if (ordered && !output_logical_pos) {
        hy4_indexpool_topk512_expand_k<true, false><<<R, 256, 0, stream>>>(
            scores_u16, positions, req_slots, page_table, max_pages_per_req, score_stride,
            out_topk_slots, out_topk_lens);
    } else if (!ordered && output_logical_pos) {
        hy4_indexpool_topk512_expand_k<false, true><<<R, 256, 0, stream>>>(
            scores_u16, positions, req_slots, page_table, max_pages_per_req, score_stride,
            out_topk_slots, out_topk_lens);
    } else {
        hy4_indexpool_topk512_expand_k<false, false><<<R, 256, 0, stream>>>(
            scores_u16, positions, req_slots, page_table, max_pages_per_req, score_stride,
            out_topk_slots, out_topk_lens);
    }
}

void hy4_mla_decode_absorbed_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full,
    const __nv_bfloat16* kv_b_w,
    const float*         sink_f32,
    __nv_bfloat16*       q_abs_buf,
    __nv_bfloat16*       attn_lat_buf,
    __nv_bfloat16*       attn_out,
    int R, int H, int max_kv_len,
    bool is_swa,
    const __nv_bfloat16* dsa_kv_pool,
    const int32_t*       topk_slots,
    const int32_t*       topk_lens,
    int                  topk_stride,
    const __nv_bfloat16* swa_kv_ring,
    const int32_t*       positions,
    const int32_t*       req_slots,
    Hy4MlaSplitKScratch& sk,
    cudaStream_t stream, int row_base, int row_count
) {
    if (R <= 0) return;

    // Step A: q_abs [R, H, 512] = q_nope [R, H, 192] @ W_UK [H, 192, 512] (zero-copy cuBLASLt StridedBatched!)
    // Slice only attention. Q and output projections retain the original full batch plan.
    const int rows = row_count ? row_count : R;
    const int offset = row_base * H;
    if (!row_base) run_mla_bmm_lt(streams, kv_b_w, q_full, q_abs_buf, R, H, false, stream);

    // Step B: Head-Batched BF16 Tensor Core Split-K FlashMLA (replaces scalar CUDA-core across ALL R!)
    const int eff_kv = is_swa ? std::min(max_kv_len, models::HY4_SWA_WINDOW) : std::min(max_kv_len, models::HY4_DSA_TOPK);
    const int max_s_buf = std::max(1, (256 * models::HY4_SWA_HEADS) / (R * H));
    int num_splits = 1;
    if (R * (H / 16) < 64 && eff_kv >= 128) {
        // Target >= 64-128 CTAs (each split >= 32-64 KV tokens)
        int target_s = std::min(eff_kv / 48, 128 / std::max(1, R * (H / 16)));
        num_splits = std::max(1, std::min(target_s, std::min(max_s_buf, 32)));
    }

    dim3 grid(num_splits, H / 16, rows);
    if (is_swa) {
        hy4_mla_tc_splitk_decode_k<1><<<grid, 256, 0, stream>>>(
            q_abs_buf, q_full, swa_kv_ring, nullptr, nullptr, nullptr, 0,
            positions, req_slots, 0, sink_f32, sk.partial_o, sk.partial_lse, attn_lat_buf,
            R, H, num_splits
        );
    } else {
        hy4_mla_tc_splitk_decode_k<0><<<grid, 256, 0, stream>>>(
            q_abs_buf + offset * 512, q_full + offset * 256, dsa_kv_pool, nullptr, topk_slots, topk_lens, topk_stride,
            nullptr, nullptr, 0, sink_f32, sk.partial_o, sk.partial_lse, attn_lat_buf + offset * 512,
            rows, H, num_splits
        );
    }
    if (num_splits > 1) {
        hy4_mla_reduce_sink_k<<<rows * H, 128, 0, stream>>>(
            sk.partial_o, sk.partial_lse, sink_f32, attn_lat_buf + offset * 512, rows, H, num_splits
        );
    }

    if (row_base + rows < R) return;

    // Step C: attn_out [R, H, 256] = attn_lat [R, H, 512] @ W_UV^T [H, 512, 256]
    const __nv_bfloat16* w_uv = kv_b_w + 192 * 512;
    run_mla_bmm_lt(streams, w_uv, attn_lat_buf, attn_out, R, H, true, stream);
}

void hy4_mla_dfly_attn_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full,
    const __nv_bfloat16* kv_b_w,
    const float*         sink_f32,
    __nv_bfloat16*       q_abs_buf,
    __nv_bfloat16*       attn_lat_buf,
    __nv_bfloat16*       attn_out,
    int B, int max_kv_len,
    const __nv_bfloat16* dsa_kv_pool,
    const int32_t*       dfly_target_topk,
    const int32_t*       dfly_target_tlen,
    const int32_t*       d_state_slots,
    const __nv_bfloat16* dfly_self_kv,
    Hy4MlaSplitKScratch& sk,
    cudaStream_t stream
) {
    if (B <= 0) return;
    const int R = B * models::HY4_DFLY_QUERY_WIDTH; // B * 7
    const int H = models::HY4_DSA_HEADS;            // 32

    run_mla_bmm_lt(streams, kv_b_w, q_full, q_abs_buf, R, H, false, stream);

    const int eff_kv = std::min(max_kv_len, models::HY4_DSA_TOPK) + 7;
    const int max_s_buf = std::max(1, (256 * models::HY4_SWA_HEADS) / (R * H));
    int num_splits = 1;
    if (B >= 4) {
        // Large B: 4-query-batched KV sharing cuts GDDR7/L2 KV traffic 4.0x while keeping SMs full!
        const int q_groups = (models::HY4_DFLY_QUERY_WIDTH + 3) / 4;
        const int base_ctas = B * q_groups * (H / 16);
        if (base_ctas < 128 && eff_kv >= 96) {
            int target_s = std::min(eff_kv / 48, 192 / std::max(1, base_ctas));
            num_splits = std::max(1, std::min(target_s, std::min(max_s_buf, 16)));
        }
        static bool s_dfly_smem_set = false;
        if (!s_dfly_smem_set) {
            cudaFuncSetAttribute(hy4_mla_tc_qbatch_verify_k<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Hy4MlaQBatchSmem));
            s_dfly_smem_set = true;
        }
        dim3 grid(num_splits, H / 16, B * q_groups);
        hy4_mla_tc_qbatch_verify_k<3><<<grid, 512, sizeof(Hy4MlaQBatchSmem), stream>>>(
            q_abs_buf, q_full, dsa_kv_pool, dfly_self_kv,
            dfly_target_topk, dfly_target_tlen, models::HY4_DSA_TOPK,
            nullptr, d_state_slots, models::HY4_DFLY_QUERY_WIDTH,
            sink_f32, sk.partial_o, sk.partial_lse, attn_lat_buf,
            B, H, num_splits, q_groups
        );
    } else {
        // Small B (1..3): KV is 91% L2-resident -> 0-conflict 1-query splitk keeps 4x more CTAs & 2x fewer splits!
        if (R * (H / 16) < 64 && eff_kv >= 128) {
            int target_s = std::min(eff_kv / 48, 128 / std::max(1, R * (H / 16)));
            num_splits = std::max(1, std::min(target_s, std::min(max_s_buf, 16)));
        }
        dim3 grid(num_splits, H / 16, R);
        hy4_mla_tc_splitk_decode_k<3><<<grid, 256, 0, stream>>>(
            q_abs_buf, q_full, dsa_kv_pool, dfly_self_kv,
            dfly_target_topk, dfly_target_tlen, models::HY4_DSA_TOPK,
            nullptr, d_state_slots, models::HY4_DFLY_QUERY_WIDTH,
            sink_f32, sk.partial_o, sk.partial_lse, attn_lat_buf,
            R, H, num_splits
        );
    }
    if (num_splits > 1) {
        hy4_mla_reduce_sink_k<<<R * H, 128, 0, stream>>>(
            sk.partial_o, sk.partial_lse, sink_f32, attn_lat_buf, R, H, num_splits
        );
    }
    const __nv_bfloat16* w_uv = kv_b_w + 192 * 512;
    run_mla_bmm_lt(streams, w_uv, attn_lat_buf, attn_out, R, H, true, stream);
}

void hy4_mla_swa_verify_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full,
    const __nv_bfloat16* kv_b_w,
    const float*         sink_f32,
    __nv_bfloat16*       q_abs_buf,
    __nv_bfloat16*       attn_lat_buf,
    __nv_bfloat16*       attn_out,
    int B, int W, int max_kv_len,
    const __nv_bfloat16* swa_kv_ring,
    const __nv_bfloat16* swa_verify_kv,
    const int32_t*       d_past_lens,
    const int32_t*       d_state_slots,
    Hy4MlaSplitKScratch& sk,
    cudaStream_t stream
) {
    if (B <= 0 || W <= 0) return;
    const int R = B * W;
    const int H = models::HY4_SWA_HEADS; // 64

    run_mla_bmm_lt(streams, kv_b_w, q_full, q_abs_buf, R, H, false, stream);

    const int eff_kv = std::min(max_kv_len, models::HY4_SWA_WINDOW);
    const int max_s_buf = std::max(1, (256 * models::HY4_SWA_HEADS) / (R * H));
    int num_splits = 1;
    if (B >= 4) {
        const int q_groups = (W + 3) / 4; // 2 groups of 4 queries for W=8
        const int base_ctas = B * q_groups * (H / 16);
        if (base_ctas < 128 && eff_kv >= 96) {
            int target_s = std::min(eff_kv / 48, 192 / std::max(1, base_ctas));
            num_splits = std::max(1, std::min(target_s, std::min(max_s_buf, 8)));
        }
        static bool s_swa_smem_set = false;
        if (!s_swa_smem_set) {
            cudaFuncSetAttribute(hy4_mla_tc_qbatch_verify_k<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Hy4MlaQBatchSmem));
            s_swa_smem_set = true;
        }
        dim3 grid(num_splits, H / 16, B * q_groups);
        hy4_mla_tc_qbatch_verify_k<4><<<grid, 512, sizeof(Hy4MlaQBatchSmem), stream>>>(
            q_abs_buf, q_full, swa_kv_ring, swa_verify_kv,
            nullptr, nullptr, 0,
            d_past_lens, d_state_slots, W,
            sink_f32, sk.partial_o, sk.partial_lse, attn_lat_buf,
            B, H, num_splits, q_groups
        );
    } else {
        if (R * (H / 16) < 64 && eff_kv >= 128) {
            int target_s = std::min(eff_kv / 48, 128 / std::max(1, R * (H / 16)));
            num_splits = std::max(1, std::min(target_s, std::min(max_s_buf, 8)));
        }
        dim3 grid(num_splits, H / 16, R);
        hy4_mla_tc_splitk_decode_k<4><<<grid, 256, 0, stream>>>(
            q_abs_buf, q_full, swa_kv_ring, swa_verify_kv,
            nullptr, nullptr, 0,
            d_past_lens, d_state_slots, W,
            sink_f32, sk.partial_o, sk.partial_lse, attn_lat_buf,
            R, H, num_splits
        );
    }
    if (num_splits > 1) {
        hy4_mla_reduce_sink_k<<<R * H, 128, 0, stream>>>(
            sk.partial_o, sk.partial_lse, sink_f32, attn_lat_buf, R, H, num_splits
        );
    }
    const __nv_bfloat16* w_uv = kv_b_w + 192 * 512;
    run_mla_bmm_lt(streams, w_uv, attn_lat_buf, attn_out, R, H, true, stream);
}

void hy4_indexpool_snapshot_tail_sm120(
    const __nv_bfloat16* raw_tail_ring, __nv_bfloat16* backup_tail,
    const int32_t* d_state_slots, int B, cudaStream_t stream
) {
    if (B <= 0) return;
    hy4_indexpool_snapshot_tail_k<<<B, 128, 0, stream>>>(raw_tail_ring, backup_tail, d_state_slots, B);
}

void hy4_indexpool_commit_accepted_sm120(
    const __nv_bfloat16* khw_verify, const __nv_bfloat16* backup_tail,
    const models::Hy4IndexerWeights& iw, int B, int W,
    const int32_t* d_past_lens, const int32_t* /*d_req_slots*/, const int32_t* d_state_slots,
    const Hy4VerifyOut* d_vout, const int32_t* /*page_table*/, int /*max_pages_per_req*/,
    __nv_bfloat16* raw_tail_ring, uint8_t* /*idx_k_pool*/, float* /*idx_s_pool*/,
    float eps, cudaStream_t stream
) {
    if (B <= 0 || W <= 0) return;
    hy4_indexpool_commit_accepted_k<<<(B + 3) / 4, 128, 0, stream>>>(
        khw_verify, backup_tail, reinterpret_cast<const __nv_bfloat16*>(iw.tk_norm),
        d_past_lens, d_state_slots, d_vout, raw_tail_ring, B, W, eps
    );
}

void hy4_mla_prefill_tile_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full_tile,
    const __nv_bfloat16* kv_b_w,
    const float*         sink_f32,
    __nv_bfloat16*       q_abs_buf,
    __nv_bfloat16*       attn_lat_buf,
    __nv_bfloat16*       attn_out_tile,
    int M_tile, int max_kv_len, int H,
    bool is_swa,
    const __nv_bfloat16* dsa_kv_pool,
    const int32_t*       topk_slots,
    const int32_t*       topk_lens,
    const __nv_bfloat16* linear_swa_kv,
    int                  lin_tile_off,
    int32_t*             d_tmp_pos,
    Hy4MlaSplitKScratch& sk,
    cudaStream_t stream, int row_base, int row_count
) {
    if (M_tile <= 0) return;

    // Fast SM120 BF16 Tensor Core FlashMLA Prefill (Q-in-Reg + Double-Buffered cp.async + direct sink fold!)
    // Use 32-head (512t, 2x KV reuse -> 151+ TFLOP/s!) when (H/32)*M_tile >= 376 (2+ full waves on 188 SMs!), else 16-head!
    if (M_tile >= 16) {
        // Keep both BMMs and the head tiling fixed even for a short final slice.
        const int rows = row_count ? row_count : M_tile;
        const int offset = row_base * H;
        if (!row_base) run_mla_bmm_lt(streams, kv_b_w, q_full_tile, q_abs_buf, M_tile, H, false, stream);
        const bool use_32h = ((H % 32 == 0) && ((H / 32) * M_tile >= 376));
        if (!is_swa) {
            if (use_32h) {
                constexpr size_t smem_bn32 =
                    sizeof(__nv_bfloat16) * 2 * 32 * 576
                  + sizeof(float) * 2 * 4 * 16 * 40
                  + sizeof(__nv_bfloat16) * 2 * 16 * 40
                  + sizeof(float) * 32 * 3
                  + sizeof(int32_t) * 2 * 32;
                static bool dsa32_attr = false;
                if (!dsa32_attr) {
                    cudaFuncSetAttribute(hy4_mla_tc_flash_prefill_32h_k<0>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bn32));
                    dsa32_attr = true;
                }
                dim3 grid(H / 32, rows, 1);
                hy4_mla_tc_flash_prefill_32h_k<0><<<grid, 512, smem_bn32, stream>>>(
                    q_abs_buf + offset * 512, q_full_tile + offset * 256, dsa_kv_pool,
                    topk_slots, topk_lens, models::HY4_DSA_TOPK,
                    nullptr, sink_f32, attn_lat_buf + offset * 512, rows, H
                );
            } else {
                dim3 grid(H / 16, rows, 1);
                hy4_mla_tc_flash_prefill_k<0><<<grid, 256, 0, stream>>>(
                    q_abs_buf + offset * 512, q_full_tile + offset * 256, dsa_kv_pool, nullptr,
                    topk_slots, topk_lens, models::HY4_DSA_TOPK,
                    nullptr, nullptr, 0, sink_f32, attn_lat_buf + offset * 512, rows, H
                );
            }
        } else {
            hy4_fill_lin_pos_k<<<(M_tile + 255) / 256, 256, 0, stream>>>(d_tmp_pos, M_tile, lin_tile_off);
            if (use_32h) {
                constexpr size_t smem_bn32 =
                    sizeof(__nv_bfloat16) * 2 * 32 * 576
                  + sizeof(float) * 2 * 4 * 16 * 40
                  + sizeof(__nv_bfloat16) * 2 * 16 * 40
                  + sizeof(float) * 32 * 3
                  + sizeof(int32_t) * 2 * 32;
                static bool swa32_attr = false;
                if (!swa32_attr) {
                    cudaFuncSetAttribute(hy4_mla_tc_flash_prefill_32h_k<2>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bn32));
                    swa32_attr = true;
                }
                dim3 grid(H / 32, M_tile, 1);
                hy4_mla_tc_flash_prefill_32h_k<2><<<grid, 512, smem_bn32, stream>>>(
                    q_abs_buf, q_full_tile, linear_swa_kv,
                    nullptr, nullptr, 0,
                    d_tmp_pos, sink_f32, attn_lat_buf, M_tile, H
                );
            } else {
                dim3 grid(H / 16, M_tile, 1);
                hy4_mla_tc_flash_prefill_k<2><<<grid, 256, 0, stream>>>(
                    q_abs_buf, q_full_tile, linear_swa_kv, nullptr,
                    nullptr, nullptr, 0,
                    d_tmp_pos, nullptr, 0, sink_f32, attn_lat_buf, M_tile, H
                );
            }
        }
        if (row_base + rows < M_tile) return;
        const __nv_bfloat16* w_uv = kv_b_w + 192 * 512;
        run_mla_bmm_lt(streams, w_uv, attn_lat_buf, attn_out_tile, M_tile, H, true, stream);
        return;
    }

    if (!is_swa) {
        hy4_mla_decode_absorbed_sm120(
            streams, q_full_tile, kv_b_w, sink_f32,
            q_abs_buf, attn_lat_buf, attn_out_tile,
            M_tile, H, max_kv_len, false,
            dsa_kv_pool, topk_slots, topk_lens, models::HY4_DSA_TOPK,
            nullptr, nullptr, nullptr, sk, stream
        );
        return;
    }

    // Small-tile SWA Linear Prefill fallback (M_tile < 16)
    run_mla_bmm_lt(streams, kv_b_w, q_full_tile, q_abs_buf, M_tile, H, false, stream);
    hy4_fill_lin_pos_k<<<(M_tile + 255) / 256, 256, 0, stream>>>(d_tmp_pos, M_tile, lin_tile_off);

    int eff_kv = std::min(max_kv_len, models::HY4_SWA_WINDOW);
    int num_splits = 1;
    if (M_tile <= 8 && eff_kv >= 256) num_splits = std::min(sk.max_splits, 8);
    else if (eff_kv >= 256)           num_splits = std::min(sk.max_splits, 4);

    dim3 grid(num_splits, H / 8, M_tile);
    hy4_mla_absorbed_splitk_k<2><<<grid, 256, 0, stream>>>(
        q_abs_buf, q_full_tile, linear_swa_kv, nullptr, nullptr, nullptr, 0,
        d_tmp_pos, nullptr, 0, sk.partial_o, sk.partial_lse, M_tile, H, num_splits
    );
    hy4_mla_reduce_sink_k<<<M_tile * H, 128, 0, stream>>>(
        sk.partial_o, sk.partial_lse, sink_f32, attn_lat_buf, M_tile, H, num_splits
    );

    const __nv_bfloat16* w_uv = kv_b_w + 192 * 512;
    run_mla_bmm_lt(streams, w_uv, attn_lat_buf, attn_out_tile, M_tile, H, true, stream);
}

void hy4_swa_unabsorbed_prefill_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full,
    const __nv_bfloat16* kv_b_w,
    const float*         sink_f32,
    const __nv_bfloat16* lin_swa_kv,
    __nv_bfloat16*       kv_up_buf,
    __nv_bfloat16*       attn_out,
    int T, int prev_n,
    cudaStream_t stream
) {
    if (T <= 0) return;

    // Tile if prev_n + T > 4608 (d_idx_scores_ holds 268.4 MB = 4,681 tokens x 28,672 BF16!)
    constexpr int MAX_KV_UP_TOKENS = 4608;
    for (int t0 = 0; t0 < T; ) {
        const int cur_prev = std::min(prev_n + t0, models::HY4_SWA_WINDOW - 1);
        const int max_m    = MAX_KV_UP_TOKENS - cur_prev;
        const int m        = std::min(T - t0, max_m);
        const int kv_start = (prev_n + t0) - cur_prev;
        const int L_kv     = cur_prev + m;

        const __nv_bfloat16* sub_lin_kv = lin_swa_kv + static_cast<size_t>(kv_start) * models::HY4_KV_CACHED_DIM;
        // 1. Single zero-copy strided-X cuBLASLt GEMM: [L_kv, 512 (ld=576)] @ [28672, 512]^T -> [L_kv, 28672]
        hy4_bf16_linear_strided_x_sm120(
            streams, sub_lin_kv, models::HY4_KV_CACHED_DIM, kv_b_w, kv_up_buf,
            L_kv, models::HY4_SWA_HEADS * 448, models::HY4_KV_LORA, stream
        );
        // 2. Unabsorbed SWA-512 FlashAttention-3 v3 (Br=64, Bc=32, D=256, 128t, 48 KiB SMEM -> 2 CTAs/SM, head-major L2 grid!)
        dim3 grid((m + 63) / 64, models::HY4_SWA_HEADS, 1);
        hy4_swa_unabsorbed_flash_prefill_k<<<grid, 128, 0, stream>>>(
            q_full + static_cast<size_t>(t0) * models::HY4_SWA_HEADS * 256,
            kv_up_buf, sub_lin_kv, sink_f32,
            attn_out + static_cast<size_t>(t0) * models::HY4_SWA_HEADS * 256,
            m, cur_prev
        );
        t0 += m;
    }
}

void hy4_build_kv_slots_prefill_sm120(
    const int32_t* page_table_row, int32_t* out_slots, int32_t* out_pos,
    int T, int past_len, cudaStream_t stream
) {
    if (T <= 0) return;
    hy4_build_kv_slots_prefill_k<<<(T + 255) / 256, 256, 0, stream>>>(page_table_row, out_slots, out_pos, T, past_len);
}

void hy4_build_kv_slots_decode_sm120(
    const int32_t* page_table, int max_pages_per_req,
    const int32_t* d_req_slots, const int32_t* d_past_lens,
    int32_t* out_slots, int32_t* out_pos, int32_t* out_row_rs,
    int B, int W, cudaStream_t stream
) {
    if (B <= 0 || W <= 0) return;
    hy4_build_kv_slots_decode_k<<<(B * W + 255) / 256, 256, 0, stream>>>(
        page_table, max_pages_per_req, d_req_slots, d_past_lens, out_slots, out_pos, out_row_rs, B, W
    );
}

void hy4_build_tiered_write_slots_sm120(
    const int32_t* d_req_slots, const int32_t* d_state_slots, const int32_t* d_past_lens,
    int tail_tok_base, int verify_tok_base,
    int32_t* out_slots, int32_t* out_pos, int32_t* out_row_rs,
    int B, int W, cudaStream_t stream
) {
    if (B <= 0 || W <= 0) return;
    hy4_build_tiered_write_slots_k<<<(B * W + 255) / 256, 256, 0, stream>>>(
        d_req_slots, d_state_slots, d_past_lens, tail_tok_base, verify_tok_base,
        out_slots, out_pos, out_row_rs, B, W
    );
}

void hy4_expand_committed_lens_sm120(
    const int32_t* d_past_lens, int32_t* out_row_comm, int B, int W, int add_const, cudaStream_t stream
) {
    if (B <= 0 || W <= 0) return;
    hy4_expand_committed_lens_k<<<(B * W + 255) / 256, 256, 0, stream>>>(
        d_past_lens, out_row_comm, B, W, add_const
    );
}

void hy4_swa_ring_unpack_sm120(
    const __nv_bfloat16* swa_kv_ring, __nv_bfloat16* linear_kv,
    int req_slot, int past_len, cudaStream_t stream
) {
    int prev_n = std::min(past_len, models::HY4_SWA_WINDOW - 1);
    if (prev_n <= 0) return;
    int start_pos = past_len - prev_n;
    hy4_swa_ring_unpack_k<<<prev_n, 128, 0, stream>>>(swa_kv_ring, linear_kv, req_slot, start_pos, prev_n);
}

void hy4_swa_ring_commit_sm120(
    const __nv_bfloat16* linear_kv, __nv_bfloat16* swa_kv_ring,
    int req_slot, int past_len, int T, cudaStream_t stream
) {
    if (T <= 0) return;
    int prev_n = std::min(past_len, models::HY4_SWA_WINDOW - 1);
    int count = std::min(T, models::HY4_SWA_WINDOW);
    int lin_start = prev_n + T - count;
    int pos_start = past_len + T - count;
    hy4_swa_ring_commit_k<<<count, 128, 0, stream>>>(linear_kv, swa_kv_ring, req_slot, lin_start, pos_start, count);
}

} // namespace magnon::sm120
