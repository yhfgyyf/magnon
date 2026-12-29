// Magnon SM120 (Blackwell RTX PRO 6000) Core Operators for Hy4.1-flash-NVFP4 + DFly2.1
//   - iHC (hc_mult=4, H=3072): expand, pre_norm, post, fused post_pre_norm, head_norm (0 spills!)
//   - Engram: per-head RMSNorm + 4-stream gated combine matching hy4_flash_engram.py bit-for-bit
//   - MXFP8 Linear: W8A16 bandwidth-saturated GEMV (M<=32, fused sigmoid_mul!) + cuBLASLt MXFP8 W8A8 (M>32, 815 TF!)
//   - BF16 Linear (cuBLASLt FP32-acc, BF16 or FP32 out for lm_head), SwiGLU, Sampling, DFly2.1 helpers

#include "magnon/kernels/hy4_sm120.hpp"
#include "magnon/kernels/muse_sm120.hpp"
#include "hy4_codegen.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace magnon::sm120 {

bool hy4_fixed_lt_plan_sm120() {
    static const bool fixed = [] {
        const char* flag = std::getenv("MAGNON_HY4_FIXED_LT");
        return flag && flag[0] == '1';
    }();
    return fixed;
}

namespace {

static constexpr float kEps32   = 1.1920928955078125e-7f; // torch.finfo(float32).eps
static constexpr float kEpsBf16 = 0.0078125f;             // torch.finfo(bfloat16).eps (2^-7)

__device__ __forceinline__ int64_t swizzle_128x4_off(int64_t r, int64_t c, int64_t padded_cols) {
    return ((r >> 7) * (padded_cols >> 2) + (c >> 2)) * 512
         + (r & 31) * 16
         + ((r & 127) >> 5) * 4
         + (c & 3);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Back-to-back reductions can start writing warp partials while other
// warps are still reading the previous result. A separate broadcast slot
// survives until the next reduction's first barrier.
struct BlockSumScratch {
    float partial[8];
    float total;
};

__device__ __forceinline__ float block_sum_256(float v, BlockSumScratch& smem) {
    v = warp_sum(v);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem.partial[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem.partial[threadIdx.x] : 0.0f;
    if (wid == 0) {
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) smem.total = tot;
    }
    __syncthreads();
    return smem.total;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float bf16_round_f32(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// ============================================================================
// 1. iHC Kernels (hc_mult=4, H=3072, 256 threads/token -> 12 cols/thread)
// ============================================================================

__global__ void __launch_bounds__(256) hy4_ihc_expand_k(
    const uint4* __restrict__ x_in,  // [T, 3072/8]
    uint4*       __restrict__ res_4, // [T, 4, 3072/8]
    int T
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(T) * 384; // 3072 / 8 = 384
    if (idx >= total) return;
    int64_t t = idx / 384;
    int64_t c = idx - t * 384;
    uint4 v = x_in[idx];
    int64_t base = t * 4 * 384 + c;
    res_4[base + 0 * 384] = v;
    res_4[base + 1 * 384] = v;
    res_4[base + 2 * 384] = v;
    res_4[base + 3 * 384] = v;
}

// Coherent L2-cached global loads (bypass L1) for cross-CTA Split-K reduction
__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ld_cg_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static constexpr int HY4_IHC_MAX_SMALL_T = 16;
static constexpr int HY4_IHC_MAX_SPLITS  = 48;
__device__ float    g_ihc_part[HY4_IHC_MAX_SMALL_T][HY4_IHC_MAX_SPLITS][9];
__device__ uint32_t g_ihc_done[HY4_IHC_MAX_SMALL_T];

// Multi-CTA Split-K iHC Kernel v3 for small T (1 <= T <= 16):
// 256-byte coalesced half-warp float4 reads (2 half-warps x 4 hc_fn rows = 2x less loop & 0 cacheline waste!)
// + parallel 128-thread L2-coherent last-CTA epilogue (0 spills, CUDA Graph safe!).
template <bool HAS_PREV_OUT, bool HAS_OUT_NORM>
__global__ void __launch_bounds__(128, 4) hy4_ihc_splitk_smallt_k(
    const __nv_bfloat16* __restrict__ sub_out,    // [T, 3072]
    const __nv_bfloat16* __restrict__ out_norm_w, // [3072]
    const float*         __restrict__ prev_post,  // [T, 4]
    __nv_bfloat16*       __restrict__ res_4,      // [T, 4, 3072]
    const float*         __restrict__ hc_fn,      // [8, 12288]
    const float*         __restrict__ hc_scale,   // [2]
    const float*         __restrict__ hc_base,    // [8]
    const __nv_bfloat16* __restrict__ rms_w,      // [3072]
    __nv_bfloat16*       __restrict__ y_out,      // [T, 3072]
    float*               __restrict__ next_post,  // [T, 4]
    int k_splits, float rms_eps
) {
    const int sp   = blockIdx.x;   // 0..k_splits-1
    const int t    = blockIdx.y;   // 0..T-1
    const int tid  = threadIdx.x;  // 0..127
    const int wid  = tid >> 5;     // 0..3 (stream s in Step 2)
    const int lane = tid & 31;
    const int half = lane >> 4;    // 0..1 (half 0 owns hc_fn rows 0..3; half 1 owns rows 4..7!)
    const int l16  = lane & 15;    // 0..15 (16 x float4 = 256B = 2 full 128B cache lines!)

    __shared__ float s_part[4][9];
    __shared__ float s_pre[4];
    __shared__ float s_inv;
    __shared__ int   s_is_last;

    // Step 1: Optional out_norm inverse RMS (6 KB sub_out broadcast from L2 in 3 uint4/thread!)
    float inv_o = 1.0f;
    if constexpr (HAS_PREV_OUT && HAS_OUT_NORM) {
        const uint4* out_u4 = reinterpret_cast<const uint4*>(sub_out + static_cast<int64_t>(t) * 3072);
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            uint4 u = __ldg(out_u4 + k * 128 + tid);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b[j]);
                sq += f.x * f.x + f.y * f.y;
            }
        }
        float wsq = warp_sum(sq);
        if (lane == 0) s_part[wid][0] = wsq;
        __syncthreads();
        if (tid == 0) {
            float tot = s_part[0][0] + s_part[1][0] + s_part[2][0] + s_part[3][0];
            s_inv = rsqrtf(tot * (1.0f / 3072.0f) + rms_eps);
        }
        __syncthreads();
        inv_o = s_inv;
    }

    // Step 2: Warp wid handles stream s = wid over this CTA's column slice; 2 half-warps x 4 rows (256B coalesced!)
    const int u2_per_sp = 768 / k_splits; // exact multiple of 16: 16, 32, or 64!
    const int col4_base = sp * u2_per_sp;
    const uint2* out_u2 = HAS_PREV_OUT ? reinterpret_cast<const uint2*>(sub_out + static_cast<int64_t>(t) * 3072) : nullptr;
    const uint2* onw_u2 = (HAS_PREV_OUT && HAS_OUT_NORM) ? reinterpret_cast<const uint2*>(out_norm_w) : nullptr;
    uint2* res_g_u2     = reinterpret_cast<uint2*>(res_4 + static_cast<int64_t>(t) * 12288);
    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn);
    const float pp      = HAS_PREV_OUT ? prev_post[t * 4 + wid] : 0.0f;

    float sq_s = 0.0f;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    const int r_base = half * 4;

    for (int j = l16; j < u2_per_sp; j += 16) {
        const int c4      = col4_base + j;
        const int flat_c4 = wid * 768 + c4;
        float r0x = 0.0f, r0y = 0.0f, r1x = 0.0f, r1y = 0.0f;
        if (half == 0) {
            uint2 ru = res_g_u2[flat_c4];
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
            float2 r0 = __bfloat1622float2(rb[0]);
            float2 r1 = __bfloat1622float2(rb[1]);
            if constexpr (HAS_PREV_OUT) {
                uint2 ou = __ldg(out_u2 + c4);
                const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&ou);
                float2 f0 = __bfloat1622float2(ob[0]);
                float2 f1 = __bfloat1622float2(ob[1]);
                if constexpr (HAS_OUT_NORM) {
                    uint2 wu = __ldg(onw_u2 + c4);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
                    float2 w0 = __bfloat1622float2(wb[0]);
                    float2 w1 = __bfloat1622float2(wb[1]);
                    f0.x = bf16_round_f32(f0.x * inv_o * w0.x);
                    f0.y = bf16_round_f32(f0.y * inv_o * w0.y);
                    f1.x = bf16_round_f32(f1.x * inv_o * w1.x);
                    f1.y = bf16_round_f32(f1.y * inv_o * w1.y);
                }
                r0.x = bf16_round_f32(r0.x + pp * f0.x);
                r0.y = bf16_round_f32(r0.y + pp * f0.y);
                r1.x = bf16_round_f32(r1.x + pp * f1.x);
                r1.y = bf16_round_f32(r1.y + pp * f1.y);
                __nv_bfloat162 nb[2] = {__floats2bfloat162_rn(r0.x, r0.y), __floats2bfloat162_rn(r1.x, r1.y)};
                res_g_u2[flat_c4] = *reinterpret_cast<const uint2*>(nb);
            }
            r0x = r0.x; r0y = r0.y; r1x = r1.x; r1y = r1.y;
            sq_s += r0x * r0x + r0y * r0y + r1x * r1x + r1y * r1y;
        }
        r0x = __shfl_sync(0xffffffffu, r0x, l16);
        r0y = __shfl_sync(0xffffffffu, r0y, l16);
        r1x = __shfl_sync(0xffffffffu, r1x, l16);
        r1y = __shfl_sync(0xffffffffu, r1y, l16);

        float4 fv0 = __ldg(fn_f4 + static_cast<int64_t>(r_base + 0) * 3072 + flat_c4);
        float4 fv1 = __ldg(fn_f4 + static_cast<int64_t>(r_base + 1) * 3072 + flat_c4);
        float4 fv2 = __ldg(fn_f4 + static_cast<int64_t>(r_base + 2) * 3072 + flat_c4);
        float4 fv3 = __ldg(fn_f4 + static_cast<int64_t>(r_base + 3) * 3072 + flat_c4);
        g0 += r0x * fv0.x + r0y * fv0.y + r1x * fv0.z + r1y * fv0.w;
        g1 += r0x * fv1.x + r0y * fv1.y + r1x * fv1.z + r1y * fv1.w;
        g2 += r0x * fv2.x + r0y * fv2.y + r1x * fv2.z + r1y * fv2.w;
        g3 += r0x * fv3.x + r0y * fv3.y + r1x * fv3.z + r1y * fv3.w;
    }

    // 16-lane reduction within each half-warp
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        sq_s += __shfl_xor_sync(0xffffffffu, sq_s, off);
        g0   += __shfl_xor_sync(0xffffffffu, g0,   off);
        g1   += __shfl_xor_sync(0xffffffffu, g1,   off);
        g2   += __shfl_xor_sync(0xffffffffu, g2,   off);
        g3   += __shfl_xor_sync(0xffffffffu, g3,   off);
    }
    if (lane == 0) s_part[wid][0] = sq_s;
    if (l16 == 0) {
        s_part[wid][1 + r_base + 0] = g0;
        s_part[wid][1 + r_base + 1] = g1;
        s_part[wid][1 + r_base + 2] = g2;
        s_part[wid][1 + r_base + 3] = g3;
    }
    __syncthreads();

    if (tid < 9) {
        g_ihc_part[t][sp][tid] = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        uint32_t old = atomicAdd(&g_ihc_done[t], 1u);
        if (old == static_cast<uint32_t>(k_splits - 1)) {
            g_ihc_done[t] = 0u;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    // Step 3 (Last arriving CTA only): Parallel 128-thread L2-coherent reduction across 0..k_splits-1!
    // Each of 128 threads accumulates splits (tid, tid+128...) for all 9 channels -> 4-warp reduction (128x faster!)
    {
        float loc[9] = {0,0,0,0,0,0,0,0,0};
        for (int s_idx = tid; s_idx < k_splits; s_idx += 128) {
            #pragma unroll
            for (int c = 0; c < 9; ++c) loc[c] += ld_cg_f32(&g_ihc_part[t][s_idx][c]);
        }
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            float w = warp_sum(loc[c]);
            if (lane == 0) s_part[wid][c] = w;
        }
        __syncthreads();
        if (tid < 9) {
            s_part[0][tid] = (s_part[0][tid] + s_part[1][tid]) + (s_part[2][tid] + s_part[3][tid]);
        }
    }
    __syncthreads();
    if (tid < 8) {
        float inv_flat = rsqrtf(s_part[0][0] * (1.0f / 12288.0f) + rms_eps);
        float sc = (tid < 4) ? hc_scale[0] : hc_scale[1];
        float sig = fast_sigmoid(s_part[0][1 + tid] * inv_flat * sc + hc_base[tid]);
        if (tid < 4) {
            s_pre[tid] = sig + models::HY4_HC_EPS;
        } else {
            next_post[t * 4 + (tid - 4)] = models::HY4_HC_MAG * sig + models::HY4_HC_EPS;
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const uint4* res_u4 = reinterpret_cast<const uint4*>(res_4 + static_cast<int64_t>(t) * 12288);
    uint4 v_u4[3];
    float ysq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int c8 = k * 128 + tid; // 0..383 (384 uint4 = 3072 BF16)
        uint4 u0 = ld_cg_u4(res_u4 + 0 * 384 + c8);
        uint4 u1 = ld_cg_u4(res_u4 + 1 * 384 + c8);
        uint4 u2 = ld_cg_u4(res_u4 + 2 * 384 + c8);
        uint4 u3 = ld_cg_u4(res_u4 + 3 * 384 + c8);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        __nv_bfloat162 vb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(b0[j]), f1 = __bfloat1622float2(b1[j]);
            float2 f2 = __bfloat1622float2(b2[j]), f3 = __bfloat1622float2(b3[j]);
            float vx = bf16_round_f32(p0 * f0.x + p1 * f1.x + p2 * f2.x + p3 * f3.x);
            float vy = bf16_round_f32(p0 * f0.y + p1 * f1.y + p2 * f2.y + p3 * f3.y);
            vb[j] = __floats2bfloat162_rn(vx, vy);
            ysq += vx * vx + vy * vy;
        }
        v_u4[k] = *reinterpret_cast<const uint4*>(vb);
    }
    float w_ysq = warp_sum(ysq);
    if (lane == 0) s_part[wid][0] = w_ysq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_part[0][0] + s_part[1][0] + s_part[2][0] + s_part[3][0];
        s_inv = rsqrtf(tot * (1.0f / 3072.0f) + rms_eps);
    }
    __syncthreads();
    const float inv_y = s_inv;
    const uint4* rms_u4 = reinterpret_cast<const uint4*>(rms_w);
    uint4* y_u4 = reinterpret_cast<uint4*>(y_out + static_cast<int64_t>(t) * 3072);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int c8 = k * 128 + tid;
        uint4 rwu = __ldg(rms_u4 + c8);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v_u4[k]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&rwu);
        __nv_bfloat162 ob[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 vf = __bfloat1622float2(vb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            ob[j] = __floats2bfloat162_rn(vf.x * inv_y * wf.x, vf.y * inv_y * wf.y);
        }
        y_u4[c8] = *reinterpret_cast<const uint4*>(ob);
    }
}

// Fast 768-thread (24 warps! 1 uint2 = 4 elems/thread -> ZERO k-loop, ZERO 24KB SMEM!)
// Keeps all 4 residual streams in 16 registers and reduces all 9 channels in parallel across warps 0..8!
template <bool HAS_PREV_OUT, bool HAS_OUT_NORM>
__global__ void __launch_bounds__(768, 1) hy4_ihc_fused_k(
    const __nv_bfloat16* __restrict__ sub_out,    // [T, 3072] (if HAS_PREV_OUT)
    const __nv_bfloat16* __restrict__ out_norm_w, // [3072]    (if HAS_OUT_NORM)
    const float*         __restrict__ prev_post,  // [T, 4]    (if HAS_PREV_OUT)
    __nv_bfloat16*       __restrict__ res_4,      // [T, 4, 3072]
    const float*         __restrict__ hc_fn,      // [8, 12288]
    const float*         __restrict__ hc_scale,   // [2]
    const float*         __restrict__ hc_base,    // [8]
    const __nv_bfloat16* __restrict__ rms_w,      // [3072]
    __nv_bfloat16*       __restrict__ y_out,      // [T, 3072]
    float*               __restrict__ next_post,  // [T, 4]
    float rms_eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..767 (3072 / 4 = 768!)
    const int wid = tid >> 5;    // 0..23
    const int lane = tid & 31;
    __shared__ float s_red[9][24];
    __shared__ float s_pre[4];
    __shared__ float s_inv;

    // Step 1: Optional sandwich out_norm(sub_out)
    float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;
    if constexpr (HAS_PREV_OUT) {
        const uint2* out_u2 = reinterpret_cast<const uint2*>(sub_out + static_cast<int64_t>(t) * 3072);
        uint2 u = out_u2[tid];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]);
        float2 f1 = __bfloat1622float2(b[1]);
        ov0 = f0.x; ov1 = f0.y; ov2 = f1.x; ov3 = f1.y;
        if constexpr (HAS_OUT_NORM) {
            float sq = warp_sum(ov0 * ov0 + ov1 * ov1 + ov2 * ov2 + ov3 * ov3);
            if (lane == 0) s_red[0][wid] = sq;
            __syncthreads();
            if (wid == 0) {
                float w = warp_sum((lane < 24) ? s_red[0][lane] : 0.0f);
                if (lane == 0) s_inv = rsqrtf(w * (1.0f / 3072.0f) + rms_eps);
            }
            __syncthreads();
            float inv_o = s_inv;
            uint2 wu = reinterpret_cast<const uint2*>(out_norm_w)[tid];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
            float2 w0 = __bfloat1622float2(wb[0]);
            float2 w1 = __bfloat1622float2(wb[1]);
            ov0 = bf16_round_f32(ov0 * inv_o * w0.x);
            ov1 = bf16_round_f32(ov1 * inv_o * w0.y);
            ov2 = bf16_round_f32(ov2 * inv_o * w1.x);
            ov3 = bf16_round_f32(ov3 * inv_o * w1.y);
        }
    }

    // Step 2: Update res_4 in registers (zero 24KB SMEM!), accumulate sq_flat & 8 gate dots
    float r0x[4], r0y[4], r1x[4], r1y[4];
    float sq_flat = 0.0f;
    float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint2* res_g_u2 = reinterpret_cast<uint2*>(res_4 + static_cast<int64_t>(t) * 12288);
    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn);

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int flat_c4 = s * 768 + tid;
        uint2 ru = res_g_u2[flat_c4];
        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
        float2 r0 = __bfloat1622float2(rb[0]);
        float2 r1 = __bfloat1622float2(rb[1]);
        if constexpr (HAS_PREV_OUT) {
            float pp = prev_post[t * 4 + s];
            r0.x = bf16_round_f32(r0.x + pp * ov0);
            r0.y = bf16_round_f32(r0.y + pp * ov1);
            r1.x = bf16_round_f32(r1.x + pp * ov2);
            r1.y = bf16_round_f32(r1.y + pp * ov3);
            __nv_bfloat162 out_b[2] = {__floats2bfloat162_rn(r0.x, r0.y), __floats2bfloat162_rn(r1.x, r1.y)};
            res_g_u2[flat_c4] = *reinterpret_cast<const uint2*>(out_b);
        }
        r0x[s] = r0.x; r0y[s] = r0.y; r1x[s] = r1.x; r1y[s] = r1.y;
        sq_flat += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            float4 fv = __ldg(fn_f4 + static_cast<int64_t>(n) * 3072 + flat_c4);
            g_acc[n] += r0.x * fv.x + r0.y * fv.y + r1.x * fv.z + r1.y * fv.w;
        }
    }

    // Parallel 9-warp reduction across 24 warps!
    {
        float w_sq = warp_sum(sq_flat);
        if (lane == 0) s_red[0][wid] = w_sq;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            float wg = warp_sum(g_acc[n]);
            if (lane == 0) s_red[1 + n][wid] = wg;
        }
    }
    __syncthreads();
    if (wid < 9) {
        float v = warp_sum((lane < 24) ? s_red[wid][lane] : 0.0f);
        if (lane == 0) s_red[wid][0] = v;
    }
    __syncthreads();
    if (tid < 8) {
        float inv_flat = rsqrtf(s_red[0][0] * (1.0f / 12288.0f) + rms_eps);
        float sc = (tid < 4) ? hc_scale[0] : hc_scale[1];
        float sig = fast_sigmoid(s_red[1 + tid][0] * inv_flat * sc + hc_base[tid]);
        if (tid < 4) {
            s_pre[tid] = sig + models::HY4_HC_EPS;
        } else {
            next_post[t * 4 + (tid - 4)] = models::HY4_HC_MAG * sig + models::HY4_HC_EPS;
        }
    }
    __syncthreads();

    // Step 3: Reduce 4 streams from registers + final RMSNorm -> y_out [T, 3072]
    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float v0 = bf16_round_f32(p0 * r0x[0] + p1 * r0x[1] + p2 * r0x[2] + p3 * r0x[3]);
    float v1 = bf16_round_f32(p0 * r0y[0] + p1 * r0y[1] + p2 * r0y[2] + p3 * r0y[3]);
    float v2 = bf16_round_f32(p0 * r1x[0] + p1 * r1x[1] + p2 * r1x[2] + p3 * r1x[3]);
    float v3 = bf16_round_f32(p0 * r1y[0] + p1 * r1y[1] + p2 * r1y[2] + p3 * r1y[3]);
    float ysq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    if (lane == 0) s_red[0][wid] = ysq;
    __syncthreads();
    if (wid == 0) {
        float w = warp_sum((lane < 24) ? s_red[0][lane] : 0.0f);
        if (lane == 0) s_inv = rsqrtf(w * (1.0f / 3072.0f) + rms_eps);
    }
    __syncthreads();
    float inv_y = s_inv;
    uint2 rwu = reinterpret_cast<const uint2*>(rms_w)[tid];
    const __nv_bfloat162* rwb = reinterpret_cast<const __nv_bfloat162*>(&rwu);
    float2 rw0 = __bfloat1622float2(rwb[0]);
    float2 rw1 = __bfloat1622float2(rwb[1]);
    __nv_bfloat162 ob[2] = {
        __floats2bfloat162_rn(v0 * inv_y * rw0.x, v1 * inv_y * rw0.y),
        __floats2bfloat162_rn(v2 * inv_y * rw1.x, v3 * inv_y * rw1.y)
    };
    reinterpret_cast<uint2*>(y_out + static_cast<int64_t>(t) * 3072)[tid] = *reinterpret_cast<const uint2*>(ob);
}

// Prefill Multi-Token iHC Fused Kernel (BT=4 tokens/CTA, 384t uint4 -> 2 blocks/SM, 77% DRAM BW, 0 spills!)
template <int BT, bool HAS_PREV_OUT, bool HAS_OUT_NORM,
          typename = Hy4PtxasTag<BT == 4 && !HAS_PREV_OUT && !HAS_OUT_NORM>>
__global__ void __launch_bounds__(384, (BT <= 4 ? 2 : 1)) hy4_ihc_fused_prefill_k(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ out_norm_w,
    const float*         __restrict__ prev_post,
    __nv_bfloat16*       __restrict__ res_4,
    const float*         __restrict__ hc_fn,
    const float*         __restrict__ hc_scale,
    const float*         __restrict__ hc_base,
    const __nv_bfloat16* __restrict__ rms_w,
    __nv_bfloat16*       __restrict__ y_out,
    float*               __restrict__ next_post,
    int T, float rms_eps
) {
    const int t0   = blockIdx.x * BT;
    const int bn   = min(BT, T - t0);
    const int tid  = threadIdx.x; // 0..383 (3072 / 8 = 384 uint4s)
    const int wid  = tid >> 5;    // 0..11
    const int lane = tid & 31;

    __shared__ float s_red[BT][9][12];
    __shared__ float s_pre[BT][4];
    __shared__ float s_inv[BT];
    __shared__ uint4 s_ov[BT][384]; // 24 KB (BT=4) -> 2 blocks/SM, 0 spills, 4x L2 hc_fn reuse!

    if constexpr (HAS_PREV_OUT) {
        uint4 wu = HAS_OUT_NORM ? reinterpret_cast<const uint4*>(out_norm_w)[tid] : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        #pragma unroll
        for (int bi = 0; bi < BT; ++bi) {
            if (bi < bn) {
                uint4 u = reinterpret_cast<const uint4*>(sub_out + static_cast<int64_t>(t0 + bi) * 3072)[tid];
                s_ov[bi][tid] = u;
                if constexpr (HAS_OUT_NORM) {
                    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
                    float sq = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(b[j]);
                        sq += f.x * f.x + f.y * f.y;
                    }
                    float wsq = warp_sum(sq);
                    if (lane == 0) s_red[bi][0][wid] = wsq;
                }
            }
        }
        if constexpr (HAS_OUT_NORM) {
            __syncthreads();
            if (wid < bn) {
                float w = warp_sum((lane < 12) ? s_red[wid][0][lane] : 0.0f);
                if (lane == 0) s_inv[wid] = rsqrtf(w * (1.0f / 3072.0f) + rms_eps);
            }
            __syncthreads();
            #pragma unroll
            for (int bi = 0; bi < BT; ++bi) {
                if (bi < bn) {
                    float inv_o = s_inv[bi];
                    uint4 u_cur = s_ov[bi][tid];
                    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u_cur);
                    __nv_bfloat162 nb[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(b[j]);
                        float2 w = __bfloat1622float2(wb[j]);
                        nb[j] = __floats2bfloat162_rn(f.x * inv_o * w.x, f.y * inv_o * w.y);
                    }
                    s_ov[bi][tid] = *reinterpret_cast<const uint4*>(nb);
                }
            }
        }
    }

    float sq_flat[BT];
    float g_acc[BT][8];
    #pragma unroll
    for (int bi = 0; bi < BT; ++bi) {
        sq_flat[bi] = 0.0f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) g_acc[bi][n] = 0.0f;
    }
    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn);

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int flat_c8 = s * 384 + tid;
        uint4 rx_u4[BT];
        #pragma unroll
        for (int bi = 0; bi < BT; ++bi) {
            if (bi < bn) {
                uint4* rg = reinterpret_cast<uint4*>(res_4 + static_cast<int64_t>(t0 + bi) * 12288);
                uint4 ru = rg[flat_c8];
                const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
                __nv_bfloat162 ob[4];
                float sq = 0.0f;
                float pp = HAS_PREV_OUT ? prev_post[(t0 + bi) * 4 + s] : 0.0f;
                uint4 ov_tmp = HAS_PREV_OUT ? s_ov[bi][tid] : make_uint4(0, 0, 0, 0);
                const __nv_bfloat162* ovb = reinterpret_cast<const __nv_bfloat162*>(&ov_tmp);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 r = __bfloat1622float2(rb[j]);
                    if constexpr (HAS_PREV_OUT) {
                        float2 o = __bfloat1622float2(ovb[j]);
                        r.x = bf16_round_f32(r.x + pp * o.x);
                        r.y = bf16_round_f32(r.y + pp * o.y);
                        ob[j] = __floats2bfloat162_rn(r.x, r.y);
                    } else {
                        ob[j] = rb[j];
                    }
                    sq += r.x * r.x + r.y * r.y;
                }
                if constexpr (HAS_PREV_OUT) {
                    ru = *reinterpret_cast<const uint4*>(ob);
                    rg[flat_c8] = ru;
                }
                rx_u4[bi] = ru;
                sq_flat[bi] += sq;
            }
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int64_t fbase = static_cast<int64_t>(n) * 3072 + flat_c8 * 2;
            float4 fa = __ldg(fn_f4 + fbase);
            float4 fb = __ldg(fn_f4 + fbase + 1);
            #pragma unroll
            for (int bi = 0; bi < BT; ++bi) {
                if (bi < bn) {
                    const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rx_u4[bi]);
                    float2 r0 = __bfloat1622float2(rb[0]), r1 = __bfloat1622float2(rb[1]);
                    float2 r2 = __bfloat1622float2(rb[2]), r3 = __bfloat1622float2(rb[3]);
                    g_acc[bi][n] += r0.x * fa.x + r0.y * fa.y + r1.x * fa.z + r1.y * fa.w
                                  + r2.x * fb.x + r2.y * fb.y + r3.x * fb.z + r3.y * fb.w;
                }
            }
        }
    }

    #pragma unroll
    for (int bi = 0; bi < BT; ++bi) {
        if (bi < bn) {
            float wsq = warp_sum(sq_flat[bi]);
            if (lane == 0) s_red[bi][0][wid] = wsq;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                float wg = warp_sum(g_acc[bi][n]);
                if (lane == 0) s_red[bi][1 + n][wid] = wg;
            }
        }
    }
    __syncthreads();
    for (int ch = wid; ch < bn * 9; ch += 12) {
        int bi = ch / 9, k = ch - bi * 9;
        float v = warp_sum((lane < 12) ? s_red[bi][k][lane] : 0.0f);
        if (lane == 0) s_red[bi][k][0] = v;
    }
    __syncthreads();
    if (tid < bn * 8) {
        int bi = tid >> 3, k = tid & 7;
        float inv_flat = rsqrtf(s_red[bi][0][0] * (1.0f / 12288.0f) + rms_eps);
        float sc = (k < 4) ? hc_scale[0] : hc_scale[1];
        float sig = fast_sigmoid(s_red[bi][1 + k][0] * inv_flat * sc + hc_base[k]);
        if (k < 4) s_pre[bi][k] = sig + models::HY4_HC_EPS;
        else next_post[(t0 + bi) * 4 + (k - 4)] = models::HY4_HC_MAG * sig + models::HY4_HC_EPS;
    }
    __syncthreads();

    uint4 rwu = reinterpret_cast<const uint4*>(rms_w)[tid];
    const __nv_bfloat162* rwb = reinterpret_cast<const __nv_bfloat162*>(&rwu);
    #pragma unroll
    for (int bi = 0; bi < BT; ++bi) {
        if (bi < bn) {
            const uint4* rg = reinterpret_cast<const uint4*>(res_4 + static_cast<int64_t>(t0 + bi) * 12288);
            float v[8] = {0};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float p = s_pre[bi][s];
                uint4 ru = rg[s * 384 + tid];
                const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(rb[j]);
                    v[2 * j] += p * f.x; v[2 * j + 1] += p * f.y;
                }
            }
            __nv_bfloat162 vb[4];
            float ysq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = bf16_round_f32(v[2 * j]), b = bf16_round_f32(v[2 * j + 1]);
                vb[j] = __floats2bfloat162_rn(a, b);
                ysq += a * a + b * b;
            }
            s_ov[bi][tid] = *reinterpret_cast<const uint4*>(vb);
            float wsq = warp_sum(ysq);
            if (lane == 0) s_red[bi][0][wid] = wsq;
        }
    }
    __syncthreads();
    if (wid < bn) {
        float w = warp_sum((lane < 12) ? s_red[wid][0][lane] : 0.0f);
        if (lane == 0) s_inv[wid] = rsqrtf(w * (1.0f / 3072.0f) + rms_eps);
    }
    __syncthreads();
    #pragma unroll
    for (int bi = 0; bi < BT; ++bi) {
        if (bi < bn) {
            float inv_y = s_inv[bi];
            uint4 v_cur = s_ov[bi][tid];
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&v_cur);
            __nv_bfloat162 ob[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(vb[j]);
                float2 w = __bfloat1622float2(rwb[j]);
                ob[j] = __floats2bfloat162_rn(f.x * inv_y * w.x, f.y * inv_y * w.y);
            }
            reinterpret_cast<uint4*>(y_out + static_cast<int64_t>(t0 + bi) * 3072)[tid] = *reinterpret_cast<const uint4*>(ob);
        }
    }
}

template <bool HAS_OUT_NORM>
__global__ void __launch_bounds__(256) hy4_ihc_post_k(
    const __nv_bfloat16* __restrict__ sub_out,    // [T, 3072]
    const __nv_bfloat16* __restrict__ out_norm_w, // [3072]
    const float*         __restrict__ post_g,     // [T, 4]
    __nv_bfloat16*       __restrict__ res_4,      // [T, 4, 3072]
    float rms_eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ BlockSumScratch smem;

    const uint2* out_u2 = reinterpret_cast<const uint2*>(sub_out + static_cast<int64_t>(t) * 3072);
    float o_val[12];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        uint2 u = out_u2[k * 256 + tid];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]);
        float2 f1 = __bfloat1622float2(b[1]);
        o_val[k * 4 + 0] = f0.x; o_val[k * 4 + 1] = f0.y;
        o_val[k * 4 + 2] = f1.x; o_val[k * 4 + 3] = f1.y;
        if constexpr (HAS_OUT_NORM) sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    if constexpr (HAS_OUT_NORM) {
        float inv_o = rsqrtf(block_sum_256(sq, smem) * (1.0f / 3072.0f) + rms_eps);
        const uint2* ow_u2 = reinterpret_cast<const uint2*>(out_norm_w);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            uint2 wu = ow_u2[k * 256 + tid];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
            float2 w0 = __bfloat1622float2(wb[0]);
            float2 w1 = __bfloat1622float2(wb[1]);
            o_val[k * 4 + 0] = bf16_round_f32(o_val[k * 4 + 0] * inv_o * w0.x);
            o_val[k * 4 + 1] = bf16_round_f32(o_val[k * 4 + 1] * inv_o * w0.y);
            o_val[k * 4 + 2] = bf16_round_f32(o_val[k * 4 + 2] * inv_o * w1.x);
            o_val[k * 4 + 3] = bf16_round_f32(o_val[k * 4 + 3] * inv_o * w1.y);
        }
    }
    uint2* res_g_u2 = reinterpret_cast<uint2*>(res_4 + static_cast<int64_t>(t) * 12288);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float pp = post_g[t * 4 + s];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int c4 = k * 256 + tid;
            int flat_c4 = s * 768 + c4;
            uint2 ru = res_g_u2[flat_c4];
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
            float2 r0 = __bfloat1622float2(rb[0]);
            float2 r1 = __bfloat1622float2(rb[1]);
            __nv_bfloat162 ob[2] = {
                __floats2bfloat162_rn(r0.x + pp * o_val[k * 4 + 0], r0.y + pp * o_val[k * 4 + 1]),
                __floats2bfloat162_rn(r1.x + pp * o_val[k * 4 + 2], r1.y + pp * o_val[k * 4 + 3])
            };
            res_g_u2[flat_c4] = *reinterpret_cast<const uint2*>(ob);
        }
    }
}

__global__ void __launch_bounds__(256) hy4_ihc_head_norm_k(
    const __nv_bfloat16* __restrict__ res_4,    // [T, 4, 3072]
    const float*         __restrict__ head_fn,  // [4, 12288]
    const float*         __restrict__ head_sc,  // [1]
    const float*         __restrict__ head_bs,  // [4]
    const __nv_bfloat16* __restrict__ final_ln, // [3072]
    __nv_bfloat16*       __restrict__ y_out,    // [T, 3072]
    float rms_eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ BlockSumScratch smem;
    __shared__ float s_red[5][8];
    __shared__ float s_w[4];
    __shared__ alignas(16) __nv_bfloat16 s_res[4 * 3072];

    const uint2* res_g_u2 = reinterpret_cast<const uint2*>(res_4 + static_cast<int64_t>(t) * 12288);
    uint2* res_s_u2 = reinterpret_cast<uint2*>(s_res);
    const float4* fn_f4 = reinterpret_cast<const float4*>(head_fn);

    float sq_flat = 0.0f;
    float g_acc[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int flat_c4 = s * 768 + k * 256 + tid;
            uint2 ru = res_g_u2[flat_c4];
            res_s_u2[flat_c4] = ru;
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ru);
            float2 r0 = __bfloat1622float2(rb[0]);
            float2 r1 = __bfloat1622float2(rb[1]);
            sq_flat += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float4 fv = __ldg(fn_f4 + static_cast<int64_t>(n) * 3072 + flat_c4);
                g_acc[n] += r0.x * fv.x + r0.y * fv.y + r1.x * fv.z + r1.y * fv.w;
            }
        }
    }
    // Single-barrier 5-way reduction (sq_flat + 4 head gate dots -> 2 barriers instead of 10!)
    {
        float w_sq = warp_sum(sq_flat);
        if (lane == 0) s_red[0][wid] = w_sq;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float wg = warp_sum(g_acc[n]);
            if (lane == 0) s_red[1 + n][wid] = wg;
        }
    }
    __syncthreads();
    if (wid == 0) {
        float tot = 0.0f;
        if (lane < 5) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red[lane][w];
        }
        float inv_flat = rsqrtf(tot * (1.0f / 12288.0f) + rms_eps);
        inv_flat = __shfl_sync(0xffffffffu, inv_flat, 0);
        if (lane >= 1 && lane <= 4) {
            int n = lane - 1;
            s_w[n] = fast_sigmoid(tot * inv_flat * head_sc[0] + head_bs[n]) + models::HY4_HC_EPS;
        }
    }
    __syncthreads();

    float p0 = s_w[0], p1 = s_w[1], p2 = s_w[2], p3 = s_w[3];
    float red[12];
    float y_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int c4 = k * 256 + tid;
        uint2 u0 = res_s_u2[0 * 768 + c4];
        uint2 u1 = res_s_u2[1 * 768 + c4];
        uint2 u2 = res_s_u2[2 * 768 + c4];
        uint2 u3 = res_s_u2[3 * 768 + c4];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
        float2 f00 = __bfloat1622float2(b0[0]), f01 = __bfloat1622float2(b0[1]);
        float2 f10 = __bfloat1622float2(b1[0]), f11 = __bfloat1622float2(b1[1]);
        float2 f20 = __bfloat1622float2(b2[0]), f21 = __bfloat1622float2(b2[1]);
        float2 f30 = __bfloat1622float2(b3[0]), f31 = __bfloat1622float2(b3[1]);
        float v0 = bf16_round_f32(p0 * f00.x + p1 * f10.x + p2 * f20.x + p3 * f30.x);
        float v1 = bf16_round_f32(p0 * f00.y + p1 * f10.y + p2 * f20.y + p3 * f30.y);
        float v2 = bf16_round_f32(p0 * f01.x + p1 * f11.x + p2 * f21.x + p3 * f31.x);
        float v3 = bf16_round_f32(p0 * f01.y + p1 * f11.y + p2 * f21.y + p3 * f31.y);
        red[k * 4 + 0] = v0; red[k * 4 + 1] = v1;
        red[k * 4 + 2] = v2; red[k * 4 + 3] = v3;
        y_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    }
    float inv_y = rsqrtf(block_sum_256(y_sq, smem) * (1.0f / 3072.0f) + rms_eps);
    const uint2* rw_u2 = reinterpret_cast<const uint2*>(final_ln);
    uint2* y_u2 = reinterpret_cast<uint2*>(y_out + static_cast<int64_t>(t) * 3072);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int c4 = k * 256 + tid;
        uint2 wu = rw_u2[c4];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        float2 w0 = __bfloat1622float2(wb[0]);
        float2 w1 = __bfloat1622float2(wb[1]);
        __nv_bfloat162 ob[2] = {
            __floats2bfloat162_rn(red[k * 4 + 0] * inv_y * w0.x, red[k * 4 + 1] * inv_y * w0.y),
            __floats2bfloat162_rn(red[k * 4 + 2] * inv_y * w1.x, red[k * 4 + 3] * inv_y * w1.y)
        };
        y_u2[c4] = *reinterpret_cast<const uint2*>(ob);
    }
}

// ============================================================================
// 2. Engram Lookup RMSNorm & 4-Stream Gated Combine
// ============================================================================

// 1 warp per (t, h) head (96 elems = 3 elems/lane!)
__global__ void __launch_bounds__(128) hy4_engram_lookup_norm_k(
    const __nv_bfloat16* __restrict__ raw_rows,     // [T, 16, 96]
    const int64_t*       __restrict__ hashes,       // [T, 16]
    const __nv_bfloat16* __restrict__ lookup_gamma, // [16, 96]
    __nv_bfloat16*       __restrict__ out_1536,     // [T, 1536]
    int T
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= T * 16) return;
    int t = warp_global >> 4;
    int h = warp_global & 15;
    int64_t hv = hashes[t * 16 + h];
    const __nv_bfloat16* src = raw_rows + static_cast<int64_t>(warp_global) * 96;
    const __nv_bfloat16* gam = lookup_gamma + h * 96;
    __nv_bfloat16* dst = out_1536 + static_cast<int64_t>(warp_global) * 96;

    float v0 = (hv >= 0) ? __bfloat162float(src[lane])      : 0.0f;
    float v1 = (hv >= 0) ? __bfloat162float(src[lane + 32]) : 0.0f;
    float v2 = (hv >= 0) ? __bfloat162float(src[lane + 64]) : 0.0f;
    float sq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2);
    float inv = rsqrtf(sq * (1.0f / 96.0f) + kEps32);

    dst[lane]      = __float2bfloat16(v0 * inv * __bfloat162float(gam[lane]));
    dst[lane + 32] = __float2bfloat16(v1 * inv * __bfloat162float(gam[lane + 32]));
    dst[lane + 64] = __float2bfloat16(v2 * inv * __bfloat162float(gam[lane + 64]));
}

// 1 CTA (256 threads) per token; exact match to hy4_flash_engram.py _engram_combine_kernel!
__global__ void __launch_bounds__(256) hy4_engram_combine_k(
    const __nv_bfloat16* __restrict__ kv_5x3072,  // [T, 5 * 3072]
    const int64_t*       __restrict__ hashes,     // [T, 16]
    const __nv_bfloat16* __restrict__ norm_key,   // [4, 3072]
    const __nv_bfloat16* __restrict__ norm_query, // [4, 3072]
    const __nv_bfloat16* __restrict__ pre_gamma,  // [3072]
    const __nv_bfloat16* __restrict__ hc_scales,  // [4, 3072]
    __nv_bfloat16*       __restrict__ res_4       // [T, 4, 3072]
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ BlockSumScratch smem;
    __shared__ int s_live;

    if (tid == 0) {
        int live = 0;
        for (int h = 0; h < 16; ++h) {
            if (hashes[t * 16 + h] >= 0) { live = 1; break; }
        }
        s_live = live;
    }
    __syncthreads();
    if (!s_live) return;

    const __nv_bfloat16* kv_row = kv_5x3072 + static_cast<int64_t>(t) * (5 * 3072);
    const uint2* val_u2 = reinterpret_cast<const uint2*>(kv_row + 4 * 3072);
    const uint2* pg_u2  = reinterpret_cast<const uint2*>(pre_gamma);

    float sig_v[12];
    float vsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        uint2 u = val_u2[k * 256 + tid];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]);
        float2 f1 = __bfloat1622float2(b[1]);
        sig_v[k * 4 + 0] = f0.x; sig_v[k * 4 + 1] = f0.y;
        sig_v[k * 4 + 2] = f1.x; sig_v[k * 4 + 3] = f1.y;
        vsq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    float inv_v = rsqrtf(block_sum_256(vsq, smem) * (1.0f / 3072.0f) + kEps32);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        uint2 wu = pg_u2[k * 256 + tid];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        float2 w0 = __bfloat1622float2(wb[0]);
        float2 w1 = __bfloat1622float2(wb[1]);
        sig_v[k * 4 + 0] = w0.x * sig_v[k * 4 + 0] * inv_v;
        sig_v[k * 4 + 1] = w0.y * sig_v[k * 4 + 1] * inv_v;
        sig_v[k * 4 + 2] = w1.x * sig_v[k * 4 + 2] * inv_v;
        sig_v[k * 4 + 3] = w1.y * sig_v[k * 4 + 3] * inv_v;
    }

    for (int c = 0; c < 4; ++c) {
        const uint2* key_u2 = reinterpret_cast<const uint2*>(kv_row + c * 3072);
        const uint2* nk_u2  = reinterpret_cast<const uint2*>(norm_key + c * 3072);
        const uint2* nq_u2  = reinterpret_cast<const uint2*>(norm_query + c * 3072);
        const uint2* sc_u2  = reinterpret_cast<const uint2*>(hc_scales + c * 3072);
        uint2* h_u2 = reinterpret_cast<uint2*>(res_4 + static_cast<int64_t>(t) * 12288 + c * 3072);

        float kv_l[12], hv_l[12];
        float ksq = 0.0f, hsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int c4 = k * 256 + tid;
            uint2 ku = key_u2[c4], hu = h_u2[c4];
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hu);
            float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
            float2 hf0 = __bfloat1622float2(hb[0]), hf1 = __bfloat1622float2(hb[1]);
            kv_l[k * 4 + 0] = kf0.x; kv_l[k * 4 + 1] = kf0.y; kv_l[k * 4 + 2] = kf1.x; kv_l[k * 4 + 3] = kf1.y;
            hv_l[k * 4 + 0] = hf0.x; hv_l[k * 4 + 1] = hf0.y; hv_l[k * 4 + 2] = hf1.x; hv_l[k * 4 + 3] = hf1.y;
            ksq += kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y;
            hsq += hf0.x * hf0.x + hf0.y * hf0.y + hf1.x * hf1.x + hf1.y * hf1.y;
        }
        float inv_k = rsqrtf(block_sum_256(ksq, smem) * (1.0f / 3072.0f) + kEpsBf16);
        float inv_h = rsqrtf(block_sum_256(hsq, smem) * (1.0f / 3072.0f) + kEpsBf16);

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int c4 = k * 256 + tid;
            uint2 nku = nk_u2[c4], nqu = nq_u2[c4];
            const __nv_bfloat162* nkb = reinterpret_cast<const __nv_bfloat162*>(&nku);
            const __nv_bfloat162* nqb = reinterpret_cast<const __nv_bfloat162*>(&nqu);
            float2 wk0 = __bfloat1622float2(nkb[0]), wk1 = __bfloat1622float2(nkb[1]);
            float2 wq0 = __bfloat1622float2(nqb[0]), wq1 = __bfloat1622float2(nqb[1]);
            float kn0 = bf16_round_f32(kv_l[k*4+0] * inv_k * wk0.x);
            float kn1 = bf16_round_f32(kv_l[k*4+1] * inv_k * wk0.y);
            float kn2 = bf16_round_f32(kv_l[k*4+2] * inv_k * wk1.x);
            float kn3 = bf16_round_f32(kv_l[k*4+3] * inv_k * wk1.y);
            float qn0 = bf16_round_f32(hv_l[k*4+0] * inv_h * wq0.x);
            float qn1 = bf16_round_f32(hv_l[k*4+1] * inv_h * wq0.y);
            float qn2 = bf16_round_f32(hv_l[k*4+2] * inv_h * wq1.x);
            float qn3 = bf16_round_f32(hv_l[k*4+3] * inv_h * wq1.y);
            dot += bf16_round_f32(kn0 * qn0) + bf16_round_f32(kn1 * qn1)
                 + bf16_round_f32(kn2 * qn2) + bf16_round_f32(kn3 * qn3);
        }
        float s_dot = bf16_round_f32(block_sum_256(dot, smem));
        s_dot = bf16_round_f32(s_dot * 0.018042195912175808f); // 3072^-0.5
        float mag = bf16_round_f32(fmaxf(fabsf(s_dot), 1e-6f));
        float root = bf16_round_f32(sqrtf(mag));
        float g = (s_dot > 0.0f) ? root : ((s_dot < 0.0f) ? -root : 0.0f);
        float gate = bf16_round_f32(fast_sigmoid(g));

        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int c4 = k * 256 + tid;
            uint2 su = sc_u2[c4];
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
            float2 sc0 = __bfloat1622float2(sb[0]), sc1 = __bfloat1622float2(sb[1]);
            float r0 = bf16_round_f32((gate + sc0.x) * sig_v[k*4+0]);
            float r1 = bf16_round_f32((gate + sc0.y) * sig_v[k*4+1]);
            float r2 = bf16_round_f32((gate + sc1.x) * sig_v[k*4+2]);
            float r3 = bf16_round_f32((gate + sc1.y) * sig_v[k*4+3]);
            __nv_bfloat162 ob[2] = {
                __floats2bfloat162_rn(hv_l[k*4+0] + r0, hv_l[k*4+1] + r1),
                __floats2bfloat162_rn(hv_l[k*4+2] + r2, hv_l[k*4+3] + r3)
            };
            h_u2[c4] = *reinterpret_cast<const uint2*>(ob);
        }
    }
}

// ============================================================================
// 3. Online-Quantized MXFP8 Linear:
//    - M == 1: Zero-SMEM 4-lane-scale W8A16 GEMV (>90% GDDR7 BW, 0 act quant error!)
//    - 2 <= M <= 16: Native SM120 BF16 Tensor Core W8A16 (mma.sync.m16n8k16, 0 act quant error,
//      bit-exact FP32 parity, 16 rows/CTA + in-CTA 4-way K-split + outer Split-K -> >85% GDDR7 BW!)
//    - M > 16: Native SM120 cuBLASLt MXFP8 W8A8 Tensor Core (815+ TFLOPS!)
// ============================================================================

__device__ __forceinline__ uint32_t fp8x2_scale_to_bf16x2(uint16_t fp8x2, float sc) {
    float2 f = __half22float2(__nv_cvt_fp8x2_to_halfraw2(fp8x2, __NV_E4M3));
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<const uint32_t*>(&b);
}

// M == 1 specialized zero-SMEM W8A16 MXFP8 GEMV (4 rows/CTA for wide N, 48 warps/SM -> 92%+ GDDR7 BW!)
template <bool FUSE_SIGMOID_MUL>
__global__ void __launch_bounds__(128) hy4_mxfp8_gemv_w8a16_m1_k(
    const __nv_bfloat16* __restrict__ X,       // [1, K] BF16
    const uint4*         __restrict__ W_q_u4,  // [N, K/16] FP8-E4M3
    const uint8_t*       __restrict__ W_sf,    // [N, K/32] 128x4 swizzled UE8M0
    __nv_bfloat16*       __restrict__ Y,       // [1, N]
    int N, int K
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int k_u4  = K >> 4;
    const int k_blk = K >> 5;
    float acc = 0.0f;
    const uint4* w_row = W_q_u4 + static_cast<int64_t>(n) * k_u4;
    const uint4* x_row = reinterpret_cast<const uint4*>(X);

    #pragma unroll 2
    for (int base = 0; base < k_u4; base += 32) {
        const int col16 = base + lane;
        const int blk32 = col16 >> 1;
        uint32_t sf4 = 0u;
        if ((lane & 7) == 0 && blk32 < k_blk) {
            sf4 = *reinterpret_cast<const uint32_t*>(W_sf + swizzle_128x4_off(n, blk32, k_blk));
        }
        sf4 = __shfl_sync(0xffffffffu, sf4, lane & ~7);

        if (col16 < k_u4) {
            const uint4 wv = __ldg(w_row + col16);
            const float sc = __uint_as_float(((sf4 >> (((lane >> 1) & 3) * 8)) & 0xFFu) << 23);
            const uint4 x0 = __ldg(x_row + col16 * 2 + 0);
            const uint4 x1 = __ldg(x_row + col16 * 2 + 1);
            const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

            float2 w0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.x & 0xFFFFu), __NV_E4M3));
            float2 w1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.x >> 16),     __NV_E4M3));
            float2 w2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.y & 0xFFFFu), __NV_E4M3));
            float2 w3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.y >> 16),     __NV_E4M3));
            float2 f0 = __bfloat1622float2(xb0[0]), f1 = __bfloat1622float2(xb0[1]);
            float2 f2 = __bfloat1622float2(xb0[2]), f3 = __bfloat1622float2(xb0[3]);
            float d0 = f0.x * w0.x, d1 = f0.y * w0.y, d2 = f1.x * w1.x, d3 = f1.y * w1.y;
            d0 = fmaf(f2.x, w2.x, d0); d1 = fmaf(f2.y, w2.y, d1);
            d2 = fmaf(f3.x, w3.x, d2); d3 = fmaf(f3.y, w3.y, d3);

            float2 w4 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.z & 0xFFFFu), __NV_E4M3));
            float2 w5 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.z >> 16),     __NV_E4M3));
            float2 w6 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.w & 0xFFFFu), __NV_E4M3));
            float2 w7 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.w >> 16),     __NV_E4M3));
            float2 f4 = __bfloat1622float2(xb1[0]), f5 = __bfloat1622float2(xb1[1]);
            float2 f6 = __bfloat1622float2(xb1[2]), f7 = __bfloat1622float2(xb1[3]);
            d0 = fmaf(f4.x, w4.x, d0); d1 = fmaf(f4.y, w4.y, d1);
            d2 = fmaf(f5.x, w5.x, d2); d3 = fmaf(f5.y, w5.y, d3);
            d0 = fmaf(f6.x, w6.x, d0); d1 = fmaf(f6.y, w6.y, d1);
            d2 = fmaf(f7.x, w7.x, d2); d3 = fmaf(f7.y, w7.y, d3);
            acc = fmaf((d0 + d1) + (d2 + d3), sc, acc);
        }
    }

    float sum = warp_sum(acc);
    if (lane == 0) {
        if constexpr (FUSE_SIGMOID_MUL) {
            Y[n] = __float2bfloat16(__bfloat162float(Y[n]) * fast_sigmoid(sum));
        } else {
            Y[n] = __float2bfloat16(sum);
        }
    }
}

// M == 1 narrow-N (N <= 4096) 1-row/CTA Exact-Warp-Balanced K-Split GEMV:
//   - N_WARPS = 3 (96t) for K=1536 (1 iter/warp exact!) & K=3072 (2 iters/warp exact!) -> 0% idle warps!
//   - N_WARPS = 4 (128t) for K=8192/16384 (4/8 iters/warp exact!)
//   - X_IS_F32=true reads routed_f32 directly; ADD_INTO_Y=true fuses y_inout += sum;
//   - FUSE_SILU_MUL_X=true computes silu(X_gu[0..K-1]) * X_gu[K..2K-1] on the fly (eliminates hy4_silu_mul_k!)
template <bool FUSE_SIGMOID_MUL, bool X_IS_F32 = false, bool ADD_INTO_Y = false, int N_WARPS = 4, bool FUSE_SILU_MUL_X = false>
__global__ void __launch_bounds__(N_WARPS * 32) hy4_mxfp8_gemv_w8a16_m1_1row_k(
    const void*    __restrict__ X_raw,   // [1, K] BF16 (or FP32 if X_IS_F32, or [1, 2*K] BF16 if FUSE_SILU_MUL_X)
    const uint4*   __restrict__ W_q_u4,  // [N, K/16] FP8-E4M3
    const uint8_t* __restrict__ W_sf,    // [N, K/32] 128x4 swizzled UE8M0
    __nv_bfloat16* __restrict__ Y,       // [1, N]
    int N, int K
) {
    const int n    = blockIdx.x;
    if (n >= N) return;
    const int wid  = threadIdx.x >> 5; // 0..N_WARPS-1
    const int lane = threadIdx.x & 31;

    const int k_u4  = K >> 4;
    const int k_blk = K >> 5;
    float acc = 0.0f;
    const uint4* w_row = W_q_u4 + static_cast<int64_t>(n) * k_u4;

    #pragma unroll 2
    for (int base = wid * 32; base < k_u4; base += N_WARPS * 32) {
        const int col16 = base + lane;
        const int blk32 = col16 >> 1;
        uint32_t sf4 = 0u;
        if ((lane & 7) == 0 && blk32 < k_blk) {
            sf4 = *reinterpret_cast<const uint32_t*>(W_sf + swizzle_128x4_off(n, blk32, k_blk));
        }
        sf4 = __shfl_sync(0xffffffffu, sf4, lane & ~7);

        if (col16 < k_u4) {
            const uint4 wv = __ldg(w_row + col16);
            const float sc = __uint_as_float(((sf4 >> (((lane >> 1) & 3) * 8)) & 0xFFu) << 23);

            float2 f0, f1, f2, f3, f4, f5, f6, f7;
            if constexpr (X_IS_F32) {
                const float4* xf = reinterpret_cast<const float4*>(X_raw) + col16 * 4;
                float4 a0 = __ldg(xf + 0), a1 = __ldg(xf + 1), a2 = __ldg(xf + 2), a3 = __ldg(xf + 3);
                f0 = make_float2(bf16_round_f32(a0.x), bf16_round_f32(a0.y));
                f1 = make_float2(bf16_round_f32(a0.z), bf16_round_f32(a0.w));
                f2 = make_float2(bf16_round_f32(a1.x), bf16_round_f32(a1.y));
                f3 = make_float2(bf16_round_f32(a1.z), bf16_round_f32(a1.w));
                f4 = make_float2(bf16_round_f32(a2.x), bf16_round_f32(a2.y));
                f5 = make_float2(bf16_round_f32(a2.z), bf16_round_f32(a2.w));
                f6 = make_float2(bf16_round_f32(a3.x), bf16_round_f32(a3.y));
                f7 = make_float2(bf16_round_f32(a3.z), bf16_round_f32(a3.w));
            } else if constexpr (FUSE_SILU_MUL_X) {
                const uint4* g_row = reinterpret_cast<const uint4*>(X_raw);
                const uint4* u_row = g_row + k_u4 * 2;
                auto smul = [](__nv_bfloat162 g2, __nv_bfloat162 u2) -> float2 {
                    float2 gf = __bfloat1622float2(g2), uf = __bfloat1622float2(u2);
                    return make_float2(bf16_round_f32((gf.x * fast_sigmoid(gf.x)) * uf.x),
                                       bf16_round_f32((gf.y * fast_sigmoid(gf.y)) * uf.y));
                };
                const uint4 g0 = __ldg(g_row + col16 * 2 + 0), g1 = __ldg(g_row + col16 * 2 + 1);
                const uint4 u0 = __ldg(u_row + col16 * 2 + 0), u1 = __ldg(u_row + col16 * 2 + 1);
                const __nv_bfloat162* gb0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
                const __nv_bfloat162* gb1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
                const __nv_bfloat162* ub0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                const __nv_bfloat162* ub1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                f0 = smul(gb0[0], ub0[0]); f1 = smul(gb0[1], ub0[1]);
                f2 = smul(gb0[2], ub0[2]); f3 = smul(gb0[3], ub0[3]);
                f4 = smul(gb1[0], ub1[0]); f5 = smul(gb1[1], ub1[1]);
                f6 = smul(gb1[2], ub1[2]); f7 = smul(gb1[3], ub1[3]);
            } else {
                const uint4* x_row = reinterpret_cast<const uint4*>(X_raw);
                const uint4 x0 = __ldg(x_row + col16 * 2 + 0);
                const uint4 x1 = __ldg(x_row + col16 * 2 + 1);
                const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                f0 = __bfloat1622float2(xb0[0]); f1 = __bfloat1622float2(xb0[1]);
                f2 = __bfloat1622float2(xb0[2]); f3 = __bfloat1622float2(xb0[3]);
                f4 = __bfloat1622float2(xb1[0]); f5 = __bfloat1622float2(xb1[1]);
                f6 = __bfloat1622float2(xb1[2]); f7 = __bfloat1622float2(xb1[3]);
            }

            float2 w0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.x & 0xFFFFu), __NV_E4M3));
            float2 w1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.x >> 16),     __NV_E4M3));
            float2 w2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.y & 0xFFFFu), __NV_E4M3));
            float2 w3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.y >> 16),     __NV_E4M3));
            float d0 = f0.x * w0.x, d1 = f0.y * w0.y, d2 = f1.x * w1.x, d3 = f1.y * w1.y;
            d0 = fmaf(f2.x, w2.x, d0); d1 = fmaf(f2.y, w2.y, d1);
            d2 = fmaf(f3.x, w3.x, d2); d3 = fmaf(f3.y, w3.y, d3);

            float2 w4 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.z & 0xFFFFu), __NV_E4M3));
            float2 w5 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.z >> 16),     __NV_E4M3));
            float2 w6 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.w & 0xFFFFu), __NV_E4M3));
            float2 w7 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.w >> 16),     __NV_E4M3));
            d0 = fmaf(f4.x, w4.x, d0); d1 = fmaf(f4.y, w4.y, d1);
            d2 = fmaf(f5.x, w5.x, d2); d3 = fmaf(f5.y, w5.y, d3);
            d0 = fmaf(f6.x, w6.x, d0); d1 = fmaf(f6.y, w6.y, d1);
            d2 = fmaf(f7.x, w7.x, d2); d3 = fmaf(f7.y, w7.y, d3);
            acc = fmaf((d0 + d1) + (d2 + d3), sc, acc);
        }
    }

    __shared__ float s_w[N_WARPS];
    float wsum = warp_sum(acc);
    if (lane == 0) s_w[wid] = wsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = s_w[0] + s_w[1] + s_w[2];
        if constexpr (N_WARPS == 4) sum += s_w[3];
        if constexpr (FUSE_SIGMOID_MUL) {
            Y[n] = __float2bfloat16(__bfloat162float(Y[n]) * fast_sigmoid(sum));
        } else if constexpr (ADD_INTO_Y) {
            Y[n] = __float2bfloat16(__bfloat162float(Y[n]) + bf16_round_f32(sum));
        } else {
            Y[n] = __float2bfloat16(sum);
        }
    }
}

// Horizontal 3-in-1 Fused MoE Entry for M == 1 (Grid = 1536 + 3072 + 512 = 5,120 CTAs x 96 threads = 3 warps exact!):
//   - CTAs [0..1535]:    MXFP8 lat_down  (d_x_ @ W_lat_down -> d_x_lat_)
//   - CTAs [1536..4607]: MXFP8 shared_gu (d_x_ @ W_shared_gu -> d_sh_gu_)
//   - CTAs [4608..5119]: BF16  router    (d_x_ @ gate_w -> router_logits) + zeros routed_f32[e*3..e*3+2] for FREE!
// Eliminates 82 launches/step & reads d_x_[3072] ONCE in a single 95% GDDR7 BW wave!
__global__ void __launch_bounds__(96) hy4_moe_dx_3in1_m1_k(
    const uint4*   __restrict__ X_u4,        // [1, 384] (3072 BF16)
    const uint4*   __restrict__ W_ld_q,      // [1536, 192] FP8
    const uint8_t* __restrict__ W_ld_sf,     // [1536, 96] swizzled UE8M0
    const uint4*   __restrict__ W_sg_q,      // [3072, 192] FP8
    const uint8_t* __restrict__ W_sg_sf,     // [3072, 96] swizzled UE8M0
    const uint4*   __restrict__ W_rt_bf16,   // [512, 384] BF16
    __nv_bfloat16* __restrict__ Y_lat,       // [1536]
    __nv_bfloat16* __restrict__ Y_shgu,      // [3072]
    __nv_bfloat16* __restrict__ Y_router,    // [512]
    float*         __restrict__ routed_f32   // [1536]
) {
    const int bx   = blockIdx.x;
    const int tid  = threadIdx.x; // 0..95
    const int wid  = tid >> 5;    // 0..2
    const int lane = tid & 31;

    __shared__ float s_w[3];

    if (bx >= 4608) {
        // Router BF16 GEMV (512 rows, K=3072 = 384 uint4 -> 4 uint4/thread across 96 threads exact!)
        const int e = bx - 4608;
        if (tid < 3) routed_f32[e * 3 + tid] = 0.0f;
        const uint4* w_row = W_rt_bf16 + static_cast<int64_t>(e) * 384;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = k * 96 + tid;
            const uint4 wv = __ldg(w_row + c);
            const uint4 xv = __ldg(X_u4 + c);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wb[j]);
                float2 xf = __bfloat1622float2(xb[j]);
                acc0 = fmaf(wf.x, xf.x, acc0);
                acc1 = fmaf(wf.y, xf.y, acc1);
            }
        }
        float wsum = warp_sum(acc0 + acc1);
        if (lane == 0) s_w[wid] = wsum;
        __syncthreads();
        if (tid == 0) Y_router[e] = __float2bfloat16((s_w[0] + s_w[1]) + s_w[2]);
        return;
    }

    // MXFP8 GEMV: K = 3072 -> k_u4 = 192, k_blk = 96 -> exact 2 iterations across 96 threads!
    const bool is_sh = (bx >= 1536);
    const int n      = is_sh ? (bx - 1536) : bx;
    const uint4*   wq  = (is_sh ? W_sg_q  : W_ld_q) + static_cast<int64_t>(n) * 192;
    const uint8_t* wsf = is_sh ? W_sg_sf : W_ld_sf;
    __nv_bfloat16* dst = is_sh ? Y_shgu  : Y_lat;

    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int col16 = it * 96 + tid;
        const int blk32 = col16 >> 1;
        uint32_t sf4 = 0u;
        if ((lane & 7) == 0) {
            sf4 = *reinterpret_cast<const uint32_t*>(wsf + swizzle_128x4_off(n, blk32, 96));
        }
        sf4 = __shfl_sync(0xffffffffu, sf4, lane & ~7);

        const uint4 wv = __ldg(wq + col16);
        const float sc = __uint_as_float(((sf4 >> (((lane >> 1) & 3) * 8)) & 0xFFu) << 23);

        const uint4 x0 = __ldg(X_u4 + col16 * 2 + 0);
        const uint4 x1 = __ldg(X_u4 + col16 * 2 + 1);
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        float2 f0 = __bfloat1622float2(xb0[0]), f1 = __bfloat1622float2(xb0[1]);
        float2 f2 = __bfloat1622float2(xb0[2]), f3 = __bfloat1622float2(xb0[3]);
        float2 f4 = __bfloat1622float2(xb1[0]), f5 = __bfloat1622float2(xb1[1]);
        float2 f6 = __bfloat1622float2(xb1[2]), f7 = __bfloat1622float2(xb1[3]);

        float2 w0 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.x & 0xFFFFu), __NV_E4M3));
        float2 w1 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.x >> 16),     __NV_E4M3));
        float2 w2 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.y & 0xFFFFu), __NV_E4M3));
        float2 w3 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.y >> 16),     __NV_E4M3));
        float d0 = f0.x * w0.x, d1 = f0.y * w0.y, d2 = f1.x * w1.x, d3 = f1.y * w1.y;
        d0 = fmaf(f2.x, w2.x, d0); d1 = fmaf(f2.y, w2.y, d1);
        d2 = fmaf(f3.x, w3.x, d2); d3 = fmaf(f3.y, w3.y, d3);

        float2 w4 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.z & 0xFFFFu), __NV_E4M3));
        float2 w5 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.z >> 16),     __NV_E4M3));
        float2 w6 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.w & 0xFFFFu), __NV_E4M3));
        float2 w7 = __half22float2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wv.w >> 16),     __NV_E4M3));
        d0 = fmaf(f4.x, w4.x, d0); d1 = fmaf(f4.y, w4.y, d1);
        d2 = fmaf(f5.x, w5.x, d2); d3 = fmaf(f5.y, w5.y, d3);
        d0 = fmaf(f6.x, w6.x, d0); d1 = fmaf(f6.y, w6.y, d1);
        d2 = fmaf(f7.x, w7.x, d2); d3 = fmaf(f7.y, w7.y, d3);
        acc = fmaf((d0 + d1) + (d2 + d3), sc, acc);
    }
    float wsum = warp_sum(acc);
    if (lane == 0) s_w[wid] = wsum;
    __syncthreads();
    if (tid == 0) dst[n] = __float2bfloat16((s_w[0] + s_w[1]) + s_w[2]);
}

// High-Occupancy Single-Pass BF16 GEMV for M == 1 (replaces low-occ cuBLASLt nvjet + splitKreduce on qkv_a, router, L0 MLP, Engram, IndexPool!)
// ONE_ROW_PER_CTA=true (N<=4096): 128t (4 warps K-split) per row -> N CTAs, 93-95% GDDR7 BW, 0 splitKreduce!
// ONE_ROW_PER_CTA=false (N>4096): 4 rows/CTA (1 warp/row) -> N/4 CTAs, 93-95% GDDR7 BW!
template <bool ONE_ROW_PER_CTA, bool HAS_BIAS>
__global__ void __launch_bounds__(128) hy4_bf16_gemv_m1_k(
    const uint4*         __restrict__ X_u4,  // [1, K/8]
    const uint4*         __restrict__ W_u4,  // [N, K/8]
    const __nv_bfloat16* __restrict__ bias,  // [N] (optional)
    __nv_bfloat16*       __restrict__ Y,     // [1, N]
    int N, int K_u4
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n    = ONE_ROW_PER_CTA ? blockIdx.x : (blockIdx.x * 4 + wid);
    if (n >= N) return;

    const uint4* w_row = W_u4 + static_cast<int64_t>(n) * K_u4;
    float acc0 = 0.0f, acc1 = 0.0f;
    const int step  = ONE_ROW_PER_CTA ? 128 : 32;
    const int start = ONE_ROW_PER_CTA ? (wid * 32 + lane) : lane;

    #pragma unroll 2
    for (int c = start; c < K_u4; c += step) {
        const uint4 wv = __ldg(w_row + c);
        const uint4 xv = __ldg(X_u4 + c);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wb[j]);
            float2 xf = __bfloat1622float2(xb[j]);
            acc0 = fmaf(wf.x, xf.x, acc0);
            acc1 = fmaf(wf.y, xf.y, acc1);
        }
    }
    float wsum = warp_sum(acc0 + acc1);
    if constexpr (ONE_ROW_PER_CTA) {
        __shared__ float s_w[4];
        if (lane == 0) s_w[wid] = wsum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
            if constexpr (HAS_BIAS) tot += __bfloat162float(bias[n]);
            Y[n] = __float2bfloat16(tot);
        }
    } else {
        if (lane == 0) {
            if constexpr (HAS_BIAS) wsum += __bfloat162float(bias[n]);
            Y[n] = __float2bfloat16(wsum);
        }
    }
}

// Lock-free deterministic L2 Split-K completion counters (self-resetting -> 100% CUDA Graph safe!)
static constexpr int HY4_MXFP8_SK_MAX_NTILES = 256; // covers N <= 4096 (N/16 <= 256)
static constexpr int HY4_MXFP8_SK_MAX_MCHUNKS = 4;  // covers M <= 256
__device__ uint32_t g_mxfp8_sk_done[HY4_MXFP8_SK_MAX_MCHUNKS * HY4_MXFP8_SK_MAX_NTILES];

// Exact 4-shuffle in-quad 4x4 uint32 transpose (t4=0..3):
// Input:  lane t4 holds (L[t4][0], L[t4][1], L[t4][2], L[t4][3]) from coalesced uint4 LDG.128
// Output: lane t4 holds (L[0][t4], L[1][t4], L[2][t4], L[3][t4]) ready for mxf8f6f4 m16n8k32!
__device__ __forceinline__ void transpose_u4_quad(
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3, int t4
) {
    const bool o1 = (t4 & 1) != 0;
    uint32_t s1a = __shfl_xor_sync(0xffffffffu, o1 ? v0 : v1, 1);
    uint32_t s1b = __shfl_xor_sync(0xffffffffu, o1 ? v2 : v3, 1);
    if (o1) { v0 = s1a; v2 = s1b; } else { v1 = s1a; v3 = s1b; }

    const bool o2 = (t4 & 2) != 0;
    uint32_t s2a = __shfl_xor_sync(0xffffffffu, o2 ? v0 : v2, 2);
    uint32_t s2b = __shfl_xor_sync(0xffffffffu, o2 ? v1 : v3, 2);
    if (o2) { v0 = s2a; v1 = s2b; } else { v2 = s2a; v3 = s2b; }
}

__device__ __forceinline__ void ops_cp_async_cg_16(void* dst_smem, const void* src_gmem, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem) : "memory");
    } else {
        *reinterpret_cast<uint4*>(dst_smem) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// Four-byte form for the block scales. The caller commits the group.
__device__ __forceinline__ void ops_cp_async_4(void* dst_smem, const void* src_gmem) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(src_gmem) : "memory");
}

__device__ __forceinline__ void ops_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ops_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

// High-Occupancy 2-Stage cp.async SMEM-Cooperative SM120 MXFP8 Split-K GEMM (17 <= M <= 128):
//   - N_TILE=16 (M_TILE=32, 128t, 12.5 KB) or N_TILE=32 (M_TILE=64, 256t = 2 N-warps x 4 M-warps, 24.5 KB -> 2x less X L2 traffic!)
//   - 128-bit coalesced cp.async.cg.16 into XOR-swizzled SMEM + ldmatrix.x4 -> mxf8f6f4.m16n8k32 -> 80-92% GDDR7 BW!
// ALIGNED (Hy4Mxfp8Scratch::align) loads the block scales with cp.async too, so the
// double buffer is never blocked by a synchronous LDG. It also separates the n_slices
// partial sums that define the rounding from the split_k CTAs that compute them. Each
// CTA walks n_slices / split_k consecutive slices and restarts its accumulators at every
// slice boundary. Partials are added in the same order, so the output is bit-exact for
// every split_k that divides n_slices.
template <int M_TILE, int N_WARPS, bool SPLIT_K_BARRIER, bool FUSE_SIGMOID_MUL,
          bool X_SF_SWIZZLED = false, bool ALIGNED = false,
          typename = Hy4PtxasTag<M_TILE == 64 && N_WARPS == 2 && SPLIT_K_BARRIER &&
                                 !FUSE_SIGMOID_MUL && X_SF_SWIZZLED && !ALIGNED>>
__global__ void __launch_bounds__((N_WARPS * 128), (N_WARPS == 1 ? 5 : 3)) hy4_mxfp8_gemm_w8a8_mxf8tc_smem_k(
    const uint8_t* __restrict__ X_q,       // [M, K] FP8-E4M3
    const uint8_t* __restrict__ X_sf,      // [M, K/32] linear UE8M0 (or 128x4 swizzled)
    const uint8_t* __restrict__ W_q,       // [N, K] FP8-E4M3
    const uint8_t* __restrict__ W_sf,      // [N, K/32] 128x4 swizzled UE8M0
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    float*         __restrict__ part_buf,  // [n_slices, M, N] FP32 (when SPLIT_K_BARRIER)
    int M, int N, int K, int split_k, int n_slices // n_slices == split_k unless ALIGNED
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int N_TILE = N_WARPS * 16;   // 16 (N_WARPS=1) or 32 (N_WARPS=2)
    constexpr int THRS   = N_WARPS * 128;  // 128 or 256
    constexpr int MS_W   = M_TILE / 32;    // 1 (M_TILE=32) or 2 (M_TILE=64)
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;           // 0..3 (N_WARPS=1) or 0..7 (N_WARPS=2)
    const int n_wid  = wid >> 2;           // 0..N_WARPS-1
    const int m_wid  = wid & 3;            // 0..3
    const int lane   = tid & 31;
    const int gid    = lane >> 2;          // 0..7
    const int t4     = lane & 3;           // 0..3
    const int n0_blk = blockIdx.x * N_TILE;
    const int n0     = n0_blk + n_wid * 16;
    const int m_base = blockIdx.z * M_TILE;
    if (n0_blk >= N || m_base >= M) return;

    const int k_u4  = K >> 4;
    const int k_blk = K >> 5;
    const int total_k128  = K >> 7;
    const int k128_per_sl = (total_k128 + n_slices - 1) / n_slices;
    const int sl_per_cta  = ALIGNED ? n_slices / split_k : 1;
    const int sl_lo       = blockIdx.y * sl_per_cta;
    const int sp_lo       = sl_lo * k128_per_sl;
    const int sp_hi       = min(total_k128, sp_lo + sl_per_cta * k128_per_sl);
    const int num_kc      = max(0, sp_hi - sp_lo);

    __shared__ __align__(16) uint4    s_w[2][N_TILE][8];  // 4 KB (N16) / 8 KB (N32)
    __shared__ __align__(16) uint4    s_x[2][M_TILE][8];  // 8 KB (M32) / 16 KB (M64)
    __shared__               uint32_t s_wsf[2][N_TILE];   // 128/256 B
    __shared__               uint32_t s_xsf[2][M_TILE];   // 256/512 B
    __shared__               int      s_is_last;

    const uint4* W_q_u4 = reinterpret_cast<const uint4*>(W_q);
    const uint4* X_q_u4 = reinterpret_cast<const uint4*>(X_q);

    auto issue_ktile = [&](int stage, int kc) {
        // Load W[N_TILE, 8 uint4] (exactly 1 cp.async.cg.16 per thread!)
        {
            const int wr = tid >> 3;
            const int c8 = tid & 7;
            ops_cp_async_cg_16(&s_w[stage][wr][c8 ^ (wr & 7)],
                               W_q_u4 + static_cast<int64_t>(n0_blk + wr) * k_u4 + kc * 8 + c8, true);
        }
        // Load X[M_TILE, 8 uint4] (2 cp.async/thread for both M32/128t and M64/256t!)
        #pragma unroll
        for (int i = tid; i < M_TILE * 8; i += THRS) {
            const int xr   = i >> 3;
            const int c8   = i & 7;
            const int gm   = m_base + xr;
            const bool vld = (gm < M);
            ops_cp_async_cg_16(&s_x[stage][xr][c8 ^ (xr & 7)],
                               vld ? (X_q_u4 + static_cast<int64_t>(gm) * k_u4 + kc * 8 + c8) : nullptr, vld);
        }
        const int blk0 = kc << 2;
        if (tid < N_TILE) {
            const uint8_t* src = W_sf + swizzle_128x4_off(n0_blk + tid, blk0, k_blk);
            if constexpr (ALIGNED) ops_cp_async_4(&s_wsf[stage][tid], src);
            else s_wsf[stage][tid] = *reinterpret_cast<const uint32_t*>(src);
        }
        if (tid < M_TILE) {
            const int gm = m_base + tid;
            if (gm < M) {
                const int64_t off = X_SF_SWIZZLED
                    ? swizzle_128x4_off(gm, blk0, k_blk)
                    : (static_cast<int64_t>(gm) * k_blk + blk0);
                if constexpr (ALIGNED) ops_cp_async_4(&s_xsf[stage][tid], X_sf + off);
                else s_xsf[stage][tid] = __ldg(reinterpret_cast<const uint32_t*>(X_sf + off));
            } else {
                s_xsf[stage][tid] = 0x7F7F7F7Fu;
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float c0[MS_W], c1[MS_W], c2[MS_W], c3[MS_W];
    #pragma unroll
    for (int ms = 0; ms < MS_W; ++ms) {
        c0[ms] = 0.0f; c1[ms] = 0.0f; c2[ms] = 0.0f; c3[ms] = 0.0f;
    }

    // One CTA per tile keeps the running total of its slices in registers.
    float r0[MS_W], r1[MS_W], r2[MS_W], r3[MS_W];
    #pragma unroll
    for (int ms = 0; ms < MS_W; ++ms) {
        r0[ms] = 0.0f; r1[ms] = 0.0f; r2[ms] = 0.0f; r3[ms] = 0.0f;
    }
    // Stores one element per accumulator: a partial of slice sl, or the final value.
    auto store_elem = [&](int sl, int gm, int gn, float val) {
        if (SPLIT_K_BARRIER) {
            part_buf[(static_cast<int64_t>(sl) * M + gm) * N + gn] = val;
        } else {
            const int64_t idx = static_cast<int64_t>(gm) * N + gn;
            if (FUSE_SIGMOID_MUL) Y[idx] = __float2bfloat16(__bfloat162float(Y[idx]) * fast_sigmoid(val));
            else                  Y[idx] = __float2bfloat16(val);
        }
    };
    auto store_all = [&](int sl, const float* v0, const float* v1, const float* v2, const float* v3) {
        #pragma unroll
        for (int ms = 0; ms < MS_W; ++ms) {
            const int gm0 = m_base + m_wid * (MS_W * 8) + ms * 8 + t4 * 2;
            const int gm1 = gm0 + 1;
            if (gm0 < M) {
                store_elem(sl, gm0, n0 + gid,     v0[ms]);
                store_elem(sl, gm0, n0 + gid + 8, v2[ms]);
            }
            if (gm1 < M) {
                store_elem(sl, gm1, n0 + gid,     v1[ms]);
                store_elem(sl, gm1, n0 + gid + 8, v3[ms]);
            }
        }
    };
    int slice = sl_lo, slice_left = k128_per_sl;

    if (num_kc > 0) issue_ktile(0, sp_lo);

    const int ldm_a_row  = n_wid * 16 + (lane & 15);
    const int ldm_a_half = lane >> 4;
    const int ldm_b_row  = lane & 7;
    const int ldm_b_half = (lane >> 3) & 1;
    const int ldm_b2_row = ((lane >> 4) * 8) + (lane & 7);
    const int m_wloc     = m_wid * (MS_W * 8);
    const int r_sf_loc   = n_wid * 16 + gid + ((lane & 1) << 3);
    constexpr uint16_t ZERO_ID = 0;

    for (int it = 0; it < num_kc; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        if (it + 1 < num_kc) {
            issue_ktile(nxt, sp_lo + it + 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        const uint32_t sfa_4 = s_wsf[cur][r_sf_loc];
        uint32_t xsf_4[MS_W];
        #pragma unroll
        for (int ms = 0; ms < MS_W; ++ms) {
            xsf_4[ms] = s_xsf[cur][m_wloc + ms * 8 + gid];
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3;
            ops_ldmatrix_x4(a0, a1, a2, a3, &s_w[cur][ldm_a_row][(ks * 2 + ldm_a_half) ^ (ldm_a_row & 7)]);
            const uint32_t sfa = (sfa_4 >> (ks * 8)) & 0xFFu;

            if constexpr (MS_W == 1) {
                const int xr = m_wloc + ldm_b_row;
                uint32_t b0, b1;
                ops_ldmatrix_x2(b0, b1, &s_x[cur][xr][(ks * 2 + ldm_b_half) ^ (xr & 7)]);
                const uint32_t sfb = (t4 == 0) ? ((xsf_4[0] >> (ks * 8)) & 0xFFu) : 0u;
                asm volatile(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
                    : "+f"(c0[0]), "+f"(c1[0]), "+f"(c2[0]), "+f"(c3[0])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(sfa), "h"(ZERO_ID), "h"(ZERO_ID),
                      "r"(sfb), "h"(ZERO_ID), "h"(ZERO_ID)
                );
            } else {
                const int xr = m_wloc + ldm_b2_row;
                uint32_t b0, b1, b2, b3;
                ops_ldmatrix_x4(b0, b1, b2, b3, &s_x[cur][xr][(ks * 2 + ldm_b_half) ^ (xr & 7)]);
                const uint32_t sfb0 = (t4 == 0) ? ((xsf_4[0] >> (ks * 8)) & 0xFFu) : 0u;
                const uint32_t sfb1 = (t4 == 0) ? ((xsf_4[1] >> (ks * 8)) & 0xFFu) : 0u;
                asm volatile(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
                    : "+f"(c0[0]), "+f"(c1[0]), "+f"(c2[0]), "+f"(c3[0])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(sfa), "h"(ZERO_ID), "h"(ZERO_ID),
                      "r"(sfb0), "h"(ZERO_ID), "h"(ZERO_ID)
                );
                asm volatile(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                    "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
                    : "+f"(c0[1]), "+f"(c1[1]), "+f"(c2[1]), "+f"(c3[1])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3),
                      "r"(sfa), "h"(ZERO_ID), "h"(ZERO_ID),
                      "r"(sfb1), "h"(ZERO_ID), "h"(ZERO_ID)
                );
            }
        }
        if constexpr (ALIGNED) {
            if (--slice_left == 0 || it + 1 == num_kc) {
                if constexpr (SPLIT_K_BARRIER) store_all(slice, c0, c1, c2, c3);
                #pragma unroll
                for (int ms = 0; ms < MS_W; ++ms) {
                    if constexpr (!SPLIT_K_BARRIER) {
                        r0[ms] += c0[ms]; r1[ms] += c1[ms]; r2[ms] += c2[ms]; r3[ms] += c3[ms];
                    }
                    c0[ms] = 0.0f; c1[ms] = 0.0f; c2[ms] = 0.0f; c3[ms] = 0.0f;
                }
                ++slice;
                slice_left = k128_per_sl;
            }
        }
        if (it + 1 < num_kc) __syncthreads();
    }

    // Direct store per warp (ZERO in-CTA warp reduction!)
    if constexpr (!ALIGNED)              store_all(sl_lo, c0, c1, c2, c3);
    else if constexpr (!SPLIT_K_BARRIER) store_all(0, r0, r1, r2, r3);

    if constexpr (SPLIT_K_BARRIER) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int slot = blockIdx.z * HY4_MXFP8_SK_MAX_NTILES + blockIdx.x;
            uint32_t old = atomicAdd(&g_mxfp8_sk_done[slot], 1u);
            int last = (old == static_cast<uint32_t>(split_k - 1)) ? 1 : 0;
            if (last) g_mxfp8_sk_done[slot] = 0u;
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            const int out_r = tid & (N_TILE - 1); // 0..15 or 0..31 (100% coalesced!)
            const int out_m = tid / N_TILE;       // 0..7
            for (int m_off = out_m; m_off < M_TILE; m_off += 8) {
                const int gm = m_base + m_off;
                if (gm < M) {
                    float tot = 0.0f;
                    const int64_t base_col = static_cast<int64_t>(gm) * N + (n0_blk + out_r);
                    for (int sp = 0; sp < n_slices; ++sp) {
                        tot += ld_cg_f32(&part_buf[static_cast<int64_t>(sp) * M * N + base_col]);
                    }
                    if constexpr (FUSE_SIGMOID_MUL) {
                        Y[base_col] = __float2bfloat16(__bfloat162float(Y[base_col]) * fast_sigmoid(tot));
                    } else {
                        Y[base_col] = __float2bfloat16(tot);
                    }
                }
            }
        }
    }
#endif
}

// SM120 Native Hardware Block-Scaled MXFP8 Tensor Core Split-K GEMM (M = 2..16):
//   - Eliminates Grid=24/188 SM starvation in cuBLASLt on M=32/56/64 (28% -> 90%+ GDDR7 BW!)
//   - Eliminates Grid=96 narrow-N starvation on M=7/8 (24% -> 88%+ GDDR7 BW!)
//   - Uses hardware mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.ue8m0 (0 scalar dequant!)
//   - Zero __syncthreads() in K-loop, 4-warp in-CTA K-split + lock-free deterministic L2 outer Split-K (0 memset, 0 extra launch!)
template <int M_SLICES, bool SPLIT_K_BARRIER, bool FUSE_SIGMOID_MUL, bool X_SF_SWIZZLED = false>
__global__ void __launch_bounds__(128, (M_SLICES <= 2 ? 6 : (M_SLICES == 4 ? 4 : 3))) hy4_mxfp8_gemv_w8a8_mxf8tc_k(
    const uint8_t* __restrict__ X_q,       // [M, K] FP8-E4M3
    const uint8_t* __restrict__ X_sf,      // [M, K/32] linear UE8M0 (or 128x4 swizzled if X_SF_SWIZZLED)
    const uint8_t* __restrict__ W_q,       // [N, K] FP8-E4M3
    const uint8_t* __restrict__ W_sf,      // [N, K/32] 128x4 swizzled UE8M0
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    float*         __restrict__ part_buf,  // [split_k, M, N] FP32 (only when SPLIT_K_BARRIER)
    int M, int N, int K, int split_k
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int wid    = threadIdx.x >> 5; // 0..3 (in-CTA 4-way K-split)
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;        // 0..7
    const int t4     = lane & 3;         // 0..3
    const int n0     = blockIdx.x * 16;
    const int m_base = blockIdx.z * (M_SLICES * 8);
    if (n0 >= N || m_base >= M) return;

    const int r0    = n0 + gid;
    const int r1    = n0 + gid + 8;
    const int r_sf  = n0 + gid + ((lane & 1) << 3); // mxf8f6f4 scale_vec::1X row mapping (bit-exact verified!)
    const int k_blk = K >> 5;

    const int total_k128  = K >> 7;
    const int k128_per_sp = (total_k128 + split_k - 1) / split_k;
    const int sp_lo       = blockIdx.y * k128_per_sp;
    const int sp_hi       = min(total_k128, sp_lo + k128_per_sp);

    float c0[M_SLICES], c1[M_SLICES], c2[M_SLICES], c3[M_SLICES];
    #pragma unroll
    for (int ms = 0; ms < M_SLICES; ++ms) {
        c0[ms] = 0.0f; c1[ms] = 0.0f; c2[ms] = 0.0f; c3[ms] = 0.0f;
    }

    constexpr uint16_t ZERO_ID = 0;

    // ZERO __syncthreads() in entire K-loop!
    for (int kc = sp_lo + wid; kc < sp_hi; kc += 4) {
        const int k0   = kc << 7;
        const int blk0 = kc << 2;
        const uint32_t sfa_4 = *reinterpret_cast<const uint32_t*>(W_sf + swizzle_128x4_off(r_sf, blk0, k_blk));

        // Preload X scales for this 128-K block across all M_SLICES (1 load per 8 tokens per 128 K!)
        uint32_t xsf_4[M_SLICES];
        #pragma unroll
        for (int ms = 0; ms < M_SLICES; ++ms) {
            const int xm = m_base + ms * 8 + gid;
            if (xm < M) {
                const int64_t off = X_SF_SWIZZLED
                    ? swizzle_128x4_off(xm, blk0, k_blk)
                    : (static_cast<int64_t>(xm) * k_blk + blk0);
                xsf_4[ms] = __ldg(reinterpret_cast<const uint32_t*>(X_sf + off));
            } else {
                xsf_4[ms] = 0x7F7F7F7Fu;
            }
        }

        #pragma unroll
        for (int c64 = 0; c64 < 2; ++c64) {
            const uint4 w0_u = __ldg(reinterpret_cast<const uint4*>(W_q + static_cast<int64_t>(r0) * K + k0 + c64 * 64) + t4);
            const uint4 w1_u = __ldg(reinterpret_cast<const uint4*>(W_q + static_cast<int64_t>(r1) * K + k0 + c64 * 64) + t4);

            uint32_t r0_0 = w0_u.x, r0_1 = w0_u.y, r0_2 = w0_u.z, r0_3 = w0_u.w;
            uint32_t r1_0 = w1_u.x, r1_1 = w1_u.y, r1_2 = w1_u.z, r1_3 = w1_u.w;
            transpose_u4_quad(r0_0, r0_1, r0_2, r0_3, t4);
            transpose_u4_quad(r1_0, r1_1, r1_2, r1_3, t4);

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t a0 = (h == 0) ? r0_0 : r0_2;
                const uint32_t a2 = (h == 0) ? r0_1 : r0_3;
                const uint32_t a1 = (h == 0) ? r1_0 : r1_2;
                const uint32_t a3 = (h == 0) ? r1_1 : r1_3;
                const int ks = c64 * 2 + h;
                const uint32_t sfa = (sfa_4 >> (ks * 8)) & 0xFFu;
                const int k_pos = k0 + ks * 32;

                #pragma unroll
                for (int ms = 0; ms < M_SLICES; ++ms) {
                    const int xm = m_base + ms * 8 + gid;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (xm < M) {
                        const uint8_t* x_row = X_q + static_cast<int64_t>(xm) * K + k_pos;
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(x_row) + t4);
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(x_row + 16) + t4);
                    }
                    const uint32_t sfb = (t4 == 0) ? ((xsf_4[ms] >> (ks * 8)) & 0xFFu) : 0u;
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
                        : "+f"(c0[ms]), "+f"(c1[ms]), "+f"(c2[ms]), "+f"(c3[ms])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                          "r"(sfa), "h"(ZERO_ID), "h"(ZERO_ID),
                          "r"(sfb), "h"(ZERO_ID), "h"(ZERO_ID)
                    );
                }
            }
        }
    }

    __shared__ float s_c[4][16][8];
    __shared__ int   s_is_last;
    const int m0_loc = t4 * 2, m1_loc = m0_loc + 1;
    const int out_r = threadIdx.x >> 3; // 0..15
    const int out_m = threadIdx.x & 7;  // 0..7

    #pragma unroll
    for (int ms = 0; ms < M_SLICES; ++ms) {
        s_c[wid][gid    ][m0_loc] = c0[ms];
        s_c[wid][gid    ][m1_loc] = c1[ms];
        s_c[wid][gid + 8][m0_loc] = c2[ms];
        s_c[wid][gid + 8][m1_loc] = c3[ms];
        __syncthreads();
        const int gm = m_base + ms * 8 + out_m;
        if (gm < M) {
            const float sum = (s_c[0][out_r][out_m] + s_c[1][out_r][out_m])
                            + (s_c[2][out_r][out_m] + s_c[3][out_r][out_m]);
            if constexpr (SPLIT_K_BARRIER) {
                part_buf[(static_cast<int64_t>(blockIdx.y) * M + gm) * N + (n0 + out_r)] = sum;
            } else {
                const int64_t dst_idx = static_cast<int64_t>(gm) * N + (n0 + out_r);
                if constexpr (FUSE_SIGMOID_MUL) {
                    Y[dst_idx] = __float2bfloat16(__bfloat162float(Y[dst_idx]) * fast_sigmoid(sum));
                } else {
                    Y[dst_idx] = __float2bfloat16(sum);
                }
            }
        }
        if constexpr (M_SLICES > 1) __syncthreads();
    }

    if constexpr (SPLIT_K_BARRIER) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const int slot = blockIdx.z * HY4_MXFP8_SK_MAX_NTILES + blockIdx.x;
            uint32_t old = atomicAdd(&g_mxfp8_sk_done[slot], 1u);
            int last = (old == static_cast<uint32_t>(split_k - 1)) ? 1 : 0;
            if (last) g_mxfp8_sk_done[slot] = 0u;
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            #pragma unroll
            for (int ms = 0; ms < M_SLICES; ++ms) {
                const int gm = m_base + ms * 8 + out_m;
                if (gm < M) {
                    float tot = 0.0f;
                    const int64_t base_col = static_cast<int64_t>(gm) * N + (n0 + out_r);
                    for (int sp = 0; sp < split_k; ++sp) {
                        tot += ld_cg_f32(&part_buf[static_cast<int64_t>(sp) * M * N + base_col]);
                    }
                    if constexpr (FUSE_SIGMOID_MUL) {
                        Y[base_col] = __float2bfloat16(__bfloat162float(Y[base_col]) * fast_sigmoid(tot));
                    } else {
                        Y[base_col] = __float2bfloat16(tot);
                    }
                }
            }
        }
    }
#endif
}

// High-Occupancy W8A16 BF16 Tensor Core GEMV (2 <= M <= 16 fallback; 0 act quant error, 0 spills!)
// Upgraded to lock-free deterministic L2 Split-K (0 memset, 0 atomicAdd, 0 extra epilogue launch!)
template <int M_SLICES, bool SPLIT_K_BARRIER, bool FUSE_SIGMOID_MUL>
__global__ void __launch_bounds__(128, (M_SLICES == 1 ? 6 : (M_SLICES == 2 ? 4 : 3))) hy4_mxfp8_gemv_w8a16_bf16tc_k(
    const __nv_bfloat16* __restrict__ X,       // [M, K] BF16
    const uint8_t*       __restrict__ W_q,     // [N, K] FP8-E4M3
    const uint8_t*       __restrict__ W_sf,    // [N, K/32] 128x4 swizzled UE8M0
    __nv_bfloat16*       __restrict__ Y,       // [M, N]
    float*               __restrict__ part_buf,// [split_k, M, N] FP32 (when SPLIT_K_BARRIER)
    int M, int N, int K, int split_k
) {
    const int wid    = threadIdx.x >> 5; // 0..3 (in-CTA K-split)
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;        // 0..7
    const int t4     = lane & 3;         // 0..3
    const int n0     = blockIdx.x * 16;
    const int m_base = blockIdx.z * (M_SLICES * 8);
    if (n0 >= N || m_base >= M) return;

    const int r0    = n0 + gid;
    const int r1    = n0 + gid + 8;
    const int k_blk = K >> 5;

    const int total_k128  = K >> 7;
    const int k128_per_sp = (total_k128 + split_k - 1) / split_k;
    const int sp_lo       = blockIdx.y * k128_per_sp;
    const int sp_hi       = min(total_k128, sp_lo + k128_per_sp);

    float c0[M_SLICES], c1[M_SLICES], c2[M_SLICES], c3[M_SLICES];
    #pragma unroll
    for (int ms = 0; ms < M_SLICES; ++ms) {
        c0[ms] = 0.0f; c1[ms] = 0.0f; c2[ms] = 0.0f; c3[ms] = 0.0f;
    }

    // ZERO __syncthreads() in entire K-loop!
    for (int kc = sp_lo + wid; kc < sp_hi; kc += 4) {
        const int k0   = kc << 7;
        const int blk0 = kc << 2;
        const uint32_t sf0_4 = *reinterpret_cast<const uint32_t*>(W_sf + swizzle_128x4_off(r0, blk0, k_blk));
        const uint32_t sf1_4 = *reinterpret_cast<const uint32_t*>(W_sf + swizzle_128x4_off(r1, blk0, k_blk));

        #pragma unroll
        for (int c64 = 0; c64 < 2; ++c64) {
            const uint4 w0_u = __ldg(reinterpret_cast<const uint4*>(W_q + static_cast<int64_t>(r0) * K + k0 + c64 * 64) + t4);
            const uint4 w1_u = __ldg(reinterpret_cast<const uint4*>(W_q + static_cast<int64_t>(r1) * K + k0 + c64 * 64) + t4);

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int blk_sub = c64 * 2 + (q >> 1);
                const float sc0 = __uint_as_float(((sf0_4 >> (blk_sub * 8)) & 0xFFu) << 23);
                const float sc1 = __uint_as_float(((sf1_4 >> (blk_sub * 8)) & 0xFFu) << 23);
                const int src_l = (lane & ~3) | q;

                uint32_t u0_x = __shfl_sync(0xffffffffu, w0_u.x, src_l);
                uint32_t u0_y = __shfl_sync(0xffffffffu, w0_u.y, src_l);
                uint32_t u0_z = __shfl_sync(0xffffffffu, w0_u.z, src_l);
                uint32_t u0_w = __shfl_sync(0xffffffffu, w0_u.w, src_l);
                uint32_t u1_x = __shfl_sync(0xffffffffu, w1_u.x, src_l);
                uint32_t u1_y = __shfl_sync(0xffffffffu, w1_u.y, src_l);
                uint32_t u1_z = __shfl_sync(0xffffffffu, w1_u.z, src_l);
                uint32_t u1_w = __shfl_sync(0xffffffffu, w1_u.w, src_l);

                uint32_t p0_lo = (t4 & 2) ? u0_y : u0_x;
                uint32_t p0_hi = (t4 & 2) ? u0_w : u0_z;
                uint32_t p1_lo = (t4 & 2) ? u1_y : u1_x;
                uint32_t p1_hi = (t4 & 2) ? u1_w : u1_z;
                uint16_t f0_a = static_cast<uint16_t>((t4 & 1) ? (p0_lo >> 16) : (p0_lo & 0xFFFFu));
                uint16_t f0_b = static_cast<uint16_t>((t4 & 1) ? (p0_hi >> 16) : (p0_hi & 0xFFFFu));
                uint16_t f1_a = static_cast<uint16_t>((t4 & 1) ? (p1_lo >> 16) : (p1_lo & 0xFFFFu));
                uint16_t f1_b = static_cast<uint16_t>((t4 & 1) ? (p1_hi >> 16) : (p1_hi & 0xFFFFu));

                uint32_t a0 = fp8x2_scale_to_bf16x2(f0_a, sc0);
                uint32_t a1 = fp8x2_scale_to_bf16x2(f1_a, sc1);
                uint32_t a2 = fp8x2_scale_to_bf16x2(f0_b, sc0);
                uint32_t a3 = fp8x2_scale_to_bf16x2(f1_b, sc1);

                const int k_pos = k0 + c64 * 64 + q * 16;
                #pragma unroll
                for (int ms = 0; ms < M_SLICES; ++ms) {
                    const int xm = m_base + ms * 8 + gid;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (xm < M) {
                        const __nv_bfloat16* x_row = X + static_cast<int64_t>(xm) * K + k_pos;
                        b0 = __ldg(reinterpret_cast<const uint32_t*>(x_row + t4 * 2));
                        b1 = __ldg(reinterpret_cast<const uint32_t*>(x_row + 8 + t4 * 2));
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c0[ms]), "+f"(c1[ms]), "+f"(c2[ms]), "+f"(c3[ms])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
        }
    }

    __shared__ float s_c[4][16][8];
    __shared__ int   s_is_last;
    const int m0_loc = t4 * 2, m1_loc = m0_loc + 1;
    const int out_r = threadIdx.x >> 3; // 0..15
    const int out_m = threadIdx.x & 7;  // 0..7

    #pragma unroll
    for (int ms = 0; ms < M_SLICES; ++ms) {
        s_c[wid][gid    ][m0_loc] = c0[ms];
        s_c[wid][gid    ][m1_loc] = c1[ms];
        s_c[wid][gid + 8][m0_loc] = c2[ms];
        s_c[wid][gid + 8][m1_loc] = c3[ms];
        __syncthreads();
        const int gm = m_base + ms * 8 + out_m;
        if (gm < M) {
            const float sum = (s_c[0][out_r][out_m] + s_c[1][out_r][out_m])
                            + (s_c[2][out_r][out_m] + s_c[3][out_r][out_m]);
            if constexpr (SPLIT_K_BARRIER) {
                part_buf[(static_cast<int64_t>(blockIdx.y) * M + gm) * N + (n0 + out_r)] = sum;
            } else {
                const int64_t dst_idx = static_cast<int64_t>(gm) * N + (n0 + out_r);
                if constexpr (FUSE_SIGMOID_MUL) {
                    Y[dst_idx] = __float2bfloat16(__bfloat162float(Y[dst_idx]) * fast_sigmoid(sum));
                } else {
                    Y[dst_idx] = __float2bfloat16(sum);
                }
            }
        }
        if constexpr (M_SLICES > 1) __syncthreads();
    }

    if constexpr (SPLIT_K_BARRIER) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const int slot = blockIdx.z * HY4_MXFP8_SK_MAX_NTILES + blockIdx.x;
            uint32_t old = atomicAdd(&g_mxfp8_sk_done[slot], 1u);
            int last = (old == static_cast<uint32_t>(split_k - 1)) ? 1 : 0;
            if (last) g_mxfp8_sk_done[slot] = 0u;
            s_is_last = last;
        }
        __syncthreads();
        if (s_is_last) {
            #pragma unroll
            for (int ms = 0; ms < M_SLICES; ++ms) {
                const int gm = m_base + ms * 8 + out_m;
                if (gm < M) {
                    float tot = 0.0f;
                    const int64_t base_col = static_cast<int64_t>(gm) * N + (n0 + out_r);
                    for (int sp = 0; sp < split_k; ++sp) {
                        tot += ld_cg_f32(&part_buf[static_cast<int64_t>(sp) * M * N + base_col]);
                    }
                    if constexpr (FUSE_SIGMOID_MUL) {
                        Y[base_col] = __float2bfloat16(__bfloat162float(Y[base_col]) * fast_sigmoid(tot));
                    } else {
                        Y[base_col] = __float2bfloat16(tot);
                    }
                }
            }
        }
    }
}

template <bool FUSE_SIGMOID_MUL>
__global__ void __launch_bounds__(256) hy4_mxfp8_splitk_epilogue_k(
    const float*   __restrict__ src_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t numel
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= numel) return;
    float v = src_f32[i];
    if constexpr (FUSE_SIGMOID_MUL) {
        dst_bf16[i] = __float2bfloat16(__bfloat162float(dst_bf16[i]) * fast_sigmoid(v));
    } else {
        dst_bf16[i] = __float2bfloat16(v);
    }
}

// Bit-exact UE8M0 ceiling exponent (matches nvfp4_gemm_sm120.cu)
__device__ __forceinline__ uint8_t hy4_f32_to_ue8m0_ceil(float amax) {
    if (amax <= 0.0f) return 127u;
    float s = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(s);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & 0x7FFFFFu) ++exp;
    if (exp < 2) exp = 2;
    if (exp > 253) exp = 253;
    return static_cast<uint8_t>(exp);
}

// Fused Sigmoid-Mul + MXFP8 Quantization: out_q/out_sf = mxfp8(attn * sigmoid(gate))
// Eliminates 9.65 GB/chunk of redundant BF16 write + re-read between linear_gate and o_proj!
__global__ void __launch_bounds__(256) hy4_sigmoid_mul_to_mxfp8_k(
    const uint4* __restrict__ A_u4,        // [M, K/8] BF16 (attn_out)
    const uint4* __restrict__ G_u4,        // [M, K/8] BF16 (gate)
    uint2*       __restrict__ out_q_u2,    // [M_aligned, K/8] FP8-E4M3
    uint8_t*     __restrict__ out_sf_swiz, // [padded_M, padded_cols] 128x4 swizzled UE8M0
    int64_t M, int64_t M_aligned, int64_t num_cols, int64_t padded_M, int64_t padded_cols
) {
    const int64_t blk_id = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
    const int sub = threadIdx.x & 3;
    const int64_t total_blks = padded_M * padded_cols;
    if (blk_id >= total_blks) return;

    const int64_t m = blk_id / padded_cols;
    const int64_t b = blk_id - m * padded_cols;
    if (m >= M || b >= num_cols) {
        if (sub == 0) out_sf_swiz[swizzle_128x4_off(m, b, padded_cols)] = 127u;
        if (m >= M && m < M_aligned && b < num_cols) {
            out_q_u2[(m * num_cols + b) * 4 + sub] = make_uint2(0u, 0u);
        }
        return;
    }

    const int64_t idx4 = (m * num_cols + b) * 4 + sub;
    const uint4 av = A_u4[idx4];
    const uint4 gv = G_u4[idx4];
    const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);

    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fa = __bfloat1622float2(ab[j]);
        float2 fg = __bfloat1622float2(gb[j]);
        float r0 = fa.x * fast_sigmoid(fg.x);
        float r1 = fa.y * fast_sigmoid(fg.y);
        v[2 * j]     = r0;
        v[2 * j + 1] = r1;
        amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t e = hy4_f32_to_ue8m0_ceil(amax);
    const float inv = __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);

    uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv, v[5] * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv, v[7] * inv), __NV_SATFINITE, __NV_E4M3));

    out_q_u2[idx4] = make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
    );
    if (sub == 0) out_sf_swiz[swizzle_128x4_off(m, b, padded_cols)] = e;
}

// Fused SiLU-Mul + MXFP8 Quantization: out_q/out_sf = mxfp8(silu(gate) * up) from [M, 2*K]
__global__ void __launch_bounds__(256) hy4_silu_mul_to_mxfp8_k(
    const uint4* __restrict__ GU_u4,       // [M, 2*K/8] BF16 ([gate(K), up(K)])
    uint2*       __restrict__ out_q_u2,    // [M_aligned, K/8] FP8-E4M3
    uint8_t*     __restrict__ out_sf_swiz, // [padded_M, padded_cols] 128x4 swizzled UE8M0
    int64_t M, int64_t M_aligned, int64_t num_cols, int64_t padded_M, int64_t padded_cols
) {
    const int64_t blk_id = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
    const int sub = threadIdx.x & 3;
    const int64_t total_blks = padded_M * padded_cols;
    if (blk_id >= total_blks) return;

    const int64_t m = blk_id / padded_cols;
    const int64_t b = blk_id - m * padded_cols;
    if (m >= M || b >= num_cols) {
        if (sub == 0) out_sf_swiz[swizzle_128x4_off(m, b, padded_cols)] = 127u;
        if (m >= M && m < M_aligned && b < num_cols) {
            out_q_u2[(m * num_cols + b) * 4 + sub] = make_uint2(0u, 0u);
        }
        return;
    }

    const int64_t row_u4 = num_cols * 4; // K / 8
    const int64_t c4     = b * 4 + sub;
    const uint4 gv = GU_u4[m * 2 * row_u4 + c4];
    const uint4 uv = GU_u4[m * 2 * row_u4 + row_u4 + c4];
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);

    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg = __bfloat1622float2(gb[j]);
        float2 fu = __bfloat1622float2(ub[j]);
        float r0 = (fg.x * fast_sigmoid(fg.x)) * fu.x;
        float r1 = (fg.y * fast_sigmoid(fg.y)) * fu.y;
        v[2 * j]     = r0;
        v[2 * j + 1] = r1;
        amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const uint8_t e = hy4_f32_to_ue8m0_ceil(amax);
    const float inv = __uint_as_float((254u - static_cast<uint32_t>(e)) << 23);

    uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv, v[5] * inv), __NV_SATFINITE, __NV_E4M3));
    uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv, v[7] * inv), __NV_SATFINITE, __NV_E4M3));

    out_q_u2[m * row_u4 + c4] = make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
    );
    if (sub == 0) out_sf_swiz[swizzle_128x4_off(m, b, padded_cols)] = e;
}

// Thread-safe cuBLASLt MXFP8 & BF16 plan cache
struct LtKey {
    int64_t M, N, K, ldX;
    int kind; // 0=MXFP8->BF16, 1=BF16->BF16, 2=BF16->FP32, 3=BF16+bias->BF16
    bool operator==(const LtKey& o) const { return M == o.M && N == o.N && K == o.K && ldX == o.ldX && kind == o.kind; }
};
struct LtKeyHash {
    size_t operator()(const LtKey& k) const {
        return static_cast<size_t>((k.M * 1315423911ULL) ^ (k.N * 2654435761ULL) ^ (k.K * 97531ULL) ^ (k.ldX * 193ULL) ^ k.kind);
    }
};
struct LtPlan {
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    bool has_algo = false;
};

static std::mutex g_lt_mu;
static std::unordered_map<LtKey, LtPlan, LtKeyHash> g_lt_plans;

static cublasLtMatmulDesc_t get_mxfp8_desc() {
    thread_local cublasLtMatmulDesc_t d = nullptr;
    if (!d) {
        cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    }
    return d;
}

static cublasLtMatmulDesc_t get_bf16_desc(bool with_bias) {
    thread_local cublasLtMatmulDesc_t d0 = nullptr, d1 = nullptr;
    cublasLtMatmulDesc_t& d = with_bias ? d1 : d0;
    if (!d) {
        cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if (with_bias) {
            cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
            cudaDataType_t bdt = CUDA_R_16BF;
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt));
        }
    }
    return d;
}

static const LtPlan& get_lt_plan(
    hal::StreamPool& streams, int64_t M, int64_t N, int64_t K, int kind,
    const void* A_ptr, const void* B_ptr, void* C_ptr,
    const void* sA_ptr, const void* sB_ptr, const void* bias_ptr,
    cudaStream_t stream, int64_t ldX = 0
) {
    if (ldX <= 0) ldX = K;
    LtKey key{M, N, K, ldX, kind};
    std::lock_guard<std::mutex> lk(g_lt_mu);
    auto it = g_lt_plans.find(key);
    if (it != g_lt_plans.end()) return it->second;

    LtPlan p{};
    cudaDataType_t in_dt  = (kind == 0) ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    cudaDataType_t out_dt = (kind == 2) ? CUDA_R_32F : CUDA_R_16BF;
    cublasLtMatrixLayoutCreate(&p.layA, in_dt,  K, N, K);
    cublasLtMatrixLayoutCreate(&p.layB, in_dt,  K, M, ldX);
    cublasLtMatrixLayoutCreate(&p.layC, out_dt, N, M, N);

    cublasLtMatmulDesc_t desc = (kind == 0) ? get_mxfp8_desc() : get_bf16_desc(kind == 3);
    if (kind == 0 && sA_ptr && sB_ptr) {
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA_ptr, sizeof(sA_ptr));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB_ptr, sizeof(sB_ptr));
    } else if (kind == 3 && bias_ptr) {
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
    }

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws = streams.cublaslt_ws_bytes;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    constexpr int MAX_CAND = 16;
    cublasLtMatmulHeuristicResult_t res[MAX_CAND]{};
    int found = 0;
    cublasLtMatmulAlgoGetHeuristic(streams.cublaslt, desc, p.layA, p.layB, p.layC, p.layC, pref, MAX_CAND, res, &found);
    cublasLtMatmulPreferenceDestroy(pref);
    if (found > 0 && res[0].state == CUBLAS_STATUS_SUCCESS) {
        p.algo = res[0].algo;
        p.has_algo = true;
        // One-time Top-16 heuristic micro-benchmark (skipped if stream is capturing a CUDA Graph!)
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        const bool can_tune = (found > 1) && (cap_st == cudaStreamCaptureStatusNone)
                           && A_ptr && B_ptr && C_ptr && (M >= 256) && !hy4_fixed_lt_plan_sm120();
        if (can_tune) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            const float a1 = 1.0f, b0 = 0.0f;
            float best_ms = 1e30f;
            for (int ci = 0; ci < found; ++ci) {
                if (res[ci].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasStatus_t wst = cublasLtMatmul(
                    streams.cublaslt, desc, &a1, A_ptr, p.layA, B_ptr, p.layB, &b0, C_ptr, p.layC, C_ptr, p.layC,
                    &res[ci].algo, streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
                );
                if (wst != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(ev0, stream);
                for (int rep = 0; rep < 2; ++rep) {
                    cublasLtMatmul(
                        streams.cublaslt, desc, &a1, A_ptr, p.layA, B_ptr, p.layB, &b0, C_ptr, p.layC, C_ptr, p.layC,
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
    return g_lt_plans.emplace(key, p).first->second;
}

// ============================================================================
// 4. Generic Elementwise, Norms, SwiGLU, Sampling, DFly2.1 Helpers
// ============================================================================

__global__ void __launch_bounds__(256) hy4_rmsnorm_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16*       __restrict__ y,
    int D, float eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ BlockSumScratch smem;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(t) * D;
    __nv_bfloat16* yr = y + static_cast<int64_t>(t) * D;
    float sq = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = __bfloat162float(xr[c]);
        sq += v * v;
    }
    float inv = rsqrtf(block_sum_256(sq, smem) / static_cast<float>(D) + eps);
    for (int c = tid; c < D; c += 256) {
        yr[c] = __float2bfloat16(__bfloat162float(xr[c]) * inv * __bfloat162float(w[c]));
    }
}

__global__ void __launch_bounds__(256) hy4_add_rmsnorm_k(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16*       __restrict__ y,
    int D, float eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ BlockSumScratch smem;
    const __nv_bfloat16* ar = a + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* br = b + static_cast<int64_t>(t) * D;
    __nv_bfloat16* yr = y + static_cast<int64_t>(t) * D;
    float sq = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = bf16_round_f32(__bfloat162float(ar[c]) + __bfloat162float(br[c]));
        sq += v * v;
    }
    float inv = rsqrtf(block_sum_256(sq, smem) / static_cast<float>(D) + eps);
    for (int c = tid; c < D; c += 256) {
        float v = bf16_round_f32(__bfloat162float(ar[c]) + __bfloat162float(br[c]));
        yr[c] = __float2bfloat16(v * inv * __bfloat162float(w[c]));
    }
}

__global__ void __launch_bounds__(256) hy4_silu_mul_k(
    const __nv_bfloat16* __restrict__ gu, // [T, 2*D]
    __nv_bfloat16*       __restrict__ out,// [T, D]
    int T, int D, float limit
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t tot = static_cast<int64_t>(T) * D;
    if (idx >= tot) return;
    int64_t t = idx / D;
    int64_t c = idx - t * D;
    float g = __bfloat162float(gu[t * 2 * D + c]);
    float u = __bfloat162float(gu[t * 2 * D + D + c]);
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    out[idx] = __float2bfloat16((g * fast_sigmoid(g)) * u);
}

__global__ void __launch_bounds__(256) hy4_sigmoid_mul_inplace_k(
    __nv_bfloat16*       __restrict__ a,
    const __nv_bfloat16* __restrict__ g,
    int64_t numel
) {
    const int64_t vec_n = numel >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < vec_n) {
        uint4*       a4 = reinterpret_cast<uint4*>(a);
        const uint4* g4 = reinterpret_cast<const uint4*>(g);
        uint4 av = a4[idx];
        uint4 gv = g4[idx];
        __nv_bfloat162*       ab = reinterpret_cast<__nv_bfloat162*>(&av);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 af = __bfloat1622float2(ab[j]);
            float2 gf = __bfloat1622float2(gb[j]);
            ab[j] = __floats2bfloat162_rn(af.x * fast_sigmoid(gf.x), af.y * fast_sigmoid(gf.y));
        }
        a4[idx] = av;
    } else if (idx == vec_n) {
        for (int64_t i = vec_n * 8; i < numel; ++i) {
            a[i] = __float2bfloat16(__bfloat162float(a[i]) * fast_sigmoid(__bfloat162float(g[i])));
        }
    }
}

__global__ void __launch_bounds__(256) hy4_add_inplace_k(
    __nv_bfloat16*       __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t numel
) {
    const int64_t vec_n = numel >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < vec_n) {
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4 dv = d4[idx];
        uint4 sv = s4[idx];
        __nv_bfloat162*       db = reinterpret_cast<__nv_bfloat162*>(&dv);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 df = __bfloat1622float2(db[j]);
            float2 sf = __bfloat1622float2(sb[j]);
            db[j] = __floats2bfloat162_rn(df.x + sf.x, df.y + sf.y);
        }
        d4[idx] = dv;
    } else if (idx == vec_n) {
        for (int64_t i = vec_n * 8; i < numel; ++i) {
            dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
        }
    }
}

// Fast vectorized greedy/stochastic FP32 logit sampler (1 CTA of 512 threads per batch row)
__global__ void __launch_bounds__(512) hy4_sample_f32_batch_k(
    const float*        __restrict__ logits,
    const Hy4SampleCfg* __restrict__ cfg,
    const int32_t*      __restrict__ step,
    Hy4SampleOut*       __restrict__ out,
    int V
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<int64_t>(b) * V;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const Hy4SampleCfg c = cfg[b];
    const bool greedy = (c.temperature <= 1e-5f);
    const bool need_lse = (!greedy || c.return_logprobs > 0);
    const int v4 = V >> 2;

    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];
    __shared__ float s_bcast[2];
    __shared__ int32_t s_argmax;

    // Step 1: exact vectorized float4 argmax across V
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < v4; i += 512) {
        float4 fv = row4[i];
        int base_i = i * 4;
        if (fv.x > best_v) { best_v = fv.x; best_i = base_i + 0; }
        if (fv.y > best_v) { best_v = fv.y; best_i = base_i + 1; }
        if (fv.z > best_v) { best_v = fv.z; best_i = base_i + 2; }
        if (fv.w > best_v) { best_v = fv.w; best_i = base_i + 3; }
    }
    for (int i = v4 * 4 + tid; i < V; i += 512) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 16) ? s_val[lane] : -1e38f;
        int32_t wi = (lane < 16) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            s_bcast[0] = wv;
            s_argmax   = wi;
            if (greedy && !need_lse) {
                out[b].token_id = wi;
                out[b].logprob  = 0.0f;
            }
        }
    }
    if (greedy && !need_lse) return;
    __syncthreads();

    const float max_l = s_bcast[0];
    const int32_t argmax_id = s_argmax;
    const float inv_temp = greedy ? 1.0f : (1.0f / c.temperature);

    float sum_exp = 0.0f;
    for (int i = tid; i < v4; i += 512) {
        float4 fv = row4[i];
        sum_exp += __expf((fv.x - max_l) * inv_temp)
                 + __expf((fv.y - max_l) * inv_temp)
                 + __expf((fv.z - max_l) * inv_temp)
                 + __expf((fv.w - max_l) * inv_temp);
    }
    for (int i = v4 * 4 + tid; i < V; i += 512) {
        sum_exp += __expf((row[i] - max_l) * inv_temp);
    }
    sum_exp = warp_sum(sum_exp);
    if (lane == 0) s_val[wid] = sum_exp;
    __syncthreads();
    if (wid == 0) {
        float wt = (lane < 16) ? s_val[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) wt += __shfl_xor_sync(0xffffffffu, wt, off);
        if (lane == 0) s_bcast[1] = fmaxf(wt, 1e-30f);
    }
    __syncthreads();
    const float total_exp = s_bcast[1];

    if (greedy) {
        if (tid == 0) {
            out[b].token_id = argmax_id;
            out[b].logprob  = -logf(total_exp);
            if (c.return_logprobs > 0) {
                out[b].top_ids[0] = argmax_id;
                out[b].top_logprobs[0] = out[b].logprob;
            }
        }
        return;
    }

    uint64_t s0 = c.seed ^ (static_cast<uint64_t>(step[b]) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(b) * 0xBF58476D1CE4E5B9ULL);
    float best_g = -1e38f;
    int32_t best_gi = argmax_id;
    for (int i = tid; i < V; i += 512) {
        uint64_t z = s0 + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float u = fminf(fmaxf(static_cast<float>(z >> 40) * (1.0f / 16777216.0f), 1e-7f), 1.0f - 1e-7f);
        float score = (row[i] - max_l) * inv_temp - logf(-logf(u));
        if (score > best_g) { best_g = score; best_gi = i; }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_gi, off);
        if (ov > best_g) { best_g = ov; best_gi = oi; }
    }
    if (lane == 0) { s_val[wid] = best_g; s_idx[wid] = best_gi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 16) ? s_val[lane] : -1e38f;
        int32_t wi = (lane < 16) ? s_idx[lane] : argmax_id;
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            out[b].token_id = wi;
            out[b].logprob  = (row[wi] - max_l) * inv_temp - logf(total_exp);
            if (c.return_logprobs > 0) {
                out[b].top_ids[0] = argmax_id;
                out[b].top_logprobs[0] = -logf(total_exp);
            }
        }
    }
}

__global__ void __launch_bounds__(256) hy4_dfly_fuse012_k(
    __nv_bfloat16*       __restrict__ block_emb, // [B, 7, 3072]
    const __nv_bfloat16* __restrict__ fused,     // [B, 3072]
    const __nv_bfloat16* __restrict__ gate0,
    const __nv_bfloat16* __restrict__ gate1,
    const __nv_bfloat16* __restrict__ gate2,
    int B
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= static_cast<int64_t>(B) * 3072) return;
    int b = static_cast<int>(idx / 3072);
    int c = static_cast<int>(idx - static_cast<int64_t>(b) * 3072);
    float fv = __bfloat162float(fused[idx]);
    __nv_bfloat16* base = block_emb + static_cast<int64_t>(b) * 7 * 3072 + c;
    base[0 * 3072] = __float2bfloat16(__bfloat162float(base[0 * 3072]) + __bfloat162float(gate0[c]) * fv);
    base[1 * 3072] = __float2bfloat16(__bfloat162float(base[1 * 3072]) + __bfloat162float(gate1[c]) * fv);
    base[2 * 3072] = __float2bfloat16(__bfloat162float(base[2 * 3072]) + __bfloat162float(gate2[c]) * fv);
}

__global__ void __launch_bounds__(256) hy4_concat_norm2_k(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ wa, int a_row_stride,
    const __nv_bfloat16* __restrict__ b, const __nv_bfloat16* __restrict__ wb,
    __nv_bfloat16*       __restrict__ out,
    int D, float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ BlockSumScratch smem;
    const __nv_bfloat16* ar = a + static_cast<int64_t>(row) * a_row_stride;
    const __nv_bfloat16* br = b + static_cast<int64_t>(row) * D;
    __nv_bfloat16* dst = out + static_cast<int64_t>(row) * (2 * D);
    float sqa = 0.0f, sqb = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float va = __bfloat162float(ar[c]);
        float vb = __bfloat162float(br[c]);
        sqa += va * va; sqb += vb * vb;
    }
    float inv_a = rsqrtf(block_sum_256(sqa, smem) / static_cast<float>(D) + eps);
    float inv_b = rsqrtf(block_sum_256(sqb, smem) / static_cast<float>(D) + eps);
    for (int c = tid; c < D; c += 256) {
        dst[c]     = __float2bfloat16(__bfloat162float(ar[c]) * inv_a * __bfloat162float(wa[c]));
        dst[D + c] = __float2bfloat16(__bfloat162float(br[c]) * inv_b * __bfloat162float(wb[c]));
    }
}

__global__ void __launch_bounds__(256) hy4_scale_bf16_scalar_k(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ sc, int64_t numel
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= numel) return;
    float s = __bfloat162float(*sc);
    x[i] = __float2bfloat16(__bfloat162float(x[i]) * s);
}

__global__ void __launch_bounds__(512) hy4_bf16_add_argmax_k(
    const __nv_bfloat16* __restrict__ base,
    int                               base_row_stride,
    const __nv_bfloat16* __restrict__ delta,
    int32_t*             __restrict__ out_ids,
    int                               out_stride,
    int V
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* rb = base  + static_cast<int64_t>(b) * base_row_stride;
    const __nv_bfloat16* rd = delta + static_cast<int64_t>(b) * V;

    float best_v = -1e38f;
    int32_t best_i = 0;
    const int v8 = V >> 3;
    const uint4* rb_u4 = reinterpret_cast<const uint4*>(rb);
    const uint4* rd_u4 = reinterpret_cast<const uint4*>(rd);
    for (int i = tid; i < v8; i += 512) {
        uint4 ub = rb_u4[i];
        uint4 ud = rd_u4[i];
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&ub);
        const __nv_bfloat162* bd = reinterpret_cast<const __nv_bfloat162*>(&ud);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fb = __bfloat1622float2(bb[j]);
            float2 fd = __bfloat1622float2(bd[j]);
            float v0 = bf16_round_f32(fb.x + fd.x);
            float v1 = bf16_round_f32(fb.y + fd.y);
            int idx0 = i * 8 + j * 2;
            if (v0 > best_v) { best_v = v0; best_i = idx0; }
            if (v1 > best_v) { best_v = v1; best_i = idx0 + 1; }
        }
    }
    for (int i = v8 * 8 + tid; i < V; i += 512) {
        float v = bf16_round_f32(__bfloat162float(rb[i]) + __bfloat162float(rd[i]));
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // Warp reduction -> 16-warp SMEM reduction (only 1 barrier!)
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 16) ? s_val[lane] : -1e38f;
        int32_t wi = (lane < 16) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) out_ids[b * out_stride] = wi;
    }
}

__global__ void __launch_bounds__(256) hy4_bf16_to_f32_k(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t numel
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < numel) dst[i] = __bfloat162float(src[i]);
}

// 1 CTA (256 threads) per token: copies 3072 BF16 = 384 uint4 directly from mapped UVA host embed_tokens!
__global__ void __launch_bounds__(256) hy4_uva_embed_gather_k(
    const __nv_bfloat16* __restrict__ uva_emb, // [120832, 3072]
    const int32_t*       __restrict__ ids,
    int                               id_stride,
    __nv_bfloat16*       __restrict__ out
) {
    const int t = blockIdx.x;
    int id = ids[t * id_stride];
    if (id < 0 || id >= models::HY4_VOCAB) id = 0;
    const uint4* src = reinterpret_cast<const uint4*>(uva_emb + static_cast<int64_t>(id) * models::HY4_HIDDEN);
    uint4*       dst = reinterpret_cast<uint4*>(out + static_cast<int64_t>(t) * models::HY4_HIDDEN);
    for (int i = threadIdx.x; i < 384; i += 256) dst[i] = src[i];
}

__global__ void __launch_bounds__(64) hy4_dfly_prep_block_k(
    const int32_t* __restrict__ verify_toks,    // [B, 8]
    const int32_t* __restrict__ past_lens,      // [B]
    int32_t*       __restrict__ block_ids,      // [B, 7]
    int32_t*       __restrict__ block_pos,      // [B, 7]
    int B,
    const int32_t* __restrict__ d_mrope_deltas, // optional [max_state_slots]
    const int32_t* __restrict__ d_state_slots   // optional [B]
) {
    int idx = blockIdx.x * 64 + threadIdx.x;
    if (idx >= B * 7) return;
    int b = idx / 7;
    int s = idx - b * 7;
    int delta = (d_mrope_deltas != nullptr && d_state_slots != nullptr && d_state_slots[b] >= 0)
                    ? d_mrope_deltas[d_state_slots[b]]
                    : 0;
    block_ids[idx] = (s == 0) ? verify_toks[b * 8] : models::HY4_DFLY_MASK_TOKEN;
    block_pos[idx] = past_lens[b] + s + delta;
}

__global__ void __launch_bounds__(256) hy4_splice_vision_embeds_k(
    const int32_t* __restrict__ vis_src_idx, // [T] (-1 = text, 0..num_vis-1 = visual)
    const uint4*   __restrict__ vis_u4,      // [num_vis, 384]
    uint4*         __restrict__ x_u4,        // [T, 384]
    int T, int num_vis
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int vi = vis_src_idx[t];
    if (vi < 0 || vi >= num_vis) return;
    const uint4* src = vis_u4 + static_cast<int64_t>(vi) * 384;
    uint4* dst       = x_u4   + static_cast<int64_t>(t)  * 384;
    for (int i = threadIdx.x; i < 384; i += 256) {
        dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(256) hy4_rmsnorm_add_inplace_k(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16*       __restrict__ dst_res,
    int D, float eps
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ BlockSumScratch smem;
    const __nv_bfloat16* sr = src + static_cast<int64_t>(t) * D;
    __nv_bfloat16* dr = dst_res + static_cast<int64_t>(t) * D;
    float sq = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = __bfloat162float(sr[c]);
        sq += v * v;
    }
    float inv = rsqrtf(block_sum_256(sq, smem) / static_cast<float>(D) + eps);
    for (int c = tid; c < D; c += 256) {
        float n = bf16_round_f32(__bfloat162float(sr[c]) * inv * __bfloat162float(w[c]));
        dr[c] = __float2bfloat16(__bfloat162float(dr[c]) + n);
    }
}

__global__ void __launch_bounds__(256) hy4_gather_state_rows_k(
    const __nv_bfloat16* __restrict__ table,
    const int32_t*       __restrict__ indices,
    __nv_bfloat16*       __restrict__ out,
    int D
) {
    const int b = blockIdx.x;
    const int idx = indices[b];
    if (idx < 0) return;
    const uint4* src = reinterpret_cast<const uint4*>(table + static_cast<int64_t>(idx) * D);
    uint4*       dst = reinterpret_cast<uint4*>(out + static_cast<int64_t>(b) * D);
    const int vec = D >> 3;
    for (int i = threadIdx.x; i < vec; i += 256) dst[i] = src[i];
}

// Lossless W=8 Speculative Verify Kernel (1 CTA of 512 threads per request b=0..B-1!)
// Vectorized float4 loads + 16-warp shuffle reduction + single-pass greedy fast-path!
__global__ void __launch_bounds__(512, 1) hy4_verify_w8_k(
    const float*        __restrict__ logits_f32,  // [B, 8, V]
    const int32_t*      __restrict__ verify_toks, // [B, 8] (0=bonus, 1..7=drafts)
    const Hy4SampleCfg* __restrict__ cfg,         // [B]
    const int32_t*      __restrict__ step,        // [B]
    Hy4VerifyOut*       __restrict__ out,         // [B]
    int V, const int32_t* __restrict__ verify_len // optional [B]
) {
    const int L = verify_len ? verify_len[blockIdx.x] : 8;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const Hy4SampleCfg c = cfg[b];
    const bool greedy = (c.temperature <= 1e-5f);
    const bool need_lse = (!greedy || c.return_logprobs > 0);
    const float inv_temp = greedy ? 1.0f : (1.0f / c.temperature);
    const int v4 = V >> 2;

    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];
    __shared__ float s_bcast[2];
    __shared__ int32_t s_argmax;
    __shared__ int s_stop;
    if (tid == 0) {
        s_stop = 0;
        out[b].num_accepted = 1;
    }
    __syncthreads();

    for (int k = 0; k < 8; ++k) {
        if (s_stop) break;
        const float* row = logits_f32 + (static_cast<int64_t>(b) * 8 + k) * V;
        const float4* row4 = reinterpret_cast<const float4*>(row);

        // 1. Vectorized float4 exact max & argmax
        float best_v = -1e38f;
        int32_t best_i = 0;
        for (int i = tid; i < v4; i += 512) {
            float4 fv = row4[i];
            int base_i = i * 4;
            if (fv.x > best_v) { best_v = fv.x; best_i = base_i + 0; }
            if (fv.y > best_v) { best_v = fv.y; best_i = base_i + 1; }
            if (fv.z > best_v) { best_v = fv.z; best_i = base_i + 2; }
            if (fv.w > best_v) { best_v = fv.w; best_i = base_i + 3; }
        }
        for (int i = v4 * 4 + tid; i < V; i += 512) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 16) ? s_val[lane] : -1e38f;
            int32_t wi = (lane < 16) ? s_idx[lane] : 0;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                s_bcast[0] = wv;
                s_argmax   = wi;
                if (greedy && !need_lse) {
                    out[b].accepted_tokens[k]   = wi;
                    out[b].accepted_logprobs[k] = 0.0f;
                    out[b].num_accepted = k + 1;
                    if (k + 1 >= L || wi != verify_toks[b * 8 + k + 1]) s_stop = 1;
                }
            }
        }
        __syncthreads();
        if (greedy && !need_lse) continue;

        const float max_l = s_bcast[0];
        const int32_t argmax_id = s_argmax;

        // 2. Vectorized float4 exact log-sum-exp (only when stochastic or logprobs requested!)
        float sum_exp = 0.0f;
        for (int i = tid; i < v4; i += 512) {
            float4 fv = row4[i];
            sum_exp += __expf((fv.x - max_l) * inv_temp)
                     + __expf((fv.y - max_l) * inv_temp)
                     + __expf((fv.z - max_l) * inv_temp)
                     + __expf((fv.w - max_l) * inv_temp);
        }
        for (int i = v4 * 4 + tid; i < V; i += 512) {
            sum_exp += __expf((row[i] - max_l) * inv_temp);
        }
        sum_exp = warp_sum(sum_exp);
        if (lane == 0) s_val[wid] = sum_exp;
        __syncthreads();
        if (wid == 0) {
            float wt = (lane < 16) ? s_val[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) wt += __shfl_xor_sync(0xffffffffu, wt, off);
            if (lane == 0) s_bcast[1] = fmaxf(wt, 1e-30f);
        }
        __syncthreads();
        const float total_exp = s_bcast[1];
        const float lse = max_l * inv_temp + logf(total_exp);

        if (greedy) {
            if (tid == 0) {
                const float lp = max_l * inv_temp - lse;
                out[b].accepted_tokens[k]   = argmax_id;
                out[b].accepted_logprobs[k] = lp;
                if (c.return_logprobs > 0) {
                    out[b].top_ids[k][0]      = argmax_id;
                    out[b].top_logprobs[k][0] = lp;
                }
                out[b].num_accepted = k + 1;
                if (k + 1 >= L || argmax_id != verify_toks[b * 8 + k + 1]) {
                    s_stop = 1;
                }
            }
            __syncthreads();
        } else {
            uint64_t s0 = c.seed ^ (static_cast<uint64_t>(step[b] + k) * 0x9E3779B97F4A7C15ULL)
                        ^ (static_cast<uint64_t>(b) * 0xBF58476D1CE4E5B9ULL);
            const int32_t draft_tok = (k + 1 < L) ? verify_toks[b * 8 + k + 1] : -1;
            int accept_d = 0;
            if (k + 1 < L && draft_tok >= 0 && draft_tok < V) {
                float p_d = __expf(row[draft_tok] * inv_temp - lse);
                uint64_t z = s0 ^ 0xD1B54A32D192ED03ULL;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z = z ^ (z >> 31);
                float u_acc = static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
                accept_d = (u_acc < p_d) ? 1 : 0;
            }
            if (accept_d) {
                if (tid == 0) {
                    const float lp = row[draft_tok] * inv_temp - lse;
                    out[b].accepted_tokens[k]   = draft_tok;
                    out[b].accepted_logprobs[k] = lp;
                    if (c.return_logprobs > 0) {
                        out[b].top_ids[k][0]      = argmax_id;
                        out[b].top_logprobs[k][0] = max_l * inv_temp - lse;
                    }
                    out[b].num_accepted = k + 1;
                }
                __syncthreads();
            } else {
                float best_g = -1e38f;
                int32_t best_gi = argmax_id;
                for (int i = tid; i < V; i += 512) {
                    if (k + 1 < L && i == draft_tok) continue;
                    uint64_t z = s0 + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                    z = z ^ (z >> 31);
                    float u = fminf(fmaxf(static_cast<float>(z >> 40) * (1.0f / 16777216.0f), 1e-7f), 1.0f - 1e-7f);
                    float score = (row[i] - max_l) * inv_temp - logf(-logf(u));
                    if (score > best_g) { best_g = score; best_gi = i; }
                }
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, best_gi, off);
                    if (ov > best_g) { best_g = ov; best_gi = oi; }
                }
                if (lane == 0) { s_val[wid] = best_g; s_idx[wid] = best_gi; }
                __syncthreads();
                if (wid == 0) {
                    float wv = (lane < 16) ? s_val[lane] : -1e38f;
                    int32_t wi = (lane < 16) ? s_idx[lane] : argmax_id;
                    #pragma unroll
                    for (int off = 8; off >= 1; off >>= 1) {
                        float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                        int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                        if (ov > wv) { wv = ov; wi = oi; }
                    }
                    if (lane == 0) {
                        out[b].accepted_tokens[k]   = wi;
                        out[b].accepted_logprobs[k] = row[wi] * inv_temp - lse;
                        if (c.return_logprobs > 0) {
                            out[b].top_ids[k][0]      = argmax_id;
                            out[b].top_logprobs[k][0] = max_l * inv_temp - lse;
                        }
                        out[b].num_accepted = k + 1;
                        s_stop = 1;
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Commit accepted DFly2.1 target_h, target_topk[0..4], and 30L SWA verify KV in ONE single GPU launch!
// grid.x = B, grid.y = 36 (y=0: target_h; y=1..5: topk[0..4]; y=6..35: SWA layers 0..29!)
__global__ void __launch_bounds__(256) hy4_verify_commit_states_k(
    const Hy4VerifyOut*  __restrict__ d_vout,
    const int32_t*       __restrict__ d_state_slots,
    const int32_t*       __restrict__ d_past_lens,
    const __nv_bfloat16* __restrict__ d_verify_final_h, // [B, 8, 3072]
    __nv_bfloat16*       __restrict__ d_dfly_target_h,  // [max_state_slots, 3072]
    const int32_t*       __restrict__ d_verify_topk,    // [5, B, 8, 2048]
    const int32_t*       __restrict__ d_verify_tlen,    // [5, B, 8]
    int32_t*             __restrict__ d_dfly_topk,      // [5, max_state_slots, 2048]
    int32_t*             __restrict__ d_dfly_tlen,      // [5, max_state_slots]
    const __nv_bfloat16* __restrict__ d_swa_verify_kv,  // [30, B, 8, 576]
    __nv_bfloat16* const* __restrict__ d_swa_rings_ptr, // [30] -> [max_state_slots, 512, 576]
    int B, int max_state_slots
) {
    const int b = blockIdx.x;
    const int kind = blockIdx.y;
    const int sslot = d_state_slots[b];
    if (sslot < 0 || sslot >= max_state_slots) return;
    const int n_acc = max(1, min(d_vout[b].num_accepted, 8));
    const int last_slot = n_acc - 1;

    if (kind == 0) {
        // Copy verify_final_h[b, last_slot, 3072] -> dfly_target_h[sslot, 3072]
        const uint4* src = reinterpret_cast<const uint4*>(d_verify_final_h + (static_cast<int64_t>(b) * 8 + last_slot) * 3072);
        uint4*       dst = reinterpret_cast<uint4*>(d_dfly_target_h + static_cast<int64_t>(sslot) * 3072);
        for (int i = threadIdx.x; i < 384; i += 256) dst[i] = src[i];
    } else if (kind >= 1 && kind <= 5) {
        int di = kind - 1;
        const int32_t* src = d_verify_topk + ((static_cast<int64_t>(di) * B + b) * 8 + last_slot) * 2048;
        int32_t*       dst = d_dfly_topk   + (static_cast<int64_t>(di) * max_state_slots + sslot) * 2048;
        for (int i = threadIdx.x; i < 2048; i += 256) dst[i] = src[i];
        if (threadIdx.x == 0) {
            d_dfly_tlen[di * max_state_slots + sslot] = d_verify_tlen[(di * B + b) * 8 + last_slot];
        }
    } else {
        int si = kind - 6; // 0..29
        int past = d_past_lens[b];
        __nv_bfloat16* ring = d_swa_rings_ptr[si];
        for (int w = 0; w < n_acc; ++w) {
            int ring_off = (past + w) & (models::HY4_SWA_WINDOW - 1);
            const uint4* src = reinterpret_cast<const uint4*>(
                d_swa_verify_kv + ((static_cast<int64_t>(si) * B + b) * 8 + w) * 576
            );
            uint4* dst = reinterpret_cast<uint4*>(
                ring + (static_cast<int64_t>(sslot) * models::HY4_SWA_WINDOW + ring_off) * 576
            );
            if (threadIdx.x < 72) dst[threadIdx.x] = src[threadIdx.x];
        }
    }
}

__global__ void __launch_bounds__(256) hy4_copy_prefill_dfly_topk_k(
    const int32_t* __restrict__ src_row, const int32_t* __restrict__ src_len,
    int32_t* __restrict__ dst_row, int32_t* __restrict__ dst_len
) {
    for (int i = threadIdx.x; i < 2048; i += 256) dst_row[i] = src_row[i];
    if (threadIdx.x == 0) *dst_len = *src_len;
}

} // anonymous namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void hy4_ihc_expand_sm120(const __nv_bfloat16* x_in, __nv_bfloat16* res_4, int T, cudaStream_t stream) {
    if (T <= 0) return;
    int64_t total = static_cast<int64_t>(T) * 384;
    hy4_ihc_expand_k<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_in), reinterpret_cast<uint4*>(res_4), T
    );
}

static inline int hy4_ihc_smallt_splits(int T) {
    if (T <= 4)  return 48;  // 48..192 CTAs (256B coalesced half-warp float4!)
    if (T <= 8)  return 24;  // 120..192 CTAs
    return 12;               // 108..192 CTAs (T > 16 goes directly to 768t zero-atomic hy4_ihc_fused_k!)
}

void hy4_ihc_pre_norm_sm120(
    const __nv_bfloat16* res_4, const models::Hy4HcWeights& hc, const __nv_bfloat16* rms_w,
    __nv_bfloat16* y_out, float* post_g, int T, float rms_eps, cudaStream_t stream
) {
    if (T <= 0) return;
    if (T <= HY4_IHC_MAX_SMALL_T) {
        int ks = hy4_ihc_smallt_splits(T);
        hy4_ihc_splitk_smallt_k<false, false><<<dim3(ks, T, 1), 128, 0, stream>>>(
            nullptr, nullptr, nullptr, const_cast<__nv_bfloat16*>(res_4),
            hc.fn, hc.scale, hc.base, rms_w, y_out, post_g, ks, rms_eps
        );
    } else if (T >= 512) {
        hy4_ihc_fused_prefill_k<4, false, false><<<(T + 3) / 4, 384, 0, stream>>>(
            nullptr, nullptr, nullptr, const_cast<__nv_bfloat16*>(res_4),
            hc.fn, hc.scale, hc.base, rms_w, y_out, post_g, T, rms_eps
        );
    } else {
        hy4_ihc_fused_k<false, false><<<T, 768, 0, stream>>>(
            nullptr, nullptr, nullptr, const_cast<__nv_bfloat16*>(res_4),
            hc.fn, hc.scale, hc.base, rms_w, y_out, post_g, rms_eps
        );
    }
}

void hy4_ihc_post_sm120(
    const __nv_bfloat16* sub_out, const __nv_bfloat16* out_norm, const float* post_g,
    __nv_bfloat16* res_4, int T, float rms_eps, cudaStream_t stream
) {
    if (T <= 0) return;
    if (out_norm) {
        hy4_ihc_post_k<true><<<T, 256, 0, stream>>>(sub_out, out_norm, post_g, res_4, rms_eps);
    } else {
        hy4_ihc_post_k<false><<<T, 256, 0, stream>>>(sub_out, nullptr, post_g, res_4, rms_eps);
    }
}

void hy4_ihc_post_pre_norm_sm120(
    const __nv_bfloat16* sub_out, const __nv_bfloat16* out_norm, const float* post_g,
    __nv_bfloat16* res_4, const models::Hy4HcWeights& next_hc, const __nv_bfloat16* next_rms_w,
    __nv_bfloat16* next_y, float* next_post, int T, float rms_eps, cudaStream_t stream
) {
    if (T <= 0) return;
    if (T <= HY4_IHC_MAX_SMALL_T) {
        int ks = hy4_ihc_smallt_splits(T);
        if (out_norm) {
            hy4_ihc_splitk_smallt_k<true, true><<<dim3(ks, T, 1), 128, 0, stream>>>(
                sub_out, out_norm, post_g, res_4, next_hc.fn, next_hc.scale, next_hc.base, next_rms_w, next_y, next_post, ks, rms_eps
            );
        } else {
            hy4_ihc_splitk_smallt_k<true, false><<<dim3(ks, T, 1), 128, 0, stream>>>(
                sub_out, nullptr, post_g, res_4, next_hc.fn, next_hc.scale, next_hc.base, next_rms_w, next_y, next_post, ks, rms_eps
            );
        }
        return;
    }
    if (T >= 512) {
        if (out_norm) {
            hy4_ihc_fused_prefill_k<4, true, true><<<(T + 3) / 4, 384, 0, stream>>>(
                sub_out, out_norm, post_g, res_4, next_hc.fn, next_hc.scale, next_hc.base, next_rms_w, next_y, next_post, T, rms_eps
            );
        } else {
            hy4_ihc_fused_prefill_k<4, true, false><<<(T + 3) / 4, 384, 0, stream>>>(
                sub_out, nullptr, post_g, res_4, next_hc.fn, next_hc.scale, next_hc.base, next_rms_w, next_y, next_post, T, rms_eps
            );
        }
        return;
    }
    if (out_norm) {
        hy4_ihc_fused_k<true, true><<<T, 768, 0, stream>>>(
            sub_out, out_norm, post_g, res_4, next_hc.fn, next_hc.scale, next_hc.base, next_rms_w, next_y, next_post, rms_eps
        );
    } else {
        hy4_ihc_fused_k<true, false><<<T, 768, 0, stream>>>(
            sub_out, nullptr, post_g, res_4, next_hc.fn, next_hc.scale, next_hc.base, next_rms_w, next_y, next_post, rms_eps
        );
    }
}

void hy4_ihc_head_norm_sm120(
    const __nv_bfloat16* res_4, const float* head_fn, const float* head_sc, const float* head_bs,
    const __nv_bfloat16* final_ln, __nv_bfloat16* y_out, int T, float rms_eps, cudaStream_t stream
) {
    if (T <= 0) return;
    hy4_ihc_head_norm_k<<<T, 256, 0, stream>>>(res_4, head_fn, head_sc, head_bs, final_ln, y_out, rms_eps);
}

void hy4_engram_lookup_norm_sm120(
    const __nv_bfloat16* raw_rows, const int64_t* hashes, const __nv_bfloat16* lookup_gamma,
    __nv_bfloat16* out_1536, int T, cudaStream_t stream
) {
    if (T <= 0) return;
    int warps = T * 16;
    int blocks = (warps + 3) / 4;
    hy4_engram_lookup_norm_k<<<blocks, 128, 0, stream>>>(raw_rows, hashes, lookup_gamma, out_1536, T);
}

void hy4_engram_combine_sm120(
    const __nv_bfloat16* kv_5x3072, const int64_t* hashes, const __nv_bfloat16* norm_key,
    const __nv_bfloat16* norm_query, const __nv_bfloat16* pre_gamma, const __nv_bfloat16* hc_scales,
    __nv_bfloat16* res_4, int T, cudaStream_t stream
) {
    if (T <= 0) return;
    hy4_engram_combine_k<<<T, 256, 0, stream>>>(kv_5x3072, hashes, norm_key, norm_query, pre_gamma, hc_scales, res_4);
}

static inline int hy4_mxfp8_choose_splitk(int64_t N, int64_t K, int M, bool has_scratch) {
    if (!has_scratch) return 1;
    const bool use_n32 = (M > 32) && ((N % 32) == 0);
    const int64_t grid_x = N / (use_n32 ? 32 : 16);
    if (grid_x > HY4_MXFP8_SK_MAX_NTILES) return 1; // N > 4096 (N16) or > 8192 (N32) -> already >= 256 CTAs!
    const int64_t k128 = K >> 7;
    // For M <= 16 (4-warp K-split inside CTA), split_k=6 on N=1536, K=3072 gives 576 CTAs!
    if (M <= 16) {
        if (grid_x <= 128 && k128 >= 24) return 6;
        if (k128 >= 16) return 4;
        if (k128 >= 12) return 3;
        if (k128 >= 8)  return 2;
        return 1;
    }
    // For 17 <= M <= 128 (SMEM-cooperative 4 M-warps), saturate 3 CTAs/SM = 564 CTAs on 188 SMs!
    if (use_n32) {
        if (grid_x <= 128 && k128 >= 64) return 6; // 576 CTAs (3.06 CTAs/SM) on o_proj K=16384!
        if (grid_x <= 64  && k128 >= 24) return 6; // 288 CTAs on N=1536, K=3072
        if (grid_x <= 128 && k128 >= 16) return 4; // 384 CTAs
        if (k128 >= 12) return 3;
        if (k128 >= 8)  return 2;
        return 1;
    }
    if (k128 >= 64) return 4; // 768 CTAs (4.08 CTAs/SM), 32 k128-tiles per split!
    if (grid_x <= 128 && k128 >= 16) return 4; // 384 CTAs
    if (k128 >= 12) return 3; // 576 CTAs
    if (k128 >= 8)  return 2;
    return 1;
}

// CTAs that share the n_slices partial sums of one output tile (17 <= M <= 128).
// Must divide n_slices. Measured on 188 SMs: up to K = 3072 a cross-CTA reduction
// costs more than the extra CTAs save. On o_proj, 6 slices on 96 tiles are 576 CTAs,
// 12 more than fit in one wave at 3 per SM.
static int hy4_mxfp8_cta_split(int64_t K, int M, int n_slices) {
    if (K <= 1536 || (K <= 3072 && M > 32)) return 1;
    if (M > 32 && M <= 64 && n_slices == 6) return 3;
    return n_slices;
}

template <bool X_SF_SWIZZLED>
static void launch_mxfp8_w8a8_mxf8tc(
    const uint8_t* x_q, const uint8_t* x_sf,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* dst, float* part_buf,
    bool fuse_sigmoid_mul, int M, int split_k, bool align, cudaStream_t stream
) {
    const int64_t N = w.N;
    const int64_t K = w.K;
    const bool use_n32 = (M > 32) && ((N % 32) == 0);
    const int grid_x = static_cast<int>(N / (use_n32 ? 32 : 16));
    const int grid_z = (M <= 64) ? 1 : ((M + 63) / 64);
    const int k128 = static_cast<int>(K >> 7);
    // The aligned walk assumes that every slice holds at least one tile.
    const bool aligned = align && M > 16 &&
                         (split_k - 1) * ((k128 + split_k - 1) / split_k) < k128;
    const int ctas = aligned ? hy4_mxfp8_cta_split(K, M, split_k) : split_k;
    dim3 grid(grid_x, ctas, grid_z);

    auto dispatch_slices = [&](auto tag_sk, auto tag_sig, auto tag_al) {
        constexpr bool SK  = decltype(tag_sk)::value;
        constexpr bool SIG = decltype(tag_sig)::value;
        constexpr bool AL  = decltype(tag_al)::value;
        if (M <= 8) {
            hy4_mxfp8_gemv_w8a8_mxf8tc_k<1, SK, SIG, X_SF_SWIZZLED><<<grid, 128, 0, stream>>>(
                x_q, x_sf, w.qdata, w.sf_swiz, dst, part_buf, M, (int)N, (int)K, split_k
            );
        } else if (M <= 16) {
            hy4_mxfp8_gemv_w8a8_mxf8tc_k<2, SK, SIG, X_SF_SWIZZLED><<<grid, 128, 0, stream>>>(
                x_q, x_sf, w.qdata, w.sf_swiz, dst, part_buf, M, (int)N, (int)K, split_k
            );
        } else if (M <= 32) {
            hy4_mxfp8_gemm_w8a8_mxf8tc_smem_k<32, 1, SK, SIG, X_SF_SWIZZLED, AL><<<grid, 128, 0, stream>>>(
                x_q, x_sf, w.qdata, w.sf_swiz, dst, part_buf, M, (int)N, (int)K, ctas, split_k
            );
        } else if (use_n32) {
            hy4_mxfp8_gemm_w8a8_mxf8tc_smem_k<64, 2, SK, SIG, X_SF_SWIZZLED, AL><<<grid, 256, 0, stream>>>(
                x_q, x_sf, w.qdata, w.sf_swiz, dst, part_buf, M, (int)N, (int)K, ctas, split_k
            );
        } else {
            hy4_mxfp8_gemm_w8a8_mxf8tc_smem_k<64, 1, SK, SIG, X_SF_SWIZZLED, AL><<<grid, 128, 0, stream>>>(
                x_q, x_sf, w.qdata, w.sf_swiz, dst, part_buf, M, (int)N, (int)K, ctas, split_k
            );
        }
    };
    auto dispatch = [&](auto tag_sk, auto tag_sig) {
        if (aligned) dispatch_slices(tag_sk, tag_sig, std::true_type{});
        else         dispatch_slices(tag_sk, tag_sig, std::false_type{});
    };
    if (ctas > 1) {
        if (fuse_sigmoid_mul) dispatch(std::true_type{},  std::true_type{});
        else                  dispatch(std::true_type{},  std::false_type{});
    } else {
        if (fuse_sigmoid_mul) dispatch(std::false_type{}, std::true_type{});
        else                  dispatch(std::false_type{}, std::false_type{});
    }
}

void hy4_mxfp8_linear_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* x_bf16,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* y_out,
    __nv_bfloat16* mul_sigmoid_inplace,
    int M,
    Hy4Mxfp8Scratch& scratch,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const int64_t N = w.N;
    const int64_t K = w.K;
    if (M == 1) {
        __nv_bfloat16* dst = mul_sigmoid_inplace ? mul_sigmoid_inplace : y_out;
        if (N <= 4096) {
            const bool use_3w = (K == 1536 || K == 3072);
            if (mul_sigmoid_inplace) {
                if (use_3w) {
                    hy4_mxfp8_gemv_w8a16_m1_1row_k<true, false, false, 3><<<static_cast<int>(N), 96, 0, stream>>>(
                        x_bf16, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, dst, (int)N, (int)K
                    );
                } else {
                    hy4_mxfp8_gemv_w8a16_m1_1row_k<true, false, false, 4><<<static_cast<int>(N), 128, 0, stream>>>(
                        x_bf16, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, dst, (int)N, (int)K
                    );
                }
            } else {
                if (use_3w) {
                    hy4_mxfp8_gemv_w8a16_m1_1row_k<false, false, false, 3><<<static_cast<int>(N), 96, 0, stream>>>(
                        x_bf16, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, dst, (int)N, (int)K
                    );
                } else {
                    hy4_mxfp8_gemv_w8a16_m1_1row_k<false, false, false, 4><<<static_cast<int>(N), 128, 0, stream>>>(
                        x_bf16, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, dst, (int)N, (int)K
                    );
                }
            }
        } else {
            const int grid = static_cast<int>((N + 3) / 4);
            if (mul_sigmoid_inplace) {
                hy4_mxfp8_gemv_w8a16_m1_k<true><<<grid, 128, 0, stream>>>(
                    x_bf16, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, dst, (int)N, (int)K
                );
            } else {
                hy4_mxfp8_gemv_w8a16_m1_k<false><<<grid, 128, 0, stream>>>(
                    x_bf16, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, dst, (int)N, (int)K
                );
            }
        }
        return;
    }

    // Native SM120 Split-K MXFP8 Tensor Core path for 2 <= M <= 128 (eliminates Grid=24/96 SM starvation!):
    //   - 17 <= M <= 128: ALWAYS native mxf8f6f4 W8A8 Split-K (exact W8A8 semantics, 384-1152 CTAs -> 80-90%+ DRAM BW!)
    //   - 2  <= M <= 16:  DEFAULT Lock-Free Split-K W8A16 BF16-TC (faster: 8.2us vs 9.0us AND 4/4 Top-1 audit-bf16!)
    //                     (override via MAGNON_HY4_MXFP8_SMALLM_W8A8=1 for W8A8 A/B testing)
    static const int smallm_w8a8 = []() {
        const char* e = std::getenv("MAGNON_HY4_MXFP8_SMALLM_W8A8");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    if (M <= 128 && (N % 16 == 0) && (K % 128 == 0) && scratch.x_q != nullptr && scratch.x_sf != nullptr) {
        __nv_bfloat16* dst = mul_sigmoid_inplace ? mul_sigmoid_inplace : y_out;
        const int split_k = hy4_mxfp8_choose_splitk(N, K, M, true);
        if (M > 16 || smallm_w8a8) {
            quantize_bf16_to_mxfp8_linear_sm120(x_bf16, scratch.x_q, scratch.x_sf, M, K, stream);
            const size_t xq_bytes = (static_cast<size_t>(M) * static_cast<size_t>(K) + 255ULL) & ~255ULL;
            float* part_buf = reinterpret_cast<float*>(scratch.x_q + xq_bytes);
            launch_mxfp8_w8a8_mxf8tc<false>(
                scratch.x_q, scratch.x_sf, w, dst, part_buf,
                mul_sigmoid_inplace != nullptr, M, split_k, scratch.align, stream
            );
            return;
        }
        // Lock-free Split-K W8A16 fallback for M <= 16 (0 activation quant error, 384-1152 CTAs, 0 memset!)
        const int grid_x = static_cast<int>(N / 16);
        dim3 grid(grid_x, split_k, 1);
        float* part_buf = reinterpret_cast<float*>(scratch.x_q);
        if (split_k > 1) {
            if (mul_sigmoid_inplace) {
                if (M <= 8) hy4_mxfp8_gemv_w8a16_bf16tc_k<1, true, true><<<grid, 128, 0, stream>>>(x_bf16, w.qdata, w.sf_swiz, dst, part_buf, M, (int)N, (int)K, split_k);
                else        hy4_mxfp8_gemv_w8a16_bf16tc_k<2, true, true><<<grid, 128, 0, stream>>>(x_bf16, w.qdata, w.sf_swiz, dst, part_buf, M, (int)N, (int)K, split_k);
            } else {
                if (M <= 8) hy4_mxfp8_gemv_w8a16_bf16tc_k<1, true, false><<<grid, 128, 0, stream>>>(x_bf16, w.qdata, w.sf_swiz, dst, part_buf, M, (int)N, (int)K, split_k);
                else        hy4_mxfp8_gemv_w8a16_bf16tc_k<2, true, false><<<grid, 128, 0, stream>>>(x_bf16, w.qdata, w.sf_swiz, dst, part_buf, M, (int)N, (int)K, split_k);
            }
        } else if (mul_sigmoid_inplace) {
            if (M <= 8) hy4_mxfp8_gemv_w8a16_bf16tc_k<1, false, true><<<grid, 128, 0, stream>>>(x_bf16, w.qdata, w.sf_swiz, dst, nullptr, M, (int)N, (int)K, 1);
            else        hy4_mxfp8_gemv_w8a16_bf16tc_k<2, false, true><<<grid, 128, 0, stream>>>(x_bf16, w.qdata, w.sf_swiz, dst, nullptr, M, (int)N, (int)K, 1);
        } else {
            if (M <= 8) hy4_mxfp8_gemv_w8a16_bf16tc_k<1, false, false><<<grid, 128, 0, stream>>>(x_bf16, w.qdata, w.sf_swiz, dst, nullptr, M, (int)N, (int)K, 1);
            else        hy4_mxfp8_gemv_w8a16_bf16tc_k<2, false, false><<<grid, 128, 0, stream>>>(x_bf16, w.qdata, w.sf_swiz, dst, nullptr, M, (int)N, (int)K, 1);
        }
        return;
    }

    // High-batch (M > 128) Native SM120 cuBLASLt MXFP8 W8A8 Tensor Core with Top-16 autotuning!
    const int64_t M_aligned = (static_cast<int64_t>(M) + 15) & ~15LL;
    quantize_bf16_to_mxfp8_sm120(x_bf16, scratch.x_q, scratch.x_sf, M, K, stream);
    if (M_aligned > M) {
        cudaMemsetAsync(scratch.x_q + static_cast<int64_t>(M) * K, 0,
                        static_cast<size_t>(M_aligned - M) * static_cast<size_t>(K), stream);
    }
    const LtPlan& plan = get_lt_plan(
        streams, M_aligned, N, K, 0,
        w.qdata, scratch.x_q, y_out, w.sf_swiz, scratch.x_sf, nullptr, stream
    );
    cublasLtMatmulDesc_t desc = get_mxfp8_desc();
    const void* sA = w.sf_swiz;
    const void* sB = scratch.x_sf;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        streams.cublaslt, desc, &alpha,
        w.qdata, plan.layA, scratch.x_q, plan.layB,
        &beta, y_out, plan.layC, y_out, plan.layC,
        plan.has_algo ? &plan.algo : nullptr,
        streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "hy4_mxfp8_linear cublasLtMatmul failed (st=%d M=%d M_aligned=%lld N=%lld K=%lld)",
                      (int)st, M, (long long)M_aligned, (long long)N, (long long)K);
        throw std::runtime_error(buf);
    }
    if (mul_sigmoid_inplace) {
        hy4_sigmoid_mul_inplace_sm120(mul_sigmoid_inplace, y_out, static_cast<int64_t>(M) * N, stream);
    }
}

static void run_mxfp8_cublaslt_prequant(
    hal::StreamPool& streams,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* y_out,
    int M,
    Hy4Mxfp8Scratch& scratch,
    cudaStream_t stream
) {
    const int64_t N = w.N;
    const int64_t K = w.K;
    if (M <= 128 && (N % 16 == 0) && (K % 128 == 0)) {
        const int split_k = hy4_mxfp8_choose_splitk(N, K, M, true);
        const size_t xq_bytes = (static_cast<size_t>((M + 15) & ~15) * static_cast<size_t>(K) + 255ULL) & ~255ULL;
        float* part_buf = reinterpret_cast<float*>(scratch.x_q + xq_bytes);
        launch_mxfp8_w8a8_mxf8tc<true>(
            scratch.x_q, scratch.x_sf, w, y_out, part_buf, false, M, split_k, scratch.align, stream
        );
        return;
    }
    const int64_t M_aligned = (static_cast<int64_t>(M) + 15) & ~15LL;
    const LtPlan& plan = get_lt_plan(
        streams, M_aligned, N, K, 0,
        w.qdata, scratch.x_q, y_out, w.sf_swiz, scratch.x_sf, nullptr, stream
    );
    cublasLtMatmulDesc_t desc = get_mxfp8_desc();
    const void* sA = w.sf_swiz;
    const void* sB = scratch.x_sf;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        streams.cublaslt, desc, &alpha,
        w.qdata, plan.layA, scratch.x_q, plan.layB,
        &beta, y_out, plan.layC, y_out, plan.layC,
        plan.has_algo ? &plan.algo : nullptr,
        streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "hy4_mxfp8_prequant cublasLtMatmul failed (st=%d M=%d N=%lld K=%lld)",
                      (int)st, M, (long long)N, (long long)K);
        throw std::runtime_error(buf);
    }
}

void hy4_mxfp8_linear_prequant_sm120(
    hal::StreamPool& streams,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* y_out,
    int M,
    Hy4Mxfp8Scratch& scratch,
    cudaStream_t stream
) {
    if (M <= 0) return;
    run_mxfp8_cublaslt_prequant(streams, w, y_out, M, scratch, stream);
}

void hy4_mxfp8_sigmoid_mul_linear_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* attn_out,
    const __nv_bfloat16* gate,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* y_out,
    int M,
    Hy4Mxfp8Scratch& scratch,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const int64_t K = w.K;
    const int64_t M_aligned   = (static_cast<int64_t>(M) + 15) & ~15LL;
    const int64_t num_cols    = K / 32;
    const int64_t padded_M    = (static_cast<int64_t>(M) + 127) & ~127LL;
    const int64_t padded_cols = (num_cols + 3) & ~3LL;
    const int64_t total_blks  = padded_M * padded_cols;
    const int grid = static_cast<int>((total_blks + 63) / 64);
    hy4_sigmoid_mul_to_mxfp8_k<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(attn_out),
        reinterpret_cast<const uint4*>(gate),
        reinterpret_cast<uint2*>(scratch.x_q),
        scratch.x_sf,
        M, M_aligned, num_cols, padded_M, padded_cols
    );
    run_mxfp8_cublaslt_prequant(streams, w, y_out, M, scratch, stream);
}

void hy4_mxfp8_silu_mul_linear_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* gu_bf16,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* y_out,
    int M,
    Hy4Mxfp8Scratch& scratch,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const int64_t K = w.K;
    const int64_t M_aligned   = (static_cast<int64_t>(M) + 15) & ~15LL;
    const int64_t num_cols    = K / 32;
    const int64_t padded_M    = (static_cast<int64_t>(M) + 127) & ~127LL;
    const int64_t padded_cols = (num_cols + 3) & ~3LL;
    const int64_t total_blks  = padded_M * padded_cols;
    const int grid = static_cast<int>((total_blks + 63) / 64);
    hy4_silu_mul_to_mxfp8_k<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(gu_bf16),
        reinterpret_cast<uint2*>(scratch.x_q),
        scratch.x_sf,
        M, M_aligned, num_cols, padded_M, padded_cols
    );
    run_mxfp8_cublaslt_prequant(streams, w, y_out, M, scratch, stream);
}

void hy4_bf16_linear_strided_x_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* x_bf16,
    int ldX,
    const __nv_bfloat16* w_bf16,
    __nv_bfloat16* y_out,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const LtPlan& plan = get_lt_plan(streams, M, N, K, 1, w_bf16, x_bf16, y_out, nullptr, nullptr, nullptr, stream, ldX);
    cublasLtMatmulDesc_t desc = get_bf16_desc(false);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        streams.cublaslt, desc, &alpha,
        w_bf16, plan.layA, x_bf16, plan.layB,
        &beta, y_out, plan.layC, y_out, plan.layC,
        plan.has_algo ? &plan.algo : nullptr,
        streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "hy4_bf16_linear_strided_x cublasLtMatmul failed (st=%d M=%d N=%d K=%d ldX=%d)",
                      (int)st, M, N, K, ldX);
        throw std::runtime_error(buf);
    }
}

void hy4_moe_dx_3in1_m1_sm120(
    const __nv_bfloat16* x_bf16,
    const models::Hy4Mxfp8Weight& lat_down,
    const models::Hy4Mxfp8Weight& shared_gu,
    const __nv_bfloat16* gate_w,
    __nv_bfloat16* x_lat_out,
    __nv_bfloat16* sh_gu_out,
    __nv_bfloat16* router_logits_out,
    float* routed_f32_zero,
    cudaStream_t stream
) {
    hy4_moe_dx_3in1_m1_k<<<1536 + 3072 + 512, 96, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_bf16),
        reinterpret_cast<const uint4*>(lat_down.qdata), lat_down.sf_swiz,
        reinterpret_cast<const uint4*>(shared_gu.qdata), shared_gu.sf_swiz,
        reinterpret_cast<const uint4*>(gate_w),
        x_lat_out, sh_gu_out, router_logits_out, routed_f32_zero
    );
}

void hy4_mxfp8_silu_linear_add_m1_sm120(
    const __nv_bfloat16* sh_gu_bf16,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* y_inout,
    cudaStream_t stream
) {
    hy4_mxfp8_gemv_w8a16_m1_1row_k<false, false, true, 3, true><<<static_cast<int>(w.N), 96, 0, stream>>>(
        sh_gu_bf16, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, y_inout, (int)w.N, (int)w.K
    );
}

void hy4_mxfp8_linear_f32in_m1_sm120(
    const float* x_f32,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* y_out,
    cudaStream_t stream
) {
    if (w.K == 1536 || w.K == 3072) {
        hy4_mxfp8_gemv_w8a16_m1_1row_k<false, true, false, 3><<<static_cast<int>(w.N), 96, 0, stream>>>(
            x_f32, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, y_out, (int)w.N, (int)w.K
        );
    } else {
        hy4_mxfp8_gemv_w8a16_m1_1row_k<false, true, false, 4><<<static_cast<int>(w.N), 128, 0, stream>>>(
            x_f32, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, y_out, (int)w.N, (int)w.K
        );
    }
}

void hy4_mxfp8_linear_add_m1_sm120(
    const __nv_bfloat16* x_bf16,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* y_inout,
    cudaStream_t stream
) {
    if (w.K == 1536 || w.K == 3072) {
        hy4_mxfp8_gemv_w8a16_m1_1row_k<false, false, true, 3><<<static_cast<int>(w.N), 96, 0, stream>>>(
            x_bf16, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, y_inout, (int)w.N, (int)w.K
        );
    } else {
        hy4_mxfp8_gemv_w8a16_m1_1row_k<false, false, true, 4><<<static_cast<int>(w.N), 128, 0, stream>>>(
            x_bf16, reinterpret_cast<const uint4*>(w.qdata), w.sf_swiz, y_inout, (int)w.N, (int)w.K
        );
    }
}

void hy4_bf16_linear_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* w_bf16,
    const __nv_bfloat16* bias_bf16,
    void* y_out,
    int M, int N, int K,
    bool out_fp32,
    cudaStream_t stream
) {
    if (M <= 0) return;
    // M == 1 single-pass high-occupancy BF16 GEMV (93-95% GDDR7 BW, zero cuBLASLt splitKreduce launch!)
    // Keep lm_head (out_fp32=true, N=120832) on cuBLASLt which already hits 95.8% DRAM BW (1,638 GB/s)!
    if (M == 1 && !out_fp32 && (K & 7) == 0 && N <= 32768) {
        const int K_u4 = K >> 3;
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(y_out);
        if (N <= 4096) {
            if (bias_bf16) {
                hy4_bf16_gemv_m1_k<true, true><<<N, 128, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x_bf16), reinterpret_cast<const uint4*>(w_bf16),
                    bias_bf16, dst, N, K_u4
                );
            } else {
                hy4_bf16_gemv_m1_k<true, false><<<N, 128, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x_bf16), reinterpret_cast<const uint4*>(w_bf16),
                    nullptr, dst, N, K_u4
                );
            }
        } else {
            const int grid = (N + 3) / 4;
            if (bias_bf16) {
                hy4_bf16_gemv_m1_k<false, true><<<grid, 128, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x_bf16), reinterpret_cast<const uint4*>(w_bf16),
                    bias_bf16, dst, N, K_u4
                );
            } else {
                hy4_bf16_gemv_m1_k<false, false><<<grid, 128, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x_bf16), reinterpret_cast<const uint4*>(w_bf16),
                    nullptr, dst, N, K_u4
                );
            }
        }
        return;
    }
    int kind = out_fp32 ? 2 : (bias_bf16 ? 3 : 1);
    const LtPlan& plan = get_lt_plan(streams, M, N, K, kind, w_bf16, x_bf16, y_out, nullptr, nullptr, bias_bf16, stream);
    cublasLtMatmulDesc_t desc = get_bf16_desc(kind == 3);
    if (kind == 3) {
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_bf16, sizeof(bias_bf16));
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        streams.cublaslt, desc, &alpha,
        w_bf16, plan.layA, x_bf16, plan.layB,
        &beta, y_out, plan.layC, y_out, plan.layC,
        plan.has_algo ? &plan.algo : nullptr,
        streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "hy4_bf16_linear cublasLtMatmul failed (st=%d M=%d N=%d K=%d kind=%d)",
                      (int)st, M, N, K, kind);
        throw std::runtime_error(buf);
    }
}

void hy4_rmsnorm_sm120(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int T, int D, float eps, cudaStream_t stream) {
    if (T <= 0) return;
    hy4_rmsnorm_k<<<T, 256, 0, stream>>>(x, w, y, D, eps);
}

void hy4_add_rmsnorm_sm120(
    const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* w,
    __nv_bfloat16* out, int T, int D, float eps, cudaStream_t stream
) {
    if (T <= 0) return;
    hy4_add_rmsnorm_k<<<T, 256, 0, stream>>>(a, b, w, out, D, eps);
}

void hy4_silu_mul_sm120(const __nv_bfloat16* gu, __nv_bfloat16* out, int T, int D, float limit, cudaStream_t stream) {
    if (T <= 0) return;
    int64_t tot = static_cast<int64_t>(T) * D;
    hy4_silu_mul_k<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(gu, out, T, D, limit);
}

void hy4_sigmoid_mul_inplace_sm120(__nv_bfloat16* a, const __nv_bfloat16* g, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    int64_t vec_n = (numel >> 3) + 1;
    hy4_sigmoid_mul_inplace_k<<<static_cast<int>((vec_n + 255) / 256), 256, 0, stream>>>(a, g, numel);
}

void hy4_add_inplace_sm120(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    int64_t vec_n = (numel >> 3) + 1;
    hy4_add_inplace_k<<<static_cast<int>((vec_n + 255) / 256), 256, 0, stream>>>(dst, src, numel);
}

void hy4_sample_f32_batch_sm120(
    const float* logits_f32, const Hy4SampleCfg* d_cfg, const int32_t* d_step,
    Hy4SampleOut* d_out, int B, int V, cudaStream_t stream
) {
    if (B <= 0) return;
    hy4_sample_f32_batch_k<<<B, 512, 0, stream>>>(logits_f32, d_cfg, d_step, d_out, V);
}

void hy4_dfly_fuse012_sm120(
    __nv_bfloat16* block_emb, const __nv_bfloat16* fused,
    const __nv_bfloat16* gate0, const __nv_bfloat16* gate1, const __nv_bfloat16* gate2,
    int B, cudaStream_t stream
) {
    if (B <= 0) return;
    int64_t tot = static_cast<int64_t>(B) * 3072;
    hy4_dfly_fuse012_k<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
        block_emb, fused, gate0, gate1, gate2, B
    );
}

void hy4_concat_norm2_sm120(
    const __nv_bfloat16* a, const __nv_bfloat16* wa, int a_row_stride,
    const __nv_bfloat16* b, const __nv_bfloat16* wb,
    __nv_bfloat16* out, int B, int D, float eps, cudaStream_t stream
) {
    if (B <= 0) return;
    hy4_concat_norm2_k<<<B, 256, 0, stream>>>(a, wa, a_row_stride, b, wb, out, D, eps);
}

void hy4_scale_bf16_scalar_sm120(__nv_bfloat16* x, const __nv_bfloat16* d_scale_elem, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    hy4_scale_bf16_scalar_k<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(x, d_scale_elem, numel);
}

void hy4_bf16_add_argmax_sm120(
    const __nv_bfloat16* base_logits, int base_row_stride,
    const __nv_bfloat16* delta_logits, int32_t* out_ids, int out_stride,
    int B, int V, cudaStream_t stream
) {
    if (B <= 0) return;
    hy4_bf16_add_argmax_k<<<B, 512, 0, stream>>>(base_logits, base_row_stride, delta_logits, out_ids, out_stride, V);
}

void hy4_bf16_to_f32_sm120(
    const __nv_bfloat16* src, float* dst, int64_t numel, cudaStream_t stream
) {
    if (numel <= 0) return;
    hy4_bf16_to_f32_k<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(src, dst, numel);
}

void hy4_uva_embed_gather_sm120(
    const __nv_bfloat16* uva_embed_tokens, const int32_t* token_ids, int id_stride,
    __nv_bfloat16* out_bf16, int T, cudaStream_t stream
) {
    if (T <= 0) return;
    hy4_uva_embed_gather_k<<<T, 256, 0, stream>>>(uva_embed_tokens, token_ids, id_stride, out_bf16);
}

void hy4_dfly_prep_block_sm120(
    const int32_t* d_verify_toks, const int32_t* d_past_lens,
    int32_t* out_block_ids, int32_t* out_block_pos, int B, cudaStream_t stream,
    const int32_t* d_mrope_deltas, const int32_t* d_state_slots
) {
    if (B <= 0) return;
    hy4_dfly_prep_block_k<<<(B * 7 + 63) / 64, 64, 0, stream>>>(
        d_verify_toks, d_past_lens, out_block_ids, out_block_pos, B,
        d_mrope_deltas, d_state_slots
    );
}

void hy4_splice_vision_embeds_sm120(
    const int32_t* d_vis_src_idx, const __nv_bfloat16* d_vis_embeds,
    __nv_bfloat16* d_x_hidden, int T, int num_vis, cudaStream_t stream
) {
    if (T <= 0 || num_vis <= 0) return;
    hy4_splice_vision_embeds_k<<<T, 256, 0, stream>>>(
        d_vis_src_idx,
        reinterpret_cast<const uint4*>(d_vis_embeds),
        reinterpret_cast<uint4*>(d_x_hidden),
        T, num_vis
    );
}

void hy4_rmsnorm_add_inplace_sm120(
    const __nv_bfloat16* src, const __nv_bfloat16* w, __nv_bfloat16* dst_res,
    int T, int D, float eps, cudaStream_t stream
) {
    if (T <= 0) return;
    hy4_rmsnorm_add_inplace_k<<<T, 256, 0, stream>>>(src, w, dst_res, D, eps);
}

void hy4_gather_state_rows_sm120(
    const __nv_bfloat16* table, const int32_t* indices, __nv_bfloat16* out,
    int B, int D, cudaStream_t stream
) {
    if (B <= 0) return;
    hy4_gather_state_rows_k<<<B, 256, 0, stream>>>(table, indices, out, D);
}

void hy4_verify_w8_sm120(
    const float* logits_f32, const int32_t* verify_toks,
    const Hy4SampleCfg* d_cfg, const int32_t* d_step,
    Hy4VerifyOut* d_out, int B, int V, cudaStream_t stream, const int32_t* d_verify_len
) {
    if (B <= 0) return;
    hy4_verify_w8_k<<<B, 512, 0, stream>>>(logits_f32, verify_toks, d_cfg, d_step, d_out, V, d_verify_len);
}

__global__ void __launch_bounds__(128) hy4_dfly_confidence_k(
    const __nv_bfloat16* __restrict__ h, int h_stride, const __nv_bfloat16* __restrict__ low,
    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ bias, float* __restrict__ conf
) {
    constexpr int H = models::HY4_HIDDEN, R = models::HY4_DFLY_LC_RANK;
    const int b = blockIdx.x, tid = threadIdx.x;
    __shared__ float s_part[4];
    const __nv_bfloat16* hr = h + static_cast<int64_t>(b) * h_stride;
    const __nv_bfloat16* lr = low + static_cast<int64_t>(b) * R;
    float acc = 0.0f;
    for (int i = tid; i < H; i += 128) acc += __bfloat162float(hr[i]) * __bfloat162float(w[i]);
    for (int i = tid; i < R; i += 128) acc += __bfloat162float(lr[i]) * __bfloat162float(w[H + i]);
    acc = warp_sum(acc);
    if ((tid & 31) == 0) s_part[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float z = s_part[0] + s_part[1] + s_part[2] + s_part[3] + __bfloat162float(*bias);
        conf[b] = 1.0f / (1.0f + __expf(-z));
    }
}

void hy4_dfly_confidence_sm120(
    const __nv_bfloat16* h, int h_stride, const __nv_bfloat16* low,
    const __nv_bfloat16* w, const __nv_bfloat16* bias, float* conf, int B, cudaStream_t stream
) {
    if (B <= 0) return;
    hy4_dfly_confidence_k<<<B, 128, 0, stream>>>(h, h_stride, low, w, bias, conf);
}

__global__ void hy4_dfly_verify_len_k(
    const float* __restrict__ conf, const int32_t* __restrict__ min_len, float tau,
    int32_t* __restrict__ verify_len, int B
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    float joint = 1.0f;
    int len = 1;
    for (int k = 0; k < 7; ++k) {
        joint *= conf[k * B + b];
        if (!(joint >= tau)) break;
        ++len;
    }
    verify_len[b] = max(len, min_len[b]);
}

void hy4_dfly_verify_len_sm120(
    const float* conf, const int32_t* min_len, float tau, int32_t* verify_len, int B, cudaStream_t stream
) {
    if (B <= 0) return;
    hy4_dfly_verify_len_k<<<(B + 31) / 32, 32, 0, stream>>>(conf, min_len, tau, verify_len, B);
}

void hy4_verify_commit_states_sm120(
    const Hy4VerifyOut* d_vout, const int32_t* d_state_slots, const int32_t* d_past_lens,
    const __nv_bfloat16* d_verify_final_h, __nv_bfloat16* d_dfly_target_h,
    const int32_t* d_verify_topk, const int32_t* d_verify_tlen,
    int32_t* d_dfly_topk, int32_t* d_dfly_tlen,
    const __nv_bfloat16* d_swa_verify_kv, __nv_bfloat16* const* d_swa_rings_ptr,
    int B, int max_state_slots, cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(B, 36, 1);
    hy4_verify_commit_states_k<<<grid, 256, 0, stream>>>(
        d_vout, d_state_slots, d_past_lens,
        d_verify_final_h, d_dfly_target_h,
        d_verify_topk, d_verify_tlen, d_dfly_topk, d_dfly_tlen,
        d_swa_verify_kv, d_swa_rings_ptr, B, max_state_slots
    );
}

void hy4_copy_prefill_dfly_topk_sm120(
    const int32_t* src_topk_row, const int32_t* src_len_ptr,
    int32_t* dst_topk_row, int32_t* dst_len_ptr, cudaStream_t stream
) {
    hy4_copy_prefill_dfly_topk_k<<<1, 256, 0, stream>>>(src_topk_row, src_len_ptr, dst_topk_row, dst_len_ptr);
}

} // namespace magnon::sm120
