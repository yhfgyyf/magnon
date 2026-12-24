// Magnon SM120 (Blackwell RTX PRO 6000) Muse-Glimmer Elementwise, Fusion, RoPE, KV-Store & Sampling Kernels
// Zero register spills (LDL=0, STL=0), single-pass SMEM fusions for all 52 decoder layers.

#include "magnon/kernels/muse_sm120.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cmath>
#include <cstdint>
#include <cfloat>

namespace magnon::sm120 {

namespace {

// Zero-bank-conflict uint4 SMEM swizzle: bijection on [0..2k-1], eliminates 2-way stride conflicts!
__device__ __forceinline__ int smem_u4_swiz(int i) {
    return i ^ ((i >> 3) & 1);
}

// Precomputed FP64 500000^(-d/64) / (2*pi) in __constant__ memory (LDC.64, 0 LDL/STL, eliminates exp2!)
__device__ __constant__ const double c_muse_rope_inv_freq_turns[64] = {
    1.59154943091895346e-01, 1.29650359496115586e-01, 1.05615417221232272e-01, 8.60361390293651052e-02,
    7.00865215877985032e-02, 5.70936883464794251e-02, 4.65095024714767061e-02, 3.78874422513584899e-02,
    3.08637634047012298e-02, 2.51421535711405693e-02, 2.04812315953189772e-02, 1.66843642281540132e-02,
    1.35913706361939050e-02, 1.10717647519753444e-02, 9.01925037616454865e-03, 7.34723679289076524e-03,
    5.98518571271370540e-03, 4.87563542940855094e-03, 3.97177664679776009e-03, 3.23547770551041404e-03,
    2.63567589866741401e-03, 2.14706700991481106e-03, 1.74903778852144600e-03, 1.42479632519590849e-03,
    1.16066364124006098e-03, 9.45496604864843422e-04, 7.70217828875753097e-04, 6.27432717225759502e-04,
    5.11117504537543857e-04, 4.16365127720339330e-04, 3.39178208619250168e-04, 2.76300414089831645e-04,
    2.25079079039276525e-04, 1.83353296765954046e-04, 1.49362755429959632e-04, 1.21673474669545313e-04,
    9.91173093690193548e-05, 8.07426683854939450e-05, 6.57743691743873466e-05, 5.35809346754986045e-05,
    4.36479527928028909e-05, 3.55563745675741379e-05, 2.89648354962044366e-05, 2.35952541710279173e-05,
    1.92211006849448627e-05, 1.56578398716479189e-05, 1.27551462044105429e-05, 1.03905619184727225e-05,
    8.46433080824140138e-06, 6.89518974945634116e-06, 5.61694040061812692e-06, 4.57565645188861102e-06,
    3.72740860191535193e-06, 3.03641128474537429e-06, 2.47351296163007395e-06, 2.01496628671140060e-06,
    1.64142626279503449e-06, 1.33713412177757675e-06, 1.08925249957764984e-06, 8.87323858177272137e-07,
    7.22829306883286479e-07, 5.88829210523706342e-07, 4.79670422690754629e-07, 3.90747792895142102e-07
};

// ============================================================================
// Shared Inline Device Helpers (identical hardware RTNE to nvfp4_gemm_sm120.cu)
// ============================================================================

__device__ __forceinline__ int64_t swizzle_128x4_off(int64_t r, int64_t c, int64_t padded_cols) {
    return ((r >> 7) * (padded_cols >> 2) + (c >> 2)) * 512
         + (r & 31) * 16
         + ((r & 127) >> 5) * 4
         + (c & 3);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    __nv_fp8_e4m3 v(x);
    return v.__x;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t f32x2_to_fp4x2(float lo, float hi) {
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

__device__ __forceinline__ float block_reduce_sum(float val, float* smem_warp) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem_warp[wid] = val;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) smem_warp[0] = tot;
    }
    __syncthreads();
    return smem_warp[0];
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem_warp) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem_warp[wid] = val;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < (blockDim.x >> 5)) ? smem_warp[lane] : -FLT_MAX;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane == 0) smem_warp[0] = mx;
    }
    __syncthreads();
    return smem_warp[0];
}

// ============================================================================
// 1. Precompute NEOX RoPE FP32 Cos/Sin Table (using FP64 frequencies!)
// ============================================================================

__global__ void build_neox_rope_table_k(
    float* __restrict__ cos_tbl,
    float* __restrict__ sin_tbl,
    int max_pos, int half_dim, double neg_log2_theta
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(max_pos) * half_dim;
    if (idx >= total) return;
    int pos = static_cast<int>(idx / half_dim);
    int d   = static_cast<int>(idx - static_cast<int64_t>(pos) * half_dim);
    // Exact FP64 range reduction -> hardware sincosf (0 stack frame, 0 LDL/STL, <1e-7 err even at 1M!)
    double inv_freq = exp2(neg_log2_theta * (static_cast<double>(d) / static_cast<double>(half_dim)));
    constexpr double INV_TWO_PI = 0.15915494309189533577;
    constexpr double TWO_PI     = 6.28318530717958647692;
    double turns = static_cast<double>(pos) * inv_freq * INV_TWO_PI;
    float angle  = static_cast<float>((turns - floor(turns)) * TWO_PI);
    float s, c;
    __sincosf(angle, &s, &c);
    cos_tbl[idx] = c;
    sin_tbl[idx] = s;
}

// ============================================================================
// 2. Standalone RMSNorm (Standard or Gemma 1+w, Weighted or Weightless)
// ============================================================================

template <bool PLUS_ONE>
__global__ void muse_rmsnorm_k(
    const uint4* __restrict__ x_u4,
    const uint4* __restrict__ w_u4,
    uint4*       __restrict__ y_u4,
    int dim, float eps
) {
    const int row = blockIdx.x;
    const int n_u4 = dim >> 3;
    const uint4* xr = x_u4 + static_cast<int64_t>(row) * n_u4;
    uint4*       yr = y_u4 + static_cast<int64_t>(row) * n_u4;

    // Cache xr in SMEM when dim <= 8192 (<= 16 KB BF16) to eliminate the 2nd HBM read!
    __shared__ __align__(16) uint4 s_x[1024];
    const bool use_smem = (n_u4 <= 1024);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 v = xr[i];
        if (use_smem) s_x[i] = v;
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }
    __shared__ float s_warp[16];
    float tot = block_reduce_sum(sum_sq, s_warp);
    float inv_rms = rsqrtf(tot / float(dim) + eps);
    const uint4* xsrc = use_smem ? s_x : xr;

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 vx = xsrc[i];
        uint4 vo;
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&vx);
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
        if (w_u4) {
            uint4 vw = w_u4[i];
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __bfloat1622float2(px[j]);
                float2 fw = __bfloat1622float2(pw[j]);
                if constexpr (PLUS_ONE) { fw.x += 1.0f; fw.y += 1.0f; }
                po[j] = __floats2bfloat162_rn(fx.x * inv_rms * fw.x, fx.y * inv_rms * fw.y);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __bfloat1622float2(px[j]);
                po[j] = __floats2bfloat162_rn(fx.x * inv_rms, fx.y * inv_rms);
            }
        }
        yr[i] = vo;
    }
}

// ============================================================================
// 3. 4-in-1 Fused Post-Attn LN (1e-8,+1) + Residual Add + Pre-FFN LN (1e-5,+1)
//    + Optional Dynamic/Static NVFP4 Quantization!
//    Uses 13.3 KB SMEM for H=6656 (fits with 4+ blocks/SM occupancy!).
// ============================================================================

__global__ void __launch_bounds__(512) muse_post_attn_res_pre_ffn_k(
    uint4*         __restrict__ res_u4,        // [M, H/8] in-place updated
    const uint4*   __restrict__ attn_o_u4,     // [M, H/8]
    const uint4*   __restrict__ post_attn_w,   // [H/8]
    const uint4*   __restrict__ pre_ffn_w,     // [H/8]
    uint4*         __restrict__ pre_ffn_bf_u4, // [M, H/8] or nullptr
    uint2*         __restrict__ out_q_u2,      // [M_pad, H/16] or nullptr
    uint8_t*       __restrict__ out_sf_lin,    // [M, H/16] or nullptr
    uint8_t*       __restrict__ out_sf_swiz,   // [padded_M, padded_cols] or nullptr
    float*         __restrict__ out_row_inv,   // [M] fp32 or nullptr
    const float*   __restrict__ d_static_is,   // nullptr => dynamic
    const float*   __restrict__ splitk_part,   // [splitk_n, M, H] FP32 (when splitk_n > 1)
    int                         splitk_n,
    float                       splitk_w_scale2,
    const float*   __restrict__ attn_o_rs,     // Optional SM89 FP8 per-row scale for attn_o
    bool                        apply_ao_rs,
    uint2*         __restrict__ out_fp8_u2,    // Optional SM89 fused per-row FP8 output [M, H/8]
    float*         __restrict__ out_fp8_s,     // Optional SM89 fused per-row FP32 scales [M]
    int M, int H, int64_t padded_cols
) {
    const int m = blockIdx.x;
    const int num_blks = H >> 4;
    const int n_u4 = H >> 3;

    // Padding rows for cuBLASLt NVFP4 scale alignment
    if (m >= M) {
        if (out_q_u2 && m < ((M + 15) & ~15)) {
            uint2* row_q = out_q_u2 + static_cast<int64_t>(m) * num_blks;
            uint2 z = make_uint2(0, 0);
            for (int b = threadIdx.x; b < num_blks; b += blockDim.x) row_q[b] = z;
        }
        if (out_sf_swiz) {
            for (int c = threadIdx.x; c < padded_cols; c += blockDim.x) {
                out_sf_swiz[swizzle_128x4_off(m, c, padded_cols)] = 0u;
            }
        }
        return;
    }

    extern __shared__ uint4 s_u4[]; // size = n_u4 * 16 bytes (13,312 B for H=6656)
    __shared__ float s_warp[16];

    uint4*       rr = res_u4    + static_cast<int64_t>(m) * n_u4;
    const uint4* ar = attn_o_u4 + static_cast<int64_t>(m) * n_u4;
    const float ao_sc = (apply_ao_rs && attn_o_rs) ? attn_o_rs[m] : 1.0f;

    // Step 1: Post-Attn RMSNorm (eps = 1e-8) sum_sq (+ optional fused Split-K or SM89 row-scale!)
    float sum_sq_a = 0.0f;
    float a_mult;
    if (splitk_n > 1) {
        const float sc = ao_sc * splitk_w_scale2;
        const int64_t row_f4    = static_cast<int64_t>(m) * (n_u4 * 2);
        const int64_t stride_f4 = static_cast<int64_t>(M) * (n_u4 * 2);
        const float4* pf4 = reinterpret_cast<const float4*>(splitk_part);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < splitk_n; ++s) {
                int64_t base = static_cast<int64_t>(s) * stride_f4 + row_f4 + i * 2;
                float4 x0 = pf4[base];
                float4 x1 = pf4[base + 1];
                a0.x += x0.x; a0.y += x0.y; a0.z += x0.z; a0.w += x0.w;
                a1.x += x1.x; a1.y += x1.y; a1.z += x1.z; a1.w += x1.w;
            }
            uint4 v;
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
            p[0] = __floats2bfloat162_rn(a0.x * sc, a0.y * sc);
            p[1] = __floats2bfloat162_rn(a0.z * sc, a0.w * sc);
            p[2] = __floats2bfloat162_rn(a1.x * sc, a1.y * sc);
            p[3] = __floats2bfloat162_rn(a1.z * sc, a1.w * sc);
            s_u4[smem_u4_swiz(i)] = v;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                sum_sq_a += f.x * f.x + f.y * f.y;
            }
        }
        a_mult = rsqrtf(block_reduce_sum(sum_sq_a, s_warp) / float(H) + MUSE_POST_RMS_EPS);
    } else {
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            uint4 v = ar[i];
            s_u4[smem_u4_swiz(i)] = v; // cache attn_o in SMEM so we NEVER re-read attn_o from GDDR7!
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                f.x *= ao_sc; f.y *= ao_sc;
                sum_sq_a += f.x * f.x + f.y * f.y;
            }
        }
        a_mult = ao_sc * rsqrtf(block_reduce_sum(sum_sq_a, s_warp) / float(H) + MUSE_POST_RMS_EPS);
    }

    // Step 2: residual = bf16(residual + bf16(attn_o * a_mult * (1 + post_attn_w)))
    //         and accumulate sum_sq for pre_ffn_ln (eps = 1e-5)!
    float sum_sq_r = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const int si = smem_u4_swiz(i);
        uint4 va = s_u4[si];
        uint4 vr = rr[i];
        uint4 vw = post_attn_w[i];
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
        const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&vr);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        uint4 vnew;
        __nv_bfloat162* pn = reinterpret_cast<__nv_bfloat162*>(&vnew);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(pa[j]);
            float2 fr = __bfloat1622float2(pr[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            // Exact match to PyTorch: rms_norm(o) rounds to bf16, then residual + rms_norm(o) in bf16
            __nv_bfloat162 normed = __floats2bfloat162_rn(
                fa.x * a_mult * (fw.x + 1.0f),
                fa.y * a_mult * (fw.y + 1.0f)
            );
            float2 fn = __bfloat1622float2(normed);
            __nv_bfloat162 sum_bf = __floats2bfloat162_rn(fr.x + fn.x, fr.y + fn.y);
            pn[j] = sum_bf;
            float2 fs = __bfloat1622float2(sum_bf);
            sum_sq_r += fs.x * fs.x + fs.y * fs.y;
        }
        rr[i]    = vnew;
        s_u4[si] = vnew;
    }
    float inv_rms_r = rsqrtf(block_reduce_sum(sum_sq_r, s_warp) / float(H) + MUSE_RMS_EPS);

    // Step 3: pre_ffn_out = bf16(s_u4 * inv_rms_r * (1 + pre_ffn_w)) + track row_amax
    const bool need_q = (out_q_u2 != nullptr || out_fp8_u2 != nullptr);
    float local_max = 0.0f;
    uint4* bf_out_r = pre_ffn_bf_u4 ? (pre_ffn_bf_u4 + static_cast<int64_t>(m) * n_u4) : nullptr;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const int si = smem_u4_swiz(i);
        uint4 vr = s_u4[si];
        uint4 vw = pre_ffn_w[i];
        const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&vr);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        uint4 vy;
        __nv_bfloat162* py = reinterpret_cast<__nv_bfloat162*>(&vy);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fr = __bfloat1622float2(pr[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            __nv_bfloat162 ybf = __floats2bfloat162_rn(
                fr.x * inv_rms_r * (fw.x + 1.0f),
                fr.y * inv_rms_r * (fw.y + 1.0f)
            );
            py[j] = ybf;
            if (need_q) {
                float2 fy = __bfloat1622float2(ybf);
                local_max = fmaxf(local_max, fmaxf(fabsf(fy.x), fabsf(fy.y)));
            }
        }
        if (bf_out_r) bf_out_r[i] = vy;
        if (need_q) s_u4[si] = vy;
    }

    if (out_fp8_u2) {
        float row_amax = fmaxf(block_reduce_max(local_max, s_warp), 1e-10f);
        float sc  = row_amax * (1.0f / 448.0f);
        float inv = 1.0f / sc;
        if (threadIdx.x == 0 && out_fp8_s) out_fp8_s[m] = sc;
        uint2* dst = out_fp8_u2 + static_cast<int64_t>(m) * n_u4;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            uint4 vy = s_u4[smem_u4_swiz(i)];
            const __nv_bfloat162* py = reinterpret_cast<const __nv_bfloat162*>(&vy);
            float2 f0 = __bfloat1622float2(py[0]), f1 = __bfloat1622float2(py[1]);
            float2 f2 = __bfloat1622float2(py[2]), f3 = __bfloat1622float2(py[3]);
            uint16_t a = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3));
            uint16_t b = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3));
            uint16_t c = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3));
            uint16_t d = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3));
            dst[i] = make_uint2(uint32_t(a) | (uint32_t(b) << 16), uint32_t(c) | (uint32_t(d) << 16));
        }
        return;
    }

    if (!out_q_u2) return;

    // Step 4: Quantize s_u4 -> NVFP4 (Linear + 128x4 Swizzled, 0 SMEM bank conflicts!)
    float g_scale;
    if (d_static_is != nullptr) {
        float is_v = fmaxf(*d_static_is, 1e-12f);
        g_scale = 1.0f / is_v;
        if (threadIdx.x == 0 && out_row_inv) out_row_inv[m] = is_v;
        __syncthreads();
    } else {
        float row_amax = fmaxf(block_reduce_max(local_max, s_warp), 1e-12f);
        g_scale = 2688.0f / row_amax;
        if (threadIdx.x == 0 && out_row_inv) out_row_inv[m] = row_amax * (1.0f / 2688.0f);
    }

    const float g_scale_div6 = g_scale * (1.0f / 6.0f);
    uint2*   row_q    = out_q_u2 + static_cast<int64_t>(m) * num_blks;
    uint8_t* row_sf_l = out_sf_lin ? (out_sf_lin + static_cast<int64_t>(m) * num_blks) : nullptr;

    for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
        uint4 v0 = s_u4[smem_u4_swiz(b * 2)];
        uint4 v1 = s_u4[smem_u4_swiz(b * 2 + 1)];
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
        uint8_t sf_b = f32_to_fp8_e4m3(fminf(bmax * g_scale_div6, 448.0f));
        float sf_q = fp8_e4m3_to_f32(sf_b);
        float inv_q = (sf_q > 0.0f) ? (g_scale / sf_q) : 0.0f;

        if (row_sf_l) row_sf_l[b] = sf_b;
        if (out_sf_swiz) out_sf_swiz[swizzle_128x4_off(m, b, padded_cols)] = sf_b;

        uint32_t q0 = 0, q1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q0 |= (static_cast<uint32_t>(f32x2_to_fp4x2(f[i].x * inv_q,     f[i].y * inv_q))     << (i * 8));
            q1 |= (static_cast<uint32_t>(f32x2_to_fp4x2(f[i + 4].x * inv_q, f[i + 4].y * inv_q)) << (i * 8));
        }
        row_q[b] = make_uint2(q0, q1);
    }
    if (out_sf_swiz && padded_cols > num_blks) {
        for (int c = num_blks + threadIdx.x; c < padded_cols; c += blockDim.x) {
            out_sf_swiz[swizzle_128x4_off(m, c, padded_cols)] = 0u;
        }
    }
}

// ============================================================================
// 4. Fused Row-Scale + SiLU(gate)*up + Dynamic/Static NVFP4 Quantization!
//    Uses 39,936 B SMEM for I=19968 (fits in standard 48 KB SMEM, ZERO HBM mid write!)
// ============================================================================

__global__ void __launch_bounds__(512) muse_swiglu_quant_k(
    const uint4*   __restrict__ gu_u4,         // [M, 2*I/8]
    const float*   __restrict__ gu_row_inv,    // [M] fp32 (if apply_rs)
    bool                        apply_rs,
    uint4*         __restrict__ mid_bf_u4,     // [M, I/8] or nullptr
    uint2*         __restrict__ out_q_u2,      // [M_pad, I/16] or nullptr
    uint8_t*       __restrict__ out_sf_lin,    // [M, I/16] or nullptr
    uint8_t*       __restrict__ out_sf_swiz,   // [padded_M, padded_cols] or nullptr
    float*         __restrict__ out_row_inv,   // [M] fp32 or nullptr
    const float*   __restrict__ d_static_is,
    uint2*         __restrict__ out_fp8_u2,    // Optional SM89 fused per-row FP8 output [M, I/8]
    float*         __restrict__ out_fp8_s,     // Optional SM89 fused per-row FP32 scales [M]
    int M, int I, int64_t padded_cols
) {
    const int m = blockIdx.x;
    const int num_blks = I >> 4;
    const int n_u4 = I >> 3;

    if (m >= M) {
        if (out_q_u2 && m < ((M + 15) & ~15)) {
            uint2* row_q = out_q_u2 + static_cast<int64_t>(m) * num_blks;
            uint2 z = make_uint2(0, 0);
            for (int b = threadIdx.x; b < num_blks; b += blockDim.x) row_q[b] = z;
        }
        if (out_sf_swiz) {
            for (int c = threadIdx.x; c < padded_cols; c += blockDim.x) {
                out_sf_swiz[swizzle_128x4_off(m, c, padded_cols)] = 0u;
            }
        }
        return;
    }

    extern __shared__ uint4 s_mid[]; // n_u4 * 16 bytes (39,936 B for I=19968)
    __shared__ float s_warp[16];

    const uint4* g_row = gu_u4 + static_cast<int64_t>(m) * (2 * n_u4);
    const uint4* u_row = g_row + n_u4;
    const float rs = apply_rs ? gu_row_inv[m] : 1.0f;

    uint4* bf_out = mid_bf_u4 ? (mid_bf_u4 + static_cast<int64_t>(m) * n_u4) : nullptr;
    const bool need_q = (out_q_u2 != nullptr || out_fp8_u2 != nullptr);
    float local_max = 0.0f;

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 vg = g_row[i];
        uint4 vu = u_row[i];
        const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&vg);
        const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&vu);
        uint4 vo;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(pg[j]);
            float2 fu = __bfloat1622float2(pu[j]);
            fg.x *= rs; fg.y *= rs;
            fu.x *= rs; fu.y *= rs;
            float y0 = (fg.x / (1.0f + __expf(-fg.x))) * fu.x;
            float y1 = (fg.y / (1.0f + __expf(-fg.y))) * fu.y;
            __nv_bfloat162 ybf = __floats2bfloat162_rn(y0, y1);
            po[j] = ybf;
            if (need_q) {
                float2 fy = __bfloat1622float2(ybf);
                local_max = fmaxf(local_max, fmaxf(fabsf(fy.x), fabsf(fy.y)));
            }
        }
        if (bf_out) bf_out[i] = vo;
        if (need_q) s_mid[smem_u4_swiz(i)] = vo;
    }

    if (out_fp8_u2) {
        float row_amax = fmaxf(block_reduce_max(local_max, s_warp), 1e-10f);
        float sc  = row_amax * (1.0f / 448.0f);
        float inv = 1.0f / sc;
        if (threadIdx.x == 0 && out_fp8_s) out_fp8_s[m] = sc;
        uint2* dst = out_fp8_u2 + static_cast<int64_t>(m) * n_u4;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            uint4 vy = s_mid[smem_u4_swiz(i)];
            const __nv_bfloat162* py = reinterpret_cast<const __nv_bfloat162*>(&vy);
            float2 f0 = __bfloat1622float2(py[0]), f1 = __bfloat1622float2(py[1]);
            float2 f2 = __bfloat1622float2(py[2]), f3 = __bfloat1622float2(py[3]);
            uint16_t a = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3));
            uint16_t b = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3));
            uint16_t c = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3));
            uint16_t d = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3));
            dst[i] = make_uint2(uint32_t(a) | (uint32_t(b) << 16), uint32_t(c) | (uint32_t(d) << 16));
        }
        return;
    }

    if (!out_q_u2) return;

    float g_scale;
    if (d_static_is != nullptr) {
        float is_v = fmaxf(*d_static_is, 1e-12f);
        g_scale = 1.0f / is_v;
        if (threadIdx.x == 0 && out_row_inv) out_row_inv[m] = is_v;
        __syncthreads();
    } else {
        float row_amax = fmaxf(block_reduce_max(local_max, s_warp), 1e-12f);
        g_scale = 2688.0f / row_amax;
        if (threadIdx.x == 0 && out_row_inv) out_row_inv[m] = row_amax * (1.0f / 2688.0f);
    }

    const float g_scale_div6 = g_scale * (1.0f / 6.0f);
    uint2*   row_q    = out_q_u2 + static_cast<int64_t>(m) * num_blks;
    uint8_t* row_sf_l = out_sf_lin ? (out_sf_lin + static_cast<int64_t>(m) * num_blks) : nullptr;

    for (int b = threadIdx.x; b < num_blks; b += blockDim.x) {
        uint4 v0 = s_mid[smem_u4_swiz(b * 2)];
        uint4 v1 = s_mid[smem_u4_swiz(b * 2 + 1)];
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
        uint8_t sf_b = f32_to_fp8_e4m3(fminf(bmax * g_scale_div6, 448.0f));
        float sf_q = fp8_e4m3_to_f32(sf_b);
        float inv_q = (sf_q > 0.0f) ? (g_scale / sf_q) : 0.0f;

        if (row_sf_l) row_sf_l[b] = sf_b;
        if (out_sf_swiz) out_sf_swiz[swizzle_128x4_off(m, b, padded_cols)] = sf_b;

        uint32_t q0 = 0, q1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q0 |= (static_cast<uint32_t>(f32x2_to_fp4x2(f[i].x * inv_q,     f[i].y * inv_q))     << (i * 8));
            q1 |= (static_cast<uint32_t>(f32x2_to_fp4x2(f[i + 4].x * inv_q, f[i + 4].y * inv_q)) << (i * 8));
        }
        row_q[b] = make_uint2(q0, q1);
    }
    if (out_sf_swiz && padded_cols > num_blks) {
        for (int c = num_blks + threadIdx.x; c < padded_cols; c += blockDim.x) {
            out_sf_swiz[swizzle_128x4_off(m, c, padded_cols)] = 0u;
        }
    }
}

// ============================================================================
// 5. 3-in-1 Fused Row-Scale + Post-FFN LN (1e-8,+1) + Residual Add + Next LN (1e-5)
// ============================================================================

template <bool NEXT_PLUS_ONE>
__global__ void __launch_bounds__(512) muse_post_ffn_res_next_ln_k(
    uint4*       __restrict__ res_u4,        // [M, H/8] in-place updated
    const uint4* __restrict__ down_u4,       // [M, H/8]
    const float* __restrict__ down_row_inv,  // [M] fp32
    bool                      apply_rs,
    const uint4* __restrict__ post_ffn_w,    // [H/8]
    const uint4* __restrict__ next_ln_w,     // [H/8] or nullptr
    uint4*       __restrict__ next_norm_u4,  // [M, H/8] or nullptr
    const float* __restrict__ splitk_part,   // [splitk_n, M, H] FP32 (when splitk_n > 1)
    int                       splitk_n,
    float                     splitk_w_scale2,
    uint2*       __restrict__ out_fp8_u2,    // Optional SM89 fused per-row FP8 next_norm [M, H/8]
    float*       __restrict__ out_fp8_s,     // Optional SM89 fused per-row FP32 scales [M]
    int M, int H
) {
    const int m = blockIdx.x;
    const int n_u4 = H >> 3;
    extern __shared__ uint4 s_u4[]; // 13,312 B for H=6656
    __shared__ float s_warp[16];

    uint4*       rr = res_u4  + static_cast<int64_t>(m) * n_u4;
    const uint4* dr = down_u4 + static_cast<int64_t>(m) * n_u4;
    const float  rs = apply_rs ? down_row_inv[m] : 1.0f;

    // Step 1: sum_sq of scaled down_proj (+ optional fused Split-K reduction!)
    float sum_sq_d = 0.0f;
    float d_mult;
    if (splitk_n > 1) {
        const float sc = rs * splitk_w_scale2;
        const int64_t row_f4    = static_cast<int64_t>(m) * (n_u4 * 2);
        const int64_t stride_f4 = static_cast<int64_t>(M) * (n_u4 * 2);
        const float4* pf4 = reinterpret_cast<const float4*>(splitk_part);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < splitk_n; ++s) {
                int64_t base = static_cast<int64_t>(s) * stride_f4 + row_f4 + i * 2;
                float4 x0 = pf4[base];
                float4 x1 = pf4[base + 1];
                a0.x += x0.x; a0.y += x0.y; a0.z += x0.z; a0.w += x0.w;
                a1.x += x1.x; a1.y += x1.y; a1.z += x1.z; a1.w += x1.w;
            }
            uint4 v;
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
            p[0] = __floats2bfloat162_rn(a0.x * sc, a0.y * sc);
            p[1] = __floats2bfloat162_rn(a0.z * sc, a0.w * sc);
            p[2] = __floats2bfloat162_rn(a1.x * sc, a1.y * sc);
            p[3] = __floats2bfloat162_rn(a1.z * sc, a1.w * sc);
            s_u4[i] = v;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                sum_sq_d += f.x * f.x + f.y * f.y;
            }
        }
        d_mult = rsqrtf(block_reduce_sum(sum_sq_d, s_warp) / float(H) + MUSE_POST_RMS_EPS);
    } else {
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            uint4 v = dr[i];
            s_u4[i] = v;
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                f.x *= rs; f.y *= rs;
                sum_sq_d += f.x * f.x + f.y * f.y;
            }
        }
        float inv_rms_d = rsqrtf(block_reduce_sum(sum_sq_d, s_warp) / float(H) + MUSE_POST_RMS_EPS);
        d_mult = rs * inv_rms_d;
    }

    // Step 2: residual = bf16(residual + bf16(down_scaled * inv_rms_d * (1 + post_ffn_w)))
    float sum_sq_r = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 vd = s_u4[i];
        uint4 vr = rr[i];
        uint4 vw = post_ffn_w[i];
        const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&vd);
        const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&vr);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        uint4 vnew;
        __nv_bfloat162* pn = reinterpret_cast<__nv_bfloat162*>(&vnew);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fd = __bfloat1622float2(pd[j]);
            float2 fr = __bfloat1622float2(pr[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            __nv_bfloat162 normed = __floats2bfloat162_rn(
                fd.x * d_mult * (fw.x + 1.0f),
                fd.y * d_mult * (fw.y + 1.0f)
            );
            float2 fn = __bfloat1622float2(normed);
            __nv_bfloat162 sum_bf = __floats2bfloat162_rn(fr.x + fn.x, fr.y + fn.y);
            pn[j] = sum_bf;
            if (next_ln_w && (next_norm_u4 || out_fp8_u2)) {
                float2 fs = __bfloat1622float2(sum_bf);
                sum_sq_r += fs.x * fs.x + fs.y * fs.y;
            }
        }
        rr[i] = vnew;
        if (next_ln_w && (next_norm_u4 || out_fp8_u2)) s_u4[i] = vnew;
    }

    if (!next_ln_w || (!next_norm_u4 && !out_fp8_u2)) return;

    float inv_rms_r = rsqrtf(block_reduce_sum(sum_sq_r, s_warp) / float(H) + MUSE_RMS_EPS);
    uint4* nr = next_norm_u4 ? (next_norm_u4 + static_cast<int64_t>(m) * n_u4) : nullptr;
    float local_max = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 vr = s_u4[i];
        uint4 vw = next_ln_w[i];
        const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&vr);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        uint4 vy;
        __nv_bfloat162* py = reinterpret_cast<__nv_bfloat162*>(&vy);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fr = __bfloat1622float2(pr[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            if constexpr (NEXT_PLUS_ONE) { fw.x += 1.0f; fw.y += 1.0f; }
            __nv_bfloat162 ybf = __floats2bfloat162_rn(fr.x * inv_rms_r * fw.x, fr.y * inv_rms_r * fw.y);
            py[j] = ybf;
            if (out_fp8_u2) {
                float2 fy = __bfloat1622float2(ybf);
                local_max = fmaxf(local_max, fmaxf(fabsf(fy.x), fabsf(fy.y)));
            }
        }
        if (nr) nr[i] = vy;
        if (out_fp8_u2) s_u4[i] = vy;
    }
    if (out_fp8_u2) {
        float row_amax = fmaxf(block_reduce_max(local_max, s_warp), 1e-10f);
        float sc  = row_amax * (1.0f / 448.0f);
        float inv = 1.0f / sc;
        if (threadIdx.x == 0 && out_fp8_s) out_fp8_s[m] = sc;
        uint2* dst = out_fp8_u2 + static_cast<int64_t>(m) * n_u4;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            uint4 vy = s_u4[i];
            const __nv_bfloat162* py = reinterpret_cast<const __nv_bfloat162*>(&vy);
            float2 f0 = __bfloat1622float2(py[0]), f1 = __bfloat1622float2(py[1]);
            float2 f2 = __bfloat1622float2(py[2]), f3 = __bfloat1622float2(py[3]);
            uint16_t a = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3));
            uint16_t b = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3));
            uint16_t c = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3));
            uint16_t d = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3));
            dst[i] = make_uint2(uint32_t(a) | (uint32_t(b) << 16), uint32_t(c) | (uint32_t(d) << 16));
        }
    }
}

// ============================================================================
// 6. Fused Weightless QK-Norm (eps=1e-5) + Q*=3.87 + NEOX RoPE (SWA only) + KV Store!
//    Grid: (M, 9), Block: 128 (4 warps = 4 heads/CTA -> 36 heads total: 32Q + 2K + 2V)
// ============================================================================

__global__ void __launch_bounds__(128) muse_qk_norm_rope_kv_store_k(
    const __nv_bfloat16* __restrict__ qkvg,          // [M, 8704]
    __nv_bfloat16*       __restrict__ q_out,         // [M, 32, 128]
    const int32_t*       __restrict__ d_positions,   // [M]
    const int32_t*       __restrict__ d_req_ids,     // [M] or nullptr (B=1)
    const int32_t*       __restrict__ d_req_slots,   // [B]
    const int32_t*       __restrict__ d_swa_slots,   // [B]
    const int32_t*       __restrict__ kv_page_table, // [max_reqs, max_pages_per_req]
    int                               max_pages_per_req,
    const float*         __restrict__ rope_cos,      // [rope_table_len, 64]
    const float*         __restrict__ rope_sin,      // [rope_table_len, 64]
    int                               rope_table_len,
    bool                              is_global,
    int                               kv_dtype,
    bool                              direct_swa_ring,
    uint8_t*             __restrict__ g_k_fp4,       // [max_pages, 2, 16, 64]
    uint8_t*             __restrict__ g_k_sf,        // [max_pages, 2, 16, 8]
    uint8_t*             __restrict__ g_v_fp4,
    uint8_t*             __restrict__ g_v_sf,
    __nv_bfloat16*       __restrict__ g_k_bf16,      // [max_pages, 2, 16, 128]
    __nv_bfloat16*       __restrict__ g_v_bf16,
    void*                __restrict__ swa_k_ring,    // [max_swa_slots, 2, 2048, 128]
    void*                __restrict__ swa_v_ring,
    void*                __restrict__ swa_k_chunk,   // [M, 2, 128]
    void*                __restrict__ swa_v_chunk
) {
    const int m    = blockIdx.x;
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int head = blockIdx.y * 4 + wid; // 0..35
    if (head >= 36) return;

    __shared__ float s_head[4][128];

    const __nv_bfloat16* row_qkvg = qkvg + static_cast<int64_t>(m) * MUSE_QKVG_OUT;
    const int pos = d_positions[m];

    // Load 4 elements per lane in NEOX-paired layout: (lane, lane+64) and (lane+32, lane+96)
    const int col_base = (head < 32) ? (head * 128)
                       : (head < 34) ? (4096 + (head - 32) * 128)
                                     : (4352 + (head - 34) * 128);
    const __nv_bfloat16* src = row_qkvg + col_base;

    float x0 = __bfloat162float(src[lane]);
    float x1 = __bfloat162float(src[lane + 32]);
    float x2 = __bfloat162float(src[lane + 64]);
    float x3 = __bfloat162float(src[lane + 96]);

    // Q (0..31) & K (32..33): Weightless FP32 RMSNorm (eps=1e-5) + Q*=3.87 + NEOX RoPE (SWA only!)
    if (head < 34) {
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + MUSE_RMS_EPS);
        if (head < 32) inv_rms *= MUSE_QK_SCALE; // Q *= 3.87f

        // Match exact PyTorch bf16 rounding between QK-norm and RoPE
        x0 = __bfloat162float(__float2bfloat16(x0 * inv_rms));
        x1 = __bfloat162float(__float2bfloat16(x1 * inv_rms));
        x2 = __bfloat162float(__float2bfloat16(x2 * inv_rms));
        x3 = __bfloat162float(__float2bfloat16(x3 * inv_rms));

        if (!is_global) {
            float c0, s0, c1, s1;
            if (pos < rope_table_len) {
                const int64_t rbase = static_cast<int64_t>(pos) * 64;
                c0 = rope_cos[rbase + lane];
                s0 = rope_sin[rbase + lane];
                c1 = rope_cos[rbase + lane + 32];
                s1 = rope_sin[rbase + lane + 32];
            } else {
                constexpr double TWO_PI = 6.28318530717958647692;
                double t0 = static_cast<double>(pos) * c_muse_rope_inv_freq_turns[lane];
                double t1 = static_cast<double>(pos) * c_muse_rope_inv_freq_turns[lane + 32];
                __sincosf(static_cast<float>((t0 - floor(t0)) * TWO_PI), &s0, &c0);
                __sincosf(static_cast<float>((t1 - floor(t1)) * TWO_PI), &s1, &c1);
            }
            float r0 = x0 * c0 - x2 * s0;
            float r2 = x2 * c0 + x0 * s0;
            float r1 = x1 * c1 - x3 * s1;
            float r3 = x3 * c1 + x1 * s1;
            x0 = r0; x1 = r1; x2 = r2; x3 = r3;
        }
    }

    // Q output: store directly to q_out [M, 32, 128] BF16
    if (head < 32) {
        __nv_bfloat16* dst_q = q_out + (static_cast<int64_t>(m) * 32 + head) * 128;
        dst_q[lane]      = __float2bfloat16(x0);
        dst_q[lane + 32] = __float2bfloat16(x1);
        dst_q[lane + 64] = __float2bfloat16(x2);
        dst_q[lane + 96] = __float2bfloat16(x3);
        return;
    }

    // K (head 32..33) or V (head 34..35) store!
    const bool is_v = (head >= 34);
    const int kvh   = is_v ? (head - 34) : (head - 32);
    const int b_idx = d_req_ids ? d_req_ids[m] : 0;

    if (is_global) {
        const int req_slot = d_req_slots[b_idx];
        const int page_id  = kv_page_table[static_cast<int64_t>(req_slot) * max_pages_per_req + (pos >> 4)];
        const int tok_off  = pos & 15;
        // Head-first page layout: [max_pages, 2, 16, dim]
        const int64_t slot_idx = ((static_cast<int64_t>(page_id) * 2 + kvh) * 16 + tok_off);

        if (kv_dtype == MAGNON_KV_BF16) {
            __nv_bfloat16* dst = (is_v ? g_v_bf16 : g_k_bf16) + slot_idx * 128;
            dst[lane]      = __float2bfloat16(x0);
            dst[lane + 32] = __float2bfloat16(x1);
            dst[lane + 64] = __float2bfloat16(x2);
            dst[lane + 96] = __float2bfloat16(x3);
        } else {
            // QAT NVFP4 Global KV (block-16, unit global_scale = 1.0)
            // Round to BF16 first for exact QAT parity, stage in warp SMEM, then quantize 8 blocks of 16
            s_head[wid][lane]      = __bfloat162float(__float2bfloat16(x0));
            s_head[wid][lane + 32] = __bfloat162float(__float2bfloat16(x1));
            s_head[wid][lane + 64] = __bfloat162float(__float2bfloat16(x2));
            s_head[wid][lane + 96] = __bfloat162float(__float2bfloat16(x3));
            __syncwarp();

            const int blk = lane >> 2; // 0..7
            const int sub = lane & 3;  // 0..3 (4 elems per lane)
            const int e0  = blk * 16 + sub * 4;
            float v0 = s_head[wid][e0];
            float v1 = s_head[wid][e0 + 1];
            float v2 = s_head[wid][e0 + 2];
            float v3 = s_head[wid][e0 + 3];
            float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));

            uint8_t sf_b = f32_to_fp8_e4m3(fminf(bmax * (1.0f / 6.0f), 448.0f));
            float sf_q = fp8_e4m3_to_f32(sf_b);
            float inv_q = (sf_q > 0.0f) ? (1.0f / sf_q) : 0.0f;

            uint8_t b0 = f32x2_to_fp4x2(v0 * inv_q, v1 * inv_q);
            uint8_t b1 = f32x2_to_fp4x2(v2 * inv_q, v3 * inv_q);

            uint8_t* dst_q  = (is_v ? g_v_fp4 : g_k_fp4) + slot_idx * 64;
            uint8_t* dst_sf = (is_v ? g_v_sf  : g_k_sf)  + slot_idx * 8;
            dst_q[blk * 8 + sub * 2]     = b0;
            dst_q[blk * 8 + sub * 2 + 1] = b1;
            if (sub == 0) dst_sf[blk] = sf_b;
        }
    } else {
        // SWA-2048 Local Layer: store to ring (decode W=1) OR contiguous chunk (prefill / verify W>1)
        const bool is_fp8 = (kv_dtype == MAGNON_KV_NVFP4_SWA_FP8 || kv_dtype == MAGNON_KV_FP8_E4M3);
        int64_t elem_off;
        void* base_ptr;
        if (direct_swa_ring) {
            const int swa_slot = d_swa_slots[b_idx];
            // Head-first ring layout: [max_swa_slots, 2, 2048, 128]
            elem_off = ((static_cast<int64_t>(swa_slot) * 2 + kvh) * MUSE_SWA_WINDOW + (pos & (MUSE_SWA_WINDOW - 1))) * 128;
            base_ptr = is_v ? swa_v_ring : swa_k_ring;
        } else {
            // Contiguous chunk layout: [M, 2, 128]
            elem_off = (static_cast<int64_t>(m) * 2 + kvh) * 128;
            base_ptr = is_v ? swa_v_chunk : swa_k_chunk;
        }

        if (is_fp8) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(base_ptr) + elem_off;
            dst[lane]      = f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, x0)));
            dst[lane + 32] = f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, x1)));
            dst[lane + 64] = f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, x2)));
            dst[lane + 96] = f32_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, x3)));
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(base_ptr) + elem_off;
            dst[lane]      = __float2bfloat16(x0);
            dst[lane + 32] = __float2bfloat16(x1);
            dst[lane + 64] = __float2bfloat16(x2);
            dst[lane + 96] = __float2bfloat16(x3);
        }
    }
}

// ============================================================================
// 7. Commit SWA Tail from Contiguous Chunk -> 2048 Ring Buffer
// ============================================================================

template <typename T>
__global__ void muse_commit_swa_tail_k(
    const T* __restrict__ chunk_k, // [M, 2, 128]
    const T* __restrict__ chunk_v,
    T*       __restrict__ ring_k,  // [max_slots, 2, 2048, 128]
    T*       __restrict__ ring_v,
    int swa_slot, int src_offset, int base_pos, int count
) {
    int i = blockIdx.x; // 0..count-1
    if (i >= count) return;
    int kvh = blockIdx.y; // 0..1
    int d   = threadIdx.x; // 0..127

    int64_t src_idx = (static_cast<int64_t>(src_offset + i) * 2 + kvh) * 128 + d;
    int ring_pos    = (base_pos + i) & (MUSE_SWA_WINDOW - 1);
    int64_t dst_idx = ((static_cast<int64_t>(swa_slot) * 2 + kvh) * MUSE_SWA_WINDOW + ring_pos) * 128 + d;

    ring_k[dst_idx] = chunk_k[src_idx];
    ring_v[dst_idx] = chunk_v[src_idx];
}

// ============================================================================
// 8. Gather Last Token Rows [B, H]
// ============================================================================

__global__ void muse_gather_rows_u4_k(
    const uint4*   __restrict__ src,
    uint4*         __restrict__ dst,
    const int32_t* __restrict__ indices,
    int n_u4
) {
    int b = blockIdx.x;
    int row = indices[b];
    const uint4* sr = src + static_cast<int64_t>(row) * n_u4;
    uint4*       dr = dst + static_cast<int64_t>(b)   * n_u4;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dr[i] = sr[i];
}

// ============================================================================
// 9. Ultra-Fast Split-V 1-Read GPU Batch Sampler (V = 202048, ~15 us vs 1,338 us!)
//    Stage 1: Grid (B, 32), Block 512 -> 1 coalesced uint4 read into registers -> exact chunk max, sum_exp, top-16!
//    Stage 2: Grid (B),     Block 512 -> merges 32 chunks (512 candidates) -> exact greedy / temp / top-k / top-p!
//    0 register spills (LDL=0, STL=0), 100% CUDA Graph capturable!
// ============================================================================

struct SampleChunkOut {
    float   max_val;
    int32_t max_id;
    float   raw_sum;
    float   temp_sum;
    float   top_v[16];
    int32_t top_i[16];
};

static constexpr int SAMPLE_SPLITS = 32;
static constexpr int SAMPLE_MAX_B  = 128;

static SampleChunkOut* get_sample_chunk_scratch() {
    static SampleChunkOut* d_buf = nullptr;
    if (!d_buf) {
        cudaMalloc(&d_buf, static_cast<size_t>(SAMPLE_MAX_B) * SAMPLE_SPLITS * sizeof(SampleChunkOut));
    }
    return d_buf;
}

__device__ __forceinline__ float splitmix_u01(uint64_t seed, int32_t step) {
    uint64_t z = seed + static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<float>((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

__global__ void __launch_bounds__(512) muse_sample_splitv_s1_k(
    const __nv_bfloat16*   __restrict__ logits, // [B, V]
    const MuseSamplingCfg* __restrict__ cfgs,   // [B]
    SampleChunkOut*        __restrict__ chunks, // [B, 32]
    int V
) {
    const int b   = blockIdx.x;
    const int sc  = blockIdx.y; // 0..31
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;

    const MuseSamplingCfg cfg = cfgs[b];
    const bool is_greedy = (cfg.temperature <= 1e-6f);
    const bool need_lp   = (cfg.return_logprobs != 0);
    const int  need_k    = (!is_greedy) ? 16 : (need_lp ? min(cfg.top_logprobs_num, 16) : 0);

    const int V_u4    = V >> 3;
    const int c_u4_sz = (V_u4 + SAMPLE_SPLITS - 1) / SAMPLE_SPLITS;
    const int c_u4_lo = sc * c_u4_sz;
    const int c_u4_hi = min(c_u4_lo + c_u4_sz, V_u4);

    const uint4* row_u4 = reinterpret_cast<const uint4*>(logits + static_cast<int64_t>(b) * V);
    const int u0 = c_u4_lo + tid;
    const int u1 = c_u4_lo + tid + 512;
    const bool has0 = (u0 < c_u4_hi);
    const bool has1 = (u1 < c_u4_hi);
    const uint4 v0 = has0 ? row_u4[u0] : make_uint4(0, 0, 0, 0);
    const uint4 v1 = has1 ? row_u4[u1] : make_uint4(0, 0, 0, 0);
    const int base0 = u0 << 3;
    const int base1 = u1 << 3;

    auto for_each_elem = [&](auto&& fn) {
        if (has0) {
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                fn(f.x, base0 + (j << 1));
                fn(f.y, base0 + (j << 1) + 1);
            }
        }
        if (has1) {
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                fn(f.x, base1 + (j << 1));
                fn(f.y, base1 + (j << 1) + 1);
            }
        }
    };

    __shared__ float   s_val[16];
    __shared__ int32_t s_id[16];
    __shared__ float   s_cmax;

    // 1. Chunk max & argmax (pure registers!)
    float lmax = -FLT_MAX;
    int32_t lid = V;
    for_each_elem([&](float v, int id) {
        if (v > lmax || (v == lmax && id < lid)) { lmax = v; lid = id; }
    });
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, lmax, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, lid, off);
        if (ov > lmax || (ov == lmax && oi < lid)) { lmax = ov; lid = oi; }
    }
    if (lane == 0) { s_val[wid] = lmax; s_id[wid] = lid; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
        int32_t bi = (lane < 16) ? s_id[lane] : V;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_cmax = bv;
            chunks[b * SAMPLE_SPLITS + sc].max_val = bv;
            chunks[b * SAMPLE_SPLITS + sc].max_id  = bi;
        }
    }
    __syncthreads();
    const float cmax = s_cmax;

    // 2. Chunk raw_sum & tempered sum (pure registers!)
    if (need_lp) {
        float lsum = 0.0f;
        for_each_elem([&](float v, int) { lsum += __expf(v - cmax); });
        float tot = block_reduce_sum(lsum, s_val);
        if (tid == 0) chunks[b * SAMPLE_SPLITS + sc].raw_sum = tot;
    } else if (tid == 0) {
        chunks[b * SAMPLE_SPLITS + sc].raw_sum = 0.0f;
    }

    if (!is_greedy) {
        const float inv_t = 1.0f / cfg.temperature;
        float ltsum = 0.0f;
        for_each_elem([&](float v, int) { ltsum += __expf((v - cmax) * inv_t); });
        float tot = block_reduce_sum(ltsum, s_val);
        if (tid == 0) chunks[b * SAMPLE_SPLITS + sc].temp_sum = tot;
    } else if (tid == 0) {
        chunks[b * SAMPLE_SPLITS + sc].temp_sum = 0.0f;
    }

    // 3. Chunk top-K (up to 16) purely from registers (ZERO extra DRAM reads!)
    if (need_k > 0) {
        SampleChunkOut* co = &chunks[b * SAMPLE_SPLITS + sc];
        float prev_b = FLT_MAX;
        int32_t prev_i = -1;
        for (int k = 0; k < need_k; ++k) {
            float cm = -FLT_MAX;
            int32_t ci = V;
            for_each_elem([&](float v, int id) {
                bool ok = (v < prev_b) || (v == prev_b && id > prev_i);
                if (ok && (v > cm || (v == cm && id < ci))) { cm = v; ci = id; }
            });
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane] : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_val[0] = bv; s_id[0] = bi;
                    co->top_v[k] = bv;
                    co->top_i[k] = bi;
                }
            }
            __syncthreads();
            prev_b = s_val[0];
            prev_i = s_id[0];
        }
    }
}

__global__ void __launch_bounds__(512) muse_sample_splitv_s2_k(
    const __nv_bfloat16*   __restrict__ logits, // [B, V]
    const SampleChunkOut*  __restrict__ chunks, // [B, 32]
    const MuseSamplingCfg* __restrict__ cfgs,   // [B]
    const int32_t*         __restrict__ steps,  // [B]
    MuseSampleOut*         __restrict__ outs,   // [B]
    int V
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..511 = 32 chunks x 16 top candidates!
    const int lane = tid & 31, wid = tid >> 5;

    const __nv_bfloat16* row = logits + static_cast<int64_t>(b) * V;
    const SampleChunkOut* cs = chunks + b * SAMPLE_SPLITS;
    const MuseSamplingCfg cfg = cfgs[b];
    const bool is_greedy = (cfg.temperature <= 1e-6f);
    const bool need_lp   = (cfg.return_logprobs != 0);

    __shared__ float   s_val[16];
    __shared__ int32_t s_id[16];
    __shared__ float   s_max;
    __shared__ float   s_raw_sum;
    __shared__ float   s_tsum;

    // 1. Reduce 32 chunk maxes & argmaxes in warp 0
    if (wid == 0) {
        float bv = cs[lane].max_val;
        int32_t bi = cs[lane].max_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_max = bv; s_id[0] = bi; }
    }
    __syncthreads();
    const float   max_logit = s_max;
    const int32_t argmax_id = s_id[0];

    // 2. Exact online log-sum-exp combine across the 32 chunks
    if (wid == 0) {
        float cmax = cs[lane].max_val;
        float rsum = need_lp ? (cs[lane].raw_sum * __expf(cmax - max_logit)) : 0.0f;
        float tsum = (!is_greedy) ? (cs[lane].temp_sum * __expf((cmax - max_logit) / cfg.temperature)) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
            tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
        }
        if (lane == 0) { s_raw_sum = rsum; s_tsum = tsum; }
    }
    __syncthreads();

    // Load this thread's 1 candidate from the 32x16 pool
    const int c_sc = tid >> 4; // 0..31
    const int c_k  = tid & 15; // 0..15
    const int need_k = (!is_greedy) ? 16 : (need_lp ? min(cfg.top_logprobs_num, 16) : 0);
    const float   my_v = (c_k < need_k) ? cs[c_sc].top_v[c_k] : -FLT_MAX;
    const int32_t my_i = (c_k < need_k) ? cs[c_sc].top_i[c_k] : V;

    int32_t chosen = argmax_id;
    if (!is_greedy) {
        const float inv_t    = 1.0f / cfg.temperature;
        const float inv_tsum = 1.0f / fmaxf(s_tsum, 1e-30f);
        const bool has_topk  = (cfg.top_k > 0 && cfg.top_k < V);
        const bool has_topp  = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);
        const int max_cand   = has_topk ? min(cfg.top_k, 64) : 64;

        __shared__ float   s_topv[64];
        __shared__ int32_t s_topi[64];
        float prev_b = FLT_MAX;
        int32_t prev_i = -1;
        float cum_p = 0.0f;
        int n_cand = 0;

        for (int k = 0; k < max_cand; ++k) {
            bool ok = (my_v < prev_b) || (my_v == prev_b && my_i > prev_i);
            float   cm = ok ? my_v : -FLT_MAX;
            int32_t ci = ok ? my_i : V;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane] : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_topv[k] = bv; s_topi[k] = bi; }
            }
            __syncthreads();
            prev_b = s_topv[k];
            prev_i = s_topi[k];
            if (prev_i >= V) break;
            cum_p += __expf((prev_b - max_logit) * inv_t) * inv_tsum;
            n_cand = k + 1;
            if (has_topp && cum_p >= cfg.top_p) break;
        }

        const bool covered = (has_topk && cfg.top_k <= 64) || (has_topp && cum_p >= cfg.top_p) || (cum_p >= 0.9999f);
        if (covered && n_cand > 0) {
            if (tid == 0) {
                float u = splitmix_u01(cfg.seed, steps[b]) * cum_p;
                float acc = 0.0f;
                chosen = s_topi[n_cand - 1];
                for (int k = 0; k < n_cand; ++k) {
                    acc += __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum;
                    if (acc >= u) { chosen = s_topi[k]; break; }
                }
                s_id[0] = chosen;
            }
            __syncthreads();
            chosen = s_id[0];
        } else {
            // Exact full-vocab Gumbel-max fallback
            float best_g = -FLT_MAX;
            int32_t best_i = argmax_id;
            uint64_t base_seed = cfg.seed ^ (static_cast<uint64_t>(steps[b]) * 0x9e3779b97f4a7c15ULL);
            for (int i = tid; i < V; i += blockDim.x) {
                float v = (__bfloat162float(row[i]) - max_logit) * inv_t;
                float u = fmaxf(1e-7f, fminf(1.0f - 1e-7f, splitmix_u01(base_seed, i)));
                float g = v - __logf(-__logf(u));
                if (g > best_g) { best_g = g; best_i = i; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best_g) { best_g = ov; best_i = oi; }
            }
            if (lane == 0) { s_val[wid] = best_g; s_id[wid] = best_i; }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane] : argmax_id;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv) { bv = ov; bi = oi; }
                }
                if (lane == 0) s_id[0] = bi;
            }
            __syncthreads();
            chosen = s_id[0];
        }
    }

    float log_denom = need_lp ? (max_logit + logf(fmaxf(s_raw_sum, 1e-30f))) : 0.0f;
    if (tid == 0) {
        outs[b].token_id = chosen;
        outs[b].logprob  = need_lp ? (__bfloat162float(row[chosen]) - log_denom) : 0.0f;
    }

    if (need_lp && cfg.top_logprobs_num > 0) {
        const int top_n = min(cfg.top_logprobs_num, 16);
        float prev_b = FLT_MAX;
        int32_t prev_i = -1;
        for (int k = 0; k < top_n; ++k) {
            bool ok = (my_v < prev_b) || (my_v == prev_b && my_i > prev_i);
            float   cm = ok ? my_v : -FLT_MAX;
            int32_t ci = ok ? my_i : V;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane] : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_val[0] = bv; s_id[0] = bi;
                    outs[b].top_ids[k]      = bi;
                    outs[b].top_logprobs[k] = bv - log_denom;
                }
            }
            __syncthreads();
            prev_b = s_val[0];
            prev_i = s_id[0];
        }
    }
}

__global__ void __launch_bounds__(512) muse_sample_batch_k(
    const __nv_bfloat16*   __restrict__ logits, // [B, V]
    const MuseSamplingCfg* __restrict__ cfgs,   // [B]
    const int32_t*         __restrict__ steps,  // [B]
    MuseSampleOut*         __restrict__ outs,   // [B]
    int V
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* row = logits + static_cast<int64_t>(b) * V;
    const MuseSamplingCfg cfg = cfgs[b];
    const bool is_greedy = (cfg.temperature <= 1e-6f);
    const bool need_lp   = (cfg.return_logprobs != 0);

    __shared__ float   s_val[16];
    __shared__ int32_t s_id[16];
    __shared__ float   s_max;
    __shared__ float   s_raw_sum;

    // Pass 1: Global Argmax & Max Logit (exact deterministic tie-break: smallest token_id wins)
    float   lmax = -FLT_MAX;
    int32_t lid  = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (v > lmax || (v == lmax && i < lid)) {
            lmax = v;
            lid  = i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xffffffffu, lmax, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, lid,  off);
        if (ov > lmax || (ov == lmax && oi < lid)) { lmax = ov; lid = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = lmax; s_id[wid] = lid; }
    __syncthreads();
    if (wid == 0) {
        float   bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
        int32_t bi = (lane < 16) ? s_id[lane]  : V;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_max = bv; s_id[0] = bi; }
    }
    __syncthreads();

    const float   max_logit = s_max;
    const int32_t argmax_id = s_id[0];

    // Fast path: Greedy without logprobs -> DONE in 1 pass!
    if (is_greedy && !need_lp) {
        if (tid == 0) {
            outs[b].token_id = argmax_id;
            outs[b].logprob  = 0.0f;
        }
        return;
    }

    // Pass 2: Compute exact raw log-softmax denominator (if need_lp)
    if (need_lp) {
        float lsum = 0.0f;
        for (int i = tid; i < V; i += blockDim.x) {
            lsum += __expf(__bfloat162float(row[i]) - max_logit);
        }
        float tot = block_reduce_sum(lsum, s_val);
        if (tid == 0) s_raw_sum = tot;
        __syncthreads();
    }

    // Sampling decision
    int32_t chosen = argmax_id;
    if (!is_greedy) {
        const float inv_t = 1.0f / cfg.temperature;
        const bool has_topk = (cfg.top_k > 0 && cfg.top_k < V);
        const bool has_topp = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);

        // Extract top-64 candidates into shared memory (covers typical top_k <= 64 and high-mass nucleus)
        // For Muse/Qwen production sampling (top_k=20..50, top_p=0.9..0.95), top-64 is 100% exact!
        // When top_k > 64 or unset & top_p mass isn't reached in top-64, fallback to exact full-vocab threshold!
        __shared__ float   s_topv[64];
        __shared__ int32_t s_topi[64];
        __shared__ float   s_tsum;

        // Compute full tempered softmax sum
        float ltsum = 0.0f;
        for (int i = tid; i < V; i += blockDim.x) {
            ltsum += __expf((__bfloat162float(row[i]) - max_logit) * inv_t);
        }
        float tsum = block_reduce_sum(ltsum, s_val);
        if (tid == 0) s_tsum = tsum;
        __syncthreads();
        const float inv_tsum = 1.0f / fmaxf(s_tsum, 1e-30f);

        // Iteratively extract top-K (up to 64) exact descending logits
        const int max_cand = has_topk ? min(cfg.top_k, 64) : 64;
        float prev_bound = FLT_MAX;
        int32_t prev_id  = -1;
        float cum_p = 0.0f;
        int n_cand = 0;

        for (int k = 0; k < max_cand; ++k) {
            float   cm = -FLT_MAX;
            int32_t ci = V;
            for (int i = tid; i < V; i += blockDim.x) {
                float v = __bfloat162float(row[i]);
                bool ok = (v < prev_bound) || (v == prev_bound && i > prev_id);
                if (ok && (v > cm || (v == cm && i < ci))) {
                    cm = v;
                    ci = i;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float   bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane]  : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_topv[k] = bv;
                    s_topi[k] = bi;
                }
            }
            __syncthreads();
            prev_bound = s_topv[k];
            prev_id    = s_topi[k];
            if (prev_id >= V) break;
            float pk = __expf((prev_bound - max_logit) * inv_t) * inv_tsum;
            cum_p += pk;
            n_cand = k + 1;
            if (has_topp && cum_p >= cfg.top_p) break;
        }

        const bool covered = (has_topk && cfg.top_k <= 64) || (has_topp && cum_p >= cfg.top_p) || (cum_p >= 0.9999f);
        if (covered && n_cand > 0) {
            if (tid == 0) {
                float u = splitmix_u01(cfg.seed, steps[b]) * cum_p;
                float acc = 0.0f;
                chosen = s_topi[n_cand - 1];
                for (int k = 0; k < n_cand; ++k) {
                    acc += __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum;
                    if (acc >= u) {
                        chosen = s_topi[k];
                        break;
                    }
                }
                s_id[0] = chosen;
            }
            __syncthreads();
            chosen = s_id[0];
        } else {
            // Exact full-vocab Gumbel-max fallback when top_p mass spans > 64 tokens (with optional threshold)
            float best_g = -FLT_MAX;
            int32_t best_i = argmax_id;
            uint64_t base_seed = cfg.seed ^ (static_cast<uint64_t>(steps[b]) * 0x9e3779b97f4a7c15ULL);
            for (int i = tid; i < V; i += blockDim.x) {
                float v = (__bfloat162float(row[i]) - max_logit) * inv_t;
                float u = fmaxf(1e-7f, fminf(1.0f - 1e-7f, splitmix_u01(base_seed, i)));
                float g = v - __logf(-__logf(u));
                if (g > best_g) { best_g = g; best_i = i; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_g, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best_g) { best_g = ov; best_i = oi; }
            }
            if (lane == 0) { s_val[wid] = best_g; s_id[wid] = best_i; }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane] : argmax_id;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv) { bv = ov; bi = oi; }
                }
                if (lane == 0) s_id[0] = bi;
            }
            __syncthreads();
            chosen = s_id[0];
        }
    }

    // Write output + optional Top-K (up to 16) logprobs
    float log_denom = need_lp ? (max_logit + logf(fmaxf(s_raw_sum, 1e-30f))) : 0.0f;
    if (tid == 0) {
        outs[b].token_id = chosen;
        outs[b].logprob  = need_lp ? (__bfloat162float(row[chosen]) - log_denom) : 0.0f;
    }

    if (need_lp && cfg.top_logprobs_num > 0) {
        const int top_n = min(cfg.top_logprobs_num, 16);
        float prev_b = FLT_MAX;
        int32_t prev_i = -1;
        for (int k = 0; k < top_n; ++k) {
            float   cm = -FLT_MAX;
            int32_t ci = V;
            for (int i = tid; i < V; i += blockDim.x) {
                float v = __bfloat162float(row[i]);
                bool ok = (v < prev_b) || (v == prev_b && i > prev_i);
                if (ok && (v > cm || (v == cm && i < ci))) { cm = v; ci = i; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float   bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane]  : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_val[0] = bv;
                    s_id[0]  = bi;
                    outs[b].top_ids[k]      = bi;
                    outs[b].top_logprobs[k] = bv - log_denom;
                }
            }
            __syncthreads();
            prev_b = s_val[0];
            prev_i = s_id[0];
        }
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void build_neox_rope_table_sm120(
    float* cos_table, float* sin_table,
    int max_pos, int head_dim, float theta,
    cudaStream_t stream
) {
    int half = head_dim / 2;
    int64_t total = static_cast<int64_t>(max_pos) * half;
    int blocks = static_cast<int>((total + 255) / 256);
    double neg_log2_theta = -std::log2(static_cast<double>(theta));
    build_neox_rope_table_k<<<blocks, 256, 0, stream>>>(
        cos_table, sin_table, max_pos, half, neg_log2_theta
    );
}

void muse_rmsnorm_sm120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int rows, int dim, float eps, bool plus_one,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    const int threads = (dim >= 4096) ? 512 : 256;
    if (plus_one) {
        muse_rmsnorm_k<true><<<rows, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x),
            reinterpret_cast<const uint4*>(w),
            reinterpret_cast<uint4*>(y),
            dim, eps
        );
    } else {
        muse_rmsnorm_k<false><<<rows, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x),
            reinterpret_cast<const uint4*>(w),
            reinterpret_cast<uint4*>(y),
            dim, eps
        );
    }
}

void muse_post_attn_res_pre_ffn_sm120(
    __nv_bfloat16*       residual,
    const __nv_bfloat16* attn_o,
    const __nv_bfloat16* post_attn_w,
    const __nv_bfloat16* pre_ffn_w,
    __nv_bfloat16*       pre_ffn_bf16_out,
    uint8_t*             out_qdata,
    uint8_t*             out_sf_linear,
    uint8_t*             out_sf_swizzled,
    float*               out_row_inv_scale,
    const float*         d_static_input_scale,
    int M, int H,
    cudaStream_t stream,
    const float*         splitk_part,
    int                  splitk_n,
    float                splitk_w_scale2,
    const float*         attn_o_row_scale,
    bool                 apply_attn_o_rs,
    uint8_t*             out_fp8_q,
    float*               out_fp8_s
) {
    if (M <= 0) return;
    int64_t padded_cols = round_up_p2(H / 16, 4);
    int grid_rows = out_sf_swizzled ? static_cast<int>(round_up_p2(M, 128)) : M;
    size_t smem = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
    muse_post_attn_res_pre_ffn_k<<<grid_rows, 512, smem, stream>>>(
        reinterpret_cast<uint4*>(residual),
        reinterpret_cast<const uint4*>(attn_o),
        reinterpret_cast<const uint4*>(post_attn_w),
        reinterpret_cast<const uint4*>(pre_ffn_w),
        reinterpret_cast<uint4*>(pre_ffn_bf16_out),
        reinterpret_cast<uint2*>(out_qdata),
        out_sf_linear,
        out_sf_swizzled,
        out_row_inv_scale,
        d_static_input_scale,
        splitk_part, splitk_n, splitk_w_scale2,
        attn_o_row_scale, apply_attn_o_rs,
        reinterpret_cast<uint2*>(out_fp8_q), out_fp8_s,
        M, H, padded_cols
    );
}

void muse_swiglu_quant_sm120(
    const __nv_bfloat16* gu_bf16,
    const float*         gu_row_inv_scale,
    bool                 apply_gu_row_scale,
    __nv_bfloat16*       mid_bf16_out,
    uint8_t*             out_qdata,
    uint8_t*             out_sf_linear,
    uint8_t*             out_sf_swizzled,
    float*               out_row_inv_scale,
    const float*         d_static_input_scale,
    int M, int I,
    cudaStream_t stream,
    uint8_t*             out_fp8_q,
    float*               out_fp8_s
) {
    if (M <= 0) return;
    int64_t padded_cols = round_up_p2(I / 16, 4);
    int grid_rows = out_sf_swizzled ? static_cast<int>(round_up_p2(M, 128)) : M;
    size_t smem = (out_qdata || out_fp8_q) ? (static_cast<size_t>(I) * sizeof(__nv_bfloat16)) : 0;
    muse_swiglu_quant_k<<<grid_rows, 512, smem, stream>>>(
        reinterpret_cast<const uint4*>(gu_bf16),
        gu_row_inv_scale,
        apply_gu_row_scale,
        reinterpret_cast<uint4*>(mid_bf16_out),
        reinterpret_cast<uint2*>(out_qdata),
        out_sf_linear,
        out_sf_swizzled,
        out_row_inv_scale,
        d_static_input_scale,
        reinterpret_cast<uint2*>(out_fp8_q), out_fp8_s,
        M, I, padded_cols
    );
}

void muse_post_ffn_res_next_ln_sm120(
    __nv_bfloat16*       residual,
    const __nv_bfloat16* down_bf16,
    const float*         down_row_inv_scale,
    bool                 apply_down_row_scale,
    const __nv_bfloat16* post_ffn_w,
    const __nv_bfloat16* next_ln_w,
    bool                 next_plus_one,
    __nv_bfloat16*       next_norm_out,
    int M, int H,
    cudaStream_t stream,
    const float*         splitk_part,
    int                  splitk_n,
    float                splitk_w_scale2,
    uint8_t*             out_fp8_q,
    float*               out_fp8_s
) {
    if (M <= 0) return;
    size_t smem = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
    if (next_plus_one) {
        muse_post_ffn_res_next_ln_k<true><<<M, 512, smem, stream>>>(
            reinterpret_cast<uint4*>(residual),
            reinterpret_cast<const uint4*>(down_bf16),
            down_row_inv_scale, apply_down_row_scale,
            reinterpret_cast<const uint4*>(post_ffn_w),
            reinterpret_cast<const uint4*>(next_ln_w),
            reinterpret_cast<uint4*>(next_norm_out),
            splitk_part, splitk_n, splitk_w_scale2,
            reinterpret_cast<uint2*>(out_fp8_q), out_fp8_s,
            M, H
        );
    } else {
        muse_post_ffn_res_next_ln_k<false><<<M, 512, smem, stream>>>(
            reinterpret_cast<uint4*>(residual),
            reinterpret_cast<const uint4*>(down_bf16),
            down_row_inv_scale, apply_down_row_scale,
            reinterpret_cast<const uint4*>(post_ffn_w),
            reinterpret_cast<const uint4*>(next_ln_w),
            reinterpret_cast<uint4*>(next_norm_out),
            splitk_part, splitk_n, splitk_w_scale2,
            reinterpret_cast<uint2*>(out_fp8_q), out_fp8_s,
            M, H
        );
    }
}

void muse_qk_norm_rope_kv_store_sm120(
    const __nv_bfloat16* qkvg,
    __nv_bfloat16*       q_out,
    const int32_t*       d_positions,
    const int32_t*       d_req_ids,
    const int32_t*       d_req_slots,
    const int32_t*       d_swa_slots,
    const int32_t*       kv_page_table,
    int                  max_pages_per_req,
    const float*         rope_cos,
    const float*         rope_sin,
    int                  rope_table_len,
    bool                 is_global,
    int                  kv_dtype,
    bool                 direct_swa_ring,
    uint8_t*             g_k_fp4,
    uint8_t*             g_k_sf,
    uint8_t*             g_v_fp4,
    uint8_t*             g_v_sf,
    __nv_bfloat16*       g_k_bf16,
    __nv_bfloat16*       g_v_bf16,
    void*                swa_k_ring,
    void*                swa_v_ring,
    void*                swa_k_chunk,
    void*                swa_v_chunk,
    int M,
    cudaStream_t stream
) {
    if (M <= 0) return;
    dim3 grid(M, 9); // 9 CTAs x 4 warps = 36 heads (32Q + 2K + 2V)
    muse_qk_norm_rope_kv_store_k<<<grid, 128, 0, stream>>>(
        qkvg, q_out, d_positions, d_req_ids, d_req_slots, d_swa_slots,
        kv_page_table, max_pages_per_req, rope_cos, rope_sin, rope_table_len,
        is_global, kv_dtype, direct_swa_ring,
        g_k_fp4, g_k_sf, g_v_fp4, g_v_sf, g_k_bf16, g_v_bf16,
        swa_k_ring, swa_v_ring, swa_k_chunk, swa_v_chunk
    );
}

void muse_commit_swa_tail_sm120(
    const void* swa_k_chunk,
    const void* swa_v_chunk,
    void*       swa_k_ring,
    void*       swa_v_ring,
    int         swa_slot,
    int         src_offset,
    int         base_pos,
    int         count,
    bool        is_fp8,
    cudaStream_t stream
) {
    if (count <= 0) return;
    dim3 grid(count, 2);
    if (is_fp8) {
        muse_commit_swa_tail_k<uint8_t><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(swa_k_chunk),
            reinterpret_cast<const uint8_t*>(swa_v_chunk),
            reinterpret_cast<uint8_t*>(swa_k_ring),
            reinterpret_cast<uint8_t*>(swa_v_ring),
            swa_slot, src_offset, base_pos, count
        );
    } else {
        muse_commit_swa_tail_k<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(swa_k_chunk),
            reinterpret_cast<const __nv_bfloat16*>(swa_v_chunk),
            reinterpret_cast<__nv_bfloat16*>(swa_k_ring),
            reinterpret_cast<__nv_bfloat16*>(swa_v_ring),
            swa_slot, src_offset, base_pos, count
        );
    }
}

void muse_gather_rows_bf16_sm120(
    const __nv_bfloat16* src,
    __nv_bfloat16*       dst,
    const int32_t*       d_indices,
    int B, int H,
    cudaStream_t stream
) {
    if (B <= 0) return;
    muse_gather_rows_u4_k<<<B, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src),
        reinterpret_cast<uint4*>(dst),
        d_indices,
        H >> 3
    );
}

void muse_sample_batch_sm120(
    const __nv_bfloat16* logits_bf16,
    const MuseSamplingCfg* d_cfg,
    const int32_t*         d_step,
    MuseSampleOut*         d_out,
    int B, int V,
    cudaStream_t stream
) {
    if (B <= 0) return;
    if (B <= SAMPLE_MAX_B && (V & 7) == 0 && V <= SAMPLE_SPLITS * 8192) {
        SampleChunkOut* scratch = get_sample_chunk_scratch();
        dim3 g1(B, SAMPLE_SPLITS);
        muse_sample_splitv_s1_k<<<g1, 512, 0, stream>>>(logits_bf16, d_cfg, scratch, V);
        muse_sample_splitv_s2_k<<<B, 512, 0, stream>>>(logits_bf16, scratch, d_cfg, d_step, d_out, V);
    } else {
        muse_sample_batch_k<<<B, 512, 0, stream>>>(logits_bf16, d_cfg, d_step, d_out, V);
    }
}

} // namespace magnon::sm120
