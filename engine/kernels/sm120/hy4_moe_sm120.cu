// Magnon SM120 (Blackwell RTX PRO 6000) Qwen4-Inspired Dual-Path NVFP4 LatentMoE Kernels
//   512 Routed Experts, Top-16, Latent Dim 1536 -> 1536 -> 1536, swiglu_limit = 10.0, scale = 3.998
//   - Path 1 (Decode / Verify / W4A16 ref): Qwen4-style fused cvt.rn.f16x2.e2m1x2 GEMV + SwiGLU-limit (0 spills!)
//   - Path 2 (Prefill / High-Batch W4A4): Single-launch persistent SM120 native
//             `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` Grouped-MoE!

#include "magnon/kernels/hy4_sm120.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace magnon::sm120 {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Single hardware instruction on SM120: packed e2m1x2 byte -> __half2
__device__ __forceinline__ __half2 unpack_fp4x2_h2(uint8_t packed) {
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

// Hardware SM120 FP32x2 -> packed E2M1x2 byte
__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t res = 0;
    asm("{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1; cvt.u32.u8 %0, tmp; }"
        : "=r"(res) : "f"(a), "f"(b));
    return static_cast<uint8_t>(res & 0xFFu);
#else
    auto q1 = [](float x) -> uint8_t {
        uint8_t s = (x < 0.0f) ? 8u : 0u;
        float ax = fabsf(x);
        uint8_t c = 0;
        if      (ax > 5.00f) c = 7;
        else if (ax >= 3.50f) c = 6;
        else if (ax > 2.50f) c = 5;
        else if (ax >= 1.75f) c = 4;
        else if (ax > 1.25f) c = 3;
        else if (ax >= 0.75f) c = 2;
        else if (ax > 0.25f) c = 1;
        return s | c;
    };
    return q1(a) | (q1(b) << 4);
#endif
}

__device__ __forceinline__ float moe_ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ float    g_moe_router_sc[512];
__device__ float    g_moe_router_ch[512];
__device__ uint32_t g_moe_router_done;

// T == 1 8-in-1 Decode Router Mega-Kernel (grid=512, block=128):
// Replaces: cuBLASLt router (2 launches) + 2 memsets + topk16 + prefix + scatter + quant_nvfp4<true>!
//   - All 512 CTAs compute 1 expert logit (K=3072 @ 93%+ BW) AND zero routed_f32[0..1535] (512x3 exact)!
//   - Last arriving CTA picks exact Top-16, writes tile_expert[0..15] / sorted_w[0..15] / num_tiles=16,
//     AND quantizes x_lat[1, 1536] -> x_fp4_q[0..15, 768] + x_fp4_sf[0..15, 96] in-place!
__global__ void __launch_bounds__(128) hy4_moe_router_topk_quant_m1_k(
    const uint4*         __restrict__ x_full_u4,    // [1, 384] (3072 BF16)
    const uint4*         __restrict__ gate_w_u4,    // [512, 384]
    const float*         __restrict__ gate_bias,    // [512]
    const __nv_bfloat16* __restrict__ x_lat,        // [1, 1536]
    const float*         __restrict__ w13_in_scale, // [512]
    int32_t*             __restrict__ tile_expert,  // [16]
    float*               __restrict__ sorted_w,     // [16]
    int32_t*             __restrict__ num_tiles,    // [1]
    uint8_t*             __restrict__ x_fp4_q,      // [16, 768]
    uint8_t*             __restrict__ x_fp4_sf,     // [16, 96]
    float*               __restrict__ routed_f32    // [1536] (zeroed for free!)
) {
    const int e    = blockIdx.x; // 0..511
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3
    const int lane = tid & 31;

    // Zero routed_f32[e*3 .. e*3+2] for FREE (512 * 3 = 1536 floats exact -> eliminates cudaMemsetAsync!)
    if (tid < 3) routed_f32[e * 3 + tid] = 0.0f;

    // 1. Router GEMV for expert e: K=3072 = 384 uint4 -> 3 uint4/thread across 128 threads!
    const uint4* w_row = gate_w_u4 + static_cast<int64_t>(e) * 384;
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int c = k * 128 + tid;
        const uint4 wv = __ldg(w_row + c);
        const uint4 xv = __ldg(x_full_u4 + c);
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
    __shared__ float s_w[4];
    __shared__ int   s_is_last;
    __shared__ float s_top_in_sc[16];
    float wsum = warp_sum(acc0 + acc1);
    if (lane == 0) s_w[wid] = wsum;
    __syncthreads();

    if (tid == 0) {
        float logit = __bfloat162float(__float2bfloat16((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])));
        float sc = fast_sigmoid(logit);
        g_moe_router_sc[e] = sc;
        g_moe_router_ch[e] = sc + gate_bias[e];
        __threadfence();
        uint32_t old = atomicAdd(&g_moe_router_done, 1u);
        if (old == 511u) {
            g_moe_router_done = 0u;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    // 2. Last arriving CTA: Warp 0 picks exact Top-16 across 512 experts (L2-coherent ld.global.cg!)
    if (wid == 0) {
        float sc[16], ch[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = i * 32 + lane;
            sc[i] = moe_ld_cg_f32(&g_moe_router_sc[idx]);
            ch[i] = moe_ld_cg_f32(&g_moe_router_ch[idx]);
        }
        float picked_w[16];
        float sum_w = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float best_c = -1e38f;
            int   best_e = 0;
            float best_s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (ch[i] > best_c) { best_c = ch[i]; best_e = i * 32 + lane; best_s = sc[i]; }
            }
            float w_c = best_c; int w_e = best_e; float w_s = best_s;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float oc = __shfl_xor_sync(0xffffffffu, w_c, off);
                int   oe = __shfl_xor_sync(0xffffffffu, w_e, off);
                float os = __shfl_xor_sync(0xffffffffu, w_s, off);
                if (oc > w_c || (oc == w_c && oe < w_e)) { w_c = oc; w_e = oe; w_s = os; }
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i * 32 + lane == w_e) ch[i] = -1e38f;
            }
            if (lane == 0) {
                s_top_in_sc[k] = w13_in_scale[w_e];
                tile_expert[k] = w_e;
                picked_w[k]    = w_s;
                sum_w += w_s;
            }
        }
        if (lane == 0) {
            float inv = models::HY4_ROUTED_SCALE / (sum_w + 1e-20f);
            #pragma unroll
            for (int k = 0; k < 16; ++k) sorted_w[k] = picked_w[k] * inv;
            num_tiles[0] = 16;
        }
    }
    __syncthreads();

    // 3. Quantize x_lat [1, 1536] -> x_fp4_q[0..15, 768] + x_fp4_sf[0..15, 96] in parallel (96 blocks x 16 experts!)
    // Load x_lat ONCE into SMEM (3 KB, 16-byte aligned!) and quantize across 128 threads -> 12 blocks/thread!
    __shared__ alignas(16) __nv_bfloat16 s_xlat[1536];
    for (int i = tid; i < 192; i += 128) {
        reinterpret_cast<uint4*>(s_xlat)[i] = reinterpret_cast<const uint4*>(x_lat)[i];
    }
    __syncthreads();

    // 16 experts x 96 blocks = 1,536 blocks -> 12 iterations across 128 threads!
    for (int idx = tid; idx < 16 * 96; idx += 128) {
        const int k   = idx / 96;
        const int blk = idx - k * 96;
        const float in_sc = s_top_in_sc[k];
        const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(s_xlat + blk * 16);
        float xv[16];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 f = __bfloat1622float2(src2[j]);
            xv[2 * j]     = f.x;
            xv[2 * j + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        float s_raw = fminf(amax / (6.0f * in_sc), 448.0f);
        uint8_t s_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
        float s_f = __half2float(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3));
        float eff = s_f * in_sc;
        float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        uint8_t pk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            pk[j] = cvt_f32x2_to_e2m1x2(xv[2 * j] * inv, xv[2 * j + 1] * inv);
        }
        reinterpret_cast<uint2*>(x_fp4_q + k * 768)[blk] = *reinterpret_cast<const uint2*>(pk);
        x_fp4_sf[k * 96 + blk] = s_fp8;
    }
}

// 16-CTA Parallel TopK16 + NVFP4 x_lat Quantization for M == 1 (16 CTAs x 96 threads = 1,536 threads!):
//   - Eliminates __threadfence() + atomicAdd barrier + 12-iteration serial 1-SM quantization (~12.7 us -> ~1.5 us!)
//   - Every CTA k=0..15 reads the 1 KB L2-hot router_logits[512], finds exact Top-16 in warp 0 (~0.4 us),
//     CTA 0 writes tile_expert/sorted_w/num_tiles, and ALL 96 threads of CTA k quantize 1 block each in parallel!
__global__ void __launch_bounds__(96) hy4_moe_topk_quant_m1_parallel_k(
    const __nv_bfloat16* __restrict__ router_logits, // [512]
    const float*         __restrict__ gate_bias,     // [512]
    const __nv_bfloat16* __restrict__ x_lat,         // [1536]
    const float*         __restrict__ w13_in_scale,  // [512]
    int32_t*             __restrict__ tile_expert,   // [16]
    float*               __restrict__ sorted_w,      // [16]
    int32_t*             __restrict__ num_tiles,     // [1]
    uint8_t*             __restrict__ x_fp4_q,       // [16, 768]
    uint8_t*             __restrict__ x_fp4_sf       // [16, 96]
) {
    const int k_slot = blockIdx.x; // 0..15
    const int tid    = threadIdx.x; // 0..95
    const int wid    = tid >> 5;
    const int lane   = tid & 31;

    __shared__ float s_my_in_sc;

    // 1. Warp 0 computes exact Top-16 across 512 L2-hot logits (identical tie-breaking to router_topk_quant_m1_k!)
    if (wid == 0) {
        float sc[16], ch[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = i * 32 + lane;
            float s = fast_sigmoid(__bfloat162float(__ldg(router_logits + idx)));
            sc[i] = s;
            ch[i] = s + __ldg(gate_bias + idx);
        }
        float picked_w[16];
        float sum_w = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float best_c = -1e38f;
            int   best_e = 0;
            float best_s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (ch[i] > best_c) { best_c = ch[i]; best_e = i * 32 + lane; best_s = sc[i]; }
            }
            float w_c = best_c; int w_e = best_e; float w_s = best_s;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float oc = __shfl_xor_sync(0xffffffffu, w_c, off);
                int   oe = __shfl_xor_sync(0xffffffffu, w_e, off);
                float os = __shfl_xor_sync(0xffffffffu, w_s, off);
                if (oc > w_c || (oc == w_c && oe < w_e)) { w_c = oc; w_e = oe; w_s = os; }
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i * 32 + lane == w_e) ch[i] = -1e38f;
            }
            if (lane == 0) {
                if (k == k_slot) s_my_in_sc = __ldg(w13_in_scale + w_e);
                if (k_slot == 0) {
                    tile_expert[k] = w_e;
                    picked_w[k]    = w_s;
                    sum_w += w_s;
                }
            }
        }
        if (k_slot == 0 && lane == 0) {
            float inv = models::HY4_ROUTED_SCALE / (sum_w + 1e-20f);
            #pragma unroll
            for (int k = 0; k < 16; ++k) sorted_w[k] = picked_w[k] * inv;
            num_tiles[0] = 16;
        }
    }

    // 2. Simultaneously load this thread's 16-elem block of x_lat (100% L2-hot, 1 block per thread!)
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_lat + tid * 16);
    uint4 xv0 = __ldg(x_u4 + 0);
    uint4 xv1 = __ldg(x_u4 + 1);
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    float xv[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fa = __bfloat1622float2(xb0[j]);
        float2 fb = __bfloat1622float2(xb1[j]);
        xv[2 * j]     = fa.x; xv[2 * j + 1] = fa.y;
        xv[8 + 2 * j] = fb.x; xv[9 + 2 * j] = fb.y;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
    }
    __syncthreads();

    const float in_sc = s_my_in_sc;
    float s_raw = fminf(amax / (6.0f * in_sc), 448.0f);
    uint8_t s_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
    float s_f = __half2float(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3));
    float eff = s_f * in_sc;
    float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
    uint8_t pk[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        pk[j] = cvt_f32x2_to_e2m1x2(xv[2 * j] * inv, xv[2 * j + 1] * inv);
    }
    reinterpret_cast<uint2*>(x_fp4_q + k_slot * 768)[tid] = *reinterpret_cast<const uint2*>(pk);
    x_fp4_sf[k_slot * 96 + tid] = s_fp8;
}

// Single-CTA Fused TopK16 + PrefixScan + M-Tile + Scatter for 2 <= T <= 16 (DFly2.1 W=8!)
// Eliminates cudaMemsetAsync(exp_counts) + 2 extra launches (-82 launches + 41 memsets/step!)
__global__ void __launch_bounds__(512) hy4_moe_topk_prefix_scatter_smallt_k(
    const __nv_bfloat16* __restrict__ router_logits, // [T, 512]
    const float*         __restrict__ bias,          // [512]
    int32_t*             __restrict__ exp_offsets,   // [513]
    int32_t*             __restrict__ active_exps,   // [512]
    int32_t*             __restrict__ num_active,    // [1]
    int32_t*             __restrict__ tile_expert,   // [max_tiles]
    int32_t*             __restrict__ tile_m_off,    // [max_tiles]
    int32_t*             __restrict__ num_tiles,     // [1]
    int32_t*             __restrict__ sorted_tok,    // [T * 16]
    float*               __restrict__ sorted_w,      // [T * 16]
    int32_t* __restrict__ sorted_route,
    int T, int tile_m, const int32_t* __restrict__ row_len
) {
    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;    // 0..15 (1 warp per token for T <= 16!)
    const int lane = tid & 31;

    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_tid[16][16];
    __shared__ float   s_tw[16][16];
    __shared__ int32_t s_wc[16], s_wa[16], s_wt[16];

    s_cnt[tid] = 0;
    __syncthreads();

    // 1. Top-16 per token (wid < T)
    if (wid < T && (!row_len || (wid & 7) < row_len[wid >> 3])) {
        const __nv_bfloat16* row = router_logits + static_cast<int64_t>(wid) * 512;
        float sc[16], ch[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int e = i * 32 + lane;
            float s = fast_sigmoid(__bfloat162float(row[e]));
            sc[i] = s;
            ch[i] = s + bias[e];
        }
        int32_t picked_id[16];
        float   picked_w[16];
        float   sum_w = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float best_c = -1e38f; int best_e = 0; float best_s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (ch[i] > best_c) { best_c = ch[i]; best_e = i * 32 + lane; best_s = sc[i]; }
            }
            float w_c = best_c; int w_e = best_e; float w_s = best_s;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float oc = __shfl_xor_sync(0xffffffffu, w_c, off);
                int   oe = __shfl_xor_sync(0xffffffffu, w_e, off);
                float os = __shfl_xor_sync(0xffffffffu, w_s, off);
                if (oc > w_c || (oc == w_c && oe < w_e)) { w_c = oc; w_e = oe; w_s = os; }
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i * 32 + lane == w_e) ch[i] = -1e38f;
            }
            if (lane == 0) {
                picked_id[k] = w_e;
                picked_w[k]  = w_s;
                sum_w += w_s;
                atomicAdd(&s_cnt[w_e], 1);
            }
        }
        if (lane == 0) {
            float inv = models::HY4_ROUTED_SCALE / (sum_w + 1e-20f);
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                s_tid[wid][k] = picked_id[k];
                s_tw[wid][k]  = picked_w[k] * inv;
            }
        }
    }
    __syncthreads();

    // 2. 512-thread parallel prefix scan + active compaction + M-tile worklist
    const int32_t c   = s_cnt[tid];
    const int32_t act = (c > 0) ? 1 : 0;
    const int32_t til = (c > 0) ? ((c + tile_m - 1) / tile_m) : 0;
    int32_t sc = c, sa = act, st = til;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t pc = __shfl_up_sync(0xffffffffu, sc, off);
        int32_t pa = __shfl_up_sync(0xffffffffu, sa, off);
        int32_t pt = __shfl_up_sync(0xffffffffu, st, off);
        if (lane >= off) { sc += pc; sa += pa; st += pt; }
    }
    if (lane == 31) { s_wc[wid] = sc; s_wa[wid] = sa; s_wt[wid] = st; }
    __syncthreads();
    if (wid == 0) {
        int32_t wc = (lane < 16) ? s_wc[lane] : 0;
        int32_t wa = (lane < 16) ? s_wa[lane] : 0;
        int32_t wt = (lane < 16) ? s_wt[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int32_t pc = __shfl_up_sync(0xffffffffu, wc, off);
            int32_t pa = __shfl_up_sync(0xffffffffu, wa, off);
            int32_t pt = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) { wc += pc; wa += pa; wt += pt; }
        }
        if (lane < 16) { s_wc[lane] = wc - s_wc[lane]; s_wa[lane] = wa - s_wa[lane]; s_wt[lane] = wt - s_wt[lane]; }
    }
    __syncthreads();
    const int32_t excl_c = s_wc[wid] + (sc - c);
    const int32_t excl_a = s_wa[wid] + (sa - act);
    const int32_t excl_t = s_wt[wid] + (st - til);
    exp_offsets[tid] = excl_c;
    s_cur[tid]       = excl_c;
    if (tid == 511) {
        exp_offsets[512] = excl_c + c;
        num_active[0]    = excl_a + act;
        num_tiles[0]     = excl_t + til;
    }
    if (c > 0) {
        active_exps[excl_a] = tid;
        for (int ti = 0; ti < til; ++ti) {
            tile_expert[excl_t + ti] = tid;
            tile_m_off[excl_t + ti]  = ti * tile_m;
        }
    }
    __syncthreads();

    // 3. Scatter all T*16 assignments into sorted_tok / sorted_w in SMEM-accelerated parallel!
    if (tid < T * 16 && (!row_len || ((tid >> 4) & 7) < row_len[tid >> 7])) {
        int t = tid >> 4;
        int k = tid & 15;
        int e = s_tid[t][k];
        int pos = atomicAdd(&s_cur[e], 1);
        if (sorted_route) sorted_route[pos] = tid;
        sorted_tok[pos] = t;
        sorted_w[pos]   = s_tw[t][k];
    }
}

// ============================================================================
// 1. Router Top-16 Selection (512 experts, sigmoid + bias, unbiased norm * 3.998)
// ============================================================================

// 1 warp per token (32 lanes x 16 experts/lane = 512 experts!) -> 0 SMEM, exact Top-16!
__global__ void __launch_bounds__(128) hy4_moe_router_topk16_k(
    const __nv_bfloat16* __restrict__ router_logits, // [T, 512]
    const float*         __restrict__ bias,          // [512] FP32
    int32_t*             __restrict__ topk_ids,      // [T, 16]
    float*               __restrict__ topk_weights,  // [T, 16]
    int32_t*             __restrict__ exp_counts,    // [512] (zeroed before launch!)
    int T, const int32_t* __restrict__ row_len
) {
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= T) return;
    if (row_len && (wid & 7) >= row_len[wid >> 3]) {
        if (lane < 16) topk_ids[static_cast<int64_t>(wid) * 16 + lane] = -1; // no assignment
        return;
    }

    const __nv_bfloat16* row = router_logits + static_cast<int64_t>(wid) * 512;
    float sc[16], ch[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = i * 32 + lane;
        float s = fast_sigmoid(__bfloat162float(row[e]));
        sc[i] = s;
        ch[i] = s + bias[e];
    }

    int32_t picked_id[16];
    float   picked_w[16];
    float   sum_w = 0.0f;

    // 16 warp-wide argmax rounds (0 stack frame: constant-index unrolled update!)
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float best_c = -1e38f;
        int   best_e = 0;
        float best_s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (ch[i] > best_c) { best_c = ch[i]; best_e = i * 32 + lane; best_s = sc[i]; }
        }

        float w_c = best_c;
        int   w_e = best_e;
        float w_s = best_s;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float oc = __shfl_xor_sync(0xffffffffu, w_c, off);
            int   oe = __shfl_xor_sync(0xffffffffu, w_e, off);
            float os = __shfl_xor_sync(0xffffffffu, w_s, off);
            if (oc > w_c || (oc == w_c && oe < w_e)) {
                w_c = oc; w_e = oe; w_s = os;
            }
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i * 32 + lane == w_e) ch[i] = -1e38f;
        }
        if (lane == 0) {
            picked_id[k] = w_e;
            picked_w[k]  = w_s;
            sum_w += w_s;
            atomicAdd(&exp_counts[w_e], 1);
        }
    }

    if (lane == 0) {
        float inv = models::HY4_ROUTED_SCALE / (sum_w + 1e-20f);
        int32_t* oid = topk_ids + static_cast<int64_t>(wid) * 16;
        float*   ow  = topk_weights + static_cast<int64_t>(wid) * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            oid[k] = picked_id[k];
            ow[k]  = picked_w[k] * inv;
        }
    }
}

// Fully parallel 512-thread (16-warp 2-level) prefix scan + active_exps compaction + M-tile worklist (2 barriers total!)
__global__ void __launch_bounds__(512) hy4_moe_prefix_and_tiles_k(
    const int32_t* __restrict__ exp_counts,  // [512]
    int32_t*       __restrict__ exp_offsets, // [513]
    int32_t*       __restrict__ exp_cursors, // [512]
    int32_t*       __restrict__ active_exps, // [512]
    int32_t*       __restrict__ num_active,  // [1]
    int32_t*       __restrict__ tile_expert, // [max_tiles]
    int32_t*       __restrict__ tile_m_off,  // [max_tiles]
    int32_t*       __restrict__ num_tiles,   // [1]
    int tile_m
) {
    const int e    = threadIdx.x; // 0..511
    const int wid  = e >> 5;      // 0..15
    const int lane = e & 31;      // 0..31

    const int32_t c   = exp_counts[e];
    const int32_t act = (c > 0) ? 1 : 0;
    const int32_t til = (c > 0) ? ((c + tile_m - 1) / tile_m) : 0;

    int32_t sc = c, sa = act, st = til;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t pc = __shfl_up_sync(0xffffffffu, sc, off);
        int32_t pa = __shfl_up_sync(0xffffffffu, sa, off);
        int32_t pt = __shfl_up_sync(0xffffffffu, st, off);
        if (lane >= off) { sc += pc; sa += pa; st += pt; }
    }

    __shared__ int32_t s_wc[16], s_wa[16], s_wt[16];
    if (lane == 31) { s_wc[wid] = sc; s_wa[wid] = sa; s_wt[wid] = st; }
    __syncthreads();

    if (wid == 0) {
        int32_t wc = (lane < 16) ? s_wc[lane] : 0;
        int32_t wa = (lane < 16) ? s_wa[lane] : 0;
        int32_t wt = (lane < 16) ? s_wt[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int32_t pc = __shfl_up_sync(0xffffffffu, wc, off);
            int32_t pa = __shfl_up_sync(0xffffffffu, wa, off);
            int32_t pt = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) { wc += pc; wa += pa; wt += pt; }
        }
        if (lane < 16) {
            s_wc[lane] = wc - s_wc[lane]; // exclusive warp offset
            s_wa[lane] = wa - s_wa[lane];
            s_wt[lane] = wt - s_wt[lane];
        }
    }
    __syncthreads();

    const int32_t excl_c = s_wc[wid] + (sc - c);
    const int32_t excl_a = s_wa[wid] + (sa - act);
    const int32_t excl_t = s_wt[wid] + (st - til);
    exp_offsets[e] = excl_c;
    exp_cursors[e] = excl_c;
    if (e == 511) {
        exp_offsets[512] = excl_c + c;
        num_active[0]    = excl_a + act;
        num_tiles[0]     = excl_t + til;
    }
    if (c > 0) {
        active_exps[excl_a] = e;
        for (int t = 0; t < til; ++t) {
            tile_expert[excl_t + t] = e;
            tile_m_off[excl_t + t]  = t * tile_m;
        }
    }
}

// Scatter (token_id, routing_weight) into expert-sorted arrays
__global__ void __launch_bounds__(256) hy4_moe_scatter_tokens_k(
    const int32_t* __restrict__ topk_ids,     // [T, 16]
    const float*   __restrict__ topk_weights, // [T, 16]
    int32_t*       __restrict__ exp_cursors,  // [512]
    int32_t*       __restrict__ sorted_tok,   // [T * 16]
    float*         __restrict__ sorted_w,     // [T * 16]
    int32_t* __restrict__ sorted_route,
    int T
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= T * 16) return;
    int t = idx >> 4;
    int e = topk_ids[idx];
    if (e < 0) return;
    float w = topk_weights[idx];
    int pos = atomicAdd(&exp_cursors[e], 1);
    if (sorted_route) sorted_route[pos] = idx;
    sorted_tok[pos] = t;
    sorted_w[pos]   = w;
}

// ============================================================================
// 2. Path 1: Qwen4-Inspired SM120 Fused NVFP4 MoE GEMV (Decode / Verify / W4A16)
//    - Grid: x = 1536 / 4 = 384 row-groups, y = max_active_slots (skips >= num_active!)
//    - Each warp computes 1 output row of BOTH gate & up simultaneously, applies
//      exact swiglu_limit=10.0 clamp in BF16 -> silu(g) * u -> writes act_mid!
// ============================================================================

// Helper: quantize + dequantize 16-elem block in registers when exact W4A4 decode parity is desired
__device__ __forceinline__ void apply_w4a4_act_block16(float x[16], float input_scale) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(x[i]));
    float s_raw = fminf(amax / (6.0f * input_scale), 448.0f);
    uint8_t s_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
    float s_f = __half2float(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3));
    float eff = s_f * input_scale;
    float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t pk = cvt_f32x2_to_e2m1x2(x[2 * i] * inv, x[2 * i + 1] * inv);
        float2 f = __half22float2(unpack_fp4x2_h2(pk));
        x[2 * i]     = f.x * eff;
        x[2 * i + 1] = f.y * eff;
    }
}

template <int MAX_M_TILE, bool QUANT_ACT>
__global__ void __launch_bounds__(128) hy4_moe_w13_gemv_swiglu_k(
    const __nv_bfloat16* __restrict__ x_lat,       // [T, 1536]
    const int32_t*       __restrict__ exp_offsets, // [513]
    const int32_t*       __restrict__ sorted_tok,  // [T*16]
    const int32_t*       __restrict__ tile_expert, // [num_tiles]
    const int32_t*       __restrict__ tile_m_off,  // [num_tiles]
    const int32_t*       __restrict__ num_tiles,   // [1]
    const uint8_t*       __restrict__ w13_qdata,   // [512, 3072, 768]
    const uint8_t*       __restrict__ w13_scale,   // [512, 3072, 96]
    const float*         __restrict__ w13_scale2,  // [512]
    const float*         __restrict__ w13_in_sc,   // [512]
    __nv_bfloat16*       __restrict__ act_mid      // [T*16, 1536]
) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles[0]) return;
    const int e    = tile_expert[tile_idx];
    const int m_o  = tile_m_off[tile_idx];
    const int off0 = exp_offsets[e];
    const int cnt  = exp_offsets[e + 1] - off0;
    const int m_n  = min(MAX_M_TILE, cnt - m_o);
    if (m_n <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid; // 0..1535 (gate row = row, up row = 1536 + row)
    if (row >= 1536) return;

    const float ws2   = w13_scale2[e];
    const float in_sc = w13_in_sc[e];

    // Stage m_n x 1536 BF16 input rows into SMEM ONCE for all 4 warps (max 8 x 3072B = 24 KB!)
    __shared__ __nv_bfloat16 s_x[MAX_M_TILE][1536];
    for (int m = 0; m < m_n; ++m) {
        int tok = sorted_tok[off0 + m_o + m];
        const uint4* src = reinterpret_cast<const uint4*>(x_lat + static_cast<int64_t>(tok) * 1536);
        uint4* dst = reinterpret_cast<uint4*>(s_x[m]);
        for (int i = threadIdx.x; i < 192; i += 128) dst[i] = src[i];
    }
    __syncthreads();

    const uint2* gq_u2 = reinterpret_cast<const uint2*>(
        w13_qdata + (static_cast<int64_t>(e) * 3072 + row) * 768
    );
    const uint2* uq_u2 = reinterpret_cast<const uint2*>(
        w13_qdata + (static_cast<int64_t>(e) * 3072 + 1536 + row) * 768
    );
    const uint8_t* gs_p = w13_scale + (static_cast<int64_t>(e) * 3072 + row) * 96;
    const uint8_t* us_p = w13_scale + (static_cast<int64_t>(e) * 3072 + 1536 + row) * 96;

    float g_acc[MAX_M_TILE], u_acc[MAX_M_TILE];
    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    // 96 blocks of 16 elems = 3 iterations x 32 lanes (100% coalesced 8B uint2 loads!)
    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        int blk = iter * 32 + lane; // 0..95
        uint2 gv = gq_u2[blk];
        uint2 uv = uq_u2[blk];
        float gsc = __half2float(__nv_cvt_fp8_to_halfraw(gs_p[blk], __NV_E4M3)) * ws2;
        float usc = __half2float(__nv_cvt_fp8_to_halfraw(us_p[blk], __NV_E4M3)) * ws2;

        float gw[16], uw[16];
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gv);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&uv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 fg = __half22float2(unpack_fp4x2_h2(gb[j]));
            float2 fu = __half22float2(unpack_fp4x2_h2(ub[j]));
            gw[2 * j] = fg.x; gw[2 * j + 1] = fg.y;
            uw[2 * j] = fu.x; uw[2 * j + 1] = fu.y;
        }

        #pragma unroll
        for (int m = 0; m < MAX_M_TILE; ++m) {
            if (m < m_n) {
                const uint4* xr = reinterpret_cast<const uint4*>(s_x[m] + blk * 16);
                uint4 x0 = xr[0], x1 = xr[1];
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float xv[16];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]);
                    float2 f1 = __bfloat1622float2(b1[j]);
                    xv[2 * j]     = f0.x; xv[2 * j + 1]     = f0.y;
                    xv[8 + 2 * j] = f1.x; xv[8 + 2 * j + 1] = f1.y;
                }
                if constexpr (QUANT_ACT) {
                    apply_w4a4_act_block16(xv, in_sc);
                }
                float gd = 0.0f, ud = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    gd = fmaf(xv[j], gw[j], gd);
                    ud = fmaf(xv[j], uw[j], ud);
                }
                g_acc[m] = fmaf(gd, gsc, g_acc[m]);
                u_acc[m] = fmaf(ud, usc, u_acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) {
        if (m < m_n) {
            float gsum = warp_sum(g_acc[m]);
            float usum = warp_sum(u_acc[m]);
            if (lane == 0) {
                // Exact Hy4.1-flash swiglu_limit=10.0 clamp in BF16!
                float gc = fminf(__bfloat162float(__float2bfloat16(gsum)), models::HY4_SWIGLU_LIMIT);
                float uc = fminf(fmaxf(__bfloat162float(__float2bfloat16(usum)), -models::HY4_SWIGLU_LIMIT), models::HY4_SWIGLU_LIMIT);
                float out = (gc * fast_sigmoid(gc)) * uc;
                act_mid[static_cast<int64_t>(off0 + m_o + m) * 1536 + row] = __float2bfloat16(out);
            }
        }
    }
}

template <int MAX_M_TILE, bool QUANT_ACT>
__global__ void __launch_bounds__(128) hy4_moe_w2_gemv_scatter_k(
    const __nv_bfloat16* __restrict__ act_mid,     // [T*16, 1536]
    const int32_t*       __restrict__ exp_offsets, // [513]
    const int32_t*       __restrict__ sorted_tok,  // [T*16]
    const float*         __restrict__ sorted_w,    // [T*16]
    const int32_t*       __restrict__ tile_expert, // [num_tiles]
    const int32_t*       __restrict__ tile_m_off,  // [num_tiles]
    const int32_t*       __restrict__ num_tiles,   // [1]
    const uint8_t*       __restrict__ w2_qdata,    // [512, 1536, 768]
    const uint8_t*       __restrict__ w2_scale,    // [512, 1536, 96]
    const float*         __restrict__ w2_scale2,   // [512]
    const float*         __restrict__ w2_in_sc,    // [512]
    float*               __restrict__ routed_f32   // [T, 1536]
) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles[0]) return;
    const int e    = tile_expert[tile_idx];
    const int m_o  = tile_m_off[tile_idx];
    const int off0 = exp_offsets[e];
    const int cnt  = exp_offsets[e + 1] - off0;
    const int m_n  = min(MAX_M_TILE, cnt - m_o);
    if (m_n <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= 1536) return;

    const float ws2   = w2_scale2[e];
    const float in_sc = w2_in_sc[e];

    __shared__ __nv_bfloat16 s_x[MAX_M_TILE][1536];
    for (int m = 0; m < m_n; ++m) {
        const uint4* src = reinterpret_cast<const uint4*>(act_mid + static_cast<int64_t>(off0 + m_o + m) * 1536);
        uint4* dst = reinterpret_cast<uint4*>(s_x[m]);
        for (int i = threadIdx.x; i < 192; i += 128) dst[i] = src[i];
    }
    __syncthreads();

    const uint2* wq_u2 = reinterpret_cast<const uint2*>(
        w2_qdata + (static_cast<int64_t>(e) * 1536 + row) * 768
    );
    const uint8_t* ws_p = w2_scale + (static_cast<int64_t>(e) * 1536 + row) * 96;

    float acc[MAX_M_TILE];
    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        int blk = iter * 32 + lane;
        uint2 wv = wq_u2[blk];
        float wsc = __half2float(__nv_cvt_fp8_to_halfraw(ws_p[blk], __NV_E4M3)) * ws2;
        float ww[16];
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 fw = __half22float2(unpack_fp4x2_h2(wb[j]));
            ww[2 * j] = fw.x; ww[2 * j + 1] = fw.y;
        }
        #pragma unroll
        for (int m = 0; m < MAX_M_TILE; ++m) {
            if (m < m_n) {
                const uint4* xr = reinterpret_cast<const uint4*>(s_x[m] + blk * 16);
                uint4 x0 = xr[0], x1 = xr[1];
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float xv[16];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]);
                    float2 f1 = __bfloat1622float2(b1[j]);
                    xv[2 * j]     = f0.x; xv[2 * j + 1]     = f0.y;
                    xv[8 + 2 * j] = f1.x; xv[8 + 2 * j + 1] = f1.y;
                }
                if constexpr (QUANT_ACT) {
                    apply_w4a4_act_block16(xv, in_sc);
                }
                float d = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) d = fmaf(xv[j], ww[j], d);
                acc[m] = fmaf(d, wsc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) {
        if (m < m_n) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) {
                int assign = off0 + m_o + m;
                int tok = sorted_tok[assign];
                float rw = sorted_w[assign];
                atomicAdd(&routed_f32[static_cast<int64_t>(tok) * 1536 + row], sum * rw);
            }
        }
    }
}

// 16-Row Fused W13 W4A4 GEMV + SwiGLU-limit + Direct NVFP4 Block-16 Quantization (Decode W=1 & DFly W=8):
//   - 256 threads = 16 half-warps of 16 lanes (16 consecutive output rows = 1 exact NVFP4 block-16!)
//   - Coalesced 128-bit uint4 weight loads (3x uint4/lane = 768 B/row, 2x wider than old uint2!)
//   - Eliminates separate hy4_moe_quant_nvfp4_k<false> launch + act_mid BF16 DRAM round-trip!
template <int MAX_M_TILE>
__global__ void __launch_bounds__(256) hy4_moe_w13_gemv_w4a4_fused_k(
    const uint8_t* __restrict__ x_fp4_q,     // [T*16, 768]
    const uint8_t* __restrict__ x_fp4_sf,    // [T*16, 96]
    const int32_t* __restrict__ exp_offsets, // [513] (unused if MAX_M_TILE==1)
    const int32_t* __restrict__ tile_expert, // [num_tiles]
    const int32_t* __restrict__ tile_m_off,  // [num_tiles] (unused if MAX_M_TILE==1)
    const int32_t* __restrict__ num_tiles,   // [1]
    const uint8_t* __restrict__ w13_qdata,   // [512, 3072, 768]
    const uint8_t* __restrict__ w13_scale,   // [512, 3072, 96]
    const float*   __restrict__ w13_scale2,  // [512]
    const float*   __restrict__ w13_in_sc,   // [512]
    const float*   __restrict__ w2_in_sc,    // [512]
    uint8_t*       __restrict__ mid_fp4_q,   // [T*16, 768]
    uint8_t*       __restrict__ mid_fp4_sf   // [T*16, 96]
) {
    const int tile_idx = blockIdx.y;
    if constexpr (MAX_M_TILE == 1) {
        if (tile_idx >= 16) return;
    } else {
        if (tile_idx >= num_tiles[0]) return;
    }
    const int e = tile_expert[tile_idx];
    int assign0, m_n;
    if constexpr (MAX_M_TILE == 1) {
        assign0 = tile_idx;
        m_n     = 1;
    } else {
        const int off0 = exp_offsets[e];
        const int cnt  = exp_offsets[e + 1] - off0;
        const int m_o  = tile_m_off[tile_idx];
        assign0 = off0 + m_o;
        m_n     = min(MAX_M_TILE, cnt - m_o);
        if (m_n <= 0) return;
    }

    const int tid  = threadIdx.x; // 0..255
    const int hw   = tid >> 4;    // 0..15 (16 half-warps = 16 output rows!)
    const int l16  = tid & 15;    // 0..15 (16 lanes x 3 uint4 = 48 uint4 = 768 B exact!)
    const int row  = blockIdx.x * 16 + hw;
    if (row >= 1536) return;

    const float alpha = w13_scale2[e] * w13_in_sc[e];

    // Stage X_fp4 split into lo/hi uint2 arrays (2-bank stride -> 0 SMEM bank conflicts across 16 lanes!)
    __shared__ uint2    s_xq_lo[MAX_M_TILE][49];
    __shared__ uint2    s_xq_hi[MAX_M_TILE][49];
    __shared__ uint16_t s_xsf[MAX_M_TILE][50];
    __shared__ float    s_swiglu[MAX_M_TILE][16];
    const int tot_u4 = m_n * 48;
    for (int i = tid; i < tot_u4; i += 256) {
        int m = i / 48;
        int c = i - m * 48;
        int a = assign0 + m;
        uint4 v = __ldg(reinterpret_cast<const uint4*>(x_fp4_q + static_cast<int64_t>(a) * 768) + c);
        s_xq_lo[m][c] = make_uint2(v.x, v.y);
        s_xq_hi[m][c] = make_uint2(v.z, v.w);
        s_xsf[m][c]   = __ldg(reinterpret_cast<const uint16_t*>(x_fp4_sf + static_cast<int64_t>(a) * 96) + c);
    }
    __syncthreads();

    const uint4* gq_u4     = reinterpret_cast<const uint4*>(w13_qdata + (static_cast<int64_t>(e) * 3072 + row) * 768);
    const uint4* uq_u4     = reinterpret_cast<const uint4*>(w13_qdata + (static_cast<int64_t>(e) * 3072 + 1536 + row) * 768);
    const uint16_t* gs_u16 = reinterpret_cast<const uint16_t*>(w13_scale + (static_cast<int64_t>(e) * 3072 + row) * 96);
    const uint16_t* us_u16 = reinterpret_cast<const uint16_t*>(w13_scale + (static_cast<int64_t>(e) * 3072 + 1536 + row) * 96);

    float g_acc[MAX_M_TILE], u_acc[MAX_M_TILE];
    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int c16 = iter * 16 + l16; // 0..47 (16 contiguous uint4 = 256 B = 2 full cache lines!)
        const uint4 gv = __ldg(gq_u4 + c16);
        const uint4 uv = __ldg(uq_u4 + c16);
        const uint16_t gs2 = __ldg(gs_u16 + c16);
        const uint16_t us2 = __ldg(us_u16 + c16);

        const float gsc0 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(gs2 & 0xFFu), __NV_E4M3)) * alpha;
        const float gsc1 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(gs2 >> 8),    __NV_E4M3)) * alpha;
        const float usc0 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(us2 & 0xFFu), __NV_E4M3)) * alpha;
        const float usc1 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(us2 >> 8),    __NV_E4M3)) * alpha;

        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gv);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&uv);

        // Process Block A (bytes 0..7) then Block B (bytes 8..15) sequentially so live regs stay <= 48 (0 spills!)
        {
            __half2 gw[8], uw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                gw[j] = unpack_fp4x2_h2(gb[j]);
                uw[j] = unpack_fp4x2_h2(ub[j]);
            }
            #pragma unroll
            for (int m = 0; m < MAX_M_TILE; ++m) {
                if (m < m_n) {
                    const uint2 xv = s_xq_lo[m][c16];
                    const float xsc0 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(s_xsf[m][c16] & 0xFFu), __NV_E4M3));
                    const uint8_t* xb = reinterpret_cast<const uint8_t*>(&xv);
                    __half2 x0 = unpack_fp4x2_h2(xb[0]), x1 = unpack_fp4x2_h2(xb[1]);
                    __half2 gd0 = __hmul2(x0, gw[0]), gd1 = __hmul2(x1, gw[1]);
                    __half2 ud0 = __hmul2(x0, uw[0]), ud1 = __hmul2(x1, uw[1]);
                    #pragma unroll
                    for (int j = 2; j < 8; j += 2) {
                        __half2 xa = unpack_fp4x2_h2(xb[j]), xb2 = unpack_fp4x2_h2(xb[j + 1]);
                        gd0 = __hfma2(xa, gw[j], gd0); gd1 = __hfma2(xb2, gw[j + 1], gd1);
                        ud0 = __hfma2(xa, uw[j], ud0); ud1 = __hfma2(xb2, uw[j + 1], ud1);
                    }
                    float2 gfA = __half22float2(__hadd2(gd0, gd1));
                    float2 ufA = __half22float2(__hadd2(ud0, ud1));
                    g_acc[m] = fmaf(gfA.x + gfA.y, gsc0 * xsc0, g_acc[m]);
                    u_acc[m] = fmaf(ufA.x + ufA.y, usc0 * xsc0, u_acc[m]);
                }
            }
        }
        {
            __half2 gw[8], uw[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                gw[j] = unpack_fp4x2_h2(gb[8 + j]);
                uw[j] = unpack_fp4x2_h2(ub[8 + j]);
            }
            #pragma unroll
            for (int m = 0; m < MAX_M_TILE; ++m) {
                if (m < m_n) {
                    const uint2 xv = s_xq_hi[m][c16];
                    const float xsc1 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(s_xsf[m][c16] >> 8), __NV_E4M3));
                    const uint8_t* xb = reinterpret_cast<const uint8_t*>(&xv);
                    __half2 y0 = unpack_fp4x2_h2(xb[0]), y1 = unpack_fp4x2_h2(xb[1]);
                    __half2 gd2 = __hmul2(y0, gw[0]), gd3 = __hmul2(y1, gw[1]);
                    __half2 ud2 = __hmul2(y0, uw[0]), ud3 = __hmul2(y1, uw[1]);
                    #pragma unroll
                    for (int j = 2; j < 8; j += 2) {
                        __half2 ya = unpack_fp4x2_h2(xb[j]), yb2 = unpack_fp4x2_h2(xb[j + 1]);
                        gd2 = __hfma2(ya, gw[j], gd2); gd3 = __hfma2(yb2, gw[j + 1], gd3);
                        ud2 = __hfma2(ya, uw[j], ud2); ud3 = __hfma2(yb2, uw[j + 1], ud3);
                    }
                    float2 gfB = __half22float2(__hadd2(gd2, gd3));
                    float2 ufB = __half22float2(__hadd2(ud2, ud3));
                    g_acc[m] = fmaf(gfB.x + gfB.y, gsc1 * xsc1, g_acc[m]);
                    u_acc[m] = fmaf(ufB.x + ufB.y, usc1 * xsc1, u_acc[m]);
                }
            }
        }
    }

    // 16-lane reduction within each half-warp -> exact BF16 SwiGLU-limit -> s_swiglu[m][hw]
    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) {
        if (m < m_n) {
            float gs = g_acc[m], us = u_acc[m];
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                gs += __shfl_xor_sync(0xffffffffu, gs, off);
                us += __shfl_xor_sync(0xffffffffu, us, off);
            }
            if (l16 == 0) {
                float gc = fminf(__bfloat162float(__float2bfloat16(gs)), models::HY4_SWIGLU_LIMIT);
                float uc = fminf(fmaxf(__bfloat162float(__float2bfloat16(us)), -models::HY4_SWIGLU_LIMIT), models::HY4_SWIGLU_LIMIT);
                s_swiglu[m][hw] = __bfloat162float(__float2bfloat16((gc * fast_sigmoid(gc)) * uc));
            }
        }
    }
    __syncthreads();

    // Direct inline NVFP4 block-16 quantization (m_n threads handle 1 block each -> 0 extra kernel launch!)
    if (tid < m_n) {
        const int m = tid;
        const float in_sc = w2_in_sc[e];
        float xv[16];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            xv[j] = s_swiglu[m][j];
            amax = fmaxf(amax, fabsf(xv[j]));
        }
        float s_raw = fminf(amax / (6.0f * in_sc), 448.0f);
        uint8_t s_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
        float s_f = __half2float(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3));
        float eff = s_f * in_sc;
        float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        uint8_t pk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            pk[j] = cvt_f32x2_to_e2m1x2(xv[2 * j] * inv, xv[2 * j + 1] * inv);
        }
        const int64_t a = assign0 + m;
        reinterpret_cast<uint2*>(mid_fp4_q + a * 768)[blockIdx.x] = *reinterpret_cast<const uint2*>(pk);
        mid_fp4_sf[a * 96 + blockIdx.x] = s_fp8;
    }
}

// 16-Row Coalesced uint4 W2 W4A4 GEMV (256t = 16 half-warps, 128-bit weight loads -> 90%+ GDDR7 BW on W=1 & DFly W=8!)
template <int MAX_M_TILE, bool ORDERED>
__global__ void __launch_bounds__(256) hy4_moe_w2_gemv_w4a4_u4_k(
    const uint8_t* __restrict__ mid_fp4_q,   // [T*16, 768]
    const uint8_t* __restrict__ mid_fp4_sf,  // [T*16, 96]
    const int32_t* __restrict__ exp_offsets, // [513] (unused if MAX_M_TILE==1)
    const int32_t* __restrict__ sorted_tok,  // [T*16] (unused if MAX_M_TILE==1)
    const float*   __restrict__ sorted_w,    // [T*16]
    const int32_t* __restrict__ tile_expert, // [num_tiles]
    const int32_t* __restrict__ tile_m_off,  // [num_tiles] (unused if MAX_M_TILE==1)
    const int32_t* __restrict__ num_tiles,   // [1]
    const uint8_t* __restrict__ w2_qdata,    // [512, 1536, 768]
    const uint8_t* __restrict__ w2_scale,    // [512, 1536, 96]
    const float*   __restrict__ w2_scale2,   // [512]
    const float*   __restrict__ w2_in_sc,    // [512]
    float*         __restrict__ routed_f32   // [T, 1536]
) {
    const int tile_idx = blockIdx.y;
    if constexpr (MAX_M_TILE == 1) {
        if (tile_idx >= 16) return;
    } else {
        if (tile_idx >= num_tiles[0]) return;
    }
    const int e = tile_expert[tile_idx];
    int assign0, m_n;
    if constexpr (MAX_M_TILE == 1) {
        assign0 = tile_idx;
        m_n     = 1;
    } else {
        const int off0 = exp_offsets[e];
        const int cnt  = exp_offsets[e + 1] - off0;
        const int m_o  = tile_m_off[tile_idx];
        assign0 = off0 + m_o;
        m_n     = min(MAX_M_TILE, cnt - m_o);
        if (m_n <= 0) return;
    }

    const int tid  = threadIdx.x;
    const int hw   = tid >> 4; // 0..15
    const int l16  = tid & 15; // 0..15
    const int row  = blockIdx.x * 16 + hw;
    if (row >= 1536) return;

    const float alpha = w2_scale2[e] * w2_in_sc[e];

    __shared__ uint4    s_xq[MAX_M_TILE][49];
    __shared__ uint16_t s_xsf[MAX_M_TILE][50];
    const int tot_u4 = m_n * 48;
    for (int i = tid; i < tot_u4; i += 256) {
        int m = i / 48;
        int c = i - m * 48;
        int a = assign0 + m;
        s_xq[m][c]  = __ldg(reinterpret_cast<const uint4*>(mid_fp4_q + static_cast<int64_t>(a) * 768) + c);
        s_xsf[m][c] = __ldg(reinterpret_cast<const uint16_t*>(mid_fp4_sf + static_cast<int64_t>(a) * 96) + c);
    }
    __syncthreads();

    const uint4* wq_u4     = reinterpret_cast<const uint4*>(w2_qdata + (static_cast<int64_t>(e) * 1536 + row) * 768);
    const uint16_t* ws_u16 = reinterpret_cast<const uint16_t*>(w2_scale + (static_cast<int64_t>(e) * 1536 + row) * 96);

    float acc[MAX_M_TILE];
    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int c16 = iter * 16 + l16;
        const uint4 wv = __ldg(wq_u4 + c16);
        const uint16_t ws2 = __ldg(ws_u16 + c16);
        const float wsc0 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(ws2 & 0xFFu), __NV_E4M3)) * alpha;
        const float wsc1 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(ws2 >> 8),    __NV_E4M3)) * alpha;
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        __half2 wwA[8], wwB[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wwA[j] = unpack_fp4x2_h2(wb[j]);
            wwB[j] = unpack_fp4x2_h2(wb[8 + j]);
        }

        #pragma unroll
        for (int m = 0; m < MAX_M_TILE; ++m) {
            if (m < m_n) {
                const uint4 xv = s_xq[m][c16];
                const uint16_t xs2 = s_xsf[m][c16];
                const float xsc0 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(xs2 & 0xFFu), __NV_E4M3));
                const float xsc1 = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(xs2 >> 8),    __NV_E4M3));
                const uint8_t* xb = reinterpret_cast<const uint8_t*>(&xv);

                __half2 d0 = __hmul2(unpack_fp4x2_h2(xb[0]), wwA[0]);
                __half2 d1 = __hmul2(unpack_fp4x2_h2(xb[1]), wwA[1]);
                #pragma unroll
                for (int j = 2; j < 8; j += 2) {
                    d0 = __hfma2(unpack_fp4x2_h2(xb[j]),     wwA[j],     d0);
                    d1 = __hfma2(unpack_fp4x2_h2(xb[j + 1]), wwA[j + 1], d1);
                }
                float2 dfA = __half22float2(__hadd2(d0, d1));
                acc[m] = fmaf(dfA.x + dfA.y, wsc0 * xsc0, acc[m]);

                __half2 d2 = __hmul2(unpack_fp4x2_h2(xb[8]), wwB[0]);
                __half2 d3 = __hmul2(unpack_fp4x2_h2(xb[9]), wwB[1]);
                #pragma unroll
                for (int j = 2; j < 8; j += 2) {
                    d2 = __hfma2(unpack_fp4x2_h2(xb[8 + j]), wwB[j],     d2);
                    d3 = __hfma2(unpack_fp4x2_h2(xb[9 + j]), wwB[j + 1], d3);
                }
                float2 dfB = __half22float2(__hadd2(d2, d3));
                acc[m] = fmaf(dfB.x + dfB.y, wsc1 * xsc1, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) {
        if (m < m_n) {
            float sum = acc[m];
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (l16 == 0) {
                const int a   = assign0 + m;
                const int dst = (MAX_M_TILE == 1) ? (ORDERED ? a : 0) : sorted_tok[a];
                float* out = routed_f32 + static_cast<int64_t>(dst) * 1536 + row;
                if constexpr (ORDERED) *out = sum * sorted_w[a];
                else atomicAdd(out, sum * sorted_w[a]);
            }
        }
    }
}

// Fast Pre-Quantized W4A4 NVFP4 GEMV (Decode / Verify T <= 16):
// Reads pre-quantized E2M1 activations [T*16, 768] + FP8 scales [T*16, 96] ONCE per expert CTA
// (only 864 B/row in SMEM: 0.86 KB for MAX_M_TILE=1, 3.45 KB for MAX_M_TILE=4!),
// and computes exact E2M1 x E2M1 dot products in [-576, +576] via packed SM120 __hfma2 (0 overflow, 0 redundant quant!).
template <int MAX_M_TILE>
__global__ void __launch_bounds__(128) hy4_moe_w13_gemv_w4a4_k(
    const uint8_t* __restrict__ x_fp4_q,     // [T*16, 768]
    const uint8_t* __restrict__ x_fp4_sf,    // [T*16, 96]
    const int32_t* __restrict__ exp_offsets, // [513]
    const int32_t* __restrict__ tile_expert, // [num_tiles]
    const int32_t* __restrict__ tile_m_off,  // [num_tiles]
    const int32_t* __restrict__ num_tiles,   // [1]
    const uint8_t* __restrict__ w13_qdata,   // [512, 3072, 768]
    const uint8_t* __restrict__ w13_scale,   // [512, 3072, 96]
    const float*   __restrict__ w13_scale2,  // [512]
    const float*   __restrict__ w13_in_sc,   // [512]
    __nv_bfloat16* __restrict__ act_mid      // [T*16, 1536]
) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles[0]) return;
    const int e    = tile_expert[tile_idx];
    const int m_o  = tile_m_off[tile_idx];
    const int off0 = exp_offsets[e];
    const int cnt  = exp_offsets[e + 1] - off0;
    const int m_n  = min(MAX_M_TILE, cnt - m_o);
    if (m_n <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= 1536) return;

    const float alpha = w13_scale2[e] * w13_in_sc[e];

    // Tiny SMEM: 864 B per row (3.45 KB for MAX_M_TILE=4, 0.86 KB for MAX_M_TILE=1 -> max SM occupancy!)
    __shared__ uint2   s_xq[MAX_M_TILE][96];
    __shared__ uint8_t s_xsf[MAX_M_TILE][96];
    const int total_blks = m_n * 96;
    for (int i = threadIdx.x; i < total_blks; i += 128) {
        int m = i / 96;
        int b = i - m * 96;
        int assign = off0 + m_o + m;
        s_xq[m][b]  = reinterpret_cast<const uint2*>(x_fp4_q + static_cast<int64_t>(assign) * 768)[b];
        s_xsf[m][b] = x_fp4_sf[static_cast<int64_t>(assign) * 96 + b];
    }
    __syncthreads();

    const uint2* gq_u2 = reinterpret_cast<const uint2*>(w13_qdata + (static_cast<int64_t>(e) * 3072 + row) * 768);
    const uint2* uq_u2 = reinterpret_cast<const uint2*>(w13_qdata + (static_cast<int64_t>(e) * 3072 + 1536 + row) * 768);
    const uint8_t* gs_p = w13_scale + (static_cast<int64_t>(e) * 3072 + row) * 96;
    const uint8_t* us_p = w13_scale + (static_cast<int64_t>(e) * 3072 + 1536 + row) * 96;

    float g_acc[MAX_M_TILE], u_acc[MAX_M_TILE];
    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int blk = iter * 32 + lane;
        const uint2 gv = gq_u2[blk];
        const uint2 uv = uq_u2[blk];
        const float gsc = __half2float(__nv_cvt_fp8_to_halfraw(gs_p[blk], __NV_E4M3)) * alpha;
        const float usc = __half2float(__nv_cvt_fp8_to_halfraw(us_p[blk], __NV_E4M3)) * alpha;

        __half2 gw[8], uw[8];
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gv);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&uv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            gw[j] = unpack_fp4x2_h2(gb[j]);
            uw[j] = unpack_fp4x2_h2(ub[j]);
        }

        #pragma unroll
        for (int m = 0; m < MAX_M_TILE; ++m) {
            if (m < m_n) {
                const uint2 xv = s_xq[m][blk];
                const float xsc = __half2float(__nv_cvt_fp8_to_halfraw(s_xsf[m][blk], __NV_E4M3));
                const uint8_t* xb = reinterpret_cast<const uint8_t*>(&xv);
                __half2 x0 = unpack_fp4x2_h2(xb[0]), x1 = unpack_fp4x2_h2(xb[1]);
                __half2 gd0 = __hmul2(x0, gw[0]), gd1 = __hmul2(x1, gw[1]);
                __half2 ud0 = __hmul2(x0, uw[0]), ud1 = __hmul2(x1, uw[1]);
                #pragma unroll
                for (int j = 2; j < 8; j += 2) {
                    __half2 xa = unpack_fp4x2_h2(xb[j]);
                    __half2 xb2 = unpack_fp4x2_h2(xb[j + 1]);
                    gd0 = __hfma2(xa,  gw[j],     gd0);
                    gd1 = __hfma2(xb2, gw[j + 1], gd1);
                    ud0 = __hfma2(xa,  uw[j],     ud0);
                    ud1 = __hfma2(xb2, uw[j + 1], ud1);
                }
                float2 gf = __half22float2(__hadd2(gd0, gd1));
                float2 uf = __half22float2(__hadd2(ud0, ud1));
                g_acc[m] = fmaf(gf.x + gf.y, gsc * xsc, g_acc[m]);
                u_acc[m] = fmaf(uf.x + uf.y, usc * xsc, u_acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) {
        if (m < m_n) {
            float gsum = warp_sum(g_acc[m]);
            float usum = warp_sum(u_acc[m]);
            if (lane == 0) {
                float gc = fminf(__bfloat162float(__float2bfloat16(gsum)), models::HY4_SWIGLU_LIMIT);
                float uc = fminf(fmaxf(__bfloat162float(__float2bfloat16(usum)), -models::HY4_SWIGLU_LIMIT), models::HY4_SWIGLU_LIMIT);
                act_mid[static_cast<int64_t>(off0 + m_o + m) * 1536 + row] = __float2bfloat16((gc * fast_sigmoid(gc)) * uc);
            }
        }
    }
}

template <int MAX_M_TILE>
__global__ void __launch_bounds__(128) hy4_moe_w2_gemv_w4a4_k(
    const uint8_t* __restrict__ mid_fp4_q,   // [T*16, 768]
    const uint8_t* __restrict__ mid_fp4_sf,  // [T*16, 96]
    const int32_t* __restrict__ exp_offsets, // [513]
    const int32_t* __restrict__ sorted_tok,  // [T*16]
    const float*   __restrict__ sorted_w,    // [T*16]
    const int32_t* __restrict__ tile_expert, // [num_tiles]
    const int32_t* __restrict__ tile_m_off,  // [num_tiles]
    const int32_t* __restrict__ num_tiles,   // [1]
    const uint8_t* __restrict__ w2_qdata,    // [512, 1536, 768]
    const uint8_t* __restrict__ w2_scale,    // [512, 1536, 96]
    const float*   __restrict__ w2_scale2,   // [512]
    const float*   __restrict__ w2_in_sc,    // [512]
    float*         __restrict__ routed_f32   // [T, 1536]
) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles[0]) return;
    const int e    = tile_expert[tile_idx];
    const int m_o  = tile_m_off[tile_idx];
    const int off0 = exp_offsets[e];
    const int cnt  = exp_offsets[e + 1] - off0;
    const int m_n  = min(MAX_M_TILE, cnt - m_o);
    if (m_n <= 0) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= 1536) return;

    const float alpha = w2_scale2[e] * w2_in_sc[e];

    __shared__ uint2   s_xq[MAX_M_TILE][96];
    __shared__ uint8_t s_xsf[MAX_M_TILE][96];
    const int total_blks = m_n * 96;
    for (int i = threadIdx.x; i < total_blks; i += 128) {
        int m = i / 96;
        int b = i - m * 96;
        int assign = off0 + m_o + m;
        s_xq[m][b]  = reinterpret_cast<const uint2*>(mid_fp4_q + static_cast<int64_t>(assign) * 768)[b];
        s_xsf[m][b] = mid_fp4_sf[static_cast<int64_t>(assign) * 96 + b];
    }
    __syncthreads();

    const uint2* wq_u2 = reinterpret_cast<const uint2*>(w2_qdata + (static_cast<int64_t>(e) * 1536 + row) * 768);
    const uint8_t* ws_p = w2_scale + (static_cast<int64_t>(e) * 1536 + row) * 96;

    float acc[MAX_M_TILE];
    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int blk = iter * 32 + lane;
        const uint2 wv = wq_u2[blk];
        const float wsc = __half2float(__nv_cvt_fp8_to_halfraw(ws_p[blk], __NV_E4M3)) * alpha;
        __half2 ww[8];
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ww[j] = unpack_fp4x2_h2(wb[j]);

        #pragma unroll
        for (int m = 0; m < MAX_M_TILE; ++m) {
            if (m < m_n) {
                const uint2 xv = s_xq[m][blk];
                const float xsc = __half2float(__nv_cvt_fp8_to_halfraw(s_xsf[m][blk], __NV_E4M3));
                const uint8_t* xb = reinterpret_cast<const uint8_t*>(&xv);
                __half2 d0 = __hmul2(unpack_fp4x2_h2(xb[0]), ww[0]);
                __half2 d1 = __hmul2(unpack_fp4x2_h2(xb[1]), ww[1]);
                #pragma unroll
                for (int j = 2; j < 8; j += 2) {
                    d0 = __hfma2(unpack_fp4x2_h2(xb[j]),     ww[j],     d0);
                    d1 = __hfma2(unpack_fp4x2_h2(xb[j + 1]), ww[j + 1], d1);
                }
                float2 df = __half22float2(__hadd2(d0, d1));
                acc[m] = fmaf(df.x + df.y, wsc * xsc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) {
        if (m < m_n) {
            float sum = warp_sum(acc[m]);
            if (lane == 0) {
                int assign = off0 + m_o + m;
                int tok = sorted_tok[assign];
                float rw = sorted_w[assign];
                atomicAdd(&routed_f32[static_cast<int64_t>(tok) * 1536 + row], sum * rw);
            }
        }
    }
}

// ============================================================================
// 3. Path 2: Native SM120 Blackwell NVFP4 W4A4 Persistent Grouped-MoE MMA!
//    Uses exact `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`!
//    Processes ALL 512 experts of a layer in ONE kernel launch!
// ============================================================================

// Quantize gathered expert inputs [T*16, 1536] BF16 -> NVFP4 [T*16, 768] + FP8 scale [T*16, 96]
// using each expert's calibrated static input_scale[e]!
template <bool GATHER_FROM_X>
__global__ void __launch_bounds__(256) hy4_moe_quant_nvfp4_k(
    const __nv_bfloat16* __restrict__ src_buf,     // GATHER: [T, 1536] | DIRECT: [T*16, 1536]
    const int32_t*       __restrict__ exp_offsets, // [513]
    const int32_t*       __restrict__ sorted_tok,  // [T*16]
    const float*         __restrict__ in_scales,   // [512]
    uint8_t*             __restrict__ out_q,       // [T*16, 768]
    uint8_t*             __restrict__ out_sf,      // [T*16, 96]
    int total_assigns
) {
    // 1 CTA = 256 threads = 16 blocks of 16 elems -> 1 row of 1536 = 96 blocks -> 3 warps/row!
    // Even simpler: 1 thread = 1 block of 16 elems! 256 threads/CTA, total blocks = total_assigns * 96!
    const int64_t bid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (bid >= static_cast<int64_t>(total_assigns) * 96) return;
    const int assign = static_cast<int>(bid / 96);
    const int blk    = static_cast<int>(bid - static_cast<int64_t>(assign) * 96);
    if (assign >= exp_offsets[512]) return; // fewer than T * 16 assignments with row_len

    // Binary search expert e from exp_offsets[513] (only 9 iterations in registers!)
    int lo = 0, hi = 512;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (exp_offsets[mid] <= assign) lo = mid;
        else hi = mid;
    }
    const int e = lo;
    const float in_sc = in_scales[e];
    const int row_idx = GATHER_FROM_X ? sorted_tok[assign] : assign;

    const uint4* xr = reinterpret_cast<const uint4*>(src_buf + static_cast<int64_t>(row_idx) * 1536 + blk * 16);
    uint4 x0 = xr[0], x1 = xr[1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    float xv[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(b0[j]);
        float2 f1 = __bfloat1622float2(b1[j]);
        xv[2 * j]     = f0.x; xv[2 * j + 1]     = f0.y;
        xv[8 + 2 * j] = f1.x; xv[8 + 2 * j + 1] = f1.y;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    float s_raw = fminf(amax / (6.0f * in_sc), 448.0f);
    uint8_t s_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
    float s_f = __half2float(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3));
    float eff = s_f * in_sc;
    float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;

    uint8_t pk[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        pk[j] = cvt_f32x2_to_e2m1x2(xv[2 * j] * inv, xv[2 * j + 1] * inv);
    }
    reinterpret_cast<uint2*>(out_q + static_cast<int64_t>(assign) * 768)[blk] = *reinterpret_cast<const uint2*>(pk);
    out_sf[static_cast<int64_t>(assign) * 96 + blk] = s_fp8;
}

__device__ __forceinline__ void moe_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void moe_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void moe_cp_async_cg_16(void* dst_smem, const void* src_gmem, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem) : "memory");
    } else {
        *reinterpret_cast<uint4*>(dst_smem) = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <bool ORDERED>
__device__ __forceinline__ void moe_write_w2_f32x2(float* addr, float v0, float v1) {
    if constexpr (ORDERED) {
        *reinterpret_cast<float2*>(addr) = make_float2(v0, v1);
        return;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
                 :: "l"(addr), "f"(v0), "f"(v1) : "memory");
#else
    atomicAdd(addr, v0);
    atomicAdd(addr + 1, v1);
#endif
}

// High-Occupancy Persistent Expert-Grouped SM120 NVFP4 W4A4 MMA Kernel v2:
//   - True 2-stage ping-pong cp.async.cg.16: 6 __syncthreads() per M-tile (2x fewer barriers vs 12 -> cuts BAR 27% -> ~12%!)
//   - Cross-mt ldmatrix.x4 software pipelining inside ks=0..3 (hides SMEM latency!)
//   - Bounded Split-M worklist (chunk_m=192 for Prefill) eliminates Zipf hot-expert tail stragglers!
//   - Zero-conflict sm.epi (N_TILE+8 stride, single bf16x2 store) + native SM120 red.global.add.v2.f32 in W2!
template <bool IS_W13, int M_WARPS, int N_WARPS, int MT, bool SPLIT_M = false, bool ORDERED = false>
__global__ void __launch_bounds__((M_WARPS * N_WARPS * 32), (M_WARPS * N_WARPS == 4 ? 3 : (M_WARPS * N_WARPS == 8 ? 2 : 1))) hy4_moe_nvfp4_mma_expert_k(
    const uint4*   __restrict__ X_q_u4,      // [T*16, 48] (768B = 48 uint4)
    const uint4*   __restrict__ X_sf_u4,     // [T*16, 6]  (96B = 6 uint4)
    const int32_t* __restrict__ exp_offsets, // [513]
    const int32_t* __restrict__ sorted_tok,  // [T*16]
    const float*   __restrict__ sorted_w,    // [T*16]
    const int32_t* __restrict__ work_exps,   // [512] active_exps OR [max_tiles] tile_expert (if SPLIT_M)
    const int32_t* __restrict__ work_m_off,  // nullptr OR [max_tiles] tile_m_off (if SPLIT_M)
    const int32_t* __restrict__ num_work,    // [1] num_active OR num_tiles (if SPLIT_M)
    int                         chunk_m,     // max tokens per CTA when SPLIT_M
    const uint4*   __restrict__ W_q_u4,      // W13: [512, 3072, 48] | W2: [512, 1536, 48]
    const uint4*   __restrict__ W_sf_u4,     // W13: [512, 3072, 6]  | W2: [512, 1536, 6]
    const float*   __restrict__ W_scale2,    // [512]
    const float*   __restrict__ X_in_scale,  // [512]
    const float*   __restrict__ W2_in_scale, // [512] (if IS_W13)
    uint8_t*       __restrict__ mid_fp4_q,   // [T*16, 768] (if IS_W13)
    uint8_t*       __restrict__ mid_fp4_sf,  // [T*16, 96]  (if IS_W13)
    float*         __restrict__ routed_f32   // [T, 1536]   (if !IS_W13)
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int TILE_M  = M_WARPS * MT * 16;
    constexpr int N_UNIT  = IS_W13 ? 8 : 16;
    constexpr int N_TILE  = N_WARPS * N_UNIT;
    constexpr int W_SLICE = IS_W13 ? (2 * N_TILE) : N_TILE;
    constexpr int THRS    = M_WARPS * N_WARPS * 32;
    constexpr int K_U4    = 48;
    constexpr int K_SF    = 6;
    constexpr int W_ROWS  = IS_W13 ? 3072 : 1536;

    const int w_slot = blockIdx.y;
    if (w_slot >= num_work[0]) return;
    const int e    = work_exps[w_slot];
    const int off0 = exp_offsets[e];
    const int cnt  = exp_offsets[e + 1] - off0;
    const int m_beg = SPLIT_M ? work_m_off[w_slot] : 0;
    const int m_end = SPLIT_M ? min(cnt, m_beg + chunk_m) : cnt;
    if (m_beg >= m_end) return;

    const int tid_blk = threadIdx.x;
    const int wid     = tid_blk >> 5;
    const int m_wid   = wid / N_WARPS;
    const int n_wid   = wid % N_WARPS;
    const int lane    = tid_blk & 31;
    const int gid     = lane >> 2;
    const int tid     = lane & 3;
    const int n_blk   = blockIdx.x * N_TILE;
    const int n0      = n_blk + n_wid * N_UNIT;
    const float alpha = W_scale2[e] * X_in_scale[e];

    const uint4* we_q  = W_q_u4  + static_cast<int64_t>(e) * W_ROWS * K_U4;
    const uint4* we_sf = W_sf_u4 + static_cast<int64_t>(e) * W_ROWS * K_SF;

    union ExpertSmem {
        struct {
            uint4    w[2][W_SLICE][8];
            uint4    xq[2][TILE_M][8];
            uint32_t wsf[2][W_SLICE][4];
            uint32_t xsf[2][TILE_M][5];
        } main;
        __nv_bfloat16 epi[IS_W13 ? TILE_M : 1][IS_W13 ? (N_TILE + 8) : 2];
    };
    extern __shared__ __align__(16) uint8_t moe_smem_raw[];
    ExpertSmem& sm = *reinterpret_cast<ExpertSmem*>(moe_smem_raw);

    constexpr uint16_t ZERO_ID = 0;
    const int w_row0 = n_wid * N_UNIT + gid;
    const int w_row1 = IS_W13 ? (N_TILE + n_wid * 8 + gid) : (n_wid * 16 + 8 + gid);
    const int m_wbase = m_wid * MT * 16;

    auto issue_ktile = [&](int stage, int m_o, int m_n, int kt) {
        #pragma unroll
        for (int i = tid_blk; i < W_SLICE * 8; i += THRS) {
            const int row = i >> 3;
            const int c8  = i & 7;
            int src_row;
            if constexpr (IS_W13) {
                src_row = (row < N_TILE) ? (n_blk + row) : (1536 + n_blk + (row - N_TILE));
            } else {
                src_row = n_blk + row;
            }
            moe_cp_async_cg_16(&sm.main.w[stage][row][c8 ^ (row & 7)],
                               we_q + static_cast<int64_t>(src_row) * K_U4 + kt * 8 + c8, true);
        }
        #pragma unroll
        for (int i = tid_blk; i < TILE_M * 8; i += THRS) {
            const int mr   = i >> 3;
            const int c8   = i & 7;
            const bool vld = (mr < m_n);
            const uint4* src = vld ? (X_q_u4 + static_cast<int64_t>(off0 + m_o + mr) * K_U4 + kt * 8 + c8) : nullptr;
            moe_cp_async_cg_16(&sm.main.xq[stage][mr][c8 ^ (mr & 7)], src, vld);
        }
        if (tid_blk < W_SLICE) {
            int src_row;
            if constexpr (IS_W13) {
                src_row = (tid_blk < N_TILE) ? (n_blk + tid_blk) : (1536 + n_blk + (tid_blk - N_TILE));
            } else {
                src_row = n_blk + tid_blk;
            }
            moe_cp_async_cg_16(&sm.main.wsf[stage][tid_blk][0],
                               we_sf + static_cast<int64_t>(src_row) * K_SF + kt, true);
        }
        if (tid_blk < TILE_M) {
            const int mr = tid_blk;
            uint4 sfv = (mr < m_n)
                ? __ldg(X_sf_u4 + static_cast<int64_t>(off0 + m_o + mr) * K_SF + kt)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.main.xsf[stage][mr][0] = sfv.x;
            sm.main.xsf[stage][mr][1] = sfv.y;
            sm.main.xsf[stage][mr][2] = sfv.z;
            sm.main.xsf[stage][mr][3] = sfv.w;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int ldm_a_row  = lane & 15;
    const int ldm_a_half = lane >> 4;
    const int ldm_w_row  = IS_W13
        ? (((lane >> 4) ? N_TILE : 0) + n_wid * 8 + (lane & 7))
        : (n_wid * 16 + ((lane >> 4) ? 8 : 0) + (lane & 7));
    const int ldm_w_half = (lane >> 3) & 1;

    for (int m_o = m_beg; m_o < m_end; m_o += TILE_M) {
        const int m_n = min(TILE_M, m_end - m_o);

        float g0[MT], g1[MT], g2[MT], g3[MT];
        float u0[MT], u1[MT], u2[MT], u3[MT];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            g0[mt] = g1[mt] = g2[mt] = g3[mt] = 0.0f;
            u0[mt] = u1[mt] = u2[mt] = u3[mt] = 0.0f;
        }

        // True 2-stage ping-pong prologue: issue kt=0 & kt=1 (cuts K-loop barriers in HALF: 12 -> 6!)
        issue_ktile(0, m_o, m_n, 0);
        issue_ktile(1, m_o, m_n, 1);

        #pragma unroll
        for (int kt = 0; kt < 6; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt == 0) {
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            // On kt >= 1, stage nxt was consumed in kt-1 and just synced above -> safe to issue kt+1 NOW!
            if (kt >= 1 && kt + 1 < 6) {
                issue_ktile(nxt, m_o, m_n, kt + 1);
            }

            uint32_t cur_sfa[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int sfa_row = m_wbase + mt * 16 + gid + ((lane & 1) << 3);
                cur_sfa[mt][0] = sm.main.xsf[cur][sfa_row][0];
                cur_sfa[mt][1] = sm.main.xsf[cur][sfa_row][1];
                cur_sfa[mt][2] = sm.main.xsf[cur][sfa_row][2];
                cur_sfa[mt][3] = sm.main.xsf[cur][sfa_row][3];
            }

            // Cross-mt ldmatrix.x4 software pipelining inside ks=0..3
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b0, b1, ub0, ub1;
                const int wc8 = (ks * 2 + ldm_w_half) ^ (ldm_w_row & 7);
                moe_ldmatrix_x4(b0, b1, ub0, ub1, &sm.main.w[cur][ldm_w_row][wc8]);
                const uint32_t sfb0 = (tid == 0) ? sm.main.wsf[cur][w_row0][ks] : 0u;
                const uint32_t sfb1 = (tid == 0) ? sm.main.wsf[cur][w_row1][ks] : 0u;

                uint32_t na0, na1, na2, na3;
                {
                    const int xr0 = m_wbase + ldm_a_row;
                    moe_ldmatrix_x4(na0, na1, na2, na3, &sm.main.xq[cur][xr0][(ks * 2 + ldm_a_half) ^ (xr0 & 7)]);
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t a0 = na0, a1 = na1, a2 = na2, a3 = na3;
                    if (mt + 1 < MT) {
                        const int xr_n = m_wbase + (mt + 1) * 16 + ldm_a_row;
                        moe_ldmatrix_x4(na0, na1, na2, na3, &sm.main.xq[cur][xr_n][(ks * 2 + ldm_a_half) ^ (xr_n & 7)]);
                    }
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
                        : "+f"(g0[mt]), "+f"(g1[mt]), "+f"(g2[mt]), "+f"(g3[mt])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                          "r"(cur_sfa[mt][ks]), "h"(ZERO_ID), "h"(ZERO_ID),
                          "r"(sfb0), "h"(ZERO_ID), "h"(ZERO_ID)
                    );
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
                        : "+f"(u0[mt]), "+f"(u1[mt]), "+f"(u2[mt]), "+f"(u3[mt])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(ub0), "r"(ub1),
                          "r"(cur_sfa[mt][ks]), "h"(ZERO_ID), "h"(ZERO_ID),
                          "r"(sfb1), "h"(ZERO_ID), "h"(ZERO_ID)
                    );
                }
            }
        }

        if constexpr (IS_W13) {
            __syncthreads(); // Ensure all warps finished reading sm.main before writing union sm.epi!
            const int loc_c0 = n_wid * 8 + tid * 2;
            auto swiglu_lim_f = [](float gv, float uv) -> float {
                float gc = fminf(__bfloat162float(__float2bfloat16(gv)), models::HY4_SWIGLU_LIMIT);
                float uc = fminf(fmaxf(__bfloat162float(__float2bfloat16(uv)), -models::HY4_SWIGLU_LIMIT), models::HY4_SWIGLU_LIMIT);
                return (gc * fast_sigmoid(gc)) * uc;
            };
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r0 = m_wbase + mt * 16 + gid;
                int r1 = r0 + 8;
                if (r0 < m_n) {
                    *reinterpret_cast<__nv_bfloat162*>(&sm.epi[r0][loc_c0]) = __floats2bfloat162_rn(
                        swiglu_lim_f(g0[mt] * alpha, u0[mt] * alpha),
                        swiglu_lim_f(g1[mt] * alpha, u1[mt] * alpha)
                    );
                }
                if (r1 < m_n) {
                    *reinterpret_cast<__nv_bfloat162*>(&sm.epi[r1][loc_c0]) = __floats2bfloat162_rn(
                        swiglu_lim_f(g2[mt] * alpha, u2[mt] * alpha),
                        swiglu_lim_f(g3[mt] * alpha, u3[mt] * alpha)
                    );
                }
            }
            __syncthreads();

            constexpr int BLKS_PER_ROW = N_TILE / 16;
            const float w2_in_sc = W2_in_scale[e];
            for (int idx = tid_blk; idx < m_n * BLKS_PER_ROW; idx += THRS) {
                const int row_i = idx / BLKS_PER_ROW;
                const int b16   = idx - row_i * BLKS_PER_ROW;
                const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(&sm.epi[row_i][b16 * 16]);
                float xv[16];
                float amax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 f = __bfloat1622float2(src2[j]);
                    xv[2 * j]     = f.x;
                    xv[2 * j + 1] = f.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                float s_raw = fminf(amax / (6.0f * w2_in_sc), 448.0f);
                uint8_t s_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(s_raw, __NV_SATFINITE, __NV_E4M3));
                float s_f = __half2float(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3));
                float eff = s_f * w2_in_sc;
                float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
                uint8_t pk[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    pk[j] = cvt_f32x2_to_e2m1x2(xv[2 * j] * inv, xv[2 * j + 1] * inv);
                }
                const int64_t assign = off0 + m_o + row_i;
                const int blk_col = blockIdx.x * BLKS_PER_ROW + b16;
                reinterpret_cast<uint2*>(mid_fp4_q + assign * 768)[blk_col] = *reinterpret_cast<const uint2*>(pk);
                mid_fp4_sf[assign * 96 + blk_col] = s_fp8;
            }
            if (m_o + TILE_M < m_end) __syncthreads();
        } else {
            const int nc0 = n0 + tid * 2;
            const int nc2 = n0 + 8 + tid * 2;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r0 = m_wbase + mt * 16 + gid;
                int r1 = r0 + 8;
                if (r0 < m_n) {
                    int assign = off0 + m_o + r0;
                    int tok = sorted_tok[assign];
                    float w = sorted_w[assign] * alpha;
                    float* dst_row = routed_f32 + static_cast<int64_t>(tok) * 1536;
                    moe_write_w2_f32x2<ORDERED>(dst_row + nc0, g0[mt] * w, g1[mt] * w);
                    moe_write_w2_f32x2<ORDERED>(dst_row + nc2, u0[mt] * w, u1[mt] * w);
                }
                if (r1 < m_n) {
                    int assign = off0 + m_o + r1;
                    int tok = sorted_tok[assign];
                    float w = sorted_w[assign] * alpha;
                    float* dst_row = routed_f32 + static_cast<int64_t>(tok) * 1536;
                    moe_write_w2_f32x2<ORDERED>(dst_row + nc0, g2[mt] * w, g3[mt] * w);
                    moe_write_w2_f32x2<ORDERED>(dst_row + nc2, u2[mt] * w, u3[mt] * w);
                }
            }
            if (m_o + TILE_M < m_end) __syncthreads();
        }
    }
#endif
}

template <bool IS_W13, int M_WARPS, int N_WARPS, int MT, bool SPLIT_M = false, bool ORDERED = false>
static inline void launch_moe_expert_mma(
    dim3 grid, const uint4* xq, const uint4* xsf,
    const Hy4MoeScratch& sc, const models::Hy4MoeWeights& moe, cudaStream_t stream,
    int chunk_m = 0
) {
    if constexpr (!IS_W13 && !ORDERED) {
        if (sc.w2_partials) {
            return launch_moe_expert_mma<false, M_WARPS, N_WARPS, MT, SPLIT_M, true>(
                grid, xq, xsf, sc, moe, stream, chunk_m);
        }
    }
    constexpr int THRS    = M_WARPS * N_WARPS * 32;
    constexpr int TILE_M  = M_WARPS * MT * 16;
    constexpr int N_UNIT  = IS_W13 ? 8 : 16;
    constexpr int N_TILE  = N_WARPS * N_UNIT;
    constexpr int W_SLICE = IS_W13 ? (2 * N_TILE) : N_TILE;
    constexpr size_t main_sz =
        sizeof(uint4) * 2 * W_SLICE * 8
      + sizeof(uint4) * 2 * TILE_M * 8
      + sizeof(uint32_t) * 2 * W_SLICE * 4
      + sizeof(uint32_t) * 2 * TILE_M * 5;
    constexpr size_t epi_sz = IS_W13 ? (sizeof(__nv_bfloat16) * TILE_M * (N_TILE + 8)) : 16;
    constexpr size_t smem_sz = (main_sz > epi_sz) ? main_sz : epi_sz;
    if constexpr (smem_sz > 49152) {
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(hy4_moe_nvfp4_mma_expert_k<IS_W13, M_WARPS, N_WARPS, MT, SPLIT_M, ORDERED>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_sz));
            attr_set = true;
        }
    }
    hy4_moe_nvfp4_mma_expert_k<IS_W13, M_WARPS, N_WARPS, MT, SPLIT_M, ORDERED><<<grid, THRS, smem_sz, stream>>>(
        xq, xsf,
        sc.exp_offsets, ORDERED ? sc.sorted_route : sc.sorted_tok, sc.sorted_w,
        SPLIT_M ? sc.tile_expert : sc.active_exps,
        SPLIT_M ? sc.tile_m_off  : nullptr,
        SPLIT_M ? sc.num_tiles   : sc.num_active,
        chunk_m,
        reinterpret_cast<const uint4*>(IS_W13 ? moe.w13_qdata : moe.w2_qdata),
        reinterpret_cast<const uint4*>(IS_W13 ? moe.w13_scale : moe.w2_scale),
        IS_W13 ? moe.w13_scale2 : moe.w2_scale2,
        IS_W13 ? moe.w13_input_scale : moe.w2_input_scale,
        IS_W13 ? moe.w2_input_scale : nullptr,
        IS_W13 ? sc.mid_fp4_q : nullptr,
        IS_W13 ? sc.mid_fp4_sf : nullptr,
        IS_W13 ? nullptr : (ORDERED ? sc.w2_partials : sc.routed_f32)
    );
}

__global__ void __launch_bounds__(256) hy4_f32_to_bf16_k(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

template <int MAX_M_TILE, bool ORDERED = false>
static void launch_moe_w2_gemv(dim3 grid, const Hy4MoeScratch& sc,
                               const models::Hy4MoeWeights& moe, cudaStream_t stream) {
    if constexpr (!ORDERED) {
        if (sc.w2_partials) return launch_moe_w2_gemv<MAX_M_TILE, true>(grid, sc, moe, stream);
    }
    hy4_moe_w2_gemv_w4a4_u4_k<MAX_M_TILE, ORDERED><<<grid, 256, 0, stream>>>(
        sc.mid_fp4_q, sc.mid_fp4_sf, sc.exp_offsets,
        ORDERED ? sc.sorted_route : sc.sorted_tok, sc.sorted_w,
        sc.tile_expert, sc.tile_m_off, sc.num_tiles,
        moe.w2_qdata, moe.w2_scale, moe.w2_scale2, moe.w2_input_scale,
        ORDERED ? sc.w2_partials : sc.routed_f32
    );
}

// Grouped placement is nondeterministic. Each rank owns a distinct output
// row and the final reduction always visits ranks in router order.
__global__ void hy4_moe_ordered_sum_k(const float* __restrict__ partials,
                                       float* __restrict__ out,
                                       __nv_bfloat16* __restrict__ bf16, int n,
                                       const int32_t* __restrict__ row_len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = i / 1536;
    const int base = row * 16 * 1536 + i % 1536;
    float acc = 0.f;
    if (!row_len || (row & 7) < row_len[row >> 3]) { // skipped rows hold stale partials
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc = __fadd_rn(acc, partials[base + k * 1536]);
    }
    out[i] = acc;
    if (bf16) bf16[i] = __float2bfloat16(acc);
}

static void finish_moe(const Hy4MoeScratch& sc, __nv_bfloat16* routed_lat, int T, cudaStream_t stream) {
    const int n = T * 1536;
    if (sc.w2_partials) {
        hy4_moe_ordered_sum_k<<<(n + 255) / 256, 256, 0, stream>>>(
            sc.w2_partials, sc.routed_f32, routed_lat, n, sc.row_len);
    } else if (routed_lat) {
        hy4_f32_to_bf16_k<<<(n + 255) / 256, 256, 0, stream>>>(sc.routed_f32, routed_lat, n);
    }
}

} // anonymous namespace

// ============================================================================
// Public Launch Wrapper
// ============================================================================

void hy4_latent_moe_routed_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* x_full,
    const __nv_bfloat16* x_lat,
    const models::Hy4MoeWeights& moe,
    __nv_bfloat16* routed_lat,
    int T,
    bool force_w4a16,
    Hy4MoeScratch& sc,
    cudaStream_t stream, bool router_ready
) {
    if (T <= 0) return;

    // Fast Path 0 (T == 1 Decode W4A4): ONLY 3 KERNELS TOTAL (8-in-1 Router+TopK+Quant -> Fused W13+SwiGLU+Quant -> uint4 W2)!
    // Eliminates 7 kernel launches + 2 memsets per layer (369 launches + 82 memsets saved per step!)
    if (!force_w4a16 && T == 1) {
        hy4_moe_router_topk_quant_m1_k<<<512, 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_full),
            reinterpret_cast<const uint4*>(moe.gate_w),
            moe.gate_bias, x_lat, moe.w13_input_scale,
            sc.tile_expert, sc.sorted_w, sc.num_tiles,
            sc.x_fp4_q, sc.x_fp4_sf, sc.routed_f32
        );
        dim3 grid16(1536 / 16, 16, 1); // 96 x 16 = 1,536 CTAs (8.2 CTAs/SM!)
        hy4_moe_w13_gemv_w4a4_fused_k<1><<<grid16, 256, 0, stream>>>(
            sc.x_fp4_q, sc.x_fp4_sf, nullptr, sc.tile_expert, nullptr, sc.num_tiles,
            moe.w13_qdata, moe.w13_scale, moe.w13_scale2, moe.w13_input_scale, moe.w2_input_scale,
            sc.mid_fp4_q, sc.mid_fp4_sf
        );
        launch_moe_w2_gemv<1>(grid16, sc, moe, stream);
        finish_moe(sc, routed_lat, T, stream);
        return;
    }

    // Fast Path 1 (2 <= T <= 16, e.g. DFly2.1 W=8): Fused TopK+Prefix+Scatter + SM120 NVFP4 Tensor Core OMMA!
    // Eliminates CUDA-core __hfma2 FMA=41% compute wall (DRAM 56-74% -> 90%+!)
    if (!force_w4a16 && T <= 16) {
        hy4_bf16_linear_sm120(
            streams, x_full, reinterpret_cast<const __nv_bfloat16*>(moe.gate_w),
            nullptr, sc.router_logits, T, 512, 3072, false, stream
        );
        if (!sc.w2_partials) cudaMemsetAsync(sc.routed_f32, 0, static_cast<size_t>(T) * 1536 * sizeof(float), stream);
        constexpr int tile_m = 4;
        hy4_moe_topk_prefix_scatter_smallt_k<<<1, 512, 0, stream>>>(
            sc.router_logits, moe.gate_bias,
            sc.exp_offsets, sc.active_exps, sc.num_active,
            sc.tile_expert, sc.tile_m_off, sc.num_tiles,
            sc.sorted_tok, sc.sorted_w, sc.sorted_route, T, tile_m, sc.row_len
        );
        const int total_assigns = T * 16;
        const int q_blocks = static_cast<int>((static_cast<int64_t>(total_assigns) * 96 + 255) / 256);
        hy4_moe_quant_nvfp4_k<true><<<q_blocks, 256, 0, stream>>>(
            x_lat, sc.exp_offsets, sc.sorted_tok, moe.w13_input_scale,
            sc.x_fp4_q, sc.x_fp4_sf, total_assigns
        );
        static const int use_legacy_gemv = []() {
            const char* e = std::getenv("MAGNON_HY4_MOE_SMALLT_GEMV");
            return (e && e[0] == '1') ? 1 : 0;
        }();
        if (!use_legacy_gemv) {
            // Native SM120 mma.sync.mxf4nvf4.m16n8k64 (M_TILE=16, 128t, 22.6 KiB SMEM -> 4 CTAs/SM, 0 FMA stall!)
            const int max_active = std::min(512, total_assigns);
            dim3 grid_w13(1536 / 32, max_active, 1); // 48 x active
            dim3 grid_w2(1536 / 64, max_active, 1);  // 24 x active
            launch_moe_expert_mma<true, 1, 4, 1>(
                grid_w13, reinterpret_cast<const uint4*>(sc.x_fp4_q), reinterpret_cast<const uint4*>(sc.x_fp4_sf),
                sc, moe, stream
            );
            launch_moe_expert_mma<false, 1, 4, 1>(
                grid_w2, reinterpret_cast<const uint4*>(sc.mid_fp4_q), reinterpret_cast<const uint4*>(sc.mid_fp4_sf),
                sc, moe, stream
            );
        } else {
            const int max_tiles = std::min(total_assigns, 512 + total_assigns / tile_m);
            dim3 grid16(1536 / 16, max_tiles, 1);
            hy4_moe_w13_gemv_w4a4_fused_k<4><<<grid16, 256, 0, stream>>>(
                sc.x_fp4_q, sc.x_fp4_sf, sc.exp_offsets, sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w13_qdata, moe.w13_scale, moe.w13_scale2, moe.w13_input_scale, moe.w2_input_scale,
                sc.mid_fp4_q, sc.mid_fp4_sf
            );
            launch_moe_w2_gemv<4>(grid16, sc, moe, stream);
        }
        finish_moe(sc, routed_lat, T, stream);
        return;
    }

    // 1. Router BF16 GEMM: [T, 3072] @ [512, 3072]^T -> [T, 512] BF16
    if (!router_ready) {
        hy4_bf16_linear_sm120(
            streams, x_full, reinterpret_cast<const __nv_bfloat16*>(moe.gate_w),
            nullptr, sc.router_logits, T, 512, 3072, false, stream
        );
    }

    // 2. Top-16 Sigmoid + Bias Router + Expert Count Histogram
    cudaMemsetAsync(sc.exp_counts, 0, 512 * sizeof(int32_t), stream);
    if (!sc.w2_partials) cudaMemsetAsync(sc.routed_f32, 0, static_cast<size_t>(T) * 1536 * sizeof(float), stream);
    hy4_moe_router_topk16_k<<<(T + 3) / 4, 128, 0, stream>>>(
        sc.router_logits, moe.gate_bias, sc.topk_ids, sc.topk_weights, sc.exp_counts, T, sc.row_len
    );

    // Choose dispatch regime:
    //   - Small T (Decode/Verify T <= 16) && !force_w4a16: Pre-quantized E2M1xE2M1 __hfma2 GEMV (tile_m=1 or 4, 3.4 KB SMEM!)
    //   - Large T (Prefill / High-Batch T > 16 && !force_w4a16): Native SM120 mma.sync.mxf4nvf4 Grouped-MoE + Fused W13->NVFP4!
    //     Use MT=4 (tile_m=64) for Prefill (T >= 256) to halve weight reloads, MT=2 (tile_m=32) for T=17..255!
    //   - force_w4a16: exact BF16-act x NVFP4-wt reference GEMV!
    const bool use_mma_grouped = (!force_w4a16 && T > 16);
    const int tile_m = use_mma_grouped ? ((T >= 256) ? 192 : 32) : ((T == 1) ? 1 : ((T <= 16) ? 4 : 8));

    // 3. Prefix sum + Active expert compaction + M-tile worklist + Token scatter
    hy4_moe_prefix_and_tiles_k<<<1, 512, 0, stream>>>(
        sc.exp_counts, sc.exp_offsets, sc.exp_cursors,
        sc.active_exps, sc.num_active, sc.tile_expert, sc.tile_m_off, sc.num_tiles, tile_m
    );
    hy4_moe_scatter_tokens_k<<<(T * 16 + 255) / 256, 256, 0, stream>>>(
        sc.topk_ids, sc.topk_weights, sc.exp_cursors, sc.sorted_tok, sc.sorted_w, sc.sorted_route, T
    );

    // Worst-case upper bound on number of tiles (guaranteed >= actual num_tiles, zero host sync -> CUDA Graph safe!)
    const int max_tiles = std::min(T * 16, 512 + (T * 16) / tile_m);
    const int total_assigns = T * 16;
    const int q_blocks = static_cast<int>((static_cast<int64_t>(total_assigns) * 96 + 255) / 256);

    if (use_mma_grouped) {
        // Path 2: Persistent Expert-Grouped SM120 NVFP4 W4A4 MMA v2 (6 barriers, red.v2.f32, bounded Split-M=192!)
        hy4_moe_quant_nvfp4_k<true><<<q_blocks, 256, 0, stream>>>(
            x_lat, sc.exp_offsets, sc.sorted_tok, moe.w13_input_scale,
            sc.x_fp4_q, sc.x_fp4_sf, total_assigns
        );
        if (T >= 256) {
            // NCU-proven winner: 2-CTA/SM (N_TILE=32 W13 / N_TILE=64 W2, M_TILE=96, 256t, 45.75 KiB -> 1,156 us vs 1,328 us Wide-N!)
            // Override via MAGNON_HY4_MOE_WIDE_N=1 for A/B testing
            static const int wide_n = []() {
                const char* e = std::getenv("MAGNON_HY4_MOE_WIDE_N");
                return (e && e[0] == '1') ? 1 : 0;
            }();
            if (wide_n) {
                // Wide-N (N_TILE=64 W13 / N_TILE=128 W2, M_TILE=64, 512t -> 2x less X L2 traffic, 33.3% Occ!)
                dim3 grid_w13(1536 / 64, max_tiles, 1);  // 24 x work_chunks
                dim3 grid_w2(1536 / 128, max_tiles, 1);  // 12 x work_chunks
                launch_moe_expert_mma<true, 2, 8, 2, true>(
                    grid_w13, reinterpret_cast<const uint4*>(sc.x_fp4_q), reinterpret_cast<const uint4*>(sc.x_fp4_sf),
                    sc, moe, stream, tile_m
                );
                launch_moe_expert_mma<false, 2, 8, 2, true>(
                    grid_w2, reinterpret_cast<const uint4*>(sc.mid_fp4_q), reinterpret_cast<const uint4*>(sc.mid_fp4_sf),
                    sc, moe, stream, tile_m
                );
            } else {
                // 2-CTA/SM variant (N_TILE=32 W13 / N_TILE=64 W2, M_TILE=96, 256t, 45.75 KiB)
                dim3 grid_w13(1536 / 32, max_tiles, 1);
                dim3 grid_w2(1536 / 64, max_tiles, 1);
                launch_moe_expert_mma<true, 2, 4, 3, true>(
                    grid_w13, reinterpret_cast<const uint4*>(sc.x_fp4_q), reinterpret_cast<const uint4*>(sc.x_fp4_sf),
                    sc, moe, stream, tile_m
                );
                launch_moe_expert_mma<false, 2, 4, 3, true>(
                    grid_w2, reinterpret_cast<const uint4*>(sc.mid_fp4_q), reinterpret_cast<const uint4*>(sc.mid_fp4_sf),
                    sc, moe, stream, tile_m
                );
            }
        } else {
            // Small/Med batch (17 <= T < 256): 3-4 CTAs/SM (50% Occ, 90%+ DRAM BW!)
            const int max_active = std::min(512, total_assigns);
            dim3 grid_w13(1536 / 32, max_active, 1);
            dim3 grid_w2(1536 / 64, max_active, 1);
            launch_moe_expert_mma<true, 1, 4, 2, false>(
                grid_w13, reinterpret_cast<const uint4*>(sc.x_fp4_q), reinterpret_cast<const uint4*>(sc.x_fp4_sf),
                sc, moe, stream
            );
            launch_moe_expert_mma<false, 1, 4, 2, false>(
                grid_w2, reinterpret_cast<const uint4*>(sc.mid_fp4_q), reinterpret_cast<const uint4*>(sc.mid_fp4_sf),
                sc, moe, stream
            );
        }
    } else if (!force_w4a16) {
        // Path 1A: Pre-Quantized W4A4 E2M1xE2M1 __hfma2 GEMV (0 redundant quant, 3.4 KB SMEM, >90% GDDR7 BW!)
        dim3 ggrid(1536 / 4, max_tiles, 1); // 384 x max_tiles
        hy4_moe_quant_nvfp4_k<true><<<q_blocks, 256, 0, stream>>>(
            x_lat, sc.exp_offsets, sc.sorted_tok, moe.w13_input_scale,
            sc.x_fp4_q, sc.x_fp4_sf, total_assigns
        );
        if (tile_m == 1) {
            hy4_moe_w13_gemv_w4a4_k<1><<<ggrid, 128, 0, stream>>>(
                sc.x_fp4_q, sc.x_fp4_sf, sc.exp_offsets, sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w13_qdata, moe.w13_scale, moe.w13_scale2, moe.w13_input_scale, sc.act_mid
            );
        } else {
            hy4_moe_w13_gemv_w4a4_k<4><<<ggrid, 128, 0, stream>>>(
                sc.x_fp4_q, sc.x_fp4_sf, sc.exp_offsets, sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w13_qdata, moe.w13_scale, moe.w13_scale2, moe.w13_input_scale, sc.act_mid
            );
        }
        hy4_moe_quant_nvfp4_k<false><<<q_blocks, 256, 0, stream>>>(
            sc.act_mid, sc.exp_offsets, sc.sorted_tok, moe.w2_input_scale,
            sc.mid_fp4_q, sc.mid_fp4_sf, total_assigns
        );
        if (tile_m == 1) {
            hy4_moe_w2_gemv_w4a4_k<1><<<ggrid, 128, 0, stream>>>(
                sc.mid_fp4_q, sc.mid_fp4_sf, sc.exp_offsets, sc.sorted_tok, sc.sorted_w,
                sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w2_qdata, moe.w2_scale, moe.w2_scale2, moe.w2_input_scale, sc.routed_f32
            );
        } else {
            hy4_moe_w2_gemv_w4a4_k<4><<<ggrid, 128, 0, stream>>>(
                sc.mid_fp4_q, sc.mid_fp4_sf, sc.exp_offsets, sc.sorted_tok, sc.sorted_w,
                sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w2_qdata, moe.w2_scale, moe.w2_scale2, moe.w2_input_scale, sc.routed_f32
            );
        }
    } else {
        // Path 1B: Exact W4A16 BF16-act x NVFP4-wt reference GEMV
        dim3 ggrid(1536 / 4, max_tiles, 1);
        if (tile_m == 1) {
            hy4_moe_w13_gemv_swiglu_k<1, false><<<ggrid, 128, 0, stream>>>(
                x_lat, sc.exp_offsets, sc.sorted_tok, sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w13_qdata, moe.w13_scale, moe.w13_scale2, moe.w13_input_scale, sc.act_mid
            );
            hy4_moe_w2_gemv_scatter_k<1, false><<<ggrid, 128, 0, stream>>>(
                sc.act_mid, sc.exp_offsets, sc.sorted_tok, sc.sorted_w, sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w2_qdata, moe.w2_scale, moe.w2_scale2, moe.w2_input_scale, sc.routed_f32
            );
        } else if (tile_m == 4) {
            hy4_moe_w13_gemv_swiglu_k<4, false><<<ggrid, 128, 0, stream>>>(
                x_lat, sc.exp_offsets, sc.sorted_tok, sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w13_qdata, moe.w13_scale, moe.w13_scale2, moe.w13_input_scale, sc.act_mid
            );
            hy4_moe_w2_gemv_scatter_k<4, false><<<ggrid, 128, 0, stream>>>(
                sc.act_mid, sc.exp_offsets, sc.sorted_tok, sc.sorted_w, sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w2_qdata, moe.w2_scale, moe.w2_scale2, moe.w2_input_scale, sc.routed_f32
            );
        } else {
            hy4_moe_w13_gemv_swiglu_k<8, false><<<ggrid, 128, 0, stream>>>(
                x_lat, sc.exp_offsets, sc.sorted_tok, sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w13_qdata, moe.w13_scale, moe.w13_scale2, moe.w13_input_scale, sc.act_mid
            );
            hy4_moe_w2_gemv_scatter_k<8, false><<<ggrid, 128, 0, stream>>>(
                sc.act_mid, sc.exp_offsets, sc.sorted_tok, sc.sorted_w, sc.tile_expert, sc.tile_m_off, sc.num_tiles,
                moe.w2_qdata, moe.w2_scale, moe.w2_scale2, moe.w2_input_scale, sc.routed_f32
            );
        }
    }

    finish_moe(sc, routed_lat, T, stream);
}

void hy4_latent_moe_routed_m1_prerouted_sm120(
    const __nv_bfloat16* x_lat,
    const models::Hy4MoeWeights& moe,
    Hy4MoeScratch& sc,
    cudaStream_t stream
) {
    hy4_moe_topk_quant_m1_parallel_k<<<16, 96, 0, stream>>>(
        sc.router_logits, moe.gate_bias, x_lat, moe.w13_input_scale,
        sc.tile_expert, sc.sorted_w, sc.num_tiles, sc.x_fp4_q, sc.x_fp4_sf
    );
    dim3 grid16(1536 / 16, 16, 1);
    hy4_moe_w13_gemv_w4a4_fused_k<1><<<grid16, 256, 0, stream>>>(
        sc.x_fp4_q, sc.x_fp4_sf, nullptr, sc.tile_expert, nullptr, sc.num_tiles,
        moe.w13_qdata, moe.w13_scale, moe.w13_scale2, moe.w13_input_scale, moe.w2_input_scale,
        sc.mid_fp4_q, sc.mid_fp4_sf
    );
    launch_moe_w2_gemv<1>(grid16, sc, moe, stream);
    finish_moe(sc, nullptr, 1, stream);
}

} // namespace magnon::sm120
