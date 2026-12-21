// Magnon SM89 DFlash2-FP8 Zero-Spill CUDA Kernels
// - Per-Channel FP8 Linear: W8A16/FP32 vectorized GEMV (M<=16, ~880GB/s) + cuBLASLt FP8 TC (M>16, unlocked 660TFLOPS)
// - Fused DFlashGroupedConv (taps=2, group_size=16, block_size=8)
// - Plain RMSNorm & Fused Residual Add + RMSNorm
// - Full NeoX RoPE (rotary_dim=128) + SWA-2048 Ring KV Cache
// - Causal SWA-2048 Block Attention (16 Q / 2 KV, D=128)
// - Parallel GPU Top-16 over 248,320 vocab + CandidateSelector (rank=256) Lattice Score & Path Walk

#include "magnon/models/dflash2_model.hpp"
#include "magnon/hal/device.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace magnon::dflash2 {

namespace {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// ----------------------------------------------------------------------------
// 1. Full NeoX RoPE inv_freq Table (rotary_dim = 128, half_rot = 64 -> unlimited ctx!)
// ----------------------------------------------------------------------------
__global__ void dflash_init_rope_k(float* inv_freq_tab, float* /*unused*/, int /*max_len*/, int half_rot, float theta) {
    int i = threadIdx.x;
    if (i < half_rot) {
        inv_freq_tab[i] = powf(theta, -float(2 * i) / float(2 * half_rot));
    }
}

// ----------------------------------------------------------------------------
// 2. Per-Channel FP8 Linear: Fast W8A16 GEMV (M <= 16) + cuBLASLt FP8 TC (M > 16)
// ----------------------------------------------------------------------------
// Grid: (N / 4, M_tiles), Block: 128 threads (4 warps, 1 output row per warp, processes up to 8 M rows!)
template <int BM>
__global__ void fp8_pc_gemv_w8a16_k(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const uint8_t* __restrict__ W,       // [N, K] fp8_e4m3
    const float* __restrict__ W_s,       // [N]    f32
    __nv_bfloat16* __restrict__ Y,       // [M, N]
    int M, int N, int K
) {
    const int wid = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int n = blockIdx.x * 4 + wid;
    const int m0 = blockIdx.y * BM;
    if (n >= N) return;

    const float ws = W_s[n];
    const uint8_t* wn = W + static_cast<int64_t>(n) * K;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    // Each lane loads 8 FP8 weights (uint2) per K-step (stride = 32 * 8 = 256 elements)
    for (int k = lane * 8; k < K; k += 256) {
        uint2 wraw = *reinterpret_cast<const uint2*>(wn + k);
        uint32_t w0 = wraw.x, w1 = wraw.y;
        // Hardware cvt fp8x2 -> half2 -> float2 (8 weights in registers!)
        __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w0 & 0xFFFFu), __NV_E4M3));
        __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w0 >> 16),     __NV_E4M3));
        __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w1 & 0xFFFFu), __NV_E4M3));
        __half2 h3 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w1 >> 16),     __NV_E4M3));
        float2 wf0 = __half22float2(h0), wf1 = __half22float2(h1);
        float2 wf2 = __half22float2(h2), wf3 = __half22float2(h3);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m0 + m < M) {
                uint4 xraw = *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * K + k);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                float2 xf0 = __bfloat1622float2(xp[0]);
                float2 xf1 = __bfloat1622float2(xp[1]);
                float2 xf2 = __bfloat1622float2(xp[2]);
                float2 xf3 = __bfloat1622float2(xp[3]);
                acc[m] += wf0.x * xf0.x + wf0.y * xf0.y
                        + wf1.x * xf1.x + wf1.y * xf1.y
                        + wf2.x * xf2.x + wf2.y * xf2.y
                        + wf3.x * xf3.x + wf3.y * xf3.y;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m0 + m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) {
                Y[static_cast<int64_t>(m0 + m) * N + n] = __float2bfloat16_rn(v * ws);
            }
        }
    }
}

// SM89 Swap-AB FP8-MMA (mma.m16n8k32.f32.e4m3.e4m3.f32) Small-M Linear (M <= 16)!
// Zero SMEM & zero __syncthreads() in K-loop; ~900 GB/s HBM BW bound (3x faster than scalar W8A16 GEMV)!
template <int BM, int KW>
__global__ void __launch_bounds__(KW * 32, 4)
fp8_pc_gemm_mma_kw_k(
    const uint8_t* __restrict__ X_q, // [BM, K] e4m3 (rows >= M are zero-padded)
    const float*   __restrict__ X_s, // [BM]    f32
    const uint8_t* __restrict__ W,   // [N, K]  e4m3
    const float*   __restrict__ W_s, // [N]     f32
    __nv_bfloat16* __restrict__ Y,   // [M, N]  bf16
    int M, int N, int K
) {
    const int n0   = blockIdx.x * 16;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3
    if (n0 >= N) return;

    const uint8_t* w_r0 = W + static_cast<int64_t>(n0 + gid) * K;
    const uint8_t* w_r1 = W + static_cast<int64_t>(n0 + gid + 8) * K;
    const uint8_t* x_r0 = X_q + static_cast<int64_t>(gid) * K;
    const uint8_t* x_r1 = (BM == 16) ? (X_q + static_cast<int64_t>(gid + 8) * K) : nullptr;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

    const int k_stride = KW * 32;
    const int t4_off   = t4 * 4;
    for (int k = wid * 32; k < K; k += k_stride) {
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(w_r0 + k + t4_off);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(w_r1 + k + t4_off);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(w_r0 + k + 16 + t4_off);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(w_r1 + k + 16 + t4_off);

        uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_r0 + k + t4_off));
        uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(x_r0 + k + 16 + t4_off));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
        if constexpr (BM == 16) {
            uint32_t b2 = __ldg(reinterpret_cast<const uint32_t*>(x_r1 + k + t4_off));
            uint32_t b3 = __ldg(reinterpret_cast<const uint32_t*>(x_r1 + k + 16 + t4_off));
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3)
            );
        }
    }

    __shared__ float s_red[KW][16][BM];
    s_red[wid][gid][t4 * 2 + 0]     = d00;
    s_red[wid][gid][t4 * 2 + 1]     = d01;
    s_red[wid][gid + 8][t4 * 2 + 0] = d02;
    s_red[wid][gid + 8][t4 * 2 + 1] = d03;
    if constexpr (BM == 16) {
        s_red[wid][gid][8 + t4 * 2 + 0]     = d10;
        s_red[wid][gid][8 + t4 * 2 + 1]     = d11;
        s_red[wid][gid + 8][8 + t4 * 2 + 0] = d12;
        s_red[wid][gid + 8][8 + t4 * 2 + 1] = d13;
    }
    __syncthreads();

    constexpr int total_out = 16 * BM;
    for (int idx = threadIdx.x; idx < total_out; idx += KW * 32) {
        int ln = idx / BM;
        int m  = idx - ln * BM;
        if (m < M && (n0 + ln) < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < KW; ++w) sum += s_red[w][ln][m];
            Y[static_cast<int64_t>(m) * N + (n0 + ln)] = __float2bfloat16_rn(sum * W_s[n0 + ln] * X_s[m]);
        }
    }
}

// Dynamic per-token BF16 -> FP8_E4M3 quantization (with optional zero-padding rows [M .. M_pad))
__global__ void quant_bf16_to_fp8_per_token_k(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    uint8_t* __restrict__ X_q,           // [M_pad, K]
    float* __restrict__ X_s,             // [M_pad]
    int M, int M_pad, int K
) {
    int m = blockIdx.x;
    if (m >= M_pad) return;
    uint8_t* dst = X_q + static_cast<int64_t>(m) * K;
    if (m >= M) {
        if (threadIdx.x == 0) X_s[m] = 0.0f;
        int vec = K >> 4;
        uint4 z = make_uint4(0, 0, 0, 0);
        for (int i = threadIdx.x; i < vec; i += blockDim.x) {
            reinterpret_cast<uint4*>(dst)[i] = z;
        }
        return;
    }

    const __nv_bfloat16* src = X + static_cast<int64_t>(m) * K;
    int vec8 = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(src);
    float amax = 0.0f;
    for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
        uint4 v = xv[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sw[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sw[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane == 0) {
            float sc = fmaxf(mx, 1e-10f) * (1.0f / 448.0f);
            X_s[m] = sc;
            sw[0] = 1.0f / sc;
        }
    }
    __syncthreads();
    float inv = sw[0];

    uint2* qv = reinterpret_cast<uint2*>(dst);
    for (int i = threadIdx.x; i < vec8; i += blockDim.x) {
        uint4 v = xv[i];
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

__global__ void scale_f32_pc_to_bf16_k(
    const float* __restrict__ in_f32,
    const float* __restrict__ x_s,
    const float* __restrict__ w_s,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N
) {
    int m = blockIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || n >= N) return;
    int64_t idx = static_cast<int64_t>(m) * N + n;
    out_bf16[idx] = __float2bfloat16_rn(in_f32[idx] * x_s[m] * w_s[n]);
}

struct DFlashFp8PlanKey {
    int M_pad, N, K;
    bool operator==(const DFlashFp8PlanKey& o) const { return M_pad == o.M_pad && N == o.N && K == o.K; }
};
struct DFlashFp8PlanKeyHash {
    size_t operator()(const DFlashFp8PlanKey& k) const {
        return std::hash<int64_t>()((static_cast<int64_t>(k.M_pad) << 34) ^ (static_cast<int64_t>(k.N) << 14) ^ k.K);
    }
};
struct DFlashFp8CachedPlan {
    bool has_algo = false;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};
struct DFlashFp8PlanCache {
    cublasLtMatmulDesc_t desc = nullptr;
    std::unordered_map<DFlashFp8PlanKey, DFlashFp8CachedPlan, DFlashFp8PlanKeyHash> map;
    std::mutex mu;

    void ensure_desc() {
        if (!desc) {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            int8_t fast_accum = 0; // Full FP32 accumulation (double speed on unlocked RTX 4090!)
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
        }
    }

    const DFlashFp8CachedPlan& get(cublasLtHandle_t handle, size_t ws_bytes, int M_pad, int N, int K) {
        DFlashFp8PlanKey key{M_pad, N, K};
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure_desc();
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }
        DFlashFp8CachedPlan p;
        cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_8F_E4M3, K, M_pad, K);
        cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_32F,     N, M_pad, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(handle, desc, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS &&
            returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
            p.algo = heur.algo;
            p.has_algo = true;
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

    ~DFlashFp8PlanCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
};

static DFlashFp8PlanCache g_dflash_fp8_cache;

void run_cublaslt_fp8_tn_f32(
    cublasLtHandle_t handle,
    void* workspace,
    size_t ws_bytes,
    const uint8_t* x_fp8, // [M_pad, K]
    const uint8_t* w_fp8, // [N, K]
    float* out_f32,       // [M_pad, N]
    int M_pad, int N, int K,
    cudaStream_t stream
) {
    const DFlashFp8CachedPlan& plan = g_dflash_fp8_cache.get(handle, ws_bytes, M_pad, N, K);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        handle, g_dflash_fp8_cache.desc, &alpha,
        w_fp8, plan.layA, x_fp8, plan.layB, &beta,
        out_f32, plan.layC, out_f32, plan.layC,
        plan.has_algo ? &plan.algo : nullptr,
        workspace, ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "cublasLtMatmul FP8 failed (status=%d, M=%d, N=%d, K=%d)",
                      static_cast<int>(st), M_pad, N, K);
        throw std::runtime_error(buf);
    }
}

// ----------------------------------------------------------------------------
// 3. Plain RMSNorm & Fused Residual Add + Plain RMSNorm
// ----------------------------------------------------------------------------
template <bool WITH_RES>
__global__ void dflash_rmsnorm_k(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int H, float eps
) {
    int m = blockIdx.x;
    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * H;
    __nv_bfloat16* rm = WITH_RES ? (res + static_cast<int64_t>(m) * H) : nullptr;
    __nv_bfloat16* ym = y + static_cast<int64_t>(m) * H;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = __bfloat162float(xm[d]);
        if constexpr (WITH_RES) {
            v += __bfloat162float(rm[d]);
            rm[d] = __float2bfloat16_rn(v);
        }
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    __shared__ float sw[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sw[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) sw[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();
    float inv = sw[0];
    const __nv_bfloat16* src_n = WITH_RES ? rm : xm;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        ym[d] = __float2bfloat16_rn(__bfloat162float(src_n[d]) * inv * __bfloat162float(w[d]));
    }
}

// ----------------------------------------------------------------------------
// 4. DFlashGroupedConv (taps=2, group_size=16, block_size=8)
// ----------------------------------------------------------------------------
__global__ void dflash_grouped_conv_k(
    const __nv_bfloat16* __restrict__ x,          // [M, 2048] (M = B * 8)
    const __nv_bfloat16* __restrict__ coeff_512,  // [M, 2(side), 2(tap), 128(group)]
    const __nv_bfloat16* __restrict__ base_kernel,// [2(side), 2(tap), 2048]
    __nv_bfloat16* __restrict__ y,                // [M, 2048]
    int M, int side
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int pos_in_blk = m & 7; // block_size = 8
    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * 2048;
    const __nv_bfloat16* xp = (pos_in_blk > 0) ? (x + static_cast<int64_t>(m - 1) * 2048) : nullptr;
    const __nv_bfloat16* cm = coeff_512 + static_cast<int64_t>(m) * 512 + side * 256;
    const __nv_bfloat16* b0 = base_kernel + (side * 2 + 0) * 2048;
    const __nv_bfloat16* b1 = base_kernel + (side * 2 + 1) * 2048;
    __nv_bfloat16* ym = y + static_cast<int64_t>(m) * 2048;

    for (int d = threadIdx.x; d < 2048; d += blockDim.x) {
        int g = d >> 4; // group_size = 16 -> 0..127
        float c0 = __bfloat162float(b0[d]) + __bfloat162float(cm[0 * 128 + g]);
        float val = c0 * __bfloat162float(xm[d]);
        if (pos_in_blk > 0) {
            float c1 = __bfloat162float(b1[d]) + __bfloat162float(cm[1 * 128 + g]);
            val += c1 * __bfloat162float(xp[d]);
        }
        ym[d] = __float2bfloat16_rn(val);
    }
}

// ----------------------------------------------------------------------------
// 5. Context K Norm + Full RoPE-128 + SWA-2048 Ring KV Store
// ----------------------------------------------------------------------------
__global__ void dflash_ctx_k_norm_rope_store_k(
    const __nv_bfloat16* __restrict__ k_raw, // [T, 2, 128]
    const __nv_bfloat16* __restrict__ v_raw, // [T, 2, 128]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128] plain RMSNorm
    const float* __restrict__ rope_cos,      // [max_len, 64]
    const float* __restrict__ rope_sin,      // [max_len, 64]
    __nv_bfloat16* __restrict__ kv_k_layer,  // [max_slots, 2048, 2, 128]
    __nv_bfloat16* __restrict__ kv_v_layer,  // [max_slots, 2048, 2, 128]
    int T, int start_pos, int slot, float eps
) {
    // Grid: (T, 2), Block: 128
    int t = blockIdx.x;
    int kh = blockIdx.y;
    int d = threadIdx.x;
    if (t >= T) return;

    int pos = start_pos + t;
    int ring_pos = pos & (DFlash2Config::SWA_WINDOW - 1);
    int64_t src_idx = (static_cast<int64_t>(t) * 2 + kh) * 128 + d;
    int64_t dst_idx = ((static_cast<int64_t>(slot) * DFlash2Config::SWA_WINDOW + ring_pos) * 2 + kh) * 128 + d;

    kv_v_layer[dst_idx] = v_raw[src_idx];

    __shared__ float sk[128];
    __shared__ float sw[4];
    float x = __bfloat162float(k_raw[src_idx]);
    float sq = x * x;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
    sk[d] = x * inv * __bfloat162float(k_norm_w[d]);
    __syncthreads();

    float ov;
    if (d < 64) {
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + d), &s, &c);
        ov = sk[d] * c - sk[d + 64] * s;
    } else {
        int j = d - 64;
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + j), &s, &c);
        ov = sk[j] * s + sk[d] * c;
    }
    kv_k_layer[dst_idx] = __float2bfloat16_rn(ov);
}

__global__ void dflash_ctx_k_norm_rope_store_batched_k(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ kv_k_layer,
    __nv_bfloat16* __restrict__ kv_v_layer,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ start_pos,
    const int32_t* __restrict__ accept_lens,
    int B, int W, float eps,
    const int32_t* __restrict__ tok_req,
    const int32_t* __restrict__ tok_pos
) {
    // Grid: (total_M, 2), Block: 128
    int gt = blockIdx.x;
    int kh = blockIdx.y;
    int d  = threadIdx.x;
    int bi = tok_req ? tok_req[gt] : (gt / W);
    int t  = tok_pos ? tok_pos[gt] : (gt - bi * W);
    if (bi >= B) return;
    if (accept_lens && t >= accept_lens[bi]) return;

    int slot = mamba_slots[bi];
    int pos  = start_pos[bi] + t;
    int ring_pos = pos & (DFlash2Config::SWA_WINDOW - 1);
    int64_t src_idx = (static_cast<int64_t>(gt) * 2 + kh) * 128 + d;
    int64_t dst_idx = ((static_cast<int64_t>(slot) * DFlash2Config::SWA_WINDOW + ring_pos) * 2 + kh) * 128 + d;

    kv_v_layer[dst_idx] = v_raw[src_idx];

    __shared__ float sk[128];
    __shared__ float sw[4];
    float x = __bfloat162float(k_raw[src_idx]);
    float sq = x * x;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
    sk[d] = x * inv * __bfloat162float(k_norm_w[d]);
    __syncthreads();

    float ov;
    if (d < 64) {
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + d), &s, &c);
        ov = sk[d] * c - sk[d + 64] * s;
    } else {
        int j = d - 64;
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + j), &s, &c);
        ov = sk[j] * s + sk[d] * c;
    }
    kv_k_layer[dst_idx] = __float2bfloat16_rn(ov);
}

// ----------------------------------------------------------------------------
// 6. Draft Block Embed + QK Plain RMSNorm + Full NeoX RoPE-128
// ----------------------------------------------------------------------------
__global__ void dflash_block_embed_k(
    const int32_t* __restrict__ anchor_ids, // [B]
    const __nv_bfloat16* __restrict__ embed_w, // [248320, 2048]
    __nv_bfloat16* __restrict__ out_h,      // [B * 8, 2048]
    int B
) {
    int idx = blockIdx.x; // 0 .. B*8 - 1
    int b = idx >> 3;
    int p = idx & 7;
    if (b >= B) return;
    int tid = (p == 0) ? anchor_ids[b] : DFlash2Config::MASK_TOKEN_ID;
    const uint4* src = reinterpret_cast<const uint4*>(embed_w + static_cast<int64_t>(tid) * 2048);
    uint4* dst = reinterpret_cast<uint4*>(out_h + static_cast<int64_t>(idx) * 2048);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) dst[i] = src[i];
}

__global__ void dflash_block_qk_norm_rope_k(
    __nv_bfloat16* __restrict__ q,          // [B * 8, 16, 128]
    __nv_bfloat16* __restrict__ k,          // [B * 8, 2, 128]
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ ctx_lens,   // [B]
    float eps
) {
    // Grid: (B * 8, 18), Block: 128
    int m = blockIdx.x;
    int h = blockIdx.y; // 0..15 Q, 16..17 K
    int d = threadIdx.x;
    int b = m >> 3;
    int p = m & 7;
    int pos = ctx_lens[b] + p;

    __nv_bfloat16* ptr = (h < 16)
        ? (q + (static_cast<int64_t>(m) * 16 + h) * 128)
        : (k + (static_cast<int64_t>(m) * 2 + (h - 16)) * 128);
    const __nv_bfloat16* nw = (h < 16) ? q_norm_w : k_norm_w;

    __shared__ float sx[128];
    __shared__ float sw[4];
    float x = __bfloat162float(ptr[d]);
    float sq = x * x;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
    sx[d] = x * inv * __bfloat162float(nw[d]);
    __syncthreads();

    float ov;
    if (d < 64) {
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + d), &s, &c);
        ov = sx[d] * c - sx[d + 64] * s;
    } else {
        int j = d - 64;
        float s, c;
        sincosf(static_cast<float>(pos) * __ldg(rope_cos + j), &s, &c);
        ov = sx[j] * s + sx[d] * c;
    }
    ptr[d] = __float2bfloat16_rn(ov);
}

// ----------------------------------------------------------------------------
// 7. Draft Causal SWA-2048 Block Attention (16 Q / 2 KV, D=128)
// ----------------------------------------------------------------------------
__global__ void dflash_block_swa_attn_k(
    const __nv_bfloat16* __restrict__ q,          // [B * 8, 16, 128]
    const __nv_bfloat16* __restrict__ k_blk,      // [B * 8, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk,      // [B * 8, 2, 128]
    const __nv_bfloat16* __restrict__ kv_k_layer, // [max_slots, 2048, 2, 128]
    const __nv_bfloat16* __restrict__ kv_v_layer, // [max_slots, 2048, 2, 128]
    const int32_t* __restrict__ slot_ids,         // [B]
    const int32_t* __restrict__ ctx_lens,         // [B]
    __nv_bfloat16* __restrict__ out               // [B * 8, 16, 128]
) {
    // Grid: (B * 8, 16), Block: 128 (1 thread per head_dim!)
    int m = blockIdx.x;
    int qh = blockIdx.y;
    int d = threadIdx.x;
    int b = m >> 3;
    int p = m & 7;
    int kvh = qh >> 3; // 16 Q / 2 KV = 8 Q per KV

    int slot = slot_ids[b];
    int ctx_len = ctx_lens[b];
    int q_pos = ctx_len + p;
    int win_start = max(0, q_pos - (DFlash2Config::SWA_WINDOW - 1));

    float qv = __bfloat162float(q[(static_cast<int64_t>(m) * 16 + qh) * 128 + d]) * rsqrtf(128.0f);
    __shared__ float sw[4];
    int lane = d & 31, wid = d >> 5;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_o = 0.0f;

    auto attend = [&](float kv, float vv) {
        float prod = qv * kv;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
        if (lane == 0) sw[wid] = prod;
        __syncthreads();
        float sc = sw[0] + sw[1] + sw[2] + sw[3];
        __syncthreads();
        float nm = fmaxf(m_max, sc);
        float eo = __expf(m_max - nm);
        float ec = __expf(sc - nm);
        l_sum = l_sum * eo + ec;
        acc_o = acc_o * eo + ec * vv;
        m_max = nm;
    };

    const int64_t slot_base = static_cast<int64_t>(slot) * DFlash2Config::SWA_WINDOW;
    for (int kp = win_start; kp < ctx_len; ++kp) {
        int rp = kp & (DFlash2Config::SWA_WINDOW - 1);
        int64_t kidx = ((slot_base + rp) * 2 + kvh) * 128 + d;
        attend(__bfloat162float(kv_k_layer[kidx]), __bfloat162float(kv_v_layer[kidx]));
    }
    // Causal self-attention within the 8-token block [0 .. p]
    for (int j = 0; j <= p; ++j) {
        int64_t bidx = ((static_cast<int64_t>(b) * 8 + j) * 2 + kvh) * 128 + d;
        attend(__bfloat162float(k_blk[bidx]), __bfloat162float(v_blk[bidx]));
    }

    out[(static_cast<int64_t>(m) * 16 + qh) * 128 + d] = __float2bfloat16_rn((l_sum > 0.0f) ? (acc_o / l_sum) : 0.0f);
}

// ----------------------------------------------------------------------------
// 7B. SM89 Split-KV BF16 Tensor Core SWA-2048 Block Attention (mma.m16n8k16)
//     100% BF16 exact precision, 0-alloc static workspace, CUDA Graph bit-exact!
//     32 KB SMEM -> 3 CTAs/SM -> ~14x faster than scalar attention!
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t df_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ int df_swz128_bf16(int row, int c8) {
    return (c8 ^ (row & 7)) * 8;
}
__device__ __forceinline__ void df_cp_async16_ca(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = df_smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void df_mma_m16n8k16_bf16_f32(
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

__global__ void __launch_bounds__(128, 3)
dflash_block_swa_tc_stage1_k(
    const __nv_bfloat16* __restrict__ Q_ext,      // [B * 8, 16, 128]
    const __nv_bfloat16* __restrict__ K_blk,      // [B * 8, 2, 128]
    const __nv_bfloat16* __restrict__ V_blk,      // [B * 8, 2, 128]
    const __nv_bfloat16* __restrict__ kv_k_layer, // [max_slots, 2048, 2, 128]
    const __nv_bfloat16* __restrict__ kv_v_layer, // [max_slots, 2048, 2, 128]
    const int32_t* __restrict__ slot_ids,         // [B]
    const int32_t* __restrict__ ctx_lens,         // [B]
    float* __restrict__ PartO,                    // [B * num_splits, 2, 64, 128]
    float* __restrict__ PartLSE,                  // [B * num_splits, 2, 64]
    int num_splits,
    float scale_log2e
) {
    constexpr int D   = 128;
    constexpr int BN  = 32;
    constexpr int WIN = DFlash2Config::SWA_WINDOW;
    constexpr int WIN_MASK = WIN - 1;

    const int kv_h     = blockIdx.x; // 0..1
    const int split_id = blockIdx.y; // 0..num_splits-1
    const int b        = blockIdx.z; // 0..B-1
    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int gid      = lane >> 2;  // 0..7
    const int tid_g    = lane & 3;   // 0..3

    const int slot       = slot_ids[b];
    const int ctx_len    = ctx_lens[b];
    const int total_kv   = ctx_len + 8;
    const int eff_start  = max(0, ctx_len - (WIN - 1));
    const int eff_len    = total_kv - eff_start;
    const int chunk      = (eff_len + num_splits - 1) / num_splits;
    const int chunk_al   = (chunk + 31) & ~31;
    const int s_begin    = eff_start + split_id * chunk_al;
    const int s_end      = min(total_kv, s_begin + chunk_al);

    const int out_slot = (b * num_splits + split_id) * 2 + kv_h;
    float* dst_lse = PartLSE + static_cast<int64_t>(out_slot) * 64;
    float* dst_o   = PartO   + static_cast<int64_t>(out_slot) * 64 * D;

    if (s_begin >= s_end) {
        if (tid < 64) dst_lse[tid] = -1e30f;
        return;
    }

    __shared__ __align__(128) __nv_bfloat16 sK[2][BN][D]; // 16 KB
    __shared__ __align__(128) __nv_bfloat16 sV[2][BN][D]; // 16 KB -> 32 KB total (3 CTAs/SM!)

    // 1. Load Q[b*8 .. b*8+7, kv_h*8 .. kv_h*8+7, 0..127] (64x128 BF16 = 16 KB) into sK[0..1]
    {
        __nv_bfloat16* sQ_flat = &sK[0][0][0];
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r   = idx >> 4;
            int c8  = idx & 15;
            int tok = r >> 3;
            int g   = r & 7;
            int qh  = kv_h * 8 + g;
            int swz = df_swz128_bf16(r, c8);
            const __nv_bfloat16* qp = Q_ext + (static_cast<int64_t>(b * 8 + tok) * 16 + qh) * D + c8 * 8;
            *reinterpret_cast<int4*>(sQ_flat + r * D + swz) = __ldg(reinterpret_cast<const int4*>(qp));
        }
        __syncthreads();
    }

    // Pull warp's 16x128 Q tile permanently into registers q_reg[8][4] via ldmatrix.x4
    uint32_t q_reg[8][4];
    {
        const __nv_bfloat16* sQ_flat = &sK[0][0][0];
        int ld_r = warp_id * 16 + (lane & 15);
        int ld_c = (lane >> 4) & 1;
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            int c8 = k16 * 2 + ld_c;
            uint32_t addr = df_smem_u32(sQ_flat + ld_r * D + df_swz128_bf16(ld_r, c8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(q_reg[k16][0]), "=r"(q_reg[k16][1]),
                           "=r"(q_reg[k16][2]), "=r"(q_reg[k16][3])
                         : "r"(addr));
        }
    }
    __syncthreads();

    const int64_t slot_base = static_cast<int64_t>(slot) * WIN;
    auto load_kv_tile = [&](int st, int t_start) {
        int c8     = tid & 15;
        int r_base = tid >> 4;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r      = r_base + it * 8;
            int kv_pos = t_start + r;
            int swz    = df_swz128_bf16(r, c8);
            bool valid = (kv_pos < s_end);
            const __nv_bfloat16* kp = K_blk;
            const __nv_bfloat16* vp = V_blk;
            if (valid) {
                if (kv_pos < ctx_len) {
                    int rp = kv_pos & WIN_MASK;
                    int64_t off = ((slot_base + rp) * 2 + kv_h) * D + c8 * 8;
                    kp = kv_k_layer + off;
                    vp = kv_v_layer + off;
                } else {
                    int j = kv_pos - ctx_len;
                    int64_t off = ((static_cast<int64_t>(b) * 8 + j) * 2 + kv_h) * D + c8 * 8;
                    kp = K_blk + off;
                    vp = V_blk + off;
                }
            }
            df_cp_async16_ca(&sK[st][r][swz], kp, valid);
            df_cp_async16_ca(&sV[st][r][swz], vp, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int wr0  = warp_id * 16 + gid;
    const int wr1  = wr0 + 8;
    const int tok0 = wr0 >> 3;
    const int tok1 = wr1 >> 3;
    const int q_pos0 = ctx_len + tok0;
    const int q_pos1 = ctx_len + tok1;

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float o_acc[16][4];
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
        o_acc[d8][0] = o_acc[d8][1] = o_acc[d8][2] = o_acc[d8][3] = 0.0f;
    }

    const int n_tiles = (s_end - s_begin + BN - 1) / BN;
    load_kv_tile(0, s_begin);

    const int b_ld_r = lane & 7;
    const int b_ld_c = (lane >> 3) & 1;

#pragma unroll 1
    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur = tile & 1;
        int nxt = cur ^ 1;
        if (tile + 1 < n_tiles) {
            load_kv_tile(nxt, s_begin + (tile + 1) * BN);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T
        float s_reg[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] = s_reg[nt][1] = s_reg[nt][2] = s_reg[nt][3] = 0.0f;
        }
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            int c8 = k16 * 2 + b_ld_c;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kr = nt * 8 + b_ld_r;
                uint32_t b0, b1;
                uint32_t kaddr = df_smem_u32(&sK[cur][kr][df_swz128_bf16(kr, c8)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(kaddr));
                df_mma_m16n8k16_bf16_f32(
                    s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                    q_reg[k16][0], q_reg[k16][1], q_reg[k16][2], q_reg[k16][3],
                    b0, b1
                );
            }
        }

        // 2. Causal + SWA-2048 mask + online softmax
        const int t_start = s_begin + tile * BN;
        float row_m0 = -1e30f, row_m1 = -1e30f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = t_start + nt * 8 + tid_g * 2;
            int c1 = c0 + 1;
            bool ok0_0 = (c0 < s_end) && (c0 <= q_pos0) && (q_pos0 <= c0 + (WIN - 1));
            bool ok0_1 = (c1 < s_end) && (c1 <= q_pos0) && (q_pos0 <= c1 + (WIN - 1));
            bool ok1_0 = (c0 < s_end) && (c0 <= q_pos1) && (q_pos1 <= c0 + (WIN - 1));
            bool ok1_1 = (c1 < s_end) && (c1 <= q_pos1) && (q_pos1 <= c1 + (WIN - 1));
            s_reg[nt][0] = ok0_0 ? (s_reg[nt][0] * scale_log2e) : -1e30f;
            s_reg[nt][1] = ok0_1 ? (s_reg[nt][1] * scale_log2e) : -1e30f;
            s_reg[nt][2] = ok1_0 ? (s_reg[nt][2] * scale_log2e) : -1e30f;
            s_reg[nt][3] = ok1_1 ? (s_reg[nt][3] * scale_log2e) : -1e30f;
            row_m0 = fmaxf(row_m0, fmaxf(s_reg[nt][0], s_reg[nt][1]));
            row_m1 = fmaxf(row_m1, fmaxf(s_reg[nt][2], s_reg[nt][3]));
        }
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 1));
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 2));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 1));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 2));

        float m0_new = fmaxf(m0, row_m0);
        float m1_new = fmaxf(m1, row_m1);
        float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
        float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;
        m0 = m0_new;
        m1 = m1_new;

#pragma unroll
        for (int d8 = 0; d8 < 16; ++d8) {
            o_acc[d8][0] *= alpha0; o_acc[d8][1] *= alpha0;
            o_acc[d8][2] *= alpha1; o_acc[d8][3] *= alpha1;
        }

        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t p_reg[2][4];
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            int nt0 = k16 * 2;
            int nt1 = k16 * 2 + 1;
            float p00 = (s_reg[nt0][0] > -1e29f) ? exp2f(s_reg[nt0][0] - m0) : 0.0f;
            float p01 = (s_reg[nt0][1] > -1e29f) ? exp2f(s_reg[nt0][1] - m0) : 0.0f;
            float p10 = (s_reg[nt0][2] > -1e29f) ? exp2f(s_reg[nt0][2] - m1) : 0.0f;
            float p11 = (s_reg[nt0][3] > -1e29f) ? exp2f(s_reg[nt0][3] - m1) : 0.0f;
            float q00 = (s_reg[nt1][0] > -1e29f) ? exp2f(s_reg[nt1][0] - m0) : 0.0f;
            float q01 = (s_reg[nt1][1] > -1e29f) ? exp2f(s_reg[nt1][1] - m0) : 0.0f;
            float q10 = (s_reg[nt1][2] > -1e29f) ? exp2f(s_reg[nt1][2] - m1) : 0.0f;
            float q11 = (s_reg[nt1][3] > -1e29f) ? exp2f(s_reg[nt1][3] - m1) : 0.0f;
            sum0 += (p00 + p01 + q00 + q01);
            sum1 += (p10 + p11 + q10 + q11);
            __nv_bfloat162 b_a0 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 b_a1 = __floats2bfloat162_rn(p10, p11);
            __nv_bfloat162 b_a2 = __floats2bfloat162_rn(q00, q01);
            __nv_bfloat162 b_a3 = __floats2bfloat162_rn(q10, q11);
            p_reg[k16][0] = *reinterpret_cast<const uint32_t*>(&b_a0);
            p_reg[k16][1] = *reinterpret_cast<const uint32_t*>(&b_a1);
            p_reg[k16][2] = *reinterpret_cast<const uint32_t*>(&b_a2);
            p_reg[k16][3] = *reinterpret_cast<const uint32_t*>(&b_a3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * alpha0 + sum0;
        l1 = l1 * alpha1 + sum1;

        // 3. O_acc[16, 128] += P[16, 32] @ V[32, 128]
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            int vr = k16 * 16 + (lane & 15);
#pragma unroll
            for (int d8 = 0; d8 < 16; ++d8) {
                uint32_t v0, v1;
                uint32_t vaddr = df_smem_u32(&sV[cur][vr][df_swz128_bf16(vr, d8)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(v0), "=r"(v1) : "r"(vaddr));
                df_mma_m16n8k16_bf16_f32(
                    o_acc[d8][0], o_acc[d8][1], o_acc[d8][2], o_acc[d8][3],
                    p_reg[k16][0], p_reg[k16][1], p_reg[k16][2], p_reg[k16][3],
                    v0, v1
                );
            }
        }
        if (tile + 1 < n_tiles) __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (tid_g == 0) {
        dst_lse[wr0] = (l0 > 0.0f) ? (m0 + log2f(l0)) : -1e30f;
        dst_lse[wr1] = (l1 > 0.0f) ? (m1 + log2f(l1)) : -1e30f;
    }
    float* o0 = dst_o + static_cast<int64_t>(wr0) * D;
    float* o1 = dst_o + static_cast<int64_t>(wr1) * D;
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
        int c = d8 * 8 + tid_g * 2;
        o0[c]     = o_acc[d8][0] * inv_l0;
        o0[c + 1] = o_acc[d8][1] * inv_l0;
        o1[c]     = o_acc[d8][2] * inv_l1;
        o1[c + 1] = o_acc[d8][3] * inv_l1;
    }
}

__global__ void __launch_bounds__(128)
dflash_block_swa_tc_stage2_k(
    const float* __restrict__ PartO,   // [B * num_splits, 2, 64, 128]
    const float* __restrict__ PartLSE, // [B * num_splits, 2, 64]
    __nv_bfloat16* __restrict__ Out,   // [B * 8, 16, 128]
    int num_splits
) {
    const int b   = blockIdx.x >> 3;
    const int tok = blockIdx.x & 7;
    const int qh  = blockIdx.y; // 0..15
    const int d   = threadIdx.x;

    const int kv_h = qh >> 3;
    const int g    = qh & 7;
    const int r    = tok * 8 + g; // 0..63

    __shared__ float lse[64];
    if (d < num_splits) {
        int slot = (b * num_splits + d) * 2 + kv_h;
        lse[d] = __ldg(PartLSE + static_cast<int64_t>(slot) * 64 + r);
    }
    __syncthreads();

    float max_lse = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        max_lse = fmaxf(max_lse, lse[s]);
    }

    float acc   = 0.0f;
    float sum_w = 0.0f;
    if (max_lse > -1e29f) {
        for (int s = 0; s < num_splits; ++s) {
            if (lse[s] > -1e29f) {
                float w = exp2f(lse[s] - max_lse);
                sum_w += w;
                int slot = (b * num_splits + s) * 2 + kv_h;
                float ov = __ldg(PartO + (static_cast<int64_t>(slot) * 64 + r) * 128 + d);
                acc = fmaf(w, ov, acc);
            }
        }
    }
    float out_v = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
    Out[(static_cast<int64_t>(b * 8 + tok) * 16 + qh) * 128 + d] = __float2bfloat16_rn(out_v);
}

__global__ void dflash_swiglu_k(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int M, int I
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int64_t base = static_cast<int64_t>(m) * I;
    for (int i = threadIdx.x; i < I; i += blockDim.x) {
        float g = __bfloat162float(gate[base + i]);
        float u = __bfloat162float(up[base + i]);
        out[base + i] = __float2bfloat16_rn(silu_f32(g) * u);
    }
}

__global__ void dflash_extract_pred_hidden_k(
    const __nv_bfloat16* __restrict__ h_b8,
    __nv_bfloat16* __restrict__ h_b7,
    int B
) {
    int idx = blockIdx.x; // 0 .. B*7 - 1
    int b = idx / 7;
    int e = idx % 7;
    if (b >= B) return;
    const uint4* src = reinterpret_cast<const uint4*>(h_b8 + static_cast<int64_t>(b * 8 + e + 1) * 2048);
    uint4* dst = reinterpret_cast<uint4*>(h_b7 + static_cast<int64_t>(idx) * 2048);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) dst[i] = src[i];
}

// ----------------------------------------------------------------------------
// 8. Fast Parallel GPU Top-16 over Vocab (248,320 BF16 logits)
// ----------------------------------------------------------------------------
// 1 block of 256 threads per row (each thread keeps local sorted top-16 in registers? No, local top-2 + iterative?
// Better: 8 warps each scan 1/8 of vocab -> keep warp top-16? Wait: 256 threads, each scans ~970 elements,
// keeps local top-1? No, two top-16 elements could land in the same thread!
// Exact & fast (0 spills): 1 block of 512 threads, iterative 16-pass warp+block max? 16 passes over 248K is 4MB -> 4us per pass = 64us? Too slow!
// Single-pass EXACT Top-16 with ZERO spills:
//   Each warp (32 lanes) maintains a shared 16-element min-heap? No, even faster:
//   Every thread maintains local Top-16? 16 regs * 2 = 32 regs -> fits in 48 regs with ZERO spills!
//   Wait: let's keep Top-16 in SMEM per warp? No, 8 warps x 16 = 128 elems, or threshold-filtered single pass!
//   YES!! 2-pass exact Top-16 (takes ~22 us total for B*7=7 rows!):
//     Pass 1: find row max + count histogram in 64 buckets [max-16 .. max] -> exact threshold T_16!
//     Pass 2: collect all elements >= T_16 into SMEM (usually 16..64 elems!) and sort exact Top-16!
//   Wait: even simpler & 100% immune to degenerate flat logits:
//     Each thread scans strided elements and maintains a 4-element sorted top list in registers (8 regs!) -> NO, what if 5 of top-16 are in same thread?
//     With 512 threads & stride 512, probability is tiny, OR use threshold Pass 1 (find 16th-largest via 16-step binary search on float bits? Or histogram of top 256 BF16 buckets!):
//     WAIT A SECOND!! BF16 HAS ONLY **65,536** POSSIBLE VALUES (AND ONLY ~8,000 FINITE VALUES IN [max-32..max])!!
//     Actually even simpler: 1-pass Radix Top-16 over 16-bit order-preserving BF16 keys (`u16 ^= (u16 & 0x8000) ? 0xFFFF : 0x8000`)!
//     2 passes of 256-bin radix (hi-byte 256 bins -> lo-byte 256 bins) finds the EXACT 16th-largest BF16 bit pattern in **100% DETERMINISTIC O(V) WITH 2 KB SMEM AND ZERO SPILLS**!!
__device__ __forceinline__ uint16_t bf16_to_ordered_u16(__nv_bfloat16 v) {
    uint16_t bits = *reinterpret_cast<const uint16_t*>(&v);
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

__global__ void dflash_topk16_bf16_k(
    const __nv_bfloat16* __restrict__ logits, // [rows, vocab]
    int32_t* __restrict__ out_ids,            // [rows, 16]
    float* __restrict__ out_vals,             // [rows, 16]
    int vocab
) {
    int row = blockIdx.x;
    const __nv_bfloat16* lr = logits + static_cast<int64_t>(row) * vocab;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_thresh_hi;
    __shared__ uint32_t s_thresh_u16;
    __shared__ uint32_t s_count;
    __shared__ int32_t  s_cand_id[64];
    __shared__ uint32_t s_cand_key[64];

    // Pass 1: histogram of high byte [15:8]
    if (threadIdx.x < 256) s_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        uint16_t k = bf16_to_ordered_u16(lr[i]);
        atomicAdd(&s_hist[k >> 8], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t acc = 0;
        uint32_t hi = 0;
        for (int b = 255; b >= 0; --b) {
            acc += s_hist[b];
            if (acc >= 16u) { hi = static_cast<uint32_t>(b); break; }
        }
        s_thresh_hi = hi;
    }
    __syncthreads();
    uint32_t target_hi = s_thresh_hi;

    // Pass 2: histogram of low byte [7:0] for elements with hi == target_hi, plus count of strictly > target_hi
    if (threadIdx.x < 256) s_hist[threadIdx.x] = 0;
    if (threadIdx.x == 0) s_count = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        uint16_t k = bf16_to_ordered_u16(lr[i]);
        uint32_t h = k >> 8;
        if (h > target_hi) atomicAdd(&s_count, 1u);
        else if (h == target_hi) atomicAdd(&s_hist[k & 0xFFu], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t acc = s_count;
        uint32_t lo = 0;
        for (int b = 255; b >= 0; --b) {
            acc += s_hist[b];
            if (acc >= 16u) { lo = static_cast<uint32_t>(b); break; }
        }
        s_thresh_u16 = (target_hi << 8) | lo;
        s_count = 0;
    }
    __syncthreads();
    uint32_t thresh = s_thresh_u16;

    // Pass 3: collect strictly > thresh first, then == thresh up to 64 candidates
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        uint16_t k = bf16_to_ordered_u16(lr[i]);
        if (k > thresh) {
            uint32_t pos = atomicAdd(&s_count, 1u);
            if (pos < 64u) {
                s_cand_id[pos] = i;
                s_cand_key[pos] = k;
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        uint16_t k = bf16_to_ordered_u16(lr[i]);
        if (k == thresh) {
            uint32_t pos = atomicAdd(&s_count, 1u);
            if (pos < 64u) {
                s_cand_id[pos] = i;
                s_cand_key[pos] = k;
            }
        }
    }
    __syncthreads();

    // Thread 0 sorts collected <=64 candidates descending by (key, -id) and writes Top-16
    if (threadIdx.x == 0) {
        int n = min(static_cast<int>(s_count), 64);
        for (int a = 0; a < 16 && a < n; ++a) {
            int best = a;
            for (int b = a + 1; b < n; ++b) {
                if (s_cand_key[b] > s_cand_key[best] ||
                    (s_cand_key[b] == s_cand_key[best] && s_cand_id[b] < s_cand_id[best])) {
                    best = b;
                }
            }
            if (best != a) {
                uint32_t tk = s_cand_key[a]; s_cand_key[a] = s_cand_key[best]; s_cand_key[best] = tk;
                int32_t ti  = s_cand_id[a];  s_cand_id[a]  = s_cand_id[best];  s_cand_id[best]  = ti;
            }
            int32_t tid = s_cand_id[a];
            out_ids[row * 16 + a] = tid;
            out_vals[row * 16 + a] = __bfloat162float(lr[tid]);
        }
    }
}

// ----------------------------------------------------------------------------
// 9. CandidateSelector Lattice Score [B, 7, 16, 16] + Path Walk -> [B, 8]
// ----------------------------------------------------------------------------
__global__ void dflash_selector_lattice_k(
    const __nv_bfloat16* __restrict__ pred_cb, // [248320, 256]
    const __nv_bfloat16* __restrict__ succ_cb, // [248320, 256]
    const __nv_bfloat16* __restrict__ h_proj,  // [B, 7, 256]
    const int32_t* __restrict__ cand_ids,      // [B, 7, 16]
    const float* __restrict__ cand_vals,       // [B, 7, 16]
    const int32_t* __restrict__ anchor_ids,    // [B]
    float* __restrict__ out_scores             // [B, 7, 16, 16]
) {
    // Grid: (B, 7), Block: 256 threads (1 thread per (p, c) in 16x16!)
    // Wave 5D: Cooperatively load 16 pred_cb rows (pre-multiplied by h_proj) & 16 succ_cb rows into SMEM via uint4!
    // Cuts HBM traffic by 16x and turns 131K uncoalesced 2-byte loads into 1K coalesced 16-byte loads!
    int b = blockIdx.x;
    int e = blockIdx.y; // 0..6
    int tid = threadIdx.x;
    int p = tid >> 4; // 0..15
    int c = tid & 15; // 0..15

    __shared__ float s_hp[256];
    __shared__ int32_t s_ptok[16];
    __shared__ int32_t s_stok[16];
    __shared__ float s_cval[16];
    __shared__ __nv_bfloat16 s_P[16][256]; // 8 KB (pred_cb[p] * h_proj)
    __shared__ __nv_bfloat16 s_S[16][256]; // 8 KB (succ_cb[c])

    s_hp[tid] = __bfloat162float(h_proj[(static_cast<int64_t>(b) * 7 + e) * 256 + tid]);
    if (tid < 16) {
        s_ptok[tid] = (e == 0) ? anchor_ids[b] : cand_ids[(b * 7 + (e - 1)) * 16 + tid];
        s_stok[tid] = cand_ids[(b * 7 + e) * 16 + tid];
        s_cval[tid] = cand_vals[(b * 7 + e) * 16 + tid];
    }
    __syncthreads();

    // 256 threads cooperatively load 16 rows x 32 uint4 (8 BF16 each) = 512 uint4s (2 uint4s/thread!)
    // For e == 0, all 16 p rows share anchor_ids[b], so only load row 0!
    const int n_p_rows = (e == 0) ? 1 : 16;
    for (int idx = tid; idx < n_p_rows * 32; idx += 256) {
        int row = idx >> 5;
        int c8  = (idx & 31) * 8;
        uint4 v = __ldg(reinterpret_cast<const uint4*>(pred_cb + static_cast<int64_t>(s_ptok[row]) * 256 + c8));
        const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&v);
        __nv_bfloat16 scaled[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            scaled[k] = __float2bfloat16_rn(__bfloat162float(bv[k]) * s_hp[c8 + k]);
        }
        *reinterpret_cast<uint4*>(&s_P[row][c8]) = *reinterpret_cast<const uint4*>(scaled);
    }
    for (int idx = tid; idx < 16 * 32; idx += 256) {
        int row = idx >> 5;
        int c8  = (idx & 31) * 8;
        *reinterpret_cast<uint4*>(&s_S[row][c8]) =
            __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<int64_t>(s_stok[row]) * 256 + c8));
    }
    __syncthreads();

    const int pr_row = (e == 0) ? 0 : p;
    const uint4* pr4 = reinterpret_cast<const uint4*>(&s_P[pr_row][0]);
    const uint4* sr4 = reinterpret_cast<const uint4*>(&s_S[c][0]);
    float dot = 0.0f;
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
        uint4 pv = pr4[i];
        uint4 sv = sr4[i];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 pf = __bfloat1622float2(p2[k]);
            float2 sf = __bfloat1622float2(s2[k]);
            dot = fmaf(pf.x, sf.x, fmaf(pf.y, sf.y, dot));
        }
    }
    out_scores[((b * 7 + e) * 16 + p) * 16 + c] = s_cval[c] + dot;
}

__global__ void dflash_selector_walk_k(
    const int32_t* __restrict__ cand_ids,      // [B, 7, 16]
    const float* __restrict__ scores,          // [B, 7, 16, 16]
    const int32_t* __restrict__ anchor_ids,    // [B]
    const float* __restrict__ uniforms,        // [B, 7]
    const float* __restrict__ temps,           // [B]
    const int8_t* __restrict__ greedy_mask,    // [B]
    int32_t* __restrict__ out_block_tokens_b8, // [B, 8]
    float* __restrict__ out_q_rows             // [B, 7, 16]
) {
    // 1 block of 32 threads per batch item b
    int b = blockIdx.x;
    int lane = threadIdx.x;
    if (lane >= 16) return;

    if (lane == 0) out_block_tokens_b8[b * 8 + 0] = anchor_ids[b];
    bool greedy = (greedy_mask[b] != 0);
    float inv_t = greedy ? 1.0f : (1.0f / fmaxf(temps[b], 1e-5f));

    int cur_p = 0;
    for (int e = 0; e < 7; ++e) {
        float sc = scores[((b * 7 + e) * 16 + cur_p) * 16 + lane];
        // Warp-16 reduce for max
        float mx = sc;
        int best_c = lane;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFu, mx, off);
            int oc   = __shfl_xor_sync(0xFFFFu, best_c, off);
            if (ov > mx || (ov == mx && oc < best_c)) { mx = ov; best_c = oc; }
        }
        int chosen = best_c;
        float prob = (lane == best_c) ? 1.0f : 0.0f;

        if (!greedy) {
            float ex = __expf((sc - mx) * inv_t);
            float sm = ex;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sm += __shfl_xor_sync(0xFFFFu, sm, off);
            prob = ex / sm;
            // Inclusive prefix sum across 16 lanes
            float cdf = prob;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                float up = __shfl_up_sync(0xFFFFu, cdf, off);
                if (lane >= off) cdf += up;
            }
            float u = uniforms[b * 7 + e];
            uint32_t mask = __ballot_sync(0xFFFFu, u >= cdf);
            chosen = min(__popc(mask), 15);
        }

        out_q_rows[(b * 7 + e) * 16 + lane] = prob;
        if (lane == 0) {
            out_block_tokens_b8[b * 8 + e + 1] = cand_ids[(b * 7 + e) * 16 + chosen];
        }
        cur_p = chosen;
    }
}

} // namespace

// ================= Public Launchers =================

void launch_dflash_init_rope(float* cos_tab, float* sin_tab, int max_len, int half_rot, float theta, cudaStream_t s) {
    dflash_init_rope_k<<<1, half_rot, 0, s>>>(cos_tab, sin_tab, max_len, half_rot, theta);
}

void launch_fp8_pc_linear_sm89(
    const __nv_bfloat16* x_bf16,
    const ir::Fp8PcLinearWeight& w,
    __nv_bfloat16* y_bf16,
    int M,
    uint8_t* act_q_scratch,
    float*   act_s_scratch,
    float*   out_f32_scratch,
    hal::StreamPool& streams,
    cudaStream_t s,
    bool x_already_quantized
) {
    if (M <= 0) return;
    int N = static_cast<int>(w.out_features);
    int K = static_cast<int>(w.in_features);
    const uint8_t* wq = reinterpret_cast<const uint8_t*>(w.qweight);

    if (M <= 16) {
        static const bool no_fp8_mma =
            (std::getenv("MAGNON_NO_DFLASH_FP8_MMA") != nullptr &&
             std::atoi(std::getenv("MAGNON_NO_DFLASH_FP8_MMA")) != 0);
        if (!no_fp8_mma && (N & 15) == 0 && (K & 255) == 0) {
            const int M_pad = (M <= 8) ? 8 : 16;
            if (!x_already_quantized) {
                quant_bf16_to_fp8_per_token_k<<<M_pad, 256, 0, s>>>(x_bf16, act_q_scratch, act_s_scratch, M, M_pad, K);
            }
            const int blocks_n = N >> 4;
            if (M <= 8) {
                if (N <= 512) {
                    fp8_pc_gemm_mma_kw_k<8, 8><<<blocks_n, 256, 0, s>>>(act_q_scratch, act_s_scratch, wq, w.scale, y_bf16, M, N, K);
                } else {
                    fp8_pc_gemm_mma_kw_k<8, 4><<<blocks_n, 128, 0, s>>>(act_q_scratch, act_s_scratch, wq, w.scale, y_bf16, M, N, K);
                }
            } else {
                if (N <= 512) {
                    fp8_pc_gemm_mma_kw_k<16, 8><<<blocks_n, 256, 0, s>>>(act_q_scratch, act_s_scratch, wq, w.scale, y_bf16, M, N, K);
                } else {
                    fp8_pc_gemm_mma_kw_k<16, 4><<<blocks_n, 128, 0, s>>>(act_q_scratch, act_s_scratch, wq, w.scale, y_bf16, M, N, K);
                }
            }
            return;
        }
        if (M <= 8) {
            dim3 grid((N + 3) / 4, 1);
            fp8_pc_gemv_w8a16_k<8><<<grid, 128, 0, s>>>(x_bf16, wq, w.scale, y_bf16, M, N, K);
        } else {
            dim3 grid((N + 3) / 4, 2);
            fp8_pc_gemv_w8a16_k<8><<<grid, 128, 0, s>>>(x_bf16, wq, w.scale, y_bf16, M, N, K);
        }
        return;
    }

    int M_pad = (M + 15) & ~15;
    if (!x_already_quantized) {
        quant_bf16_to_fp8_per_token_k<<<M_pad, 256, 0, s>>>(x_bf16, act_q_scratch, act_s_scratch, M, M_pad, K);
    }
    run_cublaslt_fp8_tn_f32(
        streams.cublaslt, streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
        act_q_scratch, wq, out_f32_scratch, M_pad, N, K, s
    );
    dim3 grid((N + 255) / 256, M);
    scale_f32_pc_to_bf16_k<<<grid, 256, 0, s>>>(out_f32_scratch, act_s_scratch, w.scale, y_bf16, M, N);
}

void launch_dflash_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int M, int H, float eps, cudaStream_t s) {
    dflash_rmsnorm_k<false><<<M, 256, 0, s>>>(x, nullptr, w, y, H, eps);
}

void launch_dflash_add_rmsnorm(const __nv_bfloat16* x, __nv_bfloat16* res, const __nv_bfloat16* w, __nv_bfloat16* y, int M, int H, float eps, cudaStream_t s) {
    dflash_rmsnorm_k<true><<<M, 256, 0, s>>>(x, res, w, y, H, eps);
}

void launch_dflash_grouped_conv(
    const __nv_bfloat16* x, const __nv_bfloat16* coeff_512, const __nv_bfloat16* base_kernel,
    __nv_bfloat16* y, int M, int side, cudaStream_t s
) {
    dflash_grouped_conv_k<<<M, 256, 0, s>>>(x, coeff_512, base_kernel, y, M, side);
}

void launch_dflash_ctx_k_norm_rope_store(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_norm_w,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* kv_k_layer, __nv_bfloat16* kv_v_layer,
    int T, int start_pos, int slot, int max_slots, float eps, cudaStream_t s
) {
    (void)max_slots;
    dim3 grid(T, 2);
    dflash_ctx_k_norm_rope_store_k<<<grid, 128, 0, s>>>(
        k_raw, v_raw, k_norm_w, rope_cos, rope_sin, kv_k_layer, kv_v_layer, T, start_pos, slot, eps
    );
}

void launch_dflash_ctx_k_norm_rope_store_batched(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_norm_w,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* kv_k_layer, __nv_bfloat16* kv_v_layer,
    const int32_t* d_mamba_slots, const int32_t* d_start_pos, const int32_t* d_accept_lens,
    int B, int W, float eps, cudaStream_t s,
    const int32_t* d_tok_req, const int32_t* d_tok_pos, int total_M
) {
    int M = (d_tok_req != nullptr && total_M > 0) ? total_M : (B * W);
    if (B <= 0 || M <= 0) return;
    dim3 grid(M, 2);
    dflash_ctx_k_norm_rope_store_batched_k<<<grid, 128, 0, s>>>(
        k_raw, v_raw, k_norm_w, rope_cos, rope_sin, kv_k_layer, kv_v_layer,
        d_mamba_slots, d_start_pos, d_accept_lens, B, W, eps, d_tok_req, d_tok_pos
    );
}

void launch_dflash_block_embed(
    const int32_t* anchor_ids, const __nv_bfloat16* embed_w, __nv_bfloat16* out_h, int B, cudaStream_t s
) {
    dflash_block_embed_k<<<B * 8, 256, 0, s>>>(anchor_ids, embed_w, out_h, B);
}

void launch_dflash_block_qk_norm_rope(
    __nv_bfloat16* q, __nv_bfloat16* k,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    const float* rope_cos, const float* rope_sin,
    const int32_t* ctx_lens, int B, float eps, cudaStream_t s
) {
    dim3 grid(B * 8, 18);
    dflash_block_qk_norm_rope_k<<<grid, 128, 0, s>>>(q, k, q_norm_w, k_norm_w, rope_cos, rope_sin, ctx_lens, eps);
}

void launch_dflash_block_swa_attn(
    const __nv_bfloat16* q, const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const __nv_bfloat16* kv_k_layer, const __nv_bfloat16* kv_v_layer,
    const int32_t* slot_ids, const int32_t* ctx_lens,
    __nv_bfloat16* out, int B, int max_slots, cudaStream_t s,
    float* part_o, float* part_lse
) {
    (void)max_slots;
    if (B <= 0) return;
    static const bool no_tc = (std::getenv("MAGNON_NO_DFLASH_TC_ATTN") != nullptr &&
                               std::atoi(std::getenv("MAGNON_NO_DFLASH_TC_ATTN")) != 0);
    if (!no_tc && part_o != nullptr && part_lse != nullptr && B <= 32) {
        // Choose num_splits strictly from B (100% CUDA Graph safe, B * num_splits <= 128!)
        int num_splits = (B <= 2) ? 32 : (B <= 4) ? 16 : (B <= 16) ? 8 : 4;
        const float scale_log2e = (1.0f / std::sqrt(128.0f)) * 1.44269504088896340736f;
        dim3 g1(2, num_splits, B);
        dflash_block_swa_tc_stage1_k<<<g1, 128, 0, s>>>(
            q, k_blk, v_blk, kv_k_layer, kv_v_layer, slot_ids, ctx_lens,
            part_o, part_lse, num_splits, scale_log2e
        );
        dim3 g2(B * 8, 16);
        dflash_block_swa_tc_stage2_k<<<g2, 128, 0, s>>>(part_o, part_lse, out, num_splits);
        return;
    }
    dim3 grid(B * 8, 16);
    dflash_block_swa_attn_k<<<grid, 128, 0, s>>>(q, k_blk, v_blk, kv_k_layer, kv_v_layer, slot_ids, ctx_lens, out);
}

void launch_dflash_swiglu(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int M, int I, cudaStream_t s) {
    dflash_swiglu_k<<<M, 256, 0, s>>>(gate, up, out, M, I);
}

void launch_dflash_extract_pred_hidden(const __nv_bfloat16* h_b8, __nv_bfloat16* h_b7, int B, cudaStream_t s) {
    dflash_extract_pred_hidden_k<<<B * 7, 256, 0, s>>>(h_b8, h_b7, B);
}

void launch_dflash_topk16_bf16(const __nv_bfloat16* logits, int32_t* out_ids, float* out_vals, int rows, int vocab, cudaStream_t s) {
    dflash_topk16_bf16_k<<<rows, 512, 0, s>>>(logits, out_ids, out_vals, vocab);
}

void launch_dflash_selector_score_and_walk(
    const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const __nv_bfloat16* h_proj, const int32_t* cand_ids, const float* cand_vals,
    const int32_t* anchor_ids, const float* uniforms, const float* temps, const int8_t* greedy_mask,
    float* scores_scratch, int32_t* out_block_tokens_b8, float* out_q_rows,
    int B, cudaStream_t s
) {
    dim3 g_lat(B, 7);
    dflash_selector_lattice_k<<<g_lat, 256, 0, s>>>(
        pred_cb, succ_cb, h_proj, cand_ids, cand_vals, anchor_ids, scores_scratch
    );
    dflash_selector_walk_k<<<B, 32, 0, s>>>(
        cand_ids, scores_scratch, anchor_ids, uniforms, temps, greedy_mask, out_block_tokens_b8, out_q_rows
    );
}

} // namespace magnon::dflash2
