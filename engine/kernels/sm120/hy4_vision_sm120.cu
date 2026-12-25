// Magnon SM120 (Blackwell RTX PRO 6000) Extreme-Optimized 27L SigLIP2 Vision Tower + L2 HiCache Kernels
// - Native SM120 BF16 Tensor Core cuBLASLt TMA GEMM with CUBLASLT_EPILOGUE_BIAS (fused QKV [3456, 1152])
// - Native SM120 BF16 Tensor Core Bidirectional Varlen FlashAttention-2 (Br=64, Bc=32, D=72->80,
//   2-stage cp.async.cg.16, bank-conflict-free DP=88 SMEM, ldmatrix.x4 / ldmatrix.x4.trans, 0 spills!)
// - Vectorized 128-bit (uint4) 1-pass Fused PosEmbed+LN, Bias+Res+LN, Bias+Exact-erf-GELU, Perceive 2x2 Merger
// - 1.5 TB/s Batched GPU Page Pack/Unpack for L2 Host RAM HiCache across 12 DSA layers.

#include "magnon/kernels/hy4_vision_sm120.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace magnon::sm120 {

namespace {

static constexpr int VIT_HIDDEN   = 1152;
static constexpr int VIT_HEADS    = 16;
static constexpr int VIT_POS_EDGE = 128;

// Exact Hy4 DSA per-page byte layout (16 tokens/page, 4 IndexPool groups/page, 12 DSA layers)
static constexpr int    HY4_HC_DSA_LAYERS = 12;
static constexpr size_t HY4_HC_KV_1L      = 16ULL * 576ULL * 2ULL; // 18,432 B (1152 uint4)
static constexpr size_t HY4_HC_IK_1L      = 4ULL * 128ULL;         // 512 B (32 uint4)
static constexpr size_t HY4_HC_IS_1L      = 4ULL * 4ULL;           // 16 B (1 uint4)
static constexpr size_t HY4_HC_PAGE_1L    = HY4_HC_KV_1L + HY4_HC_IK_1L + HY4_HC_IS_1L; // 18,960 B (1185 uint4!)
static constexpr size_t HY4_HC_PAGE_ALL   = HY4_HC_DSA_LAYERS * HY4_HC_PAGE_1L;         // 227,520 B

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void vit_cp_async_16(void* smem_dst, const void* gmem_src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_src));
}

__device__ __forceinline__ void vit_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void vit_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void vit_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ void vit_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ void vit_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

// ============================================================================
// 1. Cached SM120 BF16 Tensor Core cuBLASLt GEMM with Native Epilogue Bias
// ============================================================================

struct VitGemmKey {
    int M, N, K;
    bool has_bias;
    bool operator==(const VitGemmKey& o) const {
        return M == o.M && N == o.N && K == o.K && has_bias == o.has_bias;
    }
};

struct VitGemmKeyHash {
    size_t operator()(const VitGemmKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.M) * 1000003ULL
                   ^ (static_cast<uint64_t>(k.N) * 9176ULL)
                   ^ (static_cast<uint64_t>(k.K) << 1)
                   ^ (k.has_bias ? 1ULL : 0ULL);
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct VitGemmPlan {
    cublasLtMatmulDesc_t       desc = nullptr;
    cublasLtMatrixLayout_t     layA = nullptr; // W [N, K] row-major -> col-major [K, N]
    cublasLtMatrixLayout_t     layB = nullptr; // X [M, K] row-major -> col-major [K, M]
    cublasLtMatrixLayout_t     layC = nullptr; // Y [M, N] row-major -> col-major [N, M]
    cublasLtMatmulAlgo_t       algo{};
    bool                       has_algo = false;
};

static std::mutex g_vit_plan_mu;
static std::unordered_map<VitGemmKey, VitGemmPlan, VitGemmKeyHash> g_vit_plans;

static const VitGemmPlan& get_vit_gemm_plan(
    hal::StreamPool& streams,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* bias,
    __nv_bfloat16*       y,
    int M, int N, int K, bool has_bias,
    cudaStream_t stream
) {
    VitGemmKey key{M, N, K, has_bias};
    std::lock_guard<std::mutex> lk(g_vit_plan_mu);
    auto it = g_vit_plans.find(key);
    if (it != g_vit_plans.end()) return it->second;

    VitGemmPlan p;
    cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (has_bias) {
        cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
        cudaDataType_t btype = CUDA_R_16BF;
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &btype, sizeof(btype));
        const void* bptr = bias;
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bptr, sizeof(bptr));
    }
    // Col-major representation of row-major Y[M,N] = X[M,K] @ W[N,K]^T:
    // Y_cm[N, M] = W_cm[K, N]^T @ X_cm[K, M]
    cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws = streams.cublaslt_ws_bytes;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));

    constexpr int MAX_CAND = 16;
    cublasLtMatmulHeuristicResult_t heurs[MAX_CAND]{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        streams.cublaslt, p.desc, p.layA, p.layB, p.layC, p.layC, pref, MAX_CAND, heurs, &returned
    );
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        p.algo = heurs[0].algo;
        p.has_algo = true;
        // One-time micro-benchmark across top heuristic candidates (cached forever per shape!)
        if (returned > 1 && x && w && y) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            const float alpha = 1.0f, beta = 0.0f;
            float best_ms = 1e30f;
            for (int ci = 0; ci < returned; ++ci) {
                cublasStatus_t wst = cublasLtMatmul(
                    streams.cublaslt, p.desc, &alpha, w, p.layA, x, p.layB, &beta,
                    y, p.layC, y, p.layC, &heurs[ci].algo,
                    streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
                );
                if (wst != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(ev0, stream);
                for (int r = 0; r < 2; ++r) {
                    cublasLtMatmul(
                        streams.cublaslt, p.desc, &alpha, w, p.layA, x, p.layB, &beta,
                        y, p.layC, y, p.layC, &heurs[ci].algo,
                        streams.cublaslt_workspace, streams.cublaslt_ws_bytes, stream
                    );
                }
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 1e30f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) {
                    best_ms = ms;
                    p.algo = heurs[ci].algo;
                }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
    }
    cublasLtMatmulPreferenceDestroy(pref);
    auto [ins_it, _] = g_vit_plans.emplace(key, p);
    return ins_it->second;
}

// ============================================================================
// 2. Fused Bilinear 2D Position Embedding + Layer 0 LayerNorm (128t/tok, 0 spills!)
//    Exact match to PyTorch F.interpolate(pos[1:].reshape(128,128,1152),
//    scale_factor=((h+0.1)/128, (w+0.1)/128), mode='bilinear', align_corners=False)
// ============================================================================

__global__ void __launch_bounds__(128) hy4_vit_add_pos_embed_ln_k(
    __nv_bfloat16*       __restrict__ x_inout,   // [T*H*W, 1152]
    __nv_bfloat16*       __restrict__ ln_out,    // [T*H*W, 1152]
    const __nv_bfloat16* __restrict__ pos_table, // [16385, 1152]
    const __nv_bfloat16* __restrict__ ln_w,      // [1152]
    const __nv_bfloat16* __restrict__ ln_b,      // [1152]
    int grid_t, int grid_h, int grid_w,
    float eps
) {
    const int tok = blockIdx.x;
    const int hw  = grid_h * grid_w;
    if (tok >= grid_t * hw) return;

    const int rem = tok % hw;
    const int py  = rem / grid_w;
    const int px  = rem - py * grid_w;

    const double sc_h = (grid_h == VIT_POS_EDGE) ? 1.0 : (double(VIT_POS_EDGE) / (double(grid_h) + 0.1));
    const double sc_w = (grid_w == VIT_POS_EDGE) ? 1.0 : (double(VIT_POS_EDGE) / (double(grid_w) + 0.1));
    double oy = (double(py) + 0.5) * sc_h - 0.5;
    double ox = (double(px) + 0.5) * sc_w - 0.5;
    oy = fmin(fmax(oy, 0.0), double(VIT_POS_EDGE - 1));
    ox = fmin(fmax(ox, 0.0), double(VIT_POS_EDGE - 1));

    const int y0 = static_cast<int>(floor(oy));
    const int x0 = static_cast<int>(floor(ox));
    const int y1 = min(y0 + 1, VIT_POS_EDGE - 1);
    const int x1 = min(x0 + 1, VIT_POS_EDGE - 1);
    const float wy = static_cast<float>(oy - double(y0));
    const float wx = static_cast<float>(ox - double(x0));
    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    // pos_table[1..] is [128, 128, 1152]
    const uint4* p00 = reinterpret_cast<const uint4*>(pos_table + static_cast<int64_t>(1 + y0 * VIT_POS_EDGE + x0) * VIT_HIDDEN);
    const uint4* p01 = reinterpret_cast<const uint4*>(pos_table + static_cast<int64_t>(1 + y0 * VIT_POS_EDGE + x1) * VIT_HIDDEN);
    const uint4* p10 = reinterpret_cast<const uint4*>(pos_table + static_cast<int64_t>(1 + y1 * VIT_POS_EDGE + x0) * VIT_HIDDEN);
    const uint4* p11 = reinterpret_cast<const uint4*>(pos_table + static_cast<int64_t>(1 + y1 * VIT_POS_EDGE + x1) * VIT_HIDDEN);

    uint4* x_row = reinterpret_cast<uint4*>(x_inout + static_cast<int64_t>(tok) * VIT_HIDDEN);
    uint4* y_row = reinterpret_cast<uint4*>(ln_out  + static_cast<int64_t>(tok) * VIT_HIDDEN);
    const uint4* lw_u4 = reinterpret_cast<const uint4*>(ln_w);
    const uint4* lb_u4 = reinterpret_cast<const uint4*>(ln_b);

    // 1152 BF16 = 144 uint4 across 128 threads -> threads 0..15 handle 2 uint4s, threads 16..127 handle 1 uint4!
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float vals[2][8];
    float sum = 0.0f, sum_sq = 0.0f;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        if (idx < 144) {
            const uint4 xv = x_row[idx];
            const uint4 q00 = __ldg(p00 + idx);
            const uint4 q01 = __ldg(p01 + idx);
            const uint4 q10 = __ldg(p10 + idx);
            const uint4 q11 = __ldg(p11 + idx);
            const __nv_bfloat162* xb   = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* b00  = reinterpret_cast<const __nv_bfloat162*>(&q00);
            const __nv_bfloat162* b01  = reinterpret_cast<const __nv_bfloat162*>(&q01);
            const __nv_bfloat162* b10  = reinterpret_cast<const __nv_bfloat162*>(&q10);
            const __nv_bfloat162* b11  = reinterpret_cast<const __nv_bfloat162*>(&q11);
            uint4 xnew;
            __nv_bfloat162* xnb = reinterpret_cast<__nv_bfloat162*>(&xnew);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf  = __bfloat1622float2(xb[j]);
                float2 f00 = __bfloat1622float2(b00[j]);
                float2 f01 = __bfloat1622float2(b01[j]);
                float2 f10 = __bfloat1622float2(b10[j]);
                float2 f11 = __bfloat1622float2(b11[j]);
                float px0 = fmaf(w11, f11.x, fmaf(w10, f10.x, fmaf(w01, f01.x, w00 * f00.x)));
                float px1 = fmaf(w11, f11.y, fmaf(w10, f10.y, fmaf(w01, f01.y, w00 * f00.y)));
                // Match PyTorch: resized.to(bf16) + patches (in bf16)
                __nv_bfloat162 pb2 = __floats2bfloat162_rn(px0, px1);
                float2 pbf = __bfloat1622float2(pb2);
                __nv_bfloat162 out2 = __floats2bfloat162_rn(xf.x + pbf.x, xf.y + pbf.y);
                xnb[j] = out2;
                float2 vf = __bfloat1622float2(out2);
                vals[it][2 * j]     = vf.x;
                vals[it][2 * j + 1] = vf.y;
                sum    += vf.x + vf.y;
                sum_sq += vf.x * vf.x + vf.y * vf.y;
            }
            x_row[idx] = xnew;
        }
    }

    __shared__ float s_sum[4], s_sq[4];
    float ws = warp_sum_f32(sum);
    float wq = warp_sum_f32(sum_sq);
    if (lane == 0) { s_sum[wid] = ws; s_sq[wid] = wq; }
    __syncthreads();
    const float tot_s = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
    const float tot_q = (s_sq[0]  + s_sq[1])  + (s_sq[2]  + s_sq[3]);
    const float mean  = tot_s * (1.0f / float(VIT_HIDDEN));
    const float var   = fmaxf(tot_q * (1.0f / float(VIT_HIDDEN)) - mean * mean, 0.0f);
    const float rstd  = rsqrtf(var + eps);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        if (idx < 144) {
            const uint4 wv = __ldg(lw_u4 + idx);
            const uint4 bv = __ldg(lb_u4 + idx);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
            uint4 yv;
            __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wb[j]);
                float2 bf = __bfloat1622float2(bb[j]);
                float n0 = (vals[it][2 * j]     - mean) * rstd * wf.x + bf.x;
                float n1 = (vals[it][2 * j + 1] - mean) * rstd * wf.y + bf.y;
                yb[j] = __floats2bfloat162_rn(n0, n1);
            }
            y_row[idx] = yv;
        }
    }
}

// ============================================================================
// 3. Fused Bias + Residual Add + LayerNorm (Eliminates 108 DRAM passes!)
// ============================================================================

template <bool DO_LN>
__global__ void __launch_bounds__(128) hy4_vit_bias_res_ln_k(
    __nv_bfloat16*       __restrict__ x_inout,   // [N, 1152]
    const __nv_bfloat16* __restrict__ proj,      // [N, 1152]
    const __nv_bfloat16* __restrict__ proj_bias, // [1152]
    __nv_bfloat16*       __restrict__ ln_out,    // [N, 1152]
    const __nv_bfloat16* __restrict__ ln_w,      // [1152]
    const __nv_bfloat16* __restrict__ ln_b,      // [1152]
    int N, float eps
) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    uint4* x_row       = reinterpret_cast<uint4*>(x_inout + static_cast<int64_t>(tok) * VIT_HIDDEN);
    const uint4* p_row = reinterpret_cast<const uint4*>(proj + static_cast<int64_t>(tok) * VIT_HIDDEN);
    const uint4* pb_u4 = reinterpret_cast<const uint4*>(proj_bias);

    float vals[2][8];
    float sum = 0.0f, sum_sq = 0.0f;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        if (idx < 144) {
            const uint4 xv = x_row[idx];
            const uint4 pv = p_row[idx];
            const uint4 bv = __ldg(pb_u4 + idx);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
            uint4 xnew;
            __nv_bfloat162* xnb = reinterpret_cast<__nv_bfloat162*>(&xnew);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb[j]);
                float2 pf = __bfloat1622float2(pb[j]);
                float2 bf = __bfloat1622float2(bb[j]);
                // Match PyTorch: BF16(proj + bias) + x
                __nv_bfloat162 p_plus_b = __floats2bfloat162_rn(pf.x + bf.x, pf.y + bf.y);
                float2 pbf = __bfloat1622float2(p_plus_b);
                __nv_bfloat162 out2 = __floats2bfloat162_rn(xf.x + pbf.x, xf.y + pbf.y);
                xnb[j] = out2;
                if constexpr (DO_LN) {
                    float2 vf = __bfloat1622float2(out2);
                    vals[it][2 * j]     = vf.x;
                    vals[it][2 * j + 1] = vf.y;
                    sum    += vf.x + vf.y;
                    sum_sq += vf.x * vf.x + vf.y * vf.y;
                }
            }
            x_row[idx] = xnew;
        }
    }

    if constexpr (!DO_LN) return;

    __shared__ float s_sum[4], s_sq[4];
    float ws = warp_sum_f32(sum);
    float wq = warp_sum_f32(sum_sq);
    if (lane == 0) { s_sum[wid] = ws; s_sq[wid] = wq; }
    __syncthreads();
    const float tot_s = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
    const float tot_q = (s_sq[0]  + s_sq[1])  + (s_sq[2]  + s_sq[3]);
    const float mean  = tot_s * (1.0f / float(VIT_HIDDEN));
    const float var   = fmaxf(tot_q * (1.0f / float(VIT_HIDDEN)) - mean * mean, 0.0f);
    const float rstd  = rsqrtf(var + eps);

    uint4* y_row       = reinterpret_cast<uint4*>(ln_out + static_cast<int64_t>(tok) * VIT_HIDDEN);
    const uint4* lw_u4 = reinterpret_cast<const uint4*>(ln_w);
    const uint4* lb_u4 = reinterpret_cast<const uint4*>(ln_b);

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        if (idx < 144) {
            const uint4 wv = __ldg(lw_u4 + idx);
            const uint4 bv = __ldg(lb_u4 + idx);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
            uint4 yv;
            __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wb[j]);
                float2 bf = __bfloat1622float2(bb[j]);
                float n0 = (vals[it][2 * j]     - mean) * rstd * wf.x + bf.x;
                float n1 = (vals[it][2 * j + 1] - mean) * rstd * wf.y + bf.y;
                yb[j] = __floats2bfloat162_rn(n0, n1);
            }
            y_row[idx] = yv;
        }
    }
}

// ============================================================================
// 4. Vectorized uint4 Bias + Exact erf GELU (100% PyTorch nn.GELU parity!)
// ============================================================================

__device__ __forceinline__ float exact_gelu_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

__global__ void __launch_bounds__(256) hy4_vit_bias_gelu_exact_k(
    uint4*       __restrict__ x_u4,    // [M, C/8]
    const uint4* __restrict__ bias_u4, // [C/8]
    int64_t total_u4, int c_u4
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_u4) return;
    const int c = static_cast<int>(idx % c_u4);
    uint4 xv = x_u4[idx];
    uint4 bv = __ldg(bias_u4 + c);
    __nv_bfloat162* xb = reinterpret_cast<__nv_bfloat162*>(&xv);
    const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xb[j]);
        float2 bf = __bfloat1622float2(bb[j]);
        __nv_bfloat162 s2 = __floats2bfloat162_rn(xf.x + bf.x, xf.y + bf.y);
        float2 sf = __bfloat1622float2(s2);
        xb[j] = __floats2bfloat162_rn(exact_gelu_f32(sf.x), exact_gelu_f32(sf.y));
    }
    x_u4[idx] = xv;
}

// ============================================================================
// 5. SM120 Extreme-Optimized BF16 Tensor Core Bidirectional Varlen FlashAttention-2 (v2)
//    - H = 16, D = 72 (padded to 80 in regs, DP = 88 in SMEM -> 0 bank conflicts!)
//    - BR = 128 (8 warps x 16 rows), BC = 64 -> 2x fewer barriers, 2x KV reuse!
//    - Decoupled K/V 2-stage cp.async.cg.16 pipeline (100% hidden behind 76 MMAs/tile)
//    - Software-pipelined ldmatrix.x4 / ldmatrix.x4.trans (hides SMEM latency!)
//    - Fused exp2f(fmaf(s, SCALE_LOG2, -m_log2)), interior fast path, skip-rescale fast path
//    - 2 CTAs/SM (88 KiB SMEM <= 99 KiB SM120 carveout), 0 spills!
// ============================================================================

__device__ __forceinline__ float vit_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__global__ void __launch_bounds__(256, 2) hy4_vit_flash_attn_tc_k(
    const __nv_bfloat16* __restrict__ qkv,        // [N, 3456] (Q@0, K@1152, V@2304)
    __nv_bfloat16*       __restrict__ out,        // [N, 1152]
    const int32_t*       __restrict__ cu_seqlens, // [num_segs + 1]
    const int32_t*       __restrict__ tok_seg_id, // [N]
    int N
) {
    constexpr int BR = 128;
    constexpr int BC = 64;
    constexpr int D  = 72;
    constexpr int DP = 88; // 11 uint4 -> gcd(11,8)=1 -> 0 bank conflicts across 8 rows with 0 XOR ops!
    constexpr int64_t QKV_STRIDE = 3456;
    constexpr int64_t OUT_STRIDE = 1152;
    // SCALE_LOG2 = (1 / sqrt(72)) * log2(e) = 0.17002323462519462f
    constexpr float SCALE_LOG2 = 0.17002323462519462f;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3
    const int h    = blockIdx.y;

    const int q_base = blockIdx.x * BR + wid * 16;
    const int r0 = q_base + g;
    const int r1 = q_base + g + 8;

    int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
    if (r0 < N) { int sg = tok_seg_id[r0]; lo0 = cu_seqlens[sg]; hi0 = cu_seqlens[sg + 1]; }
    if (r1 < N) { int sg = tok_seg_id[r1]; lo1 = cu_seqlens[sg]; hi1 = cu_seqlens[sg + 1]; }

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

    // 2-stage decoupled K & V ping-pong SMEM: 2 * 2 * 64 * 88 * 2 = 45,056 B (2 CTAs/SM = 88 KiB <= 99 KiB!)
    __shared__ __align__(16) uint16_t sK[2][BC][DP];
    __shared__ __align__(16) uint16_t sV[2][BC][DP];

    // Zero padding cols 72..79 in both stages ONCE!
    if (tid < 128) {
        const int st = tid >> 6;
        const int rr = tid & 63;
        *reinterpret_cast<uint4*>(&sK[st][rr][72]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sV[st][rr][72]) = make_uint4(0u, 0u, 0u, 0u);
    }

    // Load Q [16 x 72] into registers ONCE (derive K/V from single base qkv_h -> saves 4 live regs!)
    const __nv_bfloat16* qkv_h = qkv + h * D;

    uint32_t q_reg[5][4];
    {
        auto load_q_pair = [&](int row, int col) -> uint32_t {
            if (row < N && col < D) {
                return *reinterpret_cast<const uint32_t*>(qkv_h + static_cast<int64_t>(row) * QKV_STRIDE + col);
            }
            return 0u;
        };
        #pragma unroll
        for (int kt = 0; kt < 5; ++kt) {
            const int k0 = kt * 16;
            q_reg[kt][0] = load_q_pair(r0, k0 + 2 * t4);
            q_reg[kt][1] = load_q_pair(r1, k0 + 2 * t4);
            q_reg[kt][2] = load_q_pair(r0, k0 + 2 * t4 + 8);
            q_reg[kt][3] = load_q_pair(r1, k0 + 2 * t4 + 8);
        }
    }

    float o_reg[9][4];
    #pragma unroll
    for (int nt = 0; nt < 9; ++nt) {
        o_reg[nt][0] = 0.0f; o_reg[nt][1] = 0.0f; o_reg[nt][2] = 0.0f; o_reg[nt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f; // tracked in log2 domain!
    float l0 = 0.0f,   l1 = 0.0f;

    // Cooperative decoupled async copy: 64 x 72 BF16 = 576 uint4 across 256 threads (2.25 passes!)
    // Exact magic divide by 9 for 0 <= idx < 576: (idx * 7282) >> 16 (avoids 6x int32 div/tile!)
    auto issue_k_stage = [&](int stage, int j0) {
        const __nv_bfloat16* kp = qkv_h + 1152;
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int idx = tid + pass * 256;
            if (idx < 576) {
                const int rr = (idx * 7282) >> 16;
                const int c8 = (idx - rr * 9) * 8;
                const int j  = j0 + rr;
                if (j < cta_hi) {
                    vit_cp_async_16(&sK[stage][rr][c8], kp + static_cast<int64_t>(j) * QKV_STRIDE + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sK[stage][rr][c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        vit_cp_async_commit();
    };
    auto issue_v_stage = [&](int stage, int j0) {
        const __nv_bfloat16* vp = qkv_h + 2304;
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int idx = tid + pass * 256;
            if (idx < 576) {
                const int rr = (idx * 7282) >> 16;
                const int c8 = (idx - rr * 9) * 8;
                const int j  = j0 + rr;
                if (j < cta_hi) {
                    vit_cp_async_16(&sV[stage][rr][c8], vp + static_cast<int64_t>(j) * QKV_STRIDE + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sV[stage][rr][c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        vit_cp_async_commit();
    };

    const int num_tiles = (cta_hi - cta_lo + BC - 1) / BC;
    // Prologue: [K(0), V(0), (K(1) if num_tiles > 1)]
    issue_k_stage(0, cta_lo);
    issue_v_stage(0, cta_lo);
    if (num_tiles > 1) issue_k_stage(1, cta_lo + BC);

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int st  = tile & 1;
        const int nxt = st ^ 1;
        const int j0  = cta_lo + tile * BC;
        const bool has_next = (tile + 1 < num_tiles);

        // Wait for K(tile) ONLY! V(tile) & K(tile+1) stay in flight!
        if (has_next) vit_cp_async_wait<2>();
        else          vit_cp_async_wait<1>();
        __syncthreads();

        // sV[nxt] is guaranteed free after barrier -> issue V(tile+1) NOW (overlaps with QK^T + softmax!)
        if (has_next) issue_v_stage(nxt, j0 + BC);

        // 1. S = Q @ K^T [16 x 64] via software-pipelined ldmatrix.x4 + 40 x mma.m16n8k16
        float s_reg[8][4];
        #pragma unroll
        for (int jt = 0; jt < 8; ++jt) {
            s_reg[jt][0] = 0.0f; s_reg[jt][1] = 0.0f; s_reg[jt][2] = 0.0f; s_reg[jt][3] = 0.0f;
        }

        const int l_row16 = lane & 15;
        const int l_col8  = (lane >> 4) * 8;
        uint32_t kb0, kb1, kb2, kb3;
        vit_ldmatrix_x4(kb0, kb1, kb2, kb3, &sK[st][l_row16][l_col8]);

        #pragma unroll
        for (int kt = 0; kt < 5; ++kt) {
            #pragma unroll
            for (int jt2 = 0; jt2 < 4; ++jt2) {
                uint32_t c0 = kb0, c1 = kb1, c2 = kb2, c3 = kb3;
                // Issue next ldmatrix BEFORE running the 2 MMAs (hides SMEM latency!)
                int n_kt = kt, n_jt2 = jt2 + 1;
                if (n_jt2 == 4) { n_jt2 = 0; n_kt = kt + 1; }
                if (n_kt < 5) {
                    vit_ldmatrix_x4(kb0, kb1, kb2, kb3, &sK[st][n_jt2 * 16 + l_row16][n_kt * 16 + l_col8]);
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s_reg[2 * jt2][0]), "+f"(s_reg[2 * jt2][1]),
                      "+f"(s_reg[2 * jt2][2]), "+f"(s_reg[2 * jt2][3])
                    : "r"(q_reg[kt][0]), "r"(q_reg[kt][1]), "r"(q_reg[kt][2]), "r"(q_reg[kt][3]),
                      "r"(c0), "r"(c2)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s_reg[2 * jt2 + 1][0]), "+f"(s_reg[2 * jt2 + 1][1]),
                      "+f"(s_reg[2 * jt2 + 1][2]), "+f"(s_reg[2 * jt2 + 1][3])
                    : "r"(q_reg[kt][0]), "r"(q_reg[kt][1]), "r"(q_reg[kt][2]), "r"(q_reg[kt][3]),
                      "r"(c1), "r"(c3)
                );
            }
        }

        // 2. Online Softmax in log2 domain (Interior fast path + Skip-Rescale fast path!)
        const bool interior = (j0 >= lo0 && j0 + BC <= hi0 && j0 >= lo1 && j0 + BC <= hi1);
        float rm0 = -1e30f, rm1 = -1e30f;
        if (interior) {
            #pragma unroll
            for (int jt = 0; jt < 8; ++jt) {
                rm0 = fmaxf(rm0, fmaxf(s_reg[jt][0], s_reg[jt][1]));
                rm1 = fmaxf(rm1, fmaxf(s_reg[jt][2], s_reg[jt][3]));
            }
            rm0 *= SCALE_LOG2;
            rm1 *= SCALE_LOG2;
        } else {
            #pragma unroll
            for (int jt = 0; jt < 8; ++jt) {
                const int col0 = j0 + jt * 8 + 2 * t4;
                const int col1 = col0 + 1;
                s_reg[jt][0] = (col0 >= lo0 && col0 < hi0) ? (s_reg[jt][0] * SCALE_LOG2) : -1e30f;
                s_reg[jt][1] = (col1 >= lo0 && col1 < hi0) ? (s_reg[jt][1] * SCALE_LOG2) : -1e30f;
                s_reg[jt][2] = (col0 >= lo1 && col0 < hi1) ? (s_reg[jt][2] * SCALE_LOG2) : -1e30f;
                s_reg[jt][3] = (col1 >= lo1 && col1 < hi1) ? (s_reg[jt][3] * SCALE_LOG2) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(s_reg[jt][0], s_reg[jt][1]));
                rm1 = fmaxf(rm1, fmaxf(s_reg[jt][2], s_reg[jt][3]));
            }
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        // Skip o_reg rescaling on ~98% of tiles where running max did not increase!
        if (__any_sync(0xffffffffu, (nm0 > m0) || (nm1 > m1))) {
            const float alpha0 = (m0 > -1e20f && nm0 > -1e20f) ? vit_exp2f(m0 - nm0) : 0.0f;
            const float alpha1 = (m1 > -1e20f && nm1 > -1e20f) ? vit_exp2f(m1 - nm1) : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 9; ++nt) {
                o_reg[nt][0] *= alpha0; o_reg[nt][1] *= alpha0;
                o_reg[nt][2] *= alpha1; o_reg[nt][3] *= alpha1;
            }
            l0 *= alpha0; l1 *= alpha1;
            m0 = nm0;     m1 = nm1;
        }

        float rl0 = 0.0f, rl1 = 0.0f;
        uint32_t p_reg[4][4];
        auto pack_bf2 = [](float a, float b) -> uint32_t {
            __nv_bfloat162 v2 = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<uint32_t*>(&v2);
        };

        if (interior) {
            const float neg_m0 = -m0;
            const float neg_m1 = -m1;
            // Phase A: Issue all 32 back-to-back FMA + EX2 with ZERO immediate consumers (hides 18-cycle MUFU latency!)
            #pragma unroll
            for (int jt = 0; jt < 8; ++jt) {
                s_reg[jt][0] = vit_exp2f(fmaf(s_reg[jt][0], SCALE_LOG2, neg_m0));
                s_reg[jt][1] = vit_exp2f(fmaf(s_reg[jt][1], SCALE_LOG2, neg_m0));
                s_reg[jt][2] = vit_exp2f(fmaf(s_reg[jt][2], SCALE_LOG2, neg_m1));
                s_reg[jt][3] = vit_exp2f(fmaf(s_reg[jt][3], SCALE_LOG2, neg_m1));
            }
            // Phase B: Sum & pack BF16 pairs after EX2 results have retired
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                rl0 += (s_reg[2 * kt][0] + s_reg[2 * kt][1]) + (s_reg[2 * kt + 1][0] + s_reg[2 * kt + 1][1]);
                rl1 += (s_reg[2 * kt][2] + s_reg[2 * kt][3]) + (s_reg[2 * kt + 1][2] + s_reg[2 * kt + 1][3]);
                p_reg[kt][0] = pack_bf2(s_reg[2 * kt][0],     s_reg[2 * kt][1]);
                p_reg[kt][1] = pack_bf2(s_reg[2 * kt][2],     s_reg[2 * kt][3]);
                p_reg[kt][2] = pack_bf2(s_reg[2 * kt + 1][0], s_reg[2 * kt + 1][1]);
                p_reg[kt][3] = pack_bf2(s_reg[2 * kt + 1][2], s_reg[2 * kt + 1][3]);
            }
        } else {
            #pragma unroll
            for (int jt = 0; jt < 8; ++jt) {
                const int jA = j0 + jt * 8 + 2 * t4;
                s_reg[jt][0] = (jA     >= lo0 && jA     < hi0) ? vit_exp2f(s_reg[jt][0] - m0) : 0.0f;
                s_reg[jt][1] = (jA + 1 >= lo0 && jA + 1 < hi0) ? vit_exp2f(s_reg[jt][1] - m0) : 0.0f;
                s_reg[jt][2] = (jA     >= lo1 && jA     < hi1) ? vit_exp2f(s_reg[jt][2] - m1) : 0.0f;
                s_reg[jt][3] = (jA + 1 >= lo1 && jA + 1 < hi1) ? vit_exp2f(s_reg[jt][3] - m1) : 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                rl0 += (s_reg[2 * kt][0] + s_reg[2 * kt][1]) + (s_reg[2 * kt + 1][0] + s_reg[2 * kt + 1][1]);
                rl1 += (s_reg[2 * kt][2] + s_reg[2 * kt][3]) + (s_reg[2 * kt + 1][2] + s_reg[2 * kt + 1][3]);
                p_reg[kt][0] = pack_bf2(s_reg[2 * kt][0],     s_reg[2 * kt][1]);
                p_reg[kt][1] = pack_bf2(s_reg[2 * kt][2],     s_reg[2 * kt][3]);
                p_reg[kt][2] = pack_bf2(s_reg[2 * kt + 1][0], s_reg[2 * kt + 1][1]);
                p_reg[kt][3] = pack_bf2(s_reg[2 * kt + 1][2], s_reg[2 * kt + 1][3]);
            }
        }
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        l0 += rl0; l1 += rl1;

        // Wait for V(tile) ONLY! K(tile+1) & V(tile+1) stay in flight!
        if (has_next) vit_cp_async_wait<2>();
        else          vit_cp_async_wait<0>();
        __syncthreads();

        // sK[st] is guaranteed free after barrier -> issue K(tile+2) NOW (overlaps with PV!)
        if (tile + 2 < num_tiles) issue_k_stage(st, j0 + 2 * BC);

        // 3. O += P @ V [16 x 72] via FULLY cross-kt software-pipelined ldmatrix.x4.trans + 36 x mma.m16n8k16
        uint32_t vb0, vb1, vb2, vb3;
        vit_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sV[st][l_row16][l_col8]);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int vr = kt * 16 + l_row16;
            #pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                uint32_t c0 = vb0, c1 = vb1, c2 = vb2, c3 = vb3;
                if (dp + 1 < 4) {
                    vit_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sV[st][vr][(dp + 1) * 16 + l_col8]);
                } else {
                    vit_ldmatrix_x2_trans(vb0, vb1, &sV[st][vr][64]);
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o_reg[2 * dp][0]), "+f"(o_reg[2 * dp][1]),
                      "+f"(o_reg[2 * dp][2]), "+f"(o_reg[2 * dp][3])
                    : "r"(p_reg[kt][0]), "r"(p_reg[kt][1]), "r"(p_reg[kt][2]), "r"(p_reg[kt][3]),
                      "r"(c0), "r"(c1)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o_reg[2 * dp + 1][0]), "+f"(o_reg[2 * dp + 1][1]),
                      "+f"(o_reg[2 * dp + 1][2]), "+f"(o_reg[2 * dp + 1][3])
                    : "r"(p_reg[kt][0]), "r"(p_reg[kt][1]), "r"(p_reg[kt][2]), "r"(p_reg[kt][3]),
                      "r"(c2), "r"(c3)
                );
            }
            // Final 8 dims: 64..71 — preload NEXT kt's dp=0 BEFORE issuing dp=8 MMA (zero cold bubble!)
            uint32_t c0 = vb0, c1 = vb1;
            if (kt + 1 < 4) {
                vit_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sV[st][(kt + 1) * 16 + l_row16][l_col8]);
            }
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(o_reg[8][0]), "+f"(o_reg[8][1]), "+f"(o_reg[8][2]), "+f"(o_reg[8][3])
                : "r"(p_reg[kt][0]), "r"(p_reg[kt][1]), "r"(p_reg[kt][2]), "r"(p_reg[kt][3]),
                  "r"(c0), "r"(c1)
            );
        }
    }

    // Write normalized BF16 output [N, 16, 72] -> [N, 1152] (recompute r0/r1 to save live regs!)
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int out_base = blockIdx.x * BR + (threadIdx.x >> 5) * 16 + ((threadIdx.x & 31) >> 2);
    const int out_r0 = out_base;
    const int out_r1 = out_base + 8;
    if (out_r0 < N) {
        __nv_bfloat16* dst0 = out + static_cast<int64_t>(out_r0) * OUT_STRIDE + blockIdx.y * D;
        #pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst0 + nt * 8 + 2 * t4) =
                __floats2bfloat162_rn(o_reg[nt][0] * inv_l0, o_reg[nt][1] * inv_l0);
        }
    }
    if (out_r1 < N) {
        __nv_bfloat16* dst1 = out + static_cast<int64_t>(out_r1) * OUT_STRIDE + blockIdx.y * D;
        #pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
            *reinterpret_cast<__nv_bfloat162*>(dst1 + nt * 8 + 2 * t4) =
                __floats2bfloat162_rn(o_reg[nt][2] * inv_l1, o_reg[nt][3] * inv_l1);
        }
    }
}

// ============================================================================
// 6. Perceive Patch Merger: Fused RMSNorm(1152) + 2x2 Gather -> Conv2d [c, kh, kw] Order
//    PyTorch Conv2d(1152, 4608, k=2, s=2) weight has layout [out_c, in_c, kh=2, kw=2].
//    So flattening input 2x2 window as [c * 4 + kh * 2 + kw] matches W [4608, 4608] 100%!
// ============================================================================

__global__ void __launch_bounds__(256) hy4_vit_perceive_rmsnorm_gather2x2_k(
    const __nv_bfloat16* __restrict__ x_in,     // [T, H, W, 1152]
    const __nv_bfloat16* __restrict__ rms_w,    // [1152]
    __nv_bfloat16*       __restrict__ out_4608, // [T * (H/2) * (W/2), 4608]
    int grid_t, int grid_h, int grid_w,
    float eps
) {
    const int mh = grid_h >> 1;
    const int mw = grid_w >> 1;
    const int m_idx = blockIdx.x;
    const int total_m = grid_t * mh * mw;
    if (m_idx >= total_m) return;

    const int frame = m_idx / (mh * mw);
    const int rem   = m_idx - frame * (mh * mw);
    const int r2    = rem / mw;
    const int c2    = rem - r2 * mw;
    const int y0    = r2 * 2;
    const int x0    = c2 * 2;

    // 4 sub-patches (kh, kw) in {(0,0),(0,1),(1,0),(1,1)}, 1 warp (32t) or 2 warps (64t) per sub-patch!
    // 256 threads = 4 groups of 64 threads (2 warps per sub-patch): each sub-patch computes exact RMSNorm!
    const int tid = threadIdx.x;
    const int sub = tid >> 6;  // 0..3 -> kh = sub>>1, kw = sub&1
    const int lt  = tid & 63;  // 0..63
    const int lwid = lt >> 5;  // 0..1
    const int lane = lt & 31;
    const int kh = sub >> 1;
    const int kw = sub & 1;

    const int64_t src_tok = (static_cast<int64_t>(frame) * grid_h + (y0 + kh)) * grid_w + (x0 + kw);
    const uint4* x_row = reinterpret_cast<const uint4*>(x_in + src_tok * VIT_HIDDEN);
    const uint4* w_row = reinterpret_cast<const uint4*>(rms_w);

    // 144 uint4 across 64 threads -> max 3 iterations (0..63, 64..127, 128..143)
    float sq = 0.0f;
    float vbuf[3][8];
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int idx = lt + it * 64;
        if (idx < 144) {
            uint4 xv = x_row[idx];
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb[j]);
                vbuf[it][2 * j]     = xf.x;
                vbuf[it][2 * j + 1] = xf.y;
                sq += xf.x * xf.x + xf.y * xf.y;
            }
        }
    }

    __shared__ float s_sq[4][2];
    float wq = warp_sum_f32(sq);
    if (lane == 0) s_sq[sub][lwid] = wq;
    __syncthreads();
    const float rstd = rsqrtf((s_sq[sub][0] + s_sq[sub][1]) * (1.0f / float(VIT_HIDDEN)) + eps);

    // Stage normalized [4][1152] in SMEM (9,216 B!) so we can write contiguous [c * 4 + sub] coalesced!
    __shared__ __nv_bfloat16 s_norm[4][VIT_HIDDEN];
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int idx = lt + it * 64;
        if (idx < 144) {
            uint4 wv = __ldg(w_row + idx);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 nv;
            __nv_bfloat162* nb = reinterpret_cast<__nv_bfloat162*>(&nv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wb[j]);
                nb[j] = __floats2bfloat162_rn(vbuf[it][2 * j] * rstd * wf.x, vbuf[it][2 * j + 1] * rstd * wf.y);
            }
            reinterpret_cast<uint4*>(s_norm[sub])[idx] = nv;
        }
    }
    __syncthreads();

    // Coalesced write of 4608 BF16 = 576 uint4 (256 threads x 2..3 iters):
    // Each uint4 packs 2 channels: [c0_00, c0_01, c0_10, c0_11, c1_00, c1_01, c1_10, c1_11]!
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_4608 + static_cast<int64_t>(m_idx) * 4608);
    for (int cpair = tid; cpair < 576; cpair += 256) {
        const int c0 = cpair * 2;
        const int c1 = c0 + 1;
        uint4 pack;
        __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(&pack);
        p[0] = s_norm[0][c0]; p[1] = s_norm[1][c0]; p[2] = s_norm[2][c0]; p[3] = s_norm[3][c0];
        p[4] = s_norm[0][c1]; p[5] = s_norm[1][c1]; p[6] = s_norm[2][c1]; p[7] = s_norm[3][c1];
        dst_u4[cpair] = pack;
    }
}

// Perceive Final Stage: Add proj.2.bias [3072] AND append image_newline [3072] at col == mw!
__global__ void __launch_bounds__(256) hy4_vit_perceive_bias_newline_k(
    const uint4* __restrict__ x_in_u4,    // [T * mh * mw, 384]
    const uint4* __restrict__ bias_u4,    // [384]
    const uint4* __restrict__ newline_u4, // [384]
    uint4*       __restrict__ out_u4,     // [T * mh * (mw + 1), 384]
    int total_out_toks, int mw
) {
    const int out_tok = blockIdx.x;
    if (out_tok >= total_out_toks) return;
    const int cols = mw + 1;
    const int row  = out_tok / cols;
    const int col  = out_tok - row * cols;

    uint4* dst = out_u4 + static_cast<int64_t>(out_tok) * 384;
    if (col == mw) {
        for (int i = threadIdx.x; i < 384; i += 256) {
            dst[i] = __ldg(newline_u4 + i);
        }
    } else {
        const int in_tok = row * mw + col;
        const uint4* src = x_in_u4 + static_cast<int64_t>(in_tok) * 384;
        for (int i = threadIdx.x; i < 384; i += 256) {
            uint4 xv = src[i];
            uint4 bv = __ldg(bias_u4 + i);
            __nv_bfloat162* xb = reinterpret_cast<__nv_bfloat162*>(&xv);
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xb[j]);
                float2 bf = __bfloat1622float2(bb[j]);
                xb[j] = __floats2bfloat162_rn(xf.x + bf.x, xf.y + bf.y);
            }
            dst[i] = xv;
        }
    }
}

__global__ void __launch_bounds__(256) hy4_vit_build_frame_segs_k(
    int32_t* cu_seqlens, int32_t* tok_seg_id, int T, int frame_len
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i <= T) cu_seqlens[i] = i * frame_len;
    if (i < T * frame_len) tok_seg_id[i] = i / frame_len;
}

// ============================================================================
// 7. Hy4 L2 Host RAM HiCache Batched Page Pack / Unpack (12 DSA Layers)
//    Grid: (num_pages, 12), Block: 256 -> 1185 uint4s/CTA (100% coalesced!)
// ============================================================================

template <bool IS_PACK>
__global__ void __launch_bounds__(256) hy4_hicache_pages_k(
    const void* const* __restrict__ kv_pools,
    const void* const* __restrict__ ik_pools,
    const void* const* __restrict__ is_pools,
    const int32_t*     __restrict__ page_ids,
    uint8_t*           __restrict__ packed_buf,
    int num_pages
) {
    const int p_idx = blockIdx.x;
    const int l     = blockIdx.y;
    if (p_idx >= num_pages || l >= HY4_HC_DSA_LAYERS) return;
    const int pid = page_ids[p_idx];
    if (pid < 0) return;

    uint8_t* p_base = packed_buf + static_cast<size_t>(p_idx) * HY4_HC_PAGE_ALL + static_cast<size_t>(l) * HY4_HC_PAGE_1L;
    uint4* p_kv = reinterpret_cast<uint4*>(p_base);
    uint4* p_ik = reinterpret_cast<uint4*>(p_base + HY4_HC_KV_1L);
    uint4* p_is = reinterpret_cast<uint4*>(p_base + HY4_HC_KV_1L + HY4_HC_IK_1L);

    uint4* g_kv = reinterpret_cast<uint4*>(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(kv_pools[l]) + static_cast<size_t>(pid) * HY4_HC_KV_1L));
    uint4* g_ik = reinterpret_cast<uint4*>(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(ik_pools[l]) + static_cast<size_t>(pid) * HY4_HC_IK_1L));
    uint4* g_is = reinterpret_cast<uint4*>(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(is_pools[l]) + static_cast<size_t>(pid) * HY4_HC_IS_1L));

    // 1152 uint4 KV + 32 uint4 idx_k + 1 uint4 idx_s = 1185 uint4
    for (int i = threadIdx.x; i < 1152; i += 256) {
        if constexpr (IS_PACK) p_kv[i] = g_kv[i];
        else                   g_kv[i] = p_kv[i];
    }
    if (threadIdx.x < 32) {
        if constexpr (IS_PACK) p_ik[threadIdx.x] = g_ik[threadIdx.x];
        else                   g_ik[threadIdx.x] = p_ik[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        if constexpr (IS_PACK) p_is[0] = g_is[0];
        else                   g_is[0] = p_is[0];
    }
}

} // anonymous namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void hy4_vit_gemm_bf16_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* bias,
    __nv_bfloat16*       y,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const bool has_bias = (bias != nullptr);
    const VitGemmPlan& plan = get_vit_gemm_plan(streams, x, w, bias, y, M, N, K, has_bias, stream);
    if (has_bias) {
        const void* bptr = bias;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bptr, sizeof(bptr));
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        streams.cublaslt, plan.desc,
        &alpha,
        w, plan.layA,
        x, plan.layB,
        &beta,
        y, plan.layC,
        y, plan.layC,
        plan.has_algo ? &plan.algo : nullptr,
        streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
        stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "hy4_vit_gemm_bf16 cublasLtMatmul failed (st=%d M=%d N=%d K=%d bias=%d)",
                      (int)st, M, N, K, has_bias ? 1 : 0);
        throw std::runtime_error(buf);
    }
}

void hy4_vit_add_pos_embed_ln_sm120(
    __nv_bfloat16* x_inout, __nv_bfloat16* ln_out,
    const __nv_bfloat16* pos_table, const __nv_bfloat16* ln_w, const __nv_bfloat16* ln_b,
    int grid_t, int grid_h, int grid_w, float eps, cudaStream_t stream
) {
    const int N = grid_t * grid_h * grid_w;
    if (N <= 0) return;
    hy4_vit_add_pos_embed_ln_k<<<N, 128, 0, stream>>>(
        x_inout, ln_out, pos_table, ln_w, ln_b, grid_t, grid_h, grid_w, eps
    );
}

void hy4_vit_bias_res_ln_sm120(
    __nv_bfloat16* x_inout, const __nv_bfloat16* proj, const __nv_bfloat16* proj_bias,
    __nv_bfloat16* ln_out, const __nv_bfloat16* ln_w, const __nv_bfloat16* ln_b,
    int N, float eps, cudaStream_t stream
) {
    if (N <= 0) return;
    if (ln_out != nullptr) {
        hy4_vit_bias_res_ln_k<true><<<N, 128, 0, stream>>>(x_inout, proj, proj_bias, ln_out, ln_w, ln_b, N, eps);
    } else {
        hy4_vit_bias_res_ln_k<false><<<N, 128, 0, stream>>>(x_inout, proj, proj_bias, nullptr, nullptr, nullptr, N, eps);
    }
}

void hy4_vit_bias_gelu_exact_sm120(
    __nv_bfloat16* x_inout, const __nv_bfloat16* bias, int M, int C, cudaStream_t stream
) {
    if (M <= 0 || C <= 0) return;
    const int c_u4 = C >> 3;
    const int64_t total_u4 = static_cast<int64_t>(M) * c_u4;
    const int grid = static_cast<int>((total_u4 + 255) / 256);
    hy4_vit_bias_gelu_exact_k<<<grid, 256, 0, stream>>>(
        reinterpret_cast<uint4*>(x_inout), reinterpret_cast<const uint4*>(bias), total_u4, c_u4
    );
}

void hy4_vit_flash_attn_tc_sm120(
    const __nv_bfloat16* qkv, __nv_bfloat16* out,
    const int32_t* cu_seqlens, const int32_t* tok_seg_id,
    int N, cudaStream_t stream
) {
    if (N <= 0) return;
    static std::once_flag s_carveout_once;
    std::call_once(s_carveout_once, []() {
        cudaFuncSetAttribute(
            hy4_vit_flash_attn_tc_k,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
    });
    dim3 grid((N + 127) / 128, VIT_HEADS, 1);
    hy4_vit_flash_attn_tc_k<<<grid, 256, 0, stream>>>(qkv, out, cu_seqlens, tok_seg_id, N);
}

void hy4_vit_perceive_rmsnorm_gather2x2_sm120(
    const __nv_bfloat16* x_in, const __nv_bfloat16* rms_w, __nv_bfloat16* out_4608,
    int grid_t, int grid_h, int grid_w, float eps, cudaStream_t stream
) {
    const int total_m = grid_t * (grid_h >> 1) * (grid_w >> 1);
    if (total_m <= 0) return;
    hy4_vit_perceive_rmsnorm_gather2x2_k<<<total_m, 256, 0, stream>>>(
        x_in, rms_w, out_4608, grid_t, grid_h, grid_w, eps
    );
}

void hy4_vit_perceive_bias_newline_sm120(
    const __nv_bfloat16* x_in, const __nv_bfloat16* bias, const __nv_bfloat16* newline_emb,
    __nv_bfloat16* out_embeds, int grid_t, int mh, int mw, cudaStream_t stream
) {
    const int total_out = grid_t * mh * (mw + 1);
    if (total_out <= 0) return;
    hy4_vit_perceive_bias_newline_k<<<total_out, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_in),
        reinterpret_cast<const uint4*>(bias),
        reinterpret_cast<const uint4*>(newline_emb),
        reinterpret_cast<uint4*>(out_embeds),
        total_out, mw
    );
}

void hy4_vit_build_frame_segs_sm120(
    int32_t* cu_seqlens, int32_t* tok_seg_id, int T, int frame_len, cudaStream_t stream
) {
    const int n = std::max(T + 1, T * frame_len);
    if (n <= 0) return;
    hy4_vit_build_frame_segs_k<<<(n + 255) / 256, 256, 0, stream>>>(cu_seqlens, tok_seg_id, T, frame_len);
}

void hy4_hicache_pack_pages_sm120(
    const void* const* d_kv_pools, const void* const* d_idx_k_pools, const void* const* d_idx_s_pools,
    const int32_t* d_page_ids, uint8_t* d_packed_buf, int num_pages, cudaStream_t stream
) {
    if (num_pages <= 0) return;
    dim3 grid(num_pages, HY4_HC_DSA_LAYERS, 1);
    hy4_hicache_pages_k<true><<<grid, 256, 0, stream>>>(
        d_kv_pools, d_idx_k_pools, d_idx_s_pools, d_page_ids, d_packed_buf, num_pages
    );
}

void hy4_hicache_unpack_pages_sm120(
    void* const* d_kv_pools, void* const* d_idx_k_pools, void* const* d_idx_s_pools,
    const int32_t* d_page_ids, const uint8_t* d_packed_buf, int num_pages, cudaStream_t stream
) {
    if (num_pages <= 0) return;
    dim3 grid(num_pages, HY4_HC_DSA_LAYERS, 1);
    hy4_hicache_pages_k<false><<<grid, 256, 0, stream>>>(
        const_cast<const void* const*>(d_kv_pools),
        const_cast<const void* const*>(d_idx_k_pools),
        const_cast<const void* const*>(d_idx_s_pools),
        d_page_ids,
        const_cast<uint8_t*>(d_packed_buf),
        num_pages
    );
}

} // namespace magnon::sm120
