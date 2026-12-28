// Magnon SM89 Kernel Backend — Zero-Spill Core Primitives & Cached Exhaustively-Tuned cuBLASLt v2

#include "magnon/hal/kernel_registry.hpp"
#include "magnon/kernels/df11_sm89.hpp"
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace magnon::hal {

namespace {

template <bool GEMMA_PLUS_ONE>
__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int dim,
    float eps
) {
    const int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * dim;
    __nv_bfloat16* yr = y + static_cast<int64_t>(row) * dim;

    float sum_sq = 0.0f;
    const int vec_n = dim >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 v = xv[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
    }
    __shared__ float s_warp[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    int nwarps = blockDim.x >> 5;
    if (wid == 0) {
        total = (lane < nwarps) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_xor_sync(0xffffffff, total, off);
        }
        if (lane == 0) s_warp[0] = rsqrtf(total / float(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint4* wv = reinterpret_cast<const uint4*>(w);
    uint4* yv = reinterpret_cast<uint4*>(yr);
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 vx = xv[i];
        uint4 vw = wv[i];
        uint4 vo;
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&vx);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(px[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            if constexpr (GEMMA_PLUS_ONE) {
                fw.x += 1.0f;
                fw.y += 1.0f;
            }
            po[j] = __floats2bfloat162_rn(fx.x * inv_rms * fw.x, fx.y * inv_rms * fw.y);
        }
        yv[i] = vo;
    }
}

// Fast exact FP32-accumulated linear kernel for small N (e.g. N=1 shared_gate, N=4 HC block_inject)
__global__ void small_n_linear_bf16_k(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    const __nv_bfloat16* __restrict__ w, // [N, K]
    __nv_bfloat16* __restrict__ y,       // [M, N]
    int M, int N, int K
) {
    int m = blockIdx.x;
    int n = blockIdx.y;
    if (m >= M || n >= N) return;
    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K;
    const __nv_bfloat16* wn = w + static_cast<int64_t>(n) * K;
    float acc = 0.0f;
    int vec_n = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xm);
    const uint4* wv = reinterpret_cast<const uint4*>(wn);
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 vx = xv[i], vw = wv[i];
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&vx);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(px[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            acc += fx.x * fw.x + fx.y * fw.y;
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float sw[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) y[static_cast<int64_t>(m) * N + n] = __float2bfloat16_rn(tot);
    }
}

// ============================================================================
// Cached SM89 Exhaustively-Tuned cuBLASLt BF16 (FP32-acc) Plans (sm89_bf16_lt_v2)
// Eliminates per-call descriptor/heuristic overhead + removes splitKreduce launches!
// ============================================================================
struct PlanKey {
    int64_t M, N, K;
    bool operator==(const PlanKey& o) const { return M == o.M && N == o.N && K == o.K; }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const {
        return std::hash<int64_t>()((k.M << 34) ^ (k.N << 14) ^ k.K);
    }
};

struct CachedPlan {
    bool has_algo = false;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct LtCandidate {
    int id, tile, stages, splitk, swiz;
    uint32_t red;
};

struct LtPlanCache {
    cublasLtMatmulDesc_t desc_tn_f32 = nullptr;
    std::unordered_map<PlanKey, CachedPlan, PlanKeyHash> map;
    std::mutex mu;

    void ensure_desc() {
        if (!desc_tn_f32) {
            cublasLtMatmulDescCreate(&desc_tn_f32, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc_tn_f32, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc_tn_f32, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        }
    }

    static bool try_algo(
        cublasLtHandle_t handle,
        cublasLtMatmulDesc_t desc,
        const CachedPlan& base,
        const LtCandidate& c,
        size_t ws_bytes,
        cublasLtMatmulAlgo_t& out_algo
    ) {
        if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                   CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                   c.id, &out_algo) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &c.tile, sizeof(c.tile));
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &c.stages, sizeof(c.stages));
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &c.swiz, sizeof(c.swiz));
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &c.splitk, sizeof(c.splitk));
        cublasLtMatmulAlgoConfigSetAttribute(&out_algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &c.red, sizeof(c.red));
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(handle, desc, base.layA, base.layB, base.layC, base.layC,
                                    &out_algo, &chk) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        return (chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes);
    }

    const CachedPlan& get(cublasLtHandle_t handle, size_t ws_bytes, int64_t M, int64_t N, int64_t K) {
        PlanKey key{M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure_desc();
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }

        CachedPlan plan;
        // Row-major Y[M,N] = X[M,K] @ W[N,K]^T <=> Col-major Y^T[N,M] = W^T[K,N]^T @ X^T[K,M]
        cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_16BF, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_16BF, N, M, N);

        constexpr uint32_t R_NONE = CUBLASLT_REDUCTION_SCHEME_NONE;
        constexpr uint32_t R_COMP = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;

        std::vector<LtCandidate> cands;

        // 1. Small/Medium Decode M <= 128 (zero splitKreduce winners on SM89!)
        if (M <= 128) {
            if (M <= 8) {
                if (N == 12288 && K == 2048)      cands.push_back({21,  5, 19, 1, 0, R_NONE});
                else if (N == 12352 && K == 2048) cands.push_back({21, 11, 20, 1, 1, R_NONE});
                else if (N == 9216 && K == 2048)  cands.push_back({21, 11, 19, 1, 0, R_NONE});
                else if (N == 2048 && K == 4096)  cands.push_back({21, 15, 18, 1, 0, R_NONE});
                else if (N == 2048 && K == 512)   cands.push_back({ 6, 15, 18, 1, 0, R_NONE});
            } else if (M <= 32) {
                if (N == 12288 && K == 2048)      cands.push_back({21, 11, 19, 1, 0, R_NONE});
                else if (N == 12352 && K == 2048) cands.push_back({21, 11, 20, 1, 1, R_NONE});
                else if (N == 9216 && K == 2048)  cands.push_back({21, 11, 19, 1, 0, R_NONE});
                else if (N == 2048 && K == 4096)  cands.push_back({21, 15, 18, 1, 0, R_NONE});
                else if (N == 2048 && K == 512)   cands.push_back({21, 15, 12, 1, 0, R_NONE});
                else if (N == 6144 && K == 2048)  cands.push_back({ 6, 18, 16, 1, 1, R_NONE});
                else if (N == 2048 && K == 2048)  cands.push_back({21, 15, 25, 1, 0, R_NONE});
            } else {
                // M in 33..128 (B=6 M=48, B=8 M=64, B=10 M=80, B=16 M=128)
                if (N == 12288 && K == 2048)      cands.push_back({ 6, 15, 17, 1, 1, R_NONE});
                else if (N == 12352 && K == 2048) cands.push_back({21, 18, 16, 1, 1, R_NONE});
                else if (N == 1024 && K == 2048)  cands.push_back({21, 15, 12, 4, 1, R_COMP});
                else if (N == 9216 && K == 2048)  cands.push_back({21, 15, 25, 1, 0, R_NONE});
                else if (N == 2048 && K == 4096)  cands.push_back({21, 15, 18, 1, 0, R_NONE});
                else if (N == 2048 && K == 512)   cands.push_back({21, 15, 12, 1, 0, R_NONE});
                else if (N == 6144 && K == 2048)  cands.push_back({ 6, 18, 16, 1, 1, R_NONE});
                else if (N == 4096 && K == 2048)  cands.push_back({21, 15, 12, 1, 0, R_NONE});
                else if (N == 2048 && K == 2048)  cands.push_back({21, 15, 25, 1, 0, R_NONE});
                else if (N == 256 && K == 2048)   cands.push_back({21, 15, 12, 8, 0, R_COMP});
                else if (N == 640 && K == 2048)   cands.push_back({21, 17, 12, 8, 0, R_COMP});
                else if (N == 256 && K == 8192)   cands.push_back({21, 15, 12, 16, 0, R_COMP});
                else if (N >= 100000 && K == 2048)cands.push_back({ 6, 15, 17, 1, 1, R_NONE});
            }
        }
        // 2a. B=24 bucket M in 129..208
        else if (M <= 208) {
            if (N == 12288 && K == 2048)          cands.push_back({21, 24,  9, 1, 0, R_NONE});
            else if (N == 12352 && K == 2048)     cands.push_back({21, 24,  9, 1, 1, R_NONE});
            else if (N == 9216 && K == 2048)      cands.push_back({ 6, 18, 15, 1, 1, R_NONE});
            else if (N == 2048 && K == 4096)      cands.push_back({ 6, 18, 16, 2, 0, R_COMP});
            else if (N == 1024 && K == 2048)      cands.push_back({21, 15, 18, 1, 0, R_NONE});
            else if (N == 2048 && K == 512)       cands.push_back({21, 15, 12, 1, 0, R_NONE});
            else if (N == 6144 && K == 2048)      cands.push_back({ 6, 20, 15, 1, 0, R_NONE});
            else if (N == 2048 && K == 2048)      cands.push_back({ 6, 18, 12, 1, 1, R_NONE});
            else if (N == 256 && K == 8192)       cands.push_back({ 6, 18, 12, 8, 0, R_COMP});
            else if (N == 640 && K == 2048)       cands.push_back({ 6, 17, 15, 4, 0, R_COMP});
            else if (N == 256 && K == 2048)       cands.push_back({21, 15, 12, 4, 0, R_COMP});
            else if (N >= 100000 && K == 2048)    cands.push_back({ 6, 18, 16, 1, 1, R_NONE});
        }
        // 2b. B=32 bucket M in 209..512
        else if (M <= 512) {
            if (N == 12288 && K == 2048)          cands.push_back({21, 24,  9, 1, 0, R_NONE});
            else if (N == 12352 && K == 2048)     cands.push_back({21, 24,  9, 1, 0, R_NONE});
            else if (N == 9216 && K == 2048)      cands.push_back({21, 24,  9, 1, 1, R_NONE});
            else if (N == 2048 && K == 4096)      cands.push_back({ 5, 20,  7, 4, 1, R_COMP});
            else if (N == 1024 && K == 2048)      cands.push_back({21, 15, 18, 1, 1, R_NONE});
            else if (N == 2048 && K == 512)       cands.push_back({21, 15, 12, 1, 0, R_NONE});
            else if (N == 6144 && K == 2048)      cands.push_back({21, 20, 12, 1, 0, R_NONE});
            else if (N == 2048 && K == 2048)      cands.push_back({ 6, 18, 16, 1, 0, R_NONE});
            else if (N == 256 && K == 8192)       cands.push_back({ 6, 18, 12, 8, 1, R_COMP});
            else if (N == 640 && K == 2048)       cands.push_back({21, 15, 18, 1, 0, R_NONE});
            else if (N == 256 && K == 2048)       cands.push_back({21, 15, 25, 4, 0, R_COMP});
            else if (N >= 100000 && K == 2048) {
                cands.push_back({21, 20, 12, 1, 0, R_NONE});
                cands.push_back({ 6, 20, 15, 1, 1, R_NONE});
            }
        }
        // 3. Large Prefill M > 512 (4K/8K chunks -> 91-95% TC)
        else {
            if (N == 256 && K == 8192) {
                if (M <= 1536) {
                    cands.push_back({ 6, 20, 15, 8, 0, R_COMP});
                    cands.push_back({ 5, 20,  7, 8, 0, R_COMP});
                    cands.push_back({ 5, 20,  0, 8, 0, R_COMP});
                } else if (M <= 2560) {
                    cands.push_back({ 6, 20, 15, 4, 0, R_COMP});
                    cands.push_back({ 5, 20,  7, 4, 0, R_COMP});
                    cands.push_back({ 5, 20,  0, 4, 0, R_COMP});
                } else if (M >= 6144) {
                    cands.push_back({ 5, 20,  0, 2, 0, R_COMP});
                    cands.push_back({ 6, 20, 15, 2, 1, R_COMP});
                } else {
                    cands.push_back({ 6, 20, 15, 2, 1, R_COMP});
                    cands.push_back({ 5, 20,  0, 2, 0, R_COMP});
                }
            } else if (N == 12352 && K == 2048) {
                cands.push_back({ 6, 24,  9, 1, 0, R_NONE});
            } else if (N == 640 && K == 2048) {
                cands.push_back({ 5, 20,  0, 2, 0, R_COMP});
                cands.push_back({21, 20, 11, 1, 0, R_NONE});
            } else if (N == 256 && K == 2048) {
                cands.push_back({ 6, 20, 15, 1, 0, R_NONE});
            } else if (N == 2048 && K == 512) {
                cands.push_back({ 6, 24,  9, 1, 1, R_NONE});
                cands.push_back({21, 23,  9, 1, 0, R_NONE});
            } else {
                const int64_t ctas_256x128 = ((N + 255) / 256) * ((M + 127) / 128);
                if (ctas_256x128 >= 72) {
                    cands.push_back({21, 24, 9, 1, 0, R_NONE});
                    cands.push_back({21, 23, 9, 1, 0, R_NONE});
                    cands.push_back({ 6, 24, 9, 1, 1, R_NONE});
                }
            }
        }

        for (const auto& c : cands) {
            if (try_algo(handle, desc_tn_f32, plan, c, ws_bytes, plan.algo)) {
                plan.has_algo = true;
                break;
            }
        }

        // Fallback: query cuBLASLt heuristic ONCE and cache it (forbid lossy R_OUT & atomic R_INPL!)
        if (!plan.has_algo) {
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)
            );
            uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask)
            );
            cublasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            cublasLtMatmulAlgoGetHeuristic(
                handle, desc_tn_f32, plan.layA, plan.layB, plan.layC, plan.layC,
                pref, 1, &heur, &returned
            );
            cublasLtMatmulPreferenceDestroy(pref);
            if (returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
                plan.algo = heur.algo;
                plan.has_algo = true;
            }
        }

        std::lock_guard<std::mutex> lk(mu);
        auto [it, inserted] = map.emplace(key, plan);
        if (!inserted) {
            cublasLtMatrixLayoutDestroy(plan.layA);
            cublasLtMatrixLayoutDestroy(plan.layB);
            cublasLtMatrixLayoutDestroy(plan.layC);
        }
        return it->second;
    }

    ~LtPlanCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
        if (desc_tn_f32) cublasLtMatmulDescDestroy(desc_tn_f32);
    }
};

static LtPlanCache g_lt_cache;

void run_cublaslt_bf16_tn(
    cublasLtHandle_t handle,
    void* workspace,
    size_t ws_bytes,
    const void* x_bf16, // [M, K] row-major
    const void* w_bf16, // [N, K] row-major
    void* y_bf16,       // [M, N] row-major
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (N <= 8 && (K & 7) == 0) {
        dim3 grid(M, N);
        small_n_linear_bf16_k<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(w_bf16),
            reinterpret_cast<__nv_bfloat16*>(y_bf16),
            M, N, K
        );
        return;
    }

    const CachedPlan& plan = g_lt_cache.get(handle, ws_bytes, M, N, K);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        handle, g_lt_cache.desc_tn_f32,
        &alpha,
        w_bf16, plan.layA,
        x_bf16, plan.layB,
        &beta,
        y_bf16, plan.layC,
        y_bf16, plan.layC,
        plan.has_algo ? &plan.algo : nullptr,
        workspace, ws_bytes,
        stream
    );

    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
            "cublasLtMatmul BF16 failed (status=%d, M=%d, N=%d, K=%d)",
            static_cast<int>(st), M, N, K);
        throw std::runtime_error(buf);
    }
}

class Sm89Backend final : public KernelBackend {
public:
    ArchId arch() const override { return ArchId::CUDA_SM89; }
    const char* name() const override { return "cuda_sm89"; }

    void linear_bf16(
        const void* x_bf16,
        const ir::LinearWeight& w,
        void* y_bf16,
        int M,
        StreamPool& streams,
        cudaStream_t stream
    ) override {
        static const bool no_df11 = (std::getenv("MAGNON_NO_DF11") != nullptr && std::atoi(std::getenv("MAGNON_NO_DF11")) != 0);
        static const int w8a16_max_m = []() {
            if (const char* e = std::getenv("MAGNON_W8A16_MAX_M")) return std::atoi(e);
            const char* u = std::getenv("MAGNON_UNIFIED_FP8_DENSE");
            const bool unified = (u == nullptr) ? true : (std::atoi(u) != 0);
            return unified ? 127 : 8;
        }();
        const bool must_avoid_raw = !w.raw_bf16.valid();
        if (M > 0 && (M <= w8a16_max_m || (must_avoid_raw && w.df11_lut12 == nullptr)) && w.w8a16_fp8 != nullptr) {
            const auto* fw = reinterpret_cast<const magnon::sm89::W8A16Fp8Weight*>(w.w8a16_fp8);
            if (fw->ready) {
                const bool use_m8_sk = (M <= 8 && streams.df11_sk_cnt(stream) != nullptr);
                magnon::sm89::w8a16_fp8_gemm_sm89(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                    *fw,
                    reinterpret_cast<__nv_bfloat16*>(y_bf16),
                    use_m8_sk ? static_cast<void*>(streams.df11_sk_buf(stream)) : streams.cublaslt_workspace,
                    use_m8_sk ? StreamPool::DF11_SK_BUF_BYTES : streams.cublaslt_ws_bytes,
                    M, stream,
                    use_m8_sk ? streams.df11_sk_cnt(stream) : nullptr
                );
                return;
            }
        }
        static const int df11_max_m = []() {
            const char* e = std::getenv("MAGNON_DF11_MAX_M");
            return e ? std::atoi(e) : 96;
        }();
        if ((!no_df11 || must_avoid_raw) && M > 0 && (M <= df11_max_m || must_avoid_raw) && w.df11_lut12 != nullptr) {
            const auto* dw = reinterpret_cast<const magnon::sm89::Df11Lut12Weight*>(w.df11_lut12);
            // Cold-DRAM proven winner dispatch: DF11-EXPREL vs exhaustively-tuned LtPlanCache
            const bool use_df11 = dw->ready && (
                must_avoid_raw ||
                (M <= 64) ||
                (M <= 96 && (dw->N >= 4096 || dw->K <= 512 || (dw->N == 256 && dw->K == 2048))) ||
                (M <= 256 && dw->N >= 4096)
            );
            if (use_df11) {
                const bool use_m8_sk = (M <= 8 && streams.df11_sk_cnt(stream) != nullptr);
                magnon::sm89::df11_lut12_gemm_sm89(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                    *dw,
                    reinterpret_cast<__nv_bfloat16*>(y_bf16),
                    use_m8_sk ? static_cast<void*>(streams.df11_sk_buf(stream)) : streams.cublaslt_workspace,
                    use_m8_sk ? StreamPool::DF11_SK_BUF_BYTES : streams.cublaslt_ws_bytes,
                    M, stream, false,
                    use_m8_sk ? streams.df11_sk_cnt(stream) : nullptr
                );
                return;
            }
        }
        if (!w.raw_bf16.valid()) {
            std::fprintf(stderr, "[magnon] FATAL: linear_bf16 called with freed raw_bf16 and no packed weight (M=%d, N=%lld, K=%lld)\n",
                         M, (long long)w.out_features, (long long)w.in_features);
            std::abort();
        }
        run_cublaslt_bf16_tn(
            streams.cublaslt, streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
            x_bf16, w.raw_bf16.ptr, y_bf16,
            M, static_cast<int>(w.out_features), static_cast<int>(w.in_features),
            stream
        );
    }

    void rmsnorm_bf16(
        const void* x_bf16,
        const void* w_bf16,
        void* y_bf16,
        int rows,
        int dim,
        float eps,
        bool gemma_plus_one,
        cudaStream_t stream
    ) override {
        int threads = (dim >= 2048) ? 256 : 128;
        if (gemma_plus_one) {
            rmsnorm_bf16_kernel<true><<<rows, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __nv_bfloat16*>(w_bf16),
                reinterpret_cast<__nv_bfloat16*>(y_bf16),
                dim, eps
            );
        } else {
            rmsnorm_bf16_kernel<false><<<rows, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __nv_bfloat16*>(w_bf16),
                reinterpret_cast<__nv_bfloat16*>(y_bf16),
                dim, eps
            );
        }
    }
};

} // namespace

#ifdef MAGNON_HAS_SM120
KernelBackend* create_sm120_kernel_backend();
#endif

KernelBackend* create_kernel_backend(const DeviceCaps& caps) {
#ifdef MAGNON_HAS_SM120
    if (caps.arch == ArchId::CUDA_SM120) {
        return create_sm120_kernel_backend();
    }
#endif
    (void)caps;
    return new Sm89Backend();
}

} // namespace magnon::hal
