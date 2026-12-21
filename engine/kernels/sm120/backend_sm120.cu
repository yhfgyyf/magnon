// Magnon SM120 (Blackwell RTX PRO 6000 / RTX 5090) Kernel Backend
// Implements KernelBackend with SM120-tuned cuBLASLt BF16 (FP32-acc) + zero-spill RMSNorm.

#include "magnon/hal/kernel_registry.hpp"
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace magnon::hal {

namespace {

template <bool GEMMA_PLUS_ONE>
__global__ void sm120_rmsnorm_bf16_kernel(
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
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    __shared__ float s_warp[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, off);
        }
        if (lane == 0) s_warp[0] = rsqrtf(tot / float(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint4* wv = w ? reinterpret_cast<const uint4*>(w) : nullptr;
    uint4* yv = reinterpret_cast<uint4*>(yr);
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
        uint4 vx = xv[i];
        uint4 vo;
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&vx);
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
        if (wv) {
            uint4 vw = wv[i];
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&vw);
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
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __bfloat1622float2(px[j]);
                po[j] = __floats2bfloat162_rn(fx.x * inv_rms, fx.y * inv_rms);
            }
        }
        yv[i] = vo;
    }
}

struct Sm120LtKey {
    int64_t M, N, K;
    bool operator==(const Sm120LtKey& o) const { return M == o.M && N == o.N && K == o.K; }
};
struct Sm120LtKeyHash {
    size_t operator()(const Sm120LtKey& k) const {
        return std::hash<int64_t>()((k.M << 34) ^ (k.N << 14) ^ k.K);
    }
};
struct Sm120LtPlan {
    bool has_algo = false;
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct Sm120Bf16PlanCache {
    cublasLtMatmulDesc_t desc_tn_f32 = nullptr;
    std::unordered_map<Sm120LtKey, Sm120LtPlan, Sm120LtKeyHash> map;
    std::mutex mu;

    void ensure_desc() {
        if (!desc_tn_f32) {
            cublasLtMatmulDescCreate(&desc_tn_f32, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc_tn_f32, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(desc_tn_f32, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        }
    }

    const Sm120LtPlan& get(cublasLtHandle_t handle, size_t ws_bytes, int64_t M, int64_t N, int64_t K) {
        Sm120LtKey key{M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure_desc();
            auto it = map.find(key);
            if (it != map.end()) return it->second;
        }
        Sm120LtPlan plan{};
        cublasLtMatrixLayoutCreate(&plan.layA, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&plan.layB, CUDA_R_16BF, K, M, K);
        cublasLtMatrixLayoutCreate(&plan.layC, CUDA_R_16BF, N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int ret = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc_tn_f32, plan.layA, plan.layB, plan.layC, plan.layC, pref, 1, &heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
            plan.algo = heur.algo;
            plan.has_algo = true;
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

    ~Sm120Bf16PlanCache() {
        for (auto& kv : map) {
            if (kv.second.layA) cublasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) cublasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) cublasLtMatrixLayoutDestroy(kv.second.layC);
        }
        if (desc_tn_f32) cublasLtMatmulDescDestroy(desc_tn_f32);
    }
};

static Sm120Bf16PlanCache g_sm120_bf16_cache;

class Sm120Backend final : public KernelBackend {
public:
    ArchId arch() const override { return ArchId::CUDA_SM120; }
    const char* name() const override { return "cuda_sm120"; }

    void linear_bf16(
        const void* x_bf16,
        const ir::LinearWeight& w,
        void* y_bf16,
        int M,
        StreamPool& streams,
        cudaStream_t stream
    ) override {
        if (M <= 0 || w.out_features <= 0 || w.in_features <= 0) return;
        const int64_t N = w.out_features;
        const int64_t K = w.in_features;
        const Sm120LtPlan& plan = g_sm120_bf16_cache.get(streams.cublaslt, streams.cublaslt_ws_bytes, M, N, K);
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(
            streams.cublaslt, g_sm120_bf16_cache.desc_tn_f32,
            &alpha,
            w.raw_bf16.ptr, plan.layA,
            x_bf16, plan.layB,
            &beta,
            y_bf16, plan.layC,
            y_bf16, plan.layC,
            plan.has_algo ? &plan.algo : nullptr,
            streams.cublaslt_workspace, streams.cublaslt_ws_bytes,
            stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "SM120 cublasLtMatmul BF16 failed (status=%d, M=%d, N=%lld, K=%lld)",
                          (int)st, M, (long long)N, (long long)K);
            throw std::runtime_error(buf);
        }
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
        if (rows <= 0 || dim <= 0) return;
        const int threads = (dim >= 4096) ? 512 : ((dim >= 2048) ? 256 : 128);
        if (gemma_plus_one) {
            sm120_rmsnorm_bf16_kernel<true><<<rows, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __nv_bfloat16*>(w_bf16),
                reinterpret_cast<__nv_bfloat16*>(y_bf16),
                dim, eps
            );
        } else {
            sm120_rmsnorm_bf16_kernel<false><<<rows, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __nv_bfloat16*>(w_bf16),
                reinterpret_cast<__nv_bfloat16*>(y_bf16),
                dim, eps
            );
        }
    }
};

} // namespace

KernelBackend* create_sm120_kernel_backend() {
    return new Sm120Backend();
}

} // namespace magnon::hal
