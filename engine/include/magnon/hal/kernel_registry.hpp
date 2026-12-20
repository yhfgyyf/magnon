#pragma once
// Magnon HAL — Architecture-Dispatched Kernel Registry
// Decouples Model IR / Runtime from GPU architecture (SM89, SM120, future GPUs/NPUs).

#include "magnon/hal/device.hpp"
#include "magnon/ir/tensor.hpp"
#include <cuda_runtime.h>
#include <cublasLt.h>

namespace magnon::hal {

struct StreamPool {
    static constexpr int NUM_COPY_STREAMS = 2;
    cudaStream_t compute_main = nullptr;
    cudaStream_t compute_aux  = nullptr; // shared expert / indexer overlap
    cudaStream_t ple_prefetch = nullptr; // Layer-0 async PLE gather overlap
    cudaStream_t h2d_copy[NUM_COPY_STREAMS] = {nullptr, nullptr};
    cublasLtHandle_t cublaslt = nullptr;
    void* cublaslt_workspace  = nullptr;
    size_t cublaslt_ws_bytes  = 64ULL * 1024 * 1024;
    float*    df11_sk_buf_main = nullptr;
    float*    df11_sk_buf_aux  = nullptr;
    uint32_t* df11_sk_cnt_main = nullptr;
    uint32_t* df11_sk_cnt_aux  = nullptr;
    static constexpr size_t DF11_SK_BUF_BYTES = 4ULL * 1024 * 1024;
    static constexpr size_t DF11_SK_CNT_ELEMS = 4096;

    float* df11_sk_buf(cudaStream_t s) const {
        return (s == compute_aux) ? df11_sk_buf_aux : df11_sk_buf_main;
    }
    uint32_t* df11_sk_cnt(cudaStream_t s) const {
        return (s == compute_aux) ? df11_sk_cnt_aux : df11_sk_cnt_main;
    }

    void init() {
        int least_prio = 0, greatest_prio = 0;
        cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
        MAGNON_CUDA_CHECK(cudaStreamCreateWithPriority(&compute_main, cudaStreamNonBlocking, greatest_prio));
        MAGNON_CUDA_CHECK(cudaStreamCreateWithPriority(&compute_aux,  cudaStreamNonBlocking, greatest_prio));
        MAGNON_CUDA_CHECK(cudaStreamCreateWithPriority(&ple_prefetch, cudaStreamNonBlocking, least_prio));
        for (int i = 0; i < NUM_COPY_STREAMS; ++i) {
            MAGNON_CUDA_CHECK(cudaStreamCreateWithFlags(&h2d_copy[i], cudaStreamNonBlocking));
        }
        if (cublasLtCreate(&cublaslt) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasLtCreate failed");
        }
        MAGNON_CUDA_CHECK(cudaMalloc(&cublaslt_workspace, cublaslt_ws_bytes));
        MAGNON_CUDA_CHECK(cudaMalloc(&df11_sk_buf_main, DF11_SK_BUF_BYTES));
        MAGNON_CUDA_CHECK(cudaMalloc(&df11_sk_buf_aux,  DF11_SK_BUF_BYTES));
        MAGNON_CUDA_CHECK(cudaMalloc(&df11_sk_cnt_main, DF11_SK_CNT_ELEMS * sizeof(uint32_t)));
        MAGNON_CUDA_CHECK(cudaMalloc(&df11_sk_cnt_aux,  DF11_SK_CNT_ELEMS * sizeof(uint32_t)));
        MAGNON_CUDA_CHECK(cudaMemset(df11_sk_cnt_main, 0, DF11_SK_CNT_ELEMS * sizeof(uint32_t)));
        MAGNON_CUDA_CHECK(cudaMemset(df11_sk_cnt_aux,  0, DF11_SK_CNT_ELEMS * sizeof(uint32_t)));
    }

    void destroy() {
        if (df11_sk_cnt_aux)  { cudaFree(df11_sk_cnt_aux);  df11_sk_cnt_aux  = nullptr; }
        if (df11_sk_cnt_main) { cudaFree(df11_sk_cnt_main); df11_sk_cnt_main = nullptr; }
        if (df11_sk_buf_aux)  { cudaFree(df11_sk_buf_aux);  df11_sk_buf_aux  = nullptr; }
        if (df11_sk_buf_main) { cudaFree(df11_sk_buf_main); df11_sk_buf_main = nullptr; }
        if (cublaslt_workspace) { cudaFree(cublaslt_workspace); cublaslt_workspace = nullptr; }
        if (cublaslt) { cublasLtDestroy(cublaslt); cublaslt = nullptr; }
        for (int i = 0; i < NUM_COPY_STREAMS; ++i) {
            if (h2d_copy[i]) { cudaStreamDestroy(h2d_copy[i]); h2d_copy[i] = nullptr; }
        }
        if (ple_prefetch) { cudaStreamDestroy(ple_prefetch); ple_prefetch = nullptr; }
        if (compute_aux)  { cudaStreamDestroy(compute_aux);  compute_aux = nullptr; }
        if (compute_main) { cudaStreamDestroy(compute_main); compute_main = nullptr; }
    }
};

// Abstract architecture kernel table (implemented by sm89, sm120, future backends)
struct KernelBackend {
    virtual ~KernelBackend() = default;
    virtual ArchId arch() const = 0;
    virtual const char* name() const = 0;

    // Dense BF16 / DF11 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T
    virtual void linear_bf16(
        const void* x_bf16,
        const ir::LinearWeight& w,
        void* y_bf16,
        int M,
        StreamPool& streams,
        cudaStream_t stream
    ) = 0;

    // Fused RMSNorm (standard or Gemma 1+w)
    virtual void rmsnorm_bf16(
        const void* x_bf16,
        const void* w_bf16,
        void* y_bf16,
        int rows,
        int dim,
        float eps,
        bool gemma_plus_one,
        cudaStream_t stream
    ) = 0;
};

// Factory returning optimal backend for detected device
KernelBackend* create_kernel_backend(const DeviceCaps& caps);

} // namespace magnon::hal
