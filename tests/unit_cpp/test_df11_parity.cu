// Exact Parity & Side-by-Side Bandwidth Test: Magnon SM89 DF11-EXPREL vs cuBLASLt BF16
#include "magnon/kernels/df11_sm89.hpp"
#include "magnon/kernels/hc_sm89.hpp"
#include "magnon/hal/device.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void ref_cublaslt_bf16(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int M, int N, int K
) {
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayout_t layA, layB, layC;
    cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, N, M, N);
    float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmul(lt, desc, &alpha, w, layA, x, layB, &beta, y, layC, y, layC, nullptr, ws, ws_bytes, 0);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
}

int main() {
    cublasLtHandle_t lt;
    cublasLtCreate(&lt);
    void* ws = nullptr;
    size_t ws_bytes = 32ULL * 1024 * 1024;
    cudaMalloc(&ws, ws_bytes);

    struct Case { int M, N, K; };
    std::vector<Case> cases = {
        {1, 12352, 2048}, {8, 12352, 2048}, {80, 12352, 2048}, {192, 12352, 2048}, {256, 12352, 2048},
        {8, 9216, 2048},  {80, 9216, 2048}, {192, 9216, 2048}, {256, 9216, 2048},
        {8, 2048, 4096},  {80, 2048, 4096}, {192, 2048, 4096}, {256, 2048, 4096},
        {8, 1024, 2048},  {80, 1024, 2048}, {256, 1024, 2048},
        {8, 2048, 512},   {80, 2048, 512},  {256, 2048, 512},
        {8, 640, 2048},   {80, 640, 2048},  {256, 640, 2048},
        {8, 256, 2048},   {80, 256, 2048},  {256, 256, 2048},
        {8, 256, 8192},   {80, 256, 8192},  {192, 256, 8192},  {256, 256, 8192},
    };

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.03f);

    int max_N = 12352, max_K = 8192, max_M = 256;
    __nv_bfloat16 *dX = nullptr, *dW = nullptr, *dY_ref = nullptr, *dY_df = nullptr;
    uint8_t *dTiles = nullptr, *dEb = nullptr;
    cudaMalloc(&dX, (size_t)max_M * max_K * 2);
    cudaMalloc(&dW, (size_t)max_N * max_K * 2);
    cudaMalloc(&dY_ref, (size_t)max_M * max_N * 2);
    cudaMalloc(&dY_df, (size_t)max_M * max_N * 2);
    cudaMalloc(&dTiles, magnon::sm89::df11_lut12_tile_bytes(max_N, max_K));
    cudaMalloc(&dEb,    magnon::sm89::df11_lut12_ebase_bytes(max_N, max_K));

    // L2 flush buffer (128 MB) for realistic cold-DRAM timing!
    uint8_t* dFlush = nullptr;
    cudaMalloc(&dFlush, 128ULL * 1024 * 1024);

    int fails = 0;
    for (auto c : cases) {
        std::vector<__nv_bfloat16> hX((size_t)c.M * c.K);
        std::vector<__nv_bfloat16> hW((size_t)c.N * c.K);
        for (auto& v : hX) v = __float2bfloat16_rn(nd(rng));
        for (auto& v : hW) v = __float2bfloat16_rn(nd(rng));
        cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice);

        magnon::sm89::Df11Lut12Weight dw{};
        magnon::sm89::df11_lut12_pack_sm89(dW, dw, dTiles, dEb, c.N, c.K, 0);

        ref_cublaslt_bf16(lt, ws, ws_bytes, dX, dW, dY_ref, c.M, c.N, c.K);
        magnon::sm89::df11_lut12_gemm_sm89(dX, dw, dY_df, ws, ws_bytes, c.M, 0, false);
        cudaDeviceSynchronize();

        std::vector<__nv_bfloat16> hRef((size_t)c.M * c.N), hDf((size_t)c.M * c.N);
        cudaMemcpy(hRef.data(), dY_ref, hRef.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hDf.data(),  dY_df,  hDf.size() * 2,  cudaMemcpyDeviceToHost);

        float max_abs = 0.0f;
        int bad = 0;
        for (size_t i = 0; i < hRef.size(); ++i) {
            float a = __bfloat162float(hRef[i]), b = __bfloat162float(hDf[i]);
            float diff = std::fabs(a - b);
            if (diff > max_abs) max_abs = diff;
            if (diff > 0.01f && diff / (std::fabs(a) + 1e-3f) > 0.01f) ++bad;
        }
        if (bad > 0 || !dw.ready) {
            std::printf("[FAIL] M=%3d N=%5d K=%4d | max_abs=%.6f bad=%d\n", c.M, c.N, c.K, max_abs, bad);
            ++fails;
            continue;
        }

        // Cold-DRAM side-by-side timing (flush 128MB L2 between iterations!)
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        float tot_df = 0.0f, tot_lt = 0.0f;
        const int ITERS = 10;
        for (int i = 0; i < ITERS; ++i) {
            cudaMemsetAsync(dFlush, i, 128ULL * 1024 * 1024, 0);
            cudaEventRecord(e0, 0);
            magnon::sm89::df11_lut12_gemm_sm89(dX, dw, dY_df, ws, ws_bytes, c.M, 0, false);
            cudaEventRecord(e1, 0);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            tot_df += ms * 1000.0f;

            cudaMemsetAsync(dFlush, i + 17, 128ULL * 1024 * 1024, 0);
            cudaEventRecord(e0, 0);
            ref_cublaslt_bf16(lt, ws, ws_bytes, dX, dW, dY_ref, c.M, c.N, c.K);
            cudaEventRecord(e1, 0);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1);
            tot_lt += ms * 1000.0f;
        }
        double us_df = tot_df / ITERS, us_lt = tot_lt / ITERS;
        double eff_gbps = ((double)c.N * c.K * 2.0 / 1e9) / (us_df / 1e6);
        std::printf("[PASS] M=%3d N=%5d K=%4d | max=%.5f | DF11=%5.1fus vs LT=%5.1fus (%+.1f%%) | eff=%.0f GB/s\n",
                    c.M, c.N, c.K, max_abs, us_df, us_lt, (us_lt / us_df - 1.0) * 100.0, eff_gbps);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    // Test fused HC mix_up [8192, 256]
    for (int M : {1, 8, 80, 192, 256}) {
        std::vector<__nv_bfloat16> hH(M * 256), hXn(M * 8192), hWu(8192 * 256);
        for (auto& v : hH)  v = __float2bfloat16_rn(nd(rng));
        for (auto& v : hXn) v = __float2bfloat16_rn(nd(rng));
        for (auto& v : hWu) v = __float2bfloat16_rn(nd(rng));
        __nv_bfloat16 *dH, *dXn, *dOdf;
        cudaMalloc(&dH, M * 256 * 2); cudaMalloc(&dXn, M * 8192 * 2); cudaMalloc(&dOdf, M * 2048 * 2);
        cudaMemcpy(dH, hH.data(), M * 256 * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dXn, hXn.data(), M * 8192 * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dW, hWu.data(), 8192 * 256 * 2, cudaMemcpyHostToDevice);

        magnon::sm89::Df11Lut12Weight dw{};
        magnon::sm89::df11_lut12_pack_sm89(dW, dw, dTiles, dEb, 8192, 256, 0);
        ref_cublaslt_bf16(lt, ws, ws_bytes, dH, dW, dY_ref, M, 8192, 256);
        magnon::sm89::df11_lut12_hc_mix_up_fuse_sm89(dH, dw, dXn, dOdf, M, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hG(M * 8192), hOdf(M * 2048);
        cudaMemcpy(hG.data(), dY_ref, M * 8192 * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hOdf.data(), dOdf, M * 2048 * 2, cudaMemcpyDeviceToHost);

        float max_abs = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < 2048; ++j) {
                float acc = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    float g = __bfloat162float(hG[m * 8192 + c * 2048 + j]);
                    float x = __bfloat162float(hXn[m * 8192 + c * 2048 + j]);
                    acc += (1.0f / (1.0f + std::exp(-g))) * x;
                }
                float ref_v = __bfloat162float(__float2bfloat16_rn(acc * 0.25f));
                float df_v  = __bfloat162float(hOdf[m * 2048 + j]);
                max_abs = std::max(max_abs, std::fabs(ref_v - df_v));
            }
        }
        std::printf("[HC_UP %s] M=%3d | max_abs=%.6f\n", (max_abs < 0.005f ? "PASS" : "FAIL"), M, max_abs);
        if (max_abs >= 0.005f) ++fails;
        cudaFree(dH); cudaFree(dXn); cudaFree(dOdf);
    }

    cudaFree(dFlush); cudaFree(dX); cudaFree(dW); cudaFree(dY_ref); cudaFree(dY_df);
    cudaFree(dTiles); cudaFree(dEb); cudaFree(ws); cublasLtDestroy(lt);
    std::printf("TOTAL FAILS: %d\n", fails);
    return fails ? 1 : 0;
}
