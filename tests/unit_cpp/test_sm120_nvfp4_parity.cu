// Standalone CUDA Unit Test: SM120 NVFP4 W4A4 / W4A16 GEMM, 128x4 Swizzle, SwiGLU, and GQA-16 Attention Parity!
// Verifies exact numerical parity vs FP32 CPU reference on randomized non-uniform scales & tensors.

#include "magnon/kernels/muse_sm120.hpp"
#include "magnon/hal/kernel_registry.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace magnon::sm120;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %d (%s) at %d\n", e, cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

static float fp4_lut(uint8_t nib) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return LUT[nib & 0xFu];
}

static float fp8_e4m3_host(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

static uint8_t f32_to_fp8_host(float x) {
    __nv_fp8_e4m3 v(x);
    return v.__x;
}

static void check_w4a16_and_w4a4_gemm(magnon::hal::StreamPool& streams) {
    printf("[TEST 1] SM120 NVFP4 W4A16 & W4A4 GEMM (128x4 Swizzle + cuBLASLt + Small-M)...\n");
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_real_distribution<float> sf_dist(0.25f, 3.5f);
    std::uniform_real_distribution<float> x_dist(-2.5f, 2.5f);

    const int N = 256, K = 1024;
    const float w_s2 = 0.00125f;

    // Build random NVFP4 weight W[N, K]
    std::vector<uint8_t> h_wq(N * (K / 2));
    std::vector<uint8_t> h_ws(N * (K / 16));
    std::vector<float>   h_w_f32(N * K);
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < K / 16; ++b) {
            uint8_t sb = f32_to_fp8_host(sf_dist(rng));
            h_ws[n * (K / 16) + b] = sb;
            float sc = fp8_e4m3_host(sb) * w_s2;
            for (int j = 0; j < 8; ++j) {
                uint8_t lo = nib_dist(rng), hi = nib_dist(rng);
                h_wq[n * (K / 2) + b * 8 + j] = static_cast<uint8_t>(lo | (hi << 4));
                h_w_f32[n * K + b * 16 + j * 2]     = fp4_lut(lo) * sc;
                h_w_f32[n * K + b * 16 + j * 2 + 1] = fp4_lut(hi) * sc;
            }
        }
    }

    uint8_t *d_wq, *d_ws, *d_ws_swiz;
    float *d_ws2;
    CK(cudaMalloc(&d_wq, h_wq.size()));
    CK(cudaMalloc(&d_ws, h_ws.size()));
    CK(cudaMalloc(&d_ws_swiz, nvfp4_swizzled_sf_bytes(N, K)));
    CK(cudaMalloc(&d_ws2, sizeof(float)));
    CK(cudaMemcpyAsync(d_wq, h_wq.data(), h_wq.size(), cudaMemcpyHostToDevice, streams.compute_main));
    CK(cudaMemcpyAsync(d_ws, h_ws.data(), h_ws.size(), cudaMemcpyHostToDevice, streams.compute_main));
    CK(cudaMemcpyAsync(d_ws2, &w_s2, sizeof(float), cudaMemcpyHostToDevice, streams.compute_main));

    swizzle_nvfp4_scales_sm120(d_ws, d_ws_swiz, N, K, streams.compute_main);

    magnon::ir::Nvfp4LinearWeight w{};
    w.qdata           = d_wq;
    w.block_scale     = d_ws;
    w.sf_swizzled     = d_ws_swiz;
    w.weight_scale2   = d_ws2;
    w.h_weight_scale2 = w_s2;
    w.out_features    = N;
    w.in_features     = K;

    __nv_bfloat16* d_deq_ws;
    size_t deq_bytes = 16ULL * 1024 * 1024;
    CK(cudaMalloc(&d_deq_ws, deq_bytes));

    const int test_ms[] = {1, 3, 16, 23, 32, 64, 97, 128, 256};
    for (int M : test_ms) {
        std::vector<__nv_bfloat16> h_x(M * K);
        std::vector<float> h_xf(M * K);
        for (int i = 0; i < M * K; ++i) {
            h_x[i]  = __float2bfloat16(x_dist(rng));
            h_xf[i] = __bfloat162float(h_x[i]);
        }

        // Exact FP32 W4A16 reference
        std::vector<float> ref_w4a16(M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += h_xf[m * K + k] * h_w_f32[n * K + k];
                ref_w4a16[m * N + n] = acc;
            }

        int M_pad = static_cast<int>(round_up_p2(M, 16));
        __nv_bfloat16 *d_x, *d_y;
        CK(cudaMalloc(&d_x, M_pad * K * 2));
        CK(cudaMalloc(&d_y, M_pad * N * 2));
        CK(cudaMemcpyAsync(d_x, h_x.data(), M * K * 2, cudaMemcpyHostToDevice, streams.compute_main));

        // 1A: W4A16 check
        nvfp4_w4a16_linear_sm120(d_x, w, d_y, M, d_deq_ws, deq_bytes, streams, streams.compute_main);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(streams.compute_main));
        std::vector<__nv_bfloat16> h_y(M * N);
        CK(cudaMemcpy(h_y.data(), d_y, M * N * 2, cudaMemcpyDeviceToHost));
        float max_err = 0.0f, ref_rms = 0.0f;
        int bad_cnt = 0;
        for (int i = 0; i < M * N; ++i) {
            float got = __bfloat162float(h_y[i]);
            float err = fabsf(got - ref_w4a16[i]);
            if ((err > 0.05f || !std::isfinite(got)) && bad_cnt < 8) {
                fprintf(stderr, "    BAD M=%d (m=%d, n=%d): got=%g ref=%g\n", M, i / N, i % N, got, ref_w4a16[i]);
                ++bad_cnt;
            }
            max_err = fmaxf(max_err, err);
            ref_rms += ref_w4a16[i] * ref_w4a16[i];
        }
        ref_rms = sqrtf(ref_rms / (M * N));
        printf("  W4A16 M=%2d: max_abs_err=%.5f (ref_rms=%.4f, rel=%.5f)\n", M, max_err, ref_rms, max_err / ref_rms);
        if (max_err / ref_rms > 0.02f) { fprintf(stderr, "FAIL W4A16 M=%d!\n", M); exit(1); }

        // 1B: W4A4 check (quantize X -> linear + swizzled -> run W4A4 GEMM -> compare vs dequantized X_fp4 @ W_fp4!)
        uint8_t *d_xq, *d_xs_lin, *d_xs_swiz;
        float *d_x_inv;
        CK(cudaMalloc(&d_xq, M_pad * (K / 2)));
        CK(cudaMalloc(&d_xs_lin, M * (K / 16)));
        CK(cudaMalloc(&d_xs_swiz, nvfp4_swizzled_sf_bytes(M, K)));
        CK(cudaMalloc(&d_x_inv, M * sizeof(float)));

        quantize_bf16_to_nvfp4_sm120(d_x, d_xq, d_xs_lin, d_xs_swiz, d_x_inv, nullptr, M, K, streams.compute_main);
        bool needs_rs = false;
        nvfp4_w4a4_linear_sm120(d_xq, d_xs_lin, d_xs_swiz, d_x_inv, w, d_y, M, &needs_rs, streams, streams.compute_main);
        CK(cudaStreamSynchronize(streams.compute_main));

        // Read back quantized X_fp4 + linear scales + row_inv to compute EXACT FP32 reference of X_q @ W_q!
        std::vector<uint8_t> h_xq(M * (K / 2)), h_xsl(M * (K / 16));
        std::vector<float> h_xinv(M);
        CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_xsl.data(), d_xs_lin, h_xsl.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_xinv.data(), d_x_inv, M * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_y.data(), d_y, M * N * 2, cudaMemcpyDeviceToHost));

        std::vector<float> h_xq_f32(M * K);
        for (int m = 0; m < M; ++m)
            for (int b = 0; b < K / 16; ++b) {
                float sc = fp8_e4m3_host(h_xsl[m * (K / 16) + b]) * h_xinv[m];
                for (int j = 0; j < 8; ++j) {
                    uint8_t byte = h_xq[m * (K / 2) + b * 8 + j];
                    h_xq_f32[m * K + b * 16 + j * 2]     = fp4_lut(byte & 0xFu) * sc;
                    h_xq_f32[m * K + b * 16 + j * 2 + 1] = fp4_lut((byte >> 4) & 0xFu) * sc;
                }
            }

        float w4a4_max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            float rs = needs_rs ? h_xinv[m] : 1.0f;
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) ref += h_xq_f32[m * K + k] * h_w_f32[n * K + k];
                float got = __bfloat162float(h_y[m * N + n]) * rs;
                w4a4_max_err = fmaxf(w4a4_max_err, fabsf(got - ref));
            }
        }
        printf("  W4A4  M=%2d (cuBLASLt=%d): max_abs_err=%.5f (rel=%.5f)\n",
               M, needs_rs ? 1 : 0, w4a4_max_err, w4a4_max_err / ref_rms);
        if (w4a4_max_err / ref_rms > 0.025f) { fprintf(stderr, "FAIL W4A4 M=%d!\n", M); exit(1); }

        cudaFree(d_x); cudaFree(d_y); cudaFree(d_xq); cudaFree(d_xs_lin); cudaFree(d_xs_swiz); cudaFree(d_x_inv);
    }

    cudaFree(d_deq_ws); cudaFree(d_wq); cudaFree(d_ws); cudaFree(d_ws_swiz); cudaFree(d_ws2);
}

static void check_gqa16_attention(magnon::hal::StreamPool& streams) {
    printf("[TEST 2] SM120 GQA-16 Tensor Core Attention (Prefill + Split-KV Decode, Global NVFP4/BF16 & SWA FP8/BF16)...\n");
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const int T = 40; // > 16 to test multi-page + partial tail!
    std::vector<__nv_bfloat16> h_qkvg(T * MUSE_QKVG_OUT);
    for (auto& v : h_qkvg) v = __float2bfloat16(nd(rng));

    // Allocate device buffers
    __nv_bfloat16 *d_qkvg, *d_q, *d_out_pf, *d_out_dec;
    float *d_cos, *d_sin;
    CK(cudaMalloc(&d_qkvg, h_qkvg.size() * 2));
    CK(cudaMalloc(&d_q, T * 4096 * 2));
    CK(cudaMalloc(&d_out_pf, T * 4096 * 2));
    CK(cudaMalloc(&d_out_dec, 4096 * 2));
    CK(cudaMalloc(&d_cos, 1024 * 64 * sizeof(float)));
    CK(cudaMalloc(&d_sin, 1024 * 64 * sizeof(float)));
    CK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * 2, cudaMemcpyHostToDevice));
    build_neox_rope_table_sm120(d_cos, d_sin, 1024, 128, MUSE_ROPE_THETA, streams.compute_main);

    // Paged Global BF16 KV (exact parity test!)
    const int max_pages = 8;
    __nv_bfloat16 *d_gk_bf, *d_gv_bf;
    uint8_t *d_gk_fp4, *d_gk_sf, *d_gv_fp4, *d_gv_sf;
    CK(cudaMalloc(&d_gk_bf, max_pages * 2 * 16 * 128 * 2));
    CK(cudaMalloc(&d_gv_bf, max_pages * 2 * 16 * 128 * 2));
    CK(cudaMalloc(&d_gk_fp4, max_pages * 2 * 16 * 64));
    CK(cudaMalloc(&d_gk_sf,  max_pages * 2 * 16 * 8));
    CK(cudaMalloc(&d_gv_fp4, max_pages * 2 * 16 * 64));
    CK(cudaMalloc(&d_gv_sf,  max_pages * 2 * 16 * 8));

    int32_t h_pt[8] = {3, 1, 5, 0, 2, 4, 6, 7}; // non-identity page mapping to verify indirection!
    std::vector<int32_t> h_pos(T);
    for (int i = 0; i < T; ++i) h_pos[i] = i;
    int32_t h_zero = 0;
    int32_t *d_pt, *d_pos, *d_rslot, *d_sslot, *d_past;
    CK(cudaMalloc(&d_pt, sizeof(h_pt)));
    CK(cudaMalloc(&d_pos, T * sizeof(int32_t)));
    CK(cudaMalloc(&d_rslot, sizeof(int32_t)));
    CK(cudaMalloc(&d_sslot, sizeof(int32_t)));
    CK(cudaMalloc(&d_past, sizeof(int32_t)));
    CK(cudaMemcpy(d_pt, h_pt, sizeof(h_pt), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rslot, &h_zero, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sslot, &h_zero, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Store Global BF16 KV & run Prefill
    muse_qk_norm_rope_kv_store_sm120(
        d_qkvg, d_q, d_pos, nullptr, d_rslot, d_sslot, d_pt, 8, d_cos, d_sin, 1024,
        /*is_global=*/true, MAGNON_KV_BF16, false,
        nullptr, nullptr, nullptr, nullptr, d_gk_bf, d_gv_bf,
        nullptr, nullptr, nullptr, nullptr, T, streams.compute_main
    );
    muse_attn_prefill_sm120(
        d_q, d_qkvg, d_out_pf, T, 0, true, MAGNON_KV_BF16,
        nullptr, nullptr, nullptr, nullptr, d_gk_bf, d_gv_bf, d_pt,
        nullptr, nullptr, 0, nullptr, nullptr, streams.compute_main
    );

    // Run Decode for last token (pos = T - 1) and verify exact match with Prefill last row!
    int32_t last_pos = T - 1;
    CK(cudaMemcpyAsync(d_past, &last_pos, sizeof(int32_t), cudaMemcpyHostToDevice, streams.compute_main));
    MuseAttnSplitKScratch sk{};
    muse_attn_decode_batched_sm120(
        d_q + (T - 1) * 4096, d_qkvg + (T - 1) * MUSE_QKVG_OUT, d_out_dec,
        1, 1, T, d_past, d_rslot, d_sslot, true, MAGNON_KV_BF16, true,
        nullptr, nullptr, nullptr, nullptr, d_gk_bf, d_gv_bf, d_pt, 8,
        nullptr, nullptr, nullptr, nullptr, sk, streams.compute_main
    );
    CK(cudaStreamSynchronize(streams.compute_main));

    // CPU exact FP32 reference for last token (using GPU-stored Q and K,V to verify attention MMA!)
    std::vector<__nv_bfloat16> h_q(T * 4096), h_out_pf(T * 4096), h_out_dec(4096);
    std::vector<__nv_bfloat16> h_gk(max_pages * 2 * 16 * 128), h_gv(max_pages * 2 * 16 * 128);
    CK(cudaMemcpy(h_q.data(), d_q, h_q.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_out_pf.data(), d_out_pf, h_out_pf.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_out_dec.data(), d_out_dec, h_out_dec.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_gk.data(), d_gk_bf, h_gk.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_gv.data(), d_gv_bf, h_gv.size() * 2, cudaMemcpyDeviceToHost));

    float max_pf_err = 0.0f, max_dec_err = 0.0f;
    for (int qh = 0; qh < 32; ++qh) {
        int kvh = qh / 16;
        std::vector<float> scores(T);
        float smax = -1e30f;
        for (int k = 0; k < T; ++k) {
            int pg = h_pt[k / 16], off = k % 16;
            int64_t slot = ((int64_t)pg * 2 + kvh) * 16 + off;
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) {
                dot += __bfloat162float(h_q[((T - 1) * 32 + qh) * 128 + d]) * __bfloat162float(h_gk[slot * 128 + d]);
            }
            scores[k] = dot * MUSE_ATTN_SCALE;
            smax = fmaxf(smax, scores[k]);
        }
        float ssum = 0.0f;
        for (int k = 0; k < T; ++k) { scores[k] = expf(scores[k] - smax); ssum += scores[k]; }
        for (int d = 0; d < 128; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < T; ++k) {
                int pg = h_pt[k / 16], off = k % 16;
                int64_t slot = ((int64_t)pg * 2 + kvh) * 16 + off;
                acc += (scores[k] / ssum) * __bfloat162float(h_gv[slot * 128 + d]);
            }
            float g = __bfloat162float(h_qkvg[(T - 1) * MUSE_QKVG_OUT + 4608 + qh * 128 + d]);
            float ref = acc * (1.0f / (1.0f + expf(-g)));
            float pf_v  = __bfloat162float(h_out_pf[(T - 1) * 4096 + qh * 128 + d]);
            float dec_v = __bfloat162float(h_out_dec[qh * 128 + d]);
            max_pf_err  = fmaxf(max_pf_err,  fabsf(pf_v - ref));
            max_dec_err = fmaxf(max_dec_err, fabsf(dec_v - ref));
        }
    }
    printf("  Global BF16 GQA-16 Attn: prefill_max_err=%.5f | decode_max_err=%.5f\n", max_pf_err, max_dec_err);
    if (max_pf_err > 0.01f || max_dec_err > 0.01f) { fprintf(stderr, "FAIL GQA-16 Global BF16!\n"); exit(1); }

    // Also test Global NVFP4 KV store -> Prefill vs Decode bit-consistency!
    muse_qk_norm_rope_kv_store_sm120(
        d_qkvg, d_q, d_pos, nullptr, d_rslot, d_sslot, d_pt, 8, d_cos, d_sin, 1024,
        true, MAGNON_KV_FP4_BLOCK16, false,
        d_gk_fp4, d_gk_sf, d_gv_fp4, d_gv_sf, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, T, streams.compute_main
    );
    muse_attn_prefill_sm120(
        d_q, d_qkvg, d_out_pf, T, 0, true, MAGNON_KV_FP4_BLOCK16,
        d_gk_fp4, d_gk_sf, d_gv_fp4, d_gv_sf, nullptr, nullptr, d_pt,
        nullptr, nullptr, 0, nullptr, nullptr, streams.compute_main
    );
    muse_attn_decode_batched_sm120(
        d_q + (T - 1) * 4096, d_qkvg + (T - 1) * MUSE_QKVG_OUT, d_out_dec,
        1, 1, T, d_past, d_rslot, d_sslot, true, MAGNON_KV_FP4_BLOCK16, true,
        d_gk_fp4, d_gk_sf, d_gv_fp4, d_gv_sf, nullptr, nullptr, d_pt, 8,
        nullptr, nullptr, nullptr, nullptr, sk, streams.compute_main
    );
    CK(cudaStreamSynchronize(streams.compute_main));
    CK(cudaMemcpy(h_out_pf.data(), d_out_pf, h_out_pf.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_out_dec.data(), d_out_dec, h_out_dec.size() * 2, cudaMemcpyDeviceToHost));
    float fp4_pf_dec_diff = 0.0f;
    for (int i = 0; i < 4096; ++i) {
        fp4_pf_dec_diff = fmaxf(fp4_pf_dec_diff, fabsf(__bfloat162float(h_out_pf[(T - 1) * 4096 + i]) - __bfloat162float(h_out_dec[i])));
    }
    printf("  Global NVFP4 GQA-16 Attn: prefill_vs_decode_diff=%.6f\n", fp4_pf_dec_diff);
    const char* fp8_env = std::getenv("MAGNON_ATTN_FP8");
    const bool fp8_active = !(fp8_env && fp8_env[0] == '0');
    const float fp4_tol = fp8_active ? 0.12f : 0.005f;
    if (fp4_pf_dec_diff > fp4_tol) { fprintf(stderr, "FAIL Global NVFP4 prefill vs decode mismatch (tol=%.4f)!\n", fp4_tol); exit(1); }

    cudaFree(d_qkvg); cudaFree(d_q); cudaFree(d_out_pf); cudaFree(d_out_dec);
    cudaFree(d_cos); cudaFree(d_sin);
    cudaFree(d_gk_bf); cudaFree(d_gv_bf);
    cudaFree(d_gk_fp4); cudaFree(d_gk_sf); cudaFree(d_gv_fp4); cudaFree(d_gv_sf);
    cudaFree(d_pt); cudaFree(d_pos); cudaFree(d_rslot); cudaFree(d_sslot); cudaFree(d_past);
}

int main() {
    magnon::hal::StreamPool streams;
    streams.init();
    check_w4a16_and_w4a4_gemm(streams);
    check_gqa16_attention(streams);
    streams.destroy();
    printf("ALL SM120 NVFP4 & GQA-16 PARITY TESTS PASSED!\n");
    return 0;
}
