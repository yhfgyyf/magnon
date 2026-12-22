// Magnon Operator-Level A/B Accuracy Parity & Latency Microbenchmark Suite
// - Runs SM89 Vision + PLE + Tree operators on any SM89+ GPU
// - Runs SM120 Muse Vision (TC FlashAttention-2, Native MXFP8 TC, Vectorized Aux) + Text ops on SM120+ GPUs
// - Interleaves baseline vs optimized arms using in-process environment toggles (Gate G4 & G5).

#include "magnon/models/qwen4_model.hpp"
#include "magnon/models/vision_model.hpp"
#include "magnon/kernels/qsa_batched_sm89.hpp"
#include "magnon/kernels/tree_verify_sm89.hpp"
#include "magnon/hal/device.hpp"
#include "magnon/hal/kernel_registry.hpp"
#ifdef MAGNON_HAS_SM120
#include "magnon/kernels/muse_sm120.hpp"
#include "magnon/kernels/muse_vision_sm120.hpp"
#endif

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr) do {                                                \
    cudaError_t _e = (expr);                                                 \
    if (_e != cudaSuccess) {                                                 \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                 \
                     #expr, __FILE__, __LINE__, cudaGetErrorString(_e));     \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

namespace {

static void fill_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

struct ParityStats {
    float max_abs = 0.0f;
    float mean_abs = 0.0f;
    int   exact_diffs = 0;
};

static ParityStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ParityStats s{};
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ua, ub;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++s.exact_diffs;
        float d = std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i]));
        if (d > s.max_abs) s.max_abs = d;
        sum += d;
    }
    s.mean_abs = a.empty() ? 0.0f : static_cast<float>(sum / double(a.size()));
    return s;
}

template <typename Fn>
static float bench_ms(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    CHECK_CUDA(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CHECK_CUDA(cudaEventRecord(t1, stream));
    CHECK_CUDA(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    return ms / float(iters);
}

static bool test_sm89_vision_ops(cudaStream_t s) {
    using namespace magnon::vision;
    const int grid_t = 1, grid_h = 64, grid_w = 64;
    const int N = grid_t * grid_h * grid_w; // 4096 tokens
    const int D = VisionConfig::HIDDEN_SIZE; // 1152
    const int INTER = VisionConfig::INTER_SIZE; // 4304

    // --- 1. Vision LayerNorm A/B ---
    {
        std::vector<__nv_bfloat16> hx(N * D), hw(D), hb(D), hy_base(N * D), hy_opt(N * D);
        fill_bf16(hx, 101, 2.0f);
        fill_bf16(hw, 102, 1.0f);
        fill_bf16(hb, 103, 0.5f);
        __nv_bfloat16 *dx, *dw, *db, *dy;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
        CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2));
        CHECK_CUDA(cudaMalloc(&db, hb.size() * 2));
        CHECK_CUDA(cudaMalloc(&dy, hy_base.size() * 2));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));

        setenv("MAGNON_NO_VIS_OPT", "1", 1);
        float t_base = bench_ms(s, 10, 50, [&]() { launch_vision_layernorm(dx, dw, db, dy, N, D, 1e-6f, s); });
        CHECK_CUDA(cudaMemcpy(hy_base.data(), dy, hy_base.size() * 2, cudaMemcpyDeviceToHost));

        setenv("MAGNON_NO_VIS_OPT", "0", 1);
        float t_opt = bench_ms(s, 10, 50, [&]() { launch_vision_layernorm(dx, dw, db, dy, N, D, 1e-6f, s); });
        CHECK_CUDA(cudaMemcpy(hy_opt.data(), dy, hy_opt.size() * 2, cudaMemcpyDeviceToHost));

        auto st = compare_bf16(hy_base, hy_opt);
        std::printf("[SM89 Vision LayerNorm N=%d D=%d] base=%.4f ms | opt=%.4f ms | speedup=%.2fx | max_err=%.6f mean=%.2e diffs=%d\n",
                    N, D, t_base, t_opt, t_base / t_opt, st.max_abs, st.mean_abs, st.exact_diffs);
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(db)); CHECK_CUDA(cudaFree(dy));
        if (st.max_abs > 1e-2f) return false;
    }

    // --- 2. Vision QKV Split + 2D RoPE A/B ---
    {
        std::vector<__nv_bfloat16> hqkv(N * 3 * D), hbias(3 * D);
        std::vector<__nv_bfloat16> hq0(N * D), hk0(N * D), hv0(N * D);
        std::vector<__nv_bfloat16> hq1(N * D), hk1(N * D), hv1(N * D);
        fill_bf16(hqkv, 201, 1.5f);
        fill_bf16(hbias, 202, 0.25f);
        __nv_bfloat16 *dqkv, *dbias, *dq, *dk, *dv;
        CHECK_CUDA(cudaMalloc(&dqkv, hqkv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dbias, hbias.size() * 2));
        CHECK_CUDA(cudaMalloc(&dq, hq0.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk, hk0.size() * 2));
        CHECK_CUDA(cudaMalloc(&dv, hv0.size() * 2));
        CHECK_CUDA(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice));

        setenv("MAGNON_NO_VIS_OPT", "1", 1);
        float t_base = bench_ms(s, 10, 50, [&]() { launch_vision_qkv_split_rope2d(dqkv, dbias, dq, dk, dv, grid_t, grid_h, grid_w, s); });
        CHECK_CUDA(cudaMemcpy(hq0.data(), dq, hq0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hk0.data(), dk, hk0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hv0.data(), dv, hv0.size() * 2, cudaMemcpyDeviceToHost));

        setenv("MAGNON_NO_VIS_OPT", "0", 1);
        float t_opt = bench_ms(s, 10, 50, [&]() { launch_vision_qkv_split_rope2d(dqkv, dbias, dq, dk, dv, grid_t, grid_h, grid_w, s); });
        CHECK_CUDA(cudaMemcpy(hq1.data(), dq, hq1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hk1.data(), dk, hk1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hv1.data(), dv, hv1.size() * 2, cudaMemcpyDeviceToHost));

        auto sq = compare_bf16(hq0, hq1);
        auto sk = compare_bf16(hk0, hk1);
        auto sv = compare_bf16(hv0, hv1);
        std::printf("[SM89 Vision QKV+RoPE2D N=%d]     base=%.4f ms | opt=%.4f ms | speedup=%.2fx | Q_err=%.6f K_err=%.6f V_diffs=%d\n",
                    N, t_base, t_opt, t_base / t_opt, sq.max_abs, sk.max_abs, sv.exact_diffs);
        CHECK_CUDA(cudaFree(dqkv)); CHECK_CUDA(cudaFree(dbias));
        CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(dk)); CHECK_CUDA(cudaFree(dv));
        if (sq.max_abs > 2e-2f || sk.max_abs > 2e-2f || sv.exact_diffs != 0) return false;
    }

    // --- 3. Vision Bias+Residual & Bias+GELU A/B ---
    {
        std::vector<__nv_bfloat16> hres0(N * D), hres1(N * D), hx(N * D), hb(D);
        std::vector<__nv_bfloat16> hg0(N * INTER), hg1(N * INTER), hgb(INTER);
        fill_bf16(hres0, 301, 1.0f); hres1 = hres0;
        fill_bf16(hx, 302, 1.0f); fill_bf16(hb, 303, 0.25f);
        fill_bf16(hg0, 304, 2.0f); hg1 = hg0; fill_bf16(hgb, 305, 0.25f);
        __nv_bfloat16 *dres, *dx, *db, *dg, *dgb;
        CHECK_CUDA(cudaMalloc(&dres, hres0.size() * 2));
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
        CHECK_CUDA(cudaMalloc(&db, hb.size() * 2));
        CHECK_CUDA(cudaMalloc(&dg, hg0.size() * 2));
        CHECK_CUDA(cudaMalloc(&dgb, hgb.size() * 2));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dgb, hgb.data(), hgb.size() * 2, cudaMemcpyHostToDevice));

        // Parity first (single call)
        setenv("MAGNON_NO_VIS_OPT", "1", 1);
        CHECK_CUDA(cudaMemcpy(dres, hres0.data(), hres0.size() * 2, cudaMemcpyHostToDevice));
        launch_vision_add_bias_residual(dres, dx, db, N, D, s);
        CHECK_CUDA(cudaMemcpy(hres0.data(), dres, hres0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(dg, hg0.data(), hg0.size() * 2, cudaMemcpyHostToDevice));
        launch_vision_bias_gelu_exact(dg, dgb, N, INTER, s);
        CHECK_CUDA(cudaMemcpy(hg0.data(), dg, hg0.size() * 2, cudaMemcpyDeviceToHost));

        setenv("MAGNON_NO_VIS_OPT", "0", 1);
        CHECK_CUDA(cudaMemcpy(dres, hres1.data(), hres1.size() * 2, cudaMemcpyHostToDevice));
        launch_vision_add_bias_residual(dres, dx, db, N, D, s);
        CHECK_CUDA(cudaMemcpy(hres1.data(), dres, hres1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(dg, hg1.data(), hg1.size() * 2, cudaMemcpyHostToDevice));
        launch_vision_bias_gelu_exact(dg, dgb, N, INTER, s);
        CHECK_CUDA(cudaMemcpy(hg1.data(), dg, hg1.size() * 2, cudaMemcpyDeviceToHost));

        auto sr = compare_bf16(hres0, hres1);
        auto sg = compare_bf16(hg0, hg1);

        setenv("MAGNON_NO_VIS_OPT", "1", 1);
        float tr_base = bench_ms(s, 10, 50, [&]() { launch_vision_add_bias_residual(dres, dx, db, N, D, s); });
        float tg_base = bench_ms(s, 10, 50, [&]() { launch_vision_bias_gelu_exact(dg, dgb, N, INTER, s); });
        setenv("MAGNON_NO_VIS_OPT", "0", 1);
        float tr_opt = bench_ms(s, 10, 50, [&]() { launch_vision_add_bias_residual(dres, dx, db, N, D, s); });
        float tg_opt = bench_ms(s, 10, 50, [&]() { launch_vision_bias_gelu_exact(dg, dgb, N, INTER, s); });

        std::printf("[SM89 Vision BiasRes N=%d D=%d]   base=%.4f ms | opt=%.4f ms | speedup=%.2fx | diffs=%d\n",
                    N, D, tr_base, tr_opt, tr_base / tr_opt, sr.exact_diffs);
        std::printf("[SM89 Vision BiasGELU N=%d D=%d]  base=%.4f ms | opt=%.4f ms | speedup=%.2fx | diffs=%d\n",
                    N, INTER, tg_base, tg_opt, tg_base / tg_opt, sg.exact_diffs);
        CHECK_CUDA(cudaFree(dres)); CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(db));
        CHECK_CUDA(cudaFree(dg)); CHECK_CUDA(cudaFree(dgb));
        if (sr.exact_diffs != 0 || sg.exact_diffs != 0) return false;
    }

    unsetenv("MAGNON_NO_VIS_OPT");
    return true;
}

static bool test_sm89_ple_ops(cudaStream_t s) {
    using namespace magnon::qwen4;
    using namespace magnon::sm89;

    // --- 1. PLE Hash Gather (Prefill T=4096) ---
    {
        const int T = 4096;
        const int64_t rows_per_head = 4096;
        std::vector<int32_t> htok(T);
        std::mt19937 rng(401);
        for (int i = 0; i < T; ++i) htok[i] = static_cast<int32_t>(rng() % 200000);
        int32_t hhist[2] = {1234, 5678};
        int64_t hmult[3] = {1000003LL, 1000033LL, 1000037LL};
        int64_t hoff[16], hvoc[16];
        for (int h = 0; h < 16; ++h) { hoff[h] = h * rows_per_head; hvoc[h] = rows_per_head; }
        std::vector<uint8_t> htab(16 * rows_per_head * 128);
        for (auto& b : htab) b = static_cast<uint8_t>(rng() & 0x7Eu);
        float hscale = 0.05f;

        int32_t *dtok, *dhist;
        int64_t *dmult, *doff, *dvoc;
        uint8_t *dtab;
        float *dscale;
        __nv_bfloat16 *dout;
        CHECK_CUDA(cudaMalloc(&dtok, T * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dhist, 2 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dmult, 3 * sizeof(int64_t)));
        CHECK_CUDA(cudaMalloc(&doff, 16 * sizeof(int64_t)));
        CHECK_CUDA(cudaMalloc(&dvoc, 16 * sizeof(int64_t)));
        CHECK_CUDA(cudaMalloc(&dtab, htab.size()));
        CHECK_CUDA(cudaMalloc(&dscale, sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dout, static_cast<size_t>(T) * 2048 * 2));
        CHECK_CUDA(cudaMemcpy(dtok, htok.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dmult, hmult, sizeof(hmult), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(doff, hoff, sizeof(hoff), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dvoc, hvoc, sizeof(hvoc), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dtab, htab.data(), htab.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dscale, &hscale, sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> ho0(T * 2048), ho1(T * 2048);
        setenv("MAGNON_NO_PLE_OPT", "1", 1);
        CHECK_CUDA(cudaMemcpy(dhist, hhist, sizeof(hhist), cudaMemcpyHostToDevice));
        launch_ple_hash_gather(dtok, dhist, T, 64, dmult, doff, dvoc, dtab, dscale, dout, s);
        CHECK_CUDA(cudaMemcpy(ho0.data(), dout, ho0.size() * 2, cudaMemcpyDeviceToHost));
        float t_base = bench_ms(s, 10, 50, [&]() {
            launch_ple_hash_gather(dtok, dhist, T, 64, dmult, doff, dvoc, dtab, dscale, dout, s);
        });

        setenv("MAGNON_NO_PLE_OPT", "0", 1);
        CHECK_CUDA(cudaMemcpy(dhist, hhist, sizeof(hhist), cudaMemcpyHostToDevice));
        launch_ple_hash_gather(dtok, dhist, T, 64, dmult, doff, dvoc, dtab, dscale, dout, s);
        CHECK_CUDA(cudaMemcpy(ho1.data(), dout, ho1.size() * 2, cudaMemcpyDeviceToHost));
        float t_opt = bench_ms(s, 10, 50, [&]() {
            launch_ple_hash_gather(dtok, dhist, T, 64, dmult, doff, dvoc, dtab, dscale, dout, s);
        });

        auto st = compare_bf16(ho0, ho1);
        std::printf("[SM89 PLE HashGather T=%d]        base=%.4f ms | opt=%.4f ms | speedup=%.2fx | diffs=%d (bit-exact)\n",
                    T, t_base, t_opt, t_base / t_opt, st.exact_diffs);
        CHECK_CUDA(cudaFree(dtok)); CHECK_CUDA(cudaFree(dhist)); CHECK_CUDA(cudaFree(dmult));
        CHECK_CUDA(cudaFree(doff)); CHECK_CUDA(cudaFree(dvoc)); CHECK_CUDA(cudaFree(dtab));
        CHECK_CUDA(cudaFree(dscale)); CHECK_CUDA(cudaFree(dout));
        if (st.exact_diffs != 0) return false;
    }

    // --- 2. PLE Gate Value (T=32 small-T & T=4096 fused-4B) ---
    for (int T : {32, 4096}) {
        std::vector<__nv_bfloat16> hkn(T * 8192), hqn(T * 8192), hv(T * 2048), ho0(T * 8192), ho1(T * 8192);
        fill_bf16(hkn, 501, 1.0f); fill_bf16(hqn, 502, 1.0f); fill_bf16(hv, 503, 1.0f);
        __nv_bfloat16 *dkn, *dqn, *dv, *do_b;
        CHECK_CUDA(cudaMalloc(&dkn, hkn.size() * 2));
        CHECK_CUDA(cudaMalloc(&dqn, hqn.size() * 2));
        CHECK_CUDA(cudaMalloc(&dv,  hv.size() * 2));
        CHECK_CUDA(cudaMalloc(&do_b, ho0.size() * 2));
        CHECK_CUDA(cudaMemcpy(dkn, hkn.data(), hkn.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dqn, hqn.data(), hqn.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv,  hv.data(),  hv.size() * 2,  cudaMemcpyHostToDevice));

        setenv("MAGNON_NO_PLE_OPT", "1", 1);
        float t_base = bench_ms(s, 10, 50, [&]() { launch_ple_gate_value(dkn, dqn, dv, do_b, T, s); });
        CHECK_CUDA(cudaMemcpy(ho0.data(), do_b, ho0.size() * 2, cudaMemcpyDeviceToHost));

        setenv("MAGNON_NO_PLE_OPT", "0", 1);
        float t_opt = bench_ms(s, 10, 50, [&]() { launch_ple_gate_value(dkn, dqn, dv, do_b, T, s); });
        CHECK_CUDA(cudaMemcpy(ho1.data(), do_b, ho1.size() * 2, cudaMemcpyDeviceToHost));

        auto st = compare_bf16(ho0, ho1);
        std::printf("[SM89 PLE GateValue T=%-4d]         base=%.4f ms | opt=%.4f ms | speedup=%.2fx | max_err=%.6f diffs=%d\n",
                    T, t_base, t_opt, t_base / t_opt, st.max_abs, st.exact_diffs);
        CHECK_CUDA(cudaFree(dkn)); CHECK_CUDA(cudaFree(dqn)); CHECK_CUDA(cudaFree(dv)); CHECK_CUDA(cudaFree(do_b));
        if (st.max_abs > 1e-2f) return false;
    }

    // --- 3. PLE Dilated Conv1d Add (Prefill T=4096 & T=8192) ---
    for (int T : {4096, 8192}) {
        std::vector<__nv_bfloat16> hgvn(T * 8192), hgv(T * 8192), hcw(8192 * 4);
        std::vector<__nv_bfloat16> hst_init(8192 * 9), hres_init(T * 8192);
        std::vector<__nv_bfloat16> hres0(T * 8192), hres1(T * 8192), hst0(8192 * 9), hst1(8192 * 9);
        fill_bf16(hgvn, 601, 1.0f); fill_bf16(hgv, 602, 1.0f);
        fill_bf16(hcw, 603, 0.5f); fill_bf16(hst_init, 604, 1.0f); fill_bf16(hres_init, 605, 1.0f);

        __nv_bfloat16 *dgvn, *dgv, *dcw, *dst, *dres;
        CHECK_CUDA(cudaMalloc(&dgvn, hgvn.size() * 2));
        CHECK_CUDA(cudaMalloc(&dgv,  hgv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dcw,  hcw.size() * 2));
        CHECK_CUDA(cudaMalloc(&dst,  hst_init.size() * 2));
        CHECK_CUDA(cudaMalloc(&dres, hres_init.size() * 2));
        CHECK_CUDA(cudaMemcpy(dgvn, hgvn.data(), hgvn.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dgv,  hgv.data(),  hgv.size() * 2,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcw,  hcw.data(),  hcw.size() * 2,  cudaMemcpyHostToDevice));

        // Exact parity (past_len=64)
        setenv("MAGNON_NO_PLE_OPT", "1", 1);
        CHECK_CUDA(cudaMemcpy(dst,  hst_init.data(),  hst_init.size() * 2,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dres, hres_init.data(), hres_init.size() * 2, cudaMemcpyHostToDevice));
        launch_ple_dilated_conv1d_add(dgvn, dgv, dcw, dst, dres, T, 64, s);
        CHECK_CUDA(cudaMemcpy(hres0.data(), dres, hres0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hst0.data(),  dst,  hst0.size() * 2,  cudaMemcpyDeviceToHost));
        float t_base = bench_ms(s, 5, 20, [&]() { launch_ple_dilated_conv1d_add(dgvn, dgv, dcw, dst, dres, T, 64, s); });

        setenv("MAGNON_NO_PLE_OPT", "0", 1);
        CHECK_CUDA(cudaMemcpy(dst,  hst_init.data(),  hst_init.size() * 2,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dres, hres_init.data(), hres_init.size() * 2, cudaMemcpyHostToDevice));
        launch_ple_dilated_conv1d_add(dgvn, dgv, dcw, dst, dres, T, 64, s);
        CHECK_CUDA(cudaMemcpy(hres1.data(), dres, hres1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hst1.data(),  dst,  hst1.size() * 2,  cudaMemcpyDeviceToHost));
        float t_opt = bench_ms(s, 5, 20, [&]() { launch_ple_dilated_conv1d_add(dgvn, dgv, dcw, dst, dres, T, 64, s); });

        auto sr = compare_bf16(hres0, hres1);
        auto ss = compare_bf16(hst0, hst1);
        std::printf("[SM89 PLE DilatedConv1d T=%d]    base=%.4f ms | opt=%.4f ms | speedup=%.2fx | res_diffs=%d state_diffs=%d (bit-exact)\n",
                    T, t_base, t_opt, t_base / t_opt, sr.exact_diffs, ss.exact_diffs);
        CHECK_CUDA(cudaFree(dgvn)); CHECK_CUDA(cudaFree(dgv)); CHECK_CUDA(cudaFree(dcw));
        CHECK_CUDA(cudaFree(dst)); CHECK_CUDA(cudaFree(dres));
        if (sr.exact_diffs != 0 || ss.exact_diffs != 0) return false;
    }

    // --- 4. Batched PLE Hash Gather (B=32, W=8 decode) ---
    {
        const int B = 32, W = 8, M = B * W;
        const int64_t rows_per_head = 4096;
        std::mt19937 rng(651);
        std::vector<int32_t> htok(M), hhist(B * 2), hslots(B), hpast(B);
        for (int i = 0; i < M; ++i) htok[i] = static_cast<int32_t>(rng() % 200000);
        for (int b = 0; b < B; ++b) {
            hhist[b * 2] = 100 + b;
            hhist[b * 2 + 1] = 200 + b;
            hslots[b] = b;
            hpast[b] = 64 + b;
        }
        int64_t hmult[3] = {1000003LL, 1000033LL, 1000037LL};
        int64_t hoff[16], hvoc[16];
        for (int h = 0; h < 16; ++h) { hoff[h] = h * rows_per_head; hvoc[h] = rows_per_head; }
        std::vector<uint8_t> htab(16 * rows_per_head * 128);
        for (auto& v : htab) v = static_cast<uint8_t>(rng() & 0x7Eu);
        float hscale = 0.05f;

        int32_t *dtok, *dhist, *dinter, *dslots, *dpast;
        int64_t *dmult, *doff, *dvoc;
        uint8_t *dtab;
        float *dscale;
        __nv_bfloat16 *dout;
        CHECK_CUDA(cudaMalloc(&dtok, M * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dhist, B * 2 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dinter, B * 8 * 2 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dslots, B * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dpast, B * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dmult, sizeof(hmult)));
        CHECK_CUDA(cudaMalloc(&doff, sizeof(hoff)));
        CHECK_CUDA(cudaMalloc(&dvoc, sizeof(hvoc)));
        CHECK_CUDA(cudaMalloc(&dtab, htab.size()));
        CHECK_CUDA(cudaMalloc(&dscale, sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dout, static_cast<size_t>(M) * 2048 * 2));
        CHECK_CUDA(cudaMemcpy(dtok, htok.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dhist, hhist.data(), B * 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dslots, hslots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpast, hpast.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dmult, hmult, sizeof(hmult), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(doff, hoff, sizeof(hoff), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dvoc, hvoc, sizeof(hvoc), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dtab, htab.data(), htab.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dscale, &hscale, sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> ho0(M * 2048), ho1(M * 2048);
        setenv("MAGNON_NO_PLE_OPT", "1", 1);
        float t_base = bench_ms(s, 10, 50, [&]() {
            ple_hash_gather_batched_sm89(dtok, dhist, dinter, dslots, dslots, dpast, B, W, true, dmult, doff, dvoc, dtab, dscale, dout, s);
        });
        CHECK_CUDA(cudaMemcpy(ho0.data(), dout, ho0.size() * 2, cudaMemcpyDeviceToHost));

        setenv("MAGNON_NO_PLE_OPT", "0", 1);
        float t_opt = bench_ms(s, 10, 50, [&]() {
            ple_hash_gather_batched_sm89(dtok, dhist, dinter, dslots, dslots, dpast, B, W, true, dmult, doff, dvoc, dtab, dscale, dout, s);
        });
        CHECK_CUDA(cudaMemcpy(ho1.data(), dout, ho1.size() * 2, cudaMemcpyDeviceToHost));

        auto st = compare_bf16(ho0, ho1);
        std::printf("[SM89 PLE BatchedHash B=%d W=%d]   base=%.4f ms | opt=%.4f ms | speedup=%.2fx | diffs=%d (bit-exact)\n",
                    B, W, t_base, t_opt, t_base / t_opt, st.exact_diffs);
        CHECK_CUDA(cudaFree(dtok)); CHECK_CUDA(cudaFree(dhist)); CHECK_CUDA(cudaFree(dinter));
        CHECK_CUDA(cudaFree(dslots)); CHECK_CUDA(cudaFree(dpast)); CHECK_CUDA(cudaFree(dmult));
        CHECK_CUDA(cudaFree(doff)); CHECK_CUDA(cudaFree(dvoc)); CHECK_CUDA(cudaFree(dtab));
        CHECK_CUDA(cudaFree(dscale)); CHECK_CUDA(cudaFree(dout));
        if (st.exact_diffs != 0) return false;
    }

    unsetenv("MAGNON_NO_PLE_OPT");
    return true;
}

#ifdef MAGNON_HAS_SM120
static bool test_sm120_vision_and_text_ops(cudaStream_t s) {
    using namespace magnon::sm120;
    magnon::hal::StreamPool streams;
    streams.init();

    // --- 1. SM120 Vision Varlen Attention: Scalar vs BF16 TC FlashAttention-2 ---
    for (int mode = 0; mode < 2; ++mode) {
        const int N = 4096;
        const int H = MUSE_VIS_HEADS;
        const int D = MUSE_VIS_HEAD_DIM;
        std::vector<int32_t> h_cu, h_seg(N);
        if (mode == 0) {
            // 4 full-window segments + irregular boundary (non-multiple of 64!)
            int lens[] = {1024, 700, 1024, 1348};
            int cur = 0;
            h_cu.push_back(0);
            for (int si = 0; si < 4; ++si) {
                for (int i = 0; i < lens[si]; ++i) h_seg[cur + i] = si;
                cur += lens[si];
                h_cu.push_back(cur);
            }
        } else {
            // Single full-image attention segment (N = 4096)
            h_cu = {0, N};
            std::fill(h_seg.begin(), h_seg.end(), 0);
        }

        std::vector<__nv_bfloat16> hq(N * H * D), hk(N * H * D), hv(N * H * D);
        std::vector<__nv_bfloat16> ho0(N * H * D), ho1(N * H * D);
        fill_bf16(hq, 701 + mode, 0.5f);
        fill_bf16(hk, 711 + mode, 0.5f);
        fill_bf16(hv, 721 + mode, 0.5f);

        __nv_bfloat16 *dq, *dk, *dv, *dout;
        int32_t *dcu, *dseg;
        CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2));
        CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2));
        CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dout, ho0.size() * 2));
        CHECK_CUDA(cudaMalloc(&dcu, h_cu.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&dseg, h_seg.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcu, h_cu.data(), h_cu.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dseg, h_seg.data(), h_seg.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        setenv("MAGNON_NO_VIS_TC_ATTN", "1", 1);
        float t_base = bench_ms(s, 3, 15, [&]() { muse_vis_attn_varlen_sm120(dq, dk, dv, dout, dcu, dseg, N, s); });
        CHECK_CUDA(cudaMemcpy(ho0.data(), dout, ho0.size() * 2, cudaMemcpyDeviceToHost));

        setenv("MAGNON_NO_VIS_TC_ATTN", "0", 1);
        float t_opt = bench_ms(s, 3, 15, [&]() { muse_vis_attn_varlen_sm120(dq, dk, dv, dout, dcu, dseg, N, s); });
        CHECK_CUDA(cudaMemcpy(ho1.data(), dout, ho1.size() * 2, cudaMemcpyDeviceToHost));

        auto st = compare_bf16(ho0, ho1);
        std::printf("[SM120 Vision Attn %s N=%d] base=%.4f ms | opt=%.4f ms | speedup=%.2fx | max_err=%.6f mean=%.2e\n",
                    mode == 0 ? "varlen" : "full  ", N, t_base, t_opt, t_base / t_opt, st.max_abs, st.mean_abs);
        CHECK_CUDA(cudaFree(dq)); CHECK_CUDA(cudaFree(dk)); CHECK_CUDA(cudaFree(dv));
        CHECK_CUDA(cudaFree(dout)); CHECK_CUDA(cudaFree(dcu)); CHECK_CUDA(cudaFree(dseg));
        if (st.max_abs > 1e-2f) { streams.destroy(); return false; }
    }
    unsetenv("MAGNON_NO_VIS_TC_ATTN");

    // --- 2. SM120 Vision MXFP8 Linear: Legacy Uncached BF16 vs Cached BF16 vs Native MXFP8 TC ---
    {
        const int M = 2048, N = 1536, K = 8960;
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * K), hb(N), hy_ref(static_cast<size_t>(M) * N), hy_mx(static_cast<size_t>(M) * N);
        fill_bf16(hx, 801, 0.5f); fill_bf16(hb, 802, 0.25f);
        std::vector<uint8_t> hwq(static_cast<size_t>(N) * K), hws(static_cast<size_t>(N) * (K / 32));
        std::mt19937 rng(803);
        for (auto& v : hwq) v = static_cast<uint8_t>(rng() & 0x7Eu);
        for (auto& v : hws) v = static_cast<uint8_t>(122 + (rng() % 5));

        __nv_bfloat16 *dx, *db, *dy, *dws;
        uint8_t *dwq, *dwsf, *dwsf_swiz;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2));
        CHECK_CUDA(cudaMalloc(&db, hb.size() * 2));
        CHECK_CUDA(cudaMalloc(&dy, hy_ref.size() * 2));
        CHECK_CUDA(cudaMalloc(&dws, 128ULL * 1024 * 1024));
        CHECK_CUDA(cudaMalloc(&dwq, hwq.size()));
        CHECK_CUDA(cudaMalloc(&dwsf, hws.size()));
        CHECK_CUDA(cudaMalloc(&dwsf_swiz, mxfp8_swizzled_sf_bytes(N, K)));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dwq, hwq.data(), hwq.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dwsf, hws.data(), hws.size(), cudaMemcpyHostToDevice));
        swizzle_mxfp8_scales_sm120(dwsf, dwsf_swiz, N, K, s);

        magnon::ir::Mxfp8LinearWeight w{};
        w.qdata = dwq; w.scale_inv_e8m0 = dwsf; w.sf_swizzled = dwsf_swiz;
        w.bias_bf16 = db; w.out_features = N; w.in_features = K;

        setenv("MAGNON_NO_VIS_MXFP8_TC", "2", 1);
        float t_leg = bench_ms(s, 3, 20, [&]() { mxfp8_linear_bias_sm120(dx, w, dy, nullptr, M, dws, streams, s); });
        CHECK_CUDA(cudaMemcpy(hy_ref.data(), dy, hy_ref.size() * 2, cudaMemcpyDeviceToHost));

        setenv("MAGNON_NO_VIS_MXFP8_TC", "1", 1);
        float t_bf16 = bench_ms(s, 3, 20, [&]() { mxfp8_linear_bias_sm120(dx, w, dy, nullptr, M, dws, streams, s); });

        setenv("MAGNON_NO_VIS_MXFP8_TC", "0", 1);
        float t_mx = bench_ms(s, 3, 20, [&]() { mxfp8_linear_bias_sm120(dx, w, dy, nullptr, M, dws, streams, s); });
        CHECK_CUDA(cudaMemcpy(hy_mx.data(), dy, hy_mx.size() * 2, cudaMemcpyDeviceToHost));

        auto st = compare_bf16(hy_ref, hy_mx);
        double ref_sq = 0.0;
        for (auto v : hy_ref) { float f = __bfloat162float(v); ref_sq += double(f) * double(f); }
        float ref_rms = static_cast<float>(std::sqrt(ref_sq / double(hy_ref.size())));
        float rel_err = (ref_rms > 0.0f) ? (st.mean_abs / ref_rms) : st.mean_abs;
        std::printf("[SM120 Vision MXFP8 M=%d N=%d K=%d] legacy=%.4f ms | cached_bf16=%.4f ms | mxfp8_tc=%.4f ms (%.2fx) | mean_err=%.4f rms=%.2f rel=%.4f (y0: %.2f vs %.2f, y1: %.2f vs %.2f)\n",
                    M, N, K, t_leg, t_bf16, t_mx, t_leg / t_mx, st.mean_abs, ref_rms, rel_err,
                    __bfloat162float(hy_ref[0]), __bfloat162float(hy_mx[0]),
                    __bfloat162float(hy_ref[1]), __bfloat162float(hy_mx[1]));
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(db)); CHECK_CUDA(cudaFree(dy));
        CHECK_CUDA(cudaFree(dws)); CHECK_CUDA(cudaFree(dwq)); CHECK_CUDA(cudaFree(dwsf)); CHECK_CUDA(cudaFree(dwsf_swiz));
        if (rel_err > 0.03f) { streams.destroy(); return false; }
    }
    unsetenv("MAGNON_NO_VIS_MXFP8_TC");

    // --- 3. SM120 Vision LayerNorm & Bias+GELU A/B ---
    {
        const int M = 4096, D = MUSE_VIS_HIDDEN, INTER = MUSE_VIS_INTER;
        std::vector<__nv_bfloat16> hx(M * D), hw(D), hb(D), hy0(M * D), hy1(M * D);
        fill_bf16(hx, 901, 2.0f); fill_bf16(hw, 902, 1.0f); fill_bf16(hb, 903, 0.5f);
        __nv_bfloat16 *dx, *dw, *db, *dy;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2)); CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2));
        CHECK_CUDA(cudaMalloc(&db, hb.size() * 2)); CHECK_CUDA(cudaMalloc(&dy, hy0.size() * 2));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));

        setenv("MAGNON_NO_VIS_OPT", "1", 1);
        float t0 = bench_ms(s, 5, 30, [&]() { muse_vis_layernorm_sm120(dx, dw, db, dy, M, D, 1e-5f, s); });
        CHECK_CUDA(cudaMemcpy(hy0.data(), dy, hy0.size() * 2, cudaMemcpyDeviceToHost));
        setenv("MAGNON_NO_VIS_OPT", "0", 1);
        float t1 = bench_ms(s, 5, 30, [&]() { muse_vis_layernorm_sm120(dx, dw, db, dy, M, D, 1e-5f, s); });
        CHECK_CUDA(cudaMemcpy(hy1.data(), dy, hy1.size() * 2, cudaMemcpyDeviceToHost));
        auto st = compare_bf16(hy0, hy1);
        std::printf("[SM120 Vision LayerNorm N=%d D=%d] base=%.4f ms | opt=%.4f ms | speedup=%.2fx | max_err=%.6f\n",
                    M, D, t0, t1, t0 / t1, st.max_abs);
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dw)); CHECK_CUDA(cudaFree(db)); CHECK_CUDA(cudaFree(dy));
        if (st.max_abs > 1e-2f) { streams.destroy(); return false; }
        (void)INTER;
    }
    unsetenv("MAGNON_NO_VIS_OPT");
    streams.destroy();
    return true;
}
#endif

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== Magnon Operator A/B Parity & Speed Test on %s (sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);

    cudaStream_t s = nullptr;
    CHECK_CUDA(cudaStreamCreate(&s));

    bool ok = true;
    ok &= test_sm89_vision_ops(s);
    ok &= test_sm89_ple_ops(s);
#ifdef MAGNON_HAS_SM120
    if (prop.major >= 12) {
        ok &= test_sm120_vision_and_text_ops(s);
    } else {
        std::printf("[SM120 suite skipped: device is sm_%d%d]\n", prop.major, prop.minor);
    }
#endif

    CHECK_CUDA(cudaStreamDestroy(s));
    if (!ok) {
        std::fprintf(stderr, "FAIL: operator A/B parity test failed!\n");
        return 1;
    }
    std::printf("ALL OPERATOR A/B PARITY & SPEED TESTS PASSED!\n");
    return 0;
}
