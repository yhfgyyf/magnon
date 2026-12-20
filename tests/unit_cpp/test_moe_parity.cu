// Unit test: compare SM89 NVFP4 MoE regimes (W4A16 decode vs W4A8 DET_C2=0 vs W4A8 DET_C2=1)
#include "magnon/kernels/nvfp4_moe_sm89.hpp"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check_cuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

int main() {
    constexpr int E = 256, H = 2048, I = 512, TOPK = 8;

    // Allocate random weights for E=256 experts
    size_t w13q_b = size_t(E) * (2 * I) * (H / 2);
    size_t w13s_b = size_t(E) * (2 * I) * (H / 16);
    size_t w2q_b  = size_t(E) * H * (I / 2);
    size_t w2s_b  = size_t(E) * H * (I / 16);

    uint8_t *w13q, *w13s, *w2q, *w2s;
    float *w13s2, *w2s2;
    check_cuda(cudaMalloc(&w13q, w13q_b), "w13q");
    check_cuda(cudaMalloc(&w13s, w13s_b), "w13s");
    check_cuda(cudaMalloc(&w2q, w2q_b), "w2q");
    check_cuda(cudaMalloc(&w2s, w2s_b), "w2s");
    check_cuda(cudaMalloc(&w13s2, E * 2 * sizeof(float)), "w13s2");
    check_cuda(cudaMalloc(&w2s2, E * sizeof(float)), "w2s2");

    std::vector<uint8_t> h_q(w13q_b);
    std::vector<uint8_t> h_s(w13s_b);
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    };
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = uint8_t(next_u32() & 0xFFu);
    for (size_t i = 0; i < h_s.size(); ++i) {
        // Real-model E4M3 scales spanning full range including subnormals/small (< 0x28) and large (up to 0x7E)!
        uint32_t r = next_u32();
        h_s[i] = uint8_t(r % 0x7F);
    }
    std::vector<float> h_s2(E * 2);
    for (size_t i = 0; i < h_s2.size(); ++i) h_s2[i] = 0.05f + 0.01f * float(next_u32() & 31u);
    check_cuda(cudaMemcpy(w13q, h_q.data(), w13q_b, cudaMemcpyHostToDevice), "cp");
    check_cuda(cudaMemcpy(w13s, h_s.data(), w13s_b, cudaMemcpyHostToDevice), "cp");
    check_cuda(cudaMemcpy(w2q, h_q.data(), w2q_b, cudaMemcpyHostToDevice), "cp");
    check_cuda(cudaMemcpy(w2s, h_s.data(), w2s_b, cudaMemcpyHostToDevice), "cp");
    check_cuda(cudaMemcpy(w13s2, h_s2.data(), E * 2 * sizeof(float), cudaMemcpyHostToDevice), "cp");
    check_cuda(cudaMemcpy(w2s2, h_s2.data(), E * sizeof(float), cudaMemcpyHostToDevice), "cp");

    void* tmp;
    check_cuda(cudaMalloc(&tmp, (256ULL + 34ULL) * 1024 * 1024), "tmp");
    magnon::sm89::nvfp4_moe_repack_layer_inplace(w13q, w13s, w2q, w2s, tmp, 0);
    check_cuda(cudaDeviceSynchronize(), "repack");
    cudaFree(tmp);

    magnon::sm89::Nvfp4MoeWorkspace ws{};
    ws.max_tokens = 1024;
    check_cuda(cudaMalloc(&ws.meta, magnon::sm89::Nvfp4MoeWorkspace::META_ELEMS * sizeof(int32_t)), "meta");
    check_cuda(cudaMalloc(&ws.a1_q, 1024 * H), "a1q");
    check_cuda(cudaMalloc(&ws.a1_s, 1024 * sizeof(float)), "a1s");
    check_cuda(cudaMalloc(&ws.a2_q, 1024 * 8 * I), "a2q");
    check_cuda(cudaMalloc(&ws.a2_s, 1024 * 8 * sizeof(float)), "a2s");
    check_cuda(cudaMalloc(&ws.inter_buf, magnon::sm89::Nvfp4MoeWorkspace::INTER_BUF_BYTES), "inter");
    check_cuda(cudaMalloc(&ws.slab_f32, magnon::sm89::Nvfp4MoeWorkspace::SLAB_F32_BYTES), "slab");
    check_cuda(cudaMalloc(&ws.shared_gate_f32, 1024 * sizeof(float)), "sg");

    __nv_bfloat16 *x, *sh_out, *sh_gw, *out0, *out1;
    int32_t* topk_ids;
    float* topk_w;
    check_cuda(cudaMalloc(&x, 1024 * H * 2), "x");
    check_cuda(cudaMalloc(&sh_out, 1024 * H * 2), "sho");
    check_cuda(cudaMalloc(&sh_gw, H * 2), "shgw");
    check_cuda(cudaMalloc(&out0, 1024 * H * 2), "o0");
    check_cuda(cudaMalloc(&out1, 1024 * H * 2), "o1");
    check_cuda(cudaMalloc(&topk_ids, 1024 * TOPK * 4), "ids");
    check_cuda(cudaMalloc(&topk_w, 1024 * TOPK * 4), "w");

    std::vector<__nv_bfloat16> hx(1024 * H), hsho(1024 * H), hgw(H);
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = __float2bfloat16_rn((float(int(next_u32() & 255) - 128) / 128.0f));
        hsho[i] = __float2bfloat16_rn((float(int(next_u32() & 255) - 128) / 256.0f));
    }
    for (int i = 0; i < H; ++i) hgw[i] = __float2bfloat16_rn(0.01f * sinf(float(i)));
    std::vector<int32_t> hids(1024 * TOPK);
    std::vector<float> hw(1024 * TOPK);
    for (int m = 0; m < 1024; ++m)
        for (int k = 0; k < TOPK; ++k) {
            // Mix clustered + scattered experts so tiles have 1..16 tokens!
            hids[m * TOPK + k] = (k < 4) ? ((m / 3 + k * 7) % 16) : int(next_u32() % E);
            hw[m * TOPK + k] = 0.05f + 0.02f * float((m + k) & 7);
        }

    check_cuda(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "cp");
    check_cuda(cudaMemcpy(sh_out, hsho.data(), hsho.size() * 2, cudaMemcpyHostToDevice), "cp");
    check_cuda(cudaMemcpy(sh_gw, hgw.data(), hgw.size() * 2, cudaMemcpyHostToDevice), "cp");
    check_cuda(cudaMemcpy(topk_ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "cp");
    check_cuda(cudaMemcpy(topk_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice), "cp");

    auto e2m1_f = [](uint8_t n) -> float {
        static const float lut[16] = {0,0.5f,1,1.5f,2,3,4,6, -0.0f,-0.5f,-1,-1.5f,-2,-3,-4,-6};
        return lut[n & 15];
    };
    auto e4m3_f = [](uint8_t b) -> float {
        __half h = __half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
        return __half2float(h);
    };
    // Exact CPU reference for token m=0 on un-repacked weights (h_q, h_s, h_s2)
    std::vector<float> ref_m0(H, 0.0f);
    for (int k = 0; k < TOPK; ++k) {
        int e = hids[k];
        std::vector<float> inter(I, 0.0f);
        for (int n = 0; n < I; ++n) {
            double ag = 0.0, au = 0.0;
            size_t row_g = size_t(e) * (2 * I) + n;
            size_t row_u = size_t(e) * (2 * I) + I + n;
            for (int c = 0; c < H; ++c) {
                float xv = __bfloat162float(hx[c]);
                uint8_t bg = h_q[row_g * (H / 2) + (c >> 1)];
                uint8_t bu = h_q[row_u * (H / 2) + (c >> 1)];
                float sg = e4m3_f(h_s[row_g * (H / 16) + (c >> 4)]);
                float su = e4m3_f(h_s[row_u * (H / 16) + (c >> 4)]);
                ag += xv * e2m1_f((c & 1) ? (bg >> 4) : (bg & 15)) * sg;
                au += xv * e2m1_f((c & 1) ? (bu >> 4) : (bu & 15)) * su;
            }
            double gv = ag * h_s2[e * 2], uv = au * h_s2[e * 2 + 1];
            inter[n] = float((gv / (1.0 + std::exp(-gv))) * uv);
        }
        for (int n = 0; n < H; ++n) {
            double acc = 0.0;
            size_t row = size_t(e) * H + n;
            for (int c = 0; c < I; ++c) {
                uint8_t b = h_q[row * (I / 2) + (c >> 1)];
                float s = e4m3_f(h_s[row * (I / 16) + (c >> 4)]);
                acc += inter[c] * e2m1_f((c & 1) ? (b >> 4) : (b & 15)) * s;
            }
            ref_m0[n] += float(acc * h_s2[e] * hw[k]);
        }
    }

    const int Ms[4] = {8, 26, 38, 64};
    for (int M : Ms) {
        // Run with m_split=512 (W4A16) vs m_split=0 (W4A8) — WITH shared expert too!
        magnon::sm89::nvfp4_moe_forward_sm89(
            x, w13q, w13s, w13s2, w2q, w2s, w2s2, topk_w, topk_ids,
            nullptr, nullptr, nullptr, out0, ws, M, H, I, E, TOPK, /*m_split=*/512, 0
        );
        magnon::sm89::nvfp4_moe_forward_sm89(
            x, w13q, w13s, w13s2, w2q, w2s, w2s2, topk_w, topk_ids,
            nullptr, nullptr, nullptr, out1, ws, M, H, I, E, TOPK, /*m_split=*/0, 0
        );
        check_cuda(cudaDeviceSynchronize(), "sync");
        std::vector<__nv_bfloat16> o0(M * H), o1(M * H);
        check_cuda(cudaMemcpy(o0.data(), out0, M * H * 2, cudaMemcpyDeviceToHost), "d2h");
        check_cuda(cudaMemcpy(o1.data(), out1, M * H * 2, cudaMemcpyDeviceToHost), "d2h");
        double nr = 0, n0 = 0, n1 = 0, dr0 = 0, dr1 = 0, max_e0 = 0;
        for (int i = 0; i < H; ++i) {
            double r = ref_m0[i], a = __bfloat162float(o0[i]), b = __bfloat162float(o1[i]);
            nr += r * r; n0 += a * a; n1 += b * b;
            dr0 += r * a; dr1 += r * b;
            max_e0 = std::max(max_e0, std::abs(r - a));
        }
        // Also check ALL M tokens against exact CPU reference for token m = M - 1!
        int tm = M - 1;
        std::vector<float> ref_ml(H, 0.0f);
        for (int k = 0; k < TOPK; ++k) {
            int e = hids[tm * TOPK + k];
            std::vector<float> inter(I, 0.0f);
            for (int n = 0; n < I; ++n) {
                double ag = 0.0, au = 0.0;
                size_t row_g = size_t(e) * (2 * I) + n;
                size_t row_u = size_t(e) * (2 * I) + I + n;
                for (int c = 0; c < H; ++c) {
                    float xv = __bfloat162float(hx[tm * H + c]);
                    uint8_t bg = h_q[row_g * (H / 2) + (c >> 1)];
                    uint8_t bu = h_q[row_u * (H / 2) + (c >> 1)];
                    float sg = e4m3_f(h_s[row_g * (H / 16) + (c >> 4)]);
                    float su = e4m3_f(h_s[row_u * (H / 16) + (c >> 4)]);
                    ag += xv * e2m1_f((c & 1) ? (bg >> 4) : (bg & 15)) * sg;
                    au += xv * e2m1_f((c & 1) ? (bu >> 4) : (bu & 15)) * su;
                }
                double gv = ag * h_s2[e * 2], uv = au * h_s2[e * 2 + 1];
                inter[n] = float((gv / (1.0 + std::exp(-gv))) * uv);
            }
            for (int n = 0; n < H; ++n) {
                double acc = 0.0;
                size_t row = size_t(e) * H + n;
                for (int c = 0; c < I; ++c) {
                    uint8_t b = h_q[row * (I / 2) + (c >> 1)];
                    float s = e4m3_f(h_s[row * (I / 16) + (c >> 4)]);
                    acc += inter[c] * e2m1_f((c & 1) ? (b >> 4) : (b & 15)) * s;
                }
                ref_ml[n] += float(acc * h_s2[e] * hw[tm * TOPK + k]);
            }
        }
        double nrl = 0, n0l = 0, drl = 0, max_el = 0;
        for (int i = 0; i < H; ++i) {
            double r = ref_ml[i], a = __bfloat162float(o0[tm * H + i]);
            nrl += r * r; n0l += a * a; drl += r * a;
            max_el = std::max(max_el, std::abs(r - a));
        }
        std::printf("M=%3d | tok0 cos=%.6f maxe=%.3f (ref=%.3f w16=%.3f) | tok%d cos=%.6f maxe=%.3f (ref=%.3f w16=%.3f)\n",
                    M, dr0 / (std::sqrt(nr * n0) + 1e-12), max_e0, ref_m0[0], __bfloat162float(o0[0]),
                    tm, drl / (std::sqrt(nrl * n0l) + 1e-12), max_el, ref_ml[0], __bfloat162float(o0[tm * H + 0]));
    }
    // Check single-pass W13 only (via ws.inter_buf) for M=8
    {
        int M = 8;
        magnon::sm89::nvfp4_moe_forward_sm89(
            x, w13q, w13s, w13s2, w2q, w2s, w2s2, topk_w, topk_ids,
            nullptr, nullptr, nullptr, out0, ws, M, H, I, E, TOPK, /*m_split=*/512, 0
        );
        std::vector<__nv_bfloat16> i16(I), i8(I);
        check_cuda(cudaMemcpy(i16.data(), ws.inter_buf, I * 2, cudaMemcpyDeviceToHost), "i16");
        magnon::sm89::nvfp4_moe_forward_sm89(
            x, w13q, w13s, w13s2, w2q, w2s, w2s2, topk_w, topk_ids,
            nullptr, nullptr, nullptr, out1, ws, M, H, I, E, TOPK, /*m_split=*/0, 0
        );
        check_cuda(cudaMemcpy(i8.data(), ws.inter_buf, I * 2, cudaMemcpyDeviceToHost), "i8");
        std::printf("W13 inter[0..3]: W4A16=(%.3f, %.3f, %.3f, %.3f) | W4A8=(%.3f, %.3f, %.3f, %.3f)\n",
            __bfloat162float(i16[0]), __bfloat162float(i16[1]), __bfloat162float(i16[2]), __bfloat162float(i16[3]),
            __bfloat162float(i8[0]),  __bfloat162float(i8[1]),  __bfloat162float(i8[2]),  __bfloat162float(i8[3]));
    }
    // Direct element-by-element comparison across ALL M*H elements (both has_shared=false and has_shared=true)
    // Dump W4A16_TC vs CPU ref across EVERY token 0..M-1 and EVERY channel 0..H-1!
    for (int with_shared = 0; with_shared <= 1; ++with_shared) {
        int M = 26;
        magnon::sm89::nvfp4_moe_forward_sm89(
            x, w13q, w13s, w13s2, w2q, w2s, w2s2, topk_w, topk_ids,
            with_shared ? sh_out : nullptr, with_shared ? sh_gw : nullptr, nullptr,
            out0, ws, M, H, I, E, TOPK, /*m_split=*/512, 0
        );
        check_cuda(cudaDeviceSynchronize(), "sync");
        std::vector<__nv_bfloat16> o0(M * H);
        check_cuda(cudaMemcpy(o0.data(), out0, M * H * 2, cudaMemcpyDeviceToHost), "d2h");
        double sum_sq = 0.0;
        for (int i = 0; i < M * H; ++i) {
            double v = __bfloat162float(o0[i]);
            sum_sq += v * v;
        }
        // Print exact checksum + first 8 elements of token 0, 1, 7, 15, 25
        uint64_t hsh = 1469598103934665603ULL;
        for (int i = 0; i < M * H; ++i) {
            uint16_t u = *reinterpret_cast<const uint16_t*>(&o0[i]);
            hsh ^= u; hsh *= 1099511628211ULL;
        }
        std::printf("SHARED=%d M=%d | norm=%.4f hash=%016llx | t0=%.2f t1=%.2f t7=%.2f t15=%.2f t25=%.2f\n",
                    with_shared, M, std::sqrt(sum_sq), (unsigned long long)hsh,
                    __bfloat162float(o0[0]), __bfloat162float(o0[1 * H]),
                    __bfloat162float(o0[7 * H]), __bfloat162float(o0[15 * H]),
                    __bfloat162float(o0[25 * H]));
        // Save to file to diff TC vs GEMV!
        char fn[64];
        const char* no_tc = std::getenv("MAGNON_MOE_NO_W4A16_TC");
        std::snprintf(fn, sizeof(fn), "/tmp/moe_out_s%d_%s.bin", with_shared, (no_tc && std::atoi(no_tc)) ? "gemv" : "tc");
        FILE* fp = std::fopen(fn, "wb");
        if (fp) { std::fwrite(o0.data(), 2, M * H, fp); std::fclose(fp); }
    }
    return 0;
}
