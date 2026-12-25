// SM120 regression for the opt-in Hy4 reproducibility paths. No checkpoint required.
#include "magnon/kernels/hy4_sm120.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

#ifdef MAGNON_HAS_SM120
namespace {
using namespace magnon;
using namespace magnon::sm120;
using bf16 = __nv_bfloat16;

struct Buffers {
    std::vector<void*> blocks;
    template <typename T>
    T* make(size_t n, T init = T{}) {
        T* p = nullptr;
        MAGNON_CUDA_CHECK(cudaMallocManaged(&p, n * sizeof(T)));
        blocks.push_back(p);
        std::fill_n(p, n, init);
        return p;
    }
    ~Buffers() { for (void* p : blocks) cudaFree(p); }
};

// Also run under compute-sanitizer --tool racecheck. Both kernels reuse
// block_sum_256 in a single CTA before all warps have necessarily advanced.
void check_reductions(cudaStream_t stream) {
    constexpr int D = models::HY4_HIDDEN;
    Buffers b;
    auto* kv = b.make<bf16>(2 * 5 * D, 0.f);
    std::fill_n(kv + 4 * D, D, bf16(1.f));
    auto* hashes = b.make<int64_t>(32, -1);
    hashes[0] = 0;
    auto* nk = b.make<bf16>(4 * D, 1.f);
    auto* nq = b.make<bf16>(4 * D, 1.f);
    auto* gamma = b.make<bf16>(D, 1.f);
    auto* scales = b.make<bf16>(4 * D, 0.f);
    auto* res = b.make<bf16>(8 * D, 2.f);
    auto* out = b.make<bf16>(2 * D, 0.f);
    hy4_engram_combine_sm120(kv, hashes, nk, nq, gamma, scales, res, 2, stream);
    hy4_concat_norm2_sm120(res, nk, D, res + 4 * D, nq, out, 1, D, 1e-5f, stream);
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < 8 * D; ++i)
        if (float(res[i]) != (i < 4 * D ? 2.5f : 2.f)) throw std::runtime_error("Engram combine");
    for (int i = 0; i < 2 * D; ++i)
        if (float(out[i]) != 1.f) throw std::runtime_error("concat norm");
    // Vectorized residual loads must remain aligned next to the reduction scratch.
    auto* fn = b.make<float>(4 * 4 * D);
    auto* sc = b.make<float>(1, 1.f);
    auto* bs = b.make<float>(4);
    hy4_ihc_head_norm_sm120(res, fn, sc, bs, gamma, out, 2, 1e-5f, stream);
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < 2 * D; ++i)
        if (float(out[i]) != 1.f) throw std::runtime_error("iHC head norm");
    std::puts("Engram and concat norm OK");
}

void check_moe(hal::StreamPool& streams) {
    constexpr int M = 257, D = models::HY4_LATENT_DIM, K = models::HY4_TOP_K;
    constexpr int A = M * K;
    Buffers b;
    const auto stream = streams.compute_main;
    auto* x = b.make<bf16>(M * 3072, 0.f);
    auto* lat = b.make<bf16>(M * D, 1.f);
    auto* y = b.make<bf16>(M * D);
    for (int t = 0; t < M; ++t) std::fill_n(lat + t * D, D, bf16(1.f + (t % 7) * 0.125f));

    // All tokens pick experts 15..0, with identical router weights. Expert
    // scales decrease with rank so a group-order write is observable.
    models::Hy4MoeWeights w;
    w.gate_w = b.make<bf16>(512 * 3072, 0.f);
    auto* bias = b.make<float>(512);
    auto* scale = b.make<float>(512);
    for (int e = 0; e < K; ++e) {
        bias[e] = e + 1.f;
        scale[e] = (1.f + e / 16.f) / D;
    }
    w.gate_bias = bias;
    w.w13_qdata = b.make<uint8_t>(K * 3072 * 768, 0x22);
    w.w2_qdata = b.make<uint8_t>(K * D * 768, 0x22);
    w.w13_scale = b.make<uint8_t>(K * 3072 * 96, 0x38);
    w.w2_scale = b.make<uint8_t>(K * D * 96, 0x38);
    w.w13_scale2 = b.make<float>(512, 1.f / D);
    w.w2_scale2 = scale;
    w.w13_input_scale = w.w2_input_scale = b.make<float>(512, 1.f);
    Hy4MoeScratch s;
    s.router_logits = b.make<bf16>(M * 512, 0.f);
    s.topk_ids = b.make<int>(A);
    s.topk_weights = b.make<float>(A);
    s.exp_counts = b.make<int>(512);
    s.exp_offsets = b.make<int>(513);
    s.exp_cursors = b.make<int>(512);
    s.sorted_tok = b.make<int>(A);
    s.sorted_w = b.make<float>(A);
    s.active_exps = b.make<int>(512);
    s.num_active = b.make<int>(1);
    s.x_fp4_q = b.make<uint8_t>(A * 768);
    s.x_fp4_sf = b.make<uint8_t>(A * 96);
    s.mid_fp4_q = b.make<uint8_t>(A * 768);
    s.mid_fp4_sf = b.make<uint8_t>(A * 96);
    s.routed_f32 = b.make<float>(M * D);
    s.tile_expert = b.make<int>(A);
    s.tile_m_off = b.make<int>(A);
    s.num_tiles = b.make<int>(1);
    s.sorted_route = b.make<int>(A);
    s.w2_partials = b.make<float>(A * D);

    for (int t : {1, 2, 8, 16, 17, 128, 256, M}) {
        auto atomic = s;
        atomic.sorted_route = nullptr;
        atomic.w2_partials = nullptr;
        atomic.routed_f32 = b.make<float>(t * D);
        hy4_latent_moe_routed_sm120(streams, x, lat, w, y, t, false, atomic, stream);
        MAGNON_CUDA_CHECK(cudaMemsetAsync(s.w2_partials, 0xff, t * K * D * sizeof(float), stream));
        hy4_latent_moe_routed_sm120(streams, x, lat, w, y, t, false, s, stream);
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int i = 0; i < t * D; ++i) {
            auto* row = s.w2_partials + (i / D) * K * D + i % D;
            float ref = 0.f;
            for (int k = 0; k < K; ++k) {
                if (k && !(row[k * D] < row[(k - 1) * D])) throw std::runtime_error("W2 rank");
                ref += row[k * D];
            }
            if (!(ref > 0 && std::isfinite(ref) && ref == s.routed_f32[i] &&
                  float(bf16(ref)) == float(y[i]) && std::abs(atomic.routed_f32[i] - ref) < 2e-6f * ref))
                throw std::runtime_error("W2 ordered FP32 sum, BF16 cast or atomic parity");
        }
        if (t == 1) {
            MAGNON_CUDA_CHECK(cudaMemsetAsync(s.routed_f32, 0xff, D * sizeof(float), stream));
            hy4_latent_moe_routed_m1_prerouted_sm120(lat, w, s, stream);
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int i = 0; i < D; ++i)
                if (float(bf16(s.routed_f32[i])) != float(y[i])) throw std::runtime_error("prerouted W2");
        }
        std::printf("W2 T=%d OK\n", t);
    }
}

void check_dsa(cudaStream_t stream) {
    constexpr int R = 8, pages = 1024, groups = pages * 4;
    Buffers b;
    auto* pos = b.make<int>(R);
    const int positions[R] = {-1, 0, 2047, 2048, 2049, 2050, 8199, 16383};
    std::copy_n(positions, R, pos);
    auto* pt = b.make<int>(pages);
    for (int p = 0; p < pages; ++p) pt[p] = (p * 37 + 9) % pages;
    auto* slots = b.make<int>(R * 2048);
    auto* len = b.make<int>(R);
    auto* scores = b.make<float>(R * groups);
    auto* keys = b.make<uint8_t>(groups * 128, 0x38);
    auto* scales = b.make<float>(groups);
    auto* q = b.make<bf16>(R * 16 * 128, 1.f);
    auto* khw = b.make<bf16>(R * 144, 1.f);
    auto* rs = b.make<int>(R);
    auto* q8 = b.make<uint8_t>(R * 16 * 128);
    auto* weight = b.make<float>(R * 16);
    for (bool tied : {true, false}) {
        for (int g = 0; g < groups; ++g) scales[g] = tied ? 1.f : 1.f + float(g % 39);
        hy4_indexpool_select_sm120(q, khw, pos, rs, pt, pages, keys, scales, q8, weight, scores,
                                   slots, len, R, pages * 16, stream, true, nullptr, 0, nullptr, nullptr, true);
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int r = 0; r < R; ++r) {
            const int upper = std::max(0, pos[r]) / 4;
            const auto* score = reinterpret_cast<const uint16_t*>(scores) + r * groups;
            std::vector<int> ids(upper);
            std::iota(ids.begin(), ids.end(), 0);
            if (upper > 511) {
                std::stable_sort(ids.begin(), ids.end(), [&](int a, int c) { return score[a] > score[c]; });
                ids.resize(511);
                const auto cutoff = score[ids.back()];
                std::sort(ids.begin(), std::find_if(ids.begin(), ids.end(),
                          [&](int g) { return score[g] == cutoff; }));
            }
            std::vector<int> expected;
            auto add = [&](int i) { expected.push_back(pt[i / 16] * 16 + i % 16); };
            for (int g : ids) for (int j = 0; j < 4; ++j) add(g * 4 + j);
            for (int i = upper * 4; i <= pos[r]; ++i) add(i);
            if (len[r] != int(expected.size())) throw std::runtime_error("DSA length");
            expected.resize(2048, -1);
            if (!std::equal(expected.begin(), expected.end(), slots + r * 2048))
                throw std::runtime_error("DSA cutoff, tie order, causal tail or padding");
        }
        std::printf("DSA tied=%d OK\n", tied);
    }
}
} // namespace
#endif

int main() {
#ifdef MAGNON_HAS_SM120
    cudaDeviceProp prop{};
    MAGNON_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0) return 0;
    magnon::hal::StreamPool streams;
    streams.init();
    check_reductions(streams.compute_main);
    check_moe(streams);
    check_dsa(streams.compute_main);
    streams.destroy();
#endif
}
