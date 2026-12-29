// Check complete HY4 rows against independent BF16 host groups, including exact capacity boundaries.
#include "magnon/kv/tiered_sparse_kv.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef MAGNON_HAS_SM120
namespace {
using namespace magnon::kv;
constexpr int stride = 2048;
constexpr int pages = 8193; // 32,772 groups
constexpr int max_rows = 100;

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

struct Fixture {
    std::vector<void*> blocks;
    template<class T>
    T* allocate(size_t count = 1) {
        T* p = nullptr;
        check(cudaMallocManaged(&p, count * sizeof(T)));
        blocks.push_back(p);
        check(cudaMemset(p, 0, count * sizeof(T)));
        return p;
    }

    Hy4TieredLayerDev layer{};
    Hy4TieredScratchDev scratch{};
    int* pt = allocate<int>(2 * pages);
    int* selected = allocate<int>(max_rows * stride);
    int* resolved = allocate<int>(max_rows * stride);
    int* lengths = allocate<int>(max_rows);
    int* requests = allocate<int>(max_rows);

    Fixture() {
        constexpr int hot = 16384 + 512, capacity = 32768;
        layer.dsa_kv_slab = allocate<__nv_bfloat16>((hot + capacity + 16) * HY4_GRP_ELEMS);
        layer.dir = allocate<uint32_t>(4 * pages);
        layer.max_host_groups = 4 * pages;
        layer.slot_owner_gid = allocate<int>(hot);
        layer.slot_pin_step = allocate<uint32_t>(hot);
        layer.slot_freq = allocate<uint8_t>(hot);
        layer.slot_owner_req = allocate<int>(hot);
        layer.clock_hand = allocate<uint32_t>();
        layer.req_hot_counts = allocate<int>(2);
        check(cudaHostAlloc(&layer.h_host_kv, 4 * pages * HY4_GRP_RAW_BYTES, cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&layer.d_host_kv_uva, layer.h_host_kv, 0));

        scratch.d_dma_offsets = allocate<uint32_t>(capacity);
        scratch.miss_gids = allocate<int>(capacity);
        scratch.miss_req_slots = allocate<int>(capacity);
        scratch.miss_dst_slots = allocate<int>(capacity);
        scratch.num_misses = allocate<uint32_t>();
        scratch.num_hits = allocate<uint32_t>();
        scratch.num_evicts = allocate<uint32_t>();
        scratch.num_overflows = allocate<uint32_t>();
        scratch.ov_cursor = allocate<uint32_t>();
        scratch.step_counter = allocate<uint32_t>();
        scratch.error_flags = layer.error_flags = allocate<uint32_t>();
        scratch.cum_stats = allocate<uint64_t>(16);
        scratch.trace_stats = true;
        check(cudaDeviceSynchronize());

        for (int p = 0; p < pages; ++p)
            pt[p] = pt[pages + p] = (p * 37 + 11) % pages;
        auto* raw = reinterpret_cast<uint16_t*>(layer.h_host_kv);
        for (int g = 0; g < pages * 4; ++g)
            for (int i = 0; i < HY4_GRP_ELEMS; ++i)
                raw[g * HY4_GRP_ELEMS + i] = static_cast<uint16_t>(g * 7919 + i * 17);
    }

    ~Fixture() {
        check(cudaFreeHost(layer.h_host_kv));
        for (auto* p : blocks) check(cudaFree(p));
    }

    void reset(int hot, int transient, int misses) {
        layer.hot_cap = hot;
        layer.decode_hot_cap = 7 * hot / 8;
        layer.tail_tok_base = hot * 4;
        layer.verify_tok_base = layer.tail_tok_base + 16;
        layer.overflow_tok_base = layer.verify_tok_base + 32;
        layer.overflow_cap = transient;
        scratch.max_misses = misses;
        *scratch.step_counter = 0;
        *scratch.error_flags = 0;
        std::fill_n(scratch.cum_stats, 16, 0ull);
        std::fill_n(layer.req_hot_counts, 2, 0);
        hy4_tiered_layer_reset_sm120(layer, nullptr);
        check(cudaDeviceSynchronize());
    }

    int disjoint(int n, int width = 511) {
        const int rows = (n + width - 1) / width;
        for (int r = 0; r < rows; ++r) {
            requests[r] = r % 2;
            lengths[r] = std::min(width, n - r * width) * 4;
            for (int i = 0; i < lengths[r]; ++i)
                selected[r * stride + i] = 4 * r * width + i;
        }
        return rows;
    }

    bool resolve(int rows, int policy, int expected_misses, int expected_hits,
                 unsigned expected_error = 0, int first_row = 0, uint8_t* dma = nullptr) {
        auto& ld = layer;
        auto& sc = scratch;
        int* topk = selected + first_row * stride;
        hy4_tiered_pin_and_collect_sm120(ld, sc, topk, lengths + first_row, stride, pt, pages,
            requests + first_row, nullptr, 16 * pages, rows, policy, true, nullptr);
        if (dma) {
            hy4_tiered_alloc_victims_only_sm120(ld, sc, 2, policy, true, nullptr);
            check(cudaDeviceSynchronize());
            if (*sc.num_misses != unsigned(expected_misses)) return false;
            for (int i = 0; i < expected_misses; ++i) {
                const int g = sc.miss_gids[i];
                if (g < 0 || g >= ld.max_host_groups) return false;
                std::memcpy(dma + i * HY4_GRP_RAW_BYTES, ld.h_host_kv + g * HY4_GRP_RAW_BYTES,
                            HY4_GRP_RAW_BYTES);
            }
            hy4_tiered_unpack_dma_sm120(ld, sc, dma, nullptr, expected_misses, false,
                expected_misses * HY4_GRP_RAW_BYTES, nullptr);
        } else {
            hy4_tiered_alloc_and_fetch_uva_sm120(ld, sc, 256, 2, policy, false, true, nullptr);
        }
        hy4_tiered_remap_slots_sm120(ld, topk, lengths + first_row, stride, pt, pages, requests + first_row,
            nullptr, 0, nullptr, 16 * pages, resolved + first_row * stride, rows, 0, nullptr);
        check(cudaDeviceSynchronize());

        // Read every selected token after all allocations, before any transient slot can be released.
        const int cap = ld.overflow_tok_base + ld.overflow_cap * 4;
        int missing = 0, wrong = 0;
        for (int r = first_row; r < first_row + rows; ++r) {
            for (int i = 0; i < stride; ++i) {
                const int k = r * stride + i;
                const int slot = resolved[k];
                if (i >= lengths[r]) {
                    if (slot != -1) ++wrong;
                    continue;
                }
                if (slot == -1) {
                    ++missing;
                    continue;
                }
                if (slot < 0 || slot >= cap || (slot >= ld.tail_tok_base && slot < ld.overflow_tok_base)) {
                    ++wrong;
                    continue;
                }
                const int t = selected[k];
                const int src = pt[requests[r] * pages + t / 16] * 16 + t % 16;
                if (std::memcmp(ld.dsa_kv_slab + slot * HY4_TOK_DIM,
                                ld.h_host_kv + src * HY4_TOK_DIM * 2, HY4_TOK_DIM * 2))
                    ++wrong;
            }
        }
        hy4_tiered_clear_overflow_dir_sm120(ld, sc, nullptr);
        check(cudaDeviceSynchronize());
        bool clean = true;
        for (int g = 0; g < ld.max_host_groups; ++g) {
            const uint32_t slot = ld.dir[g];
            if (slot != DIR_INVALID &&
                (slot >= static_cast<uint32_t>(ld.hot_cap) || ld.slot_owner_gid[slot] != g))
                clean = false;
        }
        const unsigned error = *sc.error_flags;
        // Underprovisioned calls must fail explicitly. They may leave invalid slots, never aliases.
        const bool guarded = expected_error ? ((error & expected_error) && missing > 0)
                                            : (!error && !missing);
        const bool ok = guarded && !wrong && clean && *sc.num_hits == unsigned(expected_hits)
            && *sc.num_misses == unsigned(expected_misses);
        std::printf("%s S%d/E%d hot=%d transient=%d queue=%d hits=%u misses=%u overflow=%u "
                    "missing_tokens=%d wrong_tokens=%d clean=%d error=0x%x\n",
                    ok ? "PASS" : "FAIL", dma ? 2 : 1, policy + 1, ld.hot_cap, ld.overflow_cap, sc.max_misses,
                    *sc.num_hits, *sc.num_misses, *sc.num_overflows, missing, wrong, int(clean), error);
        return ok;
    }
};

bool test_capacity(Fixture& f) {
    bool ok = true;
    for (int n : {16383, 16384, 16385}) {
        f.reset(16896, 2048, 16384);
        ok &= f.resolve(f.disjoint(n), 0, n, 0, n > 16384 ? HY4_QUEUE_FULL : 0u);
    }
    auto* bounce = f.allocate<uint8_t>(2049 * HY4_GRP_RAW_BYTES);
    check(cudaDeviceSynchronize());
    for (bool dma : {false, true}) {
        for (int n : {2047, 2048, 2049}) {
            f.reset(512, 2048, 16384);
            std::fill_n(f.layer.slot_pin_step, 512, 1u); // simulate no available hot slots
            ok &= f.resolve(f.disjoint(n), 0, n, 0, n > 2048 ? HY4_TRANSIENT_FULL : 0u,
                            0, dma ? bounce : nullptr);
        }
    }
    for (int policy : {0, 1, 2}) {
        f.reset(policy == 2 ? 4096 : 512, 2048, 16384);
        ok &= f.resolve(f.disjoint(6 * 511), policy, 6 * 511, 0, HY4_TRANSIENT_FULL);
    }
    f.reset(4096, 2048, 16384);
    ok &= f.resolve(f.disjoint(13 * 511), 0, 13 * 511, 0, HY4_TRANSIENT_FULL);

    // Resolve the same selections in whole-row subbatches, including 64 full rows and a tail.
    for (int n : {2049, 6 * 511, 13 * 511, 16385, 33 * 511, 64 * 511, 32767, 32768, 32769}) {
        const int capacity = n < 16384 ? 2048 : 32768;
        f.reset(512, capacity, capacity);
        const int width = n >= 32767 ? HY4_GROUPS_PER_ROW : 511;
        const int rows = f.disjoint(n, width);
        // Both page tables are identical here. Check the fast-path decision
        // independently of its bounded row fallback, including cap + 1.
        hy4_tiered_count_prefill_misses_sm120(f.layer, f.scratch, f.selected, f.lengths,
                                               stride, f.pt, 16 * pages, rows, nullptr);
        check(cudaDeviceSynchronize());
        if (*f.scratch.num_misses != unsigned(n)) return false;
        const int step = capacity / HY4_GROUPS_PER_ROW;
        for (int r = 0; r < rows; r += step) {
            const int count = std::min(rows - r, step);
            const int misses = std::min(n - r * width, count * width);
            ok &= f.resolve(count, 0, misses, 0, 0, r);
        }
    }

    // The active prefill row can see only a prefix of an already committed
    // cold group. The last 1..3 tokens still require one more directory pin.
    for (int n : {1, 2, 3}) {
        f.reset(512, 2048, 16384);
        f.disjoint(2);
        f.lengths[0] = 4 + n;
        ok &= f.resolve(1, 0, 2, 0);
    }

    // One hot and one cold group, shared across requests. Count hits and misses separately.
    f.reset(512, 2048, 16384);
    ok &= f.resolve(f.disjoint(1), 0, 1, 0);
    std::fill_n(f.scratch.cum_stats, 16, 0ull);
    for (int r = 0; r < max_rows; ++r) {
        f.requests[r] = r % 2;
        f.lengths[r] = 8;
        for (int i = 0; i < 8; ++i) f.selected[r * stride + i] = i;
    }
    hy4_tiered_count_prefill_misses_sm120(f.layer, f.scratch, f.selected, f.lengths,
                                           stride, f.pt, 16 * pages, max_rows, nullptr);
    check(cudaDeviceSynchronize());
    if (*f.scratch.num_misses != 1) return false;
    ok &= f.resolve(max_rows, 0, 1, 100);
    if (f.scratch.cum_stats[11] != 1 || f.scratch.cum_stats[12] != 200) {
        std::fprintf(stderr, "FAIL: expected 1 unique hot group among 200 references\n");
        ok = false;
    }
    *f.scratch.step_counter = 0xfffffffeu;
    ok &= f.resolve(max_rows, 0, 0, 200);
    ok &= f.resolve(max_rows, 0, 0, 200);
    return ok;
}

// Replay identical graphs with changing committed lengths, hit/miss patterns and
// padding. Include a slice starting in the middle of a verify request.
bool test_graph_rows(Fixture& f) {
    constexpr int rows = 564, pitch = 8;
    auto* req = f.allocate<int>(rows);
    auto* committed = f.allocate<int>(rows);
    auto* len = f.allocate<int>(rows);
    auto* logical = f.allocate<int>(rows * pitch);
    auto* out = f.allocate<int>(rows * pitch);
    check(cudaDeviceSynchronize());
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto& ld = f.layer;
    auto& sc = f.scratch;
    for (const int n : {1, 4, 8, 9, 16, 32, 64, 72, 128, 256, 512, 564}) {
        f.reset(2048, 24576, 24576);
        ld.overflow_tok_base = ld.verify_tok_base + 256;
        const int w = n >= 8 && n % 8 == 0 && n <= 256 ? 8 : 0;
        const int limit = n <= 32 ? 5 : 48;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < n; i += limit) {
            const int count = std::min(limit, n - i);
            hy4_tiered_pin_and_collect_sm120(ld, sc, logical + i * pitch, len + i, pitch,
                f.pt, pages, req + i, committed + i, 0, count, 0, false, stream);
            hy4_tiered_alloc_and_fetch_uva_sm120(ld, sc, 32, 2, 0, false, false, stream);
            hy4_tiered_remap_slots_sm120(ld, logical + i * pitch, len + i, pitch,
                f.pt, pages, req + i, nullptr, 0, committed + i, 0, out + i * pitch,
                count, w, stream, i);
            hy4_tiered_clear_overflow_dir_sm120(ld, sc, stream);
        }
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int edge : {255, 2044, 8192, 32768, 131072, 524288}) {
            for (int delta : {-1, 0, 1}) {
                const int group = edge % 37 + (delta == 1);
                for (int r = 0; r < n; ++r) {
                    req[r] = (r / 8) % 2;
                    committed[r] = edge + delta - (w ? w : 1);
                    len[r] = (r == n - 1 && delta == 0) ? 0 : 4 + (w != 0);
                    for (int j = 0; j < 4; ++j) logical[r * pitch + j] = group * 4 + j;
                    logical[r * pitch + 4] = committed[r] + r % 8;
                }
                check(cudaGraphLaunch(exec, stream));
                check(cudaStreamSynchronize(stream));
                if (*sc.error_flags) return false;
                const int gid = f.pt[group / 4] * 4 + group % 4;
                for (int r = 0; r < n; ++r) {
                    for (int j = 0; j < pitch; ++j) {
                        int z = out[r * pitch + j];
                        if (j >= len[r]) {
                            if (z != -1) return false;
                        } else if (j == 4) {
                            if (z != ld.verify_tok_base + r) return false;
                        } else if (z < 0 || z >= ld.tail_tok_base ||
                                   std::memcmp(ld.dsa_kv_slab + z * HY4_TOK_DIM,
                                               ld.h_host_kv + (gid * 4 + j) * HY4_TOK_DIM * 2,
                                               HY4_TOK_DIM * 2)) {
                            return false;
                        }
                    }
                }
            }
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    check(cudaStreamDestroy(stream));
    std::puts("PASS CUDA graph row mapping, 12 shapes x 18 length cases");
    return true;
}

// Independent CPU history for two out-of-order request slots. Each proposed token
// has a distinct bit pattern, even if an earlier rejection reused its position.
bool test_verify(Fixture& f, int seed) {
    constexpr int pitch = 32;
    auto& ld = f.layer;
    auto& sc = f.scratch;
    auto* states = f.allocate<int>(16);
    auto* committed = f.allocate<int>(16);
    auto* past = f.allocate<int>(2);
    auto* req = f.allocate<int>(2);
    auto* state = f.allocate<int>(2);
    auto* accept = f.allocate<int>(2);
    check(cudaDeviceSynchronize());
    f.reset(4, 32, 32);

    auto* slab = reinterpret_cast<uint16_t*>(ld.dsa_kv_slab);
    auto host = [&](int b, int t) {
        int p = f.pt[req[b] * pages + t / 16] * 16 + t % 16;
        return reinterpret_cast<uint16_t*>(ld.h_host_kv) + p * HY4_TOK_DIM;
    };
    auto tail = [&](int b, int t) {
        return slab + (ld.tail_tok_base + state[b] * 4 + t % 4) * HY4_TOK_DIM;
    };
    auto matches = [](const uint16_t* p, uint16_t tag) {
        return std::all_of(p, p + HY4_TOK_DIM, [tag](uint16_t v) { return v == tag; });
    };
    std::mt19937 rng(seed);
    std::vector<uint16_t> gold[2];
    for (int p = 0; p < 1024; ++p) f.pt[pages + p] = f.pt[4096 + p];
    for (int b = 0; b < 2; ++b) {
        req[b] = 1 - b;
        state[b] = b + 2;
        past[b] = seed + 2 * b;
        for (int t = 0; t < past[b]; ++t) {
            gold[b].push_back(30000 + b * 4096 + t);
            auto* dst = t < (past[b] & ~3) ? host(b, t) : tail(b, t);
            std::fill_n(dst, HY4_TOK_DIM, gold[b].back());
        }
        for (int t = past[b] & ~3; t < past[b] + 8016; ++t)
            std::fill_n(host(b, t), HY4_TOK_DIM, 0xffff);
    }

    for (int step = 0; step < 1000; ++step) {
        auto fail = [&](const char* what) {
            std::fprintf(stderr, "FAIL: seed=%d step=%d %s\n", seed, step, what);
            return false;
        };
        const bool w1 = step % 17 == 16;
        for (int b = 0; b < 2; ++b) {
            accept[b] = w1 ? 1 : 1 + rng() % 8;
            const int end = past[b] & ~3;
            for (int w = 0; w < (w1 ? 1 : 8); ++w) {
                const int r = b * 8 + w;
                auto* dst = w1 ? tail(b, past[b]) : slab + (ld.verify_tok_base + r) * HY4_TOK_DIM;
                gold[b].push_back(1 + step * 16 + r);
                std::fill_n(dst, HY4_TOK_DIM, gold[b].back());
                f.requests[r] = req[b];
                states[r] = state[b];
                committed[r] = past[b];
                // Select an older group and the latest complete group, tail and visible draft prefix.
                const int older = 4 * (rng() % (end / 4 - 1));
                int* row = f.selected + r * pitch;
                for (int i = 0; i < 4; ++i) row[i] = older + i;
                f.lengths[r] = 4;
                for (int t = end - 4; t <= past[b] + w; ++t) row[f.lengths[r]++] = t;
            }
        }
        if (w1) {
            hy4_tiered_commit_decode_w1_sm120(ld, sc, past, req, state, f.pt, pages,
                2, true, false, nullptr, nullptr, 0, nullptr);
        } else {
            hy4_tiered_pin_and_collect_sm120(ld, sc, f.selected, f.lengths, pitch, f.pt, pages,
                f.requests, committed, 0, 16, 0, false, nullptr);
            hy4_tiered_alloc_and_fetch_uva_sm120(ld, sc, 32, 2, 0, false, false, nullptr);
            for (int r = 0; r < 16; r += 4) {
                hy4_tiered_remap_slots_sm120(ld, f.selected + r * pitch, f.lengths + r, pitch,
                    f.pt, pages, f.requests + r, states + r, 0, committed + r, 0,
                    f.resolved + r * pitch, 4, 8, nullptr, r);
            }
            check(cudaDeviceSynchronize());
            for (int r = 0; r < 16; ++r) {
                for (int i = 0; i < pitch; ++i) {
                    const int slot = f.resolved[r * pitch + i];
                    if (i >= f.lengths[r]) {
                        if (slot != -1) return fail("unmasked padding");
                    } else if (slot < 0 || slot >= ld.overflow_tok_base + ld.overflow_cap * 4
                               || !matches(slab + slot * HY4_TOK_DIM, gold[r / 8][f.selected[r * pitch + i]])) {
                        return fail("wrong past/tail/draft bytes");
                    }
                }
            }
            hy4_tiered_clear_overflow_dir_sm120(ld, sc, nullptr);
            hy4_tiered_commit_verify_w8_sm120(ld, sc, past, req, state, accept, sizeof(int),
                f.pt, pages, 2, 8, true, false, nullptr, nullptr, 0, nullptr);
        }
        check(cudaDeviceSynchronize());
        if (*sc.error_flags) return fail("unexpected capacity error");
        for (int b = 0; b < 2; ++b) {
            const int end = past[b] + accept[b];
            gold[b].resize(end);
            for (int t = past[b] & ~3; t < end; ++t) {
                const auto* dst = t < (end & ~3) ? host(b, t) : tail(b, t);
                if (!matches(dst, gold[b][t])) return fail("commit changed accepted bytes");
            }
            if (!matches(host(b, end & ~3), 0xffff)) return fail("published incomplete group");
            past[b] = end;
        }
    }
    std::printf("PASS S1/E1 seed=%d two requests, 1000 W1/W8 steps, partial accepts and four-row remaps\n", seed);
    return true;
}
} // namespace
#endif

int main() {
#ifdef MAGNON_HAS_SM120
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0));
    if (props.major >= 12) {
        Fixture f;
        bool ok = test_capacity(f);
        ok &= test_graph_rows(f);
        for (int seed : {15, 511, 2047}) ok &= test_verify(f, seed);
        return ok ? 0 : 1;
    }
#endif
    std::puts("Skipping HY4 capacity tests (SM120 required)");
    return 0;
}
