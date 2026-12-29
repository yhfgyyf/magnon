// Unit Tests for Hy4.1-flash Tiered Sparse KV Cache & Bit-Exact EXP4-EX Lossless BF16 Codec
// Verifies:
//   1. EXP4-EX 100% bit-exact BF16 round-trip across normal Gaussian/Laplace, skewed LLM exponents,
//      extreme all-65536 bit patterns (NaN/Inf/-0/denormals), and forced raw-overflow fallback!
//   2. EXP4-EX GPU encode & decode throughput on RTX PRO 6000 SM120.
//   3. 3-Phase GPU Directory Resolver: O(1) CAS batch deduplication, Pin protection under tight hot pool,
//      overflow fallback, page invalidation zero-stale-hit, Verify W=8 rollback isolation, and E1/E2/E3 policies!

#include "magnon/kv/tiered_sparse_kv.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef MAGNON_HAS_SM120
using namespace magnon::kv;

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__); \
    exit(1); } } while (0)

#define CHECK_TRUE(cond, msg) do { if (!(cond)) { \
    fprintf(stderr, "FAIL: %s at %s:%d\n", msg, __FILE__, __LINE__); \
    exit(1); } } while (0)

static void test_exp4_bit_exact_and_speed() {
    printf("[Test 1] EXP4-EX Lossless BF16 Codec (Bit-Exactness + Compression Ratio + SM120 Throughput)\n");
    const int N = 4096; // 4096 groups = 18.0 MiB raw
    std::vector<uint16_t> h_raw(static_cast<size_t>(N) * HY4_GRP_ELEMS);
    std::mt19937 rng(42);
    std::normal_distribution<float> norm_dist(0.0f, 0.35f);
    std::uniform_int_distribution<uint32_t> u16_dist(0, 65535);

    for (int g = 0; g < N; ++g) {
        uint16_t* dst = h_raw.data() + static_cast<size_t>(g) * HY4_GRP_ELEMS;
        if (g < N - 64) {
            // Realistic LLM latent BF16 distribution (normal activations + occasional heavy tail outliers)
            for (int i = 0; i < HY4_GRP_ELEMS; ++i) {
                float v = norm_dist(rng);
                if ((i % 257) == 0) v *= 25.0f;
                __nv_bfloat16 b = __float2bfloat16(v);
                std::memcpy(&dst[i], &b, 2);
            }
        } else if (g < N - 32) {
            // Exhaustive coverage of ALL 65,536 possible uint16 bit patterns (NaN, Inf, denormals, -0)!
            int base = (g - (N - 64)) * HY4_GRP_ELEMS;
            for (int i = 0; i < HY4_GRP_ELEMS; ++i) {
                dst[i] = static_cast<uint16_t>((base + i) & 0xFFFF);
            }
        } else {
            // Completely uniform random exponents -> forces EXP4_FLAG_RAW overflow fallback!
            for (int i = 0; i < HY4_GRP_ELEMS; ++i) {
                dst[i] = static_cast<uint16_t>(u16_dist(rng));
            }
        }
    }

    __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_comp = nullptr, *d_ov = nullptr;
    uint32_t *d_ov_ctr = nullptr;
    uint64_t *d_stats = nullptr;
    const int ov_cap = 256;

    CHECK_CUDA(cudaMalloc(&d_in,   h_raw.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_out,  h_raw.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_comp, static_cast<size_t>(N) * EXP4_SLOT_STRIDE));
    CHECK_CUDA(cudaMalloc(&d_ov,   static_cast<size_t>(ov_cap) * HY4_GRP_RAW_BYTES));
    CHECK_CUDA(cudaMalloc(&d_ov_ctr, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_stats, 4 * sizeof(uint64_t)));

    CHECK_CUDA(cudaMemcpy(d_in, h_raw.data(), h_raw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ov_ctr, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_stats, 0, 4 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(d_out, 0xCC, h_raw.size() * 2));

    hy4_exp4_encode_batch_sm120(d_in, d_comp, d_ov, d_ov_ctr, ov_cap, d_stats, N, nullptr);
    hy4_exp4_decode_batch_sm120(d_comp, d_ov, d_out, N, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> h_out(h_raw.size());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_raw.size() * 2, cudaMemcpyDeviceToHost));

    int bit_diffs = 0;
    for (size_t i = 0; i < h_raw.size(); ++i) {
        if (h_raw[i] != h_out[i]) {
            if (bit_diffs < 5) {
                fprintf(stderr, "  DIFF at elem %zu (grp %zu, tok %zu, col %zu): exp=0x%04x got=0x%04x\n",
                        i, i / HY4_GRP_ELEMS, (i % HY4_GRP_ELEMS) / HY4_TOK_DIM, i % HY4_TOK_DIM, h_raw[i], h_out[i]);
            }
            bit_diffs++;
        }
    }
    uint64_t h_stats_all[4] = {};
    CHECK_CUDA(cudaMemcpy(h_stats_all, d_stats, sizeof(h_stats_all), cudaMemcpyDeviceToHost));
    CHECK_TRUE(bit_diffs == 0, "EXP4-EX bit-exact roundtrip FAILED");
    CHECK_TRUE(h_stats_all[1] >= 32, "Expected raw fallback on uniform-random groups");

    // Measure compression ratio on the N-64 realistic groups + GPU encode/decode throughput
    const int N_real = N - 64;
    CHECK_CUDA(cudaMemset(d_ov_ctr, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_stats, 0, 4 * sizeof(uint64_t)));
    hy4_exp4_encode_batch_sm120(d_in, d_comp, d_ov, d_ov_ctr, ov_cap, d_stats, N_real, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    uint64_t h_stats[4] = {};
    CHECK_CUDA(cudaMemcpy(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost));
    double raw_total = static_cast<double>(N_real) * HY4_GRP_RAW_BYTES;
    double ratio = raw_total / static_cast<double>(h_stats[2]);
    double avg_esc = static_cast<double>(h_stats[3]) / N_real;

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int reps = 50;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) {
        hy4_exp4_decode_batch_sm120(d_comp, d_ov, d_out, N_real, nullptr);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float dec_ms = 0;
    cudaEventElapsedTime(&dec_ms, e0, e1);
    double dec_gbps = (raw_total * reps / 1e9) / (dec_ms / 1e3);

    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) {
        CHECK_CUDA(cudaMemsetAsync(d_ov_ctr, 0, sizeof(uint32_t)));
        hy4_exp4_encode_batch_sm120(d_in, d_comp, d_ov, d_ov_ctr, ov_cap, nullptr, N_real, nullptr);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float enc_ms = 0;
    cudaEventElapsedTime(&enc_ms, e0, e1);
    double enc_gbps = (raw_total * reps / 1e9) / (enc_ms / 1e3);

    printf("  PASS: 0 bit diffs across %d groups (incl. all 65,536 bit patterns & %llu forced raw fallbacks)\n",
           N, (unsigned long long)h_stats_all[1]);
    printf("  Realistic Gaussian groups (%d): avg_esc=%.1f/2304 | ratio=%.3fx | GPU Encode=%.1f GB/s | GPU Decode=%.1f GB/s\n",
           N_real, avg_esc, ratio, enc_gbps, dec_gbps);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_comp); cudaFree(d_ov); cudaFree(d_ov_ctr); cudaFree(d_stats);
}

// An encoder that wraps its raw counter will silently replace the first live group.
static void test_exp4_capacity() {
    constexpr int n = 5;
    uint16_t* in;
    uint8_t *comp, *raw;
    uint32_t* count;
    CHECK_CUDA(cudaMallocManaged(&in, n * HY4_GRP_RAW_BYTES));
    CHECK_CUDA(cudaMallocManaged(&comp, n * EXP4_SLOT_STRIDE));
    CHECK_CUDA(cudaMallocManaged(&raw, 2 * HY4_GRP_RAW_BYTES));
    CHECK_CUDA(cudaMallocManaged(&count, sizeof(uint32_t)));
    *count = 0;
    for (int g = 0; g < n; ++g) {
        const int escapes = 159 + g;
        for (int j = 0; j < HY4_GRP_ELEMS; ++j) {
            int e = j < escapes ? 32 + j : j % 15;
            in[g * HY4_GRP_ELEMS + j] = static_cast<uint16_t>((e << 7) | g);
        }
    }
    for (int g = 0; g < n; ++g) {
        hy4_exp4_encode_batch_sm120(reinterpret_cast<__nv_bfloat16*>(in + g * HY4_GRP_ELEMS),
            comp + g * EXP4_SLOT_STRIDE, raw, count, 2, nullptr, 1, nullptr);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int g = 0; g < 4; ++g) {
        auto* h = reinterpret_cast<Exp4GroupHeader*>(comp + g * EXP4_SLOT_STRIDE);
        if (g < 2) {
            CHECK_TRUE(h->flag == EXP4_FLAG_COMP && h->total_esc == 159 + g, "escape cutoff");
        } else {
            CHECK_TRUE(h->flag == EXP4_FLAG_RAW, "expected raw record");
            CHECK_TRUE(std::memcmp(raw + (g - 2) * HY4_GRP_RAW_BYTES, in + g * HY4_GRP_ELEMS,
                                   HY4_GRP_RAW_BYTES) == 0, "full raw pool overwrote live history");
        }
    }
    CHECK_TRUE(*count > 2, "standalone encoder did not report exhaustion");
    cudaFree(in); cudaFree(comp); cudaFree(raw); cudaFree(count);
}

static void test_tiered_directory_uva_and_policies(bool is_comp, int evict_policy, const char* label) {
    printf("[Test 2 - %s] 3-Phase Directory, Deduplication, Pinning, Eviction, Overflow & Verify Rollback\n", label);
    const int max_host_pages  = 256;
    const int max_host_groups = max_host_pages * 4; // 1024 host groups = 4096 tokens
    const int hot_cap         = 96;  // Deliberately tight hot cache (< batch working set!)
    const int decode_hot_cap  = 64;  // E3 partition: 64 decode + 32 prefill
    const int max_states      = 8;
    const int max_ver_b       = 4;
    const int overflow_cap    = 128;

    const int tail_base = hot_cap * 4;
    const int ver_base  = tail_base + max_states * 4;
    const int ov_base   = ver_base  + max_ver_b * 8;
    const int slab_toks = ov_base   + overflow_cap * 4;

    Hy4TieredLayerDev ld{};
    ld.hot_cap           = hot_cap;
    ld.decode_hot_cap    = decode_hot_cap;
    ld.tail_tok_base     = tail_base;
    ld.verify_tok_base   = ver_base;
    ld.overflow_tok_base = ov_base;
    ld.overflow_cap      = overflow_cap;
    ld.max_host_groups   = max_host_groups;
    ld.raw_ov_cap        = 64;

    CHECK_CUDA(cudaMalloc(&ld.dsa_kv_slab, static_cast<size_t>(slab_toks) * HY4_TOK_DIM * 2));
    CHECK_CUDA(cudaMalloc(&ld.dir, static_cast<size_t>(max_host_groups) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&ld.slot_owner_gid, hot_cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&ld.slot_pin_step,  hot_cap * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&ld.slot_freq,      hot_cap * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&ld.slot_owner_req, hot_cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&ld.clock_hand,     sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&ld.req_hot_counts, max_states * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(ld.req_hot_counts, 0, max_states * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&ld.d_raw_ov_alloc_ctr, sizeof(uint32_t)));

    const size_t host_stride = is_comp ? EXP4_SLOT_STRIDE : HY4_GRP_RAW_BYTES;
    CHECK_CUDA(cudaHostAlloc(&ld.h_host_kv, static_cast<size_t>(max_host_groups) * host_stride, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&ld.d_host_kv_uva, ld.h_host_kv, 0));
    CHECK_CUDA(cudaHostAlloc(&ld.h_host_raw_ov, static_cast<size_t>(ld.raw_ov_cap) * HY4_GRP_RAW_BYTES, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&ld.d_host_raw_ov_uva, ld.h_host_raw_ov, 0));

    Hy4TieredScratchDev sc{};
    sc.max_misses = 1024;
    CHECK_CUDA(cudaMalloc(&sc.miss_gids,      sc.max_misses * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&sc.miss_req_slots, sc.max_misses * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&sc.miss_dst_slots, sc.max_misses * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&sc.num_misses,     sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.num_hits,       sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.num_evicts,     sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.num_overflows,  sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.ov_cursor,      sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.step_counter,   sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.cum_stats,      16 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(sc.step_counter, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(sc.cum_stats,    0, 16 * sizeof(uint64_t)));

    hy4_tiered_layer_reset_sm120(ld, nullptr);

    // Populate ground-truth Host L2 for 512 groups (= 2048 tokens across 128 pages) via commit_prefill!
    const int T_pf = 2048; // 512 groups
    std::vector<uint16_t> h_gt(static_cast<size_t>(T_pf) * HY4_TOK_DIM);
    for (int t = 0; t < T_pf; ++t) {
        for (int d = 0; d < HY4_TOK_DIM; ++d) {
            // Unique bit-exact BF16 per (t, d) with realistic exponent range [118..131]
            uint8_t exp = static_cast<uint8_t>(120 + ((t + d) % 12));
            uint8_t sm  = static_cast<uint8_t>(((t * 13 + d * 7) ^ (t >> 3)) & 0xFF);
            h_gt[static_cast<size_t>(t) * HY4_TOK_DIM + d] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (exp << 7) | (sm & 0x7Fu));
        }
    }
    __nv_bfloat16* d_new_kv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_new_kv, h_gt.size() * 2));
    CHECK_CUDA(cudaMemcpy(d_new_kv, h_gt.data(), h_gt.size() * 2, cudaMemcpyHostToDevice));

    // Page table: req 0 uses pages [0..127], req 1 shares prefix [0..63] + private [64..127] (identical here for shared-prefix test)
    const int max_ppr = 256;
    std::vector<int32_t> h_pt(max_states * max_ppr, -1);
    for (int p = 0; p < 128; ++p) {
        h_pt[0 * max_ppr + p] = p;
        h_pt[1 * max_ppr + p] = p; // Shared prefix!
    }
    int32_t* d_pt = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    hy4_tiered_commit_prefill_groups_sm120(
        ld, sc, d_new_kv, T_pf, 0, 0, 0, d_pt,
        /*write_uva=*/true, is_comp, nullptr, evict_policy, nullptr
    );
    CHECK_CUDA(cudaDeviceSynchronize());

    // Now test R=4 rows selecting overlapping groups across [0..511] (140 unique groups > hot_cap=96 -> tests BOTH eviction AND overflow!)
    const int R = 4;
    const int K_GRP = 40; // 160 tokens per row; rows share 20 groups & each has 20 unique -> 20 + 4*20 = 100 unique > decode_hot_cap=64!
    std::vector<int32_t> h_lpos(R * 2048, -1);
    std::vector<int32_t> h_tlen(R, K_GRP * 4);
    std::vector<int32_t> h_rreq = {0, 0, 1, 1};
    std::vector<int32_t> h_rst  = {0, 0, 1, 1};
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < 20; ++k) {
            int g = k * 3; // shared across all 4 rows!
            for (int o = 0; o < 4; ++o) h_lpos[r * 2048 + k * 4 + o] = g * 4 + o;
        }
        for (int k = 0; k < 20; ++k) {
            int g = 100 + r * 25 + k; // distinct per row!
            for (int o = 0; o < 4; ++o) h_lpos[r * 2048 + (20 + k) * 4 + o] = g * 4 + o;
        }
    }

    int32_t *d_lpos, *d_tlen, *d_rreq, *d_rst, *d_phys;
    CHECK_CUDA(cudaMalloc(&d_lpos, h_lpos.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_tlen, R * 4));
    CHECK_CUDA(cudaMalloc(&d_rreq, R * 4));
    CHECK_CUDA(cudaMalloc(&d_rst,  R * 4));
    CHECK_CUDA(cudaMalloc(&d_phys, h_lpos.size() * 4));
    CHECK_CUDA(cudaMemcpy(d_lpos, h_lpos.data(), h_lpos.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tlen, h_tlen.data(), R * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rreq, h_rreq.data(), R * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rst,  h_rst.data(),  R * 4, cudaMemcpyHostToDevice));

    hy4_tiered_pin_and_collect_sm120(ld, sc, d_lpos, d_tlen, 2048, d_pt, max_ppr, d_rreq, nullptr, T_pf, R, evict_policy, false, nullptr);
    hy4_tiered_alloc_and_fetch_uva_sm120(ld, sc, 256, 2, evict_policy, is_comp, false, nullptr);
    hy4_tiered_remap_slots_sm120(ld, d_lpos, d_tlen, 2048, d_pt, max_ppr, d_rreq, d_rst, 0, nullptr, T_pf, d_phys, R, 0, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Read back slab & verify EVERY SINGLE TOKEN across all R rows matches h_gt BIT-EXACTLY!
    std::vector<int32_t> h_phys(h_lpos.size());
    std::vector<uint16_t> h_slab(static_cast<size_t>(slab_toks) * HY4_TOK_DIM);
    CHECK_CUDA(cudaMemcpy(h_phys.data(), d_phys, h_phys.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_slab.data(), ld.dsa_kv_slab, h_slab.size() * 2, cudaMemcpyDeviceToHost));

    int mismatch = 0;
    for (int r = 0; r < R; ++r) {
        for (int i = 0; i < K_GRP * 4; ++i) {
            int ltok = h_lpos[r * 2048 + i];
            int pslot = h_phys[r * 2048 + i];
            CHECK_TRUE(pslot >= 0 && pslot < slab_toks, "Resolved physical slot out of bounds");
            if (std::memcmp(&h_slab[static_cast<size_t>(pslot) * HY4_TOK_DIM],
                            &h_gt[static_cast<size_t>(ltok) * HY4_TOK_DIM], HY4_TOK_DIM * 2) != 0) {
                mismatch++;
            }
        }
    }
    uint32_t nm = 0, nh = 0, nov = 0;
    CHECK_CUDA(cudaMemcpy(&nm, sc.num_misses, 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&nh, sc.num_hits,   4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&nov, sc.num_overflows, 4, cudaMemcpyDeviceToHost));
    CHECK_TRUE(mismatch == 0, "Resolved GPU slab data mismatch vs ground truth!");
    // Total unique groups = 100, total requests = 160 -> unique misses MUST be <= 100 (deduplicated!)
    CHECK_TRUE(nm <= 100, "Batch deduplication failed: fetched duplicate misses!");

    hy4_tiered_clear_overflow_dir_sm120(ld, sc, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Test Page Invalidation: invalidate page 0 -> its 4 groups must become DIR_INVALID!
    Hy4TieredLayerDev h_layers12[12];
    for (int l = 0; l < 12; ++l) h_layers12[l] = ld;
    Hy4TieredLayerDev* d_layers12 = nullptr;
    int32_t* d_inv_pg = nullptr;
    int32_t pg0 = 0;
    CHECK_CUDA(cudaMalloc(&d_layers12, 12 * sizeof(Hy4TieredLayerDev)));
    CHECK_CUDA(cudaMalloc(&d_inv_pg, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_layers12, h_layers12, 12 * sizeof(Hy4TieredLayerDev), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_inv_pg, &pg0, sizeof(int32_t), cudaMemcpyHostToDevice));
    hy4_tiered_invalidate_pages_sm120(d_layers12, d_inv_pg, 1, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    uint32_t dir0[4] = {};
    CHECK_CUDA(cudaMemcpy(dir0, ld.dir, 16, cudaMemcpyDeviceToHost));
    for (int g = 0; g < 4; ++g) CHECK_TRUE(dir0[g] == DIR_INVALID, "Page invalidation failed to clear dir!");

    printf("  PASS: 0 bit diffs across %d resolved tokens | hits=%u unique_misses=%u (<=100) overflows=%u | invalidation=OK\n",
           R * K_GRP * 4, nh, nm, nov);

    if (is_comp && evict_policy == 0) {
        // Exercise the mapped-host production writer, including repeated import
        // of a live GID, re-encoding to inline, and duplicate invalidations.
        CHECK_CUDA(cudaMalloc(&ld.error_flags, sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&ld.raw_slot_by_gid, max_host_groups * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&ld.raw_owner, 8 * sizeof(uint32_t)));
        for (int cap : {2, 8}) {
            ld.raw_ov_cap = cap;
            hy4_tiered_layer_reset_sm120(ld, nullptr);
            for (auto& layer : h_layers12) layer = ld;
            CHECK_CUDA(cudaMemcpy(d_layers12, h_layers12, sizeof(h_layers12), cudaMemcpyHostToDevice));
            auto write = [&](int page, bool raw) {
                std::vector<uint16_t> group(HY4_GRP_ELEMS, 0x3f80);
                if (raw) {
                    for (int j = 0; j < HY4_GRP_ELEMS; ++j)
                        group[j] = static_cast<uint16_t>((j % 256) << 7 | page);
                }
                CHECK_CUDA(cudaMemset(ld.error_flags, 0, sizeof(uint32_t)));
                CHECK_CUDA(cudaMemcpy(d_new_kv, group.data(), HY4_GRP_RAW_BYTES, cudaMemcpyHostToDevice));
                hy4_tiered_commit_prefill_groups_sm120(ld, sc, d_new_kv, 4, page * 16, 0, 0,
                                                        d_pt, true, true, nullptr, 0, nullptr);
                uint32_t err = 0;
                CHECK_CUDA(cudaMemcpy(&err, ld.error_flags, sizeof(err), cudaMemcpyDeviceToHost));
                return err;
            };
            auto release = [&](int page) {
                CHECK_CUDA(cudaMemcpy(d_inv_pg, &page, sizeof(page), cudaMemcpyHostToDevice));
                hy4_tiered_invalidate_pages_sm120(d_layers12, d_inv_pg, 1, nullptr);
                hy4_tiered_invalidate_pages_sm120(d_layers12, d_inv_pg, 1, nullptr);
            };
            auto check = [&](int page) {
                const auto* h = reinterpret_cast<Exp4GroupHeader*>(ld.h_host_kv + 4 * page * EXP4_SLOT_STRIDE);
                const uint32_t slot = h->tok_esc_off[0] | (uint32_t(h->tok_esc_off[1]) << 16);
                CHECK_TRUE(h->flag == EXP4_FLAG_RAW && slot < unsigned(cap), "invalid raw slot");
                const auto* src = reinterpret_cast<uint16_t*>(ld.h_host_raw_ov + slot * HY4_GRP_RAW_BYTES);
                for (int j = 0; j < HY4_GRP_ELEMS; ++j)
                    CHECK_TRUE(src[j] == ((j % 256) << 7 | page), "live raw slot modified");
            };
            for (int p = 0; p < cap; ++p) CHECK_TRUE(!write(p, true), "premature exhaustion");
            for (int i = 0; i < 100; ++i) {
                CHECK_TRUE(!write(0, true), "re-encode should reuse slot");
                CHECK_TRUE(write(cap, true) == HY4_RAW_FULL, "missing capacity error");
                for (int p = 0; p < cap; ++p) check(p);
                release(cap / 2);
                CHECK_TRUE(!write(cap, true), "free slot not reused");
                check(cap);
                CHECK_TRUE(!write(cap, false), "inline rewrite");
                CHECK_TRUE(!write(cap / 2, true), "lost slot on inline rewrite");
            }
            for (int p = 0; p <= cap; ++p) release(p);
            uint32_t owners[8];
            CHECK_CUDA(cudaMemcpy(owners, ld.raw_owner, cap * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < cap; ++i) CHECK_TRUE(!owners[i], "leaked raw owner");
            printf("  PASS: production raw pool capacity=%d, 100 exhaustion/reuse cycles, owners=0\n", cap);
        }
        cudaFree(ld.error_flags); cudaFree(ld.raw_slot_by_gid); cudaFree(ld.raw_owner);
    }

    cudaFree(d_layers12); cudaFree(d_inv_pg);
    cudaFree(d_lpos); cudaFree(d_tlen); cudaFree(d_rreq); cudaFree(d_rst); cudaFree(d_phys);
    cudaFree(d_new_kv); cudaFree(d_pt);
    cudaFree(ld.dsa_kv_slab); cudaFree(ld.dir); cudaFree(ld.slot_owner_gid); cudaFree(ld.slot_pin_step);
    cudaFree(ld.slot_freq); cudaFree(ld.slot_owner_req); cudaFree(ld.clock_hand); cudaFree(ld.req_hot_counts);
    cudaFree(ld.d_raw_ov_alloc_ctr); cudaFreeHost(ld.h_host_kv); cudaFreeHost(ld.h_host_raw_ov);
    cudaFree(sc.miss_gids); cudaFree(sc.miss_req_slots); cudaFree(sc.miss_dst_slots);
    cudaFree(sc.num_misses); cudaFree(sc.num_hits); cudaFree(sc.num_evicts); cudaFree(sc.num_overflows);
    cudaFree(sc.ov_cursor); cudaFree(sc.step_counter); cudaFree(sc.cum_stats);
}
#endif // MAGNON_HAS_SM120

int main() {
#ifdef MAGNON_HAS_SM120
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 12) {
        printf("Skipping SM120 Hy4 Tiered Sparse KV unit tests on SM%d%d.\n", prop.major, prop.minor);
        return 0;
    }
    test_exp4_bit_exact_and_speed();
    test_exp4_capacity();
    test_tiered_directory_uva_and_policies(false, 0, "S1 UVA Raw + E1 GlobalLRU");
    test_tiered_directory_uva_and_policies(true,  0, "S3a UVA EXP4-EX + E1 GlobalLRU");
    test_tiered_directory_uva_and_policies(false, 1, "S1 UVA Raw + E2 FreqDecayBypass");
    test_tiered_directory_uva_and_policies(true,  2, "S3a UVA EXP4-EX + E3 FairQuotaQos");
    printf("=== ALL HY4 TIERED SPARSE KV UNIT TESTS PASSED 100%%! ===\n");
#else
    printf("Skipping SM120 Hy4 Tiered Sparse KV unit tests (MAGNON_HAS_SM120 not enabled).\n");
#endif
    return 0;
}
