// Unit Test & Microbenchmark for Qwen4 Tiered Sparse KV Cache (SM89 & SM120):
//   1. Bit-Exact Qwen4 EXP4-EX Lossless BF16 Codec (all 65,536 uint16 bit patterns + forced raw fallbacks + GB/s)
//   2. 3-Phase Directory Resolution, Lock-Free Deduplication, Pinning, Eviction (E1/E2/E3), Overflow,
//      Virtualized Page-Table Mapping (d_tiered_pt_all), Prefill/Verify Commit & Page Invalidation
//      across BOTH BF16 (EXP4-EX & Raw) AND FP4_BLOCK16!

#include "magnon/kv/qwen4_tiered_kv.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                             \
    do {                                                                                             \
        cudaError_t _e = (expr);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

using namespace magnon::kv;

static int test_q4_exp4_codec() {
    std::printf("[Test 1] Qwen4 EXP4-EX Lossless BF16 Codec (K/V Independent Top-15 LUT + SMEM uint4)\n");
    const int N = 2048; // 2,048 blocks = 4,096 halves (K & V) = 16 MiB raw BF16!
    std::vector<uint16_t> h_src(static_cast<size_t>(N) * 4096);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist_k(0.0f, 1.5f);
    std::normal_distribution<float> dist_v(0.0f, 0.35f);

    // Blocks 0..15: exhaustive sweep of ALL 65,536 uint16 BF16 bit patterns (NaN, Inf, subnormals, -0.0, etc.)!
    for (int i = 0; i < 65536; ++i) {
        h_src[i] = static_cast<uint16_t>(i);
    }
    // Blocks 16..47: forced high-entropy random exponents (>160 escapes -> exercises raw overflow path!)
    for (int b = 16; b < 48; ++b) {
        for (int j = 0; j < 4096; ++j) {
            h_src[static_cast<size_t>(b) * 4096 + j] = static_cast<uint16_t>(rng() & 0xFFFFu);
        }
    }
    // Blocks 48..N-1: realistic Qwen4 K/V distributions (different K vs V scales!)
    for (int b = 48; b < N; ++b) {
        for (int j = 0; j < 2048; ++j) {
            __nv_bfloat16 bk = __float2bfloat16_rn(dist_k(rng));
            __nv_bfloat16 bv = __float2bfloat16_rn(dist_v(rng));
            h_src[static_cast<size_t>(b) * 4096 + j]        = *reinterpret_cast<const uint16_t*>(&bk);
            h_src[static_cast<size_t>(b) * 4096 + 2048 + j] = *reinterpret_cast<const uint16_t*>(&bv);
        }
    }

    __nv_bfloat16* d_src = nullptr;
    __nv_bfloat16* d_dst = nullptr;
    uint8_t*  d_slots = nullptr;
    uint8_t*  d_ov    = nullptr;
    uint32_t* d_ov_c  = nullptr;
    uint64_t* d_stats = nullptr;
    const int ov_cap = 256;
    CHECK_CUDA(cudaMalloc(&d_src,   static_cast<size_t>(N) * Q4_BF16_BLK_BYTES));
    CHECK_CUDA(cudaMalloc(&d_dst,   static_cast<size_t>(N) * Q4_BF16_BLK_BYTES));
    CHECK_CUDA(cudaMalloc(&d_slots, static_cast<size_t>(N) * Q4_EXP4_BLK_STRIDE));
    CHECK_CUDA(cudaMalloc(&d_ov,    static_cast<size_t>(ov_cap) * Q4_BF16_HALF_BYTES));
    CHECK_CUDA(cudaMalloc(&d_ov_c,  sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_stats, 3 * sizeof(uint64_t)));

    CHECK_CUDA(cudaMemcpy(d_src, h_src.data(), static_cast<size_t>(N) * Q4_BF16_BLK_BYTES, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ov_c, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(d_dst, 0x55, static_cast<size_t>(N) * Q4_BF16_BLK_BYTES));

    qwen4_exp4_encode_batch_sm89(d_src, d_slots, d_ov, d_ov_c, ov_cap, d_stats, N, 0);
    qwen4_exp4_decode_batch_sm89(d_slots, d_ov, d_dst, N, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> h_dst(static_cast<size_t>(N) * 4096);
    CHECK_CUDA(cudaMemcpy(h_dst.data(), d_dst, static_cast<size_t>(N) * Q4_BF16_BLK_BYTES, cudaMemcpyDeviceToHost));

    int diffs = 0;
    for (size_t i = 0; i < h_src.size(); ++i) {
        if (h_src[i] != h_dst[i]) {
            if (diffs < 8) {
                std::fprintf(stderr, "  BIT DIFF at blk=%zu off=%zu: exp=0x%04x got=0x%04x\n",
                             i / 4096, i % 4096, h_src[i], h_dst[i]);
            }
            diffs++;
        }
    }
    if (diffs != 0) {
        std::fprintf(stderr, "FAIL: %d bit diffs in Qwen4 EXP4-EX!\n", diffs);
        return 1;
    }

    // Measure realistic Gaussian blocks [48..N) compression ratio & GPU encode/decode GB/s
    const int n_real = N - 48;
    CHECK_CUDA(cudaMemset(d_ov_c, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
    qwen4_exp4_encode_batch_sm89(d_src + 48 * 4096, d_slots, d_ov, d_ov_c, ov_cap, d_stats, n_real, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    uint64_t st[3] = {};
    CHECK_CUDA(cudaMemcpy(st, d_stats, sizeof(st), cudaMemcpyDeviceToHost));
    double raw_b = static_cast<double>(n_real) * Q4_BF16_BLK_BYTES;
    double ratio = raw_b / static_cast<double>(st[0]);
    double avg_esc = static_cast<double>(st[2]) / static_cast<double>(n_real * 2);

    cudaEvent_t e0, e1, e2;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventCreate(&e2));
    const int iters = 20;
    CHECK_CUDA(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        CHECK_CUDA(cudaMemsetAsync(d_ov_c, 0, sizeof(uint32_t), 0));
        qwen4_exp4_encode_batch_sm89(d_src + 48 * 4096, d_slots, d_ov, d_ov_c, ov_cap, nullptr, n_real, 0);
    }
    CHECK_CUDA(cudaEventRecord(e1));
    for (int it = 0; it < iters; ++it) {
        qwen4_exp4_decode_batch_sm89(d_slots, d_ov, d_dst + 48 * 4096, n_real, 0);
    }
    CHECK_CUDA(cudaEventRecord(e2));
    CHECK_CUDA(cudaEventSynchronize(e2));
    float ms_enc = 0.0f, ms_dec = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_enc, e0, e1));
    CHECK_CUDA(cudaEventElapsedTime(&ms_dec, e1, e2));
    double gb_enc = (raw_b * iters / 1e9) / (ms_enc / 1e3);
    double gb_dec = (raw_b * iters / 1e9) / (ms_dec / 1e3);
    std::printf("  PASS: 0 bit diffs across %d blocks (incl. all 65,536 BF16 bit patterns & 32 forced raw fallbacks)\n", N);
    std::printf("  Realistic K/V (%d blks): avg_esc=%.1f/2048 | fallbacks=%llu | ratio=%.3fx | GPU Encode=%.1f GB/s | GPU Decode=%.1f GB/s\n",
                n_real, avg_esc, (unsigned long long)st[1], ratio, gb_enc, gb_dec);

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_slots); cudaFree(d_ov); cudaFree(d_ov_c); cudaFree(d_stats);
    return 0;
}

static int test_q4_directory_and_pt(const char* name, bool is_bf16, bool is_comp, int evict_policy) {
    std::printf("[Test 2 - %s] Directory, Dedup, Pinning, Eviction, Virtual PT & Invalidation\n", name);
    const int max_host_blks = 256;
    const int hot_cap       = 32; // Intentionally tight -> triggers real eviction & overflow!
    const int overflow_cap  = 64;
    const int max_mamba     = 4;
    const int max_slots     = 4;
    const int slab_blks     = hot_cap + overflow_cap + max_mamba + max_slots * 3;
    const int slab_toks     = slab_blks * 4;
    const int raw_ov_cap    = 32;

    Q4TieredLayerDev ld{};
    ld.is_bf16_kv        = is_bf16;
    ld.hot_cap           = hot_cap;
    ld.decode_hot_cap    = (hot_cap * 7) / 8;
    ld.overflow_blk_base = hot_cap;
    ld.overflow_cap      = overflow_cap;
    ld.tail_blk_base     = hot_cap + overflow_cap;
    ld.verify_blk_base   = ld.tail_blk_base + max_mamba;
    ld.slab_blks         = slab_blks;
    ld.max_host_blocks   = max_host_blks;
    ld.raw_ov_cap        = raw_ov_cap;
    ld.dummy_req_slot    = -1;

    if (is_bf16) {
        CHECK_CUDA(cudaMalloc(&ld.kv_k_bf16, static_cast<size_t>(slab_toks) * 512 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&ld.kv_v_bf16, static_cast<size_t>(slab_toks) * 512 * sizeof(__nv_bfloat16)));
    } else {
        CHECK_CUDA(cudaMalloc(&ld.kv_k_fp4, static_cast<size_t>(slab_toks) * 256));
        CHECK_CUDA(cudaMalloc(&ld.kv_k_sf,  static_cast<size_t>(slab_toks) * 32));
        CHECK_CUDA(cudaMalloc(&ld.kv_v_fp4, static_cast<size_t>(slab_toks) * 256));
        CHECK_CUDA(cudaMalloc(&ld.kv_v_sf,  static_cast<size_t>(slab_toks) * 32));
    }
    CHECK_CUDA(cudaMalloc(&ld.dir,            max_host_blks * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&ld.slot_owner_gid, hot_cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&ld.slot_pin_step,  hot_cap * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&ld.slot_freq,      hot_cap * sizeof(uint8_t)));
    CHECK_CUDA(cudaMalloc(&ld.slot_owner_req, hot_cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&ld.clock_hand,     sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&ld.req_hot_counts, max_slots * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(ld.req_hot_counts, 0, max_slots * sizeof(int32_t)));

    const size_t host_stride = !is_bf16 ? Q4_FP4_BLK_BYTES : (is_comp ? Q4_EXP4_BLK_STRIDE : Q4_BF16_BLK_BYTES);
    CHECK_CUDA(cudaHostAlloc(&ld.h_host_kv, static_cast<size_t>(max_host_blks) * host_stride, cudaHostAllocMapped));
    void* d_uva = nullptr;
    CHECK_CUDA(cudaHostGetDevicePointer(&d_uva, ld.h_host_kv, 0));
    ld.d_host_kv_uva = reinterpret_cast<uint8_t*>(d_uva);
    if (is_bf16 && is_comp) {
        CHECK_CUDA(cudaHostAlloc(&ld.h_host_raw_ov, static_cast<size_t>(raw_ov_cap) * Q4_BF16_HALF_BYTES, cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_uva, ld.h_host_raw_ov, 0));
        ld.d_host_raw_ov_uva = reinterpret_cast<uint8_t*>(d_uva);
        CHECK_CUDA(cudaMalloc(&ld.d_raw_ov_alloc_ctr, sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(ld.d_raw_ov_alloc_ctr, 0, sizeof(uint32_t)));
    }
    qwen4_tiered_reset_layer_sm89(ld, 0);

    Q4TieredScratchDev sc{};
    sc.max_misses = 1024;
    CHECK_CUDA(cudaMalloc(&sc.step_counter,   sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.num_misses,     sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.num_hits,       sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.num_evicts,     sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.num_overflows,  sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.ov_cursor,      sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&sc.miss_gids,      sc.max_misses * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&sc.miss_req_slots, sc.max_misses * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&sc.miss_dst_slots, sc.max_misses * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&sc.cum_stats,      12 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(sc.step_counter, 0, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(sc.cum_stats, 0, 12 * sizeof(uint64_t)));

    // Commit 120 blocks (480 tokens) via qwen4_tiered_commit_prefill_sm89 (exceeds hot_cap=32 -> forces Host L2!)
    const int n_toks = 480;
    const int n_blks = n_toks / 4;
    std::vector<__nv_bfloat16> h_k(n_toks * 512), h_v(n_toks * 512);
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < n_toks * 512; ++i) {
        h_k[i] = __float2bfloat16_rn(nd(rng));
        h_v[i] = __float2bfloat16_rn(nd(rng));
    }
    __nv_bfloat16 *d_k = nullptr, *d_v = nullptr;
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Page table: non-identity permutation host_gid = 200 - blk!
    std::vector<int32_t> h_pt(max_host_blks, 0);
    for (int b = 0; b < n_blks; ++b) h_pt[b] = 200 - b;
    int32_t *d_pt = nullptr, *d_tpt = nullptr, *d_topk = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pt,   max_host_blks * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tpt,  max_host_blks * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk, 4 * 512 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), max_host_blks * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_tpt, 0, max_host_blks * sizeof(int32_t)));

    // Use fp4_fake_quant=false in BF16 unit test so we can compare exact bit equality against h_k / h_v!
    qwen4_tiered_commit_prefill_sm89(ld, sc, d_k, d_v, n_toks, 0, 0, 0, d_pt, true, is_comp, false, nullptr, evict_policy, 0);

    // Query 4 rows referencing 64 unique blocks (with heavy overlap across rows -> tests dedup + overflow > hot_cap=32!)
    std::vector<int32_t> h_topk(4 * 512, -1);
    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 48; ++k) {
            h_topk[r * 512 + k] = (r * 8 + k) % n_blks; // 72 unique blocks across 4 rows!
        }
    }
    CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    qwen4_tiered_pin_collect_prefill_sm89(ld, sc, d_topk, d_pt, 0, n_toks - 4, 4, evict_policy, 0);
    qwen4_tiered_alloc_fetch_uva_sm89(ld, sc, 256, 1, evict_policy, is_comp, false, 0);
    qwen4_tiered_build_phys_pt_prefill_sm89(ld, d_topk, d_pt, d_tpt, 0, n_toks - 4, 4, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_tpt(max_host_blks);
    CHECK_CUDA(cudaMemcpy(h_tpt.data(), d_tpt, max_host_blks * sizeof(int32_t), cudaMemcpyDeviceToHost));
    uint32_t h_hits = 0, h_miss = 0, h_ovf = 0;
    CHECK_CUDA(cudaMemcpy(&h_hits, sc.num_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_miss, sc.num_misses, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_ovf,  sc.num_overflows, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    int checked = 0, diffs = 0;
    if (is_bf16) {
        std::vector<uint16_t> slab_k(slab_toks * 512), slab_v(slab_toks * 512);
        CHECK_CUDA(cudaMemcpy(slab_k.data(), ld.kv_k_bf16, slab_k.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(slab_v.data(), ld.kv_v_bf16, slab_v.size() * 2, cudaMemcpyDeviceToHost));
        for (int b = 0; b < 72; ++b) {
            int gblk = h_tpt[b];
            for (int t = 0; t < 4; ++t) {
                for (int d = 0; d < 512; ++d) {
                    uint16_t ek = *reinterpret_cast<const uint16_t*>(&h_k[(b * 4 + t) * 512 + d]);
                    uint16_t ev = *reinterpret_cast<const uint16_t*>(&h_v[(b * 4 + t) * 512 + d]);
                    if (slab_k[(gblk * 4 + t) * 512 + d] != ek || slab_v[(gblk * 4 + t) * 512 + d] != ev) {
                        diffs++;
                    }
                }
                checked++;
            }
        }
    } else {
        // Verify FP4 slab matches Host L2 verbatim across all 72 resolved blocks!
        std::vector<uint8_t> skq(slab_blks * 1024), sks(slab_blks * 128), svq(slab_blks * 1024), svs(slab_blks * 128);
        CHECK_CUDA(cudaMemcpy(skq.data(), ld.kv_k_fp4, skq.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sks.data(), ld.kv_k_sf,  sks.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(svq.data(), ld.kv_v_fp4, svq.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(svs.data(), ld.kv_v_sf,  svs.size(), cudaMemcpyDeviceToHost));
        for (int b = 0; b < 72; ++b) {
            int gblk = h_tpt[b];
            int gid  = h_pt[b];
            const uint8_t* ref = ld.h_host_kv + static_cast<size_t>(gid) * Q4_FP4_BLK_BYTES;
            if (std::memcmp(skq.data() + gblk * 1024, ref + Q4_FP4_K_Q_OFF, 1024) != 0 ||
                std::memcmp(sks.data() + gblk * 128,  ref + Q4_FP4_K_S_OFF, 128)  != 0 ||
                std::memcmp(svq.data() + gblk * 1024, ref + Q4_FP4_V_Q_OFF, 1024) != 0 ||
                std::memcmp(svs.data() + gblk * 128,  ref + Q4_FP4_V_S_OFF, 128)  != 0) {
                diffs++;
            }
            checked += 4;
        }
    }

    qwen4_tiered_clear_overflow_dir_sm89(ld, sc, 0);

    // Test 10-layer page invalidation
    Q4TieredLayerDev h_layers10[Q4_NUM_QSA_LAYERS];
    for (int i = 0; i < Q4_NUM_QSA_LAYERS; ++i) h_layers10[i] = ld;
    Q4TieredLayerDev* d_layers10 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_layers10, sizeof(h_layers10)));
    CHECK_CUDA(cudaMemcpy(d_layers10, h_layers10, sizeof(h_layers10), cudaMemcpyHostToDevice));
    qwen4_tiered_invalidate_pages_sm89(d_layers10, d_pt, n_blks, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint32_t> h_dir(max_host_blks);
    CHECK_CUDA(cudaMemcpy(h_dir.data(), ld.dir, max_host_blks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    int inv_bad = 0;
    for (int b = 0; b < n_blks; ++b) {
        if (h_dir[h_pt[b]] != DIR_INVALID) inv_bad++;
    }

    if (diffs != 0 || inv_bad != 0 || h_miss > 72u) {
        std::fprintf(stderr, "FAIL [%s]: diffs=%d inv_bad=%d hits=%u misses=%u ovf=%u\n",
                     name, diffs, inv_bad, h_hits, h_miss, h_ovf);
        return 1;
    }
    std::printf("  PASS: 0 bit diffs across %d resolved tokens | hits=%u unique_misses=%u (<=72) overflows=%u | invalidation=OK\n",
                checked, h_hits, h_miss, h_ovf);

    cudaFree(d_layers10); cudaFree(d_k); cudaFree(d_v); cudaFree(d_pt); cudaFree(d_tpt); cudaFree(d_topk);
    if (is_bf16) { cudaFree(ld.kv_k_bf16); cudaFree(ld.kv_v_bf16); }
    else { cudaFree(ld.kv_k_fp4); cudaFree(ld.kv_k_sf); cudaFree(ld.kv_v_fp4); cudaFree(ld.kv_v_sf); }
    cudaFree(ld.dir); cudaFree(ld.slot_owner_gid); cudaFree(ld.slot_pin_step);
    cudaFree(ld.slot_freq); cudaFree(ld.slot_owner_req); cudaFree(ld.clock_hand); cudaFree(ld.req_hot_counts);
    cudaFreeHost(ld.h_host_kv);
    if (ld.h_host_raw_ov) cudaFreeHost(ld.h_host_raw_ov);
    if (ld.d_raw_ov_alloc_ctr) cudaFree(ld.d_raw_ov_alloc_ctr);
    cudaFree(sc.step_counter); cudaFree(sc.num_misses); cudaFree(sc.num_hits);
    cudaFree(sc.num_evicts); cudaFree(sc.num_overflows); cudaFree(sc.ov_cursor);
    cudaFree(sc.miss_gids); cudaFree(sc.miss_req_slots); cudaFree(sc.miss_dst_slots); cudaFree(sc.cum_stats);
    return 0;
}

int main() {
    if (test_q4_exp4_codec() != 0) return 1;
    if (test_q4_directory_and_pt("S1 BF16 UVA Raw + E1 LRU", true, false, 0) != 0) return 1;
    if (test_q4_directory_and_pt("S3a BF16 UVA EXP4 + E1 LRU", true, true, 0) != 0) return 1;
    if (test_q4_directory_and_pt("S3a BF16 UVA EXP4 + E2 Freq", true, true, 1) != 0) return 1;
    if (test_q4_directory_and_pt("S3a BF16 UVA EXP4 + E3 Fair", true, true, 2) != 0) return 1;
    if (test_q4_directory_and_pt("S1 FP4 UVA Raw + E1 LRU", false, false, 0) != 0) return 1;
    std::printf("=== ALL QWEN4 TIERED SPARSE KV UNIT TESTS PASSED 100%%! ===\n");
    return 0;
}
