// Magnon Hy4.1-flash-NVFP4 (220B Total / 11.27B Active) + Built-in DFly2.1 5L SM120 Native Runtime
// Scheme C-A (RTX PRO 6000 96GB Blackwell + 188GB Host RAM):
//   - CPU Host RAM (unpinned mmap, parallel O_DIRECT): 4x Engram BF16 tables (118.02 GiB)
//     + Zero-Copy UVA Mapped embed_tokens (0.69 GiB, 0 GPU VRAM, <1us PCIe Gen5 gather inside CUDA Graphs!)
//   - GPU Native NVFP4: 41L x 512E LatentMoE routed experts (77.84 GiB, linear scales, zero swizzle!)
//   - GPU Online Block-32 MXFP8: o_proj, linear_gate, q_b_proj, shared_experts, latent down/up, DFly 5L linears
//   - GPU Original BF16/FP32: kv_b_proj, lm_head (FP32 Target / BF16 DFly base), qkv_a, Layer 0 MLP, routers,
//                             iHC, compressed_indexer, Engram small proj, DFly fusion/LC/conf, all norms & sinks
//   - Pure BF16 12L DSA MLA KV + Compact FlashIndexPool (528 B/page) + 30L SWA-512 Ring
//   - Built-in DFly2.1 5L Draft (query_width=7, fuse012, 7-step logit_correction) + Lossless Target W=8 Verify
//   - Static-Shape Bucketed CUDA Graph Capture & Replay for BOTH W=1 Target AND DFly2.1 W=8!

#include "magnon/runtime/model_runtime.hpp"
#include "magnon/models/hy4_flash_model.hpp"

#ifndef MAGNON_HAS_SM120
namespace magnon::runtime {
class Hy4FlashStubRuntime final : public IModelRuntime {
public:
    MagnonModelArch arch() const override { return MAGNON_ARCH_HYV4_FLASH; }
    const char* name() const override { return "Hy4.1-flash-NVFP4 (SM120 required)"; }
    MagnonModelSpec model_spec() const override {
        MagnonModelSpec s{};
        s.model_arch = MAGNON_ARCH_HYV4_FLASH;
        s.vocab_size = models::HY4_VOCAB;
        s.hidden_size = models::HY4_HIDDEN;
        s.kv_page_size = models::HY4_PAGE_SIZE;
        s.max_spec_tokens = models::HY4_DFLY_VERIFY_WIDTH;
        s.has_recurrent_state = 1;
        s.vision_hidden_size = models::HY4_HIDDEN;
        s.swa_window_size = models::HY4_SWA_WINDOW;
        return s;
    }
    MagnonStatus finalize_load(EngineContext&) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus warmup_graphs(EngineContext&) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus encode_vision(EngineContext&, const uint16_t*, int32_t, int32_t, int32_t, int32_t, uint16_t*, int32_t*) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus prefill(EngineContext&, const MagnonPrefillReq*, int32_t, MagnonStepResult*) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus decode_step(EngineContext&, const MagnonDecodeReq*, int32_t, MagnonStepResult*) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus eval_last_logits(EngineContext&, const int32_t*, int32_t, float*, int32_t) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus clone_mamba_state(EngineContext&, int32_t, int32_t) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus reset_req_slot(EngineContext&, int32_t) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus hicache_init(EngineContext&, uint64_t, int32_t*, int32_t*) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus hicache_offload_pages(EngineContext&, const int32_t*, const int32_t*, int32_t) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus hicache_load_pages(EngineContext&, const int32_t*, const int32_t*, int32_t) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus hicache_offload_mamba(EngineContext&, int32_t, int32_t) override { return MAGNON_ERR_UNSUPPORTED; }
    MagnonStatus hicache_load_mamba(EngineContext&, int32_t, int32_t) override { return MAGNON_ERR_UNSUPPORTED; }
    void shutdown(EngineContext&) override {}
};
std::unique_ptr<IModelRuntime> create_hy4_flash_runtime() { return std::make_unique<Hy4FlashStubRuntime>(); }
} // namespace magnon::runtime
#else

#include "magnon/kernels/hy4_sm120.hpp"
#include "magnon/kv/tiered_sparse_kv.hpp"
#include "magnon/runtime/hy4_prefill.hpp"
#include "magnon/kernels/hy4_vision_sm120.hpp"
#include "magnon/kernels/suffix_sm89.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <mutex>
#include <span>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace magnon::runtime {

using namespace magnon::models;
using namespace magnon::sm120;
using namespace magnon::kv;

namespace {

struct RawPoolFull : std::runtime_error {
    RawPoolFull() : std::runtime_error("HY4 raw KV fallback pool exhausted") {}
};

static constexpr int HY4_ATTN_TILE      = 564; // Exact 3 x 188 SMs on RTX PRO 6000 (for seq <= 524K; uses 512 for >524K..1M!)
static constexpr int HY4_MAX_IDX_GROUPS = 262144; // up to 1,048,576 tokens per seq (1M)!
static constexpr int HY4_MAX_PAGES_CAP  = 262144; // up to 4,194,304 total logical KV tokens!
static constexpr int HY4_MAX_DF_BATCH   = 32;     // Upper limit of MAGNON_HY4_MAX_DF_BATCH
static constexpr int HY4_DF_BATCH       = 8;      // Default max simultaneous DFly2.1 W=8 batch (M=64)

// Persistent CPU worker pool for S2/S3b DMA scatter/gather (eliminates per-layer std::thread spawn latency!)
class CpuGatherPool {
public:
    CpuGatherPool() = default;
    ~CpuGatherPool() { stop(); }

    void start(int n_threads) {
        stop();
        if (n_threads <= 1) return;
        uint64_t start_gen = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_      = false;
            n_workers_ = n_threads;
            start_gen  = gen_;
        }
        workers_.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            workers_.emplace_back([this, t, n_threads, start_gen]() {
                worker_loop(t, n_threads, start_gen);
            });
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_ += 1;
        }
        cv_start_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        n_workers_ = 0;
    }

    void parallel_for(int n_items, const std::function<void(int, int)>& fn) {
        if (n_workers_ <= 1 || n_items < 48) {
            fn(0, n_items);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_    = &fn;
            cur_items_ = n_items;
            pending_   = n_workers_;
            gen_      += 1;
        }
        cv_start_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return pending_ == 0; });
        cur_fn_ = nullptr;
    }

private:
    void worker_loop(int tid, int n_th, uint64_t my_gen) {
        while (true) {
            const std::function<void(int, int)>* fn = nullptr;
            int n_items = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return gen_ != my_gen; });
                my_gen = gen_;
                if (stop_) return;
                fn      = cur_fn_;
                n_items = cur_items_;
            }
            int lo = (n_items * tid) / n_th;
            int hi = (n_items * (tid + 1)) / n_th;
            if (fn && lo < hi) (*fn)(lo, hi);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--pending_ == 0) cv_done_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_, cv_done_;
    const std::function<void(int, int)>* cur_fn_ = nullptr;
    int cur_items_ = 0;
    int pending_   = 0;
    int n_workers_ = 0;
    uint64_t gen_  = 0;
    bool stop_     = false;
};

static uint64_t read_host_mem_total_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string k;
    uint64_t kb = 0;
    while (f >> k >> kb) {
        if (k == "MemTotal:") return kb * 1024ULL;
        std::string rest;
        std::getline(f, rest);
    }
    return 0;
}

static TieredKvArch parse_kv_arch(int32_t cfg_val) {
    if (const char* e = std::getenv("MAGNON_HY4_KV_ARCH"); e && *e) {
        if (std::strcmp(e, "full_gpu") == 0 || std::strcmp(e, "0") == 0) return TieredKvArch::FullGpu;
        if (std::strcmp(e, "uva_raw")  == 0 || std::strcmp(e, "1") == 0) return TieredKvArch::TieredUvaRaw;
        if (std::strcmp(e, "dma_raw")  == 0 || std::strcmp(e, "2") == 0) return TieredKvArch::TieredDmaRaw;
        if (std::strcmp(e, "uva_comp") == 0 || std::strcmp(e, "3") == 0) return TieredKvArch::TieredUvaComp;
        if (std::strcmp(e, "dma_comp") == 0 || std::strcmp(e, "4") == 0) return TieredKvArch::TieredDmaComp;
    }
    if (cfg_val >= 0 && cfg_val <= 4) return static_cast<TieredKvArch>(cfg_val);
    return TieredKvArch::FullGpu;
}

static EvictPolicy parse_evict_policy(int32_t cfg_val) {
    if (const char* e = std::getenv("MAGNON_HY4_KV_EVICT"); e && *e) {
        if (std::strcmp(e, "lru")        == 0 || std::strcmp(e, "0") == 0) return EvictPolicy::GlobalLru;
        if (std::strcmp(e, "freq_decay") == 0 || std::strcmp(e, "1") == 0) return EvictPolicy::FreqDecayBypass;
        if (std::strcmp(e, "fair_quota") == 0 || std::strcmp(e, "2") == 0) return EvictPolicy::FairQuotaQos;
    }
    if (cfg_val >= 0 && cfg_val <= 2) return static_cast<EvictPolicy>(cfg_val);
    return EvictPolicy::GlobalLru;
}

static const char* kv_arch_name(TieredKvArch a) {
    switch (a) {
        case TieredKvArch::FullGpu:       return "full_gpu(S0)";
        case TieredKvArch::TieredUvaRaw:  return "tiered_uva_raw(S1)";
        case TieredKvArch::TieredDmaRaw:  return "tiered_dma_raw(S2)";
        case TieredKvArch::TieredUvaComp: return "tiered_uva_comp(S3a)";
        case TieredKvArch::TieredDmaComp: return "tiered_dma_comp(S3b)";
        default:                          return "unknown";
    }
}

static const char* evict_policy_name(EvictPolicy p) {
    switch (p) {
        case EvictPolicy::GlobalLru:       return "E1_lru";
        case EvictPolicy::FreqDecayBypass: return "E2_freq_decay";
        case EvictPolicy::FairQuotaQos:    return "E3_fair_quota";
        default:                           return "unknown";
    }
}

inline size_t align256(size_t v) { return (v + 255ULL) & ~255ULL; }

inline constexpr int hy4_dfly_target_slot(int l) {
    if (l == 25) return 0;
    if (l == 29) return 1;
    if (l == 33) return 2;
    if (l == 37) return 3;
    if (l == 41) return 4;
    return -1;
}

const ir::TensorView& require_tensor(const EngineContext& ctx, const std::string& name) {
    auto it = ctx.tensors.find(name);
    if (it == ctx.tensors.end() || !it->second.valid()) {
        throw std::runtime_error("Hy4.1-flash missing required tensor: " + name);
    }
    return it->second;
}

const ir::TensorView* find_tensor(const EngineContext& ctx, const std::string& name) {
    auto it = ctx.tensors.find(name);
    if (it == ctx.tensors.end() || !it->second.valid()) return nullptr;
    return &it->second;
}

Hy4Mxfp8Weight bind_mxfp8(const EngineContext& ctx, const std::string& prefix, int64_t N, int64_t K) {
    const auto& tq = require_tensor(ctx, prefix + ".qdata");
    const auto& ts = require_tensor(ctx, prefix + ".scale");
    Hy4Mxfp8Weight w{};
    w.qdata   = tq.as<const uint8_t>();
    w.sf_swiz = ts.as<const uint8_t>();
    w.N       = N;
    w.K       = K;
    return w;
}

Hy4HcWeights bind_hc(const EngineContext& ctx, const std::string& prefix) {
    Hy4HcWeights h{};
    h.fn    = require_tensor(ctx, prefix + ".fn").as<const float>();
    h.scale = require_tensor(ctx, prefix + ".scale").as<const float>();
    h.base  = require_tensor(ctx, prefix + ".base").as<const float>();
    return h;
}

struct EngramHist {
    int32_t last2[2] = {-1, -1}; // last2[0] = most recent (t-1), last2[1] = (t-2)
    int32_t len      = 0;
};

struct GraphKey {
    int kind;   // 0 = W1 target, 1 = DFly2.1 draft, 2 = Target W8 verify
    int B;
    int bucket; // split/seqlen bucket
    bool operator==(const GraphKey& o) const { return kind == o.kind && B == o.B && bucket == o.bucket; }
};
struct GraphKeyHash {
    size_t operator()(const GraphKey& k) const {
        return static_cast<size_t>((k.kind << 12) ^ (k.B << 4) ^ k.bucket);
    }
};
struct CapturedGraph {
    bool            warmed = false;
    cudaGraph_t     graph  = nullptr;
    cudaGraphExec_t exec   = nullptr;
};

class Hy4FlashRuntimeAdapter final : public IModelRuntime {
public:
    ~Hy4FlashRuntimeAdapter() override { free_all(); }

    MagnonModelArch arch() const override { return MAGNON_ARCH_HYV4_FLASH; }
    const char* name() const override { return "Hy4.1-flash-NVFP4"; }

    MagnonModelSpec model_spec() const override {
        MagnonModelSpec s{};
        s.model_arch          = MAGNON_ARCH_HYV4_FLASH;
        s.vocab_size          = HY4_VOCAB;
        s.hidden_size         = HY4_HIDDEN;
        s.kv_page_size        = HY4_PAGE_SIZE;
        s.max_spec_tokens     = HY4_DFLY_VERIFY_WIDTH;
        s.has_recurrent_state = 1; // 30L SWA-512 ring + 12L DSA 3-tok tail + Engram 2-tok + DFly2.1 anchor
        s.vision_hidden_size  = HY4_HIDDEN;
        s.swa_window_size     = HY4_SWA_WINDOW;
        return s;
    }

    MagnonStatus finalize_load(EngineContext& ctx) override {
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaDeviceProp prop{};
            MAGNON_CUDA_CHECK(cudaGetDeviceProperties(&prop, ctx.cfg.device_id));
            sm_major_ = prop.major;
            sm_minor_ = prop.minor;
            total_vram_bytes_ = prop.totalGlobalMem;

            for (int i = 0; i < hal::StreamPool::NUM_COPY_STREAMS; ++i) {
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(ctx.streams.h2d_copy[i]));
            }
            cudaStream_t s = ctx.streams.compute_main;

            // IMPORTANT: NEVER call ctx.host_ple_arena.pin_uva() on the full 118.71 GiB arena!
            // Pin ONLY the 708 MiB embed_tokens slice via cudaHostRegisterMapped for <1us GPU Zero-Copy UVA gather!

            force_w4a16_ = (ctx.cfg.mlp_act_quant == MAGNON_MLP_ACT_BF16);
            if (const char* e = std::getenv("MAGNON_HY4_FORCE_W4A16"); e && e[0] == '1') {
                force_w4a16_ = true;
            }
            const char* dsa_env = std::getenv("MAGNON_HY4_ORDERED_DSA");
            ordered_dsa_ = dsa_env && dsa_env[0] == '1';
            prefill_group_ = hy4_prefill_group_limit(std::getenv("MAGNON_HY4_PREFILL_GROUP"),
                                                     std::getenv("MAGNON_HY4_PREFILL_4X128"));
            const char* ragged = std::getenv("MAGNON_HY4_PREFILL_RAGGED");
            ragged_prefill_ = !ragged || std::strcmp(ragged, "0") != 0;
            const char* align = std::getenv("MAGNON_HY4_DENSE_ALIGN");
            attn_mxfp8_sc_.align = moe_mxfp8_sc_.align = align && align[0] == '1';
            const char* trace = std::getenv("MAGNON_HY4_TRACE_PREFILL");
            trace_prefill_ = trace && trace[0] == '1';
            enable_cuda_graph_ = (ctx.cfg.enable_cuda_graph != 0);
            if (const char* e = std::getenv("MAGNON_NO_GRAPH"); e && e[0] == '1') {
                enable_cuda_graph_ = false;
            }
            kv_arch_       = parse_kv_arch(ctx.cfg.kv_arch);
            evict_policy_  = parse_evict_policy(ctx.cfg.kv_evict_policy);
            is_tiered_     = is_tiered_arch(kv_arch_);
            kv_prefetch_   = (ctx.cfg.kv_enable_prefetch != 0);
            if (const char* e = std::getenv("MAGNON_HY4_KV_PREFETCH"); e && *e) {
                kv_prefetch_ = (e[0] == '1');
            }
            if (!is_tiered_ || !is_uva_arch(kv_arch_)) {
                kv_prefetch_ = false;
            }
            if (is_tiered_ && !is_uva_arch(kv_arch_)) {
                // S2/S3b CPU-aggregated DMA syncs per DSA layer -> eager execution (S1/S3a/S4 UVA stay 100% in CUDA Graphs!)
                enable_cuda_graph_ = false;
            }
            kv_hot_groups_cap_ = ctx.cfg.kv_hot_groups_per_layer;
            if (const char* e = std::getenv("MAGNON_KV_HOT_GROUPS_PER_LAYER"); e && std::atoi(e) > 0) {
                kv_hot_groups_cap_ = std::atoi(e);
            }
            kv_host_budget_bytes_ = ctx.cfg.kv_host_budget_bytes;
            if (const char* e = std::getenv("MAGNON_KV_HOST_GB"); e && std::atof(e) > 0.0) {
                kv_host_budget_bytes_ = static_cast<uint64_t>(std::atof(e) * 1024.0 * 1024.0 * 1024.0);
            }
            if (const char* e = std::getenv("MAGNON_HY4_PREFILL_CHUNK_UNION"); e && e[0] == '1') {
                prefill_chunk_union_ = true;
            }
            max_df_batch_ = HY4_DF_BATCH;
            if (const char* e = std::getenv("MAGNON_HY4_MAX_DF_BATCH"); e && std::atoi(e) >= 1) {
                max_df_batch_ = std::min(std::atoi(e), HY4_MAX_DF_BATCH);
            }
            enable_suffix_draft_ = (ctx.cfg.enable_suffix_draft != 0);
            if (const char* e = std::getenv("MAGNON_NO_SUFFIX"); e && e[0] == '1') {
                enable_suffix_draft_ = false;
            }
            if (const char* e = std::getenv("MAGNON_HY4_VERIFY_TAU")) {
                verify_tau_ = std::clamp(static_cast<float>(std::atof(e)), 0.0f, 1.0f);
            }
            suffix_min_match_ = (ctx.cfg.suffix_min_match > 0) ? ctx.cfg.suffix_min_match : 6;

            // 1. Bind Global CPU & GPU Weights
            weights_.host_embed_tokens = require_tensor(ctx, "embed_tokens.weight").ptr;
            // Register ONLY the 708 MiB embed_tokens table as Zero-Copy UVA mapped host memory (0 GPU VRAM!)
            {
                const size_t emb_bytes = static_cast<size_t>(HY4_VOCAB) * HY4_HIDDEN * sizeof(__nv_bfloat16);
                cudaError_t reg_err = cudaHostRegister(
                    const_cast<void*>(weights_.host_embed_tokens), emb_bytes, cudaHostRegisterMapped
                );
                if (reg_err == cudaSuccess) {
                    uva_emb_registered_ = true;
                    MAGNON_CUDA_CHECK(cudaHostGetDevicePointer(
                        reinterpret_cast<void**>(&d_uva_embed_tokens_),
                        const_cast<void*>(weights_.host_embed_tokens), 0
                    ));
                } else {
                    // Fallback: allocate a small device copy only if UVA registration failed
                    std::fprintf(stderr, "[Magnon Hy4.1-flash] Warning: embed_tokens UVA register err=%d\n", (int)reg_err);
                    cudaGetLastError();
                }
            }

            const auto& t_lkp = require_tensor(ctx, "engram.lookup_table");
            weights_.host_engram_lookup = t_lkp.as<const int32_t>();
            const int64_t lkp_len = t_lkp.shape[0];

            token_map_.resize(HY4_VOCAB);
            for (int i = 0; i < HY4_VOCAB; ++i) {
                token_map_[i] = (i < lkp_len) ? static_cast<int64_t>(weights_.host_engram_lookup[i]) : static_cast<int64_t>(i);
            }
            engram_pad_comp_ = token_map_[HY4_ENGRAM_PAD_TOK];
            for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
                int64_t acc = 0;
                for (int h = 0; h < HY4_ENGRAM_HEADS; ++h) {
                    engram_offsets_[ei][h] = acc;
                    acc += HY4_ENGRAM_PRIMES[ei][h];
                }
            }

            for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
                int lid = HY4_ENGRAM_LAYERS_0[ei];
                const auto& te = require_tensor(ctx, "engram.L" + std::to_string(lid) + ".table");
                weights_.engram[ei].host_table = te.ptr;
                weights_.engram[ei].table_rows = te.shape[0];
            }

            weights_.lm_head_w     = require_tensor(ctx, "lm_head.weight").ptr;
            weights_.final_norm_w  = require_tensor(ctx, "final_norm.weight").ptr;
            weights_.hc_head_fn    = require_tensor(ctx, "hc_head.fn").as<const float>();
            weights_.hc_head_scale = require_tensor(ctx, "hc_head.scale").as<const float>();
            weights_.hc_head_base  = require_tensor(ctx, "hc_head.base").as<const float>();

            // 2. Bind 42 Target Layers
            for (int l = 0; l < HY4_NUM_LAYERS; ++l) {
                auto& lw = weights_.layers[l];
                lw.is_swa     = hy4_is_swa_layer(l);
                lw.num_heads  = hy4_num_heads(l);
                lw.dsa_idx    = hy4_dsa_slot(l);
                lw.swa_idx    = hy4_swa_slot(l);
                lw.engram_idx = hy4_engram_slot(l);

                const std::string p = "L" + std::to_string(l);
                lw.hc_attn      = bind_hc(ctx, p + ".hc_attn");
                lw.hc_mlp       = bind_hc(ctx, p + ".hc_mlp");
                lw.in_ln        = require_tensor(ctx, p + ".in_ln.weight").ptr;
                lw.post_attn_ln = require_tensor(ctx, p + ".post_attn_ln.weight").ptr;

                lw.qkv_a_w      = require_tensor(ctx, p + ".attn.qkv_a.weight").ptr;
                lw.q_a_ln       = require_tensor(ctx, p + ".attn.q_a_ln.weight").ptr;
                lw.kv_a_ln      = require_tensor(ctx, p + ".attn.kv_a_ln.weight").ptr;
                lw.kv_b_w       = require_tensor(ctx, p + ".attn.kv_b.weight").ptr;
                lw.post_proj_ln = require_tensor(ctx, p + ".attn.post_proj_ln.weight").ptr;
                lw.sink         = require_tensor(ctx, p + ".attn.sink").as<const float>();

                const int64_t q_out = static_cast<int64_t>(lw.num_heads) * HY4_QK_DIM;
                lw.q_b         = bind_mxfp8(ctx, p + ".attn.q_b",         q_out,      HY4_Q_LORA);
                lw.linear_gate = bind_mxfp8(ctx, p + ".attn.linear_gate", q_out,      HY4_HIDDEN);
                lw.o_proj      = bind_mxfp8(ctx, p + ".attn.o",           HY4_HIDDEN, q_out);

                if (!lw.is_swa) {
                    lw.indexer.q_proj   = require_tensor(ctx, p + ".idx.q_proj.weight").ptr;
                    lw.indexer.khw_proj = require_tensor(ctx, p + ".idx.khw_proj.weight").ptr;
                    lw.indexer.tk_norm  = require_tensor(ctx, p + ".idx.tk_norm.weight").ptr;
                    lw.indexer.kv_proj  = require_tensor(ctx, p + ".idx.kv_proj.weight").as<const float>();
                    lw.indexer.kg_proj  = require_tensor(ctx, p + ".idx.kg_proj.weight").as<const float>();
                    lw.indexer.ape      = require_tensor(ctx, p + ".idx.ape").as<const float>();
                    lw.indexer.key_norm = require_tensor(ctx, p + ".idx.key_norm.weight").as<const float>();
                }

                if (lw.engram_idx >= 0) {
                    auto& ew = weights_.engram[lw.engram_idx];
                    ew.lookup_gamma = require_tensor(ctx, p + ".eng.lookup_gamma").ptr;
                    ew.kv_proj_w    = require_tensor(ctx, p + ".eng.kv_proj.weight").ptr;
                    ew.kv_proj_b    = require_tensor(ctx, p + ".eng.kv_proj.bias").ptr;
                    ew.norm_key     = require_tensor(ctx, p + ".eng.norm_key").ptr;
                    ew.norm_query   = require_tensor(ctx, p + ".eng.norm_query").ptr;
                    ew.pre_gamma    = require_tensor(ctx, p + ".eng.pre_gamma").ptr;
                    ew.hc_scales    = require_tensor(ctx, p + ".eng.hc_scales").ptr;
                }

                if (l == 0) {
                    lw.l0_gu_w     = require_tensor(ctx, "L0.mlp.gu.weight").ptr;
                    lw.l0_down_w   = require_tensor(ctx, "L0.mlp.down.weight").ptr;
                    lw.l0_post_fc2 = require_tensor(ctx, "L0.mlp.post_fc2_ln.weight").ptr;
                } else {
                    auto& m = lw.moe;
                    m.gate_w          = require_tensor(ctx, p + ".moe.gate.weight").ptr;
                    m.gate_bias       = require_tensor(ctx, p + ".moe.gate.bias").as<const float>();
                    m.combine_ln      = require_tensor(ctx, p + ".moe.combine_ln.weight").ptr;
                    m.lat_down        = bind_mxfp8(ctx, p + ".moe.lat_down",    HY4_LATENT_DIM,     HY4_HIDDEN);
                    m.lat_up          = bind_mxfp8(ctx, p + ".moe.lat_up",      HY4_HIDDEN,         HY4_LATENT_DIM);
                    m.shared_gu       = bind_mxfp8(ctx, p + ".moe.shared_gu",   2 * HY4_LATENT_DIM, HY4_HIDDEN);
                    m.shared_down     = bind_mxfp8(ctx, p + ".moe.shared_down", HY4_HIDDEN,         HY4_LATENT_DIM);
                    m.w13_qdata       = require_tensor(ctx, p + ".moe.w13.qdata").as<const uint8_t>();
                    m.w13_scale       = const_cast<uint8_t*>(require_tensor(ctx, p + ".moe.w13.scale").as<const uint8_t>());
                    m.w13_scale2      = require_tensor(ctx, p + ".moe.w13.scale2").as<const float>();
                    m.w13_input_scale = require_tensor(ctx, p + ".moe.w13.input_scale").as<const float>();
                    m.w2_qdata        = require_tensor(ctx, p + ".moe.w2.qdata").as<const uint8_t>();
                    m.w2_scale        = const_cast<uint8_t*>(require_tensor(ctx, p + ".moe.w2.scale").as<const uint8_t>());
                    m.w2_scale2       = require_tensor(ctx, p + ".moe.w2.scale2").as<const float>();
                    m.w2_input_scale  = require_tensor(ctx, p + ".moe.w2.input_scale").as<const float>();
                }
            }

            // 3. Bind Bundled DFly2.1 5L Weights (if present & enabled)
            if (ctx.cfg.enable_dflash2 != 0 && d_uva_embed_tokens_ != nullptr &&
                find_tensor(ctx, "dfly.final_norm") != nullptr) {
                auto& dw = weights_.dfly;
                dw.fus_enorm  = require_tensor(ctx, "dfly.fusion.enorm").ptr;
                dw.fus_hnorm  = require_tensor(ctx, "dfly.fusion.hnorm").ptr;
                dw.fus_eh_w   = require_tensor(ctx, "dfly.fusion.eh_proj").ptr;
                dw.fus_gate0  = require_tensor(ctx, "dfly.fusion.gate0").ptr;
                dw.fus_gate1  = require_tensor(ctx, "dfly.fusion.gate1").ptr;
                dw.fus_gate2  = require_tensor(ctx, "dfly.fusion.gate2").ptr;
                dw.final_norm = require_tensor(ctx, "dfly.final_norm").ptr;
                dw.lc_hnorm   = require_tensor(ctx, "dfly.lc.hnorm").ptr;
                dw.lc_enorm   = require_tensor(ctx, "dfly.lc.enorm").ptr;
                dw.lc_gu_w    = require_tensor(ctx, "dfly.lc.gu").ptr;
                dw.lc_down_w  = require_tensor(ctx, "dfly.lc.down").ptr;
                dw.lc_out_w   = require_tensor(ctx, "dfly.lc.out").ptr;
                dw.lc_slot_sc = require_tensor(ctx, "dfly.lc.slot_scale").ptr;
                dw.conf_w     = require_tensor(ctx, "dfly.conf.weight").ptr;
                dw.conf_b     = require_tensor(ctx, "dfly.conf.bias").ptr;

                MAGNON_CUDA_CHECK(cudaMalloc(&d_dfly_sinks_f32_, HY4_DFLY_LAYERS * HY4_DSA_HEADS * sizeof(float)));
                for (int d = 0; d < HY4_DFLY_LAYERS; ++d) {
                    auto& dl = dw.layers[d];
                    std::string p = "dfly.L" + std::to_string(d);
                    dl.in_ln        = require_tensor(ctx, p + ".in_ln").ptr;
                    dl.post_attn_ln = require_tensor(ctx, p + ".post_attn_ln").ptr;
                    dl.qkv_a_w      = require_tensor(ctx, p + ".attn.qkv_a").ptr;
                    dl.q_a_ln       = require_tensor(ctx, p + ".attn.q_a_ln").ptr;
                    dl.kv_a_ln      = require_tensor(ctx, p + ".attn.kv_a_ln").ptr;
                    dl.kv_b_w       = require_tensor(ctx, p + ".attn.kv_b").ptr;
                    dl.post_proj_ln = require_tensor(ctx, p + ".attn.post_proj_ln").ptr;
                    dl.q_b          = bind_mxfp8(ctx, p + ".attn.q_b",         HY4_DSA_HEADS * HY4_QK_DIM, HY4_Q_LORA);
                    dl.linear_gate  = bind_mxfp8(ctx, p + ".attn.linear_gate", HY4_DSA_HEADS * HY4_QK_DIM, HY4_HIDDEN);
                    dl.o_proj       = bind_mxfp8(ctx, p + ".attn.o",           HY4_HIDDEN, HY4_DSA_HEADS * HY4_QK_DIM);
                    dl.mlp_gu       = bind_mxfp8(ctx, p + ".mlp.gu",           2 * HY4_DFLY_INTER, HY4_HIDDEN);
                    dl.mlp_down     = bind_mxfp8(ctx, p + ".mlp.down",         HY4_HIDDEN, HY4_DFLY_INTER);

                    const auto& tsink = require_tensor(ctx, p + ".attn.sink");
                    float* dst_sf = d_dfly_sinks_f32_ + d * HY4_DSA_HEADS;
                    if (tsink.dtype == MagnonDType::BF16) {
                        hy4_bf16_to_f32_sm120(tsink.as<const __nv_bfloat16>(), dst_sf, HY4_DSA_HEADS, s);
                    } else {
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(dst_sf, tsink.ptr, HY4_DSA_HEADS * sizeof(float), cudaMemcpyDeviceToDevice, s));
                    }
                    dl.sink_f32 = dst_sf;
                }
                dw.valid = true;
            }

            // 3b. Bind 27L SigLIP2 Vision + Perceive Weights (pure BF16 in gpu_vision_arena, if loaded!)
            if (ctx.cfg.enable_vision != 0 && find_tensor(ctx, "vit.embeddings.patch_w") != nullptr) {
                auto& vw = weights_.vision;
                vw.patch_w       = require_tensor(ctx, "vit.embeddings.patch_w").ptr;
                vw.patch_b       = require_tensor(ctx, "vit.embeddings.patch_b").ptr;
                vw.pos_embed     = require_tensor(ctx, "vit.embeddings.pos_embed").ptr;
                vw.perc_norm_w   = require_tensor(ctx, "vit.perceive.norm_w").ptr;
                vw.perc_proj0_w  = require_tensor(ctx, "vit.perceive.proj0_w").ptr;
                vw.perc_proj0_b  = require_tensor(ctx, "vit.perceive.proj0_b").ptr;
                vw.perc_proj2_w  = require_tensor(ctx, "vit.perceive.proj2_w").ptr;
                vw.perc_proj2_b  = require_tensor(ctx, "vit.perceive.proj2_b").ptr;
                vw.image_newline = require_tensor(ctx, "vit.perceive.image_newline").ptr;
                for (int vl = 0; vl < HY4_VIT_LAYERS; ++vl) {
                    auto& vlw = vw.layers[vl];
                    std::string vp = "vit.L" + std::to_string(vl);
                    vlw.in_ln_w   = require_tensor(ctx, vp + ".in_ln.w").ptr;
                    vlw.in_ln_b   = require_tensor(ctx, vp + ".in_ln.b").ptr;
                    vlw.qkv_w     = require_tensor(ctx, vp + ".attn.qkv.w").ptr;
                    vlw.qkv_b     = require_tensor(ctx, vp + ".attn.qkv.b").ptr;
                    vlw.o_w       = require_tensor(ctx, vp + ".attn.o.w").ptr;
                    vlw.o_b       = require_tensor(ctx, vp + ".attn.o.b").ptr;
                    vlw.post_ln_w = require_tensor(ctx, vp + ".post_ln.w").ptr;
                    vlw.post_ln_b = require_tensor(ctx, vp + ".post_ln.b").ptr;
                    vlw.fc1_w     = require_tensor(ctx, vp + ".mlp.fc1.w").ptr;
                    vlw.fc1_b     = require_tensor(ctx, vp + ".mlp.fc1.b").ptr;
                    vlw.fc2_w     = require_tensor(ctx, vp + ".mlp.fc2.w").ptr;
                    vlw.fc2_b     = require_tensor(ctx, vp + ".mlp.fc2.b").ptr;
                }
                vw.valid = true;
            }

            // 4. Sizing Parameters & Compact Static Workspace
            max_reqs_         = std::max(ctx.cfg.max_running_requests, 1);
            max_verify_batch_ = std::max(max_df_batch_, max_reqs_);
            total_req_slots_  = max_reqs_ + 2;
            max_chunk_tokens_ = std::max(512, std::min(ctx.cfg.chunked_prefill_size > 0 ? ctx.cfg.chunked_prefill_size : 4096, 4096));
            const int max_ctx_cap = is_tiered_ ? 1048576 : 524288;
            max_pages_per_req_= (std::min(ctx.cfg.max_context_len > 0 ? ctx.cfg.max_context_len : max_ctx_cap, max_ctx_cap) + HY4_PAGE_SIZE - 1) / HY4_PAGE_SIZE + 8;

            const int req_slots = (ctx.cfg.max_mamba_cache_size > 0) ? ctx.cfg.max_mamba_cache_size : (max_reqs_ + 4);
            max_state_slots_ = std::min(std::max(max_reqs_ + 2, req_slots), 40) + 1; // +1 reserves dummy_sslot!

            allocate_workspace_and_staging();
            engram_hist_.assign(max_state_slots_, EngramHist{});
            mrope_delta_.assign(max_state_slots_, 0);
            mrope_max_pos_.assign(max_state_slots_, -1);
            tail_pos3d_.assign(max_state_slots_, std::array<int32_t, 3>{0, 0, 0});
            page_table_synced_len_.assign(total_req_slots_, 0);
            page_table_mirror_.assign(total_req_slots_, {});

            // 5. Allocate 30L SWA-512 BF16 Ring Pool + 12L DSA Raw-Tail Ring
            const size_t swa_layer_bytes = static_cast<size_t>(max_state_slots_) * HY4_SWA_WINDOW * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            swa_pool_bytes_ = static_cast<size_t>(HY4_NUM_SWA_LAYERS) * swa_layer_bytes;
            MAGNON_CUDA_CHECK(cudaMalloc(&swa_pool_arena_, swa_pool_bytes_));
            MAGNON_CUDA_CHECK(cudaMemsetAsync(swa_pool_arena_, 0, swa_pool_bytes_, s));
            for (int i = 0; i < HY4_NUM_SWA_LAYERS; ++i) {
                swa_kv_rings_[i] = reinterpret_cast<__nv_bfloat16*>(
                    reinterpret_cast<uint8_t*>(swa_pool_arena_) + static_cast<size_t>(i) * swa_layer_bytes
                );
            }
            MAGNON_CUDA_CHECK(cudaMalloc(&d_swa_rings_ptr_, HY4_NUM_SWA_LAYERS * sizeof(__nv_bfloat16*)));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_swa_rings_ptr_, swa_kv_rings_, HY4_NUM_SWA_LAYERS * sizeof(__nv_bfloat16*),
                cudaMemcpyHostToDevice, s
            ));

            const size_t tail_layer_bytes = static_cast<size_t>(max_state_slots_) * 4 * HY4_IDX_DIM * sizeof(__nv_bfloat16);
            raw_tail_bytes_ = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * tail_layer_bytes;
            MAGNON_CUDA_CHECK(cudaMalloc(&raw_tail_arena_, raw_tail_bytes_));
            MAGNON_CUDA_CHECK(cudaMemsetAsync(raw_tail_arena_, 0, raw_tail_bytes_, s));
            for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                dsa_raw_tail_[i] = reinterpret_cast<__nv_bfloat16*>(
                    reinterpret_cast<uint8_t*>(raw_tail_arena_) + static_cast<size_t>(i) * tail_layer_bytes
                );
            }

            // 6. Dynamically Allocate 12L DSA Pure BF16 MLA KV + Compact FlashIndexPool (exact 700 MiB margin!)
            size_t free_b = 0, total_b = 0;
            MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            const size_t safety_margin = 700ULL * 1024 * 1024;
            size_t kv_budget = (free_b > safety_margin) ? (free_b - safety_margin) : (free_b / 2);
            if (ctx.cfg.mem_fraction_static > 0.1f && ctx.cfg.mem_fraction_static < 0.99f) {
                size_t frac_budget = static_cast<size_t>(double(total_b) * ctx.cfg.mem_fraction_static);
                size_t used_now = total_b - free_b;
                if (frac_budget > used_now + safety_margin) {
                    kv_budget = std::min(kv_budget, frac_budget - used_now);
                }
            }

            const size_t kv_per_page_1l  = static_cast<size_t>(HY4_PAGE_SIZE) * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            const size_t ik_per_page_1l  = static_cast<size_t>(HY4_GROUPS_PER_PAGE) * HY4_IDX_DIM;
            const size_t is_per_page_1l  = static_cast<size_t>(HY4_GROUPS_PER_PAGE) * sizeof(float);

            if (!is_tiered_) {
                // ---- S0 Baseline: Coupled 12L Full-GPU BF16 MLA KV + IndexPool ----
                const size_t bytes_per_page_all = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * (kv_per_page_1l + ik_per_page_1l + is_per_page_1l);
                int max_pages = static_cast<int>(std::min<size_t>(kv_budget / bytes_per_page_all, 65536ULL));
                if (const char* cap_env = std::getenv("MAGNON_MAX_KV_TOKENS"); cap_env && std::atoll(cap_env) >= 4096) {
                    int env_pages = static_cast<int>((std::atoll(cap_env) + HY4_PAGE_SIZE - 1) / HY4_PAGE_SIZE);
                    max_pages = std::min(max_pages, std::max(env_pages, 256));
                }
                if (max_pages < 128) {
                    throw std::runtime_error("Insufficient GPU VRAM for Hy4.1-flash DSA MLA KV cache");
                }
                max_kv_pages_ = max_pages;
                dsa_kv_total_bytes_ = static_cast<size_t>(max_kv_pages_) * bytes_per_page_all;
                MAGNON_CUDA_CHECK(cudaMalloc(&dsa_kv_arena_, dsa_kv_total_bytes_));
                uint8_t* cur = reinterpret_cast<uint8_t*>(dsa_kv_arena_);
                for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                    dsa_kv_pool_[i] = reinterpret_cast<__nv_bfloat16*>(cur); cur += static_cast<size_t>(max_kv_pages_) * kv_per_page_1l;
                    dsa_idx_k_[i]   = cur;                                    cur += static_cast<size_t>(max_kv_pages_) * ik_per_page_1l;
                    dsa_idx_s_[i]   = reinterpret_cast<float*>(cur);          cur += static_cast<size_t>(max_kv_pages_) * is_per_page_1l;
                }
            } else {
                // ---- S1/S2/S3/S4 Tiered Sparse KV: Decoupled 12L GPU Index + O(1) Dir + GPU Hot Pool + Host L2 ----
                init_tiered_kv_storage(ctx, kv_budget, s);
            }
            // Device pointer tables for 1-launch batched L2 HiCache / L3 NVMe pack/unpack (288 B total!)
            MAGNON_CUDA_CHECK(cudaMalloc(&d_dsa_kv_ptrs_, HY4_NUM_DSA_LAYERS * sizeof(void*)));
            MAGNON_CUDA_CHECK(cudaMalloc(&d_dsa_ik_ptrs_, HY4_NUM_DSA_LAYERS * sizeof(void*)));
            MAGNON_CUDA_CHECK(cudaMalloc(&d_dsa_is_ptrs_, HY4_NUM_DSA_LAYERS * sizeof(void*)));
            void* h_kv_p[HY4_NUM_DSA_LAYERS];
            void* h_ik_p[HY4_NUM_DSA_LAYERS];
            void* h_is_p[HY4_NUM_DSA_LAYERS];
            for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                h_kv_p[i] = is_tiered_ ? tiered_layers_[i].dsa_kv_slab : dsa_kv_pool_[i];
                h_ik_p[i] = dsa_idx_k_[i];
                h_is_p[i] = dsa_idx_s_[i];
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_dsa_kv_ptrs_, h_kv_p, sizeof(h_kv_p), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_dsa_ik_ptrs_, h_ik_p, sizeof(h_ik_p), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_dsa_is_ptrs_, h_is_p, sizeof(h_is_p), cudaMemcpyHostToDevice, s));

            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

            auto t_end = std::chrono::steady_clock::now();
            ctx.stats.weight_load_ms    = std::chrono::duration<double, std::milli>(t_end - ctx.load_start).count();
            ctx.stats.gpu_weights_bytes = ctx.gpu_target_arena.capacity()
                                        + ctx.gpu_draft_arena.capacity()
                                        + ctx.gpu_vision_arena.capacity();
            ctx.stats.gpu_kv_bytes      = dsa_kv_total_bytes_;
            ctx.stats.gpu_state_bytes   = swa_pool_bytes_ + raw_tail_bytes_ + ws_total_bytes_;
            ctx.stats.gpu_free_bytes    = free_b;
            ctx.stats.host_ple_bytes    = ctx.host_ple_arena.capacity();
            ctx.stats.max_kv_tokens     = static_cast<int64_t>(max_kv_pages_) * HY4_PAGE_SIZE;
            ctx.stats.max_draft_kv_tokens = HY4_DSA_TOPK;
            ctx.loaded = true;

            if (prefill_group_ > 1 && (!moe_sc_.w2_partials || !ordered_dsa_ || !hy4_fixed_lt_plan_sm120())) {
                std::fprintf(stderr, "[Hy4] Grouped prefill requires W4A4, ordered W2/DSA and fixed Lt. Using serial prefill.\n");
                prefill_group_ = 1;
            }
            std::fprintf(
                stderr,
                "[Magnon Hy4.1-flash SM%d%d] Loaded in %.1f ms | KV_Arch=%s Evict=%s Prefetch=%d | GPU_Wt=%.2f GB | Host_Engram=%.2f GB (UVA_Emb=%d) | "
                "DSA_KV=%.2f GB (%lld logical tok, %d pages, hot=%d grp/L, host_L2=%.2f GiB pinned=%.2f GiB) | SWA=%.2f GB (%d slots) | WS=%.2f GB | "
                "Vision=%s | DFly2.1=%s(maxB=%d,tau=%.2f) | Suffix=%s(min=%d,maxB=%d) | MoE=%s | W2=%s | DSA_topk=%s | Lt=%s | DenseAlign=%d | PrefillGroup=%d | Ragged=%d | Graph=%d | Free=%.2f GB\n",
                sm_major_, sm_minor_,
                ctx.stats.weight_load_ms,
                kv_arch_name(kv_arch_), evict_policy_name(evict_policy_), kv_prefetch_ ? 1 : 0,
                ctx.stats.gpu_weights_bytes / 1e9,
                ctx.stats.host_ple_bytes / 1e9,
                uva_emb_registered_ ? 1 : 0,
                dsa_kv_total_bytes_ / 1e9,
                (long long)ctx.stats.max_kv_tokens,
                max_kv_pages_,
                is_tiered_ ? tiered_layers_[0].hot_cap : (max_kv_pages_ * HY4_GROUPS_PER_PAGE),
                tiered_host_kv_bytes_ / (1024.0 * 1024.0 * 1024.0),
                tiered_host_pinned_bytes_ / (1024.0 * 1024.0 * 1024.0),
                swa_pool_bytes_ / 1e9,
                max_state_slots_,
                ws_total_bytes_ / 1e9,
                weights_.vision.valid ? "27L_BF16" : "OFF",
                weights_.dfly.valid ? "ON(W=8)" : "OFF", max_df_batch_, verify_tau_,
                enable_suffix_draft_ ? "ON" : "OFF",
                suffix_min_match_,
                max_verify_batch_,
                force_w4a16_ ? "W4A16_REF" : "W4A4_SM120",
                moe_sc_.w2_partials ? "ordered" : "atomic",
                ordered_dsa_ ? "ordered" : "atomic",
                hy4_fixed_lt_plan_sm120() ? "heuristic" : "auto",
                static_cast<int>(attn_mxfp8_sc_.align), prefill_group_, static_cast<int>(prefill_group_ > 1 && ragged_prefill_),
                enable_cuda_graph_ ? 1 : 0,
                free_b / 1e9
            );
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Hy4.1-flash] finalize_load failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    MagnonStatus warmup_graphs(EngineContext& ctx) override {
        if (!enable_cuda_graph_) return MAGNON_OK;
        try {
            auto t0 = std::chrono::steady_clock::now();
            const int dummy_rslot = max_reqs_ + 1;
            const int dummy_sslot = max_state_slots_ - 1;
            int32_t dummy_pages[4] = {0, 1, 2, 3};
            // Seed dummy DFly state cleanly
            engram_hist_[dummy_sslot] = EngramHist{{1, 1}, 16};
            MagnonDecodeReq req{};
            req.req_slot         = dummy_rslot;
            req.mamba_slot       = dummy_sslot;
            // No committed history is available for a cold tiered graph warmup.
            req.seq_len          = is_tiered_ ? 1 : 16;
            req.last_token_id    = 1;
            req.kv_page_indices  = dummy_pages;
            req.kv_page_capacity = 4;
            req.sampling         = {0.0f, 1.0f, -1, 0, 0, 0, 0};

            MagnonStepResult res{};
            auto saved_stats = ctx.stats;
            // 2 calls: 1st warms cuBLASLt plans, 2nd captures & launches static CUDA Graph!
            decode_step(ctx, &req, 1, &res);
            decode_step(ctx, &req, 1, &res);
            if (is_tiered_) {
                const auto status = invalidate_kv_pages(ctx, dummy_pages, 4);
                if (status != MAGNON_OK) return status;
            }
            ctx.stats = saved_stats;
            ctx.stats.graph_capture_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_OK;
        }
    }

    // ========================================================================
    // 27L SigLIP2 BF16 Vision Encoder + Perceive 2x2 Merger + Row Newlines
    // Zero extra GPU VRAM: reuses d_phase_slab_ (~650 MB), batches frames <= 16,384 patches!
    // ========================================================================
    MagnonStatus encode_vision(
        EngineContext& ctx,
        const uint16_t* host_patches_bf16,
        int32_t num_patches,
        int32_t grid_t,
        int32_t grid_h,
        int32_t grid_w,
        uint16_t* out_embeds_bf16,
        int32_t* out_num_tokens
    ) override {
        if (!weights_.vision.valid) return MAGNON_ERR_UNSUPPORTED;
        if (!host_patches_bf16 || !out_embeds_bf16 || !out_num_tokens) return MAGNON_ERR_INVALID_ARG;
        if (grid_t <= 0 || grid_h <= 0 || grid_w <= 0 || (grid_h & 1) != 0 || (grid_w & 1) != 0) {
            return MAGNON_ERR_INVALID_ARG;
        }
        const int64_t frame_patches = static_cast<int64_t>(grid_h) * grid_w;
        if (static_cast<int64_t>(grid_t) * frame_patches != num_patches || frame_patches > 16384) {
            return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const auto& vw = weights_.vision;

            const int mh = grid_h >> 1;
            const int mw = grid_w >> 1;
            const int out_per_frame = mh * (mw + 1);
            const int max_frames_per_batch = std::max(1, static_cast<int>(16384 / frame_patches));

            // Carve all Vision scratch inside d_phase_slab_ (max 280 MB for 16,384 patches -> 0 extra VRAM!)
            constexpr size_t MAX_VP = 16384;
            constexpr size_t MAX_VM = 4096;
            uint8_t* vp = reinterpret_cast<uint8_t*>(d_phase_slab_);
            auto cv = [&](size_t sz) -> uint8_t* { uint8_t* r = vp; vp += align256(sz); return r; };
            __nv_bfloat16* d_patches  = reinterpret_cast<__nv_bfloat16*>(cv(MAX_VP * HY4_VIT_PATCH_DIM * 2)); // 25.2 MB
            __nv_bfloat16* d_vx       = reinterpret_cast<__nv_bfloat16*>(cv(MAX_VP * HY4_VIT_HIDDEN * 2));    // 37.8 MB
            __nv_bfloat16* d_vln      = reinterpret_cast<__nv_bfloat16*>(cv(MAX_VP * HY4_VIT_HIDDEN * 2));    // 37.8 MB
            __nv_bfloat16* d_vqkv_mlp = reinterpret_cast<__nv_bfloat16*>(cv(MAX_VP * HY4_VIT_INTER * 2));     // 141.0 MB
            __nv_bfloat16* d_vattn    = reinterpret_cast<__nv_bfloat16*>(cv(std::max<size_t>(MAX_VP * HY4_VIT_HIDDEN * 2, MAX_VM * HY4_VIT_PERCEIVE_HID * 2))); // 37.8 MB
            __nv_bfloat16* d_vout     = reinterpret_cast<__nv_bfloat16*>(cv((MAX_VM + 256) * HY4_HIDDEN * 2)); // 26.7 MB
            int32_t*       d_vcu      = reinterpret_cast<int32_t*>(cv((MAX_VP + 16) * sizeof(int32_t)));
            int32_t*       d_vseg     = reinterpret_cast<int32_t*>(cv(MAX_VP * sizeof(int32_t)));

            int frames_done = 0;
            int out_tok_cursor = 0;
            while (frames_done < grid_t) {
                const int tb = std::min(max_frames_per_batch, grid_t - frames_done);
                const int N  = tb * static_cast<int>(frame_patches);
                const int Nm = tb * mh * mw;
                const int Nout = tb * out_per_frame;

                const uint16_t* src_p = host_patches_bf16 + static_cast<size_t>(frames_done) * frame_patches * HY4_VIT_PATCH_DIM;
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    d_patches, src_p,
                    static_cast<size_t>(N) * HY4_VIT_PATCH_DIM * sizeof(uint16_t),
                    cudaMemcpyHostToDevice, s
                ));
                hy4_vit_build_frame_segs_sm120(d_vcu, d_vseg, tb, static_cast<int>(frame_patches), s);

                // 1. Patch Embedding GEMM [N, 768] @ [1152, 768]^T + bias -> d_vx [N, 1152]
                hy4_vit_gemm_bf16_sm120(
                    ctx.streams, d_patches,
                    reinterpret_cast<const __nv_bfloat16*>(vw.patch_w),
                    reinterpret_cast<const __nv_bfloat16*>(vw.patch_b),
                    d_vx, N, HY4_VIT_HIDDEN, HY4_VIT_PATCH_DIM, s
                );

                // 2. Exact PyTorch Bilinear 2D PosEmbed += d_vx, fused with Layer 0 input_layernorm -> d_vln
                hy4_vit_add_pos_embed_ln_sm120(
                    d_vx, d_vln,
                    reinterpret_cast<const __nv_bfloat16*>(vw.pos_embed),
                    reinterpret_cast<const __nv_bfloat16*>(vw.layers[0].in_ln_w),
                    reinterpret_cast<const __nv_bfloat16*>(vw.layers[0].in_ln_b),
                    tb, grid_h, grid_w, HY4_RMS_EPS, s
                );

                // 3. 27 SigLIP2 Transformer Layers (SM120 BF16 Tensor Core GEMMs + FlashAttention-2 + Fused Res+LN)
                for (int vl = 0; vl < HY4_VIT_LAYERS; ++vl) {
                    const auto& l = vw.layers[vl];
                    // Fused QKV [N, 1152] @ [3456, 1152]^T + bias -> d_vqkv_mlp [N, 3456]
                    hy4_vit_gemm_bf16_sm120(
                        ctx.streams, d_vln,
                        reinterpret_cast<const __nv_bfloat16*>(l.qkv_w),
                        reinterpret_cast<const __nv_bfloat16*>(l.qkv_b),
                        d_vqkv_mlp, N, 3 * HY4_VIT_HIDDEN, HY4_VIT_HIDDEN, s
                    );
                    // Bidirectional Varlen SM120 BF16 TC FlashAttention-2 (D=72, reads QKV directly!)
                    hy4_vit_flash_attn_tc_sm120(d_vqkv_mlp, d_vattn, d_vcu, d_vseg, N, s);
                    // O Proj [N, 1152] @ [1152, 1152]^T -> d_vqkv_mlp
                    hy4_vit_gemm_bf16_sm120(
                        ctx.streams, d_vattn,
                        reinterpret_cast<const __nv_bfloat16*>(l.o_w),
                        nullptr,
                        d_vqkv_mlp, N, HY4_VIT_HIDDEN, HY4_VIT_HIDDEN, s
                    );
                    // Fused x += o_out + o_b; d_vln = post_attention_layernorm(x)
                    hy4_vit_bias_res_ln_sm120(
                        d_vx, d_vqkv_mlp, reinterpret_cast<const __nv_bfloat16*>(l.o_b),
                        d_vln,
                        reinterpret_cast<const __nv_bfloat16*>(l.post_ln_w),
                        reinterpret_cast<const __nv_bfloat16*>(l.post_ln_b),
                        N, HY4_RMS_EPS, s
                    );
                    // MLP fc1 [N, 1152] @ [4304, 1152]^T -> fused bias + exact erf GELU
                    hy4_vit_gemm_bf16_sm120(
                        ctx.streams, d_vln,
                        reinterpret_cast<const __nv_bfloat16*>(l.fc1_w),
                        nullptr,
                        d_vqkv_mlp, N, HY4_VIT_INTER, HY4_VIT_HIDDEN, s
                    );
                    hy4_vit_bias_gelu_exact_sm120(
                        d_vqkv_mlp, reinterpret_cast<const __nv_bfloat16*>(l.fc1_b), N, HY4_VIT_INTER, s
                    );
                    // MLP fc2 [N, 4304] @ [1152, 4304]^T -> d_vattn
                    hy4_vit_gemm_bf16_sm120(
                        ctx.streams, d_vqkv_mlp,
                        reinterpret_cast<const __nv_bfloat16*>(l.fc2_w),
                        nullptr,
                        d_vattn, N, HY4_VIT_HIDDEN, HY4_VIT_INTER, s
                    );
                    // Fused x += fc2_out + fc2_b; if next layer -> next input_layernorm!
                    if (vl + 1 < HY4_VIT_LAYERS) {
                        const auto& nl = vw.layers[vl + 1];
                        hy4_vit_bias_res_ln_sm120(
                            d_vx, d_vattn, reinterpret_cast<const __nv_bfloat16*>(l.fc2_b),
                            d_vln,
                            reinterpret_cast<const __nv_bfloat16*>(nl.in_ln_w),
                            reinterpret_cast<const __nv_bfloat16*>(nl.in_ln_b),
                            N, HY4_RMS_EPS, s
                        );
                    } else {
                        hy4_vit_bias_res_ln_sm120(
                            d_vx, d_vattn, reinterpret_cast<const __nv_bfloat16*>(l.fc2_b),
                            nullptr, nullptr, nullptr, N, HY4_RMS_EPS, s
                        );
                    }
                }

                // 4. Perceive 2x2 Spatial Merger (RMSNorm -> Conv2d(k=2,s=2) -> exact GELU -> Conv2d(k=1) -> +image_newline)
                hy4_vit_perceive_rmsnorm_gather2x2_sm120(
                    d_vx, reinterpret_cast<const __nv_bfloat16*>(vw.perc_norm_w),
                    d_vqkv_mlp, tb, grid_h, grid_w, HY4_RMS_EPS, s
                );
                hy4_vit_gemm_bf16_sm120(
                    ctx.streams, d_vqkv_mlp,
                    reinterpret_cast<const __nv_bfloat16*>(vw.perc_proj0_w),
                    nullptr,
                    d_vattn, Nm, HY4_VIT_PERCEIVE_HID, HY4_VIT_PERCEIVE_HID, s
                );
                hy4_vit_bias_gelu_exact_sm120(
                    d_vattn, reinterpret_cast<const __nv_bfloat16*>(vw.perc_proj0_b), Nm, HY4_VIT_PERCEIVE_HID, s
                );
                hy4_vit_gemm_bf16_sm120(
                    ctx.streams, d_vattn,
                    reinterpret_cast<const __nv_bfloat16*>(vw.perc_proj2_w),
                    nullptr,
                    d_vqkv_mlp, Nm, HY4_HIDDEN, HY4_VIT_PERCEIVE_HID, s
                );
                hy4_vit_perceive_bias_newline_sm120(
                    d_vqkv_mlp,
                    reinterpret_cast<const __nv_bfloat16*>(vw.perc_proj2_b),
                    reinterpret_cast<const __nv_bfloat16*>(vw.image_newline),
                    d_vout, tb, mh, mw, s
                );

                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    out_embeds_bf16 + static_cast<size_t>(out_tok_cursor) * HY4_HIDDEN,
                    d_vout,
                    static_cast<size_t>(Nout) * HY4_HIDDEN * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost, s
                ));
                out_tok_cursor += Nout;
                frames_done += tb;
            }
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            *out_num_tokens = out_tok_cursor;
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Hy4.1-flash] encode_vision failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    // ========================================================================
    // Golden Logit Audit (Exact FP32 lm_head logits for last token)
    // ========================================================================
    MagnonStatus eval_last_logits(
        EngineContext& ctx,
        const int32_t* token_ids,
        int32_t num_tokens,
        float* out_logits_f32,
        int32_t vocab_size
    ) override {
        if (!token_ids || num_tokens <= 0 || !out_logits_f32 || vocab_size < HY4_VOCAB) {
            return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;

            const int req_slot   = max_reqs_;
            const int state_slot = max_state_slots_ - 1;
            const int total_pages = (num_tokens + HY4_PAGE_SIZE - 1) / HY4_PAGE_SIZE;
            if (total_pages > max_kv_pages_ || total_pages > max_pages_per_req_) {
                return MAGNON_ERR_OOM;
            }

            std::vector<int32_t> id_pages(total_pages);
            for (int i = 0; i < total_pages; ++i) id_pages[i] = i;
            sync_page_table(req_slot, id_pages.data(), total_pages, true, s);
            engram_hist_[state_slot] = EngramHist{};

            int offset = 0;
            while (offset < num_tokens) {
                int chunk = std::min(max_chunk_tokens_, num_tokens - offset);
                bool is_last = (offset + chunk == num_tokens);
                run_prefill_chunk(ctx, token_ids + offset, chunk, offset, req_slot, state_slot, is_last, s);
                if (!is_last) wait_prefill_staging();
                if (is_last) {
                    const __nv_bfloat16* last_res4 = d_res4_ + static_cast<int64_t>(chunk - 1) * HY4_HC_FLAT;
                    hy4_ihc_head_norm_sm120(
                        last_res4, weights_.hc_head_fn, weights_.hc_head_scale, weights_.hc_head_base,
                        reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w), d_final_h_, 1, HY4_RMS_EPS, s
                    );
                    hy4_bf16_linear_sm120(
                        ctx.streams, d_final_h_, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                        nullptr, d_logits_f32_, 1, HY4_VOCAB, HY4_HIDDEN, /*out_fp32=*/true, s
                    );
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(out_logits_f32, d_logits_f32_, HY4_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, s));
                }
                offset += chunk;
            }
            finish_kv_step(s);
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Hy4.1-flash] eval_last_logits failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    // ========================================================================
    // Chunked Prefill (42L Target + CPU Async Engram + Hybrid SWA/DSA MLA + DFly2.1 Anchor Capture)
    // ========================================================================
    // A non-final chunk returns before sampling synchronizes the compute
    // stream. Before another chunk refills the pinned staging buffers and
    // the two device Engram slots, wait for their last consumer.
    void wait_prefill_staging() {
        MAGNON_CUDA_CHECK(cudaEventSynchronize(eng_consumed_evt_[HY4_NUM_ENGRAM_LAYERS - 1]));
    }

    static_assert(kHy4SegmentRows <= HY4_ATTN_TILE);
    struct PrefillSegment {
        int index;
        int offset;
        int rows;
    };

    void finish_prefill(EngineContext& ctx, const MagnonPrefillReq& req, const __nv_bfloat16* last_res4,
                        MagnonStepResult& result, cudaStream_t s) {
        const int sslot = req.mamba_slot;
        const int end_pos = req.cached_prefix_len + req.num_new_tokens;
        hy4_ihc_head_norm_sm120(
            last_res4, weights_.hc_head_fn, weights_.hc_head_scale, weights_.hc_head_base,
            reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w), d_final_h_, 1, HY4_RMS_EPS, s
        );
        if (weights_.dfly.valid) {
            // Save Target anchor final_hidden [3072] for DFly2.1 mtp_fusion!
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_dfly_target_h_ + static_cast<size_t>(sslot) * HY4_HIDDEN,
                d_final_h_, HY4_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s
            ));
        }
        hy4_bf16_linear_sm120(
            ctx.streams, d_final_h_, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
            nullptr, d_logits_f32_, 1, HY4_VOCAB, HY4_HIDDEN, /*out_fp32=*/true, s
        );
        Hy4SampleCfg scfg{
            req.sampling.temperature, req.sampling.top_p, req.sampling.top_k,
            req.sampling.seed, req.sampling.return_logprobs, req.sampling.top_logprobs_num
        };
        int32_t step_v = end_pos;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_sample_cfg_, &scfg, sizeof(scfg), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_step_ctrs_, &step_v, sizeof(int32_t), cudaMemcpyHostToDevice, s));
        hy4_sample_f32_batch_sm120(d_logits_f32_, d_sample_cfg_, d_step_ctrs_, d_sample_out_, 1, HY4_VOCAB, s);
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_sample_out_, d_sample_out_, sizeof(Hy4SampleOut), cudaMemcpyDeviceToHost, s));
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

        result.num_accepted         = 1;
        result.accepted_tokens[0]   = h_sample_out_[0].token_id;
        result.accepted_logprobs[0] = h_sample_out_[0].logprob;
        if (req.sampling.return_logprobs) {
            int tn = std::min(req.sampling.top_logprobs_num, 16);
            for (int k = 0; k < tn; ++k) {
                result.top_ids[0][k]      = h_sample_out_[0].top_ids[k];
                result.top_logprobs[0][k] = h_sample_out_[0].top_logprobs[k];
            }
        }
    }

    MagnonStatus prefill(
        EngineContext& ctx,
        const MagnonPrefillReq* reqs,
        int32_t num_reqs,
        MagnonStepResult* out_results
    ) override {
        if (!reqs || num_reqs <= 0 || !out_results) return MAGNON_ERR_INVALID_ARG;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;

            int group_end = 0;
            int group_size = 1;
            for (int r = 0; r < num_reqs; ++r) {
                const auto& req = reqs[r];
                std::memset(&out_results[r], 0, sizeof(MagnonStepResult));
                out_results[r].req_slot = req.req_slot;

                const int rslot = req.req_slot;
                const int sslot = req.mamba_slot;
                const int total_new = req.num_new_tokens;
                const int end_pos = req.cached_prefix_len + total_new;
                const int num_pages = (end_pos + HY4_PAGE_SIZE - 1) / HY4_PAGE_SIZE;

                if (rslot < 0 || rslot >= total_req_slots_ || sslot < 0 || sslot >= max_state_slots_) {
                    return MAGNON_ERR_INVALID_ARG;
                }
                if (req.cached_prefix_len == 0) {
                    engram_hist_[sslot]   = EngramHist{};
                    mrope_delta_[sslot]   = 0;
                    mrope_max_pos_[sslot] = -1;
                    tail_pos3d_[sslot]    = {0, 0, 0};
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_mrope_deltas_ + sslot, &mrope_delta_[sslot], sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_tail_pos3d_ + sslot * 3, tail_pos3d_[sslot].data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    if (suffix_ws_.hist_buf && sslot < suffix_ws_.max_mamba_slots) {
                        MAGNON_CUDA_CHECK(cudaMemsetAsync(
                            suffix_ws_.hist_buf + static_cast<size_t>(sslot) * sm89::SuffixWorkspace::HIST_SIZE,
                            0xFF, static_cast<size_t>(sm89::SuffixWorkspace::HIST_SIZE) * sizeof(int32_t), s
                        ));
                    }
                }
                if (req.kv_page_indices != nullptr) {
                    sync_page_table(rslot, req.kv_page_indices, num_pages, false, s);
                } else {
                    std::vector<int32_t> id_p(num_pages);
                    for (int i = 0; i < num_pages; ++i) id_p[i] = i;
                    sync_page_table(rslot, id_p.data(), num_pages, true, s);
                }

                if (r == group_end) {
                    group_size = prefill_group_ > 1
                        ? hy4_prefill_group_size(reqs + r, num_reqs - r, ragged_prefill_, prefill_group_, max_chunk_tokens_)
                        : 1;
                    group_end = r + group_size;
                    if (trace_prefill_) {
                        std::fprintf(stderr, "[Hy4 P2] batch=%d start=%d group=%d rows=%d prefix=%d final=%d",
                                     num_reqs, r, group_size, total_new, req.cached_prefix_len, req.is_final_chunk);
                        for (int i = 1; i < group_size; ++i) std::fprintf(stderr, " +%d", reqs[r + i].num_new_tokens);
                        std::fputc('\n', stderr);
                    }
                }
                if (group_size > 1) {
                    // All page tables must be present before the first attention layer.
                    if (r + 1 < group_end) continue;
                    const int start = group_end - group_size;
                    run_prefill_chunk(ctx, req.token_ids, total_new, 0, rslot, sslot,
                                      req.is_final_chunk && weights_.dfly.valid, s,
                                      nullptr, nullptr, 0, nullptr, reqs + start, group_size);
                    if (req.is_final_chunk) {
                        int end = 0;
                        for (int i = start; i < group_end; ++i) {
                            end += reqs[i].num_new_tokens;
                            finish_prefill(ctx, reqs[i], d_res4_ + (end - 1) * HY4_HC_FLAT, out_results[i], s);
                        }
                    } else if (group_end < num_reqs) {
                        wait_prefill_staging();
                    }
                    continue;
                }

                int vis_cursor = 0;
                int offset = 0;
                while (offset < total_new) {
                    int chunk = std::min(max_chunk_tokens_, total_new - offset);
                    int past_len = req.cached_prefix_len + offset;
                    bool is_last = (offset + chunk == total_new);
                    bool capture_dfly = (is_last && req.is_final_chunk && weights_.dfly.valid);

                    // Prepare optional 3D MRoPE slice [3, chunk] for this chunk
                    const int32_t* chunk_pos3d_dev = nullptr;
                    if (req.positions_3d != nullptr) {
                        for (int ax = 0; ax < 3; ++ax) {
                            const int32_t* src_ax = req.positions_3d + static_cast<size_t>(ax) * total_new + offset;
                            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                                d_prefill_pos3d_ + static_cast<size_t>(ax) * chunk,
                                src_ax, static_cast<size_t>(chunk) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, s
                            ));
                            for (int t = 0; t < chunk; ++t) {
                                if (src_ax[t] > mrope_max_pos_[sslot]) mrope_max_pos_[sslot] = src_ax[t];
                            }
                        }
                        chunk_pos3d_dev = d_prefill_pos3d_;
                    } else if (mrope_delta_[sslot] != 0) {
                        // Text continuation after a multimodal cached prefix: apply mrope_delta on all 3 axes!
                        std::vector<int32_t> h_p3(static_cast<size_t>(3) * chunk);
                        int dlt = mrope_delta_[sslot];
                        for (int t = 0; t < chunk; ++t) {
                            int p = past_len + t + dlt;
                            h_p3[t] = p; h_p3[chunk + t] = p; h_p3[2 * chunk + t] = p;
                        }
                        if (past_len + chunk - 1 + dlt > mrope_max_pos_[sslot]) {
                            mrope_max_pos_[sslot] = past_len + chunk - 1 + dlt;
                        }
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                            d_prefill_pos3d_, h_p3.data(), h_p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s
                        ));
                        chunk_pos3d_dev = d_prefill_pos3d_;
                    }

                    // Count visual tokens in this chunk & slice req.vision_embeds_bf16 cleanly
                    const uint16_t* chunk_vis_ptr = nullptr;
                    int chunk_vis_rem = 0;
                    if (req.vision_embeds_bf16 != nullptr && vis_cursor < req.num_vision_tokens) {
                        chunk_vis_ptr = req.vision_embeds_bf16 + static_cast<size_t>(vis_cursor) * HY4_HIDDEN;
                        chunk_vis_rem = req.num_vision_tokens - vis_cursor;
                    }
                    int vis_used = 0;
                    run_prefill_chunk(
                        ctx, req.token_ids + offset, chunk, past_len, rslot, sslot, capture_dfly, s,
                        chunk_pos3d_dev, chunk_vis_ptr, chunk_vis_rem, &vis_used
                    );
                    vis_cursor += vis_used;

                    // Carry forward exact MRoPE delta & open IndexPool 4-token group's token-0 pos3d!
                    const int chunk_end = past_len + chunk;
                    if (chunk_pos3d_dev != nullptr) {
                        mrope_delta_[sslot] = mrope_max_pos_[sslot] + 1 - chunk_end;
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                            d_mrope_deltas_ + sslot, &mrope_delta_[sslot], sizeof(int32_t), cudaMemcpyHostToDevice, s
                        ));
                        const int tail_start = (chunk_end / 4) * 4;
                        if (chunk_end > tail_start && tail_start >= past_len) {
                            const int rel = tail_start - past_len;
                            if (req.positions_3d != nullptr) {
                                tail_pos3d_[sslot][0] = req.positions_3d[0 * total_new + offset + rel];
                                tail_pos3d_[sslot][1] = req.positions_3d[1 * total_new + offset + rel];
                                tail_pos3d_[sslot][2] = req.positions_3d[2 * total_new + offset + rel];
                            } else {
                                int p = tail_start + mrope_delta_[sslot];
                                tail_pos3d_[sslot] = {p, p, p};
                            }
                            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                                d_tail_pos3d_ + sslot * 3, tail_pos3d_[sslot].data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s
                            ));
                        }
                    }

                    if (is_last && req.is_final_chunk) {
                        const __nv_bfloat16* last_res4 = d_res4_ + static_cast<int64_t>(chunk - 1) * HY4_HC_FLAT;
                        finish_prefill(ctx, req, last_res4, out_results[r], s);
                    } else if (!is_last || r + 1 < num_reqs) {
                        wait_prefill_staging();
                    }
                    offset += chunk;
                }
            }
            finish_kv_step(s);
            return MAGNON_OK;
        } catch (const RawPoolFull& e) {
            std::fprintf(stderr, "[Magnon Hy4.1-flash] %s\n", e.what());
            return MAGNON_ERR_OOM;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Hy4.1-flash] prefill failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    // ========================================================================
    // Batched Decode Step: Built-in DFly2.1 W=8 Speculative OR W=1 Target,
    // with Static-Shape Bucketed CUDA Graph Capture & Replay!
    // ========================================================================
    MagnonStatus decode_step(
        EngineContext& ctx,
        const MagnonDecodeReq* reqs,
        int32_t num_reqs,
        MagnonStepResult* out_results
    ) override {
        if (!reqs || num_reqs <= 0 || !out_results) return MAGNON_ERR_INVALID_ARG;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const int B = num_reqs;
            if (B > max_reqs_) return MAGNON_ERR_INVALID_ARG;

            bool use_dfly = weights_.dfly.valid && (B <= max_df_batch_);
            if (ctx.cfg.enable_auto_bypass && B >= std::max(ctx.cfg.auto_bypass_min_bs, max_df_batch_ + 1)) {
                use_dfly = false;
            }
            bool can_verify_w8 = (B <= max_verify_batch_);

            std::vector<int32_t> h_rslots(B), h_sslots(B), h_past(B), h_steps(B);
            std::vector<Hy4SampleCfg> h_scfg(B);
            int max_seq_len = 0;

            for (int b = 0; b < B; ++b) {
                const auto& req = reqs[b];
                h_rslots[b] = req.req_slot;
                h_sslots[b] = req.mamba_slot;
                h_past[b]   = req.seq_len;
                h_steps[b]  = req.seq_len + 1;
                h_scfg[b]   = Hy4SampleCfg{
                    req.sampling.temperature, req.sampling.top_p, req.sampling.top_k,
                    req.sampling.seed, req.sampling.return_logprobs, req.sampling.top_logprobs_num
                };
                if (req.seq_len + HY4_DFLY_VERIFY_WIDTH > max_kv_pages_ * HY4_PAGE_SIZE) {
                    use_dfly = false;
                    can_verify_w8 = false;
                }
                const bool may_verify_w8 = use_dfly || (enable_suffix_draft_ && can_verify_w8);
                max_seq_len = std::max(max_seq_len, req.seq_len + (may_verify_w8 ? HY4_DFLY_VERIFY_WIDTH : 1));

                if (req.kv_page_indices != nullptr) {
                    int need_pages = std::min((req.seq_len + 16 + HY4_PAGE_SIZE - 1) / HY4_PAGE_SIZE, req.kv_page_capacity);
                    sync_page_table(req.req_slot, req.kv_page_indices, need_pages, false, s);
                } else {
                    int need_pages = (req.seq_len + 16 + HY4_PAGE_SIZE - 1) / HY4_PAGE_SIZE;
                    if (need_pages > page_table_synced_len_[req.req_slot]) {
                        std::vector<int32_t> id_p(need_pages);
                        for (int i = 0; i < need_pages; ++i) id_p[i] = i;
                        sync_page_table(req.req_slot, id_p.data(), need_pages, false, s);
                    }
                }
            }

            // Bucket max_seq_len so CUDA Graph IndexPool & Split-KV launch shapes are 100% static!
            int seq_bucket = 0;
            int graph_seq_len = 2044;
            if (max_seq_len <= 255)        { seq_bucket = 0; graph_seq_len = 255;     }
            else if (max_seq_len <= 2044)  { seq_bucket = 1; graph_seq_len = 2044;    }
            else if (max_seq_len <= 8192)  { seq_bucket = 2; graph_seq_len = 8192;    }
            else if (max_seq_len <= 32768) { seq_bucket = 3; graph_seq_len = 32768;   }
            else if (max_seq_len <= 131072){ seq_bucket = 4; graph_seq_len = 131072;  }
            else if (max_seq_len <= 524288){ seq_bucket = 5; graph_seq_len = 524288;  }
            else                           { seq_bucket = 6; graph_seq_len = 1048576; }

            // Upload per-step static metadata BEFORE graph launches!
            const int W_step = (use_dfly || (enable_suffix_draft_ && can_verify_w8)) ? HY4_DFLY_VERIFY_WIDTH : 1;
            std::vector<int32_t> h_row_ss(static_cast<size_t>(B) * W_step);
            for (int b = 0; b < B; ++b) {
                for (int w = 0; w < W_step; ++w) h_row_ss[b * W_step + w] = h_sslots[b];
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_req_slots_,       h_rslots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_state_slots_,     h_sslots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_row_state_slots_, h_row_ss.data(), h_row_ss.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_past_lens_,       h_past.data(),   B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_sample_cfg_,      h_scfg.data(),   B * sizeof(Hy4SampleCfg), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_step_ctrs_,       h_steps.data(),  B * sizeof(int32_t), cudaMemcpyHostToDevice, s));

            if (use_dfly) {
                return run_dfly21_w8_step(ctx, reqs, B, seq_bucket, graph_seq_len, out_results, s);
            }
            // Wave C3: GPU Suffix Mode 1A for B > max_df_batch_ (up to max_verify_batch_ = 32, default ON, honors --no-suffix!)
            if (enable_suffix_draft_ && can_verify_w8 && suffix_ws_.hist_buf) {
                for (int b = 0; b < B; ++b) {
                    const int32_t anc = reqs[b].last_token_id;
                    h_suffix_anchors_[b] = anc;
                    for (int k = 0; k < 8; ++k) h_verify_toks_[b * 8 + k] = anc;
                }
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_suffix_anchors_, h_suffix_anchors_, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, h_verify_toks_, static_cast<size_t>(B) * 8 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                sm89::suffix_search_apply_sm89(
                    suffix_ws_, d_state_slots_, d_past_lens_, d_suffix_anchors_,
                    d_verify_toks_, nullptr, nullptr,
                    B, suffix_min_match_, 64, suffix_min_match_, /*apply_override=*/true, s
                );
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_suffix_best_keys_, suffix_ws_.best_keys, B * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                int n_hit = 0;
                for (int b = 0; b < B; ++b) {
                    if (static_cast<int32_t>(h_suffix_best_keys_[b] >> 32) >= suffix_min_match_) ++n_hit;
                }
                if (n_hit * 2 >= B) {
                    ctx.stats.total_suffix_skips += 1;
                    if (verify_tau_ > 0.0f) upload_verify_len(d_verify_len_, B, true, s);
                    return run_verify_w8_after_draft(ctx, reqs, B, seq_bucket, graph_seq_len, out_results, /*used_suffix=*/true, s);
                }
                return run_target_w1_step(ctx, reqs, B, seq_bucket, graph_seq_len, out_results, /*suffix_already_prepped=*/true, s);
            }
            return run_target_w1_step(ctx, reqs, B, seq_bucket, graph_seq_len, out_results, /*suffix_already_prepped=*/false, s);
        } catch (const RawPoolFull& e) {
            std::fprintf(stderr, "[Magnon Hy4.1-flash] %s\n", e.what());
            return MAGNON_ERR_OOM;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Hy4.1-flash] decode_step failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    MagnonStatus clone_mamba_state(EngineContext& ctx, int32_t src_slot, int32_t dst_slot) override {
        if (src_slot < 0 || src_slot >= max_state_slots_ || dst_slot < 0 || dst_slot >= max_state_slots_) {
            return MAGNON_ERR_INVALID_ARG;
        }
        if (src_slot == dst_slot) return MAGNON_OK;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const size_t swa_slot_b = static_cast<size_t>(HY4_SWA_WINDOW) * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            for (int i = 0; i < HY4_NUM_SWA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    swa_kv_rings_[i] + static_cast<size_t>(dst_slot) * HY4_SWA_WINDOW * HY4_KV_CACHED_DIM,
                    swa_kv_rings_[i] + static_cast<size_t>(src_slot) * HY4_SWA_WINDOW * HY4_KV_CACHED_DIM,
                    swa_slot_b, cudaMemcpyDeviceToDevice, s
                ));
            }
            const size_t tail_slot_b = 4ULL * HY4_IDX_DIM * sizeof(__nv_bfloat16);
            for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    dsa_raw_tail_[i] + static_cast<size_t>(dst_slot) * 4 * HY4_IDX_DIM,
                    dsa_raw_tail_[i] + static_cast<size_t>(src_slot) * 4 * HY4_IDX_DIM,
                    tail_slot_b, cudaMemcpyDeviceToDevice, s
                ));
                if (is_tiered_) {
                    const auto& ld = tiered_layers_[i];
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                        ld.dsa_kv_slab + static_cast<size_t>(ld.tail_tok_base + dst_slot * 4) * HY4_KV_CACHED_DIM,
                        ld.dsa_kv_slab + static_cast<size_t>(ld.tail_tok_base + src_slot * 4) * HY4_KV_CACHED_DIM,
                        4ULL * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s
                    ));
                }
            }
            if (d_dfly_target_h_) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    d_dfly_target_h_ + static_cast<size_t>(dst_slot) * HY4_HIDDEN,
                    d_dfly_target_h_ + static_cast<size_t>(src_slot) * HY4_HIDDEN,
                    HY4_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s
                ));
                for (int d = 0; d < HY4_DFLY_LAYERS; ++d) {
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                        d_dfly_target_topk_ + (static_cast<size_t>(d) * max_state_slots_ + dst_slot) * HY4_DSA_TOPK,
                        d_dfly_target_topk_ + (static_cast<size_t>(d) * max_state_slots_ + src_slot) * HY4_DSA_TOPK,
                        HY4_DSA_TOPK * sizeof(int32_t), cudaMemcpyDeviceToDevice, s
                    ));
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                        d_dfly_target_tlen_ + static_cast<size_t>(d) * max_state_slots_ + dst_slot,
                        d_dfly_target_tlen_ + static_cast<size_t>(d) * max_state_slots_ + src_slot,
                        sizeof(int32_t), cudaMemcpyDeviceToDevice, s
                    ));
                }
            }
            if (suffix_ws_.hist_buf) {
                sm89::suffix_clone_slot_sm89(suffix_ws_, src_slot, dst_slot, s);
            }
            engram_hist_[dst_slot]   = engram_hist_[src_slot];
            mrope_delta_[dst_slot]   = mrope_delta_[src_slot];
            mrope_max_pos_[dst_slot] = mrope_max_pos_[src_slot];
            tail_pos3d_[dst_slot]    = tail_pos3d_[src_slot];
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_mrope_deltas_ + dst_slot, d_mrope_deltas_ + src_slot, sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_tail_pos3d_ + dst_slot * 3, d_tail_pos3d_ + src_slot * 3, 3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus reset_req_slot(EngineContext&, int32_t req_slot) override {
        if (req_slot >= 0 && req_slot < total_req_slots_) {
            page_table_synced_len_[req_slot] = 0;
            page_table_mirror_[req_slot].clear();
        }
        if (req_slot >= 0 && req_slot < max_state_slots_) {
            engram_hist_[req_slot]   = EngramHist{};
            mrope_delta_[req_slot]   = 0;
            mrope_max_pos_[req_slot] = -1;
            tail_pos3d_[req_slot]    = {0, 0, 0};
        }
        return MAGNON_OK;
    }

    // ========================================================================
    // L2 Host RAM HiCache (THP-backed mmap + 1.5 TB/s Batched GPU Page Pack/Unpack)
    // Zero extra GPU VRAM: reuses d_phase_slab_ (64 MiB) + 64 MiB pinned bounce!
    // ========================================================================
    static constexpr size_t HY4_L2_PAGE_BYTES =
        static_cast<size_t>(HY4_NUM_DSA_LAYERS) *
        (static_cast<size_t>(HY4_PAGE_SIZE) * HY4_KV_CACHED_DIM * 2ULL +
         static_cast<size_t>(HY4_GROUPS_PER_PAGE) * HY4_IDX_DIM +
         static_cast<size_t>(HY4_GROUPS_PER_PAGE) * sizeof(float)); // 227,520 B exact!

    struct Hy4L2StateMeta {
        EngramHist engram{};
        int32_t    mrope_delta   = 0;
        int32_t    mrope_max_pos = -1;
        int32_t    tail_pos3d[3]{0, 0, 0};
    };

    void release_hicache() {
        if (l2_kv_host_)    { munmap(l2_kv_host_, l2_kv_mmap_bytes_);       l2_kv_host_ = nullptr; }
        if (l2_state_host_) { munmap(l2_state_host_, l2_state_mmap_bytes_); l2_state_host_ = nullptr; }
        if (h_hc_bounce_)   { cudaFreeHost(h_hc_bounce_);                   h_hc_bounce_ = nullptr; }
        if (d_hc_page_ids_) { cudaFree(d_hc_page_ids_);                     d_hc_page_ids_ = nullptr; }
        l2_kv_mmap_bytes_ = 0;
        l2_state_mmap_bytes_ = 0;
        l2_kv_pages_ = 0;
        l2_state_slots_ = 0;
        l2_state_meta_.clear();
    }

    MagnonStatus hicache_init(
        EngineContext& ctx, uint64_t host_budget_bytes,
        int32_t* out_l2_kv_pages, int32_t* out_l2_mamba_slots
    ) override {
        if (!ctx.loaded || !out_l2_kv_pages || !out_l2_mamba_slots) return MAGNON_ERR_INVALID_ARG;
        if (is_tiered_) {
            // Tiered Sparse KV already owns Host L2 full history (up to 44 GiB); skip legacy L1->L2 HiCache!
            *out_l2_kv_pages = 0;
            *out_l2_mamba_slots = 0;
            return MAGNON_OK;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            release_hicache();
            *out_l2_kv_pages = 0;
            *out_l2_mamba_slots = 0;
            if (host_budget_bytes < 128ULL * 1024 * 1024) return MAGNON_OK;

            const size_t swa_slot_b  = static_cast<size_t>(HY4_NUM_SWA_LAYERS) * HY4_SWA_WINDOW * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            const size_t tail_slot_b = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * 4ULL * HY4_IDX_DIM * sizeof(__nv_bfloat16);
            const size_t dfly_slot_b = weights_.dfly.valid
                ? (HY4_HIDDEN * sizeof(__nv_bfloat16) +
                   static_cast<size_t>(HY4_DFLY_LAYERS) * HY4_DSA_TOPK * sizeof(int32_t) +
                   static_cast<size_t>(HY4_DFLY_LAYERS) * sizeof(int32_t))
                : 0ULL;
            const size_t suf_slot_b  = suffix_ws_.hist_buf
                ? (static_cast<size_t>(sm89::SuffixWorkspace::HIST_SIZE) * sizeof(int32_t))
                : 0ULL;
            l2_state_slot_bytes_ = ((swa_slot_b + tail_slot_b + dfly_slot_b + suf_slot_b) + 4095ULL) & ~4095ULL;

            // Allocate up to 25% (min 4 slots if fits, max 128 slots) for SWA+IndexPool+DFly checkpoints, rest for 12L DSA KV pages!
            uint64_t st_target = static_cast<uint64_t>(double(host_budget_bytes) * 0.25);
            int32_t n_state = static_cast<int32_t>(st_target / l2_state_slot_bytes_);
            if (n_state < 4 && host_budget_bytes >= 4ULL * l2_state_slot_bytes_ + 64ULL * 1024 * 1024) {
                n_state = 4;
            } else if (n_state < 2 && host_budget_bytes >= 2ULL * l2_state_slot_bytes_ + 32ULL * 1024 * 1024) {
                n_state = 2;
            }
            n_state = std::min<int32_t>(n_state, 128);
            uint64_t st_total = static_cast<uint64_t>(n_state) * l2_state_slot_bytes_;
            uint64_t kv_budget = (host_budget_bytes > st_total) ? (host_budget_bytes - st_total) : 0;
            int32_t n_pages = static_cast<int32_t>(std::min<uint64_t>(kv_budget / HY4_L2_PAGE_BYTES, 2000000ULL));
            if (n_pages < 64) return MAGNON_OK;

            l2_kv_mmap_bytes_    = ((static_cast<size_t>(n_pages) * HY4_L2_PAGE_BYTES) + 4095ULL) & ~4095ULL;
            l2_state_mmap_bytes_ = (n_state > 0) ? (((st_total) + 4095ULL) & ~4095ULL) : 0;

            void* kv_p = mmap(nullptr, l2_kv_mmap_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (kv_p == MAP_FAILED) return MAGNON_ERR_OOM;
            madvise(kv_p, l2_kv_mmap_bytes_, MADV_HUGEPAGE);

            void* st_p = nullptr;
            if (l2_state_mmap_bytes_ > 0) {
                st_p = mmap(nullptr, l2_state_mmap_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (st_p == MAP_FAILED) {
                    munmap(kv_p, l2_kv_mmap_bytes_);
                    return MAGNON_ERR_OOM;
                }
                madvise(st_p, l2_state_mmap_bytes_, MADV_HUGEPAGE);
            }

            hc_bounce_bytes_ = 64ULL * 1024 * 1024;
            MAGNON_CUDA_CHECK(cudaMallocHost(&h_hc_bounce_, hc_bounce_bytes_));
            MAGNON_CUDA_CHECK(cudaMalloc(&d_hc_page_ids_, 4096 * sizeof(int32_t)));

            l2_kv_host_    = reinterpret_cast<uint8_t*>(kv_p);
            l2_state_host_ = reinterpret_cast<uint8_t*>(st_p);
            l2_kv_pages_   = n_pages;
            l2_state_slots_= n_state;
            l2_state_meta_.assign(n_state, Hy4L2StateMeta{});

            *out_l2_kv_pages    = n_pages;
            *out_l2_mamba_slots = n_state;
            std::fprintf(
                stderr,
                "[Magnon Hy4.1-flash L2 HiCache] Initialized %.2f GiB Host RAM: %d KV pages (%lld tok) + %d state slots (%.1f MiB/slot, 0 GPU VRAM)\n",
                double(l2_kv_mmap_bytes_ + l2_state_mmap_bytes_) / (1024.0 * 1024.0 * 1024.0),
                n_pages, (long long)n_pages * HY4_PAGE_SIZE, n_state,
                double(l2_state_slot_bytes_) / (1024.0 * 1024.0)
            );
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Hy4.1-flash] hicache_init failed: %s\n", e.what());
            release_hicache();
            return MAGNON_ERR_INTERNAL;
        }
    }

    MagnonStatus hicache_offload_pages(
        EngineContext& ctx, const int32_t* gpu_page_ids, const int32_t* l2_page_ids, int32_t num_pages
    ) override {
        if (!l2_kv_host_ || !gpu_page_ids || !l2_page_ids || num_pages <= 0) return MAGNON_OK;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const int max_chunk = std::min<int>(4096, static_cast<int>(hc_bounce_bytes_ / HY4_L2_PAGE_BYTES));
            uint8_t* d_pack = reinterpret_cast<uint8_t*>(d_phase_slab_);
            int off = 0;
            while (off < num_pages) {
                int cnt = std::min(max_chunk, num_pages - off);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_hc_page_ids_, gpu_page_ids + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                hy4_hicache_pack_pages_sm120(d_dsa_kv_ptrs_, d_dsa_ik_ptrs_, d_dsa_is_ptrs_, d_hc_page_ids_, d_pack, cnt, s);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_hc_bounce_, d_pack, static_cast<size_t>(cnt) * HY4_L2_PAGE_BYTES, cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                for (int i = 0; i < cnt; ++i) {
                    int l2_id = l2_page_ids[off + i];
                    if (l2_id >= 0 && l2_id < l2_kv_pages_) {
                        std::memcpy(
                            l2_kv_host_ + static_cast<size_t>(l2_id) * HY4_L2_PAGE_BYTES,
                            h_hc_bounce_ + static_cast<size_t>(i) * HY4_L2_PAGE_BYTES,
                            HY4_L2_PAGE_BYTES
                        );
                    }
                }
                off += cnt;
            }
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus hicache_load_pages(
        EngineContext& ctx, const int32_t* l2_page_ids, const int32_t* gpu_page_ids, int32_t num_pages
    ) override {
        if (!l2_kv_host_ || !gpu_page_ids || !l2_page_ids || num_pages <= 0) return MAGNON_OK;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const int max_chunk = std::min<int>(4096, static_cast<int>(hc_bounce_bytes_ / HY4_L2_PAGE_BYTES));
            uint8_t* d_pack = reinterpret_cast<uint8_t*>(d_phase_slab_);
            int off = 0;
            while (off < num_pages) {
                int cnt = std::min(max_chunk, num_pages - off);
                for (int i = 0; i < cnt; ++i) {
                    int l2_id = l2_page_ids[off + i];
                    if (l2_id >= 0 && l2_id < l2_kv_pages_) {
                        std::memcpy(
                            h_hc_bounce_ + static_cast<size_t>(i) * HY4_L2_PAGE_BYTES,
                            l2_kv_host_ + static_cast<size_t>(l2_id) * HY4_L2_PAGE_BYTES,
                            HY4_L2_PAGE_BYTES
                        );
                    }
                }
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_hc_page_ids_, gpu_page_ids + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pack, h_hc_bounce_, static_cast<size_t>(cnt) * HY4_L2_PAGE_BYTES, cudaMemcpyHostToDevice, s));
                hy4_hicache_unpack_pages_sm120(d_dsa_kv_ptrs_, d_dsa_ik_ptrs_, d_dsa_is_ptrs_, d_hc_page_ids_, d_pack, cnt, s);
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                off += cnt;
            }
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus hicache_offload_mamba(
        EngineContext& ctx, int32_t gpu_slot, int32_t l2_slot
    ) override {
        if (!l2_state_host_ || gpu_slot < 0 || gpu_slot >= max_state_slots_ || l2_slot < 0 || l2_slot >= l2_state_slots_) {
            return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            uint8_t* dst = h_hc_bounce_; // 64 MiB pinned bounce > 17.8 MiB state slot!
            const size_t swa_1l = static_cast<size_t>(HY4_SWA_WINDOW) * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            const size_t tail_1l = 4ULL * HY4_IDX_DIM * sizeof(__nv_bfloat16);
            size_t cur = 0;
            for (int i = 0; i < HY4_NUM_SWA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    dst + cur,
                    swa_kv_rings_[i] + static_cast<size_t>(gpu_slot) * HY4_SWA_WINDOW * HY4_KV_CACHED_DIM,
                    swa_1l, cudaMemcpyDeviceToHost, s
                ));
                cur += swa_1l;
            }
            for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    dst + cur,
                    dsa_raw_tail_[i] + static_cast<size_t>(gpu_slot) * 4 * HY4_IDX_DIM,
                    tail_1l, cudaMemcpyDeviceToHost, s
                ));
                cur += tail_1l;
            }
            if (weights_.dfly.valid && d_dfly_target_h_) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    dst + cur, d_dfly_target_h_ + static_cast<size_t>(gpu_slot) * HY4_HIDDEN,
                    HY4_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s
                ));
                cur += HY4_HIDDEN * sizeof(__nv_bfloat16);
                for (int d = 0; d < HY4_DFLY_LAYERS; ++d) {
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                        dst + cur,
                        d_dfly_target_topk_ + (static_cast<size_t>(d) * max_state_slots_ + gpu_slot) * HY4_DSA_TOPK,
                        HY4_DSA_TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, s
                    ));
                    cur += HY4_DSA_TOPK * sizeof(int32_t);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                        dst + cur,
                        d_dfly_target_tlen_ + static_cast<size_t>(d) * max_state_slots_ + gpu_slot,
                        sizeof(int32_t), cudaMemcpyDeviceToHost, s
                    ));
                    cur += sizeof(int32_t);
                }
            }
            if (suffix_ws_.hist_buf) {
                const size_t suf_b = static_cast<size_t>(sm89::SuffixWorkspace::HIST_SIZE) * sizeof(int32_t);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    dst + cur,
                    suffix_ws_.hist_buf + static_cast<size_t>(gpu_slot) * sm89::SuffixWorkspace::HIST_SIZE,
                    suf_b, cudaMemcpyDeviceToHost, s
                ));
                cur += suf_b;
            }
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            std::memcpy(l2_state_host_ + static_cast<size_t>(l2_slot) * l2_state_slot_bytes_, dst, cur);
            Hy4L2StateMeta meta{};
            meta.engram        = engram_hist_[gpu_slot];
            meta.mrope_delta   = mrope_delta_[gpu_slot];
            meta.mrope_max_pos = mrope_max_pos_[gpu_slot];
            for (int k = 0; k < 3; ++k) meta.tail_pos3d[k] = tail_pos3d_[gpu_slot][k];
            l2_state_meta_[l2_slot] = meta;
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus hicache_load_mamba(
        EngineContext& ctx, int32_t l2_slot, int32_t gpu_slot
    ) override {
        if (!l2_state_host_ || gpu_slot < 0 || gpu_slot >= max_state_slots_ || l2_slot < 0 || l2_slot >= l2_state_slots_) {
            return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const size_t swa_1l = static_cast<size_t>(HY4_SWA_WINDOW) * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            const size_t tail_1l = 4ULL * HY4_IDX_DIM * sizeof(__nv_bfloat16);
            const size_t total_b = static_cast<size_t>(HY4_NUM_SWA_LAYERS) * swa_1l
                                 + static_cast<size_t>(HY4_NUM_DSA_LAYERS) * tail_1l
                                 + (weights_.dfly.valid ? (HY4_HIDDEN * 2ULL + HY4_DFLY_LAYERS * (HY4_DSA_TOPK * 4ULL + 4ULL)) : 0ULL)
                                 + (suffix_ws_.hist_buf ? (static_cast<size_t>(sm89::SuffixWorkspace::HIST_SIZE) * sizeof(int32_t)) : 0ULL);
            uint8_t* src = h_hc_bounce_;
            std::memcpy(src, l2_state_host_ + static_cast<size_t>(l2_slot) * l2_state_slot_bytes_, total_b);

            size_t cur = 0;
            for (int i = 0; i < HY4_NUM_SWA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    swa_kv_rings_[i] + static_cast<size_t>(gpu_slot) * HY4_SWA_WINDOW * HY4_KV_CACHED_DIM,
                    src + cur, swa_1l, cudaMemcpyHostToDevice, s
                ));
                cur += swa_1l;
            }
            for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    dsa_raw_tail_[i] + static_cast<size_t>(gpu_slot) * 4 * HY4_IDX_DIM,
                    src + cur, tail_1l, cudaMemcpyHostToDevice, s
                ));
                cur += tail_1l;
            }
            if (weights_.dfly.valid && d_dfly_target_h_) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    d_dfly_target_h_ + static_cast<size_t>(gpu_slot) * HY4_HIDDEN,
                    src + cur, HY4_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s
                ));
                cur += HY4_HIDDEN * sizeof(__nv_bfloat16);
                for (int d = 0; d < HY4_DFLY_LAYERS; ++d) {
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                        d_dfly_target_topk_ + (static_cast<size_t>(d) * max_state_slots_ + gpu_slot) * HY4_DSA_TOPK,
                        src + cur, HY4_DSA_TOPK * sizeof(int32_t), cudaMemcpyHostToDevice, s
                    ));
                    cur += HY4_DSA_TOPK * sizeof(int32_t);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                        d_dfly_target_tlen_ + static_cast<size_t>(d) * max_state_slots_ + gpu_slot,
                        src + cur, sizeof(int32_t), cudaMemcpyHostToDevice, s
                    ));
                    cur += sizeof(int32_t);
                }
            }
            if (suffix_ws_.hist_buf) {
                const size_t suf_b = static_cast<size_t>(sm89::SuffixWorkspace::HIST_SIZE) * sizeof(int32_t);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    suffix_ws_.hist_buf + static_cast<size_t>(gpu_slot) * sm89::SuffixWorkspace::HIST_SIZE,
                    src + cur, suf_b, cudaMemcpyHostToDevice, s
                ));
                cur += suf_b;
            }
            const auto& meta = l2_state_meta_[l2_slot];
            engram_hist_[gpu_slot]   = meta.engram;
            mrope_delta_[gpu_slot]   = meta.mrope_delta;
            mrope_max_pos_[gpu_slot] = meta.mrope_max_pos;
            for (int k = 0; k < 3; ++k) tail_pos3d_[gpu_slot][k] = meta.tail_pos3d[k];
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_mrope_deltas_ + gpu_slot, &mrope_delta_[gpu_slot], sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_tail_pos3d_ + gpu_slot * 3, tail_pos3d_[gpu_slot].data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_ERR_CUDA;
        }
    }

    // ========================================================================
    // Tiered Sparse KV Telemetry, Page Invalidation & L3 NVMe Export / Import
    // ========================================================================
    MagnonStatus get_tiered_kv_stats(EngineContext&, MagnonTieredKvStats* out) override {
        if (!out) return MAGNON_ERR_INVALID_ARG;
        std::memset(out, 0, sizeof(*out));
        out->kv_arch                  = static_cast<int32_t>(kv_arch_);
        out->evict_policy             = static_cast<int32_t>(evict_policy_);
        out->prefetch_enabled         = kv_prefetch_ ? 1 : 0;
        out->gpu_hot_groups_per_layer = is_tiered_ ? tiered_layers_[0].hot_cap : (max_kv_pages_ * HY4_GROUPS_PER_PAGE);
        out->max_single_req_tokens    = is_tiered_ ? std::min<int64_t>(static_cast<int64_t>(max_kv_pages_) * HY4_PAGE_SIZE, 1048576LL)
                                                   : static_cast<int64_t>(max_kv_pages_) * HY4_PAGE_SIZE;
        out->logical_kv_tokens_capacity = static_cast<int64_t>(max_kv_pages_) * HY4_PAGE_SIZE;
        out->host_kv_tokens_capacity  = is_tiered_ ? (static_cast<int64_t>(max_kv_pages_) * HY4_PAGE_SIZE)
                                                   : (static_cast<int64_t>(l2_kv_pages_) * HY4_PAGE_SIZE);
        out->gpu_index_bytes          = is_tiered_ ? tiered_gpu_index_bytes_
                                                   : static_cast<uint64_t>(HY4_NUM_DSA_LAYERS) * max_kv_pages_ * (HY4_GROUPS_PER_PAGE * (HY4_IDX_DIM + 4ULL));
        out->gpu_dir_bytes            = tiered_gpu_dir_bytes_;
        out->gpu_hot_kv_bytes         = is_tiered_ ? tiered_gpu_hot_bytes_ : (dsa_kv_total_bytes_ - out->gpu_index_bytes);
        out->host_kv_bytes            = is_tiered_ ? tiered_host_kv_bytes_ : static_cast<uint64_t>(l2_kv_mmap_bytes_);
        out->host_kv_pinned_bytes     = tiered_host_pinned_bytes_;
        if (is_tiered_ && tiered_sc_.cum_stats) {
            uint64_t hs[16] = {};
            if (cudaMemcpy(hs, tiered_sc_.cum_stats, sizeof(hs), cudaMemcpyDeviceToHost) == cudaSuccess) {
                out->hot_hits            = hs[0];
                out->hot_misses          = hs[1];
                out->hot_evictions       = hs[2];
                out->hot_overflows       = hs[3];
                out->pcie_h2d_bytes      = hs[4];
                out->pcie_d2h_bytes      = hs[5];
                out->comp_encoded_groups = hs[6];
                out->comp_raw_fallbacks  = hs[7];
                out->comp_encoded_bytes  = hs[8];
                out->prefetch_issued     = hs[9];
                out->prefetch_hits       = hs[10];
                if (phase_stats_ && cudaMemcpy(phase_stats_host_, phase_stats_, sizeof(phase_stats_host_),
                                              cudaMemcpyDeviceToHost) == cudaSuccess) {
                    std::fprintf(stderr, "[Hy4 KV trace] probes=%lu split=%lu peak_unique_misses=%lu\n",
                                 probe_tiles_, split_tiles_, max_probe_misses_);
                    for (int phase = 0; phase < 4; ++phase) {
                        for (int l = 0; l < HY4_NUM_DSA_LAYERS; ++l) {
                            const auto* p = phase_stats_host_[phase][l];
                            if (!p[6]) continue;
                            std::fprintf(stderr, "[Hy4 KV trace] phase=%d layer=%d miss=%lu unique_hit=%lu refs=%lu hit=%lu max_miss=%lu max_transient=%lu resolves=%lu\n",
                                         phase, l, p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
                        }
                    }
                }
            }
        }
        return MAGNON_OK;
    }

    MagnonStatus invalidate_kv_pages(EngineContext& ctx, const int32_t* page_ids, int32_t num_pages) override {
        if (!is_tiered_ || num_pages == 0) return MAGNON_OK;
        if (!page_ids || num_pages < 0) return MAGNON_ERR_INVALID_ARG;
        for (int i = 0; i < num_pages; ++i) {
            if (page_ids[i] < 0 || page_ids[i] >= tiered_layers_[0].max_host_groups / 4)
                return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            // A failed step may have exited before joining its last prefetch.
            if (kv_prefetch_) MAGNON_CUDA_CHECK(cudaStreamSynchronize(ctx.streams.h2d_copy[1]));
            int off = 0;
            while (off < num_pages) {
                int cnt = std::min(4096, num_pages - off);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_inv_pages_buf_, page_ids + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                hy4_tiered_invalidate_pages_sm120(d_tiered_layers_, d_inv_pages_buf_, cnt, s);
                MAGNON_CUDA_CHECK(cudaGetLastError());
                off += cnt;
            }
            // Page numbers in the predictor belong to the previous allocation.
            MAGNON_CUDA_CHECK(cudaMemsetAsync(tiered_sc_.last_topk_cnt, 0,
                HY4_NUM_DSA_LAYERS * tiered_sc_.max_pref_reqs * sizeof(int32_t), s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            if (is_comp_arch(kv_arch_) && !is_uva_arch(kv_arch_)) {
                for (int l = 0; l < HY4_NUM_DSA_LAYERS; ++l) {
                    if (dma_raw_slots_[l].empty()) continue;
                    for (int i = 0; i < num_pages; ++i)
                        for (int g = 0; g < 4; ++g) release_dma_raw(l, page_ids[i] * 4 + g);
                }
            }
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_ERR_CUDA;
        }
    }

    // Canonical L3 NVMe serialized page format (100% lossless, self-contained):
    //   Per 16-token logical page: 12L * (4 * 4608 B raw BF16 Main KV + 4 * 132 B IndexPool) = 227,520 B exact!
    //   State snapshot: 30L SWA ring + 12L raw_tail + 12L dsa_tail_kv + DFly2.1 + Suffix + Hy4L2StateMeta!
    static constexpr size_t HY4_NVME_IDX_PAGE_BYTES = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * 528ULL; // 6,336 B
    static constexpr size_t HY4_NVME_KV_PAGE_BYTES  = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * 4ULL * HY4_GRP_RAW_BYTES; // 221,184 B
    static constexpr size_t HY4_NVME_PAGE_BYTES     = HY4_NVME_KV_PAGE_BYTES + HY4_NVME_IDX_PAGE_BYTES; // 227,520 B

    size_t compute_export_state_bytes() const {
        const size_t swa_b  = static_cast<size_t>(HY4_NUM_SWA_LAYERS) * HY4_SWA_WINDOW * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
        const size_t rtail_b= static_cast<size_t>(HY4_NUM_DSA_LAYERS) * 4ULL * HY4_IDX_DIM * sizeof(__nv_bfloat16);
        const size_t ktail_b= static_cast<size_t>(HY4_NUM_DSA_LAYERS) * 4ULL * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
        const size_t dfly_b = weights_.dfly.valid
            ? (HY4_HIDDEN * sizeof(__nv_bfloat16) +
               static_cast<size_t>(HY4_DFLY_LAYERS) * (HY4_DSA_TOPK * sizeof(int32_t) + sizeof(int32_t)))
            : 0ULL;
        const size_t suf_b  = suffix_ws_.hist_buf
            ? (static_cast<size_t>(sm89::SuffixWorkspace::HIST_SIZE) * sizeof(int32_t))
            : 0ULL;
        return swa_b + rtail_b + ktail_b + dfly_b + suf_b + sizeof(Hy4L2StateMeta);
    }

    MagnonStatus kv_page_export_bytes(EngineContext& ctx, uint64_t* out_page_b, uint64_t* out_state_b) override {
        if (!ctx.loaded) return MAGNON_ERR_INVALID_ARG;
        if (out_page_b)  *out_page_b  = HY4_NVME_PAGE_BYTES;
        if (out_state_b) *out_state_b = compute_export_state_bytes();
        return MAGNON_OK;
    }

    MagnonStatus export_pages_to_host(
        EngineContext& ctx, const int32_t* page_ids, int32_t num_pages, void* dst_host_buf, uint64_t dst_bytes
    ) override {
        if (!page_ids || num_pages <= 0 || !dst_host_buf) return MAGNON_ERR_INVALID_ARG;
        if (dst_bytes < static_cast<uint64_t>(num_pages) * HY4_NVME_PAGE_BYTES) return MAGNON_ERR_INVALID_ARG;
        for (int i = 0; i < num_pages; ++i) {
            if (page_ids[i] < 0 || page_ids[i] >= max_kv_pages_) return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            uint8_t* dst_all = reinterpret_cast<uint8_t*>(dst_host_buf);

            if (!is_tiered_) {
                // Full-GPU S0 export using existing pack kernel
                const int max_chunk = std::min<int>(256, static_cast<int>(tiered_io_bounce_bytes_ / HY4_NVME_PAGE_BYTES));
                uint8_t* d_pack = reinterpret_cast<uint8_t*>(d_phase_slab_);
                int off = 0;
                while (off < num_pages) {
                    int cnt = std::min(max_chunk, num_pages - off);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_inv_pages_buf_, page_ids + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    hy4_hicache_pack_pages_sm120(d_dsa_kv_ptrs_, d_dsa_ik_ptrs_, d_dsa_is_ptrs_, d_inv_pages_buf_, d_pack, cnt, s);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_io_bounce_, d_pack, static_cast<size_t>(cnt) * HY4_NVME_PAGE_BYTES, cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    std::memcpy(dst_all + static_cast<size_t>(off) * HY4_NVME_PAGE_BYTES, h_io_bounce_, static_cast<size_t>(cnt) * HY4_NVME_PAGE_BYTES);
                    off += cnt;
                }
                return MAGNON_OK;
            }

            // Tiered export: 12L GPU IndexPool (6,336 B/page) + 12L Host L2 Main KV (221,184 B/page; decoded to raw if EXP4-EX!)
            const bool is_comp = is_comp_arch(kv_arch_);
            const int max_idx_chunk = std::min<int>(4096, static_cast<int>(tiered_io_bounce_bytes_ / HY4_NVME_IDX_PAGE_BYTES));
            uint8_t* d_pack = reinterpret_cast<uint8_t*>(d_phase_slab_);
            int off = 0;
            while (off < num_pages) {
                int cnt = std::min(max_idx_chunk, num_pages - off);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_inv_pages_buf_, page_ids + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                hy4_tiered_pack_idx_pages_sm120(d_dsa_ik_ptrs_, d_dsa_is_ptrs_, d_inv_pages_buf_, d_pack, cnt, s);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_io_bounce_, d_pack, static_cast<size_t>(cnt) * HY4_NVME_IDX_PAGE_BYTES, cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                for (int i = 0; i < cnt; ++i) {
                    uint8_t* page_dst = dst_all + static_cast<size_t>(off + i) * HY4_NVME_PAGE_BYTES;
                    std::memcpy(page_dst + HY4_NVME_KV_PAGE_BYTES, h_io_bounce_ + static_cast<size_t>(i) * HY4_NVME_IDX_PAGE_BYTES, HY4_NVME_IDX_PAGE_BYTES);
                }
                off += cnt;
            }

            // Copy 12L Main KV from Host L2 (for EXP4-EX: batch-decode on GPU into raw BF16 for clean portable NVMe format!)
            if (!is_comp) {
                for (int i = 0; i < num_pages; ++i) {
                    int pg = page_ids[i];
                    uint8_t* page_dst = dst_all + static_cast<size_t>(i) * HY4_NVME_PAGE_BYTES;
                    for (int l = 0; l < HY4_NUM_DSA_LAYERS; ++l) {
                        const uint8_t* src = tiered_layers_[l].h_host_kv + static_cast<size_t>(pg) * 4ULL * HY4_GRP_RAW_BYTES;
                        std::memcpy(page_dst + static_cast<size_t>(l) * 4ULL * HY4_GRP_RAW_BYTES, src, 4ULL * HY4_GRP_RAW_BYTES);
                    }
                }
            } else {
                // Decode EXP4-EX groups cleanly on CPU (fast bit-exact inverse of EXP4-EX) — 0 GPU disruption!
                auto decode_exp4_cpu = [](const uint8_t* slot, const Hy4TieredLayerDev& ld, uint16_t* dst_u16) {
                    const auto* hdr = reinterpret_cast<const Exp4GroupHeader*>(slot);
                    if (hdr->total_bytes == 0) { // never committed, or raw slot returned
                        std::memset(dst_u16, 0, HY4_GRP_RAW_BYTES);
                        return;
                    }
                    if (hdr->flag != EXP4_FLAG_COMP) {
                        uint32_t ov = static_cast<uint32_t>(hdr->tok_esc_off[0]) | (static_cast<uint32_t>(hdr->tok_esc_off[1]) << 16);
                        if (ov >= static_cast<uint32_t>(ld.raw_ov_cap))
                            throw std::runtime_error("invalid HY4 raw slot on export");
                        std::memcpy(dst_u16, ld.h_host_raw_ov + static_cast<size_t>(ov) * HY4_GRP_RAW_BYTES, HY4_GRP_RAW_BYTES);
                        return;
                    }
                    for (int w = 0; w < 4; ++w) {
                        const uint8_t* sm  = slot + EXP4_SM_OFF + w * HY4_TOK_DIM;
                        const uint8_t* nib = slot + EXP4_NIB_OFF + w * (HY4_TOK_DIM / 2);
                        const uint8_t* esc = slot + EXP4_ESC_OFF + hdr->tok_esc_off[w];
                        uint16_t* out = dst_u16 + w * HY4_TOK_DIM;
                        int ec = 0;
                        for (int k = 0; k < HY4_TOK_DIM; ++k) {
                            uint8_t pk = nib[k >> 1];
                            uint8_t code = ((k & 1) == 0) ? (pk & 0x0Fu) : (pk >> 4);
                            uint8_t e = (code == 15u) ? esc[ec++] : hdr->lut[code];
                            uint8_t s_m = sm[k];
                            out[k] = static_cast<uint16_t>(((static_cast<uint32_t>(s_m & 0x80u)) << 8)
                                                         | (static_cast<uint32_t>(e) << 7)
                                                         | static_cast<uint32_t>(s_m & 0x7Fu));
                        }
                    }
                };
                for (int i = 0; i < num_pages; ++i) {
                    int pg = page_ids[i];
                    uint8_t* page_dst = dst_all + static_cast<size_t>(i) * HY4_NVME_PAGE_BYTES;
                    for (int l = 0; l < HY4_NUM_DSA_LAYERS; ++l) {
                        for (int g = 0; g < 4; ++g) {
                            int gid = pg * 4 + g;
                            const uint8_t* sl = tiered_layers_[l].h_host_kv + static_cast<size_t>(gid) * EXP4_SLOT_STRIDE;
                            uint16_t* dst16 = reinterpret_cast<uint16_t*>(page_dst + (static_cast<size_t>(l) * 4 + g) * HY4_GRP_RAW_BYTES);
                            decode_exp4_cpu(sl, tiered_layers_[l], dst16);
                        }
                    }
                }
            }
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus import_pages_from_host(
        EngineContext& ctx, const int32_t* page_ids, int32_t num_pages, const void* src_host_buf, uint64_t src_bytes
    ) override {
        if (!page_ids || num_pages <= 0 || !src_host_buf) return MAGNON_ERR_INVALID_ARG;
        if (src_bytes < static_cast<uint64_t>(num_pages) * HY4_NVME_PAGE_BYTES) return MAGNON_ERR_INVALID_ARG;
        // Validate the entire destination set before invalidation. Duplicate
        // IDs would have two CTAs writing the same group and raw owner.
        if (num_pages > max_kv_pages_) return MAGNON_ERR_INVALID_ARG;
        try {
            std::vector<bool> seen(max_kv_pages_);
            for (int i = 0; i < num_pages; ++i) {
                int pg = page_ids[i];
                if (pg < 0 || pg >= max_kv_pages_ || seen[pg]) return MAGNON_ERR_INVALID_ARG;
                seen[pg] = true;
            }
        } catch (const std::bad_alloc&) {
            return MAGNON_ERR_OOM;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const uint8_t* src_all = reinterpret_cast<const uint8_t*>(src_host_buf);

            if (!is_tiered_) {
                const int max_chunk = std::min<int>(256, static_cast<int>(tiered_io_bounce_bytes_ / HY4_NVME_PAGE_BYTES));
                uint8_t* d_pack = reinterpret_cast<uint8_t*>(d_phase_slab_);
                int off = 0;
                while (off < num_pages) {
                    int cnt = std::min(max_chunk, num_pages - off);
                    std::memcpy(h_io_bounce_, src_all + static_cast<size_t>(off) * HY4_NVME_PAGE_BYTES, static_cast<size_t>(cnt) * HY4_NVME_PAGE_BYTES);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_inv_pages_buf_, page_ids + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pack, h_io_bounce_, static_cast<size_t>(cnt) * HY4_NVME_PAGE_BYTES, cudaMemcpyHostToDevice, s));
                    hy4_hicache_unpack_pages_sm120(d_dsa_kv_ptrs_, d_dsa_ik_ptrs_, d_dsa_is_ptrs_, d_inv_pages_buf_, d_pack, cnt, s);
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    off += cnt;
                }
                return MAGNON_OK;
            }

            // 1. Invalidate any stale GPU hot directory entries for destination pages!
            const auto status = invalidate_kv_pages(ctx, page_ids, num_pages);
            if (status != MAGNON_OK) return status;

            // 2. Restore 12L GPU IndexPool (6,336 B/page -> ~8 ms for 1M tokens!)
            const int max_idx_chunk = std::min<int>(4096, static_cast<int>(tiered_io_bounce_bytes_ / HY4_NVME_IDX_PAGE_BYTES));
            uint8_t* d_pack = reinterpret_cast<uint8_t*>(d_phase_slab_);
            int off = 0;
            while (off < num_pages) {
                int cnt = std::min(max_idx_chunk, num_pages - off);
                for (int i = 0; i < cnt; ++i) {
                    const uint8_t* page_src = src_all + static_cast<size_t>(off + i) * HY4_NVME_PAGE_BYTES;
                    std::memcpy(h_io_bounce_ + static_cast<size_t>(i) * HY4_NVME_IDX_PAGE_BYTES, page_src + HY4_NVME_KV_PAGE_BYTES, HY4_NVME_IDX_PAGE_BYTES);
                }
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_inv_pages_buf_, page_ids + off, cnt * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pack, h_io_bounce_, static_cast<size_t>(cnt) * HY4_NVME_IDX_PAGE_BYTES, cudaMemcpyHostToDevice, s));
                hy4_tiered_unpack_idx_pages_sm120(d_dsa_ik_ptrs_, d_dsa_is_ptrs_, d_inv_pages_buf_, d_pack, cnt, s);
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                off += cnt;
            }

            // 3. Restore the main KV array, re-encoding compressed host records.
            const bool is_comp = is_comp_arch(kv_arch_);
            if (!is_comp) {
                for (int i = 0; i < num_pages; ++i) {
                    int pg = page_ids[i];
                    const uint8_t* page_src = src_all + static_cast<size_t>(i) * HY4_NVME_PAGE_BYTES;
                    for (int l = 0; l < HY4_NUM_DSA_LAYERS; ++l) {
                        uint8_t* dst = tiered_layers_[l].h_host_kv + static_cast<size_t>(pg) * 4ULL * HY4_GRP_RAW_BYTES;
                        std::memcpy(dst, page_src + static_cast<size_t>(l) * 4ULL * HY4_GRP_RAW_BYTES, 4ULL * HY4_GRP_RAW_BYTES);
                    }
                }
            } else {
                // Fast GPU batch EXP4-EX re-encode (789 GB/s on SM120!)
                const int max_g = std::min<int>(4096, static_cast<int>(tiered_io_bounce_bytes_ / HY4_GRP_RAW_BYTES));
                __nv_bfloat16* d_raw_in = reinterpret_cast<__nv_bfloat16*>(d_phase_slab_);
                uint8_t* d_comp_out = reinterpret_cast<uint8_t*>(d_phase_slab_) + align256(static_cast<size_t>(max_g) * HY4_GRP_RAW_BYTES);
                for (int l = 0; l < HY4_NUM_DSA_LAYERS; ++l) {
                    int p_off = 0;
                    const int p_chunk = std::max(1, max_g / 4);
                    while (p_off < num_pages) {
                        int pc = std::min(p_chunk, num_pages - p_off);
                        int ng = pc * 4;
                        for (int i = 0; i < pc; ++i) {
                            const uint8_t* page_src = src_all + static_cast<size_t>(p_off + i) * HY4_NVME_PAGE_BYTES;
                            std::memcpy(h_io_bounce_ + static_cast<size_t>(i) * 4ULL * HY4_GRP_RAW_BYTES,
                                        page_src + static_cast<size_t>(l) * 4ULL * HY4_GRP_RAW_BYTES,
                                        4ULL * HY4_GRP_RAW_BYTES);
                        }
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_raw_in, h_io_bounce_, static_cast<size_t>(ng) * HY4_GRP_RAW_BYTES, cudaMemcpyHostToDevice, s));
                        if (is_uva_arch(kv_arch_)) {
                            // Commit through the same owner-aware writer as normal prefill.
                            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_inv_pages_buf_, page_ids + p_off, pc * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                            hy4_tiered_commit_prefill_groups_sm120(tiered_layers_[l], tiered_sc_, d_raw_in,
                                ng * 4, 0, 0, 0, d_inv_pages_buf_, true, true, nullptr, static_cast<int>(evict_policy_), s);
                            finish_kv_step(s);
                            p_off += pc;
                            continue;
                        }
                        hy4_exp4_encode_batch_sm120(d_raw_in, d_comp_out, nullptr, nullptr, 0, nullptr, ng, s);
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_io_bounce_, d_comp_out, static_cast<size_t>(ng) * EXP4_SLOT_STRIDE, cudaMemcpyDeviceToHost, s));
                        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                        for (int i = 0; i < pc; ++i) {
                            int pg = page_ids[p_off + i];
                            for (int g = 0; g < 4; ++g) {
                                int gid = pg * 4 + g;
                                uint8_t* src_sl = h_io_bounce_ + static_cast<size_t>(i * 4 + g) * EXP4_SLOT_STRIDE;
                                const uint8_t* raw_g = src_all + static_cast<size_t>(p_off + i) * HY4_NVME_PAGE_BYTES
                                                     + (static_cast<size_t>(l) * 4 + g) * HY4_GRP_RAW_BYTES;
                                dma_store_group_host(l, gid, src_sl, raw_g);
                            }
                        }
                        p_off += pc;
                    }
                }
            }
            return MAGNON_OK;
        } catch (const RawPoolFull& e) {
            std::fprintf(stderr, "[Magnon Hy4.1-flash] import failed, %s\n", e.what());
            invalidate_kv_pages(ctx, page_ids, num_pages);
            return MAGNON_ERR_OOM;
        } catch (...) {
            // The caller keeps the destination unpublished until import succeeds.
            invalidate_kv_pages(ctx, page_ids, num_pages);
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus export_state_to_host(
        EngineContext& ctx, int32_t gpu_slot, void* dst_host_buf, uint64_t dst_cap, uint64_t* out_written
    ) override {
        if (gpu_slot < 0 || gpu_slot >= max_state_slots_ || !dst_host_buf) return MAGNON_ERR_INVALID_ARG;
        const size_t need = compute_export_state_bytes();
        if (dst_cap < need) return MAGNON_ERR_INVALID_ARG;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            uint8_t* dst = h_io_bounce_;
            const size_t swa_1l  = static_cast<size_t>(HY4_SWA_WINDOW) * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            const size_t rtail_1l= 4ULL * HY4_IDX_DIM * sizeof(__nv_bfloat16);
            const size_t ktail_1l= 4ULL * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            size_t cur = 0;
            for (int i = 0; i < HY4_NUM_SWA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(dst + cur, swa_kv_rings_[i] + static_cast<size_t>(gpu_slot) * HY4_SWA_WINDOW * HY4_KV_CACHED_DIM, swa_1l, cudaMemcpyDeviceToHost, s));
                cur += swa_1l;
            }
            for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(dst + cur, dsa_raw_tail_[i] + static_cast<size_t>(gpu_slot) * 4 * HY4_IDX_DIM, rtail_1l, cudaMemcpyDeviceToHost, s));
                cur += rtail_1l;
            }
            for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                if (is_tiered_) {
                    const auto& ld = tiered_layers_[i];
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(dst + cur, ld.dsa_kv_slab + static_cast<size_t>(ld.tail_tok_base + gpu_slot * 4) * HY4_KV_CACHED_DIM, ktail_1l, cudaMemcpyDeviceToHost, s));
                } else {
                    std::memset(dst + cur, 0, ktail_1l);
                }
                cur += ktail_1l;
            }
            if (weights_.dfly.valid && d_dfly_target_h_) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(dst + cur, d_dfly_target_h_ + static_cast<size_t>(gpu_slot) * HY4_HIDDEN, HY4_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, s));
                cur += HY4_HIDDEN * sizeof(__nv_bfloat16);
                for (int d = 0; d < HY4_DFLY_LAYERS; ++d) {
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(dst + cur, d_dfly_target_topk_ + (static_cast<size_t>(d) * max_state_slots_ + gpu_slot) * HY4_DSA_TOPK, HY4_DSA_TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                    cur += HY4_DSA_TOPK * sizeof(int32_t);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(dst + cur, d_dfly_target_tlen_ + static_cast<size_t>(d) * max_state_slots_ + gpu_slot, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                    cur += sizeof(int32_t);
                }
            }
            if (suffix_ws_.hist_buf) {
                const size_t suf_b = static_cast<size_t>(sm89::SuffixWorkspace::HIST_SIZE) * sizeof(int32_t);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(dst + cur, suffix_ws_.hist_buf + static_cast<size_t>(gpu_slot) * sm89::SuffixWorkspace::HIST_SIZE, suf_b, cudaMemcpyDeviceToHost, s));
                cur += suf_b;
            }
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            Hy4L2StateMeta meta{};
            meta.engram        = engram_hist_[gpu_slot];
            meta.mrope_delta   = mrope_delta_[gpu_slot];
            meta.mrope_max_pos = mrope_max_pos_[gpu_slot];
            for (int k = 0; k < 3; ++k) meta.tail_pos3d[k] = tail_pos3d_[gpu_slot][k];
            std::memcpy(dst + cur, &meta, sizeof(meta));
            cur += sizeof(meta);
            std::memcpy(dst_host_buf, dst, cur);
            if (out_written) *out_written = cur;
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus import_state_from_host(
        EngineContext& ctx, int32_t gpu_slot, const void* src_host_buf, uint64_t src_bytes
    ) override {
        if (gpu_slot < 0 || gpu_slot >= max_state_slots_ || !src_host_buf) return MAGNON_ERR_INVALID_ARG;
        const size_t need = compute_export_state_bytes();
        if (src_bytes < need) return MAGNON_ERR_INVALID_ARG;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            uint8_t* src = h_io_bounce_;
            std::memcpy(src, src_host_buf, need);
            const size_t swa_1l  = static_cast<size_t>(HY4_SWA_WINDOW) * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            const size_t rtail_1l= 4ULL * HY4_IDX_DIM * sizeof(__nv_bfloat16);
            const size_t ktail_1l= 4ULL * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16);
            size_t cur = 0;
            for (int i = 0; i < HY4_NUM_SWA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(swa_kv_rings_[i] + static_cast<size_t>(gpu_slot) * HY4_SWA_WINDOW * HY4_KV_CACHED_DIM, src + cur, swa_1l, cudaMemcpyHostToDevice, s));
                cur += swa_1l;
            }
            for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(dsa_raw_tail_[i] + static_cast<size_t>(gpu_slot) * 4 * HY4_IDX_DIM, src + cur, rtail_1l, cudaMemcpyHostToDevice, s));
                cur += rtail_1l;
            }
            for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
                if (is_tiered_) {
                    const auto& ld = tiered_layers_[i];
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(ld.dsa_kv_slab + static_cast<size_t>(ld.tail_tok_base + gpu_slot * 4) * HY4_KV_CACHED_DIM, src + cur, ktail_1l, cudaMemcpyHostToDevice, s));
                }
                cur += ktail_1l;
            }
            if (weights_.dfly.valid && d_dfly_target_h_) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_dfly_target_h_ + static_cast<size_t>(gpu_slot) * HY4_HIDDEN, src + cur, HY4_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));
                cur += HY4_HIDDEN * sizeof(__nv_bfloat16);
                for (int d = 0; d < HY4_DFLY_LAYERS; ++d) {
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_dfly_target_topk_ + (static_cast<size_t>(d) * max_state_slots_ + gpu_slot) * HY4_DSA_TOPK, src + cur, HY4_DSA_TOPK * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    cur += HY4_DSA_TOPK * sizeof(int32_t);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_dfly_target_tlen_ + static_cast<size_t>(d) * max_state_slots_ + gpu_slot, src + cur, sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    cur += sizeof(int32_t);
                }
            }
            if (suffix_ws_.hist_buf) {
                const size_t suf_b = static_cast<size_t>(sm89::SuffixWorkspace::HIST_SIZE) * sizeof(int32_t);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(suffix_ws_.hist_buf + static_cast<size_t>(gpu_slot) * sm89::SuffixWorkspace::HIST_SIZE, src + cur, suf_b, cudaMemcpyHostToDevice, s));
                cur += suf_b;
            }
            Hy4L2StateMeta meta{};
            std::memcpy(&meta, src + cur, sizeof(meta));
            engram_hist_[gpu_slot]   = meta.engram;
            mrope_delta_[gpu_slot]   = meta.mrope_delta;
            mrope_max_pos_[gpu_slot] = meta.mrope_max_pos;
            for (int k = 0; k < 3; ++k) tail_pos3d_[gpu_slot][k] = meta.tail_pos3d[k];
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_mrope_deltas_ + gpu_slot, &mrope_delta_[gpu_slot], sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_tail_pos3d_ + gpu_slot * 3, tail_pos3d_[gpu_slot].data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_ERR_CUDA;
        }
    }

    void shutdown(EngineContext&) override { free_all(); }

private:
    // ========================================================================
    // Tiered Sparse KV Initialization, 3-Phase Resolve & DMA Helpers (S1-S4)
    // ========================================================================
    void init_tiered_kv_storage(EngineContext& ctx, size_t kv_budget, cudaStream_t s) {
        const bool want_uva = is_uva_arch(kv_arch_);
        const bool is_comp  = is_comp_arch(kv_arch_);
        const size_t host_grp_stride = is_comp ? EXP4_SLOT_STRIDE : HY4_GRP_RAW_BYTES;

        // 1. Determine Host L2 Budget:
        //    - Unpinned DMA (S2/S3b) uses lazy mmap (0 upfront RSS, 0 startup latency) -> auto up to 44 GiB.
        //    - Eager UVA (S1/S3a) pins upfront via cudaHostRegisterMapped -> auto up to 32 GiB leaving >= 36 GiB OS/slab headroom!
        uint64_t host_budget = kv_host_budget_bytes_;
        if (host_budget == 0) {
            uint64_t total_ram = read_host_mem_total_bytes();
            uint64_t resident  = ctx.host_ple_arena.capacity();
            uint64_t headroom  = want_uva ? (36ULL * 1024 * 1024 * 1024) : (24ULL * 1024 * 1024 * 1024);
            uint64_t auto_cap  = want_uva ? (32ULL * 1024 * 1024 * 1024) : (44ULL * 1024 * 1024 * 1024);
            uint64_t avail     = (total_ram > resident + headroom) ? (total_ram - resident - headroom) : (16ULL * 1024 * 1024 * 1024);
            host_budget        = std::min<uint64_t>(avail, auto_cap);
        }
        host_budget = std::max<uint64_t>(host_budget, 2ULL * 1024 * 1024 * 1024);

        const size_t raw_ov_budget = is_comp ? (host_budget / 50ULL) : 0ULL; // 2% raw fallback overflow pool
        const size_t usable_host   = host_budget - raw_ov_budget;
        const size_t host_bytes_per_page = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * HY4_GROUPS_PER_PAGE * host_grp_stride;
        int host_max_pages = static_cast<int>(std::min<uint64_t>(usable_host / host_bytes_per_page, HY4_MAX_PAGES_CAP));

        // 2. Cap logical pages by GPU IndexPool + Directory budget (<= 40% of kv_budget so Hot Pool gets >= 60%!)
        const size_t gpu_idx_dir_per_page = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * (HY4_GROUPS_PER_PAGE * (HY4_IDX_DIM + 4ULL) + HY4_GROUPS_PER_PAGE * 4ULL); // 6,528 B/page!
        int gpu_max_logical_pages = static_cast<int>(std::min<uint64_t>((kv_budget * 2ULL / 5ULL) / gpu_idx_dir_per_page, HY4_MAX_PAGES_CAP));
        int logical_pages = std::min(host_max_pages, gpu_max_logical_pages);
        if (const char* cap_env = std::getenv("MAGNON_MAX_KV_TOKENS"); cap_env && std::atoll(cap_env) >= 4096) {
            int env_pages = static_cast<int>((std::atoll(cap_env) + HY4_PAGE_SIZE - 1) / HY4_PAGE_SIZE);
            logical_pages = std::min(logical_pages, std::max(env_pages, 256));
        }
        if (logical_pages < 256) {
            throw std::runtime_error("Insufficient GPU/Host budget for Tiered Sparse KV cache");
        }
        max_kv_pages_ = logical_pages;
        const int max_host_groups = max_kv_pages_ * HY4_GROUPS_PER_PAGE;

        // 3. Allocate Host L2 Memory (Unpinned lazy THP for S2/S3b; fast parallel pre-touched 4K/THP UVA for S1/S3a!)
        const size_t host_kv_1l_bytes = align256(static_cast<size_t>(max_host_groups) * host_grp_stride);
        const int raw_ov_cap_1l = is_comp
            ? std::max(256, static_cast<int>((raw_ov_budget / HY4_NUM_DSA_LAYERS) / HY4_GRP_RAW_BYTES))
            : 0;
        const size_t host_ov_1l_bytes = is_comp ? align256(static_cast<size_t>(raw_ov_cap_1l) * HY4_GRP_RAW_BYTES) : 0ULL;
        const size_t host_total_bytes = ((static_cast<size_t>(HY4_NUM_DSA_LAYERS) * (host_kv_1l_bytes + host_ov_1l_bytes)) + 4095ULL) & ~4095ULL;

        void* hp = mmap(nullptr, host_total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (hp == MAP_FAILED) {
            throw std::runtime_error("Tiered KV Host L2 mmap failed (" + std::to_string(host_total_bytes >> 20) + " MiB)");
        }
        // For eager UVA registration right after 118 GiB Engram load, MADV_NOHUGEPAGE avoids multi-minute
        // Linux synchronous THP compaction stalls; unpinned DMA (S2/S3b) faults lazily so MADV_HUGEPAGE is free!
        madvise(hp, host_total_bytes, want_uva ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);
        tiered_host_mmap_       = reinterpret_cast<uint8_t*>(hp);
        tiered_host_kv_bytes_   = host_total_bytes;
        tiered_host_pinned_bytes_ = 0;

        uint8_t* d_host_base_uva = nullptr;
        if (want_uva) {
            // Parallel pre-touch across 16 CPU threads faults all pages in ~0.8s before cudaHostRegisterMapped!
            const int n_th = 16;
            std::vector<std::thread> touchers;
            touchers.reserve(n_th);
            for (int t = 0; t < n_th; ++t) {
                size_t lo = (host_total_bytes * t) / n_th;
                size_t hi = (host_total_bytes * (t + 1)) / n_th;
                lo &= ~4095ULL;
                touchers.emplace_back([base = tiered_host_mmap_, lo, hi]() {
                    for (size_t off = lo; off < hi; off += 4096ULL) {
                        base[off] = 0;
                    }
                });
            }
            for (auto& th : touchers) th.join();

            cudaError_t rerr = cudaHostRegister(tiered_host_mmap_, host_total_bytes, cudaHostRegisterMapped);
            if (rerr == cudaSuccess) {
                tiered_host_uva_reg_ = true;
                tiered_host_pinned_bytes_ = host_total_bytes;
                MAGNON_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_host_base_uva), tiered_host_mmap_, 0));
            } else {
                cudaGetLastError();
                std::fprintf(stderr, "[Magnon Hy4 Tiered KV] Warning: cudaHostRegisterMapped(%.2f GiB) failed err=%d; falling back to DMA mode!\n",
                             host_total_bytes / (1024.0 * 1024.0 * 1024.0), (int)rerr);
                kv_arch_ = is_comp ? TieredKvArch::TieredDmaComp : TieredKvArch::TieredDmaRaw;
                kv_prefetch_ = false;
                enable_cuda_graph_ = false;
            }
        }

        // 4. Carve GPU `kv_budget` into: 12L IndexPool + 12L O(1) Directory + 12L Metadata + 12L Unified Hot Slab!
        const size_t ik_1l_b  = align256(static_cast<size_t>(max_kv_pages_) * HY4_GROUPS_PER_PAGE * HY4_IDX_DIM);
        const size_t is_1l_b  = align256(static_cast<size_t>(max_kv_pages_) * HY4_GROUPS_PER_PAGE * sizeof(float));
        const size_t dir_1l_b = align256(static_cast<size_t>(max_host_groups) * sizeof(uint32_t));
        const size_t fixed_idx_dir_all = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * (ik_1l_b + is_1l_b + dir_1l_b);
        tiered_gpu_index_bytes_ = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * (ik_1l_b + is_1l_b);
        tiered_gpu_dir_bytes_   = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * dir_1l_b;

        const int tail_toks   = max_state_slots_ * 4;
        const int verify_toks = max_verify_batch_ * 8;
        // All DSA consumers are serialized on compute_main. The prefetch stream never
        // borrows these slots. Leave space for every group, even with zero hot victims.
        const char* opt = std::getenv("MAGNON_HY4_TRANSIENT_GROUPS");
        const int overflow_cap = (opt && std::atoi(opt) == 24576 && max_reqs_ <= 48) ? 24576 : 32768;
        const size_t shared_b = static_cast<size_t>(overflow_cap) * HY4_GRP_RAW_BYTES;
        const bool track_raw = is_comp && is_uva_arch(kv_arch_);
        const size_t owner_b = track_raw ? align256(static_cast<size_t>(raw_ov_cap_1l) * 4) : 0;
        const size_t raw_map_b = track_raw ? dir_1l_b : 0;
        const size_t fixed_slab_1l = align256(static_cast<size_t>(tail_toks + verify_toks) * HY4_TOK_DIM * sizeof(__nv_bfloat16));
        const size_t fixed_meta_1l = align256(static_cast<size_t>(total_req_slots_) * sizeof(int32_t)) + 512ULL;
        const size_t scratch_reserve = 32ULL * 1024 * 1024; // room for tiered_sc_ + prefetch buffers

        const size_t fixed_gpu_all = fixed_idx_dir_all + static_cast<size_t>(HY4_NUM_DSA_LAYERS) * (fixed_slab_1l + fixed_meta_1l + owner_b + raw_map_b) + shared_b + scratch_reserve;
        if (kv_budget <= fixed_gpu_all + 128ULL * 1024 * 1024) {
            throw std::runtime_error("Insufficient GPU VRAM for Tiered KV Hot Pool");
        }
        const size_t rem_for_hot = kv_budget - fixed_gpu_all;
        // Per hot group across 12 layers: 4608 B KV + 4B owner_gid + 4B pin + 1B freq + 4B owner_req = ~4624 B
        const size_t bytes_per_hot_grp_all = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * (HY4_GRP_RAW_BYTES + 16ULL);
        int hot_cap = static_cast<int>(rem_for_hot / bytes_per_hot_grp_all);
        if (kv_hot_groups_cap_ > 0) {
            hot_cap = std::min(hot_cap, std::max(kv_hot_groups_cap_, 512));
        }
        hot_cap = std::max(hot_cap, 512);

        const size_t slab_1l_b = align256(static_cast<size_t>(hot_cap * 4 + tail_toks + verify_toks) * HY4_TOK_DIM * sizeof(__nv_bfloat16));
        const size_t meta_og_b = align256(static_cast<size_t>(hot_cap) * sizeof(int32_t));
        const size_t meta_pn_b = align256(static_cast<size_t>(hot_cap) * sizeof(uint32_t));
        const size_t meta_fr_b = align256(static_cast<size_t>(hot_cap) * sizeof(uint8_t));
        const size_t meta_rq_b = align256(static_cast<size_t>(hot_cap) * sizeof(int32_t));
        const size_t meta_rc_b = align256(static_cast<size_t>(total_req_slots_) * sizeof(int32_t));
        const size_t per_layer_total = ik_1l_b + is_1l_b + dir_1l_b + slab_1l_b + meta_og_b + meta_pn_b + meta_fr_b + meta_rq_b + meta_rc_b + 512ULL + owner_b + raw_map_b;
        // Carve all layer slabs consecutively. Their sizes are multiples of 4 tokens,
        // so the shared tail is exactly addressable in tokens from every slab.
        const size_t slabs_b = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * slab_1l_b;
        dsa_kv_total_bytes_ = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * per_layer_total + shared_b;
        tiered_gpu_hot_bytes_ = slabs_b + shared_b;
        tiered_gpu_dir_bytes_ += HY4_NUM_DSA_LAYERS * (owner_b + raw_map_b);

        MAGNON_CUDA_CHECK(cudaMalloc(&dsa_kv_arena_, dsa_kv_total_bytes_));
        uint8_t* cur = reinterpret_cast<uint8_t*>(dsa_kv_arena_);
        auto carve_kv = [&](size_t sz) -> uint8_t* { uint8_t* r = cur; cur += sz; return r; };

        uint8_t* slabs = carve_kv(slabs_b + shared_b);
        uint32_t* errors = nullptr;
        uint8_t* h_cur = tiered_host_mmap_;
        uint8_t* d_cur_uva = d_host_base_uva;
        const int decode_hot_cap = std::max(512, (hot_cap * 7) / 8); // E3: 87.5% Decode, 12.5% Prefill!

        for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
            dsa_idx_k_[i] = carve_kv(ik_1l_b);
            dsa_idx_s_[i] = reinterpret_cast<float*>(carve_kv(is_1l_b));

            auto& ld = tiered_layers_[i];
            ld = Hy4TieredLayerDev{};
            ld.dsa_kv_slab       = reinterpret_cast<__nv_bfloat16*>(slabs + i * slab_1l_b);
            ld.hot_cap           = hot_cap;
            ld.decode_hot_cap    = decode_hot_cap;
            ld.tail_tok_base     = hot_cap * 4;
            ld.verify_tok_base   = ld.tail_tok_base + tail_toks;
            ld.overflow_tok_base = static_cast<int>((slabs_b - i * slab_1l_b) / (HY4_TOK_DIM * sizeof(__nv_bfloat16)));
            ld.overflow_cap      = overflow_cap;
            ld.dir               = reinterpret_cast<uint32_t*>(carve_kv(dir_1l_b));
            ld.max_host_groups   = max_host_groups;
            ld.slot_owner_gid    = reinterpret_cast<int32_t*>(carve_kv(meta_og_b));
            ld.slot_pin_step     = reinterpret_cast<uint32_t*>(carve_kv(meta_pn_b));
            ld.slot_freq         = carve_kv(meta_fr_b);
            ld.slot_owner_req    = reinterpret_cast<int32_t*>(carve_kv(meta_rq_b));
            ld.req_hot_counts    = reinterpret_cast<int32_t*>(carve_kv(meta_rc_b));
            uint8_t* ctrs        = carve_kv(512ULL);
            ld.clock_hand        = reinterpret_cast<uint32_t*>(ctrs);
            ld.d_raw_ov_alloc_ctr= reinterpret_cast<uint32_t*>(ctrs + 64);
            if (!i) {
                errors = reinterpret_cast<uint32_t*>(ctrs + 128);
                MAGNON_CUDA_CHECK(cudaMemsetAsync(errors, 0, sizeof(uint32_t), s));
            }
            ld.error_flags = errors;
            if (track_raw) {
                ld.raw_slot_by_gid = reinterpret_cast<uint32_t*>(carve_kv(raw_map_b));
                ld.raw_owner = reinterpret_cast<uint32_t*>(carve_kv(owner_b));
            } else if (is_comp) {
                dma_raw_slots_[i].clear();
                auto& free = dma_free_raw_[i];
                free.clear();
                for (int j = raw_ov_cap_1l; j > 0; --j) free.push_back(j - 1);
            }

            ld.h_host_kv         = h_cur;
            ld.d_host_kv_uva     = d_cur_uva;
            h_cur += host_kv_1l_bytes;
            if (d_cur_uva) d_cur_uva += host_kv_1l_bytes;
            if (is_comp) {
                ld.h_host_raw_ov     = h_cur;
                ld.d_host_raw_ov_uva = d_cur_uva;
                ld.raw_ov_cap        = raw_ov_cap_1l;
                h_cur += host_ov_1l_bytes;
                if (d_cur_uva) d_cur_uva += host_ov_1l_bytes;
            }
            MAGNON_CUDA_CHECK(cudaMemsetAsync(ld.req_hot_counts, 0, meta_rc_b, s));
            hy4_tiered_layer_reset_sm120(ld, s);
            dsa_kv_pool_[i] = ld.dsa_kv_slab;
        }

        MAGNON_CUDA_CHECK(cudaMalloc(&d_tiered_layers_, HY4_NUM_DSA_LAYERS * sizeof(Hy4TieredLayerDev)));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_tiered_layers_, tiered_layers_, HY4_NUM_DSA_LAYERS * sizeof(Hy4TieredLayerDev), cudaMemcpyHostToDevice, s));

        // 5. Allocate Tiered Scratch, Prefetch History & Persistent DMA Bounce
        tiered_sc_ = Hy4TieredScratchDev{};
        tiered_sc_.max_misses = overflow_cap;
        tiered_sc_.error_flags = errors;
        const char* trace = std::getenv("MAGNON_HY4_KV_TRACE");
        tiered_sc_.trace_stats = trace && trace[0] == '1';
        const char* probe = std::getenv("MAGNON_HY4_PREFILL_PROBE");
        prefill_probe_ = !probe || probe[0] != '0';
        std::fprintf(stderr, "[Hy4 KV] transient=%d groups rows=%d trace=%d probe=%d\n",
                     overflow_cap, overflow_cap / HY4_GROUPS_PER_ROW, tiered_sc_.trace_stats, prefill_probe_);
        tiered_sc_.max_pref_reqs     = total_req_slots_;
        tiered_sc_.max_pref_per_layer= 256;
        const size_t sc_mg   = align256(static_cast<size_t>(tiered_sc_.max_misses) * sizeof(int32_t));
        const size_t sc_off  = align256(static_cast<size_t>(tiered_sc_.max_misses) * sizeof(uint32_t));
        const size_t sc_pref = align256(static_cast<size_t>(HY4_NUM_DSA_LAYERS) * total_req_slots_ * 512ULL * sizeof(int32_t));
        const size_t sc_pcnt = align256(static_cast<size_t>(HY4_NUM_DSA_LAYERS) * total_req_slots_ * sizeof(int32_t));
        const size_t sc_cand = align256(static_cast<size_t>(tiered_sc_.max_pref_per_layer) * sizeof(int32_t));
        const size_t sc_tot  = sc_mg * 3 + sc_off + sc_pref + sc_pcnt + sc_cand + 4096ULL + sizeof(phase_stats_host_);
        MAGNON_CUDA_CHECK(cudaMalloc(&d_tiered_sc_arena_, sc_tot));
        MAGNON_CUDA_CHECK(cudaMemsetAsync(d_tiered_sc_arena_, 0, sc_tot, s));
        uint8_t* sp = reinterpret_cast<uint8_t*>(d_tiered_sc_arena_);
        auto cs = [&](size_t sz) -> uint8_t* { uint8_t* r = sp; sp += sz; return r; };
        tiered_sc_.miss_gids       = reinterpret_cast<int32_t*>(cs(sc_mg));
        tiered_sc_.miss_req_slots  = reinterpret_cast<int32_t*>(cs(sc_mg));
        tiered_sc_.miss_dst_slots  = reinterpret_cast<int32_t*>(cs(sc_mg));
        tiered_sc_.d_dma_offsets   = reinterpret_cast<uint32_t*>(cs(sc_off));
        tiered_sc_.last_topk_gids  = reinterpret_cast<int32_t*>(cs(sc_pref));
        tiered_sc_.last_topk_cnt   = reinterpret_cast<int32_t*>(cs(sc_pcnt));
        tiered_sc_.pref_cand_gids  = reinterpret_cast<int32_t*>(cs(sc_cand));
        uint8_t* sc_ctrs = cs(4096ULL);
        if (tiered_sc_.trace_stats) phase_stats_ = reinterpret_cast<uint64_t*>(cs(sizeof(phase_stats_host_)));
        tiered_sc_.num_misses    = reinterpret_cast<uint32_t*>(sc_ctrs + 0);
        tiered_sc_.num_hits      = reinterpret_cast<uint32_t*>(sc_ctrs + 64);
        tiered_sc_.num_evicts    = reinterpret_cast<uint32_t*>(sc_ctrs + 128);
        tiered_sc_.num_overflows = reinterpret_cast<uint32_t*>(sc_ctrs + 192);
        tiered_sc_.ov_cursor     = reinterpret_cast<uint32_t*>(sc_ctrs + 256);
        tiered_sc_.step_counter  = reinterpret_cast<uint32_t*>(sc_ctrs + 320);
        tiered_sc_.pref_cand_cnt = reinterpret_cast<uint32_t*>(sc_ctrs + 384);
        tiered_sc_.cum_stats     = reinterpret_cast<uint64_t*>(sc_ctrs + 512);
        const uint32_t init_step = 1u;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.step_counter, &init_step, sizeof(uint32_t), cudaMemcpyHostToDevice, s));

        // DMA bounce buffers (40 MiB, chunked cleanly if nm > dma_cap; zero extra VRAM in UVA mode!)
        tiered_sc_.dma_bounce_bytes = 40ULL * 1024 * 1024;
        MAGNON_CUDA_CHECK(cudaMallocHost(&tiered_sc_.h_dma_bounce,  tiered_sc_.dma_bounce_bytes));
        MAGNON_CUDA_CHECK(cudaMallocHost(&tiered_sc_.h_dma_offsets, static_cast<size_t>(tiered_sc_.max_misses) * sizeof(uint32_t)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&tiered_sc_.h_miss_gids,   static_cast<size_t>(tiered_sc_.max_misses) * sizeof(int32_t)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&tiered_sc_.h_num_misses,  sizeof(uint32_t)));
        // Dedicated device DMA staging buffer only in DMA mode (for S2/S3b; UVA mode needs 0 extra VRAM!)
        if (!is_uva_arch(kv_arch_)) {
            MAGNON_CUDA_CHECK(cudaMalloc(&d_tiered_dma_bounce_, tiered_sc_.dma_bounce_bytes));
            tiered_sc_.d_dma_bounce = d_tiered_dma_bounce_;
            // Also tiny 12-layer verify DMA commit staging: 12 * max_verify_batch * 2 * 4640 = ~3.5 MiB
            const size_t vd_b = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * max_verify_batch_ * 2ULL * EXP4_DMA_RAW_STRIDE;
            const size_t vg_b = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * max_verify_batch_ * 2ULL * sizeof(int32_t);
            MAGNON_CUDA_CHECK(cudaMalloc(&d_ver_dma_out_,  vd_b));
            MAGNON_CUDA_CHECK(cudaMalloc(&d_ver_dma_gids_, vg_b));
            MAGNON_CUDA_CHECK(cudaMallocHost(&h_ver_dma_out_,  vd_b));
            MAGNON_CUDA_CHECK(cudaMallocHost(&h_ver_dma_gids_, vg_b));
            dma_pool_.start(8);
        }

        // Prefetch synchronization events (0 overhead when kv_prefetch_ == false)
        for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
            MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&prefetch_start_evt_[i], cudaEventDisableTiming));
            MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&prefetch_done_evt_[i],  cudaEventDisableTiming));
        }
    }

    // Fold the sticky error word into the existing API barrier. Never emit a
    // sampled result or publish a checkpoint from an unsuccessful forward pass.
    void finish_kv_step(cudaStream_t s) {
        uint32_t flags = 0;
        if (is_tiered_) {
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(&flags, tiered_sc_.error_flags, sizeof(flags), cudaMemcpyDeviceToHost, s));
        }
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
        if (flags) {
            MAGNON_CUDA_CHECK(cudaMemsetAsync(tiered_sc_.error_flags, 0, sizeof(flags), s));
            if (flags & HY4_RAW_FULL) throw RawPoolFull();
            throw std::runtime_error("HY4 invalid KV resolution, flags=" + std::to_string(flags));
        }
    }

    int prefill_resolve_rows(int di, const int32_t* pt_row, int end_len, int rows, cudaStream_t s) {
        const int cap = tiered_sc_.max_misses;
        const int safe_rows = cap / HY4_GROUPS_PER_ROW;
        if (!is_tiered_ || end_len / 4 <= cap || rows <= safe_rows) return rows;
        // Eager prefill only. Decode/verify graphs use fixed safe slices.
        // No other consumer can evict from this layer between the probe and pin.
        if (prefill_probe_ && (end_len / 4 + 31) / 32 <= cap) {
            hy4_tiered_count_prefill_misses_sm120(tiered_layers_[di], tiered_sc_, d_topk_slots_,
                                                  d_topk_lens_, HY4_DSA_TOPK, pt_row, end_len, rows, s);
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_num_misses, tiered_sc_.num_misses,
                                              sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            const uint32_t needed = *tiered_sc_.h_num_misses;
            ++probe_tiles_;
            max_probe_misses_ = std::max<uint64_t>(max_probe_misses_, needed);
            if (needed <= static_cast<uint32_t>(cap)) return rows;
        }
        ++split_tiles_;
        return safe_rows;
    }

    void resolve_tiered_dsa_layer(
        int di,
        const int32_t* logical_topk,
        const int32_t* topk_lens,
        const int32_t* row_req_slots,
        const int32_t* row_state_slots,
        int scalar_state_slot,
        const int32_t* row_comm_lens,
        int scalar_comm_len,
        int32_t* out_phys_slots,
        int R, int active_B, int W_verify, bool is_prefill,
        cudaStream_t s, int row_base = 0
    ) {
        const auto& ld = tiered_layers_[di];
        if (phase_stats_) {
            // Prefill, ordinary decode, draft anchor, verify.
            const int phase = !row_comm_lens ? 0 : W_verify ? 3 : row_comm_lens == d_past_lens_ ? 2 : 1;
            tiered_sc_.phase_stats = phase_stats_ + (phase * HY4_NUM_DSA_LAYERS + di) * 8;
        }
        const int ep = static_cast<int>(evict_policy_);
        const bool is_comp = is_comp_arch(kv_arch_);

        // Phase 1: Pin all hits & O(1) lock-free deduplicate unique missing host_gids
        hy4_tiered_pin_and_collect_sm120(
            ld, tiered_sc_, logical_topk, topk_lens, HY4_DSA_TOPK,
            d_page_table_, max_pages_per_req_, row_req_slots, row_comm_lens, scalar_comm_len,
            R, ep, is_prefill, s
        );

        // Phase 2: Fetch missing groups (S1/S3a pure GPU UVA OR S2/S3b CPU-Aggregated DMA)
        if (is_uva_arch(kv_arch_)) {
            const int max_g = is_prefill ? 512 : 256;
            hy4_tiered_alloc_and_fetch_uva_sm120(
                ld, tiered_sc_, max_g, active_B, ep, is_comp, is_prefill, s
            );
        } else {
            // S2 / S3b: CPU-Aggregated Batched DMA over Unpinned THP Host RAM!
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_num_misses, tiered_sc_.num_misses, sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            const int nm = static_cast<int>(std::min<uint32_t>(*tiered_sc_.h_num_misses, static_cast<uint32_t>(tiered_sc_.max_misses)));
            if (nm > 0) {
                hy4_tiered_alloc_victims_only_sm120(ld, tiered_sc_, active_B, ep, is_prefill, s);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_miss_gids, tiered_sc_.miss_gids, static_cast<size_t>(nm) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

                uint64_t xfer_bytes = 0;
                const int dma_max_raw  = static_cast<int>(tiered_sc_.dma_bounce_bytes / HY4_GRP_RAW_BYTES);
                const int dma_max_comp = static_cast<int>(tiered_sc_.dma_bounce_bytes / EXP4_DMA_RAW_STRIDE);
                if (!is_comp) {
                    const uint8_t* h_src_base = ld.h_host_kv;
                    uint8_t* h_dst_base = tiered_sc_.h_dma_bounce;
                    const int32_t* gids = tiered_sc_.h_miss_gids;
                    int off = 0;
                    while (off < nm) {
                        int cnt = std::min(dma_max_raw, nm - off);
                        dma_pool_.parallel_for(cnt, [&](int lo, int hi) {
                            for (int m = lo; m < hi; ++m) {
                                int64_t g = gids[off + m];
                                std::memcpy(h_dst_base + static_cast<size_t>(m) * HY4_GRP_RAW_BYTES,
                                            h_src_base + g * HY4_GRP_RAW_BYTES, HY4_GRP_RAW_BYTES);
                            }
                        });
                        uint64_t chunk_b = static_cast<uint64_t>(cnt) * HY4_GRP_RAW_BYTES;
                        xfer_bytes += chunk_b;
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.d_dma_bounce, h_dst_base, chunk_b, cudaMemcpyHostToDevice, s));
                        // Unpack chunk [off .. off+cnt) using shifted miss_dst_slots view!
                        Hy4TieredScratchDev sc_sub = tiered_sc_;
                        sc_sub.miss_dst_slots = tiered_sc_.miss_dst_slots + off;
                        sc_sub.cum_stats      = (off + cnt >= nm) ? tiered_sc_.cum_stats : nullptr;
                        hy4_tiered_unpack_dma_sm120(ld, sc_sub, tiered_sc_.d_dma_bounce, nullptr, cnt, false, xfer_bytes, s);
                        if (off + cnt < nm) MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                        off += cnt;
                    }
                } else {
                    // Variable-length compressed gather (chunked cleanly if nm > dma_max_comp!)
                    const uint8_t* h_src_base = ld.h_host_kv;
                    const uint8_t* h_ov_base  = ld.h_host_raw_ov;
                    uint8_t* h_dst_base       = tiered_sc_.h_dma_bounce;
                    const int32_t* gids       = tiered_sc_.h_miss_gids;
                    uint32_t* offs            = tiered_sc_.h_dma_offsets;
                    int off = 0;
                    while (off < nm) {
                        int cnt = std::min(dma_max_comp, nm - off);
                        uint32_t cur_off = 0;
                        for (int m = 0; m < cnt; ++m) {
                            offs[m] = cur_off;
                            const uint8_t* sl = h_src_base + static_cast<size_t>(gids[off + m]) * EXP4_SLOT_STRIDE;
                            const auto* hdr = reinterpret_cast<const Exp4GroupHeader*>(sl);
                            if (hdr->flag != EXP4_FLAG_COMP) {
                                const auto it = dma_raw_slots_[di].find(gids[off + m]);
                                const uint32_t slot = hdr->tok_esc_off[0] | (uint32_t(hdr->tok_esc_off[1]) << 16);
                                if (it == dma_raw_slots_[di].end() || it->second != slot)
                                    throw std::runtime_error("invalid HY4 DMA raw owner");
                            }
                            uint32_t rec_b = (hdr->flag == EXP4_FLAG_COMP)
                                ? std::min<uint32_t>(hdr->total_bytes, EXP4_SLOT_STRIDE)
                                : static_cast<uint32_t>(EXP4_DMA_RAW_STRIDE);
                            cur_off += (rec_b + 15u) & ~15u;
                        }
                        xfer_bytes += cur_off;
                        dma_pool_.parallel_for(cnt, [&](int lo, int hi) {
                            for (int m = lo; m < hi; ++m) {
                                const uint8_t* sl = h_src_base + static_cast<size_t>(gids[off + m]) * EXP4_SLOT_STRIDE;
                                const auto* hdr = reinterpret_cast<const Exp4GroupHeader*>(sl);
                                uint8_t* dst = h_dst_base + offs[m];
                                if (hdr->flag == EXP4_FLAG_COMP) {
                                    uint32_t nb = std::min<uint32_t>(hdr->total_bytes, EXP4_SLOT_STRIDE);
                                    std::memcpy(dst, sl, nb);
                                } else {
                                    std::memcpy(dst, sl, EXP4_HDR_BYTES);
                                    uint32_t ov = static_cast<uint32_t>(hdr->tok_esc_off[0]) | (static_cast<uint32_t>(hdr->tok_esc_off[1]) << 16);
                                    std::memcpy(dst + EXP4_HDR_BYTES, h_ov_base + static_cast<size_t>(ov) * HY4_GRP_RAW_BYTES, HY4_GRP_RAW_BYTES);
                                }
                            }
                        });
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.d_dma_offsets, offs, static_cast<size_t>(cnt) * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.d_dma_bounce, h_dst_base, cur_off, cudaMemcpyHostToDevice, s));
                        Hy4TieredScratchDev sc_sub = tiered_sc_;
                        sc_sub.miss_dst_slots = tiered_sc_.miss_dst_slots + off;
                        sc_sub.cum_stats      = (off + cnt >= nm) ? tiered_sc_.cum_stats : nullptr;
                        hy4_tiered_unpack_dma_sm120(ld, sc_sub, tiered_sc_.d_dma_bounce, tiered_sc_.d_dma_offsets, cnt, true, xfer_bytes, s);
                        if (off + cnt < nm) MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                        off += cnt;
                    }
                }
            } else {
                hy4_tiered_unpack_dma_sm120(ld, tiered_sc_, nullptr, nullptr, 0, is_comp, 0ull, s);
            }
        }

        // Phase 3: Remap logical token positions -> physical dsa_kv_slab_ token slots
        hy4_tiered_remap_slots_sm120(
            ld, logical_topk, topk_lens, HY4_DSA_TOPK,
            d_page_table_, max_pages_per_req_, row_req_slots, row_state_slots, scalar_state_slot,
            row_comm_lens, scalar_comm_len, out_phys_slots, R, W_verify, s, row_base
        );
    }

    // DMA ownership is serialized with host gather and import on the scheduler thread.
    void release_dma_raw(int di, int gid) {
        auto& slots = dma_raw_slots_[di];
        auto it = slots.find(gid);
        if (it == slots.end()) return;
        dma_free_raw_[di].push_back(it->second);
        slots.erase(it);
        auto* rec = tiered_layers_[di].h_host_kv + static_cast<size_t>(gid) * EXP4_SLOT_STRIDE;
        reinterpret_cast<Exp4GroupHeader*>(rec)->total_bytes = 0;
    }

    void dma_store_group_host(int di, int32_t host_gid, const uint8_t* h_rec, const uint8_t* raw = nullptr) {
        if (host_gid < 0 || host_gid >= tiered_layers_[di].max_host_groups) return;
        const bool is_comp = is_comp_arch(kv_arch_);
        if (!is_comp) {
            std::memcpy(tiered_layers_[di].h_host_kv + static_cast<size_t>(host_gid) * HY4_GRP_RAW_BYTES, h_rec, HY4_GRP_RAW_BYTES);
        } else {
            uint8_t* dst = tiered_layers_[di].h_host_kv + static_cast<size_t>(host_gid) * EXP4_SLOT_STRIDE;
            const auto* hdr = reinterpret_cast<const Exp4GroupHeader*>(h_rec);
            if (hdr->flag == EXP4_FLAG_COMP) {
                release_dma_raw(di, host_gid);
                uint32_t nb = std::min<uint32_t>(hdr->total_bytes, EXP4_SLOT_STRIDE);
                std::memcpy(dst, h_rec, nb);
            } else {
                auto& slots = dma_raw_slots_[di];
                auto it = slots.find(host_gid);
                if (it == slots.end()) {
                    auto& free = dma_free_raw_[di];
                    if (free.empty()) throw RawPoolFull();
                    it = slots.emplace(host_gid, free.back()).first;
                    free.pop_back();
                }
                const uint32_t ov = it->second;
                Exp4GroupHeader nh = *hdr;
                nh.tok_esc_off[0] = static_cast<uint16_t>(ov & 0xFFFFu);
                nh.tok_esc_off[1] = static_cast<uint16_t>((ov >> 16) & 0xFFFFu);
                std::memcpy(tiered_layers_[di].h_host_raw_ov + static_cast<size_t>(ov) * HY4_GRP_RAW_BYTES,
                            raw ? raw : h_rec + EXP4_HDR_BYTES, HY4_GRP_RAW_BYTES);
                std::memcpy(dst, &nh, EXP4_HDR_BYTES);
            }
        }
    }

    void free_tiered_kv_storage() {
        dma_pool_.stop();
        if (tiered_host_uva_reg_ && tiered_host_mmap_) {
            cudaHostUnregister(tiered_host_mmap_);
            tiered_host_uva_reg_ = false;
        }
        if (tiered_host_mmap_) {
            munmap(tiered_host_mmap_, tiered_host_kv_bytes_);
            tiered_host_mmap_ = nullptr;
        }
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        cf(d_tiered_layers_);
        cf(d_tiered_sc_arena_);
        cf(d_tiered_dma_bounce_);
        cf(d_ver_dma_out_);
        cf(d_ver_dma_gids_);
        cf(d_inv_pages_buf_);
        ch(tiered_sc_.h_dma_bounce);
        ch(tiered_sc_.h_dma_offsets);
        ch(tiered_sc_.h_miss_gids);
        ch(tiered_sc_.h_num_misses);
        ch(h_ver_dma_out_);
        ch(h_ver_dma_gids_);
        ch(h_io_bounce_);
        for (int i = 0; i < HY4_NUM_DSA_LAYERS; ++i) {
            if (prefetch_start_evt_[i]) { cudaEventDestroy(prefetch_start_evt_[i]); prefetch_start_evt_[i] = nullptr; }
            if (prefetch_done_evt_[i])  { cudaEventDestroy(prefetch_done_evt_[i]);  prefetch_done_evt_[i]  = nullptr; }
        }
        tiered_host_kv_bytes_ = 0;
        tiered_host_pinned_bytes_ = 0;
    }

    // ========================================================================
    // Graph-Captured Execution Helper
    // ========================================================================
    template <typename Fn>
    void run_or_capture_graph(const GraphKey& key, Fn&& body, cudaStream_t s) {
        if (!enable_cuda_graph_) {
            body();
            return;
        }
        auto& entry = graph_cache_[key];
        if (entry.exec != nullptr) {
            MAGNON_CUDA_CHECK(cudaGraphLaunch(entry.exec, s));
        } else if (!entry.warmed) {
            body();
            entry.warmed = true;
        } else {
            MAGNON_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            body();
            MAGNON_CUDA_CHECK(cudaStreamEndCapture(s, &entry.graph));
            MAGNON_CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0));
            MAGNON_CUDA_CHECK(cudaGraphLaunch(entry.exec, s));
        }
    }

    // ========================================================================
    // Target-Only W=1 Decode Step (CUDA Graph Captured!)
    // ========================================================================
    MagnonStatus run_target_w1_step(
        EngineContext& ctx, const MagnonDecodeReq* reqs, int B,
        int seq_bucket, int graph_seq_len, MagnonStepResult* out_results,
        bool suffix_already_prepped, cudaStream_t s
    ) {
        // 1. CPU Engram hash & gather into pinned h_eng_rows_[0..3] (takes < 5 us!) + upload to static GPU slots
        for (int b = 0; b < B; ++b) {
            const int sslot = reqs[b].mamba_slot;
            const int32_t id = reqs[b].last_token_id;
            h_verify_toks_[b] = id;
            const EngramHist prev = engram_hist_[sslot];
            for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
                compute_token_engram_hashes(id, prev.last2[0], prev.last2[1], b, ei);
            }
            engram_hist_[sslot].last2[1] = prev.last2[0];
            engram_hist_[sslot].last2[0] = id;
            engram_hist_[sslot].len += 1;
        }
        for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
            gather_engram_rows_range(ei, 0, B);
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_eng_static_rows_[ei], h_eng_rows_[ei],
                static_cast<size_t>(B) * HY4_ENGRAM_HEADS * HY4_ENGRAM_HEAD_DIM * sizeof(__nv_bfloat16),
                cudaMemcpyHostToDevice, s
            ));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_eng_static_hashes_[ei], h_eng_hashes_[ei],
                static_cast<size_t>(B) * HY4_ENGRAM_HEADS * sizeof(int64_t),
                cudaMemcpyHostToDevice, s
            ));
        }
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, h_verify_toks_, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        if (!d_uva_embed_tokens_) {
            const auto* emb_tbl = reinterpret_cast<const uint16_t*>(weights_.host_embed_tokens);
            uint16_t* emb_dst = reinterpret_cast<uint16_t*>(h_emb_stage_);
            for (int b = 0; b < B; ++b) {
                int safe = (h_verify_toks_[b] >= 0 && h_verify_toks_[b] < HY4_VOCAB) ? h_verify_toks_[b] : 0;
                std::memcpy(emb_dst + static_cast<size_t>(b) * HY4_HIDDEN,
                            emb_tbl + static_cast<size_t>(safe) * HY4_HIDDEN, HY4_HIDDEN * 2);
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_x_, h_emb_stage_, static_cast<size_t>(B) * HY4_HIDDEN * 2, cudaMemcpyHostToDevice, s));
        }

        // Periodic frequency decay for E2/E3 every 64 decode steps (outside Graph, <3 us!)
        if (is_tiered_ && evict_policy_ != EvictPolicy::GlobalLru && (++decode_step_counter_ & 63u) == 0u) {
            for (int di = 0; di < HY4_NUM_DSA_LAYERS; ++di) {
                hy4_tiered_decay_freq_sm120(tiered_layers_[di], s);
            }
        }
        bool any_w1_group_completes = false;
        if (is_tiered_ && !is_uva_arch(kv_arch_)) {
            for (int b = 0; b < B; ++b) {
                if ((reqs[b].seq_len & 3) == 3) { any_w1_group_completes = true; break; }
            }
        }

        // 2. Execute / Capture static W=1 Target Graph!
        run_or_capture_graph(GraphKey{0, B, seq_bucket}, [&]() {
            if (is_tiered_) {
                hy4_build_tiered_write_slots_sm120(
                    d_req_slots_, d_state_slots_, d_past_lens_,
                    tiered_layers_[0].tail_tok_base, tiered_layers_[0].verify_tok_base,
                    d_kv_slots_, d_pos_, d_row_req_slots_, B, 1, s
                );
                hy4_expand_committed_lens_sm120(d_past_lens_, d_row_comm_lens_, B, 1, 1, s);
            } else {
                hy4_build_kv_slots_decode_sm120(
                    d_page_table_, max_pages_per_req_, d_req_slots_, d_past_lens_,
                    d_kv_slots_, d_pos_, d_row_req_slots_, B, 1, s
                );
            }
            if (d_uva_embed_tokens_) {
                hy4_uva_embed_gather_sm120(d_uva_embed_tokens_, d_verify_toks_, 1, d_x_, B, s);
            }
            hy4_ihc_expand_sm120(d_x_, d_res4_, B, s);

            for (int l = 0; l < HY4_NUM_LAYERS; ++l) {
                const auto& lw = weights_.layers[l];
                if (lw.engram_idx >= 0) {
                    run_engram_stage_static(ctx, lw.engram_idx, B, s);
                }
                if (l == 0 || lw.engram_idx >= 0) {
                    hy4_ihc_pre_norm_sm120(
                        d_res4_, lw.hc_attn, reinterpret_cast<const __nv_bfloat16*>(lw.in_ln),
                        d_x_, d_post_g0_, B, HY4_RMS_EPS, s
                    );
                }
                run_mla_decode_w1(ctx, lw, B, graph_seq_len, any_w1_group_completes, s);
                hy4_ihc_post_pre_norm_sm120(
                    d_sub_out_, reinterpret_cast<const __nv_bfloat16*>(lw.post_proj_ln), d_post_g0_,
                    d_res4_, lw.hc_mlp, reinterpret_cast<const __nv_bfloat16*>(lw.post_attn_ln),
                    d_x_, d_post_g1_, B, HY4_RMS_EPS, s
                );
                const __nv_bfloat16* mlp_out_ln = run_mlp_stage(ctx, l, lw, B, s);
                if (l + 1 < HY4_NUM_LAYERS && weights_.layers[l + 1].engram_idx < 0) {
                    const auto& nlw = weights_.layers[l + 1];
                    hy4_ihc_post_pre_norm_sm120(
                        d_sub_out_, mlp_out_ln, d_post_g1_,
                        d_res4_, nlw.hc_attn, reinterpret_cast<const __nv_bfloat16*>(nlw.in_ln),
                        d_x_, d_post_g0_, B, HY4_RMS_EPS, s
                    );
                } else {
                    hy4_ihc_post_sm120(d_sub_out_, mlp_out_ln, d_post_g1_, d_res4_, B, HY4_RMS_EPS, s);
                }
            }

            hy4_ihc_head_norm_sm120(
                d_res4_, weights_.hc_head_fn, weights_.hc_head_scale, weights_.hc_head_base,
                reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w), d_final_h_, B, HY4_RMS_EPS, s
            );
            hy4_bf16_linear_sm120(
                ctx.streams, d_final_h_, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                nullptr, d_logits_f32_, B, HY4_VOCAB, HY4_HIDDEN, /*out_fp32=*/true, s
            );
            hy4_sample_f32_batch_sm120(d_logits_f32_, d_sample_cfg_, d_step_ctrs_, d_sample_out_, B, HY4_VOCAB, s);
        }, s);

        MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_sample_out_, d_sample_out_, B * sizeof(Hy4SampleOut), cudaMemcpyDeviceToHost, s));
        finish_kv_step(s);

        for (int b = 0; b < B; ++b) {
            std::memset(&out_results[b], 0, sizeof(MagnonStepResult));
            out_results[b].req_slot             = reqs[b].req_slot;
            out_results[b].num_accepted         = 1;
            out_results[b].accepted_tokens[0]   = h_sample_out_[b].token_id;
            out_results[b].accepted_logprobs[0] = h_sample_out_[b].logprob;
            if (reqs[b].sampling.return_logprobs) {
                int tn = std::min(reqs[b].sampling.top_logprobs_num, 16);
                for (int k = 0; k < tn; ++k) {
                    out_results[b].top_ids[0][k]      = h_sample_out_[b].top_ids[k];
                    out_results[b].top_logprobs[0][k] = h_sample_out_[b].top_logprobs[k];
                }
            }
            ctx.stats.total_verify_steps    += 1;
            ctx.stats.total_accepted_tokens += 1;
        }
        // Keep 64K GPU Suffix History exact across W=1 steps too (for Radix clone & future Suffix hits!)
        if (enable_suffix_draft_ && suffix_ws_.hist_buf) {
            if (!suffix_already_prepped) {
                sm89::suffix_append_prefill_batch_sm89(
                    suffix_ws_, d_state_slots_, d_past_lens_, d_verify_toks_, B, 1, s
                );
            }
            for (int b = 0; b < B; ++b) {
                h_suffix_acc_toks_[b * 8 + 0] = h_sample_out_[b].token_id;
                h_suffix_acc_lens_[b] = 1;
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_suffix_acc_toks_, h_suffix_acc_toks_, static_cast<size_t>(B) * 8 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_suffix_acc_lens_, h_suffix_acc_lens_, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            sm89::suffix_commit_decode_sm89(
                suffix_ws_, d_state_slots_, d_past_lens_, d_suffix_acc_toks_, d_suffix_acc_lens_, B, s
            );
        }
        return MAGNON_OK;
    }

    // ========================================================================
    // Built-in DFly2.1 5L Draft + GPU Suffix Mode 1A Skip + Lossless Target W=8 Verify
    // ========================================================================
    MagnonStatus run_dfly21_w8_step(
        EngineContext& ctx, const MagnonDecodeReq* reqs, int B,
        int seq_bucket, int graph_seq_len, MagnonStepResult* out_results, cudaStream_t s
    ) {
        bool any_suffix_hit = false;
        if (enable_suffix_draft_ && suffix_ws_.hist_buf) {
            for (int b = 0; b < B; ++b) {
                h_suffix_anchors_[b] = reqs[b].last_token_id;
                h_verify_toks_[b * 8 + 0] = reqs[b].last_token_id;
                for (int k = 1; k < 8; ++k) h_verify_toks_[b * 8 + k] = HY4_DFLY_MASK_TOKEN;
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_suffix_anchors_, h_suffix_anchors_, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, h_verify_toks_, static_cast<size_t>(B) * 8 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            sm89::suffix_search_apply_sm89(
                suffix_ws_, d_state_slots_, d_past_lens_, d_suffix_anchors_,
                d_verify_toks_, nullptr, nullptr,
                B, suffix_min_match_, 64, suffix_min_match_, /*apply_override=*/true, s
            );
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_suffix_all_skip_, suffix_ws_.all_skip_flag, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_suffix_best_keys_, suffix_ws_.best_keys, B * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

            if (*h_suffix_all_skip_ == 1) {
                // Full 7-token GPU Suffix Match across ALL requests -> SKIP 5L DFly2.1 Draft (saves 1.8-3.1 ms/step)!
                ctx.stats.total_suffix_skips += 1;
                if (verify_tau_ > 0.0f) upload_verify_len(d_verify_len_, B, true, s);
                return run_verify_w8_after_draft(ctx, reqs, B, seq_bucket, graph_seq_len, out_results, /*used_suffix=*/true, s);
            }
            for (int b = 0; b < B; ++b) {
                if (static_cast<int32_t>(h_suffix_best_keys_[b] >> 32) >= suffix_min_match_) any_suffix_hit = true;
            }
        } else {
            // Seed slot 0 of d_verify_toks_[B, 8] with each request's anchor bonus token!
            for (int b = 0; b < B; ++b) {
                h_verify_toks_[b * 8 + 0] = reqs[b].last_token_id;
                for (int k = 1; k < 8; ++k) h_verify_toks_[b * 8 + k] = HY4_DFLY_MASK_TOKEN;
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_verify_toks_, h_verify_toks_, static_cast<size_t>(B) * 8 * sizeof(int32_t),
                cudaMemcpyHostToDevice, s
            ));
        }

        // The confidence head scores DFly drafts only. Rows that a suffix match overwrites keep W=8.
        if (verify_tau_ > 0.0f) upload_verify_len(d_verify_min_len_, B, any_suffix_hit, s);

        // ---- Graph A: 5L DFly2.1 Draft (query_width=7) + Batched BF16 lm_head + 7-step Logit Correction ----
        const int dfly_bucket = (seq_bucket == 0) ? 0 : 1;
        const int dfly_kv_len = (dfly_bucket == 0) ? 255 : HY4_DSA_TOPK;
        run_or_capture_graph(GraphKey{1, B, dfly_bucket}, [&]() {
            const auto& dw = weights_.dfly;
            const int R_df = B * HY4_DFLY_QUERY_WIDTH; // B * 7

            // 1. Prepare [B, 7] token IDs & positions (with MRoPE delta!) + Zero-Copy UVA embed gather
            hy4_dfly_prep_block_sm120(
                d_verify_toks_, d_past_lens_, d_dfly_block_ids_, d_dfly_block_pos_, B, s,
                d_mrope_deltas_, d_state_slots_
            );
            hy4_uva_embed_gather_sm120(d_uva_embed_tokens_, d_dfly_block_ids_, 1, d_dfly_h_, R_df, s);

            // 2. mtp_fusion (mode="fuse012"): eh_proj(cat(enorm(emb[0]), hnorm(target_h))) -> slots 0, 1, 2!
            hy4_gather_state_rows_sm120(d_dfly_target_h_, d_state_slots_, d_dfly_th_tmp_, B, HY4_HIDDEN, s);
            hy4_concat_norm2_sm120(
                d_dfly_h_, reinterpret_cast<const __nv_bfloat16*>(dw.fus_enorm), HY4_DFLY_QUERY_WIDTH * HY4_HIDDEN,
                d_dfly_th_tmp_, reinterpret_cast<const __nv_bfloat16*>(dw.fus_hnorm),
                d_dfly_cat_, B, HY4_HIDDEN, HY4_RMS_EPS, s
            );
            hy4_bf16_linear_sm120(
                ctx.streams, d_dfly_cat_, reinterpret_cast<const __nv_bfloat16*>(dw.fus_eh_w),
                nullptr, d_dfly_fused_, B, HY4_HIDDEN, 2 * HY4_HIDDEN, false, s
            );
            hy4_dfly_fuse012_sm120(
                d_dfly_h_, d_dfly_fused_,
                reinterpret_cast<const __nv_bfloat16*>(dw.fus_gate0),
                reinterpret_cast<const __nv_bfloat16*>(dw.fus_gate1),
                reinterpret_cast<const __nv_bfloat16*>(dw.fus_gate2),
                B, s
            );

            // 3. 5L DFly2.1 Transformer (32H Absorbed MLA sharing Target KV layers {25,29,33,37,41}!)
            for (int d = 0; d < HY4_DFLY_LAYERS; ++d) {
                const auto& dl = dw.layers[d];
                const int dsa_idx = hy4_dsa_slot(HY4_DFLY_TARGET_LAYERS[d]);

                hy4_rmsnorm_sm120(d_dfly_h_, reinterpret_cast<const __nv_bfloat16*>(dl.in_ln), d_x_, R_df, HY4_HIDDEN, HY4_RMS_EPS, s);
                hy4_bf16_linear_sm120(
                    ctx.streams, d_x_, reinterpret_cast<const __nv_bfloat16*>(dl.qkv_a_w),
                    nullptr, d_qkv_a_, R_df, 1600, HY4_HIDDEN, false, s
                );
                hy4_mla_qka_rmsnorm_sm120(
                    d_qkv_a_,
                    reinterpret_cast<const __nv_bfloat16*>(dl.q_a_ln),
                    reinterpret_cast<const __nv_bfloat16*>(dl.kv_a_ln),
                    d_q_lora_, d_kv_lora_, R_df, HY4_RMS_EPS, s
                );
                hy4_mxfp8_linear_sm120(ctx.streams, d_q_lora_, dl.q_b, d_q_full_, nullptr, R_df, attn_mxfp8_sc_, s);
                // Rotate q_pe & k_pe (theta=1e7) and write linear draft self-KV into d_dfly_self_kv_[B*7, 576]!
                hy4_mla_rope_kv_write_sm120(
                    d_q_full_, d_kv_lora_, d_qkv_a_ + 1536, 1600,
                    d_dfly_block_pos_, HY4_DSA_ROPE_THETA, R_df, HY4_DSA_HEADS, true,
                    nullptr, nullptr, d_dfly_self_kv_, nullptr, nullptr, s
                );
                if (is_tiered_) {
                    hy4_tiered_gather_dfly_topk_sm120(
                        d_dfly_target_topk_ + static_cast<size_t>(d) * max_state_slots_ * HY4_DSA_TOPK,
                        d_dfly_target_tlen_ + static_cast<size_t>(d) * max_state_slots_,
                        d_state_slots_, d_dfly_log_topk_, d_dfly_phys_tlen_, B, s
                    );
                    resolve_tiered_dsa_layer(
                        dsa_idx, d_dfly_log_topk_, d_dfly_phys_tlen_,
                        d_req_slots_, d_state_slots_, 0, d_past_lens_, 0,
                        d_dfly_phys_topk_, B, B, 0, /*is_prefill=*/false, s
                    );
                    hy4_mla_dfly_attn_sm120(
                        ctx.streams, d_q_full_, reinterpret_cast<const __nv_bfloat16*>(dl.kv_b_w), dl.sink_f32,
                        d_q_abs_, d_attn_lat_, d_attn_out_, B, dfly_kv_len,
                        tiered_layers_[dsa_idx].dsa_kv_slab,
                        d_dfly_phys_topk_, d_dfly_phys_tlen_, d_identity_b_, d_dfly_self_kv_, mla_sk_, s
                    );
                    hy4_tiered_clear_overflow_dir_sm120(tiered_layers_[dsa_idx], tiered_sc_, s);
                } else {
                    hy4_mla_dfly_attn_sm120(
                        ctx.streams, d_q_full_, reinterpret_cast<const __nv_bfloat16*>(dl.kv_b_w), dl.sink_f32,
                        d_q_abs_, d_attn_lat_, d_attn_out_, B, dfly_kv_len,
                        dsa_kv_pool_[dsa_idx],
                        d_dfly_target_topk_ + static_cast<size_t>(d) * max_state_slots_ * HY4_DSA_TOPK,
                        d_dfly_target_tlen_ + static_cast<size_t>(d) * max_state_slots_,
                        d_state_slots_, d_dfly_self_kv_, mla_sk_, s
                    );
                }
                hy4_mxfp8_linear_sm120(ctx.streams, d_x_, dl.linear_gate, d_gate_tmp_, d_attn_out_, R_df, attn_mxfp8_sc_, s);
                hy4_mxfp8_linear_sm120(ctx.streams, d_attn_out_, dl.o_proj, d_sub_out_, nullptr, R_df, attn_mxfp8_sc_, s);
                hy4_rmsnorm_add_inplace_sm120(
                    d_sub_out_, reinterpret_cast<const __nv_bfloat16*>(dl.post_proj_ln),
                    d_dfly_h_, R_df, HY4_HIDDEN, HY4_RMS_EPS, s
                );

                // DFly Dense MLP (3072 -> 9216 -> 3072 MXFP8, no swiglu clamp)
                hy4_rmsnorm_sm120(d_dfly_h_, reinterpret_cast<const __nv_bfloat16*>(dl.post_attn_ln), d_x_, R_df, HY4_HIDDEN, HY4_RMS_EPS, s);
                hy4_mxfp8_linear_sm120(ctx.streams, d_x_, dl.mlp_gu, d_dfly_mlp_gu_, nullptr, R_df, attn_mxfp8_sc_, s);
                hy4_silu_mul_sm120(d_dfly_mlp_gu_, d_dfly_mlp_act_, R_df, HY4_DFLY_INTER, 0.0f, s);
                hy4_mxfp8_linear_sm120(ctx.streams, d_dfly_mlp_act_, dl.mlp_down, d_sub_out_, nullptr, R_df, attn_mxfp8_sc_, s);
                hy4_add_inplace_sm120(d_dfly_h_, d_sub_out_, static_cast<int64_t>(R_df) * HY4_HIDDEN, s);
            }

            // 4. Final norm + single batched BF16 base_logits [B*7, 120832]
            hy4_rmsnorm_sm120(d_dfly_h_, reinterpret_cast<const __nv_bfloat16*>(dw.final_norm), d_dfly_h_, R_df, HY4_HIDDEN, HY4_RMS_EPS, s);
            hy4_bf16_linear_sm120(
                ctx.streams, d_dfly_h_, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                nullptr, d_dfly_base_logits_, R_df, HY4_VOCAB, HY4_HIDDEN, /*out_fp32=*/false, s
            );

            // 5. 7-Step Autoregressive Logit Correction -> populates d_verify_toks_[b, 1..7]!
            const auto* lc_ss_bf16 = reinterpret_cast<const __nv_bfloat16*>(dw.lc_slot_sc);
            for (int step = 0; step < HY4_DFLY_NUM_SPEC; ++step) {
                hy4_uva_embed_gather_sm120(d_uva_embed_tokens_, d_verify_toks_ + step, 8, d_dfly_th_tmp_, B, s);
                hy4_concat_norm2_sm120(
                    d_dfly_h_ + static_cast<size_t>(step) * HY4_HIDDEN,
                    reinterpret_cast<const __nv_bfloat16*>(dw.lc_hnorm), HY4_DFLY_QUERY_WIDTH * HY4_HIDDEN,
                    d_dfly_th_tmp_, reinterpret_cast<const __nv_bfloat16*>(dw.lc_enorm),
                    d_dfly_cat_, B, HY4_HIDDEN, HY4_RMS_EPS, s
                );
                hy4_bf16_linear_sm120(
                    ctx.streams, d_dfly_cat_, reinterpret_cast<const __nv_bfloat16*>(dw.lc_gu_w),
                    nullptr, d_dfly_lc_gu_, B, 2 * HY4_DFLY_LC_INTER, 2 * HY4_HIDDEN, false, s
                );
                hy4_silu_mul_sm120(d_dfly_lc_gu_, d_dfly_lc_act_, B, HY4_DFLY_LC_INTER, 0.0f, s);
                hy4_bf16_linear_sm120(
                    ctx.streams, d_dfly_lc_act_, reinterpret_cast<const __nv_bfloat16*>(dw.lc_down_w),
                    nullptr, d_dfly_lc_low_, B, HY4_DFLY_LC_RANK, HY4_DFLY_LC_INTER, false, s
                );
                if (verify_tau_ > 0.0f) {
                    hy4_dfly_confidence_sm120(
                        d_dfly_h_ + static_cast<size_t>(step) * HY4_HIDDEN, HY4_DFLY_QUERY_WIDTH * HY4_HIDDEN,
                        d_dfly_lc_low_, reinterpret_cast<const __nv_bfloat16*>(dw.conf_w),
                        reinterpret_cast<const __nv_bfloat16*>(dw.conf_b), d_dfly_conf_ + step * B, B, s
                    );
                }
                hy4_scale_bf16_scalar_sm120(d_dfly_lc_low_, lc_ss_bf16 + step, static_cast<int64_t>(B) * HY4_DFLY_LC_RANK, s);
                hy4_bf16_linear_sm120(
                    ctx.streams, d_dfly_lc_low_, reinterpret_cast<const __nv_bfloat16*>(dw.lc_out_w),
                    nullptr, d_dfly_delta_logits_, B, HY4_VOCAB, HY4_DFLY_LC_RANK, false, s
                );
                hy4_bf16_add_argmax_sm120(
                    d_dfly_base_logits_ + static_cast<size_t>(step) * HY4_VOCAB,
                    HY4_DFLY_QUERY_WIDTH * HY4_VOCAB,
                    d_dfly_delta_logits_,
                    d_verify_toks_ + step + 1, 8,
                    B, HY4_VOCAB, s
                );
            }
            if (verify_tau_ > 0.0f) {
                hy4_dfly_verify_len_sm120(d_dfly_conf_, d_verify_min_len_, verify_tau_, d_verify_len_, B, s);
            }
        }, s);

        if (any_suffix_hit) {
            // Overlay partial GPU Suffix matches onto DFly2.1's draft for matching requests!
            sm89::suffix_search_apply_sm89(
                suffix_ws_, d_state_slots_, d_past_lens_, d_suffix_anchors_,
                d_verify_toks_, nullptr, nullptr,
                B, suffix_min_match_, 64, suffix_min_match_, /*apply_override=*/true, s
            );
        }
        return run_verify_w8_after_draft(ctx, reqs, B, seq_bucket, graph_seq_len, out_results, any_suffix_hit, s);
    }

    // 8 rows for requests with a suffix match, else only the anchor row.
    void upload_verify_len(int32_t* dst, int B, bool suffix, cudaStream_t s) {
        for (int b = 0; b < B; ++b) {
            const bool hit = suffix && static_cast<int32_t>(h_suffix_best_keys_[b] >> 32) >= suffix_min_match_;
            h_verify_len_[b] = hit ? HY4_DFLY_VERIFY_WIDTH : 1;
        }
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(dst, h_verify_len_, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    }

    // Shared Lossless Target W=8 Verify (supports BOTH B=1..8 DFly2.1 AND B=1..32 GPU Suffix Mode 1A!)
    MagnonStatus run_verify_w8_after_draft(
        EngineContext& ctx, const MagnonDecodeReq* reqs, int B,
        int seq_bucket, int graph_seq_len, MagnonStepResult* out_results,
        bool used_suffix, cudaStream_t s
    ) {
        // ---- Phase B: Tiny D2H sync + CPU Engram Gather for B*8 Candidate Tokens (~20 us!) ----
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            h_verify_toks_, d_verify_toks_, static_cast<size_t>(B) * 8 * sizeof(int32_t),
            cudaMemcpyDeviceToHost, s
        ));
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

        const int R_ver = B * HY4_DFLY_VERIFY_WIDTH; // B * 8
        for (int b = 0; b < B; ++b) {
            const EngramHist prev = engram_hist_[reqs[b].mamba_slot];
            const int32_t* toks = h_verify_toks_ + b * 8;
            for (int w = 0; w < 8; ++w) {
                int32_t t0 = toks[w];
                int32_t t1 = (w >= 1) ? toks[w - 1] : prev.last2[0];
                int32_t t2 = (w >= 2) ? toks[w - 2] : ((w == 1) ? prev.last2[0] : prev.last2[1]);
                for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
                    compute_token_engram_hashes(t0, t1, t2, b * 8 + w, ei);
                }
            }
        }
        for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
            gather_engram_rows_range(ei, 0, R_ver);
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_eng_static_rows_[ei], h_eng_rows_[ei],
                static_cast<size_t>(R_ver) * HY4_ENGRAM_HEADS * HY4_ENGRAM_HEAD_DIM * sizeof(__nv_bfloat16),
                cudaMemcpyHostToDevice, s
            ));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_eng_static_hashes_[ei], h_eng_hashes_[ei],
                static_cast<size_t>(R_ver) * HY4_ENGRAM_HEADS * sizeof(int64_t),
                cudaMemcpyHostToDevice, s
            ));
        }

        // Periodic frequency decay for E2/E3 every 64 decode steps (outside Graph, <3 us!)
        if (is_tiered_ && evict_policy_ != EvictPolicy::GlobalLru && (++decode_step_counter_ & 63u) == 0u) {
            for (int di = 0; di < HY4_NUM_DSA_LAYERS; ++di) {
                hy4_tiered_decay_freq_sm120(tiered_layers_[di], s);
            }
        }

        // ---- Graph C: Target 42L W=8 Verify + Lossless Rejection Sampling + Exact GPU State Commit ----
        const int32_t* verify_len = verify_tau_ > 0.0f ? d_verify_len_ : nullptr;
        run_or_capture_graph(GraphKey{2, B, seq_bucket}, [&]() {
            moe_sc_.row_len = verify_len;
            if (is_tiered_) {
                hy4_build_tiered_write_slots_sm120(
                    d_req_slots_, d_state_slots_, d_past_lens_,
                    tiered_layers_[0].tail_tok_base, tiered_layers_[0].verify_tok_base,
                    d_kv_slots_, d_pos_, d_row_req_slots_, B, HY4_DFLY_VERIFY_WIDTH, s
                );
                hy4_expand_committed_lens_sm120(d_past_lens_, d_row_comm_lens_, B, HY4_DFLY_VERIFY_WIDTH, 0, s);
            } else {
                hy4_build_kv_slots_decode_sm120(
                    d_page_table_, max_pages_per_req_, d_req_slots_, d_past_lens_,
                    d_kv_slots_, d_pos_, d_row_req_slots_, B, HY4_DFLY_VERIFY_WIDTH, s
                );
            }
            hy4_uva_embed_gather_sm120(d_uva_embed_tokens_, d_verify_toks_, 1, d_x_, R_ver, s);
            hy4_ihc_expand_sm120(d_x_, d_res4_, R_ver, s);

            for (int l = 0; l < HY4_NUM_LAYERS; ++l) {
                const auto& lw = weights_.layers[l];
                if (lw.engram_idx >= 0) {
                    run_engram_stage_static(ctx, lw.engram_idx, R_ver, s);
                }
                if (l == 0 || lw.engram_idx >= 0) {
                    hy4_ihc_pre_norm_sm120(
                        d_res4_, lw.hc_attn, reinterpret_cast<const __nv_bfloat16*>(lw.in_ln),
                        d_x_, d_post_g0_, R_ver, HY4_RMS_EPS, s
                    );
                }
                run_mla_verify_w8(ctx, l, lw, B, graph_seq_len, s);
                hy4_ihc_post_pre_norm_sm120(
                    d_sub_out_, reinterpret_cast<const __nv_bfloat16*>(lw.post_proj_ln), d_post_g0_,
                    d_res4_, lw.hc_mlp, reinterpret_cast<const __nv_bfloat16*>(lw.post_attn_ln),
                    d_x_, d_post_g1_, R_ver, HY4_RMS_EPS, s
                );
                const __nv_bfloat16* mlp_out_ln = run_mlp_stage(ctx, l, lw, R_ver, s);
                if (l + 1 < HY4_NUM_LAYERS && weights_.layers[l + 1].engram_idx < 0) {
                    const auto& nlw = weights_.layers[l + 1];
                    hy4_ihc_post_pre_norm_sm120(
                        d_sub_out_, mlp_out_ln, d_post_g1_,
                        d_res4_, nlw.hc_attn, reinterpret_cast<const __nv_bfloat16*>(nlw.in_ln),
                        d_x_, d_post_g0_, R_ver, HY4_RMS_EPS, s
                    );
                } else {
                    hy4_ihc_post_sm120(d_sub_out_, mlp_out_ln, d_post_g1_, d_res4_, R_ver, HY4_RMS_EPS, s);
                }
            }

            // Final head + FP32 lm_head [B*8, V] + Lossless W=8 Verify
            hy4_ihc_head_norm_sm120(
                d_res4_, weights_.hc_head_fn, weights_.hc_head_scale, weights_.hc_head_base,
                reinterpret_cast<const __nv_bfloat16*>(weights_.final_norm_w), d_verify_final_h_, R_ver, HY4_RMS_EPS, s
            );
            hy4_bf16_linear_sm120(
                ctx.streams, d_verify_final_h_, reinterpret_cast<const __nv_bfloat16*>(weights_.lm_head_w),
                nullptr, d_logits_f32_, R_ver, HY4_VOCAB, HY4_HIDDEN, /*out_fp32=*/true, s
            );
            hy4_verify_w8_sm120(d_logits_f32_, d_verify_toks_, d_sample_cfg_, d_step_ctrs_, d_verify_out_, B, HY4_VOCAB, s, verify_len);
            moe_sc_.row_len = nullptr;

            // Exact GPU Commit: DFly2.1 target_h, target_topk[0..4], 30L SWA rings, and 12L DSA IndexPool raw_tail!
            hy4_verify_commit_states_sm120(
                d_verify_out_, d_state_slots_, d_past_lens_,
                d_verify_final_h_, d_dfly_target_h_,
                d_verify_topk_, d_verify_tlen_,
                d_dfly_target_topk_, d_dfly_target_tlen_,
                d_swa_verify_kv_, d_swa_rings_ptr_,
                B, max_state_slots_, s
            );
            for (int l = 0; l < HY4_NUM_LAYERS; ++l) {
                const auto& lw = weights_.layers[l];
                if (!lw.is_swa) {
                    const int di = lw.dsa_idx;
                    hy4_indexpool_commit_accepted_sm120(
                        d_verify_khw_ + static_cast<size_t>(di) * max_verify_batch_ * 8 * 144,
                        d_verify_tail_bak_ + static_cast<size_t>(di) * max_verify_batch_ * 4 * 128,
                        lw.indexer, B, HY4_DFLY_VERIFY_WIDTH,
                        d_past_lens_, d_req_slots_, d_state_slots_, d_verify_out_,
                        d_page_table_, max_pages_per_req_,
                        dsa_raw_tail_[di], dsa_idx_k_[di], dsa_idx_s_[di],
                        HY4_RMS_EPS, s
                    );
                    if (is_tiered_) {
                        const bool is_uva  = is_uva_arch(kv_arch_);
                        const bool is_comp = is_comp_arch(kv_arch_);
                        const size_t rec_stride = is_comp ? EXP4_DMA_RAW_STRIDE : HY4_GRP_RAW_BYTES;
                        uint8_t* dma_out = is_uva ? nullptr : (d_ver_dma_out_ + static_cast<size_t>(di) * max_verify_batch_ * 2ULL * rec_stride);
                        int32_t* dma_gid = is_uva ? nullptr : (d_ver_dma_gids_ + static_cast<size_t>(di) * max_verify_batch_ * 2ULL);
                        hy4_tiered_commit_verify_w8_sm120(
                            tiered_layers_[di], tiered_sc_,
                            d_past_lens_, d_req_slots_, d_state_slots_,
                            &d_verify_out_[0].num_accepted, static_cast<int>(sizeof(Hy4VerifyOut)),
                            d_page_table_, max_pages_per_req_, B, HY4_DFLY_VERIFY_WIDTH,
                            is_uva, is_comp, dma_out, dma_gid, static_cast<int>(evict_policy_), s
                        );
                    }
                }
            }
        }, s);

        MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_verify_out_, d_verify_out_, B * sizeof(Hy4VerifyOut), cudaMemcpyDeviceToHost, s));
        finish_kv_step(s);

        // S2/S3b DMA Verify Commit: scatter newly completed accepted groups into unpinned THP Host L2!
        if (is_tiered_ && !is_uva_arch(kv_arch_)) {
            bool any_completed = false;
            for (int b = 0; b < B; ++b) {
                int na = std::clamp(h_verify_out_[b].num_accepted, 1, HY4_DFLY_VERIFY_WIDTH);
                if (((reqs[b].seq_len + na) >> 2) > (reqs[b].seq_len >> 2)) { any_completed = true; break; }
            }
            if (any_completed) {
                const bool is_comp = is_comp_arch(kv_arch_);
                const size_t rec_stride = is_comp ? EXP4_DMA_RAW_STRIDE : HY4_GRP_RAW_BYTES;
                const size_t vd_b = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * max_verify_batch_ * 2ULL * rec_stride;
                const size_t vg_b = static_cast<size_t>(HY4_NUM_DSA_LAYERS) * max_verify_batch_ * 2ULL * sizeof(int32_t);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_ver_dma_out_,  d_ver_dma_out_,  vd_b, cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_ver_dma_gids_, d_ver_dma_gids_, vg_b, cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                for (int di = 0; di < HY4_NUM_DSA_LAYERS; ++di) {
                    const uint8_t* l_out = h_ver_dma_out_ + static_cast<size_t>(di) * max_verify_batch_ * 2ULL * rec_stride;
                    const int32_t* l_gid = h_ver_dma_gids_ + static_cast<size_t>(di) * max_verify_batch_ * 2ULL;
                    for (int k = 0; k < B * 2; ++k) {
                        if (l_gid[k] >= 0) dma_store_group_host(di, l_gid[k], l_out + static_cast<size_t>(k) * rec_stride);
                    }
                }
            }
        }

        // ---- Phase D: Exact CPU Engram 2-token history commit & populate MagnonStepResult ----
        for (int b = 0; b < B; ++b) {
            std::memset(&out_results[b], 0, sizeof(MagnonStepResult));
            const auto& vo = h_verify_out_[b];
            const int n_acc = std::clamp(vo.num_accepted, 1, HY4_DFLY_VERIFY_WIDTH);
            out_results[b].req_slot     = reqs[b].req_slot;
            out_results[b].num_accepted = n_acc;
            out_results[b].used_suffix  = used_suffix ? 1 : 0;
            for (int k = 0; k < n_acc; ++k) {
                out_results[b].accepted_tokens[k]   = vo.accepted_tokens[k];
                out_results[b].accepted_logprobs[k] = vo.accepted_logprobs[k];
                h_suffix_acc_toks_[b * 8 + k]       = vo.accepted_tokens[k];
                if (reqs[b].sampling.return_logprobs) {
                    int tn = std::min(reqs[b].sampling.top_logprobs_num, 16);
                    for (int j = 0; j < tn; ++j) {
                        out_results[b].top_ids[k][j]      = vo.top_ids[k][j];
                        out_results[b].top_logprobs[k][j] = vo.top_logprobs[k][j];
                    }
                }
            }
            h_suffix_acc_lens_[b] = n_acc;
            // Committed sequence tokens for this verify step are h_verify_toks_[b*8 + 0 .. n_acc-1]!
            const int32_t* toks = h_verify_toks_ + b * 8;
            auto& hist = engram_hist_[reqs[b].mamba_slot];
            if (n_acc >= 2) {
                hist.last2[0] = toks[n_acc - 1];
                hist.last2[1] = toks[n_acc - 2];
            } else {
                hist.last2[1] = hist.last2[0];
                hist.last2[0] = toks[0];
            }
            hist.len += n_acc;
            // Maintain exact MRoPE open-group token-0 pos3d after W=8 verify acceptance (multimodal only -> 0 overhead for text!)
            const int sslot = reqs[b].mamba_slot;
            if (mrope_delta_[sslot] != 0) {
                const int start_p = reqs[b].seq_len;
                const int end_p = start_p + n_acc;
                const int tail_start = (end_p / 4) * 4;
                if (end_p > tail_start && tail_start >= start_p) {
                    const int p_eff = tail_start + mrope_delta_[sslot];
                    tail_pos3d_[sslot] = {p_eff, p_eff, p_eff};
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                        d_tail_pos3d_ + sslot * 3, tail_pos3d_[sslot].data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s
                    ));
                }
            }

            ctx.stats.total_verify_steps    += 1;
            ctx.stats.total_accepted_tokens += n_acc;
        }
        if (enable_suffix_draft_ && suffix_ws_.hist_buf) {
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_suffix_acc_toks_, h_suffix_acc_toks_, static_cast<size_t>(B) * 8 * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_suffix_acc_lens_, h_suffix_acc_lens_, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            sm89::suffix_commit_decode_sm89(
                suffix_ws_, d_state_slots_, d_past_lens_, d_suffix_acc_toks_, d_suffix_acc_lens_, B, s
            );
        }
        return MAGNON_OK;
    }

    // ========================================================================
    // Workspace Allocation (Persistent Slab + Unified Reusable Phase Slab)
    // ========================================================================
    void allocate_workspace_and_staging() {
        const int C = max_chunk_tokens_;
        const int max_dec_rows = max_verify_batch_ * HY4_DFLY_VERIFY_WIDTH; // e.g. 32 * 8 = 256!
        const int max_df_rows  = ((max_df_batch_ * HY4_DFLY_QUERY_WIDTH) + 15) & ~15; // aligned to 16 (64) for padded cuBLASLt!

        // 1. Persistent GPU Slab (Note: d_logits_f32_ moved to d_phase_slab_ -> saves 31 MB VRAM & supports B=32 W=8!)
        const size_t sz_res4      = align256(static_cast<size_t>(C) * HY4_HC_FLAT * sizeof(__nv_bfloat16));
        const size_t sz_x         = align256(static_cast<size_t>(C) * HY4_HIDDEN * sizeof(__nv_bfloat16));
        const size_t sz_sub       = align256(static_cast<size_t>(C) * HY4_HIDDEN * sizeof(__nv_bfloat16));
        const size_t sz_pg        = align256(static_cast<size_t>(C) * HY4_HC_MULT * sizeof(float));
        const size_t sz_fh        = align256(static_cast<size_t>(max_dec_rows) * HY4_HIDDEN * sizeof(__nv_bfloat16));
        const size_t sz_logits    = align256(static_cast<size_t>(max_dec_rows) * HY4_VOCAB * sizeof(float));
        const size_t sz_eng_r     = align256(static_cast<size_t>(C) * HY4_ENGRAM_HEADS * HY4_ENGRAM_HEAD_DIM * sizeof(__nv_bfloat16));
        const size_t sz_eng_h     = align256(static_cast<size_t>(C) * HY4_ENGRAM_HEADS * sizeof(int64_t));
        const size_t sz_eng_sr    = align256(static_cast<size_t>(max_dec_rows) * HY4_ENGRAM_HEADS * HY4_ENGRAM_HEAD_DIM * sizeof(__nv_bfloat16));
        const size_t sz_eng_sh    = align256(static_cast<size_t>(max_dec_rows) * HY4_ENGRAM_HEADS * sizeof(int64_t));
        const size_t sz_pt        = align256(static_cast<size_t>(total_req_slots_) * max_pages_per_req_ * sizeof(int32_t));
        const size_t sz_meta      = align256(static_cast<size_t>(C) * sizeof(int32_t));
        const size_t sz_scfg      = align256(static_cast<size_t>(max_dec_rows) * sizeof(Hy4SampleCfg));
        const size_t sz_sout      = align256(static_cast<size_t>(max_dec_rows) * sizeof(Hy4SampleOut));
        const size_t sz_vout      = align256(static_cast<size_t>(max_verify_batch_) * sizeof(Hy4VerifyOut));
        // DFly2.1 & B=1..32 Verify persistent state
        const size_t sz_df_th     = align256(static_cast<size_t>(max_state_slots_) * HY4_HIDDEN * sizeof(__nv_bfloat16));
        const size_t sz_df_tk     = align256(static_cast<size_t>(HY4_DFLY_LAYERS) * max_state_slots_ * HY4_DSA_TOPK * sizeof(int32_t));
        const size_t sz_df_tl     = align256(static_cast<size_t>(HY4_DFLY_LAYERS) * max_state_slots_ * sizeof(int32_t));
        const size_t sz_df_h      = align256(static_cast<size_t>(max_df_rows) * HY4_HIDDEN * sizeof(__nv_bfloat16));
        const size_t sz_df_skv    = align256(static_cast<size_t>(max_df_rows) * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16));
        const size_t sz_df_ids    = align256(static_cast<size_t>(max_dec_rows) * sizeof(int32_t));
        const size_t sz_ver_tk    = align256(static_cast<size_t>(HY4_DFLY_LAYERS) * max_verify_batch_ * 8 * HY4_DSA_TOPK * sizeof(int32_t));
        const size_t sz_ver_tl    = align256(static_cast<size_t>(HY4_DFLY_LAYERS) * max_verify_batch_ * 8 * sizeof(int32_t));
        const size_t sz_ver_khw   = align256(static_cast<size_t>(HY4_NUM_DSA_LAYERS) * max_verify_batch_ * 8 * 144 * sizeof(__nv_bfloat16));
        const size_t sz_ver_tbak  = align256(static_cast<size_t>(HY4_NUM_DSA_LAYERS) * max_verify_batch_ * 4 * 128 * sizeof(__nv_bfloat16));
        const size_t sz_swa_vkv   = align256(static_cast<size_t>(HY4_NUM_SWA_LAYERS) * max_verify_batch_ * 8 * HY4_KV_CACHED_DIM * sizeof(__nv_bfloat16));
        const size_t sz_mrope_d   = align256(static_cast<size_t>(max_state_slots_) * sizeof(int32_t));
        const size_t sz_tail_p3   = align256(static_cast<size_t>(max_state_slots_) * 3 * sizeof(int32_t));
        const size_t sz_pref_p3   = align256(static_cast<size_t>(3) * C * sizeof(int32_t));
        const size_t sz_suf_b     = align256(static_cast<size_t>(max_verify_batch_) * sizeof(int32_t));
        const size_t sz_df_conf   = align256(static_cast<size_t>(max_df_batch_) * HY4_DFLY_NUM_SPEC * sizeof(float));
        const size_t sz_suf_b8    = align256(static_cast<size_t>(max_verify_batch_) * 8 * sizeof(int32_t));
        const size_t sz_df_tk_b   = align256(static_cast<size_t>(max_df_batch_) * HY4_DSA_TOPK * sizeof(int32_t));

        const size_t persist_bytes =
            sz_res4 + sz_x + sz_sub + 2 * sz_pg + 2 * sz_fh +
            2 * (sz_eng_r + sz_eng_h) + 4 * (sz_eng_sr + sz_eng_sh) +
            sz_pt + 10 * sz_meta + sz_scfg + sz_sout + sz_vout +
            sz_df_th + sz_df_tk + sz_df_tl + sz_df_h + sz_df_skv + 3 * sz_df_ids +
            sz_ver_tk + sz_ver_tl + sz_ver_khw + sz_ver_tbak + sz_swa_vkv +
            sz_mrope_d + sz_tail_p3 + sz_pref_p3 + 6 * sz_suf_b + sz_suf_b8 + sz_df_conf + 2 * sz_df_tk_b;

        MAGNON_CUDA_CHECK(cudaMalloc(&d_persist_slab_, persist_bytes));
        MAGNON_CUDA_CHECK(cudaMemset(d_persist_slab_, 0, persist_bytes));
        uint8_t* p = reinterpret_cast<uint8_t*>(d_persist_slab_);
        auto carve_p = [&](size_t sz) -> uint8_t* { uint8_t* r = p; p += sz; return r; };

        d_res4_           = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_res4));
        d_x_              = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_x));
        d_sub_out_        = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_sub));
        d_post_g0_        = reinterpret_cast<float*>(carve_p(sz_pg));
        d_post_g1_        = reinterpret_cast<float*>(carve_p(sz_pg));
        d_final_h_        = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_fh));
        d_verify_final_h_ = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_fh));
        for (int i = 0; i < 2; ++i) {
            d_eng_rows_[i]   = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_eng_r));
            d_eng_hashes_[i] = reinterpret_cast<int64_t*>(carve_p(sz_eng_h));
        }
        for (int i = 0; i < HY4_NUM_ENGRAM_LAYERS; ++i) {
            d_eng_static_rows_[i]   = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_eng_sr));
            d_eng_static_hashes_[i] = reinterpret_cast<int64_t*>(carve_p(sz_eng_sh));
        }
        d_page_table_     = reinterpret_cast<int32_t*>(carve_p(sz_pt));
        d_kv_slots_       = reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_pos_            = reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_row_req_slots_  = reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_row_state_slots_= reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_req_slots_      = reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_state_slots_    = reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_past_lens_      = reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_step_ctrs_      = reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_sample_cfg_     = reinterpret_cast<Hy4SampleCfg*>(carve_p(sz_scfg));
        d_sample_out_     = reinterpret_cast<Hy4SampleOut*>(carve_p(sz_sout));
        d_verify_out_     = reinterpret_cast<Hy4VerifyOut*>(carve_p(sz_vout));
        d_dfly_target_h_    = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_df_th));
        d_dfly_target_topk_ = reinterpret_cast<int32_t*>(carve_p(sz_df_tk));
        d_dfly_target_tlen_ = reinterpret_cast<int32_t*>(carve_p(sz_df_tl));
        d_dfly_h_           = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_df_h));
        d_dfly_self_kv_     = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_df_skv));
        d_verify_toks_      = reinterpret_cast<int32_t*>(carve_p(sz_df_ids));
        d_dfly_block_ids_   = reinterpret_cast<int32_t*>(carve_p(sz_df_ids));
        d_dfly_block_pos_   = reinterpret_cast<int32_t*>(carve_p(sz_df_ids));
        d_verify_topk_      = reinterpret_cast<int32_t*>(carve_p(sz_ver_tk));
        d_verify_tlen_      = reinterpret_cast<int32_t*>(carve_p(sz_ver_tl));
        d_verify_khw_       = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_ver_khw));
        d_verify_tail_bak_  = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_ver_tbak));
        d_swa_verify_kv_    = reinterpret_cast<__nv_bfloat16*>(carve_p(sz_swa_vkv));
        d_mrope_deltas_     = reinterpret_cast<int32_t*>(carve_p(sz_mrope_d));
        d_tail_pos3d_       = reinterpret_cast<int32_t*>(carve_p(sz_tail_p3));
        d_prefill_pos3d_    = reinterpret_cast<int32_t*>(carve_p(sz_pref_p3));
        d_suffix_anchors_   = reinterpret_cast<int32_t*>(carve_p(sz_suf_b));
        d_suffix_acc_lens_  = reinterpret_cast<int32_t*>(carve_p(sz_suf_b));
        d_suffix_acc_toks_  = reinterpret_cast<int32_t*>(carve_p(sz_suf_b8));
        d_verify_len_       = reinterpret_cast<int32_t*>(carve_p(sz_suf_b));
        d_verify_min_len_   = reinterpret_cast<int32_t*>(carve_p(sz_suf_b));
        d_dfly_phys_tlen_   = reinterpret_cast<int32_t*>(carve_p(sz_suf_b));
        d_identity_b_       = reinterpret_cast<int32_t*>(carve_p(sz_suf_b));
        d_row_comm_lens_    = reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_row_pref_ss_      = reinterpret_cast<int32_t*>(carve_p(sz_meta));
        d_dfly_log_topk_    = reinterpret_cast<int32_t*>(carve_p(sz_df_tk_b));
        d_dfly_phys_topk_   = reinterpret_cast<int32_t*>(carve_p(sz_df_tk_b));
        d_dfly_conf_        = reinterpret_cast<float*>(carve_p(sz_df_conf));
        {
            std::vector<int32_t> h_id(max_verify_batch_);
            for (int i = 0; i < max_verify_batch_; ++i) h_id[i] = i;
            MAGNON_CUDA_CHECK(cudaMemcpy(d_identity_b_, h_id.data(), h_id.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        MAGNON_CUDA_CHECK(cudaMalloc(&d_inv_pages_buf_, 4096 * sizeof(int32_t)));
        tiered_io_bounce_bytes_ = 64ULL * 1024 * 1024;
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_io_bounce_, tiered_io_bounce_bytes_));

        // GPU Suffix Mode 1A 64K Ring History Workspace (~9.5 MB for 37 state slots!)
        size_t suffix_bytes = 0;
        if (enable_suffix_draft_) {
            suffix_ws_.max_mamba_slots = max_state_slots_;
            const size_t hist_b = static_cast<size_t>(max_state_slots_) * sm89::SuffixWorkspace::HIST_SIZE * sizeof(int32_t);
            MAGNON_CUDA_CHECK(cudaMalloc(&suffix_ws_.hist_buf, hist_b));
            MAGNON_CUDA_CHECK(cudaMemset(suffix_ws_.hist_buf, 0xFF, hist_b));
            MAGNON_CUDA_CHECK(cudaMalloc(&suffix_ws_.best_keys, static_cast<size_t>(max_verify_batch_) * sizeof(uint64_t)));
            MAGNON_CUDA_CHECK(cudaMalloc(&suffix_ws_.all_skip_flag, sizeof(int32_t)));
            MAGNON_CUDA_CHECK(cudaMalloc(&suffix_ws_.stats, 4 * sizeof(int64_t)));
            MAGNON_CUDA_CHECK(cudaMemset(suffix_ws_.stats, 0, 4 * sizeof(int64_t)));
            suffix_bytes = hist_b + static_cast<size_t>(max_verify_batch_) * sizeof(uint64_t) + 64;
        }

        // 2. Unified Reusable Phase Scratch Slab
        const size_t a_qkva   = align256(static_cast<size_t>(C) * 1600 * 2);
        const size_t a_qlora  = align256(static_cast<size_t>(C) * 1024 * 2);
        const size_t a_kvlora = align256(static_cast<size_t>(C) * 512 * 2);
        const size_t a_qfull  = align256(static_cast<size_t>(C) * HY4_SWA_HEADS * 256 * 2);
        const size_t a_aout   = align256(static_cast<size_t>(C) * HY4_SWA_HEADS * 256 * 2);
        const size_t a_qabs   = align256(static_cast<size_t>(HY4_ATTN_TILE) * HY4_SWA_HEADS * 512 * 2);
        const size_t a_alat   = align256(static_cast<size_t>(HY4_ATTN_TILE) * HY4_SWA_HEADS * 512 * 2);
        const size_t a_po     = align256(static_cast<size_t>(256) * HY4_SWA_HEADS * 512 * 4);
        const size_t a_plse   = align256(static_cast<size_t>(256) * HY4_SWA_HEADS * 4);
        const size_t a_khw    = align256(static_cast<size_t>(C) * 144 * 2);
        const size_t a_qidx   = align256(static_cast<size_t>(C) * 2048 * 2);
        const size_t a_iqfp8  = align256(static_cast<size_t>(HY4_ATTN_TILE) * 16 * 128);
        const size_t a_iwf32  = align256(static_cast<size_t>(HY4_ATTN_TILE) * 16 * 4);
        // IndexPool uses 16-bit sortable uint16 scores:
        //   - seq <= 524K (131072 grps): HY4_ATTN_TILE=564 -> 564 * 131072 * 2 = 147.8 MB
        //   - seq >  524K..1M (262144 grps): tile=512 -> 512 * 262144 * 2 = 268.4 MB (0 extra VRAM vs S0!)
        //   - SWA kv_up parks 264.2 MB here!
        const size_t a_iscores= align256(static_cast<size_t>(512) * HY4_MAX_IDX_GROUPS * 2);
        const size_t a_itopk  = align256(static_cast<size_t>(HY4_ATTN_TILE) * HY4_DSA_TOPK * 4);
        const size_t a_ptopk  = align256(static_cast<size_t>(HY4_ATTN_TILE) * HY4_DSA_TOPK * 4);
        const size_t a_ilen   = align256(static_cast<size_t>(HY4_ATTN_TILE) * 4);
        const size_t a_tpos   = align256(static_cast<size_t>(HY4_ATTN_TILE) * 4);
        const size_t a_mxf_q  = align256(static_cast<size_t>(C) * HY4_SWA_HEADS * 256);
        const size_t a_mxf_s  = align256(static_cast<size_t>((C + 127) & ~127) * (HY4_SWA_HEADS * 256 / 32));
        const size_t attn_bytes = a_qkva + a_qlora + a_kvlora + a_qfull + a_aout + a_qabs + a_alat +
                                  a_po + a_plse + a_khw + a_qidx + a_iqfp8 + a_iwf32 + a_iscores +
                                  a_itopk + a_ptopk + a_ilen + a_tpos + a_mxf_q + a_mxf_s;

        const size_t max_assigns = static_cast<size_t>(C) * HY4_TOP_K;
        const size_t m_xlat  = align256(static_cast<size_t>(C) * HY4_LATENT_DIM * 2);
        const size_t m_rlat  = align256(static_cast<size_t>(C) * HY4_LATENT_DIM * 2);
        const size_t m_shgu  = align256(static_cast<size_t>(C) * 2 * HY4_LATENT_DIM * 2);
        const size_t m_shact = align256(static_cast<size_t>(C) * HY4_LATENT_DIM * 2);
        const size_t m_shout = align256(static_cast<size_t>(C) * HY4_HIDDEN * 2);
        const size_t m_rlog  = align256(static_cast<size_t>(C) * HY4_NUM_EXPERTS * 2);
        const size_t m_tkid  = align256(max_assigns * 4);
        const size_t m_tkw   = align256(max_assigns * 4);
        const size_t m_ecnt  = align256(HY4_NUM_EXPERTS * 4);
        const size_t m_eoff  = align256((HY4_NUM_EXPERTS + 1) * 4);
        const size_t m_ecur  = align256(HY4_NUM_EXPERTS * 4);
        const size_t m_stok  = align256(max_assigns * 4);
        const size_t m_sw    = align256(max_assigns * 4);
        const size_t m_aexp  = align256(HY4_NUM_EXPERTS * 4);
        const size_t m_na    = align256(16);
        // The fused W4A4 path writes quantized SwiGLU output directly. Reuse
        // the BF16 intermediate's place in the phase arena for FP32 terms.
        const char* w2_env = std::getenv("MAGNON_HY4_ORDERED_W2");
        const bool ordered_w2 = !force_w4a16_ && w2_env && w2_env[0] == '1';
        const size_t m_routes = ordered_w2 ? m_tkid : 0;
        const size_t m_mid = align256(max_assigns * HY4_LATENT_DIM *
                                       (ordered_w2 ? sizeof(float) : sizeof(__nv_bfloat16)));
        const size_t m_fp4q  = align256(max_assigns * (HY4_LATENT_DIM / 2));
        const size_t m_fp4s  = align256(max_assigns * (HY4_LATENT_DIM / 16));
        const size_t m_rf32  = align256(static_cast<size_t>(C) * HY4_LATENT_DIM * 4);
        const size_t m_tiles = align256(max_assigns * 4);
        const size_t m_mxfq  = align256(static_cast<size_t>(C) * HY4_HIDDEN);
        const size_t m_mxfs  = align256(static_cast<size_t>((C + 127) & ~127) * (HY4_HIDDEN / 32));
        const size_t moe_bytes = m_xlat + m_rlat + m_shgu + m_shact + m_shout + m_rlog +
                                 m_tkid + m_tkw + m_ecnt + m_eoff + m_ecur + m_stok + m_sw +
                                 m_aexp + m_na + m_routes + m_mid + 2 * m_fp4q + 2 * m_fp4s + m_rf32 + 2 * m_tiles + m_na +
                                 m_mxfq + m_mxfs;

        const size_t l0_gu   = align256(static_cast<size_t>(C) * 2 * HY4_DENSE_INTER * 2);
        const size_t l0_act  = align256(static_cast<size_t>(C) * HY4_DENSE_INTER * 2);
        const size_t l0_bytes = l0_gu + l0_act;

        const size_t e_nrm   = align256(static_cast<size_t>(C) * HY4_ENGRAM_CONCAT_DIM * 2);
        const size_t e_kv    = align256(static_cast<size_t>(C) * 5 * HY4_HIDDEN * 2);
        const size_t eng_bytes = e_nrm + e_kv;

        const size_t phase_bytes = std::max({attn_bytes, moe_bytes, l0_bytes, eng_bytes, sz_logits, static_cast<size_t>(320ULL * 1024 * 1024)});
        MAGNON_CUDA_CHECK(cudaMalloc(&d_phase_slab_, phase_bytes));
        ws_total_bytes_ = persist_bytes + phase_bytes + suffix_bytes;
        // Alias d_logits_f32_ to d_phase_slab_ (only live after 42L forward finishes; supports B=32 W=8 with 0 extra VRAM!)
        d_logits_f32_ = reinterpret_cast<float*>(d_phase_slab_);

        // Bind Attention aliases
        {
            uint8_t* a = reinterpret_cast<uint8_t*>(d_phase_slab_);
            auto ca = [&](size_t sz) -> uint8_t* { uint8_t* r = a; a += sz; return r; };
            d_qkv_a_      = reinterpret_cast<__nv_bfloat16*>(ca(a_qkva));
            d_q_lora_     = reinterpret_cast<__nv_bfloat16*>(ca(a_qlora));
            d_kv_lora_    = reinterpret_cast<__nv_bfloat16*>(ca(a_kvlora));
            d_q_full_     = reinterpret_cast<__nv_bfloat16*>(ca(a_qfull));
            d_gate_tmp_   = d_q_full_;
            d_attn_out_   = reinterpret_cast<__nv_bfloat16*>(ca(a_aout));
            d_q_abs_      = reinterpret_cast<__nv_bfloat16*>(ca(a_qabs));
            d_attn_lat_   = reinterpret_cast<__nv_bfloat16*>(ca(a_alat));
            mla_sk_.partial_o   = reinterpret_cast<float*>(ca(a_po));
            mla_sk_.partial_lse = reinterpret_cast<float*>(ca(a_plse));
            mla_sk_.max_splits  = 8;
            d_idx_khw_    = reinterpret_cast<__nv_bfloat16*>(ca(a_khw));
            d_idx_q_raw_  = reinterpret_cast<__nv_bfloat16*>(ca(a_qidx));
            d_idx_q_fp8_  = ca(a_iqfp8);
            d_idx_w_f32_  = reinterpret_cast<float*>(ca(a_iwf32));
            d_idx_scores_ = reinterpret_cast<float*>(ca(a_iscores));
            d_swa_lin_kv_ = reinterpret_cast<__nv_bfloat16*>(d_idx_scores_);
            d_topk_slots_ = reinterpret_cast<int32_t*>(ca(a_itopk));
            d_phys_topk_slots_ = reinterpret_cast<int32_t*>(ca(a_ptopk));
            d_topk_lens_  = reinterpret_cast<int32_t*>(ca(a_ilen));
            d_tmp_pos_    = reinterpret_cast<int32_t*>(ca(a_tpos));
            attn_mxfp8_sc_.x_q  = ca(a_mxf_q);
            attn_mxfp8_sc_.x_sf = ca(a_mxf_s);
        }

        // Bind DFly2.1 MLP & Logit-Correction aliases inside d_phase_slab_ (non-overlapping with attn_mxfp8_sc_!)
        {
            uint8_t* df = reinterpret_cast<uint8_t*>(d_phase_slab_);
            auto cd = [&](size_t sz) -> uint8_t* { uint8_t* r = df; df += sz; return r; };
            d_dfly_th_tmp_       = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_batch_) * HY4_HIDDEN * 2)));
            d_dfly_cat_          = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_batch_) * 2 * HY4_HIDDEN * 2)));
            d_dfly_fused_        = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_batch_) * HY4_HIDDEN * 2)));
            d_dfly_mlp_gu_       = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_rows) * 2 * HY4_DFLY_INTER * 2)));
            d_dfly_mlp_act_      = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_rows) * HY4_DFLY_INTER * 2)));
            d_dfly_lc_gu_        = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_batch_) * 2 * HY4_DFLY_LC_INTER * 2)));
            d_dfly_lc_act_       = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_batch_) * HY4_DFLY_LC_INTER * 2)));
            d_dfly_lc_low_       = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_batch_) * HY4_DFLY_LC_RANK * 2)));
            d_dfly_base_logits_  = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_rows) * HY4_VOCAB * 2)));
            d_dfly_delta_logits_ = reinterpret_cast<__nv_bfloat16*>(cd(align256(static_cast<size_t>(max_df_batch_) * HY4_VOCAB * 2)));
            // Total DFly phase slice = ~19 MB, completely disjoint from attn_mxfp8_sc_ (at ~510 MB)!
        }

        // Bind MoE aliases
        {
            uint8_t* m = reinterpret_cast<uint8_t*>(d_phase_slab_);
            auto cm = [&](size_t sz) -> uint8_t* { uint8_t* r = m; m += sz; return r; };
            d_x_lat_          = reinterpret_cast<__nv_bfloat16*>(cm(m_xlat));
            d_routed_lat_     = reinterpret_cast<__nv_bfloat16*>(cm(m_rlat));
            d_sh_gu_          = reinterpret_cast<__nv_bfloat16*>(cm(m_shgu));
            d_sh_act_         = reinterpret_cast<__nv_bfloat16*>(cm(m_shact));
            d_sh_out_         = reinterpret_cast<__nv_bfloat16*>(cm(m_shout));
            moe_sc_.router_logits = reinterpret_cast<__nv_bfloat16*>(cm(m_rlog));
            moe_sc_.topk_ids      = reinterpret_cast<int32_t*>(cm(m_tkid));
            moe_sc_.topk_weights  = reinterpret_cast<float*>(cm(m_tkw));
            moe_sc_.exp_counts    = reinterpret_cast<int32_t*>(cm(m_ecnt));
            moe_sc_.exp_offsets   = reinterpret_cast<int32_t*>(cm(m_eoff));
            moe_sc_.exp_cursors   = reinterpret_cast<int32_t*>(cm(m_ecur));
            moe_sc_.sorted_tok    = reinterpret_cast<int32_t*>(cm(m_stok));
            moe_sc_.sorted_w      = reinterpret_cast<float*>(cm(m_sw));
            moe_sc_.active_exps   = reinterpret_cast<int32_t*>(cm(m_aexp));
            moe_sc_.num_active    = reinterpret_cast<int32_t*>(cm(m_na));
            moe_sc_.sorted_route  = ordered_w2 ? reinterpret_cast<int32_t*>(cm(m_routes)) : nullptr;
            moe_sc_.w2_partials   = ordered_w2 ? reinterpret_cast<float*>(cm(m_mid)) : nullptr;
            moe_sc_.act_mid       = ordered_w2 ? nullptr : reinterpret_cast<__nv_bfloat16*>(cm(m_mid));
            moe_sc_.x_fp4_q       = cm(m_fp4q);
            moe_sc_.mid_fp4_q     = cm(m_fp4q); // Disjoint from x_fp4_q for race-free Fused W13->NVFP4 epilogue!
            moe_sc_.x_fp4_sf      = cm(m_fp4s);
            moe_sc_.mid_fp4_sf    = cm(m_fp4s);
            moe_sc_.routed_f32    = reinterpret_cast<float*>(cm(m_rf32));
            moe_sc_.tile_expert   = reinterpret_cast<int32_t*>(cm(m_tiles));
            moe_sc_.tile_m_off    = reinterpret_cast<int32_t*>(cm(m_tiles));
            moe_sc_.num_tiles     = reinterpret_cast<int32_t*>(cm(m_na));
            moe_mxfp8_sc_.x_q     = cm(m_mxfq);
            moe_mxfp8_sc_.x_sf    = cm(m_mxfs);
        }

        // Bind L0 Dense MLP & Engram aliases
        {
            uint8_t* p0 = reinterpret_cast<uint8_t*>(d_phase_slab_);
            d_l0_gu_      = reinterpret_cast<__nv_bfloat16*>(p0);
            d_l0_act_     = reinterpret_cast<__nv_bfloat16*>(p0 + l0_gu);
            d_eng_normed_ = reinterpret_cast<__nv_bfloat16*>(p0);
            d_eng_kv_     = reinterpret_cast<__nv_bfloat16*>(p0 + e_nrm);
        }

        // 3. Pinned Host Staging Buffers (~75 MB total) + CUDA Events
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_emb_stage_, static_cast<size_t>(C) * HY4_HIDDEN * sizeof(__nv_bfloat16)));
        for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
            MAGNON_CUDA_CHECK(cudaMallocHost(&h_eng_rows_[ei], static_cast<size_t>(C) * HY4_ENGRAM_HEADS * HY4_ENGRAM_HEAD_DIM * sizeof(__nv_bfloat16)));
            MAGNON_CUDA_CHECK(cudaMallocHost(&h_eng_hashes_[ei], static_cast<size_t>(C) * HY4_ENGRAM_HEADS * sizeof(int64_t)));
            MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&eng_ready_evt_[ei], cudaEventDisableTiming));
            MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&eng_consumed_evt_[ei], cudaEventDisableTiming));
        }
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_sample_out_, static_cast<size_t>(max_dec_rows) * sizeof(Hy4SampleOut)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_verify_out_, static_cast<size_t>(max_verify_batch_) * sizeof(Hy4VerifyOut)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_verify_toks_, static_cast<size_t>(max_dec_rows) * sizeof(int32_t)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_suffix_anchors_, static_cast<size_t>(max_verify_batch_) * sizeof(int32_t)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_suffix_best_keys_, static_cast<size_t>(max_verify_batch_) * sizeof(uint64_t)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_suffix_all_skip_, sizeof(int32_t)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_suffix_acc_toks_, static_cast<size_t>(max_verify_batch_) * 8 * sizeof(int32_t)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_suffix_acc_lens_, static_cast<size_t>(max_verify_batch_) * sizeof(int32_t)));
        MAGNON_CUDA_CHECK(cudaMallocHost(&h_verify_len_, static_cast<size_t>(max_verify_batch_) * sizeof(int32_t)));
    }

    void sync_page_table(int req_slot, const int32_t* host_pages, int num_pages, bool force_full, cudaStream_t s) {
        if (num_pages <= 0) return;
        auto& mirror = page_table_mirror_[req_slot];
        int first_diff = 0;
        if (!force_full) {
            const int common = std::min(static_cast<int>(mirror.size()), num_pages);
            first_diff = common;
            for (int i = 0; i < common; ++i) {
                if (mirror[i] != host_pages[i]) {
                    first_diff = i;
                    break;
                }
            }
        }
        const int count = num_pages - first_diff;
        if (count > 0) {
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_page_table_ + static_cast<int64_t>(req_slot) * max_pages_per_req_ + first_diff,
                host_pages + first_diff,
                static_cast<size_t>(count) * sizeof(int32_t),
                cudaMemcpyHostToDevice, s
            ));
        }
        mirror.assign(host_pages, host_pages + num_pages);
        page_table_synced_len_[req_slot] = num_pages;
    }

    inline void compute_token_engram_hashes(int32_t tok0, int32_t tok1, int32_t tok2, int t, int ei) {
        int64_t* dst = h_eng_hashes_[ei] + static_cast<size_t>(t) * HY4_ENGRAM_HEADS;
        // Exact match to SGLang FlashEngramHasher: mask pad & visual pad tokens (image_token_id, video_token_id) -> -1!
        if (tok0 < 0 || tok0 >= HY4_VOCAB || tok0 == HY4_ENGRAM_PAD_TOK ||
            tok0 == HY4_IMAGE_PAD_ID || tok0 == HY4_VIDEO_PAD_ID) {
            for (int h = 0; h < HY4_ENGRAM_HEADS; ++h) dst[h] = -1;
            return;
        }
        const int64_t c0 = token_map_[tok0];
        const int64_t c1 = (tok1 >= 0 && tok1 < HY4_VOCAB) ? token_map_[tok1] : engram_pad_comp_;
        const int64_t c2 = (tok2 >= 0 && tok2 < HY4_VOCAB) ? token_map_[tok2] : engram_pad_comp_;

        const int64_t p0 = c0 * HY4_ENGRAM_MULTIPLIERS[ei][0];
        const int64_t p1 = c1 * HY4_ENGRAM_MULTIPLIERS[ei][1];
        const int64_t p2 = c2 * HY4_ENGRAM_MULTIPLIERS[ei][2];
        const int64_t r2 = p0 ^ p1;
        const int64_t r3 = r2 ^ p2;
        for (int h = 0; h < 8; ++h) {
            dst[h] = (r2 % HY4_ENGRAM_PRIMES[ei][h]) + engram_offsets_[ei][h];
        }
        for (int h = 8; h < 16; ++h) {
            dst[h] = (r3 % HY4_ENGRAM_PRIMES[ei][h]) + engram_offsets_[ei][h];
        }
    }

    void gather_engram_rows_range(int ei, int t_begin, int t_end) {
        const auto* tbl = reinterpret_cast<const uint16_t*>(weights_.engram[ei].host_table);
        const int64_t max_rows = weights_.engram[ei].table_rows;
        uint16_t* dst_base = reinterpret_cast<uint16_t*>(h_eng_rows_[ei]);
        const int64_t* hashes = h_eng_hashes_[ei];
        for (int t = t_begin; t < t_end; ++t) {
            for (int h = 0; h < HY4_ENGRAM_HEADS; ++h) {
                const int64_t idx = hashes[static_cast<size_t>(t) * HY4_ENGRAM_HEADS + h];
                uint16_t* dst = dst_base + (static_cast<size_t>(t) * HY4_ENGRAM_HEADS + h) * HY4_ENGRAM_HEAD_DIM;
                if (idx >= 0 && idx < max_rows) {
                    std::memcpy(dst, tbl + static_cast<size_t>(idx) * HY4_ENGRAM_HEAD_DIM, HY4_ENGRAM_HEAD_DIM * 2);
                } else {
                    std::memset(dst, 0, HY4_ENGRAM_HEAD_DIM * 2);
                }
            }
        }
    }

    void gather_prefill_emb_and_engram(
        const int32_t* token_ids, int T, int state_slot,
        const uint16_t* vis_embeds = nullptr, int vis_rem = 0, int* out_vis_used = nullptr, int out_off = 0
    ) {
        const auto* emb_tbl = reinterpret_cast<const uint16_t*>(weights_.host_embed_tokens);
        uint16_t* emb_dst   = reinterpret_cast<uint16_t*>(h_emb_stage_) + out_off * HY4_HIDDEN;
        const EngramHist prev = engram_hist_[state_slot];

        // Precompute per-token visual embed index (so parallel workers copy directly into h_emb_stage_ with 0 GPU overhead!)
        std::vector<int32_t> vis_idx;
        int vis_used = 0;
        if (vis_embeds != nullptr && vis_rem > 0) {
            vis_idx.assign(T, -1);
            for (int t = 0; t < T; ++t) {
                if ((token_ids[t] == HY4_IMAGE_PAD_ID || token_ids[t] == HY4_VIDEO_PAD_ID) && vis_used < vis_rem) {
                    vis_idx[t] = vis_used++;
                }
            }
        }
        if (out_vis_used) *out_vis_used = vis_used;

        auto work_range = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                int32_t id = token_ids[t];
                if (!vis_idx.empty() && vis_idx[t] >= 0) {
                    std::memcpy(emb_dst + static_cast<size_t>(t) * HY4_HIDDEN,
                                vis_embeds + static_cast<size_t>(vis_idx[t]) * HY4_HIDDEN,
                                HY4_HIDDEN * 2);
                } else {
                    int32_t safe_id = (id >= 0 && id < HY4_VOCAB) ? id : 0;
                    std::memcpy(emb_dst + static_cast<size_t>(t) * HY4_HIDDEN,
                                emb_tbl + static_cast<size_t>(safe_id) * HY4_HIDDEN,
                                HY4_HIDDEN * 2);
                }
                int32_t t1_id = (t >= 1) ? token_ids[t - 1] : prev.last2[0];
                int32_t t2_id = (t >= 2) ? token_ids[t - 2] : ((t == 1) ? prev.last2[0] : prev.last2[1]);
                for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
                    compute_token_engram_hashes(id, t1_id, t2_id, t + out_off, ei);
                }
            }
            for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
                gather_engram_rows_range(ei, t0 + out_off, t1 + out_off);
            }
        };

        if (T >= 256) {
            const int n_threads = std::min(8, (T + 127) / 128);
            std::vector<std::thread> threads;
            threads.reserve(n_threads);
            for (int th = 0; th < n_threads; ++th) {
                int t0 = (T * th) / n_threads;
                int t1 = (T * (th + 1)) / n_threads;
                threads.emplace_back(work_range, t0, t1);
            }
            for (auto& th : threads) th.join();
        } else {
            work_range(0, T);
        }

        EngramHist nh = prev;
        if (T >= 2) {
            nh.last2[0] = token_ids[T - 1];
            nh.last2[1] = token_ids[T - 2];
        } else if (T == 1) {
            nh.last2[1] = prev.last2[0];
            nh.last2[0] = token_ids[0];
        }
        nh.len += T;
        engram_hist_[state_slot] = nh;
    }

    void enqueue_engram_h2d(int ei, int T, cudaStream_t copy_s) {
        const int slot = ei & 1;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            d_eng_rows_[slot], h_eng_rows_[ei],
            static_cast<size_t>(T) * HY4_ENGRAM_HEADS * HY4_ENGRAM_HEAD_DIM * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice, copy_s
        ));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            d_eng_hashes_[slot], h_eng_hashes_[ei],
            static_cast<size_t>(T) * HY4_ENGRAM_HEADS * sizeof(int64_t),
            cudaMemcpyHostToDevice, copy_s
        ));
        MAGNON_CUDA_CHECK(cudaEventRecord(eng_ready_evt_[ei], copy_s));
    }

    // Prefill double-buffered overlapped Engram stage
    void run_engram_stage_prefill(EngineContext& ctx, int ei, int T,
                                  std::span<const PrefillSegment> segments, cudaStream_t s, cudaStream_t copy_s) {
        const int slot = ei & 1;
        const auto& ew = weights_.engram[ei];
        MAGNON_CUDA_CHECK(cudaStreamWaitEvent(s, eng_ready_evt_[ei], 0));
        hy4_engram_lookup_norm_sm120(
            d_eng_rows_[slot], d_eng_hashes_[slot],
            reinterpret_cast<const __nv_bfloat16*>(ew.lookup_gamma), d_eng_normed_, T, s
        );
        for (const auto [i, t, rows] : segments) {
            hy4_bf16_linear_sm120(
                ctx.streams, d_eng_normed_ + t * HY4_ENGRAM_CONCAT_DIM,
                reinterpret_cast<const __nv_bfloat16*>(ew.kv_proj_w),
                reinterpret_cast<const __nv_bfloat16*>(ew.kv_proj_b),
                d_eng_kv_ + t * 5 * HY4_HIDDEN, rows, 5 * HY4_HIDDEN, HY4_ENGRAM_CONCAT_DIM, false, s
            );
        }
        hy4_engram_combine_sm120(
            d_eng_kv_, d_eng_hashes_[slot],
            reinterpret_cast<const __nv_bfloat16*>(ew.norm_key),
            reinterpret_cast<const __nv_bfloat16*>(ew.norm_query),
            reinterpret_cast<const __nv_bfloat16*>(ew.pre_gamma),
            reinterpret_cast<const __nv_bfloat16*>(ew.hc_scales),
            d_res4_, T, s
        );
        MAGNON_CUDA_CHECK(cudaEventRecord(eng_consumed_evt_[ei], s));
        if (ei + 2 < HY4_NUM_ENGRAM_LAYERS) {
            MAGNON_CUDA_CHECK(cudaStreamWaitEvent(copy_s, eng_consumed_evt_[ei], 0));
            enqueue_engram_h2d(ei + 2, T, copy_s);
        }
    }

    // Graph-safe static Engram stage (reads pre-uploaded d_eng_static_rows_[ei], 0 events!)
    void run_engram_stage_static(EngineContext& ctx, int ei, int T, cudaStream_t s) {
        const auto& ew = weights_.engram[ei];
        hy4_engram_lookup_norm_sm120(
            d_eng_static_rows_[ei], d_eng_static_hashes_[ei],
            reinterpret_cast<const __nv_bfloat16*>(ew.lookup_gamma), d_eng_normed_, T, s
        );
        hy4_bf16_linear_sm120(
            ctx.streams, d_eng_normed_,
            reinterpret_cast<const __nv_bfloat16*>(ew.kv_proj_w),
            reinterpret_cast<const __nv_bfloat16*>(ew.kv_proj_b),
            d_eng_kv_, T, 5 * HY4_HIDDEN, HY4_ENGRAM_CONCAT_DIM, false, s
        );
        hy4_engram_combine_sm120(
            d_eng_kv_, d_eng_static_hashes_[ei],
            reinterpret_cast<const __nv_bfloat16*>(ew.norm_key),
            reinterpret_cast<const __nv_bfloat16*>(ew.norm_query),
            reinterpret_cast<const __nv_bfloat16*>(ew.pre_gamma),
            reinterpret_cast<const __nv_bfloat16*>(ew.hc_scales),
            d_res4_, T, s
        );
    }

    const __nv_bfloat16* run_mlp_stage(EngineContext& ctx, int l, const Hy4LayerWeights& lw, int T, cudaStream_t s) {
        if (l == 0) {
            hy4_bf16_linear_sm120(
                ctx.streams, d_x_, reinterpret_cast<const __nv_bfloat16*>(lw.l0_gu_w),
                nullptr, d_l0_gu_, T, 2 * HY4_DENSE_INTER, HY4_HIDDEN, false, s
            );
            hy4_silu_mul_sm120(d_l0_gu_, d_l0_act_, T, HY4_DENSE_INTER, 0.0f, s);
            hy4_bf16_linear_sm120(
                ctx.streams, d_l0_act_, reinterpret_cast<const __nv_bfloat16*>(lw.l0_down_w),
                nullptr, d_sub_out_, T, HY4_HIDDEN, HY4_DENSE_INTER, false, s
            );
            return reinterpret_cast<const __nv_bfloat16*>(lw.l0_post_fc2);
        } else {
            const auto& m = lw.moe;
            if (T == 1 && !force_w4a16_) {
                // Wave C1 Mega-Fusion: Horizontal 3-in-1 (lat_down + shared_gu + router + zero routed_f32)
                // + 16-CTA parallel TopK-Quant + NVFP4 W13/W2 + f32in lat_up + fused SiLU-Linear-Add shared_down!
                // Drops from 9 launches -> 6 launches/layer (-123 launches/step), 0 threadfence, 0 serial quant!
                hy4_moe_dx_3in1_m1_sm120(
                    d_x_, m.lat_down, m.shared_gu, reinterpret_cast<const __nv_bfloat16*>(m.gate_w),
                    d_x_lat_, d_sh_gu_, moe_sc_.router_logits, moe_sc_.routed_f32, s
                );
                hy4_latent_moe_routed_m1_prerouted_sm120(d_x_lat_, m, moe_sc_, s);
                hy4_mxfp8_linear_f32in_m1_sm120(moe_sc_.routed_f32, m.lat_up, d_sub_out_, s);
                hy4_mxfp8_silu_linear_add_m1_sm120(d_sh_gu_, m.shared_down, d_sub_out_, s);
                return reinterpret_cast<const __nv_bfloat16*>(m.combine_ln);
            }
            hy4_mxfp8_linear_sm120(ctx.streams, d_x_, m.lat_down, d_x_lat_, nullptr, T, moe_mxfp8_sc_, s);
            if (T > 128) {
                // Wave B5: Reuse d_x_ MXFP8 quantization from lat_down directly for shared_gu (0 redundant quant!)
                hy4_mxfp8_linear_prequant_sm120(ctx.streams, m.shared_gu, d_sh_gu_, T, moe_mxfp8_sc_, s);
            }
            hy4_latent_moe_routed_sm120(ctx.streams, d_x_, d_x_lat_, m, d_routed_lat_, T, force_w4a16_, moe_sc_, s);
            hy4_mxfp8_linear_sm120(ctx.streams, d_routed_lat_, m.lat_up, d_sub_out_, nullptr, T, moe_mxfp8_sc_, s);

            if (T <= 128) {
                hy4_mxfp8_linear_sm120(ctx.streams, d_x_, m.shared_gu, d_sh_gu_, nullptr, T, moe_mxfp8_sc_, s);
            }
            if (T > 16) {
                hy4_mxfp8_silu_mul_linear_sm120(ctx.streams, d_sh_gu_, m.shared_down, d_sh_out_, T, moe_mxfp8_sc_, s);
            } else {
                hy4_silu_mul_sm120(d_sh_gu_, d_sh_act_, T, HY4_LATENT_DIM, 0.0f, s);
                hy4_mxfp8_linear_sm120(ctx.streams, d_sh_act_, m.shared_down, d_sh_out_, nullptr, T, moe_mxfp8_sc_, s);
            }

            hy4_add_inplace_sm120(d_sub_out_, d_sh_out_, static_cast<int64_t>(T) * HY4_HIDDEN, s);
            return reinterpret_cast<const __nv_bfloat16*>(m.combine_ln);
        }
    }

    // cuBLASLt plans and activation quantization depend on M. Project at
    // each original M and combine only the independent expert assignments.
    const __nv_bfloat16* grouped_mlp(EngineContext& ctx, const Hy4LayerWeights& lw, int l, int T,
                                     std::span<const PrefillSegment> segments, cudaStream_t s) {
        const auto& m = lw.moe;
        for (const auto [i, t, rows] : segments) {
            auto* x = d_x_ + t * HY4_HIDDEN;
            if (l == 0) {
                hy4_bf16_linear_sm120(ctx.streams, x, reinterpret_cast<const __nv_bfloat16*>(lw.l0_gu_w),
                    nullptr, d_l0_gu_, rows, 2 * HY4_DENSE_INTER, HY4_HIDDEN, false, s);
                hy4_silu_mul_sm120(d_l0_gu_, d_l0_act_, rows, HY4_DENSE_INTER, 0.0f, s);
                hy4_bf16_linear_sm120(ctx.streams, d_l0_act_, reinterpret_cast<const __nv_bfloat16*>(lw.l0_down_w),
                    nullptr, d_sub_out_ + t * HY4_HIDDEN, rows, HY4_HIDDEN, HY4_DENSE_INTER, false, s);
            } else {
                hy4_mxfp8_linear_sm120(ctx.streams, x, m.lat_down, d_x_lat_ + t * HY4_LATENT_DIM,
                    nullptr, rows, moe_mxfp8_sc_, s);
                if (rows > 128) {
                    hy4_mxfp8_linear_prequant_sm120(ctx.streams, m.shared_gu,
                        d_sh_gu_ + t * 2 * HY4_LATENT_DIM, rows, moe_mxfp8_sc_, s);
                }
                hy4_bf16_linear_sm120(ctx.streams, x, reinterpret_cast<const __nv_bfloat16*>(m.gate_w),
                    nullptr, moe_sc_.router_logits + t * HY4_NUM_EXPERTS, rows, HY4_NUM_EXPERTS, HY4_HIDDEN, false, s);
            }
        }
        if (l == 0) return reinterpret_cast<const __nv_bfloat16*>(lw.l0_post_fc2);
        hy4_latent_moe_routed_sm120(ctx.streams, d_x_, d_x_lat_, m, d_routed_lat_, T,
                                    false, moe_sc_, s, /*router_ready=*/true);
        for (const auto [i, t, rows] : segments) {
            auto* out = d_sub_out_ + t * HY4_HIDDEN;
            auto* gu = d_sh_gu_ + t * 2 * HY4_LATENT_DIM;
            hy4_mxfp8_linear_sm120(ctx.streams, d_routed_lat_ + t * HY4_LATENT_DIM, m.lat_up,
                out, nullptr, rows, moe_mxfp8_sc_, s);
            if (rows <= 128) {
                hy4_mxfp8_linear_sm120(ctx.streams, d_x_ + t * HY4_HIDDEN, m.shared_gu,
                    gu, nullptr, rows, moe_mxfp8_sc_, s);
            }
            hy4_mxfp8_silu_mul_linear_sm120(ctx.streams, gu, m.shared_down,
                d_sh_out_, rows, moe_mxfp8_sc_, s);
            hy4_add_inplace_sm120(out, d_sh_out_, rows * HY4_HIDDEN, s);
        }
        return reinterpret_cast<const __nv_bfloat16*>(m.combine_ln);
    }

    void run_mla_prefill(
        EngineContext& ctx, int l, const Hy4LayerWeights& lw,
        int T, int past_len, int req_slot, int state_slot, bool capture_dfly, cudaStream_t s,
        const int32_t* chunk_pos3d = nullptr, int row_offset = 0
    ) {
        const auto* x = d_x_ + row_offset * HY4_HIDDEN;
        auto* out = d_sub_out_ + row_offset * HY4_HIDDEN;
        const auto* kv_slots = d_kv_slots_ + row_offset;
        const auto* pos = d_pos_ + row_offset;
        const auto* row_slots = d_row_req_slots_ + row_offset;
        const int H = lw.num_heads;
        const int end_len = past_len + T;

        hy4_bf16_linear_sm120(
            ctx.streams, x, reinterpret_cast<const __nv_bfloat16*>(lw.qkv_a_w),
            nullptr, d_qkv_a_, T, 1600, HY4_HIDDEN, false, s
        );
        hy4_mla_qka_rmsnorm_sm120(
            d_qkv_a_,
            reinterpret_cast<const __nv_bfloat16*>(lw.q_a_ln),
            reinterpret_cast<const __nv_bfloat16*>(lw.kv_a_ln),
            d_q_lora_, d_kv_lora_, T, HY4_RMS_EPS, s
        );
        hy4_mxfp8_linear_sm120(ctx.streams, d_q_lora_, lw.q_b, d_q_full_, nullptr, T, attn_mxfp8_sc_, s);

        if (lw.is_swa) {
            const int prev_n = std::min(past_len, HY4_SWA_WINDOW - 1);
            __nv_bfloat16* ring = swa_kv_rings_[lw.swa_idx];
            if (T >= 16) {
                // Opt-P1: Unabsorbed SWA-512 FlashAttention-2/3 (1.51x fewer FLOPs, 0 extra VRAM!)
                // Park lin_swa_kv (<=5.3 MB) in d_q_abs_ (33.5 MB) and kv_up (<=264.2 MB) in d_idx_scores_ (268.4 MB)!
                __nv_bfloat16* lin_kv = d_q_abs_;
                __nv_bfloat16* kv_up  = reinterpret_cast<__nv_bfloat16*>(d_idx_scores_);
                hy4_swa_ring_unpack_sm120(ring, lin_kv, state_slot, past_len, s);
                hy4_mla_rope_kv_write_sm120(
                    d_q_full_, d_kv_lora_, d_qkv_a_ + 1536, 1600,
                    pos, HY4_SWA_ROPE_THETA, T, H, true,
                    nullptr, nullptr, lin_kv + static_cast<size_t>(prev_n) * HY4_KV_CACHED_DIM,
                    nullptr, nullptr, s, chunk_pos3d, T
                );
                hy4_swa_unabsorbed_prefill_sm120(
                    ctx.streams, d_q_full_,
                    reinterpret_cast<const __nv_bfloat16*>(lw.kv_b_w), lw.sink,
                    lin_kv, kv_up, d_attn_out_, T, prev_n, s
                );
                hy4_swa_ring_commit_sm120(lin_kv, ring, state_slot, past_len, T, s);
            } else {
                hy4_swa_ring_unpack_sm120(ring, d_swa_lin_kv_, state_slot, past_len, s);
                hy4_mla_rope_kv_write_sm120(
                    d_q_full_, d_kv_lora_, d_qkv_a_ + 1536, 1600,
                    pos, HY4_SWA_ROPE_THETA, T, H, true,
                    nullptr, nullptr, d_swa_lin_kv_ + static_cast<size_t>(prev_n) * HY4_KV_CACHED_DIM,
                    nullptr, nullptr, s, chunk_pos3d, T
                );
                for (int t0 = 0; t0 < T; t0 += HY4_ATTN_TILE) {
                    int m = std::min(HY4_ATTN_TILE, T - t0);
                    hy4_mla_prefill_tile_sm120(
                        ctx.streams,
                        d_q_full_ + static_cast<size_t>(t0) * H * 256,
                        reinterpret_cast<const __nv_bfloat16*>(lw.kv_b_w), lw.sink,
                        d_q_abs_, d_attn_lat_,
                        d_attn_out_ + static_cast<size_t>(t0) * H * 256,
                        m, past_len + t0 + m, H, true,
                        nullptr, nullptr, nullptr,
                        d_swa_lin_kv_, prev_n + t0, d_tmp_pos_, mla_sk_, s
                    );
                }
                hy4_swa_ring_commit_sm120(d_swa_lin_kv_, ring, state_slot, past_len, T, s);
            }
        } else {
            const int di = lw.dsa_idx;
            const int df_i = hy4_dfly_target_slot(l);
            const int32_t* pt_row = d_page_table_ + static_cast<int64_t>(req_slot) * max_pages_per_req_;
            // Keep scoring, projections and head tiling identical to full_gpu.
            // Only the KV consumer needs to adapt to available staging space.
            const int attn_tile = (end_len > 524288) ? 512 : HY4_ATTN_TILE;

            if (!is_tiered_) {
                hy4_mla_rope_kv_write_sm120(
                    d_q_full_, d_kv_lora_, d_qkv_a_ + 1536, 1600,
                    pos, HY4_DSA_ROPE_THETA, T, H, false,
                    dsa_kv_pool_[di], kv_slots, nullptr, nullptr, nullptr, s, chunk_pos3d, T
                );
            } else {
                // Tiered Prefill: write T new rotated KV tokens into linear scratch (d_idx_scores_, 0 extra VRAM!),
                // then commit completed 4-tok groups to GPU Hot Pool + Host L2 (and save open tail to TAIL_BASE)!
                __nv_bfloat16* d_new_kv = reinterpret_cast<__nv_bfloat16*>(d_idx_scores_);
                hy4_mla_rope_kv_write_sm120(
                    d_q_full_, d_kv_lora_, d_qkv_a_ + 1536, 1600,
                    pos, HY4_DSA_ROPE_THETA, T, H, true,
                    nullptr, nullptr, d_new_kv, nullptr, nullptr, s, chunk_pos3d, T
                );
                const bool is_uva  = is_uva_arch(kv_arch_);
                const bool is_comp = is_comp_arch(kv_arch_);
                const int first_grp = past_len >> 2;
                const int end_grp   = end_len >> 2;
                const int num_grps  = end_grp - first_grp;
                hy4_tiered_commit_prefill_groups_sm120(
                    tiered_layers_[di], tiered_sc_, d_new_kv, T, past_len, req_slot, state_slot, pt_row,
                    is_uva, is_comp, is_uva ? nullptr : tiered_sc_.d_dma_bounce, static_cast<int>(evict_policy_), s
                );
                if (!is_uva && num_grps > 0) {
                    const size_t rec_stride = is_comp ? EXP4_DMA_RAW_STRIDE : HY4_GRP_RAW_BYTES;
                    const size_t d2h_bytes  = static_cast<size_t>(num_grps) * rec_stride;
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_dma_bounce, tiered_sc_.d_dma_bounce, d2h_bytes, cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    const auto& pt_host = page_table_mirror_[req_slot];
                    for (int gi = 0; gi < num_grps; ++gi) {
                        int grp = first_grp + gi;
                        int pg  = pt_host[grp >> 2];
                        int host_gid = (pg << 2) + (grp & 3);
                        dma_store_group_host(di, host_gid, tiered_sc_.h_dma_bounce + static_cast<size_t>(gi) * rec_stride);
                    }
                }
            }

            hy4_bf16_linear_sm120(
                ctx.streams, x, reinterpret_cast<const __nv_bfloat16*>(lw.indexer.khw_proj),
                nullptr, d_idx_khw_, T, 144, HY4_HIDDEN, false, s
            );
            hy4_indexpool_update_prefill_sm120(
                d_idx_khw_, lw.indexer, T, past_len, state_slot, pt_row,
                dsa_raw_tail_[di], dsa_idx_k_[di], dsa_idx_s_[di], HY4_RMS_EPS, s,
                chunk_pos3d, T, chunk_pos3d ? (d_tail_pos3d_ + state_slot * 3) : nullptr
            );
            const bool need_scoring = (end_len / 4) > 511;
            if (need_scoring) {
                hy4_bf16_linear_sm120(
                    ctx.streams, d_q_lora_, reinterpret_cast<const __nv_bfloat16*>(lw.indexer.q_proj),
                    nullptr, d_idx_q_raw_, T, HY4_IDX_HEADS * HY4_IDX_DIM, HY4_Q_LORA, false, s
                );
            }
            for (int t0 = 0; t0 < T; t0 += attn_tile) {
                int m = std::min(attn_tile, T - t0);
                hy4_indexpool_select_sm120(
                    need_scoring ? (d_idx_q_raw_ + static_cast<size_t>(t0) * HY4_IDX_HEADS * HY4_IDX_DIM) : nullptr,
                    d_idx_khw_ + static_cast<size_t>(t0) * 144,
                    pos + t0, row_slots, d_page_table_, max_pages_per_req_,
                    dsa_idx_k_[di], dsa_idx_s_[di],
                    d_idx_q_fp8_, d_idx_w_f32_, d_idx_scores_,
                    d_topk_slots_, d_topk_lens_, m, past_len + t0 + m, s,
                    /*same_req_slot=*/true,
                    chunk_pos3d ? (chunk_pos3d + t0) : nullptr, T, nullptr, nullptr, ordered_dsa_,
                    /*output_logical_pos=*/is_tiered_
                );
                if (capture_dfly && df_i >= 0 && t0 + m == T) {
                    hy4_copy_prefill_dfly_topk_sm120(
                        d_topk_slots_ + static_cast<size_t>(m - 1) * HY4_DSA_TOPK,
                        d_topk_lens_ + (m - 1),
                        d_dfly_target_topk_ + (static_cast<size_t>(df_i) * max_state_slots_ + state_slot) * HY4_DSA_TOPK,
                        d_dfly_target_tlen_ + static_cast<size_t>(df_i) * max_state_slots_ + state_slot,
                        s
                    );
                }
                const int limit = prefill_resolve_rows(di, pt_row, end_len, m, s);
                for (int base = 0; base < m; base += limit) {
                    const int rows = std::min(limit, m - base);
                    if (is_tiered_) {
                        resolve_tiered_dsa_layer(
                            di, d_topk_slots_ + base * HY4_DSA_TOPK, d_topk_lens_ + base,
                            row_slots + base, nullptr, state_slot, nullptr, end_len,
                            d_phys_topk_slots_, rows, 1, 0, !prefill_chunk_union_, s
                        );
                    }
                    hy4_mla_prefill_tile_sm120(
                        ctx.streams, d_q_full_ + static_cast<size_t>(t0) * H * 256,
                        reinterpret_cast<const __nv_bfloat16*>(lw.kv_b_w), lw.sink,
                        d_q_abs_, d_attn_lat_, d_attn_out_ + static_cast<size_t>(t0) * H * 256,
                        m, past_len + t0 + m, H, false, dsa_kv_pool_[di],
                        is_tiered_ ? d_phys_topk_slots_ : d_topk_slots_, d_topk_lens_ + base,
                        nullptr, 0, nullptr, mla_sk_, s, base, rows
                    );
                    if (is_tiered_) hy4_tiered_clear_overflow_dir_sm120(tiered_layers_[di], tiered_sc_, s);
                }
            }
        }

        if (T > 16) {
            // Opt-P5: Fused SigmoidMul -> MXFP8 Quant -> o_proj (saves 9.65 GB/chunk BF16 round-trip!)
            hy4_mxfp8_linear_sm120(ctx.streams, x, lw.linear_gate, d_gate_tmp_, nullptr, T, attn_mxfp8_sc_, s);
            hy4_mxfp8_sigmoid_mul_linear_sm120(ctx.streams, d_attn_out_, d_gate_tmp_, lw.o_proj, out, T, attn_mxfp8_sc_, s);
        } else {
            hy4_mxfp8_linear_sm120(ctx.streams, x, lw.linear_gate, d_gate_tmp_, d_attn_out_, T, attn_mxfp8_sc_, s);
            hy4_mxfp8_linear_sm120(ctx.streams, d_attn_out_, lw.o_proj, out, nullptr, T, attn_mxfp8_sc_, s);
        }
    }

    void run_mla_decode_w1(
        EngineContext& ctx, const Hy4LayerWeights& lw,
        int B, int graph_seq_len, bool any_w1_group_completes, cudaStream_t s
    ) {
        const int H = lw.num_heads;
        hy4_bf16_linear_sm120(
            ctx.streams, d_x_, reinterpret_cast<const __nv_bfloat16*>(lw.qkv_a_w),
            nullptr, d_qkv_a_, B, 1600, HY4_HIDDEN, false, s
        );
        hy4_mla_qka_rmsnorm_sm120(
            d_qkv_a_,
            reinterpret_cast<const __nv_bfloat16*>(lw.q_a_ln),
            reinterpret_cast<const __nv_bfloat16*>(lw.kv_a_ln),
            d_q_lora_, d_kv_lora_, B, HY4_RMS_EPS, s
        );
        hy4_mxfp8_linear_sm120(ctx.streams, d_q_lora_, lw.q_b, d_q_full_, nullptr, B, attn_mxfp8_sc_, s);

        if (lw.is_swa) {
            __nv_bfloat16* ring = swa_kv_rings_[lw.swa_idx];
            hy4_mla_rope_kv_write_sm120(
                d_q_full_, d_kv_lora_, d_qkv_a_ + 1536, 1600,
                d_pos_, HY4_SWA_ROPE_THETA, B, H, true,
                nullptr, nullptr, ring, d_state_slots_, nullptr, s,
                nullptr, 0, d_mrope_deltas_, d_state_slots_
            );
            hy4_mla_decode_absorbed_sm120(
                ctx.streams, d_q_full_, reinterpret_cast<const __nv_bfloat16*>(lw.kv_b_w), lw.sink,
                d_q_abs_, d_attn_lat_, d_attn_out_, B, H, graph_seq_len, true,
                nullptr, nullptr, nullptr, 0,
                ring, d_pos_, d_state_slots_, mla_sk_, s
            );
        } else {
            const int di = lw.dsa_idx;
            hy4_mla_rope_kv_write_sm120(
                d_q_full_, d_kv_lora_, d_qkv_a_ + 1536, 1600,
                d_pos_, HY4_DSA_ROPE_THETA, B, H, false,
                is_tiered_ ? tiered_layers_[di].dsa_kv_slab : dsa_kv_pool_[di], d_kv_slots_, nullptr, nullptr, nullptr, s,
                nullptr, 0, d_mrope_deltas_, d_state_slots_
            );
            if (is_tiered_) {
                const bool is_uva  = is_uva_arch(kv_arch_);
                const bool is_comp = is_comp_arch(kv_arch_);
                // W=1 can evict a victim while committing the completed group.
                // Wait for prefetch before the first directory mutation.
                if (kv_prefetch_ && di >= 2) {
                    MAGNON_CUDA_CHECK(cudaStreamWaitEvent(s, prefetch_done_evt_[di], 0));
                }
                hy4_tiered_commit_decode_w1_sm120(
                    tiered_layers_[di], tiered_sc_, d_past_lens_, d_req_slots_, d_state_slots_,
                    d_page_table_, max_pages_per_req_, B, is_uva, is_comp,
                    is_uva ? nullptr : tiered_sc_.d_dma_bounce,
                    is_uva ? nullptr : d_ver_dma_gids_,
                    static_cast<int>(evict_policy_), s
                );
                if (!is_uva && any_w1_group_completes) {
                    const size_t rec_stride = is_comp ? EXP4_DMA_RAW_STRIDE : HY4_GRP_RAW_BYTES;
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_dma_bounce, tiered_sc_.d_dma_bounce, static_cast<size_t>(B) * rec_stride, cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_ver_dma_gids_, d_ver_dma_gids_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    for (int b = 0; b < B; ++b) {
                        if (h_ver_dma_gids_[b] >= 0) {
                            dma_store_group_host(di, h_ver_dma_gids_[b], tiered_sc_.h_dma_bounce + static_cast<size_t>(b) * rec_stride);
                        }
                    }
                }
            }
            hy4_bf16_linear_sm120(
                ctx.streams, d_x_, reinterpret_cast<const __nv_bfloat16*>(lw.indexer.khw_proj),
                nullptr, d_idx_khw_, B, 144, HY4_HIDDEN, false, s
            );
            hy4_indexpool_update_decode_sm120(
                d_idx_khw_, lw.indexer, B, 1, d_past_lens_, d_req_slots_, d_state_slots_,
                d_page_table_, max_pages_per_req_, dsa_raw_tail_[di], dsa_idx_k_[di], dsa_idx_s_[di],
                HY4_RMS_EPS, s, d_mrope_deltas_, d_tail_pos3d_
            );
            const bool need_scoring = (graph_seq_len / 4) > 511;
            if (need_scoring) {
                hy4_bf16_linear_sm120(
                    ctx.streams, d_q_lora_, reinterpret_cast<const __nv_bfloat16*>(lw.indexer.q_proj),
                    nullptr, d_idx_q_raw_, B, HY4_IDX_HEADS * HY4_IDX_DIM, HY4_Q_LORA, false, s
                );
            }
            hy4_indexpool_select_sm120(
                need_scoring ? d_idx_q_raw_ : nullptr, d_idx_khw_,
                d_pos_, d_row_req_slots_, d_page_table_, max_pages_per_req_,
                dsa_idx_k_[di], dsa_idx_s_[di],
                d_idx_q_fp8_, d_idx_w_f32_, d_idx_scores_,
                d_topk_slots_, d_topk_lens_, B, graph_seq_len, s,
                false, nullptr, 0, d_mrope_deltas_, d_state_slots_, ordered_dsa_,
                /*output_logical_pos=*/is_tiered_
            );
            const int32_t* attn_slots = d_topk_slots_;
            if (is_tiered_) {
                resolve_tiered_dsa_layer(
                    di, d_topk_slots_, d_topk_lens_, d_row_req_slots_, d_state_slots_, 0,
                    d_row_comm_lens_, 0, d_phys_topk_slots_, B, B, 0, /*is_prefill=*/false, s
                );
                attn_slots = d_phys_topk_slots_;
                if (kv_prefetch_) {
                    hy4_tiered_record_topk_history_sm120(
                        tiered_sc_, di, d_topk_slots_, d_topk_lens_, HY4_DSA_TOPK,
                        d_page_table_, max_pages_per_req_, d_req_slots_, d_past_lens_, B, 1, s
                    );
                    if (di >= 1 && di < HY4_NUM_DSA_LAYERS - 1) {
                        cudaStream_t pref_s = ctx.streams.h2d_copy[1];
                        MAGNON_CUDA_CHECK(cudaEventRecord(prefetch_start_evt_[di], s));
                        MAGNON_CUDA_CHECK(cudaStreamWaitEvent(pref_s, prefetch_start_evt_[di], 0));
                        hy4_tiered_prefetch_next_layer_uva_sm120(
                            tiered_layers_[di + 1], tiered_sc_, di + 1, d_req_slots_, B, 128, is_comp_arch(kv_arch_), pref_s
                        );
                        MAGNON_CUDA_CHECK(cudaEventRecord(prefetch_done_evt_[di + 1], pref_s));
                    }
                }
            }
            hy4_mla_decode_absorbed_sm120(
                ctx.streams, d_q_full_, reinterpret_cast<const __nv_bfloat16*>(lw.kv_b_w), lw.sink,
                d_q_abs_, d_attn_lat_, d_attn_out_, B, H, graph_seq_len, false,
                is_tiered_ ? tiered_layers_[di].dsa_kv_slab : dsa_kv_pool_[di], attn_slots, d_topk_lens_, HY4_DSA_TOPK,
                nullptr, nullptr, nullptr, mla_sk_, s
            );
            if (is_tiered_) {
                hy4_tiered_clear_overflow_dir_sm120(tiered_layers_[di], tiered_sc_, s);
            }
        }

        hy4_mxfp8_linear_sm120(ctx.streams, d_x_, lw.linear_gate, d_gate_tmp_, d_attn_out_, B, attn_mxfp8_sc_, s);
        hy4_mxfp8_linear_sm120(ctx.streams, d_attn_out_, lw.o_proj, d_sub_out_, nullptr, B, attn_mxfp8_sc_, s);
    }

    // Verify-safe W=8 MLA Attention (zero ring overwrite on SWA + exact IndexPool snapshot & DFly topk capture!)
    void run_mla_verify_w8(
        EngineContext& ctx, int l, const Hy4LayerWeights& lw,
        int B, int graph_seq_len, cudaStream_t s
    ) {
        const int R = B * HY4_DFLY_VERIFY_WIDTH; // B * 8
        const int H = lw.num_heads;

        hy4_bf16_linear_sm120(
            ctx.streams, d_x_, reinterpret_cast<const __nv_bfloat16*>(lw.qkv_a_w),
            nullptr, d_qkv_a_, R, 1600, HY4_HIDDEN, false, s
        );
        hy4_mla_qka_rmsnorm_sm120(
            d_qkv_a_,
            reinterpret_cast<const __nv_bfloat16*>(lw.q_a_ln),
            reinterpret_cast<const __nv_bfloat16*>(lw.kv_a_ln),
            d_q_lora_, d_kv_lora_, R, HY4_RMS_EPS, s
        );
        hy4_mxfp8_linear_sm120(ctx.streams, d_q_lora_, lw.q_b, d_q_full_, nullptr, R, attn_mxfp8_sc_, s);

        if (lw.is_swa) {
            const int si = lw.swa_idx;
            __nv_bfloat16* vkv = d_swa_verify_kv_ + static_cast<size_t>(si) * B * 8 * HY4_KV_CACHED_DIM;
            // Write W=8 rotated KV into temporary d_swa_verify_kv_ (leaves swa_kv_rings_[si] UNTOUCHED!)
            hy4_mla_rope_kv_write_sm120(
                d_q_full_, d_kv_lora_, d_qkv_a_ + 1536, 1600,
                d_pos_, HY4_SWA_ROPE_THETA, R, H, true,
                nullptr, nullptr, vkv, nullptr, nullptr, s,
                nullptr, 0, d_mrope_deltas_, d_row_state_slots_
            );
            hy4_mla_swa_verify_sm120(
                ctx.streams, d_q_full_, reinterpret_cast<const __nv_bfloat16*>(lw.kv_b_w), lw.sink,
                d_q_abs_, d_attn_lat_, d_attn_out_, B, HY4_DFLY_VERIFY_WIDTH, graph_seq_len,
                swa_kv_rings_[si], vkv, d_past_lens_, d_state_slots_, mla_sk_, s
            );
        } else {
            const int di   = lw.dsa_idx;
            const int df_i = hy4_dfly_target_slot(l);
            hy4_mla_rope_kv_write_sm120(
                d_q_full_, d_kv_lora_, d_qkv_a_ + 1536, 1600,
                d_pos_, HY4_DSA_ROPE_THETA, R, H, false,
                is_tiered_ ? tiered_layers_[di].dsa_kv_slab : dsa_kv_pool_[di], d_kv_slots_, nullptr, nullptr, nullptr, s,
                nullptr, 0, d_mrope_deltas_, d_row_state_slots_
            );
            // Save khw into d_verify_khw_[di] and snapshot raw_tail_ring for exact post-verify rollback commit!
            __nv_bfloat16* khw_dst = d_verify_khw_ + static_cast<size_t>(di) * max_verify_batch_ * 8 * 144;
            __nv_bfloat16* bak_dst = d_verify_tail_bak_ + static_cast<size_t>(di) * max_verify_batch_ * 4 * 128;
            hy4_indexpool_snapshot_tail_sm120(dsa_raw_tail_[di], bak_dst, d_state_slots_, B, s);
            hy4_bf16_linear_sm120(
                ctx.streams, d_x_, reinterpret_cast<const __nv_bfloat16*>(lw.indexer.khw_proj),
                nullptr, khw_dst, R, 144, HY4_HIDDEN, false, s
            );
            hy4_indexpool_update_decode_sm120(
                khw_dst, lw.indexer, B, HY4_DFLY_VERIFY_WIDTH, d_past_lens_, d_req_slots_, d_state_slots_,
                d_page_table_, max_pages_per_req_, dsa_raw_tail_[di], dsa_idx_k_[di], dsa_idx_s_[di],
                HY4_RMS_EPS, s, d_mrope_deltas_, d_tail_pos3d_
            );
            const bool need_scoring = (graph_seq_len / 4) > 511;
            if (need_scoring) {
                hy4_bf16_linear_sm120(
                    ctx.streams, d_q_lora_, reinterpret_cast<const __nv_bfloat16*>(lw.indexer.q_proj),
                    nullptr, d_idx_q_raw_, R, HY4_IDX_HEADS * HY4_IDX_DIM, HY4_Q_LORA, false, s
                );
            }
            int32_t* tk_out = (df_i >= 0)
                ? (d_verify_topk_ + static_cast<size_t>(df_i) * B * 8 * HY4_DSA_TOPK)
                : d_topk_slots_;
            int32_t* tl_out = (df_i >= 0)
                ? (d_verify_tlen_ + static_cast<size_t>(df_i) * B * 8)
                : d_topk_lens_;
            hy4_indexpool_select_sm120(
                need_scoring ? d_idx_q_raw_ : nullptr, khw_dst,
                d_pos_, d_row_req_slots_, d_page_table_, max_pages_per_req_,
                dsa_idx_k_[di], dsa_idx_s_[di],
                d_idx_q_fp8_, d_idx_w_f32_, d_idx_scores_,
                tk_out, tl_out, R, graph_seq_len, s,
                false, nullptr, 0, d_mrope_deltas_, d_row_state_slots_, ordered_dsa_,
                /*output_logical_pos=*/is_tiered_
            );
            if (is_tiered_ && kv_prefetch_ && di >= 2) {
                MAGNON_CUDA_CHECK(cudaStreamWaitEvent(s, prefetch_done_evt_[di], 0));
            }
            const int limit = is_tiered_ ? tiered_sc_.max_misses / HY4_GROUPS_PER_ROW : R;
            for (int base = 0; base < R; base += limit) {
                const int rows = std::min(limit, R - base);
                if (is_tiered_) {
                    resolve_tiered_dsa_layer(
                        di, tk_out + base * HY4_DSA_TOPK, tl_out + base, d_row_req_slots_ + base,
                        d_row_state_slots_ + base, 0, d_row_comm_lens_ + base, 0, d_phys_topk_slots_,
                        rows, B, HY4_DFLY_VERIFY_WIDTH, false, s, base
                    );
                }
                if (kv_prefetch_ && base == 0) {
                    hy4_tiered_record_topk_history_sm120(
                        tiered_sc_, di, tk_out, tl_out, HY4_DSA_TOPK,
                        d_page_table_, max_pages_per_req_, d_req_slots_, d_past_lens_, B, HY4_DFLY_VERIFY_WIDTH, s
                    );
                    if (di >= 1 && di < HY4_NUM_DSA_LAYERS - 1) {
                        cudaStream_t pref_s = ctx.streams.h2d_copy[1];
                        MAGNON_CUDA_CHECK(cudaEventRecord(prefetch_start_evt_[di], s));
                        MAGNON_CUDA_CHECK(cudaStreamWaitEvent(pref_s, prefetch_start_evt_[di], 0));
                        hy4_tiered_prefetch_next_layer_uva_sm120(
                            tiered_layers_[di + 1], tiered_sc_, di + 1, d_req_slots_, B, 128, is_comp_arch(kv_arch_), pref_s
                        );
                        MAGNON_CUDA_CHECK(cudaEventRecord(prefetch_done_evt_[di + 1], pref_s));
                    }
                }
                hy4_mla_decode_absorbed_sm120(
                    ctx.streams, d_q_full_, reinterpret_cast<const __nv_bfloat16*>(lw.kv_b_w), lw.sink,
                    d_q_abs_, d_attn_lat_, d_attn_out_, R, H, graph_seq_len, false, dsa_kv_pool_[di],
                    is_tiered_ ? d_phys_topk_slots_ : tk_out, tl_out + base, HY4_DSA_TOPK,
                    nullptr, nullptr, nullptr, mla_sk_, s, base, rows
                );
                if (is_tiered_) hy4_tiered_clear_overflow_dir_sm120(tiered_layers_[di], tiered_sc_, s);
            }
        }

        if (R > 128) {
            hy4_mxfp8_linear_sm120(ctx.streams, d_x_, lw.linear_gate, d_gate_tmp_, nullptr, R, attn_mxfp8_sc_, s);
            hy4_mxfp8_sigmoid_mul_linear_sm120(ctx.streams, d_attn_out_, d_gate_tmp_, lw.o_proj, d_sub_out_, R, attn_mxfp8_sc_, s);
        } else {
            hy4_mxfp8_linear_sm120(ctx.streams, d_x_, lw.linear_gate, d_gate_tmp_, d_attn_out_, R, attn_mxfp8_sc_, s);
            hy4_mxfp8_linear_sm120(ctx.streams, d_attn_out_, lw.o_proj, d_sub_out_, nullptr, R, attn_mxfp8_sc_, s);
        }
    }

    void run_prefill_chunk(
        EngineContext& ctx, const int32_t* token_ids, int T, int past_len,
        int req_slot, int state_slot, bool capture_dfly, cudaStream_t s,
        const int32_t* chunk_pos3d = nullptr,
        const uint16_t* vis_embeds = nullptr, int vis_rem = 0, int* out_vis_used = nullptr,
        const MagnonPrefillReq* group = nullptr, int group_size = 1
    ) {
        std::array<PrefillSegment, kHy4MaxGroup> layout;
        const int single_rows = T;
        T = 0;
        for (int i = 0; i < group_size; ++i) {
            const int rows = group ? group[i].num_new_tokens : single_rows;
            layout[i] = {i, T, rows};
            T += rows;
        }
        const std::span<const PrefillSegment> segments(layout.data(), group_size);
        // Attention tiles of one request reuse its first HY4_ATTN_TILE entries.
        std::vector<int32_t> h_rs(group ? T : std::min(T, HY4_ATTN_TILE));
        for (const auto [i, t, rows] : segments) {
            const int rs = group ? group[i].req_slot : req_slot;
            const int ss = group ? group[i].mamba_slot : state_slot;
            const auto* ids = group ? group[i].token_ids : token_ids;
            gather_prefill_emb_and_engram(ids, rows, ss, vis_embeds, vis_rem, out_vis_used, t);
            if (enable_suffix_draft_ && suffix_ws_.hist_buf) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_kv_slots_ + t, ids, rows * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                sm89::suffix_append_prefill_sm89(suffix_ws_, ss, past_len, d_kv_slots_ + t, rows, s);
            }
            const auto* pt = d_page_table_ + static_cast<int64_t>(rs) * max_pages_per_req_;
            hy4_build_kv_slots_prefill_sm120(pt, d_kv_slots_ + t, d_pos_ + t, rows, past_len, s);
            std::fill_n(h_rs.data() + t, std::min(rows, HY4_ATTN_TILE), rs);
        }
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_row_req_slots_, h_rs.data(), h_rs.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            d_x_, h_emb_stage_, static_cast<size_t>(T) * HY4_HIDDEN * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice, s
        ));
        hy4_ihc_expand_sm120(d_x_, d_res4_, T, s);

        cudaStream_t copy_s = ctx.streams.h2d_copy[0];
        enqueue_engram_h2d(0, T, copy_s);
        enqueue_engram_h2d(1, T, copy_s);

        for (int l = 0; l < HY4_NUM_LAYERS; ++l) {
            const auto& lw = weights_.layers[l];
            if (lw.engram_idx >= 0) {
                run_engram_stage_prefill(ctx, lw.engram_idx, T, segments, s, copy_s);
            }
            if (l == 0 || lw.engram_idx >= 0) {
                for (const auto [i, t, rows] : segments) {
                    hy4_ihc_pre_norm_sm120(
                        d_res4_ + t * HY4_HC_FLAT, lw.hc_attn, reinterpret_cast<const __nv_bfloat16*>(lw.in_ln),
                        d_x_ + t * HY4_HIDDEN, d_post_g0_ + t * 4, rows, HY4_RMS_EPS, s
                    );
                }
            }
            for (const auto [i, t, rows] : segments) {
                run_mla_prefill(ctx, l, lw, rows, past_len,
                    group ? group[i].req_slot : req_slot, group ? group[i].mamba_slot : state_slot,
                    capture_dfly, s, chunk_pos3d, t);
            }

            for (const auto [i, t, rows] : segments) {
                hy4_ihc_post_pre_norm_sm120(
                    d_sub_out_ + t * HY4_HIDDEN, reinterpret_cast<const __nv_bfloat16*>(lw.post_proj_ln), d_post_g0_ + t * 4,
                    d_res4_ + t * HY4_HC_FLAT, lw.hc_mlp, reinterpret_cast<const __nv_bfloat16*>(lw.post_attn_ln),
                    d_x_ + t * HY4_HIDDEN, d_post_g1_ + t * 4, rows, HY4_RMS_EPS, s
                );
            }
            const auto* mlp_out_ln = group ? grouped_mlp(ctx, lw, l, T, segments, s) : run_mlp_stage(ctx, l, lw, T, s);

            if (l + 1 < HY4_NUM_LAYERS && weights_.layers[l + 1].engram_idx < 0) {
                const auto& nlw = weights_.layers[l + 1];
                for (const auto [i, t, rows] : segments) {
                    hy4_ihc_post_pre_norm_sm120(
                        d_sub_out_ + t * HY4_HIDDEN, mlp_out_ln, d_post_g1_ + t * 4,
                        d_res4_ + t * HY4_HC_FLAT, nlw.hc_attn, reinterpret_cast<const __nv_bfloat16*>(nlw.in_ln),
                        d_x_ + t * HY4_HIDDEN, d_post_g0_ + t * 4, rows, HY4_RMS_EPS, s
                    );
                }
            } else {
                hy4_ihc_post_sm120(d_sub_out_, mlp_out_ln, d_post_g1_, d_res4_, T, HY4_RMS_EPS, s);
            }
        }
    }

    void free_all() {
        release_hicache();
        free_tiered_kv_storage();
        for (auto& kv : graph_cache_) {
            if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
        }
        graph_cache_.clear();
        if (uva_emb_registered_ && weights_.host_embed_tokens) {
            cudaHostUnregister(const_cast<void*>(weights_.host_embed_tokens));
            uva_emb_registered_ = false;
            d_uva_embed_tokens_ = nullptr;
        }
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto ch = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        cf(d_dfly_sinks_f32_);
        cf(d_swa_rings_ptr_);
        cf(d_dsa_kv_ptrs_);
        cf(d_dsa_ik_ptrs_);
        cf(d_dsa_is_ptrs_);
        cf(d_persist_slab_);
        cf(d_phase_slab_);
        cf(swa_pool_arena_);
        cf(raw_tail_arena_);
        cf(dsa_kv_arena_);
        cf(suffix_ws_.hist_buf);
        cf(suffix_ws_.best_keys);
        cf(suffix_ws_.all_skip_flag);
        cf(suffix_ws_.stats);
        ch(h_emb_stage_);
        ch(h_sample_out_);
        ch(h_verify_out_);
        ch(h_verify_toks_);
        ch(h_suffix_anchors_);
        ch(h_suffix_best_keys_);
        ch(h_suffix_all_skip_);
        ch(h_suffix_acc_toks_);
        ch(h_suffix_acc_lens_);
        ch(h_verify_len_);
        for (int ei = 0; ei < HY4_NUM_ENGRAM_LAYERS; ++ei) {
            ch(h_eng_rows_[ei]);
            ch(h_eng_hashes_[ei]);
            if (eng_ready_evt_[ei])    { cudaEventDestroy(eng_ready_evt_[ei]);    eng_ready_evt_[ei] = nullptr; }
            if (eng_consumed_evt_[ei]) { cudaEventDestroy(eng_consumed_evt_[ei]); eng_consumed_evt_[ei] = nullptr; }
        }
    }

    // Hardware & Config
    int    sm_major_          = 12;
    int    sm_minor_          = 0;
    size_t total_vram_bytes_  = 0;
    int    max_reqs_          = 32;
    int    total_req_slots_   = 34;
    int    max_state_slots_   = 36;
    int    max_chunk_tokens_  = 4096;
    int    max_pages_per_req_ = 32776;
    int    max_kv_pages_      = 0;
    int    max_df_batch_      = HY4_DF_BATCH;
    float  verify_tau_        = 0.0f;  // 0 keeps all 8 verify rows
    int    max_verify_batch_  = 32;
    bool   enable_suffix_draft_ = true;
    int    suffix_min_match_  = 6;
    bool   force_w4a16_       = false;
    bool   ordered_dsa_       = false;
    int    prefill_group_     = 1;
    bool   ragged_prefill_   = true;
    bool   trace_prefill_    = false;
    bool   enable_cuda_graph_ = true;
    bool   uva_emb_registered_= false;

    // Tiered Sparse KV Cache Config & State (S1-S5)
    TieredKvArch kv_arch_                = TieredKvArch::FullGpu;
    EvictPolicy  evict_policy_           = EvictPolicy::GlobalLru;
    bool         is_tiered_              = false;
    bool         kv_prefetch_            = false;
    bool         prefill_chunk_union_    = false;
    bool         prefill_probe_          = true;
    uint64_t     probe_tiles_ = 0, split_tiles_ = 0, max_probe_misses_ = 0;
    int          kv_hot_groups_cap_      = 0;
    uint64_t     kv_host_budget_bytes_   = 0;
    uint64_t     decode_step_counter_    = 0;
    uint8_t*     tiered_host_mmap_       = nullptr;
    bool         tiered_host_uva_reg_    = false;
    uint64_t     tiered_host_kv_bytes_   = 0;
    uint64_t     tiered_host_pinned_bytes_ = 0;
    uint64_t     tiered_gpu_index_bytes_ = 0;
    uint64_t     tiered_gpu_dir_bytes_   = 0;
    uint64_t     tiered_gpu_hot_bytes_   = 0;
    Hy4TieredLayerDev   tiered_layers_[HY4_NUM_DSA_LAYERS]{};
    Hy4TieredLayerDev*  d_tiered_layers_ = nullptr;
    Hy4TieredScratchDev tiered_sc_{};
    void*        d_tiered_sc_arena_      = nullptr;
    uint8_t*     d_tiered_dma_bounce_    = nullptr;
    uint8_t*     d_ver_dma_out_          = nullptr;
    int32_t*     d_ver_dma_gids_         = nullptr;
    uint8_t*     h_ver_dma_out_          = nullptr;
    int32_t*     h_ver_dma_gids_         = nullptr;
    std::vector<uint32_t> dma_free_raw_[HY4_NUM_DSA_LAYERS];
    std::unordered_map<int, uint32_t> dma_raw_slots_[HY4_NUM_DSA_LAYERS];
    uint64_t* phase_stats_ = nullptr;
    uint64_t phase_stats_host_[4][HY4_NUM_DSA_LAYERS][8]{};
    int32_t*     d_inv_pages_buf_        = nullptr;
    uint8_t*     h_io_bounce_            = nullptr;
    size_t       tiered_io_bounce_bytes_ = 0;
    int32_t*     d_phys_topk_slots_      = nullptr;
    int32_t*     d_row_comm_lens_        = nullptr;
    int32_t*     d_row_pref_ss_          = nullptr;
    int32_t*     d_dfly_log_topk_        = nullptr;
    int32_t*     d_dfly_phys_topk_       = nullptr;
    int32_t*     d_dfly_phys_tlen_       = nullptr;
    int32_t*     d_identity_b_           = nullptr;
    cudaEvent_t  prefetch_start_evt_[HY4_NUM_DSA_LAYERS]{};
    cudaEvent_t  prefetch_done_evt_[HY4_NUM_DSA_LAYERS]{};
    CpuGatherPool dma_pool_;

    // Model Weights & Engram CPU Hasher Tables
    Hy4FlashModelWeights weights_{};
    __nv_bfloat16*       d_uva_embed_tokens_ = nullptr;
    float*               d_dfly_sinks_f32_   = nullptr;
    std::vector<int64_t> token_map_;
    int64_t              engram_pad_comp_ = 0;
    int64_t              engram_offsets_[HY4_NUM_ENGRAM_LAYERS][HY4_ENGRAM_HEADS]{};
    std::vector<EngramHist> engram_hist_;
    std::vector<int32_t>    mrope_delta_;
    std::vector<int32_t>    mrope_max_pos_;
    std::vector<std::array<int32_t, 3>> tail_pos3d_;
    std::vector<int32_t>    page_table_synced_len_;
    std::vector<std::vector<int32_t>> page_table_mirror_;
    std::unordered_map<GraphKey, CapturedGraph, GraphKeyHash> graph_cache_;

    // KV & Recurrent State Arenas
    void*           swa_pool_arena_ = nullptr;
    size_t          swa_pool_bytes_ = 0;
    __nv_bfloat16*  swa_kv_rings_[HY4_NUM_SWA_LAYERS]{};
    __nv_bfloat16** d_swa_rings_ptr_ = nullptr;

    void*           raw_tail_arena_ = nullptr;
    size_t          raw_tail_bytes_ = 0;
    __nv_bfloat16*  dsa_raw_tail_[HY4_NUM_DSA_LAYERS]{};

    void*           dsa_kv_arena_ = nullptr;
    size_t          dsa_kv_total_bytes_ = 0;
    __nv_bfloat16*  dsa_kv_pool_[HY4_NUM_DSA_LAYERS]{};
    uint8_t*        dsa_idx_k_[HY4_NUM_DSA_LAYERS]{};
    float*          dsa_idx_s_[HY4_NUM_DSA_LAYERS]{};
    void**          d_dsa_kv_ptrs_ = nullptr;
    void**          d_dsa_ik_ptrs_ = nullptr;
    void**          d_dsa_is_ptrs_ = nullptr;

    // L2 Host RAM HiCache State
    uint8_t*                   l2_kv_host_          = nullptr;
    size_t                     l2_kv_mmap_bytes_    = 0;
    int32_t                    l2_kv_pages_         = 0;
    uint8_t*                   l2_state_host_       = nullptr;
    size_t                     l2_state_mmap_bytes_ = 0;
    size_t                     l2_state_slot_bytes_ = 0;
    int32_t                    l2_state_slots_      = 0;
    std::vector<Hy4L2StateMeta> l2_state_meta_;
    uint8_t*                   h_hc_bounce_         = nullptr;
    size_t                     hc_bounce_bytes_     = 0;
    int32_t*                   d_hc_page_ids_       = nullptr;

    // Static Slabs & Aliased Views
    void*          d_persist_slab_ = nullptr;
    void*          d_phase_slab_   = nullptr;
    size_t         ws_total_bytes_ = 0;

    __nv_bfloat16* d_res4_           = nullptr;
    __nv_bfloat16* d_x_              = nullptr;
    __nv_bfloat16* d_sub_out_        = nullptr;
    float*         d_post_g0_        = nullptr;
    float*         d_post_g1_        = nullptr;
    __nv_bfloat16* d_final_h_        = nullptr;
    __nv_bfloat16* d_verify_final_h_ = nullptr;
    float*         d_logits_f32_     = nullptr;
    __nv_bfloat16* d_eng_rows_[2]{};
    int64_t*       d_eng_hashes_[2]{};
    __nv_bfloat16* d_eng_static_rows_[HY4_NUM_ENGRAM_LAYERS]{};
    int64_t*       d_eng_static_hashes_[HY4_NUM_ENGRAM_LAYERS]{};
    int32_t*       d_page_table_     = nullptr;
    int32_t*       d_kv_slots_       = nullptr;
    int32_t*       d_pos_            = nullptr;
    int32_t*       d_row_req_slots_  = nullptr;
    int32_t*       d_row_state_slots_= nullptr;
    int32_t*       d_req_slots_      = nullptr;
    int32_t*       d_state_slots_    = nullptr;
    int32_t*       d_past_lens_      = nullptr;
    int32_t*       d_step_ctrs_      = nullptr;
    int32_t*       d_mrope_deltas_   = nullptr;
    int32_t*       d_tail_pos3d_     = nullptr;
    int32_t*       d_prefill_pos3d_  = nullptr;
    Hy4SampleCfg*  d_sample_cfg_     = nullptr;
    Hy4SampleOut*  d_sample_out_     = nullptr;
    Hy4VerifyOut*  d_verify_out_     = nullptr;

    // DFly2.1 & Verify Persistent Buffers
    __nv_bfloat16* d_dfly_target_h_    = nullptr;
    int32_t*       d_dfly_target_topk_ = nullptr;
    int32_t*       d_dfly_target_tlen_ = nullptr;
    __nv_bfloat16* d_dfly_h_           = nullptr;
    __nv_bfloat16* d_dfly_self_kv_     = nullptr;
    int32_t*       d_verify_toks_      = nullptr;
    int32_t*       d_dfly_block_ids_   = nullptr;
    int32_t*       d_dfly_block_pos_   = nullptr;
    int32_t*       d_verify_topk_      = nullptr;
    int32_t*       d_verify_tlen_      = nullptr;
    __nv_bfloat16* d_verify_khw_       = nullptr;
    __nv_bfloat16* d_verify_tail_bak_  = nullptr;
    __nv_bfloat16* d_swa_verify_kv_    = nullptr;
    int32_t*       d_suffix_anchors_   = nullptr;
    int32_t*       d_suffix_acc_lens_  = nullptr;
    int32_t*       d_suffix_acc_toks_  = nullptr;
    sm89::SuffixWorkspace suffix_ws_{};

    // Attention Phase Aliases
    __nv_bfloat16* d_qkv_a_      = nullptr;
    __nv_bfloat16* d_q_lora_     = nullptr;
    __nv_bfloat16* d_kv_lora_    = nullptr;
    __nv_bfloat16* d_q_full_     = nullptr;
    __nv_bfloat16* d_gate_tmp_   = nullptr;
    __nv_bfloat16* d_attn_out_   = nullptr;
    __nv_bfloat16* d_q_abs_      = nullptr;
    __nv_bfloat16* d_attn_lat_   = nullptr;
    __nv_bfloat16* d_idx_khw_    = nullptr;
    __nv_bfloat16* d_idx_q_raw_  = nullptr;
    uint8_t*       d_idx_q_fp8_  = nullptr;
    float*         d_idx_w_f32_  = nullptr;
    float*         d_idx_scores_ = nullptr;
    __nv_bfloat16* d_swa_lin_kv_ = nullptr;
    int32_t*       d_topk_slots_ = nullptr;
    int32_t*       d_topk_lens_  = nullptr;
    int32_t*       d_tmp_pos_    = nullptr;
    Hy4MlaSplitKScratch mla_sk_{};
    Hy4Mxfp8Scratch     attn_mxfp8_sc_{};

    // DFly2.1 Phase Aliases (inside d_phase_slab_)
    __nv_bfloat16* d_dfly_th_tmp_       = nullptr;
    __nv_bfloat16* d_dfly_cat_          = nullptr;
    __nv_bfloat16* d_dfly_fused_        = nullptr;
    __nv_bfloat16* d_dfly_mlp_gu_       = nullptr;
    __nv_bfloat16* d_dfly_mlp_act_      = nullptr;
    __nv_bfloat16* d_dfly_lc_gu_        = nullptr;
    __nv_bfloat16* d_dfly_lc_act_       = nullptr;
    __nv_bfloat16* d_dfly_lc_low_       = nullptr;
    float*         d_dfly_conf_         = nullptr; // [7, B]
    int32_t*       d_verify_len_        = nullptr; // [B] verify rows kept per request
    int32_t*       d_verify_min_len_    = nullptr; // [B]
    int32_t*       h_verify_len_        = nullptr; // [B] host staging
    __nv_bfloat16* d_dfly_base_logits_  = nullptr;
    __nv_bfloat16* d_dfly_delta_logits_ = nullptr;

    // MoE / L0 / Engram Phase Aliases
    __nv_bfloat16*  d_x_lat_      = nullptr;
    __nv_bfloat16*  d_routed_lat_ = nullptr;
    __nv_bfloat16*  d_sh_gu_      = nullptr;
    __nv_bfloat16*  d_sh_act_     = nullptr;
    __nv_bfloat16*  d_sh_out_     = nullptr;
    Hy4MoeScratch   moe_sc_{};
    Hy4Mxfp8Scratch moe_mxfp8_sc_{};
    __nv_bfloat16*  d_l0_gu_      = nullptr;
    __nv_bfloat16*  d_l0_act_     = nullptr;
    __nv_bfloat16*  d_eng_normed_ = nullptr;
    __nv_bfloat16*  d_eng_kv_     = nullptr;

    // Pinned Host Staging & Sync Events
    __nv_bfloat16* h_emb_stage_  = nullptr;
    __nv_bfloat16* h_eng_rows_[HY4_NUM_ENGRAM_LAYERS]{};
    int64_t*       h_eng_hashes_[HY4_NUM_ENGRAM_LAYERS]{};
    Hy4SampleOut*  h_sample_out_ = nullptr;
    Hy4VerifyOut*  h_verify_out_ = nullptr;
    int32_t*       h_verify_toks_= nullptr;
    int32_t*       h_suffix_anchors_   = nullptr;
    uint64_t*      h_suffix_best_keys_ = nullptr;
    int32_t*       h_suffix_all_skip_  = nullptr;
    int32_t*       h_suffix_acc_toks_  = nullptr;
    int32_t*       h_suffix_acc_lens_  = nullptr;
    cudaEvent_t    eng_ready_evt_[HY4_NUM_ENGRAM_LAYERS]{};
    cudaEvent_t    eng_consumed_evt_[HY4_NUM_ENGRAM_LAYERS]{};
};

} // anonymous namespace

std::unique_ptr<IModelRuntime> create_hy4_flash_runtime() {
    return std::make_unique<Hy4FlashRuntimeAdapter>();
}

} // namespace magnon::runtime
#endif
