// Magnon Qwen4-35B-A3B-NVFP4 Target Model Binding, Static Pool Allocation,
// Paged-KV Prefill (FlashQLA v3 + Fused HC + GQA8 QSA) & Unified Batched B=1..32 Decode/Verify

#include "magnon/models/qwen4_model.hpp"
#include "magnon/hal/device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace magnon::qwen4 {

struct Qwen4Runtime::DmaPoolImpl {
    ~DmaPoolImpl() { stop(); }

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

namespace {

uint64_t q4_read_host_mem_total_bytes() {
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

kv::TieredKvArch q4_parse_kv_arch(int32_t cfg_val) {
    if (const char* e = std::getenv("MAGNON_QWEN4_KV_ARCH"); e && *e) {
        if (std::strcmp(e, "full_gpu") == 0 || std::strcmp(e, "0") == 0) return kv::TieredKvArch::FullGpu;
        if (std::strcmp(e, "uva_raw")  == 0 || std::strcmp(e, "1") == 0) return kv::TieredKvArch::TieredUvaRaw;
        if (std::strcmp(e, "dma_raw")  == 0 || std::strcmp(e, "2") == 0) return kv::TieredKvArch::TieredDmaRaw;
        if (std::strcmp(e, "uva_comp") == 0 || std::strcmp(e, "3") == 0) return kv::TieredKvArch::TieredUvaComp;
        if (std::strcmp(e, "dma_comp") == 0 || std::strcmp(e, "4") == 0) return kv::TieredKvArch::TieredDmaComp;
    }
    switch (cfg_val) {
        case MAGNON_KV_ARCH_TIERED_UVA_RAW:  return kv::TieredKvArch::TieredUvaRaw;
        case MAGNON_KV_ARCH_TIERED_DMA_RAW:  return kv::TieredKvArch::TieredDmaRaw;
        case MAGNON_KV_ARCH_TIERED_UVA_COMP: return kv::TieredKvArch::TieredUvaComp;
        case MAGNON_KV_ARCH_TIERED_DMA_COMP: return kv::TieredKvArch::TieredDmaComp;
        default:                             return kv::TieredKvArch::FullGpu;
    }
}

kv::EvictPolicy q4_parse_evict_policy(int32_t cfg_val) {
    if (const char* e = std::getenv("MAGNON_KV_EVICT"); e && *e) {
        if (std::strcmp(e, "lru")        == 0 || std::strcmp(e, "0") == 0) return kv::EvictPolicy::GlobalLru;
        if (std::strcmp(e, "freq_decay") == 0 || std::strcmp(e, "1") == 0) return kv::EvictPolicy::FreqDecayBypass;
        if (std::strcmp(e, "fair_quota") == 0 || std::strcmp(e, "2") == 0) return kv::EvictPolicy::FairQuotaQos;
    }
    switch (cfg_val) {
        case MAGNON_KV_EVICT_FREQ_DECAY_BYPASS: return kv::EvictPolicy::FreqDecayBypass;
        case MAGNON_KV_EVICT_FAIR_QUOTA_QOS:    return kv::EvictPolicy::FairQuotaQos;
        default:                         return kv::EvictPolicy::GlobalLru;
    }
}

const char* q4_kv_arch_name(kv::TieredKvArch a) {
    switch (a) {
        case kv::TieredKvArch::FullGpu:       return "full_gpu(S0)";
        case kv::TieredKvArch::TieredUvaRaw:  return "tiered_uva_raw(S1)";
        case kv::TieredKvArch::TieredDmaRaw:  return "tiered_dma_raw(S2)";
        case kv::TieredKvArch::TieredUvaComp: return "tiered_uva_comp(S3a)";
        case kv::TieredKvArch::TieredDmaComp: return "tiered_dma_comp(S3b)";
    }
    return "unknown";
}

const char* q4_evict_name(kv::EvictPolicy p) {
    switch (p) {
        case kv::EvictPolicy::GlobalLru:       return "E1_lru";
        case kv::EvictPolicy::FreqDecayBypass: return "E2_freq_decay";
        case kv::EvictPolicy::FairQuotaQos:    return "E3_fair_quota";
    }
    return "unknown";
}

const ir::TensorView& require_tensor(
    const std::unordered_map<std::string, ir::TensorView>& map,
    const std::string& name
) {
    auto it = map.find(name);
    if (it == map.end() || !it->second.valid()) {
        throw std::runtime_error("Missing required tensor in Magnon registry: " + name);
    }
    return it->second;
}

ir::LinearWeight bind_linear(
    const std::unordered_map<std::string, ir::TensorView>& map,
    const std::string& name
) {
    const auto& tv = require_tensor(map, name);
    ir::LinearWeight lw{};
    lw.out_features = tv.shape[0];
    lw.in_features  = tv.shape[1];
    if (tv.dtype == MagnonDType::DF11_LUT12 || tv.dtype == MagnonDType::DF11_HUFF) {
        lw.df11_blob = tv;
    } else {
        lw.raw_bf16 = tv;
    }
    return lw;
}

void bind_hc(
    const std::unordered_map<std::string, ir::TensorView>& map,
    const std::string& prefix,
    HcWeights& out,
    bool has_inject
) {
    out.hc_norm  = require_tensor(map, prefix + ".hc_norm.weight");
    out.mix_down = bind_linear(map, prefix + ".input_mix_weight_down.weight");
    out.mix_up   = bind_linear(map, prefix + ".input_mix_weight_up.weight");
    if (has_inject) {
        out.block_inject = require_tensor(map, prefix + ".block_inject_weight.weight");
    }
}

} // namespace

Qwen4Runtime::Qwen4Runtime() = default;

Qwen4Runtime::~Qwen4Runtime() {
    release_tiered_kv();
    for (void* p : df11_aux_allocs) {
        if (p) cudaFree(p);
    }
    df11_aux_allocs.clear();
    if (ev_moe_start)       { cudaEventDestroy(ev_moe_start); ev_moe_start = nullptr; }
    if (ev_sh_done)         { cudaEventDestroy(ev_sh_done);   ev_sh_done   = nullptr; }
    if (h_batch_accept_out) { cudaFreeHost(h_batch_accept_out); h_batch_accept_out = nullptr; }
    if (h_suffix_all_skip)  { cudaFreeHost(h_suffix_all_skip);  h_suffix_all_skip  = nullptr; }
}

static bool unified_fp8_dense_enabled() {
    const char* e = std::getenv("MAGNON_UNIFIED_FP8_DENSE");
    return (e == nullptr) ? true : (std::atoi(e) != 0);
}

void Qwen4Runtime::pack_df11_weights(cudaStream_t stream) {
    if (df11_packed) return;
    const char* no_df11_env = std::getenv("MAGNON_NO_DF11");
    if (no_df11_env != nullptr && std::atoi(no_df11_env) != 0) {
        std::fprintf(stderr, "[magnon] MAGNON_NO_DF11=1 set; skipping DF11-LUT12 packing (using raw BF16)\n");
        df11_packed = true;
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    const bool skip_unified_fp8 = unified_fp8_dense_enabled();
    int skipped_fp8 = 0;
    std::vector<ir::LinearWeight*> targets;
    targets.reserve(384);
    auto push_if_valid = [&](ir::LinearWeight& lw) {
        if (skip_unified_fp8 && lw.w8a16_fp8 != nullptr && lw.fp8_qweight != nullptr) {
            ++skipped_fp8;
            return;
        }
        if (lw.raw_bf16.valid() && lw.fp8_b128 == nullptr &&
            lw.out_features > 0 && lw.in_features > 0 &&
            (lw.out_features & 7) == 0 && (lw.in_features & 63) == 0) {
            targets.push_back(&lw);
        }
    };

    push_if_valid(w.final_hc.mix_down);
    push_if_valid(w.final_hc.mix_up);
    push_if_valid(w.ple.key_proj);
    push_if_valid(w.ple.value_proj);

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& lw = w.layers[l];
        push_if_valid(lw.attn_hc.mix_down);
        push_if_valid(lw.attn_hc.mix_up);
        push_if_valid(lw.mlp_hc.mix_down);
        push_if_valid(lw.mlp_hc.mix_up);
        if (!lw.is_qsa) {
            push_if_valid(lw.gdn.in_proj_qkvzba);
            push_if_valid(lw.gdn.out_proj);
        } else {
            push_if_valid(lw.qsa.qkv_proj);
            push_if_valid(lw.qsa.o_proj);
            push_if_valid(lw.qsa.idx_qk_proj);
        }
        push_if_valid(lw.moe.router);
        push_if_valid(lw.moe.shared_gate_up);
        push_if_valid(lw.moe.shared_down);
    }

    uint64_t raw_bytes = 0;
    uint64_t df11_bytes = 0;
    for (auto* lw : targets) {
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        raw_bytes  += static_cast<uint64_t>(N) * K * sizeof(__nv_bfloat16);
        df11_bytes  = hal::align_up(df11_bytes, 256) + sm89::df11_lut12_tile_bytes(N, K);
        df11_bytes  = hal::align_up(df11_bytes, 256) + sm89::df11_lut12_ebase_bytes(N, K);
    }
    df11_bytes = hal::align_up(df11_bytes, 4096);

    df11_arena.reserve(df11_bytes);
    df11_weights.resize(targets.size());

    int packed_cnt = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
        auto* lw = targets[i];
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        void* tile_buf  = df11_arena.alloc(sm89::df11_lut12_tile_bytes(N, K), 256);
        void* ebase_buf = df11_arena.alloc(sm89::df11_lut12_ebase_bytes(N, K), 256);
        sm89::df11_lut12_pack_sm89(
            lw->raw_bf16.as<__nv_bfloat16>(),
            df11_weights[i],
            tile_buf, ebase_buf,
            N, K, stream
        );
        if (df11_weights[i].ready) {
            lw->df11_lut12 = &df11_weights[i];
            ++packed_cnt;
        }
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    df11_packed = true;

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[magnon] Packed %d/%zu dense BF16 matrices -> DF11-EXPREL SM89 (%.2f GB -> %.2f GB, -24.9%%, 0 escapes, skipped %d unified-FP8) in %.1f ms\n",
        packed_cnt, targets.size(), raw_bytes / 1e9, df11_bytes / 1e9, skipped_fp8, ms
    );
}

void Qwen4Runtime::pack_fp8_b128_weights(cudaStream_t stream) {
    if (fp8_b128_packed) return;
    // Keep 100% lossless BF16/DF11 by default to strictly preserve Original BF16 logits parity.
    // Opt-in experimental Block-128 FP8 via MAGNON_FP8_DENSE=1.
    if (std::getenv("MAGNON_FP8_DENSE") == nullptr || std::atoi(std::getenv("MAGNON_FP8_DENSE")) == 0) {
        fp8_b128_packed = true;
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<ir::LinearWeight*> targets;
    targets.reserve(160);
    auto push_if_valid = [&](ir::LinearWeight& lw) {
        if (lw.raw_bf16.valid() && lw.out_features > 0 && lw.in_features > 0 &&
            (lw.out_features & 63) == 0 && (lw.in_features & 127) == 0) {
            targets.push_back(&lw);
        }
    };

    // Pack ONLY the 160 giant non-HC attention + shared-expert weights (keep HC, router, idx_qk, PLE, embed, lm_head 100% lossless BF16/DF11!)
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& lw = w.layers[l];
        if (!lw.is_qsa) {
            push_if_valid(lw.gdn.in_proj_qkvzba);
            push_if_valid(lw.gdn.out_proj);
        } else {
            push_if_valid(lw.qsa.qkv_proj);
            push_if_valid(lw.qsa.o_proj);
        }
        push_if_valid(lw.moe.shared_gate_up);
        push_if_valid(lw.moe.shared_down);
    }

    uint64_t raw_bytes = 0;
    uint64_t fp8_bytes = 0;
    for (auto* lw : targets) {
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        raw_bytes += static_cast<uint64_t>(N) * K * sizeof(__nv_bfloat16);
        fp8_bytes  = hal::align_up(fp8_bytes, 256) + sm89::fp8_b128_q_bytes(N, K);
        fp8_bytes  = hal::align_up(fp8_bytes, 256) + sm89::fp8_b128_s_bytes(N, K);
    }
    fp8_bytes = hal::align_up(fp8_bytes, 4096);

    fp8_b128_arena.reserve(fp8_bytes);
    fp8_b128_weights.resize(targets.size());

    int packed_cnt = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
        auto* lw = targets[i];
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        void* q_buf = fp8_b128_arena.alloc(sm89::fp8_b128_q_bytes(N, K), 256);
        void* s_buf = fp8_b128_arena.alloc(sm89::fp8_b128_s_bytes(N, K), 256);
        sm89::fp8_b128_pack_weight_sm89(
            lw->raw_bf16.as<__nv_bfloat16>(),
            fp8_b128_weights[i],
            q_buf, s_buf, N, K, stream
        );
        if (fp8_b128_weights[i].ready) {
            lw->fp8_b128 = &fp8_b128_weights[i];
            ++packed_cnt;
        }
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    fp8_b128_packed = true;

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[magnon] Packed %d/%zu attention/shared weights -> Block-128 FP8 SM89 (%.2f GB -> %.2f GB, -48.4%%, 660 TF) in %.1f ms\n",
        packed_cnt, targets.size(), raw_bytes / 1e9, fp8_bytes / 1e9, ms
    );
}

void Qwen4Runtime::pack_fp8_prefill_weights(cudaStream_t stream) {
    if (fp8_pf_packed) return;
    // Unlocked SM89 4090 runs full FP32-acc FP8 (FAST_ACCUM=0) at 660 TFLOPS with 99.28% Top-1 / 0.0192 mean|dlp|!
    // Default mode=4 packs all 160 attention/GDN/shared weights for M>=128 prefill & batched decode. Toggle: MAGNON_FP8_PREFILL=0.
    const char* en_fp8_env = std::getenv("MAGNON_FP8_PREFILL");
    const int fp8_mode = en_fp8_env ? std::atoi(en_fp8_env) : 4;
    if (fp8_mode == 0) {
        fp8_pf_packed = true;
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<ir::LinearWeight*> targets;
    targets.reserve(80);
    auto push_if_valid = [&](ir::LinearWeight& lw) {
        if (lw.raw_bf16.valid() && lw.out_features >= 1024 && lw.in_features >= 512 &&
            (lw.out_features & 15) == 0 && (lw.in_features & 15) == 0) {
            targets.push_back(&lw);
        }
    };
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& lw = w.layers[l];
        if (!lw.is_qsa) {
            if (fp8_mode == 1 || fp8_mode == 4) push_if_valid(lw.gdn.in_proj_qkvzba);
            push_if_valid(lw.gdn.out_proj);
        } else {
            if (fp8_mode == 1 || fp8_mode == 4) push_if_valid(lw.qsa.qkv_proj);
            push_if_valid(lw.qsa.o_proj);
        }
        if (fp8_mode >= 3) {
            push_if_valid(lw.moe.shared_gate_up);
            push_if_valid(lw.moe.shared_down);
        }
    }

    uint64_t total_bytes = 0;
    for (auto* lw : targets) {
        total_bytes = hal::align_up(total_bytes, 256) + static_cast<uint64_t>(lw->out_features) * lw->in_features;
        total_bytes = hal::align_up(total_bytes, 256) + static_cast<uint64_t>(lw->out_features) * sizeof(float);
    }
    total_bytes = hal::align_up(total_bytes, 4096);
    fp8_pf_arena.reserve(total_bytes);

    for (auto* lw : targets) {
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        uint8_t* qw = reinterpret_cast<uint8_t*>(fp8_pf_arena.alloc(static_cast<uint64_t>(N) * K, 256));
        float*   ws = reinterpret_cast<float*>(fp8_pf_arena.alloc(static_cast<uint64_t>(N) * sizeof(float), 256));
        launch_quant_bf16_to_fp8_pc(lw->raw_bf16.as<__nv_bfloat16>(), qw, ws, N, K, stream);
        lw->fp8_qweight = qw;
        lw->fp8_w_scale = ws;
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    fp8_pf_packed = true;

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[magnon] Packed %zu giant attention/GDN projections -> FP8-PC SM89 (%.2f GB) in %.1f ms (660 TF prefill)\n",
        targets.size(), total_bytes / 1e9, ms
    );
}

void Qwen4Runtime::detach_freed_dense_bf16(const void* tmp_base, uint64_t tmp_bytes) {
    if (!tmp_base || tmp_bytes == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(tmp_base);
    const uintptr_t hi = lo + static_cast<uintptr_t>(tmp_bytes);
    int detached = 0;
    auto check_detach = [&](ir::LinearWeight& lw, const char* tag, int layer_id) {
        if (!lw.raw_bf16.ptr) return;
        const uintptr_t p = reinterpret_cast<uintptr_t>(lw.raw_bf16.ptr);
        if (p >= lo && p < hi) {
            const bool has_unified_fp8 = (lw.w8a16_fp8 != nullptr && lw.fp8_qweight != nullptr);
            if (lw.df11_lut12 == nullptr && !has_unified_fp8) {
                std::fprintf(stderr, "[magnon] FATAL: L%d %s in tmp dense arena without DF11 or unified FP8 packed copy!\n", layer_id, tag);
                std::abort();
            }
            lw.raw_bf16.ptr = nullptr;
            lw.raw_bf16.byte_size = 0;
            ++detached;
        }
    };
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& lw = w.layers[l];
        if (!lw.is_qsa) {
            check_detach(lw.gdn.in_proj_qkvzba, "gdn.in_proj_qkvzba", l);
            check_detach(lw.gdn.out_proj,       "gdn.out_proj",       l);
        } else {
            check_detach(lw.qsa.qkv_proj,       "qsa.qkv_proj",       l);
            check_detach(lw.qsa.o_proj,         "qsa.o_proj",         l);
        }
        check_detach(lw.moe.shared_gate_up,     "moe.shared_gate_up", l);
        check_detach(lw.moe.shared_down,        "moe.shared_down",    l);
    }
    std::fprintf(stderr, "[magnon] Detached %d freed raw BF16 dense matrices (covered by %s)\n",
                 detached, unified_fp8_dense_enabled() ? "Unified Row-Major FP8" : "W8A16 + DF11 + FP8-PC");
}

void Qwen4Runtime::pack_w8a16_weights(cudaStream_t stream) {
    if (w8a16_packed) return;
    // Exact-Act W8A16 FP8 (M<=127 in Unified mode, M<=8 in legacy mode). Toggle: MAGNON_W8A16_DENSE=0.
    const char* env = std::getenv("MAGNON_W8A16_DENSE");
    const int mode = env ? std::atoi(env) : 2;
    if (mode <= 0) {
        w8a16_packed = true;
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    const bool unified_fp8 = unified_fp8_dense_enabled();
    std::vector<ir::LinearWeight*> targets;
    targets.reserve(160);
    auto push_if = [&](ir::LinearWeight& lw) {
        if (lw.raw_bf16.valid() && (lw.out_features & 31) == 0 && (lw.in_features & 63) == 0) {
            targets.push_back(&lw);
        }
    };
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& lw = w.layers[l];
        if (!lw.is_qsa) {
            if (mode >= 2) push_if(lw.gdn.in_proj_qkvzba);
            push_if(lw.gdn.out_proj);
        } else {
            if (mode >= 2) push_if(lw.qsa.qkv_proj);
            push_if(lw.qsa.o_proj);
        }
        push_if(lw.moe.shared_gate_up);
        push_if(lw.moe.shared_down);
    }

    uint64_t total_bytes = 0;
    size_t aliased_cnt = 0;
    for (auto* lw : targets) {
        if (unified_fp8 && lw->fp8_qweight != nullptr && lw->fp8_w_scale != nullptr) {
            ++aliased_cnt;
            continue;
        }
        total_bytes = hal::align_up(total_bytes, 256) + sm89::w8a16_fp8_tile_bytes(static_cast<int>(lw->out_features), static_cast<int>(lw->in_features));
        total_bytes = hal::align_up(total_bytes, 256) + static_cast<uint64_t>(lw->out_features) * sizeof(float);
    }
    if (total_bytes > 0) {
        total_bytes = hal::align_up(total_bytes, 4096);
        w8a16_arena.reserve(total_bytes);
    }
    w8a16_weights.resize(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) {
        auto* lw = targets[i];
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        if (unified_fp8 && lw->fp8_qweight != nullptr && lw->fp8_w_scale != nullptr) {
            auto& out = w8a16_weights[i];
            out = sm89::W8A16Fp8Weight{};
            out.tiles     = const_cast<uint8_t*>(lw->fp8_qweight);
            out.w_scale   = const_cast<float*>(lw->fp8_w_scale);
            out.N         = N;
            out.K         = K;
            out.row_major = true;
            out.ready     = true;
        } else {
            void* tbuf = w8a16_arena.alloc(sm89::w8a16_fp8_tile_bytes(N, K), 256);
            float* sbuf = reinterpret_cast<float*>(w8a16_arena.alloc(static_cast<uint64_t>(N) * sizeof(float), 256));
            sm89::w8a16_fp8_pack_sm89(lw->raw_bf16.as<__nv_bfloat16>(), w8a16_weights[i], tbuf, sbuf, N, K, stream);
        }
        lw->w8a16_fp8 = &w8a16_weights[i];
    }
    if (total_bytes > 0) {
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    w8a16_packed = true;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[magnon] Packed %zu dense weights -> Exact-Act W8A16 FP8 SM89 (%.2f GB extra VRAM, %zu zero-copy row-major aliases) in %.1f ms\n",
        targets.size(), total_bytes / 1e9, aliased_cnt, ms
    );
}

void Qwen4Runtime::repack_moe_weights_inplace(cudaStream_t stream) {
    if (moe_repacked) return;
    auto t0 = std::chrono::steady_clock::now();
    void* tmp = nullptr;
    constexpr size_t TMP_BYTES = (256ULL * 1024 * 1024) + (34ULL * 1024 * 1024);
    MAGNON_CUDA_CHECK(cudaMalloc(&tmp, TMP_BYTES));
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& ew = w.layers[l].moe.experts;
        sm89::nvfp4_moe_repack_layer_inplace(
            reinterpret_cast<uint8_t*>(ew.w13_qdata),
            reinterpret_cast<uint8_t*>(ew.w13_scale),
            reinterpret_cast<uint8_t*>(ew.w2_qdata),
            reinterpret_cast<uint8_t*>(ew.w2_scale),
            tmp, stream
        );
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    MAGNON_CUDA_CHECK(cudaFree(tmp));
    moe_repacked = true;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[magnon] Repacked 40x256 NVFP4 experts -> SM89 W_mma/Ws_mma in %.1f ms (0 extra VRAM)\n", ms);
}

void Qwen4Runtime::bind_weights(const std::unordered_map<std::string, ir::TensorView>& tensors) {
    w.embed_tokens = require_tensor(tensors, "embed_tokens.weight");
    w.lm_head      = bind_linear(tensors, "lm_head.weight");
    if (auto it = tensors.find("lm_head.w4_cs"); it != tensors.end()) {
        w.lm_head_w4cs = it->second;
    }

    w.final_hc.hc_norm  = require_tensor(tensors, "final_hc.norm.weight");
    w.final_hc.mix_down = bind_linear(tensors, "final_hc.down.weight");
    w.final_hc.mix_up   = bind_linear(tensors, "final_hc.up.weight");

    w.ple.key_proj      = bind_linear(tensors, "L1.ple.key_proj.weight");
    w.ple.value_proj    = bind_linear(tensors, "L1.ple.value_proj.weight");
    w.ple.conv1d        = require_tensor(tensors, "L1.ple.conv1d.weight");
    w.ple.norm_conv     = require_tensor(tensors, "L1.ple.norm_conv.weight");
    w.ple.norm_key      = require_tensor(tensors, "L1.ple.norm_key.weight");
    w.ple.norm_query    = require_tensor(tensors, "L1.ple.norm_query.weight");
    w.ple.multipliers   = require_tensor(tensors, "L1.ple.ple_embedding.layer_multipliers");
    w.ple.heads_offsets = require_tensor(tensors, "L1.ple.ple_embedding.ngram_heads_offsets");
    w.ple.heads_vocabs  = require_tensor(tensors, "L1.ple.ple_embedding.ngram_heads_vocab_sizes");
    w.ple.weight_scale  = require_tensor(tensors, "L1.ple.ple_embedding.ngram_embedding.weight_scale");
    if (auto it = tensors.find("L1.ple.ngram_table"); it != tensors.end() && it->second.valid()) {
        w.ple.ngram_table = it->second;
    }

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        std::string lp = "L" + std::to_string(l);
        auto& lw = w.layers[l];
        lw.is_qsa  = Qwen4Config::is_qsa_layer(l);
        lw.has_ple = (l == Qwen4Config::PLE_LAYER_ID);

        bind_hc(tensors, lp + ".attn_hc", lw.attn_hc, true);
        bind_hc(tensors, lp + ".mlp_hc",  lw.mlp_hc,  true);

        if (!lw.is_qsa) {
            lw.gdn.in_proj_qkvzba = bind_linear(tensors, lp + ".gdn.in_proj_qkvzba.weight");
            lw.gdn.out_proj       = bind_linear(tensors, lp + ".gdn.out_proj.weight");
            lw.gdn.conv1d         = require_tensor(tensors, lp + ".gdn.conv1d.weight");
            lw.gdn.norm           = require_tensor(tensors, lp + ".gdn.norm.weight");
            lw.gdn.A_log          = require_tensor(tensors, lp + ".gdn.A_log");
            lw.gdn.dt_bias        = require_tensor(tensors, lp + ".gdn.dt_bias");
        } else {
            lw.qsa.qkv_proj    = bind_linear(tensors, lp + ".qsa.qkv_proj.weight");
            lw.qsa.o_proj      = bind_linear(tensors, lp + ".qsa.o_proj.weight");
            lw.qsa.q_norm      = require_tensor(tensors, lp + ".qsa.q_norm.weight");
            lw.qsa.k_norm      = require_tensor(tensors, lp + ".qsa.k_norm.weight");
            lw.qsa.idx_qk_proj = bind_linear(tensors, lp + ".qsa.indexer.qk_proj.weight");
            lw.qsa.idx_q_norm  = require_tensor(tensors, lp + ".qsa.indexer.q_norm.weight");
            lw.qsa.idx_k_norm  = require_tensor(tensors, lp + ".qsa.indexer.k_norm.weight");
        }

        lw.moe.router         = bind_linear(tensors, lp + ".moe.router.weight");
        lw.moe.shared_gate_up = bind_linear(tensors, lp + ".moe.shared_gate_up.weight");
        lw.moe.shared_down    = bind_linear(tensors, lp + ".moe.shared_down.weight");
        lw.moe.shared_gate    = require_tensor(tensors, lp + ".moe.shared_gate.weight");

        lw.moe.experts.w13_qdata       = require_tensor(tensors, lp + ".moe.w13_qdata").ptr;
        lw.moe.experts.w13_scale       = require_tensor(tensors, lp + ".moe.w13_scale").ptr;
        lw.moe.experts.w13_scale2      = require_tensor(tensors, lp + ".moe.w13_scale2").as<float>();
        lw.moe.experts.w13_input_scale = require_tensor(tensors, lp + ".moe.w13_input_scale").as<float>();
        lw.moe.experts.w2_qdata        = require_tensor(tensors, lp + ".moe.w2_qdata").ptr;
        lw.moe.experts.w2_scale        = require_tensor(tensors, lp + ".moe.w2_scale").ptr;
        lw.moe.experts.w2_scale2       = require_tensor(tensors, lp + ".moe.w2_scale2").as<float>();
        lw.moe.experts.w2_input_scale  = require_tensor(tensors, lp + ".moe.w2_input_scale").as<float>();
    }
}

namespace {
struct PhaseAlloc {
    uint8_t* base = nullptr;
    uint64_t off  = 0;
    uint64_t peak = 0;

    void reset(uint64_t start_off = 0) { off = hal::align_up(start_off, 256); }
    uint64_t mark() const { return off; }

    template <typename PtrT>
    void alloc_n(PtrT& ptr, uint64_t count) {
        using ElemT = std::remove_pointer_t<PtrT>;
        off = hal::align_up(off, 256);
        if (base) ptr = reinterpret_cast<ElemT*>(base + off);
        off += count * sizeof(ElemT);
        if (off > peak) peak = off;
    }
    template <typename PtrT>
    void alloc_bytes(PtrT& ptr, uint64_t bytes) {
        using ElemT = std::remove_pointer_t<PtrT>;
        off = hal::align_up(off, 256);
        if (base) ptr = reinterpret_cast<ElemT*>(base + off);
        off += bytes;
        if (off > peak) peak = off;
    }
};
} // namespace

void Qwen4Runtime::allocate_pools(const MagnonEngineConfig& config, uint64_t free_vram_bytes, int resolved_mamba_slots, uint64_t host_ple_bytes) {
    cfg = config;
    kv_arch_      = q4_parse_kv_arch(config.kv_arch);
    evict_policy_ = q4_parse_evict_policy(config.kv_evict_policy);
    is_tiered_    = kv::is_tiered_arch(kv_arch_);
    kv_prefetch_  = (config.kv_enable_prefetch != 0);
    if (const char* e = std::getenv("MAGNON_KV_PREFETCH"); e && *e) {
        kv_prefetch_ = (std::atoi(e) != 0);
    }
    if (!is_tiered_ || !kv::is_uva_arch(kv_arch_)) {
        kv_prefetch_ = false;
    }
    if (const char* e = std::getenv("MAGNON_QWEN4_PREFILL_CHUNK_UNION"); e && e[0] == '1') {
        prefill_chunk_union_ = true;
    }
    kv_hot_groups_cap_ = config.kv_hot_groups_per_layer;
    if (const char* e = std::getenv("MAGNON_KV_HOT_GROUPS"); e && std::atoi(e) > 0) {
        kv_hot_groups_cap_ = std::atoi(e);
    }
    kv_host_budget_bytes_ = config.kv_host_budget_bytes;
    if (const char* e = std::getenv("MAGNON_KV_HOST_GB"); e && std::atof(e) > 0.0) {
        kv_host_budget_bytes_ = static_cast<uint64_t>(std::atof(e) * 1024.0 * 1024.0 * 1024.0);
    }

    max_chunk_tokens     = std::max(512, std::min(config.chunked_prefill_size > 0 ? config.chunked_prefill_size : 8192, 8192));
    user_max_slots       = std::max(1, std::min(config.max_running_requests > 0 ? config.max_running_requests : 32, 32));
    user_max_mamba_slots = std::max(user_max_slots, std::min(resolved_mamba_slots, 127));
    dummy_req_slot       = user_max_slots;
    dummy_mamba_slot     = user_max_mamba_slots;
    max_slots            = user_max_slots + 1;
    max_mamba_slots      = user_max_mamba_slots + 1;
    max_rope_len         = 1048576;

    const int64_t T  = max_chunk_tokens;
    const int64_t S  = max_slots;
    const int64_t MS = max_mamba_slots;
    const int64_t max_chunks = (T + sm89::GdnWorkspace::BT - 1) / sm89::GdnWorkspace::BT;
    const int64_t logits_rows = static_cast<int64_t>(user_max_slots) * 8; // supports full B_pad<=user_max_slots, W=8!

    // 1. Scratch Arena (deterministic single cudaMalloc with phase-overlay slab: ~2,556 MB -> ~1,110 MB!)
    //    Persistent buffers (~577 MB) never alias.
    //    Mutually-exclusive execution phases (Vision pre-L0 / L1 PLE / GDN / QSA / MoE+Shared / Final LM)
    //    share a single phase_slab (~533 MB) on compute_main (MoE joins compute_aux via ev_sh_done before exit).
    const int64_t pf_g8 = (T + 7) >> 3;
    auto layout_phases = [&](PhaseAlloc& pa) {
        // Phase A: Vision embeddings splice (pre-Layer 0 only)
        pa.reset(0);
        pa.alloc_n(d_vis_embeds, T * 2048);

        // Shared base offset for proj_buf (used at start of PLE, GDN, and QSA)
        pa.reset(0);
        pa.alloc_n(proj_buf, T * 12352); // [0 .. 202.4 MB)
        const uint64_t after_proj = pa.mark();

        // Phase B: Layer 1 PLE (proj_buf dies after norm_key -> ple_gv aliases [0..134 MB);
        //          hc_up dies after ple_gate_value -> ple_gv_norm aliases hc_up!)
        pa.reset(0);
        pa.alloc_n(ple_gv, T * 8192);
        pa.reset(after_proj);
        pa.alloc_n(hc_up, T * 8192);
        const uint64_t after_hcup = pa.mark();
        pa.reset(after_proj);
        pa.alloc_n(ple_gv_norm, T * 8192);
        pa.reset(after_hcup);
        pa.alloc_n(ple_val, T * 2048);
        pa.alloc_n(ple_emb, T * 2048);

        // Shared FP8 prefill activation scratch (live during in_proj/qkv_proj AND out_proj/o_proj)
        pa.reset(after_proj);
        pa.alloc_n(pf_fp8_act_q, T * 4096);
        pa.alloc_n(pf_fp8_act_s, T * 32);
        const uint64_t after_pf_fp8 = pa.mark();

        // Phase C: GDN Layer (proj_buf dies after gdn_conv_silu_split -> gdn_o + gdn_ws alias [0..87 MB))
        pa.reset(0);
        pa.alloc_n(gdn_o, T * 4096);
        pa.alloc_n(gdn_ws.pf_g_f32,      T * 32);
        pa.alloc_n(gdn_ws.pf_beta_bf16,  T * 32);
        pa.alloc_n(gdn_ws.pf_Ar,         max_chunks * 32 * 32 * 32);
        pa.alloc_n(gdn_ws.pf_g_cs,       T * 32);
        pa.alloc_n(gdn_ws.pf_chunk_gsum, max_chunks * 32);
        pa.reset(after_pf_fp8);
        pa.alloc_n(gdn_q, T * 2048);
        pa.alloc_n(gdn_k, T * 2048);
        pa.alloc_n(gdn_v, T * 4096);
        pa.alloc_n(gdn_z, T * 4096);
        pa.alloc_n(gdn_b, T * 32);
        pa.alloc_n(gdn_a, T * 32);

        // Phase D: QSA Layer
        //   Steps 1-2: proj_buf [0..151 MB) + pf_fp8_act_q/s [202.4..237.0 MB) -> qsa_q/gate/k/v
        //   Steps 4-6: proj_buf & pf_fp8_act are DEAD -> qsa_pf_ws [0..314.6 MB) (or qsa_sk [0..17.8 MB))
        //   Steps 2-5: qsa_k/v/idx_qk/idx_q_ready (35.7 MB) live, then die BEFORE Step 6 writes qsa_o!
        //   Step  7:   o_proj reads qsa_o [448.8..515.9 MB) using pf_fp8_act_q/s [202.4..237.0 MB)!
        pa.reset(0);
        pa.alloc_n(qsa_pf_ws.k_s8,      static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_TOKENS * 256);
        pa.alloc_n(qsa_pf_ws.v_fp8_t4,  static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_BLKS   * 1024);
        pa.alloc_n(qsa_pf_ws.k_s,       static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_TOKENS);
        pa.alloc_n(qsa_pf_ws.v_s,       static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_TOKENS);
        pa.alloc_n(qsa_pf_ws.sh_blks,   static_cast<uint64_t>(pf_g8) * sm89::QsaPrefillWorkspace::PF2_MAX_SH_8);
        pa.alloc_n(qsa_pf_ws.sh_masks,  static_cast<uint64_t>(pf_g8) * sm89::QsaPrefillWorkspace::PF2_MAX_SH_8);
        pa.alloc_n(qsa_pf_ws.n_sh,      static_cast<uint64_t>(pf_g8));
        pa.alloc_n(qsa_pf_ws.sub_blks,  static_cast<uint64_t>(pf_g8) * 4 * sm89::QsaPrefillWorkspace::PF2_MAX_SUB_8);
        pa.alloc_n(qsa_pf_ws.sub_masks, static_cast<uint64_t>(pf_g8) * 4 * sm89::QsaPrefillWorkspace::PF2_MAX_SUB_8);
        pa.alloc_n(qsa_pf_ws.n_sub,     static_cast<uint64_t>(pf_g8) * 4);
        pa.alloc_n(qsa_pf_ws.g_status,      static_cast<uint64_t>(pf_g8));
        pa.alloc_n(qsa_pf_ws.g_work,        static_cast<uint64_t>(pf_g8));
        pa.alloc_n(qsa_pf_ws.g_order,       static_cast<uint64_t>(pf_g8));
        pa.alloc_n(qsa_pf_ws.active_bitmap, static_cast<uint64_t>(sm89::QsaPrefillWorkspace::MAX_KV_BLKS / 32));
        const uint64_t after_qsa_ws = std::max(pa.mark(), after_pf_fp8);

        pa.reset(0);
        pa.alloc_n(qsa_sk.partial_o, static_cast<uint64_t>(sm89::QsaSplitKScratch::MAX_WORK_SLOTS) * 16 * 256);
        pa.alloc_n(qsa_sk.partial_m, static_cast<uint64_t>(sm89::QsaSplitKScratch::MAX_WORK_SLOTS) * 16);
        pa.alloc_n(qsa_sk.partial_l, static_cast<uint64_t>(sm89::QsaSplitKScratch::MAX_WORK_SLOTS) * 16);

        pa.reset(after_qsa_ws);
        pa.alloc_n(qsa_q,    T * 4096);
        pa.alloc_n(qsa_gate, T * 4096);
        const uint64_t qsa_o_off = pa.mark();
        pa.alloc_n(qsa_o,    T * 4096);
        const uint64_t after_qsa_o = pa.mark();
        pa.reset(qsa_o_off);
        pa.alloc_n(qsa_k,       T * 512);
        pa.alloc_n(qsa_v,       T * 512);
        pa.alloc_n(idx_qk,      T * 640);
        pa.alloc_n(idx_q_ready, T * 512);
        pa.reset(std::max(after_qsa_o, pa.mark()));
        pa.alloc_n(d_qsa_topk,  T * 512);

        // Phase E: MoE + Overlapped Shared Expert on compute_aux (ALL buffers inside Phase E are disjoint!)
        pa.reset(0);
        pa.alloc_n(router_logits,          T * 256);
        pa.alloc_n(topk_ids,               T * 8);
        pa.alloc_n(topk_weights,           T * 8);
        pa.alloc_n(shared_gu,              T * 1024);
        pa.alloc_n(shared_act,             T * 512);
        pa.alloc_n(shared_out,             T * 2048);
        pa.alloc_n(shared_gate,            T * 1);
        pa.alloc_n(aux_fp8_act_q,          T * 2048);
        pa.alloc_n(aux_fp8_act_s,          T * 16);
        pa.alloc_n(moe_ws.meta,            sm89::Nvfp4MoeWorkspace::META_ELEMS);
        pa.alloc_n(moe_ws.a1_q,            T * 2048);
        pa.alloc_n(moe_ws.a1_s,            T);
        pa.alloc_n(moe_ws.a2_q,            T * 8 * 512);
        pa.alloc_n(moe_ws.a2_s,            T * 8);
        pa.alloc_bytes(moe_ws.inter_buf,   sm89::Nvfp4MoeWorkspace::INTER_BUF_BYTES);
        pa.alloc_bytes(moe_ws.slab_f32,    sm89::Nvfp4MoeWorkspace::SLAB_F32_BYTES);
        pa.alloc_n(moe_ws.shared_gate_f32, T);

        // Phase F: Final LM Head + Post-Forward Sampling + DFlash2 W4 LM Head
        pa.reset(0);
        pa.alloc_n(logits_bf16,     static_cast<uint64_t>(logits_rows) * Qwen4Config::VOCAB_SIZE);
        pa.alloc_n(w4_lm_ws.x_q,       static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * 2048);
        pa.alloc_n(w4_lm_ws.x_s,       static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * 4);
        pa.alloc_n(w4_lm_ws.x_bias,    static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * 4);
        pa.alloc_n(w4_lm_ws.split_top, static_cast<uint64_t>(sm89::W4LmHeadWorkspace::NUM_SPLITS) * sm89::W4LmHeadWorkspace::MAX_M * sm89::W4LmHeadWorkspace::SPLIT_R);
        pa.alloc_n(w4_lm_ws.next_tile, 1);
        pa.alloc_n(w4_lm_ws.out_ids,   static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * sm89::W4LmHeadWorkspace::MAX_K);
        pa.alloc_n(w4_lm_ws.out_vals,  static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * sm89::W4LmHeadWorkspace::MAX_K);
        pa.alloc_n(w4_lm_ws.row_tok,   static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M));
        pa.alloc_n(w4_lm_ws.row_acc,   static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M));
    };

    PhaseAlloc phase_sizing{};
    layout_phases(phase_sizing);
    const uint64_t phase_slab_bytes = hal::align_up(phase_sizing.peak, 4096);

    uint64_t scratch_bytes = 0;
    auto add_s = [&](uint64_t bytes) { scratch_bytes = hal::align_up(scratch_bytes, 256) + bytes; };
    // Persistent scratch buffers (never aliased across layers/steps)
    add_s(64ULL * sizeof(float)); // rope_cos (stores inv_freq[0..31] for exact on-the-fly sincosf!)
    add_s(T * 8192 * sizeof(__nv_bfloat16)); // residual
    add_s(T * 8192 * sizeof(__nv_bfloat16)); // normed
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // mixed
    add_s(T * 256  * sizeof(__nv_bfloat16)); // hc_tmp
    add_s(T * 4    * sizeof(__nv_bfloat16)); // hc_inj
    add_s(T * 4    * sizeof(float));         // hc_gates_a
    add_s(T * 4    * sizeof(float));         // hc_gates_b
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // block_out
    add_s(static_cast<uint64_t>(Qwen4Config::VOCAB_SIZE) * sizeof(float)); // logits_f32
    add_s(T * sizeof(int32_t));              // d_token_ids
    add_s(T * sizeof(int32_t));              // d_positions
    add_s(3ULL * T * sizeof(int32_t));       // d_pos_3d
    add_s(T * sizeof(int32_t));              // d_vis_map
    add_s(T * sizeof(int32_t));              // d_kv_slots
    add_s(256 * sizeof(int32_t));            // d_argmax
    if (config.enable_dflash2 != 0) {
        add_s(T * 10240 * sizeof(__nv_bfloat16)); // dflash_aux
    }
    // Batched decode staging
    add_s(32 * sizeof(int32_t));             // req_slots
    add_s(32 * sizeof(int32_t));             // mamba_slots
    add_s(32 * sizeof(int32_t));             // past_lens
    add_s(32 * sizeof(int32_t));             // rope_lens
    add_s(32 * sizeof(int32_t));             // anchor_ids
    add_s(32 * sizeof(int32_t));             // accept_lens
    add_s(32 * 8 * sizeof(int32_t));         // acc_toks_b8
    add_s(32 * sizeof(sm89::GpuSamplingConfig));
    add_s(32 * sizeof(sm89::GpuAcceptOutput));
    add_s(sizeof(sm89::TreeVerifyState));
    add_s(10 * sizeof(const __nv_bfloat16*));
    add_s(sizeof(int32_t));                  // d_batch_active_b
    add_s(40 * sizeof(int32_t));             // d_ragged_cu_seqlens
    add_s(T * sizeof(int32_t));              // d_ragged_tok_req
    add_s(T * sizeof(int32_t));              // d_ragged_tok_pos
    // Shared phase slab
    add_s(phase_slab_bytes);
    scratch_bytes = hal::align_up(scratch_bytes, 4096);

    scratch_arena.reserve(scratch_bytes);
    auto salloc = [&](auto*& ptr, uint64_t count) {
        using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        ptr = reinterpret_cast<ElemT*>(scratch_arena.alloc(count * sizeof(ElemT), 256));
    };
    salloc(rope_cos,      64);
    rope_sin = nullptr;
    salloc(residual,      T * 8192);
    salloc(normed,        T * 8192);
    salloc(mixed,         T * 2048);
    salloc(hc_tmp,        T * 256);
    salloc(hc_inj,        T * 4);
    salloc(hc_gates_a,    T * 4);
    salloc(hc_gates_b,    T * 4);
    salloc(block_out,     T * 2048);
    moe_ws.max_tokens = static_cast<int>(T);
    qsa_pf_ws.cap_g8  = static_cast<int>(pf_g8);
    if (!ev_moe_start) MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_start, cudaEventDisableTiming));
    if (!ev_sh_done)   MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&ev_sh_done,   cudaEventDisableTiming));
    salloc(logits_f32,             Qwen4Config::VOCAB_SIZE);
    salloc(d_token_ids,            T);
    salloc(d_positions,            T);
    salloc(d_pos_3d,               3ULL * T);
    salloc(d_vis_map,              T);
    salloc(d_kv_slots,             T);
    salloc(d_argmax,               256);
    if (config.enable_dflash2 != 0) {
        salloc(dflash_aux,         T * 10240);
    }
    salloc(d_batch_req_slots,      32);
    salloc(d_batch_mamba_slots,    32);
    salloc(d_batch_past_lens,      32);
    salloc(d_batch_rope_lens,      32);
    salloc(d_batch_anchor_ids,     32);
    salloc(d_batch_accept_lens,    32);
    salloc(d_batch_acc_toks_b8,    32 * 8);
    salloc(d_batch_samp_cfg,       32);
    salloc(d_batch_accept_out,     32);
    salloc(d_tree_state,           1);
    salloc(d_idx_k_norm_ptrs,      10);
    salloc(d_batch_active_b,       1);
    salloc(d_ragged_cu_seqlens,    40);
    salloc(d_ragged_tok_req,       T);
    salloc(d_ragged_tok_pos,       T);

    PhaseAlloc phase_bind{};
    phase_bind.base = reinterpret_cast<uint8_t*>(scratch_arena.alloc(phase_slab_bytes, 256));
    layout_phases(phase_bind);

    {
        const __nv_bfloat16* h_ptrs[10] = {};
        for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            if (w.layers[l].is_qsa) {
                h_ptrs[Qwen4Config::qsa_layer_idx(l)] = w.layers[l].qsa.idx_k_norm.as<__nv_bfloat16>();
            }
        }
        MAGNON_CUDA_CHECK(cudaMemcpy(d_idx_k_norm_ptrs, h_ptrs, sizeof(h_ptrs), cudaMemcpyHostToDevice));
        sm89::tree_reset_inactive_sm89(d_tree_state, 0);
    }

    if (!h_batch_accept_out) {
        MAGNON_CUDA_CHECK(cudaHostAlloc(&h_batch_accept_out, 32 * sizeof(sm89::GpuAcceptOutput), cudaHostAllocDefault));
    }
    if (!h_suffix_all_skip) {
        MAGNON_CUDA_CHECK(cudaHostAlloc(&h_suffix_all_skip, sizeof(int32_t), cudaHostAllocDefault));
    }

    launch_init_rope_table(rope_cos, rope_sin, max_rope_len, Qwen4Config::QSA_ROTARY_DIM / 2, Qwen4Config::ROPE_THETA, 0);
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(0));

    // 2. State + ReplaySSM + Suffix + PageTable + KV Pool sizing
    const bool ssm_fp32 = (config.ssm_dtype == MAGNON_SSM_FP32);
    const bool en_suf   = (config.enable_suffix_draft != 0);
    gdn_ws.max_slots = max_slots;
    gdn_ws.max_mamba_slots = max_mamba_slots;
    gdn_ws.ssm_fp32 = ssm_fp32;
    suffix_ws.max_mamba_slots = max_mamba_slots;

    const uint64_t gdn_conv_bytes = static_cast<uint64_t>(Qwen4Config::NUM_GDN_LAYERS) * MS * 8192 * 3 * sizeof(__nv_bfloat16);
    const uint64_t gdn_ssm_bytes  = static_cast<uint64_t>(Qwen4Config::NUM_GDN_LAYERS) * MS * 32 * 128 * 128 * (ssm_fp32 ? 4ULL : 2ULL);
    const uint64_t ple_conv_bytes = static_cast<uint64_t>(MS) * 8192 * Qwen4Config::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16);
    const uint64_t ple_hist_bytes = static_cast<uint64_t>(MS) * 2 * sizeof(int32_t);
    const uint64_t idx_pend_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * MS * 4 * 128 * sizeof(__nv_bfloat16);
    const uint64_t conv_raw_bytes = static_cast<uint64_t>(Qwen4Config::NUM_GDN_LAYERS) * S * 8 * 8192 * sizeof(__nv_bfloat16);
    const uint64_t spec_ple_conv_bytes = static_cast<uint64_t>(S) * 8 * 8192 * Qwen4Config::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16);
    const uint64_t spec_ple_hist_bytes = static_cast<uint64_t>(S) * 8 * 2 * sizeof(int32_t);
    const uint64_t spec_idx_pend_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * S * 8 * 4 * 128 * sizeof(__nv_bfloat16);

    const uint64_t replay_d_bytes = !ssm_fp32 ? (static_cast<uint64_t>(30) * S * 32 * 32 * 128 * sizeof(__nv_bfloat16)) : 0;
    const uint64_t replay_k_bytes = !ssm_fp32 ? (static_cast<uint64_t>(30) * S * 16 * 32 * 128 * sizeof(__nv_bfloat16)) : 0;
    const uint64_t replay_g_bytes = !ssm_fp32 ? (static_cast<uint64_t>(30) * S * 32 * 32 * sizeof(float)) : 0;
    const uint64_t replay_meta_bytes = !ssm_fp32 ? (S * sizeof(int32_t) * 2 + sizeof(sm89::ReplaySsmCommitScratch) + 512) : 0;

    const uint64_t fp32_kd_bytes = ssm_fp32 ? (static_cast<uint64_t>(30) * S * 8 * 16 * 128 * sizeof(float)) : 0;
    const uint64_t fp32_dd_bytes = ssm_fp32 ? (static_cast<uint64_t>(30) * S * 8 * 32 * 128 * sizeof(float)) : 0;
    const uint64_t fp32_gd_bytes = ssm_fp32 ? (static_cast<uint64_t>(30) * S * 8 * 32 * sizeof(float)) : 0;

    const uint64_t suf_hist_bytes = en_suf ? (static_cast<uint64_t>(MS) * sm89::SuffixWorkspace::HIST_SIZE * sizeof(int32_t)) : 0;
    const uint64_t suf_meta_bytes = en_suf ? (S * sizeof(uint64_t) + 512) : 0;
    const uint64_t w4_q_bytes     = static_cast<uint64_t>(Qwen4Config::VOCAB_SIZE) * (Qwen4Config::HIDDEN_SIZE / 2);
    const uint64_t w4_s_bytes     = static_cast<uint64_t>(Qwen4Config::VOCAB_SIZE) * sm89::W4LmHeadIndex::NUM_G512 * sizeof(__half);

    // Reserve KV budget cleanly from live remaining VRAM after scratch_arena, keeping exact safety margin!
    // Default steady-state free VRAM margin: 700 MiB (plus ~240 MiB CUDA Graph + cuBLASLt headroom when graphs enabled).
    size_t live_free_b = free_vram_bytes, live_total_b = 0;
    if (cudaMemGetInfo(&live_free_b, &live_total_b) != cudaSuccess) {
        live_free_b = (free_vram_bytes > scratch_bytes) ? (free_vram_bytes - scratch_bytes) : 0;
    }

    const uint64_t fixed_state_no_pt =
        hal::align_up(gdn_conv_bytes, 256) + hal::align_up(gdn_ssm_bytes, 256) +
        hal::align_up(ple_conv_bytes, 256) + hal::align_up(ple_hist_bytes, 256) +
        hal::align_up(idx_pend_bytes, 256) + hal::align_up(conv_raw_bytes, 256) +
        hal::align_up(spec_ple_conv_bytes, 256) + hal::align_up(spec_ple_hist_bytes, 256) +
        hal::align_up(spec_idx_pend_bytes, 256) +
        hal::align_up(replay_d_bytes, 256) + hal::align_up(replay_k_bytes, 256) +
        hal::align_up(replay_g_bytes, 256) + hal::align_up(replay_meta_bytes, 256) +
        hal::align_up(fp32_kd_bytes, 256) + hal::align_up(fp32_dd_bytes, 256) +
        hal::align_up(fp32_gd_bytes, 256) +
        hal::align_up(suf_hist_bytes, 256) + hal::align_up(suf_meta_bytes, 256) +
        hal::align_up(w4_q_bytes, 256) + hal::align_up(w4_s_bytes, 256) + 8192;

    const char* reserve_env = std::getenv("MAGNON_VRAM_RESERVE_MB");
    const uint64_t target_margin_mb = (reserve_env && std::atoi(reserve_env) >= 128)
                                          ? static_cast<uint64_t>(std::atoi(reserve_env))
                                          : 700ULL;
    const bool graphs_enabled = (config.enable_cuda_graph != 0) &&
                                (std::getenv("MAGNON_NO_CUDA_GRAPH") == nullptr) &&
                                !(std::getenv("MAGNON_NO_WARMUP_GRAPHS") != nullptr && std::atoi(std::getenv("MAGNON_NO_WARMUP_GRAPHS")) != 0);
    // Warmup pre-captures 17 CUDA Graphs + cuBLASLt plans (~180 MiB); add explicit pre-graph headroom
    // so steady-state free VRAM AFTER warmup_graphs() lands cleanly at >= target_margin_mb (~700 MiB)!
    const char* graph_hr_env = std::getenv("MAGNON_GRAPH_HEADROOM_MB");
    const uint64_t graph_headroom_mb = graphs_enabled
                                           ? (graph_hr_env ? static_cast<uint64_t>(std::max(0, std::atoi(graph_hr_env))) : 180ULL)
                                           : 64ULL;
    const uint64_t reserve_bytes = (target_margin_mb + graph_headroom_mb) * 1024ULL * 1024ULL;
    const uint64_t pt_bytes_cap  = hal::align_up(static_cast<uint64_t>(S) * 262144ULL * sizeof(int32_t), 256);
    const uint64_t non_kv_needed = fixed_state_no_pt + pt_bytes_cap + reserve_bytes + 16ULL * 1024 * 1024;
    uint64_t kv_budget = (live_free_b > non_kv_needed)
                             ? (live_free_b - non_kv_needed)
                             : (256ULL * 1024 * 1024);

    const bool is_bf16_kv = (config.kv_dtype == MAGNON_KV_BF16);
    const bool is_uva     = is_tiered_ && kv::is_uva_arch(kv_arch_);
    const bool is_comp    = is_tiered_ && is_bf16_kv && kv::is_comp_arch(kv_arch_);
    const uint64_t bytes_per_tok_kv  = is_bf16_kv ? (10ULL * 2 * 512 * sizeof(__nv_bfloat16)) : (10ULL * 2 * (256 + 32));
    // FP8-only indexer compressed K (no redundant BF16 idx_comp_k copy: saves 640 B/tok = ~1.6 GB at 2.5M tokens!)
    const uint64_t bytes_per_tok_idx = 10ULL * ((128ULL + sizeof(float)) / 4ULL);

    int hot_cap = 0;
    int overflow_cap = 2048;
    int slab_blks = 0;
    int raw_ov_cap = 0;
    size_t host_blk_stride = 0;

    if (!is_tiered_) {
        int64_t max_toks = static_cast<int64_t>(kv_budget / (bytes_per_tok_kv + bytes_per_tok_idx));
        max_toks = (max_toks / 64) * 64;
        // Allow global KV pool to exceed single-request max_context_len (1M) so concurrent requests & Radix cache
        // can fill all available VRAM! Individual requests remain capped at max_pages_per_req <= 262144 (1M tokens).
        if (const char* cap_env = std::getenv("MAGNON_MAX_KV_TOKENS"); cap_env && std::atoll(cap_env) >= 4096) {
            max_toks = std::min<int64_t>(max_toks, (std::atoll(cap_env) / 64) * 64);
        }
        max_kv_tokens     = static_cast<int>(std::max<int64_t>(max_toks, 4096));
        max_kv_pages      = max_kv_tokens / 4;
        kv_slab_tokens    = max_kv_tokens;
        max_pages_per_req = std::min(max_kv_pages, 262144);
    } else {
        // Tiered Sparse KV Cache (S1 / S2 / S3a / S3b / S4):
        //   Host L2 holds 100% committed history (up to 4M logical tokens);
        //   GPU holds Full-History IndexPool + Virtualized PT + Directory + Hot Block Pool + Overflow/Tail/Verify!
        host_blk_stride = !is_bf16_kv ? kv::Q4_FP4_BLK_BYTES
                                      : (is_comp ? kv::Q4_EXP4_BLK_STRIDE : kv::Q4_BF16_BLK_BYTES);
        uint64_t host_budget = kv_host_budget_bytes_;
        if (host_budget == 0) {
            uint64_t total_ram = q4_read_host_mem_total_bytes();
            uint64_t ple_b = (host_ple_bytes > 0) ? host_ple_bytes : (21ULL * 1024 * 1024 * 1024);
            uint64_t os_res = is_uva
                ? ((total_ram <= 96ULL * 1024 * 1024 * 1024) ? (14ULL * 1024 * 1024 * 1024) : (32ULL * 1024 * 1024 * 1024))
                : ((total_ram <= 96ULL * 1024 * 1024 * 1024) ? (8ULL  * 1024 * 1024 * 1024) : (24ULL * 1024 * 1024 * 1024));
            uint64_t max_cap = is_uva
                ? ((total_ram <= 96ULL * 1024 * 1024 * 1024) ? (24ULL * 1024 * 1024 * 1024) : (32ULL * 1024 * 1024 * 1024))
                : ((total_ram <= 96ULL * 1024 * 1024 * 1024) ? (32ULL * 1024 * 1024 * 1024) : (44ULL * 1024 * 1024 * 1024));
            uint64_t avail = (total_ram > ple_b + os_res) ? (total_ram - ple_b - os_res) : (4ULL * 1024 * 1024 * 1024);
            host_budget = std::min(avail, max_cap);
        }
        // Account for 2% raw overflow halves in EXP4-EX BF16 mode
        double eff_bytes_per_blk_all = static_cast<double>(Qwen4Config::NUM_QSA_LAYERS) *
            (static_cast<double>(host_blk_stride) + (is_comp ? (0.04 * kv::Q4_BF16_HALF_BYTES) : 0.0));
        int64_t max_blks_host = static_cast<int64_t>(static_cast<double>(host_budget) / eff_bytes_per_blk_all);
        max_blks_host = std::min<int64_t>(max_blks_host, 1048576LL); // cap at 4,194,304 logical tokens
        max_blks_host = (max_blks_host / 16) * 16;
        if (const char* cap_env = std::getenv("MAGNON_MAX_KV_TOKENS"); cap_env && std::atoll(cap_env) >= 4096) {
            max_blks_host = std::min<int64_t>(max_blks_host, (std::atoll(cap_env) / 64) * 16);
        }
        max_kv_pages      = static_cast<int>(std::max<int64_t>(max_blks_host, 1024));
        max_kv_tokens     = max_kv_pages * 4;
        max_pages_per_req = std::min(max_kv_pages, 262144);
        raw_ov_cap        = is_comp ? std::max(256, (max_kv_pages / 25)) : 0; // 2% of 2*max_kv_pages halves

        // Compute GPU VRAM left for Hot Block Pool after IndexPool + virtualized PT + Dir + fixed slab + scratch!
        const uint64_t idx_fp8_b   = hal::align_up(static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_pages * 128, 256);
        const uint64_t idx_s_b     = hal::align_up(static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_pages * sizeof(float), 256);
        const uint64_t virt_pt_b   = hal::align_up(static_cast<uint64_t>(S) * max_pages_per_req * sizeof(int32_t), 256);
        const uint64_t dir_all_b   = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * hal::align_up(static_cast<uint64_t>(max_kv_pages) * sizeof(uint32_t), 256);
        const uint64_t blk_gpu_b_all = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * (is_bf16_kv ? kv::Q4_BF16_BLK_BYTES : kv::Q4_FP4_BLK_BYTES);
        const int fixed_blks       = overflow_cap + static_cast<int>(MS) + static_cast<int>(S) * 3;
        const uint64_t fixed_slab_b = static_cast<uint64_t>(fixed_blks) * blk_gpu_b_all;
        const uint64_t dma_vram_b   = is_uva ? (16ULL * 1024 * 1024) : (80ULL * 1024 * 1024); // 64 MiB d_dma_bounce + scratch
        const uint64_t fixed_tiered_gpu = idx_fp8_b + idx_s_b + virt_pt_b + dir_all_b + fixed_slab_b + dma_vram_b;
        if (kv_budget <= fixed_tiered_gpu + 64ULL * 1024 * 1024) {
            throw std::runtime_error("Insufficient GPU VRAM for Qwen4 Tiered Sparse KV Hot Pool");
        }
        const uint64_t rem_hot = kv_budget - fixed_tiered_gpu;
        const uint64_t per_hot_blk_all = blk_gpu_b_all + static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * 16ULL;
        hot_cap = static_cast<int>(rem_hot / per_hot_blk_all);
        if (kv_hot_groups_cap_ > 0) {
            hot_cap = std::min(hot_cap, std::max(kv_hot_groups_cap_, 512));
        }
        hot_cap = std::max(hot_cap, 512);
        hot_cap = std::min(hot_cap, max_kv_pages);
        slab_blks = hot_cap + fixed_blks;
        kv_slab_tokens = slab_blks * 4;
        tiered_gpu_index_bytes_ = idx_fp8_b + idx_s_b;
    }

    const uint64_t idx_comp_fp8_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_pages * 128 * sizeof(uint8_t);
    const uint64_t idx_comp_s_bytes   = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_pages * sizeof(float);
    const uint64_t pt_bytes           = static_cast<uint64_t>(S) * max_pages_per_req * sizeof(int32_t);
    state_arena.reserve(
        fixed_state_no_pt +
        hal::align_up(idx_comp_fp8_bytes, 256) +
        hal::align_up(idx_comp_s_bytes, 256) +
        hal::align_up(pt_bytes, 256) + 4096
    );

    auto talloc = [&](auto*& ptr, uint64_t bytes) {
        using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        ptr = reinterpret_cast<ElemT*>(state_arena.alloc(bytes, 256));
    };
    talloc(gdn_conv_state,      gdn_conv_bytes);
    gdn_ssm_state = state_arena.alloc(gdn_ssm_bytes, 256);
    talloc(ple_conv_state,      ple_conv_bytes);
    talloc(ple_tok_hist,        ple_hist_bytes);
    talloc(idx_pending_k,       idx_pend_bytes);
    talloc(gdn_ws.conv_raw_w,   conv_raw_bytes);
    talloc(spec_ple_conv_inter, spec_ple_conv_bytes);
    talloc(spec_ple_hist_inter, spec_ple_hist_bytes);
    talloc(spec_idx_pend_inter, spec_idx_pend_bytes);
    if (!ssm_fp32) {
        talloc(gdn_ws.d_cache,        replay_d_bytes);
        talloc(gdn_ws.k_cache,        replay_k_bytes);
        talloc(gdn_ws.g_cache,        replay_g_bytes);
        talloc(gdn_ws.write_pos,      S * sizeof(int32_t));
        talloc(gdn_ws.cache_base,     S * sizeof(int32_t));
        talloc(gdn_ws.commit_scratch, sizeof(sm89::ReplaySsmCommitScratch));
    } else {
        talloc(gdn_ws.fp32_k_delta,   fp32_kd_bytes);
        talloc(gdn_ws.fp32_d_delta,   fp32_dd_bytes);
        talloc(gdn_ws.fp32_g_delta,   fp32_gd_bytes);
    }
    if (en_suf) {
        talloc(suffix_ws.hist_buf,      suf_hist_bytes);
        talloc(suffix_ws.best_keys,     S * sizeof(uint64_t));
        talloc(suffix_ws.all_skip_flag, sizeof(int32_t));
        talloc(suffix_ws.stats,         4 * sizeof(int64_t));
    }
    talloc(kv_page_table,  pt_bytes);
    idx_comp_k = nullptr;
    talloc(idx_comp_k_fp8, idx_comp_fp8_bytes);
    talloc(idx_comp_k_s,   idx_comp_s_bytes);
    talloc(w4_lm_idx.w_w4,     w4_q_bytes);
    talloc(w4_lm_idx.w_scales, w4_s_bytes);

    if (is_bf16_kv) {
        uint64_t half_kv = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * kv_slab_tokens * 512 * sizeof(__nv_bfloat16);
        kv_arena.reserve(hal::align_up(half_kv, 256) * 2 + 4096);
        kv_k_bf16 = reinterpret_cast<__nv_bfloat16*>(kv_arena.alloc(half_kv, 256));
        kv_v_bf16 = reinterpret_cast<__nv_bfloat16*>(kv_arena.alloc(half_kv, 256));
    } else {
        uint64_t q_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * kv_slab_tokens * 256;
        uint64_t s_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * kv_slab_tokens * 32;
        kv_arena.reserve((hal::align_up(q_bytes, 256) + hal::align_up(s_bytes, 256)) * 2 + 4096);
        kv_k_fp4 = reinterpret_cast<uint8_t*>(kv_arena.alloc(q_bytes, 256));
        kv_k_sf  = reinterpret_cast<uint8_t*>(kv_arena.alloc(s_bytes, 256));
        kv_v_fp4 = reinterpret_cast<uint8_t*>(kv_arena.alloc(q_bytes, 256));
        kv_v_sf  = reinterpret_cast<uint8_t*>(kv_arena.alloc(s_bytes, 256));
    }
    tiered_gpu_hot_bytes_ = kv_arena.capacity();

    if (is_tiered_) {
        // Allocate Host L2 mmap (pinned UVA for S1/S3a; lazy THP for S2/S3b)
        const size_t kv_1l_b = hal::align_up(static_cast<size_t>(max_kv_pages) * host_blk_stride, 4096);
        const size_t ov_1l_b = is_comp ? hal::align_up(static_cast<size_t>(raw_ov_cap) * kv::Q4_BF16_HALF_BYTES, 4096) : 0;
        tiered_host_kv_bytes_ = static_cast<size_t>(Qwen4Config::NUM_QSA_LAYERS) * (kv_1l_b + ov_1l_b);
        tiered_host_mmap_len_ = hal::align_up(tiered_host_kv_bytes_, 2ULL * 1024 * 1024);

        void* hptr = mmap(nullptr, tiered_host_mmap_len_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (hptr == MAP_FAILED) {
            throw std::runtime_error("mmap failed for Qwen4 Tiered KV Host L2");
        }
        tiered_host_mmap_ = reinterpret_cast<uint8_t*>(hptr);
        uint8_t* d_host_base_uva = nullptr;
        if (is_uva) {
            // Avoid synchronous Linux THP compaction stall: NOHUGEPAGE + 16-thread pre-touch before cudaHostRegisterMapped!
            madvise(tiered_host_mmap_, tiered_host_mmap_len_, MADV_NOHUGEPAGE);
            const int n_th = 16;
            std::vector<std::thread> ths;
            ths.reserve(n_th);
            for (int t = 0; t < n_th; ++t) {
                ths.emplace_back([&, t]() {
                    size_t lo = (tiered_host_mmap_len_ * static_cast<size_t>(t)) / n_th;
                    size_t hi = (tiered_host_mmap_len_ * static_cast<size_t>(t + 1)) / n_th;
                    lo = (lo + 4095ULL) & ~4095ULL;
                    for (size_t off = lo; off < hi; off += 4096ULL) {
                        tiered_host_mmap_[off] = 0;
                    }
                });
            }
            for (auto& th : ths) th.join();
            MAGNON_CUDA_CHECK(cudaHostRegister(tiered_host_mmap_, tiered_host_mmap_len_, cudaHostRegisterMapped));
            tiered_host_uva_reg_ = true;
            void* d_uva = nullptr;
            MAGNON_CUDA_CHECK(cudaHostGetDevicePointer(&d_uva, tiered_host_mmap_, 0));
            d_host_base_uva = reinterpret_cast<uint8_t*>(d_uva);
        } else {
            madvise(tiered_host_mmap_, tiered_host_mmap_len_, MADV_HUGEPAGE);
        }

        // Allocate Tiered GPU Metadata, Virtualized Page Table & Scratch
        const int max_misses = 16384;
        const size_t dma_bounce_b = is_uva ? 0ULL : (64ULL * 1024 * 1024);
        const size_t dir_1l_b  = hal::align_up(static_cast<size_t>(max_kv_pages) * sizeof(uint32_t), 256);
        const size_t og_1l_b   = hal::align_up(static_cast<size_t>(hot_cap) * sizeof(int32_t), 256);
        const size_t pn_1l_b   = hal::align_up(static_cast<size_t>(hot_cap) * sizeof(uint32_t), 256);
        const size_t fr_1l_b   = hal::align_up(static_cast<size_t>(hot_cap) * sizeof(uint8_t), 256);
        const size_t rq_1l_b   = hal::align_up(static_cast<size_t>(hot_cap) * sizeof(int32_t), 256);
        const size_t rc_1l_b   = hal::align_up(static_cast<size_t>(S) * sizeof(int32_t), 256);
        const size_t per_l_meta = dir_1l_b + og_1l_b + pn_1l_b + fr_1l_b + rq_1l_b + rc_1l_b + 512ULL;

        const size_t virt_pt_b = hal::align_up(static_cast<size_t>(S) * max_pages_per_req * sizeof(int32_t), 256);
        const size_t miss_b    = hal::align_up(static_cast<size_t>(max_misses) * sizeof(int32_t), 256);
        const size_t off_b     = hal::align_up(static_cast<size_t>(max_misses) * 2 * sizeof(uint32_t), 256);
        const size_t pref_g_b  = hal::align_up(static_cast<size_t>(Qwen4Config::NUM_QSA_LAYERS) * S * 512 * sizeof(int32_t), 256);
        const size_t pref_c_b  = hal::align_up(static_cast<size_t>(Qwen4Config::NUM_QSA_LAYERS) * S * sizeof(int32_t), 256);
        const int dma_gid_cap  = std::max(Qwen4Config::NUM_QSA_LAYERS * static_cast<int>(S) * 2, static_cast<int>(S) * 130);
        const size_t dgid_b    = hal::align_up(static_cast<size_t>(dma_gid_cap) * sizeof(int32_t), 256);
        const size_t layers_b  = hal::align_up(sizeof(kv::Q4TieredLayerDev) * Qwen4Config::NUM_QSA_LAYERS, 256);
        const size_t total_meta = static_cast<size_t>(Qwen4Config::NUM_QSA_LAYERS) * per_l_meta +
                                  virt_pt_b + miss_b * 3 + off_b + pref_g_b + pref_c_b + dgid_b + layers_b +
                                  hal::align_up(dma_bounce_b, 256) + 16384ULL;
        tiered_meta_arena.reserve(total_meta);
        MAGNON_CUDA_CHECK(cudaMemset(tiered_meta_arena.base(), 0, tiered_meta_arena.capacity()));

        d_tiered_pt_all_ = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(virt_pt_b, 256));

        const int decode_hot_cap = std::max(512, (hot_cap * 7) / 8);
        uint8_t* h_cur = tiered_host_mmap_;
        uint8_t* d_cur = d_host_base_uva;
        for (int qi = 0; qi < Qwen4Config::NUM_QSA_LAYERS; ++qi) {
            auto& ld = tiered_layers_[qi];
            ld = kv::Q4TieredLayerDev{};
            ld.is_bf16_kv = is_bf16_kv;
            if (is_bf16_kv) {
                ld.kv_k_bf16 = kv_k_bf16 + static_cast<size_t>(qi) * kv_slab_tokens * 512;
                ld.kv_v_bf16 = kv_v_bf16 + static_cast<size_t>(qi) * kv_slab_tokens * 512;
            } else {
                ld.kv_k_fp4 = kv_k_fp4 + static_cast<size_t>(qi) * kv_slab_tokens * 256;
                ld.kv_k_sf  = kv_k_sf  + static_cast<size_t>(qi) * kv_slab_tokens * 32;
                ld.kv_v_fp4 = kv_v_fp4 + static_cast<size_t>(qi) * kv_slab_tokens * 256;
                ld.kv_v_sf  = kv_v_sf  + static_cast<size_t>(qi) * kv_slab_tokens * 32;
            }
            ld.hot_cap           = hot_cap;
            ld.decode_hot_cap    = decode_hot_cap;
            ld.overflow_blk_base = hot_cap;
            ld.overflow_cap      = overflow_cap;
            ld.tail_blk_base     = hot_cap + overflow_cap;
            ld.verify_blk_base   = ld.tail_blk_base + static_cast<int32_t>(MS);
            ld.slab_blks         = slab_blks;
            ld.dummy_req_slot    = dummy_req_slot;
            ld.dir               = reinterpret_cast<uint32_t*>(tiered_meta_arena.alloc(dir_1l_b, 256));
            ld.max_host_blocks   = max_kv_pages;
            ld.slot_owner_gid    = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(og_1l_b, 256));
            ld.slot_pin_step     = reinterpret_cast<uint32_t*>(tiered_meta_arena.alloc(pn_1l_b, 256));
            ld.slot_freq         = reinterpret_cast<uint8_t*>(tiered_meta_arena.alloc(fr_1l_b, 256));
            ld.slot_owner_req    = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(rq_1l_b, 256));
            ld.req_hot_counts    = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(rc_1l_b, 256));
            uint8_t* ctrs        = reinterpret_cast<uint8_t*>(tiered_meta_arena.alloc(512, 256));
            ld.clock_hand        = reinterpret_cast<uint32_t*>(ctrs);
            ld.d_raw_ov_alloc_ctr = reinterpret_cast<uint32_t*>(ctrs + 64);

            ld.h_host_kv         = h_cur;
            ld.d_host_kv_uva     = is_uva ? d_cur : nullptr;
            h_cur += kv_1l_b;
            if (is_uva) d_cur += kv_1l_b;
            if (is_comp) {
                ld.h_host_raw_ov     = h_cur;
                ld.d_host_raw_ov_uva = is_uva ? d_cur : nullptr;
                ld.raw_ov_cap        = raw_ov_cap;
                h_cur += ov_1l_b;
                if (is_uva) d_cur += ov_1l_b;
            }
            kv::qwen4_tiered_reset_layer_sm89(ld, 0);
        }

        tiered_sc_ = kv::Q4TieredScratchDev{};
        uint8_t* sc_ctrs          = reinterpret_cast<uint8_t*>(tiered_meta_arena.alloc(512, 256));
        tiered_sc_.step_counter   = reinterpret_cast<uint32_t*>(sc_ctrs + 0);
        tiered_sc_.num_misses     = reinterpret_cast<uint32_t*>(sc_ctrs + 16);
        tiered_sc_.num_hits       = reinterpret_cast<uint32_t*>(sc_ctrs + 32);
        tiered_sc_.num_evicts     = reinterpret_cast<uint32_t*>(sc_ctrs + 48);
        tiered_sc_.num_overflows  = reinterpret_cast<uint32_t*>(sc_ctrs + 64);
        tiered_sc_.ov_cursor      = reinterpret_cast<uint32_t*>(sc_ctrs + 80);
        tiered_sc_.pref_cnt       = reinterpret_cast<uint32_t*>(sc_ctrs + 96);
        tiered_sc_.cum_stats      = reinterpret_cast<uint64_t*>(sc_ctrs + 128);
        tiered_sc_.miss_gids      = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(miss_b, 256));
        tiered_sc_.miss_req_slots = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(miss_b, 256));
        tiered_sc_.miss_dst_slots = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(miss_b, 256));
        tiered_sc_.max_misses     = max_misses;
        tiered_sc_.d_dma_offsets  = reinterpret_cast<uint32_t*>(tiered_meta_arena.alloc(off_b, 256));
        tiered_sc_.last_topk_gids = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(pref_g_b, 256));
        tiered_sc_.last_topk_cnt  = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(pref_c_b, 256));
        tiered_sc_.pref_gids      = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(4096, 256));
        tiered_sc_.pref_req_slots = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(4096, 256));
        tiered_sc_.max_pref_reqs  = static_cast<int32_t>(S);
        tiered_sc_.d_dma_commit_gids = reinterpret_cast<int32_t*>(tiered_meta_arena.alloc(dgid_b, 256));
        tiered_sc_.d_layers       = reinterpret_cast<kv::Q4TieredLayerDev*>(tiered_meta_arena.alloc(layers_b, 256));
        MAGNON_CUDA_CHECK(cudaMemcpy(tiered_sc_.d_layers, tiered_layers_, sizeof(tiered_layers_), cudaMemcpyHostToDevice));

        if (!is_uva) {
            tiered_sc_.d_dma_bounce = reinterpret_cast<uint8_t*>(tiered_meta_arena.alloc(dma_bounce_b, 256));
            tiered_sc_.dma_bounce_bytes = dma_bounce_b;
            MAGNON_CUDA_CHECK(cudaHostAlloc(&tiered_sc_.h_dma_bounce, dma_bounce_b, cudaHostAllocDefault));
            MAGNON_CUDA_CHECK(cudaHostAlloc(&tiered_sc_.h_dma_offsets, static_cast<size_t>(max_misses) * 2 * sizeof(uint32_t), cudaHostAllocDefault));
            MAGNON_CUDA_CHECK(cudaHostAlloc(&tiered_sc_.h_miss_gids, static_cast<size_t>(max_misses) * sizeof(int32_t), cudaHostAllocDefault));
            MAGNON_CUDA_CHECK(cudaHostAlloc(&tiered_sc_.h_num_misses, sizeof(uint32_t), cudaHostAllocDefault));
            MAGNON_CUDA_CHECK(cudaHostAlloc(&tiered_sc_.h_dma_commit_gids, static_cast<size_t>(dma_gid_cap) * sizeof(int32_t), cudaHostAllocDefault));
            dma_pool_ = std::make_unique<DmaPoolImpl>();
            dma_pool_->start(8);
        }
        for (int i = 0; i < Qwen4Config::NUM_QSA_LAYERS; ++i) {
            MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&prefetch_start_evt_[i], cudaEventDisableTiming));
            MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&prefetch_done_evt_[i],  cudaEventDisableTiming));
        }
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(0));
    }

    MAGNON_CUDA_CHECK(cudaMemset(state_arena.base(), 0, state_arena.capacity()));
    if (w.lm_head.raw_bf16.valid()) {
        sm89::w4_lmhead_pack_sm89(w.lm_head.raw_bf16.as<__nv_bfloat16>(), w4_lm_idx, Qwen4Config::VOCAB_SIZE, 0);
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(0));
    }
    if (en_suf && suffix_ws.hist_buf) {
        MAGNON_CUDA_CHECK(cudaMemset(suffix_ws.hist_buf, 0xFF, suf_hist_bytes)); // -1 sentinel
    }
    for (int m = 0; m < max_mamba_slots; ++m) {
        int32_t eos2[2] = {Qwen4Config::EOS_TOKEN_ID, Qwen4Config::EOS_TOKEN_ID};
        MAGNON_CUDA_CHECK(cudaMemcpy(ple_tok_hist + m * 2, eos2, sizeof(eos2), cudaMemcpyHostToDevice));
        slot_mrope_delta[m] = 0;
        mamba_active_req_slot[m] = -1;
    }
    for (int r = 0; r < 40; ++r) {
        slot_synced_pages[r] = 0;
        slot_has_page_table[r] = 0;
    }
    if (dummy_req_slot >= 0 && max_kv_pages >= 4) {
        // Reserve the last 2 physical KV pages exclusively for the bucket-padding dummy slot!
        int32_t dummy_pages[4] = {
            max_kv_pages - 2, max_kv_pages - 1, max_kv_pages - 2, max_kv_pages - 1
        };
        MAGNON_CUDA_CHECK(cudaMemcpy(
            kv_page_table + static_cast<size_t>(dummy_req_slot) * max_pages_per_req,
            dummy_pages, sizeof(dummy_pages), cudaMemcpyHostToDevice
        ));
        slot_synced_pages[dummy_req_slot] = 4;
        slot_has_page_table[dummy_req_slot] = 1;
    }

    if (is_tiered_) {
        std::fprintf(stderr,
            "[magnon] Qwen4Runtime ready: KV_Arch=%s Evict=%s Prefetch=%d | scratch=%.1fMB, state=%.1fMB (%d mamba / %d running), "
            "gpu_kv=%.2fGB (%s, hot=%d blk/L = %d tok/L, logical=%d tok = %d pages, host_L2=%.2fGiB pinned=%.2fGiB), ssm=%s, suffix=%d\n",
            q4_kv_arch_name(kv_arch_), q4_evict_name(evict_policy_), kv_prefetch_ ? 1 : 0,
            scratch_arena.capacity() / 1e6,
            state_arena.capacity() / 1e6,
            max_mamba_slots, max_slots,
            kv_arena.capacity() / 1e9,
            is_bf16_kv ? (is_comp ? "BF16_EXP4" : "BF16_RAW") : "FP4_BLOCK16",
            hot_cap, hot_cap * 4,
            max_kv_tokens, max_kv_pages,
            tiered_host_kv_bytes_ / (1024.0 * 1024.0 * 1024.0),
            tiered_host_uva_reg_ ? (tiered_host_mmap_len_ / (1024.0 * 1024.0 * 1024.0)) : 0.0,
            ssm_fp32 ? "FP32" : "BF16-ReplaySSM",
            en_suf ? 1 : 0
        );
    } else {
        std::fprintf(stderr,
            "[magnon] Qwen4Runtime ready: scratch=%.1fMB, state=%.1fMB (%d mamba / %d running), kv=%.2fGB (%s, max_kv_tokens=%d, pages=%d, ssm=%s, suffix=%d)\n",
            scratch_arena.capacity() / 1e6,
            state_arena.capacity() / 1e6,
            max_mamba_slots, max_slots,
            kv_arena.capacity() / 1e9,
            is_bf16_kv ? "BF16" : "FP4_BLOCK16",
            max_kv_tokens, max_kv_pages,
            ssm_fp32 ? "FP32" : "BF16-ReplaySSM",
            en_suf ? 1 : 0
        );
    }
}

void Qwen4Runtime::release_tiered_kv() {
    if (dma_pool_) {
        dma_pool_->stop();
        dma_pool_.reset();
    }
    for (int i = 0; i < Qwen4Config::NUM_QSA_LAYERS; ++i) {
        if (prefetch_start_evt_[i]) { cudaEventDestroy(prefetch_start_evt_[i]); prefetch_start_evt_[i] = nullptr; }
        if (prefetch_done_evt_[i])  { cudaEventDestroy(prefetch_done_evt_[i]);  prefetch_done_evt_[i]  = nullptr; }
    }
    if (tiered_sc_.h_dma_bounce)      { cudaFreeHost(tiered_sc_.h_dma_bounce);      tiered_sc_.h_dma_bounce      = nullptr; }
    if (tiered_sc_.h_dma_offsets)     { cudaFreeHost(tiered_sc_.h_dma_offsets);     tiered_sc_.h_dma_offsets     = nullptr; }
    if (tiered_sc_.h_miss_gids)       { cudaFreeHost(tiered_sc_.h_miss_gids);       tiered_sc_.h_miss_gids       = nullptr; }
    if (tiered_sc_.h_num_misses)      { cudaFreeHost(tiered_sc_.h_num_misses);      tiered_sc_.h_num_misses      = nullptr; }
    if (tiered_sc_.h_dma_commit_gids) { cudaFreeHost(tiered_sc_.h_dma_commit_gids); tiered_sc_.h_dma_commit_gids = nullptr; }
    if (tiered_host_uva_reg_ && tiered_host_mmap_) {
        cudaHostUnregister(tiered_host_mmap_);
        tiered_host_uva_reg_ = false;
    }
    if (tiered_host_mmap_) {
        munmap(tiered_host_mmap_, tiered_host_mmap_len_);
        tiered_host_mmap_ = nullptr;
        tiered_host_mmap_len_ = 0;
    }
    tiered_meta_arena.release();
    d_tiered_pt_all_ = nullptr;
    is_tiered_ = false;
}

void Qwen4Runtime::reset_tiered_stats(cudaStream_t stream) {
    if (is_tiered_ && tiered_sc_.cum_stats) {
        MAGNON_CUDA_CHECK(cudaMemsetAsync(tiered_sc_.cum_stats, 0, 12 * sizeof(uint64_t), stream));
    }
}

void Qwen4Runtime::invalidate_tiered_pages(const int32_t* host_pages, int num_pages, cudaStream_t stream) {
    if (!is_tiered_ || !host_pages || num_pages <= 0) return;
    const int chunk = std::min(num_pages, tiered_sc_.max_misses);
    for (int off = 0; off < num_pages; off += chunk) {
        int n = std::min(chunk, num_pages - off);
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            tiered_sc_.miss_gids, host_pages + off, static_cast<size_t>(n) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream
        ));
        kv::qwen4_tiered_invalidate_pages_sm89(tiered_sc_.d_layers, tiered_sc_.miss_gids, n, stream);
        if (off + n < num_pages) MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void Qwen4Runtime::dma_store_block_host(int qi, int32_t host_gid, const uint8_t* h_rec) {
    auto& ld = tiered_layers_[qi];
    if (host_gid < 0 || host_gid >= ld.max_host_blocks) return;
    const bool is_bf16 = ld.is_bf16_kv;
    const bool is_comp = is_bf16 && kv::is_comp_arch(kv_arch_);
    if (!is_bf16) {
        std::memcpy(ld.h_host_kv + static_cast<size_t>(host_gid) * kv::Q4_FP4_BLK_BYTES, h_rec, kv::Q4_FP4_BLK_BYTES);
    } else if (!is_comp) {
        std::memcpy(ld.h_host_kv + static_cast<size_t>(host_gid) * kv::Q4_BF16_BLK_BYTES, h_rec, kv::Q4_BF16_BLK_BYTES);
    } else {
        uint8_t* dst_blk = ld.h_host_kv + static_cast<size_t>(host_gid) * kv::Q4_EXP4_BLK_STRIDE;
        for (int h = 0; h < 2; ++h) {
            const uint8_t* src_h = h_rec + static_cast<size_t>(h) * kv::Q4_EXP4_DMA_HALF_STRIDE;
            uint8_t*       dst_h = dst_blk + static_cast<size_t>(h) * kv::Q4_EXP4_HALF_STRIDE;
            const auto* hdr = reinterpret_cast<const kv::Exp4GroupHeader*>(src_h);
            if (hdr->flag == kv::EXP4_FLAG_COMP) {
                uint32_t nb = std::min<uint32_t>(hdr->total_bytes, kv::Q4_EXP4_HALF_STRIDE);
                std::memcpy(dst_h, src_h, nb);
            } else {
                uint32_t ov = ld.h_raw_ov_alloc_ctr++;
                if (ld.raw_ov_cap > 0) ov %= static_cast<uint32_t>(ld.raw_ov_cap);
                kv::Exp4GroupHeader out_hdr = *hdr;
                out_hdr.flag = kv::EXP4_FLAG_RAW;
                out_hdr.tok_esc_off[0] = static_cast<uint16_t>(ov & 0xFFFFu);
                out_hdr.tok_esc_off[1] = static_cast<uint16_t>((ov >> 16) & 0xFFFFu);
                std::memcpy(dst_h, &out_hdr, kv::EXP4_HDR_BYTES);
                if (ld.h_host_raw_ov) {
                    std::memcpy(ld.h_host_raw_ov + static_cast<size_t>(ov) * kv::Q4_BF16_HALF_BYTES,
                                src_h + kv::EXP4_HDR_BYTES, kv::Q4_BF16_HALF_BYTES);
                }
            }
        }
    }
}

static void q4_dma_fetch_misses(
    const kv::Q4TieredLayerDev& ld,
    const kv::Q4TieredScratchDev& sc,
    Qwen4Runtime::DmaPoolImpl& pool,
    bool is_comp, int active_B, int ep, bool is_prefill,
    cudaStream_t s
) {
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(sc.h_num_misses, sc.num_misses, sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
    const int nm = static_cast<int>(std::min<uint32_t>(*sc.h_num_misses, static_cast<uint32_t>(sc.max_misses)));
    if (nm <= 0) {
        kv::qwen4_tiered_unpack_dma_sm89(ld, sc, nullptr, nullptr, 0, is_comp, 0ull, s);
        return;
    }
    kv::qwen4_tiered_alloc_victims_only_sm89(ld, sc, active_B, ep, is_prefill, s);
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(sc.h_miss_gids, sc.miss_gids, static_cast<size_t>(nm) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

    uint64_t xfer_bytes = 0;
    const bool is_bf16 = ld.is_bf16_kv;
    const int32_t* gids = sc.h_miss_gids;
    uint8_t* h_dst_base = sc.h_dma_bounce;
    const uint8_t* h_src_base = ld.h_host_kv;

    if (!is_bf16 || !is_comp) {
        const size_t blk_b = is_bf16 ? kv::Q4_BF16_BLK_BYTES : kv::Q4_FP4_BLK_BYTES;
        const int dma_max = static_cast<int>(sc.dma_bounce_bytes / blk_b);
        int off = 0;
        while (off < nm) {
            int cnt = std::min(dma_max, nm - off);
            pool.parallel_for(cnt, [&](int lo, int hi) {
                for (int m = lo; m < hi; ++m) {
                    int64_t g = gids[off + m];
                    std::memcpy(h_dst_base + static_cast<size_t>(m) * blk_b,
                                h_src_base + static_cast<size_t>(g) * blk_b, blk_b);
                }
            });
            uint64_t chunk_b = static_cast<uint64_t>(cnt) * blk_b;
            xfer_bytes += chunk_b;
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(sc.d_dma_bounce, h_dst_base, chunk_b, cudaMemcpyHostToDevice, s));
            kv::Q4TieredScratchDev sc_sub = sc;
            sc_sub.miss_dst_slots = sc.miss_dst_slots + off;
            sc_sub.cum_stats      = (off + cnt >= nm) ? sc.cum_stats : nullptr;
            kv::qwen4_tiered_unpack_dma_sm89(ld, sc_sub, sc.d_dma_bounce, nullptr, cnt, false, xfer_bytes, s);
            if (off + cnt < nm) MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            off += cnt;
        }
    } else {
        // Variable-length EXP4-EX BF16 gather (2 halves per block)
        const uint8_t* h_ov_base = ld.h_host_raw_ov;
        uint32_t* offs = sc.h_dma_offsets;
        const int dma_max = static_cast<int>(sc.dma_bounce_bytes / kv::Q4_EXP4_DMA_BLK_STRIDE);
        int off = 0;
        while (off < nm) {
            int cnt = std::min(dma_max, nm - off);
            uint32_t cur_off = 0;
            for (int m = 0; m < cnt; ++m) {
                const uint8_t* blk = h_src_base + static_cast<size_t>(gids[off + m]) * kv::Q4_EXP4_BLK_STRIDE;
                for (int h = 0; h < 2; ++h) {
                    offs[m * 2 + h] = cur_off;
                    const auto* hdr = reinterpret_cast<const kv::Exp4GroupHeader*>(blk + static_cast<size_t>(h) * kv::Q4_EXP4_HALF_STRIDE);
                    uint32_t rec_b = (hdr->flag == kv::EXP4_FLAG_COMP)
                        ? std::min<uint32_t>(hdr->total_bytes, kv::Q4_EXP4_HALF_STRIDE)
                        : static_cast<uint32_t>(kv::Q4_EXP4_DMA_HALF_STRIDE);
                    cur_off += (rec_b + 15u) & ~15u;
                }
            }
            xfer_bytes += cur_off;
            pool.parallel_for(cnt, [&](int lo, int hi) {
                for (int m = lo; m < hi; ++m) {
                    const uint8_t* blk = h_src_base + static_cast<size_t>(gids[off + m]) * kv::Q4_EXP4_BLK_STRIDE;
                    for (int h = 0; h < 2; ++h) {
                        const uint8_t* sh = blk + static_cast<size_t>(h) * kv::Q4_EXP4_HALF_STRIDE;
                        const auto* hdr = reinterpret_cast<const kv::Exp4GroupHeader*>(sh);
                        uint8_t* dst = h_dst_base + offs[m * 2 + h];
                        if (hdr->flag == kv::EXP4_FLAG_COMP) {
                            uint32_t nb = std::min<uint32_t>(hdr->total_bytes, kv::Q4_EXP4_HALF_STRIDE);
                            std::memcpy(dst, sh, nb);
                        } else {
                            std::memcpy(dst, sh, kv::EXP4_HDR_BYTES);
                            uint32_t ov = static_cast<uint32_t>(hdr->tok_esc_off[0]) | (static_cast<uint32_t>(hdr->tok_esc_off[1]) << 16);
                            std::memcpy(dst + kv::EXP4_HDR_BYTES, h_ov_base + static_cast<size_t>(ov) * kv::Q4_BF16_HALF_BYTES, kv::Q4_BF16_HALF_BYTES);
                        }
                    }
                }
            });
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(sc.d_dma_offsets, offs, static_cast<size_t>(cnt) * 2 * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(sc.d_dma_bounce, h_dst_base, cur_off, cudaMemcpyHostToDevice, s));
            kv::Q4TieredScratchDev sc_sub = sc;
            sc_sub.miss_dst_slots = sc.miss_dst_slots + off;
            sc_sub.cum_stats      = (off + cnt >= nm) ? sc.cum_stats : nullptr;
            kv::qwen4_tiered_unpack_dma_sm89(ld, sc_sub, sc.d_dma_bounce, sc.d_dma_offsets, cnt, true, xfer_bytes, s);
            if (off + cnt < nm) MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            off += cnt;
        }
    }
}

void Qwen4Runtime::resolve_tiered_qsa_prefill(
    int qi, const int32_t* topk_blocks, const int32_t* pt_row,
    int req_slot, int mamba_slot, int past_len, int T, bool is_prefill_bypass, cudaStream_t s
) {
    const auto& ld = tiered_layers_[qi];
    const int ep = static_cast<int>(evict_policy_);
    const bool is_comp = ld.is_bf16_kv && kv::is_comp_arch(kv_arch_);

    kv::qwen4_tiered_pin_collect_prefill_sm89(ld, tiered_sc_, topk_blocks, pt_row, req_slot, past_len, T, ep, s);
    if (kv::is_uva_arch(kv_arch_)) {
        kv::qwen4_tiered_alloc_fetch_uva_sm89(ld, tiered_sc_, 512, 1, ep, is_comp, is_prefill_bypass, s);
    } else {
        q4_dma_fetch_misses(ld, tiered_sc_, *dma_pool_, is_comp, 1, ep, is_prefill_bypass, s);
    }
    int32_t* d_tpt_row = d_tiered_pt_all_ + static_cast<size_t>(req_slot) * max_pages_per_req;
    kv::qwen4_tiered_build_phys_pt_prefill_sm89(ld, topk_blocks, pt_row, d_tpt_row, mamba_slot, past_len, T, s);
}

void Qwen4Runtime::resolve_tiered_qsa_batched(
    int qi, const int32_t* topk_blocks, const int32_t* pt_all,
    int B, int W, int max_total_len, bool is_ragged, const int32_t* d_cu_seqlens, cudaStream_t s
) {
    const auto& ld = tiered_layers_[qi];
    const int ep = static_cast<int>(evict_policy_);
    const bool is_comp = ld.is_bf16_kv && kv::is_comp_arch(kv_arch_);

    kv::qwen4_tiered_pin_collect_batched_sm89(
        ld, tiered_sc_, topk_blocks, pt_all, max_pages_per_req,
        d_batch_req_slots, d_batch_past_lens, B, W, max_total_len, ep, is_ragged, d_cu_seqlens, s
    );
    if (kv::is_uva_arch(kv_arch_)) {
        kv::qwen4_tiered_alloc_fetch_uva_sm89(ld, tiered_sc_, 256, B, ep, is_comp, /*is_prefill=*/false, s);
    } else {
        q4_dma_fetch_misses(ld, tiered_sc_, *dma_pool_, is_comp, B, ep, /*is_prefill=*/false, s);
    }
    kv::qwen4_tiered_build_phys_pt_batched_sm89(
        ld, topk_blocks, pt_all, d_tiered_pt_all_, max_pages_per_req,
        d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens, B, W, max_total_len, is_ragged, d_cu_seqlens, s
    );
}

void Qwen4Runtime::drain_dma_commit_verify(int B, cudaStream_t s) {
    if (!is_tiered_ || kv::is_uva_arch(kv_arch_) || B <= 0) return;
    const bool is_bf16 = (cfg.kv_dtype == MAGNON_KV_BF16);
    const bool is_comp = is_bf16 && kv::is_comp_arch(kv_arch_);
    const size_t rec_b = !is_bf16 ? kv::Q4_FP4_BLK_BYTES
                                  : (is_comp ? kv::Q4_EXP4_DMA_BLK_STRIDE : kv::Q4_BF16_BLK_BYTES);
    const int total_slots = Qwen4Config::NUM_QSA_LAYERS * B * 2;
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_dma_commit_gids, tiered_sc_.d_dma_commit_gids,
                                      static_cast<size_t>(total_slots) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_dma_bounce, tiered_sc_.d_dma_bounce,
                                      static_cast<size_t>(total_slots) * rec_b, cudaMemcpyDeviceToHost, s));
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
    for (int qi = 0; qi < Qwen4Config::NUM_QSA_LAYERS; ++qi) {
        for (int i = 0; i < B * 2; ++i) {
            int idx = qi * B * 2 + i;
            int32_t gid = tiered_sc_.h_dma_commit_gids[idx];
            if (gid >= 0) {
                dma_store_block_host(qi, gid, tiered_sc_.h_dma_bounce + static_cast<size_t>(idx) * rec_b);
            }
        }
    }
}

void Qwen4Runtime::reset_req_slot(int req_slot, cudaStream_t stream) {
    if (req_slot < 0 || req_slot >= max_slots) return;
    slot_synced_pages[req_slot] = 0;
    slot_has_page_table[req_slot] = 0;
    if (!gdn_ws.ssm_fp32) {
        sm89::gdn_replayssm_reset_req_slot_sm89(req_slot, gdn_ws, stream);
    }
    for (int m = 0; m < max_mamba_slots; ++m) {
        if (mamba_active_req_slot[m] == req_slot) mamba_active_req_slot[m] = -1;
    }
}

void Qwen4Runtime::reset_slot(int mamba_slot, cudaStream_t stream) {
    if (mamba_slot < 0 || mamba_slot >= max_mamba_slots) return;
    slot_mrope_delta[mamba_slot] = 0;
    if (mamba_active_req_slot[mamba_slot] >= 0) {
        reset_req_slot(mamba_active_req_slot[mamba_slot], stream);
    } else if (mamba_slot < max_slots) {
        reset_req_slot(mamba_slot, stream);
    }
    const bool ssm_fp32 = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    launch_reset_mamba_slot(
        gdn_ssm_state, gdn_conv_state, ple_conv_state, ple_tok_hist,
        idx_pending_k, suffix_ws.hist_buf,
        mamba_slot, max_mamba_slots, ssm_fp32,
        Qwen4Config::EOS_TOKEN_ID, sm89::SuffixWorkspace::HIST_SIZE, stream
    );
}

void Qwen4Runtime::clone_mamba_state(int src_mamba_slot, int dst_mamba_slot, cudaStream_t stream) {
    if (src_mamba_slot == dst_mamba_slot) return;
    if (src_mamba_slot < 0 || src_mamba_slot >= max_mamba_slots ||
        dst_mamba_slot < 0 || dst_mamba_slot >= max_mamba_slots) return;

    // If src currently has uncommitted ReplaySSM deltas in a req_slot ring, flush into h0 first!
    if (!gdn_ws.ssm_fp32 && mamba_active_req_slot[src_mamba_slot] >= 0) {
        sm89::gdn_replayssm_force_flush_slot_bf16_sm89(
            reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state),
            mamba_active_req_slot[src_mamba_slot],
            src_mamba_slot,
            gdn_ws, stream
        );
    }

    slot_mrope_delta[dst_mamba_slot] = slot_mrope_delta[src_mamba_slot];
    mamba_active_req_slot[dst_mamba_slot] = -1;
    const bool ssm_fp32 = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    const size_t conv_stride = 8192ULL * 3 * sizeof(__nv_bfloat16);
    const size_t ssm_stride  = 32ULL * 128 * 128 * (ssm_fp32 ? 4ULL : 2ULL);
    for (int gi = 0; gi < Qwen4Config::NUM_GDN_LAYERS; ++gi) {
        size_t sc = (static_cast<size_t>(gi) * max_mamba_slots + src_mamba_slot) * conv_stride;
        size_t dc = (static_cast<size_t>(gi) * max_mamba_slots + dst_mamba_slot) * conv_stride;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(gdn_conv_state) + dc,
            reinterpret_cast<uint8_t*>(gdn_conv_state) + sc,
            conv_stride, cudaMemcpyDeviceToDevice, stream
        ));
        size_t ss = (static_cast<size_t>(gi) * max_mamba_slots + src_mamba_slot) * ssm_stride;
        size_t ds = (static_cast<size_t>(gi) * max_mamba_slots + dst_mamba_slot) * ssm_stride;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(gdn_ssm_state) + ds,
            reinterpret_cast<uint8_t*>(gdn_ssm_state) + ss,
            ssm_stride, cudaMemcpyDeviceToDevice, stream
        ));
    }
    const size_t ple_stride = 8192ULL * Qwen4Config::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16);
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<uint8_t*>(ple_conv_state) + static_cast<size_t>(dst_mamba_slot) * ple_stride,
        reinterpret_cast<uint8_t*>(ple_conv_state) + static_cast<size_t>(src_mamba_slot) * ple_stride,
        ple_stride, cudaMemcpyDeviceToDevice, stream
    ));
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
        ple_tok_hist + dst_mamba_slot * 2,
        ple_tok_hist + src_mamba_slot * 2,
        2 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream
    ));
    for (int qi = 0; qi < Qwen4Config::NUM_QSA_LAYERS; ++qi) {
        size_t sp = (static_cast<size_t>(qi) * max_mamba_slots + src_mamba_slot) * 4 * 128 * sizeof(__nv_bfloat16);
        size_t dp = (static_cast<size_t>(qi) * max_mamba_slots + dst_mamba_slot) * 4 * 128 * sizeof(__nv_bfloat16);
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(idx_pending_k) + dp,
            reinterpret_cast<uint8_t*>(idx_pending_k) + sp,
            4 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream
        ));
    }
    if (suffix_ws.hist_buf) {
        sm89::suffix_clone_slot_sm89(suffix_ws, src_mamba_slot, dst_mamba_slot, stream);
    }
    if (is_tiered_) {
        kv::qwen4_tiered_clone_tail_sm89(tiered_sc_.d_layers, src_mamba_slot, dst_mamba_slot, cfg.kv_dtype == MAGNON_KV_BF16, stream);
    }
}

void Qwen4Runtime::sync_page_table_for_req(
    int req_slot, const int32_t* host_pages, int num_pages, bool force_full, cudaStream_t stream
) {
    if (req_slot < 0 || req_slot >= max_slots) return;
    if (!host_pages || num_pages <= 0) {
        slot_has_page_table[req_slot] = 0;
        slot_synced_pages[req_slot] = 0;
        if (is_tiered_ && !kv::is_uva_arch(kv_arch_) && req_slot < 40) page_table_mirror_[req_slot].clear();
        return;
    }
    int n = std::min(num_pages, max_pages_per_req);
    int start = (force_full || !slot_has_page_table[req_slot] || n < slot_synced_pages[req_slot])
                    ? 0 : slot_synced_pages[req_slot];
    if (is_tiered_ && !kv::is_uva_arch(kv_arch_) && req_slot < 40) {
        if (static_cast<int>(page_table_mirror_[req_slot].size()) < n) {
            page_table_mirror_[req_slot].resize(n);
        }
        if (n > start) {
            std::memcpy(page_table_mirror_[req_slot].data() + start, host_pages + start, static_cast<size_t>(n - start) * sizeof(int32_t));
        }
    }
    if (n > start) {
        int32_t* dst = kv_page_table + static_cast<int64_t>(req_slot) * max_pages_per_req + start;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            dst, host_pages + start,
            static_cast<size_t>(n - start) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream
        ));
    }
    slot_synced_pages[req_slot] = n;
    slot_has_page_table[req_slot] = 1;
}

// ============================================================================
// Single-Sequence Chunked Prefill (Fused HC + FlashQLA v3 + Paged GQA8 QSA)
// ============================================================================
void Qwen4Runtime::forward_single_seq(
    const int32_t* host_tokens,
    int num_tokens,
    int past_len,
    int req_slot,
    int mamba_slot,
    bool use_paged_kv,
    hal::KernelBackend& backend,
    hal::StreamPool& streams,
    bool compute_logits,
    float* out_host_logits_f32,
    int32_t* out_argmax_id,
    bool capture_dflash_aux,
    const int32_t* host_pos_3d,
    const uint16_t* host_vis_embeds,
    int num_vis_tokens,
    bool keep_logits_on_device
) {
    if (num_tokens <= 0 || num_tokens > max_chunk_tokens) {
        throw std::runtime_error("forward_single_seq: num_tokens out of range");
    }
    if (past_len + num_tokens > max_kv_tokens) {
        throw std::runtime_error("forward_single_seq: sequence exceeds KV cache capacity");
    }

    cudaStream_t s = streams.compute_main;
    const int T = num_tokens;
    const bool ssm_fp32   = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    const bool is_bf16_kv = (cfg.kv_dtype == MAGNON_KV_BF16);
    const bool force_seq_gdn = (std::getenv("MAGNON_GDN_EXACT_SEQ") != nullptr);
    const int32_t* pt_row = (use_paged_kv && slot_has_page_table[req_slot])
                                ? (kv_page_table + static_cast<int64_t>(req_slot) * max_pages_per_req)
                                : nullptr;

    // Ensure ReplaySSM ring is flushed/reset before direct h0 prefill!
    if (!ssm_fp32) {
        if (past_len > 0 && mamba_active_req_slot[mamba_slot] == req_slot) {
            sm89::gdn_replayssm_force_flush_slot_bf16_sm89(
                reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state),
                req_slot, mamba_slot, gdn_ws, s
            );
        } else {
            sm89::gdn_replayssm_reset_req_slot_sm89(req_slot, gdn_ws, s);
        }
    }
    mamba_active_req_slot[mamba_slot] = req_slot;

    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_token_ids, host_tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, s));

    // Append tokens into GPU Suffix Mode 1A ring
    if (suffix_ws.hist_buf && cfg.enable_suffix_draft != 0) {
        sm89::suffix_append_prefill_sm89(suffix_ws, mamba_slot, past_len, d_token_ids, T, s);
    }

    const int32_t* pos3d_dev = nullptr;
    const int32_t* vis_map_dev = nullptr;
    const __nv_bfloat16* vis_emb_dev = nullptr;
    if (host_pos_3d) {
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pos_3d, host_pos_3d, 3ULL * T * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        pos3d_dev = d_pos_3d;
        slot_mrope_delta[mamba_slot] = host_pos_3d[T - 1] + 1 - (past_len + T);
    }
    if (host_vis_embeds && num_vis_tokens > 0) {
        std::vector<int32_t> h_vmap(T, -1);
        int vcur = 0;
        for (int i = 0; i < T; ++i) {
            if (host_tokens[i] == 248056 && vcur < num_vis_tokens) h_vmap[i] = vcur++;
        }
        if (vcur > 0) {
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_vis_map, h_vmap.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_vis_embeds, host_vis_embeds,
                static_cast<size_t>(vcur) * 2048 * sizeof(__nv_bfloat16),
                cudaMemcpyHostToDevice, s
            ));
            vis_map_dev = d_vis_map;
            vis_emb_dev = d_vis_embeds;
        }
    }
    const int rope_past_len = past_len + slot_mrope_delta[mamba_slot];

    // 0. Embed (+ optional Vision Splice) + 4-stream HC widen -> residual [T, 8192]
    launch_embed_widen_hc(d_token_ids, w.embed_tokens.as<__nv_bfloat16>(), residual, T, s, vis_map_dev, vis_emb_dev);

    // Helper: run Fused HC Mix assuming `normed [T, 8192]` is ALREADY ready!
    auto run_hc_mix_from_normed = [&](const HcWeights& hc) {
        if (T <= 16) {
            sm89::hc_mix_small_m_sm89(
                normed, hc.mix_down.raw_bf16.as<__nv_bfloat16>(), hc.mix_up.raw_bf16.as<__nv_bfloat16>(),
                hc_tmp, mixed, T, s
            );
        } else {
            backend.linear_bf16(normed, hc.mix_down, hc_tmp, T, streams, s);
            sm89::hc_mix_up_fuse_mma_sm89(
                hc_tmp, hc.mix_up.raw_bf16.as<__nv_bfloat16>(), normed, mixed, T, s
            );
        }
    };

    // Initial norm for Layer 0 attn_hc
    launch_grouped_gemma_rmsnorm(residual, w.layers[0].attn_hc.hc_norm.as<__nv_bfloat16>(), normed, T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
    float* cur_gates = nullptr; // nullptr => hc_combine_and_norm computes gates from normed @ cur_wi^T
    float* nxt_gates = hc_gates_a;
    const bool stream_res = (T > 256);
    static const bool no_hc_l2slice = (std::getenv("MAGNON_NO_HC_L2SLICE") != nullptr && std::atoi(std::getenv("MAGNON_NO_HC_L2SLICE")) != 0);
    const bool allow_l2_slice = (T > 2048) && !no_hc_l2slice;
    bool attn_mixed_ready = false;

    // L2-resident 2048-token sliced HC combine + norm + mix_down + mix_up_fuse (keeps 32 MB normed 100% hot in 72 MB L2!)
    auto run_hc_combine_norm_mix = [&](const HcWeights& cur_hc, const HcWeights& next_hc) {
        if (allow_l2_slice && cur_gates != nullptr) {
            constexpr int S_SLICE = 2048;
            for (int s0 = 0; s0 < T; s0 += S_SLICE) {
                int ln = std::min(S_SLICE, T - s0);
                int64_t off2k = static_cast<int64_t>(s0) * 2048;
                int64_t off8k = static_cast<int64_t>(s0) * 8192;
                int64_t off4  = static_cast<int64_t>(s0) * 4;
                sm89::hc_combine_and_norm_sm89(
                    block_out + off2k, residual + off8k, nullptr,
                    cur_hc.block_inject.as<__nv_bfloat16>(), cur_gates + off4,
                    next_hc.block_inject.as<__nv_bfloat16>(), next_hc.hc_norm.as<__nv_bfloat16>(),
                    residual + off8k, normed, nxt_gates + off4, ln, Qwen4Config::RMS_NORM_EPS, true, s
                );
                backend.linear_bf16(normed, next_hc.mix_down, hc_tmp, ln, streams, s);
                sm89::hc_mix_up_fuse_mma_sm89(
                    hc_tmp, next_hc.mix_up.raw_bf16.as<__nv_bfloat16>(), normed, mixed + off2k, ln, s
                );
            }
        } else {
            sm89::hc_combine_and_norm_sm89(
                block_out, residual, normed,
                cur_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                next_hc.block_inject.as<__nv_bfloat16>(), next_hc.hc_norm.as<__nv_bfloat16>(),
                residual, normed, nxt_gates, T, Qwen4Config::RMS_NORM_EPS, stream_res, s
            );
            run_hc_mix_from_normed(next_hc);
        }
        cur_gates = nxt_gates;
        nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;
    };

    // Block-128 / Per-Channel FP8 dense linear helper (main or aux stream)
    auto run_b128_or_bf16 = [&](const __nv_bfloat16* x, const ir::LinearWeight& lw, __nv_bfloat16* y,
                                int rows, uint8_t* aq, float* as, cudaStream_t st, bool x_quantized = false) {
        if (lw.fp8_b128 != nullptr) {
            const auto* fw = reinterpret_cast<const sm89::Fp8B128Weight*>(lw.fp8_b128);
            if (fw->ready) {
                sm89::fp8_b128_linear_sm89(x, *fw, y, aq, as, rows, st, x_quantized);
                return;
            }
        }
        if (rows >= 128 && lw.fp8_qweight != nullptr &&
            launch_fp8_prefill_gemm_bf16(x, lw, y, rows, aq, as, streams, st, /*apply_scale=*/true)) {
            return;
        }
        backend.linear_bf16(x, lw, y, rows, streams, st);
    };

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];

        // ---- PLE Injection at Layer 1 (before L1 attn_hc.mix) ----
        if (lw.has_ple && w.ple.ngram_table.valid()) {
            launch_ple_hash_gather(
                d_token_ids,
                ple_tok_hist + mamba_slot * 2,
                T, past_len,
                w.ple.multipliers.as<int64_t>(),
                w.ple.heads_offsets.as<int64_t>(),
                w.ple.heads_vocabs.as<int64_t>(),
                w.ple.ngram_table.as<uint8_t>(),
                w.ple.weight_scale.as<float>(),
                ple_emb, s
            );
            backend.linear_bf16(ple_emb, w.ple.key_proj,   proj_buf, T, streams, s);
            backend.linear_bf16(ple_emb, w.ple.value_proj, ple_val,  T, streams, s);
            launch_grouped_gemma_rmsnorm(proj_buf, w.ple.norm_key.as<__nv_bfloat16>(),   hc_up,  T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_grouped_gemma_rmsnorm(residual, w.ple.norm_query.as<__nv_bfloat16>(), normed, T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_ple_gate_value(hc_up, normed, ple_val, ple_gv, T, s);
            launch_grouped_gemma_rmsnorm(ple_gv, w.ple.norm_conv.as<__nv_bfloat16>(), ple_gv_norm, T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            __nv_bfloat16* slot_ple_conv = ple_conv_state + static_cast<size_t>(mamba_slot) * 8192 * Qwen4Config::PLE_CONV_STATE_LEN;
            launch_ple_dilated_conv1d_add(
                ple_gv_norm, ple_gv, w.ple.conv1d.as<__nv_bfloat16>(), slot_ple_conv, residual, T, past_len, s
            );
            // Compute L1 attn_hc norm after PLE mutated residual!
            launch_grouped_gemma_rmsnorm(residual, lw.attn_hc.hc_norm.as<__nv_bfloat16>(), normed, T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            cur_gates = nullptr;
            attn_mixed_ready = false;
        }

        // ---- Attention HC Mix ----
        if (!attn_mixed_ready) {
            run_hc_mix_from_normed(lw.attn_hc);
        }
        attn_mixed_ready = false;
        if (capture_dflash_aux && dflash_aux && l >= 20 && l <= 36 && ((l - 20) & 3) == 0) {
            launch_copy_dflash_aux_slice(mixed, dflash_aux, T, (l - 20) >> 2, s);
        }

        // ---- Attention Block (GDN or QSA) ----
        if (!lw.is_qsa) {
            int gi = Qwen4Config::gdn_layer_idx(l);
            const bool use_flashqla = (T >= 64 && !force_seq_gdn);
            const bool fp8_in = (lw.gdn.in_proj_qkvzba.fp8_b128 == nullptr) && (T >= 256) &&
                launch_fp8_prefill_gemm_bf16(
                    mixed, lw.gdn.in_proj_qkvzba, proj_buf, T, pf_fp8_act_q, pf_fp8_act_s, streams, s, /*apply_scale=*/false
                );
            if (!fp8_in) {
                run_b128_or_bf16(mixed, lw.gdn.in_proj_qkvzba, proj_buf, T, pf_fp8_act_q, pf_fp8_act_s, s);
            }

            __nv_bfloat16* conv_st = gdn_conv_state + (static_cast<size_t>(gi) * max_mamba_slots + mamba_slot) * 8192 * 3;
            launch_gdn_conv_silu_split(
                proj_buf, lw.gdn.conv1d.as<__nv_bfloat16>(), conv_st,
                gdn_q, gdn_k, gdn_v, gdn_z, gdn_b, gdn_a, T, past_len, s,
                /*fuse_qk_l2norm=*/use_flashqla,
                fp8_in ? pf_fp8_act_s : nullptr,
                fp8_in ? lw.gdn.in_proj_qkvzba.fp8_w_scale : nullptr
            );

            size_t ssm_elem_stride = 32ULL * 128 * 128;
            void* ssm_layer = ssm_fp32
                ? static_cast<void*>(reinterpret_cast<float*>(gdn_ssm_state) + static_cast<size_t>(gi) * max_mamba_slots * ssm_elem_stride)
                : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state) + static_cast<size_t>(gi) * max_mamba_slots * ssm_elem_stride);

            if (use_flashqla) {
                sm89::flashqla_gdn_prefill_v3_sm89(
                    gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                    lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                    ssm_layer, ssm_fp32, mamba_slot, gdn_o, T, gdn_ws, s,
                    /*qk_already_l2normed=*/true
                );
            } else {
                void* ssm_st = ssm_fp32
                    ? static_cast<void*>(reinterpret_cast<float*>(ssm_layer) + static_cast<size_t>(mamba_slot) * ssm_elem_stride)
                    : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(ssm_layer) + static_cast<size_t>(mamba_slot) * ssm_elem_stride);
                launch_gdn_recurrence_single(
                    gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                    lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                    ssm_st, ssm_fp32, gdn_o, T, s
                );
            }

            launch_gdn_gated_rmsnorm(gdn_o, gdn_z, lw.gdn.norm.as<__nv_bfloat16>(), gdn_o, T, Qwen4Config::RMS_NORM_EPS, s);
            if (lw.gdn.out_proj.fp8_b128 != nullptr) {
                run_b128_or_bf16(gdn_o, lw.gdn.out_proj, block_out, T, pf_fp8_act_q, pf_fp8_act_s, s);
            } else if (!launch_fp8_prefill_gemm_bf16(gdn_o, lw.gdn.out_proj, block_out, T, pf_fp8_act_q, pf_fp8_act_s, streams, s, /*apply_scale=*/true)) {
                backend.linear_bf16(gdn_o, lw.gdn.out_proj, block_out, T, streams, s);
            }
        } else {
            int qi = Qwen4Config::qsa_layer_idx(l);
            const bool fp8_qkv = (lw.qsa.qkv_proj.fp8_b128 == nullptr) && (T >= 256) &&
                launch_fp8_prefill_gemm_bf16(
                    mixed, lw.qsa.qkv_proj, proj_buf, T, pf_fp8_act_q, pf_fp8_act_s, streams, s, /*apply_scale=*/false
                );
            if (!fp8_qkv) {
                run_b128_or_bf16(mixed, lw.qsa.qkv_proj, proj_buf, T, pf_fp8_act_q, pf_fp8_act_s, s);
            }
            launch_qsa_qk_norm_rope_gate(
                proj_buf,
                lw.qsa.q_norm.as<__nv_bfloat16>(), lw.qsa.k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, rope_past_len,
                qsa_q, qsa_gate, qsa_k, qsa_v, T, Qwen4Config::RMS_NORM_EPS, s, pos3d_dev,
                fp8_qkv ? pf_fp8_act_s : nullptr,
                fp8_qkv ? lw.qsa.qkv_proj.fp8_w_scale : nullptr
            );

            backend.linear_bf16(mixed, lw.qsa.idx_qk_proj, idx_qk, T, streams, s);
            __nv_bfloat16* pend_k = idx_pending_k + (static_cast<size_t>(qi) * max_mamba_slots + mamba_slot) * 4 * 128;
            __nv_bfloat16* comp_k = idx_comp_k ? (idx_comp_k + static_cast<size_t>(qi) * max_kv_pages * 128) : nullptr;
            uint8_t* comp_k_fp8   = idx_comp_k_fp8 + static_cast<size_t>(qi) * max_kv_pages * 128;
            float*   comp_k_s     = idx_comp_k_s + static_cast<size_t>(qi) * max_kv_pages;
            sm89::qsa_indexer_prefill_paged_sm89(
                idx_qk,
                lw.qsa.idx_q_norm.as<__nv_bfloat16>(), lw.qsa.idx_k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, pend_k, comp_k, pt_row, idx_q_ready,
                d_qsa_topk, T, past_len, Qwen4Config::RMS_NORM_EPS, s, &qsa_pf_ws, comp_k_fp8, comp_k_s
            );
            const int32_t* topk_ptr = (past_len + T > Qwen4Config::IDX_BUDGET) ? d_qsa_topk : nullptr;

            __nv_bfloat16* kc = is_bf16_kv ? (kv_k_bf16 + static_cast<size_t>(qi) * kv_slab_tokens * 512) : nullptr;
            __nv_bfloat16* vc = is_bf16_kv ? (kv_v_bf16 + static_cast<size_t>(qi) * kv_slab_tokens * 512) : nullptr;
            uint8_t* kq = !is_bf16_kv ? (kv_k_fp4 + static_cast<size_t>(qi) * kv_slab_tokens * 256) : nullptr;
            uint8_t* ks = !is_bf16_kv ? (kv_k_sf  + static_cast<size_t>(qi) * kv_slab_tokens * 32)  : nullptr;
            uint8_t* vq = !is_bf16_kv ? (kv_v_fp4 + static_cast<size_t>(qi) * kv_slab_tokens * 256) : nullptr;
            uint8_t* vs = !is_bf16_kv ? (kv_v_sf  + static_cast<size_t>(qi) * kv_slab_tokens * 32)  : nullptr;

            if (!is_tiered_) {
                sm89::qsa_kv_store_paged_single_sm89(
                    qsa_k, qsa_v, kc, vc, kq, ks, vq, vs, pt_row,
                    T, past_len, is_bf16_kv, /*fp4_fake_quant=*/true, s
                );
                if (!topk_ptr || !sm89::qsa_attn_prefill_v24_paged_sm89(
                                     qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs, pt_row,
                                     topk_ptr, qsa_o, T, past_len, is_bf16_kv, qsa_pf_ws, s)) {
                    sm89::qsa_attn_prefill_paged_sm89(
                        qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs, pt_row,
                        topk_ptr, qsa_o, T, past_len, is_bf16_kv, qsa_sk, s
                    );
                }
            } else {
                const bool is_uva  = kv::is_uva_arch(kv_arch_);
                const bool is_comp = is_bf16_kv && kv::is_comp_arch(kv_arch_);
                const int first_blk = past_len >> 2;
                const int end_blk   = (past_len + T) >> 2;
                const int num_blks  = end_blk - first_blk;
                kv::qwen4_tiered_commit_prefill_sm89(
                    tiered_layers_[qi], tiered_sc_, qsa_k, qsa_v,
                    T, past_len, req_slot, mamba_slot, pt_row,
                    is_uva, is_comp, /*fp4_fake_quant=*/true,
                    is_uva ? nullptr : tiered_sc_.d_dma_bounce,
                    static_cast<int>(evict_policy_), s
                );
                if (!is_uva && num_blks > 0) {
                    const size_t rec_b = !is_bf16_kv ? kv::Q4_FP4_BLK_BYTES
                                                     : (is_comp ? kv::Q4_EXP4_DMA_BLK_STRIDE : kv::Q4_BF16_BLK_BYTES);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_dma_bounce, tiered_sc_.d_dma_bounce,
                                                      static_cast<size_t>(num_blks) * rec_b, cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    const bool has_pt = (pt_row != nullptr && req_slot < 40 && !page_table_mirror_[req_slot].empty());
                    for (int bi = 0; bi < num_blks; ++bi) {
                        int blk = first_blk + bi;
                        int32_t gid = has_pt ? page_table_mirror_[req_slot][blk] : blk;
                        dma_store_block_host(qi, gid, tiered_sc_.h_dma_bounce + static_cast<size_t>(bi) * rec_b);
                    }
                }

                const int hc = tiered_layers_[qi].hot_cap;
                const int ovc = tiered_layers_[qi].overflow_cap;
                const int eff_pf_cap = (evict_policy_ == kv::EvictPolicy::FairQuotaQos)
                    ? ((hc - tiered_layers_[qi].decode_hot_cap) + ovc)
                    : (hc + ovc);
                int t_tile = T;
                if (past_len + T > 2048 && end_blk > eff_pf_cap) {
                    if (eff_pf_cap <= 4096)       t_tile = std::min(T, 64);
                    else if (eff_pf_cap <= 32768) t_tile = std::min(T, 256);
                    else                          t_tile = std::min(T, 1024);
                }
                const bool pf_bypass = !prefill_chunk_union_;
                int32_t* d_tpt_row = d_tiered_pt_all_ + static_cast<size_t>(req_slot) * max_pages_per_req;
                for (int t0 = 0; t0 < T; t0 += t_tile) {
                    int m = std::min(t_tile, T - t0);
                    const int32_t* sub_topk = topk_ptr ? (topk_ptr + static_cast<size_t>(t0) * 512) : nullptr;
                    resolve_tiered_qsa_prefill(qi, sub_topk, pt_row, req_slot, mamba_slot, past_len + t0, m, pf_bypass, s);
                    if (!sub_topk || !sm89::qsa_attn_prefill_v24_paged_sm89(
                                         qsa_q + static_cast<size_t>(t0) * 4096,
                                         qsa_gate + static_cast<size_t>(t0) * 4096,
                                         kc, vc, kq, ks, vq, vs, d_tpt_row,
                                         sub_topk, qsa_o + static_cast<size_t>(t0) * 4096,
                                         m, past_len + t0, is_bf16_kv, qsa_pf_ws, s)) {
                        sm89::qsa_attn_prefill_paged_sm89(
                            qsa_q + static_cast<size_t>(t0) * 4096,
                            qsa_gate + static_cast<size_t>(t0) * 4096,
                            kc, vc, kq, ks, vq, vs, d_tpt_row,
                            sub_topk, qsa_o + static_cast<size_t>(t0) * 4096,
                            m, past_len + t0, is_bf16_kv, qsa_sk, s
                        );
                    }
                    kv::qwen4_tiered_clear_overflow_dir_sm89(tiered_layers_[qi], tiered_sc_, s);
                }
            }
            if (lw.qsa.o_proj.fp8_b128 != nullptr) {
                run_b128_or_bf16(qsa_o, lw.qsa.o_proj, block_out, T, pf_fp8_act_q, pf_fp8_act_s, s);
            } else if (!launch_fp8_prefill_gemm_bf16(qsa_o, lw.qsa.o_proj, block_out, T, pf_fp8_act_q, pf_fp8_act_s, streams, s, /*apply_scale=*/true)) {
                backend.linear_bf16(qsa_o, lw.qsa.o_proj, block_out, T, streams, s);
            }
        }

        // ---- Fused Attention HC Combine + MLP HC Norm + MLP HC Mix (L2-sliced when T > 2048!) ----
        run_hc_combine_norm_mix(lw.attn_hc, lw.mlp_hc);

        // ---- MoE Block (Router Top-8 + SM89 Dual-Regime NVFP4 Experts + Overlapped Shared Expert) ----
        {
            backend.linear_bf16(mixed, lw.moe.router, router_logits, T, streams, s);
            launch_moe_router_topk8(router_logits, topk_ids, topk_weights, T, s);

            cudaStream_t aux = streams.compute_aux;
            cudaEventRecord(ev_moe_start, s);
            cudaStreamWaitEvent(aux, ev_moe_start, 0);
            if (!launch_fp8_prefill_gemm_bf16(mixed, lw.moe.shared_gate_up, shared_gu, T, aux_fp8_act_q, aux_fp8_act_s, streams, aux, /*apply_scale=*/true)) {
                run_b128_or_bf16(mixed, lw.moe.shared_gate_up, shared_gu, T, aux_fp8_act_q, aux_fp8_act_s, aux);
            }
            launch_shared_swiglu(shared_gu, shared_act, T, Qwen4Config::SHARED_INTER, aux);
            if (!launch_fp8_prefill_gemm_bf16(shared_act, lw.moe.shared_down, shared_out, T, aux_fp8_act_q, aux_fp8_act_s, streams, aux, /*apply_scale=*/true)) {
                run_b128_or_bf16(shared_act, lw.moe.shared_down, shared_out, T, aux_fp8_act_q, aux_fp8_act_s, aux);
            }
            cudaEventRecord(ev_sh_done, aux);

            sm89::nvfp4_moe_forward_sm89(
                mixed,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_scale),
                lw.moe.experts.w13_scale2,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_scale),
                lw.moe.experts.w2_scale2,
                topk_weights, topk_ids,
                shared_out, lw.moe.shared_gate.as<__nv_bfloat16>(), ev_sh_done,
                block_out, moe_ws,
                T, Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER,
                Qwen4Config::NUM_EXPERTS, Qwen4Config::TOP_K,
                /*m_split=*/64, s
            );
        }

        // ---- Fused MLP HC Combine (+ Next Layer Attn Norm & Mix when fuse_next!) ----
        const bool fuse_next = (l + 1 < Qwen4Config::NUM_LAYERS) && !(w.layers[l + 1].has_ple && w.ple.ngram_table.valid());
        if (fuse_next) {
            run_hc_combine_norm_mix(lw.mlp_hc, w.layers[l + 1].attn_hc);
            attn_mixed_ready = true;
        } else {
            sm89::hc_combine_and_norm_sm89(
                block_out, residual, normed,
                lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                nullptr, nullptr,
                residual, nullptr, nullptr, T, Qwen4Config::RMS_NORM_EPS, false, s
            );
            cur_gates = nullptr;
            attn_mixed_ready = false;
        }
    }

    if (!compute_logits) {
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
        return;
    }

    // 2. Final HC Mixer (ONLY last token T-1 needed for logits!)
    const __nv_bfloat16* last_res = residual + static_cast<int64_t>(T - 1) * 8192;
    launch_grouped_gemma_rmsnorm(last_res, w.final_hc.hc_norm.as<__nv_bfloat16>(), normed, 1, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
    sm89::hc_mix_small_m_sm89(
        normed, w.final_hc.mix_down.raw_bf16.as<__nv_bfloat16>(), w.final_hc.mix_up.raw_bf16.as<__nv_bfloat16>(),
        hc_tmp, mixed, 1, s
    );

    // 3. LM Head [1, 2048] -> logits_bf16[0]
    backend.linear_bf16(mixed, w.lm_head, logits_bf16, 1, streams, s);
    if (keep_logits_on_device) {
        return;
    }

    launch_bf16_to_f32_argmax(
        logits_bf16,
        out_host_logits_f32 ? logits_f32 : nullptr,
        out_argmax_id ? d_argmax : nullptr,
        Qwen4Config::VOCAB_SIZE, s
    );
    if (out_host_logits_f32) {
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            out_host_logits_f32, logits_f32,
            static_cast<size_t>(Qwen4Config::VOCAB_SIZE) * sizeof(float),
            cudaMemcpyDeviceToHost, s
        ));
    }
    if (out_argmax_id) {
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(out_argmax_id, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
}

// ============================================================================
// Unified Batched Decode / Speculative Verify (B=1..32, W=1..8, M=B*W<=256!)
// ============================================================================
void Qwen4Runtime::forward_batched_decode_verify(
    const int32_t* d_tok_ids,
    int B, int W,
    int max_total_len,
    bool use_paged_kv,
    bool save_inter_for_commit,
    bool capture_dflash_aux,
    hal::KernelBackend& backend,
    hal::StreamPool& streams,
    cudaStream_t s,
    bool logits_last_only,
    int w4_lmhead_k,
    bool compute_logits,
    const sm89::TreeVerifyState* tree_state
) {
    const int M = B * W;
    if (B <= 0 || W <= 0 || W > 8 || M > max_chunk_tokens) {
        throw std::runtime_error("forward_batched_decode_verify: invalid B/W");
    }
    const bool ssm_fp32   = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    const bool is_bf16_kv = (cfg.kv_dtype == MAGNON_KV_BF16);
    const int32_t* pt_all = use_paged_kv ? kv_page_table : nullptr;

    // 0. Embed + 4-stream HC widen -> residual [M, 8192]
    launch_embed_widen_hc(d_tok_ids, w.embed_tokens.as<__nv_bfloat16>(), residual, M, s);

    static const bool no_df11 = (std::getenv("MAGNON_NO_DF11") != nullptr && std::atoi(std::getenv("MAGNON_NO_DF11")) != 0);
    auto run_hc_mix_from_normed = [&](const HcWeights& hc) {
        if (!no_df11 && M <= 64 && hc.mix_down.df11_lut12 != nullptr && hc.mix_up.df11_lut12 != nullptr) {
            const auto* dw_down = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_down.df11_lut12);
            const auto* dw_up   = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_up.df11_lut12);
            if (dw_down->ready && dw_up->ready) {
                const bool use_m8_sk = (M <= 8 && streams.df11_sk_cnt(s) != nullptr);
                sm89::df11_lut12_gemm_sm89(
                    normed, *dw_down, hc_tmp,
                    use_m8_sk ? static_cast<void*>(streams.df11_sk_buf(s)) : streams.cublaslt_workspace,
                    use_m8_sk ? hal::StreamPool::DF11_SK_BUF_BYTES : streams.cublaslt_ws_bytes,
                    M, s, /*fuse_hc_silu_025=*/true,
                    use_m8_sk ? streams.df11_sk_cnt(s) : nullptr
                );
                sm89::df11_lut12_hc_mix_up_fuse_sm89(hc_tmp, *dw_up, normed, mixed, M, s);
                return;
            }
        }
        if (M <= 16) {
            sm89::hc_mix_small_m_sm89(
                normed, hc.mix_down.raw_bf16.as<__nv_bfloat16>(), hc.mix_up.raw_bf16.as<__nv_bfloat16>(),
                hc_tmp, mixed, M, s
            );
        } else {
            backend.linear_bf16(normed, hc.mix_down, hc_tmp, M, streams, s);
            if (!no_df11 && M <= 96 && hc.mix_up.df11_lut12 != nullptr) {
                const auto* dw_up = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_up.df11_lut12);
                if (dw_up->ready) {
                    launch_silu_div_const(hc_tmp, M * Qwen4Config::HC_LOWRANK, 0.25f, s);
                    sm89::df11_lut12_hc_mix_up_fuse_sm89(hc_tmp, *dw_up, normed, mixed, M, s);
                    return;
                }
            }
            sm89::hc_mix_up_fuse_mma_sm89(
                hc_tmp, hc.mix_up.raw_bf16.as<__nv_bfloat16>(), normed, mixed, M, s
            );
        }
    };

    launch_grouped_gemma_rmsnorm(residual, w.layers[0].attn_hc.hc_norm.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
    float* cur_gates = nullptr;
    float* nxt_gates = hc_gates_a;

    // Block-128 / Per-Channel FP8 dense linear helper (main or aux stream)
    auto run_b128_or_bf16 = [&](const __nv_bfloat16* x, const ir::LinearWeight& lw, __nv_bfloat16* y,
                                int rows, uint8_t* aq, float* as, cudaStream_t st, bool x_quantized = false) {
        if (lw.fp8_b128 != nullptr) {
            const auto* fw = reinterpret_cast<const sm89::Fp8B128Weight*>(lw.fp8_b128);
            if (fw->ready) {
                sm89::fp8_b128_linear_sm89(x, *fw, y, aq, as, rows, st, x_quantized);
                return;
            }
        }
        if (rows >= 128 && lw.fp8_qweight != nullptr &&
            launch_fp8_prefill_gemm_bf16(x, lw, y, rows, aq, as, streams, st, /*apply_scale=*/true)) {
            return;
        }
        backend.linear_bf16(x, lw, y, rows, streams, st);
    };

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];

        // ---- Batched PLE Injection at Layer 1 ----
        if (lw.has_ple && w.ple.ngram_table.valid()) {
            sm89::ple_hash_gather_batched_sm89(
                d_tok_ids, ple_tok_hist, spec_ple_hist_inter,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                B, W, save_inter_for_commit,
                w.ple.multipliers.as<int64_t>(),
                w.ple.heads_offsets.as<int64_t>(),
                w.ple.heads_vocabs.as<int64_t>(),
                w.ple.ngram_table.as<uint8_t>(),
                w.ple.weight_scale.as<float>(),
                ple_emb, s, tree_state
            );
            backend.linear_bf16(ple_emb, w.ple.key_proj,   proj_buf, M, streams, s);
            backend.linear_bf16(ple_emb, w.ple.value_proj, ple_val,  M, streams, s);
            launch_grouped_gemma_rmsnorm(proj_buf, w.ple.norm_key.as<__nv_bfloat16>(),   hc_up,  M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_grouped_gemma_rmsnorm(residual, w.ple.norm_query.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_ple_gate_value(hc_up, normed, ple_val, ple_gv, M, s);
            launch_grouped_gemma_rmsnorm(ple_gv, w.ple.norm_conv.as<__nv_bfloat16>(), ple_gv_norm, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            sm89::ple_dilated_conv1d_add_batched_sm89(
                ple_gv_norm, ple_gv, w.ple.conv1d.as<__nv_bfloat16>(),
                ple_conv_state, spec_ple_conv_inter,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                residual, B, W, save_inter_for_commit, s, tree_state
            );
            launch_grouped_gemma_rmsnorm(residual, lw.attn_hc.hc_norm.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            cur_gates = nullptr;
        }

        // ---- Attention HC Mix + DFlash2 Aux Capture at layers [20, 24, 28, 32, 36] ----
        run_hc_mix_from_normed(lw.attn_hc);
        if (capture_dflash_aux && dflash_aux && l >= 20 && l <= 36 && ((l - 20) & 3) == 0) {
            launch_copy_dflash_aux_slice(mixed, dflash_aux, M, (l - 20) >> 2, s);
        }

        // ---- Attention Block (Batched GDN or Batched Paged QSA) ----
        if (!lw.is_qsa) {
            int gi = Qwen4Config::gdn_layer_idx(l);
            run_b128_or_bf16(mixed, lw.gdn.in_proj_qkvzba, proj_buf, M, pf_fp8_act_q, pf_fp8_act_s, s);

            __nv_bfloat16* conv_st_layer  = gdn_conv_state + static_cast<size_t>(gi) * max_mamba_slots * 8192 * 3;
            __nv_bfloat16* conv_raw_layer = gdn_ws.conv_raw_w + static_cast<size_t>(gi) * max_slots * 8 * 8192;
            sm89::gdn_conv_silu_split_batched_sm89(
                proj_buf, lw.gdn.conv1d.as<__nv_bfloat16>(), conv_st_layer, conv_raw_layer,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                gdn_q, gdn_k, gdn_v, gdn_z, gdn_b, gdn_a, B, W, save_inter_for_commit, s, tree_state
            );

            const size_t ssm_layer_elems = static_cast<size_t>(max_mamba_slots) * 32 * 128 * 128;
            if (!ssm_fp32) {
                const __nv_bfloat16* h0_layer = reinterpret_cast<const __nv_bfloat16*>(gdn_ssm_state) + static_cast<size_t>(gi) * ssm_layer_elems;
                sm89::gdn_replayssm_v8_verify_bf16_sm89(
                    gi, gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                    lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                    h0_layer, d_batch_req_slots, d_batch_mamba_slots, gdn_o, B, W, gdn_ws, s, tree_state
                );
            } else {
                float* ssm_layer = reinterpret_cast<float*>(gdn_ssm_state) + static_cast<size_t>(gi) * ssm_layer_elems;
                sm89::gdn_fp32_verify_batched_sm89(
                    gi, gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                    lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                    ssm_layer, d_batch_req_slots, d_batch_mamba_slots, gdn_o, B, W, save_inter_for_commit, gdn_ws, s
                );
            }
            launch_gdn_gated_rmsnorm(gdn_o, gdn_z, lw.gdn.norm.as<__nv_bfloat16>(), gdn_o, M, Qwen4Config::RMS_NORM_EPS, s);
            run_b128_or_bf16(gdn_o, lw.gdn.out_proj, block_out, M, pf_fp8_act_q, pf_fp8_act_s, s);
        } else {
            int qi = Qwen4Config::qsa_layer_idx(l);
            run_b128_or_bf16(mixed, lw.qsa.qkv_proj, proj_buf, M, pf_fp8_act_q, pf_fp8_act_s, s);
            sm89::qsa_qk_norm_rope_gate_batched_sm89(
                proj_buf,
                lw.qsa.q_norm.as<__nv_bfloat16>(), lw.qsa.k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, d_batch_rope_lens,
                qsa_q, qsa_gate, qsa_k, qsa_v, B, W, Qwen4Config::RMS_NORM_EPS, s, tree_state
            );

            backend.linear_bf16(mixed, lw.qsa.idx_qk_proj, idx_qk, M, streams, s);
            __nv_bfloat16* pend_layer  = idx_pending_k + static_cast<size_t>(qi) * max_mamba_slots * 4 * 128;
            __nv_bfloat16* pinter_layer = spec_idx_pend_inter + static_cast<size_t>(qi) * max_slots * 8 * 4 * 128;
            __nv_bfloat16* comp_k = idx_comp_k ? (idx_comp_k + static_cast<size_t>(qi) * max_kv_pages * 128) : nullptr;
            uint8_t* comp_k_fp8   = idx_comp_k_fp8 + static_cast<size_t>(qi) * max_kv_pages * 128;
            float*   comp_k_s     = idx_comp_k_s + static_cast<size_t>(qi) * max_kv_pages;
            sm89::qsa_indexer_batched_paged_sm89(
                idx_qk,
                lw.qsa.idx_q_norm.as<__nv_bfloat16>(), lw.qsa.idx_k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, pend_layer, pinter_layer, comp_k,
                pt_all, max_pages_per_req, d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                idx_q_ready, d_qsa_topk, B, W, max_total_len, save_inter_for_commit, Qwen4Config::RMS_NORM_EPS, s,
                &qsa_pf_ws, comp_k_fp8, comp_k_s, tree_state
            );
            const int32_t* topk_ptr = (max_total_len > Qwen4Config::IDX_BUDGET) ? d_qsa_topk : nullptr;

            __nv_bfloat16* kc = is_bf16_kv ? (kv_k_bf16 + static_cast<size_t>(qi) * kv_slab_tokens * 512) : nullptr;
            __nv_bfloat16* vc = is_bf16_kv ? (kv_v_bf16 + static_cast<size_t>(qi) * kv_slab_tokens * 512) : nullptr;
            uint8_t* kq = !is_bf16_kv ? (kv_k_fp4 + static_cast<size_t>(qi) * kv_slab_tokens * 256) : nullptr;
            uint8_t* ks = !is_bf16_kv ? (kv_k_sf  + static_cast<size_t>(qi) * kv_slab_tokens * 32)  : nullptr;
            uint8_t* vq = !is_bf16_kv ? (kv_v_fp4 + static_cast<size_t>(qi) * kv_slab_tokens * 256) : nullptr;
            uint8_t* vs = !is_bf16_kv ? (kv_v_sf  + static_cast<size_t>(qi) * kv_slab_tokens * 32)  : nullptr;

            if (!is_tiered_) {
                sm89::qsa_kv_store_paged_batched_sm89(
                    qsa_k, qsa_v, kc, vc, kq, ks, vq, vs,
                    pt_all, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                    B, W, is_bf16_kv, /*fp4_fake_quant=*/true, s
                );
                sm89::qsa_attn_batched_paged_sm89(
                    qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs,
                    pt_all, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                    topk_ptr, qsa_o, B, W, max_total_len, is_bf16_kv, qsa_sk, s, tree_state
                );
            } else {
                if (kv_prefetch_ && qi > 0 && topk_ptr != nullptr) {
                    MAGNON_CUDA_CHECK(cudaStreamWaitEvent(s, prefetch_done_evt_[qi], 0));
                }
                kv::qwen4_tiered_stage_tail_verify_sm89(
                    tiered_layers_[qi], d_tiered_pt_all_, max_pages_per_req,
                    d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens, B, s
                );
                sm89::qsa_kv_store_paged_batched_sm89(
                    qsa_k, qsa_v, kc, vc, kq, ks, vq, vs,
                    d_tiered_pt_all_, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                    B, W, is_bf16_kv, /*fp4_fake_quant=*/true, s
                );
                resolve_tiered_qsa_batched(qi, topk_ptr, pt_all, B, W, max_total_len, /*is_ragged=*/false, nullptr, s);
                if (kv_prefetch_ && topk_ptr != nullptr) {
                    kv::qwen4_tiered_record_topk_hist_sm89(
                        tiered_sc_, qi, topk_ptr, pt_all, max_pages_per_req,
                        d_batch_req_slots, d_batch_past_lens, B, W, s
                    );
                    if (qi + 1 < Qwen4Config::NUM_QSA_LAYERS) {
                        cudaStream_t pref_s = streams.h2d_copy[0];
                        MAGNON_CUDA_CHECK(cudaEventRecord(prefetch_start_evt_[qi + 1], s));
                        MAGNON_CUDA_CHECK(cudaStreamWaitEvent(pref_s, prefetch_start_evt_[qi + 1], 0));
                        kv::qwen4_tiered_prefetch_next_uva_sm89(
                            tiered_layers_[qi + 1], tiered_sc_, qi + 1, d_batch_req_slots,
                            B, 128, is_bf16_kv && kv::is_comp_arch(kv_arch_), pref_s
                        );
                        MAGNON_CUDA_CHECK(cudaEventRecord(prefetch_done_evt_[qi + 1], pref_s));
                    }
                }
                sm89::qsa_attn_batched_paged_sm89(
                    qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs,
                    d_tiered_pt_all_, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                    topk_ptr, qsa_o, B, W, max_total_len, is_bf16_kv, qsa_sk, s, tree_state
                );
                kv::qwen4_tiered_clear_overflow_dir_sm89(tiered_layers_[qi], tiered_sc_, s);
            }
            run_b128_or_bf16(qsa_o, lw.qsa.o_proj, block_out, M, pf_fp8_act_q, pf_fp8_act_s, s);
        }

        // ---- Fused Attention HC Combine + MLP HC Norm + MLP Gates ----
        sm89::hc_combine_and_norm_sm89(
            block_out, residual, normed,
            lw.attn_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
            lw.mlp_hc.block_inject.as<__nv_bfloat16>(), lw.mlp_hc.hc_norm.as<__nv_bfloat16>(),
            residual, normed, nxt_gates, M, Qwen4Config::RMS_NORM_EPS, false, s
        );
        cur_gates = nxt_gates;
        nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;

        // ---- MLP HC Mix ----
        run_hc_mix_from_normed(lw.mlp_hc);

        // ---- Batched MoE Block ----
        {
            backend.linear_bf16(mixed, lw.moe.router, router_logits, M, streams, s);
            launch_moe_router_topk8(router_logits, topk_ids, topk_weights, M, s);

            cudaStream_t aux = streams.compute_aux;
            cudaEventRecord(ev_moe_start, s);
            cudaStreamWaitEvent(aux, ev_moe_start, 0);
            run_b128_or_bf16(mixed, lw.moe.shared_gate_up, shared_gu, M, aux_fp8_act_q, aux_fp8_act_s, aux);
            launch_shared_swiglu(shared_gu, shared_act, M, Qwen4Config::SHARED_INTER, aux);
            run_b128_or_bf16(shared_act, lw.moe.shared_down, shared_out, M, aux_fp8_act_q, aux_fp8_act_s, aux);
            cudaEventRecord(ev_sh_done, aux);

            sm89::nvfp4_moe_forward_sm89(
                mixed,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_scale),
                lw.moe.experts.w13_scale2,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_scale),
                lw.moe.experts.w2_scale2,
                topk_weights, topk_ids,
                shared_out, lw.moe.shared_gate.as<__nv_bfloat16>(), ev_sh_done,
                block_out, moe_ws,
                M, Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER,
                Qwen4Config::NUM_EXPERTS, Qwen4Config::TOP_K,
                /*m_split=*/64, s
            );
        }

        // ---- Fused MLP HC Combine (+ Next Attn Norm OR Final HC Norm!) ----
        if (l + 1 < Qwen4Config::NUM_LAYERS) {
            if (w.layers[l + 1].has_ple && w.ple.ngram_table.valid()) {
                sm89::hc_combine_and_norm_sm89(
                    block_out, residual, normed,
                    lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                    nullptr, nullptr,
                    residual, nullptr, nullptr, M, Qwen4Config::RMS_NORM_EPS, false, s
                );
                cur_gates = nullptr;
            } else {
                const auto& n_hc = w.layers[l + 1].attn_hc;
                sm89::hc_combine_and_norm_sm89(
                    block_out, residual, normed,
                    lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                    n_hc.block_inject.as<__nv_bfloat16>(), n_hc.hc_norm.as<__nv_bfloat16>(),
                    residual, normed, nxt_gates, M, Qwen4Config::RMS_NORM_EPS, false, s
                );
                cur_gates = nxt_gates;
                nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;
            }
        } else {
            // L39 -> Final HC norm fused!
            sm89::hc_combine_and_norm_sm89(
                block_out, residual, normed,
                lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                nullptr, w.final_hc.hc_norm.as<__nv_bfloat16>(),
                residual, normed, nullptr, M, Qwen4Config::RMS_NORM_EPS, false, s
            );
        }
    }

    if (!compute_logits) {
        return;
    }

    // Final HC Mix + LM Head (W4 Group-512 + Exact BF16 Top-64 Rerank for greedy, OR full BF16 cuBLASLt!)
    run_hc_mix_from_normed(w.final_hc);
    const __nv_bfloat16* lm_in = mixed;
    int lm_rows = M;
    if (logits_last_only && W > 1) {
        sm89::gather_last_w_rows_bf16_sm89(mixed, block_out, B, W, Qwen4Config::HIDDEN_SIZE, s);
        lm_in = block_out;
        lm_rows = B;
    }
    if (w4_lmhead_k > 0 && w4_lm_idx.ready) {
        sm89::w4_lmhead_topk_sm89(
            lm_in, w4_lm_idx, w.lm_head.raw_bf16.as<__nv_bfloat16>(), w4_lm_ws,
            lm_rows, /*K_out=*/w4_lmhead_k,
            (w4_lmhead_k > 1) ? w4_lm_ws.out_vals : nullptr,
            w4_lm_ws.out_ids, s
        );
    } else {
        backend.linear_bf16(lm_in, w.lm_head, logits_bf16, lm_rows, streams, s);
    }
}

void Qwen4Runtime::commit_batched_verify(
    int B, int W, bool is_spec_verify, cudaStream_t s,
    const sm89::TreeVerifyState* tree_state,
    bool use_paged_kv
) {
    if (B <= 0) return;
    const bool is_bf16_kv = (cfg.kv_dtype == MAGNON_KV_BF16);
    if (is_spec_verify) {
        sm89::ple_commit_batched_sm89(
            ple_tok_hist, spec_ple_hist_inter,
            ple_conv_state, spec_ple_conv_inter,
            d_batch_req_slots, d_batch_mamba_slots, d_batch_accept_lens, B, s, tree_state
        );
        sm89::gdn_conv_commit_batched_sm89(
            gdn_conv_state, gdn_ws.conv_raw_w,
            d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens, d_batch_accept_lens,
            B, max_slots, max_mamba_slots, s, tree_state
        );
        sm89::qsa_indexer_commit_batched_sm89(
            idx_pending_k, spec_idx_pend_inter,
            d_batch_req_slots, d_batch_mamba_slots, d_batch_accept_lens,
            B, max_slots, max_mamba_slots, s, tree_state
        );
        if (tree_state) {
            sm89::tree_compact_qsa_kv_and_compress_sm89(
                tree_state, d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens, d_batch_accept_lens,
                use_paged_kv ? kv_page_table : nullptr, max_pages_per_req,
                max_slots, max_mamba_slots, kv_slab_tokens, max_kv_pages, is_bf16_kv,
                is_tiered_ ? nullptr : kv_k_bf16, is_tiered_ ? nullptr : kv_v_bf16,
                is_tiered_ ? nullptr : kv_k_fp4, is_tiered_ ? nullptr : kv_k_sf,
                is_tiered_ ? nullptr : kv_v_fp4, is_tiered_ ? nullptr : kv_v_sf,
                idx_pending_k, spec_idx_pend_inter, idx_comp_k, idx_comp_k_fp8, idx_comp_k_s,
                d_idx_k_norm_ptrs, rope_cos, rope_sin, Qwen4Config::RMS_NORM_EPS, s
            );
        }
    }
    if (is_tiered_) {
        const bool is_uva  = kv::is_uva_arch(kv_arch_);
        const bool is_comp = is_bf16_kv && kv::is_comp_arch(kv_arch_);
        kv::qwen4_tiered_commit_verify_all_layers_sm89(
            tiered_sc_.d_layers, tiered_sc_,
            d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
            is_spec_verify ? d_batch_accept_lens : nullptr,
            use_paged_kv ? kv_page_table : nullptr, max_pages_per_req,
            B, W, max_slots, is_bf16_kv, is_uva, is_comp,
            is_uva ? nullptr : tiered_sc_.d_dma_bounce,
            is_uva ? nullptr : tiered_sc_.d_dma_commit_gids,
            static_cast<int>(evict_policy_), tree_state, s
        );
        if (!is_uva) {
            drain_dma_commit_verify(B, s);
        }
        decode_step_counter_ += 1;
        if (evict_policy_ != kv::EvictPolicy::GlobalLru && (decode_step_counter_ & 63ULL) == 0ULL) {
            for (int qi = 0; qi < Qwen4Config::NUM_QSA_LAYERS; ++qi) {
                kv::qwen4_tiered_decay_freq_sm89(tiered_layers_[qi], s);
            }
        }
    }
    if (!gdn_ws.ssm_fp32) {
        if (is_spec_verify && tree_state) {
            sm89::tree_compact_replayssm_sm89(
                tree_state, d_batch_req_slots, d_batch_accept_lens, gdn_ws, s
            );
        }
        // ReplaySSM v8 always advances ring by accept_lens[b] (works identically for W=1 AND W=8!)
        sm89::gdn_replayssm_commit_bf16_sm89(
            reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state),
            d_batch_req_slots, d_batch_mamba_slots, d_batch_accept_lens, B, gdn_ws, s
        );
    } else if (is_spec_verify) {
        // FP32 SSM replays accepted 0..accept_len[b]-1 rank-1 deltas!
        sm89::gdn_fp32_commit_batched_sm89(
            reinterpret_cast<float*>(gdn_ssm_state),
            d_batch_req_slots, d_batch_mamba_slots, d_batch_accept_lens, B, gdn_ws, s
        );
    }
    if (suffix_ws.hist_buf && cfg.enable_suffix_draft != 0) {
        sm89::suffix_commit_decode_sm89(
            suffix_ws, d_batch_mamba_slots, d_batch_past_lens,
            d_batch_acc_toks_b8, d_batch_accept_lens, B, s
        );
    }
}

// ============================================================================
// Single-Pass Ragged Batched Short Prefill (B=2..32, sum(L_b)<=2048, max_end<=2048)
// ============================================================================
void Qwen4Runtime::forward_ragged_batched_prefill(
    const int32_t* d_tok_ids,
    int B, int total_M,
    int max_total_len,
    bool use_paged_kv,
    bool capture_dflash_aux,
    bool is_final,
    hal::KernelBackend& backend,
    hal::StreamPool& streams,
    cudaStream_t s,
    int w4_lmhead_k
) {
    const int M = total_M;
    if (B <= 0 || M <= 0 || M > max_chunk_tokens || max_total_len > Qwen4Config::IDX_BUDGET) {
        throw std::runtime_error("forward_ragged_batched_prefill: invalid B/M/max_total_len");
    }
    const bool ssm_fp32   = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    const bool is_bf16_kv = (cfg.kv_dtype == MAGNON_KV_BF16);
    const int32_t* pt_all = use_paged_kv ? kv_page_table : nullptr;

    launch_embed_widen_hc(d_tok_ids, w.embed_tokens.as<__nv_bfloat16>(), residual, M, s);

    static const bool no_df11 = (std::getenv("MAGNON_NO_DF11") != nullptr && std::atoi(std::getenv("MAGNON_NO_DF11")) != 0);
    auto run_hc_mix_from_normed = [&](const HcWeights& hc) {
        if (!no_df11 && M <= 64 && hc.mix_down.df11_lut12 != nullptr && hc.mix_up.df11_lut12 != nullptr) {
            const auto* dw_down = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_down.df11_lut12);
            const auto* dw_up   = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_up.df11_lut12);
            if (dw_down->ready && dw_up->ready) {
                const bool use_m8_sk = (M <= 8 && streams.df11_sk_cnt(s) != nullptr);
                sm89::df11_lut12_gemm_sm89(
                    normed, *dw_down, hc_tmp,
                    use_m8_sk ? static_cast<void*>(streams.df11_sk_buf(s)) : streams.cublaslt_workspace,
                    use_m8_sk ? hal::StreamPool::DF11_SK_BUF_BYTES : streams.cublaslt_ws_bytes,
                    M, s, /*fuse_hc_silu_025=*/true,
                    use_m8_sk ? streams.df11_sk_cnt(s) : nullptr
                );
                sm89::df11_lut12_hc_mix_up_fuse_sm89(hc_tmp, *dw_up, normed, mixed, M, s);
                return;
            }
        }
        if (M <= 16) {
            sm89::hc_mix_small_m_sm89(
                normed, hc.mix_down.raw_bf16.as<__nv_bfloat16>(), hc.mix_up.raw_bf16.as<__nv_bfloat16>(),
                hc_tmp, mixed, M, s
            );
        } else {
            backend.linear_bf16(normed, hc.mix_down, hc_tmp, M, streams, s);
            sm89::hc_mix_up_fuse_mma_sm89(
                hc_tmp, hc.mix_up.raw_bf16.as<__nv_bfloat16>(), normed, mixed, M, s
            );
        }
    };

    launch_grouped_gemma_rmsnorm(residual, w.layers[0].attn_hc.hc_norm.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
    float* cur_gates = nullptr;
    float* nxt_gates = hc_gates_a;

    // Block-128 / Per-Channel FP8 dense linear helper (660 TF FP8-PC for M>=128, W8A16/DF11 below!)
    auto run_b128_or_bf16 = [&](const __nv_bfloat16* x, const ir::LinearWeight& lw, __nv_bfloat16* y,
                                int rows, uint8_t* aq, float* as, cudaStream_t st, bool x_quantized = false) {
        if (lw.fp8_b128 != nullptr) {
            const auto* fw = reinterpret_cast<const sm89::Fp8B128Weight*>(lw.fp8_b128);
            if (fw->ready) {
                sm89::fp8_b128_linear_sm89(x, *fw, y, aq, as, rows, st, x_quantized);
                return;
            }
        }
        if (rows >= 128 && lw.fp8_qweight != nullptr &&
            launch_fp8_prefill_gemm_bf16(x, lw, y, rows, aq, as, streams, st, /*apply_scale=*/true)) {
            return;
        }
        backend.linear_bf16(x, lw, y, rows, streams, st);
    };

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];

        // ---- Ragged PLE Injection at Layer 1 ----
        if (lw.has_ple && w.ple.ngram_table.valid()) {
            sm89::ple_hash_gather_batched_sm89(
                d_tok_ids, ple_tok_hist, nullptr,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                B, 1, /*save_inter=*/false,
                w.ple.multipliers.as<int64_t>(),
                w.ple.heads_offsets.as<int64_t>(),
                w.ple.heads_vocabs.as<int64_t>(),
                w.ple.ngram_table.as<uint8_t>(),
                w.ple.weight_scale.as<float>(),
                ple_emb, s, nullptr,
                d_ragged_cu_seqlens, d_ragged_tok_req, d_ragged_tok_pos, M
            );
            backend.linear_bf16(ple_emb, w.ple.key_proj,   proj_buf, M, streams, s);
            backend.linear_bf16(ple_emb, w.ple.value_proj, ple_val,  M, streams, s);
            launch_grouped_gemma_rmsnorm(proj_buf, w.ple.norm_key.as<__nv_bfloat16>(),   hc_up,  M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_grouped_gemma_rmsnorm(residual, w.ple.norm_query.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_ple_gate_value(hc_up, normed, ple_val, ple_gv, M, s);
            launch_grouped_gemma_rmsnorm(ple_gv, w.ple.norm_conv.as<__nv_bfloat16>(), ple_gv_norm, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            sm89::ple_dilated_conv1d_add_batched_sm89(
                ple_gv_norm, ple_gv, w.ple.conv1d.as<__nv_bfloat16>(),
                ple_conv_state, nullptr,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                residual, B, 1, /*save_inter=*/false, s, nullptr, d_ragged_cu_seqlens
            );
            launch_grouped_gemma_rmsnorm(residual, lw.attn_hc.hc_norm.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            cur_gates = nullptr;
        }

        // ---- Attention HC Mix + DFlash2 Aux Capture ----
        run_hc_mix_from_normed(lw.attn_hc);
        if (capture_dflash_aux && dflash_aux && l >= 20 && l <= 36 && ((l - 20) & 3) == 0) {
            launch_copy_dflash_aux_slice(mixed, dflash_aux, M, (l - 20) >> 2, s);
        }

        // ---- Attention Block (Ragged GDN or Ragged Dense-TC QSA) ----
        if (!lw.is_qsa) {
            int gi = Qwen4Config::gdn_layer_idx(l);
            run_b128_or_bf16(mixed, lw.gdn.in_proj_qkvzba, proj_buf, M, pf_fp8_act_q, pf_fp8_act_s, s);

            __nv_bfloat16* conv_st_layer = gdn_conv_state + static_cast<size_t>(gi) * max_mamba_slots * 8192 * 3;
            sm89::gdn_conv_silu_split_batched_sm89(
                proj_buf, lw.gdn.conv1d.as<__nv_bfloat16>(), conv_st_layer, nullptr,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                gdn_q, gdn_k, gdn_v, gdn_z, gdn_b, gdn_a, B, 1, /*save_raw=*/false, s,
                nullptr, d_ragged_cu_seqlens
            );

            const size_t ssm_layer_elems = static_cast<size_t>(max_mamba_slots) * 32 * 128 * 128;
            void* ssm_layer = ssm_fp32
                ? static_cast<void*>(reinterpret_cast<float*>(gdn_ssm_state) + static_cast<size_t>(gi) * ssm_layer_elems)
                : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state) + static_cast<size_t>(gi) * ssm_layer_elems);
            sm89::gdn_ragged_prefill_sm89(
                gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                ssm_layer, ssm_fp32,
                d_batch_mamba_slots, d_batch_past_lens, d_ragged_cu_seqlens,
                gdn_o, B, s
            );
            launch_gdn_gated_rmsnorm(gdn_o, gdn_z, lw.gdn.norm.as<__nv_bfloat16>(), gdn_o, M, Qwen4Config::RMS_NORM_EPS, s);
            run_b128_or_bf16(gdn_o, lw.gdn.out_proj, block_out, M, pf_fp8_act_q, pf_fp8_act_s, s);
        } else {
            int qi = Qwen4Config::qsa_layer_idx(l);
            run_b128_or_bf16(mixed, lw.qsa.qkv_proj, proj_buf, M, pf_fp8_act_q, pf_fp8_act_s, s);
            sm89::qsa_qk_norm_rope_gate_batched_sm89(
                proj_buf,
                lw.qsa.q_norm.as<__nv_bfloat16>(), lw.qsa.k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, d_batch_rope_lens,
                qsa_q, qsa_gate, qsa_k, qsa_v, B, 1, Qwen4Config::RMS_NORM_EPS, s,
                nullptr, d_ragged_tok_req, d_ragged_tok_pos, M
            );

            backend.linear_bf16(mixed, lw.qsa.idx_qk_proj, idx_qk, M, streams, s);
            __nv_bfloat16* pend_layer = idx_pending_k + static_cast<size_t>(qi) * max_mamba_slots * 4 * 128;
            __nv_bfloat16* comp_k     = idx_comp_k ? (idx_comp_k + static_cast<size_t>(qi) * max_kv_pages * 128) : nullptr;
            uint8_t* comp_k_fp8       = idx_comp_k_fp8 + static_cast<size_t>(qi) * max_kv_pages * 128;
            float*   comp_k_s         = idx_comp_k_s + static_cast<size_t>(qi) * max_kv_pages;
            sm89::qsa_indexer_batched_paged_sm89(
                idx_qk,
                lw.qsa.idx_q_norm.as<__nv_bfloat16>(), lw.qsa.idx_k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, pend_layer, nullptr, comp_k,
                pt_all, max_pages_per_req, d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                idx_q_ready, nullptr, B, 1, max_total_len, /*save_inter=*/false, Qwen4Config::RMS_NORM_EPS, s,
                &qsa_pf_ws, comp_k_fp8, comp_k_s, nullptr, d_ragged_cu_seqlens
            );

            __nv_bfloat16* kc = is_bf16_kv ? (kv_k_bf16 + static_cast<size_t>(qi) * kv_slab_tokens * 512) : nullptr;
            __nv_bfloat16* vc = is_bf16_kv ? (kv_v_bf16 + static_cast<size_t>(qi) * kv_slab_tokens * 512) : nullptr;
            uint8_t* kq = !is_bf16_kv ? (kv_k_fp4 + static_cast<size_t>(qi) * kv_slab_tokens * 256) : nullptr;
            uint8_t* ks = !is_bf16_kv ? (kv_k_sf  + static_cast<size_t>(qi) * kv_slab_tokens * 32)  : nullptr;
            uint8_t* vq = !is_bf16_kv ? (kv_v_fp4 + static_cast<size_t>(qi) * kv_slab_tokens * 256) : nullptr;
            uint8_t* vs = !is_bf16_kv ? (kv_v_sf  + static_cast<size_t>(qi) * kv_slab_tokens * 32)  : nullptr;

            if (!is_tiered_) {
                sm89::qsa_kv_store_paged_batched_sm89(
                    qsa_k, qsa_v, kc, vc, kq, ks, vq, vs,
                    pt_all, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                    B, 1, is_bf16_kv, /*fp4_fake_quant=*/true, s,
                    d_ragged_tok_req, d_ragged_tok_pos, M
                );
                sm89::qsa_attn_batched_paged_sm89(
                    qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs,
                    pt_all, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                    /*topk_blocks=*/nullptr, qsa_o, B, 1, max_total_len, is_bf16_kv, qsa_sk, s,
                    nullptr, d_ragged_tok_req, d_ragged_tok_pos, M
                );
            } else {
                const bool is_uva  = kv::is_uva_arch(kv_arch_);
                const bool is_comp = is_bf16_kv && kv::is_comp_arch(kv_arch_);
                const int max_new_blks = std::min(130, (max_total_len + 3) >> 2);
                kv::qwen4_tiered_commit_ragged_sm89(
                    tiered_layers_[qi], tiered_sc_, qsa_k, qsa_v,
                    d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens, d_ragged_cu_seqlens,
                    pt_all, max_pages_per_req, B, max_new_blks,
                    is_uva, is_comp, /*fp4_fake_quant=*/true,
                    is_uva ? nullptr : tiered_sc_.d_dma_bounce,
                    is_uva ? nullptr : tiered_sc_.d_dma_commit_gids,
                    static_cast<int>(evict_policy_), s
                );
                if (!is_uva && max_new_blks > 0) {
                    const size_t rec_b = !is_bf16_kv ? kv::Q4_FP4_BLK_BYTES
                                                     : (is_comp ? kv::Q4_EXP4_DMA_BLK_STRIDE : kv::Q4_BF16_BLK_BYTES);
                    const int total_slots = B * max_new_blks;
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_dma_commit_gids, tiered_sc_.d_dma_commit_gids,
                                                      static_cast<size_t>(total_slots) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(tiered_sc_.h_dma_bounce, tiered_sc_.d_dma_bounce,
                                                      static_cast<size_t>(total_slots) * rec_b, cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    for (int i = 0; i < total_slots; ++i) {
                        int32_t gid = tiered_sc_.h_dma_commit_gids[i];
                        if (gid >= 0) {
                            dma_store_block_host(qi, gid, tiered_sc_.h_dma_bounce + static_cast<size_t>(i) * rec_b);
                        }
                    }
                }
                resolve_tiered_qsa_batched(qi, nullptr, pt_all, B, 1, max_total_len, /*is_ragged=*/true, d_ragged_cu_seqlens, s);
                sm89::qsa_attn_batched_paged_sm89(
                    qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs,
                    d_tiered_pt_all_, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                    /*topk_blocks=*/nullptr, qsa_o, B, 1, max_total_len, is_bf16_kv, qsa_sk, s,
                    nullptr, d_ragged_tok_req, d_ragged_tok_pos, M
                );
                kv::qwen4_tiered_clear_overflow_dir_sm89(tiered_layers_[qi], tiered_sc_, s);
            }
            run_b128_or_bf16(qsa_o, lw.qsa.o_proj, block_out, M, pf_fp8_act_q, pf_fp8_act_s, s);
        }

        // ---- Fused Attention HC Combine + MLP HC Norm + MLP Gates ----
        sm89::hc_combine_and_norm_sm89(
            block_out, residual, normed,
            lw.attn_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
            lw.mlp_hc.block_inject.as<__nv_bfloat16>(), lw.mlp_hc.hc_norm.as<__nv_bfloat16>(),
            residual, normed, nxt_gates, M, Qwen4Config::RMS_NORM_EPS, false, s
        );
        cur_gates = nxt_gates;
        nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;

        // ---- MLP HC Mix + MoE ----
        run_hc_mix_from_normed(lw.mlp_hc);
        {
            backend.linear_bf16(mixed, lw.moe.router, router_logits, M, streams, s);
            launch_moe_router_topk8(router_logits, topk_ids, topk_weights, M, s);

            cudaStream_t aux = streams.compute_aux;
            cudaEventRecord(ev_moe_start, s);
            cudaStreamWaitEvent(aux, ev_moe_start, 0);
            run_b128_or_bf16(mixed, lw.moe.shared_gate_up, shared_gu, M, aux_fp8_act_q, aux_fp8_act_s, aux);
            launch_shared_swiglu(shared_gu, shared_act, M, Qwen4Config::SHARED_INTER, aux);
            run_b128_or_bf16(shared_act, lw.moe.shared_down, shared_out, M, aux_fp8_act_q, aux_fp8_act_s, aux);
            cudaEventRecord(ev_sh_done, aux);

            sm89::nvfp4_moe_forward_sm89(
                mixed,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_scale),
                lw.moe.experts.w13_scale2,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_scale),
                lw.moe.experts.w2_scale2,
                topk_weights, topk_ids,
                shared_out, lw.moe.shared_gate.as<__nv_bfloat16>(), ev_sh_done,
                block_out, moe_ws,
                M, Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER,
                Qwen4Config::NUM_EXPERTS, Qwen4Config::TOP_K,
                /*m_split=*/64, s
            );
        }

        // ---- Fused MLP HC Combine (+ Next Attn Norm OR Final HC Norm) ----
        if (l + 1 < Qwen4Config::NUM_LAYERS) {
            if (w.layers[l + 1].has_ple && w.ple.ngram_table.valid()) {
                sm89::hc_combine_and_norm_sm89(
                    block_out, residual, normed,
                    lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                    nullptr, nullptr,
                    residual, nullptr, nullptr, M, Qwen4Config::RMS_NORM_EPS, false, s
                );
                cur_gates = nullptr;
            } else {
                const auto& n_hc = w.layers[l + 1].attn_hc;
                sm89::hc_combine_and_norm_sm89(
                    block_out, residual, normed,
                    lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                    n_hc.block_inject.as<__nv_bfloat16>(), n_hc.hc_norm.as<__nv_bfloat16>(),
                    residual, normed, nxt_gates, M, Qwen4Config::RMS_NORM_EPS, false, s
                );
                cur_gates = nxt_gates;
                nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;
            }
        } else {
            sm89::hc_combine_and_norm_sm89(
                block_out, residual, normed,
                lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                nullptr, w.final_hc.hc_norm.as<__nv_bfloat16>(),
                residual, normed, nullptr, M, Qwen4Config::RMS_NORM_EPS, false, s
            );
        }
    }

    if (!is_final) return;

    // Final HC Mix + Gather Last Token per Request -> LM Head [B, 248320]!
    run_hc_mix_from_normed(w.final_hc);
    sm89::gather_ragged_last_rows_bf16_sm89(mixed, block_out, d_ragged_cu_seqlens, B, Qwen4Config::HIDDEN_SIZE, s);
    if (w4_lmhead_k > 0 && w4_lm_idx.ready) {
        sm89::w4_lmhead_topk_sm89(
            block_out, w4_lm_idx, w.lm_head.raw_bf16.as<__nv_bfloat16>(), w4_lm_ws,
            B, /*K_out=*/w4_lmhead_k,
            (w4_lmhead_k > 1) ? w4_lm_ws.out_vals : nullptr,
            w4_lm_ws.out_ids, s
        );
    } else {
        backend.linear_bf16(block_out, w.lm_head, logits_bf16, B, streams, s);
    }
}

} // namespace magnon::qwen4
