// Magnon Qwen4-35B-A3B-NVFP4 + DFlash2-FP8 + 27L ViT Modular Runtime Adapter
// Implements magnon::runtime::IModelRuntime (zero behavioral change vs original engine_c_api.cpp).

#include "magnon/runtime/model_runtime.hpp"
#include "magnon/runtime/prefill_segments.hpp"
#include "magnon/pack_format.hpp"
#include "magnon/models/qwen4_model.hpp"
#include "magnon/models/dflash2_model.hpp"
#include "magnon/models/vision_model.hpp"
#include "magnon/kernels/hicache_sm89.hpp"

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <chrono>

namespace magnon::runtime {

using namespace magnon;
using namespace magnon::hal;
using namespace magnon::ir;

namespace {

struct PinnedDecodeStaging {
    int32_t req_slots[32];
    int32_t mamba_slots[32];
    int32_t past_lens[32];
    int32_t rope_lens[32];
    int32_t anchor_ids[32];
    int32_t active_b;
    sm89::GpuSamplingConfig scfg[32];
    float   df_temps[32];
    int8_t  df_greedy[32];
    float   df_unif[32 * 7];
};

struct DecodeGraphEntry {
    int seen_count = 0; // 0=cold, 1=warmed(capture next), 2=captured, -1=disabled
    cudaGraphExec_t exec = nullptr;
};

struct HiCacheHostPool {
    static constexpr size_t PINNED_BOUNCE_BYTES = 16ULL * 1024 * 1024;

    bool     enabled            = false;
    bool     is_bf16_kv         = false;
    bool     ssm_fp32           = false;
    bool     has_suffix         = false;
    bool     has_dflash2        = false;
    size_t   page_bytes         = 0;
    size_t   mamba_slot_bytes   = 0;
    int32_t  l2_kv_pages        = 0;
    int32_t  l2_mamba_slots     = 0;
    uint8_t* l2_kv_base         = nullptr;
    size_t   l2_kv_mmap_bytes   = 0;
    uint8_t* l2_mamba_base      = nullptr;
    size_t   l2_mamba_mmap_bytes = 0;
    uint8_t* pinned_bounce      = nullptr;
    std::vector<int32_t> l2_mrope_deltas;

    void release() {
        if (l2_kv_base && l2_kv_base != MAP_FAILED) {
            munmap(l2_kv_base, l2_kv_mmap_bytes);
        }
        if (l2_mamba_base && l2_mamba_base != MAP_FAILED) {
            munmap(l2_mamba_base, l2_mamba_mmap_bytes);
        }
        if (pinned_bounce) {
            cudaFreeHost(pinned_bounce);
        }
        l2_kv_base = nullptr;
        l2_kv_mmap_bytes = 0;
        l2_mamba_base = nullptr;
        l2_mamba_mmap_bytes = 0;
        pinned_bounce = nullptr;
        l2_mrope_deltas.clear();
        l2_kv_pages = 0;
        l2_mamba_slots = 0;
        enabled = false;
    }
};


class Qwen4RuntimeAdapter final : public IModelRuntime {
public:
    std::unique_ptr<qwen4::Qwen4Runtime> qwen4_rt;
    std::unique_ptr<dflash2::DFlash2Runtime> dflash2_rt;
    std::unique_ptr<vision::VisionRuntime> vision_rt;
    std::vector<float> host_logits_buf;
    PinnedDecodeStaging* h_stage = nullptr;
    HiCacheHostPool hicache{};
    uint8_t* nvme_pinned_bounce = nullptr;
    static constexpr size_t NVME_BOUNCE_BYTES = 16ULL * 1024 * 1024;
    std::unordered_map<uint64_t, DecodeGraphEntry> decode_graphs;
    float    ema_accept_len   = 4.0f;
    uint64_t bypass_probe_ctr = 0;

    Qwen4RuntimeAdapter() {
        MAGNON_CUDA_CHECK(cudaHostAlloc(&h_stage, sizeof(PinnedDecodeStaging), cudaHostAllocDefault));
    }

    ~Qwen4RuntimeAdapter() override {
        cleanup();
    }

    void cleanup() {
        for (auto& kv : decode_graphs) {
            if (kv.second.exec) {
                cudaGraphExecDestroy(kv.second.exec);
                kv.second.exec = nullptr;
            }
        }
        decode_graphs.clear();
        if (h_stage) {
            cudaFreeHost(h_stage);
            h_stage = nullptr;
        }
        if (nvme_pinned_bounce) {
            cudaFreeHost(nvme_pinned_bounce);
            nvme_pinned_bounce = nullptr;
        }
        hicache.release();
        vision_rt.reset();
        dflash2_rt.reset();
        qwen4_rt.reset();
    }

    MagnonModelArch arch() const override { return MAGNON_ARCH_QWEN4_35B_NVFP4; }
    const char* name() const override { return "Qwen4-35B-A3B-NVFP4"; }
    MagnonModelSpec model_spec() const override {
        MagnonModelSpec s{};
        s.model_arch          = MAGNON_ARCH_QWEN4_35B_NVFP4;
        s.vocab_size          = qwen4::Qwen4Config::VOCAB_SIZE;
        s.hidden_size         = qwen4::Qwen4Config::HIDDEN_SIZE;
        s.kv_page_size        = 4;
        s.max_spec_tokens     = 8;
        s.has_recurrent_state = 1;
        s.vision_hidden_size  = vision::VisionConfig::OUT_HIDDEN_SIZE;
        s.swa_window_size     = 0;
        return s;
    }

    void shutdown(EngineContext& ctx) override {
        cudaSetDevice(ctx.cfg.device_id);
        cudaDeviceSynchronize();
        cleanup();
    }

    MagnonStatus finalize_load(EngineContext& ctx) override;
    MagnonStatus warmup_graphs(EngineContext& ctx) override;
    MagnonStatus encode_vision(
        EngineContext& ctx,
        const uint16_t* host_patches_bf16, int32_t num_patches,
        int32_t grid_t, int32_t grid_h, int32_t grid_w,
        uint16_t* out_embeds_bf16, int32_t* out_num_tokens
    ) override;
    MagnonStatus prefill(
        EngineContext& ctx, const MagnonPrefillReq* reqs, int32_t num_reqs, MagnonStepResult* out_results
    ) override;
    MagnonStatus decode_step(
        EngineContext& ctx, const MagnonDecodeReq* reqs, int32_t num_reqs, MagnonStepResult* out_results
    ) override;
    MagnonStatus eval_last_logits(
        EngineContext& ctx, const int32_t* token_ids, int32_t num_tokens, float* out_logits_f32, int32_t vocab_size
    ) override;
    MagnonStatus clone_mamba_state(EngineContext& ctx, int32_t src_slot, int32_t dst_slot) override;
    MagnonStatus reset_req_slot(EngineContext& ctx, int32_t req_slot) override;
    MagnonStatus hicache_init(
        EngineContext& ctx, uint64_t host_budget_bytes, int32_t* out_l2_kv_pages, int32_t* out_l2_mamba_slots
    ) override;
    MagnonStatus hicache_offload_pages(
        EngineContext& ctx, const int32_t* gpu_page_ids, const int32_t* l2_page_ids, int32_t num_pages
    ) override;
    MagnonStatus hicache_load_pages(
        EngineContext& ctx, const int32_t* l2_page_ids, const int32_t* gpu_page_ids, int32_t num_pages
    ) override;
    MagnonStatus hicache_offload_mamba(
        EngineContext& ctx, int32_t gpu_mamba_slot, int32_t l2_mamba_slot
    ) override;
    MagnonStatus hicache_load_mamba(
        EngineContext& ctx, int32_t l2_mamba_slot, int32_t gpu_mamba_slot
    ) override;

    MagnonStatus get_tiered_kv_stats(EngineContext& ctx, MagnonTieredKvStats* out) override;
    MagnonStatus invalidate_kv_pages(EngineContext& ctx, const int32_t* page_ids, int32_t num_pages) override;
    MagnonStatus kv_page_export_bytes(EngineContext& ctx, uint64_t* out_page_b, uint64_t* out_state_b) override;
    MagnonStatus export_pages_to_host(
        EngineContext& ctx, const int32_t* page_ids, int32_t num_pages, void* host_dst, uint64_t dst_bytes
    ) override;
    MagnonStatus import_pages_from_host(
        EngineContext& ctx, const int32_t* page_ids, int32_t num_pages, const void* host_src, uint64_t src_bytes
    ) override;
    MagnonStatus export_state_to_host(
        EngineContext& ctx, int32_t mamba_slot, void* host_dst, uint64_t dst_bytes, uint64_t* out_written
    ) override;
    MagnonStatus import_state_from_host(
        EngineContext& ctx, int32_t mamba_slot, const void* host_src, uint64_t src_bytes
    ) override;
};

MagnonStatus Qwen4RuntimeAdapter::finalize_load(EngineContext& ctx) {
    if (false) return MAGNON_ERR_INVALID_ARG;
    try {
        for (int i = 0; i < StreamPool::NUM_COPY_STREAMS; ++i) {
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(ctx.streams.h2d_copy[i]));
        }
        // Release any temporary safetensors scatter bounce buffers before packing / KV sizing!
        // Pin THP host PLE arena into UVA & patch HOST_PINNED tensor device pointers
        if (ctx.host_ple_arena.capacity() > 0 && !ctx.host_ple_arena.is_pinned()) {
            const auto host_base = reinterpret_cast<uintptr_t>(ctx.host_ple_arena.host_base());
            ctx.host_ple_arena.pin_uva();
            for (auto& kv : ctx.tensors) {
                auto& tv = kv.second;
                if (tv.placement == MagnonPlacement::HOST_PINNED && tv.ptr != nullptr) {
                    uint64_t off = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tv.ptr) - host_base);
                    tv.ptr = ctx.host_ple_arena.dev_at(off);
                }
            }
        }
        size_t free_b = 0, total_b = 0;
        MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

        this->qwen4_rt = std::make_unique<qwen4::Qwen4Runtime>();
        this->qwen4_rt->bind_weights(ctx.tensors);
        this->qwen4_rt->repack_moe_weights_inplace(ctx.streams.compute_main);
        this->qwen4_rt->pack_fp8_b128_weights(ctx.streams.compute_main);
        this->qwen4_rt->pack_fp8_prefill_weights(ctx.streams.compute_main);
        this->qwen4_rt->pack_w8a16_weights(ctx.streams.compute_main);
        this->qwen4_rt->pack_df11_weights(ctx.streams.compute_main);

        // Free redundant temporary raw BF16 dense arena (~2.82 GB) now that DF11 + W8A16 + FP8-PC are packed!
        if (ctx.gpu_dense_tmp_arena.capacity() > 0) {
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(ctx.streams.compute_main));
            const uint64_t freed_b = ctx.gpu_dense_tmp_arena.capacity();
            this->qwen4_rt->detach_freed_dense_bf16(ctx.gpu_dense_tmp_arena.base(), freed_b);
            for (auto& kv : ctx.tensors) {
                if (kv.second.placement == MagnonPlacement::GPU_TARGET_TMP) {
                    kv.second.ptr = nullptr;
                }
            }
            ctx.gpu_dense_tmp_arena.release();
            std::fprintf(stderr,
                "[magnon] Freed redundant raw BF16 dense weights: +%.2f GB VRAM reclaimed for KV cache\n",
                freed_b / 1e9
            );
        }
        ctx.stats.gpu_weights_bytes =
            ctx.gpu_target_arena.capacity() +
            ctx.gpu_draft_arena.capacity() +
            ctx.gpu_vision_arena.capacity() +
            this->qwen4_rt->df11_arena.capacity() +
            this->qwen4_rt->w8a16_arena.capacity() +
            this->qwen4_rt->fp8_b128_arena.capacity() +
            this->qwen4_rt->fp8_pf_arena.capacity();

        const int max_slots = std::max(1, std::min(ctx.cfg.max_running_requests > 0 ? ctx.cfg.max_running_requests : 32, 32));
        const bool ssm_fp32 = (ctx.cfg.ssm_dtype == MAGNON_SSM_FP32);
        int req_mamba = ctx.cfg.max_mamba_cache_size > 0 ? ctx.cfg.max_mamba_cache_size : max_slots;
        int resolved_mamba = (max_slots <= 4 && ssm_fp32)
                                 ? std::max(max_slots, std::min(req_mamba, 4))
                                 : std::max(max_slots, std::min(req_mamba, ssm_fp32 ? 48 : 96));

        if (ctx.cfg.enable_dflash2 != 0) {
            this->dflash2_rt = std::make_unique<dflash2::DFlash2Runtime>();
            if (this->dflash2_rt->try_bind_weights(ctx.tensors)) {
                int max_chunk = ctx.cfg.chunked_prefill_size > 0 ? ctx.cfg.chunked_prefill_size : 8192;
                // +1 dummy slot matching Qwen4Runtime's bucket-padded CUDA graph dummy slot!
                this->dflash2_rt->allocate_pools(max_slots + 1, resolved_mamba + 1, max_chunk, ctx.streams.compute_main);
                ctx.stats.max_draft_kv_tokens =
                    static_cast<int64_t>(resolved_mamba) * dflash2::DFlash2Config::SWA_WINDOW;
            } else {
                std::fprintf(stderr, "[magnon] Warning: enable_dflash2=1 but draft.* weights not found; disabling DFlash2.\n");
                this->dflash2_rt.reset();
                ctx.cfg.enable_dflash2 = 0;
            }
        }

        if (ctx.cfg.enable_vision != 0) {
            this->vision_rt = std::make_unique<vision::VisionRuntime>();
            if (!this->vision_rt->try_bind_weights(ctx.tensors)) {
                this->vision_rt.reset();
            }
        }

        MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        this->qwen4_rt->allocate_pools(ctx.cfg, free_b, resolved_mamba, ctx.host_ple_arena.capacity());
        this->host_logits_buf.resize(qwen4::Qwen4Config::VOCAB_SIZE);

        MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        ctx.stats.gpu_kv_bytes    = this->qwen4_rt->kv_arena.capacity();
        ctx.stats.gpu_state_bytes = this->qwen4_rt->state_arena.capacity();
        // Reserve the last 2 KV pages (8 tokens) exclusively for the bucket-padding dummy slot!
        ctx.stats.max_kv_tokens   = std::max(0, (this->qwen4_rt->max_kv_pages - 2) * 4);
        ctx.stats.gpu_free_bytes  = free_b;
        auto now = std::chrono::steady_clock::now();
        ctx.stats.weight_load_ms =
            std::chrono::duration<double, std::milli>(now - ctx.load_start).count();
        ctx.loaded = true;
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] finalize_load error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::warmup_graphs(EngineContext& ctx) {
    if (!ctx.loaded || !this->qwen4_rt) return MAGNON_ERR_INVALID_ARG;
    if (std::getenv("MAGNON_NO_WARMUP_GRAPHS") != nullptr && std::atoi(std::getenv("MAGNON_NO_WARMUP_GRAPHS")) != 0) {
        return MAGNON_OK;
    }
    auto& rt = *this->qwen4_rt;
    if (!ctx.caps.supports_conditional_graph || std::getenv("MAGNON_NO_CUDA_GRAPH") != nullptr ||
        (rt.is_tiered_ && !kv::is_uva_arch(rt.kv_arch_))) {
        return MAGNON_OK;
    }
    if (rt.dummy_req_slot < 0 || rt.dummy_mamba_slot < 0 || rt.max_kv_pages < 4) {
        return MAGNON_OK;
    }
    try {
        auto t0 = std::chrono::steady_clock::now();
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        cudaStream_t s = ctx.streams.compute_main;

        const auto saved_stats = ctx.stats;
        const float saved_ema  = this->ema_accept_len;
        const uint64_t saved_ctr = this->bypass_probe_ctr;
        const int saved_bypass = ctx.cfg.enable_auto_bypass;
        ctx.cfg.enable_auto_bypass = 0; // Always warm W=8 graphs, never auto-bypass during warmup!

        int32_t dummy_pages[4] = {
            rt.max_kv_pages - 2, rt.max_kv_pages - 1, rt.max_kv_pages - 2, rt.max_kv_pages - 1
        };
        MagnonDecodeReq reqs[32];
        MagnonStepResult outs[32];

        auto warm_bucket = [&](int bk, float temp, int top_k, float top_p) {
            if (bk > rt.user_max_slots) return;
            for (int i = 0; i < bk; ++i) {
                std::memset(&reqs[i], 0, sizeof(reqs[i]));
                reqs[i].req_slot         = rt.dummy_req_slot;
                reqs[i].mamba_slot       = rt.dummy_mamba_slot;
                reqs[i].last_token_id    = 0;
                reqs[i].seq_len          = 0;
                reqs[i].kv_page_indices  = dummy_pages;
                reqs[i].kv_page_capacity = 2;
                reqs[i].sampling.temperature      = temp;
                reqs[i].sampling.top_p            = top_p;
                reqs[i].sampling.top_k            = top_k;
                reqs[i].sampling.return_logprobs  = 0;
                reqs[i].sampling.top_logprobs_num = 0;
                reqs[i].sampling.seed             = 42ULL;
            }
            // Step 1 warms cuBLASLt plans & kernel attrs; Step 2 captures + launches the CUDA Graph!
            for (int it = 0; it < 2; ++it) {
                MagnonStatus st = this->decode_step(ctx, reqs, bk, outs);
                if (st != MAGNON_OK) {
                    std::fprintf(stderr, "[magnon] warmup_graphs(B=%d, temp=%.1f) step %d failed: %d\n", bk, temp, it, (int)st);
                    break;
                }
            }
        };

        // Core greedy W=8 bucket graphs (100% covers b1_std, edit_t0, coding_b10/24/32, prose_b10/32, hh_b1/10/32!)
        static constexpr int kGreedyBuckets[] = {1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32};
        for (int bk : kGreedyBuckets) {
            warm_bucket(bk, 0.0f, -1, 1.0f);
        }
        // Core stochastic W4-TopK32 W=8 bucket graphs (covers edit_t1, daily_t1, daily_b8_warmed!)
        static constexpr int kStochBuckets[] = {1, 2, 4, 6, 8};
        for (int bk : kStochBuckets) {
            warm_bucket(bk, 1.0f, 20, 0.95f);
        }

        // Cleanly reset dedicated dummy slot & restore its reserved 2-page table!
        rt.reset_slot(rt.dummy_mamba_slot, s);
        rt.sync_page_table_for_req(rt.dummy_req_slot, dummy_pages, 4, /*force_full=*/true, s);
        rt.reset_tiered_stats(s);
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

        ctx.cfg.enable_auto_bypass = saved_bypass;
        ctx.stats = saved_stats;
        this->ema_accept_len = saved_ema;
        this->bypass_probe_ctr = saved_ctr;

        size_t free_after_graph = 0, total_after_graph = 0;
        if (cudaMemGetInfo(&free_after_graph, &total_after_graph) == cudaSuccess) {
            ctx.stats.gpu_free_bytes = free_after_graph;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[magnon] Pre-captured %zu core bucketed CUDA Graphs in %.1f ms (free_vram=%.1f MiB)\n",
                     this->decode_graphs.size(), ms, free_after_graph / (1024.0 * 1024.0));
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] warmup_graphs error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::encode_vision(
    EngineContext& ctx,
    const uint16_t* host_patches_bf16,
    int32_t num_patches,
    int32_t grid_t,
    int32_t grid_h,
    int32_t grid_w,
    uint16_t* out_embeds_bf16,
    int32_t* out_num_tokens
) {
    if (!ctx.loaded || !this->vision_rt || !this->vision_rt->enabled || !host_patches_bf16) {
        return MAGNON_ERR_UNSUPPORTED;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        this->vision_rt->encode_image(
            host_patches_bf16, num_patches, grid_t, grid_h, grid_w,
            *ctx.backend, ctx.streams, ctx.streams.compute_main,
            out_embeds_bf16, out_num_tokens
        );
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] encode_vision error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}



void populate_greedy_and_logprobs(
    const float* logits,
    int vocab,
    const MagnonSamplingParams& sp,
    MagnonStepResult& res
) {
    // Exact FP64-accumulated logsumexp + argmax + optional top-16 logprobs
    float max_v = -1e30f;
    int best_id = 0;
    for (int i = 0; i < vocab; ++i) {
        if (logits[i] > max_v) {
            max_v = logits[i];
            best_id = i;
        }
    }
    res.num_accepted = 1;
    res.accepted_tokens[0] = best_id;

    if (sp.return_logprobs) {
        double sum_exp = 0.0;
        for (int i = 0; i < vocab; ++i) {
            sum_exp += std::exp(static_cast<double>(logits[i] - max_v));
        }
        float lse = max_v + static_cast<float>(std::log(sum_exp));
        res.accepted_logprobs[0] = logits[best_id] - lse;

        int top_n = std::min(std::max(sp.top_logprobs_num, 1), 16);
        std::pair<float, int> top[16];
        for (int k = 0; k < top_n; ++k) top[k] = {-1e30f, -1};
        for (int i = 0; i < vocab; ++i) {
            float v = logits[i];
            if (v > top[top_n - 1].first) {
                int pos = top_n - 1;
                while (pos > 0 && v > top[pos - 1].first) {
                    top[pos] = top[pos - 1];
                    --pos;
                }
                top[pos] = {v, i};
            }
        }
        for (int k = 0; k < top_n; ++k) {
            res.top_ids[0][k] = top[k].second;
            res.top_logprobs[0][k] = top[k].first - lse;
        }
    }
}



MagnonStatus Qwen4RuntimeAdapter::prefill(
    EngineContext& ctx,
    const MagnonPrefillReq* reqs,
    int32_t num_reqs,
    MagnonStepResult* out_results
) {
    if (!ctx.loaded || !this->qwen4_rt || !reqs || num_reqs <= 0 || !out_results) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        auto& rt = *this->qwen4_rt;
        cudaStream_t s = ctx.streams.compute_main;
        const bool use_df2 = (this->dflash2_rt && this->dflash2_rt->enabled);
        const bool use_suf = (rt.suffix_ws.hist_buf != nullptr && ctx.cfg.enable_suffix_draft != 0);
        const bool ssm_fp32 = (rt.cfg.ssm_dtype == MAGNON_SSM_FP32);

        // Fast Single-Pass Ragged Batched Short Prefill (B=2..32, variable L_b<=512, sum(L_b)<=2048, max_end<=2048!)
        // Checkpoint batches update recurrent, suffix and draft state only.
        const bool final = reqs[0].is_final_chunk != 0;
        const char* checkpoint = std::getenv("MAGNON_QWEN4_RAGGED_CHECKPOINT");
        bool can_ragged_short = (num_reqs >= 2 && num_reqs <= rt.user_max_slots &&
                                 (final || (checkpoint && checkpoint[0] == '1')) &&
                                 std::getenv("MAGNON_NO_RAGGED_PREFILL") == nullptr);
        int ragged_total_m = 0;
        int ragged_max_end = 0;
        if (can_ragged_short) {
            for (int r = 0; r < num_reqs; ++r) {
                const auto& req = reqs[r];
                if (req.num_new_tokens < 1 || req.num_new_tokens > 512 ||
                    req.is_final_chunk != reqs[0].is_final_chunk ||
                    (!final && (req.num_new_tokens < 32 ||
                                !independent_cold_segment(reqs, r, sm89::KV_PAGE_SIZE))) ||
                    req.positions_3d != nullptr || req.vision_embeds_bf16 != nullptr ||
                    req.num_vision_tokens > 0 ||
                    req.cached_prefix_len + req.num_new_tokens > qwen4::Qwen4Config::IDX_BUDGET ||
                    req.cached_prefix_len + req.num_new_tokens > rt.max_kv_tokens) {
                    can_ragged_short = false;
                    break;
                }
                ragged_total_m += req.num_new_tokens;
                ragged_max_end = std::max(ragged_max_end, req.cached_prefix_len + req.num_new_tokens);
            }
            if (ragged_total_m > 2048 || ragged_total_m > rt.max_chunk_tokens) {
                can_ragged_short = false;
            }
        }

        if (std::getenv("MAGNON_TRACE_PREFILL")) {
            std::fprintf(stderr, "[prefill] qwen4 ragged=%d final=%d B=%d rows=%d\n",
                         can_ragged_short, final, num_reqs, ragged_total_m);
        }

        if (can_ragged_short) {
            const int B = num_reqs;
            int32_t h_req_slots[32];
            int32_t h_mamba_slots[32];
            int32_t h_past_lens[32];
            int32_t h_rope_lens[32];
            int32_t h_end_lens[32];
            int32_t h_cu[33];
            int32_t h_toks[2048];
            int32_t h_tok_req[2048];
            int32_t h_tok_pos[2048];
            sm89::GpuSamplingConfig h_scfg[32];

            bool any_paged = false;
            int offset = 0;
            h_cu[0] = 0;
            for (int b = 0; b < B; ++b) {
                const auto& req = reqs[b];
                const int rslot = req.req_slot;
                const int mslot = req.mamba_slot;
                const int len_b = req.num_new_tokens;
                const int end_pos = req.cached_prefix_len + len_b;
                h_req_slots[b]   = rslot;
                h_mamba_slots[b] = mslot;
                h_past_lens[b]   = req.cached_prefix_len;
                h_rope_lens[b]   = req.cached_prefix_len + rt.slot_mrope_delta[mslot];
                h_end_lens[b]    = end_pos;
                h_scfg[b].temperature      = req.sampling.temperature;
                h_scfg[b].top_p            = req.sampling.top_p;
                h_scfg[b].top_k            = req.sampling.top_k;
                h_scfg[b].return_logprobs  = req.sampling.return_logprobs;
                h_scfg[b].top_logprobs_num = req.sampling.top_logprobs_num;
                h_scfg[b]._pad             = 0;
                h_scfg[b].seed             = req.sampling.seed;

                for (int t = 0; t < len_b; ++t) {
                    h_toks[offset + t]    = req.token_ids[t];
                    h_tok_req[offset + t] = b;
                    h_tok_pos[offset + t] = t;
                }
                offset += len_b;
                h_cu[b + 1] = offset;

                if (!ssm_fp32) {
                    if (req.cached_prefix_len > 0 && rt.mamba_active_req_slot[mslot] == rslot) {
                        sm89::gdn_replayssm_force_flush_slot_bf16_sm89(
                            reinterpret_cast<__nv_bfloat16*>(rt.gdn_ssm_state),
                            rslot, mslot, rt.gdn_ws, s
                        );
                    }
                    sm89::gdn_replayssm_reset_req_slot_sm89(rslot, rt.gdn_ws, s);
                }
                rt.mamba_active_req_slot[mslot] = rslot;

                if (req.kv_page_indices != nullptr) {
                    any_paged = true;
                    int num_pages = (end_pos + 3) >> 2;
                    // A cached prefix may have a different mapping at the same length.
                    rt.sync_page_table_for_req(rslot, req.kv_page_indices, num_pages, /*force_full=*/true, s);
                } else {
                    rt.sync_page_table_for_req(rslot, nullptr, 0, true, s);
                }
            }

            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_token_ids,         h_toks,        ragged_total_m * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_ragged_cu_seqlens, h_cu,          (B + 1) * sizeof(int32_t),        cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_ragged_tok_req,    h_tok_req,     ragged_total_m * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_ragged_tok_pos,    h_tok_pos,     ragged_total_m * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_req_slots,   h_req_slots,   B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_mamba_slots, h_mamba_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_past_lens,   h_past_lens,   B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_rope_lens,   h_rope_lens,   B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            if (final) MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_samp_cfg,    h_scfg,        B * sizeof(sm89::GpuSamplingConfig), cudaMemcpyHostToDevice, s));

            if (use_suf) {
                sm89::suffix_append_prefill_ragged_sm89(
                    rt.suffix_ws, rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_ragged_cu_seqlens, rt.d_token_ids, B, s
                );
            }

            const bool allow_w4 = rt.w4_lm_idx.ready && (std::getenv("MAGNON_NO_W4_LMHEAD") == nullptr);
            bool all_fast_greedy = allow_w4;
            bool all_w4_topk_stoch = allow_w4;
            for (int b = 0; b < B; ++b) {
                const auto& sp = reqs[b].sampling;
                if (sp.return_logprobs != 0) {
                    all_fast_greedy = false;
                    all_w4_topk_stoch = false;
                    break;
                }
                if (sp.temperature > 1e-6f) {
                    all_fast_greedy = false;
                    if (sp.top_k <= 0 || sp.top_k > 32) {
                        all_w4_topk_stoch = false;
                    }
                }
            }
            const int pf_w4_k = all_fast_greedy ? 1 : (all_w4_topk_stoch ? 32 : 0);

            rt.forward_ragged_batched_prefill(
                rt.d_token_ids, B, ragged_total_m, ragged_max_end, any_paged,
                /*capture_dflash_aux=*/use_df2, final,
                *ctx.backend, ctx.streams, s, pf_w4_k
            );

            if (use_df2) {
                this->dflash2_rt->append_context_ragged(
                    rt.dflash_aux, B, ragged_total_m,
                    rt.d_batch_mamba_slots, rt.d_batch_past_lens,
                    rt.d_ragged_tok_req, rt.d_ragged_tok_pos,
                    ctx.streams, s
                );
            }

            if (!final) {
                for (int b = 0; b < B; ++b) {
                    out_results[b] = {};
                    out_results[b].req_slot = h_req_slots[b];
                }
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                return MAGNON_OK;
            }

            if (all_fast_greedy) {
                sm89::verify_greedy_from_top1_sm89(
                    rt.w4_lm_ws.out_ids, nullptr,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                    B, 1, s
                );
            } else if (all_w4_topk_stoch) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_rope_lens, h_end_lens, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                sm89::sample_and_verify_from_topk32_sm89(
                    rt.w4_lm_ws.out_ids, rt.w4_lm_ws.out_vals,
                    nullptr, nullptr, nullptr,
                    rt.d_batch_samp_cfg, rt.d_batch_rope_lens,
                    rt.w4_lm_ws,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                    B, 1, s
                );
            } else {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_rope_lens, h_end_lens, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                sm89::sample_and_verify_batch_sm89(
                    rt.logits_bf16, nullptr, nullptr, nullptr,
                    rt.d_batch_samp_cfg, rt.d_batch_rope_lens,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                    B, 1, qwen4::Qwen4Config::VOCAB_SIZE, s
                );
            }

            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                rt.h_batch_accept_out, rt.d_batch_accept_out,
                static_cast<size_t>(B) * sizeof(sm89::GpuAcceptOutput),
                cudaMemcpyDeviceToHost, s
            ));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

            for (int b = 0; b < B; ++b) {
                auto& res = out_results[b];
                const auto& ao = rt.h_batch_accept_out[b];
                std::memset(&res, 0, sizeof(res));
                res.req_slot = h_req_slots[b];
                res.num_accepted = ao.num_accepted;
                res.accepted_tokens[0]   = ao.accepted_tokens[0];
                res.accepted_logprobs[0] = ao.accepted_logprobs[0];
                if (reqs[b].sampling.return_logprobs) {
                    int tn = std::min(std::max(reqs[b].sampling.top_logprobs_num, 1), 16);
                    for (int j = 0; j < tn; ++j) {
                        res.top_ids[0][j]      = ao.top_ids[0][j];
                        res.top_logprobs[0][j] = ao.top_logprobs[0][j];
                    }
                }
            }
            return MAGNON_OK;
        }

        // Fast Batched Short Prefill path (B=2..32 with identical W in 1..8, both intermediate & final chunks!)
        // Runs ALL B requests in ONE batched GPU forward (~13ms vs B*15ms sequential!).
        bool can_batch_short = (num_reqs >= 2 && num_reqs <= rt.user_max_slots);
        int common_w = can_batch_short ? reqs[0].num_new_tokens : 0;
        int common_final = can_batch_short ? (reqs[0].is_final_chunk != 0 ? 1 : 0) : 0;
        if (can_batch_short && (common_w < 1 || common_w > 8)) can_batch_short = false;
        if (can_batch_short) {
            for (int r = 0; r < num_reqs; ++r) {
                const auto& req = reqs[r];
                int rf = (req.is_final_chunk != 0) ? 1 : 0;
                if (req.num_new_tokens != common_w || rf != common_final ||
                    req.positions_3d != nullptr || req.vision_embeds_bf16 != nullptr ||
                    req.num_vision_tokens > 0 ||
                    req.cached_prefix_len + common_w > rt.max_kv_tokens) {
                    can_batch_short = false;
                    break;
                }
            }
        }

        if (can_batch_short) {
            const int B = num_reqs;
            const int W = common_w;
            const bool is_final = (common_final != 0);
            int32_t h_req_slots[32];
            int32_t h_mamba_slots[32];
            int32_t h_past_lens[32];
            int32_t h_rope_lens[32];
            int32_t h_end_lens[32];
            int32_t h_accept_lens[32];
            int32_t h_toks_bw[256];
            sm89::GpuSamplingConfig h_scfg[32];

            bool any_paged = false;
            int  max_total_len = 0;

            for (int b = 0; b < B; ++b) {
                const auto& req = reqs[b];
                const int rslot = req.req_slot;
                const int mslot = req.mamba_slot;
                const int end_pos = req.cached_prefix_len + W;
                h_req_slots[b]   = rslot;
                h_mamba_slots[b] = mslot;
                h_past_lens[b]   = req.cached_prefix_len;
                h_rope_lens[b]   = req.cached_prefix_len + rt.slot_mrope_delta[mslot];
                h_end_lens[b]    = end_pos;
                h_accept_lens[b] = W;
                h_scfg[b].temperature      = req.sampling.temperature;
                h_scfg[b].top_p            = req.sampling.top_p;
                h_scfg[b].top_k            = req.sampling.top_k;
                h_scfg[b].return_logprobs  = req.sampling.return_logprobs;
                h_scfg[b].top_logprobs_num = req.sampling.top_logprobs_num;
                h_scfg[b]._pad             = 0;
                h_scfg[b].seed             = req.sampling.seed;

                for (int w = 0; w < W; ++w) {
                    h_toks_bw[b * W + w] = req.token_ids[w];
                }
                max_total_len = std::max(max_total_len, end_pos);

                if (!ssm_fp32) {
                    // Reset ReplaySSM ring only on fresh request start or slot reassignment;
                    // consecutive batched chunks accumulate seamlessly in the ring and auto-fold when > 24!
                    if (req.cached_prefix_len == 0 || rt.mamba_active_req_slot[mslot] != rslot) {
                        sm89::gdn_replayssm_reset_req_slot_sm89(rslot, rt.gdn_ws, s);
                    }
                }
                rt.mamba_active_req_slot[mslot] = rslot;

                if (req.kv_page_indices != nullptr) {
                    any_paged = true;
                    int num_pages = (end_pos + 3) >> 2;
                    rt.sync_page_table_for_req(rslot, req.kv_page_indices, num_pages, /*force_full=*/true, s);
                } else {
                    rt.sync_page_table_for_req(rslot, nullptr, 0, true, s);
                }
            }

            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_token_ids,         h_toks_bw,     B * W * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_req_slots,   h_req_slots,   B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_mamba_slots, h_mamba_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_past_lens,   h_past_lens,   B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_rope_lens,   h_rope_lens,   B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_accept_lens, h_accept_lens, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            if (is_final) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_samp_cfg, h_scfg, B * sizeof(sm89::GpuSamplingConfig), cudaMemcpyHostToDevice, s));
            }

            if (use_suf) {
                sm89::suffix_append_prefill_batch_sm89(
                    rt.suffix_ws, rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_token_ids, B, W, s
                );
            }

            const bool allow_w4 = rt.w4_lm_idx.ready && (std::getenv("MAGNON_NO_W4_LMHEAD") == nullptr);
            bool all_fast_greedy = is_final && allow_w4;
            bool all_w4_topk_stoch = is_final && allow_w4;
            for (int b = 0; b < B; ++b) {
                const auto& sp = reqs[b].sampling;
                if (sp.return_logprobs != 0) {
                    all_fast_greedy = false;
                    all_w4_topk_stoch = false;
                    break;
                }
                if (sp.temperature > 1e-6f) {
                    all_fast_greedy = false;
                    if (sp.top_k <= 0 || sp.top_k > 32) {
                        all_w4_topk_stoch = false;
                    }
                }
            }
            const int pf_w4_k = all_fast_greedy ? 1 : (all_w4_topk_stoch ? 32 : 0);

            // Forward all B x W tokens -> direct state update (save_inter=false), skip LM head when !is_final!
            rt.forward_batched_decode_verify(
                rt.d_token_ids, B, W, max_total_len, any_paged,
                /*save_inter_for_commit=*/false,
                /*capture_dflash_aux=*/use_df2,
                *ctx.backend, ctx.streams, s,
                /*logits_last_only=*/true,
                /*w4_lmhead_k=*/pf_w4_k,
                /*compute_logits=*/is_final,
                /*tree_state=*/nullptr
            );

            // Commit ReplaySSM v8 ring by W tokens (all other states updated directly when save_inter=false!)
            if (!ssm_fp32) {
                sm89::gdn_replayssm_commit_bf16_sm89(
                    reinterpret_cast<__nv_bfloat16*>(rt.gdn_ssm_state),
                    rt.d_batch_req_slots, rt.d_batch_mamba_slots, rt.d_batch_accept_lens, B, rt.gdn_ws, s
                );
            }
            if (use_df2) {
                this->dflash2_rt->append_context_batch(
                    rt.dflash_aux, B, W,
                    rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_accept_lens,
                    ctx.streams, s
                );
            }

            if (!is_final) {
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                for (int b = 0; b < B; ++b) {
                    std::memset(&out_results[b], 0, sizeof(MagnonStepResult));
                    out_results[b].req_slot = h_req_slots[b];
                }
                return MAGNON_OK;
            }

            // Sample first output token for all B requests
            if (all_fast_greedy) {
                sm89::verify_greedy_from_top1_sm89(
                    rt.w4_lm_ws.out_ids, nullptr,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                    B, 1, s
                );
            } else if (all_w4_topk_stoch) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_rope_lens, h_end_lens, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                sm89::sample_and_verify_from_topk32_sm89(
                    rt.w4_lm_ws.out_ids, rt.w4_lm_ws.out_vals,
                    nullptr, nullptr, nullptr,
                    rt.d_batch_samp_cfg, rt.d_batch_rope_lens,
                    rt.w4_lm_ws,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                    B, 1, s
                );
            } else {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_rope_lens, h_end_lens, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                sm89::sample_and_verify_batch_sm89(
                    rt.logits_bf16, nullptr, nullptr, nullptr,
                    rt.d_batch_samp_cfg, rt.d_batch_rope_lens,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                    B, 1, qwen4::Qwen4Config::VOCAB_SIZE, s
                );
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                rt.h_batch_accept_out, rt.d_batch_accept_out,
                static_cast<size_t>(B) * sizeof(sm89::GpuAcceptOutput),
                cudaMemcpyDeviceToHost, s
            ));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

            for (int b = 0; b < B; ++b) {
                auto& res = out_results[b];
                const auto& ao = rt.h_batch_accept_out[b];
                std::memset(&res, 0, sizeof(res));
                res.req_slot = h_req_slots[b];
                res.num_accepted = 1;
                res.accepted_tokens[0] = ao.accepted_tokens[0];
                res.accepted_logprobs[0] = ao.accepted_logprobs[0];
                if (reqs[b].sampling.return_logprobs) {
                    int tn = std::min(std::max(reqs[b].sampling.top_logprobs_num, 1), 16);
                    for (int k = 0; k < tn; ++k) {
                        res.top_ids[0][k] = ao.top_ids[0][k];
                        res.top_logprobs[0][k] = ao.top_logprobs[0][k];
                    }
                }
            }
            return MAGNON_OK;
        }

        for (int r = 0; r < num_reqs; ++r) {
            const auto& req = reqs[r];
            auto& res = out_results[r];
            std::memset(&res, 0, sizeof(res));
            res.req_slot = req.req_slot;

            const int rslot = req.req_slot;
            const int mslot = req.mamba_slot;
            const int total = req.num_new_tokens;
            const int end_pos = req.cached_prefix_len + total;
            const bool use_paged = (req.kv_page_indices != nullptr);
            if (use_paged) {
                int num_pages = (end_pos + 3) >> 2;
                rt.sync_page_table_for_req(rslot, req.kv_page_indices, num_pages, /*force_full=*/true, s);
            } else {
                rt.sync_page_table_for_req(rslot, nullptr, 0, true, s);
            }

            int offset = 0;
            int chunk_max = rt.max_chunk_tokens;
            int vis_consumed = 0;
            const bool is_stochastic = (req.sampling.temperature > 1e-6f);

            while (offset < total) {
                int cur = std::min(chunk_max, total - offset);
                bool is_last = (offset + cur == total) && (req.is_final_chunk != 0);
                bool need_cpu_f64_lp = is_last && !is_stochastic && (req.sampling.return_logprobs != 0);
                bool use_gpu_sample  = is_last && is_stochastic;
                int32_t argmax_id = 0;

                std::vector<int32_t> chunk_pos3d;
                const int32_t* pos3d_ptr = nullptr;
                if (req.positions_3d) {
                    if (offset == 0 && cur == total) {
                        pos3d_ptr = req.positions_3d;
                    } else {
                        chunk_pos3d.resize(3ULL * cur);
                        for (int ax = 0; ax < 3; ++ax) {
                            std::memcpy(chunk_pos3d.data() + ax * cur,
                                        req.positions_3d + ax * total + offset,
                                        cur * sizeof(int32_t));
                        }
                        pos3d_ptr = chunk_pos3d.data();
                    }
                }
                const uint16_t* vis_ptr = nullptr;
                int chunk_vis = 0;
                if (req.vision_embeds_bf16 && req.num_vision_tokens > vis_consumed) {
                    int cnt = 0;
                    for (int i = 0; i < cur; ++i) {
                        if (req.token_ids[offset + i] == 248056) ++cnt;
                    }
                    if (cnt > 0) {
                        chunk_vis = std::min(cnt, req.num_vision_tokens - vis_consumed);
                        vis_ptr = req.vision_embeds_bf16 + static_cast<size_t>(vis_consumed) * 2048;
                        vis_consumed += chunk_vis;
                    }
                }

                // DFlash2 uses a 2048-token SWA ring: skip aux capture & context projection for chunks completely overwritten!
                const bool need_df2_chunk = use_df2 && (offset + cur > total - dflash2::DFlash2Config::SWA_WINDOW);
                rt.forward_single_seq(
                    req.token_ids + offset,
                    cur,
                    req.cached_prefix_len + offset,
                    rslot,
                    mslot,
                    use_paged,
                    *ctx.backend,
                    ctx.streams,
                    is_last,
                    need_cpu_f64_lp ? this->host_logits_buf.data() : nullptr,
                    (is_last && !need_cpu_f64_lp && !use_gpu_sample) ? &argmax_id : nullptr,
                    /*capture_dflash_aux=*/need_df2_chunk,
                    pos3d_ptr,
                    vis_ptr,
                    chunk_vis,
                    /*keep_logits_on_device=*/use_gpu_sample
                );
                if (need_df2_chunk) {
                    this->dflash2_rt->append_context_single(
                        rt.dflash_aux,
                        cur,
                        req.cached_prefix_len + offset,
                        mslot,
                        ctx.streams,
                        s
                    );
                }
                if (is_last) {
                    if (use_gpu_sample) {
                        sm89::GpuSamplingConfig scfg{};
                        scfg.temperature      = req.sampling.temperature;
                        scfg.top_p            = req.sampling.top_p;
                        scfg.top_k            = req.sampling.top_k;
                        scfg.return_logprobs  = req.sampling.return_logprobs;
                        scfg.top_logprobs_num = req.sampling.top_logprobs_num;
                        scfg.seed             = req.sampling.seed;
                        int32_t step_cnt = end_pos;
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_samp_cfg, &scfg, sizeof(scfg), cudaMemcpyHostToDevice, s));
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_past_lens, &step_cnt, sizeof(int32_t), cudaMemcpyHostToDevice, s));
                        sm89::sample_and_verify_batch_sm89(
                            rt.logits_bf16, nullptr, nullptr, nullptr,
                            rt.d_batch_samp_cfg, rt.d_batch_past_lens,
                            rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                            1, 1, qwen4::Qwen4Config::VOCAB_SIZE, s
                        );
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                            rt.h_batch_accept_out, rt.d_batch_accept_out, sizeof(sm89::GpuAcceptOutput),
                            cudaMemcpyDeviceToHost, s
                        ));
                        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                        const auto& ao = rt.h_batch_accept_out[0];
                        res.num_accepted = 1;
                        res.accepted_tokens[0] = ao.accepted_tokens[0];
                        res.accepted_logprobs[0] = ao.accepted_logprobs[0];
                        if (req.sampling.return_logprobs) {
                            int tn = std::min(std::max(req.sampling.top_logprobs_num, 1), 16);
                            for (int k = 0; k < tn; ++k) {
                                res.top_ids[0][k] = ao.top_ids[0][k];
                                res.top_logprobs[0][k] = ao.top_logprobs[0][k];
                            }
                        }
                    } else if (need_cpu_f64_lp) {
                        populate_greedy_and_logprobs(
                            this->host_logits_buf.data(), qwen4::Qwen4Config::VOCAB_SIZE, req.sampling, res
                        );
                    } else {
                        res.num_accepted = 1;
                        res.accepted_tokens[0] = argmax_id;
                    }
                }
                offset += cur;
            }
            if (use_df2) {
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            }
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] prefill error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::decode_step(
    EngineContext& ctx,
    const MagnonDecodeReq* reqs,
    int32_t num_reqs,
    MagnonStepResult* out_results
) {
    if (!ctx.loaded || !this->qwen4_rt || !reqs || num_reqs <= 0 || !out_results) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        auto& rt = *this->qwen4_rt;
        cudaStream_t s = ctx.streams.compute_main;
        const int B = num_reqs;
        if (B > rt.user_max_slots) return MAGNON_ERR_INVALID_ARG;

        const bool use_df2 = (this->dflash2_rt && this->dflash2_rt->enabled);
        const bool use_suf = (rt.suffix_ws.hist_buf != nullptr && ctx.cfg.enable_suffix_draft != 0);
        auto& stg = *this->h_stage;

        bool all_fit_w8 = use_df2;
        bool any_paged = false;
        int  max_total_len = 0;

        for (int b = 0; b < B; ++b) {
            const auto& req = reqs[b];
            stg.req_slots[b]   = req.req_slot;
            stg.mamba_slots[b] = req.mamba_slot;
            stg.past_lens[b]   = req.seq_len;
            stg.rope_lens[b]   = req.seq_len + rt.slot_mrope_delta[req.mamba_slot];
            stg.anchor_ids[b]  = req.last_token_id;
            stg.scfg[b].temperature      = req.sampling.temperature;
            stg.scfg[b].top_p            = req.sampling.top_p;
            stg.scfg[b].top_k            = req.sampling.top_k;
            stg.scfg[b].return_logprobs  = req.sampling.return_logprobs;
            stg.scfg[b].top_logprobs_num = req.sampling.top_logprobs_num;
            stg.scfg[b]._pad             = 0;
            stg.scfg[b].seed             = req.sampling.seed;

            rt.mamba_active_req_slot[req.mamba_slot] = req.req_slot;
            if (req.seq_len + 8 > rt.max_kv_tokens) all_fit_w8 = false;
            max_total_len = std::max(max_total_len, req.seq_len + 8);

            if (req.kv_page_indices != nullptr) {
                any_paged = true;
                int need_pages = std::min((req.seq_len + 8 + 3) >> 2, req.kv_page_capacity);
                rt.sync_page_table_for_req(req.req_slot, req.kv_page_indices, need_pages, /*force_full=*/false, s);
            } else {
                rt.sync_page_table_for_req(req.req_slot, nullptr, 0, false, s);
            }
        }

        // Bucket-Padded CUDA Graphs: pad transient draining batch sizes to fixed buckets {2,4,6,8,10,12,16,20,24,28,32}
        // using dedicated dummy_req_slot / dummy_mamba_slot (accept_len=0 => zero state mutation!)
        static const bool no_bucket_graph =
            (std::getenv("MAGNON_NO_BUCKET_GRAPH") != nullptr && std::atoi(std::getenv("MAGNON_NO_BUCKET_GRAPH")) != 0);
        auto pick_bucket = [&](int b_real) -> int {
            if (b_real <= 1 || !any_paged || no_bucket_graph || rt.dummy_req_slot < 0) return b_real;
            static constexpr int kBuckets[] = {2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32};
            for (int bk : kBuckets) {
                if (bk >= b_real && bk <= rt.user_max_slots) return bk;
            }
            return b_real;
        };
        const int B_pad = pick_bucket(B);
        for (int b = B; b < B_pad; ++b) {
            stg.req_slots[b]   = rt.dummy_req_slot;
            stg.mamba_slots[b] = rt.dummy_mamba_slot;
            stg.past_lens[b]   = 0;
            stg.rope_lens[b]   = 0;
            stg.anchor_ids[b]  = 0;
            stg.scfg[b] = {0.0f, 1.0f, -1, 0, 0, 0, 0ULL};
        }
        stg.active_b = B;

        // Static Auto-Bypass: drop to W=1 at high batch (B >= auto_bypass_min_bs) when EMA accept length is low!
        bool used_bypass = false;
        int W = all_fit_w8 ? 8 : 1;
        if (W == 8 && ctx.cfg.enable_auto_bypass != 0 && B >= ctx.cfg.auto_bypass_min_bs) {
            if (this->ema_accept_len < 1.85f && ((this->bypass_probe_ctr++ & 31ULL) != 0ULL)) {
                W = 1;
                used_bypass = true;
                ctx.stats.total_bypass_steps += 1;
            }
        }

        const bool allow_w4 = rt.w4_lm_idx.ready && (std::getenv("MAGNON_NO_W4_LMHEAD") == nullptr);
        bool all_fast_greedy = allow_w4;
        bool all_w4_topk_stoch = allow_w4;
        for (int b = 0; b < B; ++b) {
            const auto& sp = reqs[b].sampling;
            if (sp.return_logprobs != 0) {
                all_fast_greedy = false;
                all_w4_topk_stoch = false;
                break;
            }
            if (sp.temperature > 1e-6f) {
                all_fast_greedy = false;
                if (sp.top_k <= 0 || sp.top_k > 32) {
                    all_w4_topk_stoch = false;
                }
            }
        }
        const int dec_w4_k = all_fast_greedy ? 1 : (all_w4_topk_stoch ? 32 : 0);

        // Upload pinned batch descriptors asynchronously (zero pageable bounce stall!)
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_req_slots,   stg.req_slots,   B_pad * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_mamba_slots, stg.mamba_slots, B_pad * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_past_lens,   stg.past_lens,   B_pad * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_rope_lens,   stg.rope_lens,   B_pad * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_anchor_ids,  stg.anchor_ids,  B_pad * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_samp_cfg,    stg.scfg,        B_pad * sizeof(sm89::GpuSamplingConfig), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_active_b,    &stg.active_b,   sizeof(int32_t), cudaMemcpyHostToDevice, s));

        if (W == 8 && use_df2) {
            auto& df = *this->dflash2_rt;
            for (int b = 0; b < B; ++b) {
                float t = reqs[b].sampling.temperature;
                stg.df_greedy[b] = (t <= 1e-6f) ? 1 : 0;
                stg.df_temps[b]  = std::max(t, 1e-5f);
                if (stg.df_greedy[b]) {
                    for (int e = 0; e < 7; ++e) stg.df_unif[b * 7 + e] = 0.5f;
                } else {
                    uint64_t rng = reqs[b].sampling.seed ^ (uint64_t(stg.past_lens[b]) * 0xBF58476D1CE4E5B9ULL);
                    for (int e = 0; e < 7; ++e) {
                        rng += 0x9E3779B97F4A7C15ULL;
                        uint64_t z = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ULL;
                        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                        z ^= (z >> 31);
                        stg.df_unif[b * 7 + e] = static_cast<float>((z >> 40) + 1) / static_cast<float>(1ULL << 24);
                    }
                }
            }
            for (int b = B; b < B_pad; ++b) {
                stg.df_greedy[b] = 1;
                stg.df_temps[b]  = 1.0f;
                for (int e = 0; e < 7; ++e) stg.df_unif[b * 7 + e] = 0.5f;
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(df.d_slot_ids,    stg.mamba_slots, B_pad * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(df.d_ctx_lens,    stg.past_lens,   B_pad * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(df.d_anchor_ids,  stg.anchor_ids,  B_pad * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(df.d_temps,       stg.df_temps,    B_pad * sizeof(float),   cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(df.d_greedy_mask, stg.df_greedy,   B_pad * sizeof(int8_t),  cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(df.d_uniforms,    stg.df_unif,     B_pad * 7 * sizeof(float), cudaMemcpyHostToDevice, s));
        }

        // Merge <=256 and <=2048 into a single dense bucket (QSA decode is <0.6% runtime; cuts graph captures in half!)
        const int len_bucket = (max_total_len <= 2048) ? 0 : 1;
        const int graph_qsa_max_len = (len_bucket == 0) ? 2048 : 4096;
        const int min_m = ctx.cfg.suffix_min_match > 0 ? ctx.cfg.suffix_min_match : 6;
        static const bool no_tree_verify =
            (std::getenv("MAGNON_NO_TREE_VERIFY") != nullptr && std::atoi(std::getenv("MAGNON_NO_TREE_VERIFY")) != 0);
        const bool use_tree = (!no_tree_verify && B_pad == 1 && W == 8 && all_fast_greedy && use_df2 && !rt.gdn_ws.ssm_fp32);
        const sm89::TreeVerifyState* tree_ptr = use_tree ? rt.d_tree_state : nullptr;
        const int32_t* verify_toks_dev = (W == 8) ? this->dflash2_rt->draft_tokens : rt.d_batch_anchor_ids;
        const int32_t* cand_ids_dev    = (W == 8) ? this->dflash2_rt->cand_ids     : nullptr;
        const float*   q_rows_dev      = (W == 8) ? this->dflash2_rt->draft_q_rows : nullptr;
        const int32_t* active_b_dev    = (B_pad > 1) ? rt.d_batch_active_b : nullptr;

        auto enqueue_target_verify_commit = [&](int qsa_len_cap) {
            rt.forward_batched_decode_verify(
                verify_toks_dev, B_pad, W, qsa_len_cap, any_paged,
                /*save_inter_for_commit=*/(W > 1),
                /*capture_dflash_aux=*/use_df2,
                *ctx.backend, ctx.streams, s,
                /*logits_last_only=*/false,
                /*w4_lmhead_k=*/dec_w4_k,
                /*compute_logits=*/true,
                tree_ptr
            );
            if (use_tree) {
                sm89::tree_verify_greedy_from_top1_sm89(
                    rt.w4_lm_ws.out_ids, verify_toks_dev, rt.d_tree_state,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out, s
                );
            } else if (all_fast_greedy) {
                sm89::verify_greedy_from_top1_sm89(
                    rt.w4_lm_ws.out_ids,
                    (W > 1) ? verify_toks_dev : nullptr,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                    B_pad, W, s, active_b_dev
                );
            } else if (all_w4_topk_stoch) {
                sm89::sample_and_verify_from_topk32_sm89(
                    rt.w4_lm_ws.out_ids, rt.w4_lm_ws.out_vals,
                    (W > 1) ? verify_toks_dev : nullptr,
                    (W > 1) ? cand_ids_dev : nullptr,
                    (W > 1) ? q_rows_dev : nullptr,
                    rt.d_batch_samp_cfg, rt.d_batch_past_lens,
                    rt.w4_lm_ws,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                    B_pad, W, s, active_b_dev
                );
            } else {
                sm89::sample_and_verify_batch_sm89(
                    rt.logits_bf16,
                    (W > 1) ? verify_toks_dev : nullptr,
                    (W > 1) ? cand_ids_dev : nullptr,
                    (W > 1) ? q_rows_dev : nullptr,
                    rt.d_batch_samp_cfg, rt.d_batch_past_lens,
                    rt.d_batch_accept_lens, rt.d_batch_acc_toks_b8, rt.d_batch_accept_out,
                    B_pad, W, qwen4::Qwen4Config::VOCAB_SIZE, s, active_b_dev
                );
            }
            rt.commit_batched_verify(B_pad, W, /*is_spec_verify=*/(W > 1), s, tree_ptr, any_paged);
            if (use_df2) {
                if (use_tree) {
                    sm89::tree_compact_dflash_aux_sm89(rt.d_tree_state, rt.d_batch_accept_lens, rt.dflash_aux, s);
                }
                this->dflash2_rt->append_context_batch(
                    rt.dflash_aux, B_pad, W,
                    rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_accept_lens,
                    ctx.streams, s
                );
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                rt.h_batch_accept_out, rt.d_batch_accept_out,
                static_cast<size_t>(B_pad) * sizeof(sm89::GpuAcceptOutput),
                cudaMemcpyDeviceToHost, s
            ));
            if (W == 8 && use_suf) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    rt.h_suffix_all_skip, rt.suffix_ws.all_skip_flag,
                    sizeof(int32_t), cudaMemcpyDeviceToHost, s
                ));
            }
        };

        const bool enable_graph = ctx.caps.supports_conditional_graph &&
                                  (std::getenv("MAGNON_NO_CUDA_GRAPH") == nullptr) &&
                                  (!rt.is_tiered_ || kv::is_uva_arch(rt.kv_arch_));
        const uint64_t gkey =
            (static_cast<uint64_t>(B_pad) << 0) |
            (static_cast<uint64_t>(W) << 8) |
            (static_cast<uint64_t>(len_bucket) << 16) |
            (static_cast<uint64_t>(all_fast_greedy ? 1 : 0) << 20) |
            (static_cast<uint64_t>(any_paged ? 1 : 0) << 21) |
            (static_cast<uint64_t>(use_suf ? 1 : 0) << 22) |
            (static_cast<uint64_t>(use_df2 ? 1 : 0) << 23) |
            (static_cast<uint64_t>(allow_w4 ? 1 : 0) << 24) |
            (static_cast<uint64_t>(use_tree ? 1 : 0) << 25) |
            (static_cast<uint64_t>(all_w4_topk_stoch ? 1 : 0) << 26);

        auto& g_entry = this->decode_graphs[gkey];

        // Capture immediately on step 2 for each fixed bucket B_pad!
        const int cap_thresh = 1;
        if (enable_graph && g_entry.exec == nullptr && g_entry.seen_count == cap_thresh) {
            cudaGraph_t main_graph = nullptr;
            cudaGraph_t seg1 = nullptr, seg2 = nullptr, seg3 = nullptr;
            cudaError_t cerr = cudaSuccess;
            do {
                if (W == 8 && use_suf && use_df2) {
                    cerr = cudaGraphCreate(&main_graph, 0);
                    if (cerr != cudaSuccess) break;

                    cudaGraphConditionalHandle cond_h{};
                    cerr = cudaGraphConditionalHandleCreate(&cond_h, main_graph, 0, cudaGraphCondAssignDefault);
                    if (cerr != cudaSuccess) break;

                    // Segment 1: Suffix Mode 1A scan + GPU set conditional (run DFlash2 iff *all_skip_flag == 0!)
                    cerr = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                    if (cerr != cudaSuccess) break;
                    if (use_tree) {
                        sm89::tree_reset_inactive_sm89(rt.d_tree_state, s);
                    }
                    sm89::suffix_search_apply_sm89(
                        rt.suffix_ws, rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_anchor_ids,
                        this->dflash2_rt->draft_tokens, this->dflash2_rt->cand_ids, this->dflash2_rt->draft_q_rows,
                        B_pad, min_m, 64, 8, /*apply_override=*/true, s, active_b_dev
                    );
                    sm89::launch_set_cond_if_zero_sm89(rt.suffix_ws.all_skip_flag, cond_h, s);
                    cerr = cudaStreamEndCapture(s, &seg1);
                    if (cerr != cudaSuccess) break;

                    cudaGraphNode_t n1 = nullptr;
                    cerr = cudaGraphAddChildGraphNode(&n1, main_graph, nullptr, 0, seg1);
                    if (cerr != cudaSuccess) break;

                    // Segment 2: Hardware Conditional IF Node (5L DFlash2 + W4 Draft LM Head + Partial Suffix Override + W=8 Tree Select)
                    cudaGraphNodeParams cParams{};
                    cParams.type = cudaGraphNodeTypeConditional;
                    cParams.conditional.handle = cond_h;
                    cParams.conditional.type = cudaGraphCondTypeIf;
                    cParams.conditional.size = 1;
                    cudaGraphNode_t n2 = nullptr;
                    cerr = cudaGraphAddNode(&n2, main_graph, &n1, nullptr, 1, &cParams);
                    if (cerr != cudaSuccess) break;

                    cerr = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                    if (cerr != cudaSuccess) break;
                    this->dflash2_rt->propose_batch_from_dev(
                        B_pad, rt.w.embed_tokens.as<__nv_bfloat16>(), rt.w.lm_head,
                        *ctx.backend, ctx.streams, s,
                        allow_w4 ? &rt.w4_lm_idx : nullptr,
                        allow_w4 ? &rt.w4_lm_ws  : nullptr
                    );
                    sm89::suffix_search_apply_sm89(
                        rt.suffix_ws, rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_anchor_ids,
                        this->dflash2_rt->draft_tokens, this->dflash2_rt->cand_ids, this->dflash2_rt->draft_q_rows,
                        B_pad, min_m, 64, 8, /*apply_override=*/true, s, active_b_dev
                    );
                    if (use_tree) {
                        sm89::tree_select_w8_sm89(
                            rt.d_batch_anchor_ids, this->dflash2_rt->cand_ids, this->dflash2_rt->sel_scores,
                            rt.suffix_ws.best_keys, this->dflash2_rt->draft_tokens,
                            rt.d_tree_state, /*beta=*/0.75f, min_m, s
                        );
                    }
                    cerr = cudaStreamEndCapture(s, &seg2);
                    if (cerr != cudaSuccess) break;

                    cudaGraphNode_t n2_body = nullptr;
                    cerr = cudaGraphAddChildGraphNode(&n2_body, cParams.conditional.phGraph_out[0], nullptr, 0, seg2);
                    if (cerr != cudaSuccess) break;

                    // Segment 3: Target Verify + W4/Exact Verify + Commit + DFlash2 Context Append + D2H Outputs
                    cerr = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                    if (cerr != cudaSuccess) break;
                    enqueue_target_verify_commit(graph_qsa_max_len);
                    cerr = cudaStreamEndCapture(s, &seg3);
                    if (cerr != cudaSuccess) break;

                    cudaGraphNode_t n3 = nullptr;
                    cerr = cudaGraphAddChildGraphNode(&n3, main_graph, &n2, 1, seg3);
                    if (cerr != cudaSuccess) break;
                } else {
                    cerr = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                    if (cerr != cudaSuccess) break;
                    if (W == 8 && use_df2) {
                        this->dflash2_rt->propose_batch_from_dev(
                            B_pad, rt.w.embed_tokens.as<__nv_bfloat16>(), rt.w.lm_head,
                            *ctx.backend, ctx.streams, s,
                            allow_w4 ? &rt.w4_lm_idx : nullptr,
                            allow_w4 ? &rt.w4_lm_ws  : nullptr
                        );
                        if (use_tree) {
                            sm89::tree_select_w8_sm89(
                                rt.d_batch_anchor_ids, this->dflash2_rt->cand_ids, this->dflash2_rt->sel_scores,
                                nullptr, this->dflash2_rt->draft_tokens,
                                rt.d_tree_state, /*beta=*/0.75f, 0, s
                            );
                        }
                    }
                    enqueue_target_verify_commit(graph_qsa_max_len);
                    cerr = cudaStreamEndCapture(s, &main_graph);
                    if (cerr != cudaSuccess) break;
                }
                cerr = cudaGraphInstantiate(&g_entry.exec, main_graph, 0);
            } while (false);

            if (seg1) cudaGraphDestroy(seg1);
            if (seg2) cudaGraphDestroy(seg2);
            if (seg3) cudaGraphDestroy(seg3);
            if (main_graph) cudaGraphDestroy(main_graph);

            if (cerr == cudaSuccess && g_entry.exec != nullptr) {
                g_entry.seen_count = 2;
            } else {
                std::fprintf(stderr, "[magnon] CUDA Graph capture fallback (B=%d B_pad=%d W=%d bkt=%d): %s\n",
                             B, B_pad, W, len_bucket, cudaGetErrorString(cerr));
                if (g_entry.exec) { cudaGraphExecDestroy(g_entry.exec); g_entry.exec = nullptr; }
                g_entry.seen_count = -1;
            }
        }

        bool used_suffix_skip = false;
        if (enable_graph && g_entry.seen_count >= 2 && g_entry.exec != nullptr) {
            // HOT PATH: ONE single cudaGraphLaunch + ONE cudaStreamSynchronize (0 mid-step sync, 0 launch gap!)
            MAGNON_CUDA_CHECK(cudaGraphLaunch(g_entry.exec, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            if (W == 8 && use_suf && *rt.h_suffix_all_skip != 0) {
                used_suffix_skip = true;
                ctx.stats.total_suffix_skips += 1;
            }
        } else {
            // Eager warmup step (populates cuBLASLt plan cache & kernel attrs cleanly before capture!)
            if (W == 8) {
                if (use_tree) {
                    sm89::tree_reset_inactive_sm89(rt.d_tree_state, s);
                }
                bool skip_dflash = false;
                if (use_suf) {
                    sm89::suffix_search_apply_sm89(
                        rt.suffix_ws, rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_anchor_ids,
                        this->dflash2_rt->draft_tokens, this->dflash2_rt->cand_ids, this->dflash2_rt->draft_q_rows,
                        B_pad, min_m, 64, 8, /*apply_override=*/true, s, active_b_dev
                    );
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.h_suffix_all_skip, rt.suffix_ws.all_skip_flag, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    skip_dflash = (*rt.h_suffix_all_skip != 0);
                }
                if (skip_dflash) {
                    used_suffix_skip = true;
                    ctx.stats.total_suffix_skips += 1;
                } else if (use_df2) {
                    this->dflash2_rt->propose_batch_from_dev(
                        B_pad, rt.w.embed_tokens.as<__nv_bfloat16>(), rt.w.lm_head,
                        *ctx.backend, ctx.streams, s,
                        allow_w4 ? &rt.w4_lm_idx : nullptr,
                        allow_w4 ? &rt.w4_lm_ws  : nullptr
                    );
                    if (use_suf) {
                        sm89::suffix_search_apply_sm89(
                            rt.suffix_ws, rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_anchor_ids,
                            this->dflash2_rt->draft_tokens, this->dflash2_rt->cand_ids, this->dflash2_rt->draft_q_rows,
                            B_pad, min_m, 64, 8, /*apply_override=*/true, s, active_b_dev
                        );
                    }
                    if (use_tree) {
                        sm89::tree_select_w8_sm89(
                            rt.d_batch_anchor_ids, this->dflash2_rt->cand_ids, this->dflash2_rt->sel_scores,
                            use_suf ? rt.suffix_ws.best_keys : nullptr, this->dflash2_rt->draft_tokens,
                            rt.d_tree_state, /*beta=*/0.75f, min_m, s
                        );
                    }
                }
            }
            enqueue_target_verify_commit(graph_qsa_max_len);
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

            if (enable_graph && g_entry.seen_count >= 0 && g_entry.exec == nullptr) {
                g_entry.seen_count += 1;
            }
        }

        int total_acc_step = 0;
        for (int b = 0; b < B; ++b) {
            auto& res = out_results[b];
            const auto& ao = rt.h_batch_accept_out[b];
            std::memset(&res, 0, sizeof(res));
            res.req_slot = stg.req_slots[b];
            res.num_accepted = ao.num_accepted;
            res.used_suffix = used_suffix_skip ? 1 : 0;
            res.used_bypass = used_bypass ? 1 : 0;
            for (int k = 0; k < ao.num_accepted && k < 8; ++k) {
                res.accepted_tokens[k]   = ao.accepted_tokens[k];
                res.accepted_logprobs[k] = ao.accepted_logprobs[k];
                if (reqs[b].sampling.return_logprobs) {
                    int tn = std::min(std::max(reqs[b].sampling.top_logprobs_num, 1), 16);
                    for (int j = 0; j < tn; ++j) {
                        res.top_ids[k][j]      = ao.top_ids[k][j];
                        res.top_logprobs[k][j] = ao.top_logprobs[k][j];
                    }
                }
            }
            total_acc_step += ao.num_accepted;
        }
        if (W > 1) {
            ctx.stats.total_verify_steps += static_cast<uint64_t>(B);
            ctx.stats.total_accepted_tokens += static_cast<uint64_t>(total_acc_step);
            float mean_acc = static_cast<float>(total_acc_step) / static_cast<float>(B);
            this->ema_accept_len = 0.85f * this->ema_accept_len + 0.15f * mean_acc;
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] decode_step error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::eval_last_logits(
    EngineContext& ctx,
    const int32_t* token_ids,
    int32_t num_tokens,
    float* out_logits_f32,
    int32_t vocab_size
) {
    if (!ctx.loaded || !this->qwen4_rt || !token_ids || num_tokens <= 0 || !out_logits_f32) {
        return MAGNON_ERR_INVALID_ARG;
    }
    if (vocab_size != qwen4::Qwen4Config::VOCAB_SIZE) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        this->qwen4_rt->reset_slot(0, ctx.streams.compute_main);
        int offset = 0;
        int chunk_max = this->qwen4_rt->max_chunk_tokens;
        while (offset < num_tokens) {
            int cur = std::min(chunk_max, num_tokens - offset);
            bool is_last = (offset + cur == num_tokens);
            this->qwen4_rt->forward_single_seq(
                token_ids + offset, cur, offset, 0, 0, false,
                *ctx.backend, ctx.streams,
                is_last, is_last ? out_logits_f32 : nullptr, nullptr
            );
            offset += cur;
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] eval_last_logits error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::clone_mamba_state(EngineContext& ctx, int32_t src_slot, int32_t dst_slot) {
    if (!ctx.loaded || !this->qwen4_rt) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        cudaStream_t s = ctx.streams.compute_main;
        this->qwen4_rt->clone_mamba_state(src_slot, dst_slot, s);
        if (this->dflash2_rt && this->dflash2_rt->enabled) {
            this->dflash2_rt->clone_slot(src_slot, dst_slot, s);
        }
        // Async on FIFO compute_main stream (no host sync stall!)
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] clone_mamba_state error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::reset_req_slot(EngineContext& ctx, int32_t req_slot) {
    if (!this->qwen4_rt) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        this->qwen4_rt->reset_slot(req_slot, ctx.streams.compute_main);
        // Async 1-launch kernel on FIFO compute_main stream (eliminates 32x host sync stalls!)
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] reset_req_slot error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

// ============================================================================
// L2 Host RAM HiCache (Zero Extra GPU VRAM: phase_slab bounce + pinned DMA)
// ============================================================================


template <typename Fn>
void for_each_mamba_slice(
    qwen4::Qwen4Runtime& rt,
    dflash2::DFlash2Runtime* df2,
    int gpu_ms,
    bool ssm_fp32,
    bool has_suffix,
    bool has_dflash2,
    Fn&& fn
) {
    const int max_ms = rt.max_mamba_slots;
    const size_t conv_stride = 8192ULL * 3 * sizeof(__nv_bfloat16);
    const size_t ssm_stride  = 32ULL * 128 * 128 * (ssm_fp32 ? 4ULL : 2ULL);
    for (int gi = 0; gi < qwen4::Qwen4Config::NUM_GDN_LAYERS; ++gi) {
        size_t co = (static_cast<size_t>(gi) * max_ms + gpu_ms) * conv_stride;
        fn(reinterpret_cast<uint8_t*>(rt.gdn_conv_state) + co, conv_stride);
        size_t so = (static_cast<size_t>(gi) * max_ms + gpu_ms) * ssm_stride;
        fn(reinterpret_cast<uint8_t*>(rt.gdn_ssm_state) + so, ssm_stride);
    }
    const size_t ple_stride = 8192ULL * qwen4::Qwen4Config::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16);
    fn(reinterpret_cast<uint8_t*>(rt.ple_conv_state) + static_cast<size_t>(gpu_ms) * ple_stride, ple_stride);
    fn(reinterpret_cast<uint8_t*>(rt.ple_tok_hist + static_cast<size_t>(gpu_ms) * 2), 2ULL * sizeof(int32_t));
    const size_t pend_stride = 4ULL * 128 * sizeof(__nv_bfloat16);
    for (int qi = 0; qi < qwen4::Qwen4Config::NUM_QSA_LAYERS; ++qi) {
        size_t po = (static_cast<size_t>(qi) * max_ms + gpu_ms) * pend_stride;
        fn(reinterpret_cast<uint8_t*>(rt.idx_pending_k) + po, pend_stride);
    }
    if (has_suffix && rt.suffix_ws.hist_buf) {
        const size_t suf_stride = static_cast<size_t>(sm89::SuffixWorkspace::HIST_SIZE) * sizeof(int32_t);
        fn(reinterpret_cast<uint8_t*>(rt.suffix_ws.hist_buf) + static_cast<size_t>(gpu_ms) * suf_stride, suf_stride);
    }
    if (has_dflash2 && df2 && df2->enabled) {
        const size_t slot_elems  = static_cast<size_t>(dflash2::DFlash2Config::SWA_WINDOW) * 2 * 128;
        const size_t slot_bytes  = slot_elems * sizeof(__nv_bfloat16);
        const size_t layer_elems = static_cast<size_t>(df2->max_mamba_slots) * slot_elems;
        for (int l = 0; l < dflash2::DFlash2Config::NUM_LAYERS; ++l) {
            size_t base = static_cast<size_t>(l) * layer_elems + static_cast<size_t>(gpu_ms) * slot_elems;
            fn(reinterpret_cast<uint8_t*>(df2->kv_k + base), slot_bytes);
            fn(reinterpret_cast<uint8_t*>(df2->kv_v + base), slot_bytes);
        }
    }
}




MagnonStatus Qwen4RuntimeAdapter::hicache_init(
    EngineContext& ctx,
    uint64_t host_budget_bytes,
    int32_t* out_l2_kv_pages,
    int32_t* out_l2_mamba_slots
) {
    if (!ctx.loaded || !this->qwen4_rt || !out_l2_kv_pages || !out_l2_mamba_slots) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
    this->hicache.release();
        *out_l2_kv_pages = 0;
        *out_l2_mamba_slots = 0;
        if (host_budget_bytes < 128ULL * 1024 * 1024) {
            return MAGNON_OK;
        }

        auto& rt = *this->qwen4_rt;
        auto& hc = this->hicache;
        hc.is_bf16_kv  = (ctx.cfg.kv_dtype == MAGNON_KV_BF16);
        hc.ssm_fp32    = (ctx.cfg.ssm_dtype == MAGNON_SSM_FP32);
        hc.has_suffix  = (rt.suffix_ws.hist_buf != nullptr);
        hc.has_dflash2 = (this->dflash2_rt && this->dflash2_rt->enabled);
        hc.page_bytes  = hc.is_bf16_kv ? sm89::HICACHE_BF16_PAGE_BYTES : sm89::HICACHE_FP4_PAGE_BYTES;

        size_t mbytes = 0;
        for_each_mamba_slice(rt, this->dflash2_rt.get(), 0, hc.ssm_fp32, hc.has_suffix, hc.has_dflash2,
                             [&](void*, size_t n) { mbytes += n; });
        hc.mamba_slot_bytes = hal::align_up(mbytes, 4096);

        // Allocate ~18% of L2 host budget to Mamba checkpoints (clamped [2..128]), rest to L2 KV pages
        uint64_t max_mamba_budget = std::min<uint64_t>(host_budget_bytes / 2, static_cast<uint64_t>(host_budget_bytes * 0.18));
        int32_t n_mamba = static_cast<int32_t>(max_mamba_budget / hc.mamba_slot_bytes);
        if (n_mamba < 2 && host_budget_bytes >= 2ULL * hc.mamba_slot_bytes + 32ULL * 1024 * 1024) {
            n_mamba = 2;
        }
        n_mamba = std::min<int32_t>(n_mamba, 128);
        uint64_t mamba_total = static_cast<uint64_t>(n_mamba) * hc.mamba_slot_bytes;
        uint64_t kv_budget   = (host_budget_bytes > mamba_total) ? (host_budget_bytes - mamba_total) : 0;
        int32_t n_pages      = static_cast<int32_t>(std::min<uint64_t>(kv_budget / hc.page_bytes, 2000000ULL));
        if (n_pages < 256) {
            return MAGNON_OK;
        }

        size_t kv_mmap_b    = hal::align_up(static_cast<size_t>(n_pages) * hc.page_bytes, 4096);
        size_t mamba_mmap_b = (n_mamba > 0) ? hal::align_up(mamba_total, 4096) : 0;

        // Anonymous mmap: zero startup latency, zero physical RSS until actual L1->L2 offload!
        void* kv_p = mmap(nullptr, kv_mmap_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (kv_p == MAP_FAILED) {
            return MAGNON_ERR_OOM;
        }
        madvise(kv_p, kv_mmap_b, MADV_HUGEPAGE);

        void* mb_p = nullptr;
        if (mamba_mmap_b > 0) {
            mb_p = mmap(nullptr, mamba_mmap_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mb_p == MAP_FAILED) {
                munmap(kv_p, kv_mmap_b);
                return MAGNON_ERR_OOM;
            }
            madvise(mb_p, mamba_mmap_b, MADV_HUGEPAGE);
        }

        uint8_t* pb = nullptr;
        cudaError_t ce = cudaHostAlloc(&pb, HiCacheHostPool::PINNED_BOUNCE_BYTES, cudaHostAllocDefault);
        if (ce != cudaSuccess) {
            munmap(kv_p, kv_mmap_b);
            if (mb_p) munmap(mb_p, mamba_mmap_b);
            return MAGNON_ERR_OOM;
        }

        hc.l2_kv_base          = reinterpret_cast<uint8_t*>(kv_p);
        hc.l2_kv_mmap_bytes    = kv_mmap_b;
        hc.l2_mamba_base       = reinterpret_cast<uint8_t*>(mb_p);
        hc.l2_mamba_mmap_bytes = mamba_mmap_b;
        hc.pinned_bounce       = pb;
        hc.l2_kv_pages         = n_pages;
        hc.l2_mamba_slots      = n_mamba;
        hc.l2_mrope_deltas.assign(n_mamba, 0);
        hc.enabled             = true;

        *out_l2_kv_pages    = n_pages;
        *out_l2_mamba_slots = n_mamba;
        std::fprintf(stderr,
            "[magnon] L2 Host HiCache ready (lazy mmap, 0 GPU VRAM): %.2f GB KV (%d pages = %d tokens) + %.2f GB Mamba (%d slots, %.1f MB/slot)\n",
            kv_mmap_b / 1e9, n_pages, n_pages * 4,
            mamba_mmap_b / 1e9, n_mamba, hc.mamba_slot_bytes / 1e6
        );
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] hicache_init error: %s\n", e.what());
        return MAGNON_ERR_INTERNAL;
    }
}

MagnonStatus Qwen4RuntimeAdapter::hicache_offload_pages(
    EngineContext& ctx,
    const int32_t* gpu_page_ids,
    const int32_t* l2_page_ids,
    int32_t num_pages
) {
    if (!this->qwen4_rt || !this->hicache.enabled) return MAGNON_ERR_INVALID_ARG;
    if (num_pages <= 0) return MAGNON_OK;
    if (!gpu_page_ids || !l2_page_ids) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        auto& rt = *this->qwen4_rt;
        auto& hc = this->hicache;
        cudaStream_t s = ctx.streams.compute_main;

        // Reuse idle phase_slab[0..16MB) as GPU bounce + [16MB..16MB+64KB) for d_page_ids (0 extra VRAM!)
        uint8_t* gpu_bounce = rt.qsa_pf_ws.k_s8;
        int32_t* d_pids     = reinterpret_cast<int32_t*>(gpu_bounce + HiCacheHostPool::PINNED_BOUNCE_BYTES);
        const int max_chunk = static_cast<int>(HiCacheHostPool::PINNED_BOUNCE_BYTES / hc.page_bytes);

        for (int off = 0; off < num_pages; off += max_chunk) {
            int cnt = std::min(max_chunk, num_pages - off);
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pids, gpu_page_ids + off, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            sm89::hicache_gather_pages_sm89(
                hc.is_bf16_kv, rt.max_kv_pages,
                rt.kv_k_bf16, rt.kv_v_bf16,
                rt.kv_k_fp4, rt.kv_k_sf, rt.kv_v_fp4, rt.kv_v_sf,
                rt.idx_comp_k_fp8, rt.idx_comp_k_s,
                d_pids, cnt, gpu_bounce, s
            );
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(hc.pinned_bounce, gpu_bounce, static_cast<size_t>(cnt) * hc.page_bytes, cudaMemcpyDeviceToHost, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            for (int i = 0; i < cnt; ++i) {
                int32_t l2p = l2_page_ids[off + i];
                if (l2p >= 0 && l2p < hc.l2_kv_pages) {
                    std::memcpy(
                        hc.l2_kv_base + static_cast<size_t>(l2p) * hc.page_bytes,
                        hc.pinned_bounce + static_cast<size_t>(i) * hc.page_bytes,
                        hc.page_bytes
                    );
                }
            }
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] hicache_offload_pages error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::hicache_load_pages(
    EngineContext& ctx,
    const int32_t* l2_page_ids,
    const int32_t* gpu_page_ids,
    int32_t num_pages
) {
    if (!this->qwen4_rt || !this->hicache.enabled) return MAGNON_ERR_INVALID_ARG;
    if (num_pages <= 0) return MAGNON_OK;
    if (!l2_page_ids || !gpu_page_ids) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        auto& rt = *this->qwen4_rt;
        auto& hc = this->hicache;
        cudaStream_t s = ctx.streams.compute_main;

        uint8_t* gpu_bounce = rt.qsa_pf_ws.k_s8;
        int32_t* d_pids     = reinterpret_cast<int32_t*>(gpu_bounce + HiCacheHostPool::PINNED_BOUNCE_BYTES);
        const int max_chunk = static_cast<int>(HiCacheHostPool::PINNED_BOUNCE_BYTES / hc.page_bytes);

        for (int off = 0; off < num_pages; off += max_chunk) {
            int cnt = std::min(max_chunk, num_pages - off);
            for (int i = 0; i < cnt; ++i) {
                int32_t l2p = l2_page_ids[off + i];
                if (l2p >= 0 && l2p < hc.l2_kv_pages) {
                    std::memcpy(
                        hc.pinned_bounce + static_cast<size_t>(i) * hc.page_bytes,
                        hc.l2_kv_base + static_cast<size_t>(l2p) * hc.page_bytes,
                        hc.page_bytes
                    );
                }
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pids, gpu_page_ids + off, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(gpu_bounce, hc.pinned_bounce, static_cast<size_t>(cnt) * hc.page_bytes, cudaMemcpyHostToDevice, s));
            sm89::hicache_scatter_pages_sm89(
                hc.is_bf16_kv, rt.max_kv_pages,
                rt.kv_k_bf16, rt.kv_v_bf16,
                rt.kv_k_fp4, rt.kv_k_sf, rt.kv_v_fp4, rt.kv_v_sf,
                rt.idx_comp_k_fp8, rt.idx_comp_k_s,
                d_pids, cnt, gpu_bounce, s
            );
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] hicache_load_pages error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::hicache_offload_mamba(
    EngineContext& ctx,
    int32_t gpu_mamba_slot,
    int32_t l2_mamba_slot
) {
    if (!this->qwen4_rt || !this->hicache.enabled) return MAGNON_ERR_INVALID_ARG;
    auto& rt = *this->qwen4_rt;
    auto& hc = this->hicache;
    if (gpu_mamba_slot < 0 || gpu_mamba_slot >= rt.max_mamba_slots ||
        l2_mamba_slot < 0 || l2_mamba_slot >= hc.l2_mamba_slots || !hc.l2_mamba_base) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        cudaStream_t s = ctx.streams.compute_main;

        // Flush any uncommitted ReplaySSM deltas into h0 before saving snapshot!
        if (!rt.gdn_ws.ssm_fp32 && rt.mamba_active_req_slot[gpu_mamba_slot] >= 0) {
            sm89::gdn_replayssm_force_flush_slot_bf16_sm89(
                reinterpret_cast<__nv_bfloat16*>(rt.gdn_ssm_state),
                rt.mamba_active_req_slot[gpu_mamba_slot],
                gpu_mamba_slot, rt.gdn_ws, s
            );
        }
        hc.l2_mrope_deltas[l2_mamba_slot] = rt.slot_mrope_delta[gpu_mamba_slot];

        uint8_t* host_dst = hc.l2_mamba_base + static_cast<size_t>(l2_mamba_slot) * hc.mamba_slot_bytes;
        size_t h_off = 0;
        size_t p_off = 0;
        auto flush_d2h = [&]() {
            if (p_off == 0) return;
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            std::memcpy(host_dst + h_off, hc.pinned_bounce, p_off);
            h_off += p_off;
            p_off = 0;
        };

        for_each_mamba_slice(
            rt, this->dflash2_rt.get(), gpu_mamba_slot,
            hc.ssm_fp32, hc.has_suffix, hc.has_dflash2,
            [&](void* dev_ptr, size_t nbytes) {
                if (p_off + nbytes > HiCacheHostPool::PINNED_BOUNCE_BYTES) {
                    flush_d2h();
                }
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(hc.pinned_bounce + p_off, dev_ptr, nbytes, cudaMemcpyDeviceToHost, s));
                p_off += nbytes;
            }
        );
        flush_d2h();
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] hicache_offload_mamba error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::hicache_load_mamba(
    EngineContext& ctx,
    int32_t l2_mamba_slot,
    int32_t gpu_mamba_slot
) {
    if (!this->qwen4_rt || !this->hicache.enabled) return MAGNON_ERR_INVALID_ARG;
    auto& rt = *this->qwen4_rt;
    auto& hc = this->hicache;
    if (gpu_mamba_slot < 0 || gpu_mamba_slot >= rt.max_mamba_slots ||
        l2_mamba_slot < 0 || l2_mamba_slot >= hc.l2_mamba_slots || !hc.l2_mamba_base) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        cudaStream_t s = ctx.streams.compute_main;

        rt.slot_mrope_delta[gpu_mamba_slot] = hc.l2_mrope_deltas[l2_mamba_slot];
        rt.mamba_active_req_slot[gpu_mamba_slot] = -1;

        const uint8_t* host_src = hc.l2_mamba_base + static_cast<size_t>(l2_mamba_slot) * hc.mamba_slot_bytes;
        size_t h_off = 0;
        size_t p_off = 0;
        auto flush_h2d = [&]() {
            if (p_off == 0) return;
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            p_off = 0;
        };

        for_each_mamba_slice(
            rt, this->dflash2_rt.get(), gpu_mamba_slot,
            hc.ssm_fp32, hc.has_suffix, hc.has_dflash2,
            [&](void* dev_ptr, size_t nbytes) {
                if (p_off + nbytes > HiCacheHostPool::PINNED_BOUNCE_BYTES) {
                    flush_h2d();
                }
                std::memcpy(hc.pinned_bounce + p_off, host_src + h_off, nbytes);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(dev_ptr, hc.pinned_bounce + p_off, nbytes, cudaMemcpyHostToDevice, s));
                h_off += nbytes;
                p_off += nbytes;
            }
        );
        flush_h2d();
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] hicache_load_mamba error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::get_tiered_kv_stats(EngineContext& ctx, MagnonTieredKvStats* out) {
    if (!out) return MAGNON_ERR_INVALID_ARG;
    *out = MagnonTieredKvStats{};
    if (!this->qwen4_rt) return MAGNON_OK;
    auto& rt = *this->qwen4_rt;
    out->kv_arch                  = static_cast<int32_t>(rt.kv_arch_);
    out->evict_policy             = static_cast<int32_t>(rt.evict_policy_);
    out->prefetch_enabled         = rt.kv_prefetch_ ? 1 : 0;
    out->gpu_hot_groups_per_layer = rt.is_tiered_ ? rt.tiered_layers_[0].hot_cap : rt.max_kv_pages;
    out->max_single_req_tokens    = static_cast<int64_t>(rt.max_pages_per_req) * 4LL;
    out->logical_kv_tokens_capacity = static_cast<int64_t>(std::max(0, rt.max_kv_pages - 2)) * 4LL;
    out->host_kv_tokens_capacity  = rt.is_tiered_ ? (static_cast<int64_t>(rt.max_kv_pages) * 4LL)
                                                  : (static_cast<int64_t>(this->hicache.l2_kv_pages) * 4LL);
    out->gpu_index_bytes          = rt.is_tiered_ ? rt.tiered_gpu_index_bytes_
                                                  : (static_cast<uint64_t>(qwen4::Qwen4Config::NUM_QSA_LAYERS) * rt.max_kv_pages * 132ULL);
    out->gpu_dir_bytes            = rt.is_tiered_ ? rt.tiered_meta_arena.capacity() : 0ULL;
    out->gpu_hot_kv_bytes         = rt.kv_arena.capacity();
    out->host_kv_bytes            = rt.is_tiered_ ? rt.tiered_host_kv_bytes_ : static_cast<uint64_t>(this->hicache.l2_kv_mmap_bytes);
    out->host_kv_pinned_bytes     = (rt.is_tiered_ && rt.tiered_host_uva_reg_) ? rt.tiered_host_kv_bytes_ : 0ULL;
    if (rt.is_tiered_ && rt.tiered_sc_.cum_stats) {
        uint64_t h_st[12] = {};
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        MAGNON_CUDA_CHECK(cudaMemcpy(h_st, rt.tiered_sc_.cum_stats, sizeof(h_st), cudaMemcpyDeviceToHost));
        out->hot_hits            = h_st[0];
        out->hot_misses          = h_st[1];
        out->hot_evictions       = h_st[2];
        out->hot_overflows       = h_st[3];
        out->pcie_h2d_bytes      = h_st[4];
        out->pcie_d2h_bytes      = h_st[5];
        out->comp_encoded_groups = h_st[6];
        out->comp_raw_fallbacks  = h_st[7];
        out->comp_encoded_bytes  = h_st[8];
        out->prefetch_issued     = h_st[9];
        out->prefetch_hits       = h_st[10];
    }
    return MAGNON_OK;
}

MagnonStatus Qwen4RuntimeAdapter::invalidate_kv_pages(
    EngineContext& ctx, const int32_t* page_ids, int32_t num_pages
) {
    if (!this->qwen4_rt || !this->qwen4_rt->is_tiered_ || !page_ids || num_pages <= 0) {
        return MAGNON_OK;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        this->qwen4_rt->invalidate_tiered_pages(page_ids, num_pages, ctx.streams.compute_main);
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] Qwen4 invalidate_kv_pages error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::kv_page_export_bytes(
    EngineContext& ctx, uint64_t* out_page_b, uint64_t* out_state_b
) {
    if (!this->qwen4_rt || !out_page_b || !out_state_b) return MAGNON_ERR_INVALID_ARG;
    auto& rt = *this->qwen4_rt;
    const bool is_bf16  = (ctx.cfg.kv_dtype == MAGNON_KV_BF16);
    const bool ssm_fp32 = (ctx.cfg.ssm_dtype == MAGNON_SSM_FP32);
    const bool has_suf  = (rt.suffix_ws.hist_buf != nullptr);
    const bool has_df2  = (this->dflash2_rt && this->dflash2_rt->enabled);
    *out_page_b = is_bf16 ? sm89::HICACHE_BF16_PAGE_BYTES : sm89::HICACHE_FP4_PAGE_BYTES;
    size_t st_b = 16ULL; // [0..3]=mrope_delta, [4..15]=reserved
    for_each_mamba_slice(rt, this->dflash2_rt.get(), 0, ssm_fp32, has_suf, has_df2,
                         [&](void*, size_t n) { st_b += n; });
    if (rt.is_tiered_) {
        const size_t tail_blk_b = is_bf16 ? kv::Q4_BF16_BLK_BYTES : kv::Q4_FP4_BLK_BYTES;
        st_b += static_cast<size_t>(qwen4::Qwen4Config::NUM_QSA_LAYERS) * tail_blk_b;
    }
    *out_state_b = hal::align_up(st_b, 4096);
    return MAGNON_OK;
}

MagnonStatus Qwen4RuntimeAdapter::export_pages_to_host(
    EngineContext& ctx, const int32_t* page_ids, int32_t num_pages, void* host_dst, uint64_t dst_bytes
) {
    if (!this->qwen4_rt || !page_ids || num_pages < 0 || (!host_dst && num_pages > 0)) {
        return MAGNON_ERR_INVALID_ARG;
    }
    if (num_pages == 0) return MAGNON_OK;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        auto& rt = *this->qwen4_rt;
        cudaStream_t s = ctx.streams.compute_main;
        const bool is_bf16 = (ctx.cfg.kv_dtype == MAGNON_KV_BF16);
        const size_t page_b = is_bf16 ? sm89::HICACHE_BF16_PAGE_BYTES : sm89::HICACHE_FP4_PAGE_BYTES;
        if (dst_bytes < static_cast<uint64_t>(num_pages) * page_b) return MAGNON_ERR_INVALID_ARG;

        if (!nvme_pinned_bounce) {
            MAGNON_CUDA_CHECK(cudaHostAlloc(&nvme_pinned_bounce, NVME_BOUNCE_BYTES, cudaHostAllocDefault));
        }
        uint8_t* dst_base   = reinterpret_cast<uint8_t*>(host_dst);
        uint8_t* gpu_bounce = rt.qsa_pf_ws.k_s8; // idle between forwards (0 extra VRAM!)
        int32_t* d_pids     = reinterpret_cast<int32_t*>(gpu_bounce + NVME_BOUNCE_BYTES);

        if (!rt.is_tiered_) {
            const int max_chunk = static_cast<int>(NVME_BOUNCE_BYTES / page_b);
            for (int off = 0; off < num_pages; off += max_chunk) {
                int cnt = std::min(max_chunk, num_pages - off);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pids, page_ids + off, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                sm89::hicache_gather_pages_sm89(
                    is_bf16, rt.max_kv_pages,
                    rt.kv_k_bf16, rt.kv_v_bf16,
                    rt.kv_k_fp4, rt.kv_k_sf, rt.kv_v_fp4, rt.kv_v_sf,
                    rt.idx_comp_k_fp8, rt.idx_comp_k_s,
                    d_pids, cnt, gpu_bounce, s
                );
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(nvme_pinned_bounce, gpu_bounce, static_cast<size_t>(cnt) * page_b, cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                std::memcpy(dst_base + static_cast<size_t>(off) * page_b, nvme_pinned_bounce, static_cast<size_t>(cnt) * page_b);
            }
            return MAGNON_OK;
        }

        // Tiered mode: pack 10L IndexPool on GPU + export 10L Host L2 KV blocks (decoding EXP4-EX if compressed!)
        const bool is_comp    = is_bf16 && kv::is_comp_arch(rt.kv_arch_);
        const size_t kv_blk_b = is_bf16 ? kv::Q4_BF16_BLK_BYTES : kv::Q4_FP4_BLK_BYTES;
        const size_t lay_b    = is_bf16 ? sm89::HICACHE_BF16_LAYER_BYTES : sm89::HICACHE_FP4_LAYER_BYTES;
        const size_t idx_p_b  = static_cast<size_t>(qwen4::Qwen4Config::NUM_QSA_LAYERS) * 144ULL;

        // 1. Gather 10L GPU IndexPool into dst_base layer trailers
        const int idx_chunk = static_cast<int>(NVME_BOUNCE_BYTES / idx_p_b);
        for (int off = 0; off < num_pages; off += idx_chunk) {
            int cnt = std::min(idx_chunk, num_pages - off);
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pids, page_ids + off, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            kv::qwen4_tiered_pack_idx_pages_sm89(
                rt.idx_comp_k_fp8, rt.idx_comp_k_s, rt.max_kv_pages, d_pids, cnt, gpu_bounce, s
            );
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(nvme_pinned_bounce, gpu_bounce, static_cast<size_t>(cnt) * idx_p_b, cudaMemcpyDeviceToHost, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            for (int i = 0; i < cnt; ++i) {
                uint8_t* p_dst = dst_base + static_cast<size_t>(off + i) * page_b;
                const uint8_t* p_idx = nvme_pinned_bounce + static_cast<size_t>(i) * idx_p_b;
                for (int qi = 0; qi < qwen4::Qwen4Config::NUM_QSA_LAYERS; ++qi) {
                    std::memcpy(p_dst + static_cast<size_t>(qi) * lay_b + kv_blk_b, p_idx + static_cast<size_t>(qi) * 144ULL, 144ULL);
                }
            }
        }

        // 2. Export 10L Host L2 KV payloads
        if (!is_comp) {
            for (int i = 0; i < num_pages; ++i) {
                int32_t gid = page_ids[i];
                if (gid < 0 || gid >= rt.max_kv_pages) continue;
                uint8_t* p_dst = dst_base + static_cast<size_t>(i) * page_b;
                for (int qi = 0; qi < qwen4::Qwen4Config::NUM_QSA_LAYERS; ++qi) {
                    const uint8_t* src = rt.tiered_layers_[qi].h_host_kv + static_cast<size_t>(gid) * kv_blk_b;
                    std::memcpy(p_dst + static_cast<size_t>(qi) * lay_b, src, kv_blk_b);
                }
            }
        } else {
            // Decode EXP4-EX blocks to canonical BF16 [8,192 B] via GPU batch decoder (bit-exact!)
            // Layout in idle gpu_bounce: [0..8MB) compressed slots, [8MB..16MB) decoded raw BF16, [16MB..24MB) raw ov
            uint8_t* d_comp_in = gpu_bounce;
            __nv_bfloat16* d_raw_out = reinterpret_cast<__nv_bfloat16*>(gpu_bounce + 8ULL * 1024 * 1024);
            uint8_t* d_ov_tmp  = gpu_bounce + 16ULL * 1024 * 1024;
            const int batch_blks = std::min(512, static_cast<int>((8ULL * 1024 * 1024) / kv::Q4_BF16_BLK_BYTES));

            for (int qi = 0; qi < qwen4::Qwen4Config::NUM_QSA_LAYERS; ++qi) {
                const auto& ld = rt.tiered_layers_[qi];
                for (int off = 0; off < num_pages; off += batch_blks) {
                    int cnt = std::min(batch_blks, num_pages - off);
                    // Copy compressed slots into pinned bounce[0..8MB) and any rare raw ov halves into [8MB..16MB)
                    uint8_t* h_comp = nvme_pinned_bounce;
                    uint8_t* h_ov   = nvme_pinned_bounce + 8ULL * 1024 * 1024;
                    uint32_t ov_cnt = 0;
                    for (int i = 0; i < cnt; ++i) {
                        int32_t gid = page_ids[off + i];
                        const uint8_t* src = ld.h_host_kv + static_cast<size_t>(gid) * kv::Q4_EXP4_BLK_STRIDE;
                        uint8_t* dst = h_comp + static_cast<size_t>(i) * kv::Q4_EXP4_BLK_STRIDE;
                        std::memcpy(dst, src, kv::Q4_EXP4_BLK_STRIDE);
                        for (int h = 0; h < 2; ++h) {
                            auto* hdr = reinterpret_cast<kv::Exp4GroupHeader*>(dst + static_cast<size_t>(h) * kv::Q4_EXP4_HALF_STRIDE);
                            if (hdr->flag != kv::EXP4_FLAG_COMP && ld.h_host_raw_ov) {
                                uint32_t orig_ov = static_cast<uint32_t>(hdr->tok_esc_off[0]) | (static_cast<uint32_t>(hdr->tok_esc_off[1]) << 16);
                                uint32_t loc_ov = ov_cnt++;
                                std::memcpy(h_ov + static_cast<size_t>(loc_ov) * kv::Q4_BF16_HALF_BYTES,
                                            ld.h_host_raw_ov + static_cast<size_t>(orig_ov) * kv::Q4_BF16_HALF_BYTES,
                                            kv::Q4_BF16_HALF_BYTES);
                                hdr->tok_esc_off[0] = static_cast<uint16_t>(loc_ov & 0xFFFFu);
                                hdr->tok_esc_off[1] = static_cast<uint16_t>((loc_ov >> 16) & 0xFFFFu);
                            }
                        }
                    }
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_comp_in, h_comp, static_cast<size_t>(cnt) * kv::Q4_EXP4_BLK_STRIDE, cudaMemcpyHostToDevice, s));
                    if (ov_cnt > 0) {
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_ov_tmp, h_ov, static_cast<size_t>(ov_cnt) * kv::Q4_BF16_HALF_BYTES, cudaMemcpyHostToDevice, s));
                    }
                    kv::qwen4_exp4_decode_batch_sm89(d_comp_in, (ov_cnt > 0) ? d_ov_tmp : nullptr, d_raw_out, cnt, s);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(nvme_pinned_bounce, d_raw_out, static_cast<size_t>(cnt) * kv::Q4_BF16_BLK_BYTES, cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    for (int i = 0; i < cnt; ++i) {
                        uint8_t* p_dst = dst_base + static_cast<size_t>(off + i) * page_b + static_cast<size_t>(qi) * lay_b;
                        std::memcpy(p_dst, nvme_pinned_bounce + static_cast<size_t>(i) * kv::Q4_BF16_BLK_BYTES, kv::Q4_BF16_BLK_BYTES);
                    }
                }
            }
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] Qwen4 export_pages_to_host error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::import_pages_from_host(
    EngineContext& ctx, const int32_t* page_ids, int32_t num_pages, const void* host_src, uint64_t src_bytes
) {
    if (!this->qwen4_rt || !page_ids || num_pages < 0 || (!host_src && num_pages > 0)) {
        return MAGNON_ERR_INVALID_ARG;
    }
    if (num_pages == 0) return MAGNON_OK;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        auto& rt = *this->qwen4_rt;
        cudaStream_t s = ctx.streams.compute_main;
        const bool is_bf16 = (ctx.cfg.kv_dtype == MAGNON_KV_BF16);
        const size_t page_b = is_bf16 ? sm89::HICACHE_BF16_PAGE_BYTES : sm89::HICACHE_FP4_PAGE_BYTES;
        if (src_bytes < static_cast<uint64_t>(num_pages) * page_b) return MAGNON_ERR_INVALID_ARG;

        if (!nvme_pinned_bounce) {
            MAGNON_CUDA_CHECK(cudaHostAlloc(&nvme_pinned_bounce, NVME_BOUNCE_BYTES, cudaHostAllocDefault));
        }
        const uint8_t* src_base = reinterpret_cast<const uint8_t*>(host_src);
        uint8_t* gpu_bounce = rt.qsa_pf_ws.k_s8;
        int32_t* d_pids     = reinterpret_cast<int32_t*>(gpu_bounce + NVME_BOUNCE_BYTES);

        if (!rt.is_tiered_) {
            const int max_chunk = static_cast<int>(NVME_BOUNCE_BYTES / page_b);
            for (int off = 0; off < num_pages; off += max_chunk) {
                int cnt = std::min(max_chunk, num_pages - off);
                std::memcpy(nvme_pinned_bounce, src_base + static_cast<size_t>(off) * page_b, static_cast<size_t>(cnt) * page_b);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pids, page_ids + off, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(gpu_bounce, nvme_pinned_bounce, static_cast<size_t>(cnt) * page_b, cudaMemcpyHostToDevice, s));
                sm89::hicache_scatter_pages_sm89(
                    is_bf16, rt.max_kv_pages,
                    rt.kv_k_bf16, rt.kv_v_bf16,
                    rt.kv_k_fp4, rt.kv_k_sf, rt.kv_v_fp4, rt.kv_v_sf,
                    rt.idx_comp_k_fp8, rt.idx_comp_k_s,
                    d_pids, cnt, gpu_bounce, s
                );
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            }
            return MAGNON_OK;
        }

        // Tiered mode: invalidate target pages first, unpack 10L IndexPool to GPU, import 10L KV into Host L2!
        rt.invalidate_tiered_pages(page_ids, num_pages, s);
        const bool is_comp    = is_bf16 && kv::is_comp_arch(rt.kv_arch_);
        const size_t kv_blk_b = is_bf16 ? kv::Q4_BF16_BLK_BYTES : kv::Q4_FP4_BLK_BYTES;
        const size_t lay_b    = is_bf16 ? sm89::HICACHE_BF16_LAYER_BYTES : sm89::HICACHE_FP4_LAYER_BYTES;
        const size_t idx_p_b  = static_cast<size_t>(qwen4::Qwen4Config::NUM_QSA_LAYERS) * 144ULL;

        // 1. Restore 10L GPU IndexPool
        const int idx_chunk = static_cast<int>(NVME_BOUNCE_BYTES / idx_p_b);
        for (int off = 0; off < num_pages; off += idx_chunk) {
            int cnt = std::min(idx_chunk, num_pages - off);
            for (int i = 0; i < cnt; ++i) {
                const uint8_t* p_src = src_base + static_cast<size_t>(off + i) * page_b;
                uint8_t* p_idx = nvme_pinned_bounce + static_cast<size_t>(i) * idx_p_b;
                for (int qi = 0; qi < qwen4::Qwen4Config::NUM_QSA_LAYERS; ++qi) {
                    std::memcpy(p_idx + static_cast<size_t>(qi) * 144ULL, p_src + static_cast<size_t>(qi) * lay_b + kv_blk_b, 144ULL);
                }
            }
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pids, page_ids + off, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(gpu_bounce, nvme_pinned_bounce, static_cast<size_t>(cnt) * idx_p_b, cudaMemcpyHostToDevice, s));
            kv::qwen4_tiered_unpack_idx_pages_sm89(
                rt.idx_comp_k_fp8, rt.idx_comp_k_s, rt.max_kv_pages, d_pids, cnt, gpu_bounce, s
            );
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
        }

        // 2. Restore 10L Host L2 KV payloads
        if (!is_comp) {
            for (int i = 0; i < num_pages; ++i) {
                int32_t gid = page_ids[i];
                if (gid < 0 || gid >= rt.max_kv_pages) continue;
                const uint8_t* p_src = src_base + static_cast<size_t>(i) * page_b;
                for (int qi = 0; qi < qwen4::Qwen4Config::NUM_QSA_LAYERS; ++qi) {
                    uint8_t* dst = rt.tiered_layers_[qi].h_host_kv + static_cast<size_t>(gid) * kv_blk_b;
                    std::memcpy(dst, p_src + static_cast<size_t>(qi) * lay_b, kv_blk_b);
                }
            }
        } else {
            __nv_bfloat16* d_raw_in  = reinterpret_cast<__nv_bfloat16*>(gpu_bounce);
            uint8_t*       d_comp_out = gpu_bounce + 8ULL * 1024 * 1024;
            const int batch_blks = std::min(512, static_cast<int>((8ULL * 1024 * 1024) / kv::Q4_BF16_BLK_BYTES));
            const bool is_uva = kv::is_uva_arch(rt.kv_arch_);

            for (int qi = 0; qi < qwen4::Qwen4Config::NUM_QSA_LAYERS; ++qi) {
                auto& ld = rt.tiered_layers_[qi];
                for (int off = 0; off < num_pages; off += batch_blks) {
                    int cnt = std::min(batch_blks, num_pages - off);
                    for (int i = 0; i < cnt; ++i) {
                        const uint8_t* p_src = src_base + static_cast<size_t>(off + i) * page_b + static_cast<size_t>(qi) * lay_b;
                        std::memcpy(nvme_pinned_bounce + static_cast<size_t>(i) * kv::Q4_BF16_BLK_BYTES, p_src, kv::Q4_BF16_BLK_BYTES);
                    }
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_raw_in, nvme_pinned_bounce, static_cast<size_t>(cnt) * kv::Q4_BF16_BLK_BYTES, cudaMemcpyHostToDevice, s));
                    kv::qwen4_exp4_encode_batch_sm89(
                        d_raw_in, d_comp_out,
                        is_uva ? ld.d_host_raw_ov_uva : nullptr,
                        is_uva ? ld.d_raw_ov_alloc_ctr : nullptr,
                        is_uva ? ld.raw_ov_cap : 0,
                        nullptr, cnt, s
                    );
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(nvme_pinned_bounce, d_comp_out, static_cast<size_t>(cnt) * kv::Q4_EXP4_BLK_STRIDE, cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    for (int i = 0; i < cnt; ++i) {
                        int32_t gid = page_ids[off + i];
                        if (gid < 0 || gid >= rt.max_kv_pages) continue;
                        uint8_t* dst = ld.h_host_kv + static_cast<size_t>(gid) * kv::Q4_EXP4_BLK_STRIDE;
                        const uint8_t* rec = nvme_pinned_bounce + static_cast<size_t>(i) * kv::Q4_EXP4_BLK_STRIDE;
                        std::memcpy(dst, rec, kv::Q4_EXP4_BLK_STRIDE);
                        if (!is_uva && ld.h_host_raw_ov) {
                            const uint8_t* raw_src = src_base + static_cast<size_t>(off + i) * page_b + static_cast<size_t>(qi) * lay_b;
                            for (int h = 0; h < 2; ++h) {
                                auto* hdr = reinterpret_cast<kv::Exp4GroupHeader*>(dst + static_cast<size_t>(h) * kv::Q4_EXP4_HALF_STRIDE);
                                if (hdr->flag != kv::EXP4_FLAG_COMP) {
                                    uint32_t ov = ld.h_raw_ov_alloc_ctr++;
                                    if (ld.raw_ov_cap > 0) ov %= static_cast<uint32_t>(ld.raw_ov_cap);
                                    hdr->tok_esc_off[0] = static_cast<uint16_t>(ov & 0xFFFFu);
                                    hdr->tok_esc_off[1] = static_cast<uint16_t>((ov >> 16) & 0xFFFFu);
                                    std::memcpy(ld.h_host_raw_ov + static_cast<size_t>(ov) * kv::Q4_BF16_HALF_BYTES,
                                                raw_src + static_cast<size_t>(h) * kv::Q4_BF16_HALF_BYTES,
                                                kv::Q4_BF16_HALF_BYTES);
                                }
                            }
                        }
                    }
                }
            }
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] Qwen4 import_pages_from_host error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::export_state_to_host(
    EngineContext& ctx, int32_t mamba_slot, void* host_dst, uint64_t dst_bytes, uint64_t* out_written
) {
    if (!this->qwen4_rt || !host_dst || !out_written) return MAGNON_ERR_INVALID_ARG;
    auto& rt = *this->qwen4_rt;
    if (mamba_slot < 0 || mamba_slot >= rt.max_mamba_slots) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        uint64_t pb = 0, sb = 0;
        kv_page_export_bytes(ctx, &pb, &sb);
        if (dst_bytes < sb) return MAGNON_ERR_INVALID_ARG;
        if (!nvme_pinned_bounce) {
            MAGNON_CUDA_CHECK(cudaHostAlloc(&nvme_pinned_bounce, NVME_BOUNCE_BYTES, cudaHostAllocDefault));
        }

        cudaStream_t s = ctx.streams.compute_main;
        const bool is_bf16  = (ctx.cfg.kv_dtype == MAGNON_KV_BF16);
        const bool ssm_fp32 = (ctx.cfg.ssm_dtype == MAGNON_SSM_FP32);
        const bool has_suf  = (rt.suffix_ws.hist_buf != nullptr);
        const bool has_df2  = (this->dflash2_rt && this->dflash2_rt->enabled);

        if (!rt.gdn_ws.ssm_fp32 && rt.mamba_active_req_slot[mamba_slot] >= 0) {
            sm89::gdn_replayssm_force_flush_slot_bf16_sm89(
                reinterpret_cast<__nv_bfloat16*>(rt.gdn_ssm_state),
                rt.mamba_active_req_slot[mamba_slot], mamba_slot, rt.gdn_ws, s
            );
        }

        uint8_t* dst = reinterpret_cast<uint8_t*>(host_dst);
        std::memset(dst, 0, 16);
        *reinterpret_cast<int32_t*>(dst) = rt.slot_mrope_delta[mamba_slot];
        size_t h_off = 16;
        size_t p_off = 0;
        auto flush_d2h = [&]() {
            if (p_off == 0) return;
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            std::memcpy(dst + h_off, nvme_pinned_bounce, p_off);
            h_off += p_off;
            p_off = 0;
        };
        auto copy_dev = [&](const void* dev_ptr, size_t nbytes) {
            if (p_off + nbytes > NVME_BOUNCE_BYTES) flush_d2h();
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(nvme_pinned_bounce + p_off, dev_ptr, nbytes, cudaMemcpyDeviceToHost, s));
            p_off += nbytes;
        };
        for_each_mamba_slice(rt, this->dflash2_rt.get(), mamba_slot, ssm_fp32, has_suf, has_df2,
                             [&](void* dp, size_t nb) { copy_dev(dp, nb); });
        if (rt.is_tiered_) {
            for (int qi = 0; qi < qwen4::Qwen4Config::NUM_QSA_LAYERS; ++qi) {
                const auto& ld = rt.tiered_layers_[qi];
                const int64_t t_blk = static_cast<int64_t>(ld.tail_blk_base + mamba_slot);
                if (is_bf16) {
                    copy_dev(ld.kv_k_bf16 + t_blk * 4 * 512, kv::Q4_BF16_HALF_BYTES);
                    copy_dev(ld.kv_v_bf16 + t_blk * 4 * 512, kv::Q4_BF16_HALF_BYTES);
                } else {
                    copy_dev(ld.kv_k_fp4 + t_blk * 1024, 1024);
                    copy_dev(ld.kv_k_sf  + t_blk * 128,  128);
                    copy_dev(ld.kv_v_fp4 + t_blk * 1024, 1024);
                    copy_dev(ld.kv_v_sf  + t_blk * 128,  128);
                }
            }
        }
        flush_d2h();
        *out_written = h_off;
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] Qwen4 export_state_to_host error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus Qwen4RuntimeAdapter::import_state_from_host(
    EngineContext& ctx, int32_t mamba_slot, const void* host_src, uint64_t src_bytes
) {
    if (!this->qwen4_rt || !host_src || src_bytes < 16) return MAGNON_ERR_INVALID_ARG;
    auto& rt = *this->qwen4_rt;
    if (mamba_slot < 0 || mamba_slot >= rt.max_mamba_slots) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
        if (!nvme_pinned_bounce) {
            MAGNON_CUDA_CHECK(cudaHostAlloc(&nvme_pinned_bounce, NVME_BOUNCE_BYTES, cudaHostAllocDefault));
        }

        cudaStream_t s = ctx.streams.compute_main;
        const bool is_bf16  = (ctx.cfg.kv_dtype == MAGNON_KV_BF16);
        const bool ssm_fp32 = (ctx.cfg.ssm_dtype == MAGNON_SSM_FP32);
        const bool has_suf  = (rt.suffix_ws.hist_buf != nullptr);
        const bool has_df2  = (this->dflash2_rt && this->dflash2_rt->enabled);

        const uint8_t* src = reinterpret_cast<const uint8_t*>(host_src);
        rt.slot_mrope_delta[mamba_slot] = *reinterpret_cast<const int32_t*>(src);
        rt.mamba_active_req_slot[mamba_slot] = -1;

        size_t h_off = 16;
        size_t p_off = 0;
        auto flush_h2d = [&]() {
            if (p_off == 0) return;
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            p_off = 0;
        };
        auto copy_to_dev = [&](void* dev_ptr, size_t nbytes) {
            if (p_off + nbytes > NVME_BOUNCE_BYTES) flush_h2d();
            std::memcpy(nvme_pinned_bounce + p_off, src + h_off, nbytes);
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(dev_ptr, nvme_pinned_bounce + p_off, nbytes, cudaMemcpyHostToDevice, s));
            h_off += nbytes;
            p_off += nbytes;
        };
        for_each_mamba_slice(rt, this->dflash2_rt.get(), mamba_slot, ssm_fp32, has_suf, has_df2,
                             [&](void* dp, size_t nb) { copy_to_dev(dp, nb); });
        if (rt.is_tiered_) {
            for (int qi = 0; qi < qwen4::Qwen4Config::NUM_QSA_LAYERS; ++qi) {
                const auto& ld = rt.tiered_layers_[qi];
                const int64_t t_blk = static_cast<int64_t>(ld.tail_blk_base + mamba_slot);
                if (is_bf16) {
                    copy_to_dev(ld.kv_k_bf16 + t_blk * 4 * 512, kv::Q4_BF16_HALF_BYTES);
                    copy_to_dev(ld.kv_v_bf16 + t_blk * 4 * 512, kv::Q4_BF16_HALF_BYTES);
                } else {
                    copy_to_dev(ld.kv_k_fp4 + t_blk * 1024, 1024);
                    copy_to_dev(ld.kv_k_sf  + t_blk * 128,  128);
                    copy_to_dev(ld.kv_v_fp4 + t_blk * 1024, 1024);
                    copy_to_dev(ld.kv_v_sf  + t_blk * 128,  128);
                }
            }
        }
        flush_h2d();
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] Qwen4 import_state_from_host error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}


} // namespace

std::unique_ptr<IModelRuntime> create_qwen4_runtime() {
    return std::make_unique<Qwen4RuntimeAdapter>();
}

} // namespace magnon::runtime
