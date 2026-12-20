// Magnon Engine Core — C ABI Implementation, Static Arenas, Tensor Registry & HAL Dispatch

#include "magnon/c_api.h"
#include "magnon/pack_format.hpp"
#include "magnon/hal/device.hpp"
#include "magnon/hal/arena.hpp"
#include "magnon/hal/kernel_registry.hpp"
#include "magnon/ir/tensor.hpp"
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

using namespace magnon;
using namespace magnon::hal;
using namespace magnon::ir;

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

struct MagnonEngine {
    MagnonEngineConfig cfg{};
    DeviceCaps caps{};
    StreamPool streams{};
    std::unique_ptr<KernelBackend> backend;

    // Zero-fragmentation static weight arenas (1 cudaMalloc each!)
    StaticGpuArena gpu_target_arena;
    StaticGpuArena gpu_dense_tmp_arena;
    StaticGpuArena gpu_draft_arena;
    StaticGpuArena gpu_vision_arena;
    StaticPinnedArena host_ple_arena;

    // Temporary double-buffered GPU scatter bounce (allocated only during streaming safetensors load; 0 steady-state VRAM)
    uint8_t* scatter_bounce[2] = {nullptr, nullptr};
    uint64_t scatter_bounce_bytes = 0;
    sm89::WeightScatterSpan* d_scatter_spans[2] = {nullptr, nullptr};
    sm89::WeightScatterSpan* h_scatter_spans[2] = {nullptr, nullptr};
    uint32_t scatter_spans_cap[2] = {0, 0};

    void release_scatter_buffers() {
        for (int i = 0; i < 2; ++i) {
            if (scatter_bounce[i]) {
                cudaFree(scatter_bounce[i]);
                scatter_bounce[i] = nullptr;
            }
            if (d_scatter_spans[i]) {
                cudaFree(d_scatter_spans[i]);
                d_scatter_spans[i] = nullptr;
            }
            if (h_scatter_spans[i]) {
                cudaFreeHost(h_scatter_spans[i]);
                h_scatter_spans[i] = nullptr;
            }
            scatter_spans_cap[i] = 0;
        }
        scatter_bounce_bytes = 0;
    }

    std::unordered_map<std::string, TensorView> tensors;
    std::unique_ptr<qwen4::Qwen4Runtime> qwen4_rt;
    std::unique_ptr<dflash2::DFlash2Runtime> dflash2_rt;
    std::unique_ptr<vision::VisionRuntime> vision_rt;
    std::vector<float> host_logits_buf;
    PinnedDecodeStaging* h_stage = nullptr;
    HiCacheHostPool hicache{};
    std::unordered_map<uint64_t, DecodeGraphEntry> decode_graphs;
    MagnonEngineStats stats{};
    float    ema_accept_len   = 4.0f;
    uint64_t bypass_probe_ctr = 0;

    std::chrono::steady_clock::time_point load_start;
    bool loaded = false;

    void* resolve_arena_ptr(uint32_t placement, uint64_t offset) const {
        switch (static_cast<MagnonPlacement>(placement)) {
            case MagnonPlacement::GPU_TARGET:     return gpu_target_arena.at(offset);
            case MagnonPlacement::GPU_TARGET_TMP: return gpu_dense_tmp_arena.at(offset);
            case MagnonPlacement::GPU_DRAFT:      return gpu_draft_arena.at(offset);
            case MagnonPlacement::GPU_VISION:     return gpu_vision_arena.at(offset);
            case MagnonPlacement::HOST_PINNED:    return host_ple_arena.host_at(offset);
            default: return nullptr;
        }
    }
};

extern "C" {

MagnonStatus magnon_query_device(int32_t device_id, MagnonDeviceInfo* out_info) {
    if (!out_info) return MAGNON_ERR_INVALID_ARG;
    try {
        DeviceCaps c = DeviceCaps::probe(device_id);
        std::memset(out_info, 0, sizeof(*out_info));
        std::snprintf(out_info->name, sizeof(out_info->name), "%s", c.name.c_str());
        out_info->sm_major = c.sm_major;
        out_info->sm_minor = c.sm_minor;
        out_info->sm_count = c.sm_count;
        out_info->l2_cache_bytes = c.l2_bytes;
        out_info->total_vram_bytes = c.total_vram;
        out_info->free_vram_bytes = c.free_vram;
        out_info->max_smem_per_block_optin = c.max_smem_optin;
        out_info->supports_conditional_graph = c.supports_conditional_graph ? 1 : 0;
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] magnon_query_device error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_create(const MagnonEngineConfig* cfg, MagnonEngine** out_engine) {
    if (!cfg || !out_engine) return MAGNON_ERR_INVALID_ARG;
    try {
        auto eng = std::make_unique<MagnonEngine>();
        eng->cfg = *cfg;
        eng->caps = DeviceCaps::probe(cfg->device_id);
        eng->streams.init();
        eng->backend.reset(create_kernel_backend(eng->caps));
        MAGNON_CUDA_CHECK(cudaHostAlloc(&eng->h_stage, sizeof(PinnedDecodeStaging), cudaHostAllocDefault));
        *out_engine = eng.release();
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] magnon_engine_create error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

void magnon_engine_destroy(MagnonEngine* engine) {
    if (!engine) return;
    cudaSetDevice(engine->cfg.device_id);
    cudaDeviceSynchronize();
    for (auto& kv : engine->decode_graphs) {
        if (kv.second.exec) {
            cudaGraphExecDestroy(kv.second.exec);
            kv.second.exec = nullptr;
        }
    }
    engine->decode_graphs.clear();
    if (engine->h_stage) {
        cudaFreeHost(engine->h_stage);
        engine->h_stage = nullptr;
    }
    engine->release_scatter_buffers();
    engine->hicache.release();
    engine->vision_rt.reset();
    engine->dflash2_rt.reset();
    engine->qwen4_rt.reset();
    engine->gpu_target_arena.release();
    engine->gpu_dense_tmp_arena.release();
    engine->gpu_draft_arena.release();
    engine->gpu_vision_arena.release();
    engine->host_ple_arena.release();
    engine->streams.destroy();
    delete engine;
}

MagnonStatus magnon_alloc_pinned_buffer(size_t bytes, void** out_ptr) {
    if (!out_ptr || bytes == 0) return MAGNON_ERR_INVALID_ARG;
    cudaError_t err = cudaHostAlloc(out_ptr, bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[magnon] cudaHostAlloc(%zu) failed: %s\n", bytes, cudaGetErrorString(err));
        return MAGNON_ERR_OOM;
    }
    return MAGNON_OK;
}

void magnon_free_pinned_buffer(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

MagnonStatus magnon_engine_begin_load(
    MagnonEngine* engine,
    uint64_t gpu_target_bytes,
    uint64_t gpu_draft_bytes,
    uint64_t gpu_vision_bytes,
    uint64_t host_ple_bytes
) {
    if (!engine) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        engine->load_start = std::chrono::steady_clock::now();
        engine->tensors.clear();
        engine->gpu_target_arena.reserve(gpu_target_bytes);
        engine->gpu_draft_arena.reserve(gpu_draft_bytes);
        engine->gpu_vision_arena.reserve(gpu_vision_bytes);
        if (host_ple_bytes > 0) {
            engine->host_ple_arena.reserve_unpinned_thp(host_ple_bytes);
        }
        engine->stats.gpu_weights_bytes =
            engine->gpu_target_arena.capacity() +
            engine->gpu_draft_arena.capacity() +
            engine->gpu_vision_arena.capacity();
        engine->stats.host_ple_bytes = engine->host_ple_arena.capacity();
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] begin_load error: %s\n", e.what());
        return MAGNON_ERR_OOM;
    }
}

MagnonStatus magnon_engine_reserve_tmp_dense(
    MagnonEngine* engine,
    uint64_t gpu_dense_tmp_bytes
) {
    if (!engine) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        engine->gpu_dense_tmp_arena.release();
        if (gpu_dense_tmp_bytes > 0) {
            engine->gpu_dense_tmp_arena.reserve(gpu_dense_tmp_bytes);
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] reserve_tmp_dense error: %s\n", e.what());
        return MAGNON_ERR_OOM;
    }
}

MagnonStatus magnon_engine_upload_blob_async(
    MagnonEngine* engine,
    uint32_t placement,
    uint64_t arena_offset,
    const void* pinned_src,
    uint64_t byte_size,
    int32_t stream_idx
) {
    if (!engine || !pinned_src || byte_size == 0) return MAGNON_ERR_INVALID_ARG;
    try {
        void* dst = engine->resolve_arena_ptr(placement, arena_offset);
        if (!dst) return MAGNON_ERR_INVALID_ARG;
        if (static_cast<MagnonPlacement>(placement) == MagnonPlacement::HOST_PINNED) {
            std::memcpy(dst, pinned_src, byte_size);
        } else {
            int sidx = stream_idx & 1;
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                dst, pinned_src, byte_size, cudaMemcpyHostToDevice, engine->streams.h2d_copy[sidx]
            ));
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] upload_blob_async error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_begin_scatter(
    MagnonEngine* engine,
    uint64_t chunk_bytes
) {
    if (!engine || chunk_bytes == 0) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        engine->release_scatter_buffers();
        for (int i = 0; i < 2; ++i) {
            MAGNON_CUDA_CHECK(cudaMalloc(&engine->scatter_bounce[i], chunk_bytes));
        }
        engine->scatter_bounce_bytes = chunk_bytes;
        return MAGNON_OK;
    } catch (const std::exception& e) {
        engine->release_scatter_buffers();
        std::fprintf(stderr, "[magnon] begin_scatter error: %s\n", e.what());
        return MAGNON_ERR_OOM;
    }
}

MagnonStatus magnon_engine_scatter_chunk_async(
    MagnonEngine* engine,
    const void* host_pinned_src,
    uint64_t chunk_bytes,
    const MagnonScatterSpan* spans,
    uint32_t num_spans,
    int32_t stream_idx
) {
    if (!engine || !host_pinned_src || chunk_bytes == 0 || (!spans && num_spans > 0)) {
        return MAGNON_ERR_INVALID_ARG;
    }
    if (num_spans == 0) return MAGNON_OK;
    static_assert(sizeof(MagnonScatterSpan) == sizeof(sm89::WeightScatterSpan), "ScatterSpan ABI mismatch");
    try {
        int sidx = stream_idx & 1;
        if (!engine->scatter_bounce[sidx] || chunk_bytes > engine->scatter_bounce_bytes) {
            return MAGNON_ERR_INVALID_ARG;
        }
        cudaStream_t st = engine->streams.h2d_copy[sidx];
        if (num_spans > engine->scatter_spans_cap[sidx]) {
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(st));
            if (engine->d_scatter_spans[sidx]) {
                cudaFree(engine->d_scatter_spans[sidx]);
                engine->d_scatter_spans[sidx] = nullptr;
            }
            if (engine->h_scatter_spans[sidx]) {
                cudaFreeHost(engine->h_scatter_spans[sidx]);
                engine->h_scatter_spans[sidx] = nullptr;
            }
            uint32_t new_cap = std::max<uint32_t>(num_spans, 16384u);
            new_cap = (new_cap + 4095u) & ~4095u;
            size_t bytes = static_cast<size_t>(new_cap) * sizeof(sm89::WeightScatterSpan);
            MAGNON_CUDA_CHECK(cudaMalloc(&engine->d_scatter_spans[sidx], bytes));
            MAGNON_CUDA_CHECK(cudaHostAlloc(&engine->h_scatter_spans[sidx], bytes, cudaHostAllocDefault));
            engine->scatter_spans_cap[sidx] = new_cap;
        }
        size_t sp_bytes = static_cast<size_t>(num_spans) * sizeof(sm89::WeightScatterSpan);
        std::memcpy(engine->h_scatter_spans[sidx], spans, sp_bytes);
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            engine->d_scatter_spans[sidx], engine->h_scatter_spans[sidx], sp_bytes,
            cudaMemcpyHostToDevice, st
        ));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            engine->scatter_bounce[sidx], host_pinned_src, chunk_bytes,
            cudaMemcpyHostToDevice, st
        ));
        sm89::weight_scatter_spans_sm89(
            engine->scatter_bounce[sidx],
            reinterpret_cast<uint8_t*>(engine->gpu_target_arena.base()),
            reinterpret_cast<uint8_t*>(engine->gpu_draft_arena.base()),
            reinterpret_cast<uint8_t*>(engine->gpu_vision_arena.base()),
            reinterpret_cast<uint8_t*>(engine->gpu_dense_tmp_arena.base()),
            engine->d_scatter_spans[sidx],
            num_spans,
            st
        );
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] scatter_chunk_async error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_end_scatter(MagnonEngine* engine) {
    if (!engine) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(engine->streams.h2d_copy[0]));
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(engine->streams.h2d_copy[1]));
        engine->release_scatter_buffers();
        return MAGNON_OK;
    } catch (const std::exception& e) {
        engine->release_scatter_buffers();
        std::fprintf(stderr, "[magnon] end_scatter error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_sync_copy_stream(MagnonEngine* engine, int32_t stream_idx) {
    if (!engine) return MAGNON_ERR_INVALID_ARG;
    int sidx = stream_idx & 1;
    cudaError_t err = cudaStreamSynchronize(engine->streams.h2d_copy[sidx]);
    return (err == cudaSuccess) ? MAGNON_OK : MAGNON_ERR_CUDA;
}

MagnonStatus magnon_engine_get_host_ple_ptr(
    MagnonEngine* engine,
    void** out_host_ptr,
    uint64_t* out_capacity_bytes
) {
    if (!engine || !out_host_ptr || !out_capacity_bytes) return MAGNON_ERR_INVALID_ARG;
    *out_host_ptr = engine->host_ple_arena.host_base();
    *out_capacity_bytes = engine->host_ple_arena.capacity();
    return MAGNON_OK;
}

MagnonStatus magnon_engine_register_tensor(
    MagnonEngine* engine,
    const char* name,
    uint32_t dtype,
    uint32_t placement,
    uint32_t ndim,
    const int64_t* shape,
    uint64_t arena_offset,
    uint64_t byte_size
) {
    if (!engine || !name) return MAGNON_ERR_INVALID_ARG;
    try {
        TensorView tv{};
        if (static_cast<MagnonPlacement>(placement) == MagnonPlacement::HOST_PINNED) {
            // Store arena_offset temporarily if not yet pinned; finalize_load() pins & patches dev_ptr!
            tv.ptr = engine->host_ple_arena.capacity() > 0
                         ? (engine->host_ple_arena.is_pinned()
                                ? engine->host_ple_arena.dev_at(arena_offset)
                                : engine->host_ple_arena.host_at(arena_offset))
                         : nullptr;
        } else {
            tv.ptr = engine->resolve_arena_ptr(placement, arena_offset);
        }
        tv.dtype = static_cast<MagnonDType>(dtype);
        tv.placement = static_cast<MagnonPlacement>(placement);
        tv.ndim = ndim;
        for (uint32_t i = 0; i < ndim && i < 4; ++i) {
            tv.shape[i] = shape[i];
        }
        tv.byte_size = byte_size;
        engine->tensors.emplace(name, tv);
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] register_tensor(%s) error: %s\n", name, e.what());
        return MAGNON_ERR_INTERNAL;
    }
}

MagnonStatus magnon_engine_finalize_load(MagnonEngine* engine) {
    if (!engine) return MAGNON_ERR_INVALID_ARG;
    try {
        for (int i = 0; i < StreamPool::NUM_COPY_STREAMS; ++i) {
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(engine->streams.h2d_copy[i]));
        }
        // Release any temporary safetensors scatter bounce buffers before packing / KV sizing!
        engine->release_scatter_buffers();
        // Pin THP host PLE arena into UVA & patch HOST_PINNED tensor device pointers
        if (engine->host_ple_arena.capacity() > 0 && !engine->host_ple_arena.is_pinned()) {
            const auto host_base = reinterpret_cast<uintptr_t>(engine->host_ple_arena.host_base());
            engine->host_ple_arena.pin_uva();
            for (auto& kv : engine->tensors) {
                auto& tv = kv.second;
                if (tv.placement == MagnonPlacement::HOST_PINNED && tv.ptr != nullptr) {
                    uint64_t off = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tv.ptr) - host_base);
                    tv.ptr = engine->host_ple_arena.dev_at(off);
                }
            }
        }
        size_t free_b = 0, total_b = 0;
        MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

        engine->qwen4_rt = std::make_unique<qwen4::Qwen4Runtime>();
        engine->qwen4_rt->bind_weights(engine->tensors);
        engine->qwen4_rt->repack_moe_weights_inplace(engine->streams.compute_main);
        engine->qwen4_rt->pack_fp8_b128_weights(engine->streams.compute_main);
        engine->qwen4_rt->pack_df11_weights(engine->streams.compute_main);
        engine->qwen4_rt->pack_w8a16_weights(engine->streams.compute_main);
        engine->qwen4_rt->pack_fp8_prefill_weights(engine->streams.compute_main);

        // Free redundant temporary raw BF16 dense arena (~2.82 GB) now that DF11 + W8A16 + FP8-PC are packed!
        if (engine->gpu_dense_tmp_arena.capacity() > 0) {
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(engine->streams.compute_main));
            const uint64_t freed_b = engine->gpu_dense_tmp_arena.capacity();
            engine->qwen4_rt->detach_freed_dense_bf16(engine->gpu_dense_tmp_arena.base(), freed_b);
            for (auto& kv : engine->tensors) {
                if (kv.second.placement == MagnonPlacement::GPU_TARGET_TMP) {
                    kv.second.ptr = nullptr;
                }
            }
            engine->gpu_dense_tmp_arena.release();
            std::fprintf(stderr,
                "[magnon] Freed redundant raw BF16 dense weights: +%.2f GB VRAM reclaimed for KV cache\n",
                freed_b / 1e9
            );
        }
        engine->stats.gpu_weights_bytes =
            engine->gpu_target_arena.capacity() +
            engine->gpu_draft_arena.capacity() +
            engine->gpu_vision_arena.capacity() +
            engine->qwen4_rt->df11_arena.capacity() +
            engine->qwen4_rt->w8a16_arena.capacity() +
            engine->qwen4_rt->fp8_b128_arena.capacity() +
            engine->qwen4_rt->fp8_pf_arena.capacity();

        const int max_slots = std::max(1, std::min(engine->cfg.max_running_requests > 0 ? engine->cfg.max_running_requests : 32, 32));
        const bool ssm_fp32 = (engine->cfg.ssm_dtype == MAGNON_SSM_FP32);
        int req_mamba = engine->cfg.max_mamba_cache_size > 0 ? engine->cfg.max_mamba_cache_size : max_slots;
        int resolved_mamba = (max_slots <= 4 && ssm_fp32)
                                 ? std::max(max_slots, std::min(req_mamba, 4))
                                 : std::max(max_slots, std::min(req_mamba, ssm_fp32 ? 48 : 96));

        if (engine->cfg.enable_dflash2 != 0) {
            engine->dflash2_rt = std::make_unique<dflash2::DFlash2Runtime>();
            if (engine->dflash2_rt->try_bind_weights(engine->tensors)) {
                int max_chunk = engine->cfg.chunked_prefill_size > 0 ? engine->cfg.chunked_prefill_size : 8192;
                // +1 dummy slot matching Qwen4Runtime's bucket-padded CUDA graph dummy slot!
                engine->dflash2_rt->allocate_pools(max_slots + 1, resolved_mamba + 1, max_chunk, engine->streams.compute_main);
                engine->stats.max_draft_kv_tokens =
                    static_cast<int64_t>(resolved_mamba) * dflash2::DFlash2Config::SWA_WINDOW;
            } else {
                std::fprintf(stderr, "[magnon] Warning: enable_dflash2=1 but draft.* weights not found; disabling DFlash2.\n");
                engine->dflash2_rt.reset();
                engine->cfg.enable_dflash2 = 0;
            }
        }

        if (engine->cfg.enable_vision != 0) {
            engine->vision_rt = std::make_unique<vision::VisionRuntime>();
            if (!engine->vision_rt->try_bind_weights(engine->tensors)) {
                engine->vision_rt.reset();
            }
        }

        MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        engine->qwen4_rt->allocate_pools(engine->cfg, free_b, resolved_mamba);
        engine->host_logits_buf.resize(qwen4::Qwen4Config::VOCAB_SIZE);

        MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        engine->stats.gpu_kv_bytes    = engine->qwen4_rt->kv_arena.capacity();
        engine->stats.gpu_state_bytes = engine->qwen4_rt->state_arena.capacity();
        // Reserve the last 2 KV pages (8 tokens) exclusively for the bucket-padding dummy slot!
        engine->stats.max_kv_tokens   = std::max(0, (engine->qwen4_rt->max_kv_pages - 2) * 4);
        engine->stats.gpu_free_bytes  = free_b;
        auto now = std::chrono::steady_clock::now();
        engine->stats.weight_load_ms =
            std::chrono::duration<double, std::milli>(now - engine->load_start).count();
        engine->loaded = true;
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] finalize_load error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_warmup_graphs(MagnonEngine* engine) {
    if (!engine || !engine->loaded || !engine->qwen4_rt) return MAGNON_ERR_INVALID_ARG;
    if (std::getenv("MAGNON_NO_WARMUP_GRAPHS") != nullptr && std::atoi(std::getenv("MAGNON_NO_WARMUP_GRAPHS")) != 0) {
        return MAGNON_OK;
    }
    if (!engine->caps.supports_conditional_graph || std::getenv("MAGNON_NO_CUDA_GRAPH") != nullptr) {
        return MAGNON_OK;
    }
    auto& rt = *engine->qwen4_rt;
    if (rt.dummy_req_slot < 0 || rt.dummy_mamba_slot < 0 || rt.max_kv_pages < 4) {
        return MAGNON_OK;
    }
    try {
        auto t0 = std::chrono::steady_clock::now();
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        cudaStream_t s = engine->streams.compute_main;

        const auto saved_stats = engine->stats;
        const float saved_ema  = engine->ema_accept_len;
        const uint64_t saved_ctr = engine->bypass_probe_ctr;
        const int saved_bypass = engine->cfg.enable_auto_bypass;
        engine->cfg.enable_auto_bypass = 0; // Always warm W=8 graphs, never auto-bypass during warmup!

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
                MagnonStatus st = magnon_engine_decode_step(engine, reqs, bk, outs);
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
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

        engine->cfg.enable_auto_bypass = saved_bypass;
        engine->stats = saved_stats;
        engine->ema_accept_len = saved_ema;
        engine->bypass_probe_ctr = saved_ctr;

        size_t free_after_graph = 0, total_after_graph = 0;
        if (cudaMemGetInfo(&free_after_graph, &total_after_graph) == cudaSuccess) {
            engine->stats.gpu_free_bytes = free_after_graph;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[magnon] Pre-captured %zu core bucketed CUDA Graphs in %.1f ms (free_vram=%.1f MiB)\n",
                     engine->decode_graphs.size(), ms, free_after_graph / (1024.0 * 1024.0));
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] warmup_graphs error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_get_stats(MagnonEngine* engine, MagnonEngineStats* out_stats) {
    if (!engine || !out_stats) return MAGNON_ERR_INVALID_ARG;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        engine->stats.gpu_free_bytes = free_b;
    }
    *out_stats = engine->stats;
    return MAGNON_OK;
}

MagnonStatus magnon_engine_encode_vision(
    MagnonEngine* engine,
    const uint16_t* host_patches_bf16,
    int32_t num_patches,
    int32_t grid_t,
    int32_t grid_h,
    int32_t grid_w,
    uint16_t* out_embeds_bf16,
    int32_t* out_num_tokens
) {
    if (!engine || !engine->loaded || !engine->vision_rt || !engine->vision_rt->enabled || !host_patches_bf16) {
        return MAGNON_ERR_UNSUPPORTED;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        engine->vision_rt->encode_image(
            host_patches_bf16, num_patches, grid_t, grid_h, grid_w,
            *engine->backend, engine->streams, engine->streams.compute_main,
            out_embeds_bf16, out_num_tokens
        );
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] encode_vision error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

namespace {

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

} // namespace

MagnonStatus magnon_engine_prefill(
    MagnonEngine* engine,
    const MagnonPrefillReq* reqs,
    int32_t num_reqs,
    MagnonStepResult* out_results
) {
    if (!engine || !engine->loaded || !engine->qwen4_rt || !reqs || num_reqs <= 0 || !out_results) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        auto& rt = *engine->qwen4_rt;
        cudaStream_t s = engine->streams.compute_main;
        const bool use_df2 = (engine->dflash2_rt && engine->dflash2_rt->enabled);
        const bool use_suf = (rt.suffix_ws.hist_buf != nullptr && engine->cfg.enable_suffix_draft != 0);
        const bool ssm_fp32 = (rt.cfg.ssm_dtype == MAGNON_SSM_FP32);

        // Fast Single-Pass Ragged Batched Short Prefill (B=2..32, variable L_b<=512, sum(L_b)<=2048, max_end<=2048!)
        // Runs ALL B variable-length short prompts in ONE GPU forward pass (~25ms vs ~180ms binary-chunked!).
        bool can_ragged_short = (num_reqs >= 2 && num_reqs <= rt.user_max_slots &&
                                 std::getenv("MAGNON_NO_RAGGED_PREFILL") == nullptr);
        int ragged_total_m = 0;
        int ragged_max_end = 0;
        if (can_ragged_short) {
            for (int r = 0; r < num_reqs; ++r) {
                const auto& req = reqs[r];
                if (req.num_new_tokens < 1 || req.num_new_tokens > 512 ||
                    req.is_final_chunk == 0 ||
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
                    rt.sync_page_table_for_req(rslot, req.kv_page_indices, num_pages, /*force_full=*/(req.cached_prefix_len == 0), s);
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
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.d_batch_samp_cfg,    h_scfg,        B * sizeof(sm89::GpuSamplingConfig), cudaMemcpyHostToDevice, s));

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
                /*capture_dflash_aux=*/use_df2,
                *engine->backend, engine->streams, s, pf_w4_k
            );

            if (use_df2) {
                engine->dflash2_rt->append_context_ragged(
                    rt.dflash_aux, B, ragged_total_m,
                    rt.d_batch_mamba_slots, rt.d_batch_past_lens,
                    rt.d_ragged_tok_req, rt.d_ragged_tok_pos,
                    engine->streams, s
                );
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
                    rt.sync_page_table_for_req(rslot, req.kv_page_indices, num_pages, /*force_full=*/(req.cached_prefix_len == 0), s);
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
                *engine->backend, engine->streams, s,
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
                engine->dflash2_rt->append_context_batch(
                    rt.dflash_aux, B, W,
                    rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_accept_lens,
                    engine->streams, s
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
                    *engine->backend,
                    engine->streams,
                    is_last,
                    need_cpu_f64_lp ? engine->host_logits_buf.data() : nullptr,
                    (is_last && !need_cpu_f64_lp && !use_gpu_sample) ? &argmax_id : nullptr,
                    /*capture_dflash_aux=*/need_df2_chunk,
                    pos3d_ptr,
                    vis_ptr,
                    chunk_vis,
                    /*keep_logits_on_device=*/use_gpu_sample
                );
                if (need_df2_chunk) {
                    engine->dflash2_rt->append_context_single(
                        rt.dflash_aux,
                        cur,
                        req.cached_prefix_len + offset,
                        mslot,
                        engine->streams,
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
                            engine->host_logits_buf.data(), qwen4::Qwen4Config::VOCAB_SIZE, req.sampling, res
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

MagnonStatus magnon_engine_decode_step(
    MagnonEngine* engine,
    const MagnonDecodeReq* reqs,
    int32_t num_reqs,
    MagnonStepResult* out_results
) {
    if (!engine || !engine->loaded || !engine->qwen4_rt || !reqs || num_reqs <= 0 || !out_results) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        auto& rt = *engine->qwen4_rt;
        cudaStream_t s = engine->streams.compute_main;
        const int B = num_reqs;
        if (B > rt.user_max_slots) return MAGNON_ERR_INVALID_ARG;

        const bool use_df2 = (engine->dflash2_rt && engine->dflash2_rt->enabled);
        const bool use_suf = (rt.suffix_ws.hist_buf != nullptr && engine->cfg.enable_suffix_draft != 0);
        auto& stg = *engine->h_stage;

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
        if (W == 8 && engine->cfg.enable_auto_bypass != 0 && B >= engine->cfg.auto_bypass_min_bs) {
            if (engine->ema_accept_len < 1.85f && ((engine->bypass_probe_ctr++ & 31ULL) != 0ULL)) {
                W = 1;
                used_bypass = true;
                engine->stats.total_bypass_steps += 1;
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
            auto& df = *engine->dflash2_rt;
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
        const int min_m = engine->cfg.suffix_min_match > 0 ? engine->cfg.suffix_min_match : 6;
        static const bool no_tree_verify =
            (std::getenv("MAGNON_NO_TREE_VERIFY") != nullptr && std::atoi(std::getenv("MAGNON_NO_TREE_VERIFY")) != 0);
        const bool use_tree = (!no_tree_verify && B_pad == 1 && W == 8 && all_fast_greedy && use_df2 && !rt.gdn_ws.ssm_fp32);
        const sm89::TreeVerifyState* tree_ptr = use_tree ? rt.d_tree_state : nullptr;
        const int32_t* verify_toks_dev = (W == 8) ? engine->dflash2_rt->draft_tokens : rt.d_batch_anchor_ids;
        const int32_t* cand_ids_dev    = (W == 8) ? engine->dflash2_rt->cand_ids     : nullptr;
        const float*   q_rows_dev      = (W == 8) ? engine->dflash2_rt->draft_q_rows : nullptr;
        const int32_t* active_b_dev    = (B_pad > 1) ? rt.d_batch_active_b : nullptr;

        auto enqueue_target_verify_commit = [&](int qsa_len_cap) {
            rt.forward_batched_decode_verify(
                verify_toks_dev, B_pad, W, qsa_len_cap, any_paged,
                /*save_inter_for_commit=*/(W > 1),
                /*capture_dflash_aux=*/use_df2,
                *engine->backend, engine->streams, s,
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
                engine->dflash2_rt->append_context_batch(
                    rt.dflash_aux, B_pad, W,
                    rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_accept_lens,
                    engine->streams, s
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

        const bool enable_graph = engine->caps.supports_conditional_graph && (std::getenv("MAGNON_NO_CUDA_GRAPH") == nullptr);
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

        auto& g_entry = engine->decode_graphs[gkey];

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
                        engine->dflash2_rt->draft_tokens, engine->dflash2_rt->cand_ids, engine->dflash2_rt->draft_q_rows,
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
                    engine->dflash2_rt->propose_batch_from_dev(
                        B_pad, rt.w.embed_tokens.as<__nv_bfloat16>(), rt.w.lm_head,
                        *engine->backend, engine->streams, s,
                        allow_w4 ? &rt.w4_lm_idx : nullptr,
                        allow_w4 ? &rt.w4_lm_ws  : nullptr
                    );
                    sm89::suffix_search_apply_sm89(
                        rt.suffix_ws, rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_anchor_ids,
                        engine->dflash2_rt->draft_tokens, engine->dflash2_rt->cand_ids, engine->dflash2_rt->draft_q_rows,
                        B_pad, min_m, 64, 8, /*apply_override=*/true, s, active_b_dev
                    );
                    if (use_tree) {
                        sm89::tree_select_w8_sm89(
                            rt.d_batch_anchor_ids, engine->dflash2_rt->cand_ids, engine->dflash2_rt->sel_scores,
                            rt.suffix_ws.best_keys, engine->dflash2_rt->draft_tokens,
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
                        engine->dflash2_rt->propose_batch_from_dev(
                            B_pad, rt.w.embed_tokens.as<__nv_bfloat16>(), rt.w.lm_head,
                            *engine->backend, engine->streams, s,
                            allow_w4 ? &rt.w4_lm_idx : nullptr,
                            allow_w4 ? &rt.w4_lm_ws  : nullptr
                        );
                        if (use_tree) {
                            sm89::tree_select_w8_sm89(
                                rt.d_batch_anchor_ids, engine->dflash2_rt->cand_ids, engine->dflash2_rt->sel_scores,
                                nullptr, engine->dflash2_rt->draft_tokens,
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
                engine->stats.total_suffix_skips += 1;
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
                        engine->dflash2_rt->draft_tokens, engine->dflash2_rt->cand_ids, engine->dflash2_rt->draft_q_rows,
                        B_pad, min_m, 64, 8, /*apply_override=*/true, s, active_b_dev
                    );
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(rt.h_suffix_all_skip, rt.suffix_ws.all_skip_flag, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                    skip_dflash = (*rt.h_suffix_all_skip != 0);
                }
                if (skip_dflash) {
                    used_suffix_skip = true;
                    engine->stats.total_suffix_skips += 1;
                } else if (use_df2) {
                    engine->dflash2_rt->propose_batch_from_dev(
                        B_pad, rt.w.embed_tokens.as<__nv_bfloat16>(), rt.w.lm_head,
                        *engine->backend, engine->streams, s,
                        allow_w4 ? &rt.w4_lm_idx : nullptr,
                        allow_w4 ? &rt.w4_lm_ws  : nullptr
                    );
                    if (use_suf) {
                        sm89::suffix_search_apply_sm89(
                            rt.suffix_ws, rt.d_batch_mamba_slots, rt.d_batch_past_lens, rt.d_batch_anchor_ids,
                            engine->dflash2_rt->draft_tokens, engine->dflash2_rt->cand_ids, engine->dflash2_rt->draft_q_rows,
                            B_pad, min_m, 64, 8, /*apply_override=*/true, s, active_b_dev
                        );
                    }
                    if (use_tree) {
                        sm89::tree_select_w8_sm89(
                            rt.d_batch_anchor_ids, engine->dflash2_rt->cand_ids, engine->dflash2_rt->sel_scores,
                            use_suf ? rt.suffix_ws.best_keys : nullptr, engine->dflash2_rt->draft_tokens,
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
            engine->stats.total_verify_steps += static_cast<uint64_t>(B);
            engine->stats.total_accepted_tokens += static_cast<uint64_t>(total_acc_step);
            float mean_acc = static_cast<float>(total_acc_step) / static_cast<float>(B);
            engine->ema_accept_len = 0.85f * engine->ema_accept_len + 0.15f * mean_acc;
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] decode_step error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_eval_last_logits(
    MagnonEngine* engine,
    const int32_t* token_ids,
    int32_t num_tokens,
    float* out_logits_f32,
    int32_t vocab_size
) {
    if (!engine || !engine->loaded || !engine->qwen4_rt || !token_ids || num_tokens <= 0 || !out_logits_f32) {
        return MAGNON_ERR_INVALID_ARG;
    }
    if (vocab_size != qwen4::Qwen4Config::VOCAB_SIZE) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        engine->qwen4_rt->reset_slot(0, engine->streams.compute_main);
        int offset = 0;
        int chunk_max = engine->qwen4_rt->max_chunk_tokens;
        while (offset < num_tokens) {
            int cur = std::min(chunk_max, num_tokens - offset);
            bool is_last = (offset + cur == num_tokens);
            engine->qwen4_rt->forward_single_seq(
                token_ids + offset, cur, offset, 0, 0, false,
                *engine->backend, engine->streams,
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

MagnonStatus magnon_engine_clone_mamba_state(MagnonEngine* engine, int32_t src_slot, int32_t dst_slot) {
    if (!engine || !engine->loaded || !engine->qwen4_rt) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        cudaStream_t s = engine->streams.compute_main;
        engine->qwen4_rt->clone_mamba_state(src_slot, dst_slot, s);
        if (engine->dflash2_rt && engine->dflash2_rt->enabled) {
            engine->dflash2_rt->clone_slot(src_slot, dst_slot, s);
        }
        // Async on FIFO compute_main stream (no host sync stall!)
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] clone_mamba_state error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_reset_req_slot(MagnonEngine* engine, int32_t req_slot) {
    if (!engine || !engine->qwen4_rt) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        engine->qwen4_rt->reset_slot(req_slot, engine->streams.compute_main);
        // Async 1-launch kernel on FIFO compute_main stream (eliminates 32x host sync stalls!)
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] reset_req_slot error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

void magnon_free_host_blob(void* ptr) {
    std::free(ptr);
}

} // extern "C"

// ============================================================================
// L2 Host RAM HiCache (Zero Extra GPU VRAM: phase_slab bounce + pinned DMA)
// ============================================================================
namespace {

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

} // namespace

extern "C" {

MagnonStatus magnon_engine_hicache_init(
    MagnonEngine* engine,
    uint64_t host_budget_bytes,
    int32_t* out_l2_kv_pages,
    int32_t* out_l2_mamba_slots
) {
    if (!engine || !engine->loaded || !engine->qwen4_rt || !out_l2_kv_pages || !out_l2_mamba_slots) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        engine->release_scatter_buffers();
    engine->hicache.release();
        *out_l2_kv_pages = 0;
        *out_l2_mamba_slots = 0;
        if (host_budget_bytes < 128ULL * 1024 * 1024) {
            return MAGNON_OK;
        }

        auto& rt = *engine->qwen4_rt;
        auto& hc = engine->hicache;
        hc.is_bf16_kv  = (engine->cfg.kv_dtype == MAGNON_KV_BF16);
        hc.ssm_fp32    = (engine->cfg.ssm_dtype == MAGNON_SSM_FP32);
        hc.has_suffix  = (rt.suffix_ws.hist_buf != nullptr);
        hc.has_dflash2 = (engine->dflash2_rt && engine->dflash2_rt->enabled);
        hc.page_bytes  = hc.is_bf16_kv ? sm89::HICACHE_BF16_PAGE_BYTES : sm89::HICACHE_FP4_PAGE_BYTES;

        size_t mbytes = 0;
        for_each_mamba_slice(rt, engine->dflash2_rt.get(), 0, hc.ssm_fp32, hc.has_suffix, hc.has_dflash2,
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

MagnonStatus magnon_engine_hicache_offload_pages(
    MagnonEngine* engine,
    const int32_t* gpu_page_ids,
    const int32_t* l2_page_ids,
    int32_t num_pages
) {
    if (!engine || !engine->qwen4_rt || !engine->hicache.enabled) return MAGNON_ERR_INVALID_ARG;
    if (num_pages <= 0) return MAGNON_OK;
    if (!gpu_page_ids || !l2_page_ids) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        auto& rt = *engine->qwen4_rt;
        auto& hc = engine->hicache;
        cudaStream_t s = engine->streams.compute_main;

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

MagnonStatus magnon_engine_hicache_load_pages(
    MagnonEngine* engine,
    const int32_t* l2_page_ids,
    const int32_t* gpu_page_ids,
    int32_t num_pages
) {
    if (!engine || !engine->qwen4_rt || !engine->hicache.enabled) return MAGNON_ERR_INVALID_ARG;
    if (num_pages <= 0) return MAGNON_OK;
    if (!l2_page_ids || !gpu_page_ids) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        auto& rt = *engine->qwen4_rt;
        auto& hc = engine->hicache;
        cudaStream_t s = engine->streams.compute_main;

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

MagnonStatus magnon_engine_hicache_offload_mamba(
    MagnonEngine* engine,
    int32_t gpu_mamba_slot,
    int32_t l2_mamba_slot
) {
    if (!engine || !engine->qwen4_rt || !engine->hicache.enabled) return MAGNON_ERR_INVALID_ARG;
    auto& rt = *engine->qwen4_rt;
    auto& hc = engine->hicache;
    if (gpu_mamba_slot < 0 || gpu_mamba_slot >= rt.max_mamba_slots ||
        l2_mamba_slot < 0 || l2_mamba_slot >= hc.l2_mamba_slots || !hc.l2_mamba_base) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        cudaStream_t s = engine->streams.compute_main;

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
            rt, engine->dflash2_rt.get(), gpu_mamba_slot,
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

MagnonStatus magnon_engine_hicache_load_mamba(
    MagnonEngine* engine,
    int32_t l2_mamba_slot,
    int32_t gpu_mamba_slot
) {
    if (!engine || !engine->qwen4_rt || !engine->hicache.enabled) return MAGNON_ERR_INVALID_ARG;
    auto& rt = *engine->qwen4_rt;
    auto& hc = engine->hicache;
    if (gpu_mamba_slot < 0 || gpu_mamba_slot >= rt.max_mamba_slots ||
        l2_mamba_slot < 0 || l2_mamba_slot >= hc.l2_mamba_slots || !hc.l2_mamba_base) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->cfg.device_id));
        cudaStream_t s = engine->streams.compute_main;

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
            rt, engine->dflash2_rt.get(), gpu_mamba_slot,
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

} // extern "C"
