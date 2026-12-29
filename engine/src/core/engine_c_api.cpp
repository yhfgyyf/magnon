// Magnon Engine Core — Model-Agnostic C ABI Facade, Static Arenas, Scatter DMA & Model Registry
// All model-specific execution lives behind magnon::runtime::IModelRuntime.

#include "magnon/c_api.h"
#include "magnon/pack_format.hpp"
#include "magnon/runtime/model_runtime.hpp"
#include "magnon/kernels/hicache_sm89.hpp"
#include "magnon/kernels/muse_sm120.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

using namespace magnon;
using namespace magnon::hal;
using namespace magnon::ir;
using namespace magnon::runtime;

struct MagnonEngine {
    EngineContext ctx{};
    std::unique_ptr<IModelRuntime> runtime;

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

    void* resolve_arena_ptr(uint32_t placement, uint64_t offset) const {
        switch (static_cast<MagnonPlacement>(placement)) {
            case MagnonPlacement::GPU_TARGET:     return ctx.gpu_target_arena.at(offset);
            case MagnonPlacement::GPU_TARGET_TMP: return ctx.gpu_dense_tmp_arena.at(offset);
            case MagnonPlacement::GPU_DRAFT:      return ctx.gpu_draft_arena.at(offset);
            case MagnonPlacement::GPU_VISION:     return ctx.gpu_vision_arena.at(offset);
            case MagnonPlacement::HOST_PINNED:    return ctx.host_ple_arena.host_at(offset);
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
        eng->ctx.cfg = *cfg;
        eng->ctx.caps = DeviceCaps::probe(cfg->device_id);
        eng->ctx.streams.init();
        eng->ctx.backend.reset(create_kernel_backend(eng->ctx.caps));
        std::fprintf(stderr, "[magnon] Initialized HAL backend: %s (SM %d.%d, %d SMs, %.2f GB VRAM)\n",
                     eng->ctx.backend->name(), eng->ctx.caps.sm_major, eng->ctx.caps.sm_minor,
                     eng->ctx.caps.sm_count, eng->ctx.caps.total_vram / 1e9);
        *out_engine = eng.release();
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] magnon_engine_create error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

void magnon_engine_destroy(MagnonEngine* engine) {
    if (!engine) return;
    cudaSetDevice(engine->ctx.cfg.device_id);
    cudaDeviceSynchronize();
    engine->release_scatter_buffers();
    if (engine->runtime) {
        engine->runtime->shutdown(engine->ctx);
        engine->runtime.reset();
    }
    engine->ctx.gpu_target_arena.release();
    engine->ctx.gpu_dense_tmp_arena.release();
    engine->ctx.gpu_draft_arena.release();
    engine->ctx.gpu_vision_arena.release();
    engine->ctx.host_ple_arena.release();
    engine->ctx.streams.destroy();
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

void magnon_free_host_blob(void* ptr) {
    std::free(ptr);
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
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->ctx.cfg.device_id));
        engine->ctx.load_start = std::chrono::steady_clock::now();
        engine->ctx.tensors.clear();
        engine->ctx.gpu_target_arena.reserve(gpu_target_bytes);
        engine->ctx.gpu_draft_arena.reserve(gpu_draft_bytes);
        engine->ctx.gpu_vision_arena.reserve(gpu_vision_bytes);
        if (host_ple_bytes > 0) {
            engine->ctx.host_ple_arena.reserve_unpinned_thp(host_ple_bytes);
        }
        engine->ctx.stats.gpu_weights_bytes =
            engine->ctx.gpu_target_arena.capacity() +
            engine->ctx.gpu_draft_arena.capacity() +
            engine->ctx.gpu_vision_arena.capacity();
        engine->ctx.stats.host_ple_bytes = engine->ctx.host_ple_arena.capacity();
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
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->ctx.cfg.device_id));
        engine->ctx.gpu_dense_tmp_arena.release();
        if (gpu_dense_tmp_bytes > 0) {
            engine->ctx.gpu_dense_tmp_arena.reserve(gpu_dense_tmp_bytes);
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
                dst, pinned_src, byte_size, cudaMemcpyHostToDevice, engine->ctx.streams.h2d_copy[sidx]
            ));
        }
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] upload_blob_async error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_begin_scatter(MagnonEngine* engine, uint64_t chunk_bytes) {
    if (!engine || chunk_bytes == 0) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->ctx.cfg.device_id));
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
        cudaStream_t st = engine->ctx.streams.h2d_copy[sidx];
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
            reinterpret_cast<uint8_t*>(engine->ctx.gpu_target_arena.base()),
            reinterpret_cast<uint8_t*>(engine->ctx.gpu_draft_arena.base()),
            reinterpret_cast<uint8_t*>(engine->ctx.gpu_vision_arena.base()),
            reinterpret_cast<uint8_t*>(engine->ctx.gpu_dense_tmp_arena.base()),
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
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->ctx.cfg.device_id));
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(engine->ctx.streams.h2d_copy[0]));
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(engine->ctx.streams.h2d_copy[1]));
        engine->release_scatter_buffers();
        return MAGNON_OK;
    } catch (const std::exception& e) {
        engine->release_scatter_buffers();
        std::fprintf(stderr, "[magnon] end_scatter error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_upload_bf16_as_mxfp8_async(
    MagnonEngine* engine,
    uint32_t dst_placement,
    uint64_t dst_qdata_off,
    uint64_t dst_scale_off,
    const void* host_pinned_bf16,
    int64_t rows,
    int64_t cols,
    int32_t stream_idx
) {
    if (!engine || !host_pinned_bf16 || rows <= 0 || cols <= 0) return MAGNON_ERR_INVALID_ARG;
    if ((rows & 127) != 0 || (cols & 127) != 0) {
        std::fprintf(stderr, "[magnon] upload_bf16_as_mxfp8 requires rows%%128==0 & cols%%128==0, got [%lld, %lld]\n",
                     (long long)rows, (long long)cols);
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        int sidx = stream_idx & 1;
        uint64_t bf16_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 2ull;
        if (!engine->scatter_bounce[sidx] || bf16_bytes > engine->scatter_bounce_bytes) {
            std::fprintf(stderr, "[magnon] upload_bf16_as_mxfp8 bounce too small (%llu > %llu)\n",
                         (unsigned long long)bf16_bytes, (unsigned long long)engine->scatter_bounce_bytes);
            return MAGNON_ERR_INVALID_ARG;
        }
        uint8_t* dst_q = reinterpret_cast<uint8_t*>(engine->resolve_arena_ptr(dst_placement, dst_qdata_off));
        uint8_t* dst_s = reinterpret_cast<uint8_t*>(engine->resolve_arena_ptr(dst_placement, dst_scale_off));
        if (!dst_q || !dst_s) return MAGNON_ERR_INVALID_ARG;
        cudaStream_t st = engine->ctx.streams.h2d_copy[sidx];
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            engine->scatter_bounce[sidx], host_pinned_bf16, bf16_bytes, cudaMemcpyHostToDevice, st
        ));
        sm120::quantize_bf16_to_mxfp8_sm120(
            reinterpret_cast<const __nv_bfloat16*>(engine->scatter_bounce[sidx]),
            dst_q,
            dst_s,
            rows,
            cols,
            st
        );
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] upload_bf16_as_mxfp8_async error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_swizzle_ue8m0_inplace_async(
    MagnonEngine* engine,
    uint32_t dst_placement,
    uint64_t dst_scale_off,
    int64_t rows,
    int64_t cols,
    int32_t stream_idx
) {
    if (!engine || rows <= 0 || cols <= 0) return MAGNON_ERR_INVALID_ARG;
    if ((rows & 127) != 0 || (cols & 127) != 0) {
        std::fprintf(stderr, "[magnon] swizzle_ue8m0 requires rows%%128==0 & cols%%128==0, got [%lld, %lld]\n",
                     (long long)rows, (long long)cols);
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        int sidx = stream_idx & 1;
        uint64_t s_bytes = static_cast<uint64_t>(rows) * (static_cast<uint64_t>(cols) >> 5);
        if (!engine->scatter_bounce[sidx] || s_bytes > engine->scatter_bounce_bytes) {
            std::fprintf(stderr, "[magnon] swizzle_ue8m0 bounce too small (%llu > %llu)\n",
                         (unsigned long long)s_bytes, (unsigned long long)engine->scatter_bounce_bytes);
            return MAGNON_ERR_INVALID_ARG;
        }
        uint8_t* dst_s = reinterpret_cast<uint8_t*>(engine->resolve_arena_ptr(dst_placement, dst_scale_off));
        if (!dst_s) return MAGNON_ERR_INVALID_ARG;
        cudaStream_t st = engine->ctx.streams.h2d_copy[sidx];
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            engine->scatter_bounce[sidx], dst_s, s_bytes, cudaMemcpyDeviceToDevice, st
        ));
        sm120::swizzle_ue8m0_linear_to_128x4_sm120(
            reinterpret_cast<const uint8_t*>(engine->scatter_bounce[sidx]),
            dst_s,
            rows,
            cols,
            st
        );
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] swizzle_ue8m0_inplace_async error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_quantize_bf16_to_mxfp8_linear(
    int32_t device_id,
    const void* host_bf16,
    void* host_out_fp8,
    void* host_out_ue8m0_lin,
    int64_t rows,
    int64_t cols
) {
    if (!host_bf16 || !host_out_fp8 || !host_out_ue8m0_lin || rows <= 0 || cols <= 0 || (cols & 31) != 0) {
        return MAGNON_ERR_INVALID_ARG;
    }
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(device_id));
        // Reuse persistent small GPU buffers across calls during export (max 64 MiB stripe)
        static uint8_t* d_in   = nullptr;
        static uint8_t* d_q    = nullptr;
        static uint8_t* d_sf   = nullptr;
        static size_t   d_cap  = 0;
        constexpr size_t STRIPE_MAX = 64ull * 1024ull * 1024ull;
        const size_t row_bf16 = static_cast<size_t>(cols) * 2ull;
        const int64_t max_rows = std::max<int64_t>(1, static_cast<int64_t>(STRIPE_MAX / row_bf16));
        const size_t need_in = static_cast<size_t>(std::min(rows, max_rows)) * row_bf16;
        if (need_in > d_cap) {
            if (d_in) { cudaFree(d_in); cudaFree(d_q); cudaFree(d_sf); }
            d_cap = std::max(need_in, STRIPE_MAX);
            MAGNON_CUDA_CHECK(cudaMalloc(&d_in, d_cap));
            MAGNON_CUDA_CHECK(cudaMalloc(&d_q,  d_cap / 2));
            MAGNON_CUDA_CHECK(cudaMalloc(&d_sf, d_cap / 64 + 4096));
        }
        const uint8_t* src_b = reinterpret_cast<const uint8_t*>(host_bf16);
        uint8_t* dst_q = reinterpret_cast<uint8_t*>(host_out_fp8);
        uint8_t* dst_s = reinterpret_cast<uint8_t*>(host_out_ue8m0_lin);
        int64_t done = 0;
        while (done < rows) {
            int64_t r = std::min(rows - done, max_rows);
            size_t b_in = static_cast<size_t>(r) * static_cast<size_t>(cols) * 2ull;
            size_t b_q  = static_cast<size_t>(r) * static_cast<size_t>(cols);
            size_t b_s  = static_cast<size_t>(r) * (static_cast<size_t>(cols) >> 5);
            MAGNON_CUDA_CHECK(cudaMemcpy(d_in, src_b + static_cast<size_t>(done) * row_bf16, b_in, cudaMemcpyHostToDevice));
            sm120::quantize_bf16_to_mxfp8_linear_sm120(
                reinterpret_cast<const __nv_bfloat16*>(d_in), d_q, d_sf, r, cols, nullptr
            );
            MAGNON_CUDA_CHECK(cudaMemcpy(dst_q + static_cast<size_t>(done) * static_cast<size_t>(cols), d_q, b_q, cudaMemcpyDeviceToHost));
            MAGNON_CUDA_CHECK(cudaMemcpy(dst_s + static_cast<size_t>(done) * (static_cast<size_t>(cols) >> 5), d_sf, b_s, cudaMemcpyDeviceToHost));
            done += r;
        }
        MAGNON_CUDA_CHECK(cudaDeviceSynchronize());
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] quantize_bf16_to_mxfp8_linear error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_sync_copy_stream(MagnonEngine* engine, int32_t stream_idx) {
    if (!engine) return MAGNON_ERR_INVALID_ARG;
    int sidx = stream_idx & 1;
    cudaError_t err = cudaStreamSynchronize(engine->ctx.streams.h2d_copy[sidx]);
    return (err == cudaSuccess) ? MAGNON_OK : MAGNON_ERR_CUDA;
}

MagnonStatus magnon_engine_get_host_ple_ptr(
    MagnonEngine* engine,
    void** out_host_ptr,
    uint64_t* out_capacity_bytes
) {
    if (!engine || !out_host_ptr || !out_capacity_bytes) return MAGNON_ERR_INVALID_ARG;
    *out_host_ptr = engine->ctx.host_ple_arena.host_base();
    *out_capacity_bytes = engine->ctx.host_ple_arena.capacity();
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
            tv.ptr = engine->ctx.host_ple_arena.capacity() > 0
                         ? (engine->ctx.host_ple_arena.is_pinned()
                                ? engine->ctx.host_ple_arena.dev_at(arena_offset)
                                : engine->ctx.host_ple_arena.host_at(arena_offset))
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
        engine->ctx.tensors.emplace(name, tv);
        return MAGNON_OK;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] register_tensor(%s) error: %s\n", name, e.what());
        return MAGNON_ERR_INTERNAL;
    }
}

MagnonStatus magnon_engine_finalize_load(MagnonEngine* engine) {
    if (!engine) return MAGNON_ERR_INVALID_ARG;
    try {
        MAGNON_CUDA_CHECK(cudaSetDevice(engine->ctx.cfg.device_id));
        for (int i = 0; i < StreamPool::NUM_COPY_STREAMS; ++i) {
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(engine->ctx.streams.h2d_copy[i]));
        }
        engine->release_scatter_buffers();
        if (engine->runtime) {
            engine->runtime->shutdown(engine->ctx);
            engine->runtime.reset();
        }
        engine->runtime = create_model_runtime(engine->ctx.cfg.model_arch, engine->ctx.tensors);
        std::fprintf(stderr, "[magnon] Selected ModelRuntime: %s\n", engine->runtime->name());
        return engine->runtime->finalize_load(engine->ctx);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[magnon] finalize_load error: %s\n", e.what());
        return MAGNON_ERR_CUDA;
    }
}

MagnonStatus magnon_engine_warmup_graphs(MagnonEngine* engine) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->warmup_graphs(engine->ctx);
}

MagnonStatus magnon_engine_get_stats(MagnonEngine* engine, MagnonEngineStats* out_stats) {
    if (!engine || !out_stats) return MAGNON_ERR_INVALID_ARG;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        engine->ctx.stats.gpu_free_bytes = free_b;
    }
    *out_stats = engine->ctx.stats;
    return MAGNON_OK;
}

MagnonStatus magnon_engine_get_model_spec(MagnonEngine* engine, MagnonModelSpec* out_spec) {
    if (!engine || !engine->runtime || !out_spec) return MAGNON_ERR_INVALID_ARG;
    *out_spec = engine->runtime->model_spec();
    return MAGNON_OK;
}

MagnonStatus magnon_engine_get_tiered_kv_stats(MagnonEngine* engine, MagnonTieredKvStats* out_stats) {
    if (!engine || !engine->runtime || !out_stats) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->get_tiered_kv_stats(engine->ctx, out_stats);
}

MagnonStatus magnon_engine_invalidate_kv_pages(MagnonEngine* engine, const int32_t* page_ids, int32_t num_pages) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    if (num_pages <= 0 || !page_ids) return MAGNON_OK;
    return engine->runtime->invalidate_kv_pages(engine->ctx, page_ids, num_pages);
}

MagnonStatus magnon_engine_kv_page_export_bytes(
    MagnonEngine* engine, uint64_t* out_bytes_per_page, uint64_t* out_state_bytes
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->kv_page_export_bytes(engine->ctx, out_bytes_per_page, out_state_bytes);
}

MagnonStatus magnon_engine_export_pages_to_host(
    MagnonEngine* engine, const int32_t* page_ids, int32_t num_pages, void* dst_host_buf, uint64_t dst_bytes
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->export_pages_to_host(engine->ctx, page_ids, num_pages, dst_host_buf, dst_bytes);
}

MagnonStatus magnon_engine_import_pages_from_host(
    MagnonEngine* engine, const int32_t* page_ids, int32_t num_pages, const void* src_host_buf, uint64_t src_bytes
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->import_pages_from_host(engine->ctx, page_ids, num_pages, src_host_buf, src_bytes);
}

MagnonStatus magnon_engine_export_state_to_host(
    MagnonEngine* engine, int32_t mamba_slot, void* dst_host_buf, uint64_t dst_cap, uint64_t* out_written
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->export_state_to_host(engine->ctx, mamba_slot, dst_host_buf, dst_cap, out_written);
}

MagnonStatus magnon_engine_import_state_from_host(
    MagnonEngine* engine, int32_t mamba_slot, const void* src_host_buf, uint64_t src_bytes
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->import_state_from_host(engine->ctx, mamba_slot, src_host_buf, src_bytes);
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
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->encode_vision(
        engine->ctx, host_patches_bf16, num_patches, grid_t, grid_h, grid_w, out_embeds_bf16, out_num_tokens
    );
}

MagnonStatus magnon_engine_prefill(
    MagnonEngine* engine,
    const MagnonPrefillReq* reqs,
    int32_t num_reqs,
    MagnonStepResult* out_results
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->prefill(engine->ctx, reqs, num_reqs, out_results);
}

MagnonStatus magnon_engine_decode_step(
    MagnonEngine* engine,
    const MagnonDecodeReq* reqs,
    int32_t num_reqs,
    MagnonStepResult* out_results
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->decode_step(engine->ctx, reqs, num_reqs, out_results);
}

MagnonStatus magnon_engine_eval_last_logits(
    MagnonEngine* engine,
    const int32_t* token_ids,
    int32_t num_tokens,
    float* out_logits_f32,
    int32_t vocab_size
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->eval_last_logits(engine->ctx, token_ids, num_tokens, out_logits_f32, vocab_size);
}

MagnonStatus magnon_engine_clone_mamba_state(MagnonEngine* engine, int32_t src_slot, int32_t dst_slot) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->clone_mamba_state(engine->ctx, src_slot, dst_slot);
}

MagnonStatus magnon_engine_reset_req_slot(MagnonEngine* engine, int32_t req_slot) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->reset_req_slot(engine->ctx, req_slot);
}

MagnonStatus magnon_engine_hicache_init(
    MagnonEngine* engine,
    uint64_t host_budget_bytes,
    int32_t* out_l2_kv_pages,
    int32_t* out_l2_mamba_slots
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    engine->release_scatter_buffers();
    return engine->runtime->hicache_init(engine->ctx, host_budget_bytes, out_l2_kv_pages, out_l2_mamba_slots);
}

MagnonStatus magnon_engine_hicache_offload_pages(
    MagnonEngine* engine,
    const int32_t* gpu_page_ids,
    const int32_t* l2_page_ids,
    int32_t num_pages
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->hicache_offload_pages(engine->ctx, gpu_page_ids, l2_page_ids, num_pages);
}

MagnonStatus magnon_engine_hicache_load_pages(
    MagnonEngine* engine,
    const int32_t* l2_page_ids,
    const int32_t* gpu_page_ids,
    int32_t num_pages
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->hicache_load_pages(engine->ctx, l2_page_ids, gpu_page_ids, num_pages);
}

MagnonStatus magnon_engine_hicache_offload_mamba(
    MagnonEngine* engine,
    int32_t gpu_mamba_slot,
    int32_t l2_mamba_slot
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->hicache_offload_mamba(engine->ctx, gpu_mamba_slot, l2_mamba_slot);
}

MagnonStatus magnon_engine_hicache_load_mamba(
    MagnonEngine* engine,
    int32_t l2_mamba_slot,
    int32_t gpu_mamba_slot
) {
    if (!engine || !engine->runtime) return MAGNON_ERR_INVALID_ARG;
    return engine->runtime->hicache_load_mamba(engine->ctx, l2_mamba_slot, gpu_mamba_slot);
}

} // extern "C"
