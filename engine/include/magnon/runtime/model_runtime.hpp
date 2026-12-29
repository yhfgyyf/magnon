#pragma once
// Magnon Modular Runtime Interface — Decouples C ABI & Static Arenas from Model Architectures.
// Each model family (Qwen4, Muse-Glimmer, future models) implements IModelRuntime and registers
// cleanly in create_model_runtime() with zero coupling to other models.

#include "magnon/c_api.h"
#include "magnon/hal/arena.hpp"
#include "magnon/hal/device.hpp"
#include "magnon/hal/kernel_registry.hpp"
#include "magnon/ir/tensor.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

namespace magnon::runtime {

// Shared hardware, arena, and tensor-registry context owned by MagnonEngine
struct EngineContext {
    MagnonEngineConfig cfg{};
    hal::DeviceCaps caps{};
    hal::StreamPool streams{};
    std::unique_ptr<hal::KernelBackend> backend;

    hal::StaticGpuArena gpu_target_arena;
    hal::StaticGpuArena gpu_dense_tmp_arena;
    hal::StaticGpuArena gpu_draft_arena;
    hal::StaticGpuArena gpu_vision_arena;
    hal::StaticPinnedArena host_ple_arena;

    std::unordered_map<std::string, ir::TensorView> tensors;
    MagnonEngineStats stats{};
    std::chrono::steady_clock::time_point load_start;
    bool loaded = false;
};

class IModelRuntime {
public:
    virtual ~IModelRuntime() = default;

    virtual MagnonModelArch arch() const = 0;
    virtual const char* name() const = 0;
    virtual MagnonModelSpec model_spec() const = 0;

    virtual MagnonStatus finalize_load(EngineContext& ctx) = 0;
    virtual MagnonStatus warmup_graphs(EngineContext& ctx) = 0;

    virtual MagnonStatus encode_vision(
        EngineContext& ctx,
        const uint16_t* host_patches_bf16,
        int32_t num_patches,
        int32_t grid_t,
        int32_t grid_h,
        int32_t grid_w,
        uint16_t* out_embeds_bf16,
        int32_t* out_num_tokens
    ) = 0;

    virtual MagnonStatus prefill(
        EngineContext& ctx,
        const MagnonPrefillReq* reqs,
        int32_t num_reqs,
        MagnonStepResult* out_results
    ) = 0;

    virtual MagnonStatus decode_step(
        EngineContext& ctx,
        const MagnonDecodeReq* reqs,
        int32_t num_reqs,
        MagnonStepResult* out_results
    ) = 0;

    virtual MagnonStatus eval_last_logits(
        EngineContext& ctx,
        const int32_t* token_ids,
        int32_t num_tokens,
        float* out_logits_f32,
        int32_t vocab_size
    ) = 0;

    virtual MagnonStatus clone_mamba_state(EngineContext& ctx, int32_t src_slot, int32_t dst_slot) = 0;
    virtual MagnonStatus reset_req_slot(EngineContext& ctx, int32_t req_slot) = 0;

    virtual MagnonStatus hicache_init(
        EngineContext& ctx,
        uint64_t host_budget_bytes,
        int32_t* out_l2_kv_pages,
        int32_t* out_l2_mamba_slots
    ) = 0;
    virtual MagnonStatus hicache_offload_pages(
        EngineContext& ctx,
        const int32_t* gpu_page_ids,
        const int32_t* l2_page_ids,
        int32_t num_pages
    ) = 0;
    virtual MagnonStatus hicache_load_pages(
        EngineContext& ctx,
        const int32_t* l2_page_ids,
        const int32_t* gpu_page_ids,
        int32_t num_pages
    ) = 0;
    virtual MagnonStatus hicache_offload_mamba(
        EngineContext& ctx,
        int32_t gpu_mamba_slot,
        int32_t l2_mamba_slot
    ) = 0;
    virtual MagnonStatus hicache_load_mamba(
        EngineContext& ctx,
        int32_t l2_mamba_slot,
        int32_t gpu_mamba_slot
    ) = 0;

    // Optional Tiered Sparse KV Cache & L3 NVMe Persistence Hooks (default unsupported/no-op for legacy models)
    virtual MagnonStatus get_tiered_kv_stats(EngineContext&, MagnonTieredKvStats* out) {
        if (out) *out = MagnonTieredKvStats{};
        return MAGNON_OK;
    }
    virtual MagnonStatus invalidate_kv_pages(EngineContext&, const int32_t*, int32_t) {
        return MAGNON_OK;
    }
    virtual MagnonStatus kv_page_export_bytes(EngineContext&, uint64_t* out_page_b, uint64_t* out_state_b) {
        if (out_page_b) *out_page_b = 0;
        if (out_state_b) *out_state_b = 0;
        return MAGNON_ERR_UNSUPPORTED;
    }
    virtual MagnonStatus export_pages_to_host(EngineContext&, const int32_t*, int32_t, void*, uint64_t) {
        return MAGNON_ERR_UNSUPPORTED;
    }
    virtual MagnonStatus import_pages_from_host(EngineContext&, const int32_t*, int32_t, const void*, uint64_t) {
        return MAGNON_ERR_UNSUPPORTED;
    }
    virtual MagnonStatus export_state_to_host(EngineContext&, int32_t, void*, uint64_t, uint64_t*) {
        return MAGNON_ERR_UNSUPPORTED;
    }
    virtual MagnonStatus import_state_from_host(EngineContext&, int32_t, const void*, uint64_t) {
        return MAGNON_ERR_UNSUPPORTED;
    }

    virtual void shutdown(EngineContext& ctx) = 0;
};

// Model factory entrypoints
std::unique_ptr<IModelRuntime> create_qwen4_runtime();
std::unique_ptr<IModelRuntime> create_muse_glimmer_runtime();
std::unique_ptr<IModelRuntime> create_hy4_flash_runtime();

inline MagnonModelArch detect_model_arch(
    int32_t requested_arch,
    const std::unordered_map<std::string, ir::TensorView>& tensors
) {
    if (requested_arch == MAGNON_ARCH_QWEN4_35B_NVFP4) return MAGNON_ARCH_QWEN4_35B_NVFP4;
    if (requested_arch == MAGNON_ARCH_MUSE_GLIMMER_30B) return MAGNON_ARCH_MUSE_GLIMMER_30B;
    if (requested_arch == MAGNON_ARCH_HYV4_FLASH) return MAGNON_ARCH_HYV4_FLASH;
    // Auto-detect from canonical registered tensor names
    if (tensors.find("hc_head.fn") != tensors.end() ||
        tensors.find("L0.attn.qkv_a.weight") != tensors.end()) {
        return MAGNON_ARCH_HYV4_FLASH;
    }
    if (tensors.find("L0.in_ln.weight") != tensors.end() ||
        tensors.find("embed_tokens.weight_scale") != tensors.end()) {
        return MAGNON_ARCH_MUSE_GLIMMER_30B;
    }
    return MAGNON_ARCH_QWEN4_35B_NVFP4;
}

inline std::unique_ptr<IModelRuntime> create_model_runtime(
    int32_t requested_arch,
    const std::unordered_map<std::string, ir::TensorView>& tensors
) {
    switch (detect_model_arch(requested_arch, tensors)) {
        case MAGNON_ARCH_HYV4_FLASH:
            return create_hy4_flash_runtime();
        case MAGNON_ARCH_MUSE_GLIMMER_30B:
            return create_muse_glimmer_runtime();
        case MAGNON_ARCH_QWEN4_35B_NVFP4:
        default:
            return create_qwen4_runtime();
    }
}

} // namespace magnon::runtime
