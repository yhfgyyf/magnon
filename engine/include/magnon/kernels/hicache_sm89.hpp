#pragma once
// Magnon SM89 L2 Host RAM HiCache GPU Gather/Scatter DMA Kernels (Zero Extra VRAM, Zero Spills)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm89 {

static constexpr size_t HICACHE_FP4_LAYER_BYTES  = 1024 + 128 + 1024 + 128 + 128 + 16; // 2,448 B (16B aligned)
static constexpr size_t HICACHE_FP4_PAGE_BYTES   = 10 * HICACHE_FP4_LAYER_BYTES;       // 24,480 B / 4-tok page
static constexpr size_t HICACHE_BF16_LAYER_BYTES = 4096 + 4096 + 128 + 16;             // 8,336 B (16B aligned)
static constexpr size_t HICACHE_BF16_PAGE_BYTES  = 10 * HICACHE_BF16_LAYER_BYTES;      // 83,360 B / 4-tok page

// Gather `num_pages` scattered GPU KV + FP8 Indexer pages into contiguous GPU bounce buffer.
void hicache_gather_pages_sm89(
    bool is_bf16_kv,
    int max_kv_pages,
    const __nv_bfloat16* kv_k_bf16,
    const __nv_bfloat16* kv_v_bf16,
    const uint8_t* kv_k_fp4,
    const uint8_t* kv_k_sf,
    const uint8_t* kv_v_fp4,
    const uint8_t* kv_v_sf,
    const uint8_t* idx_comp_k_fp8,
    const float*   idx_comp_k_s,
    const int32_t* d_gpu_page_ids,
    int num_pages,
    uint8_t* gpu_bounce_out,
    cudaStream_t stream
);

// Scatter `num_pages` contiguous GPU bounce buffer pages back into scattered GPU KV + FP8 Indexer pages.
void hicache_scatter_pages_sm89(
    bool is_bf16_kv,
    int max_kv_pages,
    __nv_bfloat16* kv_k_bf16,
    __nv_bfloat16* kv_v_bf16,
    uint8_t* kv_k_fp4,
    uint8_t* kv_k_sf,
    uint8_t* kv_v_fp4,
    uint8_t* kv_v_sf,
    uint8_t* idx_comp_k_fp8,
    float*   idx_comp_k_s,
    const int32_t* d_gpu_page_ids,
    int num_pages,
    const uint8_t* gpu_bounce_in,
    cudaStream_t stream
);

struct WeightScatterSpan {
    uint32_t src_off;
    uint32_t dst_placement;
    uint64_t dst_off;
    uint64_t byte_len;
};

// Zero-spill warp-per-span GPU scatter from contiguous bounce buffer into GPU weight arenas.
void weight_scatter_spans_sm89(
    const uint8_t* bounce_in,
    uint8_t* dst_target,
    uint8_t* dst_draft,
    uint8_t* dst_vision,
    uint8_t* dst_tmp,
    const WeightScatterSpan* d_spans,
    uint32_t num_spans,
    cudaStream_t stream
);

} // namespace magnon::sm89
