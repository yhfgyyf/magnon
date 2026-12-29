#pragma once
// Magnon Engine C ABI — Zero-Overhead Bridge between Rust Control Plane and C++20/CUDA/PTX Engine

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MagnonEngine MagnonEngine;

typedef enum MagnonStatus {
    MAGNON_OK                 = 0,
    MAGNON_ERR_INVALID_ARG    = -1,
    MAGNON_ERR_CUDA           = -2,
    MAGNON_ERR_OOM            = -3,
    MAGNON_ERR_IO             = -4,
    MAGNON_ERR_UNSUPPORTED    = -5,
    MAGNON_ERR_INTERNAL       = -6,
} MagnonStatus;

#define MAGNON_MAX_SPEC_TOKENS 16

typedef enum MagnonModelArch {
    MAGNON_ARCH_AUTO             = 0,  // Auto-detect from registered tensor names
    MAGNON_ARCH_QWEN4_35B_NVFP4  = 1,  // Qwen4-35B-A3B-NVFP4 + DFlash2-FP8 + 27L ViT
    MAGNON_ARCH_MUSE_GLIMMER_30B = 2,  // Muse-Glimmer-1.5-30B-NVFP4 + DFlash2-NVFP4 + 50L ViT
    MAGNON_ARCH_HYV4_FLASH       = 3,  // Hy4.1-flash-NVFP4 (42L Hybrid MLA+LatentMoE+Engram + DFly2.1)
} MagnonModelArch;

typedef enum MagnonKvDType {
    MAGNON_KV_FP4_BLOCK16     = 0,  // Qwen4: fp4_e4m3_block16 | Muse: NVFP4 Global + BF16 SWA (Model Card)
    MAGNON_KV_BF16            = 1,  // Original BF16 reference mode (all layers)
    MAGNON_KV_NVFP4_SWA_FP8   = 2,  // Muse: NVFP4 Global + FP8-E4M3 SWA (Blackwell recipe)
    MAGNON_KV_FP8_E4M3        = 3,  // Full FP8-E4M3 KV cache
} MagnonKvDType;

typedef enum MagnonMlpActQuant {
    MAGNON_MLP_ACT_AUTO       = 0,  // Model optimal default (dynamic per-token QAT or static calibrated)
    MAGNON_MLP_ACT_DYNAMIC    = 1,  // Dynamic per-token 2688 / row_amax NVFP4
    MAGNON_MLP_ACT_STATIC     = 2,  // Static calibrated input_scale NVFP4
    MAGNON_MLP_ACT_BF16       = 3,  // W4A16 BF16 activation reference mode
} MagnonMlpActQuant;

typedef enum MagnonSsmDType {
    MAGNON_SSM_BF16           = 0,  // Production ReplaySSM v8 default
    MAGNON_SSM_FP32           = 1,  // Original FP32 SSM reference mode
} MagnonSsmDType;

typedef enum MagnonDf11Mode {
    MAGNON_DF11_OFF           = 0,  // Raw BF16 weights (for A/B & golden BF16 reference)
    MAGNON_DF11_LUT12         = 1,  // 100% Bit-Exact 12-bit 4-bit LUT + sparse escape (-25% BW)
    MAGNON_DF11_HUFF          = 2,  // 100% Bit-Exact 32-lane canonical Huffman (~10.9 b/w, -32% BW)
} MagnonDf11Mode;

typedef enum MagnonKvArch {
    MAGNON_KV_ARCH_FULL_GPU        = 0,  // S0: Baseline coupled GPU KV + IndexPool
    MAGNON_KV_ARCH_TIERED_UVA_RAW  = 1,  // S1: Decoupled GPU Index + Hot Pool + UVA Raw 4,608B BF16
    MAGNON_KV_ARCH_TIERED_DMA_RAW  = 2,  // S2: Decoupled GPU Index + Hot Pool + Unpinned THP CPU-DMA Raw
    MAGNON_KV_ARCH_TIERED_UVA_COMP = 3,  // S3a: Decoupled + UVA Lossless EXP4-EX + GPU Warp Decompress
    MAGNON_KV_ARCH_TIERED_DMA_COMP = 4,  // S3b: Decoupled + Unpinned THP CPU-DMA Lossless EXP4-EX
} MagnonKvArch;

typedef enum MagnonKvEvictPolicy {
    MAGNON_KV_EVICT_GLOBAL_LRU        = 0, // E1: Per-layer Clock/LRU (pin-protected)
    MAGNON_KV_EVICT_FREQ_DECAY_BYPASS = 1, // E2: 4-bit Freq+Decay + Prefill Streaming Bypass
    MAGNON_KV_EVICT_FAIR_QUOTA_QOS    = 2, // E3: Per-request floor reservation + Prefill/Decode isolation
} MagnonKvEvictPolicy;

typedef struct MagnonEngineConfig {
    int32_t  device_id;
    int32_t  max_running_requests;     // e.g. 32
    int32_t  max_context_len;          // 1048576
    int32_t  chunked_prefill_size;     // 8192
    int32_t  max_mamba_cache_size;     // 128
    int32_t  replayssm_cache_len;      // 32
    float    mem_fraction_static;      // e.g. 0.90
    int32_t  kv_dtype;                 // MagnonKvDType
    int32_t  ssm_dtype;                // MagnonSsmDType
    int32_t  qsa_indexer_fp8;          // 1 = fp8_e4m3 (prod), 0 = bf16 (golden ref)
    int32_t  enable_dflash2;           // 1 = DFlash2-FP8 (block_size=8), 0 = target only
    int32_t  enable_suffix_draft;      // 1 = GPU Suffix Mode 1A (+ conditional draft skip)
    int32_t  suffix_min_match;         // 6
    int32_t  enable_tree_verify;       // 1 = W=8 confidence-pruned tree verify
    float    tree_beta;                // 0.75
    int32_t  enable_auto_bypass;       // 1 = static W=1 zero-sync auto-bypass
    int32_t  auto_bypass_min_bs;       // 8
    int32_t  enable_cuda_graph;        // 1 = unified CUDA Graph + Conditional Nodes
    int32_t  df11_mode;                // MagnonDf11Mode
    int32_t  enable_w4_cs_lmhead;      // 1 = Bit-Exact FWHT-2048 W4-CS Target/Draft lm_head
    int32_t  ple_on_gpu;               // 0 = pinned host (48GB 4090), 1 = GPU resident (96GB)
    int32_t  enable_vision;            // 1 = load Vision tower
    uint64_t host_hicache_bytes;       // 0 = disabled
    int32_t  model_arch;               // MagnonModelArch (0 = auto-detect)
    int32_t  kv_page_size;             // 0 = model default (4 for Qwen4, 16 for Muse-Glimmer/Hy4)
    int32_t  mlp_act_quant;            // MagnonMlpActQuant (0 = model optimal default)
    int32_t  kv_arch;                  // MagnonKvArch (0 = S0 FullGpu, 1..4 = Tiered Sparse KV)
    int32_t  kv_evict_policy;          // MagnonKvEvictPolicy (0 = E1, 1 = E2, 2 = E3)
    int32_t  kv_enable_prefetch;       // 1 = S4 Cross-layer predictive prefetch
    uint64_t kv_host_budget_bytes;     // Host L2 budget for tiered KV (0 = auto)
    int32_t  kv_hot_groups_per_layer;  // 0 = auto fill remaining GPU KV budget; >0 = explicit cap
} MagnonEngineConfig;

typedef struct MagnonModelSpec {
    int32_t  model_arch;               // Resolved MagnonModelArch
    int32_t  vocab_size;               // 248320 (Qwen4) or 202048 (Muse-Glimmer)
    int32_t  hidden_size;              // 2048 (Qwen4) or 6656 (Muse-Glimmer)
    int32_t  kv_page_size;             // 4 (Qwen4) or 16 (Muse-Glimmer)
    int32_t  max_spec_tokens;          // 8 (Qwen4) or 16 (Muse-Glimmer)
    int32_t  has_recurrent_state;      // 1 (Qwen4 GDN/PLE or Muse SWA/DFlash2 slot), 0 if pure paged
    int32_t  vision_hidden_size;       // 2048 (Qwen4) or 6656 (Muse-Glimmer)
    int32_t  swa_window_size;          // 0 (Qwen4) or 2048 (Muse-Glimmer)
} MagnonModelSpec;

typedef struct MagnonDeviceInfo {
    char     name[128];
    int32_t  sm_major;
    int32_t  sm_minor;
    int32_t  sm_count;
    int32_t  l2_cache_bytes;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    int32_t  max_smem_per_block_optin;
    int32_t  supports_conditional_graph;
} MagnonDeviceInfo;

typedef struct MagnonEngineStats {
    uint64_t gpu_weights_bytes;
    uint64_t gpu_kv_bytes;
    uint64_t gpu_state_bytes;
    uint64_t gpu_free_bytes;
    uint64_t host_ple_bytes;
    int64_t  max_kv_tokens;
    int64_t  max_draft_kv_tokens;
    double   weight_load_ms;
    double   graph_capture_ms;
    uint64_t total_verify_steps;
    uint64_t total_accepted_tokens;
    uint64_t total_suffix_skips;
    uint64_t total_bypass_steps;
} MagnonEngineStats;

typedef struct MagnonSamplingParams {
    float    temperature;
    float    top_p;
    int32_t  top_k;
    uint64_t seed;
    int32_t  return_logprobs;
    int32_t  top_logprobs_num;
    int32_t  ignore_eos;
} MagnonSamplingParams;

// Batch descriptor for Prefill Chunk
typedef struct MagnonPrefillReq {
    int32_t        req_slot;           // 0..max_running_requests-1
    int32_t        mamba_slot;         // 0..max_mamba_cache_size-1
    const int32_t* token_ids;          // length = num_new_tokens
    const int32_t* positions_3d;       // optional [3, num_new_tokens] for MRoPE (NULL = 1D text)
    int32_t        num_new_tokens;
    int32_t        cached_prefix_len;  // already in KV/SSM/PLE cache
    const int32_t* kv_page_indices;    // physical KV slot indices for [0 .. cached_prefix_len + num_new_tokens)
    int32_t        is_final_chunk;     // 1 = sample first output token + seed DFlash2 anchor
    // Optional multimodal vision embeds to splice at image_pad positions
    const uint16_t* vision_embeds_bf16; // NULL if text-only
    int32_t         num_vision_tokens;
    MagnonSamplingParams sampling;
} MagnonPrefillReq;

// Output of a single token or speculative verify step per request
typedef struct MagnonStepResult {
    int32_t  req_slot;
    int32_t  num_accepted;             // 1..MAGNON_MAX_SPEC_TOKENS (8 for Qwen4, 16 for Muse-Glimmer)
    int32_t  accepted_tokens[MAGNON_MAX_SPEC_TOKENS];
    float    accepted_logprobs[MAGNON_MAX_SPEC_TOKENS];
    int32_t  top_ids[MAGNON_MAX_SPEC_TOKENS][16];           // populated if return_logprobs > 0
    float    top_logprobs[MAGNON_MAX_SPEC_TOKENS][16];
    int32_t  used_suffix;
    int32_t  used_tree;
    int32_t  used_bypass;
} MagnonStepResult;

// Decode/Verify batch descriptor
typedef struct MagnonDecodeReq {
    int32_t        req_slot;
    int32_t        mamba_slot;
    int32_t        seq_len;            // current committed sequence length (excluding bonus)
    int32_t        last_token_id;
    const int32_t* kv_page_indices;    // physical KV slot mapping
    int32_t        kv_page_capacity;
    MagnonSamplingParams sampling;
} MagnonDecodeReq;

// Lifecycle & Device Query
MagnonStatus magnon_query_device(int32_t device_id, MagnonDeviceInfo* out_info);
MagnonStatus magnon_engine_create(const MagnonEngineConfig* cfg, MagnonEngine** out_engine);
void         magnon_engine_destroy(MagnonEngine* engine);

// High-speed Pinned Host Staging Allocator (for Rust io_uring O_DIRECT DMA)
MagnonStatus magnon_alloc_pinned_buffer(size_t bytes, void** out_ptr);
void         magnon_free_pinned_buffer(void* ptr);

// Weight Loading & Pre-Packing API
MagnonStatus magnon_engine_begin_load(
    MagnonEngine* engine,
    uint64_t gpu_target_bytes,
    uint64_t gpu_draft_bytes,
    uint64_t gpu_vision_bytes,
    uint64_t host_ple_bytes
);

// Reserve temporary GPU arena for redundant raw BF16 dense weights (released during finalize_load!)
MagnonStatus magnon_engine_reserve_tmp_dense(
    MagnonEngine* engine,
    uint64_t gpu_dense_tmp_bytes
);

// Async H2D copy from Rust pinned staging buffer into GPU/Host arena at precomputed offset
MagnonStatus magnon_engine_upload_blob_async(
    MagnonEngine* engine,
    uint32_t placement,        // MagnonPlacement
    uint64_t arena_offset,
    const void* pinned_src,
    uint64_t byte_size,
    int32_t stream_idx
);

// Scatter descriptor for zero-pack streaming safetensors GPU upload
typedef struct MagnonScatterSpan {
    uint32_t src_off;       // byte offset within temporary GPU bounce buffer
    uint32_t dst_placement; // MagnonPlacement (0=GpuTarget, 1=GpuDraft, 2=GpuVision, 4=GpuTargetTmp)
    uint64_t dst_off;       // byte offset within destination GPU arena
    uint64_t byte_len;      // bytes to copy
} MagnonScatterSpan;

// Allocate temporary double-buffered GPU bounce buffers for streaming safetensors scatter.
MagnonStatus magnon_engine_begin_scatter(
    MagnonEngine* engine,
    uint64_t chunk_bytes
);

// Async H2D copy of chunk_bytes from pinned host_src -> GPU bounce[stream_idx],
// followed by GPU scatter into destination GPU arenas on copy_stream[stream_idx].
MagnonStatus magnon_engine_scatter_chunk_async(
    MagnonEngine* engine,
    const void* host_pinned_src,
    uint64_t chunk_bytes,
    const MagnonScatterSpan* spans,
    uint32_t num_spans,
    int32_t stream_idx
);

// Sync both copy streams and immediately release temporary GPU scatter buffers (0 steady-state VRAM!).
MagnonStatus magnon_engine_end_scatter(MagnonEngine* engine);

// Stream-quantize BF16 [rows, cols] from pinned host staging -> GPU bounce ->
// Block-32 MXFP8-E4M3 [rows, cols] + 128x4 swizzled UE8M0 [rows, cols/32] directly into GPU arena.
// Requires rows % 128 == 0 and (cols / 32) % 4 == 0 (0 padding bytes, 0 extra steady-state VRAM).
MagnonStatus magnon_engine_upload_bf16_as_mxfp8_async(
    MagnonEngine* engine,
    uint32_t dst_placement,
    uint64_t dst_qdata_off,
    uint64_t dst_scale_off,
    const void* host_pinned_bf16,
    int64_t rows,
    int64_t cols,
    int32_t stream_idx
);

// In-place GPU swizzle of pre-loaded linear UE8M0 scales [rows, cols/32] -> 128x4 Blackwell layout
// using temporary scatter_bounce[stream_idx] (call BEFORE magnon_engine_end_scatter!).
MagnonStatus magnon_engine_swizzle_ue8m0_inplace_async(
    MagnonEngine* engine,
    uint32_t dst_placement,
    uint64_t dst_scale_off,
    int64_t rows,
    int64_t cols,
    int32_t stream_idx
);

// Standalone GPU helper for `magnon export-quant`:
// Quantizes host BF16 [rows, cols] -> host FP8-E4M3 [rows, cols] + host linear UE8M0 [rows, cols/32]
// using the exact SM120 quantize_bf16_to_mxfp8_linear_sm120 kernel (bit-exact with online quantization).
MagnonStatus magnon_quantize_bf16_to_mxfp8_linear(
    int32_t device_id,
    const void* host_bf16,
    void* host_out_fp8,
    void* host_out_ue8m0_lin,
    int64_t rows,
    int64_t cols
);

// Synchronize copy stream `stream_idx` before reusing its double-buffered pinned staging buffer
MagnonStatus magnon_engine_sync_copy_stream(MagnonEngine* engine, int32_t stream_idx);

// Direct pointer into pre-allocated StaticPinnedArena for zero-copy io_uring PLE load
MagnonStatus magnon_engine_get_host_ple_ptr(
    MagnonEngine* engine,
    void** out_host_ptr,
    uint64_t* out_capacity_bytes
);

// Register logical tensor descriptor pointing into loaded arena
MagnonStatus magnon_engine_register_tensor(
    MagnonEngine* engine,
    const char* name,
    uint32_t dtype,            // MagnonDType
    uint32_t placement,        // MagnonPlacement
    uint32_t ndim,
    const int64_t* shape,
    uint64_t arena_offset,
    uint64_t byte_size
);

// Sync all DMA streams, build derived views (stacked MoE, DF11 if raw, W4-CS lm_head),
// allocate KV/ReplaySSM/PLE pools, and capture CUDA Graphs.
MagnonStatus magnon_engine_finalize_load(MagnonEngine* engine);

// Pre-warm and capture core bucketed CUDA Graphs at server startup (eliminates cold capture stalls).
MagnonStatus magnon_engine_warmup_graphs(MagnonEngine* engine);

// GPU-accelerated DF11 lossless BF16 compression helper (used by `magnon pack`)
MagnonStatus magnon_gpu_df11_compress(
    int32_t device_id,
    int32_t df11_mode,         // MAGNON_DF11_LUT12 or MAGNON_DF11_HUFF
    const uint16_t* host_bf16,
    int64_t rows,
    int64_t cols,
    void** out_host_blob,
    uint64_t* out_blob_bytes
);
void magnon_free_host_blob(void* ptr);

// GPU-accelerated FWHT-2048 W4-CS lm_head builder (used by `magnon pack`)
MagnonStatus magnon_gpu_build_w4_cs_lmhead(
    int32_t device_id,
    const uint16_t* host_lmhead_bf16,
    int64_t vocab_size,
    int64_t hidden_size,
    void** out_host_blob,
    uint64_t* out_blob_bytes
);

// Vision Encoding (27L BF16 ViT + Merger): patches [num_patches, 3*2*16*16] -> embeds [num_merged, 2048]
MagnonStatus magnon_engine_encode_vision(
    MagnonEngine* engine,
    const uint16_t* host_patches_bf16,
    int32_t num_patches,
    int32_t grid_t,
    int32_t grid_h,
    int32_t grid_w,
    uint16_t* out_embeds_bf16,
    int32_t* out_num_tokens
);

// Inference Execution
MagnonStatus magnon_engine_prefill(
    MagnonEngine* engine,
    const MagnonPrefillReq* reqs,
    int32_t num_reqs,
    MagnonStepResult* out_results
);

MagnonStatus magnon_engine_decode_step(
    MagnonEngine* engine,
    const MagnonDecodeReq* reqs,
    int32_t num_reqs,
    MagnonStepResult* out_results
);

// Golden Logit Audit: run single prefill/step and export exact FP32 logits for last token
MagnonStatus magnon_engine_eval_last_logits(
    MagnonEngine* engine,
    const int32_t* token_ids,
    int32_t num_tokens,
    float* out_logits_f32,     // length = 248320
    int32_t vocab_size
);

typedef struct MagnonTieredKvStats {
    int32_t  kv_arch;
    int32_t  evict_policy;
    int32_t  prefetch_enabled;
    int32_t  gpu_hot_groups_per_layer;
    int64_t  max_single_req_tokens;
    int64_t  logical_kv_tokens_capacity;
    int64_t  host_kv_tokens_capacity;
    uint64_t gpu_index_bytes;
    uint64_t gpu_dir_bytes;
    uint64_t gpu_hot_kv_bytes;
    uint64_t host_kv_bytes;
    uint64_t host_kv_pinned_bytes;
    uint64_t hot_hits;
    uint64_t hot_misses;
    uint64_t hot_evictions;
    uint64_t hot_overflows;
    uint64_t pcie_h2d_bytes;
    uint64_t pcie_d2h_bytes;
    uint64_t comp_encoded_groups;
    uint64_t comp_raw_fallbacks;
    uint64_t comp_encoded_bytes;
    uint64_t prefetch_issued;
    uint64_t prefetch_hits;
} MagnonTieredKvStats;

// State & Cache Management
MagnonStatus magnon_engine_clone_mamba_state(MagnonEngine* engine, int32_t src_slot, int32_t dst_slot);
MagnonStatus magnon_engine_reset_req_slot(MagnonEngine* engine, int32_t req_slot);
MagnonStatus magnon_engine_get_stats(MagnonEngine* engine, MagnonEngineStats* out_stats);
MagnonStatus magnon_engine_get_model_spec(MagnonEngine* engine, MagnonModelSpec* out_spec);
MagnonStatus magnon_engine_get_tiered_kv_stats(MagnonEngine* engine, MagnonTieredKvStats* out_stats);
MagnonStatus magnon_engine_invalidate_kv_pages(MagnonEngine* engine, const int32_t* page_ids, int32_t num_pages);

// L3 NVMe Persistence Helpers (canonical serialized logical pages & recurrent/SWA/DFly state)
MagnonStatus magnon_engine_kv_page_export_bytes(MagnonEngine* engine, uint64_t* out_bytes_per_page, uint64_t* out_state_bytes);
MagnonStatus magnon_engine_export_pages_to_host(
    MagnonEngine* engine, const int32_t* page_ids, int32_t num_pages, void* dst_host_buf, uint64_t dst_bytes
);
MagnonStatus magnon_engine_import_pages_from_host(
    MagnonEngine* engine, const int32_t* page_ids, int32_t num_pages, const void* src_host_buf, uint64_t src_bytes
);
MagnonStatus magnon_engine_export_state_to_host(
    MagnonEngine* engine, int32_t mamba_slot, void* dst_host_buf, uint64_t dst_cap, uint64_t* out_written
);
MagnonStatus magnon_engine_import_state_from_host(
    MagnonEngine* engine, int32_t mamba_slot, const void* src_host_buf, uint64_t src_bytes
);

// L2 Host RAM HiCache (Zero extra GPU VRAM: uses idle phase_slab bounce + pinned DMA)
MagnonStatus magnon_engine_hicache_init(
    MagnonEngine* engine,
    uint64_t host_budget_bytes,
    int32_t* out_l2_kv_pages,
    int32_t* out_l2_mamba_slots
);
MagnonStatus magnon_engine_hicache_offload_pages(
    MagnonEngine* engine,
    const int32_t* gpu_page_ids,
    const int32_t* l2_page_ids,
    int32_t num_pages
);
MagnonStatus magnon_engine_hicache_load_pages(
    MagnonEngine* engine,
    const int32_t* l2_page_ids,
    const int32_t* gpu_page_ids,
    int32_t num_pages
);
MagnonStatus magnon_engine_hicache_offload_mamba(
    MagnonEngine* engine,
    int32_t gpu_mamba_slot,
    int32_t l2_mamba_slot
);
MagnonStatus magnon_engine_hicache_load_mamba(
    MagnonEngine* engine,
    int32_t l2_mamba_slot,
    int32_t gpu_mamba_slot
);

#ifdef __cplusplus
}
#endif
