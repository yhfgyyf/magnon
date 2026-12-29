#pragma once
// Magnon Qwen4-35B-A3B Tiered Sparse KV Cache (SM89 & SM120)
//   - Model-agnostic S1-S5 architecture adapted for Qwen4's 10-layer 4-token-block QSA:
//       * 1 logical page = 4 tokens = 1 QSA Indexer compressed block = 1 Tiered KV Group
//       * Full-history GPU IndexPool (FP8 128B + FP32 4B = 132 B/block/layer = 330 B/tok)
//       * Unified GPU KV Slab per layer: [Hot Pool | Overflow Ring | Tail | Verify W=8 Staging | Dummy]
//       * Page-table virtualization (`d_tiered_pt_all`): ALL existing QSA kernels (V24, TC GQA8,
//         TC Sparse 1-Tok, Scalar Split-K, KV Store) execute 100% UNCHANGED with ZERO S0 regression!
//       * Supports BOTH Qwen4 BF16 KV (8,192 B/blk + Bit-Exact EXP4-EX 6,528 B/blk, 1.32x PCIe/RAM)
//         AND Qwen4 FP4_BLOCK16 KV (2,304 B/blk raw) across S1, S2, S3a, S3b, S4 Prefetch, S5 NVMe!

#include "magnon/kv/tiered_sparse_kv.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace magnon::sm89 {
struct TreeVerifyState;
}

namespace magnon::kv {

// ============================================================================
// Qwen4 Exact 4-Token Block Geometry & Bit-Exact EXP4-EX BF16 Constants
// ============================================================================
static constexpr int Q4_NUM_QSA_LAYERS     = 10;
static constexpr int Q4_GRP_TOKENS         = 4;
static constexpr int Q4_KV_DIM             = 512;   // 2 kv_heads x 256 head_dim per token (K or V)
static constexpr int Q4_HALF_ELEMS         = Q4_GRP_TOKENS * Q4_KV_DIM;      // 2,048 BF16 (K or V)
static constexpr int Q4_BF16_HALF_BYTES    = Q4_HALF_ELEMS * 2;              // 4,096 B (256 uint4)
static constexpr int Q4_BF16_HALF_U4       = Q4_BF16_HALF_BYTES / 16;        // 256 uint4
static constexpr int Q4_BF16_BLK_BYTES     = Q4_BF16_HALF_BYTES * 2;         // 8,192 B (512 uint4)
static constexpr int Q4_BF16_BLK_U4        = Q4_BF16_BLK_BYTES / 16;         // 512 uint4

// FP4_BLOCK16 layout per 4-token block per layer:
//   [0    .. 1023] : K_fp4 (4 * 256 B = 1,024 B = 64 uint4)
//   [1024 .. 1151] : K_sf  (4 *  32 B =   128 B =  8 uint4)
//   [1152 .. 2175] : V_fp4 (4 * 256 B = 1,024 B = 64 uint4)
//   [2176 .. 2303] : V_sf  (4 *  32 B =   128 B =  8 uint4)
static constexpr int Q4_FP4_K_Q_OFF        = 0;
static constexpr int Q4_FP4_K_S_OFF        = 1024;
static constexpr int Q4_FP4_V_Q_OFF        = 1152;
static constexpr int Q4_FP4_V_S_OFF        = 2176;
static constexpr int Q4_FP4_BLK_BYTES      = 2304;  // 144 uint4
static constexpr int Q4_FP4_BLK_U4         = Q4_FP4_BLK_BYTES / 16;

// Qwen4 Bit-Exact EXP4-EX Lossless BF16 Codec (independent Top-15 LUT per K-half and V-half!):
//   Half layout (2,048 BF16 -> 3,264 B O(1) fixed stride, 1.255x RAM, ~1.318x exact PCIe):
//     [0    .. 31]     : 32 B Exp4GroupHeader
//     [32   .. 2079]   : 2,048 B verbatim sign+mantissa bytes (4 tokens x 512 B)
//     [2080 .. 3103]   : 1,024 B 4-bit exponent codes (4 tokens x 256 B)
//     [3104 .. 3104+E] : E escape raw 8-bit exponent bytes (padded to 16 B, E <= 160 = 7.8% outliers)
static constexpr int Q4_EXP4_SM_OFF          = EXP4_HDR_BYTES;                       // 32
static constexpr int Q4_EXP4_NIB_OFF         = Q4_EXP4_SM_OFF + Q4_HALF_ELEMS;       // 2,080
static constexpr int Q4_EXP4_ESC_OFF         = Q4_EXP4_NIB_OFF + (Q4_HALF_ELEMS / 2);// 3,104 (194 * 16)
static constexpr int Q4_EXP4_HALF_STRIDE     = 3264; // 204 * 16 B (E <= 160)
static constexpr int Q4_EXP4_BLK_STRIDE      = Q4_EXP4_HALF_STRIDE * 2;              // 6,528 B (408 * 16 B)
static constexpr int Q4_EXP4_MAX_ESC_INLINE  = Q4_EXP4_HALF_STRIDE - Q4_EXP4_ESC_OFF;// 160 B
static constexpr int Q4_EXP4_DMA_HALF_STRIDE = 4128; // 258 * 16 B (32 B hdr + 4,096 B raw fallback)
static constexpr int Q4_EXP4_DMA_BLK_STRIDE  = Q4_EXP4_DMA_HALF_STRIDE * 2;          // 8,256 B (516 * 16 B)

// ============================================================================
// Per-Layer Device State (All Plain Pointers — 100% CUDA Graph Safe!)
// ============================================================================
struct Q4TieredLayerDev {
    // GPU KV Slab pointers for this single QSA layer (indexed by [gpu_blk * 4 + tok_off])
    __nv_bfloat16* kv_k_bf16 = nullptr;
    __nv_bfloat16* kv_v_bf16 = nullptr;
    uint8_t*       kv_k_fp4  = nullptr;
    uint8_t*       kv_k_sf   = nullptr;
    uint8_t*       kv_v_fp4  = nullptr;
    uint8_t*       kv_v_sf   = nullptr;
    bool           is_bf16_kv = false;

    // Unified GPU KV Slab Block Layout (all in 4-token blocks):
    //   [0 .. hot_cap - 1]                              : GPU Hot Block Pool
    //   [overflow_blk_base .. + overflow_cap - 1]       : Transient Overflow / E2 Prefill Bypass Ring
    //   [tail_blk_base .. + max_mamba_slots - 1]        : Per-Mamba-Slot Active Open Tail (0..3 tokens)
    //   [verify_blk_base .. + max_slots * 3 - 1]        : Per-Req-Slot Verify W=8 Staging (3 blocks = 12 tok)
    int32_t        hot_cap           = 0;
    int32_t        decode_hot_cap    = 0; // E3 hard decode partition (7/8 of hot_cap)
    int32_t        overflow_blk_base = 0;
    int32_t        overflow_cap      = 0;
    int32_t        tail_blk_base     = 0;
    int32_t        verify_blk_base   = 0;
    int32_t        slab_blks         = 0;
    int32_t        dummy_req_slot    = -1;

    // O(1) Direct Block Directory: dir[host_gid] -> hot_slot (or DIR_INVALID / DIR_CLAIMED / DIR_OVERFLOW_BIT|ov)
    uint32_t*      dir               = nullptr; // [max_host_blocks]
    int32_t        max_host_blocks   = 0;

    // Hot Slot Metadata [hot_cap]
    int32_t*       slot_owner_gid    = nullptr;
    uint32_t*      slot_pin_step     = nullptr;
    uint8_t*       slot_freq         = nullptr;
    int32_t*       slot_owner_req    = nullptr;
    uint32_t*      clock_hand        = nullptr; // [1]
    int32_t*       req_hot_counts    = nullptr; // [max_slots]

    // Host L2 Full Committed History for this layer
    uint8_t*       d_host_kv_uva     = nullptr; // S1/S3a UVA device pointer
    uint8_t*       d_host_raw_ov_uva = nullptr; // S3a UVA raw overflow (per half = 4,096 B)
    uint32_t*      d_raw_ov_alloc_ctr = nullptr;
    int32_t        raw_ov_cap        = 0;       // in 4,096 B halves
    uint8_t*       h_host_kv         = nullptr; // Host pointer (all tiered modes)
    uint8_t*       h_host_raw_ov     = nullptr; // Host raw overflow halves (S3a/S3b)
    uint32_t       h_raw_ov_alloc_ctr = 0;
};

// Shared Scratch across all 10 QSA layers (all preallocated statically — 100% CUDA Graph safe!)
struct Q4TieredScratchDev {
    uint32_t*      step_counter      = nullptr; // [1]
    uint32_t*      num_misses        = nullptr; // [1]
    uint32_t*      num_hits          = nullptr; // [1]
    uint32_t*      num_evicts        = nullptr; // [1]
    uint32_t*      num_overflows     = nullptr; // [1]
    uint32_t*      ov_cursor         = nullptr; // [1]
    int32_t*       miss_gids         = nullptr; // [max_misses]
    int32_t*       miss_req_slots    = nullptr; // [max_misses]
    int32_t*       miss_dst_slots    = nullptr; // [max_misses]
    int32_t        max_misses        = 0;

    // 64-bit cumulative telemetry [12]:
    //   [0]=hits, [1]=misses, [2]=evicts, [3]=overflows, [4]=h2d_bytes, [5]=d2h_bytes,
    //   [6]=comp_halves, [7]=raw_fallbacks, [8]=comp_bytes, [9]=pref_issued, [10]=pref_hits
    uint64_t*      cum_stats         = nullptr;

    // S2/S3b DMA Bounce buffers
    uint8_t*       h_dma_bounce      = nullptr;
    uint8_t*       d_dma_bounce      = nullptr;
    uint32_t*      h_dma_offsets     = nullptr; // [max_misses] (K-half offset; V-half follows immediately or packed!)
    uint32_t*      d_dma_offsets     = nullptr; // [max_misses]
    int32_t*       h_miss_gids       = nullptr; // [max_misses]
    uint32_t*      h_num_misses      = nullptr; // [1]
    size_t         dma_bounce_bytes  = 0;

    // DMA commit staging for Batched Decode/Verify (10 layers x B x 2 completed blocks)
    int32_t*       d_dma_commit_gids = nullptr; // [10 * max_slots * 2]
    int32_t*       h_dma_commit_gids = nullptr; // [10 * max_slots * 2]

    // S4 Cross-Layer Predictive Prefetch State
    int32_t*       last_topk_gids    = nullptr; // [10, max_slots, 512]
    int32_t*       last_topk_cnt     = nullptr; // [10, max_slots]
    int32_t*       pref_gids         = nullptr; // [512]
    int32_t*       pref_req_slots    = nullptr; // [512]
    uint32_t*      pref_cnt          = nullptr; // [1]
    int32_t        max_pref_reqs     = 0;

    // Per-layer device array [10] for single-launch 10-layer ops (invalidate / commit / clone / index pack)
    Q4TieredLayerDev* d_layers       = nullptr;
};

// ============================================================================
// CUDA Kernel Launchers (implemented in engine/kernels/sm89/qwen4_tiered_kv_sm89.cu)
// ============================================================================

void qwen4_tiered_reset_layer_sm89(const Q4TieredLayerDev& ld, cudaStream_t s);

void qwen4_tiered_invalidate_pages_sm89(
    const Q4TieredLayerDev* d_layers_10,
    const int32_t* d_host_pages,
    int num_pages,
    cudaStream_t s
);

void qwen4_tiered_decay_freq_sm89(const Q4TieredLayerDev& ld, cudaStream_t s);

// Phase 1 (Prefill): Pin hits & deduplicate misses across topk_blocks [T, 512] (or dense 0..end_blk-1) + local chunk blocks
void qwen4_tiered_pin_collect_prefill_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const int32_t* topk_blocks,   // [T, 512] or nullptr (dense <= 2048)
    const int32_t* pt_row,        // [max_pages_per_req] or nullptr (identity)
    int req_slot, int past_len, int T,
    int evict_policy,
    cudaStream_t s
);

// Phase 1 (Batched Decode / Verify / Ragged): Pin hits & deduplicate misses across B requests
void qwen4_tiered_pin_collect_batched_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const int32_t* topk_blocks,   // [B*W, 512] or nullptr (dense <= 2048)
    const int32_t* kv_page_table, // [max_slots, max_pages_per_req] or nullptr
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_past_lens,   // pre-step past_len[b] (or end_len[b] for ragged)
    int B, int W, int max_total_len,
    int evict_policy,
    bool is_ragged,
    const int32_t* d_cu_seqlens,  // [B+1] when is_ragged
    cudaStream_t s
);

// Phase 2a (S1 / S3a UVA): Static-grid GPU victim alloc + coalesced UVA fetch / EXP4-EX decompress (CUDA Graph safe!)
void qwen4_tiered_alloc_fetch_uva_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    int max_grid_blocks,
    int active_batch_size,
    int evict_policy,
    bool is_comp,
    bool is_prefill,
    cudaStream_t s
);

// Phase 2b (S2 / S3b DMA): Victim alloc + unpack from DMA bounce
void qwen4_tiered_alloc_victims_only_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    int active_batch_size,
    int evict_policy,
    bool is_prefill,
    cudaStream_t s
);

void qwen4_tiered_unpack_dma_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const uint8_t* d_bounce,
    const uint32_t* d_dma_offsets,
    int num_misses,
    bool is_comp,
    uint64_t exact_h2d_bytes,
    cudaStream_t s
);

// Phase 3 (Prefill): Populate 1D d_tiered_pt_row[b] = gpu_slab_blk for active blocks + open tail
void qwen4_tiered_build_phys_pt_prefill_sm89(
    const Q4TieredLayerDev& ld,
    const int32_t* topk_blocks,
    const int32_t* pt_row,
    int32_t* d_tiered_pt_row,
    int mamba_slot, int past_len, int T,
    cudaStream_t s
);

// Phase 3 (Batched Decode/Verify/Ragged): Populate d_tiered_pt_all[rs, b] = gpu_slab_blk for active blocks
void qwen4_tiered_build_phys_pt_batched_sm89(
    const Q4TieredLayerDev& ld,
    const int32_t* topk_blocks,
    const int32_t* kv_page_table,
    int32_t* d_tiered_pt_all,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    int B, int W, int max_total_len,
    bool is_ragged,
    const int32_t* d_cu_seqlens,
    cudaStream_t s
);

void qwen4_tiered_clear_overflow_dir_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    cudaStream_t s
);

// Commit newly completed 4-token blocks during Single-Seq Prefill + save open tail to tail_blk_base
void qwen4_tiered_commit_prefill_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const __nv_bfloat16* qsa_k,   // [T, 512]
    const __nv_bfloat16* qsa_v,   // [T, 512]
    int T, int past_len, int req_slot, int mamba_slot,
    const int32_t* pt_row,
    bool write_uva, bool is_comp, bool fp4_fake_quant,
    uint8_t* d_dma_out,
    int evict_policy,
    cudaStream_t s
);

// Stage open tail (0..3 tokens) into verify_blk_base[rs*3 + 0] AND map d_tiered_pt_all[rs, comm_blk+0..2]
// so qsa_kv_store_paged_batched_sm89 runs 100% UNCHANGED!
void qwen4_tiered_stage_tail_verify_sm89(
    const Q4TieredLayerDev& ld,
    int32_t* d_tiered_pt_all,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    int B,
    cudaStream_t s
);

// Commit accepted tokens across ALL 10 QSA layers after Decode W=1, Verify W=8, OR Tree Verify!
// Flush every newly completed 4-token block to GPU Hot Pool + Host L2 and update tail_blk_base[ms]!
void qwen4_tiered_commit_verify_all_layers_sm89(
    const Q4TieredLayerDev* d_layers_10,
    const Q4TieredScratchDev& sc,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_accept_lens, // nullptr when W==1 (commits 1 token)
    const int32_t* kv_page_table,
    int max_pages_per_req,
    int B, int W, int max_slots,
    bool is_bf16_kv, bool write_uva, bool is_comp,
    uint8_t* d_dma_out,           // [10 * B * 2 * rec_stride] when !write_uva
    int32_t* d_dma_gids,          // [10 * B * 2] when !write_uva
    int evict_policy,
    const sm89::TreeVerifyState* tree_state,
    cudaStream_t s
);

// Commit newly completed 4-token blocks during Ragged Batched Short Prefill + save open tails
void qwen4_tiered_commit_ragged_sm89(
    const Q4TieredLayerDev& ld,
    const Q4TieredScratchDev& sc,
    const __nv_bfloat16* qsa_k,   // [total_M, 512]
    const __nv_bfloat16* qsa_v,   // [total_M, 512]
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_cu_seqlens,  // [B+1]
    const int32_t* kv_page_table,
    int max_pages_per_req,
    int B, int max_new_blks_per_req,
    bool write_uva, bool is_comp, bool fp4_fake_quant,
    uint8_t* d_dma_out,
    int32_t* d_dma_gids,          // [B * max_new_blks_per_req]
    int evict_policy,
    cudaStream_t s
);

// Clone open tail block across all 10 QSA layers (called by clone_mamba_state)
void qwen4_tiered_clone_tail_sm89(
    const Q4TieredLayerDev* d_layers_10,
    int src_mamba_slot, int dst_mamba_slot,
    bool is_bf16_kv,
    cudaStream_t s
);

// S4 Cross-Layer Predictive Prefetch (overlapped with 3 GDN+MoE layers!)
void qwen4_tiered_record_topk_hist_sm89(
    const Q4TieredScratchDev& sc,
    int qsa_layer,
    const int32_t* topk_blocks,   // [B*W, 512]
    const int32_t* kv_page_table,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_past_lens,
    int B, int W,
    cudaStream_t s
);

void qwen4_tiered_prefetch_next_uva_sm89(
    const Q4TieredLayerDev& next_ld,
    const Q4TieredScratchDev& sc,
    int next_qsa_layer,
    const int32_t* d_req_slots,
    int B, int max_pref, bool is_comp,
    cudaStream_t pref_stream
);

// L3 NVMe (S5) helpers: pack/unpack 10-layer IndexPool pages + batch EXP4-EX encode/decode
void qwen4_tiered_pack_idx_pages_sm89(
    const uint8_t* idx_comp_k_fp8, // [10, max_kv_pages, 128]
    const float*   idx_comp_k_s,   // [10, max_kv_pages]
    int max_kv_pages,
    const int32_t* d_page_ids,
    int num_pages,
    uint8_t* d_out_idx_144,        // [num_pages, 10, 144] (128B fp8 + 4B f32 + 12B pad)
    cudaStream_t s
);

void qwen4_tiered_unpack_idx_pages_sm89(
    uint8_t* idx_comp_k_fp8,
    float*   idx_comp_k_s,
    int max_kv_pages,
    const int32_t* d_page_ids,
    int num_pages,
    const uint8_t* d_in_idx_144,
    cudaStream_t s
);

// Standalone batch EXP4-EX encode/decode (for NVMe export/import & unit tests)
void qwen4_exp4_encode_batch_sm89(
    const __nv_bfloat16* d_src_kv, // [N, 2, 2048] (K then V halves)
    uint8_t* d_dst_slots,          // [N, Q4_EXP4_BLK_STRIDE]
    uint8_t* d_raw_ov,
    uint32_t* d_raw_ov_ctr,
    int32_t raw_ov_cap,
    uint64_t* d_out_stats_3,       // optional [3]: {total_bytes, fallbacks, total_esc}
    int N,
    cudaStream_t s
);

void qwen4_exp4_decode_batch_sm89(
    const uint8_t* d_src_slots,    // [N, Q4_EXP4_BLK_STRIDE]
    const uint8_t* d_raw_ov,
    __nv_bfloat16* d_dst_kv,       // [N, 2, 2048]
    int N,
    cudaStream_t s
);

} // namespace magnon::kv
