#pragma once
// Magnon Model-Agnostic Tiered Sparse KV Cache Architecture (1M+ Context)
// Based on KV-1M-Plan.md:
//   - Decouples full-history GPU IndexPool (small, 100% GPU-resident) from Main KV Store
//   - L1 GPU Hot Group Pool (per-layer independent, O(1) direct directory, 0-sync CUDA-Graph UVA)
//   - L2 Host RAM Full Committed History (Raw 4,608B OR Lossless EXP4-EX Compressed BF16)
//   - L3 NVMe Cold Prefixes & Paused Sessions (managed by Rust scheduler, never on decode hot path)
//   - Supports 3 Contention/Eviction Policies (E1 Global LRU, E2 Freq-Decay + Prefill Bypass, E3 Fair Quota QoS)
//   - Supports Cross-Layer Predictive Prefetch (overlapped with intermediate SWA/GDN/MoE layers)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace magnon::kv {

// ============================================================================
// Architecture & Policy Enums (match c_api.h MagnonKvArch / MagnonKvEvictPolicy)
// ============================================================================
enum class TieredKvArch : int32_t {
    FullGpu       = 0, // S0: Baseline coupled GPU KV + IndexPool
    TieredUvaRaw  = 1, // S1: GPU Index + Hot Pool + Pinned UVA Raw 4,608B BF16
    TieredDmaRaw  = 2, // S2: GPU Index + Hot Pool + Unpinned THP Host RAM + CPU-Aggregated DMA Raw
    TieredUvaComp = 3, // S3a: GPU Index + Hot Pool + Pinned UVA Lossless EXP4-EX + GPU Warp Decompress
    TieredDmaComp = 4, // S3b: GPU Index + Hot Pool + Unpinned THP CPU-DMA Lossless EXP4-EX + GPU Warp Decompress
};

enum class EvictPolicy : int32_t {
    GlobalLru       = 0, // E1: Per-layer Clock/LRU (pin-protected)
    FreqDecayBypass = 1, // E2: 4-bit Frequency+Decay + Prefill Streaming Bypass into transient storage
    FairQuotaQos    = 2, // E3: Per-request minimum working-set floor + Prefill/Decode hard partition
};

inline bool is_tiered_arch(TieredKvArch a) { return a != TieredKvArch::FullGpu; }
inline bool is_uva_arch(TieredKvArch a) {
    return a == TieredKvArch::TieredUvaRaw || a == TieredKvArch::TieredUvaComp;
}
inline bool is_comp_arch(TieredKvArch a) {
    return a == TieredKvArch::TieredUvaComp || a == TieredKvArch::TieredDmaComp;
}

// ============================================================================
// Hy4.1-flash Exact Group Geometry & Lossless EXP4-EX Format Constants
// ============================================================================
static constexpr int HY4_GRP_TOKENS       = 4;
static constexpr int HY4_TOK_DIM          = 576;   // 512 c_kv + 64 k_pe
static constexpr int HY4_GRP_ELEMS        = HY4_GRP_TOKENS * HY4_TOK_DIM; // 2,304 BF16 elements
static constexpr int HY4_GRP_RAW_BYTES    = HY4_GRP_ELEMS * 2;            // 4,608 B exact
static constexpr int HY4_GRP_RAW_U4       = HY4_GRP_RAW_BYTES / 16;       // 288 uint4

// EXP4-EX Lossless 4-token BF16 Group Format (100% Bit-Exact):
//   [0 .. 31]       : 32 B Header (flag, total_bytes, tok_esc_off[4], total_esc, lut[15], pad)
//   [32 .. 2335]    : 2,304 B verbatim sign+mantissa bytes (4 tokens x 576 B)
//   [2336 .. 3487]  : 1,152 B 4-bit exponent codes (4 tokens x 288 B; 0..14=LUT, 15=escape)
//   [3488 .. 3488+E]: E escape raw 8-bit exponent bytes (padded to 16 B)
// UVA reads a fixed 3,648 B slot. DMA packs only the aligned payload.
static constexpr int EXP4_HDR_BYTES       = 32;
static constexpr int EXP4_SM_OFF          = EXP4_HDR_BYTES;                       // 32
static constexpr int EXP4_NIB_OFF         = EXP4_SM_OFF + HY4_GRP_ELEMS;          // 2,336
static constexpr int EXP4_ESC_OFF         = EXP4_NIB_OFF + (HY4_GRP_ELEMS / 2);   // 3,488
static constexpr int EXP4_SLOT_STRIDE     = 3648; // 228 * 16 B (1.263x host RAM compression; up to 160 escapes/group)
static constexpr int EXP4_DMA_RAW_STRIDE  = 4640; // 290 * 16 B (32 B hdr + 4,608 B raw fallback in DMA bounce)
static constexpr int EXP4_MAX_ESC_INLINE  = EXP4_SLOT_STRIDE - EXP4_ESC_OFF;      // 160 B
static constexpr uint8_t EXP4_FLAG_COMP   = 0xA1u;
static constexpr uint8_t EXP4_FLAG_RAW    = 0x00u; // Stored verbatim 4,608 B in raw overflow pool!
static constexpr uint32_t PIN_PREFETCHED  = 0xFFFFFFFEu; // Marks speculatively prefetched slot for hit accounting

struct alignas(16) Exp4GroupHeader {
    uint8_t  flag;            // EXP4_FLAG_COMP (0xA1) or EXP4_FLAG_RAW (0x00 -> use overflow_idx)
    uint8_t  rsv0;
    uint16_t total_bytes;     // exact compressed bytes (16B-aligned, <= EXP4_SLOT_STRIDE)
    uint16_t tok_esc_off[4];  // start offset in esc[] for each token 0..3
    uint16_t total_esc;       // total escape bytes across 4 tokens
    uint8_t  lut[15];         // Top-15 most frequent 8-bit BF16 exponents
    uint8_t  rsv1;            // padding to 30 B
    uint16_t rsv2;            // padding to 32 B
    // When flag == EXP4_FLAG_RAW, overflow slot index is stored at bytes [4..7] (aliasing tok_esc_off[0..1])!
};
static_assert(sizeof(Exp4GroupHeader) == EXP4_HDR_BYTES, "Exp4GroupHeader must be 32 B");

// Directory special sentinel values (uint32_t per (layer, host_gid))
static constexpr uint32_t DIR_INVALID          = 0xFFFFFFFFu;
static constexpr uint32_t DIR_CLAIMED          = 0xFFFFFFFEu;
static constexpr uint32_t DIR_OVERFLOW_BIT     = 0x80000000u; // bit 31 = in shared transient storage
static constexpr uint32_t DIR_SLOT_MASK        = 0x7FFFFFFFu;
enum Hy4TieredError : uint32_t {
    HY4_QUEUE_FULL = 1, HY4_TRANSIENT_FULL = 2, HY4_BAD_MAPPING = 4, HY4_RAW_FULL = 8
};
// One row can require 511 historical groups plus a complete current group.
static constexpr int HY4_GROUPS_PER_ROW = 512;

// ============================================================================
// Device-Side Per-Layer Tiered State (All Plain Pointers — 100% CUDA Graph Safe!)
// ============================================================================
struct Hy4TieredLayerDev {
    // Unified contiguous GPU KV slab for this layer:
    //   [0 .. hot_cap*4 - 1]                              : GPU Hot Group Pool (hot_cap groups x 4 tokens)
    //   [tail_tok_base .. tail_tok_base + max_states*4-1] : Active Open Tail (max_state_slots x 4 tokens)
    //   [verify_tok_base .. verify_tok_base + max_ver*8-1]: Speculative W=8 Verify Staging (uncommitted!)
    //   [overflow_tok_base .. + overflow_cap*4 - 1]       : shared transient storage, relative to this slab
    __nv_bfloat16* dsa_kv_slab     = nullptr;
    int32_t        hot_cap         = 0; // total GPU hot groups for this layer
    int32_t        decode_hot_cap  = 0; // decode-reserved hot groups (E3 partition; == hot_cap for E1/E2)
    int32_t        tail_tok_base   = 0; // in tokens (= hot_cap * 4)
    int32_t        verify_tok_base = 0; // in tokens
    int32_t        overflow_tok_base = 0; // in tokens
    int32_t        overflow_cap    = 0; // in groups

    // O(1) Direct Group Directory: dir[host_gid] -> hot_slot (or DIR_INVALID / DIR_CLAIMED / DIR_OVERFLOW_BIT|ov)
    uint32_t*      dir             = nullptr; // [max_host_groups]
    int32_t        max_host_groups = 0;

    // Hot Slot Metadata (indexed by hot_slot in [0 .. hot_cap - 1])
    int32_t*       slot_owner_gid  = nullptr; // [hot_cap] (-1 = free)
    uint32_t*      slot_pin_step   = nullptr; // [hot_cap] (== cur_step => strictly un-evictable!)
    uint8_t*       slot_freq       = nullptr; // [hot_cap] (4-bit saturating freq for E2/E3; 0=cold/probation)
    int32_t*       slot_owner_req  = nullptr; // [hot_cap] (req_slot owner for E3 fair quota accounting)
    uint32_t*      clock_hand      = nullptr; // [1] atomic rotating clock/victim hand
    int32_t*       req_hot_counts  = nullptr; // [max_req_slots] E3 per-request resident count in this layer

    // Host L2 Full Committed History for this layer
    //   - S1 UVA Raw:  d_host_kv_uva points to [max_host_groups * 4608] mapped host memory
    //   - S3 UVA Comp: d_host_kv_uva points to [max_host_groups * EXP4_SLOT_STRIDE] mapped host memory
    //                  d_host_raw_ov_uva points to [raw_ov_cap * 4608] mapped raw overflow pool
    //   - S2/S3 DMA:   h_host_kv points to unpinned THP mmap host memory (CPU gather -> pinned bounce -> H2D)
    uint8_t*       d_host_kv_uva       = nullptr;
    uint8_t*       d_host_raw_ov_uva   = nullptr;
    uint8_t*       h_host_kv           = nullptr;
    uint8_t*       h_host_raw_ov       = nullptr;
    uint32_t*      d_raw_ov_alloc_ctr  = nullptr; // [1] atomic overflow slot allocator
    int32_t        raw_ov_cap          = 0;
    uint32_t*      raw_slot_by_gid     = nullptr; // [max_host_groups] slot+1, zero if compressed/free
    uint32_t*      raw_owner           = nullptr; // [raw_ov_cap] gid+1, zero if unused
    uint32_t*      error_flags         = nullptr; // sticky until the API call completes
};

// Shared Scratch for 3-Phase Tiered Resolution (reused across all 12 DSA layers sequentially)
struct Hy4TieredScratchDev {
    int32_t*       miss_gids       = nullptr; // [max_misses] unique missing host_gids
    int32_t*       miss_req_slots  = nullptr; // [max_misses] originating req_slot (for E3 fair quota)
    int32_t*       miss_dst_slots  = nullptr; // [max_misses] assigned GPU hot/overflow slot (bit 31 = overflow)
    uint32_t*      num_misses      = nullptr; // [1] GPU atomic counter
    uint32_t*      num_hits        = nullptr; // [1] GPU atomic counter (per-call hits)
    uint32_t*      num_evicts      = nullptr; // [1] GPU atomic counter
    uint32_t*      num_overflows   = nullptr; // [1] GPU atomic counter
    uint32_t*      ov_cursor       = nullptr; // [1] next transient slot
    uint32_t*      step_counter    = nullptr; // [1] monotonically increasing GPU step counter (graph-safe!)
    int32_t        max_misses      = 0;
    uint32_t*      error_flags     = nullptr;
    bool           trace_stats     = false;
    uint64_t*      phase_stats     = nullptr;

    // Cumulative GPU-side telemetry counters (64-bit, read back on get_stats / metrics)
    // [0]=hits, [1]=misses, [2]=evictions, [3]=overflows, [4]=pcie_h2d_bytes, [5]=pcie_d2h_bytes,
    // [6]=comp_encoded_groups, [7]=comp_raw_fallbacks, [8]=comp_encoded_bytes, [9]=prefetch_issued, [10]=prefetch_hits
    // [11]=unique hits, [12]=group references (trace only), [13]=max misses, [14]=max transient, [15]=resolves
    uint64_t*      cum_stats       = nullptr; // [16]

    // DMA bounce buffers (for S2/S3-DMA CPU-aggregated transfer & Prefill D2H commits)
    uint8_t*       d_dma_bounce    = nullptr; // device bounce (e.g. 32 MiB, or aliased to phase_slab)
    uint8_t*       h_dma_bounce    = nullptr; // pinned host bounce (32 MiB)
    uint32_t*      d_dma_offsets   = nullptr; // [max_misses] byte offsets into d_dma_bounce (for variable-len S3b!)
    uint32_t*      h_dma_offsets   = nullptr; // pinned host copy
    int32_t*       h_miss_gids     = nullptr; // pinned host copy of miss_gids
    uint32_t*      h_num_misses    = nullptr; // pinned host copy of num_misses
    size_t         dma_bounce_bytes = 0;

    // S4 Cross-layer predictive prefetch buffers (12 layers x max_prefetch_groups)
    int32_t*       last_topk_gids  = nullptr; // [12, max_pref_reqs, 512] previous step's topk host_gids
    int32_t*       last_topk_cnt   = nullptr; // [12, max_pref_reqs]
    int32_t*       pref_cand_gids  = nullptr; // [max_pref_per_layer]
    uint32_t*      pref_cand_cnt   = nullptr; // [1]
    int32_t        max_pref_reqs   = 0;
    int32_t        max_pref_per_layer = 256;
};

// ============================================================================
// SM120 Tiered KV & Lossless EXP4-EX Kernel API (engine/kernels/sm120/hy4_tiered_kv_sm120.cu)
// ============================================================================

// Initialize/reset per-layer directory & slot metadata
void hy4_tiered_layer_reset_sm120(const Hy4TieredLayerDev& ld, cudaStream_t stream);

// Invalidate freed host pages across ALL 12 DSA layers (prevents stale hits on page reuse!)
void hy4_tiered_invalidate_pages_sm120(
    const Hy4TieredLayerDev* d_layers_12, // device array [12]
    const int32_t* d_host_pages,          // [num_pages]
    int num_pages,
    cudaStream_t stream
);

// Single-request prefill only. Counts distinct nonresident logical groups
// without pinning slots or mutating the directory. Result in sc.num_misses.
void hy4_tiered_count_prefill_misses_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc,
    const int32_t* logical, const int32_t* lengths, int stride,
    const int32_t* page_table_row, int committed, int rows, cudaStream_t stream
);

// Phase 1: Pin all GPU Hot Pool hits across R rows & O(1) lock-free deduplicate unique missing host_gids!
// Also handles E2 frequency increment & E3 fair-quota accounting.
void hy4_tiered_pin_and_collect_sm120(
    const Hy4TieredLayerDev& ld,
    const Hy4TieredScratchDev& sc,
    const int32_t* logical_tok_pos,  // [R, topk_stride]
    const int32_t* topk_lens,        // [R]
    int topk_stride,
    const int32_t* page_table,       // [max_reqs, max_pages_per_req]
    int max_pages_per_req,
    const int32_t* row_req_slots,    // [R]
    const int32_t* row_committed_len,// [R] committed seq_len for each row (or nullptr => use scalar_committed_len)
    int scalar_committed_len,
    int R,
    int evict_policy,
    bool is_prefill,
    cudaStream_t stream
);

// Phase 2a (S1 / S3a UVA): Pure GPU victim allocation + UVA direct fetch (Raw or EXP4-EX GPU Decompress)!
// 100% static launch shape -> CUDA Graph safe, ZERO host sync!
void hy4_tiered_alloc_and_fetch_uva_sm120(
    const Hy4TieredLayerDev& ld,
    const Hy4TieredScratchDev& sc,
    int max_grid_blocks,             // static grid bound (e.g. 256 or 512)
    int active_batch_size,           // B (for E3 per-request quota = decode_hot_cap / B)
    int evict_policy,
    bool is_compressed,              // false = S1 Raw 4608B, true = S3a EXP4-EX Decompress
    bool is_prefill,                 // true => E2/E3 prefill bypass into overflow/prefill partition
    cudaStream_t stream
);

// Phase 2b (S2 / S3b DMA):
//   Step 1: GPU allocates victim hot/overflow slots for the unique misses (records miss_dst_slots)
//   Step 2: CPU gathers miss_gids from unpinned THP host RAM -> h_dma_bounce -> H2D d_dma_bounce
//   Step 3: GPU unpacks (Raw or EXP4-EX Decompress) from d_dma_bounce -> assigned GPU slots!
void hy4_tiered_alloc_victims_only_sm120(
    const Hy4TieredLayerDev& ld,
    const Hy4TieredScratchDev& sc,
    int active_batch_size,
    int evict_policy,
    bool is_prefill,
    cudaStream_t stream
);

void hy4_tiered_unpack_dma_sm120(
    const Hy4TieredLayerDev& ld,
    const Hy4TieredScratchDev& sc,
    const uint8_t* d_bounce,         // packed raw (4608B/grp) or variable-len EXP4-EX via d_dma_offsets
    const uint32_t* d_dma_offsets,   // optional [num_misses] byte offsets (used when is_compressed=true)
    int num_misses,
    bool is_compressed,
    uint64_t total_dma_bytes,        // exact PCIe H2D bytes transferred (for telemetry)
    cudaStream_t stream
);

// Clear ephemeral overflow directory entries after attention finishes
void hy4_tiered_clear_overflow_dir_sm120(
    const Hy4TieredLayerDev& ld,
    const Hy4TieredScratchDev& sc,
    cudaStream_t stream
);

// Phase 3: Expand logical_tok_pos[R, 2048] -> physical dsa_kv_slab_ token slots[R, 2048]!
// Handles committed history (Hot/Overflow), open active tail (TAIL_BASE), and Verify W=8 (VERIFY_BASE)!
void hy4_tiered_remap_slots_sm120(
    const Hy4TieredLayerDev& ld,
    const int32_t* logical_tok_pos,   // [R, topk_stride]
    const int32_t* topk_lens,         // [R]
    int topk_stride,
    const int32_t* page_table,
    int max_pages_per_req,
    const int32_t* row_req_slots,     // [R]
    const int32_t* row_state_slots,   // [R] (or nullptr => scalar_state_slot)
    int scalar_state_slot,
    const int32_t* row_committed_len, // [R] (or nullptr => scalar_committed_len)
    int scalar_committed_len,
    int32_t* out_phys_slots,          // [R, topk_stride]
    int R,
    int W_verify,                     // 0 for Prefill/Decode/DFly, 8 for Verify W=8
    cudaStream_t stream,
    int row_base = 0
);

// Commit newly completed 4-token groups from Prefill linear buffer / Decode tail / Verify W=8 accepted tokens:
//   - Writes into GPU Hot Pool (pinning in dir[host_gid]) AND into Host L2 (UVA Raw/EXP4-EX or D2H bounce)!
void hy4_tiered_commit_prefill_groups_sm120(
    const Hy4TieredLayerDev& ld,
    const Hy4TieredScratchDev& sc,
    const __nv_bfloat16* d_new_kv,    // [T, 576] freshly rotated KV for this chunk
    int T, int past_len, int req_slot, int state_slot,
    const int32_t* page_table_row,
    bool write_uva,                   // true => write directly to d_host_kv_uva; false => write to d_dma_out
    bool is_compressed,               // true => EXP4-EX encode on GPU!
    uint8_t* d_dma_out,               // optional contiguous GPU staging for DMA D2H [num_groups * stride]
    int evict_policy,
    cudaStream_t stream
);

void hy4_tiered_commit_decode_w1_sm120(
    const Hy4TieredLayerDev& ld,
    const Hy4TieredScratchDev& sc,
    const int32_t* d_past_lens,       // [B] (length BEFORE this 1 token)
    const int32_t* d_req_slots,       // [B]
    const int32_t* d_state_slots,     // [B]
    const int32_t* page_table,
    int max_pages_per_req,
    int B,
    bool write_uva,
    bool is_compressed,
    uint8_t* d_dma_out,               // [B * stride] optional D2H staging
    int32_t* d_dma_gids,              // [B] host_gid (-1 if no group completed for req b)
    int evict_policy,
    cudaStream_t stream
);

void hy4_tiered_commit_verify_w8_sm120(
    const Hy4TieredLayerDev& ld,
    const Hy4TieredScratchDev& sc,
    const int32_t* d_past_lens,       // [B]
    const int32_t* d_req_slots,       // [B]
    const int32_t* d_state_slots,     // [B]
    const int32_t* d_num_accepted,    // [B] (1..8, extracted from Hy4VerifyOut or passed via stride)
    int num_acc_byte_stride,          // sizeof(Hy4VerifyOut) so we can read Hy4VerifyOut::num_accepted directly!
    const int32_t* page_table,
    int max_pages_per_req,
    int B, int W,
    bool write_uva,
    bool is_compressed,
    uint8_t* d_dma_out,               // [B * 2 * stride] (at most 2 groups complete per W=8 step!)
    int32_t* d_dma_gids,              // [B * 2] host_gid (-1 if unused)
    int evict_policy,
    cudaStream_t stream
);

// S4 Cross-Layer Predictive Prefetch (runs on background copy_stream while GPU runs intermediate SWA/MoE layers!)
void hy4_tiered_record_topk_history_sm120(
    const Hy4TieredScratchDev& sc,
    int dsa_layer,
    const int32_t* logical_tok_pos,   // [R, topk_stride]
    const int32_t* topk_lens,         // [R]
    int topk_stride,
    const int32_t* page_table,
    int max_pages_per_req,
    const int32_t* d_req_slots,       // [B]
    const int32_t* d_past_lens,       // [B]
    int B, int row_stride,            // 1 for W=1, 8 for W=8 (records anchor/last row per req)
    cudaStream_t stream
);

void hy4_tiered_prefetch_next_layer_uva_sm120(
    const Hy4TieredLayerDev& next_ld,
    const Hy4TieredScratchDev& sc,
    int next_dsa_layer,
    const int32_t* d_req_slots,       // [B]
    int B,
    int max_prefetch_groups,          // bounded quota (e.g. 64..256)
    bool is_compressed,
    cudaStream_t stream
);

// Standalone EXP4-EX encode/decode wrappers (for unit tests, micro-benchmarks, and L3 NVMe pack/unpack!)
void hy4_exp4_encode_batch_sm120(
    const __nv_bfloat16* d_raw_groups, // [N, 2304]
    uint8_t*             d_comp_slots, // [N, EXP4_SLOT_STRIDE]
    uint8_t*             d_raw_ov,     // [ov_cap, 4608]
    uint32_t*            d_ov_ctr,     // [1] reset before encoding, reject output if > ov_cap
    int32_t              ov_cap,
    uint64_t*            d_stats_out,  // optional [4]: encoded_cnt, raw_fallback_cnt, total_comp_bytes, total_esc_sum
    int                  N,
    cudaStream_t         stream
);

void hy4_exp4_decode_batch_sm120(
    const uint8_t*       d_comp_slots, // [N, EXP4_SLOT_STRIDE]
    const uint8_t*       d_raw_ov,     // [ov_cap, 4608]
    __nv_bfloat16*       d_raw_groups, // [N, 2304]
    int                  N,
    cudaStream_t         stream
);

// Periodic frequency decay for E2/E3 (shifts slot_freq >>= 1 across layer)
void hy4_tiered_decay_freq_sm120(const Hy4TieredLayerDev& ld, cudaStream_t stream);

// Gather [B] rows of DFly2.1 logical target_topk[max_state_slots, 2048] & tlen[max_state_slots] by d_state_slots[B]
void hy4_tiered_gather_dfly_topk_sm120(
    const int32_t* src_topk_table, // [max_state_slots, 2048]
    const int32_t* src_tlen_table, // [max_state_slots]
    const int32_t* d_state_slots,  // [B]
    int32_t*       dst_topk,       // [B, 2048]
    int32_t*       dst_tlen,       // [B]
    int B, cudaStream_t stream
);

// Batched 12L IndexPool pack/unpack for L3 NVMe page export/import (6,336 B/page across 12 layers)
void hy4_tiered_pack_idx_pages_sm120(
    void* const* d_ik_ptrs_12,     // [12] uint8_t* [num_pages, 4, 128]
    void* const* d_is_ptrs_12,     // [12] float*   [num_pages, 4]
    const int32_t* d_page_ids,     // [num_pages]
    uint8_t*       d_packed_out,   // [num_pages * 6336]
    int num_pages, cudaStream_t stream
);

void hy4_tiered_unpack_idx_pages_sm120(
    void* const* d_ik_ptrs_12,
    void* const* d_is_ptrs_12,
    const int32_t* d_page_ids,
    const uint8_t* d_packed_in,
    int num_pages, cudaStream_t stream
);

} // namespace magnon::kv
