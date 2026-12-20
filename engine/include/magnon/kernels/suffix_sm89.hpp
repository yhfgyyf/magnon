#pragma once
// Magnon SM89 GPU Suffix Mode 1A Engine (64K Ring History + All-Skip Flag for Zero-Draft High-Hit)

#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm89 {

struct SuffixWorkspace {
    static constexpr int HIST_SIZE = 65536;
    static constexpr int MAX_SLOTS = 128;

    int32_t*  hist_buf      = nullptr; // [max_mamba_slots, 65536] int32 (32 MB for 128 slots!)
    uint64_t* best_keys     = nullptr; // [max_running_reqs]
    int32_t*  all_skip_flag = nullptr; // [1] (1 iff ALL B reqs have full 7-token suffix match!)
    int64_t*  stats         = nullptr; // [4]: calls, hits, full_hits, filled_toks
    int       max_mamba_slots = 0;
};

// Append prefill tokens into `mamba_slot`'s 64K suffix history ring at `[start_pos .. start_pos + n)`
void suffix_append_prefill_sm89(
    SuffixWorkspace& ws,
    int32_t mamba_slot,
    int64_t start_pos,
    const int32_t* d_tokens,
    int32_t n_tokens,
    cudaStream_t stream
);

// Append batched short tail prefill tokens [B, W] into each `d_mamba_slots[b]` at `[d_past_lens[b] .. +W)`
void suffix_append_prefill_batch_sm89(
    SuffixWorkspace& ws,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_tokens_bw,
    int32_t B,
    int32_t W,
    cudaStream_t stream
);

// Append ragged batched short prefill tokens [M] into each `d_mamba_slots[b]` at `[d_past_lens[b] .. +L_b)`
void suffix_append_prefill_ragged_sm89(
    SuffixWorkspace& ws,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_cu_seqlens,
    const int32_t* d_tokens,
    int32_t B,
    cudaStream_t stream
);

// Clone suffix ring history between mamba slots (for Radix Prefix Cache hits!)
void suffix_clone_slot_sm89(
    SuffixWorkspace& ws,
    int32_t src_slot,
    int32_t dst_slot,
    cudaStream_t stream
);

// Probe GPU 64K suffix history for a batch of `B` requests:
// - Writes anchor `d_anchor_ids[b]` into `hist[mamba_slot, seq_len]`
// - Scans up to 64K history in parallel -> writes `best_keys[b]` and `*all_skip_flag`
// - If `apply_override == true`: writes matched `[d1..d7]` into `draft_tokens[b, 1..7]` (and updates `cand_ids`/`q_rows` if non-null)
void suffix_search_apply_sm89(
    SuffixWorkspace& ws,
    const int32_t* d_mamba_slots,
    const int32_t* d_seq_lens,
    const int32_t* d_anchor_ids,
    int32_t* d_draft_tokens_b8,   // [B, 8] int32 (slot 0 = anchor, slots 1..7 = drafted)
    int32_t* d_cand_ids_opt,      // optional [B, 7, 16] int32
    float*   d_q_rows_opt,        // optional [B, 7, 16] float
    int32_t B,
    int32_t min_match,
    int32_t max_match,
    int32_t skip_min_match,
    bool apply_override,
    cudaStream_t stream,
    const int32_t* d_active_b = nullptr
);

// Commit accepted decode tokens [0..accept_len[b]-1] into `hist[mamba_slot, seq_len + 1 + k]`
void suffix_commit_decode_sm89(
    SuffixWorkspace& ws,
    const int32_t* d_mamba_slots,
    const int32_t* d_seq_lens,
    const int32_t* d_accepted_tokens_b8, // [B, 8] int32
    const int32_t* d_accept_lens,        // [B] int32 (1..8)
    int32_t B,
    cudaStream_t stream
);

// CUDA 12.4+/13.2 Conditional Graph helper: sets `handle = (*d_flag == 0) ? 1 : 0` on GPU (zero CPU sync!)
void launch_set_cond_if_zero_sm89(
    const int32_t* d_flag,
    cudaGraphConditionalHandle handle,
    cudaStream_t stream
);

} // namespace magnon::sm89
