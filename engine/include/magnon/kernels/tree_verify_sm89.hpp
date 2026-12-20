#pragma once
// Magnon SM89 B=1 W=8 Confidence-Pruned Bayes-Optimal Tree Verify
// 100% Zero-Sync GPU Execution, CUDA-Graph Safe, Zero Spills, 100% Exact Lossless Greedy!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm89 {

struct GpuAcceptOutput;
struct GdnWorkspace;

// Device-resident W=8 tree descriptor for B=1 greedy speculative verify (allocated in scratch_arena)
struct TreeVerifyState {
    int32_t  active;         // 0 = linear chain, 1 = best-first W=8 tree
    int32_t  win_leaf;       // winning leaf node index in 0..7 (for PLE commit)
    int32_t  _pad[2];
    int32_t  parent[8];      // parent[0] = -1, parent[s] in 0..s-1
    int32_t  depth[8];       // depth[0] = 0, depth[s] = depth[parent[s]] + 1
    uint32_t anc_mask[8];    // bitmask of ancestors of node s (incl. s itself)
    int32_t  win_path[8];    // accepted node indices win_path[0]=0, ..., win_path[L-1]
};

// Reset tree state to inactive linear chain (runs in Graph seg1 before conditional seg2!)
void tree_reset_inactive_sm89(TreeVerifyState* state, cudaStream_t stream);

// 1-warp Bayes-optimal best-first W=8 tree builder from DFlash2 cand_ids [7, 16] + sel_scores [7, 16, 16]
// Automatically stays linear chain (active=0) when Suffix hit strongly (match_len >= suffix_min_match)
// or when the best-first tree degenerates into a pure chain!
void tree_select_w8_sm89(
    const int32_t* d_anchor_id,          // [1]
    const int32_t* d_cand_ids,           // [7, 16]
    const float*   d_sel_scores,         // [7, 16, 16]
    const uint64_t* d_suffix_best_key,   // optional [1] packed (match_len << 32)
    int32_t*       d_draft_tokens_8,     // [8] in/out
    TreeVerifyState* state,
    float beta,
    int suffix_min_match,
    cudaStream_t stream
);

// 1-thread exact greedy tree/chain walk from W4-LMHead Top-1 IDs [8]
void tree_verify_greedy_from_top1_sm89(
    const int32_t* d_top1_ids,           // [8]
    const int32_t* d_draft_tokens_8,     // [8]
    TreeVerifyState* state,
    int32_t* d_accept_lens,              // [1]
    int32_t* d_accepted_tokens_b8,       // [8]
    GpuAcceptOutput* d_out,              // [1]
    cudaStream_t stream
);

// Compact all 30 GDN layers' ReplaySSM v8 delta rings along win_path[1..L-1] (< 3 us, no-op if !active)
void tree_compact_replayssm_sm89(
    const TreeVerifyState* state,
    const int32_t* d_req_slots,          // [1]
    const int32_t* d_accept_lens,        // [1]
    GdnWorkspace& gdn_ws,
    cudaStream_t stream
);

// Compact all 10 QSA layers' KV cache (BF16 or FP4) + replay & compress winning indexer keys (< 6 us, no-op if !active)
void tree_compact_qsa_kv_and_compress_sm89(
    const TreeVerifyState* state,
    const int32_t* d_req_slots,          // [1]
    const int32_t* d_mamba_slots,        // [1]
    const int32_t* d_past_lens,          // [1]
    const int32_t* d_accept_lens,        // [1]
    const int32_t* kv_page_table,        // [max_slots, max_pages_per_req] or nullptr
    int max_pages_per_req,
    int max_slots,
    int max_mamba_slots,
    int max_kv_tokens,
    int max_kv_pages,
    bool is_bf16_kv,
    __nv_bfloat16* kv_k_bf16, __nv_bfloat16* kv_v_bf16,
    uint8_t* kv_k_fp4, uint8_t* kv_k_sf, uint8_t* kv_v_fp4, uint8_t* kv_v_sf,
    __nv_bfloat16* idx_pending_k_all,    // [10, max_mamba_slots, 4, 128]
    const __nv_bfloat16* spec_idx_pend_inter, // [10, max_slots, 8, 4, 128] (slot 0 holds raw idx_k[t]!)
    __nv_bfloat16* idx_comp_k_all,       // [10, max_kv_pages, 128]
    uint8_t* idx_comp_k_fp8_all,         // [10, max_kv_pages, 128]
    float*   idx_comp_k_s_all,           // [10, max_kv_pages]
    const __nv_bfloat16* const* d_idx_k_norm_ptrs, // device array [10] of idx_k_norm weight ptrs
    const float* rope_cos,
    const float* rope_sin,
    float eps,
    cudaStream_t stream
);

// Compact DFlash2 target aux hidden rows [8, 10240] along win_path[1..L-1] (< 2 us, no-op if !active)
void tree_compact_dflash_aux_sm89(
    const TreeVerifyState* state,
    const int32_t* d_accept_lens,        // [1]
    __nv_bfloat16* dflash_aux,           // [8, 10240]
    cudaStream_t stream
);

} // namespace magnon::sm89
