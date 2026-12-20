#pragma once
// Magnon SM89 GDN Kernels — FlashQLA v3 Chunked TC Prefill + ReplaySSM v8 Circular Ring + FP32 Batched Verify/Commit

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm89 {

struct TreeVerifyState;

struct ReplaySsmCommitRow {
    int32_t state_idx;
    int32_t replay_idx;
    int32_t n_history;
    int32_t base;
};

struct ReplaySsmCommitScratch {
    int32_t n_active;
    int32_t pad[3];
    ReplaySsmCommitRow rows[64];
};

struct GdnWorkspace {
    static constexpr int MAX_CACHE_LEN = 32;
    static constexpr int NUM_GDN_LAYERS = 30;
    static constexpr int H  = 16;
    static constexpr int HV = 32;
    static constexpr int DK = 128;
    static constexpr int DV = 128;
    static constexpr int BT = 32;

    // FlashQLA v3 Prefill scratch (sized for max_chunk_tokens <= 8192 -> 256 chunks)
    float*         pf_g_f32      = nullptr; // [max_T, 32]
    __nv_bfloat16* pf_beta_bf16  = nullptr; // [max_T, 32]
    __nv_bfloat16* pf_Ar         = nullptr; // [max_chunks, 32, 32, 32]
    float*         pf_g_cs       = nullptr; // [max_T, 32]
    float*         pf_chunk_gsum = nullptr; // [max_chunks, 32]
    int64_t*       pf_cu_seqlens = nullptr; // [2]
    int32_t*       pf_state_idx  = nullptr; // [1]

    // ReplaySSM v8 Circular Delta Ring (for MAGNON_SSM_BF16, indexed by req_slot 0..max_slots-1)
    // Layout: [30, max_slots, HV/H, MAX_CACHE_LEN, 128]
    __nv_bfloat16* d_cache       = nullptr; // [30, max_slots, 32, 32, 128]
    __nv_bfloat16* k_cache       = nullptr; // [30, max_slots, 16, 32, 128]
    float*         g_cache       = nullptr; // [30, max_slots, 32, 32]
    int32_t*       write_pos     = nullptr; // [max_slots] (invariant: 0..24 on verify entry!)
    int32_t*       cache_base    = nullptr; // [max_slots]
    ReplaySsmCommitScratch* commit_scratch = nullptr;

    // FP32 Batched Verify Rank-1 Delta Scratch (allocated ONLY when ssm_fp32 == true!)
    float*         fp32_k_delta  = nullptr; // [30, max_slots, 8, 16, 128]
    float*         fp32_d_delta  = nullptr; // [30, max_slots, 8, 32, 128]
    float*         fp32_g_delta  = nullptr; // [30, max_slots, 8, 32]

    // Batched GDN Conv1d pre-conv raw channel buffer [30, max_slots, 8, 8192] bf16
    // (stores the W raw pre-conv inputs per step; commit shifts conv_state by accept_len[b] in 1 kernel!)
    __nv_bfloat16* conv_raw_w    = nullptr;

    int max_slots = 32;
    int max_mamba_slots = 32;
    bool ssm_fp32 = false;
};

// 1. FlashQLA v3 SM89 Tensor Core Chunked GDN Prefill (supports BOTH BF16 and FP32 state pool!)
// Mutates q_io, k_io in-place with L2-normalized q, k; updates state_pool[mamba_slot] in-place.
void flashqla_gdn_prefill_v3_sm89(
    __nv_bfloat16* q_io,           // [T, 16, 128] bf16 (in-place L2 normed)
    __nv_bfloat16* k_io,           // [T, 16, 128] bf16 (in-place L2 normed)
    const __nv_bfloat16* v_in,     // [T, 32, 128] bf16
    const __nv_bfloat16* a_in,     // [T, 32] bf16
    const __nv_bfloat16* b_in,     // [T, 32] bf16
    const __nv_bfloat16* A_log,    // [32] bf16
    const __nv_bfloat16* dt_bias,  // [32] bf16
    void* state_pool_layer,        // [max_mamba_slots, 32, 128, 128] (fp32 or bf16)
    bool ssm_fp32,
    int32_t mamba_slot,
    __nv_bfloat16* out,            // [T, 32, 128] bf16
    int T,
    GdnWorkspace& ws,
    cudaStream_t stream,
    bool qk_already_l2normed = false
);

// 2. Batched GDN Conv1d + SiLU + Split for B requests x W tokens (M = B * W)
// - If `save_raw_for_commit == true`: leaves `gdn_conv_state_layer` untouched and writes raw pre-conv [B, W, 8192]
//   into `ws.conv_raw_w[gi]` so commit can shift `conv_state` by exact `accept_len[b]`!
// - If `save_raw_for_commit == false` (W=1 non-spec): updates `gdn_conv_state_layer` in-place!
void gdn_conv_silu_split_batched_sm89(
    const __nv_bfloat16* qkvzba,           // [B*W, 12352]
    const __nv_bfloat16* conv_w,           // [8192, 4]
    __nv_bfloat16* conv_state_layer,       // [max_mamba_slots, 8192, 3]
    __nv_bfloat16* conv_raw_layer,         // [max_slots, 8, 8192] (when save_raw_for_commit)
    const int32_t* d_req_slots,            // [B]
    const int32_t* d_mamba_slots,          // [B]
    const int32_t* d_past_lens,            // [B]
    __nv_bfloat16* q_out,                  // [B*W, 2048]
    __nv_bfloat16* k_out,                  // [B*W, 2048]
    __nv_bfloat16* v_out,                  // [B*W, 4096]
    __nv_bfloat16* z_out,                  // [B*W, 4096]
    __nv_bfloat16* b_out,                  // [B*W, 32]
    __nv_bfloat16* a_out,                  // [B*W, 32]
    int B, int W, bool save_raw_for_commit,
    cudaStream_t stream,
    const TreeVerifyState* tree_state = nullptr,
    const int32_t* d_cu_seqlens = nullptr
);

// 2B. Single-Pass Ragged Batched GDN Recurrence (B=2..32, sum(L_b)<=2048, BF16 or FP32 SSM in registers!)
void gdn_ragged_prefill_sm89(
    const __nv_bfloat16* q,                // [M, 16, 128]
    const __nv_bfloat16* k,                // [M, 16, 128]
    const __nv_bfloat16* v,                // [M, 32, 128]
    const __nv_bfloat16* a,                // [M, 32]
    const __nv_bfloat16* b,                // [M, 32]
    const __nv_bfloat16* A_log,            // [32]
    const __nv_bfloat16* dt_bias,          // [32]
    void* ssm_layer,                       // [max_mamba_slots, 32, 128, 128] (bf16 or fp32)
    bool ssm_fp32,
    const int32_t* d_mamba_slots,          // [B]
    const int32_t* d_past_lens,            // [B]
    const int32_t* d_cu_seqlens,           // [B + 1]
    __nv_bfloat16* out,                    // [M, 32, 128]
    int B,
    cudaStream_t stream
);

// Commit all 30 GDN layers' conv_state for batch `B` using `conv_raw_w` and `d_accept_lens[b]` (1..W)
void gdn_conv_commit_batched_sm89(
    __nv_bfloat16* gdn_conv_state_all,     // [30, max_mamba_slots, 8192, 3]
    const __nv_bfloat16* conv_raw_all,     // [30, max_slots, 8, 8192]
    const int32_t* d_req_slots,            // [B]
    const int32_t* d_mamba_slots,          // [B]
    const int32_t* d_past_lens,            // [B]
    const int32_t* d_accept_lens,          // [B]
    int B, int max_slots, int max_mamba_slots,
    cudaStream_t stream,
    const TreeVerifyState* tree_state = nullptr
);

// 3. ReplaySSM v8 Batched Verify (BF16 SSM, Circular Delta Ring, B=1..32, W=1..8)
void gdn_replayssm_v8_verify_bf16_sm89(
    int gi,                                // GDN layer index 0..29
    const __nv_bfloat16* q,                // [B*W, 16, 128]
    const __nv_bfloat16* k,                // [B*W, 16, 128]
    const __nv_bfloat16* v,                // [B*W, 32, 128]
    const __nv_bfloat16* a,                // [B*W, 32]
    const __nv_bfloat16* b,                // [B*W, 32]
    const __nv_bfloat16* A_log,            // [32]
    const __nv_bfloat16* dt_bias,          // [32]
    const __nv_bfloat16* h0_layer,         // [max_mamba_slots, 32, 128, 128]
    const int32_t* d_req_slots,            // [B]
    const int32_t* d_mamba_slots,          // [B]
    __nv_bfloat16* out,                    // [B*W, 32, 128]
    int B, int W,
    GdnWorkspace& ws,
    cudaStream_t stream,
    const TreeVerifyState* tree_state = nullptr
);

// Commit ReplaySSM v8 across ALL 30 GDN layers:
// Advances `write_pos[req_slot] += accept_lens[b]`; folds any slot with `new_wp > 24` into `h0` via SM89 TC!
void gdn_replayssm_commit_bf16_sm89(
    __nv_bfloat16* h0_all,                 // [30, max_mamba_slots, 32, 128, 128]
    const int32_t* d_req_slots,            // [B]
    const int32_t* d_mamba_slots,          // [B]
    const int32_t* d_accept_lens,          // [B]
    int B,
    GdnWorkspace& ws,
    cudaStream_t stream
);

// Force-fold a single slot's ReplaySSM ring into `h0_all[*, mamba_slot]` (used before Radix clone / reset!)
void gdn_replayssm_force_flush_slot_bf16_sm89(
    __nv_bfloat16* h0_all,
    int32_t req_slot,
    int32_t mamba_slot,
    GdnWorkspace& ws,
    cudaStream_t stream
);

// Reset ReplaySSM ring pointers (`write_pos = 0, cache_base = 0`) for `req_slot`
void gdn_replayssm_reset_req_slot_sm89(
    int32_t req_slot,
    GdnWorkspace& ws,
    cudaStream_t stream
);

// 4. Exact FP32 Batched GDN Verify + Rank-1 Delta Commit (for MAGNON_SSM_FP32 Golden mode, B=1..32, W=1..8)
void gdn_fp32_verify_batched_sm89(
    int gi,
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_layer,                      // [max_mamba_slots, 32, 128, 128]
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    __nv_bfloat16* out,
    int B, int W, bool save_deltas_for_commit,
    GdnWorkspace& ws,
    cudaStream_t stream
);

void gdn_fp32_commit_batched_sm89(
    float* ssm_all,                        // [30, max_mamba_slots, 32, 128, 128]
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_accept_lens,
    int B,
    GdnWorkspace& ws,
    cudaStream_t stream
);

} // namespace magnon::sm89
