#pragma once
// Magnon SM120 (Blackwell RTX PRO 6000) Official Muse-Glimmer DFlash2 (block_size=16) Kernels
// - 5L W4A16 NVFP4 + Grouped Conv (k=2, g=16) + Non-Causal SWA-2048 GQA-4 MMA Attention
// - CandidateSelector (rank=256, top_k=16) Bilinear Bigram Walk (Greedy + Stochastic)
// - Target W=16 Lossless Verify (Greedy + Leviathan Stochastic) + GPU SWA & Draft KV Rollback Commit

#include "magnon/kernels/muse_sm120.hpp"
#include "magnon/ir/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm120 {

static constexpr int MUSE_DF_NUM_LAYERS     = 5;
static constexpr int MUSE_DF_BLOCK_SIZE     = 16;
static constexpr int MUSE_DF_MASK_TOKEN_ID  = 201818;
static constexpr int MUSE_DF_Q_HEADS        = 32;
static constexpr int MUSE_DF_KV_HEADS       = 8;
static constexpr int MUSE_DF_HEAD_DIM       = 128;
static constexpr int MUSE_DF_CONV_GROUPS    = 416;   // 6656 / 16
static constexpr int MUSE_DF_CONV_OUT       = 1664;  // 2 stages * 2 taps * 416 groups
static constexpr int MUSE_DF_SEL_RANK       = 256;
static constexpr int MUSE_DF_SEL_TOPK       = 16;
static constexpr int MUSE_DF_AUX_DIM        = 33280; // 5 * 6656
static constexpr int MUSE_DF_TARGET_LAYERS[5] = {1, 13, 25, 37, 49};

// Copy [M, 6656] target layer hidden state into column slice `aux_idx` of [M, 33280]
void muse_df_capture_aux_sm120(
    const __nv_bfloat16* src_h,   // [src_rows, 6656]
    __nv_bfloat16*       dst_cat, // [M, 33280]
    int src_row_offset,
    int M,
    int aux_idx,                  // 0..4
    cudaStream_t stream
);

// Build DFlash2 query inputs [B, 16]:
//   draft_in_ids[b, 0] = anchor_ids[b], draft_in_ids[b, 1..15] = 201818
//   draft_pos[b, w]    = past_lens[b] + w
//   draft_req_ids[b*16 + w] = b
void muse_df_build_query_inputs_sm120(
    const int32_t* d_anchor_ids,  // [B]
    const int32_t* d_past_lens,   // [B]
    int32_t*       d_draft_ids,   // [B*16]
    int32_t*       d_draft_pos,   // [B*16]
    int32_t*       d_draft_req,   // [B*16]
    int B,
    cudaStream_t stream
);

// Grouped depthwise 2-tap causal conv across the 16-token draft block (group_size=16, 416 groups):
//   stage=0 (prepare): out[b,w,d] = (base[0,d] + coef[b,w,0,0,g]) * x[b,w,d] + (w>0 ? (base[1,d] + coef[b,w,0,1,g]) * x[b,w-1,d] : 0)
//   stage=1 (finish):  res[b,w,d] += conv(x, coef[b,w,1,:,g], base[1,:,d])  (in-place residual add!)
void muse_df_grouped_conv_prepare_sm120(
    const __nv_bfloat16* x,           // [B*16, 6656]
    const __nv_bfloat16* coef,        // [B*16, 1664]
    const __nv_bfloat16* base_kernel, // [2, 2, 6656]
    __nv_bfloat16*       out,         // [B*16, 6656]
    int B,
    cudaStream_t stream
);

void muse_df_grouped_conv_finish_add_sm120(
    const __nv_bfloat16* x,           // [B*16, 6656]
    const __nv_bfloat16* coef,        // [B*16, 1664]
    const __nv_bfloat16* base_kernel, // [2, 2, 6656]
    __nv_bfloat16*       residual,    // [B*16, 6656] in-place updated
    int B,
    cudaStream_t stream
);

// DFlash2 Context KV Store: takes projected `kv [N_ctx, 2048]` (K=[0..1024), V=[1024..2048)),
// applies weighted k_norm [128] (eps=1e-5) + NEOX RoPE (500000), and stores into
// `draft_kv_ring [max_slots, 8, 2048, 128]` BF16.
// If `d_accept_lens != nullptr` (verify-commit mode), N_ctx = B * 16 and only writes w < d_accept_lens[b]!
void muse_df_ctx_kv_store_sm120(
    const __nv_bfloat16* kv_proj_out,   // [N_ctx, 2048]
    const __nv_bfloat16* k_norm_w,      // [128]
    const int32_t*       d_positions,   // [N_ctx]
    const int32_t*       d_swa_slots,   // [B]
    const int32_t*       d_accept_lens, // [B] or nullptr (prefill mode: write all N_ctx to swa_slots[b])
    const float*         rope_cos,
    const float*         rope_sin,
    int                  rope_table_len,
    __nv_bfloat16*       draft_k_ring,  // [max_slots, 8, 2048, 128]
    __nv_bfloat16*       draft_v_ring,  // [max_slots, 8, 2048, 128]
    int B, int tokens_per_req,
    cudaStream_t stream,
    const int32_t*       d_req_ids = nullptr // optional per-token req idx [N_ctx] for ragged prefill
);

// DFlash2 Draft QKV Norm + NEOX RoPE:
// Reads `qkv [B*16, 6144]` (Q=[0..4096), K=[4096..5120), V=[5120..6144)),
// applies weighted q_norm [128] / k_norm [128] (eps=1e-5, NO 3.87!) + NEOX RoPE (500000),
// writes `q_out [B*16, 32, 128]`, `k_cur [B*16, 8, 128]`, `v_cur [B*16, 8, 128]`.
void muse_df_qkv_norm_rope_sm120(
    const __nv_bfloat16* qkv,          // [B*16, 6144]
    const __nv_bfloat16* q_norm_w,     // [128]
    const __nv_bfloat16* k_norm_w,     // [128]
    const int32_t*       d_positions,  // [B*16]
    const float*         rope_cos,
    const float*         rope_sin,
    int                  rope_table_len,
    __nv_bfloat16*       q_out,        // [B*16, 32, 128]
    __nv_bfloat16*       k_cur,        // [B*16, 8, 128]
    __nv_bfloat16*       v_cur,        // [B*16, 8, 128]
    int M,
    cudaStream_t stream
);

// DFlash2 Non-Causal SWA-2048 GQA-4 Tensor Core Attention (`mma.m16n8k16`, 32Q / 8KV, W=16)!
// Attends non-causally over `[max(0, past_len + 16 - 2048) .. past_len + 15]`:
//   - pos < past_len: reads from `draft_k_ring / draft_v_ring [swa_slot, kvh, pos & 2047]`
//   - pos >= past_len: reads from `k_cur / v_cur [b*16 + (pos - past_len), kvh]`
void muse_df_attn_noncausal_sm120(
    const __nv_bfloat16* q,           // [B*16, 32, 128]
    const __nv_bfloat16* k_cur,       // [B*16, 8, 128]
    const __nv_bfloat16* v_cur,       // [B*16, 8, 128]
    const __nv_bfloat16* draft_k_ring,// [max_slots, 8, 2048, 128]
    const __nv_bfloat16* draft_v_ring,// [max_slots, 8, 2048, 128]
    const int32_t*       d_past_lens, // [B]
    const int32_t*       d_swa_slots, // [B]
    __nv_bfloat16*       out,         // [B*16, 4096]
    int B,
    cudaStream_t stream
);

// Extract [B, 15, 6656] slice (positions 1..15) from [B, 16, 6656]
void muse_df_slice_15_sm120(
    const __nv_bfloat16* src_b16, // [B, 16, 6656]
    __nv_bfloat16*       dst_b15, // [B, 15, 6656]
    int B, int H,
    cudaStream_t stream
);

// Top-16 Extraction on DFlash2 logits [B*15, 202048] -> unary_vals [B, 15, 16] + cand_ids [B, 15, 16]
void muse_df_topk16_sm120(
    const __nv_bfloat16* d_logits, // [B*15, V]
    float*               out_vals, // [B*15, 16]
    int32_t*             out_ids,  // [B*15, 16]
    int rows, int V,
    cudaStream_t stream
);

// CandidateSelector Sequential 15-Step Bilinear Bigram Walk (Greedy + Stochastic):
//   Outputs `draft_tokens [B, 16]` = [anchor, tok_0..tok_14]
//   and (for stochastic lossless verification) `draft_q_probs [B, 15, 16]`!
void muse_df_candidate_select_sm120(
    const int32_t*         d_anchor_ids,    // [B]
    const float*           d_unary_vals,    // [B, 15, 16]
    const int32_t*         d_cand_ids,      // [B, 15, 16]
    const __nv_bfloat16*   d_sel_h,         // [B, 15, 256]
    const __nv_bfloat16*   pred_codebook,   // [202048, 256]
    const __nv_bfloat16*   succ_codebook,   // [202048, 256]
    const MuseSamplingCfg* d_cfg,           // [B]
    const int32_t*         d_past_lens,     // [B]
    int32_t*               d_draft_tokens,  // [B, 16] out
    float*                 d_draft_q_probs, // [B, 15, 16] out
    int B,
    cudaStream_t stream
);

// GPU Verify Output (per request in batch, W=16)
struct MuseVerifyOut {
    int32_t num_accepted; // 1..16
    int32_t accepted_tokens[16];
    float   accepted_logprobs[16];
    int32_t top_ids[16][16];
    float   top_logprobs[16][16];
};

// Target W=16 Lossless Speculative Verification (Greedy + Leviathan Stochastic):
//   Writes `d_accept_lens[b]` (1..16) and `d_verify_out[b]`.
void muse_verify_w16_batch_sm120(
    const __nv_bfloat16*   target_logits,   // [B*16, V]
    const int32_t*         d_draft_tokens,  // [B, 16]
    const int32_t*         d_cand_ids,      // [B, 15, 16]
    const float*           d_draft_q_probs, // [B, 15, 16]
    const MuseSamplingCfg* d_cfg,           // [B]
    const int32_t*         d_past_lens,     // [B]
    int32_t*               d_accept_lens,   // [B] out
    MuseVerifyOut*         d_verify_out,    // [B] out
    // Scratch buffers for parallel Pass-1 -> Pass-2 ([B*16]):
    int32_t*               d_tmp_pred_ids,  // [B*16]
    uint8_t*               d_tmp_acc_flags, // [B*16]
    float*                 d_tmp_acc_lps,   // [B*16]
    int32_t*               d_tmp_top_ids,   // [B*16*16]
    float*                 d_tmp_top_lps,   // [B*16*16]
    int B, int V,
    cudaStream_t stream
);

// Commit ONLY accepted tokens `0 .. d_accept_lens[b] - 1` from Target SWA verify staging
// `[39, B*16, 2, 128]` into SWA-2048 ring `[39, max_slots, 2, 2048, 128]`!
void muse_commit_swa_verify_all_sm120(
    const void*    swa_k_verify_all, // [39, B*16, 2, 128]
    const void*    swa_v_verify_all, // [39, B*16, 2, 128]
    void* const*   d_swa_k_rings,    // device array of 39 pointers to k_ring[l]
    void* const*   d_swa_v_rings,    // device array of 39 pointers to v_ring[l]
    const int32_t* d_swa_slots,      // [B]
    const int32_t* d_past_lens,      // [B]
    const int32_t* d_accept_lens,    // [B]
    int B, int W, bool is_fp8,
    cudaStream_t stream
);

} // namespace magnon::sm120
