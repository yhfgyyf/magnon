#pragma once
// Magnon SM89 Paged-KV (PAGE_SIZE=4) QSA, Batched PLE, & Exact GPU Sampling/Speculative Accept Kernels

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm89 {

struct QsaPrefillWorkspace;
struct TreeVerifyState;

static constexpr int KV_PAGE_SIZE = 4; // 4 tokens = 1 QSA Indexer compressed block!

// Per-request sampling config uploaded to GPU once per batch
struct GpuSamplingConfig {
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  return_logprobs;
    int32_t  top_logprobs_num;
    int32_t  _pad;
    uint64_t seed;
};

// Per-request GPU output of sampling / speculative acceptance
struct GpuAcceptOutput {
    int32_t num_accepted;        // 1..8
    int32_t accepted_tokens[8];
    float   accepted_logprobs[8];
    int32_t top_ids[8][16];
    float   top_logprobs[8][16];
};

// Split-K scratch for QSA attention (preallocated statically in scratch_arena)
struct QsaSplitKScratch {
    static constexpr int MAX_SPLITS = 32;
    static constexpr int MAX_ROWS   = 256; // max B * W = 32 * 8
    // Max slots = 1024 * 16 * 256 * 4 = 16.8 MB! Allows B=32 W=8 splits=4, B=1 splits=32!
    static constexpr int MAX_WORK_SLOTS = 1024;
    float* partial_o = nullptr; // [MAX_WORK_SLOTS, 16, 256]
    float* partial_m = nullptr; // [MAX_WORK_SLOTS, 16]
    float* partial_l = nullptr; // [MAX_WORK_SLOTS, 16]
};

// ----------------------------------------------------------------------------
// 1. Batched PLE (Layer 1) — B requests x W tokens + O(1) Commit
// ----------------------------------------------------------------------------
void ple_hash_gather_batched_sm89(
    const int32_t* d_tok_ids,          // [B*W]
    int32_t* ple_tok_hist_all,         // [max_mamba_slots, 2]
    int32_t* ple_hist_inter,           // [max_slots, 8, 2] (when save_inter)
    const int32_t* d_req_slots,        // [B]
    const int32_t* d_mamba_slots,      // [B]
    const int32_t* d_past_lens,        // [B]
    int B, int W, bool save_inter,
    const int64_t* multipliers,
    const int64_t* offsets,
    const int64_t* vocabs,
    const uint8_t* ngram_fp8_table,
    const float* weight_scale,
    __nv_bfloat16* out_emb,            // [B*W, 2048]
    cudaStream_t stream,
    const TreeVerifyState* tree_state = nullptr,
    const int32_t* d_cu_seqlens = nullptr,
    const int32_t* d_tok_req = nullptr,
    const int32_t* d_tok_pos = nullptr,
    int total_M = 0
);

void ple_dilated_conv1d_add_batched_sm89(
    const __nv_bfloat16* gv_norm,      // [B*W, 8192]
    const __nv_bfloat16* gv,           // [B*W, 8192]
    const __nv_bfloat16* conv_w,       // [8192, 4]
    __nv_bfloat16* ple_conv_state_all, // [max_mamba_slots, 8192, 9]
    __nv_bfloat16* ple_conv_inter,     // [max_slots, 8, 8192, 9] (when save_inter)
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    __nv_bfloat16* residual,           // [B*W, 8192] (in-place +=)
    int B, int W, bool save_inter,
    cudaStream_t stream,
    const TreeVerifyState* tree_state = nullptr,
    const int32_t* d_cu_seqlens = nullptr
);

void ple_commit_batched_sm89(
    int32_t* ple_tok_hist_all,
    const int32_t* ple_hist_inter,
    __nv_bfloat16* ple_conv_state_all,
    const __nv_bfloat16* ple_conv_inter,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_accept_lens,
    int B,
    cudaStream_t stream,
    const TreeVerifyState* tree_state = nullptr
);

// ----------------------------------------------------------------------------
// 2. Batched QSA QK-Norm + Partial RoPE + Gate (supports per-req rope_offset!)
// ----------------------------------------------------------------------------
void qsa_qk_norm_rope_gate_batched_sm89(
    const __nv_bfloat16* qkv,          // [B*W, 9216]
    const __nv_bfloat16* q_norm_w,     // [256]
    const __nv_bfloat16* k_norm_w,     // [256]
    const float* rope_cos,             // [max_rope, 32]
    const float* rope_sin,             // [max_rope, 32]
    const int32_t* d_rope_past_lens,   // [B] (= past_len[b] + mrope_delta[mamba_slot[b]])
    __nv_bfloat16* q_out,              // [B*W, 16, 256]
    __nv_bfloat16* gate_out,           // [B*W, 16, 256]
    __nv_bfloat16* k_out,              // [B*W, 2, 256]
    __nv_bfloat16* v_out,              // [B*W, 2, 256]
    int B, int W, float eps,
    cudaStream_t stream,
    const TreeVerifyState* tree_state = nullptr,
    const int32_t* d_tok_req = nullptr,
    const int32_t* d_tok_pos = nullptr,
    int total_M = 0
);

// ----------------------------------------------------------------------------
// 3. Paged-KV Store (Prefill T tokens OR Batched B*W tokens, BF16/FQ & FP4)
// ----------------------------------------------------------------------------
void qsa_kv_store_paged_single_sm89(
    const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* k_bf16, __nv_bfloat16* v_bf16,
    uint8_t* k_fp4, uint8_t* k_sf, uint8_t* v_fp4, uint8_t* v_sf,
    const int32_t* page_table_row,     // nullptr => identity mapping!
    int T, int past_len, bool is_bf16_kv, bool fp4_fake_quant,
    cudaStream_t stream
);

void qsa_kv_store_paged_batched_sm89(
    const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* k_bf16, __nv_bfloat16* v_bf16,
    uint8_t* k_fp4, uint8_t* k_sf, uint8_t* v_fp4, uint8_t* v_sf,
    const int32_t* kv_page_table,      // [max_slots, max_pages_per_req] or nullptr
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_past_lens,
    int B, int W, bool is_bf16_kv, bool fp4_fake_quant,
    cudaStream_t stream,
    const int32_t* d_tok_req = nullptr,
    const int32_t* d_tok_pos = nullptr,
    int total_M = 0
);

// ----------------------------------------------------------------------------
// 4. Paged QSA Indexer (Parallel Prefill & Batched Decode/Verify + Commit)
// ----------------------------------------------------------------------------
void qsa_indexer_prefill_paged_sm89(
    const __nv_bfloat16* idx_qk,       // [T, 640]
    const __nv_bfloat16* idx_q_norm,   // [128]
    const __nv_bfloat16* idx_k_norm,   // [128]
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* pending_k,          // [4, 128]
    __nv_bfloat16* comp_k_cache,       // [max_pages, 128]
    const int32_t* page_table_row,     // nullptr => identity!
    __nv_bfloat16* idx_q_ready,        // [T, 4, 128]
    int32_t* out_topk,                 // [T, 512]
    int T, int past_len, float eps,
    cudaStream_t stream,
    QsaPrefillWorkspace* pf_ws = nullptr,
    uint8_t* comp_k_fp8 = nullptr,
    float*   comp_k_s   = nullptr
);

void qsa_indexer_batched_paged_sm89(
    const __nv_bfloat16* idx_qk,       // [B*W, 640]
    const __nv_bfloat16* idx_q_norm,
    const __nv_bfloat16* idx_k_norm,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* pending_k_layer,    // [max_mamba_slots, 4, 128]
    __nv_bfloat16* pending_inter_layer,// [max_slots, 8, 4, 128] (when save_inter)
    __nv_bfloat16* comp_k_cache,       // [max_pages, 128]
    const int32_t* kv_page_table,
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    __nv_bfloat16* idx_q_ready,        // [B*W, 4, 128]
    int32_t* out_topk,                 // [B*W, 512]
    int B, int W, int max_total_len, bool save_inter, float eps,
    cudaStream_t stream,
    QsaPrefillWorkspace* pf_ws = nullptr,
    uint8_t* comp_k_fp8 = nullptr,
    float*   comp_k_s   = nullptr,
    const TreeVerifyState* tree_state = nullptr,
    const int32_t* d_cu_seqlens = nullptr
);

void qsa_indexer_commit_batched_sm89(
    __nv_bfloat16* pending_k_all,      // [10, max_mamba_slots, 4, 128]
    const __nv_bfloat16* pending_inter_all, // [10, max_slots, 8, 4, 128]
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_accept_lens,
    int B, int max_slots, int max_mamba_slots,
    cudaStream_t stream,
    const TreeVerifyState* tree_state = nullptr
);

// ----------------------------------------------------------------------------
// 5. Fast 8-Warp-Per-KV-Head Split-K Paged QSA Attention (Prefill & Batched!)
// ----------------------------------------------------------------------------
void qsa_attn_prefill_paged_sm89(
    const __nv_bfloat16* q,            // [T, 16, 256]
    const __nv_bfloat16* gate,         // [T, 16, 256]
    const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
    const uint8_t* k_fp4, const uint8_t* k_sf, const uint8_t* v_fp4, const uint8_t* v_sf,
    const int32_t* page_table_row,     // nullptr => identity
    const int32_t* topk_blocks,        // [T, 512] or nullptr
    __nv_bfloat16* out,                // [T, 16, 256]
    int T, int past_len, bool is_bf16_kv,
    QsaSplitKScratch& sk,
    cudaStream_t stream
);

void qsa_attn_batched_paged_sm89(
    const __nv_bfloat16* q,            // [B*W, 16, 256]
    const __nv_bfloat16* gate,         // [B*W, 16, 256]
    const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
    const uint8_t* k_fp4, const uint8_t* k_sf, const uint8_t* v_fp4, const uint8_t* v_sf,
    const int32_t* kv_page_table,      // [max_slots, max_pages_per_req] or nullptr
    int max_pages_per_req,
    const int32_t* d_req_slots,
    const int32_t* d_past_lens,
    const int32_t* topk_blocks,        // [B*W, 512] or nullptr
    __nv_bfloat16* out,                // [B*W, 16, 256]
    int B, int W, int max_total_len, bool is_bf16_kv,
    QsaSplitKScratch& sk,
    cudaStream_t stream,
    const TreeVerifyState* tree_state = nullptr,
    const int32_t* d_tok_req = nullptr,
    const int32_t* d_tok_pos = nullptr,
    int total_M = 0
);

// ----------------------------------------------------------------------------
// 6. Exact GPU Sampling (W=1) & Lossless Speculative Verification (W=1..8)
// ----------------------------------------------------------------------------
// Runs on GPU for batch B x W logits [B*W, VOCAB]:
// - Supports Greedy (temp <= 1e-6) AND Exact Stochastic (temp, top_k, top_p)
// - For W > 1: performs exact greedy match (t=0) or lossless Leviathan rejection sampling (t>0)
//   using `draft_tokens_b8 [B, 8]`, `cand_ids [B, 7, 16]`, `draft_q_rows [B, 7, 16]`!
// - Optionally populates exact `accepted_logprobs` and `top_ids/top_logprobs` (up to 16)
// - Writes `d_accept_lens[b]` (1..W), `d_accepted_tokens_b8[b, 0..7]`, and `d_out[b]`!
void sample_and_verify_batch_sm89(
    const __nv_bfloat16* logits_bf16,  // [B*W, VOCAB]
    const int32_t* d_draft_tokens_b8,  // [B, 8] (used when W > 1, else nullptr)
    const int32_t* d_cand_ids,         // [B, 7, 16] (used when W > 1 && t > 0, else nullptr)
    const float*   d_draft_q_rows,     // [B, 7, 16] (used when W > 1 && t > 0, else nullptr)
    const GpuSamplingConfig* d_cfg,    // [B]
    const int32_t* d_step_counters,    // [B] (seq_len per req, mixed into RNG seed)
    int32_t* d_accept_lens,            // [B] out
    int32_t* d_accepted_tokens_b8,     // [B, 8] out
    GpuAcceptOutput* d_out,            // [B] out
    int B, int W, int vocab_size,
    cudaStream_t stream,
    const int32_t* d_active_b = nullptr
);

// Gather last token row `b*W + (W-1)` from `[B*W, dim]` into `[B, dim]` (for batched tail prefill LM head!)
void gather_last_w_rows_bf16_sm89(
    const __nv_bfloat16* src_bw,
    __nv_bfloat16* dst_b,
    int B, int W, int dim,
    cudaStream_t stream
);

// Gather last token row `cu_seqlens[b+1] - 1` from ragged `[M, dim]` into `[B, dim]`
void gather_ragged_last_rows_bf16_sm89(
    const __nv_bfloat16* src_m,
    __nv_bfloat16* dst_b,
    const int32_t* d_cu_seqlens,
    int B, int dim,
    cudaStream_t stream
);

} // namespace magnon::sm89
