#pragma once
// Magnon SM120 (Blackwell RTX PRO 6000) Kernels for Hy4.1-flash-NVFP4 + Built-in DFly2.1
// Enforces 0 register spills across all custom kernels.

#include "magnon/models/hy4_flash_model.hpp"
#include "magnon/hal/device.hpp"
#include "magnon/hal/kernel_registry.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm120 {

// Process-wide because the cuBLASLt plan caches are shared by all runtimes.
bool hy4_fixed_lt_plan_sm120();

// ============================================================================
// 1. iHC (Identity Hyper-Connections, hc_mult=4, H=3072) — hy4_ops_sm120.cu
// ============================================================================

void hy4_ihc_expand_sm120(
    const __nv_bfloat16* x_in,   // [T, 3072]
    __nv_bfloat16*       res_4,  // [T, 4, 3072]
    int T, cudaStream_t stream
);

void hy4_ihc_pre_norm_sm120(
    const __nv_bfloat16* res_4,  // [T, 4, 3072]
    const models::Hy4HcWeights& hc,
    const __nv_bfloat16* rms_w,  // [3072]
    __nv_bfloat16*       y_out,  // [T, 3072]
    float*               post_g, // [T, 4]
    int T, float rms_eps, cudaStream_t stream
);

void hy4_ihc_post_sm120(
    const __nv_bfloat16* sub_out,  // [T, 3072]
    const __nv_bfloat16* out_norm, // [3072] (optional sandwich norm, may be nullptr)
    const float*         post_g,   // [T, 4]
    __nv_bfloat16*       res_4,    // [T, 4, 3072] in-place update!
    int T, float rms_eps, cudaStream_t stream
);

// Single-pass fused: sandwich out_norm(sub_out) -> res_4 += post_g * sub_out_normed -> next_hc_pre -> rms_norm!
void hy4_ihc_post_pre_norm_sm120(
    const __nv_bfloat16* sub_out,  // [T, 3072]
    const __nv_bfloat16* out_norm, // [3072] (optional sandwich norm)
    const float*         post_g,   // [T, 4]
    __nv_bfloat16*       res_4,    // [T, 4, 3072] updated in-place!
    const models::Hy4HcWeights& next_hc,
    const __nv_bfloat16* next_rms_w, // [3072]
    __nv_bfloat16*       next_y,     // [T, 3072]
    float*               next_post,  // [T, 4]
    int T, float rms_eps, cudaStream_t stream
);

void hy4_ihc_head_norm_sm120(
    const __nv_bfloat16* res_4,    // [T, 4, 3072]
    const float*         head_fn,  // [4, 12288]
    const float*         head_sc,  // [1]
    const float*         head_bs,  // [4]
    const __nv_bfloat16* final_ln, // [3072]
    __nv_bfloat16*       y_out,    // [T, 3072]
    int T, float rms_eps, cudaStream_t stream
);

// ============================================================================
// 2. Engram GPU Lookup-Norm & 4-Stream Gated Combine — hy4_ops_sm120.cu
// ============================================================================

void hy4_engram_lookup_norm_sm120(
    const __nv_bfloat16* raw_rows,     // [T, 16, 96] staged from CPU Engram table
    const int64_t*       hashes,       // [T, 16] (<0 => masked to 0)
    const __nv_bfloat16* lookup_gamma, // [16, 96]
    __nv_bfloat16*       out_1536,     // [T, 1536]
    int T, cudaStream_t stream
);

void hy4_engram_combine_sm120(
    const __nv_bfloat16* kv_5x3072,  // [T, 5 * 3072] (4 keys then 1 value)
    const int64_t*       hashes,     // [T, 16] (all <0 => skip token)
    const __nv_bfloat16* norm_key,   // [4, 3072]
    const __nv_bfloat16* norm_query, // [4, 3072]
    const __nv_bfloat16* pre_gamma,  // [3072]
    const __nv_bfloat16* hc_scales,  // [4, 3072]
    __nv_bfloat16*       res_4,      // [T, 4, 3072] updated in-place!
    int T, cudaStream_t stream
);

// ============================================================================
// 3. Linear Layers (MXFP8 Dual-Path + BF16 GEMM/GEMV) & Elementwise
// ============================================================================

struct Hy4Mxfp8Scratch {
    uint8_t* x_q     = nullptr; // [max_M * max_K] fp8_e4m3
    uint8_t* x_sf    = nullptr; // [round_up(max_M,128) * (max_K/32)] 128x4 swizzled UE8M0
    float*   splitk  = nullptr; // optional split-K buffer
    bool     align   = false;   // 17 <= M <= 128: async block scales, fewer CTAs per tile, bit-exact
};

// Online-quantized MXFP8 Linear:
//   - M <= 32: exact W8A16 BF16-act x MXFP8-wt bandwidth-saturated GEMV (0 act quant error!)
//   - M >  32: native SM120 cuBLASLt MXFP8 W8A8 Tensor Core (815+ TFLOPS!)
//   - If `mul_sigmoid_inplace != nullptr`: fuses `mul_sigmoid_inplace *= sigmoid(Y)` in-place (for linear_gate!)
void hy4_mxfp8_linear_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* x_bf16,      // [M, K]
    const models::Hy4Mxfp8Weight& w,  // [N, K]
    __nv_bfloat16* y_out,             // [M, N] (may be nullptr if mul_sigmoid_inplace != nullptr && M <= 32)
    __nv_bfloat16* mul_sigmoid_inplace, // optional [M, N]: multiplies target in-place by sigmoid(Y)!
    int M,
    Hy4Mxfp8Scratch& scratch,
    cudaStream_t stream
);

// M==1 Horizontal 3-in-1 Fused MoE Entry (lat_down + shared_gu + router + zero routed_f32 in 1 launch!)
void hy4_moe_dx_3in1_m1_sm120(
    const __nv_bfloat16* x_bf16,
    const models::Hy4Mxfp8Weight& lat_down,
    const models::Hy4Mxfp8Weight& shared_gu,
    const __nv_bfloat16* gate_w,
    __nv_bfloat16* x_lat_out,
    __nv_bfloat16* sh_gu_out,
    __nv_bfloat16* router_logits_out,
    float* routed_f32_zero,
    cudaStream_t stream
);

// M==1 Fused SiLU-Mul + MXFP8 Linear + Add-Inplace (shared_gu -> shared_down += d_sub_out_, eliminates silu_mul!)
void hy4_mxfp8_silu_linear_add_m1_sm120(
    const __nv_bfloat16* sh_gu_bf16,  // [1, 2*K] ([gate(K), up(K)])
    const models::Hy4Mxfp8Weight& w,  // [N, K]
    __nv_bfloat16* y_inout,           // [1, N] BF16 (y_inout += silu_mul(sh_gu) @ w^T)
    cudaStream_t stream
);

// M==1 Fused MXFP8 Linear reading FP32 input directly (e.g. MoE routed_f32 -> lat_up, eliminates hy4_f32_to_bf16_k!)
void hy4_mxfp8_linear_f32in_m1_sm120(
    const float* x_f32,               // [1, K] FP32
    const models::Hy4Mxfp8Weight& w,  // [N, K]
    __nv_bfloat16* y_out,             // [1, N] BF16
    cudaStream_t stream
);

// M==1 Fused MXFP8 Linear adding result into existing y_inout (e.g. shared_down += d_sub_out_, eliminates add_inplace!)
void hy4_mxfp8_linear_add_m1_sm120(
    const __nv_bfloat16* x_bf16,      // [1, K] BF16
    const models::Hy4Mxfp8Weight& w,  // [N, K]
    __nv_bfloat16* y_inout,           // [1, N] BF16 (y_inout += x @ w^T)
    cudaStream_t stream
);

// Reuse already-quantized scratch.x_q / scratch.x_sf (e.g. Prefill T > 128 shared d_x_ across lat_down & shared_gu!)
void hy4_mxfp8_linear_prequant_sm120(
    hal::StreamPool& streams,
    const models::Hy4Mxfp8Weight& w,
    __nv_bfloat16* y_out,
    int M,
    Hy4Mxfp8Scratch& scratch,
    cudaStream_t stream
);

// Fused Sigmoid-Mul + MXFP8 Quant + cuBLASLt Linear (for Prefill M > 16 linear_gate -> o_proj, 0 BF16 round-trip!)
// Computes out = (attn_out * sigmoid(gate)) @ w_o^T without writing/re-reading [M, K] BF16!
void hy4_mxfp8_sigmoid_mul_linear_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* attn_out,    // [M, K]
    const __nv_bfloat16* gate,        // [M, K]
    const models::Hy4Mxfp8Weight& w,  // [N, K] (o_proj)
    __nv_bfloat16* y_out,             // [M, N]
    int M,
    Hy4Mxfp8Scratch& scratch,
    cudaStream_t stream
);

// Fused SiLU-Mul + MXFP8 Quant + cuBLASLt Linear (for Prefill M > 16 shared_gu -> shared_down, 0 BF16 round-trip!)
void hy4_mxfp8_silu_mul_linear_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* gu_bf16,     // [M, 2*K] ([gate(K), up(K)])
    const models::Hy4Mxfp8Weight& w,  // [N, K] (shared_down)
    __nv_bfloat16* y_out,             // [M, N]
    int M,
    Hy4Mxfp8Scratch& scratch,
    cudaStream_t stream
);

// Exact BF16 Linear via cuBLASLt (FP32 acc) + optional BF16 bias + optional FP32 output (for lm_head!)
void hy4_bf16_linear_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* x_bf16,   // [M, K]
    const __nv_bfloat16* w_bf16,   // [N, K] (row-major)
    const __nv_bfloat16* bias_bf16,// optional [N]
    void*                y_out,    // [M, N] BF16 (or FP32 if out_fp32=true)
    int M, int N, int K,
    bool out_fp32,
    cudaStream_t stream
);

// Strided-X BF16 Linear via cuBLASLt: Y[M, N] = X[M, K (stride ldX)] @ W[N, K]^T (zero-copy for SWA kv_up!)
void hy4_bf16_linear_strided_x_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* x_bf16,   // [M, ldX] (uses first K cols)
    int ldX,
    const __nv_bfloat16* w_bf16,   // [N, K]
    __nv_bfloat16*       y_out,    // [M, N]
    int M, int N, int K,
    cudaStream_t stream
);

void hy4_rmsnorm_sm120(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int T, int D, float eps, cudaStream_t stream
);

void hy4_silu_mul_sm120(
    const __nv_bfloat16* gu, // [T, 2*D] ([gate(D), up(D)])
    __nv_bfloat16*       out,// [T, D]
    int T, int D, float limit, // limit <= 0 => no clamp
    cudaStream_t stream
);

void hy4_sigmoid_mul_inplace_sm120(
    __nv_bfloat16* attn_out, const __nv_bfloat16* gate, int64_t numel, cudaStream_t stream
);

void hy4_add_inplace_sm120(
    __nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream
);

void hy4_add_rmsnorm_sm120(
    const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* w,
    __nv_bfloat16* out, int T, int D, float eps, cudaStream_t stream
);

// Exact FP32 logits sampling (greedy / top-k / top-p / temperature + optional top-16 logprobs)
struct Hy4SampleCfg {
    float    temperature;
    float    top_p;
    int32_t  top_k;
    uint64_t seed;
    int32_t  return_logprobs;
    int32_t  top_logprobs_num;
};

struct Hy4SampleOut {
    int32_t token_id;
    float   logprob;
    int32_t top_ids[16];
    float   top_logprobs[16];
};

void hy4_sample_f32_batch_sm120(
    const float*        logits_f32, // [B, V]
    const Hy4SampleCfg* d_cfg,      // [B]
    const int32_t*      d_step,     // [B]
    Hy4SampleOut*       d_out,      // [B]
    int B, int V, cudaStream_t stream
);

// DFly2.1 helpers (fuse012 + logit_correction + argmax)
void hy4_dfly_fuse012_sm120(
    __nv_bfloat16*       block_emb,  // [B, 7, 3072] updated in-place (slots 0, 1, 2)
    const __nv_bfloat16* fused,      // [B, 3072] = eh_proj(cat(enorm(emb0), hnorm(target_h)))
    const __nv_bfloat16* gate0,      // [3072]
    const __nv_bfloat16* gate1,      // [3072]
    const __nv_bfloat16* gate2,      // [3072]
    int B, cudaStream_t stream
);

void hy4_concat_norm2_sm120(
    const __nv_bfloat16* a, const __nv_bfloat16* wa, int a_row_stride, // [B, D] stride a_row_stride
    const __nv_bfloat16* b, const __nv_bfloat16* wb,                   // [B, D] contiguous
    __nv_bfloat16*       out,                                          // [B, 2*D]
    int B, int D, float eps, cudaStream_t stream
);

void hy4_scale_bf16_scalar_sm120(
    __nv_bfloat16* x, const __nv_bfloat16* d_scale_elem, int64_t numel, cudaStream_t stream
);

void hy4_bf16_add_argmax_sm120(
    const __nv_bfloat16* base_logits,  // [B, V] with row stride base_row_stride
    int                  base_row_stride,
    const __nv_bfloat16* delta_logits, // [B, V] contiguous
    int32_t*             out_ids,      // [B] with stride out_stride
    int                  out_stride,
    int B, int V, cudaStream_t stream
);

void hy4_bf16_to_f32_sm120(
    const __nv_bfloat16* src, float* dst, int64_t numel, cudaStream_t stream
);

// Zero-copy UVA embed_tokens gather ([T] token_ids -> [T, 3072] BF16 on GPU, 0 host sync, 0 VRAM!)
void hy4_uva_embed_gather_sm120(
    const __nv_bfloat16* uva_embed_tokens, // [120832, 3072] mapped host RAM
    const int32_t*       token_ids,        // [T] (strided by `id_stride`, default 1)
    int                  id_stride,
    __nv_bfloat16*       out_bf16,         // [T, 3072]
    int T, cudaStream_t stream
);

// Build [B, 7] DFly2.1 query token IDs = [bonus, MASK, ...] + positions [B, 7] (with optional MRoPE delta!)
void hy4_dfly_prep_block_sm120(
    const int32_t* d_verify_toks, // [B, 8] (slot 0 = bonus)
    const int32_t* d_past_lens,   // [B]
    int32_t*       out_block_ids, // [B, 7]
    int32_t*       out_block_pos, // [B, 7]
    int B, cudaStream_t stream,
    const int32_t* d_mrope_deltas = nullptr,
    const int32_t* d_state_slots  = nullptr
);

// Splice pre-encoded BF16 visual embeddings [num_vis, 3072] into x_hidden [T, 3072] where vis_src_idx[t] >= 0
void hy4_splice_vision_embeds_sm120(
    const int32_t*       d_vis_src_idx, // [T] (-1 = text, 0..num_vis-1 = visual index)
    const __nv_bfloat16* d_vis_embeds,  // [num_vis, 3072]
    __nv_bfloat16*       d_x_hidden,    // [T, 3072]
    int T, int num_vis, cudaStream_t stream
);

// Fused res += rmsnorm(o, w) for DFly2.1 post_proj_norm residual update
void hy4_rmsnorm_add_inplace_sm120(
    const __nv_bfloat16* src, const __nv_bfloat16* w, __nv_bfloat16* dst_res,
    int T, int D, float eps, cudaStream_t stream
);

// Gather [B] rows of h_dfly [B, 7, 3072] at fixed slot `s` and target_h [max_state, 3072] via d_state_slots
void hy4_gather_state_rows_sm120(
    const __nv_bfloat16* table, const int32_t* indices, __nv_bfloat16* out,
    int B, int D, cudaStream_t stream
);

// Lossless W=8 Speculative Verify output (per request b=0..B-1)
struct Hy4VerifyOut {
    int32_t num_accepted; // 1..8
    int32_t accepted_tokens[8];
    float   accepted_logprobs[8];
    int32_t top_ids[8][16];
    float   top_logprobs[8][16];
};

// Lossless W=8 Verify over Target FP32 logits [B, 8, V] vs drafted [B, 8] (slot 0 = bonus, slots 1..7 = drafts)
void hy4_verify_w8_sm120(
    const float*        logits_f32,   // [B, 8, V]
    const int32_t*      verify_toks,  // [B, 8]
    const Hy4SampleCfg* d_cfg,        // [B]
    const int32_t*      d_step,       // [B]
    Hy4VerifyOut*       d_out,        // [B]
    int B, int V, cudaStream_t stream,
    const int32_t*      d_verify_len = nullptr // optional [B], 1..8: accept no more rows than this
);

// Built-in DFly2.1 confidence head: conf[b] = sigmoid(w . [h_b ; low_b] + bias) estimates that
// this draft step is accepted, given that all earlier ones were.
void hy4_dfly_confidence_sm120(
    const __nv_bfloat16* h, int h_stride, // [B] rows of 3072
    const __nv_bfloat16* low,             // [B, 128] logit-correction bottleneck before slot scaling
    const __nv_bfloat16* w, const __nv_bfloat16* bias, float* conf, int B, cudaStream_t stream
);

// verify_len[b] = 1 + the number of leading drafts whose joint confidence is >= tau, at least
// min_len[b]. One threshold for the whole batch gives the verify rows to the requests with the
// highest expected gain, so the rows per request follow its confidence.
void hy4_dfly_verify_len_sm120(
    const float* conf, // [7, B]
    const int32_t* min_len, float tau, int32_t* verify_len, int B, cudaStream_t stream
);

// Commit accepted DFly2.1 anchor hidden + topk + 30L SWA verify KV after Verify picks num_accepted (1..8)
void hy4_verify_commit_states_sm120(
    const Hy4VerifyOut*  d_vout,          // [B]
    const int32_t*       d_state_slots,   // [B]
    const int32_t*       d_past_lens,     // [B]
    const __nv_bfloat16* d_verify_final_h,// [B, 8, 3072]
    __nv_bfloat16*       d_dfly_target_h, // [max_state_slots, 3072]
    const int32_t*       d_verify_topk,   // [5, B, 8, 2048]
    const int32_t*       d_verify_tlen,   // [5, B, 8]
    int32_t*             d_dfly_topk,     // [5, max_state_slots, 2048]
    int32_t*             d_dfly_tlen,     // [5, max_state_slots]
    const __nv_bfloat16* d_swa_verify_kv, // [30, B, 8, 576]
    __nv_bfloat16* const* d_swa_rings_ptr,// device array of 30 pointers -> [max_state_slots, 512, 576]
    int B, int max_state_slots, cudaStream_t stream
);

// Copy final prefill token's topk[2048] + len into DFly2.1 state slot
void hy4_copy_prefill_dfly_topk_sm120(
    const int32_t* src_topk_row, const int32_t* src_len_ptr,
    int32_t* dst_topk_row, int32_t* dst_len_ptr, cudaStream_t stream
);

// Unabsorbed SWA-512 Prefill FlashAttention-2/3 (30L, 64H, D=256 -> 1.51x fewer FLOPs than Absorbed, 0 spills!)
// Projects lin_swa_kv[L_kv, 512 (stride 576)] @ kv_b_w[28672, 512]^T -> kv_up_buf[L_kv, 64, 448],
// then runs XOR-swizzled ping-pong cp.async FlashAttention (Br=64, Bc=32, D=256) with exact learnable_sink_param!
void hy4_swa_unabsorbed_prefill_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full,      // [T, 64, 256] (already RoPE'd)
    const __nv_bfloat16* kv_b_w,      // [28672, 512]
    const float*         sink_f32,    // [64]
    const __nv_bfloat16* lin_swa_kv,  // [prev_n + T, 576] (c_kv[512] + k_pe[64])
    __nv_bfloat16*       kv_up_buf,   // reusable [>= (prev_n + T) * 28672] BF16 scratch (d_idx_scores_!)
    __nv_bfloat16*       attn_out,    // [T, 64, 256]
    int T, int prev_n,
    cudaStream_t stream
);

// Build physical KV slot indices [T] from page_table_row[max_pages] for positions [past_len .. past_len+T)
void hy4_build_kv_slots_prefill_sm120(
    const int32_t* page_table_row, int32_t* out_slots, int32_t* out_pos,
    int T, int past_len, cudaStream_t stream
);

// Build physical KV slot indices [B*W] from page_table[max_reqs, max_pages] for Decode/Verify
void hy4_build_kv_slots_decode_sm120(
    const int32_t* page_table, int max_pages_per_req,
    const int32_t* d_req_slots, const int32_t* d_past_lens,
    int32_t* out_slots, int32_t* out_pos, int32_t* out_row_req_slots,
    int B, int W, cudaStream_t stream
);

// Build tiered DSA KV write slots [B*W] into dsa_kv_slab_:
//   - W == 1 (Decode): TAIL_BASE + state_slot[b]*4 + (past_len[b] & 3)
//   - W >  1 (Verify): VERIFY_BASE + b*W + w (never touches committed Tail/Hot/Host!)
void hy4_build_tiered_write_slots_sm120(
    const int32_t* d_req_slots, const int32_t* d_state_slots, const int32_t* d_past_lens,
    int tail_tok_base, int verify_tok_base,
    int32_t* out_slots, int32_t* out_pos, int32_t* out_row_req_slots,
    int B, int W, cudaStream_t stream
);

// Expand d_past_lens[B] -> [B*W] committed_len per row (for Verify W=8 or DFly2.1)
void hy4_expand_committed_lens_sm120(
    const int32_t* d_past_lens, int32_t* out_row_comm_lens, int B, int W, int add_const, cudaStream_t stream
);

// Unpack last prev_n = min(past_len, 511) tokens from SWA ring[req_slot] into linear_kv[0..prev_n-1]
void hy4_swa_ring_unpack_sm120(
    const __nv_bfloat16* swa_kv_ring, // [max_reqs, 512, 576]
    __nv_bfloat16*       linear_kv,   // [prev_n + T, 576]
    int req_slot, int past_len, cudaStream_t stream
);

// Commit last min(T, 512) tokens from linear_kv[prev_n..prev_n+T-1] into SWA ring[req_slot]
void hy4_swa_ring_commit_sm120(
    const __nv_bfloat16* linear_kv,   // [prev_n + T, 576]
    __nv_bfloat16*       swa_kv_ring, // [max_reqs, 512, 576]
    int req_slot, int past_len, int T, cudaStream_t stream
);

// ============================================================================
// 4. Hybrid MLA Attention & Compact IndexPool — hy4_mla_sm120.cu
// ============================================================================

// Fused q_a_layernorm(1024) + kv_a_layernorm(512) from fused qkv_a [T, 1600]
void hy4_mla_qka_rmsnorm_sm120(
    const __nv_bfloat16* qkv_a,    // [T, 1600]
    const __nv_bfloat16* q_a_ln,   // [1024]
    const __nv_bfloat16* kv_a_ln,  // [512]
    __nv_bfloat16*       q_lora,   // [T, 1024]
    __nv_bfloat16*       kv_lora,  // [T, 512]
    int T, float eps, cudaStream_t stream
);

// Fused GPT-J RoPE(64) on q_full[T, H, 256] (cols 192..255) & k_pe[T, 64] (from qkv_a cols 1536..1599),
// plus write [kv_lora(512), k_pe_rot(64)] into paged DSA KV pool or SWA 512-ring!
void hy4_mla_rope_kv_write_sm120(
    __nv_bfloat16*       q_full,      // [T, H, 256] (in-place RoPE on [:, :, 192:256])
    const __nv_bfloat16* kv_lora,     // [T, 512]
    const __nv_bfloat16* k_pe_raw,    // [T, 64] with row stride `k_pe_stride` (e.g. 1600 from qkv_a!)
    int                  k_pe_stride,
    const int32_t*       positions,   // [T]
    double               rope_theta,  // 1e7 (DSA) or 1e4 (SWA)
    int T, int H,
    // Destination cache:
    bool                 is_swa,
    __nv_bfloat16*       dsa_kv_pool, // [num_pages, 16, 576] (for this DSA layer)
    const int32_t*       kv_slots,    // [T] physical slots (page*16 + off) for DSA
    __nv_bfloat16*       swa_kv_ring, // [max_reqs, 512, 576] (for this SWA layer)
    const int32_t*       req_slots,   // [T] request slot per token (for SWA)
    __nv_bfloat16*       k_pe_out,    // optional [T, 64] rotated k_pe for Prefill MHA
    cudaStream_t stream,
    const int32_t*       pos_3d             = nullptr, // optional [3, pos3d_stride] interleaved MRoPE [12,10,10]
    int                  pos3d_stride       = 0,
    const int32_t*       state_mrope_deltas = nullptr, // optional [max_state_slots] decode MRoPE delta
    const int32_t*       row_state_slots    = nullptr  // optional [T] state_slot per row
);

// Compact FlashIndexPool (16-tok page = 4 groups x 128B FP8 + 4 FP32 scales = 528 B/page!)
// Raw key tail ring: [max_reqs, 4, 128] BF16 per DSA layer (< 400 KB across all 12 layers!)
void hy4_indexpool_update_prefill_sm120(
    const __nv_bfloat16* khw_proj,   // [T, 144] (token_key is cols 0..127)
    const models::Hy4IndexerWeights& iw,
    int T, int past_len, int req_slot,
    const int32_t*       page_table_row, // [num_pages] physical 16-tok pages for this req
    __nv_bfloat16*       raw_tail_ring,  // [max_reqs, 4, 128]
    uint8_t*             idx_k_pool,     // [num_pages, 4, 128] fp8_e4m3
    float*               idx_s_pool,     // [num_pages, 4] fp32
    float eps, cudaStream_t stream,
    const int32_t*       pos_3d       = nullptr, // optional [3, pos3d_stride]
    int                  pos3d_stride = 0,
    const int32_t*       tail_pos3d   = nullptr  // optional [3] carried pos3d of open group's token 0
);

void hy4_indexpool_update_decode_sm120(
    const __nv_bfloat16* khw_proj,   // [B*W, 144]
    const models::Hy4IndexerWeights& iw,
    int B, int W,
    const int32_t*       d_past_lens,  // [B] (length BEFORE these W tokens)
    const int32_t*       d_req_slots,  // [B] (indexes page_table)
    const int32_t*       d_state_slots,// [B] (indexes raw_tail_ring)
    const int32_t*       page_table,   // [max_reqs, max_pages_per_req]
    int                  max_pages_per_req,
    __nv_bfloat16*       raw_tail_ring, // [max_state_slots, 4, 128]
    uint8_t*             idx_k_pool,    // [num_pages, 4, 128]
    float*               idx_s_pool,    // [num_pages, 4]
    float eps, cudaStream_t stream,
    const int32_t*       d_mrope_deltas = nullptr, // optional [max_state_slots]
    int32_t*             d_tail_pos3d   = nullptr  // optional [max_state_slots, 3]
);

// IndexPool Query + Scoring + Top-512 Group Selection -> Physical KV Slots [R, 2048] (-1 padded)
void hy4_indexpool_select_sm120(
    const __nv_bfloat16* q_idx_raw,   // [R, 16, 128]
    const __nv_bfloat16* khw_proj,    // [R, 144] (head_weights at cols 128..143!)
    const int32_t*       positions,   // [R]
    const int32_t*       req_slots,   // [R]
    const int32_t*       page_table,  // [max_reqs, max_pages_per_req]
    int                  max_pages_per_req,
    const uint8_t*       idx_k_pool,  // [num_pages, 4, 128]
    const float*         idx_s_pool,  // [num_pages, 4]
    uint8_t*             scratch_q_fp8, // [R, 16, 128]
    float*               scratch_w_f32, // [R, 16]
    float*               scratch_scores,// [R, max_groups] (only used when max_groups > 512)
    int32_t*             out_topk_slots,// [R, 2048] physical KV slots OR logical tok_pos (when output_logical_pos=true)
    int32_t*             out_topk_lens, // [R] actual valid slot count <= 2048
    int R, int max_seq_len, cudaStream_t stream,
    bool same_req_slot = false,
    const int32_t*       pos_3d             = nullptr,
    int                  pos3d_stride       = 0,
    const int32_t*       state_mrope_deltas = nullptr,
    const int32_t*       row_state_slots    = nullptr,
    bool ordered = false, // stable logical ordering for ties and output groups
    bool output_logical_pos = false // true => emit logical token positions 0..seq_len-1 for Tiered Sparse KV!
);

// Absorbed MLA Decode/Verify Attention (handles BOTH Target DSA/SWA and DFly2.1 5L!)
struct Hy4MlaSplitKScratch {
    float* partial_o   = nullptr; // [max_R * 64 * max_splits * 512]
    float* partial_lse = nullptr; // [max_R * 64 * max_splits]
    int    max_splits  = 16;
};

// Computes absorbed Q_nope @ W_UK (via cuBLAS StridedBatchedEx), runs Split-KV FlashMLA
// with exact learnable_sink_param folding, and projects Attn_latent @ W_UV^T -> attn_out [R, H*256]!
void hy4_mla_decode_absorbed_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full,        // [R, H, 256] (q_nope[192] + q_pe_rot[64])
    const __nv_bfloat16* kv_b_w,        // [H*448, 512] BF16
    const float*         sink_f32,      // [H] FP32
    __nv_bfloat16*       q_abs_buf,     // [R, H, 512] scratch
    __nv_bfloat16*       attn_lat_buf,  // [R, H, 512] scratch
    __nv_bfloat16*       attn_out,      // [R, H*256] output
    int R, int H, int max_kv_len,
    bool                 is_swa,
    // DSA sparse inputs:
    const __nv_bfloat16* dsa_kv_pool,   // [num_pages, 16, 576]
    const int32_t*       topk_slots,    // [R, topk_stride] physical KV slots
    const int32_t*       topk_lens,     // [R] valid slot counts
    int                  topk_stride,   // 2048 (Target) or 2064 (DFly2.1)
    // SWA ring inputs:
    const __nv_bfloat16* swa_kv_ring,   // [max_reqs, 512, 576]
    const int32_t*       positions,     // [R] token positions
    const int32_t*       req_slots,     // [R] request slot per row
    Hy4MlaSplitKScratch& sk,
    cudaStream_t stream, int row_base = 0, int row_count = 0
);

// Absorbed DFly2.1 5L MLA Attention (KV_MODE=3): attends to Target DSA KV pool via target_topk
// + causal draft-block self KV [B, 7, 576] with exact learnable_sink_param folding!
void hy4_mla_dfly_attn_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full,           // [B*7, 32, 256]
    const __nv_bfloat16* kv_b_w,           // [32*448, 512] BF16
    const float*         sink_f32,         // [32] FP32
    __nv_bfloat16*       q_abs_buf,        // [B*7, 32, 512]
    __nv_bfloat16*       attn_lat_buf,     // [B*7, 32, 512]
    __nv_bfloat16*       attn_out,         // [B*7, 32*256]
    int B, int max_kv_len,
    const __nv_bfloat16* dsa_kv_pool,      // [num_pages, 16, 576] (Target DSA layer {25,29,33,37,41})
    const int32_t*       dfly_target_topk, // [max_state_slots, 2048]
    const int32_t*       dfly_target_tlen, // [max_state_slots]
    const int32_t*       d_state_slots,    // [B]
    const __nv_bfloat16* dfly_self_kv,     // [B, 7, 576]
    Hy4MlaSplitKScratch& sk,
    cudaStream_t stream
);

// Absorbed SWA-512 Verify Attention (KV_MODE=4): attends to untouched swa_kv_ring + causal verify_kv [B, W, 576]!
void hy4_mla_swa_verify_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full,        // [B*W, 64, 256]
    const __nv_bfloat16* kv_b_w,        // [64*448, 512] BF16
    const float*         sink_f32,      // [64] FP32
    __nv_bfloat16*       q_abs_buf,     // [B*W, 64, 512]
    __nv_bfloat16*       attn_lat_buf,  // [B*W, 64, 512]
    __nv_bfloat16*       attn_out,      // [B*W, 64*256]
    int B, int W, int max_kv_len,
    const __nv_bfloat16* swa_kv_ring,   // [max_state_slots, 512, 576] (UNTOUCHED during verify!)
    const __nv_bfloat16* swa_verify_kv, // [B, W, 576]
    const int32_t*       d_past_lens,   // [B]
    const int32_t*       d_state_slots, // [B]
    Hy4MlaSplitKScratch& sk,
    cudaStream_t stream
);

// Verify-safe IndexPool: snapshot raw_tail_ring -> update for W tokens -> restore & commit ONLY n_acc accepted tokens!
void hy4_indexpool_snapshot_tail_sm120(
    const __nv_bfloat16* raw_tail_ring, // [max_state_slots, 4, 128]
    __nv_bfloat16*       backup_tail,   // [B, 4, 128]
    const int32_t*       d_state_slots, // [B]
    int B, cudaStream_t stream
);

void hy4_indexpool_commit_accepted_sm120(
    const __nv_bfloat16* khw_verify,    // [B*W, 144] (saved khw for this DSA layer)
    const __nv_bfloat16* backup_tail,   // [B, 4, 128]
    const models::Hy4IndexerWeights& iw,
    int B, int W,
    const int32_t*       d_past_lens,   // [B]
    const int32_t*       d_req_slots,   // [B]
    const int32_t*       d_state_slots, // [B]
    const Hy4VerifyOut*  d_vout,        // [B]
    const int32_t*       page_table,    // [max_reqs, max_pages_per_req]
    int                  max_pages_per_req,
    __nv_bfloat16*       raw_tail_ring, // [max_state_slots, 4, 128]
    uint8_t*             idx_k_pool,    // [num_pages, 4, 128]
    float*               idx_s_pool,    // [num_pages, 4]
    float eps, cudaStream_t stream
);

// Prefill FlashMLA Attention (query tile of length M_tile; for SWA reads linear_swa_kv [prev_n + chunk_T, 576])
void hy4_mla_prefill_tile_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* q_full_tile,   // [M_tile, H, 256] (q_nope + q_pe_rot)
    const __nv_bfloat16* kv_b_w,        // [H*448, 512] BF16
    const float*         sink_f32,      // [H] FP32
    __nv_bfloat16*       q_abs_buf,     // [M_tile, H, 512] scratch
    __nv_bfloat16*       attn_lat_buf,  // [M_tile, H, 512] scratch
    __nv_bfloat16*       attn_out_tile, // [M_tile, H*256]
    int M_tile, int max_kv_len, int H,
    bool                 is_swa,
    const __nv_bfloat16* dsa_kv_pool,   // [num_pages, 16, 576]
    const int32_t*       topk_slots,    // [M_tile, 2048] (when !is_swa)
    const int32_t*       topk_lens,     // [M_tile]
    const __nv_bfloat16* linear_swa_kv, // [prev_n + chunk_T, 576] (when is_swa)
    int                  lin_tile_off,  // linear index of first query in linear_swa_kv
    int32_t*             d_tmp_pos,     // [M_tile] scratch int32
    Hy4MlaSplitKScratch& sk,
    cudaStream_t stream, int row_base = 0, int row_count = 0
);

// ============================================================================
// 5. Qwen4-Inspired SM120 Dual-Path NVFP4 LatentMoE — hy4_moe_sm120.cu
// ============================================================================

struct Hy4MoeScratch {
    __nv_bfloat16* router_logits = nullptr; // [max_T, 512]
    int32_t*       topk_ids      = nullptr; // [max_T, 16]
    float*         topk_weights  = nullptr; // [max_T, 16]
    // Grouping buffers (512 experts)
    int32_t*       exp_counts    = nullptr; // [512]
    int32_t*       exp_offsets   = nullptr; // [513]
    int32_t*       exp_cursors   = nullptr; // [512]
    int32_t*       sorted_tok    = nullptr; // [max_T * 16] (token index)
    float*         sorted_w      = nullptr; // [max_T * 16] (routing weight)
    int32_t*       active_exps   = nullptr; // [512]
    int32_t*       num_active    = nullptr; // [1]
    // Intermediate buffers
    __nv_bfloat16* act_mid       = nullptr; // [max_T * 16, 1536] (SwiGLU output per assignment)
    // W4A4 quantized activation buffers (for native SM120 mma.sync.mxf4nvf4 grouped path!)
    uint8_t*       x_fp4_q       = nullptr; // [max_T * 16, 768]
    uint8_t*       x_fp4_sf      = nullptr; // [max_T * 16, 96]
    uint8_t*       mid_fp4_q     = nullptr; // [max_T * 16, 768]
    uint8_t*       mid_fp4_sf    = nullptr; // [max_T * 16, 96]
    float*         routed_f32    = nullptr; // [max_T, 1536] FP32 accumulation
    int32_t*       tile_expert   = nullptr; // [max_tiles] (for persistent M-tile MMA dispatch)
    int32_t*       tile_m_off    = nullptr; // [max_tiles]
    int32_t*       num_tiles     = nullptr; // [1]
    // Optional W4A4 diagnostic. Both buffers are null for atomic accumulation.
    int32_t*       sorted_route  = nullptr; // grouped assignment -> token * 16 + rank
    float*         w2_partials   = nullptr; // [max_T, 16, 1536], replaces act_mid
    // Optional [T / 8]: rows b * 8 + w with w >= row_len[b] skip the routed experts.
    // Their routed output is zero; every other row is unchanged.
    const int32_t* row_len       = nullptr;
};

// Full LatentMoE Routed Experts execution:
//   1. Router BF16 GEMM + Sigmoid + e_score_correction_bias -> Top-16 (norm * 3.998)
//   2. GPU Token-Expert Grouping (512 experts)
//   3. Dual-Path NVFP4 Experts (1536 -> 1536 -> 1536, swiglu_limit=10.0):
//      - Small T (Decode/Verify): Qwen4-style fused cvt.rn.f16x2.e2m1x2 GEMV + SwiGLU-limit!
//      - Large T (Prefill/High-B): Native SM120 mma.sync.mxf4nvf4.m16n8k64 Grouped-MoE W4A4!
//      - `force_w4a16=true`: exact BF16-act x NVFP4-wt reference mode (for R1_W4A16 parity!)
void hy4_latent_moe_routed_sm120(
    hal::StreamPool& streams,
    const __nv_bfloat16* x_full,     // [T, 3072] (for router gate)
    const __nv_bfloat16* x_lat,      // [T, 1536] (= routed_expert_down_proj(x_full))
    const models::Hy4MoeWeights& moe,
    __nv_bfloat16*       routed_lat, // [T, 1536] output (before routed_expert_up_proj)
    int T,
    bool force_w4a16,
    Hy4MoeScratch& scratch,
    cudaStream_t stream,
    bool router_ready = false // grouped prefill already projected each segment into router_logits
);

// M==1 Pre-Routed LatentMoE (uses router_logits & zeroed routed_f32 from hy4_moe_dx_3in1_m1_sm120, 16-CTA parallel quant!)
void hy4_latent_moe_routed_m1_prerouted_sm120(
    const __nv_bfloat16* x_lat,
    const models::Hy4MoeWeights& moe,
    Hy4MoeScratch& scratch,
    cudaStream_t stream
);

} // namespace magnon::sm120
