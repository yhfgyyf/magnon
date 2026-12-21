#pragma once
// Magnon DFlash2-FP8 Speculative Draft Model IR, SWA-2048 Ring KV Cache & Runtime

#include "magnon/c_api.h"
#include "magnon/hal/arena.hpp"
#include "magnon/hal/kernel_registry.hpp"
#include "magnon/ir/tensor.hpp"
#include "magnon/kernels/w4_lmhead_sm89.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace magnon::dflash2 {

struct DFlash2Config {
    static constexpr int VOCAB_SIZE          = 248320;
    static constexpr int HIDDEN_SIZE         = 2048;
    static constexpr int INTER_SIZE          = 6144;
    static constexpr int NUM_LAYERS          = 5;
    static constexpr int NUM_Q_HEADS         = 16;
    static constexpr int NUM_KV_HEADS        = 2;
    static constexpr int HEAD_DIM            = 128;
    static constexpr int ROTARY_DIM          = 128; // Full NeoX RoPE (partial_rotary_factor=1.0)
    static constexpr float ROPE_THETA        = 10000000.0f;
    static constexpr int SWA_WINDOW          = 2048;
    static constexpr int BLOCK_SIZE          = 8;
    static constexpr int NUM_DRAFT_TOKENS    = 7;   // block_size - 1
    static constexpr int MASK_TOKEN_ID       = 248077;
    static constexpr int CONV_TAPS           = 2;
    static constexpr int CONV_GROUP_SIZE     = 16;
    static constexpr int CONV_NUM_GROUPS     = HIDDEN_SIZE / CONV_GROUP_SIZE; // 128
    static constexpr int SELECTOR_RANK       = 256;
    static constexpr int SELECTOR_TOP_K      = 16;
    static constexpr int NUM_TARGET_LAYERS   = 5;
    // Target layers whose `attn_hc.mix` output (`post_next_hc_mix`) is captured:
    // completed target_layer_ids = [19, 23, 27, 31, 35] => capture at attn_hc.mix of [20, 24, 28, 32, 36]!
    static constexpr int CAPTURE_AT_LAYERS[5] = {20, 24, 28, 32, 36};
    static constexpr float RMS_NORM_EPS      = 1e-6f;
};

struct DFlashConvWeights {
    ir::TensorView base_kernel;       // [2, 2, 2048] bf16
    ir::LinearWeight kernel_proj;     // [512, 2048] bf16
};

struct DFlashLayerWeights {
    ir::TensorView input_layernorm;          // [2048] bf16 (plain RMSNorm)
    ir::TensorView post_attention_layernorm; // [2048] bf16 (plain RMSNorm)
    DFlashConvWeights attn_conv;
    DFlashConvWeights mlp_conv;
    ir::Fp8PcLinearWeight q_proj;            // [2048, 2048] fp8 + f32[2048]
    ir::Fp8PcLinearWeight k_proj;            // [256, 2048]
    ir::Fp8PcLinearWeight v_proj;            // [256, 2048]
    ir::Fp8PcLinearWeight o_proj;            // [2048, 2048]
    ir::TensorView q_norm;                   // [128] bf16 (plain RMSNorm)
    ir::TensorView k_norm;                   // [128] bf16 (plain RMSNorm)
    ir::Fp8PcLinearWeight gate_proj;         // [6144, 2048]
    ir::Fp8PcLinearWeight up_proj;           // [6144, 2048]
    ir::Fp8PcLinearWeight down_proj;         // [2048, 6144]
};

struct DFlash2Weights {
    ir::Fp8PcLinearWeight fc;                // [2048, 10240]
    ir::TensorView hidden_norm;              // [2048] bf16 (plain RMSNorm)
    ir::TensorView final_norm;               // [2048] bf16 (plain RMSNorm)
    ir::LinearWeight sel_hidden_proj;        // [256, 2048] bf16
    ir::TensorView sel_pred_codebook;        // [248320, 256] bf16
    ir::TensorView sel_succ_codebook;        // [248320, 256] bf16
    DFlashLayerWeights layers[DFlash2Config::NUM_LAYERS];
};

struct DFlash2Runtime {
    bool enabled = false;
    DFlash2Weights w{};

    hal::StaticGpuArena scratch_arena;
    hal::StaticGpuArena kv_arena;

    int max_slots = 32;
    int max_mamba_slots = 32;
    int max_ctx_tokens = 8192;
    int max_rope_len = 1048576;

    // Precomputed FP32 Full RoPE inv_freq [64] stored in rope_cos (exact on-the-fly sincosf -> unlimited ctx, 0 OOB, -128MB VRAM!)
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;

    // SWA-2048 Ring KV Cache: [5, max_mamba_slots, 2048, 2, 128] bf16 (~10.5 MB per slot)
    __nv_bfloat16* kv_k = nullptr;
    __nv_bfloat16* kv_v = nullptr;

    // Scratch buffers (all static in scratch_arena)
    __nv_bfloat16* ctx_hidden  = nullptr; // [max_ctx_tokens, 2048]
    __nv_bfloat16* ctx_k       = nullptr; // [max_ctx_tokens, 256]
    __nv_bfloat16* ctx_v       = nullptr; // [max_ctx_tokens, 256]
    uint8_t*       fp8_act_q   = nullptr; // [max_ctx_tokens, 10240] u8 (for cuBLASLt FP8)
    float*         fp8_act_s   = nullptr; // [max_ctx_tokens] f32
    float*         fp8_out_f32 = nullptr; // [max_ctx_tokens, 6144] f32 (for cuBLASLt FP8 -> scale -> bf16)

    // Draft block buffers (max_slots * 8 tokens)
    int32_t*       d_block_ids   = nullptr; // [max_slots * 8]
    int32_t*       d_anchor_ids  = nullptr; // [max_slots]
    int32_t*       d_slot_ids    = nullptr; // [max_slots]
    int32_t*       d_ctx_lens    = nullptr; // [max_slots] (number of ctx tokens already in draft KV)
    __nv_bfloat16* h_cur         = nullptr; // [max_slots * 8, 2048]
    __nv_bfloat16* h_res         = nullptr; // [max_slots * 8, 2048]
    __nv_bfloat16* h_conv        = nullptr; // [max_slots * 8, 2048]
    __nv_bfloat16* conv_coeff    = nullptr; // [max_slots * 8, 512]
    __nv_bfloat16* q_buf         = nullptr; // [max_slots * 8, 2048]
    __nv_bfloat16* k_buf         = nullptr; // [max_slots * 8, 256]
    __nv_bfloat16* v_buf         = nullptr; // [max_slots * 8, 256]
    __nv_bfloat16* attn_out      = nullptr; // [max_slots * 8, 2048]
    __nv_bfloat16* mlp_gate      = nullptr; // [max_slots * 8, 6144]
    __nv_bfloat16* mlp_up        = nullptr; // [max_slots * 8, 6144]
    __nv_bfloat16* mlp_act       = nullptr; // [max_slots * 8, 6144]
    __nv_bfloat16* pred_hidden   = nullptr; // [max_slots * 7, 2048]
    __nv_bfloat16* pred_logits   = nullptr; // [max_slots * 7, 248320]
    int32_t*       cand_ids      = nullptr; // [max_slots * 7, 16]
    float*         cand_vals     = nullptr; // [max_slots * 7, 16]
    __nv_bfloat16* sel_h_proj    = nullptr; // [max_slots * 7, 256]
    float*         sel_scores    = nullptr; // [max_slots * 7, 16, 16]
    int32_t*       draft_tokens  = nullptr; // [max_slots, 8] = [anchor, d1..d7]
    float*         draft_q_rows  = nullptr; // [max_slots, 7, 16]
    float*         d_uniforms    = nullptr; // [max_slots, 7]
    float*         d_temps       = nullptr; // [max_slots]
    int8_t*        d_greedy_mask = nullptr; // [max_slots]

    // Split-KV Tensor Core SWA attention scratch (max B * num_splits = 128 -> 8.45 MB)
    static constexpr int SWA_MAX_SPLIT_SLOTS = 128;
    float*         swa_part_o    = nullptr; // [128, 2, 64, 128]
    float*         swa_part_lse  = nullptr; // [128, 2, 64]

    bool try_bind_weights(const std::unordered_map<std::string, ir::TensorView>& tensors);
    void allocate_pools(int max_running_reqs, int max_mamba_cache, int max_chunk_toks, cudaStream_t stream);
    void clone_slot(int src_mamba_slot, int dst_mamba_slot, cudaStream_t stream);

    // Project target aux hidden [T, 10240] -> ctx_hidden [T, 2048] and append K/V to draft SWA-2048 ring for `slot` at `[start_pos .. start_pos + T)`
    void append_context_single(
        const __nv_bfloat16* target_aux_10240,
        int T,
        int start_pos,
        int slot,
        hal::StreamPool& streams,
        cudaStream_t stream
    );

    // Zero-host-sync batched context append for `B` requests x `W` tokens (stores only `t < d_accept_lens[b]`)
    void append_context_batch(
        const __nv_bfloat16* target_aux_10240, // [B * W, 10240]
        int B, int W,
        const int32_t* d_mamba_slots,          // [B]
        const int32_t* d_start_pos,            // [B]
        const int32_t* d_accept_lens,          // [B] (nullable => store all W)
        hal::StreamPool& streams,
        cudaStream_t stream
    );

    // Single-pass ragged batched short prefill context append (`total_M = sum(L_b) <= 2048`)
    void append_context_ragged(
        const __nv_bfloat16* target_aux_10240, // [total_M, 10240]
        int B, int total_M,
        const int32_t* d_mamba_slots,          // [B]
        const int32_t* d_start_pos,            // [B]
        const int32_t* d_tok_req,              // [total_M]
        const int32_t* d_tok_pos,              // [total_M]
        hal::StreamPool& streams,
        cudaStream_t stream
    );

    // Pure-GPU propose using already-uploaded device descriptors (`d_slot_ids`, `d_ctx_lens`, `d_anchor_ids`, `d_temps`, `d_greedy_mask`, `d_uniforms`) — 100% CUDA Graph safe!
    void propose_batch_from_dev(
        int B,
        const __nv_bfloat16* target_embed_tokens,
        const ir::LinearWeight& target_lm_head,
        hal::KernelBackend& backend,
        hal::StreamPool& streams,
        cudaStream_t stream,
        const sm89::W4LmHeadIndex* w4_idx = nullptr,
        sm89::W4LmHeadWorkspace* w4_ws = nullptr
    );

    // Propose 7 draft tokens for batch of `B` requests -> writes `draft_tokens [B, 8]` (anchor + 7 drafted) on GPU & optional host copy
    void propose_batch(
        int B,
        const int32_t* host_slots,
        const int32_t* host_ctx_lens,     // current committed seq_len (anchor goes at pos = ctx_len)
        const int32_t* host_anchor_ids,
        const float*   host_temps,        // 0.0f = greedy
        const uint64_t* host_seeds,
        const __nv_bfloat16* target_embed_tokens,
        const ir::LinearWeight& target_lm_head,
        hal::KernelBackend& backend,
        hal::StreamPool& streams,
        cudaStream_t stream,
        int32_t* out_host_block_tokens_b8, // optional [B * 8]
        const sm89::W4LmHeadIndex* w4_idx = nullptr,
        sm89::W4LmHeadWorkspace* w4_ws = nullptr
    );
};

// CUDA kernel launchers (implemented in engine/kernels/sm89/dflash2_sm89.cu)
void launch_dflash_init_rope(float* cos_tab, float* sin_tab, int max_len, int half_rot, float theta, cudaStream_t s);

void launch_fp8_pc_linear_sm89(
    const __nv_bfloat16* x_bf16,
    const ir::Fp8PcLinearWeight& w,
    __nv_bfloat16* y_bf16,
    int M,
    uint8_t* act_q_scratch,
    float*   act_s_scratch,
    float*   out_f32_scratch,
    hal::StreamPool& streams,
    cudaStream_t s,
    bool x_already_quantized = false
);

void launch_dflash_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int M, int H, float eps, cudaStream_t s);
void launch_dflash_add_rmsnorm(const __nv_bfloat16* x, __nv_bfloat16* res, const __nv_bfloat16* w, __nv_bfloat16* y, int M, int H, float eps, cudaStream_t s);
void launch_dflash_grouped_conv(
    const __nv_bfloat16* x, const __nv_bfloat16* coeff_512, const __nv_bfloat16* base_kernel,
    __nv_bfloat16* y, int M, int side, cudaStream_t s
);
void launch_dflash_ctx_k_norm_rope_store(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_norm_w,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* kv_k_layer, __nv_bfloat16* kv_v_layer,
    int T, int start_pos, int slot, int max_slots, float eps, cudaStream_t s
);
void launch_dflash_ctx_k_norm_rope_store_batched(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw, const __nv_bfloat16* k_norm_w,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* kv_k_layer, __nv_bfloat16* kv_v_layer,
    const int32_t* d_mamba_slots, const int32_t* d_start_pos, const int32_t* d_accept_lens,
    int B, int W, float eps, cudaStream_t s,
    const int32_t* d_tok_req = nullptr, const int32_t* d_tok_pos = nullptr, int total_M = 0
);
void launch_dflash_block_embed(
    const int32_t* anchor_ids, const __nv_bfloat16* embed_w, __nv_bfloat16* out_h, int B, cudaStream_t s
);
void launch_dflash_block_qk_norm_rope(
    __nv_bfloat16* q, __nv_bfloat16* k,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    const float* rope_cos, const float* rope_sin,
    const int32_t* ctx_lens, int B, float eps, cudaStream_t s
);
void launch_dflash_block_swa_attn(
    const __nv_bfloat16* q, const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const __nv_bfloat16* kv_k_layer, const __nv_bfloat16* kv_v_layer,
    const int32_t* slot_ids, const int32_t* ctx_lens,
    __nv_bfloat16* out, int B, int max_slots, cudaStream_t s,
    float* part_o = nullptr, float* part_lse = nullptr
);
void launch_dflash_swiglu(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int M, int I, cudaStream_t s);
void launch_dflash_extract_pred_hidden(const __nv_bfloat16* h_b8, __nv_bfloat16* h_b7, int B, cudaStream_t s);
void launch_dflash_topk16_bf16(const __nv_bfloat16* logits, int32_t* out_ids, float* out_vals, int rows, int vocab, cudaStream_t s);
void launch_dflash_selector_score_and_walk(
    const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const __nv_bfloat16* h_proj, const int32_t* cand_ids, const float* cand_vals,
    const int32_t* anchor_ids, const float* uniforms, const float* temps, const int8_t* greedy_mask,
    float* scores_scratch, int32_t* out_block_tokens_b8, float* out_q_rows,
    int B, cudaStream_t s
);

} // namespace magnon::dflash2
