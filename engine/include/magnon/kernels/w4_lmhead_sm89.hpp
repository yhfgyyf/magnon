#pragma once
// Magnon SM89 Unified W4 Group-512 LM Head (DP4A Small-M + 3-Stage IMMA Big-M + Exact BF16 Top-64 Rerank)
// Shared by BOTH Target Greedy LM Head (K=1) AND Draft DFlash2 Top-16 LM Head (K=16)!
// Total weight index: 256.3 MB (V=248320, K=2048); zero runtime allocations; 100% CUDA Graph safe.

#include "magnon/kernels/qsa_batched_sm89.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm89 {

struct W4LmHeadIndex {
    static constexpr int K_FIXED  = 2048;
    static constexpr int NUM_G512 = 4;

    uint8_t* w_w4     = nullptr; // [V, 1024] uint8 (biased uint4 [0..14], lo=k[0..15], hi=k[16..31])
    __half*  w_scales = nullptr; // [V, 4] fp16 Group-512 scales
    int      vocab    = 0;
    bool     ready    = false;
};

struct W4LmHeadWorkspace {
    static constexpr int MAX_M      = 256;
    static constexpr int NUM_SPLITS = 128;
    static constexpr int SPLIT_R    = 4;
    static constexpr int MAX_K      = 32;

    int8_t*   x_q       = nullptr; // [MAX_M, 2048]
    float*    x_s       = nullptr; // [MAX_M, 4]
    float*    x_bias    = nullptr; // [MAX_M, 4]
    uint64_t* split_top = nullptr; // [NUM_SPLITS, MAX_M, SPLIT_R]
    int32_t*  next_tile = nullptr; // [1]
    int32_t*  out_ids   = nullptr; // [MAX_M, MAX_K]
    float*    out_vals  = nullptr; // [MAX_M, MAX_K]
    int32_t*  row_tok   = nullptr; // [MAX_M] scratch for Top-32 stochastic verify
    int8_t*   row_acc   = nullptr; // [MAX_M] scratch for Top-32 stochastic verify
};

// Configure dynamic shared memory attributes ONCE at init (NEVER inside CUDA Graph capture!)
void w4_lmhead_init_attrs();

// Pack W_bf16 [V, 2048] -> W4 Group-512 index (~5 ms on RTX 4090)
void w4_lmhead_pack_sm89(
    const __nv_bfloat16* w_bf16,
    W4LmHeadIndex& idx,
    int vocab_size,
    cudaStream_t stream
);

// Unified W4 Screen + Exact BF16 Top-64 Rerank -> Top-K exact BF16 token IDs (+ optional FP32 scores)
// M in [1..256], K_out in [1..32] (e.g., K_out=1 for Target greedy, K_out=16 for DFlash2 draft!)
void w4_lmhead_topk_sm89(
    const __nv_bfloat16* x_bf16,    // [M, 2048]
    const W4LmHeadIndex& idx,
    const __nv_bfloat16* w_bf16,    // [V, 2048] original BF16 lm_head weights for exact Stage-2 rerank!
    W4LmHeadWorkspace& ws,
    int M,
    int K_out,
    float* out_vals_f32,            // optional [M, K_out] FP32 (nullable)
    int32_t* out_ids_i32,           // [M, K_out] int32
    cudaStream_t stream
);

// Ultra-fast 1.5us GPU Greedy Speculative Verification directly from W4-LMHead Top-1 IDs [B*W]
// (Eliminates 127 MB BF16 logits write + scan when temp == 0 && !return_logprobs!)
void verify_greedy_from_top1_sm89(
    const int32_t* d_top1_ids,      // [B * W] int32 (or [B] when W == 1)
    const int32_t* d_draft_tokens_b8, // [B, 8] int32 (used when W > 1, else nullptr)
    int32_t* d_accept_lens,         // [B] out
    int32_t* d_accepted_tokens_b8,  // [B, 8] out
    GpuAcceptOutput* d_out,         // [B] out
    int B,
    int W,
    cudaStream_t stream,
    const int32_t* d_active_b = nullptr
);

// Exact BF16 Top-32 Stochastic/Mixed Speculative Verify (for batches where return_logprobs==0 && (temp==0 || top_k<=32))
// 1 warp per row (~4 us for B=32, W=8!) — mathematically exact top_k -> top_p -> rejection sampling!
void sample_and_verify_from_topk32_sm89(
    const int32_t* d_top32_ids,      // [B * W, 32] sorted descending
    const float*   d_top32_vals,     // [B * W, 32] exact BF16 logits (as FP32)
    const int32_t* d_draft_tokens_b8,// [B, 8] or nullptr
    const int32_t* d_cand_ids,       // [B, 7, 16] or nullptr
    const float*   d_draft_q_rows,   // [B, 7, 16] or nullptr
    const GpuSamplingConfig* d_cfgs, // [B]
    const int32_t* d_step_counters,  // [B]
    W4LmHeadWorkspace& ws,
    int32_t* d_accept_lens,          // [B] out
    int32_t* d_accepted_tokens_b8,   // [B, 8] out
    GpuAcceptOutput* d_out,          // [B] out
    int B,
    int W,
    cudaStream_t stream,
    const int32_t* d_active_b = nullptr
);

} // namespace magnon::sm89
