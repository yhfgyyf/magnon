#pragma once
// Magnon SM120 (Blackwell RTX PRO 6000) Kernel Declarations for Muse-Glimmer-1.5-30B-NVFP4
// All kernels are engineered for zero register spills (LDL=0, STL=0) and >=85-95% GDDR7/TC ceilings.

#include "magnon/c_api.h"
#include "magnon/hal/kernel_registry.hpp"
#include "magnon/ir/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm120 {

// ============================================================================
// Constants (Muse-Glimmer-1.5-30B-NVFP4 Verified Math Contract)
// ============================================================================
static constexpr int   MUSE_NUM_LAYERS     = 52;
static constexpr int   MUSE_NUM_GLOBAL     = 13;   // L % 4 == 3
static constexpr int   MUSE_NUM_SWA        = 39;   // L % 4 != 3
static constexpr int   MUSE_HIDDEN         = 6656;
static constexpr int   MUSE_INTERMEDIATE   = 19968;
static constexpr int   MUSE_VOCAB          = 202048;
static constexpr int   MUSE_NUM_Q_HEADS    = 32;
static constexpr int   MUSE_NUM_KV_HEADS   = 2;
static constexpr int   MUSE_GQA_RATIO      = 16;   // 32 / 2
static constexpr int   MUSE_HEAD_DIM       = 128;
static constexpr int   MUSE_QKVG_OUT       = 8704; // 4096 (Q) + 256 (K) + 256 (V) + 4096 (Gate)
static constexpr int   MUSE_PAGE_SIZE      = 16;
static constexpr int   MUSE_SWA_WINDOW     = 2048;
static constexpr float MUSE_RMS_EPS        = 1e-5f;
static constexpr float MUSE_POST_RMS_EPS   = 1e-8f;
static constexpr float MUSE_QK_SCALE       = 3.87f;
static constexpr float MUSE_ATTN_SCALE     = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr float MUSE_ROPE_THETA     = 500000.0f;
static constexpr float MUSE_LM_OUT_MULT    = 0.19611613513818404f; // 1 / sqrt(26)
static constexpr float MUSE_LM_SOFTCAP     = 20.0f;

// Helper: round up to multiple of `align` (power of 2)
inline constexpr int64_t round_up_p2(int64_t x, int64_t align) {
    return (x + align - 1) & ~(align - 1);
}

// Required swizzled scale factor buffer size in bytes for [rows, cols_k] NVFP4 matrix
inline constexpr size_t nvfp4_swizzled_sf_bytes(int64_t rows, int64_t k) {
    int64_t r_pad = round_up_p2(rows, 128);
    int64_t c_pad = round_up_p2(k / 16, 4);
    return static_cast<size_t>(r_pad * c_pad);
}

// ============================================================================
// 1. NVFP4 Scale Swizzling, Embedding, W4A4 & W4A16 GEMM / GEMV (nvfp4_gemm_sm120.cu)
// ============================================================================

// Pre-swizzle linear FP8-E4M3 block scales [N, K/16] into cuBLASLt 128x4 VEC16_UE4M3 layout.
// Zero-fills all padding rows/cols. Called once per weight during finalize_load.
void swizzle_nvfp4_scales_sm120(
    const uint8_t* src_linear_sf,   // [N, K/16] fp8_e4m3
    uint8_t*       dst_swizzled_sf, // [round_up(N,128), round_up(K/16,4)] fp8_e4m3
    int64_t N, int64_t K,
    cudaStream_t stream
);

// Fast SM120 NVFP4 block-16 weight dequantization -> BF16 [N, K]
void dequant_nvfp4_to_bf16_sm120(
    const uint8_t* qdata,       // [N, K/2]
    const uint8_t* block_scale, // [N, K/16] linear fp8_e4m3
    float          weight_scale2,
    __nv_bfloat16* out_bf16,    // [N, K]
    int64_t N, int64_t K,
    cudaStream_t stream
);

// NVFP4 Embedding Lookup [T] -> BF16 [T, H], with optional weightless FP32 embed_norm (eps=1e-5).
// Target model uses apply_embed_norm=true; DFlash2 draft model uses apply_embed_norm=false!
void nvfp4_embed_lookup_sm120(
    const int32_t* token_ids,   // [T]
    const ir::Nvfp4LinearWeight& embed_w,
    __nv_bfloat16* out_bf16,    // [T, H]
    int T,
    bool apply_embed_norm,
    float eps,
    cudaStream_t stream
);

// Dynamic (or Static) BF16 -> NVFP4 activation quantization writing BOTH:
//   - out_qdata [M_pad, K/2] (uint8)
//   - out_sf_linear [M, K/16] (optional, if non-null, for custom small-M W4A4 kernel)
//   - out_sf_swizzled [round_up(M,128), round_up(K/16,4)] (optional, if non-null, for cuBLASLt)
//   - out_row_inv_scale [M] (fp32 = row_amax / 2688.0f in dynamic mode, or static *input_scale)
void quantize_bf16_to_nvfp4_sm120(
    const __nv_bfloat16* x_bf16,        // [M, K]
    uint8_t*             out_qdata,     // [M_pad, K/2]
    uint8_t*             out_sf_linear, // [M, K/16] or nullptr
    uint8_t*             out_sf_swizzled, // swizzled or nullptr
    float*               out_row_inv_scale, // [M] fp32
    const float*         d_static_input_scale, // nullptr => dynamic per-token (2688 / row_amax)
    int M, int K,
    cudaStream_t stream
);

// W4A16 NVFP4 Linear: Y[M, N] = X_bf16[M, K] @ W_nvfp4[N, K]^T
// Automatically dispatches per architecture (SM120 Blackwell vs SM89 Ada Unlocked):
//   - M <= 4:  high-BW warp-cooperative NVFP4 GEMV (0 dequant alloc!)
//   - M <= 16: fused on-the-fly mma.m16n8k16 with Split-K deferred reduction
//   - M <= 128/256: fused on-the-fly W4A16 (or SM89 W4A8 660 TF) tiled MMA
//   - M >  128/256: SM120 Dynamic MXFP8/BF16 TC or SM89 L2-Tiled Direct-FP8 660 TF cuBLASLt
// Optional fused epilogue outputs:
//   - If `out_row_scale` & `out_needs_row_scale` are provided and SM89 FP8-TC runs, writes per-row
//     activation scale to `out_row_scale` and sets `*out_needs_row_scale = true` so the caller's
//     next kernel (SwiGLU / Post-FFN norm) fuses the row scale with ZERO extra HBM round-trip!
void nvfp4_w4a16_linear_sm120(
    const __nv_bfloat16* x_bf16,
    const ir::Nvfp4LinearWeight& w,
    __nv_bfloat16* y_bf16,
    int M,
    __nv_bfloat16* dequant_ws_bf16,   // workspace for M > 16 (e.g. >= 128 MB)
    size_t         dequant_ws_bytes,
    hal::StreamPool& streams,
    cudaStream_t stream,
    bool apply_lm_softcap = false,
    float lm_out_mult = MUSE_LM_OUT_MULT,
    float lm_softcap  = MUSE_LM_SOFTCAP,
    int* out_deferred_splitk = nullptr,
    float* out_row_scale = nullptr,
    bool* out_needs_row_scale = nullptr,
    bool is_mlp = false,
    const uint8_t* pre_x_q = nullptr, // Optional pre-quantized SM89 per-row FP8 X [M, K]
    const float*   pre_x_s = nullptr  // Optional pre-quantized SM89 per-row FP32 scales [M]
);

// W4A4 NVFP4 Linear: Y_raw_or_scaled[M, N] = X_nvfp4[M, K] @ W_nvfp4[N, K]^T
// - When M <= 16: runs custom high-BW SM120 W4A4 decode kernel that applies `row_inv_scale[m] * w_scale2`
//   directly in registers and sets `*out_needs_row_scale = false`!
// - When M > 16: runs native Blackwell cuBLASLt NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`, 1638 TFLOPS!)
//   with `alpha = w.h_weight_scale2`, leaving per-token `row_inv_scale[m]` to be fused into the next op
//   (SwiGLU or post_ffn_ln), and sets `*out_needs_row_scale = true`!
void nvfp4_w4a4_linear_sm120(
    const uint8_t* x_qdata,         // [M_pad, K/2]
    const uint8_t* x_sf_linear,     // [M, K/16]
    const uint8_t* x_sf_swizzled,   // [round_up(M,128), round_up(K/16,4)]
    const float*   x_row_inv_scale, // [M] fp32
    const ir::Nvfp4LinearWeight& w,
    __nv_bfloat16* y_bf16,          // [M, N]
    int M,
    bool* out_needs_row_scale,
    hal::StreamPool& streams,
    cudaStream_t stream,
    int* out_deferred_splitk = nullptr
);

// Convert BF16 [V] -> FP32 [V] (for eval_last_logits golden audit)
void bf16_to_f32_sm120(const __nv_bfloat16* src, float* dst, int64_t n, cudaStream_t stream);

// ============================================================================
// 2. Muse-Glimmer Fused Norms, SwiGLU, QK-Norm+RoPE+KV-Store, Sampling (muse_ops_sm120.cu)
// ============================================================================

// Precompute FP32 NEOX RoPE cos/sin table [max_pos, head_dim/2] using FP64 frequencies
void build_neox_rope_table_sm120(
    float* cos_table, float* sin_table,
    int max_pos, int head_dim, float theta,
    cudaStream_t stream
);

// Standalone RMSNorm (standard or Gemma 1+w, weighted or weightless)
void muse_rmsnorm_sm120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w, // nullptr => weightless
    __nv_bfloat16* y,
    int rows, int dim, float eps, bool plus_one,
    cudaStream_t stream
);

// Fused Post-Attn Sandwich:
//   res_out = residual + GemmaRMSNorm(attn_o, post_attn_w, 1e-8)
//   pre_ffn_out = GemmaRMSNorm(res_out, pre_ffn_w, 1e-5)
//   AND optionally quantizes pre_ffn_out -> NVFP4 (if out_qdata != nullptr)!
void muse_post_attn_res_pre_ffn_sm120(
    __nv_bfloat16*       residual,          // [M, H] in-place updated!
    const __nv_bfloat16* attn_o,            // [M, H]
    const __nv_bfloat16* post_attn_w,       // [H]
    const __nv_bfloat16* pre_ffn_w,         // [H]
    __nv_bfloat16*       pre_ffn_bf16_out,  // [M, H] (written if non-null, e.g. W4A16 mode)
    uint8_t*             out_qdata,         // [M_pad, H/2] or nullptr
    uint8_t*             out_sf_linear,     // [M, H/16] or nullptr
    uint8_t*             out_sf_swizzled,   // swizzled or nullptr
    float*               out_row_inv_scale, // [M] fp32 or nullptr
    const float*         d_static_input_scale, // nullptr => dynamic
    int M, int H,
    cudaStream_t stream,
    const float*         splitk_part = nullptr, // [splitk_n, M, H] FP32 partial sums (when splitk_n > 1)
    int                  splitk_n = 0,
    float                splitk_w_scale2 = 1.0f,
    const float*         attn_o_row_scale = nullptr, // Optional SM89 FP8 per-row scale for attn_o
    bool                 apply_attn_o_rs = false,
    uint8_t*             out_fp8_q = nullptr,   // Optional SM89 fused per-row FP8 output [M, H]
    float*               out_fp8_s = nullptr    // Optional SM89 fused per-row FP32 scales [M]
);

// Fused SwiGLU + Optional Dynamic/Static NVFP4 or SM89 FP8 Quantization (single-pass SMEM for I=19968!):
//   gate = gu[m, 0..I-1] * row_scale, up = gu[m, I..2I-1] * row_scale
//   mid = SiLU(gate) * up
//   writes mid_bf16 (W4A16) OR SM89 FP8 (out_fp8_q/s) OR NVFP4 (qdata + sf_linear + sf_swizzled + row_inv_scale)!
void muse_swiglu_quant_sm120(
    const __nv_bfloat16* gu_bf16,           // [M, 2*I]
    const float*         gu_row_inv_scale,  // [M] fp32 (applied if apply_gu_row_scale=true)
    bool                 apply_gu_row_scale,
    __nv_bfloat16*       mid_bf16_out,      // [M, I] or nullptr
    uint8_t*             out_qdata,         // [M_pad, I/2] or nullptr
    uint8_t*             out_sf_linear,     // [M, I/16] or nullptr
    uint8_t*             out_sf_swizzled,   // swizzled or nullptr
    float*               out_row_inv_scale, // [M] fp32 or nullptr
    const float*         d_static_input_scale,
    int M, int I,
    cudaStream_t stream,
    uint8_t*             out_fp8_q = nullptr, // Optional SM89 fused per-row FP8 output [M, I]
    float*               out_fp8_s = nullptr  // Optional SM89 fused per-row FP32 scales [M]
);

// Fused Post-FFN Sandwich + Next-Layer Input Norm (or Final Norm):
//   down_scaled = down * (apply_down_row_scale ? down_row_inv_scale[m] : 1.0f)
//   res_out = residual + GemmaRMSNorm(down_scaled, post_ffn_w, 1e-8)
//   if next_ln_w != nullptr:
//       next_norm_out = RMSNorm(res_out, next_ln_w, 1e-5, plus_one=next_plus_one)
void muse_post_ffn_res_next_ln_sm120(
    __nv_bfloat16*       residual,           // [M, H] in-place updated!
    const __nv_bfloat16* down_bf16,          // [M, H]
    const float*         down_row_inv_scale, // [M] fp32 (if apply_down_row_scale)
    bool                 apply_down_row_scale,
    const __nv_bfloat16* post_ffn_w,         // [H]
    const __nv_bfloat16* next_ln_w,          // [H] or nullptr
    bool                 next_plus_one,      // true for layer L+1 in_ln, false for final_norm!
    __nv_bfloat16*       next_norm_out,      // [M, H] or nullptr
    int M, int H,
    cudaStream_t stream,
    const float*         splitk_part = nullptr, // [splitk_n, M, H] FP32 partial sums (when splitk_n > 1)
    int                  splitk_n = 0,
    float                splitk_w_scale2 = 1.0f,
    uint8_t*             out_fp8_q = nullptr,   // Optional SM89 fused per-row FP8 next_norm [M, H]
    float*               out_fp8_s = nullptr    // Optional SM89 fused per-row FP32 scales [M]
);

// Fused QK-Norm (weightless FP32, eps=1e-5) + Q*=3.87 + NEOX RoPE (SWA only) + KV Store!
// Reads fused `qkvg [M, 8704]` where Q=[0..4096), K=[4096..4352), V=[4352..4608), Gate=[4608..8704).
// Writes `q_out [M, 32, 128]` BF16 and stores K,V into:
//   - If is_global: Paged Global KV pool (either NVFP4 block-16 unit scale OR BF16) using page_table!
//   - If !is_global (SWA):
//       - If direct_swa_ring=true (decode W=1): writes directly to swa_ring[slot, kv_h, pos & 2047] (BF16 or FP8)!
//       - If direct_swa_ring=false (prefill / verify W>1): writes contiguous k_chunk/v_chunk [M, 2, 128] (BF16 or FP8)!
void muse_qk_norm_rope_kv_store_sm120(
    const __nv_bfloat16* qkvg,           // [M, 8704]
    __nv_bfloat16*       q_out,          // [M, 32, 128]
    const int32_t*       d_positions,    // [M] absolute token positions
    const int32_t*       d_req_ids,      // [M] req index in batch (0..B-1) or nullptr (B=1)
    const int32_t*       d_req_slots,    // [B] physical req_slot for page_table (Global)
    const int32_t*       d_swa_slots,    // [B] physical swa_slot (mamba_slot) for SWA ring
    const int32_t*       kv_page_table,  // [max_reqs, max_pages_per_req] (Global)
    int                  max_pages_per_req,
    const float*         rope_cos,       // [rope_table_len, 64]
    const float*         rope_sin,       // [rope_table_len, 64]
    int                  rope_table_len,
    bool                 is_global,
    int                  kv_dtype,       // MagnonKvDType
    bool                 direct_swa_ring,
    // Global paged outputs (for this global layer):
    uint8_t*             g_k_fp4,        // [max_pages, 2, 16, 64]
    uint8_t*             g_k_sf,         // [max_pages, 2, 16, 8]
    uint8_t*             g_v_fp4,        // [max_pages, 2, 16, 64]
    uint8_t*             g_v_sf,         // [max_pages, 2, 16, 8]
    __nv_bfloat16*       g_k_bf16,       // [max_pages, 2, 16, 128]
    __nv_bfloat16*       g_v_bf16,       // [max_pages, 2, 16, 128]
    // SWA ring outputs (for this SWA layer, when direct_swa_ring=true):
    void*                swa_k_ring,     // [max_swa_slots, 2, 2048, 128] (bf16 or fp8_e4m3)
    void*                swa_v_ring,     // [max_swa_slots, 2, 2048, 128]
    // SWA contiguous chunk outputs (when direct_swa_ring=false):
    void*                swa_k_chunk,    // [M, 2, 128] (bf16 or fp8_e4m3)
    void*                swa_v_chunk,    // [M, 2, 128]
    int M,
    cudaStream_t stream
);

// Commit the trailing `count` tokens (up to 2048) from contiguous `swa_k_chunk/v_chunk [M, 2, 128]`
// starting at chunk offset `src_offset` with absolute positions `base_pos + i` into SWA ring slot `swa_slot`.
void muse_commit_swa_tail_sm120(
    const void* swa_k_chunk, // [M, 2, 128] (bf16 or fp8)
    const void* swa_v_chunk,
    void*       swa_k_ring,  // [max_swa_slots, 2, 2048, 128]
    void*       swa_v_ring,
    int         swa_slot,
    int         src_offset,
    int         base_pos,
    int         count,
    bool        is_fp8,
    cudaStream_t stream
);

// Gather last token row per request in a ragged prefill batch (or single row `T-1`)
void muse_gather_rows_bf16_sm120(
    const __nv_bfloat16* src,      // [M, H]
    __nv_bfloat16*       dst,      // [B, H]
    const int32_t*       d_indices,// [B] row index in [0..M-1]
    int B, int H,
    cudaStream_t stream
);

// GPU Sampling descriptor & output (zero-sync compatible, supports greedy + top-k/top-p + top-16 logprobs)
struct MuseSamplingCfg {
    float    temperature;
    float    top_p;
    int32_t  top_k;
    uint64_t seed;
    int32_t  return_logprobs;
    int32_t  top_logprobs_num;
};

struct MuseSampleOut {
    int32_t token_id;
    float   logprob;
    int32_t top_ids[16];
    float   top_logprobs[16];
};

void muse_sample_batch_sm120(
    const __nv_bfloat16* logits_bf16, // [B, V]
    const MuseSamplingCfg* d_cfg,     // [B]
    const int32_t*         d_step,    // [B]
    MuseSampleOut*         d_out,     // [B]
    int B, int V,
    cudaStream_t stream
);

void bf16_to_f32_sm120(const __nv_bfloat16* src, float* dst, int64_t n, cudaStream_t stream);

// Stream-quantize BF16 [M, K] -> MXFP8-E4M3 [M, K] + 128x4 swizzled UE8M0 [round_up(M,128), round_up(K/32,4)]
void quantize_bf16_to_mxfp8_sm120(
    const __nv_bfloat16* x_bf16,
    uint8_t*             out_q_fp8,
    uint8_t*             out_sf_swiz,
    int64_t M, int64_t K,
    cudaStream_t stream
);

// Export-quantize BF16 [M, K] -> MXFP8-E4M3 [M, K] + linear row-major UE8M0 [M, K/32] (bit-exact with above!)
void quantize_bf16_to_mxfp8_linear_sm120(
    const __nv_bfloat16* x_bf16,
    uint8_t*             out_q_fp8,
    uint8_t*             out_sf_lin,
    int64_t M, int64_t K,
    cudaStream_t stream
);

// Fast GPU swizzle of linear row-major UE8M0 [rows, cols/32] -> 128x4 Blackwell layout [rows, cols/32]
// Requires rows % 128 == 0 and (cols / 32) % 4 == 0
void swizzle_ue8m0_linear_to_128x4_sm120(
    const uint8_t* src_lin,
    uint8_t*       dst_swiz,
    int64_t rows, int64_t cols,
    cudaStream_t stream
);

// ============================================================================
// 3. Muse-Glimmer GQA-16 Tensor Core Attention (muse_attn_sm120.cu)
//    Fuses `sigmoid(gate) * attn_out` directly on output store!
// ============================================================================

struct MuseAttnSplitKScratch {
    float* partial_o   = nullptr; // [max_B * max_W * 2 * max_splits * 16 * 128]
    float* partial_lse = nullptr; // [max_B * max_W * 2 * max_splits * 16]
    int    max_splits  = 32;
    int    max_bw      = 64 * 16;
};

// Prefill Attention for ONE request chunk of length `T` (at `past_len`), with fused `sigmoid(gate)`!
// Supports:
//   - Global Paged NVFP4 (`kv_dtype == MAGNON_KV_FP4_BLOCK16 || MAGNON_KV_NVFP4_SWA_FP8`)
//   - Global Paged BF16  (`kv_dtype == MAGNON_KV_BF16`)
//   - SWA-2048 Ring (< past_len) + Current-Chunk (>= past_len) in BF16 OR FP8-E4M3!
void muse_attn_prefill_sm120(
    const __nv_bfloat16* q,          // [T, 32, 128]
    const __nv_bfloat16* qkvg,       // [T, 8704] (gate is at col offset 4608, stride 8704!)
    __nv_bfloat16*       out,        // [T, 4096]
    int T, int past_len,
    bool is_global, int kv_dtype,
    // Global paged inputs:
    const uint8_t*       g_k_fp4,
    const uint8_t*       g_k_sf,
    const uint8_t*       g_v_fp4,
    const uint8_t*       g_v_sf,
    const __nv_bfloat16* g_k_bf16,
    const __nv_bfloat16* g_v_bf16,
    const int32_t*       page_table_row, // [num_pages]
    // SWA inputs:
    const void*          swa_k_ring,     // [max_swa_slots, 2, 2048, 128]
    const void*          swa_v_ring,
    int                  swa_slot,
    const void*          swa_k_chunk,    // [T, 2, 128]
    const void*          swa_v_chunk,
    cudaStream_t stream
);

// Batched Decode / Speculative Verify Attention (`B` reqs × `W` query tokens, `W = 1..16`),
// using GQA-16 full `mma.m16n8k16` Tensor Core + Split-KV + fused `sigmoid(gate)`!
void muse_attn_decode_batched_sm120(
    const __nv_bfloat16* q,              // [B*W, 32, 128]
    const __nv_bfloat16* qkvg,           // [B*W, 8704] (gate at offset 4608)
    __nv_bfloat16*       out,            // [B*W, 4096]
    int B, int W, int max_total_len,
    const int32_t*       d_past_lens,    // [B] (seq_len BEFORE current W tokens; for W=1 ring-direct, total = past_len + 1)
    const int32_t*       d_req_slots,    // [B]
    const int32_t*       d_swa_slots,    // [B]
    bool is_global, int kv_dtype,
    bool direct_swa_ring,                // true when W=1 wrote directly to ring; false when W>1 uses swa_k/v_chunk
    // Global paged inputs:
    const uint8_t*       g_k_fp4,
    const uint8_t*       g_k_sf,
    const uint8_t*       g_v_fp4,
    const uint8_t*       g_v_sf,
    const __nv_bfloat16* g_k_bf16,
    const __nv_bfloat16* g_v_bf16,
    const int32_t*       kv_page_table,  // [max_reqs, max_pages_per_req]
    int                  max_pages_per_req,
    // SWA inputs:
    const void*          swa_k_ring,     // [max_swa_slots, 2, 2048, 128]
    const void*          swa_v_ring,
    const void*          swa_k_chunk,    // [B*W, 2, 128] (used when !direct_swa_ring)
    const void*          swa_v_chunk,
    MuseAttnSplitKScratch& sk,
    cudaStream_t stream
);

} // namespace magnon::sm120
