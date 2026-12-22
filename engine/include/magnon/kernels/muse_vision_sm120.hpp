#pragma once
// Magnon SM120 (Blackwell RTX PRO 6000) 50L ViT-G/14 Vision Tower & L2 HiCache Page Pack/Unpack Kernels
// - MXFP8 (F8_E4M3 + UE8M0 block-32) + W4A16 NVFP4 + BF16 cuBLASLt TC
// - 2D Bilinear PosEmb, 2D NEOX RoPE (D=96, theta=10000), 32x32 Window & Full Bidirectional Attention
// - Pixel-Shuffle Downsample (channel-major [1536, 4]), VisionAdapter, VisionProjection, perception_emb_norm
// - Zero register spills (LDL=0, STL=0)

#include "magnon/kernels/muse_sm120.hpp"
#include "magnon/ir/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm120 {

static constexpr int MUSE_VIS_LAYERS    = 50;
static constexpr int MUSE_VIS_HIDDEN    = 1536;
static constexpr int MUSE_VIS_INTER     = 8960;
static constexpr int MUSE_VIS_HEADS     = 16;
static constexpr int MUSE_VIS_HEAD_DIM  = 96;
static constexpr int MUSE_VIS_PATCH_DIM = 1176; // 2 * 3 * 14 * 14
static constexpr int MUSE_VIS_POS_H     = 32;
static constexpr int MUSE_VIS_POS_W     = 32;
static constexpr int MUSE_VIS_MERGE     = 2;
static constexpr int MUSE_VIS_ADAPTER_H = 4096;
static constexpr int MUSE_VIS_PATCH_ID  = 200092; // <|patch|>

// Size in bytes of 128x4 swizzled VEC32_UE8M0 scale table for MXFP8 [N, K]
inline size_t mxfp8_swizzled_sf_bytes(int64_t N, int64_t K) {
    int64_t pN = (N + 127) & ~127LL;
    int64_t pC = ((K / 32) + 3) & ~3LL;
    return static_cast<size_t>(pN * pC);
}

// Swizzle linear MXFP8 block-32 UE8M0 scales [N, K/32] -> cuBLASLt 128x4 swizzled layout
void swizzle_mxfp8_scales_sm120(
    const uint8_t* linear_sf,
    uint8_t*       swizzled_sf,
    int64_t N, int64_t K,
    cudaStream_t stream
);

// Dequantize MXFP8 (F8_E4M3 + U8 UE8M0 block-32 scale_inv) -> BF16 [N, K]
void dequant_mxfp8_to_bf16_sm120(
    const uint8_t* qdata_fp8,       // [N, K] fp8_e4m3
    const uint8_t* scale_inv_ue8m0, // [N, K/32] uint8 UE8M0
    __nv_bfloat16* out_bf16,        // [N, K]
    int64_t N, int64_t K,
    cudaStream_t stream
);

// MXFP8 Linear + optional BF16 bias + optional residual add:
//   Uses native SM120 MXFP8 Tensor Core (VEC32_UE8M0, 966 TF) when w.sf_swizzled is present
//   and M >= 32 && (M % 16) == 0 (override via MAGNON_NO_VIS_MXFP8_TC=1 for A/B).
//   Set x_already_quantized=true to reuse quantized activation in dequant_ws_bf16 across Q/K/V.
void mxfp8_linear_bias_sm120(
    const __nv_bfloat16* x_bf16,
    const ir::Mxfp8LinearWeight& w,
    __nv_bfloat16* y_bf16,
    __nv_bfloat16* residual_in_out, // if non-null, adds y + bias into residual_in_out!
    int M,
    __nv_bfloat16* dequant_ws_bf16,
    hal::StreamPool& streams,
    cudaStream_t stream,
    bool x_already_quantized = false
);

// LayerNorm (eps=1e-5, with weight & bias)
void muse_vis_layernorm_sm120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b,
    __nv_bfloat16* y,
    int rows, int dim, float eps,
    cudaStream_t stream
);

// Add bias + exact GELU (erf) in-place: y[m, n] = gelu(y[m, n] + (bias ? bias[n] : 0))
void muse_vis_bias_gelu_sm120(
    __nv_bfloat16* y,
    const __nv_bfloat16* bias, // nullptr allowed
    int M, int N,
    cudaStream_t stream
);

// Add 2D Bilinear PosEmb (matching MuseGlimmerVisionEncoder._get_pos_emb_layout) + Permute into window order
void muse_vis_pos_emb_and_ln_pre_sm120(
    const __nv_bfloat16* patch_proj,  // [N, 1536]
    const __nv_bfloat16* pos_table,   // [1024, 1536]
    const int32_t*       pos_idx4,    // [4, N]
    const float*         pos_w4,      // [4, N]
    const __nv_bfloat16* ln_pre_w,    // [1536]
    const __nv_bfloat16* ln_pre_b,    // [1536]
    const int32_t*       perm_idx,    // [N] window permutation
    __nv_bfloat16*       out_perm,    // [N, 1536]
    int N,
    cudaStream_t stream
);

// Vision 2D NEOX RoPE on Q [N, 16, 96] and K [N, 16, 96] in-place using precomputed cos/sin [N, 48]
void muse_vis_apply_2d_rope_sm120(
    __nv_bfloat16* q,           // [N, 16, 96]
    __nv_bfloat16* k,           // [N, 16, 96]
    const float*   rope_cos,    // [N, 48]
    const float*   rope_sin,    // [N, 48]
    int N,
    cudaStream_t stream
);

// Bidirectional Vision Attention over packed variable-length segments `cu_seqlens [num_segs + 1]`
// (16 heads, head_dim = 96, scale = 1/sqrt(96), supports both 32x32 window and full image attention!)
void muse_vis_attn_varlen_sm120(
    const __nv_bfloat16* q,          // [N, 16, 96]
    const __nv_bfloat16* k,          // [N, 16, 96]
    const __nv_bfloat16* v,          // [N, 16, 96]
    __nv_bfloat16*       out,        // [N, 16, 96]
    const int32_t*       cu_seqlens, // [num_segs + 1]
    const int32_t*       tok_seg_id, // [N] segment index for each token
    int N,
    cudaStream_t stream
);

// Unpermute window order -> ln_post -> channel-major pixel_shuffle_downsample [N/4, 6144]!
void muse_vis_unperm_ln_post_shuffle_sm120(
    const __nv_bfloat16* h_perm,        // [N, 1536]
    const int32_t*       inv_perm,      // [N]
    const __nv_bfloat16* ln_post_w,     // [1536]
    const __nv_bfloat16* ln_post_b,     // [1536]
    const int32_t*       shuffle_order, // [N]
    __nv_bfloat16*       tmp_unperm,    // [N, 1536]
    __nv_bfloat16*       out_merged,    // [N/4, 6144]
    int N,
    cudaStream_t stream
);

// Splice pre-encoded vision embeddings [num_vis, 6656] into text hidden states [T, 6656]
// at positions where `token_ids[t] == patch_token_id`!
void muse_splice_vision_embeds_sm120(
    __nv_bfloat16*       h_buf,         // [T, 6656] in-place updated
    const int32_t*       d_token_ids,   // [T]
    const int32_t*       d_vis_indices, // [T]: >=0 => index into vis_embeds, -1 => keep text
    const __nv_bfloat16* d_vis_embeds,  // [num_vis, 6656]
    int T, int H,
    cudaStream_t stream
);

// ============================================================================
// L2 Host RAM HiCache: Single-Burst Global KV Page Pack / Unpack Kernels
// ============================================================================

// Pack `num_pages` scattered GPU Global KV pages across all 13 layers into contiguous bounce buffer
void muse_hicache_pack_global_pages_sm120(
    const uint8_t* const* d_k_fp4, const uint8_t* const* d_k_sf,
    const uint8_t* const* d_v_fp4, const uint8_t* const* d_v_sf,
    const __nv_bfloat16* const* d_k_bf16, const __nv_bfloat16* const* d_v_bf16,
    const int32_t* d_gpu_page_ids,
    uint8_t*       d_bounce_packed, // [num_pages, bytes_per_page_all]
    int num_pages, bool is_bf16,
    cudaStream_t stream
);

// Unpack contiguous bounce buffer into `num_pages` scattered GPU Global KV pages across all 13 layers
void muse_hicache_unpack_global_pages_sm120(
    uint8_t* const* d_k_fp4, uint8_t* const* d_k_sf,
    uint8_t* const* d_v_fp4, uint8_t* const* d_v_sf,
    __nv_bfloat16* const* d_k_bf16, __nv_bfloat16* const* d_v_bf16,
    const int32_t* d_gpu_page_ids,
    const uint8_t* d_bounce_packed, // [num_pages, bytes_per_page_all]
    int num_pages, bool is_bf16,
    cudaStream_t stream
);

} // namespace magnon::sm120
