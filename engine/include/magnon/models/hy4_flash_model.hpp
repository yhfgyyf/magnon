#pragma once
// Hy4.1-flash-NVFP4 (220B Total / 11.27B Active) Architecture Constants & Weight Views
// Scheme C-A (RTX PRO 6000 96GB SM120 + 188GB Host RAM):
//   - CPU Host RAM: 4x Engram BF16 tables (118.02 GiB) + embed_tokens BF16 (0.69 GiB)
//   - GPU Native NVFP4: 41L x 512E LatentMoE routed experts (77.84 GiB, in-place 128x4 swizzle)
//   - GPU Online MXFP8 (block-32 UE8M0): o_proj, linear_gate, q_b_proj, shared_experts, latent down/up, DFly 5L linears
//   - GPU Original BF16/FP32: lm_head (FP32 logits), kv_b_proj (absorbed MLA BMM), q_a/kv_a, Layer 0 MLP,
//                             routers, iHC, compressed_indexer, Engram small proj, DFly fusion/LC/conf, all norms & sinks.

#include "magnon/ir/tensor.hpp"
#include <cstdint>

namespace magnon::models {

// ============================================================================
// Exact Hy4.1-flash Architecture Constants (verified against config.json)
// ============================================================================
static constexpr int HY4_NUM_LAYERS          = 42;
static constexpr int HY4_NUM_DSA_LAYERS      = 12;
static constexpr int HY4_NUM_SWA_LAYERS      = 30;
static constexpr int HY4_NUM_MOE_LAYERS      = 41; // layers 1..41
static constexpr int HY4_HIDDEN              = 3072;
static constexpr int HY4_HC_MULT             = 4;
static constexpr int HY4_HC_FLAT             = HY4_HC_MULT * HY4_HIDDEN; // 12288
static constexpr int HY4_VOCAB               = 120832;
static constexpr int HY4_DENSE_INTER         = 13824; // Layer 0 dense FFN
static constexpr int HY4_LATENT_DIM          = 1536;  // LatentMoE down/up & expert hidden/inter
static constexpr int HY4_NUM_EXPERTS         = 512;
static constexpr int HY4_TOP_K               = 16;
static constexpr int HY4_Q_LORA              = 1024;
static constexpr int HY4_KV_LORA             = 512;
static constexpr int HY4_QK_NOPE             = 192;
static constexpr int HY4_QK_ROPE             = 64;
static constexpr int HY4_QK_DIM              = 256;
static constexpr int HY4_V_DIM               = 256;
static constexpr int HY4_KV_CACHED_DIM       = HY4_KV_LORA + HY4_QK_ROPE; // 576
static constexpr int HY4_DSA_HEADS           = 32;
static constexpr int HY4_SWA_HEADS           = 64;
static constexpr int HY4_SWA_WINDOW          = 512;
static constexpr int HY4_DSA_TOPK            = 2048;
static constexpr int HY4_DSA_GROUP_TOPK      = 512;
static constexpr int HY4_DSA_COMPRESS_RATIO  = 4;
static constexpr int HY4_IDX_HEADS           = 16;
static constexpr int HY4_IDX_DIM             = 128;
static constexpr int HY4_PAGE_SIZE           = 16; // 16 % 4 == 0 -> exact 4 IndexPool groups per KV page!
static constexpr int HY4_GROUPS_PER_PAGE     = HY4_PAGE_SIZE / HY4_DSA_COMPRESS_RATIO; // 4

// Engram N-gram module (0-indexed layers 1, 11, 21, 31; 1-indexed config keys 2, 12, 22, 32)
static constexpr int HY4_NUM_ENGRAM_LAYERS   = 4;
static constexpr int HY4_ENGRAM_HEADS        = 16; // 2 n-gram orders (2,3) x 8 heads
static constexpr int HY4_ENGRAM_HEAD_DIM     = 96;
static constexpr int HY4_ENGRAM_CONCAT_DIM   = HY4_ENGRAM_HEADS * HY4_ENGRAM_HEAD_DIM; // 1536
static constexpr int HY4_ENGRAM_MAX_NGRAM    = 3;
static constexpr int HY4_ENGRAM_PAD_TOK      = 120002;
static constexpr int HY4_ENGRAM_LAYERS_0[HY4_NUM_ENGRAM_LAYERS] = {1, 11, 21, 31};
static constexpr int HY4_ENGRAM_LAYERS_1[HY4_NUM_ENGRAM_LAYERS] = {2, 12, 22, 32};

// Built-in DFly2.1 5L speculative drafter (block_size=8 -> verify_width=8, query_width=7, sample_from_anchor=true)
static constexpr int HY4_DFLY_LAYERS         = 5;
static constexpr int HY4_DFLY_VERIFY_WIDTH   = 8;
static constexpr int HY4_DFLY_QUERY_WIDTH    = 7;
static constexpr int HY4_DFLY_NUM_SPEC       = 7;
static constexpr int HY4_DFLY_INTER          = 9216;
static constexpr int HY4_DFLY_LC_INTER       = 3072;
static constexpr int HY4_DFLY_LC_RANK        = 128;
static constexpr int HY4_DFLY_MASK_TOKEN     = 120009;
static constexpr int HY4_DFLY_TARGET_LAYERS[HY4_DFLY_LAYERS] = {25, 29, 33, 37, 41};

// 27L SigLIP2 Vision Encoder + Perceive Merger (pure BF16, 0 vision quantization loss!)
static constexpr int HY4_VIT_LAYERS          = 27;
static constexpr int HY4_VIT_HIDDEN          = 1152;
static constexpr int HY4_VIT_INTER           = 4304;
static constexpr int HY4_VIT_HEADS           = 16;
static constexpr int HY4_VIT_HEAD_DIM        = 72;
static constexpr int HY4_VIT_PATCH_SIZE      = 16;
static constexpr int HY4_VIT_PATCH_DIM       = 3 * 16 * 16; // 768
static constexpr int HY4_VIT_MERGE           = 2;
static constexpr int HY4_VIT_PERCEIVE_HID    = 4608;
static constexpr int HY4_VIT_POS_EDGE        = 128; // 2048 / 16
static constexpr int HY4_IMAGE_START_ID      = 120118;
static constexpr int HY4_IMAGE_END_ID        = 120119;
static constexpr int HY4_IMAGE_PAD_ID        = 120120;
static constexpr int HY4_IMAGE_NEWLINE_ID    = 120121;
static constexpr int HY4_VIDEO_START_ID      = 120122;
static constexpr int HY4_VIDEO_END_ID        = 120123;
static constexpr int HY4_VIDEO_PAD_ID        = 120124;

// Numerical constants (verified against config.json & SGLang PR #61121)
static constexpr float HY4_RMS_EPS           = 1e-5f;
static constexpr float HY4_HC_EPS            = 1e-6f;
static constexpr float HY4_HC_MAG            = 2.0f;
static constexpr float HY4_SWIGLU_LIMIT      = 10.0f;
static constexpr float HY4_ROUTED_SCALE      = 3.998f;
static constexpr float HY4_ATTN_SCALE        = 0.0625f; // 1 / sqrt(256)
static constexpr double HY4_DSA_ROPE_THETA   = 1e7;
static constexpr double HY4_SWA_ROPE_THETA   = 1e4;

// Layer type pattern: 0 = DSA (12 layers), 1 = SWA (30 layers)
static constexpr uint8_t HY4_SWA_PATTERN[HY4_NUM_LAYERS] = {
    0, 0, 1, 1, 1, 0, 1, 1, 1, 0,
    1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
    1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
    1, 1, 1, 0, 1, 1, 1, 0, 1, 1,
    1, 0
};

inline constexpr bool hy4_is_swa_layer(int l) { return HY4_SWA_PATTERN[l] != 0; }
inline constexpr bool hy4_is_dsa_layer(int l) { return HY4_SWA_PATTERN[l] == 0; }
inline constexpr int  hy4_num_heads(int l)    { return hy4_is_swa_layer(l) ? HY4_SWA_HEADS : HY4_DSA_HEADS; }

inline constexpr int hy4_engram_slot(int l) {
    if (l == 1)  return 0;
    if (l == 11) return 1;
    if (l == 21) return 2;
    if (l == 31) return 3;
    return -1;
}

inline constexpr int hy4_dsa_slot(int l) {
    int idx = 0;
    for (int i = 0; i < l; ++i) if (HY4_SWA_PATTERN[i] == 0) ++idx;
    return HY4_SWA_PATTERN[l] == 0 ? idx : -1;
}

inline constexpr int hy4_swa_slot(int l) {
    int idx = 0;
    for (int i = 0; i < l; ++i) if (HY4_SWA_PATTERN[i] != 0) ++idx;
    return HY4_SWA_PATTERN[l] != 0 ? idx : -1;
}

// Exact precomputed Engram head primes (from config.json engram_layer_head_vocab_sizes)
static constexpr int64_t HY4_ENGRAM_PRIMES[HY4_NUM_ENGRAM_LAYERS][HY4_ENGRAM_HEADS] = {
    // Layer 2 (0-indexed 1): sum = 164,994,380
    {10312007, 10312031, 10312037, 10312051, 10312061, 10312063, 10312073, 10312093,
     10312109, 10312111, 10312121, 10312129, 10312151, 10312223, 10312247, 10312271},
    // Layer 12 (0-indexed 11): sum = 164,999,224
    {10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453,
     10312457, 10312483, 10312507, 10312537, 10312543, 10312573, 10312579, 10312601},
    // Layer 22 (0-indexed 21): sum = 165,004,352
    {10312603, 10312633, 10312639, 10312649, 10312651, 10312687, 10312699, 10312717,
     10312751, 10312763, 10312769, 10312783, 10312801, 10312841, 10312859, 10312889},
    // Layer 32 (0-indexed 31): sum = 165,009,758
    {10312907, 10312909, 10312921, 10312937, 10312961, 10312967, 10312987, 10313017,
     10313021, 10313039, 10313047, 10313053, 10313083, 10313099, 10313123, 10313143}
};

// Exact NumPy PCG64 odd multipliers for seed = 0 + 10007 * layer_1based (verified bit-exact!)
static constexpr int64_t HY4_ENGRAM_MULTIPLIERS[HY4_NUM_ENGRAM_LAYERS][HY4_ENGRAM_MAX_NGRAM] = {
    {81853575799317LL, 39690085502883LL, 24229915018165LL},
    {19457948045719LL, 44729556510419LL, 84779352922315LL},
    {72974230057307LL, 21530602121221LL, 55998057243097LL},
    {29128509562787LL, 16745155128523LL, 22474588302733LL}
};

// ============================================================================
// Weight Structs (Zero-Copy Views into Static GPU/Host Arenas)
// ============================================================================

struct Hy4Mxfp8Weight {
    const uint8_t* qdata    = nullptr; // [N, K] fp8_e4m3
    const uint8_t* sf_swiz  = nullptr; // [N, K/32] 128x4 swizzled UE8M0
    int64_t        N        = 0;
    int64_t        K        = 0;
    bool valid() const { return qdata != nullptr && sf_swiz != nullptr && N > 0; }
};

struct Hy4HcWeights {
    const float* fn    = nullptr; // [8, 12288] FP32
    const float* scale = nullptr; // [2] FP32
    const float* base  = nullptr; // [8] FP32
};

struct Hy4IndexerWeights {
    const void*  q_proj   = nullptr; // [2048, 1024] BF16
    const void*  khw_proj = nullptr; // [144, 3072] BF16 (fused token_key[128] + head_weight[16])
    const void*  tk_norm  = nullptr; // [128] BF16
    const float* kv_proj  = nullptr; // [128, 128] FP32
    const float* kg_proj  = nullptr; // [128, 128] FP32
    const float* ape      = nullptr; // [4, 128] FP32
    const float* key_norm = nullptr; // [128] FP32
};

struct Hy4EngramLayerWeights {
    const void*  host_table   = nullptr; // CPU RAM [~165M, 96] BF16
    int64_t      table_rows   = 0;
    const void*  lookup_gamma = nullptr; // GPU [16, 96] BF16
    const void*  kv_proj_w    = nullptr; // GPU [15360, 1536] BF16 (fused 4x key + 1x val)
    const void*  kv_proj_b    = nullptr; // GPU [15360] BF16
    const void*  norm_key     = nullptr; // GPU [4, 3072] BF16
    const void*  norm_query   = nullptr; // GPU [4, 3072] BF16
    const void*  pre_gamma    = nullptr; // GPU [3072] BF16
    const void*  hc_scales    = nullptr; // GPU [4, 3072] BF16
};

struct Hy4MoeWeights {
    const void*    gate_w       = nullptr; // [512, 3072] BF16
    const float*   gate_bias    = nullptr; // [512] FP32
    const void*    combine_ln   = nullptr; // [3072] BF16
    Hy4Mxfp8Weight lat_down;               // [1536, 3072] MXFP8
    Hy4Mxfp8Weight lat_up;                 // [3072, 1536] MXFP8
    Hy4Mxfp8Weight shared_gu;              // [3072, 3072] MXFP8 (fused gate+up)
    Hy4Mxfp8Weight shared_down;            // [3072, 1536] MXFP8
    // 512 Stacked NVFP4 Routed Experts (1536 -> 1536 -> 1536)
    const uint8_t* w13_qdata       = nullptr; // [512, 3072, 768] U8 (gate[0..1535], up[1536..3071])
    uint8_t*       w13_scale       = nullptr; // [512, 3072, 96] FP8 E4M3 (in-place 128x4 swizzled!)
    const float*   w13_scale2      = nullptr; // [512] FP32
    const float*   w13_input_scale = nullptr; // [512] FP32
    const uint8_t* w2_qdata        = nullptr; // [512, 1536, 768] U8
    uint8_t*       w2_scale        = nullptr; // [512, 1536, 96] FP8 E4M3 (in-place 128x4 swizzled!)
    const float*   w2_scale2       = nullptr; // [512] FP32
    const float*   w2_input_scale  = nullptr; // [512] FP32
};

struct Hy4LayerWeights {
    bool is_swa = false;
    int  num_heads = 32;
    int  dsa_idx = -1;
    int  swa_idx = -1;
    int  engram_idx = -1;

    Hy4HcWeights hc_attn;
    Hy4HcWeights hc_mlp;
    const void*  in_ln       = nullptr; // [3072] BF16
    const void*  post_attn_ln= nullptr; // [3072] BF16

    // MLA Attention
    const void*    qkv_a_w      = nullptr; // [1600, 3072] BF16 (fused q_a[1024] + kv_a[576])
    const void*    q_a_ln       = nullptr; // [1024] BF16
    const void*    kv_a_ln      = nullptr; // [512] BF16
    const void*    kv_b_w       = nullptr; // [H*448, 512] BF16 (W_UK=[H,192,512], W_UV=[H,256,512])
    Hy4Mxfp8Weight q_b;                    // [H*256, 1024] MXFP8
    Hy4Mxfp8Weight linear_gate;            // [H*256, 3072] MXFP8
    Hy4Mxfp8Weight o_proj;                 // [3072, H*256] MXFP8
    const void*    post_proj_ln = nullptr; // [3072] BF16
    const float*   sink         = nullptr; // [H] FP32

    Hy4IndexerWeights indexer;             // valid when !is_swa

    // Layer 0 Dense MLP (only valid when l == 0)
    const void* l0_gu_w       = nullptr;   // [27648, 3072] BF16
    const void* l0_down_w     = nullptr;   // [3072, 13824] BF16
    const void* l0_post_fc2   = nullptr;   // [3072] BF16

    // Layers 1..41 LatentMoE
    Hy4MoeWeights moe;
};

struct Hy4DFlyLayerWeights {
    const void*    in_ln        = nullptr; // [3072] BF16
    const void*    post_attn_ln = nullptr; // [3072] BF16
    const void*    qkv_a_w      = nullptr; // [1600, 3072] BF16
    const void*    q_a_ln       = nullptr; // [1024] BF16
    const void*    kv_a_ln      = nullptr; // [512] BF16
    const void*    kv_b_w       = nullptr; // [14336, 512] BF16
    Hy4Mxfp8Weight q_b;                    // [8192, 1024] MXFP8
    Hy4Mxfp8Weight linear_gate;            // [8192, 3072] MXFP8
    Hy4Mxfp8Weight o_proj;                 // [3072, 8192] MXFP8
    const void*    post_proj_ln = nullptr; // [3072] BF16
    const float*   sink_f32     = nullptr; // [32] FP32 (converted from BF16 at finalize)
    Hy4Mxfp8Weight mlp_gu;                 // [18432, 3072] MXFP8
    Hy4Mxfp8Weight mlp_down;               // [3072, 9216] MXFP8
};

struct Hy4DFlyWeights {
    bool valid = false;
    // mtp_fusion (mode="fuse012")
    const void* fus_enorm  = nullptr; // [3072] BF16
    const void* fus_hnorm  = nullptr; // [3072] BF16
    const void* fus_eh_w   = nullptr; // [3072, 6144] BF16
    const void* fus_gate0  = nullptr; // [3072] BF16
    const void* fus_gate1  = nullptr; // [3072] BF16
    const void* fus_gate2  = nullptr; // [3072] BF16
    const void* final_norm = nullptr; // [3072] BF16
    // logit_correction (rank=128, inter=3072, num_slots=7)
    const void* lc_hnorm   = nullptr; // [3072] BF16
    const void* lc_enorm   = nullptr; // [3072] BF16
    const void* lc_gu_w    = nullptr; // [6144, 6144] BF16 (fused gate+up)
    const void* lc_down_w  = nullptr; // [128, 3072] BF16
    const void* lc_out_w   = nullptr; // [120832, 128] BF16
    const void* lc_slot_sc = nullptr; // [7] BF16
    // confidence_head ([1, 3200] + [1])
    const void* conf_w     = nullptr; // [1, 3200] BF16
    const void* conf_b     = nullptr; // [1] BF16
    Hy4DFlyLayerWeights layers[HY4_DFLY_LAYERS];
};

struct Hy4VisionLayerWeights {
    const void* in_ln_w   = nullptr; // [1152] BF16
    const void* in_ln_b   = nullptr; // [1152] BF16
    const void* qkv_w     = nullptr; // [3456, 1152] BF16 (fused q+k+v)
    const void* qkv_b     = nullptr; // [3456] BF16
    const void* o_w       = nullptr; // [1152, 1152] BF16
    const void* o_b       = nullptr; // [1152] BF16
    const void* post_ln_w = nullptr; // [1152] BF16
    const void* post_ln_b = nullptr; // [1152] BF16
    const void* fc1_w     = nullptr; // [4304, 1152] BF16
    const void* fc1_b     = nullptr; // [4304] BF16
    const void* fc2_w     = nullptr; // [1152, 4304] BF16
    const void* fc2_b     = nullptr; // [1152] BF16
};

struct Hy4VisionWeights {
    bool valid = false;
    const void* patch_w       = nullptr; // [1152, 768] BF16
    const void* patch_b       = nullptr; // [1152] BF16
    const void* pos_embed     = nullptr; // [16385, 1152] BF16
    const void* perc_norm_w   = nullptr; // [1152] BF16
    const void* perc_proj0_w  = nullptr; // [4608, 4608] BF16 ([4608, 1152, 2, 2])
    const void* perc_proj0_b  = nullptr; // [4608] BF16
    const void* perc_proj2_w  = nullptr; // [3072, 4608] BF16 ([3072, 4608, 1, 1])
    const void* perc_proj2_b  = nullptr; // [3072] BF16
    const void* image_newline = nullptr; // [3072] BF16
    Hy4VisionLayerWeights layers[HY4_VIT_LAYERS];
};

struct Hy4FlashModelWeights {
    const void* host_embed_tokens = nullptr; // CPU RAM [120832, 3072] BF16
    const void* lm_head_w         = nullptr; // GPU [120832, 3072] BF16
    const void* final_norm_w      = nullptr; // GPU [3072] BF16
    const float* hc_head_fn       = nullptr; // GPU [4, 12288] FP32
    const float* hc_head_scale    = nullptr; // GPU [1] FP32
    const float* hc_head_base     = nullptr; // GPU [4] FP32
    const int32_t* host_engram_lookup = nullptr; // CPU RAM [120818] I32

    Hy4EngramLayerWeights engram[HY4_NUM_ENGRAM_LAYERS];
    Hy4LayerWeights       layers[HY4_NUM_LAYERS];
    Hy4DFlyWeights        dfly;
    Hy4VisionWeights      vision;
};

} // namespace magnon::models
