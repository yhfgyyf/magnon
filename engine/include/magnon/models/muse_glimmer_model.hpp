#pragma once
// Magnon Muse-Glimmer-1.5-30B-NVFP4 + Official DFlash2 + 50L ViT-G/14 Model State & Memory Pools

#include "magnon/kernels/muse_sm120.hpp"
#include "magnon/kernels/muse_dflash2_sm120.hpp"
#include "magnon/kernels/muse_vision_sm120.hpp"
#include "magnon/ir/tensor.hpp"

#include <cuda_bf16.h>
#include <cstdint>
#include <vector>

namespace magnon::models {

struct MuseLayerWeights {
    bool is_global = false; // L % 4 == 3 (13 Global NoPE layers; 39 SWA-2048 RoPE layers)
    int  global_idx = -1;   // 0..12 if is_global
    int  swa_idx    = -1;   // 0..38 if !is_global

    const __nv_bfloat16* in_ln_w        = nullptr; // [6656] Gemma (+1), eps=1e-5
    const __nv_bfloat16* post_attn_ln_w = nullptr; // [6656] Gemma (+1), eps=1e-8
    const __nv_bfloat16* pre_ffn_ln_w   = nullptr; // [6656] Gemma (+1), eps=1e-5
    const __nv_bfloat16* post_ffn_ln_w  = nullptr; // [6656] Gemma (+1), eps=1e-8

    ir::Nvfp4LinearWeight attn_qkvg; // [8704, 6656] W4A16
    ir::Nvfp4LinearWeight attn_o;    // [6656, 4096] W4A16
    ir::Nvfp4LinearWeight mlp_gu;    // [39936, 6656] W4A4 (or W4A16 ref)
    ir::Nvfp4LinearWeight mlp_down;  // [6656, 19968] W4A4 (or W4A16 ref)
};

struct MuseTargetWeights {
    ir::Nvfp4LinearWeight embed_tokens; // [202048, 6656] W4A16
    const __nv_bfloat16*  final_norm_w = nullptr; // [6656] Standard RMSNorm (NO +1), eps=1e-5
    ir::Nvfp4LinearWeight lm_head;      // [202048, 6656] W4A16 + out_mult + softcap=20
    MuseLayerWeights      layers[sm120::MUSE_NUM_LAYERS];

    uint8_t* swizzled_sf_arena = nullptr;
    size_t   swizzled_sf_bytes = 0;
};

struct MuseDFlash2LayerWeights {
    const __nv_bfloat16* in_ln_w        = nullptr;
    const __nv_bfloat16* post_ln_w      = nullptr;
    const __nv_bfloat16* q_norm_w       = nullptr;
    const __nv_bfloat16* k_norm_w       = nullptr;
    const __nv_bfloat16* attn_conv_base = nullptr;
    const __nv_bfloat16* mlp_conv_base  = nullptr;
    ir::LinearWeight     attn_conv_proj;
    ir::LinearWeight     mlp_conv_proj;

    ir::Nvfp4LinearWeight attn_qkv;
    ir::Nvfp4LinearWeight attn_kv;
    ir::Nvfp4LinearWeight attn_o;
    ir::Nvfp4LinearWeight mlp_gu;
    ir::Nvfp4LinearWeight mlp_down;
};

struct MuseDFlash2Weights {
    bool loaded = false;
    ir::Nvfp4LinearWeight fc;
    const __nv_bfloat16*  hidden_norm_w  = nullptr;
    const __nv_bfloat16*  norm_w         = nullptr;
    ir::LinearWeight      sel_hidden_proj;
    const __nv_bfloat16*  sel_pred_cb    = nullptr;
    const __nv_bfloat16*  sel_succ_cb    = nullptr;
    MuseDFlash2LayerWeights layers[sm120::MUSE_DF_NUM_LAYERS];
};

// 50L ViT-G/14 Vision Tower + Adapter + Projection Weights
struct MuseVisionLayerWeights {
    bool is_full_attn = false; // L=3,7,...,47 and L=49!
    const __nv_bfloat16* norm1_w = nullptr;
    const __nv_bfloat16* norm1_b = nullptr;
    const __nv_bfloat16* norm2_w = nullptr;
    const __nv_bfloat16* norm2_b = nullptr;

    ir::Mxfp8LinearWeight q_proj;    // [1536, 1536] MXFP8 + BF16 bias
    ir::Mxfp8LinearWeight k_proj;    // [1536, 1536] MXFP8 + BF16 bias
    ir::Mxfp8LinearWeight v_proj;    // [1536, 1536] MXFP8 + BF16 bias
    ir::Mxfp8LinearWeight o_proj;    // [1536, 1536] MXFP8 + BF16 bias

    ir::Nvfp4LinearWeight mlp_fc1;   // [8960, 1536] W4A16 NVFP4
    const __nv_bfloat16*  mlp_fc1_b = nullptr; // [8960] BF16 bias
    ir::Mxfp8LinearWeight mlp_fc2;   // [1536, 8960] MXFP8 + BF16 bias
};

struct MuseVisionWeights {
    bool loaded = false;
    ir::LinearWeight     patch_embed;   // [1536, 1176] BF16
    const __nv_bfloat16* pos_table = nullptr; // [1024, 1536] BF16
    const __nv_bfloat16* ln_pre_w  = nullptr;
    const __nv_bfloat16* ln_pre_b  = nullptr;
    const __nv_bfloat16* ln_post_w = nullptr;
    const __nv_bfloat16* ln_post_b = nullptr;
    MuseVisionLayerWeights layers[sm120::MUSE_VIS_LAYERS];
    ir::LinearWeight     adapter_fc1;   // [4096, 6144] BF16
    ir::LinearWeight     adapter_fc2;   // [4096, 4096] BF16
    ir::LinearWeight     vision_proj;   // [6656, 4096] BF16

    uint8_t*             swizzled_sf_arena = nullptr;
    size_t               swizzled_sf_bytes = 0;
};

struct MuseGlobalKvPool {
    int    kv_dtype    = MAGNON_KV_FP4_BLOCK16;
    int    max_pages   = 0;
    size_t bytes_per_page_all = 0;
    size_t total_bytes = 0;
    void*  arena_ptr   = nullptr;

    uint8_t*       k_fp4[sm120::MUSE_NUM_GLOBAL]  = {};
    uint8_t*       k_sf[sm120::MUSE_NUM_GLOBAL]   = {};
    uint8_t*       v_fp4[sm120::MUSE_NUM_GLOBAL]  = {};
    uint8_t*       v_sf[sm120::MUSE_NUM_GLOBAL]   = {};
    __nv_bfloat16* k_bf16[sm120::MUSE_NUM_GLOBAL] = {};
    __nv_bfloat16* v_bf16[sm120::MUSE_NUM_GLOBAL] = {};

    // Device pointer arrays [13] for single-burst HiCache page pack/unpack
    uint8_t**       d_k_fp4  = nullptr;
    uint8_t**       d_k_sf   = nullptr;
    uint8_t**       d_v_fp4  = nullptr;
    uint8_t**       d_v_sf   = nullptr;
    __nv_bfloat16** d_k_bf16 = nullptr;
    __nv_bfloat16** d_v_bf16 = nullptr;

    bool is_bf16() const { return kv_dtype == MAGNON_KV_BF16; }
};

struct MuseSwaKvPool {
    bool   is_fp8           = false;
    int    max_slots        = 0;
    size_t slot_layer_bytes = 0;
    size_t total_bytes      = 0;
    void*  arena_ptr        = nullptr;

    void*  k_ring[sm120::MUSE_NUM_SWA] = {};
    void*  v_ring[sm120::MUSE_NUM_SWA] = {};
    void** d_k_rings = nullptr;
    void** d_v_rings = nullptr;
};

struct MuseDraftKvPool {
    int    max_slots        = 0;
    size_t slot_layer_bytes = 0;
    size_t total_bytes      = 0;
    void*  arena_ptr        = nullptr;

    __nv_bfloat16* k_ring[sm120::MUSE_DF_NUM_LAYERS] = {};
    __nv_bfloat16* v_ring[sm120::MUSE_DF_NUM_LAYERS] = {};
};

struct MuseL2HiCache {
    static constexpr size_t PINNED_BOUNCE_BYTES = 16ULL * 1024 * 1024;
    bool     enabled            = false;
    int      num_l2_kv_pages    = 0;
    int      num_l2_mamba_slots = 0;
    size_t   kv_page_bytes      = 0;
    size_t   mamba_slot_bytes   = 0; // All 39 SWA (K+V) + optional 5 Draft (K+V)
    size_t   kv_mmap_bytes      = 0;
    size_t   mamba_mmap_bytes   = 0;
    uint8_t* host_kv_pool       = nullptr;
    uint8_t* host_mamba_pool    = nullptr;
    uint8_t* pinned_bounce      = nullptr;
};

} // namespace magnon::models
