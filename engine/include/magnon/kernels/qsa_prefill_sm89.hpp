#pragma once
// Magnon SM89 High-Throughput QSA Sparse Prefill Turbo:
//   1. FP8 Tensor-Core MQA Indexer (mma.m16n8k32.f32.e4m3.e4m3.f32) + Deterministic 2-Pass SMEM Radix Top-512
//   2. V24/V26 FWHT-INT8 QK + Zero-Transpose FP8 PV QSA Prefill (BQ=8, 1-Barrier, 2-Pair Warp Stealing, Zero Spill!)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm89 {

struct QsaPrefillWorkspace {
    static constexpr int MAX_KV_TOKENS = 1048576; // Full 1M context for V24 BQ=8 FWHT-INT8/FP8 Prefill (+ Active-Bitmask Skip!)
    static constexpr int MAX_KV_BLKS   = MAX_KV_TOKENS / 4; // 262,144 4-token blocks
    static constexpr int MAX_IDX_BLKS  = 262144; // Full 1,048,576 (1M) context for SM89 FP8 TC Indexer!
    static constexpr int MAX_G8        = 1024;   // max_chunk_tokens / 8 (up to 8192 tokens/chunk)
    static constexpr int PF2_MAX_SH_8  = 2048;
    static constexpr int PF2_MAX_SUB_8 = 1024;
    static constexpr int IDX_Q_CHUNK   = 512;

    // 512 MiB: K_s8 [2, MAX_KV_TOKENS, 256] (also aliased for idx_logits_u16 [512, MAX_KV_BLKS] = 256 MiB during indexer!)
    uint8_t*  k_s8      = nullptr;
    // 512 MiB: V_fp8_t4 [2, MAX_KV_BLKS, 256, 4] (also aliased for idx_q_fp8 + idx_k_fp8 + idx_k_s <= 37 MiB during indexer!)
    uint8_t*  v_fp8_t4  = nullptr;
    float*    k_s       = nullptr; // [2, MAX_KV_TOKENS] (8 MiB)
    float*    v_s       = nullptr; // [2, MAX_KV_TOKENS] (8 MiB)

    int32_t*  sh_blks       = nullptr; // [MAX_G8, PF2_MAX_SH_8]
    uint32_t* sh_masks      = nullptr; // [MAX_G8, PF2_MAX_SH_8]
    int32_t*  n_sh          = nullptr; // [MAX_G8]
    int32_t*  sub_blks      = nullptr; // [MAX_G8, 4, PF2_MAX_SUB_8]
    uint16_t* sub_masks     = nullptr; // [MAX_G8, 4, PF2_MAX_SUB_8]
    int32_t*  n_sub         = nullptr; // [MAX_G8, 4]
    int32_t*  g_status      = nullptr; // [MAX_G8]
    uint8_t*  g_work        = nullptr; // [MAX_G8]
    int32_t*  g_order       = nullptr; // [MAX_G8]
    uint32_t* active_bitmap = nullptr; // [MAX_KV_BLKS / 32] = 32 KB (1 bit per 4-token block for active-only dequant!)

    int       cap_g8    = 0;
};

// Fast SM89 FP8 Tensor-Core MQA Indexer + Deterministic 2-Pass Radix Top-512.
// Assumes idx_q_ready [T, 4, 128] and comp_k_fp8/comp_k_s (or BF16 comp_k_cache) are already populated!
// Returns true if executed, false if disabled or out of workspace bounds (caller falls back).
bool qsa_indexer_topk512_fp8_tc_sm89(
    const __nv_bfloat16* idx_q_ready,
    const __nv_bfloat16* comp_k_cache,
    const int32_t* page_table_row,
    int32_t* out_topk,
    int T, int past_len,
    QsaPrefillWorkspace& ws,
    cudaStream_t stream,
    const uint8_t* comp_k_fp8 = nullptr,
    const float*   comp_k_s   = nullptr
);

// Fast SM89 V24/V26 FWHT-INT8 QK + Zero-Transpose FP8 PV Sparse QSA Prefill (Paged BF16 & FP4_BLOCK16 KV).
// Returns true if executed, false if disabled or out of workspace bounds (caller falls back).
bool qsa_attn_prefill_v24_paged_sm89(
    const __nv_bfloat16* q,           // [T, 16, 256]
    const __nv_bfloat16* gate,        // [T, 16, 256]
    const __nv_bfloat16* k_bf16,      // [max_kv_tokens, 2, 256] (if is_bf16_kv)
    const __nv_bfloat16* v_bf16,      // [max_kv_tokens, 2, 256] (if is_bf16_kv)
    const uint8_t* k_fp4,             // [max_kv_tokens, 2, 128] (if !is_bf16_kv)
    const uint8_t* k_sf,              // [max_kv_tokens, 2, 16]
    const uint8_t* v_fp4,             // [max_kv_tokens, 2, 128]
    const uint8_t* v_sf,              // [max_kv_tokens, 2, 16]
    const int32_t* page_table_row,    // nullptr => identity!
    const int32_t* topk_blocks,       // [T, 512] 4-token block indices!
    __nv_bfloat16* out,               // [T, 16, 256]
    int T, int past_len, bool is_bf16_kv,
    QsaPrefillWorkspace& ws,
    cudaStream_t stream
);

} // namespace magnon::sm89
