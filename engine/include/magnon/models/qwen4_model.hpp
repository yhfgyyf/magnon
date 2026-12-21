#pragma once
// Magnon Model IR — Qwen4-35B-A3B-NVFP4 Target Model Weights, State Pools & Forward API

#include "magnon/c_api.h"
#include "magnon/hal/arena.hpp"
#include "magnon/hal/kernel_registry.hpp"
#include "magnon/ir/tensor.hpp"
#include "magnon/kernels/df11_sm89.hpp"
#include "magnon/kernels/fp8_b128_sm89.hpp"
#include "magnon/kernels/gdn_sm89.hpp"
#include "magnon/kernels/hc_sm89.hpp"
#include "magnon/kernels/nvfp4_moe_sm89.hpp"
#include "magnon/kernels/qsa_batched_sm89.hpp"
#include "magnon/kernels/qsa_prefill_sm89.hpp"
#include "magnon/kernels/suffix_sm89.hpp"
#include "magnon/kernels/tree_verify_sm89.hpp"
#include "magnon/kernels/w4_lmhead_sm89.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace magnon::qwen4 {

struct Qwen4Config {
    static constexpr int VOCAB_SIZE          = 248320;
    static constexpr int HIDDEN_SIZE         = 2048;
    static constexpr int HC_COUNT            = 4;
    static constexpr int HC_WIDTH            = HIDDEN_SIZE * HC_COUNT; // 8192
    static constexpr int HC_LOWRANK          = 256;
    static constexpr int NUM_LAYERS          = 40;
    static constexpr int NUM_GDN_LAYERS      = 30;
    static constexpr int NUM_QSA_LAYERS      = 10;

    // GDN linear attention
    static constexpr int GDN_NUM_K_HEADS     = 16;
    static constexpr int GDN_NUM_V_HEADS     = 32;
    static constexpr int GDN_HEAD_DIM        = 128;
    static constexpr int GDN_KEY_DIM         = GDN_NUM_K_HEADS * GDN_HEAD_DIM; // 2048
    static constexpr int GDN_VAL_DIM         = GDN_NUM_V_HEADS * GDN_HEAD_DIM; // 4096
    static constexpr int GDN_CONV_DIM        = GDN_KEY_DIM * 2 + GDN_VAL_DIM;  // 8192
    static constexpr int GDN_CONV_K          = 4;
    static constexpr int GDN_IN_PROJ_DIM     = 12352; // 8192 + 4096 + 32 + 32

    // QSA full attention
    static constexpr int QSA_NUM_Q_HEADS     = 16;
    static constexpr int QSA_NUM_KV_HEADS    = 2;
    static constexpr int QSA_HEAD_DIM        = 256;
    static constexpr int QSA_ROTARY_DIM      = 64;   // partial_rotary_factor = 0.25
    static constexpr float ROPE_THETA        = 10000000.0f;
    static constexpr int QSA_QKV_DIM         = 9216; // 8192 (q+gate) + 512 (k) + 512 (v)
    static constexpr int IDX_N_HEADS         = 4;
    static constexpr int IDX_KV_HEADS        = 1;
    static constexpr int IDX_HEAD_DIM        = 128;
    static constexpr int IDX_COMPRESS_RATIO  = 4;
    static constexpr int IDX_BUDGET          = 2048;
    static constexpr int IDX_BLOCK_TOPK      = IDX_BUDGET / IDX_COMPRESS_RATIO; // 512

    // MoE
    static constexpr int NUM_EXPERTS         = 256;
    static constexpr int TOP_K               = 8;
    static constexpr int MOE_INTER           = 512;
    static constexpr int SHARED_INTER        = 512;

    // PLE (layer_id = 1, config ple_layer_ids = [2])
    static constexpr int PLE_LAYER_ID        = 1;
    static constexpr int PLE_NGRAM_SIZE      = 3;
    static constexpr int PLE_HEADS_PER_NGRAM = 8;
    static constexpr int PLE_TOTAL_HEADS     = 16;   // 2-gram(8) + 3-gram(8)
    static constexpr int PLE_HEAD_DIM        = 128;  // 16 * 128 = 2048
    static constexpr int PLE_CONV_K          = 4;
    static constexpr int PLE_CONV_DILATION   = 3;
    static constexpr int PLE_CONV_STATE_LEN  = (PLE_CONV_K - 1) * PLE_CONV_DILATION; // 9
    static constexpr int EOS_TOKEN_ID        = 248044;

    static constexpr float RMS_NORM_EPS      = 1e-6f;

    static constexpr bool is_qsa_layer(int l) { return ((l + 1) % 4) == 0; }
    static constexpr int qsa_layer_idx(int l) { return l / 4; }
    static constexpr int gdn_layer_idx(int l) { return l - (l / 4); }
};

struct HcWeights {
    ir::TensorView hc_norm;      // [8192] bf16 (GemmaRMSNorm: 1+w)
    ir::LinearWeight mix_down;   // [256, 8192]
    ir::LinearWeight mix_up;     // [8192, 256]
    ir::TensorView block_inject; // [4, 8192] bf16 (empty for final_hc)
};

struct PleWeights {
    ir::LinearWeight key_proj;     // [8192, 2048]
    ir::LinearWeight value_proj;   // [2048, 2048]
    ir::TensorView conv1d;         // [8192, 1, 4] bf16
    ir::TensorView norm_conv;      // [8192] bf16 (Gemma +1)
    ir::TensorView norm_key;       // [8192] bf16 (Gemma +1)
    ir::TensorView norm_query;     // [8192] bf16 (Gemma +1)
    ir::TensorView multipliers;    // [3] int64
    ir::TensorView heads_offsets;  // [16] int64
    ir::TensorView heads_vocabs;   // [16] int64
    ir::TensorView weight_scale;   // [1] float32
    ir::TensorView ngram_table;    // [128, 1250028, 128] fp8_e4m3 (UVA device pointer!)
};

struct GdnWeights {
    ir::LinearWeight in_proj_qkvzba; // [12352, 2048]
    ir::LinearWeight out_proj;       // [2048, 4096]
    ir::TensorView conv1d;           // [8192, 1, 4] bf16
    ir::TensorView norm;             // [128] bf16 (plain RMSNorm, NOT +1!)
    ir::TensorView A_log;            // [32] bf16
    ir::TensorView dt_bias;          // [32] bf16
};

struct QsaWeights {
    ir::LinearWeight qkv_proj;   // [9216, 2048]
    ir::LinearWeight o_proj;     // [2048, 4096]
    ir::TensorView q_norm;       // [256] bf16 (Gemma +1)
    ir::TensorView k_norm;       // [256] bf16 (Gemma +1)
    ir::LinearWeight idx_qk_proj;// [640, 2048]
    ir::TensorView idx_q_norm;   // [128] bf16 (Gemma +1)
    ir::TensorView idx_k_norm;   // [128] bf16 (Gemma +1)
};

struct MoeWeights {
    ir::LinearWeight router;         // [256, 2048]
    ir::LinearWeight shared_gate_up; // [1024, 2048]
    ir::LinearWeight shared_down;    // [2048, 512]
    ir::TensorView shared_gate;      // [1, 2048] bf16
    ir::Nvfp4MoeWeights experts;
};

struct LayerWeights {
    bool is_qsa = false;
    bool has_ple = false;
    HcWeights attn_hc;
    HcWeights mlp_hc;
    GdnWeights gdn;
    QsaWeights qsa;
    MoeWeights moe;
};

struct Qwen4TargetWeights {
    ir::TensorView embed_tokens; // [248320, 2048] bf16
    ir::LinearWeight lm_head;    // [248320, 2048] bf16 / df11
    ir::TensorView lm_head_w4cs; // optional W4-CS index
    HcWeights final_hc;          // terminal mixer (no block_inject)
    PleWeights ple;              // layer 1 PLE
    LayerWeights layers[Qwen4Config::NUM_LAYERS];
};

// Runtime scratch + KV + GDN + PLE state pools (100% statically preallocated!)
struct Qwen4Runtime {
    MagnonEngineConfig cfg{};
    Qwen4TargetWeights w{};

    hal::StaticGpuArena scratch_arena;
    hal::StaticGpuArena state_arena;
    hal::StaticGpuArena kv_arena;
    hal::StaticGpuArena df11_arena;
    hal::StaticGpuArena w8a16_arena;
    hal::StaticGpuArena fp8_pf_arena;
    hal::StaticGpuArena fp8_b128_arena;
    std::vector<sm89::Df11Lut12Weight> df11_weights;
    std::vector<sm89::W8A16Fp8Weight>  w8a16_weights;
    std::vector<sm89::Fp8B128Weight>   fp8_b128_weights;
    std::vector<void*> df11_aux_allocs;
    bool df11_packed = false;
    bool w8a16_packed = false;
    bool fp8_pf_packed = false;
    bool fp8_b128_packed = false;

    int max_chunk_tokens = 8192;
    int max_slots = 32;          // internal slots (user_max_slots + 1 dummy for bucketed CUDA graphs)
    int max_mamba_slots = 64;    // internal state pool (user_max_mamba_slots + 1 dummy)
    int user_max_slots = 32;
    int user_max_mamba_slots = 64;
    int dummy_req_slot = -1;
    int dummy_mamba_slot = -1;
    int max_kv_tokens = 0;
    int max_kv_pages = 0;        // max_kv_tokens / 4
    int max_pages_per_req = 0;   // min(max_kv_pages, 262144) (1,048,576 tokens)
    int max_rope_len = 1048576;

    // Precomputed FP32 RoPE inv_freq [32] stored in rope_cos (exact on-the-fly sincosf -> unlimited ctx, 0 OOB, -64MB VRAM!)
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;

    // Scratch buffers (all in scratch_arena)
    __nv_bfloat16* residual      = nullptr; // [max_T, 8192]
    __nv_bfloat16* normed        = nullptr; // [max_T, 8192]
    __nv_bfloat16* mixed         = nullptr; // [max_T, 2048]
    __nv_bfloat16* hc_tmp        = nullptr; // [max_T, 256]
    __nv_bfloat16* hc_up         = nullptr; // [max_T, 8192]
    __nv_bfloat16* hc_inj        = nullptr; // [max_T, 4]
    float*         hc_gates_a    = nullptr; // [max_T, 4] precomputed HC inject gates
    float*         hc_gates_b    = nullptr; // [max_T, 4]
    __nv_bfloat16* proj_buf      = nullptr; // [max_T, 12352] (GDN qkvzba / QSA qkv / PLE key)
    __nv_bfloat16* ple_emb       = nullptr; // [max_T, 2048]
    __nv_bfloat16* ple_val       = nullptr; // [max_T, 2048]
    __nv_bfloat16* ple_gv        = nullptr; // [max_T, 8192]
    __nv_bfloat16* ple_gv_norm   = nullptr; // [max_T, 8192]
    __nv_bfloat16* gdn_q         = nullptr; // [max_T, 2048]
    __nv_bfloat16* gdn_k         = nullptr; // [max_T, 2048]
    __nv_bfloat16* gdn_v         = nullptr; // [max_T, 4096]
    __nv_bfloat16* gdn_z         = nullptr; // [max_T, 4096]
    __nv_bfloat16* gdn_b         = nullptr; // [max_T, 32]
    __nv_bfloat16* gdn_a         = nullptr; // [max_T, 32]
    __nv_bfloat16* gdn_o         = nullptr; // [max_T, 4096]
    __nv_bfloat16* qsa_q         = nullptr; // [max_T, 4096]
    __nv_bfloat16* qsa_gate      = nullptr; // [max_T, 4096]
    __nv_bfloat16* qsa_k         = nullptr; // [max_T, 512]
    __nv_bfloat16* qsa_v         = nullptr; // [max_T, 512]
    __nv_bfloat16* qsa_o         = nullptr; // [max_T, 4096]
    __nv_bfloat16* idx_qk        = nullptr; // [max_T, 640]
    __nv_bfloat16* idx_q_ready   = nullptr; // [max_T, 512]
    __nv_bfloat16* block_out     = nullptr; // [max_T, 2048]
    __nv_bfloat16* router_logits = nullptr; // [max_T, 256]
    int32_t*       topk_ids      = nullptr; // [max_T, 8]
    float*         topk_weights  = nullptr; // [max_T, 8]
    __nv_bfloat16* shared_gu     = nullptr; // [max_T, 1024]
    __nv_bfloat16* shared_act    = nullptr; // [max_T, 512]
    __nv_bfloat16* shared_out    = nullptr; // [max_T, 2048]
    __nv_bfloat16* shared_gate   = nullptr; // [max_T, 1]
    uint8_t*       pf_fp8_act_q  = nullptr; // [max_T, 4096] u8 (Block-128 FP8 main stream)
    float*         pf_fp8_act_s  = nullptr; // [32, max_T] f32 (Block-128 scales)
    uint8_t*       aux_fp8_act_q = nullptr; // [max_T, 2048] u8 (Block-128 FP8 aux stream for shared expert!)
    float*         aux_fp8_act_s = nullptr; // [16, max_T] f32
    sm89::Nvfp4MoeWorkspace moe_ws{};
    sm89::GdnWorkspace      gdn_ws{};
    sm89::QsaSplitKScratch  qsa_sk{};
    sm89::QsaPrefillWorkspace qsa_pf_ws{};
    sm89::SuffixWorkspace   suffix_ws{};
    sm89::W4LmHeadIndex     w4_lm_idx{};
    sm89::W4LmHeadWorkspace w4_lm_ws{};
    cudaEvent_t    ev_moe_start  = nullptr;
    cudaEvent_t    ev_sh_done    = nullptr;
    bool           moe_repacked  = false;
    __nv_bfloat16* logits_bf16   = nullptr; // [max_slots * 8, 248320]
    float*         logits_f32    = nullptr; // [248320]
    int32_t*       d_token_ids   = nullptr; // [max_T]
    int32_t*       d_positions   = nullptr; // [max_T]
    int32_t*       d_pos_3d      = nullptr; // [3 * max_T] optional 3D MRoPE positions
    int32_t*       d_vis_map     = nullptr; // [max_T] -1 or vision embed index
    __nv_bfloat16* d_vis_embeds  = nullptr; // [max_T, 2048]
    int32_t*       d_kv_slots    = nullptr; // [max_T]
    int32_t*       d_argmax      = nullptr; // [256]
    int32_t*       d_qsa_topk    = nullptr; // [max_T, 512]
    __nv_bfloat16* dflash_aux    = nullptr; // [max_T, 10240] (5 target layers x 2048)

    // Batched decode/verify device staging buffers (all in scratch_arena)
    int32_t*                 d_batch_req_slots   = nullptr; // [32]
    int32_t*                 d_batch_mamba_slots = nullptr; // [32]
    int32_t*                 d_batch_past_lens   = nullptr; // [32]
    int32_t*                 d_batch_rope_lens   = nullptr; // [32]
    int32_t*                 d_batch_anchor_ids  = nullptr; // [32]
    int32_t*                 d_batch_accept_lens = nullptr; // [32]
    int32_t*                 d_batch_acc_toks_b8 = nullptr; // [32, 8]
    sm89::GpuSamplingConfig* d_batch_samp_cfg    = nullptr; // [32]
    sm89::GpuAcceptOutput*   d_batch_accept_out  = nullptr; // [32]
    sm89::GpuAcceptOutput*   h_batch_accept_out  = nullptr; // pinned host [32]
    int32_t*                 h_suffix_all_skip   = nullptr; // pinned host [1]
    sm89::TreeVerifyState*   d_tree_state        = nullptr; // device [1] (B=1 W=8 Tree Verify)
    const __nv_bfloat16**    d_idx_k_norm_ptrs   = nullptr; // device [10] QSA idx_k_norm pointers
    int32_t*                 d_batch_active_b    = nullptr; // device [1] real active B for bucket-padded CUDA graphs
    int32_t*                 d_ragged_cu_seqlens = nullptr; // device [40] cu_seqlens[B+1] for ragged short prefill
    int32_t*                 d_ragged_tok_req    = nullptr; // device [max_T] token -> req idx b
    int32_t*                 d_ragged_tok_pos    = nullptr; // device [max_T] token -> local offset t

    int32_t        slot_mrope_delta[128] = {};      // indexed by mamba_slot!
    int32_t        slot_synced_pages[40] = {};      // incremental KV page-table upload tracker per req_slot
    int32_t        slot_has_page_table[40] = {};    // 1 if paged table uploaded for req_slot, 0 => identity!
    int32_t        mamba_active_req_slot[128] = {}; // -1 or req_slot currently owning ReplaySSM ring for mamba_slot

    // Batched W=8 lightweight intermediate buffers for PLE & QSA pending_k (in state_arena)
    __nv_bfloat16* spec_ple_conv_inter = nullptr; // [max_slots, 8, 8192, 9]
    int32_t*       spec_ple_hist_inter = nullptr; // [max_slots, 8, 2]
    __nv_bfloat16* spec_idx_pend_inter = nullptr; // [10, max_slots, 8, 4, 128]

    // GPU Paged-KV table [max_slots, max_pages_per_req] (PAGE_SIZE=4 tokens = 1 QSA compressed block!)
    int32_t*       kv_page_table = nullptr;

    // State pools (all in state_arena, indexed by mamba_slot 0..max_mamba_slots-1!)
    // GDN conv_state: [30, max_mamba_slots, 8192, 3] bf16
    __nv_bfloat16* gdn_conv_state = nullptr;
    // GDN ssm_state: [30, max_mamba_slots, 32, 128, 128] float (FP32) or bf16
    void*          gdn_ssm_state  = nullptr;
    // PLE conv_state: [max_mamba_slots, 8192, 9] bf16
    __nv_bfloat16* ple_conv_state = nullptr;
    // PLE token history: [max_mamba_slots, 2] int32
    int32_t*       ple_tok_hist   = nullptr;
    // QSA indexer pending key ring: [10, max_mamba_slots, 4, 128] bf16
    __nv_bfloat16* idx_pending_k  = nullptr;
    // QSA indexer compressed K cache: [10, max_kv_pages, 128] bf16 + persistent FP8 cache for Swap-AB TC decode
    __nv_bfloat16* idx_comp_k     = nullptr;
    uint8_t*       idx_comp_k_fp8 = nullptr; // [10, max_kv_pages, 128] e4m3
    float*         idx_comp_k_s   = nullptr; // [10, max_kv_pages] f32

    // KV pool (all in kv_arena)
    // BF16 mode: k_bf16/v_bf16 [10, max_kv_tokens, 2, 256]
    __nv_bfloat16* kv_k_bf16 = nullptr;
    __nv_bfloat16* kv_v_bf16 = nullptr;
    // FP4_BLOCK16 mode: qdata [10, max_kv_tokens, 2, 128] u8, scale [10, max_kv_tokens, 2, 16] fp8
    uint8_t*       kv_k_fp4  = nullptr;
    uint8_t*       kv_k_sf   = nullptr;
    uint8_t*       kv_v_fp4  = nullptr;
    uint8_t*       kv_v_sf   = nullptr;

    ~Qwen4Runtime();
    void bind_weights(const std::unordered_map<std::string, ir::TensorView>& tensors);
    void repack_moe_weights_inplace(cudaStream_t stream);
    void pack_df11_weights(cudaStream_t stream);
    void pack_w8a16_weights(cudaStream_t stream);
    void pack_fp8_b128_weights(cudaStream_t stream);
    void pack_fp8_prefill_weights(cudaStream_t stream);
    void detach_freed_dense_bf16(const void* tmp_base, uint64_t tmp_bytes);
    void allocate_pools(const MagnonEngineConfig& config, uint64_t free_vram_bytes, int resolved_mamba_slots);
    void reset_slot(int mamba_slot, cudaStream_t stream);
    void reset_req_slot(int req_slot, cudaStream_t stream);
    void clone_mamba_state(int src_mamba_slot, int dst_mamba_slot, cudaStream_t stream);
    void sync_page_table_for_req(int req_slot, const int32_t* host_pages, int num_pages, bool force_full, cudaStream_t stream);

    // Run single-sequence chunked prefill (supports Paged-KV, mamba_slot, FlashQLA v3, Fused HC, 3D MRoPE, Vision!)
    void forward_single_seq(
        const int32_t* host_tokens,
        int num_tokens,
        int past_len,
        int req_slot,
        int mamba_slot,
        bool use_paged_kv,
        hal::KernelBackend& backend,
        hal::StreamPool& streams,
        bool compute_logits,
        float* out_host_logits_f32, // optional [248320]
        int32_t* out_argmax_id,     // optional
        bool capture_dflash_aux = false,
        const int32_t* host_pos_3d = nullptr,       // optional [3 * num_tokens]
        const uint16_t* host_vis_embeds = nullptr,  // optional [num_vis_tokens * 2048]
        int num_vis_tokens = 0,
        bool keep_logits_on_device = false          // true => leaves last-token logits_bf16[0] for GPU sampling!
    );

    // Unified Batched Decode / Speculative Verify (B=1..32, W=1..8, M=B*W<=256)!
    // Writes logits_bf16[0 .. B*W-1, 248320] and optional dflash_aux[0 .. B*W-1, 10240] on GPU (NO host sync!).
    void forward_batched_decode_verify(
        const int32_t* d_tok_ids,         // [B * W] on GPU
        int B, int W,
        int max_total_len,
        bool use_paged_kv,
        bool save_inter_for_commit,
        bool capture_dflash_aux,
        hal::KernelBackend& backend,
        hal::StreamPool& streams,
        cudaStream_t s,
        bool logits_last_only = false,
        int w4_lmhead_k = 0, // 0=full BF16, 1=W4 Top-1 greedy, 32=W4 Top-32 exact BF16 stochastic
        bool compute_logits = true,
        const sm89::TreeVerifyState* tree_state = nullptr
    );

    // Commit batched speculative verify states on GPU (PLE + GDN Conv + ReplaySSM/FP32 + QSA Pending)
    void commit_batched_verify(
        int B, int W, bool is_spec_verify, cudaStream_t s,
        const sm89::TreeVerifyState* tree_state = nullptr,
        bool use_paged_kv = true
    );

    // Single-Pass Ragged Batched Short Prefill (B=2..32, sum(L_b)<=2048, max(past+L_b)<=2048)
    // Executes all B variable-length prompts in ONE forward pass, updates PLE/GDN/QSA states directly,
    // captures DFlash2 aux [total_M, 10240], and runs LM Head on the B final tokens!
    void forward_ragged_batched_prefill(
        const int32_t* d_tok_ids,         // [total_M] on GPU
        int B, int total_M,
        int max_total_len,
        bool use_paged_kv,
        bool capture_dflash_aux,
        hal::KernelBackend& backend,
        hal::StreamPool& streams,
        cudaStream_t s,
        int w4_lmhead_k = 0
    );
};

// CUDA kernel launch declarations (implemented in engine/kernels/sm89/qwen4_ops_sm89.cu)
void launch_init_rope_table(float* cos_tab, float* sin_tab, int max_len, int half_rot, float theta, cudaStream_t s);
void launch_embed_widen_hc(
    const int32_t* tok_ids, const __nv_bfloat16* embed, __nv_bfloat16* residual, int T, cudaStream_t s,
    const int32_t* vis_map = nullptr, const __nv_bfloat16* vis_embeds = nullptr
);
void launch_grouped_gemma_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int T, int groups, int gdim, float eps, cudaStream_t s);
void launch_silu_div_const(__nv_bfloat16* x, int n, float inv_div, cudaStream_t s);
void launch_hc_mix_reduce(const __nv_bfloat16* up_logits, const __nv_bfloat16* normed, __nv_bfloat16* mixed, int T, cudaStream_t s);
void launch_hc_combine(const __nv_bfloat16* inj_logits, const __nv_bfloat16* block_out, __nv_bfloat16* residual, int T, cudaStream_t s);

void launch_ple_hash_gather(
    const int32_t* tok_ids, int32_t* tok_hist, int T, int past_len,
    const int64_t* multipliers, const int64_t* offsets, const int64_t* vocabs,
    const uint8_t* ngram_fp8_table, const float* weight_scale,
    __nv_bfloat16* out_emb, cudaStream_t s
);
void launch_ple_gate_value(
    const __nv_bfloat16* key_norm, const __nv_bfloat16* query_norm,
    const __nv_bfloat16* value, __nv_bfloat16* gated_val, int T, cudaStream_t s
);
void launch_ple_dilated_conv1d_add(
    const __nv_bfloat16* gv_norm, const __nv_bfloat16* gv,
    const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* residual, int T, int past_len, cudaStream_t s
);

void launch_gdn_conv_silu_split(
    const __nv_bfloat16* qkvzba, const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state,
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    __nv_bfloat16* z, __nv_bfloat16* b, __nv_bfloat16* a,
    int T, int past_len, cudaStream_t s,
    bool fuse_qk_l2norm = false,
    const float* x_s = nullptr,
    const float* w_s = nullptr
);
void launch_quant_bf16_to_fp8_pc(
    const __nv_bfloat16* x_bf16, uint8_t* x_q, float* x_s, int M, int K, cudaStream_t s
);
bool launch_fp8_prefill_gemm_bf16(
    const __nv_bfloat16* x_bf16, const ir::LinearWeight& w, __nv_bfloat16* y_bf16,
    int M, uint8_t* act_q_scratch, float* act_s_scratch,
    hal::StreamPool& streams, cudaStream_t s, bool apply_scale = true
);
void launch_gdn_recurrence_single(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    void* ssm_state, bool ssm_fp32, __nv_bfloat16* out, int T, cudaStream_t s
);
void launch_gdn_gated_rmsnorm(
    const __nv_bfloat16* o, const __nv_bfloat16* z, const __nv_bfloat16* w,
    __nv_bfloat16* out, int T, float eps, cudaStream_t s
);

void launch_qsa_qk_norm_rope_gate(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    const float* rope_cos, const float* rope_sin, int rope_past_len,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int T, float eps, cudaStream_t s, const int32_t* pos_3d = nullptr,
    const float* x_s = nullptr, const float* w_s = nullptr
);
void launch_qsa_kv_store_bf16(
    const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, int T, int past_len, bool fp4_fake_quant, cudaStream_t s
);
void launch_qsa_kv_store_fp4(
    const __nv_bfloat16* k, const __nv_bfloat16* v,
    uint8_t* k_qdata, uint8_t* k_sf, uint8_t* v_qdata, uint8_t* v_sf,
    int T, int past_len, cudaStream_t s
);
void launch_qsa_indexer_update_and_select(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* idx_q_norm, const __nv_bfloat16* idx_k_norm,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* pending_k, __nv_bfloat16* comp_k_cache, __nv_bfloat16* idx_q_ready,
    int32_t* out_topk_blocks, int T, int past_len, float eps, cudaStream_t s
);
void launch_qsa_attn_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int32_t* topk_blocks, // NULL when total_len <= 2048
    __nv_bfloat16* out, int T, int past_len, cudaStream_t s
);
void launch_qsa_attn_fp4(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_qdata, const uint8_t* k_sf, const uint8_t* v_qdata, const uint8_t* v_sf,
    const int32_t* topk_blocks,
    __nv_bfloat16* out, int T, int past_len, cudaStream_t s
);

void launch_moe_router_topk8(
    const __nv_bfloat16* logits, int32_t* topk_ids, float* topk_weights, int T, cudaStream_t s
);
void launch_nvfp4_moe_exact(
    const __nv_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const ir::Nvfp4MoeWeights& ew,
    float* out_accum, int T, cudaStream_t s
);
void launch_shared_swiglu(const __nv_bfloat16* gu, __nv_bfloat16* act, int T, int inter, cudaStream_t s);
void launch_add_shared_and_cast(
    const float* moe_accum, const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_gate,
    __nv_bfloat16* out_bf16, int T, int hidden, cudaStream_t s
);
void launch_bf16_to_f32_argmax(
    const __nv_bfloat16* logits_bf16, float* logits_f32, int32_t* out_argmax, int vocab, cudaStream_t s
);
void launch_bf16_argmax_batched(
    const __nv_bfloat16* logits_bf16, int32_t* out_argmax, int rows, int vocab, cudaStream_t s
);
void launch_copy_dflash_aux_slice(
    const __nv_bfloat16* mixed, __nv_bfloat16* aux_10240, int T, int slice_idx, cudaStream_t s
);
void launch_ple_hash_gather_inter(
    const int32_t* tok_ids, int32_t* tok_hist, int32_t* tok_hist_inter, int W, int past_len,
    const int64_t* multipliers, const int64_t* offsets, const int64_t* vocabs,
    const uint8_t* ngram_fp8_table, const float* weight_scale,
    __nv_bfloat16* out_emb, cudaStream_t s
);
void launch_ple_dilated_conv1d_add_inter(
    const __nv_bfloat16* gv_norm, const __nv_bfloat16* gv,
    const __nv_bfloat16* conv_w, __nv_bfloat16* conv_state, __nv_bfloat16* conv_state_inter,
    __nv_bfloat16* residual, int W, int past_len, cudaStream_t s
);
void launch_gdn_conv_silu_split_inter(
    const __nv_bfloat16* qkvzba, const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state, __nv_bfloat16* conv_state_inter,
    __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    __nv_bfloat16* z, __nv_bfloat16* b, __nv_bfloat16* a,
    int W, int past_len, cudaStream_t s
);
void launch_gdn_recurrence_single_inter(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* a, const __nv_bfloat16* b,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    void* ssm_state, void* ssm_state_inter, bool ssm_fp32, __nv_bfloat16* out, int W, cudaStream_t s
);
void launch_qsa_indexer_update_and_select_inter(
    const __nv_bfloat16* idx_qk, const __nv_bfloat16* idx_q_norm, const __nv_bfloat16* idx_k_norm,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* pending_k, __nv_bfloat16* pending_k_inter, __nv_bfloat16* comp_k_cache, __nv_bfloat16* idx_q_ready,
    int32_t* out_topk_blocks, int W, int past_len, float eps, cudaStream_t s
);
void launch_reset_mamba_slot(
    void* gdn_ssm_state,
    __nv_bfloat16* gdn_conv_state,
    __nv_bfloat16* ple_conv_state,
    int32_t* ple_tok_hist,
    __nv_bfloat16* idx_pending_k,
    int32_t* suffix_hist_buf,
    int mamba_slot,
    int max_mamba_slots,
    bool ssm_fp32,
    int32_t eos_token_id,
    int suffix_hist_size,
    cudaStream_t s
);

} // namespace magnon::qwen4
