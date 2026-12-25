// Magnon Muse-Glimmer-1.5-30B-NVFP4 + Official DFlash2 + 50L ViT-G/14 Runtime Adapter
// Clean, modular SM89 (Ada 4090 Unlocked) & SM120 (Blackwell RTX PRO 6000) implementation of IModelRuntime:
//   - Target 52L Dense (SM120 W4A4/W4A16; SM89 Tri-Regime W4A16 GEMV + W4A16/W4A8 MMA + L2-Tiled 660 TF FP8-TC)
//   - Official DFlash2 5L Drafter (W=16, Grouped Conv, Non-Causal SWA-2048 GQA-4, CandidateSelector)
//   - Lossless Target W=16 Speculative Verify (Greedy + Leviathan Stochastic) + GPU Rollback Commit
//   - Static-Shape Bucketed CUDA Graph Capture & Replay for BOTH W=1 and W=16 DFlash2!

#include "magnon/runtime/model_runtime.hpp"

#include "magnon/models/muse_glimmer_model.hpp"
#include "magnon/kernels/muse_sm120.hpp"
#include "magnon/kernels/muse_dflash2_sm120.hpp"
#include "magnon/kernels/muse_vision_sm120.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace magnon::runtime {

using namespace magnon::sm120;
using namespace magnon::models;

namespace {

static constexpr int MUSE_ROPE_TABLE_LEN_SM120 = 524288; // 512K table (256 MB) on 96GB SM120
static constexpr int MUSE_ROPE_TABLE_LEN_SM89  = 65536;  // 64K table (32 MB) on 48GB SM89; >64K uses exact FP64 turns -> sincosf
static constexpr int MUSE_MLP_TILE_M_MAX = 4096;   // Max workspace cap; runtime tunable via MAGNON_MLP_TILE_M
static constexpr int MUSE_MAX_PAGES_CAP  = 131072; // Up to 2,097,152 KV tokens
static constexpr int MUSE_MAX_DF_BATCH   = 8;      // Max simultaneous DFlash2 W=16 batch (M=128; runtime tunable via MAGNON_MUSE_MAX_DF_BATCH)

const ir::TensorView& require_tensor(const EngineContext& ctx, const std::string& name) {
    auto it = ctx.tensors.find(name);
    if (it == ctx.tensors.end() || !it->second.valid()) {
        throw std::runtime_error("Muse-Glimmer missing required tensor: " + name);
    }
    return it->second;
}

const ir::TensorView* find_tensor(const EngineContext& ctx, const std::string& name) {
    auto it = ctx.tensors.find(name);
    if (it == ctx.tensors.end() || !it->second.valid()) return nullptr;
    return &it->second;
}

ir::Nvfp4LinearWeight bind_nvfp4(
    const EngineContext& ctx,
    const std::string& prefix,
    int64_t expected_N,
    int64_t expected_K,
    bool optional_input_scale = false
) {
    const auto& tq  = require_tensor(ctx, prefix + ".qdata");
    const auto& ts  = require_tensor(ctx, prefix + ".scale");
    const auto& ts2 = require_tensor(ctx, prefix + ".scale2");

    ir::Nvfp4LinearWeight w{};
    w.qdata         = tq.as<const uint8_t>();
    w.block_scale   = ts.as<const uint8_t>();
    w.weight_scale2 = ts2.as<const float>();
    w.out_features  = expected_N;
    w.in_features   = expected_K;

    MAGNON_CUDA_CHECK(cudaMemcpy(&w.h_weight_scale2, w.weight_scale2, sizeof(float), cudaMemcpyDeviceToHost));

    if (optional_input_scale) {
        if (const auto* tis = find_tensor(ctx, prefix + ".input_scale")) {
            w.input_scale = tis->as<const float>();
            MAGNON_CUDA_CHECK(cudaMemcpy(&w.h_input_scale, w.input_scale, sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    return w;
}

ir::LinearWeight bind_bf16_linear(const EngineContext& ctx, const std::string& name, int64_t N, int64_t K) {
    ir::LinearWeight w{};
    w.raw_bf16     = require_tensor(ctx, name);
    w.out_features = N;
    w.in_features  = K;
    return w;
}

ir::Nvfp4LinearWeight bind_nvfp4_hf(
    const EngineContext& ctx,
    const std::string& prefix,
    int64_t expected_N,
    int64_t expected_K
) {
    const auto& tq  = require_tensor(ctx, prefix + ".weight");
    const auto& ts  = require_tensor(ctx, prefix + ".weight_scale");
    const auto& ts2 = require_tensor(ctx, prefix + ".weight_scale_2");

    ir::Nvfp4LinearWeight w{};
    w.qdata         = tq.as<const uint8_t>();
    w.block_scale   = ts.as<const uint8_t>();
    w.weight_scale2 = ts2.as<const float>();
    w.out_features  = expected_N;
    w.in_features   = expected_K;
    MAGNON_CUDA_CHECK(cudaMemcpy(&w.h_weight_scale2, w.weight_scale2, sizeof(float), cudaMemcpyDeviceToHost));
    return w;
}

ir::Mxfp8LinearWeight bind_mxfp8_hf(
    const EngineContext& ctx,
    const std::string& prefix,
    int64_t expected_N,
    int64_t expected_K
) {
    const auto& tq = require_tensor(ctx, prefix + ".weight");
    const auto& ts = require_tensor(ctx, prefix + ".weight_scale_inv");
    ir::Mxfp8LinearWeight w{};
    w.qdata          = tq.as<const uint8_t>();
    w.scale_inv_e8m0 = ts.as<const uint8_t>();
    if (const auto* tb = find_tensor(ctx, prefix + ".bias")) {
        w.bias_bf16 = tb->ptr;
    }
    w.out_features = expected_N;
    w.in_features  = expected_K;
    return w;
}

struct ScopedCudaBuf {
    void* ptr = nullptr;
    void alloc(size_t bytes) {
        if (ptr) { cudaFree(ptr); ptr = nullptr; }
        if (bytes > 0) MAGNON_CUDA_CHECK(cudaMalloc(&ptr, round_up_p2(static_cast<int64_t>(bytes), 256)));
    }
    template <typename T> T* as() const { return reinterpret_cast<T*>(ptr); }
    ~ScopedCudaBuf() { if (ptr) cudaFree(ptr); }
};

struct DecodeGraphKey {
    int  B;
    int  is_w16;
    int  split_bucket; // 0: <=1024, 1: <=8192, 2: >8192
    bool operator==(const DecodeGraphKey& o) const {
        return B == o.B && is_w16 == o.is_w16 && split_bucket == o.split_bucket;
    }
};

struct DecodeGraphKeyHash {
    size_t operator()(const DecodeGraphKey& k) const {
        return static_cast<size_t>((k.B << 4) ^ (k.is_w16 << 2) ^ k.split_bucket);
    }
};

struct CapturedDecodeGraph {
    bool            warmed = false;
    cudaGraph_t     graph  = nullptr;
    cudaGraphExec_t exec   = nullptr;
};

class MuseGlimmerRuntimeAdapter final : public IModelRuntime {
public:
    ~MuseGlimmerRuntimeAdapter() override { free_all(); }

    MagnonModelArch arch() const override { return MAGNON_ARCH_MUSE_GLIMMER_30B; }
    const char* name() const override { return "Muse-Glimmer-1.5-30B-NVFP4"; }

    MagnonModelSpec model_spec() const override {
        MagnonModelSpec s{};
        s.model_arch          = MAGNON_ARCH_MUSE_GLIMMER_30B;
        s.vocab_size          = MUSE_VOCAB;
        s.hidden_size         = MUSE_HIDDEN;
        s.kv_page_size        = MUSE_PAGE_SIZE;
        s.max_spec_tokens     = 16;
        s.has_recurrent_state = 1; // SWA-2048 + DFlash2 slot checkpointing
        s.vision_hidden_size  = MUSE_HIDDEN;
        s.swa_window_size     = MUSE_SWA_WINDOW;
        return s;
    }

    MagnonStatus finalize_load(EngineContext& ctx) override {
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaDeviceProp prop{};
            MAGNON_CUDA_CHECK(cudaGetDeviceProperties(&prop, ctx.cfg.device_id));
            sm_major_  = prop.major;
            sm_minor_  = prop.minor;
            is_sm120_  = (prop.major >= 12);
            num_sms_   = prop.multiProcessorCount;
            total_vram_bytes_ = prop.totalGlobalMem;
            rope_table_len_ = is_sm120_ ? MUSE_ROPE_TABLE_LEN_SM120 : MUSE_ROPE_TABLE_LEN_SM89;

            for (int i = 0; i < hal::StreamPool::NUM_COPY_STREAMS; ++i) {
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(ctx.streams.h2d_copy[i]));
            }
            cudaStream_t s = ctx.streams.compute_main;

            // 1. Bind Target 52L weights
            weights_.embed_tokens = bind_nvfp4(ctx, "embed_tokens", MUSE_VOCAB, MUSE_HIDDEN);
            weights_.final_norm_w = require_tensor(ctx, "final_norm.weight").as<const __nv_bfloat16>();
            weights_.lm_head      = bind_nvfp4(ctx, "lm_head", MUSE_VOCAB, MUSE_HIDDEN);

            int g_idx = 0, swa_idx = 0;
            for (int l = 0; l < MUSE_NUM_LAYERS; ++l) {
                auto& lw = weights_.layers[l];
                lw.is_global = ((l % 4) == 3);
                if (lw.is_global) lw.global_idx = g_idx++;
                else              lw.swa_idx    = swa_idx++;

                std::string p = "L" + std::to_string(l);
                lw.in_ln_w        = require_tensor(ctx, p + ".in_ln.weight").as<const __nv_bfloat16>();
                lw.post_attn_ln_w = require_tensor(ctx, p + ".post_attn_ln.weight").as<const __nv_bfloat16>();
                lw.pre_ffn_ln_w   = require_tensor(ctx, p + ".pre_ffn_ln.weight").as<const __nv_bfloat16>();
                lw.post_ffn_ln_w  = require_tensor(ctx, p + ".post_ffn_ln.weight").as<const __nv_bfloat16>();

                lw.attn_qkvg = bind_nvfp4(ctx, p + ".attn.qkvg", MUSE_QKVG_OUT, MUSE_HIDDEN);
                lw.attn_o    = bind_nvfp4(ctx, p + ".attn.o",    MUSE_HIDDEN,   4096);
                lw.mlp_gu    = bind_nvfp4(ctx, p + ".mlp.gu",    2 * MUSE_INTERMEDIATE, MUSE_HIDDEN, true);
                lw.mlp_down  = bind_nvfp4(ctx, p + ".mlp.down",  MUSE_HIDDEN,   MUSE_INTERMEDIATE, true);
            }

            // 2. Bind Official DFlash2 Assistant weights (if loaded and enabled)
            if (ctx.cfg.enable_dflash2 != 0 && find_tensor(ctx, "draft.fc.qdata") != nullptr) {
                draft_w_.fc              = bind_nvfp4(ctx, "draft.fc", MUSE_HIDDEN, MUSE_DF_AUX_DIM);
                draft_w_.hidden_norm_w   = require_tensor(ctx, "draft.hidden_norm.weight").as<const __nv_bfloat16>();
                draft_w_.norm_w          = require_tensor(ctx, "draft.norm.weight").as<const __nv_bfloat16>();
                draft_w_.sel_hidden_proj = bind_bf16_linear(ctx, "draft.sel.hidden_proj.weight", MUSE_DF_SEL_RANK, MUSE_HIDDEN);
                draft_w_.sel_pred_cb     = require_tensor(ctx, "draft.sel.pred_codebook").as<const __nv_bfloat16>();
                draft_w_.sel_succ_cb     = require_tensor(ctx, "draft.sel.succ_codebook").as<const __nv_bfloat16>();

                for (int l = 0; l < MUSE_DF_NUM_LAYERS; ++l) {
                    auto& dl = draft_w_.layers[l];
                    std::string p = "draft.L" + std::to_string(l);
                    dl.in_ln_w        = require_tensor(ctx, p + ".in_ln.weight").as<const __nv_bfloat16>();
                    dl.post_ln_w      = require_tensor(ctx, p + ".post_ln.weight").as<const __nv_bfloat16>();
                    dl.q_norm_w       = require_tensor(ctx, p + ".attn.q_norm.weight").as<const __nv_bfloat16>();
                    dl.k_norm_w       = require_tensor(ctx, p + ".attn.k_norm.weight").as<const __nv_bfloat16>();
                    dl.attn_conv_base = require_tensor(ctx, p + ".attn_conv.base_kernel").as<const __nv_bfloat16>();
                    dl.mlp_conv_base  = require_tensor(ctx, p + ".mlp_conv.base_kernel").as<const __nv_bfloat16>();
                    dl.attn_conv_proj = bind_bf16_linear(ctx, p + ".attn_conv.kernel_proj.weight", MUSE_DF_CONV_OUT, MUSE_HIDDEN);
                    dl.mlp_conv_proj  = bind_bf16_linear(ctx, p + ".mlp_conv.kernel_proj.weight",  MUSE_DF_CONV_OUT, MUSE_HIDDEN);

                    dl.attn_qkv = bind_nvfp4(ctx, p + ".attn.qkv", 6144, MUSE_HIDDEN);
                    // Zero-copy slice of rows [4096..6144) for Context KV projection!
                    dl.attn_kv                 = dl.attn_qkv;
                    dl.attn_kv.qdata           = dl.attn_qkv.qdata       + 4096LL * (MUSE_HIDDEN / 2);
                    dl.attn_kv.block_scale     = dl.attn_qkv.block_scale + 4096LL * (MUSE_HIDDEN / 16);
                    dl.attn_kv.out_features    = 2048;

                    dl.attn_o   = bind_nvfp4(ctx, p + ".attn.o",   MUSE_HIDDEN, 4096);
                    dl.mlp_gu   = bind_nvfp4(ctx, p + ".mlp.gu",   2 * MUSE_INTERMEDIATE, MUSE_HIDDEN);
                    dl.mlp_down = bind_nvfp4(ctx, p + ".mlp.down", MUSE_HIDDEN, MUSE_INTERMEDIATE);
                }
                draft_w_.loaded = true;
            }

            // 2b. Bind 50L ViT-G/14 Vision Tower + Adapter + Projection (if loaded and enabled)
            if (ctx.cfg.enable_vision != 0 &&
                find_tensor(ctx, "vision_tower.patch_embedder.patch_embedding.weight") != nullptr) {
                vis_w_.patch_embed = bind_bf16_linear(ctx, "vision_tower.patch_embedder.patch_embedding.weight", MUSE_VIS_HIDDEN, MUSE_VIS_PATCH_DIM);
                vis_w_.pos_table   = require_tensor(ctx, "vision_tower.patch_embedder.position_embedding_table.weight").as<const __nv_bfloat16>();
                vis_w_.ln_pre_w    = require_tensor(ctx, "vision_tower.ln_pre.weight").as<const __nv_bfloat16>();
                vis_w_.ln_pre_b    = require_tensor(ctx, "vision_tower.ln_pre.bias").as<const __nv_bfloat16>();
                vis_w_.ln_post_w   = require_tensor(ctx, "vision_tower.ln_post.weight").as<const __nv_bfloat16>();
                vis_w_.ln_post_b   = require_tensor(ctx, "vision_tower.ln_post.bias").as<const __nv_bfloat16>();
                vis_w_.adapter_fc1 = bind_bf16_linear(ctx, "vision_adapter.fc1.weight", MUSE_VIS_ADAPTER_H, MUSE_VIS_HIDDEN * 4);
                vis_w_.adapter_fc2 = bind_bf16_linear(ctx, "vision_adapter.fc2.weight", MUSE_VIS_ADAPTER_H, MUSE_VIS_ADAPTER_H);
                vis_w_.vision_proj = bind_bf16_linear(ctx, "vision_projection.weight",  MUSE_HIDDEN, MUSE_VIS_ADAPTER_H);

                for (int l = 0; l < MUSE_VIS_LAYERS; ++l) {
                    auto& vl = vis_w_.layers[l];
                    vl.is_full_attn = ((l < 48 && (l % 4) == 3) || l == 49);
                    std::string p = "vision_tower.layers." + std::to_string(l);
                    vl.norm1_w   = require_tensor(ctx, p + ".norm1.weight").as<const __nv_bfloat16>();
                    vl.norm1_b   = require_tensor(ctx, p + ".norm1.bias").as<const __nv_bfloat16>();
                    vl.norm2_w   = require_tensor(ctx, p + ".norm2.weight").as<const __nv_bfloat16>();
                    vl.norm2_b   = require_tensor(ctx, p + ".norm2.bias").as<const __nv_bfloat16>();
                    vl.q_proj    = bind_mxfp8_hf(ctx, p + ".attn.q_proj", MUSE_VIS_HIDDEN, MUSE_VIS_HIDDEN);
                    vl.k_proj    = bind_mxfp8_hf(ctx, p + ".attn.k_proj", MUSE_VIS_HIDDEN, MUSE_VIS_HIDDEN);
                    vl.v_proj    = bind_mxfp8_hf(ctx, p + ".attn.v_proj", MUSE_VIS_HIDDEN, MUSE_VIS_HIDDEN);
                    vl.o_proj    = bind_mxfp8_hf(ctx, p + ".attn.proj",   MUSE_VIS_HIDDEN, MUSE_VIS_HIDDEN);
                    vl.mlp_fc1   = bind_nvfp4_hf(ctx, p + ".mlp.fc1",     MUSE_VIS_INTER,  MUSE_VIS_HIDDEN);
                    vl.mlp_fc1_b = require_tensor(ctx, p + ".mlp.fc1.bias").as<const __nv_bfloat16>();
                    vl.mlp_fc2   = bind_mxfp8_hf(ctx, p + ".mlp.fc2",     MUSE_VIS_HIDDEN, MUSE_VIS_INTER);
                }
                // Pre-swizzle 128x4 MXFP8 scales once at load time ONLY on SM120+ (native MXFP8 TC)
                if (is_sm120_) {
                    const size_t qkvo_sf_b = mxfp8_swizzled_sf_bytes(MUSE_VIS_HIDDEN, MUSE_VIS_HIDDEN);
                    const size_t fc2_sf_b  = mxfp8_swizzled_sf_bytes(MUSE_VIS_HIDDEN, MUSE_VIS_INTER);
                    vis_w_.swizzled_sf_bytes = static_cast<size_t>(MUSE_VIS_LAYERS) * (4 * qkvo_sf_b + fc2_sf_b);
                    MAGNON_CUDA_CHECK(cudaMalloc(&vis_w_.swizzled_sf_arena, vis_w_.swizzled_sf_bytes));
                    size_t vsf_off = 0;
                    for (int l = 0; l < MUSE_VIS_LAYERS; ++l) {
                        auto& vl = vis_w_.layers[l];
                        auto swiz_one = [&](ir::Mxfp8LinearWeight& mw, size_t sz) {
                            uint8_t* dst = vis_w_.swizzled_sf_arena + vsf_off;
                            vsf_off += sz;
                            swizzle_mxfp8_scales_sm120(mw.scale_inv_e8m0, dst, mw.out_features, mw.in_features, s);
                            mw.sf_swizzled = dst;
                        };
                        swiz_one(vl.q_proj,  qkvo_sf_b);
                        swiz_one(vl.k_proj,  qkvo_sf_b);
                        swiz_one(vl.v_proj,  qkvo_sf_b);
                        swiz_one(vl.o_proj,  qkvo_sf_b);
                        swiz_one(vl.mlp_fc2, fc2_sf_b);
                    }
                }
                vis_w_.loaded = true;
            }

            // 3. Pre-swizzle 128x4 NVFP4 block scales ONLY on SM120+ (saves 1.29 GB VRAM on SM89!)
            if (is_sm120_) {
                const size_t gu_sf_bytes   = nvfp4_swizzled_sf_bytes(2 * MUSE_INTERMEDIATE, MUSE_HIDDEN);
                const size_t down_sf_bytes = nvfp4_swizzled_sf_bytes(MUSE_HIDDEN, MUSE_INTERMEDIATE);
                weights_.swizzled_sf_bytes = static_cast<size_t>(MUSE_NUM_LAYERS) * (gu_sf_bytes + down_sf_bytes);
                MAGNON_CUDA_CHECK(cudaMalloc(&weights_.swizzled_sf_arena, weights_.swizzled_sf_bytes));
                size_t sf_off = 0;
                for (int l = 0; l < MUSE_NUM_LAYERS; ++l) {
                    auto& lw = weights_.layers[l];
                    uint8_t* gu_dst = weights_.swizzled_sf_arena + sf_off;
                    sf_off += gu_sf_bytes;
                    swizzle_nvfp4_scales_sm120(lw.mlp_gu.block_scale, gu_dst, 2 * MUSE_INTERMEDIATE, MUSE_HIDDEN, s);
                    lw.mlp_gu.sf_swizzled = gu_dst;

                    uint8_t* dn_dst = weights_.swizzled_sf_arena + sf_off;
                    sf_off += down_sf_bytes;
                    swizzle_nvfp4_scales_sm120(lw.mlp_down.block_scale, dn_dst, MUSE_HIDDEN, MUSE_INTERMEDIATE, s);
                    lw.mlp_down.sf_swizzled = dn_dst;
                }
            }

            mlp_act_quant_ = ctx.cfg.mlp_act_quant;
            if (!is_sm120_) {
                // On SM89 (Ada), route MLP through Tri-Regime W4A16/W4A8/FP8-TC engine (higher accuracy & 660 TF!)
                mlp_act_quant_ = MAGNON_MLP_ACT_BF16;
            } else if (mlp_act_quant_ == MAGNON_MLP_ACT_AUTO) {
                mlp_act_quant_ = MAGNON_MLP_ACT_DYNAMIC;
            }

            // 4. Precompute NEOX RoPE FP32 cos/sin table
            const size_t rope_bytes = static_cast<size_t>(rope_table_len_) * 64 * sizeof(float);
            MAGNON_CUDA_CHECK(cudaMalloc(&d_rope_cos_, rope_bytes));
            MAGNON_CUDA_CHECK(cudaMalloc(&d_rope_sin_, rope_bytes));
            build_neox_rope_table_sm120(d_rope_cos_, d_rope_sin_, rope_table_len_, MUSE_HEAD_DIM, MUSE_ROPE_THETA, s);

            // 5. Allocate compact Activation & Scratch workspace
            max_reqs_ = std::max(ctx.cfg.max_running_requests, 1);
            total_req_slots_ = max_reqs_ + 2;
            max_chunk_tokens_ = std::max(4096, std::min(ctx.cfg.chunked_prefill_size > 0 ? ctx.cfg.chunked_prefill_size : 4096, 8192));
            max_pages_per_req_ = (std::min(ctx.cfg.max_context_len > 0 ? ctx.cfg.max_context_len : 1048576, 1048576) + MUSE_PAGE_SIZE - 1) / MUSE_PAGE_SIZE + 8;
            enable_cuda_graph_ = (ctx.cfg.enable_cuda_graph != 0);

            allocate_workspace(ctx);

            // 6. Allocate SWA-2048 Ring KV Pool (39 local layers)
            kv_dtype_ = ctx.cfg.kv_dtype;
            swa_pool_.is_fp8 = (kv_dtype_ == MAGNON_KV_NVFP4_SWA_FP8 || kv_dtype_ == MAGNON_KV_FP8_E4M3);
            const int default_slot_cap = (total_vram_bytes_ < (64ULL << 30)) ? 64 : 160;
            swa_pool_.max_slots = std::max(ctx.cfg.max_mamba_cache_size, std::max(max_reqs_ + 4, 32));
            if (swa_pool_.max_slots > default_slot_cap) {
                swa_pool_.max_slots = (ctx.cfg.max_mamba_cache_size > 0 && total_vram_bytes_ >= (64ULL << 30))
                    ? std::min(swa_pool_.max_slots, 160)
                    : std::min(swa_pool_.max_slots, (total_vram_bytes_ < (64ULL << 30)) ? 96 : 160);
            }
            const size_t swa_elem_bytes = swa_pool_.is_fp8 ? 1ULL : 2ULL;
            swa_pool_.slot_layer_bytes = static_cast<size_t>(MUSE_NUM_KV_HEADS) * MUSE_SWA_WINDOW * MUSE_HEAD_DIM * swa_elem_bytes;
            const size_t swa_per_layer_kv = static_cast<size_t>(swa_pool_.max_slots) * swa_pool_.slot_layer_bytes;
            swa_pool_.total_bytes = static_cast<size_t>(MUSE_NUM_SWA) * 2 * swa_per_layer_kv;
            MAGNON_CUDA_CHECK(cudaMalloc(&swa_pool_.arena_ptr, swa_pool_.total_bytes));
            MAGNON_CUDA_CHECK(cudaMemsetAsync(swa_pool_.arena_ptr, 0, swa_pool_.total_bytes, s));
            uint8_t* swa_cur = reinterpret_cast<uint8_t*>(swa_pool_.arena_ptr);
            for (int i = 0; i < MUSE_NUM_SWA; ++i) {
                swa_pool_.k_ring[i] = swa_cur; swa_cur += swa_per_layer_kv;
                swa_pool_.v_ring[i] = swa_cur; swa_cur += swa_per_layer_kv;
            }
            MAGNON_CUDA_CHECK(cudaMalloc(&swa_pool_.d_k_rings, MUSE_NUM_SWA * sizeof(void*)));
            MAGNON_CUDA_CHECK(cudaMalloc(&swa_pool_.d_v_rings, MUSE_NUM_SWA * sizeof(void*)));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(swa_pool_.d_k_rings, swa_pool_.k_ring, MUSE_NUM_SWA * sizeof(void*), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(swa_pool_.d_v_rings, swa_pool_.v_ring, MUSE_NUM_SWA * sizeof(void*), cudaMemcpyHostToDevice, s));

            // 7. Allocate DFlash2 5L SWA-2048 BF16 Ring KV Pool (if DFlash2 loaded!)
            if (draft_w_.loaded) {
                draft_pool_.max_slots = swa_pool_.max_slots;
                draft_pool_.slot_layer_bytes = static_cast<size_t>(MUSE_DF_KV_HEADS) * MUSE_SWA_WINDOW * MUSE_DF_HEAD_DIM * 2ULL;
                size_t per_l = static_cast<size_t>(draft_pool_.max_slots) * draft_pool_.slot_layer_bytes;
                draft_pool_.total_bytes = static_cast<size_t>(MUSE_DF_NUM_LAYERS) * 2 * per_l;
                MAGNON_CUDA_CHECK(cudaMalloc(&draft_pool_.arena_ptr, draft_pool_.total_bytes));
                MAGNON_CUDA_CHECK(cudaMemsetAsync(draft_pool_.arena_ptr, 0, draft_pool_.total_bytes, s));
                uint8_t* dc = reinterpret_cast<uint8_t*>(draft_pool_.arena_ptr);
                for (int i = 0; i < MUSE_DF_NUM_LAYERS; ++i) {
                    draft_pool_.k_ring[i] = reinterpret_cast<__nv_bfloat16*>(dc); dc += per_l;
                    draft_pool_.v_ring[i] = reinterpret_cast<__nv_bfloat16*>(dc); dc += per_l;
                }
            }

            // 8. Allocate Global Paged KV Pool (13 global layers, PAGE_SIZE=16)
            size_t free_b = 0, total_b = 0;
            MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            const size_t safety_margin = (total_vram_bytes_ < (64ULL << 30))
                ? (1ULL * 1024 * 1024 * 1024)
                : (2ULL * 1024 * 1024 * 1024);
            size_t kv_budget = (free_b > safety_margin) ? (free_b - safety_margin) : (free_b / 2);
            if (ctx.cfg.mem_fraction_static > 0.1f && ctx.cfg.mem_fraction_static < 0.99f) {
                size_t frac_budget = static_cast<size_t>(double(total_b) * ctx.cfg.mem_fraction_static);
                size_t used_now = total_b - free_b;
                size_t capped = (frac_budget > used_now) ? (frac_budget - used_now) : (free_b / 2);
                kv_budget = std::min(kv_budget, capped);
            }

            global_pool_.kv_dtype = kv_dtype_;
            const size_t bytes_per_page_per_layer = global_pool_.is_bf16()
                ? (2ULL * MUSE_NUM_KV_HEADS * MUSE_PAGE_SIZE * MUSE_HEAD_DIM * 2ULL)
                : (2ULL * MUSE_NUM_KV_HEADS * MUSE_PAGE_SIZE * (64ULL + 8ULL));
            const size_t bytes_per_page_all = bytes_per_page_per_layer * MUSE_NUM_GLOBAL;

            int max_pages = static_cast<int>(std::min<size_t>(kv_budget / bytes_per_page_all, MUSE_MAX_PAGES_CAP));
            if (const char* cap_env = std::getenv("MAGNON_MAX_KV_TOKENS"); cap_env && std::atoll(cap_env) >= 4096) {
                int env_pages = static_cast<int>((std::atoll(cap_env) + MUSE_PAGE_SIZE - 1) / MUSE_PAGE_SIZE);
                max_pages = std::min(max_pages, std::max(env_pages, 256));
            }
            if (max_pages < 256) {
                throw std::runtime_error("Insufficient GPU VRAM for Muse-Glimmer Global KV cache");
            }
            global_pool_.max_pages          = max_pages;
            global_pool_.bytes_per_page_all = bytes_per_page_all;
            global_pool_.total_bytes        = static_cast<size_t>(max_pages) * bytes_per_page_all;
            MAGNON_CUDA_CHECK(cudaMalloc(&global_pool_.arena_ptr, global_pool_.total_bytes));

            uint8_t* g_cur = reinterpret_cast<uint8_t*>(global_pool_.arena_ptr);
            if (global_pool_.is_bf16()) {
                size_t per_kv = static_cast<size_t>(max_pages) * MUSE_NUM_KV_HEADS * MUSE_PAGE_SIZE * MUSE_HEAD_DIM * 2ULL;
                for (int i = 0; i < MUSE_NUM_GLOBAL; ++i) {
                    global_pool_.k_bf16[i] = reinterpret_cast<__nv_bfloat16*>(g_cur); g_cur += per_kv;
                    global_pool_.v_bf16[i] = reinterpret_cast<__nv_bfloat16*>(g_cur); g_cur += per_kv;
                }
                MAGNON_CUDA_CHECK(cudaMalloc(&global_pool_.d_k_bf16, MUSE_NUM_GLOBAL * sizeof(__nv_bfloat16*)));
                MAGNON_CUDA_CHECK(cudaMalloc(&global_pool_.d_v_bf16, MUSE_NUM_GLOBAL * sizeof(__nv_bfloat16*)));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(global_pool_.d_k_bf16, global_pool_.k_bf16, MUSE_NUM_GLOBAL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(global_pool_.d_v_bf16, global_pool_.v_bf16, MUSE_NUM_GLOBAL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, s));
            } else {
                size_t per_q  = static_cast<size_t>(max_pages) * MUSE_NUM_KV_HEADS * MUSE_PAGE_SIZE * 64ULL;
                size_t per_sf = static_cast<size_t>(max_pages) * MUSE_NUM_KV_HEADS * MUSE_PAGE_SIZE * 8ULL;
                for (int i = 0; i < MUSE_NUM_GLOBAL; ++i) {
                    global_pool_.k_fp4[i] = g_cur; g_cur += per_q;
                    global_pool_.k_sf[i]  = g_cur; g_cur += per_sf;
                    global_pool_.v_fp4[i] = g_cur; g_cur += per_q;
                    global_pool_.v_sf[i]  = g_cur; g_cur += per_sf;
                }
                MAGNON_CUDA_CHECK(cudaMalloc(&global_pool_.d_k_fp4, MUSE_NUM_GLOBAL * sizeof(uint8_t*)));
                MAGNON_CUDA_CHECK(cudaMalloc(&global_pool_.d_k_sf,  MUSE_NUM_GLOBAL * sizeof(uint8_t*)));
                MAGNON_CUDA_CHECK(cudaMalloc(&global_pool_.d_v_fp4, MUSE_NUM_GLOBAL * sizeof(uint8_t*)));
                MAGNON_CUDA_CHECK(cudaMalloc(&global_pool_.d_v_sf,  MUSE_NUM_GLOBAL * sizeof(uint8_t*)));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(global_pool_.d_k_fp4, global_pool_.k_fp4, MUSE_NUM_GLOBAL * sizeof(uint8_t*), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(global_pool_.d_k_sf,  global_pool_.k_sf,  MUSE_NUM_GLOBAL * sizeof(uint8_t*), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(global_pool_.d_v_fp4, global_pool_.v_fp4, MUSE_NUM_GLOBAL * sizeof(uint8_t*), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(global_pool_.d_v_sf,  global_pool_.v_sf,  MUSE_NUM_GLOBAL * sizeof(uint8_t*), cudaMemcpyHostToDevice, s));
            }

            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            MAGNON_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

            auto t_end = std::chrono::steady_clock::now();
            ctx.stats.weight_load_ms = std::chrono::duration<double, std::milli>(t_end - ctx.load_start).count();
            ctx.stats.gpu_weights_bytes = ctx.gpu_target_arena.capacity()
                                        + ctx.gpu_draft_arena.capacity()
                                        + ctx.gpu_vision_arena.capacity()
                                        + weights_.swizzled_sf_bytes
                                        + vis_w_.swizzled_sf_bytes;
            ctx.stats.gpu_kv_bytes    = global_pool_.total_bytes;
            ctx.stats.gpu_state_bytes = swa_pool_.total_bytes + draft_pool_.total_bytes + ws_total_bytes_;
            ctx.stats.gpu_free_bytes  = free_b;
            ctx.stats.max_kv_tokens   = static_cast<int64_t>(global_pool_.max_pages) * MUSE_PAGE_SIZE;
            ctx.stats.max_draft_kv_tokens = MUSE_SWA_WINDOW;
            ctx.loaded = true;

            const char* kv_str = (kv_dtype_ == MAGNON_KV_BF16) ? "BF16_ALL"
                               : (kv_dtype_ == MAGNON_KV_NVFP4_SWA_FP8) ? "NVFP4_GLOBAL+FP8_SWA"
                               : "NVFP4_GLOBAL+BF16_SWA";
            const char* mlp_str = !is_sm120_ ? "SM89_W4A16_FP8TC"
                                : (mlp_act_quant_ == MAGNON_MLP_ACT_BF16) ? "W4A16_REF"
                                : (mlp_act_quant_ == MAGNON_MLP_ACT_STATIC) ? "W4A4_STATIC"
                                : "W4A4_DYNAMIC";
            std::fprintf(
                stderr,
                "[Magnon Muse-Glimmer SM%d%d] Loaded in %.1f ms | Weights=%.2f GB | GlobalKV=%.2f GB (%lld tok) | "
                "SWA=%.2f GB | DraftKV=%.2f GB (DFlash2=%s) | Vision=%s | KV=%s | MLP=%s | Graph=%d | Free=%.2f GB\n",
                sm_major_, sm_minor_,
                ctx.stats.weight_load_ms,
                ctx.stats.gpu_weights_bytes / 1e9,
                global_pool_.total_bytes / 1e9,
                (long long)ctx.stats.max_kv_tokens,
                swa_pool_.total_bytes / 1e9,
                draft_pool_.total_bytes / 1e9,
                draft_w_.loaded ? "ON(W=16)" : "OFF",
                vis_w_.loaded ? "ON(50L-ViT)" : "OFF",
                kv_str, mlp_str, enable_cuda_graph_ ? 1 : 0,
                free_b / 1e9
            );
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] finalize_load failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    MagnonStatus warmup_graphs(EngineContext& ctx) override {
        if (!enable_cuda_graph_) return MAGNON_OK;
        // Pre-warm B=1 W=16 (if DFlash2) and B=1 W=1 graphs on dedicated dummy slot so first live request hits 0 cold capture stall!
        try {
            auto t0 = std::chrono::steady_clock::now();
            const int dummy_rslot = max_reqs_ + 1;
            const int dummy_sslot = swa_pool_.max_slots - 1;
            int32_t dummy_pages[4] = {0, 1, 2, 3};
            MagnonDecodeReq req{};
            req.req_slot         = dummy_rslot;
            req.mamba_slot       = dummy_sslot;
            req.seq_len          = 16;
            req.last_token_id    = 1;
            req.kv_page_indices  = dummy_pages;
            req.kv_page_capacity = 4;
            req.sampling         = {0.0f, 1.0f, -1, 0, 0, 0, 0};

            MagnonStepResult res{};
            auto saved_stats = ctx.stats;
            // Warm + Capture (2 calls: 1st warms cuBLASLt caches, 2nd captures CUDA Graph!)
            decode_step(ctx, &req, 1, &res);
            decode_step(ctx, &req, 1, &res);
            ctx.stats = saved_stats;
            ctx.stats.graph_capture_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return MAGNON_OK;
        } catch (...) {
            return MAGNON_OK;
        }
    }

    MagnonStatus encode_vision(
        EngineContext& ctx,
        const uint16_t* host_patches_bf16,
        int32_t num_patches,
        int32_t grid_t,
        int32_t grid_h,
        int32_t grid_w,
        uint16_t* out_embeds_bf16,
        int32_t* out_num_tokens
    ) override {
        if (!vis_w_.loaded) return MAGNON_ERR_UNSUPPORTED;
        if (!host_patches_bf16 || !out_embeds_bf16 || !out_num_tokens ||
            num_patches <= 0 || grid_t <= 0 || grid_h <= 0 || grid_w <= 0 ||
            (grid_h % MUSE_VIS_MERGE) != 0 || (grid_w % MUSE_VIS_MERGE) != 0 ||
            num_patches != grid_t * grid_h * grid_w) {
            return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const int N = num_patches;
            const int G = grid_h * grid_w;
            const int M_out = N / 4;

            // ---- 1. Build exact host vision layouts matching official MuseGlimmerVisionEncoder ----
            // (a) Bilinear PosEmb layout (NOTE: grid_h & grid_w intentionally swapped to match meshgrid xy!)
            std::vector<int32_t> h_pos_idx4(static_cast<size_t>(4) * N);
            std::vector<float>   h_pos_w4(static_cast<size_t>(4) * N);
            {
                const int gh = grid_w;
                const int gw = grid_h;
                std::vector<int>   hf(gh), hc(gh), wf(gw), wc(gw);
                std::vector<float> hfrac(gh), wfrac(gw);
                std::vector<uint8_t> hfv(gh), hcv(gh), wfv(gw), wcv(gw);
                const float hs = float(MUSE_VIS_POS_H) / float(gh);
                const float ws = float(MUSE_VIS_POS_W) / float(gw);
                for (int r = 0; r < gh; ++r) {
                    float v = (float(r) + 0.5f) * hs - 0.5f;
                    int fl = static_cast<int>(std::floor(v));
                    int cl = fl + 1;
                    hfrac[r] = v - float(fl);
                    hfv[r] = (fl >= 0 && fl < MUSE_VIS_POS_H) ? 1 : 0;
                    hcv[r] = (cl >= 0 && cl < MUSE_VIS_POS_H) ? 1 : 0;
                    hf[r] = std::clamp(fl, 0, MUSE_VIS_POS_H - 1);
                    hc[r] = std::clamp(cl, 0, MUSE_VIS_POS_H - 1);
                }
                for (int c = 0; c < gw; ++c) {
                    float v = (float(c) + 0.5f) * ws - 0.5f;
                    int fl = static_cast<int>(std::floor(v));
                    int cl = fl + 1;
                    wfrac[c] = v - float(fl);
                    wfv[c] = (fl >= 0 && fl < MUSE_VIS_POS_W) ? 1 : 0;
                    wcv[c] = (cl >= 0 && cl < MUSE_VIS_POS_W) ? 1 : 0;
                    wf[c] = std::clamp(fl, 0, MUSE_VIS_POS_W - 1);
                    wc[c] = std::clamp(cl, 0, MUSE_VIS_POS_W - 1);
                }
                for (int g = 0; g < grid_t; ++g) {
                    int off = g * G;
                    for (int r = 0; r < gh; ++r) {
                        for (int c = 0; c < gw; ++c) {
                            int t = off + r * gw + c;
                            h_pos_idx4[0 * N + t] = hf[r] * MUSE_VIS_POS_W + wf[c];
                            h_pos_idx4[1 * N + t] = hf[r] * MUSE_VIS_POS_W + wc[c];
                            h_pos_idx4[2 * N + t] = hc[r] * MUSE_VIS_POS_W + wf[c];
                            h_pos_idx4[3 * N + t] = hc[r] * MUSE_VIS_POS_W + wc[c];
                            h_pos_w4[0 * N + t] = (1.0f - hfrac[r]) * (1.0f - wfrac[c]) * float(hfv[r] & wfv[c]);
                            h_pos_w4[1 * N + t] = (1.0f - hfrac[r]) * wfrac[c]          * float(hfv[r] & wcv[c]);
                            h_pos_w4[2 * N + t] = hfrac[r]          * (1.0f - wfrac[c]) * float(hcv[r] & wfv[c]);
                            h_pos_w4[3 * N + t] = hfrac[r]          * wfrac[c]          * float(hcv[r] & wcv[c]);
                        }
                    }
                }
            }

            // (b) 32x32 Window Permutation, Inverse Permutation, Sparse & Full cu_seqlens
            std::vector<int32_t> h_win_order;
            h_win_order.reserve(N);
            std::vector<int32_t> h_sparse_cu;
            h_sparse_cu.push_back(0);
            std::vector<int32_t> h_sparse_seg;
            h_sparse_seg.reserve(N);
            std::vector<int32_t> h_full_cu(grid_t + 1, 0);
            std::vector<int32_t> h_full_seg(N, 0);

            const int bh = MUSE_VIS_POS_H, bw = MUSE_VIS_POS_W;
            const int nbh = (grid_h + bh - 1) / bh;
            const int nbw = (grid_w + bw - 1) / bw;
            for (int g = 0; g < grid_t; ++g) {
                int off = g * G;
                h_full_cu[g + 1] = (g + 1) * G;
                for (int i = 0; i < G; ++i) h_full_seg[off + i] = g;
                for (int br = 0; br < nbh; ++br) {
                    for (int bc = 0; bc < nbw; ++bc) {
                        int seg_id = static_cast<int>(h_sparse_cu.size()) - 1;
                        int cnt = 0;
                        for (int lr = 0; lr < bh; ++lr) {
                            int r = br * bh + lr;
                            if (r >= grid_h) break;
                            for (int lc = 0; lc < bw; ++lc) {
                                int c = bc * bw + lc;
                                if (c >= grid_w) break;
                                h_win_order.push_back(off + r * grid_w + c);
                                h_sparse_seg.push_back(seg_id);
                                ++cnt;
                            }
                        }
                        if (cnt > 0) h_sparse_cu.push_back(h_sparse_cu.back() + cnt);
                    }
                }
            }
            std::vector<int32_t> h_inv_perm(N);
            for (int i = 0; i < N; ++i) h_inv_perm[h_win_order[i]] = i;

            // (c) Pixel-Shuffle order [N]
            std::vector<int32_t> h_shuffle(N);
            {
                const int mh = grid_h / 2, mw = grid_w / 2;
                int p = 0;
                for (int g = 0; g < grid_t; ++g) {
                    int off = g * G;
                    for (int r0 = 0; r0 < mh; ++r0) {
                        for (int c0 = 0; c0 < mw; ++c0) {
                            for (int dr = 0; dr < 2; ++dr) {
                                for (int dc = 0; dc < 2; ++dc) {
                                    h_shuffle[p++] = off + (r0 * 2 + dr) * grid_w + (c0 * 2 + dc);
                                }
                            }
                        }
                    }
                }
            }

            // (d) 2D NEOX RoPE cos/sin [N, 48] (pre-permuted by window_order!)
            std::vector<float> h_vcos(static_cast<size_t>(N) * 48);
            std::vector<float> h_vsin(static_cast<size_t>(N) * 48);
            {
                float inv_freq[24];
                for (int j = 0; j < 24; ++j) {
                    inv_freq[j] = 1.0f / std::pow(10000.0f, float(2 * j) / 48.0f);
                }
                for (int dst_t = 0; dst_t < N; ++dst_t) {
                    int src_t = h_win_order[dst_t];
                    int local = src_t % G;
                    float row = float(local / grid_w + 1);
                    float col = float(local % grid_w + 1);
                    for (int j = 0; j < 24; ++j) {
                        float fw = col * inv_freq[j];
                        float fh = row * inv_freq[j];
                        h_vcos[static_cast<size_t>(dst_t) * 48 + j]      = std::cos(fw);
                        h_vsin[static_cast<size_t>(dst_t) * 48 + j]      = std::sin(fw);
                        h_vcos[static_cast<size_t>(dst_t) * 48 + 24 + j] = std::cos(fh);
                        h_vsin[static_cast<size_t>(dst_t) * 48 + 24 + j] = std::sin(fh);
                    }
                }
            }

            // ---- 2. Carve all Vision scratch buffers from a single reusable GPU slab (0 per-image cudaMalloc!) ----
            const int vis_mlp_tile = std::min(N, 4096);
            auto align256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };
            const size_t sz_patches  = align256(static_cast<size_t>(N) * MUSE_VIS_PATCH_DIM * 2);
            const size_t sz_hid      = align256(static_cast<size_t>(N) * MUSE_VIS_HIDDEN * 2);
            const size_t sz_fc1      = align256(static_cast<size_t>(vis_mlp_tile) * MUSE_VIS_INTER * 2);
            const size_t sz_merged   = align256(static_cast<size_t>(M_out) * (MUSE_VIS_HIDDEN * 4) * 2);
            const size_t sz_ad       = align256(static_cast<size_t>(M_out) * MUSE_VIS_ADAPTER_H * 2);
            const size_t sz_proj     = align256(static_cast<size_t>(M_out) * MUSE_HIDDEN * 2);
            const size_t sz_pos_idx4 = align256(h_pos_idx4.size() * sizeof(int32_t));
            const size_t sz_pos_w4   = align256(h_pos_w4.size() * sizeof(float));
            const size_t sz_win      = align256(h_win_order.size() * sizeof(int32_t));
            const size_t sz_inv      = align256(h_inv_perm.size() * sizeof(int32_t));
            const size_t sz_shuf     = align256(h_shuffle.size() * sizeof(int32_t));
            const size_t sz_sp_cu    = align256(h_sparse_cu.size() * sizeof(int32_t));
            const size_t sz_sp_seg   = align256(h_sparse_seg.size() * sizeof(int32_t));
            const size_t sz_fl_cu    = align256(h_full_cu.size() * sizeof(int32_t));
            const size_t sz_fl_seg   = align256(h_full_seg.size() * sizeof(int32_t));
            const size_t sz_cos      = align256(h_vcos.size() * sizeof(float));
            const size_t sz_sin      = align256(h_vsin.size() * sizeof(float));

            const size_t total_vis_bytes =
                sz_patches + 6 * sz_hid + sz_fc1 + sz_merged + 2 * sz_ad + sz_proj +
                sz_pos_idx4 + sz_pos_w4 + sz_win + sz_inv + sz_shuf +
                sz_sp_cu + sz_sp_seg + sz_fl_cu + sz_fl_seg + sz_cos + sz_sin;

            const bool transient_slab = (std::getenv("MAGNON_NO_VIS_SCRATCH_REUSE") != nullptr &&
                                         std::atoi(std::getenv("MAGNON_NO_VIS_SCRATCH_REUSE")) != 0);
            ScopedCudaBuf transient_guard;
            uint8_t* slab_base = nullptr;
            if (transient_slab) {
                transient_guard.alloc(total_vis_bytes);
                slab_base = reinterpret_cast<uint8_t*>(transient_guard.ptr);
            } else {
                if (total_vis_bytes > vis_scratch_cap_) {
                    if (d_vis_scratch_) {
                        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                        cudaFree(d_vis_scratch_);
                        d_vis_scratch_ = nullptr;
                        vis_scratch_cap_ = 0;
                    }
                    const size_t grow_b = align256(total_vis_bytes + total_vis_bytes / 4);
                    MAGNON_CUDA_CHECK(cudaMalloc(&d_vis_scratch_, grow_b));
                    vis_scratch_cap_ = grow_b;
                }
                slab_base = reinterpret_cast<uint8_t*>(d_vis_scratch_);
            }

            size_t slab_off = 0;
            auto carve = [&](size_t sz) -> uint8_t* {
                uint8_t* p = slab_base + slab_off;
                slab_off += sz;
                return p;
            };
            auto* p_patches  = reinterpret_cast<__nv_bfloat16*>(carve(sz_patches));
            auto* p_h        = reinterpret_cast<__nv_bfloat16*>(carve(sz_hid));
            auto* p_ln       = reinterpret_cast<__nv_bfloat16*>(carve(sz_hid));
            auto* p_q        = reinterpret_cast<__nv_bfloat16*>(carve(sz_hid));
            auto* p_k        = reinterpret_cast<__nv_bfloat16*>(carve(sz_hid));
            auto* p_v        = reinterpret_cast<__nv_bfloat16*>(carve(sz_hid));
            auto* p_ao       = reinterpret_cast<__nv_bfloat16*>(carve(sz_hid));
            auto* p_fc1      = reinterpret_cast<__nv_bfloat16*>(carve(sz_fc1));
            auto* p_merged   = reinterpret_cast<__nv_bfloat16*>(carve(sz_merged));
            auto* p_ad1      = reinterpret_cast<__nv_bfloat16*>(carve(sz_ad));
            auto* p_ad2      = reinterpret_cast<__nv_bfloat16*>(carve(sz_ad));
            auto* p_proj     = reinterpret_cast<__nv_bfloat16*>(carve(sz_proj));
            auto* p_pos_idx4 = reinterpret_cast<int32_t*>(carve(sz_pos_idx4));
            auto* p_pos_w4   = reinterpret_cast<float*>(carve(sz_pos_w4));
            auto* p_win      = reinterpret_cast<int32_t*>(carve(sz_win));
            auto* p_inv      = reinterpret_cast<int32_t*>(carve(sz_inv));
            auto* p_shuf     = reinterpret_cast<int32_t*>(carve(sz_shuf));
            auto* p_sp_cu    = reinterpret_cast<int32_t*>(carve(sz_sp_cu));
            auto* p_sp_seg   = reinterpret_cast<int32_t*>(carve(sz_sp_seg));
            auto* p_fl_cu    = reinterpret_cast<int32_t*>(carve(sz_fl_cu));
            auto* p_fl_seg   = reinterpret_cast<int32_t*>(carve(sz_fl_seg));
            auto* p_cos      = reinterpret_cast<float*>(carve(sz_cos));
            auto* p_sin      = reinterpret_cast<float*>(carve(sz_sin));

            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_patches,  host_patches_bf16,   static_cast<size_t>(N) * MUSE_VIS_PATCH_DIM * 2, cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_pos_idx4, h_pos_idx4.data(),   h_pos_idx4.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_pos_w4,   h_pos_w4.data(),     h_pos_w4.size() * sizeof(float),     cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_win,      h_win_order.data(),  h_win_order.size() * sizeof(int32_t),cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_inv,      h_inv_perm.data(),   h_inv_perm.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_shuf,     h_shuffle.data(),    h_shuffle.size() * sizeof(int32_t),  cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_sp_cu,    h_sparse_cu.data(),  h_sparse_cu.size() * sizeof(int32_t),cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_sp_seg,   h_sparse_seg.data(), h_sparse_seg.size() * sizeof(int32_t),cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_fl_cu,    h_full_cu.data(),    h_full_cu.size() * sizeof(int32_t),  cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_fl_seg,   h_full_seg.data(),   h_full_seg.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_cos,      h_vcos.data(),       h_vcos.size() * sizeof(float),       cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(p_sin,      h_vsin.data(),       h_vsin.size() * sizeof(float),       cudaMemcpyHostToDevice, s));

            // ---- 3. Patch Embed + Bilinear PosEmb + ln_pre + Window Permutation ----
            for (int g = 0; g < grid_t; ++g) {
                ctx.backend->linear_bf16(
                    p_patches + static_cast<size_t>(g) * G * MUSE_VIS_PATCH_DIM,
                    vis_w_.patch_embed,
                    p_ln + static_cast<size_t>(g) * G * MUSE_VIS_HIDDEN,
                    G, ctx.streams, s
                );
            }
            muse_vis_pos_emb_and_ln_pre_sm120(
                p_ln, vis_w_.pos_table,
                p_pos_idx4, p_pos_w4,
                vis_w_.ln_pre_w, vis_w_.ln_pre_b,
                p_win, p_h,
                N, s
            );

            // ---- 4. 50L ViT-G/14 Transformer ----
            for (int l = 0; l < MUSE_VIS_LAYERS; ++l) {
                const auto& vl = vis_w_.layers[l];
                muse_vis_layernorm_sm120(p_h, vl.norm1_w, vl.norm1_b, p_ln, N, MUSE_VIS_HIDDEN, MUSE_RMS_EPS, s);
                // Quantize p_ln once in q_proj, reuse across k_proj & v_proj (3x fewer quant launches!)
                mxfp8_linear_bias_sm120(p_ln, vl.q_proj, p_q, nullptr, N, d_dequant_ws_, ctx.streams, s, false);
                mxfp8_linear_bias_sm120(p_ln, vl.k_proj, p_k, nullptr, N, d_dequant_ws_, ctx.streams, s, true);
                mxfp8_linear_bias_sm120(p_ln, vl.v_proj, p_v, nullptr, N, d_dequant_ws_, ctx.streams, s, true);
                muse_vis_apply_2d_rope_sm120(p_q, p_k, p_cos, p_sin, N, s);

                muse_vis_attn_varlen_sm120(
                    p_q, p_k, p_v, p_ao,
                    vl.is_full_attn ? p_fl_cu  : p_sp_cu,
                    vl.is_full_attn ? p_fl_seg : p_sp_seg,
                    N, s
                );
                mxfp8_linear_bias_sm120(p_ao, vl.o_proj, p_ln, p_h, N, d_dequant_ws_, ctx.streams, s, false);

                // MLP block (tiled for huge 4K images!)
                muse_vis_layernorm_sm120(p_h, vl.norm2_w, vl.norm2_b, p_ln, N, MUSE_VIS_HIDDEN, MUSE_RMS_EPS, s);
                for (int m0 = 0; m0 < N; m0 += vis_mlp_tile) {
                    int mc = std::min(vis_mlp_tile, N - m0);
                    const __nv_bfloat16* ln_t = p_ln + static_cast<size_t>(m0) * MUSE_VIS_HIDDEN;
                    __nv_bfloat16*       h_t  = p_h  + static_cast<size_t>(m0) * MUSE_VIS_HIDDEN;
                    __nv_bfloat16*       ao_t = p_ao + static_cast<size_t>(m0) * MUSE_VIS_HIDDEN;
                    nvfp4_w4a16_linear_sm120(ln_t, vl.mlp_fc1, p_fc1, mc, d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s);
                    muse_vis_bias_gelu_sm120(p_fc1, vl.mlp_fc1_b, mc, MUSE_VIS_INTER, s);
                    mxfp8_linear_bias_sm120(p_fc1, vl.mlp_fc2, ao_t, h_t, mc, d_dequant_ws_, ctx.streams, s, false);
                }
            }

            // ---- 5. Unpermute -> ln_post -> PixelShuffle -> VisionAdapter -> VisionProjection -> perception_emb_norm ----
            muse_vis_unperm_ln_post_shuffle_sm120(
                p_h, p_inv,
                vis_w_.ln_post_w, vis_w_.ln_post_b, p_shuf,
                p_ln, p_merged, N, s
            );
            ctx.backend->linear_bf16(p_merged, vis_w_.adapter_fc1, p_ad1, M_out, ctx.streams, s);
            muse_vis_bias_gelu_sm120(p_ad1, nullptr, M_out, MUSE_VIS_ADAPTER_H, s);
            ctx.backend->linear_bf16(p_ad1, vis_w_.adapter_fc2, p_ad2, M_out, ctx.streams, s);
            muse_vis_bias_gelu_sm120(p_ad2, nullptr, M_out, MUSE_VIS_ADAPTER_H, s);
            ctx.backend->linear_bf16(p_ad2, vis_w_.vision_proj, p_proj, M_out, ctx.streams, s);
            // Weightless RMSNorm perception_emb_norm (eps = 1e-5)
            muse_rmsnorm_sm120(p_proj, nullptr, p_proj, M_out, MUSE_HIDDEN, MUSE_RMS_EPS, false, s);

            MAGNON_CUDA_CHECK(cudaMemcpyAsync(out_embeds_bf16, p_proj, static_cast<size_t>(M_out) * MUSE_HIDDEN * 2, cudaMemcpyDeviceToHost, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            *out_num_tokens = M_out;
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] encode_vision failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    MagnonStatus eval_last_logits(
        EngineContext& ctx,
        const int32_t* token_ids,
        int32_t num_tokens,
        float* out_logits_f32,
        int32_t vocab_size
    ) override {
        if (!token_ids || num_tokens <= 0 || !out_logits_f32 || vocab_size < MUSE_VOCAB) {
            return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;

            const int req_slot = max_reqs_;
            const int swa_slot = swa_pool_.max_slots - 1;
            const int total_pages = (num_tokens + MUSE_PAGE_SIZE - 1) / MUSE_PAGE_SIZE;
            if (total_pages > global_pool_.max_pages || total_pages > max_pages_per_req_) {
                return MAGNON_ERR_OOM;
            }

            std::vector<int32_t> id_pages(total_pages);
            for (int i = 0; i < total_pages; ++i) id_pages[i] = i;
            sync_page_table(req_slot, id_pages.data(), total_pages, true, s);

            int32_t h_rslot = req_slot, h_sslot = swa_slot;
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_req_slots_, &h_rslot, sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_swa_slots_, &h_sslot, sizeof(int32_t), cudaMemcpyHostToDevice, s));

            int offset = 0;
            while (offset < num_tokens) {
                int chunk = std::min(max_chunk_tokens_, num_tokens - offset);
                bool is_last = (offset + chunk == num_tokens);

                std::vector<int32_t> pos(chunk);
                for (int i = 0; i < chunk; ++i) pos[i] = offset + i;
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, token_ids + offset, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_positions_, pos.data(),         chunk * sizeof(int32_t), cudaMemcpyHostToDevice, s));

                run_prefill_single_chunk(ctx, chunk, offset, req_slot, swa_slot, /*update_draft_kv=*/false, nullptr, nullptr, s);

                if (is_last) {
                    const __nv_bfloat16* last_h = d_norm_buf_ + static_cast<int64_t>(chunk - 1) * MUSE_HIDDEN;
                    nvfp4_w4a16_linear_sm120(
                        last_h, weights_.lm_head, d_logits_buf_, 1,
                        d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                        true, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP
                    );
                    bf16_to_f32_sm120(d_logits_buf_, d_eval_logits_f32_, MUSE_VOCAB, s);
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(out_logits_f32, d_eval_logits_f32_, MUSE_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, s));
                }
                offset += chunk;
            }
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] eval_last_logits failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    MagnonStatus prefill(
        EngineContext& ctx,
        const MagnonPrefillReq* reqs,
        int32_t num_reqs,
        MagnonStepResult* out_results
    ) override {
        if (!reqs || num_reqs <= 0 || !out_results) return MAGNON_ERR_INVALID_ARG;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;

            static const bool enable_ragged = []() {
                const char* e = std::getenv("MAGNON_RAGGED_PREFILL");
                return !(e && e[0] == '0');
            }();
            const int max_ragged_toks = draft_w_.loaded
                ? std::min(max_chunk_tokens_, MUSE_SWA_WINDOW)
                : max_chunk_tokens_;

            int r = 0;
            while (r < num_reqs) {
                // Greedily pack >=2 non-vision, page-table-backed short requests into one ragged batch
                // so all 52 layers of GEMMs, norms, QK-norm/RoPE, MLP, and LM-head execute ONCE!
                if (enable_ragged && (num_reqs - r) >= 2) {
                    int batch_n = 0;
                    int sum_toks = 0;
                    while (r + batch_n < num_reqs && batch_n < max_reqs_) {
                        const auto& rq = reqs[r + batch_n];
                        const bool has_vis = (rq.vision_embeds_bf16 != nullptr && rq.num_vision_tokens > 0);
                        if (has_vis || rq.kv_page_indices == nullptr || rq.num_new_tokens <= 0) break;
                        if (sum_toks + rq.num_new_tokens > max_ragged_toks) break;
                        sum_toks += rq.num_new_tokens;
                        ++batch_n;
                    }
                    if (batch_n >= 2) {
                        if (std::getenv("MAGNON_TRACE_PREFILL")) {
                            std::fprintf(stderr, "[prefill] muse ragged=1 final=%d B=%d rows=%d\n",
                                         reqs[r].is_final_chunk, batch_n, sum_toks);
                        }
                        run_prefill_ragged_batch(ctx, reqs + r, batch_n, sum_toks, out_results + r, s);
                        r += batch_n;
                        continue;
                    }
                }

                const auto& req = reqs[r];
                std::memset(&out_results[r], 0, sizeof(MagnonStepResult));
                out_results[r].req_slot = req.req_slot;

                const int rslot = req.req_slot;
                const int sslot = req.mamba_slot;
                const int total_new = req.num_new_tokens;
                const int end_pos = req.cached_prefix_len + total_new;
                const int num_pages = (end_pos + MUSE_PAGE_SIZE - 1) / MUSE_PAGE_SIZE;

                if (req.kv_page_indices != nullptr) {
                    // A cache hit can rebind a request slot to an unrelated page
                    // table of the same length. Only decode is append-only.
                    sync_page_table(rslot, req.kv_page_indices, num_pages, true, s);
                } else {
                    std::vector<int32_t> id_p(num_pages);
                    for (int i = 0; i < num_pages; ++i) id_p[i] = i;
                    sync_page_table(rslot, id_p.data(), num_pages, true, s);
                }

                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_req_slots_, &rslot, sizeof(int32_t), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_swa_slots_, &sslot, sizeof(int32_t), cudaMemcpyHostToDevice, s));

                // Upload vision embeddings once for this request if multimodal!
                const bool has_vis = (req.vision_embeds_bf16 != nullptr && req.num_vision_tokens > 0);
                if (has_vis) {
                    size_t need_bytes = static_cast<size_t>(req.num_vision_tokens) * MUSE_HIDDEN * sizeof(uint16_t);
                    if (need_bytes > vis_embeds_cap_bytes_) {
                        if (d_vis_embeds_buf_) cudaFree(d_vis_embeds_buf_);
                        size_t alloc_b = round_up_p2(static_cast<int64_t>(need_bytes), 4096);
                        MAGNON_CUDA_CHECK(cudaMalloc(&d_vis_embeds_buf_, alloc_b));
                        vis_embeds_cap_bytes_ = alloc_b;
                    }
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_vis_embeds_buf_, req.vision_embeds_bf16, need_bytes, cudaMemcpyHostToDevice, s));
                }
                int vis_cursor = 0;

                int offset = 0;
                while (offset < total_new) {
                    int chunk = std::min(max_chunk_tokens_, total_new - offset);
                    int past_len = req.cached_prefix_len + offset;
                    bool is_last = (offset + chunk == total_new);

                    h_pos_scratch_.resize(chunk);
                    for (int i = 0; i < chunk; ++i) h_pos_scratch_[i] = past_len + i;

                    const int32_t* d_chunk_vis_idx = nullptr;
                    if (has_vis && vis_cursor < req.num_vision_tokens) {
                        h_vis_idx_scratch_.resize(chunk);
                        int found = 0;
                        for (int i = 0; i < chunk; ++i) {
                            if (req.token_ids[offset + i] == MUSE_VIS_PATCH_ID && vis_cursor < req.num_vision_tokens) {
                                h_vis_idx_scratch_[i] = vis_cursor++;
                                ++found;
                            } else {
                                h_vis_idx_scratch_[i] = -1;
                            }
                        }
                        if (found > 0) {
                            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_vis_idx_buf_, h_vis_idx_scratch_.data(), chunk * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                            d_chunk_vis_idx = d_vis_idx_buf_;
                        }
                    }

                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, req.token_ids + offset, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_positions_, h_pos_scratch_.data(),  chunk * sizeof(int32_t), cudaMemcpyHostToDevice, s));

                    run_prefill_single_chunk(
                        ctx, chunk, past_len, rslot, sslot,
                        /*update_draft_kv=*/draft_w_.loaded,
                        d_chunk_vis_idx, has_vis ? d_vis_embeds_buf_ : nullptr, s
                    );

                    if (is_last && req.is_final_chunk) {
                        const __nv_bfloat16* last_h = d_norm_buf_ + static_cast<int64_t>(chunk - 1) * MUSE_HIDDEN;
                        nvfp4_w4a16_linear_sm120(
                            last_h, weights_.lm_head, d_logits_buf_, 1,
                            d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                            true, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP
                        );
                        MuseSamplingCfg scfg{
                            req.sampling.temperature, req.sampling.top_p, req.sampling.top_k,
                            req.sampling.seed, req.sampling.return_logprobs, req.sampling.top_logprobs_num
                        };
                        int32_t step_v = end_pos;
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_sampling_cfg_, &scfg, sizeof(scfg), cudaMemcpyHostToDevice, s));
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_step_ctrs_, &step_v, sizeof(int32_t), cudaMemcpyHostToDevice, s));
                        muse_sample_batch_sm120(d_logits_buf_, d_sampling_cfg_, d_step_ctrs_, d_sample_out_, 1, MUSE_VOCAB, s);
                        MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_sample_out_, d_sample_out_, sizeof(MuseSampleOut), cudaMemcpyDeviceToHost, s));
                        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

                        out_results[r].num_accepted = 1;
                        out_results[r].accepted_tokens[0]   = h_sample_out_[0].token_id;
                        out_results[r].accepted_logprobs[0] = h_sample_out_[0].logprob;
                        if (req.sampling.return_logprobs) {
                            int tn = std::min(req.sampling.top_logprobs_num, 16);
                            for (int k = 0; k < tn; ++k) {
                                out_results[r].top_ids[0][k]      = h_sample_out_[0].top_ids[k];
                                out_results[r].top_logprobs[0][k] = h_sample_out_[0].top_logprobs[k];
                            }
                        }
                    }
                    offset += chunk;
                }
                ++r;
            }
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] prefill failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    // ========================================================================
    // Batched Decode Step: DFlash2 W=16 Speculative OR W=1 Target-Only,
    // with Static-Shape CUDA Graph Capture & Replay!
    // ========================================================================
    MagnonStatus decode_step(
        EngineContext& ctx,
        const MagnonDecodeReq* reqs,
        int32_t num_reqs,
        MagnonStepResult* out_results
    ) override {
        if (!reqs || num_reqs <= 0 || !out_results) return MAGNON_ERR_INVALID_ARG;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const int B = num_reqs;

            h_toks_b_.resize(B);
            h_pos_b_.resize(B);
            h_req_ids_b_.resize(B);
            h_rslots_b_.resize(B);
            h_sslots_b_.resize(B);
            h_scfg_b_.resize(B);
            h_steps_b_.resize(B);

            int max_total_len = 0;
            bool all_fit_w16 = draft_w_.loaded && (B <= max_df_batch_);
            if (ctx.cfg.enable_auto_bypass && B >= std::max(ctx.cfg.auto_bypass_min_bs, max_df_batch_ + 1)) {
                all_fit_w16 = false;
            }
            for (int b = 0; b < B; ++b) {
                const auto& req = reqs[b];
                h_toks_b_[b]    = req.last_token_id;
                h_pos_b_[b]     = req.seq_len;
                h_req_ids_b_[b] = b;
                h_rslots_b_[b]  = req.req_slot;
                h_sslots_b_[b]  = req.mamba_slot;
                h_steps_b_[b]   = req.seq_len + 1;
                h_scfg_b_[b]    = MuseSamplingCfg{
                    req.sampling.temperature, req.sampling.top_p, req.sampling.top_k,
                    req.sampling.seed, req.sampling.return_logprobs, req.sampling.top_logprobs_num
                };
                if (req.seq_len + MUSE_DF_BLOCK_SIZE > global_pool_.max_pages * MUSE_PAGE_SIZE) {
                    all_fit_w16 = false;
                }
                max_total_len = std::max(max_total_len, req.seq_len + (all_fit_w16 ? MUSE_DF_BLOCK_SIZE : 1));

                if (req.kv_page_indices != nullptr) {
                    int need_pages = std::min((req.seq_len + 16 + MUSE_PAGE_SIZE - 1) / MUSE_PAGE_SIZE, req.kv_page_capacity);
                    sync_page_table(req.req_slot, req.kv_page_indices, need_pages, false, s);
                } else {
                    int need_pages = (req.seq_len + 16 + MUSE_PAGE_SIZE - 1) / MUSE_PAGE_SIZE;
                    if (need_pages > page_table_synced_len_[req.req_slot]) {
                        std::vector<int32_t> id_p(need_pages);
                        for (int i = 0; i < need_pages; ++i) id_p[i] = i;
                        sync_page_table(req.req_slot, id_p.data(), need_pages, false, s);
                    }
                }
            }

            // Upload per-step inputs BEFORE graph launch (static addresses!)
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_,    h_toks_b_.data(),    B * sizeof(int32_t),         cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_positions_,    h_pos_b_.data(),     B * sizeof(int32_t),         cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_req_ids_,      h_req_ids_b_.data(), B * sizeof(int32_t),         cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_req_slots_,    h_rslots_b_.data(),  B * sizeof(int32_t),         cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_swa_slots_,    h_sslots_b_.data(),  B * sizeof(int32_t),         cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_sampling_cfg_, h_scfg_b_.data(),    B * sizeof(MuseSamplingCfg), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_step_ctrs_,    h_steps_b_.data(),   B * sizeof(int32_t),         cudaMemcpyHostToDevice, s));

            const int split_bucket = (max_total_len <= 1024) ? 0
                                   : (max_total_len <= 8192) ? 1
                                   : (max_total_len <= 32768) ? 2 : 3;
            const int graph_split_len = (split_bucket == 0) ? 1024
                                      : (split_bucket == 1) ? 8192
                                      : (split_bucket == 2) ? 32768 : 262144;

            auto run_body = [&]() {
                if (all_fit_w16) {
                    launch_dflash2_w16_step(ctx, B, graph_split_len, s);
                } else {
                    launch_target_w1_step(ctx, B, graph_split_len, s);
                }
            };

            if (enable_cuda_graph_) {
                DecodeGraphKey gkey{B, all_fit_w16 ? 1 : 0, split_bucket};
                auto& entry = graph_cache_[gkey];
                if (entry.exec != nullptr) {
                    MAGNON_CUDA_CHECK(cudaGraphLaunch(entry.exec, s));
                } else if (!entry.warmed) {
                    // 1st encounter: run eagerly to warm cuBLASLt plan caches
                    run_body();
                    entry.warmed = true;
                } else {
                    // 2nd encounter: capture static CUDA Graph and launch!
                    MAGNON_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    run_body();
                    MAGNON_CUDA_CHECK(cudaStreamEndCapture(s, &entry.graph));
                    MAGNON_CUDA_CHECK(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0));
                    MAGNON_CUDA_CHECK(cudaGraphLaunch(entry.exec, s));
                }
            } else {
                run_body();
            }

            if (all_fit_w16) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_verify_out_, d_verify_out_, B * sizeof(MuseVerifyOut), cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                for (int b = 0; b < B; ++b) {
                    std::memset(&out_results[b], 0, sizeof(MagnonStepResult));
                    const auto& vo = h_verify_out_[b];
                    out_results[b].req_slot     = reqs[b].req_slot;
                    out_results[b].num_accepted = vo.num_accepted;
                    const int n_acc = std::clamp(vo.num_accepted, 1, 16);
                    for (int k = 0; k < n_acc; ++k) {
                        out_results[b].accepted_tokens[k]   = vo.accepted_tokens[k];
                        out_results[b].accepted_logprobs[k] = vo.accepted_logprobs[k];
                        if (reqs[b].sampling.return_logprobs) {
                            int tn = std::min(reqs[b].sampling.top_logprobs_num, 16);
                            for (int j = 0; j < tn; ++j) {
                                out_results[b].top_ids[k][j]      = vo.top_ids[k][j];
                                out_results[b].top_logprobs[k][j] = vo.top_logprobs[k][j];
                            }
                        }
                    }
                    ctx.stats.total_verify_steps    += 1;
                    ctx.stats.total_accepted_tokens += n_acc;
                }
            } else {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_sample_out_, d_sample_out_, B * sizeof(MuseSampleOut), cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                for (int b = 0; b < B; ++b) {
                    std::memset(&out_results[b], 0, sizeof(MagnonStepResult));
                    out_results[b].req_slot             = reqs[b].req_slot;
                    out_results[b].num_accepted         = 1;
                    out_results[b].accepted_tokens[0]   = h_sample_out_[b].token_id;
                    out_results[b].accepted_logprobs[0] = h_sample_out_[b].logprob;
                    out_results[b].used_bypass          = draft_w_.loaded ? 1 : 0;
                    if (reqs[b].sampling.return_logprobs) {
                        int tn = std::min(reqs[b].sampling.top_logprobs_num, 16);
                        for (int k = 0; k < tn; ++k) {
                            out_results[b].top_ids[0][k]      = h_sample_out_[b].top_ids[k];
                            out_results[b].top_logprobs[0][k] = h_sample_out_[b].top_logprobs[k];
                        }
                    }
                    ctx.stats.total_verify_steps    += 1;
                    ctx.stats.total_accepted_tokens += 1;
                    if (draft_w_.loaded) ctx.stats.total_bypass_steps += 1;
                }
            }
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] decode_step failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    // Clone BOTH Target SWA-2048 ring slot AND DFlash2 5L SWA-2048 ring slot for Radix branching!
    MagnonStatus clone_mamba_state(EngineContext& ctx, int32_t src_slot, int32_t dst_slot) override {
        if (src_slot == dst_slot) return MAGNON_OK;
        if (src_slot < 0 || src_slot >= swa_pool_.max_slots || dst_slot < 0 || dst_slot >= swa_pool_.max_slots) {
            return MAGNON_ERR_INVALID_ARG;
        }
        cudaStream_t s = ctx.streams.compute_main;
        const size_t sb = swa_pool_.slot_layer_bytes;
        for (int i = 0; i < MUSE_NUM_SWA; ++i) {
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<uint8_t*>(swa_pool_.k_ring[i]) + static_cast<size_t>(dst_slot) * sb,
                reinterpret_cast<const uint8_t*>(swa_pool_.k_ring[i]) + static_cast<size_t>(src_slot) * sb,
                sb, cudaMemcpyDeviceToDevice, s
            ));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                reinterpret_cast<uint8_t*>(swa_pool_.v_ring[i]) + static_cast<size_t>(dst_slot) * sb,
                reinterpret_cast<const uint8_t*>(swa_pool_.v_ring[i]) + static_cast<size_t>(src_slot) * sb,
                sb, cudaMemcpyDeviceToDevice, s
            ));
        }
        if (draft_w_.loaded) {
            const size_t db = draft_pool_.slot_layer_bytes;
            for (int i = 0; i < MUSE_DF_NUM_LAYERS; ++i) {
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    reinterpret_cast<uint8_t*>(draft_pool_.k_ring[i]) + static_cast<size_t>(dst_slot) * db,
                    reinterpret_cast<const uint8_t*>(draft_pool_.k_ring[i]) + static_cast<size_t>(src_slot) * db,
                    db, cudaMemcpyDeviceToDevice, s
                ));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                    reinterpret_cast<uint8_t*>(draft_pool_.v_ring[i]) + static_cast<size_t>(dst_slot) * db,
                    reinterpret_cast<const uint8_t*>(draft_pool_.v_ring[i]) + static_cast<size_t>(src_slot) * db,
                    db, cudaMemcpyDeviceToDevice, s
                ));
            }
        }
        return MAGNON_OK;
    }

    MagnonStatus reset_req_slot(EngineContext&, int32_t req_slot) override {
        if (req_slot >= 0 && req_slot < static_cast<int32_t>(page_table_synced_len_.size())) {
            page_table_synced_len_[req_slot] = 0;
        }
        return MAGNON_OK;
    }

    // ========================================================================
    // L2 Host RAM HiCache (Zero extra GPU VRAM: lazy THP mmap + idle d_dequant_ws_ bounce!)
    // ========================================================================
    MagnonStatus hicache_init(
        EngineContext& ctx,
        uint64_t host_budget_bytes,
        int32_t* out_l2_kv_pages,
        int32_t* out_l2_mamba_slots
    ) override {
        if (!ctx.loaded || !out_l2_kv_pages || !out_l2_mamba_slots) return MAGNON_ERR_INVALID_ARG;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            release_hicache();
            *out_l2_kv_pages = 0;
            *out_l2_mamba_slots = 0;
            if (host_budget_bytes < 128ULL * 1024 * 1024) return MAGNON_OK;

            const size_t kv_pb = global_pool_.bytes_per_page_all;
            size_t mb_raw = static_cast<size_t>(MUSE_NUM_SWA) * 2 * swa_pool_.slot_layer_bytes
                          + (draft_w_.loaded ? static_cast<size_t>(MUSE_DF_NUM_LAYERS) * 2 * draft_pool_.slot_layer_bytes : 0ULL);
            const size_t mb_sb = round_up_p2(static_cast<int64_t>(mb_raw), 4096);

            // Reserve ~40% of L2 host budget (min 6 slots if budget allows, max 128) for SWA+Draft checkpoints, rest for Global KV pages!
            uint64_t mamba_target = static_cast<uint64_t>(double(host_budget_bytes) * 0.42);
            int32_t n_mamba = static_cast<int32_t>(mamba_target / mb_sb);
            if (n_mamba < 6 && host_budget_bytes >= 6ULL * mb_sb + 64ULL * 1024 * 1024) {
                n_mamba = 6;
            } else if (n_mamba < 2 && host_budget_bytes >= 2ULL * mb_sb + 32ULL * 1024 * 1024) {
                n_mamba = 2;
            }
            n_mamba = std::min<int32_t>(n_mamba, 128);
            uint64_t mamba_total = static_cast<uint64_t>(n_mamba) * mb_sb;
            uint64_t kv_budget = (host_budget_bytes > mamba_total) ? (host_budget_bytes - mamba_total) : 0;
            int32_t n_pages = static_cast<int32_t>(std::min<uint64_t>(kv_budget / kv_pb, 2000000ULL));
            if (n_pages < 128) return MAGNON_OK;

            size_t kv_mmap_b = round_up_p2(static_cast<int64_t>(static_cast<size_t>(n_pages) * kv_pb), 4096);
            size_t mb_mmap_b = (n_mamba > 0) ? round_up_p2(static_cast<int64_t>(mamba_total), 4096) : 0;

            void* kv_p = mmap(nullptr, kv_mmap_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (kv_p == MAP_FAILED) return MAGNON_ERR_OOM;
            madvise(kv_p, kv_mmap_b, MADV_HUGEPAGE);

            void* mb_p = nullptr;
            if (mb_mmap_b > 0) {
                mb_p = mmap(nullptr, mb_mmap_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (mb_p == MAP_FAILED) {
                    munmap(kv_p, kv_mmap_b);
                    return MAGNON_ERR_OOM;
                }
                madvise(mb_p, mb_mmap_b, MADV_HUGEPAGE);
            }

            uint8_t* pb = nullptr;
            if (cudaHostAlloc(&pb, MuseL2HiCache::PINNED_BOUNCE_BYTES, cudaHostAllocDefault) != cudaSuccess) {
                munmap(kv_p, kv_mmap_b);
                if (mb_p) munmap(mb_p, mb_mmap_b);
                return MAGNON_ERR_OOM;
            }

            hicache_.enabled            = true;
            hicache_.num_l2_kv_pages    = n_pages;
            hicache_.num_l2_mamba_slots = n_mamba;
            hicache_.kv_page_bytes      = kv_pb;
            hicache_.mamba_slot_bytes   = mb_sb;
            hicache_.kv_mmap_bytes      = kv_mmap_b;
            hicache_.mamba_mmap_bytes   = mb_mmap_b;
            hicache_.host_kv_pool       = reinterpret_cast<uint8_t*>(kv_p);
            hicache_.host_mamba_pool    = reinterpret_cast<uint8_t*>(mb_p);
            hicache_.pinned_bounce      = pb;

            *out_l2_kv_pages    = n_pages;
            *out_l2_mamba_slots = n_mamba;
            std::fprintf(
                stderr,
                "[Magnon Muse-Glimmer] L2 Host HiCache ready (lazy mmap, 0 GPU VRAM): %.2f GB GlobalKV (%d pages = %lld tok) + %.2f GB SWA+Draft (%d slots, %.1f MB/slot)\n",
                kv_mmap_b / 1e9, n_pages, (long long)n_pages * MUSE_PAGE_SIZE,
                mb_mmap_b / 1e9, n_mamba, mb_sb / 1e6
            );
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] hicache_init failed: %s\n", e.what());
            return MAGNON_ERR_INTERNAL;
        }
    }

    MagnonStatus hicache_offload_pages(
        EngineContext& ctx,
        const int32_t* gpu_page_ids,
        const int32_t* l2_page_ids,
        int32_t num_pages
    ) override {
        if (!hicache_.enabled) return MAGNON_ERR_INVALID_ARG;
        if (num_pages <= 0) return MAGNON_OK;
        if (!gpu_page_ids || !l2_page_ids) return MAGNON_ERR_INVALID_ARG;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            uint8_t* gpu_bounce = reinterpret_cast<uint8_t*>(d_dequant_ws_);
            int32_t* d_pids     = reinterpret_cast<int32_t*>(gpu_bounce + MuseL2HiCache::PINNED_BOUNCE_BYTES);
            const int max_chunk = static_cast<int>(MuseL2HiCache::PINNED_BOUNCE_BYTES / hicache_.kv_page_bytes);

            for (int off = 0; off < num_pages; off += max_chunk) {
                int cnt = std::min(max_chunk, num_pages - off);
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pids, gpu_page_ids + off, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                muse_hicache_pack_global_pages_sm120(
                    global_pool_.d_k_fp4, global_pool_.d_k_sf,
                    global_pool_.d_v_fp4, global_pool_.d_v_sf,
                    global_pool_.d_k_bf16, global_pool_.d_v_bf16,
                    d_pids, gpu_bounce, cnt, global_pool_.is_bf16(), s
                );
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(hicache_.pinned_bounce, gpu_bounce, static_cast<size_t>(cnt) * hicache_.kv_page_bytes, cudaMemcpyDeviceToHost, s));
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                for (int i = 0; i < cnt; ++i) {
                    int32_t l2p = l2_page_ids[off + i];
                    if (l2p >= 0 && l2p < hicache_.num_l2_kv_pages) {
                        std::memcpy(
                            hicache_.host_kv_pool + static_cast<size_t>(l2p) * hicache_.kv_page_bytes,
                            hicache_.pinned_bounce + static_cast<size_t>(i) * hicache_.kv_page_bytes,
                            hicache_.kv_page_bytes
                        );
                    }
                }
            }
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] hicache_offload_pages failed: %s\n", e.what());
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus hicache_load_pages(
        EngineContext& ctx,
        const int32_t* l2_page_ids,
        const int32_t* gpu_page_ids,
        int32_t num_pages
    ) override {
        if (!hicache_.enabled) return MAGNON_ERR_INVALID_ARG;
        if (num_pages <= 0) return MAGNON_OK;
        if (!l2_page_ids || !gpu_page_ids) return MAGNON_ERR_INVALID_ARG;
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            uint8_t* gpu_bounce = reinterpret_cast<uint8_t*>(d_dequant_ws_);
            int32_t* d_pids     = reinterpret_cast<int32_t*>(gpu_bounce + MuseL2HiCache::PINNED_BOUNCE_BYTES);
            const int max_chunk = static_cast<int>(MuseL2HiCache::PINNED_BOUNCE_BYTES / hicache_.kv_page_bytes);

            for (int off = 0; off < num_pages; off += max_chunk) {
                int cnt = std::min(max_chunk, num_pages - off);
                for (int i = 0; i < cnt; ++i) {
                    int32_t l2p = l2_page_ids[off + i];
                    if (l2p >= 0 && l2p < hicache_.num_l2_kv_pages) {
                        std::memcpy(
                            hicache_.pinned_bounce + static_cast<size_t>(i) * hicache_.kv_page_bytes,
                            hicache_.host_kv_pool + static_cast<size_t>(l2p) * hicache_.kv_page_bytes,
                            hicache_.kv_page_bytes
                        );
                    }
                }
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pids, gpu_page_ids + off, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(gpu_bounce, hicache_.pinned_bounce, static_cast<size_t>(cnt) * hicache_.kv_page_bytes, cudaMemcpyHostToDevice, s));
                muse_hicache_unpack_global_pages_sm120(
                    global_pool_.d_k_fp4, global_pool_.d_k_sf,
                    global_pool_.d_v_fp4, global_pool_.d_v_sf,
                    global_pool_.d_k_bf16, global_pool_.d_v_bf16,
                    d_pids, gpu_bounce, cnt, global_pool_.is_bf16(), s
                );
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
            }
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] hicache_load_pages failed: %s\n", e.what());
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus hicache_offload_mamba(
        EngineContext& ctx,
        int32_t gpu_mamba_slot,
        int32_t l2_mamba_slot
    ) override {
        if (!hicache_.enabled || !hicache_.host_mamba_pool) return MAGNON_ERR_INVALID_ARG;
        if (gpu_mamba_slot < 0 || gpu_mamba_slot >= swa_pool_.max_slots ||
            l2_mamba_slot < 0 || l2_mamba_slot >= hicache_.num_l2_mamba_slots) {
            return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            uint8_t* host_dst = hicache_.host_mamba_pool + static_cast<size_t>(l2_mamba_slot) * hicache_.mamba_slot_bytes;
            size_t h_off = 0, p_off = 0;
            auto flush_d2h = [&]() {
                if (p_off == 0) return;
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                std::memcpy(host_dst + h_off, hicache_.pinned_bounce, p_off);
                h_off += p_off;
                p_off = 0;
            };
            auto enqueue_d2h = [&](const void* dev_ptr, size_t nbytes) {
                if (p_off + nbytes > MuseL2HiCache::PINNED_BOUNCE_BYTES) flush_d2h();
                MAGNON_CUDA_CHECK(cudaMemcpyAsync(hicache_.pinned_bounce + p_off, dev_ptr, nbytes, cudaMemcpyDeviceToHost, s));
                p_off += nbytes;
            };
            const size_t sb = swa_pool_.slot_layer_bytes;
            for (int i = 0; i < MUSE_NUM_SWA; ++i) {
                enqueue_d2h(reinterpret_cast<const uint8_t*>(swa_pool_.k_ring[i]) + static_cast<size_t>(gpu_mamba_slot) * sb, sb);
                enqueue_d2h(reinterpret_cast<const uint8_t*>(swa_pool_.v_ring[i]) + static_cast<size_t>(gpu_mamba_slot) * sb, sb);
            }
            if (draft_w_.loaded) {
                const size_t db = draft_pool_.slot_layer_bytes;
                for (int i = 0; i < MUSE_DF_NUM_LAYERS; ++i) {
                    enqueue_d2h(reinterpret_cast<const uint8_t*>(draft_pool_.k_ring[i]) + static_cast<size_t>(gpu_mamba_slot) * db, db);
                    enqueue_d2h(reinterpret_cast<const uint8_t*>(draft_pool_.v_ring[i]) + static_cast<size_t>(gpu_mamba_slot) * db, db);
                }
            }
            flush_d2h();
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] hicache_offload_mamba failed: %s\n", e.what());
            return MAGNON_ERR_CUDA;
        }
    }

    MagnonStatus hicache_load_mamba(
        EngineContext& ctx,
        int32_t l2_mamba_slot,
        int32_t gpu_mamba_slot
    ) override {
        if (!hicache_.enabled || !hicache_.host_mamba_pool) return MAGNON_ERR_INVALID_ARG;
        if (gpu_mamba_slot < 0 || gpu_mamba_slot >= swa_pool_.max_slots ||
            l2_mamba_slot < 0 || l2_mamba_slot >= hicache_.num_l2_mamba_slots) {
            return MAGNON_ERR_INVALID_ARG;
        }
        try {
            MAGNON_CUDA_CHECK(cudaSetDevice(ctx.cfg.device_id));
            cudaStream_t s = ctx.streams.compute_main;
            const uint8_t* host_src = hicache_.host_mamba_pool + static_cast<size_t>(l2_mamba_slot) * hicache_.mamba_slot_bytes;
            struct PendingH2D { void* dst; size_t off; size_t len; };
            std::vector<PendingH2D> batch;
            batch.reserve(128);
            size_t h_off = 0, p_off = 0;
            auto flush_h2d = [&]() {
                if (p_off == 0) return;
                std::memcpy(hicache_.pinned_bounce, host_src + h_off, p_off);
                for (const auto& item : batch) {
                    MAGNON_CUDA_CHECK(cudaMemcpyAsync(item.dst, hicache_.pinned_bounce + item.off, item.len, cudaMemcpyHostToDevice, s));
                }
                MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
                h_off += p_off;
                p_off = 0;
                batch.clear();
            };
            auto enqueue_h2d = [&](void* dev_ptr, size_t nbytes) {
                if (p_off + nbytes > MuseL2HiCache::PINNED_BOUNCE_BYTES) flush_h2d();
                batch.push_back({dev_ptr, p_off, nbytes});
                p_off += nbytes;
            };
            const size_t sb = swa_pool_.slot_layer_bytes;
            for (int i = 0; i < MUSE_NUM_SWA; ++i) {
                enqueue_h2d(reinterpret_cast<uint8_t*>(swa_pool_.k_ring[i]) + static_cast<size_t>(gpu_mamba_slot) * sb, sb);
                enqueue_h2d(reinterpret_cast<uint8_t*>(swa_pool_.v_ring[i]) + static_cast<size_t>(gpu_mamba_slot) * sb, sb);
            }
            if (draft_w_.loaded) {
                const size_t db = draft_pool_.slot_layer_bytes;
                for (int i = 0; i < MUSE_DF_NUM_LAYERS; ++i) {
                    enqueue_h2d(reinterpret_cast<uint8_t*>(draft_pool_.k_ring[i]) + static_cast<size_t>(gpu_mamba_slot) * db, db);
                    enqueue_h2d(reinterpret_cast<uint8_t*>(draft_pool_.v_ring[i]) + static_cast<size_t>(gpu_mamba_slot) * db, db);
                }
            }
            flush_h2d();
            return MAGNON_OK;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Magnon Muse-Glimmer] hicache_load_mamba failed: %s\n", e.what());
            return MAGNON_ERR_CUDA;
        }
    }

    void shutdown(EngineContext&) override { free_all(); }

private:
    static int aux_index_for_layer(int l) {
        for (int i = 0; i < 5; ++i) if (MUSE_DF_TARGET_LAYERS[i] == l) return i;
        return -1;
    }

    // Project d_aux_cat_ [B * tokens_per_req, 33280] -> fc -> hidden_norm -> 5L kv_proj -> Draft SWA-2048 Ring!
    void project_aux_to_draft_kv(
        EngineContext& ctx,
        const int32_t* d_pos,
        const int32_t* d_acc_lens, // nullptr for prefill (write all), non-null for verify commit!
        int B, int tokens_per_req,
        cudaStream_t s,
        const int32_t* d_req_ids = nullptr // optional [B*tokens_per_req] for ragged prefill
    ) {
        const int total = B * tokens_per_req;
        if (total <= 0) return;

        // 1. fc [total, 6656] = d_aux_cat_ [total, 33280] @ fc^T
        nvfp4_w4a16_linear_sm120(
            d_aux_cat_, draft_w_.fc, d_df_ctx_h_, total,
            d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s
        );
        // 2. hidden_norm (standard RMSNorm, eps=1e-5, NO +1)
        muse_rmsnorm_sm120(d_df_ctx_h_, draft_w_.hidden_norm_w, d_df_ctx_h_, total, MUSE_HIDDEN, MUSE_RMS_EPS, false, s);

        // 3. Per draft layer: kv_proj [total, 2048] + k_norm + NEOX RoPE -> draft_pool_ ring
        for (int l = 0; l < MUSE_DF_NUM_LAYERS; ++l) {
            const auto& dl = draft_w_.layers[l];
            nvfp4_w4a16_linear_sm120(
                d_df_ctx_h_, dl.attn_kv, d_df_kv_tmp_, total,
                d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s
            );
            muse_df_ctx_kv_store_sm120(
                d_df_kv_tmp_, dl.k_norm_w, d_pos, d_swa_slots_, d_acc_lens,
                d_rope_cos_, d_rope_sin_, rope_table_len_,
                draft_pool_.k_ring[l], draft_pool_.v_ring[l],
                B, tokens_per_req, s, d_req_ids
            );
        }
    }

    // Static-shape W=1 Target-Only Decode Launch (CUDA Graph safe!)
    void launch_target_w1_step(EngineContext& ctx, int B, int max_total_len, cudaStream_t s) {
        nvfp4_embed_lookup_sm120(d_token_ids_, weights_.embed_tokens, d_h_buf_, B, true, MUSE_RMS_EPS, s);
        muse_rmsnorm_sm120(d_h_buf_, weights_.layers[0].in_ln_w, d_norm_buf_, B, MUSE_HIDDEN, MUSE_RMS_EPS, true, s);

        const bool use_w4a16_mlp = (mlp_act_quant_ == MAGNON_MLP_ACT_BF16);
        const bool use_static_is = (mlp_act_quant_ == MAGNON_MLP_ACT_STATIC);

        for (int l = 0; l < MUSE_NUM_LAYERS; ++l) {
            const auto& lw = weights_.layers[l];
            nvfp4_w4a16_linear_sm120(d_norm_buf_, lw.attn_qkvg, d_qkvg_buf_, B, d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s);

            const int gidx = lw.global_idx;
            const int sidx = lw.swa_idx;
            muse_qk_norm_rope_kv_store_sm120(
                d_qkvg_buf_, d_q_buf_, d_positions_, d_req_ids_, d_req_slots_, d_swa_slots_,
                d_kv_page_table_, max_pages_per_req_, d_rope_cos_, d_rope_sin_, rope_table_len_,
                lw.is_global, kv_dtype_, /*direct_swa_ring=*/true,
                lw.is_global ? global_pool_.k_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.k_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.v_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.v_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.k_bf16[gidx] : nullptr,
                lw.is_global ? global_pool_.v_bf16[gidx] : nullptr,
                !lw.is_global ? swa_pool_.k_ring[sidx]   : nullptr,
                !lw.is_global ? swa_pool_.v_ring[sidx]   : nullptr,
                nullptr, nullptr, B, s
            );

            muse_attn_decode_batched_sm120(
                d_q_buf_, d_qkvg_buf_, d_attn_out_buf_,
                B, 1, max_total_len, d_positions_, d_req_slots_, d_swa_slots_,
                lw.is_global, kv_dtype_, /*direct_swa_ring=*/true,
                lw.is_global ? global_pool_.k_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.k_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.v_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.v_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.k_bf16[gidx] : nullptr,
                lw.is_global ? global_pool_.v_bf16[gidx] : nullptr,
                d_kv_page_table_, max_pages_per_req_,
                !lw.is_global ? swa_pool_.k_ring[sidx]   : nullptr,
                !lw.is_global ? swa_pool_.v_ring[sidx]   : nullptr,
                nullptr, nullptr, splitk_scratch_, s
            );

            int attn_o_sk = 0;
            nvfp4_w4a16_linear_sm120(
                d_attn_out_buf_, lw.attn_o, d_qkvg_buf_, B,
                d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                false, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP, &attn_o_sk
            );

            const __nv_bfloat16* next_ln_w = (l + 1 < MUSE_NUM_LAYERS) ? weights_.layers[l + 1].in_ln_w : weights_.final_norm_w;
            run_mlp_block(
                ctx, lw, d_h_buf_, d_qkvg_buf_, d_norm_buf_, next_ln_w, (l + 1 < MUSE_NUM_LAYERS),
                B, use_w4a16_mlp, use_static_is, s, attn_o_sk
            );

            // If DFlash2 is loaded (auto-bypass mode), still keep Draft KV in sync so returning to B<=8 stays lossless!
            if (draft_w_.loaded) {
                int aidx = aux_index_for_layer(l);
                if (aidx >= 0) muse_df_capture_aux_sm120(d_h_buf_, d_aux_cat_, 0, B, aidx, s);
            }
        }

        if (draft_w_.loaded) {
            // Update Draft KV with all B newly committed single tokens (d_accept_lens = nullptr -> write all)
            // Note: B reqs with 1 token each -> use d_ones_b_ as accept_lens = 1 so each req writes to its own swa_slot[b]!
            project_aux_to_draft_kv(ctx, d_positions_, d_ones_b_, B, 1, s);
        }

        nvfp4_w4a16_linear_sm120(
            d_norm_buf_, weights_.lm_head, d_logits_buf_, B,
            d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
            true, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP
        );
        muse_sample_batch_sm120(d_logits_buf_, d_sampling_cfg_, d_step_ctrs_, d_sample_out_, B, MUSE_VOCAB, s);
    }

    // Static-shape W=16 Official DFlash2 Draft -> Target Verify -> Lossless Accept -> SWA & Draft KV Commit!
    // 100% GPU-resident, ZERO CPU-GPU sync, 100% CUDA Graph capturable!
    void launch_dflash2_w16_step(EngineContext& ctx, int B, int max_total_len, cudaStream_t s) {
        const int BW = B * MUSE_DF_BLOCK_SIZE;
        const int B15 = B * 15;

        // ---------------- PHASE 1: DFlash2 5L Draft (block_size = 16) ----------------
        muse_df_build_query_inputs_sm120(d_token_ids_, d_positions_, d_df_in_ids_, d_df_pos_, d_df_req_ids_, B, s);
        // Raw target embed_tokens WITHOUT embed_norm (verified AL=4.45 vs 2.88!)
        nvfp4_embed_lookup_sm120(d_df_in_ids_, weights_.embed_tokens, d_h_buf_, BW, /*apply_embed_norm=*/false, MUSE_RMS_EPS, s);

        for (int l = 0; l < MUSE_DF_NUM_LAYERS; ++l) {
            const auto& dl = draft_w_.layers[l];

            // 1. Attention sub-block: input_ln -> attn_conv_prepare -> QKV -> QK-Norm+RoPE -> Non-Causal GQA-4 Attn -> O -> attn_conv_finish+res
            muse_rmsnorm_sm120(d_h_buf_, dl.in_ln_w, d_norm_buf_, BW, MUSE_HIDDEN, MUSE_RMS_EPS, false, s);
            ctx.backend->linear_bf16(d_norm_buf_, dl.attn_conv_proj, d_df_conv_coef_, BW, ctx.streams, s);
            muse_df_grouped_conv_prepare_sm120(d_norm_buf_, d_df_conv_coef_, dl.attn_conv_base, d_df_conv_tmp_, B, s);

            nvfp4_w4a16_linear_sm120(d_df_conv_tmp_, dl.attn_qkv, d_qkvg_buf_, BW, d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s);
            muse_df_qkv_norm_rope_sm120(
                d_qkvg_buf_, dl.q_norm_w, dl.k_norm_w, d_df_pos_,
                d_rope_cos_, d_rope_sin_, rope_table_len_,
                d_q_buf_, d_df_k_cur_, d_df_v_cur_, BW, s
            );
            muse_df_attn_noncausal_sm120(
                d_q_buf_, d_df_k_cur_, d_df_v_cur_,
                draft_pool_.k_ring[l], draft_pool_.v_ring[l],
                d_positions_, d_swa_slots_, d_attn_out_buf_, B, s
            );
            nvfp4_w4a16_linear_sm120(d_attn_out_buf_, dl.attn_o, d_df_conv_tmp_, BW, d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s);
            muse_df_grouped_conv_finish_add_sm120(d_df_conv_tmp_, d_df_conv_coef_, dl.attn_conv_base, d_h_buf_, B, s);

            // 2. MLP sub-block: post_ln -> mlp_conv_prepare -> W4A16 SwiGLU -> down -> mlp_conv_finish+res
            muse_rmsnorm_sm120(d_h_buf_, dl.post_ln_w, d_norm_buf_, BW, MUSE_HIDDEN, MUSE_RMS_EPS, false, s);
            ctx.backend->linear_bf16(d_norm_buf_, dl.mlp_conv_proj, d_df_conv_coef_, BW, ctx.streams, s);
            muse_df_grouped_conv_prepare_sm120(d_norm_buf_, d_df_conv_coef_, dl.mlp_conv_base, d_df_conv_tmp_, B, s);

            nvfp4_w4a16_linear_sm120(d_df_conv_tmp_, dl.mlp_gu, d_mlp_gu_buf_, BW, d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s);
            muse_swiglu_quant_sm120(d_mlp_gu_buf_, nullptr, false, d_mlp_mid_bf16_, nullptr, nullptr, nullptr, nullptr, nullptr, BW, MUSE_INTERMEDIATE, s);
            nvfp4_w4a16_linear_sm120(d_mlp_mid_bf16_, dl.mlp_down, d_df_conv_tmp_, BW, d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s);
            muse_df_grouped_conv_finish_add_sm120(d_df_conv_tmp_, d_df_conv_coef_, dl.mlp_conv_base, d_h_buf_, B, s);
        }

        // Draft norm + slice positions [1..15] + shared target lm_head (raw unscaled unary logits:
        // official Muse-Glimmer-1.5 DFlash2 uses output_multiplier=1.0, softcap=None!) + CandidateSelector!
        muse_rmsnorm_sm120(d_h_buf_, draft_w_.norm_w, d_norm_buf_, BW, MUSE_HIDDEN, MUSE_RMS_EPS, false, s);
        muse_df_slice_15_sm120(d_norm_buf_, d_df_sample_h_, B, MUSE_HIDDEN, s);

        nvfp4_w4a16_linear_sm120(
            d_df_sample_h_, weights_.lm_head, d_logits_buf_, B15,
            d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
            /*apply_lm_softcap=*/false
        );
        muse_df_topk16_sm120(d_logits_buf_, d_df_unary_v_, d_df_cand_ids_, B15, MUSE_VOCAB, s);
        ctx.backend->linear_bf16(d_df_sample_h_, draft_w_.sel_hidden_proj, d_df_sel_h_, B15, ctx.streams, s);
        muse_df_candidate_select_sm120(
            d_token_ids_, d_df_unary_v_, d_df_cand_ids_, d_df_sel_h_,
            draft_w_.sel_pred_cb, draft_w_.sel_succ_cb,
            d_sampling_cfg_, d_positions_,
            d_df_draft_tokens_, d_df_q_probs_, B, s
        );

        // ---------------- PHASE 2: Target 52L W=16 Verify Forward ----------------
        nvfp4_embed_lookup_sm120(d_df_draft_tokens_, weights_.embed_tokens, d_h_buf_, BW, /*apply_embed_norm=*/true, MUSE_RMS_EPS, s);
        muse_rmsnorm_sm120(d_h_buf_, weights_.layers[0].in_ln_w, d_norm_buf_, BW, MUSE_HIDDEN, MUSE_RMS_EPS, true, s);

        const bool use_w4a16_mlp = (mlp_act_quant_ == MAGNON_MLP_ACT_BF16);
        const bool use_static_is = (mlp_act_quant_ == MAGNON_MLP_ACT_STATIC);
        const size_t swa_ver_layer_bytes = static_cast<size_t>(BW) * 2 * 128 * (swa_pool_.is_fp8 ? 1ULL : 2ULL);
        bool next_norm_is_fp8 = false;

        for (int l = 0; l < MUSE_NUM_LAYERS; ++l) {
            const auto& lw = weights_.layers[l];
            nvfp4_w4a16_linear_sm120(
                d_norm_buf_, lw.attn_qkvg, d_qkvg_buf_, BW, d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                false, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP, nullptr, nullptr, nullptr, false,
                next_norm_is_fp8 ? reinterpret_cast<const uint8_t*>(d_norm_buf_) : nullptr,
                next_norm_is_fp8 ? d_attn_o_row_inv_ : nullptr
            );

            const int gidx = lw.global_idx;
            const int sidx = lw.swa_idx;
            void* swa_k_cur = (!lw.is_global) ? (reinterpret_cast<uint8_t*>(d_swa_k_verify_all_) + static_cast<size_t>(sidx) * swa_ver_layer_bytes) : nullptr;
            void* swa_v_cur = (!lw.is_global) ? (reinterpret_cast<uint8_t*>(d_swa_v_verify_all_) + static_cast<size_t>(sidx) * swa_ver_layer_bytes) : nullptr;

            // SWA writes into staging (direct_swa_ring=false) so untouched 2048 ring is NEVER corrupted before accept_len!
            muse_qk_norm_rope_kv_store_sm120(
                d_qkvg_buf_, d_q_buf_, d_df_pos_, d_df_req_ids_, d_req_slots_, d_swa_slots_,
                d_kv_page_table_, max_pages_per_req_, d_rope_cos_, d_rope_sin_, rope_table_len_,
                lw.is_global, kv_dtype_, /*direct_swa_ring=*/false,
                lw.is_global ? global_pool_.k_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.k_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.v_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.v_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.k_bf16[gidx] : nullptr,
                lw.is_global ? global_pool_.v_bf16[gidx] : nullptr,
                nullptr, nullptr, swa_k_cur, swa_v_cur,
                BW, s
            );

            muse_attn_decode_batched_sm120(
                d_q_buf_, d_qkvg_buf_, d_attn_out_buf_,
                B, MUSE_DF_BLOCK_SIZE, max_total_len,
                d_positions_, d_req_slots_, d_swa_slots_,
                lw.is_global, kv_dtype_, /*direct_swa_ring=*/false,
                lw.is_global ? global_pool_.k_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.k_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.v_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.v_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.k_bf16[gidx] : nullptr,
                lw.is_global ? global_pool_.v_bf16[gidx] : nullptr,
                d_kv_page_table_, max_pages_per_req_,
                !lw.is_global ? swa_pool_.k_ring[sidx]   : nullptr,
                !lw.is_global ? swa_pool_.v_ring[sidx]   : nullptr,
                swa_k_cur, swa_v_cur, splitk_scratch_, s
            );

            int attn_o_sk = 0;
            bool attn_o_needs_rs = false;
            nvfp4_w4a16_linear_sm120(
                d_attn_out_buf_, lw.attn_o, d_qkvg_buf_, BW,
                d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                false, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP, &attn_o_sk,
                d_attn_o_row_inv_, &attn_o_needs_rs, /*is_mlp=*/false
            );

            const __nv_bfloat16* next_ln_w = (l + 1 < MUSE_NUM_LAYERS) ? weights_.layers[l + 1].in_ln_w : weights_.final_norm_w;
            next_norm_is_fp8 = false;
            run_mlp_block(
                ctx, lw, d_h_buf_, d_qkvg_buf_, d_norm_buf_, next_ln_w, (l + 1 < MUSE_NUM_LAYERS),
                BW, use_w4a16_mlp, use_static_is, s, attn_o_sk,
                d_attn_o_row_inv_, attn_o_needs_rs,
                (l + 1 < MUSE_NUM_LAYERS) ? &next_norm_is_fp8 : nullptr
            );

            int aidx = aux_index_for_layer(l);
            if (aidx >= 0) muse_df_capture_aux_sm120(d_h_buf_, d_aux_cat_, 0, BW, aidx, s);
        }

        // ---------------- PHASE 3: Target LM Head + Lossless Verify + Rollback Commit ----------------
        nvfp4_w4a16_linear_sm120(
            d_norm_buf_, weights_.lm_head, d_logits_buf_, BW,
            d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
            true, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP
        );

        muse_verify_w16_batch_sm120(
            d_logits_buf_, d_df_draft_tokens_, d_df_cand_ids_, d_df_q_probs_,
            d_sampling_cfg_, d_positions_, d_accept_lens_, d_verify_out_,
            d_tmp_pred_ids_, d_tmp_acc_flags_, d_tmp_acc_lps_, d_tmp_top_ids_, d_tmp_top_lps_,
            B, MUSE_VOCAB, s
        );

        // Commit ONLY accepted tokens [0 .. d_accept_lens[b]-1] into Target SWA-2048 ring (39 layers)!
        muse_commit_swa_verify_all_sm120(
            d_swa_k_verify_all_, d_swa_v_verify_all_,
            swa_pool_.d_k_rings, swa_pool_.d_v_rings,
            d_swa_slots_, d_positions_, d_accept_lens_,
            B, MUSE_DF_BLOCK_SIZE, swa_pool_.is_fp8, s
        );

        // Append ONLY accepted tokens [0 .. d_accept_lens[b]-1] into DFlash2 5L SWA-2048 ring!
        project_aux_to_draft_kv(ctx, d_df_pos_, d_accept_lens_, B, MUSE_DF_BLOCK_SIZE, s);
    }

    void run_mlp_block(
        EngineContext& ctx,
        const MuseLayerWeights& lw,
        __nv_bfloat16* residual,
        const __nv_bfloat16* attn_o,
        __nv_bfloat16* next_norm_out,
        const __nv_bfloat16* next_ln_w,
        bool next_plus_one,
        int M,
        bool use_w4a16_mlp,
        bool use_static_is,
        cudaStream_t s,
        int attn_o_deferred_sk = 0,
        const float* attn_o_row_scale = nullptr,
        bool attn_o_needs_rs = false,
        bool* out_next_norm_is_fp8 = nullptr
    ) {
        if (out_next_norm_is_fp8) *out_next_norm_is_fp8 = false;
        const float* gu_static_is = use_static_is ? lw.mlp_gu.input_scale   : nullptr;
        const float* dn_static_is = use_static_is ? lw.mlp_down.input_scale : nullptr;
        const float* sk_ws = reinterpret_cast<const float*>(ctx.streams.cublaslt_workspace);

        for (int m0 = 0; m0 < M; m0 += mlp_tile_m_) {
            const int mc = std::min(mlp_tile_m_, M - m0);
            __nv_bfloat16* res_tile      = residual      + static_cast<int64_t>(m0) * MUSE_HIDDEN;
            const __nv_bfloat16* ao_tile = attn_o        + static_cast<int64_t>(m0) * MUSE_HIDDEN;
            __nv_bfloat16* nxt_tile      = next_norm_out + static_cast<int64_t>(m0) * MUSE_HIDDEN;
            const float*   ao_rs_tile    = (attn_o_needs_rs && attn_o_row_scale) ? (attn_o_row_scale + m0) : nullptr;
            const int ao_sk = (m0 == 0 && mc == M) ? attn_o_deferred_sk : 0;

            if (use_w4a16_mlp) {
                // SM89 Single-Pass SMEM FP8 Activation Fusion: eliminates 100% of quant_bf16_rows_to_fp8
                // AND eliminates 164 MB d_mlp_mid_bf16_ + 54 MB d_pre_ffn_bf16_ HBM round-trips!
                const bool sm89_fuse_mlp_fp8 = !is_sm120_ && ((mc & 15) == 0) && (
                    (mc > sm89_max_fused_m_ && sm89_pf8_mode_ >= 1) ||
                    (mc >= sm89_w4a8_min_m_ && mc <= sm89_max_fused_m_ && sm89_w4a8_en_)
                );
                const bool sm89_fuse_next_fp8 = !is_sm120_ && (out_next_norm_is_fp8 != nullptr) &&
                    (m0 == 0 && mc == M) && ((mc & 15) == 0) && (next_ln_w != nullptr) && (
                        (mc > sm89_max_fused_m_ && sm89_pf8_mode_ >= 2) ||
                        (mc >= sm89_w4a8_min_m_ && mc <= sm89_max_fused_m_ && sm89_w4a8_en_)
                    );

                uint8_t* pre_ffn_fp8 = sm89_fuse_mlp_fp8 ? reinterpret_cast<uint8_t*>(d_pre_ffn_bf16_) : nullptr;
                float*   pre_ffn_s   = sm89_fuse_mlp_fp8 ? d_act_row_inv_ : nullptr;
                muse_post_attn_res_pre_ffn_sm120(
                    res_tile, ao_tile, lw.post_attn_ln_w, lw.pre_ffn_ln_w,
                    sm89_fuse_mlp_fp8 ? nullptr : d_pre_ffn_bf16_,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    mc, MUSE_HIDDEN, s,
                    ao_sk > 1 ? sk_ws : nullptr, ao_sk, lw.attn_o.h_weight_scale2,
                    ao_rs_tile, ao_rs_tile != nullptr,
                    pre_ffn_fp8, pre_ffn_s
                );
                bool gu_needs_rs = false;
                nvfp4_w4a16_linear_sm120(
                    d_pre_ffn_bf16_, lw.mlp_gu, d_mlp_gu_buf_, mc,
                    d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                    false, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP, nullptr,
                    d_act_row_inv_, &gu_needs_rs, /*is_mlp=*/true,
                    pre_ffn_fp8, pre_ffn_s
                );
                uint8_t* mlp_mid_fp8 = sm89_fuse_mlp_fp8 ? reinterpret_cast<uint8_t*>(d_mlp_mid_bf16_) : nullptr;
                float*   mlp_mid_s   = sm89_fuse_mlp_fp8 ? d_act_row_inv2_ : nullptr;
                muse_swiglu_quant_sm120(
                    d_mlp_gu_buf_, d_act_row_inv_, gu_needs_rs,
                    sm89_fuse_mlp_fp8 ? nullptr : d_mlp_mid_bf16_,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    mc, MUSE_INTERMEDIATE, s,
                    mlp_mid_fp8, mlp_mid_s
                );
                int dn_sk = 0;
                bool dn_needs_rs = false;
                nvfp4_w4a16_linear_sm120(
                    d_mlp_mid_bf16_, lw.mlp_down, d_down_buf_, mc,
                    d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                    false, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP, &dn_sk,
                    d_act_row_inv2_, &dn_needs_rs, /*is_mlp=*/true,
                    mlp_mid_fp8, mlp_mid_s
                );
                muse_post_ffn_res_next_ln_sm120(
                    res_tile, d_down_buf_, d_act_row_inv2_, dn_needs_rs,
                    lw.post_ffn_ln_w, next_ln_w, next_plus_one,
                    sm89_fuse_next_fp8 ? nullptr : nxt_tile,
                    mc, MUSE_HIDDEN, s,
                    dn_sk > 1 ? sk_ws : nullptr, dn_sk, lw.mlp_down.h_weight_scale2,
                    sm89_fuse_next_fp8 ? reinterpret_cast<uint8_t*>(nxt_tile) : nullptr,
                    sm89_fuse_next_fp8 ? d_attn_o_row_inv_ : nullptr
                );
                if (sm89_fuse_next_fp8) *out_next_norm_is_fp8 = true;
            } else {
                const bool need_swiz = (mc > 32);
                muse_post_attn_res_pre_ffn_sm120(
                    res_tile, ao_tile, lw.post_attn_ln_w, lw.pre_ffn_ln_w,
                    nullptr, d_act_qdata_,
                    need_swiz ? nullptr : d_act_sf_lin_,
                    need_swiz ? d_act_sf_swiz_ : nullptr,
                    d_act_row_inv_, gu_static_is, mc, MUSE_HIDDEN, s,
                    ao_sk > 1 ? sk_ws : nullptr, ao_sk, lw.attn_o.h_weight_scale2
                );
                bool gu_needs_rs = false;
                nvfp4_w4a4_linear_sm120(d_act_qdata_, d_act_sf_lin_, d_act_sf_swiz_, d_act_row_inv_, lw.mlp_gu, d_mlp_gu_buf_, mc, &gu_needs_rs, ctx.streams, s);
                muse_swiglu_quant_sm120(
                    d_mlp_gu_buf_, d_act_row_inv_, gu_needs_rs,
                    nullptr, d_act_qdata_,
                    need_swiz ? nullptr : d_act_sf_lin_,
                    need_swiz ? d_act_sf_swiz_ : nullptr,
                    d_act_row_inv2_, dn_static_is, mc, MUSE_INTERMEDIATE, s
                );
                bool dn_needs_rs = false;
                int dn_sk = 0;
                nvfp4_w4a4_linear_sm120(
                    d_act_qdata_, d_act_sf_lin_, d_act_sf_swiz_, d_act_row_inv2_,
                    lw.mlp_down, d_down_buf_, mc, &dn_needs_rs, ctx.streams, s, &dn_sk
                );
                muse_post_ffn_res_next_ln_sm120(
                    res_tile, d_down_buf_, d_act_row_inv2_, dn_needs_rs, lw.post_ffn_ln_w, next_ln_w, next_plus_one, nxt_tile,
                    mc, MUSE_HIDDEN, s,
                    dn_sk > 1 ? sk_ws : nullptr, dn_sk, lw.mlp_down.h_weight_scale2
                );
            }
        }
    }

    void run_prefill_single_chunk(
        EngineContext& ctx,
        int T, int past_len, int req_slot, int swa_slot,
        bool update_draft_kv,
        const int32_t* d_vis_indices,
        const __nv_bfloat16* d_vis_embeds,
        cudaStream_t s
    ) {
        nvfp4_embed_lookup_sm120(d_token_ids_, weights_.embed_tokens, d_h_buf_, T, true, MUSE_RMS_EPS, s);
        if (d_vis_indices && d_vis_embeds) {
            muse_splice_vision_embeds_sm120(d_h_buf_, d_token_ids_, d_vis_indices, d_vis_embeds, T, MUSE_HIDDEN, s);
        }
        muse_rmsnorm_sm120(d_h_buf_, weights_.layers[0].in_ln_w, d_norm_buf_, T, MUSE_HIDDEN, MUSE_RMS_EPS, true, s);

        const bool use_w4a16_mlp = (mlp_act_quant_ == MAGNON_MLP_ACT_BF16);
        const bool use_static_is = (mlp_act_quant_ == MAGNON_MLP_ACT_STATIC);
        const int32_t* pt_row = d_kv_page_table_ + static_cast<int64_t>(req_slot) * max_pages_per_req_;

        const int commit_cnt = std::min(T, MUSE_SWA_WINDOW);
        const int commit_src = T - commit_cnt;
        const int commit_pos = past_len + commit_src;
        bool next_norm_is_fp8 = false;

        for (int l = 0; l < MUSE_NUM_LAYERS; ++l) {
            const auto& lw = weights_.layers[l];
            nvfp4_w4a16_linear_sm120(
                d_norm_buf_, lw.attn_qkvg, d_qkvg_buf_, T, d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                false, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP, nullptr, nullptr, nullptr, false,
                next_norm_is_fp8 ? reinterpret_cast<const uint8_t*>(d_norm_buf_) : nullptr,
                next_norm_is_fp8 ? d_attn_o_row_inv_ : nullptr
            );

            const int gidx = lw.global_idx;
            const int sidx = lw.swa_idx;
            muse_qk_norm_rope_kv_store_sm120(
                d_qkvg_buf_, d_q_buf_, d_positions_, nullptr, d_req_slots_, d_swa_slots_,
                d_kv_page_table_, max_pages_per_req_, d_rope_cos_, d_rope_sin_, rope_table_len_,
                lw.is_global, kv_dtype_, /*direct_swa_ring=*/false,
                lw.is_global ? global_pool_.k_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.k_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.v_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.v_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.k_bf16[gidx] : nullptr,
                lw.is_global ? global_pool_.v_bf16[gidx] : nullptr,
                nullptr, nullptr,
                !lw.is_global ? d_swa_k_chunk_ : nullptr,
                !lw.is_global ? d_swa_v_chunk_ : nullptr,
                T, s
            );

            muse_attn_prefill_sm120(
                d_q_buf_, d_qkvg_buf_, d_attn_out_buf_,
                T, past_len, lw.is_global, kv_dtype_,
                lw.is_global ? global_pool_.k_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.k_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.v_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.v_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.k_bf16[gidx] : nullptr,
                lw.is_global ? global_pool_.v_bf16[gidx] : nullptr,
                pt_row,
                !lw.is_global ? swa_pool_.k_ring[sidx]   : nullptr,
                !lw.is_global ? swa_pool_.v_ring[sidx]   : nullptr,
                swa_slot,
                !lw.is_global ? d_swa_k_chunk_           : nullptr,
                !lw.is_global ? d_swa_v_chunk_           : nullptr,
                s
            );

            if (!lw.is_global) {
                muse_commit_swa_tail_sm120(
                    d_swa_k_chunk_, d_swa_v_chunk_,
                    swa_pool_.k_ring[sidx], swa_pool_.v_ring[sidx],
                    swa_slot, commit_src, commit_pos, commit_cnt,
                    swa_pool_.is_fp8, s
                );
            }

            int attn_o_sk = 0;
            bool attn_o_needs_rs = false;
            nvfp4_w4a16_linear_sm120(
                d_attn_out_buf_, lw.attn_o, d_qkvg_buf_, T,
                d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                false, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP, &attn_o_sk,
                d_attn_o_row_inv_, &attn_o_needs_rs, /*is_mlp=*/false
            );

            const __nv_bfloat16* next_ln_w = (l + 1 < MUSE_NUM_LAYERS) ? weights_.layers[l + 1].in_ln_w : weights_.final_norm_w;
            next_norm_is_fp8 = false;
            run_mlp_block(
                ctx, lw, d_h_buf_, d_qkvg_buf_, d_norm_buf_, next_ln_w, (l + 1 < MUSE_NUM_LAYERS),
                T, use_w4a16_mlp, use_static_is, s, attn_o_sk,
                d_attn_o_row_inv_, attn_o_needs_rs,
                (l + 1 < MUSE_NUM_LAYERS) ? &next_norm_is_fp8 : nullptr
            );

            if (update_draft_kv && draft_w_.loaded) {
                int aidx = aux_index_for_layer(l);
                if (aidx >= 0) muse_df_capture_aux_sm120(d_h_buf_, d_aux_cat_, commit_src, commit_cnt, aidx, s);
            }
        }

        if (update_draft_kv && draft_w_.loaded) {
            project_aux_to_draft_kv(ctx, d_positions_ + commit_src, nullptr, 1, commit_cnt, s);
        }
    }

    // Concurrent Ragged Batched Short Prefill: packs `batch_n` requests (`total_T` tokens total)
    // into a single 52-layer forward pass + single batched LM-head & sampler!
    void run_prefill_ragged_batch(
        EngineContext& ctx,
        const MagnonPrefillReq* reqs,
        int batch_n,
        int total_T,
        MagnonStepResult* out_results,
        cudaStream_t s
    ) {
        h_toks_b_.resize(total_T);
        h_pos_b_.resize(total_T);
        h_req_ids_b_.resize(total_T);
        h_rslots_b_.resize(batch_n);
        h_sslots_b_.resize(batch_n);

        std::vector<int> tok_off(batch_n);
        std::vector<int> tok_len(batch_n);
        std::vector<int> past_len(batch_n);

        int cursor = 0;
        for (int b = 0; b < batch_n; ++b) {
            const auto& req = reqs[b];
            std::memset(&out_results[b], 0, sizeof(MagnonStepResult));
            out_results[b].req_slot = req.req_slot;

            const int T_b = req.num_new_tokens;
            const int past_b = req.cached_prefix_len;
            const int end_pos = past_b + T_b;
            const int num_pages = (end_pos + MUSE_PAGE_SIZE - 1) / MUSE_PAGE_SIZE;
            sync_page_table(req.req_slot, req.kv_page_indices, num_pages, true, s);

            tok_off[b]     = cursor;
            tok_len[b]     = T_b;
            past_len[b]    = past_b;
            h_rslots_b_[b] = req.req_slot;
            h_sslots_b_[b] = req.mamba_slot;

            for (int i = 0; i < T_b; ++i) {
                h_toks_b_[cursor + i]    = req.token_ids[i];
                h_pos_b_[cursor + i]     = past_b + i;
                h_req_ids_b_[cursor + i] = b;
            }
            cursor += T_b;
        }

        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_toks_b_.data(),    static_cast<size_t>(total_T) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_positions_, h_pos_b_.data(),     static_cast<size_t>(total_T) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_req_ids_,   h_req_ids_b_.data(), static_cast<size_t>(total_T) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_req_slots_, h_rslots_b_.data(),  static_cast<size_t>(batch_n) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_swa_slots_, h_sslots_b_.data(),  static_cast<size_t>(batch_n) * sizeof(int32_t), cudaMemcpyHostToDevice, s));

        nvfp4_embed_lookup_sm120(d_token_ids_, weights_.embed_tokens, d_h_buf_, total_T, true, MUSE_RMS_EPS, s);
        muse_rmsnorm_sm120(d_h_buf_, weights_.layers[0].in_ln_w, d_norm_buf_, total_T, MUSE_HIDDEN, MUSE_RMS_EPS, true, s);

        const bool use_w4a16_mlp = (mlp_act_quant_ == MAGNON_MLP_ACT_BF16);
        const bool use_static_is = (mlp_act_quant_ == MAGNON_MLP_ACT_STATIC);
        const size_t swa_elem_bytes = swa_pool_.is_fp8 ? 1ULL : 2ULL;
        bool next_norm_is_fp8 = false;

        for (int l = 0; l < MUSE_NUM_LAYERS; ++l) {
            const auto& lw = weights_.layers[l];
            nvfp4_w4a16_linear_sm120(
                d_norm_buf_, lw.attn_qkvg, d_qkvg_buf_, total_T, d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                false, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP, nullptr, nullptr, nullptr, false,
                next_norm_is_fp8 ? reinterpret_cast<const uint8_t*>(d_norm_buf_) : nullptr,
                next_norm_is_fp8 ? d_attn_o_row_inv_ : nullptr
            );

            const int gidx = lw.global_idx;
            const int sidx = lw.swa_idx;
            muse_qk_norm_rope_kv_store_sm120(
                d_qkvg_buf_, d_q_buf_, d_positions_, d_req_ids_, d_req_slots_, d_swa_slots_,
                d_kv_page_table_, max_pages_per_req_, d_rope_cos_, d_rope_sin_, rope_table_len_,
                lw.is_global, kv_dtype_, /*direct_swa_ring=*/false,
                lw.is_global ? global_pool_.k_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.k_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.v_fp4[gidx]  : nullptr,
                lw.is_global ? global_pool_.v_sf[gidx]   : nullptr,
                lw.is_global ? global_pool_.k_bf16[gidx] : nullptr,
                lw.is_global ? global_pool_.v_bf16[gidx] : nullptr,
                nullptr, nullptr,
                !lw.is_global ? d_swa_k_chunk_ : nullptr,
                !lw.is_global ? d_swa_v_chunk_ : nullptr,
                total_T, s
            );

            for (int b = 0; b < batch_n; ++b) {
                const int off    = tok_off[b];
                const int T_b    = tok_len[b];
                const int past_b = past_len[b];
                const int32_t* pt_row = d_kv_page_table_ + static_cast<int64_t>(h_rslots_b_[b]) * max_pages_per_req_;
                const void* swa_k_b = !lw.is_global
                    ? (reinterpret_cast<const uint8_t*>(d_swa_k_chunk_) + static_cast<size_t>(off) * 2 * 128 * swa_elem_bytes)
                    : nullptr;
                const void* swa_v_b = !lw.is_global
                    ? (reinterpret_cast<const uint8_t*>(d_swa_v_chunk_) + static_cast<size_t>(off) * 2 * 128 * swa_elem_bytes)
                    : nullptr;

                muse_attn_prefill_sm120(
                    d_q_buf_        + static_cast<size_t>(off) * 4096,
                    d_qkvg_buf_     + static_cast<size_t>(off) * MUSE_QKVG_OUT,
                    d_attn_out_buf_ + static_cast<size_t>(off) * 4096,
                    T_b, past_b, lw.is_global, kv_dtype_,
                    lw.is_global ? global_pool_.k_fp4[gidx]  : nullptr,
                    lw.is_global ? global_pool_.k_sf[gidx]   : nullptr,
                    lw.is_global ? global_pool_.v_fp4[gidx]  : nullptr,
                    lw.is_global ? global_pool_.v_sf[gidx]   : nullptr,
                    lw.is_global ? global_pool_.k_bf16[gidx] : nullptr,
                    lw.is_global ? global_pool_.v_bf16[gidx] : nullptr,
                    pt_row,
                    !lw.is_global ? swa_pool_.k_ring[sidx]   : nullptr,
                    !lw.is_global ? swa_pool_.v_ring[sidx]   : nullptr,
                    h_sslots_b_[b],
                    swa_k_b, swa_v_b, s
                );

                if (!lw.is_global) {
                    const int c_cnt = std::min(T_b, MUSE_SWA_WINDOW);
                    const int c_src = off + (T_b - c_cnt);
                    const int c_pos = past_b + (T_b - c_cnt);
                    muse_commit_swa_tail_sm120(
                        d_swa_k_chunk_, d_swa_v_chunk_,
                        swa_pool_.k_ring[sidx], swa_pool_.v_ring[sidx],
                        h_sslots_b_[b], c_src, c_pos, c_cnt,
                        swa_pool_.is_fp8, s
                    );
                }
            }

            int attn_o_sk = 0;
            bool attn_o_needs_rs = false;
            nvfp4_w4a16_linear_sm120(
                d_attn_out_buf_, lw.attn_o, d_qkvg_buf_, total_T,
                d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                false, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP, &attn_o_sk,
                d_attn_o_row_inv_, &attn_o_needs_rs, /*is_mlp=*/false
            );

            const __nv_bfloat16* next_ln_w = (l + 1 < MUSE_NUM_LAYERS) ? weights_.layers[l + 1].in_ln_w : weights_.final_norm_w;
            next_norm_is_fp8 = false;
            run_mlp_block(
                ctx, lw, d_h_buf_, d_qkvg_buf_, d_norm_buf_, next_ln_w, (l + 1 < MUSE_NUM_LAYERS),
                total_T, use_w4a16_mlp, use_static_is, s, attn_o_sk,
                d_attn_o_row_inv_, attn_o_needs_rs,
                (l + 1 < MUSE_NUM_LAYERS) ? &next_norm_is_fp8 : nullptr
            );

            if (draft_w_.loaded) {
                int aidx = aux_index_for_layer(l);
                if (aidx >= 0) muse_df_capture_aux_sm120(d_h_buf_, d_aux_cat_, 0, total_T, aidx, s);
            }
        }

        if (draft_w_.loaded) {
            project_aux_to_draft_kv(ctx, d_positions_, nullptr, 1, total_T, s, d_req_ids_);
        }

        // Batched LM Head + Sampling ONCE for all requests finishing on this chunk!
        std::vector<int> final_b;
        std::vector<int32_t> last_rows;
        h_scfg_b_.clear();
        h_steps_b_.clear();
        final_b.reserve(batch_n);
        last_rows.reserve(batch_n);
        for (int b = 0; b < batch_n; ++b) {
            if (reqs[b].is_final_chunk) {
                final_b.push_back(b);
                last_rows.push_back(tok_off[b] + tok_len[b] - 1);
                h_scfg_b_.push_back(MuseSamplingCfg{
                    reqs[b].sampling.temperature, reqs[b].sampling.top_p, reqs[b].sampling.top_k,
                    reqs[b].sampling.seed, reqs[b].sampling.return_logprobs, reqs[b].sampling.top_logprobs_num
                });
                h_steps_b_.push_back(past_len[b] + tok_len[b]);
            }
        }

        const int num_final = static_cast<int>(final_b.size());
        if (num_final > 0) {
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_vis_idx_buf_, last_rows.data(), static_cast<size_t>(num_final) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            muse_gather_rows_bf16_sm120(d_norm_buf_, d_pre_ffn_bf16_, d_vis_idx_buf_, num_final, MUSE_HIDDEN, s);
            nvfp4_w4a16_linear_sm120(
                d_pre_ffn_bf16_, weights_.lm_head, d_logits_buf_, num_final,
                d_dequant_ws_, dequant_ws_bytes_, ctx.streams, s,
                true, MUSE_LM_OUT_MULT, MUSE_LM_SOFTCAP
            );
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_sampling_cfg_, h_scfg_b_.data(), static_cast<size_t>(num_final) * sizeof(MuseSamplingCfg), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_step_ctrs_,    h_steps_b_.data(), static_cast<size_t>(num_final) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            muse_sample_batch_sm120(d_logits_buf_, d_sampling_cfg_, d_step_ctrs_, d_sample_out_, num_final, MUSE_VOCAB, s);
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(h_sample_out_, d_sample_out_, static_cast<size_t>(num_final) * sizeof(MuseSampleOut), cudaMemcpyDeviceToHost, s));
            MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));

            for (int k = 0; k < num_final; ++k) {
                int b = final_b[k];
                out_results[b].num_accepted        = 1;
                out_results[b].accepted_tokens[0]  = h_sample_out_[k].token_id;
                out_results[b].accepted_logprobs[0]= h_sample_out_[k].logprob;
                if (reqs[b].sampling.return_logprobs) {
                    int tn = std::min(reqs[b].sampling.top_logprobs_num, 16);
                    for (int j = 0; j < tn; ++j) {
                        out_results[b].top_ids[0][j]      = h_sample_out_[k].top_ids[j];
                        out_results[b].top_logprobs[0][j] = h_sample_out_[k].top_logprobs[j];
                    }
                }
            }
        }
    }

    void sync_page_table(int req_slot, const int32_t* host_pages, int num_pages, bool force_full, cudaStream_t s) {
        if (num_pages <= 0) return;
        num_pages = std::min(num_pages, max_pages_per_req_);
        int synced = force_full ? 0 : page_table_synced_len_[req_slot];
        if (synced > num_pages) synced = 0;
        if (num_pages > synced) {
            int32_t* dst = d_kv_page_table_ + static_cast<int64_t>(req_slot) * max_pages_per_req_ + synced;
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                dst, host_pages + synced,
                static_cast<size_t>(num_pages - synced) * sizeof(int32_t),
                cudaMemcpyHostToDevice, s
            ));
            page_table_synced_len_[req_slot] = num_pages;
        }
    }

    void allocate_workspace(EngineContext&) {
        auto alloc_d = [&](void** ptr, size_t bytes) {
            bytes = round_up_p2(static_cast<int64_t>(bytes), 256);
            MAGNON_CUDA_CHECK(cudaMalloc(ptr, bytes));
            ws_allocs_.push_back(*ptr);
            ws_total_bytes_ += bytes;
        };

        mlp_tile_m_ = (total_vram_bytes_ < (36ULL << 30)) ? 2048 : MUSE_MLP_TILE_M_MAX;
        if (const char* env = std::getenv("MAGNON_MLP_TILE_M")) {
            int v = std::atoi(env);
            if (v >= 256 && v <= MUSE_MLP_TILE_M_MAX) mlp_tile_m_ = (v / 128) * 128;
        }
        max_df_batch_ = MUSE_MAX_DF_BATCH;
        if (const char* env = std::getenv("MAGNON_MUSE_MAX_DF_BATCH")) {
            int v = std::atoi(env);
            if (v >= 1 && v <= MUSE_MAX_DF_BATCH) max_df_batch_ = v;
        }
        sm89_pf8_mode_ = []() {
            const char* e = std::getenv("MAGNON_MUSE_PREFILL_FP8");
            return (e && *e) ? std::atoi(e) : 2;
        }();
        sm89_w4a8_en_ = []() {
            const char* e = std::getenv("MAGNON_MUSE_W4A8_MIDM");
            return !(e && e[0] == '0');
        }();
        sm89_w4a8_min_m_ = []() {
            const char* e = std::getenv("MAGNON_MUSE_W4A8_MIN_M");
            if (e && *e) { int v = std::atoi(e); if (v >= 5) return v; }
            return 33;
        }();
        sm89_max_fused_m_ = [&]() {
            const char* e = std::getenv("MAGNON_W4A16_MAX_M");
            if (e && *e) { int v = std::atoi(e); if (v >= 0) return v; }
            return is_sm120_ ? 256 : 512;
        }();

        const size_t T_pad = static_cast<size_t>(max_chunk_tokens_ + 128);
        const size_t MT_pad = static_cast<size_t>(mlp_tile_m_ + 128);
        const size_t max_df_bw = static_cast<size_t>(MUSE_MAX_DF_BATCH * MUSE_DF_BLOCK_SIZE);

        alloc_d(reinterpret_cast<void**>(&d_h_buf_),         T_pad * MUSE_HIDDEN * 2);
        alloc_d(reinterpret_cast<void**>(&d_norm_buf_),      T_pad * MUSE_HIDDEN * 2);
        alloc_d(reinterpret_cast<void**>(&d_qkvg_buf_),      static_cast<size_t>(max_chunk_tokens_) * MUSE_QKVG_OUT * 2);
        alloc_d(reinterpret_cast<void**>(&d_q_buf_),         static_cast<size_t>(max_chunk_tokens_) * 4096 * 2);
        alloc_d(reinterpret_cast<void**>(&d_attn_out_buf_),  static_cast<size_t>(max_chunk_tokens_) * 4096 * 2);
        alloc_d(reinterpret_cast<void**>(&d_mlp_gu_buf_),    MT_pad * (2 * MUSE_INTERMEDIATE) * 2);
        alloc_d(reinterpret_cast<void**>(&d_down_buf_),      MT_pad * MUSE_HIDDEN * 2);
        alloc_d(reinterpret_cast<void**>(&d_pre_ffn_bf16_),  MT_pad * MUSE_HIDDEN * 2);
        alloc_d(reinterpret_cast<void**>(&d_mlp_mid_bf16_),  MT_pad * MUSE_INTERMEDIATE * 2);

        if (is_sm120_) {
            alloc_d(reinterpret_cast<void**>(&d_act_qdata_),    MT_pad * (MUSE_INTERMEDIATE / 2));
            alloc_d(reinterpret_cast<void**>(&d_act_sf_lin_),   MT_pad * (MUSE_INTERMEDIATE / 16));
            alloc_d(reinterpret_cast<void**>(&d_act_sf_swiz_),  nvfp4_swizzled_sf_bytes(mlp_tile_m_, MUSE_INTERMEDIATE));
        }
        alloc_d(reinterpret_cast<void**>(&d_act_row_inv_),    MT_pad * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_act_row_inv2_),   MT_pad * sizeof(float));
        alloc_d(reinterpret_cast<void**>(&d_attn_o_row_inv_), T_pad * sizeof(float));

        dequant_ws_bytes_ = 128ULL * 1024 * 1024;
        alloc_d(reinterpret_cast<void**>(&d_dequant_ws_),    dequant_ws_bytes_);

        alloc_d(&d_swa_k_chunk_, static_cast<size_t>(max_chunk_tokens_) * 2 * 128 * 2);
        alloc_d(&d_swa_v_chunk_, static_cast<size_t>(max_chunk_tokens_) * 2 * 128 * 2);

        // Logits buffer: fits max(max_reqs_, max_df_bw) rows!
        const int logits_rows = std::max(max_reqs_, static_cast<int>(max_df_bw));
        alloc_d(reinterpret_cast<void**>(&d_logits_buf_),      static_cast<size_t>(logits_rows) * MUSE_VOCAB * 2);
        alloc_d(reinterpret_cast<void**>(&d_eval_logits_f32_), static_cast<size_t>(MUSE_VOCAB) * sizeof(float));

        // Split-KV Decode Scratch (max_bw = max(max_reqs_, max_df_bw), max_splits = 32)
        splitk_scratch_.max_bw     = std::max(max_reqs_, static_cast<int>(max_df_bw));
        splitk_scratch_.max_splits = 32;
        size_t sk_o_bytes   = static_cast<size_t>(splitk_scratch_.max_bw) * 2 * splitk_scratch_.max_splits * 16 * 128 * sizeof(float);
        size_t sk_lse_bytes = static_cast<size_t>(splitk_scratch_.max_bw) * 2 * splitk_scratch_.max_splits * 16 * sizeof(float);
        alloc_d(reinterpret_cast<void**>(&splitk_scratch_.partial_o),   sk_o_bytes);
        alloc_d(reinterpret_cast<void**>(&splitk_scratch_.partial_lse), sk_lse_bytes);

        // DFlash2 Scratch (only when DFlash2 loaded!)
        if (draft_w_.loaded) {
            // Aux capture buffer: up to 2048 rows (prefill SWA window) x 33280 BF16 = 136 MB
            alloc_d(reinterpret_cast<void**>(&d_aux_cat_),        static_cast<size_t>(MUSE_SWA_WINDOW) * MUSE_DF_AUX_DIM * 2);
            alloc_d(reinterpret_cast<void**>(&d_df_ctx_h_),       static_cast<size_t>(MUSE_SWA_WINDOW) * MUSE_HIDDEN * 2);
            alloc_d(reinterpret_cast<void**>(&d_df_kv_tmp_),      static_cast<size_t>(MUSE_SWA_WINDOW) * 2048 * 2);

            alloc_d(reinterpret_cast<void**>(&d_df_conv_coef_),   max_df_bw * MUSE_DF_CONV_OUT * 2);
            alloc_d(reinterpret_cast<void**>(&d_df_conv_tmp_),    max_df_bw * MUSE_HIDDEN * 2);
            alloc_d(reinterpret_cast<void**>(&d_df_k_cur_),       max_df_bw * MUSE_DF_KV_HEADS * 128 * 2);
            alloc_d(reinterpret_cast<void**>(&d_df_v_cur_),       max_df_bw * MUSE_DF_KV_HEADS * 128 * 2);
            alloc_d(reinterpret_cast<void**>(&d_df_sample_h_),    static_cast<size_t>(MUSE_MAX_DF_BATCH) * 15 * MUSE_HIDDEN * 2);
            alloc_d(reinterpret_cast<void**>(&d_df_sel_h_),       static_cast<size_t>(MUSE_MAX_DF_BATCH) * 15 * MUSE_DF_SEL_RANK * 2);
            alloc_d(reinterpret_cast<void**>(&d_df_unary_v_),     static_cast<size_t>(MUSE_MAX_DF_BATCH) * 15 * 16 * sizeof(float));
            alloc_d(reinterpret_cast<void**>(&d_df_cand_ids_),    static_cast<size_t>(MUSE_MAX_DF_BATCH) * 15 * 16 * sizeof(int32_t));
            alloc_d(reinterpret_cast<void**>(&d_df_q_probs_),     static_cast<size_t>(MUSE_MAX_DF_BATCH) * 15 * 16 * sizeof(float));

            alloc_d(reinterpret_cast<void**>(&d_df_in_ids_),      max_df_bw * sizeof(int32_t));
            alloc_d(reinterpret_cast<void**>(&d_df_pos_),         max_df_bw * sizeof(int32_t));
            alloc_d(reinterpret_cast<void**>(&d_df_req_ids_),     max_df_bw * sizeof(int32_t));
            alloc_d(reinterpret_cast<void**>(&d_df_draft_tokens_),max_df_bw * sizeof(int32_t));

            // 39-layer SWA verify staging: [39, max_df_bw, 2, 128] (max 5 MB in BF16, 2.5 MB in FP8!)
            size_t swa_ver_bytes = static_cast<size_t>(MUSE_NUM_SWA) * max_df_bw * 2 * 128 * 2;
            alloc_d(&d_swa_k_verify_all_, swa_ver_bytes);
            alloc_d(&d_swa_v_verify_all_, swa_ver_bytes);

            alloc_d(reinterpret_cast<void**>(&d_accept_lens_),    static_cast<size_t>(total_req_slots_) * sizeof(int32_t));
            alloc_d(reinterpret_cast<void**>(&d_verify_out_),     static_cast<size_t>(MUSE_MAX_DF_BATCH) * sizeof(MuseVerifyOut));
            alloc_d(reinterpret_cast<void**>(&d_tmp_pred_ids_),   max_df_bw * sizeof(int32_t));
            alloc_d(reinterpret_cast<void**>(&d_tmp_acc_flags_),  max_df_bw * sizeof(uint8_t));
            alloc_d(reinterpret_cast<void**>(&d_tmp_acc_lps_),    max_df_bw * sizeof(float));
            alloc_d(reinterpret_cast<void**>(&d_tmp_top_ids_),    max_df_bw * 16 * sizeof(int32_t));
            alloc_d(reinterpret_cast<void**>(&d_tmp_top_lps_),    max_df_bw * 16 * sizeof(float));

            alloc_d(reinterpret_cast<void**>(&d_ones_b_),         static_cast<size_t>(total_req_slots_) * sizeof(int32_t));
            std::vector<int32_t> ones(total_req_slots_, 1);
            MAGNON_CUDA_CHECK(cudaMemcpy(d_ones_b_, ones.data(), ones.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            MAGNON_CUDA_CHECK(cudaMallocHost(&h_verify_out_, static_cast<size_t>(MUSE_MAX_DF_BATCH) * sizeof(MuseVerifyOut)));
        }

        // Metadata & Page Table
        alloc_d(reinterpret_cast<void**>(&d_token_ids_),     static_cast<size_t>(max_chunk_tokens_) * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_positions_),     static_cast<size_t>(max_chunk_tokens_) * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_req_ids_),       static_cast<size_t>(max_chunk_tokens_) * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_vis_idx_buf_),   static_cast<size_t>(max_chunk_tokens_) * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_req_slots_),     static_cast<size_t>(total_req_slots_)  * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_swa_slots_),     static_cast<size_t>(total_req_slots_)  * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_step_ctrs_),     static_cast<size_t>(total_req_slots_)  * sizeof(int32_t));
        alloc_d(reinterpret_cast<void**>(&d_sampling_cfg_),  static_cast<size_t>(total_req_slots_)  * sizeof(MuseSamplingCfg));
        alloc_d(reinterpret_cast<void**>(&d_sample_out_),    static_cast<size_t>(total_req_slots_)  * sizeof(MuseSampleOut));
        alloc_d(reinterpret_cast<void**>(&d_kv_page_table_), static_cast<size_t>(total_req_slots_)  * max_pages_per_req_ * sizeof(int32_t));

        MAGNON_CUDA_CHECK(cudaMallocHost(&h_sample_out_, static_cast<size_t>(total_req_slots_) * sizeof(MuseSampleOut)));
        page_table_synced_len_.assign(total_req_slots_, 0);
    }

    void release_hicache() {
        if (hicache_.pinned_bounce)   { cudaFreeHost(hicache_.pinned_bounce); hicache_.pinned_bounce = nullptr; }
        if (hicache_.host_kv_pool)    { munmap(hicache_.host_kv_pool, hicache_.kv_mmap_bytes); hicache_.host_kv_pool = nullptr; }
        if (hicache_.host_mamba_pool) { munmap(hicache_.host_mamba_pool, hicache_.mamba_mmap_bytes); hicache_.host_mamba_pool = nullptr; }
        hicache_ = {};
    }

    void free_all() {
        release_hicache();
        for (auto& kv : graph_cache_) {
            if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
        }
        graph_cache_.clear();
        if (d_vis_scratch_) { cudaFree(d_vis_scratch_); d_vis_scratch_ = nullptr; vis_scratch_cap_ = 0; }
        if (vis_w_.swizzled_sf_arena) { cudaFree(vis_w_.swizzled_sf_arena); vis_w_.swizzled_sf_arena = nullptr; vis_w_.swizzled_sf_bytes = 0; }
        if (d_vis_embeds_buf_) { cudaFree(d_vis_embeds_buf_); d_vis_embeds_buf_ = nullptr; vis_embeds_cap_bytes_ = 0; }
        if (h_verify_out_) { cudaFreeHost(h_verify_out_); h_verify_out_ = nullptr; }
        if (h_sample_out_) { cudaFreeHost(h_sample_out_); h_sample_out_ = nullptr; }
        for (void* p : ws_allocs_) if (p) cudaFree(p);
        ws_allocs_.clear();
        ws_total_bytes_ = 0;
        if (d_rope_cos_) { cudaFree(d_rope_cos_); d_rope_cos_ = nullptr; }
        if (d_rope_sin_) { cudaFree(d_rope_sin_); d_rope_sin_ = nullptr; }
        if (weights_.swizzled_sf_arena) { cudaFree(weights_.swizzled_sf_arena); weights_.swizzled_sf_arena = nullptr; }
        if (swa_pool_.d_k_rings) { cudaFree(swa_pool_.d_k_rings); swa_pool_.d_k_rings = nullptr; }
        if (swa_pool_.d_v_rings) { cudaFree(swa_pool_.d_v_rings); swa_pool_.d_v_rings = nullptr; }
        if (swa_pool_.arena_ptr) { cudaFree(swa_pool_.arena_ptr); swa_pool_.arena_ptr = nullptr; }
        if (draft_pool_.arena_ptr) { cudaFree(draft_pool_.arena_ptr); draft_pool_.arena_ptr = nullptr; }
        if (global_pool_.d_k_fp4)  { cudaFree(global_pool_.d_k_fp4);  global_pool_.d_k_fp4  = nullptr; }
        if (global_pool_.d_k_sf)   { cudaFree(global_pool_.d_k_sf);   global_pool_.d_k_sf   = nullptr; }
        if (global_pool_.d_v_fp4)  { cudaFree(global_pool_.d_v_fp4);  global_pool_.d_v_fp4  = nullptr; }
        if (global_pool_.d_v_sf)   { cudaFree(global_pool_.d_v_sf);   global_pool_.d_v_sf   = nullptr; }
        if (global_pool_.d_k_bf16) { cudaFree(global_pool_.d_k_bf16); global_pool_.d_k_bf16 = nullptr; }
        if (global_pool_.d_v_bf16) { cudaFree(global_pool_.d_v_bf16); global_pool_.d_v_bf16 = nullptr; }
        if (global_pool_.arena_ptr) { cudaFree(global_pool_.arena_ptr); global_pool_.arena_ptr = nullptr; }
    }

    MuseTargetWeights     weights_{};
    MuseDFlash2Weights    draft_w_{};
    MuseVisionWeights     vis_w_{};
    MuseGlobalKvPool      global_pool_{};
    MuseSwaKvPool         swa_pool_{};
    MuseDraftKvPool       draft_pool_{};
    MuseL2HiCache         hicache_{};
    MuseAttnSplitKScratch splitk_scratch_{};

    int  sm_major_          = 12;
    int  sm_minor_          = 0;
    bool is_sm120_          = true;
    int  num_sms_           = 188;
    size_t total_vram_bytes_= 0;
    int  rope_table_len_    = MUSE_ROPE_TABLE_LEN_SM120;

    int  kv_dtype_          = MAGNON_KV_FP4_BLOCK16;
    int  mlp_act_quant_     = MAGNON_MLP_ACT_DYNAMIC;
    int  max_reqs_          = 32;
    int  total_req_slots_   = 34;
    int  max_chunk_tokens_  = 4096;
    int  mlp_tile_m_        = MUSE_MLP_TILE_M_MAX;
    int  max_df_batch_      = MUSE_MAX_DF_BATCH;
    int  sm89_pf8_mode_     = 2;
    bool sm89_w4a8_en_      = true;
    int  sm89_w4a8_min_m_   = 33;
    int  sm89_max_fused_m_  = 128;
    int  max_pages_per_req_ = 65544;
    bool enable_cuda_graph_ = true;

    std::unordered_map<DecodeGraphKey, CapturedDecodeGraph, DecodeGraphKeyHash> graph_cache_;

    float* d_rope_cos_ = nullptr;
    float* d_rope_sin_ = nullptr;

    std::vector<void*> ws_allocs_;
    size_t ws_total_bytes_   = 0;
    size_t dequant_ws_bytes_ = 0;

    __nv_bfloat16* d_h_buf_           = nullptr;
    __nv_bfloat16* d_norm_buf_        = nullptr;
    __nv_bfloat16* d_qkvg_buf_        = nullptr;
    __nv_bfloat16* d_q_buf_           = nullptr;
    __nv_bfloat16* d_attn_out_buf_    = nullptr;
    __nv_bfloat16* d_mlp_gu_buf_      = nullptr;
    __nv_bfloat16* d_down_buf_        = nullptr;
    __nv_bfloat16* d_pre_ffn_bf16_    = nullptr;
    __nv_bfloat16* d_mlp_mid_bf16_    = nullptr;
    __nv_bfloat16* d_dequant_ws_      = nullptr;
    __nv_bfloat16* d_logits_buf_      = nullptr;
    float*         d_eval_logits_f32_ = nullptr;

    uint8_t* d_act_qdata_    = nullptr;
    uint8_t* d_act_sf_lin_   = nullptr;
    uint8_t* d_act_sf_swiz_  = nullptr;
    float*   d_act_row_inv_    = nullptr;
    float*   d_act_row_inv2_   = nullptr;
    float*   d_attn_o_row_inv_ = nullptr;

    void*    d_swa_k_chunk_  = nullptr;
    void*    d_swa_v_chunk_  = nullptr;

    // DFlash2 Buffers
    __nv_bfloat16* d_aux_cat_         = nullptr;
    __nv_bfloat16* d_df_ctx_h_        = nullptr;
    __nv_bfloat16* d_df_kv_tmp_       = nullptr;
    __nv_bfloat16* d_df_conv_coef_    = nullptr;
    __nv_bfloat16* d_df_conv_tmp_     = nullptr;
    __nv_bfloat16* d_df_k_cur_        = nullptr;
    __nv_bfloat16* d_df_v_cur_        = nullptr;
    __nv_bfloat16* d_df_sample_h_     = nullptr;
    __nv_bfloat16* d_df_sel_h_        = nullptr;
    float*         d_df_unary_v_      = nullptr;
    int32_t*       d_df_cand_ids_     = nullptr;
    float*         d_df_q_probs_      = nullptr;
    int32_t*       d_df_in_ids_       = nullptr;
    int32_t*       d_df_pos_          = nullptr;
    int32_t*       d_df_req_ids_      = nullptr;
    int32_t*       d_df_draft_tokens_ = nullptr;
    void*          d_swa_k_verify_all_= nullptr;
    void*          d_swa_v_verify_all_= nullptr;
    int32_t*       d_accept_lens_     = nullptr;
    MuseVerifyOut* d_verify_out_      = nullptr;
    MuseVerifyOut* h_verify_out_      = nullptr;
    int32_t*       d_tmp_pred_ids_    = nullptr;
    uint8_t*       d_tmp_acc_flags_   = nullptr;
    float*         d_tmp_acc_lps_     = nullptr;
    int32_t*       d_tmp_top_ids_     = nullptr;
    float*         d_tmp_top_lps_     = nullptr;
    int32_t*       d_ones_b_          = nullptr;

    int32_t*         d_token_ids_     = nullptr;
    int32_t*         d_positions_     = nullptr;
    int32_t*         d_req_ids_       = nullptr;
    int32_t*         d_vis_idx_buf_   = nullptr;
    __nv_bfloat16*   d_vis_embeds_buf_= nullptr;
    size_t           vis_embeds_cap_bytes_ = 0;
    void*            d_vis_scratch_   = nullptr;
    size_t           vis_scratch_cap_ = 0;
    int32_t*         d_req_slots_     = nullptr;
    int32_t*         d_swa_slots_     = nullptr;
    int32_t*         d_step_ctrs_     = nullptr;
    int32_t*         d_kv_page_table_ = nullptr;
    MuseSamplingCfg* d_sampling_cfg_  = nullptr;
    MuseSampleOut*   d_sample_out_    = nullptr;
    MuseSampleOut*   h_sample_out_    = nullptr;

    std::vector<int32_t>         page_table_synced_len_;
    std::vector<int32_t>         h_pos_scratch_;
    std::vector<int32_t>         h_vis_idx_scratch_;
    std::vector<int32_t>         h_toks_b_;
    std::vector<int32_t>         h_pos_b_;
    std::vector<int32_t>         h_req_ids_b_;
    std::vector<int32_t>         h_rslots_b_;
    std::vector<int32_t>         h_sslots_b_;
    std::vector<MuseSamplingCfg> h_scfg_b_;
    std::vector<int32_t>         h_steps_b_;
};

} // namespace

std::unique_ptr<IModelRuntime> create_muse_glimmer_runtime() {
    return std::make_unique<MuseGlimmerRuntimeAdapter>();
}

} // namespace magnon::runtime
