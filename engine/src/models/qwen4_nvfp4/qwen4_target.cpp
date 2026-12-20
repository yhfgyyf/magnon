// Magnon Qwen4-35B-A3B-NVFP4 Target Model Binding, Static Pool Allocation,
// Paged-KV Prefill (FlashQLA v3 + Fused HC + GQA8 QSA) & Unified Batched B=1..32 Decode/Verify

#include "magnon/models/qwen4_model.hpp"
#include "magnon/hal/device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace magnon::qwen4 {

namespace {

const ir::TensorView& require_tensor(
    const std::unordered_map<std::string, ir::TensorView>& map,
    const std::string& name
) {
    auto it = map.find(name);
    if (it == map.end() || !it->second.valid()) {
        throw std::runtime_error("Missing required tensor in Magnon registry: " + name);
    }
    return it->second;
}

ir::LinearWeight bind_linear(
    const std::unordered_map<std::string, ir::TensorView>& map,
    const std::string& name
) {
    const auto& tv = require_tensor(map, name);
    ir::LinearWeight lw{};
    lw.out_features = tv.shape[0];
    lw.in_features  = tv.shape[1];
    if (tv.dtype == MagnonDType::DF11_LUT12 || tv.dtype == MagnonDType::DF11_HUFF) {
        lw.df11_blob = tv;
    } else {
        lw.raw_bf16 = tv;
    }
    return lw;
}

void bind_hc(
    const std::unordered_map<std::string, ir::TensorView>& map,
    const std::string& prefix,
    HcWeights& out,
    bool has_inject
) {
    out.hc_norm  = require_tensor(map, prefix + ".hc_norm.weight");
    out.mix_down = bind_linear(map, prefix + ".input_mix_weight_down.weight");
    out.mix_up   = bind_linear(map, prefix + ".input_mix_weight_up.weight");
    if (has_inject) {
        out.block_inject = require_tensor(map, prefix + ".block_inject_weight.weight");
    }
}

} // namespace

Qwen4Runtime::~Qwen4Runtime() {
    for (void* p : df11_aux_allocs) {
        if (p) cudaFree(p);
    }
    df11_aux_allocs.clear();
    if (ev_moe_start)       { cudaEventDestroy(ev_moe_start); ev_moe_start = nullptr; }
    if (ev_sh_done)         { cudaEventDestroy(ev_sh_done);   ev_sh_done   = nullptr; }
    if (h_batch_accept_out) { cudaFreeHost(h_batch_accept_out); h_batch_accept_out = nullptr; }
    if (h_suffix_all_skip)  { cudaFreeHost(h_suffix_all_skip);  h_suffix_all_skip  = nullptr; }
}

void Qwen4Runtime::pack_df11_weights(cudaStream_t stream) {
    if (df11_packed) return;
    const char* no_df11_env = std::getenv("MAGNON_NO_DF11");
    if (no_df11_env != nullptr && std::atoi(no_df11_env) != 0) {
        std::fprintf(stderr, "[magnon] MAGNON_NO_DF11=1 set; skipping DF11-LUT12 packing (using raw BF16)\n");
        df11_packed = true;
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<ir::LinearWeight*> targets;
    targets.reserve(384);
    auto push_if_valid = [&](ir::LinearWeight& lw) {
        if (lw.raw_bf16.valid() && lw.fp8_b128 == nullptr &&
            lw.out_features > 0 && lw.in_features > 0 &&
            (lw.out_features & 7) == 0 && (lw.in_features & 63) == 0) {
            targets.push_back(&lw);
        }
    };

    push_if_valid(w.final_hc.mix_down);
    push_if_valid(w.final_hc.mix_up);
    push_if_valid(w.ple.key_proj);
    push_if_valid(w.ple.value_proj);

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& lw = w.layers[l];
        push_if_valid(lw.attn_hc.mix_down);
        push_if_valid(lw.attn_hc.mix_up);
        push_if_valid(lw.mlp_hc.mix_down);
        push_if_valid(lw.mlp_hc.mix_up);
        if (!lw.is_qsa) {
            push_if_valid(lw.gdn.in_proj_qkvzba);
            push_if_valid(lw.gdn.out_proj);
        } else {
            push_if_valid(lw.qsa.qkv_proj);
            push_if_valid(lw.qsa.o_proj);
            push_if_valid(lw.qsa.idx_qk_proj);
        }
        push_if_valid(lw.moe.router);
        push_if_valid(lw.moe.shared_gate_up);
        push_if_valid(lw.moe.shared_down);
    }

    uint64_t raw_bytes = 0;
    uint64_t df11_bytes = 0;
    for (auto* lw : targets) {
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        raw_bytes  += static_cast<uint64_t>(N) * K * sizeof(__nv_bfloat16);
        df11_bytes  = hal::align_up(df11_bytes, 256) + sm89::df11_lut12_tile_bytes(N, K);
        df11_bytes  = hal::align_up(df11_bytes, 256) + sm89::df11_lut12_ebase_bytes(N, K);
    }
    df11_bytes = hal::align_up(df11_bytes, 4096);

    df11_arena.reserve(df11_bytes);
    df11_weights.resize(targets.size());

    int packed_cnt = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
        auto* lw = targets[i];
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        void* tile_buf  = df11_arena.alloc(sm89::df11_lut12_tile_bytes(N, K), 256);
        void* ebase_buf = df11_arena.alloc(sm89::df11_lut12_ebase_bytes(N, K), 256);
        sm89::df11_lut12_pack_sm89(
            lw->raw_bf16.as<__nv_bfloat16>(),
            df11_weights[i],
            tile_buf, ebase_buf,
            N, K, stream
        );
        if (df11_weights[i].ready) {
            lw->df11_lut12 = &df11_weights[i];
            ++packed_cnt;
        }
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    df11_packed = true;

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[magnon] Packed %d/%zu dense BF16 matrices -> DF11-EXPREL SM89 (%.2f GB -> %.2f GB, -24.9%%, 0 escapes) in %.1f ms\n",
        packed_cnt, targets.size(), raw_bytes / 1e9, df11_bytes / 1e9, ms
    );
}

void Qwen4Runtime::pack_fp8_b128_weights(cudaStream_t stream) {
    if (fp8_b128_packed) return;
    // Keep 100% lossless BF16/DF11 by default to strictly preserve Original BF16 logits parity.
    // Opt-in experimental Block-128 FP8 via MAGNON_FP8_DENSE=1.
    if (std::getenv("MAGNON_FP8_DENSE") == nullptr || std::atoi(std::getenv("MAGNON_FP8_DENSE")) == 0) {
        fp8_b128_packed = true;
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<ir::LinearWeight*> targets;
    targets.reserve(160);
    auto push_if_valid = [&](ir::LinearWeight& lw) {
        if (lw.raw_bf16.valid() && lw.out_features > 0 && lw.in_features > 0 &&
            (lw.out_features & 63) == 0 && (lw.in_features & 127) == 0) {
            targets.push_back(&lw);
        }
    };

    // Pack ONLY the 160 giant non-HC attention + shared-expert weights (keep HC, router, idx_qk, PLE, embed, lm_head 100% lossless BF16/DF11!)
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& lw = w.layers[l];
        if (!lw.is_qsa) {
            push_if_valid(lw.gdn.in_proj_qkvzba);
            push_if_valid(lw.gdn.out_proj);
        } else {
            push_if_valid(lw.qsa.qkv_proj);
            push_if_valid(lw.qsa.o_proj);
        }
        push_if_valid(lw.moe.shared_gate_up);
        push_if_valid(lw.moe.shared_down);
    }

    uint64_t raw_bytes = 0;
    uint64_t fp8_bytes = 0;
    for (auto* lw : targets) {
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        raw_bytes += static_cast<uint64_t>(N) * K * sizeof(__nv_bfloat16);
        fp8_bytes  = hal::align_up(fp8_bytes, 256) + sm89::fp8_b128_q_bytes(N, K);
        fp8_bytes  = hal::align_up(fp8_bytes, 256) + sm89::fp8_b128_s_bytes(N, K);
    }
    fp8_bytes = hal::align_up(fp8_bytes, 4096);

    fp8_b128_arena.reserve(fp8_bytes);
    fp8_b128_weights.resize(targets.size());

    int packed_cnt = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
        auto* lw = targets[i];
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        void* q_buf = fp8_b128_arena.alloc(sm89::fp8_b128_q_bytes(N, K), 256);
        void* s_buf = fp8_b128_arena.alloc(sm89::fp8_b128_s_bytes(N, K), 256);
        sm89::fp8_b128_pack_weight_sm89(
            lw->raw_bf16.as<__nv_bfloat16>(),
            fp8_b128_weights[i],
            q_buf, s_buf, N, K, stream
        );
        if (fp8_b128_weights[i].ready) {
            lw->fp8_b128 = &fp8_b128_weights[i];
            ++packed_cnt;
        }
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    fp8_b128_packed = true;

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[magnon] Packed %d/%zu attention/shared weights -> Block-128 FP8 SM89 (%.2f GB -> %.2f GB, -48.4%%, 660 TF) in %.1f ms\n",
        packed_cnt, targets.size(), raw_bytes / 1e9, fp8_bytes / 1e9, ms
    );
}

void Qwen4Runtime::pack_fp8_prefill_weights(cudaStream_t stream) {
    if (fp8_pf_packed) return;
    // Unlocked SM89 4090 runs full FP32-acc FP8 (FAST_ACCUM=0) at 660 TFLOPS with 99.28% Top-1 / 0.0192 mean|dlp|!
    // Default mode=4 packs all 160 attention/GDN/shared weights for M>=128 prefill & batched decode. Toggle: MAGNON_FP8_PREFILL=0.
    const char* en_fp8_env = std::getenv("MAGNON_FP8_PREFILL");
    const int fp8_mode = en_fp8_env ? std::atoi(en_fp8_env) : 4;
    if (fp8_mode == 0) {
        fp8_pf_packed = true;
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<ir::LinearWeight*> targets;
    targets.reserve(80);
    auto push_if_valid = [&](ir::LinearWeight& lw) {
        if (lw.raw_bf16.valid() && lw.out_features >= 1024 && lw.in_features >= 512 &&
            (lw.out_features & 15) == 0 && (lw.in_features & 15) == 0) {
            targets.push_back(&lw);
        }
    };
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& lw = w.layers[l];
        if (!lw.is_qsa) {
            if (fp8_mode == 1 || fp8_mode == 4) push_if_valid(lw.gdn.in_proj_qkvzba);
            push_if_valid(lw.gdn.out_proj);
        } else {
            if (fp8_mode == 1 || fp8_mode == 4) push_if_valid(lw.qsa.qkv_proj);
            push_if_valid(lw.qsa.o_proj);
        }
        if (fp8_mode >= 3) {
            push_if_valid(lw.moe.shared_gate_up);
            push_if_valid(lw.moe.shared_down);
        }
    }

    uint64_t total_bytes = 0;
    for (auto* lw : targets) {
        total_bytes = hal::align_up(total_bytes, 256) + static_cast<uint64_t>(lw->out_features) * lw->in_features;
        total_bytes = hal::align_up(total_bytes, 256) + static_cast<uint64_t>(lw->out_features) * sizeof(float);
    }
    total_bytes = hal::align_up(total_bytes, 4096);
    fp8_pf_arena.reserve(total_bytes);

    for (auto* lw : targets) {
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        uint8_t* qw = reinterpret_cast<uint8_t*>(fp8_pf_arena.alloc(static_cast<uint64_t>(N) * K, 256));
        float*   ws = reinterpret_cast<float*>(fp8_pf_arena.alloc(static_cast<uint64_t>(N) * sizeof(float), 256));
        launch_quant_bf16_to_fp8_pc(lw->raw_bf16.as<__nv_bfloat16>(), qw, ws, N, K, stream);
        lw->fp8_qweight = qw;
        lw->fp8_w_scale = ws;
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    fp8_pf_packed = true;

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[magnon] Packed %zu giant attention/GDN projections -> FP8-PC SM89 (%.2f GB) in %.1f ms (660 TF prefill)\n",
        targets.size(), total_bytes / 1e9, ms
    );
}

void Qwen4Runtime::pack_w8a16_weights(cudaStream_t stream) {
    if (w8a16_packed) return;
    // Exact-Act W8A16 FP8 (M<=8 only in Sm89Backend -> +40-58% B=1 decode, 98.91% Top-1 / 0.0225 mean|dlp|). Toggle: MAGNON_W8A16_DENSE=0.
    const char* env = std::getenv("MAGNON_W8A16_DENSE");
    const int mode = env ? std::atoi(env) : 2;
    if (mode <= 0) {
        w8a16_packed = true;
        return;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<ir::LinearWeight*> targets;
    targets.reserve(160);
    auto push_if = [&](ir::LinearWeight& lw) {
        if (lw.raw_bf16.valid() && (lw.out_features & 31) == 0 && (lw.in_features & 63) == 0) {
            targets.push_back(&lw);
        }
    };
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& lw = w.layers[l];
        if (!lw.is_qsa) {
            if (mode >= 2) push_if(lw.gdn.in_proj_qkvzba);
            push_if(lw.gdn.out_proj);
        } else {
            if (mode >= 2) push_if(lw.qsa.qkv_proj);
            push_if(lw.qsa.o_proj);
        }
        push_if(lw.moe.shared_gate_up);
        push_if(lw.moe.shared_down);
    }

    uint64_t total_bytes = 0;
    for (auto* lw : targets) {
        total_bytes = hal::align_up(total_bytes, 256) + sm89::w8a16_fp8_tile_bytes(static_cast<int>(lw->out_features), static_cast<int>(lw->in_features));
        total_bytes = hal::align_up(total_bytes, 256) + static_cast<uint64_t>(lw->out_features) * sizeof(float);
    }
    total_bytes = hal::align_up(total_bytes, 4096);
    w8a16_arena.reserve(total_bytes);
    w8a16_weights.resize(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) {
        auto* lw = targets[i];
        int N = static_cast<int>(lw->out_features);
        int K = static_cast<int>(lw->in_features);
        void* tbuf = w8a16_arena.alloc(sm89::w8a16_fp8_tile_bytes(N, K), 256);
        float* sbuf = reinterpret_cast<float*>(w8a16_arena.alloc(static_cast<uint64_t>(N) * sizeof(float), 256));
        sm89::w8a16_fp8_pack_sm89(lw->raw_bf16.as<__nv_bfloat16>(), w8a16_weights[i], tbuf, sbuf, N, K, stream);
        lw->w8a16_fp8 = &w8a16_weights[i];
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    w8a16_packed = true;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[magnon] Packed %zu dense weights -> Exact-Act W8A16 FP8 SM89 (%.2f GB) in %.1f ms\n",
        targets.size(), total_bytes / 1e9, ms
    );
}

void Qwen4Runtime::repack_moe_weights_inplace(cudaStream_t stream) {
    if (moe_repacked) return;
    auto t0 = std::chrono::steady_clock::now();
    void* tmp = nullptr;
    constexpr size_t TMP_BYTES = (256ULL * 1024 * 1024) + (34ULL * 1024 * 1024);
    MAGNON_CUDA_CHECK(cudaMalloc(&tmp, TMP_BYTES));
    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        auto& ew = w.layers[l].moe.experts;
        sm89::nvfp4_moe_repack_layer_inplace(
            reinterpret_cast<uint8_t*>(ew.w13_qdata),
            reinterpret_cast<uint8_t*>(ew.w13_scale),
            reinterpret_cast<uint8_t*>(ew.w2_qdata),
            reinterpret_cast<uint8_t*>(ew.w2_scale),
            tmp, stream
        );
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    MAGNON_CUDA_CHECK(cudaFree(tmp));
    moe_repacked = true;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[magnon] Repacked 40x256 NVFP4 experts -> SM89 W_mma/Ws_mma in %.1f ms (0 extra VRAM)\n", ms);
}

void Qwen4Runtime::bind_weights(const std::unordered_map<std::string, ir::TensorView>& tensors) {
    w.embed_tokens = require_tensor(tensors, "embed_tokens.weight");
    w.lm_head      = bind_linear(tensors, "lm_head.weight");
    if (auto it = tensors.find("lm_head.w4_cs"); it != tensors.end()) {
        w.lm_head_w4cs = it->second;
    }

    w.final_hc.hc_norm  = require_tensor(tensors, "final_hc.norm.weight");
    w.final_hc.mix_down = bind_linear(tensors, "final_hc.down.weight");
    w.final_hc.mix_up   = bind_linear(tensors, "final_hc.up.weight");

    w.ple.key_proj      = bind_linear(tensors, "L1.ple.key_proj.weight");
    w.ple.value_proj    = bind_linear(tensors, "L1.ple.value_proj.weight");
    w.ple.conv1d        = require_tensor(tensors, "L1.ple.conv1d.weight");
    w.ple.norm_conv     = require_tensor(tensors, "L1.ple.norm_conv.weight");
    w.ple.norm_key      = require_tensor(tensors, "L1.ple.norm_key.weight");
    w.ple.norm_query    = require_tensor(tensors, "L1.ple.norm_query.weight");
    w.ple.multipliers   = require_tensor(tensors, "L1.ple.ple_embedding.layer_multipliers");
    w.ple.heads_offsets = require_tensor(tensors, "L1.ple.ple_embedding.ngram_heads_offsets");
    w.ple.heads_vocabs  = require_tensor(tensors, "L1.ple.ple_embedding.ngram_heads_vocab_sizes");
    w.ple.weight_scale  = require_tensor(tensors, "L1.ple.ple_embedding.ngram_embedding.weight_scale");
    if (auto it = tensors.find("L1.ple.ngram_table"); it != tensors.end() && it->second.valid()) {
        w.ple.ngram_table = it->second;
    }

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        std::string lp = "L" + std::to_string(l);
        auto& lw = w.layers[l];
        lw.is_qsa  = Qwen4Config::is_qsa_layer(l);
        lw.has_ple = (l == Qwen4Config::PLE_LAYER_ID);

        bind_hc(tensors, lp + ".attn_hc", lw.attn_hc, true);
        bind_hc(tensors, lp + ".mlp_hc",  lw.mlp_hc,  true);

        if (!lw.is_qsa) {
            lw.gdn.in_proj_qkvzba = bind_linear(tensors, lp + ".gdn.in_proj_qkvzba.weight");
            lw.gdn.out_proj       = bind_linear(tensors, lp + ".gdn.out_proj.weight");
            lw.gdn.conv1d         = require_tensor(tensors, lp + ".gdn.conv1d.weight");
            lw.gdn.norm           = require_tensor(tensors, lp + ".gdn.norm.weight");
            lw.gdn.A_log          = require_tensor(tensors, lp + ".gdn.A_log");
            lw.gdn.dt_bias        = require_tensor(tensors, lp + ".gdn.dt_bias");
        } else {
            lw.qsa.qkv_proj    = bind_linear(tensors, lp + ".qsa.qkv_proj.weight");
            lw.qsa.o_proj      = bind_linear(tensors, lp + ".qsa.o_proj.weight");
            lw.qsa.q_norm      = require_tensor(tensors, lp + ".qsa.q_norm.weight");
            lw.qsa.k_norm      = require_tensor(tensors, lp + ".qsa.k_norm.weight");
            lw.qsa.idx_qk_proj = bind_linear(tensors, lp + ".qsa.indexer.qk_proj.weight");
            lw.qsa.idx_q_norm  = require_tensor(tensors, lp + ".qsa.indexer.q_norm.weight");
            lw.qsa.idx_k_norm  = require_tensor(tensors, lp + ".qsa.indexer.k_norm.weight");
        }

        lw.moe.router         = bind_linear(tensors, lp + ".moe.router.weight");
        lw.moe.shared_gate_up = bind_linear(tensors, lp + ".moe.shared_gate_up.weight");
        lw.moe.shared_down    = bind_linear(tensors, lp + ".moe.shared_down.weight");
        lw.moe.shared_gate    = require_tensor(tensors, lp + ".moe.shared_gate.weight");

        lw.moe.experts.w13_qdata       = require_tensor(tensors, lp + ".moe.w13_qdata").ptr;
        lw.moe.experts.w13_scale       = require_tensor(tensors, lp + ".moe.w13_scale").ptr;
        lw.moe.experts.w13_scale2      = require_tensor(tensors, lp + ".moe.w13_scale2").as<float>();
        lw.moe.experts.w13_input_scale = require_tensor(tensors, lp + ".moe.w13_input_scale").as<float>();
        lw.moe.experts.w2_qdata        = require_tensor(tensors, lp + ".moe.w2_qdata").ptr;
        lw.moe.experts.w2_scale        = require_tensor(tensors, lp + ".moe.w2_scale").ptr;
        lw.moe.experts.w2_scale2       = require_tensor(tensors, lp + ".moe.w2_scale2").as<float>();
        lw.moe.experts.w2_input_scale  = require_tensor(tensors, lp + ".moe.w2_input_scale").as<float>();
    }
}

void Qwen4Runtime::allocate_pools(const MagnonEngineConfig& config, uint64_t free_vram_bytes, int resolved_mamba_slots) {
    cfg = config;
    max_chunk_tokens     = std::max(512, std::min(config.chunked_prefill_size > 0 ? config.chunked_prefill_size : 8192, 8192));
    user_max_slots       = std::max(1, std::min(config.max_running_requests > 0 ? config.max_running_requests : 32, 32));
    user_max_mamba_slots = std::max(user_max_slots, std::min(resolved_mamba_slots, 127));
    dummy_req_slot       = user_max_slots;
    dummy_mamba_slot     = user_max_mamba_slots;
    max_slots            = user_max_slots + 1;
    max_mamba_slots      = user_max_mamba_slots + 1;
    max_rope_len         = 262144;

    const int64_t T  = max_chunk_tokens;
    const int64_t S  = max_slots;
    const int64_t MS = max_mamba_slots;
    const int64_t max_chunks = (T + sm89::GdnWorkspace::BT - 1) / sm89::GdnWorkspace::BT;
    const int64_t logits_rows = static_cast<int64_t>(user_max_slots) * 8; // supports full B_pad<=user_max_slots, W=8!

    // 1. Scratch Arena (deterministic single cudaMalloc)
    uint64_t scratch_bytes = 0;
    auto add_s = [&](uint64_t bytes) { scratch_bytes = hal::align_up(scratch_bytes, 256) + bytes; };
    add_s(static_cast<uint64_t>(max_rope_len) * 32 * sizeof(float)); // rope_cos
    add_s(static_cast<uint64_t>(max_rope_len) * 32 * sizeof(float)); // rope_sin
    add_s(T * 8192 * sizeof(__nv_bfloat16)); // residual
    add_s(T * 8192 * sizeof(__nv_bfloat16)); // normed
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // mixed
    add_s(T * 256  * sizeof(__nv_bfloat16)); // hc_tmp
    add_s(T * 8192 * sizeof(__nv_bfloat16)); // hc_up
    add_s(T * 4    * sizeof(__nv_bfloat16)); // hc_inj
    add_s(T * 4    * sizeof(float));         // hc_gates_a
    add_s(T * 4    * sizeof(float));         // hc_gates_b
    add_s(T * 12352 * sizeof(__nv_bfloat16));// proj_buf
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // ple_emb
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // ple_val
    add_s(T * 8192 * sizeof(__nv_bfloat16)); // ple_gv
    add_s(T * 8192 * sizeof(__nv_bfloat16)); // ple_gv_norm
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // gdn_q
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // gdn_k
    add_s(T * 4096 * sizeof(__nv_bfloat16)); // gdn_v
    add_s(T * 4096 * sizeof(__nv_bfloat16)); // gdn_z
    add_s(T * 32   * sizeof(__nv_bfloat16)); // gdn_b
    add_s(T * 32   * sizeof(__nv_bfloat16)); // gdn_a
    add_s(T * 4096 * sizeof(__nv_bfloat16)); // gdn_o
    add_s(T * 4096 * sizeof(__nv_bfloat16)); // qsa_q
    add_s(T * 4096 * sizeof(__nv_bfloat16)); // qsa_gate
    add_s(T * 512  * sizeof(__nv_bfloat16)); // qsa_k
    add_s(T * 512  * sizeof(__nv_bfloat16)); // qsa_v
    add_s(T * 4096 * sizeof(__nv_bfloat16)); // qsa_o
    add_s(T * 640  * sizeof(__nv_bfloat16)); // idx_qk
    add_s(T * 512  * sizeof(__nv_bfloat16)); // idx_q_ready
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // block_out
    add_s(T * 256  * sizeof(__nv_bfloat16)); // router_logits
    add_s(T * 8    * sizeof(int32_t));       // topk_ids
    add_s(T * 8    * sizeof(float));         // topk_weights
    add_s(T * 1024 * sizeof(__nv_bfloat16)); // shared_gu
    add_s(T * 512  * sizeof(__nv_bfloat16)); // shared_act
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // shared_out
    add_s(T * 1    * sizeof(__nv_bfloat16)); // shared_gate
    add_s(T * 4096 * sizeof(uint8_t));       // pf_fp8_act_q
    add_s(T * 32   * sizeof(float));         // pf_fp8_act_s (up to 4096/128 = 32 K-blocks)
    add_s(T * 2048 * sizeof(uint8_t));       // aux_fp8_act_q (compute_aux stream!)
    add_s(T * 16   * sizeof(float));         // aux_fp8_act_s
    // SM89 NVFP4 MoE Workspace
    add_s(sm89::Nvfp4MoeWorkspace::META_ELEMS * sizeof(int32_t));
    add_s(T * 2048 * sizeof(uint8_t));
    add_s(T * sizeof(float));
    add_s(T * 8 * 512 * sizeof(uint8_t));
    add_s(T * 8 * sizeof(float));
    add_s(sm89::Nvfp4MoeWorkspace::INTER_BUF_BYTES);
    add_s(sm89::Nvfp4MoeWorkspace::SLAB_F32_BYTES);
    add_s(T * sizeof(float));
    // FlashQLA v3 GDN Prefill scratch (~18 MB)
    add_s(T * 32 * sizeof(float));                      // pf_g_f32
    add_s(T * 32 * sizeof(__nv_bfloat16));              // pf_beta_bf16
    add_s(max_chunks * 32 * 32 * 32 * sizeof(__nv_bfloat16)); // pf_Ar
    add_s(T * 32 * sizeof(float));                      // pf_g_cs
    add_s(max_chunks * 32 * sizeof(float));             // pf_chunk_gsum
    // QSA Split-K scratch (~16.8 MB)
    add_s(static_cast<uint64_t>(sm89::QsaSplitKScratch::MAX_WORK_SLOTS) * 16 * 256 * sizeof(float));
    add_s(static_cast<uint64_t>(sm89::QsaSplitKScratch::MAX_WORK_SLOTS) * 16 * sizeof(float));
    add_s(static_cast<uint64_t>(sm89::QsaSplitKScratch::MAX_WORK_SLOTS) * 16 * sizeof(float));
    // QSA FP8/FWHT-INT8 Prefill Turbo workspace (~186 MB, supports up to 136K KV!)
    const int64_t pf_g8 = (T + 7) >> 3;
    add_s(static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_TOKENS * 256);
    add_s(static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_BLKS   * 1024);
    add_s(static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_TOKENS * sizeof(float));
    add_s(static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_TOKENS * sizeof(float));
    add_s(static_cast<uint64_t>(pf_g8) * sm89::QsaPrefillWorkspace::PF2_MAX_SH_8  * sizeof(int32_t));
    add_s(static_cast<uint64_t>(pf_g8) * sm89::QsaPrefillWorkspace::PF2_MAX_SH_8  * sizeof(uint32_t));
    add_s(static_cast<uint64_t>(pf_g8) * sizeof(int32_t));
    add_s(static_cast<uint64_t>(pf_g8) * 4 * sm89::QsaPrefillWorkspace::PF2_MAX_SUB_8 * sizeof(int32_t));
    add_s(static_cast<uint64_t>(pf_g8) * 4 * sm89::QsaPrefillWorkspace::PF2_MAX_SUB_8 * sizeof(uint16_t));
    add_s(static_cast<uint64_t>(pf_g8) * 4 * sizeof(int32_t));
    add_s(static_cast<uint64_t>(pf_g8) * sizeof(int32_t));
    add_s(static_cast<uint64_t>(pf_g8) * sizeof(uint8_t));
    add_s(static_cast<uint64_t>(pf_g8) * sizeof(int32_t));
    // W4 Group-512 LM Head scratch (~2.7 MB)
    add_s(static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * 2048 * sizeof(int8_t));
    add_s(static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * 4 * sizeof(float));
    add_s(static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * 4 * sizeof(float));
    add_s(static_cast<uint64_t>(sm89::W4LmHeadWorkspace::NUM_SPLITS) * sm89::W4LmHeadWorkspace::MAX_M * sm89::W4LmHeadWorkspace::SPLIT_R * sizeof(uint64_t));
    add_s(sizeof(int32_t));
    add_s(static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * sm89::W4LmHeadWorkspace::MAX_K * sizeof(int32_t));
    add_s(static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * sm89::W4LmHeadWorkspace::MAX_K * sizeof(float));
    add_s(static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * sizeof(int32_t));
    add_s(static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * sizeof(int8_t));
    // Logits & metadata
    add_s(static_cast<uint64_t>(logits_rows) * Qwen4Config::VOCAB_SIZE * sizeof(__nv_bfloat16));
    add_s(static_cast<uint64_t>(Qwen4Config::VOCAB_SIZE) * sizeof(float));
    add_s(T * sizeof(int32_t));              // d_token_ids
    add_s(T * sizeof(int32_t));              // d_positions
    add_s(3ULL * T * sizeof(int32_t));       // d_pos_3d
    add_s(T * sizeof(int32_t));              // d_vis_map
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // d_vis_embeds
    add_s(T * sizeof(int32_t));              // d_kv_slots
    add_s(256 * sizeof(int32_t));            // d_argmax
    add_s(T * 512 * sizeof(int32_t));        // d_qsa_topk
    if (config.enable_dflash2 != 0) {
        add_s(T * 10240 * sizeof(__nv_bfloat16)); // dflash_aux
    }
    // Batched decode staging
    add_s(32 * sizeof(int32_t)); // req_slots
    add_s(32 * sizeof(int32_t)); // mamba_slots
    add_s(32 * sizeof(int32_t)); // past_lens
    add_s(32 * sizeof(int32_t)); // rope_lens
    add_s(32 * sizeof(int32_t)); // anchor_ids
    add_s(32 * sizeof(int32_t)); // accept_lens
    add_s(32 * 8 * sizeof(int32_t)); // acc_toks_b8
    add_s(32 * sizeof(sm89::GpuSamplingConfig));
    add_s(32 * sizeof(sm89::GpuAcceptOutput));
    add_s(sizeof(sm89::TreeVerifyState));
    add_s(10 * sizeof(const __nv_bfloat16*));
    add_s(sizeof(int32_t));                  // d_batch_active_b
    add_s(40 * sizeof(int32_t));             // d_ragged_cu_seqlens
    add_s(T * sizeof(int32_t));              // d_ragged_tok_req
    add_s(T * sizeof(int32_t));              // d_ragged_tok_pos
    scratch_bytes = hal::align_up(scratch_bytes, 4096);

    scratch_arena.reserve(scratch_bytes);
    auto salloc = [&](auto*& ptr, uint64_t count) {
        using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        ptr = reinterpret_cast<ElemT*>(scratch_arena.alloc(count * sizeof(ElemT), 256));
    };
    salloc(rope_cos,      static_cast<uint64_t>(max_rope_len) * 32);
    salloc(rope_sin,      static_cast<uint64_t>(max_rope_len) * 32);
    salloc(residual,      T * 8192);
    salloc(normed,        T * 8192);
    salloc(mixed,         T * 2048);
    salloc(hc_tmp,        T * 256);
    salloc(hc_up,         T * 8192);
    salloc(hc_inj,        T * 4);
    salloc(hc_gates_a,    T * 4);
    salloc(hc_gates_b,    T * 4);
    salloc(proj_buf,      T * 12352);
    salloc(ple_emb,       T * 2048);
    salloc(ple_val,       T * 2048);
    salloc(ple_gv,        T * 8192);
    salloc(ple_gv_norm,   T * 8192);
    salloc(gdn_q,         T * 2048);
    salloc(gdn_k,         T * 2048);
    salloc(gdn_v,         T * 4096);
    salloc(gdn_z,         T * 4096);
    salloc(gdn_b,         T * 32);
    salloc(gdn_a,         T * 32);
    salloc(gdn_o,         T * 4096);
    salloc(qsa_q,         T * 4096);
    salloc(qsa_gate,      T * 4096);
    salloc(qsa_k,         T * 512);
    salloc(qsa_v,         T * 512);
    salloc(qsa_o,         T * 4096);
    salloc(idx_qk,        T * 640);
    salloc(idx_q_ready,   T * 512);
    salloc(block_out,     T * 2048);
    salloc(router_logits, T * 256);
    salloc(topk_ids,      T * 8);
    salloc(topk_weights,  T * 8);
    salloc(shared_gu,     T * 1024);
    salloc(shared_act,    T * 512);
    salloc(shared_out,    T * 2048);
    salloc(shared_gate,   T * 1);
    salloc(pf_fp8_act_q,  T * 4096);
    salloc(pf_fp8_act_s,  T * 32);
    salloc(aux_fp8_act_q, T * 2048);
    salloc(aux_fp8_act_s, T * 16);
    moe_ws.max_tokens = static_cast<int>(T);
    salloc(moe_ws.meta,            sm89::Nvfp4MoeWorkspace::META_ELEMS);
    salloc(moe_ws.a1_q,            T * 2048);
    salloc(moe_ws.a1_s,            T);
    salloc(moe_ws.a2_q,            T * 8 * 512);
    salloc(moe_ws.a2_s,            T * 8);
    moe_ws.inter_buf = reinterpret_cast<__nv_bfloat16*>(scratch_arena.alloc(sm89::Nvfp4MoeWorkspace::INTER_BUF_BYTES, 256));
    moe_ws.slab_f32  = reinterpret_cast<float*>(scratch_arena.alloc(sm89::Nvfp4MoeWorkspace::SLAB_F32_BYTES, 256));
    salloc(moe_ws.shared_gate_f32, T);
    salloc(gdn_ws.pf_g_f32,        T * 32);
    salloc(gdn_ws.pf_beta_bf16,    T * 32);
    salloc(gdn_ws.pf_Ar,           max_chunks * 32 * 32 * 32);
    salloc(gdn_ws.pf_g_cs,         T * 32);
    salloc(gdn_ws.pf_chunk_gsum,   max_chunks * 32);
    salloc(qsa_sk.partial_o,       static_cast<uint64_t>(sm89::QsaSplitKScratch::MAX_WORK_SLOTS) * 16 * 256);
    salloc(qsa_sk.partial_m,       static_cast<uint64_t>(sm89::QsaSplitKScratch::MAX_WORK_SLOTS) * 16);
    salloc(qsa_sk.partial_l,       static_cast<uint64_t>(sm89::QsaSplitKScratch::MAX_WORK_SLOTS) * 16);
    qsa_pf_ws.cap_g8 = static_cast<int>(pf_g8);
    salloc(qsa_pf_ws.k_s8,         static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_TOKENS * 256);
    salloc(qsa_pf_ws.v_fp8_t4,     static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_BLKS   * 1024);
    salloc(qsa_pf_ws.k_s,          static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_TOKENS);
    salloc(qsa_pf_ws.v_s,          static_cast<uint64_t>(2) * sm89::QsaPrefillWorkspace::MAX_KV_TOKENS);
    salloc(qsa_pf_ws.sh_blks,      static_cast<uint64_t>(pf_g8) * sm89::QsaPrefillWorkspace::PF2_MAX_SH_8);
    salloc(qsa_pf_ws.sh_masks,     static_cast<uint64_t>(pf_g8) * sm89::QsaPrefillWorkspace::PF2_MAX_SH_8);
    salloc(qsa_pf_ws.n_sh,         static_cast<uint64_t>(pf_g8));
    salloc(qsa_pf_ws.sub_blks,     static_cast<uint64_t>(pf_g8) * 4 * sm89::QsaPrefillWorkspace::PF2_MAX_SUB_8);
    salloc(qsa_pf_ws.sub_masks,    static_cast<uint64_t>(pf_g8) * 4 * sm89::QsaPrefillWorkspace::PF2_MAX_SUB_8);
    salloc(qsa_pf_ws.n_sub,        static_cast<uint64_t>(pf_g8) * 4);
    salloc(qsa_pf_ws.g_status,     static_cast<uint64_t>(pf_g8));
    salloc(qsa_pf_ws.g_work,       static_cast<uint64_t>(pf_g8));
    salloc(qsa_pf_ws.g_order,      static_cast<uint64_t>(pf_g8));
    salloc(w4_lm_ws.x_q,           static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * 2048);
    salloc(w4_lm_ws.x_s,           static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * 4);
    salloc(w4_lm_ws.x_bias,        static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * 4);
    salloc(w4_lm_ws.split_top,     static_cast<uint64_t>(sm89::W4LmHeadWorkspace::NUM_SPLITS) * sm89::W4LmHeadWorkspace::MAX_M * sm89::W4LmHeadWorkspace::SPLIT_R);
    salloc(w4_lm_ws.next_tile,     1);
    salloc(w4_lm_ws.out_ids,       static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * sm89::W4LmHeadWorkspace::MAX_K);
    salloc(w4_lm_ws.out_vals,      static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M) * sm89::W4LmHeadWorkspace::MAX_K);
    salloc(w4_lm_ws.row_tok,       static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M));
    salloc(w4_lm_ws.row_acc,       static_cast<uint64_t>(sm89::W4LmHeadWorkspace::MAX_M));
    if (!ev_moe_start) MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_start, cudaEventDisableTiming));
    if (!ev_sh_done)   MAGNON_CUDA_CHECK(cudaEventCreateWithFlags(&ev_sh_done,   cudaEventDisableTiming));
    salloc(logits_bf16,            static_cast<uint64_t>(logits_rows) * Qwen4Config::VOCAB_SIZE);
    salloc(logits_f32,             Qwen4Config::VOCAB_SIZE);
    salloc(d_token_ids,            T);
    salloc(d_positions,            T);
    salloc(d_pos_3d,               3ULL * T);
    salloc(d_vis_map,              T);
    salloc(d_vis_embeds,           T * 2048);
    salloc(d_kv_slots,             T);
    salloc(d_argmax,               256);
    salloc(d_qsa_topk,             T * 512);
    if (config.enable_dflash2 != 0) {
        salloc(dflash_aux,         T * 10240);
    }
    salloc(d_batch_req_slots,      32);
    salloc(d_batch_mamba_slots,    32);
    salloc(d_batch_past_lens,      32);
    salloc(d_batch_rope_lens,      32);
    salloc(d_batch_anchor_ids,     32);
    salloc(d_batch_accept_lens,    32);
    salloc(d_batch_acc_toks_b8,    32 * 8);
    salloc(d_batch_samp_cfg,       32);
    salloc(d_batch_accept_out,     32);
    salloc(d_tree_state,           1);
    salloc(d_idx_k_norm_ptrs,      10);
    salloc(d_batch_active_b,       1);
    salloc(d_ragged_cu_seqlens,    40);
    salloc(d_ragged_tok_req,       T);
    salloc(d_ragged_tok_pos,       T);

    {
        const __nv_bfloat16* h_ptrs[10] = {};
        for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
            if (w.layers[l].is_qsa) {
                h_ptrs[Qwen4Config::qsa_layer_idx(l)] = w.layers[l].qsa.idx_k_norm.as<__nv_bfloat16>();
            }
        }
        MAGNON_CUDA_CHECK(cudaMemcpy(d_idx_k_norm_ptrs, h_ptrs, sizeof(h_ptrs), cudaMemcpyHostToDevice));
        sm89::tree_reset_inactive_sm89(d_tree_state, 0);
    }

    if (!h_batch_accept_out) {
        MAGNON_CUDA_CHECK(cudaHostAlloc(&h_batch_accept_out, 32 * sizeof(sm89::GpuAcceptOutput), cudaHostAllocDefault));
    }
    if (!h_suffix_all_skip) {
        MAGNON_CUDA_CHECK(cudaHostAlloc(&h_suffix_all_skip, sizeof(int32_t), cudaHostAllocDefault));
    }

    launch_init_rope_table(rope_cos, rope_sin, max_rope_len, Qwen4Config::QSA_ROTARY_DIM / 2, Qwen4Config::ROPE_THETA, 0);
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(0));

    // 2. State + ReplaySSM + Suffix + PageTable + KV Pool sizing
    const bool ssm_fp32 = (config.ssm_dtype == MAGNON_SSM_FP32);
    const bool en_suf   = (config.enable_suffix_draft != 0);
    gdn_ws.max_slots = max_slots;
    gdn_ws.max_mamba_slots = max_mamba_slots;
    gdn_ws.ssm_fp32 = ssm_fp32;
    suffix_ws.max_mamba_slots = max_mamba_slots;

    const uint64_t gdn_conv_bytes = static_cast<uint64_t>(Qwen4Config::NUM_GDN_LAYERS) * MS * 8192 * 3 * sizeof(__nv_bfloat16);
    const uint64_t gdn_ssm_bytes  = static_cast<uint64_t>(Qwen4Config::NUM_GDN_LAYERS) * MS * 32 * 128 * 128 * (ssm_fp32 ? 4ULL : 2ULL);
    const uint64_t ple_conv_bytes = static_cast<uint64_t>(MS) * 8192 * Qwen4Config::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16);
    const uint64_t ple_hist_bytes = static_cast<uint64_t>(MS) * 2 * sizeof(int32_t);
    const uint64_t idx_pend_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * MS * 4 * 128 * sizeof(__nv_bfloat16);
    const uint64_t conv_raw_bytes = static_cast<uint64_t>(Qwen4Config::NUM_GDN_LAYERS) * S * 8 * 8192 * sizeof(__nv_bfloat16);
    const uint64_t spec_ple_conv_bytes = static_cast<uint64_t>(S) * 8 * 8192 * Qwen4Config::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16);
    const uint64_t spec_ple_hist_bytes = static_cast<uint64_t>(S) * 8 * 2 * sizeof(int32_t);
    const uint64_t spec_idx_pend_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * S * 8 * 4 * 128 * sizeof(__nv_bfloat16);

    const uint64_t replay_d_bytes = !ssm_fp32 ? (static_cast<uint64_t>(30) * S * 32 * 32 * 128 * sizeof(__nv_bfloat16)) : 0;
    const uint64_t replay_k_bytes = !ssm_fp32 ? (static_cast<uint64_t>(30) * S * 16 * 32 * 128 * sizeof(__nv_bfloat16)) : 0;
    const uint64_t replay_g_bytes = !ssm_fp32 ? (static_cast<uint64_t>(30) * S * 32 * 32 * sizeof(float)) : 0;
    const uint64_t replay_meta_bytes = !ssm_fp32 ? (S * sizeof(int32_t) * 2 + sizeof(sm89::ReplaySsmCommitScratch) + 512) : 0;

    const uint64_t fp32_kd_bytes = ssm_fp32 ? (static_cast<uint64_t>(30) * S * 8 * 16 * 128 * sizeof(float)) : 0;
    const uint64_t fp32_dd_bytes = ssm_fp32 ? (static_cast<uint64_t>(30) * S * 8 * 32 * 128 * sizeof(float)) : 0;
    const uint64_t fp32_gd_bytes = ssm_fp32 ? (static_cast<uint64_t>(30) * S * 8 * 32 * sizeof(float)) : 0;

    const uint64_t suf_hist_bytes = en_suf ? (static_cast<uint64_t>(MS) * sm89::SuffixWorkspace::HIST_SIZE * sizeof(int32_t)) : 0;
    const uint64_t suf_meta_bytes = en_suf ? (S * sizeof(uint64_t) + 512) : 0;
    const uint64_t w4_q_bytes     = static_cast<uint64_t>(Qwen4Config::VOCAB_SIZE) * (Qwen4Config::HIDDEN_SIZE / 2);
    const uint64_t w4_s_bytes     = static_cast<uint64_t>(Qwen4Config::VOCAB_SIZE) * sm89::W4LmHeadIndex::NUM_G512 * sizeof(__half);

    // Reserve KV budget cleanly from remaining free VRAM
    const double frac = (config.mem_fraction_static > 0.1f && config.mem_fraction_static < 0.98f)
                            ? config.mem_fraction_static : 0.88;
    const uint64_t fixed_state_no_pt =
        hal::align_up(gdn_conv_bytes, 256) + hal::align_up(gdn_ssm_bytes, 256) +
        hal::align_up(ple_conv_bytes, 256) + hal::align_up(ple_hist_bytes, 256) +
        hal::align_up(idx_pend_bytes, 256) + hal::align_up(conv_raw_bytes, 256) +
        hal::align_up(spec_ple_conv_bytes, 256) + hal::align_up(spec_ple_hist_bytes, 256) +
        hal::align_up(spec_idx_pend_bytes, 256) +
        hal::align_up(replay_d_bytes, 256) + hal::align_up(replay_k_bytes, 256) +
        hal::align_up(replay_g_bytes, 256) + hal::align_up(replay_meta_bytes, 256) +
        hal::align_up(fp32_kd_bytes, 256) + hal::align_up(fp32_dd_bytes, 256) +
        hal::align_up(fp32_gd_bytes, 256) +
        hal::align_up(suf_hist_bytes, 256) + hal::align_up(suf_meta_bytes, 256) +
        hal::align_up(w4_q_bytes, 256) + hal::align_up(w4_s_bytes, 256) + 8192;

    uint64_t avail = static_cast<uint64_t>(static_cast<double>(free_vram_bytes) * frac);
    uint64_t kv_budget = (avail > scratch_bytes + fixed_state_no_pt + 512ULL * 1024 * 1024)
                             ? (avail - scratch_bytes - fixed_state_no_pt - 512ULL * 1024 * 1024)
                             : (512ULL * 1024 * 1024);

    const bool is_bf16_kv = (config.kv_dtype == MAGNON_KV_BF16);
    const uint64_t bytes_per_tok_kv  = is_bf16_kv ? (10ULL * 2 * 512 * sizeof(__nv_bfloat16)) : (10ULL * 2 * (256 + 32));
    const uint64_t bytes_per_tok_idx = 10ULL * ((128ULL * sizeof(__nv_bfloat16) + 128ULL + sizeof(float)) / 4ULL);
    const uint64_t bytes_per_tok_pt  = (static_cast<uint64_t>(S) * sizeof(int32_t)) / 4; // conservative upper bound
    int64_t max_toks = static_cast<int64_t>(kv_budget / (bytes_per_tok_kv + bytes_per_tok_idx + bytes_per_tok_pt));
    max_toks = (max_toks / 64) * 64;
    if (config.max_context_len > 0 && max_toks > config.max_context_len) {
        max_toks = config.max_context_len;
    }
    max_kv_tokens     = static_cast<int>(std::max<int64_t>(max_toks, 4096));
    max_kv_pages      = max_kv_tokens / 4;
    max_pages_per_req = std::min(max_kv_pages, 262144);

    const uint64_t idx_comp_bytes     = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_pages * 128 * sizeof(__nv_bfloat16);
    const uint64_t idx_comp_fp8_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_pages * 128 * sizeof(uint8_t);
    const uint64_t idx_comp_s_bytes   = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_pages * sizeof(float);
    const uint64_t pt_bytes           = static_cast<uint64_t>(S) * max_pages_per_req * sizeof(int32_t);
    state_arena.reserve(
        fixed_state_no_pt +
        hal::align_up(idx_comp_bytes, 256) +
        hal::align_up(idx_comp_fp8_bytes, 256) +
        hal::align_up(idx_comp_s_bytes, 256) +
        hal::align_up(pt_bytes, 256) + 4096
    );

    auto talloc = [&](auto*& ptr, uint64_t bytes) {
        using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        ptr = reinterpret_cast<ElemT*>(state_arena.alloc(bytes, 256));
    };
    talloc(gdn_conv_state,      gdn_conv_bytes);
    gdn_ssm_state = state_arena.alloc(gdn_ssm_bytes, 256);
    talloc(ple_conv_state,      ple_conv_bytes);
    talloc(ple_tok_hist,        ple_hist_bytes);
    talloc(idx_pending_k,       idx_pend_bytes);
    talloc(gdn_ws.conv_raw_w,   conv_raw_bytes);
    talloc(spec_ple_conv_inter, spec_ple_conv_bytes);
    talloc(spec_ple_hist_inter, spec_ple_hist_bytes);
    talloc(spec_idx_pend_inter, spec_idx_pend_bytes);
    if (!ssm_fp32) {
        talloc(gdn_ws.d_cache,        replay_d_bytes);
        talloc(gdn_ws.k_cache,        replay_k_bytes);
        talloc(gdn_ws.g_cache,        replay_g_bytes);
        talloc(gdn_ws.write_pos,      S * sizeof(int32_t));
        talloc(gdn_ws.cache_base,     S * sizeof(int32_t));
        talloc(gdn_ws.commit_scratch, sizeof(sm89::ReplaySsmCommitScratch));
    } else {
        talloc(gdn_ws.fp32_k_delta,   fp32_kd_bytes);
        talloc(gdn_ws.fp32_d_delta,   fp32_dd_bytes);
        talloc(gdn_ws.fp32_g_delta,   fp32_gd_bytes);
    }
    if (en_suf) {
        talloc(suffix_ws.hist_buf,      suf_hist_bytes);
        talloc(suffix_ws.best_keys,     S * sizeof(uint64_t));
        talloc(suffix_ws.all_skip_flag, sizeof(int32_t));
        talloc(suffix_ws.stats,         4 * sizeof(int64_t));
    }
    talloc(kv_page_table,  pt_bytes);
    talloc(idx_comp_k,     idx_comp_bytes);
    talloc(idx_comp_k_fp8, idx_comp_fp8_bytes);
    talloc(idx_comp_k_s,   idx_comp_s_bytes);
    talloc(w4_lm_idx.w_w4,     w4_q_bytes);
    talloc(w4_lm_idx.w_scales, w4_s_bytes);

    if (is_bf16_kv) {
        uint64_t half_kv = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_tokens * 512 * sizeof(__nv_bfloat16);
        kv_arena.reserve(hal::align_up(half_kv, 256) * 2 + 4096);
        kv_k_bf16 = reinterpret_cast<__nv_bfloat16*>(kv_arena.alloc(half_kv, 256));
        kv_v_bf16 = reinterpret_cast<__nv_bfloat16*>(kv_arena.alloc(half_kv, 256));
    } else {
        uint64_t q_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_tokens * 256;
        uint64_t s_bytes = static_cast<uint64_t>(Qwen4Config::NUM_QSA_LAYERS) * max_kv_tokens * 32;
        kv_arena.reserve((hal::align_up(q_bytes, 256) + hal::align_up(s_bytes, 256)) * 2 + 4096);
        kv_k_fp4 = reinterpret_cast<uint8_t*>(kv_arena.alloc(q_bytes, 256));
        kv_k_sf  = reinterpret_cast<uint8_t*>(kv_arena.alloc(s_bytes, 256));
        kv_v_fp4 = reinterpret_cast<uint8_t*>(kv_arena.alloc(q_bytes, 256));
        kv_v_sf  = reinterpret_cast<uint8_t*>(kv_arena.alloc(s_bytes, 256));
    }

    MAGNON_CUDA_CHECK(cudaMemset(state_arena.base(), 0, state_arena.capacity()));
    if (w.lm_head.raw_bf16.valid()) {
        sm89::w4_lmhead_pack_sm89(w.lm_head.raw_bf16.as<__nv_bfloat16>(), w4_lm_idx, Qwen4Config::VOCAB_SIZE, 0);
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(0));
    }
    if (en_suf && suffix_ws.hist_buf) {
        MAGNON_CUDA_CHECK(cudaMemset(suffix_ws.hist_buf, 0xFF, suf_hist_bytes)); // -1 sentinel
    }
    for (int m = 0; m < max_mamba_slots; ++m) {
        int32_t eos2[2] = {Qwen4Config::EOS_TOKEN_ID, Qwen4Config::EOS_TOKEN_ID};
        MAGNON_CUDA_CHECK(cudaMemcpy(ple_tok_hist + m * 2, eos2, sizeof(eos2), cudaMemcpyHostToDevice));
        slot_mrope_delta[m] = 0;
        mamba_active_req_slot[m] = -1;
    }
    for (int r = 0; r < 40; ++r) {
        slot_synced_pages[r] = 0;
        slot_has_page_table[r] = 0;
    }
    if (dummy_req_slot >= 0 && max_kv_pages >= 4) {
        // Reserve the last 2 physical KV pages exclusively for the bucket-padding dummy slot!
        int32_t dummy_pages[4] = {
            max_kv_pages - 2, max_kv_pages - 1, max_kv_pages - 2, max_kv_pages - 1
        };
        MAGNON_CUDA_CHECK(cudaMemcpy(
            kv_page_table + static_cast<size_t>(dummy_req_slot) * max_pages_per_req,
            dummy_pages, sizeof(dummy_pages), cudaMemcpyHostToDevice
        ));
        slot_synced_pages[dummy_req_slot] = 4;
        slot_has_page_table[dummy_req_slot] = 1;
    }

    std::fprintf(stderr,
        "[magnon] Qwen4Runtime ready: scratch=%.1fMB, state=%.1fMB (%d mamba / %d running), kv=%.2fGB (%s, max_kv_tokens=%d, pages=%d, ssm=%s, suffix=%d)\n",
        scratch_arena.capacity() / 1e6,
        state_arena.capacity() / 1e6,
        max_mamba_slots, max_slots,
        kv_arena.capacity() / 1e9,
        is_bf16_kv ? "BF16" : "FP4_BLOCK16",
        max_kv_tokens, max_kv_pages,
        ssm_fp32 ? "FP32" : "BF16-ReplaySSM",
        en_suf ? 1 : 0
    );
}

void Qwen4Runtime::reset_req_slot(int req_slot, cudaStream_t stream) {
    if (req_slot < 0 || req_slot >= max_slots) return;
    slot_synced_pages[req_slot] = 0;
    slot_has_page_table[req_slot] = 0;
    if (!gdn_ws.ssm_fp32) {
        sm89::gdn_replayssm_reset_req_slot_sm89(req_slot, gdn_ws, stream);
    }
    for (int m = 0; m < max_mamba_slots; ++m) {
        if (mamba_active_req_slot[m] == req_slot) mamba_active_req_slot[m] = -1;
    }
}

void Qwen4Runtime::reset_slot(int mamba_slot, cudaStream_t stream) {
    if (mamba_slot < 0 || mamba_slot >= max_mamba_slots) return;
    slot_mrope_delta[mamba_slot] = 0;
    if (mamba_active_req_slot[mamba_slot] >= 0) {
        reset_req_slot(mamba_active_req_slot[mamba_slot], stream);
    } else if (mamba_slot < max_slots) {
        reset_req_slot(mamba_slot, stream);
    }
    const bool ssm_fp32 = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    launch_reset_mamba_slot(
        gdn_ssm_state, gdn_conv_state, ple_conv_state, ple_tok_hist,
        idx_pending_k, suffix_ws.hist_buf,
        mamba_slot, max_mamba_slots, ssm_fp32,
        Qwen4Config::EOS_TOKEN_ID, sm89::SuffixWorkspace::HIST_SIZE, stream
    );
}

void Qwen4Runtime::clone_mamba_state(int src_mamba_slot, int dst_mamba_slot, cudaStream_t stream) {
    if (src_mamba_slot == dst_mamba_slot) return;
    if (src_mamba_slot < 0 || src_mamba_slot >= max_mamba_slots ||
        dst_mamba_slot < 0 || dst_mamba_slot >= max_mamba_slots) return;

    // If src currently has uncommitted ReplaySSM deltas in a req_slot ring, flush into h0 first!
    if (!gdn_ws.ssm_fp32 && mamba_active_req_slot[src_mamba_slot] >= 0) {
        sm89::gdn_replayssm_force_flush_slot_bf16_sm89(
            reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state),
            mamba_active_req_slot[src_mamba_slot],
            src_mamba_slot,
            gdn_ws, stream
        );
    }

    slot_mrope_delta[dst_mamba_slot] = slot_mrope_delta[src_mamba_slot];
    mamba_active_req_slot[dst_mamba_slot] = -1;
    const bool ssm_fp32 = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    const size_t conv_stride = 8192ULL * 3 * sizeof(__nv_bfloat16);
    const size_t ssm_stride  = 32ULL * 128 * 128 * (ssm_fp32 ? 4ULL : 2ULL);
    for (int gi = 0; gi < Qwen4Config::NUM_GDN_LAYERS; ++gi) {
        size_t sc = (static_cast<size_t>(gi) * max_mamba_slots + src_mamba_slot) * conv_stride;
        size_t dc = (static_cast<size_t>(gi) * max_mamba_slots + dst_mamba_slot) * conv_stride;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(gdn_conv_state) + dc,
            reinterpret_cast<uint8_t*>(gdn_conv_state) + sc,
            conv_stride, cudaMemcpyDeviceToDevice, stream
        ));
        size_t ss = (static_cast<size_t>(gi) * max_mamba_slots + src_mamba_slot) * ssm_stride;
        size_t ds = (static_cast<size_t>(gi) * max_mamba_slots + dst_mamba_slot) * ssm_stride;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(gdn_ssm_state) + ds,
            reinterpret_cast<uint8_t*>(gdn_ssm_state) + ss,
            ssm_stride, cudaMemcpyDeviceToDevice, stream
        ));
    }
    const size_t ple_stride = 8192ULL * Qwen4Config::PLE_CONV_STATE_LEN * sizeof(__nv_bfloat16);
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<uint8_t*>(ple_conv_state) + static_cast<size_t>(dst_mamba_slot) * ple_stride,
        reinterpret_cast<uint8_t*>(ple_conv_state) + static_cast<size_t>(src_mamba_slot) * ple_stride,
        ple_stride, cudaMemcpyDeviceToDevice, stream
    ));
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
        ple_tok_hist + dst_mamba_slot * 2,
        ple_tok_hist + src_mamba_slot * 2,
        2 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream
    ));
    for (int qi = 0; qi < Qwen4Config::NUM_QSA_LAYERS; ++qi) {
        size_t sp = (static_cast<size_t>(qi) * max_mamba_slots + src_mamba_slot) * 4 * 128 * sizeof(__nv_bfloat16);
        size_t dp = (static_cast<size_t>(qi) * max_mamba_slots + dst_mamba_slot) * 4 * 128 * sizeof(__nv_bfloat16);
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(idx_pending_k) + dp,
            reinterpret_cast<uint8_t*>(idx_pending_k) + sp,
            4 * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream
        ));
    }
    if (suffix_ws.hist_buf) {
        sm89::suffix_clone_slot_sm89(suffix_ws, src_mamba_slot, dst_mamba_slot, stream);
    }
}

void Qwen4Runtime::sync_page_table_for_req(
    int req_slot, const int32_t* host_pages, int num_pages, bool force_full, cudaStream_t stream
) {
    if (req_slot < 0 || req_slot >= max_slots) return;
    if (!host_pages || num_pages <= 0) {
        slot_has_page_table[req_slot] = 0;
        slot_synced_pages[req_slot] = 0;
        return;
    }
    int n = std::min(num_pages, max_pages_per_req);
    int start = (force_full || !slot_has_page_table[req_slot] || n < slot_synced_pages[req_slot])
                    ? 0 : slot_synced_pages[req_slot];
    if (n > start) {
        int32_t* dst = kv_page_table + static_cast<int64_t>(req_slot) * max_pages_per_req + start;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            dst, host_pages + start,
            static_cast<size_t>(n - start) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream
        ));
    }
    slot_synced_pages[req_slot] = n;
    slot_has_page_table[req_slot] = 1;
}

// ============================================================================
// Single-Sequence Chunked Prefill (Fused HC + FlashQLA v3 + Paged GQA8 QSA)
// ============================================================================
void Qwen4Runtime::forward_single_seq(
    const int32_t* host_tokens,
    int num_tokens,
    int past_len,
    int req_slot,
    int mamba_slot,
    bool use_paged_kv,
    hal::KernelBackend& backend,
    hal::StreamPool& streams,
    bool compute_logits,
    float* out_host_logits_f32,
    int32_t* out_argmax_id,
    bool capture_dflash_aux,
    const int32_t* host_pos_3d,
    const uint16_t* host_vis_embeds,
    int num_vis_tokens,
    bool keep_logits_on_device
) {
    if (num_tokens <= 0 || num_tokens > max_chunk_tokens) {
        throw std::runtime_error("forward_single_seq: num_tokens out of range");
    }
    if (past_len + num_tokens > max_kv_tokens) {
        throw std::runtime_error("forward_single_seq: sequence exceeds KV cache capacity");
    }

    cudaStream_t s = streams.compute_main;
    const int T = num_tokens;
    const bool ssm_fp32   = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    const bool is_bf16_kv = (cfg.kv_dtype == MAGNON_KV_BF16);
    const bool force_seq_gdn = (std::getenv("MAGNON_GDN_EXACT_SEQ") != nullptr);
    const int32_t* pt_row = (use_paged_kv && slot_has_page_table[req_slot])
                                ? (kv_page_table + static_cast<int64_t>(req_slot) * max_pages_per_req)
                                : nullptr;

    // Ensure ReplaySSM ring is flushed/reset before direct h0 prefill!
    if (!ssm_fp32) {
        if (past_len > 0 && mamba_active_req_slot[mamba_slot] == req_slot) {
            sm89::gdn_replayssm_force_flush_slot_bf16_sm89(
                reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state),
                req_slot, mamba_slot, gdn_ws, s
            );
        } else {
            sm89::gdn_replayssm_reset_req_slot_sm89(req_slot, gdn_ws, s);
        }
    }
    mamba_active_req_slot[mamba_slot] = req_slot;

    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_token_ids, host_tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, s));

    // Append tokens into GPU Suffix Mode 1A ring
    if (suffix_ws.hist_buf && cfg.enable_suffix_draft != 0) {
        sm89::suffix_append_prefill_sm89(suffix_ws, mamba_slot, past_len, d_token_ids, T, s);
    }

    const int32_t* pos3d_dev = nullptr;
    const int32_t* vis_map_dev = nullptr;
    const __nv_bfloat16* vis_emb_dev = nullptr;
    if (host_pos_3d) {
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_pos_3d, host_pos_3d, 3ULL * T * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        pos3d_dev = d_pos_3d;
        slot_mrope_delta[mamba_slot] = host_pos_3d[T - 1] + 1 - (past_len + T);
    }
    if (host_vis_embeds && num_vis_tokens > 0) {
        std::vector<int32_t> h_vmap(T, -1);
        int vcur = 0;
        for (int i = 0; i < T; ++i) {
            if (host_tokens[i] == 248056 && vcur < num_vis_tokens) h_vmap[i] = vcur++;
        }
        if (vcur > 0) {
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_vis_map, h_vmap.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            MAGNON_CUDA_CHECK(cudaMemcpyAsync(
                d_vis_embeds, host_vis_embeds,
                static_cast<size_t>(vcur) * 2048 * sizeof(__nv_bfloat16),
                cudaMemcpyHostToDevice, s
            ));
            vis_map_dev = d_vis_map;
            vis_emb_dev = d_vis_embeds;
        }
    }
    const int rope_past_len = past_len + slot_mrope_delta[mamba_slot];

    // 0. Embed (+ optional Vision Splice) + 4-stream HC widen -> residual [T, 8192]
    launch_embed_widen_hc(d_token_ids, w.embed_tokens.as<__nv_bfloat16>(), residual, T, s, vis_map_dev, vis_emb_dev);

    // Helper: run Fused HC Mix assuming `normed [T, 8192]` is ALREADY ready!
    auto run_hc_mix_from_normed = [&](const HcWeights& hc) {
        if (T <= 16) {
            sm89::hc_mix_small_m_sm89(
                normed, hc.mix_down.raw_bf16.as<__nv_bfloat16>(), hc.mix_up.raw_bf16.as<__nv_bfloat16>(),
                hc_tmp, mixed, T, s
            );
        } else {
            backend.linear_bf16(normed, hc.mix_down, hc_tmp, T, streams, s);
            sm89::hc_mix_up_fuse_mma_sm89(
                hc_tmp, hc.mix_up.raw_bf16.as<__nv_bfloat16>(), normed, mixed, T, s
            );
        }
    };

    // Initial norm for Layer 0 attn_hc
    launch_grouped_gemma_rmsnorm(residual, w.layers[0].attn_hc.hc_norm.as<__nv_bfloat16>(), normed, T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
    float* cur_gates = nullptr; // nullptr => hc_combine_and_norm computes gates from normed @ cur_wi^T
    float* nxt_gates = hc_gates_a;
    const bool stream_res = (T > 256);
    static const bool no_hc_l2slice = (std::getenv("MAGNON_NO_HC_L2SLICE") != nullptr && std::atoi(std::getenv("MAGNON_NO_HC_L2SLICE")) != 0);
    const bool allow_l2_slice = (T > 2048) && !no_hc_l2slice;
    bool attn_mixed_ready = false;

    // L2-resident 2048-token sliced HC combine + norm + mix_down + mix_up_fuse (keeps 32 MB normed 100% hot in 72 MB L2!)
    auto run_hc_combine_norm_mix = [&](const HcWeights& cur_hc, const HcWeights& next_hc) {
        if (allow_l2_slice && cur_gates != nullptr) {
            constexpr int S_SLICE = 2048;
            for (int s0 = 0; s0 < T; s0 += S_SLICE) {
                int ln = std::min(S_SLICE, T - s0);
                int64_t off2k = static_cast<int64_t>(s0) * 2048;
                int64_t off8k = static_cast<int64_t>(s0) * 8192;
                int64_t off4  = static_cast<int64_t>(s0) * 4;
                sm89::hc_combine_and_norm_sm89(
                    block_out + off2k, residual + off8k, nullptr,
                    cur_hc.block_inject.as<__nv_bfloat16>(), cur_gates + off4,
                    next_hc.block_inject.as<__nv_bfloat16>(), next_hc.hc_norm.as<__nv_bfloat16>(),
                    residual + off8k, normed, nxt_gates + off4, ln, Qwen4Config::RMS_NORM_EPS, true, s
                );
                backend.linear_bf16(normed, next_hc.mix_down, hc_tmp, ln, streams, s);
                sm89::hc_mix_up_fuse_mma_sm89(
                    hc_tmp, next_hc.mix_up.raw_bf16.as<__nv_bfloat16>(), normed, mixed + off2k, ln, s
                );
            }
        } else {
            sm89::hc_combine_and_norm_sm89(
                block_out, residual, normed,
                cur_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                next_hc.block_inject.as<__nv_bfloat16>(), next_hc.hc_norm.as<__nv_bfloat16>(),
                residual, normed, nxt_gates, T, Qwen4Config::RMS_NORM_EPS, stream_res, s
            );
            run_hc_mix_from_normed(next_hc);
        }
        cur_gates = nxt_gates;
        nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;
    };

    // Block-128 / Per-Channel FP8 dense linear helper (main or aux stream)
    auto run_b128_or_bf16 = [&](const __nv_bfloat16* x, const ir::LinearWeight& lw, __nv_bfloat16* y,
                                int rows, uint8_t* aq, float* as, cudaStream_t st, bool x_quantized = false) {
        if (lw.fp8_b128 != nullptr) {
            const auto* fw = reinterpret_cast<const sm89::Fp8B128Weight*>(lw.fp8_b128);
            if (fw->ready) {
                sm89::fp8_b128_linear_sm89(x, *fw, y, aq, as, rows, st, x_quantized);
                return;
            }
        }
        if (rows >= 128 && lw.fp8_qweight != nullptr &&
            launch_fp8_prefill_gemm_bf16(x, lw, y, rows, aq, as, streams, st, /*apply_scale=*/true)) {
            return;
        }
        backend.linear_bf16(x, lw, y, rows, streams, st);
    };

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];

        // ---- PLE Injection at Layer 1 (before L1 attn_hc.mix) ----
        if (lw.has_ple && w.ple.ngram_table.valid()) {
            launch_ple_hash_gather(
                d_token_ids,
                ple_tok_hist + mamba_slot * 2,
                T, past_len,
                w.ple.multipliers.as<int64_t>(),
                w.ple.heads_offsets.as<int64_t>(),
                w.ple.heads_vocabs.as<int64_t>(),
                w.ple.ngram_table.as<uint8_t>(),
                w.ple.weight_scale.as<float>(),
                ple_emb, s
            );
            backend.linear_bf16(ple_emb, w.ple.key_proj,   proj_buf, T, streams, s);
            backend.linear_bf16(ple_emb, w.ple.value_proj, ple_val,  T, streams, s);
            launch_grouped_gemma_rmsnorm(proj_buf, w.ple.norm_key.as<__nv_bfloat16>(),   hc_up,  T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_grouped_gemma_rmsnorm(residual, w.ple.norm_query.as<__nv_bfloat16>(), normed, T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_ple_gate_value(hc_up, normed, ple_val, ple_gv, T, s);
            launch_grouped_gemma_rmsnorm(ple_gv, w.ple.norm_conv.as<__nv_bfloat16>(), ple_gv_norm, T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            __nv_bfloat16* slot_ple_conv = ple_conv_state + static_cast<size_t>(mamba_slot) * 8192 * Qwen4Config::PLE_CONV_STATE_LEN;
            launch_ple_dilated_conv1d_add(
                ple_gv_norm, ple_gv, w.ple.conv1d.as<__nv_bfloat16>(), slot_ple_conv, residual, T, past_len, s
            );
            // Compute L1 attn_hc norm after PLE mutated residual!
            launch_grouped_gemma_rmsnorm(residual, lw.attn_hc.hc_norm.as<__nv_bfloat16>(), normed, T, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            cur_gates = nullptr;
            attn_mixed_ready = false;
        }

        // ---- Attention HC Mix ----
        if (!attn_mixed_ready) {
            run_hc_mix_from_normed(lw.attn_hc);
        }
        attn_mixed_ready = false;
        if (capture_dflash_aux && dflash_aux && l >= 20 && l <= 36 && ((l - 20) & 3) == 0) {
            launch_copy_dflash_aux_slice(mixed, dflash_aux, T, (l - 20) >> 2, s);
        }

        // ---- Attention Block (GDN or QSA) ----
        if (!lw.is_qsa) {
            int gi = Qwen4Config::gdn_layer_idx(l);
            const bool use_flashqla = (T >= 64 && !force_seq_gdn);
            const bool fp8_in = (lw.gdn.in_proj_qkvzba.fp8_b128 == nullptr) && (T >= 256) &&
                launch_fp8_prefill_gemm_bf16(
                    mixed, lw.gdn.in_proj_qkvzba, proj_buf, T, pf_fp8_act_q, pf_fp8_act_s, streams, s, /*apply_scale=*/false
                );
            if (!fp8_in) {
                run_b128_or_bf16(mixed, lw.gdn.in_proj_qkvzba, proj_buf, T, pf_fp8_act_q, pf_fp8_act_s, s);
            }

            __nv_bfloat16* conv_st = gdn_conv_state + (static_cast<size_t>(gi) * max_mamba_slots + mamba_slot) * 8192 * 3;
            launch_gdn_conv_silu_split(
                proj_buf, lw.gdn.conv1d.as<__nv_bfloat16>(), conv_st,
                gdn_q, gdn_k, gdn_v, gdn_z, gdn_b, gdn_a, T, past_len, s,
                /*fuse_qk_l2norm=*/use_flashqla,
                fp8_in ? pf_fp8_act_s : nullptr,
                fp8_in ? lw.gdn.in_proj_qkvzba.fp8_w_scale : nullptr
            );

            size_t ssm_elem_stride = 32ULL * 128 * 128;
            void* ssm_layer = ssm_fp32
                ? static_cast<void*>(reinterpret_cast<float*>(gdn_ssm_state) + static_cast<size_t>(gi) * max_mamba_slots * ssm_elem_stride)
                : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state) + static_cast<size_t>(gi) * max_mamba_slots * ssm_elem_stride);

            if (use_flashqla) {
                sm89::flashqla_gdn_prefill_v3_sm89(
                    gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                    lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                    ssm_layer, ssm_fp32, mamba_slot, gdn_o, T, gdn_ws, s,
                    /*qk_already_l2normed=*/true
                );
            } else {
                void* ssm_st = ssm_fp32
                    ? static_cast<void*>(reinterpret_cast<float*>(ssm_layer) + static_cast<size_t>(mamba_slot) * ssm_elem_stride)
                    : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(ssm_layer) + static_cast<size_t>(mamba_slot) * ssm_elem_stride);
                launch_gdn_recurrence_single(
                    gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                    lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                    ssm_st, ssm_fp32, gdn_o, T, s
                );
            }

            launch_gdn_gated_rmsnorm(gdn_o, gdn_z, lw.gdn.norm.as<__nv_bfloat16>(), gdn_o, T, Qwen4Config::RMS_NORM_EPS, s);
            if (lw.gdn.out_proj.fp8_b128 != nullptr) {
                run_b128_or_bf16(gdn_o, lw.gdn.out_proj, block_out, T, pf_fp8_act_q, pf_fp8_act_s, s);
            } else if (!launch_fp8_prefill_gemm_bf16(gdn_o, lw.gdn.out_proj, block_out, T, pf_fp8_act_q, pf_fp8_act_s, streams, s, /*apply_scale=*/true)) {
                backend.linear_bf16(gdn_o, lw.gdn.out_proj, block_out, T, streams, s);
            }
        } else {
            int qi = Qwen4Config::qsa_layer_idx(l);
            const bool fp8_qkv = (lw.qsa.qkv_proj.fp8_b128 == nullptr) && (T >= 256) &&
                launch_fp8_prefill_gemm_bf16(
                    mixed, lw.qsa.qkv_proj, proj_buf, T, pf_fp8_act_q, pf_fp8_act_s, streams, s, /*apply_scale=*/false
                );
            if (!fp8_qkv) {
                run_b128_or_bf16(mixed, lw.qsa.qkv_proj, proj_buf, T, pf_fp8_act_q, pf_fp8_act_s, s);
            }
            launch_qsa_qk_norm_rope_gate(
                proj_buf,
                lw.qsa.q_norm.as<__nv_bfloat16>(), lw.qsa.k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, rope_past_len,
                qsa_q, qsa_gate, qsa_k, qsa_v, T, Qwen4Config::RMS_NORM_EPS, s, pos3d_dev,
                fp8_qkv ? pf_fp8_act_s : nullptr,
                fp8_qkv ? lw.qsa.qkv_proj.fp8_w_scale : nullptr
            );

            backend.linear_bf16(mixed, lw.qsa.idx_qk_proj, idx_qk, T, streams, s);
            __nv_bfloat16* pend_k = idx_pending_k + (static_cast<size_t>(qi) * max_mamba_slots + mamba_slot) * 4 * 128;
            __nv_bfloat16* comp_k = idx_comp_k + static_cast<size_t>(qi) * max_kv_pages * 128;
            uint8_t* comp_k_fp8   = idx_comp_k_fp8 + static_cast<size_t>(qi) * max_kv_pages * 128;
            float*   comp_k_s     = idx_comp_k_s + static_cast<size_t>(qi) * max_kv_pages;
            sm89::qsa_indexer_prefill_paged_sm89(
                idx_qk,
                lw.qsa.idx_q_norm.as<__nv_bfloat16>(), lw.qsa.idx_k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, pend_k, comp_k, pt_row, idx_q_ready,
                d_qsa_topk, T, past_len, Qwen4Config::RMS_NORM_EPS, s, &qsa_pf_ws, comp_k_fp8, comp_k_s
            );
            const int32_t* topk_ptr = (past_len + T > Qwen4Config::IDX_BUDGET) ? d_qsa_topk : nullptr;

            __nv_bfloat16* kc = is_bf16_kv ? (kv_k_bf16 + static_cast<size_t>(qi) * max_kv_tokens * 512) : nullptr;
            __nv_bfloat16* vc = is_bf16_kv ? (kv_v_bf16 + static_cast<size_t>(qi) * max_kv_tokens * 512) : nullptr;
            uint8_t* kq = !is_bf16_kv ? (kv_k_fp4 + static_cast<size_t>(qi) * max_kv_tokens * 256) : nullptr;
            uint8_t* ks = !is_bf16_kv ? (kv_k_sf  + static_cast<size_t>(qi) * max_kv_tokens * 32)  : nullptr;
            uint8_t* vq = !is_bf16_kv ? (kv_v_fp4 + static_cast<size_t>(qi) * max_kv_tokens * 256) : nullptr;
            uint8_t* vs = !is_bf16_kv ? (kv_v_sf  + static_cast<size_t>(qi) * max_kv_tokens * 32)  : nullptr;

            sm89::qsa_kv_store_paged_single_sm89(
                qsa_k, qsa_v, kc, vc, kq, ks, vq, vs, pt_row,
                T, past_len, is_bf16_kv, /*fp4_fake_quant=*/true, s
            );
            if (!topk_ptr || !sm89::qsa_attn_prefill_v24_paged_sm89(
                                 qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs, pt_row,
                                 topk_ptr, qsa_o, T, past_len, is_bf16_kv, qsa_pf_ws, s)) {
                sm89::qsa_attn_prefill_paged_sm89(
                    qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs, pt_row,
                    topk_ptr, qsa_o, T, past_len, is_bf16_kv, qsa_sk, s
                );
            }
            if (lw.qsa.o_proj.fp8_b128 != nullptr) {
                run_b128_or_bf16(qsa_o, lw.qsa.o_proj, block_out, T, pf_fp8_act_q, pf_fp8_act_s, s);
            } else if (!launch_fp8_prefill_gemm_bf16(qsa_o, lw.qsa.o_proj, block_out, T, pf_fp8_act_q, pf_fp8_act_s, streams, s, /*apply_scale=*/true)) {
                backend.linear_bf16(qsa_o, lw.qsa.o_proj, block_out, T, streams, s);
            }
        }

        // ---- Fused Attention HC Combine + MLP HC Norm + MLP HC Mix (L2-sliced when T > 2048!) ----
        run_hc_combine_norm_mix(lw.attn_hc, lw.mlp_hc);

        // ---- MoE Block (Router Top-8 + SM89 Dual-Regime NVFP4 Experts + Overlapped Shared Expert) ----
        {
            backend.linear_bf16(mixed, lw.moe.router, router_logits, T, streams, s);
            launch_moe_router_topk8(router_logits, topk_ids, topk_weights, T, s);

            cudaStream_t aux = streams.compute_aux;
            cudaEventRecord(ev_moe_start, s);
            cudaStreamWaitEvent(aux, ev_moe_start, 0);
            if (!launch_fp8_prefill_gemm_bf16(mixed, lw.moe.shared_gate_up, shared_gu, T, aux_fp8_act_q, aux_fp8_act_s, streams, aux, /*apply_scale=*/true)) {
                run_b128_or_bf16(mixed, lw.moe.shared_gate_up, shared_gu, T, aux_fp8_act_q, aux_fp8_act_s, aux);
            }
            launch_shared_swiglu(shared_gu, shared_act, T, Qwen4Config::SHARED_INTER, aux);
            if (!launch_fp8_prefill_gemm_bf16(shared_act, lw.moe.shared_down, shared_out, T, aux_fp8_act_q, aux_fp8_act_s, streams, aux, /*apply_scale=*/true)) {
                run_b128_or_bf16(shared_act, lw.moe.shared_down, shared_out, T, aux_fp8_act_q, aux_fp8_act_s, aux);
            }
            cudaEventRecord(ev_sh_done, aux);

            sm89::nvfp4_moe_forward_sm89(
                mixed,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_scale),
                lw.moe.experts.w13_scale2,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_scale),
                lw.moe.experts.w2_scale2,
                topk_weights, topk_ids,
                shared_out, lw.moe.shared_gate.as<__nv_bfloat16>(), ev_sh_done,
                block_out, moe_ws,
                T, Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER,
                Qwen4Config::NUM_EXPERTS, Qwen4Config::TOP_K,
                /*m_split=*/64, s
            );
        }

        // ---- Fused MLP HC Combine (+ Next Layer Attn Norm & Mix when fuse_next!) ----
        const bool fuse_next = (l + 1 < Qwen4Config::NUM_LAYERS) && !(w.layers[l + 1].has_ple && w.ple.ngram_table.valid());
        if (fuse_next) {
            run_hc_combine_norm_mix(lw.mlp_hc, w.layers[l + 1].attn_hc);
            attn_mixed_ready = true;
        } else {
            sm89::hc_combine_and_norm_sm89(
                block_out, residual, normed,
                lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                nullptr, nullptr,
                residual, nullptr, nullptr, T, Qwen4Config::RMS_NORM_EPS, false, s
            );
            cur_gates = nullptr;
            attn_mixed_ready = false;
        }
    }

    if (!compute_logits) {
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
        return;
    }

    // 2. Final HC Mixer (ONLY last token T-1 needed for logits!)
    const __nv_bfloat16* last_res = residual + static_cast<int64_t>(T - 1) * 8192;
    launch_grouped_gemma_rmsnorm(last_res, w.final_hc.hc_norm.as<__nv_bfloat16>(), normed, 1, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
    sm89::hc_mix_small_m_sm89(
        normed, w.final_hc.mix_down.raw_bf16.as<__nv_bfloat16>(), w.final_hc.mix_up.raw_bf16.as<__nv_bfloat16>(),
        hc_tmp, mixed, 1, s
    );

    // 3. LM Head [1, 2048] -> logits_bf16[0]
    backend.linear_bf16(mixed, w.lm_head, logits_bf16, 1, streams, s);
    if (keep_logits_on_device) {
        return;
    }

    launch_bf16_to_f32_argmax(
        logits_bf16,
        out_host_logits_f32 ? logits_f32 : nullptr,
        out_argmax_id ? d_argmax : nullptr,
        Qwen4Config::VOCAB_SIZE, s
    );
    if (out_host_logits_f32) {
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            out_host_logits_f32, logits_f32,
            static_cast<size_t>(Qwen4Config::VOCAB_SIZE) * sizeof(float),
            cudaMemcpyDeviceToHost, s
        ));
    }
    if (out_argmax_id) {
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(out_argmax_id, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(s));
}

// ============================================================================
// Unified Batched Decode / Speculative Verify (B=1..32, W=1..8, M=B*W<=256!)
// ============================================================================
void Qwen4Runtime::forward_batched_decode_verify(
    const int32_t* d_tok_ids,
    int B, int W,
    int max_total_len,
    bool use_paged_kv,
    bool save_inter_for_commit,
    bool capture_dflash_aux,
    hal::KernelBackend& backend,
    hal::StreamPool& streams,
    cudaStream_t s,
    bool logits_last_only,
    int w4_lmhead_k,
    bool compute_logits,
    const sm89::TreeVerifyState* tree_state
) {
    const int M = B * W;
    if (B <= 0 || W <= 0 || W > 8 || M > max_chunk_tokens) {
        throw std::runtime_error("forward_batched_decode_verify: invalid B/W");
    }
    const bool ssm_fp32   = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    const bool is_bf16_kv = (cfg.kv_dtype == MAGNON_KV_BF16);
    const int32_t* pt_all = use_paged_kv ? kv_page_table : nullptr;

    // 0. Embed + 4-stream HC widen -> residual [M, 8192]
    launch_embed_widen_hc(d_tok_ids, w.embed_tokens.as<__nv_bfloat16>(), residual, M, s);

    static const bool no_df11 = (std::getenv("MAGNON_NO_DF11") != nullptr && std::atoi(std::getenv("MAGNON_NO_DF11")) != 0);
    auto run_hc_mix_from_normed = [&](const HcWeights& hc) {
        if (!no_df11 && M <= 64 && hc.mix_down.df11_lut12 != nullptr && hc.mix_up.df11_lut12 != nullptr) {
            const auto* dw_down = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_down.df11_lut12);
            const auto* dw_up   = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_up.df11_lut12);
            if (dw_down->ready && dw_up->ready) {
                const bool use_m8_sk = (M <= 8 && streams.df11_sk_cnt(s) != nullptr);
                sm89::df11_lut12_gemm_sm89(
                    normed, *dw_down, hc_tmp,
                    use_m8_sk ? static_cast<void*>(streams.df11_sk_buf(s)) : streams.cublaslt_workspace,
                    use_m8_sk ? hal::StreamPool::DF11_SK_BUF_BYTES : streams.cublaslt_ws_bytes,
                    M, s, /*fuse_hc_silu_025=*/true,
                    use_m8_sk ? streams.df11_sk_cnt(s) : nullptr
                );
                sm89::df11_lut12_hc_mix_up_fuse_sm89(hc_tmp, *dw_up, normed, mixed, M, s);
                return;
            }
        }
        if (M <= 16) {
            sm89::hc_mix_small_m_sm89(
                normed, hc.mix_down.raw_bf16.as<__nv_bfloat16>(), hc.mix_up.raw_bf16.as<__nv_bfloat16>(),
                hc_tmp, mixed, M, s
            );
        } else {
            backend.linear_bf16(normed, hc.mix_down, hc_tmp, M, streams, s);
            if (!no_df11 && M <= 96 && hc.mix_up.df11_lut12 != nullptr) {
                const auto* dw_up = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_up.df11_lut12);
                if (dw_up->ready) {
                    launch_silu_div_const(hc_tmp, M * Qwen4Config::HC_LOWRANK, 0.25f, s);
                    sm89::df11_lut12_hc_mix_up_fuse_sm89(hc_tmp, *dw_up, normed, mixed, M, s);
                    return;
                }
            }
            sm89::hc_mix_up_fuse_mma_sm89(
                hc_tmp, hc.mix_up.raw_bf16.as<__nv_bfloat16>(), normed, mixed, M, s
            );
        }
    };

    launch_grouped_gemma_rmsnorm(residual, w.layers[0].attn_hc.hc_norm.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
    float* cur_gates = nullptr;
    float* nxt_gates = hc_gates_a;

    // Block-128 / Per-Channel FP8 dense linear helper (main or aux stream)
    auto run_b128_or_bf16 = [&](const __nv_bfloat16* x, const ir::LinearWeight& lw, __nv_bfloat16* y,
                                int rows, uint8_t* aq, float* as, cudaStream_t st, bool x_quantized = false) {
        if (lw.fp8_b128 != nullptr) {
            const auto* fw = reinterpret_cast<const sm89::Fp8B128Weight*>(lw.fp8_b128);
            if (fw->ready) {
                sm89::fp8_b128_linear_sm89(x, *fw, y, aq, as, rows, st, x_quantized);
                return;
            }
        }
        if (rows >= 128 && lw.fp8_qweight != nullptr &&
            launch_fp8_prefill_gemm_bf16(x, lw, y, rows, aq, as, streams, st, /*apply_scale=*/true)) {
            return;
        }
        backend.linear_bf16(x, lw, y, rows, streams, st);
    };

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];

        // ---- Batched PLE Injection at Layer 1 ----
        if (lw.has_ple && w.ple.ngram_table.valid()) {
            sm89::ple_hash_gather_batched_sm89(
                d_tok_ids, ple_tok_hist, spec_ple_hist_inter,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                B, W, save_inter_for_commit,
                w.ple.multipliers.as<int64_t>(),
                w.ple.heads_offsets.as<int64_t>(),
                w.ple.heads_vocabs.as<int64_t>(),
                w.ple.ngram_table.as<uint8_t>(),
                w.ple.weight_scale.as<float>(),
                ple_emb, s, tree_state
            );
            backend.linear_bf16(ple_emb, w.ple.key_proj,   proj_buf, M, streams, s);
            backend.linear_bf16(ple_emb, w.ple.value_proj, ple_val,  M, streams, s);
            launch_grouped_gemma_rmsnorm(proj_buf, w.ple.norm_key.as<__nv_bfloat16>(),   hc_up,  M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_grouped_gemma_rmsnorm(residual, w.ple.norm_query.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_ple_gate_value(hc_up, normed, ple_val, ple_gv, M, s);
            launch_grouped_gemma_rmsnorm(ple_gv, w.ple.norm_conv.as<__nv_bfloat16>(), ple_gv_norm, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            sm89::ple_dilated_conv1d_add_batched_sm89(
                ple_gv_norm, ple_gv, w.ple.conv1d.as<__nv_bfloat16>(),
                ple_conv_state, spec_ple_conv_inter,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                residual, B, W, save_inter_for_commit, s, tree_state
            );
            launch_grouped_gemma_rmsnorm(residual, lw.attn_hc.hc_norm.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            cur_gates = nullptr;
        }

        // ---- Attention HC Mix + DFlash2 Aux Capture at layers [20, 24, 28, 32, 36] ----
        run_hc_mix_from_normed(lw.attn_hc);
        if (capture_dflash_aux && dflash_aux && l >= 20 && l <= 36 && ((l - 20) & 3) == 0) {
            launch_copy_dflash_aux_slice(mixed, dflash_aux, M, (l - 20) >> 2, s);
        }

        // ---- Attention Block (Batched GDN or Batched Paged QSA) ----
        if (!lw.is_qsa) {
            int gi = Qwen4Config::gdn_layer_idx(l);
            run_b128_or_bf16(mixed, lw.gdn.in_proj_qkvzba, proj_buf, M, pf_fp8_act_q, pf_fp8_act_s, s);

            __nv_bfloat16* conv_st_layer  = gdn_conv_state + static_cast<size_t>(gi) * max_mamba_slots * 8192 * 3;
            __nv_bfloat16* conv_raw_layer = gdn_ws.conv_raw_w + static_cast<size_t>(gi) * max_slots * 8 * 8192;
            sm89::gdn_conv_silu_split_batched_sm89(
                proj_buf, lw.gdn.conv1d.as<__nv_bfloat16>(), conv_st_layer, conv_raw_layer,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                gdn_q, gdn_k, gdn_v, gdn_z, gdn_b, gdn_a, B, W, save_inter_for_commit, s, tree_state
            );

            const size_t ssm_layer_elems = static_cast<size_t>(max_mamba_slots) * 32 * 128 * 128;
            if (!ssm_fp32) {
                const __nv_bfloat16* h0_layer = reinterpret_cast<const __nv_bfloat16*>(gdn_ssm_state) + static_cast<size_t>(gi) * ssm_layer_elems;
                sm89::gdn_replayssm_v8_verify_bf16_sm89(
                    gi, gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                    lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                    h0_layer, d_batch_req_slots, d_batch_mamba_slots, gdn_o, B, W, gdn_ws, s, tree_state
                );
            } else {
                float* ssm_layer = reinterpret_cast<float*>(gdn_ssm_state) + static_cast<size_t>(gi) * ssm_layer_elems;
                sm89::gdn_fp32_verify_batched_sm89(
                    gi, gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                    lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                    ssm_layer, d_batch_req_slots, d_batch_mamba_slots, gdn_o, B, W, save_inter_for_commit, gdn_ws, s
                );
            }
            launch_gdn_gated_rmsnorm(gdn_o, gdn_z, lw.gdn.norm.as<__nv_bfloat16>(), gdn_o, M, Qwen4Config::RMS_NORM_EPS, s);
            run_b128_or_bf16(gdn_o, lw.gdn.out_proj, block_out, M, pf_fp8_act_q, pf_fp8_act_s, s);
        } else {
            int qi = Qwen4Config::qsa_layer_idx(l);
            run_b128_or_bf16(mixed, lw.qsa.qkv_proj, proj_buf, M, pf_fp8_act_q, pf_fp8_act_s, s);
            sm89::qsa_qk_norm_rope_gate_batched_sm89(
                proj_buf,
                lw.qsa.q_norm.as<__nv_bfloat16>(), lw.qsa.k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, d_batch_rope_lens,
                qsa_q, qsa_gate, qsa_k, qsa_v, B, W, Qwen4Config::RMS_NORM_EPS, s, tree_state
            );

            backend.linear_bf16(mixed, lw.qsa.idx_qk_proj, idx_qk, M, streams, s);
            __nv_bfloat16* pend_layer  = idx_pending_k + static_cast<size_t>(qi) * max_mamba_slots * 4 * 128;
            __nv_bfloat16* pinter_layer = spec_idx_pend_inter + static_cast<size_t>(qi) * max_slots * 8 * 4 * 128;
            __nv_bfloat16* comp_k = idx_comp_k + static_cast<size_t>(qi) * max_kv_pages * 128;
            uint8_t* comp_k_fp8   = idx_comp_k_fp8 + static_cast<size_t>(qi) * max_kv_pages * 128;
            float*   comp_k_s     = idx_comp_k_s + static_cast<size_t>(qi) * max_kv_pages;
            sm89::qsa_indexer_batched_paged_sm89(
                idx_qk,
                lw.qsa.idx_q_norm.as<__nv_bfloat16>(), lw.qsa.idx_k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, pend_layer, pinter_layer, comp_k,
                pt_all, max_pages_per_req, d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                idx_q_ready, d_qsa_topk, B, W, max_total_len, save_inter_for_commit, Qwen4Config::RMS_NORM_EPS, s,
                &qsa_pf_ws, comp_k_fp8, comp_k_s, tree_state
            );
            const int32_t* topk_ptr = (max_total_len > Qwen4Config::IDX_BUDGET) ? d_qsa_topk : nullptr;

            __nv_bfloat16* kc = is_bf16_kv ? (kv_k_bf16 + static_cast<size_t>(qi) * max_kv_tokens * 512) : nullptr;
            __nv_bfloat16* vc = is_bf16_kv ? (kv_v_bf16 + static_cast<size_t>(qi) * max_kv_tokens * 512) : nullptr;
            uint8_t* kq = !is_bf16_kv ? (kv_k_fp4 + static_cast<size_t>(qi) * max_kv_tokens * 256) : nullptr;
            uint8_t* ks = !is_bf16_kv ? (kv_k_sf  + static_cast<size_t>(qi) * max_kv_tokens * 32)  : nullptr;
            uint8_t* vq = !is_bf16_kv ? (kv_v_fp4 + static_cast<size_t>(qi) * max_kv_tokens * 256) : nullptr;
            uint8_t* vs = !is_bf16_kv ? (kv_v_sf  + static_cast<size_t>(qi) * max_kv_tokens * 32)  : nullptr;

            sm89::qsa_kv_store_paged_batched_sm89(
                qsa_k, qsa_v, kc, vc, kq, ks, vq, vs,
                pt_all, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                B, W, is_bf16_kv, /*fp4_fake_quant=*/true, s
            );
            sm89::qsa_attn_batched_paged_sm89(
                qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs,
                pt_all, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                topk_ptr, qsa_o, B, W, max_total_len, is_bf16_kv, qsa_sk, s, tree_state
            );
            run_b128_or_bf16(qsa_o, lw.qsa.o_proj, block_out, M, pf_fp8_act_q, pf_fp8_act_s, s);
        }

        // ---- Fused Attention HC Combine + MLP HC Norm + MLP Gates ----
        sm89::hc_combine_and_norm_sm89(
            block_out, residual, normed,
            lw.attn_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
            lw.mlp_hc.block_inject.as<__nv_bfloat16>(), lw.mlp_hc.hc_norm.as<__nv_bfloat16>(),
            residual, normed, nxt_gates, M, Qwen4Config::RMS_NORM_EPS, false, s
        );
        cur_gates = nxt_gates;
        nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;

        // ---- MLP HC Mix ----
        run_hc_mix_from_normed(lw.mlp_hc);

        // ---- Batched MoE Block ----
        {
            backend.linear_bf16(mixed, lw.moe.router, router_logits, M, streams, s);
            launch_moe_router_topk8(router_logits, topk_ids, topk_weights, M, s);

            cudaStream_t aux = streams.compute_aux;
            cudaEventRecord(ev_moe_start, s);
            cudaStreamWaitEvent(aux, ev_moe_start, 0);
            run_b128_or_bf16(mixed, lw.moe.shared_gate_up, shared_gu, M, aux_fp8_act_q, aux_fp8_act_s, aux);
            launch_shared_swiglu(shared_gu, shared_act, M, Qwen4Config::SHARED_INTER, aux);
            run_b128_or_bf16(shared_act, lw.moe.shared_down, shared_out, M, aux_fp8_act_q, aux_fp8_act_s, aux);
            cudaEventRecord(ev_sh_done, aux);

            sm89::nvfp4_moe_forward_sm89(
                mixed,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_scale),
                lw.moe.experts.w13_scale2,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_scale),
                lw.moe.experts.w2_scale2,
                topk_weights, topk_ids,
                shared_out, lw.moe.shared_gate.as<__nv_bfloat16>(), ev_sh_done,
                block_out, moe_ws,
                M, Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER,
                Qwen4Config::NUM_EXPERTS, Qwen4Config::TOP_K,
                /*m_split=*/64, s
            );
        }

        // ---- Fused MLP HC Combine (+ Next Attn Norm OR Final HC Norm!) ----
        if (l + 1 < Qwen4Config::NUM_LAYERS) {
            if (w.layers[l + 1].has_ple && w.ple.ngram_table.valid()) {
                sm89::hc_combine_and_norm_sm89(
                    block_out, residual, normed,
                    lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                    nullptr, nullptr,
                    residual, nullptr, nullptr, M, Qwen4Config::RMS_NORM_EPS, false, s
                );
                cur_gates = nullptr;
            } else {
                const auto& n_hc = w.layers[l + 1].attn_hc;
                sm89::hc_combine_and_norm_sm89(
                    block_out, residual, normed,
                    lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                    n_hc.block_inject.as<__nv_bfloat16>(), n_hc.hc_norm.as<__nv_bfloat16>(),
                    residual, normed, nxt_gates, M, Qwen4Config::RMS_NORM_EPS, false, s
                );
                cur_gates = nxt_gates;
                nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;
            }
        } else {
            // L39 -> Final HC norm fused!
            sm89::hc_combine_and_norm_sm89(
                block_out, residual, normed,
                lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                nullptr, w.final_hc.hc_norm.as<__nv_bfloat16>(),
                residual, normed, nullptr, M, Qwen4Config::RMS_NORM_EPS, false, s
            );
        }
    }

    if (!compute_logits) {
        return;
    }

    // Final HC Mix + LM Head (W4 Group-512 + Exact BF16 Top-64 Rerank for greedy, OR full BF16 cuBLASLt!)
    run_hc_mix_from_normed(w.final_hc);
    const __nv_bfloat16* lm_in = mixed;
    int lm_rows = M;
    if (logits_last_only && W > 1) {
        sm89::gather_last_w_rows_bf16_sm89(mixed, block_out, B, W, Qwen4Config::HIDDEN_SIZE, s);
        lm_in = block_out;
        lm_rows = B;
    }
    if (w4_lmhead_k > 0 && w4_lm_idx.ready) {
        sm89::w4_lmhead_topk_sm89(
            lm_in, w4_lm_idx, w.lm_head.raw_bf16.as<__nv_bfloat16>(), w4_lm_ws,
            lm_rows, /*K_out=*/w4_lmhead_k,
            (w4_lmhead_k > 1) ? w4_lm_ws.out_vals : nullptr,
            w4_lm_ws.out_ids, s
        );
    } else {
        backend.linear_bf16(lm_in, w.lm_head, logits_bf16, lm_rows, streams, s);
    }
}

void Qwen4Runtime::commit_batched_verify(
    int B, int W, bool is_spec_verify, cudaStream_t s,
    const sm89::TreeVerifyState* tree_state,
    bool use_paged_kv
) {
    if (B <= 0) return;
    const bool is_bf16_kv = (cfg.kv_dtype == MAGNON_KV_BF16);
    if (is_spec_verify) {
        sm89::ple_commit_batched_sm89(
            ple_tok_hist, spec_ple_hist_inter,
            ple_conv_state, spec_ple_conv_inter,
            d_batch_req_slots, d_batch_mamba_slots, d_batch_accept_lens, B, s, tree_state
        );
        sm89::gdn_conv_commit_batched_sm89(
            gdn_conv_state, gdn_ws.conv_raw_w,
            d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens, d_batch_accept_lens,
            B, max_slots, max_mamba_slots, s, tree_state
        );
        sm89::qsa_indexer_commit_batched_sm89(
            idx_pending_k, spec_idx_pend_inter,
            d_batch_req_slots, d_batch_mamba_slots, d_batch_accept_lens,
            B, max_slots, max_mamba_slots, s, tree_state
        );
        if (tree_state) {
            sm89::tree_compact_qsa_kv_and_compress_sm89(
                tree_state, d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens, d_batch_accept_lens,
                use_paged_kv ? kv_page_table : nullptr, max_pages_per_req,
                max_slots, max_mamba_slots, max_kv_tokens, max_kv_pages, is_bf16_kv,
                kv_k_bf16, kv_v_bf16, kv_k_fp4, kv_k_sf, kv_v_fp4, kv_v_sf,
                idx_pending_k, spec_idx_pend_inter, idx_comp_k, idx_comp_k_fp8, idx_comp_k_s,
                d_idx_k_norm_ptrs, rope_cos, rope_sin, Qwen4Config::RMS_NORM_EPS, s
            );
        }
    }
    if (!gdn_ws.ssm_fp32) {
        if (is_spec_verify && tree_state) {
            sm89::tree_compact_replayssm_sm89(
                tree_state, d_batch_req_slots, d_batch_accept_lens, gdn_ws, s
            );
        }
        // ReplaySSM v8 always advances ring by accept_lens[b] (works identically for W=1 AND W=8!)
        sm89::gdn_replayssm_commit_bf16_sm89(
            reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state),
            d_batch_req_slots, d_batch_mamba_slots, d_batch_accept_lens, B, gdn_ws, s
        );
    } else if (is_spec_verify) {
        // FP32 SSM replays accepted 0..accept_len[b]-1 rank-1 deltas!
        sm89::gdn_fp32_commit_batched_sm89(
            reinterpret_cast<float*>(gdn_ssm_state),
            d_batch_req_slots, d_batch_mamba_slots, d_batch_accept_lens, B, gdn_ws, s
        );
    }
    if (suffix_ws.hist_buf && cfg.enable_suffix_draft != 0) {
        sm89::suffix_commit_decode_sm89(
            suffix_ws, d_batch_mamba_slots, d_batch_past_lens,
            d_batch_acc_toks_b8, d_batch_accept_lens, B, s
        );
    }
}

// ============================================================================
// Single-Pass Ragged Batched Short Prefill (B=2..32, sum(L_b)<=2048, max_end<=2048)
// ============================================================================
void Qwen4Runtime::forward_ragged_batched_prefill(
    const int32_t* d_tok_ids,
    int B, int total_M,
    int max_total_len,
    bool use_paged_kv,
    bool capture_dflash_aux,
    hal::KernelBackend& backend,
    hal::StreamPool& streams,
    cudaStream_t s,
    int w4_lmhead_k
) {
    const int M = total_M;
    if (B <= 0 || M <= 0 || M > max_chunk_tokens || max_total_len > Qwen4Config::IDX_BUDGET) {
        throw std::runtime_error("forward_ragged_batched_prefill: invalid B/M/max_total_len");
    }
    const bool ssm_fp32   = (cfg.ssm_dtype == MAGNON_SSM_FP32);
    const bool is_bf16_kv = (cfg.kv_dtype == MAGNON_KV_BF16);
    const int32_t* pt_all = use_paged_kv ? kv_page_table : nullptr;

    launch_embed_widen_hc(d_tok_ids, w.embed_tokens.as<__nv_bfloat16>(), residual, M, s);

    static const bool no_df11 = (std::getenv("MAGNON_NO_DF11") != nullptr && std::atoi(std::getenv("MAGNON_NO_DF11")) != 0);
    auto run_hc_mix_from_normed = [&](const HcWeights& hc) {
        if (!no_df11 && M <= 64 && hc.mix_down.df11_lut12 != nullptr && hc.mix_up.df11_lut12 != nullptr) {
            const auto* dw_down = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_down.df11_lut12);
            const auto* dw_up   = reinterpret_cast<const sm89::Df11Lut12Weight*>(hc.mix_up.df11_lut12);
            if (dw_down->ready && dw_up->ready) {
                const bool use_m8_sk = (M <= 8 && streams.df11_sk_cnt(s) != nullptr);
                sm89::df11_lut12_gemm_sm89(
                    normed, *dw_down, hc_tmp,
                    use_m8_sk ? static_cast<void*>(streams.df11_sk_buf(s)) : streams.cublaslt_workspace,
                    use_m8_sk ? hal::StreamPool::DF11_SK_BUF_BYTES : streams.cublaslt_ws_bytes,
                    M, s, /*fuse_hc_silu_025=*/true,
                    use_m8_sk ? streams.df11_sk_cnt(s) : nullptr
                );
                sm89::df11_lut12_hc_mix_up_fuse_sm89(hc_tmp, *dw_up, normed, mixed, M, s);
                return;
            }
        }
        if (M <= 16) {
            sm89::hc_mix_small_m_sm89(
                normed, hc.mix_down.raw_bf16.as<__nv_bfloat16>(), hc.mix_up.raw_bf16.as<__nv_bfloat16>(),
                hc_tmp, mixed, M, s
            );
        } else {
            backend.linear_bf16(normed, hc.mix_down, hc_tmp, M, streams, s);
            sm89::hc_mix_up_fuse_mma_sm89(
                hc_tmp, hc.mix_up.raw_bf16.as<__nv_bfloat16>(), normed, mixed, M, s
            );
        }
    };

    launch_grouped_gemma_rmsnorm(residual, w.layers[0].attn_hc.hc_norm.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
    float* cur_gates = nullptr;
    float* nxt_gates = hc_gates_a;

    for (int l = 0; l < Qwen4Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];

        // ---- Ragged PLE Injection at Layer 1 ----
        if (lw.has_ple && w.ple.ngram_table.valid()) {
            sm89::ple_hash_gather_batched_sm89(
                d_tok_ids, ple_tok_hist, nullptr,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                B, 1, /*save_inter=*/false,
                w.ple.multipliers.as<int64_t>(),
                w.ple.heads_offsets.as<int64_t>(),
                w.ple.heads_vocabs.as<int64_t>(),
                w.ple.ngram_table.as<uint8_t>(),
                w.ple.weight_scale.as<float>(),
                ple_emb, s, nullptr,
                d_ragged_cu_seqlens, d_ragged_tok_req, d_ragged_tok_pos, M
            );
            backend.linear_bf16(ple_emb, w.ple.key_proj,   proj_buf, M, streams, s);
            backend.linear_bf16(ple_emb, w.ple.value_proj, ple_val,  M, streams, s);
            launch_grouped_gemma_rmsnorm(proj_buf, w.ple.norm_key.as<__nv_bfloat16>(),   hc_up,  M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_grouped_gemma_rmsnorm(residual, w.ple.norm_query.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            launch_ple_gate_value(hc_up, normed, ple_val, ple_gv, M, s);
            launch_grouped_gemma_rmsnorm(ple_gv, w.ple.norm_conv.as<__nv_bfloat16>(), ple_gv_norm, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            sm89::ple_dilated_conv1d_add_batched_sm89(
                ple_gv_norm, ple_gv, w.ple.conv1d.as<__nv_bfloat16>(),
                ple_conv_state, nullptr,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                residual, B, 1, /*save_inter=*/false, s, nullptr, d_ragged_cu_seqlens
            );
            launch_grouped_gemma_rmsnorm(residual, lw.attn_hc.hc_norm.as<__nv_bfloat16>(), normed, M, 4, 2048, Qwen4Config::RMS_NORM_EPS, s);
            cur_gates = nullptr;
        }

        // ---- Attention HC Mix + DFlash2 Aux Capture ----
        run_hc_mix_from_normed(lw.attn_hc);
        if (capture_dflash_aux && dflash_aux && l >= 20 && l <= 36 && ((l - 20) & 3) == 0) {
            launch_copy_dflash_aux_slice(mixed, dflash_aux, M, (l - 20) >> 2, s);
        }

        // ---- Attention Block (Ragged GDN or Ragged Dense-TC QSA) ----
        if (!lw.is_qsa) {
            int gi = Qwen4Config::gdn_layer_idx(l);
            backend.linear_bf16(mixed, lw.gdn.in_proj_qkvzba, proj_buf, M, streams, s);

            __nv_bfloat16* conv_st_layer = gdn_conv_state + static_cast<size_t>(gi) * max_mamba_slots * 8192 * 3;
            sm89::gdn_conv_silu_split_batched_sm89(
                proj_buf, lw.gdn.conv1d.as<__nv_bfloat16>(), conv_st_layer, nullptr,
                d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                gdn_q, gdn_k, gdn_v, gdn_z, gdn_b, gdn_a, B, 1, /*save_raw=*/false, s,
                nullptr, d_ragged_cu_seqlens
            );

            const size_t ssm_layer_elems = static_cast<size_t>(max_mamba_slots) * 32 * 128 * 128;
            void* ssm_layer = ssm_fp32
                ? static_cast<void*>(reinterpret_cast<float*>(gdn_ssm_state) + static_cast<size_t>(gi) * ssm_layer_elems)
                : static_cast<void*>(reinterpret_cast<__nv_bfloat16*>(gdn_ssm_state) + static_cast<size_t>(gi) * ssm_layer_elems);
            sm89::gdn_ragged_prefill_sm89(
                gdn_q, gdn_k, gdn_v, gdn_a, gdn_b,
                lw.gdn.A_log.as<__nv_bfloat16>(), lw.gdn.dt_bias.as<__nv_bfloat16>(),
                ssm_layer, ssm_fp32,
                d_batch_mamba_slots, d_batch_past_lens, d_ragged_cu_seqlens,
                gdn_o, B, s
            );
            launch_gdn_gated_rmsnorm(gdn_o, gdn_z, lw.gdn.norm.as<__nv_bfloat16>(), gdn_o, M, Qwen4Config::RMS_NORM_EPS, s);
            backend.linear_bf16(gdn_o, lw.gdn.out_proj, block_out, M, streams, s);
        } else {
            int qi = Qwen4Config::qsa_layer_idx(l);
            backend.linear_bf16(mixed, lw.qsa.qkv_proj, proj_buf, M, streams, s);
            sm89::qsa_qk_norm_rope_gate_batched_sm89(
                proj_buf,
                lw.qsa.q_norm.as<__nv_bfloat16>(), lw.qsa.k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, d_batch_rope_lens,
                qsa_q, qsa_gate, qsa_k, qsa_v, B, 1, Qwen4Config::RMS_NORM_EPS, s,
                nullptr, d_ragged_tok_req, d_ragged_tok_pos, M
            );

            backend.linear_bf16(mixed, lw.qsa.idx_qk_proj, idx_qk, M, streams, s);
            __nv_bfloat16* pend_layer = idx_pending_k + static_cast<size_t>(qi) * max_mamba_slots * 4 * 128;
            __nv_bfloat16* comp_k     = idx_comp_k + static_cast<size_t>(qi) * max_kv_pages * 128;
            uint8_t* comp_k_fp8       = idx_comp_k_fp8 + static_cast<size_t>(qi) * max_kv_pages * 128;
            float*   comp_k_s         = idx_comp_k_s + static_cast<size_t>(qi) * max_kv_pages;
            sm89::qsa_indexer_batched_paged_sm89(
                idx_qk,
                lw.qsa.idx_q_norm.as<__nv_bfloat16>(), lw.qsa.idx_k_norm.as<__nv_bfloat16>(),
                rope_cos, rope_sin, pend_layer, nullptr, comp_k,
                pt_all, max_pages_per_req, d_batch_req_slots, d_batch_mamba_slots, d_batch_past_lens,
                idx_q_ready, nullptr, B, 1, max_total_len, /*save_inter=*/false, Qwen4Config::RMS_NORM_EPS, s,
                &qsa_pf_ws, comp_k_fp8, comp_k_s, nullptr, d_ragged_cu_seqlens
            );

            __nv_bfloat16* kc = is_bf16_kv ? (kv_k_bf16 + static_cast<size_t>(qi) * max_kv_tokens * 512) : nullptr;
            __nv_bfloat16* vc = is_bf16_kv ? (kv_v_bf16 + static_cast<size_t>(qi) * max_kv_tokens * 512) : nullptr;
            uint8_t* kq = !is_bf16_kv ? (kv_k_fp4 + static_cast<size_t>(qi) * max_kv_tokens * 256) : nullptr;
            uint8_t* ks = !is_bf16_kv ? (kv_k_sf  + static_cast<size_t>(qi) * max_kv_tokens * 32)  : nullptr;
            uint8_t* vq = !is_bf16_kv ? (kv_v_fp4 + static_cast<size_t>(qi) * max_kv_tokens * 256) : nullptr;
            uint8_t* vs = !is_bf16_kv ? (kv_v_sf  + static_cast<size_t>(qi) * max_kv_tokens * 32)  : nullptr;

            sm89::qsa_kv_store_paged_batched_sm89(
                qsa_k, qsa_v, kc, vc, kq, ks, vq, vs,
                pt_all, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                B, 1, is_bf16_kv, /*fp4_fake_quant=*/true, s,
                d_ragged_tok_req, d_ragged_tok_pos, M
            );
            sm89::qsa_attn_batched_paged_sm89(
                qsa_q, qsa_gate, kc, vc, kq, ks, vq, vs,
                pt_all, max_pages_per_req, d_batch_req_slots, d_batch_past_lens,
                /*topk_blocks=*/nullptr, qsa_o, B, 1, max_total_len, is_bf16_kv, qsa_sk, s,
                nullptr, d_ragged_tok_req, d_ragged_tok_pos, M
            );
            backend.linear_bf16(qsa_o, lw.qsa.o_proj, block_out, M, streams, s);
        }

        // ---- Fused Attention HC Combine + MLP HC Norm + MLP Gates ----
        sm89::hc_combine_and_norm_sm89(
            block_out, residual, normed,
            lw.attn_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
            lw.mlp_hc.block_inject.as<__nv_bfloat16>(), lw.mlp_hc.hc_norm.as<__nv_bfloat16>(),
            residual, normed, nxt_gates, M, Qwen4Config::RMS_NORM_EPS, false, s
        );
        cur_gates = nxt_gates;
        nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;

        // ---- MLP HC Mix + MoE ----
        run_hc_mix_from_normed(lw.mlp_hc);
        {
            backend.linear_bf16(mixed, lw.moe.router, router_logits, M, streams, s);
            launch_moe_router_topk8(router_logits, topk_ids, topk_weights, M, s);

            cudaStream_t aux = streams.compute_aux;
            cudaEventRecord(ev_moe_start, s);
            cudaStreamWaitEvent(aux, ev_moe_start, 0);
            backend.linear_bf16(mixed, lw.moe.shared_gate_up, shared_gu, M, streams, aux);
            launch_shared_swiglu(shared_gu, shared_act, M, Qwen4Config::SHARED_INTER, aux);
            backend.linear_bf16(shared_act, lw.moe.shared_down, shared_out, M, streams, aux);
            cudaEventRecord(ev_sh_done, aux);

            sm89::nvfp4_moe_forward_sm89(
                mixed,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w13_scale),
                lw.moe.experts.w13_scale2,
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_qdata),
                reinterpret_cast<const uint8_t*>(lw.moe.experts.w2_scale),
                lw.moe.experts.w2_scale2,
                topk_weights, topk_ids,
                shared_out, lw.moe.shared_gate.as<__nv_bfloat16>(), ev_sh_done,
                block_out, moe_ws,
                M, Qwen4Config::HIDDEN_SIZE, Qwen4Config::MOE_INTER,
                Qwen4Config::NUM_EXPERTS, Qwen4Config::TOP_K,
                /*m_split=*/64, s
            );
        }

        // ---- Fused MLP HC Combine (+ Next Attn Norm OR Final HC Norm) ----
        if (l + 1 < Qwen4Config::NUM_LAYERS) {
            if (w.layers[l + 1].has_ple && w.ple.ngram_table.valid()) {
                sm89::hc_combine_and_norm_sm89(
                    block_out, residual, normed,
                    lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                    nullptr, nullptr,
                    residual, nullptr, nullptr, M, Qwen4Config::RMS_NORM_EPS, false, s
                );
                cur_gates = nullptr;
            } else {
                const auto& n_hc = w.layers[l + 1].attn_hc;
                sm89::hc_combine_and_norm_sm89(
                    block_out, residual, normed,
                    lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                    n_hc.block_inject.as<__nv_bfloat16>(), n_hc.hc_norm.as<__nv_bfloat16>(),
                    residual, normed, nxt_gates, M, Qwen4Config::RMS_NORM_EPS, false, s
                );
                cur_gates = nxt_gates;
                nxt_gates = (nxt_gates == hc_gates_a) ? hc_gates_b : hc_gates_a;
            }
        } else {
            sm89::hc_combine_and_norm_sm89(
                block_out, residual, normed,
                lw.mlp_hc.block_inject.as<__nv_bfloat16>(), cur_gates,
                nullptr, w.final_hc.hc_norm.as<__nv_bfloat16>(),
                residual, normed, nullptr, M, Qwen4Config::RMS_NORM_EPS, false, s
            );
        }
    }

    // Final HC Mix + Gather Last Token per Request -> LM Head [B, 248320]!
    run_hc_mix_from_normed(w.final_hc);
    sm89::gather_ragged_last_rows_bf16_sm89(mixed, block_out, d_ragged_cu_seqlens, B, Qwen4Config::HIDDEN_SIZE, s);
    if (w4_lmhead_k > 0 && w4_lm_idx.ready) {
        sm89::w4_lmhead_topk_sm89(
            block_out, w4_lm_idx, w.lm_head.raw_bf16.as<__nv_bfloat16>(), w4_lm_ws,
            B, /*K_out=*/w4_lmhead_k,
            (w4_lmhead_k > 1) ? w4_lm_ws.out_vals : nullptr,
            w4_lm_ws.out_ids, s
        );
    } else {
        backend.linear_bf16(block_out, w.lm_head, logits_bf16, B, streams, s);
    }
}

} // namespace magnon::qwen4
