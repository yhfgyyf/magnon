// Magnon DFlash2-FP8 Draft Model Binding, SWA-2048 Ring KV Pool & Proposal Execution

#include "magnon/models/dflash2_model.hpp"
#include "magnon/hal/device.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace magnon::dflash2 {

namespace {

const ir::TensorView& req_t(
    const std::unordered_map<std::string, ir::TensorView>& m,
    const std::string& name
) {
    auto it = m.find(name);
    if (it == m.end() || !it->second.valid()) {
        throw std::runtime_error("Missing DFlash2 tensor: " + name);
    }
    return it->second;
}

ir::Fp8PcLinearWeight bind_fp8(
    const std::unordered_map<std::string, ir::TensorView>& m,
    const std::string& prefix
) {
    const ir::TensorView w = req_t(m, prefix + ".weight");
    const ir::TensorView s = req_t(m, prefix + ".weight_scale");
    ir::Fp8PcLinearWeight out{};
    out.qweight = w.ptr;
    out.scale   = s.as<float>();
    out.out_features = w.shape[0];
    out.in_features  = w.shape[1];
    return out;
}

ir::LinearWeight bind_bf16(
    const std::unordered_map<std::string, ir::TensorView>& m,
    const std::string& name
) {
    const auto& tv = req_t(m, name);
    ir::LinearWeight lw{};
    lw.raw_bf16 = tv;
    lw.out_features = tv.shape[0];
    lw.in_features  = tv.shape[1];
    return lw;
}

} // namespace

bool DFlash2Runtime::try_bind_weights(const std::unordered_map<std::string, ir::TensorView>& tensors) {
    if (tensors.find("draft.fc.weight") == tensors.end()) {
        enabled = false;
        return false;
    }

    w.fc                = bind_fp8(tensors, "draft.fc");
    w.hidden_norm       = req_t(tensors, "draft.hidden_norm.weight");
    w.final_norm        = req_t(tensors, "draft.norm.weight");
    w.sel_hidden_proj   = bind_bf16(tensors, "draft.candidate_selector.hidden_projection.weight");
    w.sel_pred_codebook = req_t(tensors, "draft.candidate_selector.predecessor_codebook");
    w.sel_succ_codebook = req_t(tensors, "draft.candidate_selector.successor_codebook");

    for (int l = 0; l < DFlash2Config::NUM_LAYERS; ++l) {
        std::string lp = "draft.layers." + std::to_string(l);
        auto& lw = w.layers[l];
        lw.input_layernorm          = req_t(tensors, lp + ".input_layernorm.weight");
        lw.post_attention_layernorm = req_t(tensors, lp + ".post_attention_layernorm.weight");
        lw.attn_conv.base_kernel    = req_t(tensors, lp + ".attention_conv.base_kernel");
        lw.attn_conv.kernel_proj    = bind_bf16(tensors, lp + ".attention_conv.kernel_projection.weight");
        lw.mlp_conv.base_kernel     = req_t(tensors, lp + ".mlp_conv.base_kernel");
        lw.mlp_conv.kernel_proj     = bind_bf16(tensors, lp + ".mlp_conv.kernel_projection.weight");
        lw.q_proj                   = bind_fp8(tensors, lp + ".self_attn.q_proj");
        lw.k_proj                   = bind_fp8(tensors, lp + ".self_attn.k_proj");
        lw.v_proj                   = bind_fp8(tensors, lp + ".self_attn.v_proj");
        lw.o_proj                   = bind_fp8(tensors, lp + ".self_attn.o_proj");
        lw.q_norm                   = req_t(tensors, lp + ".self_attn.q_norm.weight");
        lw.k_norm                   = req_t(tensors, lp + ".self_attn.k_norm.weight");
        lw.gate_proj                = bind_fp8(tensors, lp + ".mlp.gate_proj");
        lw.up_proj                  = bind_fp8(tensors, lp + ".mlp.up_proj");
        lw.down_proj                = bind_fp8(tensors, lp + ".mlp.down_proj");
    }
    enabled = true;
    return true;
}

void DFlash2Runtime::allocate_pools(int max_running_reqs, int max_mamba_cache, int max_chunk_toks, cudaStream_t stream) {
    if (!enabled) return;
    max_slots = std::max(1, std::min(max_running_reqs, 32));
    max_mamba_slots = std::max(max_slots, std::min(max_mamba_cache > 0 ? max_mamba_cache : max_slots, 128));
    max_ctx_tokens = std::max(512, std::min(max_chunk_toks, DFlash2Config::SWA_WINDOW));
    max_rope_len = 262144;

    const int64_t S = max_slots;
    const int64_t MS = max_mamba_slots;
    const int64_t T = max_ctx_tokens;
    const int64_t B8 = S * 8;
    const int64_t B7 = S * 7;

    // 1. SWA-2048 Ring KV Cache: 5 layers x MS x 2048 x 2 x 128 x 2 bytes x 2 (K, V)
    const uint64_t half_kv_elems = static_cast<uint64_t>(DFlash2Config::NUM_LAYERS) * MS * DFlash2Config::SWA_WINDOW * 2 * 128;
    const uint64_t half_kv_bytes = half_kv_elems * sizeof(__nv_bfloat16);
    kv_arena.reserve(hal::align_up(half_kv_bytes, 256) * 2 + 4096);
    kv_k = reinterpret_cast<__nv_bfloat16*>(kv_arena.alloc(half_kv_bytes, 256));
    kv_v = reinterpret_cast<__nv_bfloat16*>(kv_arena.alloc(half_kv_bytes, 256));
    MAGNON_CUDA_CHECK(cudaMemsetAsync(kv_arena.base(), 0, kv_arena.capacity(), stream));

    // 2. Scratch Arena
    uint64_t sb = 0;
    auto add_s = [&](uint64_t b) { sb = hal::align_up(sb, 256) + b; };
    add_s(static_cast<uint64_t>(max_rope_len) * 64 * sizeof(float)); // rope_cos
    add_s(static_cast<uint64_t>(max_rope_len) * 64 * sizeof(float)); // rope_sin
    add_s(T * 2048 * sizeof(__nv_bfloat16)); // ctx_hidden
    add_s(T * 256  * sizeof(__nv_bfloat16)); // ctx_k
    add_s(T * 256  * sizeof(__nv_bfloat16)); // ctx_v
    add_s(((T + 15) & ~15) * 10240 * sizeof(uint8_t)); // fp8_act_q
    add_s(((T + 15) & ~15) * sizeof(float));           // fp8_act_s
    add_s(((T + 15) & ~15) * 6144 * sizeof(float));    // fp8_out_f32
    add_s(B8 * sizeof(int32_t));
    add_s(S  * sizeof(int32_t));
    add_s(S  * sizeof(int32_t));
    add_s(S  * sizeof(int32_t));
    add_s(B8 * 2048 * sizeof(__nv_bfloat16)); // h_cur
    add_s(B8 * 2048 * sizeof(__nv_bfloat16)); // h_res
    add_s(B8 * 2048 * sizeof(__nv_bfloat16)); // h_conv
    add_s(B8 * 512  * sizeof(__nv_bfloat16)); // conv_coeff
    add_s(B8 * 2048 * sizeof(__nv_bfloat16)); // q_buf
    add_s(B8 * 256  * sizeof(__nv_bfloat16)); // k_buf
    add_s(B8 * 256  * sizeof(__nv_bfloat16)); // v_buf
    add_s(B8 * 2048 * sizeof(__nv_bfloat16)); // attn_out
    add_s(B8 * 6144 * sizeof(__nv_bfloat16)); // mlp_gate
    add_s(B8 * 6144 * sizeof(__nv_bfloat16)); // mlp_up
    add_s(B8 * 6144 * sizeof(__nv_bfloat16)); // mlp_act
    add_s(B7 * 2048 * sizeof(__nv_bfloat16)); // pred_hidden
    add_s(B7 * DFlash2Config::VOCAB_SIZE * sizeof(__nv_bfloat16)); // pred_logits
    add_s(B7 * 16 * sizeof(int32_t));         // cand_ids
    add_s(B7 * 16 * sizeof(float));           // cand_vals
    add_s(B7 * 256 * sizeof(__nv_bfloat16));  // sel_h_proj
    add_s(B7 * 256 * sizeof(float));          // sel_scores
    add_s(S * 8 * sizeof(int32_t));           // draft_tokens
    add_s(B7 * 16 * sizeof(float));           // draft_q_rows
    add_s(B7 * sizeof(float));                // d_uniforms
    add_s(S * sizeof(float));                 // d_temps
    add_s(S * sizeof(int8_t));                // d_greedy_mask
    add_s(static_cast<uint64_t>(SWA_MAX_SPLIT_SLOTS) * 2 * 64 * 128 * sizeof(float)); // swa_part_o
    add_s(static_cast<uint64_t>(SWA_MAX_SPLIT_SLOTS) * 2 * 64 * sizeof(float));       // swa_part_lse
    sb = hal::align_up(sb, 4096);

    scratch_arena.reserve(sb);
    auto salloc = [&](auto*& ptr, uint64_t cnt) {
        using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        ptr = reinterpret_cast<ElemT*>(scratch_arena.alloc(cnt * sizeof(ElemT), 256));
    };
    salloc(rope_cos,      static_cast<uint64_t>(max_rope_len) * 64);
    salloc(rope_sin,      static_cast<uint64_t>(max_rope_len) * 64);
    salloc(ctx_hidden,    T * 2048);
    salloc(ctx_k,         T * 256);
    salloc(ctx_v,         T * 256);
    salloc(fp8_act_q,     ((T + 15) & ~15) * 10240);
    salloc(fp8_act_s,     ((T + 15) & ~15));
    salloc(fp8_out_f32,   ((T + 15) & ~15) * 6144);
    salloc(d_block_ids,   B8);
    salloc(d_anchor_ids,  S);
    salloc(d_slot_ids,    S);
    salloc(d_ctx_lens,    S);
    salloc(h_cur,         B8 * 2048);
    salloc(h_res,         B8 * 2048);
    salloc(h_conv,        B8 * 2048);
    salloc(conv_coeff,    B8 * 512);
    salloc(q_buf,         B8 * 2048);
    salloc(k_buf,         B8 * 256);
    salloc(v_buf,         B8 * 256);
    salloc(attn_out,      B8 * 2048);
    salloc(mlp_gate,      B8 * 6144);
    salloc(mlp_up,        B8 * 6144);
    salloc(mlp_act,       B8 * 6144);
    salloc(pred_hidden,   B7 * 2048);
    salloc(pred_logits,   B7 * DFlash2Config::VOCAB_SIZE);
    salloc(cand_ids,      B7 * 16);
    salloc(cand_vals,     B7 * 16);
    salloc(sel_h_proj,    B7 * 256);
    salloc(sel_scores,    B7 * 256);
    salloc(draft_tokens,  S * 8);
    salloc(draft_q_rows,  B7 * 16);
    salloc(d_uniforms,    B7);
    salloc(d_temps,       S);
    salloc(d_greedy_mask, S);
    salloc(swa_part_o,    static_cast<uint64_t>(SWA_MAX_SPLIT_SLOTS) * 2 * 64 * 128);
    salloc(swa_part_lse,  static_cast<uint64_t>(SWA_MAX_SPLIT_SLOTS) * 2 * 64);

    launch_dflash_init_rope(rope_cos, rope_sin, max_rope_len, DFlash2Config::ROTARY_DIM / 2, DFlash2Config::ROPE_THETA, stream);
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::fprintf(stderr,
        "[magnon] DFlash2-FP8 ready: 5L SWA-2048 Ring KV=%.1fMB (%d mamba slots, %d running), scratch=%.1fMB\n",
        kv_arena.capacity() / 1e6, max_mamba_slots, max_slots, scratch_arena.capacity() / 1e6
    );
}

void DFlash2Runtime::clone_slot(int src_mamba_slot, int dst_mamba_slot, cudaStream_t stream) {
    if (!enabled || src_mamba_slot == dst_mamba_slot) return;
    if (src_mamba_slot < 0 || src_mamba_slot >= max_mamba_slots ||
        dst_mamba_slot < 0 || dst_mamba_slot >= max_mamba_slots) return;
    const size_t slot_elems  = static_cast<size_t>(DFlash2Config::SWA_WINDOW) * 2 * 128;
    const size_t slot_bytes  = slot_elems * sizeof(__nv_bfloat16);
    const size_t layer_elems = static_cast<size_t>(max_mamba_slots) * slot_elems;
    for (int l = 0; l < DFlash2Config::NUM_LAYERS; ++l) {
        size_t base = static_cast<size_t>(l) * layer_elems;
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            kv_k + base + static_cast<size_t>(dst_mamba_slot) * slot_elems,
            kv_k + base + static_cast<size_t>(src_mamba_slot) * slot_elems,
            slot_bytes, cudaMemcpyDeviceToDevice, stream
        ));
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            kv_v + base + static_cast<size_t>(dst_mamba_slot) * slot_elems,
            kv_v + base + static_cast<size_t>(src_mamba_slot) * slot_elems,
            slot_bytes, cudaMemcpyDeviceToDevice, stream
        ));
    }
}

void DFlash2Runtime::append_context_single(
    const __nv_bfloat16* target_aux_10240,
    int T,
    int start_pos,
    int slot,
    hal::StreamPool& streams,
    cudaStream_t stream
) {
    if (!enabled || T <= 0) return;
    // Only the last SWA_WINDOW (2048) tokens matter for the ring buffer!
    int skip = (T > DFlash2Config::SWA_WINDOW) ? (T - DFlash2Config::SWA_WINDOW) : 0;
    const __nv_bfloat16* src = target_aux_10240 + static_cast<int64_t>(skip) * 10240;
    int eff_T = T - skip;
    int eff_pos = start_pos + skip;

    // 1. fc [eff_T, 10240] -> [eff_T, 2048] + hidden_norm
    launch_fp8_pc_linear_sm89(
        src, w.fc, ctx_hidden, eff_T, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream
    );
    launch_dflash_rmsnorm(ctx_hidden, w.hidden_norm.as<__nv_bfloat16>(), ctx_hidden, eff_T, 2048, DFlash2Config::RMS_NORM_EPS, stream);

    // 2. Materialize K/V into each of the 5 draft layers' SWA-2048 Ring KV Cache
    const size_t layer_stride = static_cast<size_t>(max_mamba_slots) * DFlash2Config::SWA_WINDOW * 2 * 128;
    for (int l = 0; l < DFlash2Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];
        launch_fp8_pc_linear_sm89(ctx_hidden, lw.k_proj, ctx_k, eff_T, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/(l > 0));
        launch_fp8_pc_linear_sm89(ctx_hidden, lw.v_proj, ctx_v, eff_T, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/true);
        launch_dflash_ctx_k_norm_rope_store(
            ctx_k, ctx_v, lw.k_norm.as<__nv_bfloat16>(),
            rope_cos, rope_sin,
            kv_k + l * layer_stride, kv_v + l * layer_stride,
            eff_T, eff_pos, slot, max_mamba_slots, DFlash2Config::RMS_NORM_EPS, stream
        );
    }
}

void DFlash2Runtime::append_context_batch(
    const __nv_bfloat16* target_aux_10240,
    int B, int W,
    const int32_t* d_mamba_slots,
    const int32_t* d_start_pos,
    const int32_t* d_accept_lens,
    hal::StreamPool& streams,
    cudaStream_t stream
) {
    if (!enabled || B <= 0 || W <= 0) return;
    const int M = B * W;
    launch_fp8_pc_linear_sm89(
        target_aux_10240, w.fc, ctx_hidden, M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream
    );
    launch_dflash_rmsnorm(ctx_hidden, w.hidden_norm.as<__nv_bfloat16>(), ctx_hidden, M, 2048, DFlash2Config::RMS_NORM_EPS, stream);

    const size_t layer_stride = static_cast<size_t>(max_mamba_slots) * DFlash2Config::SWA_WINDOW * 2 * 128;
    for (int l = 0; l < DFlash2Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];
        launch_fp8_pc_linear_sm89(ctx_hidden, lw.k_proj, ctx_k, M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/(l > 0));
        launch_fp8_pc_linear_sm89(ctx_hidden, lw.v_proj, ctx_v, M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/true);
        launch_dflash_ctx_k_norm_rope_store_batched(
            ctx_k, ctx_v, lw.k_norm.as<__nv_bfloat16>(),
            rope_cos, rope_sin,
            kv_k + l * layer_stride, kv_v + l * layer_stride,
            d_mamba_slots, d_start_pos, d_accept_lens,
            B, W, DFlash2Config::RMS_NORM_EPS, stream
        );
    }
}

void DFlash2Runtime::append_context_ragged(
    const __nv_bfloat16* target_aux_10240,
    int B, int total_M,
    const int32_t* d_mamba_slots,
    const int32_t* d_start_pos,
    const int32_t* d_tok_req,
    const int32_t* d_tok_pos,
    hal::StreamPool& streams,
    cudaStream_t stream
) {
    if (!enabled || B <= 0 || total_M <= 0) return;
    launch_fp8_pc_linear_sm89(
        target_aux_10240, w.fc, ctx_hidden, total_M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream
    );
    launch_dflash_rmsnorm(ctx_hidden, w.hidden_norm.as<__nv_bfloat16>(), ctx_hidden, total_M, 2048, DFlash2Config::RMS_NORM_EPS, stream);

    const size_t layer_stride = static_cast<size_t>(max_mamba_slots) * DFlash2Config::SWA_WINDOW * 2 * 128;
    for (int l = 0; l < DFlash2Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];
        launch_fp8_pc_linear_sm89(ctx_hidden, lw.k_proj, ctx_k, total_M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/(l > 0));
        launch_fp8_pc_linear_sm89(ctx_hidden, lw.v_proj, ctx_v, total_M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/true);
        launch_dflash_ctx_k_norm_rope_store_batched(
            ctx_k, ctx_v, lw.k_norm.as<__nv_bfloat16>(),
            rope_cos, rope_sin,
            kv_k + l * layer_stride, kv_v + l * layer_stride,
            d_mamba_slots, d_start_pos, nullptr,
            B, 1, DFlash2Config::RMS_NORM_EPS, stream,
            d_tok_req, d_tok_pos, total_M
        );
    }
}

void DFlash2Runtime::propose_batch_from_dev(
    int B,
    const __nv_bfloat16* target_embed_tokens,
    const ir::LinearWeight& target_lm_head,
    hal::KernelBackend& backend,
    hal::StreamPool& streams,
    cudaStream_t stream,
    const sm89::W4LmHeadIndex* w4_idx,
    sm89::W4LmHeadWorkspace* w4_ws
) {
    if (!enabled || B <= 0) return;
    const int M = B * 8;
    const int M7 = B * 7;

    // 1. Embed [anchor, MASK x 7] -> h_res [B*8, 2048]
    launch_dflash_block_embed(d_anchor_ids, target_embed_tokens, h_res, B, stream);

    const size_t layer_stride = static_cast<size_t>(max_mamba_slots) * DFlash2Config::SWA_WINDOW * 2 * 128;

    // 2. 5 DFlash2 Transformer Layers (with DFlashGroupedConv + SWA-2048 Causal Attn + FP8 SwiGLU)
    for (int l = 0; l < DFlash2Config::NUM_LAYERS; ++l) {
        const auto& lw = w.layers[l];
        if (l == 0) {
            launch_dflash_rmsnorm(h_res, lw.input_layernorm.as<__nv_bfloat16>(), h_cur, M, 2048, DFlash2Config::RMS_NORM_EPS, stream);
        } else {
            launch_dflash_add_rmsnorm(h_cur, h_res, lw.input_layernorm.as<__nv_bfloat16>(), h_cur, M, 2048, DFlash2Config::RMS_NORM_EPS, stream);
        }

        // attention_conv.prepare
        backend.linear_bf16(h_cur, lw.attn_conv.kernel_proj, conv_coeff, M, streams, stream);
        launch_dflash_grouped_conv(h_cur, conv_coeff, lw.attn_conv.base_kernel.as<__nv_bfloat16>(), h_conv, M, /*side=*/0, stream);

        // QKV FP8 projections + QK plain RMSNorm + Full NeoX RoPE-128 (quantize h_conv ONCE!)
        launch_fp8_pc_linear_sm89(h_conv, lw.q_proj, q_buf, M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/false);
        launch_fp8_pc_linear_sm89(h_conv, lw.k_proj, k_buf, M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/true);
        launch_fp8_pc_linear_sm89(h_conv, lw.v_proj, v_buf, M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/true);
        launch_dflash_block_qk_norm_rope(
            q_buf, k_buf, lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
            rope_cos, rope_sin, d_ctx_lens, B, DFlash2Config::RMS_NORM_EPS, stream
        );

        // Causal SWA-2048 Attention (SM89 Split-KV Tensor Core!) + O proj + attention_conv.finish
        launch_dflash_block_swa_attn(
            q_buf, k_buf, v_buf,
            kv_k + l * layer_stride, kv_v + l * layer_stride,
            d_slot_ids, d_ctx_lens, attn_out, B, max_slots, stream,
            swa_part_o, swa_part_lse
        );
        launch_fp8_pc_linear_sm89(attn_out, lw.o_proj, h_cur, M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream);
        launch_dflash_grouped_conv(h_cur, conv_coeff, lw.attn_conv.base_kernel.as<__nv_bfloat16>(), h_conv, M, /*side=*/1, stream);

        // Residual + Post-Attn RMSNorm
        launch_dflash_add_rmsnorm(h_conv, h_res, lw.post_attention_layernorm.as<__nv_bfloat16>(), h_cur, M, 2048, DFlash2Config::RMS_NORM_EPS, stream);

        // mlp_conv.prepare -> FP8 SwiGLU MLP -> mlp_conv.finish
        backend.linear_bf16(h_cur, lw.mlp_conv.kernel_proj, conv_coeff, M, streams, stream);
        launch_dflash_grouped_conv(h_cur, conv_coeff, lw.mlp_conv.base_kernel.as<__nv_bfloat16>(), h_conv, M, /*side=*/0, stream);
        launch_fp8_pc_linear_sm89(h_conv, lw.gate_proj, mlp_gate, M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/false);
        launch_fp8_pc_linear_sm89(h_conv, lw.up_proj,   mlp_up,   M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream, /*x_already_quantized=*/true);
        launch_dflash_swiglu(mlp_gate, mlp_up, mlp_act, M, DFlash2Config::INTER_SIZE, stream);
        launch_fp8_pc_linear_sm89(mlp_act, lw.down_proj, h_conv, M, fp8_act_q, fp8_act_s, fp8_out_f32, streams, stream);
        launch_dflash_grouped_conv(h_conv, conv_coeff, lw.mlp_conv.base_kernel.as<__nv_bfloat16>(), h_cur, M, /*side=*/1, stream);
    }

    // 3. Final Residual + Plain RMSNorm -> extract slots [1..7]
    launch_dflash_add_rmsnorm(h_cur, h_res, w.final_norm.as<__nv_bfloat16>(), h_cur, M, 2048, DFlash2Config::RMS_NORM_EPS, stream);
    launch_dflash_extract_pred_hidden(h_cur, pred_hidden, B, stream);

    // 4. Shared Target lm_head + Top-16 -> CandidateSelector Lattice & Path Walk!
    if (w4_idx && w4_idx->ready && w4_ws) {
        sm89::w4_lmhead_topk_sm89(
            pred_hidden, *w4_idx, target_lm_head.raw_bf16.as<__nv_bfloat16>(), *w4_ws,
            M7, DFlash2Config::SELECTOR_TOP_K, cand_vals, cand_ids, stream
        );
    } else {
        backend.linear_bf16(pred_hidden, target_lm_head, pred_logits, M7, streams, stream);
        launch_dflash_topk16_bf16(pred_logits, cand_ids, cand_vals, M7, DFlash2Config::VOCAB_SIZE, stream);
    }
    backend.linear_bf16(pred_hidden, w.sel_hidden_proj, sel_h_proj, M7, streams, stream);
    launch_dflash_selector_score_and_walk(
        w.sel_pred_codebook.as<__nv_bfloat16>(),
        w.sel_succ_codebook.as<__nv_bfloat16>(),
        sel_h_proj, cand_ids, cand_vals, d_anchor_ids,
        d_uniforms, d_temps, d_greedy_mask,
        sel_scores, draft_tokens, draft_q_rows, B, stream
    );
}

void DFlash2Runtime::propose_batch(
    int B,
    const int32_t* host_slots,
    const int32_t* host_ctx_lens,
    const int32_t* host_anchor_ids,
    const float*   host_temps,
    const uint64_t* host_seeds,
    const __nv_bfloat16* target_embed_tokens,
    const ir::LinearWeight& target_lm_head,
    hal::KernelBackend& backend,
    hal::StreamPool& streams,
    cudaStream_t stream,
    int32_t* out_host_block_tokens_b8,
    const sm89::W4LmHeadIndex* w4_idx,
    sm89::W4LmHeadWorkspace* w4_ws
) {
    if (!enabled || B <= 0) return;
    const int M = B * 8;
    const int M7 = B * 7;

    std::vector<int8_t> h_greedy(B);
    std::vector<float> h_temps(B);
    std::vector<float> h_unif(M7, 0.5f);
    for (int b = 0; b < B; ++b) {
        float t = host_temps ? host_temps[b] : 0.0f;
        h_greedy[b] = (t <= 1e-6f) ? 1 : 0;
        h_temps[b] = std::max(t, 1e-5f);
        if (!h_greedy[b]) {
            uint64_t rng = (host_seeds ? host_seeds[b] : 0x9E3779B97F4A7C15ULL) ^ (uint64_t(host_ctx_lens[b]) * 0xBF58476D1CE4E5B9ULL);
            for (int e = 0; e < 7; ++e) {
                rng += 0x9E3779B97F4A7C15ULL;
                uint64_t z = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z ^= (z >> 31);
                h_unif[b * 7 + e] = static_cast<float>((z >> 40) + 1) / static_cast<float>(1ULL << 24);
            }
        }
    }

    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_slot_ids,    host_slots,      B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_ctx_lens,    host_ctx_lens,   B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_anchor_ids,  host_anchor_ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_temps,       h_temps.data(),  B * sizeof(float),   cudaMemcpyHostToDevice, stream));
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_greedy_mask, h_greedy.data(), B * sizeof(int8_t),  cudaMemcpyHostToDevice, stream));
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(d_uniforms,    h_unif.data(),   M7 * sizeof(float),  cudaMemcpyHostToDevice, stream));

    propose_batch_from_dev(B, target_embed_tokens, target_lm_head, backend, streams, stream, w4_idx, w4_ws);

    if (out_host_block_tokens_b8) {
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            out_host_block_tokens_b8, draft_tokens, M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream
        ));
        MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

} // namespace magnon::dflash2
