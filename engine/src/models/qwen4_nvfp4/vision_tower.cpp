// Magnon Qwen4 27-Layer BF16 Vision Tower Binding & Forward Execution

#include "magnon/models/vision_model.hpp"
#include "magnon/hal/device.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace magnon::vision {

namespace {

ir::TensorView req_t(
    const std::unordered_map<std::string, ir::TensorView>& m,
    const std::string& name
) {
    auto it = m.find(name);
    if (it == m.end() || !it->second.valid()) {
        throw std::runtime_error("Missing vision tensor: " + name);
    }
    return it->second;
}

ir::LinearWeight bind_lin(
    const std::unordered_map<std::string, ir::TensorView>& m,
    const std::string& name,
    int64_t out_f = 0,
    int64_t in_f = 0
) {
    ir::TensorView tv = req_t(m, name);
    ir::LinearWeight lw{};
    lw.raw_bf16 = tv;
    lw.out_features = (out_f > 0) ? out_f : tv.shape[0];
    lw.in_features  = (in_f  > 0) ? in_f  : tv.shape[1];
    return lw;
}

} // namespace

bool VisionRuntime::try_bind_weights(const std::unordered_map<std::string, ir::TensorView>& tensors) {
    if (tensors.find("visual.patch_embed.proj.weight") == tensors.end()) {
        enabled = false;
        return false;
    }

    w.patch_proj_w = bind_lin(
        tensors, "visual.patch_embed.proj.weight",
        VisionConfig::HIDDEN_SIZE, VisionConfig::PATCH_DIM
    );
    w.patch_proj_b = req_t(tensors, "visual.patch_embed.proj.bias");
    w.pos_embed    = req_t(tensors, "visual.pos_embed.weight");

    for (int l = 0; l < VisionConfig::DEPTH; ++l) {
        std::string p = "visual.blocks." + std::to_string(l);
        auto& b = w.blocks[l];
        b.norm1_w = req_t(tensors, p + ".norm1.weight");
        b.norm1_b = req_t(tensors, p + ".norm1.bias");
        b.qkv_w   = bind_lin(tensors, p + ".attn.qkv.weight");
        b.qkv_b   = req_t(tensors, p + ".attn.qkv.bias");
        b.proj_w  = bind_lin(tensors, p + ".attn.proj.weight");
        b.proj_b  = req_t(tensors, p + ".attn.proj.bias");
        b.norm2_w = req_t(tensors, p + ".norm2.weight");
        b.norm2_b = req_t(tensors, p + ".norm2.bias");
        b.fc1_w   = bind_lin(tensors, p + ".mlp.linear_fc1.weight");
        b.fc1_b   = req_t(tensors, p + ".mlp.linear_fc1.bias");
        b.fc2_w   = bind_lin(tensors, p + ".mlp.linear_fc2.weight");
        b.fc2_b   = req_t(tensors, p + ".mlp.linear_fc2.bias");
    }

    w.merger_norm_w = req_t(tensors, "visual.merger.norm.weight");
    w.merger_norm_b = req_t(tensors, "visual.merger.norm.bias");
    w.merger_fc1_w  = bind_lin(tensors, "visual.merger.linear_fc1.weight");
    w.merger_fc1_b  = req_t(tensors, "visual.merger.linear_fc1.bias");
    w.merger_fc2_w  = bind_lin(tensors, "visual.merger.linear_fc2.weight");
    w.merger_fc2_b  = req_t(tensors, "visual.merger.linear_fc2.bias");

    enabled = true;
    std::fprintf(stderr, "[magnon] Qwen4 Vision Tower ready: 27L BF16 ViT (H=1152 -> merged 2048)\n");
    return true;
}

void VisionRuntime::ensure_scratch(int num_patches) {
    if (num_patches <= cap_patches) return;
    int cap = std::max(num_patches, 1024);
    cap = ((cap + 63) / 64) * 64;
    const int64_t N = cap;
    const int64_t M = N / 4;

    uint64_t sb = 0;
    auto add_s = [&](uint64_t b) { sb = hal::align_up(sb, 256) + b; };
    add_s(N * VisionConfig::PATCH_DIM * sizeof(__nv_bfloat16));
    add_s(N * VisionConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_s(N * VisionConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_s(N * VisionConfig::HIDDEN_SIZE * 3 * sizeof(__nv_bfloat16));
    add_s(N * VisionConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_s(N * VisionConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_s(N * VisionConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_s(N * VisionConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_s(N * VisionConfig::HIDDEN_SIZE * sizeof(__nv_bfloat16));
    add_s(N * VisionConfig::INTER_SIZE * sizeof(__nv_bfloat16));
    add_s(M * VisionConfig::MERGER_IN_DIM * sizeof(__nv_bfloat16));
    add_s(M * VisionConfig::OUT_HIDDEN_SIZE * sizeof(__nv_bfloat16));
    sb = hal::align_up(sb, 4096);

    scratch_arena.release();
    scratch_arena.reserve(sb);
    auto salloc = [&](__nv_bfloat16*& ptr, uint64_t cnt) {
        ptr = reinterpret_cast<__nv_bfloat16*>(scratch_arena.alloc(cnt * sizeof(__nv_bfloat16), 256));
    };
    salloc(d_patches,  N * VisionConfig::PATCH_DIM);
    salloc(x_cur,      N * VisionConfig::HIDDEN_SIZE);
    salloc(x_norm,     N * VisionConfig::HIDDEN_SIZE);
    salloc(qkv_buf,    N * VisionConfig::HIDDEN_SIZE * 3);
    salloc(q_buf,      N * VisionConfig::HIDDEN_SIZE);
    salloc(k_buf,      N * VisionConfig::HIDDEN_SIZE);
    salloc(v_buf,      N * VisionConfig::HIDDEN_SIZE);
    salloc(attn_out,   N * VisionConfig::HIDDEN_SIZE);
    salloc(proj_out,   N * VisionConfig::HIDDEN_SIZE);
    salloc(mlp_mid,    N * VisionConfig::INTER_SIZE);
    salloc(merge_mid,  M * VisionConfig::MERGER_IN_DIM);
    salloc(out_embeds, M * VisionConfig::OUT_HIDDEN_SIZE);
    cap_patches = cap;
}

void VisionRuntime::encode_image(
    const uint16_t* host_patches_bf16,
    int num_patches,
    int grid_t,
    int grid_h,
    int grid_w,
    hal::KernelBackend& backend,
    hal::StreamPool& streams,
    cudaStream_t stream,
    uint16_t* out_host_embeds_bf16,
    int* out_num_merged_tokens
) {
    if (!enabled) {
        throw std::runtime_error("VisionRuntime::encode_image called but vision weights not loaded");
    }
    if (num_patches <= 0 || num_patches != grid_t * grid_h * grid_w || (grid_h & 1) || (grid_w & 1)) {
        throw std::runtime_error("VisionRuntime::encode_image: invalid patch grid dimensions");
    }
    ensure_scratch(num_patches);

    const int N = num_patches;
    const int M = N / 4;

    // 1. Upload BF16 patches [N, 1536] -> Patch Embed GEMM -> + bias + bilinear 48x48 pos_embed
    MAGNON_CUDA_CHECK(cudaMemcpyAsync(
        d_patches, host_patches_bf16,
        static_cast<size_t>(N) * VisionConfig::PATCH_DIM * sizeof(__nv_bfloat16),
        cudaMemcpyHostToDevice, stream
    ));
    backend.linear_bf16(d_patches, w.patch_proj_w, x_cur, N, streams, stream);
    launch_vision_bias_pos_embed_bilinear(
        x_cur, w.patch_proj_b.as<__nv_bfloat16>(), w.pos_embed.as<__nv_bfloat16>(),
        grid_t, grid_h, grid_w, stream
    );

    // 2. 27 Vision Transformer Blocks
    for (int l = 0; l < VisionConfig::DEPTH; ++l) {
        const auto& b = w.blocks[l];
        launch_vision_layernorm(
            x_cur, b.norm1_w.as<__nv_bfloat16>(), b.norm1_b.as<__nv_bfloat16>(),
            x_norm, N, VisionConfig::HIDDEN_SIZE, VisionConfig::NORM_EPS, stream
        );
        backend.linear_bf16(x_norm, b.qkv_w, qkv_buf, N, streams, stream);
        launch_vision_qkv_split_rope2d(
            qkv_buf, b.qkv_b.as<__nv_bfloat16>(), q_buf, k_buf, v_buf,
            grid_t, grid_h, grid_w, stream
        );
        launch_vision_full_attn(q_buf, k_buf, v_buf, attn_out, N, stream);
        backend.linear_bf16(attn_out, b.proj_w, proj_out, N, streams, stream);
        launch_vision_add_bias_residual(
            x_cur, proj_out, b.proj_b.as<__nv_bfloat16>(), N, VisionConfig::HIDDEN_SIZE, stream
        );

        launch_vision_layernorm(
            x_cur, b.norm2_w.as<__nv_bfloat16>(), b.norm2_b.as<__nv_bfloat16>(),
            x_norm, N, VisionConfig::HIDDEN_SIZE, VisionConfig::NORM_EPS, stream
        );
        backend.linear_bf16(x_norm, b.fc1_w, mlp_mid, N, streams, stream);
        launch_vision_bias_gelu_tanh(
            mlp_mid, b.fc1_b.as<__nv_bfloat16>(), N, VisionConfig::INTER_SIZE, stream
        );
        backend.linear_bf16(mlp_mid, b.fc2_w, proj_out, N, streams, stream);
        launch_vision_add_bias_residual(
            x_cur, proj_out, b.fc2_b.as<__nv_bfloat16>(), N, VisionConfig::HIDDEN_SIZE, stream
        );
    }

    // 3. Patch Merger: LayerNorm(1152) -> view [N/4, 4608] -> fc1+bias+GELU -> fc2+bias -> [N/4, 2048]
    launch_vision_layernorm(
        x_cur, w.merger_norm_w.as<__nv_bfloat16>(), w.merger_norm_b.as<__nv_bfloat16>(),
        x_norm, N, VisionConfig::HIDDEN_SIZE, VisionConfig::NORM_EPS, stream
    );
    backend.linear_bf16(x_norm, w.merger_fc1_w, merge_mid, M, streams, stream);
    launch_vision_bias_gelu_exact(
        merge_mid, w.merger_fc1_b.as<__nv_bfloat16>(), M, VisionConfig::MERGER_IN_DIM, stream
    );
    backend.linear_bf16(merge_mid, w.merger_fc2_w, out_embeds, M, streams, stream);
    launch_vision_add_bias_inplace(
        out_embeds, w.merger_fc2_b.as<__nv_bfloat16>(), M, VisionConfig::OUT_HIDDEN_SIZE, stream
    );

    if (out_num_merged_tokens) *out_num_merged_tokens = M;
    if (out_host_embeds_bf16) {
        MAGNON_CUDA_CHECK(cudaMemcpyAsync(
            out_host_embeds_bf16, out_embeds,
            static_cast<size_t>(M) * VisionConfig::OUT_HIDDEN_SIZE * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToHost, stream
        ));
    }
    MAGNON_CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace magnon::vision
