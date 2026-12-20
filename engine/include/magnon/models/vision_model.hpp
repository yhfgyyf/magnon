#pragma once
// Magnon Model IR — Qwen4 27-Layer BF16 Vision Tower (Qwen3VLMoeVisionModel)

#include "magnon/hal/arena.hpp"
#include "magnon/hal/kernel_registry.hpp"
#include "magnon/ir/tensor.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace magnon::vision {

struct VisionConfig {
    static constexpr int DEPTH              = 27;
    static constexpr int HIDDEN_SIZE        = 1152;
    static constexpr int INTER_SIZE         = 4304;
    static constexpr int NUM_HEADS          = 16;
    static constexpr int HEAD_DIM           = 72;   // 1152 / 16
    static constexpr int ROTARY_DIM         = 36;   // HEAD_DIM / 2
    static constexpr int HALF_ROT_PER_AXIS  = 18;   // 18 H + 18 W = 36
    static constexpr float ROPE_THETA       = 10000.0f;
    static constexpr int PATCH_SIZE         = 16;
    static constexpr int TEMPORAL_PATCH     = 2;
    static constexpr int IN_CHANNELS        = 3;
    static constexpr int PATCH_DIM          = IN_CHANNELS * TEMPORAL_PATCH * PATCH_SIZE * PATCH_SIZE; // 1536
    static constexpr int MERGE_SIZE         = 2;
    static constexpr int MERGE_UNIT         = MERGE_SIZE * MERGE_SIZE; // 4
    static constexpr int MERGER_IN_DIM      = HIDDEN_SIZE * MERGE_UNIT; // 4608
    static constexpr int OUT_HIDDEN_SIZE    = 2048;
    static constexpr int POS_EMBED_COUNT    = 2304; // 48 * 48
    static constexpr int POS_GRID_SIDE      = 48;
    static constexpr float NORM_EPS         = 1e-6f;
    static constexpr int IMAGE_PAD_TOKEN_ID = 248056;
};

struct VisionBlockWeights {
    ir::TensorView   norm1_w;   // [1152]
    ir::TensorView   norm1_b;   // [1152]
    ir::LinearWeight qkv_w;     // [3456, 1152]
    ir::TensorView   qkv_b;     // [3456]
    ir::LinearWeight proj_w;    // [1152, 1152]
    ir::TensorView   proj_b;    // [1152]
    ir::TensorView   norm2_w;   // [1152]
    ir::TensorView   norm2_b;   // [1152]
    ir::LinearWeight fc1_w;     // [4304, 1152]
    ir::TensorView   fc1_b;     // [4304]
    ir::LinearWeight fc2_w;     // [1152, 4304]
    ir::TensorView   fc2_b;     // [1152]
};

struct VisionWeights {
    ir::LinearWeight patch_proj_w; // [1152, 1536] (from [1152, 3, 2, 16, 16])
    ir::TensorView   patch_proj_b; // [1152]
    ir::TensorView   pos_embed;    // [2304, 1152]
    VisionBlockWeights blocks[VisionConfig::DEPTH];
    ir::TensorView   merger_norm_w; // [1152]
    ir::TensorView   merger_norm_b; // [1152]
    ir::LinearWeight merger_fc1_w;  // [4608, 4608]
    ir::TensorView   merger_fc1_b;  // [4608]
    ir::LinearWeight merger_fc2_w;  // [2048, 4608]
    ir::TensorView   merger_fc2_b;  // [2048]
};

struct VisionRuntime {
    bool enabled = false;
    VisionWeights w{};

    hal::StaticGpuArena scratch_arena;
    int cap_patches = 0;

    __nv_bfloat16* d_patches  = nullptr; // [N, 1536]
    __nv_bfloat16* x_cur      = nullptr; // [N, 1152]
    __nv_bfloat16* x_norm     = nullptr; // [N, 1152]
    __nv_bfloat16* qkv_buf    = nullptr; // [N, 3456]
    __nv_bfloat16* q_buf      = nullptr; // [N, 16, 72]
    __nv_bfloat16* k_buf      = nullptr; // [N, 16, 72]
    __nv_bfloat16* v_buf      = nullptr; // [N, 16, 72]
    __nv_bfloat16* attn_out   = nullptr; // [N, 1152]
    __nv_bfloat16* proj_out   = nullptr; // [N, 1152]
    __nv_bfloat16* mlp_mid    = nullptr; // [N, 4304]
    __nv_bfloat16* merge_mid  = nullptr; // [N/4, 4608]
    __nv_bfloat16* out_embeds = nullptr; // [N/4, 2048]

    bool try_bind_weights(const std::unordered_map<std::string, ir::TensorView>& tensors);
    void ensure_scratch(int num_patches);

    void encode_image(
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
    );
};

// CUDA kernel launchers (implemented in engine/kernels/sm89/vision_vit_sm89.cu)
void launch_vision_bias_pos_embed_bilinear(
    __nv_bfloat16* x,
    const __nv_bfloat16* patch_bias,
    const __nv_bfloat16* pos_embed_table,
    int grid_t, int grid_h, int grid_w,
    cudaStream_t s
);
void launch_vision_layernorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b,
    __nv_bfloat16* y,
    int N, int D, float eps,
    cudaStream_t s
);
void launch_vision_qkv_split_rope2d(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* qkv_bias,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int grid_t, int grid_h, int grid_w,
    cudaStream_t s
);
void launch_vision_full_attn(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int N,
    cudaStream_t s
);
void launch_vision_add_bias_residual(
    __nv_bfloat16* residual,
    const __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
);
void launch_vision_add_bias_inplace(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
);
void launch_vision_bias_gelu_tanh(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
);
void launch_vision_bias_gelu_exact(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
);

} // namespace magnon::vision
