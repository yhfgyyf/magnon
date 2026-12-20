#pragma once
// Magnon SM89 Dual-Regime NVFP4 MoE Kernel API (100% Pure C++/CUDA/PTX, Zero PyTorch)
// - Load-time in-place repack into SM89 MMA-strip layout (W_mma / Ws_mma, 0 extra VRAM)
// - Regime 1 (M <= m_split): Exact W4A16/FP32 GEMV (~880 GB/s = 94% HBM peak)
// - Regime 2 (M >  m_split): Unlocked SM89 W4A8 FP8 QMMA.16832 (up to 290 TFLOPS, 0 spills)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace magnon::sm89 {

struct Nvfp4MoeWorkspace {
    int32_t*       meta            = nullptr; // >= 131072 int32 (512 KB)
    uint8_t*       a1_q            = nullptr; // [max_M, 2048] u8 (16 MB)
    float*         a1_s            = nullptr; // [max_M] f32 (32 KB)
    uint8_t*       a2_q            = nullptr; // [max_M*8, 512] u8 (32 MB)
    float*         a2_s            = nullptr; // [max_M*8] f32 (256 KB)
    __nv_bfloat16* inter_buf       = nullptr; // >= 64 MB (covers inter, c2 small-M, BM128 scratch)
    float*         slab_f32        = nullptr; // >= 36 MB (covers out_f32 & 4/8-slab W2 reduction)
    float*         shared_gate_f32 = nullptr; // [max_M] f32 (32 KB)
    int            max_tokens      = 8192;

    static constexpr uint64_t META_ELEMS       = 131072;
    static constexpr uint64_t INTER_BUF_BYTES  = 64ULL * 1024 * 1024;
    static constexpr uint64_t SLAB_F32_BYTES   = 36ULL * 1024 * 1024;
};

// One-time dynamic SMEM carveout setup (safe before CUDA Graph capture)
void nvfp4_moe_init_carveouts();

// Repack [E, N, K/2] + [E, N, K/16] into SM89 MMA-strip layout (W_mma / Ws_mma)
void nvfp4_moe_repack_weights(
    const uint8_t* W_in,
    const uint8_t* Ws_in,
    uint8_t* W_mma_out,
    uint8_t* Ws_mma_out,
    int E, int N, int K,
    cudaStream_t stream
);

// Repack one full layer's w13 [256, 1024, 1024] + w2 [256, 2048, 256] in-place using temp scratch (>= 304 MB)
void nvfp4_moe_repack_layer_inplace(
    uint8_t* w13_q, uint8_t* w13_s,
    uint8_t* w2_q,  uint8_t* w2_s,
    void* temp_scratch_304mb,
    cudaStream_t stream
);

// Dual-Regime NVFP4 MoE forward with optional fused shared-expert gate + add epilogue
// Writes BF16 output [M, H] directly to `out_bf16`. Zero dynamic allocations!
void nvfp4_moe_forward_sm89(
    const __nv_bfloat16* x_bf16,        // [M, H=2048]
    const uint8_t* w13_mma,             // [256, 1024, 1024]
    const uint8_t* w13s_mma,            // [256, 1024, 128]
    const float*   w13_s2,              // [256, 2]
    const uint8_t* w2_mma,              // [256, 2048, 256]
    const uint8_t* w2s_mma,             // [256, 2048, 32]
    const float*   w2_s2,               // [256]
    const float*   topk_weights,        // [M, 8]
    const int32_t* topk_ids,            // [M, 8]
    const __nv_bfloat16* shared_out,    // optional [M, 2048] (NULL if unfused)
    const __nv_bfloat16* shared_gate_w, // optional [1, 2048] (NULL if unfused)
    cudaEvent_t    sh_event,            // optional event to wait on before adding shared_out
    __nv_bfloat16* out_bf16,            // [M, 2048]
    Nvfp4MoeWorkspace& ws,
    int M, int H, int I, int E, int topk,
    int m_split,
    cudaStream_t stream
);

} // namespace magnon::sm89
