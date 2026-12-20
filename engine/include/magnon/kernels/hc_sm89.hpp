#pragma once
// Magnon SM89 Fused Hyper-Connection (HC) Kernels — Zero PyTorch, Zero [M, 8192] Round-Trips!

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace magnon::sm89 {

// Small-M fused HC mix (M <= 16): x_normed [M, 8192] -> hc_tmp [M, 256] -> out [M, 2048]
void hc_mix_small_m_sm89(
    const __nv_bfloat16* x_normed, // [M, 8192]
    const __nv_bfloat16* w_down,   // [256, 8192]
    const __nv_bfloat16* w_up,     // [8192, 256]
    __nv_bfloat16* hc_tmp,         // [M, 256] scratch
    __nv_bfloat16* out,            // [M, 2048]
    int M,
    cudaStream_t stream
);

// Large-M fused HC Up + Sigmoid * x_normed + Mean(4) (takes raw `h_in = x_normed @ w_down^T`,
// applies in-place `silu(h * 0.25)` + SM89 m16n8k16 MMA up-proj without materializing [M, 8192]!)
void hc_mix_up_fuse_mma_sm89(
    __nv_bfloat16* h_in,           // [M, 256] (raw down output; mutated in-place by scale+silu)
    const __nv_bfloat16* w_up,     // [8192, 256]
    const __nv_bfloat16* x_normed, // [M, 8192]
    __nv_bfloat16* out,            // [M, 2048]
    int M,
    cudaStream_t stream
);

// Fused HC Combine + optional Next Grouped GemmaRMSNorm + optional Next Inject Gates!
// Computes:
//   res_out = residual + cur_gates * block_out   (where cur_gates either precomputed or computed from normed_residual @ cur_wi^T)
//   if next_norm_w != nullptr: next_normed = grouped_gemma_rmsnorm(res_out, next_norm_w, eps)
//   if next_wi     != nullptr: next_gates  = 2 * sigmoid((next_normed @ next_wi^T) * 0.25)
void hc_combine_and_norm_sm89(
    const __nv_bfloat16* block_out,       // [M, 2048]
    const __nv_bfloat16* residual,        // [M, 8192]
    const __nv_bfloat16* normed_residual, // [M, 8192] (used only if cur_gates == nullptr)
    const __nv_bfloat16* cur_wi,          // [4, 8192] (used only if cur_gates == nullptr)
    const float* cur_gates,               // [M, 4] or nullptr
    const __nv_bfloat16* next_wi,         // [4, 8192] or nullptr
    const __nv_bfloat16* next_norm_w,     // [8192] or nullptr
    __nv_bfloat16* res_out,               // [M, 8192] (may alias residual!)
    __nv_bfloat16* next_normed_out,       // [M, 8192] or nullptr
    float* next_gates_out,                // [M, 4] or nullptr
    int M,
    float eps,
    bool stream_res,
    cudaStream_t stream
);

} // namespace magnon::sm89
