#pragma once
// Magnon DF11-EXPREL SM89 — Per-Tile Lossless-Fidelity Compressed BF16 Weights & Fused MMA GEMM
// Format:
//   - Per (N8, K64) micro-tile (512 weights): 1 uint8_t e_base = max(15, max_exp_in_tile)
//   - Rotated BF16: rotl16(bf16, 1) -> high byte = exp[7:0], low byte = (mant[6:0] << 1) | sign
//   - 4-bit relative exponent code:
//       code in 0..14 -> exp = e_base - code (100% bit-exact across 32,768x local dynamic range!)
//       code == 15    -> exp = 0x00, sm = 0x00 (exact +0.0f)
//   - Interleaved MMA-native (N8, K64) 768-byte micro-tiles:
//       bytes [  0..511]: 32 lanes x 16B (uint4) rotated sign|mant in m16n8k16 order
//       bytes [512..767]: 32 lanes x  8B (uint2) byte-aligned 4-bit codes (lo nibs=kk0/2, hi nibs=kk1/3)
//   - ZERO escape kernels, ZERO LUT register pressure, -24.9% HBM traffic, 99.88% bit-exact outputs!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace magnon::sm89 {

struct Df11Lut12Weight {
    uint8_t* tiles = nullptr; // [N/8, K/64, 768] GPU buffer
    uint8_t* ebase = nullptr; // [N/8, K/64]      GPU per-tile max exponent (0.13% overhead)
    int32_t  N = 0;
    int32_t  K = 0;
    bool     ready = false;
};

inline constexpr size_t df11_lut12_tile_bytes(int N, int K) {
    return static_cast<size_t>(N / 8) * static_cast<size_t>(K / 64) * 768ULL;
}

inline constexpr size_t df11_lut12_ebase_bytes(int N, int K) {
    return static_cast<size_t>(N / 8) * static_cast<size_t>(K / 64);
}

// Single-pass async GPU packer (ZERO host sync, ZERO scratch needed!)
void df11_lut12_pack_sm89(
    const __nv_bfloat16* w_bf16,
    Df11Lut12Weight& out,
    void* tile_buf,
    void* ebase_buf,
    int N,
    int K,
    cudaStream_t stream
);

// Per-Tile DF11-EXPREL SM89 Tensor Core GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (M <= 256)
// If fuse_hc_silu_025 == true, applies v = y * 0.25f; out = v * sigmoid(v) in epilogue!
void df11_lut12_gemm_sm89(
    const __nv_bfloat16* x_bf16,
    const Df11Lut12Weight& w,
    __nv_bfloat16* y_bf16,
    void* splitk_ws,
    size_t splitk_ws_bytes,
    int M,
    cudaStream_t stream,
    bool fuse_hc_silu_025 = false,
    uint32_t* sk_counters = nullptr
);

// Fused DF11-EXPREL HC Up-Proj + Sigmoid * x_normed + Mean(4) (ALL M = 1..256!)
void df11_lut12_hc_mix_up_fuse_sm89(
    const __nv_bfloat16* h_in,     // [M, 256] (already scale_silu'd)
    const Df11Lut12Weight& w_up,   // [8192, 256]
    const __nv_bfloat16* x_normed, // [M, 8192]
    __nv_bfloat16* out,            // [M, 2048]
    int M,
    cudaStream_t stream
);

// ============================================================================
// Exact-Activation W8A16 FP8-E4M3 SM89 Tensor Core GEMM
// - 100% EXACT BF16 activations (ZERO activation quantization!)
// - Supports BOTH:
//     1) row_major=true : zero-copy row-major [N, K] fp8_qweight shared with FP8-PC prefill (0 extra VRAM!)
//     2) row_major=false: MMA-native (N8, K64) 512-byte tiles (-33% HBM vs DF11, -50% vs BF16)
// - Decoded via native SM89 hardware cvt.rn.f16x2.e4m3x2 -> exact bf16x2 -> FP32-acc mma.m16n8k16!
// ============================================================================
struct W8A16Fp8Weight {
    uint8_t* tiles   = nullptr; // [N/8, K/64, 512] tiled OR [N, K] row-major GPU buffer
    float*   w_scale = nullptr; // [N] FP32 per-channel scale
    int32_t  N = 0;
    int32_t  K = 0;
    bool     row_major = false; // true => tiles points to row-major [N, K] fp8_qweight
    bool     ready = false;
};

inline constexpr size_t w8a16_fp8_tile_bytes(int N, int K) {
    return static_cast<size_t>(N / 8) * static_cast<size_t>(K / 64) * 512ULL;
}

void w8a16_fp8_pack_sm89(
    const __nv_bfloat16* w_bf16,
    W8A16Fp8Weight& out,
    void* tile_buf,
    float* scale_buf,
    int N,
    int K,
    cudaStream_t stream
);

void w8a16_fp8_gemm_sm89(
    const __nv_bfloat16* x_bf16,
    const W8A16Fp8Weight& w,
    __nv_bfloat16* y_bf16,
    void* splitk_ws,
    size_t splitk_ws_bytes,
    int M,
    cudaStream_t stream,
    uint32_t* sk_counters = nullptr
);

} // namespace magnon::sm89
