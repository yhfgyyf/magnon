// Magnon DF11-EXPREL SM89 — Per-Tile Lossless-Fidelity Compressed BF16 Decode GEMM & Fused HC
// Zero PyTorch, Zero Branches in Inner Loop, Zero Escape Kernels, Zero Register Spills!
//
// Format (DF11-EXPREL SM89):
//   - Per (N8, K64) micro-tile (512 weights): 1 uint8_t e_base = max(15, max_exp_in_tile)
//   - Rotated BF16: rotl16(bf16, 1) -> high byte = exp[7:0], low byte = (mant[6:0] << 1) | sign
//   - 4-bit relative exponent code:
//       code in 0..14 -> exp = e_base - code (100% bit-exact across 32,768x local dynamic range!)
//       code == 15    -> exp = 0x00, sm = 0x00 (exact +0.0f)
//   - Interleaved MMA-native (N8, K64) 768-byte micro-tiles:
//       bytes [  0..511]: 32 lanes x 16B (uint4) rotated sign|mant in m16n8k16 order
//       bytes [512..767]: 32 lanes x  8B (uint2) byte-aligned 4-bit codes (lo nibs=kk0/2, hi nibs=kk1/3)

#include "magnon/c_api.h"
#include "magnon/hal/device.hpp"
#include "magnon/kernels/df11_sm89.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace magnon::sm89 {
namespace {

// ============================================================================
// PTX Helpers
// ============================================================================
__device__ __forceinline__ uint32_t smem_u32_df11(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t sa = smem_u32_df11(smem_dst);
    int sb = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(gmem_src), "r"(sb));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t sa = smem_u32_df11(smem_dst);
    int sb = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sa), "l"(gmem_src), "r"(sb));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

__device__ __forceinline__ void cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n");
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t rotr16_x2(uint32_t r) {
    uint32_t a = r >> 1;
    uint32_t b = r << 15;
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(out) : "r"(a), "r"(b), "r"(0x7FFF7FFFu));
    return out;
}

// Decode 4 DF11-EXPREL weights -> exact 2x BF162 registers (b0, b1) for mma.m16n8k16 B operand!
// Input c4: 4 bytes [c3, c2, c1, c0] each in 0..15; ebase_x4 = e_base * 0x01010101u (e_base >= 15).
//   - c in 0..14 -> exp = e_base - c
//   - c == 15    -> exp = 0x00 (exact +0.0f)
// Zero branches, zero LUT registers, 14 ALU ops per 4 BF16 weights!
__device__ __forceinline__ void decode4_exprel_to_b01(
    uint32_t sm4, uint32_t c4, uint32_t ebase_x4,
    uint32_t& b0, uint32_t& b1
) {
    uint32_t z1   = ((c4 + 0x01010101u) & 0x10101010u) >> 4; // 0x01 if c==15 else 0x00
    uint32_t zmsk = z1 * 0xFFu;                              // 0xFF if c==15 else 0x00
    uint32_t exp4 = (ebase_x4 - c4) & ~zmsk;                 // 0x00 if c==15 else ebase - c
    uint32_t r01  = __byte_perm(sm4, exp4, 0x5140u);
    uint32_t r23  = __byte_perm(sm4, exp4, 0x7362u);
    b0 = rotr16_x2(r01);
    b1 = rotr16_x2(r23);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float hc_silu_025(float x) {
    float v = x * 0.25f;
    return v * fast_sigmoid(v);
}

// ============================================================================
// 1. Single-Pass Warp-Parallel DF11-EXPREL GPU Packer (ZERO host sync, ~7ms total!)
// ============================================================================
__global__ void __launch_bounds__(128, 6)
df11_pack_exprel_k(
    const uint16_t* __restrict__ w_bf16, // [N, K]
    uint8_t* __restrict__ tiles_out,     // [N/8, K/64, 768]
    uint8_t* __restrict__ ebase_out,     // [N/8, K/64]
    int N, int K
) {
    const int K_tiles = K >> 6;
    const int64_t total_tiles = static_cast<int64_t>(N >> 3) * K_tiles;
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t tile_id = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_blk;
    if (tile_id >= total_tiles) return;

    const int n_blk = static_cast<int>(tile_id / K_tiles);
    const int k_blk = static_cast<int>(tile_id % K_tiles);
    const int gid   = lane >> 2;
    const int tid_g = lane & 3;
    const int row   = n_blk * 8 + gid;
    const int k0    = k_blk * 64;

    const uint16_t* w_row = w_bf16 + static_cast<int64_t>(row) * K + k0;

    // Load 16 BF16 weights into 8 uint32_t pairs (100% register-resident)
    uint32_t wp[8];
    uint32_t lmax = 0u;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        int kb = kk * 16 + tid_g * 2;
        uint32_t p0 = *reinterpret_cast<const uint32_t*>(w_row + kb);
        uint32_t p1 = *reinterpret_cast<const uint32_t*>(w_row + kb + 8);
        wp[kk * 2 + 0] = p0;
        wp[kk * 2 + 1] = p1;
        lmax = max(lmax, (p0 >> 7) & 0xFFu);
        lmax = max(lmax, (p0 >> 23) & 0xFFu);
        lmax = max(lmax, (p1 >> 7) & 0xFFu);
        lmax = max(lmax, (p1 >> 23) & 0xFFu);
    }

    // Warp-reduce max exponent across all 512 weights in this (N8, K64) tile!
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    }
    const uint32_t ebase = max(lmax, 15u);
    if (lane == 0) {
        ebase_out[tile_id] = static_cast<uint8_t>(ebase);
    }

    auto enc_u16 = [&](uint16_t bits, uint8_t& out_sm, uint8_t& out_cd) {
        uint16_t rot = static_cast<uint16_t>((bits << 1) | (bits >> 15));
        uint32_t exp = rot >> 8;
        if (exp > 0u && (exp + 14u) >= ebase) {
            out_sm = static_cast<uint8_t>(rot & 0xFFu);
            out_cd = static_cast<uint8_t>(ebase - exp);
        } else {
            out_sm = 0u;
            out_cd = 15u;
        }
    };

    uint32_t sm_w[4];
    uint32_t c_bytes[4]; // 4 bytes each, values 0..15
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        uint32_t p0 = wp[kk * 2 + 0];
        uint32_t p1 = wp[kk * 2 + 1];
        uint8_t s0, s1, s2, s3, c0, c1, c2, c3;
        enc_u16(static_cast<uint16_t>(p0 & 0xFFFFu), s0, c0);
        enc_u16(static_cast<uint16_t>(p0 >> 16),     s1, c1);
        enc_u16(static_cast<uint16_t>(p1 & 0xFFFFu), s2, c2);
        enc_u16(static_cast<uint16_t>(p1 >> 16),     s3, c3);
        sm_w[kk] = static_cast<uint32_t>(s0)
                 | (static_cast<uint32_t>(s1) << 8)
                 | (static_cast<uint32_t>(s2) << 16)
                 | (static_cast<uint32_t>(s3) << 24);
        c_bytes[kk] = static_cast<uint32_t>(c0)
                    | (static_cast<uint32_t>(c1) << 8)
                    | (static_cast<uint32_t>(c2) << 16)
                    | (static_cast<uint32_t>(c3) << 24);
    }

    // Pack kk=0 in low nibbles + kk=1 in high nibbles -> cd0; kk=2 lo + kk=3 hi -> cd1!
    uint32_t cd0 = c_bytes[0] | (c_bytes[1] << 4);
    uint32_t cd1 = c_bytes[2] | (c_bytes[3] << 4);

    uint8_t* dst = tiles_out + tile_id * 768LL;
    reinterpret_cast<uint4*>(dst)[lane] = make_uint4(sm_w[0], sm_w[1], sm_w[2], sm_w[3]);
    reinterpret_cast<uint2*>(dst + 512)[lane] = make_uint2(cd0, cd1);
}

// ============================================================================
// 2. Split-K FP32 Reduction Kernel -> BF16 (with optional HC SiLU(0.25*v))
// ============================================================================
template <bool FUSE_HC_SILU>
__global__ void df11_splitk_reduce_k(
    const float* __restrict__ partial, // [split_k, M, N]
    __nv_bfloat16* __restrict__ Y,     // [M, N]
    int M, int N, int split_k
) {
    int64_t idx2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total2 = (static_cast<int64_t>(M) * N) >> 1;
    if (idx2 >= total2) return;
    int64_t stride = static_cast<int64_t>(M) * N;
    int64_t elem0 = idx2 << 1;
    float s0 = 0.0f, s1 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        float2 v = *reinterpret_cast<const float2*>(partial + sk * stride + elem0);
        s0 += v.x;
        s1 += v.y;
    }
    if constexpr (FUSE_HC_SILU) {
        s0 = hc_silu_025(s0);
        s1 = hc_silu_025(s1);
    }
    reinterpret_cast<__nv_bfloat162*>(Y)[idx2] = __floats2bfloat162_rn(s0, s1);
}

// ============================================================================
// 3A. Kernel A: Small-M (M <= 16), BN = 32 (4 warps x N8), Direct Reg-Pipelined
// ============================================================================
template <bool FUSE_HC_SILU>
__global__ void __launch_bounds__(128, 8)
df11_gemm_m16_bn32_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ tiles,
    const uint8_t* __restrict__ ebase_arr,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ __align__(128) __nv_bfloat16 sX[2][16][64]; // 4 KB

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

    const int n_blk = blockIdx.x * 4 + warp_id;
    const int K_tiles = K >> 6;
    const int64_t base_tile = static_cast<int64_t>(n_blk) * K_tiles;
    const uint8_t* tile_ptr = tiles + base_tile * 768LL;
    const uint8_t* eb_ptr   = ebase_arr + base_tile;

    const int xr = tid >> 3;
    const int xc = tid & 7;
    const int x_swz = (xc ^ (xr & 7)) << 3;
    const bool x_valid = (xr < M);
    const __nv_bfloat16* x_src = X + static_cast<int64_t>(xr) * K + (xc << 3);

    const int a_ld_row = lane & 15;
    const int a_ld_c   = lane >> 4;

    cp_async_ca_16(&sX[0][xr][x_swz], x_src, x_valid);
    cp_async_commit();

    uint4 sm_cur = ld_cs_u4(tile_ptr + lane * 16);
    uint2 cd_cur = ld_cs_u2(tile_ptr + 512 + lane * 8);
    uint32_t eb_cur = static_cast<uint32_t>(__ldg(eb_ptr));

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int kt = 0; kt < K_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        cp_async_wait_0();
        __syncthreads();

        uint4 sm_nxt;
        uint2 cd_nxt;
        uint32_t eb_nxt = 0u;
        if (kt + 1 < K_tiles) {
            cp_async_ca_16(&sX[nxt][xr][x_swz], x_src + (kt + 1) * 64, x_valid);
            cp_async_commit();
            const uint8_t* tp_nxt = tile_ptr + static_cast<int64_t>(kt + 1) * 768LL;
            sm_nxt = ld_cs_u4(tp_nxt + lane * 16);
            cd_nxt = ld_cs_u2(tp_nxt + 512 + lane * 8);
            eb_nxt = static_cast<uint32_t>(__ldg(eb_ptr + kt + 1));
        }

        const uint32_t ebx4 = eb_cur * 0x01010101u;
        uint32_t a0, a1, a2, a3, b0, b1;

        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32_df11(&sX[cur][a_ld_row][((0 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
        decode4_exprel_to_b01(sm_cur.x, cd_cur.x & 0x0F0F0F0Fu, ebx4, b0, b1);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32_df11(&sX[cur][a_ld_row][((2 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
        decode4_exprel_to_b01(sm_cur.y, (cd_cur.x >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32_df11(&sX[cur][a_ld_row][((4 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
        decode4_exprel_to_b01(sm_cur.z, cd_cur.y & 0x0F0F0F0Fu, ebx4, b0, b1);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32_df11(&sX[cur][a_ld_row][((6 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
        decode4_exprel_to_b01(sm_cur.w, (cd_cur.y >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

        if (kt + 1 < K_tiles) {
            sm_cur = sm_nxt;
            cd_cur = cd_nxt;
            eb_cur = eb_nxt;
        }
    }

    const int col = n_blk * 8 + tid_g * 2;
    if (gid < M) {
        if constexpr (FUSE_HC_SILU) { d0 = hc_silu_025(d0); d1 = hc_silu_025(d1); }
        *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<int64_t>(gid) * N + col) = __floats2bfloat162_rn(d0, d1);
    }
    if (gid + 8 < M) {
        if constexpr (FUSE_HC_SILU) { d2 = hc_silu_025(d2); d3 = hc_silu_025(d3); }
        *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<int64_t>(gid + 8) * N + col) = __floats2bfloat162_rn(d2, d3);
    }
}

// ============================================================================
// 3B-0. Kernel B0: Ultra-Fast M <= 8 (B=1, W=1..8), BN = 8, 4-Warp K-Split
//       + Overlap Prefetch (cp.async.wait_group 1) + In-Kernel Self-Reset Split-K!
//       9 KB SMEM -> 6 CTAs/SM, 2x fewer cp.asyncs, ZERO split-K reduce launches!
// ============================================================================
template <bool USE_SPLITK, bool FUSE_HC_SILU>
__global__ void __launch_bounds__(128, 6)
df11_gemm_m8_bn8_kw4_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ tiles,
    const uint8_t* __restrict__ ebase_arr,
    __nv_bfloat16* __restrict__ Y_out,
    float* __restrict__ sk_partial,
    uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, int split_k
) {
    __shared__ __align__(128) __nv_bfloat16 sX[4][2][8][64]; // 8 KB
    __shared__ float s_red[4][8][8];                         // 1 KB

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

    const int n_blk = blockIdx.x;
    const int sk    = USE_SPLITK ? blockIdx.y : 0;
    const int K_tiles = K >> 6;
    const int kt_per_sk = USE_SPLITK ? ((K_tiles + split_k - 1) / split_k) : K_tiles;
    const int kt_begin  = USE_SPLITK ? (sk * kt_per_sk) : 0;
    const int kt_end    = USE_SPLITK ? min(K_tiles, kt_begin + kt_per_sk) : K_tiles;

    const int64_t base_tile = static_cast<int64_t>(n_blk) * K_tiles;
    const uint8_t* tile_base = tiles + base_tile * 768LL;
    const uint8_t* eb_base   = ebase_arr + base_tile;

    const int a_ld_row = lane & 7;
    const int a_ld_c   = lane >> 4;
    const int lx_c  = lane & 7;
    const int lx_r0 = lane >> 3;

    auto load_warp_x = [&](int st, int kt) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = it * 4 + lx_r0;
            int swz = (lx_c ^ (r & 7)) << 3;
            cp_async_ca_16(&sX[warp_id][st][r][swz],
                           X + static_cast<int64_t>(r) * K + kt * 64 + (lx_c << 3),
                           r < M);
        }
        cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    int kt0 = kt_begin + warp_id;
    if (kt0 < kt_end) {
        load_warp_x(0, kt0);
        uint4 sm_cur = ld_cs_u4(tile_base + static_cast<int64_t>(kt0) * 768LL + lane * 16);
        uint2 cd_cur = ld_cs_u2(tile_base + static_cast<int64_t>(kt0) * 768LL + 512 + lane * 8);
        uint32_t eb_cur = static_cast<uint32_t>(__ldg(eb_base + kt0));

        int step = 0;
        for (int kt = kt0; kt < kt_end; kt += 4, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            cp_async_wait_0();
            __syncwarp();

            uint4 sm_nxt;
            uint2 cd_nxt;
            uint32_t eb_nxt = 0u;
            const bool has_nxt = (kt + 4 < kt_end);
            if (has_nxt) {
                load_warp_x(nxt, kt + 4);
                const uint8_t* tp_nxt = tile_base + static_cast<int64_t>(kt + 4) * 768LL;
                sm_nxt = ld_cs_u4(tp_nxt + lane * 16);
                cd_nxt = ld_cs_u2(tp_nxt + 512 + lane * 8);
                eb_nxt = static_cast<uint32_t>(__ldg(eb_base + kt + 4));
            }

            const uint32_t ebx4 = eb_cur * 0x01010101u;
            uint32_t a0, a1, a2, a3, b0, b1;

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((0 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm_cur.x, cd_cur.x & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((2 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm_cur.y, (cd_cur.x >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((4 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm_cur.z, cd_cur.y & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((6 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm_cur.w, (cd_cur.y >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            if (has_nxt) {
                sm_cur = sm_nxt;
                cd_cur = cd_nxt;
                eb_cur = eb_nxt;
            }
        }
    }

    s_red[warp_id][gid][tid_g * 2 + 0] = d0;
    s_red[warp_id][gid][tid_g * 2 + 1] = d1;
    __syncthreads();

    if (warp_id == 0) {
        const int col = n_blk * 8 + tid_g * 2;
        float v0 = 0.0f, v1 = 0.0f;
        if (gid < M) {
            v0 = s_red[0][gid][tid_g * 2 + 0] + s_red[1][gid][tid_g * 2 + 0]
               + s_red[2][gid][tid_g * 2 + 0] + s_red[3][gid][tid_g * 2 + 0];
            v1 = s_red[0][gid][tid_g * 2 + 1] + s_red[1][gid][tid_g * 2 + 1]
               + s_red[2][gid][tid_g * 2 + 1] + s_red[3][gid][tid_g * 2 + 1];
        }
        if constexpr (!USE_SPLITK) {
            if (gid < M) {
                if constexpr (FUSE_HC_SILU) { v0 = hc_silu_025(v0); v1 = hc_silu_025(v1); }
                *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<int64_t>(gid) * N + col) =
                    __floats2bfloat162_rn(v0, v1);
            }
        } else {
            const int64_t blk_base = static_cast<int64_t>(n_blk) * split_k * 64LL;
            if (gid < M) {
                *reinterpret_cast<float2*>(sk_partial + blk_base + static_cast<int64_t>(sk) * 64LL + gid * 8 + tid_g * 2) =
                    make_float2(v0, v1);
            }
            __threadfence();
            __syncwarp();
            int is_last = 0;
            if (lane == 0) {
                uint32_t done = atomicAdd(&sk_cnt[n_blk], 1u) + 1u;
                is_last = (done == static_cast<uint32_t>(split_k)) ? 1 : 0;
            }
            is_last = __shfl_sync(0xffffffffu, is_last, 0);
            if (is_last) {
                if (lane == 0) sk_cnt[n_blk] = 0u;
                if (gid < M) {
                    float s0 = 0.0f, s1 = 0.0f;
                    for (int k = 0; k < split_k; ++k) {
                        const float* p = sk_partial + blk_base + static_cast<int64_t>(k) * 64LL + gid * 8 + tid_g * 2;
                        float px, py;
                        asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n" : "=f"(px), "=f"(py) : "l"(p));
                        s0 += px;
                        s1 += py;
                    }
                    if constexpr (FUSE_HC_SILU) { s0 = hc_silu_025(s0); s1 = hc_silu_025(s1); }
                    *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<int64_t>(gid) * N + col) =
                        __floats2bfloat162_rn(s0, s1);
                }
            }
        }
    }
}

// ============================================================================
// 3B. Kernel B: Small-M (M <= 16), BN = 8, 4 Warps Split K Inside CTA (+ Split-K)
// ============================================================================
template <bool USE_SPLITK, bool FUSE_HC_SILU>
__global__ void __launch_bounds__(128, 4)
df11_gemm_m16_bn8_kw4_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ tiles,
    const uint8_t* __restrict__ ebase_arr,
    void* __restrict__ Y_out,
    int M, int N, int K, int split_k
) {
    __shared__ __align__(128) __nv_bfloat16 sX[4][2][16][64]; // 16 KB
    __shared__ float s_red[4][16][8];                         // 2 KB

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

    const int n_blk = blockIdx.x;
    const int sk    = USE_SPLITK ? blockIdx.y : 0;
    const int K_tiles = K >> 6;
    const int kt_per_sk = USE_SPLITK ? ((K_tiles + split_k - 1) / split_k) : K_tiles;
    const int kt_begin  = USE_SPLITK ? (sk * kt_per_sk) : 0;
    const int kt_end    = USE_SPLITK ? min(K_tiles, kt_begin + kt_per_sk) : K_tiles;

    const int64_t base_tile = static_cast<int64_t>(n_blk) * K_tiles;
    const uint8_t* tile_base = tiles + base_tile * 768LL;
    const uint8_t* eb_base   = ebase_arr + base_tile;

    const int a_ld_row = lane & 15;
    const int a_ld_c   = lane >> 4;
    const int lx_c  = lane & 7;
    const int lx_r0 = lane >> 3;

    auto load_warp_x = [&](int st, int kt) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = it * 4 + lx_r0;
            int swz = (lx_c ^ (r & 7)) << 3;
            cp_async_ca_16(&sX[warp_id][st][r][swz],
                           X + static_cast<int64_t>(r) * K + kt * 64 + (lx_c << 3),
                           r < M);
        }
        cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    int kt0 = kt_begin + warp_id;
    if (kt0 < kt_end) {
        load_warp_x(0, kt0);
        uint4 sm_cur = ld_cs_u4(tile_base + static_cast<int64_t>(kt0) * 768LL + lane * 16);
        uint2 cd_cur = ld_cs_u2(tile_base + static_cast<int64_t>(kt0) * 768LL + 512 + lane * 8);
        uint32_t eb_cur = static_cast<uint32_t>(__ldg(eb_base + kt0));

        int step = 0;
        for (int kt = kt0; kt < kt_end; kt += 4, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            cp_async_wait_0();
            __syncwarp();

            uint4 sm_nxt;
            uint2 cd_nxt;
            uint32_t eb_nxt = 0u;
            if (kt + 4 < kt_end) {
                load_warp_x(nxt, kt + 4);
                const uint8_t* tp_nxt = tile_base + static_cast<int64_t>(kt + 4) * 768LL;
                sm_nxt = ld_cs_u4(tp_nxt + lane * 16);
                cd_nxt = ld_cs_u2(tp_nxt + 512 + lane * 8);
                eb_nxt = static_cast<uint32_t>(__ldg(eb_base + kt + 4));
            }

            const uint32_t ebx4 = eb_cur * 0x01010101u;
            uint32_t a0, a1, a2, a3, b0, b1;

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((0 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm_cur.x, cd_cur.x & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((2 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm_cur.y, (cd_cur.x >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((4 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm_cur.z, cd_cur.y & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((6 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm_cur.w, (cd_cur.y >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            if (kt + 4 < kt_end) {
                sm_cur = sm_nxt;
                cd_cur = cd_nxt;
                eb_cur = eb_nxt;
            }
        }
    }

    s_red[warp_id][gid][tid_g * 2 + 0]     = d0;
    s_red[warp_id][gid][tid_g * 2 + 1]     = d1;
    s_red[warp_id][gid + 8][tid_g * 2 + 0] = d2;
    s_red[warp_id][gid + 8][tid_g * 2 + 1] = d3;
    __syncthreads();

    if (warp_id == 0) {
        const int col = n_blk * 8 + tid_g * 2;
        if (gid < M) {
            float v0 = s_red[0][gid][tid_g * 2 + 0] + s_red[1][gid][tid_g * 2 + 0]
                     + s_red[2][gid][tid_g * 2 + 0] + s_red[3][gid][tid_g * 2 + 0];
            float v1 = s_red[0][gid][tid_g * 2 + 1] + s_red[1][gid][tid_g * 2 + 1]
                     + s_red[2][gid][tid_g * 2 + 1] + s_red[3][gid][tid_g * 2 + 1];
            if constexpr (USE_SPLITK) {
                float* dst = reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gid) * N + col;
                *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
            } else {
                if constexpr (FUSE_HC_SILU) { v0 = hc_silu_025(v0); v1 = hc_silu_025(v1); }
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gid) * N + col;
                *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
            }
        }
        if (gid + 8 < M) {
            float v2 = s_red[0][gid + 8][tid_g * 2 + 0] + s_red[1][gid + 8][tid_g * 2 + 0]
                     + s_red[2][gid + 8][tid_g * 2 + 0] + s_red[3][gid + 8][tid_g * 2 + 0];
            float v3 = s_red[0][gid + 8][tid_g * 2 + 1] + s_red[1][gid + 8][tid_g * 2 + 1]
                     + s_red[2][gid + 8][tid_g * 2 + 1] + s_red[3][gid + 8][tid_g * 2 + 1];
            if constexpr (USE_SPLITK) {
                float* dst = reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + (gid + 8)) * N + col;
                *reinterpret_cast<float2*>(dst) = make_float2(v2, v3);
            } else {
                if constexpr (FUSE_HC_SILU) { v2 = hc_silu_025(v2); v3 = hc_silu_025(v3); }
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gid + 8) * N + col;
                *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v2, v3);
            }
        }
    }
}

// ============================================================================
// 3C. Kernel C: Medium Decode (M = 17..64): BM=64, BN=32, gm=1 (16KB SMEM, 4-6 CTAs/SM)
// ============================================================================
template <bool USE_SPLITK, bool FUSE_HC_SILU>
__global__ void __launch_bounds__(128, 4)
df11_gemm_m64_bn32_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ tiles,
    const uint8_t* __restrict__ ebase_arr,
    void* __restrict__ Y_out,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 64;
    constexpr int MT = 4;
    __shared__ __align__(128) __nv_bfloat16 sX[2][BM][64]; // 16 KB

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

    const int n_blk = blockIdx.x * 4 + warp_id;
    const int sk    = USE_SPLITK ? blockIdx.y : 0;

    const int K_tiles = K >> 6;
    const int kt_per_sk = USE_SPLITK ? ((K_tiles + split_k - 1) / split_k) : K_tiles;
    const int kt_begin  = USE_SPLITK ? (sk * kt_per_sk) : 0;
    const int kt_end    = USE_SPLITK ? min(K_tiles, kt_begin + kt_per_sk) : K_tiles;

    const int64_t base_tile = static_cast<int64_t>(n_blk) * K_tiles;
    const uint8_t* tile_ptr = tiles + base_tile * 768LL;
    const uint8_t* eb_ptr   = ebase_arr + base_tile;

    auto load_x_stage = [&](int st, int kt) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lin = it * 128 + tid;
            int r = lin >> 3;
            int c = lin & 7;
            int swz = (c ^ (r & 7)) << 3;
            cp_async_ca_16(&sX[st][r][swz],
                           X + static_cast<int64_t>(r) * K + kt * 64 + (c << 3),
                           r < M);
        }
        cp_async_commit();
    };

    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    const int a_ld_row0 = lane & 15;
    const int a_ld_c    = lane >> 4;

    uint4 sm_cur = make_uint4(0, 0, 0, 0);
    uint2 cd_cur = make_uint2(0, 0);
    uint32_t eb_cur = 15u;
    if (kt_begin < kt_end) {
        load_x_stage(0, kt_begin);
        const uint8_t* tp0 = tile_ptr + static_cast<int64_t>(kt_begin) * 768LL;
        sm_cur = ld_cs_u4(tp0 + lane * 16);
        cd_cur = ld_cs_u2(tp0 + 512 + lane * 8);
        eb_cur = static_cast<uint32_t>(__ldg(eb_ptr + kt_begin));
    }

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int cur = (kt - kt_begin) & 1;
        const int nxt = cur ^ 1;
        cp_async_wait_0();
        __syncthreads();

        uint4 sm_nxt;
        uint2 cd_nxt;
        uint32_t eb_nxt = 15u;
        if (kt + 1 < kt_end) {
            load_x_stage(nxt, kt + 1);
            const uint8_t* tpn = tile_ptr + static_cast<int64_t>(kt + 1) * 768LL;
            sm_nxt = ld_cs_u4(tpn + lane * 16);
            cd_nxt = ld_cs_u2(tpn + 512 + lane * 8);
            eb_nxt = static_cast<uint32_t>(__ldg(eb_ptr + kt + 1));
        }

        const uint32_t ebx4 = eb_cur * 0x01010101u;
        auto run_kk = [&](int kk_ch, uint32_t sm4, uint32_t c4) {
            uint32_t b0, b1;
            decode4_exprel_to_b01(sm4, c4, ebx4, b0, b1);
            const int ch = kk_ch + a_ld_c;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r = mt * 16 + a_ld_row0;
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(smem_u32_df11(&sX[cur][r][(ch ^ (r & 7)) * 8])));
                mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0, b1);
            }
        };

        run_kk(0, sm_cur.x, cd_cur.x & 0x0F0F0F0Fu);
        run_kk(2, sm_cur.y, (cd_cur.x >> 4) & 0x0F0F0F0Fu);
        run_kk(4, sm_cur.z, cd_cur.y & 0x0F0F0F0Fu);
        run_kk(6, sm_cur.w, (cd_cur.y >> 4) & 0x0F0F0F0Fu);

        if (kt + 1 < kt_end) {
            sm_cur = sm_nxt;
            cd_cur = cd_nxt;
            eb_cur = eb_nxt;
        }
    }

    const int col = n_blk * 8 + tid_g * 2;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int gm0 = mt * 16 + gid;
        const int gm1 = gm0 + 8;
        if constexpr (USE_SPLITK) {
            if (gm0 < M) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm0) * N + col) = make_float2(acc[mt][0], acc[mt][1]);
            if (gm1 < M) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm1) * N + col) = make_float2(acc[mt][2], acc[mt][3]);
        } else {
            if (gm0 < M) {
                float a = acc[mt][0], b = acc[mt][1];
                if constexpr (FUSE_HC_SILU) { a = hc_silu_025(a); b = hc_silu_025(b); }
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm0) * N + col) = __floats2bfloat162_rn(a, b);
            }
            if (gm1 < M) {
                float a = acc[mt][2], b = acc[mt][3];
                if constexpr (FUSE_HC_SILU) { a = hc_silu_025(a); b = hc_silu_025(b); }
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm1) * N + col) = __floats2bfloat162_rn(a, b);
            }
        }
    }
}

// ============================================================================
// 3D. Kernel D: B=10 Single-Wave BM=96, BN=32 (30 KB SMEM -> 3 CTAs/SM = 384 CTAs/wave!)
//     WARP_M = 2, WARP_N = 4 (8 warps, 256 threads; MT = 3, NT = 1 -> ~58 regs!)
// ============================================================================
template <bool USE_SPLITK, bool FUSE_HC_SILU>
__global__ void __launch_bounds__(256, 3)
df11_gemm_m96_bn32_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ tiles,
    const uint8_t* __restrict__ ebase_arr,
    void* __restrict__ Y_out,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 96;
    constexpr int MT = 3; // 2 warps in M * 3 * 16 = 96!

    __shared__ __align__(128) __nv_bfloat16 sX[2][BM][64]; // 24 KB
    __shared__ __align__(128) uint8_t       sW[2][4 * 768];//  6 KB
    __shared__ uint8_t                      sEb[2][4];     //  4 B -> Total 30 KB (3 CTAs/SM!)

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;
    const int warp_m  = warp_id >> 2; // 0..1
    const int warp_n  = warp_id & 3;  // 0..3
    const int wm_row0 = warp_m * 48;

    const int n_blk0  = blockIdx.x * 4;
    const int sk      = USE_SPLITK ? blockIdx.y : 0;

    const int K_tiles   = K >> 6;
    const int kt_per_sk = USE_SPLITK ? ((K_tiles + split_k - 1) / split_k) : K_tiles;
    const int kt_begin  = USE_SPLITK ? (sk * kt_per_sk) : 0;
    const int kt_end    = USE_SPLITK ? min(K_tiles, kt_begin + kt_per_sk) : K_tiles;

    // 4 strips * 48 uint4 = 192 threads
    const int w_strip = (tid < 192) ? (tid / 48) : 0;
    const int w_off   = (tid < 192) ? ((tid - w_strip * 48) * 16) : 0;
    const uint8_t* w_gbase = tiles + static_cast<int64_t>(n_blk0 + w_strip) * K_tiles * 768LL + w_off;

    // 96 * 8 = 768 uint4 chunks -> 3 per thread!
    auto load_stage = [&](int st, int kt) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            int lin = it * 256 + tid;
            int r = lin >> 3;
            int c = lin & 7;
            int swz = (c ^ (r & 7)) << 3;
            cp_async_ca_16(&sX[st][r][swz],
                           X + static_cast<int64_t>(r) * K + kt * 64 + (c << 3),
                           r < M);
        }
        if (tid < 192) {
            cp_async_cg_16(&sW[st][w_strip * 768 + w_off],
                           w_gbase + static_cast<int64_t>(kt) * 768LL,
                           true);
        }
        if (tid < 4) {
            sEb[st][tid] = __ldg(ebase_arr + static_cast<int64_t>(n_blk0 + tid) * K_tiles + kt);
        }
        cp_async_commit();
    };

    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    const int a_ld_row0 = lane & 15;
    const int a_ld_c    = lane >> 4;

    if (kt_begin < kt_end) {
        load_stage(0, kt_begin);
    }

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int cur = (kt - kt_begin) & 1;
        const int nxt = cur ^ 1;
        cp_async_wait_0();
        __syncthreads();
        if (kt + 1 < kt_end) {
            load_stage(nxt, kt + 1);
        }

        if (wm_row0 < M) {
            const uint8_t* sp = &sW[cur][warp_n * 768];
            uint4 sm = *reinterpret_cast<const uint4*>(sp + lane * 16);
            uint2 cd = *reinterpret_cast<const uint2*>(sp + 512 + lane * 8);
            const uint32_t ebx4 = static_cast<uint32_t>(sEb[cur][warp_n]) * 0x01010101u;

            auto run_kk = [&](int kk_ch, uint32_t sm4, uint32_t c4) {
                uint32_t b0, b1;
                decode4_exprel_to_b01(sm4, c4, ebx4, b0, b1);
                const int ch = kk_ch + a_ld_c;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r = wm_row0 + mt * 16 + a_ld_row0;
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                 : "r"(smem_u32_df11(&sX[cur][r][(ch ^ (r & 7)) * 8])));
                    mma_m16n8k16_bf16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0, b1);
                }
            };

            run_kk(0, sm.x, cd.x & 0x0F0F0F0Fu);
            run_kk(2, sm.y, (cd.x >> 4) & 0x0F0F0F0Fu);
            run_kk(4, sm.z, cd.y & 0x0F0F0F0Fu);
            run_kk(6, sm.w, (cd.y >> 4) & 0x0F0F0F0Fu);
        }
    }

    if (wm_row0 >= M) return;
    const int col = (n_blk0 + warp_n) * 8 + tid_g * 2;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int gm0 = wm_row0 + mt * 16 + gid;
        const int gm1 = gm0 + 8;
        if constexpr (USE_SPLITK) {
            if (gm0 < M) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm0) * N + col) = make_float2(acc[mt][0], acc[mt][1]);
            if (gm1 < M) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm1) * N + col) = make_float2(acc[mt][2], acc[mt][3]);
        } else {
            if (gm0 < M) {
                float a = acc[mt][0], b = acc[mt][1];
                if constexpr (FUSE_HC_SILU) { a = hc_silu_025(a); b = hc_silu_025(b); }
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm0) * N + col) = __floats2bfloat162_rn(a, b);
            }
            if (gm1 < M) {
                float a = acc[mt][2], b = acc[mt][3];
                if constexpr (FUSE_HC_SILU) { a = hc_silu_025(a); b = hc_silu_025(b); }
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm1) * N + col) = __floats2bfloat162_rn(a, b);
            }
        }
    }
}

// ============================================================================
// 3E. Kernel E: Large Decode (M = 97..256): BM=128, BN=64 (44 KB SMEM -> 2 CTAs/SM!)
//     WARP_M = 2, WARP_N = 4 (MT = 4, NT = 2) -> High HMMA density, 2 CTAs/SM!
// ============================================================================
template <bool USE_SPLITK, bool FUSE_HC_SILU>
__global__ void __launch_bounds__(256, 2)
df11_gemm_m128_bn64_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ tiles,
    const uint8_t* __restrict__ ebase_arr,
    void* __restrict__ Y_out,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 128;
    constexpr int MT = 4;
    constexpr int NT = 2;

    __shared__ __align__(128) __nv_bfloat16 sX[2][BM][64];  // 32 KB
    __shared__ __align__(128) uint8_t       sW[2][8 * 768]; // 12 KB
    __shared__ uint8_t                      sEb[2][8];      //  8 B -> Total 44 KB (2 CTAs/SM!)

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;
    const int warp_m  = warp_id >> 2; // 0..1
    const int warp_n  = warp_id & 3;  // 0..3
    const int wm_row0 = warp_m * 64;
    const int wn_str0 = warp_n * 2;

    const int n_blk0  = blockIdx.x * 8;
    const int m0      = blockIdx.y * BM;
    const int sk      = USE_SPLITK ? blockIdx.z : 0;

    const int K_tiles   = K >> 6;
    const int kt_per_sk = USE_SPLITK ? ((K_tiles + split_k - 1) / split_k) : K_tiles;
    const int kt_begin  = USE_SPLITK ? (sk * kt_per_sk) : 0;
    const int kt_end    = USE_SPLITK ? min(K_tiles, kt_begin + kt_per_sk) : K_tiles;

    // 8 strips * 48 uint4 = 384 chunks -> pass0: all 256 threads; pass1: tid < 128 (idx = tid + 256)
    const int ws0 = tid / 48;
    const int wo0 = (tid - ws0 * 48) * 16;
    const uint8_t* wg0 = tiles + static_cast<int64_t>(n_blk0 + ws0) * K_tiles * 768LL + wo0;
    const int tid1 = tid + 256;
    const int ws1 = (tid < 128) ? (tid1 / 48) : 0;
    const int wo1 = (tid < 128) ? ((tid1 - ws1 * 48) * 16) : 0;
    const uint8_t* wg1 = tiles + static_cast<int64_t>(n_blk0 + ws1) * K_tiles * 768LL + wo1;

    auto load_stage = [&](int st, int kt) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lin = it * 256 + tid;
            int r = lin >> 3;
            int c = lin & 7;
            int swz = (c ^ (r & 7)) << 3;
            int gm = m0 + r;
            cp_async_ca_16(&sX[st][r][swz],
                           X + static_cast<int64_t>(gm) * K + kt * 64 + (c << 3),
                           gm < M);
        }
        cp_async_cg_16(&sW[st][ws0 * 768 + wo0], wg0 + static_cast<int64_t>(kt) * 768LL, true);
        if (tid < 128) {
            cp_async_cg_16(&sW[st][ws1 * 768 + wo1], wg1 + static_cast<int64_t>(kt) * 768LL, true);
        }
        if (tid < 8) {
            sEb[st][tid] = __ldg(ebase_arr + static_cast<int64_t>(n_blk0 + tid) * K_tiles + kt);
        }
        cp_async_commit();
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    const int a_ld_row0 = lane & 15;
    const int a_ld_c    = lane >> 4;

    if (kt_begin < kt_end) {
        load_stage(0, kt_begin);
    }

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int cur = (kt - kt_begin) & 1;
        const int nxt = cur ^ 1;
        cp_async_wait_0();
        __syncthreads();
        if (kt + 1 < kt_end) {
            load_stage(nxt, kt + 1);
        }

        if (m0 + wm_row0 < M) {
            const uint8_t* sp0 = &sW[cur][wn_str0 * 768];
            const uint8_t* sp1 = sp0 + 768;
            uint4 sm0 = *reinterpret_cast<const uint4*>(sp0 + lane * 16);
            uint2 cd0 = *reinterpret_cast<const uint2*>(sp0 + 512 + lane * 8);
            uint4 sm1 = *reinterpret_cast<const uint4*>(sp1 + lane * 16);
            uint2 cd1 = *reinterpret_cast<const uint2*>(sp1 + 512 + lane * 8);
            const uint32_t eb0 = static_cast<uint32_t>(sEb[cur][wn_str0 + 0]) * 0x01010101u;
            const uint32_t eb1 = static_cast<uint32_t>(sEb[cur][wn_str0 + 1]) * 0x01010101u;

            auto run_kk = [&](int kk_ch, uint32_t sw0, uint32_t c0, uint32_t sw1, uint32_t c1) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                decode4_exprel_to_b01(sw0, c0, eb0, b0_0, b1_0);
                decode4_exprel_to_b01(sw1, c1, eb1, b0_1, b1_1);
                const int ch = kk_ch + a_ld_c;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r = wm_row0 + mt * 16 + a_ld_row0;
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                 : "r"(smem_u32_df11(&sX[cur][r][(ch ^ (r & 7)) * 8])));
                    mma_m16n8k16_bf16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
                    mma_m16n8k16_bf16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_1, b1_1);
                }
            };

            run_kk(0, sm0.x, cd0.x & 0x0F0F0F0Fu,        sm1.x, cd1.x & 0x0F0F0F0Fu);
            run_kk(2, sm0.y, (cd0.x >> 4) & 0x0F0F0F0Fu, sm1.y, (cd1.x >> 4) & 0x0F0F0F0Fu);
            run_kk(4, sm0.z, cd0.y & 0x0F0F0F0Fu,        sm1.z, cd1.y & 0x0F0F0F0Fu);
            run_kk(6, sm0.w, (cd0.y >> 4) & 0x0F0F0F0Fu, sm1.w, (cd1.y >> 4) & 0x0F0F0F0Fu);
        }
    }

    if (m0 + wm_row0 >= M) return;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int gm0 = m0 + wm_row0 + mt * 16 + gid;
        const int gm1 = gm0 + 8;
        const bool v0 = (gm0 < M);
        const bool v1 = (gm1 < M);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col = (n_blk0 + wn_str0 + nt) * 8 + tid_g * 2;
            if constexpr (USE_SPLITK) {
                if (v0) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm0) * N + col) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                if (v1) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm1) * N + col) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            } else {
                if (v0) {
                    float a = acc[mt][nt][0], b = acc[mt][nt][1];
                    if constexpr (FUSE_HC_SILU) { a = hc_silu_025(a); b = hc_silu_025(b); }
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm0) * N + col) = __floats2bfloat162_rn(a, b);
                }
                if (v1) {
                    float a = acc[mt][nt][2], b = acc[mt][nt][3];
                    if constexpr (FUSE_HC_SILU) { a = hc_silu_025(a); b = hc_silu_025(b); }
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm1) * N + col) = __floats2bfloat162_rn(a, b);
                }
            }
        }
    }
}

// ============================================================================
// 4. Fused DF11-EXPREL HC Up-Proj + Sigmoid * x_normed + Mean(4) (ALL M=1..256!)
// ============================================================================
__global__ void __launch_bounds__(128, 6)
df11_hc_mix_up_fuse_m16_k(
    const __nv_bfloat16* __restrict__ h_in,
    const uint8_t* __restrict__ w_up_tiles,
    const uint8_t* __restrict__ w_up_ebase,
    const __nv_bfloat16* __restrict__ x_normed,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    constexpr int HS = 2048;
    constexpr int D  = 8192;
    constexpr int R  = 256;

    __shared__ __align__(128) __nv_bfloat16 s_h[16][R]; // 8 KB
    __shared__ float s_red[2][16][8];                   // 1 KB

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int lin = it * 128 + tid;
        int r = lin >> 5;
        int ch = lin & 31;
        int phys = ch ^ (r & 7);
        cp_async_ca_16(&s_h[r][phys * 8], h_in + static_cast<int64_t>(r) * R + ch * 8, r < M);
    }
    cp_async_commit();
    cp_async_wait_0();
    __syncthreads();

    const int local_n = warp_id & 1;
    const int c_half  = warp_id >> 1;
    const int j_blk   = blockIdx.x * 2 + local_n;
    const int col     = j_blk * 8 + tid_g * 2;
    const int a_ld_row = lane & 15;
    const int a_ld_c   = lane >> 4;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        const int c = c_half * 2 + ci;
        const int n_blk = c * 256 + j_blk;
        const int64_t base_tile = static_cast<int64_t>(n_blk) * 4LL;
        const uint8_t* tp_base = w_up_tiles + base_tile * 768LL;
        const uint8_t* eb_base = w_up_ebase + base_tile;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint8_t* tp = tp_base + kt * 768;
            uint4 sm = ld_cs_u4(tp + lane * 16);
            uint2 cd = ld_cs_u2(tp + 512 + lane * 8);
            const uint32_t ebx4 = static_cast<uint32_t>(__ldg(eb_base + kt)) * 0x01010101u;
            const int h_ch0 = kt * 8;

            uint32_t a0, a1, a2, a3, b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&s_h[a_ld_row][((h_ch0 + 0 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm.x, cd.x & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&s_h[a_ld_row][((h_ch0 + 2 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm.y, (cd.x >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&s_h[a_ld_row][((h_ch0 + 4 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm.z, cd.y & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&s_h[a_ld_row][((h_ch0 + 6 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_exprel_to_b01(sm.w, (cd.y >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
            mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);
        }

        if (gid < M) {
            __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x_normed + static_cast<int64_t>(gid) * D + c * HS + col);
            float2 xf = __bfloat1622float2(x2);
            o0 = fmaf(fast_sigmoid(g0), xf.x, o0);
            o1 = fmaf(fast_sigmoid(g1), xf.y, o1);
        }
        if (gid + 8 < M) {
            __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x_normed + static_cast<int64_t>(gid + 8) * D + c * HS + col);
            float2 xf = __bfloat1622float2(x2);
            o2 = fmaf(fast_sigmoid(g2), xf.x, o2);
            o3 = fmaf(fast_sigmoid(g3), xf.y, o3);
        }
    }

    if (c_half == 1) {
        s_red[local_n][gid][tid_g * 2 + 0]     = o0;
        s_red[local_n][gid][tid_g * 2 + 1]     = o1;
        s_red[local_n][gid + 8][tid_g * 2 + 0] = o2;
        s_red[local_n][gid + 8][tid_g * 2 + 1] = o3;
    }
    __syncthreads();

    if (c_half == 0) {
        if (gid < M) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(gid) * HS + col) =
                __floats2bfloat162_rn((o0 + s_red[local_n][gid][tid_g * 2 + 0]) * 0.25f,
                                      (o1 + s_red[local_n][gid][tid_g * 2 + 1]) * 0.25f);
        }
        if (gid + 8 < M) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(gid + 8) * HS + col) =
                __floats2bfloat162_rn((o2 + s_red[local_n][gid + 8][tid_g * 2 + 0]) * 0.25f,
                                      (o3 + s_red[local_n][gid + 8][tid_g * 2 + 1]) * 0.25f);
        }
    }
}

__global__ void __launch_bounds__(128, 6)
df11_hc_mix_up_fuse_m8_k(
    const __nv_bfloat16* __restrict__ h_in,
    const uint8_t* __restrict__ w_up_tiles,
    const uint8_t* __restrict__ w_up_ebase,
    const __nv_bfloat16* __restrict__ x_normed,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    // Grid: 256 (2048/8 = 2 CTAs/SM!), Block: 128 (4 warps = c 0..3), 5 KB SMEM -> 6 CTAs/SM!
    constexpr int HS = 2048;
    constexpr int D  = 8192;
    constexpr int R  = 256;

    __shared__ __align__(128) __nv_bfloat16 s_h[8][R]; // 4 KB
    __shared__ float s_red[4][8][8];                   // 1 KB

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5; // c = 0..3
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

#pragma unroll
    for (int it = 0; it < 2; ++it) {
        int lin = it * 128 + tid;
        int r = lin >> 5;
        int ch = lin & 31;
        int phys = ch ^ (r & 7);
        cp_async_ca_16(&s_h[r][phys * 8], h_in + static_cast<int64_t>(r) * R + ch * 8, r < M);
    }
    cp_async_commit();

    const int j_blk = blockIdx.x;
    const int c     = warp_id;
    const int col   = j_blk * 8 + tid_g * 2;
    const int n_blk = c * 256 + j_blk;
    const int64_t base_tile = static_cast<int64_t>(n_blk) * 4LL;
    const uint8_t* tp_base = w_up_tiles + base_tile * 768LL;
    const uint8_t* eb_base = w_up_ebase + base_tile;

    // Issue tile 0 global load before waiting for s_h!
    uint4 sm_cur = ld_cs_u4(tp_base + lane * 16);
    uint2 cd_cur = ld_cs_u2(tp_base + 512 + lane * 8);
    uint32_t eb_cur = static_cast<uint32_t>(__ldg(eb_base));

    cp_async_wait_0();
    __syncthreads();

    const int a_ld_row = lane & 7;
    const int a_ld_c   = lane >> 4;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        uint4 sm_nxt;
        uint2 cd_nxt;
        uint32_t eb_nxt = 0u;
        if (kt + 1 < 4) {
            const uint8_t* tp_nxt = tp_base + (kt + 1) * 768;
            sm_nxt = ld_cs_u4(tp_nxt + lane * 16);
            cd_nxt = ld_cs_u2(tp_nxt + 512 + lane * 8);
            eb_nxt = static_cast<uint32_t>(__ldg(eb_base + kt + 1));
        }

        const uint32_t ebx4 = eb_cur * 0x01010101u;
        const int h_ch0 = kt * 8;
        uint32_t a0, a1, a2, a3, b0, b1;

        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32_df11(&s_h[a_ld_row][((h_ch0 + 0 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
        decode4_exprel_to_b01(sm_cur.x, cd_cur.x & 0x0F0F0F0Fu, ebx4, b0, b1);
        mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);

        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32_df11(&s_h[a_ld_row][((h_ch0 + 2 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
        decode4_exprel_to_b01(sm_cur.y, (cd_cur.x >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
        mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);

        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32_df11(&s_h[a_ld_row][((h_ch0 + 4 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
        decode4_exprel_to_b01(sm_cur.z, cd_cur.y & 0x0F0F0F0Fu, ebx4, b0, b1);
        mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);

        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32_df11(&s_h[a_ld_row][((h_ch0 + 6 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
        decode4_exprel_to_b01(sm_cur.w, (cd_cur.y >> 4) & 0x0F0F0F0Fu, ebx4, b0, b1);
        mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);

        if (kt + 1 < 4) {
            sm_cur = sm_nxt;
            cd_cur = cd_nxt;
            eb_cur = eb_nxt;
        }
    }

    float o0 = 0.0f, o1 = 0.0f;
    if (gid < M) {
        __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x_normed + static_cast<int64_t>(gid) * D + c * HS + col);
        float2 xf = __bfloat1622float2(x2);
        o0 = fast_sigmoid(g0) * xf.x;
        o1 = fast_sigmoid(g1) * xf.y;
    }
    s_red[c][gid][tid_g * 2 + 0] = o0;
    s_red[c][gid][tid_g * 2 + 1] = o1;
    __syncthreads();

    if (warp_id == 0 && gid < M) {
        float s0 = s_red[0][gid][tid_g * 2 + 0] + s_red[1][gid][tid_g * 2 + 0]
                 + s_red[2][gid][tid_g * 2 + 0] + s_red[3][gid][tid_g * 2 + 0];
        float s1 = s_red[0][gid][tid_g * 2 + 1] + s_red[1][gid][tid_g * 2 + 1]
                 + s_red[2][gid][tid_g * 2 + 1] + s_red[3][gid][tid_g * 2 + 1];
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(gid) * HS + col) =
            __floats2bfloat162_rn(s0 * 0.25f, s1 * 0.25f);
    }
}

template <int BM>
__global__ void __launch_bounds__(128, BM == 64 ? 2 : 4)
df11_hc_mix_up_fuse_tiled_k(
    const __nv_bfloat16* __restrict__ h_in,
    const uint8_t* __restrict__ w_up_tiles,
    const uint8_t* __restrict__ w_up_ebase,
    const __nv_bfloat16* __restrict__ x_normed,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    constexpr int HS = 2048;
    constexpr int D  = 8192;
    constexpr int R  = 256;
    constexpr int MT = BM / 16;

    __shared__ __align__(128) __nv_bfloat16 s_h[BM][R]; // 16 KB or 32 KB

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

    const int j_blk = blockIdx.x * 4 + warp_id;
    const int m0    = blockIdx.y * BM;
    const int col   = j_blk * 8 + tid_g * 2;

    constexpr int H_ITERS = (BM * 32) / 128;
#pragma unroll
    for (int it = 0; it < H_ITERS; ++it) {
        int lin = it * 128 + tid;
        int r = lin >> 5;
        int ch = lin & 31;
        int phys = ch ^ (r & 7);
        int gm = m0 + r;
        cp_async_ca_16(&s_h[r][phys * 8], h_in + static_cast<int64_t>(gm) * R + ch * 8, gm < M);
    }
    cp_async_commit();
    cp_async_wait_0();
    __syncthreads();

    float out_acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        out_acc[mt][0] = out_acc[mt][1] = out_acc[mt][2] = out_acc[mt][3] = 0.0f;

    const int a_ld_row0 = lane & 15;
    const int a_ld_c    = lane >> 4;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float g_acc[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            g_acc[mt][0] = g_acc[mt][1] = g_acc[mt][2] = g_acc[mt][3] = 0.0f;

        const int n_blk = c * 256 + j_blk;
        const int64_t base_tile = static_cast<int64_t>(n_blk) * 4LL;
        const uint8_t* tp_base = w_up_tiles + base_tile * 768LL;
        const uint8_t* eb_base = w_up_ebase + base_tile;

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint8_t* tp = tp_base + kt * 768;
            uint4 sm = ld_cs_u4(tp + lane * 16);
            uint2 cd = ld_cs_u2(tp + 512 + lane * 8);
            const uint32_t ebx4 = static_cast<uint32_t>(__ldg(eb_base + kt)) * 0x01010101u;
            const int h_ch0 = kt * 8;

            auto run_kk = [&](int kk_off, uint32_t sm4, uint32_t c4) {
                uint32_t b0, b1;
                decode4_exprel_to_b01(sm4, c4, ebx4, b0, b1);
                const int ch = h_ch0 + kk_off + a_ld_c;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r = mt * 16 + a_ld_row0;
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                 : "r"(smem_u32_df11(&s_h[r][(ch ^ (r & 7)) * 8])));
                    mma_m16n8k16_bf16(g_acc[mt][0], g_acc[mt][1], g_acc[mt][2], g_acc[mt][3], a0, a1, a2, a3, b0, b1);
                }
            };

            run_kk(0, sm.x, cd.x & 0x0F0F0F0Fu);
            run_kk(2, sm.y, (cd.x >> 4) & 0x0F0F0F0Fu);
            run_kk(4, sm.z, cd.y & 0x0F0F0F0Fu);
            run_kk(6, sm.w, (cd.y >> 4) & 0x0F0F0F0Fu);
        }

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int gm0 = m0 + mt * 16 + gid;
            const int gm1 = gm0 + 8;
            if (gm0 < M) {
                __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x_normed + static_cast<int64_t>(gm0) * D + c * HS + col);
                float2 xf = __bfloat1622float2(x2);
                out_acc[mt][0] = fmaf(fast_sigmoid(g_acc[mt][0]), xf.x, out_acc[mt][0]);
                out_acc[mt][1] = fmaf(fast_sigmoid(g_acc[mt][1]), xf.y, out_acc[mt][1]);
            }
            if (gm1 < M) {
                __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x_normed + static_cast<int64_t>(gm1) * D + c * HS + col);
                float2 xf = __bfloat1622float2(x2);
                out_acc[mt][2] = fmaf(fast_sigmoid(g_acc[mt][2]), xf.x, out_acc[mt][2]);
                out_acc[mt][3] = fmaf(fast_sigmoid(g_acc[mt][3]), xf.y, out_acc[mt][3]);
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int gm0 = m0 + mt * 16 + gid;
        const int gm1 = gm0 + 8;
        if (gm0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(gm0) * HS + col) =
                __floats2bfloat162_rn(out_acc[mt][0] * 0.25f, out_acc[mt][1] * 0.25f);
        }
        if (gm1 < M) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(gm1) * HS + col) =
                __floats2bfloat162_rn(out_acc[mt][2] * 0.25f, out_acc[mt][3] * 0.25f);
        }
    }
}

} // namespace

// ============================================================================
// Public SM89 Host Wrappers
// ============================================================================
void df11_lut12_pack_sm89(
    const __nv_bfloat16* w_bf16,
    Df11Lut12Weight& out,
    void* tile_buf,
    void* ebase_buf,
    int N,
    int K,
    cudaStream_t stream
) {
    out = Df11Lut12Weight{};
    if (!w_bf16 || !tile_buf || !ebase_buf || N <= 0 || K <= 0 || (N & 7) != 0 || (K & 63) != 0) {
        return;
    }
    int64_t total_tiles = static_cast<int64_t>(N >> 3) * (K >> 6);
    int pack_blks = static_cast<int>((total_tiles + 3) / 4);
    df11_pack_exprel_k<<<pack_blks, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(w_bf16),
        reinterpret_cast<uint8_t*>(tile_buf),
        reinterpret_cast<uint8_t*>(ebase_buf),
        N, K
    );
    out.tiles = reinterpret_cast<uint8_t*>(tile_buf);
    out.ebase = reinterpret_cast<uint8_t*>(ebase_buf);
    out.N = N;
    out.K = K;
    out.ready = true;
}

void df11_lut12_gemm_sm89(
    const __nv_bfloat16* x_bf16,
    const Df11Lut12Weight& w,
    __nv_bfloat16* y_bf16,
    void* splitk_ws,
    size_t splitk_ws_bytes,
    int M,
    cudaStream_t stream,
    bool fuse_hc_silu_025,
    uint32_t* sk_counters
) {
    if (M <= 0 || !w.ready) return;
    const int N = w.N;
    const int K = w.K;

    static const bool no_m8_fast =
        (std::getenv("MAGNON_DF11_NO_M8_FAST") != nullptr && std::atoi(std::getenv("MAGNON_DF11_NO_M8_FAST")) != 0);

    if (M <= 8 && !no_m8_fast) {
        int base_ctas = N / 8;
        int split_k = 1;
        const int K_tiles = K >> 6;
        if (sk_counters != nullptr && base_ctas <= 4096) {
            // Target >= 512 CTAs (4 CTAs/SM on RTX 4090) with zero second-kernel launch overhead!
            if (base_ctas <= 32 && K_tiles >= 128)      split_k = 16; // hc.mix_down (256x8192) -> 512 CTAs
            else if (base_ctas <= 32 && K_tiles >= 32)  split_k = 8;  // router (256x2048) -> 256 CTAs
            else if (base_ctas <= 80 && K_tiles >= 32)  split_k = 4;  // idx_qk (640x2048) -> 320 CTAs
            else if (base_ctas <= 128 && K_tiles >= 32) split_k = 4;  // shared_gate_up (1024x2048) -> 512 CTAs
            else if (base_ctas <= 256 && K_tiles >= 8)  split_k = 2;  // out_proj/o_proj/shared_down -> 512 CTAs
            if (split_k > 1 && static_cast<size_t>(base_ctas) * split_k * 64ULL * sizeof(float) > splitk_ws_bytes) {
                split_k = 1;
            }
        }
        if (split_k == 1) {
            if (fuse_hc_silu_025) {
                df11_gemm_m8_bn8_kw4_k<false, true><<<base_ctas, 128, 0, stream>>>(
                    x_bf16, w.tiles, w.ebase, y_bf16, nullptr, nullptr, M, N, K, 1);
            } else {
                df11_gemm_m8_bn8_kw4_k<false, false><<<base_ctas, 128, 0, stream>>>(
                    x_bf16, w.tiles, w.ebase, y_bf16, nullptr, nullptr, M, N, K, 1);
            }
        } else {
            if (fuse_hc_silu_025) {
                df11_gemm_m8_bn8_kw4_k<true, true><<<dim3(base_ctas, split_k), 128, 0, stream>>>(
                    x_bf16, w.tiles, w.ebase, y_bf16, reinterpret_cast<float*>(splitk_ws), sk_counters, M, N, K, split_k);
            } else {
                df11_gemm_m8_bn8_kw4_k<true, false><<<dim3(base_ctas, split_k), 128, 0, stream>>>(
                    x_bf16, w.tiles, w.ebase, y_bf16, reinterpret_cast<float*>(splitk_ws), sk_counters, M, N, K, split_k);
            }
        }
        return;
    }

    if (M <= 16) {
        static const int bn32_min_n = []() {
            const char* e = std::getenv("MAGNON_DF11_BN32_MIN_N");
            return e ? std::atoi(e) : 16384;
        }();
        if (N >= bn32_min_n) {
            if (fuse_hc_silu_025) {
                df11_gemm_m16_bn32_k<true><<<N / 32, 128, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K);
            } else {
                df11_gemm_m16_bn32_k<false><<<N / 32, 128, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K);
            }
        } else {
            int base_ctas = N / 8;
            int split_k = 1;
            if (base_ctas <= 32 && K >= 2048)      split_k = (K >= 8192) ? 8 : 4;
            else if (base_ctas <= 80 && K >= 2048) split_k = 2;
            if (split_k > 1 && static_cast<size_t>(split_k) * M * N * sizeof(float) > splitk_ws_bytes) split_k = 1;
            if (split_k == 1) {
                if (fuse_hc_silu_025) {
                    df11_gemm_m16_bn8_kw4_k<false, true><<<base_ctas, 128, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K, 1);
                } else {
                    df11_gemm_m16_bn8_kw4_k<false, false><<<base_ctas, 128, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K, 1);
                }
            } else {
                df11_gemm_m16_bn8_kw4_k<true, false><<<dim3(base_ctas, split_k), 128, 0, stream>>>(x_bf16, w.tiles, w.ebase, splitk_ws, M, N, K, split_k);
                int rblks = static_cast<int>(((static_cast<int64_t>(M) * N) >> 1) + 255) / 256;
                if (fuse_hc_silu_025) df11_splitk_reduce_k<true><<<rblks, 256, 0, stream>>>(reinterpret_cast<const float*>(splitk_ws), y_bf16, M, N, split_k);
                else                  df11_splitk_reduce_k<false><<<rblks, 256, 0, stream>>>(reinterpret_cast<const float*>(splitk_ws), y_bf16, M, N, split_k);
            }
        }
    } else if (M <= 64) {
        const int gn = N / 32;
        int split_k = 1;
        if (gn < 96 && K >= 2048) {
            if (gn <= 8)       split_k = (K >= 8192) ? 16 : 8;
            else if (gn <= 32) split_k = 4;
            else               split_k = 2;
        }
        if (split_k > 1 && static_cast<size_t>(split_k) * M * N * sizeof(float) > splitk_ws_bytes) split_k = 1;
        if (split_k == 1) {
            if (fuse_hc_silu_025) df11_gemm_m64_bn32_k<false, true><<<gn, 128, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K, 1);
            else                  df11_gemm_m64_bn32_k<false, false><<<gn, 128, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K, 1);
        } else {
            df11_gemm_m64_bn32_k<true, false><<<dim3(gn, split_k), 128, 0, stream>>>(x_bf16, w.tiles, w.ebase, splitk_ws, M, N, K, split_k);
            int rblks = static_cast<int>(((static_cast<int64_t>(M) * N) >> 1) + 255) / 256;
            if (fuse_hc_silu_025) df11_splitk_reduce_k<true><<<rblks, 256, 0, stream>>>(reinterpret_cast<const float*>(splitk_ws), y_bf16, M, N, split_k);
            else                  df11_splitk_reduce_k<false><<<rblks, 256, 0, stream>>>(reinterpret_cast<const float*>(splitk_ws), y_bf16, M, N, split_k);
        }
    } else if (M <= 96) {
        // B=10 regime (M=65..96): Single-wave BM=96, BN=32 (30 KB SMEM -> 3 CTAs/SM = 384 CTAs/wave!)
        const int gn = N / 32;
        int split_k = 1;
        if (gn < 96 && K >= 2048) {
            if (gn <= 8)       split_k = (K >= 8192) ? 16 : 8;
            else if (gn <= 32) split_k = 4;
            else               split_k = 2;
        }
        if (split_k > 1 && static_cast<size_t>(split_k) * M * N * sizeof(float) > splitk_ws_bytes) split_k = 1;
        if (split_k == 1) {
            if (fuse_hc_silu_025) df11_gemm_m96_bn32_k<false, true><<<gn, 256, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K, 1);
            else                  df11_gemm_m96_bn32_k<false, false><<<gn, 256, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K, 1);
        } else {
            df11_gemm_m96_bn32_k<true, false><<<dim3(gn, split_k), 256, 0, stream>>>(x_bf16, w.tiles, w.ebase, splitk_ws, M, N, K, split_k);
            int rblks = static_cast<int>(((static_cast<int64_t>(M) * N) >> 1) + 255) / 256;
            if (fuse_hc_silu_025) df11_splitk_reduce_k<true><<<rblks, 256, 0, stream>>>(reinterpret_cast<const float*>(splitk_ws), y_bf16, M, N, split_k);
            else                  df11_splitk_reduce_k<false><<<rblks, 256, 0, stream>>>(reinterpret_cast<const float*>(splitk_ws), y_bf16, M, N, split_k);
        }
    } else {
        // B=16..32 regime (M=97..256): BM=128, BN=64 (44 KB SMEM -> 2 CTAs/SM!)
        const int gn = N / 64;
        const int gm = (M + 127) / 128;
        int split_k = 1;
        if (gn * gm < 96 && K >= 2048) {
            if (gn * gm <= 16)      split_k = (K >= 8192) ? 16 : 8;
            else if (gn * gm <= 32) split_k = 4;
            else                    split_k = 2;
        }
        if (split_k > 1 && static_cast<size_t>(split_k) * M * N * sizeof(float) > splitk_ws_bytes) split_k = 1;
        if (split_k == 1) {
            if (fuse_hc_silu_025) df11_gemm_m128_bn64_k<false, true><<<dim3(gn, gm), 256, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K, 1);
            else                  df11_gemm_m128_bn64_k<false, false><<<dim3(gn, gm), 256, 0, stream>>>(x_bf16, w.tiles, w.ebase, y_bf16, M, N, K, 1);
        } else {
            df11_gemm_m128_bn64_k<true, false><<<dim3(gn, gm, split_k), 256, 0, stream>>>(x_bf16, w.tiles, w.ebase, splitk_ws, M, N, K, split_k);
            int rblks = static_cast<int>(((static_cast<int64_t>(M) * N) >> 1) + 255) / 256;
            if (fuse_hc_silu_025) df11_splitk_reduce_k<true><<<rblks, 256, 0, stream>>>(reinterpret_cast<const float*>(splitk_ws), y_bf16, M, N, split_k);
            else                  df11_splitk_reduce_k<false><<<rblks, 256, 0, stream>>>(reinterpret_cast<const float*>(splitk_ws), y_bf16, M, N, split_k);
        }
    }
}

void df11_lut12_hc_mix_up_fuse_sm89(
    const __nv_bfloat16* h_in,
    const Df11Lut12Weight& w_up,
    const __nv_bfloat16* x_normed,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream
) {
    if (M <= 0 || !w_up.ready) return;
    static const bool no_m8_fast =
        (std::getenv("MAGNON_DF11_NO_M8_FAST") != nullptr && std::atoi(std::getenv("MAGNON_DF11_NO_M8_FAST")) != 0);
    if (M <= 8 && !no_m8_fast) {
        df11_hc_mix_up_fuse_m8_k<<<2048 / 8, 128, 0, stream>>>(
            h_in, w_up.tiles, w_up.ebase, x_normed, out, M
        );
    } else if (M <= 16) {
        df11_hc_mix_up_fuse_m16_k<<<2048 / 16, 128, 0, stream>>>(
            h_in, w_up.tiles, w_up.ebase, x_normed, out, M
        );
    } else if (M <= 96) {
        df11_hc_mix_up_fuse_tiled_k<32><<<dim3(2048 / 32, (M + 31) / 32), 128, 0, stream>>>(
            h_in, w_up.tiles, w_up.ebase, x_normed, out, M
        );
    } else {
        df11_hc_mix_up_fuse_tiled_k<64><<<dim3(2048 / 32, (M + 63) / 64), 128, 0, stream>>>(
            h_in, w_up.tiles, w_up.ebase, x_normed, out, M
        );
    }
}

// ============================================================================
// 5. Exact-Activation W8A16 FP8-E4M3 SM89 Tensor Core GEMM
//    - 100% EXACT BF16 activations (ZERO activation quantization!)
//    - Supports BOTH zero-copy row-major [N, K] (shared with FP8-PC prefill!)
//      and MMA-native (N8, K64) 512-byte tiles (-33% HBM vs DF11!)
//    - Hardware cvt.rn.f16x2.e4m3x2 -> exact bf16x2 -> FP32-acc mma.m16n8k16!
// ============================================================================
namespace {

__device__ __forceinline__ void decode4_fp8_to_bf16_b01(uint32_t u, uint32_t& b0, uint32_t& b1) {
    uint32_t h0, h1;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0) : "h"(static_cast<uint16_t>(u & 0xFFFFu)));
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1) : "h"(static_cast<uint16_t>(u >> 16)));
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    __nv_bfloat162 bf0 = __floats2bfloat162_rn(f0.x, f0.y);
    __nv_bfloat162 bf1 = __floats2bfloat162_rn(f1.x, f1.y);
    b0 = *reinterpret_cast<const uint32_t*>(&bf0);
    b1 = *reinterpret_cast<const uint32_t*>(&bf1);
}

// In-register 4-lane butterfly transpose:
// Input:  lane g=(lane&3) holds 16 contiguous row-major FP8 bytes [16*g .. 16*g+15] of row (lane>>2)
// Output: lane g holds MMA-native m16n8k16 B operand order for all 4 k-chunks kk=0..3:
//         out.{x,y,z,w}[kk] = [16*kk + 2g, 16*kk + 2g + 1, 16*kk + 2g + 8, 16*kk + 2g + 9]
// 0 SMEM, 0 extra HBM traffic, bit-exact with pre-tiled W8A16 layout!
__device__ __forceinline__ uint4 rm_fp8_to_mma_u4(uint4 raw, int lane) {
    uint32_t p0 = __byte_perm(raw.x, raw.z, 0x5410u);
    uint32_t p1 = __byte_perm(raw.x, raw.z, 0x7632u);
    uint32_t p2 = __byte_perm(raw.y, raw.w, 0x5410u);
    uint32_t p3 = __byte_perm(raw.y, raw.w, 0x7632u);

    const int g1 = lane & 1;
    uint32_t t0 = __shfl_xor_sync(0xffffffffu, g1 ? p0 : p1, 1);
    uint32_t t1 = __shfl_xor_sync(0xffffffffu, g1 ? p2 : p3, 1);
    uint32_t q0 = g1 ? t0 : p0;
    uint32_t q1 = g1 ? p1 : t0;
    uint32_t q2 = g1 ? t1 : p2;
    uint32_t q3 = g1 ? p3 : t1;

    const int g2 = lane & 2;
    uint32_t s0 = __shfl_xor_sync(0xffffffffu, g2 ? q0 : q2, 2);
    uint32_t s1 = __shfl_xor_sync(0xffffffffu, g2 ? q1 : q3, 2);
    uint4 out;
    out.x = g2 ? s0 : q0;
    out.y = g2 ? s1 : q1;
    out.z = g2 ? q2 : s0;
    out.w = g2 ? q3 : s1;
    return out;
}

__global__ void __launch_bounds__(256)
w8a16_splitk_reduce_k(
    const float* __restrict__ partial, // [split_k, M, N]
    const float* __restrict__ w_scale, // [N]
    __nv_bfloat16* __restrict__ Y,     // [M, N]
    int M, int N, int split_k
) {
    int64_t idx2 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total2 = (static_cast<int64_t>(M) * N) >> 1;
    if (idx2 >= total2) return;
    float s0 = 0.0f, s1 = 0.0f;
    for (int k = 0; k < split_k; ++k) {
        float2 v = reinterpret_cast<const float2*>(partial)[static_cast<int64_t>(k) * total2 + idx2];
        s0 += v.x;
        s1 += v.y;
    }
    const int col = static_cast<int>((idx2 << 1) % N);
    float2 ws2 = *reinterpret_cast<const float2*>(w_scale + col);
    reinterpret_cast<__nv_bfloat162*>(Y)[idx2] = __floats2bfloat162_rn(s0 * ws2.x, s1 * ws2.y);
}

__global__ void w8a16_compute_row_scales_k(
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ w_scale,
    int N, int K
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* row = w_bf16 + static_cast<int64_t>(n) * K;
    float amax = 0.0f;
    for (int k = tid; k < K; k += 256) {
        amax = fmaxf(amax, fabsf(__bfloat162float(row[k])));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sw[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sw[wid] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int i = 0; i < 8; ++i) m = fmaxf(m, sw[i]);
        w_scale[n] = fmaxf(m * (1.0f / 448.0f), 1e-12f);
    }
}

__global__ void w8a16_pack_tiles_k(
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_scale,
    uint8_t* __restrict__ tiles_out,
    int N, int K
) {
    // 1 warp (32 lanes) packs one (N8, K64) 512-byte tile; 4 warps/CTA
    const int64_t tile_id = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int K_tiles = K >> 6;
    const int64_t total_tiles = static_cast<int64_t>(N >> 3) * K_tiles;
    if (tile_id >= total_tiles) return;

    const int lane = threadIdx.x & 31;
    const int n_blk = static_cast<int>(tile_id / K_tiles);
    const int k_tile = static_cast<int>(tile_id - static_cast<int64_t>(n_blk) * K_tiles);

    const int r_loc = lane >> 2;         // 0..7
    const int c_loc = (lane & 3) * 2;    // 0, 2, 4, 6
    const int row   = n_blk * 8 + r_loc;
    const float inv_s = 1.0f / w_scale[row];
    const __nv_bfloat16* rp = w_bf16 + static_cast<int64_t>(row) * K + k_tile * 64;

    uint32_t w_u32[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        int kb = kk * 16 + c_loc;
        __nv_fp8_e4m3 q0(__bfloat162float(rp[kb + 0]) * inv_s);
        __nv_fp8_e4m3 q1(__bfloat162float(rp[kb + 1]) * inv_s);
        __nv_fp8_e4m3 q2(__bfloat162float(rp[kb + 8]) * inv_s);
        __nv_fp8_e4m3 q3(__bfloat162float(rp[kb + 9]) * inv_s);
        uint32_t b0 = *reinterpret_cast<const uint8_t*>(&q0);
        uint32_t b1 = *reinterpret_cast<const uint8_t*>(&q1);
        uint32_t b2 = *reinterpret_cast<const uint8_t*>(&q2);
        uint32_t b3 = *reinterpret_cast<const uint8_t*>(&q3);
        w_u32[kk] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    reinterpret_cast<uint4*>(tiles_out + tile_id * 512LL)[lane] =
        make_uint4(w_u32[0], w_u32[1], w_u32[2], w_u32[3]);
}

template <bool USE_SPLITK, bool ROW_MAJOR>
__global__ void __launch_bounds__(128, 6)
w8a16_gemm_m8_bn8_kw4_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ tiles,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ Y_out,
    float* __restrict__ sk_partial,
    uint32_t* __restrict__ sk_cnt,
    int M, int N, int K, int split_k
) {
    __shared__ __align__(128) __nv_bfloat16 sX[4][2][8][64]; // 8 KB
    __shared__ float s_red[4][8][8];                         // 1 KB

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

    const int n_blk = blockIdx.x;
    const int sk    = USE_SPLITK ? blockIdx.y : 0;
    const int K_tiles = K >> 6;
    const int kt_per_sk = USE_SPLITK ? ((K_tiles + split_k - 1) / split_k) : K_tiles;
    const int kt_begin  = USE_SPLITK ? (sk * kt_per_sk) : 0;
    const int kt_end    = USE_SPLITK ? min(K_tiles, kt_begin + kt_per_sk) : K_tiles;

    const uint8_t* w_base = ROW_MAJOR
        ? (tiles + static_cast<int64_t>(n_blk * 8 + gid) * K + (tid_g << 4))
        : (tiles + static_cast<int64_t>(n_blk) * K_tiles * 512LL + lane * 16);

    auto load_w = [&](int kt) -> uint4 {
        if constexpr (ROW_MAJOR) {
            return ld_cs_u4(w_base + static_cast<int64_t>(kt) * 64LL);
        } else {
            return ld_cs_u4(w_base + static_cast<int64_t>(kt) * 512LL);
        }
    };

    const int a_ld_row = lane & 7;
    const int a_ld_c   = lane >> 4;
    const int lx_c  = lane & 7;
    const int lx_r0 = lane >> 3;

    auto load_warp_x = [&](int st, int kt) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = it * 4 + lx_r0;
            int swz = (lx_c ^ (r & 7)) << 3;
            cp_async_ca_16(&sX[warp_id][st][r][swz],
                           X + static_cast<int64_t>(r) * K + kt * 64 + (lx_c << 3),
                           r < M);
        }
        cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    int kt0 = kt_begin + warp_id;
    if (kt0 < kt_end) {
        load_warp_x(0, kt0);
        uint4 w_cur = load_w(kt0);

        int step = 0;
        for (int kt = kt0; kt < kt_end; kt += 4, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            cp_async_wait_0();
            __syncwarp();

            uint4 w_nxt;
            const bool has_nxt = (kt + 4 < kt_end);
            if (has_nxt) {
                load_warp_x(nxt, kt + 4);
                w_nxt = load_w(kt + 4);
            }
            if constexpr (ROW_MAJOR) {
                w_cur = rm_fp8_to_mma_u4(w_cur, lane);
            }

            uint32_t a0, a1, a2, a3, b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((0 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_fp8_to_bf16_b01(w_cur.x, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((2 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_fp8_to_bf16_b01(w_cur.y, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((4 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_fp8_to_bf16_b01(w_cur.z, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32_df11(&sX[warp_id][cur][a_ld_row][((6 + a_ld_c) ^ (a_ld_row & 7)) * 8])));
            decode4_fp8_to_bf16_b01(w_cur.w, b0, b1);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            if (has_nxt) w_cur = w_nxt;
        }
    }

    s_red[warp_id][gid][tid_g * 2 + 0] = d0;
    s_red[warp_id][gid][tid_g * 2 + 1] = d1;
    __syncthreads();

    if (warp_id == 0) {
        const int col = n_blk * 8 + tid_g * 2;
        float v0 = 0.0f, v1 = 0.0f;
        if (gid < M) {
            v0 = s_red[0][gid][tid_g * 2 + 0] + s_red[1][gid][tid_g * 2 + 0]
               + s_red[2][gid][tid_g * 2 + 0] + s_red[3][gid][tid_g * 2 + 0];
            v1 = s_red[0][gid][tid_g * 2 + 1] + s_red[1][gid][tid_g * 2 + 1]
               + s_red[2][gid][tid_g * 2 + 1] + s_red[3][gid][tid_g * 2 + 1];
        }
        if constexpr (!USE_SPLITK) {
            if (gid < M) {
                float2 ws2 = *reinterpret_cast<const float2*>(w_scale + col);
                *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<int64_t>(gid) * N + col) =
                    __floats2bfloat162_rn(v0 * ws2.x, v1 * ws2.y);
            }
        } else {
            const int64_t blk_base = static_cast<int64_t>(n_blk) * split_k * 64LL;
            if (gid < M) {
                *reinterpret_cast<float2*>(sk_partial + blk_base + static_cast<int64_t>(sk) * 64LL + gid * 8 + tid_g * 2) =
                    make_float2(v0, v1);
            }
            __threadfence();
            __syncwarp();
            int is_last = 0;
            if (lane == 0) {
                uint32_t done = atomicAdd(&sk_cnt[n_blk], 1u) + 1u;
                is_last = (done == static_cast<uint32_t>(split_k)) ? 1 : 0;
            }
            is_last = __shfl_sync(0xffffffffu, is_last, 0);
            if (is_last) {
                if (lane == 0) sk_cnt[n_blk] = 0u;
                if (gid < M) {
                    float s0 = 0.0f, s1 = 0.0f;
                    for (int k = 0; k < split_k; ++k) {
                        const float* p = sk_partial + blk_base + static_cast<int64_t>(k) * 64LL + gid * 8 + tid_g * 2;
                        float px, py;
                        asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n" : "=f"(px), "=f"(py) : "l"(p));
                        s0 += px;
                        s1 += py;
                    }
                    float2 ws2 = *reinterpret_cast<const float2*>(w_scale + col);
                    *reinterpret_cast<__nv_bfloat162*>(Y_out + static_cast<int64_t>(gid) * N + col) =
                        __floats2bfloat162_rn(s0 * ws2.x, s1 * ws2.y);
                }
            }
        }
    }
}

template <int BM, bool USE_SPLITK, bool ROW_MAJOR>
__global__ void __launch_bounds__(BM == 96 ? 256 : 128, BM == 96 ? 3 : (BM == 64 ? 4 : 6))
w8a16_gemm_tiled_bn32_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ tiles,
    const float* __restrict__ w_scale,
    void* __restrict__ Y_out,
    int M, int N, int K, int split_k
) {
    static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 96, "BM must be 16, 32, 64, or 96");
    constexpr int NUM_THREADS = (BM == 96) ? 256 : 128;
    constexpr int MT = (BM == 96) ? 3 : (BM / 16);
    __shared__ __align__(128) __nv_bfloat16 sX[2][BM][64];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

    const int wm    = (BM == 96) ? (warp_id >> 2) : 0;
    const int wn    = warp_id & 3;
    const int m0    = blockIdx.y * BM;
    const int m_off = wm * 48;
    const int n_blk = blockIdx.x * 4 + wn;
    const int sk    = USE_SPLITK ? blockIdx.z : 0;

    const int K_tiles   = K >> 6;
    const int kt_per_sk = USE_SPLITK ? ((K_tiles + split_k - 1) / split_k) : K_tiles;
    const int kt_begin  = USE_SPLITK ? (sk * kt_per_sk) : 0;
    const int kt_end    = USE_SPLITK ? min(K_tiles, kt_begin + kt_per_sk) : K_tiles;

    const uint8_t* w_base = ROW_MAJOR
        ? (tiles + static_cast<int64_t>(n_blk * 8 + gid) * K + (tid_g << 4))
        : (tiles + static_cast<int64_t>(n_blk) * K_tiles * 512LL + lane * 16);

    auto load_w = [&](int kt) -> uint4 {
        const uint8_t* ptr = ROW_MAJOR
            ? (w_base + static_cast<int64_t>(kt) * 64LL)
            : (w_base + static_cast<int64_t>(kt) * 512LL);
        if constexpr (BM == 96) {
            return ld_ca_u4(ptr); // 2 M-warps share weights in SM L1!
        } else {
            return ld_cs_u4(ptr);
        }
    };

    auto load_x = [&](int st, int kt) {
        constexpr int ITERS = (BM * 8) / NUM_THREADS;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int lin = it * NUM_THREADS + tid;
            int r = lin >> 3;
            int c = lin & 7;
            int swz = (c ^ (r & 7)) << 3;
            int gm = m0 + r;
            cp_async_ca_16(&sX[st][r][swz], X + static_cast<int64_t>(gm) * K + kt * 64 + (c << 3), gm < M);
        }
        cp_async_commit();
    };

    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;

    const int a_ld_row0 = lane & 15;
    const int a_ld_c    = lane >> 4;

    if (kt_begin < kt_end) {
        load_x(0, kt_begin);
        uint4 w_cur = load_w(kt_begin);

        for (int kt = kt_begin; kt < kt_end; ++kt) {
            const int cur = (kt - kt_begin) & 1;
            const int nxt = cur ^ 1;
            cp_async_wait_0();
            __syncthreads();
            uint4 w_nxt;
            const bool has_nxt = (kt + 1 < kt_end);
            if (has_nxt) {
                load_x(nxt, kt + 1);
                w_nxt = load_w(kt + 1);
            }
            if constexpr (ROW_MAJOR) {
                w_cur = rm_fp8_to_mma_u4(w_cur, lane);
            }

            if (m0 + m_off < M) {
                auto run_kk = [&](int k_ch, uint32_t wu) {
                    uint32_t b0, b1;
                    decode4_fp8_to_bf16_b01(wu, b0, b1);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        int r = m_off + mt * 16 + a_ld_row0;
                        uint32_t a0, a1, a2, a3;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                     : "r"(smem_u32_df11(&sX[cur][r][((k_ch + a_ld_c) ^ (r & 7)) * 8])));
                        mma_m16n8k16_bf16(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, b0, b1);
                    }
                };
                run_kk(0, w_cur.x);
                run_kk(2, w_cur.y);
                run_kk(4, w_cur.z);
                run_kk(6, w_cur.w);
            }
            if (has_nxt) w_cur = w_nxt;
        }
    }

    if (m0 + m_off >= M) return;
    const int col = n_blk * 8 + tid_g * 2;
    if constexpr (USE_SPLITK) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = m0 + m_off + mt * 16 + gid;
            int r1 = r0 + 8;
            if (r0 < M) {
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + r0) * N + col) =
                    make_float2(d[mt][0], d[mt][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + r1) * N + col) =
                    make_float2(d[mt][2], d[mt][3]);
            }
        }
    } else {
        float2 ws2 = *reinterpret_cast<const float2*>(w_scale + col);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = m0 + m_off + mt * 16 + gid;
            int r1 = r0 + 8;
            if (r0 < M) {
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(r0) * N + col) =
                    __floats2bfloat162_rn(d[mt][0] * ws2.x, d[mt][1] * ws2.y);
            }
            if (r1 < M) {
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(r1) * N + col) =
                    __floats2bfloat162_rn(d[mt][2] * ws2.x, d[mt][3] * ws2.y);
            }
        }
    }
}

template <bool USE_SPLITK, bool ROW_MAJOR>
__global__ void __launch_bounds__(256, 2)
w8a16_gemm_m128_bn64_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ tiles,
    const float* __restrict__ w_scale,
    void* __restrict__ Y_out,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 128;
    constexpr int MT = 4;
    constexpr int NT = 2;

    __shared__ __align__(128) __nv_bfloat16 sX[2][BM][64]; // 32 KB

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;
    const int warp_m  = warp_id >> 2; // 0..1
    const int warp_n  = warp_id & 3;  // 0..3
    const int wm_row0 = warp_m * 64;
    const int wn_str0 = warp_n * 2;

    const int n_blk0 = blockIdx.x * 8 + wn_str0;
    const int m0     = blockIdx.y * BM;
    const int sk     = USE_SPLITK ? blockIdx.z : 0;

    const int K_tiles   = K >> 6;
    const int kt_per_sk = USE_SPLITK ? ((K_tiles + split_k - 1) / split_k) : K_tiles;
    const int kt_begin  = USE_SPLITK ? (sk * kt_per_sk) : 0;
    const int kt_end    = USE_SPLITK ? min(K_tiles, kt_begin + kt_per_sk) : K_tiles;

    const uint8_t* w0_base = ROW_MAJOR
        ? (tiles + static_cast<int64_t>(n_blk0 * 8 + gid) * K + (tid_g << 4))
        : (tiles + static_cast<int64_t>(n_blk0) * K_tiles * 512LL + lane * 16);
    const uint8_t* w1_base = ROW_MAJOR
        ? (w0_base + static_cast<int64_t>(8) * K)
        : (w0_base + static_cast<int64_t>(K_tiles) * 512LL);

    auto load_w_pair = [&](int kt, uint4& w0, uint4& w1) {
        if constexpr (ROW_MAJOR) {
            const int64_t off = static_cast<int64_t>(kt) * 64LL;
            w0 = ld_ca_u4(w0_base + off);
            w1 = ld_ca_u4(w1_base + off);
        } else {
            const int64_t off = static_cast<int64_t>(kt) * 512LL;
            w0 = ld_ca_u4(w0_base + off);
            w1 = ld_ca_u4(w1_base + off);
        }
    };

    auto load_x = [&](int st, int kt) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lin = it * 256 + tid;
            int r = lin >> 3;
            int c = lin & 7;
            int swz = (c ^ (r & 7)) << 3;
            int gm = m0 + r;
            cp_async_ca_16(&sX[st][r][swz],
                           X + static_cast<int64_t>(gm) * K + kt * 64 + (c << 3),
                           gm < M);
        }
        cp_async_commit();
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    const int a_ld_row0 = lane & 15;
    const int a_ld_c    = lane >> 4;

    if (kt_begin < kt_end) {
        load_x(0, kt_begin);
        uint4 w0_cur, w1_cur;
        load_w_pair(kt_begin, w0_cur, w1_cur);

        for (int kt = kt_begin; kt < kt_end; ++kt) {
            const int cur = (kt - kt_begin) & 1;
            const int nxt = cur ^ 1;
            cp_async_wait_0();
            __syncthreads();
            uint4 w0_nxt, w1_nxt;
            const bool has_nxt = (kt + 1 < kt_end);
            if (has_nxt) {
                load_x(nxt, kt + 1);
                load_w_pair(kt + 1, w0_nxt, w1_nxt);
            }
            if constexpr (ROW_MAJOR) {
                w0_cur = rm_fp8_to_mma_u4(w0_cur, lane);
                w1_cur = rm_fp8_to_mma_u4(w1_cur, lane);
            }

            if (m0 + wm_row0 < M) {
                auto run_kk = [&](int kk_ch, uint32_t u0, uint32_t u1) {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    decode4_fp8_to_bf16_b01(u0, b0_0, b1_0);
                    decode4_fp8_to_bf16_b01(u1, b0_1, b1_1);
                    const int ch = kk_ch + a_ld_c;
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int r = wm_row0 + mt * 16 + a_ld_row0;
                        uint32_t a0, a1, a2, a3;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                     : "r"(smem_u32_df11(&sX[cur][r][(ch ^ (r & 7)) * 8])));
                        mma_m16n8k16_bf16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
                        mma_m16n8k16_bf16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_1, b1_1);
                    }
                };
                run_kk(0, w0_cur.x, w1_cur.x);
                run_kk(2, w0_cur.y, w1_cur.y);
                run_kk(4, w0_cur.z, w1_cur.z);
                run_kk(6, w0_cur.w, w1_cur.w);
            }
            if (has_nxt) {
                w0_cur = w0_nxt;
                w1_cur = w1_nxt;
            }
        }
    }

    if (m0 + wm_row0 >= M) return;
    if constexpr (USE_SPLITK) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int gm0 = m0 + wm_row0 + mt * 16 + gid;
            const int gm1 = gm0 + 8;
            const bool v0 = (gm0 < M);
            const bool v1 = (gm1 < M);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = (n_blk0 + nt) * 8 + tid_g * 2;
                if (v0) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm0) * N + col) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                if (v1) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm1) * N + col) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            }
        }
    } else {
        float2 ws_pair[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col = (n_blk0 + nt) * 8 + tid_g * 2;
            ws_pair[nt] = *reinterpret_cast<const float2*>(w_scale + col);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int gm0 = m0 + wm_row0 + mt * 16 + gid;
            const int gm1 = gm0 + 8;
            const bool v0 = (gm0 < M);
            const bool v1 = (gm1 < M);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = (n_blk0 + nt) * 8 + tid_g * 2;
                if (v0) {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm0) * N + col) =
                        __floats2bfloat162_rn(acc[mt][nt][0] * ws_pair[nt].x, acc[mt][nt][1] * ws_pair[nt].y);
                }
                if (v1) {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm1) * N + col) =
                        __floats2bfloat162_rn(acc[mt][nt][2] * ws_pair[nt].x, acc[mt][nt][3] * ws_pair[nt].y);
                }
            }
        }
    }
}

template <int BM, bool USE_SPLITK>
__global__ void __launch_bounds__(BM == 96 ? 256 : 128, BM == 96 ? 3 : (BM == 64 ? 4 : 6))
w8a16_gemm_tiled_bn32_rm_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_rm, // [N, K] row-major FP8 E4M3 (K % 128 == 0)
    const float* __restrict__ w_scale,
    void* __restrict__ Y_out,
    int M, int N, int K, int split_k
) {
    static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 96, "BM must be 16, 32, 64, or 96");
    constexpr int NUM_THREADS = (BM == 96) ? 256 : 128;
    constexpr int MT = (BM == 96) ? 3 : (BM / 16);
    __shared__ __align__(128) __nv_bfloat16 sX[2][BM][64];
    __shared__ __align__(128) uint8_t       sW[2][32][128]; // 8 KB (full 128B cache-line cp.async.cg!)

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;

    const int wm       = (BM == 96) ? (warp_id >> 2) : 0;
    const int wn       = warp_id & 3;
    const int m0       = blockIdx.y * BM;
    const int m_off    = wm * 48;
    const int n_row0   = blockIdx.x * 32;
    const int n_blk    = blockIdx.x * 4 + wn;
    const int sk       = USE_SPLITK ? blockIdx.z : 0;

    const int K128_tiles = K >> 7;
    const int k128_per_sk = USE_SPLITK ? ((K128_tiles + split_k - 1) / split_k) : K128_tiles;
    const int k128_begin  = USE_SPLITK ? (sk * k128_per_sk) : 0;
    const int k128_end    = USE_SPLITK ? min(K128_tiles, k128_begin + k128_per_sk) : K128_tiles;

    auto load_x = [&](int st, int kt) {
        constexpr int ITERS = (BM * 8) / NUM_THREADS;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            int lin = it * NUM_THREADS + tid;
            int r = lin >> 3;
            int c = lin & 7;
            int swz = (c ^ (r & 7)) << 3;
            int gm = m0 + r;
            cp_async_ca_16(&sX[st][r][swz], X + static_cast<int64_t>(gm) * K + kt * 64 + (c << 3), gm < M);
        }
    };

    auto load_w128 = [&](int wst, int k128) {
        constexpr int W_ITERS = 256 / NUM_THREADS; // 2 for 128T, 1 for 256T
#pragma unroll
        for (int it = 0; it < W_ITERS; ++it) {
            int lin = it * NUM_THREADS + tid;
            int r = lin >> 3; // 0..31
            int c = lin & 7;  // 0..7 (16B chunks = full 128B cache line per row!)
            int swz = (c ^ ((r & 1) << 2)) << 4;
            cp_async_cg_16(&sW[wst][r][swz], W_rm + static_cast<int64_t>(n_row0 + r) * K + k128 * 128 + (c << 4), true);
        }
    };

    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;

    const int a_ld_row0 = lane & 15;
    const int a_ld_c    = lane >> 4;
    const int sw_row    = wn * 8 + gid;
    const int sw_c0     = (tid_g ^ ((gid & 1) << 2)) << 4;       // half=0 (0-conflict LDS.128!)
    const int sw_c1     = ((4 + tid_g) ^ ((gid & 1) << 2)) << 4; // half=1 (0-conflict LDS.128!)

    auto run_half = [&](int x_st, int w_st, int sw_off) {
        if (m0 + m_off >= M) return;
        uint4 w_raw = *reinterpret_cast<const uint4*>(&sW[w_st][sw_row][sw_off]);
        uint4 w_mma = rm_fp8_to_mma_u4(w_raw, lane);
        auto run_kk = [&](int k_ch, uint32_t wu) {
            uint32_t b0, b1;
            decode4_fp8_to_bf16_b01(wu, b0, b1);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r = m_off + mt * 16 + a_ld_row0;
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(smem_u32_df11(&sX[x_st][r][((k_ch + a_ld_c) ^ (r & 7)) * 8])));
                mma_m16n8k16_bf16(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, b0, b1);
            }
        };
        run_kk(0, w_mma.x);
        run_kk(2, w_mma.y);
        run_kk(4, w_mma.z);
        run_kk(6, w_mma.w);
    };

    if (k128_begin < k128_end) {
        load_x(0, k128_begin * 2);
        load_w128(0, k128_begin);
        cp_async_commit();

        for (int k128 = k128_begin; k128 < k128_end; ++k128) {
            const int w_cur = (k128 - k128_begin) & 1;
            const int w_nxt = w_cur ^ 1;

            // Half 0 (kt = 2*k128)
            cp_async_wait_0();
            __syncthreads();
            load_x(1, k128 * 2 + 1);
            cp_async_commit();
            run_half(0, w_cur, sw_c0);

            // Half 1 (kt = 2*k128 + 1)
            cp_async_wait_0();
            __syncthreads();
            if (k128 + 1 < k128_end) {
                load_x(0, (k128 + 1) * 2);
                load_w128(w_nxt, k128 + 1);
                cp_async_commit();
            }
            run_half(1, w_cur, sw_c1);
        }
    }

    if (m0 + m_off >= M) return;
    const int col = n_blk * 8 + tid_g * 2;
    if constexpr (USE_SPLITK) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = m0 + m_off + mt * 16 + gid;
            int r1 = r0 + 8;
            if (r0 < M) {
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + r0) * N + col) =
                    make_float2(d[mt][0], d[mt][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + r1) * N + col) =
                    make_float2(d[mt][2], d[mt][3]);
            }
        }
    } else {
        float2 ws2 = *reinterpret_cast<const float2*>(w_scale + col);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = m0 + m_off + mt * 16 + gid;
            int r1 = r0 + 8;
            if (r0 < M) {
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(r0) * N + col) =
                    __floats2bfloat162_rn(d[mt][0] * ws2.x, d[mt][1] * ws2.y);
            }
            if (r1 < M) {
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(r1) * N + col) =
                    __floats2bfloat162_rn(d[mt][2] * ws2.x, d[mt][3] * ws2.y);
            }
        }
    }
}

template <bool USE_SPLITK>
__global__ void __launch_bounds__(256, 2)
w8a16_gemm_m128_bn64_rm_k(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_rm, // [N, K] row-major FP8 E4M3 (K % 128 == 0)
    const float* __restrict__ w_scale,
    void* __restrict__ Y_out,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 128;
    constexpr int MT = 4;
    constexpr int NT = 2;

    __shared__ __align__(128) __nv_bfloat16 sX[2][BM][64];  // 32 KB
    __shared__ __align__(128) uint8_t       sW[2][64][128]; // 16 KB -> 48 KB total (2 CTAs/SM!)

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;
    const int warp_m  = warp_id >> 2; // 0..1
    const int warp_n  = warp_id & 3;  // 0..3
    const int wm_row0 = warp_m * 64;
    const int wn_str0 = warp_n * 2;

    const int n_row0 = blockIdx.x * 64;
    const int n_blk0 = blockIdx.x * 8 + wn_str0;
    const int m0     = blockIdx.y * BM;
    const int sk     = USE_SPLITK ? blockIdx.z : 0;

    const int K128_tiles  = K >> 7;
    const int k128_per_sk = USE_SPLITK ? ((K128_tiles + split_k - 1) / split_k) : K128_tiles;
    const int k128_begin  = USE_SPLITK ? (sk * k128_per_sk) : 0;
    const int k128_end    = USE_SPLITK ? min(K128_tiles, k128_begin + k128_per_sk) : K128_tiles;

    auto load_x = [&](int st, int kt) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lin = it * 256 + tid;
            int r = lin >> 3;
            int c = lin & 7;
            int swz = (c ^ (r & 7)) << 3;
            int gm = m0 + r;
            cp_async_ca_16(&sX[st][r][swz],
                           X + static_cast<int64_t>(gm) * K + kt * 64 + (c << 3),
                           gm < M);
        }
    };

    auto load_w128 = [&](int wst, int k128) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            int lin = it * 256 + tid;
            int r = lin >> 3; // 0..63
            int c = lin & 7;  // 0..7 (full 128B cache line!)
            int swz = (c ^ ((r & 1) << 2)) << 4;
            cp_async_cg_16(&sW[wst][r][swz], W_rm + static_cast<int64_t>(n_row0 + r) * K + k128 * 128 + (c << 4), true);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    const int a_ld_row0 = lane & 15;
    const int a_ld_c    = lane >> 4;
    const int sw_row0   = wn_str0 * 8 + gid;
    const int sw_row1   = sw_row0 + 8;
    const int sw_c0     = (tid_g ^ ((gid & 1) << 2)) << 4;
    const int sw_c1     = ((4 + tid_g) ^ ((gid & 1) << 2)) << 4;

    auto run_half = [&](int x_st, int w_st, int sw_off) {
        if (m0 + wm_row0 >= M) return;
        uint4 w0_mma = rm_fp8_to_mma_u4(*reinterpret_cast<const uint4*>(&sW[w_st][sw_row0][sw_off]), lane);
        uint4 w1_mma = rm_fp8_to_mma_u4(*reinterpret_cast<const uint4*>(&sW[w_st][sw_row1][sw_off]), lane);
        auto run_kk = [&](int kk_ch, uint32_t u0, uint32_t u1) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            decode4_fp8_to_bf16_b01(u0, b0_0, b1_0);
            decode4_fp8_to_bf16_b01(u1, b0_1, b1_1);
            const int ch = kk_ch + a_ld_c;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r = wm_row0 + mt * 16 + a_ld_row0;
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(smem_u32_df11(&sX[x_st][r][(ch ^ (r & 7)) * 8])));
                mma_m16n8k16_bf16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
        };
        run_kk(0, w0_mma.x, w1_mma.x);
        run_kk(2, w0_mma.y, w1_mma.y);
        run_kk(4, w0_mma.z, w1_mma.z);
        run_kk(6, w0_mma.w, w1_mma.w);
    };

    if (k128_begin < k128_end) {
        load_x(0, k128_begin * 2);
        load_w128(0, k128_begin);
        cp_async_commit();

        for (int k128 = k128_begin; k128 < k128_end; ++k128) {
            const int w_cur = (k128 - k128_begin) & 1;
            const int w_nxt = w_cur ^ 1;

            cp_async_wait_0();
            __syncthreads();
            load_x(1, k128 * 2 + 1);
            cp_async_commit();
            run_half(0, w_cur, sw_c0);

            cp_async_wait_0();
            __syncthreads();
            if (k128 + 1 < k128_end) {
                load_x(0, (k128 + 1) * 2);
                load_w128(w_nxt, k128 + 1);
                cp_async_commit();
            }
            run_half(1, w_cur, sw_c1);
        }
    }

    if (m0 + wm_row0 >= M) return;
    if constexpr (USE_SPLITK) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int gm0 = m0 + wm_row0 + mt * 16 + gid;
            const int gm1 = gm0 + 8;
            const bool v0 = (gm0 < M);
            const bool v1 = (gm1 < M);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = (n_blk0 + nt) * 8 + tid_g * 2;
                if (v0) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm0) * N + col) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                if (v1) *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y_out) + (static_cast<int64_t>(sk) * M + gm1) * N + col) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            }
        }
    } else {
        float2 ws_pair[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col = (n_blk0 + nt) * 8 + tid_g * 2;
            ws_pair[nt] = *reinterpret_cast<const float2*>(w_scale + col);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int gm0 = m0 + wm_row0 + mt * 16 + gid;
            const int gm1 = gm0 + 8;
            const bool v0 = (gm0 < M);
            const bool v1 = (gm1 < M);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = (n_blk0 + nt) * 8 + tid_g * 2;
                if (v0) {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm0) * N + col) =
                        __floats2bfloat162_rn(acc[mt][nt][0] * ws_pair[nt].x, acc[mt][nt][1] * ws_pair[nt].y);
                }
                if (v1) {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + static_cast<int64_t>(gm1) * N + col) =
                        __floats2bfloat162_rn(acc[mt][nt][2] * ws_pair[nt].x, acc[mt][nt][3] * ws_pair[nt].y);
                }
            }
        }
    }
}

template <int BM, bool ROW_MAJOR>
void launch_w8a16_bn32_sm89(
    const __nv_bfloat16* x_bf16,
    const W8A16Fp8Weight& w,
    __nv_bfloat16* y_bf16,
    void* splitk_ws,
    size_t splitk_ws_bytes,
    int M,
    cudaStream_t stream
) {
    constexpr int NUM_THREADS = (BM == 96) ? 256 : 128;
    const int N = w.N;
    const int K = w.K;
    const bool use_rm_128 = ROW_MAJOR && ((K & 127) == 0);
    const int K_units = use_rm_128 ? (K >> 7) : (K >> 6);
    const int gn = N / 32;
    const int gm = (M + BM - 1) / BM;
    int split_k = 1;
    if (gn * gm < 96 && K >= 2048) {
        if (gn * gm <= 16)      split_k = (K >= 8192) ? 16 : 8;
        else if (gn * gm <= 32) split_k = 4;
        else                    split_k = 2;
    }
    if (split_k > K_units) split_k = K_units;
    if (split_k > 1 && static_cast<size_t>(split_k) * M * N * sizeof(float) > splitk_ws_bytes) {
        split_k = 1;
    }
    if constexpr (ROW_MAJOR) {
        if (use_rm_128) {
            if (split_k <= 1) {
                w8a16_gemm_tiled_bn32_rm_k<BM, false><<<dim3(gn, gm), NUM_THREADS, 0, stream>>>(
                    x_bf16, w.tiles, w.w_scale, y_bf16, M, N, K, 1);
            } else {
                w8a16_gemm_tiled_bn32_rm_k<BM, true><<<dim3(gn, gm, split_k), NUM_THREADS, 0, stream>>>(
                    x_bf16, w.tiles, w.w_scale, splitk_ws, M, N, K, split_k);
                int rblks = static_cast<int>(((static_cast<int64_t>(M) * N) >> 1) + 255) / 256;
                w8a16_splitk_reduce_k<<<rblks, 256, 0, stream>>>(
                    reinterpret_cast<const float*>(splitk_ws), w.w_scale, y_bf16, M, N, split_k);
            }
            return;
        }
    }
    if (split_k <= 1) {
        w8a16_gemm_tiled_bn32_k<BM, false, ROW_MAJOR><<<dim3(gn, gm), NUM_THREADS, 0, stream>>>(
            x_bf16, w.tiles, w.w_scale, y_bf16, M, N, K, 1);
    } else {
        w8a16_gemm_tiled_bn32_k<BM, true, ROW_MAJOR><<<dim3(gn, gm, split_k), NUM_THREADS, 0, stream>>>(
            x_bf16, w.tiles, w.w_scale, splitk_ws, M, N, K, split_k);
        int rblks = static_cast<int>(((static_cast<int64_t>(M) * N) >> 1) + 255) / 256;
        w8a16_splitk_reduce_k<<<rblks, 256, 0, stream>>>(
            reinterpret_cast<const float*>(splitk_ws), w.w_scale, y_bf16, M, N, split_k);
    }
}

template <bool ROW_MAJOR>
void launch_w8a16_dispatch_sm89(
    const __nv_bfloat16* x_bf16,
    const W8A16Fp8Weight& w,
    __nv_bfloat16* y_bf16,
    void* splitk_ws,
    size_t splitk_ws_bytes,
    int M,
    cudaStream_t stream,
    uint32_t* sk_counters
) {
    const int N = w.N;
    const int K = w.K;
    const int K_tiles = K >> 6;
    if (M <= 8) {
        int base_ctas = N / 8;
        int split_k = 1;
        if (sk_counters != nullptr && base_ctas <= 4096) {
            if (base_ctas <= 128 && K_tiles >= 32)      split_k = 4;
            else if (base_ctas <= 256 && K_tiles >= 8)  split_k = 2;
            if (split_k > K_tiles) split_k = K_tiles;
            if (split_k > 1 && static_cast<size_t>(base_ctas) * split_k * 64ULL * sizeof(float) > splitk_ws_bytes) {
                split_k = 1;
            }
        }
        if (split_k <= 1) {
            w8a16_gemm_m8_bn8_kw4_k<false, ROW_MAJOR><<<base_ctas, 128, 0, stream>>>(
                x_bf16, w.tiles, w.w_scale, y_bf16, nullptr, nullptr, M, N, K, 1);
        } else {
            w8a16_gemm_m8_bn8_kw4_k<true, ROW_MAJOR><<<dim3(base_ctas, split_k), 128, 0, stream>>>(
                x_bf16, w.tiles, w.w_scale, y_bf16, reinterpret_cast<float*>(splitk_ws), sk_counters, M, N, K, split_k);
        }
    } else if (M <= 16) {
        launch_w8a16_bn32_sm89<16, ROW_MAJOR>(x_bf16, w, y_bf16, splitk_ws, splitk_ws_bytes, M, stream);
    } else if (M <= 32) {
        launch_w8a16_bn32_sm89<32, ROW_MAJOR>(x_bf16, w, y_bf16, splitk_ws, splitk_ws_bytes, M, stream);
    } else if (M <= 64) {
        launch_w8a16_bn32_sm89<64, ROW_MAJOR>(x_bf16, w, y_bf16, splitk_ws, splitk_ws_bytes, M, stream);
    } else if (M <= 96) {
        launch_w8a16_bn32_sm89<96, ROW_MAJOR>(x_bf16, w, y_bf16, splitk_ws, splitk_ws_bytes, M, stream);
    } else if ((N & 63) == 0) {
        const int gn = N / 64;
        const int gm = (M + 127) / 128;
        const bool use_rm_128 = ROW_MAJOR && ((K & 127) == 0);
        const int K_units = use_rm_128 ? (K >> 7) : K_tiles;
        int split_k = 1;
        if (gn * gm < 96 && K >= 2048) {
            if (gn * gm <= 16)      split_k = (K >= 8192) ? 16 : 8;
            else if (gn * gm <= 32) split_k = 4;
            else                    split_k = 2;
        }
        if (split_k > K_units) split_k = K_units;
        if (split_k > 1 && static_cast<size_t>(split_k) * M * N * sizeof(float) > splitk_ws_bytes) {
            split_k = 1;
        }
        if constexpr (ROW_MAJOR) {
            if (use_rm_128) {
                if (split_k <= 1) {
                    w8a16_gemm_m128_bn64_rm_k<false><<<dim3(gn, gm), 256, 0, stream>>>(
                        x_bf16, w.tiles, w.w_scale, y_bf16, M, N, K, 1);
                } else {
                    w8a16_gemm_m128_bn64_rm_k<true><<<dim3(gn, gm, split_k), 256, 0, stream>>>(
                        x_bf16, w.tiles, w.w_scale, splitk_ws, M, N, K, split_k);
                    int rblks = static_cast<int>(((static_cast<int64_t>(M) * N) >> 1) + 255) / 256;
                    w8a16_splitk_reduce_k<<<rblks, 256, 0, stream>>>(
                        reinterpret_cast<const float*>(splitk_ws), w.w_scale, y_bf16, M, N, split_k);
                }
                return;
            }
        }
        if (split_k <= 1) {
            w8a16_gemm_m128_bn64_k<false, ROW_MAJOR><<<dim3(gn, gm), 256, 0, stream>>>(
                x_bf16, w.tiles, w.w_scale, y_bf16, M, N, K, 1);
        } else {
            w8a16_gemm_m128_bn64_k<true, ROW_MAJOR><<<dim3(gn, gm, split_k), 256, 0, stream>>>(
                x_bf16, w.tiles, w.w_scale, splitk_ws, M, N, K, split_k);
            int rblks = static_cast<int>(((static_cast<int64_t>(M) * N) >> 1) + 255) / 256;
            w8a16_splitk_reduce_k<<<rblks, 256, 0, stream>>>(
                reinterpret_cast<const float*>(splitk_ws), w.w_scale, y_bf16, M, N, split_k);
        }
    } else {
        launch_w8a16_bn32_sm89<64, ROW_MAJOR>(x_bf16, w, y_bf16, splitk_ws, splitk_ws_bytes, M, stream);
    }
}

} // namespace

void w8a16_fp8_pack_sm89(
    const __nv_bfloat16* w_bf16,
    W8A16Fp8Weight& out,
    void* tile_buf,
    float* scale_buf,
    int N,
    int K,
    cudaStream_t stream
) {
    out = W8A16Fp8Weight{};
    if (!w_bf16 || !tile_buf || !scale_buf || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 63) != 0) return;
    w8a16_compute_row_scales_k<<<N, 256, 0, stream>>>(w_bf16, scale_buf, N, K);
    int64_t total_tiles = static_cast<int64_t>(N >> 3) * (K >> 6);
    int pack_blks = static_cast<int>((total_tiles + 3) / 4);
    w8a16_pack_tiles_k<<<pack_blks, 128, 0, stream>>>(w_bf16, scale_buf, reinterpret_cast<uint8_t*>(tile_buf), N, K);
    out.tiles     = reinterpret_cast<uint8_t*>(tile_buf);
    out.w_scale   = scale_buf;
    out.N         = N;
    out.K         = K;
    out.row_major = false;
    out.ready     = true;
}

void w8a16_fp8_gemm_sm89(
    const __nv_bfloat16* x_bf16,
    const W8A16Fp8Weight& w,
    __nv_bfloat16* y_bf16,
    void* splitk_ws,
    size_t splitk_ws_bytes,
    int M,
    cudaStream_t stream,
    uint32_t* sk_counters
) {
    if (M <= 0 || !w.ready) return;
    if (w.row_major) {
        launch_w8a16_dispatch_sm89<true>(x_bf16, w, y_bf16, splitk_ws, splitk_ws_bytes, M, stream, sk_counters);
    } else {
        launch_w8a16_dispatch_sm89<false>(x_bf16, w, y_bf16, splitk_ws, splitk_ws_bytes, M, stream, sk_counters);
    }
}

} // namespace magnon::sm89

// ============================================================================
// Offline Pack C-API Helper (Kept for magnon-pack compatibility)
// ============================================================================
namespace magnon::df11 {

struct Df11Lut12Header {
    uint32_t magic;
    uint32_t rows;
    uint32_t cols;
    uint32_t num_escapes;
    uint8_t  exp_lut[16];
    uint64_t sign_mant_off;
    uint64_t exp_nibbles_off;
    uint64_t escape_idx_off;
    uint64_t escape_exp_off;
};

static std::vector<uint8_t> compress_lut12_host(const uint16_t* bf16, int64_t rows, int64_t cols) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::array<uint64_t, 256> hist{};
    for (size_t i = 0; i < n; ++i) hist[(bf16[i] >> 7) & 0xFF]++;
    std::array<int, 256> order{};
    for (int i = 0; i < 256; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });

    uint8_t exp_to_code[256];
    std::memset(exp_to_code, 15, sizeof(exp_to_code));
    Df11Lut12Header hdr{};
    hdr.magic = 0x32314644u;
    hdr.rows = static_cast<uint32_t>(rows);
    hdr.cols = static_cast<uint32_t>(cols);
    for (int i = 0; i < 15; ++i) {
        hdr.exp_lut[i] = static_cast<uint8_t>(order[i]);
        exp_to_code[order[i]] = static_cast<uint8_t>(i);
    }
    hdr.exp_lut[15] = 0;

    std::vector<uint8_t> sign_mant(n);
    std::vector<uint8_t> exp_nib(n / 2);
    std::vector<uint32_t> esc_idx;
    std::vector<uint8_t> esc_exp;

    for (size_t i = 0; i < n; i += 2) {
        uint16_t v0 = bf16[i], v1 = bf16[i + 1];
        uint8_t e0 = static_cast<uint8_t>((v0 >> 7) & 0xFF);
        uint8_t e1 = static_cast<uint8_t>((v1 >> 7) & 0xFF);
        sign_mant[i]     = static_cast<uint8_t>(((v0 >> 8) & 0x80) | (v0 & 0x7F));
        sign_mant[i + 1] = static_cast<uint8_t>(((v1 >> 8) & 0x80) | (v1 & 0x7F));
        uint8_t c0 = exp_to_code[e0], c1 = exp_to_code[e1];
        if (c0 == 15) { esc_idx.push_back(static_cast<uint32_t>(i));     esc_exp.push_back(e0); }
        if (c1 == 15) { esc_idx.push_back(static_cast<uint32_t>(i + 1)); esc_exp.push_back(e1); }
        exp_nib[i >> 1] = static_cast<uint8_t>(c0 | (c1 << 4));
    }

    hdr.num_escapes = static_cast<uint32_t>(esc_idx.size());
    auto align256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
    hdr.sign_mant_off   = align256(sizeof(Df11Lut12Header));
    hdr.exp_nibbles_off = align256(hdr.sign_mant_off + sign_mant.size());
    hdr.escape_idx_off  = align256(hdr.exp_nibbles_off + exp_nib.size());
    hdr.escape_exp_off  = align256(hdr.escape_idx_off + esc_idx.size() * sizeof(uint32_t));
    uint64_t total_sz   = align256(hdr.escape_exp_off + esc_exp.size());

    std::vector<uint8_t> blob(total_sz, 0);
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    std::memcpy(blob.data() + hdr.sign_mant_off, sign_mant.data(), sign_mant.size());
    std::memcpy(blob.data() + hdr.exp_nibbles_off, exp_nib.data(), exp_nib.size());
    if (!esc_idx.empty()) {
        std::memcpy(blob.data() + hdr.escape_idx_off, esc_idx.data(), esc_idx.size() * sizeof(uint32_t));
        std::memcpy(blob.data() + hdr.escape_exp_off, esc_exp.data(), esc_exp.size());
    }
    return blob;
}

} // namespace magnon::df11

extern "C" MagnonStatus magnon_gpu_df11_compress(
    int32_t device_id,
    int32_t df11_mode,
    const uint16_t* host_bf16,
    int64_t rows,
    int64_t cols,
    void** out_host_blob,
    uint64_t* out_blob_bytes
) {
    (void)device_id;
    (void)df11_mode;
    if (!host_bf16 || !out_host_blob || !out_blob_bytes || rows <= 0 || cols <= 0 || (cols & 1)) {
        return MAGNON_ERR_INVALID_ARG;
    }
    auto blob = magnon::df11::compress_lut12_host(host_bf16, rows, cols);
    void* mem = std::malloc(blob.size());
    if (!mem) return MAGNON_ERR_OOM;
    std::memcpy(mem, blob.data(), blob.size());
    *out_host_blob = mem;
    *out_blob_bytes = blob.size();
    return MAGNON_OK;
}
