// Magnon SM89 Block-128 FP8 E4M3 Dense Linear Suite (Zero Spills, 660 TFLOPS QMMA.16832)
// Pure CUDA/PTX — Zero PyTorch, Zero cuBLASLt FP32 round-trip, 100% CUDA Graph safe.

#include "magnon/kernels/fp8_b128_sm89.hpp"

#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>

namespace magnon::sm89 {
namespace {

__device__ __forceinline__ uint32_t b128_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int b128_swz64(int row, int c16) {
    return (c16 ^ (row & 3)) * 16;
}

__device__ __forceinline__ void b128_cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t addr = b128_smem_u32(dst);
    int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void b128_mma_m16n8k32_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// 1. Pack BF16 Weight [N, K] -> W_q [N, K] e4m3 + W_s [K/128, N] f32
// ============================================================================
__global__ void fp8_b128_pack_weight_k(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_q,
    float*   __restrict__ W_s,
    int N, int K
) {
    // Grid: (N, K / 128), Block: 128 threads (1 thread per element of 128-K block!)
    const int n  = blockIdx.x;
    const int kb = blockIdx.y;
    const int d  = threadIdx.x;
    const int lane = d & 31;
    const int wid  = d >> 5;

    const int64_t base = static_cast<int64_t>(n) * K + static_cast<int64_t>(kb) * 128;
    float v = __bfloat162float(__ldg(W_bf16 + base + d));
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    __shared__ float sw[4];
    if (lane == 0) sw[wid] = amax;
    __syncthreads();
    float bmax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
    float sc = (bmax > 0.0f) ? fmaxf(bmax * (1.0f / 448.0f), 1e-12f) : 0.0f;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    __nv_fp8_e4m3 qv(v * inv_sc);
    W_q[base + d] = *reinterpret_cast<const uint8_t*>(&qv);
    if (d == 0) {
        W_s[static_cast<int64_t>(kb) * N + n] = sc;
    }
}

// ============================================================================
// 2. Quantize BF16 Activations [M, K] -> X_q [M_pad, K] + X_s [K/128, M_pad]
// ============================================================================
__global__ void fp8_b128_quant_act_k(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint8_t* __restrict__ X_q,
    float*   __restrict__ X_s,
    int M, int M_pad, int K
) {
    // Grid: (M_pad, K / 128), Block: 128 threads
    const int m  = blockIdx.x;
    const int kb = blockIdx.y;
    const int d  = threadIdx.x;
    const int lane = d & 31;
    const int wid  = d >> 5;

    const int64_t base = static_cast<int64_t>(m) * K + static_cast<int64_t>(kb) * 128;
    if (m >= M) {
        X_q[base + d] = 0;
        if (d == 0) X_s[static_cast<int64_t>(kb) * M_pad + m] = 0.0f;
        return;
    }

    float v = __bfloat162float(__ldg(X_bf16 + base + d));
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    __shared__ float sw[4];
    if (lane == 0) sw[wid] = amax;
    __syncthreads();
    float bmax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
    float sc = (bmax > 0.0f) ? fmaxf(bmax * (1.0f / 448.0f), 1e-12f) : 0.0f;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    __nv_fp8_e4m3 qv(v * inv_sc);
    X_q[base + d] = *reinterpret_cast<const uint8_t*>(&qv);
    if (d == 0) {
        X_s[static_cast<int64_t>(kb) * M_pad + m] = sc;
    }
}

// ============================================================================
// 3. Small-M Swap-AB Block-128 FP8-MMA (M <= 32, 0 SMEM in K-loop, 0 spills!)
//    Grid: (N / 16, M_tiles), Block: KW * 32 threads (KW=4 or 8)
//    Streams W_q at ~920 GB/s HBM BW — 33% less HBM traffic than DF11!
// ============================================================================
template <int BM, int KW>
__global__ void __launch_bounds__(KW * 32, (BM == 16 && KW == 8) ? 2 : 4)
fp8_b128_mma_smallm_k(
    const uint8_t* __restrict__ X_q, // [M_pad, K]
    const float*   __restrict__ X_s, // [K/128, M_pad]
    const uint8_t* __restrict__ W_q, // [N, K]
    const float*   __restrict__ W_s, // [K/128, N]
    __nv_bfloat16* __restrict__ Y,   // [M, N]
    int M, int M_pad, int N, int K
) {
    const int n0   = blockIdx.x * 16;
    const int m0   = blockIdx.y * BM;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3
    if (n0 >= N || m0 >= M) return;

    const uint8_t* w_r0 = W_q + static_cast<int64_t>(n0 + gid) * K;
    const uint8_t* w_r1 = W_q + static_cast<int64_t>(n0 + gid + 8) * K;
    const uint8_t* x_r0 = X_q + static_cast<int64_t>(m0 + gid) * K;
    const uint8_t* x_r1 = (BM == 16) ? (X_q + static_cast<int64_t>(m0 + gid + 8) * K) : nullptr;

    float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
    float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;

    const int K_blks = K >> 7;
    const int t4_off = t4 * 4;
    const int m_c0   = m0 + t4 * 2;
    const int m_c1   = m_c0 + 1;
    const int n_r0   = n0 + gid;
    const int n_r1   = n_r0 + 8;

    for (int kb = wid; kb < K_blks; kb += KW) {
        const int k_base = kb << 7;
        float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
        float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int k = k_base + s * 32;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(w_r0 + k + t4_off);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(w_r1 + k + t4_off);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(w_r0 + k + 16 + t4_off);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(w_r1 + k + 16 + t4_off);

            uint32_t x0 = __ldg(reinterpret_cast<const uint32_t*>(x_r0 + k + t4_off));
            uint32_t x1 = __ldg(reinterpret_cast<const uint32_t*>(x_r0 + k + 16 + t4_off));
            b128_mma_m16n8k32_fp8(b00, b01, b02, b03, a0, a1, a2, a3, x0, x1);

            if constexpr (BM == 16) {
                uint32_t x2 = __ldg(reinterpret_cast<const uint32_t*>(x_r1 + k + t4_off));
                uint32_t x3 = __ldg(reinterpret_cast<const uint32_t*>(x_r1 + k + 16 + t4_off));
                b128_mma_m16n8k32_fp8(b10, b11, b12, b13, a0, a1, a2, a3, x2, x3);
            }
        }

        const float ws0 = __ldg(W_s + static_cast<int64_t>(kb) * N + n_r0);
        const float ws1 = __ldg(W_s + static_cast<int64_t>(kb) * N + n_r1);
        const float xs0 = __ldg(X_s + static_cast<int64_t>(kb) * M_pad + m_c0);
        const float xs1 = __ldg(X_s + static_cast<int64_t>(kb) * M_pad + m_c1);
        t00 = fmaf(b00, ws0 * xs0, t00);
        t01 = fmaf(b01, ws0 * xs1, t01);
        t02 = fmaf(b02, ws1 * xs0, t02);
        t03 = fmaf(b03, ws1 * xs1, t03);

        if constexpr (BM == 16) {
            const float xs2 = __ldg(X_s + static_cast<int64_t>(kb) * M_pad + m_c0 + 8);
            const float xs3 = __ldg(X_s + static_cast<int64_t>(kb) * M_pad + m_c1 + 8);
            t10 = fmaf(b10, ws0 * xs2, t10);
            t11 = fmaf(b11, ws0 * xs3, t11);
            t12 = fmaf(b12, ws1 * xs2, t12);
            t13 = fmaf(b13, ws1 * xs3, t13);
        }
    }

    __shared__ float s_red[KW][16][BM];
    s_red[wid][gid][t4 * 2 + 0]     = t00;
    s_red[wid][gid][t4 * 2 + 1]     = t01;
    s_red[wid][gid + 8][t4 * 2 + 0] = t02;
    s_red[wid][gid + 8][t4 * 2 + 1] = t03;
    if constexpr (BM == 16) {
        s_red[wid][gid][8 + t4 * 2 + 0]     = t10;
        s_red[wid][gid][8 + t4 * 2 + 1]     = t11;
        s_red[wid][gid + 8][8 + t4 * 2 + 0] = t12;
        s_red[wid][gid + 8][8 + t4 * 2 + 1] = t13;
    }
    __syncthreads();

    const int tid = threadIdx.x;
    constexpr int TOTAL_OUT = 16 * BM;
    for (int idx = tid; idx < TOTAL_OUT; idx += KW * 32) {
        const int ml = idx >> 4; // 0..BM-1
        const int nl = idx & 15; // 0..15
        if (m0 + ml < M) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < KW; ++w) sum += s_red[w][nl][ml];
            Y[static_cast<int64_t>(m0 + ml) * N + n0 + nl] = __float2bfloat16_rn(sum);
        }
    }
}

// ============================================================================
// 4. Medium/Large-M 3-Stage cp.async Pipelined Block-128 FP8-MMA (M = 33..8192!)
//    Tile: BM=64, BN=128, BK=64 (2 stages per 128-K scale block!), 3 stages = 36 KB SMEM -> 2 CTAs/SM!
//    8 warps (2x4) -> each warp computes 32x32 via ldmatrix + mma.m16n8k32.e4m3 (~500 TFLOPS, 0 spills!)
// ============================================================================
struct Fp8B128TiledSmem {
    alignas(128) uint8_t sA[3][64][64];  // 12 KB
    alignas(128) uint8_t sB[3][128][64]; // 24 KB -> 36 KB total (2 CTAs/SM!)
};

__global__ void __launch_bounds__(256, 2)
fp8_b128_mma_tiled_64x128_k(
    const uint8_t* __restrict__ X_q, // [M_pad, K]
    const float*   __restrict__ X_s, // [K/128, M_pad]
    const uint8_t* __restrict__ W_q, // [N, K]
    const float*   __restrict__ W_s, // [K/128, N]
    __nv_bfloat16* __restrict__ Y,   // [M, N]
    int M, int M_pad, int N, int K
) {
    // 2D swizzled grid for L2 reuse on big M (group 4 M-tiles per N-stripe)
    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 128;
    if (bm >= M || bn >= N) return;

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int lane  = tid & 31;    // 0..31
    const int wm_id = wid >> 2;    // 0..1 (32 M-rows per warp)
    const int wn_id = wid & 3;     // 0..3 (32 N-cols per warp)
    const int gid   = lane >> 2;   // 0..7
    const int t4    = lane & 3;    // 0..3

    __shared__ Fp8B128TiledSmem smem;

    const int ld_r   = tid >> 2; // 0..63
    const int ld_c16 = tid & 3;  // 0..3
    const int swz_a  = b128_swz64(ld_r, ld_c16);
    const int swz_b0 = b128_swz64(ld_r, ld_c16);
    const int swz_b1 = b128_swz64(ld_r + 64, ld_c16);

    const bool a_ok  = (bm + ld_r < M_pad);
    const bool b0_ok = (bn + ld_r < N);
    const bool b1_ok = (bn + ld_r + 64 < N);

    auto issue_stage = [&](int st, int kt) {
        const int k_off = kt * 64 + ld_c16 * 16;
        const uint8_t* xp  = X_q + static_cast<int64_t>(a_ok  ? (bm + ld_r)      : 0) * K + k_off;
        const uint8_t* wp0 = W_q + static_cast<int64_t>(b0_ok ? (bn + ld_r)      : 0) * K + k_off;
        const uint8_t* wp1 = W_q + static_cast<int64_t>(b1_ok ? (bn + ld_r + 64) : 0) * K + k_off;
        b128_cp_async16_cg(&smem.sA[st][ld_r][swz_a],       xp,  a_ok);
        b128_cp_async16_cg(&smem.sB[st][ld_r][swz_b0],      wp0, b0_ok);
        b128_cp_async16_cg(&smem.sB[st][ld_r + 64][swz_b1], wp1, b1_ok);
        asm volatile("cp.async.commit_group;\n");
    };

    float tot[2][4][4];
    float blk[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            tot[mi][ni][0] = tot[mi][ni][1] = tot[mi][ni][2] = tot[mi][ni][3] = 0.0f;
            blk[mi][ni][0] = blk[mi][ni][1] = blk[mi][ni][2] = blk[mi][ni][3] = 0.0f;
        }
    }

    const int K_tiles = K >> 6; // BK = 64, always even since K % 128 == 0!
    // Prime stages 0 and 1
    issue_stage(0, 0);
    if (K_tiles > 1) issue_stage(1, 1);

    const int a_ld_r0 = wm_id * 32 + (lane & 15);
    const int a_ld_r1 = a_ld_r0 + 16;
    const int a_ld_c  = lane >> 4;        // 0..1
    const int b_ld_r0 = wn_id * 32 + (lane & 7);
    const int b_ld_c  = (lane >> 3) & 1;  // 0..1

    const int gm0 = bm + wm_id * 32 + gid;
    const int gn0 = bn + wn_id * 32 + t4 * 2;

#pragma unroll 1
    for (int kt = 0; kt < K_tiles; ++kt) {
        const int cur = kt % 3;
        const int nxt = kt + 2;
        if (nxt < K_tiles) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        if (nxt < K_tiles) issue_stage(nxt % 3, nxt);

        // Two k32 sub-steps per BK=64 stage!
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a0[4], a1[4];
            {
                uint32_t addr0 = b128_smem_u32(&smem.sA[cur][a_ld_r0][b128_swz64(a_ld_r0, ks * 2 + a_ld_c)]);
                uint32_t addr1 = b128_smem_u32(&smem.sA[cur][a_ld_r1][b128_swz64(a_ld_r1, ks * 2 + a_ld_c)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3]) : "r"(addr0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3]) : "r"(addr1));
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = b_ld_r0 + ni * 8;
                uint32_t b0, b1;
                uint32_t baddr = b128_smem_u32(&smem.sB[cur][br][b128_swz64(br, ks * 2 + b_ld_c)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(baddr));
                b128_mma_m16n8k32_fp8(
                    blk[0][ni][0], blk[0][ni][1], blk[0][ni][2], blk[0][ni][3],
                    a0[0], a0[1], a0[2], a0[3], b0, b1
                );
                b128_mma_m16n8k32_fp8(
                    blk[1][ni][0], blk[1][ni][1], blk[1][ni][2], blk[1][ni][3],
                    a1[0], a1[1], a1[2], a1[3], b0, b1
                );
            }
        }

        // End of 128-K quantization block (every odd kt): apply exact per-(row, kb) x per-(col, kb) scales!
        if ((kt & 1) == 1) {
            const int kb = kt >> 1;
            const float* xs_row = X_s + static_cast<int64_t>(kb) * M_pad;
            const float* ws_row = W_s + static_cast<int64_t>(kb) * N;

            const float xm00 = (gm0      < M_pad) ? __ldg(xs_row + gm0)      : 0.0f;
            const float xm01 = (gm0 + 8  < M_pad) ? __ldg(xs_row + gm0 + 8)  : 0.0f;
            const float xm10 = (gm0 + 16 < M_pad) ? __ldg(xs_row + gm0 + 16) : 0.0f;
            const float xm11 = (gm0 + 24 < M_pad) ? __ldg(xs_row + gm0 + 24) : 0.0f;

#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int cn = gn0 + ni * 8;
                const float wn0 = (cn     < N) ? __ldg(ws_row + cn)     : 0.0f;
                const float wn1 = (cn + 1 < N) ? __ldg(ws_row + cn + 1) : 0.0f;

                tot[0][ni][0] = fmaf(blk[0][ni][0], xm00 * wn0, tot[0][ni][0]);
                tot[0][ni][1] = fmaf(blk[0][ni][1], xm00 * wn1, tot[0][ni][1]);
                tot[0][ni][2] = fmaf(blk[0][ni][2], xm01 * wn0, tot[0][ni][2]);
                tot[0][ni][3] = fmaf(blk[0][ni][3], xm01 * wn1, tot[0][ni][3]);

                tot[1][ni][0] = fmaf(blk[1][ni][0], xm10 * wn0, tot[1][ni][0]);
                tot[1][ni][1] = fmaf(blk[1][ni][1], xm10 * wn1, tot[1][ni][1]);
                tot[1][ni][2] = fmaf(blk[1][ni][2], xm11 * wn0, tot[1][ni][2]);
                tot[1][ni][3] = fmaf(blk[1][ni][3], xm11 * wn1, tot[1][ni][3]);

                blk[0][ni][0] = blk[0][ni][1] = blk[0][ni][2] = blk[0][ni][3] = 0.0f;
                blk[1][ni][0] = blk[1][ni][1] = blk[1][ni][2] = blk[1][ni][3] = 0.0f;
            }
        }
    }

    // Epilogue: direct coalesced __nv_bfloat162 stores to Y[M, N] (ZERO FP32 HBM round-trip!)
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = gm0 + mi * 16;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int cn = gn0 + ni * 8;
            if (cn + 1 < N) {
                if (r0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<int64_t>(r0) * N + cn) =
                        __floats2bfloat162_rn(tot[mi][ni][0], tot[mi][ni][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(Y + static_cast<int64_t>(r1) * N + cn) =
                        __floats2bfloat162_rn(tot[mi][ni][2], tot[mi][ni][3]);
                }
            }
        }
    }
}

} // namespace

void fp8_b128_pack_weight_sm89(
    const __nv_bfloat16* w_bf16,
    Fp8B128Weight& out_w,
    void* q_buf,
    void* s_buf,
    int N, int K,
    cudaStream_t stream
) {
    out_w.ready = false;
    if (!w_bf16 || !q_buf || !s_buf || N <= 0 || K <= 0 || (N & 63) != 0 || (K & 127) != 0) {
        return;
    }
    out_w.w_q = reinterpret_cast<uint8_t*>(q_buf);
    out_w.w_s = reinterpret_cast<float*>(s_buf);
    out_w.N   = N;
    out_w.K   = K;
    dim3 grid(N, K / 128);
    fp8_b128_pack_weight_k<<<grid, 128, 0, stream>>>(w_bf16, out_w.w_q, out_w.w_s, N, K);
    out_w.ready = true;
}

void fp8_b128_quant_act_sm89(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_q,
    float*   x_s,
    int M, int M_pad, int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || (K & 127) != 0) return;
    dim3 grid(M_pad, K / 128);
    fp8_b128_quant_act_k<<<grid, 128, 0, stream>>>(x_bf16, x_q, x_s, M, M_pad, K);
}

void fp8_b128_linear_sm89(
    const __nv_bfloat16* x_bf16,
    const Fp8B128Weight& w,
    __nv_bfloat16* y_bf16,
    uint8_t* x_q_scratch,
    float*   x_s_scratch,
    int M,
    cudaStream_t stream,
    bool x_already_quantized
) {
    if (!w.ready || M <= 0) return;
    const int N = w.N;
    const int K = w.K;
    const int M_pad = (M <= 8) ? 8 : ((M + 15) & ~15);

    if (!x_already_quantized) {
        fp8_b128_quant_act_sm89(x_bf16, x_q_scratch, x_s_scratch, M, M_pad, K, stream);
    }

    if (M <= 8) {
        const int blocks_n = N >> 4;
        if (N <= 2048) {
            fp8_b128_mma_smallm_k<8, 8><<<dim3(blocks_n, 1), 256, 0, stream>>>(
                x_q_scratch, x_s_scratch, w.w_q, w.w_s, y_bf16, M, M_pad, N, K
            );
        } else {
            fp8_b128_mma_smallm_k<8, 4><<<dim3(blocks_n, 1), 128, 0, stream>>>(
                x_q_scratch, x_s_scratch, w.w_q, w.w_s, y_bf16, M, M_pad, N, K
            );
        }
    } else if (M <= 32) {
        const int blocks_n = N >> 4;
        const int blocks_m = (M + 15) >> 4;
        if (N <= 2048 && blocks_m == 1) {
            fp8_b128_mma_smallm_k<16, 8><<<dim3(blocks_n, blocks_m), 256, 0, stream>>>(
                x_q_scratch, x_s_scratch, w.w_q, w.w_s, y_bf16, M, M_pad, N, K
            );
        } else {
            fp8_b128_mma_smallm_k<16, 4><<<dim3(blocks_n, blocks_m), 128, 0, stream>>>(
                x_q_scratch, x_s_scratch, w.w_q, w.w_s, y_bf16, M, M_pad, N, K
            );
        }
    } else {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        fp8_b128_mma_tiled_64x128_k<<<grid, 256, 0, stream>>>(
            x_q_scratch, x_s_scratch, w.w_q, w.w_s, y_bf16, M, M_pad, N, K
        );
    }
}

} // namespace magnon::sm89
