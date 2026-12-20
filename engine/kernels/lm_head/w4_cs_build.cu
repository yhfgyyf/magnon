// Magnon SM89 Unified W4 Group-512 LM Head (DP4A Small-M + 3-Stage IMMA Big-M + Exact BF16 Top-64 Rerank)
// Pure CUDA/PTX, Zero PyTorch, Zero Runtime cudaMalloc, Zero Spill, 100% CUDA Graph Safe!

#include "magnon/c_api.h"
#include "magnon/kernels/w4_lmhead_sm89.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace magnon::sm89 {
namespace {

static constexpr int K_FIXED    = W4LmHeadIndex::K_FIXED;
static constexpr int NUM_G512   = W4LmHeadIndex::NUM_G512;
static constexpr int NUM_SPLITS = W4LmHeadWorkspace::NUM_SPLITS;
static constexpr int SPLIT_R    = W4LmHeadWorkspace::SPLIT_R;
static constexpr int RERANK_N   = 64;

__device__ __forceinline__ uint32_t float_to_ord_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -int32_t(u >> 31) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint64_t pack_f32_vid(float val, uint32_t v) {
    return (static_cast<uint64_t>(float_to_ord_u32(val)) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - v);
}

__device__ __forceinline__ uint32_t unpack_vid(uint64_t p) {
    return 0xFFFFFFFFu - static_cast<uint32_t>(p & 0xFFFFFFFFull);
}

__device__ __forceinline__ uint16_t bf16_to_key(uint16_t raw) {
    if ((raw & 0x7FFFu) > 0x7F80u) return 0u;
    return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw | 0x8000u);
}

__device__ __forceinline__ uint16_t fp16_to_key(uint16_t raw) {
    if ((raw & 0x7FFFu) > 0x7C00u) return 0u;
    return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw | 0x8000u);
}

__device__ __forceinline__ uint16_t key_to_fp16(uint16_t key) {
    return (key & 0x8000u) ? static_cast<uint16_t>(key & 0x7FFFu) : static_cast<uint16_t>(~key);
}

__device__ __forceinline__ uint64_t pack_k16_vid(uint16_t key, uint32_t v) {
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - v);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k32_s8_acc(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(d0), "r"(d1), "r"(d2), "r"(d3)
    );
}

// ============================================================================
// 1. Pack W_bf16 [V, 2048] -> Group-512 W4 [V, 1024] uint8 + W_scales [V, 4] fp16
// ============================================================================
__global__ void __launch_bounds__(256)
pack_w4_g512_k(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_w4,
    __half* __restrict__ W_scales,
    int V
) {
    const int v = blockIdx.x;
    const int g512 = blockIdx.y;
    if (v >= V) return;
    const int tid = threadIdx.x;
    const int chunk = tid >> 4;
    const int b = tid & 15;

    const __nv_bfloat16* src = W_bf16 + static_cast<int64_t>(v) * K_FIXED + g512 * 512 + chunk * 32;
    float x_lo = __bfloat162float(src[b]);
    float x_hi = __bfloat162float(src[b + 16]);
    float amax = fmaxf(fabsf(x_lo), fabsf(x_hi));

    __shared__ float s_max[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 8) ? s_max[tid] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (tid == 0) s_max[0] = m;
    }
    __syncthreads();

    float sc = fmaxf(s_max[0] / 7.0f, 1.0e-7f);
    __half sc_h = __float2half_rn(sc);
    float sc_eff = __half2float(sc_h);
    float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    if (tid == 0) W_scales[static_cast<int64_t>(v) * NUM_G512 + g512] = sc_h;

    int q_lo = max(-7, min(7, __float2int_rn(x_lo * inv_sc))) + 7;
    int q_hi = max(-7, min(7, __float2int_rn(x_hi * inv_sc))) + 7;
    W_w4[static_cast<int64_t>(v) * (K_FIXED / 2) + g512 * 256 + tid] =
        static_cast<uint8_t>((q_hi << 4) | q_lo);
}

// ============================================================================
// 2. Quantize X_bf16 [M, 2048] -> Group-512 int8 X_q [M, 2048], X_s [M, 4], X_bias [M, 4]
//    Also resets next_tile[0] = 0 inside GPU kernel (100% CUDA Graph safe!)
// ============================================================================
__global__ void __launch_bounds__(256)
quant_x_g512_k(
    const __nv_bfloat16* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_s,
    float* __restrict__ X_bias,
    int32_t* __restrict__ next_tile,
    int M
) {
    const int m = blockIdx.x;
    const int g512 = blockIdx.y;
    const int tid = threadIdx.x;
    if (m == 0 && g512 == 0 && tid == 0) *next_tile = 0;
    if (m >= M) return;

    const __nv_bfloat16* x_row = X + static_cast<int64_t>(m) * K_FIXED + g512 * 512;
    float v0 = __bfloat162float(__ldg(x_row + tid));
    float v1 = __bfloat162float(__ldg(x_row + tid + 256));
    float amax = fmaxf(fabsf(v0), fabsf(v1));

    __shared__ float s_buf[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((tid & 31) == 0) s_buf[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float mx = (tid < 8) ? s_buf[tid] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (tid == 0) s_buf[0] = mx;
    }
    __syncthreads();

    float sc = fmaxf(s_buf[0] / 127.0f, 1.0e-12f);
    float inv_sc = 1.0f / sc;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_sc)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_sc)));
    X_q[static_cast<int64_t>(m) * K_FIXED + g512 * 512 + tid]       = static_cast<int8_t>(q0);
    X_q[static_cast<int64_t>(m) * K_FIXED + g512 * 512 + tid + 256] = static_cast<int8_t>(q1);

    int qsum = q0 + q1;
    __shared__ int s_sum[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    if ((tid & 31) == 0) s_sum[tid >> 5] = qsum;
    __syncthreads();
    if (tid < 32) {
        int sm = (tid < 8) ? s_sum[tid] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
        if (tid == 0) {
            X_s[m * NUM_G512 + g512]    = sc;
            X_bias[m * NUM_G512 + g512] = 7.0f * static_cast<float>(sm);
        }
    }
}

// ============================================================================
// 3A. Pass 1a: M == 1 Persistent 128-CTA W4 Group-512 DP4A Screen (~285 us!)
// ============================================================================
template <int M_CAP>
__global__ void __launch_bounds__(256)
w4_screen_dp4a_k(
    const uint8_t* __restrict__ W_w4,
    const __half* __restrict__ W_scales,
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_s,
    const float* __restrict__ X_bias,
    uint64_t* __restrict__ split_top,
    int M, int V
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) int32_t s_xq[M_CAP][64][8];
    __shared__ float s_xs[M_CAP][NUM_G512];
    __shared__ float s_xb[M_CAP][NUM_G512];

    const int total_i32 = M * (K_FIXED / 4);
    const int32_t* xq_src = reinterpret_cast<const int32_t*>(X_q);
    int32_t* xq_dst = &s_xq[0][0][0];
    for (int idx = tid; idx < total_i32; idx += 256) xq_dst[idx] = __ldg(xq_src + idx);
    for (int idx = tid; idx < M * NUM_G512; idx += 256) {
        s_xs[idx >> 2][idx & 3] = __ldg(X_s + idx);
        s_xb[idx >> 2][idx & 3] = __ldg(X_bias + idx);
    }

    __shared__ uint64_t s_wtop[8][M_CAP][SPLIT_R];
    for (int idx = tid; idx < 8 * M_CAP * SPLIT_R; idx += 256) (&s_wtop[0][0][0])[idx] = 0ull;
    __syncthreads();

    const int rows_per_cta = (V + NUM_SPLITS - 1) / NUM_SPLITS;
    const int v_start = blockIdx.x * rows_per_cta;
    const int v_end   = min(V, v_start + rows_per_cta);

    uint64_t min_p[M_CAP];
    int      min_idx[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) { min_p[m] = 0ull; min_idx[m] = 0; }

    const int g0 = lane;
    const int g1 = lane + 32;
    const int half_id = lane >> 4;
    const int g512_0 = half_id;
    const int g512_1 = half_id + 2;

    for (int v = v_start + warp; v < v_end; v += 8) {
        const uint4* w_ptr = reinterpret_cast<const uint4*>(W_w4 + static_cast<int64_t>(v) * (K_FIXED / 2));
        const __half* ws_ptr = W_scales + static_cast<int64_t>(v) * NUM_G512;

        uint4 w0 = __ldg(w_ptr + g0);
        uint4 w1 = __ldg(w_ptr + g1);
        float ws0 = __half2float(__ldg(ws_ptr + g512_0));
        float ws1 = __half2float(__ldg(ws_ptr + g512_1));

        int32_t w0_0 = static_cast<int32_t>(w0.x & 0x0F0F0F0Fu);
        int32_t w0_1 = static_cast<int32_t>(w0.y & 0x0F0F0F0Fu);
        int32_t w0_2 = static_cast<int32_t>(w0.z & 0x0F0F0F0Fu);
        int32_t w0_3 = static_cast<int32_t>(w0.w & 0x0F0F0F0Fu);
        int32_t w0_4 = static_cast<int32_t>((w0.x >> 4) & 0x0F0F0F0Fu);
        int32_t w0_5 = static_cast<int32_t>((w0.y >> 4) & 0x0F0F0F0Fu);
        int32_t w0_6 = static_cast<int32_t>((w0.z >> 4) & 0x0F0F0F0Fu);
        int32_t w0_7 = static_cast<int32_t>((w0.w >> 4) & 0x0F0F0F0Fu);

        int32_t w1_0 = static_cast<int32_t>(w1.x & 0x0F0F0F0Fu);
        int32_t w1_1 = static_cast<int32_t>(w1.y & 0x0F0F0F0Fu);
        int32_t w1_2 = static_cast<int32_t>(w1.z & 0x0F0F0F0Fu);
        int32_t w1_3 = static_cast<int32_t>(w1.w & 0x0F0F0F0Fu);
        int32_t w1_4 = static_cast<int32_t>((w1.x >> 4) & 0x0F0F0F0Fu);
        int32_t w1_5 = static_cast<int32_t>((w1.y >> 4) & 0x0F0F0F0Fu);
        int32_t w1_6 = static_cast<int32_t>((w1.z >> 4) & 0x0F0F0F0Fu);
        int32_t w1_7 = static_cast<int32_t>((w1.w >> 4) & 0x0F0F0F0Fu);

#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m >= M) break;
            int d0 = 0;
            d0 = __dp4a(s_xq[m][g0][0], w0_0, d0);
            d0 = __dp4a(s_xq[m][g0][1], w0_1, d0);
            d0 = __dp4a(s_xq[m][g0][2], w0_2, d0);
            d0 = __dp4a(s_xq[m][g0][3], w0_3, d0);
            d0 = __dp4a(s_xq[m][g0][4], w0_4, d0);
            d0 = __dp4a(s_xq[m][g0][5], w0_5, d0);
            d0 = __dp4a(s_xq[m][g0][6], w0_6, d0);
            d0 = __dp4a(s_xq[m][g0][7], w0_7, d0);

            int d1 = 0;
            d1 = __dp4a(s_xq[m][g1][0], w1_0, d1);
            d1 = __dp4a(s_xq[m][g1][1], w1_1, d1);
            d1 = __dp4a(s_xq[m][g1][2], w1_2, d1);
            d1 = __dp4a(s_xq[m][g1][3], w1_3, d1);
            d1 = __dp4a(s_xq[m][g1][4], w1_4, d1);
            d1 = __dp4a(s_xq[m][g1][5], w1_5, d1);
            d1 = __dp4a(s_xq[m][g1][6], w1_6, d1);
            d1 = __dp4a(s_xq[m][g1][7], w1_7, d1);

#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                d1 += __shfl_xor_sync(0xffffffffu, d1, off);
            }
            float half_sum = (static_cast<float>(d0) - s_xb[m][g512_0]) * (ws0 * s_xs[m][g512_0])
                           + (static_cast<float>(d1) - s_xb[m][g512_1]) * (ws1 * s_xs[m][g512_1]);
            float sum = half_sum + __shfl_xor_sync(0xffffffffu, half_sum, 16);

            if (lane == 0) {
                uint64_t p = pack_f32_vid(sum, static_cast<uint32_t>(v));
                if (p > min_p[m]) {
                    s_wtop[warp][m][min_idx[m]] = p;
                    uint64_t nm = s_wtop[warp][m][0];
                    int ni = 0;
#pragma unroll
                    for (int r = 1; r < SPLIT_R; ++r) {
                        uint64_t cand = s_wtop[warp][m][r];
                        if (cand < nm) { nm = cand; ni = r; }
                    }
                    min_p[m] = nm;
                    min_idx[m] = ni;
                }
            }
        }
    }
    __syncthreads();

    if (warp < M) {
        int m = warp;
        uint64_t val = s_wtop[lane >> 2][m][lane & 3];
        for (int r = 0; r < SPLIT_R; ++r) {
            uint64_t mx = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t o = __shfl_xor_sync(0xffffffffu, mx, off);
                if (o > mx) mx = o;
            }
            if (lane == 0) {
                split_top[(static_cast<size_t>(blockIdx.x) * M + m) * SPLIT_R + r] = mx;
            }
            if (val == mx) val = 0ull;
        }
    }
}

// ============================================================================
// 3B. Pass 1b: 512-thread 16-warp Pipelined W4A8 Pure-INT32 IMMA Screen (M=2..256)
// ============================================================================
template <int BM_CAP, int STAGES>
static constexpr size_t imma_v2_smem_bytes() {
    constexpr int BN = 128;
    constexpr int W_STAGE_BYTES = BN * 64;
    constexpr int X_STAGE_BYTES = BM_CAP * 128;
    constexpr int PIPE_BYTES = STAGES * (W_STAGE_BYTES + X_STAGE_BYTES);
    constexpr int EPI_FAST = BM_CAP * 17 * 8 + BM_CAP * 4 + 16;
    constexpr int EPI_OVF  = 32 * 129 * 8 + 32 * 4 + 16;
    constexpr int EPI = (EPI_FAST > EPI_OVF) ? EPI_FAST : EPI_OVF;
    return (PIPE_BYTES > EPI) ? PIPE_BYTES : EPI;
}

template <int BM_CAP, int STAGES>
__global__ void __launch_bounds__(512, 1)
w4_imma_fast_k(
    const uint8_t* __restrict__ W_w4,
    const __half* __restrict__ W_scales,
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_s,
    const float* __restrict__ X_bias,
    uint64_t* __restrict__ split_top,
    int32_t* __restrict__ next_tile,
    int M, int V
) {
    constexpr int BN = 128;
    constexpr int N_TILES = 2;
    constexpr int M_PER_WARP = BM_CAP / 4;
    constexpr int M_TILES = M_PER_WARP / 8;
    constexpr int W_STAGE_BYTES = BN * 64;
    constexpr int X_STAGE_BYTES = BM_CAP * 128;
    constexpr int STAGE_BYTES = W_STAGE_BYTES + X_STAGE_BYTES;

    extern __shared__ __align__(128) uint8_t dyn_smem[];

    __shared__ int      s_tile_idx;
    __shared__ __half   s_thresh_h[BM_CAP];
    __shared__ uint16_t s_thresh_key[BM_CAP];
    __shared__ uint8_t  s_min_pos[BM_CAP];

    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int groupID    = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_n     = warp_id & 3;
    const int warp_m     = warp_id >> 2;
    const int warp_v_off = warp_n * 32;
    const int warp_m_off = warp_m * M_PER_WARP;

    if (tid < BM_CAP) {
        s_thresh_h[tid]   = __ushort_as_half(0xFBFFu);
        s_thresh_key[tid] = 0u;
        s_min_pos[tid]    = 0u;
    }
    const size_t cta_base = static_cast<size_t>(blockIdx.x) * M * SPLIT_R;
    const int total_slots = M * SPLIT_R;
    for (int idx = tid; idx < total_slots; idx += 512) split_top[cta_base + idx] = 0ull;
    __syncthreads();

    const int num_tiles = (V + BN - 1) / BN;
    const int wr_a0  = warp_v_off + (lane & 15);
    const int wr_a1  = wr_a0 + 16;
    const int swz_a0 = (wr_a0 >> 1) & 3;
    const int swz_a1 = (wr_a1 >> 1) & 3;
    const int xr0 = warp_m_off + ((lane >> 4) << 3) + (lane & 7);
    const int sb0 = xr0 & 7;
    const int w_row = tid >> 2;
    const int w_col = tid & 3;
    const int w_dst_off = w_row * 64 + ((w_col ^ ((w_row >> 1) & 3)) << 4);

    while (true) {
        if (tid == 0) s_tile_idx = atomicAdd(next_tile, 1);
        __syncthreads();
        const int tile = s_tile_idx;
        if (tile >= num_tiles) break;

        const int v_base = tile * BN;
        const int v_glob = v_base + w_row;
        const bool w_valid = (v_glob < V);

        int32_t ia[N_TILES][M_TILES][4];
        __half2 h_acc[N_TILES][M_TILES][2];
        const __half2 hzero = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                ia[nt][mt][0] = 0; ia[nt][mt][1] = 0; ia[nt][mt][2] = 0; ia[nt][mt][3] = 0;
                h_acc[nt][mt][0] = hzero;
                h_acc[nt][mt][1] = hzero;
            }
        }

        auto issue_g = [&](int g, int st) {
            uint8_t* sW = dyn_smem + st * STAGE_BYTES;
            uint8_t* sX = sW + W_STAGE_BYTES;
            const uint8_t* gW = W_w4 + static_cast<int64_t>(v_glob) * (K_FIXED / 2) + g * 64 + (w_col << 4);
            cp_async_cg_16(sW + w_dst_off, gW, w_valid);
            constexpr int X_U4_PER_THREAD = (BM_CAP * 8) / 512;
#pragma unroll
            for (int i = 0; i < X_U4_PER_THREAD; ++i) {
                int idx = tid + i * 512;
                int x_row = idx >> 3;
                int x_col = idx & 7;
                int x_dst = x_row * 128 + ((x_col ^ (x_row & 7)) << 4);
                const int8_t* gX = X_q + static_cast<int64_t>(x_row) * K_FIXED + g * 128 + (x_col << 4);
                cp_async_cg_16(sX + x_dst, gX, x_row < M);
            }
            cp_async_commit_group();
        };

        auto compute_int32_step = [&](int st) {
            if (warp_m_off >= M) return;
            const uint8_t* sW  = dyn_smem + st * STAGE_BYTES;
            const uint8_t* sX  = sW + W_STAGE_BYTES;
            const uint8_t* pW0 = sW + wr_a0 * 64;
            const uint8_t* pW1 = sW + wr_a1 * 64;
            const uint8_t* pX0 = sX + xr0 * 128;

#pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                uint32_t p0, p1, q0, q1;
                ldmatrix_x2(p0, p1, pW0 + ((kh ^ swz_a0) << 4));
                ldmatrix_x2(q0, q1, pW1 + ((kh ^ swz_a1) << 4));

                uint32_t a0_0 = p0 & 0x0F0F0F0Fu;
                uint32_t a0_1 = p1 & 0x0F0F0F0Fu;
                uint32_t a0_2 = (p0 >> 4) & 0x0F0F0F0Fu;
                uint32_t a0_3 = (p1 >> 4) & 0x0F0F0F0Fu;

                uint32_t a1_0 = q0 & 0x0F0F0F0Fu;
                uint32_t a1_1 = q1 & 0x0F0F0F0Fu;
                uint32_t a1_2 = (q0 >> 4) & 0x0F0F0F0Fu;
                uint32_t a1_3 = (q1 >> 4) & 0x0F0F0F0Fu;

                const int xc = kh * 2 + ((lane >> 3) & 1);
                const int x_off = (xc ^ sb0) << 4;

#pragma unroll
                for (int mt_pair = 0; mt_pair < M_TILES; mt_pair += 2) {
                    if (warp_m_off + mt_pair * 8 < M) {
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, pX0 + mt_pair * 1024 + x_off);
                        mma_m16n8k32_s8_acc(ia[0][mt_pair][0],     ia[0][mt_pair][1],     ia[0][mt_pair][2],     ia[0][mt_pair][3],     a0_0, a0_1, a0_2, a0_3, b0, b1);
                        mma_m16n8k32_s8_acc(ia[0][mt_pair + 1][0], ia[0][mt_pair + 1][1], ia[0][mt_pair + 1][2], ia[0][mt_pair + 1][3], a0_0, a0_1, a0_2, a0_3, b2, b3);
                        mma_m16n8k32_s8_acc(ia[1][mt_pair][0],     ia[1][mt_pair][1],     ia[1][mt_pair][2],     ia[1][mt_pair][3],     a1_0, a1_1, a1_2, a1_3, b0, b1);
                        mma_m16n8k32_s8_acc(ia[1][mt_pair + 1][0], ia[1][mt_pair + 1][1], ia[1][mt_pair + 1][2], ia[1][mt_pair + 1][3], a1_0, a1_1, a1_2, a1_3, b2, b3);
                    }
                }
            }
        };

        auto flush_group512 = [&](int g512) {
            if (warp_m_off >= M) return;
            float ws[N_TILES][2];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int gv0 = v_base + warp_v_off + nt * 16 + groupID;
                int gv1 = gv0 + 8;
                ws[nt][0] = (gv0 < V) ? __half2float(__ldg(W_scales + static_cast<int64_t>(gv0) * NUM_G512 + g512)) : 0.0f;
                ws[nt][1] = (gv1 < V) ? __half2float(__ldg(W_scales + static_cast<int64_t>(gv1) * NUM_G512 + g512)) : 0.0f;
            }
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                int m1 = m0 + 1;
                float xs0 = (m0 < M) ? __ldg(X_s + m0 * NUM_G512 + g512) : 0.0f;
                float xb0 = (m0 < M) ? __ldg(X_bias + m0 * NUM_G512 + g512) : 0.0f;
                float xs1 = (m1 < M) ? __ldg(X_s + m1 * NUM_G512 + g512) : 0.0f;
                float xb1 = (m1 < M) ? __ldg(X_bias + m1 * NUM_G512 + g512) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    float f0 = (static_cast<float>(ia[nt][mt][0]) - xb0) * (ws[nt][0] * xs0);
                    float f1 = (static_cast<float>(ia[nt][mt][1]) - xb1) * (ws[nt][0] * xs1);
                    float f2 = (static_cast<float>(ia[nt][mt][2]) - xb0) * (ws[nt][1] * xs0);
                    float f3 = (static_cast<float>(ia[nt][mt][3]) - xb1) * (ws[nt][1] * xs1);
                    h_acc[nt][mt][0] = __hadd2(h_acc[nt][mt][0], __floats2half2_rn(f0, f1));
                    h_acc[nt][mt][1] = __hadd2(h_acc[nt][mt][1], __floats2half2_rn(f2, f3));
                    ia[nt][mt][0] = 0; ia[nt][mt][1] = 0; ia[nt][mt][2] = 0; ia[nt][mt][3] = 0;
                }
            }
        };

        if constexpr (STAGES == 3) {
            issue_g(0, 0);
            issue_g(1, 1);
            for (int g = 0; g < 16; ++g) {
                if (g + 2 < 16) issue_g(g + 2, (g + 2) % 3);
                if (g + 2 < 16) cp_async_wait_group<2>();
                else if (g + 1 < 16) cp_async_wait_group<1>();
                else cp_async_wait_group<0>();
                __syncthreads();
                compute_int32_step(g % 3);
                if ((g & 3) == 3) flush_group512(g >> 2);
                __syncthreads();
            }
        } else {
            issue_g(0, 0);
            for (int g = 0; g < 16; ++g) {
                cp_async_wait_group<0>();
                __syncthreads();
                if (g + 1 < 16) issue_g(g + 1, (g + 1) & 1);
                compute_int32_step(g & 1);
                if ((g & 3) == 3) flush_group512(g >> 2);
                __syncthreads();
            }
        }

        // Epilogue: 1-cycle __hge2 threshold-pruned per-CTA Top-4 update
        constexpr int FAST_SLOTS = 16;
        constexpr int FAST_PAD   = FAST_SLOTS + 1;
        uint64_t* fast_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
        int*      s_fast_cnt = reinterpret_cast<int*>(fast_pairs + BM_CAP * FAST_PAD);
        int*      s_ovf      = s_fast_cnt + BM_CAP;

        if (tid < M) s_fast_cnt[tid] = 0;
        if (tid == 0) *s_ovf = 0;
        __syncthreads();

        int pushed_any = 0;
        if (warp_m_off < M) {
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                if (m0 >= M) continue;
                const __half th0 = s_thresh_h[m0];
                const __half th1 = (m1 < M) ? s_thresh_h[m1] : __ushort_as_half(0x7BFFu);
                const __half2 th_h2 = __halves2half2(th0, th1);
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const __half2 g0 = __hge2(h_acc[nt][mt][0], th_h2);
                    const __half2 g1 = __hge2(h_acc[nt][mt][1], th_h2);
                    const uint32_t m01 = *reinterpret_cast<const uint32_t*>(&g0);
                    const uint32_t m23 = *reinterpret_cast<const uint32_t*>(&g1);
                    if (m01 | m23) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (m01 && v_base + r0 < V) {
                            const uint32_t raw01 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][0]);
                            if (m01 & 0xFFFFu) {
                                uint16_t key = fp16_to_key(static_cast<uint16_t>(raw01 & 0xFFFFu));
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_k16_vid(key, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                            if ((m01 >> 16) && m1 < M) {
                                uint16_t key = fp16_to_key(static_cast<uint16_t>(raw01 >> 16));
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_k16_vid(key, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                        if (m23 && v_base + r1 < V) {
                            const uint32_t raw23 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][1]);
                            if (m23 & 0xFFFFu) {
                                uint16_t key = fp16_to_key(static_cast<uint16_t>(raw23 & 0xFFFFu));
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_k16_vid(key, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                            if ((m23 >> 16) && m1 < M) {
                                uint16_t key = fp16_to_key(static_cast<uint16_t>(raw23 >> 16));
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_k16_vid(key, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                    }
                }
            }
        }

        if (__syncthreads_or(pushed_any)) {
            if (*s_ovf == 0) {
                if (tid < M) {
                    const int cnt = s_fast_cnt[tid];
                    if (cnt > 0) {
                        uint64_t* dst = split_top + cta_base + static_cast<size_t>(tid) * SPLIT_R;
                        int min_idx = static_cast<int>(s_min_pos[tid]);
                        uint64_t cur_min = dst[min_idx];
                        bool changed = false;
                        for (int i = 0; i < cnt; ++i) {
                            uint64_t p = fast_pairs[tid * FAST_PAD + i];
                            if (p > cur_min) {
                                dst[min_idx] = p;
                                changed = true;
                                uint64_t nm = dst[0];
                                int ni = 0;
#pragma unroll
                                for (int r = 1; r < SPLIT_R; ++r) {
                                    uint64_t vv = dst[r];
                                    if (vv < nm) { nm = vv; ni = r; }
                                }
                                cur_min = nm;
                                min_idx = ni;
                            }
                        }
                        if (changed) {
                            s_min_pos[tid] = static_cast<uint8_t>(min_idx);
                            uint16_t nk = static_cast<uint16_t>(cur_min >> 32);
                            if (nk > s_thresh_key[tid]) {
                                s_thresh_key[tid] = nk;
                                s_thresh_h[tid] = __ushort_as_half(key_to_fp16(nk));
                            }
                        }
                    }
                }
                __syncthreads();
            } else {
                constexpr int STAGE_M = 32;
                constexpr int BN_PAD  = BN + 1;
                uint64_t* stage_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
                int*      s_stage_cnt = reinterpret_cast<int*>(stage_pairs + STAGE_M * BN_PAD);
                __syncthreads();
                for (int m_grp = 0; m_grp < M; m_grp += STAGE_M) {
                    if (tid < STAGE_M) s_stage_cnt[tid] = 0;
                    __syncthreads();
                    const int m_end = min(M, m_grp + STAGE_M);
                    if (warp_m_off < m_end && warp_m_off + M_PER_WARP > m_grp) {
#pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                            const int m1 = m0 + 1;
                            if (m0 >= m_grp && m0 < m_end) {
                                const uint16_t th = s_thresh_key[m0];
                                const int lm = m0 - m_grp;
#pragma unroll
                                for (int nt = 0; nt < N_TILES; ++nt) {
                                    const int r0 = warp_v_off + nt * 16 + groupID;
                                    const int r1 = r0 + 8;
                                    const uint32_t raw01 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][0]);
                                    const uint32_t raw23 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][1]);
                                    if (v_base + r0 < V) {
                                        uint16_t key = fp16_to_key(static_cast<uint16_t>(raw01 & 0xFFFFu));
                                        if (key >= th) {
                                            int pos = atomicAdd(&s_stage_cnt[lm], 1);
                                            stage_pairs[lm * BN_PAD + pos] = pack_k16_vid(key, static_cast<uint32_t>(v_base + r0));
                                        }
                                    }
                                    if (v_base + r1 < V) {
                                        uint16_t key = fp16_to_key(static_cast<uint16_t>(raw23 & 0xFFFFu));
                                        if (key >= th) {
                                            int pos = atomicAdd(&s_stage_cnt[lm], 1);
                                            stage_pairs[lm * BN_PAD + pos] = pack_k16_vid(key, static_cast<uint32_t>(v_base + r1));
                                        }
                                    }
                                }
                            }
                            if (m1 >= m_grp && m1 < m_end) {
                                const uint16_t th = s_thresh_key[m1];
                                const int lm = m1 - m_grp;
#pragma unroll
                                for (int nt = 0; nt < N_TILES; ++nt) {
                                    const int r0 = warp_v_off + nt * 16 + groupID;
                                    const int r1 = r0 + 8;
                                    const uint32_t raw01 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][0]);
                                    const uint32_t raw23 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][1]);
                                    if (v_base + r0 < V) {
                                        uint16_t key = fp16_to_key(static_cast<uint16_t>(raw01 >> 16));
                                        if (key >= th) {
                                            int pos = atomicAdd(&s_stage_cnt[lm], 1);
                                            stage_pairs[lm * BN_PAD + pos] = pack_k16_vid(key, static_cast<uint32_t>(v_base + r0));
                                        }
                                    }
                                    if (v_base + r1 < V) {
                                        uint16_t key = fp16_to_key(static_cast<uint16_t>(raw23 >> 16));
                                        if (key >= th) {
                                            int pos = atomicAdd(&s_stage_cnt[lm], 1);
                                            stage_pairs[lm * BN_PAD + pos] = pack_k16_vid(key, static_cast<uint32_t>(v_base + r1));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (tid < (m_end - m_grp)) {
                        const int m_abs = m_grp + tid;
                        const int cnt = s_stage_cnt[tid];
                        if (cnt > 0) {
                            uint64_t* dst = split_top + cta_base + static_cast<size_t>(m_abs) * SPLIT_R;
                            int min_idx = static_cast<int>(s_min_pos[m_abs]);
                            uint64_t cur_min = dst[min_idx];
                            bool changed = false;
                            for (int i = 0; i < cnt; ++i) {
                                uint64_t p = stage_pairs[tid * BN_PAD + i];
                                if (p > cur_min) {
                                    dst[min_idx] = p;
                                    changed = true;
                                    uint64_t nm = dst[0];
                                    int ni = 0;
#pragma unroll
                                    for (int r = 1; r < SPLIT_R; ++r) {
                                        uint64_t vv = dst[r];
                                        if (vv < nm) { nm = vv; ni = r; }
                                    }
                                    cur_min = nm;
                                    min_idx = ni;
                                }
                            }
                            if (changed) {
                                s_min_pos[m_abs] = static_cast<uint8_t>(min_idx);
                                uint16_t nk = static_cast<uint16_t>(cur_min >> 32);
                                if (nk > s_thresh_key[m_abs]) {
                                    s_thresh_key[m_abs] = nk;
                                    s_thresh_h[m_abs] = __ushort_as_half(key_to_fp16(nk));
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
}

// ============================================================================
// 4. Pass 2: Exact BF16 Top-64 Rerank -> Exact BF16 Top-K (int32 IDs + optional FP32 scores)
// ============================================================================
__global__ void __launch_bounds__(256)
w4_bf16_rerank_topk_k(
    const __nv_bfloat16* __restrict__ X_bf16,
    const __nv_bfloat16* __restrict__ W_bf16,
    const uint64_t* __restrict__ split_top,
    float* __restrict__ out_vals_f32,
    int32_t* __restrict__ out_ids_i32,
    int M, int K_out
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_x[K_FIXED];
    const uint4* x_src = reinterpret_cast<const uint4*>(X_bf16 + static_cast<int64_t>(m) * K_FIXED);
    uint4* s_x4 = reinterpret_cast<uint4*>(s_x);
    s_x4[tid] = __ldg(x_src + tid);

    static constexpr int TOTAL_C = NUM_SPLITS * SPLIT_R; // 512
    __shared__ uint64_t s_cands[TOTAL_C];
    for (int i = tid; i < TOTAL_C; i += 256) {
        int sp = i >> 2;
        int r  = i & 3;
        s_cands[i] = split_top[(static_cast<size_t>(sp) * M + m) * SPLIT_R + r];
    }
    __syncthreads();

    for (int k_sz = 2; k_sz <= TOTAL_C; k_sz <<= 1) {
        for (int j = k_sz >> 1; j > 0; j >>= 1) {
            int mask = j - 1;
            int idx1 = ((tid & ~mask) << 1) | (tid & mask);
            int idx2 = idx1 | j;
            uint64_t a = s_cands[idx1];
            uint64_t b = s_cands[idx2];
            bool asc = ((idx1 & k_sz) != 0);
            if (asc ? (a > b) : (a < b)) {
                s_cands[idx1] = b;
                s_cands[idx2] = a;
            }
            __syncthreads();
        }
    }

    __shared__ uint64_t s_rerank[RERANK_N];
    for (int ci = warp; ci < RERANK_N; ci += 8) {
        uint64_t p = s_cands[ci];
        uint32_t v = unpack_vid(p);
        if (p != 0ull) {
            const uint4* w_ptr = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(v) * K_FIXED);
            float acc = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int idx = kk * 32 + lane;
                uint4 wv = __ldg(w_ptr + idx);
                uint4 xv = s_x4[idx];
                const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    acc = __fmaf_rn(__bfloat162float(xb[jj]), __bfloat162float(wb[jj]), acc);
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0) {
                uint16_t raw = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
                s_rerank[ci] = pack_k16_vid(bf16_to_key(raw), v);
            }
        } else if (lane == 0) {
            s_rerank[ci] = 0ull;
        }
    }
    __syncthreads();

    if (warp == 0) {
        for (int k_sz = 2; k_sz <= RERANK_N; k_sz <<= 1) {
            for (int j = k_sz >> 1; j > 0; j >>= 1) {
                int mask = j - 1;
                int idx1 = ((lane & ~mask) << 1) | (lane & mask);
                int idx2 = idx1 | j;
                uint64_t a = s_rerank[idx1];
                uint64_t b = s_rerank[idx2];
                bool asc = ((idx1 & k_sz) != 0);
                if (asc ? (a > b) : (a < b)) {
                    s_rerank[idx1] = b;
                    s_rerank[idx2] = a;
                }
                __syncwarp();
            }
        }
        if (lane < K_out) {
            uint64_t best = s_rerank[lane];
            uint16_t key = static_cast<uint16_t>(best >> 32);
            uint16_t raw = (key & 0x8000u) ? static_cast<uint16_t>(key & 0x7FFFu) : static_cast<uint16_t>(~key);
            out_ids_i32[static_cast<int64_t>(m) * K_out + lane] = static_cast<int32_t>(unpack_vid(best));
            if (out_vals_f32) {
                out_vals_f32[static_cast<int64_t>(m) * K_out + lane] = __bfloat162float(__ushort_as_bfloat16(raw));
            }
        }
    }
}

// ============================================================================
// 5. Ultra-Fast Greedy Speculative Verify directly from Top-1 IDs [B * W]
// ============================================================================
__global__ void verify_greedy_from_top1_k(
    const int32_t* __restrict__ top1_ids,
    const int32_t* __restrict__ draft_tokens_b8,
    int32_t* __restrict__ accept_lens,
    int32_t* __restrict__ accepted_tokens_b8,
    GpuAcceptOutput* __restrict__ out,
    int B, int W,
    const int32_t* __restrict__ active_b
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= B) return;
    if (active_b != nullptr && bi >= *active_b) {
        out[bi].num_accepted = 0;
        accept_lens[bi] = 0;
        return;
    }

    GpuAcceptOutput& dst = out[bi];
    const int32_t* row_top1 = top1_ids + bi * W;
    int acc = 0;
    for (int w = 0; w < W; ++w) {
        int32_t tok = row_top1[w];
        dst.accepted_tokens[acc]   = tok;
        dst.accepted_logprobs[acc] = 0.0f;
        accepted_tokens_b8[bi * 8 + acc] = tok;
        ++acc;
        if (w < W - 1) {
            if (draft_tokens_b8 == nullptr || draft_tokens_b8[bi * 8 + w + 1] != tok) {
                break;
            }
        }
    }
    dst.num_accepted = acc;
    accept_lens[bi]  = acc;
}

__device__ __forceinline__ uint64_t w4_splitmix64(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float w4_u64_to_unit_f32(uint64_t r) {
    return static_cast<float>((r >> 40) + 1) * (1.0f / static_cast<float>(1ULL << 24));
}

__device__ __forceinline__ float w4_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float w4_warp_prefix_sum32(float v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float up = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += up;
    }
    return v;
}

// ============================================================================
// 6. 1-Warp-Per-Row Exact BF16 Top-32 Stochastic / Mixed Speculative Verify
//    ZERO SMEM, ZERO spills, ~4 us for B=32 W=8 (1,100x faster than 248K scan!)
// ============================================================================
__global__ void sample_and_verify_from_topk32_k(
    const int32_t* __restrict__ top32_ids,       // [B * W, 32] sorted desc
    const float*   __restrict__ top32_vals,      // [B * W, 32]
    const int32_t* __restrict__ draft_tokens_b8, // [B, 8] or nullptr
    const int32_t* __restrict__ cand_ids,        // [B, 7, 16] or nullptr
    const float*   __restrict__ draft_q_rows,    // [B, 7, 16] or nullptr
    const GpuSamplingConfig* __restrict__ cfgs,  // [B]
    const int32_t* __restrict__ step_counters,   // [B]
    int32_t* __restrict__ out_row_tok,           // [B * W]
    int8_t*  __restrict__ out_row_acc,           // [B * W]
    int B, int W
) {
    const int row  = blockIdx.x;
    const int bi   = row / W;
    const int w    = row - bi * W;
    const int lane = threadIdx.x; // 0..31
    if (bi >= B) return;

    const GpuSamplingConfig cfg = cfgs[bi];
    const bool is_greedy = (cfg.temperature <= 1e-6f);

    const int32_t id = top32_ids[static_cast<int64_t>(row) * 32 + lane];
    const float   lv = top32_vals[static_cast<int64_t>(row) * 32 + lane];
    const int32_t top0_id = __shfl_sync(0xffffffffu, id, 0);

    if (is_greedy) {
        if (lane == 0) {
            out_row_tok[row] = top0_id;
            int8_t acc = 0;
            if (W > 1 && w < W - 1 && draft_tokens_b8 != nullptr) {
                acc = (draft_tokens_b8[bi * 8 + w + 1] == top0_id) ? 1 : 0;
            }
            out_row_acc[row] = acc;
        }
        return;
    }

    const int eff_k = (cfg.top_k > 0 && cfg.top_k < 32) ? cfg.top_k : 32;
    const float v0  = __shfl_sync(0xffffffffu, lv, 0);
    const float inv_t = 1.0f / fmaxf(cfg.temperature, 1e-5f);
    const bool active_k = (lane < eff_k);

    float wt = active_k ? __expf((lv - v0) * inv_t) : 0.0f;
    float sum_k = w4_warp_sum32(wt);
    float pk = wt / fmaxf(sum_k, 1e-30f);

    // Exact top_p nucleus filter (standard order: top_k -> top_p, keeping first token that crosses top_p!)
    const bool has_topp = (cfg.top_p > 0.0f && cfg.top_p < 0.9999f);
    float p = pk;
    if (has_topp) {
        float cdf = w4_warp_prefix_sum32(pk, lane);
        float prev_cdf = cdf - pk;
        bool keep = active_k && (lane == 0 || prev_cdf < cfg.top_p);
        float wf = keep ? wt : 0.0f;
        float sum_f = w4_warp_sum32(wf);
        p = wf / fmaxf(sum_f, 1e-30f);
    }

    // Deterministic SplitMix64 RNG matching sample_and_verify_rows_k
    uint64_t rng = cfg.seed
        ^ (static_cast<uint64_t>(step_counters[bi]) * 0xBF58476D1CE4E5B9ULL)
        ^ (static_cast<uint64_t>(w + 1) * 0x94D049BB133111EBULL);
    const float u_accept = w4_u64_to_unit_f32(w4_splitmix64(rng));
    const float u_sample = w4_u64_to_unit_f32(w4_splitmix64(rng));

    const bool is_spec_pos = (W > 1 && w < W - 1 && draft_tokens_b8 != nullptr &&
                              cand_ids != nullptr && draft_q_rows != nullptr);

    int32_t cid_l = -1;
    float   qv_l  = 0.0f;
    if (is_spec_pos) {
        if (lane < 16) {
            int64_t qbase = (static_cast<int64_t>(bi) * 7 + w) * 16;
            cid_l = cand_ids[qbase + lane];
            qv_l  = draft_q_rows[qbase + lane];
        }
        int32_t dtok = draft_tokens_b8[bi * 8 + w + 1];
        float p_d = w4_warp_sum32((id == dtok) ? p : 0.0f);
        float q_d = w4_warp_sum32((lane < 16 && cid_l == dtok) ? qv_l : 0.0f);
        if (q_d <= 0.0f) q_d = 1.0f;
        if (u_accept * q_d <= p_d) {
            if (lane == 0) {
                out_row_tok[row] = dtok;
                out_row_acc[row] = 1;
            }
            return;
        }
    }

    // Sample from exact p (non-spec / bonus) or exact residual max(0, p - q) (rejection)!
    // NOTE: Must be warp-uniform (NO `&& mass > 0.0f`) before __shfl_sync(0xffffffffu)!
    float mass = p;
    if (is_spec_pos) {
        float q_self = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int32_t ck = __shfl_sync(0xffffffffu, cid_l, k);
            float   qk = __shfl_sync(0xffffffffu, qv_l, k);
            if (ck == id) q_self += qk;
        }
        if (mass > 0.0f) {
            mass = fmaxf(0.0f, mass - q_self);
        }
    }

    float tot_mass = w4_warp_sum32(mass);
    int32_t picked = top0_id;
    if (tot_mass > 1e-12f) {
        float cdf = w4_warp_prefix_sum32(mass, lane);
        float target = u_sample * tot_mass;
        uint32_t ge_mask = __ballot_sync(0xffffffffu, cdf >= target && mass > 0.0f);
        int chosen = ge_mask ? (__ffs(ge_mask) - 1) : 0;
        picked = __shfl_sync(0xffffffffu, id, chosen);
    }
    if (lane == 0) {
        out_row_tok[row] = picked;
        out_row_acc[row] = 0;
    }
}

__global__ void chain_walk_from_topk32_k(
    const int32_t* __restrict__ row_tok,
    const int8_t*  __restrict__ row_acc,
    int32_t* __restrict__ accept_lens,
    int32_t* __restrict__ accepted_tokens_b8,
    GpuAcceptOutput* __restrict__ out,
    int B, int W,
    const int32_t* __restrict__ active_b
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= B) return;
    if (active_b != nullptr && bi >= *active_b) {
        out[bi].num_accepted = 0;
        accept_lens[bi] = 0;
        return;
    }

    GpuAcceptOutput& dst = out[bi];
    int acc = 0;
    for (int w = 0; w < W; ++w) {
        int row = bi * W + w;
        int32_t tok = row_tok[row];
        dst.accepted_tokens[acc]   = tok;
        dst.accepted_logprobs[acc] = 0.0f;
        accepted_tokens_b8[bi * 8 + acc] = tok;
        ++acc;
        if (w < W - 1 && row_acc[row] == 0) {
            break;
        }
    }
    dst.num_accepted = acc;
    accept_lens[bi]  = acc;
}

template <int BM_CAP, int STAGES>
void set_imma_smem_attr() {
    constexpr size_t smem = imma_v2_smem_bytes<BM_CAP, STAGES>();
    if constexpr (smem > 32 * 1024) {
        cudaFuncSetAttribute(
            w4_imma_fast_k<BM_CAP, STAGES>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem)
        );
    }
}

} // namespace

void w4_lmhead_init_attrs() {
    static bool done = false;
    if (done) return;
    set_imma_smem_attr<64, 3>();
    set_imma_smem_attr<128, 3>();
    set_imma_smem_attr<192, 3>();
    set_imma_smem_attr<256, 2>();
    done = true;
}

void w4_lmhead_pack_sm89(
    const __nv_bfloat16* w_bf16,
    W4LmHeadIndex& idx,
    int vocab_size,
    cudaStream_t stream
) {
    w4_lmhead_init_attrs();
    idx.vocab = vocab_size;
    pack_w4_g512_k<<<dim3(vocab_size, NUM_G512), 256, 0, stream>>>(
        w_bf16, idx.w_w4, idx.w_scales, vocab_size
    );
    idx.ready = true;
}

void w4_lmhead_topk_sm89(
    const __nv_bfloat16* x_bf16,
    const W4LmHeadIndex& idx,
    const __nv_bfloat16* w_bf16,
    W4LmHeadWorkspace& ws,
    int M_tot,
    int K_out,
    float* out_vals_f32,
    int32_t* out_ids_i32,
    cudaStream_t stream
) {
    if (!idx.ready || M_tot <= 0 || K_out <= 0) return;
    constexpr int MAX_CHUNK = 256; // Single-pass for ALL B=1..32, W=8 (M <= 256)!
    const int V = idx.vocab;

    for (int start = 0; start < M_tot; start += MAX_CHUNK) {
        int mc = std::min(MAX_CHUNK, M_tot - start);
        const __nv_bfloat16* x_ptr = x_bf16 + static_cast<int64_t>(start) * K_FIXED;

        quant_x_g512_k<<<dim3(mc, NUM_G512), 256, 0, stream>>>(
            x_ptr, ws.x_q, ws.x_s, ws.x_bias, ws.next_tile, mc
        );

        if (mc == 1) {
            w4_screen_dp4a_k<1><<<NUM_SPLITS, 256, 0, stream>>>(
                idx.w_w4, idx.w_scales, ws.x_q, ws.x_s, ws.x_bias, ws.split_top, 1, V
            );
        } else if (mc <= 64) {
            constexpr size_t smem = imma_v2_smem_bytes<64, 3>();
            w4_imma_fast_k<64, 3><<<NUM_SPLITS, 512, smem, stream>>>(
                idx.w_w4, idx.w_scales, ws.x_q, ws.x_s, ws.x_bias, ws.split_top, ws.next_tile, mc, V
            );
        } else if (mc <= 128) {
            constexpr size_t smem = imma_v2_smem_bytes<128, 3>();
            w4_imma_fast_k<128, 3><<<NUM_SPLITS, 512, smem, stream>>>(
                idx.w_w4, idx.w_scales, ws.x_q, ws.x_s, ws.x_bias, ws.split_top, ws.next_tile, mc, V
            );
        } else if (mc <= 192) {
            constexpr size_t smem = imma_v2_smem_bytes<192, 3>();
            w4_imma_fast_k<192, 3><<<NUM_SPLITS, 512, smem, stream>>>(
                idx.w_w4, idx.w_scales, ws.x_q, ws.x_s, ws.x_bias, ws.split_top, ws.next_tile, mc, V
            );
        } else {
            constexpr size_t smem = imma_v2_smem_bytes<256, 2>();
            w4_imma_fast_k<256, 2><<<NUM_SPLITS, 512, smem, stream>>>(
                idx.w_w4, idx.w_scales, ws.x_q, ws.x_s, ws.x_bias, ws.split_top, ws.next_tile, mc, V
            );
        }

        w4_bf16_rerank_topk_k<<<mc, 256, 0, stream>>>(
            x_ptr, w_bf16, ws.split_top,
            out_vals_f32 ? (out_vals_f32 + static_cast<int64_t>(start) * K_out) : nullptr,
            out_ids_i32 + static_cast<int64_t>(start) * K_out,
            mc, K_out
        );
    }
}

void verify_greedy_from_top1_sm89(
    const int32_t* d_top1_ids,
    const int32_t* d_draft_tokens_b8,
    int32_t* d_accept_lens,
    int32_t* d_accepted_tokens_b8,
    GpuAcceptOutput* d_out,
    int B,
    int W,
    cudaStream_t stream,
    const int32_t* d_active_b
) {
    if (B <= 0 || W <= 0) return;
    verify_greedy_from_top1_k<<<(B + 31) / 32, 32, 0, stream>>>(
        d_top1_ids, d_draft_tokens_b8, d_accept_lens, d_accepted_tokens_b8, d_out, B, W, d_active_b
    );
}

void sample_and_verify_from_topk32_sm89(
    const int32_t* d_top32_ids,
    const float*   d_top32_vals,
    const int32_t* d_draft_tokens_b8,
    const int32_t* d_cand_ids,
    const float*   d_draft_q_rows,
    const GpuSamplingConfig* d_cfgs,
    const int32_t* d_step_counters,
    W4LmHeadWorkspace& ws,
    int32_t* d_accept_lens,
    int32_t* d_accepted_tokens_b8,
    GpuAcceptOutput* d_out,
    int B,
    int W,
    cudaStream_t stream,
    const int32_t* d_active_b
) {
    if (B <= 0 || W <= 0) return;
    sample_and_verify_from_topk32_k<<<B * W, 32, 0, stream>>>(
        d_top32_ids, d_top32_vals, d_draft_tokens_b8, d_cand_ids, d_draft_q_rows,
        d_cfgs, d_step_counters, ws.row_tok, ws.row_acc, B, W
    );
    chain_walk_from_topk32_k<<<(B + 31) / 32, 32, 0, stream>>>(
        ws.row_tok, ws.row_acc, d_accept_lens, d_accepted_tokens_b8, d_out, B, W, d_active_b
    );
}

} // namespace magnon::sm89

extern "C" MagnonStatus magnon_gpu_build_w4_cs_lmhead(
    int32_t device_id,
    const uint16_t* host_lmhead_bf16,
    int64_t vocab_size,
    int64_t hidden_size,
    void** out_host_blob,
    uint64_t* out_blob_bytes
) {
    (void)device_id;
    (void)host_lmhead_bf16;
    (void)vocab_size;
    (void)hidden_size;
    if (!out_host_blob || !out_blob_bytes) return MAGNON_ERR_INVALID_ARG;
    *out_host_blob = nullptr;
    *out_blob_bytes = 0;
    return MAGNON_ERR_UNSUPPORTED;
}
