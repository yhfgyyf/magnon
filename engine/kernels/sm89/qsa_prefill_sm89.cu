// Magnon SM89 High-Throughput QSA Sparse Prefill Turbo:
//   1. FP8 Tensor-Core MQA Indexer (mma.m16n8k32.f32.e4m3.e4m3.f32) + Deterministic 2-Pass SMEM Radix Top-512
//   2. V24/V26 FWHT-INT8 QK + Zero-Transpose FP8 PV QSA Prefill (BQ=8, 1-Barrier, 2-Pair Warp Stealing, Zero Spill!)
// Pure CUDA/PTX, Zero PyTorch, Zero Spill (LDL=0, STL=0)!

#include "magnon/kernels/qsa_prefill_sm89.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace magnon::sm89 {
namespace {

constexpr float LOG2E = 1.44269504088896340736f;
constexpr int   PF2_MAX_SH_8  = QsaPrefillWorkspace::PF2_MAX_SH_8;
constexpr int   PF2_MAX_SUB_8 = QsaPrefillWorkspace::PF2_MAX_SUB_8;

__device__ __forceinline__ int32_t page_to_phys(const int32_t* __restrict__ pt_row, int32_t logical_blk) {
    return pt_row ? __ldg(pt_row + logical_blk) : logical_blk;
}

__device__ __forceinline__ int32_t pos_to_phys(const int32_t* __restrict__ pt_row, int32_t logical_pos) {
    return (page_to_phys(pt_row, logical_pos >> 2) << 2) | (logical_pos & 3);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int swizzle128(int row, int col16) {
    return row * 128 + ((row & 7) ^ col16) * 16;
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void pf2_cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t u) {
    __nv_fp8_e4m3 v;
    *reinterpret_cast<uint8_t*>(&v) = u;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 p0(make_float2(a, b));
    __nv_fp8x2_e4m3 p1(make_float2(c, d));
    uint32_t lo = *reinterpret_cast<const uint16_t*>(&p0);
    uint32_t hi = *reinterpret_cast<const uint16_t*>(&p1);
    return lo | (hi << 16);
}

__device__ __forceinline__ uint16_t nonneg_f32_to_u16_key(float v) {
    // v >= 0.0f finite -> IEEE-754 bit pattern has sign=0, preserving order in top 16 bits.
    // Set bit 15 so valid keys live in [0x8000, 0xFFFF], strictly above masked 0x0000.
    return static_cast<uint16_t>((__float_as_uint(v) >> 16) | 0x8000u);
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t nib) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return LUT[nib & 0xF];
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// ============================================================================
// PART 1: SM89 FP8 Tensor-Core MQA Indexer + Deterministic 2-Pass Radix Top-512
// ============================================================================

// Quantize idx_q_ready [T, 4, 128] BF16 -> idx_q_fp8 [T, 4, 128] E4M3 with 1 shared amax per query t.
// Grid: T, Block: 128 threads (4 elements per thread -> 512 elements per query).
__global__ void __launch_bounds__(128, 6)
idx_quant_q_fp8_k(
    const __nv_bfloat16* __restrict__ idx_q_ready,
    uint8_t* __restrict__ idx_q_fp8,
    int T
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    const __nv_bfloat16* src = idx_q_ready + static_cast<int64_t>(t) * 512 + tid * 4;
    uint2 raw = *reinterpret_cast<const uint2*>(src);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(bp[0]);
    float2 f1 = __bfloat1622float2(bp[1]);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    __shared__ float s_wmax[4];
    if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
    __syncthreads();

    float q_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    float inv_sc = (q_amax > 0.0f) ? (448.0f / fmaxf(q_amax, 1e-12f)) : 0.0f;

    uint32_t packed = f32x4_to_e4m3x4(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
    *reinterpret_cast<uint32_t*>(idx_q_fp8 + static_cast<int64_t>(t) * 512 + tid * 4) = packed;
}

// Direct gather paged comp_k_fp8[phys(b), 128] E4M3 + comp_k_s[phys(b)] -> contiguous idx_k_fp8/idx_k_s.
// 2x less HBM read and zero online FP8 quantization!
// Grid: (num_blks + 15) / 16, Block: 128 threads (16 blocks/CTA, 8 threads/block x 16B = 128B uint4 copy).
__global__ void __launch_bounds__(128, 6)
idx_gather_k_fp8_direct_k(
    const uint8_t* __restrict__ comp_k_fp8,
    const float*   __restrict__ comp_k_s,
    const int32_t* __restrict__ page_table_row,
    uint8_t* __restrict__ idx_k_fp8,
    float*   __restrict__ idx_k_s,
    int num_blks
) {
    const int sub  = threadIdx.x >> 3; // 0..15 blocks per CTA
    const int lane = threadIdx.x & 7;  // 0..7 -> 16B each = 128B
    const int b    = blockIdx.x * 16 + sub;
    if (b >= num_blks) return;

    const int phys_b = page_to_phys(page_table_row, b);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(comp_k_fp8 + static_cast<int64_t>(phys_b) * 128) + lane);
    reinterpret_cast<uint4*>(idx_k_fp8 + static_cast<int64_t>(b) * 128)[lane] = v;
    if (lane == 0) idx_k_s[b] = __ldg(comp_k_s + phys_b);
}

// Gather paged comp_k_cache[phys(b), 128] BF16 -> contiguous idx_k_fp8[b, 128] E4M3 + idx_k_s[b] f32.
// Grid: (num_blks + 3) / 4, Block: 128 threads (4 warps, 1 warp = 1 block of 128 dims!).
__global__ void __launch_bounds__(128, 6)
idx_gather_quant_k_fp8_k(
    const __nv_bfloat16* __restrict__ comp_k_cache,
    const int32_t* __restrict__ page_table_row,
    uint8_t* __restrict__ idx_k_fp8,
    float* __restrict__ idx_k_s,
    int num_blks
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.x * 4 + wid;
    if (b >= num_blks) return;

    const int phys_b = page_to_phys(page_table_row, b);
    const __nv_bfloat16* src = comp_k_cache + static_cast<int64_t>(phys_b) * 128 + lane * 4;
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(src));
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(bp[0]);
    float2 f1 = __bfloat1622float2(bp[1]);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    float k_sc   = (amax > 0.0f) ? fmaxf(amax * (1.0f / 448.0f), 1e-12f) : 0.0f;
    float inv_sc = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
    uint32_t packed = f32x4_to_e4m3x4(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
    *reinterpret_cast<uint32_t*>(idx_k_fp8 + static_cast<int64_t>(b) * 128 + lane * 4) = packed;
    if (lane == 0) idx_k_s[b] = k_sc;
}

union IndexerPrefillSmem {
    uint8_t Q[128 * 128]; // 16 KB
    struct {
        uint8_t K[2][64 * 128]; // 16 KB
        float   Ks[2][64];      // 512 B
    } kv;
};

// SM89 FP8-MMA (m16n8k32, 660 TF) MQA Indexer Score Kernel -> 16-bit order-preserving BF16 keys!
// Grid: ((chunk_q + 31) / 32, key_splits), Block: 256 threads (8 warps), 16.5 KB SMEM (4-6 CTAs/SM).
__global__ void __launch_bounds__(256, 4)
idx_mqa_score_fp8_u16_k(
    const uint8_t* __restrict__ Q,       // [chunk_q, 4, 128] e4m3
    const uint8_t* __restrict__ K,       // [keys, 128] e4m3
    const float*   __restrict__ K_s,     // [keys] f32
    uint16_t*      __restrict__ Logits,  // [chunk_q, out_cols] u16 (out_cols multiple of 8)
    int chunk_q, int keys, int out_cols,
    int past_plus_qstart,
    int key_splits
) {
    __shared__ __align__(128) IndexerPrefillSmem smem;
    __shared__ int32_t s_ends[32];
    __shared__ int32_t s_cta_max;

    const int q0       = blockIdx.x * 32;
    const int split_id = blockIdx.y;
    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane_id  = tid & 31;

    if (tid < 32) {
        int r = q0 + tid;
        int en = (r < chunk_q) ? ((past_plus_qstart + r + 1) >> 2) : 0;
        if (en > keys) en = keys;
        s_ends[tid] = en;
        int mx = (r < chunk_q && en > 512) ? en : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (tid == 0) s_cta_max = mx;
    }

    // Load Q[q0..q0+31, 4, 128] -> smem.Q (128 rows x 128B = 1024 x 16B = 4 per thread)
    const int lr_base = tid >> 3; // 0..31
    const int lc16    = tid & 7;  // 0..7
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int row_qh = lr_base + step * 32;
        int r      = q0 + (row_qh >> 2);
        int h      = row_qh & 3;
        bool vq    = (r < chunk_q);
        const uint8_t* src = vq ? (Q + (static_cast<int64_t>(r) * 4 + h) * 128 + lc16 * 16) : Q;
        cp_async16_cg(&smem.Q[swizzle128(row_qh, lc16)], src, vq);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
    __syncthreads();

    const int emax = s_cta_max;
    if (emax <= 512) return; // All queries in this CTA have <= 512 blocks (trivial fast path in radix select!)

    const int act_tiles = (emax + 63) >> 6;
    const int tiles_per_split = (act_tiles + key_splits - 1) / key_splits;
    const int t_begin = split_id * tiles_per_split;
    const int t_end   = min(act_tiles, t_begin + tiles_per_split);
    if (t_begin >= t_end) return;

    // Load each warp's 16x128 Q tile permanently into registers (16 regs/thread)
    const int a_ld_row   = lane_id & 15;
    const int a_ld_col16 = lane_id >> 4;
    uint32_t q_frag[4][4];
#pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
        int arow = warp_id * 16 + a_ld_row;
        uint32_t addr = smem_u32(&smem.Q[swizzle128(arow, k32 * 2 + a_ld_col16)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(q_frag[k32][0]), "=r"(q_frag[k32][1]),
                       "=r"(q_frag[k32][2]), "=r"(q_frag[k32][3])
                     : "r"(addr));
    }
    __syncthreads(); // Done reading smem.Q; reuse smem for kv.K[2][64*128] + kv.Ks[2][64]

    const int b_ld_row     = lane_id & 7;
    const int b_ld_col16   = (lane_id >> 3) & 1;
    const int group_id     = lane_id >> 2; // 0..7
    const int tid_in_group = lane_id & 3;  // 0..3

    const int r_even  = q0 + warp_id * 4 + (group_id >> 2);
    const int r_odd   = r_even + 2;
    const int en_even = (r_even < chunk_q) ? s_ends[warp_id * 4 + (group_id >> 2)] : 0;
    const int en_odd  = (r_odd  < chunk_q) ? s_ends[warp_id * 4 + (group_id >> 2) + 2] : 0;

    auto issue_k = [&](int tile_idx, int stage) {
        int k0 = tile_idx * 64;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            int kr = lr_base + step * 32;
            int gk = k0 + kr;
            bool vk = (gk < keys);
            const uint8_t* src = vk ? (K + static_cast<int64_t>(gk) * 128 + lc16 * 16) : K;
            cp_async16_cg(&smem.kv.K[stage][swizzle128(kr, lc16)], src, vk);
        }
        if (tid < 64) {
            int gk = k0 + tid;
            smem.kv.Ks[stage][tid] = (gk < keys) ? __ldg(K_s + gk) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int n_act = t_end - t_begin;
    issue_k(t_begin, 0);

#pragma unroll 1
    for (int i = 0; i < n_act; ++i) {
        int cur = i & 1;
        int nxt = cur ^ 1;
        if (i + 1 < n_act) issue_k(t_begin + i + 1, nxt);
        if (i + 1 < n_act) asm volatile("cp.async.wait_group 1;\n");
        else               asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        int k0 = (t_begin + i) * 64;

#pragma unroll
        for (int in = 0; in < 8; ++in) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                uint32_t b0, b1;
                int brow = in * 8 + b_ld_row;
                uint32_t baddr = smem_u32(&smem.kv.K[cur][swizzle128(brow, k32 * 2 + b_ld_col16)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(baddr));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(q_frag[k32][0]), "r"(q_frag[k32][1]),
                      "r"(q_frag[k32][2]), "r"(q_frag[k32][3]),
                      "r"(b0), "r"(b1)
                );
            }
            d0 = fmaxf(d0, 0.f); d1 = fmaxf(d1, 0.f);
            d2 = fmaxf(d2, 0.f); d3 = fmaxf(d3, 0.f);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 4);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 4);
            d2 += __shfl_xor_sync(0xffffffffu, d2, 4);
            d3 += __shfl_xor_sync(0xffffffffu, d3, 4);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 8);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 8);
            d2 += __shfl_xor_sync(0xffffffffu, d2, 8);
            d3 += __shfl_xor_sync(0xffffffffu, d3, 8);

            if ((group_id & 3) == 0) {
                int local_k0 = in * 8 + tid_in_group * 2;
                int gk0 = k0 + local_k0;
                int gk1 = gk0 + 1;
                if (gk0 < out_cols) {
                    float ks0 = smem.kv.Ks[cur][local_k0];
                    float ks1 = smem.kv.Ks[cur][local_k0 + 1];
                    if (r_even < chunk_q && en_even > 512) {
                        uint16_t u0 = (gk0 < en_even) ? nonneg_f32_to_u16_key(d0 * ks0) : 0u;
                        uint16_t u1 = (gk1 < en_even) ? nonneg_f32_to_u16_key(d1 * ks1) : 0u;
                        *reinterpret_cast<uint32_t*>(Logits + static_cast<int64_t>(r_even) * out_cols + gk0) =
                            static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
                    }
                    if (r_odd < chunk_q && en_odd > 512) {
                        uint16_t u2 = (gk0 < en_odd) ? nonneg_f32_to_u16_key(d2 * ks0) : 0u;
                        uint16_t u3 = (gk1 < en_odd) ? nonneg_f32_to_u16_key(d3 * ks1) : 0u;
                        *reinterpret_cast<uint32_t*>(Logits + static_cast<int64_t>(r_odd) * out_cols + gk0) =
                            static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Deterministic 2-Pass 8-bit SMEM Radix Top-512 over uint16_t BF16 keys!
// Grid: chunk_q, Block: 256 threads. 100% deterministic, zero spill, ~0.04 ms / 512 rows @ 128K!
__global__ void __launch_bounds__(256, 4)
idx_radix_topk512_u16_k(
    const uint16_t* __restrict__ Logits, // [chunk_q, out_cols]
    int32_t* __restrict__ out_topk,      // [T, 512]
    int chunk_q, int out_cols,
    int q_start, int past_len
) {
    const int r   = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= chunk_q) return;

    const int gt    = q_start + r;
    const int end_b = (past_len + gt + 1) >> 2;
    int32_t* dst    = out_topk + static_cast<int64_t>(gt) * 512;

    if (end_b <= 512) {
        for (int i = tid; i < 512; i += 256) {
            dst[i] = (i < end_b) ? i : -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_thresh;
    __shared__ uint32_t s_rem1;
    __shared__ uint32_t s_thresh16;
    __shared__ uint32_t s_rem_eq;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_eq_done;
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_woff[8];

    const uint16_t* row_ptr = Logits + static_cast<int64_t>(r) * out_cols;
    const int n_vec  = end_b >> 3;
    const int v_base = n_vec << 3;

    // Pass 1: High byte (bits 15..8) histogram
    s_hist[tid] = 0u;
    __syncthreads();

    for (int vi = tid; vi < n_vec; vi += 256) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + vi);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) atomicAdd(&s_hist[p[k] >> 8], 1u);
    }
    if (tid < (end_b - v_base)) {
        uint16_t kv = __ldg(row_ptr + v_base + tid);
        atomicAdd(&s_hist[kv >> 8], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t ht  = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= 512u) {
                ht = static_cast<uint32_t>(b);
                break;
            }
            acc += c;
        }
        s_hi_thresh = ht;
        s_rem1      = 512u - acc;
    }
    __syncthreads();

    // Pass 2: Low byte (bits 7..0) histogram for keys matching hi_thresh
    const uint32_t hi_t = s_hi_thresh;
    s_hist[tid] = 0u;
    __syncthreads();

    for (int vi = tid; vi < n_vec; vi += 256) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + vi);
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if ((static_cast<uint32_t>(p[k]) >> 8) == hi_t) {
                atomicAdd(&s_hist[p[k] & 0xFFu], 1u);
            }
        }
    }
    if (tid < (end_b - v_base)) {
        uint16_t kv = __ldg(row_ptr + v_base + tid);
        if ((static_cast<uint32_t>(kv) >> 8) == hi_t) {
            atomicAdd(&s_hist[kv & 0xFFu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t rem1 = s_rem1;
        uint32_t acc  = 0u;
        uint32_t lt   = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= rem1) {
                lt = static_cast<uint32_t>(b);
                break;
            }
            acc += c;
        }
        uint32_t rem_eq = rem1 - acc;
        s_thresh16 = (hi_t << 8) | lt;
        s_rem_eq   = rem_eq;
        s_gt_cnt   = 512u - rem_eq;
        s_out_cnt  = 0u;
        s_eq_done  = 0u;
    }
    __syncthreads();

    const uint16_t thresh16 = static_cast<uint16_t>(s_thresh16);
    const uint32_t gt_cnt   = s_gt_cnt;
    const uint32_t rem_eq   = s_rem_eq;

    // Pass 3a: Emit all strictly greater keys into dst[0 .. gt_cnt - 1]
    if (gt_cnt > 0u) {
        for (int vi = tid; vi < n_vec; vi += 256) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + vi);
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
            int b0 = vi << 3;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (p[k] > thresh16) {
                    uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                    if (pos < gt_cnt) dst[pos] = b0 + k;
                }
            }
        }
        if (tid < (end_b - v_base)) {
            uint16_t kv = __ldg(row_ptr + v_base + tid);
            if (kv > thresh16) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < gt_cnt) dst[pos] = v_base + tid;
            }
        }
    }

    // Pass 3b: Deterministic tie-breaking for exact-threshold keys into dst[gt_cnt .. 511]
    if (rem_eq > 0u) {
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        __syncthreads();
        for (int b0 = 0; b0 < end_b; b0 += 256) {
            uint32_t base_done = s_eq_done;
            if (base_done >= rem_eq) break;
            int b = b0 + tid;
            bool is_eq = (b < end_b) && (__ldg(row_ptr + b) == thresh16);
            uint32_t mask = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) s_wcnt[wid] = __popc(mask);
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    uint32_t c = s_wcnt[w];
                    s_woff[w] = acc;
                    acc += c;
                }
                s_eq_done = base_done + acc;
            }
            __syncthreads();
            if (is_eq) {
                uint32_t rank = base_done + s_woff[wid] + __popc(mask & ((1u << lane) - 1u));
                if (rank < rem_eq) {
                    dst[gt_cnt + rank] = b;
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// PART 2: SM89 V24/V26 FWHT-INT8 QK + Zero-Transpose FP8 PV QSA Sparse Prefill
//   - Direct 4-token-block scheduler (4x fewer hash probes than token-level!)
//   - LPT 64-bucket load-balance sort
//   - Paged BF16 & FP4_BLOCK16 -> Contiguous FWHT-INT8 K + Pre-transposed FP8 V
//   - 1-Barrier 2-CTA/SM BQ=8 Kernel with 2-Pair Warp Stealing (STRICT STACK: 0!)
//   - Zero-sync per-group exact fallback for rare overflow groups
// ============================================================================

__device__ __forceinline__ int pf2_swz_h(int tk, int ch8) {
    return ((ch8 ^ (tk & 7)) * 8);
}
__device__ __forceinline__ int pf2_swz_b256(int row, int ch16) {
    return ((ch16 ^ (row & 7)) << 4);
}
__device__ __forceinline__ int pf2_swz_b128(int row, int ch16) {
    return ((ch16 ^ (row & 7)) << 4);
}
__device__ __forceinline__ int pf2_swz_v4_d4(int b, int d4) {
    return (d4 ^ ((b & 3) << 1));
}

__device__ __forceinline__ void pf2_sync_64(int id) {
    if (id == 0) asm volatile("bar.sync 1, 64;\n" ::: "memory");
    else         asm volatile("bar.sync 2, 64;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t pf2_gray_inv4(uint32_t x) {
    x ^= (x >> 2);
    x ^= (x >> 1);
    return x & 0xFu;
}

__device__ __forceinline__ void pf2_transpose_4x4_bytes(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3
) {
    uint32_t t0 = __byte_perm(r0, r1, 0x5140u);
    uint32_t t1 = __byte_perm(r2, r3, 0x5140u);
    uint32_t t2 = __byte_perm(r0, r1, 0x7362u);
    uint32_t t3 = __byte_perm(r2, r3, 0x7362u);
    c0 = __byte_perm(t0, t1, 0x5410u);
    c1 = __byte_perm(t0, t1, 0x7632u);
    c2 = __byte_perm(t2, t3, 0x5410u);
    c3 = __byte_perm(t2, t3, 0x7632u);
}

__device__ __forceinline__ uint4 pf2_decode_8fp4_1mul(uint32_t w, __half2 hs) {
    uint32_t u04 = ((w << 12) & 0x80008000u) | ((w << 9) & 0x0E000E00u);
    uint32_t u15 = ((w << 8)  & 0x80008000u) | ((w << 5) & 0x0E000E00u);
    uint32_t u26 = ((w << 4)  & 0x80008000u) | ((w << 1) & 0x0E000E00u);
    uint32_t u37 = ( w        & 0x80008000u) | ((w >> 3) & 0x0E000E00u);
    __half2 h04 = __hmul2(*reinterpret_cast<__half2*>(&u04), hs);
    __half2 h15 = __hmul2(*reinterpret_cast<__half2*>(&u15), hs);
    __half2 h26 = __hmul2(*reinterpret_cast<__half2*>(&u26), hs);
    __half2 h37 = __hmul2(*reinterpret_cast<__half2*>(&u37), hs);
    uint32_t r04 = *reinterpret_cast<uint32_t*>(&h04), r15 = *reinterpret_cast<uint32_t*>(&h15);
    uint32_t r26 = *reinterpret_cast<uint32_t*>(&h26), r37 = *reinterpret_cast<uint32_t*>(&h37);
    return make_uint4(__byte_perm(r04, r15, 0x5410u), __byte_perm(r26, r37, 0x5410u),
                      __byte_perm(r04, r15, 0x7632u), __byte_perm(r26, r37, 0x7632u));
}

__device__ __forceinline__ uint4 pf2_decode_8fp4_2mul(uint32_t w, __half2 hs16) {
    const __half2 c1024 = __float2half2_rn(1024.0f);
    uint32_t u04 = ((w << 12) & 0x80008000u) | ((w << 9) & 0x0E000E00u);
    uint32_t u15 = ((w << 8)  & 0x80008000u) | ((w << 5) & 0x0E000E00u);
    uint32_t u26 = ((w << 4)  & 0x80008000u) | ((w << 1) & 0x0E000E00u);
    uint32_t u37 = ( w        & 0x80008000u) | ((w >> 3) & 0x0E000E00u);
    __half2 h04 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u04), c1024), hs16);
    __half2 h15 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u15), c1024), hs16);
    __half2 h26 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u26), c1024), hs16);
    __half2 h37 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u37), c1024), hs16);
    uint32_t r04 = *reinterpret_cast<uint32_t*>(&h04), r15 = *reinterpret_cast<uint32_t*>(&h15);
    uint32_t r26 = *reinterpret_cast<uint32_t*>(&h26), r37 = *reinterpret_cast<uint32_t*>(&h37);
    return make_uint4(__byte_perm(r04, r15, 0x5410u), __byte_perm(r26, r37, 0x5410u),
                      __byte_perm(r04, r15, 0x7632u), __byte_perm(r26, r37, 0x7632u));
}

__device__ __forceinline__ void pf2_decode_16fp4_opt(uint2 c8, uint8_t sc_byte, uint4& o0, uint4& o1) {
    float sc = e4m3_to_f32(sc_byte);
    if (fabsf(sc) < 3.99f) {
        __half2 hs = __float2half2_rn(sc * 16384.0f);
        o0 = pf2_decode_8fp4_1mul(c8.x, hs); o1 = pf2_decode_8fp4_1mul(c8.y, hs);
    } else {
        __half2 hs16 = __float2half2_rn(sc * 16.0f);
        o0 = pf2_decode_8fp4_2mul(c8.x, hs16); o1 = pf2_decode_8fp4_2mul(c8.y, hs16);
    }
}

// Orthonormal 256-point FWHT across 16 half-warp lanes (ZERO SMEM, ZERO BARRIERS!)
__device__ __forceinline__ void pf2_fwht256_hw16(float v[16], int idx16) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) { float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 1] = a1 + b1; v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 16; i += 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { float a = v[i + j], b = v[i + j + 4]; v[i + j] = a + b; v[i + j + 4] = a - b; }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) { float a = v[j], b = v[j + 8]; v[j] = a + b; v[j + 8] = a - b; }
#pragma unroll
    for (int off = 1; off <= 8; off <<= 1) {
        bool hi = (idx16 & off) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float p = __shfl_xor_sync(0xffffffffu, v[j], off);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= 0.0625f;
}

__device__ __forceinline__ uint32_t pf2_f32x4_to_s8x4(float a, float b, float c, float d) {
    int q0 = max(-127, min(127, __float2int_rn(a)));
    int q1 = max(-127, min(127, __float2int_rn(b)));
    int q2 = max(-127, min(127, __float2int_rn(c)));
    int q3 = max(-127, min(127, __float2int_rn(d)));
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0)))
         | (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}

__device__ __forceinline__ uint4 pf2_apply_gate_u4(uint4 o_vec, uint4 g_vec) {
    const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&o_vec);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g_vec);
    uint32_t res[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 of = __bfloat1622float2(ob[i]);
        float2 gf = __bfloat1622float2(gb[i]);
        __nv_bfloat162 r = __floats2bfloat162_rn(
            of.x * sigmoid_f32(gf.x),
            of.y * sigmoid_f32(gf.y)
        );
        res[i] = *reinterpret_cast<uint32_t*>(&r);
    }
    return make_uint4(res[0], res[1], res[2], res[3]);
}

// Block-native BQ=8 scheduler directly on Magnon's [T, 512] 4-token block indices + partial tail block!
__global__ void __launch_bounds__(256)
qsa_sched_bq8_blocks_k(
    const int32_t* __restrict__ topk_blocks, // [T, 512] 4-token block indices
    int32_t*  __restrict__ sh_blks,  uint32_t* __restrict__ sh_masks,  int32_t* __restrict__ n_sh_out,
    int32_t*  __restrict__ sub_blks, uint16_t* __restrict__ sub_masks, int32_t* __restrict__ n_sub_out,
    int32_t*  __restrict__ g_status, uint8_t*  __restrict__ g_work,
    uint32_t* __restrict__ active_bitmap,    // optional [num_blks4 / 32] bitmask of referenced 4-tok blocks
    int T, int past_len
) {
    constexpr int HT_SIZE = 4096;
    constexpr int HT_MASK = HT_SIZE - 1;
    extern __shared__ uint32_t pf2_sched_smem[];
    uint32_t* ht_key  = pf2_sched_smem;
    uint32_t* ht_mask = pf2_sched_smem + HT_SIZE;
    __shared__ int s_cnt[16], s_n_sh, s_n_sub[4], s_ovf;

    const int g      = blockIdx.x;
    const int tid    = threadIdx.x;
    const int q_base = g * 8;

    for (int i = tid; i < HT_SIZE; i += 256) { ht_key[i] = 0xFFFFFFFFu; ht_mask[i] = 0u; }
    if (tid < 16) s_cnt[tid] = 0;
    if (tid < 4)  s_n_sub[tid] = 0;
    if (tid == 0) { s_n_sh = 0; s_ovf = 0; }
    __syncthreads();

    auto ht_ins = [&](uint32_t blk, uint32_t mbit) -> bool {
        uint32_t slot = ((blk * 2654435761u) >> 20) & HT_MASK;
#pragma unroll 1
        for (int probe = 0; probe < 128; ++probe) {
            uint32_t prev = atomicCAS(&ht_key[slot], 0xFFFFFFFFu, blk);
            if (prev == 0xFFFFFFFFu || prev == blk) { atomicOr(&ht_mask[slot], mbit); return true; }
            slot = (slot + 1u) & HT_MASK;
        }
        return false;
    };

    const int qi   = tid >> 5;
    const int lane = tid & 31;
    const int mq   = q_base + qi;
    if (mq < T) {
        const int total_len       = past_len + mq + 1;
        const int num_full_blocks = total_len >> 2;
        const int tail_cnt        = total_len & 3;
        const int32_t* tk_row     = topk_blocks + static_cast<int64_t>(mq) * 512;
        const uint32_t full_m     = 0x01010101u << qi;
        bool ok = true;

        // 16 iterations x 32 lanes = all 512 top-k 4-token blocks (1 atomic per 4 tokens!)
        for (int k = lane; k < 512; k += 32) {
            int b = __ldg(tk_row + k);
            if (b >= 0 && b < num_full_blocks) {
                if (!ht_ins(static_cast<uint32_t>(b), full_m)) { ok = false; break; }
            }
        }
        // Partial tail block (1..3 tokens at offsets 0..tail_cnt-1 in block `num_full_blocks`)
        if (ok && lane == 0 && tail_cnt > 0) {
            uint32_t tm = (tail_cnt == 1) ? 0x00000001u
                        : (tail_cnt == 2) ? 0x00000101u
                                          : 0x00010101u;
            if (!ht_ins(static_cast<uint32_t>(num_full_blocks), tm << qi)) ok = false;
        }
        if (!ok) atomicExch(&s_ovf, 1);
    }
    __syncthreads();

    if (s_ovf) {
        if (tid == 0) {
            g_status[g] = 2; g_work[g] = 0; n_sh_out[g] = 0;
            for (int w = 0; w < 4; ++w) n_sub_out[g * 4 + w] = 0;
        }
        return;
    }

    // Pass 1: count shared blocks into exact 16-bucket Gray-code pmask order + emit private blocks
    //         + fuse active-block bitmask marking (already SMEM-deduplicated per BQ=8 group!)
    for (int i = tid; i < HT_SIZE; i += 256) {
        uint32_t blk = ht_key[i];
        if (blk == 0xFFFFFFFFu) continue;
        uint32_t m32   = ht_mask[i];
        uint32_t qpres = (m32 | (m32 >> 8) | (m32 >> 16) | (m32 >> 24)) & 0xFFu;
        uint32_t pmask = ((qpres & 0x03u) ? 1u : 0u) | ((qpres & 0x0Cu) ? 2u : 0u)
                       | ((qpres & 0x30u) ? 4u : 0u) | ((qpres & 0xC0u) ? 8u : 0u);
        if (active_bitmap != nullptr && pmask != 0u) {
            uint32_t w   = blk >> 5;
            uint32_t bit = 1u << (blk & 31u);
            if ((__ldcg(active_bitmap + w) & bit) == 0u) {
                atomicOr(&active_bitmap[w], bit);
            }
        }
        if (__popc(pmask) >= 2) {
            atomicAdd(&s_cnt[pf2_gray_inv4(pmask)], 1);
        } else if (pmask != 0u) {
            int w = __ffs(pmask) - 1;
            int base_tok = static_cast<int>(blk << 2);
            uint16_t sm = static_cast<uint16_t>(
                (((m32 >> (0  + w * 2)) & 3u) << 0) | (((m32 >> (8  + w * 2)) & 3u) << 2) |
                (((m32 >> (16 + w * 2)) & 3u) << 4) | (((m32 >> (24 + w * 2)) & 3u) << 6));
            int pos = atomicAdd(&s_n_sub[w], 1);
            if (pos < PF2_MAX_SUB_8) {
                sub_blks[(static_cast<int64_t>(g) * 4 + w) * PF2_MAX_SUB_8 + pos]  = base_tok;
                sub_masks[(static_cast<int64_t>(g) * 4 + w) * PF2_MAX_SUB_8 + pos] = sm;
            } else {
                atomicExch(&s_ovf, 1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        for (int b = 0; b < 16; ++b) {
            int c = s_cnt[b];
            s_cnt[b] = off;
            off += c;
        }
        if (off > PF2_MAX_SH_8) s_ovf = 1;
        s_n_sh = off;
    }
    __syncthreads();

    if (s_ovf) {
        if (tid == 0) {
            g_status[g] = 3; g_work[g] = 0; n_sh_out[g] = 0;
            for (int w = 0; w < 4; ++w) n_sub_out[g * 4 + w] = 0;
        }
        return;
    }

    // Pass 2: scatter shared blocks in exact Gray-code pmask order
    int32_t*  my_sh_b = sh_blks  + static_cast<int64_t>(g) * PF2_MAX_SH_8;
    uint32_t* my_sh_m = sh_masks + static_cast<int64_t>(g) * PF2_MAX_SH_8;
    for (int i = tid; i < HT_SIZE; i += 256) {
        uint32_t blk = ht_key[i];
        if (blk == 0xFFFFFFFFu) continue;
        uint32_t m32   = ht_mask[i];
        uint32_t qpres = (m32 | (m32 >> 8) | (m32 >> 16) | (m32 >> 24)) & 0xFFu;
        uint32_t pmask = ((qpres & 0x03u) ? 1u : 0u) | ((qpres & 0x0Cu) ? 2u : 0u)
                       | ((qpres & 0x30u) ? 4u : 0u) | ((qpres & 0xC0u) ? 8u : 0u);
        if (__popc(pmask) < 2) continue;
        int out_pos = atomicAdd(&s_cnt[pf2_gray_inv4(pmask)], 1);
        if (out_pos < PF2_MAX_SH_8) {
            my_sh_b[out_pos] = static_cast<int>(blk << 2);
            my_sh_m[out_pos] = m32;
        }
    }
    __syncthreads();

    if (tid == 0) {
        g_status[g] = 0;
        n_sh_out[g] = s_n_sh;
        int a0 = s_n_sub[0], a1 = s_n_sub[1], a2 = s_n_sub[2], a3 = s_n_sub[3];
        n_sub_out[g * 4 + 0] = a0; n_sub_out[g * 4 + 1] = a1;
        n_sub_out[g * 4 + 2] = a2; n_sub_out[g * 4 + 3] = a3;
        auto cs = [](int& a, int& b) { int lo = min(a, b), hi = max(a, b); a = lo; b = hi; };
        cs(a0, a1); cs(a2, a3); cs(a0, a2); cs(a1, a3); cs(a1, a2);
        int eff_p2 = max((a3 + a0) >> 1, (a2 + a1) >> 1);
        g_work[g] = static_cast<uint8_t>(min(63, (s_n_sh + eff_p2) >> 5));
    }
}

__global__ void __launch_bounds__(256)
qsa_sort_lpt64_v2_k(
    const uint8_t* __restrict__ g_work,
    int32_t* __restrict__ g_order,
    int num_g
) {
    __shared__ int s_cnt[64];
    const int tid = threadIdx.x;
    if (tid < 64) s_cnt[tid] = 0;
    __syncthreads();

    for (int g = tid; g < num_g; g += 256) {
        int b = 63 - static_cast<int>(g_work[g]);
        atomicAdd(&s_cnt[b], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        for (int b = 0; b < 64; ++b) { int c = s_cnt[b]; s_cnt[b] = off; off += c; }
    }
    __syncthreads();

    for (int i = tid; i < num_g; i += 256) {
        int g = num_g - 1 - i;
        int b = 63 - static_cast<int>(g_work[g]);
        int pos = atomicAdd(&s_cnt[b], 1);
        g_order[pos] = g;
    }
}

// Paged KV -> Contiguous FWHT-INT8 K_s8 [2, total_kv4, 256] + Transposed-4 FP8 V_fp8_t4 [2, num_blks4, 256, 4]
// With optional 32 KB active_bitmap: skips ALL unreferenced historical blocks (1 L2 read CTA fast-exit!)
template <bool FP4_KV>
__global__ void __launch_bounds__(256)
qsa_dequant_kv_fp8_t4_paged_k(
    const __nv_bfloat16* __restrict__ k_bf16, const __nv_bfloat16* __restrict__ v_bf16,
    const uint8_t* __restrict__ k_fp4, const uint8_t* __restrict__ k_sf,
    const uint8_t* __restrict__ v_fp4, const uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ page_table_row,
    const uint32_t* __restrict__ active_bitmap,
    uint8_t* __restrict__ K_s8, uint8_t* __restrict__ V_fp8_t4,
    float* __restrict__ K_s, float* __restrict__ V_s,
    int total_kv, int num_blks4
) {
    // CTA-level fast exit when neither of the 2 4-token blocks handled by this CTA is active!
    bool a0 = true, a1 = true;
    if (active_bitmap != nullptr) {
        const int b0 = blockIdx.x * 2;
        const int b1 = b0 + 1;
        a0 = (b0 < num_blks4) && (((__ldg(active_bitmap + (b0 >> 5)) >> (b0 & 31)) & 1u) != 0u);
        a1 = (b1 < num_blks4) && (((__ldg(active_bitmap + (b1 >> 5)) >> (b1 & 31)) & 1u) != 0u);
        if (!a0 && !a1) return;
    }

    // 256 threads = 4 blocks-of-4-tokens x 4 tokens x 16 groups of 16 dims (256 dims)
    __shared__ alignas(16) uint8_t sV_blk[4][4][256]; // 4 KB
    const int tid     = threadIdx.x;
    const int blk_loc = tid >> 6;       // 0..3 (0,1 -> b0 heads 0,1; 2,3 -> b1 heads 0,1; warp-uniform!)
    const int tok_o   = (tid >> 4) & 3; // 0..3
    const int g16     = tid & 15;       // 0..15

    const int blk_glob   = blockIdx.x * 4 + blk_loc;
    const int total_blks = num_blks4 * 2; // H_kv = 2
    const bool valid_blk = (blk_glob < total_blks) && ((blk_loc < 2) ? a0 : a1);
    const int total_kv4  = num_blks4 * 4;

    if (valid_blk) {
        const int kv_head = blk_glob & 1;
        const int blk_pos = blk_glob >> 1;
        const int kv_pos  = blk_pos * 4 + tok_o;
        int64_t phys_tok  = -1;
        if (kv_pos < total_kv) {
            phys_tok = (static_cast<int64_t>(page_to_phys(page_table_row, blk_pos)) << 2) | tok_o;
        }

        // 1. K -> FWHT-256 + INT8 -> K_s8[2, total_kv4, 256] + K_s[2, total_kv4]
        {
            float kv16[16];
            if (phys_tok >= 0) {
                if constexpr (FP4_KV) {
                    int64_t c_base = (phys_tok * 2 + kv_head) * 128 + g16 * 8;
                    int64_t s_idx  = (phys_tok * 2 + kv_head) * 16 + g16;
                    uint4 o0, o1;
                    pf2_decode_16fp4_opt(__ldg(reinterpret_cast<const uint2*>(k_fp4 + c_base)), __ldg(k_sf + s_idx), o0, o1);
                    const __half2* h0 = reinterpret_cast<const __half2*>(&o0);
                    const __half2* h1 = reinterpret_cast<const __half2*>(&o1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f0 = __half22float2(h0[i]);
                        float2 f1 = __half22float2(h1[i]);
                        kv16[i * 2]     = f0.x; kv16[i * 2 + 1] = f0.y;
                        kv16[8 + i * 2] = f1.x; kv16[8 + i * 2 + 1] = f1.y;
                    }
                } else {
                    const __nv_bfloat16* kp = k_bf16 + (phys_tok * 2 + kv_head) * 256 + g16 * 16;
                    uint4 r0 = __ldg(reinterpret_cast<const uint4*>(kp));
                    uint4 r1 = __ldg(reinterpret_cast<const uint4*>(kp + 8));
                    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f0 = __bfloat1622float2(b0[i]);
                        float2 f1 = __bfloat1622float2(b1[i]);
                        kv16[i * 2]     = f0.x; kv16[i * 2 + 1] = f0.y;
                        kv16[8 + i * 2] = f1.x; kv16[8 + i * 2 + 1] = f1.y;
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) kv16[i] = 0.0f;
            }
            pf2_fwht256_hw16(kv16, g16);
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(kv16[i]));
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

            int64_t o_base = (static_cast<int64_t>(kv_head) * total_kv4 + kv_pos) * 256 + g16 * 16;
            if (phys_tok < 0 || amax <= 0.0f) {
                *reinterpret_cast<uint4*>(K_s8 + o_base) = make_uint4(0u, 0u, 0u, 0u);
                if (g16 == 0) K_s[static_cast<int64_t>(kv_head) * total_kv4 + kv_pos] = 0.0f;
            } else {
                float sc     = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
                float inv_sc = 1.0f / sc;
                uint32_t q0 = pf2_f32x4_to_s8x4(kv16[0]  * inv_sc, kv16[1]  * inv_sc, kv16[2]  * inv_sc, kv16[3]  * inv_sc);
                uint32_t q1 = pf2_f32x4_to_s8x4(kv16[4]  * inv_sc, kv16[5]  * inv_sc, kv16[6]  * inv_sc, kv16[7]  * inv_sc);
                uint32_t q2 = pf2_f32x4_to_s8x4(kv16[8]  * inv_sc, kv16[9]  * inv_sc, kv16[10] * inv_sc, kv16[11] * inv_sc);
                uint32_t q3 = pf2_f32x4_to_s8x4(kv16[12] * inv_sc, kv16[13] * inv_sc, kv16[14] * inv_sc, kv16[15] * inv_sc);
                *reinterpret_cast<uint4*>(K_s8 + o_base) = make_uint4(q0, q1, q2, q3);
                if (g16 == 0) K_s[static_cast<int64_t>(kv_head) * total_kv4 + kv_pos] = sc;
            }
        }

        // 2. V -> SMEM sV_blk[4][4][256] + V_s[2, total_kv4], then 4x4 byte transpose -> V_fp8_t4[2, num_blks4, 256, 4]
        {
            float2 f[8];
            float amax = 0.0f;
            if (phys_tok >= 0) {
                if constexpr (FP4_KV) {
                    int64_t c_base = (phys_tok * 2 + kv_head) * 128 + g16 * 8;
                    int64_t s_idx  = (phys_tok * 2 + kv_head) * 16 + g16;
                    uint4 o0, o1;
                    pf2_decode_16fp4_opt(__ldg(reinterpret_cast<const uint2*>(v_fp4 + c_base)), __ldg(v_sf + s_idx), o0, o1);
                    const __half2* h0 = reinterpret_cast<const __half2*>(&o0);
                    const __half2* h1 = reinterpret_cast<const __half2*>(&o1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        f[i]     = __half22float2(h0[i]);
                        f[i + 4] = __half22float2(h1[i]);
                        amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
                        amax = fmaxf(amax, fmaxf(fabsf(f[i + 4].x), fabsf(f[i + 4].y)));
                    }
                } else {
                    const __nv_bfloat16* vp = v_bf16 + (phys_tok * 2 + kv_head) * 256 + g16 * 16;
                    uint4 r0 = __ldg(reinterpret_cast<const uint4*>(vp));
                    uint4 r1 = __ldg(reinterpret_cast<const uint4*>(vp + 8));
                    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        f[i]     = __bfloat1622float2(b0[i]);
                        f[i + 4] = __bfloat1622float2(b1[i]);
                        amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
                        amax = fmaxf(amax, fmaxf(fabsf(f[i + 4].x), fabsf(f[i + 4].y)));
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) f[i] = make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

            if (phys_tok < 0 || amax <= 0.0f) {
                *reinterpret_cast<uint4*>(&sV_blk[blk_loc][tok_o][g16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
                if (g16 == 0) V_s[static_cast<int64_t>(kv_head) * total_kv4 + kv_pos] = 0.0f;
            } else {
                float sc     = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
                float inv_sc = 1.0f / sc;
                uint32_t q0 = f32x4_to_e4m3x4(f[0].x * inv_sc, f[0].y * inv_sc, f[1].x * inv_sc, f[1].y * inv_sc);
                uint32_t q1 = f32x4_to_e4m3x4(f[2].x * inv_sc, f[2].y * inv_sc, f[3].x * inv_sc, f[3].y * inv_sc);
                uint32_t q2 = f32x4_to_e4m3x4(f[4].x * inv_sc, f[4].y * inv_sc, f[5].x * inv_sc, f[5].y * inv_sc);
                uint32_t q3 = f32x4_to_e4m3x4(f[6].x * inv_sc, f[6].y * inv_sc, f[7].x * inv_sc, f[7].y * inv_sc);
                *reinterpret_cast<uint4*>(&sV_blk[blk_loc][tok_o][g16 * 16]) = make_uint4(q0, q1, q2, q3);
                if (g16 == 0) V_s[static_cast<int64_t>(kv_head) * total_kv4 + kv_pos] = sc;
            }
        }
    }
    __syncthreads();

    if (valid_blk) {
        const int kv_head = blk_glob & 1;
        const int blk_pos = blk_glob >> 1;
        const int d4 = tid & 63; // 0..63 -> dims d4*4 .. d4*4+3
        const int d0 = d4 * 4;
        uint32_t r0 = *reinterpret_cast<const uint32_t*>(&sV_blk[blk_loc][0][d0]);
        uint32_t r1 = *reinterpret_cast<const uint32_t*>(&sV_blk[blk_loc][1][d0]);
        uint32_t r2 = *reinterpret_cast<const uint32_t*>(&sV_blk[blk_loc][2][d0]);
        uint32_t r3 = *reinterpret_cast<const uint32_t*>(&sV_blk[blk_loc][3][d0]);
        uint32_t c0, c1, c2, c3;
        pf2_transpose_4x4_bytes(r0, r1, r2, r3, c0, c1, c2, c3);
        int64_t v_out_off = (static_cast<int64_t>(kv_head) * num_blks4 + blk_pos) * 1024 + d4 * 16;
        *reinterpret_cast<uint4*>(V_fp8_t4 + v_out_off) = make_uint4(c0, c1, c2, c3);
    }
}

struct PF2Smem8FP8 {
    union {
        alignas(16) uint8_t q_tmp[4][16][256];      // 16 KB (startup Q quantization only!)
        struct {
            alignas(16) uint8_t  sK[2][32][256];    // 16 KB (2-stage double buffer!)
            alignas(16) uint32_t sV[2][8][256];     // 16 KB (2-stage pre-transposed 4-tok blocks!)
            float sKs[2][32];                       // 256 B
            float sVs[2][32];                       // 256 B
        } sh;                                       // 33,280 B
        alignas(16) uint8_t p2[4][2][32][128];      // 32,768 B (2 x 4 KB/warp -> also obuf & Oh!)
    } u;
    int32_t blk_idx[3][8];  //  96 B (3-slot metadata ring for 1-barrier loop!)
    uint8_t tok_m[3][32];   //  96 B
    float2  ml_exch[2][16]; // 256 B (also startup q_sc[4][16]!)
}; // 33,728 B (~33 KB -> 2 CTAs/SM + 33 KB L1 cache!)

__device__ __forceinline__ void pf2_load_quant_q_fp8(
    const __nv_bfloat16* __restrict__ Q,
    int t_mq_e, int t_mq_o, bool tv_e, bool tv_o,
    int H_q, int kv_head, float scale_log2,
    int lane_id, int group_id, int a_r, int a_h,
    uint8_t (*qbuf)[256], float* qsc_buf,
    uint32_t q_reg[8][4], float& qs_e, float& qs_o
) {
    const int r_lo = lane_id >> 4;
    const int c16  = lane_id & 15;
#pragma unroll 1
    for (int p = 0; p < 8; ++p) {
        int row = p * 2 + r_lo;
        int mq  = (row < 8) ? t_mq_e : t_mq_o;
        bool vq = (row < 8) ? tv_e : tv_o;
        int h   = row & 7;
        float qv16[16];
        if (vq) {
            const __nv_bfloat16* qptr = Q + (static_cast<int64_t>(mq) * H_q + kv_head * 8 + h) * 256 + c16 * 16;
            uint4 r0 = *reinterpret_cast<const uint4*>(qptr);
            uint4 r1 = *reinterpret_cast<const uint4*>(qptr + 8);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                float2 f1 = __bfloat1622float2(b1[i]);
                qv16[i * 2]     = f0.x; qv16[i * 2 + 1] = f0.y;
                qv16[8 + i * 2] = f1.x; qv16[8 + i * 2 + 1] = f1.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) qv16[i] = 0.0f;
        }
        pf2_fwht256_hw16(qv16, c16);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(qv16[i]));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        uint8_t* dst = &qbuf[row][pf2_swz_b256(row, c16)];
        if (vq && amax > 0.0f) {
            float qsc     = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            float inv_qsc = 1.0f / qsc;
            uint32_t q0 = pf2_f32x4_to_s8x4(qv16[0]  * inv_qsc, qv16[1]  * inv_qsc, qv16[2]  * inv_qsc, qv16[3]  * inv_qsc);
            uint32_t q1 = pf2_f32x4_to_s8x4(qv16[4]  * inv_qsc, qv16[5]  * inv_qsc, qv16[6]  * inv_qsc, qv16[7]  * inv_qsc);
            uint32_t q2 = pf2_f32x4_to_s8x4(qv16[8]  * inv_qsc, qv16[9]  * inv_qsc, qv16[10] * inv_qsc, qv16[11] * inv_qsc);
            uint32_t q3 = pf2_f32x4_to_s8x4(qv16[12] * inv_qsc, qv16[13] * inv_qsc, qv16[14] * inv_qsc, qv16[15] * inv_qsc);
            *reinterpret_cast<uint4*>(dst) = make_uint4(q0, q1, q2, q3);
            if (c16 == 0) qsc_buf[row] = qsc * scale_log2;
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            if (c16 == 0) qsc_buf[row] = 0.0f;
        }
    }
    __syncwarp();
    qs_e = qsc_buf[group_id];
    qs_o = qsc_buf[group_id + 8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t addr = smem_u32(&qbuf[a_r][pf2_swz_b256(a_r, k * 2 + a_h)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(q_reg[k][0]), "=r"(q_reg[k][1]), "=r"(q_reg[k][2]), "=r"(q_reg[k][3]) : "r"(addr));
    }
    __syncwarp();
}

__device__ __forceinline__ void pf2_softmax_pack_fp8_inplace(
    float S[4][4],
    const float* smem_vs_opt,
    float vs_lane,
    int lane_id, int t4,
    float& m_e, float& l_e, float& o_sc_e,
    float& m_o, float& l_o, float& o_sc_o,
    uint32_t pr[4],
    float& acc_mul_e, float& acc_mul_o
) {
    float mt_e = -INFINITY, mt_o = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        mt_e = fmaxf(mt_e, fmaxf(S[j][0], S[j][1]));
        mt_o = fmaxf(mt_o, fmaxf(S[j][2], S[j][3]));
    }
    mt_e = fmaxf(mt_e, __shfl_xor_sync(0xffffffffu, mt_e, 1));
    mt_e = fmaxf(mt_e, __shfl_xor_sync(0xffffffffu, mt_e, 2));
    mt_o = fmaxf(mt_o, __shfl_xor_sync(0xffffffffu, mt_o, 1));
    mt_o = fmaxf(mt_o, __shfl_xor_sync(0xffffffffu, mt_o, 2));

    float me_new  = fmaxf(m_e, mt_e), mo_new  = fmaxf(m_o, mt_o);
    float me_safe = (me_new == -INFINITY) ? 0.f : me_new;
    float mo_safe = (mo_new == -INFINITY) ? 0.f : mo_new;
    float a_e = exp2f(m_e - me_safe);
    float a_o = exp2f(m_o - mo_safe);
    m_e = me_new; m_o = mo_new;

    float lte = 0.f, lto = 0.f;
    float pmax_e = 0.f, pmax_o = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int tk0 = j * 8 + t4 * 2;
        float vs0, vs1;
        if (smem_vs_opt != nullptr) {
            float2 vs2 = *reinterpret_cast<const float2*>(&smem_vs_opt[tk0]);
            vs0 = vs2.x; vs1 = vs2.y;
        } else {
            vs0 = __shfl_sync(0xffffffffu, vs_lane, tk0);
            vs1 = __shfl_sync(0xffffffffu, vs_lane, tk0 + 1);
        }
        float pe0 = exp2f(S[j][0] - me_safe), pe1 = exp2f(S[j][1] - me_safe);
        float po0 = exp2f(S[j][2] - mo_safe), po1 = exp2f(S[j][3] - mo_safe);
        lte += pe0 + pe1;
        lto += po0 + po1;
        S[j][0] = pe0 * vs0; S[j][1] = pe1 * vs1;
        S[j][2] = po0 * vs0; S[j][3] = po1 * vs1;
        pmax_e = fmaxf(pmax_e, fmaxf(S[j][0], S[j][1]));
        pmax_o = fmaxf(pmax_o, fmaxf(S[j][2], S[j][3]));
    }
    lte += __shfl_xor_sync(0xffffffffu, lte, 1); lte += __shfl_xor_sync(0xffffffffu, lte, 2);
    lto += __shfl_xor_sync(0xffffffffu, lto, 1); lto += __shfl_xor_sync(0xffffffffu, lto, 2);
    l_e = l_e * a_e + lte;
    l_o = l_o * a_o + lto;

    pmax_e = fmaxf(pmax_e, __shfl_xor_sync(0xffffffffu, pmax_e, 1));
    pmax_e = fmaxf(pmax_e, __shfl_xor_sync(0xffffffffu, pmax_e, 2));
    pmax_o = fmaxf(pmax_o, __shfl_xor_sync(0xffffffffu, pmax_o, 1));
    pmax_o = fmaxf(pmax_o, __shfl_xor_sync(0xffffffffu, pmax_o, 2));

    float inv_osc_e = 0.f;
    {
        float prev_osc = a_e * o_sc_e;
        float new_osc  = fmaxf(pmax_e * (1.0f / 448.0f), prev_osc);
        if (new_osc > 0.f) {
            inv_osc_e = 1.0f / new_osc;
            acc_mul_e = prev_osc * inv_osc_e;
            o_sc_e    = new_osc;
        } else {
            acc_mul_e = a_e;
            o_sc_e    = 0.f;
        }
    }

    float inv_osc_o = 0.f;
    {
        float prev_osc = a_o * o_sc_o;
        float new_osc  = fmaxf(pmax_o * (1.0f / 448.0f), prev_osc);
        if (new_osc > 0.f) {
            inv_osc_o = 1.0f / new_osc;
            acc_mul_o = prev_osc * inv_osc_o;
            o_sc_o    = new_osc;
        } else {
            acc_mul_o = a_o;
            o_sc_o    = 0.f;
        }
    }

    uint32_t e01 = f32x4_to_e4m3x4(S[0][0] * inv_osc_e, S[0][1] * inv_osc_e, S[1][0] * inv_osc_e, S[1][1] * inv_osc_e);
    uint32_t e23 = f32x4_to_e4m3x4(S[2][0] * inv_osc_e, S[2][1] * inv_osc_e, S[3][0] * inv_osc_e, S[3][1] * inv_osc_e);
    uint32_t o01 = f32x4_to_e4m3x4(S[0][2] * inv_osc_o, S[0][3] * inv_osc_o, S[1][2] * inv_osc_o, S[1][3] * inv_osc_o);
    uint32_t o23 = f32x4_to_e4m3x4(S[2][2] * inv_osc_o, S[2][3] * inv_osc_o, S[3][2] * inv_osc_o, S[3][3] * inv_osc_o);

    const int src0 = (lane_id & ~3) | ((t4 & 1) << 1);
    const int src1 = src0 | 1;
    const uint32_t sel = (t4 < 2) ? 0x5410u : 0x7632u;
    pr[0] = __byte_perm(__shfl_sync(0xffffffffu, e01, src0), __shfl_sync(0xffffffffu, e01, src1), sel);
    pr[1] = __byte_perm(__shfl_sync(0xffffffffu, o01, src0), __shfl_sync(0xffffffffu, o01, src1), sel);
    pr[2] = __byte_perm(__shfl_sync(0xffffffffu, e23, src0), __shfl_sync(0xffffffffu, e23, src1), sel);
    pr[3] = __byte_perm(__shfl_sync(0xffffffffu, o23, src0), __shfl_sync(0xffffffffu, o23, src1), sel);
}

__device__ __forceinline__ void pf2_write_out_bf16_fp8(
    const float acc[32][4],
    float l_e, float o_sc_e, float l_o, float o_sc_o,
    int target_mq_e, int target_mq_o, bool tv_e, bool tv_o,
    int H_q, int kv_head, int lane_id, int group_id, int t4,
    __nv_bfloat16 (*obuf)[136],
    __nv_bfloat16* __restrict__ Out,
    const __nv_bfloat16* __restrict__ gate_ptr
) {
    float sc_e = (l_e > 0.f) ? (o_sc_e / l_e) : 0.f;
    float sc_o = (l_o > 0.f) ? (o_sc_o / l_o) : 0.f;
    const int c_off = (lane_id & 3) * 32;
    const int h_r   = lane_id >> 2;
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            int d8  = dh * 16 + d;
            int col = d * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&obuf[group_id][col])     = __floats2bfloat162_rn(acc[d8][0] * sc_e, acc[d8][1] * sc_e);
            *reinterpret_cast<__nv_bfloat162*>(&obuf[group_id + 8][col]) = __floats2bfloat162_rn(acc[d8][2] * sc_o, acc[d8][3] * sc_o);
        }
        __syncwarp();
        if (tv_e) {
            int64_t off = (static_cast<int64_t>(target_mq_e) * H_q + kv_head * 8 + h_r) * 256 + dh * 128 + c_off;
            __nv_bfloat16* o_dst = Out + off;
            const __nv_bfloat16* g_src = gate_ptr + off;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 ov = *reinterpret_cast<const uint4*>(&obuf[h_r][c_off + c * 8]);
                uint4 gv = *reinterpret_cast<const uint4*>(g_src + c * 8);
                *reinterpret_cast<uint4*>(o_dst + c * 8) = pf2_apply_gate_u4(ov, gv);
            }
        }
        if (tv_o) {
            int64_t off = (static_cast<int64_t>(target_mq_o) * H_q + kv_head * 8 + h_r) * 256 + dh * 128 + c_off;
            __nv_bfloat16* o_dst = Out + off;
            const __nv_bfloat16* g_src = gate_ptr + off;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 ov = *reinterpret_cast<const uint4*>(&obuf[8 + h_r][c_off + c * 8]);
                uint4 gv = *reinterpret_cast<const uint4*>(g_src + c * 8);
                *reinterpret_cast<uint4*>(o_dst + c * 8) = pf2_apply_gate_u4(ov, gv);
            }
        }
        __syncwarp();
    }
}

__global__ void __launch_bounds__(128, 2)
sm89_qsa_prefill_v24_bq8_fp8_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ gate_ptr,
    const uint8_t* __restrict__ K_s8, const uint8_t* __restrict__ V_fp8_t4,
    const float* __restrict__ K_s, const float* __restrict__ V_s,
    const int32_t* __restrict__ sh_blks,  const uint32_t* __restrict__ sh_masks,  const int32_t* __restrict__ n_sh_in,
    const int32_t* __restrict__ sub_blks, const uint16_t* __restrict__ sub_masks, const int32_t* __restrict__ n_sub_in,
    const int32_t* __restrict__ g_status, const int32_t*  __restrict__ g_order,
    __nv_bfloat16* __restrict__ Out,
    int total_q, int total_kv4, float scale_log2, int num_g
) {
    constexpr int H_kv = 2;
    constexpr int H_q  = 16;
    const int g       = (gridDim.y > 1) ? g_order[blockIdx.x] : g_order[blockIdx.x >> 1];
    const int kv_head = (gridDim.y > 1) ? blockIdx.y          : (blockIdx.x & 1);
    if (g < 0 || g >= num_g || g_status[g] != 0) return;

    extern __shared__ char smem_bytes[];
    PF2Smem8FP8& smem = *reinterpret_cast<PF2Smem8FP8*>(smem_bytes);

    const int tid      = threadIdx.x;
    const int qp       = tid >> 5;
    const int lane_id  = tid & 31;
    const int group_id = lane_id >> 2;
    const int t4       = lane_id & 3;
    const int q_base   = g * 8;
    const int num_blks4 = total_kv4 >> 2;

    const int mq_even = q_base + qp * 2;
    const int mq_odd  = mq_even + 1;
    const bool v_even = (mq_even < total_q);
    const bool v_odd  = (mq_odd  < total_q);

    uint32_t q_reg[8][4];
    float qs_e = 0.f, qs_o = 0.f;
    const int a_r = lane_id & 15, a_h = (lane_id >> 4) & 1;

    pf2_load_quant_q_fp8(
        Q, mq_even, mq_odd, v_even, v_odd, H_q, kv_head, scale_log2,
        lane_id, group_id, a_r, a_h,
        smem.u.q_tmp[qp], reinterpret_cast<float*>(smem.ml_exch) + qp * 16,
        q_reg, qs_e, qs_o
    );
    __syncthreads();

    float acc[32][4];
#pragma unroll
    for (int d = 0; d < 32; ++d) { acc[d][0] = 0.f; acc[d][1] = 0.f; acc[d][2] = 0.f; acc[d][3] = 0.f; }
    float m_e = -INFINITY, l_e = 0.f, o_sc_e = 0.f;
    float m_o = -INFINITY, l_o = 0.f, o_sc_o = 0.f;

    const uint8_t* K_head   = K_s8     + static_cast<int64_t>(kv_head) * total_kv4 * 256;
    const uint8_t* V_head   = V_fp8_t4 + static_cast<int64_t>(kv_head) * num_blks4 * 1024;
    const float*   K_s_head = K_s      + static_cast<int64_t>(kv_head) * total_kv4;
    const float*   V_s_head = V_s      + static_cast<int64_t>(kv_head) * total_kv4;
    const int b_ld_r = lane_id & 7, b_ld_h = (lane_id >> 3) & 1;

    // PHASE 1: SHARED BLOCKS — 1 __syncthreads() per 32-token tile, ZERO V transpose!
    {
        const int n_sh = n_sh_in[g];
        if (n_sh > 0) {
            const int32_t*  my_sh_b = sh_blks  + static_cast<int64_t>(g) * PF2_MAX_SH_8;
            const uint32_t* my_sh_m = sh_masks + static_cast<int64_t>(g) * PF2_MAX_SH_8;
            const int num_tiles = (n_sh + 7) >> 3;
            const int lt0 = tid >> 4, lc  = tid & 15; // K: 8 rows x 16 chunks = 4 iters
            const int vb0 = tid >> 6, vd4 = tid & 63; // V: 2 blocks x 64 d4-chunks = 4 iters

            auto stage_meta32 = [&](int ti, int m_stg) {
                if (tid < 32) {
                    int bi   = ti * 8 + (tid >> 2), o = tid & 3;
                    int btok = (bi < n_sh) ? __ldg(my_sh_b + bi) : -1;
                    int kp   = (btok >= 0) ? (btok + o) : -1;
                    uint8_t tm = (bi < n_sh) ? static_cast<uint8_t>((__ldg(my_sh_m + bi) >> (o * 8)) & 0xFFu) : 0u;
                    bool v = (kp >= 0 && kp < total_kv4 && tm != 0u);
                    smem.tok_m[m_stg][tid] = v ? tm : 0u;
                    if (o == 0) {
                        smem.blk_idx[m_stg][tid >> 2] = (btok >= 0 && btok < total_kv4) ? (btok >> 2) : -1;
                    }
                }
            };
            auto issue32_kv_t4 = [&](int kv_stg, int m_stg) {
                const uint8_t* k_src_c = K_head + lc * 16;
                const uint8_t* v_src_c = V_head + vd4 * 16;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int tk = lt0 + p * 8;
                    int b4 = smem.blk_idx[m_stg][tk >> 2];
                    bool vk = (b4 >= 0);
                    int64_t koff = vk ? (static_cast<int64_t>((b4 << 2) | (tk & 3)) << 8) : 0;
                    pf2_cp_async16_cg(&smem.u.sh.sK[kv_stg][tk][pf2_swz_b256(tk, lc)], vk ? (k_src_c + koff) : k_src_c, vk);

                    int vb  = vb0 + p * 2;
                    int vb4 = smem.blk_idx[m_stg][vb];
                    bool vv = (vb4 >= 0);
                    int64_t voff = vv ? (static_cast<int64_t>(vb4) << 10) : 0;
                    pf2_cp_async16_cg(&smem.u.sh.sV[kv_stg][vb][pf2_swz_v4_d4(vb, vd4) * 4], vv ? (v_src_c + voff) : v_src_c, vv);
                }
                if (tid < 32) {
                    int b4 = smem.blk_idx[m_stg][tid >> 2];
                    int kp = (b4 >= 0) ? ((b4 << 2) | (tid & 3)) : -1;
                    smem.u.sh.sKs[kv_stg][tid] = (kp >= 0) ? __ldg(K_s_head + kp) : 0.f;
                    smem.u.sh.sVs[kv_stg][tid] = (kp >= 0) ? __ldg(V_s_head + kp) : 0.f;
                }
                asm volatile("cp.async.commit_group;\n");
            };

            stage_meta32(0, 0);
            if (num_tiles > 1) stage_meta32(1, 1);
            __syncthreads();
            issue32_kv_t4(0, 0);
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            int m_cur = 0, m_nxt = 1, m_nxt2 = 2;
#pragma unroll 1
            for (int ti = 0; ti < num_tiles; ++ti) {
                const int cur = ti & 1, nxt = cur ^ 1;
                const bool has_nxt = (ti + 1 < num_tiles);

                if (has_nxt) issue32_kv_t4(nxt, m_nxt);
                if (ti + 2 < num_tiles) stage_meta32(ti + 2, m_nxt2);

                uint8_t  tm_l   = smem.tok_m[m_cur][lane_id];
                uint32_t vm_e   = v_even ? __ballot_sync(0xffffffffu, ((tm_l >> (qp * 2)) & 1u) != 0u) : 0u;
                uint32_t vm_o   = v_odd  ? __ballot_sync(0xffffffffu, ((tm_l >> (qp * 2 + 1)) & 1u) != 0u) : 0u;
                uint32_t vm_any = vm_e | vm_o;

                if (vm_any != 0u) {
                    int32_t Si[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                    uint32_t b0[4], b1[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int kr = j * 8 + b_ld_r;
                        uint32_t ka = smem_u32(&smem.u.sh.sK[cur][kr][pf2_swz_b256(kr, b_ld_h)]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[j]), "=r"(b1[j]) : "r"(ka));
                    }
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int ch_n = (k + 1) * 2 + b_ld_h;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+r"(Si[j][0]), "+r"(Si[j][1]), "+r"(Si[j][2]), "+r"(Si[j][3])
                                         : "r"(q_reg[k][0]), "r"(q_reg[k][1]), "r"(q_reg[k][2]), "r"(q_reg[k][3]), "r"(b0[j]), "r"(b1[j]));
                            if (k < 7) {
                                int kr = j * 8 + b_ld_r;
                                uint32_t kan = smem_u32(&smem.u.sh.sK[cur][kr][pf2_swz_b256(kr, ch_n)]);
                                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[j]), "=r"(b1[j]) : "r"(kan));
                            }
                        }
                    }
                    float S[4][4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int tk0 = j * 8 + t4 * 2, tk1 = tk0 + 1;
                        float2 ks2 = *reinterpret_cast<const float2*>(&smem.u.sh.sKs[cur][tk0]);
                        S[j][0] = ((vm_e >> tk0) & 1u) ? (static_cast<float>(Si[j][0]) * (qs_e * ks2.x)) : -INFINITY;
                        S[j][1] = ((vm_e >> tk1) & 1u) ? (static_cast<float>(Si[j][1]) * (qs_e * ks2.y)) : -INFINITY;
                        S[j][2] = ((vm_o >> tk0) & 1u) ? (static_cast<float>(Si[j][2]) * (qs_o * ks2.x)) : -INFINITY;
                        S[j][3] = ((vm_o >> tk1) & 1u) ? (static_cast<float>(Si[j][3]) * (qs_o * ks2.y)) : -INFINITY;
                    }
                    uint32_t pr[4];
                    float acc_mul_e, acc_mul_o;
                    pf2_softmax_pack_fp8_inplace(S, smem.u.sh.sVs[cur], 0.f, lane_id, t4, m_e, l_e, o_sc_e, m_o, l_o, o_sc_o, pr, acc_mul_e, acc_mul_o);

                    const int g_hi = group_id >> 2, g_lo = group_id & 3;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int swd = pf2_swz_v4_d4(t4, i * 2 + g_hi) * 4 + g_lo;
                        b0[i] = smem.u.sh.sV[cur][t4][swd];
                        b1[i] = smem.u.sh.sV[cur][4 + t4][swd];
                        acc[i][0] *= acc_mul_e; acc[i][1] *= acc_mul_e;
                        acc[i][2] *= acc_mul_o; acc[i][3] *= acc_mul_o;
                    }
#pragma unroll
                    for (int d8 = 0; d8 < 32; ++d8) {
                        int s = d8 & 3;
                        if (d8 + 4 < 32) {
                            acc[d8 + 4][0] *= acc_mul_e; acc[d8 + 4][1] *= acc_mul_e;
                            acc[d8 + 4][2] *= acc_mul_o; acc[d8 + 4][3] *= acc_mul_o;
                        }
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[d8][0]), "+f"(acc[d8][1]), "+f"(acc[d8][2]), "+f"(acc[d8][3])
                                     : "r"(pr[0]), "r"(pr[1]), "r"(pr[2]), "r"(pr[3]), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 4 < 32) {
                            int swd = pf2_swz_v4_d4(t4, (d8 + 4) * 2 + g_hi) * 4 + g_lo;
                            b0[s] = smem.u.sh.sV[cur][t4][swd];
                            b1[s] = smem.u.sh.sV[cur][4 + t4][swd];
                        }
                    }
                }

                if (has_nxt) asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                int tmp_m = m_cur; m_cur = m_nxt; m_nxt = m_nxt2; m_nxt2 = tmp_m;
            }
        }
    }

    // PHASE 2: PRIVATE BLOCKS + 2-PAIR WARP STEALING (STRICT STACK: 0!)
    uint32_t steal_meta = static_cast<uint32_t>(qp << 2);
    int own_end_t = (n_sub_in[g * 4 + qp] + 7) >> 3;
    {
        int v0 = (n_sub_in[g * 4 + 0] << 2) | 0;
        int v1 = (n_sub_in[g * 4 + 1] << 2) | 1;
        int v2 = (n_sub_in[g * 4 + 2] << 2) | 2;
        int v3 = (n_sub_in[g * 4 + 3] << 2) | 3;
        auto cs = [](int& a, int& b) { int lo = min(a, b), hi = max(a, b); a = lo; b = hi; };
        cs(v0, v1); cs(v2, v3); cs(v0, v2); cs(v1, v3); cs(v1, v2);
        auto assign_pair = [&](int pid, int dn, int hl, int ndn, int nhl) {
            int diff = ndn - nhl;
            if (diff >= 32 && (q_base + dn * 2 < total_q)) {
                int tot_t = (ndn + 7) >> 3;
                int steal_t = (diff - 16) >> 4;
                if (steal_t < 1) steal_t = 1;
                if (steal_t < tot_t) {
                    int split_t = tot_t - steal_t;
                    if (qp == dn) {
                        steal_meta = 1u | (static_cast<uint32_t>(hl) << 2) | (static_cast<uint32_t>(pid) << 4);
                        own_end_t = split_t;
                    } else if (qp == hl) {
                        steal_meta = 2u | (static_cast<uint32_t>(dn) << 2) | (static_cast<uint32_t>(pid) << 4)
                                   | (static_cast<uint32_t>(split_t) << 5) | (static_cast<uint32_t>(tot_t) << 18);
                    }
                }
            }
        };
        assign_pair(0, v3 & 3, v0 & 3, v3 >> 2, v0 >> 2);
        assign_pair(1, v2 & 3, v1 & 3, v2 >> 2, v1 >> 2);
    }

    const int lt_p = lane_id >> 3, lc_p = lane_id & 7;
    const int g_hi = group_id >> 2, g_lo = group_id & 3;
    int cur_target_qp = qp, cur_t_start = 0, cur_t_end = own_end_t;
    bool cur_ve = v_even, cur_vo = v_odd;
    int cur_n_sub = n_sub_in[g * 4 + qp];

#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            if ((steal_meta & 3u) != 2u) break;
            pf2_write_out_bf16_fp8(
                acc, l_e, o_sc_e, l_o, o_sc_o, mq_even, mq_odd, v_even, v_odd,
                H_q, kv_head, lane_id, group_id, t4,
                reinterpret_cast<__nv_bfloat16 (*)[136]>(smem.u.p2[qp]), Out, gate_ptr
            );
            int p_qp = static_cast<int>((steal_meta >> 2) & 3u);
            cur_target_qp = p_qp;
            cur_t_start   = static_cast<int>((steal_meta >> 5) & 0x1FFFu);
            cur_t_end     = static_cast<int>((steal_meta >> 18) & 0x1FFFu);
            cur_n_sub     = n_sub_in[g * 4 + p_qp];
            int d_mq_e = q_base + p_qp * 2, d_mq_o = d_mq_e + 1;
            cur_ve = (d_mq_e < total_q);
            cur_vo = (d_mq_o < total_q);
            pf2_load_quant_q_fp8(
                Q, d_mq_e, d_mq_o, cur_ve, cur_vo, H_q, kv_head, scale_log2,
                lane_id, group_id, a_r, a_h,
                reinterpret_cast<uint8_t (*)[256]>(smem.u.p2[qp][0]),
                reinterpret_cast<float*>(smem.u.p2[qp][1]),
                q_reg, qs_e, qs_o
            );
#pragma unroll
            for (int d = 0; d < 32; ++d) { acc[d][0] = 0.f; acc[d][1] = 0.f; acc[d][2] = 0.f; acc[d][3] = 0.f; }
            m_e = -INFINITY; l_e = 0.f; o_sc_e = 0.f;
            m_o = -INFINITY; l_o = 0.f; o_sc_o = 0.f;
        }

        if (cur_t_start < cur_t_end && (cur_ve || cur_vo)) {
            const int32_t*  my_sb = sub_blks  + (static_cast<int64_t>(g) * 4 + cur_target_qp) * PF2_MAX_SUB_8;
            const uint16_t* my_sm = sub_masks + (static_cast<int64_t>(g) * 4 + cur_target_qp) * PF2_MAX_SUB_8;

            auto issue_k_half32 = [&](int b4_lane, int off_d, uint8_t (*dst)[128]) __attribute__((always_inline)) {
                const uint8_t* src_c = K_head + off_d + lc_p * 16;
#pragma unroll 4
                for (int p = 0; p < 8; ++p) {
                    int tk = p * 4 + lt_p;
                    int b4 = __shfl_sync(0xffffffffu, b4_lane, tk >> 2);
                    bool v = (b4 >= 0);
                    int64_t koff = v ? (static_cast<int64_t>((b4 << 2) | (tk & 3)) << 8) : 0;
                    pf2_cp_async16_cg(&dst[tk][pf2_swz_b128(tk, lc_p)], v ? (src_c + koff) : src_c, v);
                }
                asm volatile("cp.async.commit_group;\n");
            };
            auto issue_v_half32 = [&](int b4_lane, int off_d4, uint32_t (*dst)[128]) __attribute__((always_inline)) {
                const uint8_t* src_c = V_head + (off_d4 + lane_id) * 16;
#pragma unroll 4
                for (int b = 0; b < 8; ++b) {
                    int b4 = __shfl_sync(0xffffffffu, b4_lane, b);
                    bool v = (b4 >= 0);
                    int64_t voff = v ? (static_cast<int64_t>(b4) << 10) : 0;
                    pf2_cp_async16_cg(&dst[b][pf2_swz_v4_d4(b, lane_id) * 4], v ? (src_c + voff) : src_c, v);
                }
                asm volatile("cp.async.commit_group;\n");
            };
            auto load_tm32 = [&](int ti, int& b4_lane, uint8_t& tm_lane, float& ks_lane, float& vs_lane) __attribute__((always_inline)) {
                int bi = ti * 8 + (lane_id >> 2), o = lane_id & 3;
                if (bi < cur_n_sub) {
                    int btok = __ldg(my_sb + bi);
                    int kp   = btok + o;
                    uint8_t tm = static_cast<uint8_t>((__ldg(my_sm + bi) >> (o * 2)) & 3u);
                    bool v = (btok >= 0 && kp < total_kv4 && tm != 0u);
                    tm_lane = v ? tm : 0u;
                    ks_lane = v ? __ldg(K_s_head + kp) : 0.f;
                    vs_lane = v ? __ldg(V_s_head + kp) : 0.f;
                } else {
                    tm_lane = 0u; ks_lane = 0.f; vs_lane = 0.f;
                }
                int bi_b = ti * 8 + lane_id;
                if (lane_id < 8 && bi_b < cur_n_sub) {
                    int btok = __ldg(my_sb + bi_b);
                    b4_lane = (btok >= 0 && btok < total_kv4) ? (btok >> 2) : -1;
                } else {
                    b4_lane = -1;
                }
            };

            int b4_cur;
            uint8_t tm_cur;
            float ks_cur, vs_cur;
            load_tm32(cur_t_start, b4_cur, tm_cur, ks_cur, vs_cur);
            issue_k_half32(b4_cur, 0,   smem.u.p2[qp][0]);
            issue_k_half32(b4_cur, 128, smem.u.p2[qp][1]);

            uint32_t (*sV_p0)[128] = reinterpret_cast<uint32_t (*)[128]>(smem.u.p2[qp][0]);
            uint32_t (*sV_p1)[128] = reinterpret_cast<uint32_t (*)[128]>(smem.u.p2[qp][1]);

#pragma unroll 1
            for (int ti = cur_t_start; ti < cur_t_end; ++ti) {
                const bool has_nxt = (ti + 1 < cur_t_end);
                uint32_t vm_e = cur_ve ? __ballot_sync(0xffffffffu, (tm_cur & 1u) != 0u) : 0u;
                uint32_t vm_o = cur_vo ? __ballot_sync(0xffffffffu, (tm_cur & 2u) != 0u) : 0u;
                int32_t Si[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

                asm volatile("cp.async.wait_group 1;\n");
                {
                    uint32_t b0, b1;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int ch = k * 2 + b_ld_h;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int kr = j * 8 + b_ld_r;
                            uint32_t ka = smem_u32(&smem.u.p2[qp][0][kr][pf2_swz_b128(kr, ch)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ka));
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+r"(Si[j][0]), "+r"(Si[j][1]), "+r"(Si[j][2]), "+r"(Si[j][3])
                                         : "r"(q_reg[k][0]), "r"(q_reg[k][1]), "r"(q_reg[k][2]), "r"(q_reg[k][3]), "r"(b0), "r"(b1));
                        }
                    }
                }
                issue_v_half32(b4_cur, 0, sV_p0);

                asm volatile("cp.async.wait_group 1;\n");
                {
                    uint32_t b0, b1;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int ch = k * 2 + b_ld_h;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int kr = j * 8 + b_ld_r;
                            uint32_t ka = smem_u32(&smem.u.p2[qp][1][kr][pf2_swz_b128(kr, ch)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ka));
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+r"(Si[j][0]), "+r"(Si[j][1]), "+r"(Si[j][2]), "+r"(Si[j][3])
                                         : "r"(q_reg[4 + k][0]), "r"(q_reg[4 + k][1]), "r"(q_reg[4 + k][2]), "r"(q_reg[4 + k][3]), "r"(b0), "r"(b1));
                        }
                    }
                }
                issue_v_half32(b4_cur, 32, sV_p1);

                float S[4][4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int tk0 = j * 8 + t4 * 2, tk1 = tk0 + 1;
                    float ks0 = __shfl_sync(0xffffffffu, ks_cur, tk0);
                    float ks1 = __shfl_sync(0xffffffffu, ks_cur, tk1);
                    S[j][0] = ((vm_e >> tk0) & 1u) ? (static_cast<float>(Si[j][0]) * (qs_e * ks0)) : -INFINITY;
                    S[j][1] = ((vm_e >> tk1) & 1u) ? (static_cast<float>(Si[j][1]) * (qs_e * ks1)) : -INFINITY;
                    S[j][2] = ((vm_o >> tk0) & 1u) ? (static_cast<float>(Si[j][2]) * (qs_o * ks0)) : -INFINITY;
                    S[j][3] = ((vm_o >> tk1) & 1u) ? (static_cast<float>(Si[j][3]) * (qs_o * ks1)) : -INFINITY;
                }
                uint32_t pr[4];
                float acc_mul_e, acc_mul_o;
                pf2_softmax_pack_fp8_inplace(S, nullptr, vs_cur, lane_id, t4, m_e, l_e, o_sc_e, m_o, l_o, o_sc_o, pr, acc_mul_e, acc_mul_o);

                if (has_nxt) load_tm32(ti + 1, b4_cur, tm_cur, ks_cur, vs_cur);

                asm volatile("cp.async.wait_group 1;\n");
                {
                    uint32_t b0[2], b1[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int swd = pf2_swz_v4_d4(t4, i * 2 + g_hi) * 4 + g_lo;
                        b0[i] = sV_p0[t4][swd];
                        b1[i] = sV_p0[4 + t4][swd];
                        acc[i][0] *= acc_mul_e; acc[i][1] *= acc_mul_e;
                        acc[i][2] *= acc_mul_o; acc[i][3] *= acc_mul_o;
                    }
#pragma unroll
                    for (int d8 = 0; d8 < 16; ++d8) {
                        int s = d8 & 1;
                        if (d8 + 2 < 16) {
                            acc[d8 + 2][0] *= acc_mul_e; acc[d8 + 2][1] *= acc_mul_e;
                            acc[d8 + 2][2] *= acc_mul_o; acc[d8 + 2][3] *= acc_mul_o;
                        }
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[d8][0]), "+f"(acc[d8][1]), "+f"(acc[d8][2]), "+f"(acc[d8][3])
                                     : "r"(pr[0]), "r"(pr[1]), "r"(pr[2]), "r"(pr[3]), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 2 < 16) {
                            int swd = pf2_swz_v4_d4(t4, (d8 + 2) * 2 + g_hi) * 4 + g_lo;
                            b0[s] = sV_p0[t4][swd];
                            b1[s] = sV_p0[4 + t4][swd];
                        }
                    }
                }
                if (has_nxt) issue_k_half32(b4_cur, 0, smem.u.p2[qp][0]);

                if (has_nxt) asm volatile("cp.async.wait_group 1;\n");
                else         asm volatile("cp.async.wait_group 0;\n");
                {
                    uint32_t b0[2], b1[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int swd = pf2_swz_v4_d4(t4, i * 2 + g_hi) * 4 + g_lo;
                        b0[i] = sV_p1[t4][swd];
                        b1[i] = sV_p1[4 + t4][swd];
                        acc[16 + i][0] *= acc_mul_e; acc[16 + i][1] *= acc_mul_e;
                        acc[16 + i][2] *= acc_mul_o; acc[16 + i][3] *= acc_mul_o;
                    }
#pragma unroll
                    for (int d8 = 0; d8 < 16; ++d8) {
                        int s = d8 & 1;
                        if (d8 + 2 < 16) {
                            acc[16 + d8 + 2][0] *= acc_mul_e; acc[16 + d8 + 2][1] *= acc_mul_e;
                            acc[16 + d8 + 2][2] *= acc_mul_o; acc[16 + d8 + 2][3] *= acc_mul_o;
                        }
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[16 + d8][0]), "+f"(acc[16 + d8][1]), "+f"(acc[16 + d8][2]), "+f"(acc[16 + d8][3])
                                     : "r"(pr[0]), "r"(pr[1]), "r"(pr[2]), "r"(pr[3]), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 2 < 16) {
                            int swd = pf2_swz_v4_d4(t4, (d8 + 2) * 2 + g_hi) * 4 + g_lo;
                            b0[s] = sV_p1[t4][swd];
                            b1[s] = sV_p1[4 + t4][swd];
                        }
                    }
                }
                if (has_nxt) issue_k_half32(b4_cur, 128, smem.u.p2[qp][1]);
            }
        }
    }

    const int s_role    = static_cast<int>(steal_meta & 3u);
    const int s_partner = static_cast<int>((steal_meta >> 2) & 3u);
    const int s_pair    = static_cast<int>((steal_meta >> 4) & 1u);
    if (s_role == 2) {
        float sc_e = (l_e > 0.f) ? (o_sc_e / l_e) : 0.f;
        float sc_o = (l_o > 0.f) ? (o_sc_o / l_o) : 0.f;
        if (t4 == 0) {
            smem.ml_exch[s_pair][group_id]     = make_float2(m_e, l_e);
            smem.ml_exch[s_pair][group_id + 8] = make_float2(m_o, l_o);
        }
        __half (*Oh)[256] = reinterpret_cast<__half (*)[256]>(smem.u.p2[qp]);
#pragma unroll
        for (int d8 = 0; d8 < 32; ++d8) {
            *reinterpret_cast<__half2*>(&Oh[group_id][pf2_swz_h(group_id, d8) + t4 * 2]) =
                __floats2half2_rn(acc[d8][0] * sc_e, acc[d8][1] * sc_e);
            *reinterpret_cast<__half2*>(&Oh[group_id + 8][pf2_swz_h(group_id + 8, d8) + t4 * 2]) =
                __floats2half2_rn(acc[d8][2] * sc_o, acc[d8][3] * sc_o);
        }
        pf2_sync_64(s_pair);
        return;
    } else if (s_role == 1) {
        pf2_sync_64(s_pair);
        float2 ml_h_e = smem.ml_exch[s_pair][group_id];
        float2 ml_h_o = smem.ml_exch[s_pair][group_id + 8];
        float me_f = fmaxf(m_e, ml_h_e.x), me_s = (me_f == -INFINITY) ? 0.f : me_f;
        float mo_f = fmaxf(m_o, ml_h_o.x), mo_s = (mo_f == -INFINITY) ? 0.f : mo_f;
        float ed_e = exp2f(m_e - me_s), wh_e = ml_h_e.y * exp2f(ml_h_e.x - me_s);
        float ed_o = exp2f(m_o - mo_s), wh_o = ml_h_o.y * exp2f(ml_h_o.x - mo_s);
        float wd_e = ed_e * o_sc_e;
        float wd_o = ed_o * o_sc_o;
        l_e = l_e * ed_e + wh_e;
        l_o = l_o * ed_o + wh_o;
        o_sc_e = 1.0f;
        o_sc_o = 1.0f;
        const __half (*Oh)[256] = reinterpret_cast<const __half (*)[256]>(smem.u.p2[s_partner]);
#pragma unroll
        for (int d8 = 0; d8 < 32; ++d8) {
            float2 he = __half22float2(*reinterpret_cast<const __half2*>(&Oh[group_id][pf2_swz_h(group_id, d8) + t4 * 2]));
            float2 ho = __half22float2(*reinterpret_cast<const __half2*>(&Oh[group_id + 8][pf2_swz_h(group_id + 8, d8) + t4 * 2]));
            acc[d8][0] = acc[d8][0] * wd_e + he.x * wh_e;
            acc[d8][1] = acc[d8][1] * wd_e + he.y * wh_e;
            acc[d8][2] = acc[d8][2] * wd_o + ho.x * wh_o;
            acc[d8][3] = acc[d8][3] * wd_o + ho.y * wh_o;
        }
    }

    pf2_write_out_bf16_fp8(
        acc, l_e, o_sc_e, l_o, o_sc_o, mq_even, mq_odd, v_even, v_odd,
        H_q, kv_head, lane_id, group_id, t4,
        reinterpret_cast<__nv_bfloat16 (*)[136]>(smem.u.p2[qp]), Out, gate_ptr
    );
}

// Zero-sync per-group fallback kernel: exits in 1 L2 read if g_status[gt >> 3] == 0!
template <bool FP4_KV>
__global__ void __launch_bounds__(256, 3)
qsa_prefill_v24_fallback_paged_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_bf16, const __nv_bfloat16* __restrict__ v_bf16,
    const uint8_t* __restrict__ k_fp4, const uint8_t* __restrict__ k_sf,
    const uint8_t* __restrict__ v_fp4, const uint8_t* __restrict__ v_sf,
    const int32_t* __restrict__ pt_row,
    const int32_t* __restrict__ topk_blocks,
    const int32_t* __restrict__ g_status,
    __nv_bfloat16* __restrict__ out,
    int past_len
) {
    const int gt = blockIdx.x;
    if (__ldg(g_status + (gt >> 3)) == 0) return;

    const int kvh  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int qh   = kvh * 8 + wid;

    const int pos       = past_len + gt;
    const int total_len = pos + 1;

    float q_r[8], o_r[8];
    const __nv_bfloat16* q_ptr = q + (static_cast<int64_t>(gt) * 16 + qh) * 256;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        q_r[r] = __bfloat162float(__ldg(q_ptr + lane + r * 32)) * 0.0625f;
        o_r[r] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ float   sK[8][256];
    __shared__ float   sV[8][256];
    __shared__ int32_t s_phys[8];

    const int32_t* blks       = topk_blocks + static_cast<int64_t>(gt) * 512;
    const int num_full_blocks = total_len >> 2;
    const int tail_start      = num_full_blocks << 2;
    const int tail_cnt        = total_len - tail_start;
    const int total_items     = 2048 + tail_cnt;

    for (int it0 = 0; it0 < total_items; it0 += 8) {
        int cnt = min(8, total_items - it0);
        if (tid < cnt) {
            int idx = it0 + tid;
            if (idx < 2048) {
                int b = __ldg(blks + (idx >> 2));
                s_phys[tid] = (b >= 0 && b < num_full_blocks) ? ((page_to_phys(pt_row, b) << 2) | (idx & 3)) : -1;
            } else {
                int kp = tail_start + (idx - 2048);
                s_phys[tid] = (kp <= pos) ? pos_to_phys(pt_row, kp) : -1;
            }
        }
        __syncthreads();

        for (int j = 0; j < cnt; ++j) {
            int ptok = s_phys[j];
            if (ptok < 0) {
                sK[j][tid] = 0.0f; sV[j][tid] = 0.0f;
            } else if constexpr (!FP4_KV) {
                int64_t base = (static_cast<int64_t>(ptok) * 2 + kvh) * 256 + tid;
                sK[j][tid] = __bfloat162float(__ldg(k_bf16 + base));
                sV[j][tid] = __bfloat162float(__ldg(v_bf16 + base));
            } else {
                int64_t qbase = (static_cast<int64_t>(ptok) * 2 + kvh) * 128 + (tid >> 1);
                int64_t sbase = (static_cast<int64_t>(ptok) * 2 + kvh) * 16 + (tid >> 4);
                uint8_t kb = __ldg(k_fp4 + qbase);
                uint8_t vb = __ldg(v_fp4 + qbase);
                uint8_t kn = (tid & 1) ? (kb >> 4) : (kb & 0xF);
                uint8_t vn = (tid & 1) ? (vb >> 4) : (vb & 0xF);
                sK[j][tid] = e2m1_to_f32(kn) * e4m3_to_f32(__ldg(k_sf + sbase));
                sV[j][tid] = e2m1_to_f32(vn) * e4m3_to_f32(__ldg(v_sf + sbase));
            }
        }
        __syncthreads();

        for (int j = 0; j < cnt; ++j) {
            if (s_phys[j] < 0) continue;
            float dot = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) dot = fmaf(q_r[r], sK[j][lane + r * 32], dot);
            float score   = warp_sum_f32(dot);
            float new_max = fmaxf(m_max, score);
            float exp_old = __expf(m_max - new_max);
            float exp_cur = __expf(score - new_max);
            l_sum = l_sum * exp_old + exp_cur;
#pragma unroll
            for (int r = 0; r < 8; ++r) o_r[r] = fmaf(exp_cur, sV[j][lane + r * 32], o_r[r] * exp_old);
            m_max = new_max;
        }
        __syncthreads();
    }

    const __nv_bfloat16* g_ptr = gate + (static_cast<int64_t>(gt) * 16 + qh) * 256;
    __nv_bfloat16* o_ptr       = out  + (static_cast<int64_t>(gt) * 16 + qh) * 256;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = lane + r * 32;
        float g = sigmoid_f32(__bfloat162float(__ldg(g_ptr + d)));
        o_ptr[d] = __float2bfloat16_rn((o_r[r] * inv_l) * g);
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

bool qsa_indexer_topk512_fp8_tc_sm89(
    const __nv_bfloat16* idx_q_ready,
    const __nv_bfloat16* comp_k_cache,
    const int32_t* page_table_row,
    int32_t* out_topk,
    int T, int past_len,
    QsaPrefillWorkspace& ws,
    cudaStream_t stream,
    const uint8_t* comp_k_fp8,
    const float*   comp_k_s
) {
    static const bool disabled = (std::getenv("MAGNON_NO_IDX_FP8") != nullptr);
    if (disabled || !ws.k_s8 || !ws.v_fp8_t4) return false;
    if (T < 1) return false;
    const bool use_direct_fp8 = (comp_k_fp8 != nullptr && comp_k_s != nullptr);
    if (!use_direct_fp8 && !comp_k_cache) return false;

    const int total_kv        = past_len + T;
    const int max_full_blocks = total_kv >> 2;
    if (max_full_blocks <= 512) return false;
    if (T > QsaPrefillWorkspace::MAX_G8 * 8 || max_full_blocks > QsaPrefillWorkspace::MAX_IDX_BLKS) {
        return false;
    }

    // Alias temporary FP8 indexer buffers inside ws.v_fp8_t4 (128 MiB) and ws.k_s8 (128 MiB):
    //   idx_q_fp8      : T * 512 B (<= 4.0 MiB)
    //   idx_k_fp8      : max_full_blocks * 128 B (<= 32.0 MiB @ 1M ctx)
    //   idx_k_s        : max_full_blocks * 4 B (<= 1.0 MiB @ 1M ctx)
    //   idx_logits_u16 : chunk_q * out_cols * 2 B (<= 128 MiB dynamically sized!)
    uint8_t* idx_q_fp8 = ws.v_fp8_t4;
    size_t   q_bytes   = (static_cast<size_t>(T) * 512 + 255ULL) & ~255ULL;
    uint8_t* idx_k_fp8 = idx_q_fp8 + q_bytes;
    size_t   k_bytes   = (static_cast<size_t>(max_full_blocks) * 128 + 255ULL) & ~255ULL;
    float*   idx_k_s   = reinterpret_cast<float*>(idx_k_fp8 + k_bytes);
    uint16_t* idx_logits_u16 = reinterpret_cast<uint16_t*>(ws.k_s8);

    idx_quant_q_fp8_k<<<T, 128, 0, stream>>>(idx_q_ready, idx_q_fp8, T);
    if (use_direct_fp8) {
        idx_gather_k_fp8_direct_k<<<(max_full_blocks + 15) >> 4, 128, 0, stream>>>(
            comp_k_fp8, comp_k_s, page_table_row, idx_k_fp8, idx_k_s, max_full_blocks
        );
    } else {
        idx_gather_quant_k_fp8_k<<<(max_full_blocks + 3) >> 2, 128, 0, stream>>>(
            comp_k_cache, page_table_row, idx_k_fp8, idx_k_s, max_full_blocks
        );
    }

    constexpr size_t LOGITS_CAP_U16 =
        (static_cast<size_t>(2) * QsaPrefillWorkspace::MAX_KV_TOKENS * 256) / sizeof(uint16_t);
    constexpr int Q_CHUNK_MAX = QsaPrefillWorkspace::IDX_Q_CHUNK;
    for (int q_start = 0; q_start < T; ) {
        int rem_q     = T - q_start;
        int est_b     = std::min(max_full_blocks, (past_len + q_start + std::min(Q_CHUNK_MAX, rem_q)) >> 2);
        int est_cols  = std::max(8, (est_b + 7) & ~7);
        int max_q_fit = static_cast<int>(LOGITS_CAP_U16 / static_cast<size_t>(est_cols));
        max_q_fit     = std::max(32, (max_q_fit / 32) * 32);
        int chunk_q   = std::min(rem_q, std::min(Q_CHUNK_MAX, max_q_fit));

        int max_b_chunk = (past_len + q_start + chunk_q) >> 2;
        if (max_b_chunk > max_full_blocks) max_b_chunk = max_full_blocks;
        int out_cols    = (max_b_chunk + 7) & ~7;

        int q_ctas = (chunk_q + 31) >> 5;
        int key_splits = 1;
        if (max_b_chunk > 512 && q_ctas < 64) {
            int max_tiles = (max_b_chunk + 63) >> 6;
            key_splits = std::min(128, std::max(1, 128 / std::max(1, q_ctas)));
            key_splits = std::min(key_splits, std::max(1, max_tiles / 4));
        }

        if (max_b_chunk > 512) {
            dim3 sgrid(q_ctas, key_splits);
            idx_mqa_score_fp8_u16_k<<<sgrid, 256, 0, stream>>>(
                idx_q_fp8 + static_cast<int64_t>(q_start) * 512,
                idx_k_fp8, idx_k_s, idx_logits_u16,
                chunk_q, max_b_chunk, out_cols,
                past_len + q_start, key_splits
            );
        }
        idx_radix_topk512_u16_k<<<chunk_q, 256, 0, stream>>>(
            idx_logits_u16, out_topk, chunk_q, out_cols, q_start, past_len
        );
        q_start += chunk_q;
    }
    return true;
}

bool qsa_attn_prefill_v24_paged_sm89(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
    const uint8_t* k_fp4, const uint8_t* k_sf,
    const uint8_t* v_fp4, const uint8_t* v_sf,
    const int32_t* page_table_row,
    const int32_t* topk_blocks,
    __nv_bfloat16* out,
    int T, int past_len, bool is_bf16_kv,
    QsaPrefillWorkspace& ws,
    cudaStream_t stream
) {
    static const bool disabled = (std::getenv("MAGNON_NO_QSA_PF_V24") != nullptr);
    if (disabled || !topk_blocks || !ws.k_s8 || !ws.v_fp8_t4) return false;
    if (T < 64) return false;

    const int total_kv  = past_len + T;
    const int num_blks4 = (total_kv + 3) >> 2;
    const int total_kv4 = num_blks4 << 2;
    const int num_g8    = (T + 7) >> 3;
    if (total_kv4 > QsaPrefillWorkspace::MAX_KV_TOKENS || num_g8 > ws.cap_g8) {
        return false;
    }

    static bool g_cfg_done = false;
    if (!g_cfg_done) {
        cudaFuncSetAttribute(qsa_sched_bq8_blocks_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 4096 * 8);
        cudaFuncSetAttribute(sm89_qsa_prefill_v24_bq8_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(PF2Smem8FP8)));
        cudaFuncSetAttribute(sm89_qsa_prefill_v24_bq8_fp8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        g_cfg_done = true;
    }

    // 1. Block-native BQ=8 scheduler + fused 32 KB active-block bitmask + LPT 64-bucket load balance sort
    static const bool no_active_mask =
        (std::getenv("MAGNON_NO_V24_ACTIVE_MASK") != nullptr && std::atoi(std::getenv("MAGNON_NO_V24_ACTIVE_MASK")) != 0);
    uint32_t* active_bm = (!no_active_mask && ws.active_bitmap != nullptr) ? ws.active_bitmap : nullptr;
    if (active_bm != nullptr) {
        const int bm_words = (num_blks4 + 31) >> 5;
        cudaMemsetAsync(active_bm, 0, static_cast<size_t>(bm_words) * sizeof(uint32_t), stream);
    }
    qsa_sched_bq8_blocks_k<<<num_g8, 256, 4096 * 8, stream>>>(
        topk_blocks,
        ws.sh_blks, ws.sh_masks, ws.n_sh,
        ws.sub_blks, ws.sub_masks, ws.n_sub,
        ws.g_status, ws.g_work,
        active_bm,
        T, past_len
    );
    qsa_sort_lpt64_v2_k<<<1, 256, 0, stream>>>(ws.g_work, ws.g_order, num_g8);

    // 2. Gather paged KV -> Contiguous FWHT-INT8 K + Pre-transposed-4 FP8 V (active blocks ONLY when active_bm != nullptr!)
    const int total_blks = num_blks4 * 2;
    if (is_bf16_kv) {
        qsa_dequant_kv_fp8_t4_paged_k<false><<<(total_blks + 3) >> 2, 256, 0, stream>>>(
            k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
            page_table_row, active_bm, ws.k_s8, ws.v_fp8_t4, ws.k_s, ws.v_s, total_kv, num_blks4
        );
    } else {
        qsa_dequant_kv_fp8_t4_paged_k<true><<<(total_blks + 3) >> 2, 256, 0, stream>>>(
            nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
            page_table_row, active_bm, ws.k_s8, ws.v_fp8_t4, ws.k_s, ws.v_s, total_kv, num_blks4
        );
    }

    // 3. Main Zero-Transpose 1-Barrier FWHT-INT8/FP8 QSA Prefill Kernel (2 CTAs/SM)
    const float scale_log2 = 0.0625f * LOG2E;
    dim3 attn_grid = (total_kv4 > 73728) ? dim3(num_g8, 2) : dim3(num_g8 * 2, 1);
    sm89_qsa_prefill_v24_bq8_fp8_kernel<<<attn_grid, 128, sizeof(PF2Smem8FP8), stream>>>(
        q, gate, ws.k_s8, ws.v_fp8_t4, ws.k_s, ws.v_s,
        ws.sh_blks, ws.sh_masks, ws.n_sh,
        ws.sub_blks, ws.sub_masks, ws.n_sub,
        ws.g_status, ws.g_order,
        out, T, total_kv4, scale_log2, num_g8
    );

    // 4. Zero-sync per-group exact fallback for rare overflow groups (g_status[g] != 0)
    if (is_bf16_kv) {
        qsa_prefill_v24_fallback_paged_k<false><<<dim3(T, 2), 256, 0, stream>>>(
            q, gate, k_bf16, v_bf16, nullptr, nullptr, nullptr, nullptr,
            page_table_row, topk_blocks, ws.g_status, out, past_len
        );
    } else {
        qsa_prefill_v24_fallback_paged_k<true><<<dim3(T, 2), 256, 0, stream>>>(
            q, gate, nullptr, nullptr, k_fp4, k_sf, v_fp4, v_sf,
            page_table_row, topk_blocks, ws.g_status, out, past_len
        );
    }
    return true;
}

} // namespace magnon::sm89
