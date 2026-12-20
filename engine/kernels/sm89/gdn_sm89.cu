// Magnon SM89 GDN Kernels — FlashQLA v3 Chunked TC Prefill + ReplaySSM v8 + FP32 Batched Verify/Commit
// Pure CUDA/PTX, Zero PyTorch, Zero Spill!

#include "magnon/kernels/gdn_sm89.hpp"
#include "magnon/kernels/tree_verify_sm89.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace magnon::sm89 {
namespace {

static constexpr int MAX_S = 8;
static constexpr int MAX_L = GdnWorkspace::MAX_CACHE_LEN;
static constexpr int BT    = GdnWorkspace::BT;
static constexpr int DK    = GdnWorkspace::DK;
static constexpr int DV    = GdnWorkspace::DV;
static constexpr int BDV   = 32;
static constexpr int K_STRIDE = 128;
static constexpr int S_STRIDE = 32;

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f32(float x)    { return x * sigmoid_f32(x); }
__device__ __forceinline__ float softplus_f32(float x) { return (x > 20.0f) ? x : __logf(1.0f + __expf(x)); }

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int swiz_k(int row, int col) {
    return row * 128 + (col ^ ((row & 7) << 3));
}
__device__ __forceinline__ int swiz_s(int row, int col) {
    return row * 32 + (col ^ (((row >> 1) & 3) << 3));
}
__device__ __forceinline__ int swz128_bf16(int row, int col8) {
    return (row << 7) | ((col8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ uint4 ldcs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void stcs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ void cp_async_16B(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = smem_u32(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_16B_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = smem_u32(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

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

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem) {
    uint32_t addr = smem_u32(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem) {
    uint32_t addr = smem_u32(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_scan_incl(float v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

// ============================================================================
// PART 1: FlashQLA v3 SM89 Tensor Core Chunked GDN Prefill (BF16 & FP32 State)
// ============================================================================
__device__ __forceinline__ void ldmatrix_A_row_K(
    const __nv_bfloat16* smem, int row_base, int k_base, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    int r = row_base + (lane & 15);
    int c = k_base + ((lane >> 4) << 3);
    uint32_t addr = smem_u32(smem + swiz_k(r, c));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_B2_rowN_K(
    const __nv_bfloat16* smem, int n_base, int k_base, int lane,
    uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11
) {
    int n = n_base + ((lane >> 4) << 3) + (lane & 7);
    int k = k_base + (((lane >> 3) & 1) << 3);
    uint32_t addr = smem_u32(smem + swiz_k(n, k));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_B2_rowK_K(
    const __nv_bfloat16* smem, int n_base, int k_base, int lane,
    uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11
) {
    int k = k_base + (((lane >> 3) & 1) << 3) + (lane & 7);
    int n = n_base + ((lane >> 4) << 3);
    uint32_t addr = smem_u32(smem + swiz_k(k, n));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_A_row_S(
    const __nv_bfloat16* smem, int row_base, int k_base, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    int r = row_base + (lane & 15);
    int c = k_base + ((lane >> 4) << 3);
    uint32_t addr = smem_u32(smem + swiz_s(r, c));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_A_col_S(
    const __nv_bfloat16* smem, int row_base, int k_base, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    int k = k_base + ((lane >> 4) << 3) + (lane & 7);
    int r = row_base + (((lane >> 3) & 1) << 3);
    uint32_t addr = smem_u32(smem + swiz_s(k, r));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_B2_rowK_S(
    const __nv_bfloat16* smem, int n_base, int k_base, int lane,
    uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11
) {
    int k = k_base + (((lane >> 3) & 1) << 3) + (lane & 7);
    int n = n_base + ((lane >> 4) << 3);
    uint32_t addr = smem_u32(smem + swiz_s(k, n));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
}

__device__ __forceinline__ void async_load_32x128_swiz(
    const __nv_bfloat16* __restrict__ src, int64_t row_stride,
    int L, __nv_bfloat16* smem, int tid
) {
    int col8 = (tid & 15) * 8;
    int r_base = tid >> 4;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r = r_base + it * 8;
        int src_bytes = (r < L) ? 16 : 0;
        const __nv_bfloat16* gptr = (r < L) ? (src + static_cast<int64_t>(r) * row_stride + col8) : src;
        cp_async_16B_z(smem + swiz_k(r, col8), gptr, src_bytes);
    }
}
__device__ __forceinline__ void async_load_32x32_swiz(
    const __nv_bfloat16* __restrict__ src, int64_t row_stride,
    int L, __nv_bfloat16* smem, int tid
) {
    int r = tid >> 2;
    int col8 = (tid & 3) * 8;
    int src_bytes = (r < L) ? 16 : 0;
    const __nv_bfloat16* gptr = (r < L) ? (src + static_cast<int64_t>(r) * row_stride + col8) : src;
    cp_async_16B_z(smem + swiz_s(r, col8), gptr, src_bytes);
}

__global__ void gdn_pf_prep_g_beta_k(
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ g_out,
    __nv_bfloat16* __restrict__ beta_out,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 32) return;
    int hv = idx & 31;
    float alog_exp = expf(__bfloat162float(A_log[hv]));
    float dtb      = __bfloat162float(dt_bias[hv]);
    float av = __bfloat162float(a_in[idx]);
    float bv = __bfloat162float(b_in[idx]);
    float x  = av + dtb;
    float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
    g_out[idx] = -alog_exp * sp;
    beta_out[idx] = __float2bfloat16_rn(1.0f / (1.0f + expf(-bv)));
}

__global__ void sm89_qk_l2norm_inplace_k(
    __nv_bfloat16* __restrict__ Q_io,
    __nv_bfloat16* __restrict__ K_io,
    int64_t total_rows
) {
    int row_idx = blockIdx.x * 16 + (threadIdx.x >> 4);
    int sub = threadIdx.x & 15;
    int is_k = blockIdx.y;
    if (row_idx >= total_rows) return;
    __nv_bfloat16* ptr = (is_k ? K_io : Q_io) + static_cast<int64_t>(row_idx) * 128 + sub * 8;
    uint4 v = *reinterpret_cast<const uint4*>(ptr);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
    float sq = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y + f2.x*f2.x + f2.y*f2.y + f3.x*f3.x + f3.y*f3.y;
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    float inv = rsqrtf(sq + 1e-6f);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(f0.x * inv, f0.y * inv);
    op[1] = __floats2bfloat162_rn(f1.x * inv, f1.y * inv);
    op[2] = __floats2bfloat162_rn(f2.x * inv, f2.y * inv);
    op[3] = __floats2bfloat162_rn(f3.x * inv, f3.y * inv);
    *reinterpret_cast<uint4*>(ptr) = ov;
}

__global__ void sm89_flashqla_kkt_solve_32_k(
    const __nv_bfloat16* __restrict__ K_ptr,
    const float* __restrict__ g_ptr,
    const __nv_bfloat16* __restrict__ beta_ptr,
    __nv_bfloat16* __restrict__ Ar_out,
    float* __restrict__ g_cs_out,
    float* __restrict__ chunk_g_sum_out,
    int T
) {
    constexpr int H = 32, Hg = 16;
    int c_glob = blockIdx.x;
    int hv = blockIdx.y;
    int hk = hv >> 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int64_t base = static_cast<int64_t>(c_glob) * BT;
    int L = static_cast<int>(min(static_cast<int64_t>(BT), static_cast<int64_t>(T) - base));

    __shared__ __align__(16) __nv_bfloat16 smem_K[BT * K_STRIDE];
    __shared__ float smem_b[BT];
    __shared__ __align__(16) float smem_A[BT][40];
    __shared__ float smem_Linv[2][16][17];
    __shared__ float smem_T[16][17];

    async_load_32x128_swiz(K_ptr + (base * Hg + hk) * DK, static_cast<int64_t>(Hg) * DK, L, smem_K, tid);
    cp_async_commit();

    if (warp_id == 0) {
        float gv = (lane < L) ? g_ptr[(base + lane) * H + hv] : 0.0f;
        float bv = (lane < L) ? __bfloat162float(beta_ptr[(base + lane) * H + hv]) : 0.0f;
        smem_b[lane] = bv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xffffffffu, gv, off);
            if (lane >= off) gv += up;
        }
        if (lane < L) g_cs_out[(base + lane) * H + hv] = gv;
        if (lane == L - 1 && chunk_g_sum_out != nullptr) {
            chunk_g_sum_out[static_cast<int64_t>(c_glob) * H + hv] = gv;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    int wm = (warp_id >> 1) * 16;
    int wn = (warp_id & 1) * 16;
    float d0[2] = {0, 0}, d1[2] = {0, 0}, d2[2] = {0, 0}, d3[2] = {0, 0};
#pragma unroll
    for (int kk = 0; kk < DK; kk += 16) {
        uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
        ldmatrix_A_row_K(smem_K, wm, kk, lane, a0, a1, a2, a3);
        ldmatrix_B2_rowN_K(smem_K, wn, kk, lane, b00, b01, b10, b11);
        mma_m16n8k16_bf16(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_bf16(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b10, b11);
    }

    int r0 = wm + (lane >> 2);
    int r1 = r0 + 8;
    float br0 = smem_b[r0], br1 = smem_b[r1];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int c0 = wn + ni * 8 + ((lane & 3) << 1);
        int c1 = c0 + 1;
        *reinterpret_cast<float2*>(&smem_A[r0][c0]) = make_float2(
            (r0 > c0) ? (d0[ni] * br0) : ((r0 == c0) ? 1.0f : 0.0f),
            (r0 > c1) ? (d1[ni] * br0) : ((r0 == c1) ? 1.0f : 0.0f)
        );
        *reinterpret_cast<float2*>(&smem_A[r1][c0]) = make_float2(
            (r1 > c0) ? (d2[ni] * br1) : ((r1 == c0) ? 1.0f : 0.0f),
            (r1 > c1) ? (d3[ni] * br1) : ((r1 == c1) ? 1.0f : 0.0f)
        );
    }
    __syncthreads();

    if (warp_id < 2) {
        int blk = warp_id, off = blk * 16;
        if (lane < 16) {
#pragma unroll
            for (int r = 0; r < 16; ++r) smem_Linv[blk][r][lane] = (r == lane) ? 1.0f : 0.0f;
        }
        __syncwarp();
        for (int r = 1; r < 16; ++r) {
            if (lane < r) {
                float sum = 0.0f;
                for (int k = lane; k < r; ++k) sum -= smem_A[off + r][off + k] * smem_Linv[blk][k][lane];
                smem_Linv[blk][r][lane] = sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 4, c = idx & 15;
        float s = 0.0f;
        for (int k = 0; k <= r; ++k) s -= smem_Linv[1][r][k] * smem_A[16 + k][c];
        smem_T[r][c] = s;
    }
    __syncthreads();

    __nv_bfloat16* out_base = Ar_out + (static_cast<int64_t>(c_glob) * H + hv) * (BT * BT);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 5, c = idx & 31;
        out_base[r * BT + c] = __float2bfloat16_rn((c < 16) ? smem_Linv[0][r][c] : 0.0f);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 4, c = idx & 15;
        out_base[(16 + r) * BT + (16 + c)] = __float2bfloat16_rn(smem_Linv[1][r][c]);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 4, c = idx & 15;
        float s = 0.0f;
        for (int k = c; k < 16; ++k) s += smem_T[r][k] * smem_Linv[0][k][c];
        out_base[(16 + r) * BT + c] = __float2bfloat16_rn(s);
    }
}

struct FusedSmemV3 {
    __align__(16) __nv_bfloat16 Q[2][BT * K_STRIDE];
    __align__(16) __nv_bfloat16 K[2][BT * K_STRIDE];
    __align__(16) __nv_bfloat16 V[2][BT * S_STRIDE];
    __align__(16) __nv_bfloat16 S[BDV * K_STRIDE];
    __align__(16) __nv_bfloat16 Ar[2][BT * S_STRIDE];
    float g[2][BT];
    float gexp[2][BT];
    float grev[2][BT];
    float b[2][BT];
};

template <bool SSM_FP32>
__global__ void __launch_bounds__(128, 2) sm89_flashqla_fused_fwd_32_k(
    const __nv_bfloat16* __restrict__ Q_ptr,
    const __nv_bfloat16* __restrict__ K_ptr,
    const __nv_bfloat16* __restrict__ V_ptr,
    const __nv_bfloat16* __restrict__ Ar_ptr,
    const float* __restrict__ g_cs_ptr,
    const float* __restrict__ chunk_g_sum_ptr,
    const __nv_bfloat16* __restrict__ beta_ptr,
    void* __restrict__ state_pool_layer,
    int32_t mamba_slot,
    __nv_bfloat16* __restrict__ O_ptr,
    int T,
    float scale,
    int P_slices
) {
    constexpr int H = 32, Hg = 16;
    extern __shared__ char smem_raw[];
    FusedSmemV3& sm = *reinterpret_cast<FusedSmemV3*>(smem_raw);

    int bv = blockIdx.x;
    int hv = blockIdx.y;
    int p  = blockIdx.z;
    int hk = hv >> 1;
    int dv_base = bv * BDV;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    if (T <= 0) return;
    int num_chunks = (T + BT - 1) / BT;

    int c_run_start = 0;
    int c_out_start = 0;
    int c_end = num_chunks;
    bool load_h0 = true;
    bool store_ht = true;

    if (P_slices > 1 && num_chunks >= P_slices * 24 && chunk_g_sum_ptr != nullptr) {
        int chunks_per_p = (num_chunks + P_slices - 1) / P_slices;
        int my_out_s = p * chunks_per_p;
        int my_out_e = min(num_chunks, (p + 1) * chunks_per_p);
        bool all_ok = true;
        int my_warmup = 0;
        for (int k = 1; k < P_slices; ++k) {
            int bnd = k * chunks_per_p;
            if (bnd >= num_chunks) break;
            float acc_g = 0.0f;
            int w = 0;
            bool ok_k = false;
            int max_w = min(24, bnd);
            for (; w < max_w; ++w) {
                acc_g += chunk_g_sum_ptr[static_cast<int64_t>(bnd - 1 - w) * H + hv];
                if (acc_g < -14.0f) { ok_k = true; w += 1; break; }
            }
            if (!ok_k) { all_ok = false; break; }
            if (k == p) my_warmup = w;
        }
        if (all_ok) {
            if (my_out_s >= num_chunks) return;
            c_out_start = my_out_s;
            c_end = my_out_e;
            c_run_start = (p == 0) ? 0 : (my_out_s - my_warmup);
            load_h0 = (p == 0);
            store_ht = (my_out_e == num_chunks);
        } else {
            if (p > 0) return;
        }
    } else {
        if (p > 0) return;
    }

    const int64_t head_off = (static_cast<int64_t>(mamba_slot) * H + hv) * DV * DK;

    auto prefetch_chunk = [&](int ci, int stage, bool need_q) {
        int64_t base = static_cast<int64_t>(ci) * BT;
        int L = static_cast<int>(min(static_cast<int64_t>(BT), static_cast<int64_t>(T) - base));
        if (need_q) async_load_32x128_swiz(Q_ptr + (base * Hg + hk) * DK, static_cast<int64_t>(Hg) * DK, L, sm.Q[stage], tid);
        async_load_32x128_swiz(K_ptr + (base * Hg + hk) * DK, static_cast<int64_t>(Hg) * DK, L, sm.K[stage], tid);
        async_load_32x32_swiz(V_ptr + (base * H + hv) * DV + dv_base, static_cast<int64_t>(H) * DV, L, sm.V[stage], tid);
        {
            const __nv_bfloat16* ar_g = Ar_ptr + (static_cast<int64_t>(ci) * H + hv) * (BT * BT);
            int r = tid >> 2, col8 = (tid & 3) * 8;
            cp_async_16B(sm.Ar[stage] + swiz_s(r, col8), ar_g + r * BT + col8);
        }
        cp_async_commit();
        if (warp_id == 0) {
            float gv = (lane < L) ? g_cs_ptr[(base + lane) * H + hv] : 0.0f;
            float bv = (lane < L) ? __bfloat162float(beta_ptr[(base + lane) * H + hv]) : 0.0f;
            float g_last = __shfl_sync(0xffffffffu, gv, L - 1);
            sm.g[stage][lane] = gv;
            sm.b[stage][lane] = bv;
            sm.gexp[stage][lane] = (lane < L) ? __expf(gv) : 0.0f;
            sm.grev[stage][lane] = (lane < L) ? __expf(g_last - gv) : 0.0f;
        }
    };

    prefetch_chunk(c_run_start, 0, c_run_start >= c_out_start);

    float S_reg[2][4][4];
    int wk_base = warp_id * 32;
    if (load_h0) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int sr0 = dv_base + mi * 16 + (lane >> 2);
            int sr1 = sr0 + 8;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int sc0 = wk_base + ni * 8 + ((lane & 3) << 1);
                if constexpr (SSM_FP32) {
                    const float* hp = reinterpret_cast<const float*>(state_pool_layer) + head_off;
                    float2 f0 = *reinterpret_cast<const float2*>(hp + sr0 * DK + sc0);
                    float2 f1 = *reinterpret_cast<const float2*>(hp + sr1 * DK + sc0);
                    S_reg[mi][ni][0] = f0.x; S_reg[mi][ni][1] = f0.y;
                    S_reg[mi][ni][2] = f1.x; S_reg[mi][ni][3] = f1.y;
                } else {
                    const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(state_pool_layer) + head_off;
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hp + sr0 * DK + sc0));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hp + sr1 * DK + sc0));
                    S_reg[mi][ni][0] = f0.x; S_reg[mi][ni][1] = f0.y;
                    S_reg[mi][ni][2] = f1.x; S_reg[mi][ni][3] = f1.y;
                }
            }
        }
    } else {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                S_reg[mi][ni][0] = S_reg[mi][ni][1] = S_reg[mi][ni][2] = S_reg[mi][ni][3] = 0.0f;
    }

    int wm = (warp_id >> 1) * 16;
    int wn = (warp_id & 1) * 16;
    int r0 = wm + (lane >> 2);
    int r1 = r0 + 8;
    __nv_bfloat16* sm_Pg = sm.S;
    __nv_bfloat16* sm_Vn = sm.S + BT * S_STRIDE;

    for (int ci = c_run_start; ci < c_end; ++ci) {
        int cur = (ci - c_run_start) & 1;
        int nxt = cur ^ 1;
        bool emit_o = (ci >= c_out_start);
        int64_t base = static_cast<int64_t>(ci) * BT;
        int L = static_cast<int>(min(static_cast<int64_t>(BT), static_cast<int64_t>(T) - base));

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int sr0 = mi * 16 + (lane >> 2);
            int sr1 = sr0 + 8;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int sc0 = wk_base + ni * 8 + ((lane & 3) << 1);
                *reinterpret_cast<__nv_bfloat162*>(sm.S + swiz_k(sr0, sc0)) = __floats2bfloat162_rn(S_reg[mi][ni][0], S_reg[mi][ni][1]);
                *reinterpret_cast<__nv_bfloat162*>(sm.S + swiz_k(sr1, sc0)) = __floats2bfloat162_rn(S_reg[mi][ni][2], S_reg[mi][ni][3]);
            }
        }

        if (ci + 1 < c_end) {
            prefetch_chunk(ci + 1, nxt, (ci + 1) >= c_out_start);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = tid + it * 128;
            int i = idx >> 5, j = idx & 31;
            int sp = swiz_s(i, j);
            float val = 0.0f;
            if (i < L && j <= i) {
                val = __bfloat162float(sm.Ar[cur][sp]) * __expf(sm.g[cur][i] - sm.g[cur][j]) * sm.b[cur][j];
            }
            sm.Ar[cur][sp] = __float2bfloat16_rn(val);
        }

        float u0[2]={0,0}, u1[2]={0,0}, u2[2]={0,0}, u3[2]={0,0};
        float p0[2]={0,0}, p1[2]={0,0}, p2[2]={0,0}, p3[2]={0,0};
        float o0[2]={0,0}, o1[2]={0,0}, o2[2]={0,0}, o3[2]={0,0};
        if (emit_o) {
#pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                uint32_t ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
                uint32_t sb00, sb01, sb10, sb11, kb00, kb01, kb10, kb11;
                ldmatrix_A_row_K(sm.K[cur], wm, kk, lane, ka0, ka1, ka2, ka3);
                ldmatrix_B2_rowN_K(sm.S, wn, kk, lane, sb00, sb01, sb10, sb11);
                mma_m16n8k16_bf16(u0[0], u1[0], u2[0], u3[0], ka0, ka1, ka2, ka3, sb00, sb01);
                mma_m16n8k16_bf16(u0[1], u1[1], u2[1], u3[1], ka0, ka1, ka2, ka3, sb10, sb11);
                ldmatrix_A_row_K(sm.Q[cur], wm, kk, lane, qa0, qa1, qa2, qa3);
                mma_m16n8k16_bf16(o0[0], o1[0], o2[0], o3[0], qa0, qa1, qa2, qa3, sb00, sb01);
                mma_m16n8k16_bf16(o0[1], o1[1], o2[1], o3[1], qa0, qa1, qa2, qa3, sb10, sb11);
                ldmatrix_B2_rowN_K(sm.K[cur], wn, kk, lane, kb00, kb01, kb10, kb11);
                mma_m16n8k16_bf16(p0[0], p1[0], p2[0], p3[0], qa0, qa1, qa2, qa3, kb00, kb01);
                mma_m16n8k16_bf16(p0[1], p1[1], p2[1], p3[1], qa0, qa1, qa2, qa3, kb10, kb11);
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                uint32_t ka0, ka1, ka2, ka3, sb00, sb01, sb10, sb11;
                ldmatrix_A_row_K(sm.K[cur], wm, kk, lane, ka0, ka1, ka2, ka3);
                ldmatrix_B2_rowN_K(sm.S, wn, kk, lane, sb00, sb01, sb10, sb11);
                mma_m16n8k16_bf16(u0[0], u1[0], u2[0], u3[0], ka0, ka1, ka2, ka3, sb00, sb01);
                mma_m16n8k16_bf16(u0[1], u1[1], u2[1], u3[1], ka0, ka1, ka2, ka3, sb10, sb11);
            }
        }
        __syncthreads();

        float ge0 = sm.gexp[cur][r0], ge1 = sm.gexp[cur][r1];
        float gi0 = sm.g[cur][r0], gi1 = sm.g[cur][r1];
        float sge0 = scale * ge0, sge1 = scale * ge1;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = wn + ni * 8 + ((lane & 3) << 1);
            int c1 = c0 + 1;
            float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm.V[cur] + swiz_s(r0, c0)));
            float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm.V[cur] + swiz_s(r1, c0)));
            *reinterpret_cast<__nv_bfloat162*>(sm.V[cur] + swiz_s(r0, c0)) = __floats2bfloat162_rn(vf0.x - ge0 * u0[ni], vf0.y - ge0 * u1[ni]);
            *reinterpret_cast<__nv_bfloat162*>(sm.V[cur] + swiz_s(r1, c0)) = __floats2bfloat162_rn(vf1.x - ge1 * u2[ni], vf1.y - ge1 * u3[ni]);
            if (emit_o) {
                float gc0 = sm.g[cur][c0], gc1 = sm.g[cur][c1];
                float pg00 = (r0 >= c0 && r0 < L) ? (p0[ni] * scale * __expf(gi0 - gc0)) : 0.0f;
                float pg01 = (r0 >= c1 && r0 < L) ? (p1[ni] * scale * __expf(gi0 - gc1)) : 0.0f;
                float pg10 = (r1 >= c0 && r1 < L) ? (p2[ni] * scale * __expf(gi1 - gc0)) : 0.0f;
                float pg11 = (r1 >= c1 && r1 < L) ? (p3[ni] * scale * __expf(gi1 - gc1)) : 0.0f;
                *reinterpret_cast<__nv_bfloat162*>(sm_Pg + swiz_s(r0, c0)) = __floats2bfloat162_rn(pg00, pg01);
                *reinterpret_cast<__nv_bfloat162*>(sm_Pg + swiz_s(r1, c0)) = __floats2bfloat162_rn(pg10, pg11);
                o0[ni] *= sge0; o1[ni] *= sge0;
                o2[ni] *= sge1; o3[ni] *= sge1;
            }
        }
        __syncthreads();

        float vd0[2]={0,0}, vd1[2]={0,0}, vd2[2]={0,0}, vd3[2]={0,0};
#pragma unroll
        for (int kk = 0; kk < BT; kk += 16) {
            uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
            ldmatrix_A_row_S(sm.Ar[cur], wm, kk, lane, a0, a1, a2, a3);
            ldmatrix_B2_rowK_S(sm.V[cur], wn, kk, lane, b00, b01, b10, b11);
            mma_m16n8k16_bf16(vd0[0], vd1[0], vd2[0], vd3[0], a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_bf16(vd0[1], vd1[1], vd2[1], vd3[1], a0, a1, a2, a3, b10, b11);
        }
        __syncthreads();

        float gr0 = sm.grev[cur][r0], gr1 = sm.grev[cur][r1];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = wn + ni * 8 + ((lane & 3) << 1);
            if (emit_o) {
                *reinterpret_cast<__nv_bfloat162*>(sm.V[cur] + swiz_s(r0, c0)) = __floats2bfloat162_rn(vd0[ni], vd1[ni]);
                *reinterpret_cast<__nv_bfloat162*>(sm.V[cur] + swiz_s(r1, c0)) = __floats2bfloat162_rn(vd2[ni], vd3[ni]);
            }
            *reinterpret_cast<__nv_bfloat162*>(sm_Vn + swiz_s(r0, c0)) = __floats2bfloat162_rn(vd0[ni] * gr0, vd1[ni] * gr0);
            *reinterpret_cast<__nv_bfloat162*>(sm_Vn + swiz_s(r1, c0)) = __floats2bfloat162_rn(vd2[ni] * gr1, vd3[ni] * gr1);
        }
        __syncthreads();

        if (emit_o) {
#pragma unroll
            for (int kk = 0; kk < BT; kk += 16) {
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                ldmatrix_A_row_S(sm_Pg, wm, kk, lane, a0, a1, a2, a3);
                ldmatrix_B2_rowK_S(sm.V[cur], wn, kk, lane, b00, b01, b10, b11);
                mma_m16n8k16_bf16(o0[0], o1[0], o2[0], o3[0], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o0[1], o1[1], o2[1], o3[1], a0, a1, a2, a3, b10, b11);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c0 = wn + ni * 8 + ((lane & 3) << 1);
                if (r0 < L) *reinterpret_cast<__nv_bfloat162*>(O_ptr + ((base + r0) * H + hv) * DV + dv_base + c0) = __floats2bfloat162_rn(o0[ni], o1[ni]);
                if (r1 < L) *reinterpret_cast<__nv_bfloat162*>(O_ptr + ((base + r1) * H + hv) * DV + dv_base + c0) = __floats2bfloat162_rn(o2[ni], o3[ni]);
            }
        }

        float decay = sm.gexp[cur][L - 1];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                S_reg[mi][ni][0] *= decay; S_reg[mi][ni][1] *= decay;
                S_reg[mi][ni][2] *= decay; S_reg[mi][ni][3] *= decay;
            }
#pragma unroll
        for (int kk = 0; kk < BT; kk += 16) {
            uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
            ldmatrix_A_col_S(sm_Vn, 0,  kk, lane, a00, a01, a02, a03);
            ldmatrix_A_col_S(sm_Vn, 16, kk, lane, a10, a11, a12, a13);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b00, b01, b10, b11;
                ldmatrix_B2_rowK_K(sm.K[cur], wk_base + np * 16, kk, lane, b00, b01, b10, b11);
                mma_m16n8k16_bf16(S_reg[0][np*2+0][0], S_reg[0][np*2+0][1], S_reg[0][np*2+0][2], S_reg[0][np*2+0][3], a00, a01, a02, a03, b00, b01);
                mma_m16n8k16_bf16(S_reg[0][np*2+1][0], S_reg[0][np*2+1][1], S_reg[0][np*2+1][2], S_reg[0][np*2+1][3], a00, a01, a02, a03, b10, b11);
                mma_m16n8k16_bf16(S_reg[1][np*2+0][0], S_reg[1][np*2+0][1], S_reg[1][np*2+0][2], S_reg[1][np*2+0][3], a10, a11, a12, a13, b00, b01);
                mma_m16n8k16_bf16(S_reg[1][np*2+1][0], S_reg[1][np*2+1][1], S_reg[1][np*2+1][2], S_reg[1][np*2+1][3], a10, a11, a12, a13, b10, b11);
            }
        }
        __syncthreads();
    }

    if (store_ht) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int sr0 = dv_base + mi * 16 + (lane >> 2);
            int sr1 = sr0 + 8;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int sc0 = wk_base + ni * 8 + ((lane & 3) << 1);
                if constexpr (SSM_FP32) {
                    float* hp = reinterpret_cast<float*>(state_pool_layer) + head_off;
                    *reinterpret_cast<float2*>(hp + sr0 * DK + sc0) = make_float2(S_reg[mi][ni][0], S_reg[mi][ni][1]);
                    *reinterpret_cast<float2*>(hp + sr1 * DK + sc0) = make_float2(S_reg[mi][ni][2], S_reg[mi][ni][3]);
                } else {
                    __nv_bfloat16* hp = reinterpret_cast<__nv_bfloat16*>(state_pool_layer) + head_off;
                    *reinterpret_cast<__nv_bfloat162*>(hp + sr0 * DK + sc0) = __floats2bfloat162_rn(S_reg[mi][ni][0], S_reg[mi][ni][1]);
                    *reinterpret_cast<__nv_bfloat162*>(hp + sr1 * DK + sc0) = __floats2bfloat162_rn(S_reg[mi][ni][2], S_reg[mi][ni][3]);
                }
            }
        }
    }
}

// ============================================================================
// PART 2: Batched GDN Conv1d + SiLU + Split & O(1) Commit Shift
// ============================================================================
template <bool SAVE_RAW>
__global__ void gdn_conv_silu_split_batched_k(
    const __nv_bfloat16* __restrict__ qkvzba,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state_layer,
    __nv_bfloat16* __restrict__ conv_raw_layer,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ z_out,
    __nv_bfloat16* __restrict__ b_out,
    __nv_bfloat16* __restrict__ a_out,
    int B, int W,
    const TreeVerifyState* __restrict__ tree,
    const int32_t* __restrict__ cu_seqlens
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int bi = blockIdx.y;
    if (bi >= B || c >= 12352) return;

    int tok_base = cu_seqlens ? cu_seqlens[bi] : (bi * W);
    int len_b    = cu_seqlens ? (cu_seqlens[bi + 1] - tok_base) : W;
    if (c < 8192) {
        int rslot = req_slots[bi];
        int mslot = mamba_slots[bi];
        int past  = past_lens[bi];
        const bool is_tree = SAVE_RAW && (tree != nullptr && tree->active != 0 && bi == 0);

        float w0 = __bfloat162float(conv_w[c * 4 + 0]);
        float w1 = __bfloat162float(conv_w[c * 4 + 1]);
        float w2 = __bfloat162float(conv_w[c * 4 + 2]);
        float w3 = __bfloat162float(conv_w[c * 4 + 3]);

        __nv_bfloat16* st_ptr = conv_state_layer + (static_cast<int64_t>(mslot) * 8192 + c) * 3;
        float s0 = (past > 0) ? __bfloat162float(st_ptr[0]) : 0.0f;
        float s1 = (past > 0) ? __bfloat162float(st_ptr[1]) : 0.0f;
        float s2 = (past > 0) ? __bfloat162float(st_ptr[2]) : 0.0f;

        if (is_tree) {
            for (int t = 0; t < W; ++t) {
                __nv_bfloat16 cur_bf = qkvzba[static_cast<int64_t>(t) * 12352 + c];
                conv_raw_layer[(static_cast<int64_t>(rslot) * 8 + t) * 8192 + c] = cur_bf;
                int p1 = tree->parent[t];
                int p2 = (p1 >= 0) ? tree->parent[p1] : (p1 - 1);
                int p3 = (p2 >= 0) ? tree->parent[p2] : (p2 - 1);
                auto get_v = [&](int p) -> float {
                    if (p >= 0) return __bfloat162float(__ldg(qkvzba + static_cast<int64_t>(p) * 12352 + c));
                    return (p == -1) ? s2 : ((p == -2) ? s1 : s0);
                };
                float y = silu_f32(w0 * get_v(p3) + w1 * get_v(p2) + w2 * get_v(p1) + w3 * __bfloat162float(cur_bf));
                __nv_bfloat16 yb = __float2bfloat16_rn(y);
                if (c < 2048) {
                    q_out[static_cast<int64_t>(t) * 2048 + c] = yb;
                } else if (c < 4096) {
                    k_out[static_cast<int64_t>(t) * 2048 + (c - 2048)] = yb;
                } else {
                    v_out[static_cast<int64_t>(t) * 4096 + (c - 4096)] = yb;
                }
            }
            return;
        }

        for (int t = 0; t < len_b; ++t) {
            int gt = tok_base + t;
            __nv_bfloat16 cur_bf = qkvzba[static_cast<int64_t>(gt) * 12352 + c];
            float cur = __bfloat162float(cur_bf);
            if constexpr (SAVE_RAW) {
                conv_raw_layer[(static_cast<int64_t>(rslot) * 8 + t) * 8192 + c] = cur_bf;
            }
            float y = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur);
            __nv_bfloat16 yb = __float2bfloat16_rn(y);
            if (c < 2048) {
                q_out[static_cast<int64_t>(gt) * 2048 + c] = yb;
            } else if (c < 4096) {
                k_out[static_cast<int64_t>(gt) * 2048 + (c - 2048)] = yb;
            } else {
                v_out[static_cast<int64_t>(gt) * 4096 + (c - 4096)] = yb;
            }
            s0 = s1; s1 = s2; s2 = cur;
        }
        if constexpr (!SAVE_RAW) {
            st_ptr[0] = __float2bfloat16_rn(s0);
            st_ptr[1] = __float2bfloat16_rn(s1);
            st_ptr[2] = __float2bfloat16_rn(s2);
        }
    } else {
        int col = c - 8192;
        for (int t = 0; t < len_b; ++t) {
            int gt = tok_base + t;
            __nv_bfloat16 val = qkvzba[static_cast<int64_t>(gt) * 12352 + c];
            if (col < 4096) {
                z_out[static_cast<int64_t>(gt) * 4096 + col] = val;
            } else if (col < 4128) {
                b_out[static_cast<int64_t>(gt) * 32 + (col - 4096)] = val;
            } else {
                a_out[static_cast<int64_t>(gt) * 32 + (col - 4128)] = val;
            }
        }
    }
}

__global__ void gdn_conv_commit_all_layers_k(
    __nv_bfloat16* __restrict__ gdn_conv_state_all,
    const __nv_bfloat16* __restrict__ conv_raw_all,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    const int32_t* __restrict__ accept_lens,
    int B, int max_slots, int max_mamba_slots,
    const TreeVerifyState* __restrict__ tree
) {
    int c  = blockIdx.x * blockDim.x + threadIdx.x;
    int bi = blockIdx.y;
    int gi = blockIdx.z;
    if (c >= 8192 || bi >= B || gi >= 30) return;

    int rslot = req_slots[bi];
    int mslot = mamba_slots[bi];
    int past  = past_lens[bi];
    int acc   = accept_lens[bi];
    if (acc <= 0) return;

    __nv_bfloat16* st = gdn_conv_state_all +
        ((static_cast<int64_t>(gi) * max_mamba_slots + mslot) * 8192 + c) * 3;
    const __nv_bfloat16* raw = conv_raw_all +
        (static_cast<int64_t>(gi) * max_slots + rslot) * 8 * 8192 + c;

    __nv_bfloat16 z = __float2bfloat16(0.0f);
    __nv_bfloat16 old0 = (past > 0) ? st[0] : z;
    __nv_bfloat16 old1 = (past > 0) ? st[1] : z;
    __nv_bfloat16 old2 = (past > 0) ? st[2] : z;

    const bool is_tree = (tree != nullptr && tree->active != 0 && bi == 0);
    __nv_bfloat16 n0, n1, n2;
    if (is_tree) {
        if (acc == 1) {
            n0 = old1; n1 = old2; n2 = raw[tree->win_path[0] * 8192];
        } else if (acc == 2) {
            n0 = old2; n1 = raw[tree->win_path[0] * 8192]; n2 = raw[tree->win_path[1] * 8192];
        } else {
            n0 = raw[tree->win_path[acc - 3] * 8192];
            n1 = raw[tree->win_path[acc - 2] * 8192];
            n2 = raw[tree->win_path[acc - 1] * 8192];
        }
    } else if (acc == 1) {
        n0 = old1; n1 = old2; n2 = raw[0 * 8192];
    } else if (acc == 2) {
        n0 = old2; n1 = raw[0 * 8192]; n2 = raw[1 * 8192];
    } else {
        n0 = raw[(acc - 3) * 8192];
        n1 = raw[(acc - 2) * 8192];
        n2 = raw[(acc - 1) * 8192];
    }
    st[0] = n0; st[1] = n1; st[2] = n2;
}

// ============================================================================
// PART 3: ReplaySSM v8 Circular Delta Ring (BF16 SSM, Zero-SMEM H0 + TC Fold)
// ============================================================================
template <int BV>
__global__ void __launch_bounds__(128, (BV == 64) ? 6 : 8)
sm89_gdn_replayssm_v8_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ h0_layer,
    __nv_bfloat16* __restrict__ d_cache_layer,
    __nv_bfloat16* __restrict__ k_cache_layer,
    float* __restrict__ g_cache_layer,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ write_pos,
    const int32_t* __restrict__ cache_base,
    int W,
    float scale,
    const TreeVerifyState* __restrict__ tree
) {
    static_assert(BV == 32 || BV == 64, "BV must be 32 or 64");
    constexpr int H = 16, HV = 32, K = 128, V = 128;
    const int i_v  = blockIdx.x;
    const int i_n  = blockIdx.y;
    const int i_hv = blockIdx.z;
    const int i_h  = i_hv >> 1;
    const int v0   = i_v * BV;
    const int tid  = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int64_t bos = static_cast<int64_t>(i_n) * W;
    const int spec_len = W;
    const int64_t state_idx  = static_cast<int64_t>(mamba_slots[i_n]);
    const int64_t replay_idx = static_cast<int64_t>(req_slots[i_n]);

    constexpr int64_t stride_q_t = H * K;
    constexpr int64_t stride_k_t = H * K;
    constexpr int64_t stride_v_t = HV * V;
    constexpr int64_t stride_o_t = HV * V;
    constexpr int64_t stride_state_slot = HV * V * K;
    constexpr int64_t stride_d_slot     = HV * MAX_L * V;
    constexpr int64_t stride_k_slot     = H  * MAX_L * K;
    constexpr int64_t stride_g_slot     = HV * MAX_L;

    __shared__ union {
        struct {
            __align__(128) __nv_bfloat16 sQ[MAX_S * K];
            __align__(128) __nv_bfloat16 sK_hi[MAX_S * K];
            __align__(128) __nv_bfloat16 sKhist[8 * K];
            struct {
                __align__(128) float q[4][8][9];
                __align__(128) float k[4][8][9];
            } red;
        } pre;
        struct {
            __align__(128) float s_HQ[BV][9];
            __align__(128) float s_HK[BV][9];
            __align__(128) __nv_bfloat16 s_Dhist[MAX_L][BV];
        } post;
        struct {
            __align__(128) __nv_bfloat16 sO[MAX_S][BV];
            __align__(128) __nv_bfloat16 sD[MAX_S][BV];
        } out_stage;
    } u;

    __shared__ float s_beta[MAX_S], s_G[MAX_S], s_expG[MAX_S], s_g_step[MAX_S];
    const bool is_tree = (tree != nullptr && tree->active != 0 && i_n == 0);
    __shared__ float s_A[MAX_S][9], s_T[MAX_S][9], s_F[MAX_S][9];
    __shared__ __nv_bfloat16 s_scQ[MAX_L][MAX_S];
    __shared__ __nv_bfloat16 s_scK[MAX_L][MAX_S];
    __shared__ float s_rdec[MAX_L];
    __shared__ float s_tdec;

    const int b_write_pos  = write_pos[replay_idx];
    const int b_cache_base = cache_base[replay_idx];
    const int L_mask = MAX_L - 1;
    const bool has_history = (b_write_pos > 0);
    const bool write_k = (i_v == 0) && ((i_hv & 1) == 0);

    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c8 = lane >> 4;
    const int b_r = lane & 7,  b_c8 = (lane >> 3) & 1;
    const int a_r_safe = a_r & 7;

    const __nv_bfloat16* h_warp_r0;
    const __nv_bfloat16* h_warp_r8;
    if constexpr (BV == 64) {
        h_warp_r0 = h0_layer + state_idx * stride_state_slot + (i_hv * V + v0 + warp_id * 16 + gid) * K + tid_g * 8;
        h_warp_r8 = h_warp_r0 + 8 * K;
    } else {
        const int v_half = warp_id >> 1, k_half = warp_id & 1;
        h_warp_r0 = h0_layer + state_idx * stride_state_slot + (i_hv * V + v0 + v_half * 16 + gid) * K + k_half * 64 + tid_g * 8;
        h_warp_r8 = h_warp_r0 + 8 * K;
    }
    uint4 h0_0 = ldcs_u4(h_warp_r0 + 0);
    uint4 h8_0 = ldcs_u4(h_warp_r8 + 0);
    uint4 h0_1 = ldcs_u4(h_warp_r0 + 32);
    uint4 h8_1 = ldcs_u4(h_warp_r8 + 32);

    if (warp_id == 0) {
        float g_v = 0.0f;
        if (lane < spec_len) {
            float A_log_val   = __bfloat162float(__ldg(A_log + i_hv));
            float dt_bias_val = __bfloat162float(__ldg(dt_bias + i_hv));
            float a_s = __bfloat162float(__ldg(a + (bos + lane) * HV + i_hv));
            float b_s = __bfloat162float(__ldg(b + (bos + lane) * HV + i_hv));
            float x = a_s + dt_bias_val;
            float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
            g_v = -expf(A_log_val) * sp;
            s_beta[lane] = 1.0f / (1.0f + expf(-b_s));
        } else if (lane < MAX_S) {
            s_beta[lane] = 0.0f;
        }
        if (lane < MAX_S) s_g_step[lane] = (lane < spec_len) ? g_v : 0.0f;
        if (!is_tree) {
            float G_v = warp_scan_incl(g_v, lane);
            if (lane < MAX_S) {
                s_G[lane] = G_v;
                s_expG[lane] = (lane < spec_len) ? expf(G_v) : 0.0f;
            }
        } else {
            __syncwarp();
            if (lane == 0) {
                for (int s = 0; s < MAX_S; ++s) {
                    if (s < spec_len) {
                        int p = tree->parent[s];
                        float G_s = ((s > 0 && p >= 0) ? s_G[p] : 0.0f) + s_g_step[s];
                        s_G[s] = G_s;
                        s_expG[s] = expf(G_s);
                    } else {
                        s_G[s] = 0.0f;
                        s_expG[s] = 0.0f;
                    }
                }
            }
            __syncwarp();
        }
    }
    if (warp_id == 1 && has_history) {
        float gv = (lane < b_write_pos)
            ? __ldg(g_cache_layer + replay_idx * stride_g_slot + i_hv * MAX_L + ((b_cache_base + lane) & L_mask))
            : 0.0f;
        float pref = warp_scan_incl(gv, lane);
        float g_tot = __shfl_sync(0xffffffffu, pref, 31);
        if (lane < b_write_pos) s_rdec[lane] = expf(g_tot - pref);
        if (lane == 0) s_tdec = expf(g_tot);
    }

    {
        const int k4 = lane * 4;
        const int k32 = lane >> 3, blk8 = (lane >> 1) & 3, pair_lo = (lane & 1) * 2;
        const int c8_p0 = (k32 << 2) | pair_lo, c8_p1 = c8_p0 | 1, sub_off = blk8 << 1;
        const bool hi_half = (lane >= 16);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int s = warp_id + pass * 4;
            int off0 = swz128_bf16(s, c8_p0) + sub_off;
            int off1 = swz128_bf16(s, c8_p1) + sub_off;
            int offA = hi_half ? off1 : off0;
            int offB = hi_half ? off0 : off1;
            if (s < spec_len) {
                uint2 qr = __ldg(reinterpret_cast<const uint2*>(q + (bos + s) * stride_q_t + i_h * K + k4));
                uint2 kr = __ldg(reinterpret_cast<const uint2*>(k + (bos + s) * stride_k_t + i_h * K + k4));
                const __nv_bfloat162* qbp = reinterpret_cast<const __nv_bfloat162*>(&qr);
                const __nv_bfloat162* kbp = reinterpret_cast<const __nv_bfloat162*>(&kr);
                float2 q0 = __bfloat1622float2(qbp[0]), q1 = __bfloat1622float2(qbp[1]);
                float2 k0 = __bfloat1622float2(kbp[0]), k1 = __bfloat1622float2(kbp[1]);
                float q_rn = rsqrtf(warp_sum_f32(q0.x*q0.x + q0.y*q0.y + q1.x*q1.x + q1.y*q1.y) + 1e-6f);
                float k_rn = rsqrtf(warp_sum_f32(k0.x*k0.x + k0.y*k0.y + k1.x*k1.x + k1.y*k1.y) + 1e-6f);
                float qs = q_rn * scale;
                __nv_bfloat162 qbf0 = __floats2bfloat162_rn(q0.x * qs, q0.y * qs);
                __nv_bfloat162 qbf1 = __floats2bfloat162_rn(q1.x * qs, q1.y * qs);
                __nv_bfloat162 khi0 = __floats2bfloat162_rn(k0.x * k_rn, k0.y * k_rn);
                __nv_bfloat162 khi1 = __floats2bfloat162_rn(k1.x * k_rn, k1.y * k_rn);
                *reinterpret_cast<__nv_bfloat162*>(&u.pre.sQ[offA])    = hi_half ? qbf1 : qbf0;
                *reinterpret_cast<__nv_bfloat162*>(&u.pre.sQ[offB])    = hi_half ? qbf0 : qbf1;
                *reinterpret_cast<__nv_bfloat162*>(&u.pre.sK_hi[offA]) = hi_half ? khi1 : khi0;
                *reinterpret_cast<__nv_bfloat162*>(&u.pre.sK_hi[offB]) = hi_half ? khi0 : khi1;
                if (write_k && (b_write_pos + s < MAX_L)) {
                    int phys = (b_cache_base + b_write_pos + s) & L_mask;
                    __nv_bfloat162 khi_arr[2] = {khi0, khi1};
                    *reinterpret_cast<uint2*>(k_cache_layer + replay_idx * stride_k_slot + (i_h * MAX_L + phys) * K + k4) =
                        *reinterpret_cast<const uint2*>(khi_arr);
                }
            } else {
                uint32_t z = 0u;
                *reinterpret_cast<uint32_t*>(&u.pre.sQ[offA])    = z;
                *reinterpret_cast<uint32_t*>(&u.pre.sQ[offB])    = z;
                *reinterpret_cast<uint32_t*>(&u.pre.sK_hi[offA]) = z;
                *reinterpret_cast<uint32_t*>(&u.pre.sK_hi[offB]) = z;
            }
        }
    }
    __syncthreads();

    {
        float dkk0=0.f, dkk1=0.f, dkk2=0.f, dkk3=0.f;
        float dkq0=0.f, dkq1=0.f, dkq2=0.f, dkq3=0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc8 = warp_id * 4 + ks * 2;
            uint32_t a0, a1, a2, a3, bk0, bk1, bq0, bq1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(a_r_safe, kc8 + a_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(b_r, kc8 + b_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u.pre.sQ[swz128_bf16(b_r, kc8 + b_c8)])));
            mma_m16n8k16_bf16(dkk0, dkk1, dkk2, dkk3, a0, a1, a2, a3, bk0, bk1);
            mma_m16n8k16_bf16(dkq0, dkq1, dkq2, dkq3, a0, a1, a2, a3, bq0, bq1);
        }
        u.pre.red.k[warp_id][gid][tid_g * 2 + 0] = dkk0;
        u.pre.red.k[warp_id][gid][tid_g * 2 + 1] = dkk1;
        u.pre.red.q[warp_id][gid][tid_g * 2 + 0] = dkq0;
        u.pre.red.q[warp_id][gid][tid_g * 2 + 1] = dkq1;
    }
    __syncthreads();

    if (tid < 64) {
        int i = tid >> 3, j = tid & 7;
        float kk = u.pre.red.k[0][i][j] + u.pre.red.k[1][i][j] + u.pre.red.k[2][i][j] + u.pre.red.k[3][i][j];
        float kq = u.pre.red.q[0][i][j] + u.pre.red.q[1][i][j] + u.pre.red.q[2][i][j] + u.pre.red.q[3][i][j];
        bool vld = (i < spec_len) && (j < spec_len);
        bool j_anc_i = (i > j) && (!is_tree || (((tree->anc_mask[i] >> j) & 1u) != 0u));
        bool i_anc_j = (i <= j) && (!is_tree || (((tree->anc_mask[j] >> i) & 1u) != 0u));
        float aij = (vld && j_anc_i) ? (s_beta[i] * expf(s_G[i] - s_G[j]) * kk) : 0.0f;
        s_A[i][j] = aij;
        s_T[i][j] = -aij;
        s_F[i][j] = (vld && i_anc_j) ? (expf(s_G[j] - s_G[i]) * kq) : 0.0f;
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int ii = 2; ii < spec_len; ++ii) {
            if (lane < ii) {
                float r = -s_A[ii][lane];
                for (int m = lane + 1; m < ii; ++m) r = fmaf(-s_A[ii][m], s_T[m][lane], r);
                s_T[ii][lane] = r;
            }
            __syncwarp();
        }
        if (lane < MAX_S) s_T[lane][lane] += 1.0f;
    }

    if (has_history) {
        const int k4 = lane * 4;
        const int k32 = lane >> 3, blk8 = (lane >> 1) & 3, pair_lo = (lane & 1) * 2;
        const int c8_p0 = (k32 << 2) | pair_lo, c8_p1 = c8_p0 | 1, sub_off = blk8 << 1;
        const bool hi_half = (lane >= 16);
        for (int c_base = 0; c_base < b_write_pos; c_base += 8) {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int lr = warp_id + pass * 4;
                int gc_load = c_base + lr;
                uint2 val = {0u, 0u};
                if (gc_load < b_write_pos) {
                    int phys = (b_cache_base + gc_load) & L_mask;
                    val = __ldg(reinterpret_cast<const uint2*>(
                        k_cache_layer + replay_idx * stride_k_slot + (i_h * MAX_L + phys) * K + k4));
                }
                int off0 = swz128_bf16(lr, c8_p0) + sub_off;
                int off1 = swz128_bf16(lr, c8_p1) + sub_off;
                *reinterpret_cast<uint32_t*>(&u.pre.sKhist[hi_half ? off1 : off0]) = hi_half ? val.y : val.x;
                *reinterpret_cast<uint32_t*>(&u.pre.sKhist[hi_half ? off0 : off1]) = hi_half ? val.x : val.y;
            }
            __syncthreads();

            float sq0=0.f, sq1=0.f, sq2=0.f, sq3=0.f;
            float sk0=0.f, sk1=0.f, sk2=0.f, sk3=0.f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int kc8 = warp_id * 4 + ks * 2;
                uint32_t a0, a1, a2, a3, bq0, bq1, bk0, bk1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(smem_u32(&u.pre.sKhist[swz128_bf16(a_r_safe, kc8 + a_c8)])));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u.pre.sQ[swz128_bf16(b_r, kc8 + b_c8)])));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(b_r, kc8 + b_c8)])));
                mma_m16n8k16_bf16(sq0, sq1, sq2, sq3, a0, a1, a2, a3, bq0, bq1);
                mma_m16n8k16_bf16(sk0, sk1, sk2, sk3, a0, a1, a2, a3, bk0, bk1);
            }
            u.pre.red.q[warp_id][gid][tid_g * 2 + 0] = sq0;
            u.pre.red.q[warp_id][gid][tid_g * 2 + 1] = sq1;
            u.pre.red.k[warp_id][gid][tid_g * 2 + 0] = sk0;
            u.pre.red.k[warp_id][gid][tid_g * 2 + 1] = sk1;
            __syncthreads();
            if (tid < 64) {
                int lr = tid >> 3, ls = tid & 7, gc = c_base + lr;
                if (gc < b_write_pos) {
                    float qv = u.pre.red.q[0][lr][ls] + u.pre.red.q[1][lr][ls] + u.pre.red.q[2][lr][ls] + u.pre.red.q[3][lr][ls];
                    float kv = u.pre.red.k[0][lr][ls] + u.pre.red.k[1][lr][ls] + u.pre.red.k[2][lr][ls] + u.pre.red.k[3][lr][ls];
                    s_scQ[gc][ls] = __float2bfloat16_rn(qv);
                    s_scK[gc][ls] = __float2bfloat16_rn(kv);
                }
            }
        }
    }

    float dq0=0.f, dq1=0.f, dq2=0.f, dq3=0.f;
    float dk0=0.f, dk1=0.f, dk2=0.f, dk3=0.f;
    auto mma_k32 = [&](int kc8_base, const uint4& r0v, const uint4& r8v) {
        {
            uint32_t bq0, bq1, bk0, bk1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u.pre.sQ[swz128_bf16(b_r, kc8_base + b_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(b_r, kc8_base + b_c8)])));
            mma_m16n8k16_bf16(dq0, dq1, dq2, dq3, r0v.x, r8v.x, r0v.y, r8v.y, bq0, bq1);
            mma_m16n8k16_bf16(dk0, dk1, dk2, dk3, r0v.x, r8v.x, r0v.y, r8v.y, bk0, bk1);
        }
        {
            uint32_t bq0, bq1, bk0, bk1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u.pre.sQ[swz128_bf16(b_r, kc8_base + 2 + b_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(b_r, kc8_base + 2 + b_c8)])));
            mma_m16n8k16_bf16(dq0, dq1, dq2, dq3, r0v.z, r8v.z, r0v.w, r8v.w, bq0, bq1);
            mma_m16n8k16_bf16(dk0, dk1, dk2, dk3, r0v.z, r8v.z, r0v.w, r8v.w, bk0, bk1);
        }
    };

    if constexpr (BV == 64) {
        uint4 h0_2 = ldcs_u4(h_warp_r0 + 64);
        uint4 h8_2 = ldcs_u4(h_warp_r8 + 64);
        uint4 h0_3 = ldcs_u4(h_warp_r0 + 96);
        uint4 h8_3 = ldcs_u4(h_warp_r8 + 96);
        mma_k32(0,  h0_0, h8_0);
        mma_k32(4,  h0_1, h8_1);
        mma_k32(8,  h0_2, h8_2);
        mma_k32(12, h0_3, h8_3);
    } else {
        const int k_half = warp_id & 1;
        mma_k32(k_half * 8 + 0, h0_0, h8_0);
        mma_k32(k_half * 8 + 4, h0_1, h8_1);
    }
    __syncthreads();

    if constexpr (BV == 64) {
        const int rb = warp_id * 16 + gid;
        u.post.s_HQ[rb][tid_g * 2 + 0]     = dq0; u.post.s_HQ[rb][tid_g * 2 + 1]     = dq1;
        u.post.s_HQ[rb + 8][tid_g * 2 + 0] = dq2; u.post.s_HQ[rb + 8][tid_g * 2 + 1] = dq3;
        u.post.s_HK[rb][tid_g * 2 + 0]     = dk0; u.post.s_HK[rb][tid_g * 2 + 1]     = dk1;
        u.post.s_HK[rb + 8][tid_g * 2 + 0] = dk2; u.post.s_HK[rb + 8][tid_g * 2 + 1] = dk3;
    } else {
        const int v_half = warp_id >> 1, k_half = warp_id & 1;
        const int rb = v_half * 16 + gid;
        if (k_half == 0) {
            u.post.s_HQ[rb][tid_g * 2 + 0] = dq0; u.post.s_HQ[rb][tid_g * 2 + 1] = dq1;
            u.post.s_HQ[rb + 8][tid_g * 2 + 0] = dq2; u.post.s_HQ[rb + 8][tid_g * 2 + 1] = dq3;
            u.post.s_HK[rb][tid_g * 2 + 0] = dk0; u.post.s_HK[rb][tid_g * 2 + 1] = dk1;
            u.post.s_HK[rb + 8][tid_g * 2 + 0] = dk2; u.post.s_HK[rb + 8][tid_g * 2 + 1] = dk3;
        }
        __syncthreads();
        if (k_half == 1) {
            u.post.s_HQ[rb][tid_g * 2 + 0] += dq0; u.post.s_HQ[rb][tid_g * 2 + 1] += dq1;
            u.post.s_HQ[rb + 8][tid_g * 2 + 0] += dq2; u.post.s_HQ[rb + 8][tid_g * 2 + 1] += dq3;
            u.post.s_HK[rb][tid_g * 2 + 0] += dk0; u.post.s_HK[rb][tid_g * 2 + 1] += dk1;
            u.post.s_HK[rb + 8][tid_g * 2 + 0] += dk2; u.post.s_HK[rb + 8][tid_g * 2 + 1] += dk3;
        }
    }

    if (has_history) {
        constexpr int VEC8 = BV / 8;
        for (int idx = tid; idx < b_write_pos * VEC8; idx += 128) {
            int c = idx / VEC8, v8 = (idx & (VEC8 - 1)) * 8;
            int phys = (b_cache_base + c) & L_mask;
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                d_cache_layer + replay_idx * stride_d_slot + (i_hv * MAX_L + phys) * V + v0 + v8));
            float rdec = s_rdec[c];
            const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint4 out4;
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(src2[j]);
                dst2[j] = __floats2bfloat162_rn(f.x * rdec, f.y * rdec);
            }
            *reinterpret_cast<uint4*>(&u.post.s_Dhist[c][v8]) = out4;
        }
    }
    __syncthreads();

    if (has_history) {
        const float tdec = s_tdec;
        if constexpr (BV == 32) {
            const int vl = lane, s0 = warp_id * 2;
            float aq0 = 0.f, ak0 = 0.f, aq1 = 0.f, ak1 = 0.f;
            for (int c = 0; c < b_write_pos; ++c) {
                float dh = __bfloat162float(u.post.s_Dhist[c][vl]);
                aq0 = fmaf(dh, __bfloat162float(s_scQ[c][s0]), aq0);
                ak0 = fmaf(dh, __bfloat162float(s_scK[c][s0]), ak0);
                if (s0 + 1 < spec_len) {
                    aq1 = fmaf(dh, __bfloat162float(s_scQ[c][s0 + 1]), aq1);
                    ak1 = fmaf(dh, __bfloat162float(s_scK[c][s0 + 1]), ak1);
                }
            }
            if (s0 < spec_len) {
                u.post.s_HQ[vl][s0] = fmaf(tdec, u.post.s_HQ[vl][s0], aq0);
                u.post.s_HK[vl][s0] = fmaf(tdec, u.post.s_HK[vl][s0], ak0);
            }
            if (s0 + 1 < spec_len) {
                u.post.s_HQ[vl][s0 + 1] = fmaf(tdec, u.post.s_HQ[vl][s0 + 1], aq1);
                u.post.s_HK[vl][s0 + 1] = fmaf(tdec, u.post.s_HK[vl][s0 + 1], ak1);
            }
        } else {
            const int v_half = warp_id >> 1, k_half = warp_id & 1;
            const int vl = v_half * 32 + lane, sb = k_half * 4;
            float aq[4] = {0.f, 0.f, 0.f, 0.f};
            float ak[4] = {0.f, 0.f, 0.f, 0.f};
            for (int c = 0; c < b_write_pos; ++c) {
                float dh = __bfloat162float(u.post.s_Dhist[c][vl]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    aq[i] = fmaf(dh, __bfloat162float(s_scQ[c][sb + i]), aq[i]);
                    ak[i] = fmaf(dh, __bfloat162float(s_scK[c][sb + i]), ak[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (sb + i < spec_len) {
                    u.post.s_HQ[vl][sb + i] = fmaf(tdec, u.post.s_HQ[vl][sb + i], aq[i]);
                    u.post.s_HK[vl][sb + i] = fmaf(tdec, u.post.s_HK[vl][sb + i], ak[i]);
                }
            }
        }
        __syncthreads();
    }

    __nv_bfloat16 o_reg[8], d_reg[8];
    if (tid < BV) {
        const int vl = tid;
        float hq[8], R[8], Dsp[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            hq[s] = u.post.s_HQ[vl][s];
            float kv = u.post.s_HK[vl][s];
            float vv = (s < spec_len) ? __bfloat162float(__ldg(v + (bos + s) * stride_v_t + i_hv * V + v0 + vl)) : 0.f;
            R[s] = s_beta[s] * (vv - s_expG[s] * kv);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j <= s; ++j) acc = fmaf(R[j], s_T[s][j], acc);
            Dsp[s] = acc;
            d_reg[s] = __float2bfloat16_rn(acc);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float df = 0.f;
#pragma unroll
            for (int j = 0; j <= s; ++j) df = fmaf(Dsp[j], s_F[j][s], df);
            o_reg[s] = __float2bfloat16_rn(fmaf(s_expG[s], hq[s], df));
        }
    }
    __syncthreads();
    if (tid < BV) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            u.out_stage.sO[s][tid] = o_reg[s];
            u.out_stage.sD[s][tid] = d_reg[s];
        }
    }
    __syncthreads();

    constexpr int VEC8 = BV / 8;
    for (int idx = tid; idx < spec_len * VEC8; idx += 128) {
        int s = idx / VEC8, v8 = (idx & (VEC8 - 1)) * 8;
        stcs_u4(o + (bos + s) * stride_o_t + i_hv * V + v0 + v8,
                *reinterpret_cast<const uint4*>(&u.out_stage.sO[s][v8]));
        if (b_write_pos + s < MAX_L) {
            int phys = (b_cache_base + b_write_pos + s) & L_mask;
            stcs_u4(d_cache_layer + replay_idx * stride_d_slot + (i_hv * MAX_L + phys) * V + v0 + v8,
                    *reinterpret_cast<const uint4*>(&u.out_stage.sD[s][v8]));
        }
    }
    if (i_v == 0 && tid < spec_len && (b_write_pos + tid < MAX_L)) {
        int phys = (b_cache_base + b_write_pos + tid) & L_mask;
        g_cache_layer[replay_idx * stride_g_slot + i_hv * MAX_L + phys] = s_g_step[tid];
    }
}

__global__ void replayssm_commit_prescan_k(
    ReplaySsmCommitScratch* __restrict__ scratch,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ accept_lens,
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ cache_base,
    int B,
    bool force_flush_all
) {
    if (threadIdx.x != 0) return;
    int cnt = 0;
    constexpr int L_mask = MAX_L - 1;
    for (int b = 0; b < B; ++b) {
        int rslot = req_slots[b];
        int mslot = mamba_slots[b];
        int acc   = accept_lens ? accept_lens[b] : 0;
        int new_wp = write_pos[rslot] + acc;
        int cb     = cache_base[rslot];

        // Maintain invariant: write_pos <= 24 on next W=8 verify entry!
        bool do_fold = force_flush_all ? (new_wp > 0) : (new_wp > (MAX_L - MAX_S));
        if (do_fold) {
            if (cnt < 64) {
                scratch->rows[cnt++] = {mslot, rslot, min(new_wp, MAX_L), cb};
            }
            cache_base[rslot] = (cb + new_wp) & L_mask;
            write_pos[rslot]  = 0;
        } else {
            write_pos[rslot] = new_wp;
        }
    }
    scratch->n_active = cnt;
}

__global__ void replayssm_reset_slot_k(
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ cache_base,
    int32_t req_slot
) {
    if (threadIdx.x == 0) {
        write_pos[req_slot] = 0;
        cache_base[req_slot] = 0;
    }
}

__global__ __launch_bounds__(256, 3) void commit_fold_tc_sm89_k(
    const ReplaySsmCommitScratch* __restrict__ scratch,
    __nv_bfloat16* __restrict__ h0_all,
    const __nv_bfloat16* __restrict__ d_cache_all,
    const __nv_bfloat16* __restrict__ k_cache_all,
    const float* __restrict__ g_cache_all,
    int max_slots,
    int max_mamba_slots
) {
    const int n_active = scratch->n_active;
    if (n_active == 0) return;

    constexpr int num_layers = 30, H = 16, HV = 32, K = 128, V = 128;
    constexpr int K_STR = 136, D_STR = 40;
    const int64_t st_h0_slot  = static_cast<int64_t>(HV) * V * K;
    const int64_t st_h0_layer = static_cast<int64_t>(max_mamba_slots) * st_h0_slot;
    const int64_t st_d_slot   = static_cast<int64_t>(HV) * MAX_L * V;
    const int64_t st_d_layer  = static_cast<int64_t>(max_slots) * st_d_slot;
    const int64_t st_k_slot   = static_cast<int64_t>(H) * MAX_L * K;
    const int64_t st_k_layer  = static_cast<int64_t>(max_slots) * st_k_slot;
    const int64_t st_g_slot   = static_cast<int64_t>(HV) * MAX_L;
    const int64_t st_g_layer  = static_cast<int64_t>(max_slots) * st_g_slot;

    __shared__ __align__(16) __nv_bfloat16 sK_hi[32][K_STR];
    __shared__ __align__(16) union {
        uint4 u4[32][16];
        uint32_t u32[32][64];
    } sH;
    __shared__ __align__(16) __nv_bfloat16 sD_hi[32][D_STR];
    __shared__ __align__(16) __nv_bfloat16 sD_lo[32][D_STR];
    __shared__ float sDecF[32];
    __shared__ float sTotF;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wv   = wid >> 2;
    const int wk   = wid & 3;
    const int gid  = lane >> 2;
    const int tg   = lane & 3;

    const int row_in_16 = tid >> 4;
    const int k8        = tid & 15;
    const int rA = row_in_16, rB = row_in_16 + 16;
    const int swA = k8 ^ (rA & 7), swB = k8 ^ (rB & 7);
    const int rr0 = wv * 16 + gid, rr1 = rr0 + 8;
    const int sw0 = rr0 & 7, sw1 = rr1 & 7;
    const int dt_me = tid >> 2, vc_me = (tid & 3) * 8;

    constexpr int mask_l = MAX_L - 1;
    const int total_tasks = n_active * num_layers * HV * 2;

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        int v_half = task & 1;
        int t0_id  = task >> 1;
        int hv     = t0_id % HV;
        int tmp    = t0_id / HV;
        int a_idx  = tmp % n_active;
        int layer  = tmp / n_active;
        int h      = hv >> 1;

        ReplaySsmCommitRow r = scratch->rows[a_idx];
        int L_fold = min(max(r.n_history, 0), MAX_L);

        if (wid == 0) {
            const float* gp = g_cache_all + layer * st_g_layer + r.replay_idx * st_g_slot + hv * MAX_L;
            float gf = (lane < L_fold) ? gp[(r.base + lane) & mask_l] : 0.0f;
            float pf = warp_scan_incl(gf, lane);
            float tot = __shfl_sync(0xffffffffu, pf, 31);
            sDecF[lane] = (lane < L_fold) ? expf(tot - pf) : 0.0f;
            if (lane == 0) sTotF = expf(tot);
        }

        const __nv_bfloat16* kp = k_cache_all + layer * st_k_layer + r.replay_idx * st_k_slot + h * MAX_L * K;
        uint4 z4 = make_uint4(0, 0, 0, 0);
        for (int t = row_in_16; t < 32; t += 16) {
            if (t < L_fold) {
                int ph = (r.base + t) & mask_l;
                *reinterpret_cast<uint4*>(&sK_hi[t][k8 * 8]) = *reinterpret_cast<const uint4*>(kp + ph * K + k8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&sK_hi[t][k8 * 8]) = z4;
            }
        }
        __syncthreads();

        const __nv_bfloat16* dp = d_cache_all + layer * st_d_layer + r.replay_idx * st_d_slot + hv * MAX_L * V;
        __nv_bfloat16* h0_head  = h0_all + layer * st_h0_layer + r.state_idx * st_h0_slot + hv * V * K;
        const int ph_me = (r.base + dt_me) & mask_l;
        const float tot_exp = sTotF;
        const int n_kt = (L_fold + 15) >> 4;
        const float my_dec = (tid < 128 && dt_me < L_fold) ? sDecF[dt_me] : 0.0f;

        for (int v_sub = 0; v_sub < 2; ++v_sub) {
            int v0 = (v_half * 2 + v_sub) * 32;
            {
                const uint4* h0_4 = reinterpret_cast<const uint4*>(h0_head + v0 * K);
                sH.u4[rA][swA] = ldcs_u4(h0_4 + rA * 16 + k8);
                sH.u4[rB][swB] = ldcs_u4(h0_4 + rB * 16 + k8);
            }
            if (tid < 128) {
                if (dt_me < L_fold) {
                    uint4 vd = ldcs_u4(dp + ph_me * V + v0 + vc_me);
                    const __nv_bfloat162* bd = reinterpret_cast<const __nv_bfloat162*>(&vd);
                    uint4 hi4, lo4;
                    __nv_bfloat162* bhi = reinterpret_cast<__nv_bfloat162*>(&hi4);
                    __nv_bfloat162* blo = reinterpret_cast<__nv_bfloat162*>(&lo4);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        float2 fd = __bfloat1622float2(bd[m]);
                        float x0 = fd.x * my_dec, x1 = fd.y * my_dec;
                        __nv_bfloat162 h2 = __floats2bfloat162_rn(x0, x1);
                        float2 hf = __bfloat1622float2(h2);
                        bhi[m] = h2;
                        blo[m] = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
                    }
                    *reinterpret_cast<uint4*>(&sD_hi[dt_me][vc_me]) = hi4;
                    *reinterpret_cast<uint4*>(&sD_lo[dt_me][vc_me]) = lo4;
                } else {
                    *reinterpret_cast<uint4*>(&sD_hi[dt_me][vc_me]) = z4;
                    *reinterpret_cast<uint4*>(&sD_lo[dt_me][vc_me]) = z4;
                }
            }
            __syncthreads();

            float c[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int cu4 = wk * 4 + j;
                uint32_t u0 = sH.u32[rr0][(cu4 ^ sw0) * 4 + tg];
                uint32_t u1 = sH.u32[rr1][(cu4 ^ sw1) * 4 + tg];
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
                c[j][0] = f0.x * tot_exp; c[j][1] = f0.y * tot_exp;
                c[j][2] = f1.x * tot_exp; c[j][3] = f1.y * tot_exp;
            }

            for (int kt = 0; kt < n_kt; ++kt) {
                int t0 = kt * 16;
                int a_t = t0 + (lane & 7) + ((lane & 16) ? 8 : 0);
                int a_v = wv * 16 + ((lane & 8) ? 8 : 0);
                uint32_t ahi0, ahi1, ahi2, ahi3, alo0, alo1, alo2, alo3;
                ldmatrix_x4_trans(ahi0, ahi1, ahi2, ahi3, &sD_hi[a_t][a_v]);
                ldmatrix_x4_trans(alo0, alo1, alo2, alo3, &sD_lo[a_t][a_v]);

                int b_t = t0 + (lane & 15);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int b_k = wk * 32 + j * 8;
                    uint32_t bhi0, bhi1;
                    ldmatrix_x2_trans(bhi0, bhi1, &sK_hi[b_t][b_k]);
                    mma_m16n8k16_bf16(c[j][0], c[j][1], c[j][2], c[j][3], ahi0, ahi1, ahi2, ahi3, bhi0, bhi1);
                    mma_m16n8k16_bf16(c[j][0], c[j][1], c[j][2], c[j][3], alo0, alo1, alo2, alo3, bhi0, bhi1);
                }
            }

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int cu4 = wk * 4 + j;
                __nv_bfloat162 p0 = __floats2bfloat162_rn(c[j][0], c[j][1]);
                __nv_bfloat162 p1 = __floats2bfloat162_rn(c[j][2], c[j][3]);
                sH.u32[rr0][(cu4 ^ sw0) * 4 + tg] = *reinterpret_cast<const uint32_t*>(&p0);
                sH.u32[rr1][(cu4 ^ sw1) * 4 + tg] = *reinterpret_cast<const uint32_t*>(&p1);
            }
            __syncthreads();

            uint4* dst4 = reinterpret_cast<uint4*>(h0_head + v0 * K);
            stcs_u4(dst4 + rA * 16 + k8, sH.u4[rA][swA]);
            stcs_u4(dst4 + rB * 16 + k8, sH.u4[rB][swB]);
        }
        __syncthreads();
    }
}

// ============================================================================
// PART 4: Exact FP32 Batched GDN Verify + Rank-1 Delta Commit (Golden Mode)
// ============================================================================
template <bool SAVE_DELTAS>
__global__ void gdn_fp32_verify_batched_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ ssm_layer,
    float* __restrict__ k_delta_layer,
    float* __restrict__ d_delta_layer,
    float* __restrict__ g_delta_layer,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    __nv_bfloat16* __restrict__ out,
    int W
) {
    const int hv    = blockIdx.x;    // 0..31
    const int v_blk = blockIdx.y;    // 0..31 (4 V rows per block)
    const int bi    = blockIdx.z;    // 0..B-1
    const int hk    = hv >> 1;
    const int ki    = threadIdx.x;   // 0..127
    const int v0    = v_blk * 4;

    const int rslot = req_slots[bi];
    const int mslot = mamba_slots[bi];
    const float alog_exp = __expf(__bfloat162float(A_log[hv]));
    const float dtb      = __bfloat162float(dt_bias[hv]);
    const float q_scale  = rsqrtf(128.0f);

    float* st = ssm_layer + static_cast<int64_t>(mslot) * (32 * 128 * 128);
    int64_t st_base = (static_cast<int64_t>(hv) * 128 + v0) * 128 + ki;
    float s0 = st[st_base + 0 * 128];
    float s1 = st[st_base + 1 * 128];
    float s2 = st[st_base + 2 * 128];
    float s3 = st[st_base + 3 * 128];

    __shared__ float s_red[4][4];
    int lane = ki & 31, wid = ki >> 5;
    int tok_base = bi * W;

    for (int t = 0; t < W; ++t) {
        int gt = tok_base + t;
        float qv = __bfloat162float(q[(static_cast<int64_t>(gt) * 16 + hk) * 128 + ki]);
        float kv = __bfloat162float(k[(static_cast<int64_t>(gt) * 16 + hk) * 128 + ki]);
        float q2 = warp_sum_f32(qv * qv);
        float k2 = warp_sum_f32(kv * kv);
        if (lane == 0) { s_red[0][wid] = q2; s_red[1][wid] = k2; }
        __syncthreads();
        float q_inv = rsqrtf(s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + 1e-6f) * q_scale;
        float k_inv = rsqrtf(s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + 1e-6f);
        __syncthreads();
        qv *= q_inv;
        kv *= k_inv;

        float av = __bfloat162float(a[static_cast<int64_t>(gt) * 32 + hv]);
        float bv = __bfloat162float(b[static_cast<int64_t>(gt) * 32 + hv]);
        float decay = __expf(-alog_exp * softplus_f32(av + dtb));
        float beta  = sigmoid_f32(bv);

        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;

        float p0 = warp_sum_f32(s0 * kv), p1 = warp_sum_f32(s1 * kv);
        float p2 = warp_sum_f32(s2 * kv), p3 = warp_sum_f32(s3 * kv);
        if (lane == 0) { s_red[0][wid] = p0; s_red[1][wid] = p1; s_red[2][wid] = p2; s_red[3][wid] = p3; }
        __syncthreads();
        int64_t v_base = (static_cast<int64_t>(gt) * 32 + hv) * 128 + v0;
        float d0 = beta * (__bfloat162float(v[v_base + 0]) - (s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]));
        float d1 = beta * (__bfloat162float(v[v_base + 1]) - (s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3]));
        float d2 = beta * (__bfloat162float(v[v_base + 2]) - (s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3]));
        float d3 = beta * (__bfloat162float(v[v_base + 3]) - (s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3]));
        __syncthreads();

        s0 += d0 * kv; s1 += d1 * kv; s2 += d2 * kv; s3 += d3 * kv;

        float o0 = warp_sum_f32(s0 * qv), o1 = warp_sum_f32(s1 * qv);
        float o2 = warp_sum_f32(s2 * qv), o3 = warp_sum_f32(s3 * qv);
        if (lane == 0) { s_red[0][wid] = o0; s_red[1][wid] = o1; s_red[2][wid] = o2; s_red[3][wid] = o3; }
        __syncthreads();
        if (ki < 4) {
            float ov = s_red[ki][0] + s_red[ki][1] + s_red[ki][2] + s_red[ki][3];
            out[v_base + ki] = __float2bfloat16_rn(ov);
        }

        if constexpr (SAVE_DELTAS) {
            if (v_blk == 0 && (hv & 1) == 0) {
                k_delta_layer[((static_cast<int64_t>(rslot) * 8 + t) * 16 + hk) * 128 + ki] = kv;
            }
            if (ki == 0) {
                int64_t db = ((static_cast<int64_t>(rslot) * 8 + t) * 32 + hv) * 128 + v0;
                d_delta_layer[db + 0] = d0;
                d_delta_layer[db + 1] = d1;
                d_delta_layer[db + 2] = d2;
                d_delta_layer[db + 3] = d3;
                if (v_blk == 0) {
                    g_delta_layer[(static_cast<int64_t>(rslot) * 8 + t) * 32 + hv] = decay;
                }
            }
        }
    }

    if constexpr (!SAVE_DELTAS) {
        st[st_base + 0 * 128] = s0;
        st[st_base + 1 * 128] = s1;
        st[st_base + 2 * 128] = s2;
        st[st_base + 3 * 128] = s3;
    }
}

__global__ void gdn_fp32_commit_all_layers_k(
    float* __restrict__ ssm_all,
    const float* __restrict__ k_delta_all,
    const float* __restrict__ d_delta_all,
    const float* __restrict__ g_delta_all,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ accept_lens,
    int B, int max_slots, int max_mamba_slots
) {
    // Grid: (32 heads, 16 v_blocks of 8 rows, B * 30 layers)
    const int hv    = blockIdx.x;
    const int v_blk = blockIdx.y;
    const int bz    = blockIdx.z;
    const int bi    = bz % B;
    const int gi    = bz / B;
    const int hk    = hv >> 1;
    const int ki    = threadIdx.x; // 0..127
    const int v0    = v_blk * 8;

    const int rslot = req_slots[bi];
    const int mslot = mamba_slots[bi];
    const int acc   = accept_lens[bi];
    if (acc <= 0) return;

    float* st = ssm_all + ((static_cast<int64_t>(gi) * max_mamba_slots + mslot) * 32 + hv) * (128 * 128);
    const float* k_base = k_delta_all + (static_cast<int64_t>(gi) * max_slots + rslot) * (8 * 16 * 128);
    const float* d_base = d_delta_all + (static_cast<int64_t>(gi) * max_slots + rslot) * (8 * 32 * 128);
    const float* g_base = g_delta_all + (static_cast<int64_t>(gi) * max_slots + rslot) * (8 * 32);

    float s[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = st[(v0 + r) * 128 + ki];

    for (int t = 0; t < acc; ++t) {
        float decay = g_base[t * 32 + hv];
        float kv    = k_base[(t * 16 + hk) * 128 + ki];
        const float* dp = d_base + (t * 32 + hv) * 128 + v0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r] = fmaf(dp[r], kv, s[r] * decay);
        }
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) st[(v0 + r) * 128 + ki] = s[r];
}

static bool g_flashqla_smem_init = false;

} // namespace

void flashqla_gdn_prefill_v3_sm89(
    __nv_bfloat16* q_io,
    __nv_bfloat16* k_io,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* a_in,
    const __nv_bfloat16* b_in,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    void* state_pool_layer,
    bool ssm_fp32,
    int32_t mamba_slot,
    __nv_bfloat16* out,
    int T,
    GdnWorkspace& ws,
    cudaStream_t stream,
    bool qk_already_l2normed
) {
    if (T <= 0) return;
    if (!g_flashqla_smem_init) {
        cudaFuncSetAttribute(sm89_flashqla_fused_fwd_32_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(FusedSmemV3)));
        cudaFuncSetAttribute(sm89_flashqla_fused_fwd_32_k<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(FusedSmemV3)));
        g_flashqla_smem_init = true;
    }

    // 1. Compute g_f32 and beta_bf16
    int gb_blocks = (T * 32 + 255) / 256;
    gdn_pf_prep_g_beta_k<<<gb_blocks, 256, 0, stream>>>(
        a_in, b_in, A_log, dt_bias, ws.pf_g_f32, ws.pf_beta_bf16, T
    );

    // 2. In-place L2 norm of Q and K (skip when already fused into gdn_conv_silu_split_prefill_par_k!)
    if (!qk_already_l2normed) {
        int64_t total_rows = static_cast<int64_t>(T) * 16;
        dim3 g0(static_cast<int>((total_rows + 15) / 16), 2);
        sm89_qk_l2norm_inplace_k<<<g0, 256, 0, stream>>>(q_io, k_io, total_rows);
    }

    // 3. KKT + 32x32 Inverse + g_cs + chunk_g_sum
    int total_chunks = (T + BT - 1) / BT;
    int P = (total_chunks >= 48) ? 2 : 1;
    dim3 g1(total_chunks, 32);
    sm89_flashqla_kkt_solve_32_k<<<g1, 128, 0, stream>>>(
        k_io, ws.pf_g_f32, ws.pf_beta_bf16,
        ws.pf_Ar, ws.pf_g_cs, (P > 1) ? ws.pf_chunk_gsum : nullptr, T
    );

    // 4. Fused FlashQLA v3 Forward + State Pool Update
    dim3 g2(4, 32, P);
    const float scale = 1.0f / std::sqrt(128.0f);
    if (ssm_fp32) {
        sm89_flashqla_fused_fwd_32_k<true><<<g2, 128, sizeof(FusedSmemV3), stream>>>(
            q_io, k_io, v_in, ws.pf_Ar, ws.pf_g_cs, (P > 1) ? ws.pf_chunk_gsum : nullptr,
            ws.pf_beta_bf16, state_pool_layer, mamba_slot, out, T, scale, P
        );
    } else {
        sm89_flashqla_fused_fwd_32_k<false><<<g2, 128, sizeof(FusedSmemV3), stream>>>(
            q_io, k_io, v_in, ws.pf_Ar, ws.pf_g_cs, (P > 1) ? ws.pf_chunk_gsum : nullptr,
            ws.pf_beta_bf16, state_pool_layer, mamba_slot, out, T, scale, P
        );
    }
}

template <bool SSM_IS_BF16>
__global__ void __launch_bounds__(256, 4)
gdn_ragged_prefill_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    void* __restrict__ ssm_layer,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ out
) {
    // Warp-K4 4-Token-Tiled Ragged GDN Prefill:
    // Grid: (32 hv, 4 v_blk of 32 rows, B), Block: 256 threads (8 warps x 32 lanes)
    // Each warp owns 4 V-rows x ALL 128 K-dims (4 floats/lane) -> ZERO SMEM reductions,
    // double-buffered 4-token tile -> ONLY 1 __syncthreads() per 4 tokens (20x fewer barriers!),
    // vectorized uint2/float4 coalesced Q/K/V/SSM I/O!
    const int hv    = blockIdx.x;
    const int v_blk = blockIdx.y; // 0..3
    const int bi    = blockIdx.z;
    const int hk    = hv >> 1;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int lane  = tid & 31;   // 0..31
    const int v0    = v_blk * 32 + wid * 4;
    const int k_off = lane * 4;

    const int mslot = mamba_slots[bi];
    const int past  = past_lens[bi];
    const int t_beg = cu_seqlens[bi];
    const int t_end = cu_seqlens[bi + 1];

    const float alog_exp = __expf(__bfloat162float(A_log[hv]));
    const float dtb      = __bfloat162float(dt_bias[hv]);
    const float q_scale  = rsqrtf(128.0f);

    const int64_t slot_off = static_cast<int64_t>(mslot) * (32 * 128 * 128);
    const int64_t st_base  = slot_off + (static_cast<int64_t>(hv) * 128 + v0) * 128 + k_off;

    float s[4][4];
    if (past > 0) {
        if constexpr (SSM_IS_BF16) {
            const __nv_bfloat16* st = reinterpret_cast<const __nv_bfloat16*>(ssm_layer) + st_base;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint2 raw = *reinterpret_cast<const uint2*>(st + r * 128);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                s[r][0] = f0.x; s[r][1] = f0.y; s[r][2] = f1.x; s[r][3] = f1.y;
            }
        } else {
            const float* st = reinterpret_cast<const float*>(ssm_layer) + st_base;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float4 f = *reinterpret_cast<const float4*>(st + r * 128);
                s[r][0] = f.x; s[r][1] = f.y; s[r][2] = f.z; s[r][3] = f.w;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] = 0.0f; s[r][1] = 0.0f; s[r][2] = 0.0f; s[r][3] = 0.0f;
        }
    }

    __shared__ __align__(16) float s_q[2][4][128]; // 4 KB
    __shared__ __align__(16) float s_k[2][4][128]; // 4 KB
    __shared__ float s_decay[2][4];
    __shared__ float s_beta[2][4];

    int buf = 0;
    for (int gt0 = t_beg; gt0 < t_end; gt0 += 4, buf ^= 1) {
        const int n_cur = min(4, t_end - gt0);
        if (wid < n_cur) {
            const int gt = gt0 + wid;
            uint2 q_raw = __ldg(reinterpret_cast<const uint2*>(q + (static_cast<int64_t>(gt) * 16 + hk) * 128 + k_off));
            uint2 k_raw = __ldg(reinterpret_cast<const uint2*>(k + (static_cast<int64_t>(gt) * 16 + hk) * 128 + k_off));
            float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.x));
            float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.y));
            float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.x));
            float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.y));
            float q2 = warp_sum_f32(qf0.x * qf0.x + qf0.y * qf0.y + qf1.x * qf1.x + qf1.y * qf1.y);
            float k2 = warp_sum_f32(kf0.x * kf0.x + kf0.y * kf0.y + kf1.x * kf1.x + kf1.y * kf1.y);
            float q_inv = rsqrtf(q2 + 1e-6f) * q_scale;
            float k_inv = rsqrtf(k2 + 1e-6f);
            *reinterpret_cast<float4*>(&s_q[buf][wid][k_off]) = make_float4(qf0.x * q_inv, qf0.y * q_inv, qf1.x * q_inv, qf1.y * q_inv);
            *reinterpret_cast<float4*>(&s_k[buf][wid][k_off]) = make_float4(kf0.x * k_inv, kf0.y * k_inv, kf1.x * k_inv, kf1.y * k_inv);
            if (lane == 0) {
                float av = __bfloat162float(__ldg(a + static_cast<int64_t>(gt) * 32 + hv));
                float bv = __bfloat162float(__ldg(b + static_cast<int64_t>(gt) * 32 + hv));
                s_decay[buf][wid] = __expf(-alog_exp * softplus_f32(av + dtb));
                s_beta[buf][wid]  = sigmoid_f32(bv);
            }
        }
        __syncthreads();

        for (int u = 0; u < n_cur; ++u) {
            const int gt = gt0 + u;
            const float4 qv = *reinterpret_cast<const float4*>(&s_q[buf][u][k_off]);
            const float4 kv = *reinterpret_cast<const float4*>(&s_k[buf][u][k_off]);
            const float decay = s_decay[buf][u];
            const float beta  = s_beta[buf][u];
            const int64_t v_base = (static_cast<int64_t>(gt) * 32 + hv) * 128 + v0;
            uint2 v_raw = __ldg(reinterpret_cast<const uint2*>(v + v_base));
            float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
            float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
            float vv[4] = {vf0.x, vf0.y, vf1.x, vf1.y};
            float ov[4];

#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[r][0] *= decay;
                s[r][1] *= decay;
                s[r][2] *= decay;
                s[r][3] *= decay;
                float pred = warp_sum_f32(s[r][0] * kv.x + s[r][1] * kv.y + s[r][2] * kv.z + s[r][3] * kv.w);
                float dr = beta * (vv[r] - pred);
                s[r][0] = fmaf(dr, kv.x, s[r][0]);
                s[r][1] = fmaf(dr, kv.y, s[r][1]);
                s[r][2] = fmaf(dr, kv.z, s[r][2]);
                s[r][3] = fmaf(dr, kv.w, s[r][3]);
                ov[r] = warp_sum_f32(s[r][0] * qv.x + s[r][1] * qv.y + s[r][2] * qv.z + s[r][3] * qv.w);
            }
            if (lane == 0) {
                __nv_bfloat162 o01 = __floats2bfloat162_rn(ov[0], ov[1]);
                __nv_bfloat162 o23 = __floats2bfloat162_rn(ov[2], ov[3]);
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<const uint32_t*>(&o01);
                out_u2.y = *reinterpret_cast<const uint32_t*>(&o23);
                *reinterpret_cast<uint2*>(out + v_base) = out_u2;
            }
        }
    }

    if constexpr (SSM_IS_BF16) {
        __nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(ssm_layer) + st_base;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            __nv_bfloat162 b01 = __floats2bfloat162_rn(s[r][0], s[r][1]);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(s[r][2], s[r][3]);
            uint2 u2;
            u2.x = *reinterpret_cast<const uint32_t*>(&b01);
            u2.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(st + r * 128) = u2;
        }
    } else {
        float* st = reinterpret_cast<float*>(ssm_layer) + st_base;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            *reinterpret_cast<float4*>(st + r * 128) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
        }
    }
}

void gdn_conv_silu_split_batched_sm89(
    const __nv_bfloat16* qkvzba,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state_layer,
    __nv_bfloat16* conv_raw_layer,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    __nv_bfloat16* z_out,
    __nv_bfloat16* b_out,
    __nv_bfloat16* a_out,
    int B, int W, bool save_raw_for_commit,
    cudaStream_t stream,
    const TreeVerifyState* tree_state,
    const int32_t* d_cu_seqlens
) {
    if (B <= 0 || (W <= 0 && d_cu_seqlens == nullptr)) return;
    dim3 grid((12352 + 255) / 256, B);
    if (save_raw_for_commit) {
        gdn_conv_silu_split_batched_k<true><<<grid, 256, 0, stream>>>(
            qkvzba, conv_w, conv_state_layer, conv_raw_layer,
            d_req_slots, d_mamba_slots, d_past_lens,
            q_out, k_out, v_out, z_out, b_out, a_out, B, W, tree_state, nullptr
        );
    } else {
        gdn_conv_silu_split_batched_k<false><<<grid, 256, 0, stream>>>(
            qkvzba, conv_w, conv_state_layer, nullptr,
            d_req_slots, d_mamba_slots, d_past_lens,
            q_out, k_out, v_out, z_out, b_out, a_out, B, W, nullptr, d_cu_seqlens
        );
    }
}

void gdn_ragged_prefill_sm89(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    void* ssm_layer,
    bool ssm_fp32,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_cu_seqlens,
    __nv_bfloat16* out,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(32, 4, B);
    if (!ssm_fp32) {
        gdn_ragged_prefill_k<true><<<grid, 256, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, ssm_layer, d_mamba_slots, d_past_lens, d_cu_seqlens, out
        );
    } else {
        gdn_ragged_prefill_k<false><<<grid, 256, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, ssm_layer, d_mamba_slots, d_past_lens, d_cu_seqlens, out
        );
    }
}

void gdn_conv_commit_batched_sm89(
    __nv_bfloat16* gdn_conv_state_all,
    const __nv_bfloat16* conv_raw_all,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_accept_lens,
    int B, int max_slots, int max_mamba_slots,
    cudaStream_t stream,
    const TreeVerifyState* tree_state
) {
    if (B <= 0) return;
    dim3 grid(8192 / 256, B, 30);
    gdn_conv_commit_all_layers_k<<<grid, 256, 0, stream>>>(
        gdn_conv_state_all, conv_raw_all,
        d_req_slots, d_mamba_slots, d_past_lens, d_accept_lens,
        B, max_slots, max_mamba_slots, tree_state
    );
}

void gdn_replayssm_v8_verify_bf16_sm89(
    int gi,
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* h0_layer,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    __nv_bfloat16* out,
    int B, int W,
    GdnWorkspace& ws,
    cudaStream_t stream,
    const TreeVerifyState* tree_state
) {
    if (B <= 0 || W <= 0) return;
    const int64_t d_l = static_cast<int64_t>(gi) * ws.max_slots * 32 * MAX_L * 128;
    const int64_t k_l = static_cast<int64_t>(gi) * ws.max_slots * 16 * MAX_L * 128;
    const int64_t g_l = static_cast<int64_t>(gi) * ws.max_slots * 32 * MAX_L;
    const float scale = 1.0f / std::sqrt(128.0f);
    // BV=32 for small B<=2 (more CTAs = 4*32*B = 128..256), BV=64 for B>=3 (half H0 loads!)
    if (B <= 2) {
        dim3 grid(128 / 32, B, 32);
        sm89_gdn_replayssm_v8_k<32><<<grid, 128, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, out, h0_layer,
            ws.d_cache + d_l, ws.k_cache + k_l, ws.g_cache + g_l,
            d_req_slots, d_mamba_slots, ws.write_pos, ws.cache_base, W, scale, tree_state
        );
    } else {
        dim3 grid(128 / 64, B, 32);
        sm89_gdn_replayssm_v8_k<64><<<grid, 128, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, out, h0_layer,
            ws.d_cache + d_l, ws.k_cache + k_l, ws.g_cache + g_l,
            d_req_slots, d_mamba_slots, ws.write_pos, ws.cache_base, W, scale, tree_state
        );
    }
}

void gdn_replayssm_commit_bf16_sm89(
    __nv_bfloat16* h0_all,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_accept_lens,
    int B,
    GdnWorkspace& ws,
    cudaStream_t stream
) {
    if (B <= 0) return;
    replayssm_commit_prescan_k<<<1, 32, 0, stream>>>(
        ws.commit_scratch, d_req_slots, d_mamba_slots, d_accept_lens,
        ws.write_pos, ws.cache_base, B, /*force_flush_all=*/false
    );
    commit_fold_tc_sm89_k<<<384, 256, 0, stream>>>(
        ws.commit_scratch, h0_all, ws.d_cache, ws.k_cache, ws.g_cache,
        ws.max_slots, ws.max_mamba_slots
    );
}

void gdn_replayssm_force_flush_slot_bf16_sm89(
    __nv_bfloat16* h0_all,
    int32_t req_slot,
    int32_t mamba_slot,
    GdnWorkspace& ws,
    cudaStream_t stream
) {
    if (ws.ssm_fp32 || !ws.commit_scratch || req_slot < 0 || req_slot >= ws.max_slots) return;
    // Reuse pf_state_idx/pf_cu_seqlens? Safer: tiny async copy via kernel args!
    int32_t h_pair[2] = {req_slot, mamba_slot};
    // Use commit_scratch->pad[0..1] as 2-int device staging (unused during prescan!)
    int32_t* d_pair = &ws.commit_scratch->pad[0];
    cudaMemcpyAsync(d_pair, h_pair, sizeof(h_pair), cudaMemcpyHostToDevice, stream);
    replayssm_commit_prescan_k<<<1, 32, 0, stream>>>(
        ws.commit_scratch, d_pair + 0, d_pair + 1, nullptr,
        ws.write_pos, ws.cache_base, 1, /*force_flush_all=*/true
    );
    commit_fold_tc_sm89_k<<<384, 256, 0, stream>>>(
        ws.commit_scratch, h0_all, ws.d_cache, ws.k_cache, ws.g_cache,
        ws.max_slots, ws.max_mamba_slots
    );
}

void gdn_replayssm_reset_req_slot_sm89(
    int32_t req_slot,
    GdnWorkspace& ws,
    cudaStream_t stream
) {
    if (!ws.write_pos || req_slot < 0 || req_slot >= ws.max_slots) return;
    replayssm_reset_slot_k<<<1, 32, 0, stream>>>(ws.write_pos, ws.cache_base, req_slot);
}

void gdn_fp32_verify_batched_sm89(
    int gi,
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_layer,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    __nv_bfloat16* out,
    int B, int W, bool save_deltas_for_commit,
    GdnWorkspace& ws,
    cudaStream_t stream
) {
    if (B <= 0 || W <= 0) return;
    dim3 grid(32, 32, B);
    if (save_deltas_for_commit) {
        const int64_t kl = static_cast<int64_t>(gi) * ws.max_slots * 8 * 16 * 128;
        const int64_t dl = static_cast<int64_t>(gi) * ws.max_slots * 8 * 32 * 128;
        const int64_t gl = static_cast<int64_t>(gi) * ws.max_slots * 8 * 32;
        gdn_fp32_verify_batched_k<true><<<grid, 128, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, ssm_layer,
            ws.fp32_k_delta + kl, ws.fp32_d_delta + dl, ws.fp32_g_delta + gl,
            d_req_slots, d_mamba_slots, out, W
        );
    } else {
        gdn_fp32_verify_batched_k<false><<<grid, 128, 0, stream>>>(
            q, k, v, a, b, A_log, dt_bias, ssm_layer,
            nullptr, nullptr, nullptr,
            d_req_slots, d_mamba_slots, out, W
        );
    }
}

void gdn_fp32_commit_batched_sm89(
    float* ssm_all,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_accept_lens,
    int B,
    GdnWorkspace& ws,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(32, 16, B * 30);
    gdn_fp32_commit_all_layers_k<<<grid, 128, 0, stream>>>(
        ssm_all, ws.fp32_k_delta, ws.fp32_d_delta, ws.fp32_g_delta,
        d_req_slots, d_mamba_slots, d_accept_lens,
        B, ws.max_slots, ws.max_mamba_slots
    );
}

} // namespace magnon::sm89
