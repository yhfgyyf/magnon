// Magnon SM89 Fused Hyper-Connection (HC) Kernels — Pure CUDA/PTX, Zero Spill, Zero PyTorch

#include "magnon/kernels/hc_sm89.hpp"

#include <cstdint>
#include <cmath>
#include <type_traits>

namespace magnon::sm89 {
namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float exact_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void unpack8_bf16(const int4& v, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i + 0] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ float dot8_f_bf16(const float a[8], const int4& bv) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&bv);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        acc = fmaf(a[2 * i + 0], f.x, acc);
        acc = fmaf(a[2 * i + 1], f.y, acc);
    }
    return acc;
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int sb = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(sb));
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

__device__ __forceinline__ uint32_t smem_u32_hc(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int4 ld_cs_i4_hc(const void* p) {
    int4 v;
    asm volatile("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_cs_i4_hc(void* p, int4 v) {
    asm volatile("st.global.cs.v4.s32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// ----------------------------------------------------------------------------
// 1A. Small-M HC Mix (M <= 16)
// ----------------------------------------------------------------------------
template <int MAX_M>
__global__ void hc_mix_down_small_m_k(
    const __nv_bfloat16* __restrict__ x_normed,
    const __nv_bfloat16* __restrict__ w_down,
    __nv_bfloat16* __restrict__ h_out,
    int M
) {
    constexpr int D = 8192;
    constexpr int R = 256;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int4* w_row = reinterpret_cast<const int4*>(w_down + static_cast<int64_t>(r) * D);
#pragma unroll
    for (int k4 = tid; k4 < (D / 8); k4 += 256) {
        int4 wv = w_row[k4];
        float wf[8];
        unpack8_bf16(wv, wf);
        for (int m = 0; m < M; ++m) {
            const int4* x_row = reinterpret_cast<const int4*>(x_normed + static_cast<int64_t>(m) * D);
            acc[m] += dot8_f_bf16(wf, x_row[k4]);
        }
    }

    __shared__ float smem[8][MAX_M];
    for (int m = 0; m < M; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[warp_id][m] = s;
    }
    __syncthreads();

    if (tid < M) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += smem[w][tid];
        float v = total * 0.25f;
        h_out[tid * R + r] = __float2bfloat16_rn(v * exact_sigmoid(v));
    }
}

template <int MAX_M>
__global__ void hc_mix_up_fuse_small_m_k(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ x_normed,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int j = blockIdx.x * 8 + warp_id;

    __shared__ __nv_bfloat16 s_h[MAX_M][R];
    const int total_int4 = M * (R / 8);
    const int4* h_in4 = reinterpret_cast<const int4*>(h_in);
    int4* s_h4 = reinterpret_cast<int4*>(&s_h[0][0]);
    for (int idx = tid; idx < total_int4; idx += 256) {
        s_h4[idx] = h_in4[idx];
    }
    __syncthreads();

    float out_acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) out_acc[m] = 0.0f;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int row_idx = c * HS + j;
        int4 wv = reinterpret_cast<const int4*>(w_up + static_cast<int64_t>(row_idx) * R)[lane];
        float wf[8];
        unpack8_bf16(wv, wf);

        for (int m = 0; m < M; ++m) {
            int4 hv = reinterpret_cast<const int4*>(&s_h[m][0])[lane];
            float d = warp_reduce_sum(dot8_f_bf16(wf, hv));
            if (lane == 0) {
                float g = exact_sigmoid(d);
                float xv = __bfloat162float(x_normed[static_cast<int64_t>(m) * D + row_idx]);
                out_acc[m] = fmaf(g, xv, out_acc[m]);
            }
        }
    }

    if (lane == 0) {
        for (int m = 0; m < M; ++m) {
            out[static_cast<int64_t>(m) * HS + j] = __float2bfloat16_rn(out_acc[m] * 0.25f);
        }
    }
}

// ----------------------------------------------------------------------------
// 1B. Large-M HC Mix Up+Fuse (SM89 BF16 m16n8k16 MMA)
// ----------------------------------------------------------------------------
__global__ void scale_silu_bf16_inplace_k(__nv_bfloat16* __restrict__ h, int64_t numel) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = numel >> 3;
    if (idx4 < n4) {
        int4 v = reinterpret_cast<int4*>(h)[idx4];
        __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(v2[i]);
            float x0 = f.x * 0.25f;
            float x1 = f.y * 0.25f;
            v2[i] = __floats2bfloat162_rn(x0 * exact_sigmoid(x0), x1 * exact_sigmoid(x1));
        }
        reinterpret_cast<int4*>(h)[idx4] = v;
    }
}

template <int BM, int WARP_M, int WARP_N>
__global__ void __launch_bounds__(256, 2) hc_mix_up_fuse_mma_v2_k(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ x_normed,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    static_assert(WARP_M * WARP_N == 8, "Requires 8 warps");
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int WN_COLS = BN / WARP_N;
    constexpr int NT = WN_COLS / 8;
    constexpr int NP = NT / 2;

    __shared__ __align__(128) __nv_bfloat16 s_h[BM][R];
    __shared__ __align__(128) __nv_bfloat16 s_w[2][BN][BK];

    const int j0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int wm = warp_id / WARP_N;
    const int wn = warp_id % WARP_N;
    const int wn_col_base = wn * WN_COLS;

    constexpr int H_ITERS = (BM * 32) / 256;
#pragma unroll
    for (int it = 0; it < H_ITERS; ++it) {
        const int lin = it * 256 + tid;
        const int r = lin >> 5;
        const int ch = lin & 31;
        const int phys_ch = ch ^ (r & 7);
        const int gm = m0 + r;
        cp_async_ca_16(&s_h[r][phys_ch * 8],
                       h_in + static_cast<int64_t>(gm) * R + ch * 8,
                       gm < M);
    }
    asm volatile("cp.async.commit_group;\n");

    float out_acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        out_acc[nt][0] = out_acc[nt][1] = out_acc[nt][2] = out_acc[nt][3] = 0.0f;
    }

    auto load_w_tile = [&](int stage, int c, int k_tile) {
        const int k_base = k_tile * BK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lin = it * 256 + tid;
            const int r = lin >> 3;
            const int ch = lin & 7;
            const int phys_ch = ch ^ (r & 7);
            const int w_row = c * HS + j0 + r;
            cp_async_ca_16(&s_w[stage][r][phys_ch * 8],
                           w_up + static_cast<int64_t>(w_row) * R + k_base + ch * 8,
                           true);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int wr0 = wm * 16 + gid;
    const int wr1 = wr0 + 8;
    const int a_ld_row = wm * 16 + (lane & 15);
    const int a_ld_c_off = lane >> 4;
    const int b_ld_r_off = ((lane >> 4) * 8) + (lane & 7);
    const int b_ld_c_off = (lane >> 3) & 1;

    load_w_tile(0, 0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // Fused in-SMEM scale_silu(0.25 * h) -> eliminates 81 global R/W kernel launches per chunk!
    {
        __nv_bfloat162* sh2 = reinterpret_cast<__nv_bfloat162*>(&s_h[0][0]);
        constexpr int SH2_ITERS = (BM * R) / (2 * 256);
#pragma unroll
        for (int it = 0; it < SH2_ITERS; ++it) {
            int idx = it * 256 + tid;
            float2 f = __bfloat1622float2(sh2[idx]);
            float x0 = f.x * 0.25f;
            float x1 = f.y * 0.25f;
            sh2[idx] = __floats2bfloat162_rn(x0 * exact_sigmoid(x0), x1 * exact_sigmoid(x1));
        }
        __syncthreads();
    }

    for (int c = 0; c < 4; ++c) {
        float gate_acc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            gate_acc[nt][0] = gate_acc[nt][1] = gate_acc[nt][2] = gate_acc[nt][3] = 0.0f;
        }

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < 4) {
                load_w_tile(nxt, c, kt + 1);
            } else if (c + 1 < 4) {
                load_w_tile(nxt, c + 1, 0);
            }

#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int h_ch0 = kt * 8 + kk * 2;
                const int w_ch0 = kk * 2;
                const int ac = h_ch0 + a_ld_c_off;
                uint32_t ap = smem_u32_hc(&s_h[a_ld_row][(ac ^ (a_ld_row & 7)) * 8]);
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ap));

#pragma unroll
                for (int np = 0; np < NP; ++np) {
                    const int br = wn_col_base + np * 16 + b_ld_r_off;
                    const int bc = w_ch0 + b_ld_c_off;
                    uint32_t bp = smem_u32_hc(&s_w[cur][br][(bc ^ (br & 7)) * 8]);
                    uint32_t b0_e, b1_e, b0_o, b1_o;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(b0_e), "=r"(b1_e), "=r"(b0_o), "=r"(b1_o) : "r"(bp));
                    mma_m16n8k16_bf16(gate_acc[np * 2][0], gate_acc[np * 2][1],
                                      gate_acc[np * 2][2], gate_acc[np * 2][3],
                                      a0, a1, a2, a3, b0_e, b1_e);
                    mma_m16n8k16_bf16(gate_acc[np * 2 + 1][0], gate_acc[np * 2 + 1][1],
                                      gate_acc[np * 2 + 1][2], gate_acc[np * 2 + 1][3],
                                      a0, a1, a2, a3, b0_o, b1_o);
                }
            }

            if (kt + 1 < 4) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        const int gm0 = m0 + wr0;
        const int gm1 = m0 + wr1;
        const bool v0 = (gm0 < M);
        const bool v1 = (gm1 < M);
        const int64_t x_base0 = static_cast<int64_t>(gm0) * D + c * HS + j0 + wn_col_base;
        const int64_t x_base1 = static_cast<int64_t>(gm1) * D + c * HS + j0 + wn_col_base;

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col = nt * 8 + tid_g * 2;
            if (v0) {
                __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x_normed + x_base0 + col);
                float2 xf = __bfloat1622float2(x2);
                out_acc[nt][0] = fmaf(fast_sigmoid(gate_acc[nt][0]), xf.x, out_acc[nt][0]);
                out_acc[nt][1] = fmaf(fast_sigmoid(gate_acc[nt][1]), xf.y, out_acc[nt][1]);
            }
            if (v1) {
                __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x_normed + x_base1 + col);
                float2 xf = __bfloat1622float2(x2);
                out_acc[nt][2] = fmaf(fast_sigmoid(gate_acc[nt][2]), xf.x, out_acc[nt][2]);
                out_acc[nt][3] = fmaf(fast_sigmoid(gate_acc[nt][3]), xf.y, out_acc[nt][3]);
            }
        }

        if (c + 1 < 4) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    __syncthreads();
    constexpr int OUT_STRIDE = 72;
    __nv_bfloat16* s_out = &s_w[0][0][0];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col = wn_col_base + nt * 8 + tid_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(s_out + wr0 * OUT_STRIDE + col) =
            __floats2bfloat162_rn(out_acc[nt][0] * 0.25f, out_acc[nt][1] * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(s_out + wr1 * OUT_STRIDE + col) =
            __floats2bfloat162_rn(out_acc[nt][2] * 0.25f, out_acc[nt][3] * 0.25f);
    }
    __syncthreads();

    constexpr int OUT_ITERS = (BM * 8) / 256;
#pragma unroll
    for (int it = 0; it < OUT_ITERS; ++it) {
        const int lin = it * 256 + tid;
        const int r = lin >> 3;
        const int c8 = (lin & 7) * 8;
        const int gm = m0 + r;
        if (gm < M) {
            uint4 ov = *reinterpret_cast<const uint4*>(s_out + r * OUT_STRIDE + c8);
            *reinterpret_cast<uint4*>(out + static_cast<int64_t>(gm) * HS + j0 + c8) = ov;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Fused HC Combine + Next Grouped GemmaRMSNorm + Next Inject Gates
// ----------------------------------------------------------------------------
template <bool DO_NORM, bool HAS_CUR_GATES, bool HAS_NEXT_WI, bool STREAM_RES>
__global__ void hc_combine_norm_v2_k(
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ normed_residual,
    const __nv_bfloat16* __restrict__ cur_wi,
    const float* __restrict__ cur_gates,
    const __nv_bfloat16* __restrict__ next_wi,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ next_normed_out,
    float* __restrict__ next_gates,
    float eps
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_gates[4];
    if constexpr (!HAS_CUR_GATES) {
        const int4* nr4 = reinterpret_cast<const int4*>(normed_residual + static_cast<int64_t>(m) * D);
        const int4* wi0 = reinterpret_cast<const int4*>(cur_wi + 0 * D);
        const int4* wi1 = reinterpret_cast<const int4*>(cur_wi + 1 * D);
        const int4* wi2 = reinterpret_cast<const int4*>(cur_wi + 2 * D);
        const int4* wi3 = reinterpret_cast<const int4*>(cur_wi + 3 * D);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k4 = tid; k4 < (D / 8); k4 += 256) {
            int4 xv = STREAM_RES ? ld_cs_i4_hc(nr4 + k4) : nr4[k4];
            float xf[8];
            unpack8_bf16(xv, xf);
            d0 += dot8_f_bf16(xf, wi0[k4]);
            d1 += dot8_f_bf16(xf, wi1[k4]);
            d2 += dot8_f_bf16(xf, wi2[k4]);
            d3 += dot8_f_bf16(xf, wi3[k4]);
        }
        d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1);
        d2 = warp_reduce_sum(d2); d3 = warp_reduce_sum(d3);
        __shared__ float s_dots[4][8];
        if (lane == 0) {
            s_dots[0][warp_id] = d0; s_dots[1][warp_id] = d1;
            s_dots[2][warp_id] = d2; s_dots[3][warp_id] = d3;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dots[tid][w];
            s_gates[tid] = 2.0f * exact_sigmoid(tot * 0.25f);
        }
        __syncthreads();
    }

    const int c = tid >> 6;
    const int sub_tid = tid & 63;
    const int sub_warp = sub_tid >> 5;
    const float gate = HAS_CUR_GATES ? cur_gates[static_cast<int64_t>(m) * 4 + c] : s_gates[c];

    const int64_t branch_off = static_cast<int64_t>(m) * D + c * HS;
    const int4* res_b = reinterpret_cast<const int4*>(residual + branch_off);
    const int4* blk_b = reinterpret_cast<const int4*>(block_out + static_cast<int64_t>(m) * HS);
    int4* out_b = reinterpret_cast<int4*>(res_out + branch_off);

    int4 comb_vecs[4];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = it * 64 + sub_tid;
        const int4 r_in = STREAM_RES ? ld_cs_i4_hc(res_b + idx4) : res_b[idx4];
        const int4 b_in = blk_b[idx4];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_in);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b_in);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&comb_vecs[it]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(r2[i]);
            float2 bf = __bfloat1622float2(b2[i]);
            __nv_bfloat162 cv = __floats2bfloat162_rn(fmaf(gate, bf.x, rf.x), fmaf(gate, bf.y, rf.y));
            o2[i] = cv;
            if constexpr (DO_NORM) {
                float2 cf = __bfloat1622float2(cv);
                sq = fmaf(cf.x, cf.x, sq);
                sq = fmaf(cf.y, cf.y, sq);
            }
        }
        if constexpr (STREAM_RES) st_cs_i4_hc(out_b + idx4, comb_vecs[it]);
        else                      out_b[idx4] = comb_vecs[it];
    }

    if constexpr (DO_NORM) {
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[4][2];
        if (lane == 0) s_sq[c][sub_warp] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf((s_sq[c][0] + s_sq[c][1]) * (1.0f / static_cast<float>(HS)) + eps);

        const int4* nw_b = reinterpret_cast<const int4*>(next_norm_w + c * HS);
        int4* norm_out_b = reinterpret_cast<int4*>(next_normed_out + branch_off);
        const int4* nwi0 = HAS_NEXT_WI ? reinterpret_cast<const int4*>(next_wi + 0 * D + c * HS) : nullptr;
        const int4* nwi1 = HAS_NEXT_WI ? reinterpret_cast<const int4*>(next_wi + 1 * D + c * HS) : nullptr;
        const int4* nwi2 = HAS_NEXT_WI ? reinterpret_cast<const int4*>(next_wi + 2 * D + c * HS) : nullptr;
        const int4* nwi3 = HAS_NEXT_WI ? reinterpret_cast<const int4*>(next_wi + 3 * D + c * HS) : nullptr;
        float nd0 = 0.0f, nd1 = 0.0f, nd2 = 0.0f, nd3 = 0.0f;

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = it * 64 + sub_tid;
            const int4 nw_in = nw_b[idx4];
            const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_in);
            const __nv_bfloat162* cv2 = reinterpret_cast<const __nv_bfloat162*>(&comb_vecs[it]);
            int4 n_out_v;
            __nv_bfloat162* no2 = reinterpret_cast<__nv_bfloat162*>(&n_out_v);
            float nf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 cf = __bfloat1622float2(cv2[i]);
                float2 wf = __bfloat1622float2(nw2[i]);
                __nv_bfloat162 nv = __floats2bfloat162_rn(
                    cf.x * inv_rms * (1.0f + wf.x),
                    cf.y * inv_rms * (1.0f + wf.y)
                );
                no2[i] = nv;
                if constexpr (HAS_NEXT_WI) {
                    float2 nvf = __bfloat1622float2(nv);
                    nf[2 * i] = nvf.x;
                    nf[2 * i + 1] = nvf.y;
                }
            }
            norm_out_b[idx4] = n_out_v;
            if constexpr (HAS_NEXT_WI) {
                nd0 += dot8_f_bf16(nf, nwi0[idx4]);
                nd1 += dot8_f_bf16(nf, nwi1[idx4]);
                nd2 += dot8_f_bf16(nf, nwi2[idx4]);
                nd3 += dot8_f_bf16(nf, nwi3[idx4]);
            }
        }
        if constexpr (HAS_NEXT_WI) {
            nd0 = warp_reduce_sum(nd0); nd1 = warp_reduce_sum(nd1);
            nd2 = warp_reduce_sum(nd2); nd3 = warp_reduce_sum(nd3);
            __shared__ float s_nd[4][8];
            if (lane == 0) {
                s_nd[0][warp_id] = nd0; s_nd[1][warp_id] = nd1;
                s_nd[2][warp_id] = nd2; s_nd[3][warp_id] = nd3;
            }
            __syncthreads();
            if (tid < 4) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_nd[tid][w];
                next_gates[static_cast<int64_t>(m) * 4 + tid] = 2.0f * exact_sigmoid(tot * 0.25f);
            }
        }
    }
}

} // namespace

void hc_mix_small_m_sm89(
    const __nv_bfloat16* x_normed,
    const __nv_bfloat16* w_down,
    const __nv_bfloat16* w_up,
    __nv_bfloat16* hc_tmp,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream
) {
    if (M <= 0) return;
    if (M <= 8) {
        hc_mix_down_small_m_k<8><<<256, 256, 0, stream>>>(x_normed, w_down, hc_tmp, M);
        hc_mix_up_fuse_small_m_k<8><<<256, 256, 0, stream>>>(hc_tmp, w_up, x_normed, out, M);
    } else {
        hc_mix_down_small_m_k<16><<<256, 256, 0, stream>>>(x_normed, w_down, hc_tmp, M);
        hc_mix_up_fuse_small_m_k<16><<<256, 256, 0, stream>>>(hc_tmp, w_up, x_normed, out, M);
    }
}

void hc_mix_up_fuse_mma_sm89(
    __nv_bfloat16* h_in,
    const __nv_bfloat16* w_up,
    const __nv_bfloat16* x_normed,
    __nv_bfloat16* out,
    int M,
    cudaStream_t stream
) {
    if (M <= 0) return;
    if (M <= 512) {
        dim3 grid(2048 / 64, (M + 31) / 32);
        hc_mix_up_fuse_mma_v2_k<32, 2, 4><<<grid, 256, 0, stream>>>(h_in, w_up, x_normed, out, M);
    } else {
        dim3 grid(2048 / 64, (M + 63) / 64);
        hc_mix_up_fuse_mma_v2_k<64, 4, 2><<<grid, 256, 0, stream>>>(h_in, w_up, x_normed, out, M);
    }
}

void hc_combine_and_norm_sm89(
    const __nv_bfloat16* block_out,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* normed_residual,
    const __nv_bfloat16* cur_wi,
    const float* cur_gates,
    const __nv_bfloat16* next_wi,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* res_out,
    __nv_bfloat16* next_normed_out,
    float* next_gates_out,
    int M,
    float eps,
    bool stream_res,
    cudaStream_t stream
) {
    if (M <= 0) return;
    const bool do_norm = (next_norm_w != nullptr && next_normed_out != nullptr);
    const bool has_cg  = (cur_gates != nullptr);
    const bool has_nwi = do_norm && (next_wi != nullptr && next_gates_out != nullptr);

    auto launch = [&](auto dn, auto hcg, auto hnw, auto sr) {
        hc_combine_norm_v2_k<decltype(dn)::value, decltype(hcg)::value, decltype(hnw)::value, decltype(sr)::value>
            <<<M, 256, 0, stream>>>(
                block_out, residual, normed_residual, cur_wi, cur_gates,
                next_wi, next_norm_w, res_out, next_normed_out, next_gates_out, eps
            );
    };
    if (do_norm) {
        if (has_cg) {
            if (has_nwi) {
                if (stream_res) launch(std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{});
                else            launch(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{});
            } else {
                if (stream_res) launch(std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{});
                else            launch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
            }
        } else {
            if (has_nwi) {
                if (stream_res) launch(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
                else            launch(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            } else {
                if (stream_res) launch(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
                else            launch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            }
        }
    } else {
        if (has_cg) launch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else        launch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    }
}

} // namespace magnon::sm89
