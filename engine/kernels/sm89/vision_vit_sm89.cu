// Magnon SM89 Zero-Spill Vision Tower CUDA Kernels (Qwen4 27-Layer BF16 ViT)

#include "magnon/models/vision_model.hpp"
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace magnon::vision {

namespace {

// Exact FP64-computed 10000^(-2*j / 36) for j = 0..17 (eliminates runtime powf!)
__device__ __constant__ const float c_vis_rope_inv_freq[18] = {
    1.0000000000e+00f, 5.9948425032e-01f, 3.5938136638e-01f, 2.1544346900e-01f,
    1.2915496650e-01f, 7.7426368268e-02f, 4.6415888336e-02f, 2.7825594022e-02f,
    1.6681005372e-02f, 1.0000000000e-02f, 5.9948425032e-03f, 3.5938136638e-03f,
    2.1544346900e-03f, 1.2915496650e-03f, 7.7426368268e-04f, 4.6415888336e-04f,
    2.7825594022e-04f, 1.6681005372e-04f
};

// 1. Add patch_proj bias + bilinear-interpolated 48x48 pos_embed in (t, bh, bw, mh, mw) order
__global__ void vision_bias_pos_embed_bilinear_k(
    __nv_bfloat16* __restrict__ x,               // [N, 1152]
    const __nv_bfloat16* __restrict__ bias,      // [1152]
    const __nv_bfloat16* __restrict__ pos_table, // [48 * 48, 1152]
    int grid_t, int grid_h, int grid_w
) {
    // Grid: N patches, Block: 256 threads
    int n = blockIdx.x;
    int per_frame = grid_h * grid_w;
    if (n >= grid_t * per_frame) return;

    int local = n % per_frame;
    int w_merge = grid_w >> 1;
    int blk = local >> 2;
    int sub = local & 3;
    int bh = blk / w_merge;
    int bw = blk % w_merge;
    int mh = sub >> 1;
    int mw = sub & 1;
    int ph = bh * 2 + mh;
    int pw = bw * 2 + mw;

    constexpr int SIDE = VisionConfig::POS_GRID_SIDE; // 48
    // Exact match to torch.linspace(0, 47, h/w)
    float h_idx = (grid_h > 1) ? (float(ph) * float(SIDE - 1) / float(grid_h - 1)) : 0.0f;
    float w_idx = (grid_w > 1) ? (float(pw) * float(SIDE - 1) / float(grid_w - 1)) : 0.0f;

    int hf = min(max(static_cast<int>(floorf(h_idx)), 0), SIDE - 1);
    int wf = min(max(static_cast<int>(floorf(w_idx)), 0), SIDE - 1);
    int hc = min(hf + 1, SIDE - 1);
    int wc = min(wf + 1, SIDE - 1);
    float dh = h_idx - float(hf);
    float dw = w_idx - float(wf);

    // Match qwen3_vl.py fast_pos_embed_interpolate_from_list (weights cast to BF16)
    float w11 = __bfloat162float(__float2bfloat16_rn(dh * dw));
    float w10 = __bfloat162float(__float2bfloat16_rn(dh - dh * dw));
    float w01 = __bfloat162float(__float2bfloat16_rn(dw - dh * dw));
    float w00 = __bfloat162float(__float2bfloat16_rn(1.0f - dh - (dw - dh * dw)));

    const __nv_bfloat16* p00 = pos_table + static_cast<int64_t>(hf * SIDE + wf) * VisionConfig::HIDDEN_SIZE;
    const __nv_bfloat16* p01 = pos_table + static_cast<int64_t>(hf * SIDE + wc) * VisionConfig::HIDDEN_SIZE;
    const __nv_bfloat16* p10 = pos_table + static_cast<int64_t>(hc * SIDE + wf) * VisionConfig::HIDDEN_SIZE;
    const __nv_bfloat16* p11 = pos_table + static_cast<int64_t>(hc * SIDE + wc) * VisionConfig::HIDDEN_SIZE;
    __nv_bfloat16* xn = x + static_cast<int64_t>(n) * VisionConfig::HIDDEN_SIZE;

    for (int d = threadIdx.x; d < VisionConfig::HIDDEN_SIZE; d += blockDim.x) {
        float pe = __bfloat162float(p00[d]) * w00
                 + __bfloat162float(p01[d]) * w01
                 + __bfloat162float(p10[d]) * w10
                 + __bfloat162float(p11[d]) * w11;
        float v = __bfloat162float(xn[d]) + __bfloat162float(bias[d]) + pe;
        xn[d] = __float2bfloat16_rn(v);
    }
}

// 2A. Vectorized 1-Pass-HBM FP32-accumulated LayerNorm (uint4 + SMEM cache -> reads HBM once!)
__global__ void __launch_bounds__(128) vision_layernorm_u4_k(
    const uint4* __restrict__ x_u4,
    const uint4* __restrict__ w_u4,
    const uint4* __restrict__ b_u4,
    uint4*       __restrict__ y_u4,
    int D, float eps
) {
    const int n = blockIdx.x;
    const int n_u4 = D >> 3;
    const uint4* xn = x_u4 + static_cast<int64_t>(n) * n_u4;
    uint4*       yn = y_u4 + static_cast<int64_t>(n) * n_u4;

    __shared__ __align__(16) uint4 s_x[256]; // up to D=2048 (D=1152 -> 144 uint4 = 2.3 KB)
    const bool use_smem = (n_u4 <= 256);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 v = xn[i];
        if (use_smem) s_x[i] = v;
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            sum += f.x + f.y;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ float sw[4];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sw[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) sw[0] = tot / float(D);
    }
    __syncthreads();
    const float mean = sw[0];
    const uint4* xsrc = use_smem ? s_x : xn;

    // Exact 2-pass variance formula (x - mean)^2 from SMEM (0 extra HBM reads!)
    float var = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 v = xsrc[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            float dx = f.x - mean;
            float dy = f.y - mean;
            var += dx * dx + dy * dy;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    __syncthreads();
    if (lane == 0) sw[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) sw[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv_std = sw[0];

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        uint4 xv = xsrc[i];
        uint4 wv = w_u4[i];
        uint4 bv = b_u4[i];
        const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
        uint4 out;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(px[j]);
            float2 fw = __bfloat1622float2(pw[j]);
            float2 fb = __bfloat1622float2(pb[j]);
            po[j] = __floats2bfloat162_rn(
                (fx.x - mean) * inv_std * fw.x + fb.x,
                (fx.y - mean) * inv_std * fw.y + fb.y
            );
        }
        yn[i] = out;
    }
}

// 2B. Scalar Reference LayerNorm (MAGNON_NO_VIS_OPT=1 for A/B)
__global__ void vision_layernorm_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    int D, float eps
) {
    int n = blockIdx.x;
    const __nv_bfloat16* xn = x + static_cast<int64_t>(n) * D;
    __nv_bfloat16* yn = y + static_cast<int64_t>(n) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sum += __bfloat162float(xn[d]);
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    __shared__ float sw[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sw[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) sw[0] = tot / float(D);
    }
    __syncthreads();
    float mean = sw[0];
    __syncthreads();

    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = __bfloat162float(xn[d]) - mean;
        var += diff * diff;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    if (lane == 0) sw[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) sw[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    float inv_std = sw[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float norm = (__bfloat162float(xn[d]) - mean) * inv_std;
        float out = norm * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        yn[d] = __float2bfloat16_rn(out);
    }
}

// 3A. Warp-Aligned, Zero-SMEM, Constant-Freq 2D RoPE QKV Split (288 threads = 9 full warps = 8 heads x 36 pairs!)
__global__ void __launch_bounds__(288) vision_qkv_split_rope2d_opt_k(
    const __nv_bfloat16* __restrict__ qkv,      // [N, 3456]
    const __nv_bfloat16* __restrict__ qkv_bias, // [3456]
    __nv_bfloat16* __restrict__ q_out,          // [N, 16, 72]
    __nv_bfloat16* __restrict__ k_out,          // [N, 16, 72]
    __nv_bfloat16* __restrict__ v_out,          // [N, 16, 72]
    int grid_t, int grid_h, int grid_w
) {
    // Grid: (N, 2), Block: 288 threads (8 heads x 36 rotary pairs = 288 = 9 exact warps, 0 wasted lanes!)
    const int n = blockIdx.x;
    const int per_frame = grid_h * grid_w;
    if (n >= grid_t * per_frame) return;

    const int local_h = threadIdx.x / 36;           // 0..7
    const int j       = threadIdx.x - local_h * 36; // 0..35 (rotary pair (j, j+36))
    const int h       = blockIdx.y * 8 + local_h;   // 0..15

    const int local   = n % per_frame;
    const int w_merge = grid_w >> 1;
    const int blk     = local >> 2;
    const int sub     = local & 3;
    const int ph      = (blk / w_merge) * 2 + (sub >> 1);
    const int pw      = (blk % w_merge) * 2 + (sub & 1);

    const int f_idx = (j < 18) ? j : (j - 18);
    const float pos = (j < 18) ? float(ph) : float(pw);
    const float angle = pos * c_vis_rope_inv_freq[f_idx];
    float sn, cs;
    sincosf(angle, &sn, &cs);

    const int col_q0 = h * 72 + j;
    const int col_q1 = col_q0 + 36;
    const int col_k0 = 1152 + col_q0;
    const int col_k1 = 1152 + col_q1;
    const int col_v0 = 2304 + col_q0;
    const int col_v1 = 2304 + col_q1;

    const __nv_bfloat16* row = qkv + static_cast<int64_t>(n) * 3456;
    const float q0 = __bfloat162float(row[col_q0]) + __bfloat162float(__ldg(qkv_bias + col_q0));
    const float q1 = __bfloat162float(row[col_q1]) + __bfloat162float(__ldg(qkv_bias + col_q1));
    const float k0 = __bfloat162float(row[col_k0]) + __bfloat162float(__ldg(qkv_bias + col_k0));
    const float k1 = __bfloat162float(row[col_k1]) + __bfloat162float(__ldg(qkv_bias + col_k1));
    const float v0 = __bfloat162float(row[col_v0]) + __bfloat162float(__ldg(qkv_bias + col_v0));
    const float v1 = __bfloat162float(row[col_v1]) + __bfloat162float(__ldg(qkv_bias + col_v1));

    const int64_t out_base = (static_cast<int64_t>(n) * 16 + h) * 72;
    q_out[out_base + j]      = __float2bfloat16_rn(q0 * cs - q1 * sn);
    q_out[out_base + j + 36] = __float2bfloat16_rn(q0 * sn + q1 * cs);
    k_out[out_base + j]      = __float2bfloat16_rn(k0 * cs - k1 * sn);
    k_out[out_base + j + 36] = __float2bfloat16_rn(k0 * sn + k1 * cs);
    v_out[out_base + j]      = __float2bfloat16_rn(v0);
    v_out[out_base + j + 36] = __float2bfloat16_rn(v1);
}

// 3B. Scalar Reference QKV Split + 2D RoPE (MAGNON_NO_VIS_OPT=1 for A/B)
__global__ void vision_qkv_split_rope2d_k(
    const __nv_bfloat16* __restrict__ qkv,      // [N, 3456]
    const __nv_bfloat16* __restrict__ qkv_bias, // [3456]
    __nv_bfloat16* __restrict__ q_out,          // [N, 16, 72]
    __nv_bfloat16* __restrict__ k_out,          // [N, 16, 72]
    __nv_bfloat16* __restrict__ v_out,          // [N, 16, 72]
    int grid_t, int grid_h, int grid_w
) {
    // Grid: (N, 16), Block: 72 threads (or 96 threads, d < 72 active)
    int n = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int per_frame = grid_h * grid_w;
    if (n >= grid_t * per_frame) return;

    int local = n % per_frame;
    int w_merge = grid_w >> 1;
    int blk = local >> 2;
    int sub = local & 3;
    int ph = (blk / w_merge) * 2 + (sub >> 1);
    int pw = (blk % w_merge) * 2 + (sub & 1);

    __shared__ float sq[72];
    __shared__ float sk[72];
    float vv = 0.0f;
    if (d < VisionConfig::HEAD_DIM) {
        int col_q = h * 72 + d;
        int col_k = 1152 + col_q;
        int col_v = 2304 + col_q;
        const __nv_bfloat16* row = qkv + static_cast<int64_t>(n) * 3456;
        sq[d] = __bfloat162float(row[col_q]) + __bfloat162float(qkv_bias[col_q]);
        sk[d] = __bfloat162float(row[col_k]) + __bfloat162float(qkv_bias[col_k]);
        vv = __bfloat162float(row[col_v]) + __bfloat162float(qkv_bias[col_v]);
    }
    __syncthreads();

    if (d >= VisionConfig::HEAD_DIM) return;

    // 2D RoPE angle for dim pair j = d % 36:
    // j in [0..17] -> ph with freq 10000^(-2*j / 36)
    // j in [18..35] -> pw with freq 10000^(-2*(j-18) / 36)
    int j = (d < 36) ? d : (d - 36);
    int f_idx = (j < 18) ? j : (j - 18);
    float pos = (j < 18) ? float(ph) : float(pw);
    float inv_freq = powf(VisionConfig::ROPE_THETA, -float(2 * f_idx) / float(VisionConfig::ROTARY_DIM));
    float angle = pos * inv_freq;
    float cs = cosf(angle);
    float sn = sinf(angle);

    float qo, ko;
    if (d < 36) {
        qo = sq[d] * cs - sq[d + 36] * sn;
        ko = sk[d] * cs - sk[d + 36] * sn;
    } else {
        qo = sq[j] * sn + sq[d] * cs;
        ko = sk[j] * sn + sk[d] * cs;
    }

    int64_t out_idx = (static_cast<int64_t>(n) * 16 + h) * 72 + d;
    q_out[out_idx] = __float2bfloat16_rn(qo);
    k_out[out_idx] = __float2bfloat16_rn(ko);
    v_out[out_idx] = __float2bfloat16_rn(vv);
}

// 4. Bidirectional Multi-Head FlashAttention-2 (16 heads, D=72, SM89 BF16 Tensor Core mma.m16n8k16, exact FP32 online softmax)
__global__ void __launch_bounds__(128, 2) vision_full_attn_k(
    const __nv_bfloat16* __restrict__ q,   // [N, 16, 72]
    const __nv_bfloat16* __restrict__ k,   // [N, 16, 72]
    const __nv_bfloat16* __restrict__ v,   // [N, 16, 72]
    __nv_bfloat16* __restrict__ out,       // [N, 16, 72]
    int N
) {
    // Grid: ((N + 63) / 64, 16), Block: 128 threads (4 warps x 16 query rows = 64 queries/CTA)
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int D = 72;
    constexpr int DP = 80; // padded to multiple of 16 for mma.m16n8k16 & 16B alignment
    constexpr int64_t ROW_STRIDE = 16 * D; // 1152

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int h = blockIdx.y;
    const int q_base = blockIdx.x * BR + wid * 16;
    const int r0 = q_base + g;
    const int r1 = q_base + g + 8;

    const float scale = rsqrtf(float(D));

    __shared__ __align__(16) uint16_t sK[BC][DP];
    __shared__ __align__(16) uint16_t sV[BC][DP];

    // Load Q [16 x 80] once into registers (5 k-tiles of 16; cols 72..79 zero-padded)
    uint32_t q_reg[5][4];
    auto load_q_pair = [&](int row, int col) -> uint32_t {
        if (row < N && col < D) {
            return *reinterpret_cast<const uint32_t*>(q + static_cast<int64_t>(row) * ROW_STRIDE + h * D + col);
        }
        return 0u;
    };
    #pragma unroll
    for (int kt = 0; kt < 5; ++kt) {
        const int k0 = kt * 16;
        q_reg[kt][0] = load_q_pair(r0, k0 + 2 * t);
        q_reg[kt][1] = load_q_pair(r1, k0 + 2 * t);
        q_reg[kt][2] = load_q_pair(r0, k0 + 2 * t + 8);
        q_reg[kt][3] = load_q_pair(r1, k0 + 2 * t + 8);
    }

    float o_reg[9][4];
    #pragma unroll
    for (int nt = 0; nt < 9; ++nt) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f;
        o_reg[nt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int j0 = 0; j0 < N; j0 += BC) {
        // Cooperative 16B vectorized load of sK[32][80] & sV[32][80] (32 * 10 = 320 uint4s)
        #pragma unroll
        for (int idx = tid; idx < BC * (DP / 8); idx += 128) {
            const int rr = idx / (DP / 8);
            const int c8 = (idx % (DP / 8)) * 8;
            const int j = j0 + rr;
            if (j < N && c8 < D) {
                const int64_t off = static_cast<int64_t>(j) * ROW_STRIDE + h * D + c8;
                *reinterpret_cast<uint4*>(&sK[rr][c8]) = *reinterpret_cast<const uint4*>(k + off);
                *reinterpret_cast<uint4*>(&sV[rr][c8]) = *reinterpret_cast<const uint4*>(v + off);
            } else {
                *reinterpret_cast<uint4*>(&sK[rr][c8]) = zero4;
                *reinterpret_cast<uint4*>(&sV[rr][c8]) = zero4;
            }
        }
        __syncthreads();

        // 1. S = Q @ K^T [16 x 32] via 20 x mma.m16n8k16
        float s_reg[4][4];
        #pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
            s_reg[jt][0] = 0.0f;
            s_reg[jt][1] = 0.0f;
            s_reg[jt][2] = 0.0f;
            s_reg[jt][3] = 0.0f;
            const int n0 = jt * 8;
            #pragma unroll
            for (int kt = 0; kt < 5; ++kt) {
                const int k0 = kt * 16;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n0 + g][k0 + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n0 + g][k0 + 2 * t + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(s_reg[jt][0]), "+f"(s_reg[jt][1]), "+f"(s_reg[jt][2]), "+f"(s_reg[jt][3])
                    : "r"(q_reg[kt][0]), "r"(q_reg[kt][1]), "r"(q_reg[kt][2]), "r"(q_reg[kt][3]),
                      "r"(b0), "r"(b1)
                );
            }
        }

        // 2. Scale, mask out-of-bounds KV columns, online softmax row max
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
            const int col0 = j0 + jt * 8 + 2 * t;
            const int col1 = col0 + 1;
            s_reg[jt][0] = (col0 < N) ? (s_reg[jt][0] * scale) : -1e30f;
            s_reg[jt][1] = (col1 < N) ? (s_reg[jt][1] * scale) : -1e30f;
            s_reg[jt][2] = (col0 < N) ? (s_reg[jt][2] * scale) : -1e30f;
            s_reg[jt][3] = (col1 < N) ? (s_reg[jt][3] * scale) : -1e30f;
            rm0 = fmaxf(rm0, fmaxf(s_reg[jt][0], s_reg[jt][1]));
            rm1 = fmaxf(rm1, fmaxf(s_reg[jt][2], s_reg[jt][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        const float alpha0 = __expf(m0 - nm0);
        const float alpha1 = __expf(m1 - nm1);

        #pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
            o_reg[nt][0] *= alpha0;
            o_reg[nt][1] *= alpha0;
            o_reg[nt][2] *= alpha1;
            o_reg[nt][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = nm0;
        m1 = nm1;

        // 3. P = exp(S - m), accumulate l_sum, pack P -> BF16 MMA fragments in registers
        float rl0 = 0.0f, rl1 = 0.0f;
        #pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
            const int col0 = j0 + jt * 8 + 2 * t;
            const int col1 = col0 + 1;
            s_reg[jt][0] = (col0 < N) ? __expf(s_reg[jt][0] - m0) : 0.0f;
            s_reg[jt][1] = (col1 < N) ? __expf(s_reg[jt][1] - m0) : 0.0f;
            s_reg[jt][2] = (col0 < N) ? __expf(s_reg[jt][2] - m1) : 0.0f;
            s_reg[jt][3] = (col1 < N) ? __expf(s_reg[jt][3] - m1) : 0.0f;
            rl0 += s_reg[jt][0] + s_reg[jt][1];
            rl1 += s_reg[jt][2] + s_reg[jt][3];
        }
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        l0 += rl0;
        l1 += rl1;

        auto pack_bf2 = [](float a, float b) -> uint32_t {
            __nv_bfloat162 v2 = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<uint32_t*>(&v2);
        };
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            p_reg[kt][0] = pack_bf2(s_reg[2 * kt][0],     s_reg[2 * kt][1]);
            p_reg[kt][1] = pack_bf2(s_reg[2 * kt][2],     s_reg[2 * kt][3]);
            p_reg[kt][2] = pack_bf2(s_reg[2 * kt + 1][0], s_reg[2 * kt + 1][1]);
            p_reg[kt][3] = pack_bf2(s_reg[2 * kt + 1][2], s_reg[2 * kt + 1][3]);
        }

        // 4. O += P @ V [16 x 72] via 18 x mma.m16n8k16
        #pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
            const int dcol = nt * 8 + g;
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int k0 = kt * 16;
                const uint32_t b0 = static_cast<uint32_t>(sV[k0 + 2 * t][dcol])
                                  | (static_cast<uint32_t>(sV[k0 + 2 * t + 1][dcol]) << 16);
                const uint32_t b1 = static_cast<uint32_t>(sV[k0 + 2 * t + 8][dcol])
                                  | (static_cast<uint32_t>(sV[k0 + 2 * t + 9][dcol]) << 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(o_reg[nt][0]), "+f"(o_reg[nt][1]), "+f"(o_reg[nt][2]), "+f"(o_reg[nt][3])
                    : "r"(p_reg[kt][0]), "r"(p_reg[kt][1]), "r"(p_reg[kt][2]), "r"(p_reg[kt][3]),
                      "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    // 5. Normalize and store Out [16 x 72]
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 9; ++nt) {
        const int col = nt * 8 + 2 * t;
        if (r0 < N) {
            __nv_bfloat162 v2 = __floats2bfloat162_rn(o_reg[nt][0] * inv0, o_reg[nt][1] * inv0);
            *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(r0) * ROW_STRIDE + h * D + col) =
                *reinterpret_cast<uint32_t*>(&v2);
        }
        if (r1 < N) {
            __nv_bfloat162 v2 = __floats2bfloat162_rn(o_reg[nt][2] * inv1, o_reg[nt][3] * inv1);
            *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(r1) * ROW_STRIDE + h * D + col) =
                *reinterpret_cast<uint32_t*>(&v2);
        }
    }
}

__global__ void vision_add_bias_residual_k(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N, int D
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int64_t base = static_cast<int64_t>(n) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(residual[base + d]) + __bfloat162float(x[base + d]) + __bfloat162float(bias[d]);
        residual[base + d] = __float2bfloat16_rn(v);
    }
}

__global__ void vision_add_bias_inplace_k(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N, int D
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int64_t base = static_cast<int64_t>(n) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(x[base + d]) + __bfloat162float(bias[d]);
        x[base + d] = __float2bfloat16_rn(v);
    }
}

__global__ void vision_bias_gelu_tanh_k(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N, int D
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int64_t base = static_cast<int64_t>(n) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(x[base + d]) + __bfloat162float(bias[d]);
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        float out = 0.5f * v * (1.0f + tanhf(inner));
        x[base + d] = __float2bfloat16_rn(out);
    }
}

__global__ void vision_bias_gelu_exact_k(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N, int D
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int64_t base = static_cast<int64_t>(n) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(x[base + d]) + __bfloat162float(bias[d]);
        float out = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        x[base + d] = __float2bfloat16_rn(out);
    }
}

__global__ void vision_add_bias_residual_u4_k(
    uint4*       __restrict__ residual,
    const uint4* __restrict__ x,
    const uint4* __restrict__ bias,
    int N, int n_u4
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * n_u4;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % n_u4);
    uint4 rv = residual[idx], xv = x[idx], bv = bias[col];
    const __nv_bfloat162* pr = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fr = __bfloat1622float2(pr[i]);
        float2 fx = __bfloat1622float2(px[i]);
        float2 fb = __bfloat1622float2(pb[i]);
        po[i] = __floats2bfloat162_rn(fr.x + fx.x + fb.x, fr.y + fx.y + fb.y);
    }
    residual[idx] = out;
}

__global__ void vision_add_bias_inplace_u4_k(
    uint4*       __restrict__ x,
    const uint4* __restrict__ bias,
    int N, int n_u4
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * n_u4;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % n_u4);
    uint4 xv = x[idx], bv = bias[col];
    const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(px[i]);
        float2 fb = __bfloat1622float2(pb[i]);
        po[i] = __floats2bfloat162_rn(fx.x + fb.x, fx.y + fb.y);
    }
    x[idx] = out;
}

__global__ void vision_bias_gelu_tanh_u4_k(
    uint4*       __restrict__ x,
    const uint4* __restrict__ bias,
    int N, int n_u4
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * n_u4;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % n_u4);
    uint4 xv = x[idx], bv = bias[col];
    const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(px[i]);
        float2 fb = __bfloat1622float2(pb[i]);
        float vx = fx.x + fb.x, vy = fx.y + fb.y;
        float gx = 0.5f * vx * (1.0f + tanhf(0.7978845608028654f * (vx + 0.044715f * vx * vx * vx)));
        float gy = 0.5f * vy * (1.0f + tanhf(0.7978845608028654f * (vy + 0.044715f * vy * vy * vy)));
        po[i] = __floats2bfloat162_rn(gx, gy);
    }
    x[idx] = out;
}

__global__ void vision_bias_gelu_exact_u4_k(
    uint4*       __restrict__ x,
    const uint4* __restrict__ bias,
    int N, int n_u4
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * n_u4;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % n_u4);
    uint4 xv = x[idx], bv = bias[col];
    const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 out;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(px[i]);
        float2 fb = __bfloat1622float2(pb[i]);
        float vx = fx.x + fb.x, vy = fx.y + fb.y;
        float gx = 0.5f * vx * (1.0f + erff(vx * 0.7071067811865475f));
        float gy = 0.5f * vy * (1.0f + erff(vy * 0.7071067811865475f));
        po[i] = __floats2bfloat162_rn(gx, gy);
    }
    x[idx] = out;
}

} // namespace

static inline unsigned vis_opt_mask() {
    const char* e = std::getenv("MAGNON_NO_VIS_OPT");
    if (e && std::atoi(e) != 0) return 0u;
    const char* m = std::getenv("MAGNON_VIS_OPT_MASK");
    if (m) return static_cast<unsigned>(std::strtoul(m, nullptr, 0));
    return 0xFFu;
}

static inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

void launch_vision_bias_pos_embed_bilinear(
    __nv_bfloat16* x,
    const __nv_bfloat16* patch_bias,
    const __nv_bfloat16* pos_embed_table,
    int grid_t, int grid_h, int grid_w,
    cudaStream_t s
) {
    int N = grid_t * grid_h * grid_w;
    vision_bias_pos_embed_bilinear_k<<<N, 256, 0, s>>>(x, patch_bias, pos_embed_table, grid_t, grid_h, grid_w);
}

void launch_vision_layernorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b,
    __nv_bfloat16* y,
    int N, int D, float eps,
    cudaStream_t s
) {
    if ((vis_opt_mask() & 1u) && (D & 7) == 0 &&
        is_aligned16(x) && is_aligned16(w) && is_aligned16(b) && is_aligned16(y)) {
        vision_layernorm_u4_k<<<N, 128, 0, s>>>(
            reinterpret_cast<const uint4*>(x),
            reinterpret_cast<const uint4*>(w),
            reinterpret_cast<const uint4*>(b),
            reinterpret_cast<uint4*>(y),
            D, eps
        );
    } else {
        vision_layernorm_k<<<N, 256, 0, s>>>(x, w, b, y, D, eps);
    }
}

void launch_vision_qkv_split_rope2d(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* qkv_bias,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int grid_t, int grid_h, int grid_w,
    cudaStream_t s
) {
    int N = grid_t * grid_h * grid_w;
    if (vis_opt_mask() & 2u) {
        dim3 grid(N, VisionConfig::NUM_HEADS / 8); // 2 CTAs/token x 288 threads (9 full warps!)
        vision_qkv_split_rope2d_opt_k<<<grid, 288, 0, s>>>(qkv, qkv_bias, q_out, k_out, v_out, grid_t, grid_h, grid_w);
    } else {
        dim3 grid(N, VisionConfig::NUM_HEADS);
        vision_qkv_split_rope2d_k<<<grid, 96, 0, s>>>(qkv, qkv_bias, q_out, k_out, v_out, grid_t, grid_h, grid_w);
    }
}

void launch_vision_full_attn(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int N,
    cudaStream_t s
) {
    dim3 grid((N + 63) / 64, VisionConfig::NUM_HEADS);
    vision_full_attn_k<<<grid, 128, 0, s>>>(q, k, v, out, N);
}

void launch_vision_add_bias_residual(
    __nv_bfloat16* residual,
    const __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
) {
    if ((vis_opt_mask() & 4u) && (D & 7) == 0 &&
        is_aligned16(residual) && is_aligned16(x) && is_aligned16(bias)) {
        int n_u4 = D >> 3;
        int blocks = static_cast<int>((static_cast<int64_t>(N) * n_u4 + 255) / 256);
        vision_add_bias_residual_u4_k<<<blocks, 256, 0, s>>>(
            reinterpret_cast<uint4*>(residual),
            reinterpret_cast<const uint4*>(x),
            reinterpret_cast<const uint4*>(bias),
            N, n_u4
        );
    } else {
        vision_add_bias_residual_k<<<N, 256, 0, s>>>(residual, x, bias, N, D);
    }
}

void launch_vision_add_bias_inplace(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
) {
    if ((vis_opt_mask() & 4u) && (D & 7) == 0 && is_aligned16(x) && is_aligned16(bias)) {
        int n_u4 = D >> 3;
        int blocks = static_cast<int>((static_cast<int64_t>(N) * n_u4 + 255) / 256);
        vision_add_bias_inplace_u4_k<<<blocks, 256, 0, s>>>(
            reinterpret_cast<uint4*>(x),
            reinterpret_cast<const uint4*>(bias),
            N, n_u4
        );
    } else {
        vision_add_bias_inplace_k<<<N, 256, 0, s>>>(x, bias, N, D);
    }
}

void launch_vision_bias_gelu_tanh(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
) {
    if ((vis_opt_mask() & 8u) && (D & 7) == 0 && is_aligned16(x) && is_aligned16(bias)) {
        int n_u4 = D >> 3;
        int blocks = static_cast<int>((static_cast<int64_t>(N) * n_u4 + 255) / 256);
        vision_bias_gelu_tanh_u4_k<<<blocks, 256, 0, s>>>(
            reinterpret_cast<uint4*>(x),
            reinterpret_cast<const uint4*>(bias),
            N, n_u4
        );
    } else {
        vision_bias_gelu_tanh_k<<<N, 256, 0, s>>>(x, bias, N, D);
    }
}

void launch_vision_bias_gelu_exact(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
) {
    if ((vis_opt_mask() & 8u) && (D & 7) == 0 && is_aligned16(x) && is_aligned16(bias)) {
        int n_u4 = D >> 3;
        int blocks = static_cast<int>((static_cast<int64_t>(N) * n_u4 + 255) / 256);
        vision_bias_gelu_exact_u4_k<<<blocks, 256, 0, s>>>(
            reinterpret_cast<uint4*>(x),
            reinterpret_cast<const uint4*>(bias),
            N, n_u4
        );
    } else {
        vision_bias_gelu_exact_k<<<N, 256, 0, s>>>(x, bias, N, D);
    }
}

} // namespace magnon::vision
