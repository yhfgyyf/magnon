// Magnon SM89 Zero-Spill Vision Tower CUDA Kernels (Qwen4 27-Layer BF16 ViT)

#include "magnon/models/vision_model.hpp"
#include <cuda_bf16.h>
#include <cmath>

namespace magnon::vision {

namespace {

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

// 2. Standard FP32-accumulated LayerNorm (weight + bias)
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

// 3. QKV bias add + split [N, 3*1152] -> Q/K/V [N, 16, 72] + 2D NeoX RoPE (rotary_dim=36 -> half=18 H + 18 W)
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

// 4. Bidirectional Multi-Head Attention (16 heads, D=72, exact FP32 online softmax)
__global__ void vision_full_attn_k(
    const __nv_bfloat16* __restrict__ q,   // [N, 16, 72]
    const __nv_bfloat16* __restrict__ k,   // [N, 16, 72]
    const __nv_bfloat16* __restrict__ v,   // [N, 16, 72]
    __nv_bfloat16* __restrict__ out,       // [N, 16, 72]
    int N
) {
    // Grid: (N, 16), Block: 96 threads (3 warps; d < 72 active!)
    int n = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (n >= N) return;

    const float scale = rsqrtf(float(VisionConfig::HEAD_DIM));
    float qv = (d < 72) ? (__bfloat162float(q[(static_cast<int64_t>(n) * 16 + h) * 72 + d]) * scale) : 0.0f;

    __shared__ float sw[3];
    int lane = d & 31, wid = d >> 5;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_o = 0.0f;

    for (int j = 0; j < N; ++j) {
        int64_t kidx = (static_cast<int64_t>(j) * 16 + h) * 72 + d;
        float kv = (d < 72) ? __bfloat162float(k[kidx]) : 0.0f;
        float vv = (d < 72) ? __bfloat162float(v[kidx]) : 0.0f;
        float prod = qv * kv;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
        if (lane == 0) sw[wid] = prod;
        __syncthreads();
        float sc = sw[0] + sw[1] + sw[2];
        __syncthreads();
        float nm = fmaxf(m_max, sc);
        float eo = __expf(m_max - nm);
        float ec = __expf(sc - nm);
        l_sum = l_sum * eo + ec;
        acc_o = acc_o * eo + ec * vv;
        m_max = nm;
    }

    if (d < 72) {
        out[(static_cast<int64_t>(n) * 16 + h) * 72 + d] =
            __float2bfloat16_rn((l_sum > 0.0f) ? (acc_o / l_sum) : 0.0f);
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

} // namespace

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
    vision_layernorm_k<<<N, 256, 0, s>>>(x, w, b, y, D, eps);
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
    dim3 grid(N, VisionConfig::NUM_HEADS);
    vision_qkv_split_rope2d_k<<<grid, 96, 0, s>>>(qkv, qkv_bias, q_out, k_out, v_out, grid_t, grid_h, grid_w);
}

void launch_vision_full_attn(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int N,
    cudaStream_t s
) {
    dim3 grid(N, VisionConfig::NUM_HEADS);
    vision_full_attn_k<<<grid, 96, 0, s>>>(q, k, v, out, N);
}

void launch_vision_add_bias_residual(
    __nv_bfloat16* residual,
    const __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
) {
    vision_add_bias_residual_k<<<N, 256, 0, s>>>(residual, x, bias, N, D);
}

void launch_vision_add_bias_inplace(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
) {
    vision_add_bias_inplace_k<<<N, 256, 0, s>>>(x, bias, N, D);
}

void launch_vision_bias_gelu_tanh(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
) {
    vision_bias_gelu_tanh_k<<<N, 256, 0, s>>>(x, bias, N, D);
}

void launch_vision_bias_gelu_exact(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int N, int D,
    cudaStream_t s
) {
    vision_bias_gelu_exact_k<<<N, 256, 0, s>>>(x, bias, N, D);
}

} // namespace magnon::vision
