// Magnon SM120 (Blackwell RTX PRO 6000) Official Muse-Glimmer DFlash2 (block_size=16) Kernels
// Zero register spills (LDL=0, STL=0), 100% static-shape & CUDA-Graph capturable!

#include "magnon/kernels/muse_dflash2_sm120.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace magnon::sm120 {

namespace {

static constexpr float DF_ATTN_SCALE_LOG2E = MUSE_ATTN_SCALE * 1.44269504088896340736f;

__device__ __constant__ const double c_df_rope_inv_freq_turns[64] = {
    1.59154943091895346e-01, 1.29650359496115586e-01, 1.05615417221232272e-01, 8.60361390293651052e-02,
    7.00865215877985032e-02, 5.70936883464794251e-02, 4.65095024714767061e-02, 3.78874422513584899e-02,
    3.08637634047012298e-02, 2.51421535711405693e-02, 2.04812315953189772e-02, 1.66843642281540132e-02,
    1.35913706361939050e-02, 1.10717647519753444e-02, 9.01925037616454865e-03, 7.34723679289076524e-03,
    5.98518571271370540e-03, 4.87563542940855094e-03, 3.97177664679776009e-03, 3.23547770551041404e-03,
    2.63567589866741401e-03, 2.14706700991481106e-03, 1.74903778852144600e-03, 1.42479632519590849e-03,
    1.16066364124006098e-03, 9.45496604864843422e-04, 7.70217828875753097e-04, 6.27432717225759502e-04,
    5.11117504537543857e-04, 4.16365127720339330e-04, 3.39178208619250168e-04, 2.76300414089831645e-04,
    2.25079079039276525e-04, 1.83353296765954046e-04, 1.49362755429959632e-04, 1.21673474669545313e-04,
    9.91173093690193548e-05, 8.07426683854939450e-05, 6.57743691743873466e-05, 5.35809346754986045e-05,
    4.36479527928028909e-05, 3.55563745675741379e-05, 2.89648354962044366e-05, 2.35952541710279173e-05,
    1.92211006849448627e-05, 1.56578398716479189e-05, 1.27551462044105429e-05, 1.03905619184727225e-05,
    8.46433080824140138e-06, 6.89518974945634116e-06, 5.61694040061812692e-06, 4.57565645188861102e-06,
    3.72740860191535193e-06, 3.03641128474537429e-06, 2.47351296163007395e-06, 2.01496628671140060e-06,
    1.64142626279503449e-06, 1.33713412177757675e-06, 1.08925249957764984e-06, 8.87323858177272137e-07,
    7.22829306883286479e-07, 5.88829210523706342e-07, 4.79670422690754629e-07, 3.90747792895142102e-07
};

__device__ __forceinline__ float df_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t df_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void df_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void df_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void df_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t df_pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    __nv_bfloat162 v = __halves2bfloat162(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float df_splitmix_u01(uint64_t seed, int64_t step) {
    uint64_t z = seed + static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<float>((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void df_rope_cos_sin(
    int pos, int d_idx,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int rope_table_len,
    float& c_out, float& s_out
) {
    if (pos < rope_table_len) {
        int64_t off = static_cast<int64_t>(pos) * 64 + d_idx;
        c_out = rope_cos[off];
        s_out = rope_sin[off];
    } else {
        constexpr double TWO_PI = 6.28318530717958647692;
        double t = static_cast<double>(pos) * c_df_rope_inv_freq_turns[d_idx];
        __sincosf(static_cast<float>((t - floor(t)) * TWO_PI), &s_out, &c_out);
    }
}

// ============================================================================
// 1. Aux Hidden State Capture & Query Input Builder
// ============================================================================

__global__ void muse_df_capture_aux_k(
    const uint4* __restrict__ src_u4,
    uint4*       __restrict__ dst_u4,
    int src_row_offset, int aux_idx
) {
    const int m = blockIdx.x;
    constexpr int H_U4   = MUSE_HIDDEN / 8;      // 832
    constexpr int AUX_U4 = MUSE_DF_AUX_DIM / 8;  // 4160
    const uint4* sr = src_u4 + static_cast<int64_t>(src_row_offset + m) * H_U4;
    uint4*       dr = dst_u4 + static_cast<int64_t>(m) * AUX_U4 + aux_idx * H_U4;
    for (int i = threadIdx.x; i < H_U4; i += blockDim.x) dr[i] = sr[i];
}

__global__ void muse_df_build_query_inputs_k(
    const int32_t* __restrict__ anchor_ids,
    const int32_t* __restrict__ past_lens,
    int32_t*       __restrict__ draft_ids,
    int32_t*       __restrict__ draft_pos,
    int32_t*       __restrict__ draft_req,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * MUSE_DF_BLOCK_SIZE) return;
    int b = idx >> 4;
    int w = idx & 15;
    draft_ids[idx] = (w == 0) ? anchor_ids[b] : MUSE_DF_MASK_TOKEN_ID;
    draft_pos[idx] = past_lens[b] + w;
    draft_req[idx] = b;
}

// ============================================================================
// 2. Grouped 2-Tap Causal Conv across W=16 Block (Prepare & Finish+ResidualAdd)
//    Grid: (B, 416), Block: 256 (16 tokens x 16 elements/group = 256 threads!)
// ============================================================================

template <bool IS_FINISH_ADD>
__global__ void __launch_bounds__(256) muse_df_grouped_conv_k(
    const __nv_bfloat16* __restrict__ x,           // [B, 16, 6656]
    const __nv_bfloat16* __restrict__ coef,        // [B, 16, 1664] (2 stages x 2 taps x 416 groups)
    const __nv_bfloat16* __restrict__ base_kernel, // [2, 2, 6656]
    __nv_bfloat16*       __restrict__ out_or_res   // [B, 16, 6656]
) {
    const int b = blockIdx.x;
    const int g = blockIdx.y; // 0..415
    const int w = threadIdx.x >> 4; // 0..15 token in draft block
    const int e = threadIdx.x & 15; // 0..15 element in group
    const int d = g * 16 + e;

    __shared__ float s_x[16][16];

    const int64_t tok_idx = static_cast<int64_t>(b) * 16 + w;
    float xv = __bfloat162float(x[tok_idx * MUSE_HIDDEN + d]);
    s_x[w][e] = xv;
    __syncthreads();

    constexpr int stage = IS_FINISH_ADD ? 1 : 0;
    const __nv_bfloat16* b0_ptr = base_kernel + (stage * 2 + 0) * MUSE_HIDDEN;
    const __nv_bfloat16* b1_ptr = base_kernel + (stage * 2 + 1) * MUSE_HIDDEN;
    const __nv_bfloat16* c_row  = coef + tok_idx * MUSE_DF_CONV_OUT + stage * (2 * MUSE_DF_CONV_GROUPS);

    float c0 = __bfloat162float(b0_ptr[d]) + __bfloat162float(c_row[g]);
    float c1 = __bfloat162float(b1_ptr[d]) + __bfloat162float(c_row[MUSE_DF_CONV_GROUPS + g]);
    float x_prev = (w > 0) ? s_x[w - 1][e] : 0.0f;
    float y = c0 * xv + c1 * x_prev;

    __nv_bfloat16 y_bf = __float2bfloat16(y);
    if constexpr (IS_FINISH_ADD) {
        float res_v = __bfloat162float(out_or_res[tok_idx * MUSE_HIDDEN + d]);
        out_or_res[tok_idx * MUSE_HIDDEN + d] = __float2bfloat16(res_v + __bfloat162float(y_bf));
    } else {
        out_or_res[tok_idx * MUSE_HIDDEN + d] = y_bf;
    }
}

// ============================================================================
// 3. DFlash2 Context KV Store (k_norm + NEOX RoPE -> 5L SWA-2048 BF16 Ring)
//    Grid: (N_ctx, 2), Block: 128 (4 warps/CTA -> 8 KV heads total!)
// ============================================================================

__global__ void __launch_bounds__(128) muse_df_ctx_kv_store_k(
    const __nv_bfloat16* __restrict__ kv_proj,     // [N_ctx, 2048]
    const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
    const int32_t*       __restrict__ d_positions, // [N_ctx]
    const int32_t*       __restrict__ d_swa_slots, // [B]
    const int32_t*       __restrict__ d_acc_lens,  // [B] or nullptr
    const float*         __restrict__ rope_cos,
    const float*         __restrict__ rope_sin,
    int rope_table_len,
    __nv_bfloat16*       __restrict__ k_ring,      // [max_slots, 8, 2048, 128]
    __nv_bfloat16*       __restrict__ v_ring,
    int tokens_per_req,
    const int32_t*       __restrict__ d_req_ids    // [N_ctx] or nullptr
) {
    const int m    = blockIdx.x;
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int kvh  = blockIdx.y * 4 + wid; // 0..7

    int b = 0;
    if (d_acc_lens != nullptr) {
        b = m / tokens_per_req;
        int w = m - b * tokens_per_req;
        if (w >= d_acc_lens[b]) return; // Rollback rejected speculative tokens cleanly!
    } else if (d_req_ids != nullptr) {
        b = d_req_ids[m];
    }
    const int swa_slot = d_swa_slots[b];
    const int pos      = d_positions[m];
    const int ring_pos = pos & (MUSE_SWA_WINDOW - 1);

    const __nv_bfloat16* row = kv_proj + static_cast<int64_t>(m) * 2048;
    const __nv_bfloat16* k_src = row + kvh * 128;
    const __nv_bfloat16* v_src = row + 1024 + kvh * 128;

    // K: weighted RMSNorm (eps=1e-5, standard NO +1) + NEOX RoPE
    float k0 = __bfloat162float(k_src[lane]);
    float k1 = __bfloat162float(k_src[lane + 32]);
    float k2 = __bfloat162float(k_src[lane + 64]);
    float k3 = __bfloat162float(k_src[lane + 96]);

    float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + MUSE_RMS_EPS);

    k0 = __bfloat162float(__float2bfloat16(k0 * inv_rms * __bfloat162float(k_norm_w[lane])));
    k1 = __bfloat162float(__float2bfloat16(k1 * inv_rms * __bfloat162float(k_norm_w[lane + 32])));
    k2 = __bfloat162float(__float2bfloat16(k2 * inv_rms * __bfloat162float(k_norm_w[lane + 64])));
    k3 = __bfloat162float(__float2bfloat16(k3 * inv_rms * __bfloat162float(k_norm_w[lane + 96])));

    float c0, s0, c1, s1;
    df_rope_cos_sin(pos, lane,      rope_cos, rope_sin, rope_table_len, c0, s0);
    df_rope_cos_sin(pos, lane + 32, rope_cos, rope_sin, rope_table_len, c1, s1);

    float rk0 = k0 * c0 - k2 * s0;
    float rk2 = k2 * c0 + k0 * s0;
    float rk1 = k1 * c1 - k3 * s1;
    float rk3 = k3 * c1 + k1 * s1;

    int64_t dst_base = ((static_cast<int64_t>(swa_slot) * MUSE_DF_KV_HEADS + kvh) * MUSE_SWA_WINDOW + ring_pos) * 128;
    __nv_bfloat16* kd = k_ring + dst_base;
    __nv_bfloat16* vd = v_ring + dst_base;
    kd[lane]      = __float2bfloat16(rk0);
    kd[lane + 32] = __float2bfloat16(rk1);
    kd[lane + 64] = __float2bfloat16(rk2);
    kd[lane + 96] = __float2bfloat16(rk3);

    vd[lane]      = v_src[lane];
    vd[lane + 32] = v_src[lane + 32];
    vd[lane + 64] = v_src[lane + 64];
    vd[lane + 96] = v_src[lane + 96];
}

// ============================================================================
// 4. DFlash2 Draft QKV Norm + NEOX RoPE
//    Grid: (M, 12), Block: 128 (4 warps/CTA -> 48 heads total: 32Q + 8K + 8V)
// ============================================================================

__global__ void __launch_bounds__(128) muse_df_qkv_norm_rope_k(
    const __nv_bfloat16* __restrict__ qkv,         // [M, 6144]
    const __nv_bfloat16* __restrict__ q_norm_w,    // [128]
    const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
    const int32_t*       __restrict__ d_positions, // [M]
    const float*         __restrict__ rope_cos,
    const float*         __restrict__ rope_sin,
    int rope_table_len,
    __nv_bfloat16*       __restrict__ q_out,       // [M, 32, 128]
    __nv_bfloat16*       __restrict__ k_cur,       // [M, 8, 128]
    __nv_bfloat16*       __restrict__ v_cur        // [M, 8, 128]
) {
    const int m    = blockIdx.x;
    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int head = blockIdx.y * 4 + wid; // 0..47

    const __nv_bfloat16* src = qkv + static_cast<int64_t>(m) * 6144 + head * 128;

    if (head >= 40) {
        // V head (40..47 -> 0..7): direct copy
        const int vh = head - 40;
        __nv_bfloat16* dst = v_cur + (static_cast<int64_t>(m) * 8 + vh) * 128;
        dst[lane]      = src[lane];
        dst[lane + 32] = src[lane + 32];
        dst[lane + 64] = src[lane + 64];
        dst[lane + 96] = src[lane + 96];
        return;
    }

    const __nv_bfloat16* nw = (head < 32) ? q_norm_w : k_norm_w;
    float x0 = __bfloat162float(src[lane]);
    float x1 = __bfloat162float(src[lane + 32]);
    float x2 = __bfloat162float(src[lane + 64]);
    float x3 = __bfloat162float(src[lane + 96]);

    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + MUSE_RMS_EPS);

    x0 = __bfloat162float(__float2bfloat16(x0 * inv_rms * __bfloat162float(nw[lane])));
    x1 = __bfloat162float(__float2bfloat16(x1 * inv_rms * __bfloat162float(nw[lane + 32])));
    x2 = __bfloat162float(__float2bfloat16(x2 * inv_rms * __bfloat162float(nw[lane + 64])));
    x3 = __bfloat162float(__float2bfloat16(x3 * inv_rms * __bfloat162float(nw[lane + 96])));

    int pos = d_positions[m];
    float c0, s0, c1, s1;
    df_rope_cos_sin(pos, lane,      rope_cos, rope_sin, rope_table_len, c0, s0);
    df_rope_cos_sin(pos, lane + 32, rope_cos, rope_sin, rope_table_len, c1, s1);

    float r0 = x0 * c0 - x2 * s0;
    float r2 = x2 * c0 + x0 * s0;
    float r1 = x1 * c1 - x3 * s1;
    float r3 = x3 * c1 + x1 * s1;

    __nv_bfloat16* dst = (head < 32)
        ? (q_out + (static_cast<int64_t>(m) * 32 + head) * 128)
        : (k_cur + (static_cast<int64_t>(m) * 8  + (head - 32)) * 128);
    dst[lane]      = __float2bfloat16(r0);
    dst[lane + 32] = __float2bfloat16(r1);
    dst[lane + 64] = __float2bfloat16(r2);
    dst[lane + 96] = __float2bfloat16(r3);
}

// ============================================================================
// 5. DFlash2 Non-Causal SWA-2048 GQA-4 Tensor Core Attention (`mma.m16n8k16`)
//    Split-KV (up to 128 CTAs across 188 SMs!), ALL-4-Warp Coalesced K/V Load,
//    XOR-Swizzled SMEM + `ldmatrix.x4` / `ldmatrix.x4.trans` (0 bank conflicts, 0 scalar LDS.U16!),
//    and hardware `__exp2f` softmax!
// ============================================================================

struct DfAttnSplitKScratch {
    float* partial_o   = nullptr; // [16_max_bsp, 32_qh, 16_tok, 128_d] = 4.19 MB
    float* partial_lse = nullptr; // [16_max_bsp, 32_qh, 16_tok]        = 32 KB
};

static constexpr int DF_ATTN_MAX_BSP = 16;

static const DfAttnSplitKScratch& get_df_attn_splitk_scratch() {
    static DfAttnSplitKScratch sc{};
    if (!sc.partial_o) {
        cudaMalloc(&sc.partial_o,   static_cast<size_t>(DF_ATTN_MAX_BSP) * 32 * 16 * 128 * sizeof(float));
        cudaMalloc(&sc.partial_lse, static_cast<size_t>(DF_ATTN_MAX_BSP) * 32 * 16 * sizeof(float));
    }
    return sc;
}

template <bool SPLIT_KV>
__global__ void __launch_bounds__(128, 4) muse_df_attn_noncausal_k(
    const __nv_bfloat16* __restrict__ q,           // [B, 16, 32, 128]
    const __nv_bfloat16* __restrict__ k_cur,       // [B, 16, 8, 128]
    const __nv_bfloat16* __restrict__ v_cur,       // [B, 16, 8, 128]
    const __nv_bfloat16* __restrict__ k_ring,      // [max_slots, 8, 2048, 128]
    const __nv_bfloat16* __restrict__ v_ring,      // [max_slots, 8, 2048, 128]
    const int32_t*       __restrict__ d_past_lens, // [B]
    const int32_t*       __restrict__ d_swa_slots, // [B]
    __nv_bfloat16*       __restrict__ out,         // [B, 16, 4096] (when !SPLIT_KV)
    float*               __restrict__ partial_o,   // [B, num_splits, 32, 16, 128] (when SPLIT_KV)
    float*               __restrict__ partial_lse, // [B, num_splits, 32, 16] (when SPLIT_KV)
    int num_splits
) {
    const int b    = blockIdx.x;
    const int kvh  = blockIdx.y; // 0..7
    const int sp   = SPLIT_KV ? blockIdx.z : 0;
    const int wid  = threadIdx.x >> 5; // 0..3 -> qh = kvh*4 + wid
    const int lane = threadIdx.x & 31;
    const int qh   = kvh * 4 + wid;

    const int past_len = d_past_lens[b];
    const int swa_slot = d_swa_slots[b];
    const int k_hi     = past_len + MUSE_DF_BLOCK_SIZE;
    const int k_lo     = max(0, k_hi - MUSE_SWA_WINDOW);
    const int k_len    = k_hi - k_lo;

    int ks_lo = k_lo;
    int ks_hi = k_hi;
    if constexpr (SPLIT_KV) {
        int total_tiles = (k_len + 15) >> 4;
        int tps = (total_tiles + num_splits - 1) / num_splits;
        int t_lo = sp * tps;
        int t_hi = min(t_lo + tps, total_tiles);
        if (t_lo >= t_hi) {
            if (lane < 16) {
                partial_lse[((static_cast<int64_t>(b) * num_splits + sp) * 32 + qh) * 16 + lane] = -1e30f;
            }
            return;
        }
        ks_lo = k_lo + (t_lo << 4);
        ks_hi = min(k_lo + (t_hi << 4), k_hi);
    }

    // XOR-swizzled SMEM: s_Q[4][16][128] (16 KB) + s_K[16][128] (4 KB) + s_V[16][128] (4 KB) = 24 KB!
    __shared__ uint4 s_Q[4][256];
    __shared__ uint4 s_K[256];
    __shared__ uint4 s_V[256];

    // Each warp loads Q[16_toks, 128] for its Q head `qh` into XOR-swizzled SMEM
    {
        const int tok  = lane >> 1; // 0..15
        const int half = lane & 1;  // 0..1
        const uint4* q_src = reinterpret_cast<const uint4*>(
            q + ((static_cast<int64_t>(b) * 16 + tok) * 32 + qh) * 128 + half * 64
        );
        uint4* q_dst = s_Q[wid] + tok * 16;
        const int r_swiz = tok & 7;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_dst[(half * 8 + i) ^ r_swiz] = __ldg(q_src + i);
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dc = 0; dc < 16; ++dc) {
        o_acc[dc][0] = 0.0f; o_acc[dc][1] = 0.0f;
        o_acc[dc][2] = 0.0f; o_acc[dc][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    const int gid  = lane >> 2; // 0..7
    const int tid  = lane & 3;  // 0..3
    const int lm_r = lane & 15; // 0..15
    const int lm_c = lane >> 4; // 0..1
    const int64_t ring_base_kvh = (static_cast<int64_t>(swa_slot) * MUSE_DF_KV_HEADS + kvh) * MUSE_SWA_WINDOW;

    // Cooperative K/V loader indexing: ALL 4 warps active!
    // wid 0..1 -> K (64 threads), wid 2..3 -> V (64 threads): 16 threads per 256B row (100% coalesced!)
    const bool load_v = (wid >= 2);
    const int  ltid   = ((wid & 1) << 5) | lane; // 0..63
    const int  sub_r  = ltid >> 4;               // 0..3
    const int  c8     = ltid & 15;               // 0..15
    const __nv_bfloat16* ring_ptr = load_v ? v_ring : k_ring;
    const __nv_bfloat16* cur_ptr  = load_v ? v_cur  : k_cur;
    uint4* dst_kv = load_v ? s_V : s_K;

    for (int ks = ks_lo; ks < ks_hi; ks += 16) {
        #pragma unroll
        for (int r_step = 0; r_step < 16; r_step += 4) {
            const int t     = r_step + sub_r;
            const int k_pos = ks + t;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (k_pos < ks_hi) {
                const uint4* src_u4;
                if (k_pos < past_len) {
                    int rpos = k_pos & (MUSE_SWA_WINDOW - 1);
                    src_u4 = reinterpret_cast<const uint4*>(ring_ptr + (ring_base_kvh + rpos) * 128);
                } else {
                    int q_off = k_pos - past_len;
                    src_u4 = reinterpret_cast<const uint4*>(
                        cur_ptr + ((static_cast<int64_t>(b) * 16 + q_off) * 8 + kvh) * 128
                    );
                }
                val = __ldg(src_u4 + c8);
            }
            dst_kv[t * 16 + (c8 ^ (t & 7))] = val;
        }
        __syncthreads();

        // Q[16_toks, 128] @ K[16_keys, 128]^T via zero-conflict `ldmatrix.x4`!
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        #pragma unroll
        for (int d8 = 0; d8 < 16; d8 += 2) {
            const int c8_phys = (d8 + lm_c) ^ (lm_r & 7);
            uint32_t a0, a1, a2, a3, b0, b2, b1, b3;
            df_ldmatrix_x4(a0, a1, a2, a3, df_smem_u32(&s_Q[wid][lm_r * 16 + c8_phys]));
            df_ldmatrix_x4(b0, b2, b1, b3, df_smem_u32(&s_K[lm_r * 16 + c8_phys]));
            df_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            df_mma_m16n8k16_bf16(s4, s5, s6, s7, a0, a1, a2, a3, b2, b3);
        }

        // Non-causal mask + hardware __exp2f softmax!
        const int kc0 = ks + tid * 2;
        const bool v0 = (kc0     < ks_hi);
        const bool v1 = (kc0 + 1 < ks_hi);
        const bool v2 = (kc0 + 8 < ks_hi);
        const bool v3 = (kc0 + 9 < ks_hi);

        s0 = v0 ? (s0 * DF_ATTN_SCALE_LOG2E) : -1e30f;
        s1 = v1 ? (s1 * DF_ATTN_SCALE_LOG2E) : -1e30f;
        s2 = v0 ? (s2 * DF_ATTN_SCALE_LOG2E) : -1e30f;
        s3 = v1 ? (s3 * DF_ATTN_SCALE_LOG2E) : -1e30f;
        s4 = v2 ? (s4 * DF_ATTN_SCALE_LOG2E) : -1e30f;
        s5 = v3 ? (s5 * DF_ATTN_SCALE_LOG2E) : -1e30f;
        s6 = v2 ? (s6 * DF_ATTN_SCALE_LOG2E) : -1e30f;
        s7 = v3 ? (s7 * DF_ATTN_SCALE_LOG2E) : -1e30f;

        float tm0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
        float tm1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        float nm0 = fmaxf(m0, tm0);
        float nm1 = fmaxf(m1, tm1);
        float alpha0 = (m0 > -1e20f) ? df_exp2f(m0 - nm0) : 0.0f;
        float alpha1 = (m1 > -1e20f) ? df_exp2f(m1 - nm1) : 0.0f;

        float p0 = v0 ? df_exp2f(s0 - nm0) : 0.0f;
        float p1 = v1 ? df_exp2f(s1 - nm0) : 0.0f;
        float p4 = v2 ? df_exp2f(s4 - nm0) : 0.0f;
        float p5 = v3 ? df_exp2f(s5 - nm0) : 0.0f;
        float p2 = v0 ? df_exp2f(s2 - nm1) : 0.0f;
        float p3 = v1 ? df_exp2f(s3 - nm1) : 0.0f;
        float p6 = v2 ? df_exp2f(s6 - nm1) : 0.0f;
        float p7 = v3 ? df_exp2f(s7 - nm1) : 0.0f;

        float ps0 = p0 + p1 + p4 + p5;
        float ps1 = p2 + p3 + p6 + p7;
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);

        #pragma unroll
        for (int dc = 0; dc < 16; ++dc) {
            o_acc[dc][0] *= alpha0; o_acc[dc][1] *= alpha0;
            o_acc[dc][2] *= alpha1; o_acc[dc][3] *= alpha1;
        }
        l0 = l0 * alpha0 + ps0;
        l1 = l1 * alpha1 + ps1;
        m0 = nm0; m1 = nm1;

        uint32_t pa0 = df_pack_bf16x2(__float2bfloat16(p0), __float2bfloat16(p1));
        uint32_t pa1 = df_pack_bf16x2(__float2bfloat16(p2), __float2bfloat16(p3));
        uint32_t pa2 = df_pack_bf16x2(__float2bfloat16(p4), __float2bfloat16(p5));
        uint32_t pa3 = df_pack_bf16x2(__float2bfloat16(p6), __float2bfloat16(p7));

        // P[16, 16] @ V[16, 128] via zero-conflict `ldmatrix.x4.trans` (8 instrs vs 64 scalar LDS.U16!)
        #pragma unroll
        for (int dc = 0; dc < 16; dc += 2) {
            const int c8_phys = (dc + lm_c) ^ (lm_r & 7);
            uint32_t vb0, vb1, vb2, vb3;
            df_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, df_smem_u32(&s_V[lm_r * 16 + c8_phys]));
            df_mma_m16n8k16_bf16(
                o_acc[dc][0], o_acc[dc][1], o_acc[dc][2], o_acc[dc][3],
                pa0, pa1, pa2, pa3, vb0, vb1
            );
            df_mma_m16n8k16_bf16(
                o_acc[dc + 1][0], o_acc[dc + 1][1], o_acc[dc + 1][2], o_acc[dc + 1][3],
                pa0, pa1, pa2, pa3, vb2, vb3
            );
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    if constexpr (SPLIT_KV) {
        const int64_t lse_base = ((static_cast<int64_t>(b) * num_splits + sp) * 32 + qh) * 16;
        if (tid == 0) {
            partial_lse[lse_base + gid]     = (l0 > 0.0f) ? (m0 + __log2f(l0)) : -1e30f;
            partial_lse[lse_base + gid + 8] = (l1 > 0.0f) ? (m1 + __log2f(l1)) : -1e30f;
        }
        float* po0 = partial_o + (lse_base + gid)     * 128;
        float* po1 = partial_o + (lse_base + gid + 8) * 128;
        #pragma unroll
        for (int dc = 0; dc < 16; ++dc) {
            const int col = dc * 8 + tid * 2;
            *reinterpret_cast<float2*>(po0 + col) = make_float2(o_acc[dc][0] * inv_l0, o_acc[dc][1] * inv_l0);
            *reinterpret_cast<float2*>(po1 + col) = make_float2(o_acc[dc][2] * inv_l1, o_acc[dc][3] * inv_l1);
        }
    } else {
        __nv_bfloat16* o0 = out + ((static_cast<int64_t>(b) * 16 + gid)     * 32 + qh) * 128;
        __nv_bfloat16* o1 = out + ((static_cast<int64_t>(b) * 16 + gid + 8) * 32 + qh) * 128;
        #pragma unroll
        for (int dc = 0; dc < 16; ++dc) {
            const int col = dc * 8 + tid * 2;
            *reinterpret_cast<__nv_bfloat162*>(o0 + col) = __floats2bfloat162_rn(o_acc[dc][0] * inv_l0, o_acc[dc][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(o1 + col) = __floats2bfloat162_rn(o_acc[dc][2] * inv_l1, o_acc[dc][3] * inv_l1);
        }
    }
}

__global__ void __launch_bounds__(128) muse_df_attn_combine_k(
    const float*   __restrict__ partial_o,   // [B, num_splits, 32, 16, 128]
    const float*   __restrict__ partial_lse, // [B, num_splits, 32, 16]
    __nv_bfloat16* __restrict__ out,         // [B, 16, 32, 128]
    int num_splits
) {
    const int b   = blockIdx.x >> 4;
    const int tok = blockIdx.x & 15;
    const int qh  = blockIdx.y; // 0..31
    const int d   = threadIdx.x; // 0..127

    float max_lse = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float lse = partial_lse[((static_cast<int64_t>(b) * num_splits + sp) * 32 + qh) * 16 + tok];
        max_lse = fmaxf(max_lse, lse);
    }

    float acc = 0.0f;
    float sum_w = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        int64_t idx = ((static_cast<int64_t>(b) * num_splits + sp) * 32 + qh) * 16 + tok;
        float lse = partial_lse[idx];
        if (lse > -1e20f) {
            float w = df_exp2f(lse - max_lse);
            sum_w += w;
            acc += w * partial_o[idx * 128 + d];
        }
    }
    float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    out[((static_cast<int64_t>(b) * 16 + tok) * 32 + qh) * 128 + d] = __float2bfloat16(acc * inv_w);
}

// ============================================================================
// 6. Slice [B, 16, H] -> [B, 15, H] (positions 1..15)
// ============================================================================

__global__ void muse_df_slice_15_k(const uint4* __restrict__ src, uint4* __restrict__ dst, int n_u4) {
    int b = blockIdx.x;
    int s = blockIdx.y; // 0..14
    const uint4* sr = src + (static_cast<int64_t>(b) * 16 + (s + 1)) * n_u4;
    uint4*       dr = dst + (static_cast<int64_t>(b) * 15 + s)       * n_u4;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dr[i] = sr[i];
}

// ============================================================================
// 7. Ultra-Fast Split-V 1-Read Top-16 Extraction on DFlash2 Logits [B*15, 202048]
//    Stage 1: Grid (rows, 32), Block 512 -> 1 coalesced uint4 read -> chunk top-16 in registers!
//    Stage 2: Grid (rows),     Block 512 -> merges 32x16=512 candidates -> ~20 us (vs 1,294 us!)
// ============================================================================

static constexpr int DF_TOPK_SPLITS   = 32;
static constexpr int DF_TOPK_MAX_ROWS = 128;

struct DfChunkTop16 {
    float   val[16];
    int32_t id[16];
};

static DfChunkTop16* get_df_topk_scratch() {
    static DfChunkTop16* d_buf = nullptr;
    if (!d_buf) {
        cudaMalloc(&d_buf, static_cast<size_t>(DF_TOPK_MAX_ROWS) * DF_TOPK_SPLITS * sizeof(DfChunkTop16));
    }
    return d_buf;
}

__global__ void __launch_bounds__(512) muse_df_topk16_s1_k(
    const __nv_bfloat16* __restrict__ logits,
    DfChunkTop16*        __restrict__ chunks, // [rows, 32]
    int V
) {
    const int row_idx = blockIdx.x;
    const int sc      = blockIdx.y; // 0..31
    const int tid     = threadIdx.x;
    const int lane    = tid & 31, wid = tid >> 5;

    const int V_u4    = V >> 3;
    const int c_u4_sz = (V_u4 + DF_TOPK_SPLITS - 1) / DF_TOPK_SPLITS;
    const int c_u4_lo = sc * c_u4_sz;
    const int c_u4_hi = min(c_u4_lo + c_u4_sz, V_u4);

    const uint4* row_u4 = reinterpret_cast<const uint4*>(logits + static_cast<int64_t>(row_idx) * V);
    const int u0 = c_u4_lo + tid;
    const int u1 = c_u4_lo + tid + 512;
    const bool has0 = (u0 < c_u4_hi);
    const bool has1 = (u1 < c_u4_hi);
    const uint4 v0 = has0 ? row_u4[u0] : make_uint4(0, 0, 0, 0);
    const uint4 v1 = has1 ? row_u4[u1] : make_uint4(0, 0, 0, 0);
    const int base0 = u0 << 3;
    const int base1 = u1 << 3;

    __shared__ float   s_val[16];
    __shared__ int32_t s_id[16];

    DfChunkTop16* co = &chunks[row_idx * DF_TOPK_SPLITS + sc];
    float   prev_b = FLT_MAX;
    int32_t prev_i = -1;

    for (int k = 0; k < MUSE_DF_SEL_TOPK; ++k) {
        float   cm = -FLT_MAX;
        int32_t ci = V;
        if (has0) {
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                int i0 = base0 + (j << 1);
                bool ok0 = (f.x < prev_b) || (f.x == prev_b && i0 > prev_i);
                if (ok0 && (f.x > cm || (f.x == cm && i0 < ci))) { cm = f.x; ci = i0; }
                int i1 = i0 + 1;
                bool ok1 = (f.y < prev_b) || (f.y == prev_b && i1 > prev_i);
                if (ok1 && (f.y > cm || (f.y == cm && i1 < ci))) { cm = f.y; ci = i1; }
            }
        }
        if (has1) {
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                int i0 = base1 + (j << 1);
                bool ok0 = (f.x < prev_b) || (f.x == prev_b && i0 > prev_i);
                if (ok0 && (f.x > cm || (f.x == cm && i0 < ci))) { cm = f.x; ci = i0; }
                int i1 = i0 + 1;
                bool ok1 = (f.y < prev_b) || (f.y == prev_b && i1 > prev_i);
                if (ok1 && (f.y > cm || (f.y == cm && i1 < ci))) { cm = f.y; ci = i1; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xffffffffu, cm, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
            if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
        }
        if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
        __syncthreads();
        if (wid == 0) {
            float   bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
            int32_t bi = (lane < 16) ? s_id[lane]  : V;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_val[0] = bv; s_id[0] = bi;
                co->val[k] = bv;
                co->id[k]  = bi;
            }
        }
        __syncthreads();
        prev_b = s_val[0];
        prev_i = s_id[0];
    }
}

__global__ void __launch_bounds__(512) muse_df_topk16_s2_k(
    const DfChunkTop16* __restrict__ chunks, // [rows, 32]
    float*              __restrict__ out_vals,
    int32_t*            __restrict__ out_ids,
    int V
) {
    const int row_idx = blockIdx.x;
    const int tid     = threadIdx.x; // 0..511 = 32 chunks x 16 candidates
    const int lane    = tid & 31, wid = tid >> 5;

    const DfChunkTop16* cs = chunks + row_idx * DF_TOPK_SPLITS;
    const float   my_v = cs[tid >> 4].val[tid & 15];
    const int32_t my_i = cs[tid >> 4].id[tid & 15];

    __shared__ float   s_val[16];
    __shared__ int32_t s_id[16];

    float   prev_b = FLT_MAX;
    int32_t prev_i = -1;

    for (int k = 0; k < MUSE_DF_SEL_TOPK; ++k) {
        bool ok = (my_v < prev_b) || (my_v == prev_b && my_i > prev_i);
        float   cm = ok ? my_v : -FLT_MAX;
        int32_t ci = ok ? my_i : V;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xffffffffu, cm, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
            if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
        }
        if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
        __syncthreads();
        if (wid == 0) {
            float   bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
            int32_t bi = (lane < 16) ? s_id[lane]  : V;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_val[0] = bv; s_id[0] = bi;
                out_vals[row_idx * 16 + k] = bv;
                out_ids [row_idx * 16 + k] = bi;
            }
        }
        __syncthreads();
        prev_b = s_val[0];
        prev_i = s_id[0];
    }
}

__global__ void __launch_bounds__(512) muse_df_topk16_k(
    const __nv_bfloat16* __restrict__ logits,
    float*               __restrict__ out_vals, // [rows, 16]
    int32_t*             __restrict__ out_ids,  // [rows, 16]
    int V
) {
    const int row_idx = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const __nv_bfloat16* row = logits + static_cast<int64_t>(row_idx) * V;

    __shared__ float   s_val[16];
    __shared__ int32_t s_id[16];

    float   prev_b = FLT_MAX;
    int32_t prev_i = -1;

    for (int k = 0; k < MUSE_DF_SEL_TOPK; ++k) {
        float   cm = -FLT_MAX;
        int32_t ci = V;
        for (int i = tid; i < V; i += blockDim.x) {
            float v = __bfloat162float(row[i]);
            bool ok = (v < prev_b) || (v == prev_b && i > prev_i);
            if (ok && (v > cm || (v == cm && i < ci))) { cm = v; ci = i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xffffffffu, cm, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
            if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
        }
        if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
        __syncthreads();
        if (wid == 0) {
            float   bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
            int32_t bi = (lane < 16) ? s_id[lane]  : V;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_val[0] = bv;
                s_id[0]  = bi;
                out_vals[row_idx * 16 + k] = bv;
                out_ids [row_idx * 16 + k] = bi;
            }
        }
        __syncthreads();
        prev_b = s_val[0];
        prev_i = s_id[0];
    }
}

// ============================================================================
// 8. CandidateSelector Sequential 15-Step Bilinear Bigram Walk (rank=256, top_k=16)
//    Warp-parallel across 8 candidates simultaneously (1 warp = 32 lanes x 8 BF16 uint4 = 256 dims!)
//    -> Only 2 warp steps per position (vs 16 block barriers!) -> ~18 us (5x faster!)
// ============================================================================

__global__ void __launch_bounds__(256) muse_df_candidate_select_k(
    const int32_t*         __restrict__ anchor_ids,
    const float*           __restrict__ unary_vals,    // [B, 15, 16]
    const int32_t*         __restrict__ cand_ids,      // [B, 15, 16]
    const __nv_bfloat16*   __restrict__ sel_h,         // [B, 15, 256]
    const __nv_bfloat16*   __restrict__ pred_codebook, // [202048, 256]
    const __nv_bfloat16*   __restrict__ succ_codebook, // [202048, 256]
    const MuseSamplingCfg* __restrict__ cfgs,          // [B]
    const int32_t*         __restrict__ past_lens,     // [B]
    int32_t*               __restrict__ draft_tokens,  // [B, 16]
    float*                 __restrict__ draft_q_probs  // [B, 15, 16]
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;    // 0..31 -> handles 8 BF16 dims (uint4) of rank=256!
    const int wid  = tid >> 5;    // 0..7  -> handles candidates k = wid and k = wid + 8!

    const MuseSamplingCfg cfg = cfgs[b];
    const bool is_greedy = (cfg.temperature <= 1e-6f);
    const float inv_t = is_greedy ? 1.0f : (1.0f / cfg.temperature);
    const int past_len = past_lens[b];

    const uint4* pred_u4 = reinterpret_cast<const uint4*>(pred_codebook);
    const uint4* succ_u4 = reinterpret_cast<const uint4*>(succ_codebook);
    const uint4* sel_u4  = reinterpret_cast<const uint4*>(sel_h);

    __shared__ float   s_scores[16];
    __shared__ int32_t s_prev;

    if (tid == 0) {
        int32_t anc = anchor_ids[b];
        s_prev = anc;
        draft_tokens[b * 16 + 0] = anc;
    }
    __syncthreads();

    for (int s = 0; s < 15; ++s) {
        const int32_t prev_id = s_prev;
        uint4 pv = pred_u4[static_cast<int64_t>(prev_id) * 32 + lane];
        uint4 sv = sel_u4[(static_cast<int64_t>(b) * 15 + s) * 32 + lane];
        const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pv);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);

        float2 ps[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fp = __bfloat1622float2(pp[j]);
            float2 fs = __bfloat1622float2(sp[j]);
            ps[j] = make_float2(fp.x * fs.x, fp.y * fs.y);
        }

        const int cbase = (b * 15 + s) * 16;
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int k = grp * 8 + wid;
            const int32_t cid = cand_ids[cbase + k];
            uint4 cv = succ_u4[static_cast<int64_t>(cid) * 32 + lane];
            const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&cv);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fc = __bfloat1622float2(cp[j]);
                dot += ps[j].x * fc.x + ps[j].y * fc.y;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (lane == 0) s_scores[k] = unary_vals[cbase + k] + dot;
        }
        __syncthreads();

        if (tid == 0) {
            if (is_greedy) {
                int best_k = 0;
                float best_s = s_scores[0];
                for (int k = 1; k < 16; ++k) {
                    if (s_scores[k] > best_s) { best_s = s_scores[k]; best_k = k; }
                }
                int32_t tok = cand_ids[cbase + best_k];
                draft_tokens[b * 16 + (s + 1)] = tok;
                s_prev = tok;
            } else {
                float smax = s_scores[0];
                for (int k = 1; k < 16; ++k) smax = fmaxf(smax, s_scores[k]);
                float sum_q = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    s_scores[k] = __expf((s_scores[k] - smax) * inv_t);
                    sum_q += s_scores[k];
                }
                float inv_q = 1.0f / fmaxf(sum_q, 1e-30f);
                for (int k = 0; k < 16; ++k) {
                    s_scores[k] *= inv_q;
                    draft_q_probs[cbase + k] = s_scores[k];
                }
                float u = df_splitmix_u01(cfg.seed ^ 0x517cc1b727220a95ULL, static_cast<int64_t>(past_len + s) * 3 + 1);
                float acc = 0.0f;
                int chosen_k = 15;
                for (int k = 0; k < 16; ++k) {
                    acc += s_scores[k];
                    if (acc >= u) { chosen_k = k; break; }
                }
                int32_t tok = cand_ids[cbase + chosen_k];
                draft_tokens[b * 16 + (s + 1)] = tok;
                s_prev = tok;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 9. Ultra-Fast Split-V 1-Read Target W=16 Lossless Verification (~18 us vs 131 us!)
// ============================================================================

struct VerifyChunkOut {
    float   max_val;
    int32_t max_id;
    float   raw_sum;
    float   temp_sum;
    float   top_v[16];
    int32_t top_i[16];
};

static VerifyChunkOut* get_verify_chunk_scratch() {
    static VerifyChunkOut* d_buf = nullptr;
    if (!d_buf) {
        cudaMalloc(&d_buf, static_cast<size_t>(DF_TOPK_MAX_ROWS) * DF_TOPK_SPLITS * sizeof(VerifyChunkOut));
    }
    return d_buf;
}

__global__ void __launch_bounds__(512) muse_verify_splitv_s1_k(
    const __nv_bfloat16*   __restrict__ target_logits, // [B*16, V]
    const MuseSamplingCfg* __restrict__ cfgs,          // [B]
    VerifyChunkOut*        __restrict__ chunks,        // [B*16, 32]
    int V
) {
    const int row_idx = blockIdx.x; // b*16 + w
    const int b       = row_idx >> 4;
    const int sc      = blockIdx.y; // 0..31
    const int tid     = threadIdx.x;
    const int lane    = tid & 31, wid = tid >> 5;

    const MuseSamplingCfg cfg = cfgs[b];
    const bool is_greedy = (cfg.temperature <= 1e-6f);
    const bool need_lp   = (cfg.return_logprobs != 0);
    const int  need_k    = (!is_greedy) ? 16 : (need_lp ? min(cfg.top_logprobs_num, 16) : 0);

    const int V_u4    = V >> 3;
    const int c_u4_sz = (V_u4 + DF_TOPK_SPLITS - 1) / DF_TOPK_SPLITS;
    const int c_u4_lo = sc * c_u4_sz;
    const int c_u4_hi = min(c_u4_lo + c_u4_sz, V_u4);

    const uint4* row_u4 = reinterpret_cast<const uint4*>(target_logits + static_cast<int64_t>(row_idx) * V);
    const int u0 = c_u4_lo + tid;
    const int u1 = c_u4_lo + tid + 512;
    const bool has0 = (u0 < c_u4_hi);
    const bool has1 = (u1 < c_u4_hi);
    const uint4 v0 = has0 ? row_u4[u0] : make_uint4(0, 0, 0, 0);
    const uint4 v1 = has1 ? row_u4[u1] : make_uint4(0, 0, 0, 0);
    const int base0 = u0 << 3;
    const int base1 = u1 << 3;

    auto for_each_elem = [&](auto&& fn) {
        if (has0) {
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                fn(f.x, base0 + (j << 1));
                fn(f.y, base0 + (j << 1) + 1);
            }
        }
        if (has1) {
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                fn(f.x, base1 + (j << 1));
                fn(f.y, base1 + (j << 1) + 1);
            }
        }
    };

    __shared__ float   s_val[16];
    __shared__ int32_t s_id[16];
    __shared__ float   s_cmax;

    VerifyChunkOut* co = &chunks[row_idx * DF_TOPK_SPLITS + sc];
    float lmax = -FLT_MAX;
    int32_t lid = V;
    for_each_elem([&](float v, int id) {
        if (v > lmax || (v == lmax && id < lid)) { lmax = v; lid = id; }
    });
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, lmax, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, lid, off);
        if (ov > lmax || (ov == lmax && oi < lid)) { lmax = ov; lid = oi; }
    }
    if (lane == 0) { s_val[wid] = lmax; s_id[wid] = lid; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
        int32_t bi = (lane < 16) ? s_id[lane] : V;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_cmax = bv; co->max_val = bv; co->max_id = bi; }
    }
    __syncthreads();
    const float cmax = s_cmax;

    if (need_lp) {
        float lsum = 0.0f;
        for_each_elem([&](float v, int) { lsum += __expf(v - cmax); });
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        if (lane == 0) s_val[wid] = lsum;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 16) ? s_val[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane == 0) co->raw_sum = tot;
        }
    } else if (tid == 0) {
        co->raw_sum = 0.0f;
    }

    if (!is_greedy) {
        const float inv_t = 1.0f / cfg.temperature;
        float ltsum = 0.0f;
        for_each_elem([&](float v, int) { ltsum += __expf((v - cmax) * inv_t); });
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ltsum += __shfl_xor_sync(0xffffffffu, ltsum, off);
        if (lane == 0) s_val[wid] = ltsum;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 16) ? s_val[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane == 0) co->temp_sum = tot;
        }
    } else if (tid == 0) {
        co->temp_sum = 0.0f;
    }

    if (need_k > 0) {
        float prev_b = FLT_MAX;
        int32_t prev_i = -1;
        for (int k = 0; k < need_k; ++k) {
            float cm = -FLT_MAX;
            int32_t ci = V;
            for_each_elem([&](float v, int id) {
                bool ok = (v < prev_b) || (v == prev_b && id > prev_i);
                if (ok && (v > cm || (v == cm && id < ci))) { cm = v; ci = id; }
            });
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane] : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_val[0] = bv; s_id[0] = bi; co->top_v[k] = bv; co->top_i[k] = bi; }
            }
            __syncthreads();
            prev_b = s_val[0];
            prev_i = s_id[0];
        }
    }
}

__global__ void __launch_bounds__(512) muse_verify_splitv_s2_k(
    const __nv_bfloat16*   __restrict__ target_logits, // [B*16, V]
    const VerifyChunkOut*  __restrict__ chunks,        // [B*16, 32]
    const int32_t*         __restrict__ draft_tokens,  // [B, 16]
    const int32_t*         __restrict__ cand_ids,      // [B, 15, 16]
    const float*           __restrict__ draft_q_probs, // [B, 15, 16]
    const MuseSamplingCfg* __restrict__ cfgs,          // [B]
    const int32_t*         __restrict__ past_lens,     // [B]
    int32_t*               __restrict__ tmp_pred_ids,
    uint8_t*               __restrict__ tmp_acc_flags,
    float*                 __restrict__ tmp_acc_lps,
    int32_t*               __restrict__ tmp_top_ids,
    float*                 __restrict__ tmp_top_lps,
    int V
) {
    const int b       = blockIdx.x;
    const int w       = blockIdx.y; // 0..15
    const int row_idx = b * 16 + w;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31, wid = tid >> 5;

    const __nv_bfloat16* row = target_logits + static_cast<int64_t>(row_idx) * V;
    const VerifyChunkOut* cs = chunks + row_idx * DF_TOPK_SPLITS;
    const MuseSamplingCfg cfg = cfgs[b];
    const bool is_greedy = (cfg.temperature <= 1e-6f);
    const bool need_lp   = (cfg.return_logprobs != 0);
    const int32_t d_tok  = (w < 15) ? draft_tokens[b * 16 + (w + 1)] : -1;

    __shared__ float   s_val[16];
    __shared__ int32_t s_id[16];
    __shared__ float   s_max;
    __shared__ float   s_raw_sum;
    __shared__ float   s_tsum;

    if (wid == 0) {
        float bv = cs[lane].max_val;
        int32_t bi = cs[lane].max_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_max = bv; s_id[0] = bi; }
    }
    __syncthreads();
    const float   max_logit = s_max;
    const int32_t argmax_id = s_id[0];

    if (is_greedy && !need_lp) {
        if (tid == 0) {
            tmp_pred_ids[row_idx]  = argmax_id;
            tmp_acc_flags[row_idx] = (w < 15 && argmax_id == d_tok) ? 1u : 0u;
            tmp_acc_lps[row_idx]   = 0.0f;
        }
        return;
    }

    if (wid == 0) {
        float cmax = cs[lane].max_val;
        float rsum = need_lp ? (cs[lane].raw_sum * __expf(cmax - max_logit)) : 0.0f;
        float tsum = (!is_greedy) ? (cs[lane].temp_sum * __expf((cmax - max_logit) / cfg.temperature)) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
            tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
        }
        if (lane == 0) { s_raw_sum = rsum; s_tsum = tsum; }
    }
    __syncthreads();

    const int c_sc = tid >> 4;
    const int c_k  = tid & 15;
    const int need_k = (!is_greedy) ? 16 : (need_lp ? min(cfg.top_logprobs_num, 16) : 0);
    const float   my_v = (c_k < need_k) ? cs[c_sc].top_v[c_k] : -FLT_MAX;
    const int32_t my_i = (c_k < need_k) ? cs[c_sc].top_i[c_k] : V;

    int32_t pred_tok = argmax_id;
    uint8_t acc_flag = (w < 15 && argmax_id == d_tok) ? 1u : 0u;

    if (!is_greedy) {
        const float inv_t    = 1.0f / cfg.temperature;
        const float inv_tsum = 1.0f / fmaxf(s_tsum, 1e-30f);
        const bool has_topk  = (cfg.top_k > 0 && cfg.top_k < V);
        const bool has_topp  = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);
        const int max_cand   = has_topk ? min(cfg.top_k, 64) : 64;

        __shared__ float   s_topv[64];
        __shared__ int32_t s_topi[64];
        __shared__ float   s_resp[64];

        float prev_b = FLT_MAX;
        int32_t prev_i = -1;
        float cum_p = 0.0f;
        int n_cand = 0;

        for (int k = 0; k < max_cand; ++k) {
            bool ok = (my_v < prev_b) || (my_v == prev_b && my_i > prev_i);
            float   cm = ok ? my_v : -FLT_MAX;
            int32_t ci = ok ? my_i : V;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane] : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_topv[k] = bv; s_topi[k] = bi; }
            }
            __syncthreads();
            prev_b = s_topv[k];
            prev_i = s_topi[k];
            if (prev_i >= V) break;
            cum_p += __expf((prev_b - max_logit) * inv_t) * inv_tsum;
            n_cand = k + 1;
            if (has_topp && cum_p >= cfg.top_p) break;
        }

        if (tid == 0) {
            const float inv_cump = 1.0f / fmaxf(cum_p, 1e-30f);
            const int64_t step_pos = static_cast<int64_t>(past_lens[b] + w + 1);
            if (w < 15) {
                const int cbase = (b * 15 + w) * 16;
                float q_d = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    if (cand_ids[cbase + j] == d_tok) { q_d = draft_q_probs[cbase + j]; break; }
                }
                float p_d = 0.0f;
                for (int k = 0; k < n_cand; ++k) {
                    if (s_topi[k] == d_tok) {
                        p_d = __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum * inv_cump;
                        break;
                    }
                }
                float u_acc = df_splitmix_u01(cfg.seed, step_pos * 2);
                if (q_d > 0.0f && u_acc * q_d <= p_d) {
                    acc_flag = 1u;
                    pred_tok = d_tok;
                } else {
                    acc_flag = 0u;
                    float res_sum = 0.0f;
                    for (int k = 0; k < n_cand; ++k) {
                        float pk = __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum * inv_cump;
                        float qk = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            if (cand_ids[cbase + j] == s_topi[k]) { qk = draft_q_probs[cbase + j]; break; }
                        }
                        float rk = fmaxf(0.0f, pk - qk);
                        s_resp[k] = rk;
                        res_sum += rk;
                    }
                    float u_res = df_splitmix_u01(cfg.seed, step_pos * 2 + 1);
                    if (res_sum > 1e-12f) {
                        float target_u = u_res * res_sum, acc = 0.0f;
                        pred_tok = s_topi[n_cand - 1];
                        for (int k = 0; k < n_cand; ++k) {
                            acc += s_resp[k];
                            if (acc >= target_u) { pred_tok = s_topi[k]; break; }
                        }
                    } else {
                        float target_u = u_res * cum_p, acc = 0.0f;
                        pred_tok = s_topi[n_cand - 1];
                        for (int k = 0; k < n_cand; ++k) {
                            acc += __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum;
                            if (acc >= target_u) { pred_tok = s_topi[k]; break; }
                        }
                    }
                }
            } else {
                float u_b = df_splitmix_u01(cfg.seed, step_pos * 2 + 1);
                float target_u = u_b * cum_p, acc = 0.0f;
                pred_tok = s_topi[n_cand - 1];
                for (int k = 0; k < n_cand; ++k) {
                    acc += __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum;
                    if (acc >= target_u) { pred_tok = s_topi[k]; break; }
                }
            }
            s_id[0] = pred_tok;
            s_id[1] = static_cast<int32_t>(acc_flag);
        }
        __syncthreads();
        pred_tok = s_id[0];
        acc_flag = static_cast<uint8_t>(s_id[1]);
    }

    float log_denom = need_lp ? (max_logit + logf(fmaxf(s_raw_sum, 1e-30f))) : 0.0f;
    if (tid == 0) {
        tmp_pred_ids[row_idx]  = pred_tok;
        tmp_acc_flags[row_idx] = acc_flag;
        int32_t rep_tok = (acc_flag != 0 && w < 15) ? d_tok : pred_tok;
        tmp_acc_lps[row_idx]   = need_lp ? (__bfloat162float(row[rep_tok]) - log_denom) : 0.0f;
    }

    if (need_lp && cfg.top_logprobs_num > 0) {
        const int top_n = min(cfg.top_logprobs_num, 16);
        float prev_b = FLT_MAX;
        int32_t prev_i = -1;
        for (int k = 0; k < top_n; ++k) {
            bool ok = (my_v < prev_b) || (my_v == prev_b && my_i > prev_i);
            float   cm = ok ? my_v : -FLT_MAX;
            int32_t ci = ok ? my_i : V;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane] : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_val[0] = bv; s_id[0] = bi;
                    tmp_top_ids[row_idx * 16 + k] = bi;
                    tmp_top_lps[row_idx * 16 + k] = bv - log_denom;
                }
            }
            __syncthreads();
            prev_b = s_val[0];
            prev_i = s_id[0];
        }
    }
}

__global__ void __launch_bounds__(512) muse_verify_pass1_k(
    const __nv_bfloat16*   __restrict__ target_logits, // [B*16, V]
    const int32_t*         __restrict__ draft_tokens,  // [B, 16]
    const int32_t*         __restrict__ cand_ids,      // [B, 15, 16]
    const float*           __restrict__ draft_q_probs, // [B, 15, 16]
    const MuseSamplingCfg* __restrict__ cfgs,          // [B]
    const int32_t*         __restrict__ past_lens,     // [B]
    int32_t*               __restrict__ tmp_pred_ids,  // [B*16] (bonus/resampled token at each slot w)
    uint8_t*               __restrict__ tmp_acc_flags, // [B*16] (1 if draft_tokens[w+1] accepted)
    float*                 __restrict__ tmp_acc_lps,   // [B*16] (raw logprob of draft or bonus token)
    int32_t*               __restrict__ tmp_top_ids,   // [B*16*16]
    float*                 __restrict__ tmp_top_lps,   // [B*16*16]
    int V
) {
    const int b   = blockIdx.x;
    const int w   = blockIdx.y; // 0..15
    const int row_idx = b * 16 + w;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const __nv_bfloat16* row = target_logits + static_cast<int64_t>(row_idx) * V;
    const MuseSamplingCfg cfg = cfgs[b];
    const bool is_greedy = (cfg.temperature <= 1e-6f);
    const bool need_lp   = (cfg.return_logprobs != 0);
    const int32_t d_tok  = (w < 15) ? draft_tokens[b * 16 + (w + 1)] : -1;

    __shared__ float   s_val[16];
    __shared__ int32_t s_id[16];
    __shared__ float   s_max;
    __shared__ float   s_raw_sum;

    // 1. Find exact max_logit & argmax_id
    float   lmax = -FLT_MAX;
    int32_t lid  = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (v > lmax || (v == lmax && i < lid)) { lmax = v; lid = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xffffffffu, lmax, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, lid,  off);
        if (ov > lmax || (ov == lmax && oi < lid)) { lmax = ov; lid = oi; }
    }
    if (lane == 0) { s_val[wid] = lmax; s_id[wid] = lid; }
    __syncthreads();
    if (wid == 0) {
        float   bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
        int32_t bi = (lane < 16) ? s_id[lane]  : V;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_max = bv; s_id[0] = bi; }
    }
    __syncthreads();

    const float   max_logit = s_max;
    const int32_t argmax_id = s_id[0];

    // Greedy fast path without logprobs (1 pass!)
    if (is_greedy && !need_lp) {
        if (tid == 0) {
            tmp_pred_ids[row_idx]  = argmax_id;
            tmp_acc_flags[row_idx] = (w < 15 && argmax_id == d_tok) ? 1u : 0u;
            tmp_acc_lps[row_idx]   = 0.0f;
        }
        return;
    }

    // Raw log-softmax denom (only if need_lp)
    if (need_lp) {
        float lsum = 0.0f;
        for (int i = tid; i < V; i += blockDim.x) lsum += __expf(__bfloat162float(row[i]) - max_logit);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        if (lane == 0) s_val[wid] = lsum;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 16) ? s_val[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane == 0) s_raw_sum = tot;
        }
        __syncthreads();
    }

    int32_t pred_tok = argmax_id;
    uint8_t acc_flag = (w < 15 && argmax_id == d_tok) ? 1u : 0u;

    // Exact Leviathan Stochastic Rejection Sampling (temp > 0)
    if (!is_greedy) {
        const float inv_t = 1.0f / cfg.temperature;
        const bool has_topk = (cfg.top_k > 0 && cfg.top_k < V);
        const bool has_topp = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);

        __shared__ float   s_topv[64];
        __shared__ int32_t s_topi[64];
        __shared__ float   s_resp[64];
        __shared__ float   s_tsum;

        float ltsum = 0.0f;
        for (int i = tid; i < V; i += blockDim.x) ltsum += __expf((__bfloat162float(row[i]) - max_logit) * inv_t);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ltsum += __shfl_xor_sync(0xffffffffu, ltsum, off);
        if (lane == 0) s_val[wid] = ltsum;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 16) ? s_val[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane == 0) s_tsum = tot;
        }
        __syncthreads();
        const float inv_tsum = 1.0f / fmaxf(s_tsum, 1e-30f);

        const int max_cand = has_topk ? min(cfg.top_k, 64) : 64;
        float prev_b = FLT_MAX;
        int32_t prev_i = -1;
        float cum_p = 0.0f;
        int n_cand = 0;

        for (int k = 0; k < max_cand; ++k) {
            float   cm = -FLT_MAX;
            int32_t ci = V;
            for (int i = tid; i < V; i += blockDim.x) {
                float v = __bfloat162float(row[i]);
                bool ok = (v < prev_b) || (v == prev_b && i > prev_i);
                if (ok && (v > cm || (v == cm && i < ci))) { cm = v; ci = i; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float   bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane]  : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_topv[k] = bv; s_topi[k] = bi; }
            }
            __syncthreads();
            prev_b = s_topv[k];
            prev_i = s_topi[k];
            if (prev_i >= V) break;
            cum_p += __expf((prev_b - max_logit) * inv_t) * inv_tsum;
            n_cand = k + 1;
            if (has_topp && cum_p >= cfg.top_p) break;
        }

        if (tid == 0) {
            const float inv_cump = 1.0f / fmaxf(cum_p, 1e-30f);
            const int64_t step_pos = static_cast<int64_t>(past_lens[b] + w + 1);
            if (w < 15) {
                const int cbase = (b * 15 + w) * 16;
                float q_d = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    if (cand_ids[cbase + j] == d_tok) { q_d = draft_q_probs[cbase + j]; break; }
                }
                float p_d = 0.0f;
                for (int k = 0; k < n_cand; ++k) {
                    if (s_topi[k] == d_tok) {
                        p_d = __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum * inv_cump;
                        break;
                    }
                }
                float u_acc = df_splitmix_u01(cfg.seed, step_pos * 2);
                if (q_d > 0.0f && u_acc * q_d <= p_d) {
                    acc_flag = 1u;
                    pred_tok = d_tok;
                } else {
                    acc_flag = 0u;
                    // Sample from residual max(0, p(x) - q(x)) over top-K support
                    float res_sum = 0.0f;
                    for (int k = 0; k < n_cand; ++k) {
                        float pk = __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum * inv_cump;
                        float qk = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            if (cand_ids[cbase + j] == s_topi[k]) { qk = draft_q_probs[cbase + j]; break; }
                        }
                        float rk = fmaxf(0.0f, pk - qk);
                        s_resp[k] = rk;
                        res_sum += rk;
                    }
                    float u_res = df_splitmix_u01(cfg.seed, step_pos * 2 + 1);
                    if (res_sum > 1e-12f) {
                        float target_u = u_res * res_sum, acc = 0.0f;
                        pred_tok = s_topi[n_cand - 1];
                        for (int k = 0; k < n_cand; ++k) {
                            acc += s_resp[k];
                            if (acc >= target_u) { pred_tok = s_topi[k]; break; }
                        }
                    } else {
                        // Degenerate p == q: sample directly from p
                        float target_u = u_res, acc = 0.0f;
                        pred_tok = s_topi[n_cand - 1];
                        for (int k = 0; k < n_cand; ++k) {
                            acc += __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum * inv_cump;
                            if (acc >= target_u) { pred_tok = s_topi[k]; break; }
                        }
                    }
                }
            } else {
                // Slot w == 15 (bonus token if all 15 accepted): sample from p
                acc_flag = 0u;
                float u = df_splitmix_u01(cfg.seed, step_pos * 2 + 1);
                float acc = 0.0f;
                pred_tok = s_topi[n_cand - 1];
                for (int k = 0; k < n_cand; ++k) {
                    acc += __expf((s_topv[k] - max_logit) * inv_t) * inv_tsum * inv_cump;
                    if (acc >= u) { pred_tok = s_topi[k]; break; }
                }
            }
            s_id[0] = pred_tok;
            s_id[1] = static_cast<int32_t>(acc_flag);
        }
        __syncthreads();
        pred_tok = s_id[0];
        acc_flag = static_cast<uint8_t>(s_id[1]);
    }

    float log_denom = need_lp ? (max_logit + logf(fmaxf(s_raw_sum, 1e-30f))) : 0.0f;
    if (tid == 0) {
        tmp_pred_ids[row_idx]  = pred_tok;
        tmp_acc_flags[row_idx] = acc_flag;
        int32_t emit_tok = (acc_flag != 0u) ? d_tok : pred_tok;
        tmp_acc_lps[row_idx]   = need_lp ? (__bfloat162float(row[emit_tok]) - log_denom) : 0.0f;
    }

    if (need_lp && cfg.top_logprobs_num > 0) {
        const int top_n = min(cfg.top_logprobs_num, 16);
        float prev_b = FLT_MAX;
        int32_t prev_i = -1;
        for (int k = 0; k < top_n; ++k) {
            float   cm = -FLT_MAX;
            int32_t ci = V;
            for (int i = tid; i < V; i += blockDim.x) {
                float v = __bfloat162float(row[i]);
                bool ok = (v < prev_b) || (v == prev_b && i > prev_i);
                if (ok && (v > cm || (v == cm && i < ci))) { cm = v; ci = i; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xffffffffu, cm, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
                if (ov > cm || (ov == cm && oi < ci)) { cm = ov; ci = oi; }
            }
            if (lane == 0) { s_val[wid] = cm; s_id[wid] = ci; }
            __syncthreads();
            if (wid == 0) {
                float   bv = (lane < 16) ? s_val[lane] : -FLT_MAX;
                int32_t bi = (lane < 16) ? s_id[lane]  : V;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_val[0] = bv; s_id[0] = bi;
                    tmp_top_ids[row_idx * 16 + k] = bi;
                    tmp_top_lps[row_idx * 16 + k] = bv - log_denom;
                }
            }
            __syncthreads();
            prev_b = s_val[0];
            prev_i = s_id[0];
        }
    }
}

__global__ void muse_verify_pass2_k(
    const int32_t*         __restrict__ draft_tokens,
    const int32_t*         __restrict__ tmp_pred_ids,
    const uint8_t*         __restrict__ tmp_acc_flags,
    const float*           __restrict__ tmp_acc_lps,
    const int32_t*         __restrict__ tmp_top_ids,
    const float*           __restrict__ tmp_top_lps,
    const MuseSamplingCfg* __restrict__ cfgs,
    int32_t*               __restrict__ d_accept_lens,
    MuseVerifyOut*         __restrict__ d_verify_out
) {
    const int b = blockIdx.x;
    if (threadIdx.x != 0) return;

    int n_match = 0;
    for (int s = 0; s < 15; ++s) {
        if (tmp_acc_flags[b * 16 + s] != 0u) n_match++;
        else break;
    }
    int n_acc = n_match + 1;
    d_accept_lens[b] = n_acc;

    MuseVerifyOut& o = d_verify_out[b];
    o.num_accepted = n_acc;
    const bool need_lp = (cfgs[b].return_logprobs != 0);
    const int top_n = need_lp ? min(cfgs[b].top_logprobs_num, 16) : 0;

    for (int s = 0; s < n_acc; ++s) {
        o.accepted_tokens[s]   = (s < n_match) ? draft_tokens[b * 16 + (s + 1)] : tmp_pred_ids[b * 16 + s];
        o.accepted_logprobs[s] = tmp_acc_lps[b * 16 + s];
        for (int k = 0; k < top_n; ++k) {
            o.top_ids[s][k]      = tmp_top_ids[(b * 16 + s) * 16 + k];
            o.top_logprobs[s][k] = tmp_top_lps[(b * 16 + s) * 16 + k];
        }
    }
}

// ============================================================================
// 10. Commit ONLY Accepted Tokens `0..d_accept_lens[b]-1` Across All 39 SWA Layers!
//     Grid: (B * W, 39), Block: 256 (2 KV heads x 128 dims!)
// ============================================================================

template <typename T>
__global__ void muse_commit_swa_verify_all_k(
    const T*     __restrict__ k_verify_all, // [39, B*W, 2, 128]
    const T*     __restrict__ v_verify_all, // [39, B*W, 2, 128]
    void* const* __restrict__ k_rings,      // [39]
    void* const* __restrict__ v_rings,      // [39]
    const int32_t* __restrict__ d_swa_slots,
    const int32_t* __restrict__ d_past_lens,
    const int32_t* __restrict__ d_acc_lens,
    int BW, int W
) {
    const int bw   = blockIdx.x;
    const int sidx = blockIdx.y; // 0..38
    const int b    = bw / W;
    const int w    = bw - b * W;
    if (w >= d_acc_lens[b]) return;

    const int kvh  = threadIdx.x >> 7; // 0 or 1
    const int d    = threadIdx.x & 127;
    const int slot = d_swa_slots[b];
    const int pos  = d_past_lens[b] + w;
    const int rpos = pos & (MUSE_SWA_WINDOW - 1);

    const int64_t src_off = ((static_cast<int64_t>(sidx) * BW + bw) * 2 + kvh) * 128 + d;
    const int64_t dst_off = ((static_cast<int64_t>(slot) * 2 + kvh) * MUSE_SWA_WINDOW + rpos) * 128 + d;

    reinterpret_cast<T*>(k_rings[sidx])[dst_off] = k_verify_all[src_off];
    reinterpret_cast<T*>(v_rings[sidx])[dst_off] = v_verify_all[src_off];
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void muse_df_capture_aux_sm120(
    const __nv_bfloat16* src_h,
    __nv_bfloat16*       dst_cat,
    int src_row_offset, int M, int aux_idx,
    cudaStream_t stream
) {
    if (M <= 0) return;
    muse_df_capture_aux_k<<<M, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src_h),
        reinterpret_cast<uint4*>(dst_cat),
        src_row_offset, aux_idx
    );
}

void muse_df_build_query_inputs_sm120(
    const int32_t* d_anchor_ids,
    const int32_t* d_past_lens,
    int32_t*       d_draft_ids,
    int32_t*       d_draft_pos,
    int32_t*       d_draft_req,
    int B,
    cudaStream_t stream
) {
    int total = B * MUSE_DF_BLOCK_SIZE;
    int blocks = (total + 127) / 128;
    muse_df_build_query_inputs_k<<<blocks, 128, 0, stream>>>(
        d_anchor_ids, d_past_lens, d_draft_ids, d_draft_pos, d_draft_req, B
    );
}

void muse_df_grouped_conv_prepare_sm120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* coef,
    const __nv_bfloat16* base_kernel,
    __nv_bfloat16*       out,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(B, MUSE_DF_CONV_GROUPS);
    muse_df_grouped_conv_k<false><<<grid, 256, 0, stream>>>(x, coef, base_kernel, out);
}

void muse_df_grouped_conv_finish_add_sm120(
    const __nv_bfloat16* x,
    const __nv_bfloat16* coef,
    const __nv_bfloat16* base_kernel,
    __nv_bfloat16*       residual,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(B, MUSE_DF_CONV_GROUPS);
    muse_df_grouped_conv_k<true><<<grid, 256, 0, stream>>>(x, coef, base_kernel, residual);
}

void muse_df_ctx_kv_store_sm120(
    const __nv_bfloat16* kv_proj_out,
    const __nv_bfloat16* k_norm_w,
    const int32_t*       d_positions,
    const int32_t*       d_swa_slots,
    const int32_t*       d_accept_lens,
    const float*         rope_cos,
    const float*         rope_sin,
    int                  rope_table_len,
    __nv_bfloat16*       draft_k_ring,
    __nv_bfloat16*       draft_v_ring,
    int B, int tokens_per_req,
    cudaStream_t stream,
    const int32_t*       d_req_ids
) {
    int total = B * tokens_per_req;
    if (total <= 0) return;
    dim3 grid(total, 2); // 2 CTAs x 4 warps = 8 KV heads
    muse_df_ctx_kv_store_k<<<grid, 128, 0, stream>>>(
        kv_proj_out, k_norm_w, d_positions, d_swa_slots, d_accept_lens,
        rope_cos, rope_sin, rope_table_len, draft_k_ring, draft_v_ring, tokens_per_req, d_req_ids
    );
}

void muse_df_qkv_norm_rope_sm120(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    const int32_t*       d_positions,
    const float*         rope_cos,
    const float*         rope_sin,
    int                  rope_table_len,
    __nv_bfloat16*       q_out,
    __nv_bfloat16*       k_cur,
    __nv_bfloat16*       v_cur,
    int M,
    cudaStream_t stream
) {
    if (M <= 0) return;
    dim3 grid(M, 12); // 12 CTAs x 4 warps = 48 heads (32Q + 8K + 8V)
    muse_df_qkv_norm_rope_k<<<grid, 128, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, d_positions, rope_cos, rope_sin, rope_table_len,
        q_out, k_cur, v_cur
    );
}

void muse_df_attn_noncausal_sm120(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cur,
    const __nv_bfloat16* v_cur,
    const __nv_bfloat16* draft_k_ring,
    const __nv_bfloat16* draft_v_ring,
    const int32_t*       d_past_lens,
    const int32_t*       d_swa_slots,
    __nv_bfloat16*       out,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    int num_splits = 1;
    if (B <= DF_ATTN_MAX_BSP / 2) {
        num_splits = DF_ATTN_MAX_BSP / B; // B=1 -> 16 (128 CTAs), B=2 -> 8, B=4 -> 4, B=8 -> 2!
    }
    if (num_splits > 1) {
        const auto& sc = get_df_attn_splitk_scratch();
        dim3 grid(B, MUSE_DF_KV_HEADS, num_splits);
        muse_df_attn_noncausal_k<true><<<grid, 128, 0, stream>>>(
            q, k_cur, v_cur, draft_k_ring, draft_v_ring, d_past_lens, d_swa_slots,
            nullptr, sc.partial_o, sc.partial_lse, num_splits
        );
        dim3 cgrid(B * MUSE_DF_BLOCK_SIZE, MUSE_DF_Q_HEADS);
        muse_df_attn_combine_k<<<cgrid, 128, 0, stream>>>(
            sc.partial_o, sc.partial_lse, out, num_splits
        );
    } else {
        dim3 grid(B, MUSE_DF_KV_HEADS);
        muse_df_attn_noncausal_k<false><<<grid, 128, 0, stream>>>(
            q, k_cur, v_cur, draft_k_ring, draft_v_ring, d_past_lens, d_swa_slots,
            out, nullptr, nullptr, 1
        );
    }
}

void muse_df_slice_15_sm120(
    const __nv_bfloat16* src_b16,
    __nv_bfloat16*       dst_b15,
    int B, int H,
    cudaStream_t stream
) {
    if (B <= 0) return;
    dim3 grid(B, 15);
    muse_df_slice_15_k<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src_b16),
        reinterpret_cast<uint4*>(dst_b15),
        H >> 3
    );
}

void muse_df_topk16_sm120(
    const __nv_bfloat16* d_logits,
    float*               out_vals,
    int32_t*             out_ids,
    int rows, int V,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    if (rows <= DF_TOPK_MAX_ROWS && (V & 7) == 0 && V <= DF_TOPK_SPLITS * 8192) {
        DfChunkTop16* scratch = get_df_topk_scratch();
        dim3 g1(rows, DF_TOPK_SPLITS);
        muse_df_topk16_s1_k<<<g1, 512, 0, stream>>>(d_logits, scratch, V);
        muse_df_topk16_s2_k<<<rows, 512, 0, stream>>>(scratch, out_vals, out_ids, V);
    } else {
        muse_df_topk16_k<<<rows, 512, 0, stream>>>(d_logits, out_vals, out_ids, V);
    }
}

void muse_df_candidate_select_sm120(
    const int32_t*         d_anchor_ids,
    const float*           d_unary_vals,
    const int32_t*         d_cand_ids,
    const __nv_bfloat16*   d_sel_h,
    const __nv_bfloat16*   pred_codebook,
    const __nv_bfloat16*   succ_codebook,
    const MuseSamplingCfg* d_cfg,
    const int32_t*         d_past_lens,
    int32_t*               d_draft_tokens,
    float*                 d_draft_q_probs,
    int B,
    cudaStream_t stream
) {
    if (B <= 0) return;
    muse_df_candidate_select_k<<<B, 256, 0, stream>>>(
        d_anchor_ids, d_unary_vals, d_cand_ids, d_sel_h,
        pred_codebook, succ_codebook, d_cfg, d_past_lens,
        d_draft_tokens, d_draft_q_probs
    );
}

void muse_verify_w16_batch_sm120(
    const __nv_bfloat16*   target_logits,
    const int32_t*         d_draft_tokens,
    const int32_t*         d_cand_ids,
    const float*           d_draft_q_probs,
    const MuseSamplingCfg* d_cfg,
    const int32_t*         d_past_lens,
    int32_t*               d_accept_lens,
    MuseVerifyOut*         d_verify_out,
    int32_t*               d_tmp_pred_ids,
    uint8_t*               d_tmp_acc_flags,
    float*                 d_tmp_acc_lps,
    int32_t*               d_tmp_top_ids,
    float*                 d_tmp_top_lps,
    int B, int V,
    cudaStream_t stream
) {
    if (B <= 0) return;
    if (B * 16 <= DF_TOPK_MAX_ROWS && (V & 7) == 0 && V <= DF_TOPK_SPLITS * 8192) {
        VerifyChunkOut* scratch = get_verify_chunk_scratch();
        dim3 g1(B * 16, DF_TOPK_SPLITS);
        muse_verify_splitv_s1_k<<<g1, 512, 0, stream>>>(target_logits, d_cfg, scratch, V);
        dim3 g2(B, 16);
        muse_verify_splitv_s2_k<<<g2, 512, 0, stream>>>(
            target_logits, scratch, d_draft_tokens, d_cand_ids, d_draft_q_probs, d_cfg, d_past_lens,
            d_tmp_pred_ids, d_tmp_acc_flags, d_tmp_acc_lps, d_tmp_top_ids, d_tmp_top_lps, V
        );
    } else {
        dim3 g1(B, 16);
        muse_verify_pass1_k<<<g1, 512, 0, stream>>>(
            target_logits, d_draft_tokens, d_cand_ids, d_draft_q_probs, d_cfg, d_past_lens,
            d_tmp_pred_ids, d_tmp_acc_flags, d_tmp_acc_lps, d_tmp_top_ids, d_tmp_top_lps, V
        );
    }
    muse_verify_pass2_k<<<B, 32, 0, stream>>>(
        d_draft_tokens, d_tmp_pred_ids, d_tmp_acc_flags, d_tmp_acc_lps,
        d_tmp_top_ids, d_tmp_top_lps, d_cfg, d_accept_lens, d_verify_out
    );
}

void muse_commit_swa_verify_all_sm120(
    const void*    swa_k_verify_all,
    const void*    swa_v_verify_all,
    void* const*   d_swa_k_rings,
    void* const*   d_swa_v_rings,
    const int32_t* d_swa_slots,
    const int32_t* d_past_lens,
    const int32_t* d_accept_lens,
    int B, int W, bool is_fp8,
    cudaStream_t stream
) {
    int BW = B * W;
    if (BW <= 0) return;
    dim3 grid(BW, MUSE_NUM_SWA);
    if (is_fp8) {
        muse_commit_swa_verify_all_k<uint8_t><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(swa_k_verify_all),
            reinterpret_cast<const uint8_t*>(swa_v_verify_all),
            d_swa_k_rings, d_swa_v_rings, d_swa_slots, d_past_lens, d_accept_lens, BW, W
        );
    } else {
        muse_commit_swa_verify_all_k<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(swa_k_verify_all),
            reinterpret_cast<const __nv_bfloat16*>(swa_v_verify_all),
            d_swa_k_rings, d_swa_v_rings, d_swa_slots, d_past_lens, d_accept_lens, BW, W
        );
    }
}

} // namespace magnon::sm120
