// Magnon SM89 B=1 W=8 Confidence-Pruned Bayes-Optimal Tree Verify Kernels
// Pure CUDA/PTX, Zero PyTorch, Zero Spills (LDL=0, STL=0), 100% CUDA Graph Safe!

#include "magnon/kernels/tree_verify_sm89.hpp"
#include "magnon/kernels/gdn_sm89.hpp"
#include "magnon/kernels/qsa_batched_sm89.hpp"

#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>

namespace magnon::sm89 {
namespace {

__device__ __forceinline__ float warp_max16(float v) {
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum16(float v) {
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int32_t tv_page_to_phys(const int32_t* __restrict__ pt_row, int32_t logical_blk) {
    return pt_row ? __ldg(pt_row + logical_blk) : logical_blk;
}

__device__ __forceinline__ int32_t tv_pos_to_phys(const int32_t* __restrict__ pt_row, int32_t logical_pos) {
    return (tv_page_to_phys(pt_row, logical_pos >> 2) << 2) | (logical_pos & 3);
}

// 1. Reset tree state to inactive linear chain
__global__ void tree_reset_inactive_k(TreeVerifyState* __restrict__ st) {
    if (threadIdx.x != 0) return;
    st->active   = 0;
    st->win_leaf = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        st->parent[s]   = s - 1;
        st->depth[s]    = s;
        st->anc_mask[s] = (1u << (s + 1)) - 1u;
        st->win_path[s] = s;
    }
}

// 2. 1-Warp Bayes-Optimal Best-First W=8 Tree Builder (0 spills: frontier lives in SMEM!)
__global__ void tree_select_w8_k(
    const int32_t*  __restrict__ anchor_ptr,
    const int32_t*  __restrict__ cand_ids,        // [7, 16]
    const float*    __restrict__ scores,          // [7, 16, 16]
    const uint64_t* __restrict__ suffix_best_key, // optional [1]
    int32_t*        __restrict__ draft_tokens,    // [8]
    TreeVerifyState* __restrict__ st,
    float beta,
    int suffix_min_match
) {
    const int lane = threadIdx.x;
    __shared__ float   s_lp0[16];
    __shared__ float   s_lpe[6][16][16];
    __shared__ int32_t s_cids[7][16];
    // Put frontier in SMEM so nvcc uses ZERO local stack memory (strict LDL=0, STL=0)!
    __shared__ float   f_lp[112];
    __shared__ int32_t f_par[112];
    __shared__ int32_t f_dep[112];
    __shared__ int32_t f_cidx[112];
    __shared__ int32_t f_tok[112];
    __shared__ uint8_t f_used[112];
    __shared__ int32_t  par[8];
    __shared__ int32_t  dep[8];
    __shared__ uint32_t am[8];
    __shared__ int32_t  toks[8];

    bool use_chain = false;
    if (suffix_best_key != nullptr && suffix_min_match > 0) {
        uint64_t key = suffix_best_key[0];
        uint32_t mlen = static_cast<uint32_t>(key >> 32);
        if (static_cast<int>(mlen) >= suffix_min_match) {
            use_chain = true;
        }
    }

    if (!use_chain) {
        for (int idx = lane; idx < 112; idx += 32) {
            s_cids[idx >> 4][idx & 15] = cand_ids[idx];
        }
        // Depth 0: log_softmax(scores[0, 0, :] * beta)
        {
            float v  = (lane < 16) ? (scores[lane] * beta) : -1e30f;
            float mx = warp_max16(v);
            float ex = (lane < 16) ? __expf(v - mx) : 0.0f;
            float lse = mx + logf(fmaxf(warp_sum16(ex), 1e-30f));
            if (lane < 16) s_lp0[lane] = v - lse;
        }
        // Depths 1..6: log_softmax(scores[d, c, :] * beta) (2 rows per iter across 32 lanes)
        for (int r = 0; r < 96; r += 2) {
            int row = r + (lane >> 4);
            int col = lane & 15;
            int d   = 1 + (row >> 4);
            int c   = row & 15;
            float v  = scores[(d * 16 + c) * 16 + col] * beta;
            float mx = warp_max16(v);
            float ex = __expf(v - mx);
            float lse = mx + logf(fmaxf(warp_sum16(ex), 1e-30f));
            s_lpe[d - 1][c][col] = v - lse;
        }
        __syncwarp();
    }

    if (lane == 0) {
        if (use_chain) {
            par[0] = -1; dep[0] = 0; am[0] = 1u;
            toks[0] = draft_tokens[0];
            for (int s = 1; s < 8; ++s) {
                par[s]  = s - 1;
                dep[s]  = s;
                am[s]   = am[s - 1] | (1u << s);
                toks[s] = draft_tokens[s];
            }
            st->active = 0;
        } else {
            toks[0] = anchor_ptr[0];
            par[0] = -1; dep[0] = 0; am[0] = 1u;

            int f_sz = 0;
            for (int c = 0; c < 16; ++c) {
                f_lp[f_sz]   = s_lp0[c];
                f_par[f_sz]  = 0;
                f_dep[f_sz]  = 1;
                f_cidx[f_sz] = c;
                f_tok[f_sz]  = s_cids[0][c];
                f_used[f_sz] = 0;
                ++f_sz;
            }

            int n_nodes = 1;
            while (n_nodes < 8) {
                int   best_i  = -1;
                float best_lp = -1e38f;
                for (int i = 0; i < f_sz; ++i) {
                    if (!f_used[i] && f_lp[i] > best_lp) {
                        best_lp = f_lp[i];
                        best_i  = i;
                    }
                }
                if (best_i < 0) break;
                f_used[best_i] = 1;

                int     p_idx = f_par[best_i];
                int32_t tok   = f_tok[best_i];
                bool dup = false;
                for (int u = 1; u < n_nodes; ++u) {
                    if (par[u] == p_idx && toks[u] == tok) { dup = true; break; }
                }
                if (dup) continue;

                int u_idx = n_nodes++;
                int depth = f_dep[best_i];
                int c_idx = f_cidx[best_i];
                par[u_idx]  = p_idx;
                dep[u_idx]  = depth;
                am[u_idx]   = am[p_idx] | (1u << u_idx);
                toks[u_idx] = tok;

                if (depth < 7 && n_nodes < 8) {
                    for (int nc = 0; nc < 16; ++nc) {
                        f_lp[f_sz]   = best_lp + s_lpe[depth - 1][c_idx][nc];
                        f_par[f_sz]  = u_idx;
                        f_dep[f_sz]  = depth + 1;
                        f_cidx[f_sz] = nc;
                        f_tok[f_sz]  = s_cids[depth][nc];
                        f_used[f_sz] = 0;
                        ++f_sz;
                    }
                }
            }
            while (n_nodes < 8) {
                int u_idx = n_nodes++;
                par[u_idx]  = u_idx - 1;
                dep[u_idx]  = dep[u_idx - 1] + 1;
                am[u_idx]   = am[u_idx - 1] | (1u << u_idx);
                toks[u_idx] = toks[0];
            }

            bool is_pure_chain = true;
            for (int s = 1; s < 8; ++s) {
                if (par[s] != s - 1) { is_pure_chain = false; break; }
            }
            for (int s = 0; s < 8; ++s) {
                draft_tokens[s] = toks[s];
            }
            st->active = is_pure_chain ? 0 : 1;
        }

        for (int s = 0; s < 8; ++s) {
            st->parent[s]   = par[s];
            st->depth[s]    = dep[s];
            st->anc_mask[s] = am[s];
            st->win_path[s] = s;
        }
        st->win_leaf = 0;
    }
}

// 3. 1-Thread Exact Greedy Tree / Chain Walk Verify
__global__ void tree_verify_greedy_from_top1_k(
    const int32_t* __restrict__ top1_ids,       // [8]
    const int32_t* __restrict__ draft_tokens,   // [8]
    TreeVerifyState* __restrict__ st,
    int32_t* __restrict__ accept_lens,          // [1]
    int32_t* __restrict__ accepted_tokens_b8,   // [8]
    GpuAcceptOutput* __restrict__ out           // [1]
) {
    if (threadIdx.x != 0) return;
    int cur = 0;
    int L   = 0;
    const bool is_tree = (st != nullptr && st->active != 0);

    if (st) st->win_path[0] = 0;
    for (int step = 0; step < 8; ++step) {
        int32_t pred = top1_ids[cur];
        out[0].accepted_tokens[step]   = pred;
        out[0].accepted_logprobs[step] = 0.0f;
        accepted_tokens_b8[step]       = pred;
        L = step + 1;
        if (step == 7) break;

        int nxt = -1;
        if (!is_tree) {
            if (draft_tokens[step + 1] == pred) nxt = step + 1;
        } else {
            for (int u = cur + 1; u < 8; ++u) {
                if (st->parent[u] == cur && draft_tokens[u] == pred) {
                    nxt = u;
                    break;
                }
            }
        }
        if (nxt < 0) break;
        cur = nxt;
        if (st) st->win_path[L] = cur;
    }

    if (st) st->win_leaf = cur;
    out[0].num_accepted = L;
    accept_lens[0]      = L;
}

// 4. Compact all 30 GDN layers' ReplaySSM v8 rings along win_path[1..L-1]
__global__ void tree_compact_replayssm_k(
    const TreeVerifyState* __restrict__ st,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ accept_lens,
    const int32_t* __restrict__ write_pos,
    const int32_t* __restrict__ cache_base,
    __nv_bfloat16* __restrict__ d_cache, // [30, max_slots, 32, 32, 128]
    __nv_bfloat16* __restrict__ k_cache, // [30, max_slots, 16, 32, 128]
    float*         __restrict__ g_cache, // [30, max_slots, 32, 32]
    int max_slots
) {
    if (!st || st->active == 0) return;
    const int L = accept_lens[0];
    if (L <= 1) return;

    const int lay = blockIdx.x; // 0..29
    const int hv  = blockIdx.y; // 0..31
    const int d   = threadIdx.x; // 0..127
    const int rslot = req_slots[0];
    const int wp  = write_pos[rslot];
    const int cb  = cache_base[rslot];
    constexpr int MAX_L = 32;
    constexpr int L_MASK = 31;

    const int64_t d_base = (static_cast<int64_t>(lay) * max_slots + rslot) * (32LL * MAX_L * 128);
    const int64_t g_base = (static_cast<int64_t>(lay) * max_slots + rslot) * (32LL * MAX_L);
    const int64_t k_base = (static_cast<int64_t>(lay) * max_slots + rslot) * (16LL * MAX_L * 128);

    // Strictly hazard-free in-place compaction since win_path[k] >= k!
    for (int k = 1; k < L; ++k) {
        int src_s = st->win_path[k];
        if (src_s == k) continue;
        if (wp + k >= MAX_L || wp + src_s >= MAX_L) continue;
        int dst_p = (cb + wp + k) & L_MASK;
        int src_p = (cb + wp + src_s) & L_MASK;

        d_cache[d_base + (static_cast<int64_t>(hv) * MAX_L + dst_p) * 128 + d] =
            d_cache[d_base + (static_cast<int64_t>(hv) * MAX_L + src_p) * 128 + d];
        if (d == 0) {
            g_cache[g_base + static_cast<int64_t>(hv) * MAX_L + dst_p] =
                g_cache[g_base + static_cast<int64_t>(hv) * MAX_L + src_p];
        }
        if (hv < 16) {
            k_cache[k_base + (static_cast<int64_t>(hv) * MAX_L + dst_p) * 128 + d] =
                k_cache[k_base + (static_cast<int64_t>(hv) * MAX_L + src_p) * 128 + d];
        }
    }
}

// 5. Compact all 10 QSA layers' KV cache + replay & compress winning indexer keys
template <bool IS_BF16_KV>
__global__ void tree_compact_qsa_kv_and_compress_k(
    const TreeVerifyState* __restrict__ st,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    const int32_t* __restrict__ accept_lens,
    const int32_t* __restrict__ kv_page_table,
    int max_pages_per_req,
    int max_slots,
    int max_mamba_slots,
    int max_kv_tokens,
    int max_kv_pages,
    __nv_bfloat16* __restrict__ kv_k_bf16, __nv_bfloat16* __restrict__ kv_v_bf16,
    uint8_t* __restrict__ kv_k_fp4, uint8_t* __restrict__ kv_k_sf,
    uint8_t* __restrict__ kv_v_fp4, uint8_t* __restrict__ kv_v_sf,
    __nv_bfloat16* __restrict__ idx_pending_k_all,
    const __nv_bfloat16* __restrict__ spec_idx_pend_inter,
    __nv_bfloat16* __restrict__ idx_comp_k_all,
    uint8_t* __restrict__ idx_comp_k_fp8_all,
    float*   __restrict__ idx_comp_k_s_all,
    const __nv_bfloat16* const* __restrict__ idx_k_norm_ptrs,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    float eps
) {
    if (!st || st->active == 0) return;
    const int qi   = blockIdx.x; // 0..9
    const int d    = threadIdx.x; // 0..127
    const int lane = d & 31;
    const int wid  = d >> 5;
    const int rslot = req_slots[0];
    const int mslot = mamba_slots[0];
    const int past  = past_lens[0];
    const int L     = accept_lens[0];
    if (L <= 0) return;

    const int32_t* pt_row = kv_page_table
        ? (kv_page_table + static_cast<int64_t>(rslot) * max_pages_per_req)
        : nullptr;

    // Step 1: Compact QSA KV cache along win_path[1..L-1] (hazard-free since win_path[k] >= k!)
    // Skipped in tiered KV mode (kv_k_bf16 / kv_k_fp4 == nullptr) where qwen4_tiered_commit_verify handles KV!
    const bool has_kv_ptrs = IS_BF16_KV ? (kv_k_bf16 != nullptr && kv_v_bf16 != nullptr)
                                        : (kv_k_fp4 != nullptr && kv_v_fp4 != nullptr);
    if (L > 1 && has_kv_ptrs) {
        for (int k = 1; k < L; ++k) {
            int src_s = st->win_path[k];
            if (src_s == k) continue;
            int dst_ptok = tv_pos_to_phys(pt_row, past + k);
            int src_ptok = tv_pos_to_phys(pt_row, past + src_s);
            if constexpr (IS_BF16_KV) {
                uint4* kl = reinterpret_cast<uint4*>(kv_k_bf16 + static_cast<int64_t>(qi) * max_kv_tokens * 512);
                uint4* vl = reinterpret_cast<uint4*>(kv_v_bf16 + static_cast<int64_t>(qi) * max_kv_tokens * 512);
                // 512 BF16 = 64 x uint4 -> lanes 0..63 copy K, lanes 64..127 copy V in 1 coalesced 128-bit op!
                if (d < 64) {
                    kl[static_cast<int64_t>(dst_ptok) * 64 + d] = kl[static_cast<int64_t>(src_ptok) * 64 + d];
                } else {
                    int vi = d - 64;
                    vl[static_cast<int64_t>(dst_ptok) * 64 + vi] = vl[static_cast<int64_t>(src_ptok) * 64 + vi];
                }
            } else {
                uint4* kql = reinterpret_cast<uint4*>(kv_k_fp4 + static_cast<int64_t>(qi) * max_kv_tokens * 256);
                uint4* vql = reinterpret_cast<uint4*>(kv_v_fp4 + static_cast<int64_t>(qi) * max_kv_tokens * 256);
                uint4* ksl = reinterpret_cast<uint4*>(kv_k_sf  + static_cast<int64_t>(qi) * max_kv_tokens * 32);
                uint4* vsl = reinterpret_cast<uint4*>(kv_v_sf  + static_cast<int64_t>(qi) * max_kv_tokens * 32);
                // 256B = 16 x uint4, 32B = 2 x uint4 -> 128-bit coalesced copy!
                if (d < 16) {
                    kql[static_cast<int64_t>(dst_ptok) * 16 + d] = kql[static_cast<int64_t>(src_ptok) * 16 + d];
                } else if (d < 32) {
                    int vi = d - 16;
                    vql[static_cast<int64_t>(dst_ptok) * 16 + vi] = vql[static_cast<int64_t>(src_ptok) * 16 + vi];
                } else if (d < 34) {
                    int si = d - 32;
                    ksl[static_cast<int64_t>(dst_ptok) * 2 + si] = ksl[static_cast<int64_t>(src_ptok) * 2 + si];
                } else if (d < 36) {
                    int si = d - 34;
                    vsl[static_cast<int64_t>(dst_ptok) * 2 + si] = vsl[static_cast<int64_t>(src_ptok) * 2 + si];
                }
            }
        }
    }

    // Step 2: Replay winning path raw indexer K (stored in slot 0 of spec_idx_pend_inter) -> update pending_k + compress completed blocks!
    __nv_bfloat16* pend = idx_pending_k_all + (static_cast<int64_t>(qi) * max_mamba_slots + mslot) * 512;
    const __nv_bfloat16* raw_inter = spec_idx_pend_inter + (static_cast<int64_t>(qi) * max_slots + rslot) * 8 * 512;
    __nv_bfloat16* comp_k     = idx_comp_k_all     ? (idx_comp_k_all     + static_cast<int64_t>(qi) * max_kv_pages * 128) : nullptr;
    uint8_t*       comp_k_fp8 = idx_comp_k_fp8_all ? (idx_comp_k_fp8_all + static_cast<int64_t>(qi) * max_kv_pages * 128) : nullptr;
    float*         comp_k_s   = idx_comp_k_s_all   ? (idx_comp_k_s_all   + static_cast<int64_t>(qi) * max_kv_pages)       : nullptr;
    const __nv_bfloat16* k_norm_w = idx_k_norm_ptrs[qi];

    __shared__ float sk[128];
    __shared__ float sw[4];

    __nv_bfloat16 p0 = pend[0 * 128 + d];
    __nv_bfloat16 p1 = pend[1 * 128 + d];
    __nv_bfloat16 p2 = pend[2 * 128 + d];
    __nv_bfloat16 p3 = pend[3 * 128 + d];

    for (int k = 0; k < L; ++k) {
        int node = st->win_path[k];
        int pos  = past + k;
        int slot = pos & 3;
        __nv_bfloat16 cur = raw_inter[static_cast<int64_t>(node) * 512 + d];
        if      (slot == 0) p0 = cur;
        else if (slot == 1) p1 = cur;
        else if (slot == 2) p2 = cur;
        else                p3 = cur;

        if (slot == 3) {
            float avg = 0.25f * (__bfloat162float(p0) + __bfloat162float(p1) + __bfloat162float(p2) + __bfloat162float(p3));
            float sq  = warp_sum32(avg * avg);
            if (lane == 0) sw[wid] = sq;
            __syncthreads();
            float inv = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) * (1.0f / 128.0f) + eps);
            sk[d] = avg * inv * (__bfloat162float(k_norm_w[d]) + 1.0f);
            __syncthreads();
            int block_pos = pos - 3;
            float ov = sk[d];
            if (d < 32) {
                float s, c;
                sincosf(static_cast<float>(block_pos) * __ldg(rope_cos + d), &s, &c);
                ov = sk[d] * c - sk[d + 32] * s;
            } else if (d < 64) {
                int j = d - 32;
                float s, c;
                sincosf(static_cast<float>(block_pos) * __ldg(rope_cos + j), &s, &c);
                ov = sk[j] * s + sk[d] * c;
            }
            int phys_blk = tv_page_to_phys(pt_row, pos >> 2);
            if (comp_k) {
                comp_k[static_cast<int64_t>(phys_blk) * 128 + d] = __float2bfloat16_rn(ov);
            }
            if (comp_k_fp8 && comp_k_s) {
                float amax = fabsf(ov);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                if (lane == 0) sw[wid] = amax;
                __syncthreads();
                float bmax = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
                float k_sc = (bmax > 0.0f) ? fmaxf(bmax * (1.0f / 448.0f), 1e-12f) : 0.0f;
                float inv_sc = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
                __nv_fp8_e4m3 qv(ov * inv_sc);
                comp_k_fp8[static_cast<int64_t>(phys_blk) * 128 + d] = *reinterpret_cast<const uint8_t*>(&qv);
                if (d == 0) comp_k_s[phys_blk] = k_sc;
            }
            __syncthreads();
        }
    }
    pend[0 * 128 + d] = p0;
    pend[1 * 128 + d] = p1;
    pend[2 * 128 + d] = p2;
    pend[3 * 128 + d] = p3;
}

// 6. Compact DFlash2 target aux hidden rows [8, 10240] along win_path[1..L-1]
__global__ void tree_compact_dflash_aux_k(
    const TreeVerifyState* __restrict__ st,
    const int32_t* __restrict__ accept_lens,
    __nv_bfloat16* __restrict__ dflash_aux // [8, 10240]
) {
    if (!st || st->active == 0) return;
    const int L = accept_lens[0];
    if (L <= 1) return;

    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x; // 10240 / 8 = 1280 uint4s
    if (vec_idx >= 1280) return;

    uint4* aux4 = reinterpret_cast<uint4*>(dflash_aux);
    for (int k = 1; k < L; ++k) {
        int src_s = st->win_path[k];
        if (src_s == k) continue;
        aux4[static_cast<int64_t>(k) * 1280 + vec_idx] = aux4[static_cast<int64_t>(src_s) * 1280 + vec_idx];
    }
}

} // namespace

void tree_reset_inactive_sm89(TreeVerifyState* state, cudaStream_t stream) {
    if (!state) return;
    tree_reset_inactive_k<<<1, 32, 0, stream>>>(state);
}

void tree_select_w8_sm89(
    const int32_t* d_anchor_id,
    const int32_t* d_cand_ids,
    const float*   d_sel_scores,
    const uint64_t* d_suffix_best_key,
    int32_t*       d_draft_tokens_8,
    TreeVerifyState* state,
    float beta,
    int suffix_min_match,
    cudaStream_t stream
) {
    if (!state) return;
    tree_select_w8_k<<<1, 32, 0, stream>>>(
        d_anchor_id, d_cand_ids, d_sel_scores, d_suffix_best_key,
        d_draft_tokens_8, state, beta, suffix_min_match
    );
}

void tree_verify_greedy_from_top1_sm89(
    const int32_t* d_top1_ids,
    const int32_t* d_draft_tokens_8,
    TreeVerifyState* state,
    int32_t* d_accept_lens,
    int32_t* d_accepted_tokens_b8,
    GpuAcceptOutput* d_out,
    cudaStream_t stream
) {
    tree_verify_greedy_from_top1_k<<<1, 32, 0, stream>>>(
        d_top1_ids, d_draft_tokens_8, state, d_accept_lens, d_accepted_tokens_b8, d_out
    );
}

void tree_compact_replayssm_sm89(
    const TreeVerifyState* state,
    const int32_t* d_req_slots,
    const int32_t* d_accept_lens,
    GdnWorkspace& gdn_ws,
    cudaStream_t stream
) {
    if (!state || gdn_ws.ssm_fp32) return;
    dim3 grid(30, 32);
    tree_compact_replayssm_k<<<grid, 128, 0, stream>>>(
        state, d_req_slots, d_accept_lens,
        gdn_ws.write_pos, gdn_ws.cache_base,
        gdn_ws.d_cache, gdn_ws.k_cache, gdn_ws.g_cache,
        gdn_ws.max_slots
    );
}

void tree_compact_qsa_kv_and_compress_sm89(
    const TreeVerifyState* state,
    const int32_t* d_req_slots,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_accept_lens,
    const int32_t* kv_page_table,
    int max_pages_per_req,
    int max_slots,
    int max_mamba_slots,
    int max_kv_tokens,
    int max_kv_pages,
    bool is_bf16_kv,
    __nv_bfloat16* kv_k_bf16, __nv_bfloat16* kv_v_bf16,
    uint8_t* kv_k_fp4, uint8_t* kv_k_sf, uint8_t* kv_v_fp4, uint8_t* kv_v_sf,
    __nv_bfloat16* idx_pending_k_all,
    const __nv_bfloat16* spec_idx_pend_inter,
    __nv_bfloat16* idx_comp_k_all,
    uint8_t* idx_comp_k_fp8_all,
    float*   idx_comp_k_s_all,
    const __nv_bfloat16* const* d_idx_k_norm_ptrs,
    const float* rope_cos,
    const float* rope_sin,
    float eps,
    cudaStream_t stream
) {
    if (!state) return;
    if (is_bf16_kv) {
        tree_compact_qsa_kv_and_compress_k<true><<<10, 128, 0, stream>>>(
            state, d_req_slots, d_mamba_slots, d_past_lens, d_accept_lens,
            kv_page_table, max_pages_per_req, max_slots, max_mamba_slots, max_kv_tokens, max_kv_pages,
            kv_k_bf16, kv_v_bf16, nullptr, nullptr, nullptr, nullptr,
            idx_pending_k_all, spec_idx_pend_inter, idx_comp_k_all, idx_comp_k_fp8_all, idx_comp_k_s_all,
            d_idx_k_norm_ptrs, rope_cos, rope_sin, eps
        );
    } else {
        tree_compact_qsa_kv_and_compress_k<false><<<10, 128, 0, stream>>>(
            state, d_req_slots, d_mamba_slots, d_past_lens, d_accept_lens,
            kv_page_table, max_pages_per_req, max_slots, max_mamba_slots, max_kv_tokens, max_kv_pages,
            nullptr, nullptr, kv_k_fp4, kv_k_sf, kv_v_fp4, kv_v_sf,
            idx_pending_k_all, spec_idx_pend_inter, idx_comp_k_all, idx_comp_k_fp8_all, idx_comp_k_s_all,
            d_idx_k_norm_ptrs, rope_cos, rope_sin, eps
        );
    }
}

void tree_compact_dflash_aux_sm89(
    const TreeVerifyState* state,
    const int32_t* d_accept_lens,
    __nv_bfloat16* dflash_aux,
    cudaStream_t stream
) {
    if (!state || !dflash_aux) return;
    tree_compact_dflash_aux_k<<<10, 128, 0, stream>>>(state, d_accept_lens, dflash_aux);
}

} // namespace magnon::sm89
