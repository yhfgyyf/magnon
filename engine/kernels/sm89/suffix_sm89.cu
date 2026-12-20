// Magnon SM89 GPU Suffix Mode 1A Engine — Pure CUDA, Zero Spill, Zero PyTorch

#include "magnon/kernels/suffix_sm89.hpp"

#include <algorithm>
#include <cstdint>

namespace magnon::sm89 {
namespace {

static constexpr int HIST_SIZE = SuffixWorkspace::HIST_SIZE;
static constexpr int HIST_MASK = HIST_SIZE - 1;
static constexpr int MAX_TAIL  = 64;
static constexpr int VOCAB_LIM = 248320;

__global__ void suffix_append_prefill_k(
    int32_t* __restrict__ hist_buf,
    int32_t slot,
    int64_t start_pos,
    const int32_t* __restrict__ tokens,
    int32_t n_tokens
) {
    int32_t* row = hist_buf + static_cast<int64_t>(slot) * HIST_SIZE;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < n_tokens; i += stride) {
        int32_t tok = tokens[i];
        row[(start_pos + i) & HIST_MASK] = (tok >= 0 && tok < VOCAB_LIM) ? tok : -1;
    }
}

__global__ void suffix_append_prefill_batch_k(
    int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    const int32_t* __restrict__ tokens_bw,
    int32_t B,
    int32_t W
) {
    int b = blockIdx.x;
    int t = threadIdx.x;
    if (b >= B || t >= W) return;
    int32_t slot = mamba_slots[b];
    int64_t pos  = static_cast<int64_t>(past_lens[b]) + t;
    int32_t tok  = tokens_bw[b * W + t];
    hist_buf[static_cast<int64_t>(slot) * HIST_SIZE + (pos & HIST_MASK)] =
        (tok >= 0 && tok < VOCAB_LIM) ? tok : -1;
}

__global__ void suffix_append_prefill_ragged_k(
    int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ past_lens,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ tokens,
    int32_t B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int32_t slot = mamba_slots[b];
    int64_t past = static_cast<int64_t>(past_lens[b]);
    int32_t base = cu_seqlens[b];
    int32_t len  = cu_seqlens[b + 1] - base;
    int32_t* row = hist_buf + static_cast<int64_t>(slot) * HIST_SIZE;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        int32_t tok = tokens[base + t];
        row[(past + t) & HIST_MASK] = (tok >= 0 && tok < VOCAB_LIM) ? tok : -1;
    }
}

__global__ void suffix_prep_k(
    int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ anchor_ids,
    int32_t* __restrict__ draft_tokens_b8,
    uint64_t* __restrict__ best_keys,
    int32_t* __restrict__ all_skip_flag,
    int32_t B,
    const int32_t* __restrict__ active_b
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b == 0 && all_skip_flag != nullptr) {
        *all_skip_flag = 1;
    }
    int lim = active_b ? (*active_b) : B;
    if (b >= B) return;
    best_keys[b] = 0ULL;
    if (b >= lim) {
        if (draft_tokens_b8 != nullptr) draft_tokens_b8[b * 8 + 0] = 0;
        return;
    }
    int32_t slot = mamba_slots[b];
    int64_t pos0 = static_cast<int64_t>(seq_lens[b]);
    int32_t anc  = anchor_ids[b];
    hist_buf[static_cast<int64_t>(slot) * HIST_SIZE + (pos0 & HIST_MASK)] = anc;
    if (draft_tokens_b8 != nullptr) {
        draft_tokens_b8[b * 8 + 0] = anc;
    }
}

__global__ void suffix_scan_k(
    const int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ seq_lens,
    uint64_t* __restrict__ best_keys,
    int32_t B,
    int32_t min_match,
    int32_t max_match,
    const int32_t* __restrict__ active_b
) {
    int b = blockIdx.x;
    int lim = active_b ? (*active_b) : B;
    if (b >= lim) return;
    int32_t slot = mamba_slots[b];
    int64_t pos0 = static_cast<int64_t>(seq_lens[b]);
    int64_t L = pos0 + 1;
    if (L <= min_match) return;

    const int32_t* row = hist_buf + static_cast<int64_t>(slot) * HIST_SIZE;
    int64_t win_lo = (L > HIST_SIZE) ? (L - HIST_SIZE) : 0;
    int32_t tail_len = static_cast<int32_t>(min(static_cast<int64_t>(max_match), L - win_lo));

    __shared__ int32_t s_tail[MAX_TAIL];
    if (threadIdx.x < tail_len) {
        s_tail[threadIdx.x] = row[(pos0 - threadIdx.x) & HIST_MASK];
    }
    __syncthreads();

    int32_t t0 = s_tail[0];
    int32_t t1 = (tail_len > 1) ? s_tail[1] : -1;
    int32_t t2 = (tail_len > 2) ? s_tail[2] : -1;

    int64_t p_lo = win_lo + min_match - 1;
    int64_t p_hi = pos0 - 1;
    int64_t total_p = p_hi - p_lo + 1;
    if (total_p <= 0) return;

    int64_t tid = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.y) * blockDim.x;

    uint64_t local_best = 0ULL;
    for (int64_t off = tid; off < total_p; off += stride) {
        int64_t p = p_lo + off;
        if (row[p & HIST_MASK] == t0 &&
            row[(p - 1) & HIST_MASK] == t1 &&
            row[(p - 2) & HIST_MASK] == t2) {
            int32_t max_m = static_cast<int32_t>(min(static_cast<int64_t>(tail_len), p - win_lo + 1));
            int32_t mlen = 3;
            while (mlen < max_m && row[(p - mlen) & HIST_MASK] == s_tail[mlen]) {
                ++mlen;
            }
            if (mlen >= min_match) {
                uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(mlen)) << 32) |
                               static_cast<uint64_t>(static_cast<uint32_t>(p));
                if (key > local_best) local_best = key;
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        uint64_t other = __shfl_down_sync(0xffffffffu, local_best, offset);
        if (other > local_best) local_best = other;
    }

    __shared__ uint64_t s_warp[8];
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    if (lane_id == 0) s_warp[warp_id] = local_best;
    __syncthreads();

    if (warp_id == 0) {
        uint64_t val = (lane_id < (blockDim.x >> 5)) ? s_warp[lane_id] : 0ULL;
        for (int offset = 4; offset > 0; offset >>= 1) {
            uint64_t other = __shfl_down_sync(0xffffffffu, val, offset);
            if (other > val) val = other;
        }
        if (lane_id == 0 && val > 0ULL) {
            atomicMax(reinterpret_cast<unsigned long long*>(&best_keys[b]),
                      static_cast<unsigned long long>(val));
        }
    }
}

__global__ void suffix_apply_k(
    const int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ seq_lens,
    const uint64_t* __restrict__ best_keys,
    int32_t* __restrict__ draft_tokens_b8,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ q_rows,
    int64_t* __restrict__ stats,
    int32_t* __restrict__ all_skip_flag,
    int32_t B,
    int32_t min_match,
    int32_t skip_min_match,
    bool apply_override,
    const int32_t* __restrict__ active_b
) {
    int b = blockIdx.x;
    int lim = active_b ? (*active_b) : B;
    if (b >= lim) return;
    int tid = threadIdx.x;
    constexpr int32_t gamma = 7;

    uint64_t key = best_keys[b];
    int32_t mlen = static_cast<int32_t>(key >> 32);
    int64_t p = static_cast<int64_t>(static_cast<uint32_t>(key & 0xFFFFFFFFULL));
    int64_t pos0 = static_cast<int64_t>(seq_lens[b]);

    int32_t k_fill = 0;
    int64_t period = 1;
    if (mlen >= min_match && p < pos0) {
        period = pos0 - p;
        k_fill = (mlen >= period) ? gamma : static_cast<int32_t>(min(static_cast<int64_t>(gamma), period));
    }

    if (tid == 0) {
        if (all_skip_flag != nullptr) {
            if (!(mlen >= skip_min_match && k_fill == gamma)) {
                atomicAnd(all_skip_flag, 0);
            }
        }
        if (stats != nullptr && apply_override) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[0]), 1ULL);
            if (k_fill > 0) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&stats[1]), 1ULL);
                if (k_fill == gamma) atomicAdd(reinterpret_cast<unsigned long long*>(&stats[2]), 1ULL);
                atomicAdd(reinterpret_cast<unsigned long long*>(&stats[3]), static_cast<unsigned long long>(k_fill));
            }
        }
    }

    if (!apply_override || k_fill <= 0) return;

    int32_t slot = mamba_slots[b];
    const int32_t* row = hist_buf + static_cast<int64_t>(slot) * HIST_SIZE;
    if (tid < k_fill) {
        int32_t tok = row[(p + 1 + (tid % period)) & HIST_MASK];
        if (tok < 0 || tok >= VOCAB_LIM) return;
        draft_tokens_b8[b * 8 + 1 + tid] = tok;
        if (cand_ids != nullptr && q_rows != nullptr) {
            int64_t base = (static_cast<int64_t>(b) * 7 + tid) * 16;
            cand_ids[base + 0] = tok;
            q_rows[base + 0] = 1.0f;
            for (int k = 1; k < 16; ++k) q_rows[base + k] = 0.0f;
        }
    }
}

__global__ void suffix_commit_decode_k(
    int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ mamba_slots,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ accepted_tokens_b8,
    const int32_t* __restrict__ accept_lens,
    int32_t B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int32_t slot = mamba_slots[b];
    int64_t pos0 = static_cast<int64_t>(seq_lens[b]);
    int32_t clen = accept_lens[b];
    int32_t* row = hist_buf + static_cast<int64_t>(slot) * HIST_SIZE;
    if (tid < clen) {
        int32_t tok = accepted_tokens_b8[b * 8 + tid];
        row[(pos0 + 1 + tid) & HIST_MASK] = (tok >= 0 && tok < VOCAB_LIM) ? tok : -1;
    }
}

__global__ void set_cond_if_zero_k(
    const int32_t* __restrict__ flag,
    cudaGraphConditionalHandle handle
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        cudaGraphSetConditional(handle, (*flag == 0) ? 1u : 0u);
    }
}

} // namespace

void suffix_append_prefill_sm89(
    SuffixWorkspace& ws,
    int32_t mamba_slot,
    int64_t start_pos,
    const int32_t* d_tokens,
    int32_t n_tokens,
    cudaStream_t stream
) {
    if (!ws.hist_buf || n_tokens <= 0 || mamba_slot < 0 || mamba_slot >= ws.max_mamba_slots) return;
    int blocks = std::min((n_tokens + 255) / 256, 64);
    suffix_append_prefill_k<<<blocks, 256, 0, stream>>>(
        ws.hist_buf, mamba_slot, start_pos, d_tokens, n_tokens
    );
}

void suffix_append_prefill_batch_sm89(
    SuffixWorkspace& ws,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_tokens_bw,
    int32_t B,
    int32_t W,
    cudaStream_t stream
) {
    if (!ws.hist_buf || B <= 0 || W <= 0) return;
    suffix_append_prefill_batch_k<<<B, 32, 0, stream>>>(
        ws.hist_buf, d_mamba_slots, d_past_lens, d_tokens_bw, B, W
    );
}

void suffix_append_prefill_ragged_sm89(
    SuffixWorkspace& ws,
    const int32_t* d_mamba_slots,
    const int32_t* d_past_lens,
    const int32_t* d_cu_seqlens,
    const int32_t* d_tokens,
    int32_t B,
    cudaStream_t stream
) {
    if (!ws.hist_buf || B <= 0) return;
    suffix_append_prefill_ragged_k<<<B, 128, 0, stream>>>(
        ws.hist_buf, d_mamba_slots, d_past_lens, d_cu_seqlens, d_tokens, B
    );
}

void suffix_clone_slot_sm89(
    SuffixWorkspace& ws,
    int32_t src_slot,
    int32_t dst_slot,
    cudaStream_t stream
) {
    if (!ws.hist_buf || src_slot == dst_slot) return;
    if (src_slot < 0 || src_slot >= ws.max_mamba_slots || dst_slot < 0 || dst_slot >= ws.max_mamba_slots) return;
    cudaMemcpyAsync(
        ws.hist_buf + static_cast<int64_t>(dst_slot) * HIST_SIZE,
        ws.hist_buf + static_cast<int64_t>(src_slot) * HIST_SIZE,
        static_cast<size_t>(HIST_SIZE) * sizeof(int32_t),
        cudaMemcpyDeviceToDevice, stream
    );
}

void suffix_search_apply_sm89(
    SuffixWorkspace& ws,
    const int32_t* d_mamba_slots,
    const int32_t* d_seq_lens,
    const int32_t* d_anchor_ids,
    int32_t* d_draft_tokens_b8,
    int32_t* d_cand_ids_opt,
    float*   d_q_rows_opt,
    int32_t B,
    int32_t min_match,
    int32_t max_match,
    int32_t skip_min_match,
    bool apply_override,
    cudaStream_t stream,
    const int32_t* d_active_b
) {
    if (!ws.hist_buf || B <= 0) return;
    int prep_blocks = (B + 31) / 32;
    suffix_prep_k<<<prep_blocks, 32, 0, stream>>>(
        ws.hist_buf, d_mamba_slots, d_seq_lens, d_anchor_ids,
        d_draft_tokens_b8, ws.best_keys, ws.all_skip_flag, B, d_active_b
    );
    int scan_y = (B <= 2) ? 32 : ((B <= 8) ? 16 : 8);
    dim3 scan_grid(B, scan_y);
    suffix_scan_k<<<scan_grid, 256, 0, stream>>>(
        ws.hist_buf, d_mamba_slots, d_seq_lens, ws.best_keys, B, min_match, max_match, d_active_b
    );
    suffix_apply_k<<<B, 32, 0, stream>>>(
        ws.hist_buf, d_mamba_slots, d_seq_lens, ws.best_keys,
        d_draft_tokens_b8, d_cand_ids_opt, d_q_rows_opt,
        ws.stats, ws.all_skip_flag, B, min_match, skip_min_match, apply_override, d_active_b
    );
}

void suffix_commit_decode_sm89(
    SuffixWorkspace& ws,
    const int32_t* d_mamba_slots,
    const int32_t* d_seq_lens,
    const int32_t* d_accepted_tokens_b8,
    const int32_t* d_accept_lens,
    int32_t B,
    cudaStream_t stream
) {
    if (!ws.hist_buf || B <= 0) return;
    suffix_commit_decode_k<<<B, 32, 0, stream>>>(
        ws.hist_buf, d_mamba_slots, d_seq_lens, d_accepted_tokens_b8, d_accept_lens, B
    );
}

void launch_set_cond_if_zero_sm89(
    const int32_t* d_flag,
    cudaGraphConditionalHandle handle,
    cudaStream_t stream
) {
    set_cond_if_zero_k<<<1, 1, 0, stream>>>(d_flag, handle);
}

} // namespace magnon::sm89
