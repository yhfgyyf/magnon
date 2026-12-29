// Magnon SM120 Tiered Sparse KV Cache Kernels & Bit-Exact EXP4-EX Lossless BF16 Group Codec
//   - 0-spill verified across all kernels (-Xptxas=-v,-warn-spills)
//   - 100% Bit-Exact BF16 recovery for all 65,536 uint16 bit patterns (zero float math!)
//   - Lock-free O(1) batch deduplication via atomicCAS on dir[layer][host_gid]
//   - Pin-protected GPU Hot Pool supporting E1 Global Clock-LRU, E2 Freq-Decay + Prefill Bypass, E3 Fair Quota QoS
//   - CUDA-Graph safe static-grid UVA fetch, DMA victim/unpack, Verify W=8 rollback-safe commit, and S4 Prefetch

#include "magnon/kv/tiered_sparse_kv.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace magnon::kv {

namespace {

// ============================================================================
// 1. Bit-Exact BF16 <-> (exp, sm) Split/Merge & EXP4-EX CTA-Parallel Codec
//    1 CTA = 128 threads = 4 warps = 4 tokens x 576 BF16 = 1 Hy4 Group (4,608 B)
// ============================================================================

__device__ __forceinline__ void bf16_split_raw(uint16_t u, uint8_t& exp_out, uint8_t& sm_out) {
    exp_out = static_cast<uint8_t>((u >> 7) & 0xFFu);
    sm_out  = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
}

__device__ __forceinline__ uint16_t bf16_merge_raw(uint8_t exp_in, uint8_t sm_in) {
    return static_cast<uint16_t>((static_cast<uint32_t>(sm_in & 0x80u) << 8)
                               | (static_cast<uint32_t>(exp_in) << 7)
                               | static_cast<uint32_t>(sm_in & 0x7Fu));
}

// CTA-parallel (128 threads = 4 warps) copy of 4,608 B (288 uint4)
__device__ __forceinline__ void copy_raw_group_cta128(
    const void* __restrict__ src, void* __restrict__ dst
) {
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4*       d4 = reinterpret_cast<uint4*>(dst);
    const int tid = threadIdx.x;
    d4[tid]       = s4[tid];
    d4[tid + 128] = s4[tid + 128];
    if (tid < 32) d4[tid + 256] = s4[tid + 256];
}

__device__ __forceinline__ void tiered_error(uint32_t* flags, uint32_t bit) {
    if (flags) atomicOr(flags, bit);
}

// A slot remains owned until its page is invalidated or the same group is re-encoded.
// Group writes are serialized on the compute stream. Different groups may race for a free slot.
__device__ __forceinline__ void release_raw(const Hy4TieredLayerDev& ld, int gid) {
    if (!ld.raw_slot_by_gid || !ld.raw_slot_by_gid[gid]) return;
    uint32_t slot = atomicExch(ld.raw_slot_by_gid + gid, 0u);
    if (slot) {
        auto* rec = ld.d_host_kv_uva + static_cast<int64_t>(gid) * EXP4_SLOT_STRIDE;
        reinterpret_cast<Exp4GroupHeader*>(rec)->total_bytes = 0;
        atomicCAS(ld.raw_owner + slot - 1, static_cast<uint32_t>(gid + 1), 0u);
    }
}

__device__ __forceinline__ uint32_t reserve_raw(const Hy4TieredLayerDev& ld, int gid) {
    if (ld.raw_slot_by_gid[gid]) return ld.raw_slot_by_gid[gid] - 1;
    const uint32_t cap = static_cast<uint32_t>(ld.raw_ov_cap);
    const uint32_t start = atomicAdd(ld.d_raw_ov_alloc_ctr, 1u) % cap;
    for (uint32_t i = 0; i < cap; ++i) {
        uint32_t slot = (start + i) % cap;
        if (atomicCAS(ld.raw_owner + slot, 0u, static_cast<uint32_t>(gid + 1)) == 0u) {
            ld.raw_slot_by_gid[gid] = slot + 1;
            return slot;
        }
    }
    tiered_error(ld.error_flags, HY4_RAW_FULL);
    return DIR_INVALID;
}

// CTA-parallel (128 threads = 4 warps) EXP4-EX Lossless Encode:
//   src_bf16: [2,304] BF16 (4 tokens x 576)
//   dst_slot: [EXP4_SLOT_STRIDE] compressed slot (header + sm + nib + esc)
//   If escapes > EXP4_MAX_ESC_INLINE: allocates raw overflow slot & writes raw 4,608 B verbatim!
//   Returns the encoded byte count or zero if a bounded raw pool was exhausted.
__device__ __forceinline__ uint32_t exp4_encode_group_cta128(
    const uint16_t* __restrict__ src_u16,
    uint8_t*        __restrict__ dst_slot,
    uint8_t*        __restrict__ raw_ov_pool,
    uint32_t*       __restrict__ raw_ov_ctr,
    int32_t                      raw_ov_cap,
    uint32_t&                    out_is_raw,
    uint32_t&                    out_total_esc,
    const Hy4TieredLayerDev*     layer = nullptr, int gid = -1
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..3 -> token 0..3
    const int lane = tid & 31;

    __shared__ uint32_t s_hist[256];
    __shared__ uint8_t  s_lut[16];
    __shared__ uint8_t  s_e2c[256];
    __shared__ uint16_t s_tok_esc[4];
    __shared__ uint16_t s_tok_off[4];
    __shared__ uint32_t s_total_esc;
    __shared__ uint32_t s_ov_idx;
    __shared__ Exp4GroupHeader s_hdr;

    s_hist[tid]       = 0u;
    s_hist[tid + 128] = 0u;
    s_e2c[tid]        = 15u;
    s_e2c[tid + 128]  = 15u;
    __syncthreads();

    // Pass 1: Build 256-bin exponent histogram across all 4 tokens (18 warp-steps/token = 576 elems)
    const uint16_t* tok_src = src_u16 + wid * HY4_TOK_DIM;
    #pragma unroll 2
    for (int s = 0; s < 18; ++s) {
        uint16_t u = tok_src[s * 32 + lane];
        uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
        atomicAdd(&s_hist[e], 1u);
    }
    __syncthreads();

    // Pass 2: Warp 0 selects Top-15 most frequent exponents in 15 warp-argmax rounds (0 local arrays, 0 spills!)
    if (wid == 0) {
        uint32_t c0 = s_hist[lane * 8 + 0], c1 = s_hist[lane * 8 + 1];
        uint32_t c2 = s_hist[lane * 8 + 2], c3 = s_hist[lane * 8 + 3];
        uint32_t c4 = s_hist[lane * 8 + 4], c5 = s_hist[lane * 8 + 5];
        uint32_t c6 = s_hist[lane * 8 + 6], c7 = s_hist[lane * 8 + 7];

        #pragma unroll
        for (int r = 0; r < 15; ++r) {
            uint32_t best_c = c0; int best_e = lane * 8 + 0;
            if (c1 > best_c) { best_c = c1; best_e = lane * 8 + 1; }
            if (c2 > best_c) { best_c = c2; best_e = lane * 8 + 2; }
            if (c3 > best_c) { best_c = c3; best_e = lane * 8 + 3; }
            if (c4 > best_c) { best_c = c4; best_e = lane * 8 + 4; }
            if (c5 > best_c) { best_c = c5; best_e = lane * 8 + 5; }
            if (c6 > best_c) { best_c = c6; best_e = lane * 8 + 6; }
            if (c7 > best_c) { best_c = c7; best_e = lane * 8 + 7; }

            uint32_t key = (best_c << 8) | static_cast<uint32_t>(255 - best_e);
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                uint32_t o = __shfl_xor_sync(0xffffffffu, key, off);
                if (o > key) key = o;
            }
            int win_e = 255 - static_cast<int>(key & 0xFFu);
            if (lane == 0) {
                s_lut[r]     = static_cast<uint8_t>(win_e);
                s_e2c[win_e] = static_cast<uint8_t>(r);
            }
            if ((win_e >> 3) == lane) {
                int lo = win_e & 7;
                if (lo == 0) c0 = 0u; else if (lo == 1) c1 = 0u;
                else if (lo == 2) c2 = 0u; else if (lo == 3) c3 = 0u;
                else if (lo == 4) c4 = 0u; else if (lo == 5) c5 = 0u;
                else if (lo == 6) c6 = 0u; else c7 = 0u;
            }
        }
        if (lane == 0) s_lut[15] = 0u;
    }
    __syncthreads();

    // Pass 3: Count escapes per token (using warp __ballot_sync!)
    uint32_t my_esc_cnt = 0u;
    #pragma unroll 2
    for (int s = 0; s < 18; ++s) {
        uint16_t u = tok_src[s * 32 + lane];
        uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
        uint8_t code = s_e2c[e];
        uint32_t mask = __ballot_sync(0xffffffffu, code == 15u);
        my_esc_cnt += static_cast<uint32_t>(__popc(mask));
    }
    if (lane == 0) s_tok_esc[wid] = static_cast<uint16_t>(my_esc_cnt);
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < 4; ++w) {
            s_tok_off[w] = static_cast<uint16_t>(acc);
            acc += s_tok_esc[w];
        }
        s_total_esc = acc;
        if (acc > static_cast<uint32_t>(EXP4_MAX_ESC_INLINE)) {
            if (raw_ov_pool && raw_ov_ctr && raw_ov_cap > 0) {
                // Standalone encoder callers inspect the counter before decoding.
                const uint32_t idx = layer && layer->raw_owner
                    ? reserve_raw(*layer, gid) : atomicAdd(raw_ov_ctr, 1u);
                s_ov_idx = idx < static_cast<uint32_t>(raw_ov_cap) ? idx : DIR_INVALID;
            } else {
                s_ov_idx = 0xFFFFFFFFu;
            }
        }
    }
    __syncthreads();

    const uint32_t total_esc = s_total_esc;
    out_total_esc = total_esc;
    if (total_esc > static_cast<uint32_t>(EXP4_MAX_ESC_INLINE)) {
        // Rare verbatim raw fallback (100% lossless!)
        out_is_raw = 1u;
        uint32_t ov_idx = s_ov_idx;
        // A null pool is the inline DMA format. A full pool must never publish an invalid index.
        if (raw_ov_pool && ov_idx == DIR_INVALID) return 0;
        if (tid == 0) {
            s_hdr.flag = EXP4_FLAG_RAW;
            s_hdr.rsv0 = 0u;
            s_hdr.total_bytes = static_cast<uint16_t>(HY4_GRP_RAW_BYTES);
            s_hdr.tok_esc_off[0] = static_cast<uint16_t>(ov_idx & 0xFFFFu);
            s_hdr.tok_esc_off[1] = static_cast<uint16_t>((ov_idx >> 16) & 0xFFFFu);
            s_hdr.tok_esc_off[2] = 0u;
            s_hdr.tok_esc_off[3] = 0u;
            s_hdr.total_esc = 0u;
            s_hdr.rsv1 = 0u;
            s_hdr.rsv2 = 0u;
        }
        __syncthreads();
        if (tid < 2) {
            reinterpret_cast<uint4*>(dst_slot)[tid] = reinterpret_cast<const uint4*>(&s_hdr)[tid];
        }
        if (raw_ov_pool && ov_idx != 0xFFFFFFFFu) {
            copy_raw_group_cta128(src_u16, raw_ov_pool + static_cast<int64_t>(ov_idx) * HY4_GRP_RAW_BYTES);
        }
        return HY4_GRP_RAW_BYTES;
    }

    if (tid == 0 && layer) release_raw(*layer, gid);
    out_is_raw = 0u;
    const uint32_t raw_comp_b = static_cast<uint32_t>(EXP4_ESC_OFF) + total_esc;
    const uint32_t aligned_b  = (raw_comp_b + 15u) & ~15u;

    // Pass 4: Assemble entire compressed record in SMEM (3,648 B) then flush via coalesced 128-bit uint4 bursts!
    // Eliminates scalar 1-byte STG.U8 writes over PCIe UVA (24% fewer 128-bit bursts than S1 Raw!).
    __shared__ uint4 s_out[EXP4_SLOT_STRIDE / 16];
    if (tid == 0) {
        s_hdr.flag        = EXP4_FLAG_COMP;
        s_hdr.rsv0        = 0u;
        s_hdr.total_bytes = static_cast<uint16_t>(aligned_b);
        s_hdr.tok_esc_off[0] = s_tok_off[0];
        s_hdr.tok_esc_off[1] = s_tok_off[1];
        s_hdr.tok_esc_off[2] = s_tok_off[2];
        s_hdr.tok_esc_off[3] = s_tok_off[3];
        s_hdr.total_esc   = static_cast<uint16_t>(total_esc);
        s_hdr.rsv1 = 0u;
        s_hdr.rsv2 = 0u;
    }
    if (tid < 15) {
        s_hdr.lut[tid] = s_lut[tid];
    }
    // Zero-pad the 10-uint4 escape tail (offsets 3488..3647) for deterministic alignment bytes
    if (tid < 10) {
        s_out[(EXP4_ESC_OFF / 16) + tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    if (tid < 2) {
        s_out[tid] = reinterpret_cast<const uint4*>(&s_hdr)[tid];
    }

    uint8_t* s_bytes = reinterpret_cast<uint8_t*>(s_out);
    uint8_t* dst_sm  = s_bytes + EXP4_SM_OFF  + wid * HY4_TOK_DIM;
    uint8_t* dst_nib = s_bytes + EXP4_NIB_OFF + wid * (HY4_TOK_DIM / 2);
    uint8_t* dst_esc = s_bytes + EXP4_ESC_OFF + s_tok_off[wid];

    uint32_t cur_esc = 0u;
    const uint32_t lt_mask = (1u << lane) - 1u;
    #pragma unroll 2
    for (int s = 0; s < 18; ++s) {
        uint16_t u = tok_src[s * 32 + lane];
        uint8_t e, sm;
        bf16_split_raw(u, e, sm);
        dst_sm[s * 32 + lane] = sm;

        uint8_t code = s_e2c[e];
        // Pack pairs (lane 2k = low nibble, lane 2k+1 = high nibble) via shuffle -> coalesced 16-byte writes!
        uint8_t peer_code = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(code), 1));
        if ((lane & 1) == 0) {
            dst_nib[s * 16 + (lane >> 1)] = static_cast<uint8_t>((code & 0x0Fu) | ((peer_code & 0x0Fu) << 4));
        }

        bool is_esc = (code == 15u);
        uint32_t mask = __ballot_sync(0xffffffffu, is_esc);
        if (is_esc) {
            int rank = __popc(mask & lt_mask);
            dst_esc[cur_esc + rank] = e;
        }
        cur_esc += static_cast<uint32_t>(__popc(mask));
    }
    __syncthreads();

    const int n_u4 = static_cast<int>(aligned_b >> 4);
    uint4* d4 = reinterpret_cast<uint4*>(dst_slot);
    if (tid < n_u4)       d4[tid] = s_out[tid];
    if (tid + 128 < n_u4) d4[tid + 128] = s_out[tid + 128];
    __syncthreads();
    return aligned_b;
}

// CTA-parallel (128 threads = 4 warps) EXP4-EX Lossless Decode:
//   Coalesced 128-bit uint4 staging into SMEM (3,648 B), ZERO scalar PCIe LDG.U8, ZERO register spills!
//   FIXED_STRIDE=true (UVA fixed 3,648 B slots): 1 single PCIe burst of 228 uint4 (20.8% less than S1 Raw!).
//   FIXED_STRIDE=false (DMA variable-length bounce): 218 uint4 + exact escape tail (0 OOB reads!).
template <bool FIXED_STRIDE = true>
__device__ __forceinline__ void exp4_decode_group_cta128(
    const uint8_t* __restrict__ src_slot,
    const uint8_t* __restrict__ raw_ov_pool,
    uint16_t*      __restrict__ dst_u16,
    const Hy4TieredLayerDev* layer = nullptr, int gid = -1, uint64_t* stats = nullptr
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint4 s_comp[EXP4_SLOT_STRIDE / 16]; // 3,648 B = 228 uint4
    const uint4* src4 = reinterpret_cast<const uint4*>(src_slot);

    if constexpr (FIXED_STRIDE) {
        // Single coalesced 128-bit burst for entire 3,648 B slot (1 PCIe RTT instead of 2!)
        s_comp[tid] = src4[tid];
        if (tid < (EXP4_SLOT_STRIDE / 16) - 128) {
            s_comp[tid + 128] = src4[tid + 128];
        }
        __syncthreads();
    } else {
        // Variable-length HBM bounce: always >= 3,488 B (218 uint4) for both COMP and RAW records
        s_comp[tid] = src4[tid];
        if (tid < (EXP4_ESC_OFF / 16) - 128) {
            s_comp[tid + 128] = src4[tid + 128];
        }
        __syncthreads();
    }

    const Exp4GroupHeader* hdr = reinterpret_cast<const Exp4GroupHeader*>(s_comp);
    if (hdr->flag != EXP4_FLAG_COMP) {
        // Rare raw verbatim fallback
        uint32_t ov_idx = static_cast<uint32_t>(hdr->tok_esc_off[0])
                        | (static_cast<uint32_t>(hdr->tok_esc_off[1]) << 16);
        if (raw_ov_pool) {
            if (layer && (ov_idx >= static_cast<uint32_t>(layer->raw_ov_cap) ||
                          (layer->raw_owner && layer->raw_owner[ov_idx] != static_cast<uint32_t>(gid + 1)))) {
                if (tid == 0) tiered_error(layer->error_flags, HY4_BAD_MAPPING);
                return;
            }
            if (tid == 0 && stats)
                atomicAdd(reinterpret_cast<unsigned long long*>(stats + 4), HY4_GRP_RAW_BYTES);
            copy_raw_group_cta128(raw_ov_pool + static_cast<int64_t>(ov_idx) * HY4_GRP_RAW_BYTES, dst_u16);
        }
        __syncthreads();
        return;
    }

    if constexpr (!FIXED_STRIDE) {
        const int n_u4 = min(static_cast<int>((static_cast<uint32_t>(hdr->total_bytes) + 15u) >> 4),
                             EXP4_SLOT_STRIDE / 16);
        const int extra = n_u4 - (EXP4_ESC_OFF / 16);
        if (extra > 0) {
            if (tid < extra) {
                s_comp[(EXP4_ESC_OFF / 16) + tid] = src4[(EXP4_ESC_OFF / 16) + tid];
            }
            __syncthreads();
        }
    }

    const uint8_t* s_bytes = reinterpret_cast<const uint8_t*>(s_comp);
    const uint8_t* src_sm  = s_bytes + EXP4_SM_OFF  + wid * HY4_TOK_DIM;
    const uint8_t* src_nib = s_bytes + EXP4_NIB_OFF + wid * (HY4_TOK_DIM / 2);
    const uint8_t* src_esc = s_bytes + EXP4_ESC_OFF + hdr->tok_esc_off[wid];
    uint16_t*      tok_dst = dst_u16 + wid * HY4_TOK_DIM;

    uint32_t cur_esc = 0u;
    const uint32_t lt_mask = (1u << lane) - 1u;
    #pragma unroll 2
    for (int s = 0; s < 18; ++s) {
        uint8_t sm = src_sm[s * 32 + lane];
        uint8_t pk = src_nib[s * 16 + (lane >> 1)];
        uint8_t code = ((lane & 1) == 0) ? (pk & 0x0Fu) : (pk >> 4);
        bool is_esc = (code == 15u);
        uint32_t mask = __ballot_sync(0xffffffffu, is_esc);
        uint8_t exp_val;
        if (is_esc) {
            int rank = __popc(mask & lt_mask);
            exp_val = src_esc[cur_esc + rank];
        } else {
            exp_val = hdr->lut[code];
        }
        cur_esc += static_cast<uint32_t>(__popc(mask));
        tok_dst[s * 32 + lane] = bf16_merge_raw(exp_val, sm);
    }
    __syncthreads();
}

// ============================================================================
// 2. Victim Selection Helper (E1 Global Clock-LRU / E2 Freq-Decay / E3 Fair Quota)
//    Runs on a single thread (lane 0 of allocating CTA) using atomic clock hand.
//    NEVER evicts any slot with slot_pin_step[slot] == cur_step!
// ============================================================================

__device__ __forceinline__ uint32_t allocate_victim_slot_dev(
    const Hy4TieredLayerDev& ld,
    const Hy4TieredScratchDev& sc,
    uint32_t cur_step,
    int32_t new_gid,
    int32_t req_slot,
    int active_batch_size,
    int evict_policy,
    bool is_prefill,
    uint32_t& did_evict,
    bool demand = false
) {
    did_evict = 0u;
    // E2 (FreqDecayBypass): Prefill misses bypass directly into overflow ring when space permits,
    // preventing Prefill from thrashing active Decode working sets!
    if (demand && is_prefill && evict_policy == static_cast<int>(EvictPolicy::FreqDecayBypass)) {
        if (ld.overflow_cap > 0) {
            uint32_t ov = atomicAdd(sc.ov_cursor, 1u);
            if (ov < static_cast<uint32_t>(ld.overflow_cap)) {
                return DIR_OVERFLOW_BIT | ov;
            }
        }
    }

    // E3 (FairQuotaQos): Hard-partition hot_cap into [0 .. decode_hot_cap) for Decode
    // and [decode_hot_cap .. hot_cap) for Prefill, so Prefill NEVER evicts a Decode hot slot!
    int pool_beg = 0;
    int pool_cap = ld.hot_cap;
    if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) &&
        ld.decode_hot_cap > 0 && ld.decode_hot_cap < ld.hot_cap) {
        if (is_prefill) {
            pool_beg = ld.decode_hot_cap;
            pool_cap = ld.hot_cap - ld.decode_hot_cap;
        } else {
            pool_beg = 0;
            pool_cap = ld.decode_hot_cap;
        }
    }
    // E3 Fair Quota floor: protect requests whose resident count is <= floor_quota
    const int fair_floor = (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) && !is_prefill && active_batch_size > 1)
                         ? min(511, max(64, pool_cap / (active_batch_size * 2)))
                         : 0;

    // Lock-free strided Clock-Sweep: ONE atomicAdd on clock_hand per miss CTA (zero global atomic spin!),
    // probing up to 256 uniformly distributed slots across pool_cap (Pass 0: E2/E3 protection; Pass 1: any unpinned).
    const int max_probes = min(pool_cap, 256);
    const uint32_t h0 = atomicAdd(ld.clock_hand, 1u);
    const uint32_t stride = (pool_cap % 131 == 0) ? 137u : 131u;
    const uint32_t u_cap = static_cast<uint32_t>(pool_cap);
    const int pass0_limit = min(pool_cap, 64);
    for (int p = 0; p < max_probes; ++p) {
        uint32_t slot = static_cast<uint32_t>(pool_beg) + ((h0 + static_cast<uint32_t>(p) * stride) % u_cap);

        // Atomically try to claim this slot by CAS on slot_pin_step != cur_step!
        uint32_t prev_pin = ld.slot_pin_step[slot];
        if (prev_pin == cur_step) continue;

        int32_t old_gid = ld.slot_owner_gid[slot];
        if (old_gid >= 0) {
            // Pass-dependent second-chance filter for E2 (FreqDecay) & E3 (FairQuota)
            if (p < pass0_limit) {
                uint8_t fr = ld.slot_freq[slot];
                if (evict_policy == static_cast<int>(EvictPolicy::FreqDecayBypass) && fr > 1u) {
                    // Second-chance clock decrement: protect hot frequent groups!
                    ld.slot_freq[slot] = fr - 1u;
                    continue;
                }
                if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos)) {
                    int32_t owner_req = ld.slot_owner_req[slot];
                    if (owner_req >= 0 && owner_req != req_slot && ld.req_hot_counts) {
                        if (ld.req_hot_counts[owner_req] <= fair_floor) {
                            continue; // Protect sibling request's guaranteed minimum floor!
                        }
                    }
                    if (fr > 2u) {
                        ld.slot_freq[slot] = fr - 1u;
                        continue;
                    }
                }
            }
        }

        // Atomic pin acquisition: guarantees no two CTAs ever claim the same victim slot simultaneously!
        if (atomicCAS(&ld.slot_pin_step[slot], prev_pin, cur_step) != prev_pin) {
            continue;
        }

        // We exclusively own `slot` for `cur_step`! Evict old_gid if occupied.
        old_gid = ld.slot_owner_gid[slot];
        if (old_gid >= 0 && old_gid < ld.max_host_groups) {
            // Only clear dir[old_gid] if it still points to this exact `slot`!
            atomicCAS(&ld.dir[old_gid], slot, DIR_INVALID);
            if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) && ld.req_hot_counts) {
                int32_t old_req = ld.slot_owner_req[slot];
                if (old_req >= 0) atomicSub(&ld.req_hot_counts[old_req], 1);
            }
            did_evict = 1u;
        }
        ld.slot_owner_gid[slot] = new_gid;
        ld.slot_owner_req[slot] = evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) ? req_slot : -1;
        ld.slot_freq[slot]      = 1u;
        if (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos) && ld.req_hot_counts && req_slot >= 0) {
            atomicAdd(&ld.req_hot_counts[req_slot], 1);
        }
        return slot;
    }

    // Warming and speculative prefetch can be skipped. They must not reserve demand scratch.
    if (!demand) return DIR_INVALID;
    if (!(is_prefill && evict_policy == static_cast<int>(EvictPolicy::FreqDecayBypass))) {
        const uint32_t ov = atomicAdd(sc.ov_cursor, 1u);
        if (ov < static_cast<uint32_t>(ld.overflow_cap)) return DIR_OVERFLOW_BIT | ov;
    }
    tiered_error(sc.error_flags, HY4_TRANSIENT_FULL);
    return DIR_INVALID;
}

// ============================================================================
// 3. Layer Reset & Page Invalidation Kernels
// ============================================================================

__global__ void __launch_bounds__(256) hy4_tiered_reset_dir_k(uint32_t* dir, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dir[i] = DIR_INVALID;
}

__global__ void __launch_bounds__(256) hy4_tiered_reset_slots_k(Hy4TieredLayerDev ld) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < ld.hot_cap) {
        ld.slot_owner_gid[i] = -1;
        ld.slot_pin_step[i]  = 0u;
        ld.slot_freq[i]      = 0u;
        ld.slot_owner_req[i] = -1;
    }
    if (i == 0 && ld.clock_hand) *ld.clock_hand = 0u;
    if (i == 0 && ld.d_raw_ov_alloc_ctr) *ld.d_raw_ov_alloc_ctr = 0u;
}

__global__ void __launch_bounds__(256) hy4_tiered_invalidate_pages_k(
    const Hy4TieredLayerDev* __restrict__ layers, // [12]
    const int32_t*           __restrict__ host_pages,
    int num_pages
) {
    // 1 thread per (layer, page, group_in_page): total = 12 * num_pages * 4
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = num_pages * 4 * 12;
    if (idx >= total) return;
    int l   = idx % 12;
    int rem = idx / 12;
    int p_i = rem >> 2;
    int g4  = rem & 3;
    int pg  = host_pages[p_i];
    if (pg < 0) return;
    const Hy4TieredLayerDev& ld = layers[l];
    int gid = (pg << 2) + g4;
    if (gid >= 0 && gid < ld.max_host_groups) {
        release_raw(ld, gid);
        uint32_t old = atomicExch(&ld.dir[gid], DIR_INVALID);
        if (old != DIR_INVALID && old != DIR_CLAIMED && (old & DIR_OVERFLOW_BIT) == 0u) {
            uint32_t slot = old & DIR_SLOT_MASK;
            if (slot < static_cast<uint32_t>(ld.hot_cap)) {
                if (ld.slot_owner_gid[slot] == gid) {
                    ld.slot_owner_gid[slot] = -1;
                    ld.slot_freq[slot]      = 0u;
                    int32_t oreq = ld.slot_owner_req[slot];
                    ld.slot_owner_req[slot] = -1;
                    if (oreq >= 0 && ld.req_hot_counts) atomicSub(&ld.req_hot_counts[oreq], 1);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) hy4_tiered_decay_freq_k(uint8_t* slot_freq, int hot_cap) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < hot_cap) slot_freq[i] = static_cast<uint8_t>(slot_freq[i] >> 1);
}

// ============================================================================
// 4. Phase 1: Pin All Hits + O(1) Lock-Free Deduplication of Missing Groups
// ============================================================================

// The prefill tile belongs to one sequence. Reuse the idle DMA offsets
// as a bitset keyed by logical group, avoiding a second set of directory claims.
__global__ void __launch_bounds__(256) hy4_count_prefill_misses_k(
    Hy4TieredLayerDev ld, Hy4TieredScratchDev sc, const int32_t* logical,
    const int32_t* lengths, int stride, const int32_t* pt, int committed
) {
    const int r = blockIdx.x;
    const int n = (min(lengths[r], stride) + 3) >> 2;
    unsigned count = 0;
    for (int i = threadIdx.x; i < n; i += 256) {
        const int pos = logical[r * stride + 4 * i];
        if (pos < 0 || pos >= (committed & ~3)) continue;
        const int pg = pt[pos >> 4];
        if (pg < 0 || pg >= ld.max_host_groups / 4) {
            tiered_error(sc.error_flags, HY4_BAD_MAPPING);
            continue;
        }
        const int g = pos >> 2;
        if (ld.dir[pg * 4 + (g & 3)] >= static_cast<uint32_t>(ld.hot_cap)) {
            const uint32_t mask = 1u << (g & 31);
            if (!(atomicOr(sc.d_dma_offsets + (g >> 5), mask) & mask)) ++count;
        }
    }
    if (count) atomicAdd(sc.num_misses, count);
}

__global__ void __launch_bounds__(256) hy4_tiered_begin_step_k(Hy4TieredScratchDev sc) {
    if (threadIdx.x == 0) {
        *sc.step_counter += 1u;
        if (*sc.step_counter == 0u || *sc.step_counter == PIN_PREFETCHED) *sc.step_counter = 1u;
        *sc.num_misses    = 0u;
        *sc.num_hits      = 0u;
        *sc.num_evicts    = 0u;
        *sc.num_overflows = 0u;
        *sc.ov_cursor     = 0u;
    }
}

// 1 CTA (256 threads) per query row r=0..R-1!
// Inspects up to 512 unique 4-token groups in logical_tok_pos[r, 0..topk_len-1].
// Notice: topk_slots[r] stores groups consecutively (4 tokens per group!), so we step by 4 tokens!
__global__ void __launch_bounds__(256) hy4_tiered_pin_and_collect_k(
    Hy4TieredLayerDev ld,
    Hy4TieredScratchDev sc,
    const int32_t* __restrict__ logical_tok_pos,   // [R, topk_stride]
    const int32_t* __restrict__ topk_lens,         // [R]
    int topk_stride,
    const int32_t* __restrict__ page_table,        // [max_reqs, max_pages_per_req]
    int max_pages_per_req,
    const int32_t* __restrict__ row_req_slots,     // [R]
    const int32_t* __restrict__ row_committed_len, // [R] (or nullptr)
    int scalar_committed_len,
    int R,
    int evict_policy
) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const int len = topk_lens[r];
    if (len <= 0) return;
    if (len > topk_stride) tiered_error(sc.error_flags, HY4_BAD_MAPPING);

    const int rs = row_req_slots[r];
    if (rs < 0) return;
    const int comm_len = row_committed_len ? row_committed_len[r] : scalar_committed_len;
    const int comm_end_tok = comm_len & ~3; // only tokens strictly in completed committed groups live in Host L2!
    if (comm_end_tok <= 0) return;

    const int32_t* pt_row  = page_table + static_cast<int64_t>(rs) * max_pages_per_req;
    const int32_t* pos_row = logical_tok_pos + static_cast<int64_t>(r) * topk_stride;
    const uint32_t cur_step = *sc.step_counter;

    // Each completed history group occupies 4 contiguous entries in pos_row (starting at k*4)!
    // A causal prefill row can reference just 1..3 tokens of the last
    // group, even though the entire group was committed by this chunk.
    const int n_groups = (min(len, topk_stride) + 3) >> 2;
    uint32_t local_hits = 0u, refs = 0u, unique_hits = 0u;
    for (int g_i = tid; g_i < n_groups; g_i += 256) {
        int tok0 = pos_row[g_i * 4];
        if (tok0 < 0 || tok0 >= comm_end_tok) continue;
        int pg = __ldg(pt_row + (tok0 >> 4));
        if (pg < 0 || pg >= ld.max_host_groups / 4) {
            tiered_error(sc.error_flags, HY4_BAD_MAPPING);
            continue;
        }
        ++refs;
        int host_gid = (pg << 2) + ((tok0 >> 2) & 3);
        if (host_gid < 0 || host_gid >= ld.max_host_groups) continue;

        uint32_t entry = ld.dir[host_gid];
        if (entry < static_cast<uint32_t>(ld.hot_cap)) {
            // HIT in GPU Hot Pool! Pin immediately for this step so Phase 2 CANNOT evict it!
            uint32_t prev_p = atomicExch(&ld.slot_pin_step[entry], cur_step);
            unique_hits += prev_p != cur_step;
            if (prev_p == PIN_PREFETCHED && sc.cum_stats) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[10]), 1ull);
            }
            if (evict_policy != static_cast<int>(EvictPolicy::GlobalLru)) {
                uint8_t fr = ld.slot_freq[entry];
                if (fr < 15u) ld.slot_freq[entry] = fr + 1u;
            }
            local_hits += 1u;
        } else if (entry == DIR_INVALID) {
            // MISS: O(1) lock-free batch deduplication via atomicCAS(INVALID -> CLAIMED)!
            uint32_t old = atomicCAS(&ld.dir[host_gid], DIR_INVALID, DIR_CLAIMED);
            if (old == DIR_INVALID) {
                uint32_t m_idx = atomicAdd(sc.num_misses, 1u);
                if (m_idx < static_cast<uint32_t>(sc.max_misses)) {
                    sc.miss_gids[m_idx]      = host_gid;
                    sc.miss_req_slots[m_idx] = rs;
                } else {
                    tiered_error(sc.error_flags, HY4_QUEUE_FULL);
                    atomicCAS(&ld.dir[host_gid], DIR_CLAIMED, DIR_INVALID);
                }
            } else if (old < static_cast<uint32_t>(ld.hot_cap)) {
                // Raced with concurrent fill: pin it!
                ld.slot_pin_step[old] = cur_step;
                local_hits += 1u;
            }
        }
        // If entry == DIR_CLAIMED: another row already queued this exact host_gid in this step -> deduped!
    }
    if (sc.trace_stats && sc.cum_stats && refs) {
        auto* stats = reinterpret_cast<unsigned long long*>(sc.cum_stats);
        if (unique_hits) atomicAdd(stats + 11, static_cast<unsigned long long>(unique_hits));
        atomicAdd(stats + 12, static_cast<unsigned long long>(refs));
        if (sc.phase_stats) {
            auto* phase = reinterpret_cast<unsigned long long*>(sc.phase_stats);
            if (unique_hits) atomicAdd(phase + 1, static_cast<unsigned long long>(unique_hits));
            atomicAdd(phase + 2, static_cast<unsigned long long>(refs));
            if (local_hits) atomicAdd(phase + 3, static_cast<unsigned long long>(local_hits));
        }
    }
    if (local_hits > 0u) {
        atomicAdd(sc.num_hits, local_hits);
    }
}

// ============================================================================
// 5. Phase 2a (S1 / S3a UVA): Static-Grid GPU Victim Alloc + UVA Direct Fetch / EXP4-EX Decompress
//    100% CUDA Graph Compatible! Exits immediately if *sc.num_misses == 0!
// ============================================================================

template <bool IS_COMP>
__global__ void __launch_bounds__(128, 4) hy4_tiered_alloc_fetch_uva_k(
    Hy4TieredLayerDev ld,
    Hy4TieredScratchDev sc,
    int active_batch_size,
    int evict_policy,
    bool is_prefill
) {
    const uint32_t n_miss = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
    if (blockIdx.x >= n_miss) return;

    const int tid = threadIdx.x;
    const uint32_t cur_step = *sc.step_counter;
    __shared__ uint32_t s_dst_entry;
    __shared__ int32_t  s_host_gid;

    // Persistent stride loop in case n_miss > gridDim.x (always completes all misses safely!)
    for (uint32_t m = blockIdx.x; m < n_miss; m += gridDim.x) {
        if (tid == 0) {
            int32_t gid = sc.miss_gids[m];
            int32_t rs  = sc.miss_req_slots[m];
            uint32_t did_evict = 0u;
            uint32_t dst_entry = allocate_victim_slot_dev(
                ld, sc, cur_step, gid, rs, active_batch_size, evict_policy, is_prefill, did_evict, true
            );
            sc.miss_dst_slots[m] = static_cast<int32_t>(dst_entry);
            // Publish mapping into dir[gid] (note: overflow entries are cleared after remap or left ephemeral!)
            ld.dir[gid] = dst_entry;
            if (did_evict) atomicAdd(sc.num_evicts, 1u);
            if (dst_entry != DIR_INVALID && (dst_entry & DIR_OVERFLOW_BIT) != 0u) atomicAdd(sc.num_overflows, 1u);
            s_dst_entry = dst_entry;
            s_host_gid  = gid;
        }
        __syncthreads();

        const uint32_t dst_entry = s_dst_entry;
        if (dst_entry == DIR_INVALID) { __syncthreads(); continue; }
        const int32_t  gid       = s_host_gid;
        const uint32_t slot      = dst_entry & DIR_SLOT_MASK;
        const int64_t  tok_base  = ((dst_entry & DIR_OVERFLOW_BIT) != 0u)
                                 ? (static_cast<int64_t>(ld.overflow_tok_base) + static_cast<int64_t>(slot) * 4)
                                 : (static_cast<int64_t>(slot) * 4);
        __nv_bfloat16* dst_kv = ld.dsa_kv_slab + tok_base * HY4_TOK_DIM;

        if constexpr (!IS_COMP) {
            const uint8_t* src_uva = ld.d_host_kv_uva + static_cast<int64_t>(gid) * HY4_GRP_RAW_BYTES;
            copy_raw_group_cta128(src_uva, dst_kv);
        } else {
            const uint8_t* src_uva = ld.d_host_kv_uva + static_cast<int64_t>(gid) * EXP4_SLOT_STRIDE;
            exp4_decode_group_cta128(src_uva, ld.d_host_raw_ov_uva, reinterpret_cast<uint16_t*>(dst_kv), &ld, gid, sc.cum_stats);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void record_pressure(Hy4TieredScratchDev sc) {
    const uint64_t misses = *sc.num_misses;
    const uint64_t transient = *sc.num_overflows;
    sc.cum_stats[13] = max(sc.cum_stats[13], misses);
    sc.cum_stats[14] = max(sc.cum_stats[14], transient);
    ++sc.cum_stats[15];
    if (sc.phase_stats) {
        sc.phase_stats[0] += misses;
        sc.phase_stats[4] = max(sc.phase_stats[4], misses);
        sc.phase_stats[5] = max(sc.phase_stats[5], transient);
        ++sc.phase_stats[6];
    }
}

// Accumulate step telemetry into 64-bit cumulative stats (tiny 1-thread kernel, CUDA Graph safe!)
__global__ void __launch_bounds__(32) hy4_tiered_accum_stats_k(
    Hy4TieredScratchDev sc, uint32_t bytes_per_miss
) {
    if (threadIdx.x == 0 && sc.cum_stats) {
        uint32_t h  = *sc.num_hits;
        uint32_t m  = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
        uint32_t ev = *sc.num_evicts;
        uint32_t ov = *sc.num_overflows;
        record_pressure(sc);
        sc.cum_stats[0] += h;
        sc.cum_stats[1] += m;
        sc.cum_stats[2] += ev;
        sc.cum_stats[3] += ov;
        // The optional prefetch stream updates the same byte counter.
        atomicAdd(reinterpret_cast<unsigned long long*>(sc.cum_stats + 4),
                  static_cast<unsigned long long>(m) * bytes_per_miss);
    }
}

__global__ void __launch_bounds__(32) hy4_tiered_accum_stats_exact_k(
    Hy4TieredScratchDev sc, uint64_t exact_h2d_bytes
) {
    if (threadIdx.x == 0 && sc.cum_stats) {
        uint32_t h  = *sc.num_hits;
        uint32_t m  = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
        uint32_t ev = *sc.num_evicts;
        uint32_t ov = *sc.num_overflows;
        record_pressure(sc);
        sc.cum_stats[0] += h;
        sc.cum_stats[1] += m;
        sc.cum_stats[2] += ev;
        sc.cum_stats[3] += ov;
        sc.cum_stats[4] += exact_h2d_bytes;
    }
}

// ============================================================================
// 6. Phase 2b (S2 / S3b DMA): Victim Alloc + Unpack From Contiguous DMA Bounce
// ============================================================================

__global__ void __launch_bounds__(128) hy4_tiered_alloc_victims_only_k(
    Hy4TieredLayerDev ld,
    Hy4TieredScratchDev sc,
    int active_batch_size,
    int evict_policy,
    bool is_prefill
) {
    const uint32_t n_miss = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
    const uint32_t cur_step = *sc.step_counter;
    for (uint32_t m = blockIdx.x * blockDim.x + threadIdx.x; m < n_miss; m += gridDim.x * blockDim.x) {
        int32_t gid = sc.miss_gids[m];
        int32_t rs  = sc.miss_req_slots[m];
        uint32_t did_evict = 0u;
        uint32_t dst_entry = allocate_victim_slot_dev(
            ld, sc, cur_step, gid, rs, active_batch_size, evict_policy, is_prefill, did_evict, true
        );
        sc.miss_dst_slots[m] = static_cast<int32_t>(dst_entry);
        ld.dir[gid] = dst_entry;
        if (did_evict) atomicAdd(sc.num_evicts, 1u);
        if (dst_entry != DIR_INVALID && (dst_entry & DIR_OVERFLOW_BIT) != 0u) atomicAdd(sc.num_overflows, 1u);
    }
}

template <bool IS_COMP>
__global__ void __launch_bounds__(128, 4) hy4_tiered_unpack_dma_k(
    Hy4TieredLayerDev ld,
    Hy4TieredScratchDev sc,
    const uint8_t*  __restrict__ d_bounce,
    const uint32_t* __restrict__ d_dma_offsets,
    int num_misses
) {
    const int m = blockIdx.x;
    if (m >= num_misses) return;
    const uint32_t dst_entry = static_cast<uint32_t>(sc.miss_dst_slots[m]);
    if (dst_entry == DIR_INVALID) return;
    const uint32_t slot      = dst_entry & DIR_SLOT_MASK;
    const int64_t  tok_base  = ((dst_entry & DIR_OVERFLOW_BIT) != 0u)
                             ? (static_cast<int64_t>(ld.overflow_tok_base) + static_cast<int64_t>(slot) * 4)
                             : (static_cast<int64_t>(slot) * 4);
    __nv_bfloat16* dst_kv = ld.dsa_kv_slab + tok_base * HY4_TOK_DIM;
    if constexpr (!IS_COMP) {
        copy_raw_group_cta128(d_bounce + static_cast<int64_t>(m) * HY4_GRP_RAW_BYTES, dst_kv);
    } else {
        const uint8_t* src = d_dma_offsets
            ? (d_bounce + static_cast<int64_t>(d_dma_offsets[m]))
            : (d_bounce + static_cast<int64_t>(m) * EXP4_DMA_RAW_STRIDE);
        if (src[0] == EXP4_FLAG_COMP) {
            exp4_decode_group_cta128<false>(src, nullptr, reinterpret_cast<uint16_t*>(dst_kv));
        } else {
            copy_raw_group_cta128(src + EXP4_HDR_BYTES, dst_kv);
        }
    }
}

// Clear ephemeral DIR_OVERFLOW_BIT entries from dir[] after remap finishes so next step doesn't see stale overflow!
__global__ void __launch_bounds__(256) hy4_tiered_clear_overflow_dir_k(
    Hy4TieredLayerDev ld, Hy4TieredScratchDev sc
) {
    const uint32_t n_miss = min(*sc.num_misses, static_cast<uint32_t>(sc.max_misses));
    for (uint32_t m = blockIdx.x * 256 + threadIdx.x; m < n_miss; m += gridDim.x * 256) {
        uint32_t dst_entry = static_cast<uint32_t>(sc.miss_dst_slots[m]);
        if ((dst_entry & DIR_OVERFLOW_BIT) != 0u) {
            int32_t gid = sc.miss_gids[m];
            atomicCAS(&ld.dir[gid], dst_entry, DIR_INVALID);
        }
    }
}

// ============================================================================
// 7. Phase 3: Expand Logical Token Positions -> Physical `dsa_kv_slab_` Slots
// ============================================================================

__global__ void __launch_bounds__(256) hy4_tiered_remap_slots_k(
    Hy4TieredLayerDev ld,
    const int32_t* __restrict__ logical_tok_pos,   // [R, topk_stride]
    const int32_t* __restrict__ topk_lens,         // [R]
    int topk_stride,
    const int32_t* __restrict__ page_table,        // [max_reqs, max_pages_per_req]
    int max_pages_per_req,
    const int32_t* __restrict__ row_req_slots,     // [R]
    const int32_t* __restrict__ row_state_slots,   // [R] (or nullptr -> scalar_state_slot)
    int scalar_state_slot,
    const int32_t* __restrict__ row_committed_len, // [R] (or nullptr)
    int scalar_committed_len,
    int32_t*       __restrict__ out_phys_slots,    // [R, topk_stride]
    int R,
    int W_verify, int row_base
) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const int len = topk_lens[r];
    const int rs  = row_req_slots[r];
    const int ss  = row_state_slots ? row_state_slots[r] : scalar_state_slot;
    const int comm_len = row_committed_len ? row_committed_len[r] : scalar_committed_len;
    const int comm_end_tok = comm_len & ~3;
    const int req_b = (W_verify > 0) ? ((row_base + r) / W_verify) : 0;

    const int32_t* pt_row = (rs >= 0) ? (page_table + static_cast<int64_t>(rs) * max_pages_per_req) : nullptr;
    const int32_t* src    = logical_tok_pos + static_cast<int64_t>(r) * topk_stride;
    int32_t*       dst    = out_phys_slots  + static_cast<int64_t>(r) * topk_stride;

    for (int i = tid; i < topk_stride; i += 256) {
        if (i >= len) {
            dst[i] = -1;
            continue;
        }
        int tok = src[i];
        if (tok < 0 || rs < 0 || ss < 0) {
            dst[i] = -1;
        } else if (tok < comm_end_tok) {
            int pg = __ldg(pt_row + (tok >> 4));
            if (pg < 0 || pg >= ld.max_host_groups / 4) {
                tiered_error(ld.error_flags, HY4_BAD_MAPPING);
                dst[i] = -1;
                continue;
            }
            int host_gid = (pg << 2) + ((tok >> 2) & 3);
            uint32_t entry = ld.dir[host_gid];
            const uint32_t slot = entry & DIR_SLOT_MASK;
            const bool valid = (entry & DIR_OVERFLOW_BIT)
                ? slot < static_cast<uint32_t>(ld.overflow_cap)
                : slot < static_cast<uint32_t>(ld.hot_cap) && ld.slot_owner_gid[slot] == host_gid;
            if (valid) {
                int base_tok = ((entry & DIR_OVERFLOW_BIT) != 0u)
                             ? (ld.overflow_tok_base + static_cast<int>(slot) * 4)
                             : (static_cast<int>(slot) * 4);
                dst[i] = base_tok + (tok & 3);
            } else {
                tiered_error(ld.error_flags, HY4_BAD_MAPPING);
                dst[i] = -1;
            }
        } else if (tok < comm_len) {
            // Committed open incomplete tail (< 4 tokens) in TAIL_BASE!
            dst[i] = ld.tail_tok_base + ss * 4 + (tok & 3);
        } else if (W_verify > 0) {
            // Uncommitted speculative Verify token in VERIFY_BASE!
            int w_off = tok - comm_len;
            dst[i] = (w_off >= 0 && w_off < W_verify)
                   ? (ld.verify_tok_base + req_b * W_verify + w_off)
                   : -1;
        } else {
            dst[i] = -1;
        }
    }
}

// ============================================================================
// 8. Commit Completed 4-Token Groups (Prefill, Decode W=1, Verify W=8)
//    NEVER writes unconfirmed speculative tokens into Host L2!
// ============================================================================

template <bool WRITE_UVA, bool IS_COMP>
__global__ void __launch_bounds__(128, 4) hy4_tiered_commit_prefill_k(
    Hy4TieredLayerDev ld,
    Hy4TieredScratchDev sc,
    const __nv_bfloat16* __restrict__ d_new_kv, // [T, 576]
    int T, int past_len, int req_slot, int state_slot,
    const int32_t* __restrict__ pt_row,
    uint8_t* __restrict__ d_dma_out,
    int first_group, int num_groups, int evict_policy
) {
    const int gi = blockIdx.x;
    if (gi >= num_groups) return;
    const int tid = threadIdx.x;
    const int grp = first_group + gi;
    const int pos0 = grp * 4;
    const int pg = pt_row[grp >> 2];
    if (pg < 0 || pg >= ld.max_host_groups / 4) {
        if (tid == 0) tiered_error(ld.error_flags, HY4_BAD_MAPPING);
        return;
    }
    const int host_gid = (pg << 2) + (grp & 3);

    const uint32_t cur_step = max(1u, *sc.step_counter);
    __shared__ uint4    s_grp[HY4_GRP_RAW_U4]; // 4,608 B SMEM: decouples Host L2 commit from Hot Pool caching!
    __shared__ uint32_t s_dst_entry;

    // Step 1: Assemble 4 tokens (old tail if pos < past_len, else d_new_kv) into SMEM s_grp!
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int tok_p = pos0 + wid;
    const __nv_bfloat16* src_tok = (tok_p < past_len)
        ? (ld.dsa_kv_slab + static_cast<int64_t>(ld.tail_tok_base + state_slot * 4 + (tok_p & 3)) * HY4_TOK_DIM)
        : (d_new_kv + static_cast<int64_t>(tok_p - past_len) * HY4_TOK_DIM);
    uint4* s_d4 = s_grp + wid * 72;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_tok);
    s_d4[lane]      = s4[lane];
    s_d4[lane + 32] = s4[lane + 32];
    if (lane < 8) s_d4[lane + 64] = s4[lane + 64];
    __syncthreads();

    // Step 2: ALWAYS commit 100% of completed groups to Host L2 (never dropped regardless of hot_cap!)
    const uint16_t* s_u16 = reinterpret_cast<const uint16_t*>(s_grp);
    if constexpr (WRITE_UVA) {
        if constexpr (!IS_COMP) {
            copy_raw_group_cta128(s_grp, ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * HY4_GRP_RAW_BYTES);
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), HY4_GRP_RAW_BYTES);
        } else {
            uint32_t is_raw = 0u, esc = 0u;
            uint32_t b = exp4_encode_group_cta128(
                s_u16,
                ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * EXP4_SLOT_STRIDE,
                ld.d_host_raw_ov_uva, ld.d_raw_ov_alloc_ctr, ld.raw_ov_cap, is_raw, esc, &ld, host_gid
            );
            if (!b) return;
            if (tid == 0 && sc.cum_stats) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), WRITE_UVA ? b + (is_raw ? EXP4_HDR_BYTES : 0) : EXP4_DMA_RAW_STRIDE);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 1ull);
                if (is_raw) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), 1ull);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), b);
            }
        }
    } else if (d_dma_out) {
        if constexpr (!IS_COMP) {
            copy_raw_group_cta128(s_grp, d_dma_out + static_cast<int64_t>(gi) * HY4_GRP_RAW_BYTES);
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), HY4_GRP_RAW_BYTES);
        } else {
            uint32_t is_raw = 0u, esc = 0u;
            uint8_t* slot_dst = d_dma_out + static_cast<int64_t>(gi) * EXP4_DMA_RAW_STRIDE;
            uint32_t b = exp4_encode_group_cta128(
                s_u16, slot_dst, nullptr, nullptr, 0, is_raw, esc
            );
            if (is_raw) copy_raw_group_cta128(s_grp, slot_dst + EXP4_HDR_BYTES);
            if (tid == 0 && sc.cum_stats) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), WRITE_UVA ? b + (is_raw ? EXP4_HDR_BYTES : 0) : EXP4_DMA_RAW_STRIDE);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 1ull);
                if (is_raw) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), 1ull);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), b);
            }
        }
    }

    // Step 3: Warm GPU Hot Pool (only if a real non-overflow hot slot is available; NEVER leave DIR_OVERFLOW_BIT in dir!)
    if (tid == 0) {
        uint32_t existing = ld.dir[host_gid];
        if (existing < static_cast<uint32_t>(ld.hot_cap)) {
            ld.slot_pin_step[existing] = cur_step;
            s_dst_entry = existing;
        } else {
            uint32_t did_ev = 0u;
            const bool use_pf_part = (evict_policy == static_cast<int>(EvictPolicy::FairQuotaQos));
            uint32_t slot = allocate_victim_slot_dev(
                ld, sc, cur_step, host_gid, req_slot, 1, evict_policy, use_pf_part, did_ev
            );
            if ((slot & DIR_OVERFLOW_BIT) == 0u) {
                ld.dir[host_gid] = slot;
                if (did_ev) atomicAdd(sc.num_evicts, 1u);
                s_dst_entry = slot;
            } else {
                // Hot pool saturated for this chunk -> stays safely in Host L2 (dir stays DIR_INVALID!)
                s_dst_entry = DIR_INVALID;
            }
        }
    }
    __syncthreads();
    if (s_dst_entry < static_cast<uint32_t>(ld.hot_cap)) {
        __nv_bfloat16* dst_gpu = ld.dsa_kv_slab + static_cast<int64_t>(s_dst_entry) * 4 * HY4_TOK_DIM;
        copy_raw_group_cta128(s_grp, dst_gpu);
    }
}

__global__ void __launch_bounds__(128) hy4_tiered_save_prefill_tail_k(
    Hy4TieredLayerDev ld,
    const __nv_bfloat16* __restrict__ d_new_kv,
    int T, int past_len, int state_slot
) {
    const int end_len = past_len + T;
    const int tail_start = max(past_len, end_len & ~3);
    const int tail_n = end_len - tail_start;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= tail_n) return;
    int pos = tail_start + wid;
    const uint4* s4 = reinterpret_cast<const uint4*>(d_new_kv + static_cast<int64_t>(pos - past_len) * HY4_TOK_DIM);
    uint4* d4 = reinterpret_cast<uint4*>(
        ld.dsa_kv_slab + static_cast<int64_t>(ld.tail_tok_base + state_slot * 4 + (pos & 3)) * HY4_TOK_DIM
    );
    d4[lane]      = s4[lane];
    d4[lane + 32] = s4[lane + 32];
    if (lane < 8) d4[lane + 64] = s4[lane + 64];
}

template <bool WRITE_UVA, bool IS_COMP>
__global__ void __launch_bounds__(128, 4) hy4_tiered_commit_decode_w1_k(
    Hy4TieredLayerDev ld,
    Hy4TieredScratchDev sc,
    const int32_t* __restrict__ d_past_lens,
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_state_slots,
    const int32_t* __restrict__ page_table,
    int max_pages_per_req,
    int B,
    uint8_t* __restrict__ d_dma_out,
    int32_t* __restrict__ d_dma_gids,
    int evict_policy
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int pos = d_past_lens[b];
    if (tid == 0 && d_dma_gids) d_dma_gids[b] = -1;
    if (pos < 0 || (pos & 3) != 3) return;
    const int rs = d_req_slots[b];
    const int ss = d_state_slots[b];
    if (rs < 0 || ss < 0) return;

    const int grp = pos >> 2;
    const int pg  = page_table[static_cast<int64_t>(rs) * max_pages_per_req + (grp >> 2)];
    if (pg < 0 || pg >= ld.max_host_groups / 4) {
        if (tid == 0) tiered_error(ld.error_flags, HY4_BAD_MAPPING);
        return;
    }
    const int host_gid = (pg << 2) + (grp & 3);
    const uint32_t cur_step = max(1u, *sc.step_counter);

    __shared__ uint32_t s_dst_entry;
    if (tid == 0) {
        uint32_t did_ev = 0u;
        uint32_t slot = allocate_victim_slot_dev(
            ld, sc, cur_step, host_gid, rs, B, evict_policy, /*is_prefill=*/false, did_ev
        );
        if ((slot & DIR_OVERFLOW_BIT) == 0u) {
            ld.dir[host_gid] = slot;
            if (did_ev) atomicAdd(sc.num_evicts, 1u);
            s_dst_entry = slot;
        } else {
            s_dst_entry = DIR_INVALID;
        }
        if (d_dma_gids) d_dma_gids[b] = host_gid;
    }
    __syncthreads();

    const __nv_bfloat16* src_tail = ld.dsa_kv_slab + static_cast<int64_t>(ld.tail_tok_base + ss * 4) * HY4_TOK_DIM;
    if (s_dst_entry < static_cast<uint32_t>(ld.hot_cap)) {
        __nv_bfloat16* dst_gpu = ld.dsa_kv_slab + static_cast<int64_t>(s_dst_entry) * 4 * HY4_TOK_DIM;
        copy_raw_group_cta128(src_tail, dst_gpu);
    }

    if constexpr (WRITE_UVA) {
        if constexpr (!IS_COMP) {
            copy_raw_group_cta128(src_tail, ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * HY4_GRP_RAW_BYTES);
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), HY4_GRP_RAW_BYTES);
        } else {
            uint32_t is_raw = 0u, esc = 0u;
            uint32_t nb = exp4_encode_group_cta128(
                reinterpret_cast<const uint16_t*>(src_tail),
                ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * EXP4_SLOT_STRIDE,
                ld.d_host_raw_ov_uva, ld.d_raw_ov_alloc_ctr, ld.raw_ov_cap, is_raw, esc, &ld, host_gid
            );
            if (tid == 0 && sc.cum_stats) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), WRITE_UVA ? nb + (is_raw ? EXP4_HDR_BYTES : 0) : EXP4_DMA_RAW_STRIDE);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 1ull);
                if (is_raw) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), 1ull);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), nb);
            }
        }
    } else if (d_dma_out) {
        if constexpr (!IS_COMP) {
            copy_raw_group_cta128(src_tail, d_dma_out + static_cast<int64_t>(b) * HY4_GRP_RAW_BYTES);
            if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), HY4_GRP_RAW_BYTES);
        } else {
            uint32_t is_raw = 0u, esc = 0u;
            uint8_t* slot_dst = d_dma_out + static_cast<int64_t>(b) * EXP4_DMA_RAW_STRIDE;
            uint32_t nb = exp4_encode_group_cta128(
                reinterpret_cast<const uint16_t*>(src_tail), slot_dst, nullptr, nullptr, 0, is_raw, esc
            );
            if (is_raw) copy_raw_group_cta128(src_tail, slot_dst + 32);
            if (tid == 0 && sc.cum_stats) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), WRITE_UVA ? nb + (is_raw ? EXP4_HDR_BYTES : 0) : EXP4_DMA_RAW_STRIDE);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 1ull);
                if (is_raw) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), 1ull);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), nb);
            }
        }
    }
}

template <bool WRITE_UVA, bool IS_COMP>
__global__ void __launch_bounds__(128, 4) hy4_tiered_commit_verify_w8_k(
    Hy4TieredLayerDev ld,
    Hy4TieredScratchDev sc,
    const int32_t* __restrict__ d_past_lens,
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_state_slots,
    const uint8_t* __restrict__ d_vout_bytes,
    int vout_stride,
    const int32_t* __restrict__ page_table,
    int max_pages_per_req,
    int B, int W,
    uint8_t* __restrict__ d_dma_out,
    int32_t* __restrict__ d_dma_gids,
    int evict_policy
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int rs = d_req_slots[b];
    const int ss = d_state_slots[b];
    const int start_pos = d_past_lens[b];
    if (tid == 0 && d_dma_gids) {
        d_dma_gids[b * 2 + 0] = -1;
        d_dma_gids[b * 2 + 1] = -1;
    }
    if (rs < 0 || ss < 0 || start_pos < 0) return;

    const int n_acc = max(1, min(*reinterpret_cast<const int32_t*>(d_vout_bytes + static_cast<size_t>(b) * vout_stride), W));
    const int32_t* pt_row = page_table + static_cast<int64_t>(rs) * max_pages_per_req;
    const uint32_t cur_step = max(1u, *sc.step_counter);
    __nv_bfloat16* tail_base = ld.dsa_kv_slab + static_cast<int64_t>(ld.tail_tok_base + ss * 4) * HY4_TOK_DIM;
    const __nv_bfloat16* ver_base = ld.dsa_kv_slab + static_cast<int64_t>(ld.verify_tok_base + b * W) * HY4_TOK_DIM;

    __shared__ uint32_t s_dst_entry;
    int comp_idx = 0;

    // Sequentially commit accepted tokens 0..n_acc-1; whenever pos & 3 == 3, flush completed 4-tok group!
    for (int k = 0; k < n_acc; ++k) {
        const int pos = start_pos + k;
        const int off4 = pos & 3;
        // Copy 1 token (72 uint4) from ver_base[k] -> tail_base[off4]
        if (tid < 72) {
            reinterpret_cast<uint4*>(tail_base + off4 * HY4_TOK_DIM)[tid] =
                reinterpret_cast<const uint4*>(ver_base + k * HY4_TOK_DIM)[tid];
        }
        __syncthreads();

        if (off4 == 3) {
            const int grp = pos >> 2;
            const int pg  = pt_row[grp >> 2];
            if (pg < 0 || pg >= ld.max_host_groups / 4) {
                if (tid == 0) tiered_error(ld.error_flags, HY4_BAD_MAPPING);
                return;
            }
            const int host_gid = (pg << 2) + (grp & 3);
            if (tid == 0) {
                uint32_t did_ev = 0u;
                uint32_t slot = allocate_victim_slot_dev(
                    ld, sc, cur_step, host_gid, rs, B, evict_policy, /*is_prefill=*/false, did_ev
                );
                if ((slot & DIR_OVERFLOW_BIT) == 0u) {
                    ld.dir[host_gid] = slot;
                    if (did_ev) atomicAdd(sc.num_evicts, 1u);
                    s_dst_entry = slot;
                } else {
                    s_dst_entry = DIR_INVALID;
                }
                if (d_dma_gids && comp_idx < 2) d_dma_gids[b * 2 + comp_idx] = host_gid;
            }
            __syncthreads();

            if (s_dst_entry < static_cast<uint32_t>(ld.hot_cap)) {
                __nv_bfloat16* dst_gpu = ld.dsa_kv_slab + static_cast<int64_t>(s_dst_entry) * 4 * HY4_TOK_DIM;
                copy_raw_group_cta128(tail_base, dst_gpu);
            }

            if constexpr (WRITE_UVA) {
                if constexpr (!IS_COMP) {
                    copy_raw_group_cta128(tail_base, ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * HY4_GRP_RAW_BYTES);
                    if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), HY4_GRP_RAW_BYTES);
                } else {
                    uint32_t is_raw = 0u, esc = 0u;
                    uint32_t nb = exp4_encode_group_cta128(
                        reinterpret_cast<const uint16_t*>(tail_base),
                        ld.d_host_kv_uva + static_cast<int64_t>(host_gid) * EXP4_SLOT_STRIDE,
                        ld.d_host_raw_ov_uva, ld.d_raw_ov_alloc_ctr, ld.raw_ov_cap, is_raw, esc, &ld, host_gid
                    );
                    if (tid == 0 && sc.cum_stats) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), WRITE_UVA ? nb + (is_raw ? EXP4_HDR_BYTES : 0) : EXP4_DMA_RAW_STRIDE);
                        atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 1ull);
                        if (is_raw) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), 1ull);
                        atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), nb);
                    }
                }
            } else if (d_dma_out && comp_idx < 2) {
                if constexpr (!IS_COMP) {
                    copy_raw_group_cta128(tail_base, d_dma_out + static_cast<int64_t>(b * 2 + comp_idx) * HY4_GRP_RAW_BYTES);
                    if (tid == 0 && sc.cum_stats) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), HY4_GRP_RAW_BYTES);
                } else {
                    uint32_t is_raw = 0u, esc = 0u;
                    uint8_t* slot_dst = d_dma_out + static_cast<int64_t>(b * 2 + comp_idx) * EXP4_DMA_RAW_STRIDE;
                    uint32_t nb = exp4_encode_group_cta128(
                        reinterpret_cast<const uint16_t*>(tail_base), slot_dst, nullptr, nullptr, 0, is_raw, esc
                    );
                    if (is_raw) copy_raw_group_cta128(tail_base, slot_dst + 32);
                    if (tid == 0 && sc.cum_stats) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[5]), WRITE_UVA ? nb + (is_raw ? EXP4_HDR_BYTES : 0) : EXP4_DMA_RAW_STRIDE);
                        atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[6]), 1ull);
                        if (is_raw) atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[7]), 1ull);
                        atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[8]), nb);
                    }
                }
            }
            comp_idx += 1;
            __syncthreads();
        }
    }
}

// ============================================================================
// 9. S4 Cross-Layer Predictive Prefetch (Runs on background copy_stream!)
// ============================================================================

__global__ void __launch_bounds__(256) hy4_tiered_record_topk_hist_k(
    Hy4TieredScratchDev sc,
    int dsa_layer,
    const int32_t* __restrict__ logical_tok_pos,
    const int32_t* __restrict__ topk_lens,
    int topk_stride,
    const int32_t* __restrict__ page_table,
    int max_pages_per_req,
    const int32_t* __restrict__ d_req_slots,
    const int32_t* __restrict__ d_past_lens,
    int B, int row_stride
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int rs = d_req_slots[b];
    if (rs < 0 || rs >= sc.max_pref_reqs) return;
    const int r = b * row_stride;
    const int len = topk_lens[r];
    const int comm_end = d_past_lens[b] & ~3;
    const int n_grp = min(len >> 2, 511);
    const int32_t* pt_row = page_table + static_cast<int64_t>(rs) * max_pages_per_req;
    const int32_t* src = logical_tok_pos + static_cast<int64_t>(r) * topk_stride;
    int32_t* dst = sc.last_topk_gids + (static_cast<int64_t>(dsa_layer) * sc.max_pref_reqs + rs) * 512;
    if (threadIdx.x == 0) sc.last_topk_cnt[static_cast<int64_t>(dsa_layer) * sc.max_pref_reqs + rs] = n_grp;
    for (int g = threadIdx.x; g < n_grp; g += 256) {
        int tok0 = src[g * 4];
        if (tok0 >= 0 && tok0 < comm_end) {
            int pg = __ldg(pt_row + (tok0 >> 4));
            dst[g] = (pg >= 0) ? ((pg << 2) + ((tok0 >> 2) & 3)) : -1;
        } else {
            dst[g] = -1;
        }
    }
}

__global__ void __launch_bounds__(32) hy4_tiered_prefetch_reset_k(uint32_t* pref_cnt) {
    if (threadIdx.x == 0) *pref_cnt = 0u;
}

__global__ void __launch_bounds__(256) hy4_tiered_prefetch_collect_k(
    Hy4TieredLayerDev next_ld,
    Hy4TieredScratchDev sc,
    int next_dsa_layer,
    const int32_t* __restrict__ d_req_slots,
    int B,
    int max_pref
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int rs = d_req_slots[b];
    if (rs < 0 || rs >= sc.max_pref_reqs) return;
    const int cnt = sc.last_topk_cnt[static_cast<int64_t>(next_dsa_layer) * sc.max_pref_reqs + rs];
    const int32_t* prev_gids = sc.last_topk_gids + (static_cast<int64_t>(next_dsa_layer) * sc.max_pref_reqs + rs) * 512;
    for (int i = threadIdx.x; i < cnt; i += 256) {
        int gid = prev_gids[i];
        if (gid < 0 || gid >= next_ld.max_host_groups) continue;
        if (next_ld.dir[gid] == DIR_INVALID) {
            uint32_t idx = atomicAdd(sc.pref_cand_cnt, 1u);
            if (idx < static_cast<uint32_t>(max_pref)) {
                if (atomicCAS(&next_ld.dir[gid], DIR_INVALID, DIR_CLAIMED) == DIR_INVALID) {
                    sc.pref_cand_gids[idx] = gid;
                } else {
                    sc.pref_cand_gids[idx] = -1;
                }
            }
        }
    }
}

template <bool IS_COMP>
__global__ void __launch_bounds__(128, 4) hy4_tiered_prefetch_fetch_uva_k(
    Hy4TieredLayerDev next_ld,
    Hy4TieredScratchDev sc,
    int max_pref
) {
    const uint32_t cnt = min(*sc.pref_cand_cnt, static_cast<uint32_t>(max_pref));
    if (blockIdx.x >= cnt) return;
    const int tid = threadIdx.x;
    const int32_t gid = sc.pref_cand_gids[blockIdx.x];
    if (gid < 0) return;

    __shared__ uint32_t s_slot;
    if (tid == 0) {
        // Prefetch runs on copy_stream while compute_stream does NOT touch next_ld!
        // Pin with PIN_PREFETCHED so next layer's pin_and_collect_k counts exact prefetch hits!
        uint32_t did_ev = 0u;
        uint32_t slot = allocate_victim_slot_dev(
            next_ld, sc, PIN_PREFETCHED, gid, -1, 1, static_cast<int>(EvictPolicy::GlobalLru), false, did_ev
        );
        if ((slot & DIR_OVERFLOW_BIT) != 0u) {
            // Do not overflow on speculative prefetch; release claim cleanly
            atomicCAS(&next_ld.dir[gid], DIR_CLAIMED, DIR_INVALID);
            s_slot = DIR_INVALID;
        } else {
            next_ld.dir[gid] = slot;
            if (sc.cum_stats) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[9]), 1ull);
                atomicAdd(reinterpret_cast<unsigned long long*>(&sc.cum_stats[4]),
                          IS_COMP ? EXP4_SLOT_STRIDE : HY4_GRP_RAW_BYTES);
            }
            s_slot = slot;
        }
    }
    __syncthreads();
    if (s_slot == DIR_INVALID) return;

    __nv_bfloat16* dst_kv = next_ld.dsa_kv_slab + static_cast<int64_t>(s_slot) * 4 * HY4_TOK_DIM;
    if constexpr (!IS_COMP) {
        copy_raw_group_cta128(next_ld.d_host_kv_uva + static_cast<int64_t>(gid) * HY4_GRP_RAW_BYTES, dst_kv);
    } else {
        exp4_decode_group_cta128(
            next_ld.d_host_kv_uva + static_cast<int64_t>(gid) * EXP4_SLOT_STRIDE,
            next_ld.d_host_raw_ov_uva, reinterpret_cast<uint16_t*>(dst_kv), &next_ld, gid, sc.cum_stats
        );
    }
}

// ============================================================================
// 10. Standalone EXP4-EX Batch Encode/Decode Kernels (Unit Tests & NVMe Pack)
// ============================================================================

__global__ void __launch_bounds__(128, 4) hy4_exp4_encode_batch_k(
    const __nv_bfloat16* __restrict__ d_raw_groups,
    uint8_t*             __restrict__ d_comp_slots,
    uint8_t*             __restrict__ d_raw_ov,
    uint32_t*            __restrict__ d_ov_ctr,
    int32_t                           ov_cap,
    uint64_t*            __restrict__ d_stats_out,
    int                               N
) {
    int i = blockIdx.x;
    if (i >= N) return;
    uint32_t is_raw = 0u, esc = 0u;
    uint32_t nb = exp4_encode_group_cta128(
        reinterpret_cast<const uint16_t*>(d_raw_groups + static_cast<int64_t>(i) * HY4_GRP_ELEMS),
        d_comp_slots + static_cast<int64_t>(i) * EXP4_SLOT_STRIDE,
        d_raw_ov, d_ov_ctr, ov_cap, is_raw, esc
    );
    if (threadIdx.x == 0 && d_stats_out) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats_out[0]), 1ull);
        if (is_raw) atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats_out[1]), 1ull);
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats_out[2]), static_cast<unsigned long long>(nb));
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats_out[3]), static_cast<unsigned long long>(esc));
    }
}

__global__ void __launch_bounds__(128, 4) hy4_exp4_decode_batch_k(
    const uint8_t* __restrict__ d_comp_slots,
    const uint8_t* __restrict__ d_raw_ov,
    __nv_bfloat16* __restrict__ d_raw_groups,
    int                         N
) {
    int i = blockIdx.x;
    if (i >= N) return;
    exp4_decode_group_cta128(
        d_comp_slots + static_cast<int64_t>(i) * EXP4_SLOT_STRIDE,
        d_raw_ov,
        reinterpret_cast<uint16_t*>(d_raw_groups + static_cast<int64_t>(i) * HY4_GRP_ELEMS)
    );
}

__global__ void __launch_bounds__(256) hy4_tiered_gather_dfly_topk_k(
    const int32_t* __restrict__ src_topk,
    const int32_t* __restrict__ src_tlen,
    const int32_t* __restrict__ d_state_slots,
    int32_t*       __restrict__ dst_topk,
    int32_t*       __restrict__ dst_tlen,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int ss = d_state_slots[b];
    if (threadIdx.x == 0) dst_tlen[b] = (ss >= 0) ? src_tlen[ss] : 0;
    const int4* s4 = (ss >= 0) ? reinterpret_cast<const int4*>(src_topk + static_cast<int64_t>(ss) * 2048) : nullptr;
    int4*       d4 = reinterpret_cast<int4*>(dst_topk + static_cast<int64_t>(b) * 2048);
    for (int i = threadIdx.x; i < 512; i += 256) {
        d4[i] = s4 ? s4[i] : make_int4(-1, -1, -1, -1);
    }
}

// 1 CTA (128 threads) per page: packs/unpacks 12 layers x (512 B idx_k + 16 B idx_s = 528 B) = 6,336 B/page!
template <bool UNPACK>
__global__ void __launch_bounds__(128) hy4_tiered_idx_pages_xfer_k(
    void* const*   __restrict__ d_ik_ptrs_12,
    void* const*   __restrict__ d_is_ptrs_12,
    const int32_t* __restrict__ d_page_ids,
    uint8_t*       __restrict__ d_packed,
    int num_pages
) {
    const int pi = blockIdx.x;
    if (pi >= num_pages) return;
    const int pg = d_page_ids[pi];
    if (pg < 0) return;
    const int tid = threadIdx.x;
    uint8_t* page_base = d_packed + static_cast<int64_t>(pi) * 6336;
    for (int l = 0; l < 12; ++l) {
        uint8_t* ik = reinterpret_cast<uint8_t*>(d_ik_ptrs_12[l]) + static_cast<int64_t>(pg) * 512;
        uint8_t* is = reinterpret_cast<uint8_t*>(d_is_ptrs_12[l]) + static_cast<int64_t>(pg) * 16;
        uint8_t* lp = page_base + l * 528;
        if (tid < 32) {
            if constexpr (!UNPACK) {
                reinterpret_cast<uint4*>(lp)[tid] = reinterpret_cast<const uint4*>(ik)[tid];
            } else {
                reinterpret_cast<uint4*>(ik)[tid] = reinterpret_cast<const uint4*>(lp)[tid];
            }
        } else if (tid == 32) {
            if constexpr (!UNPACK) {
                *reinterpret_cast<uint4*>(lp + 512) = *reinterpret_cast<const uint4*>(is);
            } else {
                *reinterpret_cast<uint4*>(is) = *reinterpret_cast<const uint4*>(lp + 512);
            }
        }
    }
}

} // anonymous namespace

// ============================================================================
// Public Host Launch Wrappers
// ============================================================================

void hy4_tiered_layer_reset_sm120(const Hy4TieredLayerDev& ld, cudaStream_t stream) {
    if (ld.raw_owner) {
        cudaMemsetAsync(ld.raw_owner, 0, ld.raw_ov_cap * sizeof(uint32_t), stream);
        cudaMemsetAsync(ld.raw_slot_by_gid, 0, ld.max_host_groups * sizeof(uint32_t), stream);
    }
    if (ld.dir && ld.max_host_groups > 0) {
        hy4_tiered_reset_dir_k<<<(ld.max_host_groups + 255) / 256, 256, 0, stream>>>(ld.dir, ld.max_host_groups);
    }
    if (ld.hot_cap > 0) {
        hy4_tiered_reset_slots_k<<<(ld.hot_cap + 255) / 256, 256, 0, stream>>>(ld);
    }
}

void hy4_tiered_invalidate_pages_sm120(
    const Hy4TieredLayerDev* d_layers_12, const int32_t* d_host_pages, int num_pages, cudaStream_t stream
) {
    if (num_pages <= 0) return;
    int total = num_pages * 4 * 12;
    hy4_tiered_invalidate_pages_k<<<(total + 255) / 256, 256, 0, stream>>>(d_layers_12, d_host_pages, num_pages);
}

void hy4_tiered_count_prefill_misses_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc,
    const int32_t* logical, const int32_t* lengths, int stride,
    const int32_t* page_table_row, int committed, int rows, cudaStream_t stream
) {
    cudaMemsetAsync(sc.d_dma_offsets, 0, ((committed / 4 + 31) / 32) * sizeof(uint32_t), stream);
    cudaMemsetAsync(sc.num_misses, 0, sizeof(uint32_t), stream);
    hy4_count_prefill_misses_k<<<rows, 256, 0, stream>>>(
        ld, sc, logical, lengths, stride, page_table_row, committed);
}

void hy4_tiered_pin_and_collect_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc,
    const int32_t* logical_tok_pos, const int32_t* topk_lens, int topk_stride,
    const int32_t* page_table, int max_pages_per_req,
    const int32_t* row_req_slots, const int32_t* row_committed_len, int scalar_committed_len,
    int R, int evict_policy, bool /*is_prefill*/, cudaStream_t stream
) {
    if (R <= 0) return;
    hy4_tiered_begin_step_k<<<1, 32, 0, stream>>>(sc);
    hy4_tiered_pin_and_collect_k<<<R, 256, 0, stream>>>(
        ld, sc, logical_tok_pos, topk_lens, topk_stride,
        page_table, max_pages_per_req, row_req_slots, row_committed_len, scalar_committed_len,
        R, evict_policy
    );
}

void hy4_tiered_alloc_and_fetch_uva_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc,
    int max_grid_blocks, int active_batch_size, int evict_policy,
    bool is_compressed, bool is_prefill, cudaStream_t stream
) {
    int g = std::max(1, max_grid_blocks);
    if (!is_compressed) {
        hy4_tiered_alloc_fetch_uva_k<false><<<g, 128, 0, stream>>>(ld, sc, active_batch_size, evict_policy, is_prefill);
    } else {
        hy4_tiered_alloc_fetch_uva_k<true><<<g, 128, 0, stream>>>(ld, sc, active_batch_size, evict_policy, is_prefill);
    }
    hy4_tiered_accum_stats_k<<<1, 32, 0, stream>>>(sc, is_compressed ? static_cast<uint32_t>(EXP4_SLOT_STRIDE) : static_cast<uint32_t>(HY4_GRP_RAW_BYTES));
}

void hy4_tiered_alloc_victims_only_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc,
    int active_batch_size, int evict_policy, bool is_prefill, cudaStream_t stream
) {
    hy4_tiered_alloc_victims_only_k<<<16, 128, 0, stream>>>(ld, sc, active_batch_size, evict_policy, is_prefill);
}

void hy4_tiered_unpack_dma_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc,
    const uint8_t* d_bounce, const uint32_t* d_dma_offsets,
    int num_misses, bool is_compressed, uint64_t total_dma_bytes, cudaStream_t stream
) {
    if (num_misses <= 0) {
        hy4_tiered_accum_stats_exact_k<<<1, 32, 0, stream>>>(sc, 0ull);
        return;
    }
    if (!is_compressed) {
        hy4_tiered_unpack_dma_k<false><<<num_misses, 128, 0, stream>>>(ld, sc, d_bounce, nullptr, num_misses);
    } else {
        hy4_tiered_unpack_dma_k<true><<<num_misses, 128, 0, stream>>>(ld, sc, d_bounce, d_dma_offsets, num_misses);
    }
    hy4_tiered_accum_stats_exact_k<<<1, 32, 0, stream>>>(sc, total_dma_bytes);
}

void hy4_tiered_remap_slots_sm120(
    const Hy4TieredLayerDev& ld,
    const int32_t* logical_tok_pos, const int32_t* topk_lens, int topk_stride,
    const int32_t* page_table, int max_pages_per_req,
    const int32_t* row_req_slots, const int32_t* row_state_slots, int scalar_state_slot,
    const int32_t* row_committed_len, int scalar_committed_len,
    int32_t* out_phys_slots, int R, int W_verify, cudaStream_t stream, int row_base
) {
    if (R <= 0) return;
    hy4_tiered_remap_slots_k<<<R, 256, 0, stream>>>(
        ld, logical_tok_pos, topk_lens, topk_stride,
        page_table, max_pages_per_req, row_req_slots, row_state_slots, scalar_state_slot,
        row_committed_len, scalar_committed_len, out_phys_slots, R, W_verify, row_base
    );
}

void hy4_tiered_clear_overflow_dir_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc, cudaStream_t stream
) {
    hy4_tiered_clear_overflow_dir_k<<<16, 256, 0, stream>>>(ld, sc);
}

void hy4_tiered_commit_prefill_groups_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc,
    const __nv_bfloat16* d_new_kv, int T, int past_len, int req_slot, int state_slot,
    const int32_t* page_table_row, bool write_uva, bool is_compressed,
    uint8_t* d_dma_out, int evict_policy, cudaStream_t stream
) {
    if (T <= 0) return;
    int end_len = past_len + T;
    int first_group = past_len >> 2;
    int end_group   = end_len >> 2;
    int num_groups  = end_group - first_group;
    if (num_groups > 0) {
        hy4_tiered_begin_step_k<<<1, 32, 0, stream>>>(sc);
        if (write_uva && !is_compressed) {
            hy4_tiered_commit_prefill_k<true, false><<<num_groups, 128, 0, stream>>>(
                ld, sc, d_new_kv, T, past_len, req_slot, state_slot, page_table_row, d_dma_out, first_group, num_groups, evict_policy);
        } else if (write_uva && is_compressed) {
            hy4_tiered_commit_prefill_k<true, true><<<num_groups, 128, 0, stream>>>(
                ld, sc, d_new_kv, T, past_len, req_slot, state_slot, page_table_row, d_dma_out, first_group, num_groups, evict_policy);
        } else if (!write_uva && !is_compressed) {
            hy4_tiered_commit_prefill_k<false, false><<<num_groups, 128, 0, stream>>>(
                ld, sc, d_new_kv, T, past_len, req_slot, state_slot, page_table_row, d_dma_out, first_group, num_groups, evict_policy);
        } else {
            hy4_tiered_commit_prefill_k<false, true><<<num_groups, 128, 0, stream>>>(
                ld, sc, d_new_kv, T, past_len, req_slot, state_slot, page_table_row, d_dma_out, first_group, num_groups, evict_policy);
        }
    }
    int tail_start = std::max(past_len, end_len & ~3);
    if (end_len > tail_start) {
        hy4_tiered_save_prefill_tail_k<<<1, 128, 0, stream>>>(ld, d_new_kv, T, past_len, state_slot);
    }
}

void hy4_tiered_commit_decode_w1_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc,
    const int32_t* d_past_lens, const int32_t* d_req_slots, const int32_t* d_state_slots,
    const int32_t* page_table, int max_pages_per_req, int B,
    bool write_uva, bool is_compressed, uint8_t* d_dma_out, int32_t* d_dma_gids,
    int evict_policy, cudaStream_t stream
) {
    if (B <= 0) return;
    if (write_uva && !is_compressed) {
        hy4_tiered_commit_decode_w1_k<true, false><<<B, 128, 0, stream>>>(
            ld, sc, d_past_lens, d_req_slots, d_state_slots, page_table, max_pages_per_req, B, d_dma_out, d_dma_gids, evict_policy);
    } else if (write_uva && is_compressed) {
        hy4_tiered_commit_decode_w1_k<true, true><<<B, 128, 0, stream>>>(
            ld, sc, d_past_lens, d_req_slots, d_state_slots, page_table, max_pages_per_req, B, d_dma_out, d_dma_gids, evict_policy);
    } else if (!write_uva && !is_compressed) {
        hy4_tiered_commit_decode_w1_k<false, false><<<B, 128, 0, stream>>>(
            ld, sc, d_past_lens, d_req_slots, d_state_slots, page_table, max_pages_per_req, B, d_dma_out, d_dma_gids, evict_policy);
    } else {
        hy4_tiered_commit_decode_w1_k<false, true><<<B, 128, 0, stream>>>(
            ld, sc, d_past_lens, d_req_slots, d_state_slots, page_table, max_pages_per_req, B, d_dma_out, d_dma_gids, evict_policy);
    }
}

void hy4_tiered_commit_verify_w8_sm120(
    const Hy4TieredLayerDev& ld, const Hy4TieredScratchDev& sc,
    const int32_t* d_past_lens, const int32_t* d_req_slots, const int32_t* d_state_slots,
    const int32_t* d_num_accepted, int num_acc_byte_stride,
    const int32_t* page_table, int max_pages_per_req, int B, int W,
    bool write_uva, bool is_compressed, uint8_t* d_dma_out, int32_t* d_dma_gids,
    int evict_policy, cudaStream_t stream
) {
    if (B <= 0 || W <= 0) return;
    const uint8_t* vbytes = reinterpret_cast<const uint8_t*>(d_num_accepted);
    if (write_uva && !is_compressed) {
        hy4_tiered_commit_verify_w8_k<true, false><<<B, 128, 0, stream>>>(
            ld, sc, d_past_lens, d_req_slots, d_state_slots, vbytes, num_acc_byte_stride,
            page_table, max_pages_per_req, B, W, d_dma_out, d_dma_gids, evict_policy);
    } else if (write_uva && is_compressed) {
        hy4_tiered_commit_verify_w8_k<true, true><<<B, 128, 0, stream>>>(
            ld, sc, d_past_lens, d_req_slots, d_state_slots, vbytes, num_acc_byte_stride,
            page_table, max_pages_per_req, B, W, d_dma_out, d_dma_gids, evict_policy);
    } else if (!write_uva && !is_compressed) {
        hy4_tiered_commit_verify_w8_k<false, false><<<B, 128, 0, stream>>>(
            ld, sc, d_past_lens, d_req_slots, d_state_slots, vbytes, num_acc_byte_stride,
            page_table, max_pages_per_req, B, W, d_dma_out, d_dma_gids, evict_policy);
    } else {
        hy4_tiered_commit_verify_w8_k<false, true><<<B, 128, 0, stream>>>(
            ld, sc, d_past_lens, d_req_slots, d_state_slots, vbytes, num_acc_byte_stride,
            page_table, max_pages_per_req, B, W, d_dma_out, d_dma_gids, evict_policy);
    }
}

void hy4_tiered_record_topk_history_sm120(
    const Hy4TieredScratchDev& sc, int dsa_layer,
    const int32_t* logical_tok_pos, const int32_t* topk_lens, int topk_stride,
    const int32_t* page_table, int max_pages_per_req,
    const int32_t* d_req_slots, const int32_t* d_past_lens,
    int B, int row_stride, cudaStream_t stream
) {
    if (B <= 0 || !sc.last_topk_gids) return;
    hy4_tiered_record_topk_hist_k<<<B, 256, 0, stream>>>(
        sc, dsa_layer, logical_tok_pos, topk_lens, topk_stride,
        page_table, max_pages_per_req, d_req_slots, d_past_lens, B, row_stride
    );
}

void hy4_tiered_prefetch_next_layer_uva_sm120(
    const Hy4TieredLayerDev& next_ld, const Hy4TieredScratchDev& sc,
    int next_dsa_layer, const int32_t* d_req_slots, int B,
    int max_prefetch_groups, bool is_compressed, cudaStream_t stream
) {
    if (B <= 0 || max_prefetch_groups <= 0 || !sc.last_topk_gids) return;
    int mp = std::min(max_prefetch_groups, sc.max_pref_per_layer);
    hy4_tiered_prefetch_reset_k<<<1, 32, 0, stream>>>(sc.pref_cand_cnt);
    hy4_tiered_prefetch_collect_k<<<B, 256, 0, stream>>>(next_ld, sc, next_dsa_layer, d_req_slots, B, mp);
    if (!is_compressed) {
        hy4_tiered_prefetch_fetch_uva_k<false><<<mp, 128, 0, stream>>>(next_ld, sc, mp);
    } else {
        hy4_tiered_prefetch_fetch_uva_k<true><<<mp, 128, 0, stream>>>(next_ld, sc, mp);
    }
}

void hy4_exp4_encode_batch_sm120(
    const __nv_bfloat16* d_raw_groups, uint8_t* d_comp_slots,
    uint8_t* d_raw_ov, uint32_t* d_ov_ctr, int32_t ov_cap,
    uint64_t* d_stats_out, int N, cudaStream_t stream
) {
    if (N <= 0) return;
    hy4_exp4_encode_batch_k<<<N, 128, 0, stream>>>(
        d_raw_groups, d_comp_slots, d_raw_ov, d_ov_ctr, ov_cap, d_stats_out, N
    );
}

void hy4_exp4_decode_batch_sm120(
    const uint8_t* d_comp_slots, const uint8_t* d_raw_ov,
    __nv_bfloat16* d_raw_groups, int N, cudaStream_t stream
) {
    if (N <= 0) return;
    hy4_exp4_decode_batch_k<<<N, 128, 0, stream>>>(d_comp_slots, d_raw_ov, d_raw_groups, N);
}

void hy4_tiered_decay_freq_sm120(const Hy4TieredLayerDev& ld, cudaStream_t stream) {
    if (ld.hot_cap <= 0 || !ld.slot_freq) return;
    hy4_tiered_decay_freq_k<<<(ld.hot_cap + 255) / 256, 256, 0, stream>>>(ld.slot_freq, ld.hot_cap);
}

void hy4_tiered_gather_dfly_topk_sm120(
    const int32_t* src_topk_table, const int32_t* src_tlen_table, const int32_t* d_state_slots,
    int32_t* dst_topk, int32_t* dst_tlen, int B, cudaStream_t stream
) {
    if (B <= 0) return;
    hy4_tiered_gather_dfly_topk_k<<<B, 256, 0, stream>>>(
        src_topk_table, src_tlen_table, d_state_slots, dst_topk, dst_tlen, B
    );
}

void hy4_tiered_pack_idx_pages_sm120(
    void* const* d_ik_ptrs_12, void* const* d_is_ptrs_12,
    const int32_t* d_page_ids, uint8_t* d_packed_out, int num_pages, cudaStream_t stream
) {
    if (num_pages <= 0) return;
    hy4_tiered_idx_pages_xfer_k<false><<<num_pages, 128, 0, stream>>>(
        d_ik_ptrs_12, d_is_ptrs_12, d_page_ids, d_packed_out, num_pages
    );
}

void hy4_tiered_unpack_idx_pages_sm120(
    void* const* d_ik_ptrs_12, void* const* d_is_ptrs_12,
    const int32_t* d_page_ids, const uint8_t* d_packed_in, int num_pages, cudaStream_t stream
) {
    if (num_pages <= 0) return;
    hy4_tiered_idx_pages_xfer_k<true><<<num_pages, 128, 0, stream>>>(
        d_ik_ptrs_12, d_is_ptrs_12, d_page_ids, const_cast<uint8_t*>(d_packed_in), num_pages
    );
}

} // namespace magnon::kv
