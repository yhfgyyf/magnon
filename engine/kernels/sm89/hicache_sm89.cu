// Magnon SM89 L2 Host RAM HiCache GPU Gather/Scatter DMA Kernels
// - Pure 128-bit coalesced uint4 loads/stores across all 10 QSA layers
// - 0 shared memory, 0 barriers, ~18 registers, 0 SASS spills

#include "magnon/kernels/hicache_sm89.hpp"

namespace magnon::sm89 {
namespace {

// Grid: (num_pages, 10), Block: 256 threads
// Per-layer packed layout (2,448 B = 153 x uint4):
//   [   0 .. 1024): kv_k_fp4       (64 x uint4, tid 0..63)
//   [1024 .. 1152): kv_k_sf        ( 8 x uint4, tid 64..71)
//   [1152 .. 2176): kv_v_fp4       (64 x uint4, tid 72..135)
//   [2176 .. 2304): kv_v_sf        ( 8 x uint4, tid 136..143)
//   [2304 .. 2432): idx_comp_k_fp8 ( 8 x uint4, tid 144..151)
//   [2432 .. 2448): idx_comp_k_s   (4B f32 + 12B pad, tid 152)
__global__ void __launch_bounds__(256, 4)
hicache_gather_pages_fp4_k(
    const uint8_t* __restrict__ kv_k_fp4,
    const uint8_t* __restrict__ kv_k_sf,
    const uint8_t* __restrict__ kv_v_fp4,
    const uint8_t* __restrict__ kv_v_sf,
    const uint8_t* __restrict__ idx_comp_k_fp8,
    const float*   __restrict__ idx_comp_k_s,
    const int32_t* __restrict__ gpu_page_ids,
    int max_kv_pages,
    uint8_t* __restrict__ out_packed
) {
    const int pi  = blockIdx.x;
    const int qi  = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t gp  = static_cast<int64_t>(gpu_page_ids[pi]);
    const int64_t idx = static_cast<int64_t>(qi) * max_kv_pages + gp;

    uint8_t* dst = out_packed
        + static_cast<int64_t>(pi) * HICACHE_FP4_PAGE_BYTES
        + static_cast<int64_t>(qi) * HICACHE_FP4_LAYER_BYTES;

    if (tid < 64) {
        reinterpret_cast<uint4*>(dst)[tid] =
            reinterpret_cast<const uint4*>(kv_k_fp4 + idx * 1024)[tid];
    } else if (tid < 72) {
        int k = tid - 64;
        reinterpret_cast<uint4*>(dst + 1024)[k] =
            reinterpret_cast<const uint4*>(kv_k_sf + idx * 128)[k];
    } else if (tid < 136) {
        int k = tid - 72;
        reinterpret_cast<uint4*>(dst + 1152)[k] =
            reinterpret_cast<const uint4*>(kv_v_fp4 + idx * 1024)[k];
    } else if (tid < 144) {
        int k = tid - 136;
        reinterpret_cast<uint4*>(dst + 2176)[k] =
            reinterpret_cast<const uint4*>(kv_v_sf + idx * 128)[k];
    } else if (tid < 152) {
        int k = tid - 144;
        reinterpret_cast<uint4*>(dst + 2304)[k] =
            reinterpret_cast<const uint4*>(idx_comp_k_fp8 + idx * 128)[k];
    } else if (tid == 152) {
        float sc = idx_comp_k_s[idx];
        uint4 v = make_uint4(__float_as_uint(sc), 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst + 2432) = v;
    }
}

__global__ void __launch_bounds__(256, 4)
hicache_scatter_pages_fp4_k(
    uint8_t* __restrict__ kv_k_fp4,
    uint8_t* __restrict__ kv_k_sf,
    uint8_t* __restrict__ kv_v_fp4,
    uint8_t* __restrict__ kv_v_sf,
    uint8_t* __restrict__ idx_comp_k_fp8,
    float*   __restrict__ idx_comp_k_s,
    const int32_t* __restrict__ gpu_page_ids,
    int max_kv_pages,
    const uint8_t* __restrict__ in_packed
) {
    const int pi  = blockIdx.x;
    const int qi  = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t gp  = static_cast<int64_t>(gpu_page_ids[pi]);
    const int64_t idx = static_cast<int64_t>(qi) * max_kv_pages + gp;

    const uint8_t* src = in_packed
        + static_cast<int64_t>(pi) * HICACHE_FP4_PAGE_BYTES
        + static_cast<int64_t>(qi) * HICACHE_FP4_LAYER_BYTES;

    if (tid < 64) {
        reinterpret_cast<uint4*>(kv_k_fp4 + idx * 1024)[tid] =
            reinterpret_cast<const uint4*>(src)[tid];
    } else if (tid < 72) {
        int k = tid - 64;
        reinterpret_cast<uint4*>(kv_k_sf + idx * 128)[k] =
            reinterpret_cast<const uint4*>(src + 1024)[k];
    } else if (tid < 136) {
        int k = tid - 72;
        reinterpret_cast<uint4*>(kv_v_fp4 + idx * 1024)[k] =
            reinterpret_cast<const uint4*>(src + 1152)[k];
    } else if (tid < 144) {
        int k = tid - 136;
        reinterpret_cast<uint4*>(kv_v_sf + idx * 128)[k] =
            reinterpret_cast<const uint4*>(src + 2176)[k];
    } else if (tid < 152) {
        int k = tid - 144;
        reinterpret_cast<uint4*>(idx_comp_k_fp8 + idx * 128)[k] =
            reinterpret_cast<const uint4*>(src + 2304)[k];
    } else if (tid == 152) {
        idx_comp_k_s[idx] = *reinterpret_cast<const float*>(src + 2432);
    }
}

// Grid: (num_pages, 10), Block: 256 threads
// Per-layer packed layout (8,336 B = 521 x uint4):
//   [   0 .. 4096): kv_k_bf16      (256 x uint4)
//   [4096 .. 8192): kv_v_bf16      (256 x uint4)
//   [8192 .. 8320): idx_comp_k_fp8 (  8 x uint4)
//   [8320 .. 8336): idx_comp_k_s   (4B f32 + 12B pad)
__global__ void __launch_bounds__(256, 4)
hicache_gather_pages_bf16_k(
    const __nv_bfloat16* __restrict__ kv_k_bf16,
    const __nv_bfloat16* __restrict__ kv_v_bf16,
    const uint8_t* __restrict__ idx_comp_k_fp8,
    const float*   __restrict__ idx_comp_k_s,
    const int32_t* __restrict__ gpu_page_ids,
    int max_kv_pages,
    uint8_t* __restrict__ out_packed
) {
    const int pi  = blockIdx.x;
    const int qi  = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t gp  = static_cast<int64_t>(gpu_page_ids[pi]);
    const int64_t idx = static_cast<int64_t>(qi) * max_kv_pages + gp;

    uint8_t* dst = out_packed
        + static_cast<int64_t>(pi) * HICACHE_BF16_PAGE_BYTES
        + static_cast<int64_t>(qi) * HICACHE_BF16_LAYER_BYTES;

    reinterpret_cast<uint4*>(dst)[tid] =
        reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(kv_k_bf16) + idx * 4096)[tid];
    reinterpret_cast<uint4*>(dst + 4096)[tid] =
        reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(kv_v_bf16) + idx * 4096)[tid];
    if (tid < 8) {
        reinterpret_cast<uint4*>(dst + 8192)[tid] =
            reinterpret_cast<const uint4*>(idx_comp_k_fp8 + idx * 128)[tid];
    } else if (tid == 8) {
        float sc = idx_comp_k_s[idx];
        *reinterpret_cast<uint4*>(dst + 8320) = make_uint4(__float_as_uint(sc), 0u, 0u, 0u);
    }
}

__global__ void __launch_bounds__(256, 4)
hicache_scatter_pages_bf16_k(
    __nv_bfloat16* __restrict__ kv_k_bf16,
    __nv_bfloat16* __restrict__ kv_v_bf16,
    uint8_t* __restrict__ idx_comp_k_fp8,
    float*   __restrict__ idx_comp_k_s,
    const int32_t* __restrict__ gpu_page_ids,
    int max_kv_pages,
    const uint8_t* __restrict__ in_packed
) {
    const int pi  = blockIdx.x;
    const int qi  = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t gp  = static_cast<int64_t>(gpu_page_ids[pi]);
    const int64_t idx = static_cast<int64_t>(qi) * max_kv_pages + gp;

    const uint8_t* src = in_packed
        + static_cast<int64_t>(pi) * HICACHE_BF16_PAGE_BYTES
        + static_cast<int64_t>(qi) * HICACHE_BF16_LAYER_BYTES;

    reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(kv_k_bf16) + idx * 4096)[tid] =
        reinterpret_cast<const uint4*>(src)[tid];
    reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(kv_v_bf16) + idx * 4096)[tid] =
        reinterpret_cast<const uint4*>(src + 4096)[tid];
    if (tid < 8) {
        reinterpret_cast<uint4*>(idx_comp_k_fp8 + idx * 128)[tid] =
            reinterpret_cast<const uint4*>(src + 8192)[tid];
    } else if (tid == 8) {
        idx_comp_k_s[idx] = *reinterpret_cast<const float*>(src + 8320);
    }
}

} // namespace

void hicache_gather_pages_sm89(
    bool is_bf16_kv,
    int max_kv_pages,
    const __nv_bfloat16* kv_k_bf16,
    const __nv_bfloat16* kv_v_bf16,
    const uint8_t* kv_k_fp4,
    const uint8_t* kv_k_sf,
    const uint8_t* kv_v_fp4,
    const uint8_t* kv_v_sf,
    const uint8_t* idx_comp_k_fp8,
    const float*   idx_comp_k_s,
    const int32_t* d_gpu_page_ids,
    int num_pages,
    uint8_t* gpu_bounce_out,
    cudaStream_t stream
) {
    if (num_pages <= 0) return;
    dim3 grid(num_pages, 10);
    if (!is_bf16_kv) {
        hicache_gather_pages_fp4_k<<<grid, 256, 0, stream>>>(
            kv_k_fp4, kv_k_sf, kv_v_fp4, kv_v_sf, idx_comp_k_fp8, idx_comp_k_s,
            d_gpu_page_ids, max_kv_pages, gpu_bounce_out
        );
    } else {
        hicache_gather_pages_bf16_k<<<grid, 256, 0, stream>>>(
            kv_k_bf16, kv_v_bf16, idx_comp_k_fp8, idx_comp_k_s,
            d_gpu_page_ids, max_kv_pages, gpu_bounce_out
        );
    }
}

void hicache_scatter_pages_sm89(
    bool is_bf16_kv,
    int max_kv_pages,
    __nv_bfloat16* kv_k_bf16,
    __nv_bfloat16* kv_v_bf16,
    uint8_t* kv_k_fp4,
    uint8_t* kv_k_sf,
    uint8_t* kv_v_fp4,
    uint8_t* kv_v_sf,
    uint8_t* idx_comp_k_fp8,
    float*   idx_comp_k_s,
    const int32_t* d_gpu_page_ids,
    int num_pages,
    const uint8_t* gpu_bounce_in,
    cudaStream_t stream
) {
    if (num_pages <= 0) return;
    dim3 grid(num_pages, 10);
    if (!is_bf16_kv) {
        hicache_scatter_pages_fp4_k<<<grid, 256, 0, stream>>>(
            kv_k_fp4, kv_k_sf, kv_v_fp4, kv_v_sf, idx_comp_k_fp8, idx_comp_k_s,
            d_gpu_page_ids, max_kv_pages, gpu_bounce_in
        );
    } else {
        hicache_scatter_pages_bf16_k<<<grid, 256, 0, stream>>>(
            kv_k_bf16, kv_v_bf16, idx_comp_k_fp8, idx_comp_k_s,
            d_gpu_page_ids, max_kv_pages, gpu_bounce_in
        );
    }
}

__global__ void __launch_bounds__(256)
weight_scatter_spans_k(
    const uint8_t* __restrict__ bounce_in,
    uint8_t* __restrict__ dst_target,
    uint8_t* __restrict__ dst_draft,
    uint8_t* __restrict__ dst_vision,
    uint8_t* __restrict__ dst_tmp,
    const WeightScatterSpan* __restrict__ spans,
    uint32_t num_spans
) {
    const uint32_t s = static_cast<uint32_t>(blockIdx.x) * 8u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    if (s >= num_spans) return;

    const WeightScatterSpan sp = spans[s];
    uint8_t* base = nullptr;
    if (sp.dst_placement == 0u)      base = dst_target;
    else if (sp.dst_placement == 1u) base = dst_draft;
    else if (sp.dst_placement == 2u) base = dst_vision;
    else if (sp.dst_placement == 4u) base = dst_tmp;
    if (!base || sp.byte_len == 0) return;

    const uint8_t* src = bounce_in + sp.src_off;
    uint8_t*       dst = base + sp.dst_off;
    const size_t   len = static_cast<size_t>(sp.byte_len);
    const size_t   lane = static_cast<size_t>(threadIdx.x & 31);
    const uintptr_t bits = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | static_cast<uintptr_t>(len);

    if ((bits & 15u) == 0u) {
        const size_t n16 = len >> 4;
        const uint4* s16 = reinterpret_cast<const uint4*>(src);
        uint4*       d16 = reinterpret_cast<uint4*>(dst);
        for (size_t i = lane; i < n16; i += 32) d16[i] = s16[i];
    } else if ((bits & 7u) == 0u) {
        const size_t n8 = len >> 3;
        const uint2* s8 = reinterpret_cast<const uint2*>(src);
        uint2*       d8 = reinterpret_cast<uint2*>(dst);
        for (size_t i = lane; i < n8; i += 32) d8[i] = s8[i];
    } else if ((bits & 3u) == 0u) {
        const size_t n4 = len >> 2;
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        uint32_t*       d4 = reinterpret_cast<uint32_t*>(dst);
        for (size_t i = lane; i < n4; i += 32) d4[i] = s4[i];
    } else {
        for (size_t i = lane; i < len; i += 32) dst[i] = src[i];
    }
}

void weight_scatter_spans_sm89(
    const uint8_t* bounce_in,
    uint8_t* dst_target,
    uint8_t* dst_draft,
    uint8_t* dst_vision,
    uint8_t* dst_tmp,
    const WeightScatterSpan* d_spans,
    uint32_t num_spans,
    cudaStream_t stream
) {
    if (num_spans == 0) return;
    const uint32_t blocks = (num_spans + 7u) >> 3;
    weight_scatter_spans_k<<<blocks, 256, 0, stream>>>(
        bounce_in, dst_target, dst_draft, dst_vision, dst_tmp, d_spans, num_spans
    );
}

} // namespace magnon::sm89
