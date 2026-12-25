#pragma once

#include "magnon/runtime/prefill_segments.hpp"
#include "magnon/models/hy4_flash_model.hpp"

namespace magnon::runtime {

// Each request keeps its own projections, KV pages and recurrent state.
// Only routed experts see the concatenated rows. M <= 16 uses a separate
// small-token path, so keep those requests on the serial implementation.
inline constexpr int kHy4Group = 4;
inline constexpr int kHy4GroupRows = 512;

inline int hy4_prefill_group_size(const MagnonPrefillReq* reqs, int remaining, bool ragged = true) {
    constexpr int page = models::HY4_PAGE_SIZE;
    int n = 0, total = 0;
    for (; n < remaining && n < kHy4Group; ++n) {
        const auto& r = reqs[n];
        const int rows = r.num_new_tokens;
        if (rows <= 16 || rows > kHy4GroupRows - total ||
            (!ragged && (rows != 128 || !r.is_final_chunk)) ||
            !independent_cold_segment(reqs, n, page))
            break;
        total += rows;
    }
    return n == 0 && remaining > 0 ? 1 : n;
}

} // namespace magnon::runtime
