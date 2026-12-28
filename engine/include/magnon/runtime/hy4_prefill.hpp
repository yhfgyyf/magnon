#pragma once

#include "magnon/runtime/prefill_segments.hpp"
#include "magnon/models/hy4_flash_model.hpp"

#include <algorithm>
#include <cstdlib>

namespace magnon::runtime {

// Each request keeps its own projections, KV pages and recurrent state.
// Only routed experts see the concatenated rows. M <= 16 uses a separate
// small-token path, so keep those requests on the serial implementation.
// A group of n requests holds at most n * 128 rows. One segment never exceeds
// 512 rows, so each still fits a single attention tile.
inline constexpr int kHy4MaxGroup = 16;
inline constexpr int kHy4SegmentRows = 512;

// MAGNON_HY4_PREFILL_GROUP=2..16 sets the group size. MAGNON_HY4_PREFILL_4X128=1
// is the earlier spelling of 4. The scheduler reads the same two variables.
inline int hy4_prefill_group_limit(const char* group, const char* four) {
    if (group && *group) {
        const int n = std::atoi(group);
        return n < 2 ? 1 : std::min(n, kHy4MaxGroup);
    }
    return four && four[0] == '1' ? 4 : 1;
}

inline int hy4_prefill_group_size(const MagnonPrefillReq* reqs, int remaining, bool ragged = true,
                                  int limit = 4, int max_rows = kHy4MaxGroup * 128) {
    constexpr int page = models::HY4_PAGE_SIZE;
    const int row_cap = std::min(std::max(limit * 128, kHy4SegmentRows), max_rows);
    int n = 0, total = 0;
    for (; n < remaining && n < limit; ++n) {
        const auto& r = reqs[n];
        const int rows = r.num_new_tokens;
        if (rows <= 16 || rows > kHy4SegmentRows || rows > row_cap - total ||
            (!ragged && (rows != 128 || !r.is_final_chunk)) ||
            !independent_cold_segment(reqs, n, page))
            break;
        total += rows;
    }
    return n == 0 && remaining > 0 ? 1 : n;
}

} // namespace magnon::runtime
