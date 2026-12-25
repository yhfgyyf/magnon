#pragma once

#include "magnon/c_api.h"

namespace magnon::runtime {

// A cold segment writes all its pages. Previous segments have already
// passed the same check. Cached prefixes need a separate read/write split.
inline bool independent_cold_segment(const MagnonPrefillReq* reqs, int index, int page) {
    const auto& r = reqs[index];
    if (r.num_new_tokens <= 0 || r.cached_prefix_len || !r.token_ids || !r.kv_page_indices ||
        r.positions_3d || r.vision_embeds_bf16 || r.num_vision_tokens ||
        r.is_final_chunk != reqs[0].is_final_chunk || (!r.is_final_chunk && r.num_new_tokens % page))
        return false;
    for (int j = 0; j < index; ++j) {
        const auto& prev = reqs[j];
        if (prev.req_slot == r.req_slot || prev.mamba_slot == r.mamba_slot) return false;
        for (int p = 0; p * page < prev.num_new_tokens; ++p)
            for (int q = 0; q * page < r.num_new_tokens; ++q)
                if (prev.kv_page_indices[p] == r.kv_page_indices[q]) return false;
    }
    return true;
}

} // namespace magnon::runtime
