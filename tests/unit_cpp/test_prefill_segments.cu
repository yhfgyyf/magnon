#include "magnon/runtime/prefill_segments.hpp"

#include <cstdio>

int main() {
    using magnon::runtime::independent_cold_segment;
    int32_t tokens[16]{}, a[]{5, 2, 8}, b[]{1, 6, 0, 4};
    MagnonPrefillReq req[2]{};
    req[0].token_ids = req[1].token_ids = tokens;
    req[0].num_new_tokens = 12;
    req[1].num_new_tokens = 16;
    req[0].kv_page_indices = a;
    req[1].kv_page_indices = b;
    req[1].req_slot = 1;
    req[1].mamba_slot = 2;
    int failures = 0;
    auto check = [&](bool expected, int line) {
        if (independent_cold_segment(req, 1, 4) != expected) {
            std::fprintf(stderr, "segment eligibility failed at line %d\n", line);
            ++failures;
        }
    };
    check(true, __LINE__);
    b[3] = a[1];
    check(false, __LINE__);
    b[3] = 4;
    req[1].mamba_slot = 0;
    check(false, __LINE__);
    req[1].mamba_slot = 2;
    req[1].req_slot = 0;
    check(false, __LINE__);
    req[1].req_slot = 1;
    req[1].cached_prefix_len = 4;
    check(false, __LINE__);
    req[1].cached_prefix_len = 0;
    req[1].is_final_chunk = 1;
    check(false, __LINE__);
    req[0].is_final_chunk = 1;
    req[1].num_new_tokens = 15;
    check(true, __LINE__);
    req[0].is_final_chunk = req[1].is_final_chunk = 0;
    check(false, __LINE__);
    req[1].num_new_tokens = 16;
    req[1].positions_3d = tokens;
    check(false, __LINE__);
    req[1].positions_3d = nullptr;
    req[1].kv_page_indices = nullptr;
    check(false, __LINE__);
    return failures != 0;
}
