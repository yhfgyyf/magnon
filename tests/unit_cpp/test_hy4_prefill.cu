#include "magnon/runtime/hy4_prefill.hpp"

#include <cstdio>

using namespace magnon::runtime;

int main() {
    constexpr int pages = 512 / magnon::models::HY4_PAGE_SIZE;
    int32_t ids[512] = {};
    int32_t kv[9][pages] = {};
    MagnonPrefillReq req[9] = {};
    for (int i = 0; i < 9; ++i) {
        auto& r = req[i];
        r.req_slot = 8 - i;
        r.mamba_slot = i;
        r.token_ids = ids;
        r.num_new_tokens = 128;
        r.is_final_chunk = 1;
        for (int j = 0; j < pages; ++j) kv[i][j] = i + 9 * j;
        r.kv_page_indices = kv[i];
    }

    int failures = 0;
    auto check = [&](int start, int n, int expected, int line, bool ragged = true) {
        int actual = hy4_prefill_group_size(req + start, n, ragged);
        if (actual != expected) {
            std::fprintf(stderr, "line %d expected %d, got %d\n", line, expected, actual);
            ++failures;
        }
    };
    for (int n = 0; n <= 9; ++n) check(0, n, n < 4 ? n : 4, __LINE__);
    check(4, 5, 4, __LINE__);
    check(8, 1, 1, __LINE__);
    check(0, 9, 4, __LINE__, false);

    auto check_limit = [&](const char* group, const char* four, int expected, int line) {
        int actual = hy4_prefill_group_limit(group, four);
        if (actual != expected) {
            std::fprintf(stderr, "line %d expected limit %d, got %d\n", line, expected, actual);
            ++failures;
        }
    };
    check_limit(nullptr, nullptr, 1, __LINE__);
    check_limit(nullptr, "0", 1, __LINE__);
    check_limit(nullptr, "1", 4, __LINE__);
    check_limit("", "1", 4, __LINE__);
    check_limit("16", nullptr, 16, __LINE__);
    check_limit("8", "1", 8, __LINE__);
    check_limit("0", "1", 1, __LINE__);
    check_limit("64", nullptr, kHy4MaxGroup, __LINE__);
    check_limit("x", nullptr, 1, __LINE__);

    // Larger groups scale the row limit, but never beyond the chunk workspace.
    auto check_group = [&](int limit, int max_rows, int expected, int line) {
        int actual = hy4_prefill_group_size(req, 9, true, limit, max_rows);
        if (actual != expected) {
            std::fprintf(stderr, "line %d expected %d, got %d\n", line, expected, actual);
            ++failures;
        }
    };
    check_group(8, 4096, 8, __LINE__);
    check_group(16, 4096, 9, __LINE__);
    check_group(16, 512, 4, __LINE__);
    check_group(2, 4096, 2, __LINE__);
    for (auto& r : req) r.num_new_tokens = 256;
    check_group(8, 4096, 4, __LINE__);
    check_group(16, 4096, 8, __LINE__);
    req[1].num_new_tokens = 513;
    check_group(16, 4096, 1, __LINE__);
    for (auto& r : req) r.num_new_tokens = 128;

    // Ragged groups keep the same 512-row limit as the original four 128s.
    req[2].num_new_tokens = 127;
    check(0, 9, 4, __LINE__);
    check(0, 9, 2, __LINE__, false);
    req[3].num_new_tokens = 129;
    check(0, 4, 4, __LINE__);
    req[3].num_new_tokens = 130;
    check(0, 4, 3, __LINE__);
    req[3].num_new_tokens = 128;
    req[2].num_new_tokens = 16;
    check(0, 9, 2, __LINE__);
    check(2, 7, 1, __LINE__);
    check(3, 6, 4, __LINE__);
    req[2].num_new_tokens = 17;
    check(0, 9, 4, __LINE__);
    req[2].num_new_tokens = 513;
    check(0, 9, 2, __LINE__);
    req[2].num_new_tokens = 128;
    for (int i = 0; i < 4; ++i) req[i].is_final_chunk = 0;
    check(0, 4, 4, __LINE__);
    check(0, 4, 1, __LINE__, false);
    req[2].num_new_tokens = 127;
    check(0, 4, 2, __LINE__);
    req[2].num_new_tokens = 128;
    for (int i = 0; i < 4; ++i) req[i].is_final_chunk = 1;

    const auto clean = req[1];
    auto serial = [&](int line) {
        check(0, 4, 1, line);
        req[1] = clean;
    };
    req[1].cached_prefix_len = 16;
    serial(__LINE__);
    req[1].is_final_chunk = 0;
    serial(__LINE__);
    req[1].positions_3d = ids;
    serial(__LINE__);
    req[1].num_vision_tokens = 1;
    serial(__LINE__);
    req[1].token_ids = nullptr;
    serial(__LINE__);
    req[1].kv_page_indices = nullptr;
    serial(__LINE__);
    req[1].req_slot = req[0].req_slot;
    serial(__LINE__);
    req[1].mamba_slot = req[0].mamba_slot;
    serial(__LINE__);
    req[3].num_new_tokens = 113;
    kv[3][7] = kv[1][0];  // overlap in the final partial page
    check(0, 4, 3, __LINE__);
    return failures != 0;
}
