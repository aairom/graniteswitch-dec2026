// CPU-only tests for the shared expand math. Builds and runs on any machine with a C++17 compiler.
#include <cmath>
#include <cstdio>
#include <vector>

#include "gs/switched_expand.hpp"

static int g_failed = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);          \
            ++g_failed;                                                          \
        }                                                                        \
    } while (0)

namespace {

// Two adapters with different ranks (1 and 2), out_dim 2, three tokens: adapter 0, none, adapter 1.
struct Fixture {
    std::vector<int> rank{1, 2};
    std::vector<int> shrink_col{0, 1};            // adapter 0 -> column 0, adapter 1 -> columns 1..2
    std::vector<std::int64_t> b_offset{0, 2};     // B0 is [2,1] (2 floats), B1 is [2,2] (4 floats)
    std::vector<float> scale{1.0f, 0.5f};
    std::vector<float> b_data{2.f, 3.f,           // B0 rows: [2], [3]
                              1.f, 2.f, 3.f, 4.f};  // B1 rows: [1,2], [3,4]
    std::vector<float> shrink{10.f, 0.f, 0.f,     // token 0: adapter 0 uses 10
                              99.f, 99.f, 99.f,   // token 1: no adapter, must stay untouched
                              0.f, 5.f, 6.f};     // token 2: adapter 1 uses [5,6]
    std::vector<int> token_adapter{0, -1, 1};
    std::vector<float> out{1.f, 1.f, 7.f, 7.f, 0.f, 0.f};

    gs::ExpandArgs args() {
        gs::AdapterTable t{2, rank.data(), shrink_col.data(), b_offset.data(), scale.data()};
        return gs::ExpandArgs{3, 2, 3, shrink.data(), b_data.data(), t, token_adapter.data(), out.data()};
    }
};

bool close(float a, float b) { return std::fabs(a - b) < 1e-5f; }

void test_hand_computed_values() {
    Fixture f;
    gs::expand_reference(f.args());
    // token 0: 1 + 1.0 * (10*2) = 21 and 1 + 1.0 * (10*3) = 31
    CHECK(close(f.out[0], 21.f));
    CHECK(close(f.out[1], 31.f));
    // token 2: 0 + 0.5 * (5*1 + 6*2) = 8.5 and 0 + 0.5 * (5*3 + 6*4) = 19.5
    CHECK(close(f.out[4], 8.5f));
    CHECK(close(f.out[5], 19.5f));
}

void test_tokens_without_adapter_are_untouched() {
    Fixture f;
    gs::expand_reference(f.args());
    CHECK(close(f.out[2], 7.f));
    CHECK(close(f.out[3], 7.f));
}

void test_out_of_range_adapter_id_is_skipped() {
    Fixture f;
    f.token_adapter[0] = 5;  // not a loaded adapter
    gs::expand_reference(f.args());
    CHECK(close(f.out[0], 1.f));
    CHECK(close(f.out[1], 1.f));
}

void test_matches_naive_per_adapter_matmul() {
    Fixture f;
    std::vector<float> expected = f.out;
    // Independent naive implementation: loop adapters, then tokens, using explicit B(row, k) indexing.
    for (int a = 0; a < 2; ++a)
        for (int t = 0; t < 3; ++t) {
            if (f.token_adapter[t] != a) continue;
            for (int c = 0; c < 2; ++c) {
                float acc = 0.f;
                for (int k = 0; k < f.rank[a]; ++k)
                    acc += f.shrink[t * 3 + f.shrink_col[a] + k] * f.b_data[f.b_offset[a] + c * f.rank[a] + k];
                expected[t * 2 + c] += f.scale[a] * acc;
            }
        }
    gs::expand_reference(f.args());
    for (int i = 0; i < 6; ++i) CHECK(close(f.out[i], expected[i]));
}

void test_padding_to_max_rank_costs_more() {
    Fixture f;
    const auto useful = gs::count_macs(f.args(), false);
    const auto padded = gs::count_macs(f.args(), true);
    CHECK(useful == 2 * 1 + 2 * 2);   // token 0 at rank 1, token 2 at rank 2
    CHECK(padded == 2 * 2 + 2 * 2);   // both tokens padded to rank 2
    CHECK(padded > useful);
}

}  // namespace

int main() {
    test_hand_computed_values();
    test_tokens_without_adapter_are_untouched();
    test_out_of_range_adapter_id_is_skipped();
    test_matches_naive_per_adapter_matmul();
    test_padding_to_max_rank_costs_more();
    if (g_failed) {
        std::printf("%d check(s) failed\n", g_failed);
        return 1;
    }
    std::puts("reference_test: all checks passed");
    return 0;
}
