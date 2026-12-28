#include "ops/linear/linear_test_common.h"

#include <array>
#include <exception>
#include <iostream>
#include <vector>

namespace {
using namespace ninferno;
using namespace ninferno::test::linear;

struct Geometry {
    int n;
    int k;
    int contiguous;
    int last_multiple;
};

// The registered R8T4 selectors that use more than one tile. After the
// contiguous prefix only complete tiles up to last_multiple reach R8T4.
constexpr std::array kShapes{
    Geometry{12288, 2048, 16, 16}, Geometry{9216, 2048, 13, 12}, Geometry{2048, 4608, 14, 32},
    Geometry{4608, 4608, 8, 12},   Geometry{2816, 2112, 24, 24},
};

int conformance() {
    int failures = 0;
    for (const auto& [n, k, contiguous, last_multiple] : kShapes) {
        std::vector<Invocation> calls;
        for (int t = 1; t <= contiguous || t <= last_multiple; ++t) {
            if (t <= contiguous || t % 4 == 0) {
                const bool replay = t >= 5 && t <= 8;
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, replay});
            }
        }
        const auto seed = static_cast<std::uint32_t>(n + 11 * k);
        failures += run_shape("q8_multi_tile", ActivationCompute::A16, make_q8_g32_fp16_weight,
                              {n, k, seed, Comparison::Full, true, calls});
    }
    return failures;
}
} // namespace

int main() {
    if (!ninferno::test::linear::cuda_available()) return 77;
    try {
        return conformance() == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "q8_multi_tile: " << error.what() << '\n';
        return 1;
    }
}
