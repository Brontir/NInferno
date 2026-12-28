#include "ops/linear/linear_test_common.h"

#include <array>
#include <exception>
#include <iostream>

namespace {
using namespace ninferno;
using namespace ninferno::test::linear;

struct Geometry {
    int n;
    int k;
};

// Both sides of the full two-column Q8 GEMV launch condition. The registered
// projections are outside the larger prefill sweep in test_q8_a16.cpp.
constexpr std::array kShapes{
    Geometry{1024, 4096},  Geometry{1024, 8192},  Geometry{1024, 10752}, Geometry{1024, 16384},
    Geometry{2816, 1024},  Geometry{2816, 5632},  Geometry{2816, 16896}, Geometry{4096, 1024},
    Geometry{5376, 1024},  Geometry{5376, 10752}, Geometry{6144, 2816},  Geometry{10240, 2816},
    Geometry{10240, 5376}, Geometry{11264, 2816}, Geometry{16384, 1024},
};

int conformance() {
    constexpr std::array calls{
        Invocation{1},
        Invocation{2, CallForm::Policy, ops::LinearPolicy::A16Only, true},
    };
    int failures = 0;
    for (const auto& [n, k] : kShapes) {
        const auto seed = static_cast<std::uint32_t>(n + 5 * k);
        failures += run_shape("q8_pair", ActivationCompute::A16, make_q8_g32_fp16_weight,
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
        std::cerr << "q8_pair: " << error.what() << '\n';
        return 1;
    }
}
