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

// Decode G32 scales, including a split with no final K phase. The registered
// projections are outside the larger prefill sweep in test_q8_a16.cpp.
constexpr std::array kShapes{
    Geometry{1024, 5632},  Geometry{1024, 10752}, Geometry{2816, 5632},  Geometry{2816, 16896},
    Geometry{5376, 1024},  Geometry{5376, 10752}, Geometry{5376, 32256}, Geometry{6144, 2816},
    Geometry{10240, 2816}, Geometry{10240, 5376}, Geometry{11264, 2816}, Geometry{65536, 1024},
};

int conformance() {
    constexpr std::array calls{
        Invocation{1, CallForm::Policy, ops::LinearPolicy::A16Only, true},
    };
    int failures = 0;
    for (const auto& [n, k] : kShapes) {
        const auto seed = static_cast<std::uint32_t>(n + 5 * k);
        failures += run_shape("q8_decode_scales", ActivationCompute::A16, make_q8_g32_fp16_weight,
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
        std::cerr << "q8_decode_scales: " << error.what() << '\n';
        return 1;
    }
}
