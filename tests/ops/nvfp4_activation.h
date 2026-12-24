#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ninferno::test {
namespace nvfp4_activation {

// Round-to-nearest-even onto a sorted non-negative grid, saturating at its top: the host image of
// cvt.rn.satfinite to e2m1 and to e4m3.
inline float round_to_grid(float magnitude, const std::vector<float>& grid) {
    if (magnitude >= grid.back()) { return grid.back(); }
    const auto upper = std::lower_bound(grid.begin(), grid.end(), magnitude);
    if (*upper == magnitude || upper == grid.begin()) { return *upper; }
    const auto lower  = upper - 1;
    const float below = magnitude - *lower;
    const float above = *upper - magnitude;
    if (below != above) { return below < above ? *lower : *upper; }
    return ((lower - grid.begin()) % 2) == 0 ? *lower : *upper;
}

inline const std::vector<float>& e2m1_grid() {
    static const std::vector<float> grid{0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    return grid;
}

inline const std::vector<float>& e4m3_grid() {
    static const std::vector<float> grid = [] {
        std::vector<float> values;
        for (int exponent = 0; exponent < 16; ++exponent) {
            for (int mantissa = 0; mantissa < 8; ++mantissa) {
                if (exponent == 15 && mantissa == 7) { continue; } // NaN
                values.push_back(
                    exponent == 0
                        ? std::ldexp(static_cast<float>(mantissa) / 8.0F, -6)
                        : std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F, exponent - 7));
            }
        }
        return values;
    }();
    return grid;
}

} // namespace nvfp4_activation

// The activation as the NVFP4 W4A4 routes see it: every group of 16 quantized to e2m1 codes under
// an e4m3 block scale, as quantize_nvfp4_k16_bits does it, and decoded back. An oracle over these
// values and the logical weights differs from the kernel only by accumulation order and the
// epilogue's roundings, so it can hold an A4 route to an A16 bound. Value: float or double.
template <class Value>
std::vector<Value> nvfp4_a4_activation(const std::vector<Value>& activation,
                                       float input_scale_divisor) {
    using namespace nvfp4_activation;
    std::vector<Value> decoded(activation.size());
    for (std::size_t group = 0; group < activation.size(); group += 16) {
        float max_abs = 0.0F;
        for (std::size_t i = 0; i < 16; ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<float>(activation[group + i])));
        }
        const float scale = round_to_grid((input_scale_divisor * max_abs) / 6.0F, e4m3_grid());
        if (scale == 0.0F) { continue; }
        for (std::size_t i = 0; i < 16; ++i) {
            const auto value = static_cast<float>(activation[group + i]);
            const float code =
                round_to_grid(std::fabs((value * input_scale_divisor) / scale), e2m1_grid());
            decoded[group + i] = static_cast<Value>(
                std::copysign(static_cast<double>(code), static_cast<double>(value)) *
                static_cast<double>(scale) / static_cast<double>(input_scale_divisor));
        }
    }
    return decoded;
}

} // namespace ninferno::test
