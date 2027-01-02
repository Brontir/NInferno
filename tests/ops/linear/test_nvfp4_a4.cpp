#include "ops/linear/linear_test_common.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include <cmath>

#include <vector>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <utility>

namespace {

using namespace ninferno;
using namespace ninferno::test::linear;

// Each group spans the seven E2M1 rounding boundaries and both
// endpoints. Their products with an E4M3 scale are exactly BF16.
int check_a4_midpoints(int rows) {
    using namespace ninferno::test;
    constexpr int k          = 2112;
    const int n              = rows * k;
    constexpr float points[] = {0.25F, 0.75F, 1.25F, 1.75F, 2.5F, 3.5F, 5.0F, 6.0F};
    const auto scale         = [](int group) {
        const int bits = group % 126 + 1;
        const int e    = bits >> 3;
        return std::ldexp(static_cast<float>((bits & 7) + (e ? 8 : 0)), (e ? e : 1) - 10);
    };
    std::vector<float> x(n);
    for (int g = 0; g < n / 16; ++g) {
        for (int p = 0; p < 8; ++p) {
            x[16 * g + 2 * p]     = points[p] * scale(g);
            x[16 * g + 2 * p + 1] = -x[16 * g + 2 * p];
        }
    }
    auto input = to_device_bf16(x);
    Tensor activation(input.p, DType::BF16, {k, rows});
    DeviceBuffer codes(n / 2), scales(n / 16);
    const ops::detail::Nvfp4A4Workspace workspace{static_cast<std::uint8_t*>(codes.p),
                                                  static_cast<std::uint8_t*>(scales.p),
                                                  static_cast<std::size_t>(n / 16)};
    for (float multiplier : {std::nextafter(1.0F, 0.0F), 1.0F, std::nextafter(1.0F, 2.0F)}) {
        Weight w{};
        w.k                   = k;
        w.input_scale_divisor = multiplier;
        ops::detail::launch_nvfp4_a4_quantize(activation, w, workspace,
                                              ops::detail::Nvfp4ScaleLayout::RowMajor, nullptr);
        cuda_synchronize();
        const auto packed  = from_device<std::uint8_t>(codes, n / 2);
        const auto encoded = from_device<std::uint8_t>(scales, n / 16);
        for (int g = 0; g < n / 16; ++g) {
            for (int p = 0; p < 8; ++p) {
                const float value = (x[16 * g + 2 * p] * multiplier) / scale(g);
                const int code =
                    p + (p < 7 && (value > points[p] || (value == points[p] && (p & 1))));
                const int expected = code | ((code | 8) << 4);
                if (encoded[g] != g % 126 + 1 || packed[8 * g + p] != expected) {
                    std::cerr << "NVFP4 A4 midpoint mismatch, group " << g << " pair " << p << '\n';
                    return 1;
                }
            }
        }
    }
    return 0;
}

int run_nvfp4_a4() {
    std::vector<Invocation> invocations;
    for (int t :
         {1,   2,   3,   4,   5,   7,   8,   16,  17,  63,  64,   65,   95,   96,   97,   127, 128,
          129, 191, 192, 193, 383, 384, 385, 511, 512, 513, 1023, 1024, 1025, 1280, 1500, 2048}) {
        invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4});
    }
    for (int t : {63, 97, 193, 385, 1023, 1024})
        invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4, true});
    int failures = check_a4_midpoints(1) + check_a4_midpoints(17) + check_a4_midpoints(33);
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {14336, 5120, 719U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {16384, 5120, 721U, Comparison::Sampled, true, invocations});
    // These calls regenerate A4 codes/scales on graph replay and cover complete and partial tiles.
    const std::vector<Invocation> n34816_full{
        {1, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {4, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {8, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {32, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {33, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {64, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {65, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
        {128, CallForm::Policy, ops::LinearPolicy::AllowA4, true},
    };
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {34816, 5120, 722U, Comparison::Full, true, n34816_full});
    auto n34816_invocations = invocations;
    for (int t : {31, 32, 33, 34, 255, 256, 257, 511, 512, 513, 767, 768, 769})
        n34816_invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4, true});
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {34816, 5120, 722U, Comparison::Sampled, false, n34816_invocations});
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {5120, 6144, 723U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                          {5120, 17408, 725U, Comparison::Sampled, true, invocations});
    // Shapes no table lists: the generic call on the same tile (Qwen4-35B-A3B's, Muse Glimmer
    // 1.5's), and a K that ends inside a tile of activation scales.
    std::vector<Invocation> unlisted;
    for (int t : {17, 64, 127, 128, 129, 255, 256, 257, 1000, 1024, 4096})
        unlisted.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4, t % 2 == 1});
    for (const auto& [n, k] : std::initializer_list<std::pair<int, int>>{
             {12288, 2048}, {2048, 4096}, {2048, 512}, {39936, 6656}, {6656, 19968}, {3072, 2112}})
        failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                              {n, k, 727U, Comparison::Sampled, true, unlisted});
    return failures;
}

} // namespace

int main() {
    if (!ninferno::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures = run_nvfp4_a4();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4_A4 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4_A4 Linear: " << error.what() << '\n';
        return 1;
    }
}
