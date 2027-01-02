#include "ninferno/ops/layer_norm.h"
#include "ninferno/ops/add_bias.h"
#include "ninferno/ops/residual_add.h"
#include "ops/norm_test_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr std::int32_t kVisionWidth = 1152;
constexpr float kEps                = 1.0e-6F;

constexpr ReductionCriterion layer_norm_bf16_criterion() {
    return {/*relative_l2*/ 1.9e-3, /*gross_absolute*/ 2.0e-4,
            /*gross_relative_to_max_reference*/ 2.7e-3};
}

std::vector<double> layer_norm_oracle(const std::vector<float>& x, const std::vector<float>& weight,
                                      const std::vector<float>& bias, std::int32_t rows) {
    const auto width = static_cast<std::int32_t>(weight.size());
    std::vector<double> output(x.size());
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * width;
        double mean            = 0.0;
        for (std::int32_t column = 0; column < width; ++column) {
            mean += static_cast<double>(x[base + column]);
        }
        mean /= static_cast<double>(width);

        double squared_deviation = 0.0;
        for (std::int32_t column = 0; column < width; ++column) {
            const double centered = static_cast<double>(x[base + column]) - mean;
            squared_deviation += centered * centered;
        }
        const double inverse =
            1.0 / std::sqrt(squared_deviation / static_cast<double>(width) + kEps);
        for (std::int32_t column = 0; column < width; ++column) {
            output[base + column] = (static_cast<double>(x[base + column]) - mean) * inverse *
                                        static_cast<double>(weight[column]) +
                                    static_cast<double>(bias[column]);
        }
    }
    return output;
}

int run_case(const char* label, std::int32_t rows, std::uint32_t seed, bool near_constant = false,
             bool bf16x2_unaligned = false, std::int32_t width = kVisionWidth) {
    const std::size_t n = static_cast<std::size_t>(width) * rows;
    std::vector<float> x(n), weight(width), bias(width);
    fill_uniform(x, seed, -4.0F, 4.0F);
    fill_uniform(weight, seed + 1U, -1.5F, 1.5F);
    fill_uniform(bias, seed + 2U, -1.0F, 1.0F);
    if (near_constant) {
        for (std::int32_t row = 0; row < rows; ++row) {
            const std::size_t base = static_cast<std::size_t>(row) * width;
            for (std::int32_t column = 0; column < width; ++column) {
                x[base + column] = 1.0F + static_cast<float>((column % 5) - 2) / 128.0F;
            }
        }
    }
    round_to_bf16(x);
    round_to_bf16(weight);
    round_to_bf16(bias);
    const std::vector<double> reference = layer_norm_oracle(x, weight, bias, rows);

    norm::DeviceInput device_x      = norm::make_input(x, bf16x2_unaligned);
    norm::DeviceInput device_weight = norm::make_input(weight, bf16x2_unaligned);
    norm::DeviceInput device_bias   = norm::make_input(bias, bf16x2_unaligned);
    const std::size_t leading       = bf16x2_unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + n * sizeof(std::uint16_t));
    output.fill(0xff);
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    Tensor tx(device_x.data, DType::BF16, {width, rows});
    Tensor tw(device_weight.data, DType::BF16, {width});
    Tensor tb(device_bias.data, DType::BF16, {width});
    Tensor tout(output_data, DType::BF16, {width, rows});
    ops::layer_norm(tx, tw, tb, kEps, tout, nullptr);
    cuda_synchronize();

    int failures = verify_reduction(label, from_device_bf16(output_data, n), reference,
                                    layer_norm_bf16_criterion());
    failures +=
        norm::verify_output_storage(std::string(label) + " output", output, bf16x2_unaligned);
    failures += norm::verify_preserved(std::string(label) + " preserves x", device_x);
    failures += norm::verify_preserved(std::string(label) + " preserves weight", device_weight);
    failures += norm::verify_preserved(std::string(label) + " preserves bias", device_bias);
    return failures;
}

int test_unshifted(int width, int rows) {
    const auto n = std::size_t(width) * rows;
    std::vector<float> x(n), weight(width), bias(width, 0.0F);
    fill_uniform(x, 1011 + rows, -4.0F, 4.0F);
    fill_uniform(weight, 1013 + width, -1.5F, 1.5F);
    weight[0] = -0.0F;
    weight[1] = 0.0F;
    round_to_bf16(x);
    round_to_bf16(weight);
    const auto dx = norm::make_input(x, false), dw = norm::make_input(weight, false);
    const auto db = norm::make_input(bias, false);
    GuardedDeviceBuffer a(n * 2), b(n * 2);
    Tensor tx(dx.data, DType::BF16, {width, rows}), tw(dw.data, DType::BF16, {width});
    Tensor ta(a.data(), DType::BF16, {width, rows}), tb(b.data(), DType::BF16, {width, rows});
    const Tensor shift(db.data, DType::BF16, {width});
    if (ops::try_layer_norm_unshifted(tx, tw, kEps, tx, nullptr) ||
        ops::try_layer_norm_unshifted(tx, tw, 0.0F, tb, nullptr)) {
        return 1;
    }
    const bool ok = ops::try_layer_norm_unshifted(tx, tw, kEps, tb, nullptr);
    if (width % 128 != 0 || rows > 16) { return ok ? 1 : 0; }
    if (!ok) { return 1; }
    ops::layer_norm(tx, tw, shift, kEps, ta, nullptr);
    cuda_synchronize();
    auto actual          = from_device_bf16(tb.data, n);
    const auto reference = from_device_bf16(ta.data, n);
    if (std::memcmp(actual.data(), reference.data(), n * sizeof(float)) != 0) { return 1; }
    std::vector<double> oracle;
    for (int row = 0; row < rows; row++) {
        double sum = 0, squares = 0;
        for (int i = 0; i < width; ++i) {
            const double v = x[row * width + i];
            sum += v;
            squares += v * v;
        }
        const double mean = sum / width,
                     inv  = 1.0 / std::sqrt(squares / width - mean * mean + kEps);
        for (int i = 0; i < width; ++i) {
            oracle.push_back((x[row * width + i] - mean) * inv * weight[i]);
        }
    }
    return verify_reduction("unshifted layer norm", actual, oracle, layer_norm_bf16_criterion()) +
           norm::verify_output_storage("unshifted output", b, false) +
           norm::verify_preserved("unshifted input", dx) +
           norm::verify_preserved("unshifted weight", dw);
}

int check_update(int d, int rows) {
    const auto n    = std::size_t(d) * rows;
    const auto make = [](int count, int seed) {
        std::vector<float> v(count);
        fill_uniform(v, seed, -2.f, 2.f);
        round_to_bf16(v);
        return norm::make_input(v, false);
    };
    auto x = make(n, 1001), ref = make(n, 1001), p = make(n, 1002), q = make(n, 1002);
    auto b = make(d, 1003), w = make(d, 1004), z = make(d, 1005);
    GuardedDeviceBuffer y(n * 2), o(n * 2);
    Tensor tx(x.data, DType::BF16, {d, rows}), tr(ref.data, DType::BF16, {d, rows});
    Tensor tp(p.data, DType::BF16, {d, rows}), tq(q.data, DType::BF16, {d, rows});
    Tensor tb(b.data, DType::BF16, {d}), tw(w.data, DType::BF16, {d}), tz(z.data, DType::BF16, {d});
    Tensor ty(y.data(), DType::BF16, {d, rows}), to(o.data(), DType::BF16, {d, rows});
    if (ops::try_bias_residual_layer_norm(tx, tp, tb, tw, tz, kEps, tp, nullptr)) return 1;
    const bool joined = ops::try_bias_residual_layer_norm(tx, tp, tb, tw, tz, kEps, ty, nullptr);
    if (!joined) return d == 1152 && rows < 64 ? 0 : 1;
    ops::add_bias(tb, tq, nullptr);
    ops::residual_add(tq, tr, nullptr);
    ops::layer_norm(tr, tw, tz, kEps, to, nullptr);
    cuda_synchronize();
    if (from_device<std::uint16_t>(tx.data, n) != from_device<std::uint16_t>(tr.data, n) ||
        from_device<std::uint16_t>(ty.data, n) != from_device<std::uint16_t>(to.data, n)) {
        std::cerr << "vision bias residual norm mismatch at " << d << " x " << rows << '\n';
        return 1;
    }
    return y.verify_guards("vision normalized output") + norm::verify_preserved("projection", p);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    // Check both register budgets and the last partial stripe at
    // every supported width against a separate zero-bias LayerNorm.
    for (int width = 2048; width <= 8192; width += 128) { failures += test_unshifted(width, 16); }
    for (const int width : {2048, 2176, 2304, 2688, 4096, 4608, 5376, 8192, 8193}) {
        for (const int rows : {1, 7, 17}) { failures += test_unshifted(width, rows); }
    }

    for (int d : {768, 1024, 1152})
        for (int rows : {1, 11, 64, 259, 1024}) failures += check_update(d, rows);
    failures += run_case("layer_norm vision [1152,1]", 1, 3101U);
    failures += run_case("layer_norm vision [1152,256]", 256, 3102U);
    failures += run_case("layer_norm vision [1152,4096]", 4096, 3103U);
    failures += run_case("layer_norm near-constant [1152,4]", 4, 3201U, true);

    // Alignment is not part of the public contract; this exercises the scalar fallback at the
    // registered width rather than adding a fictitious model shape.
    failures += run_case("layer_norm unaligned [1152,7]", 7, 3202U, false, true);

    // Shifted affine rows, half stripes, both register budgets and the upper boundary.
    for (const int width : {128, 384, 768, 896, 1280, 1664, 1920, 2048, 2176}) {
        const auto label = "layer_norm affine " + std::to_string(width);
        failures += run_case(label.c_str(), 127, 3781U + width, false, true, width);
    }

    // Check equal-count and ragged trees, including both sides of the exact count bound.
    for (const int width : {31, 32, 1024, 1185, 2688, 4608, 8192, 8224}) {
        const std::string label = "layer_norm general width " + std::to_string(width);
        failures += run_case(label.c_str(), 17, 3203U + width, false, false, width);
    }

    std::cout << (failures ? "FAIL" : "OK") << " layer_norm correctness\n";
    return failures ? 1 : 0;
}
