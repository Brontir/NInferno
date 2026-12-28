#include "ninferno/ops/layer_norm.h"
#include "ninferno/ops/add_bias.h"
#include "ninferno/ops/residual_add.h"
#include "ninferno/ops/vision_pos_embed.h"
#include "ops/norm_test_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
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
    std::vector<double> output(x.size());
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * kVisionWidth;
        double mean            = 0.0;
        for (std::int32_t column = 0; column < kVisionWidth; ++column) {
            mean += static_cast<double>(x[base + column]);
        }
        mean /= static_cast<double>(kVisionWidth);

        double squared_deviation = 0.0;
        for (std::int32_t column = 0; column < kVisionWidth; ++column) {
            const double centered = static_cast<double>(x[base + column]) - mean;
            squared_deviation += centered * centered;
        }
        const double inverse =
            1.0 / std::sqrt(squared_deviation / static_cast<double>(kVisionWidth) + kEps);
        for (std::int32_t column = 0; column < kVisionWidth; ++column) {
            output[base + column] = (static_cast<double>(x[base + column]) - mean) * inverse *
                                        static_cast<double>(weight[column]) +
                                    static_cast<double>(bias[column]);
        }
    }
    return output;
}

int run_case(const char* label, std::int32_t rows, std::uint32_t seed, bool near_constant = false,
             bool bf16x2_unaligned = false) {
    const std::size_t n = static_cast<std::size_t>(kVisionWidth) * rows;
    std::vector<float> x(n), weight(kVisionWidth), bias(kVisionWidth);
    fill_uniform(x, seed, -4.0F, 4.0F);
    fill_uniform(weight, seed + 1U, -1.5F, 1.5F);
    fill_uniform(bias, seed + 2U, -1.0F, 1.0F);
    if (near_constant) {
        for (std::int32_t row = 0; row < rows; ++row) {
            const std::size_t base = static_cast<std::size_t>(row) * kVisionWidth;
            for (std::int32_t column = 0; column < kVisionWidth; ++column) {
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

    Tensor tx(device_x.data, DType::BF16, {kVisionWidth, rows});
    Tensor tw(device_weight.data, DType::BF16, {kVisionWidth});
    Tensor tb(device_bias.data, DType::BF16, {kVisionWidth});
    Tensor tout(output_data, DType::BF16, {kVisionWidth, rows});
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

int check_patch(int d, int rows) {
    constexpr int table_rows = 25;
    const auto n             = std::size_t(d) * rows;
    const auto make          = [](int count, int seed) {
        std::vector<float> v(count);
        fill_uniform(v, seed, -2.f, 2.f);
        return norm::make_input(v, false);
    };
    auto x = make(n, 201), ref = make(n, 201), table = make(d * table_rows, 202), b = make(d, 203),
         w = make(d, 204), z = make(d, 205);
    std::vector<int> idx(4 * rows);
    std::vector<float> coeff(4 * rows);
    fill_uniform(coeff, 206, -.25f, 1.f);
    for (int i = 0; i < 4 * rows; ++i) idx[i] = (i * 7) % table_rows;
    auto indices = to_device_i32(idx), weights = to_device_f32(coeff);
    GuardedDeviceBuffer y(n * 2), o(n * 2);
    Tensor tx(x.data, DType::BF16, {d, rows}), tr(ref.data, DType::BF16, {d, rows});
    Tensor tab(table.data, DType::BF16, {d, table_rows}), ids(indices.p, DType::I32, {4, rows}),
        cf(weights.p, DType::FP32, {4, rows});
    Tensor tb(b.data, DType::BF16, {d}), tw(w.data, DType::BF16, {d}), tz(z.data, DType::BF16, {d});
    Tensor ty(y.data(), DType::BF16, {d, rows}), to(o.data(), DType::BF16, {d, rows});
    if (ops::try_patch_position_layer_norm(tx, tab, ids, cf, tb, tw, tz, kEps, tx, nullptr))
        return 1;
    const bool joined =
        ops::try_patch_position_layer_norm(tx, tab, ids, cf, tb, tw, tz, kEps, ty, nullptr);
    if (d == 1152 && rows < 256) return joined ? 1 : 0;
    if (!joined) return 1;
    ops::add_bias(tb, tr, nullptr);
    ops::vision_pos_embed_add(tab, ids, cf, tr, nullptr);
    ops::layer_norm(tr, tw, tz, kEps, to, nullptr);
    cuda_synchronize();
    if (from_device<std::uint16_t>(tx.data, n) != from_device<std::uint16_t>(tr.data, n) ||
        from_device<std::uint16_t>(ty.data, n) != from_device<std::uint16_t>(to.data, n)) {
        std::cerr << "vision patch update and norm mismatch at " << d << " x " << rows << '\n';
        return 1;
    }
    return y.verify_guards("vision patch normalized output") +
           norm::verify_preserved("table", table);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    for (int d : {768, 1024, 1152})
        for (int rows : {11, 64, 259}) failures += check_update(d, rows);
    for (int d : {768, 1024, 1152, 1280})
        for (int rows : {11, 255, 256, 576}) failures += check_patch(d, rows);
    failures += run_case("layer_norm vision [1152,1]", 1, 3101U);
    failures += run_case("layer_norm vision [1152,256]", 256, 3102U);
    failures += run_case("layer_norm vision [1152,4096]", 4096, 3103U);
    failures += run_case("layer_norm near-constant [1152,4]", 4, 3201U, true);

    // Alignment is not part of the public contract; this exercises the scalar fallback at the
    // registered width rather than adding a fictitious model shape.
    failures += run_case("layer_norm unaligned [1152,7]", 7, 3202U, false, true);

    std::cout << (failures ? "FAIL" : "OK") << " layer_norm correctness\n";
    return failures ? 1 : 0;
}
