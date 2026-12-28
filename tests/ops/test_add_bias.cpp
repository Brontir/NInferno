#include "ninferno/ops/add_bias.h"
#include "ops/op_tester.h"
#include "ops/oracle.h"

#include <cmath>

#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr PointwiseCriterion add_bias_bf16_criterion() {
    return {/*absolute*/ 0.0, /*relative*/ 3.95e-3};
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        bits[index] = f32_to_bf16(values[index]);
    }
    return bits;
}

std::vector<double> add_bias_oracle(const std::vector<float>& bias,
                                    const std::vector<float>& input) {
    std::vector<double> expected(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
        expected[index] =
            static_cast<double>(input[index]) + static_cast<double>(bias[index % bias.size()]);
    }
    return expected;
}

int run_case(const char* label, std::int32_t rows, std::int32_t columns, std::uint32_t seed) {
    const std::size_t count = static_cast<std::size_t>(rows) * columns;
    std::vector<float> bias(rows), input(count);
    fill_uniform(bias, seed, -2.0f, 2.0f);
    fill_uniform(input, seed + 1, -8.0f, 8.0f);
    round_to_bf16(bias);
    round_to_bf16(input);

    const auto expected   = add_bias_oracle(bias, input);
    const auto bias_bits  = encode_bf16(bias);
    const auto input_bits = encode_bf16(input);
    GuardedDeviceBuffer device_bias(bias_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_input(input_bits.size() * sizeof(std::uint16_t));
    device_bias.copy_from_host(bias_bits.data(), device_bias.bytes());
    device_input.copy_from_host(input_bits.data(), device_input.bytes());

    Tensor bias_tensor(device_bias.data(), DType::BF16, {rows});
    Tensor input_tensor(device_input.data(), DType::BF16, {rows, columns});
    ops::add_bias(bias_tensor, input_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device_input.data(), count), expected,
                                    add_bias_bf16_criterion());
    failures +=
        verify_exact("add_bias bias unchanged",
                     from_device<std::uint16_t>(device_bias.data(), bias_bits.size()), bias_bits);
    failures += device_bias.verify_guards("add_bias bias");
    failures += device_input.verify_guards("add_bias input");
    return failures;
}

int run_fused(int rows, int columns, int offset) {
    const std::size_t n = static_cast<std::size_t>(rows) * columns;
    const auto bias     = random_bf16_values(rows, 413u, -2.0f, 2.0f);
    const auto y        = random_bf16_values(n, 414u, -4.0f, 4.0f);
    const auto x        = random_bf16_values(n + offset, 415u, -8.0f, 8.0f);
    const auto bb = encode_bf16(bias), yb = encode_bf16(y), xb = encode_bf16(x);
    GuardedDeviceBuffer db(bb.size() * 2), dy(yb.size() * 2), dx(xb.size() * 2);
    db.copy_from_host(bb.data(), db.bytes());
    dy.copy_from_host(yb.data(), dy.bytes());
    Tensor tb(db.data(), DType::BF16, {rows});
    Tensor ty(dy.data(), DType::BF16, {rows, columns});
    auto* out = static_cast<std::uint16_t*>(dx.data()) + offset;
    Tensor tx(out, DType::BF16, {rows, columns});

    // The projected bias sum is itself a represented BF16 activation in
    // both contracts. Leave the final operation and output comparison in FP64.
    auto biased = [&](std::size_t i, float value) {
        return static_cast<double>(bf16_to_f32(f32_to_bf16(value + bias[i % rows])));
    };
    int failures = 0;
    std::vector<double> reference(n);
    dx.copy_from_host(xb.data(), dx.bytes());
    ops::add_bias_residual(tb, ty, tx, nullptr);
    cuda_synchronize();
    for (std::size_t i = 0; i < n; ++i) {
        reference[i] = static_cast<double>(x[i + offset]) + biased(i, y[i]);
    }
    failures += verify_pointwise("add_bias_residual", from_device_bf16(out, n), reference,
                                 add_bias_bf16_criterion());
    failures += verify_exact("projected unchanged", from_device<std::uint16_t>(dy.data(), n), yb);
    if (offset && from_device<std::uint16_t>(dx.data(), 1)[0] != xb[0]) { ++failures; }
    for (const auto mode : {ops::GeluMode::Tanh, ops::GeluMode::Exact}) {
        dx.copy_from_host(xb.data(), dx.bytes());
        ops::add_bias_gelu(tb, tx, mode, nullptr);
        cuda_synchronize();
        for (std::size_t i = 0; i < n; ++i) {
            const double z = biased(i, x[i + offset]);
            reference[i]   = mode == ops::GeluMode::Tanh
                                 ? gelu_tanh_oracle(z)
                                 : 0.5 * z * (1.0 + std::erf(z / std::sqrt(2.0)));
        }
        failures += verify_pointwise("add_bias_gelu", from_device_bf16(out, n), reference,
                                     PointwiseCriterion{2.0e-6, 4.05e-3});
        if (offset && from_device<std::uint16_t>(dx.data(), 1)[0] != xb[0]) { ++failures; }
    }
    failures +=
        verify_exact("fused bias unchanged", from_device<std::uint16_t>(db.data(), rows), bb);
    failures += db.verify_guards("bias");
    failures += dy.verify_guards("projected");
    failures += dx.verify_guards("output");
    try {
        ops::add_bias_residual(tb, tx, tx, nullptr);
        ++failures;
    } catch (const std::invalid_argument&) {}
    try {
        Tensor alias(out, DType::BF16, {rows});
        ops::add_bias_gelu(alias, tx, ops::GeluMode::Exact, nullptr);
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case("add_bias [1152,1]", 1152, 1, 101u);
    failures += run_case("add_bias [3456,64]", 3456, 64, 201u);
    failures += run_case("add_bias [4304,257]", 4304, 257, 301u);
    failures += run_fused(1152, 64, 0);
    failures += run_fused(4304, 17, 0);
    failures += run_fused(4608, 8, 0);
    failures += run_fused(1032, 11, 1);
    failures += run_fused(259, 3, 0);
    failures += run_fused(8, 65536, 0);
    std::cout << (failures ? "FAIL" : "OK") << " add_bias\n";
    return failures ? 1 : 0;
}
