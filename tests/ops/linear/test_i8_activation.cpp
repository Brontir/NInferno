// Exercise the I8 product and inspect the activation it actually consumed.
// Decode the permutation by destination word and compare all stored planes
// against the quantization of the original BF16 values, including padding.
#include "core/device.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace g = ninferno::ops::detail::generic;

namespace {

int check(QType type, int bits, int tokens, int pitch) {
    constexpr int k = 4096, n = 64, groups = k / 64;
    const int ld     = k + pitch;
    const int padded = g::i8_padded_tokens(tokens);
    const auto host  = quantized_weight::make_patterned_weight(type, n, k, 1123U);
    GuardedDeviceBuffer weight(host.payload.size());
    weight.copy_from_host(host.payload.data(), weight.bytes());
    auto args = g::weight_args(host.device_weight(weight.data()));
    std::mt19937 rng(173U);
    std::vector<std::uint16_t> x(tokens * ld);
    for (auto& raw : x)
        raw = f32_to_bf16(static_cast<float>(static_cast<int>(rng() % 4097) - 2048) * 0x1p-10F);
    // A zero block, then exact half-integer ties.
    std::fill_n(x.begin(), 64, 0);
    x[64] = f32_to_bf16(127.0F);
    for (int i = 1; i < 64; ++i) x[64 + i] = f32_to_bf16(static_cast<float>(i) - 31.5F);
    GuardedDeviceBuffer input(x.size() * 2);
    input.copy_from_host(x.data(), input.bytes());
    GuardedDeviceBuffer codes(padded * k), scales(padded * groups * 4), sums(padded * groups * 4),
        out(tokens * n * 2);
    codes.fill(0x5d);
    scales.fill(0x5d);
    sums.fill(0x5d);
    args.x              = input.data();
    args.ldx            = ld;
    args.tokens         = tokens;
    args.rows           = n;
    args.out[0]         = out.data();
    args.segment_end[0] = n;
    args.ld[0]          = n;
    g::launch_i8(2, bits, g::Epilogue::Store, args, static_cast<std::int8_t*>(codes.data()),
                 static_cast<float*>(scales.data()), static_cast<int*>(sums.data()), nullptr);
    cuda_synchronize();
    std::vector<std::int8_t> expected_codes(padded * k);
    std::vector<float> expected_scales(padded * groups);
    std::vector<int> expected_sums(padded * groups);
    std::vector<double> ref, got;
    const auto y = from_device_bf16(out.data(), tokens * n);
    for (int t = 0; t < tokens; ++t) {
        std::vector<double> quantized(k);
        for (int group = 0; group < groups; ++group) {
            const int start = t * ld + 64 * group;
            float maximum   = 0;
            for (int i = 0; i < 64; ++i)
                maximum = std::max(maximum, std::abs(bf16_to_f32(x[start + i])));
            const float scale = maximum / 127.0F, inv = maximum > 0 ? 127.0F / maximum : 0;
            expected_scales[group * padded + t] = scale;
            for (int pos = 0; pos < 64; ++pos) {
                // Position 32j+16h+4u+i holds logical value 16u+8j+2i+h.
                const int index =
                    16 * ((pos / 4) % 4) + 8 * (pos / 32) + 2 * (pos % 4) + (pos / 16) % 2;
                const int q = std::clamp(
                    static_cast<int>(std::nearbyint(bf16_to_f32(x[start + index]) * inv)), -127,
                    127);
                expected_codes[t * k + 64 * group + pos] = static_cast<std::int8_t>(q);
                expected_sums[group * padded + t] += q;
                quantized[64 * group + index] = static_cast<double>(scale) * q;
            }
        }
        if (t == 0 || t == tokens - 1 || t == 256) {
            for (int i = 0; i < n; ++i) {
                double sum = 0;
                for (int j = 0; j < k; ++j)
                    sum += quantized_weight::logical_weight_fp64(host, i, j) * quantized[j];
                ref.push_back(sum);
                got.push_back(y[t * n + i]);
            }
        }
    }
    const auto name   = std::string("I8 Q") + std::to_string(bits) + " T" + std::to_string(tokens);
    const auto* label = name.c_str();
    return verify_exact(label, from_device<std::int8_t>(codes.data(), expected_codes.size()),
                        expected_codes) +
           verify_exact(label, from_device<float>(scales.data(), expected_scales.size()),
                        expected_scales) +
           verify_exact(label, from_device<int>(sums.data(), expected_sums.size()), expected_sums) +
           verify_reduction(name, got, ref,
                            linear::linear_criterion(linear::ActivationCompute::A16)) +
           input.verify_guards(label) + weight.verify_guards(label) + codes.verify_guards(label) +
           scales.verify_guards(label) + sums.verify_guards(label) + out.verify_guards(label);
}
} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    int device = 0;
    cudaDeviceProp info{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&info, device));
    if (info.major < 8) return 77;
    int errors = 0;
    errors += check(QType::Q4_G64_FP16, 4, 768, 0);
    errors += check(QType::Q4_G64_FP16, 4, 769, 8);
    errors += check(QType::Q5_G64_FP16, 5, 1024, 0);
    errors += check(QType::Q6_G64_FP16, 6, 1025, 8);
    std::cout << (errors ? "FAIL" : "OK") << " I8 activation\n";
    return errors ? 1 : 0;
}