// The A16 fallback sees rows that do not satisfy the tiled path's alignment
// or K step. Check its output against independent packed-weight decoders.
#include "core/format_facts.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
namespace g = ninferno::ops::detail::generic;

namespace {

int check(QType type, int k, int tokens, g::Epilogue epilogue, bool gelu, bool relu2) {
    constexpr int n    = 17;
    constexpr int rows = 2 * n + 3;
    quantized_weight::PackedWeight host;
    std::vector<std::uint16_t> dense;
    if (type == QType::BF16) {
        dense = linear::make_linear_activation(k, rows, 91U, linear::ActivationCompute::A16);
    } else {
        quantized_weight::PatternedWeightOptions options;
        if (type == QType::NVFP4) {
            options.weight_scale_divisor = 2.0F;
            options.input_scale_divisor  = 1.0F;
        }
        host = quantized_weight::make_patterned_weight(type, rows, k, 91U, options);
    }
    GuardedDeviceBuffer weights(dense.empty() ? host.payload.size() : dense.size() * 2);
    g::GemmArgs a;
    if (dense.empty()) {
        weights.copy_from_host(host.payload.data(), weights.bytes());
        a = g::weight_args(host.device_weight(weights.data()));
    } else {
        weights.copy_from_host(dense.data(), weights.bytes());
        a.codes = static_cast<const std::uint8_t*>(weights.data());
        a.k     = k;
    }
    // A one-element offset rules out 16-byte vector loads on the activation.
    auto x = linear::make_linear_activation(k, tokens, 151U, linear::ActivationCompute::A16);
    x.insert(x.begin(), 0);
    GuardedDeviceBuffer input(x.size() * 2);
    input.copy_from_host(x.data(), input.bytes());
    a.x              = static_cast<const std::uint16_t*>(input.data()) + 1;
    a.ldx            = k;
    a.tokens         = tokens;
    a.rows           = n;
    a.row_begin      = 3;
    a.gelu_gate      = gelu;
    a.relu2          = relu2;
    a.up_offset      = n;
    a.ld[0]          = n;
    a.segment_end[0] = n;
    auto residual = linear::make_linear_activation(n, tokens, 71U, linear::ActivationCompute::A16);
    GuardedDeviceBuffer out(residual.size() * 2);
    out.copy_from_host(residual.data(), out.bytes());
    a.out[0]      = out.data();
    const auto& f = format_facts(type);
    g::launch_scalar(*f.codec, epilogue, a, nullptr);
    cuda_synchronize();
    std::vector<double> ref(residual.size());
    for (int t = 0; t < tokens; ++t) {
        const auto dot = [&](int row) {
            double sum = 0;
            for (int j = 0; j < k; ++j) {
                const double w = dense.empty() ? quantized_weight::logical_weight_fp64(host, row, j)
                                               : bf16_to_f32(dense[row * k + j]);
                sum += w * bf16_to_f32(x[1 + t * k + j]);
            }
            return sum;
        };
        for (int i = 0; i < n; ++i) {
            double v = dot(3 + i);
            if (epilogue == g::Epilogue::SwiGlu) {
                const double z = gelu ? 1.5957691216057307 * (v + 0.044715 * v * v * v) : v;
                v              = v / (1.0 + std::exp(-z)) * dot(3 + n + i);
            } else if (epilogue == g::Epilogue::AddResidual)
                v += bf16_to_f32(residual[t * n + i]);
            else if (relu2)
                v = v > 0 ? v * v : 0;
            ref[t * n + i] = v;
        }
    }
    const auto name =
        std::string(f.name) + " K" + std::to_string(k) + " T" + std::to_string(tokens);
    return verify_reduction(name, from_device_bf16(out.data(), ref.size()), ref,
                            linear::linear_criterion(linear::ActivationCompute::A16)) +
           input.verify_guards(name) + weights.verify_guards(name) + out.verify_guards(name);
}

} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    int errors = 0;
    for (const auto& f : kFormatFacts) {
        if (!f.codec) continue;
        errors += check(f.q, 2816, 1, g::Epilogue::Store, false, false);
        errors += check(f.q, 768, 3, g::Epilogue::AddResidual, false, false);
        errors += check(f.q, 2048, 2, g::Epilogue::SwiGlu, false, false);
        errors += check(f.q, 768, 4, g::Epilogue::SwiGlu, true, false);
        errors += check(f.q, 768, 8, g::Epilogue::Store, false, true);
    }
    for (auto q : {QType::BF16, QType::Q3_G64_FP16, QType::Q3_G128_FP16, QType::Q4_G64_FP16,
                   QType::Q5_G64_FP16, QType::Q6_G64_FP16, QType::Q8_G32_FP16}) {
        errors += check(q, 131, 3, g::Epilogue::Store, false, false);
        errors += check(q, 4097, 2, g::Epilogue::SwiGlu, false, false);
    }
    std::cout << (errors ? "FAIL" : "OK") << " generic scalar projection\n";
    return errors ? 1 : 0;
}
