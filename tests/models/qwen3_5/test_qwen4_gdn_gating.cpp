#include "core/device.h"
#include "models/qwen3_5/execution/qwen4.h"
#include "ops/op_tester.h"

#include <cmath>
#include <string>
#include <vector>

namespace {
using namespace ninferno;
using namespace ninferno::test;

int gating(int heads, int tokens) {
    const int n = heads * tokens;
    std::vector<float> ba(2 * n), scale(heads), bias(heads);
    fill_uniform(ba, 467, -7.F, 7.F);
    fill_uniform(scale, 469, -1.F, 1.F);
    fill_uniform(bias, 479, -1.F, 1.F);
    for (int t = 0; t < tokens; t += 17) {
        ba[2 * heads * t + heads]     = 24.F;
        ba[2 * heads * t + heads + 1] = -24.F;
    }
    round_to_bf16(ba);
    std::vector<double> g_ref(n), beta_ref(n);
    for (int i = 0; i < n; ++i) {
        const int h    = i % heads;
        const double a = double(ba[2 * i - h + heads]) + bias[h];
        const double b = ba[2 * i - h];
        g_ref[i]       = -std::exp(double(scale[h])) * (a > 20.0 ? a : std::log1p(std::exp(a)));
        beta_ref[i]    = 1.0 / (1.0 + std::exp(-b));
    }
    auto x = to_device_bf16(ba), log_scale = to_device_f32(scale), dt = to_device_f32(bias);
    DeviceBuffer dg(n * sizeof(float)), db(n * sizeof(float));
    Tensor g(dg.p, DType::FP32, {heads, tokens}), beta(db.p, DType::FP32, {heads, tokens});
    models::qwen3_5::execution::qwen4_gdn_gating(
        Tensor(x.p, DType::BF16, {2 * heads, tokens}), Tensor(log_scale.p, DType::FP32, {heads}),
        Tensor(dt.p, DType::FP32, {heads}), g, beta, nullptr);
    cuda_synchronize();
    const auto tag = std::to_string(heads) + "x" + std::to_string(tokens);
    constexpr PointwiseCriterion tolerance{1.e-7, 6.e-7};
    return verify_pointwise("Qwen4 g " + tag, from_device_f32(dg, n), g_ref, tolerance) +
           verify_pointwise("Qwen4 beta " + tag, from_device_f32(db, n), beta_ref, tolerance);
}
} // namespace

int main() {
    int failures = 0;
    for (int h : {16, 24, 32, 40, 48, 64, 96, 120, 128, 136}) {
        const int limit = (512 * ninferno::device_class().sms + h - 1) / h;
        for (int t : {1, 4096 / h, 4096 / h + 1, limit - 1, limit, limit + 1, 4097})
            if (t > 0) failures += gating(h, t);
    }
    return failures ? 1 : 0;
}
