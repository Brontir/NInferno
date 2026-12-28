#include "ninferno/ops/rmsnorm.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {
constexpr float eps = 1.e-6F;
constexpr ReductionCriterion limit{1.85e-3, 1.e-5, 3.95e-3};

std::vector<double> oracle(const std::vector<float>& x, const std::vector<float>& weight, int d,
                           int t) {
    std::vector<double> ref(x.size());
    for (int row = 0; row < t; ++row) {
        double sum = 0;
        for (int i = 0; i < d; ++i) {
            const double v = x[row * d + i];
            sum += v * v;
        }
        const double inv = 1 / std::sqrt(sum / d + eps);
        for (int i = 0; i < d; ++i) ref[row * d + i] = x[row * d + i] * inv * weight[i];
    }
    return ref;
}

std::vector<float> seeded(int n, int seed) {
    std::vector<float> v(n);
    fill_uniform(v, seed, -1.5F, 1.5F);
    round_to_bf16(v);
    return v;
}

int check(int d, int t) {
    const int n  = d * t;
    const auto x = seeded(n, 3), y = seeded(n, 7), w = seeded(d, 11), v = seeded(d, 13);
    auto dx = to_device_bf16(x), dy = to_device_bf16(y), dw = to_device_bf16(w),
         dv = to_device_bf16(v);
    Tensor a(dx.p, DType::BF16, {d, t}), b(dy.p, DType::BF16, {d, t});
    const Tensor wa(dw.p, DType::BF16, {d}), wb(dv.p, DType::BF16, {d});
    GuardedDeviceBuffer packed(2 * n * sizeof(std::uint16_t));
    Tensor out(packed.data(), DType::BF16, {2 * d, t});
    packed.fill(0xff);
    Tensor alias(out.data, DType::BF16, {d, t});
    if (ops::try_rmsnorm_concat(alias, wa, b, wb, eps, out, nullptr) ||
        ops::try_rmsnorm_concat(a, wa, b, wb, 0.f, out, nullptr))
        return 1;
    if (!ops::try_rmsnorm_concat(a, wa, b, wb, eps, out, nullptr)) return 1;
    cuda_synchronize();
    const auto ref_a = oracle(x, w, d, t), ref_b = oracle(y, v, d, t);
    std::vector<double> expected(2 * n);
    for (int row = 0; row < t; ++row) {
        std::copy_n(ref_a.begin() + row * d, d, expected.begin() + 2 * row * d);
        std::copy_n(ref_b.begin() + row * d, d, expected.begin() + (2 * row + 1) * d);
    }
    int failures = packed.verify_guards("concat");
    failures += verify_reduction("concat", from_device_bf16(out.data, 2 * n), expected, limit);
    GuardedDeviceBuffer left(n * 2), right(n * 2);
    Tensor l(left.data(), DType::BF16, {d, t}), r(right.data(), DType::BF16, {d, t});
    if (ops::try_rmsnorm_dual(a, wa, wb, eps, l, l, nullptr) ||
        ops::try_rmsnorm_dual(a, wa, wb, eps, l, a, nullptr))
        return 1;
    if (!ops::try_rmsnorm_dual(a, wa, wb, eps, l, r, nullptr)) return 1;
    cuda_synchronize();
    failures += left.verify_guards("dual left") + right.verify_guards("dual right");
    failures += verify_reduction("dual left", from_device_bf16(l.data, n), ref_a, limit);
    failures +=
        verify_reduction("dual right", from_device_bf16(r.data, n), oracle(x, v, d, t), limit);
    const Tensor inputs[3] = {a, b, a}, weights[3] = {wa, wb, wb};
    Tensor results[3] = {l, r, l};
    if (ops::try_rmsnorm_three(inputs, weights, eps, results, nullptr)) return 1;
    results[2] = alias;
    if (!ops::try_rmsnorm_three(inputs, weights, eps, results, nullptr)) return 1;
    cuda_synchronize();
    failures += verify_reduction("three first", from_device_bf16(l.data, n), ref_a, limit);
    failures += verify_reduction("three second", from_device_bf16(r.data, n), ref_b, limit);
    failures +=
        verify_reduction("three third", from_device_bf16(alias.data, n), oracle(x, v, d, t), limit);
    const Tensor shared[3] = {a, a, a};
    if (!ops::try_rmsnorm_three(shared, weights, eps, results, nullptr)) return 1;
    cuda_synchronize();
    failures += verify_reduction("shared first", from_device_bf16(l.data, n), ref_a, limit);
    failures +=
        verify_reduction("shared second", from_device_bf16(r.data, n), oracle(x, v, d, t), limit);
    failures += verify_reduction("shared third", from_device_bf16(alias.data, n),
                                 oracle(x, v, d, t), limit);
    // Sum in FP32, round to BF16, then run the independent reference norm.
    if (ops::try_rmsnorm_add_inplace(a, a, wa, eps, nullptr)) return 1;
    if (!ops::try_rmsnorm_add_inplace(a, b, wa, eps, nullptr)) return 1;
    cuda_synchronize();
    std::vector<float> z(n);
    for (int i = 0; i < n; ++i) z[i] = x[i] + y[i];
    round_to_bf16(z);
    failures += verify_reduction("rounded residual", from_device_bf16(a.data, n),
                                 oracle(z, w, d, t), limit);
    return failures;
}
} // namespace

int main() {
    int failures = 0;
    for (int d : {512, 514, 2048, 2304, 2688, 3072, 3074, 4096, 5120, 6656, 8192}) {
        for (int t : {1, 8, 192}) failures += check(d, t);
    }
    failures += check(2688, 512);
    return failures != 0;
}
