#include "core/device.h"
#include "models/qwen3_5/execution/qwen4.h"
#include "ops/op_tester.h"

#include <cmath>
#include <string>
#include <vector>

namespace {
using namespace ninferno;
using namespace ninferno::test;

int pack_case(int h, int t, int streams) {
    constexpr float eps = 1.e-6F;
    const int n         = t * h * streams;
    std::vector<float> e(t * h), r(n), we(h), wr(h * streams);
    fill_uniform(e, 211, -1.F, 1.F);
    fill_uniform(r, 223, -1.F, 1.F);
    fill_uniform(we, 227, -2.F, 2.F);
    fill_uniform(wr, 229, -2.F, 2.F);
    round_to_bf16(e);
    round_to_bf16(r);
    std::vector<double> expected(2 * n);
    for (int j = 0; j < t; ++j) {
        for (int s = 0; s < streams; ++s) {
            const int start = (j * streams + s) * h;
            double se = 0, sh = 0;
            for (int i = 0; i < h; ++i) {
                const double a = e[j * h + i], b = r[start + i];
                se += a * a;
                sh += b * b;
            }
            for (int i = 0; i < h; ++i) {
                expected[2 * start + i] = double(e[j * h + i]) * we[i] / std::sqrt(se / h + eps);
                expected[2 * start + h + i] =
                    double(r[start + i]) * wr[s * h + i] / std::sqrt(sh / h + eps);
            }
        }
    }
    auto de = to_device_bf16(e), dr = to_device_bf16(r);
    auto dwe = to_device_f32(we), dwr = to_device_f32(wr);
    DeviceBuffer result(2 * expected.size());
    Tensor out(result.p, DType::BF16, {2 * h, streams, t});
    models::qwen3_5::execution::qwen4_mtp_pack(
        Tensor(de.p, DType::BF16, {h, t}), Tensor(dr.p, DType::BF16, {h * streams, t}),
        Tensor(dwe.p, DType::FP32, {h}), Tensor(dwr.p, DType::FP32, {h * streams}), eps, out,
        nullptr);
    cuda_synchronize();
    return verify_reduction("Qwen4 MTP pack H=" + std::to_string(h) + " T=" + std::to_string(t),
                            from_device_bf16(result, expected.size()), expected,
                            ReductionCriterion{3e-3, 0., 4e-3});
}
} // namespace

int main() {
    int failures = 0;
    for (int h : {127, 2048, 2051, 2560, 3072}) {
        for (int t : {1, 8, 33}) failures += pack_case(h, t, 4);
    }
    {
        using namespace ninferno::models::qwen3_5::execution;
        auto raw   = to_device_i32(std::vector<int>(12, -1));
        auto delta = to_device_i32({-9});
        auto* p    = static_cast<int*>(raw.p);
        qwen4_draft_positions(81, 4, static_cast<int*>(delta.p), p, p + 2, p + 7, nullptr);
        cuda_synchronize();
        if (from_device_i32(raw, 12) !=
            std::vector<int>{85, -1, 81, 82, 83, 84, -1, 72, 73, 74, 75, -1})
            ++failures;
    }
    for (int h : {1022, 1024, 1030, 2050, 2562, 3074, 4094, 4096, 4098}) {
        failures += pack_case(h, 7, 4);
    }
    failures += pack_case(2560, 3, 2);
    failures += pack_case(1536, 8, 3);
    failures += pack_case(2304, 33, 2);
    failures += pack_case(2048, 128, 3);
    failures += pack_case(2048, 128, 4);
    // Check the two-copy broadcast and both sides of the short-grid limit.
    const int limit = ninferno::device_class().sms / 6;
    for (int h : {2048, 2560}) {
        if (limit > 0) failures += pack_case(h, limit, 4);
        failures += pack_case(h, limit + 1, 4);
    }
    failures += pack_case(2560, 257, 4);
    return failures ? 1 : 0;
}
