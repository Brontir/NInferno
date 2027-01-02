#include "core/device.h"
#include "models/qwen3_5/execution/qwen4.h"
#include "ops/op_tester.h"

#include <cmath>
#include <string>
#include <vector>

namespace {
using namespace ninferno;
using namespace ninferno::test;

int prompt_windows_case() {
    using namespace models::qwen3_5::execution;
    Qwen4PromptBorders borders{};
    borders.rows[0]                 = {0, 1, -1, -1, 7};
    borders.rows[1]                 = {1, 3, 111, -1, 3};
    borders.rows[2]                 = {3, 6, 222, 333, 2};
    const auto in                   = to_device_i32({10, 20, 21, 30, 31, 32});
    const std::vector<int> expected = {10,  -1, -1, 20,  111, -1, 21, 20, 111, 30, 222,
                                       333, 31, 30, 222, 32,  31, 30, 7,  3,   2};
    DeviceBuffer out(expected.size() * sizeof(int));
    auto* words = static_cast<int*>(out.p);
    qwen4_prompt_windows(borders, 3, 6, static_cast<const int*>(in.p), words, words + 18, nullptr);
    return from_device_i32(out, expected.size()) == expected ? 0 : 1;
}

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

int piece_words_case(int count) {
    using namespace models::qwen3_5::execution;
    Qwen4PieceWords pack{};
    std::vector<int> expected(128, -1);
    auto output = to_device_i32(expected);
    for (int i = 0; i < count; ++i) {
        const int offset = 5 * i + 2;
        expected[offset] = i * 16384 + 1;
        pack.words[i]    = {static_cast<std::int32_t*>(output.p) + offset, expected[offset]};
    }
    qwen4_write_piece_words(pack, count, nullptr);
    return from_device_i32(output, expected.size()) == expected ? 0 : 1;
}
} // namespace

int main() {
    int failures = 0;
    for (int n : {3, 6, 21, 24}) failures += piece_words_case(n);
    for (int h : {127, 2048, 2051, 2560, 3072}) {
        for (int t : {1, 8, 33}) failures += pack_case(h, t, 4);
    }
    for (int h : {1022, 1024, 1030, 2050, 2562, 3074, 4094, 4096, 4098}) {
        failures += pack_case(h, 7, 4);
    }
    {
        using namespace ninferno::models::qwen3_5::execution;
        auto raw     = to_device_i32({11, 12, 9, 44, 51, 52});
        auto draws   = to_device_i32({83, 87});
        auto shifted = to_device_i32(std::vector<int>(10, -1));
        Qwen4Shift spec{};
        spec.ends[0] = {1, 0, 0, 39};
        spec.ends[1] = {2, -1, 18, 19};
        spec.ends[2] = {5, 1, 0, 22};
        auto* out    = static_cast<int*>(shifted.p);
        qwen4_prepare_backend(spec, 3, 6, static_cast<const int*>(raw.p),
                              static_cast<const int*>(draws.p), out, out + 6, nullptr);
        cuda_synchronize();
        const std::vector<int> expected{12, 83, 18, 51, 52, 87, 39, 19, 22, -1};
        if (from_device_i32(shifted, 10) != expected) ++failures;
    }
    failures += pack_case(2560, 3, 2);
    failures += pack_case(1536, 8, 3);
    failures += pack_case(2304, 33, 2);
    failures += pack_case(2048, 128, 3);
    failures += pack_case(2048, 128, 4);
    {
        using namespace ninferno::models::qwen3_5::execution;
        auto raw = to_device_i32(std::vector<int>(10, -1));
        auto* p  = static_cast<int*>(raw.p);
        int axes[]{811, 12, 25};
        qwen4_bridge_inputs(919, axes, 7, p, p + 2, p + 6, p + 8, nullptr);
        cuda_synchronize();
        if (from_device_i32(raw, 10) != std::vector<int>{919, -1, 811, 12, 25, -1, 1, -1, 7, -1}) {
            ++failures;
        }
    }
    // Check the two-copy broadcast and both sides of the short-grid limit.
    const int limit = ninferno::device_class().sms / 6;
    for (int h : {2048, 2560}) {
        if (limit > 0) failures += pack_case(h, limit, 4);
        failures += pack_case(h, limit + 1, 4);
    }
    failures += pack_case(2560, 257, 4);
    failures += prompt_windows_case();
    return failures ? 1 : 0;
}
