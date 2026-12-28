#include "core/device.h"
#include "models/qwen3_5/execution/qwen4.h"
#include "ninferno/ops/embedding.h"
#include "ops/op_tester.h"

#include <cmath>
#include <string>
#include <vector>

namespace {
using namespace ninferno;
using namespace ninferno::test;

int lookup_case(int h, QType format, int t = 17) {
    using namespace models::qwen3_5::execution;
    constexpr int vocab = 8, s = 4;
    constexpr float eps = 1.e-6f;
    const auto n        = h * t * s;
    const bool q6 = format == QType::Q6_G64_FP16, dense = format == QType::BF16;
    std::vector<std::int32_t> ids(t);
    for (int i = 0; i < t; ++i) ids[i] = (7 + i * 3) % vocab;
    std::vector<float> e(vocab * h), r(n), we(h), wr(s * h);
    fill_uniform(e, 211, -1.F, 1.F);
    fill_uniform(r, 223, -1.F, 1.F);
    fill_uniform(we, 227, -2.F, 2.F);
    fill_uniform(wr, 229, -2.F, 2.F);
    std::vector<std::uint8_t> codes(vocab * h), high(vocab * h / 4);
    std::vector<std::uint16_t> scales(vocab * h / 32);
    for (std::size_t i = 0; i < codes.size(); ++i) codes[i] = std::uint8_t(i * 177u + 11u + i / 13);
    for (std::size_t i = 0; i < high.size(); ++i) high[i] = std::uint8_t(i * 173u + 29u + i / 11);
    for (std::size_t i = 0; i < scales.size(); ++i)
        scales[i] = std::uint16_t(0x1400u + (997u * i) % 0x1000u);
    auto table_data = to_device_bf16(e), lo = to_device(codes), hi = to_device(high),
         sc   = to_device(scales);
    auto dids = to_device(ids), dr = to_device_bf16(r);
    auto dwe = to_device_f32(we), dwr = to_device_f32(wr);
    Weight table{};
    table.qtype  = format;
    table.layout = dense ? QuantLayout::Contiguous : QuantLayout::RowSplit;
    table.group = table.group_size = q6 ? 64 : 32;
    table.ndim                     = 2;
    table.shape[0] = table.padded_shape[0] = vocab;
    table.shape[1] = table.padded_shape[1] = h;
    table.qdata                            = dense ? table_data.p : lo.p;
    table.scale_dtype                      = DType::FP16;
    table.scales                           = dense ? nullptr : sc.p;
    table.qhigh                            = q6 ? hi.p : nullptr;
    table.high_plane_bytes                 = q6 ? high.size() : 0;
    DeviceBuffer temp(2 * h * t), reference(4 * n);
    GuardedDeviceBuffer result(4 * n);
    result.fill(0xcd);
    Tensor tokens(dids.p, DType::I32, {t}), emb(temp.p, DType::BF16, {h, t});
    Tensor x(dr.p, DType::BF16, {s * h, t}), en(dwe.p, DType::FP32, {h}),
        hn(dwr.p, DType::FP32, {h * s});
    Tensor ref(reference.p, DType::BF16, {2 * h, s * t}),
        out(result.data(), DType::BF16, {2 * h, s * t});
    ops::embedding(tokens, table, emb, nullptr);
    qwen4_mtp_pack(emb, x, en, hn, eps, ref, nullptr);
    const bool hit = try_qwen4_mtp_lookup_pack(tokens, table, x, en, hn, eps, out, nullptr);
    cuda_synchronize();
    if (q6 && (h > 2048 || t < 16)) return hit ? 1 : 0;
    if (!hit) return 1;
    const auto label =
        "qwen4_mtp_lookup_pack H=" + std::to_string(h) + " F=" + std::to_string(int(format));
    return verify_exact(label.c_str(), from_device<std::uint16_t>(result.data(), 2 * n),
                        from_device<std::uint16_t>(reference.p, 2 * n)) +
           result.verify_guards(label.c_str());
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
} // namespace

int main() {
    int failures = 0;
    for (int h : {127, 2048, 2051, 2560, 3072}) {
        for (int t : {1, 8, 33}) failures += pack_case(h, t, 4);
    }
    failures += lookup_case(2048, QType::Q6_G64_FP16, 1);
    for (int h : {1536, 1792, 2048, 2304, 2560, 2816, 3072}) {
        failures += lookup_case(h, QType::BF16);
        failures += lookup_case(h, QType::Q8_G32_FP16);
        failures += lookup_case(h, QType::Q6_G64_FP16);
    }
    failures += pack_case(2560, 3, 2);
    failures += pack_case(1536, 8, 3);
    failures += pack_case(2304, 33, 2);
    failures += pack_case(2048, 128, 3);
    failures += pack_case(2048, 128, 4);
    return failures ? 1 : 0;
}
