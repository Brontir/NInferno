// Public embedding over the checkpoint codecs supported by the generic projection decoder.
#include "core/format_facts.h"
#include "ninferno/ops/embedding.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

int gather(QType q, int d, int tokens, int leading = 0) {
    constexpr int vocab = 19;
    quantized_weight::PatternedWeightOptions options;
    if (q == QType::NVFP4) {
        options.weight_scale_divisor = 2.0F;
        options.input_scale_divisor  = 1.0F;
    }
    const auto host = quantized_weight::make_patterned_weight(q, vocab, d, 1207U, options);
    GuardedDeviceBuffer payload(host.payload.size());
    payload.copy_from_host(host.payload.data(), host.payload.size());
    const auto table = host.device_weight(payload.data());

    std::vector<std::int32_t> ids(tokens);
    std::vector<double> expected(static_cast<std::size_t>(d) * tokens);
    for (int t = 0; t < tokens; ++t) {
        ids[t] = (vocab - 1 + 11 * t) % vocab;
        for (int j = 0; j < d; ++j) {
            expected[static_cast<std::size_t>(t) * d + j] =
                quantized_weight::logical_weight_fp64(host, ids[t], j);
        }
    }

    GuardedDeviceBuffer indices(ids.size() * sizeof(std::int32_t));
    indices.copy_from_host(ids.data(), indices.bytes());
    GuardedDeviceBuffer output((expected.size() + leading) * sizeof(std::uint16_t));
    output.fill(0x7d);
    auto* data = static_cast<std::uint16_t*>(output.data()) + leading;
    Tensor input(indices.data(), DType::I32, {tokens});
    Tensor result(data, DType::BF16, {d, tokens});
    ops::embedding(input, table, result, nullptr);
    cuda_synchronize();

    // Same BF16 final-rounding bound as the other quantized embedding tests.
    const std::string name = std::string(format_facts(q).name) + " D" + std::to_string(d) + " T" +
                             std::to_string(tokens);
    const auto* label = name.c_str();
    int errors        = verify_pointwise(label, from_device_bf16(data, expected.size()), expected,
                                         PointwiseCriterion{0x1p-134, 0x1p-8});
    errors += verify_exact(label, from_device<std::int32_t>(indices.data(), ids.size()), ids);
    errors += verify_exact(label, from_device<std::uint8_t>(payload.data(), host.payload.size()),
                           host.payload);
    if (leading) {
        errors += verify_exact(label, from_device<std::uint16_t>(output.data(), leading),
                               std::vector<std::uint16_t>(leading, 0x7d7d));
    }
    return errors + indices.verify_guards(label) + payload.verify_guards(label) +
           output.verify_guards(label);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    {
        int errors = 0;
        errors += gather(QType::GGML_Q6_K, 4096, 255);
        errors += gather(QType::GGML_Q6_K, 4096, 256);
        errors += gather(QType::GGML_Q6_K, 4352, 257);
        errors += gather(QType::GGML_Q6_K, 4096, 256, 2);
        if (errors) return 1;
    }
    int errors = 0;
    for (QType q : {QType::GGML_IQ4_NL, QType::GGML_IQ4_XS}) {
        errors += gather(q, 2048, 127);
        errors += gather(q, 2048, 128);
        errors += gather(q, 2816, 192);
        errors += gather(q, 4096, 128, 2);
    }
    for (const auto& f : kFormatFacts) {
        if (f.q == QType::GGML_IQ1_S || f.q == QType::GGML_IQ1_M) {
            errors += gather(f.q, 4096, 255);
            errors += gather(f.q, 4096, 256);
            errors += gather(f.q, 4352, 257);
            errors += gather(f.q, 4096, 256, 2);
        }
        // BF16, Q6, Q8 and row-BF16 FP8 have dedicated embedding routes.
        if (!f.codec || f.q == QType::BF16 || f.q == QType::Q6_G64_FP16 ||
            f.q == QType::Q8_G32_FP16 || f.q == QType::FP8_E4M3FN_ROW_BF16)
            continue;
        if (f.q == QType::GGML_TQ1_0 || f.q == QType::GGML_TQ2_0) {
            const int boundary = f.q == QType::GGML_TQ1_0 ? 128 : 512;
            errors += gather(f.q, 4096, boundary - 1);
            errors += gather(f.q, 4096, boundary);
            errors += gather(f.q, 4352, boundary + 1);
            errors += gather(f.q, 4096, boundary, 2);
        }
        errors += gather(f.q, 768, 1);
        if (f.q == QType::GGML_Q4_K || f.q == QType::GGML_Q5_K) {
            errors += gather(f.q, 4096, 255);
            errors += gather(f.q, 4096, 256);
            errors += gather(f.q, 4352, 257);
            errors += gather(f.q, 4096, 256, 2);
        }
        errors += gather(f.q, 768, 342);
        if (f.q == QType::FP8_E4M3FN_ROW_F32 || f.q == QType::FP8_E4M3FN_B128_F32) {
            // Pair and quartet code paths on opposite sides of the launch boundary.
            errors += gather(f.q, 4096, 63);
            errors += gather(f.q, 4096, 64);
            errors += gather(f.q, 2816, 128, 2);
        }
    }
    for (QType q : {QType::Q3_G64_FP16, QType::Q3_G128_FP16}) {
        errors += gather(q, 2048, 127);
        errors += gather(q, 2048, 128);
        errors += gather(q, 2816, 192);
        errors += gather(q, 4096, 128, 4);
        errors += gather(q, 2048, 128, 2);
    }
    errors += gather(QType::GGML_Q4_K, 5120, 7, 1);
    for (QType q : {QType::GGML_IQ3_XXS, QType::GGML_IQ3_S}) {
        errors += gather(q, 2048, 127);
        errors += gather(q, 2048, 128);
        errors += gather(q, 2816, 192);
        errors += gather(q, 4096, 128, 2);
    }
    errors += gather(QType::GGML_IQ2_XS, 2048, 128, 2);
    for (QType q : {QType::GGML_IQ2_XXS, QType::GGML_IQ2_XS, QType::GGML_IQ2_S}) {
        errors += gather(q, 2048, 127);
        errors += gather(q, 2048, 128);
        errors += gather(q, 2816, 192);
        errors += gather(q, 4096, 128, 4);
    }
    for (QType q : {QType::NVFP4, QType::MXFP4}) {
        errors += gather(q, 4096, 255);
        errors += gather(q, 4096, 256);
        errors += gather(q, 2816, 513);
        errors += gather(q, 4096, 256, 2);
    }
    errors += gather(QType::Q3_G64_FP16, 130, 23);
    for (QType q : {QType::GGML_Q2_K, QType::GGML_Q3_K}) {
        errors += gather(q, 2048, 511);
        errors += gather(q, 2048, 512);
        errors += gather(q, 2816, 384);
        errors += gather(q, 4096, 256, 2);
    }
    errors += gather(QType::Q5_G64_FP16, 319, 3);
    for (QType q : {QType::Q4_G64_FP16, QType::Q5_G64_FP16, QType::U4_G32_ZP_FP16,
                    QType::U4_G64_ZP_FP16, QType::U4_G128_ZP_FP16}) {
        errors += gather(q, 2048, 511);
        errors += gather(q, 2048, 512);
        errors += gather(q, 2816, 384);
        errors += gather(q, 4096, 256, 4);
        errors += gather(q, 2048, 512, 2);
    }
    errors += gather(QType::Q4_G64_FP16, 8, 65536);
    for (QType q : {QType::GGML_Q4_0, QType::GGML_Q4_1, QType::GGML_Q5_0, QType::GGML_Q5_1}) {
        errors += gather(q, 2048, 127);
        errors += gather(q, 2048, 128);
        errors += gather(q, 2816, 192);
        errors += gather(q, 4096, 128, 2);
        // Whole blocks per row decide the cutoff. The 2816-wide
        // row has two full blocks and a partial one, so even 187
        // rows exceeding 524288 values do not qualify.
        for (int d : {2048, 2816}) {
            errors += gather(q, d, 255);
            errors += gather(q, d, 256);
            errors += gather(q, d, 257);
        }
        errors += gather(q, 2816, 187);
    }
    for (QType q : {QType::U4_G32_ZP_FP16, QType::U4_G64_ZP_FP16, QType::U4_G128_ZP_FP16}) {
        errors += gather(q, 4096, 511);
        errors += gather(q, 4096, 512);
        errors += gather(q, 2816, 1025);
        errors += gather(q, 4096, 512, 2);
    }
    std::cout << (errors ? "FAIL" : "OK") << " generic embedding\n";
    return errors ? 1 : 0;
}
