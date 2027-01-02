// ops::logits_top16 (a DFlash2 drafter's candidates over a dense target's head, #1617): the sixteen
// largest logits of each column, descending, equal values by the lower row, against a host oracle.
#include "ninferno/ops/logits_top16.h"
#include "core/device.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

constexpr int kTop = 16;

void oracle(const std::vector<std::uint16_t>& logits, std::int32_t physical_rows,
            std::int32_t tokens, std::int32_t valid_rows, std::vector<std::int32_t>& ids,
            std::vector<float>& scores) {
    ids.assign(static_cast<std::size_t>(kTop) * tokens, 0);
    scores.assign(static_cast<std::size_t>(kTop) * tokens, 0.0F);
    std::vector<std::int32_t> order(static_cast<std::size_t>(valid_rows));
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * physical_rows;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kTop, order.end(),
                          [&](std::int32_t a, std::int32_t b) {
                              const float va = bf16_to_f32(logits[base + a]);
                              const float vb = bf16_to_f32(logits[base + b]);
                              return va > vb || (va == vb && a < b);
                          });
        for (int r = 0; r < kTop; ++r) {
            ids[static_cast<std::size_t>(t) * kTop + r] = order[static_cast<std::size_t>(r)];
            scores[static_cast<std::size_t>(t) * kTop + r] =
                bf16_to_f32(logits[base + order[static_cast<std::size_t>(r)]]);
        }
    }
}

int run_case(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t tokens, bool ties,
             bool collide = false) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * tokens);
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * physical_rows;
        for (std::int32_t row = 0; row < physical_rows; ++row) {
            const std::uint32_t mixed = static_cast<std::uint32_t>(row) * 1664525U +
                                        static_cast<std::uint32_t>(t + 1) * 1013904223U;
            // Few distinct values (ties everywhere) or many.
            const float value  = ties ? static_cast<float>(mixed % 8U)
                                      : -24.0F + static_cast<float>(mixed % 3072U) / 64.0F;
            logits[base + row] = f32_to_bf16(value);
            if (collide) {
                // In column zero all keys tie but the zero signs must survive.
                // Else put all sixteen winners in a single stripe or split
                // them between neighboring stripes. The last stripe is short.
                const bool peak    = (row % 512) < t;
                const float zero   = (row & 1) ? 0.0F : -0.0F;
                logits[base + row] = f32_to_bf16(peak ? static_cast<float>(row + 1) : zero);
            }
        }
        // Rows past valid_rows never take part, however large.
        for (std::int32_t row = valid_rows; row < physical_rows; ++row) {
            logits[base + row] = f32_to_bf16(65536.0F);
        }
    }
    std::vector<std::int32_t> expected_ids;
    std::vector<float> expected_scores;
    oracle(logits, physical_rows, tokens, valid_rows, expected_ids, expected_scores);

    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_ids(static_cast<std::size_t>(kTop) * tokens * sizeof(std::int32_t));
    GuardedDeviceBuffer device_scores(static_cast<std::size_t>(kTop) * tokens * sizeof(float));
    device_logits.copy_from_host(logits.data(), logits.size() * sizeof(std::uint16_t));
    device_ids.fill(0xcd);
    device_scores.fill(0xcd);
    Tensor logits_tensor(device_logits.data(), DType::BF16, {physical_rows, tokens});
    Tensor ids_tensor(device_ids.data(), DType::I32, {kTop, tokens});
    Tensor scores_tensor(device_scores.data(), DType::FP32, {kTop, tokens});
    ops::logits_top16(logits_tensor, valid_rows, ids_tensor, scores_tensor, nullptr);
    cuda_synchronize();

    const auto ids          = from_device<std::int32_t>(device_ids.data(), expected_ids.size());
    const auto scores       = from_device<float>(device_scores.data(), expected_scores.size());
    const std::string label = "logits_top16 rows=" + std::to_string(physical_rows) +
                              " valid=" + std::to_string(valid_rows) +
                              " T=" + std::to_string(tokens) + (ties ? " ties" : "");
    int failures = 0;
    failures += verify_exact((label + " ids").c_str(), ids, expected_ids);
    for (std::size_t i = 0; i < scores.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(scores[i]) !=
            std::bit_cast<std::uint32_t>(expected_scores[i])) {
            std::cerr << label << " score bits differ at rank index " << i << '\n';
            ++failures;
            break;
        }
    }
    for (std::size_t capacity : {1u, 8448u}) {
        WorkspaceArena scratch(capacity);
        device_ids.fill(0xfa);
        device_scores.fill(0xff);
        ops::logits_top16(logits_tensor, valid_rows, ids_tensor, scores_tensor, scratch, nullptr);
        cuda_synchronize();
        const auto got_ids    = from_device<std::int32_t>(device_ids.data(), expected_ids.size());
        const auto got_scores = from_device<float>(device_scores.data(), expected_scores.size());
        failures += verify_exact("top16 with arena", got_ids, expected_ids);
        for (std::size_t i = 0; i < got_scores.size(); ++i)
            if (std::bit_cast<std::uint32_t>(got_scores[i]) !=
                std::bit_cast<std::uint32_t>(expected_scores[i])) {
                ++failures;
                break;
            }
        if (scratch.used() != 0 || scratch.peak_used() > 8192) ++failures;
        if (valid_rows >= 65536 && tokens <= 32 && capacity > 8192 && scratch.peak_used() == 0)
            ++failures;
    }
    failures +=
        verify_exact("top16 unchanged logits",
                     from_device<std::uint16_t>(device_logits.data(), logits.size()), logits);
    failures += device_logits.verify_guards((label + " logits").c_str());
    failures += device_ids.verify_guards((label + " ids").c_str());
    failures += device_scores.verify_guards((label + " scores").c_str());
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // Muse Glimmer 1.5's head (202048 rows) over a DFlash2 block's 15 drafts; Qwen's padded head
    // (a last word part past the valid rows); an odd physical stride and ties everywhere.
    failures += run_case(202048, 202048, 15, false);
    failures += run_case(248320, 248077, 3, false);
    failures += run_case(4096, 4000, 8, true);
    failures += run_case(16, 16, 2, true);
    failures += run_case(1001, 997, 3, true);
    for (const int n : {4, 5, 8, 9, 16, 17, 32, 33})
        failures += run_case(65539, 65537, n, true, true);
    failures += run_case(515, 512, 3, false, true);
    failures += run_case(515, 513, 3, false, true);
    failures += run_case(16385, 16378, 5, false, true);
    // Aligned pairs with a one-row final pair or an unused final pair.
    // The highest rows collide in one stripe, including adjacent equal keys.
    failures += run_case(17 * 1024 + 2, 17 * 1024 + 1, 5, false, true);
    failures += run_case(17 * 1024 + 2, 17 * 1024, 5, false, true);
    failures += run_case(514, 513, 3, true);
    std::cout << (failures ? "FAIL" : "OK") << " logits_top16\n";
    return failures ? 1 : 0;
}
