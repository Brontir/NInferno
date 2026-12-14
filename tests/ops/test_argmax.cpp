#include "ninferno/ops/argmax.h"
#include "core/device.h"
#include <algorithm>
#include "ops/op_tester.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

std::vector<std::int32_t> argmax_oracle(const std::vector<std::uint16_t>& logits,
                                        std::int32_t physical_rows, std::int32_t tokens,
                                        std::int32_t valid_rows) {
    std::vector<std::int32_t> expected(static_cast<std::size_t>(tokens));
    for (std::int32_t token = 0; token < tokens; ++token) {
        const std::size_t base = static_cast<std::size_t>(token) * physical_rows;
        std::int32_t best      = 0;
        float best_value       = bf16_to_f32(logits[base]);
        for (std::int32_t row = 1; row < valid_rows; ++row) {
            const float value = bf16_to_f32(logits[base + row]);
            if (value > best_value) {
                best       = row;
                best_value = value;
            }
        }
        expected[static_cast<std::size_t>(token)] = best;
    }
    return expected;
}

std::vector<std::uint16_t> make_logits(std::int32_t physical_rows, std::int32_t tokens,
                                       std::int32_t valid_rows) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        const std::size_t base = static_cast<std::size_t>(token) * physical_rows;
        for (std::int32_t row = 0; row < physical_rows; ++row) {
            const std::uint32_t mixed = static_cast<std::uint32_t>(row) * 1664525u +
                                        static_cast<std::uint32_t>(token + 1) * 1013904223u;
            const float value  = -24.0f + static_cast<float>(mixed % 3072u) * (1.0f / 256.0f);
            logits[base + row] = f32_to_bf16(value);
        }

        std::int32_t first  = 17 + token * 7919;
        std::int32_t second = valid_rows - 1 - token * 65537;
        first %= valid_rows;
        second %= valid_rows;
        if (second < 0) { second += valid_rows; }
        if (first == second) { second = (second + 1) % valid_rows; }
        if (second < first) {
            const std::int32_t temporary = first;
            first                        = second;
            second                       = temporary;
        }
        logits[base + first]  = f32_to_bf16(token % 3 == 0 ? -0.5f : 32.0f + static_cast<float>(token));
        logits[base + second] = logits[base + first];

        if (token == 0) {
            std::fill(logits.begin() + base, logits.begin() + base + valid_rows, f32_to_bf16(-4.0f));
        }
        if (valid_rows < physical_rows) {
            logits[base + valid_rows]        = f32_to_bf16(32768.0f);
            logits[base + physical_rows - 1] = f32_to_bf16(65536.0f);
        }
    }
    return logits;
}

int run_case(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t tokens) {
    auto logits   = make_logits(physical_rows, tokens, valid_rows);
    auto expected = argmax_oracle(logits, physical_rows, tokens, valid_rows);

    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_output(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    device_logits.copy_from_host(logits.data(), logits.size() * sizeof(std::uint16_t));
    device_output.fill(0xcd);

    Tensor logits_tensor(device_logits.data(), DType::BF16, {physical_rows, tokens});
    Tensor output_tensor(device_output.data(), DType::I32, {tokens});
    ops::argmax(logits_tensor, output_tensor, valid_rows, nullptr);
    cuda_synchronize();

    if (physical_rows == 248320 && tokens == 128) {
        cudaStream_t stream;
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ops::argmax(logits_tensor, output_tensor, valid_rows, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int t = 0; t < tokens; ++t)
            logits[static_cast<std::size_t>(t) * physical_rows + valid_rows - 1] = f32_to_bf16(8192.0f);
        CUDA_CHECK(cudaMemcpyAsync(device_logits.data(), logits.data(), device_logits.bytes(),
            cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(stream));
        expected = argmax_oracle(logits, physical_rows, tokens, valid_rows);
    }

    const auto actual =
        from_device<std::int32_t>(device_output.data(), static_cast<std::size_t>(tokens));
    const auto logits_after = from_device<std::uint16_t>(device_logits.data(), logits.size());
    const std::string label = "argmax rows=" + std::to_string(physical_rows) +
                              " valid=" + std::to_string(valid_rows) +
                              " T=" + std::to_string(tokens);

    int failures = 0;
    failures += verify_exact(label.c_str(), actual, expected);
    failures += verify_exact((label + " preserves logits").c_str(), logits_after, logits);
    failures += device_logits.verify_guards((label + " logits").c_str());
    failures += device_output.verify_guards((label + " output").c_str());
    return failures;
}

// Rows of NaN logits (a numerically failed forward) select id 0 on every route, NaN ranking as
// -inf; a row with one finite logit among NaNs selects it.
int nan_case(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t tokens) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * tokens, 0x7fc0u);
    std::vector<std::int32_t> expected(static_cast<std::size_t>(tokens), 0);
    if (tokens > 1) {
        logits[static_cast<std::size_t>(physical_rows) + valid_rows / 2] = f32_to_bf16(-3.0f);
        expected[1]                                                      = valid_rows / 2;
    }
    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_output(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    device_logits.copy_from_host(logits.data(), logits.size() * sizeof(std::uint16_t));
    device_output.fill(0xcd);
    Tensor logits_tensor(device_logits.data(), DType::BF16, {physical_rows, tokens});
    Tensor output_tensor(device_output.data(), DType::I32, {tokens});
    ops::argmax(logits_tensor, output_tensor, valid_rows, nullptr);
    cuda_synchronize();
    const std::string label =
        "argmax NaN rows=" + std::to_string(physical_rows) + " T=" + std::to_string(tokens);
    int failures = verify_exact(
        label.c_str(),
        from_device<std::int32_t>(device_output.data(), static_cast<std::size_t>(tokens)),
        expected);
    failures += device_output.verify_guards((label + " output").c_str());
    return failures;
}

// argmax_probability: 1 / sum exp(l - l[id]) in FP64 within FP32's few-ulp sums (relative 1e-4),
// the same bits on a second run, NaN rows as -inf; ids from argmax over random-ish logits with a
// clear winner, a near tie and a flat row.
int probability_case(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t tokens) {
    auto logits = make_logits(physical_rows, tokens, valid_rows);
    if (tokens > 2) {
        // Column 2: a few NaNs, which count as no term.
        for (int v = 5; v < 9; ++v) {
            logits[2 * static_cast<std::size_t>(physical_rows) + v] = 0x7fc0u;
        }
    }
    const auto ids = argmax_oracle(logits, physical_rows, tokens, valid_rows);
    std::vector<double> expected(static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * physical_rows;
        const double top       = bf16_to_f32(logits[base + ids[static_cast<std::size_t>(t)]]);
        double sum             = 0;
        for (std::int32_t v = 0; v < valid_rows; ++v) {
            const double l = bf16_to_f32(logits[base + v]);
            if (l == l) { sum += std::exp(l - top); }
        }
        expected[static_cast<std::size_t>(t)] = 1.0 / sum;
    }
    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    device_logits.copy_from_host(logits.data(), logits.size() * sizeof(std::uint16_t));
    auto device_ids = to_device_i32(ids);
    GuardedDeviceBuffer first(static_cast<std::size_t>(tokens) * sizeof(float));
    GuardedDeviceBuffer second(static_cast<std::size_t>(tokens) * sizeof(float));
    Tensor logits_tensor(device_logits.data(), DType::BF16, {physical_rows, tokens});
    Tensor ids_tensor(device_ids.p, DType::I32, {tokens});
    Tensor first_tensor(first.data(), DType::FP32, {tokens});
    Tensor second_tensor(second.data(), DType::FP32, {tokens});
    ops::argmax_probability(logits_tensor, ids_tensor, first_tensor, valid_rows, nullptr);
    ops::argmax_probability(logits_tensor, ids_tensor, second_tensor, valid_rows, nullptr);
    cuda_synchronize();
    const auto got   = from_device<float>(first.data(), static_cast<std::size_t>(tokens));
    const auto again = from_device<float>(second.data(), static_cast<std::size_t>(tokens));
    const std::string label = "argmax_probability rows=" + std::to_string(physical_rows) +
                              " T=" + std::to_string(tokens);
    int failures = 0;
    for (std::int32_t t = 0; t < tokens; ++t) {
        const double e = expected[static_cast<std::size_t>(t)];
        const double g = got[static_cast<std::size_t>(t)];
        if (!(std::abs(g - e) <= 1e-4 * e + 1e-30)) {
            std::cout << "FAIL " << label << " column " << t << ": " << g << " vs " << e << "\n";
            ++failures;
        }
    }
    failures += verify_exact((label + " deterministic").c_str(), again, got);
    failures += first.verify_guards((label + " output").c_str());
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case(248320, 248077, 1);
    failures += run_case(248320, 248077, 2);
    failures += run_case(248320, 248077, 8);
    failures += run_case(248320, 248077, 9);
    failures += run_case(248320, 248077, 64);
    failures += run_case(248320, 248077, 15);
    failures += run_case(248320, 248077, 128);
    failures += run_case(131072, 131072, 1);
    failures += run_case(131072, 131072, 15);
    failures += run_case(131072, 131072, 120);
    // Logits of a head whose rows end inside a 128-row tile: nvidia/Muse-Glimmer-30B-NVFP4's
    // 202048-row NVFP4 head (202048 % 128 == 64), and a short one.
    failures += run_case(202048, 202048, 1);
    failures += run_case(202048, 202048, 9);
    failures += run_case(202048, 202048, 64);
    failures += run_case(200, 200, 3);
    failures += nan_case(248320, 248077, 2);
    failures += nan_case(248320, 248077, 64);
    failures += nan_case(200, 200, 3);
    failures += probability_case(248320, 248077, 4);
    failures += probability_case(131072, 131072, 8);
    failures += probability_case(200, 200, 3);
    std::cout << (failures ? "FAIL" : "OK") << " argmax\n";
    return failures ? 1 : 0;
}
