#include "ninferno/ops/argmax.h"
#include "core/device.h"
#include <algorithm>
#include "ops/op_tester.h"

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

// What the output cells hold before a launch that does not clear them: ids that are no row of the
// head (below zero, the first row past the valid ones, where make_logits puts a logit above every
// valid one, the last physical row, the largest int) and rows of it (the first, the last, the
// winner itself, the row after it).
std::vector<std::int32_t> stale_cells(const std::vector<std::int32_t>& expected,
                                      std::int32_t physical_rows, std::int32_t valid_rows) {
    std::vector<std::int32_t> cells(expected.size());
    for (std::size_t t = 0; t < cells.size(); ++t) {
        const std::int32_t pick[] = {-1,
                                     valid_rows,
                                     physical_rows - 1,
                                     INT32_MAX,
                                     INT32_MIN,
                                     0,
                                     valid_rows - 1,
                                     expected[t],
                                     (expected[t] + 1) % valid_rows};
        cells[t]                  = pick[t % (sizeof(pick) / sizeof(pick[0]))];
    }
    return cells;
}

int run_case(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t tokens,
             bool stale = false) {
    auto logits   = make_logits(physical_rows, tokens, valid_rows);
    auto expected = argmax_oracle(logits, physical_rows, tokens, valid_rows);

    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_output(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    device_logits.copy_from_host(logits.data(), logits.size() * sizeof(std::uint16_t));
    device_output.fill(0xcd);
    if (stale) {
        const auto cells = stale_cells(expected, physical_rows, valid_rows);
        device_output.copy_from_host(cells.data(), cells.size() * sizeof(std::int32_t));
    }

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
                              " T=" + std::to_string(tokens) + (stale ? " stale cells" : "");

    int failures = 0;
    failures += verify_exact(label.c_str(), actual, expected);
    failures += verify_exact((label + " preserves logits").c_str(), logits_after, logits);
    failures += device_logits.verify_guards((label + " logits").c_str());
    failures += device_output.verify_guards((label + " output").c_str());
    return failures;
}

int mapped_case(int valid, int stride) {
    constexpr int cols = 9;
    auto logits        = make_logits(stride, cols, valid);
    auto expected      = argmax_oracle(logits, stride, cols, valid);
    // The map reverses row order. Ties still use the lower physical row.
    std::vector<std::int32_t> ids(valid);
    for (int i = 0; i < valid; ++i) ids[i] = valid + 17 - i;
    auto in = to_device(logits), map = to_device(ids);
    auto dst = to_device(stale_cells(expected, stride, valid));
    Tensor x(in.p, DType::BF16, {stride, cols}), out(dst.p, DType::I32, {cols});
    ops::argmax(x, out, valid, static_cast<const std::int32_t*>(map.p), nullptr);
    cuda_synchronize();
    for (auto& row : expected) row = ids[row];
    return verify_exact("mapped argmax", from_device<std::int32_t>(dst, cols), expected) +
           verify_exact("map preserved", from_device<std::int32_t>(map, valid), ids);
}

// Rows of NaN logits (a numerically failed forward) select id 0 on every route, NaN ranking as
// -inf; a row with one finite logit among NaNs selects it.
int nan_case(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t tokens,
             bool stale = false) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * tokens, 0x7fc0u);
    std::vector<std::int32_t> expected(static_cast<std::size_t>(tokens), 0);
    if (tokens > 1) {
        logits[static_cast<std::size_t>(physical_rows) + valid_rows / 2] = f32_to_bf16(-3.0f);
        expected[1]                                                      = valid_rows / 2;
    }
    if (tokens >= 5 && valid_rows > 65536) {
        // Negative zero ties positive zero, including across tiles. Infinity ties by the
        // full row id. Minus infinity ties every NaN, including those before it.
        const auto stride          = static_cast<std::size_t>(physical_rows);
        logits[2 * stride + 511]   = 0x8000U;
        logits[2 * stride + 512]   = 0x0000U;
        expected[2]                = 511;
        logits[3 * stride + 513]   = 0x7f80U;
        logits[3 * stride + 65536] = 0x7f80U;
        expected[3]                = 513;
        logits[4 * stride]         = 0xffc1U;
        logits[4 * stride + 1]     = 0xff80U;
        expected[4]                = 0;
    }
    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_output(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    device_logits.copy_from_host(logits.data(), logits.size() * sizeof(std::uint16_t));
    device_output.fill(0xcd);
    if (stale) {
        const auto cells = stale_cells(expected, physical_rows, valid_rows);
        device_output.copy_from_host(cells.data(), cells.size() * sizeof(std::int32_t));
    }
    Tensor logits_tensor(device_logits.data(), DType::BF16, {physical_rows, tokens});
    Tensor output_tensor(device_output.data(), DType::I32, {tokens});
    ops::argmax(logits_tensor, output_tensor, valid_rows, nullptr);
    cuda_synchronize();
    const std::string label = "argmax NaN rows=" + std::to_string(physical_rows) +
                              " T=" + std::to_string(tokens) + (stale ? " stale cells" : "");
    int failures = verify_exact(
        label.c_str(),
        from_device<std::int32_t>(device_output.data(), static_cast<std::size_t>(tokens)),
        expected);
    failures += device_output.verify_guards((label + " output").c_str());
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
    failures += run_case(16, 16, 9, true);
    // One, two and four BF16 words per lane. The last vector crosses
    // valid_rows and has one, two or three live entries.
    for (const int physical : {131073, 131074, 131076}) {
        for (const int valid : {131069, 131070, 131071}) {
            failures += run_case(physical, valid, 9, true);
        }
        failures += run_case(physical, 131069, 1, true);
        failures += nan_case(physical, 131071, 9, true);
    }
    // Four columns just below and exactly at 1,024 original tiles.
    failures += run_case(131072, 130560, 4, true);
    failures += run_case(131072, 130561, 4, true);
    // A final coarse tile with one to seven live entries in its first vector.
    for (int tail = 1; tail < 8; ++tail) { failures += run_case(131080, 131072 + tail, 9, true); }
    failures += nan_case(131080, 131073, 9, true);
    // Exactly one tile and the smallest final tile, both with an odd physical stride.
    failures += run_case(515, 512, 9, true);
    failures += run_case(515, 513, 9, true);
    failures += nan_case(248320, 248077, 2);
    failures += nan_case(248320, 248077, 64);
    failures += nan_case(200, 200, 3);
    for (const int n : {8, 1024, 1032, 4096, 4104, 8192, 8200, 65537})
        failures += mapped_case(n, n + 8);
    failures += mapped_case(4096, 4103);
    failures += mapped_case(8191, 8192);
    // The tiled route leaves its cells as it finds them before the launch: an id that is no row
    // of the head, or a row of it, the winner's own among them, changes no answer.
    failures += run_case(248320, 248077, 1, true);
    failures += run_case(248320, 248077, 9, true);
    failures += run_case(248320, 248077, 64, true);
    failures += run_case(131072, 131072, 15, true);
    failures += run_case(202048, 202048, 9, true);
    failures += run_case(98560, 98304, 1, true);
    failures += run_case(98560, 98304, 4, true);
    failures += nan_case(248320, 248077, 2, true);
    failures += nan_case(248320, 248077, 64, true);
    std::cout << (failures ? "FAIL" : "OK") << " argmax\n";
    return failures ? 1 : 0;
}
