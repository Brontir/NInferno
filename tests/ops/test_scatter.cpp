#include "ninferno/ops/scatter.h"
#include "ninferno/ops/speculative_round.h"
#include "core/device.h"
#include "core/decode_graph.h"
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

std::vector<std::uint16_t> bit_pattern(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> values(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < count; ++i) {
        state     = state * 1664525u + 1013904223u;
        values[i] = static_cast<std::uint16_t>((state >> 16) ^ static_cast<std::uint32_t>(i));
    }
    return values;
}

int scatter_case(std::int32_t rows, const std::vector<std::int32_t>& indices,
                 std::int32_t destination_columns) {
    const std::int32_t source_columns = static_cast<std::int32_t>(indices.size());
    const auto source = bit_pattern(static_cast<std::size_t>(rows) * source_columns, 0x1324'68acu);
    const auto destination =
        bit_pattern(static_cast<std::size_t>(rows) * destination_columns, 0x9876'4321u);
    auto expected = destination;
    for (std::int32_t source_column = 0; source_column < source_columns; ++source_column) {
        const std::int32_t destination_column = indices[static_cast<std::size_t>(source_column)];
        for (std::int32_t row = 0; row < rows; ++row) {
            expected[static_cast<std::size_t>(destination_column) * rows + row] =
                source[static_cast<std::size_t>(source_column) * rows + row];
        }
    }

    GuardedDeviceBuffer device_source(source.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_indices(indices.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_destination(destination.size() * sizeof(std::uint16_t));
    device_source.copy_from_host(source.data(), source.size() * sizeof(std::uint16_t));
    device_indices.copy_from_host(indices.data(), indices.size() * sizeof(std::int32_t));
    device_destination.copy_from_host(destination.data(),
                                      destination.size() * sizeof(std::uint16_t));

    Tensor source_tensor(device_source.data(), DType::BF16, {rows, source_columns});
    Tensor indices_tensor(device_indices.data(), DType::I32, {source_columns});
    Tensor destination_tensor(device_destination.data(), DType::BF16, {rows, destination_columns});
    ops::scatter(source_tensor, indices_tensor, destination_tensor, nullptr);
    cuda_synchronize();

    const std::string label =
        "scatter D=" + std::to_string(rows) + " V=" + std::to_string(source_columns);
    int failures = 0;
    failures += verify_exact(
        label.c_str(), from_device<std::uint16_t>(device_destination.data(), destination.size()),
        expected);
    failures +=
        verify_exact((label + " preserves source").c_str(),
                     from_device<std::uint16_t>(device_source.data(), source.size()), source);
    failures +=
        verify_exact((label + " preserves indices").c_str(),
                     from_device<std::int32_t>(device_indices.data(), indices.size()), indices);
    failures += device_source.verify_guards((label + " source").c_str());
    failures += device_indices.verify_guards((label + " indices").c_str());
    failures += device_destination.verify_guards((label + " destination").c_str());
    device_destination.copy_from_host(destination.data(),
                                      destination.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer saved(source.size() * sizeof(std::uint16_t));
    Tensor frame(saved.data(), DType::BF16, {rows, source_columns});
    if (ops::try_scatter_copy(source_tensor, indices_tensor, destination_tensor, source_tensor,
                              nullptr))
        return 1;
    const bool joined =
        ops::try_scatter_copy(source_tensor, indices_tensor, destination_tensor, frame, nullptr);
    if (joined != (rows % 8 == 0)) return 1;
    cuda_synchronize();
    if (joined)
        failures += verify_exact("decode frame",
                                 from_device<std::uint16_t>(saved.data(), source.size()), source);
    failures +=
        verify_exact("continuation bank",
                     from_device<std::uint16_t>(device_destination.data(), destination.size()),
                     joined ? expected : destination);
    failures += device_destination.verify_guards("continuation bank");
    failures += saved.verify_guards("decode frame");
    return failures;
}

int extract_case(std::int32_t source_rows, std::int32_t destination_rows,
                 std::int32_t source_offset, std::int32_t tokens) {
    const auto source = bit_pattern(static_cast<std::size_t>(source_rows) * tokens, 0x1357'9bdfu);
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(destination_rows) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < destination_rows; ++row) {
            expected[static_cast<std::size_t>(token) * destination_rows + row] =
                source[static_cast<std::size_t>(token) * source_rows + source_offset + row];
        }
    }

    GuardedDeviceBuffer device_source(source.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_destination(expected.size() * sizeof(std::uint16_t));
    device_source.copy_from_host(source.data(), source.size() * sizeof(std::uint16_t));
    device_destination.fill(0xcd);
    Tensor source_tensor(device_source.data(), DType::BF16, {source_rows, tokens});
    Tensor destination_tensor(device_destination.data(), DType::BF16, {destination_rows, tokens});
    ops::extract_bf16_columns(source_tensor, source_offset, destination_tensor, nullptr);
    cuda_synchronize();

    const std::string label = "extract_bf16_columns source=" + std::to_string(source_rows) +
                              " offset=" + std::to_string(source_offset) +
                              " rows=" + std::to_string(destination_rows) +
                              " T=" + std::to_string(tokens);
    int failures = 0;
    failures += verify_exact(label.c_str(),
                             from_device<std::uint16_t>(device_destination.data(), expected.size()),
                             expected);
    failures +=
        verify_exact((label + " preserves source").c_str(),
                     from_device<std::uint16_t>(device_source.data(), source.size()), source);
    failures += device_source.verify_guards((label + " source").c_str());
    failures += device_destination.verify_guards((label + " destination").c_str());
    return failures;
}

// Rows [offset, offset + rows) of a wider tensor into dense storage and back into another's.
int copy_rows_case(std::int32_t wide, std::int32_t rows, std::int32_t offset, std::int32_t tokens) {
    const std::size_t count = static_cast<std::size_t>(wide) * tokens;
    const auto source       = bit_pattern(count, 0x5a5a'1234u);
    std::vector<std::uint16_t> dense(static_cast<std::size_t>(rows) * tokens), back(count, 0xcdcd);
    for (std::int32_t t = 0; t < tokens; ++t) {
        const auto from = source.begin() + static_cast<std::size_t>(t) * wide + offset;
        std::copy_n(from, rows, dense.begin() + static_cast<std::size_t>(t) * rows);
        std::copy_n(from, rows, back.begin() + static_cast<std::size_t>(t) * wide + offset);
    }
    GuardedDeviceBuffer device_source(count * 2), device_dense(dense.size() * 2),
        device_back(count * 2);
    device_source.copy_from_host(source.data(), count * 2);
    device_dense.fill(0xcd);
    device_back.fill(0xcd);
    const Tensor from(device_source.data(), DType::BF16, {wide, tokens});
    const Tensor middle(device_dense.data(), DType::BF16, {rows, tokens});
    const Tensor to(device_back.data(), DType::BF16, {wide, tokens});
    ops::copy_bf16_rows(from.slice(0, offset, rows), middle, nullptr);
    ops::copy_bf16_rows(middle, to.slice(0, offset, rows), nullptr);
    cuda_synchronize();
    const std::string label = "copy_bf16_rows " + std::to_string(rows) + " of " +
                              std::to_string(wide) + " from " + std::to_string(offset) +
                              " T=" + std::to_string(tokens);
    int failures = 0;
    failures += verify_exact(label.c_str(),
                             from_device<std::uint16_t>(device_dense.data(), dense.size()), dense);
    failures += verify_exact((label + " back").c_str(),
                             from_device<std::uint16_t>(device_back.data(), count), back);
    failures += device_dense.verify_guards((label + " dense").c_str());
    failures += device_back.verify_guards((label + " back").c_str());
    return failures;
}

int regroup_case(std::int32_t dim, std::int32_t groups, std::int32_t per, std::int32_t tokens) {
    const std::int32_t heads = groups * per;
    const auto source =
        bit_pattern(static_cast<std::size_t>(dim) * heads * tokens, 0x2468'ace1u + per);
    std::vector<std::uint16_t> expected(source.size());
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t g = 0; g < groups; ++g) {
            for (std::int32_t j = 0; j < per; ++j) {
                std::copy_n(
                    source.begin() + (static_cast<std::size_t>(t) * heads + g * per + j) * dim, dim,
                    expected.begin() + (static_cast<std::size_t>(t) * heads + j * groups + g) * dim);
            }
        }
    }
    GuardedDeviceBuffer device_source(source.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_destination(expected.size() * sizeof(std::uint16_t));
    device_source.copy_from_host(source.data(), source.size() * sizeof(std::uint16_t));
    device_destination.fill(0xcd);
    Tensor source_tensor(device_source.data(), DType::BF16, {dim, heads, tokens});
    Tensor destination_tensor(device_destination.data(), DType::BF16, {dim, heads, tokens});
    ops::regroup_bf16_heads(source_tensor, groups, destination_tensor, nullptr);
    cuda_synchronize();
    const std::string label = "regroup_bf16_heads D=" + std::to_string(dim) +
                              " groups=" + std::to_string(groups) + " per=" + std::to_string(per) +
                              " T=" + std::to_string(tokens);
    int failures = 0;
    failures += verify_exact(label.c_str(),
                             from_device<std::uint16_t>(device_destination.data(), expected.size()),
                             expected);
    failures +=
        verify_exact((label + " preserves source").c_str(),
                     from_device<std::uint16_t>(device_source.data(), source.size()), source);
    failures += device_source.verify_guards((label + " source").c_str());
    failures += device_destination.verify_guards((label + " destination").c_str());
    return failures;
}

int continuation_case(int width, int batch) {
    constexpr int rows = 5120, slots = 11;
    const auto hidden = bit_pattern(static_cast<std::size_t>(rows) * width * batch, 1709U + width);
    const auto initial = bit_pattern(static_cast<std::size_t>(rows) * slots, 1721U + batch);
    std::vector<std::int32_t> lanes{10, 2, 8, 0, 6, 4, 9, 1};
    lanes.resize(batch);
    std::vector<std::int32_t> selectors(batch);
    GuardedDeviceBuffer d_hidden(hidden.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_destination(initial.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_selected(static_cast<std::size_t>(rows) * batch * sizeof(std::uint16_t));
    DeviceBuffer d_lanes = to_device(lanes), d_selectors = to_device(selectors);
    d_hidden.copy_from_host(hidden.data(), d_hidden.bytes());
    Tensor h(d_hidden.data(), DType::BF16, {rows, width, batch});
    Tensor selected(d_selected.data(), DType::BF16, {rows, batch});
    Tensor dst(d_destination.data(), DType::BF16, {rows, slots});
    Tensor indices(d_lanes.p, DType::I32, {batch}), sel(d_selectors.p, DType::I32, {batch});
    DeviceContext context;
    cuda_synchronize();
    const auto launch = [&] {
        ops::speculative_select_accepted_hidden(h, sel, selected, context.stream);
        ops::scatter(selected, indices, dst, context.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    if (width == 16 && batch == 8) { definition.capture(context.stream, launch); graph.instantiate(definition); }
    int failures = 0;
    for (int phase = 0; phase < width; ++phase) {
        auto expected = initial;
        for (int b = 0; b < batch; ++b) {
            selectors[b] = (phase + 3 * b) % width;
            std::copy_n(hidden.begin() + static_cast<std::size_t>(b * width + selectors[b]) * rows,
                         rows, expected.begin() + static_cast<std::size_t>(lanes[b]) * rows);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_selectors.p, selectors.data(), d_selectors.bytes, cudaMemcpyHostToDevice, context.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_destination.data(), initial.data(), d_destination.bytes(), cudaMemcpyHostToDevice, context.stream));
        if (graph.ready()) graph.launch(context.stream); else launch();
        context.synchronize();
        failures += verify_exact("continuation slots", from_device<std::uint16_t>(d_destination.data(), expected.size()), expected);
    }
    failures += verify_exact("continuation input unchanged", from_device<std::uint16_t>(d_hidden.data(), hidden.size()), hidden);
    failures += verify_exact("continuation lanes unchanged", from_device<std::int32_t>(d_lanes, batch), lanes);
    failures += d_hidden.verify_guards("continuation input");
    failures += d_selected.verify_guards("continuation selected");
    failures += d_destination.verify_guards("continuation destination");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    for (int width : {2, 7, 16})
        for (int batch : {1, 8}) failures += continuation_case(width, batch);
    failures += continuation_case(5, 3);
    failures += scatter_case(5120, {4, 0, 7, 2}, 9);
    failures += scatter_case(2048, {5, 1, 3}, 7);
    failures += scatter_case(1032, {3, 2, 0}, 4);
    failures += scatter_case(1024, {0, 2, 1}, 4);
    failures += scatter_case(1023, {0, 2, 1}, 4);
    // Exercise partial final packets at the one-tile boundary, and
    // mapped layers on either side of the column and payload limits.
    for (int rows : {1024, 1032, 1272, 1280, 2816, 5376}) {
        for (int columns : {1, 16, 32, 33}) {
            failures += copy_rows_case(3 * rows, rows, rows, columns);
        }
    }
    for (int rows : {16'384, 16'392}) failures += copy_rows_case(2 * rows, rows, 8, 32);
    failures += copy_rows_case(33'280, 6'656, 13'312, 8);
    failures += copy_rows_case(53'248, 46'592, 6'656, 2);
    failures += copy_rows_case(24, 24, 0, 5);
    failures += copy_rows_case(100, 30, 7, 3); // not whole vectors
    failures += extract_case(10240, 6144, 4096, 6);
    failures += extract_case(8192, 2048, 2048, 1);
    failures += regroup_case(128, 16, 2, 1);
    failures += regroup_case(128, 16, 2, 37);
    failures += regroup_case(64, 2, 2, 5);
    failures += regroup_case(128, 8, 4, 3);
    failures += regroup_case(128, 16, 3, 1);  // Qwen3.8-27B: 16 key heads, 48 value heads
    failures += regroup_case(128, 16, 3, 23);
    failures += regroup_case(64, 4, 1, 2);
    failures += regroup_case(128, 19, 3, 7);
    failures += regroup_case(128, 16, 3, 170);
    failures += regroup_case(128, 16, 3, 171);
    std::cout << (failures ? "FAIL" : "OK")
              << " scatter, extract_bf16_columns and regroup_bf16_heads\n";
    return failures ? 1 : 0;
}
