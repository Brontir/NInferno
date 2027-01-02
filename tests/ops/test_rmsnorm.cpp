#include "ninferno/ops/rmsnorm.h"
#include "ops/norm_test_common.h"
#include "core/device_class.h"
#include "core/device.h"
#include "core/decode_graph.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;
using namespace ninferno::test::norm;

namespace {

// BF16 RNE alone can incur almost 2^-8 relative error; the gross bound must
// contain that storage error as well as FP32 reduction/rsqrt error.
constexpr ReductionCriterion rmsnorm_bf16_criterion() {
    return {/*relative_l2*/ 1.85e-3, /*gross_absolute*/ 1.0e-5,
            /*gross_relative_to_max_reference*/ 3.95e-3};
}

std::vector<double> rmsnorm_oracle(const std::vector<float>& input,
                                   const std::vector<float>& weight, const Shape& shape,
                                   bool unit_offset) {
    std::vector<double> output(input.size());
    const auto row_count = static_cast<std::int64_t>(shape.rows) * shape.tokens;
    for (std::int64_t row = 0; row < row_count; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * shape.d;
        double sum_squares     = 0.0;
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double value = input[base + column];
            sum_squares += value * value;
        }
        const double inverse = 1.0 / std::sqrt(sum_squares / static_cast<double>(shape.d) + kEps);
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double gain     = static_cast<double>(weight[column]) + (unit_offset ? 1.0 : 0.0);
            output[base + column] = static_cast<double>(input[base + column]) * inverse * gain;
        }
    }
    return output;
}

int run_case(const char* label, const Shape& shape, bool unit_offset, std::uint32_t seed,
             float input_scale = 4.0F, bool bf16x2_unaligned = false, bool replay = false,
             int width = 0, int plane_rows = 0) {
    const std::size_t count = shape.elements();
    Shape physical          = shape;
    if (plane_rows) physical.rows = plane_rows;
    std::vector<float> input(physical.elements()), weight(shape.d);
    fill_uniform(input, seed, -input_scale, input_scale);
    fill_uniform(weight, seed + 1U, -1.5F, 1.5F);
    round_to_bf16(input);
    round_to_bf16(weight);
    weight[0] =
        unit_offset ? -1.0F : 0.0F; // Exact zero gain, without an intermediate BF16 gain cast.

    DeviceInput device_input  = make_input(input, bf16x2_unaligned);
    DeviceInput device_weight = make_input(weight, bf16x2_unaligned);
    const std::size_t leading = bf16x2_unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + count * sizeof(std::uint16_t));
    output.fill(0xff);
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    Tensor input_tensor = tensor_for(device_input.data, physical);
    if (plane_rows) input_tensor = input_tensor.slice(1, 1, shape.rows);
    Tensor weight_tensor(device_weight.data, DType::BF16, {shape.d});
    Tensor output_tensor = tensor_for(output_data, shape);
    if (width) {
        input_tensor = Tensor(device_input.data, DType::BF16,
                              {shape.d, shape.rows, width, shape.tokens / width});
        output_tensor =
            Tensor(output_data, DType::BF16, {shape.d, shape.rows, width, shape.tokens / width});
    }
    DeviceContext device;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    const auto launch = [&] {
        ops::rmsnorm(input_tensor, weight_tensor, kEps, unit_offset, output_tensor, device.stream);
    };
    int failures = 0;
    if (plane_rows && shape.tokens > 1) {
        Tensor bad = input_tensor;
        bad.nb[2]  = 2LL * shape.d * shape.rows - 2;
        try {
            ops::rmsnorm(bad, weight_tensor, kEps, false, output_tensor, device.stream);
            std::cerr << label << " accepted overlapping input planes\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
        if (phase) {
            for (auto& value : input) value = -value;
            for (auto& value : weight) value = -value;
            const std::size_t offset = bf16x2_unaligned ? 1 : 0;
            for (std::size_t i = 0; i < input.size(); ++i)
                device_input.expected[i + offset] = f32_to_bf16(input[i]);
            for (std::size_t i = 0; i < weight.size(); ++i)
                device_weight.expected[i + offset] = f32_to_bf16(weight[i]);
            CUDA_CHECK(cudaMemcpy(device_input.storage.p, device_input.expected.data(),
                                  device_input.expected.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(device_weight.storage.p, device_weight.expected.data(),
                                  device_weight.expected.size() * 2, cudaMemcpyHostToDevice));
        }
        output.fill(0xff);
        cuda_synchronize();
        if (replay && phase == 0) {
            definition.capture(device.stream, launch);
            graph.instantiate(definition);
        }
        if (replay)
            graph.launch(device.stream);
        else
            launch();
        cuda_synchronize(device.stream);
        // The oracle sees the logical rows in batch order. Skip the anchor
        // and any trailing columns outside the proposal window.
        std::vector<float> packed;
        if (plane_rows) {
            for (int b = 0; b < shape.tokens; ++b) {
                auto first = input.begin() + (b * plane_rows + 1) * shape.d;
                packed.insert(packed.end(), first, first + shape.rows * shape.d);
            }
        }
        const auto reference =
            rmsnorm_oracle(plane_rows ? packed : input, weight, shape, unit_offset);
        failures += verify_reduction(label, from_device_bf16(output_data, count), reference,
                                     rmsnorm_bf16_criterion());
        failures += verify_output_storage(std::string(label) + " output", output, bf16x2_unaligned);
        failures += verify_preserved(std::string(label) + " preserves input", device_input);
        failures += verify_preserved(std::string(label) + " preserves weight", device_weight);
    }
    return failures;
}

int run_store(int d) {
    const Shape shape{d, 3};
    std::vector<float> input(shape.elements()), gain(d);
    fill_uniform(input, 3118U, -4.f, 4.f);
    fill_uniform(gain, 3119U, -1.5f, 1.5f);
    auto src = make_input(input, false);
    auto w   = make_input(gain, false);
    Tensor x = tensor_for(src.data, shape), weight(w.data, DType::BF16, {d});
    const std::vector<std::int32_t> indices{4, 2, 0};
    auto row_ids = to_device(indices);
    Tensor rows(row_ids.p, DType::I32, {3});
    GuardedDeviceBuffer ref(2 * shape.elements()), frame(2 * shape.elements()), slots(2 * d * 5);
    slots.fill(0xcc);
    frame.fill(0xff);
    Tensor expected = tensor_for(ref.data(), shape), out = tensor_for(frame.data(), shape);
    Tensor store(slots.data(), DType::BF16, {d, 5});
    DeviceContext device;
    cuda_synchronize();
    ops::rmsnorm(x, weight, kEps, true, expected, device.stream);
    if (ops::try_rmsnorm_offset_store(x, weight, kEps, out, rows, out, device.stream)) return 1;
    if (!ops::try_rmsnorm_offset_store(x, weight, kEps, out, rows, store, device.stream)) return 1;
    cuda_synchronize(device.stream);
    const auto baseline = from_device<std::uint16_t>(ref.data(), shape.elements());
    const auto got      = from_device<std::uint16_t>(frame.data(), shape.elements());
    const auto bank     = from_device<std::uint16_t>(slots.data(), d * 5);
    if (got != baseline) return 1;
    for (int row = 0; row < 5; ++row)
        for (int j = 0; j < d; ++j)
            if (bank[row * d + j] != (row % 2 ? 0xcccc : baseline[(2 - row / 2) * d + j])) return 1;
    return frame.verify_guards("offset frame") + slots.verify_guards("offset store");
}

// Compare identical input prefixes across the one-CTA-per-SM boundary.
int run_offset_boundary() {
    const int rows  = device_class().sms;
    constexpr int d = 5120;
    const Shape full{d, rows + 1};
    std::vector<float> x(full.elements()), w(d);
    fill_uniform(x, 3093U, -4.f, 4.f);
    fill_uniform(w, 3094U, -1.5f, 1.5f);
    auto input = make_input(x, false);
    auto gain  = make_input(w, false);
    Tensor weight(gain.data, DType::BF16, {d});
    DeviceContext device;
    int failures = 0;
    std::vector<std::uint16_t> reference;
    for (int n : {rows + 1, rows, rows - 1}) {
        if (n <= 0) continue;
        const Shape shape{d, n};
        GuardedDeviceBuffer result(2 * shape.elements());
        result.fill(0xff);
        auto src = tensor_for(input.data, shape);
        auto dst = tensor_for(result.data(), shape);
        cuda_synchronize();
        ops::rmsnorm(src, weight, kEps, true, dst, device.stream);
        cuda_synchronize(device.stream);
        auto words = from_device<std::uint16_t>(result.data(), shape.elements());
        if (reference.empty()) {
            reference = words;
        } else {
            reference.resize(shape.elements());
            failures += verify_exact("rmsnorm offset prefix", words, reference);
        }
        failures += result.verify_guards("rmsnorm offset boundary");
    }
    failures += verify_preserved("rmsnorm offset input", input);
    failures += verify_preserved("rmsnorm offset gain", gain);
    return failures + run_case("rmsnorm offset graph", {d, 1, rows}, true, 1108U, 4.f, false, true);
}

int run_sum(int d, int batch) {
    constexpr int block = 16, depth = 5;
    const Shape shape{d, depth, batch};
    std::vector<float> x(d * block * batch), z(x.size()), w(d), sum;
    fill_uniform(x, 3091U, -2.f, 2.f);
    fill_uniform(z, 3092U, -2.f, 2.f);
    fill_uniform(w, 3093U, -1.5f, 1.5f);
    round_to_bf16(x);
    round_to_bf16(z);
    round_to_bf16(w);
    for (int b = 0; b < batch; ++b) {
        const int offset = (b * block + 1) * d;
        for (int i = 0; i < d * depth; ++i) sum.push_back(x[offset + i] + z[offset + i]);
    }
    round_to_bf16(sum);
    auto a = make_input(x, false), b = make_input(z, false), weight = make_input(w, false);
    const auto view = [&](void* data) {
        return Tensor(data, DType::BF16, {d, block, batch}).slice(1, 1, depth);
    };
    GuardedDeviceBuffer result(2 * shape.elements());
    auto out = tensor_for(result.data(), shape);
    Tensor gain(weight.data, DType::BF16, {d});
    DeviceContext device;
    const auto launch = [&](const Tensor& branch) {
        ops::rmsnorm_sum(view(a.data), branch, gain, kEps, out, device.stream);
    };
    auto bad = view(b.data);
    bad.nb[2] += 4;
    int failures = 0;
    try {
        launch(bad);
        ++failures;
    } catch (const std::invalid_argument&) {}
    cuda_synchronize();
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(device.stream, [&] { launch(view(b.data)); });
    graph.instantiate(definition);
    graph.launch(device.stream);
    cuda_synchronize(device.stream);
    failures += verify_reduction("rmsnorm_sum", from_device_bf16(result.data(), shape.elements()),
                                 rmsnorm_oracle(sum, w, shape, false), rmsnorm_bf16_criterion());
    return failures + result.verify_guards("rmsnorm_sum") + verify_preserved("residual", a) +
           verify_preserved("branch", b) + verify_preserved("gain", weight);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    for (int d : {2052, 2304, 2556, 2564, 2688, 2816, 3068}) {
        const auto label = "rmsnorm short ragged D=" + std::to_string(d);
        failures += run_case(label.c_str(), {d, 16}, false, 717U + d, 4.f, false, true);
        failures += run_case(label.c_str(), {d, 17}, false, 731U + d);
    }
    for (int d : {512, 2048, 2880, 4096, 5120, 5376, 6144, 6656, 7168}) {
        failures += run_sum(d, 1);
        failures += run_sum(d, 5);
    }
    for (int d : {319, 514, 2048, 2816, 4096, 5120, 6656, 8192}) {
        const auto label = "rmsnorm pitched proposal D=" + std::to_string(d);
        failures += run_case(label.c_str(), {d, 3, 5}, false, 2112U + d, 4.f, false, true, 0, 16);
        failures += run_case(label.c_str(), {d, 15, 2}, false, 2212U + d, 4.f, false, true, 0, 16);
    }
    failures +=
        run_case("rmsnorm unaligned planes", {2048, 1, 8}, false, 2101U, 4.f, true, true, 0, 2);
    for (int d : {512, 2048, 2816, 3584, 4096, 5120, 5376, 8192}) failures += run_store(d);
    failures += run_offset_boundary();
    failures += run_case("rmsnorm offset [5120,1]", {5120, 1}, true, 1101U);
    failures += run_case("rmsnorm offset [5120,128]", {5120, 128}, true, 1102U);
    failures += run_case("rmsnorm offset [5120,1024]", {5120, 1024}, true, 1107U);
    failures += run_case("rmsnorm offset [2048,7]", {2048, 7}, true, 1103U);
    failures += run_case("rmsnorm offset [256,24,7]", {256, 24, 7}, true, 1104U);
    failures += run_case("rmsnorm offset [256,2,1]", {256, 2}, true, 1105U);
    failures += run_case("rmsnorm offset [256,4,48]", {256, 4, 48}, true, 1106U);
    failures += run_case("rmsnorm plain [2048,1]", {2048, 1}, false, 1201U);
    // Even widths that are not a multiple of the CTA vector span take the ragged CTA pass.
    failures += run_case("rmsnorm offset [2816,1]", {2816, 1}, true, 1111U);
    failures += run_case("rmsnorm plain [2816,33]", {2816, 33}, false, 1112U);
    failures += run_case("rmsnorm offset [2880,5]", {2880, 5}, true, 1113U);
    failures += run_case("rmsnorm plain [2688,17]", {2688, 17}, false, 1114U);
    failures += run_case("rmsnorm offset [6656,3]", {6656, 3}, true, 1115U);
    failures += run_case("rmsnorm plain [514,9]", {514, 9}, false, 1116U);
    failures += run_case("rmsnorm plain [2048,128]", {2048, 128}, false, 1202U);
    failures += run_case("rmsnorm plain [128,32,7]", {128, 32, 7}, false, 1203U);
    failures += run_case("rmsnorm plain [128,8,128]", {128, 8, 128}, false, 1204U);
    failures += run_case("rmsnorm offset unaligned [128,32]", {128, 32}, true, 1301U, 4.0F, true);
    failures += run_case("rmsnorm plain unaligned [128,8]", {128, 8}, false, 1302U, 4.0F, true);
    failures += run_case("rmsnorm odd D319", {319, 11}, false, 1310U);
    failures += run_case("rmsnorm offset D384", {384, 11}, true, 1311U);
    failures += run_case("rmsnorm unaligned D512", {512, 11}, true, 1312U, 4.0F, true);
    failures += run_case("rmsnorm odd D513", {513, 11}, false, 1313U);
    failures += run_case("rmsnorm plain near-zero [128,32]", {128, 32}, false, 1303U, 1.0e-5F);
    for (int t = 1; t <= 128; ++t) {
        const bool graph = t == 1 || t == 2 || t == 7 || t == 8 || t == 15 || t == 16 || t == 31 ||
                           t == 32 || t == 63 || t == 64 || t == 65 || t == 96 || t == 127 ||
                           t == 128;
        for (bool offset : {false, true}) {
            const auto label =
                "rmsnorm hidden5120 T=" + std::to_string(t) + (offset ? " offset" : " plain");
            failures += run_case(label.c_str(), {5120, 1, t}, offset, 1400U + t, 4.f, false, graph);
        }
        for (int heads : {4, 24}) {
            const auto label =
                "rmsnorm QK256 H=" + std::to_string(heads) + " T=" + std::to_string(t);
            failures +=
                run_case(label.c_str(), {256, heads, t}, true, 1600U + t, 4.f, false, graph);
        }
    }
    for (int t : {129, 256, 1024, 2048})
        for (bool offset : {false, true})
            failures += run_case("rmsnorm hidden prefill", {5120, 1, t}, offset, 1700U + t, 4.f,
                                 false, true);
    for (int t : {129, 256, 1024, 2048})
        for (int heads : {4, 24})
            failures +=
                run_case("rmsnorm QK prefill", {256, heads, t}, true, 1750U + t, 4.f, false, true);
    for (int width : {2, 3, 8, 9, 15, 16})
        for (int batch : {1, 8}) {
            for (bool offset : {false, true})
                failures += run_case("rmsnorm hidden W/B", {5120, 1, width * batch}, offset,
                                     1800U + width, 4.f, false, true, width);
            for (int heads : {4, 24})
                failures += run_case("rmsnorm QK W/B", {256, heads, width * batch}, true,
                                     1900U + width, 4.f, false, true, width);
        }
    for (float scale : {0.0f, 1.e-5f, 4096.f})
        for (bool offset : {false, true}) {
            failures += run_case("rmsnorm hidden scale/unaligned", {5120, 1, 17}, offset, 2001U,
                                 scale, true, true);
            failures += run_case("rmsnorm QK scale/unaligned", {256, 4, 17}, offset, 2002U, scale,
                                 true, true);
        }
    std::cout << (failures ? "FAIL" : "OK") << " rmsnorm\n";
    return failures ? 1 : 0;
}
