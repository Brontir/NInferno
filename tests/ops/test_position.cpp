#include "core/device.h"
#include "ninferno/ops/position.h"
#include "ops/op_tester.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {

int fill_case(std::int32_t count, std::int32_t start) {
    std::vector<std::int32_t> expected(static_cast<std::size_t>(count));
    for (std::int32_t i = 0; i < count; ++i) { expected[static_cast<std::size_t>(i)] = start + i; }

    GuardedDeviceBuffer output(static_cast<std::size_t>(count) * sizeof(std::int32_t));
    output.fill(0xcd);
    Tensor output_tensor(output.data(), DType::I32, {count});
    ops::fill_i32_positions(output_tensor, start, nullptr);
    cuda_synchronize();

    const std::string label =
        "fill_i32_positions T=" + std::to_string(count) + " start=" + std::to_string(start);
    int failures = verify_exact(
        label.c_str(), from_device<std::int32_t>(output.data(), expected.size()), expected);
    failures += output.verify_guards(label.c_str());
    return failures;
}

int offset_case(std::int32_t count, std::int32_t delta_value, bool in_place) {
    std::vector<std::int32_t> source(static_cast<std::size_t>(count));
    std::vector<std::int32_t> expected(static_cast<std::size_t>(count));
    for (std::int32_t i = 0; i < count; ++i) {
        source[static_cast<std::size_t>(i)]   = 131072 + 3 * i + (i % 5);
        expected[static_cast<std::size_t>(i)] = source[static_cast<std::size_t>(i)] + delta_value;
    }
    const std::vector<std::int32_t> delta{delta_value};

    GuardedDeviceBuffer device_source(source.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_delta(sizeof(std::int32_t));
    GuardedDeviceBuffer device_output(source.size() * sizeof(std::int32_t));
    device_source.copy_from_host(source.data(), source.size() * sizeof(std::int32_t));
    device_delta.copy_from_host(delta.data(), sizeof(std::int32_t));
    device_output.fill(0xcd);

    Tensor source_tensor(device_source.data(), DType::I32, {count});
    Tensor delta_tensor(device_delta.data(), DType::I32, {1});
    Tensor output_tensor(device_output.data(), DType::I32, {count});
    Tensor& destination = in_place ? source_tensor : output_tensor;
    ops::offset_i32_positions(source_tensor, delta_tensor, destination, nullptr);
    cuda_synchronize();

    const std::string label = "offset_i32_positions T=" + std::to_string(count) +
                              (in_place ? " in-place" : " out-of-place");
    int failures =
        verify_exact(label.c_str(),
                     from_device<std::int32_t>(
                         in_place ? device_source.data() : device_output.data(), expected.size()),
                     expected);
    if (!in_place) {
        failures +=
            verify_exact((label + " preserves source").c_str(),
                         from_device<std::int32_t>(device_source.data(), source.size()), source);
    }
    failures += verify_exact((label + " preserves delta").c_str(),
                             from_device<std::int32_t>(device_delta.data(), delta.size()), delta);
    failures += device_source.verify_guards((label + " source").c_str());
    failures += device_delta.verify_guards((label + " delta").c_str());
    if (!in_place) { failures += device_output.verify_guards((label + " destination").c_str()); }
    return failures;
}

int lane_offset_case(int width, int batch, int axes, bool in_place) {
    const int lane_size = width * axes;
    std::vector<std::int32_t> source(lane_size * batch), delta(batch), expected(source.size());
    for (int b = 0; b < batch; ++b) {
        delta[b] = 512 * b - 37;
        for (int i = 0; i < lane_size; ++i) source[b * lane_size + i] = 131072 + 7 * b + 3 * i;
    }
    GuardedDeviceBuffer input(source.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer offsets(delta.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer output(input.bytes());
    input.copy_from_host(source.data(), input.bytes());
    offsets.copy_from_host(delta.data(), offsets.bytes());
    output.fill(0xcd);
    auto* destination = in_place ? input.data() : output.data();
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda_synchronize();
    const auto launch = [&] {
        for (int b = 0; b < batch; ++b) {
            Tensor src(static_cast<std::int32_t*>(input.data()) + b * lane_size, DType::I32, {lane_size});
            Tensor dst(static_cast<std::int32_t*>(destination) + b * lane_size, DType::I32, {lane_size});
            Tensor d(static_cast<std::int32_t*>(offsets.data()) + b, DType::I32, {1});
            ops::offset_i32_positions(src, d, dst, stream);
        }
    };
    launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (width == 16 && batch == 8) {
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch();
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2; ++replay) {
            for (auto& value : delta) value += 7;
            CUDA_CHECK(cudaMemcpyAsync(input.data(), source.data(), input.bytes(), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(offsets.data(), delta.data(), offsets.bytes(), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (int b = 0; b < batch; ++b)
        for (int i = 0; i < lane_size; ++i)
            expected[b * lane_size + i] = source[b * lane_size + i] + delta[b];
    int failures = verify_exact("lane offsets", from_device<std::int32_t>(destination, expected.size()), expected);
    if (!in_place)
        failures += verify_exact("lane source unchanged", from_device<std::int32_t>(input.data(), source.size()), source);
    failures += verify_exact("lane delta unchanged", from_device<std::int32_t>(offsets.data(), delta.size()), delta);
    failures += input.verify_guards("lane source");
    failures += output.verify_guards("lane destination");
    failures += offsets.verify_guards("lane deltas");
    return failures;
}

// One buffer holds the five vectors back to back (as a decode round's ingress and egress do), so
// the guards around it catch a write past any of them.
int feed_case(std::int32_t count) {
    const auto n = static_cast<std::size_t>(count);
    std::vector<std::int32_t> host(5 * n);
    for (std::size_t i = 0; i < n; ++i) {
        host[i]         = 262000 + 13 * static_cast<std::int32_t>(i); // sampled
        host[n + i]     = -1;                                         // record
        host[2 * n + i] = 7;                                          // tokens
        host[3 * n + i] = 4095 + static_cast<std::int32_t>(i);        // cache positions
        host[4 * n + i] = 4095 + static_cast<std::int32_t>(i) + 9;    // RoPE positions
    }
    std::vector<std::int32_t> expected = host;
    for (std::size_t i = 0; i < n; ++i) {
        expected[n + i]     = host[i];
        expected[2 * n + i] = host[i];
        expected[3 * n + i] += 1;
        expected[4 * n + i] += 1;
    }

    GuardedDeviceBuffer buffer(host.size() * sizeof(std::int32_t));
    buffer.copy_from_host(host.data(), buffer.bytes());
    auto* base = static_cast<std::int32_t*>(buffer.data());
    const auto vector = [&](std::size_t index) {
        return Tensor(base + index * n, DType::I32, {count});
    };
    const Tensor sampled = vector(0);
    Tensor record        = vector(1);
    Tensor tokens        = vector(2);
    Tensor cache         = vector(3);
    Tensor rope          = vector(4);
    ops::feed_sampled_tokens(sampled, record, tokens, cache, rope, nullptr);
    cuda_synchronize();

    const std::string label = "feed_sampled_tokens B=" + std::to_string(count);
    int failures = verify_exact(label.c_str(),
                                from_device<std::int32_t>(buffer.data(), host.size()), expected);
    failures += buffer.verify_guards(label.c_str());

    bool refused = false;
    try {
        ops::feed_sampled_tokens(sampled, record, record, cache, rope, nullptr);
    } catch (const std::invalid_argument&) { refused = true; }
    if (!refused) {
        std::cout << "FAIL " << label << ": aliased outputs were accepted\n";
        ++failures;
    }
    return failures;
}

int test_f1() {
    int failures = 0;
    for (int n : {1, 3, 7, 31, 33}) {
        auto buf = to_device(std::vector<int>(2 * n + 2, -53));
        Tensor slots(buf.p, DType::I32, {2 * n + 2});
        auto delta = slots.slice(0, 0, 1), p = slots.slice(0, 1, n), r = slots.slice(0, n + 1, n),
             end = slots.slice(0, 2 * n + 1, 1);
        ops::mtp_seed_positions(120000, delta, p, r, end, nullptr);
        cuda_synchronize();
        auto got = from_device<int>(buf.p, 2 * n + 2);
        if (got[0] != -53 || got.back() != 120000 + n) ++failures;
        for (int i = 0; i < n; ++i)
            if (got[1 + i] != 120000 + i || got[1 + n + i] != 119947 + i) ++failures;
        try {
            ops::mtp_seed_positions(11, delta, p, p, end, nullptr);
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    return failures;
}

int test_f2() {
    int bad = 0;
    for (int n : {1, 257, 4096})
        for (bool final : {false, true})
            for (bool separate : {false, true}) {
                auto buf = to_device(std::vector<int>(2 * n + 2, -1));
                Tensor slots(buf.p, DType::I32, {2 * n + 2});
                auto p = slots.slice(0, 0, n), r = slots.slice(0, n, n),
                     a = slots.slice(0, 2 * n, 1), b = slots.slice(0, 2 * n + 1, 1);
                ops::prefill_positions(p, separate ? &r : nullptr, final ? &a : nullptr,
                                       final ? &b : nullptr, 233, -104, nullptr);
                cuda_synchronize();
                auto got = from_device<int>(buf.p, 2 * n + 2);
                if (got[2 * n] != (final ? 233 + n : -1) ||
                    got[2 * n + 1] != (final ? 129 + n : -1))
                    ++bad;
                for (int i = 0; i < n; ++i)
                    if (got[i] != 233 + i || got[n + i] != (separate ? 129 + i : -1)) ++bad;
                try {
                    ops::prefill_positions(p, &r, &a, &a, 0, 0, nullptr);
                    ++bad;
                } catch (const std::invalid_argument&) {}
            }
    return bad;
}

int test_f3() {
    int bad = 0;
    for (int n : {1, 8, 33}) {
        std::vector<int> expected(n);
        for (int i = 0; i < n; ++i) expected[i] = i * i;
        auto input  = to_device(expected);
        auto output = to_device(expected);
        Tensor x(input.p, DType::I32, {n}), y(output.p, DType::I32, {n});
        ops::offset_i32_immediate(x, -1, y, nullptr);
        cuda_synchronize();
        bad += verify_exact("offset source", from_device<int>(input.p, n), expected);
        for (auto& t : expected) --t;
        bad += verify_exact("offset output", from_device<int>(output.p, n), expected);
        ops::offset_i32_immediate(y, -7, y, nullptr);
        cuda_synchronize();
        for (auto& t : expected) t -= 7;
        bad += verify_exact("in-place offset", from_device<int>(output.p, n), expected);
    }
    return bad;
}

int test_f4() {
    int bad = 0;
    for (int n : {1, 2, 17, 257, 4096}) {
        std::vector<int> expected(n);
        for (int i = 0; i < n; ++i) expected[i] = i * i;
        auto input  = to_device(expected);
        auto output = to_device(expected);
        auto token  = to_device(std::vector<int>{524288});
        Tensor x(input.p, DType::I32, {n}), y(output.p, DType::I32, {n}),
            b(token.p, DType::I32, {1});
        ops::mtp_final_ids(x, b, y, nullptr);
        cuda_synchronize();
        expected.erase(expected.begin());
        expected.push_back(524288);
        bad += verify_exact("MTP final shifted IDs", from_device<int>(output.p, n), expected);
        try {
            ops::mtp_final_ids(x, b, x, nullptr);
            ++bad;
        } catch (const std::invalid_argument&) {}
    }
    return bad;
}

int test_f5() {
    int bad = 0;
    for (bool spec : {false, true}) {
        auto buf = to_device(std::vector<int>{7, 4, 9137, -17});
        Tensor x(buf.p, DType::I32, {4});
        auto p = x.slice(0, 0, 1), step = x.slice(0, 1, 1), pending = x.slice(0, 2, 1),
             first = x.slice(0, 3, 1);
        ops::prime_session(p, step, 9432, spec ? &pending : nullptr, spec ? &first : nullptr,
                           nullptr);
        cuda_synchronize();
        bad += verify_exact("session counters", from_device<int>(buf.p, 4),
                            std::vector<int>{9432, int(spec), 9137, spec ? 9137 : -17});
        try {
            ops::prime_session(p, step, 2, &pending, &step, nullptr);
            ++bad;
        } catch (const std::invalid_argument&) {}
    }
    return bad;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    for (int width = 2; width <= 16; ++width)
        for (int batch : {1, 8})
            for (int axes : {1, 3})
                for (bool in_place : {false, true})
                    failures += lane_offset_case(width, batch, axes, in_place);
    failures += test_f1();
    failures += test_f2();
    failures += test_f3();
    failures += test_f4();
    failures += test_f5();
    failures += fill_case(1, 0);
    failures += fill_case(6, 262144);
    failures += fill_case(1024, 131072);
    failures += offset_case(1, -17, false);
    failures += offset_case(6, 31, true);
    failures += offset_case(1024, -257, false);
    failures += feed_case(1);
    failures += feed_case(8);
    failures += feed_case(300);
    std::cout << (failures ? "FAIL" : "OK") << " position\n";
    return failures ? 1 : 0;
}
