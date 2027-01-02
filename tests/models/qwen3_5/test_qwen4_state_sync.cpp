#include "core/device.h"
#include "models/qwen3_5/execution/qwen4.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
using namespace ninferno;
using namespace ninferno::test;
namespace ex = ninferno::models::qwen3_5::execution;

// Preserve the two working pools and every earlier cut, including
// uncommitted lanes, the one-axis position and an untouched MTP layer.
bool check_prompt_images(DeviceContext& device) {
    constexpr int channels = 8192, rows = 3, columns = 7, layers = 2, slots = 4,
                  stride = 10 * channels;
    DeviceBuffer plane(std::size_t(slots) * stride * 4);
    CUDA_CHECK(cudaMemsetAsync(plane.p, 0, plane.bytes, device.stream));
    ex::Qwen4RuntimeState state;
    ex::qwen4_bind_state(state, Tensor(plane.p, DType::FP32, {channels, 10, slots}), 9, layers, 1,
                         rows);
    std::vector<std::int32_t> x(columns * 64 * layers);
    std::iota(x.begin(), x.end(), 1);
    auto raw = to_device_i32(x), idx = to_device_i32({2, 0});
    std::vector<int> ranks = {1, 2, 3, 4, 5, 7, 8}, rot = {13, 14, 15, 16, 17, 28, 29};
    auto p = to_device_i32(ranks), r = to_device_i32(rot);
    Tensor keys(raw.p, DType::BF16, {128, columns, layers});
    Tensor at(p.p, DType::I32, {columns}), rope(r.p, DType::I32, {columns});
    auto aux = [&](int i) { return static_cast<float*>(plane.p) + i * stride + 9 * channels; };
    const auto* table = static_cast<int*>(idx.p);
    ex::Qwen4TailPrompt prompts[2]{};
    prompts[0] = {
        table, 1, 0, {{aux(1), 2, {10, 9}}, {aux(2), 3, {11, 10}}, {aux(3), 5, {13, 12}}}};
    prompts[1] = {table + 1, 0, 5, {{aux(0), 7, {35, 34}}}};
    if (ex::qwen4_publish_prompt_tails(state, keys, at, rope, {prompts, 1}, device.stream))
        return false;
    if (!ex::qwen4_publish_prompt_tails(state, keys, at, rope, prompts, device.stream))
        return false;
    device.synchronize();
    std::vector<int> wanted(slots * stride, 0);
    for (int q = 0; q < 2; q++) {
        const auto& prompt = prompts[q];
        std::vector<std::vector<int>> kept(layers, std::vector<int>(256, 0));
        int pos = 0, begin = prompt.begin;
        for (const auto& part : prompt.cuts) {
            if (!part.aux) break;
            const int base = static_cast<int>(part.aux - static_cast<float*>(plane.p));
            std::copy_n(part.tokens, 2, wanted.begin() + base);
            for (int l = 0; l < layers; l++) {
                for (int t = begin; t < part.end; t++) {
                    if (ranks[t] / 4 != ranks[part.end - 1] / 4) continue;
                    if (ranks[t] % 4 == 0) pos = rot[t];
                    std::copy_n(x.begin() + 64 * (l * columns + t), 64,
                                kept[l].begin() + 64 * (ranks[t] % 4));
                }
                std::copy_n(kept[l].begin(), 256, wanted.begin() + base + 64 + 256 * l);
                std::fill_n(wanted.begin() + base + 64 + (layers + 1) * 256 + 3 * l, 3, pos);
            }
            begin = part.end;
        }
        for (int l = 0; l < layers; l++) {
            const int row = q ? 0 : 2;
            auto got      = from_device<int>(state.tail_keys[l].data, rows * 256);
            if (!std::equal(kept[l].begin(), kept[l].end(), got.begin() + row * 256)) return false;
            if (from_device<int>(state.tail_positions1[l].data, rows)[row] != pos) return false;
        }
    }
    const auto tokens = from_device<int>(state.token_history.data, 4);
    return tokens == std::vector<int>{35, 34, 13, 12} &&
           from_device<int>(plane, wanted.size()) == wanted;
}

// Store two live sequences into permuted slots, clear the working buffers,
// then restore to different rows. Invalid mappings must remain untouched.
bool check_shared_origin(DeviceContext& device) {
    constexpr int width = 8192, stride = 10 * width;
    std::vector<int> original(3 * stride);
    std::iota(original.begin(), original.end(), 90);
    auto plane = to_device_i32(original), slots = to_device_i32({2, 1}),
         rows = to_device_i32({1, 0});
    ex::Qwen4RuntimeState state;
    ex::qwen4_bind_state(state, Tensor(plane.p, DType::FP32, {width, 10, 3}), 9, 10, 1, 2);
    const ex::Qwen4Sources from{};
    ex::qwen4_state_load(state, static_cast<const int*>(slots.p), Tensor(rows.p, DType::I32, {2}),
                         2, device.stream, false, &from);
    device.synchronize();
    auto got       = from_device_i32(plane, original.size());
    const auto ids = from_device<int>(state.token_history.data, 6);
    for (int i = 1; i <= 2; ++i) {
        if (!std::equal(original.begin(), original.begin() + stride, got.begin() + i * stride) ||
            ids[2 * i] != original[9 * width] || ids[2 * i + 1] != original[9 * width + 1])
            return false;
    }
    return true;
}

bool check_roundtrip(DeviceContext& device, int trunk, int axes, bool mtp, bool restore = false) {
    constexpr int channels = 8192, slots = 4, rows = 6, keys = 128 * 4;
    const int layers = trunk + 1;
    DeviceBuffer plane(std::size_t(channels) * 10 * slots * sizeof(float));
    plane.fill(0);
    ex::Qwen4RuntimeState state;
    ex::qwen4_bind_state(state, Tensor(plane.p, DType::FP32, {channels, 10, slots}), 9, trunk, 1,
                         rows);
    auto slot       = to_device_i32({2, 0, -1, 3});
    auto src        = to_device_i32({4, 1, 3, -1});
    auto dst        = to_device_i32({0, 5, 3, -1});
    const auto* ids = static_cast<const std::int32_t*>(slot.p);
    std::vector<std::int32_t> tokens{2, 3, 5, 7, 11, 13, 17, 19};
    CUDA_CHECK(cudaMemcpyAsync(state.token_history.data, tokens.data(), tokens.size() * 4,
                               cudaMemcpyHostToDevice, device.stream));
    std::vector<std::uint16_t> v(rows * keys);
    for (int l = 0; l < layers; ++l) {
        std::iota(v.begin(), v.end(), 1 + l * rows * keys);
        CUDA_CHECK(cudaMemcpyAsync(state.tail_keys[l].data, v.data(), v.size() * 2,
                                   cudaMemcpyHostToDevice, device.stream));
        std::vector<int> pos(rows * 3), pos1(rows);
        std::iota(pos.begin(), pos.end(), 100 + l * 100);
        std::iota(pos1.begin(), pos1.end(), 5000 + l * 100);
        CUDA_CHECK(cudaMemcpyAsync(state.tail_positions[l].data, pos.data(), pos.size() * 4,
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(state.tail_positions1[l].data, pos1.data(), pos1.size() * 4,
                                   cudaMemcpyHostToDevice, device.stream));
        device.synchronize(); // The host arrays are reused or released on the next iteration.
    }
    ex::qwen4_state_store(state, ids, Tensor(src.p, DType::I32, {slots}), slots, axes,
                          device.stream, mtp);
    DeviceBuffer saved;
    if (restore) {
        saved             = DeviceBuffer(std::size_t(channels) * 10 * 2 * sizeof(float));
        state.round_slots = Tensor(saved.p, DType::FP32, {channels, 10, 2});
        ex::qwen4_ple_move_slots(state, ids, ids, 2, device.stream, true);
        CUDA_CHECK(cudaMemsetAsync(plane.p, 0, plane.bytes, device.stream));
    }
    CUDA_CHECK(cudaMemsetAsync(state.tail_storage.p, 0, state.tail_storage.bytes, device.stream));
    CUDA_CHECK(cudaMemsetAsync(state.token_history.data, 0, tokens.size() * 4, device.stream));
    if (restore) {
        ex::qwen4_return_slots(state, ids, Tensor(dst.p, DType::I32, {slots}), 2, device.stream);
    } else {
        ex::qwen4_state_load(state, ids, Tensor(dst.p, DType::I32, {slots}), slots, device.stream,
                             mtp);
    }
    device.synchronize();
    const auto actual = from_device<std::int32_t>(state.token_history.data, tokens.size());
    for (int i = 0; i < 2 * slots; ++i) {
        const int expected = !mtp && (i / 2 == 2 || i / 2 == 0) ? tokens[i] : 0;
        if (actual[i] != expected) return false;
    }
    for (int l = 0; l < layers; ++l) {
        const auto k  = from_device<std::uint16_t>(state.tail_keys[l].data, v.size());
        const auto p  = from_device<int>(state.tail_positions[l].data, 3 * rows);
        const auto p1 = from_device<int>(state.tail_positions1[l].data, rows);
        for (int r = 0; r < rows; ++r) {
            const int from    = r == 0 ? 4 : r == 5 ? 1 : -1;
            const bool active = from >= 0 && (mtp ? l == trunk : l < trunk);
            for (int i = 0; i < keys; ++i) {
                const int ref = active ? 1 + (l * rows + from) * keys + i : 0;
                if (k[r * keys + i] != ref) return false;
            }
            for (int i = 0; i < 3; ++i) {
                const int ref =
                    active ? (axes == 3 ? 100 + l * 100 + 3 * from + i : 5000 + l * 100 + from) : 0;
                if (p[3 * r + i] != ref || (i == 0 && p1[r] != ref)) return false;
            }
        }
    }
    return true;
}

bool check_stored_pair(DeviceContext& device) {
    constexpr int width = 8192;
    DeviceBuffer plane(std::size_t(width) * 10 * 2 * 4);
    plane.fill(0);
    ex::Qwen4RuntimeState state;
    ex::qwen4_bind_state(state, Tensor(plane.p, DType::FP32, {width, 10, 2}), 9, 0, 0, 2);
    auto slot = to_device_i32({1}), row = to_device_i32({0});
    const ex::Qwen4TokenTail tail{19273, -1};
    ex::qwen4_state_store(state, static_cast<const int*>(slot.p), Tensor(row.p, DType::I32, {1}), 1,
                          1, device.stream, false, {.prompt = &tail});
    device.synchronize();
    auto ids = from_device<int>(state.token_history.data, 4);
    auto aux = from_device<int>(static_cast<int*>(plane.p) + 19 * width, 2);
    return ids[2] == 19273 && ids[3] == -1 && aux == std::vector<int>{19273, -1};
}

bool check_slot_transfer(DeviceContext& device, int channels, bool keep) {
    constexpr int slots = 4;
    const int stride    = channels * 10;
    std::vector<float> expected(stride * slots);
    std::iota(expected.begin(), expected.end(), 1.0F);
    DeviceBuffer plane(expected.size() * sizeof(float)), saved(2 * stride * sizeof(float));
    auto tokens   = to_device_i32({2, 3, 5, 7, 11, 13, 17, 19});
    auto src      = to_device_i32({1, 2});
    auto dst      = to_device_i32({3, 2});
    auto inactive = to_device_i32({-1, -1});
    auto rollback = to_device_i32({0, 1});
    ex::Qwen4RuntimeState state;
    state.conv_history  = Tensor(plane.p, DType::FP32, {channels, 10, slots});
    state.token_history = Tensor(tokens.p, DType::I32, {2, slots});
    state.round_slots   = Tensor(saved.p, DType::FP32, {channels, 10, 2});
    CUDA_CHECK(cudaMemcpyAsync(plane.p, expected.data(), expected.size() * sizeof(float),
                               cudaMemcpyHostToDevice, device.stream));
    ex::qwen4_ple_move_slots(state, static_cast<const std::int32_t*>(src.p),
                             static_cast<const std::int32_t*>(dst.p), 2, device.stream, keep);
    if (keep) {
        ex::qwen4_return_slots(state, static_cast<const std::int32_t*>(rollback.p),
                               Tensor(inactive.p, DType::I32, {2}), 2, device.stream);
    }
    device.synchronize();
    std::copy_n(expected.begin() + stride, stride, expected.begin() + 3 * stride);
    if (keep) {
        std::copy_n(expected.begin() + stride, stride, expected.begin());
        std::copy_n(expected.begin() + 2 * stride, stride, expected.begin() + stride);
    }
    const std::vector<std::int32_t> history{2, 3, 5, 7, 11, 13, 5, 7};
    return from_device<float>(plane.p, expected.size()) == expected &&
           from_device<std::int32_t>(tokens.p, history.size()) == history;
}
} // namespace

int main() {
    DeviceContext device;
    if (!check_prompt_images(device)) return 1;
    if (!check_stored_pair(device)) return 1;
    for (int channels : {1024, 8192, 8196})
        for (bool keep : {false, true})
            if (!check_slot_transfer(device, channels, keep)) {
                std::cerr << "Slot transfer mismatch for " << channels << " channels, keep=" << keep
                          << '\n';
                return 1;
            }
    for (int trunk : {0, 1, 10, 16})
        for (int axes : {1, 3})
            for (bool mtp : {false, true}) {
                if (!check_roundtrip(device, trunk, axes, mtp) ||
                    (!mtp && !check_roundtrip(device, trunk, axes, false, true))) {
                    std::cerr << "Qwen4 state mismatch for layers=" << trunk << " axes=" << axes
                              << " mtp=" << mtp << '\n';
                    return 1;
                }
            }
    return check_shared_origin(device) ? 0 : 1;
}
