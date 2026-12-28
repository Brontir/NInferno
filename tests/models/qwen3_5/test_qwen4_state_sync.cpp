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

// Store two live sequences into permuted slots, clear the working buffers,
// then restore to different rows. Invalid mappings must remain untouched.
bool check_roundtrip(DeviceContext& device, int trunk, int axes, bool mtp, bool decode = false) {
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
    if (decode) {
        auto ids_now = to_device_i32({29, 31, 37, 41});
        ex::qwen4_decode_state_store(state, ids, Tensor(src.p, DType::I32, {slots}), slots, axes,
                                     static_cast<const std::int32_t*>(ids_now.p), device.stream);
        device.synchronize();
        tokens = {31, 2, 5, 7, 29, 11, 41, 17};
        if (from_device<std::int32_t>(state.token_history.data, tokens.size()) != tokens)
            return false;
    } else {
        ex::qwen4_state_store(state, ids, Tensor(src.p, DType::I32, {slots}), slots, axes,
                              device.stream, mtp);
    }
    CUDA_CHECK(cudaMemsetAsync(state.tail_storage.p, 0, state.tail_storage.bytes, device.stream));
    CUDA_CHECK(cudaMemsetAsync(state.token_history.data, 0, tokens.size() * 4, device.stream));
    auto dst_slots = to_device_i32({1, 0, -1, 3});
    if (decode) {
        ex::qwen4_decode_state_load(state, ids, static_cast<const std::int32_t*>(dst_slots.p),
                                    Tensor(dst.p, DType::I32, {slots}), slots, device.stream);
    } else {
        ex::qwen4_state_load(state, ids, Tensor(dst.p, DType::I32, {slots}), slots, device.stream,
                             mtp);
    }
    device.synchronize();
    const auto actual = from_device<std::int32_t>(state.token_history.data, tokens.size());
    for (int i = 0; i < 2 * slots; ++i) {
        const int restored = decode ? 1 : 2;
        const int expected = !mtp && (i / 2 == restored || i / 2 == 0)
                                 ? tokens[i / 2 == restored ? 4 + i % 2 : i]
                                 : 0;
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
    if (!mtp) {
        const auto row = to_device_i32({4});
        Tensor table(row.p, DType::I32, {1});
        ex::qwen4_prefill_state_store(state, 3, table, axes, 123, -1, device.stream);
        CUDA_CHECK(cudaMemsetAsync(state.token_history.data, 0, tokens.size() * 4, device.stream));
        ex::qwen4_prefill_state_load(state, 3, table, device.stream);
        device.synchronize();
        const auto prefill = from_device<std::int32_t>(state.token_history.data, tokens.size());
        if (prefill[6] != 123 || prefill[7] != -1) return false;
    }
    return true;
}
} // namespace

int main() {
    DeviceContext device;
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
    return 0;
}
