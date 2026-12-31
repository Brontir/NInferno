#include "core/arena.h"
#include "ninferno/ops/moe.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ninferno;
using namespace ninferno::test;

namespace {
Weight bf16_matrix(const DeviceBuffer& storage, int n, int k) {
    Weight w{};
    w.qtype  = QType::BF16;
    w.layout = QuantLayout::Contiguous;
    w.qdata = w.payload = storage.p;
    w.payload_bytes     = storage.bytes;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim                               = 2;
    return w;
}

bool check(int t, bool pdl) {
    constexpr int e = 16, h = 256, f = 128;
    std::vector<float> identity(e * h), up(e * f * h), down(e * h * f);
    // Each expert returns its one-based ID at column zero and zeros elsewhere.
    for (int i = 0; i < e; ++i) {
        identity[i * h + i] = 1;
        up[i * f * h]       = 1;
        down[i * h * f]     = static_cast<float>(i + 1);
    }
    auto router = to_device_bf16(identity), gu = to_device_bf16(up), dout = to_device_bf16(down);
    ops::MoeWeights weights{};
    weights.router  = bf16_matrix(router, e, h);
    weights.gate_up = bf16_matrix(gu, e * f, h);
    weights.down    = bf16_matrix(dout, e * h, f);
    ops::MoeConfig c{};
    c.top_k      = 1;
    c.scoring    = ops::MoeScoring::Sigmoid;
    c.activation = ops::MoeActivation::Relu2;
    c.pdl        = pdl;
    // Past a tile the calls of offloaded experts route first and compute tile by tile.
    weights.offloaded = t > ops::kMoeOffloadTile;
    std::vector<float> x(h * t), padded(h * t), logits(e * t);
    std::vector<std::uint16_t> expected(h * t);
    for (int row = 0; row < t; ++row) {
        x[row * h]       = 1;
        const int chosen = (row * 5 + 3) % e;
        // Exact ties must choose the lower ID.
        padded[row * h + chosen] = logits[row * e + chosen] = 1;
        padded[row * h + e - 1] = logits[row * e + e - 1] = 1;
        expected[row * h] = f32_to_bf16(static_cast<float>(chosen + 1));
    }
    auto dx = to_device_bf16(x), full = to_device_bf16(padded), packed = to_device_bf16(logits);
    Tensor input(dx.p, DType::BF16, {h, t}), ordinary(full.p, DType::BF16, {h, t}),
        scores(packed.p, DType::BF16, {e, t});
    GuardedDeviceBuffer result(h * t * 2);
    Tensor output(result.data(), DType::BF16, {h, t});
    DeviceBuffer scratch(std::max<std::size_t>(ops::moe_workspace_bytes(weights, c, 1, t), 256));
    auto run = [&](const Tensor* arg) {
        WorkspaceArena ws({scratch.p, scratch.bytes});
        ops::moe(input, weights, c, ops::MoeEpilogue::Store, output, ws, nullptr, arg);
        cuda_synchronize();
    };
    run(&ordinary);
    if (from_device<std::uint16_t>(output.data, h * t) != expected) return false;
    c.router_input_logits = true;
    result.fill(0xff);
    run(&scores);
    if (from_device<std::uint16_t>(output.data, h * t) != expected) return false;
    for (const Tensor* arg :
         {static_cast<const Tensor*>(nullptr), static_cast<const Tensor*>(&ordinary)}) {
        try {
            run(arg);
            return false;
        } catch (const std::invalid_argument&) {}
    }
    weights.router_bias = Tensor(packed.p, DType::BF16, {e});
    try {
        run(&scores);
        return false;
    } catch (const std::invalid_argument&) {}
    return result.verify_guards("projected MoE") == 0;
}
} // namespace

int main() {
    for (int t : {1, 4, 8, 17, 64, ops::kMoeOffloadTile + 1}) {
        for (bool pdl : {false, true}) {
            if (!check(t, pdl)) {
                std::cerr << "MoE projected logits failed at T=" << t << " pdl=" << pdl << '\n';
                return 1;
            }
        }
    }
    return 0;
}
