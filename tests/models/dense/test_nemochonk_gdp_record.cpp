#include "models/nemotron_h/pass_nemochonk.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninferno;
using namespace ninferno::models::nemotron_h;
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

bool check(DeviceContext& device, int t) {
    constexpr int heads = 24, hidden = 128;
    Config c{};
    c.gdp          = {heads, 128, 64, 3};
    c.hidden_size  = hidden;
    c.rms_norm_eps = 1.e-6f;
    const auto& g  = c.gdp;
    const int C = g.conv_channels(), P = g.in_rows(), R = g.gate_rows();
    LayoutBuilder state_layout, record_layout;
    const auto slots  = plan_linear_attention_state_pool(state_layout, {.layers         = 1,
                                                                        .conv_channels  = C,
                                                                        .conv_width     = 3,
                                                                        .value_heads    = heads,
                                                                        .value_head_dim = 128,
                                                                        .key_head_dim   = 128,
                                                                        .slot_count     = 1});
    const auto fields = plan_gdn_replay_records(record_layout, {1, 1, t, C, 1, 1, 1, C});
    DeviceBuffer state(state_layout.finish(256)), record(record_layout.finish(256));
    LinearAttentionStatePool pool({state.p, state.bytes}, slots);
    GdnReplayRecords records({record.p, record.bytes}, fields);
    auto slot = to_device_i32({0});
    Bindings binding{};
    binding.slots   = Tensor(slot.p, DType::I32, {1});
    binding.mamba   = &pool;
    binding.records = &records;

    // One nonzero per projection row makes the expected BF16 projection exact.
    // A unit last tap makes the output independent of previous columns.
    std::vector<float> x(hidden * t), up(P * hidden), down(hidden * R), taps(4 * C);
    for (int i = 0; i < t; ++i) x[i * hidden] = i % 2 == 0 ? 1.f : 0.5f;
    for (int i = 0; i < P; ++i) up[i * hidden] = float(i % 15 + 1) / 32.f;
    for (int i = 0; i < hidden; ++i) down[i * R + i] = 1;
    for (int i = 0; i < C; ++i) taps[i * 4 + 3] = 1;
    auto dx = to_device_bf16(x), gu = to_device_bf16(up), gd = to_device_bf16(down);
    auto tap = to_device_bf16(taps), weight = to_device_bf16(std::vector<float>(R, 1.f));
    auto zeros = to_device_f32(std::vector<float>(heads));
    Layer layer{};
    auto& m           = layer.gdp.emplace();
    m.in_proj         = ops::SingleProjectionWeight{bf16_matrix(gu, P, hidden)};
    m.out_proj.weight = bf16_matrix(gd, hidden, R);
    m.conv_weight     = Tensor(tap.p, DType::BF16, {4, C});
    m.output_norm     = Tensor(weight.p, DType::BF16, {R});
    m.a_log = m.dt_bias = Tensor(zeros.p, DType::FP32, {heads});
    DeviceArena work(64 * 1024 * 1024);
    DeviceBuffer out(hidden * t * 2);
    Tensor input(dx.p, DType::BF16, {hidden, t}), output(out.p, DType::BF16, {hidden, t});
    auto run = [&]() {
        CUDA_CHECK(cudaMemsetAsync(state.p, 0, state.bytes, device.stream));
        gdp_block(work, c, layer, input, binding, output, device);
        device.synchronize();
        return from_device<std::uint16_t>(out, hidden * t);
    };
    const auto verify = run();
    const auto rec    = records.layer(0, 1);
    const auto values = from_device<std::uint16_t>(rec.value.data, C * t);
    const auto inputs = from_device<std::uint16_t>(rec.conv.data, C * t);
    for (int i = 0; i < t; ++i) {
        for (int j = 0; j < C; ++j)
            if (inputs[i * C + j] != f32_to_bf16(x[i * hidden] * up[j * hidden])) return false;
        for (int j = 0; j < g.beta_rows() + heads; ++j)
            if (values[i * C + j] != f32_to_bf16(x[i * hidden] * up[(C + j) * hidden]))
                return false;
    }
    binding.records = nullptr;
    return run() == verify &&
           std::any_of(verify.begin(), verify.end(), [](auto v) { return v != 0; });
}
} // namespace

int main() {
    DeviceContext device;
    // H24 crosses the 256-head expansion boundary between ten and eleven tokens.
    for (int t : {2, 4, 10, 11, 12}) {
        if (!check(device, t)) {
            std::cerr << "GDP verify output or record mismatch for T=" << t << '\n';
            return 1;
        }
    }
    return 0;
}
