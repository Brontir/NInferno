#include "models/nemotron_h/pass_nemochonk.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

using namespace ninferno;
using namespace ninferno::models::nemotron_h;
using namespace ninferno::test;

int main() {
    DeviceContext device;
    constexpr int heads = 24, width = 12;
    Config c{};
    c.gdp              = {heads, 128, 64, 3};
    const int channels = c.gdp.conv_channels();
    LayoutBuilder builder;
    const auto layout = plan_linear_attention_state_pool(builder, {.layers         = 1,
                                                                   .conv_channels  = channels,
                                                                   .conv_width     = 3,
                                                                   .value_heads    = heads,
                                                                   .value_head_dim = 128,
                                                                   .key_head_dim   = 128,
                                                                   .slot_count     = 2});
    DeviceBuffer state(builder.finish(256)), scratch(gdp_fold_scratch_bytes(c, width));
    LinearAttentionStatePool pool({state.p, state.bytes}, layout);
    // Keep the recurrent update neutral. The convolution records hold the inputs,
    // with three distinct history columns followed by draft columns.
    // Ten accepted tokens still fit the split grid. Eleven and twelve
    // exercise the separate window commit and long expansion.
    DeviceBuffer zeros(heads * sizeof(float)), values(width * channels * 2);
    zeros.fill(0);
    values.fill(0);
    GdpWeights m{};
    m.a_log = m.dt_bias = Tensor(zeros.p, DType::FP32, {heads});
    std::vector<std::uint16_t> history((3 + width) * channels);
    for (int i = 0; i < 3 + width; ++i) {
        for (int j = 0; j < channels; ++j) {
            history[i * channels + j] = f32_to_bf16(static_cast<float>((j % 16) * 8 + i + 1));
        }
    }
    const auto inputs = to_device(history);
    GdnReplayRecordLayer rec{};
    rec.conv     = Tensor(static_cast<std::uint16_t*>(inputs.p) + 3 * channels, DType::BF16,
                          {channels, width, 1});
    rec.value    = Tensor(values.p, DType::BF16, {channels, width, 1});
    int failures = 0;
    for (int dest : {0, 1}) {
        for (int n = 1; n <= width; ++n) {
            CUDA_CHECK(cudaMemsetAsync(state.p, 0, state.bytes, device.stream));
            CUDA_CHECK(cudaMemcpyAsync(pool.conv_slot(0, 0).data, history.data(), 3 * channels * 2,
                                       cudaMemcpyHostToDevice, device.stream));
            const ops::GdnReplayFoldRow row{0, dest, n};
            gdp_verify_fold(c, m, rec, width, std::span(&row, 1), pool, 0,
                            {scratch.p, scratch.bytes}, device.execution_view());
            device.synchronize();
            const auto actual =
                from_device<std::uint16_t>(pool.conv_slot(0, dest).data, 3 * channels);
            const auto source = from_device<std::uint16_t>(pool.conv_slot(0, 0).data, 3 * channels);
            if (!std::equal(actual.begin(), actual.end(), history.begin() + n * channels) ||
                (dest != 0 && !std::equal(source.begin(), source.end(), history.begin()))) {
                std::cerr << "GDP fold mismatch with dest=" << dest << " committed=" << n
                          << " first channel=" << bf16_to_f32(actual[0]) << " expected=" << n + 1
                          << '\n';
                ++failures;
            }
        }
    }
    return failures != 0;
}
