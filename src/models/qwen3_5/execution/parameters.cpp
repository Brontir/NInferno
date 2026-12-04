#include "models/qwen3_5/execution/parameters.h"

#include "core/device.h"
#include "models/qwen3_5/execution/prepare.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninferno::models::qwen3_5::execution {
namespace {

// One FP32 device vector rewritten as BF16 (minus `offset`) into `staging` at its next slot.
struct Conversion {
    Tensor* target;
    float offset;
    std::size_t at = 0; // element offset in the staging buffer
};

void collect(BlockParameters& block, std::vector<Conversion>& out) {
    if (auto* a = std::get_if<AttentionParameters>(&block.mixer)) {
        // Stored as the multiplier (1 + w folded); the Qwen 3.5 Ops add the unit offset.
        out.push_back({&a->query_norm, 1.0F});
        out.push_back({&a->key_norm, 1.0F});
    } else if (auto* g = std::get_if<GdnParameters>(&block.mixer)) {
        out.push_back({&g->convolution, 0.0F});
        out.push_back({&g->norm, 0.0F});
    }
}

} // namespace

Parameters::Parameters(const Model& source)
    : PreparedParameters(prepare_parameters(source, true)), model(source) {
    if (!qwen4) { return; }
    std::vector<Conversion> conversions;
    for (auto& block : text.layers) { collect(block, conversions); }
    if (qwen4_mtp) { collect(qwen4_mtp->base, conversions); }
    std::size_t total = 0;
    for (auto& c : conversions) {
        if (c.target->dtype != DType::FP32 || !c.target->is_contiguous()) {
            throw std::invalid_argument("Qwen4: an FP32 vector parameter is expected");
        }
        c.at = total;
        total += static_cast<std::size_t>(c.target->numel());
        total = (total + 7) & ~std::size_t(7); // 16-byte aligned slots
    }
    std::vector<__nv_bfloat16> host(total);
    std::vector<float> values;
    // Load time, once: the weights' uploads (any stream) are finished before the host reads them.
    CUDA_CHECK(cudaDeviceSynchronize());
    for (const auto& c : conversions) {
        const auto n = static_cast<std::size_t>(c.target->numel());
        values.resize(n);
        CUDA_CHECK(
            cudaMemcpy(values.data(), c.target->data, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < n; ++i) {
            host[c.at + i] = __float2bfloat16_rn(values[i] - c.offset);
        }
    }
    qwen4_converted_ = DeviceBuffer(total * sizeof(__nv_bfloat16));
    qwen4_converted_.copy_from_host(host.data(), host.size() * sizeof(__nv_bfloat16));
    for (const auto& c : conversions) {
        auto* data = static_cast<__nv_bfloat16*>(qwen4_converted_.p) + c.at;
        *c.target  = Tensor(data, DType::BF16,
                            {c.target->ne[0], c.target->ne[1], c.target->ne[2], c.target->ne[3]});
    }
}

} // namespace ninferno::models::qwen3_5::execution
