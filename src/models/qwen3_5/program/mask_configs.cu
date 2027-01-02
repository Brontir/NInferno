#include "models/qwen3_5/program/mask_configs.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ninferno::models::qwen3_5 {
namespace {

__global__ void publish_configs(const __grid_constant__ ConfigCopies list) {
    const auto& item = list.entries[blockIdx.x];
    for (unsigned i = threadIdx.x; i < sizeof(item.bytes); i += blockDim.x)
        static_cast<unsigned char*>(item.to)[i] = item.bytes[i];
}

} // namespace

void publish_prefill_configs(const ConfigCopies& copies, unsigned count, cudaStream_t stream) {
    if (!count) return;
    if (count > kMaximumConcurrency)
        throw std::invalid_argument("too many sampling configurations");
    if (count == 1) {
        auto& item = copies.entries[0];
        CUDA_CHECK(cudaMemcpyAsync(item.to, item.bytes, sizeof(item.bytes), cudaMemcpyHostToDevice,
                                   stream));
        return;
    }
    publish_configs<<<count, 128, 0, stream>>>(copies);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::models::qwen3_5
