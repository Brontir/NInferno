#include "models/qwen3_5/program/prompt_columns.h"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>

namespace ninferno::models::qwen3_5::execution {
namespace {

__global__ void land_columns(const __grid_constant__ PromptColumns list, unsigned vectors) {
    const auto item  = list.columns[blockIdx.y];
    const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < vectors) static_cast<uint4*>(item.dst)[i] = static_cast<const uint4*>(item.src)[i];
}

} // namespace

void submit_prompt_columns(const PromptColumns& list, int count, std::size_t bytes,
                           cudaStream_t stream) {
    if (count < 0 || count > 32 || bytes == 0)
        throw std::invalid_argument("invalid joint prompt columns");
    if (count == 0) return;
    bool vectorize = count >= 2 && bytes <= 65536 && bytes % 16 == 0;
    for (int i = 0; vectorize && i < count; ++i) {
        const auto& p = list.columns[i];
        vectorize =
            (reinterpret_cast<std::uintptr_t>(p.src) | reinterpret_cast<std::uintptr_t>(p.dst)) %
                16 ==
            0;
    }
    if (!vectorize) {
        for (int i = 0; i < count; ++i) {
            const auto& p = list.columns[i];
            CUDA_CHECK(cudaMemcpyAsync(p.dst, p.src, bytes, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    const unsigned vectors = static_cast<unsigned>(bytes / 16);
    land_columns<<<dim3((vectors + 127) / 128, count), 128, 0, stream>>>(list, vectors);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::models::qwen3_5::execution
