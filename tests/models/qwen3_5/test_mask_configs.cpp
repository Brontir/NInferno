#include "models/qwen3_5/program/mask_configs.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstring>
#include <vector>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    using namespace ninferno::models::qwen3_5;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    constexpr auto width = sizeof(ninferno::ops::SamplingConfig);
    for (unsigned count : {0u, 1u, 2u, 5u, 8u}) {
        std::vector<unsigned char> got(8 * width, 0xa7), expected = got;
        unsigned char* device = nullptr;
        CUDA_CHECK(cudaMalloc(&device, got.size()));
        CUDA_CHECK(cudaMemcpyAsync(device, got.data(), got.size(), cudaMemcpyHostToDevice, stream));
        ConfigCopies copies{};
        for (unsigned i = 0; i < count; i++) {
            ninferno::ops::SamplingConfig c{};
            c.temperature      = 0.25f * i;
            c.seed             = 3456 + i;
            c.token_mask_epoch = i + 99;
            c.token_mask       = reinterpret_cast<unsigned*>(device + i * width);
            const auto offset  = ((i * 3 + 5) % 8) * width;
            std::memcpy(expected.data() + offset, &c, width);
            auto& entry = copies.entries[i];
            entry.to    = device + offset;
            std::memcpy(entry.bytes, &c, width);
        }
        publish_prefill_configs(copies, count, stream);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), device, got.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(device));
        if (got != expected) return 1;
    }
}
