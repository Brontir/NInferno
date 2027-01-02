#include "models/qwen3_5/program/prompt_columns.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (std::size_t width : {514U, 6144U, 10752U}) {
        const auto plane = width * 37;
        std::vector<unsigned char> data(plane * 2);
        for (std::size_t i = 0; i < data.size(); i++)
            data[i] = static_cast<unsigned char>(i * 31 + (i >> 6) + (i >> 14));
        unsigned char* device = nullptr;
        CUDA_CHECK(cudaMalloc(&device, data.size()));
        for (int count : {1, 2, 5, 8})
            for (bool scatter : {false, true}) {
                CUDA_CHECK(cudaMemcpyAsync(device, data.data(), data.size(), cudaMemcpyHostToDevice,
                                           stream));
                ninferno::models::qwen3_5::execution::PromptColumns batch{};
                auto expected = data;
                for (int i = 0; i < count; ++i) {
                    const auto from  = width * (scatter ? i : 4 * i + 1);
                    const auto to    = plane + width * (scatter ? 4 * i + 1 : i);
                    batch.columns[i] = {device + from, device + to};
                    std::copy_n(data.data() + from, width, expected.data() + to);
                }
                submit_prompt_columns(batch, count, width, stream);
                auto got = data;
                CUDA_CHECK(cudaMemcpyAsync(got.data(), device, data.size(), cudaMemcpyDeviceToHost,
                                           stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                if (got != expected) {
                    std::cerr << "prompt column or neighbour changed\n";
                    return 1;
                }
            }
        CUDA_CHECK(cudaFree(device));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}
