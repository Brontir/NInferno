#include "models/qwen3_5/program/mtp_prompt.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <array>
#include <stdexcept>

int main() {
    using namespace ninferno::models::qwen3_5::execution;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::array<int, 16> values{1, 2, 3, 4, 5, 6, 30, 99, -1, -1, -1, -1, -1, -1, -1, -1};
    int* data = nullptr;
    CUDA_CHECK(cudaMalloc(&data, sizeof(values)));
    CUDA_CHECK(
        cudaMemcpyAsync(data, values.data(), sizeof(values), cudaMemcpyHostToDevice, stream));
    ShiftedPrompt rows{};
    rows.ends[0] = {0, -1, 8};
    rows.ends[1] = {1, 0, 0};
    rows.ends[2] = {4, -1, 12};
    rows.ends[3] = {5, 1, 0};
    assemble_mtp_prompt(rows, 4, 6, data, data + 6, data + 8, data + 14, stream);
    CUDA_CHECK(
        cudaMemcpyAsync(values.data(), data, sizeof(values), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool bad = false;
    try {
        assemble_mtp_prompt(rows, 4, 7, data, data + 6, data + 8, data + 14, stream);
    } catch (const std::invalid_argument&) { bad = true; }
    CUDA_CHECK(cudaFree(data));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return bad && values ==
                       std::array<int, 16>{1, 2, 3, 4, 5, 6, 30, 99, 8, 30, 4, 5, 12, 99, 0, -1}
               ? 0
               : 1;
}
