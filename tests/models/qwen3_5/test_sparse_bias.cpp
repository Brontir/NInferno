#include "models/qwen3_5/program/sparse_bias.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <cstring>
#include <vector>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    constexpr int domain = 65536;
    using Word           = float;
    Word* table          = nullptr;
    std::vector<Word> host(3 * domain, Word(17)), expected = host;
    const auto bytes = host.size() * sizeof(Word);
    CUDA_CHECK(cudaMalloc(&table, bytes));
    CUDA_CHECK(cudaMemcpyAsync(table, host.data(), bytes, cudaMemcpyHostToDevice, stream));
    std::memset(expected.data() + domain, 0, domain * sizeof(Word));
    std::vector<ninferno::LogitBias> offsets(257, {3, -100.f});
    if (ninferno::models::qwen3_5::install_sparse_bias(table + domain, domain, offsets, stream))
        return 1;
    offsets.pop_back();
    offsets[0]   = {0, -100.f};
    offsets[31]  = {domain - 1, 4.0f};
    offsets[32]  = {domain - 1, 100.0f};
    offsets[245] = {3, -0.0f};
    offsets[255] = {3, -0.0f};
    for (auto entry : offsets) expected[domain + entry.token] = entry.bias;
    if (!ninferno::models::qwen3_5::install_sparse_bias(table + domain, domain, offsets, stream))
        return 1;
    CUDA_CHECK(cudaMemcpyAsync(host.data(), table, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(table));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return std::memcmp(host.data(), expected.data(), bytes) != 0;
}
