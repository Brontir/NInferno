#include "models/qwen3_5/program/penalty_counts.h"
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
    using Word           = std::int32_t;
    Word* table          = nullptr;
    std::vector<Word> host(3 * domain, Word(17)), expected = host;
    const auto bytes = host.size() * sizeof(Word);
    CUDA_CHECK(cudaMalloc(&table, bytes));
    CUDA_CHECK(cudaMemcpyAsync(table, host.data(), bytes, cudaMemcpyHostToDevice, stream));
    std::memset(expected.data() + domain, 0, domain * sizeof(Word));
    std::vector<ninferno::TokenId> ids(4097, domain - 1);
    if (ninferno::models::qwen3_5::install_penalty_counts(table + domain, domain, ids, 768, stream))
        return 1;
    ids.pop_back();
    ids[0]   = -1;
    ids[1]   = 0;
    ids[768] = domain;
    ids[769] = 7;
    for (int i = 0; i < 4096; i++) {
        if (ids[i] < 0 || ids[i] >= domain) continue;
        if (i < 768)
            expected[domain + ids[i]] = 1 << 30;
        else
            ++expected[domain + ids[i]];
    }
    if (!ninferno::models::qwen3_5::install_penalty_counts(table + domain, domain, ids, 768,
                                                           stream))
        return 1;
    CUDA_CHECK(cudaMemcpyAsync(host.data(), table, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(table));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return std::memcmp(host.data(), expected.data(), bytes) != 0;
}
