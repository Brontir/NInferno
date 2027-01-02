#include "models/qwen3_5/program/sparse_bias.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ninferno::models::qwen3_5 {
namespace {

struct BiasList {
    LogitBias items[256];
};

__global__ void write_bias(const __grid_constant__ BiasList list, int count, float* table) {
    const int i = threadIdx.x;
    if (i >= count) return;
    const auto entry = list.items[i];
    // A later duplicate wins even across warps. Only the last occurrence writes the word.
    for (int j = count - 1; j > i; --j)
        if (list.items[j].token == entry.token) return;
    table[entry.token] = entry.bias;
}

} // namespace

bool install_sparse_bias(float* table, int domain, std::span<const LogitBias> entries,
                         cudaStream_t stream) {
    if (domain < 65536 || entries.empty() || entries.size() > 256) return false;
    BiasList list{};
    for (std::size_t i = 0; i < entries.size(); i++) {
        if (entries[i].token < 0 || entries[i].token >= domain)
            throw std::invalid_argument("logit_bias token out of range");
        list.items[i] = entries[i];
    }
    CUDA_CHECK(cudaMemsetAsync(table, 0, static_cast<std::size_t>(domain) * sizeof(float), stream));
    write_bias<<<1, 256, 0, stream>>>(list, static_cast<int>(entries.size()), table);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ninferno::models::qwen3_5
