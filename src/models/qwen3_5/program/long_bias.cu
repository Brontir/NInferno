#include "models/qwen3_5/program/long_bias.h"

#include "core/device.h"
#include <stdexcept>

namespace ninferno::models::qwen3_5 {
namespace {
__global__ void sole_bias(LogitBias item, float* table) { table[item.token] = item.bias; }

__global__ void latest_index(const LogitBias* entries, int n, unsigned* winners) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) atomicMax(winners + entries[i].token, unsigned(i + 1));
}

__global__ void publish_bias(const LogitBias* entries, int domain, float* table) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= domain) return;
    const auto chosen = __float_as_uint(table[i]);
    if (chosen) table[i] = entries[chosen - 1].bias;
}

void stage_long_bias(float* table, int domain, std::span<const LogitBias> entries,
                     LogitBias* staging, cudaStream_t stream) {
    // In a leading run of duplicates, all but the last are dead. Their
    // token is checked with the survivor, including for a one-token list.
    while (entries.size() > 1 && entries[0].token == entries[1].token) entries = entries.subspan(1);
    for (const auto& item : entries) {
        if (item.token < 0 || item.token >= domain)
            throw std::invalid_argument("logit_bias token out of range");
    }
    if (entries.size() == 1) {
        CUDA_CHECK(cudaMemsetAsync(table, 0, std::size_t(domain) * sizeof(float), stream));
        sole_bias<<<1, 1, 0, stream>>>(entries[0], table);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(staging, entries.data(), entries.size_bytes(),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(table, 0, std::size_t(domain) * sizeof(float), stream));
    // Zero means no entry, with positive one-based indices otherwise. One exclusive owner
    // per token materializes its winning float after every contender has finished.
    latest_index<<<(entries.size() + 255) / 256, 256, 0, stream>>>(
        staging, int(entries.size()), reinterpret_cast<unsigned*>(table));
    CUDA_CHECK(cudaGetLastError());
    publish_bias<<<(std::size_t(domain) + 255) / 256, 256, 0, stream>>>(staging, domain, table);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool try_long_bias(float* table, int domain, std::span<const LogitBias> entries,
                   WorkspaceArena& work, cudaStream_t stream) {
    if (domain < 65536 || entries.size() <= 256 || entries.size() > std::size_t(domain) / 8)
        return false;
    static_assert(sizeof(LogitBias) == 2 * sizeof(float));
    const auto available = work.capacity() - work.used();
    const auto padding   = (-work.used()) & std::size_t(255);
    if (padding > available || entries.size_bytes() > available - padding) return false;
    auto scope   = work.scope();
    auto scratch = work.alloc_bytes(entries.size_bytes());
    stage_long_bias(table, domain, entries, static_cast<LogitBias*>(scratch.data), stream);
    return true;
}

} // namespace ninferno::models::qwen3_5
