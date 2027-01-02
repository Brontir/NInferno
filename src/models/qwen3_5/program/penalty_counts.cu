#include "models/qwen3_5/program/penalty_counts.h"

#include "core/device.h"
#include "ninferno/ops/sampling.h"

#include <algorithm>
#include <stdexcept>

namespace ninferno::models::qwen3_5 {
namespace {

struct TokenBlock {
    std::int32_t ids[768];
};

__global__ void add_seen(const __grid_constant__ TokenBlock batch, int n, int prompt, int domain,
                         std::int32_t* counts) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const int token = batch.ids[i];
    if (token < 0 || token >= domain) return;
    // The flag is disjoint from all counts through 4096, so these atomics commute.
    if (i < prompt)
        atomicOr(reinterpret_cast<unsigned int*>(counts + token),
                 static_cast<unsigned int>(ops::kPromptTokenSeen));
    else
        atomicAdd(counts + token, 1);
}

} // namespace

bool install_penalty_counts(std::int32_t* table, int domain, std::span<const TokenId> ids,
                            std::size_t prompt, cudaStream_t stream) {
    if (domain < 65536 || ids.empty() || ids.size() > 4096) return false;
    static_assert(ops::kPromptTokenSeen > 4096);
    CUDA_CHECK(
        cudaMemsetAsync(table, 0, static_cast<std::size_t>(domain) * sizeof(std::int32_t), stream));
    TokenBlock batch{};
    for (std::size_t b = 0; b < ids.size(); b += 768) {
        const auto n = std::min<std::size_t>(ids.size() - b, 768);
        std::copy_n(ids.data() + b, n, batch.ids);
        const int marked = prompt <= b ? 0 : static_cast<int>(std::min(n, prompt - b));
        add_seen<<<static_cast<unsigned>((n + 127) / 128), 128, 0, stream>>>(
            batch, static_cast<int>(n), marked, domain, table);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

} // namespace ninferno::models::qwen3_5
