#include "ninferno/ops/suppress_tokens.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninferno::ops {
namespace {

// The ids travel in the launch's parameters: the lists hold a few. A longer one takes launches.
constexpr std::size_t kIdsPerCall = 16;

struct Ids {
    std::int32_t id[kIdsPerCall]{};
    std::int32_t count = 0;
};

// A packet stays in launch parameters. The column owns a power of
// two slots, so each active lane handles exactly one store.
template <int Slots>
__global__ void suppress_tokens_kernel(__nv_bfloat16* logits, std::int64_t rows,
                                       std::int32_t columns, const __grid_constant__ Ids ids) {
    const auto column = blockIdx.x * (blockDim.x / Slots) + threadIdx.x / Slots;
    const int slot    = threadIdx.x % Slots;
    if (column < columns && slot < ids.count) {
        logits[column * rows + ids.id[slot]] = __float2bfloat16(kSuppressedLogit);
    }
}

} // namespace

void suppress_tokens(Tensor& logits, std::span<const std::int32_t> tokens, cudaStream_t stream) {
    if (tokens.empty()) { return; }
    if (logits.dtype != DType::BF16 || logits.data == nullptr || !logits.is_contiguous() ||
        logits.ne[0] <= 0 || logits.ne[1] <= 0 || logits.ne[2] != 1 || logits.ne[3] != 1) {
        throw std::invalid_argument("suppress_tokens: logits must be contiguous BF16 [rows,B]");
    }
    if (std::any_of(tokens.begin(), tokens.end(),
                    [&](std::int32_t id) { return id < 0 || id >= logits.ne[0]; })) {
        throw std::invalid_argument("suppress_tokens: a token outside the logits' rows");
    }
    for (std::size_t first = 0; first < tokens.size(); first += kIdsPerCall) {
        const auto part = tokens.subspan(first, std::min(tokens.size() - first, kIdsPerCall));
        Ids ids;
        std::copy(part.begin(), part.end(), ids.id);
        ids.count = static_cast<std::int32_t>(part.size());
        const auto launch = [&]<int Slots>() {
            constexpr unsigned threads = 128;
            constexpr unsigned width   = threads / Slots;
            const auto grid            = (static_cast<unsigned>(logits.ne[1]) + width - 1) / width;
            suppress_tokens_kernel<Slots><<<grid, threads, 0, stream>>>(
                static_cast<__nv_bfloat16*>(logits.data), logits.ne[0], logits.ne[1], ids);
        };
        if (ids.count <= 4)
            launch.template operator()<4>();
        else
            launch.template operator()<16>();
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninferno::ops
