#include "models/qwen3_5/program/mtp_prompt.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ninferno::models::qwen3_5::execution {
namespace {

__global__ void assemble_next(const __grid_constant__ ShiftedPrompt rows, int count, int tokens,
                              const int* ids, const int* sampled, int* output, int* table_row) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i == 0) *table_row = 0;
    if (i >= tokens) return;
    for (int r = 0; r < count; ++r) {
        const auto e = rows.ends[r];
        if (e.at == i) {
            output[i] = e.draw >= 0 ? sampled[e.draw] : e.continuation;
            return;
        }
    }
    output[i] = ids[i + 1];
}

} // namespace

void assemble_mtp_prompt(const ShiftedPrompt& rows, int count, int tokens, const int* ids,
                         const int* sampled, int* output, int* table_row, cudaStream_t stream) {
    if (count <= 0 || static_cast<unsigned>(count) > kMaximumConcurrency ||
        rows.ends[count - 1].at != tokens - 1 || tokens <= 0)
        throw std::invalid_argument("invalid joint MTP extent");
    assemble_next<<<(static_cast<unsigned>(tokens) + 255) / 256, 256, 0, stream>>>(
        rows, count, tokens, ids, sampled, output, table_row);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::models::qwen3_5::execution
