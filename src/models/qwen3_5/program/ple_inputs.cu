#include "models/qwen3_5/program/ple_inputs.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ninferno::models::qwen3_5::execution {
namespace {

__global__ void expand_ple(const int* tokens, int length, int ngram, int previous, int older,
                           int slot, int* context, int* home, int* committed) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0) {
        *home      = slot;
        *committed = length;
    }
    if (t >= length) return;
    int* row = context + static_cast<std::size_t>(t) * ngram;
    row[0]   = tokens[t];
    row[1]   = t ? tokens[t - 1] : previous;
    if (ngram == 3) row[2] = t >= 2 ? tokens[t - 2] : t ? previous : older;
}

} // namespace

void launch_ple_inputs(const int* tokens, int length, int ngram, int previous, int older, int slot,
                       int* context, int* home, int* committed, cudaStream_t stream) {
    expand_ple<<<(static_cast<unsigned>(length) + 255) / 256, 256, 0, stream>>>(
        tokens, length, ngram, previous, older, slot, context, home, committed);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::models::qwen3_5::execution
