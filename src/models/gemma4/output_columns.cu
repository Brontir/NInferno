#include "models/gemma4/output_columns.h"

#include "core/device.h"

#include <algorithm>
#include <cstring>

namespace ninferno::models::gemma4 {
namespace {

__global__ void keep_outputs(const __grid_constant__ NarrowColumns plan, int n) {
    const auto& p       = plan.plane[blockIdx.y];
    const unsigned word = blockIdx.x * blockDim.x + threadIdx.x;
    if (word >= p.words) return;
    auto* at                 = static_cast<unsigned char*>(p.address) + word * 4;
    const std::size_t stride = static_cast<std::size_t>(p.words) * 4;
    // For every column this thread is the sole reader and writer of its word.
    // Ascending destinations cannot overwrite the source of a later move.
    for (int i = 0; i < n; ++i) {
        const int from = plan.source[i];
        if (from == i) continue;
        unsigned v;
        memcpy(&v, at + stride * from, 4);
        memcpy(at + stride * i, &v, 4);
    }
}

} // namespace

bool narrow_columns(const NarrowColumns& plan, int planes, int count, int tokens,
                    cudaStream_t stream) {
    if ((planes != 4 && planes != 5) || count < 2 || count > 8 || tokens < count) return false;
    int last = -1;
    for (int i = 0; i < count; ++i) {
        if (plan.source[i] <= last || plan.source[i] >= tokens) return false;
        last = plan.source[i];
    }
    if (last == count - 1) return true;
    unsigned width = 0;
    for (int j = 0; j < planes; ++j) {
        if (!plan.plane[j].words || !plan.plane[j].address) return false;
        width = std::max(width, plan.plane[j].words);
    }
    keep_outputs<<<dim3((width + 255) / 256, planes), 256, 0, stream>>>(plan, count);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ninferno::models::gemma4
