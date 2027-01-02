#include "models/qwen3_5/program/retain_prefill.h"

#include "core/device.h"
#include <cuda/atomic>

#include <algorithm>
#include <stdexcept>

namespace ninferno::models::qwen3_5::detail {
namespace {

__global__ void store_and_check(const __grid_constant__ Continuations columns, int saved, int width,
                                const unsigned short* last, unsigned* status) {
    const int row       = blockIdx.y;
    const unsigned base = blockIdx.x * blockDim.x * 4 + threadIdx.x;
    if (row < saved) {
        const auto& col = columns.columns[row];
        const auto* src = static_cast<const unsigned short*>(col.from);
        auto* dst       = static_cast<unsigned short*>(col.to);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned i = base + j * blockDim.x;
            if (i < static_cast<unsigned>(width)) dst[i] = src[i];
        }
        return;
    }
    const int request  = row - saved;
    const auto* hidden = last + static_cast<std::size_t>(request) * width;
    bool bad           = false;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned i = base + j * blockDim.x;
        bad |= i < static_cast<unsigned>(width) && (hidden[i] & 0x7f80u) == 0x7f80u;
    }
    if (__any_sync(0xffffffffu, bad) && (threadIdx.x & 31) == 0)
        cuda::atomic_ref<unsigned, cuda::thread_scope_device>(status[request])
            .store(1U, cuda::memory_order_relaxed);
}

} // namespace

void retain_prefill(const Continuations& columns, int saved, int width, const void* last, int taken,
                    unsigned* status, cudaStream_t stream) {
    if (saved < 1 || saved > 24 || taken < 0 || taken > saved || width <= 0 ||
        (taken && (!last || !status)))
        throw std::invalid_argument("invalid joint prefill outputs");
    const dim3 grid((static_cast<unsigned>(width) + 1023) / 1024, saved + taken);
    store_and_check<<<grid, 256, 0, stream>>>(columns, saved, width,
                                              static_cast<const unsigned short*>(last), status);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::models::qwen3_5::detail
