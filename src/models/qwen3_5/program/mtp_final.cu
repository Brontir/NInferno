#include "models/qwen3_5/program/mtp_final.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace ninferno::models::qwen3_5::execution {
namespace {

__global__ void gather_tail(const unsigned short* x, const unsigned short* ah, int width,
                            const int* rope, int tokens, unsigned short* x_tail,
                            unsigned short* ah_tail, int* pos) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < width) {
        x_tail[i]  = x[i];
        ah_tail[i] = ah[i];
    }
    if (i < 3) pos[i] = rope[static_cast<std::size_t>(i + 1) * tokens - 1];
}

} // namespace

void gather_mtp_tail(const void* x, const void* ah, int width, const int* rope, int tokens,
                     void* x_tail, void* ah_tail, int* pos, cudaStream_t stream) {
    gather_tail<<<(width + 255) / 256, 256, 0, stream>>>(
        static_cast<const unsigned short*>(x), static_cast<const unsigned short*>(ah), width, rope,
        tokens, static_cast<unsigned short*>(x_tail), static_cast<unsigned short*>(ah_tail), pos);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::models::qwen3_5::execution
