#include "core/device_class.h"
#include <cuda_bf16.h>

namespace ninferno::models::qwen3_5 {
namespace {
struct Transfers {
    unsigned char* slots[16];
};

struct Shape {
    std::size_t offset, pitch, width, height;
};

template <bool Upload>
__global__ void transfer_prefix(Transfers pairs, unsigned char* keys, unsigned char* values,
                                std::size_t layer_bytes, Shape main, Shape side) {
    const int plane = blockIdx.z;
    auto* dev       = pairs.slots[plane];
    auto* host      = (plane & 1 ? values : keys) + std::size_t(plane >> 1) * layer_bytes;
    auto* dst       = Upload ? dev : host;
    const auto* src = Upload ? host : dev;
    const auto tile = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto head = blockIdx.y;
    if (tile < main.width / 16) {
        const auto i                            = main.offset + head * main.pitch;
        reinterpret_cast<uint4*>(dst + i)[tile] = reinterpret_cast<const uint4*>(src + i)[tile];
    }
    if (tile < side.width / 4) {
        const auto i = side.offset + head * side.pitch;
        reinterpret_cast<unsigned*>(dst + i)[tile] =
            reinterpret_cast<const unsigned*>(src + i)[tile];
    }
}
} // namespace

bool mapped_prefix(Transfers pairs, int layers, std::size_t layer_bytes, void* host, std::size_t k,
                   std::size_t v, Shape main, Shape side, bool upload, cudaStream_t stream) {
    if (layers < 2 || layers > 8 || main.height == 0 || main.width == 0 || main.height > 64 ||
        main.width > 1048576 || side.width > main.width / 4 ||
        (side.width && main.height != side.height) ||
        (main.width | main.offset | main.pitch | k | v | layer_bytes) % 16 ||
        (side.width | side.offset | side.pitch) % 4)
        return false;
    for (int p = 0; p < 2 * layers; ++p)
        if (std::uintptr_t(pairs.slots[p]) % 16) return false;
    cudaPointerAttributes attributes{};
    CUDA_CHECK(cudaPointerGetAttributes(&attributes, host));
    if (attributes.type != cudaMemoryTypeHost || !attributes.devicePointer ||
        std::uintptr_t(attributes.devicePointer) % 16)
        return false;
    auto* base        = static_cast<unsigned char*>(attributes.devicePointer);
    const int threads = 128;
    const dim3 grid((main.width / 16 + threads - 1) / threads, main.height, 2 * layers);
    auto kernel = upload ? transfer_prefix<true> : transfer_prefix<false>;
    kernel<<<grid, threads, 0, stream>>>(pairs, base + k, base + v, layer_bytes, main, side);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
} // namespace ninferno::models::qwen3_5
