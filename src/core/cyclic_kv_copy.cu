#include "core/cyclic_kv_copy.h"

#include "core/device.h"

#include <algorithm>

namespace ninferno::detail {
namespace {

struct CyclicMove {
    const unsigned char* src;
    unsigned char* dst;
};

struct LivePlanes {
    CyclicMove moves[32];
    size_t pitch, scale_offset, scale_pitch;
    int vectors, scales;
};

__global__ void cyclic_frontier(const __grid_constant__ LivePlanes args) {
    const auto move = args.moves[blockIdx.z];
    const int i     = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < args.vectors) {
        const size_t start = size_t(blockIdx.y) * args.pitch;
        reinterpret_cast<uint4*>(move.dst + start)[i] =
            reinterpret_cast<const uint4*>(move.src + start)[i];
    }
    if (i < args.scales) {
        const size_t start = args.scale_offset + size_t(blockIdx.y) * args.scale_pitch;
        reinterpret_cast<unsigned short*>(move.dst + start)[i] =
            reinterpret_cast<const unsigned short*>(move.src + start)[i];
    }
}

} // namespace

bool try_copy_cyclic_prefix(std::span<const Tensor> keys, std::span<const Tensor> values,
                            std::span<const Tensor> from_keys, std::span<const Tensor> from_values,
                            int source, int destination, std::span<const CyclicKVCache::Box> boxes,
                            cudaStream_t stream) {
    if (keys.size() < 2 || keys.size() > 16 || boxes.empty() || boxes.size() > 2) return false;
    const auto& codes = boxes.front();
    if (codes.height <= 1 || codes.height > 65535 || codes.offset != 0 || codes.width == 0 ||
        codes.width > 32768 || (codes.width | codes.pitch) % 16 != 0)
        return false;
    LivePlanes args{};
    args.pitch   = codes.pitch;
    args.vectors = static_cast<int>(codes.width / 16);
    if (boxes.size() == 2) {
        const auto& scales = boxes[1];
        if (scales.height != codes.height || scales.width / 2 > codes.width / 16 ||
            (scales.width | scales.pitch | scales.offset) % 2 != 0)
            return false;
        args.scale_pitch  = scales.pitch;
        args.scale_offset = scales.offset;
        args.scales       = static_cast<int>(scales.width / 2);
    }
    // The cache constructor and copy_slot_from already checked all tensor shapes and slot bounds.
    const int count = static_cast<int>(keys.size()) * 2;
    for (int i = 0; i < count; ++i) {
        const auto& a = (i % 2 == 0 ? from_keys : from_values)[i / 2];
        const auto& b = (i % 2 == 0 ? keys : values)[i / 2];
        auto& m       = args.moves[i];
        m             = {static_cast<const unsigned char*>(a.data) + source * a.nb[3],
                         static_cast<unsigned char*>(b.data) + destination * b.nb[3]};
        if ((reinterpret_cast<std::uintptr_t>(m.src) | reinterpret_cast<std::uintptr_t>(m.dst)) %
                16 !=
            0)
            return false;
    }
    cyclic_frontier<<<dim3((args.vectors + 127) / 128, static_cast<unsigned>(codes.height), count),
                      128, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ninferno::detail
