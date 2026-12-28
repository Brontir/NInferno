#include "core/ring_slot.h"

#include "core/device.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ninferno {
namespace {
struct RingPlanes {
    unsigned char* k;
    unsigned char* v;
    unsigned char* k_scale;
    unsigned char* v_scale;
    std::size_t stride;
    std::size_t vectors;
    std::size_t scales;
};

template <bool Fill>
__global__ void ring_slot_kernel(RingPlanes planes, int source, int destination, unsigned int word,
                                 unsigned data_tiles) {
    const auto layer         = blockIdx.y / 2;
    const bool value         = blockIdx.y % 2;
    const std::size_t offset = std::size_t(layer) * planes.stride;
    if (blockIdx.x < data_tiles) {
        auto* base          = reinterpret_cast<uint4*>((value ? planes.v : planes.k) + offset);
        const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < planes.vectors) {
            auto& dst = base[destination * planes.vectors + i];
            if constexpr (Fill)
                dst = make_uint4(word, word, word, word);
            else
                dst = base[source * planes.vectors + i];
        }
    } else {
        auto* base =
            reinterpret_cast<unsigned*>((value ? planes.v_scale : planes.k_scale) + offset);
        const std::size_t i = (blockIdx.x - data_tiles) * blockDim.x + threadIdx.x;
        if (i < planes.scales) {
            auto& dst = base[destination * planes.scales + i];
            if constexpr (Fill)
                dst = word;
            else
                dst = base[source * planes.scales + i];
        }
    }
}

} // namespace

bool try_ring_slot(std::span<const Tensor> k, std::span<const Tensor> v, std::span<const Tensor> ks,
                   std::span<const Tensor> vs, int destination, std::optional<int> source,
                   unsigned char fill, cudaStream_t stream) {
    const std::size_t layers = k.size();
    if (layers < 4 || layers > 65535 / 2 || v.size() != layers || ks.size() != vs.size() ||
        (!ks.empty() && ks.size() != layers))
        return false;
    const auto slots = k.front().ne[3];
    if (destination < 0 || destination >= slots ||
        (source && (*source < 0 || *source >= slots || *source == destination)))
        return false;
    const auto bytes  = k.front().bytes() / slots;
    const auto scales = ks.empty() ? 0 : ks.front().bytes() / slots;
    // A long plane fills the device on its own. Leave it on the copy engine.
    if (!bytes || bytes > 512 * 1024 || bytes % 16 || scales > bytes || scales % 4) return false;
    const auto address = [](const Tensor& t) { return reinterpret_cast<std::uintptr_t>(t.data); };
    const auto first   = address(k.front());
    const auto stride  = address(k[1]) - first;
    if (!stride || stride > (std::numeric_limits<std::uintptr_t>::max() - first) / layers)
        return false;
    // Validate the complete layout before publishing any concurrent stores.
    const auto fits = [&](std::span<const Tensor> planes, std::size_t n, std::size_t alignment,
                          std::uintptr_t previous, std::uintptr_t limit) {
        const auto start = address(planes.front());
        if (!aligned_to(planes.front().data, alignment) || stride % alignment || start < previous ||
            start > limit || n * slots > limit - start)
            return false;
        for (std::size_t i = 0; i < layers; ++i) {
            const auto& t = planes[i];
            if (t.ne[3] != slots || !t.is_contiguous() || t.bytes() != n * slots ||
                address(t) != start + i * stride)
                return false;
        }
        return true;
    };
    const auto second = address(v.front()), end = first + stride;
    if (!fits(k, bytes, 16, first, second) ||
        !fits(v, bytes, 16, second, ks.empty() ? end : address(ks.front())))
        return false;
    if (!ks.empty() && (!fits(ks, scales, 4, address(ks.front()), address(vs.front())) ||
                        !fits(vs, scales, 4, address(vs.front()), end)))
        return false;
    auto* kp = static_cast<unsigned char*>(k.front().data);
    if (!source && ks.empty() && second - first == stride / 2 && stride % 2 == 0) {
        // Uniform K,V spacing lets a single pitched fill cover every plane.
        CUDA_CHECK(cudaMemset2DAsync(kp + destination * bytes, stride / 2, fill, bytes, 2 * layers,
                                     stream));
        return true;
    }
    RingPlanes planes{kp,
                      static_cast<unsigned char*>(v.front().data),
                      ks.empty() ? nullptr : static_cast<unsigned char*>(ks.front().data),
                      vs.empty() ? nullptr : static_cast<unsigned char*>(vs.front().data),
                      stride,
                      bytes / 16,
                      scales / 4};
    constexpr unsigned threads = 256;
    const unsigned tiles       = (planes.vectors + threads - 1) / threads;
    const dim3 grid(tiles + (planes.scales + threads - 1) / threads, 2 * layers);
    if (source)
        ring_slot_kernel<false>
            <<<grid, threads, 0, stream>>>(planes, *source, destination, 0, tiles);
    else
        ring_slot_kernel<true>
            <<<grid, threads, 0, stream>>>(planes, 0, destination, 0x01010101U * fill, tiles);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ninferno
