#include "core/kv_page_copy.h"

#include "core/device.h"

#include <algorithm>

namespace ninferno::detail {
namespace {

struct PagePlane {
    uint4* base;
    unsigned long long pitch;
    unsigned vectors;
    int rows;
};

constexpr int kPagePlanes = 96;

struct PageBatch {
    PagePlane planes[kPagePlanes];
};

__global__ void page_fork(const __grid_constant__ PageBatch batch, int source, int destination) {
    const auto p = batch.planes[blockIdx.z];
    if (blockIdx.y >= p.rows) return;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.vectors) return;
    auto* base = p.base + blockIdx.y * p.pitch + i;
    base[static_cast<unsigned long long>(destination) * p.vectors] =
        base[static_cast<unsigned long long>(source) * p.vectors];
}

} // namespace

bool try_copy_kv_page(std::span<const Tensor> planes, PagedKVPlaneOrder order, int source,
                      int destination, cudaStream_t stream) {
    if (planes.size() < 16) return false;
    const bool flat = order == PagedKVPlaneOrder::PageMajor;
    // Validate every plane before enqueuing any work. The fallback handles the whole page.
    for (const Tensor& p : planes) {
        const int heads  = flat ? 1 : p.ne[3];
        const auto width = p.nb[flat ? 3 : 2];
        if (heads < 1 || heads > 65535 || width <= 0 || width > 65536 / heads || p.nb[3] <= 0 ||
            (width | p.nb[3] | reinterpret_cast<std::uintptr_t>(p.data)) % 16 != 0)
            return false;
    }
    PageBatch batch{};
    for (std::size_t base = 0; base < planes.size(); base += kPagePlanes) {
        const int n   = static_cast<int>(std::min<std::size_t>(planes.size() - base, kPagePlanes));
        unsigned most = 0;
        int heads     = 0;
        for (int i = 0; i < n; ++i) {
            const Tensor& p = planes[base + i];
            auto& entry     = batch.planes[i];
            entry = {static_cast<uint4*>(p.data), static_cast<unsigned long long>(p.nb[3] / 16),
                     static_cast<unsigned>(p.nb[flat ? 3 : 2] / 16), flat ? 1 : p.ne[3]};
            most  = std::max(most, entry.vectors);
            heads = std::max(heads, entry.rows);
        }
        page_fork<<<dim3((most + 255) / 256, heads, n), 256, 0, stream>>>(batch, source,
                                                                          destination);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

} // namespace ninferno::detail
