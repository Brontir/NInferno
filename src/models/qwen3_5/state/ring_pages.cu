#include "models/qwen3_5/state/ring_pages.h"

#include "core/device.h"

namespace ninferno::models::qwen3_5 {
namespace {

template <bool Clear>
__global__ void ring_pages_kernel(const __grid_constant__ RingTiles tiles, unsigned fill) {
    const auto page  = tiles.pages[blockIdx.z];
    const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    const unsigned n = tiles.code + tiles.scale;
    if (i >= 2 * n) return;
    const unsigned j     = i >= n ? i - n : i;
    const int p          = (i >= n) + 2 * (j >= tiles.code);
    const unsigned width = j >= tiles.code ? tiles.scale : tiles.code;
    const unsigned off   = j >= tiles.code ? j - tiles.code : j;
    auto* ptr = reinterpret_cast<uint4*>(tiles.plane[p] + blockIdx.y * tiles.head[p]) + off;
    auto& dst = ptr[page.to * width];
    if constexpr (Clear)
        dst = make_uint4(fill, fill, fill, fill);
    else
        dst = ptr[page.from * width];
}

} // namespace

void submit_ring_pages(const RingTiles& tiles, unsigned rows, unsigned pages, bool clear,
                       unsigned char value, cudaStream_t stream) {
    const dim3 grid(((tiles.code + tiles.scale) * 2 + 127) / 128, rows, pages);
    if (clear)
        ring_pages_kernel<true><<<grid, 128, 0, stream>>>(tiles, value * 0x01010101u);
    else
        ring_pages_kernel<false><<<grid, 128, 0, stream>>>(tiles, 0);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::models::qwen3_5
