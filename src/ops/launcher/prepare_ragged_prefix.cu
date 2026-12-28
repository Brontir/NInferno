#include "ops/launcher/prepare_ragged_prefix.h"

#include "core/device.h"
#include "ops/kernel/prepare_ragged_prefix.cuh"
#include "ops/common/arch_limits.h"

#include <algorithm>

namespace ninferno::ops::detail {

void prepare_ragged_prefix_launch(const Tensor& source, const Tensor& lanes, const Tensor& starts,
                                  const Tensor& ends, Tensor& destination, Tensor& positions,
                                  Tensor& counts, cudaStream_t stream) {
    const int vectors   = destination.ne[0] / 8;
    const int planes    = destination.ne[3];
    const int tiles   = (vectors + kRaggedPrefixVectorsPerBlock - 1) / kRaggedPrefixVectorsPerBlock;
    const int per_plane = std::min(tiles, kMaxGridYZ / planes);
    // A tall plane loops over its remaining feature tiles within the same grid.
    const dim3 grid(source.ne[1], destination.ne[2], planes * per_plane);
    const auto launch = [&](auto kernel, auto... extra) {
        kernel<<<grid, kRaggedPrefixVectorsPerBlock, 0, stream>>>(
            static_cast<const uint4*>(source.data), static_cast<const std::int32_t*>(lanes.data),
            static_cast<const std::int32_t*>(starts.data),
            static_cast<const std::int32_t*>(ends.data), static_cast<uint4*>(destination.data),
            static_cast<std::int32_t*>(positions.data), static_cast<std::int32_t*>(counts.data),
            vectors, source.ne[1], source.nb[1] / static_cast<std::int64_t>(sizeof(uint4)),
            source.nb[2] / static_cast<std::int64_t>(sizeof(uint4)), extra...);
    };
    if (planes == 1) {
        launch(prepare_ragged_prefix_kernel);
    } else {
        launch(prepare_ragged_planes_kernel, per_plane);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
