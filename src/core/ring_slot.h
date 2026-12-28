#pragma once

#include "core/tensor.h"

#include <cuda_runtime_api.h>
#include <optional>
#include <span>

namespace ninferno {

// Within one already validated pool, copy one complete sequence slot
// across layers or, without a source slot, fill it with a repeated byte.
// Optional row scale planes accompany their code planes. False leaves
// every plane untouched and requests the ordinary per-plane operations.
[[nodiscard]] bool try_ring_slot(std::span<const Tensor> k, std::span<const Tensor> v,
                                 std::span<const Tensor> ks, std::span<const Tensor> vs,
                                 int destination, std::optional<int> source, unsigned char fill,
                                 cudaStream_t stream);

} // namespace ninferno
