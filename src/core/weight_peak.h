#pragma once

// The bound of a BF16 matrix (WeightParent::peak): the kernels that multiply it in FP16 scale its
// values by it.

#include "core/cuda_stream.h"

#include <cstdint>

namespace ninferno {

// Writes the largest magnitude of `values` BF16 values to `peak`, both on the device, in `stream`'s
// order. NaNs do not count.
void launch_weight_peak(const void* bf16, std::uint64_t values, float* peak, cudaStream_t stream);

} // namespace ninferno
