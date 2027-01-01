#pragma once

// The bound of a matrix (WeightParent::peak): the kernels that sum its products in FP16 scale the
// values of a BF16 one by it, and the activations of a row-scaled FP8 one.

#include "core/cuda_stream.h"

#include <cstdint>

namespace ninferno {

// Writes the largest magnitude of `values` BF16 values to `peak`, both on the device, in `stream`'s
// order. NaNs do not count.
void launch_weight_peak(const void* bf16, std::uint64_t values, float* peak, cudaStream_t stream);

// Writes to `reach`, as above, the largest sum of the magnitudes of kWeightReachValues E4M3 codes
// that stand together in a row of `k`, counted from the row's first.
inline constexpr int kWeightReachValues = 128;
void launch_weight_reach(const void* e4m3, std::uint64_t rows, std::uint64_t k, float* reach,
                         cudaStream_t stream);

} // namespace ninferno
