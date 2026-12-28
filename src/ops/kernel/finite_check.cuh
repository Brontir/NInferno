#pragma once

// Implements: include/ninferno/ops/finite_check.h
// Match: contiguous 16-bit (BF16/FP16) or 32-bit (FP32) values [H,C,R].
// Algorithm assumptions: one CTA scans one column of one row; a non-finite value has an
// all-ones exponent, so the test is a mask compare on the raw bits for every float format.

#include <cuda/atomic>
#include <cstdint>

namespace ninferno::ops {

inline constexpr int kFiniteCheckBlock = 256;

// More than one CTA can flag a row. A relaxed device-scope store
// does not read the mapped word. The caller observes it after stream sync.
__device__ __forceinline__ void flag_nonfinite(std::uint32_t& word) {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_device>(word).store(
        1U, cuda::memory_order_relaxed);
}

template <typename Bits>
__global__ void finite_check_kernel(const Bits* __restrict__ values, std::int32_t hidden,
                                    std::int32_t columns, Bits exponent_mask,
                                    const std::int32_t* __restrict__ valid_columns,
                                    std::uint32_t* status) {
    const int column = static_cast<int>(blockIdx.x);
    const int row    = static_cast<int>(blockIdx.y);
    if (valid_columns != nullptr && column >= valid_columns[row]) { return; }
    const Bits* base = values + (static_cast<std::int64_t>(row) * columns + column) * hidden;
    int bad          = 0;
    for (int h = static_cast<int>(threadIdx.x); h < hidden; h += blockDim.x) {
        bad |= (base[h] & exponent_mask) == exponent_mask;
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) { flag_nonfinite(status[row]); }
}

// Cover one feature tile per CTA. All writers still publish the same
// sticky 1, including when status is mapped host memory.
inline constexpr unsigned kFiniteItems = 4;

template <typename Bits>
__global__ void finite_four_kernel(const Bits* __restrict__ values, std::int32_t hidden,
                                   std::int32_t columns, Bits exponent_mask,
                                   const std::int32_t* __restrict__ valid_columns,
                                   std::uint32_t* status) {
    const int column = blockIdx.y;
    const int row    = blockIdx.z;
    if (valid_columns != nullptr && column >= valid_columns[row]) { return; }
    const Bits* base = values + (static_cast<std::int64_t>(row) * columns + column) * hidden;
    bool bad         = false;
#pragma unroll
    for (unsigned j = 0; j < kFiniteItems; ++j) {
        const unsigned h = (blockIdx.x * kFiniteItems + j) * blockDim.x + threadIdx.x;
        bad |= h < static_cast<unsigned>(hidden) && (base[h] & exponent_mask) == exponent_mask;
    }
    if (__any_sync(0xffffffffu, bad) && (threadIdx.x & 31) == 0) { flag_nonfinite(status[row]); }
}

} // namespace ninferno::ops
