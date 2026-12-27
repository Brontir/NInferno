// Implements: include/ninferno/ops/finite_check.h
// Match: validated contiguous BF16, FP16 or FP32 values.
// Algorithm assumptions: grid (C,R) or (tile,C,R); the exponent mask selects the format.
#include "ops/launcher/finite_check.h"

#include "ops/kernel/finite_check.cuh"
#include "core/device.h" // CUDA_CHECK

#include <cstdint>

namespace ninferno::ops::detail {

template <typename Bits>
void scan_finite(const Tensor& values, std::int32_t hidden, std::int32_t columns, std::int32_t rows,
                 Bits mask, const std::int32_t* valid_columns, std::uint32_t* status,
                 cudaStream_t stream) {
    const auto* data = static_cast<const Bits*>(values.data);
    // Split only wide columns on small grids. Once many columns run in
    // parallel one block per column is already enough to hide load latency.
    constexpr unsigned tile = kFiniteCheckBlock * kFiniteItems;
    if (hidden >= 2048 && static_cast<std::int64_t>(columns) * rows <= 128) {
        const dim3 grid((static_cast<unsigned>(hidden) + tile - 1) / tile, columns, rows);
        finite_four_kernel<<<grid, kFiniteCheckBlock, 0, stream>>>(data, hidden, columns, mask,
                                                                   valid_columns, status);
    } else {
        const dim3 grid(columns, rows);
        finite_check_kernel<<<grid, kFiniteCheckBlock, 0, stream>>>(data, hidden, columns, mask,
                                                                    valid_columns, status);
    }
}

void finite_check_launch(const Tensor& values, std::int32_t hidden, std::int32_t columns,
                         std::int32_t rows, const std::int32_t* valid_columns,
                         std::uint32_t* status, cudaStream_t stream) {
    if (values.dtype == DType::FP32) {
        scan_finite<std::uint32_t>(values, hidden, columns, rows, 0x7F800000U, valid_columns,
                                   status, stream);
    } else {
        const auto mask =
            static_cast<std::uint16_t>(values.dtype == DType::BF16 ? 0x7F80U : 0x7C00U);
        scan_finite(values, hidden, columns, rows, mask, valid_columns, status, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
