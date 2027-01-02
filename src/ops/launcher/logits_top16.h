#pragma once

#include "core/tensor.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

inline constexpr int kTop16Lists = 64;

inline constexpr int top16_ranges(int columns) {
    return columns <= kTop16Lists / 16  ? 16
           : columns <= kTop16Lists / 8 ? 8
           : columns <= kTop16Lists / 4 ? 4
           : columns <= kTop16Lists / 2 ? 2
                                        : 1;
}

void logits_top16_ranges_launch(const Tensor& logits, std::int32_t valid_rows, Tensor& ids,
                                Tensor& scores, std::uint64_t* lists, cudaStream_t stream);

void logits_top16_launch(const Tensor& logits, std::int32_t valid_rows, Tensor& ids, Tensor& scores,
                         cudaStream_t stream);

} // namespace ninferno::ops::detail
