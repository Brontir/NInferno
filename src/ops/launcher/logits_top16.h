#pragma once

#include "core/tensor.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void logits_top16_launch(const Tensor& logits, std::int32_t valid_rows, Tensor& ids, Tensor& scores,
                         cudaStream_t stream);

} // namespace ninferno::ops::detail
