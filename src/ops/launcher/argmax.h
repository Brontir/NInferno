#pragma once

// ninferno::ops::detail - private launch prototype for argmax.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

bool argmax_mapped_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                          const std::int32_t* id_map, cudaStream_t stream);

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream);

} // namespace ninferno::ops::detail
