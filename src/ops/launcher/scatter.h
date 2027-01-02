#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void scatter_launch(const Tensor& src, const Tensor& indices, Tensor& dst, cudaStream_t stream);
bool scatter_copy_launch(const Tensor& src, const Tensor& indices, Tensor& dst, Tensor& frame,
                         cudaStream_t stream);
void copy_bf16_rows_launch(const Tensor& source, const Tensor& destination, cudaStream_t stream);
void scatter_bf16_batch_launch(const Tensor& source, const Tensor& lanes,
                               const Tensor& valid_columns, Tensor& destination,
                               cudaStream_t stream);
void regroup_bf16_heads_launch(const Tensor& source, std::int32_t groups, Tensor& destination,
                               cudaStream_t stream);
} // namespace ninferno::ops::detail
