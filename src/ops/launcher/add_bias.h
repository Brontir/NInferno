#pragma once

#include "core/tensor.h"
#include "ninferno/ops/gelu.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void add_bias_launch(const Tensor& bias, Tensor& x, cudaStream_t stream);

void add_bias_residual_launch(const Tensor& bias, const Tensor& projected, Tensor& x,
                              cudaStream_t stream);

void add_bias_gelu_launch(const Tensor& bias, Tensor& x, GeluMode mode, cudaStream_t stream);

} // namespace ninferno::ops::detail
