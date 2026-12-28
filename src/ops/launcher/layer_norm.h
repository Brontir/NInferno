#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void layer_norm_launch(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps,
                       Tensor& out, cudaStream_t stream);

void bias_residual_layer_norm_launch(Tensor& x, const Tensor& projected, const Tensor& branch_bias,
                                     const Tensor& weight, const Tensor& bias, float eps,
                                     Tensor& out, cudaStream_t stream);

void patch_position_layer_norm_launch(Tensor& x, const Tensor& table, const Tensor& indices,
                                      const Tensor& coefficients, const Tensor& patch_bias,
                                      const Tensor& weight, const Tensor& bias, float eps,
                                      Tensor& out, cudaStream_t stream);

} // namespace ninferno::ops::detail
