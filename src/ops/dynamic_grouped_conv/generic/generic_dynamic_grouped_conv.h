#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

// n BF16 [H, W*B] (normalized residual), d BF16 [H/4, W*B] (its kernel projection): prepared BF16
// [H, W*B] and finish_delta BF16 [H/16, 2, W*B]. H (5120 or 2048) is n's leading extent.
void generic_dynamic_grouped_conv_prepare_launch(const Tensor& n, const Tensor& d,
                                                 const Tensor& base_kernel, Tensor& prepared,
                                                 Tensor& finish_delta, int width, int columns,
                                                 cudaStream_t stream);

// z BF16 [H, W*B] (the projected input): residual += the convolution of z.
void generic_linear_dynamic_grouped_conv_add_launch(const Tensor& z, const Tensor& base_kernel,
                                                    const Tensor& finish_delta, Tensor& residual,
                                                    int width, int columns, cudaStream_t stream);

void dynamic_grouped_conv_tail_launch(const Tensor& z, const Tensor& base, const Tensor& delta,
                                      const Tensor& residual, const Tensor& weight, Tensor& output,
                                      cudaStream_t stream);

} // namespace ninferno::ops::detail
