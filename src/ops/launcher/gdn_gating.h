#pragma once

// ninferno::ops::detail - private launch prototype for gdn_gating.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void gdn_gating_launch(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                       Tensor& g, Tensor& beta, cudaStream_t stream);

// Interleaved a/b rows with 8–64 heads in complete eight-head groups.
void gdn_interleaved_launch(const Tensor& ab, const Tensor& a_log, const Tensor& bias, Tensor& g,
                            Tensor& beta, cudaStream_t stream);

} // namespace ninferno::ops::detail
