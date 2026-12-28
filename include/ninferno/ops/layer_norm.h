#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninferno::ops {

/**
 * Applies affine LayerNorm over the fastest dimension D=ne[0]. For each logical row r:
 *
 *   mean_r    = (1/D) * sum_d x[d,r]
 *   variance  = (1/D) * sum_d (x[d,r] - mean_r)^2
 *   ideal[d,r] = (x[d,r]-mean_r)/sqrt(variance+eps) * weight[d] + bias[d].
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors; weight and bias are contiguous BF16 [D];
 * eps is positive and finite. All inputs and output must be non-overlapping. The oracle evaluates
 * `ideal` naively in FP64 from the represented inputs. The BF16 output is promoted and compared
 * directly with that result; output storage rounding belongs to the Op's numerical criterion, not
 * the oracle. Kernel reduction, staging, and accumulator precision are implementation choices.
 * There is no workspace or persistent state side effect.
 */
void layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps, Tensor& out,
                cudaStream_t stream);

/// Add a BF16-rounded biased branch to the residual x, then normalize
/// its BF16 sum. Matrices [D,T] and vectors [D] must be contiguous BF16.
/// Refuses unsupported geometry or overlap without launching.
[[nodiscard]] bool try_bias_residual_layer_norm(Tensor& x, const Tensor& projected,
                                                const Tensor& branch_bias, const Tensor& weight,
                                                const Tensor& bias, float eps, Tensor& out,
                                                cudaStream_t stream);

/// Round patch bias and the four-corner position update into x before LayerNorm.
/// Table is BF16 [D, R]. Indices are I32 [4, T] in [0, R), coefficients FP32
/// [4, T]. Return false without launching if this layout is not supported.
[[nodiscard]] bool try_patch_position_layer_norm(Tensor& x, const Tensor& table,
                                                 const Tensor& indices, const Tensor& coefficients,
                                                 const Tensor& patch_bias, const Tensor& weight,
                                                 const Tensor& bias, float eps, Tensor& out,
                                                 cudaStream_t stream);

} // namespace ninferno::ops
