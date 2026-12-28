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

// Equivalent to layer_norm with an all-zero bias, for a 2-D MTP
// activation. Returns false without touching out on unsupported shapes,
// noncontiguous storage, invalid epsilon or overlap with the destination.
[[nodiscard]] bool try_layer_norm_unshifted(const Tensor& x, const Tensor& weight, float eps,
                                            Tensor& out, cudaStream_t stream);

/// Add a BF16-rounded biased branch to the residual x, then normalize
/// its BF16 sum. Matrices [D,T] and vectors [D] must be contiguous BF16.
/// Refuses unsupported geometry or overlap without launching.
[[nodiscard]] bool try_bias_residual_layer_norm(Tensor& x, const Tensor& projected,
                                                const Tensor& branch_bias, const Tensor& weight,
                                                const Tensor& bias, float eps, Tensor& out,
                                                cudaStream_t stream);

} // namespace ninferno::ops
