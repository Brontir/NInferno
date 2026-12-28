#pragma once

#include "core/tensor.h"
#include "ninferno/ops/gelu.h"

#include <cuda_runtime.h>

namespace ninferno::ops {

/**
 * Adds one bias value to every element whose fastest-dimension index is the same:
 *
 *   ideal[d,r] = x[d,r] + bias[d],  0 <= d < D.
 *
 * Here r flattens all dimensions above ne[0]. `bias` is contiguous BF16 [D] and `x` is a
 * contiguous BF16 tensor with ne[0]=D. The oracle evaluates `ideal` in FP64 from the represented
 * inputs. The updated BF16 x is promoted and compared directly with that result; output storage
 * rounding belongs to the Op's numerical criterion, not the oracle. Private kernel arithmetic is
 * implementation-defined. `bias` must not overlap `x`. There is no workspace or other state side
 * effect.
 */
void add_bias(const Tensor& bias, Tensor& x, cudaStream_t stream);

/**
 * Like add_bias followed by residual_add, leaving the projected input unchanged.
 * For contiguous, same-shaped BF16 projected and x and BF16 bias[D],
 * x[d,r] <- BF16(x[d,r] + BF16(projected[d,r] + bias[d])). No overlap.
 * The inner round is part of the mathematical contract. No workspace.
 */
void add_bias_residual(const Tensor& bias, const Tensor& projected, Tensor& x, cudaStream_t stream);

/**
 * In-place GELU of the BF16-rounded sum from add_bias. Same layout and alias
 * rules as add_bias, same activation formulas as gelu. No workspace.
 */
void add_bias_gelu(const Tensor& bias, Tensor& x, GeluMode mode, cudaStream_t stream);

} // namespace ninferno::ops
