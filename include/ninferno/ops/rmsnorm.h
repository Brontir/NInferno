#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninferno::ops {

/**
 * Applies RMSNorm over the fastest dimension D=ne[0]. For each logical row r:
 *
 *   inv_r    = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   gain[d]  = unit_offset ? 1 + weight[d] : weight[d]
 *   ideal[d,r] = x[d,r] * inv_r * gain[d].
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors, weight is contiguous BF16 [D], and eps
 * is positive and finite. For unit_offset=false, a BF16 input [D, K, B] may also have a
 * whole-element gap between its packed [D, K] planes. The output remains packed.
 * Input, weight, and output must not overlap. The oracle evaluates `ideal`
 * naively in FP64 from the represented inputs. The BF16 output is promoted and compared directly
 * with that result; output storage rounding belongs to the Op's numerical criterion, not the
 * oracle. Kernel reduction, staging, and accumulator precision are implementation choices. There
 * is no workspace or persistent state side effect.
 */
void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream);

// A wide two-input CTA covers up to seven full 1024-channel passes.
inline constexpr int kRmsnormSumMaxWidth = 7 * 1024;

/**
 * Plain RMSNorm of the BF16-rounded sum of two read-only BF16 [D,K,B] views.
 * Each has packed [D,K] planes and the same byte pitch between planes. D is even
 * in [512,7168], K positive and B in [1,65535]. All operands and pitches are
 * four-byte aligned. Weight is contiguous BF16 [D]. The only result is a packed
 * BF16 [D,K,B] tensor. Its storage must be disjoint from all inputs.
 */
void rmsnorm_sum(const Tensor& x, const Tensor& branch, const Tensor& weight, float eps,
                 Tensor& out, cudaStream_t stream);

} // namespace ninferno::ops
