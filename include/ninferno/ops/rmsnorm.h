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

// Offset RMS into the frame and the corresponding continuation slots.
// Destinations are distinct, valid slot indices as for scatter. Returns
// false without launching if this layout or epilogue is unsupported.
bool try_rmsnorm_offset_store(const Tensor& x, const Tensor& weight, float eps, Tensor& out,
                              const Tensor& destinations, Tensor& store, cudaStream_t stream);

/**
 * Try to write [rmsnorm(a, wa), rmsnorm(b, wb)] into one contiguous BF16 [2D,T]
 * output, first a then b within each token. Inputs are contiguous BF16 [D,T] and
 * weights [D]. Plain gains, positive finite eps. Inputs may alias each other but
 * not the output. No workspace. Same FP64 oracle as rmsnorm for each half.
 *
 * The fused operations below return false before launching or writing anything
 * when the operands or geometry are unsupported. The caller then uses its
 * original composition. A true return enqueues the full operation on stream.
 */
[[nodiscard]] bool try_rmsnorm_concat(const Tensor& a, const Tensor& wa, const Tensor& b,
                                      const Tensor& wb, float eps, Tensor& out,
                                      cudaStream_t stream);

/// Same domain as try_rmsnorm_concat. Normalize a single x [D,T] with two
/// gains, writing separate disjoint BF16 outputs [D,T], both apart from inputs.
[[nodiscard]] bool try_rmsnorm_dual(const Tensor& x, const Tensor& wa, const Tensor& wb, float eps,
                                    Tensor& a, Tensor& b, cudaStream_t stream);

/// Normalize BF16(x + branch) into x. The rounded residual is part of the formula.
/// Both input rows [D,T] and the gain [D] follow the domain above. The mutable
/// x may not overlap the branch or gain. No other output is written.
[[nodiscard]] bool try_rmsnorm_add_inplace(Tensor& x, const Tensor& branch, const Tensor& weight,
                                           float eps, cudaStream_t stream);

/// Three independent plain RMSNorms over BF16 [D,T] planes with BF16 [D]
/// gains. Inputs and gains may be shared. Outputs must be disjoint from each
/// other and from every read. Same numerical contract and fallback as above.
[[nodiscard]] bool try_rmsnorm_three(const Tensor (&x)[3], const Tensor (&weight)[3], float eps,
                                     Tensor (&out)[3], cudaStream_t stream);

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
