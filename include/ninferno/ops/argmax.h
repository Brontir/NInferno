#pragma once

#include "core/tensor.h"

#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninferno::ops {

/**
 * Computes one vocabulary argmax per column:
 *
 *   out[t] = min argmax_{0 <= v < valid_rows} float(logits[v,t]).
 *
 * `logits` is contiguous BF16 [physical_rows,T], `out` is contiguous I32 [T], and
 * 1 <= valid_rows <= physical_rows. Physical rows [valid_rows,physical_rows) do not
 * participate. Equal maxima select the lowest row index. `out` must not overlap `logits`.
 * The Op has no workspace and changes no state other than writing all of `out`.
 */
void argmax(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream);

/**
 * The softmax probability of a chosen row per column (a drafter's confidence in its draft):
 *
 *   probability[t] = 1 / sum_{0 <= v < valid_rows} exp(float(logits[v,t]) -
 * float(logits[ids[t],t]))
 *
 * `logits` is contiguous BF16 [physical_rows,T], `ids` contiguous I32 [T] with 0 <= ids[t] <
 * valid_rows (argmax's out), `probability` contiguous FP32 [T]. A NaN logit counts as -inf (no
 * term). Each column is summed by one CTA in a fixed order: the same inputs give the same bits on
 * every run. The Op has no workspace and writes all of `probability`, which must not overlap the
 * inputs.
 */
void argmax_probability(const Tensor& logits, const Tensor& ids, Tensor& probability,
                        std::int32_t valid_rows, cudaStream_t stream);

} // namespace ninferno::ops
