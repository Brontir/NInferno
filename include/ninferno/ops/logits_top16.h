#pragma once

#include "core/tensor.h"
#include "core/arena.h"

#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninferno::ops {

/**
 * The sixteen largest logits of each column and their rows:
 *
 *   ids[r,t], scores[r,t] for r in [0,16): the rows v in [0, valid_rows) of logits[:,t] in
 *   descending order of float(logits[v,t]), equal values by the lower row first.
 *
 * `logits` is contiguous BF16 [physical_rows,T] with 16 <= valid_rows <= physical_rows; `ids` is
 * contiguous I32 [16,T] and `scores` contiguous FP32 [16,T] (rank fastest), both completely
 * written. A DFlash2 drafter's candidates over a target whose head is an ordinary logit matrix
 * (the dense family, #1617). Outputs must not overlap `logits` or each other. No workspace, no
 * state.
 */
void logits_top16(const Tensor& logits, std::int32_t valid_rows, Tensor& ids, Tensor& scores,
                  cudaStream_t stream);

/// Same ordering and exact score bits. May borrow up to 8 KiB plus
/// alignment padding from the arena. Falls back when space is tight.
void logits_top16(const Tensor& logits, std::int32_t valid_rows, Tensor& ids, Tensor& scores,
                  WorkspaceArena& work, cudaStream_t stream);

} // namespace ninferno::ops
