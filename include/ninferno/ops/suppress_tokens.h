#pragma once

#include "core/tensor.h"
#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <span>

namespace ninferno::ops {

// A banned token's logit everywhere (ops::sample gives one with a logit_bias of -100 the same).
inline constexpr float kSuppressedLogit = -1.0e20F;

/**
 * Takes the tokens a checkpoint says are never generated (generation_config.json's
 * suppress_tokens) out of the logits, in place: in every column of `logits` (contiguous BF16
 * [rows, columns]) the row of each id in `tokens`, all in [0, rows), becomes kSuppressedLogit.
 *
 * It lies below every logit a model gives, so no argmax, draw, verify of a draft or top log
 * probability takes it, and is finite, so a constraint that leaves nothing else still has a choice.
 * It comes after the head and its soft cap and before whatever reads the logits. Launches nothing
 * for no tokens.
 */
void suppress_tokens(Tensor& logits, std::span<const TokenId> tokens, cudaStream_t stream);

} // namespace ninferno::ops
