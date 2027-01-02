#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninferno/ops/draft_choices.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail {

// The rows a block takes, and the most blocks a column's last one merges.
inline constexpr std::int32_t kDraftChoiceTile     = 4096;
inline constexpr std::int32_t kDraftChoiceMaxTiles = 256;
// A tile's record: its eight best rows and its sum of exponentials.
inline constexpr std::size_t kDraftChoiceRecordBytes = 48;

void capped_draft_choices_launch(const Tensor& logits, std::int32_t rows,
                                 const std::int32_t* id_map, Tensor& next, DraftChoices& choices,
                                 void* records, float cap, float scale, cudaStream_t stream);

void draft_choices_launch(const Tensor& logits, std::int32_t rows, const std::int32_t* id_map,
                          Tensor& next, DraftChoices& choices, void* records, cudaStream_t stream);

void draft_chain_continue_launch(const Tensor& probabilities, std::int32_t done, float floor,
                                 float row_floor, const Tensor& caps, const Tensor& run_all,
                                 Tensor& held, Tensor& extents, cudaGraphConditionalHandle next,
                                 cudaStream_t stream);

} // namespace ninferno::ops::detail
