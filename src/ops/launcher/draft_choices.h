#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail {

// The rows a block takes, and the most blocks a column's last one merges.
inline constexpr std::int32_t kDraftChoiceTile     = 4096;
inline constexpr std::int32_t kDraftChoiceMaxTiles = 256;
// A tile's record: its eight best rows and its sum of exponentials.
inline constexpr std::size_t kDraftChoiceRecordBytes = 48;

void draft_choices_launch(const Tensor& logits, const std::int32_t* id_map, Tensor& next,
                          Tensor& tokens, Tensor& probabilities, Tensor& arrived, void* records,
                          cudaStream_t stream);

} // namespace ninferno::ops::detail
