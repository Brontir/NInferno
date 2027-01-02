#pragma once

#include "core/arena.h"
#include "ninferno/types.h"

#include <cuda_runtime.h>
#include <span>

namespace ninferno::models::qwen3_5 {

// Tries long prompts for which the ID upload is at most a quarter of the histogram.
// False leaves both the target lane and the workspace alone.
[[nodiscard]] bool try_long_penalty_counts(std::int32_t* table, int domain,
                                           std::span<const TokenId> ids, std::size_t prompt,
                                           WorkspaceArena& work, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5
