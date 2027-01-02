#pragma once

#include "core/arena.h"
#include "ninferno/types.h"

#include <cuda_runtime.h>
#include <span>

namespace ninferno::models::qwen3_5 {

// Try lists that occupy at most a quarter of the full bias table.
// False leaves both the target lane and the workspace alone.
[[nodiscard]] bool try_long_bias(float* table, int domain, std::span<const LogitBias> entries,
                                 WorkspaceArena& work, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5
