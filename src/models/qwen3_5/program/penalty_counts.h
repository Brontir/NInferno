#pragma once

#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5 {

bool install_penalty_counts(std::int32_t* table, int domain, std::span<const TokenId> ids,
                            std::size_t prompt, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5
