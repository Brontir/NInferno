#pragma once

#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5 {

bool install_sparse_bias(float* table, int domain, std::span<const LogitBias> entries,
                         cudaStream_t stream);

} // namespace ninferno::models::qwen3_5
