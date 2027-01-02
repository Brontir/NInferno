#pragma once

#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5::execution {

void gather_mtp_tail(const void* x, const void* ah, int width, const int* rope, int tokens,
                     void* x_tail, void* ah_tail, int* pos, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::execution
