#pragma once

#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5::execution {

void launch_ple_inputs(const int* tokens, int length, int ngram, int previous, int older, int slot,
                       int* context, int* home, int* committed, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::execution
