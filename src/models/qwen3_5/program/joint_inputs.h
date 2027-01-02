#pragma once

#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5::execution {

struct PromptStart {
    int begin, end, position, delta, table, slot;
};

void upload_joint_inputs(std::span<const int> tokens, std::span<const PromptStart> rows, int* ids,
                         int* positions, int* rotary, int* tables, int* slots, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::execution
