#pragma once

#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5::execution {

struct ShiftedPrompt {
    struct End {
        int at, draw, continuation;
    };

    End ends[kMaximumConcurrency];
};

void assemble_mtp_prompt(const ShiftedPrompt& rows, int count, int tokens, const int* ids,
                         const int* sampled, int* output, int* table_row, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::execution
