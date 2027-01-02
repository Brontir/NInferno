#pragma once

#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace ninferno::models::qwen3_5::execution {

// One pair per selected request. Endpoints are disjoint whole columns of the same width.
struct PromptColumns {
    struct Pair {
        const void* src;
        void* dst;
    };

    Pair columns[32];
};

static_assert(kMaximumConcurrency <= 32);

void submit_prompt_columns(const PromptColumns& list, int count, std::size_t bytes,
                           cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::execution
