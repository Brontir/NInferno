#pragma once

#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5::detail {

struct Continuations {
    struct Column {
        const void* from;
        void* to;
    };

    Column columns[24];
};

void retain_prefill(const Continuations& columns, int saved, int width, const void* last, int taken,
                    unsigned* status, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::detail
