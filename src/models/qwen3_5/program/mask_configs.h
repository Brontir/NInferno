#pragma once

#include "ninferno/ops/sampling.h"
#include "ninferno/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5 {

struct ConfigCopies {
    struct Entry {
        void* to;
        unsigned char bytes[sizeof(ops::SamplingConfig)];
    };

    Entry entries[kMaximumConcurrency];
};

void publish_prefill_configs(const ConfigCopies& copies, unsigned count, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5
