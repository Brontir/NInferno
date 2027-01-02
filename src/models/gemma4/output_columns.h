#pragma once

#include <cuda_runtime.h>

namespace ninferno::models::gemma4 {

struct NarrowColumns {
    struct Plane {
        void* address;
        unsigned words;
    };

    Plane plane[5];
    int source[8];
};

// Each plane is a separate contiguous array of tokens columns. False leaves
// them untouched so the caller may use the serial path for larger plans.
bool narrow_columns(const NarrowColumns& plan, int planes, int count, int tokens,
                    cudaStream_t stream);

} // namespace ninferno::models::gemma4
