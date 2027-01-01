#pragma once

#include "core/cuda_stream.h"

namespace ninferno::ops::detail::generic {

struct ControlDown {
    const void* input[3];
    const unsigned char* weight[3];
    void* output[3];
    int tokens, rows, k;
};

void launch_control_down(const ControlDown& p, int warps, cudaStream_t stream);

struct ControlExpand {
    const void* input[3];
    const unsigned char* weight[3];
    void* output[6];
    int tokens, rows;
};

void launch_control_expand(const ControlExpand& p, int warps, cudaStream_t stream);

struct ControlUpdate {
    const void *input, *current, *message;
    const unsigned char* weight;
    void* output;
    int rows, tokens;
};

void launch_control_update(const ControlUpdate& p, int warps, cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
