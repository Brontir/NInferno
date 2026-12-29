#pragma once

// The int8 form of ops::qwen4_hc_mix (int8_mix.cu): under the default profile a prompt's and a
// round's.

#include "ninferno/ops/qwen4_hc.h"
#include "ops/qwen4_hc/weights.cuh"

#include <cstddef>

namespace ninferno::ops::hc {

struct Int8Mix {
    WRef down, up;
    Fmt down_format       = Fmt::Q8;
    Fmt up_format         = Fmt::Q8;
    int rows              = 0; // of down: the rank, and the inject rows if they are merged into it
    int hidden            = 0;
    int tokens            = 0;
    float eps             = 0;
    Qwen4HcEntry entry    = Qwen4HcEntry::Combine;
    const float* residual = nullptr;
    const __nv_bfloat16* block = nullptr;
    const float* inject        = nullptr;
    const float* gamma         = nullptr;
    float* residual_out        = nullptr; // Plain: null
    float* inject_out          = nullptr;
    __nv_bfloat16* mixed       = nullptr;
};

// Q8_0 or BF16 down (every published quantization's) and up of any format, where the tensor cores
// take the formats' products.
[[nodiscard]] bool int8_mix_takes(Fmt down, Fmt up);

// Of a call of at most max_tokens.
[[nodiscard]] std::size_t int8_mix_workspace_bytes(int hidden, int rows, int max_tokens);

void int8_mix(const Int8Mix& mix, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninferno::ops::hc
