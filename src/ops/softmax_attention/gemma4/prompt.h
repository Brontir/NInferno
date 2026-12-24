#pragma once

// The calls of the prompt kernel (prompt.cuh) and their launch.

#include "ops/softmax_attention/gemma4/launch.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops::detail {

// Whether a call runs on it: more than 16 tokens over one-byte rows, V's of unit length
// (Gemma4AttentionEnvelope::unit_values), heads of 256 or 512, a power of two of them a KV head, no
// sinks, outside the invariant route profile, in the build of an architecture whose MMAs take the
// rows' codes.
[[nodiscard]] bool gemma4_prompt_takes(int arch, std::int32_t head_dim, std::int32_t q_heads,
                                       std::int32_t kv_heads, std::int32_t tokens, bool unit_codes,
                                       bool sinks);

// Runs the call, a launch a batch row.
void gemma4_prompt_launch(const Gemma4AttentionLaunch& launch, std::int32_t batch,
                          cudaStream_t stream);

} // namespace ninferno::ops::detail
