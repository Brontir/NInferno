#pragma once

// The calls of the prompt kernel (prompt.cuh) and their launch.

#include "ops/softmax_attention/gemma4/launch.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail {

// Whether a call runs on it: one of the prefill profile (prefill_routes.h), of any width, or one of
// more than 16 tokens; over FP8 rows, V's of unit length (Gemma4AttentionEnvelope::unit_values);
// heads of 256 or, in a full layer (no window), of 512, a power of two of them a KV head; no sinks;
// outside the invariant route profile; in the build of an architecture whose MMAs take FP8.
[[nodiscard]] bool gemma4_prompt_takes(int arch, std::int32_t head_dim, std::int32_t q_heads,
                                       std::int32_t kv_heads, std::int32_t window,
                                       std::int32_t tokens, bool unit_codes, bool sinks);

// The scratch that calls of up to `tokens` columns over at most `keys` keys take on this device:
// the sums of a full layer's key blocks (prompt_cut.h).
[[nodiscard]] std::size_t gemma4_prompt_scratch(std::int32_t head_dim, std::int32_t q_heads,
                                                std::int32_t kv_heads, std::int32_t window,
                                                std::int32_t tokens, std::int32_t keys);

// Tests: the CTAs a schedule counts on at a time, 0 for the board's. No output may depend on it.
void gemma4_prompt_set_slots(int slots);

// Runs the call, over at most `keys` keys, a batch row after the other.
void gemma4_prompt_launch(const Gemma4AttentionLaunch& call, std::int32_t batch, std::int32_t keys,
                          WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail
