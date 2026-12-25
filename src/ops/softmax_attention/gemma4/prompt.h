#pragma once

// The calls of the prompt kernels (prompt.cuh for E4M3 rows, prompt_int8.cuh for int8 ones) and
// their launch.

#include "ops/softmax_attention/gemma4/launch.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops {
struct Gemma4AttentionArgs;
}

namespace ninferno::ops::detail {

// Whether a call runs on it: one of the prefill profile (prefill_routes.h), of any width, or one of
// more than 16 tokens; over one-byte rows its products are close enough for (`coded`): E4M3 ones
// with V's of unit length (Gemma4AttentionEnvelope::unit_values), int8 ones turned (Gemma4KvLayer);
// heads of 256 or, in a full layer (no window), of 512, a power of two of them a KV head; no sinks;
// outside the invariant route profile; in the build of an architecture whose MMAs take the codes of
// its rows (int8 from sm_80 to sm_88, E4M3 from sm_89 on).
[[nodiscard]] bool gemma4_prompt_takes(int arch, std::int32_t head_dim, std::int32_t q_heads,
                                       std::int32_t kv_heads, std::int32_t window,
                                       std::int32_t tokens, bool coded, bool sinks);

// The scratch that calls of up to `tokens` columns over at most `keys` keys take on this device:
// the sums of a full layer's key blocks (prompt_cut.h).
[[nodiscard]] std::size_t gemma4_prompt_scratch(std::int32_t head_dim, std::int32_t q_heads,
                                                std::int32_t kv_heads, std::int32_t window,
                                                std::int32_t tokens, std::int32_t keys);

// Tests: the SMs a schedule counts on, 0 for the board's. No output may depend on it.
void gemma4_prompt_set_slots(int slots);

// Runs the call, over at most `keys` keys, a batch row after the other.
void gemma4_prompt_launch(const Gemma4AttentionLaunch& call, std::int32_t batch, std::int32_t keys,
                          WorkspaceArena& workspace, cudaStream_t stream);

// Whether a decode call takes the int8 prompt kernel's line of stages in place of
// gemma4_attention_kernel: over the rows and heads a prompt's call would (`coded`), outside the
// prefill profile and the invariant one.
[[nodiscard]] bool gemma4_step_takes(int arch, std::int32_t head_dim, std::int32_t q_heads,
                                     std::int32_t kv_heads, std::int32_t window, bool coded,
                                     bool sinks);

// Its plan (prompt_cut.h) for `batch` rows. The splits follow the board's SMs and the batch, and
// with them the last bits of a row.
[[nodiscard]] Gemma4DecodePlan gemma4_step_plan(std::int32_t q_heads, std::int32_t kv_heads,
                                                std::int32_t window, std::int32_t tokens,
                                                std::int32_t batch);

// Its CTAs, the grid of gemma4_attention_decode_launch, whose combine joins their sums.
void gemma4_step_launch(const Gemma4AttentionArgs& args, std::int32_t head_dim, dim3 grid,
                        cudaStream_t stream);

} // namespace ninferno::ops::detail
