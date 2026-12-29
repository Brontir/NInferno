#pragma once

// inkling2_attention's launch for a prompt (prompt_attention.cu).

#include "ops/softmax_attention/gemma4/kv_address.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops::detail {

struct Inkling2PromptArgs {
    const __nv_bfloat16 *q, *r, *sink, *k, *v;
    const float* bias;
    const std::int32_t* positions;
    __nv_bfloat16* out;
    Gemma4KvAddress kv;
    std::int32_t q_heads, kv_heads, extent, window, tokens;
};

// Whether the call takes the tiles: the fast profile's, from kInkling2PromptTokens tokens a batch
// row on, whose positions go up by one.
inline constexpr std::int32_t kInkling2PromptTokens = 32;
[[nodiscard]] bool inkling2_prompt_takes(std::int32_t head_dim, std::int32_t relative_dim,
                                         std::int32_t tokens);

void inkling2_prompt_attention(const Inkling2PromptArgs& args, std::int32_t batch,
                               cudaStream_t stream);

} // namespace ninferno::ops::detail
