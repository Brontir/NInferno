#pragma once

#include "core/arena.h"
#include "ops/softmax_attention/dense/causal_cache/int8/operands.h"

namespace ninferno::ops::detail {

// One row's call of the prompt kernel (int8/prompt_fast.cuh), builds of sm_80 and later.
void int8_kv_prompt_fast(const CausalAttentionOperands& p, Int8KvReadView cache,
                         int multiprocessors, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail
