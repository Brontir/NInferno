#pragma once

#include "core/arena.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/operands.h"

namespace ninferno::ops::detail {

// One row's call of the prompt kernel (prompt/kernel.cuh), builds of sm_80 and later.
void nvfp4_kv_prompt(const CausalAttentionOperands& p, Nvfp4KvReadView cache, int multiprocessors,
                     WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail
