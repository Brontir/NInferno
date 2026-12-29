#pragma once
#include "ninferno/ops/linear.h"

namespace ninferno::ops {
// Try the BF16 projection back to the residual width in a Gemma 4 PLE block.
// A false result leaves the caller responsible for the original linear call.
[[nodiscard]] bool try_gemma4_ple_output(const Tensor& x, const Weight& weight, Tensor& out,
                                         LinearPolicy policy, WorkspaceArena& workspace,
                                         cudaStream_t stream);
} // namespace ninferno::ops
