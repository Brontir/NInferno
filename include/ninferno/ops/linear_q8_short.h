#pragma once

#include "ninferno/ops/linear.h"

namespace ninferno::ops {

// A complete-row Q8 store preserving the selected sixteen-way register MMA
// reduction. Returns false without writing out if linear() should run.
[[nodiscard]] bool try_linear_q8_short(const Tensor& x, const Weight& w, Tensor& out,
                                       LinearPolicy policy, WorkspaceArena& workspace,
                                       cudaStream_t stream);

} // namespace ninferno::ops
