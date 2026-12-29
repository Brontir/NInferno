#pragma once

#include "ninferno/ops/linear.h"

namespace ninferno::ops {

// If the selected BF16 projection uses the supported register-MMA reduction,
// write gelu_tanh_mul(linear(x, weight), up) with the same intermediate
// rounding. up may be a padded layer slice. Return false for the ordinary
// projection followed by the standalone activation.
[[nodiscard]] bool try_gemma4_ple_gate(const Tensor& x, const Weight& weight, const Tensor& up,
                                       Tensor& out, LinearPolicy policy, WorkspaceArena& workspace,
                                       cudaStream_t stream);

} // namespace ninferno::ops
