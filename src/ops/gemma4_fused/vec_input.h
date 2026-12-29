#pragma once

#include "ninferno/ops/gemma4_fused.h"

namespace ninferno::ops::detail {

// A dense FFN's input and q8_1 side by side. The caller owns a disjoint
// activation span through the projection. No launch on refusal.
[[nodiscard]] bool try_gemma4_vec_input(Tensor& x, const Tensor& branch, const Tensor& post_weight,
                                        float eps, const ResidualNormOutput& input,
                                        DeviceSpan activation, cudaStream_t stream,
                                        bool join_previous);

} // namespace ninferno::ops::detail
