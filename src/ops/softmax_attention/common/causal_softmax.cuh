#pragma once

#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include <math_constants.h>

namespace ninferno::ops::detail {


// Grouped scores already include attention_scale; tiled scores fold it into exp2.
__device__ __forceinline__ float causal_exp_difference(float score, float maximum, float scale) {
    return exp2_approx((score - maximum) * scale);
}

__device__ __forceinline__ float causal_exp_scaled(float score, float scaled_maximum, float scale) {
    return exp2_approx(__fmaf_rn(score, scale, -scaled_maximum));
}

// A running row's rescale when its maximum moves from `previous` to the one `scaled_maximum` is,
// scaled (__fmul_rn(maximum, scale): rounded on its own, never contracted into an FMA): exactly 1
// while the maximum holds (#1324). A row with no key yet: a caller that pins its scaled maximum to
// 0 gets 0 for a `previous` of -inf; one that does not (the packed kernel's padding rows, never
// stored) gets NaN, as the FMA did. An FMA of previous * scale - scaled_maximum returned the
// rounding residual of the product there instead of 0, and every key tile multiplied the row's sum
// and accumulators by that 2^residual, of one sign along the row, so it compounded over a long row.
__device__ __forceinline__ float causal_rescale(float previous, float scaled_maximum, float scale) {
    return exp2_approx(__fmul_rn(previous, scale) - scaled_maximum);
}

} // namespace ninferno::ops::detail
