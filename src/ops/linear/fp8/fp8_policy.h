#pragma once

#include "core/device_class.h"
#include "ninferno/ops/linear.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/linear/fp8/fp8_format.h"

#include <cstdint>

namespace ninferno::ops::detail {

// The A8 routes of FP8 weights issue the E4M3 mma.sync, which sm_89 introduced. On a device
// without it (Ampere) FP8 weights take their A16 routes whatever the policy admits.
[[nodiscard]] inline bool fp8_a8_allowed(LinearPolicy policy) {
    return allows_a8(policy) && device_class().features.mma_fp8;
}

// Whether a weight of `qtype` runs on the FP8 kernels of its registered shape. FP32 row scales do
// only where these have the E4M3 mma.sync. Without it both they and the generic path multiply BF16
// activations, and the generic path is the faster one at most widths from 16 tokens on (RTX 3090,
// [5120,6144]: 45 us against 83 at 17 tokens, 1.9 ms against 2.2 at 2,048).
[[nodiscard]] inline bool fp8_shape_kernels(QType qtype) {
    return qtype == QType::FP8_E4M3FN_ROW_BF16 ||
           (qtype == QType::FP8_E4M3FN_ROW_F32 && generic::current_features().mma_fp8);
}

// Whether a call of 2 to 16 tokens with BF16 activations leaves the shape's kernels for the
// generic path: FP32 row scales at K = 5120 on Ada (the E4M3 mma.sync without TMA). The tiles
// there hold one K stage: on an RTX 4090 [14336,5120] takes 90 us at 8 tokens and [16384,5120]
// 104, the generic path 83 and 94 (an RTX 4070 is within 3 % either way).
[[nodiscard]] inline bool fp8_narrow_generic(QType qtype, std::int32_t k, std::int32_t tokens) {
    if (qtype != QType::FP8_E4M3FN_ROW_F32 || k != 5120 || tokens < 2 || tokens > 16) return false;
    const auto features = generic::current_features();
    return features.mma_fp8 && !features.tma;
}

} // namespace ninferno::ops::detail
