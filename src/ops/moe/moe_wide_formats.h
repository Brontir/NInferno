#pragma once

#include "core/format_facts.h"

namespace ninferno::ops::detail::moe {

// What the K of a routed bank in `format` has to be a multiple of for the FP16 tile of a prompt's
// experts (moe_wide.cu); 0: the tile is not for that format. Every format here took less time on
// it, a layer's two stages together, in calls of 32 to 4,096 tokens (decisions 447, 470). Q8_0,
// Q6_K, IQ4_NL and IQ4_XS lose in short ones. `fp4`: a board with FP4 products (RTX 50), whose
// tiles for the formats of four and five bits are the faster ones. The prefill estimate asks this
// too (product/choice).
constexpr int moe_wide_step(QType format, bool fp4) noexcept {
    switch (format) {
    case QType::NVFP4:
        return fp4 ? 0 : 64;
    case QType::GGML_Q5_K:
    case QType::GGML_Q4_K:
        return fp4 ? 0 : 256;
    case QType::GGML_Q3_K:
    case QType::GGML_Q2_K:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
        return 256;
    default:
        return 0;
    }
}

} // namespace ninferno::ops::detail::moe
