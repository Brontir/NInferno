#pragma once

#include "core/format_facts.h"

namespace ninferno::ops::detail::moe {

// What the K of a routed bank in `format` has to be a multiple of for the FP16 tile of a prompt's
// experts (moe_wide.cu); 0: the tile is not for that format. Those here took less time on it than
// on the tiles before, in calls of 32 to 4,096 tokens, but for a few short cells (decisions 447,
// 470). `fp4`: a board with FP4 products (RTX 50), where the formats of four and five bits have
// faster tiles, and the published int4 weights, whose int8 tile RTX 30 and 40 keep, gain. Q8_0,
// Q6_K, IQ4_NL and IQ4_XS lose in short calls. `down`: the Down's bank, else the gate and up's:
// that of IQ3_S takes 17 % longer on an RTX 5090 at 32 tokens and no less at 4,096. The prefill
// estimate asks this too (product/choice).
constexpr int moe_wide_step(QType format, bool fp4, bool down) noexcept {
    switch (format) {
    case QType::NVFP4:
        return fp4 ? 0 : 64;
    case QType::GGML_Q5_K:
    case QType::GGML_Q4_K:
        return fp4 ? 0 : 256;
    case QType::U4_G32_ZP_FP16:
    case QType::U4_G64_ZP_FP16:
    case QType::U4_G128_ZP_FP16:
        return fp4 ? 256 : 0;
    case QType::GGML_IQ3_S:
        return fp4 && !down ? 0 : 256;
    case QType::GGML_Q3_K:
    case QType::GGML_Q2_K:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ1_S:
    case QType::GGML_IQ1_M:
    case QType::GGML_IQ2_S:
        return 256;
    default:
        return 0;
    }
}

} // namespace ninferno::ops::detail::moe
