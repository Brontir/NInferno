#pragma once

// The INT8-KV prompt kernel's fitted figures, plain C++ so that the kernel's launch layout
// (int8/prompt_fast_layout.h) and the configuration choice's estimate of it
// (product/choice/choice.cpp, choice_constants.h kAttentionHalfCta) read the same definition.
//
// Both prompt-fast shapes run one CTA per SM and every CTA of a launch sweeps a similar key range.
// A four-warp CTA, or an eight-warp CTA owning only 64 rows, sweeps in about 0.72 of a full
// eight-warp CTA's time (one RTX 5090 timing at 64K context) but covers half the rows. Fitted on
// that one board (core/fitted_holdouts.h holds its record).

namespace ninferno::ops {

// A half-height (64-row) CTA's time, in percent of a full 128-row CTA's.
inline constexpr int kInt8PromptHalfCtaPercent = 72;

// What a call's two schedules (int8/prompt_fast_layout.h) take, in percent of a full CTA's sweep of
// one 2048-key block: 119 us on the RTX 5070 Ti, 121 on the RTX 4070 Ti, 168 on the RTX 3090.
// Fitted on those three boards, 1 to 300 columns over 1K to 33K keys.
struct Int8PromptScheduleCost {
    int sweep;    // a sweep, beside the time of its CTAs
    int parallel; // a parallel launch, beside the time of its CTAs
    int merge;    // the merge of its blocks
    int block;    // its CTA alone on an SM over a block
    int wave;     // two of them on every SM
};

inline constexpr Int8PromptScheduleCost kInt8PromptScheduleCost{30, 12, 5, 78, 132};

} // namespace ninferno::ops
