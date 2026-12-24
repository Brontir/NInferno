#pragma once

// How the prompt kernel's masked sweeps (softmax_attention/dense/causal_cache/prompt/kernel.cuh,
// one CTA an SM) deal a chunk's rows of one head to CTAs of 128 rows and, where those would leave
// most SMs idle in the last wave, of 64.

#include "ops/common/math.h"
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"

#include <algorithm>

namespace ninferno::ops::detail::qsa {

inline constexpr int kMaskedSweepRows = 128;

// A half-height (64-row) CTA's time, in percent of a full one's (one RTX 5090 timing at 64K
// context; core/fitted_holdouts.h holds its record).
inline constexpr int kMaskedSweepHalfPercent = 72;

struct MaskedSweeps {
    int half_slots = 0; // the first 64-row blocks of every head that run as half-height CTAs
    long long cost = 0; // the time of the launch, in percent of one full CTA's sweep
};

[[nodiscard]] inline MaskedSweeps masked_sweeps(int width, int query_heads, int multiprocessors) {
    constexpr int kHalf = kMaskedSweepRows / 2;
    const auto cost     = [&](int slots) {
        const int full = div_up(std::max(width - slots * kHalf, 0), kMaskedSweepRows);
        return causal_prompt_makespan(full * query_heads, slots * query_heads,
                                          kMaskedSweepHalfPercent, multiprocessors);
    };
    MaskedSweeps best{0, cost(0)};
    const int most =
        std::min(div_up(width, kHalf), causal_prompt_most_half_slots(query_heads, multiprocessors));
    for (int slots = 1; slots <= most; ++slots)
        if (const long long time = cost(slots); time < best.cost) best = {slots, time};
    return best;
}

} // namespace ninferno::ops::detail::qsa
