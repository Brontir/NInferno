#include "core/weight_walk_shape.h"

#include "core/device_class.h"

#include <algorithm>

namespace ninferno {

std::optional<WeightWalkShape> weight_walk_rule(const DeviceClass& board) noexcept {
    constexpr double kLeastL2MiB = 32;
    if (board.compute_capability() < 89 || board.facts.l2_mib < kLeastL2MiB) return std::nullopt;
    // Four warps, one for each register file of an SM. The best counts of blocks were 0.50 of the
    // SMs (RTX 5090, 5070 Ti), 0.57 (4070 Ti) and 0.62 (4090, 4070 Ti SUPER), and 9/16 costs at
    // most 0.3 % of a round against each: more of them leave the light kernels that fill an SM too
    // few free ones, fewer read less. Half or twice the window changes a round by 1 % at most. The
    // L2 keeps what was read until about its own size has come after it (a probe: a knee there), so
    // two windows are what it holds for sure.
    return WeightWalkShape{.blocks = std::max(board.sms * 9 / 16, 1),
                           .warps  = 4,
                           .ahead_bytes =
                               static_cast<std::int64_t>(board.facts.l2_mib * 1024 * 1024 * 0.4),
                           .trial = 96};
}

std::size_t walk_reach(std::span<const WalkReads> calls, double window) noexcept {
    // Beside the companion the other kernels of a gap run some 5 % longer, and it saves some 8 % of
    // the time of what it reads ahead.
    constexpr double kGapForTail = 1.5;
    for (std::size_t i = 1; i < calls.size(); ++i) {
        const double gap = calls[i].others - calls[i - 1].others;
        if (gap > 2 * window && gap > kGapForTail * (calls.back().after - calls[i].before)) {
            return i;
        }
    }
    return calls.size();
}

} // namespace ninferno
