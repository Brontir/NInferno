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

std::size_t walk_reach(std::span<const WalkReads> calls, double others, double window) noexcept {
    // The others' bytes to one of the tail's. A drafter behind a head has some 15 of them, a
    // layer whose keys and values fill the L2 many times over some 3.
    constexpr double kMostOthers = 6;
    for (std::size_t i = 1; i < calls.size(); ++i) {
        const double held = calls[i - 1].others;
        if (calls[i].others - held > 2 * window &&
            others - held > kMostOthers * (calls.back().after - calls[i].before)) {
            return i;
        }
    }
    return calls.size();
}

} // namespace ninferno
