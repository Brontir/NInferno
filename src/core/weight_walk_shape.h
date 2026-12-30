#pragma once

// Which boards run a companion beside their decode graphs, and how much of one it takes: the host's
// part of core/weight_walk.h, without CUDA's headers, for the dispatch to read.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace ninferno {

struct DeviceClass;

// How much of a device the companion takes, by the device's facts (weight_walk_rule).
struct WeightWalkShape {
    std::int32_t blocks = 0; // CTAs, one an SM
    std::int32_t warps  = 0; // of a CTA
    // The window: the weight it may be ahead of the graph's own reads. With what other kernels read
    // in between, twice as much.
    std::int64_t ahead_bytes = 0;
    // The replays of a graph's trial, after which it stays or goes; none: it always runs.
    std::int32_t trial = 0;

    friend constexpr bool operator==(const WeightWalkShape&, const WeightWalkShape&) = default;
};

// The companion's shape on a board, none where it does not pay.
[[nodiscard]] std::optional<WeightWalkShape> weight_walk_rule(const DeviceClass& board) noexcept;

// What a followed call of a graph finds read when it begins and when it ends: the bytes of the
// followed calls, and those of the kernels between them (WeightWalk::passes).
struct WalkReads {
    double before = 0, after = 0, others = 0;
};

// How many of a graph's followed calls its companion goes along with; `others`: what the other
// kernels have read at the graph's end. It stops before the first tail of which it could read
// little: where more than two windows lie before the tail nothing is read across them, and where
// the other kernels read many times more from there to the end than the tail does, its CTAs only
// hold SMs from them. That is a round's drafting behind the model's head (Gemma 4 12B NVFP4, four
// sequences, RTX 5070 Ti: five steps of a drafter with one small matrix in four on the tile kept
// the companion for 13.0 ms, not 9.4, and cost the head and the drafter 1.4 % of the round).
[[nodiscard]] std::size_t walk_reach(std::span<const WalkReads> calls, double others,
                                     double window) noexcept;

} // namespace ninferno
