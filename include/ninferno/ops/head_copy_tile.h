#pragma once

// The form of the kernel that multiplies an output head's Q6 copy (ops/pruned_head.h): the engine
// launches it and a price of it asks for it. No device, no Op.

#include <cstdint>

namespace ninferno::ops {

struct HeadCopyTile {
    int warps       = 8; // of a CTA, which share the K steps
    int token_tiles = 1; // of eight columns
    // A CTA has one turn of sixteen rows, and a warp asks for four K steps of it together.
    bool whole_turns = false;

    friend bool operator==(const HeadCopyTile&, const HeadCopyTile&) = default;
};

// Bytes that the memory delivers in a clock of each SM from which two warps a CTA are faster than
// four past 24 columns, where the sums take longer than the reading. Such a CTA holds half the
// registers, so an SM has twice the rows open. That costs more than it saves where the memory gives
// an SM less: bench of 29 to 32 columns, five widths (DECISIONS 511), two warps against four:
//
//   RTX 3060 7.2 bytes  -11 to -19 %     RTX 4070 Ti SUPER 3.9   -9 to +2 %
//   RTX 3090 6.7         -8 to  +3 %     RTX 4060 Ti       3.3    0 %
//   RTX 5070 Ti 5.2     -16 to  -1 %     RTX 4070 Ti       3.2   +2 to +14 %
//   RTX 5090 4.4        -11 to +10 %     RTX 4090          3.1   +8 to +23 %
inline constexpr double kTwoWarpMemory = 5.0;

// The form of a call of `columns` columns over a head of `rows` rows and `k` values, on a board
// whose memory gives an SM `memory` bytes a clock (0: not known). Every form has the same bytes
// but for the order of its sums, which the bound allows for.
[[nodiscard]] constexpr HeadCopyTile head_copy_tile(std::int32_t columns, std::int64_t rows,
                                                    std::int64_t k, double memory) noexcept {
    if (columns <= 16) { return {.warps = 8, .token_tiles = columns <= 8 ? 1 : 2}; }
    if (rows % 16 != 0) { return {.warps = 4, .token_tiles = 4}; }
    // A head of an odd number of groups of 64 leaves two warps an uneven share of the steps.
    const bool two = columns > 24 && k % 128 == 0 && memory >= kTwoWarpMemory;
    return {.warps = two ? 2 : 4, .token_tiles = 4, .whole_turns = true};
}

} // namespace ninferno::ops
