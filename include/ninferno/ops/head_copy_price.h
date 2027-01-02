#pragma once

// The time of the kernel that multiplies an output head's Q6 copy (ops/head_copy_tile.h). The op
// weighs by it whether a round gained by its bound. No device, no Op.

#include "ninferno/ops/head_copy_tile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ninferno::ops {

// Of a call of T columns over `rows` rows of `k` values the memory brings the copy's bytes and
// `store` times the BF16 logits' (what the stores hold up), at 95 % of the board's rate or, past 64
// SMs, (64 / SMs)^`crowd` of that; the SMs take `base` + `column` T clocks for a weight of it. The
// longer of the two and a part of the shorter: (memory^power + sums^power)^(1 / power).
struct HeadCopyLaw {
    double store  = 0;
    double power  = 1;
    double base   = 0;
    double column = 0;
    double crowd  = 0;
};

// By the token tiles of the form, fitted together on eight boards (RTX 3060 to 5090), heads of
// 248,320 and 262,144 rows, 2,560 to 4,096 values wide (tests/fixtures/round_cost/head_copy.json;
// tests/test_spec_step_exam.cpp prints the errors and holds the constants to them). Off by, and by
// for a board left out of the fit:
//
//   to 8 columns    1.3 %, 1.4 %
//   to 16           1.8 %, 2.0 %
//   to 32           6.3 %, 7.3 % (an RTX 5070 Ti 12 %, a 4090 and a 5090 9 %)
inline constexpr HeadCopyLaw kHeadCopyOneTile{6.044, 4.002, 0.08271, 0.001373, 0};
inline constexpr HeadCopyLaw kHeadCopyTwoTiles{4.577, 7.405, 0.1107, 0.002892, 0};
inline constexpr HeadCopyLaw kHeadCopyFourTiles{4.580, 40, 0.1504, 0.002077, 0.1877};

// Seconds of a call on a board of `sms` SMs at `clock_hz` and `dram` bytes a second.
[[nodiscard]] inline double head_copy_seconds(const HeadCopyLaw& law, double rows, double k,
                                              std::int32_t columns, double sms, double clock_hz,
                                              double dram) noexcept {
    const double weights = rows * k;
    const double bytes   = weights * 50 / 64 + law.store * 2 * rows * columns;
    const double rate    = dram * 0.95 * std::pow(64 / std::max(64.0, sms), law.crowd);
    const double memory  = bytes / rate;
    const double sums    = weights * (law.base + law.column * columns) / (sms * clock_hz);
    const double longer = std::max(memory, sums), shorter = std::min(memory, sums);
    return longer * std::pow(1 + std::pow(shorter / longer, law.power), 1 / law.power);
}

[[nodiscard]] constexpr const HeadCopyLaw& head_copy_law(std::int32_t columns) noexcept {
    const int tiles = head_copy_tile(columns, 0, 0, 0).token_tiles;
    return tiles == 1 ? kHeadCopyOneTile : tiles == 2 ? kHeadCopyTwoTiles : kHeadCopyFourTiles;
}

// A row kept lies alone among others and takes this many times its share of the whole head's time.
inline constexpr float kLoneHeadRow = 1.5F;

// The share of a whole BF16 head's time that is left once the copy is read and the bars are taken:
// what the kept rows may cost. 0.57 where a fact of the board is missing.
[[nodiscard]] inline double head_copy_leaves(double rows, double k, std::int32_t columns,
                                             double sms, double clock_hz, double dram) noexcept {
    if (!(sms > 0 && clock_hz > 0 && dram > 0)) { return 0.57; }
    constexpr double kBars = 0.03;
    const double whole     = rows * k * 2 / (dram * 0.95);
    const double copy =
        head_copy_seconds(head_copy_law(columns), rows, k, columns, sms, clock_hz, dram);
    return 1 - kBars - copy / whole;
}

} // namespace ninferno::ops
