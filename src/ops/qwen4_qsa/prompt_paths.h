#pragma once

// Which kernel a prompt's call of Qwen4's sparse attention runs from sm_80 on (16 query heads, no
// invariant routes), and the keys a row of it goes through, in plain C++: the launch
// (masked_attention.cu) follows the rules and the configuration choice (product/choice/choice.cpp)
// prices a prompt by them. A call ends at `keys` visible keys and has `width` rows.

#include <algorithm>
#include <cmath>

namespace ninferno::ops {

inline constexpr int kQwen4QsaRowKeys   = 4 * (512 + 1); // of a row's own: its pools and its tail
inline constexpr int kQwen4QsaDenseKeys = kQwen4QsaRowKeys - 1; // a row of so many selects them all
inline constexpr int kQwen4QsaUnionRows = 8; // that the union-sparse kernel takes at a time

// The visible keys of a call's rows, on average.
[[nodiscard]] constexpr double qwen4_qsa_seen_keys(int width, double keys) {
    return std::max(1.0, keys - width / 2.0);
}

// The path of a call over FP8 keys, a fixed rule of its shape (never of the data): the kernel that
// multiplies less. The dense prompt kernel with the key mask multiplies a row by every visible key,
// N - W / 2 of them on average in a call of W rows ending at N keys, and does no less for a few
// rows than for half a tile's 64. The union-sparse kernel takes 8 rows at a time over the union of
// their blocks: for rows choosing their 513 blocks independently (a real text's neighbours overlap
// more) U(N) = N (1 - (1 - 2052 / N)^8) keys. A row by a key costs it 1.5x. Measured on the RTX
// 4070 Ti and the RTX 4060 Ti, 244 shapes of 16 to 2048 rows, 1.5K to 24K keys, rows choosing
// nearly alike and far apart; us, dense / sparse on the RTX 4070 Ti at 6K keys, rows far apart:
//   W   16:  163 /   71
//   W   48:  157 /  187
//   W  256:  339 /  807
//   W 2048: 2785 / 4809
// Any ratio from 1.4 to 1.6 loses 5.4 % to the better kernel by the mean of the shapes, the
// union-sparse kernel alone 33 %.
[[nodiscard]] inline bool qwen4_qsa_fp8_masked_takes(int width, double keys) {
    constexpr int kLeastRows   = 64; // kMxfp8TiledQueryRows / 2
    constexpr double kOverMask = 1.5;
    const double n             = std::max(keys, 1.0);
    const double row           = std::min<double>(n, kQwen4QsaRowKeys);
    const double unions        = n * (1.0 - std::pow(1.0 - row / n, kQwen4QsaUnionRows));
    const int grouped = (width + kQwen4QsaUnionRows - 1) / kQwen4QsaUnionRows * kQwen4QsaUnionRows;
    return kOverMask * grouped * unions >=
           std::max(width, kLeastRows) * qwen4_qsa_seen_keys(width, n);
}

// Over BF16 keys the pair kernel (AQ): two rows' union takes at most twice a row's blocks. Four
// warps repeat QK and divide PV, at most five rows' worth of products. Leave room for scattered
// page reads and for enough pairs (two CTAs each) to fill the board.
[[nodiscard]] constexpr bool qwen4_qsa_bf16_pairs_take(int width, double keys) {
    return width >= 512 && qwen4_qsa_seen_keys(width, keys) >= 24.0 * kQwen4QsaRowKeys;
}

} // namespace ninferno::ops
