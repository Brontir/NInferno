#pragma once

// The blocks a q/k/v preparation (gemma4_qkv_prepare, dense_qkv_prepare) gives each token.

namespace ninferno::ops::detail {

// The blocks an SM holds of either kernel: 256 threads of 72 to 80 registers. (Four of
// dense_qkv_prepare's for heads of 64 and 128, of 64 registers: some 0.1 us a call.)
inline constexpr int kQkvBlocksAnSm = 3;

// The blocks that share a token's rows (queries, keys and values, a head each): up to a warp a row,
// as long as every SM holds the blocks it gets at once. A warp works through its rows one after the
// other, so fewer blocks take longer; more wait for an SM, and each builds the angle table again.
// Against the best count a call of 30 to 64 tokens loses 1.6 % on the mean, with one block a token
// 38 % (eight boards, RTX 3060 to RTX 5090; the shapes of Gemma 4 and heads of 64 and 128).
[[nodiscard]] constexpr int qkv_blocks_a_token(int tokens, int rows, int warps, int sms) noexcept {
    const int most = (rows + warps - 1) / warps;
    const int held = kQkvBlocksAnSm * sms / tokens;
    return held < 1 ? 1 : held < most ? held : most;
}

// Gemma 4 12B's 24 rows and 31B's 64 in a verify of 36 tokens on an RTX 5070 Ti; a prefill chunk.
static_assert(qkv_blocks_a_token(36, 24, 8, 70) == 3);
static_assert(qkv_blocks_a_token(36, 64, 8, 70) == 5);
static_assert(qkv_blocks_a_token(512, 64, 8, 170) == 1);

} // namespace ninferno::ops::detail
