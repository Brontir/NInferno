#pragma once

#include "ops/softmax_attention/gemma4/thin_decode.h"

namespace ninferno::ops::detail {

// The tile of a full layer whose products are summed in FP16, and of one on Volta: twice the rows
// of the other one's, half the reads of the keys. With sums in FP32 it is up to 25 % slower on an
// RTX 5070 Ti, so the invariant routes keep PrefillConfig's (launch.cu).
inline constexpr int kGemma4TallWarpRows = 8;
// Twice as many again for a call long enough to fill them (gemma4_taller): the same bytes.
inline constexpr int kGemma4TallerWarpRows = 16;
inline constexpr int kGemma4TallKeys       = 64;

// Whether a layer's window is wide enough for it, as Glimmer's of 2048 keys is: its 128 rows see
// 127 keys more between them than one does. gpt-oss's of 128 keys is not.
constexpr bool gemma4_tall_window(int window) { return window == 0 || window >= 1024; }

// Whether a prompt call outside the invariant routes (--activations exact) sums a tile's products
// in FP16 (fp16_prompt.cu): heads of one warp column. More columns have more output sums a lane
// than registers for a second set of them: the 32-row tile of a sliding layer is 2 to 5 % slower
// so, the wide one of a full layer 35 to 46 %.
constexpr bool gemma4_fp16_sums(int arch, int head_dim, bool tall) {
    if (arch < 75 || (head_dim != 64 && head_dim != 128)) { return false; }
    // In the tall tile on every such board; gpt-oss's heads from RTX 30 on, for nobody timed them on
    // an A100 (sm_80). A narrow window's calls are short: Turing (13 to 17 % less) and RTX 50 (3 %); on an RTX 3090
    // and a 4090 they are 4 to 8 % slower.
    return tall ? head_dim == 128 || arch == 75 || arch >= 86 : arch == 75 || arch >= 120;
}

// Builds with the tile of 256 rows (DECISIONS 434), for heads of 64, gpt-oss's. Its 512 threads
// leave a lane 128 registers, and a lane of heads of 128 wants more: 2.1 to 4 times as slow on an
// RTX 3090 and a 2080 Ti.
constexpr bool gemma4_taller_tile(int arch, int head_dim) {
    return head_dim == 64 && (arch == 75 || arch >= 86);
}

// Builds that have the tall tile chained too (kernel.cuh, Chain), of 256 rows for heads of 64 and
// of 128 for heads of 128: where the chained kernel runs at the plain one's speed
// (attention_chain_measured), RTX 50.
constexpr bool gemma4_tall_chain(int arch) { return arch >= 120; }

// A CTA of 256 rows in the time of one of 128 over the same keys, gpt-oss's heads after 4,096 and
// 24,576 tokens, one-byte and BF16 rows: RTX 2080 Ti 1.47 to 1.54 and RTX 3090 1.45 to 1.57
// (one-byte alone), RTX 40 1.60 and 1.69 (4070 Ti, 4090), RTX 50 1.67 and 1.73 (5070 Ti).
constexpr double gemma4_taller_time(int arch) {
    return arch >= 120 ? 1.7 : arch >= 89 ? 1.64 : 1.5;
}

// The tiles of keys and values that a CTA keeps in shared memory at once (DECISIONS 440): with one,
// its warps meet at four barriers a tile, or eight over one-byte rows, and stand in line for the
// tensor cores between them. Heads of 128 gain 3 % more on RTX 50 by a third, which lets half of
// the warps work a step late; gpt-oss's gain nothing by it. Three of theirs are 100 KB, and of the
// 128 KB of an RTX 30 or 40 that leaves the reads too little: 1.3 to 2.2 times as slow. Turing's
// 64 KB hold two tiles of gpt-oss's heads and one of the wider.
constexpr int gemma4_prompt_tiles(int arch, int keys, int head_dim) {
    if (arch < 75 || keys != kGemma4TallKeys) { return 1; }
    if (head_dim != 128) { return 2; }
    return arch >= 120 ? 3 : arch >= 80 ? 2 : 1;
}

template <class Geo, int Arch>
inline constexpr bool kGemma4Fp16Full = gemma4_fp16_sums(Arch, Geo::D, true);
template <class Geo, int Arch>
inline constexpr bool kGemma4Fp16Sliding = gemma4_fp16_sums(Arch, Geo::D, false);
template <class Geo, int Keys, int Arch>
inline constexpr int kGemma4PromptTiles = gemma4_prompt_tiles(Arch, Keys, Geo::D);

template <class Geo, int WR, int Bc, bool Fp8, bool Chain = false>
[[nodiscard]] Gemma4AttentionKernel gemma4_fp16_prompt_kernel();

} // namespace ninferno::ops::detail
