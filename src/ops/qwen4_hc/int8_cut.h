#pragma once

// How the int8 mix cuts a call into CTAs (int8_mix.cu): a law of its steps on the board's SMs.
// Every cut gives the same bytes, so the law is about time alone.

#include <algorithm>
#include <cstddef>
#include <limits>

namespace ninferno::ops::hc {

// A short dependent mix starts Up while Down is still resident. Leave one SM
// for each Up CTA if halving the number of Down bands makes both grids fit.
inline constexpr int q8_down_bands(int bands, int slices, int groups, int sms) {
    return bands == 4 && 2 * slices + groups <= sms && sms < 4 * slices + groups ? 2 : bands;
}

// The shortest Q8 Combine up CTA projects sixteen channels. At 128
// registers a thread, an SM holds four such CTAs or one of sixteen
// warps. A separate reduction leaves 96 registers after allocation
// rounding and lets a fifth short CTA fit (13,536 B shared each).
enum class Q8Tile { Generic, Fold, Separate };

inline constexpr Q8Tile q8_tile(int hidden, int tokens, int splits, int sms) {
    if (tokens > 8 || (tokens <= 4 && splits != 4)) { return Q8Tile::Generic; }
    const int blocks = hidden / 16;
    if (blocks > 5 * sms) { return Q8Tile::Generic; }
    // Beyond four, splitting off the reduction saves a second wave.
    if (tokens > 4 || blocks > 4 * sms) { return Q8Tile::Separate; }
    // A single column fits four warps even with the reduction. Retain
    // the two-CTA bound for the larger folded tiles.
    if (tokens == 1 || blocks <= 2 * sms) { return Q8Tile::Fold; }
    return Q8Tile::Generic;
}

// The columns of a tile, in eights; of down, the slices of K a CTA takes in turn and the bands of
// its rows, a CTA each; of up, the tiles a CTA takes in turn.
struct Cut {
    int eights = 1, slices = 1, bands = 1, tiles = 1;

    friend bool operator==(const Cut&, const Cut&) = default;
};

// A call as its cut sees it.
struct CutCall {
    int tokens             = 0;
    int slices             = 0;               // of down's K: a CTA each, or `turn` of them in turn
    int turn               = 1;               // 1: the slices do not go in turns
    int groups             = 0;               // of up's channels, a CTA each
    int eights             = 0;               // of the widest tile
    int four_bands_tokens  = 0;               // the most tokens whose rows go in four bands
    std::size_t down_bytes = 0, up_bytes = 0; // the two matrices
    std::size_t column_bytes = 0;             // what down reads of a column
};

// What the kernels cost, in steps of cut_of, on every board: fitted by
// tools/fits/qwen4_hc/fit_cut.py on 9 to 4096 columns in every cut (decision 207).
inline constexpr float kDownStart = 1.5F;  // a down CTA
inline constexpr float kSliceLoad = 2.0F;  // a slice's weights in it, for all rows
inline constexpr float kUpStart   = 0.75F; // an up CTA, its weights with it
inline constexpr float kRead      = 0.2F;  // a MiB of weights that the CTAs of the call read
inline constexpr float kReadAgain = 1.0F;  // a MiB that comes from the DRAM a second time
inline constexpr float kLateStart = 1.0F;  // of up's CTAs, where none finds an SM beside down's

struct CutBoard {
    int sms              = 0;
    std::size_t l2_bytes = 0;
    bool early = false; // a kernel's CTAs start before their input is there, on the SMs left free
};

// The cut whose busiest SM has the fewest steps. A step is eight columns through a CTA: all rows
// of down by a slice, or the channels of an up CTA. Every tile reads down's weights, every run of
// tiles up's. Tiles that do not run side by side read them after others, and bands that do not (a
// launch goes band by band) their columns: from the DRAM where the L2 does not hold them twice.
// Where kernels start early, up's CTAs load their weights beside down's, those that find an SM.
inline Cut cut_of(const CutCall& call, const CutBoard& board) {
    const auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    const auto busiest  = [&](int ctas, float steps) {
        return static_cast<float>(ceil_div(ctas, board.sms)) * steps;
    };
    const auto mib   = [](std::size_t bytes) { return static_cast<float>(bytes) / (1 << 20); };
    const auto again = [&](std::size_t bytes, int passes) {
        return 2 * bytes <= board.l2_bytes
                   ? 0.0F
                   : kReadAgain * mib(bytes) * static_cast<float>(passes - 1);
    };
    // The runs of tiles of `side` CTAs that the SMs take one after another.
    const auto runs = [&](int side, int tiles) {
        return ceil_div(tiles, std::max(1, board.sms / side));
    };
    Cut best;
    float least = std::numeric_limits<float>::max();
    for (int eights = call.eights; eights > 0; eights /= 2) {
        const int tiles  = ceil_div(call.tokens, 8 * eights);
        const auto width = static_cast<float>(eights);
        Cut cut{.eights = eights};
        float down = std::numeric_limits<float>::max(), up = down;
        int downs = 0, ups = 0; // the CTAs of the two
        const auto offer = [&](int in_turn, int bands) {
            const int side    = call.slices / in_turn * bands;
            const float share = static_cast<float>(in_turn) / static_cast<float>(bands);
            const float steps = busiest(side * tiles, kDownStart + share * (kSliceLoad + width)) +
                                kRead * mib(call.down_bytes) * static_cast<float>(tiles) +
                                again(call.down_bytes, runs(side, tiles)) +
                                again(call.column_bytes * static_cast<std::size_t>(call.tokens),
                                      side * tiles > board.sms ? bands : 1);
            if (steps < down) {
                down = steps, downs = side * tiles, cut.slices = in_turn, cut.bands = bands;
            }
        };
        offer(1, 1);
        offer(1, 2);
        // Four bands are for the narrowest tile: of a wider one a quarter's threads would stage
        // four pieces.
        if (eights == 1 && call.tokens <= call.four_bands_tokens) { offer(1, 4); }
        if (call.turn > 1) { offer(call.turn, 1); }
        for (int run = 1; run < 2 * tiles; run *= 2) {
            const int in_turn = std::min(run, tiles), side = ceil_div(tiles, in_turn);
            const float steps =
                busiest(call.groups * side, kUpStart + width * static_cast<float>(in_turn)) +
                kRead * mib(call.up_bytes) * static_cast<float>(side) +
                again(call.up_bytes, runs(call.groups, side));
            if (steps < up) { up = steps, ups = call.groups * side, cut.tiles = in_turn; }
        }
        const float late = static_cast<float>(std::clamp(downs + ups - board.sms, 0, ups)) /
                           static_cast<float>(ups);
        const float steps = down + up + (board.early ? kLateStart * late : 0.0F);
        if (steps < least) { least = steps, best = cut; }
    }
    return best;
}

} // namespace ninferno::ops::hc
