#pragma once

// How the int8 mix cuts a call into CTAs (int8_mix.cu): a law of its steps on the board's SMs.
// Every cut gives the same bytes, so the law is about time alone.

#include <algorithm>
#include <cstddef>
#include <limits>

namespace ninferno::ops::hc {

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

// What the kernels cost beside the products, in steps of cut_of.
struct CutCosts {
    float up_start;   // of an up CTA
    float down_start; // of a down CTA with all rows
    float band_start; // of one with a band of them
    float slice_load; // a slice's weights
    float read_again; // a MiB read from the DRAM a second time
};

// Fitted by tools/fits/qwen4_hc/fit_cut.py on 9 to 4096 columns in every cut (decision 207). Where
// a call's kernels start before their input is there (programmatic dependent launch), a CTA of all
// rows loads its slices behind the products, and one of a band starts with its weights loaded.
inline constexpr CutCosts kCutCosts{1.0F, 2.0F, 2.0F, 0.75F, 1.0F};
inline constexpr CutCosts kEarlyCutCosts{1.0F, 4.0F, 1.0F, 0.0F, 1.0F};

struct CutBoard {
    int sms              = 0;
    std::size_t l2_bytes = 0;
    CutCosts costs       = kCutCosts;
};

// The cut whose busiest SM has the fewest steps. A step is eight columns through a CTA: all rows of
// down by a slice, or the channels of an up CTA. Tiles that do not run side by side read the
// weights again, and bands that do not (a launch goes band by band) their columns: from the DRAM
// where the L2 does not hold them twice.
inline Cut cut_of(const CutCall& call, const CutBoard& board) {
    const auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    const auto busiest  = [&](int ctas, float steps) {
        return static_cast<float>(ceil_div(ctas, board.sms)) * steps;
    };
    const auto again = [&](std::size_t bytes, int passes) {
        constexpr float kMiB = 1024.0F * 1024.0F;
        return 2 * bytes <= board.l2_bytes ? 0.0F
                                           : board.costs.read_again * static_cast<float>(bytes) /
                                                 kMiB * static_cast<float>(passes - 1);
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
        const auto offer = [&](int in_turn, int bands) {
            const int side    = call.slices / in_turn * bands;
            const float start = bands > 1 ? board.costs.band_start : board.costs.down_start;
            const float share = static_cast<float>(in_turn) / static_cast<float>(bands);
            const float steps =
                busiest(side * tiles, start + share * (board.costs.slice_load + width)) +
                again(call.down_bytes, runs(side, tiles)) +
                again(call.column_bytes * static_cast<std::size_t>(call.tokens),
                      side * tiles > board.sms ? bands : 1);
            if (steps < down) { down = steps, cut.slices = in_turn, cut.bands = bands; }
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
                busiest(call.groups * side,
                        board.costs.up_start + width * static_cast<float>(in_turn)) +
                again(call.up_bytes, runs(call.groups, side));
            if (steps < up) { up = steps, cut.tiles = in_turn; }
        }
        if (down + up < least) { least = down + up, best = cut; }
    }
    return best;
}

} // namespace ninferno::ops::hc
