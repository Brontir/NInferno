#pragma once

// The geometry of the wide tile (Family::WideMma, generic_wide.cuh): how a call is cut into CTAs,
// what they leave one another, and which values of the activation a lane multiplies. The host and
// the kernels read it.
//
// A unit is 256 rows of the grid by 32, 64 or 96 tokens by the whole K. Its K is cut into parts,
// each summed from zero, and the unit's sums add the parts in their order. Where the units of the
// last wave are too few for the SMs, one CTA of each sums its first parts, and other CTAs share the
// rest evenly, whichever unit it is of; or all of them share all the parts, and a second kernel
// adds those up. The parts follow from K alone, so neither the call's width nor the number of SMs
// nor the sharing changes a byte. (Between generations a byte does change: their FP16 MMAs round
// differently.)

#include <cstddef>
#include <cstdint>

// The kernels ask these at run time too.
#ifdef __CUDACC__
#    define NINFERNO_WIDE_HD __host__ __device__
#else
#    define NINFERNO_WIDE_HD
#endif

namespace ninferno::ops::detail::generic {

inline constexpr int kWideStageK = 256; // K of a superblock
// A row may end inside a superblock, at a whole quarter of it, where a codec's blocks have scales
// of their own (wide::ShortRows): the rest is zeros.
inline constexpr int kWideQuarterK = kWideStageK / 4;

// The superblocks of a row, the last of which it may not fill.
[[nodiscard]] NINFERNO_WIDE_HD constexpr int wide_superblocks(int k) noexcept {
    return (k + kWideStageK - 1) / kWideStageK;
}

// A CTA's eight warps take 32 of the rows each and all of the tokens. Their registers fill an SM.
// They read one activation: two CTAs of four would hide each other's pauses, but ask the L2 for it
// twice (an RTX 5090: 386 us for 354).
inline constexpr int kWideRows     = 256;
inline constexpr int kWideWarps    = 8;
inline constexpr int kWideWarpRows = kWideRows / kWideWarps;
inline constexpr int kWideThreads  = 32 * kWideWarps;
// The tokens of a unit, by the call (wide_grid). 96 spread a weight's decoding over the most
// products; fewer fit more calls, and leave less of a unit empty.
inline constexpr int kWideColumns[]   = {96, 64, 32};
inline constexpr int kWideMostColumns = 96;
inline constexpr int kWideColumnStep  = 32; // that both are multiples of
// The most tokens of a launch: a call of more runs a pass at a time, so that its activation does
// not grow the workspace with it. A token's bytes are the same in any pass.
inline constexpr int kWidePassTokens = 1024;

// Which quarter of a superblock's values a lane multiplies, four a K step of the MMA: the codec's
// choice, by which of its codes lie together (generic_wide_codecs.cuh).
enum class WideOrder : std::uint8_t {
    Halves,   // blocks 2c and 2c + 1 of 32 values, eight of each in turn
    Quarters, // 16 values of each of the four blocks 4 (c / 2) .. + 3
    Eighths,  // the same, eight of block j and of block j + 2 in turn
    Nibbles,  // block 2c, its values j and 16 + j together, then block 2c + 1
    Pairs,    // the same blocks, a byte's two nibbles, values j and 16 + j, side by side
    Straight, // blocks 2c and 2c + 1, as their values follow one another
    Lines,    // 16 values of each of the four quarters in turn: four lanes, 64 together
};
inline constexpr int kWideOrders = 7;

// The first of the four values lane column c multiplies at step 0 .. 15 of a superblock. The others
// follow it; of Pairs they are the 16th past it and the two after these.
[[nodiscard]] NINFERNO_WIDE_HD constexpr int wide_value(WideOrder order, int c, int step) noexcept {
    const int run = step >> 2, odd = step & 1, second = (step >> 1) & 1;
    if (order == WideOrder::Halves) return 64 * c + 32 * second + 8 * run + 4 * odd;
    if (order == WideOrder::Quarters) {
        return 128 * (c >> 1) + 32 * (step & 3) + 16 * (c & 1) + 4 * run;
    }
    if (order == WideOrder::Eighths) {
        return 128 * (c >> 1) + 32 * ((run & 1) + 2 * second) + 16 * (c & 1) + 8 * (run >> 1) +
               4 * odd;
    }
    if (order == WideOrder::Straight) return 64 * c + 4 * step;
    if (order == WideOrder::Lines) return 64 * run + 16 * c + 4 * (step & 3);
    if (order == WideOrder::Pairs) return 64 * c + 32 * (run >> 1) + 8 * (run & 1) + 2 * (step & 3);
    return 64 * c + 32 * (run >> 1) + 16 * second + 8 * (run & 1) + 4 * odd;
}

[[nodiscard]] NINFERNO_WIDE_HD constexpr int wide_value_apart(WideOrder order, int i) noexcept {
    return order == WideOrder::Pairs ? (i >> 1) + 16 * (i & 1) : i;
}

// Every order has every value once.
static_assert([] {
    for (int order = 0; order < kWideOrders; ++order) {
        bool taken[kWideStageK] = {};
        for (int c = 0; c < 4; ++c) {
            for (int step = 0; step < 16; ++step) {
                const int first = wide_value(static_cast<WideOrder>(order), c, step);
                for (int i = 0; i < 4; ++i) {
                    taken[first + wide_value_apart(static_cast<WideOrder>(order), i)] = true;
                }
            }
        }
        for (const bool t : taken) {
            if (!t) return false;
        }
    }
    return true;
}());

// The parts of K. An output adds the products of a part to an FP16, sixteen a time, and then the
// parts, and of both sums the longer makes most of its error: 16 superblocks (K 4096) or fewer are
// a part each.
inline constexpr int kWideMostParts = 16;

[[nodiscard]] constexpr int wide_part(int superblocks) noexcept {
    return (superblocks + kWideMostParts - 1) / kWideMostParts;
}

// What a CTA sums at once: parts first .. last - 1 of a unit. A CTA that shares what units leave
// goes on with the handed parts next .. end - 1 (WideGrid::rest).
struct WidePiece {
    int unit, first, last;
    int next = 0, end = 0;
};

struct WideGrid {
    int row_units = 0, column_units = 0;
    int columns     = 0; // of a unit
    int superblocks = 0; // of K
    int part        = 0; // superblocks of a part; the last may have fewer
    int parts       = 0; // of a unit
    int whole       = 0; // the first units, a CTA each
    int own         = 0; // the parts of any other unit that the CTA that stores it sums itself; 0:
                         // no CTA of the tile stores it, wide_collect_kernel does
    int helpers = 0;     // the CTAs that share the rest
    bool ahead  = false; // wide_asks_ahead, of the launch
    bool under  = false; // wide_begins_under, of the launch
    int early   = 0;     // wide_early_ctas, of a launch under the preparation

    [[nodiscard]] NINFERNO_WIDE_HD constexpr int units() const noexcept {
        return row_units * column_units;
    }

    [[nodiscard]] NINFERNO_WIDE_HD constexpr int shared() const noexcept { return units() - whole; }

    [[nodiscard]] NINFERNO_WIDE_HD constexpr int ctas() const noexcept {
        return whole + helpers + (own > 0 ? shared() : 0);
    }

    // The warp-sized sets of rows left for the second kernel, counted at the full width.
    [[nodiscard]] NINFERNO_WIDE_HD constexpr int collectors() const noexcept {
        return own > 0 ? 0 : shared() * kWideWarps;
    }

    // The parts the helpers sum and hand over, and the place of one among them.
    [[nodiscard]] NINFERNO_WIDE_HD constexpr int handed() const noexcept {
        return shared() * (parts - own);
    }

    [[nodiscard]] NINFERNO_WIDE_HD constexpr int handed_at(int unit, int p) const noexcept {
        return (unit - whole) * (parts - own) + p - own;
    }

    // From handed part `at` on, before `end`: those of one unit.
    [[nodiscard]] NINFERNO_WIDE_HD constexpr WidePiece rest(int at, int end) const noexcept {
        const int each = parts - own, first = own + at % each;
        const int last = first + end - at < parts ? first + end - at : parts;
        return {whole + at / each, first, last, at + last - first, end};
    }

    // CTAs start in their order, so those that wait for others are the last ones.
    [[nodiscard]] NINFERNO_WIDE_HD constexpr WidePiece piece(int cta) const noexcept {
        if (cta < whole) return {cta, 0, parts};
        const int j = cta - whole;
        if (j >= helpers) return {whole + j - helpers, 0, own};
        return rest(j * handed() / helpers, (j + 1) * handed() / helpers);
    }

    // The units of the same rows run together, so that their weights are read once from memory:
    // the other order took 15 % longer on an RTX 3060, and no less anywhere.
    [[nodiscard]] NINFERNO_WIDE_HD constexpr int row_of(int unit) const noexcept {
        return unit / column_units * kWideRows;
    }

    [[nodiscard]] NINFERNO_WIDE_HD constexpr int token_of(int unit) const noexcept {
        return unit % column_units * columns;
    }
};

// On RTX 40 a CTA asks the L2 for the next superblock of its weights while it multiplies one, where
// the DRAM takes longer to bring a superblock to every SM than the products take: then both run
// side by side. A call of up to 128 tokens of Q6_K takes 16 % less by it, of Q5_K 8, of Q4_K 4 (the
// sum of 16 to 26 calls on four boards). It costs 2 to 15 % where several units of the same rows
// find the weights in the L2 anyway, and where a matrix leaves an SM few superblocks; 4 to 6 % for
// the codecs that load a superblock's codes in few long pieces (kAhead); and 1 to 25 % on RTX 50.
// An RTX 3060's L2, 3 MiB, has lost a superblock by its turn (13 % slower).
inline constexpr int kWideAheadUnits       = 2; // of the same rows, at most
inline constexpr int kWideAheadSuperblocks = 4; // of one column of units, at least, for each SM

[[nodiscard]] constexpr bool wide_asks_ahead(const WideGrid& g, int sms) noexcept {
    return g.column_units <= kWideAheadUnits &&
           g.row_units * g.superblocks >= kWideAheadSuperblocks * sms;
}

// A lane's sums of a part, in chunks of sixteen bytes: an FP16 for each of its rows and tokens, and
// its rows' units.
[[nodiscard]] NINFERNO_WIDE_HD constexpr int wide_sum_chunks(int columns) noexcept {
    return columns / 8 + 1;
}

// A CTA of full-width collectors, as priced in wide_clocks. Keep the producer plan and
// the number of parts independent of how the second kernel divides the columns.
[[nodiscard]] constexpr int wide_collect_warps(const WideGrid& g, int sms) noexcept {
    const int warps = (g.collectors() + sms - 1) / sms;
    return warps < 1 ? 1 : warps < kWideWarps ? warps : kWideWarps;
}

// Give several warps the same 32 rows, each taking one or two groups of sixteen tokens.
// Keep the original full-width collector when the extra warps would need a second wave.
[[nodiscard]] constexpr int wide_collect_groups(int columns) noexcept {
    return columns == 32 ? 2 : columns / 32;
}

struct WideCollectLaunch {
    int groups, warps, ctas;
};

[[nodiscard]] constexpr WideCollectLaunch wide_collect_launch(const WideGrid& g, int sms) noexcept {
    // With at most half a CTA of readers per SM, spend the spare
    // warp slots on narrower stripes. Each warp folds just 16 tokens.
    const int stripes = g.columns / 16;
    const int narrow  = g.collectors() * stripes;
    if (stripes > 2 && narrow > 0 && narrow <= (kWideWarps / 2) * sms) {
        const int warps = (narrow + sms - 1) / sms;
        return {stripes, warps, (narrow + warps - 1) / warps};
    }
    const int groups  = wide_collect_groups(g.columns);
    const int readers = g.collectors() * groups;
    if (readers <= kWideWarps * sms && readers > 0) {
        const int warps = (readers + sms - 1) / sms;
        return {groups, warps, (readers + warps - 1) / warps};
    }
    const int warps = wide_collect_warps(g, sms);
    return {1, warps, (g.collectors() + warps - 1) / warps};
}

// A CTA's sums of a part, in bytes.
[[nodiscard]] constexpr std::int64_t wide_part_bytes(int columns) noexcept {
    return std::int64_t{wide_sum_chunks(columns)} * 16 * kWideThreads;
}

// What a plan is priced by: the SMs, and the sums CTAs leave one another that the L2 cannot hold go
// through the DRAM. Where neither is known (0) none do.
struct WideBoard {
    int sms         = 1;
    std::int64_t l2 = 0; // bytes
    int dram        = 0; // bytes a clock, of all SMs together
};

[[nodiscard]] constexpr WideBoard wide_board(int sms, double l2_bytes, double dram_bytes_per_s,
                                             double clock_hz) noexcept {
    return {sms, static_cast<std::int64_t>(l2_bytes),
            clock_hz > 0 ? static_cast<int>(dram_bytes_per_s / clock_hz) : 0};
}

// What the tile takes, in clocks of its SM: a superblock, whose products alone are 128 a token; a
// CTA's start and its outputs; a part handed over, and one added by the CTA that waited for it.
struct WideClocks {
    int superblock, start, handed, added;
};

// Fitted to the plans of 385 calls on seven boards (tools/fits/wide_tile/fit_plan.py;
// docs/maintainer/route-rules.md): on eight, the one the clocks take is 0.4 % slower than the best
// on average, 9 % at most.
[[nodiscard]] constexpr WideClocks wide_clocks_of(int columns) noexcept {
    return {columns == 96   ? 13600
            : columns == 64 ? 9680
                            : 6470,
            3580 + 195 * columns, 2350, 780 + 26 * columns};
}

// The bytes a clock an SM reads of the parts in wide_collect_kernel, and the share of the L2 that
// holds sums on their way: what does not fit takes the DRAM a tenth longer than one trip.
inline constexpr int kWideCollectBytes = 12;
inline constexpr int kWideSumsOfL2     = 4;
inline constexpr int kWideSpillTenths  = 11;

// The clocks of a launch: whole waves, then what is left. There a CTA that stores a unit sums its
// own parts and adds up the others' when the slowest helper has ended.
[[nodiscard]] constexpr std::int64_t wide_clocks(const WideGrid& g, const WideBoard& b) noexcept {
    const WideClocks c      = wide_clocks_of(g.columns);
    const std::int64_t unit = c.start + std::int64_t{g.superblocks} * c.superblock;
    if (g.shared() == 0) return (g.units() + b.sms - 1) / b.sms * unit;
    const std::int64_t part    = std::int64_t{g.part} * c.superblock;
    const std::int64_t helper  = (g.handed() + g.helpers - 1) / g.helpers * (part + c.handed);
    std::int64_t clocks        = g.whole / b.sms * unit + c.start;
    const std::int64_t spilled = g.handed() * wide_part_bytes(g.columns) - b.l2 / kWideSumsOfL2;
    if (b.dram > 0 && spilled > 0) clocks += spilled * kWideSpillTenths / (10 * b.dram);
    if (g.own == 0) {
        const std::int64_t of_sm =
            g.parts * wide_part_bytes(g.columns) / kWideWarps * wide_collect_warps(g, b.sms);
        return clocks + helper + of_sm / kWideCollectBytes;
    }
    const std::int64_t own = g.own * part;
    return clocks + (own > helper ? own : helper) + std::int64_t{g.parts - g.own} * c.added;
}

// The launch of `tokens` tokens into `rows` rows of the grid by units of `columns` tokens: of the
// ways to share the last wave the one of the fewest clocks.
[[nodiscard]] constexpr WideGrid wide_grid(int rows, int superblocks, int tokens,
                                           const WideBoard& b, int columns) noexcept {
    WideGrid g;
    g.row_units    = (rows + kWideRows - 1) / kWideRows;
    g.column_units = (tokens + columns - 1) / columns;
    g.columns      = columns;
    g.superblocks  = superblocks;
    g.part         = wide_part(superblocks);
    g.parts        = (superblocks + g.part - 1) / g.part;
    g.whole        = g.units();
    g.own          = g.parts;
    WideGrid best  = g;
    const int over = g.units() % b.sms;
    g.whole -= over;
    for (g.own = g.parts - 1; over > 0 && g.own >= 0; --g.own) {
        const int free = g.own > 0 ? b.sms - over : b.sms;
        g.helpers      = g.handed() < free ? g.handed() : free;
        if (wide_clocks(g, b) < wide_clocks(best, b)) best = g;
    }
    return best;
}

// The best of the widths.
[[nodiscard]] constexpr WideGrid wide_grid(int rows, int superblocks, int tokens,
                                           const WideBoard& b) noexcept {
    WideGrid best = wide_grid(rows, superblocks, tokens, b, kWideColumns[0]);
    for (const int columns : kWideColumns) {
        const WideGrid g = wide_grid(rows, superblocks, tokens, b, columns);
        if (wide_clocks(g, b) < wide_clocks(best, b)) best = g;
    }
    return best;
}

// The shared memory of a CTA: what a warp's outputs pass through (generic_wide_call.cuh), its sums
// of sixteen tokens, two tokens a word, and its rows' units; then the codec's table.
inline constexpr int kWideWarpWords   = 32 * 8 + kWideWarpRows;
inline constexpr int kWideOutputBytes = kWideWarps * kWideWarpWords * 4;

// The CTAs that prepare `tokens` tokens of the activation: each takes tokens q and q + 8 of a
// sixteen.
[[nodiscard]] constexpr int wide_prepare_ctas(int tokens) noexcept {
    const int rest = tokens % 16;
    return tokens / 16 * 8 + (rest < 8 ? rest : 8);
}

[[nodiscard]] NINFERNO_WIDE_HD constexpr int wide_prepared_token(int cta) noexcept {
    return cta / 8 * 16 + cta % 8;
}

// The tokens of the call's units, all of which its preparation writes, zeros past the call's last
// one. The tile asks for its activation only a few steps ahead: what no CTA had written came from
// the DRAM, and it waited for that at every step. So calls of 40 to 52 tokens took 4 to 12 % longer
// in the mean on six boards of RTX 40 and 50, calls of 72 or 80 tokens 5 to 14 % (45 % at most).
[[nodiscard]] constexpr int wide_unit_tokens(int tokens, int columns) noexcept {
    return (tokens + columns - 1) / columns * columns;
}

// Whether the tile of a pass begins while its preparation still runs, on a device that lets one
// kernel begin under another (generic_wide.cuh, kCarveout): where each of the two has a CTA an SM
// at most (of the preparation those with a token of the call, not the few that only write zeros).
// Under the split of an SM's memory that the tile needs, an SM holds one CTA at a time, of either
// kernel, where the driver's split holds six (RTX 5090 and 5070 Ti, CTAs of 9 216 and of 15 424
// bytes of shared memory: 1 at 12 % shared, 6 at the driver's). So a kernel of more CTAs than SMs
// runs in turns there. 1 024 tokens of K 3840 were prepared in 18.4 us for 12.0 on an RTX 5070 Ti
// and in 9.9 for 8.3 on an RTX 5090. Of the plans of five calls timed both ways, those of a CTA an
// SM took 1.2 to 4.1 % less under the preparation on the RTX 5070 Ti (3.4 to 6.7 on the RTX 5090,
// the median plan of a call) and those of two CTAs an SM 0.8 to 1.1 % more (0.0 to 1.3).
[[nodiscard]] constexpr bool wide_begins_under(const WideGrid& g, int tokens, int sms) noexcept {
    return wide_prepare_ctas(tokens) <= sms && g.ctas() <= sms;
}

// Of a tile that begins under its preparation, the CTAs that begin at once. A CTA of the tile does
// not begin on an SM while a CTA of the preparation holds it (of 170 CTAs behind a kernel with a
// CTA on every SM of an RTX 5090, none; behind one with a CTA on 102 SMs, all, on the other 68).
// So the tile's first CTAs take the SMs the preparation has none on, and the others the SMs its
// CTAs leave. Only the first ask for their weights while they wait (WideGrid::early).
[[nodiscard]] constexpr int wide_early_ctas(int tokens, int sms) noexcept {
    const int free = sms - wide_prepare_ctas(tokens);
    return free > 0 ? free : 0;
}

// A K step of a unit's activation, in bytes. The tile loads up to four steps past the last one.
[[nodiscard]] NINFERNO_WIDE_HD constexpr int wide_step_bytes(int columns) noexcept {
    return 16 * columns * 2;
}

// What a call takes of the workspace, in bytes and in the order it allocates it.
struct WidePlanes {
    std::size_t values = 0; // the activation, FP16
    std::size_t scales = 0; // FP32 [tokens]
    std::size_t sums   = 0; // the parts CTAs leave one another
    std::size_t flags  = 0; // that they have come: a word a warp
};

[[nodiscard]] constexpr WidePlanes wide_planes(const WideGrid& g) noexcept {
    const auto units  = static_cast<std::size_t>(g.column_units);
    const auto handed = static_cast<std::size_t>(g.handed());
    const auto step   = static_cast<std::size_t>(wide_step_bytes(g.columns));
    return {.values = (units * static_cast<std::size_t>(g.superblocks) * 16 + 4) * step,
            .scales = units * static_cast<std::size_t>(g.columns) * 4,
            .sums   = handed * static_cast<std::size_t>(wide_part_bytes(g.columns)),
            .flags  = g.own > 0 ? handed * kWideWarps * 4 : 0};
}

// A part's sums of a row are in a power of two that keeps a weight below 64, and below 4 times that
// where a later superblock's scale is larger (generic_wide.cuh). The activation is below a power of
// two that keeps the sum of K such products inside FP16, whatever the values.
inline constexpr int kWideWeightBound = 64;
inline constexpr int kWideGrowth      = 4;

[[nodiscard]] NINFERNO_WIDE_HD constexpr float wide_activation_bound(int k) noexcept {
    float bound = 32768.0F / (kWideWeightBound * kWideGrowth);
    for (int values = 1; values < k; values *= 2) bound *= 0.5F;
    return bound;
}

static_assert(wide_activation_bound(3840) == 0x1p-5F && wide_activation_bound(15360) == 0x1p-7F);
static_assert(3840 * wide_activation_bound(3840) * kWideWeightBound * kWideGrowth <= 32768.0F);
static_assert(4352 * wide_activation_bound(4352) * kWideWeightBound * kWideGrowth <= 32768.0F);

} // namespace ninferno::ops::detail::generic

#undef NINFERNO_WIDE_HD
