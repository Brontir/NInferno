#pragma once

// The column tiles of ggml's matrix kernel (ops/generic/ggml_mmq) that a prefill product may take,
// and what a tile of each costs: one place for the kernel's launch choice (select_launch) and the
// product's estimate of it (product/choice prefill_linears_seconds), so the estimate prices the
// tiles the kernel runs.
//
// A tile is 128 weight rows x J tokens over the whole K. Per K step its CTA decodes the weight
// rows (the same for every J) and runs one MMA per 16 rows x 8 tokens x 32 values, so a tile costs
// a fixed part plus a part in J (DECISIONS 69, 74).
//
// Two tables. Everywhere: J = 16, 32, 64, 128 and the fewest tiles, the narrower on a tie (the
// choice before DECISIONS 74). Where the generation row says mmq_work_tiles (core/generation.h:
// GA10x on the RTX 3060 and 3090, Ada on the RTX 4070 Ti and 4090, GB20x on the RTX 5090: the grids
// of DECISIONS 74) and the weight format is one those grids ran (work_tiles_format): J = 16, 32,
// 64, 80, 96, 128 and the least work ceil(columns / J) x step_share(J, the row's mmq_tile_fixed).
// Where the row also carries a launch law (Turing, the RTX 2080 Ti's grid: DECISIONS 78) the same
// widths are priced by the launch each runs (launch_seconds): its longest CTA's units times a
// unit's cost, plus the stream-k fixup where the launch splits tiles. No other generation or format
// has been run over the widths: a generation joins by its row, a format by its grid on that
// generation (work_tiles_format: IQ4_XS on Turing, GA10x, Ada and GB20x, Q3_K on GA10x, Ada and
// GB20x, Q5_K on GA10x and Ada, Q2_K on none; #619 step 13, DECISIONS 90 and 92).

#include "core/arch_registry.h"
#include "core/generation.h"
#include "core/weight.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>

namespace ninferno::mmq_columns {

inline constexpr int kTile              = 128; // the widest tile, the weight rows of every tile
inline constexpr int kTilesEverywhere[] = {16, 32, 64, 128};
inline constexpr int kTilesWork[]       = {16, 32, 64, 80, 96, 128};
inline constexpr double kTileFixed      = 0.43;

// The weight formats whose grids ran on the generation of major.minor. Q4_K and Q6_K on every
// generation of the table's own (Qwen3-8B Q4_K_M's linears, DECISIONS 74 and 78). IQ4_XS on Turing,
// GA10x, Ada and GB20x, and Q3_K on GA10x, Ada and GB20x (Qwen3-8B IQ4_XS and Q3_K_M, #619 step 13,
// DECISIONS 90: the regret at the row's mmq_tile_fixed 0.00-0.29 % against 4.9-8.4 % for the fewest
// tiles; A/B -5.9..-9.4 % over 144..256 tokens, -9.0 % for IQ4_XS on the RTX 2080 Ti under
// Turing's launch law). Q2_K keeps the fewest tiles on every generation: its grid fails the 0.5 %
// bound on each generation's large chip (RTX 3090, 4090, 5090: 1.8-3.8 %), a cost of its tile the
// law lacks (#941). Q5_K on GA10x and Ada (#619: grids 0.00-0.05 % against 4.7-6.8 %, A/Bs on the
// RTX 4060 Ti, 4070 Ti and 3090); not GB20x, where its 448-token cell is +3.5 % (open). Another
// format keeps the fewest tiles.
[[nodiscard]] constexpr bool work_tiles_format(QType qtype, int major, int minor) noexcept {
    if (qtype == QType::GGML_Q4_K || qtype == QType::GGML_Q6_K) { return true; }
    const std::string_view generation = generation_row(major, minor).name;
    const bool from_ga10x = generation == "ga10x" || generation == "ada" || generation == "gb20x";
    if (qtype == QType::GGML_IQ4_XS) { return from_ga10x || generation == "turing"; }
    if (qtype == QType::GGML_Q5_K) { return generation == "ga10x" || generation == "ada"; }
    return qtype == QType::GGML_Q3_K && from_ga10x;
}

[[nodiscard]] constexpr bool uses_work_table(int major, int minor, bool format) noexcept {
    return format && mmq_work_tiles_measured(major, minor);
}

[[nodiscard]] constexpr std::span<const int> tiles(int major, int minor, bool format) noexcept {
    return uses_work_table(major, minor, format) ? std::span<const int>(kTilesWork)
                                                 : std::span<const int>(kTilesEverywhere);
}

// The fixed share a tile of that table is priced with: the row's where it takes the work table,
// else the DECISIONS 69 point.
[[nodiscard]] constexpr double tile_fixed(int major, int minor, bool format) noexcept {
    return uses_work_table(major, minor, format) ? mmq_tile_fixed_of(major, minor) : kTileFixed;
}

// A J-column tile's K step against a 128-column tile's.
[[nodiscard]] constexpr double step_share(int j, double fixed = kTileFixed) noexcept {
    return fixed + (1 - fixed) * j / kTile;
}

[[nodiscard]] constexpr int tile_count(int columns, int j) noexcept {
    return (columns + j - 1) / j;
}

// The cost the launch choice minimises for covering `columns` tokens with tiles of width j on the
// card's table: the least work (the work table), else the fewest tiles.
[[nodiscard]] constexpr double launch_cost(int columns, int j, bool work_table,
                                           double fixed = kTileFixed) noexcept {
    return work_table ? tile_count(columns, j) * step_share(j, fixed) : tile_count(columns, j);
}

// --- The launch law (core/generation.h mmq_launch_law; DECISIONS 78) ---
//
// What ggml's matrix kernel launches for a product of `rows` x `columns` over k (select_launch
// takes its partition from launch_of): tiles of 128 rows x j columns over the whole K, one CTA a
// SM. A grid whose last wave of SMs is at least 90 % full runs a tile a CTA, in waves; else
// stream-k: min(SMs, units) CTAs take contiguous ranges of the tiles' units (a unit: one tile's
// 256-value K step, MMQ_ITER_K), and where the CTAs do not divide the tiles a fixup kernel adds the
// partial tile of every CTA whose range ends inside a tile (mmq.cuh mul_mat_q_stream_k_fixup). A
// launch takes as long as its longest CTA.
inline constexpr int kUnitK = 256;

struct ColumnLaunch {
    int j           = 0;
    int tiles       = 0;
    int blocks      = 0;     // CTAs
    int units       = 0;     // on the longest CTA
    bool split      = false; // stream-k: the CTAs share the tiles' units (else a tile a CTA)
    bool fixup      = false; // the fixup kernel runs (the CTAs do not divide the tiles)
    int partials    = 0;     // CTAs whose range ends inside a tile: the partial tiles it adds
    int split_tiles = 0;     // the tiles those ranges end in: the output tiles it adds them to
    // The most partial tiles one output tile takes: the fixup's CTA for it walks back over them one
    // after another (mmq.cuh mul_mat_q_stream_k_fixup's loop, one step a preceding CTA), so its
    // time is this many dependent rounds, not its bytes (#1095). A tile's CTAs less one.
    int rounds = 0;
};

// The fixup kernel's CTAs that move its bytes: ggml launches the stream-k grid times I / 32 (the
// tile's rows in warp-wide slices), and only the CTA whose range finishes a split tile works; it
// reads that tile's partials and reads and writes its output tile (mmq.cuh,
// mul_mat_q_stream_k_fixup). So kTile / 32 CTAs a split tile, at most one an SM (#973).
inline constexpr int kFixupCtasPerTile = kTile / 32;

[[nodiscard]] constexpr int fixup_ctas(const ColumnLaunch& l, int sms) noexcept {
    const int ctas = l.split_tiles * kFixupCtasPerTile;
    return ctas < 1 ? 1 : (ctas < sms ? ctas : sms);
}

// ggml's partition: CTA b takes units [b W / B, (b + 1) W / B) of the W units, rounded down to the
// format's K_vram (a K-quant's block is 256 values; a 32-value block format's ranges round to 8
// blocks: the same units).
[[nodiscard]] constexpr ColumnLaunch launch_of(int rows, int k, int columns, int j, int sms,
                                               bool stream_k = true, int unit_k = kUnitK,
                                               int tile_rows = kTile, int full_pct = 90) noexcept {
    ColumnLaunch l;
    l.j             = j;
    l.tiles         = tile_count(rows, tile_rows) * tile_count(columns, j);
    const int steps = std::max(1, (k + unit_k - 1) / unit_k);
    l.blocks        = l.tiles;
    l.units         = steps;
    if (sms <= 0 || l.tiles <= 0) { return l; }
    const int waves = (l.tiles + sms - 1) / sms;
    l.units         = waves * steps;
    if (!stream_k || 100 * l.tiles / (sms * waves) >= full_pct) { return l; }
    const long long work = static_cast<long long>(l.tiles) * steps;
    l.blocks             = static_cast<int>(std::min<long long>(sms, work));
    l.units              = static_cast<int>((work + l.blocks - 1) / l.blocks);
    l.split              = true;
    l.fixup              = l.tiles % l.blocks != 0;
    long long last       = -1;
    for (long long b = 1; b < l.blocks; ++b) {
        const long long end = b * work / l.blocks; // CTA b - 1's
        if (end % steps == 0) { continue; }
        ++l.partials;
        if (end / steps != last) {
            ++l.split_tiles;
            last = end / steps;
        }
    }
    // The CTAs each tile's ranges touch, in launch order: a CTA counts for its first tile, and
    // for its last where it spans several (the tiles between are its alone).
    long long tile = -1;
    int touching   = 0;
    for (long long b = 0; b < l.blocks; ++b) {
        const long long begin = b * work / l.blocks, end = (b + 1) * work / l.blocks;
        if (begin == end) { continue; }
        const long long first = begin / steps, closing = (end - 1) / steps;
        if (first == tile) {
            ++touching;
        } else {
            l.rounds = std::max(l.rounds, touching - 1);
            tile     = first;
            touching = 1;
        }
        if (closing != first) {
            l.rounds = std::max(l.rounds, touching - 1);
            tile     = closing;
            touching = 1;
        }
    }
    l.rounds = std::max(l.rounds, touching - 1);
    return l;
}

// The fixup kernel's DRAM bytes: it reads every partial tile (128 x j FP32) and reads and writes
// the output tile each is added to. (A CTA's write of its partial is the tile kernel's: it is in
// the stream-k unit's cost, the law's stream_k_unit.)
[[nodiscard]] constexpr double fixup_bytes(const ColumnLaunch& l) noexcept {
    return (l.partials + 2.0 * l.split_tiles) * kTile * l.j * 4.0;
}

// What a launch law prices a product with: its shape and the card's (the reference clock and the
// DRAM rate of core/machine_facts.h).
struct LaunchFacts {
    int rows                = 0;
    int k                   = 0;
    int sms                 = 0;
    double clock_hz         = 0;
    double dram_bytes_per_s = 0;
};

[[nodiscard]] constexpr bool priced(const LaunchFacts& f) noexcept {
    return f.rows > 0 && f.k > 0 && f.sms > 0 && f.clock_hz > 0 && f.dram_bytes_per_s > 0;
}

// The launch law of a format on compute capability major.minor: the generation row's where it
// takes the work table, else none.
[[nodiscard]] constexpr const MmqLaunchLaw* launch_law(int major, int minor, bool format) noexcept {
    return uses_work_table(major, minor, format) ? mmq_launch_law_of(major, minor) : nullptr;
}

// A width's place in the work table (the law's unit_clocks), -1 for one it does not hold.
[[nodiscard]] constexpr int work_index(int j) noexcept {
    for (std::size_t i = 0; i < std::size(kTilesWork); ++i) {
        if (kTilesWork[i] == j) { return static_cast<int>(i); }
    }
    return -1;
}

// A unit's cost of the launch against a tile-a-CTA unit of 128 columns (the share the estimate
// scales its measured 128-column step by).
[[nodiscard]] constexpr double unit_share(const ColumnLaunch& l, const MmqLaunchLaw& law) noexcept {
    const int i = work_index(l.j);
    if (i < 0 || !(law.unit_clocks[5] > 0)) { return 0; }
    return law.unit_clocks[i] / law.unit_clocks[5] * (l.split ? law.stream_k_unit : 1.0);
}

// The launch's seconds: units x a unit's clocks, and the fixup's bytes and launch where it has one.
[[nodiscard]] constexpr double launch_seconds(const ColumnLaunch& l, const MmqLaunchLaw& law,
                                              const LaunchFacts& f) noexcept {
    const int i = work_index(l.j);
    if (i < 0 || !priced(f)) { return 1e300; }
    const double unit = law.unit_clocks[i] * (l.split ? law.stream_k_unit : 1.0) / f.clock_hz;
    return l.units * unit +
           (l.fixup ? fixup_bytes(l) / f.dram_bytes_per_s + law.launch_seconds : 0.0);
}

// The cost the launch choice ranks the widths by (select_launch and pick alike): the launch law's
// seconds where the generation has one and the facts price it, else launch_cost (the least work on
// the work table, the fewest tiles elsewhere). A board of a launch-law generation whose facts give
// no roofline (an unknown id without the driver's clocks) keeps the fewest tiles of 16, 32, 64 and
// 128, the choice before DECISIONS 78: the law cannot be priced there, and no other measurement
// stands for it.
[[nodiscard]] constexpr double width_cost(int columns, int j, int major, int minor, bool format,
                                          const LaunchFacts& f) noexcept {
    if (const MmqLaunchLaw* law = launch_law(major, minor, format); law != nullptr) {
        if (priced(f)) {
            return launch_seconds(launch_of(f.rows, f.k, columns, j, f.sms), *law, f);
        }
        for (const int everywhere : kTilesEverywhere) {
            if (j == everywhere) { return tile_count(columns, j); }
        }
        return 1e300;
    }
    return launch_cost(columns, j, uses_work_table(major, minor, format),
                       tile_fixed(major, minor, format));
}

// Shared memory a tile needs, as ggml's mmq_get_nbytes_shared computes it for the MMA data layout
// (Turing on, compute capability >= 7.5; third_party/ggml-quants mmq.cuh): the column ids (J ints),
// the weight tile (I x the format's sram stride, in 32-bit words) and the activation tile (J
// block_q8_1_mmq of 144 bytes, padded to a multiple of the CTA's threads x 4 bytes). The tables of
// every format run I = 128 rows and 256 threads. ggml_mmq::tile_shared_bytes reads the kernel's own
// number for the test that holds this one to it.
enum class SramLayout { Q8_0, Q8_1, Q2_K, Q3_K, Q6_K };

inline constexpr int kTileThreads   = 256;
inline constexpr int kActivationRow = 144; // sizeof(block_q8_1_mmq)
inline constexpr int kTileK         = 32;  // MMQ_TILE_NE_K

// ggml_cuda_mmq_get_sram_stride: 32-bit words per weight row of the tile.
[[nodiscard]] constexpr int sram_stride(SramLayout layout) noexcept {
    switch (layout) {
    case SramLayout::Q8_0:
        return 2 * kTileK + 2 * kTileK / 8 + 4;
    case SramLayout::Q8_1:
        return 2 * kTileK + 2 * kTileK / 8 + 4; // QI8_1 = 8: the same as Q8_0
    case SramLayout::Q2_K:
        return 2 * kTileK + kTileK + 4;
    case SramLayout::Q3_K:
        return 2 * kTileK + kTileK / 2 + 4;
    case SramLayout::Q6_K:
        return 2 * kTileK + kTileK / 32 + kTileK / 8 + 7; // QI6_K = 32
    }
    return 0;
}

// The sram layout of a weight format's tile in the table of the MMA data layout
// (mmq-config-ampere.cuh); none for a format the matrix kernel does not run.
[[nodiscard]] constexpr std::optional<SramLayout> sram_layout_of(QType qtype) noexcept {
    switch (qtype) {
    case QType::GGML_Q2_K:
        return SramLayout::Q2_K;
    case QType::GGML_Q3_K:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
        return SramLayout::Q3_K;
    case QType::GGML_Q6_K:
        return SramLayout::Q6_K;
    case QType::GGML_Q4_1:
    case QType::GGML_Q5_1:
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
        return SramLayout::Q8_1;
    case QType::GGML_Q4_0:
    case QType::GGML_Q5_0:
    case QType::GGML_IQ4_NL:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ1_S:
    case QType::GGML_Q1_0:
    case QType::GGML_Q2_0:
        return SramLayout::Q8_0;
    default:
        return std::nullopt;
    }
}

[[nodiscard]] constexpr std::size_t tile_shared_bytes(SramLayout layout, int j) noexcept {
    const std::size_t ids  = std::size_t(j) * sizeof(int);
    const std::size_t x    = std::size_t(kTile) * sram_stride(layout) * 4;
    const std::size_t y    = std::size_t(j) * kActivationRow;
    const std::size_t unit = std::size_t(kTileThreads) * sizeof(int);
    return ids + x + (y + unit - 1) / unit * unit;
}

// The most shared memory a block may take on compute capability major.minor (cudaDeviceProp::
// sharedMemPerBlockOptin; the CUDA programming guide's table): 96 KiB on sm_70, 64 KiB on sm_75,
// 163 KiB on sm_80 and sm_87, 227 KiB from sm_90 on, 99 KiB on sm_86, sm_89 and sm_12x.
[[nodiscard]] constexpr std::size_t shared_per_block(int major, int minor) noexcept {
    return arch_registry::find(major, minor).smem_per_block_optin; // the archs table
}

// The widest tile of the widths both tables hold (128, 64, 32, 16) that the device's shared memory
// holds for a format: 128 where it is not computed (below sm_75 ggml's dp4a layout, whose tiles are
// smaller than the MMA layout's and all fit; a format the kernel does not run). Turing's 64 KiB:
// Q2_K's 128-column tile is 70 144 bytes, so it tops out at 64.
[[nodiscard]] constexpr int widest_tile(QType qtype, int major, int minor) noexcept {
    const auto layout = sram_layout_of(qtype);
    if (!layout || major * 10 + minor < 75) { return kTile; }
    for (const int j : {128, 64, 32}) {
        if (tile_shared_bytes(*layout, j) <= shared_per_block(major, minor)) { return j; }
    }
    return 16;
}

// The width the card's table takes for `columns` tokens of a format (work_tiles_format), among the
// widths up to `widest` (widest_tile: a format whose wider tile the device's shared memory cannot
// hold, Turing's 64 KiB and Q2_K's 128-column tile, runs narrower ones), for a product of the
// shape and on the card of `facts` (read only where the generation has a launch law).
[[nodiscard]] constexpr int pick(int columns, int major, int minor, bool format, int widest,
                                 const LaunchFacts& facts) noexcept {
    int best     = 0;
    double least = 1e300;
    for (const int j : tiles(major, minor, format)) {
        if (j > widest) { continue; }
        if (const double c = width_cost(columns, j, major, minor, format, facts); c < least) {
            least = c;
            best  = j;
        }
    }
    return best;
}

} // namespace ninferno::mmq_columns
