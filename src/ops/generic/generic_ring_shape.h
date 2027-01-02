#pragma once

// The geometry of the int8 ring tile (generic_ring.cuh, Family::RingMma): the tile a schedule gives
// a call's width, its shared memory, and how a launch cuts the work over its CTAs. One copy for the
// kernel, the launch, the workspace and the price.
//
// Plain C++ with no include of the engine's, so the lab harness of the kernel times the same law.

#include <cstddef>

namespace ninferno::ops::detail::generic {

// K values of a weight superblock: what a stage of the ring holds of every row and token.
inline constexpr int kRingStageK = 256;
// The activation columns of the widest tile compiled: a wider call runs a pass of them at a time
// (ring_pass_tokens).
inline constexpr int kRingMaxColumns = 64;
// And of the widest 16-bit tile, 48 tokens: a pass reads the weight once whatever its columns, and
// a call of 33 to 48 tokens took two.
inline constexpr int kRingMaxExactColumns = 96;
// The columns from which a 16-bit tile that quantizes its own activation waits with its loads
// where its codec asks for it, and the tiles whose loads are in flight together then
// (generic_ring.cuh multiply).
inline constexpr int kRingWaitColumns = 48;
inline constexpr int kRingWaitTiles   = 4;
// The widest int8 tile that quantizes its activation itself (ring_direct): a 32-value block a
// thread and stage.
inline constexpr int kRingDirectColumns = 8;
// The shared memory every board with the tile's instructions gives a block.
inline constexpr int kRingBlockBytes = 99 * 1024;
// The architecture this tree compiles its kernels for; 0, a lab harness, compiles every one. What
// depends on it below takes it as an argument: a price and a rule ask for the tile of the board
// they are about, whatever build asks (route_analyzer.cpp price_ring_pass, heuristic_ring).
#ifdef NINFERNO_BUILD_ARCH
inline constexpr int kRingBuildArch = NINFERNO_BUILD_ARCH;
#else
inline constexpr int kRingBuildArch = 0;
#endif

// What a weight codec costs the warps: the values one scale covers, 32 or 16 (a group of 16 takes
// twice the products), and the instructions a warp runs on the codes of its half of a unit,
// whatever the columns (`decode`, counted in the kernels: tools/kernel_facts/ring_counts.py).
struct RingWork {
    int group  = 32;
    int decode = 0;

    friend constexpr bool operator==(const RingWork&, const RingWork&) = default;
};

// What a weight codec (generic_ring_codecs.cuh) keeps in shared memory: the bytes of a weight row a
// stage, the activation's group sums a stage (of a format with mins, 8 or 16) and its tables. And
// its work, by which its 16-bit tiles are built (ring_direct).
struct RingCodec {
    int row_bytes   = 0;
    int mins        = 0;
    int table_bytes = 0;
    RingWork work   = {};

    friend constexpr bool operator==(const RingCodec&, const RingCodec&) = default;
};

// What a CTA multiplies at a time, its unit of work: `rows` weight rows of `superblocks`
// superblocks of K by `columns` int8 columns of the activation, `planes` of them a token. The CTA's
// warps are two halves of a unit. Of a pair of superblocks each half takes one: a row's 512 values
// leave DRAM together. Of one superblock each takes half the rows, and both multiply the one copy
// of its activation: a weight byte brings half the activation bytes with it.
struct RingTile {
    int columns     = 8;
    int rows        = 32;
    int superblocks = 2;
    int planes      = 1;

    // A warp multiplies 16 rows of a superblock.
    [[nodiscard]] constexpr int threads() const noexcept { return 2 * rows * superblocks; }

    friend constexpr bool operator==(const RingTile&, const RingTile&) = default;
};

// The schedules of the family.
//   kRingA8     int8 activations. A unit is a pair of superblocks while the pair's stages fit a
//               block, past that one superblock with its rows split.
//   kRingSplit  int8 activations and split rows at the widths where the pair fits too, from 24
//               columns, where a pair's activation is as many bytes as its weight. Its kernels are
//               compiled for Ampere, the one architecture a rule takes it on (heuristic_ring).
//   kRingExact  16-bit activations, for a call that computes in A16. A value is 256 h + l times its
//               superblock's scale, h and l of int8, so a token is two columns of the same
//               multiplication. The superblocks add up as integers: an output's bytes depend on
//               its row and token alone, not on the call's width, the tile or the board.
inline constexpr int kRingA8 = 0, kRingSplit = 1, kRingExact = 2, kRingSchedules = 3;

[[nodiscard]] constexpr int ring_planes_of(int schedule) noexcept {
    return schedule == kRingExact ? 2 : 1;
}

// The columns of a schedule's widest tile.
[[nodiscard]] constexpr int ring_max_columns(int schedule) noexcept {
    return schedule == kRingExact ? kRingMaxExactColumns : kRingMaxColumns;
}

// The tokens one pass over the weight takes at most.
[[nodiscard]] constexpr int ring_pass_tokens(int schedule) noexcept {
    return ring_max_columns(schedule) / ring_planes_of(schedule);
}

// The widest round a start makes: eight sequences of sixteen tokens.
inline constexpr int kRingRoundTokens = 128;

// Whether a rule gives a round's call of `tokens` tokens to the schedule whole: one pass, or at 16
// bits a wider call whose whole passes go in one launch and read the weight once
// (kRingBatchPasses). What is left of it is a launch more, and another read. At 64 tokens nothing
// is left. Past them every other kernel has a second tile of tokens too, so the launch more costs
// nothing against it (DECISIONS 493). Of 49 to 63 tokens the others take one, and there the tile
// pays on the boards whose memory brings an SM more than its warps take (ring_rich_boards),
// DECISIONS 462.
[[nodiscard]] constexpr bool ring_round_whole(int schedule, int tokens, bool rich) noexcept {
    const int whole = kRingMaxColumns / ring_planes_of(schedule);
    return tokens <= ring_pass_tokens(schedule) ||
           (ring_planes_of(schedule) == 2 && tokens <= kRingRoundTokens &&
            (rich || tokens >= 2 * whole));
}

static_assert(ring_round_whole(kRingExact, 48, false) && !ring_round_whole(kRingExact, 56, false) &&
              ring_round_whole(kRingExact, 56, true) && ring_round_whole(kRingExact, 64, false) &&
              ring_round_whole(kRingExact, 65, false) &&
              ring_round_whole(kRingExact, kRingRoundTokens, false) &&
              !ring_round_whole(kRingExact, kRingRoundTokens + 1, true) &&
              ring_round_whole(kRingA8, 64, false) && !ring_round_whole(kRingA8, 65, true));

// The tokens of a call's next pass, with `left` of them to go: all of them where one tile takes
// them, else those of the tile of kRingMaxColumns. A 16-bit tile past those columns saves a read
// of the weight and a launch, and the law asks nothing of the weight's size. One tile against two
// passes, 20 matrices of 0.5 to 59 M weights in seven formats at 36 to 48 tokens: an RTX 3090 is
// faster in all 560 cells (25 % in the mean), an RTX 4090 and an RTX 5070 Ti 13 and 14 % in the
// mean, slower in 69 and 104 cells: matrices that give a CTA fewer than three units, and on the
// latter Q6_K's tile of 72 columns. The mean of what the choice takes over the faster of the two:
// one tile always 0.0, 1.0 and 1.6 %; one tile from 1.5 units a CTA 5.4, 3.3 and 0.9 %; two
// passes always 34, 17 and 22 %.
[[nodiscard]] constexpr int ring_next_pass(int schedule, int left) noexcept {
    return left <= ring_pass_tokens(schedule) ? left : kRingMaxColumns / ring_planes_of(schedule);
}

// The tokens of the last pass of a call of `tokens`, whose passes before it are all those of
// kRingMaxColumns.
[[nodiscard]] constexpr int ring_last_pass(int schedule, int tokens) noexcept {
    const int limit = ring_pass_tokens(schedule);
    if (tokens <= limit) return tokens;
    // From 17 to 48 of 16 bits, from 1 to 64 of int8.
    const int each  = ring_next_pass(schedule, tokens);
    const int least = limit - each + 1;
    return least + (tokens - least) % each;
}

static_assert(ring_next_pass(kRingExact, 48) == 48 && ring_next_pass(kRingExact, 49) == 32 &&
              ring_last_pass(kRingExact, 70) == 38 && ring_last_pass(kRingExact, 64) == 32 &&
              ring_last_pass(kRingExact, 96) == 32 && ring_last_pass(kRingA8, 130) == 2 &&
              ring_next_pass(kRingA8, 65) == 64);

// The passes of a 16-bit call that go together at most: one launch quantizes them, each into planes
// of its own, and one multiplies them (ring_passes_together). A prompt has a pass every 32 tokens,
// and their launches were a quarter of its time (RTX 4090, 23 thousand tokens: the quantizer's 217
// ms beside 964 of the tiles in Qwen3.6 35B Q4_K_M, and of a tile's launch 5 us whatever its
// weight). Eight leave an eighth of them, and more ask for more workspace than that costs.
inline constexpr int kRingBatchPasses = 8;

// Those of the next launch, of a call with `tokens` to go: its whole passes, the last one among
// them where it is whole too, or the last one alone. As many as the board's L2 holds the planes of,
// `pass_bytes` a pass (ring_pass_bytes): the tile reads them back once the quantizer is done. One
// where the L2 is not known.
[[nodiscard]] constexpr int ring_batch_passes(int schedule, int tokens, std::size_t pass_bytes,
                                              std::size_t l2_bytes) noexcept {
    if (ring_planes_of(schedule) == 1 || tokens <= ring_pass_tokens(schedule)) return 1;
    const int each         = ring_next_pass(schedule, tokens);
    const int last         = ring_last_pass(schedule, tokens);
    const int whole        = (tokens - last) / each + (last == each);
    const std::size_t held = pass_bytes > 0 ? l2_bytes / pass_bytes : kRingBatchPasses;
    const int most         = held < kRingBatchPasses ? static_cast<int>(held) : kRingBatchPasses;
    return whole < most ? whole : most > 1 ? most : 1;
}

static_assert(
    ring_batch_passes(kRingExact, 48, 1, 8) == 1 && ring_batch_passes(kRingExact, 49, 1, 8) == 1 &&
    ring_batch_passes(kRingExact, 63, 1, 8) == 1 && ring_batch_passes(kRingExact, 64, 1, 8) == 2 &&
    ring_batch_passes(kRingExact, 65, 1, 8) == 1 && ring_batch_passes(kRingExact, 80, 1, 8) == 1 &&
    ring_batch_passes(kRingExact, 95, 1, 8) == 2 && ring_batch_passes(kRingExact, 96, 1, 8) == 3 &&
    ring_batch_passes(kRingExact, 97, 1, 8) == 2 && ring_batch_passes(kRingExact, 256, 1, 8) == 8 &&
    ring_batch_passes(kRingExact, 256, 1, 0) == 1 &&
    ring_batch_passes(kRingExact, 512, 1, 8) == 8 &&
    ring_batch_passes(kRingExact, 512, 1, 3) == 3 &&
    ring_batch_passes(kRingExact, 512, 2, 1) == 1 && ring_batch_passes(kRingA8, 512, 1, 8) == 1);

// The bytes of a column's scales and of its BF16 group sums a stage (generic_ring_quantize.cuh
// Activation): a sum is two BF16 in both schedules.
[[nodiscard]] constexpr int ring_scale_bytes(int planes) noexcept { return planes == 1 ? 32 : 2; }

[[nodiscard]] constexpr int ring_sum_bytes(const RingCodec& codec) noexcept {
    return 4 * codec.mins;
}

// The activation a stage multiplies: the int8 codes, their scales and group sums. On 128 bytes: the
// chunks' swizzle is an XOR of the address.
[[nodiscard]] constexpr int ring_activation_bytes(const RingCodec& codec,
                                                  const RingTile& tile) noexcept {
    const int column = kRingStageK + ring_scale_bytes(tile.planes) + ring_sum_bytes(codec);
    return (tile.columns * column + 127) / 128 * 128;
}

// What a 16-bit tile of at most `columns` columns is for a K of at most `k`: its unit (RingTile)
// and whether it may quantize its activation itself (ring_direct).
struct RingExactForm {
    int columns, k, rows, superblocks;
    bool direct;
};

inline constexpr int kRingAnyK = 1 << 30;

// By architecture, for its DRAM and its SMs, and the bytes are the same: the sums have no order
// (generic_ring.cuh ExactSums).
//   A pair of superblocks reads DRAM in longer runs, which all but Ampere's needs. Q4_K 17408x5120
//     at 12 tokens, us, a pair and split rows: RTX 4070 Ti 113.2 and 124.1, RTX 5070 Ti 66.2 and
//     67.5. Ampere's take pairs to 24 columns: after a launch twelve formats there are 1 to 25 %
//     faster on an RTX 3090 than split rows that quantize their own, and on an RTX 3060 4 to 19,
//     but IQ3_S (+4). Not where an SM holds one CTA of pairs and two of split rows (Q5_K, Q8_0):
//     Q5_K 12288x5120 took 18 % longer on an RTX 3060. With groups of 16 pairs win there too (Q6_K
//     -8). At 32 columns they are 7 to 54 % slower, groups of 16 aside (DECISIONS 452).
//   A tile that quantizes its activation itself saves the launch before it, 1 to 2 us, and costs
//     its CTAs the quantization of what they multiply (ring_direct), for which Ampere's have no
//     time from 9 tokens. 15360x3840 at 24, itself and after a launch: RTX 3090 71.3 and 59.2, RTX
//     4090 43.1 and 44.4, RTX 5090 25.6 and 26.5.
//   From 25 tokens on Ada 64 rows, whose first and last units take half as long, after a launch; at
//     a long K 128 rows. At 32, 64 rows and 128 with a quantization of their own: 8192x3840 RTX
//     4090 24.9 and 27.4, RTX 4070 Ti SUPER 37.6 and 40.3, RTX 4060 Ti 72.4 and 73.7;
//     5120x17408 71.3 and 71.0, 116.9 and 110.3, 241.2 and 229.1.
inline constexpr RingExactForm kRingExactAmpere[] = {
    {16, kRingAnyK, 32, 2, true},  {24, kRingAnyK, 32, 2, false},  {24, kRingAnyK, 64, 1, true},
    {32, kRingAnyK, 64, 1, false}, {64, kRingAnyK, 128, 1, false}, {96, kRingAnyK, 128, 1, false}};
inline constexpr RingExactForm kRingExactAda[]    = {
    {16, kRingAnyK, 32, 2, true}, {32, kRingAnyK, 64, 2, true},  {48, kRingAnyK, 128, 1, true},
    {64, 12288, 64, 1, false},    {64, kRingAnyK, 128, 1, true}, {96, kRingAnyK, 128, 1, false}};
inline constexpr RingExactForm kRingExactBlackwell[] = {{16, kRingAnyK, 32, 2, true},
                                                        {32, kRingAnyK, 64, 2, true},
                                                        {48, kRingAnyK, 128, 1, true},
                                                        {64, kRingAnyK, 64, 1, false},
                                                        {96, kRingAnyK, 128, 1, false}};

[[nodiscard]] constexpr const RingExactForm* ring_exact_forms(int arch) noexcept {
    return arch < 89 ? kRingExactAmpere : arch < 100 ? kRingExactAda : kRingExactBlackwell;
}

// The int8 products a warp runs on its half of a unit for each eight columns.
[[nodiscard]] constexpr int ring_products(const RingWork& work) noexcept {
    return kRingStageK / work.group;
}

// The instructions of a warp on its half of a unit: the codec's, and for each eight columns the
// products with the sums they go to, FP32 of int8 activations and integers of 16-bit ones. The
// loops compiled for sm_86, sm_89 and sm_120 have 11, 3 and 6 % fewer in the mean, a tile's own
// from a third fewer to a half more.
[[nodiscard]] constexpr int ring_warp_instructions(const RingWork& work,
                                                   const RingTile& tile) noexcept {
    const int products = ring_products(work);
    const int each     = tile.planes == 1 ? 48 + 9 * products : 42 + 19 * products / 4;
    return work.decode + tile.columns / 8 * each;
}

// What the tile's own quantization of eight columns adds to a warp's instructions (ring_direct).
inline constexpr int kRingQuantizeInstructions = 255;

// The share of a unit's read its warps' instructions, one a clock on each of an SM's four
// partitions, may take before the tile's own quantization shows in the call. Fitted to the int8
// tile (ring_hides_quantizer) and the same of a 16-bit one (ring_direct).
inline constexpr double kRingDirectShare = 0.9;

// The shared memory of an SM on the boards of an architecture the tile is compiled for, the
// architecture table's (generic_ring.cpp holds the two equal): what a kernel's CTAs share.
[[nodiscard]] constexpr int ring_sm_bytes(int arch) noexcept {
    return (arch == 80 || arch == 87 ? 164 : arch >= 90 && arch < 120 ? 228 : 100) * 1024;
}

// The bytes of weight a clock the DRAM brings an SM on the boards a 16-bit tile's form is chosen
// for (RingBoard::bytes_a_clock): RTX 3090 6.7 and 3060 7.2, RTX 4070 Ti SUPER 3.9, the most of its
// architecture's, RTX 5090 4.4 and 5070 Ti 5.2.
[[nodiscard]] constexpr double ring_form_bytes(int arch) noexcept {
    return arch < 89 ? 7.0 : arch < 100 ? 3.9 : 4.8;
}

// Whether the tile quantizes its activation itself (generic_ring.cuh OwnBlock): it saves the launch
// before the tile, 1 to 2 us, and costs every CTA the quantization of what it multiplies, which the
// weight's read hides at one block a thread and not at two. int8, Q4_K 17408x5120 against the
// launch before the tile, 8 and 16 tokens: RTX 3060 +0 and +39 %, RTX 3090 -2 and +13, RTX 4070 -1
// and 0, RTX 5090 -2 and +3; 3840x4096 -4 and +23, -11 and +1, -5 and -3, -13 and -3. Where a
// board's memory outruns the tile's instructions an int8 tile does not (RingLaunch::direct).
//
// A 16-bit tile is compiled to one of the two, where its form may quantize (RingExactForm) by the
// same share of its architecture's boards: each thread has a block more for every eight columns.
// The launch before it against the tile alone, the same rows, calls of 1 to 16 tokens of twelve
// formats on five boards (DECISIONS 452), by that share: to 0.9 -5 to +12 %, past it -34 to +7,
// and NVFP4's short calls of an RTX 3090 (9 us) +13.
// Eight columns on Blackwell always do: past 0.9 the launch costs them 2 to 21 %.
[[nodiscard]] constexpr bool ring_direct(const RingCodec& codec, const RingTile& tile,
                                         int arch = kRingBuildArch) noexcept {
    if (tile.planes == 1) return tile.columns <= kRingDirectColumns;
    for (const RingExactForm* form = ring_exact_forms(arch);; ++form) {
        const bool last = form->columns == kRingMaxExactColumns && form->k == kRingAnyK;
        if (form->columns >= tile.columns && form->rows == tile.rows) {
            if (!form->direct) return false;
            break;
        }
        if (last) return false; // ring_schedule_tile's own, of a codec whose rows are too long
    }
    if (arch >= 100 && tile.columns <= 8) return true;
    const double run =
        (ring_warp_instructions(codec.work, tile) + tile.columns / 8 * kRingQuantizeInstructions) *
        (tile.threads() / 32) / 4.0;
    const double read = tile.rows * tile.superblocks * codec.row_bytes / ring_form_bytes(arch);
    return run <= kRingDirectShare * read;
}

// The columns to which a 16-bit tile sets back the memory of its sums on Blackwell
// (ring_sets_back): those of 40 tokens, beside those of a long call's passes. In a round of 40 rows
// of Gemma 4 12B the quantizers of an RTX 5090 take 0.8 ms less so and the tiles 0.1 more, of 10.4.
// On an RTX 4090 and a 4070 Ti SUPER the tiles take what the quantizers save, 0.2 to 0.4 ms. Wider
// ones have no register left for it on sm_120a: four formats' (IQ1_M, IQ2_XS, IQ2_S, IQ3_S) kept up
// to 16 words of their loop in the frame.
inline constexpr int kRingSetsBackColumns = 80;

// Whether the tile sets back the memory it reads other CTAs' sums from (generic_ring.cuh, "Who
// quantizes"), which then nobody has to set before it: one that quantizes its activation itself
// (`direct`), and a 16-bit one to kRingMaxColumns, on Blackwell to kRingSetsBackColumns. The
// quantizer sets all of it, 7 MB a call for the tile of 80 columns of an RTX 5090, of which that
// tile reads 30 CTAs' of 170 for a matrix of 3,840 rows.
[[nodiscard]] constexpr bool ring_sets_back(const RingTile& tile, bool direct) noexcept {
    const int most = kRingBuildArch >= 120 ? kRingSetsBackColumns : kRingMaxColumns;
    return direct || (tile.planes == 2 && tile.columns <= most);
}

// The bytes of a pass's activation in the workspace, a launch before the tile's: its codes, scales
// and group sums (generic_ring_quantize.cuh Activation). None of a 16-bit tile that quantizes its
// own.
[[nodiscard]] constexpr std::size_t ring_pass_bytes(const RingCodec& codec, const RingTile& tile,
                                                    int k, int arch = kRingBuildArch) noexcept {
    if (tile.planes == 2 && ring_direct(codec, tile, arch)) return 0;
    return static_cast<std::size_t>(k / kRingStageK) * tile.columns *
           (kRingStageK + ring_scale_bytes(tile.planes) + ring_sum_bytes(codec));
}

// The slots of the activation: two, one filled while the products run on the other. A 16-bit tile
// that quantizes its own has one, and writes a unit's once the products of the last one are done:
// a barrier more a unit, and at 16 columns a CTA more an SM.
[[nodiscard]] constexpr int ring_slots(const RingCodec& codec, const RingTile& tile,
                                       int arch = kRingBuildArch) noexcept {
    return tile.planes == 2 && ring_direct(codec, tile, arch) ? 1 : 2;
}

// The largest scales of a 16-bit tile's tokens (generic_ring.cuh ExactSums): a word a token for
// each superblock of the unit, beside the slots for all of the CTA's units.
[[nodiscard]] constexpr int ring_most_bytes(const RingTile& tile) noexcept {
    return tile.planes == 2 ? tile.superblocks * 2 * tile.columns : 0;
}

// A CTA's shared memory: the codec's tables, two slots of a unit's weight and those of its
// activation, one half's sums of the tile where the halves take a superblock each, and a 16-bit
// tile's largest scales.
[[nodiscard]] constexpr int ring_shared_bytes(const RingCodec& codec, const RingTile& tile,
                                              int arch = kRingBuildArch) noexcept {
    return codec.table_bytes +
           tile.superblocks * (2 * tile.rows * codec.row_bytes +
                               ring_slots(codec, tile, arch) * ring_activation_bytes(codec, tile)) +
           (tile.superblocks - 1) * 4 * tile.rows * tile.columns + ring_most_bytes(tile);
}

// The int8 unit of a pair of superblocks. From 24 columns one CTA fits an SM, and it takes eight
// warps to keep the SM's units fed.
[[nodiscard]] constexpr RingTile ring_pair_tile(int columns) noexcept {
    return {columns, columns > 16 ? 64 : 32, 2, 1};
}

[[nodiscard]] constexpr bool ring_pair_fits(const RingCodec& codec, int columns) noexcept {
    return ring_shared_bytes(codec, ring_pair_tile(columns)) <= kRingBlockBytes;
}

// Whether kRingSplit has kernels of its own at the width. Elsewhere it runs kRingA8's.
[[nodiscard]] constexpr bool ring_split_compiled(const RingCodec& codec, int columns,
                                                 int arch = kRingBuildArch) noexcept {
    return arch < 89 && columns > 16 && ring_pair_fits(codec, columns);
}

// The weight rows of an int8 unit of one superblock.
inline constexpr int kRingSplitRows = 128;

// What split rows ask of an int8 call to take it from pairs of superblocks (ring_splits_rows): a
// superblock's row of so many bytes at most; the units of 128 rows by 256 values an SM has at
// least, times the eights of columns past 16; and to 32 columns one of the banks of the DRAM an SM
// has at least, the times its read a unit runs, and the instructions of the codec's decode. And of
// a warp with fewer than the last on its half of a unit an SM may run two CTAs (ring_running_ctas).
inline constexpr int kRingSplitMostRowBytes = 144;
inline constexpr int kRingSplitWork         = 8;
inline constexpr int kRingSplitBanks        = 6;
inline constexpr double kRingSplitRuns      = 2.0;
inline constexpr int kRingSplitDecode       = 800;
inline constexpr int kRingSplitLight        = 1140;

// The int8 unit of one superblock with its rows split: 128 of them, or 64 where a block does not
// hold two stages of 128 of the codec's rows with their activation (Q8_0, 272 bytes a row, from 56
// columns).
[[nodiscard]] constexpr RingTile ring_split_tile(const RingCodec& codec, int columns) noexcept {
    const RingTile whole{columns, kRingSplitRows, 1, 1};
    return ring_shared_bytes(codec, whole) <= kRingBlockBytes ? whole : RingTile{columns, 64, 1, 1};
}

// The tile of a schedule at `columns` columns, a multiple of eight, for a weight of `k` columns.
[[nodiscard]] constexpr RingTile ring_schedule_tile(const RingCodec& codec, int schedule,
                                                    int columns, int k,
                                                    int arch = kRingBuildArch) noexcept {
    if (schedule == kRingExact) {
        const RingExactForm* form = ring_exact_forms(arch);
        while (form->columns < columns || form->k < k) ++form;
        RingTile tile{columns, form->rows, form->superblocks, 2};
        // Ampere's pairs of 24 columns that leave no room for a second CTA (RingExactForm).
        if (arch < 89 && columns == 24 && codec.work.group == 32 &&
            2 * ring_shared_bytes(codec, tile, arch) > ring_sm_bytes(arch)) {
            tile = RingTile{columns, form[1].rows, form[1].superblocks, 2};
        }
        return ring_shared_bytes(codec, tile, arch) <= kRingBlockBytes
                   ? tile
                   : RingTile{columns, 64, 1, 2};
    }
    const bool split = !ring_pair_fits(codec, columns) ||
                       (schedule == kRingSplit && ring_split_compiled(codec, columns, arch));
    return split ? ring_split_tile(codec, columns) : ring_pair_tile(columns);
}

// The columns `tokens` tokens of a pass take: whole eights.
[[nodiscard]] constexpr int ring_columns(int schedule, int tokens) noexcept {
    return (tokens * ring_planes_of(schedule) + 7) / 8 * 8;
}

// What a launch takes of a board: its SMs, an SM's shared memory, the bytes of weight its DRAM
// brings an SM a clock, the board's DRAM rate over its SMs and its SM clock (RTX 4090 3.1, RTX 5090
// 4.4, RTX 5070 Ti 5.2, RTX 3090 6.7, RTX 3060 7.2), and the banks of its DRAM (ring_dram_banks);
// 0 where the board's facts do not say. And the architecture of the kernels it runs: a launch's
// are this build's.
struct RingBoard {
    int sms              = 0;
    int shared_per_sm    = 0;
    double bytes_a_clock = 0.0;
    int banks            = 0;
    int arch             = kRingBuildArch;
};

// The banks of a board's DRAM, each with one row of the memory open at a time: sixteen a channel,
// a channel each `channel_bits` of the bus (core/machine_facts.h dram_channel_bits: 8 of GDDR7, 16
// of GDDR6 and GDDR6X, by the memory the board's row names). Two chips on a channel (RTX 3090, RTX
// 4060 Ti 16 GB) are one chip of twice the rows to it. The sources and what they do not say:
// docs/maintainer/route-rules.md.
[[nodiscard]] constexpr int ring_dram_banks(int bus_bits, int channel_bits) noexcept {
    return bus_bits > 0 && channel_bits > 0 ? 16 * (bus_bits / channel_bits) : 0;
}

// The second argument was the pin rate in Gbit/s until the rows named their memory: a rate passed
// where the channel's width belongs would convert without a word, so it does not compile.
int ring_dram_banks(int bus_bits, double gbps) = delete;

static_assert(ring_dram_banks(384, 16) == 384 && ring_dram_banks(512, 8) == 1024 &&
              ring_dram_banks(192, 16) == 192 && ring_dram_banks(0, 16) == 0 &&
              ring_dram_banks(192, 0) == 0);

// The work of a call is a row of units, `steps` of them a tile's K, cut evenly over the CTAs: no
// last wave and no idle SM, whatever the matrix. The CTAs take the shares from the last to the
// first: the hardware places CTAs in the order of their index, so a CTA may wait only for one of a
// smaller index, and what it waits for is the share after its own (generic_ring.cuh ring_kernel).
struct RingGrid {
    int tiles = 0;
    int steps = 0;
    int ctas  = 0;
    // Whether every other unit of a tile brings the next one's weight too (ring_reads_ahead).
    bool ahead = false;
    // Where share i leaves how far it is, for who reads the weights ahead of the graph
    // (core/weight_walk.h WalkMarks): word i gets call << 16 | units begun. Null: nobody does.
    int* marks = nullptr;
    int call   = 0;
};

// The shares a tile's exact sums come from at most: their number has four bits of the sum
// (generic_ring.cuh ExactSums).
inline constexpr int kRingMostShares = 15;

// The CTAs of `bytes` of shared memory each an SM has room for: the driver gives a CTA its bytes in
// whole 256s and keeps 1 KiB more.
[[nodiscard]] constexpr int ring_room(int shared_per_sm, int bytes) noexcept {
    return shared_per_sm / ((bytes + 255) / 256 * 256 + 1024);
}

// The CTAs of a tile an SM holds: the ones its shared memory has room for, and its sixteen warps of
// 128 registers.
[[nodiscard]] constexpr int ring_held_ctas(const RingCodec& codec, const RingTile& tile,
                                           int shared_per_sm, int arch = kRingBuildArch) noexcept {
    const int by_memory = ring_room(shared_per_sm, ring_shared_bytes(codec, tile, arch));
    const int by_warps  = 16 * 32 / tile.threads();
    const int held      = by_memory < by_warps ? by_memory : by_warps;
    return held > 1 ? held : 1;
}

// Whether a CTA copies its activation past L1: int8 ones from Ada on where an SM has room for no
// other CTA, which would copy the same bytes. A round of 30 tokens, Gemma 4 12B Q4_K_M: RTX 4060 Ti
// -0.1 %, RTX 4070 Ti -0.4, RTX 5070 Ti -0.5, RTX 5090 -0.7; one of 12 to 24 on an RTX 3060 +0.6.
// A 16-bit tile of 64 columns has one warp for each partition of its SM and copies twice the bytes
// of its weight: past L1 the same round takes 3.1 % more on an RTX 5070 Ti, 0.1 on an RTX 4070 Ti.
// One wider than kRingMaxColumns is the only CTA of its SM on every board, and a stage of its
// activation is more than L1 has left beside the tile's shared memory: through L1 no CTA finds the
// bytes again, and they push out what the lane keeps in its frame. Q4_K at 36, 40 and 44 tokens,
// one tile against two passes, through L1 and past it: RTX 3090 -25, -20, -13 % and -35, -29,
// -28; RTX 4090 -19, -22, -18 and -21, -24, -24; RTX 5070 Ti -19, -19, -3 and -31, -29, -18.
[[nodiscard]] constexpr bool ring_past_l1(const RingCodec& codec, const RingTile& tile) noexcept {
    if (tile.planes == 2) return tile.columns > kRingMaxColumns;
    return kRingBuildArch >= 89 && ring_held_ctas(codec, tile, ring_sm_bytes(kRingBuildArch)) == 1;
}

// The instructions a tile's warps run a byte of its weight.
[[nodiscard]] constexpr double ring_instructions_a_byte(const RingCodec& codec,
                                                        const RingWork& work,
                                                        const RingTile& tile) noexcept {
    return static_cast<double>(ring_warp_instructions(work, tile)) * (tile.threads() / 32) /
           (tile.rows * tile.superblocks * codec.row_bytes);
}

// The CTAs a board runs at once to each bank of its DRAM. A CTA reads a piece of the weight at a
// time and a bank holds one row open: with more pieces than banks the rows are opened again and
// again, and the DRAM gives less of its rate (the register-MMA kernels on an RTX 4090, 384 banks,
// with the same warps and bytes in flight: 0.94 of the bus with 256 CTAs, 0.82 with 512, 0.45
// with 1024; an RTX 5070 Ti, 512 banks, hardly falls). The loss begins before the banks are out:
// the rounds below lose 0.5 to 2.5 % at 0.94 and 1.0 CTAs a bank and 0.0 to 0.5 % at 0.77 and 0.8.
inline constexpr double kRingBankShare = 0.8;
// The bytes a clock to which its DRAM bounds a board's SMs: they run eight warps of a tile heavy in
// instructions and twelve of a light one.
inline constexpr double kRingRichBytes = 6.0;
// The registers of an SM such a board leaves a kernel beside the tile, the weight walk's
// companion: 12 KB of them in each of the SM's four quarters. Three CTAs of four warps then have
// 136 registers a thread at most (tests/ops/linear/test_generic_linear.cpp holds the kernels to
// it).
inline constexpr int kRingCompanionRegisters = 4 * 3072;
// The shared memory of an SM that padded CTAs leave the same kernel (ring_padded_bytes): a word of
// its own, for which the driver takes 256 bytes and 1 KiB.
inline constexpr int kRingCompanionBytes = 2048;
// Whether the tiles tell the companion how far they are (RingGrid::marks): from the first
// architecture whose boards have one (core/weight_walk.cu weight_walk_rule). In an earlier build
// the marks took registers of a unit of 16 bits, and calls of 28 and 32 tokens 1.5 to 2.8 % longer
// (RTX 3090); the 8-bit tiles keep the code of theirs, without which calls of 3 to 8 tokens took
// 0.6 to 1 % longer there. On a later board such a build's graphs run without a companion.
inline constexpr int kRingMarksArch = 89;
inline constexpr bool kRingMarks    = kRingBuildArch >= kRingMarksArch;
// The instructions a byte from which a tile is heavy: its SM bounds it, not its DRAM.
inline constexpr double kRingHeavyInstructions = 0.3;

// The warps of a tile an SM runs at once by the tile's work. Where the DRAM brings the SM up to six
// bytes a clock, eight of a tile heavy in instructions (more than 0.3 a byte of weight: every
// format but the K-quants of four bits and more, Q4_0 and Q8_0) and twelve of a light one; past
// six bytes all sixteen, or of a wide 16-bit tile those that have the registers for it.
//
// Twelve. Sixteen warps are four CTAs of the eight-column 16-bit tile of Q4_K and of Q4_0, the one
// light tile an SM has room for four of. The fourth is worth nothing (the 16-bit rounds of one
// token below with four CTAs an SM for three: RTX 5090 +1.5 % Gemma's and -1.7 % Qwen's, RTX 5070
// Ti 0 and 0), and four of the tile's 120 registers (sm_120, three and four tokens) leave the
// kernel beside the tile a third of its registers (kRingCompanionRegisters).
//
// Eight. A warp the DRAM does not feed is not idle but in the way. RTX 4090, Q3_K 5120x17408 at
// eight tokens, four CTAs of the eight-column tile an SM for two (ncu): the warps' waits for the
// SM's queue of shared-memory operations (mio_throttle) are 185 000 clocks a scheduler for 3 000,
// the DRAM gives 64 % of its rate for 74 %, the call takes 61.7 us for 52.7. A call of a heavy
// eight-column tile, us, with two, three and four CTAs an SM at once (the lab harness of the
// kernel; 34816x5120 and 5120x17408 at eight tokens), by the bytes a clock:
//   3.1  RTX 4090         Q3_K      92.4      - 112.2    51.0     -  60.9
//                         IQ3_XXS   83.1      -  88.5    46.2     -  55.4
//                         IQ2_XXS   53.8      -  54.6    29.8     -  32.2
//   3.2  RTX 4070 Ti      Q3_K     190.1      - 210.0   102.8     - 119.2
//   3.3  RTX 4060 Ti      Q3_K     296.7      - 297.5   163.7     - 190.8
//   3.9  RTX 4070 Ti S    Q3_K     135.4      - 150.4    78.5     -  89.8
//   4.4  RTX 5090         Q3_K      53.8   53.3  54.2    27.6  28.3  27.9
//                         IQ3_XXS   47.6   48.4  48.8    24.2  25.2  27.2
//                         IQ1_S     31.6      -  41.8    19.1     -  24.7
//   5.2  RTX 5070 Ti      Q3_K     101.8  105.6 103.9    50.9  55.7  54.8
//                         IQ3_XXS   95.2   91.3  91.5    47.2  47.6  49.0
//   6.7  RTX 3090         Q3_K     109.6  113.7 116.6    61.2  64.5  66.4
//                         IQ3_XXS  112.4  106.3 104.7    59.3  56.6  59.3
//   7.2  RTX 3060         Q3_K     277.6  267.9 268.0   145.0 149.2 153.0
//                         IQ3_XXS  286.4  269.5 254.7   146.6 138.2 135.6
//                         IQ2_XXS  265.1      - 237.6   134.7     - 123.7
// On Ada the banks ask for two or three as well (ring_running_ctas); on Blackwell, with banks to
// spare, the tile alone does. IQ3_S, with room for three, is 2 to 4 % faster with two on the four
// boards to 5.2 bytes. Past six bytes every warp computes: the RTX 3060 wants all four, the RTX
// 3090 the format's.
//
// Past six bytes the 16-bit tiles run as many warps as leave a thread the registers its columns
// ask for: sixteen, of 128 each, to 16 columns and eight past them. With 128 a wider tile
// reads up to 13 values a unit back from its frame, which are not in L1 beside its stages: five of
// them made a SwiGLU call of Q2_K at 20 tokens 31 % longer (RTX 3090). The calls whose tile an SM
// has room for four of (24 columns) or two of (from 40), formats of one to four bits, 4096x3840
// that adds and that stores and 15360x3840 of SwiGLU, percent with fewer CTAs against as many:
//   columns     formats   RTX 3090, mean and worst   RTX 3060
//   24          9          -6.0   -0.2                 -3.5   +3.8
//   40          7         -18.8   -2.7                -11.9   +6.8
//   48          4         -20.1  -11.6                -14.2   -3.9
//   56          1         -23.6  -17.3                -12.7   -7.3
// And of 32 columns, 64 rows of one superblock, an SM has room for three in seven formats of one
// to three bits. Two are faster (DECISIONS 452), 17408x5120, 5120x17408 and 4096x4096, percent:
//   formats                     RTX 3090         RTX 3060
//   IQ1_S, IQ2_XXS              -1 to -12         +3 to -29
//   Q2_K, IQ3_XXS, Q3_K         -5 to -18         -1 to -33
[[nodiscard]] constexpr int ring_fed_warps(const RingCodec& codec, const RingWork& work,
                                           const RingTile& tile, double bytes_a_clock) noexcept {
    if (bytes_a_clock <= 0.0 || bytes_a_clock > kRingRichBytes) {
        return tile.planes == 1 || tile.columns <= 16 ? 16 : 8;
    }
    return ring_instructions_a_byte(codec, work, tile) > kRingHeavyInstructions ? 8 : 12;
}

// The clocks a unit's warps take of their SM: each of its four partitions issues an instruction a
// clock and an MMA every sixteen.
[[nodiscard]] constexpr double ring_unit_run_clocks(const RingWork& work,
                                                    const RingTile& tile) noexcept {
    return tile.threads() / 128.0 *
           (ring_warp_instructions(work, tile) + 2 * tile.columns * ring_products(work));
}

// The registers of a thread of the tile, the one place that says them: the kernel is compiled to
// them (ring_kernel), and the law above counts the CTAs of an SM by them. An SM's 65536 over the
// threads of the CTAs that its boards run there at once, in the driver's whole eights, and to 255.
//
// All of its share: ptxas gives a tile that asks for nothing 77 to 128 registers on sm_120 to 32
// columns, and orders the units' loop for those, with fifteen clocks of waiting behind an MMA for
// what it leaves there. With the share alone, the code unchanged, a unit issues in 15 % fewer
// clocks at 24 to 40 columns of int8 and 7 % fewer at 48 to 64, of 16 bits 11 and 7 % fewer. And no
// more: a CTA compiled to one register over it finds no place beside the others.
inline constexpr int kRingSmRegisters = 65536;

// Whether most boards of an architecture bring an SM more than kRingRichBytes a clock, as Ampere's
// and the ones of HBM do (test_generic_routes_host.cpp counts them in gpu_facts.json).
[[nodiscard]] constexpr bool ring_rich_boards(int arch) noexcept {
    return arch != 89 && arch < 120;
}

// Those beside `beside` registers of the SM that are another kernel's.
[[nodiscard]] constexpr int ring_registers_beside(const RingCodec& codec, const RingWork& work,
                                                  const RingTile& tile, int beside,
                                                  int arch = kRingBuildArch) noexcept {
    // One kernel serves all boards of its architecture, with the registers of the CTAs that most of
    // them run (ring_rich_boards). A board that brings an SM more than the rest (RTX 5050, the
    // laptops' RTX 4060 and 50 series) runs as many CTAs as the kernel leaves room for
    // (ring_resident_ctas).
    //   An int8 tile leaves it for twelve warps, a heavy one too: its loop is as fast in the 136
    // registers a thread of three CTAs as in the 208 of two, and such a board has work for the
    // third. The calls of 5 and 8 tokens of eleven heavy formats, a matrix that adds and SwiGLU,
    // against tiles without these registers, in the mean and at worst, and with room for two:
    //   RTX 5070 Ti                              -1.5 %  +0.6     -1.6 %  +1.9
    //     slowed to 10.1 bytes a clock           -1.2    +1.7     -0.7    +3.3
    //     to 6.5                                 -1.6    +1.1     -2.0    +2.5
    //   RTX 4070 Ti SUPER, six formats, to 7.3   -2.5    +1.1     -3.2    +4.5
    // What room for two loses there is SwiGLU's, the longest calls. RTX 4060 Ti, 4070 Ti, 4070 Ti
    // SUPER, 4090 and 5090 as they are: level.
    const bool rich    = ring_rich_boards(arch);
    const double bytes = rich ? 2 * kRingRichBytes : kRingRichBytes;
    const int warps    = tile.planes == 1 && !rich ? 12 : ring_fed_warps(codec, work, tile, bytes);
    const int held     = ring_held_ctas(codec, tile, ring_sm_bytes(arch), arch);
    const int fed      = warps * 32 / tile.threads();
    const int ctas     = fed < 1 ? 1 : fed < held ? fed : held;
    const int most     = (kRingSmRegisters - beside) / (tile.threads() * ctas) / 8 * 8;
    return most < 255 ? most : 255;
}

// Whether a tile's CTAs write the marks where the build has them, and leave the companion its
// registers: a mark nobody reads takes registers of its own (Q4_K's 16-bit tile of 96 columns,
// sm_86: with the marks 30 values a unit in the frame for 20, a call of 48 tokens 14 to 26 %
// longer). All int8 tiles do, and the 16-bit ones to 32 columns. A wider one does where a thread
// has its 255 beside the companion too, or, from sm_120 to 64 columns, where the companion has
// something to give: one whose warps take longer than one and a half times its weight's read, at
// six bytes a clock, waits for no weight, and with the companion's room its calls took up to 6 %
// longer (RTX 5070 Ti, IQ2_S at 28 tokens). On sm_89 that tile needs more than the 208 the
// companion leaves it. Where an SM runs twice the CTAs (ring_rich_boards) only the tiles of eight
// columns do: beside the companion a thread has 104 registers for 128, and in them 146 int8 kernels
// of sm_90 read eight values a unit back from their frame.
[[nodiscard]] constexpr bool ring_marks(const RingCodec& codec, const RingWork& work,
                                        const RingTile& tile, int arch = kRingBuildArch) noexcept {
    if (arch < kRingMarksArch) return false;
    if (ring_rich_boards(arch)) return tile.columns <= 8;
    if (tile.planes == 1 || tile.columns <= 32) return true;
    if (ring_registers_beside(codec, work, tile, kRingCompanionRegisters, arch) == 255) return true;
    const double read = tile.rows * tile.superblocks * codec.row_bytes / kRingRichBytes;
    return arch >= 120 && tile.columns <= kRingMaxColumns &&
           ring_unit_run_clocks(work, tile) < 1.5 * read;
}

// The registers of an SM that are the companion's beside the tile.
[[nodiscard]] constexpr int ring_companion_registers(const RingCodec& codec, const RingWork& work,
                                                     const RingTile& tile,
                                                     int arch = kRingBuildArch) noexcept {
    return ring_marks(codec, work, tile, arch) ? kRingCompanionRegisters : 0;
}

[[nodiscard]] constexpr int ring_registers(const RingCodec& codec, const RingWork& work,
                                           const RingTile& tile,
                                           int arch = kRingBuildArch) noexcept {
    return ring_registers_beside(codec, work, tile,
                                 ring_companion_registers(codec, work, tile, arch), arch);
}

// The CTAs of the tile whose registers an SM has, beside the companion's.
[[nodiscard]] constexpr int ring_resident_ctas(const RingCodec& codec, const RingWork& work,
                                               const RingTile& tile,
                                               int arch = kRingBuildArch) noexcept {
    return (kRingSmRegisters - ring_companion_registers(codec, work, tile, arch)) /
           (tile.threads() * ring_registers(codec, work, tile, arch));
}

// Those of them the units' loop leaves free (SpareRegisters, generic_ring.cuh): a tenth in the
// 16-bit tiles whose values fill a thread's registers, an eighth past 64 columns on sm_120. Which
// tiles those are goes by the compiler's code for an architecture: from 16 columns on Ampere, whose
// threads have 128 to 168 to 32 columns, past 64 on Ada, and from 40 on sm_120, whose loops keep
// more products on their way. There the calls of 28 and 32 tokens take 1.7 % more with none free
// (RTX 5090), and with a twentieth as long on an RTX 5090 and 1.6 % more on an RTX 5070 Ti.
// Past 64 columns there a codec of a short decode without mins (kRingShortDecode: Q4_G64, Q4_0,
// Q8_0) leaves a seventh. Calls of 40, 44 and 48 tokens against an eighth, in the mean, RTX 5070
// Ti: Q4_G64, which then reads nothing from its frame, -4.1, -0.6 and -1.3 %, Q4_0 -1.2, -0.4 and
// -1.6, Q8_0 0.0, -0.1 and -0.4. Q4_K, which has mins, takes 1.6 % longer with it at 44.
//
// The frame's reads and writes a unit in the loops of all tiles, by nvcc 13.4.92, before the
// registers were said, with them, and with a part of them free:
//   sm_86   782 kernels    525    219     8
//   sm_89   736            222     27     0
//   sm_120a 672           1129   1503    45
inline constexpr int kRingSpareColumns = kRingBuildArch < 89 ? 16 : kRingBuildArch < 120 ? 72 : 40;
inline constexpr int kRingShortDecode  = 450;

[[nodiscard]] constexpr int ring_spare_registers(const RingCodec& codec, const RingWork& work,
                                                 const RingTile& tile) noexcept {
    if (tile.planes == 1 || tile.columns < kRingSpareColumns) return 0;
    const bool wide = kRingBuildArch >= 120 && tile.columns > kRingMaxColumns;
    const int part  = !wide ? 10 : codec.mins == 0 && work.decode <= kRingShortDecode ? 7 : 8;
    return ring_registers(codec, work, tile) / part;
}

// The CTAs of the tile an SM runs at once: the ones it holds, by its shared memory and by the
// registers the kernel was given, no more than 0.8 of its share of the board's DRAM banks, and no
// more than its fed warps make.
//
// The rounds of Gemma 4 12B and of Qwen 3.8 27B (the Q4_K and Q6_K matrices of each, as often as
// the model has them, whole calls from DRAM) at 1 and 6 tokens, int8 and 16-bit: percent a round
// is over the better of two and three CTAs an SM, by 0.8 of the banks an SM (Q4_K, a light tile,
// has room for three, Q6_K for two):
//   0.8 banks an SM       with two       with three
//   2.4   RTX 4090        0              0.7 to 2.5
//   2.6   RTX 4070 Ti     0              0.5 to 1.7
//   3.0   RTX 4060 Ti     0              0.0 to 0.5
//   3.1   RTX 4070 Ti S   0.0 to 0.4     0.0 to 0.4
//   3.7   RTX 3090        0.0 to 1.7     0.0 to 1.7
//   4.8   RTX 5090        0.0 to 3.0     0.0 to 0.2
//   5.5   RTX 3060        0.0 to 3.8     0.0 to 0.3
//   5.9   RTX 5070 Ti     0.8 to 1.7     0
// (No matrix sets its K apart: 3840 to 17408 take the same side on a board. One CTA an SM costs 1
// to 8 % on the boards of Ada and Blackwell and 13 to 55 % on Ampere's.)
//
// What the count does not meet, by more than the 0.5 % of a round the other rows are within:
//   RTX 5090, the 16-bit tile of one token, with room for four: three are Gemma's best and lose
//     1.7 % of Qwen's round to four, which lose 1.5 % of Gemma's. No one count has both; the law
//     runs three (ring_fed_warps).
//   RTX 3090: Gemma's rounds are best with two (three +1.0 to +1.7 %) and Qwen's of 1 and 6
//     tokens with three (two +0.3 to +1.7 %); the 16-bit tile of 12 tokens, 24 columns, is best
//     with two in both (three +3.2 and +2.7 %). The law runs three, and past 16 columns two
//     (ring_fed_warps).
//
// Split rows (kRingSplit, on Ampere's boards of 100 KiB) run one, though an SM has room for two of
// the light formats: the eight warps of one issue on every clock of an SM's partitions, and a
// second CTA cuts a tile of 128 rows into twice the parts, whose sums go through memory. Two an SM
// against one, int8 calls of 24 to 48 columns, percent in the mean and at worst, by the units of
// 128 rows by 256 values an SM has (2026-12-24):
//                 to 4        4 to 16       16 to 97
//   RTX 3060    +4.3  +8    +13.9  +26     +2.7  +24    180 calls
//   RTX 3090                +10.2  +21    +12.1  +57     96
// All of an SM's registers for the one, 255 a thread, not 128, change its calls by 0.1 to 0.9 %.
//
// They run two where a call of `tiles` rows of tiles has a whole one for each, so that nothing is
// cut, the board has the banks for both (kRingSplitBanks), and a warp has few enough instructions a
// unit to leave its partition waiting (kRingSplitLight, by those at 24 columns). Two against one
// where each has a whole tile, percent in the mean, the RTX 3060's 28 SMs (113 calls of 64 to 272
// tiles, 24 to 48 columns) and the RTX 3090's 82, which have 4.7 banks each (14 calls of 224):
//   instructions    960      990    1096   1110     1170    1180    1206    1336    1376    1536
//                 IQ2_XXS   IQ1_S   Q2_K  IQ3_XXS  IQ4_XS   IQ3_S   Q3_K   IQ2_XS   IQ1_M   IQ2_S
//   RTX 3060       -3.6     -4.8    -6.4   -2.8     +5.5    -2.2   +12.7    +4.0    +2.0    +3.9
//   RTX 3090       -1.2                    +9.6                    +46.1            +4.3
[[nodiscard]] constexpr int ring_running_ctas(const RingCodec& codec, const RingWork& work,
                                              const RingTile& tile, const RingBoard& board,
                                              int tiles = 0) noexcept {
    int running = ring_held_ctas(codec, tile, board.shared_per_sm, board.arch);
    if (board.banks > 0 && board.sms > 0) {
        const int open = static_cast<int>(kRingBankShare * board.banks / board.sms);
        running        = open < running ? open : running;
    }
    const int fed = ring_fed_warps(codec, work, tile, board.bytes_a_clock) * 32 / tile.threads();
    running       = fed < running ? fed : running;
    const int resident = ring_resident_ctas(codec, work, tile, board.arch);
    running            = resident < running ? resident : running;
    if (board.arch == 86 && tile.planes == 1 && tile.rows == kRingSplitRows &&
        !(tiles >= 2 * board.sms && board.banks >= kRingSplitBanks * board.sms &&
          ring_warp_instructions(work, {24, kRingSplitRows, 1, 1}) < kRingSplitLight)) {
        running = 1;
    }
    return running > 1 ? running : 1;
}

// The clocks a unit's weight takes at an SM's share of the board's memory.
[[nodiscard]] constexpr double ring_unit_read_clocks(const RingCodec& codec, const RingTile& tile,
                                                     const RingBoard& board) noexcept {
    return tile.rows * tile.superblocks * codec.row_bytes / board.bytes_a_clock;
}

// Whether an int8 call of a board of GA10x goes with its rows split (kRingSplit), not in pairs of
// superblocks (kRingA8): 128 rows by 256 values a unit, not 64 by 512.
//
// Split rows copy half the activation into the tile's shared memory, and the copies grow with the
// columns past the 16 at which both read alike. A tile of 128 rows cut over several CTAs adds its
// sums up through memory: split rows want units enough for every SM, and the wider they are the
// fewer. Split rows against pairs, one CTA an SM, percent, the mean of Q2_K, Q3_K, IQ1_S, IQ1_M,
// IQ2_XXS, IQ2_XS and IQ3_XXS, by the units an SM:
//   columns   RTX 3060   2.3    4.6    9.1   18.3    RTX 3090   0.8    1.6    3.1    6.2
//   24                  +4.1   +2.7   -1.2   -2.4              +7.9   +7.3   +3.4   +1.8
//   32                  +2.3    0.0   -5.2   -7.4             +10.3   +7.5   +2.7   -2.4
//   40                  +0.2   -3.2   -9.8  -11.1             +10.2   +5.0   -3.7   -6.9
//   48                  -3.1   -7.4  -15.4  -16.4             +10.2   +1.6   -8.0  -11.7
// And they ask the DRAM for a row's bytes in pieces half as long, so that a tile holds twice the
// DRAM's rows open. At two units an SM and more, to the 144 bytes of a row of Q4_K they are 4 to 12
// % faster on either card, Q5_K's 176 are 8 % faster on the RTX 3060 and 7 slower on the 3090,
// Q6_K's 212 5 and 6 slower (2026-12-23). To 32 columns a call may wait for those pieces and not
// for its warps. It does on the RTX 3090, whose SMs have 4.7 banks of the DRAM each, and not on
// the RTX 3060 with 6.9. There, past 16 units an SM, by the clocks a unit runs over those its
// weight's read takes at the board's rate, and apart the codecs whose decode is long, which wait
// for it in pairs, percent, the mean and the range:
//   columns   below 1.5            1.5 to 2              2 and more           decode from 800
//   24        +7.3, +2 to +16      +10.2, -3 to +42      -4.3, -18 to +5      -6.8, -15 to +2
//   32        +6.1, -2 to +13      +2.3, -7 to +23       -12.6, -21 to -4     -14.8, -23 to -9
//             Q4_K, Q4_0, IQ4_NL   IQ3_XXS, Q3_K at 24   IQ1, IQ2, Q2_K, Q3_K IQ4_XS, IQ3_S
// Over 397 calls of the RTX 3060 and 602 of the RTX 3090 (matrices of 1 to 235 million weights at
// 17 to 48 tokens, thirteen formats, 2026-12-24) what is picked is 0.3 and 0.2 % slower than the
// faster of the two, at worst 11 and 13 %; pairs everywhere 8.7 and 5.9 %, split rows everywhere
// 0.6 and 3.3 %.
[[nodiscard]] constexpr bool ring_splits_rows(const RingCodec& codec, const RingWork& work,
                                              int rows, int k, int columns,
                                              const RingBoard& board) noexcept {
    if (codec.row_bytes > kRingSplitMostRowBytes) return false;
    const RingTile tile{columns, kRingSplitRows, 1, 1};
    const long long units =
        static_cast<long long>((rows + tile.rows - 1) / tile.rows) * (k / kRingStageK);
    if ((columns / 8 - 2) * units < static_cast<long long>(kRingSplitWork) * board.sms) {
        return false;
    }
    return columns > 32 || board.banks >= kRingSplitBanks * board.sms ||
           work.decode >= kRingSplitDecode ||
           ring_unit_run_clocks(work, tile) >=
               kRingSplitRuns * ring_unit_read_clocks(codec, tile, board);
}

// kRingDirectShare holds where an SM runs sixteen warps of the tile; where it runs fewer
// (ring_running_ctas), as many sixteenths of it: a warp waits for each instruction before its next,
// and fewer warps fill less of that. The summed time of 2 to 42 calls at six and eight tokens, the
// tile alone against the launch before it, by the instructions over the read, times sixteen over
// the warps:
//   0.26 to 0.91   -16 to +1 %, 34 pairs of a board and a format: Q8_0, Q4_K, Q5_K, Q6_K and IQ4_NL
//                  on Ada, Q4_K on every board. On Blackwell, where the launches overlap, level
//   0.94 to 1.06   -2 to +4 %: Q3_K and IQ3_S on the RTX 4090, 4070 Ti and 4060 Ti
//   1.09 to 1.62   -4 to +27 %, most above zero: Q3_K RTX 3060 +15, RTX 4070 Ti SUPER +4, RTX 5090
//                  +3, RTX 5070 Ti +7; IQ4_XS RTX 3060 +15, RTX 5090 +2, RTX 5070 Ti +6; IQ3_S RTX
//                  5090 -4; Q5_K and Q6_K on the RTX 3060 level
//   past 1.62      +8 to +29 %: IQ2_S, IQ2_XS, IQ1 on every board
//
// Whether the weight's read hides the tile's own quantization: the instructions of a unit's warps,
// one a clock on each of an SM's four partitions, against the clocks its weight takes at an SM's
// share of the board's memory. A board that does not say its facts lets the tile quantize.
[[nodiscard]] constexpr bool ring_hides_quantizer(const RingCodec& codec, const RingWork& work,
                                                  const RingTile& tile,
                                                  const RingBoard& board) noexcept {
    if (board.bytes_a_clock <= 0.0) return true;
    const int warps = tile.threads() / 32;
    const double run =
        (ring_warp_instructions(work, tile) + kRingQuantizeInstructions) * warps / 4.0;
    const double running = ring_running_ctas(codec, work, tile, board) * warps;
    return run <= kRingDirectShare * running / 16.0 * ring_unit_read_clocks(codec, tile, board);
}

// The bytes of a row DRAM serves at its rate when they are read at once: a shorter read opens the
// row of a bank for less. A round by the units of split rows of Q4_K, 144 bytes each, that are read
// at once (42 and 48 tokens): RTX 4090 two -5.7 %, RTX 4070 Ti two -3.2, four -1.5. Two of its
// pairs at once, 576 bytes, change nothing there, and four lose 2 %.
inline constexpr int kRingRowRead = 256;

// Whether a unit of an int8 tile reads less of a weight row than that, split rows of 4 to 6 bits
// and pairs of 3 and fewer, on Ada's boards: Ampere's bring an SM more than its warps multiply, and
// Blackwell's read a short run as fast (an RTX 5090's rounds of 36 to 48 tokens take 0.6 to 1.5 %
// more for two units at once, those of 18 and 24 tokens of 16 bits 2.5 %). A 16-bit tile keeps to
// its own unit: it has no registers to spare, and with the next one's weight a matrix of 15 to 34
// million values took 2 to 19 % longer on an RTX 4090 (a head, 250 million, 6 to 28 % less).
[[nodiscard]] constexpr bool ring_short_reads(const RingCodec& codec, const RingTile& tile,
                                              int arch = kRingBuildArch) noexcept {
    return arch >= 89 && arch < 100 && tile.planes == 1 &&
           tile.superblocks * codec.row_bytes < kRingRowRead;
}

// Whether every other unit of a tile brings the L2 the next one's weight with its own, so that two
// units' bytes of a row leave DRAM in one read (ring_kernel): their reads are short, and the call
// waits for them and not for its warps, each partition's one instruction a clock and its MMAs'
// sixteen.
[[nodiscard]] constexpr bool ring_reads_ahead(const RingCodec& codec, const RingWork& work,
                                              const RingTile& tile,
                                              const RingBoard& board) noexcept {
    if (!ring_short_reads(codec, tile, board.arch) || board.bytes_a_clock <= 0.0) return false;
    return ring_unit_run_clocks(work, tile) < ring_unit_read_clocks(codec, tile, board);
}

// The boards of the tables, each by its facts: Q3_K (630 instructions on a unit's codes, groups of
// 16 values), then Q4_K (450, groups of 32).
static_assert(ring_instructions_a_byte({112, 0, 0}, {16, 630}, {8, 32, 2, 1}) > 0.45);
static_assert(ring_instructions_a_byte({144, 8, 0}, {32, 450}, {8, 32, 2, 1}) < 0.25);
inline constexpr RingBoard kRingRtx4090{128, 102400, 3.12, 384, 89},
    kRingRtx4070TiS{66, 102400, 3.9, 256, 89}, kRingRtx5090{170, 102400, 4.38, 1024, 120},
    kRingRtx3090{82, 102400, 6.73, 384, 86}, kRingRtx3060{28, 102400, 7.24, 192, 86};
static_assert(ring_running_ctas({112, 0, 0}, {16, 630}, {8, 32, 2, 1}, kRingRtx4090) == 2);
static_assert(ring_running_ctas({112, 0, 0}, {16, 630}, {8, 32, 2, 1}, kRingRtx4070TiS) == 2);
static_assert(ring_running_ctas({112, 0, 0}, {16, 630}, {8, 32, 2, 1}, kRingRtx5090) == 2);
static_assert(ring_running_ctas({112, 0, 0}, {16, 630}, {8, 32, 2, 1}, kRingRtx3090) == 3);
static_assert(ring_running_ctas({112, 0, 0}, {16, 630}, {8, 32, 2, 1}, kRingRtx3060) == 4);
static_assert(ring_running_ctas({144, 8, 0}, {32, 450}, {8, 32, 2, 1}, kRingRtx4090) == 2);
static_assert(ring_running_ctas({144, 8, 0}, {32, 450}, {8, 32, 2, 1}, kRingRtx4070TiS) == 3);
static_assert(ring_running_ctas({144, 8, 0}, {32, 450}, {8, 32, 2, 1}, kRingRtx5090) == 3);
static_assert(ring_running_ctas({144, 8, 0}, {32, 450}, {8, 32, 2, 1}, kRingRtx3060) == 3);
// Split rows of Q4_K read ahead on an RTX 4090, its pairs, 288 bytes of a row, do not; on an RTX
// 4070 Ti SUPER IQ3_XXS's pairs, 200 bytes, to 24 columns.
static_assert(ring_reads_ahead({144, 8, 0}, {32, 450}, {48, 128, 1, 1},
                               {128, 102400, 3.12, 384, 89}));
static_assert(!ring_reads_ahead({144, 8, 0}, {32, 450}, {40, 64, 2, 1},
                                {128, 102400, 3.12, 384, 89}));
static_assert(ring_reads_ahead({100, 0, 1152}, {32, 750}, {24, 64, 2, 1},
                               {66, 102400, 3.9, 256, 89}));
static_assert(!ring_reads_ahead({100, 0, 1152}, {32, 750}, {32, 64, 2, 1},
                                {66, 102400, 3.9, 256, 89}));
static_assert(!ring_reads_ahead({144, 8, 0}, {32, 450}, {64, 64, 1, 2},
                                {128, 102400, 3.12, 384, 89}));
// The 16-bit tile of eight columns has room for four.
static_assert(ring_held_ctas({144, 8, 0}, {8, 32, 2, 2}, 102400) == 4);
static_assert(ring_running_ctas({144, 8, 0}, {32, 450}, {8, 32, 2, 2}, kRingRtx4090) == 2);
static_assert(ring_running_ctas({144, 8, 0}, {32, 450}, {8, 32, 2, 2}, kRingRtx5090) == 3);
static_assert(ring_running_ctas({144, 8, 0}, {32, 450}, {8, 32, 2, 2}, kRingRtx3090) == 3);
static_assert(ring_running_ctas({144, 8, 0}, {32, 450}, {8, 32, 2, 2}, kRingRtx3060) == 4);
// Q5_K has room for two; a heavy tile of eight warps runs alone on the RTX 5090; a board that does
// not say its facts runs what it holds, and one of Ada's that brings an SM 7.3 bytes a clock (RTX
// 4060 Laptop) no more than the kernel has registers for.
static_assert(ring_running_ctas({176, 8, 0}, {32, 530}, {8, 32, 2, 1}, kRingRtx3060) == 2);
static_assert(ring_running_ctas({112, 0, 0}, {16, 630}, {32, 128, 1, 1}, kRingRtx3090) == 1);
static_assert(ring_running_ctas({68, 0, 1536}, {32, 600}, {32, 128, 1, 1}, kRingRtx3060, 55) == 1 &&
              ring_running_ctas({68, 0, 1536}, {32, 600}, {32, 128, 1, 1}, kRingRtx3060, 56) == 2 &&
              ring_running_ctas({112, 0, 0}, {16, 630}, {32, 128, 1, 1}, kRingRtx3060, 56) == 1 &&
              ring_running_ctas({68, 0, 1536}, {32, 600}, {32, 128, 1, 1}, kRingRtx3090, 224) == 1);
static_assert(ring_running_ctas({112, 0, 0}, {16, 630}, {32, 128, 1, 1}, kRingRtx5090) == 1);
static_assert(ring_running_ctas({112, 0, 0}, {16, 630}, {8, 32, 2, 1},
                                {.sms = 3, .shared_per_sm = 102400, .arch = 86}) == 4);
static_assert(ring_running_ctas({112, 0, 0}, {16, 630}, {8, 32, 2, 1},
                                {24, 102400, 7.3, 128, 89}) == 3);

// The shared memory of a CTA that leaves an SM room for `each` of them and for no CTA more: the
// least such, in whole KiBs. Where the weight walk's companion is on an SM, the SM keeps one split
// of its memory through the round, and a CTA begins beside what is left of the launches before its
// own, wherever that lies. Of the most bytes, 48 KiB for two, the last CTA of such an SM found no
// room until another had ended: in a round of Qwen3.8-27B UD-Q4_K_S on an RTX 5090 some 20 of the
// 340 of each call behind a norm, 13.82 ms, and none with 33 KiB, 13.59.
[[nodiscard]] constexpr int ring_padded_bytes(int shared_per_sm, int each) noexcept {
    return shared_per_sm / (each + 1) / 1024 * 1024;
}

// The shared memory a CTA of a grid of `ctas` asks for: its tile's, or, where the SM has room for
// more CTAs than it is to have, so much that it has room for those alone (ring_padded_bytes). An SM
// is to have the CTAs it runs (ring_running_ctas), and of a grid of fewer than the board runs its
// even share: the grid over the SMs, rounded up. The SM's count is then the hardware's own,
// whatever else waits for a place. A grid of fewer CTAs than the SMs have room for
// is not spread evenly (RTX 5090, 170 SMs: Q3_K 5120x17408 at eight tokens, two CTAs an SM, 34.5
// us with room for four and 27.6 with room for two; Q4_K 1024x5120, 320 CTAs, with room for three
// and for two, int8 at one token 3.55 and 3.21 us, at six 3.70 and 3.46, 16-bit at six 3.38 and
// 3.29), and of a grid of more the last CTAs of each SM run alone (RTX 3090, the Q3_K call, three
// CTAs an SM with room for two, which 33109 bytes each make of its 100 KiB: 71.4 us, for 66.0
// with four and room for them).
[[nodiscard]] constexpr int ring_block_bytes(const RingCodec& codec, const RingWork& work,
                                             const RingTile& tile, const RingBoard& board,
                                             int ctas) noexcept {
    const int own   = ring_shared_bytes(codec, tile, board.arch);
    const int share = board.sms > 0 ? (ctas + board.sms - 1) / board.sms
                                    : ring_running_ctas(codec, work, tile, board);
    const int each  = share < 1 ? 1 : share;
    if (ring_room(board.shared_per_sm, own) <= each) return own;
    return ring_padded_bytes(board.shared_per_sm, each);
}

static_assert(ring_block_bytes({112, 0, 0}, {16, 630}, {8, 32, 2, 1}, kRingRtx4090, 256) ==
              33 * 1024);
// Four of the tile's own bytes, the most an SM has room for: nothing to pad.
static_assert(ring_block_bytes({112, 0, 0}, {16, 630}, {8, 32, 2, 1}, kRingRtx3060, 112) == 24576);
// A grid of 320 CTAs on the RTX 5090's 170 SMs, which run three of Q4_K's tile: room for two.
static_assert(ring_block_bytes({144, 8, 0}, {32, 450}, {8, 32, 2, 1}, kRingRtx5090, 320) ==
              33 * 1024);
static_assert(ring_block_bytes({144, 8, 0}, {32, 450}, {8, 32, 2, 1}, kRingRtx5090, 170) ==
              50 * 1024);
// An SM of 164 KiB (sm_80) has room for six CTAs of the tile: 54 KiB each for two, 32 for four.
static_assert(ring_block_bytes({112, 0, 0}, {16, 630}, {8, 32, 2, 1}, {108, 167936, 5.0, 0, 80},
                               216) == 54 * 1024);
static_assert(ring_block_bytes({112, 0, 0}, {16, 630}, {8, 32, 2, 1}, {108, 167936, 10.0, 0, 80},
                               432) == 32 * 1024);
static_assert(ring_room(167936, 32 * 1024) == 4 && ring_room(102400, 33 * 1024) == 2 &&
              ring_room(102400, 33109) == 2 && ring_room(102400, 32768) == 3 &&
              ring_room(102400, kRingBlockBytes) == 1);

// Padded CTAs leave the companion its bytes, one more finds no room, and it would with a KiB less
// each: the shared memory of an SM on Turing (64 KiB), Volta (96), Ampere to Blackwell (100) and
// sm_80 (164). The CTAs an SM has room for by a tile's own bytes are more than `each`, so the tile
// fits what they are padded to.
constexpr bool ring_padding_holds(int shared_per_sm) noexcept {
    for (int each = 1; each <= 4; ++each) {
        const int bytes = ring_padded_bytes(shared_per_sm, each);
        const int own   = shared_per_sm / (each + 1) - 1024; // the largest tile that is padded
        if (each * (bytes + 1024) + kRingCompanionBytes > shared_per_sm ||
            ring_room(shared_per_sm, bytes) != each || bytes < own / 256 * 256 ||
            ring_room(shared_per_sm, bytes - 1024) <= each) {
            return false;
        }
    }
    return true;
}

static_assert(ring_padding_holds(64 * 1024) && ring_padding_holds(96 * 1024) &&
              ring_padding_holds(100 * 1024) && ring_padding_holds(164 * 1024));

// The CTAs of a tile a board runs at once, of a call of `tiles` rows of tiles.
[[nodiscard]] constexpr int ring_most_ctas(const RingCodec& codec, const RingWork& work,
                                           const RingTile& tile, const RingBoard& board,
                                           int tiles = 0) noexcept {
    return board.sms * ring_running_ctas(codec, work, tile, board, tiles);
}

// What `ctas` CTAs of a grid make of a call.
struct RingLoad {
    int on_an_sm = 0; // the CTAs of the busiest SM
    int units    = 0; // the units of its CTAs, one more where a tenth of the CTAs or more have one
    int others   = 0; // the other CTAs a tile is cut over, the most of any tile
};

[[nodiscard]] constexpr RingLoad ring_load(const RingGrid& grid, int ctas, int sms) noexcept {
    const int on_an_sm = (ctas + sms - 1) / sms;
    // Shares of a whole number a tile end where the tiles do.
    const int others =
        ctas % grid.tiles == 0 ? ctas / grid.tiles - 1 : (ctas + grid.tiles - 1) / grid.tiles;
    return {on_an_sm, (grid.tiles * grid.steps * on_an_sm + ctas * 9 / 10) / ctas, others};
}

// The clocks the CTA an int8 tile begins in takes for the sums of one other CTA the tile is cut
// over: a trip to the L2 and FP32 a row and column. It asks for one CTA's at a time from 24 columns
// on, and below for as many as its registers hold (ring_kernel's kShares).
[[nodiscard]] constexpr double ring_part_clocks(const RingTile& tile) noexcept {
    const double part = 600.0 + tile.rows * tile.columns / 10.0;
    return tile.columns > 16 ? part : part * tile.columns / 64.0;
}

// The clocks of a unit's products of a warp alone on its partition of an SM: it waits for each of
// its codec's instructions before the next, and its columns' products, which do not wait for one
// another, go one a clock with the MMAs, sixteen clocks each. With every instruction counted
// twice, as it was, 304 calls of 786 thousand to 64 tokens took more CTAs than their SMs have work
// for (Q8_0 at 49 to 64 tokens; Q4_0, Q4_K and Q5_K of 1024 rows at 9 to 16). Those calls with
// these CTAs against those, percent, in the mean and at the worst (2026-12-24, two passes or more):
//   RTX 4090      Q8_0                  2 matrices   48 calls   -10.5    -5.2
//   RTX 5090      Q8_0                  9           224          -3.5    +3.4
//                 Q4_0, Q4_K, Q5_K      7           112          -0.3    +6.2, of 6 to 8 us
//   RTX 3090      Q8_0                  5           144          -1.4    +1.9
//   RTX 4070 Ti   Q8_0                  1            32          -1.0    +1.8
//   RTX 4060 Ti   Q8_0                  2            48          -0.9    -0.2
// 1.2 clocks an instruction of any kind made 9 of 44 such calls of the RTX 5090 slower, by up to
// 10 %.
[[nodiscard]] constexpr double ring_lone_clocks(const RingWork& work,
                                                const RingTile& tile) noexcept {
    return ring_warp_instructions(work, tile) + work.decode +
           2.0 * tile.columns * ring_products(work);
}

// The clocks of an int8 call over `ctas` CTAs but for its launches: the busiest SM's instructions,
// one a clock on each of its four partitions, with the MMAs, sixteen clocks each, or a warp's alone
// on its partition (ring_lone_clocks); the weight's read, which overlaps them but for the ends; and
// the sums of the CTAs a tile is cut over.
[[nodiscard]] constexpr double ring_call_clocks(const RingCodec& codec, const RingWork& work,
                                                const RingTile& tile, const RingGrid& grid,
                                                const RingBoard& board, int ctas) noexcept {
    const RingLoad load = ring_load(grid, ctas, board.sms);
    const double fed    = ring_unit_run_clocks(work, tile);
    const double alone  = ring_lone_clocks(work, tile) / load.on_an_sm;
    const double run    = load.units * (fed > alone ? fed : alone);
    const double read   = static_cast<double>(grid.tiles * grid.steps) * tile.rows *
                        tile.superblocks * codec.row_bytes / (board.bytes_a_clock * board.sms);
    return (run > read ? run + read / 2 : read + run / 2) + load.others * ring_part_clocks(tile);
}

// The most of the clocks of as many CTAs as run that a whole number a tile may take: equal shares
// start their reads one distance apart, and where that distance falls on few of the DRAM's channels
// they wait for one another (RTX 3090, Q4_K 5120x17408 at 32 tokens: 102.6 us with 80 CTAs, a tile
// each, 77.1 with 82).
inline constexpr double kRingCutSaves = 0.97;

// The CTAs of an int8 call: as many as the board runs, or a whole number a tile where that takes
// fewer clocks: the sums a small weight's tiles leave one another outlast what more CTAs save. Us
// with as many CTAs as the board runs and with this many: RTX 5090, 170 SMs, Q4_K 1024x5120 at 32
// tokens 7.2 and 6.8, at 48 14.4 and 10.6; RTX 4070 Ti, 60 SMs, 1024x4096 at 24 tokens 10.6
// and 9.5. Over 236 calls of the RTX 5090 (matrices of 4 to 89 million weights at 6 to 64 tokens,
// one to eight CTAs a tile) what is picked is 1.0 % slower than the fastest and as many as run 3.0
// %; over 171 of the RTX 4070 Ti 0.8 and 1.5 %; on the RTX 3060, 28 SMs, as many as run are the
// fastest.
[[nodiscard]] constexpr int ring_best_ctas(const RingCodec& codec, const RingWork& work,
                                           const RingTile& tile, const RingGrid& grid,
                                           const RingBoard& board) noexcept {
    int best     = grid.ctas;
    double least = kRingCutSaves * ring_call_clocks(codec, work, tile, grid, board, grid.ctas);
    for (int ctas = grid.tiles; ctas < grid.ctas; ctas += grid.tiles) {
        const double clocks = ring_call_clocks(codec, work, tile, grid, board, ctas);
        if (clocks < least) {
            best  = ctas;
            least = clocks;
        }
    }
    return best;
}

// `rows`: the weight rows of the call (SwiGLU: gate and up). As many CTAs as the board runs; of
// int8 activations, on a board whose facts say its rates, no more than pay (ring_best_ctas).
[[nodiscard]] constexpr RingGrid ring_grid(const RingCodec& codec, const RingWork& work,
                                           const RingTile& tile, int rows, int k,
                                           const RingBoard& board) noexcept {
    RingGrid grid{.tiles = (rows + tile.rows - 1) / tile.rows,
                  .steps = (k / kRingStageK + tile.superblocks - 1) / tile.superblocks};
    const int most = ring_most_ctas(codec, work, tile, board, grid.tiles);
    const int units =
        grid.tiles *
        (tile.planes == 2 && grid.steps > kRingMostShares ? kRingMostShares : grid.steps);
    grid.ctas = units < most ? units : most;
    if (tile.planes == 1 && board.bytes_a_clock > 0.0) {
        grid.ctas = ring_best_ctas(codec, work, tile, grid, board);
    }
    grid.ahead = ring_reads_ahead(codec, work, tile, board);
    return grid;
}

// The passes of a 16-bit call that one launch of the tile multiplies, and its CTAs: a share of the
// weight has one for each pass (generic_ring.cuh PassArgs).
struct RingTogether {
    int passes = 1, ctas = 0;
};

// The units a CTA has time for while it starts, reads its first one and ends: what a launch takes
// whatever its weight. By the calls of a launch a pass over their weights (Q4_K, 18 to 54 MiB,
// 1,024 tokens): 4 units on an RTX 4070 Ti, 5 on an RTX 4090, 10 on an RTX 3090.
inline constexpr int kRingLaunchUnits = 6;

// Those of up to `most_passes` passes for the grid of one (`one`) on a board that runs `most_ctas`:
// the fewest units a pass, those of the largest share and a launch's, over the passes. More of them
// are fewer launches, but the SMs that are left when each share has its CTAs have no work: of an
// RTX 4070 Ti's 60, eight passes leave four and six none.
[[nodiscard]] constexpr RingTogether ring_passes_together(const RingGrid& one, int most_ctas,
                                                          int most_passes) noexcept {
    const int units = one.tiles * one.steps;
    // As in ring_grid: a tile's sums come from kRingMostShares shares at most.
    const int cuts = one.tiles * (one.steps < kRingMostShares ? one.steps : kRingMostShares);
    RingTogether best{1, one.ctas};
    double least = 0.0;
    for (int passes = most_passes; passes > 1; --passes) {
        const int room   = most_ctas / passes;
        const int shares = room < cuts ? room : cuts;
        if (shares < 1) continue;
        const double cost =
            static_cast<double>((units + shares - 1) / shares + kRingLaunchUnits) / passes;
        if (best.passes == 1 || cost < least) {
            best  = {passes, passes * shares};
            least = cost;
        }
    }
    return best;
}

static_assert([] {
    const auto is = [](RingTogether t, int passes, int ctas) {
        return t.passes == passes && t.ctas == ctas;
    };
    // A gate and up of 24576 x 4096 in tiles of 64 rows, on the 128 SMs of an RTX 4090 and the 60
    // of an RTX 4070 Ti; in tiles of 128 on the 82 of an RTX 3090. A matrix of two tiles.
    const RingGrid ada{384, 16, 60}, ampere{192, 16, 82}, two_tiles{2, 16, 30};
    return is(ring_passes_together(ada, 128, 8), 8, 128) &&
           is(ring_passes_together(ada, 60, 8), 6, 60) &&
           is(ring_passes_together(ampere, 82, 8), 8, 80) &&
           is(ring_passes_together(two_tiles, 128, 8), 8, 128) &&
           is(ring_passes_together(ada, 128, 1), 1, 60);
}());

// Whether a 16-bit call has `quarters` quarters of a unit or more for each CTA the board's SMs have
// memory and DRAM for, by the mean: a CTA reads a unit while it multiplies the one before, so its
// first unit's read and its last one's product stand alone, and of a share of one unit that is all
// there is. Past kRingRichBytes an SM runs fewer CTAs of a wide tile (ring_fed_warps), for their
// registers and not for want of work: they are not what counts here.
[[nodiscard]] constexpr bool ring_shares_of(const RingCodec& codec, const RingWork& work,
                                            const RingTile& tile, int rows, int k,
                                            const RingBoard& board, int quarters) noexcept {
    const RingGrid grid = ring_grid(codec, work, tile, rows, k, board);
    int ctas            = grid.ctas;
    if (board.bytes_a_clock > kRingRichBytes) {
        const int held = ring_held_ctas(codec, tile, board.shared_per_sm, board.arch);
        const int open = static_cast<int>(kRingBankShare * board.banks / board.sms);
        const int most = board.sms * (open < held ? open : held);
        const int units =
            grid.tiles * (grid.steps < kRingMostShares ? grid.steps : kRingMostShares);
        ctas = units < most ? units : most;
    }
    return 4 * grid.tiles * grid.steps >= quarters * ctas;
}

// The quarters of a unit a share has at least where the 16-bit tile takes a verify whole
// (ring_verify_pays).
inline constexpr int kRingVerifyQuarters = 7;

// The units of 128 rows by 256 values an SM of Ampere's boards and of HBM's (ring_rich_boards) has
// at least where the 16-bit tile takes a verify whole (ring_verify_pays): `once` over the tokens,
// counted in whole tiles of eight as a matrix kernel takes them and to `most` of them, and `more`
// whatever the tokens, for what the call has that a matrix kernel's does not, a launch and its
// CTAs' first and last units, over what a unit's columns save, which grows with the tokens. `end`
// units of a row of tiles go to the sums and the answers it ends with. The second row is for a
// codec of a table: the matrix kernel reads it through the caches, the tile keeps it beside its
// weight. The third is for one of a byte a value and more: a matrix kernel has nothing to decode
// there, and to few tokens both only wait for the weight. `idle` of a row of tiles an SM counts for
// the tile there besides: a matrix kernel takes a row's K whole, and of few rows it leaves SMs
// without work. `rest` is for the second launch of a call past one pass whose last pass is not a
// whole one (ring_round_whole): its CTAs have a first and a last unit too. Of 49 to 63 tokens and
// past 64, where the other kernels have a second tile of tokens as well.
struct RingVerifyUnits {
    double once, more, end, idle;
    int most;
    double rest[2];
};

inline constexpr RingVerifyUnits kRingVerifyUnits[] = {{22.0, 1.5, 1.5, 0.0, 24, {1.5, 1.5}},
                                                       {32.0, 0.0, 1.5, 0.0, 24, {1.5, 1.5}},
                                                       {100.0, 0.0, 1.0, 0.125, 48, {11.0, 0.0}}};

[[nodiscard]] constexpr const RingVerifyUnits& ring_verify_units(const RingCodec& codec) noexcept {
    return kRingVerifyUnits[codec.table_bytes > 0 ? 1 : codec.row_bytes > kRingStageK ? 2 : 0];
}

// The weight-tokens of a verify (rows x K x tokens) an SM has at least where an int8 tile takes it
// whole (ring_verify_pays).
inline constexpr long long kRingVerifyWork = 700000;

// Whether the tile leads the routes a ranking has for a round's call of `tokens` tokens.
// Its launch, its quantizer and its CTAs' first and last units are work a matrix kernel does not
// have, repaid by what its units do faster; on a small weight they are not, at any width. Each
// kind against the ranking's first other route on single matrices, as the mean over the cells of
// what the choice takes over the faster of the two, at 9 tokens and more (to 8 a duel decides,
// kRingContestedTokens, but for the formats that ask this at every width: ring_verify_by_work):
// - 16-bit activations on Ampere and the boards of HBM (ring_rich_boards): where the board's SMs
//   have kRingVerifyUnits units each. The CTAs an SM runs there go by the registers a tile's
//   columns ask for (ring_fed_warps), and say nothing of the work. Matrices of 0.8 to 4.6 units an
//   SM, fourteen formats, 722 and 758 calls, percent (2026-12-24):
//   tokens            the tile everywhere     by a CTA's quarters     by the units
//                     RTX 3060   RTX 3090     3060    3090            3060    3090
//   6 and 8             27.3       28.8        9.2     3.6             0.1     0.1
//   9 to 16              9.5       11.0        3.0     1.7             1.0     1.1
//   18 to 48            11.8        9.9        5.2     5.5             0.5     0.6
//   the worst call      71         81         52      45              22      21
//   With the tokens as they are, neither in tiles of eight nor to a bound, the best numbers leave
//   1.1 and 0.9 where these leave 0.6 and 0.6: from 9 to 16 tokens neither kernel's time moves.
//   Six matrices near the border and out of the fit, seven formats, 216 calls a board: 2.2 and
//   1.0, by the quarters 11.8 and 9.8. Q8_0, matrices of 0.6 to 31 units an SM, 960 calls: by its
//   own row 0.7 and 1.1, by the first 2.4 and 3.4. IQ4_NL, 180 calls timed after the fit: 3.4 and
//   2.0, of which the ranking has a half (at 9 to 16 tokens another schedule of the register MMA is
//   up to 17 % faster than its pick).
//   A second launch. Past 64 tokens, RTX 3090, seven formats, calls of 72 tokens, 32 and 40: with
//   2.8 units an SM the tile takes -6 to +32 % of the time but for Q8_0 (-40), with 3.3 -11 to +27,
//   with 4.2 -2 to -19, with 5.7 -20 to +10. Calls of 96, which have no rest, -13 to -59 % from 2.8
//   units on (DECISIONS 493). At 56 tokens, 32 and 24, percent over the faster of the two with a
//   launch counted and with both, RTX 3060 and RTX 3090: six formats on five shapes of 2.4 to 6.2
//   units each 6.4 and 5.7, 3.1 and 1.3; Q8_0, 33 and 22 stored races, 9.7 and 6.4, 0.4 and 1.1.
// - 16-bit activations on Ada and Blackwell, whose tiles leave the weight walk its marks
//   (ring_marks): where the CTAs of the call's first pass have kRingVerifyQuarters quarters of a
//   unit each. Seven formats, 20 matrices of 0.5 to 59 M weights, 980 cells a board: the tile
//   everywhere 20.2 (RTX 4090) and 5.5 % (RTX 5070 Ti), by the shares 2.3 and 1.3 %. The shares
//   between 1.56 and 1.83 units are not on the boards timed; below them the matrix kernel leads by
//   30 to 200 % at 36 and 48 tokens.
// - int8, where the board's SMs have kRingVerifyWork weight-tokens each (four formats, the same
//   matrices, 640 cells a board: RTX 3090, RTX 4090, RTX 5070 Ti): the tile everywhere 8.3, 13.0
//   and 2.8 %, by the work 1.2, 1.9 and 1.5 %. Its CTAs are counted for the work already
//   (ring_best_ctas), so their shares say nothing: two units each leave 2.7, 4.6 and 4.4 %. The
//   matrix kernel's time grows with the tokens where the tile's hardly does (RTX 5070 Ti, Q4_K
//   1024x2048 at 12 and 32 tokens: 4.0 and 7.6 us against the tile's 4.3 and 5.4), and with fewer
//   SMs sooner.
[[nodiscard]] constexpr bool ring_verify_pays(const RingCodec& codec, const RingWork& work,
                                              int schedule, int rows, int k, int tokens,
                                              const RingBoard& board) noexcept {
    if (ring_planes_of(schedule) == 1) {
        return static_cast<long long>(rows) * k * tokens >= kRingVerifyWork * board.sms;
    }
    if (ring_rich_boards(board.arch)) {
        const RingVerifyUnits& law = ring_verify_units(codec);
        const int whole            = (tokens + 7) / 8 * 8;
        const bool rest            = tokens > ring_pass_tokens(schedule) &&
                          ring_last_pass(schedule, tokens) != ring_next_pass(schedule, tokens);
        return ((rows + 127) / 128 + law.idle * board.sms) * (k / 256.0 - law.end) >=
               board.sms * (law.once / (whole < law.most ? whole : law.most) + law.more +
                            (rest ? law.rest[tokens > kRingMaxColumns] : 0.0));
    }
    return ring_shares_of(
        codec, work,
        ring_schedule_tile(codec, schedule,
                           ring_columns(schedule, ring_next_pass(schedule, tokens)), k, board.arch),
        rows, k, board, kRingVerifyQuarters);
}

// The launch that quantizes `tokens` tokens before the tile and sets the `parts` words-of-four its
// CTAs leave one another missing (generic_ring_quantize.cuh): a thread a block of 32 values, and
// enough of them that none sets more than four parts. Two warps a CTA: the blocks spread over many
// SMs, and the tile waits less for them (RTX 5090, Q4_K 3840x4096 at eight tokens of 16 bits: the
// launch alone 1.73 us at 256 threads a CTA and 1.15 at 64, the call 9.77 and 9.27).
inline constexpr int kRingQuantizeThreads = 64;

[[nodiscard]] constexpr int ring_quantizer_ctas(int k, int tokens, int parts) noexcept {
    const int blocks = k / 32 * tokens, threads = blocks > parts / 4 ? blocks : (parts + 3) / 4;
    return (threads + kRingQuantizeThreads - 1) / kRingQuantizeThreads;
}

} // namespace ninferno::ops::detail::generic
