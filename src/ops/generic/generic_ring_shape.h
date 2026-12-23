#pragma once

// The geometry of the int8 ring tile (generic_ring.cuh, Family::RingMma): the tile a schedule gives
// a call's width, its shared memory, and how a launch cuts the work over its CTAs. One copy for the
// kernel, the launch, the workspace and the price.
//
// Plain C++ with no include of the engine's, so the lab harness of the kernel times the same law.

namespace ninferno::ops::detail::generic {

// K values of a weight superblock: what a stage of the ring holds of every row and token.
inline constexpr int kRingStageK = 256;
// The activation columns of the widest tile compiled: a wider call runs a pass of them at a time
// (ring_pass_tokens).
inline constexpr int kRingMaxColumns = 64;
// The widest tile that quantizes its activation itself (ring_direct): a 32-value block a thread and
// stage.
inline constexpr int kRingDirectColumns = 8;
// The widest K of a 16-bit activation: its int32 sums hold 256 superblocks (generic_ring.cuh
// ExactSums).
inline constexpr int kRingExactMostK = 65536;
// The shared memory every board with the tile's instructions gives a block.
inline constexpr int kRingBlockBytes = 99 * 1024;
// The architecture this tree compiles its kernels for; 0, a lab harness, compiles every one.
#ifdef NINFERNO_BUILD_ARCH
inline constexpr int kRingBuildArch = NINFERNO_BUILD_ARCH;
#else
inline constexpr int kRingBuildArch = 0;
#endif

// What a weight codec (generic_ring_codecs.cuh) keeps in shared memory: the bytes of a weight row a
// stage, the activation's group sums a stage (of a format with mins, 8 or 16) and its tables.
struct RingCodec {
    int row_bytes   = 0;
    int mins        = 0;
    int table_bytes = 0;

    friend constexpr bool operator==(const RingCodec&, const RingCodec&) = default;
};

// What a weight codec costs the warps: the values one scale covers, 32 or 16 (a group of 16 takes
// twice the products), and the instructions a warp runs on the codes of its half of a unit,
// whatever the columns (`decode`, counted in the kernels: tools/kernel_facts/ring_counts.py).
struct RingWork {
    int group  = 32;
    int decode = 0;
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

// The tokens one pass over the weight takes.
[[nodiscard]] constexpr int ring_pass_tokens(int schedule) noexcept {
    return kRingMaxColumns / ring_planes_of(schedule);
}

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

// What the warps of a tile of 16-bit activations tell one another of the tokens' scales (ExactSums
// take_units): 16 bytes a warp, or a four tokens where those are more.
[[nodiscard]] constexpr int ring_tops_bytes(const RingTile& tile) noexcept {
    if (tile.planes == 1) return 0;
    const int warps = tile.threads() / 32, fours = tile.columns / 8;
    return 16 * (warps > fours ? warps : fours);
}

// A CTA's shared memory: the codec's tables, two slots of a unit's weight and activation, one
// half's sums of the tile where the halves take a superblock each, and the scales' tops.
[[nodiscard]] constexpr int ring_shared_bytes(const RingCodec& codec,
                                              const RingTile& tile) noexcept {
    return codec.table_bytes +
           2 * tile.superblocks *
               (tile.rows * codec.row_bytes + ring_activation_bytes(codec, tile)) +
           (tile.superblocks - 1) * 4 * tile.rows * tile.columns + ring_tops_bytes(tile);
}

// The unit of a pair of superblocks. From 24 columns one CTA fits an SM, and it takes eight warps
// to keep the SM's units fed.
[[nodiscard]] constexpr RingTile ring_pair_tile(int columns, int planes) noexcept {
    return {columns, columns > 16 ? 64 : 32, 2, planes};
}

[[nodiscard]] constexpr bool ring_pair_fits(const RingCodec& codec, int columns,
                                            int planes) noexcept {
    return ring_shared_bytes(codec, ring_pair_tile(columns, planes)) <= kRingBlockBytes;
}

// Whether kRingSplit has kernels of its own at the width. Elsewhere it runs kRingA8's.
[[nodiscard]] constexpr bool ring_split_compiled(const RingCodec& codec, int columns) noexcept {
    return kRingBuildArch < 89 && columns > 16 && ring_pair_fits(codec, columns, 1);
}

// The weight rows of a unit of one superblock.
inline constexpr int kRingSplitRows = 128;

// The unit of one superblock with its rows split: 128 of them, or 64 where a block does not hold
// two stages of 128 of the codec's rows with their activation (Q8_0, 272 bytes a row, from 56
// columns).
[[nodiscard]] constexpr RingTile ring_split_tile(const RingCodec& codec, int columns,
                                                 int planes) noexcept {
    const RingTile whole{columns, kRingSplitRows, 1, planes};
    return ring_shared_bytes(codec, whole) <= kRingBlockBytes ? whole
                                                              : RingTile{columns, 64, 1, planes};
}

// The tile of a schedule at `columns` columns, a multiple of eight.
[[nodiscard]] constexpr RingTile ring_schedule_tile(const RingCodec& codec, int schedule,
                                                    int columns) noexcept {
    const int planes = ring_planes_of(schedule);
    const bool split = !ring_pair_fits(codec, columns, planes) ||
                       (schedule == kRingSplit && ring_split_compiled(codec, columns));
    return split ? ring_split_tile(codec, columns, planes) : ring_pair_tile(columns, planes);
}

// The int8 products a warp runs on its half of a unit for each eight columns.
[[nodiscard]] constexpr int ring_products(const RingWork& work) noexcept {
    return kRingStageK / work.group;
}

// The instructions of a warp on its half of a unit: the codec's, and for each eight columns the
// products with the sums they go to, FP32 of int8 activations and integers of 16-bit ones. Within
// 10 % of the count of every tile compiled for sm_86 and sm_89 (sm_120 runs a tenth fewer).
[[nodiscard]] constexpr int ring_warp_instructions(const RingWork& work,
                                                   const RingTile& tile) noexcept {
    const int products = ring_products(work);
    const int each     = tile.planes == 1 ? 48 + 9 * products : 42 + 19 * products / 4;
    return work.decode + tile.columns / 8 * each;
}

// What the tile's own quantization of its activation adds to them (ring_direct).
inline constexpr int kRingQuantizeInstructions = 255;

// Whether the tile can quantize its activation itself (generic_ring.cuh OwnBlock): it
// saves the launch before the tile, 1 to 2 us, and costs every CTA the quantization of what it
// multiplies, which the weight's read hides at one block a thread and not at two. Q4_K 17408x5120
// against the launch before the tile, 8 and 16 tokens: RTX 3060 +0 and +39 %, RTX 3090 -2 and +13,
// RTX 4070 -1 and 0, RTX 5090 -2 and +3; 3840x4096 -4 and +23, -11 and +1, -5 and -3, -13 and -3.
// Where a board's memory outruns the tile's instructions it does not (RingLaunch::direct).
// A 16-bit activation is a launch's always: the tile takes a token's unit from the scales of its
// whole K.
[[nodiscard]] constexpr bool ring_direct(const RingTile& tile) noexcept {
    return tile.planes == 1 && tile.columns <= kRingDirectColumns;
}

// The share of a unit's read the tile's instructions may take before its own quantization shows in
// the call. Medians of five matrices at eight tokens, the tile alone against the launch before it:
// RTX 3060 at 0.84 (IQ4_NL) 0 % and at 0.99 (IQ4_XS) +10 %, RTX 3090 at 0.79 -3 % and at 0.92
// +2 %; Q3_K, IQ3_S and IQ3_XXS, past 1 on both, +13 to +23 %.
inline constexpr double kRingDirectShare = 0.9;

// Whether the weight's read hides the tile's own quantization: the instructions of a unit's warps,
// one a clock on each of an SM's four partitions, against the clocks its weight takes at `bytes`,
// an SM's share of the board's memory a clock.
[[nodiscard]] constexpr bool ring_hides_quantizer(const RingCodec& codec, const RingWork& work,
                                                  const RingTile& tile, double bytes) noexcept {
    const double run = (ring_warp_instructions(work, tile) + kRingQuantizeInstructions) *
                       (tile.threads() / 32) / 4.0;
    const double read = tile.rows * tile.superblocks * codec.row_bytes / bytes;
    return run <= kRingDirectShare * read;
}

// The columns `tokens` tokens of a pass take: whole eights, and eight tokens at least.
[[nodiscard]] constexpr int ring_columns(int schedule, int tokens) noexcept {
    const int planes = ring_planes_of(schedule), columns = (tokens * planes + 7) / 8 * 8;
    return columns > 8 * planes ? columns : 8 * planes;
}

// The work of a call is a row of units, `steps` of them a tile's K, cut evenly over the CTAs: no
// last wave and no idle SM, whatever the matrix. The CTAs take the shares from the last to the
// first: the hardware places CTAs in the order of their index, so a CTA may wait only for one of a
// smaller index, and what it waits for is the share after its own (generic_ring.cuh ring_kernel).
struct RingGrid {
    int tiles = 0;
    int steps = 0;
    int ctas  = 0;
};

// The CTAs of a tile a board holds at once: an SM's shared memory with the 1 KiB the driver keeps a
// CTA, and its 16 warps of 128 registers.
[[nodiscard]] constexpr int ring_most_ctas(const RingCodec& codec, const RingTile& tile, int sms,
                                           int shared_per_sm) noexcept {
    const int by_memory    = shared_per_sm / (ring_shared_bytes(codec, tile) + 1024);
    const int by_registers = 16 * 32 / tile.threads();
    const int an_sm        = by_memory < by_registers ? by_memory : by_registers;
    return sms * (an_sm > 1 ? an_sm : 1);
}

// `rows`: the weight rows of the call (SwiGLU: gate and up). As many CTAs as the board holds.
[[nodiscard]] constexpr RingGrid ring_grid(const RingCodec& codec, const RingTile& tile, int rows,
                                           int k, int sms, int shared_per_sm) noexcept {
    const int most = ring_most_ctas(codec, tile, sms, shared_per_sm);
    RingGrid grid{.tiles = (rows + tile.rows - 1) / tile.rows,
                  .steps = (k / kRingStageK + tile.superblocks - 1) / tile.superblocks};
    const int units = grid.tiles * grid.steps;
    grid.ctas       = units < most ? units : most;
    return grid;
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
