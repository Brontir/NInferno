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
// The widest tile that quantizes its activation itself (ring_direct), in tokens: a 32-value block
// a thread and stage.
inline constexpr int kRingDirectTokens = 8;
// The shared memory every board with the tile's instructions gives a block.
inline constexpr int kRingBlockBytes = 99 * 1024;
// The architecture this tree compiles its kernels for; 0, a lab harness, compiles every one.
#ifdef NINFERNO_BUILD_ARCH
inline constexpr int kRingBuildArch = NINFERNO_BUILD_ARCH;
#else
inline constexpr int kRingBuildArch = 0;
#endif

// What a weight codec (generic_ring_codecs.cuh) keeps in shared memory: the bytes of a weight row a
// stage, whether a stage holds the activation's group sums (a format with mins), and its tables.
struct RingCodec {
    int row_bytes   = 0;
    bool mins       = false;
    int table_bytes = 0;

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
//   kRingExact  16-bit activations, for a call that computes in A16, on the tiles of kRingA8. A
//               value is 256 h + l times its block's scale, h and l of int8, so a token is two
//               columns of the same multiplication and its output is their sum.
inline constexpr int kRingA8 = 0, kRingSplit = 1, kRingExact = 2, kRingSchedules = 3;

[[nodiscard]] constexpr int ring_planes_of(int schedule) noexcept {
    return schedule == kRingExact ? 2 : 1;
}

// The tokens one pass over the weight takes.
[[nodiscard]] constexpr int ring_pass_tokens(int schedule) noexcept {
    return kRingMaxColumns / ring_planes_of(schedule);
}

// The activation a stage multiplies: the int8 codes, an FP32 scale a 32 values, the BF16 group
// sums. On 128 bytes: the chunks' swizzle is an XOR of the address.
[[nodiscard]] constexpr int ring_activation_bytes(const RingCodec& codec, int columns) noexcept {
    return (columns * (kRingStageK + 32 + (codec.mins ? 16 : 0)) + 127) / 128 * 128;
}

// A CTA's shared memory: the codec's tables, two slots of a unit's weight and activation, and one
// half's sums of the tile where the halves take a superblock each.
[[nodiscard]] constexpr int ring_shared_bytes(const RingCodec& codec,
                                              const RingTile& tile) noexcept {
    return codec.table_bytes +
           2 * tile.superblocks *
               (tile.rows * codec.row_bytes + ring_activation_bytes(codec, tile.columns)) +
           (tile.superblocks - 1) * 4 * tile.rows * tile.columns;
}

// The unit of a pair of superblocks. From 24 columns one CTA fits an SM, and it takes eight warps
// to keep the SM's units fed.
[[nodiscard]] constexpr RingTile ring_pair_tile(int columns, int planes) noexcept {
    return {columns, columns > 16 ? 64 : 32, 2, planes};
}

[[nodiscard]] constexpr bool ring_pair_fits(const RingCodec& codec, int columns) noexcept {
    return ring_shared_bytes(codec, ring_pair_tile(columns, 1)) <= kRingBlockBytes;
}

// Whether kRingSplit has kernels of its own at the width. Elsewhere it runs kRingA8's.
[[nodiscard]] constexpr bool ring_split_compiled(const RingCodec& codec, int columns) noexcept {
    return kRingBuildArch < 89 && columns > 16 && ring_pair_fits(codec, columns);
}

// The unit of one superblock with its rows split: 128 of them, or 64 where a block does not hold
// two stages of 128 of the codec's rows with their activation (Q8_0, 272 bytes a row, from 56
// columns).
[[nodiscard]] constexpr RingTile ring_split_tile(const RingCodec& codec, int columns,
                                                 int planes) noexcept {
    const RingTile whole{columns, 128, 1, planes};
    return ring_shared_bytes(codec, whole) <= kRingBlockBytes ? whole
                                                              : RingTile{columns, 64, 1, planes};
}

// The tile of a schedule at `columns` columns, a multiple of eight.
[[nodiscard]] constexpr RingTile ring_schedule_tile(const RingCodec& codec, int schedule,
                                                    int columns) noexcept {
    const bool split = !ring_pair_fits(codec, columns) ||
                       (schedule == kRingSplit && ring_split_compiled(codec, columns));
    return split ? ring_split_tile(codec, columns, ring_planes_of(schedule))
                 : ring_pair_tile(columns, ring_planes_of(schedule));
}

// Whether the tile has a form that quantizes its activation itself (generic_ring.cuh Direct): it
// saves the launch before the tile, 1 to 2 us, and costs every CTA the quantization of what it
// multiplies. The weight's read hides that where the SMs have cycles left: at two blocks a thread,
// 16 tokens, only on Ada, and with 16-bit activations not on Ampere, whose SMs get the most bytes a
// cycle. Q4_K 17408x5120, the tile's own against the launch before it, at 8 int8 / 8 16-bit / 16
// int8 tokens: RTX 3060 +0 / +10 / +39 %, RTX 3090 -2 / +3 / +13, RTX 4070 -1 / -1 / 0, RTX 5090
// -2 / -1 / +3; 3840x4096 -4 / 0 / +23, -11 / -11 / +1, -5 / -7 / -3, -13 / -13 / -3.
[[nodiscard]] constexpr bool ring_direct(const RingTile& tile) noexcept {
    return tile.columns <= kRingDirectTokens * tile.planes &&
           (tile.planes == 1 || kRingBuildArch == 0 || kRingBuildArch >= 89);
}

// The columns `tokens` tokens of a pass take: whole eights, and eight tokens at least.
[[nodiscard]] constexpr int ring_columns(int schedule, int tokens) noexcept {
    const int planes = ring_planes_of(schedule), columns = (tokens * planes + 7) / 8 * 8;
    return columns > 8 * planes ? columns : 8 * planes;
}

// The work of a call is a row of units, `steps` of them a tile's K, cut evenly over the CTAs: no
// last wave and no idle SM, whatever the matrix.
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

} // namespace ninferno::ops::detail::generic
