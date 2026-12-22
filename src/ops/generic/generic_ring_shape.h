#pragma once

// The geometry of the int8 ring tile (generic_ring.cuh, Family::RingMma): the tile a schedule gives
// a call's width, its shared memory, and how a launch cuts the work over its CTAs. One copy for the
// kernel, the launch, the workspace and the price.
//
// Plain C++ with no include of the engine's, so the lab harness of the kernel times the same law.

namespace ninferno::ops::detail::generic {

// K values of a weight superblock: what a stage of the ring holds of every row and token.
inline constexpr int kRingStageK = 256;
// The token columns of the widest tile compiled: a wider call runs that many tokens at a time.
inline constexpr int kRingMaxColumns = 40;
// The shared memory every board with the tile's instructions gives a block.
inline constexpr int kRingBlockBytes = 99 * 1024;

// What a weight codec (generic_ring_codecs.cuh) keeps in shared memory: the bytes of a weight row a
// stage, whether a stage holds the activation's group sums (a format with mins), and its tables.
struct RingCodec {
    int row_bytes   = 0;
    bool mins       = false;
    int table_bytes = 0;

    friend constexpr bool operator==(const RingCodec&, const RingCodec&) = default;
};

// What a CTA multiplies at a time, its unit of work: `rows` weight rows of `superblocks`
// superblocks of K by `columns` tokens. The CTA's warps are two halves of a unit. Of a pair of
// superblocks each half takes one: a row's 512 values leave DRAM together. Of one superblock each
// takes half the rows, and both multiply the one copy of its activation: a weight byte brings half
// the activation bytes with it.
struct RingTile {
    int columns     = 8;
    int rows        = 32;
    int superblocks = 2;

    // A warp multiplies 16 rows of a superblock.
    [[nodiscard]] constexpr int threads() const noexcept { return 2 * rows * superblocks; }

    friend constexpr bool operator==(const RingTile&, const RingTile&) = default;
};

// The schedules of the family: a pair of superblocks a unit, or one with its rows split.
inline constexpr int kRingPair = 0, kRingSplit = 1, kRingSchedules = 2;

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

// The tile of a schedule at a width (`columns` a multiple of eight, kRingMaxColumns at most). From
// 24 columns one CTA fits an SM, and it takes eight warps to keep the SM's units fed.
[[nodiscard]] constexpr RingTile ring_schedule_tile(int schedule, int columns) noexcept {
    return schedule == kRingPair ? RingTile{columns, columns > 16 ? 64 : 32, 2}
                                 : RingTile{columns, 128, 1};
}

// Whether the schedule has a kernel of its own at the width: a pair's stages must fit a block (a
// format of long rows leaves it past 32 columns), and split rows start at 24 columns, where a
// pair's activation is as many bytes as its weight.
[[nodiscard]] constexpr bool ring_compiled(const RingCodec& codec, int schedule,
                                           int columns) noexcept {
    return schedule == kRingPair
               ? ring_shared_bytes(codec, ring_schedule_tile(schedule, columns)) <= kRingBlockBytes
               : columns > 16;
}

// The tile `tokens` tokens run on, kRingMaxColumns at most: the schedule's, else the other's.
[[nodiscard]] constexpr RingTile ring_tile(const RingCodec& codec, int schedule,
                                           int tokens) noexcept {
    const int columns = (tokens + 7) / 8 * 8;
    return ring_schedule_tile(
        ring_compiled(codec, schedule, columns) ? schedule : kRingSchedules - 1 - schedule,
        columns);
}

// The work of a call is a row of units, `steps` of them a tile's K, cut evenly over the CTAs: no
// last wave and no idle SM, whatever the matrix.
struct RingGrid {
    int tiles = 0;
    int steps = 0;
    int ctas  = 0;
};

// `rows`: the weight rows of the call (SwiGLU: gate and up). As many CTAs as the board holds at
// once: an SM's shared memory with the 1 KiB the driver keeps a CTA, and its 16 warps of 128
// registers.
[[nodiscard]] constexpr RingGrid ring_grid(const RingCodec& codec, const RingTile& tile, int rows,
                                           int k, int sms, int shared_per_sm) noexcept {
    const int by_memory    = shared_per_sm / (ring_shared_bytes(codec, tile) + 1024);
    const int by_registers = 16 * 32 / tile.threads();
    const int an_sm        = by_memory < by_registers ? by_memory : by_registers;
    const int most         = sms * (an_sm > 1 ? an_sm : 1);
    RingGrid grid{.tiles = (rows + tile.rows - 1) / tile.rows,
                  .steps = (k / kRingStageK + tile.superblocks - 1) / tile.superblocks};
    const int units = grid.tiles * grid.steps;
    grid.ctas       = units < most ? units : most;
    return grid;
}

} // namespace ninferno::ops::detail::generic
