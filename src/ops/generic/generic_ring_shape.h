#pragma once

// The geometry of the int8 ring tile (generic_ring.cuh, Family::RingMma): the tile a call's width
// takes, its shared memory, and how a launch cuts the work over its CTAs. One copy for the kernel,
// the launch, the workspace and the price.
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
// stage, and whether a stage holds the activation's group sums (a format with mins).
struct RingCodec {
    int row_bytes = 0;
    bool mins     = false;

    friend constexpr bool operator==(const RingCodec&, const RingCodec&) = default;
};

// The tile of a call's width: token columns by weight rows. The CTA's warps are two halves, one a
// superblock of a pair, each warp 16 rows by every column.
struct RingTile {
    int columns = 8;
    int rows    = 32;

    [[nodiscard]] constexpr int threads() const noexcept { return 4 * rows; }

    friend constexpr bool operator==(const RingTile&, const RingTile&) = default;
};

// The shared bytes of one half's stage: its weight rows, and the activation it multiplies (the int8
// codes, an FP32 scale a 32 values, the BF16 group sums). Each lies on 128 bytes: the chunks'
// swizzle is an XOR of the address.
[[nodiscard]] constexpr int ring_weight_bytes(const RingCodec& codec, int rows) noexcept {
    return rows * codec.row_bytes;
}

[[nodiscard]] constexpr int ring_activation_bytes(const RingCodec& codec, int columns) noexcept {
    return (columns * (kRingStageK + 32 + (codec.mins ? 16 : 0)) + 127) / 128 * 128;
}

// A CTA's: two slots of both halves' stages, and one half's sums of the tile.
[[nodiscard]] constexpr int ring_shared_bytes(const RingCodec& codec,
                                              const RingTile& tile) noexcept {
    return 4 * (ring_weight_bytes(codec, tile.rows) + ring_activation_bytes(codec, tile.columns)) +
           4 * tile.rows * tile.columns;
}

// The tile of `tokens` tokens, kRingMaxColumns at most. From 24 columns one CTA fits an SM, and it
// takes 64 rows to keep the SM's units fed, where the codec's stages leave room for them.
[[nodiscard]] constexpr RingTile ring_tile(const RingCodec& codec, int tokens) noexcept {
    const int columns = (tokens + 7) / 8 * 8;
    const RingTile tall{columns, 64};
    if (columns > 16 && ring_shared_bytes(codec, tall) <= kRingBlockBytes) return tall;
    return {columns, 32};
}

// The work of a call is a row of units, a tile by a pair of superblocks of K, cut evenly over the
// CTAs: no last wave and no idle SM, whatever the matrix.
struct RingGrid {
    int tiles = 0;
    int pairs = 0; // units a tile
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
    RingGrid grid{.tiles = (rows + tile.rows - 1) / tile.rows, .pairs = (k / kRingStageK + 1) / 2};
    const int units = grid.tiles * grid.pairs;
    grid.ctas       = units < most ? units : most;
    return grid;
}

} // namespace ninferno::ops::detail::generic
