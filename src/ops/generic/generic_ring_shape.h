#pragma once

// The shape of a ring launch (generic_ring.cuh, Family::RingMma): how many warps a CTA has, how
// many stages its shared-memory ring, and over how many CTAs a tile's K is split. One law for the
// launch, the description, the workspace and the price.
//
// Plain C++ with no include of the engine's, so the lab harness of the kernel times the same law.

namespace ninferno::ops::detail::generic {

// A stage of the ring holds one 256-value superblock of K of every weight row and token of the
// tile. Token columns come in eights (an int8 MMA's), kRingMaxColumns at most: a wider call runs
// that many tokens at a time.
inline constexpr int kRingStageK     = 256;
inline constexpr int kRingMaxColumns = 64;
// 16 warps: the kernel's launch bounds.
inline constexpr int kRingMaxWarps = 16;
inline constexpr int kRingMaxParts = 4;

struct RingShape {
    int warps  = 4; // a CTA, 16 weight rows each
    int stages = 2; // of the shared-memory ring
    int parts  = 1; // CTAs a tile's K is split over, the last of which adds the sums

    [[nodiscard]] constexpr int tile_rows() const noexcept { return 16 * warps; }

    [[nodiscard]] constexpr int threads() const noexcept { return 32 * warps; }

    [[nodiscard]] constexpr int tiles(int rows) const noexcept {
        return (rows + tile_rows() - 1) / tile_rows();
    }

    friend constexpr bool operator==(const RingShape&, const RingShape&) = default;
};

// The columns a call of `tokens` tokens pads to.
[[nodiscard]] constexpr int ring_columns(int tokens) noexcept { return (tokens + 7) / 8 * 8; }

// `rows`: the weight rows of the grid (ring_grid_rows: SwiGLU's gate and up rows together), `sms`
// and `shared_per_sm` the board's. Four warps and two stages were the best or within 2 % of it on
// nearly every served call of the RTX 3060, 4090 and 5090 (lab, 22.12). A matrix of fewer tiles
// than SMs is split along K until every SM has a CTA.
[[nodiscard]] constexpr RingShape ring_shape(int rows, int k, int /*tokens*/, int sms,
                                             int /*shared_per_sm*/) noexcept {
    RingShape shape;
    const int tiles  = shape.tiles(rows);
    const int stages = k / kRingStageK;
    while (shape.parts < kRingMaxParts && shape.parts < stages && tiles * shape.parts < sms) {
        ++shape.parts;
    }
    return shape;
}

} // namespace ninferno::ops::detail::generic
