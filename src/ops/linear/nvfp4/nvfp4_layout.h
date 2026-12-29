#pragma once
#include "ops/common/math.h"
#include "ops/linear/nvfp4/nvfp4_geometry.h"

namespace ninferno::ops::detail {
inline constexpr int kNvfp4ScaleTileGroups = 16;
inline constexpr int kNvfp4ScaleTileValues = 16 * kNvfp4ScaleTileGroups;
enum class Nvfp4ScaleLayout : std::uint8_t { RowMajor, Tiled128, Tiled256 };
template <Nvfp4ScaleLayout Layout>
inline constexpr int kNvfp4ScaleTileTokens = Layout == Nvfp4ScaleLayout::Tiled128   ? 128
                                             : Layout == Nvfp4ScaleLayout::Tiled256 ? 256
                                                                                    : 1;

inline constexpr int nvfp4_scale_tile_tokens(Nvfp4ScaleLayout layout) {
    return layout == Nvfp4ScaleLayout::Tiled128   ? 128
           : layout == Nvfp4ScaleLayout::Tiled256 ? 256
                                                  : 1;
}

inline constexpr int nvfp4_a4_padded_tokens(int tokens,
                                            Nvfp4ScaleLayout layout = Nvfp4ScaleLayout::Tiled256) {
    const int tile = nvfp4_scale_tile_tokens(layout);
    return ((tokens + tile - 1) / tile) * tile;
}

// The scale plane of T tokens of K values, in whole tiles whichever layout is then written.
inline constexpr std::size_t nvfp4_a4_scale_bytes(int tokens, int k) {
    return static_cast<std::size_t>(nvfp4_a4_padded_tokens(tokens)) *
           static_cast<std::size_t>(round_up(k, kNvfp4ScaleTileValues) / 16);
}
} // namespace ninferno::ops::detail
