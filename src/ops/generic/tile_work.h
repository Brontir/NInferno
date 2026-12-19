#pragma once

#include "ops/generic/route_analyzer.h"
#include "ops/generic/route_query.h"

#include <cstdint>
#include <optional>

namespace ninferno::ops::route_analyzer {

// Totals over a uniform tiled product. Instructions are the counted main loop alone,
// excluding startup, epilogue and any preparation or reduction kernels.
struct TileWork {
    std::uint64_t ctas = 0, s8_ops = 0, bf16_ops = 0;
    std::optional<std::uint64_t> warp_instructions;
};

// A proposed uniform dense kernel, in output rows and token columns. A step covers step_k
// values of K. Every CTA issues full edge tiles. Optional instruction count across all warps
// of one CTA per step. No route, decoder or compiled symbol is required.
enum class ProductPipe { Bf16, S8 };

struct ProductTile {
    std::uint32_t rows, tokens, step_k;
    ProductPipe pipe;
    std::optional<std::uint64_t> warp_instructions_per_step;
};

[[nodiscard]] std::optional<TileWork> tiled_product(const Call& call, const ProductTile& tile);

[[nodiscard]] std::optional<TileWork> tile_work(const DeviceClass& d, const Call& call,
                                                const detail::generic::RouteDescription& execution);

} // namespace ninferno::ops::route_analyzer
