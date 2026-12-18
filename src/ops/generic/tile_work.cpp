#include "ops/generic/tile_work.h"

#include "core/checked.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_i8_schedules.h"
#include "ops/generic/generic_rmma_decoders.h"
#include "ops/generic/generic_select_detail.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/w4a8_unit.h"

#include <initializer_list>
#include <limits>

namespace ninferno::ops::route_analyzer {
namespace {

namespace g  = detail::generic;
namespace kf = g::kernel_facts;
using Count  = std::uint64_t;

std::optional<Count> product(std::initializer_list<Count> factors) {
    Count n = 1;
    for (const Count f : factors)
        if (mul_overflow(n, f, &n)) return std::nullopt;
    return n;
}

// Each snapshot iteration covers one stage of K. Producer warps issue a different loop,
// concurrently with the tensor warps. Both compete for the same instruction slots.
struct Step {
    std::optional<kf::KernelFacts> kernel;
    int warps = 0, producers = 0;
};

Step integer_step(const DeviceClass& d, const Call& call, g::Route ran, WeightCodec codec) {
    if (d.major <= 0 || d.minor < 0 || d.minor > 9 ||
        d.major > (std::numeric_limits<int>::max() - d.minor) / 10)
        return {};
    const auto arch = kf::sass_arch_of(d, true);
    if (!arch) return {};
    if (ran.family == g::Family::W4a8Mma) {
        const auto key = w4a8_unit::kernel_key_of(ran.schedule, g::w4a8_decoder_name(codec),
                                                  call.epilogue, *arch);
        if (!key) return {};
        return {kf::w4a8_facts(*arch, *key), key->warps_m * key->warps_n, key->producers};
    }

    // Same instance as generic_cost's I8 price: stage count depends on the code width and
    // the device architecture's shared-memory limit, even on a host-only build.
    const auto s     = g::i8_schedule_info(ran.schedule);
    const int bits   = g::i8_bits(call.qtype);
    const int stages = g::i8_stages(s.block_m, s.block_n, bits,
                                    shared_bytes_per_block_for_arch(d.compute_capability()));
    const int wn     = s.block_n / 64;
    const int warps  = s.threads / 32;
    const kf::I8KernelKey key{warps / wn, wn, stages, bits, static_cast<int>(call.epilogue)};
    return {kf::i8_facts(*arch, key), warps, 0};
}

} // namespace

std::optional<TileWork> tiled_product(const Call& call, const ProductTile& tile) {
    if (call.n <= 0 || call.tokens <= 0 || call.k <= 0 || tile.rows == 0 || tile.tokens == 0 ||
        tile.step_k == 0)
        return std::nullopt;
    const auto tiles = [](Count n, Count block) { return 1 + (n - 1) / block; };
    const Count sets = call.epilogue == g::Epilogue::SwiGlu ? 2 : 1;
    TileWork out;
    out.ctas          = tiles(call.n, tile.rows) * tiles(call.tokens, tile.tokens);
    const Count steps = tiles(call.k, tile.step_k);
    const auto ops    = product({out.ctas, tile.rows, tile.tokens, sets, steps, tile.step_k, 2});
    if (!ops) return std::nullopt;
    if (tile.pipe == ProductPipe::Bf16)
        out.bf16_ops = *ops;
    else
        out.s8_ops = *ops;
    if (tile.warp_instructions_per_step) {
        out.warp_instructions = product({out.ctas, steps, *tile.warp_instructions_per_step});
        if (!out.warp_instructions || !*out.warp_instructions) return std::nullopt;
    }
    return out;
}

std::optional<TileWork> tile_work(const DeviceClass& d, const Call& call,
                                  const detail::generic::RouteDescription& execution) {
    const auto& tile = execution.tile;
    const auto ran   = execution.resolved.executed;
    const auto codec = format_facts(call.qtype).codec;
    if (!tile || tile->out_rows <= 0 || tile->tokens <= 0 || tile->k_split != 1 || !codec ||
        call.n <= 0 || call.tokens <= 0 || call.k <= 0 || !d.features.mma_tensor ||
        d.features.mma_slow || execution.resolved.group_sums) {
        return std::nullopt;
    }

    const auto facts = g::family_facts(ran.family);
    Count step       = facts.stage_k;
    bool integer     = false;
    switch (ran.family) {
    case g::Family::W4a8Mma:
        if (ran.schedule >= g::w4a8_schedule_count() || !g::w4a8_supports(call.qtype) ||
            !g::w4a8_k_admits(call.qtype, call.k))
            return std::nullopt;
        integer = true;
        break;
    case g::Family::I8Mma:
        if (!d.features.mma_bf16_native || !g::i8_format(call.qtype) ||
            ran.schedule >= g::i8_schedule_count())
            return std::nullopt;
        integer = true;
        break;
    case g::Family::RegisterMma: {
        // A min-term decoder can issue extra MMAs with ones or use a different reduction.
        const auto decoder = g::rmma_decoder_of(*codec, call.k, g::kRmmaMxfp4Spread);
        if (!decoder.name || decoder.min_term) return std::nullopt;
        step = g::rmma_step_values(call.qtype, call.k);
        break;
    }
    case g::Family::TiledMma:
        if (!g::tiled_supports(*codec)) return std::nullopt;
        break;
    case g::Family::StagedMma:
        if (*codec != WeightCodec::Bf16) return std::nullopt;
        break;
    default:
        return std::nullopt;
    }
    if (!integer && !d.features.mma_bf16_native) return std::nullopt;
    if (!step || (ran.family != g::Family::W4a8Mma && call.k % step != 0)) return std::nullopt;

    // The full tile issues on ragged edges. SwiGLU's tile is in output rows. W4A8 explicitly
    // zero-fills the last partial stage. The two grid extents are each at most INT32_MAX.
    const ProductTile grid{static_cast<unsigned>(tile->out_rows),
                           static_cast<unsigned>(tile->tokens), static_cast<unsigned>(step),
                           integer ? ProductPipe::S8 : ProductPipe::Bf16, std::nullopt};
    auto work = tiled_product(call, grid);
    if (!work || !integer) return work;
    TileWork& out     = *work;
    const Count steps = 1 + (static_cast<Count>(call.k) - 1) / step;
    const auto s      = integer_step(d, call, ran, *codec);
    if (!s.kernel || !s.kernel->loop) return out;
    const auto& loop = *s.kernel->loop;
    if (loop.loops != 1 || loop.total <= 0 || loop.k_iter <= 0 || loop.mma_ones != 0) return out;

    // In the W4A8 and I8 snapshot sections k_iter is the warp's MMA work in units of one
    // m16n8 result, not a K stride. It includes additional IMMA work (e.g. Q2_K sums).
    const auto counted = product({out.ctas, steps, static_cast<Count>(s.warps),
                                  static_cast<Count>(loop.k_iter), 16 * 8 * 2});
    if (!counted) return std::nullopt;
    if (*counted < out.s8_ops) return out;
    out.s8_ops         = *counted;
    Count instructions = static_cast<Count>(s.warps) * loop.total;
    if (s.producers) {
        const auto& p = s.kernel->producer;
        if (!p || p->loops != 1 || p->total <= 0) return out;
        instructions += static_cast<Count>(s.producers) * p->total;
    }
    out.warp_instructions = product({out.ctas, steps, instructions});
    return out;
}

} // namespace ninferno::ops::route_analyzer
