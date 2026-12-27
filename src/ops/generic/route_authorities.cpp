#include "ops/generic/shortlist.h"
#include "ops/generic/route_authorities.h"

#include "core/device_class.h"
#include "core/measured_boards.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/common/route_probe.h"
#include "ops/generic/generic_fp8_block.h"
#include "ops/generic/generic_ggml_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/generic_wide.h"
#include "ops/generic/relative_selector.h"
#include "ops/generic/route_analyzer.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_table.h"
#include "ops/route_pins.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace ninferno::ops::detail::generic {

namespace {

RouteAnswer by_rule(Route route, std::string_view source) {
    return RouteAnswer{route, Evidence{Evidence::Kind::Ranker, Evidence::Ranker::Rule, source}};
}

RouteAnswer by_pin(Route route, std::string_view source) {
    return RouteAnswer{route, Evidence{Evidence::Kind::Pin, Evidence::Ranker::None, source}};
}

RouteAnswer measured_here(Route route, std::string_view source) {
    return RouteAnswer{route, Evidence{Evidence::Kind::Measured, Evidence::Ranker::None, source}};
}

// What a start's own timing gave the call: the tile its rounds took beside their companion
// (--round-tiles: a verdict of theirs, or the maintainer's `on`), else the winner of its duel
// (--start-timing).
std::optional<RouteAnswer> timed_here(const Ask& ask, const Problem& problem,
                                      const Weight& weight) {
    if (const auto tile = given_tile(ask, problem, weight)) {
        return round_tiles() == RoundTiles::On ? by_pin(*tile, "round-tiles")
                                               : measured_here(*tile, "round-tiles");
    }
    if (const auto won = dueled_route(ask, problem, weight)) return measured_here(*won, "duel");
    return std::nullopt;
}

// "8.9:128sm": a measured gate's donor, which the gate tables name by their board alone.
std::string board_label(const Board& b) {
    return std::to_string(b.major) + "." + std::to_string(b.minor) + ":" + std::to_string(b.sms) +
           "sm";
}

// ---- select: the profiles, the probe, Volta's fixed routes and the pins -----------------------

// The invariant profile: one kernel's sums per problem at every width, no int8 activations whatever
// the policy allows. The ring's 16-bit schedule wherever it reads the weight: it adds a token up in
// integers (generic_ring.cuh ExactSums), so its bytes are the same at every width, a pass at a
// time, and on every board. Else invariant_a16_answer().
std::optional<RouteAnswer> invariant_profile(const Ask& ask, const Problem& problem,
                                             const Weight& weight) {
    if (ask.profile != Profile::Invariant) return std::nullopt;
    const Route ring{Family::RingMma, kRingExact};
    if (route_admits(ring, weight, problem.policy)) return by_rule(ring, "invariant-profile");
    return invariant_a16_answer(problem, weight, ask.tokens);
}

// A route probe forcing one activation route for every width (route_probe.h).
std::optional<RouteAnswer> route_probe(const Ask& ask, const Problem& problem,
                                       const Weight& weight) {
    const std::int8_t forced = route_probe_state.quantized_act;
    if (forced < 0) return std::nullopt;
    const bool prefill_band = ask.prefill_band();
    if (forced == 1 && allows_w4a4(weight, problem.policy)) {
        const Route r{Family::W4a4Mma, static_cast<std::uint8_t>(
                                           heuristic_w4a4(problem.n, ask.tokens, prefill_band))};
        if (route_admits(r, weight, problem.policy)) return by_pin(r, "route-probe");
    }
    // The block-scaled FP8 tile where the rule would take it (fp8_block_rule): a sweep forcing
    // quantized activations times the FP8 tile, not the register MMA's A16 decode. Under an A16
    // prefill pin the workspace holds no FP8 planes (workspace_capacity_bytes), so the probe keeps
    // the register MMA there.
    if (forced == 1 && ask.prefill() && route_pins().prefill != PrefillRoute::A16 &&
        fp8_block_a8_admits(problem.qtype, problem.policy, problem.k, ask.tokens)) {
        const Route r{Family::Fp8BlockMma, 0};
        if (route_admits(r, weight, problem.policy)) return by_pin(r, "route-probe");
    }
    if (forced == 1 && r8_call(problem, weight, ask.tokens)) {
        const Route r{Family::R8Mma, static_cast<std::uint8_t>(heuristic_r8(problem, ask.tokens))};
        if (route_admits(r, weight, problem.policy)) return by_pin(r, "route-probe");
    }
    if (forced == 1 && allows_w4a8(weight, problem.policy)) {
        if (const auto r = w4a8_route(problem, weight, ask.tokens))
            return by_pin(*r, "route-probe");
    }
    const Route r{Family::RegisterMma,
                  static_cast<std::uint8_t>(heuristic_rmma(problem, ask.tokens, prefill_band))};
    if (route_admits(r, weight, problem.policy)) return by_pin(r, "route-probe");
    return by_pin(Route{Family::Scalar, 0}, "route-probe");
}

// Volta's tiled route from 17 tokens (volta_tiled_route). Volta keeps it under a prefill pin (f16
// activations: the a16 family's there), and the ledger notes it, so a pin no prefill call can
// take is refused.
std::optional<RouteAnswer> volta_tiled(const Ask& ask, const Problem& problem,
                                       const Weight& weight) {
    // From 17 tokens the HMMA kernel's formats keep it through kVoltaHmmaMaxTokens
    // (volta_tiled_route), ahead of a pin as the tiled route (f16 activations too); this
    // authority answers for both (the route names the kernel).
    // The band of the HMMA kernel follows the ask's profile: 17..32 tokens under the speed
    // profile (verify), none inside a prefill or the invariant profile (prefill width invariance).
    const bool speed = ask.profile == Profile::Speed;
    auto r           = volta_tiled_route(weight, problem.policy, ask.tokens, speed);
    if (!r && ask.tokens >= kPrefillBandMinTokens)
        r = volta_hmma_route(problem, weight, ask.tokens, speed);
    if (!r) return std::nullopt;
    if (ask.tokens >= kPrefillPinMinTokens && route_pins().prefill != PrefillRoute::Auto) {
        note_prefill_pin(route_pins().prefill == PrefillRoute::A16, family_bit(PrefillRoute::A16));
    }
    return by_rule(*r, "volta-tiled");
}

// A maintainer's route pin (--prefill-route, --decode-route; ops/route_pins.h): the pinned family
// where it can compute the call, else the automatic route below. No pin: nothing here. It acts
// (below 17 tokens; from 17 the volta-tiled authority answers first) before Volta's HMMA verify
// route, the automatic choice of that band, so an A/B can pin vec or
// R8 against it.
std::optional<RouteAnswer> route_pin(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (const auto r = pinned_route(problem, weight, ask.tokens, ask.prefill())) {
        return by_pin(*r, "route-pin");
    }
    return std::nullopt;
}

// The ring tile for a call of the prefill band that one pass of it holds (ring_prefill_route).
std::optional<RouteAnswer> ring_prefill(const Ask& ask, const Problem& problem,
                                        const Weight& weight) {
    if (!ask.prefill_band()) return std::nullopt;
    const auto ring = ring_prefill_route(problem, weight, ask.tokens);
    return ring ? std::optional(by_rule(*ring, "ring-prefill-rule")) : std::nullopt;
}

// The wide tile for every other call of the prefill band it reads the weight of (generic_wide.h):
// 16-bit activations whatever the policy allows, and the same bytes at every width.
std::optional<RouteAnswer> wide_prefill(const Ask& ask, const Problem& problem,
                                        const Weight& weight) {
    if (!ask.prefill_band()) return std::nullopt;
    const auto wide = wide_prefill_route(problem, weight, ask.tokens);
    return wide ? std::optional(by_rule(*wide, "wide-prefill-rule")) : std::nullopt;
}

// Volta's HMMA route of the verify widths (volta_hmma_route).
std::optional<RouteAnswer> volta_hmma(const Ask& ask, const Problem& problem,
                                      const Weight& weight) {
    if (const auto r =
            volta_hmma_route(problem, weight, ask.tokens, ask.profile == Profile::Speed)) {
        return by_rule(*r, "volta-hmma");
    }
    return std::nullopt;
}

// Work in weight-tokens grows with K even when there are few independent row tiles.
// On a short grid the separate activation launch and reduction over K can outweigh
// the savings from the tile's arithmetic. Try the ranking only if the tile is light
// enough to issue all its instructions on a single SM partition during its DRAM read.
bool rank_short_ring(const Ask& ask, const Problem& problem, const Weight& weight, Route ring) {
    if (ask.tokens <= kRingDirectColumns || ask.tokens >= kRmmaMidMinTokens ||
        ring_planes_of(ring.schedule) != 1)
        return false;
    const auto& d    = device_class();
    const auto board = ring_board(d);
    if (!(board.bytes_a_clock > 0)) return false;
    const auto format = codec_of(weight);
    const auto codec  = ring_codec(format);
    const auto tile =
        ring_schedule_tile(codec, ring.schedule, ring_columns(ring.schedule, ask.tokens), problem.k,
                           d.compute_capability());
    if (call_weight_rows(problem) >
        static_cast<std::int64_t>(board.sms) * tile.rows * tile.superblocks)
        return false;
    // Count even a fresh activation per unit. Quantization takes one thread per
    // 32 values (ring_quantize_kernel). Keep the headroom of ring_hides_quantizer.
    const int blocks = tile.columns * tile.superblocks * kRingStageK / 32;
    const int issue  = tile.threads() / 32 * ring_warp_instructions(ring_work(format), tile) +
                      blocks / 32 * kRingQuantizeInstructions;
    return issue <= kRingDirectShare * ring_unit_read_clocks(codec, tile, board);
}

std::int64_t ring_row_groups(const Problem& p) {
    constexpr int kRowsPerWarp = 16;
    static_assert(kRowsPerWarp * (RingTile{}.threads() / 32) ==
                  RingTile{}.rows * RingTile{}.superblocks);
    return (call_weight_rows(p) + kRowsPerWarp - 1) / kRowsPerWarp;
}

// Before a start times this call, consider the unscored A8 tile on a deep, narrow
// matrix. A warp multiplies 16 rows. If even that many row groups leave SMs idle
// and K has at least as many complete pairs of superblocks, the ring can spread
// the reduction over CTAs. Keep a single token, several lanes and the rounds
// beside a companion on their existing paths. A duel still races both choices.
std::optional<Route> narrow_ring(const Ask& ask, const Problem& p, const Weight& w, Route scored) {
    if (ask.tokens < kRingMinTokens || ask.tokens > kRingContestedTokens || ask.lanes > 1 ||
        !allows_a8(p.policy))
        return std::nullopt;
    const auto groups = ring_row_groups(p);
    const bool deep   = groups <= p.k / (2 * kRingStageK);
    const bool fused  = p.epilogue != Epilogue::Store;
    if ((!deep && !fused) || groups >= device_class().sms || beside_companion())
        return std::nullopt;
    const Route ring{Family::RingMma, static_cast<std::uint8_t>(ring_call_schedule(p, ask.tokens))};
    if (!route_admits(ring, w, p.policy) || !candidate_speed_width(ring, p, w, ask.tokens))
        return std::nullopt;
    // A long reduction only helps when the tile actually creates more CTAs,
    // quantizes its own input and stays light.
    const auto codec  = codec_of(w);
    const auto launch = ring_launch(ring.schedule, codec, p.k, p.n, p.epilogue, ask.tokens);
    if (!launch.direct || launch.grid.ctas <= groups) return std::nullopt;
    const auto& tile = launch.tile;
    const bool light =
        ring_instructions_a_byte(launch.codec, ring_work(codec), tile) <= kRingHeavyInstructions;
    // A direct tile batches its residual reads and keeps gate and up in one
    // fragment. For these epilogues try a shorter K only with enough work to
    // assign two CTAs per 16 outputs but no more than one per SM on average.
    // The test above already counts both sets of rows for SwiGLU.
    // A scale shared by just 16 values doubles the number of products.
    // Keep the ordinary padded-work check for those codecs.
    // A partial group of outputs cannot fill even the first warp's rows.
    if (fused && light && p.n >= 16 && ring_work(codec).group >= 32 &&
        launch.grid.ctas <= device_class().sms &&
        (p.epilogue == Epilogue::SwiGlu || launch.grid.ctas >= 2 * groups))
        return ring;
    if (!deep) return std::nullopt;
    // A prequantized R8 first launches the quantizer and then a product with
    // one CTA per warps * rows output rows (generic_r8.cuh r8_launch_tokens).
    // If the direct tile preserves at least that many CTAs, its own quantization
    // replaces the separate pass. Keep the tile's ordinary light-codec bound.
    if (scored.family == Family::R8Mma && light) {
        const auto s   = r8_schedule_info(scored.schedule);
        const int rows = s.warps * s.rows;
        if (launch.grid.ctas >= (p.n + rows - 1) / rows &&
            r8_prequantized_takes(scored, p.qtype, p.k, ask.tokens,
                                  workspace_capacity_bytes(p, &w, ask.tokens, ask.tokens)))
            return ring;
    }
    // With no saved launch, charge all warps for decoding and quantizing,
    // including the padded rows and K tail. Credit only useful weight bytes.
    const double warps =
        static_cast<double>(launch.grid.tiles) * launch.grid.steps * (tile.threads() / 32);
    const double instructions =
        warps * (ring_warp_instructions(ring_work(codec), tile) + kRingQuantizeInstructions);
    const double bytes =
        static_cast<double>(call_weight_rows(p)) * (p.k / kRingStageK) * launch.codec.row_bytes;
    if (instructions > kRingHeavyInstructions * bytes) return std::nullopt;
    return ring;
}

// A large matrix can stream its weight and still leave a vector's last
// row groups reducing K on only part of the board. The persistent tile
// spreads K as well. Only credit it with the fraction of row tiles its
// CTA boundaries could split. Both kernels stay in the duel.
std::optional<Route> streaming_ring(const Ask& ask, const Problem& p, const Weight& w,
                                    Route scored) {
    if (scored.family != Family::GgmlVec || ask.tokens < kRingMinTokens ||
        ask.tokens > kRingContestedTokens || ask.lanes > 1 || !allows_a8(p.policy) ||
        beside_companion())
        return std::nullopt;
    const Route ring{Family::RingMma, static_cast<std::uint8_t>(ring_call_schedule(p, ask.tokens))};
    if (!route_admits(ring, w, p.policy) || !candidate_speed_width(ring, p, w, ask.tokens))
        return std::nullopt;
    const auto codec = codec_of(w);
    if (!ring_verify_takes(ring.schedule, codec, p.k, p.n, p.epilogue, ask.tokens))
        return std::nullopt;
    const auto& device = device_class();
    const auto board   = ring_board(device);
    const auto launch  = ring_launch(ring.schedule, codec, p.k, p.n, p.epilogue, ask.tokens);
    const auto& grid   = launch.grid;
    if (grid.tiles <= 0 || grid.ctas < board.sms || !(board.bytes_a_clock > 0)) return std::nullopt;

    namespace ra    = route_analyzer;
    const auto card = ra::card_of(device);
    if (!card) return std::nullopt;
    const ra::Call call{p.qtype, p.epilogue, p.n, p.k, ask.tokens};
    const auto bytes = static_cast<std::size_t>(call_weight_rows(p)) * (p.k / kRingStageK) *
                       launch.codec.row_bytes;
    // A partial second traversal leaves fewer than one row group per SM.
    // Even a compute-bound tile can finish ahead of those last groups.
    const bool tail = scored.schedule == 0 && ra::vec_short_second_round(*card, call);
    if (!tail) {
        // Require a light decoder whose busiest SM fits under a full-speed
        // read, counting quantization in the CTA and partial reductions.
        const auto cache = class_l2_bytes(device);

        const auto work  = ring_work(codec);
        const auto& tile = launch.tile;
        if (!cache || bytes <= cache ||
            ring_instructions_a_byte(launch.codec, work, tile) > kRingHeavyInstructions)
            return std::nullopt;
        const auto load   = ring_load(grid, grid.ctas, board.sms);
        const double unit = std::max(ring_unit_run_clocks(work, tile),
                                     ring_lone_clocks(work, tile) / load.on_an_sm);
        const double quantize =
            launch.direct ? kRingQuantizeInstructions * tile.threads() / 128.0 : 0;
        const double run = load.units * (unit + quantize) + load.others * ring_part_clocks(tile);
        if (run > static_cast<double>(bytes) / (board.bytes_a_clock * board.sms))
            return std::nullopt;
    }
    constexpr ra::Settings graph{.launch = ra::LaunchMode::Graph};
    const auto stream = ra::price_ns(*card, call, route_name(ring), graph);
    const auto vector = ra::price_ns(*card, call, route_name(scored), graph);
    if (!stream || !vector) return std::nullopt;
    if (tail) return *stream < *vector ? std::optional(ring) : std::nullopt;
    // Each CTA boundary can split at most one tile (generic_ring.cuh, share).
    // Allow the vector just the cost of the read on all remaining tiles.
    const double read = static_cast<double>(bytes) / card->bus;
    const int split   = std::min(grid.ctas - 1, grid.tiles);
    if (!(*stream - read < (*vector - read) * split / grid.tiles)) return std::nullopt;
    return ring;
}

// Charge all logical traffic against half the L2, including a read of the
// activation by each independent reader. The alternative can reread its input
// many times even on one pass over the weight. A timing can still overrule it.
bool short_ring_alternative(Route other, const Ask& ask, const Problem& problem,
                            const Weight& weight) {
    const auto traffic = route_traffic(other, weight, problem, ask.tokens);
    if (!traffic || traffic->weight_bytes <= 0) return false;
    const auto bytes = traffic->weight_bytes + traffic->activation_bytes + traffic->output_bytes;
    return 2.0 * bytes <= static_cast<double>(class_l2_bytes(device_class()));
}

std::optional<RouteAnswer> scored_answer(const Ask& ask, const Problem& problem,
                                         const Weight& weight) {
    const auto first = relative_route(ask, problem, weight);
    if (!first) return std::nullopt;
    return RouteAnswer{*first,
                       Evidence{Evidence::Kind::Predicted, Evidence::Ranker::None, "relative"}};
}

// At the contested widths a verify rule can give the tile a call below its usual
// work budget. If K cannot spread the tile beyond the independent row groups,
// try the ranking's first register MMA. Keep the tile in the duel either way.
std::optional<RouteAnswer> rank_small_ring(const Ask& ask, const Problem& p, const Weight& w,
                                           Route ring) {
    // Warp counts compare a plain store. They omit the residual read and
    // the paired gate reduction of the other epilogues. Let their duels decide.
    if (p.epilogue != Epilogue::Store || ask.tokens < kRingMinTokens || ask.lanes > 1 ||
        ring_planes_of(ring.schedule) != 1 || beside_companion())
        return std::nullopt;
    const auto codec = codec_of(w);
    if (ring_verify_takes(ring.schedule, codec, p.k, p.n, p.epilogue, ask.tokens))
        return std::nullopt;
    const auto launch = ring_launch(ring.schedule, codec, p.k, p.n, p.epilogue, ask.tokens);
    const bool spread = launch.grid.ctas > ring_row_groups(p);
    if (spread && launch.direct) return std::nullopt;
    auto answer = scored_answer(ask, p, w);
    if (!answer || answer->route.family != Family::RegisterMma) return std::nullopt;
    if (!spread) return answer;

    // A tile with a separate quantizer must also expose more warp work than
    // the register kernel. Count every step, even one with a partial K tail.
    // The register MMA covers the tokens in one tile. Each CTA of a cluster
    // handles a different slice of K.
    const auto tile       = *route_tile(answer->route, p.epilogue, ask.tokens);
    const auto s          = rmma_schedule_info(answer->route.schedule);
    const auto rows       = static_cast<std::int64_t>(p.n);
    const auto groups     = (rows + tile.out_rows - 1) / tile.out_rows;
    const auto rmma_warps = groups * tile.k_split * s.warps_m * s.warps_k;
    const auto ring_warps = static_cast<std::int64_t>(launch.grid.tiles) * launch.grid.steps *
                            (launch.tile.threads() / 32);
    if (ring_warps > rmma_warps) return std::nullopt;
    return answer;
}

// The analyzer's ranked routes of a decode or verify call (T 1-8, T 9-16 on kVerifyChips;
// route_analyzer.h device_routes, priced on this board's facts and the build's kernel facts at
// the call, any shape): the first
// route of the call's list its policy, profile and build admit, as Predicted evidence. It answers
// ahead of the route tables, the dense tuner's entry and the rules (vec, R8, MMQ verify, rmma):
// at these widths the analyzer is the one decision source on every board it has facts for and
// does not hold (kHeldChips at T 1-8), for every format but the held codebook ones (kHeldFormats
// at T 1-8). A prefill call (the prefill profile, whatever its width) and a list none of whose
// routes is admitted fall through to the authorities below (analyzer_walk).
std::optional<RouteAnswer> analyzer_entry(const Ask& ask, const Problem& problem,
                                          const Weight& weight) {
    if (ask.prefill()) return std::nullopt;
    // The ranking and a shortlist answer only the speed calls they cover. Every other call
    // keeps the analyzer, tables, dense tuner and rules in the evidence walk's precedence.
    if (ask.policy == RoutePolicy::Shortlist) {
        if (const auto r = shortlist_route(ask, problem, weight))
            return measured_here(*r, "shortlist");
    }
    if (ask.policy == RoutePolicy::Relative) {
        // What this board's own timing of the call's routes gave it, before their order.
        if (const auto timed = timed_here(ask, problem, weight)) return *timed;
        if (const auto answer = untimed_relative(ask, problem, weight, std::nullopt)) return answer;
    }
    const std::vector<Route> ranked = route_analyzer::device_routes(problem, ask.tokens);
    const auto r                    = analyzer_walk(ranked, ask, problem, weight);
    if (!r) return std::nullopt;
    Evidence e;
    e.kind     = Evidence::Kind::Predicted;
    e.ranker   = Evidence::Ranker::None;
    e.source   = "analyzer";
    e.donor    = "route-pick"; // the analyzer's label since the route-pick law (#1227)
    e.distance = 0;
    return RouteAnswer{*r, std::move(e)};
}

// The ring tile where it takes the verify band whole (ring_verify_schedule), ahead of what ranks
// the routes of a call and of the matrix kernel's rule for a round of several sequences. A route
// that beat it on this board takes the call from it.
std::optional<RouteAnswer> ring_verify(const Ask& ask, const Problem& problem,
                                       const Weight& weight) {
    if (ask.prefill()) return std::nullopt;
    const auto ring = ring_verify_route(problem, weight, ask.tokens);
    if (!ring) return std::nullopt;
    if (const auto timed = timed_here(ask, problem, weight)) return *timed;
    // Keep the tile admitted for timing, workspace and fallback. An abstention leaves it in place.
    if (auto alternative = untimed_relative(ask, problem, weight, ring)) return alternative;
    return by_rule(*ring, "ring-verify-rule");
}

constexpr NamedAuthority kSelectAuthorities[] = {
    {"invariant-profile", invariant_profile},
    {"route-probe", route_probe},
    {"volta-tiled", volta_tiled},
    {"route-pin", route_pin},
    {"ring-prefill-rule", ring_prefill},
    {"wide-prefill-rule", wide_prefill},
    {"volta-hmma", volta_hmma},
    {"ring-verify-rule", ring_verify},
    {"analyzer", analyzer_entry},
};

// ---- auto: the measured answers ---------------------------------------------------------------

// An NVFP4 A16 call of 17 tokens or more: the scope of the half-L2 rule, and the calls the rest of
// the automatic selection treats as the prefill profile's (nvfp4_promoted).
bool nvfp4_a16_wide(const Ask& ask, const Problem& problem, const Weight& weight) {
    return problem.qtype == QType::NVFP4 && ask.tokens >= kPrefillBandMinTokens &&
           !allows_w4a4(weight, problem.policy) && !allows_w4a8(weight, problem.policy);
}

// NVFP4 keeps the width invariance its own kernels give where a device has them (the shape
// tables of sm_100+; ops/linear/nvfp4): on sm_89/86 the same projections are the generic
// path's, whose speed bands split K by width (heuristic_rmma: 4, 8, 2 or 1 K-warps from 17
// tokens), so a prefill token's bytes followed its chunk's size (Gemma 4 --a16 on an RTX 4090,
// test_linear_gemma4_token_invariance). An A16 call of 17 tokens or more takes one summation
// order at every width; decode and verify (T <= 16) keep their routes. W4A4 and W4A8 sum each
// token over its own activation whatever the tile, so A4/A8 calls keep their speed tiles.
// A weight that fits half the L2 takes the invariant profile's register MMA (the decode split of
// K, 16 rows per CTA): its 32-token columns re-read the weight from L2, where the 128x128 prefill
// tile left a 1024-row projection eight CTAs (RTX 4090, Gemma 4 26B shapes 1024..8192 x
// 2112..8192 at T 17..128: 2-4x slower than the speed bands). A larger weight takes the prefill
// profile's route (31B 16384x5376, 43008x5376, 5376x21504: 0.3-0.8x the speed bands from 32
// tokens).
std::optional<RouteAnswer> nvfp4_half_l2(const Ask& ask, const Problem& problem,
                                         const Weight& weight) {
    if (!nvfp4_a16_wide(ask, problem, weight)) return std::nullopt;
    const auto weight_bytes =
        static_cast<std::size_t>(problem.n) * static_cast<std::size_t>(problem.k) * 9 / 16;
    if (2 * weight_bytes <= class_l2_bytes(device_class())) {
        const Route r{Family::RegisterMma,
                      static_cast<std::uint8_t>(invariant_rmma(problem.k, ask.tokens))};
        if (route_admits(r, weight, problem.policy)) return by_rule(r, "nvfp4-half-l2");
    }
    return std::nullopt;
}

} // namespace

std::optional<int> nvfp4_wide_k_warps(const Ask& ask, const Problem& problem,
                                      const Weight& weight) {
    if (!nvfp4_a16_wide(ask, problem, weight)) return std::nullopt;
    const auto kept = nvfp4_half_l2(ask, problem, weight);
    return kept ? rmma_schedule_info(kept->route.schedule).warps_k : 0;
}

Ask nvfp4_promoted(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (!nvfp4_a16_wide(ask, problem, weight)) return ask;
    Ask out     = ask;
    out.profile = Profile::Prefill;
    return out;
}

namespace {

// The W4A8 tile a speed-profile call (a speculative verify round, a decode batch) leaves where the
// BF16 MMA is native: the 32-token tile, whose grid is one CTA a 128 rows. A 4096-row projection
// gives a 128-SM RTX 4090 32 CTAs (105.7 us a call at T = 32 against the register MMA's 35.0 us;
// 24576 rows, 192 CTAs: 114.6 against 88.8). End to end, Qwen3.5-9B NVFP4 under --activations
// fast took it at every verify call and lost to the register MMA's --activations exact: MTP3 at
// C = 8 (T 32) on the RTX 4090 940.9 against 1256.2 tok/s, DFlash7 at C = 4 on the RTX 3090 453.5
// against 616.4 (#1253). The tile's own evidence (heuristic_w4a8: 17..32, RTX 5080) ranks it
// against 64x64 only: both were 1.05-1.57x the best of the seven routes timed there. The prefill
// profile, the wider tiles and an emulated BF16 MMA (Volta, Turing) keep W4A8.
bool w4a8_speed_narrow_tile(const Ask& ask, Route route) {
    return !ask.prefill() && bf16_mma_native() && w4a8_schedule_info(route.schedule).block_m <= 32;
}

// The int8 calls the route tables stand aside for: a W4A8 problem of 17 tokens or more takes the
// W4A8 heuristic (route tables hold A16 schedules only: compute_class keys these formats as a16
// whatever the policy), an R8 call likewise, and ggml's kernels stand in for the heuristic only.
bool a8_wide_call(const Ask& ask, const Problem& problem, const Weight& weight) {
    return ask.tokens >= kPrefillBandMinTokens && allows_w4a8(weight, problem.policy);
}

// The other int8 calls the tables stand aside for: ggml's vector kernel, R8, the MMQ verify rule.
bool a8_narrow_call(const Ask& ask, const Problem& problem, const Weight& weight) {
    return vec_rule(weight, problem.policy, ask.tokens) || r8_call(problem, weight, ask.tokens) ||
           mmq_verify_rule(weight, problem.policy, problem.n, ask.tokens, ask.lanes);
}

bool a8_call(const Ask& ask, const Problem& problem, const Weight& weight) {
    return a8_wide_call(ask, problem, weight) || a8_narrow_call(ask, problem, weight);
}

// The route table's entry for the exact problem (route_table.h): the nearest measured board's
// table, its gaps filled from the next nearest. Under the prefill profile a format with a tiled
// codec keeps its tiled route: the tiled and register-MMA families sum in different orders.
std::optional<RouteAnswer> route_table_entry(const Ask& ask, const Problem& problem,
                                             const Weight& weight) {
    const auto admitted = [&](const std::optional<TableAnswer>& h) {
        return h && route_admits(h->route, weight, problem.policy) &&
               profile_admits(h->route, ask, &weight);
    };
    // An int8 call (a8_call): the table's measured entries hold A16 schedules and stand aside;
    // the cost model answers it, its own tuned W4A8 band first (auto_answer). The analyzer's
    // T 9-32 bands that answered the T 17-32 int8 calls are gone (#1229: routes/pick read
    // nowhere, end to end no worse on the five boards measured).
    if (a8_call(ask, problem, weight)) return std::nullopt;
    const std::optional<TableAnswer> hit = table_route_answer(problem, ask.tokens, ask.prefill());
    if (!admitted(hit)) return std::nullopt;
    Evidence e;
    e.ranker   = Evidence::Ranker::None;
    e.source   = "route-table";
    e.distance = hit->distance;
    e.kind     = table_evidence_kind(!hit->lender.empty(), hit->distance);
    if (e.kind == Evidence::Kind::Borrowed) {
        e.donor    = hit->lender;
        e.distance = hit->lender_distance;
    } else if (e.kind != Evidence::Kind::Measured) {
        e.donor = hit->gpu_class;
    }
    return RouteAnswer{hit->route, std::move(e)};
}

// The dense tuner's choice at decode widths (generic_tune.cpp): an A16 schedule for an A16 call,
// an R8 schedule for an R8 decode call; never a W4A8 call. Under the vector kernel's rule any
// timed route that beat it may stand in.
std::optional<RouteAnswer> dense_tune_entry(const Ask& ask, const Problem& problem,
                                            const Weight& weight) {
    if (a8_wide_call(ask, problem, weight)) return std::nullopt;
    auto dense = tuned_dense_route(problem, ask.tokens);
    if (!dense) dense = release_dense_route(problem, weight, ask.tokens);
    if (!dense || !route_admits(*dense, weight, problem.policy)) return std::nullopt;
    const bool r8 = r8_call(problem, weight, ask.tokens);
    if (dense->family == Family::R8Mma) {
        if (!(r8 || r8_verify_tunable(weight, problem.policy, ask.tokens))) return std::nullopt;
    } else if (!(vec_rule(weight, problem.policy, ask.tokens) || !r8)) {
        return std::nullopt;
    }
    return measured_here(*dense, "dense-tune");
}

// The dense tuner's prefill bands, keyed by the rules' route: a W4A8 schedule for the W4A8
// heuristic (the same bytes at every tile), a route of the prefill route's summation order under
// the prefill profile.
std::optional<RouteAnswer> dense_tune_prefill_band(const Ask& ask, const Problem& problem,
                                                   const Weight& weight, Route heuristic) {
    auto band = tuned_prefill_route(problem, ask.tokens, heuristic);
    if (!band) band = release_prefill_route(problem, weight, ask.tokens, heuristic);
    if (!band || !route_admits(*band, weight, problem.policy)) return std::nullopt;
    if ((band->family == Family::W4a8Mma && heuristic.family == Family::W4a8Mma) ||
        (ask.prefill() && band->family != Family::W4a8Mma &&
         profile_admits_as(*band, ask, heuristic))) {
        return measured_here(*band, "dense-tune-prefill-band");
    }
    return std::nullopt;
}

constexpr NamedAuthority kAutoAuthorities[] = {
    {"nvfp4-half-l2", nvfp4_half_l2},
    {"route-table", route_table_entry},
    {"dense-tune", dense_tune_entry},
};

// ---- rules: the shape-class heuristic -----------------------------------------------------------

// A4 only where the policy allows it, and never at T <= 16, which is where decode and speculative
// verify run.
std::optional<RouteAnswer> w4a4_rule(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (ask.tokens < kPrefillBandMinTokens || !allows_w4a4(weight, problem.policy))
        return std::nullopt;
    const Route r{Family::W4a4Mma, static_cast<std::uint8_t>(
                                       heuristic_w4a4(problem.n, ask.tokens, ask.prefill_band()))};
    if (route_admits(r, weight, problem.policy)) return by_rule(r, "w4a4-rule");
    return std::nullopt;
}

// ggml's vector kernel for speculative verify (2..4 tokens; 2..3 for the K-quants on GA10x and
// consumer Blackwell, 2 for Q5_K / Q6_K on GA10x, vec_rule_max_tokens) of the ggml block formats
// it decodes (vec_rule). It streams each weight row once for every token of the call and runs the
// epilogue in place: on the RTX 5090 ISTA IQ3_S MTP3 it beat the R8 and A16 schedules the dense
// tuner picked there (C1 166 -> 174 tok/s), whose L2-cold timings of one call at a time miss the
// stream of a verify step. The tuner still replaces it where a route beats it by its margin (Muse
// Glimmer 30B Q4_K_M: the rule alone lost C1 by 19 %).
std::optional<RouteAnswer> vec_kernel_rule(const Ask& ask, const Problem& problem,
                                           const Weight& weight) {
    if (vec_rule(weight, problem.policy, ask.tokens)) {
        return by_rule(Route{Family::GgmlVec, 0}, "vec-rule");
    }
    return std::nullopt;
}

// From 17 tokens outside the prefill profile the cost model's route of either activation class
// (cost_route, a8_candidates); the rules below where the device reports no clocks.
std::optional<RouteAnswer> cost_model(const Ask& ask, const Problem& problem,
                                      const Weight& weight) {
    if (ask.prefill_band() || ask.tokens < kPrefillBandMinTokens || problem.qtype == QType::NVFP4)
        return std::nullopt;
    if (const auto r = cost_route(problem, weight, ask.tokens)) {
        return RouteAnswer{*r,
                           Evidence{Evidence::Kind::Ranker, Evidence::Ranker::Cost, "cost-model"}};
    }
    return std::nullopt;
}

// R8 for decode and for the verify of the formats with an R8 codec (r8_call): at one token the
// entry of this board's own decode table (tuned_r8 at distance 0), else the R8 schedule law where
// it answers (law_r8: a counted ranker, "r8-law"), else the entry carried from the nearest
// measured board (within kR8CarryDistance), else the R8 rules (r8_rules_route): measured here,
// then the ranker, then carried (#622).
std::optional<RouteAnswer> r8_schedule(const Ask& ask, const Problem& problem,
                                       const Weight& weight) {
    if (!r8_call(problem, weight, ask.tokens)) return std::nullopt;
    auto hit        = ask.tokens == 1 ? tuned_r8(problem) : std::nullopt;
    const bool here = hit && r8_hit_here(*hit);
    const auto law =
        ask.tokens == 1 && !here
            ? law_r8_before(problem, hit ? std::optional<int>(hit->schedule) : std::nullopt)
            : std::nullopt;
    if (law) hit.reset(); // a carried entry yields to the law
    RouteAnswer answer =
        hit   ? RouteAnswer{Route{Family::R8Mma, static_cast<std::uint8_t>(hit->schedule)},
                          Evidence{}}
        : law ? RouteAnswer{Route{Family::R8Mma, static_cast<std::uint8_t>(*law)},
                            Evidence{Evidence::Kind::Ranker, Evidence::Ranker::Cost, "r8-law"}}
              : by_rule(r8_rules_route(problem, ask.tokens), "r8-rules");
    if (hit) {
        answer.evidence.ranker   = Evidence::Ranker::None;
        answer.evidence.source   = "r8-table";
        // A table of this board's own class is its measurement: distance 0 whatever the facts'
        // small differences (r8_hit_here).
        answer.evidence.distance = here ? 0.0 : hit->distance;
        if (here) {
            answer.evidence.kind = Evidence::Kind::Measured;
        } else {
            answer.evidence.kind  = Evidence::Kind::Carried;
            answer.evidence.donor = std::string(hit->gpu);
        }
    }
    if (route_admits(answer.route, weight, problem.policy)) return answer;
    return std::nullopt;
}

// ggml's matrix kernel for a prefill of the ggml block formats from 17 tokens, where the nearest
// measured board of the instruction set says it pays (mmq_prefill_wins; the gate carries at any
// distance).
std::optional<RouteAnswer> mmq_prefill_gate(const Ask& ask, const Problem& problem,
                                            const Weight& weight) {
    if (ask.tokens < kPrefillBandMinTokens || !mmq_prefill_wins(problem, weight))
        return std::nullopt;
    const measured::GateAnswer gate = mmq_prefill_device_gate();
    Evidence e;
    e.ranker   = Evidence::Ranker::None;
    e.source   = "mmq-prefill-gate";
    e.distance = gate.distance;
    using D    = measured::GateAnswer::Disposition;
    switch (gate.disposition) {
    case D::Measured:
        e.kind = Evidence::Kind::Measured;
        break;
    case D::Carried:
        e.kind = Evidence::Kind::Carried;
        break;
    case D::Incomplete:
        // A quantity unknown on either side: the distance can understate the difference, even at
        // 0 (equal SM counts are not one board), so the answer is not the board's own measure at
        // any distance: a transfer, the donor named.
        e.kind = Evidence::Kind::Transferred;
        break;
    case D::Transferred:
    case D::None:
        e.kind = Evidence::Kind::Transferred;
        break;
    }
    if (gate.donor != nullptr && e.kind != Evidence::Kind::Measured) {
        e.donor = board_label(gate.donor->board);
    }
    return RouteAnswer{Route{Family::GgmlMmq, 0}, std::move(e)};
}

// The block-scaled FP8 tile of a prefill call (#1254, kernel-proposals entry V): the E4M3 MMA at
// twice the BF16 rate, where the register MMA decodes each code to BF16 on the issue path (C1
// long prefill +61 % on the RTX 4060 Ti, +63 % on the 5090, +99 % on the 4090). The speed profile
// (a verify round) keeps the register MMA: its widths were not measured on the tile.
std::optional<RouteAnswer> fp8_block_rule(const Ask& ask, const Problem& problem,
                                          const Weight& weight) {
    if (!ask.prefill() ||
        !fp8_block_a8_admits(problem.qtype, problem.policy, problem.k, ask.tokens))
        return std::nullopt;
    const Route r{Family::Fp8BlockMma, 0};
    if (!route_admits(r, weight, problem.policy)) return std::nullopt;
    return by_rule(r, "fp8-block-rule");
}

// The I8 tile of a call from 17 tokens (i8_route: the cost rule over its tiles).
std::optional<RouteAnswer> i8_rule(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (ask.tokens < kPrefillBandMinTokens) return std::nullopt;
    if (const auto r = i8_route(problem, weight, ask.tokens)) return by_rule(*r, "i8-rule");
    return std::nullopt;
}

// The W4A8 tile from 17 tokens where the policy allows it (w4a8_route: the W4A8 rules' tile, else
// the first schedule that fits the build).
std::optional<RouteAnswer> w4a8_rule(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (ask.tokens < kPrefillBandMinTokens || !allows_w4a8(weight, problem.policy))
        return std::nullopt;
    if (const auto r = w4a8_route(problem, weight, ask.tokens)) {
        if (w4a8_speed_narrow_tile(ask, *r)) return std::nullopt;
        return by_rule(*r, "w4a8-rule");
    }
    return std::nullopt;
}

// Where the BF16 MMA is emulated (Turing), the band between R8 / the vector kernel and W4A8 takes
// ggml's int8 matrix kernel for the formats it reads: the register MMA there runs on the
// emulation, about three times its native cost. With a native MMA the codebook formats' verify of
// several sequences (mmq_verify_rule).
std::optional<RouteAnswer> mmq_verify(const Ask& ask, const Problem& problem,
                                      const Weight& weight) {
    if (mmq_verify_rule(weight, problem.policy, problem.n, ask.tokens, ask.lanes)) {
        return by_rule(Route{Family::GgmlMmq, 0}, "mmq-verify-rule");
    }
    return std::nullopt;
}

// NVFP4 A16 outside the invariant profile stays on the register MMA: against its prefill
// schedule the tiled route loses on the Muse gate/up and synthetic shapes (+11..+20%)
// and wins on the down projection only from T = 2048. A route table may still name it.
// A format with a tiled codec takes it for every prefill-profile call of 17 tokens or more (one
// summation order for all of them) and, outside the profile, where its tiles fill the SMs
// (tiled_speed_pays). The first schedule whose tiles fit the build: the tuned 128x128 everywhere
// but Turing.
std::optional<RouteAnswer> tiled_rule(const Ask& ask, const Problem& problem,
                                      const Weight& weight) {
    if (!(ask.prefill_band() || tiled_speed_pays(problem.n, ask.tokens))) return std::nullopt;
    for (int i = 0; i < tiled_schedule_count(); ++i) {
        const Route r{Family::TiledMma, static_cast<std::uint8_t>(i)};
        if (route_admits(r, weight, problem.policy)) return by_rule(r, "tiled-rule");
    }
    return std::nullopt;
}

// A BF16 weight of few rows in a prefill's call (few_rows_route).
std::optional<RouteAnswer> few_rows_rule(const Ask& ask, const Problem& problem,
                                         const Weight& weight) {
    if (!ask.prefill_band()) return std::nullopt;
    const auto r = few_rows_route(problem, weight, ask.tokens);
    return r ? std::optional(by_rule(*r, "few-rows-rule")) : std::nullopt;
}

// BF16 weights take the staged register MMA (same bytes, operands through shared memory): under
// the prefill profile the first schedule that fits the build, but the register MMA's own tiles over
// a short K, most of which the pipeline spends on its start (rmma_rule: the same sums); outside it
// once its 64x64 tiles cover half the SMs, with the largest tile whose grid still fills them
// (staged_speed_route). Only on the native BF16 MMA: where it is emulated its tiles lost to the
// register MMA, x2.5..4 on Turing (RTX 2080 Ti, BF16 N 1536 K 2048, T 17..1024: 142..1005 us
// against 35..402) and x6..8 on Volta's FP32 FMAs (V100, T 17..128: 942 us against 110).
std::optional<RouteAnswer> staged_rule(const Ask& ask, const Problem& problem,
                                       const Weight& weight) {
    if (!bf16_mma_native()) return std::nullopt;
    if (ask.prefill_band()) {
        if (problem.k < kStagedMinK) return std::nullopt;
        for (int i = 0; i < staged_schedule_count(); ++i) {
            const Route r{Family::StagedMma, static_cast<std::uint8_t>(i)};
            if (route_admits(r, weight, problem.policy)) return by_rule(r, "staged-rule");
        }
        return std::nullopt;
    }
    if (const auto r = staged_speed_route(problem, weight, ask.tokens)) {
        return by_rule(*r, "staged-rule");
    }
    return std::nullopt;
}

// The register MMA's shape-class rules (heuristic_rmma).
std::optional<RouteAnswer> rmma_rule(const Ask& ask, const Problem& problem, const Weight& weight) {
    const Route r{Family::RegisterMma, static_cast<std::uint8_t>(heuristic_rmma(
                                           problem, ask.tokens, ask.prefill_band()))};
    if (route_admits(r, weight, problem.policy)) return by_rule(r, "rmma-rule");
    return std::nullopt;
}

// A register-MMA tile the build does not hold for the call: the narrower tiles the dense tuner
// picks where the BF16 MMA is emulated (m1.n2 and m1.n1 of four row warps: V100 and RTX 2080 Ti,
// BF16 N 1536 K 2048, T 17..2048), then the staged MMA, before the scalar route (V100, gpt-oss
// BF16 attention at T = 79: the scalar route took 7.3 ms a call).
std::optional<RouteAnswer> rmma_narrow_fallback(const Ask&, const Problem& problem,
                                                const Weight& weight) {
    for (const int n_tiles : {2, 1}) {
        const int index = rmma_index(4, 1, 1, n_tiles);
        const Route narrow{Family::RegisterMma, static_cast<std::uint8_t>(index)};
        if (route_admits(narrow, weight, problem.policy)) {
            return by_rule(narrow, "rmma-narrow-fallback");
        }
    }
    return std::nullopt;
}

std::optional<RouteAnswer> staged_fallback(const Ask& ask, const Problem& problem,
                                           const Weight& weight) {
    if (!(ask.prefill_band() || ask.tokens >= kStagedSpeedMinTokens)) return std::nullopt;
    for (int i = 0; i < staged_schedule_count(); ++i) {
        const Route staged{Family::StagedMma, static_cast<std::uint8_t>(i)};
        if (route_admits(staged, weight, problem.policy)) return by_rule(staged, "staged-fallback");
    }
    return std::nullopt;
}

std::optional<RouteAnswer> scalar_fallback(const Ask&, const Problem&, const Weight&) {
    return by_rule(Route{Family::Scalar, 0}, "scalar-fallback");
}

constexpr NamedAuthority kRuleAuthorities[] = {
    {"fp8-block-rule", fp8_block_rule},
    {"w4a4-rule", w4a4_rule},
    {"vec-rule", vec_kernel_rule},
    {"cost-model", cost_model},
    {"r8-rules", r8_schedule}, // "r8-table" / "r8-law" where the table / law answers
    {"mmq-prefill-gate", mmq_prefill_gate},
    {"i8-rule", i8_rule},
    {"w4a8-rule", w4a8_rule},
    {"mmq-verify-rule", mmq_verify},
    {"tiled-rule", tiled_rule},
    {"few-rows-rule", few_rows_rule},
    {"staged-rule", staged_rule},
    {"rmma-rule", rmma_rule},
    {"rmma-narrow-fallback", rmma_narrow_fallback},
    {"staged-fallback", staged_fallback},
    {"scalar-fallback", scalar_fallback},
};

// The answer as the walk under the Ask's policy gives it: the policy, and the answer it demoted.
RouteAnswer under_policy(RouteAnswer answer, const Ask& ask, const RouteAnswer* demoted) {
    answer.evidence.policy = ask.policy;
    if (demoted != nullptr) {
        answer.evidence.demoted_source = demoted->evidence.source;
        answer.evidence.demoted_kind   = demoted->evidence.kind;
    }
    return answer;
}

} // namespace

Evidence::Kind table_evidence_kind(bool lent, double distance) noexcept {
    if (lent) return Evidence::Kind::Borrowed;
    if (distance == 0) return Evidence::Kind::Measured;
    return distance <= measured::kCarryDistance ? Evidence::Kind::Carried
                                                : Evidence::Kind::Transferred;
}

bool profile_admits(Route route, const Ask& ask, const Weight* weight) {
    if (!ask.prefill_band()) return true;
    if (!route_is_token_invariant(route)) return false;
    return !(weight != nullptr && supports(*weight) && tiled_supports(codec_of(*weight)) &&
             route.family != Family::TiledMma);
}

bool profile_admits_as(Route route, const Ask& ask, Route reference) {
    return !ask.prefill() || same_summation(route, reference);
}

// The prefill profile's calls below its band ask for the band's first width (prefill_route_tokens).
static std::int32_t asked_tokens(Profile profile, std::int32_t tokens) {
    return profile == Profile::Prefill ? std::max(tokens, kPrefillBandMinTokens) : tokens;
}

std::optional<RouteAnswer> untimed_relative(const Ask& ask, const Problem& problem,
                                            const Weight& weight, std::optional<Route> ruled) {
    if (ask.policy != RoutePolicy::Relative) return std::nullopt;
    if (ruled) {
        if (round_tiles() == RoundTiles::On) return std::nullopt;
        if (ask.tokens <= kRingContestedTokens)
            return rank_small_ring(ask, problem, weight, *ruled);
        if (!rank_short_ring(ask, problem, weight, *ruled)) return std::nullopt;
    }
    auto answer = scored_answer(ask, problem, weight);
    if (!answer) return std::nullopt;
    if (ruled) {
        if (!short_ring_alternative(answer->route, ask, problem, weight)) return std::nullopt;
    } else if (const auto ring = narrow_ring(ask, problem, weight, answer->route)) {
        return by_rule(*ring, "ring-depth-rule");
    } else if (const auto stream = streaming_ring(ask, problem, weight, answer->route)) {
        return by_rule(*stream, "ring-stream-rule");
    }
    return answer;
}

Ask resolve_ask(std::int32_t tokens, bool prefill) {
    const Profile profile = invariant_routes_active() ? Profile::Invariant
                            : prefill                 ? Profile::Prefill
                                                      : Profile::Speed;
    return Ask{profile, asked_tokens(profile, tokens), ops::round_lanes(), ops::route_policy()};
}

Ask ask_below_profiles(std::int32_t tokens, bool prefill) {
    const Profile profile = prefill ? Profile::Prefill : Profile::Speed;
    return Ask{profile, asked_tokens(profile, tokens), ops::round_lanes(), ops::route_policy()};
}

std::span<const NamedAuthority> select_authorities() noexcept { return kSelectAuthorities; }

std::span<const NamedAuthority> auto_authorities() noexcept { return kAutoAuthorities; }

std::span<const NamedAuthority> rule_authorities() noexcept { return kRuleAuthorities; }

RouteAnswer invariant_a16_answer(const Problem& problem, const Weight& weight,
                                 std::int32_t tokens) {
    const Route r{Family::RegisterMma,
                  static_cast<std::uint8_t>(invariant_rmma(problem.k, tokens))};
    if (!route_admits(r, weight, problem.policy)) {
        return by_rule(Route{Family::Scalar, 0}, "invariant-profile");
    }
    // NVFP4 wide calls: the tiled kernel sums in the register MMA's order (the same bytes).
    if (const auto t =
            nvfp4_tiled_route(problem, weight, rmma_schedule_info(r.schedule).warps_k, tokens)) {
        return by_rule(*t, "invariant-profile");
    }
    return by_rule(r, "invariant-profile");
}

RouteAnswer heuristic_answer(const Ask& ask, const Problem& problem, const Weight& weight) {
    for (const NamedAuthority& a : kRuleAuthorities) {
        if (auto answer = a.answer(ask, problem, weight)) {
            return under_policy(std::move(*answer), ask, nullptr);
        }
    }
    return under_policy(by_rule(Route{Family::Scalar, 0}, "scalar-fallback"), ask, nullptr);
}

// The one place the precedence over evidence applies (route_authorities.h): under Legacy the first
// answer wins; under Evidence a Borrowed or Transferred answer of the auto list yields to what
// follows it, and stands only where the ranker has no candidate (the scalar fallback) or at the
// MMQ boundary the ranker cannot price (keeps_mmq_boundary). No authority of the auto list answers
// Predicted (the analyzer's lists answer in the select list).
RouteAnswer auto_answer(const Ask& ask, const Problem& problem, const Weight& weight) {
    const Ask asked = nvfp4_promoted(ask, problem, weight);
    std::optional<RouteAnswer> demoted;
    for (const NamedAuthority& a : kAutoAuthorities) {
        auto answer = a.answer(asked, problem, weight);
        if (!answer) continue;
        if (!policy_demotes(asked.policy, answer->evidence.kind)) {
            return under_policy(std::move(*answer), asked, demoted ? &*demoted : nullptr);
        }
        if (!demoted) demoted = std::move(answer);
    }
    RouteAnswer answer = heuristic_answer(asked, problem, weight);
    if (auto band = dense_tune_prefill_band(asked, problem, weight, answer.route)) {
        return under_policy(std::move(*band), asked, demoted ? &*demoted : nullptr);
    }
    if (demoted && (answer.evidence.source == "scalar-fallback" ||
                    keeps_mmq_boundary(demoted->route, answer.route, asked.tokens))) {
        return under_policy(std::move(*demoted), asked, nullptr);
    }
    return under_policy(std::move(answer), asked, demoted ? &*demoted : nullptr);
}

// The dense tuner's cache has no policy or shortlist in its key: the widths written to it do not
// depend on them.
static Ask without_isolated_overrides(Ask ask) {
    if (ask.policy == RoutePolicy::Relative || ask.policy == RoutePolicy::Shortlist) {
        ask.policy = RoutePolicy::Evidence;
    }
    return ask;
}

// A round of several sequences (mmq_verify_rule reads any lane count but 1 as one).
constexpr int kSeveralLanes = 2;

bool answered_before_tuner(const Problem& problem, const Weight& weight, std::int32_t tokens,
                           bool prefill, Route ranked) {
    const Ask asked = nvfp4_promoted(
        without_isolated_overrides(ask_below_profiles(tokens, prefill)), problem, weight);
    // The rules of the ring tile and the wide one and the analyzer's list answer in the select
    // list, ahead of the tuner's entry: their widths are not timed.
    if (ring_prefill(asked, problem, weight) || wide_prefill(asked, problem, weight) ||
        ring_verify(asked, problem, weight) || analyzer_entry(asked, problem, weight)) {
        return true;
    }
    // auto_answer's order: the half-L2 rule, then the table, then the tuner's entry.
    if (nvfp4_half_l2(asked, problem, weight)) return true;
    // With a native BF16 MMA the MMQ verify rule is measured end to end at rounds of several
    // sequences, where an isolated timing favours the register MMA; the dispatch reads the tuner's
    // entry before the rule and the entry has no lanes key, so a width the rule holds for such a
    // round stays untimed whatever the lanes of the call that tunes (none outside a round,
    // ops::round_lanes). A round of one sequence then loses the tuning of those widths. Where the
    // MMA is emulated (Turing, Volta) the rule reads no lanes and the tuner times against it
    // (replaceable; on Volta where volta_fixed_route does not route the width).
    if (bf16_mma_native() &&
        mmq_verify_rule(weight, problem.policy, problem.n, tokens, kSeveralLanes)) {
        return true;
    }
    const auto table = route_table_entry(asked, problem, weight);
    if (!table) return false;
    return !policy_demotes(asked.policy, table->evidence.kind) || ranked.family == Family::Scalar ||
           keeps_mmq_boundary(table->route, ranked, tokens);
}

bool dense_tuned_here(const Ask& ask, const Problem& problem, const Weight& weight) {
    return tuned_dense_route(problem, ask.tokens).has_value() &&
           dense_tune_entry(ask, problem, weight).has_value();
}

RouteAnswer ranker_answer(const Ask& ask, const Problem& problem, const Weight& weight) {
    const Ask asked = nvfp4_promoted(ask, problem, weight);
    if (auto answer = nvfp4_half_l2(asked, problem, weight)) {
        return under_policy(std::move(*answer), asked, nullptr);
    }
    return heuristic_answer(asked, problem, weight);
}

static RouteAnswer select_for_ask(const Ask& ask, const Problem& problem, const Weight& weight) {
    for (const NamedAuthority& a : kSelectAuthorities) {
        if (auto answer = a.answer(ask, problem, weight)) {
            return under_policy(std::move(*answer), ask, nullptr);
        }
    }
    return auto_answer(ask, problem, weight);
}

RouteAnswer select_answer(const Problem& problem, const Weight& weight, std::int32_t tokens,
                          bool prefill) {
    return select_for_ask(resolve_ask(tokens, prefill), problem, weight);
}

Route evidence_route(const Ask& ask, const Problem& problem, const Weight& weight) {
    return select_for_ask(without_isolated_overrides(ask), problem, weight).route;
}

static CallLayout ordinary_layout(const Problem& problem, std::int32_t tokens,
                                  std::optional<std::size_t> workspace_free) {
    return {.ldx            = problem.k,
            .tokens         = tokens,
            .rows           = problem.n,
            .epilogue       = problem.epilogue,
            .workspace_free = workspace_free};
}

RouteAnswer select_launch_answer(const Problem& problem, const Weight& weight, bool prefill,
                                 const CallLayout& call) {
    auto ask                 = resolve_ask(call.tokens, prefill);
    auto answer              = select_for_ask(ask, problem, weight);
    const auto source        = answer.evidence.source;
    const auto predicts_ring = [](std::string_view authority) {
        return authority == "ring-depth-rule" || authority == "ring-stream-rule";
    };
    bool predicted_ring = predicts_ring(source);
    if (source != "shortlist" && source != "relative" && !predicted_ring && source != "duel" &&
        source != "round-tiles") {
        return answer;
    }

    const auto launches = [&](Route r) {
        if (workspace_free_route(r, problem, weight, call.tokens, prefill,
                                 call.workspace_free.has_value()) != r)
            return false;
        const auto actual = resolve_route(r, weight, call);
        if (actual.reason != Demotion::None || actual.executed != r) return false;
        // R8's in-CTA and prequantized forms share a schedule name. Compare to the
        // preparation that the ranking and the shortlist priced with the ordinary arena.
        const auto capacity = workspace_capacity_bytes(problem, &weight, call.tokens, call.tokens);
        const auto priced =
            resolve_route(r, weight, ordinary_layout(problem, call.tokens, capacity));
        return actual.r8_prequantized == priced.r8_prequantized &&
               actual.group_sums == priced.group_sums;
    };
    // With fewer signal bytes launch_pass uses a separate quantizer with
    // the same arithmetic. This scratch choice must not change the route.
    if (launches(answer.route)) return answer;
    // A duel can confirm the prediction or move a different incumbent. Only
    // the same predicted tile carries its scored fallback to this call.
    if (source == "duel" && answer.route.family == Family::RingMma) {
        const auto ruled = ring_verify_route(problem, weight, ask.tokens);
        const auto prior = untimed_relative(ask, problem, weight, ruled);
        predicted_ring =
            prior && prior->route == answer.route && predicts_ring(prior->evidence.source);
    }
    // A small arena or a strided call can lose the tile and still run the scored choice.
    if (predicted_ring) {
        auto scored = scored_answer(ask, problem, weight);
        if (scored && launches(scored->route))
            return under_policy(std::move(*scored), ask, nullptr);
    }

    const auto policy      = ask.policy;
    ask.policy             = RoutePolicy::Evidence;
    answer                 = select_for_ask(ask, problem, weight);
    answer.evidence.policy = policy;
    return answer;
}

RouteAnswer select_launch_answer(const Problem& problem, const Weight& weight, std::int32_t tokens,
                                 bool prefill, std::optional<std::size_t> workspace_free) {
    return select_launch_answer(problem, weight, prefill,
                                ordinary_layout(problem, tokens, workspace_free));
}

static Launch launched(const RouteAnswer& answer, const Problem& problem, const Weight& weight,
                       bool prefill, const CallLayout& call) {
    const Route route = workspace_free_route(answer.route, problem, weight, call.tokens, prefill,
                                             call.workspace_free.has_value());
    return {answer, resolve_route(route, weight, call).executed};
}

Launch launch_answer(const Problem& problem, const Weight& weight, bool prefill,
                     const CallLayout& call) {
    return launched(select_launch_answer(problem, weight, prefill, call), problem, weight, prefill,
                    call);
}

std::optional<std::array<Launch, 2>> gated_pair_launches(Family family, const PairHalf& gate,
                                                         const PairHalf& up, bool prefill,
                                                         CallLayout call) {
    std::array<Launch, 2> halves;
    for (std::size_t i = 0; i < halves.size(); ++i) {
        const PairHalf& h = i == 0 ? gate : up;
        if (!route_admits({family, 0}, *h.weight, h.policy)) return std::nullopt;
        const Problem alone{h.weight->qtype, h.policy, call.rows, h.weight->k, Epilogue::Store};
        call.row_begin      = h.row;
        call.workspace_free = workspace_capacity_bytes(alone, h.weight, call.tokens, call.tokens);
        halves[i]           = launch_answer(alone, *h.weight, prefill, call);
        if (halves[i].executed.family == family) continue;
        // The rounds gave the half the tile, by their times with the pair's halves on it or by
        // the pin: the pair leaves it there. Where no round gives the tile the walk has the half.
        if (halves[i].executed.family == Family::RingMma && round_tiles() != RoundTiles::Off) {
            return std::nullopt;
        }
        const Ask walk = without_isolated_overrides(resolve_ask(call.tokens, prefill));
        halves[i] =
            launched(select_for_ask(walk, alone, *h.weight), alone, *h.weight, prefill, call);
        if (halves[i].executed.family != family) return std::nullopt;
    }
    return halves;
}

Route select_route(const Problem& problem, const Weight& weight, std::int32_t tokens,
                   bool prefill) {
    return select_answer(problem, weight, tokens, prefill).route;
}

Route auto_route(const Problem& problem, const Weight& weight, std::int32_t tokens, bool prefill) {
    return auto_answer(ask_below_profiles(tokens, prefill), problem, weight).route;
}

Route heuristic_route(const Problem& problem, const Weight& weight, std::int32_t tokens,
                      bool prefill) {
    return heuristic_answer(ask_below_profiles(tokens, prefill), problem, weight).route;
}

std::string evidence_text(const Evidence& e) {
    std::string out =
        "authority=" + std::string(e.source) + " evidence=" + evidence_kind_name(e.kind);
    if (!e.donor.empty()) {
        // Locale-independent: std::to_chars, three decimals.
        char digits[64];
        const auto end =
            std::to_chars(digits, digits + sizeof(digits), e.distance, std::chars_format::fixed, 3);
        out += " donor=" + e.donor + " d=" + std::string(digits, end.ptr);
    }
    // Legacy adds nothing: its lines read as they did before the policy existed.
    if (e.policy != RoutePolicy::Legacy)
        out += std::string(" policy=") + route_policy_name(e.policy);
    if (!e.demoted_source.empty()) {
        out +=
            " demoted=" + std::string(e.demoted_source) + ":" + evidence_kind_name(e.demoted_kind);
    }
    return out;
}

std::string evidence_columns(const Evidence& e) {
    return std::string(e.source) + ',' + evidence_kind_name(e.kind);
}

std::optional<Route> analyzer_walk(std::span<const Route> ranked, const Ask& ask,
                                   const Problem& problem, const Weight& weight) {
    for (const Route r : ranked) {
        if (r.family == Family::R8Mma &&
            r8_call_refusal(problem, weight, ask.tokens) == R8CallRefusal::DecodeFit) {
            continue;
        }
        if (route_admits(r, weight, problem.policy) && profile_admits(r, ask, &weight)) return r;
    }
    return std::nullopt;
}

} // namespace ninferno::ops::detail::generic
