#include "spec/analyzer_price.h"

#include "core/device_class.h"
#include "models/common/weight_use.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/types.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/route_analyzer.h"
#include "ops/generic/route_query.h"
#include "spec/round_cost.h"

#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>

namespace ninferno::spec {
namespace {

namespace generic = ops::detail::generic;
namespace ra      = ops::route_analyzer;

// The card's board as the dispatch reads it: a class of no device of this process, whose duels are
// that device's.
DeviceClass board_of(const CardRates& card) {
    constexpr int kBusBits = 256; // of a rate the card gives whole
    auto board             = board_class(
        {.major  = card.compute_capability / 10,
                     .minor  = card.compute_capability % 10,
                     .sms    = card.sms,
                     .driver = BoardDriverView{
                         .l2_bytes         = static_cast<std::size_t>(card.l2_bytes),
                         .sm_clock_khz     = static_cast<int>(card.clock_hz * 1e-3),
                         .memory_clock_khz = static_cast<int>(card.dram_bytes_per_s / (kBusBits / 4) * 1e-3),
                         .memory_bus_bits  = kBusBits}});
    board.device = -1;
    return board;
}

// The selector's route (route_query). A question takes it a millisecond, and a start prices up to
// 64 widths of every linear several times over: each is asked once, past eight tokens for the
// tile's whole eight columns.
std::optional<generic::Route> selected_route(const CardRates& card, const DeviceClass& board,
                                             const generic::Problem& problem, std::int32_t tokens) {
    constexpr std::int32_t kTile = 8;
    if (tokens > kTile) { tokens = (tokens + kTile - 1) / kTile * kTile; }
    using Asked = std::tuple<int, int, double, double, double, QType, ops::LinearPolicy,
                             generic::Epilogue, std::int32_t, std::int32_t, std::int32_t>;
    static std::mutex mutex;
    static std::map<Asked, std::optional<generic::Route>> answers;
    const Asked asked{card.compute_capability,
                      card.sms,
                      card.clock_hz,
                      card.dram_bytes_per_s,
                      static_cast<double>(card.l2_bytes),
                      problem.qtype,
                      problem.policy,
                      problem.epilogue,
                      problem.n,
                      problem.k,
                      tokens};
    const std::lock_guard lock(mutex);
    if (const auto at = answers.find(asked); at != answers.end()) { return at->second; }
    return answers[asked] = generic::route_query(board, problem.qtype, problem.policy,
                                                 problem.epilogue, problem.n, problem.k, tokens);
}

// The route the dispatch gives a call on the card's board, asked of its own rules: the ring tile's
// where it takes the call (ring_dispatched), else under the exact profile the register MMA's one
// schedule, else the selector's.
std::optional<generic::Route>
dispatched_route(const CardRates& card, const generic::Problem& problem, std::int32_t tokens) {
    const auto device = board_of(card);
    const ScopedDeviceClass board(device);
    const bool exact = card.activations == ActivationMode::Exact;
    const ops::ScopedInvariantRoutes profile(exact);
    for (int schedule = 0; schedule < generic::kRingSchedules; ++schedule) {
        if (generic::ring_supports(problem.qtype) &&
            generic::ring_dispatched(schedule, problem, tokens)) {
            return generic::Route{generic::Family::RingMma, static_cast<std::uint8_t>(schedule)};
        }
    }
    if (exact) {
        return generic::Route{
            generic::Family::RegisterMma,
            static_cast<std::uint8_t>(generic::invariant_rmma(problem.k, tokens))};
    }
    return selected_route(card, device, problem, tokens);
}

// The cheapest route ranked for a call that `policy` admits: without eight-bit activations the
// register MMA's alone.
double cheapest_ns(const ra::Card& board, const ra::Call& call, ops::LinearPolicy policy,
                   const ra::Settings& settings) {
    for (const ra::Priced& p : ra::rank(board, call, settings)) {
        const auto route = generic::parse_route(p.route);
        if (ops::allows_a8(policy) || (route && route->family == generic::Family::RegisterMma)) {
            return p.ns;
        }
    }
    return 0.0;
}

} // namespace

void register_analyzer_linear_price(bool ring) {
    // A call as the rounds of the facts ran it: before the tile, at the recorded activations. As a
    // round of `today` does: on the route the dispatch gives it at the run's own.
    const auto price = [ring](const CardRates& card, const LinearGroup& group, std::int32_t tokens,
                              bool today, const ra::Settings& settings) -> double {
        const auto q        = format_of_facts(group.format);
        constexpr auto most = std::int64_t(std::numeric_limits<std::int32_t>::max());
        if (!q || group.n < 1 || group.k < 1 || group.n > most || group.k > most || tokens < 1) {
            return 0.0;
        }
        const auto board = ra::card_of(card.compute_capability, card.sms, card.clock_hz * 1e-6,
                                       card.dram_bytes_per_s * 1e-9);
        if (!board) { return 0.0; }
        const ra::Call call{*q, generic::Epilogue::Store, std::int32_t(group.n),
                            std::int32_t(group.k), tokens};
        // The price of an engine before the tile stays as its sweeps were judged: eight bits for
        // every linear, a head's second read held by the whole rest of a row.
        const auto recorded =
            ring && group.a16 ? ops::LinearPolicy::A16Only : ops::LinearPolicy::AllowA8;
        try {
            if (!today) { return cheapest_ns(*board, call, recorded, settings); }
            auto parts        = settings;
            parts.mmq_apart   = card.compute_capability < 80; // a round on Turing (Settings)
            const auto policy = models::effective_policy(recorded, card.activations);
            const generic::Problem problem{*q, policy, call.n, call.k, call.epilogue};
            if (const auto route = dispatched_route(card, problem, tokens)) {
                if (const auto ns =
                        ra::price_ns(*board, call, generic::route_name(*route), parts)) {
                    return *ns;
                }
            }
            return cheapest_ns(*board, call, policy, parts);
        } catch (const std::exception&) { return 0.0; }
    };
    if (!ring) {
        set_linear_price(
            [price](const CardRates& card, const LinearGroup& group, std::int32_t tokens) {
                return price(card, group, tokens, false, {});
            },
            1.0);
        return;
    }
    // To kPricedVerifyRows the price is the facts': the curve anchors there (verify_dense_cost) at
    // the routes of their rounds.
    set_linear_price(
        [price](const CardRates& card, const LinearGroup& group, std::int32_t tokens) {
            return price(card, group, tokens, tokens > kPricedVerifyRows, {});
        },
        kRowRestShare,
        [price](const CardRates& card, const LinearGroup& group, std::int32_t tokens) {
            return price(card, group, tokens, true, {.launch = ra::LaunchMode::Graph});
        });
}

} // namespace ninferno::spec
