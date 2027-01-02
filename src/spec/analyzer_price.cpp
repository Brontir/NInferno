#include "spec/analyzer_price.h"

#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/machine_facts.h"
#include "core/weight_view.h"
#include "models/common/weight_use.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/segmented_projection.h"
#include "ninferno/types.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/route_analyzer.h"
#include "ops/generic/route_query.h"
#include "spec/round_cost.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace ninferno::spec {
namespace {

namespace generic = ops::detail::generic;
namespace ra      = ops::route_analyzer;

static_assert(kControlRows == ops::kSegmentedFusedControlMaxTokens);

// The card's board as the dispatch reads it: a class of no device of this process, whose duels are
// that device's. By its PCI id, as the ranker knows the boards it was fitted on (their chip and
// SMs): one known by its numbers alone gets another route on an RTX 40 in seven calls of ten. An id
// the table has no row of leaves the numbers.
DeviceClass board_of(const CardRates& card) {
    BoardClassSpec spec{.pci_device_id = card.pci_device_id,
                        .major         = card.compute_capability / 10,
                        .minor         = card.compute_capability % 10,
                        .sms           = card.sms};
    if (card.pci_device_id == 0 || find_gpu_facts(card.pci_device_id) == nullptr) {
        constexpr int kBusBits = 256; // of a rate the card gives whole
        spec.driver            = BoardDriverView{
                       .l2_bytes         = static_cast<std::size_t>(card.l2_bytes),
                       .sm_clock_khz     = static_cast<int>(card.clock_hz * 1e-3),
                       .memory_clock_khz = static_cast<int>(card.dram_bytes_per_s / (kBusBits / 4) * 1e-3),
                       .memory_bus_bits  = kBusBits};
    }
    auto board   = board_class(spec);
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
    using Asked =
        std::tuple<std::uint32_t, int, int, double, double, double, QType, ops::LinearPolicy,
                   generic::Epilogue, std::int32_t, std::int32_t, std::int32_t>;
    static std::mutex mutex;
    static std::map<Asked, std::optional<generic::Route>> answers;
    const Asked asked{card.pci_device_id,
                      card.compute_capability,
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
// where it takes the matrix (ring_k) and the call (ring_dispatched), else under the exact profile
// the register MMA's one schedule, else the selector's. Under that profile the grouped kernels of a
// bank of experts (`expert`) run that schedule whatever the ring takes (ops/moe invariant_plan).
std::optional<generic::Route> dispatched_route(const CardRates& card,
                                               const generic::Problem& problem, std::int32_t tokens,
                                               bool expert) {
    const auto device = board_of(card);
    const ScopedDeviceClass board(device);
    const bool exact = card.activations == ActivationMode::Exact;
    const ops::ScopedInvariantRoutes profile(exact);
    // Without MMA instructions both stages of a bank of experts run R8's first schedule in decode
    // (ops/moe gate_up_r8_rule, down_r8_rule).
    if (expert && !exact && card.compute_capability < 75 && generic::r8_supports(problem.qtype)) {
        return generic::Route{generic::Family::R8Mma, 0};
    }
    for (int schedule = 0; schedule < generic::kRingSchedules && !(exact && expert); ++schedule) {
        if (generic::ring_supports(problem.qtype) && generic::ring_k(problem.k) &&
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

// The time of the cheapest route ranked for a call that `policy` admits: without eight-bit
// activations the register MMA's alone. The order is the ranking's whatever law gives the time
// (Settings::queue_law). 0 where none has a price.
double cheapest_ns(const ra::Card& board, const ra::Call& call, ops::LinearPolicy policy,
                   const ra::Settings& settings) {
    for (const ra::Priced& p : ra::rank(board, call, settings)) {
        const auto route = generic::parse_route(p.route);
        if (ops::allows_a8(policy) || (route && route->family == generic::Family::RegisterMma)) {
            return ra::price_ns(board, call, p.route, settings).value_or(p.ns);
        }
    }
    return 0.0;
}

// A call of a `format` matrix as a round's graph launches it, at the activations the run's kernels
// keep, 0 where the analyzer holds no facts of the format's kernels: the route the
// dispatch gives it, and no more than the cheapest the analyzer ranks. The dispatch judges by what
// it has measured of the kernels where the analyzer counts them, so where it prefers a route the
// price puts above another, the price of that route is what is off (RTX 3060, Qwen3.8 27B
// UD-IQ2_XXS: a plain step priced 32.9 ms by its routes and 27 by the cheapest, 25.3 measured).
double kernel_ns(const CardRates& card, const LinearGroup& group, QType format, std::int32_t rows) {
    auto board = ra::card_of(card.compute_capability, card.sms, card.clock_hz * 1e-6,
                             card.dram_bytes_per_s * 1e-9);
    if (!board) { return 0.0; }
    // By it the passes of a 16-bit call go in one launch (ring_batch_passes).
    board->l2 = card.l2_bytes;
    // The mix's own kernels, where the analyzer counts them (Volta's); on the other boards a side
    // is priced as the call of its shape.
    if (group.mix != MixPart::None) {
        const auto side = group.mix == MixPart::Down ? ra::MixSide::Down : ra::MixSide::Up;
        if (const auto ns =
                ra::mix_ns(*board, side, format, std::int32_t(group.n), std::int32_t(group.k), rows,
                           ra::Settings{.launch = ra::LaunchMode::Graph})) {
            return *ns;
        }
    }
    const auto epilogue = group.halves ? generic::Epilogue::SwiGlu : generic::Epilogue::Store;
    const ra::Call call{format, epilogue, std::int32_t(group.n), std::int32_t(group.k), rows};
    const auto policy = models::effective_policy(
        group.a16 ? ops::LinearPolicy::A16Only : ops::LinearPolicy::AllowA8, card.activations);
    const ra::Settings settings{.launch    = ra::LaunchMode::Graph,
                                .mmq_apart = card.compute_capability < 80, // a round on Turing
                                .queue_law = true};
    try {
        // The exact profile's kernels and those of Volta's experts are fixed, not chosen by speed.
        const bool chosen = card.activations != ActivationMode::Exact &&
                            !(group.expert && card.compute_capability < 75);
        const double cheapest = chosen ? cheapest_ns(*board, call, policy, settings) : 0.0;
        const generic::Problem problem{format, policy, call.n, call.k, call.epilogue};
        if (const auto route = dispatched_route(card, problem, rows, group.expert)) {
            if (const auto ns = ra::price_ns(*board, call, generic::route_name(*route), settings)) {
                return cheapest > 0 ? std::min(*ns, cheapest) : *ns;
            }
        }
        return cheapest;
    } catch (const std::exception&) { return 0.0; }
}

double bytes_a_value(QType format) {
    constexpr std::array<std::uint64_t, 2> kMatrix{1024, 1024}; // whole groups of every format
    return double(weight_geometry(format, default_weight_layout(format), kMatrix).bytes) /
           double(kMatrix[0] * kMatrix[1]);
}

// The formats by how near they are to `format`: those of its layout first (its planes, and so its
// decoder, are theirs), then by the bytes a value takes.
std::vector<QType> nearest_formats(QType format) {
    std::vector<std::tuple<bool, double, QType>> far;
    for (const FormatFacts& f : kFormatFacts) {
        if (f.q == format || !f.codec) { continue; }
        far.emplace_back(default_weight_layout(f.q) != default_weight_layout(format),
                         std::abs(std::log(bytes_a_value(f.q) / bytes_a_value(format))), f.q);
    }
    std::sort(far.begin(), far.end());
    std::vector<QType> out;
    for (const auto& [other_layout, distance, q] : far) { out.push_back(q); }
    return out;
}

// The analyzer puts the kernels of a zero point every 64 values in the right order, but its time
// for them is no step's (DECISIONS 516). Groups of 32 had the same fault until the queue law was
// scored on them (497): by their own price the rounds of seven boards are 16 % too dear to 15 % too
// cheap, by that of a zero point every 128 up to 50 % too dear.
constexpr bool only_ranked(QType format) { return format == QType::U4_G64_ZP_FP16; }

// A matrix's time over `rows` rows. A format the analyzer has no time of (only_ranked, and those
// without facts of their kernels: the three-bit integers, the ternary ones, ...) takes the time of
// the nearest that has one, by the bytes they read: without a price of every matrix no step has
// one, and a model decodes plainly from two requests on. A format without int8
// kernels (the ternary ones) takes the 16-bit time of its neighbor.
double call_ns(const CardRates& card, const LinearGroup& group, std::int32_t rows) {
    const auto q        = format_of_facts(group.format);
    constexpr auto most = std::int64_t(std::numeric_limits<std::int32_t>::max());
    if (!q || group.n < 1 || group.k < 1 || group.n > most || group.k > most || rows < 1) {
        return 0.0;
    }
    // The analyzer counts the kernels of an MXFP4 matrix, not the experts' own (the int8 tier or
    // the block-scaled MMA, ops/moe): by them the rounds of gpt-oss under load came out 18 to 38 %
    // too dear. The law reads such a bank at the memory's rate.
    if (group.expert && *q == QType::MXFP4) { return 0.0; }
    if (!only_ranked(*q)) {
        if (const double ns = kernel_ns(card, group, *q, rows); ns > 0) { return ns; }
    }
    if (!format_facts(*q).codec) { return 0.0; }
    LinearGroup as = group;
    as.a16         = group.a16 || !format_facts(*q).int8_input;
    for (const QType near : nearest_formats(*q)) {
        if (only_ranked(near)) { continue; }
        if (const double ns = kernel_ns(card, as, near, rows); ns > 0) {
            return ns * bytes_a_value(*q) / bytes_a_value(near);
        }
    }
    return 0.0;
}

} // namespace

void register_analyzer_linear_price() { set_linear_price(call_ns); }

} // namespace ninferno::spec
