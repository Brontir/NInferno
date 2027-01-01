// Compare with the launch resolver across board, width, epilogue, policy and memory changes.
#include "ninferno/ops/prefill_routes.h"
#include "ops/route_pins.h"
#include "ops/generic/execution_analysis.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

namespace {
using namespace ninferno;
namespace a = ops::route_analyzer;
namespace g = ops::detail::generic;

int failures = 0;

void check(bool ok, std::string_view what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

DeviceClass board(unsigned pci) {
    const auto& row = *find_gpu_facts(pci);
    return board_class(
        {.pci_device_id = pci, .major = row.major, .minor = row.minor, .sms = row.sms});
}

void compare() {
    const ops::ScopedRoundLanes outer(2);
    int checked = 0, mismatches = 0, demotions = 0;
    for (auto pci : {0x1E07, 0x2204, 0x2782, 0x2B85, 0x1DBA}) {
        const auto d = board(pci);
        for (auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
            for (auto ep : {g::Epilogue::Store, g::Epilogue::SwiGlu, g::Epilogue::AddResidual}) {
                for (int t : {1, 9, 16, 24, 32, 64}) {
                    a::ExecutionQuery q{{QType::GGML_Q4_K, ep, 4096, 4096, t}, policy};
                    q.lanes       = t == 1 ? 1 : t == 9 ? 3 : t == 64 ? 0 : 4;
                    q.prefill     = t == 64;
                    q.parent_rows = 12288;
                    for (auto bytes : std::array{q.workspace_free, std::optional<std::size_t>(0),
                                                 std::optional<std::size_t>()}) {
                        q.workspace_free = bytes;
                        const auto result =
                            a::analyze_execution(d, q, {.launch = a::LaunchMode::Graph});
                        check(ops::round_lanes() == 2, "query restores outer scope");
                        const ops::ScopedRoundLanes scoped(q.lanes);
                        const auto ref = g::resolved_route_query(d, q.call.qtype, policy, ep, 4096,
                                                                 4096, t, bytes, q.prefill, 12288);
                        check(ref && result.execution, "supported projection");
                        if (!ref || !result.execution) continue;
                        const auto& ran = result.execution->resolved;
                        check(ran.asked == ref->asked && ran.executed == ref->executed &&
                                  ran.reason == ref->reason &&
                                  ran.r8_prequantized == ref->r8_prequantized &&
                                  ran.group_sums == ref->group_sums,
                              "same launch and variant as resolver");
                        ++checked;
                        if (!(ran.asked == ran.executed)) ++demotions;
                        if (result.rank_first &&
                            result.rank_first->route != g::route_name(ran.executed)) {
                            ++mismatches;
                        }
                        check(result.cost.ns.has_value() == result.reason.empty(),
                              "missing price explained");
                        if (result.cost.source == a::PriceSource::Analyzer) {
                            check(result.cost.ns ==
                                      a::price_ns(*result.device.card, q.call,
                                                  g::route_name(ran.executed),
                                                  {.launch      = a::LaunchMode::Graph,
                                                   .mmq_columns = result.cost.mmq_columns}),
                                  "price follows the resolved route");
                        }
                        if (result.cost.source == a::PriceSource::Selector) {
                            check(result.execution->cost_seconds &&
                                      *result.execution->cost_seconds * 1e9 == result.cost.ns,
                                  "selector estimate on the same schedule");
                        }
                    }
                }
            }
        }
    }
    check(checked == 540 && mismatches && demotions,
          "exercise both rank and workspace divergences");
}

void finite_w4a8() {
    // The evidence walk's W4A8 launch of this call is the subject: where the build ranks the
    // board (the relative policy on its own architecture) another route may take it, and the ring
    // tile takes the width of a format it has a codec for.
    const ops::ScopedRoutePolicy walk(RoutePolicy::Evidence);
    const auto d = board(0x2782);
    for (auto mode : {a::LaunchMode::Graph, a::LaunchMode::Stream}) {
        const a::Settings settings{.launch = mode};
        a::ExecutionQuery q{{QType::Q5_G64_FP16, g::Epilogue::Store, 4096, 4096, 24}};
        q.finite_launch = true;
        const auto base = a::analyze_execution(d, q, settings);
        check(base.execution && base.w4a8_finite_wave && base.finite_launch_ns &&
                  base.execution->workspace_bytes > 0 && base.finite_launch_ns != base.cost.ns,
              "standalone W4A8 has an independent wave estimate");
        if (!base.execution || !base.execution->workspace_bytes) continue;
        const auto ran      = base.execution->resolved.executed;
        const auto required = base.execution->workspace_bytes;
        check(ran.family == g::Family::W4a8Mma, "test covers the W4A8 launch");
        q.compare   = true;
        auto active = q, whole = q, exact = q, trace = q;
        active.lanes         = 4;
        whole.parent_rows    = q.call.n;
        exact.workspace_free = required;
        trace.parent_rows    = q.call.n;
        trace.workspace_free = required;
        trace.lanes          = 1;
        for (auto query : {q, active, whole, exact, trace}) {
            const auto trial = a::analyze_execution(d, query, settings);
            check(trial.execution && trial.execution->resolved.executed == ran &&
                      trial.w4a8_finite_wave && trial.finite_launch_ns == base.finite_launch_ns,
                  "equivalent full-matrix launches have the same W4A8 price");
            query.finite_launch = false;
            const auto control  = a::analyze_execution(d, query, settings);
            check(!control.w4a8_finite_wave && !control.finite_launch_ns &&
                      control.alternatives.size() == trial.alternatives.size(),
                  "finite estimate is opt-in and preserves the candidate set");
            bool found = false;
            for (std::size_t i = 0;
                 i < trial.alternatives.size() && i < control.alternatives.size(); ++i) {
                const auto& row    = trial.alternatives[i];
                const auto& before = control.alternatives[i];
                check(row.route == before.route &&
                          row.residency.has_value() == before.residency.has_value(),
                      "finite launch preserves the comparison residency scope");
                if (row.route != g::route_name(ran)) continue;
                found = true;
                check(row.finite_launch_ns == base.finite_launch_ns,
                      "comparison and selected W4A8 wave estimates agree");
            }
            check(found, "comparison contains the selected W4A8 route");
        }

        auto sliced = q, prefill = q, short_workspace = q;
        sliced.parent_rows             = 2 * q.call.n;
        prefill.prefill                = true;
        short_workspace.workspace_free = required - 1;
        for (const auto& excluded : {sliced, prefill, short_workspace}) {
            const auto result = a::analyze_execution(d, excluded, settings);
            check(!result.w4a8_finite_wave,
                  "no wave estimate for slices, prefill or short workspace");
            for (const auto& row : result.alternatives) {
                if (row.route == g::route_name(ran))
                    check(row.finite_launch_ns == row.cost.ns && !row.residency,
                          "excluded W4A8 candidate retains only its original price");
            }
        }
    }
}

// The output head of Gemma 4 26B in BF16 over a round's columns, microseconds of the fastest staged
// tile (tools/bench/data/relative/rounds): the price of the rounds past 32 rows stands on it
// (#2254).
void staged() {
    struct Raced {
        unsigned pci;
        double us_48, us_64;
    };

    for (const Raced& board :
         {Raced{0x2b85, 915, 919}, Raced{0x2c05, 1845, 1852}, Raced{0x2684, 1673, 1688},
          Raced{0x2705, 2564, 2578}, Raced{0x2782, 3294, 3320}, Raced{0x2805, 5620, 5654}}) {
        const GpuFactsRow* row = find_gpu_facts(board.pci);
        const auto card        = row ? a::card_of(*row) : std::nullopt;
        check(card.has_value(), "a card of the raced board");
        if (!card) { continue; }
        const a::Settings round{.launch = a::LaunchMode::Graph, .queue_law = true};
        const auto price = [&](int tokens, std::string_view route) {
            return a::price_ns(*card,
                               {.qtype = QType::BF16, .n = 262144, .k = 2816, .tokens = tokens},
                               route, round);
        };
        const auto strip = price(32, "rmma.m1.n4.w1x8");
        for (const auto& [tokens, us] : {std::pair{48, board.us_48}, std::pair{64, board.us_64}}) {
            const auto tile = price(tokens, "staged.64x64.w2x2.s4");
            check(tile && *tile > 0.85e3 * us && *tile < 1.25e3 * us,
                  "a staged tile's price is within a quarter of its raced time");
            check(tile && strip && *tile <= *strip,
                  "its 64 tokens are one pass over the weight, as the register MMA's 32");
        }
        const auto two = price(65, "staged.64x64.w2x2.s4"), one = price(64, "staged.64x64.w2x2.s4");
        check(two && one && std::abs(*two / *one - 2) < 1e-9, "past its tokens it reads it again");
    }
}

// A step's price counts the wavefronts of a codebook's lookups. Raced on an RTX 2080 Ti, 17408 x
// 5120 at four tokens; without them these calls came out 9 to 20 % too short.
void codebook() {
    const GpuFactsRow* row = find_gpu_facts(0x1e07);
    const auto card        = row ? a::card_of(*row) : std::nullopt;
    check(card.has_value(), "a card of the raced board");
    if (!card) { return; }
    a::Card boost    = *card; // whose clock tells a step's price from an order's no more
    boost.run_clk    = boost.clk;
    const auto price = [](const a::Card& at, QType qtype, bool step) {
        return a::price_ns(at, {.qtype = qtype, .n = 17408, .k = 5120, .tokens = 4}, "ggml_vec",
                           {.launch = a::LaunchMode::Graph, .queue_law = step});
    };
    for (const auto& [qtype, us] :
         {std::pair{QType::GGML_IQ1_S, 85.2}, std::pair{QType::GGML_IQ2_XXS, 102.2},
          std::pair{QType::GGML_IQ2_S, 110.0}}) {
        const auto round = price(*card, qtype, true);
        check(round && *round > 0.85e3 * us && *round < 1.15e3 * us,
              "a codebook call's price is near its raced time");
        const auto step = price(boost, qtype, true), order = price(boost, qtype, false);
        check(step && order && *step > *order, "the ranking keeps the price it was fitted on");
    }
    const auto step  = price(boost, QType::GGML_Q4_K, true);
    const auto order = price(boost, QType::GGML_Q4_K, false);
    check(step && order && *step == *order, "a block without a codebook looks nothing up");
}

// The kernels of a step are priced at one clock, the one the board runs at; an order at the boost
// clock its ranking was fitted on.
void run_clock() {
    const GpuFactsRow* row = find_gpu_facts(0x1e07);
    const auto card        = row ? a::card_of(*row) : std::nullopt;
    check(card && card->run_clk > card->clk, "the board runs above its boost clock");
    if (!card) { return; }
    a::Card faster = *card;
    faster.run_clk *= 1.1;
    for (const std::string_view route : {"rmma.m1.n1.w1x8", "ggml_vec", "r8.w8r2"}) {
        const auto price = [&](const a::Card& at, bool step) {
            return a::price_ns(at,
                               {.qtype = QType::GGML_IQ2_XXS, .n = 17408, .k = 5120, .tokens = 4},
                               route, {.launch = a::LaunchMode::Graph, .queue_law = step});
        };
        const auto step = price(*card, true), sooner = price(faster, true);
        check(step && sooner && *sooner < *step, "a step's price takes the run clock");
        const auto order = price(*card, false), same = price(faster, false);
        check(order && same && *order == *same, "an order's does not");
    }
}

void work() {
    const auto d   = board(0x2782); // 60 SMs
    const auto bus = a::launch_roofline(d, {.dram_bytes = 1008000});
    check(bus.ideal_ns && std::abs(*bus.ideal_ns - 2000) < 1e-8 && bus.limiting_term == "dram",
          "bytes / nominal GB/s");
    const auto first = a::launch_roofline(d, {.fp32_fma = 600000, .ctas = 60});
    const auto tail  = a::launch_roofline(d, {.fp32_fma = 610000, .ctas = 61});
    check(first.fp32_ns && tail.fp32_ns && std::abs(*tail.fp32_ns / *first.fp32_ns - 2) < 1e-10,
          "one extra uniform CTA puts two on the busiest SM");
    const auto issue =
        a::launch_roofline(d, {.dram_bytes = 64, .ctas = 1, .warp_instructions = 4000});
    check(issue.ideal_ns && issue.ideal_ns == issue.issue_ns && issue.limiting_term == "issue",
          "instruction intensive new launch");
    const auto volta = a::launch_roofline(board(0x1DBA), {.dram_bytes = 64, .bf16_ops = 128});
    check(volta.dram_ns && !volta.bf16_ns && !volta.ideal_ns && volta.limiting_term.empty(),
          "partial terms never become a complete result");
    check(!a::launch_roofline(d, {}).ideal_ns, "no work is not a forecast");
}

void residency() {
    const auto d = board(0x2782); // 60 SMs, 1536 threads per SM
    const KernelShape light{.registers = 32, .threads = 128};
    a::LaunchWork w{.fp32_fma = 610000, .ctas = 61};
    const auto unchecked = a::launch_roofline(d, w);
    check(unchecked.geometry.status == a::ResourceStatus::NotRequested &&
              unchecked.geometry.sm_rounds == 2 && !unchecked.geometry.waves,
          "grid balance alone does not establish residency");
    w.resources        = light;
    const auto checked = a::launch_roofline(d, w);
    const auto& g      = checked.geometry;
    check(g.status == a::ResourceStatus::Fits && g.resident_ctas_per_sm == 12 && g.sm_rounds == 2 &&
              g.last_round_ctas == 1 && g.wave_capacity == 720 && g.waves == 1 &&
              g.last_wave_ctas == 61,
          "one resident wave can include more than one CTA per SM");
    check(checked.ideal_ns && checked.ideal_ns == unchecked.ideal_ns,
          "extra resident CTAs do not multiply peak throughput");
    w.ctas          = 720;
    const auto full = a::launch_roofline(d, w).geometry;
    check(full.waves == 1 && full.last_wave_ctas == 720 && full.last_round_ctas == 60,
          "a full final wave is not empty");
    ++w.ctas;
    const auto tail = a::launch_roofline(d, w).geometry;
    check(tail.waves == 2 && tail.last_wave_ctas == 1, "resident wave transition");
    w.ctas         = std::numeric_limits<std::uint64_t>::max();
    const auto big = a::launch_roofline(d, w).geometry;
    check(big.waves == w.ctas / 720 + 1 && big.last_wave_ctas == w.ctas % 720,
          "large grid does not overflow ceiling division");
    w.ctas                            = 61;
    w.resources->dynamic_shared_bytes = 64 * 1024;
    const auto over                   = a::launch_roofline(d, w);
    check(over.geometry.status == a::ResourceStatus::ExceedsLimits && over.fp32_ns &&
              !over.ideal_ns && over.limiting_term.empty() && over.missing_rates.empty(),
          "resource violation leaves a throughput term, no launch estimate");
    w.resources->dynamic_shared_opt_in = true;
    const auto opt_in                  = a::launch_roofline(d, w);
    check(opt_in.geometry.resident_ctas_per_sm == 1 && opt_in.geometry.waves == 2 &&
              opt_in.ideal_ns == checked.ideal_ns,
          "opt-in changes residency without inventing a speed penalty");

    const auto future  = board_class({.major = 99, .sms = 60});
    const auto unknown = a::launch_roofline(future, w);
    check(unknown.geometry.status == a::ResourceStatus::Unknown &&
              unknown.geometry.reason == "unlisted_architecture" &&
              unknown.geometry.sm_rounds == 2 && !unknown.geometry.wave_capacity &&
              !unknown.ideal_ns && unknown.missing_rates.size() == 1,
          "unlisted architectures have no inferred resource limits or arithmetic rates");
}
} // namespace

// A 16-bit ring tile of 64 columns leaves a warp alone on each partition of an RTX 50's SM, which
// then waits for its own instructions: raced on an RTX 5070 Ti, Q4_K 17408 x 5120 takes longer at
// 32 tokens than at 40, whose tile has two warps a partition.
void lone_ring() {
    const GpuFactsRow* row = find_gpu_facts(0x2c05);
    const auto card        = row ? a::card_of(*row) : std::nullopt;
    check(card.has_value(), "a card of the raced board");
    if (!card) { return; }
    const auto price = [&](int tokens, bool step) {
        return a::price_ns(*card,
                           {.qtype = QType::GGML_Q4_K, .n = 17408, .k = 5120, .tokens = tokens},
                           "ring.exact", {.launch = a::LaunchMode::Graph, .queue_law = step});
    };
    for (const auto& [tokens, us] :
         {std::pair{24, 75.8}, std::pair{32, 92.5}, std::pair{40, 80.9}, std::pair{48, 93.4}}) {
        const auto round = price(tokens, true);
        check(round && *round > 0.85e3 * us && *round < 1.15e3 * us,
              "an exact ring call's price is near its raced time");
    }
    const auto lone = price(32, true), beside = price(40, true);
    check(lone && beside && *lone > *beside, "a warp alone on its partition waits");
    const auto lone_order = price(32, false), beside_order = price(40, false);
    check(lone_order && beside_order && *lone_order < *beside_order,
          "an order keeps the price it was scored with");
}

int main() {
    compare();
    finite_w4a8();
    staged();
    codebook();
    run_clock();
    lone_ring();
    work();
    residency();
    return failures == 0 ? 0 : 1;
}
