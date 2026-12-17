// Compare with the launch resolver across board, width, epilogue, policy and memory changes.
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/execution_analysis.h"

#include <array>
#include <cmath>
#include <iostream>
#include <optional>
#include <string_view>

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
} // namespace

int main() {
    compare();
    work();
    return failures == 0 ? 0 : 1;
}
