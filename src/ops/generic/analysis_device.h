#pragma once

// Evidence for an offline route query. Board clocks and bandwidth, identification of the die
// and the availability of measured timing data are independent. In particular a verified SKU can
// borrow latency, and an unknown PCI id can still have a usable bandwidth and a kernel snapshot.

#include "core/arch_registry.h"
#include "core/device_class.h"
#include "core/dram_latency_facts.h"
#include "core/sm_rate_facts.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/route_analyzer.h"

#include <algorithm>
#include <climits>
#include <optional>
#include <string_view>
#include <utility>

namespace ninferno::ops::route_analyzer {

struct AnalysisDevice {
    FactSource source        = FactSource::None; // machine facts only
    bool chip_from_pci       = false;
    bool latency_transferred = false; // an inferred die or a sibling die's latency
    // At least one other board failed the architecture's warp_inflight ring check. This says
    // nothing about the particular query's accuracy. False includes untested architectures.
    bool sm_rate_transfer_refuted = false;
    bool has_roofline             = false; // board facts alone, even without timings for the ISA
    std::optional<Card> card;
    std::string_view reason; // why there is no Card, empty on success
};

[[nodiscard]] inline AnalysisDevice analysis_device(const DeviceClass& d) {
    AnalysisDevice result;
    result.source        = d.facts.source;
    result.chip_from_pci = d.chip_from_pci;
    result.has_roofline  = result.source != FactSource::None && d.facts.has_roofline() &&
                          d.facts.memory_share > 0 && d.facts.memory_share <= 1;
    for (const SmRateRow& row : sm_rate_facts_table()) {
        if (row.major == d.major && row.minor == d.minor) {
            result.sm_rate_transfer_refuted = row.transfer_refuted;
            break;
        }
    }

    // arch_registry::find supplies default resource limits for an unlisted CC. Those limits
    // are not evidence of instruction rates, even if a compatible binary exists.
    if (d.major <= 0 || d.minor < 0 || d.minor > 9 || d.major > (INT_MAX - d.minor) / 10 ||
        !arch_registry::listed(d.compute_capability())) {
        result.reason = "unlisted_architecture";
    } else if (d.sms <= 0) {
        result.reason = "missing_sm_count";
    } else if (!result.has_roofline) {
        result.reason = "missing_roofline";
    } else if (d.features.mma_slow) {
        result.reason = "mma_slow";
    } else if (const auto arch = detail::generic::kernel_facts::sass_arch_of(d, true); !arch) {
        result.reason = "missing_snapshot";
    } else if (auto card = card_of(d); !card || card->arch != *arch) {
        result.reason = "missing_timing_facts";
    } else {
        const auto rows = dram_latency_facts_table();
        result.latency_transferred =
            !d.chip_from_pci || std::none_of(rows.begin(), rows.end(),
                                             [&](const auto& row) { return row.chip == d.chip; });
        result.card = std::move(card);
    }
    return result;
}

} // namespace ninferno::ops::route_analyzer
