#pragma once

#include "ops/generic/route_analyzer.h"

#include <cstdint>
#include <optional>

namespace ninferno::ops::detail::generic {
struct RouteDescription;
}

namespace ninferno::ops::route_analyzer {

// Selector is the engine's planning estimate. It can include fitted terms and omit launches.
// Keep it separate from the analyzer's prices, in particular when comparing candidates.
enum class PriceSource : std::uint8_t { Analyzer, Selector, Unavailable };

struct ResolvedCost {
    std::optional<double> ns;
    PriceSource source = PriceSource::Unavailable;
    int mmq_columns    = 0; // the executed MMQ instance where priced by the analyzer
};

// Pass card_of(device) and the description of this call on the same device (describe_call or
// describe_route). Price what would run after resolution, without another selection or a GPU query.
[[nodiscard]] ResolvedCost resolved_cost(const Card* card, const Call& call,
                                         const detail::generic::RouteDescription& execution,
                                         const Settings& settings = {}, bool allow_selector = true);

} // namespace ninferno::ops::route_analyzer
