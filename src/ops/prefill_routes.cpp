#include "ninferno/ops/prefill_routes.h"

#include "ops/route_pins.h"

namespace ninferno::ops {
namespace {

thread_local bool t_prefill_routes   = false;
thread_local bool t_speed_only       = false;
thread_local bool t_invariant_routes = false;
thread_local int t_round_lanes       = 0;
thread_local int t_round_tokens      = 0;

} // namespace

bool prefill_routes_active() noexcept { return t_prefill_routes; }

std::int32_t prefill_route_tokens(std::int32_t tokens) noexcept {
    const bool widened = t_prefill_routes && !t_invariant_routes && tokens < kPrefillPinMinTokens;
    return widened ? kPrefillPinMinTokens : tokens;
}

ScopedPrefillRoutes::ScopedPrefillRoutes(bool active) noexcept : previous_(t_prefill_routes) {
    t_prefill_routes = active && !t_speed_only;
}

ScopedPrefillRoutes::~ScopedPrefillRoutes() { t_prefill_routes = previous_; }

ScopedSpeedRoutesOnly::ScopedSpeedRoutesOnly(bool active) noexcept : previous_(t_speed_only) {
    t_speed_only = active;
}

ScopedSpeedRoutesOnly::~ScopedSpeedRoutesOnly() { t_speed_only = previous_; }

bool invariant_routes_active() noexcept { return t_invariant_routes; }

ScopedInvariantRoutes::ScopedInvariantRoutes(bool active) noexcept
    : previous_(t_invariant_routes) {
    t_invariant_routes = active;
}

ScopedInvariantRoutes::~ScopedInvariantRoutes() { t_invariant_routes = previous_; }

int round_lanes() noexcept { return t_round_lanes; }

int round_tokens() noexcept { return t_round_tokens; }

ScopedRoundLanes::ScopedRoundLanes(int lanes, int tokens) noexcept
    : previous_lanes_(t_round_lanes), previous_tokens_(t_round_tokens) {
    t_round_lanes  = lanes;
    t_round_tokens = tokens;
}

ScopedRoundLanes::~ScopedRoundLanes() {
    t_round_lanes  = previous_lanes_;
    t_round_tokens = previous_tokens_;
}

} // namespace ninferno::ops
