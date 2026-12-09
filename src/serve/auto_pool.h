#pragma once

// --spec auto's pool rule over plans, then one build (#1480). The drafter's pool is read from the
// plan the free memory picked for it before its kernel warm-up (EngineOptions::plan_gate), plain
// decode's and the MTP head's are only planned when the rule asks for them, and the configuration
// the rule keeps is built once, to serve. Two things the plans cannot say are settled by that
// build:
//
//   its warm-up may move the plan below the rung weighed (a cold process's loop kept 128 MiB
//   beside its 64 MiB allowance: RTX 4070 Ti SUPER, Qwen3.5-9B-MTP at 65536 x 8, rung 10 weighed,
//   rung 11 served): the rule weighs again with the pool the build left, and builds again only
//   where that changes what it keeps (twice at most);
//
//   it may be refused after its plan was admitted (the warm-up's check with no lower rung, a
//   context too short for one decode round, the warm-up's pass limit): a refused head or plain
//   decode does not fit, and the rule weighs again without it; a refused drafter throws the
//   CapacityError, and the start's fit fallbacks (a shallower depth, the MTP head, plain decode)
//   take over, as for a drafter refused at its plan.
//
// GenerationService builds the Engines through PoolSteps; a test fakes them.

#include "product/speculation/speculation.h"

#include <cstdint>
#include <functional>
#include <optional>

namespace ninferno::serve {

// What the pool rule reads of a build or a plan: its whole contexts, its pool, its KV tokens and
// whether its rung is a survival one.
struct PoolFit {
    std::uint32_t contexts = 0;
    product::PoolSize pool;
    std::uint32_t kv_tokens = 0;
    bool survival           = false;
};

[[nodiscard]] bool same_pool(const PoolFit& a, const PoolFit& b) noexcept;

// The configuration an Engine standing was built with (None: only planned so far).
enum class PoolBuilt : std::uint8_t { None, Drafter, Plain, Head };

struct PoolSteps {
    using Plain = std::function<std::optional<PoolFit>()>;
    using Head  = std::function<std::optional<PoolFit>(product::ServedSpeculation& head)>;
    // The rule over the drafter's pool (product::pool_rule): `plain` and `head` plan their
    // configuration on their first call and return it again after (nullopt: it does not fit).
    std::function<product::PoolDecision(const PoolFit& drafter, const Plain& plain,
                                        const Head& head)>
        weigh;
    // Plans `which` (`head` names the head the rule weighs) without building it: its plan before
    // the warm-up, nullopt where it does not fit. Drops the Engine standing. `built`: a family
    // without a plan to stop at built it instead, and it stands.
    std::function<std::optional<PoolFit>(PoolBuilt which, product::ServedSpeculation* head,
                                         bool& built)>
        probe;
    // Sets the settings of `which` and, with `build`, builds it to serve; the standing Engine's
    // pool. Throws ninferno::CapacityError where the build is refused.
    std::function<PoolFit(PoolBuilt which, bool build)> serve;
};

struct PoolOutcome {
    product::PoolDecision decision;
    PoolFit drafter; // the drafter's pool as last weighed
    // Plain decode's as last weighed (nullopt: not planned, or it does not fit).
    std::optional<PoolFit> plain;
    PoolBuilt served        = PoolBuilt::None;
    std::uint32_t builds    = 0; // builds to serve (the plans not counted)
    std::uint32_t reweighed = 0; // weighings again after a build left another pool or was refused
};

// Weighs the drafter's pool `drafter` (from its plan, or from the Engine standing when `standing`
// is PoolBuilt::Drafter) and builds what the rule keeps. Throws ninferno::CapacityError where the
// drafter it keeps is refused.
[[nodiscard]] PoolOutcome weigh_and_build(PoolFit drafter, PoolBuilt standing,
                                          const PoolSteps& steps);

} // namespace ninferno::serve
