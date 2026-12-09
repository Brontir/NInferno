#include "serve/auto_pool.h"

#include "ninferno/types.h"

namespace ninferno::serve {

bool same_pool(const PoolFit& a, const PoolFit& b) noexcept {
    return a.contexts == b.contexts && a.pool.contexts == b.pool.contexts &&
           a.pool.tokens == b.pool.tokens && a.pool.context == b.pool.context &&
           a.pool.survival == b.pool.survival && a.kv_tokens == b.kv_tokens &&
           a.survival == b.survival;
}

PoolOutcome weigh_and_build(PoolFit drafter, PoolBuilt standing, const PoolSteps& steps) {
    PoolOutcome out;
    out.drafter = drafter;
    // Each is planned once (an outer nullopt: not yet); a refused build marks it as not fitting.
    std::optional<std::optional<PoolFit>> plain, head;
    const PoolSteps::Plain plain_pool = [&]() -> std::optional<PoolFit> {
        if (!plain) {
            bool built = false;
            plain      = steps.probe(PoolBuilt::Plain, nullptr, built);
            standing   = built ? PoolBuilt::Plain : PoolBuilt::None;
        }
        return *plain;
    };
    const PoolSteps::Head head_pool =
        [&](product::ServedSpeculation& weighed) -> std::optional<PoolFit> {
        if (!head) {
            bool built = false;
            head       = steps.probe(PoolBuilt::Head, &weighed, built);
            standing   = built ? PoolBuilt::Head : PoolBuilt::None;
        }
        return *head;
    };
    // Bounds the weighings: two after a build that left another pool, and one per refusal (each
    // marks a configuration as not fitting, which the rule then never keeps).
    std::uint32_t moved = 0;
    for (;;) {
        out.decision         = steps.weigh(out.drafter, plain_pool, head_pool);
        const PoolBuilt kept = out.decision.keep == product::PoolKeep::Drafter ? PoolBuilt::Drafter
                               : out.decision.keep == product::PoolKeep::Head  ? PoolBuilt::Head
                                                                               : PoolBuilt::Plain;
        const bool build     = standing != kept;
        PoolFit served;
        try {
            served = steps.serve(kept, build);
        } catch (const ninferno::CapacityError&) {
            standing = PoolBuilt::None;
            if (kept == PoolBuilt::Drafter) { throw; }
            (kept == PoolBuilt::Head ? head : plain) = std::optional<PoolFit>();
            ++out.reweighed;
            continue;
        }
        if (build) { ++out.builds; }
        standing         = kept;
        out.served       = kept;
        PoolFit& weighed = kept == PoolBuilt::Drafter ? out.drafter
                           : kept == PoolBuilt::Head  ? **head
                                                      : **plain;
        if (same_pool(served, weighed) || moved == 2) { break; }
        weighed = served;
        ++moved;
        ++out.reweighed;
    }
    out.plain = plain ? *plain : std::nullopt;
    return out;
}

} // namespace ninferno::serve
