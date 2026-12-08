// --spec auto's pool weighing over fake Engines (serve/auto_pool.h, #1480): the configurations the
// rule weighs are planned once and never built; what it keeps is built once; a build that leaves
// another pool than its plan weighs again (twice at most) and builds again only where the pick
// changes; a refused head or plain decode does not fit and the rule weighs again without it; a
// refused drafter throws for the fit fallbacks. CPU.
#include "ninferno/types.h"
#include "serve/auto_pool.h"

#include <cstdint>
#include <iostream>
#include <optional>
#include <string>

namespace {

using ninferno::serve::PoolBuilt;
using ninferno::serve::PoolFit;
using ninferno::serve::PoolOutcome;
using ninferno::serve::PoolSteps;
namespace product = ninferno::product;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr std::uint32_t kLanes = 8;

PoolFit fit(std::uint32_t contexts, bool survival = false) {
    return PoolFit{.contexts  = contexts,
                   .pool      = {.contexts = contexts,
                                 .tokens   = contexts * 32768ULL,
                                 .context  = 32768,
                                 .survival = survival},
                   .kv_tokens = contexts * 32768U,
                   .survival  = survival};
}

// A fake start: each configuration's plan and what its build leaves (nullopt plan: does not fit;
// a refused build throws), with counters.
struct Fake {
    std::optional<PoolFit> plain_plan, head_plan;
    PoolFit drafter_built, plain_built, head_built;
    bool refuse_drafter = false, refuse_head = false, refuse_plain = false;
    int plain_probes = 0, head_probes = 0, builds = 0, weighs = 0;

    PoolSteps steps() {
        PoolSteps s;
        // The rule's shape (product::pool_rule): the drafter stays outside its range and where
        // plain decode holds no more; else the head where it holds four fifths of plain decode's
        // contexts, else plain decode.
        s.weigh = [this](const PoolFit& drafter, const PoolSteps::Plain& plain,
                         const PoolSteps::Head& head) {
            ++weighs;
            product::PoolDecision out;
            if (drafter.contexts == 0 || drafter.contexts >= kLanes) { return out; }
            const std::optional<PoolFit> p = plain();
            out.plain                      = p ? p->contexts : 0;
            if (out.plain <= drafter.contexts) { return out; }
            product::ServedSpeculation served;
            const std::optional<PoolFit> h = head(served);
            out.keep = h && h->contexts * 5 >= out.plain * 4 ? product::PoolKeep::Head
                                                             : product::PoolKeep::Plain;
            return out;
        };
        s.probe = [this](PoolBuilt which, product::ServedSpeculation*, bool&) {
            (which == PoolBuilt::Plain ? plain_probes : head_probes) += 1;
            return which == PoolBuilt::Plain ? plain_plan : head_plan;
        };
        s.serve = [this](PoolBuilt which, bool build) {
            if (build) {
                if ((which == PoolBuilt::Drafter && refuse_drafter) ||
                    (which == PoolBuilt::Head && refuse_head) ||
                    (which == PoolBuilt::Plain && refuse_plain)) {
                    throw ninferno::CapacityError("refused at the warm-up");
                }
                ++builds;
            }
            return which == PoolBuilt::Drafter ? drafter_built
                   : which == PoolBuilt::Head  ? head_built
                                               : plain_built;
        };
        return s;
    }
};

} // namespace

int main() {
    namespace serve = ninferno::serve;
    {
        // The rule does not apply to the built drafter: nothing planned, nothing built again.
        Fake f;
        f.drafter_built       = fit(8);
        const PoolOutcome out = serve::weigh_and_build(fit(8), PoolBuilt::Drafter, f.steps());
        check(out.served == PoolBuilt::Drafter && out.builds == 0 && f.builds == 0 &&
                  f.plain_probes == 0,
              "outside the rule's range the built drafter serves as built");
    }

    {
        // A declined drafter in 7 contexts, plain decode in 8: the drafter is kept (the head holds
        // too few), built once; its warm-up moved the plan down a rung (7 contexts again, fewer
        // tokens): weighed again, same pick, no second build.
        Fake f;
        f.plain_plan    = fit(8);
        f.head_plan     = fit(5);
        f.drafter_built = fit(7);
        f.drafter_built.pool.tokens -= 21248;
        f.drafter_built.kv_tokens -= 21248;
        Fake* p         = &f;
        PoolSteps steps = f.steps();
        // The rule keeps the drafter here (its own price pays): the fake's head branch says Plain,
        // so this weighing keeps the drafter whatever plain decode holds.
        steps.weigh = [p](const PoolFit&, const PoolSteps::Plain& plain, const PoolSteps::Head&) {
            ++p->weighs;
            product::PoolDecision out;
            out.plain = plain() ? plain()->contexts : 0;
            return out;
        };
        const PoolOutcome out = serve::weigh_and_build(fit(7), PoolBuilt::None, steps);
        check(out.served == PoolBuilt::Drafter && f.builds == 1 && out.builds == 1,
              "the kept drafter is built once");
        check(f.plain_probes == 1, "plain decode is planned once, never built");
        check(f.weighs == 2 && out.reweighed == 1,
              "a build that left another pool is weighed again once");
        check(out.drafter.kv_tokens == f.drafter_built.kv_tokens,
              "the drafter is weighed again at the pool its build left");
    }
    {
        // Plain decode 8, the head 7 (pays), the drafter 4: the head is kept, its build refused
        // after its plan: it does not fit, the rule weighs again and plain decode serves; each
        // configuration planned once.
        Fake f;
        f.plain_plan          = fit(8);
        f.head_plan           = fit(7);
        f.plain_built         = fit(8);
        f.refuse_head         = true;
        const PoolOutcome out = serve::weigh_and_build(fit(4), PoolBuilt::None, f.steps());
        check(out.served == PoolBuilt::Plain && out.decision.keep == product::PoolKeep::Plain,
              "a refused head gives way to plain decode");
        check(f.builds == 1 && f.plain_probes == 1 && f.head_probes == 1,
              "the refused head is not planned again; plain decode built once");
        check(out.reweighed == 1, "the refusal weighs again once");
    }
    {
        // Plain decode kept and refused at its build: it does not fit, the drafter serves.
        Fake f;
        f.plain_plan          = fit(8);
        f.head_plan           = std::nullopt;
        f.drafter_built       = fit(4);
        f.refuse_plain        = true;
        const PoolOutcome out = serve::weigh_and_build(fit(4), PoolBuilt::None, f.steps());
        check(out.served == PoolBuilt::Drafter && f.builds == 1,
              "a refused plain decode leaves the drafter to serve");
    }
    {
        // The drafter kept and refused at its build after its plan was declined: the fit
        // fallbacks take over.
        Fake f;
        f.plain_plan     = fit(4);
        f.refuse_drafter = true;
        bool threw       = false;
        try {
            (void)serve::weigh_and_build(fit(4), PoolBuilt::None, f.steps());
        } catch (const ninferno::CapacityError&) { threw = true; }
        check(threw, "a refused drafter throws for the fit fallbacks");
    }
    {
        // Every build leaves another pool: the weighing stops after two more.
        Fake f;
        f.plain_plan        = fit(8);
        f.head_plan         = fit(7);
        f.head_built        = fit(6);
        Fake* p             = &f;
        std::uint32_t calls = 0;
        PoolSteps steps     = f.steps();
        // Alternates, starting off the plan: never the pool weighed.
        steps.serve = [p, &calls](PoolBuilt, bool build) {
            if (build) { ++p->builds; }
            return fit(7, (++calls % 2) == 1);
        };
        const PoolOutcome out = serve::weigh_and_build(fit(4), PoolBuilt::None, steps);
        check(out.reweighed == 2 && f.weighs == 3, "at most two weighings again");
    }
    std::cout << (failures ? "FAIL" : "OK") << " auto pool\n";
    return failures ? 1 : 0;
}
