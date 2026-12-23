// EngineOptions::plan_gate on NINFERNO_TEST_ARTIFACT (#1480): the gate sees the plan the free
// memory picks before the kernel warm-up, the same as plan_engine's dry run; a declined plan stops
// the construction with PlanDeclined and leaves nothing behind (an Engine built next picks the same
// rung, and its memory reads as the plan: KV tokens, context, survival); an accepted one builds on.
// What ninferno-serve's --spec auto weighs its pool rule on before it builds once. Env:
// NINFERNO_TEST_ARTIFACT (else skip 77).
#include "ninferno/engine.h"
#include "ninferno/types.h"
#include "support/engine_options.h"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <string>

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

ninferno::EngineOptions options_for(const std::string& artifact) {
    ninferno::EngineOptions options = ninferno::test::engine_options();
    options.artifact_path   = artifact;
    options.max_context     = 4096;
    options.max_concurrency = 4;
    options.kv_capacity     = ninferno::KvCapacityPolicy::automatic();
    return options;
}

std::string rung_text(const ninferno::PlanSummary& plan) {
    return "rung " + std::to_string(plan.rung) + " (" + std::to_string(plan.chosen.kv_tokens) +
           " KV tokens, context " + std::to_string(plan.chosen.max_context) + ")";
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFERNO_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: NINFERNO_TEST_ARTIFACT is not set\n";
        return 77;
    }
    try {
        const ninferno::PlanSummary dry = ninferno::plan_engine(options_for(artifact));
        if (dry.rung == 0) {
            std::cout << "SKIP: no rung fits on this card\n";
            return 77;
        }
        // Declined: PlanDeclined, the gate called once with the dry run's plan.
        std::optional<ninferno::PlanSummary> seen;
        int calls                        = 0;
        ninferno::EngineOptions declined = options_for(artifact);
        declined.plan_gate               = [&](const ninferno::PlanSummary& plan) {
            ++calls;
            seen = plan;
            return false;
        };
        bool threw = false;
        try {
            ninferno::Engine engine(declined);
        } catch (const ninferno::PlanDeclined&) { threw = true; }
        expect(threw, "a declined plan throws PlanDeclined");
        expect(calls == 1, "the gate is called once (" + std::to_string(calls) + ")");
        expect(seen && seen->rung == dry.rung && seen->chosen.kv_tokens == dry.chosen.kv_tokens &&
                   seen->chosen.max_context == dry.chosen.max_context,
               "the gate's plan " + (seen ? rung_text(*seen) : std::string("none")) +
                   " is the dry run's " + rung_text(dry));
        // Accepted: the Engine builds on that plan and its memory reads as the plan.
        calls                            = 0;
        ninferno::EngineOptions accepted = options_for(artifact);
        accepted.plan_gate               = [&](const ninferno::PlanSummary&) {
            ++calls;
            return true;
        };
        ninferno::Engine engine(accepted);
        const ninferno::MemorySummary memory = engine.memory_summary();
        expect(calls == 1, "the accepting gate is called once (" + std::to_string(calls) + ")");
        if (seen) {
            expect(memory.plan.selected_rung == seen->rung,
                   "the built Engine selected rung " + std::to_string(memory.plan.selected_rung) +
                       " after a declined one; the gate saw " + rung_text(*seen));
            if (memory.plan.rung == seen->rung) {
                expect(memory.kv_capacity == seen->chosen.kv_tokens &&
                           memory.max_context == seen->chosen.max_context &&
                           memory.plan.chosen.survival == seen->chosen.survival,
                       "the built memory (" + std::to_string(memory.kv_capacity) +
                           " KV tokens, context " + std::to_string(memory.max_context) +
                           ") reads as the gate's " + rung_text(*seen));
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " plan gate\n";
    return failures ? 1 : 0;
}
