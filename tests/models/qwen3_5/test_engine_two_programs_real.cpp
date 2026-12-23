// Two Engines (two Programs, CUDA graphs on) of NINFERNO_TEST_ARTIFACT in one process, interleaved:
// each Engine's greedy output equals its own output before the other Engine existed and ran.
// Programs own their mutable state and share nothing; Qwen4's runtime state (the n-gram token
// history, the QSA tails) was once one process-wide object, and the second Engine rebound it under
// the first. Env: NINFERNO_TEST_ARTIFACT (else skip 77); NINFERNO_TWO_CONTEXT (each Engine's
// context, 4096: two Engines' weights must fit on the card).
#include "ninferno/engine.h"
#include "ninferno/types.h"
#include "support/engine_options.h"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

ninferno::EngineOptions options_for(const std::string& artifact, std::uint32_t context) {
    ninferno::EngineOptions options = ninferno::test::engine_options();
    options.artifact_path = artifact;
    options.max_context   = context;
    options.kv_capacity   = ninferno::KvCapacityPolicy::explicit_capacity(context);
    // A Qwen4 engram table in pinned host memory: two Engines' Device weights then fit one card.
    options.host_table = ninferno::HostTablePlacement::Host;
    return options;
}

ninferno::RequestOptions greedy(std::uint32_t tokens) {
    ninferno::RequestOptions options;
    options.execution.requested_output_tokens    = tokens;
    options.execution.allow_prefix_reuse         = false;
    options.execution.sampling.temperature       = 0.0F;
    options.execution.sampling.presence_penalty  = 0.0F;
    options.execution.sampling.frequency_penalty = 0.0F;
    return options;
}

std::vector<ninferno::TokenId> run(ninferno::Engine& engine, const std::string& text) {
    return engine.generate(engine.prepare_tokens(engine.tokenize_text(text)), greedy(48))
        .generated_token_ids;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFERNO_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: NINFERNO_TEST_ARTIFACT is not set\n";
        return 77;
    }
    const char* context_env = std::getenv("NINFERNO_TWO_CONTEXT");
    const std::uint32_t context =
        context_env != nullptr ? static_cast<std::uint32_t>(std::strtoul(context_env, nullptr, 10))
                               : 4096U;
    const std::string first_text =
        "The lighthouse keeper climbed the spiral stairs every evening and counted the steps:";
    const std::string second_text =
        "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n";
    int failures = 0;
    try {
        ninferno::Engine first(options_for(artifact, context));
        const auto first_alone = run(first, first_text);
        ninferno::Engine second(options_for(artifact, context));
        const auto second_alone = run(second, second_text);
        // Interleaved: the first Engine again after the second was made and ran, then the second.
        const auto first_again  = run(first, first_text);
        const auto second_again = run(second, second_text);
        if (first_again != first_alone) {
            std::cerr << "FAIL: the first Engine's output changed after a second Engine ran\n";
            ++failures;
        }
        if (second_again != second_alone) {
            std::cerr << "FAIL: the second Engine's output changed after the first ran again\n";
            ++failures;
        }
    } catch (const std::bad_alloc&) {
        std::cout << "SKIP: two Engines do not fit on this card\n";
        return 77;
    } catch (const std::exception& error) {
        const std::string what = error.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("does not fit") != std::string::npos) {
            std::cout << "SKIP: two Engines do not fit on this card: " << what << '\n';
            return 77;
        }
        std::cerr << "FAIL: " << what << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " two programs\n";
    return failures ? 1 : 0;
}
