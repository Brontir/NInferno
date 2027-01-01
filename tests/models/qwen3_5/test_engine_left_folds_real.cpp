// A speculative round of a Gated DeltaNet model leaves its fold to the next one (GdnOwedFolds):
// between two rounds the state in a sequence's slot is the one before the last. Whoever reads the
// slot then, or takes it over, must neither miss that fold nor get it twice. On a real artifact,
// for every drafter it has, two requests at a time:
// - a request cancelled between rounds and gone on with from where it stood, at once or after its
//   state was moved to the host;
// - a request cancelled whose slot goes to the next one, or to a copy of a kept state;
// - conversations in turns, whose states move to the host and come back;
// - a request that stops drafting and decodes plainly;
// - requests that the KV has no room for, which leave their lanes between rounds and come back.
// Under --activations exact an answer does not depend on the batch, the cache or the drafts, so
// each must be that of an engine that has run nothing else of the kind, token for token.
// NINFERNO_TEST_ARTIFACT names the artifact; without it, or without a drafter, the test skips.

#include "ninferno/engine.h"
#include "real_artifact.h"
#include "support/engine_options.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninferno;
using Tokens = std::vector<TokenId>;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

constexpr std::uint32_t kContext = 4096;

constexpr const char* kPrompts[] = {
    "Write a C function that parses a comma-separated line of unsigned integers into an array, "
    "reporting malformed input and overflow, and explain each branch of it.",
    "Explain, in a few paragraphs, why the logbooks of lighthouse keepers became valuable to "
    "historians of climate.",
    "List the planets of the solar system with their radius, their day and one fact about each.",
    "Describe step by step how a bicycle's rear derailleur moves the chain to a larger sprocket.",
};

EngineOptions engine_options(const std::string& artifact, SpeculativeBackend backend,
                             std::uint32_t kv_tokens = 2 * kContext) {
    EngineOptions options   = ninferno::test::engine_options();
    options.artifact_path   = artifact;
    options.max_context     = kContext;
    options.kv_capacity     = KvCapacityPolicy::explicit_capacity(kv_tokens);
    options.prefill_chunk   = 512;
    options.max_concurrency = 2;
    options.activations     = ActivationMode::Exact;
    // Few kept states beside the host's: the conversations in turns push one another out.
    options.context_cache.device_state_slots     = 2;
    options.context_cache.host_state_slots       = 8;
    options.context_cache.host_kv_capacity_bytes = 512ULL << 20;
    options.speculative.backend                  = backend;
    options.speculative.draft_tokens             = 3;
    options.speculative.shared_trip_floor        = 0.0;
    return options;
}

// One of many questions behind the same long instructions, whose state the cache shares.
PromptInput behind_instructions(int which) {
    std::string instructions = "You answer briefly.";
    for (int i = 1; i <= 90; ++i) {
        instructions += " Rule " + std::to_string(i) + ": a number is written with its unit.";
    }
    PromptInput input;
    const auto say = [&](ChatRole role, std::string text) {
        ChatMessage message;
        message.role = role;
        message.parts.push_back(
            MessagePart{.kind = MessagePartKind::Text, .text = std::move(text), .media = {}});
        input.messages.push_back(std::move(message));
    };
    say(ChatRole::System, std::move(instructions));
    say(ChatRole::User,
        "How high is a house of " + std::to_string(which + 2) + " floors, and why?");
    input.options.enable_thinking = false;
    return input;
}

RequestOptions request(std::uint32_t outputs, bool reuse) {
    RequestOptions out;
    out.execution.requested_output_tokens = outputs;
    out.execution.sampling.temperature    = 0.0F;
    out.execution.allow_prefix_reuse      = reuse;
    out.stop.include_model_defaults       = false;
    return out;
}

class CountingSink final : public OutputSink {
public:
    void start(GenerationStart) override {}

    void progress(PromptProgress) override {}

    void timing(GenerationTimingObservation) override {}

    void publish(OutputDelta) override { deltas.fetch_add(1, std::memory_order_relaxed); }

    std::atomic<int> deltas{0};
};

Tokens joined(Tokens head, const Tokens& tail) {
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

void run(const std::string& artifact, SpeculativeBackend backend, const std::string& name) {
    constexpr std::uint32_t kLong = 320, kShort = 48;
    Engine engine(engine_options(artifact, backend));
    Engine alone(engine_options(artifact, backend)); // one cold request after another
    const auto reference = [&](const Tokens& prompt, std::uint32_t outputs) {
        return alone.generate(alone.prepare_tokens(prompt), request(outputs, false))
            .generated_token_ids;
    };
    std::vector<Tokens> prompts;
    for (const char* text : kPrompts) { prompts.push_back(engine.tokenize_text(text)); }
    const Tokens question = engine.tokenize_text("\n\nNow say the same in two sentences.");

    const Tokens whole = reference(prompts[0], kLong);
    // prompts[0] until `seen` deltas have come.
    const auto cut_short = [&](int seen, bool keep, const std::string& where) {
        CountingSink sink;
        const CancellationView cancel([&] { return sink.deltas.load() >= seen; });
        GenerationResult cut =
            engine.generate(engine.prepare_tokens(prompts[0]), request(kLong, keep), &sink, cancel);
        const Tokens& said = cut.generated_token_ids;
        check(cut.finish_reason == FinishReason::Cancelled && said.size() <= whole.size() &&
                  std::equal(said.begin(), said.end(), whole.begin()),
              where + ": what it said before");
        return said;
    };
    const auto answered = [&](const Tokens& prompt, bool keep, const std::string& what) {
        const GenerationResult result =
            engine.generate(engine.prepare_tokens(prompt), request(kShort, keep));
        check(result.generated_token_ids == reference(prompt, kShort), what);
        return result;
    };

    // A request that drafts from the first case to the last of the cancelled ones.
    auto beside       = engine.submit(engine.prepare_tokens(prompts[2]), request(1200, false));
    int asked         = 0;
    const auto behind = [&](const std::string& what) {
        const PromptInput input = behind_instructions(asked++);
        const GenerationResult result =
            engine.generate(engine.prepare(input), request(kShort, true));
        check(result.generated_token_ids ==
                  alone.generate(alone.prepare(input), request(kShort, false)).generated_token_ids,
              what);
        return result.reused_prompt_tokens;
    };
    (void)behind(name + ": the first question behind the instructions");
    (void)behind(name + ": the second");
    for (const int seen : {3, 6, 9, 14}) {
        const std::string where = name + ", cancelled after " + std::to_string(seen) + " deltas";
        const Tokens kept       = joined(prompts[0], cut_short(seen, true, where));
        const auto went_on      = answered(kept, true, where + ": going on with it");
        // A DFlash drafter's context has nothing of a cancelled answer, so only the prompt's state
        // is kept.
        check(backend != SpeculativeBackend::Mtp ||
                  went_on.reused_prompt_tokens > prompts[0].size(),
              where + ": nothing of the answer was reused");
        (void)cut_short(seen + 1, false, where + " more");
        (void)answered(prompts[1], false, where + ": the next request");
        (void)cut_short(seen + 2, false, where + " more");
        check(behind(where + ": a copy of a shared state") > 1000,
              where + ": the shared state was not found");
        const Tokens moved = joined(prompts[0], cut_short(seen + 3, true, where + " more"));
        for (int other = 0; other < 3; ++other) {
            (void)answered(joined(prompts[1], Tokens(static_cast<std::size_t>(seen + other + 1),
                                                     question.back())),
                           true, where + ": another conversation");
        }
        (void)answered(moved, true, where + ": going on with it from the host");
    }
    check(beside.wait().generated_token_ids == reference(prompts[2], 1200),
          name + ": the request beside the cancelled ones");

    std::vector<Tokens> talks(prompts.begin(), prompts.end());
    std::uint32_t reused = 0;
    for (int turn = 0; turn < 3; ++turn) {
        for (std::size_t i = 0; i < talks.size(); ++i) {
            const GenerationResult result =
                engine.generate(engine.prepare_tokens(talks[i]), request(kShort, true));
            check(result.generated_token_ids == reference(talks[i], kShort),
                  name + ": turn " + std::to_string(turn) + " of conversation " +
                      std::to_string(i));
            if (turn > 0) { reused += result.reused_prompt_tokens > prompts[i].size() ? 1 : 0; }
            talks[i] = joined(joined(talks[i], result.generated_token_ids), question);
        }
    }
    check(reused == 2 * talks.size(), name + ": a conversation's state was not found again");

    RequestOptions tripping = request(kLong, false);
    tripping.execution.speculation =
        RequestSpeculation{.draft_tokens = 3, .acceptance_floor = 1000.0};
    auto drafting = engine.submit(engine.prepare_tokens(prompts[3]), request(kLong, false));
    const GenerationResult plain = engine.generate(engine.prepare_tokens(prompts[0]), tripping);
    check(plain.speculative.watchdog_tripped && plain.speculative.rounds > 0 &&
              plain.generated_token_ids == whole,
          name + ": a request that goes on without drafts");
    check(drafting.wait().generated_token_ids == reference(prompts[3], kLong),
          name + ": the request that keeps drafting beside it");
    std::cout << name << ": done\n";
}

// Two long answers over room for one and a bit.
void run_short_of_room(const std::string& artifact, SpeculativeBackend backend,
                       const std::string& name) {
    constexpr std::uint32_t kOutputs = 2600;
    std::vector<Tokens> prompts, said;
    std::uint64_t preemptions = 0;
    {
        EngineOptions options   = engine_options(artifact, backend, kContext);
        options.kv_lease_window = 256;
        Engine engine(options);
        std::vector<GenerationHandle> both;
        for (int i : {1, 2}) {
            prompts.push_back(engine.tokenize_text(kPrompts[i]));
            both.push_back(
                engine.submit(engine.prepare_tokens(prompts.back()), request(kOutputs, true)));
        }
        for (GenerationHandle& handle : both) {
            const GenerationResult result = handle.wait();
            preemptions += result.preemptions;
            said.push_back(result.generated_token_ids);
        }
    }
    Engine alone(engine_options(artifact, backend));
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const auto want =
            alone.generate(alone.prepare_tokens(prompts[i]), request(kOutputs, false));
        check(said[i] == want.generated_token_ids,
              name + ": answer " + std::to_string(i) + " of two that share the room of one");
    }
    check(preemptions > 0, name + ": no request left its lane for want of room");
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFERNO_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == 0) {
        std::cout << "SKIP: set NINFERNO_TEST_ARTIFACT\n";
        return 77;
    }
    std::cout << std::unitbuf;
    try {
        const test::RealArtifact& parts = test::real_artifact(artifact);
        bool any                        = false;
        for (const auto& [backend, name] : {std::pair{SpeculativeBackend::Mtp, "MTP"},
                                            std::pair{SpeculativeBackend::DFlash, "DFlash"},
                                            std::pair{SpeculativeBackend::DFlash2, "DFlash2"}}) {
            if (!parts.has(backend)) { continue; }
            run(artifact, backend, name);
            run_short_of_room(artifact, backend, name);
            any = true;
        }
        if (!any) {
            std::cout << "SKIP: the artifact has no drafter\n";
            return 77;
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
