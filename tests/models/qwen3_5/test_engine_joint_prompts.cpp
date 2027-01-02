// Short prompts that wait at once are read in one call (ProgramImpl::prefill_joint): each request
// then stands where it would after a call of its own, and takes its captures and its first token in
// turn. The whole engine over the state-only model (state_only_engine.h), which finds a request
// that reads another one's rows or state: a GPU, no artifact.

#include "structured/output_constraint.h"
#include "state_only_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace ninferno::test::state_only;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

void check_state(Served& engine, const std::string& where) {
    for (const std::string& fault : engine.model().texts.take_faults()) {
        check(false, where + ": " + fault);
    }
}

// Holds the engine inside a model call until it is let go.
class Gate {
public:
    void arrive() {
        std::unique_lock lock(mutex_);
        arrived_ = true;
        changed_.notify_all();
        changed_.wait(lock, [&] { return open_; });
    }

    [[nodiscard]] bool wait() {
        std::unique_lock lock(mutex_);
        return changed_.wait_for(lock, std::chrono::seconds(30), [&] { return arrived_; });
    }

    void open() {
        const std::lock_guard lock(mutex_);
        open_ = true;
        changed_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool arrived_ = false;
    bool open_    = false;
};

constexpr std::uint32_t kFirst = 900; // the length of the prompt that the others wait behind

struct Ask {
    qwen::PreparedPromptData text;
    std::uint32_t tokens = 6;
    bool constrained     = false;
};

rt::ResolvedRequestOptions options_of(const Ask& ask) {
    rt::ResolvedRequestOptions request;
    request.execution.sampling.logprobs = 2;
    if (ask.constrained) {
        static const ninferno::structured::ConstraintCompiler compiler(grammar_vocabulary(), {});
        ninferno::OutputConstraintSpec spec;
        spec.kind       = ninferno::OutputConstraintKind::Regex;
        spec.definition = "[A-Z]{6}";
        request.constraint.compiled =
            std::make_shared<const ninferno::OutputConstraint>(compiler.compile(spec), &compiler);
    }
    return request;
}

bool same_answer(const ninferno::GenerationResult& a, const ninferno::GenerationResult& b) {
    const auto same = [](const auto& x, const auto& y) {
        return x.token == y.token && x.logprob == y.logprob;
    };
    return a.generated_token_ids == b.generated_token_ids &&
           std::equal(a.logprobs.begin(), a.logprobs.end(), b.logprobs.begin(), b.logprobs.end(),
                      same);
}

// Sends `asks` while the engine reads another prompt, so that they wait together.
std::vector<ninferno::GenerationResult> burst(Served& engine, std::uint32_t seed,
                                              const std::vector<Ask>& asks) {
    Gate gate;
    bool held                 = false;
    engine.model().after_call = [&](std::uint32_t, std::uint32_t end, std::size_t) {
        if (end != kFirst || std::exchange(held, true)) { return; }
        gate.arrive();
    };
    auto first = engine.submit(prompt(seed, kFirst), 1, false);
    check(gate.wait(), "the first prompt was not read");
    std::vector<Served::Core::Submission> sent;
    for (const Ask& ask : asks) {
        sent.push_back(engine.submit(ask.text, ask.tokens, true, options_of(ask)));
    }
    gate.open();
    std::vector<ninferno::GenerationResult> out;
    for (auto& one : sent) { out.push_back(one.wait(nullptr, {})); }
    (void)first.wait(nullptr, {});
    engine.model().after_call = {};
    return out;
}

ninferno::EngineOptions options_with(ninferno::SpeculativeBackend drafter) {
    ninferno::EngineOptions options = engine_options(8, 40);
    options.speculative.backend     = drafter;
    if (drafter != ninferno::SpeculativeBackend::None) { options.speculative.draft_tokens = 3; }
    return options;
}

// Seven prompts of 40 to 100 tokens, some with a place to keep inside, one with a grammar; then
// others that go on from what those left.
void test_burst(ninferno::SpeculativeBackend drafter, const std::string& name,
                std::uint32_t tokens) {
    Served engine(options_with(drafter));
    std::vector<Ask> asks, next;
    for (std::uint32_t i = 0; i < 7; ++i) {
        auto text = i % 2 == 0 ? prompt(100 + i, 70 + 5 * i, {64}) : prompt(100 + i, 40 + 7 * i);
        next.push_back({.text = fork(text, i % 2 == 0 ? 66U : 30U, 200 + i), .tokens = tokens});
        // One token under the grammar, the call's own: this model waits for the device inside a
        // round, where the host has yet to release the mask of a row in the same round.
        asks.push_back(
            {.text = std::move(text), .tokens = i == 3 ? 1U : tokens, .constrained = i == 3});
    }
    // What each request goes on from where they come one at a time.
    std::vector<std::uint32_t> reused;
    {
        Served apart(options_with(drafter));
        for (const Ask& ask : asks) {
            (void)apart.run(ask.text, ask.tokens, true, options_of(ask));
        }
        for (const Ask& ask : next) {
            reused.push_back(
                apart.run(ask.text, ask.tokens, true, options_of(ask)).reused_prompt_tokens);
        }
    }
    check(*std::max_element(reused.begin(), reused.end()) == 64, name + ": nothing was kept");
    std::uint32_t seed = 7000;
    for (const auto* round : {&asks, &next}) {
        const std::size_t calls = engine.model().joint_calls, rows = engine.model().joint_rows;
        const auto together = burst(engine, seed++, *round);
        // One call reads them all, past the places that are kept inside them.
        check(engine.model().joint_calls == calls + 1 && engine.model().joint_rows - rows == 7,
              name + ": " + std::to_string(engine.model().joint_rows - rows) + " prompts in " +
                  std::to_string(engine.model().joint_calls - calls) + " joint calls");
        for (std::size_t i = 0; i < round->size(); ++i) {
            const Ask& ask   = (*round)[i];
            const auto alone = engine.run(ask.text, ask.tokens, false, options_of(ask));
            check(round == &asks || together[i].reused_prompt_tokens == reused[i],
                  name + ": prompt " + std::to_string(i) + " goes on from " +
                      std::to_string(together[i].reused_prompt_tokens) + " tokens, not " +
                      std::to_string(reused[i]));
            check(same_answer(together[i], alone),
                  name + ": prompt " + std::to_string(i) + " has another answer than alone: '" +
                      together[i].content + "', not '" + alone.content + "' " +
                      together[i].constraint.violation);
        }
    }
    check_state(engine, name);
}

// A prompt that begins as one being read does waits for it where that saves its reading, and is
// read beside it where little would be saved (kJointPromptShared).
void test_shared_beginning() {
    for (const std::uint32_t common : {512U, 128U}) {
        ninferno::EngineOptions options = options_with(ninferno::SpeculativeBackend::None);
        options.context_cache.max_shared_prefixes = 4;
        Served engine(options);
        auto text = prompt(500 + common, common + 80);
        text.context_cache.opportunities.push_back(
            {.kind        = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
             .evidence    = ninferno::SharedCandidateEvidence::ExplicitBoundary,
             .frontier    = common,
             .input_order = 0});
        const std::vector<Ask> asks{{.text = text}, {.text = fork(text, common + 2, 900)}};
        const auto together = burst(engine, 7200 + common, asks);
        const bool waits    = common >= ninferno::runtime::kJointPromptShared;
        check(together[1].reused_prompt_tokens == (waits ? common : 0U) &&
                  (engine.model().joint_calls == 0) == waits,
              "beside one with the same " + std::to_string(common) +
                  " tokens a prompt goes on from " +
                  std::to_string(together[1].reused_prompt_tokens) + " after " +
                  std::to_string(engine.model().joint_calls) + " joint calls");
        check_state(engine, "a shared beginning");
    }
}

// A prompt too long to share waits for the short ones, and has its own answer.
void test_long_beside_short() {
    Served engine(options_with(ninferno::SpeculativeBackend::None));
    const std::vector<Ask> asks{{.text = prompt(300, 60)},
                                {.text = prompt(301, 3000, {1024})},
                                {.text = prompt(302, 61)},
                                {.text = prompt(303, 450)}};
    const auto together = burst(engine, 7100, asks);
    for (std::size_t i = 0; i < asks.size(); ++i) {
        check(same_answer(together[i],
                          engine.run(asks[i].text, asks[i].tokens, false, options_of(asks[i]))),
              "a long prompt among short ones: another answer for " + std::to_string(i));
    }
    check_state(engine, "a long prompt among short ones");
}

// With fewer places for states on the card than requests a prompt's state goes over the bus, and
// the prompts are read together only where the copies cost little beside a call
// (joint_prompts_pay).
void test_states_on_host() {
    using namespace std::chrono_literals;
    namespace rt = ninferno::runtime;

    struct Case {
        std::uint32_t states;
        bool slow_bus;
        bool joins;
    };

    for (const Case& c : {Case{7, false, true}, Case{7, true, false}, Case{8, true, true}}) {
        ninferno::EngineOptions options          = options_with(ninferno::SpeculativeBackend::None);
        options.context_cache.device_state_slots = c.states;
        rt::ContextMachineCostModel cost         = rt::generic_context_machine_cost_model();
        if (c.slow_bus) {
            for (auto& way : cost.transfer) { way.batch_ns = 1'000'000'000; }
        }
        Served engine(options, 1024, 0, cost); // 4 MB a state
        // A short prompt by itself, in a call of 30 ms, and a step without one for its last tokens.
        engine.model().after_call = [](auto...) { std::this_thread::sleep_for(30ms); };
        (void)engine.run(prompt(399, 70, {64}), 1);
        std::vector<Ask> asks;
        for (std::uint32_t i = 0; i < 4; ++i) { asks.push_back({.text = prompt(400 + i, 60 + i)}); }
        const auto together    = burst(engine, 7150, asks);
        const std::string name = std::to_string(c.states) + " states on the card" +
                                 (c.slow_bus ? " behind a slow bus" : "");
        check((engine.model().joint_calls != 0) == c.joins,
              name + ": joint calls " + std::to_string(engine.model().joint_calls));
        for (std::size_t i = 0; i < asks.size(); ++i) {
            check(same_answer(together[i],
                              engine.run(asks[i].text, asks[i].tokens, false, options_of(asks[i]))),
                  name + ": another answer for " + std::to_string(i));
        }
        check_state(engine, name);
    }
}

// Requests are dropped while the engine is in the call that reads them with others.
void test_drop() {
    Served engine(options_with(ninferno::SpeculativeBackend::DFlash));
    for (std::uint32_t round = 0; round < 6; ++round) {
        Gate behind, inside;
        bool held = false, met = false;
        engine.model().after_call = [&](std::uint32_t, std::uint32_t end, std::size_t) {
            if (end == kFirst && !std::exchange(held, true)) { behind.arrive(); }
            if (end == 77 && !std::exchange(met, true)) { inside.arrive(); }
        };
        auto first = engine.submit(prompt(7200 + round, kFirst), 1, false);
        check(behind.wait(), "the first prompt was not read");
        std::vector<std::optional<Served::Core::Submission>> sent;
        std::vector<qwen::PreparedPromptData> texts;
        for (std::uint32_t i = 0; i < 5; ++i) {
            texts.push_back(i % 2 == 0 ? prompt(7300 + 10 * round + i, i == 2 ? 77 : 80, {64})
                                       : prompt(7300 + 10 * round + i, i == 3 ? 77 : 50));
            sent.emplace_back(engine.submit(texts.back(), 1));
        }
        behind.open();
        check(inside.wait(), "no call read a prompt of 77 tokens");
        sent[round % 5].reset();
        sent[(round + 2) % 5].reset();
        inside.open();
        for (std::size_t i = 0; i < sent.size(); ++i) {
            if (!sent[i]) { continue; }
            const auto got = sent[i]->wait(nullptr, {});
            check(got.generated_token_ids == engine.run(texts[i], 1, false).generated_token_ids,
                  "a request beside a dropped one has another answer");
        }
        (void)first.wait(nullptr, {});
        engine.model().after_call = {};
        // What the dropped ones left behind is theirs, or nothing.
        for (const auto& text : texts) {
            check(engine.run(text, 1).generated_token_ids ==
                      engine.run(text, 1, false).generated_token_ids,
                  "a dropped prompt sent again has another answer");
        }
    }
    check(engine.model().joint_calls != 0, "nothing was read jointly beside the dropped requests");
    check_state(engine, "dropped requests");
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::cout << "SKIP: no CUDA device\n";
            return 77;
        }
        test_burst(ninferno::SpeculativeBackend::None, "no drafter", 6);
        test_burst(ninferno::SpeculativeBackend::DFlash, "DFlash", 1);
        test_burst(ninferno::SpeculativeBackend::Mtp, "MTP", 1);
        test_shared_beginning();
        test_long_beside_short();
        test_states_on_host();
        test_drop();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK joint prompts\n" : "FAIL joint prompts\n");
    return failures == 0 ? 0 : 1;
}
