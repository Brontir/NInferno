// A prefill call that runs past the captures of a turn (RequestControl::Prefill::Ahead): the
// sequence stands at the first capture while the state and the hidden of the next stops, the
// drafter's features past it and, on the prompt's last call, the first token wait. What the engine
// does with a request in between: a cancel, a capture it declines, a second lane at a capture of
// its own, a mask and log probabilities of the late token, the drafter's context. Over the
// state-only model (state_only_engine.h): a GPU, no artifact.

#include "structured/output_constraint.h"
#include "state_only_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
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

// The same tokens with the same log probabilities, where the request asked for them.
bool same_answer(const ninferno::GenerationResult& a, const ninferno::GenerationResult& b) {
    const auto same = [](const auto& x, const auto& y) {
        return x.token == y.token && x.logprob == y.logprob;
    };
    return a.generated_token_ids == b.generated_token_ids &&
           std::equal(a.logprobs.begin(), a.logprobs.end(), b.logprobs.begin(), b.logprobs.end(),
                      [&](const auto& x, const auto& y) {
                          return same(x, y) && std::equal(x.top.begin(), x.top.end(), y.top.begin(),
                                                          y.top.end(), same);
                      });
}

rt::ResolvedRequestOptions with_logprobs(std::uint32_t count) {
    rt::ResolvedRequestOptions request;
    request.execution.sampling.logprobs = count;
    return request;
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

void test_answers() {
    Served engine(engine_options(2, 8));
    const auto text  = prompt(1, 1500, {896, 960});
    const auto first = engine.run(text, 24), again = engine.run(text, 24);
    const auto cold = engine.run(text, 24, false);
    std::cout << "answers: reused " << again.reused_prompt_tokens << ", " << cold.content << "\n";
    check(first.generated_token_ids == cold.generated_token_ids &&
              again.generated_token_ids == cold.generated_token_ids,
          "answers: the same prompt, another answer");
    check(again.reused_prompt_tokens != 0, "answers: nothing was reused");
    // A prompt that ends where the call was cut samples from the hidden kept there.
    for (const std::uint32_t at : {896U, 960U}) {
        const auto warm = engine.run(prompt(1, at), 4), plain = engine.run(prompt(1, at), 4, false);
        const std::string where =
            "answers: a prompt that ends at the capture at " + std::to_string(at);
        check(warm.reused_prompt_tokens == at,
              where + " reused " + std::to_string(warm.reused_prompt_tokens));
        check(warm.generated_token_ids == plain.generated_token_ids, where + ": another answer");
    }
    check_state(engine, "answers");
}

// A request is cancelled while its lane is ahead. The engine is held in the call that ran past two
// captures or in the first, second or third decode round after it, of the request beside: the lane
// stands before its first capture, behind it, behind the second or at the prompt's end. The cache
// has room for every state, so one that is lost was not given up for another.
void test_cancel_ahead() {
    std::atomic<Gate*> gate{nullptr}; // where the engine is to be held, until it is
    std::uint32_t stage  = 0;         // in the call, or in this decode round after it
    std::uint32_t rounds = 0;         // still to come before that
    Served engine(engine_options(2, 80));
    engine.model().after_call = [&](std::uint32_t, std::uint32_t end, std::size_t passed) {
        if (end != 600 || passed != 2 || gate == nullptr || rounds != 0) { return; }
        rounds = stage;
        if (rounds == 0) { gate.exchange(nullptr)->arrive(); }
    };
    engine.model().in_decode = [&] {
        if (rounds != 0 && --rounds == 0) { gate.exchange(nullptr)->arrive(); }
    };
    auto beside = engine.submit(prompt(1000, 40), 1500);
    // Two prompts at once would share a call, which passes no capture.
    while (engine.stats().decode_rounds == 0) { std::this_thread::yield(); }
    std::array<std::uint32_t, 4> kept{};
    for (std::uint32_t round = 0; round < 24; ++round) {
        const auto text = prompt(2000 + round, 600, {384, 448});
        Gate here;
        stage = round % 4U;
        gate  = &here;
        {
            auto cancelled = engine.submit(text, 8);
            if (!here.wait()) {
                check(false, "cancel: no call ran past two captures");
                here.open();
                return;
            }
        }
        here.open();
        const auto again = engine.run(text, 8), cold = engine.run(text, 8, false);
        check(again.generated_token_ids == cold.generated_token_ids,
              "cancel, round " + std::to_string(round) + ": another answer after " +
                  std::to_string(again.reused_prompt_tokens) + " reused tokens");
        kept[stage] += again.reused_prompt_tokens != 0 ? 1U : 0U;
    }
    const auto rest = beside.wait(nullptr, {}), cold = engine.run(prompt(1000, 40), 1500, false);
    check(rest.generated_token_ids == cold.generated_token_ids,
          "cancel: the request beside it gave another answer");
    std::cout << "cancel: of 6 each kept a prefix in the call " << kept[0] << ", a round later "
              << kept[1] << ", two " << kept[2] << ", three " << kept[3] << '\n';
    check(kept == std::array<std::uint32_t, 4>{6, 6, 6, 6}, "cancel: a prefix was lost");
    check_state(engine, "cancel");
}

// Two prompts read in turns, `second` submitted while the engine is held in the first call of
// `first`; `calls` are the model's prefill calls in their order.
struct Call {
    std::uint32_t begin = 0, end = 0;
    std::size_t passed                               = 0;
    friend bool operator==(const Call&, const Call&) = default;
};

struct Turns {
    ninferno::GenerationResult first, second;
    std::vector<Call> calls;
};

Turns in_turns(Served& engine, const qwen::PreparedPromptData& first,
               const qwen::PreparedPromptData& second) {
    Turns out;
    Gate gate;
    engine.model().after_call = [&](std::uint32_t begin, std::uint32_t end, std::size_t passed) {
        if (out.calls.empty()) { gate.arrive(); }
        out.calls.push_back({begin, end, passed});
    };
    auto one = engine.submit(first, 8, true, with_logprobs(2));
    check(gate.wait(), "two lanes: the first prompt was not read");
    auto two = engine.submit(second, 8, true, with_logprobs(2));
    gate.open();
    out.first                 = one.wait(nullptr, {});
    out.second                = two.wait(nullptr, {});
    engine.model().after_call = {};
    return out;
}

void check_calls(const std::vector<Call>& calls, const std::vector<Call>& expected,
                 const std::string& where) {
    std::cout << where << ":";
    for (const Call& call : calls) {
        std::cout << " [" << call.begin << ", " << call.end << ") past " << call.passed;
    }
    std::cout << '\n';
    check(calls == expected, where + ": the calls did not come in the order this case is about");
}

// One lane's call runs past two captures while another lane has a capture of its own. Nobody is
// admitted while a captured state waits for its lane's next call, so each prompt has a call before.
void test_two_lanes() {
    ninferno::EngineOptions options = engine_options(2, 16);
    options.concurrent_prefill      = true;
    Served engine(options);
    const auto same = [&](const qwen::PreparedPromptData& text,
                          const ninferno::GenerationResult& answer, const std::string& which) {
        check(answer.logprobs.size() == 8 &&
                  same_answer(answer, engine.run(text, 8, false, with_logprobs(2))),
              "two lanes: " + which + " got another answer");
    };
    {
        // The other lane has just forked the state it kept at 1472. A capture is refused beside an
        // open fork, so the fork is settled first: the call that ran past two keeps both.
        const std::string where = "two captures beside another lane's fork";
        const auto other = prompt(3000, 1900, {1472}), ahead = prompt(3001, 1600, {1408, 1472});
        const Turns turns = in_turns(engine, other, ahead);
        check_calls(turns.calls,
                    {{0, 1024, 0}, {0, 1024, 0}, {1024, 1472, 0}, {1024, 1600, 2}, {1472, 1900, 0}},
                    where);
        same(other, turns.first, "the lane at its own capture");
        same(ahead, turns.second, "the lane beside the fork");
        const auto early = engine.run(fork(ahead, 1440, 3002), 1);
        const auto late  = engine.run(fork(ahead, 1504, 3003), 1);
        std::cout << "  reused " << early.reused_prompt_tokens << " and "
                  << late.reused_prompt_tokens << '\n';
        check(early.reused_prompt_tokens == 1408, "two lanes: the first capture was not kept");
        check(late.reused_prompt_tokens == 1472, "two lanes: the second capture was not kept");
        check_state(engine, where);
    }
    {
        // Both have two captures within one call: what waits on the device is one lane's at a time.
        const std::string where = "two lanes with captures within a call";
        const auto one = prompt(3010, 1600, {1408, 1472}), two = prompt(3011, 1600, {1408, 1472});
        const Turns turns = in_turns(engine, one, two);
        check_calls(turns.calls,
                    {{0, 1024, 0},
                     {0, 1024, 0},
                     {1024, 1600, 2},
                     {1024, 1408, 0},
                     {1408, 1472, 0},
                     {1472, 1600, 0}},
                    where);
        same(one, turns.first, "the lane ahead");
        same(two, turns.second, "the lane beside it");
        check_state(engine, where);
    }
}

// The last call of a prompt samples its first token and runs past two captures: the token, its log
// probabilities and the mask it was sampled under wait while another lane decodes.
void test_late_first_token() {
    Served engine(engine_options(2, 12));
    const rt::ResolvedRequestOptions few = with_logprobs(1), many = with_logprobs(3);
    auto beside = engine.submit(prompt(4000, 40), 1500, true, few);
    // Capital letters only: the model itself never says one.
    const ninferno::structured::ConstraintCompiler compiler(grammar_vocabulary(), {});
    ninferno::OutputConstraintSpec spec;
    spec.kind                         = ninferno::OutputConstraintKind::Regex;
    spec.definition                   = "[A-Z]{6}";
    rt::ResolvedRequestOptions masked = many;
    masked.constraint.compiled =
        std::make_shared<const ninferno::OutputConstraint>(compiler.compile(spec), &compiler);

    std::size_t late          = 0;
    engine.model().after_call = [&](std::uint32_t, std::uint32_t end, std::size_t passed) {
        if (end == 600 && passed == 2) { ++late; }
    };
    for (std::uint32_t round = 0; round < 8; ++round) {
        const bool mask         = round % 2U == 1U;
        const auto& request     = mask ? masked : many;
        const std::string where = std::string("a late first token, round ") + std::to_string(round);
        const auto text         = prompt(4001 + round, 600, {384, 448});
        const auto warm         = engine.run(text, 6, true, request);
        auto plain              = text;
        plain.context_cache     = {};
        const auto cold         = engine.run(plain, 6, false, request);
        check(!warm.logprobs.empty() && same_answer(warm, cold), where + ": another answer");
        if (mask) {
            check(warm.content.size() == 6 &&
                      std::all_of(warm.content.begin(), warm.content.end(),
                                  [](char c) { return c >= 'A' && c <= 'Z'; }) &&
                      !warm.constraint.violated,
                  where + ": '" + warm.content +
                      "' broke its grammar: " + warm.constraint.violation);
        }
    }
    engine.model().after_call = {};
    check(late == 8,
          "a late first token: " + std::to_string(late) + " of 8 calls ran past the captures");
    const auto rest = beside.wait(nullptr, {});
    check(same_answer(rest, engine.run(prompt(4000, 40), 1500, false, few)),
          "a late first token: the request beside it gave another answer");
    check_state(engine, "a late first token");
}

// A drafter's context is appended up to where the sequence stands: at each stop a call ran past,
// from the features the call left there. A request that goes on from the second capture finds the
// rows of both.
void test_drafter_context() {
    ninferno::EngineOptions options  = engine_options(1, 8);
    options.speculative.backend      = ninferno::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens = 3;
    Served engine(options);
    const auto text = prompt(5000, 600, {384, 448}), on = fork(text, 500, 5001);
    (void)engine.run(text, 1);
    check(engine.model().contexts == 3,
          "the drafter's context: " + std::to_string(engine.model().contexts) +
              " appends for a call with two captures inside");
    const auto warm = engine.run(on, 1), cold = engine.run(on, 1, false);
    check(warm.reused_prompt_tokens == 448,
          "the drafter's context: the second capture was not kept");
    check(warm.generated_token_ids == cold.generated_token_ids,
          "the drafter's context: another answer");
    check_state(engine, "the drafter's context");
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::cout << "SKIP: no CUDA device\n";
            return 77;
        }
        test_answers();
        test_cancel_ahead();
        test_two_lanes();
        test_late_first_token();
        test_drafter_context();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK prefill ahead\n" : "FAIL prefill ahead\n");
    return failures == 0 ? 0 : 1;
}
