// The tokens a checkpoint says are never generated (generation_config.json's suppress_tokens), on a
// real model: the list is put in place of the checkpoint's by NINFERNO_DEBUG_SUPPRESS_TOKENS and
// names the tokens the model likes best, those it writes most often, so nearly every round meets
// one. None may come back, from plain rounds and from drafted ones, greedy and sampled, one request
// and several, against a logit_bias in its favour, nor among the top log probabilities; and under
// exact activations the drafted answers are the plain ones.
//
// NINFERNO_TEST_SUPPRESS_ARTIFACT names the artifact; without it the test skips.
// NINFERNO_TEST_SUPPRESS_BACKEND: none (the default), mtp, dflash or dflash2; _K: the draft depth
// (3); _DRAFTER: a drafter apart.

#include "ninferno/engine.h"
#include "support/engine_options.h"
#include "support/posix.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninferno::GenerationResult;
using ninferno::SpeculativeBackend;
using ninferno::TokenId;

constexpr std::uint32_t kOutputs  = 200;
constexpr std::size_t kFavourites = 6;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cout << "FAIL: " << message << std::endl;
    ++failures;
}

std::string env(const char* name, const std::string& fallback) {
    const char* const value = std::getenv(name);
    return value != nullptr && *value != 0 ? std::string(value) : fallback;
}

void suppress(const std::vector<TokenId>& tokens) {
    std::string list = "[";
    for (const TokenId id : tokens) { list += (list.size() > 1 ? "," : "") + std::to_string(id); }
    list += "]";
    setenv("NINFERNO_DEBUG_SUPPRESS_TOKENS", list.c_str(), 1);
}

SpeculativeBackend backend() {
    const std::string name = env("NINFERNO_TEST_SUPPRESS_BACKEND", "none");
    if (name == "none") { return SpeculativeBackend::None; }
    if (name == "mtp") { return SpeculativeBackend::Mtp; }
    if (name == "dflash") { return SpeculativeBackend::DFlash; }
    if (name == "dflash2") { return SpeculativeBackend::DFlash2; }
    throw std::invalid_argument("NINFERNO_TEST_SUPPRESS_BACKEND: none, mtp, dflash or dflash2");
}

ninferno::EngineOptions options_for(const std::string& artifact, SpeculativeBackend drafts) {
    ninferno::EngineOptions options = ninferno::test::engine_options();
    options.artifact_path           = artifact;
    options.activations             = ninferno::ActivationMode::Exact;
    options.max_context             = 1024;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(4 * 1024);
    options.prefill_chunk           = 256;
    options.max_concurrency         = 4;
    options.context_cache.disable();
    options.speculative.backend = drafts;
    if (drafts != SpeculativeBackend::None) {
        options.speculative.draft_tokens =
            static_cast<std::uint32_t>(std::stoul(env("NINFERNO_TEST_SUPPRESS_K", "3")));
        options.speculative.drafter = env("NINFERNO_TEST_SUPPRESS_DRAFTER", "");
    }
    return options;
}

ninferno::PreparedPrompt ask(const ninferno::Engine& engine, const std::string& text) {
    ninferno::PromptInput input;
    ninferno::ChatMessage message;
    message.role = ninferno::ChatRole::User;
    message.parts.push_back({.text = text});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return engine.prepare(std::move(input));
}

const std::vector<std::string> kQuestions = {
    "Name twenty rivers with the countries they flow through and their length in kilometers, one a "
    "line.",
    "Write a Python class for a circle with area, perimeter and scale. Only the code.",
    "Explain to a school class how a tide comes about. About 150 words."};

ninferno::RequestOptions request(float temperature) {
    ninferno::RequestOptions out;
    out.execution.requested_output_tokens = kOutputs;
    out.execution.sampling.temperature    = temperature;
    out.execution.sampling.seed           = 11;
    return out;
}

void run(const std::string& artifact) {
    // What the model writes most often where nothing is held back.
    std::vector<TokenId> favourites;
    std::vector<std::vector<TokenId>> free;
    {
        suppress({});
        ninferno::Engine engine(options_for(artifact, SpeculativeBackend::None));
        std::map<TokenId, int> count;
        for (const std::string& question : kQuestions) {
            free.push_back(
                engine.generate(ask(engine, question), request(0.0F)).generated_token_ids);
            // The last token may be a stop, which has to stay.
            for (std::size_t i = 0; i + 1 < free.back().size(); ++i) { ++count[free.back()[i]]; }
        }
        std::vector<std::pair<int, TokenId>> order;
        for (const auto& [token, times] : count) { order.emplace_back(times, token); }
        std::sort(order.rbegin(), order.rend());
        for (std::size_t i = 0; i < std::min(kFavourites, order.size()); ++i) {
            favourites.push_back(order[i].second);
            std::cout << "held back: " << order[i].second << " \""
                      << engine.token_bytes(std::vector<TokenId>{order[i].second}).front()
                      << "\", written " << order[i].first << " times\n";
        }
    }
    check(favourites.size() == kFavourites, "the answers are too short to choose from");
    suppress(favourites);

    const auto absent = [&](const GenerationResult& result, const std::string& where) {
        const auto held = [&](TokenId id) {
            return std::find(favourites.begin(), favourites.end(), id) != favourites.end();
        };
        check(result.generated_token_ids.size() > 1, where + ": no answer");
        check(std::none_of(result.generated_token_ids.begin(), result.generated_token_ids.end(),
                           held),
              where + ": a token held back was generated");
        for (const auto& entry : result.logprobs) {
            check(std::none_of(entry.top.begin(), entry.top.end(),
                               [&](const auto& other) { return held(other.token); }),
                  where + ": a token held back among the top log probabilities");
        }
    };
    std::vector<std::vector<TokenId>> plain;
    for (const SpeculativeBackend drafts : {SpeculativeBackend::None, backend()}) {
        const bool drafted = drafts != SpeculativeBackend::None;
        if (!drafted && !plain.empty()) { break; }
        const std::string mode = drafted ? "drafted, " : "plain, ";
        ninferno::Engine engine(options_for(artifact, drafts));
        std::size_t tokens = 0, rounds = 0;
        for (std::size_t q = 0; q < kQuestions.size(); ++q) {
            const auto result       = engine.generate(ask(engine, kQuestions[q]), request(0.0F));
            const std::string where = mode + "question " + std::to_string(q);
            absent(result, where);
            check(result.generated_token_ids != free[q], where + ": the answer did not change");
            tokens += result.generated_token_ids.size();
            rounds += result.speculative.rounds;
            if (drafted) {
                check(result.generated_token_ids == plain[q], where + ": not the plain answer");
            } else {
                plain.push_back(result.generated_token_ids);
            }
        }
        ninferno::RequestOptions wide       = request(1.0F);
        wide.execution.sampling.logprobs    = 20;
        ninferno::RequestOptions asked      = request(1.0F);
        asked.execution.sampling.logit_bias = {{.token = favourites.front(), .bias = 100.0F}};
        absent(engine.generate(ask(engine, kQuestions[0]), wide), mode + "with log probabilities");
        absent(engine.generate(ask(engine, kQuestions[1]), asked), mode + "asked for one of them");
        std::vector<ninferno::GenerationHandle> together;
        for (std::size_t i = 0; i < 4; ++i) {
            together.push_back(engine.submit(ask(engine, kQuestions[i % kQuestions.size()]),
                                             request(i % 2 == 0 ? 0.0F : 1.0F)));
        }
        for (std::size_t i = 0; i < together.size(); ++i) {
            absent(together[i].wait(), mode + "one of four, " + std::to_string(i));
        }
        std::cout << mode << tokens << " tokens";
        if (drafted) { std::cout << " in " << rounds << " rounds"; }
        std::cout << std::endl;
    }
}

} // namespace

int main() {
    const std::string artifact = env("NINFERNO_TEST_SUPPRESS_ARTIFACT", "");
    if (artifact.empty()) {
        std::cout << "SKIP: NINFERNO_TEST_SUPPRESS_ARTIFACT is not set\n";
        return 77;
    }
    try {
        run(artifact);
    } catch (const std::exception& error) { check(false, error.what()); }
    std::cout << (failures == 0 ? "ok" : std::to_string(failures) + " failures") << std::endl;
    return failures == 0 ? 0 : 1;
}
