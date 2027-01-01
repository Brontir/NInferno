// One conversation down every path the context cache has, on real models of any family. A greedy
// answer must not depend on where its prompt's state came from:
//
//   cold      the prompt is computed whole
//   cached    it goes on from what the same prompt, or the turn before it, left on the card
//   host      the same after other prompts pushed that off the card: it comes back from the host
//   preempted the request leaves its lane for want of KV pages in the middle of its answer, and
//             resumes from its text beside or after an older answer
//
// Each of the last three must be seen in the counters, or the test fails. Four
// conversations of two turns: tools called and answered, a long text with a question, a short
// question with the model's own thinking, a file written by one call. A fifth, about a picture,
// where the artifact sees and under exact alone: a scorer takes no picture.
//
// Under --activations exact the answers are equal token for token. Under fast a prompt that goes on
// from the cache runs calls of another width than a cold one, and int8 or 4-bit activations are
// not width-invariant: there both tokens of a first difference are scored on the text before it by
// a CausalScoring engine under exact activations, and a gap above kBugGap fails. Some models stand
// on an edge there: Qwen4 35B and Gemma 4 26B move a token by several nats when only a round's
// width or the KV format changes, in llama.cpp as well (#2297). So a gap is judged only where exact
// itself holds: with a second KV format it is the same to within kHolds, or below kBugGap as well.
// The others are printed and counted.
//
// NINFERNO_TEST_CACHE_PATHS_ARTIFACTS names the artifacts, joined by ':'; without it the test
// skips. NINFERNO_TEST_CACHE_PATHS_ACTIVATIONS: exact, fast or both (the default).
// NINFERNO_TEST_CACHE_PATHS_CONVERSATIONS: only some of the conversations, by name.

#include "artifact/reader.h"
#include "ninferno/engine.h"
#include "support/engine_options.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <future>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninferno::ActivationMode;
using ninferno::ChatMessage;
using ninferno::ChatRole;
using ninferno::TokenId;

constexpr std::uint32_t kContext = 4096; // and the KV pool of every engine here
constexpr std::uint32_t kPage    = 64;   // tokens of a KV page
// A preemption's older answer, and the pages both answers share past their prompts. A lease holds
// two pages past its answer's last, at most what the whole answer takes: six for the older one. Of
// nine the subject still gets three, so it leaves after 64 tokens of its answer at the earliest,
// and after 192 at the latest, however far the older one is by then.
constexpr std::uint32_t kOutputs      = 320;
constexpr std::uint32_t kOlderOutputs = 384;
constexpr std::uint32_t kBothPages    = 9;
constexpr std::uint32_t kLongEnough   = 200;
// Nats a token of fast may lie under exact's best: ninferno_fast_against_exact_real_test's bar.
constexpr double kBugGap = 3.0;
constexpr double kHolds  = 1.0; // between the gaps exact finds with two KV formats, as there

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cout << "FAIL: " << message << std::endl;
    ++failures;
}

ChatMessage said(ChatRole role, std::string text) {
    ChatMessage message;
    message.role = role;
    message.parts.push_back({.text = std::move(text)});
    return message;
}

// A text that is not twice the same: a prompt of any length, or what fills the cache.
std::string ledger(std::uint32_t seed, std::uint32_t lines) {
    constexpr const char* kShips[] = {"Petrel", "Halcyon", "Marigold", "Osprey", "Tern", "Juno"};
    constexpr const char* kGoods[] = {"lemons", "slate", "rope", "lamp oil", "barley", "glass"};
    std::string out;
    for (std::uint32_t line = 0; line < lines; ++line) {
        const std::uint32_t x = (seed + 1U) * 7919U + line * 104729U;
        out += "Entry " + std::to_string(line + 1U) + ": the " + kShips[x % 6U] + " tied up at " +
               std::to_string(x / 6U % 24U) + " o'clock with " +
               std::to_string(x / 97U % 90U + 3U) + " crates of " + kGoods[x / 13U % 6U] + ".\n";
    }
    return out;
}

struct Conversation {
    const char* name;
    std::vector<ChatMessage> messages;
    std::vector<std::string> tools;
    std::optional<bool> thinking;
    std::uint32_t outputs = kOutputs;
    std::string next; // the user's second turn, after the tools' answers where there are calls
    bool picture = false;
};

std::vector<Conversation> conversations(bool sees) {
    std::vector<Conversation> out;
    out.push_back(
        {.name     = "tools",
         .messages = {said(ChatRole::System, "You answer with the tools you have. Call them for "
                                             "every place asked about, all in one answer."),
                      said(ChatRole::User, "What are the weather and the local time in Lisbon, "
                                           "Oslo, Nairobi, Lima and Osaka?")},
         .tools =
             {R"({"type":"function","function":{"name":"get_weather","description":"The weather in a city now.","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city's name"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}})",
              R"({"type":"function","function":{"name":"get_time","description":"The local time in a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"seconds":{"type":"boolean"}},"required":["city"]}}})"},
         .thinking = false,
         .next     = "Which of them is the warmest? Answer in two sentences."});
    out.push_back({.name     = "a long text",
                   .messages = {said(ChatRole::User,
                                     ledger(3, 45) + "\nSay in a few sentences what this harbor "
                                                     "ledger shows, then name its three largest "
                                                     "cargoes with the entry of each.")},
                   .thinking = false,
                   .next     = "Now copy the first twenty entries word for word, one a line."});
    out.push_back({.name     = "a short question",
                   .messages = {said(ChatRole::User, "A farmer has 17 sheep, sells 9, buys 5 lambs "
                                                     "and loses one. How many animals are left?")},
                   .next     = "And if he had bought twice as many lambs?"});
    // The request whose cold answer once differed from its cached one (Qwen3.5 9B Q4_K_M, a
    // server's own choices): one call that carries a whole file.
    out.push_back(
        {.name     = "a file",
         .messages = {said(ChatRole::User,
                           "Write a Python file /tmp/shapes.py with classes Circle, Square, "
                           "Triangle and Hexagon, each with area, perimeter, scale, __repr__ and "
                           "docstrings, by one call of write_file. No other text.")},
         .tools =
             {R"({"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"overwrite":{"type":"boolean"}},"required":["path","content"]}}})"},
         .thinking = false,
         .outputs  = 1500,
         .next     = "Which of the four classes needs the most code? Answer in one sentence."});
    if (sees) {
        ChatMessage picture = said(ChatRole::User, "Describe this picture in detail, colour by "
                                                   "colour, then write a long story about it.");
        ninferno::MessagePart image;
        image.kind              = ninferno::MessagePartKind::Media;
        image.media.kind        = ninferno::MediaKind::Image;
        image.media.media_type  = "image/x-portable-pixmap";
        image.media.source_name = "picture.ppm";
        constexpr int kSide     = 448;
        const std::string head  = "P6\n448 448\n255\n";
        image.media.bytes.assign(head.begin(), head.end());
        for (int y = 0; y < kSide; ++y) { // a red disc on stripes of green and blue
            for (int x = 0; x < kSide; ++x) {
                const bool disc   = (x - 224) * (x - 224) + (y - 160) * (y - 160) < 90 * 90;
                const bool stripe = y / 32 % 2 == 0;
                for (const int value :
                     {disc ? 220 : 20, stripe && !disc ? 180 : 30, stripe || disc ? 30 : 200}) {
                    image.media.bytes.push_back(static_cast<std::uint8_t>(value));
                }
            }
        }
        picture.parts.insert(picture.parts.begin(), std::move(image));
        out.push_back({.name     = "a picture",
                       .messages = {std::move(picture)},
                       .thinking = false,
                       .next     = "Now tell the story again from the disc's side.",
                       .picture  = true});
    }
    // NINFERNO_TEST_CACHE_PATHS_CONVERSATIONS: only these, by their names joined by ':'.
    if (const char* const only = std::getenv("NINFERNO_TEST_CACHE_PATHS_CONVERSATIONS")) {
        const std::string named = ':' + std::string(only) + ':';
        std::erase_if(out, [&](const Conversation& conversation) {
            return named.find(':' + std::string(conversation.name) + ':') == std::string::npos;
        });
        if (out.empty()) { throw std::invalid_argument("no conversation is named " + named); }
    }
    return out;
}

ninferno::PreparedPrompt prepare(const ninferno::Engine& engine, const Conversation& conversation) {
    ninferno::PromptInput input;
    input.messages                  = conversation.messages;
    input.options.tool_jsons        = conversation.tools;
    input.options.enable_thinking   = conversation.thinking;
    input.context_cache.session_key = conversation.name;
    return engine.prepare(std::move(input));
}

// The conversation a turn on: the answer as a client sends it back, a result for each of its calls,
// the next question.
Conversation next_turn(Conversation conversation, const ninferno::GenerationResult& answer) {
    ChatMessage reply;
    reply.role = ChatRole::Assistant;
    if (!answer.content.empty()) { reply.parts.push_back({.text = answer.content}); }
    reply.reasoning_content = answer.reasoning;
    std::vector<ChatMessage> results;
    for (const ninferno::GeneratedToolCall& call : answer.tool_calls) {
        const std::string id = "call_" + std::to_string(results.size());
        reply.tool_calls.push_back(
            {.id = id, .name = call.name, .arguments_json = call.arguments_json});
        ChatMessage result =
            said(ChatRole::Tool, "{\"value\": " + std::to_string(11 + 3 * results.size()) + "}");
        result.tool_call_id = id;
        results.push_back(std::move(result));
    }
    conversation.messages.push_back(std::move(reply));
    for (ChatMessage& result : results) { conversation.messages.push_back(std::move(result)); }
    conversation.messages.push_back(said(ChatRole::User, conversation.next));
    return conversation;
}

ninferno::RequestOptions greedy(std::uint32_t outputs, bool reuse = true) {
    ninferno::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.allow_prefix_reuse      = reuse;
    options.execution.sampling.temperature    = 0.0F;
    return options;
}

// Whether the picture is asked about.
bool sees(const std::string& artifact, ActivationMode mode) {
    return mode == ActivationMode::Exact &&
           ninferno::artifact::Reader(artifact).directory().components.contains("vision");
}

ninferno::EngineOptions options_for(const std::string& artifact, ActivationMode mode,
                                    std::uint32_t lanes) {
    ninferno::EngineOptions options = ninferno::test::engine_options();
    options.artifact_path           = artifact;
    options.activations             = mode;
    options.max_context             = kContext;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(kContext);
    options.prefill_chunk = 128; // a KV lease grows by a chunk at least: one of 512 takes what is
                                 // left of the pool at once, and nobody is preempted
    options.max_concurrency                         = lanes;
    options.enable_vision                           = sees(artifact, mode);
    options.speculative.backend                     = ninferno::SpeculativeBackend::None;
    options.context_cache.device_state_slots        = 2;
    options.context_cache.host_state_slots          = 24;
    options.context_cache.host_kv_capacity_bytes    = std::size_t{4} << 30U;
    options.context_cache.max_private_continuations = 24;
    return options;
}

// An engine with the KV format a server takes by default, BF16 under exact and FP8 under fast, or
// the other one where the model does not take it: Qwen4 keeps no BF16, Inkling 2 nothing else.
ninferno::Engine open(ninferno::EngineOptions options) {
    using ninferno::KvCacheStorage;
    const bool exact = options.activations == ActivationMode::Exact;
    options.kv_cache = exact ? KvCacheStorage::BFloat16 : KvCacheStorage::Fp8E4M3Row256;
    try {
        return ninferno::Engine(options);
    } catch (const std::invalid_argument& refused) {
        if (std::string(refused.what()).find("--kv-dtype") == std::string::npos) { throw; }
    }
    options.kv_cache = exact ? KvCacheStorage::Fp8E4M3Row256 : KvCacheStorage::BFloat16;
    return ninferno::Engine(options);
}

struct Divergence {
    std::string label;
    std::vector<TokenId> prefix; // the prompt and the tokens both have
    TokenId cold = 0, other = 0;
};

// What a model's answers are held to, and where they part.
struct Subject {
    std::string artifact;
    ActivationMode mode;
    std::vector<Divergence> divergences;

    // Answers that came the way asked for, of those that should have.
    struct Path {
        std::uint32_t taken = 0, asked = 0;
    };

    Path cached, host, preempted;
    double largest_gap   = 0.0; // of the divergences that are judged
    std::uint32_t unheld = 0;   // those that are not

    bool sees() const { return ::sees(artifact, mode); }

    std::string name() const {
        return artifact.substr(artifact.find_last_of('/') + 1U) +
               (mode == ActivationMode::Exact ? ", exact" : ", fast");
    }

    void compare(const std::vector<TokenId>& prompt, const ninferno::GenerationResult& cold,
                 const ninferno::GenerationResult& other, const std::string& label, bool taken,
                 Path& path) {
        ++path.asked;
        check(taken, name() + ", " + label + ": the answer did not come that way");
        if (!taken) { return; }
        ++path.taken;
        compare(prompt, cold, other, label);
    }

    void compare(const std::vector<TokenId>& prompt, const ninferno::GenerationResult& cold,
                 const ninferno::GenerationResult& other, const std::string& label) {
        const std::vector<TokenId>& a = cold.generated_token_ids;
        const std::vector<TokenId>& b = other.generated_token_ids;
        const auto [at_a, at_b]       = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
        if (at_a == a.end() && at_b == b.end()) {
            check(cold.finish_reason == other.finish_reason,
                  name() + ", " + label + ": another finish reason");
            return;
        }
        check(at_a != a.end() && at_b != b.end(), name() + ", " + label + ": another length");
        check(mode != ActivationMode::Exact,
              name() + ", " + label + ": another token at " + std::to_string(at_a - a.begin()));
        if (at_a == a.end() || at_b == b.end()) { return; }
        Divergence d{.label = label, .prefix = prompt, .cold = *at_a, .other = *at_b};
        d.prefix.insert(d.prefix.end(), a.begin(), at_a);
        divergences.push_back(std::move(d));
    }
};

std::vector<TokenId> tokens_of(const ninferno::Engine& engine, const Conversation& conversation) {
    const ninferno::PreparedPrompt prompt = prepare(engine, conversation);
    return {prompt.token_ids().begin(), prompt.token_ids().end()};
}

struct Turn {
    Conversation conversation;
    ninferno::GenerationResult cold;
    std::string label;
};

// One request at a time: cold, from the card, and back from the host.
std::vector<Turn> alone(Subject& subject) {
    ninferno::Engine engine = open(options_for(subject.artifact, subject.mode, 1));
    const auto answer       = [&](const Conversation& conversation, bool reuse) {
        return engine.generate(prepare(engine, conversation), greedy(conversation.outputs, reuse));
    };
    const auto from_the_card = [&](const Turn& turn, const ninferno::GenerationResult& result) {
        std::cout << "  " << turn.label << ", cached: " << result.reused_prompt_tokens << " of "
                  << result.prompt.prompt_tokens << " tokens, "
                  << turn.cold.generated_token_ids.size() << " answered, "
                  << turn.cold.tool_calls.size() << " calls" << std::endl;
        subject.compare(tokens_of(engine, turn.conversation), turn.cold, result,
                        turn.label + ", cached", result.reused_prompt_tokens > 0, subject.cached);
    };
    std::uint32_t fillers    = 0;
    const auto from_the_host = [&](const Turn& turn) {
        // Two other prompts take the card: its pool holds one context, its slots two states.
        for (const std::uint32_t last = fillers + 2; fillers < last; ++fillers) {
            ninferno::PromptInput input;
            input.messages = {said(ChatRole::User, ledger(100U + fillers, 90))};
            (void)engine.generate(engine.prepare(std::move(input)), greedy(4));
        }
        const ninferno::RuntimeStats before     = engine.runtime_stats();
        const ninferno::GenerationResult result = answer(turn.conversation, true);
        const ninferno::RuntimeStats after      = engine.runtime_stats();
        const std::uint64_t pages  = after.main_kv_h2d_pages - before.main_kv_h2d_pages;
        const std::uint64_t states = after.state_h2d_count - before.state_h2d_count;
        std::cout << "  " << turn.label << ", host: " << result.reused_prompt_tokens << " of "
                  << result.prompt.prompt_tokens << " tokens, " << pages << " KV pages and "
                  << states << " states from the host" << std::endl;
        subject.compare(tokens_of(engine, turn.conversation), turn.cold, result,
                        turn.label + ", host",
                        result.reused_prompt_tokens > 0 && pages + states > 0, subject.host);
    };
    std::vector<Turn> turns;
    for (Conversation& conversation : conversations(subject.sees())) {
        const std::string name = conversation.name;
        if (!conversation.tools.empty()) {
            try {
                (void)prepare(engine, conversation);
            } catch (const std::invalid_argument& refused) { // Inkling 2's template takes none
                std::cout << "  no tools: " << refused.what() << std::endl;
                conversation.tools.clear();
            }
        }
        Turn first{.conversation = conversation,
                   .cold         = answer(conversation, false),
                   .label        = name + ", turn 1"};
        // Which leaves its prompt in the cache.
        (void)engine.generate(prepare(engine, first.conversation), greedy(4));
        from_the_card(first, answer(first.conversation, true));
        from_the_host(first);
        Turn second{.conversation = next_turn(conversation, first.cold),
                    .label        = name + ", turn 2"};
        const ninferno::GenerationResult follows = answer(second.conversation, true);
        second.cold                              = answer(second.conversation, false);
        from_the_card(second, follows);
        from_the_host(second);
        for (const Turn* turn : {&first, &second}) {
            check(turn->cold.reused_prompt_tokens == 0,
                  subject.name() + ", " + turn->label + ": the cold request was not cold");
        }
        turns.push_back(std::move(first));
        turns.push_back(std::move(second));
    }
    check(engine.runtime_stats().engine_resets == 0, subject.name() + ": the Engine was reset");
    return turns;
}

// Reads an answer to its end, and says when the first of it came.
struct Started final : ninferno::OutputSink {
    std::promise<void> first;
    bool seen = false;

    void start(ninferno::GenerationStart) override {}

    void progress(ninferno::PromptProgress) override {}

    void timing(ninferno::GenerationTimingObservation) override {}

    void publish(ninferno::OutputDelta) override {
        if (!std::exchange(seen, true)) { first.set_value(); }
    }
};

// A chat prompt of `pages` whole pages, the last one not full: a ledger to be written again,
// another one a `seed`. A raw text would do for the engine, but not for every model's exact answer
// (#2274).
std::vector<TokenId> older_prompt(const ninferno::Engine& engine, std::uint32_t seed,
                                  std::uint32_t pages) {
    std::vector<TokenId> out;
    for (std::uint32_t lines = pages;; ++lines) {
        const Conversation asked{
            .name     = "the older one",
            .messages = {said(ChatRole::User,
                              ledger(seed, lines) + "\nWrite this ledger again, word for word.")},
            .thinking = false};
        std::vector<TokenId> longer = tokens_of(engine, asked);
        if (longer.size() > pages * kPage) { return out; }
        out = std::move(longer);
    }
}

// Beside an older answer, on pages that end about a hundred tokens into the subject's. Without a
// cache the resumed prompt is computed whole, its picture encoded once more: only the picture's
// turns are asked so.
void preempted(Subject& subject, const std::vector<Turn>& turns, bool cache = true) {
    ninferno::EngineOptions options = options_for(subject.artifact, subject.mode, 2);
    options.kv_lease_window         = 64;
    if (!cache) { options.context_cache = {.enabled = false}; }
    ninferno::Engine engine = open(options);
    for (std::size_t i = 0; i < turns.size(); ++i) {
        const Turn& turn = turns[i];
        if (!cache && !turn.conversation.picture) { continue; }
        if (turn.cold.generated_token_ids.size() < kLongEnough) {
            std::cout << "  " << turn.label << ", preempted: too short an answer to interrupt\n";
            continue;
        }
        const std::uint32_t prompt = turn.cold.prompt.prompt_tokens;
        const std::vector<TokenId> older =
            older_prompt(engine, 500U + static_cast<std::uint32_t>(i),
                         kContext / kPage - (prompt + kPage - 1U) / kPage - kBothPages);
        ninferno::RequestOptions runs_on    = greedy(kOlderOutputs);
        runs_on.stop.include_model_defaults = false;
        Started started;
        std::future<ninferno::GenerationResult> first = std::async(std::launch::async, [&] {
            return engine.generate(engine.prepare_tokens(older), runs_on, &started);
        });
        started.first.get_future().wait();
        const ninferno::GenerationResult result =
            engine.generate(prepare(engine, turn.conversation), greedy(turn.conversation.outputs));
        const ninferno::GenerationResult beside = first.get();
        std::cout << "  " << turn.label << ", preempted " << result.preemptions
                  << " times, the older answer of " << older.size() << " + "
                  << beside.generated_token_ids.size() << " tokens " << beside.preemptions
                  << " times" << std::endl;
        // The one admitted last goes, unless it is still at its prompt: then it is the older one.
        const std::string label =
            turn.label + ", beside another and preempted" + (cache ? "" : ", no cache");
        if (beside.preemptions != 0) {
            runs_on.execution.allow_prefix_reuse = false;
            subject.compare(older, engine.generate(engine.prepare_tokens(older), runs_on), beside,
                            "the older answer beside " + label, true, subject.preempted);
        }
        if (result.preemptions != 0 || beside.preemptions == 0) {
            subject.compare(tokens_of(engine, turn.conversation), turn.cold, result, label,
                            result.preemptions != 0, subject.preempted);
        }
    }
    check(subject.preempted.taken > 0, subject.name() + ": no answer was long enough to interrupt");
    check(engine.runtime_stats().engine_resets == 0, subject.name() + ": the Engine was reset");
}

// How much more exact likes the cold answer's token than the other one at every divergence, with
// that KV format; nothing where the model does not take it.
std::vector<std::pair<double, double>> scored(const Subject& subject,
                                              ninferno::KvCacheStorage storage) {
    ninferno::EngineOptions options = options_for(subject.artifact, ActivationMode::Exact, 1);
    options.purpose                 = ninferno::EnginePurpose::CausalScoring;
    options.kv_cache                = storage;
    options.context_cache.disable();
    std::optional<ninferno::Engine> scorer;
    try {
        scorer.emplace(options);
    } catch (const std::invalid_argument& refused) {
        if (std::string(refused.what()).find("--kv-dtype") == std::string::npos) { throw; }
        return {};
    }
    std::vector<std::pair<double, double>> out;
    for (const Divergence& d : subject.divergences) {
        const auto of = [&](TokenId token) {
            std::vector<TokenId> sequence = d.prefix;
            sequence.push_back(token);
            const auto first = static_cast<std::uint32_t>(d.prefix.size());
            return static_cast<double>(scorer->score_tokens(sequence, first).back());
        };
        out.emplace_back(of(d.cold), of(d.other));
    }
    return out;
}

void score(Subject& subject) {
    if (subject.divergences.empty()) { return; }
    using ninferno::KvCacheStorage;
    // The first two formats the model takes.
    std::vector<std::vector<std::pair<double, double>>> exact;
    for (const KvCacheStorage storage :
         {KvCacheStorage::BFloat16, KvCacheStorage::Fp8E4M3Row256, KvCacheStorage::Int8Group64}) {
        if (exact.size() == 2) { break; }
        if (auto scores = scored(subject, storage); !scores.empty()) {
            exact.push_back(std::move(scores));
        }
    }
    check(!exact.empty(), subject.name() + ": nothing to score with");
    if (exact.empty()) { return; }
    for (std::size_t i = 0; i < subject.divergences.size(); ++i) {
        const Divergence& d      = subject.divergences[i];
        const auto [cold, other] = exact.front()[i];
        const double gap         = cold - other;
        const double again       = exact.back()[i].first - exact.back()[i].second;
        const bool holds =
            std::abs(gap - again) <= kHolds || std::max(std::abs(gap), std::abs(again)) <= kBugGap;
        std::cout << "  " << d.label << ": after " << d.prefix.size() << " tokens " << d.cold
                  << " (" << cold << ") cold against " << d.other << " (" << other << ")";
        if (!holds) {
            std::cout << ", not judged: " << gap << " apart, " << again
                      << " with another KV format";
        }
        std::cout << std::endl;
        if (!holds) {
            ++subject.unheld;
            continue;
        }
        subject.largest_gap = std::max({subject.largest_gap, std::abs(gap), std::abs(again)});
        check(std::abs(gap) <= kBugGap,
              subject.name() + ", " + d.label + ": a decisive divergence");
    }
    // Or it goes blind without a word.
    const auto parted = static_cast<std::uint32_t>(subject.divergences.size());
    check(subject.unheld <= std::max(1U, parted / 10U),
          subject.name() + ": exact does not hold at more than a tenth of the differing tokens");
    check(subject.unheld < parted, subject.name() + ": of the differing tokens none was judged");
}

void run(const std::string& artifact, ActivationMode mode) {
    Subject subject{.artifact = artifact, .mode = mode};
    const std::vector<Turn> turns = alone(subject);
    preempted(subject, turns);
    if (subject.sees()) { preempted(subject, turns, false); }
    score(subject);
    std::cout << subject.name() << ": cached " << subject.cached.taken << " of "
              << subject.cached.asked << ", host " << subject.host.taken << " of "
              << subject.host.asked << ", preempted " << subject.preempted.taken << " of "
              << subject.preempted.asked << "; " << subject.divergences.size()
              << " part from the cold answer, the largest gap " << subject.largest_gap << " nats, "
              << subject.unheld << " where exact does not hold" << std::endl;
}

} // namespace

int main() {
    const char* const named = std::getenv("NINFERNO_TEST_CACHE_PATHS_ARTIFACTS");
    if (named == nullptr || *named == 0) {
        std::cout << "SKIP: NINFERNO_TEST_CACHE_PATHS_ARTIFACTS is not set\n";
        return 77;
    }
    const char* const asked = std::getenv("NINFERNO_TEST_CACHE_PATHS_ACTIVATIONS");
    const std::string modes = asked != nullptr ? asked : "both";
    if (modes != "exact" && modes != "fast" && modes != "both") {
        std::cout << "FAIL: NINFERNO_TEST_CACHE_PATHS_ACTIVATIONS is exact, fast or both\n";
        return 1;
    }
    const std::string artifacts = named;
    for (std::size_t begin = 0; begin <= artifacts.size();) {
        const std::size_t end      = std::min(artifacts.find(':', begin), artifacts.size());
        const std::string artifact = artifacts.substr(begin, end - begin);
        begin                      = end + 1U;
        if (artifact.empty()) { continue; }
        for (const ActivationMode mode : {ActivationMode::Exact, ActivationMode::Fast}) {
            if (modes != "both" && (modes == "exact") != (mode == ActivationMode::Exact)) {
                continue;
            }
            try {
                run(artifact, mode);
            } catch (const std::exception& error) { check(false, artifact + ": " + error.what()); }
        }
    }
    std::cout << "Not covered: Mistral 5 Nano (no artifact at hand when this was written)"
              << std::endl;
    std::cout << (failures == 0 ? "ok" : std::to_string(failures) + " failures") << std::endl;
    return failures == 0 ? 0 : 1;
}
