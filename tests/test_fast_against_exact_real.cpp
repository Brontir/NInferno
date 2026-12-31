// The activations and the KV format a start picks as a pair, on real models of any family: fast
// with every KV format the model takes. The text is exact's own greedy answer. At each of its
// tokens fast names the one it would take, a token a round as an answer runs, and exact scores it.
// The worst token counts as well as the mean: one wrong product among a thousand tokens disappears
// in a mean, which is all the KLD terms show, and those score each of the two alone.
//
// Before an engine is blamed, the model's own exact answer has to make sense on the text, and an
// outside engine gets the same token ids. Qwen3.5 9B loses the thread of a repetitive ledger after
// a thousand tokens, in llama.cpp as well, and a token there moves by ten nats when only
// llama.cpp's batch changes (#2274); Qwen4 35B and Gemma 4 26B have such places in any text
// (#2297). So a token is held against fast only where exact itself holds: where a second KV format
// under exact says the same of it to within kHolds. One second opinion does not see every edge: a
// token over kWrong is asked for again at the widths of a drafted round, and where fast then takes
// exact's token itself, the place is an edge too. Both kinds are printed and left out, kUnheld of a
// text's tokens at most; more, and it is no text for that model, and the test fails. It fails as
// well where two edges or more have fast wrong at one and the same width alone: that is a kernel.
// (A kernel wrong at one width is otherwise what the ops' tests at every width are for.)
//
// NINFERNO_TEST_FAST_PAIRS_ARTIFACTS names the artifacts, joined by ':'; without it the test skips.
// NINFERNO_TEST_FAST_PAIRS_KV: only these formats (bf16:int8:fp8:nvfp4:k8v4), joined by ':'.

#include "ninferno/engine.h"
#include "support/engine_options.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninferno::ActivationMode;
using ninferno::KvCacheStorage;
using ninferno::TokenId;

constexpr std::uint32_t kOutputs = 320;
// Nats a token fast took may lie under the one exact likes best. Rounding to 8 and 4 bits moves an
// open choice by one or two; a token twenty times less likely than the best is another matter.
constexpr double kWrong  = 3.0;
constexpr double kHolds  = 1.0;  // nats between the two exact scores of one token
constexpr double kUnheld = 0.01; // of an answer's tokens, more is a text the model does not hold
constexpr std::uint32_t kWidths[] = {2, 4, 8}; // of a round, beside the answers' own 1

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cout << "FAIL: " << message << std::endl;
    ++failures;
}

struct Format {
    const char* name;
    KvCacheStorage storage;
};

constexpr Format kFormats[] = {{"bf16", KvCacheStorage::BFloat16},
                               {"int8", KvCacheStorage::Int8Group64},
                               {"fp8", KvCacheStorage::Fp8E4M3Row256},
                               {"nvfp4", KvCacheStorage::Nvfp4Group16},
                               {"k8v4", KvCacheStorage::Fp8KeyNvfp4Value}};

bool listed(const char* variable, const std::string& name) {
    const char* const only = std::getenv(variable);
    return only == nullptr ||
           (':' + std::string(only) + ':').find(':' + name + ':') != std::string::npos;
}

KvCacheStorage storage_of(const std::string& name) {
    for (const Format& format : kFormats) {
        if (name == format.name) { return format.storage; }
    }
    throw std::logic_error("no KV format " + name);
}

// An engine in that format; none where the model does not take it.
std::unique_ptr<ninferno::Engine> open(const std::string& artifact, ActivationMode mode,
                                       KvCacheStorage storage, ninferno::EnginePurpose purpose) {
    ninferno::EngineOptions options = ninferno::test::engine_options();
    options.artifact_path           = artifact;
    options.activations             = mode;
    options.kv_cache                = storage;
    options.purpose                 = purpose;
    options.max_context             = 4096;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(4096);
    options.prefill_chunk           = 512;
    options.max_concurrency         = 1;
    options.speculative.backend     = ninferno::SpeculativeBackend::None;
    options.context_cache.disable();
    try {
        return std::make_unique<ninferno::Engine>(options);
    } catch (const std::invalid_argument& refused) {
        if (std::string(refused.what()).find("--kv-dtype") == std::string::npos) { throw; }
        return nullptr;
    }
}

struct Text {
    const char* name;
    std::string prompt;
};

// Code, a table, numbers in a row, prose and a list: what a server is asked, each a page long.
std::vector<Text> texts() {
    std::string table =
        "| city | visitors in May | visitors in June | hotels |\n|---|---|---|---|\n";
    constexpr const char* kCities[] = {"Lisbon", "Oslo", "Nairobi", "Lima",  "Osaka", "Tunis",
                                       "Quito",  "Riga", "Hanoi",   "Accra", "Perth", "Turin"};
    for (std::uint32_t row = 0; row < 12; ++row) {
        const std::uint32_t x = (row + 3U) * 7919U % 10007U;
        table += std::string("| ") + kCities[row] + " | " + std::to_string(12000U + x) + " | " +
                 std::to_string(13000U + x * 7U % 9001U) + " | " + std::to_string(40U + x % 97U) +
                 " |\n";
    }
    return {
        {"code",
         "Write a Python module with the classes Circle, Square, Triangle and Hexagon, each "
         "with area, perimeter and scale, with docstrings and type hints. Only the code."},
        {"a table", table + "\nWrite this table again as a JSON array of objects, one object a "
                            "line, numbers as numbers. Only the JSON."},
        {"numbers", "Write the squares of the whole numbers from 11 to 50, one a line, in the form "
                    "11 * 11 = 121. Nothing else."},
        {"prose", "Explain to a school class how a tide comes about, why there are two a day and "
                  "why their height changes over a month. About 250 words."},
        {"a list", "Name twenty rivers with the countries they flow through and their length in "
                   "kilometers, one a line."},
    };
}

struct Answer {
    std::string label;
    std::vector<TokenId> tokens; // the prompt's and exact's answer
    std::uint32_t prompt = 0;

    std::size_t said() const { return tokens.size() - prompt; }
};

// Exact's greedy answers in the first KV format the model takes.
std::vector<Answer> exact_answers(const std::string& artifact) {
    std::unique_ptr<ninferno::Engine> engine;
    for (const Format& format : kFormats) {
        engine = open(artifact, ActivationMode::Exact, format.storage,
                      ninferno::EnginePurpose::Generation);
        if (engine != nullptr) { break; }
    }
    std::vector<Answer> out;
    if (engine == nullptr) { return out; }
    for (const Text& text : texts()) {
        ninferno::PromptInput input;
        ninferno::ChatMessage message;
        message.role = ninferno::ChatRole::User;
        message.parts.push_back({.text = text.prompt});
        input.messages.push_back(std::move(message));
        input.options.enable_thinking         = false;
        const ninferno::PreparedPrompt prompt = engine->prepare(std::move(input));
        Answer answer{.label  = text.name,
                      .tokens = {prompt.token_ids().begin(), prompt.token_ids().end()}};
        answer.prompt = static_cast<std::uint32_t>(answer.tokens.size());
        ninferno::RequestOptions greedy;
        greedy.execution.requested_output_tokens = kOutputs;
        greedy.execution.sampling.temperature    = 0.0F;
        const std::vector<TokenId> said =
            engine->generate(engine->prepare_tokens(answer.tokens), greedy).generated_token_ids;
        answer.tokens.insert(answer.tokens.end(), said.begin(), said.end());
        out.push_back(std::move(answer));
    }
    return out;
}

// The token each place of the answer gets from fast with one KV format.
struct Picks {
    std::string format;
    std::vector<std::vector<TokenId>> of; // [answer][place]
};

struct Judged {
    std::vector<std::vector<double>> gap; // [format][place]: how far under exact's best its pick is
    std::vector<TokenId> best;            // [place]
};

Judged judge(ninferno::Engine& scorer, const Answer& answer, std::size_t n,
             const std::vector<Picks>& picks) {
    ninferno::ScoreDetailRequest request;
    request.top_k   = 1;
    request.given_k = static_cast<std::uint32_t>(picks.size());
    for (std::size_t i = 0; i < answer.said(); ++i) {
        for (const Picks& p : picks) { request.given_ids.push_back(p.of[n][i]); }
    }
    ninferno::ScoreDetail detail;
    (void)scorer.score_tokens(answer.tokens, answer.prompt, request, detail);
    Judged out{.gap  = std::vector<std::vector<double>>(picks.size()),
               .best = std::move(detail.top_ids)};
    for (std::size_t i = 0; i < answer.said(); ++i) {
        for (std::size_t f = 0; f < picks.size(); ++f) {
            const float given = detail.given_logprobs[i * picks.size() + f];
            out.gap[f].push_back(static_cast<double>(detail.top_logprobs[i]) -
                                 static_cast<double>(given));
        }
    }
    return out;
}

// The answer's words before its token `at`, the token fast takes there and the one exact does.
std::string place(const ninferno::Engine& engine, const Answer& answer, std::size_t at,
                  TokenId pick, TokenId best) {
    const auto words = [&](std::vector<TokenId> tokens) {
        std::string out;
        for (const std::string& bytes : engine.token_bytes(tokens)) { out += bytes; }
        return out;
    };
    const auto token = answer.tokens.begin() + static_cast<std::ptrdiff_t>(answer.prompt + at);
    return '"' +
           words({token - static_cast<std::ptrdiff_t>(std::min<std::size_t>(at, 24)), token}) +
           "\" goes on with \"" + words({pick}) + "\", exact with \"" + words({best}) + '"';
}

// A token over kWrong, and what fast says there at every width.
struct Edge {
    std::string line;
    std::vector<std::uint32_t> misses; // the widths at which fast does not take exact's token
    bool fast_agrees = false;          // at one width or more
};

Edge ask_again(ninferno::Engine& fast, const Answer& answer, std::size_t at, TokenId pick,
               TokenId best) {
    Edge out{.line = "exact's token over fast's, by the width of a round:", .misses = {}};
    for (const std::uint32_t width : {1U, kWidths[0], kWidths[1], kWidths[2]}) {
        ninferno::ScoreDetailRequest request;
        request.top_k       = 1;
        request.step_tokens = width;
        request.given_k     = 2;
        request.given_ids.assign(2 * answer.said(), -1);
        request.given_ids[2 * at]     = best;
        request.given_ids[2 * at + 1] = pick;
        ninferno::ScoreDetail detail;
        (void)fast.score_tokens(answer.tokens, answer.prompt, request, detail);
        if (detail.top_ids[at] == best) {
            out.fast_agrees = true;
        } else {
            out.misses.push_back(width);
        }
        out.line +=
            " " + std::to_string(width) + ": " +
            std::to_string(detail.given_logprobs[2 * at] - detail.given_logprobs[2 * at + 1]);
    }
    return out;
}

void run(const std::string& artifact) {
    const std::string name            = artifact.substr(artifact.find_last_of('/') + 1U);
    const std::vector<Answer> answers = exact_answers(artifact);
    check(!answers.empty(), name + ": exact takes no KV format");
    std::vector<Picks> picks;
    for (const Format& format : kFormats) {
        if (answers.empty() || !listed("NINFERNO_TEST_FAST_PAIRS_KV", format.name)) { continue; }
        const auto engine = open(artifact, ActivationMode::Fast, format.storage,
                                 ninferno::EnginePurpose::CausalScoring);
        if (engine == nullptr) {
            std::cout << name << ", fast with " << format.name << ": not taken" << std::endl;
            continue;
        }
        Picks& taken = picks.emplace_back(Picks{.format = format.name, .of = {}});
        for (const Answer& answer : answers) {
            ninferno::ScoreDetailRequest request;
            request.top_k       = 1;
            request.step_tokens = 1;
            ninferno::ScoreDetail detail;
            (void)engine->score_tokens(answer.tokens, answer.prompt, request, detail);
            taken.of.push_back(std::move(detail.top_ids));
        }
    }
    if (picks.empty()) {
        check(std::getenv("NINFERNO_TEST_FAST_PAIRS_KV") != nullptr, name + ": takes no format");
        return;
    }
    // Exact in the first format the model takes, and in the second for another opinion.
    std::vector<std::vector<Judged>> scored;
    std::vector<std::vector<std::string>> places(answers.size());
    for (const Format& format : kFormats) {
        if (scored.size() == 2) { break; }
        const auto scorer = open(artifact, ActivationMode::Exact, format.storage,
                                 ninferno::EnginePurpose::CausalScoring);
        if (scorer == nullptr) { continue; }
        scored.emplace_back();
        for (std::size_t n = 0; n < answers.size(); ++n) {
            const Judged& judged = scored.back().emplace_back(judge(*scorer, answers[n], n, picks));
            if (scored.size() != 1) { continue; }
            for (std::size_t f = 0; f < picks.size(); ++f) {
                const std::vector<double>& gap = judged.gap[f];
                const auto worst               = static_cast<std::size_t>(
                    std::max_element(gap.begin(), gap.end()) - gap.begin());
                places[n].push_back(gap[worst] <= kHolds
                                        ? std::string()
                                        : place(*scorer, answers[n], worst, picks[f].of[n][worst],
                                                judged.best[worst]));
            }
        }
    }
    if (scored.size() == 1) {
        std::cout << name << ": one KV format under exact, no second opinion of it" << std::endl;
    }
    for (std::size_t f = 0; f < picks.size(); ++f) {
        const std::string pair = name + ", fast with " + picks[f].format;
        std::unique_ptr<ninferno::Engine> fast; // opened for the first token over kWrong
        std::vector<Edge> edges;
        for (std::size_t n = 0; n < answers.size(); ++n) {
            const std::vector<double>& gap   = scored.front()[n].gap[f];
            const std::vector<double>& again = scored.back()[n].gap[f];
            const std::string where          = pair + ", " + answers[n].label;
            double worst = 0.0, sum = 0.0;
            std::size_t at = 0, left_out = 0, judged = 0;
            for (std::size_t i = 0; i < gap.size(); ++i) {
                sum += gap[i];
                if (std::abs(gap[i] - again[i]) > kHolds) {
                    ++left_out;
                    std::cout << "  " << where << " at " << i << ", left out: " << gap[i]
                              << " nats under exact's best, " << again[i]
                              << " with another KV format" << std::endl;
                    continue;
                }
                if (gap[i] > kWrong) {
                    if (fast == nullptr) {
                        fast = open(artifact, ActivationMode::Fast, storage_of(picks[f].format),
                                    ninferno::EnginePurpose::CausalScoring);
                    }
                    Edge edge = ask_again(*fast, answers[n], i, picks[f].of[n][i],
                                          scored.front()[n].best[i]);
                    std::cout << "  " << where << " at " << i << ", " << gap[i]
                              << " nats under exact's best, " << again[i]
                              << " with another KV format; " << edge.line << std::endl;
                    if (edge.fast_agrees) {
                        ++left_out;
                        edges.push_back(std::move(edge));
                        continue;
                    }
                }
                judged += gap[i] > 1.0 ? 1U : 0U;
                if (gap[i] > worst) {
                    worst = gap[i];
                    at    = i;
                }
            }
            std::cout << where << ": " << gap.size() << " tokens, mean "
                      << sum / static_cast<double>(std::max<std::size_t>(gap.size(), 1))
                      << ", worst " << worst << " nats under exact's best at " << at << ", "
                      << left_out << " left out"
                      << (judged == 0 ? ", judged nothing: no token over 1 nat" : "") << std::endl;
            if (!places[n][f].empty()) { std::cout << "  " << places[n][f] << std::endl; }
            check(static_cast<double>(left_out) <=
                      std::max(1.0, kUnheld * static_cast<double>(gap.size())),
                  where + ": the model does not hold on this text, which says nothing of fast");
            check(worst <= kWrong, where + ": a wrong token");
        }
        const bool one_width =
            edges.size() > 1 && std::all_of(edges.begin(), edges.end(), [&](const Edge& edge) {
                return edge.misses.size() == 1 && edge.misses == edges.front().misses;
            });
        check(!one_width, pair + ": fast is wrong at one width alone, " +
                              (one_width ? std::to_string(edges.front().misses.front()) : ""));
    }
}

} // namespace

int main() {
    const char* const named = std::getenv("NINFERNO_TEST_FAST_PAIRS_ARTIFACTS");
    if (named == nullptr || *named == 0) {
        std::cout << "SKIP: NINFERNO_TEST_FAST_PAIRS_ARTIFACTS is not set\n";
        return 77;
    }
    const std::string artifacts = named;
    for (std::size_t begin = 0; begin <= artifacts.size();) {
        const std::size_t end      = std::min(artifacts.find(':', begin), artifacts.size());
        const std::string artifact = artifacts.substr(begin, end - begin);
        begin                      = end + 1U;
        if (artifact.empty()) { continue; }
        try {
            run(artifact);
        } catch (const std::exception& error) { check(false, artifact + ": " + error.what()); }
    }
    std::cout << (failures == 0 ? "ok" : std::to_string(failures) + " failures") << std::endl;
    return failures == 0 ? 0 : 1;
}
