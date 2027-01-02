// Side drafts (SpeculativeOptions::side_draft_tokens) on a real model with its MTP drafter, a
// DFlash or a DFlash2 one.
//
// A round gives a row's verify columns to the likeliest places of its chain and beside it. Where
// the chain breaks it may go on from a column beside it, whose keys, values and recurrent state
// then take the chain's place, and a chain may be verified in part. Whatever
// it computes, a greedy request's output is the one of chains alone at the same depth, up to
// near-ties: another width of a call takes other kernels, and int8 activations are not
// width-invariant. Every divergence is scored on the shared prefix by a CausalScoring engine under
// exact activations; a gap above kBugGap fails.
//
//   - Alone, with no more columns than the chain's length, with two more (behind MTP the 8 one tile
//     of the verify kernels holds) and with all a row may have (16): the text, the counters, rounds
//     that went on from a side draft, fewer rounds in all; the log probabilities of every token.
//   - The same engine again: every output budget around the round's width, up to near-ties too (a
//     round short of room verifies other columns), a stop token at every place of a stretch of the
//     text, a context that ends inside a round.
//   - A text to write again, with copies on: rounds that verify the copy alone, wider than any with
//     a drafter; output budgets and a context that end inside one; and a request takes the rounds
//     it takes in a new engine, whatever the requests before it copied.
//   - Four requests at once beside copy rounds, and a second turn that resumes from what mended
//     rounds left in the context cache.
//   - A request others join under a load bound: its rounds narrow and widen again, and a DFlash2
//     drafter's context takes what the last wide one brought in a launch of its own.
//   - A request alone in an engine for two and for eight: the text and the rounds of an engine for
//     one, drafts and copies alike.
//   - The same texts under a frequency penalty, up to near-ties of what is left after it.
//   - A sampled request with penalties: its counters.
// NINFERNO_TEST_GEMMA4_SIDE_ARTIFACT names a Gemma 4, NINFERNO_TEST_GEMMA4_SIDE_DRAFTER its MTP
// assistant; NINFERNO_TEST_QWEN3_5_SIDE_ARTIFACT a Qwen 3.5, 3.6 or 3.8 with its MTP layer;
// NINFERNO_TEST_QWEN3_5_DFLASH2_SIDE_ARTIFACT one of them with a DFlash2 drafter in it, or beside
// it in NINFERNO_TEST_QWEN3_5_DFLASH2_SIDE_DRAFTER; NINFERNO_TEST_QWEN3_5_DFLASH_SIDE_ARTIFACT and
// _DRAFTER the same with a DFlash one; NINFERNO_TEST_DENSE_DFLASH2_SIDE_ARTIFACT a
// Muse Glimmer 1.5, NINFERNO_TEST_DENSE_DFLASH2_SIDE_DRAFTER its DFlash2 drafter (one row's copy
// alone without side drafts too); NINFERNO_TEST_DENSE_DFLASH_SIDE_ARTIFACT and _DRAFTER a gpt-oss
// and its DFlash one. A model without its variables is left out, and
// with none the test skips.

#include "ninferno/engine.h"
#include "support/engine_options.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninferno::TokenId;

constexpr std::uint32_t kOutputs = 192;
// The columns chosen, none past the chain's length: what an automatic count without a price gives.
constexpr std::uint32_t kNoMore = ninferno::SpeculativeOptions::kSideDraftsAuto;
constexpr double kBugGap        = 1.0; // nats: a divergence this decisive is a defect
// Twice that for each time the output already has a token: one counted twice or not at all is
// decisive in half of the places where it changes the text.
constexpr float kPenalty = 2.0F;

// A model and the marks of its chat template without thinking.
struct Subject {
    const char* name;
    const char* artifact;
    const char* drafter; // null: the artifact carries it
    const char* user;    // before a user's text
    const char* answer;  // between it and the answer
    const char* turn;    // between an answer and the next user's text
    ninferno::SpeculativeBackend backend = ninferno::SpeculativeBackend::Mtp;
    std::uint32_t depth                  = 5; // the drafts of its chain
    bool copies_alone                    = false; // its rounds verify one without side drafts too
    // kBugGap under penalties, where a repeating text is decided among its unlikely tokens.
    double tail_gap = kBugGap;

    // The side drafts that fill a verify of sixteen columns.
    [[nodiscard]] std::uint32_t most() const { return 15 - depth; }

    [[nodiscard]] bool given() const {
        return artifact != nullptr && *artifact != 0 && (drafter == nullptr || *drafter != 0);
    }
};

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

struct Divergence {
    struct Pick {
        TokenId token  = 0;
        double penalty = 0; // what the request's penalty takes off its logit
    };

    std::string label;
    std::vector<TokenId> prefix; // the prompt and the tokens both have
    Pick reference;
    Pick candidate;
    bool penalized = false;
};

std::vector<Divergence> divergences;

// Records the first token that differs from the reference's, both under `penalty` for each time
// the output already has a token.
void compare_near(const std::vector<TokenId>& prompt, const std::vector<TokenId>& reference,
                  const std::vector<TokenId>& candidate, const std::string& label,
                  float penalty = 0.0F) {
    const auto [r, c] =
        std::mismatch(reference.begin(), reference.end(), candidate.begin(), candidate.end());
    if (r == reference.end() || c == candidate.end()) {
        check(r == reference.end() && c == candidate.end(), label + ": another length");
        return;
    }
    const auto pick = [&](TokenId token) {
        return Divergence::Pick{
            .token   = token,
            .penalty = penalty * static_cast<double>(std::count(reference.begin(), r, token))};
    };
    Divergence d{.label     = label,
                 .prefix    = prompt,
                 .reference = pick(*r),
                 .candidate = pick(*c),
                 .penalized = penalty != 0.0F};
    d.prefix.insert(d.prefix.end(), reference.begin(), r);
    divergences.push_back(std::move(d));
}

ninferno::EngineOptions options_for(const Subject& subject, std::uint32_t sides) {
    ninferno::EngineOptions options = ninferno::test::engine_options();
    options.artifact_path           = subject.artifact;
    options.max_context             = 4096;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(4096);
    options.prefill_chunk           = 512;
    options.max_concurrency         = 1;
    options.speculative.backend     = subject.backend;
    if (subject.drafter != nullptr) { options.speculative.drafter = subject.drafter; }
    options.speculative.draft_tokens             = subject.depth;
    options.speculative.side_draft_tokens        = sides;
    options.speculative.ngram_draft_tokens       = 0;
    options.context_cache.enabled                = false;
    options.context_cache.host_state_slots       = 0;
    options.context_cache.host_kv_capacity_bytes = 0;
    return options;
}

ninferno::RequestOptions greedy(std::uint32_t outputs) {
    ninferno::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.allow_prefix_reuse      = false;
    options.execution.sampling.temperature    = 0.0F;
    options.stop.include_model_defaults       = false;
    return options;
}

// The same under a penalty by how often the output already has a token.
ninferno::RequestOptions penalized(std::uint32_t outputs) {
    ninferno::RequestOptions options             = greedy(outputs);
    options.execution.sampling.frequency_penalty = kPenalty;
    return options;
}

std::vector<TokenId> tokens_of(const ninferno::GenerationResult& result) {
    return {result.generated_token_ids.begin(), result.generated_token_ids.end()};
}

// What every request that ran to its limit accounts for.
void check_counters(const ninferno::GenerationResult& result, std::uint32_t sides,
                    const std::string& label) {
    const ninferno::SpeculativeStats& s = result.speculative;
    const std::uint64_t committed = s.rounds + s.accepted_tokens + s.fallback_steps + s.plain_steps;
    const std::uint64_t by_place  = std::accumulate(s.accepted_per_position.begin(),
                                                    s.accepted_per_position.end(), std::uint64_t{0});
    check(result.generated_token_ids.size() == committed + 1 && by_place == s.accepted_tokens &&
              std::is_sorted(s.accepted_per_position.rbegin(), s.accepted_per_position.rend()) &&
              s.mended_rounds <= s.rounds && s.mended_rounds <= s.accepted_tokens &&
              (sides != 0 || (s.mended_rounds == 0 && s.side_drafted_tokens == 0)),
          label + ": the counters do not reconcile (" +
              std::to_string(result.generated_token_ids.size()) + " tokens, " +
              std::to_string(s.rounds) + " rounds, " + std::to_string(s.accepted_tokens) +
              " accepted, " + std::to_string(s.mended_rounds) + " mended)");
}

// A greedy token is the best of the column that drew it, a side draft's too: log probabilities read
// from another column would name another token.
void check_own_best(const ninferno::GenerationResult& result, const std::string& label) {
    std::size_t own = 0;
    for (const ninferno::GeneratedLogprob& entry : result.logprobs) {
        own += entry.top.size() == 1 && entry.top[0].token == entry.token &&
               entry.top[0].logprob == entry.logprob;
    }
    check(own == result.generated_token_ids.size() && own == result.logprobs.size(),
          label + ": " + std::to_string(own) + " of " +
              std::to_string(result.generated_token_ids.size()) +
              " tokens are the best of their log probabilities");
}

constexpr const char* kPrompts[] = {
    "Write a short story about a lighthouse keeper who finds a letter in a bottle.",
    "Explain step by step how to compute the determinant of a 3x3 matrix, with one worked example.",
    "Write a Python function that parses an ISO 8601 date without any library, and a test for it.",
    "Repeat the following list three times, unchanged: amber falcon, copper lantern, velvet "
    "harbor, silver orchard, crimson kettle, hollow meadow, winter compass, paper mountain.",
    "Write this sentence four times, word for word, each on its own line: The old ferry leaves the "
    "northern pier at seven every morning, carries nine crates of lemons to the island, and comes "
    "back before the tide turns.",
};

constexpr const char* kPassage =
    "Write the text below again, word for word, and nothing else.\n\n"
    "The harbor master kept two ledgers. In the first he wrote the name of every ship, the hour it "
    "tied up, what it carried and what it owed. In the second, which nobody had asked him to keep, "
    "he wrote what the crews told him: that the lamp on Gull Rock had burned green for a week, "
    "that "
    "a whale had followed the mail boat as far as the second buoy, that the cook of the Petrel "
    "could "
    "tell the weather from the way his bread rose. When the new inspector came down from the city, "
    "he read the first ledger in an afternoon and found three small mistakes. He asked for the "
    "second one only because it lay on the same shelf. He sat with it until the oil ran out, and "
    "in "
    "the morning he asked whether he might take it back with him. The harbor master said no, but "
    "he "
    "gave him a pen, and showed him the first empty page. Years later both ledgers went to the "
    "museum on the hill, where the first is kept in a drawer and the second lies open under glass, "
    "turned to a new page on the first day of every month.";

std::vector<TokenId> chat(const ninferno::Engine& engine, const Subject& subject,
                          const std::string& text) {
    std::vector<TokenId> ids;
    if (const auto start = engine.document_start_token()) { ids.push_back(*start); }
    const std::vector<TokenId> body = engine.tokenize_text(subject.user + text + subject.answer);
    ids.insert(ids.end(), body.begin(), body.end());
    return ids;
}

struct Reference {
    std::vector<TokenId> prompt;
    std::vector<TokenId> tokens;
    std::vector<TokenId> penalized;
    std::uint64_t rounds = 0;
};

// One request at a time: `sides` side drafts against the chains' texts, then against itself.
void alone(const Subject& subject, std::uint32_t sides, const std::vector<Reference>& references) {
    const std::string name =
        std::string(subject.name) + ", " +
        (sides == kNoMore ? "the chain's width" : std::to_string(sides) + " side drafts");
    ninferno::Engine engine(options_for(subject, sides));
    std::uint64_t rounds = 0, chains = 0, mended = 0;
    std::vector<TokenId> own; // the first prompt's text here
    for (std::size_t i = 0; i < references.size(); ++i) {
        const Reference& reference = references[i];
        const std::string label    = name + ", prompt " + std::to_string(i);
        ninferno::RequestOptions request    = greedy(kOutputs);
        request.execution.sampling.logprobs = 1;
        const ninferno::GenerationResult result =
            engine.generate(engine.prepare_tokens(reference.prompt), std::move(request));
        check_counters(result, sides, label);
        check_own_best(result, label);
        compare_near(reference.prompt, reference.tokens, tokens_of(result), label);
        rounds += result.speculative.rounds;
        chains += reference.rounds;
        mended += result.speculative.mended_rounds;
        if (i == 0) { own = tokens_of(result); }
    }
    std::cout << name << ": " << rounds << " rounds against " << chains << ", " << mended
              << " mended\n";
    check(mended > 0 && rounds < chains, name + ": no round went on from a side draft");

    // The penalty counts every token of a text once, whoever drafted it.
    mended = 0;
    for (std::size_t i = 0; i < references.size(); ++i) {
        const Reference& reference = references[i];
        const std::string label    = name + ", penalized, prompt " + std::to_string(i);
        const ninferno::GenerationResult result =
            engine.generate(engine.prepare_tokens(reference.prompt),
                            penalized(static_cast<std::uint32_t>(reference.penalized.size())));
        check_counters(result, sides, label);
        compare_near(reference.prompt, reference.penalized, tokens_of(result), label, kPenalty);
        mended += result.speculative.mended_rounds;
    }
    std::cout << name << ", penalized: " << mended << " mended rounds\n";
    check(mended > 0, name + ", penalized: no round went on from a side draft");

    const std::vector<TokenId>& prompt = references.front().prompt;
    // Every budget around a round's width, and those whose last KV page (64 tokens) ends with the
    // text or just after it: a side draft past the page would have none.
    std::vector<std::uint32_t> budgets(24);
    std::iota(budgets.begin(), budgets.end(), 1U);
    std::uint32_t full = 64U - static_cast<std::uint32_t>(prompt.size() - 1U) % 64U;
    if (full <= 24U) { full += 64U; }
    budgets.insert(budgets.end(), {full - 2U, full - 1U, full});
    for (const std::uint32_t budget : budgets) {
        const ninferno::GenerationResult result =
            engine.generate(engine.prepare_tokens(prompt), greedy(budget));
        check_counters(result, sides, name + ", budget " + std::to_string(budget));
        compare_near(prompt, {own.begin(), own.begin() + std::ptrdiff_t(budget)}, tokens_of(result),
                     name + ", an output budget of " + std::to_string(budget));
    }
    for (std::size_t at = 20; at < 40; ++at) {
        const TokenId stop               = own[at];
        const auto first                 = std::find(own.begin(), own.end(), stop);
        ninferno::RequestOptions options = greedy(kOutputs);
        options.stop.token_ids.push_back(stop);
        const ninferno::GenerationResult result =
            engine.generate(engine.prepare_tokens(prompt), std::move(options));
        check(result.finish_reason == ninferno::FinishReason::StopToken &&
                  tokens_of(result) == std::vector<TokenId>(own.begin(), first + 1),
              name + ": the stop token at " + std::to_string(at) + " does not end the text there");
    }
}

// A context that ends inside a round: the chain and its side drafts, or a copy alone, keep within
// it. The text goes on from every place of a stretch, so the rounds meet the end in every way.
void context_end(const Subject& subject, const Reference& reference, std::uint32_t copies,
                 std::uint32_t sides) {
    ninferno::EngineOptions options        = options_for(subject, sides);
    options.speculative.ngram_draft_tokens = copies;
    options.max_context   = static_cast<std::uint32_t>(reference.prompt.size()) + 64;
    options.kv_capacity   = ninferno::KvCapacityPolicy::explicit_capacity(options.max_context);
    options.prefill_chunk = 128;
    ninferno::Engine engine(options);
    for (std::uint32_t from = 0; from < 16; ++from) {
        const auto begin            = reference.tokens.begin() + std::ptrdiff_t(from);
        std::vector<TokenId> prompt = reference.prompt;
        prompt.insert(prompt.end(), reference.tokens.begin(), begin);
        const std::uint32_t room = 64 - from;
        const ninferno::GenerationResult result =
            engine.generate(engine.prepare_tokens(prompt), greedy(room));
        const std::string label = std::string(copies != 0 ? "a copy at " : "") +
                                  "the context's end " + std::to_string(room) + " tokens on";
        check_counters(result, sides, label);
        check(result.generated_token_ids.size() == room, label + ": another length");
        compare_near(prompt, {begin, begin + std::ptrdiff_t(room)}, tokens_of(result), label);
    }
}

// One request at a time with copies on, up to 63 drafts of a copy alone: `passage` is a text to
// write again, `other` one that is not.
void copying(const Subject& subject, const Reference& passage, const Reference& other,
             std::uint32_t sides) {
    ninferno::EngineOptions options        = options_for(subject, sides);
    options.speculative.ngram_draft_tokens = 63;
    ninferno::Engine engine(options);
    const auto answer = [&](const Reference& reference, std::uint32_t outputs) {
        return engine.generate(engine.prepare_tokens(reference.prompt), greedy(outputs));
    };
    const ninferno::GenerationResult fresh = answer(other, kOutputs);
    const ninferno::GenerationResult wide  = answer(passage, kOutputs);
    check_counters(wide, sides, "a text again");
    compare_near(passage.prompt, passage.tokens, tokens_of(wide), "a text again");
    std::cout << "a text again: " << wide.speculative.rounds << " rounds against " << passage.rounds
              << ", " << wide.speculative.copy_rounds << " with a copy\n";
    // Rounds of sixteen columns would take twelve and more.
    check(wide.speculative.copy_rounds > 0 && 16 * wide.speculative.rounds < kOutputs,
          "a text again: no round verified a copy alone");
    const ninferno::GenerationResult after = answer(other, kOutputs);
    check(tokens_of(after) == tokens_of(fresh) &&
              after.speculative.rounds == fresh.speculative.rounds &&
              after.speculative.copy_rounds == fresh.speculative.copy_rounds &&
              after.speculative.drafted_tokens == fresh.speculative.drafted_tokens,
          "what a request's copies did outlives it (" + std::to_string(fresh.speculative.rounds) +
              " rounds, " + std::to_string(fresh.speculative.copy_rounds) + " with a copy, then " +
              std::to_string(after.speculative.rounds) + " and " +
              std::to_string(after.speculative.copy_rounds) + ")");
    const std::vector<TokenId> own = tokens_of(wide);
    for (const std::uint32_t budget :
         {1U, 2U, 31U, 32U, 33U, 62U, 63U, 64U, 65U, 66U, 127U, 128U, 129U, 191U}) {
        const ninferno::GenerationResult result = answer(passage, budget);
        const std::string label                 = "a text again, budget " + std::to_string(budget);
        check_counters(result, sides, label);
        compare_near(passage.prompt, {own.begin(), own.begin() + std::ptrdiff_t(budget)},
                     tokens_of(result), label);
    }
    // The penalty counts a copied token once too.
    const ninferno::GenerationResult counted =
        engine.generate(engine.prepare_tokens(passage.prompt),
                        penalized(static_cast<std::uint32_t>(passage.penalized.size())));
    check_counters(counted, sides, "a text again, penalized");
    compare_near(passage.prompt, passage.penalized, tokens_of(counted), "a text again, penalized",
                 kPenalty);
    std::cout << "a text again, penalized: " << counted.speculative.copy_rounds
              << " rounds with a copy\n";
}

// Four requests at once with copies on (two of them repeat a text, enough for the copy window at
// four rows), and a second turn over the context cache.
void together(const Subject& subject, std::span<const Reference> references) {
    const std::uint32_t sides              = subject.most();
    ninferno::EngineOptions options        = options_for(subject, sides);
    options.max_concurrency                = 4;
    options.kv_capacity                    = ninferno::KvCapacityPolicy::explicit_capacity(16384);
    options.speculative.ngram_draft_tokens = 15;
    options.context_cache.enabled          = true;
    options.context_cache.host_state_slots = 4;
    options.context_cache.host_kv_capacity_bytes = std::size_t{256} << 20;
    ninferno::Engine engine(options);
    std::vector<ninferno::GenerationHandle> handles;
    for (const Reference& reference : references) {
        ninferno::RequestOptions request     = greedy(kOutputs);
        request.execution.allow_prefix_reuse = true;
        handles.push_back(engine.submit(engine.prepare_tokens(reference.prompt), request));
    }
    std::uint64_t mended = 0, copies = 0;
    std::vector<ninferno::GenerationResult> first;
    for (std::size_t i = 0; i < handles.size(); ++i) {
        first.push_back(handles[i].wait());
        const std::string label = "four at once, prompt " + std::to_string(i);
        check_counters(first.back(), sides, label);
        compare_near(references[i].prompt, references[i].tokens, tokens_of(first.back()), label);
        mended += first.back().speculative.mended_rounds;
        copies += first.back().speculative.copy_rounds;
    }
    std::cout << "four at once: " << mended << " mended rounds, " << copies << " copy rounds\n";
    check(mended > 0 && copies > 0, "four at once: no mended round or no copy round");
    for (std::size_t i = 0; i < references.size(); ++i) {
        // The next turn resumes from what the first one's rounds left, and says the same as a
        // request that computes it all.
        std::vector<TokenId> prompt     = references[i].prompt;
        const std::vector<TokenId> said = tokens_of(first[i]);
        prompt.insert(prompt.end(), said.begin(), said.end());
        const std::vector<TokenId> more = engine.tokenize_text(
            std::string(subject.turn) + "Now say it in one sentence." + subject.answer);
        prompt.insert(prompt.end(), more.begin(), more.end());
        ninferno::RequestOptions reuse     = greedy(48);
        reuse.execution.allow_prefix_reuse = true;
        const ninferno::GenerationResult resumed =
            engine.generate(engine.prepare_tokens(prompt), reuse);
        const ninferno::GenerationResult cold =
            engine.generate(engine.prepare_tokens(prompt, false), greedy(48));
        const std::string label = "a second turn, prompt " + std::to_string(i);
        check_counters(resumed, sides, label);
        check(resumed.reused_prompt_tokens > references[i].prompt.size(),
              label + ": nothing of the answer was reused");
        compare_near(prompt, tokens_of(cold), tokens_of(resumed), label);
    }
    ninferno::RequestOptions sampled             = greedy(kOutputs);
    sampled.execution.sampling.temperature       = 0.9F;
    sampled.execution.sampling.top_p             = 0.95F;
    sampled.execution.sampling.presence_penalty  = 0.3F;
    sampled.execution.sampling.frequency_penalty = 0.2F;
    sampled.execution.sampling.seed              = 7;
    const ninferno::GenerationResult result =
        engine.generate(engine.prepare_tokens(references.front().prompt), sampled);
    check_counters(result, sides, "a sampled request");
    std::cout << "a sampled request: " << result.speculative.mended_rounds << " mended rounds of "
              << result.speculative.rounds << '\n';
}

void score_divergences(const Subject& subject) {
    if (divergences.empty()) { return; }
    ninferno::EngineOptions options        = ninferno::test::engine_options();
    options.artifact_path                  = subject.artifact;
    options.purpose                        = ninferno::EnginePurpose::CausalScoring;
    // What the model holds of the two tokens, not what one more width of int8 kernels makes of it:
    // at a place Gemma 4 26B leaves open by 0.13 nats the widths of one text said 0.53 to 1.47.
    options.activations                    = ninferno::ActivationMode::Exact;
    options.max_context                    = 1024;
    options.kv_capacity                    = ninferno::KvCapacityPolicy::explicit_capacity(1024);
    options.prefill_chunk                  = 512;
    options.context_cache.enabled          = false;
    options.context_cache.host_state_slots = 0;
    options.context_cache.host_kv_capacity_bytes = 0;
    ninferno::Engine scorer(options);
    for (const Divergence& d : divergences) {
        const auto score = [&](const Divergence::Pick& pick) {
            std::vector<TokenId> sequence = d.prefix;
            sequence.push_back(pick.token);
            return static_cast<double>(
                       scorer.score_tokens(sequence, static_cast<std::uint32_t>(d.prefix.size()))
                           .back()) -
                   pick.penalty;
        };
        const double reference = score(d.reference);
        const double candidate = score(d.candidate);
        std::cout << subject.name << ", a divergence, " << d.label << ", after " << d.prefix.size()
                  << " tokens: " << d.reference.token << " (" << reference << ") against "
                  << d.candidate.token << " (" << candidate << ")\n";
        check(std::abs(reference - candidate) <= (d.penalized ? subject.tail_gap : kBugGap),
              d.label + ": a decisive divergence");
    }
    divergences.clear();
}

// One request decodes on while others join it for a few tokens each, and a load bound keeps the
// rounds they share two drafts deep.
void joined(const Subject& subject, const Reference& longer, std::span<const Reference> joiners) {
    ninferno::EngineOptions options = options_for(subject, subject.most());
    options.max_concurrency         = 2;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(8192);
    options.speculative.load        = {{.lanes = 2, .draft_tokens = 2}};
    ninferno::Engine engine(options);
    ninferno::GenerationHandle held =
        engine.submit(engine.prepare_tokens(longer.prompt), greedy(kOutputs));
    constexpr std::uint32_t kFew = 16;
    for (const Reference& reference : joiners) {
        const ninferno::GenerationResult result =
            engine.generate(engine.prepare_tokens(reference.prompt), greedy(kFew));
        compare_near(reference.prompt,
                     {reference.tokens.begin(), reference.tokens.begin() + std::ptrdiff_t(kFew)},
                     tokens_of(result), "a request that joins");
    }
    const ninferno::GenerationResult result = held.wait();
    compare_near(longer.prompt, longer.tokens, tokens_of(result), "a request others join");
    std::cout << "a request others join: " << result.speculative.capped_rounds << " rounds of "
              << result.speculative.rounds << " under the bound\n";
    check(result.speculative.capped_rounds > 0 &&
              result.speculative.capped_rounds < result.speculative.rounds,
          "a request others join: its rounds did not narrow and widen");
}

// A request alone in an engine for more has the text and the rounds it has in an engine for one: a
// round's frame is laid out for the rows of its window, which the next round's drafts are read by.
// Its side drafts are of rounds of one row alone, as the products' tables have them, so those
// rounds have a window of one row in an engine for any number.
void roomy(const Subject& subject, std::span<const Reference> references) {
    struct Alone {
        std::vector<TokenId> tokens;
        std::uint64_t rounds = 0, accepted = 0, mended = 0, copies = 0;

        bool operator==(const Alone&) const = default;
    };

    std::vector<Alone> one;
    for (const std::uint32_t places : {1U, 2U, 8U}) {
        ninferno::EngineOptions options =
            options_for(subject, ninferno::SpeculativeOptions::kSideDraftsAuto);
        options.speculative.side_drafts = {
            {.draft_tokens = subject.depth, .rows = 1, .columns = 4}};
        options.speculative.ngram_draft_tokens = 63;
        options.max_concurrency                = places;
        // Two contexts at most: one request runs, and the 27B's eight lanes fit a card of 16 GB.
        options.kv_capacity = ninferno::KvCapacityPolicy::explicit_capacity(std::min(places, 2U) *
                                                                            options.max_context);
        ninferno::Engine engine(options);
        for (std::size_t i = 0; i < references.size(); ++i) {
            const ninferno::GenerationResult result =
                engine.generate(engine.prepare_tokens(references[i].prompt), greedy(kOutputs));
            const ninferno::SpeculativeStats& s = result.speculative;
            Alone now{tokens_of(result), s.rounds, s.accepted_tokens, s.mended_rounds,
                      s.copy_rounds};
            if (places == 1) {
                one.push_back(std::move(now));
                continue;
            }
            check(now == one[i], "alone in an engine for " + std::to_string(places) + ", prompt " +
                                     std::to_string(i) + ": " + std::to_string(now.rounds) +
                                     " rounds against " + std::to_string(one[i].rounds) +
                                     " in an engine for one, " + std::to_string(now.accepted) +
                                     " drafts accepted against " + std::to_string(one[i].accepted));
        }
    }
}

void run(const Subject& subject) {
    std::vector<Reference> references;
    {
        ninferno::Engine chains(options_for(subject, 0));
        std::vector<const char*> texts(std::begin(kPrompts), std::end(kPrompts));
        texts.push_back(kPassage);
        for (const char* text : texts) {
            Reference reference{.prompt = chat(chains, subject, text)};
            const ninferno::GenerationResult result =
                chains.generate(chains.prepare_tokens(reference.prompt), greedy(kOutputs));
            check_counters(result, 0, "chains alone");
            check(result.generated_token_ids.size() == kOutputs, "chains alone: a short text");
            reference.tokens    = tokens_of(result);
            reference.rounds    = result.speculative.rounds;
            reference.penalized = tokens_of(
                chains.generate(chains.prepare_tokens(reference.prompt), penalized(kOutputs / 2)));
            references.push_back(std::move(reference));
        }
    }
    const Reference passage = std::move(references.back());
    references.pop_back();
    if (subject.copies_alone) {
        context_end(subject, passage, 63, 0);
        copying(subject, passage, references.front(), 0);
    }
    for (const std::uint32_t sides : {kNoMore, 2U, subject.most()}) {
        alone(subject, sides, references);
    }
    context_end(subject, references.front(), 0, subject.most());
    context_end(subject, passage, 63, subject.most());
    copying(subject, passage, references.front(), subject.most());
    together(subject, std::span<const Reference>(references).last(4));
    joined(subject, references.front(), std::span<const Reference>(references).last(3));
    references.push_back(passage);
    roomy(subject, references);
    score_divergences(subject);
}

} // namespace

int main() {
    std::cout.setf(std::ios::unitbuf); // progress survives an abort
    const char* assistant    = std::getenv("NINFERNO_TEST_GEMMA4_SIDE_DRAFTER");
    const char* dense_drafter = std::getenv("NINFERNO_TEST_DENSE_DFLASH2_SIDE_DRAFTER");
    const char* dflash_drafter = std::getenv("NINFERNO_TEST_DENSE_DFLASH_SIDE_DRAFTER");
    const Subject subjects[]   = {
        {.name     = "Gemma 4",
           .artifact = std::getenv("NINFERNO_TEST_GEMMA4_SIDE_ARTIFACT"),
           .drafter  = assistant != nullptr ? assistant : "",
           .user     = "<|turn>user\n",
           .answer   = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
           .turn     = "<turn|>\n<|turn>user\n"},
        {.name     = "Qwen 3.5",
           .artifact = std::getenv("NINFERNO_TEST_QWEN3_5_SIDE_ARTIFACT"),
           .drafter  = nullptr,
           .user     = "<|im_start|>user\n",
           .answer   = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
           .turn     = "<|im_end|>\n<|im_start|>user\n"},
        {.name     = "Qwen 3.5 with DFlash2",
           .artifact = std::getenv("NINFERNO_TEST_QWEN3_5_DFLASH2_SIDE_ARTIFACT"),
           .drafter  = std::getenv("NINFERNO_TEST_QWEN3_5_DFLASH2_SIDE_DRAFTER"),
           .user     = "<|im_start|>user\n",
           .answer   = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
           .turn     = "<|im_end|>\n<|im_start|>user\n",
           .backend  = ninferno::SpeculativeBackend::DFlash2,
           .depth    = 7},
        {.name     = "Qwen 3.5 with DFlash",
           .artifact = std::getenv("NINFERNO_TEST_QWEN3_5_DFLASH_SIDE_ARTIFACT"),
           .drafter  = std::getenv("NINFERNO_TEST_QWEN3_5_DFLASH_SIDE_DRAFTER"),
           .user     = "<|im_start|>user\n",
           .answer   = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
           .turn     = "<|im_end|>\n<|im_start|>user\n",
           .backend  = ninferno::SpeculativeBackend::DFlash,
           .depth    = 7},
        {.name         = "Muse Glimmer with DFlash2",
           .artifact     = std::getenv("NINFERNO_TEST_DENSE_DFLASH2_SIDE_ARTIFACT"),
           .drafter      = dense_drafter != nullptr ? dense_drafter : "",
           .user         = "<|start|>user<|message|>",
           .answer       = "<|eot|><|start|>assistant to=user<|message|>",
           .turn         = "<|eot|><|start|>user<|message|>",
           .backend      = ninferno::SpeculativeBackend::DFlash2,
           .depth        = 7,
           .copies_alone = true},
        {.name         = "gpt-oss with DFlash",
           .artifact     = std::getenv("NINFERNO_TEST_DENSE_DFLASH_SIDE_ARTIFACT"),
           .drafter      = dflash_drafter != nullptr ? dflash_drafter : "",
           .user         = "<|start|>user<|message|>",
           .answer       = "<|end|><|start|>assistant<|channel|>final<|message|>",
           .turn         = "<|end|><|start|>user<|message|>",
           .backend      = ninferno::SpeculativeBackend::DFlash,
           .depth        = 3,
           .copies_alone = true,
           // Its experts in int8 leave the tail open by far more: one token behind one text had
           // -8.3 nats in a prompt chunk of 512 and -19.5 in one of 128, where the exact model
           // has -19.4, and rounds without side drafts were up to 5.4 off plain decoding.
           .tail_gap = 5.0},
    };
    bool ran = false;
    try {
        for (const Subject& subject : subjects) {
            if (!subject.given()) { continue; }
            run(subject);
            ran = true;
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (!ran) {
        std::cout << "SKIP: set NINFERNO_TEST_GEMMA4_SIDE_ARTIFACT and "
                     "NINFERNO_TEST_GEMMA4_SIDE_DRAFTER, NINFERNO_TEST_QWEN3_5_SIDE_ARTIFACT, "
                     "NINFERNO_TEST_QWEN3_5_DFLASH2_SIDE_ARTIFACT, "
                     "NINFERNO_TEST_QWEN3_5_DFLASH_SIDE_ARTIFACT, "
                     "NINFERNO_TEST_DENSE_DFLASH_SIDE_ARTIFACT, or "
                     "NINFERNO_TEST_DENSE_DFLASH2_SIDE_ARTIFACT and "
                     "NINFERNO_TEST_DENSE_DFLASH2_SIDE_DRAFTER\n";
        return 77;
    }
    if (failures == 0) { std::cout << "side drafts real: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
