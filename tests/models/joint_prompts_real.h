// Several short prompts that wait at once are read in one prefill call (decision 498). Under
// --activations exact each has the tokens and log probabilities that it has alone, on a real
// artifact: the prompts share a beginning that is kept, and each has a place of its own to keep.

#pragma once

#include "engine_exact_real.h"

#include "ninferno/engine.h"

#include <cstddef>
#include <cstdint>
#include <future>
#include <iostream>
#include <string>
#include <vector>

namespace ninferno::test::engine_exact {

inline void check_joint_prompts(const char* artifact, const std::string& label,
                                SpeculativeBackend drafter   = SpeculativeBackend::None,
                                const char* drafter_artifact = nullptr) {
    EngineOptions options       = ninferno::test::engine_options();
    options.artifact_path       = artifact;
    options.max_context         = 2048;
    options.kv_capacity         = KvCapacityPolicy::explicit_capacity(8 * 2048);
    options.max_concurrency     = 8;
    options.activations         = ActivationMode::Exact;
    options.kv_cache            = KvCacheStorage::BFloat16;
    options.sliding_kv_cache    = KvCacheStorage::BFloat16;
    options.speculative.backend = drafter;
    if (drafter != SpeculativeBackend::None) { options.speculative.draft_tokens = 3; }
    if (drafter_artifact != nullptr) { options.speculative.drafter = drafter_artifact; }
    Engine engine(options);
    const std::string text = kText;
    std::vector<std::vector<TokenId>> prompts;
    for (std::size_t i = 0; i < 8; ++i) {
        prompts.push_back(
            engine.tokenize_text(text.substr(0, 300) + text.substr(310 + 40 * i, 90 + 25 * i)));
    }
    const auto run = [&](std::size_t i) {
        RequestOptions request;
        request.execution.requested_output_tokens = 12;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.sampling.logprobs       = 2;
        return engine.generate(engine.prepare_tokens(prompts[i], false), request);
    };
    std::vector<GenerationResult> alone;
    for (std::size_t i = 0; i < prompts.size(); ++i) { alone.push_back(run(i)); }
    for (int turn = 0; turn < 3; ++turn) {
        std::vector<std::future<GenerationResult>> sent;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            sent.push_back(std::async(std::launch::async, run, i));
        }
        for (std::size_t i = 0; i < sent.size(); ++i) {
            const GenerationResult got = sent[i].get();
            bool same                  = got.generated_token_ids == alone[i].generated_token_ids &&
                        got.logprobs.size() == alone[i].logprobs.size();
            for (std::size_t t = 0; same && t < got.logprobs.size(); ++t) {
                same = got.logprobs[t].logprob == alone[i].logprobs[t].logprob;
            }
            check(same, label + ": prompt " + std::to_string(i) +
                            " has another answer beside seven others than alone");
        }
    }
    std::cout << label << ": eight prompts at once answered as alone\n";
}

} // namespace ninferno::test::engine_exact
