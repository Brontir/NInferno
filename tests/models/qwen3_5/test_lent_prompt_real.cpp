// A prompt of several chunks under --expert-offload (#2335): read in one wide call, in memory that
// the experts' cache lends, it gives the answers of the calls of an explicit --prefill-chunk, and
// so does a short prompt after it, for which the experts are back. So does a chat of many turns,
// where calls of a few tokens come between the wide ones. GPU, and an artifact of a model
// with routed experts. Env: NINFERNO_TEST_ARTIFACT (else skip 77), NINFERNO_TEST_EXPERT_CACHE, the
// cache in MiB (default 4096).

#include "ninferno/engine.h"
#include "ninferno/types.h"
#include "support/engine_options.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<std::vector<ninferno::TokenId>> answers(const char* artifact, std::uint32_t cache_mib,
                                                    bool automatic) {
    ninferno::EngineOptions options = ninferno::test::engine_options();
    options.artifact_path           = artifact;
    options.max_context             = 16384;
    options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(16384);
    options.context_cache.enabled   = false;
    options.expert_offload          = ninferno::ExpertOffload::Fixed;
    options.expert_cache_mib        = cache_mib;
    // The same bytes at every width of a call, in keys that Qwen and Gemma both have.
    options.activations             = ninferno::ActivationMode::Exact;
    options.kv_cache                = ninferno::KvCacheStorage::Fp8E4M3Row256;
    options.prefill_chunk           = 2048;
    options.prefill_chunk_automatic = automatic;
    options.prefill_chunk_widens    = false;
    ninferno::Engine engine(options);
    const std::vector<ninferno::TokenId> text =
        engine.tokenize_text("The experts that make room for a long prompt come back after it. ");
    std::vector<std::vector<ninferno::TokenId>> out;
    for (const std::size_t length : {std::size_t{12000}, std::size_t{300}, std::size_t{5000}}) {
        std::vector<ninferno::TokenId> prompt(length);
        for (std::size_t i = 0; i < length; ++i) { prompt[i] = text[i % text.size()]; }
        ninferno::RequestOptions request;
        request.execution.requested_output_tokens = 48;
        request.execution.sampling.temperature    = 0.0F;
        request.stop.include_model_defaults       = false;
        out.push_back(engine.generate(engine.prepare_tokens(std::move(prompt), false), request)
                          .generated_token_ids);
    }
    ninferno::PromptInput chat;
    for (int turn = 0; turn < 25; ++turn) {
        ninferno::ChatMessage message;
        message.role     = turn % 2 == 0 ? ninferno::ChatRole::User : ninferno::ChatRole::Assistant;
        std::string said = "Turn " + std::to_string(turn) + ".";
        for (int i = 0; i < 30; ++i) {
            said += " The experts that make room for a long prompt come back after it.";
        }
        message.parts.push_back({.kind = ninferno::MessagePartKind::Text, .text = std::move(said)});
        chat.messages.push_back(std::move(message));
    }
    ninferno::RequestOptions request;
    request.execution.requested_output_tokens = 48;
    request.execution.sampling.temperature    = 0.0F;
    request.stop.include_model_defaults       = false;
    out.push_back(engine.generate(engine.prepare(std::move(chat)), request).generated_token_ids);
    return out;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFERNO_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: NINFERNO_TEST_ARTIFACT is not set\n";
        return 77;
    }
    int failures = 0;
    try {
        const char* asked         = std::getenv("NINFERNO_TEST_EXPERT_CACHE");
        const std::uint32_t cache = asked != nullptr ? std::stoul(asked) : 4096U;
        const auto narrow = answers(artifact, cache, false), wide = answers(artifact, cache, true);
        for (std::size_t i = 0; i < narrow.size(); ++i) {
            if (narrow[i] != wide[i] || narrow[i].size() != 48) {
                std::cerr << "FAIL: prompt " << i << " has another answer\n";
                ++failures;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}
