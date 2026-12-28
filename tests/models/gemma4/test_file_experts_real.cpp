// Gemma 4 under --expert-offload with the experts of its last layers in the artifact's file
// (EngineOptions::expert_file_layers, what the plan asks for where the host cannot pin them all):
// the host pins less with every layer left there, and the answers are the same. GPU, and an
// artifact of a Gemma 4 with routed experts, not NVFP4. Env: NINFERNO_TEST_ARTIFACT (else skip 77).

#include "core/arena.h"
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

int main() {
    const char* artifact = std::getenv("NINFERNO_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: NINFERNO_TEST_ARTIFACT is not set\n";
        return 77;
    }
    int failures = 0;
    try {
        std::vector<ninferno::TokenId> answer;
        std::size_t pinned = 0;
        for (const std::uint32_t in_file : {0U, 1U, 7U, 1000U}) {
            ninferno::EngineOptions options = ninferno::test::engine_options();
            options.artifact_path           = artifact;
            options.max_context             = 4096;
            options.kv_capacity             = ninferno::KvCapacityPolicy::explicit_capacity(4096);
            options.context_cache.enabled   = false;
            options.expert_offload          = ninferno::ExpertOffload::Fixed;
            options.expert_cache_mib        = 1024;
            options.expert_file_layers      = in_file;
            ninferno::Engine engine(options);
            const std::size_t now = ninferno::pinned_host_bytes();
            // A call of several hundred tokens, and rounds of one.
            const std::vector<ninferno::TokenId> text =
                engine.tokenize_text("An expert that waits in a file answers as one in memory. ");
            std::vector<ninferno::TokenId> prompt(700);
            for (std::size_t i = 0; i < prompt.size(); ++i) { prompt[i] = text[i % text.size()]; }
            ninferno::RequestOptions request;
            request.execution.requested_output_tokens = 48;
            request.execution.sampling.temperature    = 0.0F;
            request.stop.include_model_defaults       = false;
            const auto said =
                engine.generate(engine.prepare_tokens(std::move(prompt), false), request)
                    .generated_token_ids;
            std::cout << in_file << " layers in the file: " << (now >> 20) << " MiB pinned\n";
            if (in_file == 0) {
                answer = said;
            } else if (now >= pinned) {
                std::cerr << "FAIL: the host pins as much as with fewer layers in the file\n";
                ++failures;
            }
            if (said != answer || said.size() != 48) {
                std::cerr << "FAIL: another answer\n";
                ++failures;
            }
            pinned = now;
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}
