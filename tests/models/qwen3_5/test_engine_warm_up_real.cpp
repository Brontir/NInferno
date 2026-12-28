// The kernel warm-up of an Engine of NINFERNO_TEST_ARTIFACT (any family) finds a prompt's kernels
// without running them (core/kernel_recording.h): once the Engine stands, a prompt of every width
// class the warm-up covered, with its rounds, takes no more Device memory and leaves the stack
// limit, which is within the plan's (plan_frame_bytes). The start selects the dry run's rung,
// serves it or a higher one, launches every graph it uploads and keeps no more memory than the plan
// had for it, in graphs of the plan's shapes. Prints what the prompts took.
// Env: NINFERNO_TEST_ARTIFACT (else skip 77); NINFERNO_TEST_SPEC ("mtp:5", "dflash2:7", "dflash:3";
// unset: plain decode), NINFERNO_TEST_DRAFTER (a drafter in a file of its own) and
// NINFERNO_TEST_EXPERT_CACHE (the routed experts stay on the host, with a Device cache of so many
// MiB).
#include "core/decode_graph.h"
#include "ninferno/engine.h"
#include "ninferno/types.h"
#include "support/engine_options.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

struct Taken {
    std::size_t free_bytes = 0, total_bytes = 0, stack_limit = 0;

    static Taken now() {
        Taken t;
        if (cudaMemGetInfo(&t.free_bytes, &t.total_bytes) != cudaSuccess ||
            cudaDeviceGetLimit(&t.stack_limit, cudaLimitStackSize) != cudaSuccess) {
            throw std::runtime_error("the Device's memory cannot be read");
        }
        return t;
    }
};

ninferno::SpeculativeOptions speculation_of(const char* spec, const char* drafter) {
    ninferno::SpeculativeOptions out;
    if (spec == nullptr) { return out; }
    const std::string text = spec;
    const std::string name = text.substr(0, text.find(':'));
    out.backend            = name == "mtp"       ? ninferno::SpeculativeBackend::Mtp
                             : name == "dflash2" ? ninferno::SpeculativeBackend::DFlash2
                                                 : ninferno::SpeculativeBackend::DFlash;
    out.draft_tokens       = static_cast<std::uint32_t>(std::stoul(text.substr(name.size() + 1)));
    if (drafter != nullptr) { out.drafter = drafter; }
    return out;
}

ninferno::RequestOptions greedy(std::uint32_t tokens) {
    ninferno::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.allow_prefix_reuse      = false;
    options.execution.sampling.temperature    = 0.0F;
    return options;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFERNO_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: NINFERNO_TEST_ARTIFACT is not set\n";
        return 77;
    }
    try {
        ninferno::EngineOptions options = ninferno::test::engine_options();
        options.artifact_path           = artifact;
        options.max_context             = 8192;
        options.kv_capacity             = ninferno::KvCapacityPolicy::automatic();
        options.speculative =
            speculation_of(std::getenv("NINFERNO_TEST_SPEC"), std::getenv("NINFERNO_TEST_DRAFTER"));
        if (const char* cache = std::getenv("NINFERNO_TEST_EXPERT_CACHE")) {
            options.expert_offload   = ninferno::ExpertOffload::Fixed;
            options.expert_cache_mib = static_cast<std::uint32_t>(std::stoul(cache));
        }
        const std::uint32_t planned = ninferno::plan_engine(options).rung;
        ninferno::Engine engine(options);
        const ninferno::MemorySummary memory = engine.memory_summary();
        expect(memory.plan.selected_rung == planned && memory.plan.rung <= planned,
               "the start selects the dry run's rung and serves it or a higher one");
        expect(memory.cuda_graphs <= memory.cuda_graphs_planned,
               "every graph is of a shape the plan has");
        expect(memory.kernel_warm_up_lasting_bytes <= memory.kernel_warm_up_planned_bytes,
               "the plan keeps what the warm-up takes");
        expect(ninferno::graph_launches() != 0 && ninferno::graph_uploads_unlaunched() == 0,
               "the start launches every graph it uploads");
        const std::vector<ninferno::TokenId> text =
            engine.tokenize_text("Every width of a prompt has its kernels, and each of them was "
                                 "asked for before the free memory was measured. ");
        const Taken before = Taken::now();
        for (const std::uint32_t width : memory.kernel_warm_up_widths_run) {
            std::vector<ninferno::TokenId> prompt(width);
            for (std::size_t i = 0; i < width; ++i) { prompt[i] = text[i % text.size()]; }
            (void)engine.generate(engine.prepare_tokens(std::move(prompt), false), greedy(8));
        }
        const Taken after = Taken::now();
        const std::size_t taken =
            before.free_bytes > after.free_bytes ? before.free_bytes - after.free_bytes : 0;
        std::cout << "warm-up | " << memory.kernel_warm_up_widths_run.size() << " widths of 1.."
                  << memory.kernel_warm_up_prefill_widths << " run after the start took "
                  << (taken >> 10) << " KiB more, stack limit " << before.stack_limit << " -> "
                  << after.stack_limit << " B of " << memory.stack_limit_planned_bytes
                  << " planned | " << memory.kernel_warm_up_seconds << " s, kept "
                  << (memory.kernel_warm_up_lasting_bytes >> 20) << " MiB\n";
        expect(!memory.kernel_warm_up_widths_run.empty(), "an automatic fit warms up");
        expect(after.stack_limit <= memory.stack_limit_planned_bytes,
               "the plan keeps the stack of the largest frame");
        expect(taken == 0, "the prompts loaded no kernel the warm-up missed");
        expect(after.stack_limit == before.stack_limit,
               "no kernel of the prompts has a larger frame");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " warm-up\n";
    return failures ? 1 : 0;
}
