// The kernel warm-up record's wiring on NINFERNO_TEST_ARTIFACT (#1484), in a cache directory of its
// own: the dry run (plan_engine) and the start name the same record key, and the selection and the
// warm-up too; in a cold process a confirmed record is used by the dry run, the selection and the
// warm-up alike (the loop skipped, its recorded residency reserved); once a warm-up ran the process
// is warm, and the same record is ignored by all three (the loop runs at the declared allowance)
// and keeps its cold measurement. Neither start, its probe programs included, leaves a graph upload
// without its launch (graph_uploads_unlaunched). Env: NINFERNO_TEST_ARTIFACT (else skip 77).
#include "core/decode_graph.h"
#include "ninferno/engine.h"
#include "ninferno/types.h"
#include "runtime/engine/warmup_cache.h"

#include "support/posix.h"
#include "support/temp_dir.h"
#include "support/engine_options.h"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr std::uint64_t kMiB       = std::uint64_t{1} << 20;
constexpr std::uint64_t kAllowance = 64 * kMiB;
constexpr std::uint64_t kRecorded  = 512 * kMiB;

ninferno::EngineOptions options_for(const std::string& artifact) {
    ninferno::EngineOptions options = ninferno::test::engine_options();
    options.artifact_path   = artifact;
    options.max_context     = 4096;
    options.max_concurrency = 2;
    options.kv_capacity     = ninferno::KvCapacityPolicy::automatic();
    return options;
}

std::string mib(std::uint64_t bytes) { return std::to_string(bytes / kMiB) + " MiB"; }

} // namespace

int main() {
    const char* artifact = std::getenv("NINFERNO_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: NINFERNO_TEST_ARTIFACT is not set\n";
        return 77;
    }
    // A cache of its own, never the user's (ctest turns the record off for GPU tests).
    const auto root = unique_temp_dir("ninferno-warm-up-record-real");
    ::setenv("XDG_CACHE_HOME", root.string().c_str(), 1);
    ::unsetenv("NINFERNO_WARMUP_CACHE");
    namespace rt = ninferno::runtime;
    try {
        const ninferno::PlanSummary first = ninferno::plan_engine(options_for(artifact));
        if (first.warm_up_key.empty()) {
            std::cout
                << "SKIP: this build keeps no warm-up record (a changed tree or no checkout)\n";
            return 77;
        }
        expect(first.allowance_bytes == kAllowance,
               "no record: the dry run reserves the allowance, " + mib(first.allowance_bytes));
        // A confirmed cold measurement of 512 MiB under the key the dry run named.
        rt::write_warm_up_record(
            first.warm_up_key,
            rt::WarmUpRecord{.stack_limit_bytes = 160, .loop_bytes = kRecorded, .confirmed = true});
        const ninferno::PlanSummary cold_dry = ninferno::plan_engine(options_for(artifact));
        expect(cold_dry.warm_up_key == first.warm_up_key, "the dry run names one key");
        expect(cold_dry.allowance_bytes == kRecorded,
               "a cold dry run reserves the recorded residency, " + mib(cold_dry.allowance_bytes));
        {
            ninferno::Engine cold(options_for(artifact));
            expect(ninferno::graph_launches() != 0 && ninferno::graph_uploads_unlaunched() == 0,
                   "a cold start launches every graph it uploads");
            const ninferno::MemorySummary memory = cold.memory_summary();
            expect(memory.kernel_warm_up_cold, "the first Engine's process is cold");
            expect(memory.plan.warm_up_key == first.warm_up_key,
                   "the start's selection reads the dry run's key");
            expect(memory.kernel_warm_up_key == first.warm_up_key,
                   "the start's warm-up reads the selection's key");
            expect(memory.kernel_warm_up_from_cache, "a cold start skips the loop on the record");
            expect(memory.kernel_warm_up_reserve_bytes == kRecorded &&
                       memory.plan.allowance_bytes == kRecorded,
                   "a cold start reserves the recorded residency from the selection on, " +
                       mib(memory.plan.allowance_bytes) + " / " +
                       mib(memory.kernel_warm_up_reserve_bytes));
            expect(memory.plan.selected_rung == cold_dry.rung,
                   "the cold start selects the dry run's rung (" +
                       std::to_string(memory.plan.selected_rung) + " against " +
                       std::to_string(cold_dry.rung) + ")");
        }
        // The process is warm now: the record is ignored by the dry run, the selection and the
        // warm-up, and its cold measurement stays.
        const ninferno::PlanSummary warm_dry = ninferno::plan_engine(options_for(artifact));
        expect(warm_dry.allowance_bytes == kAllowance,
               "a warm dry run reserves the allowance, " + mib(warm_dry.allowance_bytes));
        {
            ninferno::Engine warm(options_for(artifact));
            expect(ninferno::graph_uploads_unlaunched() == 0,
                   "a start with its warm-up loop launches every graph it uploads");
            const ninferno::MemorySummary memory = warm.memory_summary();
            expect(!memory.kernel_warm_up_cold, "a second Engine's process is warm");
            expect(!memory.kernel_warm_up_from_cache, "a warm start runs the loop");
            expect(memory.kernel_warm_up_reserve_bytes == kAllowance &&
                       memory.plan.allowance_bytes == kAllowance,
                   "a warm start reserves the allowance from the selection on, " +
                       mib(memory.plan.allowance_bytes) + " / " +
                       mib(memory.kernel_warm_up_reserve_bytes));
            expect(memory.plan.warm_up_key == memory.kernel_warm_up_key,
                   "the warm start's selection and warm-up read one key");
        }
        const auto kept = rt::read_warm_up_record(first.warm_up_key);
        expect(kept && kept->confirmed && kept->loop_bytes == kRecorded &&
                   kept->warm_loop_bytes != 0,
               "a warm loop records its bytes beside the cold measurement and keeps it");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " warm-up record\n";
    return failures ? 1 : 0;
}
