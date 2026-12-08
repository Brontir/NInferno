#pragma once

// What the kernel warm-up's width loop measured (model_instance.cpp), kept across starts. The loop
// runs one prefill of every kernel class width up to the chunk (warmup_widths.h) for two lasting
// effects only: the Device memory the kernels' code takes once loaded (lazy module loading) and
// the per-thread stack limit, which the driver raises to the largest frame launched. Both depend
// on what runs, not on the free memory: the same binary, GPU, driver, model, plan and route data
// launch the same kernels. A later start with the same inputs skips the loop (one decode request
// still runs) and the rest of the code loads at first use, after the plan: so the plan reserves
// what the loop keeps in a process that had loaded no kernel before (a cold one), the larger of
// that and the declared allowance (64 MiB), from the selection on (PlanRungCost::warm_up_bytes):
// the start that skips the loop serves the rung the loop would have left it (#1484: RTX 4070 Ti
// SUPER, Qwen3.5-9B-MTP, a cold loop kept 128 MiB; one in a process whose earlier Engine had
// loaded the code kept 18 MiB, and a record of that let later starts serve a rung the loop would
// have moved down). The decode-graph probe still runs, and the plan is still checked on the
// memory free then.
//
// Every completed loop writes the record. A loop in a warm process (an earlier Engine of this
// process loaded kernels) records its bytes beside the cold measurement but never replaces it, and
// a record without a confirmed cold measurement is not used: the start runs the loop. The bytes
// are a difference of the device's free memory, which another process on the GPU can move while
// the loop runs, so one cold loop writes a candidate only: the record is used once a second cold
// loop with the same inputs measured the same (warm_up_records_agree), at the larger of the two;
// one that does not agree is the new candidate. A warm process that skips the loop reserves the
// warm loop's bytes where they were recorded: the code an earlier Engine loaded is out of its free
// memory already, and the cold bytes would reserve it twice (RTX 4070 Ti SUPER,
// Qwen3.6-35B-A3B IQ2_XXS with DFlash built again after plain decode's trial: rung 14 of 70
// against the loop's rung 12).
//
// The key is the SHA-256 of a text naming every such input (warm_up_key_text in
// model_instance.cpp); one file per key under cache_dir()/warm-up. NINFERNO_WARMUP_CACHE=0 (off,
// no, false) neither reads nor writes it. A record that cannot be read is a miss. The dry run with
// the weights (plan_engine, ninferno-serve --plan) reads the same record as the start; the plan
// without the weights (plan_dry_run.h, pure) keeps the declared allowance.

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace ninferno::runtime {

struct WarmUpRecord {
    // The cold loop's measurement: the stack limit after it (reported only), the step that raised
    // it last, and the Device memory it left once its small probe was gone (the kernels' code, the
    // stack's local memory, the graphs the driver keeps). 0 bytes: no cold loop measured yet.
    std::size_t stack_limit_bytes = 0;
    std::size_t loop_bytes        = 0;
    std::string stack_limit_source;
    bool confirmed = false; // a second cold loop measured the same
    // What the last loop in a warm process left (reported only; 0: none ran).
    std::size_t warm_loop_bytes = 0;
};

// The record after a loop with these inputs measured `loop_bytes` and `stack_limit_bytes` (its
// last raise from `source`) in a cold process or not, over the record kept (nullopt: none).
[[nodiscard]] WarmUpRecord merge_warm_up_loop(const std::optional<WarmUpRecord>& kept,
                                              std::size_t loop_bytes, std::size_t stack_limit_bytes,
                                              std::string source, bool cold);

// What a start that skips the loop reserves for the warm-up: the larger of `allowance` and what
// the loop keeps in a process like this one: in a cold process the confirmed cold loop's bytes; in
// a warm one (an earlier Engine of the process loaded kernels, whose code the loop would not load
// again) a warm loop's where one was recorded, else the cold loop's. nullopt where the record
// cannot be used (none, no confirmed cold measurement): the start runs the loop and reserves the
// allowance.
[[nodiscard]] std::optional<std::size_t>
warm_up_kept_reserve(const std::optional<WarmUpRecord>& kept, std::size_t allowance, bool cold);

// False when NINFERNO_WARMUP_CACHE says 0, off, no or false.
[[nodiscard]] bool warm_up_cache_enabled();

// The record of `key_text` (its SHA-256 names the file), confirmed or a candidate; nullopt when
// there is none, it cannot be read, or the cache is off.
[[nodiscard]] std::optional<WarmUpRecord> read_warm_up_record(std::string_view key_text);

// Two cold loops measured the same: the same stack limit, and bytes within max(32 MiB, 2 %).
[[nodiscard]] bool warm_up_records_agree(const WarmUpRecord& a, const WarmUpRecord& b);

// Writes the record of `key_text`, best effort: a cache that cannot be written is skipped.
void write_warm_up_record(std::string_view key_text, const WarmUpRecord& record);

// The directory the records live in (cache_dir()/warm-up; empty without a cache directory).
[[nodiscard]] std::filesystem::path warm_up_cache_dir();

} // namespace ninferno::runtime
