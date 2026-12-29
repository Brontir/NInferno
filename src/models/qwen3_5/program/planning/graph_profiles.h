#pragma once

// The CUDA graphs a start captures, a round at a time: the ranges of the frontier a definition
// covers, which of them one executable takes in place, and how many nodes it has. The plan keeps
// memory for these (sequence_bytes.h plan_graph_allowance) and the Program captures them
// (program/graphs.cpp).

#include "models/qwen3_5/program/planning/speculation_load.h"
#include "models/qwen3_5/program/planning/state_shape.h"
#include "models/qwen3_5/program/program.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

struct SequencePlanImpl;

// What the graphs follow beside the round.
struct GraphRules {
    StateShape model;
    std::uint32_t capacity       = 0;
    SpeculativeBackend backend   = SpeculativeBackend::None;
    KvCacheStorage kv_storage    = KvCacheStorage::BFloat16;
    bool exact                   = false; // --activations exact
    int compute_capability       = 0;     // the card's, major * 10 + minor (0: not known)
    std::int32_t multiprocessors = 0;
    // One may run beside the rounds (core/weight_walk.h): a masked drafter's are cut in two there
    // (DecodeGraphDefinition::seam).
    bool companion = false;
};

// Of a plan with its persistent layout, on the plan's card.
[[nodiscard]] GraphRules graph_rules(const SequencePlanImpl& plan);

// A captured round of `batch` rows: a plain step, or one that verifies `drafts` columns past the
// anchor, `chain` of them a chain, which a drafter proposes in `steps` steps (0: no drafter runs).
struct CapturedRound {
    std::uint32_t batch  = 1;
    std::uint32_t drafts = 0;
    std::uint32_t chain  = 0;
    std::uint32_t steps  = 0;
};

// The round of `batch` rows in window `w` of `windows`, whose chains may stop themselves (`chains`,
// SpeculativeOptions::sure_chains).
[[nodiscard]] CapturedRound captured_round(std::span<const LaunchWindowShape> windows,
                                           std::size_t w, std::uint32_t batch,
                                           const std::vector<SureChains>& chains = {});

// The round's graphs, by the frontiers they cover, through the capacity. Those of one topology
// class have the same nodes; `nodes` is the most they have.
[[nodiscard]] std::vector<GraphExecutionProfile> graph_profiles(const GraphRules& rules,
                                                                const CapturedRound& round);

// How many executables they take, and the Device memory of those.
[[nodiscard]] std::size_t graph_classes(std::span<const GraphExecutionProfile> profiles);
[[nodiscard]] std::size_t graph_bytes(const GraphRules& rules,
                                      std::span<const GraphExecutionProfile> profiles);

} // namespace ninferno::models::qwen3_5::detail
