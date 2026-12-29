#include "models/qwen3_5/program/planning/graph_profiles.h"

#include "core/device_class.h"
#include "core/graph_memory.h"
#include "models/qwen3_5/program/planning/sequence_plan.h"
#include "ops/dsa/select_split.h"
#include "ops/softmax_attention/captured_launches.h"
#include "ops/softmax_attention/sliding_window/route.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <stdexcept>

namespace ninferno::models::qwen3_5::detail {
namespace {
std::vector<GraphExecutionProfile>
ranges_through(std::uint32_t max_frontier, const std::vector<std::uint32_t>& preferred_ends) {
    std::vector<GraphExecutionProfile> out;
    std::uint32_t begin = 0;
    for (const std::uint32_t preferred_end : preferred_ends) {
        if (begin > max_frontier) { break; }
        const std::uint32_t end = std::min(preferred_end, max_frontier);
        out.push_back({begin, end});
        if (end == max_frontier) { return out; }
        begin = end + 1;
    }
    if (begin <= max_frontier) { out.push_back({begin, max_frontier}); }
    return out;
}

std::vector<GraphExecutionProfile> dflash_base_ranges(std::uint32_t capacity,
                                                      std::uint32_t draft_window) {
    if (draft_window == 0 || capacity == 0) { return {}; }
    const std::uint32_t block        = draft_window + 1;
    const std::uint32_t max_frontier = capacity - 1;
    std::vector<std::uint32_t> ends{
        96U, 127U, 511U, 1023U, 2047U, 4095U, 8191U, 16383U, 32767U, 65536U, 131072U, 196608U,
    };
    const auto add_target_boundary = [&](std::uint32_t visible_end) {
        if (visible_end >= block) { ends.push_back(visible_end - block); }
    };
    for (const std::uint32_t visible_end : {128U, 512U, 2048U, 4096U, 8198U, 16390U, 32768U}) {
        add_target_boundary(visible_end);
    }
    if (draft_window >= 6 && draft_window <= 15) {
        add_target_boundary(draft_window <= 11 ? 512U : 1024U);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    return ranges_through(max_frontier, ends);
}

std::vector<GraphExecutionProfile> plain_ranges(std::uint32_t capacity) {
    // E+1 is the one-token visible window. Early ranges limit empty producer CTAs; later ranges
    // follow measured split-policy transitions until the producer grid reaches its fixed cap.
    return ranges_through(capacity - 1, {127, 511, 2047, 4095, 8197, 16389, 32767});
}

std::vector<GraphExecutionProfile> chain_ranges(std::uint32_t capacity,
                                                std::uint32_t draft_window) {
    if (draft_window == 0 || capacity == 0) { return {}; }
    // Bound the final AR window E+2K at split-policy transitions until the grid reaches its cap.
    std::vector<std::uint32_t> ends;
    const auto add_shifted = [&](std::uint32_t visible_end, std::uint32_t offset) {
        if (visible_end >= offset) { ends.push_back(visible_end - offset); }
    };
    for (const std::uint32_t visible_end : {128U, 512U, 2048U, 4096U, 8198U, 16390U, 32768U}) {
        add_shifted(visible_end, 2 * draft_window);
    }
    // Target verify and MTP batch both have T=K+1 and W=E+K+1. Preserve one concrete INT8
    // implementation per range at the T=4/5/6 launch boundaries.
    if (draft_window == 3) {
        add_shifted(1029, draft_window + 1);
    } else if (draft_window == 4) {
        for (const std::uint32_t visible_end : {128U, 512U, 1029U}) {
            add_shifted(visible_end, draft_window + 1);
        }
    } else if (draft_window == 5) {
        for (const std::uint32_t visible_end : {128U, 160U, 2054U, 8198U}) {
            add_shifted(visible_end, draft_window + 1);
        }
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    return ranges_through(capacity - 1, ends);
}

std::vector<GraphExecutionProfile> masked_draft_ranges(SpeculativeBackend backend,
                                                       std::uint32_t capacity,
                                                       std::uint32_t draft_window) {
    if (capacity == 0 || draft_window == 0 || draft_window > 15) {
        throw std::invalid_argument("invalid masked draft graph dimensions");
    }
    if (backend == SpeculativeBackend::DFlash2) {
        // The drafter's sliding attention runs direct to 96 or 128 visible keys: a range that ended
        // there would need an executable of its own for a context's first hundred tokens.
        return ranges_through(capacity - 1, {511, 2047, 8191, 32767});
    }
    return dflash_base_ranges(capacity, draft_window);
}

// The kernels a round launches a layer of the model, its once-a-round share apart: the most of the
// captures of decision 187 (thirteen models on nine boards; an MoE's with its experts offloaded
// too). The norms, the mixers' own kernels and the attention are the family's; a linear takes one
// to three by its format and route, and those alone differ between boards and formats: a plain
// step of Qwen3.8 27B has 735 to 1077 nodes, one of Muse Glimmer 30B 686 for one row and 999 for
// two, whose activations each of its six linears quantizes in a kernel of its own.
struct RoundKernels {
    double plain;   // a plain step's
    double verify;  // a round's verify, with its share of the acceptance
    double exact;   // the same under --activations exact, to 48 columns
    double wide;    // and past them, where its linears go in parts
    double step;    // not a layer's: a step of an MTP drafter
    double block;   // not a layer's: a masked drafter's block
    double linears; // the matrices a layer multiplies by, each a call of its own
};

RoundKernels round_kernels(const StateShape& model) {
    switch (model.family) {
    case StateFamily::Gemma4:
        if (model.experts) { return {17, 21.6, 21.6, 30, 46, 0, 4}; }
        return model.layer_inputs ? RoundKernels{15.9, 16.6, 16.6, 26, 46, 0, 6.4}
                                  : RoundKernels{14.8, 15.2, 15.2, 24, 46, 0, 4.9};
    case StateFamily::DenseDecoder:
        return model.experts ? RoundKernels{13, 13, 14, 24, 0, 240, 4}
                             : RoundKernels{19.1, 19.4, 18.4, 24, 0, 130, 7};
    case StateFamily::NemotronH:
        return {12.9, 14, 14, 24, 25, 0, 4};
    case StateFamily::Qwen4:
        return {24.8, 40.6, 40.6, 46, 43, 0, 8};
    case StateFamily::Inkling2:
        return {40.4, 40.4, 40.4, 56, 0, 0, 10};
    case StateFamily::Qwen35:
        break;
    }
    // (Two more beside experts: Volta quantizes two to four rows in kernels of their own.)
    if (model.experts) { return {19, 19, 20, 34.3, 24, 170, 5.4}; }
    return {17, 18, 20, 34.3, 24, 170, 5.4};
}

constexpr std::uint32_t kOnceKernels      = 12; // the gather, the last norm, the head, the sampling
constexpr std::uint32_t kAcceptKernels    = 10; // a round's own, its copies included
constexpr std::uint32_t kExactPartColumns = 48;

// The launches of a round that follow the length of the text.
struct FrontierLaunches {
    int target  = 0; // a full layer's attention in the verify, or that a QSA or DSA selects
    int drafter = 0; // a sliding layer's in the drafter's block, or its steps that select
    int splits  = 0; // all layers' further kernels of DSA selections that go in chunks

    friend bool operator==(const FrontierLaunches&, const FrontierLaunches&) = default;
};

FrontierLaunches frontier_launches(const GraphRules& rules, const CapturedRound& round,
                                   std::uint32_t max_frontier) {
    const StateShape& model = rules.model;
    const auto keys         = [&](std::uint64_t past) { // the most a call sees
        return static_cast<std::uint32_t>(
            std::min<std::uint64_t>(rules.capacity, max_frontier + 1ULL + past));
    };
    const ops::CapturedAttention call{.compute_capability = rules.compute_capability,
                                      .sms                = rules.multiprocessors,
                                      .query_heads        = model.query_heads,
                                      .kv_heads           = model.kv_heads,
                                      .head_dim           = model.head_dim,
                                      .batch              = static_cast<int>(round.batch),
                                      .tokens             = static_cast<int>(round.drafts + 1U),
                                      .keys               = static_cast<int>(keys(round.drafts)),
                                      .exact              = rules.exact};
    // An indexer's layers attend as without one until a call may see more than it keeps; under
    // --activations exact Qwen4's always select (execution/text.cpp qwen4_qsa_attention).
    const auto selects = [&](std::uint32_t visible) {
        return model.indexer_dense_keys != 0 && visible > model.indexer_dense_keys &&
               !(rules.exact && model.family == StateFamily::Qwen4);
    };
    FrontierLaunches out;
    if (model.indexer_dense_keys != 0) {
        out.target = selects(keys(round.drafts)) ? 1 : 0;
        for (std::uint32_t step = 0; step + 1U < round.steps; ++step) { // context_work.cpp
            out.drafter += selects(keys(round.drafts + step + 1ULL)) ? 1 : 0;
        }
        if (model.family == StateFamily::NemotronH) {
            const auto further = [&](std::uint32_t visible, std::uint32_t columns) {
                return selects(visible) ? ops::dsa_select_launches(static_cast<int>(visible),
                                                                   static_cast<int>(columns),
                                                                   rules.multiprocessors) -
                                              ops::dsa_select_launches(1, 1, 1)
                                        : 0;
            };
            // The verify's layers, the drafter's one over the same columns, and its steps.
            const int layers = static_cast<int>(model.full_layers) + (round.steps != 0 ? 1 : 0);
            out.splits = layers * further(keys(round.drafts), round.batch * (round.drafts + 1U));
            for (std::uint32_t step = 0; step + 1U < round.steps; ++step) {
                out.splits += further(keys(round.drafts + step + 1ULL), round.batch);
            }
        }
    } else if (model.family == StateFamily::Qwen35 || model.family == StateFamily::Qwen4) {
        out.target = ops::causal_captured_launches(call, rules.kv_storage);
    } else {
        const bool gemma      = model.family == StateFamily::Gemma4;
        const bool coded_rows = gemma && rules.kv_storage != KvCacheStorage::BFloat16;
        out.target            = ops::gemma4_captured_launches(call, coded_rows);
        if (gemma && round.drafts != 0 && rules.backend == SpeculativeBackend::Mtp) {
            // Its drafter's steps attend to the same rows, a round of copies alone has one too.
            ops::CapturedAttention step = call;
            step.tokens                 = 1;
            out.drafter                 = ops::gemma4_captured_launches(step, coded_rows);
        }
    }
    if (round.steps != 0 && is_masked_draft_backend(rules.backend) && model.drafter &&
        model.drafter->local_layers != 0) {
        // The dense family's drafter queries its whole block, Qwen 3.6's the round's columns.
        const int columns =
            model.family == StateFamily::DenseDecoder ? 16 : static_cast<int>(round.chain + 1U);
        const auto direct = ops::detail::sliding_window_direct_context(
            model.drafter->window, columns, static_cast<int>(round.batch));
        out.drafter = max_frontier <= direct ? 1 : 2;
    }
    return out;
}

std::uint32_t round_nodes(const GraphRules& rules, const CapturedRound& round,
                          const FrontierLaunches& launches) {
    const RoundKernels k       = round_kernels(rules.model);
    const std::uint32_t tokens = round.batch * (round.drafts + 1U);
    const int card             = rules.compute_capability; // 0: none in particular
    double layer = round.drafts == 0 ? (rules.exact ? std::min(k.plain, k.exact) : k.plain)
                   : rules.exact && tokens > kExactPartColumns ? k.wide
                   : rules.exact                               ? k.exact
                                                               : k.verify;
    // Before sm_80 an int8 call past eight columns goes through ggml's matrix kernel: a linear's
    // activations, its product, the seam of its streams and its epilogue, two kernels more than
    // the table's. Volta's own decodes the weights of a wide call in halves, for two more.
    const bool turing = card != 0 && card < 80;
    if (turing && !rules.exact && tokens > 8) { layer += (card < 75 ? 4 : 2) * k.linears; }
    double nodes = kOnceKernels + layer * rules.model.layers + launches.splits;
    if (rules.model.indexer_dense_keys == 0) {
        // The table has an attention of two kernels. Every layer has the launches of a full one
        // where its kernel serves the sliding ones too: in a dense model, and in Gemma 4 under
        // --activations exact before sm_80, a launch a row.
        const bool every = rules.model.family == StateFamily::DenseDecoder ||
                           (rules.model.family == StateFamily::Gemma4 && rules.exact && turing);
        nodes += std::max(launches.target - 2, 0) *
                 static_cast<double>(every ? rules.model.layers : rules.model.full_layers);
    }
    if (round.drafts != 0) {
        nodes += kAcceptKernels;
        if (round.steps != 0) {
            nodes += is_masked_draft_backend(rules.backend) ? k.block : k.step * round.steps;
        }
    }
    return static_cast<std::uint32_t>(std::ceil(nodes));
}

// The most kernels a masked drafter's block has, where the round's graph is cut behind it.
std::uint32_t cut_nodes(const GraphRules& rules, const CapturedRound& round) {
    if (!rules.companion || round.steps == 0 || !is_masked_draft_backend(rules.backend)) return 0;
    return static_cast<std::uint32_t>(round_kernels(rules.model).block);
}

} // namespace

GraphRules graph_rules(const SequencePlanImpl& plan) {
    GraphRules out{.model      = plan.persistent.model,
                   .capacity   = plan.capacity,
                   .backend    = plan.speculative_backend,
                   .kv_storage = plan.kv_storage,
                   .exact      = plan.features.activations == ActivationMode::Exact};
    if (plan.compute_capability != 0) {
        out.compute_capability = plan.compute_capability;
        out.multiprocessors    = plan.multiprocessor_count;
    } else {
        try {
            const DeviceClass& card = device_class();
            out.compute_capability  = card.compute_capability();
            out.multiprocessors     = card.sms;
        } catch (const std::exception&) {} // on a host without a card, for none in particular
    }
    // weight_walk_rule asks for the L2 too, which a plan for another card does not know.
    out.companion = out.compute_capability >= 89 && plan.weight_walk != WeightWalkMode::Off;
    return out;
}

CapturedRound captured_round(std::span<const LaunchWindowShape> windows, std::size_t w,
                             std::uint32_t batch, const std::vector<SureChains>& chains) {
    const LaunchWindowShape& window = windows[w];
    const SureChains* const sure    = sure_chains_of(chains, batch);
    return {.batch  = batch,
            .drafts = window.drafts,
            .chain  = window_chain(window),
            .steps  = window.alone ? 0U
                      : sure       ? sure->most
                                   : launch_window_depth(windows, w)};
}

std::vector<GraphExecutionProfile> graph_profiles(const GraphRules& rules,
                                                  const CapturedRound& round) {
    std::vector<GraphExecutionProfile> out =
        round.drafts == 0 ? plain_ranges(rules.capacity)
        : round.steps != 0 && is_masked_draft_backend(rules.backend)
            ? masked_draft_ranges(rules.backend, rules.capacity, round.chain)
            : chain_ranges(rules.capacity, round.drafts);
    std::vector<FrontierLaunches> classes;
    for (GraphExecutionProfile& profile : out) {
        const FrontierLaunches launches = frontier_launches(rules, round, profile.max);
        const auto known                = std::ranges::find(classes, launches);
        profile.topology_class = static_cast<std::uint32_t>(std::distance(classes.begin(), known));
        profile.nodes          = round_nodes(rules, round, launches);
        profile.drafts         = cut_nodes(rules, round);
        if (known == classes.end()) { classes.push_back(launches); }
    }
    return out;
}

std::size_t graph_classes(std::span<const GraphExecutionProfile> profiles) {
    std::uint32_t classes = 0;
    for (const GraphExecutionProfile& profile : profiles) {
        classes = std::max(classes, profile.topology_class + 1U);
    }
    return classes;
}

std::size_t graph_bytes(const GraphRules& rules, std::span<const GraphExecutionProfile> profiles) {
    std::vector<std::size_t> bytes(graph_classes(profiles));
    for (const GraphExecutionProfile& profile : profiles) {
        std::size_t& most = bytes[profile.topology_class];
        most              = std::max<std::size_t>(
            most, graph_device_bytes(profile.nodes - profile.drafts, rules.compute_capability) +
                      graph_device_bytes(profile.drafts, rules.compute_capability));
    }
    return std::accumulate(bytes.begin(), bytes.end(), std::size_t{0});
}

} // namespace ninferno::models::qwen3_5::detail
