#include "runtime/engine/plan_workspace.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "artifact/schema.h"
#include "core/device_class.h"
#include "core/per_device.h"
#include "core/weight_view.h"
#include "models/dense/model.h"
#include "models/dense/program_family.h"
#include "models/gemma4/config.h"
#include "models/gemma4/workspace.h"
#include "models/inkling2/model.h"
#include "models/inkling2/program_family.h"
#include "models/load_options.h"
#include "models/nemotron_h/model.h"
#include "models/nemotron_h/program_family.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/planning/described_start.h"
#include "models/qwen3_5/program/planning/sequence_bytes.h"
#include "models/qwen3_5/program/planning/sequence_plan.h"
#include "models/qwen3_5/program/planning/workspace_plan.h"
#include "ninferno/ops/gemma4_attention.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/speculative_round.h"
#include "ops/route_pins.h"
#include "runtime/engine/hf_text_frontend.h"
#include "runtime/engine/plan_dry_run.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninferno::runtime {
namespace {

// A maintainer's route override the plan does not model, from the options planned (a dry run
// constructs no Engine, so the process-wide pins are not these options'): the formula stands, and
// the answer names the override. nullptr: none. A --moe-path pin counts only for a model that
// routes experts (routes_experts): a dense model has no MoE layer for it to move (#892).
const char* route_override(const EngineOptions& options, bool routes_experts) {
    const MaintainerOptions& m = options.maintainer;
    if (routes_experts && m.moe_path != MoePath::Auto) {
        return "--moe-path is pinned: the plan sizes the automatic MoE path";
    }
    if (m.prefill_route != PrefillRoute::Auto || m.decode_route != DecodeRoute::Auto) {
        return "a route is pinned (--prefill-route, --decode-route): the plan sizes the release's "
               "selection";
    }
    if (m.route_policy != kReleaseRoutePolicy) {
        switch (m.route_policy) {
        case RoutePolicy::Legacy:
            return "--route-policy legacy: the plan sizes the release's selection";
        case RoutePolicy::Evidence:
            return "--route-policy evidence (deprecated): the plan sizes the release's selection";
        case RoutePolicy::Relative:
            return "--route-policy relative: the plan sizes the release's selection";
        case RoutePolicy::Shortlist:
            return "--route-policy shortlist: the plan sizes the release's selection";
        }
    }
    if (!m.route_table.empty() || !m.route_dir.empty()) {
        return "a route table is named (--route-table, --route-dir): the plan sizes the release's";
    }
    return nullptr;
}

namespace gemma4 = models::gemma4;
namespace detail = models::qwen3_5::detail;

// A weight described by its format and shape alone, in the layout the converter stores it in (an
// aligned address stands in, its bytes never read; ops/generic/route_query.cpp's description). Held
// whole: its view and weight point into its parent.
struct DescribedWeight {
    WeightParent parent;
    WeightView view;
    Weight weight;

    DescribedWeight(QType qtype, std::uint64_t n, std::uint64_t k) {
        parent.data = reinterpret_cast<const std::byte*>(std::uintptr_t{1} << 32);
        const std::uint64_t shape[2] = {n, k};
        parent.geometry = weight_geometry(qtype, default_weight_layout(qtype), shape);
        view.shape      = {n, k};
        view.parts      = {WeightRegion{&parent, 0, n * k}};
        weight          = native_weight(view, 0.0F);
    }
    DescribedWeight(const DescribedWeight&)            = delete;
    DescribedWeight& operator=(const DescribedWeight&) = delete;
};

// The policy a start's projection carries for a stored format (the converter's: BF16 and FP32
// keep A16, NVFP4 allows four-bit activations, every other quantized format eight).
ops::LinearPolicy policy_of(QType qtype) {
    if (qtype == QType::BF16 || qtype == QType::FP32) { return ops::LinearPolicy::A16Only; }
    if (qtype == QType::NVFP4) { return ops::LinearPolicy::AllowA4; }
    return ops::LinearPolicy::AllowA8;
}

// The assistant's own pass over `rows` rows beside the target's, as DrafterPass::workspace_bytes
// sizes it (gemma4::drafter_pass_bytes) from its config's width, feed-forward and head rows,
// every projection and the head in each format it is or may be stored in (the widest of them; a
// start prepares them A16: ActivationProfile::A16, gemma4/load_mtp.cpp); its backbone width,
// query heads and head geometry are the target's `c` (the load refuses another). `choices`: its
// steps report their best tokens (SpeculativeOptions::side_drafts). Plus the round's 1 KiB of ids.
// nullopt with why where the facts lack the assistant.
std::optional<std::uint64_t> gemma_drafter_pass(const gemma4::Config& c,
                                                const std::optional<PlanDrafterGeometry>& d,
                                                std::int32_t context, std::int32_t rows,
                                                bool choices, gemma4::CodedRows coded,
                                                std::string& why) {
    if (!d || d->hidden == 0 || d->intermediate == 0 || d->head_rows == 0) {
        why = "the assistant's dimensions are not in the facts";
        return std::nullopt;
    }
    if (d->projection_formats.empty() || d->head_formats.empty()) {
        why = "the assistant's formats are not in the facts";
        return std::nullopt;
    }
    const auto format = [&](const std::string& name) -> std::optional<QType> {
        try {
            return artifact::parse_format(name);
        } catch (const std::exception&) {
            why = "the assistant's format " + name + " is not one a start reads";
            return std::nullopt;
        }
    };
    gemma4::DrafterConfig dc;
    dc.hidden_size       = static_cast<std::int32_t>(d->hidden);
    dc.backbone_size     = c.hidden_size;
    dc.query_heads       = c.query_heads;
    dc.intermediate_size = static_cast<std::int32_t>(d->intermediate);
    dc.sliding           = c.sliding;
    dc.full              = c.full;
    const auto h = static_cast<std::int32_t>(d->hidden), b = c.hidden_size,
               ir = static_cast<std::int32_t>(d->intermediate);
    std::vector<gemma4::WorkspaceLinear> projections;
    for (const std::string& name : d->projection_formats) {
        const auto qtype = format(name);
        if (!qtype) { return std::nullopt; }
        const auto a16 = ops::LinearPolicy::A16Only;
        projections.push_back({*qtype, h, 2 * b, a16});
        projections.push_back({*qtype, b, h, a16});
        for (const auto* g : {&c.sliding, &c.full}) {
            const std::int32_t q_rows = c.query_heads * g->head_dim;
            projections.push_back({*qtype, q_rows, h, a16});
            projections.push_back({*qtype, h, q_rows, a16});
        }
        const DescribedWeight gate_up(*qtype, 2 * static_cast<std::uint64_t>(ir), d->hidden);
        projections.push_back({*qtype, 2 * ir, h, a16, ops::linear_geglu_supports(gate_up.weight)});
        projections.push_back({*qtype, h, ir, a16});
    }
    // The pass's logits rows are the head's in any format: each head format as a projection, the
    // first as the head.
    std::optional<gemma4::WorkspaceLinear> head;
    for (const std::string& name : d->head_formats) {
        const auto qtype = format(name);
        if (!qtype) { return std::nullopt; }
        const gemma4::WorkspaceLinear linear{*qtype, static_cast<std::int32_t>(d->head_rows), h,
                                             ops::LinearPolicy::A16Only};
        if (!head) { head = linear; }
        projections.push_back(linear);
    }
    return gemma4::drafter_pass_bytes(dc, projections, *head, context, std::max(rows, 1), choices,
                                      coded) +
           1024;
}

// A generic MoE layer's capacity over a call of up to `columns` tokens, as the start sizes it
// (models/gemma4/target.cu: ops::moe_workspace_bytes over the layer's banks and the load's config,
// gemma4/load_target.cpp): the router [E, H] in BF16, the stacked gate/up [E 2F, H] and down
// [E H, F] in the tensors' expert formats (every pair). nullopt where they are unknown. The start takes
// this Op for experts the fused NVFP4 kernel does not read; where it does, gemma4_moe's capacity
// (target_op_bytes) is the larger, so counting both bounds either.
std::optional<std::size_t> generic_moe_bytes(const PlanModelFacts& m, const models::gemma4::Config& c,
                                             std::int32_t columns, std::string& why) {
    // The banks' shapes from the linears' expert entries, their formats from the tensors
    // (expert_up_formats, expert_down_formats): every pair of them.
    const PlanLinear* gate_up = nullptr;
    const PlanLinear* down    = nullptr;
    for (const PlanLinear& l : m.linears) {
        if (l.expert) { (l.gated ? gate_up : down) = &l; }
    }
    if (gate_up == nullptr || down == nullptr || m.experts == 0 || m.experts_used == 0) {
        why = "the facts list no expert banks or counts";
        return std::nullopt;
    }
    if (m.expert_up_formats.empty() || m.expert_down_formats.empty()) {
        why = "the expert banks' formats are not in the facts";
        return std::nullopt;
    }
    const auto experts = static_cast<std::uint64_t>(m.experts);
    const auto hidden  = static_cast<std::uint64_t>(c.hidden_size);
    const auto router  = std::make_unique<DescribedWeight>(QType::BF16, experts, hidden);
    ops::MoeConfig config;
    config.top_k          = static_cast<std::int32_t>(m.experts_used);
    config.scoring        = ops::MoeScoring::Softmax;
    config.activation     = ops::MoeActivation::GeGluTanh;
    config.gate_up_layout = ops::MoeGateUpLayout::Concatenated;
    const auto inter   = static_cast<std::uint64_t>(down->k);
    std::size_t widest = 0;
    for (const std::string& up_format : m.expert_up_formats) {
        for (const std::string& down_format : m.expert_down_formats) {
            const auto up = std::make_unique<DescribedWeight>(artifact::parse_format(up_format),
                                                              experts * 2 * inter, hidden);
            const auto dn = std::make_unique<DescribedWeight>(artifact::parse_format(down_format),
                                                              experts * hidden, inter);
            ops::MoeWeights weights;
            weights.router  = router->weight;
            weights.gate_up = up->weight;
            weights.down    = dn->weight;
            // The banks' policy as a load sets it (models::loading::expert_policy): under A8 a
            // prefill quantizes its activations into the workspace (the grouped W4A8).
            weights.expert_policy =
                ops::moe_policy(policy_of(up->weight.qtype), policy_of(dn->weight.qtype));
            widest = std::max(widest, ops::moe_workspace_bytes(weights, config, 1, columns));
        }
    }
    return widest;
}

// gemma4::projection_op_bytes, from the planning scope's memo: a plan asks it at every rung.
std::size_t projection_op_bytes(const std::vector<models::gemma4::WorkspaceLinear>& linears,
                                std::int32_t columns);

// Gemma 4's arena (models/gemma4/program_family.cpp workspace_plan) from the facts: the text
// prefill, the ordinary round and, under MTP, its prefill and round; nullopt where the facts lack
// the geometry or a projection's format.
PlanWorkspaceAnswer gemma4_workspace(const PlanModelFacts& m, const PlanRung& rung,
                                     const EngineOptions& options, std::uint32_t concurrency,
                                     const detail::SequencePlanImpl* plan) {
    if (m.model_type != "gemma4_text") { return {}; }
    // A vision start sizes the arena for the encoder and its handoff too (workspace_plan): the
    // facts do not describe the tower, so the formula stands.
    if (options.enable_vision) { return {std::nullopt, "vision: the encoder's arena is not in the facts"}; }
    if (m.hidden == 0 || m.vocab == 0 || m.layers == 0 || m.query_heads == 0 || !m.ple_known ||
        m.full_layers == 0 || m.full_key_dim == 0 || m.full_kv_heads_total % m.full_layers != 0 ||
        (m.sliding_layers != 0 && (m.sliding_key_dim == 0 ||
                                   m.sliding_kv_heads_total % m.sliding_layers != 0)) ||
        m.linears.empty()) {
        return {std::nullopt, "the facts lack Gemma 4's geometry"};
    }
    // A start queries the per-layer input's projection and every layer's PLE gate and output too
    // (gemma4::Target::workspace_bytes); the facts do not carry their formats, so the formula stands.
    if (m.ple_width != 0) {
        return {std::nullopt, "the per-layer input projections' formats are not in the facts"};
    }
    gemma4::Config c;
    c.hidden_size       = static_cast<std::int32_t>(m.hidden);
    c.vocab_size        = static_cast<std::int32_t>(m.vocab);
    c.layers            = static_cast<std::int32_t>(m.layers);
    c.query_heads       = static_cast<std::int32_t>(m.query_heads);
    c.sliding_window    = static_cast<std::int32_t>(m.window);
    c.intermediate_size = static_cast<std::int32_t>(m.dense_ffn);
    c.experts           = static_cast<std::int32_t>(m.experts);
    c.ple_width         = static_cast<std::int32_t>(m.ple_width);
    c.full.head_dim     = static_cast<std::int32_t>(m.full_key_dim);
    c.full.kv_heads     = static_cast<std::int32_t>(m.full_kv_heads_total / m.full_layers);
    c.sliding           = c.full;
    if (m.sliding_layers != 0) {
        c.sliding.head_dim = static_cast<std::int32_t>(m.sliding_key_dim);
        c.sliding.kv_heads = static_cast<std::int32_t>(m.sliding_kv_heads_total / m.sliding_layers);
    }
    // The trunk's projections (an expert bank runs in the MoE kernel, sized apart).
    std::vector<gemma4::WorkspaceLinear> linears;
    for (const PlanLinear& l : m.linears) {
        if (l.expert) { continue; }
        if (l.format.empty()) { return {std::nullopt, "a projection's format is not in the facts"}; }
        QType qtype{};
        try {
            qtype = artifact::parse_format(l.format);
        } catch (const std::exception&) {
            return {std::nullopt, "a projection's format " + l.format + " is not one a start reads"};
        }
        // A gated feed-forward's fused GeGLU is queried too: a start does wherever its layout
        // takes it, so its capacity is the larger side.
        linears.push_back({qtype, static_cast<std::int32_t>(l.n), static_cast<std::int32_t>(l.k),
                           policy_of(qtype), l.role == LinearRole::FfnUp && l.gated});
    }
    // The head (or the token table it is tied to) in its own format: a quantized head's wide calls
    // take a plane of its rows (target_op_bytes queries its policy and A16, as the start does).
    if (m.head_format.empty()) { return {std::nullopt, "the output head's format is not in the facts"}; }
    QType head_qtype{};
    try {
        head_qtype = artifact::parse_format(m.head_format);
    } catch (const std::exception&) {
        return {std::nullopt, "the output head's format " + m.head_format + " is not one a start reads"};
    }
    const gemma4::WorkspaceLinear head{
        head_qtype,
        static_cast<std::int32_t>(m.head_rows != 0 ? m.head_rows : m.vocab), c.hidden_size,
        policy_of(head_qtype)};
    const auto chunk   = static_cast<std::int32_t>(std::min(rung.prefill_chunk, rung.max_context));
    const auto batch   = static_cast<std::int32_t>(concurrency);
    const auto context = static_cast<std::int32_t>(rung.max_context);
    // A MoE's generic layer at each pass's own columns, as the start sizes it
    // (gemma4::Target::workspace_bytes); unknown expert formats leave the formula to stand.
    if (c.experts > 0) {
        std::string why;
        if (!generic_moe_bytes(m, c, std::max<std::int32_t>(chunk, 1), why)) {
            return {std::nullopt, why};
        }
    }
    const gemma4::CodedRows coded = gemma4::coded_rows(options.kv_cache, options.sliding_kv_cache);
    const auto target = [&](std::int32_t columns, std::int32_t head_columns) -> std::uint64_t {
        std::string why;
        const std::size_t routed = c.experts > 0 ? generic_moe_bytes(m, c, columns, why).value_or(0) : 0;
        return gemma4::target_activation_bytes(c, columns, head_columns) +
               gemma4::target_op_bytes(c, {}, head, context, columns, head_columns,
                                                   std::max(routed, projection_op_bytes(linears, columns)),
                                                   static_cast<std::int32_t>(m.state.ring_call), coded) +
               gemma4::kTargetWorkspaceReserve;
    };
    const ops::ScopedInvariantRoutes routes(options.activations == ActivationMode::Exact);
    std::uint64_t text_prefill = 0;
    {
        const ops::ScopedPrefillRoutes prefill(true);
        text_prefill = target(chunk, 1) + ops::sampling_workspace_capacity_bytes(c.vocab_size, 1, 1);
    }
    const std::uint64_t ordinary =
        target(batch, batch) + ops::sampling_workspace_capacity_bytes(c.vocab_size, 1, batch);
    std::uint64_t general = std::max(text_prefill, ordinary);
    // The rung's launch windows as the start's planner lays them out (Gemma 4 plans without the
    // family's sequence plan: its windows from the same inputs, the copy window resolved by the
    // family's rule, as a start resolves it: an MTP start captures depth 15 for copy rounds).
    detail::SequencePlanImpl own;
    if (plan == nullptr && options.speculative.backend == SpeculativeBackend::Mtp) {
        const bool copy_rounds  = detail::family_copy_rounds(models::StateFamily::Gemma4);
        const bool side_drafts  = detail::family_side_drafts(models::StateFamily::Gemma4);
        EngineOptions planned   = options;
        planned.max_concurrency = concurrency;
        planned.max_context     = rung.max_context;
        planned.prefill_chunk   = rung.prefill_chunk;
        planned.speculative     = detail::resolve_windows(planned, copy_rounds, side_drafts);
        const detail::SequencePlanningInputs in =
            detail::sequence_planning_inputs(planned, copy_rounds, 0, false, side_drafts);
        own.max_concurrency         = in.max_concurrency;
        own.draft_window            = in.draft_window;
        own.copy_window             = in.copy_window;
        own.launch_windows          = in.launch_windows;
        own.launch_window_shapes    = in.launch_window_shapes;
        own.side_drafts             = in.side_drafts;
        own.launch_window_batches   = in.launch_window_batches;
        own.speculative_batch_limit = in.speculative_batch_limit;
        own.speculative_backend     = in.speculative_backend;
        plan                        = &own;
    }
    std::string sized   = "no speculative round";
    std::int32_t tokens = 1; // of a row in a round
    if (plan != nullptr && plan->speculative_backend == SpeculativeBackend::Mtp &&
        plan->draft_window != 0) {
        const auto width = static_cast<std::int32_t>(detail::widest_window(*plan)) + 1;
        tokens           = width;
        sized            = "the MTP round at window " + std::to_string(plan->draft_window) + ", " +
                std::to_string(detail::speculative_round_batches(*plan)) + " row(s)" +
                (plan == &own ? " (the start's launch windows)" : "");
        const auto rows    = static_cast<std::int32_t>(detail::speculative_round_batches(*plan));
        const auto columns = static_cast<std::int32_t>(detail::speculative_round_columns(*plan));
        // The prefill drafts one row; a round drafts its rows (program_family.cpp mtp_prefill,
        // mtp_round).
        std::string why;
        const auto one = gemma_drafter_pass(c, m.drafter_geometry, context, 1, false, coded, why);
        const auto round =
            gemma_drafter_pass(c, m.drafter_geometry, context, rows, plan->side_drafts, coded, why);
        if (!one || !round) { return {std::nullopt, why}; }
        general = std::max(general, text_prefill + *one);
        if (columns > 0) {
            general = std::max(general,
                               target(columns, columns) +
                                   ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                                       c.vocab_size, 1, width - 1, 1, rows) +
                                   *round);
        }
    }
    PlanWorkspaceAnswer answer{general, sized};
    answer.signals = gemma4::target_signal_bytes(c, context, tokens, batch);
    return answer;
}

// A Qwen 3.5 artifact's start described once for a directory and the load options (a plan asks
// at every rung of every ladder; the forms of a 35B-A3B bind some 30,000 matrices): its forms, or
// why they cannot be prepared without the payload.
// Keyed by everything the forms read beside the directory: the load options, the tokenizer's
// public ids and the process's --moe-path pin (Prepare's MoE choice, ops::moe_takes_fused).
struct DescribedEntry {
    std::weak_ptr<const artifact::Directory> directory; // expired: the key's address may be reused
    const artifact::Directory* key = nullptr;
    models::LoadOptions options;
    std::uint32_t public_tokens = 0;
    MoePath moe                 = MoePath::Auto;
    std::shared_ptr<const detail::DescribedStart> start;
    std::string why;
};

std::shared_ptr<const detail::DescribedStart>
described_start(const std::shared_ptr<const artifact::Directory>& directory,
                const models::LoadOptions& options, std::uint32_t public_tokens, std::string& why) {
    static std::mutex mutex;
    static std::vector<DescribedEntry> cache;
    const std::lock_guard lock(mutex);
    const MoePath moe = ops::route_pins().moe;
    std::erase_if(cache, [](const DescribedEntry& e) { return e.directory.expired(); });
    for (const DescribedEntry& e : cache) {
        if (e.key == directory.get() && e.options == options && e.public_tokens == public_tokens &&
            e.moe == moe) {
            why = e.why;
            return e.start;
        }
    }
    DescribedEntry entry{directory, directory.get(), options, public_tokens, moe, nullptr, {}};
    try {
        entry.start = detail::describe_start(*directory, options, public_tokens);
    } catch (const std::exception& error) {
        entry.why =
            std::string("the start's forms need what the directory does not hold: ") + error.what();
    }
    if (cache.size() >= 4) { cache.erase(cache.begin()); }
    cache.push_back(entry);
    why = entry.why;
    return entry.start;
}

// A planning scope's memo of the described starts' arenas (ScopedPlanWorkspaceMemo, #1505): by
// the start, the members of the sequence plan its planner reads (detail::WorkspacePlanKey) and what
// the Op capacity queries read beside them that may differ inside a scope: this thread's device
// class (its content, device_class_key, and its ordinal), whether it is a substitute other than the
// current device's own class (a tuned route or a loaded table is not a foreign class's:
// substituted_foreign_class) and the route profile (--activations exact). The arenas of a plan not
// laid out yet take the capacity queries' answers of the same start under the same context
// (detail::CapacityMemo). The memo holds every start it keys by, so no other start takes one's
// address, and its forms stay as they are, while the scope lasts.
struct ArenaContext {
    const detail::DescribedStart* start = nullptr;
    std::string state; // sizing_state

    bool operator==(const ArenaContext&) const = default;
};

// What the Op capacity queries read of this thread (PlanSizingState): the device class by its
// content and its ordinal, the current CUDA device under a substitute of its own class (such a one
// reads that device's tuned routes and tables, route_table.cpp here()), and the route profile the
// call runs under (the planner sets its own inside; these are the caller's). nullopt, not to be
// kept: a process route pin (a pinned family notes the calls it takes in the ledger a start's
// coverage check reads) and no device class (the queries then throw as they would).
std::optional<std::string> sizing_state() {
    if (ops::route_pins().any()) { return std::nullopt; }
    try {
        const DeviceClass& board       = device_class();
        const std::string* substituted = substituted_device_class_key();
        const bool foreign             = substituted_foreign_class();
        std::string out = substituted != nullptr ? *substituted : device_class_key(board);
        for (const int v :
             {board.device,
              substituted != nullptr && !foreign ? current_device_ordinal_or_none() : -1,
              int{foreign}, int{ops::invariant_routes_active()}, int{ops::prefill_routes_active()},
              int{ops::round_lanes()}}) {
            out += ',';
            out += std::to_string(v);
        }
        return out;
    } catch (const std::exception&) { return std::nullopt; }
}

struct ArenaKey {
    ArenaContext context;
    detail::WorkspacePlanKey plan;

    bool operator==(const ArenaKey&) const = default;
};

struct ArenaMemo {
    std::vector<std::shared_ptr<const detail::DescribedStart>> starts;
    std::unordered_multimap<std::size_t, std::pair<ArenaKey, detail::WorkspacePlan>> arenas;
    std::vector<std::pair<ArenaContext, std::unique_ptr<detail::CapacityMemo>>> capacities;

    // Gemma 4's projections by the call's columns, under a sizing_state.
    struct Projections {
        std::string state;
        std::vector<models::gemma4::WorkspaceLinear> linears;
        std::map<std::int32_t, std::size_t> bytes;
    };

    std::vector<Projections> projections;
};

std::size_t projection_op_bytes(const std::vector<models::gemma4::WorkspaceLinear>& linears,
                                std::int32_t columns) {
    const auto anew = [&] { return models::gemma4::projection_op_bytes(linears, columns); };
    std::shared_ptr<void>* slot = plan_workspace_memo();
    std::optional<std::string> state;
    if (slot != nullptr) { state = sizing_state(); }
    if (!state) { return anew(); }
    if (!*slot) { *slot = std::make_shared<ArenaMemo>(); }
    auto& kept = static_cast<ArenaMemo*>(slot->get())->projections;
    auto of    = std::find_if(kept.begin(), kept.end(), [&](const ArenaMemo::Projections& p) {
        return p.state == *state && p.linears == linears;
    });
    if (of == kept.end()) { of = kept.insert(of, {std::move(*state), linears, {}}); }
    const auto [bytes, first] = of->bytes.try_emplace(columns, 0);
    if (first) { bytes->second = anew(); }
    if (!first && plan_memo_checked() && bytes->second != anew()) {
        std::fprintf(stderr,
                     "FATAL: the plan's workspace memo (projections) answered %zu bytes where the "
                     "queries give %zu (%d columns): an input they read is not in its key\n",
                     bytes->second, anew(), columns);
        std::abort();
    }
    return bytes->second;
}

std::size_t hash_of(const ArenaKey& k) {
    std::size_t h = std::hash<const void*>{}(k.context.start);
    for (const std::size_t v :
         {std::size_t{k.plan.capacity}, std::size_t{k.plan.prefill_chunk},
          std::size_t{k.plan.max_concurrency}, std::size_t{k.plan.draft_window},
          static_cast<std::size_t>(k.plan.kv_storage), std::hash<std::string>{}(k.context.state)}) {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

// Every arena, the Vision region and the prefill regions alike.
bool same_arenas(const detail::WorkspacePlan& a, const detail::WorkspacePlan& b) {
    const auto same_region = [](const WorkspaceRegion& x, const WorkspaceRegion& y) {
        return x.op == y.op && x.offset == y.offset && x.bytes == y.bytes && x.scratch == y.scratch;
    };
    const auto same_vision = [](const detail::VisionWorkspacePlan& x,
                                const detail::VisionWorkspacePlan& y) {
        return x.output_hidden == y.output_hidden && x.max_merged_tokens == y.max_merged_tokens &&
               x.general_capacity_bytes == y.general_capacity_bytes &&
               x.encode_peak_bytes == y.encode_peak_bytes &&
               x.handoff_offset_bytes == y.handoff_offset_bytes &&
               x.handoff_capacity_bytes == y.handoff_capacity_bytes &&
               x.capacity_bytes == y.capacity_bytes;
    };
    return a.text_prefill == b.text_prefill && a.ordinary_round == b.ordinary_round &&
           a.mtp_prefill == b.mtp_prefill && a.mtp_round == b.mtp_round &&
           a.dflash_context == b.dflash_context && a.dflash_round == b.dflash_round &&
           a.dflash_round_append == b.dflash_round_append && a.causal_score == b.causal_score &&
           a.general_capacity == b.general_capacity && a.capacity == b.capacity &&
           a.vision.has_value() == b.vision.has_value() &&
           (!a.vision || same_vision(*a.vision, *b.vision)) &&
           std::equal(a.text_prefill_regions.begin(), a.text_prefill_regions.end(),
                      b.text_prefill_regions.begin(), b.text_prefill_regions.end(), same_region);
}

// `start`'s arenas for `plan` (DescribedStart::workspace_plan), from this thread's planning memo
// where a scope is open. Laid out afresh outside one and where sizing_state says so. The memo
// holds `start` from its first ask on,
// before any answer is keyed by its address: a layout that throws leaves no answer keyed by a
// start the scope could free (described_start keeps only a few).
detail::WorkspacePlan start_arenas(const std::shared_ptr<const detail::DescribedStart>& start,
                                   const detail::SequencePlanImpl& plan) {
    std::shared_ptr<void>* slot = plan_workspace_memo();
    std::optional<std::string> state;
    if (slot != nullptr) { state = sizing_state(); }
    if (!state) { return start->workspace_plan(plan); }
    ArenaKey key{.context = {.start = start.get(), .state = std::move(*state)},
                 .plan    = detail::workspace_plan_key(plan)};
    if (!*slot) { *slot = std::make_shared<ArenaMemo>(); }
    ArenaMemo& memo = *static_cast<ArenaMemo*>(slot->get());
    if (std::find(memo.starts.begin(), memo.starts.end(), start) == memo.starts.end()) {
        memo.starts.push_back(start);
    }
    const auto differs = [&](const detail::WorkspacePlan& answer, const char* what) {
        const detail::WorkspacePlan fresh = start->workspace_plan(plan);
        if (same_arenas(fresh, answer)) { return; }
        std::fprintf(stderr,
                     "FATAL: the plan's workspace memo (%s) answered %zu bytes where the start's "
                     "planner lays out %zu (capacity %u, chunk %u, concurrency %u): an input it "
                     "reads is not in its key\n",
                     what, answer.capacity, fresh.capacity, plan.capacity, plan.prefill_chunk,
                     plan.max_concurrency);
        std::abort();
    };
    const std::size_t hash   = hash_of(key);
    const auto [first, last] = memo.arenas.equal_range(hash);
    for (auto it = first; it != last; ++it) {
        if (it->second.first != key) { continue; }
        if (plan_memo_checked()) { differs(it->second.second, "arenas"); }
        return it->second.second;
    }
    // Not laid out yet: the planner, under the capacity queries' memo of this start and context.
    auto capacities = std::find_if(memo.capacities.begin(), memo.capacities.end(),
                                   [&](const auto& c) { return c.first == key.context; });
    if (capacities == memo.capacities.end()) {
        memo.capacities.emplace_back(key.context, std::make_unique<detail::CapacityMemo>());
        capacities = std::prev(memo.capacities.end());
    }
    detail::WorkspacePlan arenas;
    {
        const detail::ScopedCapacityMemo remembered(*capacities->second);
        arenas = start->workspace_plan(plan);
    }
    if (plan_memo_checked()) { differs(arenas, "capacity queries"); }
    memo.arenas.emplace(hash, std::make_pair(std::move(key), arenas));
    return arenas;
}

// Qwen 3.5's arena (models/qwen3_5/program/planning/startup.cpp qwen3_5_workspace_plan) by the
// start's own three steps over the artifact's directory (described_start.h): the weights bound as
// plan_load binds them, the forms prepare_parameters gives them, the planner the start runs over
// them, for the rung's sequence plan and the tokenizer's public ids (the sampler's and the accept
// step's domain, and the bound an indexed proposal head is checked against: a start reads them
// from its resources, which may name fewer ids than the embedding has rows). Equal to the start's
// for the same device class (the capacity queries read device_class(): a --plan-device what-if
// sizes the routes of the board this thread runs under, ScopedDeviceClass).
// Declines, and the formula stands, where the facts are not an artifact's (a config.json, a GGUF
// header, a hub listing: which form the converter gives each matrix, its packing and its formats,
// is not in them), where the tokenizer was not read (a directory without its file), on the
// approximate path (no sequence plan is laid out), under a --moe-path pin (the plan sizes the
// automatic path; a pinned start may take the other MoE), where the start would refuse the
// weights or a binding needs the payload (a Use's activation divisor: NVFP4 A4 routes), and
// where no device class is known.
PlanWorkspaceAnswer qwen3_5_start_workspace(const PlanModelFacts& m, const EngineOptions& options,
                                            const detail::SequencePlanImpl* plan) {
    if (!m.artifact_directory) {
        return {std::nullopt,
                "the start's forms are a converted artifact's bindings, not in these facts"};
    }
    if (m.tokenizer_tokens == 0) {
        return {std::nullopt, "the tokenizer's public tokens were not read (the artifact's "
                              "resources)"};
    }
    if (plan == nullptr) { return {std::nullopt, "no sequence plan laid out for the rung"}; }
    // W2 keeps its decline on every Qwen 3.5 start: the pin reaches its Prepare.
    if (const char* pinned = route_override(options, true)) { return {std::nullopt, pinned}; }
    std::string why;
    const auto start = described_start(m.artifact_directory, models::load_options(options),
                                       m.tokenizer_tokens, why);
    if (!start) { return {std::nullopt, why}; }
    // The start plans with its device's multiprocessors (make_sequence_planner_impl); the dry
    // run's plan carries none.
    detail::SequencePlanImpl planned = *plan;
    if (planned.multiprocessor_count <= 0) {
        try {
            planned.multiprocessor_count = device_class().sms;
        } catch (const std::exception&) {}
        if (planned.multiprocessor_count <= 0) {
            return {std::nullopt, "no device class to size the attention splits for"};
        }
    }
    // --activations exact: the invariant route profile, as Qwen35Execution::workspace_plan sizes.
    const ops::ScopedInvariantRoutes routes(options.activations == ActivationMode::Exact);
    detail::WorkspacePlan arenas = start_arenas(start, planned);
    return {arenas.capacity, "the start's planner over the artifact's bindings",
            std::move(arenas.text_prefill_regions)};
}

// Qwen4's text geometry from the facts (a GGUF header's, a text config's): what its
// context-dependent workspace terms read (detail::qwen4_context_workspace): the residual
// width and the hyper-connection streams, the attention layers' count, heads and head width, the
// PLE gather, the MTP block. nullopt with why where the facts lack it.
std::optional<models::qwen3_5::TextConfig> qwen4_text_of(const PlanModelFacts& m,
                                                         std::string& why) {
    const auto& q = m.qwen4;
    if (!q || q->hc_streams < 2 || m.hidden == 0 || m.full_layers == 0 || m.query_heads == 0 ||
        m.full_key_dim == 0 || m.full_kv_heads_total % m.full_layers != 0) {
        why = "the facts lack Qwen4's hyper-connection or attention geometry";
        return std::nullopt;
    }
    models::qwen3_5::TextConfig c;
    c.architecture            = models::Architecture::Qwen4Moe;
    c.hidden_size             = m.hidden;
    c.vocab_size              = m.vocab;
    c.num_hidden_layers       = m.layers;
    c.full_attention_layers   = m.full_layers;
    c.linear_attention_layers = m.layers > m.full_layers ? m.layers - m.full_layers : 0;
    c.attention               = models::qwen3_5::AttentionConfig{
        m.query_heads, m.full_kv_heads_total / m.full_layers, m.full_key_dim};
    models::qwen3_5::Qwen4TextConfig q4;
    q4.hc.count               = q->hc_streams;
    q4.hc.low_rank            = q->hc_low_rank;
    q4.indexer.heads          = q->indexer_heads;
    q4.indexer.head_dim       = q->indexer_key;
    q4.indexer.top_k          = q->indexer_top_k;
    q4.indexer.compress_ratio = q->compress_ratio;
    q4.mtp_layers             = q->mtp_layers;
    if (q->ple_ngram != 0) {
        if (q->ple_heads_per_ngram == 0 || q->ple_dim == 0) {
            why = "the facts lack Qwen4's PLE heads or row width";
            return std::nullopt;
        }
        models::qwen3_5::PleConfig ple;
        ple.ngram_size      = q->ple_ngram;
        ple.heads_per_ngram = q->ple_heads_per_ngram;
        ple.dim             = q->ple_dim;
        ple.conv_kernel     = q->ple_conv_kernel;
        q4.ple              = ple;
    }
    c.qwen4 = std::move(q4);
    return c;
}

// Qwen 3.5's and Qwen4's arena (qwen3_5_start_workspace). Qwen4 runs in the Qwen 3.5 family's
// Program: its start's planner sizes its hyper-connection roots, per-layer embeddings, indexer keys
// and the QSA selection, which grows with the context (#1386). Where the start's planner does not
// answer (no artifact binds the model: a GGUF header, a hub listing, another quantization's row),
// Qwen4's context-dependent terms are added to the formula (PlanWorkspaceAnswer::added), sized by
// the start's own functions over the facts' geometry at the rung's sequence plan and this board's
// multiprocessors; the formula stands for the weights' route scratch.
PlanWorkspaceAnswer qwen3_5_workspace(const PlanModelFacts& m, const EngineOptions& options,
                                      const detail::SequencePlanImpl* plan) {
    if (m.model_type != "qwen3_5_text" && m.model_type != "qwen3_5_moe_text" &&
        m.model_type != "qwen4_moe_text") {
        return {};
    }
    PlanWorkspaceAnswer answer = qwen3_5_start_workspace(m, options, plan);
    if (answer.bytes || m.model_type != "qwen4_moe_text") { return answer; }
    const auto unsized = [&](const std::string& why) {
        answer.why += "; Qwen4's context-dependent terms not sized: " + why;
        return answer;
    };
    if (plan == nullptr) { return unsized("no sequence plan laid out for the rung"); }
    std::string why;
    const auto config = qwen4_text_of(m, why);
    if (!config) { return unsized(why); }
    detail::SequencePlanImpl planned = *plan;
    if (planned.multiprocessor_count <= 0) {
        try {
            planned.multiprocessor_count = device_class().sms;
        } catch (const std::exception&) {}
        if (planned.multiprocessor_count <= 0) {
            return unsized("no device class to size the attention splits for");
        }
    }
    const ops::ScopedInvariantRoutes routes(options.activations == ActivationMode::Exact);
    const auto terms = detail::qwen4_context_workspace(*config, planned);
    answer.added     = terms.with_layers;
    answer.at_least  = terms.mtp_prefill;
    answer.why += "; Qwen4's context-dependent terms (QSA selection and attention, roots, PLE, the "
                  "MTP call) added by the start's own functions";
    return answer;
}

// A dense decoder's, NemotronH's or Inkling 2's model described once for a directory and its
// activation profile (Inkling 2's load has one; it passes 0) (Model::describe: the parameters load
// binds and prepares, without the payload), or why it cannot be. `Family` the family's Model; a
// plan asks at every rung of every ladder.
template <class Family, class Profile>
std::shared_ptr<const Family>
described_model(const std::shared_ptr<const artifact::Directory>& directory, Profile profile,
                std::string& why) {
    struct Entry {
        std::weak_ptr<const artifact::Directory> directory; // expired: the key may be reused
        const artifact::Directory* key = nullptr;
        Profile profile{};
        std::shared_ptr<const Family> model;
        std::string why;
    };

    static std::mutex mutex;
    static std::vector<Entry> cache;
    const std::lock_guard lock(mutex);
    std::erase_if(cache, [](const Entry& e) { return e.directory.expired(); });
    for (const Entry& e : cache) {
        if (e.key == directory.get() && e.profile == profile) {
            why = e.why;
            return e.model;
        }
    }
    Entry entry{directory, directory.get(), profile, nullptr, {}};
    try {
        if constexpr (std::is_same_v<Family, models::inkling2::Model>) {
            entry.model = Family::describe(*directory); // one profile: its load has none
        } else {
            entry.model = Family::describe(*directory, profile);
        }
    } catch (const std::exception& error) {
        entry.why = std::string("the start's weights need what the directory does not hold: ") +
                    error.what();
    }
    if (cache.size() >= 4) { cache.erase(cache.begin()); }
    cache.push_back(entry);
    why = entry.why;
    return entry.model;
}

// A dense decoder's (dense_decoder, moe_decoder) or NemotronH's arena by the start's own planner
// (models/dense/program_family.h, models/nemotron_h/program_family.h: target_workspace_plan, which
// the start's execution sizes its arena with) over the model the artifact's directory describes,
// prepared with the profile the start loads it with (A16 under --activations exact), for the
// rung's sequence plan and the tokenizer's public ids. Equal to the start's for the same device
// class (the capacity queries read device_class()).
// Declines, and the formula stands, where the facts are not an artifact's, the tokenizer was not
// read, no sequence plan is laid out, under a --moe-path pin on a model that routes experts, under
// speculation with a drafter of its own (the DFlash drafter, Nemotron 3.5's MTP sidecar: not in
// these facts; NemoChonk's MTP head is the artifact's own and sized here), under an option the
// start refuses for these families (refuse_qwen_only_options; expert offload on the dense
// decoder), where the tokenizer names more ids than the embedding has rows (the
// start refuses), where load would refuse the weights or a binding needs the payload, and where no
// device class is known.
PlanWorkspaceAnswer decoder_workspace(const PlanModelFacts& m, const EngineOptions& options,
                                      const detail::SequencePlanImpl* plan) {
    if (!hf_decoder_family(m.model_type)) { return {}; }
    const bool dense = m.model_type != "nemotron_h" && m.model_type != "nemochonk";
    if (!m.artifact_directory) {
        return {std::nullopt,
                "the start's weights are a converted artifact's bindings, not in these facts"};
    }
    if (m.tokenizer_tokens == 0) {
        return {std::nullopt, "the tokenizer's public tokens were not read (the artifact's "
                              "resources)"};
    }
    if (plan == nullptr) { return {std::nullopt, "no sequence plan laid out for the rung"}; }
    // The start's own refusals of the Qwen-only options (--rope-yarn-factor, --activations int8,
    // --state-dtype bf16|f16), with its words (#892), first, as the start refuses them before
    // anything else.
    try {
        refuse_qwen_only_options(options, dense ? "the dense decoder" : "Nemotron-H");
        // NemotronH binds its routed experts in mapped host memory under expert offload
        // (nemotron_h_family.cpp); the dense decoder refuses it.
        if (dense) { refuse_expert_offload(options, "the dense decoder"); }
    } catch (const std::invalid_argument& error) {
        return {std::nullopt, std::string("the start refuses it: ") + error.what()};
    }
    // A dense_decoder without routed experts (Llama, Qwen3-8B) has no MoE layer a pin could move.
    const bool routes_experts = m.model_type != "dense_decoder" || m.experts > 1;
    if (const char* pinned = route_override(options, routes_experts)) {
        return {std::nullopt, pinned};
    }
    // Speculation sizes here only with the MTP head the artifact carries (NemoChonk's, below);
    // another drafter is an artifact of its own, not in these facts.
    const bool own_mtp = !dense && options.speculative.backend == SpeculativeBackend::Mtp &&
                         options.speculative.drafter.empty();
    if (options.speculative.backend != SpeculativeBackend::None && !own_mtp) {
        return {std::nullopt, "speculation: the drafter is an artifact of its own, not in these "
                              "facts"};
    }
    try {
        if (device_class().sms <= 0) { throw std::runtime_error("no multiprocessors"); }
    } catch (const std::exception&) {
        return {std::nullopt, "no device class to size the routes for"};
    }
    const bool exact  = options.activations == ActivationMode::Exact;
    const auto tokens = static_cast<std::int32_t>(m.tokenizer_tokens);
    std::string why;
    detail::WorkspacePlan arenas;
    const auto size = [&](const auto& model) -> bool {
        if (!model) { return false; }
        if (tokens > model->config().vocab_size) {
            why = "the tokenizer names more ids than the embedding has rows (the start refuses)";
            return false;
        }
        // --activations exact: the invariant route profile, as the start's execution sizes.
        const ops::ScopedInvariantRoutes routes(exact);
        if constexpr (std::is_same_v<std::decay_t<decltype(*model)>, models::dense::Model>) {
            // The start's Program keeps the context in full-attention layers and refuses a model
            // without one (models/dense/program_family.cpp), in its words (#892 item 2).
            const auto& specs = model->config().layer_specs;
            if (std::none_of(specs.begin(), specs.end(),
                             [](const auto& spec) { return spec.window == 0; })) {
                why = "the start refuses it: the dense decoder Program keeps its context in "
                      "full-attention layers; this model has none";
                return false;
            }
            arenas = models::dense::target_workspace_plan(*model, tokens, *plan);
        } else if (own_mtp) {
            if (model->embedded_mtp() == nullptr) {
                why = "speculation: the drafter is an artifact of its own, not in these facts";
                return false;
            }
            arenas =
                models::nemotron_h::workspace_plan(*model, model->embedded_mtp(), tokens, *plan);
        } else {
            arenas = models::nemotron_h::target_workspace_plan(*model, tokens, *plan);
        }
        return true;
    };
    const bool sized = dense ? size(described_model<models::dense::Model>(
                                   m.artifact_directory,
                                   exact ? models::dense::ActivationProfile::A16
                                         : models::dense::ActivationProfile::Artifact,
                                   why))
                             : size(described_model<models::nemotron_h::Model>(
                                   m.artifact_directory,
                                   exact ? models::nemotron_h::ActivationProfile::A16
                                         : models::nemotron_h::ActivationProfile::Artifact,
                                   why));
    if (!sized) { return {std::nullopt, why}; }
    return {arenas.capacity, "the start's planner over the artifact's bindings"};
}

// Inkling 2's arena by the start's own planner (models/inkling2/program_family.h:
// target_workspace_plan, which Inkling2Execution sizes its arena with) over the model the
// artifact's directory describes, for the rung's sequence plan and the tokenizer's public ids,
// under the start's route profile (the invariant routes under --activations exact). Equal to the
// start's for the same device class.
// Declines, and the formula stands, where the facts are not an artifact's, the tokenizer was not
// read, no sequence plan is laid out, under an option the start refuses (refuse_qwen_only_options,
// as load_inkling2 calls it first; speculation; Vision), under a --moe-path pin (its experts are
// routed), where the tokenizer names more ids than the model's vocabulary (config.vocab_size, the
// embedding rows the start's frontend checks against), where load would refuse the weights or a
// binding needs the payload, and where no device class is known. (The start's BF16 MMA requirement
// holds on every supported board: Turing's build composes it from f16 MMAs, Volta's emulates it in
// FP32 FMAs; DeviceFeatures.)
PlanWorkspaceAnswer inkling2_workspace(const PlanModelFacts& m, const EngineOptions& options,
                                       const detail::SequencePlanImpl* plan) {
    if (m.model_type != "inkling2_text") { return {}; }
    if (!m.artifact_directory) {
        return {std::nullopt,
                "the start's weights are a converted artifact's bindings, not in these facts"};
    }
    if (m.tokenizer_tokens == 0) {
        return {std::nullopt, "the tokenizer's public tokens were not read (the artifact's "
                              "resources)"};
    }
    if (plan == nullptr) { return {std::nullopt, "no sequence plan laid out for the rung"}; }
    try {
        refuse_qwen_only_options(options, "Inkling 2");
        refuse_expert_offload(options, "Inkling 2");
    } catch (const std::invalid_argument& error) {
        return {std::nullopt, std::string("the start refuses it: ") + error.what()};
    }
    if (const char* pinned = route_override(options, true)) { return {std::nullopt, pinned}; }
    if (options.speculative.backend != SpeculativeBackend::None) {
        return {std::nullopt, "the start refuses it: Inkling 2 runs no speculative backend"};
    }
    if (options.enable_vision) {
        return {std::nullopt, "the start refuses it: Inkling 2 artifacts carry no Vision encoder"};
    }
    try {
        if (device_class().sms <= 0) { throw std::runtime_error("no multiprocessors"); }
    } catch (const std::exception&) {
        return {std::nullopt, "no device class to size the routes for"};
    }
    std::string why;
    const auto model = described_model<models::inkling2::Model>(m.artifact_directory, 0, why);
    if (!model) { return {std::nullopt, why}; }
    const auto tokens = static_cast<std::int32_t>(m.tokenizer_tokens);
    if (tokens > model->config().vocab_size) {
        return {std::nullopt, "the tokenizer names more ids than the model's vocabulary (the start "
                              "refuses)"};
    }
    const ops::ScopedInvariantRoutes routes(options.activations == ActivationMode::Exact);
    const detail::WorkspacePlan arenas =
        models::inkling2::target_workspace_plan(*model, tokens, *plan);
    return {arenas.capacity, "the start's planner over the artifact's bindings"};
}

PlanWorkspaceAnswer family_workspace(const PlanModelFacts& model, const PlanRung& rung,
                                     const EngineOptions& options, std::uint32_t concurrency,
                                     const detail::SequencePlanImpl* plan) {
    try {
        if (model.model_type == "gemma4_text") {
            return gemma4_workspace(model, rung, options, concurrency, plan);
        }
        if (hf_decoder_family(model.model_type)) { return decoder_workspace(model, options, plan); }
        if (model.model_type == "inkling2_text") {
            return inkling2_workspace(model, options, plan);
        }
        return qwen3_5_workspace(model, options, plan);
    } catch (const std::exception& error) {
        // A geometry an Op's query refuses: the formula stands, as for a family without one, and
        // the plan says why.
        return {std::nullopt,
                std::string("an Op's capacity query refused the facts: ") + error.what()};
    }
}

} // namespace

namespace {

// The family of an artifact's text component; nullopt without one.
std::optional<std::string> text_family(const artifact::Reader& reader) {
    const auto& directory = reader.directory();
    const auto text       = directory.components.find("text");
    if (text == directory.components.end()) { return std::nullopt; }
    return text->second.config.value("model_type", std::string());
}

// The families beside Gemma 4 whose start reads its tokenizer through the HF text frontend
// (hf_text_frontend.h): the dense decoder's, NemotronH's and Inkling 2's.
bool hf_tokenizer_family(std::string_view type) {
    return hf_decoder_family(type) || type == "inkling2_text";
}

} // namespace

void build_start_tokenizer(const std::filesystem::path& artifact) {
    const artifact::Reader reader(artifact);
    const std::optional<std::string> type = text_family(reader);
    if (!type) { return; }
    if (hf_tokenizer_family(*type) || *type == "gemma4_text") {
        build_hf_tokenizer(reader);
    } else {
        models::qwen3_5::build_tokenizer(reader);
    }
}

void register_plan_workspace_queries() {
    set_plan_workspace_query(
        [](const PlanModelFacts& model, const PlanRung& rung, const EngineOptions& options,
           std::uint32_t concurrency, const detail::SequencePlanImpl* plan) -> PlanWorkspaceAnswer {
            PlanWorkspaceAnswer answer = family_workspace(model, rung, options, concurrency, plan);
            answer.signals             = std::max(answer.signals, ops::linear_signal_bytes());
            return answer;
        },
        sizing_state);
    // An artifact's public tokens, from its tokenizer resources, as its family's start reads them:
    // Qwen 3.5's (load.h; what its start samples over and checks an indexed proposal head
    // against), and the HF text frontend's of the dense decoder and NemotronH (hf_text_frontend.h).
    set_plan_tokenizer_query([](const artifact::Reader& reader) -> std::optional<std::uint32_t> {
        try {
            const std::optional<std::string> type = text_family(reader);
            if (!type) { return std::nullopt; }
            return hf_tokenizer_family(*type) ? hf_public_token_count(reader)
                                              : models::qwen3_5::public_token_count(reader);
        } catch (const std::exception&) { return std::nullopt; }
    });
}

} // namespace ninferno::runtime
