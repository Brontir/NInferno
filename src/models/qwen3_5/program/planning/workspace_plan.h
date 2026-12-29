#pragma once

// The Qwen 3.5 start's workspace (WorkspacePlan) from what its bytes depend on, without the Model:
// the text geometry, the public token count and the prepared form of every projection the planner
// sizes. Each projection's bytes follow from its format, rows, inputs and policy and from the form
// its load gave it (one parent, a pair, a segmented bank; a dense FFN's split gate/up; the MTP
// layer's packed parent or rows; a fused or generic MoE), never from its address or its bytes.
// A start passes the forms it bound (qwen3_5_workspace_plan, over workspace_inputs below); a plan
// without the weights may pass the same forms prepared over described weights (#615), and the two
// size the same arena. This header and the planner's own source include no loader and no device
// context.

#include "models/qwen3_5/config.h"
#include "models/qwen3_5/execution/parameter_types.h"
#include "models/qwen3_5/program/planning/sequence_plan.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

// What the workspace planner reads; it borrows every part. The pointers a plan's features need
// must be set (build_workspace_plan refuses a plan that reads one left null):
// - `mtp` under plan.features.mtp(), and `qwen4_mtp` for Qwen4;
// - `draft_config` and `draft` under plan.features.masked_draft();
// - `proposal` under either of them with ProposalHead::Optimized.
// The planner reads no Tensor of these forms (norms, biases, token ids): only the projections'
// Weight (qtype, n, k, layout) and policy, and the variants and optionals that pick their routes.
struct WorkspaceInputs {
    const TextConfig& config;
    std::int32_t public_tokens = 0; // the ids a request may carry or sample (the sampler's width)
    const execution::TextParameters& text;
    const execution::MtpParameters* mtp           = nullptr;
    const execution::ProposalParameters* proposal = nullptr;
    const DraftConfig* draft_config               = nullptr;
    const execution::DraftParameters* draft       = nullptr;
    const execution::Qwen4TextParameters* qwen4   = nullptr;
    const execution::Qwen4MtpParameters* qwen4_mtp = nullptr;
};

// The view of a start's own prepared forms: what qwen3_5_workspace_plan passes for its Parameters.
[[nodiscard]] inline WorkspaceInputs
workspace_inputs(const Config& config, std::int32_t public_tokens,
                 const execution::TextParameters& text,
                 const std::optional<execution::MtpParameters>& mtp,
                 const std::optional<execution::ProposalParameters>& proposal,
                 const std::optional<execution::DraftParameters>& draft,
                 const std::optional<execution::Qwen4TextParameters>& qwen4    = std::nullopt,
                 const std::optional<execution::Qwen4MtpParameters>& qwen4_mtp = std::nullopt) {
    return {.config        = config.text,
            .public_tokens = public_tokens,
            .text          = text,
            .mtp           = mtp ? &*mtp : nullptr,
            .proposal      = proposal ? &*proposal : nullptr,
            .draft_config  = config.draft ? &*config.draft : nullptr,
            .draft         = draft ? &*draft : nullptr,
            .qwen4         = qwen4 ? &*qwen4 : nullptr,
            .qwen4_mtp     = qwen4_mtp ? &*qwen4_mtp : nullptr};
}

// The arenas of `plan` over `inputs`: the text prefill (and the causal score), the ordinary round,
// under MTP its prefill and rounds, under a masked drafter its context appends and rounds, and
// their widest (general_capacity, capacity). A Vision start adds the encoder's region above
// general_capacity (qwen3_5_workspace_plan): `vision` is left empty here. No device: the capacity
// queries answer for this thread's device class (core/device_class.h, ScopedDeviceClass) and
// plan.multiprocessor_count, under the caller's route profile (a start under --activations exact
// calls this inside ops::ScopedInvariantRoutes, Qwen35Execution::workspace_plan).
[[nodiscard]] WorkspacePlan build_workspace_plan(const WorkspaceInputs& inputs,
                                                 const SequencePlanImpl& plan);

// The members of a SequencePlanImpl that build_workspace_plan and prepared_workspace_plan read,
// directly or through speculative_round_batches and speculative_round_window: two plans equal here
// lay out the same arenas over the same inputs, under the same device class and route profile.
// The plan without the weights memoizes its rungs' arenas by it (#1505,
// runtime/engine/plan_workspace.cpp). A planner that reads another member of the plan adds it here
// (workspace_plan_key names every member, so a member added to SequencePlanImpl does not compile
// until it is placed); the test of the workspace inputs changes every member left out and checks
// the arenas do not move.
struct WorkspacePlanKey {
    std::uint32_t capacity        = 0;
    std::uint32_t max_concurrency = 0;
    std::uint32_t prefill_chunk   = 0;
    std::uint32_t draft_window    = 0;
    std::uint32_t copy_window     = 0;
    std::uint32_t draft_chain     = 0; // a masked drafter's deepest chain (launch_window_shapes)
    std::vector<std::uint32_t> launch_windows;
    std::vector<std::uint32_t> launch_window_batches;
    bool side_drafts                       = false;
    bool draft_choices                     = false; // reports_choices
    std::uint32_t speculative_batch_limit  = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    KvCacheStorage kv_storage              = KvCacheStorage::BFloat16;
    ProposalHead proposal_head             = ProposalHead::Full;
    models::LoadOptions features;
    bool causal_scoring               = false;
    std::int32_t multiprocessor_count = 0;

    bool operator==(const WorkspacePlanKey&) const = default;
};

[[nodiscard]] WorkspacePlanKey workspace_plan_key(const SequencePlanImpl& plan);

// The answers of the Op capacity queries build_workspace_plan asks of one start's forms (#1505):
// the layers repeat the same forms' queries over the same token intervals, and a start's ladder,
// with the weights or without them, lays out the same forms at many rungs. A query is keyed by
// which one it is, the form object it reads (an address inside the forms, which must outlive the
// memo and stay unchanged), its integer arguments and the route profile of the call
// (ops::prefill_routes_active, ops::round_lanes). What else the queries read (the device class,
// the invariant route profile, the start's text config, the process's route tables and pins) must
// be the same for every build that uses one memo: the caller keeps one memo per start and board
// (runtime/engine/model_instance.cpp, plan_workspace.cpp). Installed on this thread by
// ScopedCapacityMemo; none outside it.
struct CapacityQuery {
    int site             = 0;
    const void* form     = nullptr;
    std::int32_t args[4] = {};
    bool prefill_routes  = false;
    int round_lanes      = 0;

    bool operator==(const CapacityQuery&) const = default;
};

// The key of one capacity query asked now on this thread: `site` and `form`, the integer
// arguments, and this thread's route profile (ops::prefill_routes_active, ops::round_lanes).
[[nodiscard]] CapacityQuery capacity_query(int site, const void* form, std::int32_t a,
                                           std::int32_t b, std::int32_t c);

struct CapacityQueryHash {
    [[nodiscard]] std::size_t operator()(const CapacityQuery& q) const noexcept;
};

using CapacityMemo = std::unordered_map<CapacityQuery, std::size_t, CapacityQueryHash>;

class ScopedCapacityMemo {
public:
    explicit ScopedCapacityMemo(CapacityMemo& memo) noexcept;
    ~ScopedCapacityMemo();
    ScopedCapacityMemo(const ScopedCapacityMemo&)            = delete;
    ScopedCapacityMemo& operator=(const ScopedCapacityMemo&) = delete;

private:
    CapacityMemo* previous_;
};

// Qwen4's arena terms that read no weight, laid out as build_workspace_plan lays them out (the same
// functions: #1386), over a Qwen4 text config's geometry alone (its residual width, the
// hyper-connection streams, the attention layers' heads, the PLE gather). What grows with the
// context in a Qwen4 start's arena: the dry run of a model no artifact binds takes them beside its
// estimate of the weights' route scratch (runtime/engine/plan_workspace.cpp).
struct Qwen4ContextWorkspace {
    // Where the layers' route scratch stands beside them: the widest of the text prefill's, every
    // ordinary round's and, under MTP, the rounds' and single call's roots, PLE stage and QSA call
    // (the selection of pools = visible keys / 4 a row, held one layer at a time; the masked
    // attention's scratch by the visible keys, plan.kv_storage and plan.multiprocessor_count), and
    // the MTP block's call frame and head residual.
    std::size_t with_layers = 0;
    // What follows a prompt's text call under MTP, when its layers have run: the roots and the
    // columns that leave the block their keys. 0 without MTP.
    std::size_t mtp_prefill = 0;
};

// The capacity queries answer as build_workspace_plan's do. Throws std::invalid_argument for a
// config without Qwen4 or attention geometry.
[[nodiscard]] Qwen4ContextWorkspace qwen4_context_workspace(const TextConfig& config,
                                                            const SequencePlanImpl& plan);

} // namespace ninferno::models::qwen3_5::detail
