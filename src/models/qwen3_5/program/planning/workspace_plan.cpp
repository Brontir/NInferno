#include "models/qwen3_5/program/planning/workspace_plan.h"

#include "core/device.h"
#include "core/layout.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/execution/workspace.h"
#include "models/qwen3_5/program/program.h"
#include "ninferno/ops/candidate_selector.h"
#include "ninferno/ops/context_kv_materialize.h"
#include "ninferno/ops/draft_choices.h"
#include "ninferno/ops/dynamic_grouped_conv.h"
#include "ninferno/ops/gated_delta_net.h"
#include "ninferno/ops/linear_add.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/linear_topk.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/qwen4_hc.h"
#include "ninferno/ops/qwen4_ple.h"
#include "ninferno/ops/qwen4_qsa.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/segmented_projection.h"
#include "ninferno/ops/sliding_window_attention.h"
#include "ninferno/ops/softmax_attention.h"
#include "ninferno/ops/speculative_round.h"

#include <algorithm>
#include <functional>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <variant>

namespace ninferno::models::qwen3_5::detail {
namespace {

using execution::dimension;
namespace workspace = execution::workspace;

enum class GdnWorkspacePath : std::uint8_t {
    Prefill,
    Snapshot,
    ReplayRecord,
};

void alloc_matrix(WorkspaceLayoutBuilder& layout, DType dtype, std::int32_t rows,
                  std::int32_t tokens) {
    (void)layout.alloc(dtype, {rows, tokens});
}

// An Op's scratch: held for its call alone.
void alloc_scratch(WorkspaceLayoutBuilder& layout, std::size_t bytes) {
    if (bytes == 0) { return; }
    auto scope = layout.scope();
    (void)layout.alloc_bytes(bytes);
}

// ---- Qwen4's arena terms that read no weight (#1386): the start's planner lays them out with
// these, and the dry run's estimate of a model no artifact binds (qwen4_context_workspace)
// with the same, so the two cannot drift.

// The call's roots (TextContext::qwen4_forward): the residual pair, the injects, the mixer's
// output and the block output (and a DFlash capture's mean) for the whole call, the head mixer's
// output, every attention layer's raw indexer keys and the PLE contexts.
void qwen4_trunk_roots(WorkspaceLayoutBuilder& layout, const TextConfig& config,
                       std::int32_t last) {
    const auto h       = dimension(config.hidden_size);
    const auto hc      = dimension(config.qwen4->hc.residual_width(config.hidden_size));
    const auto streams = dimension(config.qwen4->hc.count);
    layout.op("qwen4.roots");
    alloc_matrix(layout, DType::FP32, hc, last);
    alloc_matrix(layout, DType::FP32, hc, last);
    alloc_matrix(layout, DType::FP32, streams, last);
    alloc_matrix(layout, DType::FP32, streams, last);
    alloc_matrix(layout, DType::BF16, h, last);
    alloc_matrix(layout, DType::BF16, h, last);
    alloc_matrix(layout, DType::BF16, h, last);
    alloc_matrix(layout, DType::BF16, h, last); // the head mixer's output
    alloc_matrix(layout, DType::BF16, ops::kQwen4QsaIndexDim,
                 last * dimension(config.full_attention_layers)); // the indexer's raw keys
    alloc_matrix(layout, DType::I32, 3, last);                    // PLE contexts
}

// The PLE layer's stage (TextContext::qwen4_forward): the gathered rows, the key and value
// projections' outputs, the post-processing's scratch and the projections' (BF16 weights: small).
void qwen4_ple_stage(WorkspaceLayoutBuilder& layout, const TextConfig& config, std::int32_t last) {
    const auto h  = dimension(config.hidden_size);
    const auto hc = dimension(config.qwen4->hc.residual_width(config.hidden_size));
    auto stage    = layout.scope();
    layout.op("qwen4.ple");
    const auto gathered = dimension(config.qwen4->ple->gathered_width());
    alloc_matrix(layout, DType::BF16, gathered, last);
    alloc_matrix(layout, DType::BF16, hc + h, last);
    (void)layout.alloc_bytes(ops::qwen4_ple_post_workspace_bytes(last, h) + 4096);
    (void)layout.alloc_bytes(std::size_t(1) << 20);
}

// The dense causal attention's scratch (causal_softmax_attention), none for a head geometry it has
// no kernels for: Qwen3.8-Flash-Next's 24/2 runs every context through QSA's union-sparse kernel.
std::size_t dense_causal_bytes(const TextConfig& config, KvCacheStorage storage,
                               ops::CausalAttentionExecutionEnvelope envelope, std::int32_t batch,
                               std::int32_t min_width, std::int32_t max_width,
                               DeviceExecutionView device_execution) {
    const ops::AttentionHeadGeometry geometry{dimension(config.attention->head_dim),
                                              dimension(config.attention->num_attention_heads),
                                              dimension(config.attention->num_key_value_heads)};
    if (config.qwen4 && !ops::causal_softmax_attention_supports(geometry)) { return 0; }
    return ops::causal_softmax_attention_workspace_capacity_bytes(
        geometry, storage, envelope, batch, min_width, max_width, device_execution);
}

// One QSA attention call (TextContext::qwen4_qsa_attention): the indexer's queries and their FP32
// prepared form for `tokens` columns, the selection of `width` rows of `rows` sequences over the
// envelope's visible keys (pools = keys / 4 scores a row: it grows with the context), the sparse
// attention's scratch at a width it takes, the masked form's (prefill, and any width past the
// sparse rows: by the visible keys, the KV storage and the multiprocessors).
void qwen4_qsa_call(WorkspaceLayoutBuilder& layout, std::int32_t tokens, std::int32_t width,
                    std::int32_t rows, std::int32_t heads, KvCacheStorage storage,
                    ops::CausalAttentionExecutionEnvelope envelope,
                    DeviceExecutionView device_execution) {
    auto qsa         = layout.scope();
    const auto dim         = ops::kQwen4QsaIndexDim;
    const auto index_heads = ops::kQwen4QsaIndexHeads;
    alloc_matrix(layout, DType::BF16, dim * index_heads, tokens);
    alloc_matrix(layout, DType::BF16, dim, tokens);
    alloc_matrix(layout, DType::FP32, dim * index_heads, tokens);
    const auto keys = static_cast<std::int32_t>(envelope.max_visible_keys);
    (void)layout.alloc_bytes(ops::qwen4_qsa_selection_bytes(keys, width, rows) + 4096);
    if (width <= ops::kQwen4QsaMaxSparseRows) {
        alloc_scratch(layout, ops::qwen4_qsa_sparse_attention_workspace_bytes(
                                  storage, keys, width, rows, heads, device_execution));
    }
    alloc_scratch(layout, ops::qwen4_qsa_masked_attention_workspace_bytes(
                              storage, envelope, width, rows, heads, device_execution));
}

// Qwen4's MTP block call (TextContext::qwen4_mtp_forward, proposal_argmax) over `tokens` columns,
// `batch` sequences of `width` rows: its eh_proj input and output, its residual pair, one attention
// block with its QSA, the head mixer's residual. `block` adds the block's projection and
// feed-forward scratch after the QSA, `head` the proposal's logits and the head's scratch after
// the head's residual: the weights' (the dry run's estimate of a model no artifact binds passes
// nothing).
template <class Block, class Head>
void qwen4_mtp_call(WorkspaceLayoutBuilder& layout, const TextConfig& config, std::int32_t tokens,
                    std::int32_t batch, std::int32_t width, KvCacheStorage storage,
                    ops::CausalAttentionExecutionEnvelope envelope,
                    DeviceExecutionView device_execution, const Block& block, const Head& head) {
    const auto h       = dimension(config.hidden_size);
    const auto hc      = dimension(config.qwen4->hc.residual_width(config.hidden_size));
    const auto streams = dimension(config.qwen4->hc.count);
    auto call          = layout.scope();
    alloc_matrix(layout, DType::BF16, hc, tokens); // the block's hidden out
    alloc_matrix(layout, DType::BF16, h, tokens);
    alloc_matrix(layout, DType::BF16, h, streams * tokens);
    {
        auto pack = layout.scope();
        alloc_matrix(layout, DType::BF16, 2 * h, streams * tokens);
        (void)layout.alloc_bytes(std::size_t(8) << 20);
    }
    alloc_matrix(layout, DType::FP32, hc, tokens);
    alloc_matrix(layout, DType::FP32, hc, tokens);
    alloc_matrix(layout, DType::FP32, streams, tokens);
    alloc_matrix(layout, DType::FP32, streams, tokens);
    alloc_matrix(layout, DType::BF16, h, tokens);
    alloc_matrix(layout, DType::BF16, h, tokens);
    alloc_matrix(layout, DType::BF16, ops::kQwen4QsaIndexDim, tokens); // kept raw index keys
    alloc_matrix(layout, DType::I32, 1, 1);                            // committed rows
    auto stage = layout.scope();
    (void)workspace::text_attention_projection(layout, config, tokens);
    (void)workspace::text_attention_results(layout, config, tokens);
    alloc_scratch(layout, dense_causal_bytes(config, storage, envelope, batch, width, width,
                                             device_execution));
    // QSA (TextContext::qwen4_qsa_attention with mtp): as the trunk's attention.
    qwen4_qsa_call(layout, tokens, width, batch, dimension(config.attention->num_attention_heads),
                   storage, envelope, device_execution);
    block(layout);
    alloc_matrix(layout, DType::FP32, hc, tokens); // proposal: the head's residual
    alloc_matrix(layout, DType::BF16, h, tokens);
    head(layout);
    (void)layout.alloc_bytes(std::size_t(16) << 20); // mix and linear scratch margin
}

// The columns of a prompt that leave Qwen4's MTP block their keys alone
// (TextContext::qwen4_mtp_append): the block's stem into its attention's input, the keys and
// values, the indexer's keys. `mix` adds the first mix's scratch, `keys` the projection's, by the
// weights as above.
template <class Mix, class Keys>
void qwen4_mtp_append_call(WorkspaceLayoutBuilder& layout, const TextConfig& config,
                           std::int32_t tokens, const Mix& mix, const Keys& keys) {
    const auto h       = dimension(config.hidden_size);
    const auto hc      = dimension(config.qwen4->hc.residual_width(config.hidden_size));
    const auto streams = dimension(config.qwen4->hc.count);
    const auto kv      = dimension(config.attention->key_width());
    auto call          = layout.scope();
    alloc_matrix(layout, DType::I32, 1, 2);      // committed rows, the state's slot
    alloc_matrix(layout, DType::I32, 3, tokens); // the columns' rope positions
    alloc_matrix(layout, DType::BF16, h, tokens);
    {
        auto stem = layout.scope();
        alloc_matrix(layout, DType::FP32, hc, tokens);
        alloc_matrix(layout, DType::FP32, streams, tokens);
        alloc_matrix(layout, DType::BF16, h, tokens);
        alloc_matrix(layout, DType::BF16, h, streams * tokens);
        {
            auto pack = layout.scope();
            alloc_matrix(layout, DType::BF16, 2 * h, streams * tokens);
            (void)layout.alloc_bytes(std::size_t(8) << 20);
        }
        mix(layout);
        (void)layout.alloc_bytes(std::size_t(8) << 20);
    }
    {
        auto append = layout.scope();
        for (int i = 0; i < 3; ++i) { alloc_matrix(layout, DType::BF16, kv, tokens); }
        keys(layout);
    }
    alloc_matrix(layout, DType::BF16, ops::kQwen4QsaIndexDim, tokens);
    (void)layout.alloc_bytes(std::size_t(8) << 20);
}

} // namespace

Qwen4ContextWorkspace qwen4_context_workspace(const TextConfig& config,
                                              const SequencePlanImpl& plan) {
    if (!config.qwen4 || !config.attention) {
        throw std::invalid_argument("qwen4_context_workspace: not a Qwen4 text config");
    }
    const std::uint32_t chunk_u32 = std::min(plan.prefill_chunk, plan.capacity);
    if (chunk_u32 == 0 ||
        chunk_u32 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sequence workspace dimensions are invalid");
    }
    const DeviceExecutionView device_execution{nullptr, plan.multiprocessor_count};
    const auto chunk = static_cast<std::int32_t>(chunk_u32);
    const ops::CausalAttentionExecutionEnvelope text_envelope{1, plan.capacity};
    const auto nothing = [](WorkspaceLayoutBuilder&) {};
    // A trunk call as build_workspace_plan's target_body lays out its Qwen4 parts: the roots, the
    // PLE stage, one attention layer's QSA (held one layer at a time).
    const auto trunk = [&](WorkspaceLayoutBuilder& layout, std::int32_t last, bool prefill,
                           std::int32_t batch, std::int32_t max_width) {
        // Under the route profile target_body sizes it under (the prefill's for a prefill chunk).
        const ops::ScopedPrefillRoutes route_profile(prefill);
        qwen4_trunk_roots(layout, config, last);
        if (config.qwen4->ple) { qwen4_ple_stage(layout, config, last); }
        auto stage = layout.scope();
        qwen4_qsa_call(layout, last, prefill ? last : std::max(max_width, 1),
                       prefill ? 1 : std::max(batch, 1),
                       dimension(config.attention->num_attention_heads), plan.kv_storage,
                       text_envelope, device_execution);
    };
    const auto finish = [](const WorkspaceLayoutBuilder& layout) { return layout.peak_bytes(1); };
    Qwen4ContextWorkspace out;
    {
        WorkspaceLayoutBuilder prefill;
        trunk(prefill, chunk, true, 1, chunk);
        out.with_layers = finish(prefill);
    }
    if (!plan.causal_scoring) {
        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            WorkspaceLayoutBuilder ordinary;
            trunk(ordinary, batch, false, batch, 1);
            out.with_layers = std::max(out.with_layers, finish(ordinary));
        }
    }
    if (plan.features.mtp()) {
        const auto mtp_call = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                  std::int32_t batch, std::int32_t width) {
            qwen4_mtp_call(layout, config, tokens, batch, width, plan.kv_storage, text_envelope,
                           device_execution, nothing, nothing);
        };
        {
            WorkspaceLayoutBuilder mtp_prefill;
            trunk(mtp_prefill, chunk, true, 1, chunk);
            alloc_matrix(mtp_prefill, DType::I32, 1, chunk);
            qwen4_mtp_append_call(mtp_prefill, config, chunk, nothing, nothing);
            mtp_call(mtp_prefill, 1, 1, 1);
            out.mtp_prefill = finish(mtp_prefill);
        }
        for (std::int32_t batch = 1;
             batch <= static_cast<std::int32_t>(speculative_round_batches(plan)); ++batch) {
            const auto round_drafts = static_cast<std::int32_t>(
                speculative_round_window(plan, static_cast<std::uint32_t>(batch)));
            if (round_drafts == 0) { continue; }
            const std::int32_t round_verify = round_drafts + 1;
            const std::int32_t aggregate    = batch * round_verify;
            WorkspaceLayoutBuilder target;
            trunk(target, aggregate, false, batch, round_verify);
            WorkspaceLayoutBuilder alignment;
            mtp_call(alignment, aggregate, batch, round_verify);
            out.with_layers = std::max({out.with_layers, finish(target), finish(alignment)});
        }
        WorkspaceLayoutBuilder single;
        mtp_call(single, 1, 1, 1);
        out.with_layers = std::max(out.with_layers, finish(single));
    }
    return out;
}

namespace {

thread_local CapacityMemo* t_capacity_memo = nullptr;

// The queries the memo answers (CapacityQuery::site).
enum CapacitySite : int {
    kLinear = 1,
    kLinearAdd,
    kHcMix,
    kAttentionProjection,
    kGdnControl,
    kGdnSnapshot,
    kGdnProjection,
    kFfn,
    kMtpFfn,
};

// `query()`'s bytes, from this thread's capacity memo where one is installed.
template <class Query>
std::size_t remembered(CapacitySite site, const void* form, std::int32_t a, std::int32_t b,
                       std::int32_t c, const Query& query) {
    CapacityMemo* memo = t_capacity_memo;
    if (memo == nullptr) { return query(); }
    const CapacityQuery key = capacity_query(site, form, a, b, c);
    if (const auto it = memo->find(key); it != memo->end()) { return it->second; }
    const std::size_t bytes = query();
    memo->emplace(key, bytes);
    return bytes;
}

} // namespace

CapacityQuery capacity_query(int site, const void* form, std::int32_t a, std::int32_t b,
                             std::int32_t c) {
    return {.site           = site,
            .form           = form,
            .args           = {a, b, c, 0},
            .prefill_routes = ops::prefill_routes_active(),
            .round_lanes    = ops::round_lanes()};
}

std::size_t CapacityQueryHash::operator()(const CapacityQuery& q) const noexcept {
    std::size_t h = std::hash<const void*>{}(q.form);
    for (const std::size_t v :
         {static_cast<std::size_t>(q.site), static_cast<std::size_t>(q.args[0]),
          static_cast<std::size_t>(q.args[1]), static_cast<std::size_t>(q.args[2]),
          static_cast<std::size_t>(q.args[3]), static_cast<std::size_t>(q.prefill_routes),
          static_cast<std::size_t>(q.round_lanes)}) {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

ScopedCapacityMemo::ScopedCapacityMemo(CapacityMemo& memo) noexcept : previous_(t_capacity_memo) {
    t_capacity_memo = &memo;
}

ScopedCapacityMemo::~ScopedCapacityMemo() { t_capacity_memo = previous_; }

namespace {

// The deepest chain a masked drafter proposes: the widest window's drafts, but for its side drafts
// (nothing is proposed in one row's copy alone).
std::uint32_t masked_draft_chain(const SequencePlanImpl& plan) {
    if (!plan.features.masked_draft()) { return 0; }
    std::uint32_t out = 0;
    for (const LaunchWindowShape& window : plan.launch_window_shapes) {
        if (!window.alone) { out = std::max(out, window_chain(window)); }
    }
    return out == 0 ? plan.draft_window : out;
}

} // namespace

WorkspacePlanKey workspace_plan_key(const SequencePlanImpl& plan) {
    // Every member by name: one added to SequencePlanImpl breaks this binding until it is placed
    // in the key (the planner reads it) or among the members the planner leaves (the rest).
    [[maybe_unused]] const auto& [model, capacity, kv_capacity, main_page_groups, max_concurrency,
                                  prefill_chunk, draft_window, copy_window, launch_windows,
                                  launch_window_shapes, launch_window_batches, side_drafts,
                                  speculative_batch_limit, default_draft_depth, speculative_backend,
                                  kv_storage, ring_storage, recurrent_state_dtype, proposal_head,
                                  draft_width, acceptance_floor, step_down, load, context_limit,
                                  watchdog_window, watchdog_min_rounds, shared_trip_floor,
                                  ngram_draft_tokens, ngram_min_match, kv_lease_window,
                                  decode_pacing, features, use_cuda_graph, weight_walk,
                                  causal_scoring, device, compute_capability, multiprocessor_count,
                                  context_cache, persistent, workspace, graph_allowance_bytes,
                                  launch_window_graph_bytes, device_reservation_bytes] = plan;
    return {.capacity                = capacity,
            .max_concurrency         = max_concurrency,
            .prefill_chunk           = prefill_chunk,
            .draft_window            = draft_window,
            .copy_window             = copy_window,
            .draft_chain             = masked_draft_chain(plan),
            .launch_windows          = launch_windows,
            .launch_window_batches   = launch_window_batches,
            .side_drafts             = side_drafts,
            .speculative_batch_limit = speculative_batch_limit,
            .speculative_backend     = speculative_backend,
            .kv_storage              = kv_storage,
            .proposal_head           = proposal_head,
            .features                = features,
            .causal_scoring          = causal_scoring,
            .multiprocessor_count    = multiprocessor_count};
}

WorkspacePlan build_workspace_plan(const WorkspaceInputs& inputs, const SequencePlanImpl& plan) {
    const DeviceExecutionView device_execution{nullptr, plan.multiprocessor_count};
    const auto& config = inputs.config;
    // The parts a plan's features read must be described (a start's load binds them).
    const bool optimized_head = plan.proposal_head == ProposalHead::Optimized;
    if (!config.attention || (!config.gdn && config.linear_attention_layers != 0) ||
        inputs.public_tokens <= 0) {
        throw std::invalid_argument("workspace inputs: the text geometry is incomplete");
    }
    const bool qwen4_mtp = inputs.qwen4 != nullptr && config.qwen4 && plan.features.mtp();
    if (plan.features.mtp() && inputs.mtp == nullptr && !qwen4_mtp) {
        throw std::invalid_argument("workspace inputs: an MTP plan without the MTP layer");
    }
    if (plan.features.masked_draft() &&
        (inputs.draft == nullptr || inputs.draft_config == nullptr)) {
        throw std::invalid_argument("workspace inputs: a masked-draft plan without the drafter");
    }
    if ((plan.features.mtp() || plan.features.masked_draft()) && optimized_head &&
        inputs.proposal == nullptr) {
        throw std::invalid_argument("workspace inputs: an optimized proposal head not described");
    }

    const std::uint32_t chunk_u32 = std::min(plan.prefill_chunk, plan.capacity);
    if (chunk_u32 == 0 ||
        chunk_u32 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        plan.draft_window >= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sequence workspace dimensions are invalid");
    }
    const auto chunk  = static_cast<std::int32_t>(chunk_u32);
    const auto drafts = static_cast<std::int32_t>(plan.draft_window);
    const auto verify = drafts + 1;
    const ops::CausalAttentionExecutionEnvelope text_envelope{1, plan.capacity};

    const auto matrix  = [](WorkspaceLayoutBuilder& layout, DType dtype, std::int32_t rows,
                           std::int32_t tokens) { (void)layout.alloc(dtype, {rows, tokens}); };
    const auto scratch = [](WorkspaceLayoutBuilder& layout, std::size_t bytes) {
        if (bytes == 0) { return; }
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    };
    const auto finish = [](const WorkspaceLayoutBuilder& layout) { return layout.peak_bytes(1); };

    const auto text_common_root = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens) {
        (void)workspace::text_prefill_roots(layout, config, tokens, plan.features.vision ? 3 : 0,
                                            plan.features.vision ? tokens : 0);
    };
    const auto linear_scratch = [&](WorkspaceLayoutBuilder& layout,
                                    const execution::LinearParameters& p, int first, int last) {
        scratch(layout, remembered(kLinear, &p, first, last, 0, [&] {
                    return ops::linear_workspace_capacity_bytes(p, first, last);
                }));
    };
    const auto add_scratch = [&](WorkspaceLayoutBuilder& layout,
                                 const execution::LinearParameters& p, int first, int last) {
        scratch(layout, remembered(kLinearAdd, &p, first, last, 0, [&] {
                    return ops::linear_add_workspace_capacity_bytes(
                        p.weight.qtype, p.weight.n, p.weight.k, p.policy, first, last);
                }));
    };
    const auto target_body = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                 std::int32_t last, TextPhase phase, GdnWorkspacePath path,
                                 std::int32_t batch_size, std::int32_t min_width,
                                 std::int32_t max_width,
                                 ops::CausalAttentionExecutionEnvelope envelope) {
        // The layers run a prefill chunk under the prefill route profile (TextContext::run_layers)
        // and everything else under the speed profile; the capacity queries answer for the active
        // one.
        const ops::ScopedPrefillRoutes route_profile(phase == qwen3_5::TextPhase::Prefill);
        if (inputs.qwen4 != nullptr && config.qwen4) {
            // Qwen4 (TextContext::qwen4_forward): the residual pair, the injects, the mixer's
            // output and the block output (and a DFlash capture's mean) for the whole call, then
            // the widest of a mix's scratch, the PLE layer's and the GDN control's.
            const auto h = dimension(config.hidden_size);
            qwen4_trunk_roots(layout, config, last);
            std::size_t mix_bytes  = 0;
            const auto mix_scratch = [&](const execution::Qwen4HcMixParameters& m) {
                mix_bytes = std::max(mix_bytes, remembered(kHcMix, &m, h, last, 0, [&] {
                                         return ops::qwen4_hc_mix_workspace_bytes(h, m.weights,
                                                                                  m.policy, last);
                                     }));
            };
            mix_scratch(inputs.qwen4->head);
            for (const auto& b : inputs.qwen4->layers) {
                mix_scratch(b.hc_attention);
                mix_scratch(b.hc_ffn);
            }
            {
                auto stage = layout.scope();
                layout.op("qwen4.mix");
                (void)layout.alloc_bytes(mix_bytes);
            }
            if (config.qwen4->ple) { qwen4_ple_stage(layout, config, last); }
            // The GDN control's beta|alpha rows, beside each GDN mixer (taken here once).
            if (config.gdn) {
                matrix(layout, DType::BF16, 2 * dimension(config.gdn->linear_num_value_heads),
                       last);
                (void)layout.alloc_bytes(std::size_t(1) << 20);
            }
        }
        int index = 0;
        for (const auto& block : inputs.text.layers) {
            // The op names a recorded region carries (WorkspaceLayoutBuilder::record, #615 W5).
            const auto at = [&, layer = index++](const char* what) {
                if (!layout.recording()) { return; }
                char name[48];
                std::snprintf(name, sizeof name, "L%02d.%s", layer, what);
                layout.op(name);
            };
            {
                auto stage = layout.scope();
                if (const auto* attention =
                        std::get_if<execution::AttentionParameters>(&block.mixer)) {
                    at("attention.projection");
                    (void)workspace::text_attention_projection(layout, config, last);
                    scratch(layout,
                            remembered(kAttentionProjection, attention, first, last, 0, [&] {
                                return execution::attention_projection_workspace_bytes(*attention,
                                                                                       first, last);
                            }));
                    at("attention.core");
                    (void)workspace::text_attention_results(layout, config, last);
                    scratch(layout,
                            dense_causal_bytes(config, plan.kv_storage, envelope, batch_size,
                                               min_width, max_width, device_execution));
                    if (inputs.qwen4 != nullptr && config.qwen4) {
                        // QSA (TextContext::qwen4_qsa_attention): the indexer's queries and
                        // their FP32 prepared form, then the selection and the sparse attention.
                        at("attention.qsa");
                        const std::int32_t width =
                            phase == qwen3_5::TextPhase::Prefill ? last : std::max(max_width, 1);
                        const std::int32_t rows =
                            phase == qwen3_5::TextPhase::Prefill ? 1 : std::max(batch_size, 1);
                        qwen4_qsa_call(layout, last, width, rows,
                                       dimension(config.attention->num_attention_heads),
                                       plan.kv_storage, envelope, device_execution);
                    }
                    at("attention.output");
                    add_scratch(layout, attention->output, first, last);
                } else {
                    const auto& gdn = std::get<execution::GdnParameters>(block.mixer);
                    at("gdn.control");
                    (void)workspace::gdn_control(layout, config, last);
                    scratch(layout, remembered(kGdnControl, &gdn, first, last, 0, [&] {
                                return execution::gdn_control_workspace_bytes(
                                    gdn, *config.gdn, dimension(config.hidden_size), first, last);
                            }));
                    at("gdn.projection");
                    (void)workspace::gdn_projection(layout, config, last);
                    if (path == GdnWorkspacePath::Snapshot) {
                        scratch(
                            layout,
                            remembered(kGdnSnapshot, &gdn, batch_size, min_width, max_width, [&] {
                                return execution::gdn_snapshot_workspace_bytes(
                                    gdn, *config.gdn, batch_size, min_width, max_width);
                            }));
                    } else {
                        if (path == GdnWorkspacePath::Prefill) {
                            (void)workspace::gdn_prefill_conv(layout, config, last);
                        }
                        scratch(layout, remembered(kGdnProjection, &gdn, first, last, 0, [&] {
                                    return execution::gdn_projection_workspace_bytes(gdn, first,
                                                                                     last);
                                }));
                    }
                    at("gdn.recurrence");
                    (void)workspace::gdn_recurrent_output(layout, config, last);
                    if (path == GdnWorkspacePath::Prefill) {
                        scratch(layout,
                                ops::gated_delta_net_workspace_capacity_bytes(
                                    dimension(config.gdn->linear_num_key_heads),
                                    dimension(config.gdn->linear_num_value_heads), first, last));
                    }
                    at("gdn.output");
                    (void)workspace::gdn_normalized_output(layout, config, last);
                    add_scratch(layout, gdn.output, first, last);
                }
            }
            auto stage = layout.scope();
            at("ffn");
            (void)workspace::post_mixer_hidden(layout, config, last);
            scratch(layout, remembered(kFfn, &block.ffn, first, last, 0, [&] {
                        return execution::ffn_workspace_bytes(block.ffn, first, last);
                    }));
        }
        if (!plan.causal_scoring) {
            // A prefill chunk projects only its last column through the head
            // (TextContext::prefill).
            const std::int32_t head_last = phase == qwen3_5::TextPhase::Prefill ? 1 : last;
            layout.op("output_head");
            linear_scratch(layout, inputs.text.output_head, std::min(first, head_last), head_last);
        }
    };
    const auto mtp_post_mixer = [&](WorkspaceLayoutBuilder& layout, int first, int last) {
        linear_scratch(layout, inputs.mtp->output, first, last);
        scratch(layout, remembered(kMtpFfn, &inputs.mtp->ffn, first, last, 0, [&] {
                    return execution::ffn_workspace_bytes(inputs.mtp->ffn, first, last, true);
                }));
    };
    const auto proposal_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t columns) {
        std::int32_t rows = inputs.public_tokens;
        if (plan.proposal_head == ProposalHead::Optimized) {
            rows = dimension(inputs.proposal->rows);
            matrix(layout, DType::BF16, rows, columns);
            linear_scratch(layout, inputs.proposal->head, columns, columns);
        } else {
            linear_scratch(layout, inputs.mtp->output_head, columns, columns);
        }
        // A round with side drafts reports each step's best tokens (TextContext::proposal_argmax).
        if (plan.side_drafts) {
            scratch(layout, ops::draft_choices_workspace_bytes(rows, columns));
        }
    };
    const auto mtp_stem = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                              bool preembedded) {
        (void)workspace::mtp_stem(layout, config, tokens, !preembedded);
        linear_scratch(layout, inputs.mtp->input_projection, 1, tokens);
    };
    const auto mtp_full_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope) {
        auto core = layout.scope();
        mtp_stem(layout, tokens, false);
        (void)workspace::mtp_attention_projection(layout, config, tokens);
        scratch(layout, execution::mtp_projection_workspace_bytes(
                            inputs.mtp->projection, *config.attention, tokens, tokens));
        (void)workspace::mtp_attention_results(layout, config, tokens);
        scratch(layout, dense_causal_bytes(config, plan.kv_storage, envelope, 1, tokens, tokens,
                                           device_execution));
        (void)workspace::mtp_post_attention(layout, config, tokens);
        mtp_post_mixer(layout, tokens, tokens);
    };
    const auto mtp_full_call = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   bool build_proposal) {
        auto call = layout.scope();
        matrix(layout, DType::I32, 1, tokens);
        mtp_full_core(layout, tokens, envelope);
        if (build_proposal) {
            auto proposal = layout.scope();
            proposal_scratch(layout, 1);
        }
    };
    const auto mtp_prefill_chunk = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                       std::int32_t last, bool preembedded) {
        auto call = layout.scope();
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        // The last MRoPE triplet survives the bulk scope with both state columns.
        matrix(layout, DType::I32, 3, 1);
        {
            auto bulk = layout.scope();
            mtp_stem(layout, last, preembedded);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            scratch(layout, execution::mtp_kv_workspace_bytes(inputs.mtp->projection,
                                                              *config.attention, first, last));
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
        }
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, execution::mtp_query_gate_workspace_bytes(inputs.mtp->projection,
                                                                  *config.attention, 1, 1));
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, dense_causal_bytes(config, plan.kv_storage, text_envelope, 1, 1, 1,
                                           device_execution));
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        mtp_post_mixer(layout, 1, 1);
        proposal_scratch(layout, 1);
    };

    WorkspacePlan out;
    WorkspaceLayoutBuilder text_prefill;
    text_prefill.record(&out.text_prefill_regions);
    text_prefill.op("roots");
    text_common_root(text_prefill, chunk);
    target_body(text_prefill, 1, chunk, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill, 1,
                1, chunk, text_envelope);
    if (!plan.causal_scoring) {
        text_prefill.op("sampling");
        scratch(text_prefill, ops::sampling_workspace_capacity_bytes(inputs.public_tokens, 1, 1));
    }
    text_prefill.record(nullptr);
    out.text_prefill = finish(text_prefill);

    if (plan.causal_scoring) {
        WorkspaceLayoutBuilder causal_score;
        matrix(causal_score, DType::BF16, dimension(config.vocab_size),
               static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::I32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::FP32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        // The distribution detail (ScoreDetailRequest): top-K ids and log-probabilities, given ids
        // and theirs, at most ops::kTokenTopkMax per column.
        for (int plane = 0; plane < 2; ++plane) {
            matrix(causal_score, DType::I32, ops::kTokenTopkMax,
                   static_cast<std::int32_t>(kCausalScoreTile));
            matrix(causal_score, DType::FP32, ops::kTokenTopkMax,
                   static_cast<std::int32_t>(kCausalScoreTile));
        }
        if (inputs.qwen4 != nullptr && config.qwen4) {
            // Qwen35Execution::output_logits: the head mixer's residual and output, its scratch.
            const auto tile = static_cast<std::int32_t>(kCausalScoreTile);
            matrix(causal_score, DType::FP32,
                   dimension(config.qwen4->hc.residual_width(config.hidden_size)), tile);
            matrix(causal_score, DType::BF16, dimension(config.hidden_size), tile);
            const auto& head = inputs.qwen4->head;
            (void)causal_score.alloc_bytes(
                ops::qwen4_hc_mix_workspace_bytes(dimension(config.hidden_size), head.weights,
                                                  head.policy, tile) +
                (std::size_t(4) << 20));
        }
        linear_scratch(causal_score, inputs.text.output_head, 1, kCausalScoreTile);
        out.causal_score = finish(causal_score);
    }

    if (!plan.causal_scoring) {
        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            WorkspaceLayoutBuilder ordinary;
            matrix(ordinary, DType::BF16, dimension(config.hidden_size), batch);
            target_body(ordinary, batch, batch, qwen3_5::TextPhase::Verify,
                        GdnWorkspacePath::Snapshot, batch, 1, 1, text_envelope);
            scratch(ordinary,
                    ops::sampling_workspace_capacity_bytes(inputs.public_tokens, batch, batch));
            out.ordinary_round = std::max(out.ordinary_round, finish(ordinary));
        }
    }

    if (qwen4_mtp) {
        // Qwen4's MTP block (TextContext::qwen4_mtp_forward, proposal_argmax): its eh_proj input
        // and output, its residual pair, one attention block with the MoE, the head mixer
        // (qwen4_mtp_call), with the block's and the head's scratch over their weights.
        const execution::BlockParameters* attention_block = nullptr;
        for (const auto& block : inputs.text.layers) {
            if (std::holds_alternative<execution::AttentionParameters>(block.mixer)) {
                attention_block = &block;
            }
        }
        const auto mtp_call = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                  std::int32_t batch, std::int32_t width) {
            const auto block_scratch = [&](WorkspaceLayoutBuilder& at) {
                if (attention_block == nullptr) { return; }
                const auto& attention =
                    std::get<execution::AttentionParameters>(attention_block->mixer);
                scratch(at,
                        execution::attention_projection_workspace_bytes(attention, tokens, tokens));
                scratch(at, execution::ffn_workspace_bytes(attention_block->ffn, tokens, tokens));
            };
            const auto head_scratch = [&](WorkspaceLayoutBuilder& at) {
                if (optimized_head) {
                    // The ranked draft head's logits (TextContext::proposal_argmax).
                    matrix(at, DType::BF16, dimension(inputs.proposal->rows), tokens);
                    linear_scratch(at, inputs.proposal->head, tokens, tokens);
                } else {
                    linear_scratch(at, inputs.text.output_head, tokens, tokens);
                }
            };
            qwen4_mtp_call(layout, config, tokens, batch, width, plan.kv_storage, text_envelope,
                           device_execution, block_scratch, head_scratch);
        };
        WorkspaceLayoutBuilder mtp_prefill;
        text_common_root(mtp_prefill, chunk);
        target_body(mtp_prefill, 1, chunk, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill,
                    1, 1, chunk, text_envelope);
        matrix(mtp_prefill, DType::I32, 1, chunk);
        qwen4_mtp_append_call(
            mtp_prefill, config, chunk,
            [&](WorkspaceLayoutBuilder& at) {
                // The block's own mixes are the head's shape, in formats the unfused form takes.
                const auto& head = inputs.qwen4->head;
                scratch(at, ops::qwen4_hc_mix_workspace_bytes(dimension(config.hidden_size),
                                                              head.weights, head.policy, chunk));
            },
            [&](WorkspaceLayoutBuilder& at) {
                if (attention_block == nullptr) { return; }
                scratch(at, execution::attention_kv_projection_workspace_bytes(
                                std::get<execution::AttentionParameters>(attention_block->mixer),
                                *config.attention, chunk));
            });
        mtp_call(mtp_prefill, 1, 1, 1);
        out.mtp_prefill = finish(mtp_prefill);
        out.mtp_round   = 0;
        for (std::int32_t batch = 1;
             batch <= static_cast<std::int32_t>(speculative_round_batches(plan)); ++batch) {
            const auto round_drafts = static_cast<std::int32_t>(
                speculative_round_window(plan, static_cast<std::uint32_t>(batch)));
            if (round_drafts == 0) { continue; }
            const std::int32_t round_verify = round_drafts + 1;
            const std::int32_t aggregate    = batch * round_verify;
            WorkspaceLayoutBuilder target;
            matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
            target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                        GdnWorkspacePath::ReplayRecord, batch, round_verify, round_verify,
                        text_envelope);
            WorkspaceLayoutBuilder alignment;
            mtp_call(alignment, aggregate, batch, round_verify);
            const std::size_t accept =
                ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                    inputs.public_tokens, round_drafts, round_drafts, batch, batch);
            out.mtp_round = std::max({out.mtp_round, finish(target), finish(alignment), accept});
        }
        WorkspaceLayoutBuilder single;
        mtp_call(single, 1, 1, 1);
        out.ordinary_round = std::max(out.ordinary_round, finish(single));
    } else if (plan.features.mtp()) {
        WorkspaceLayoutBuilder mtp_prefill;
        text_common_root(mtp_prefill, chunk);
        target_body(mtp_prefill, 1, chunk, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill,
                    1, 1, chunk, text_envelope);
        matrix(mtp_prefill, DType::I32, 1, chunk);
        if (plan.features.vision) {
            matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), chunk);
            (void)workspace::visual_scatter_indices(mtp_prefill, chunk);
        }
        mtp_prefill_chunk(mtp_prefill, 1, chunk, plan.features.vision);
        for (std::int32_t i = 1; i < drafts; ++i) {
            matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), 1);
            mtp_full_call(mtp_prefill, 1, text_envelope, true);
        }
        out.mtp_prefill = finish(mtp_prefill);

        WorkspaceLayoutBuilder mtp_batch;
        mtp_full_call(mtp_batch, verify, text_envelope, false);
        WorkspaceLayoutBuilder mtp_ar;
        mtp_full_call(mtp_ar, 1, text_envelope, true);
        WorkspaceLayoutBuilder mtp_align;
        mtp_full_call(mtp_align, 1, text_envelope, false);
        WorkspaceLayoutBuilder mtp_proposal;
        proposal_scratch(mtp_proposal, 1);
        const std::size_t accept = ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
            inputs.public_tokens, drafts, drafts, 1, 1);
        out.mtp_round = std::max({accept, finish(mtp_batch), finish(mtp_ar), finish(mtp_proposal)});
        out.ordinary_round = std::max(out.ordinary_round, finish(mtp_align));

        for (std::int32_t batch = 1;
             batch <= static_cast<std::int32_t>(speculative_round_batches(plan)); ++batch) {
            // The widest window a round of this many rows runs (launch_window_batches): a load
            // bound caps every row of a step at least its lanes wide.
            const auto round_drafts = static_cast<std::int32_t>(
                speculative_round_window(plan, static_cast<std::uint32_t>(batch)));
            if (round_drafts == 0) { continue; }
            const std::int32_t round_verify = round_drafts + 1;
            const std::int32_t aggregate    = batch * round_verify;
            WorkspaceLayoutBuilder target;
            matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
            target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                        GdnWorkspacePath::ReplayRecord, batch, round_verify, round_verify,
                        text_envelope);

            const auto mtp_decode_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t width) {
                const std::int32_t tokens = batch * width;
                auto core                 = layout.scope();
                mtp_stem(layout, tokens, false);
                (void)workspace::mtp_attention_projection(layout, config, tokens);
                scratch(layout, execution::mtp_projection_workspace_bytes(
                                    inputs.mtp->projection, *config.attention, tokens, tokens));
                (void)workspace::mtp_attention_results(layout, config, tokens);
                scratch(layout, dense_causal_bytes(config, plan.kv_storage, text_envelope, batch,
                                                   width, width, device_execution));
                (void)workspace::mtp_post_attention(layout, config, tokens);
                mtp_post_mixer(layout, tokens, tokens);
            };

            WorkspaceLayoutBuilder alignment;
            mtp_decode_core(alignment, round_verify);
            WorkspaceLayoutBuilder ar;
            mtp_decode_core(ar, 1);
            WorkspaceLayoutBuilder proposal;
            proposal_scratch(proposal, batch);
            const std::size_t batch_accept =
                ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                    inputs.public_tokens, round_drafts, round_drafts, batch, batch);
            out.mtp_round = std::max({out.mtp_round, finish(target), finish(alignment), finish(ar),
                                      finish(proposal), batch_accept});
        }
    }

    if (plan.features.masked_draft()) {
        {
            const auto* draft = inputs.draft_config;
            // The drafter's rounds are its chain wide; the target verifies side drafts beside it.
            const auto chain = static_cast<std::int32_t>(masked_draft_chain(plan));
            const auto dflash_context_capacity = [&](std::int32_t width, std::int32_t batch,
                                                     bool compact_input) {
                const auto tokens = width * batch;
                WorkspaceLayoutBuilder layout;
                if (compact_input) {
                    matrix(layout, DType::BF16,
                           dimension(config.hidden_size *
                                     std::uint64_t(draft->target_layer_ids.size())),
                           tokens);
                }
                if (draft->dflash2.has_value()) {
                    const auto local_width =
                        std::min(width, dimension(draft->sliding_window.value_or(0)));
                    (void)workspace::dflash_context(layout, config, *draft, local_width * batch);
                    linear_scratch(layout, inputs.draft->feature_projection, local_width * batch,
                                   local_width * batch);
                    scratch(layout, ops::context_kv_materialize_workspace_capacity_bytes(
                                        batch, local_width, local_width));
                    {
                        // The generic per-layer route of a drafter outside the fused Q8 profile.
                        auto layer = layout.scope();
                        (void)workspace::dflash_context_layer(layout, config, *draft,
                                                              local_width * batch);
                    }
                    return finish(layout);
                }
                (void)workspace::dflash_context(layout, config, *draft, tokens);
                linear_scratch(layout, inputs.draft->feature_projection, tokens, tokens);
                {
                    auto layer = layout.scope();
                    (void)workspace::dflash_context_layer(layout, config, *draft, tokens);
                }
                return finish(layout);
            };
            const auto dflash_proposal_capacity = [&](std::int32_t batch) {
                WorkspaceLayoutBuilder layout;
                const std::int32_t width  = chain + 1;
                const std::int32_t tokens = width * batch;
                matrix(layout, DType::BF16, dimension(config.hidden_size), tokens);
                if (draft->dflash2.has_value()) {
                    // Every layer's convolution projections in their stored formats (the
                    // decomposed routes of a format without fused kernels take more scratch).
                    std::size_t prepare_bytes = 0, attention_add = 0, mlp_add = 0;
                    for (const auto& block : inputs.draft->layers) {
                        for (const auto* conv : {&block.attention_conv, &block.mlp_conv}) {
                            prepare_bytes = std::max(
                                prepare_bytes,
                                ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                                    (*conv)->kernel_projection.weight.qtype, width, width, batch,
                                    batch, dimension(config.hidden_size)));
                        }
                        attention_add =
                            std::max(attention_add,
                                     ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                         block.output.weight.qtype,
                                         dimension(draft->attention.query_width()), width, width,
                                         batch, batch, dimension(config.hidden_size)));
                        mlp_add = std::max(
                            mlp_add,
                            ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                block.mlp.down.weight.qtype, dimension(draft->intermediate_size),
                                width, width, batch, batch, dimension(config.hidden_size)));
                    }
                    const auto prepare = [&] {
                        (void)workspace::dflash2_branch(layout, config, *draft, width, batch);
                        scratch(layout, prepare_bytes);
                    };
                    {
                        auto attention = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        for (const auto& block : inputs.draft->layers) {
                            scratch(layout, ops::segmented_projection_workspace_capacity_bytes(
                                                block.query_key_value_bank, tokens, tokens));
                        }
                        scratch(layout, ops::sliding_window_attention_workspace_capacity_bytes(
                                            {dimension(draft->attention.head_dim),
                                             dimension(draft->attention.num_attention_heads),
                                             dimension(draft->attention.num_key_value_heads)},
                                            dimension(draft->sliding_window.value_or(0)),
                                            {0, plan.capacity}, width, width, batch));
                        scratch(layout, attention_add);
                    }
                    {
                        auto mlp = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->intermediate_size), tokens);
                        for (const auto& block : inputs.draft->layers) {
                            const auto& p = block.mlp.gate_up;
                            scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                                p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                tokens, tokens));
                        }
                        scratch(layout, mlp_add);
                    }
                    const auto mask_columns = chain * batch;
                    matrix(layout, DType::BF16, dimension(config.hidden_size), mask_columns);
                    matrix(layout, DType::FP32, dimension(draft->dflash2->selector_top_k),
                           mask_columns);
                    const auto& head = plan.proposal_head == ProposalHead::Optimized
                                           ? inputs.proposal->head
                                           : inputs.draft->output_head;
                    scratch(layout, ops::linear_topk_workspace_capacity_bytes(
                                        head.weight.qtype, head.weight.n, head.weight.k,
                                        mask_columns, mask_columns));
                    matrix(layout, DType::BF16, dimension(draft->dflash2->selector_rank),
                           mask_columns);
                    linear_scratch(layout, inputs.draft->selector->hidden_projection, mask_columns,
                                   mask_columns);
                    scratch(layout, ops::candidate_selector_path_workspace_capacity_bytes(
                                        chain, chain, batch, batch));
                    return finish(layout);
                }
                {
                    auto attention = layout.scope();
                    (void)workspace::dflash_attention(layout, config, *draft, tokens);
                    scratch(layout,
                            std::max(ops::sliding_window_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         dimension(draft->sliding_window.value_or(0)),
                                         {0, plan.capacity}, width, width, batch),
                                     draft->fold_window != 0
                                         ? ops::context_fold_attention_workspace_capacity_bytes(
                                               {dimension(draft->attention.head_dim),
                                                dimension(draft->attention.num_attention_heads),
                                                dimension(draft->attention.num_key_value_heads)},
                                               {0, plan.capacity}, dimension(draft->fold_window),
                                               width, width, batch)
                                         : ops::context_softmax_attention_workspace_capacity_bytes(
                                               {dimension(draft->attention.head_dim),
                                                dimension(draft->attention.num_attention_heads),
                                                dimension(draft->attention.num_key_value_heads)},
                                               {0, plan.capacity}, width, width, batch)));
                    for (const auto& block : inputs.draft->layers) {
                        add_scratch(layout, block.output, tokens, tokens);
                        // Q/K/V not one RowSplit Q8 parent: the generic bank (draft.cpp).
                        if (!execution::fused_q8_weight(block.query_key_value.weight)) {
                            scratch(layout, ops::segmented_projection_workspace_capacity_bytes(
                                                block.query_key_value_bank, tokens, tokens));
                        }
                    }
                }
                {
                    auto mlp = layout.scope();
                    (void)workspace::dflash_mlp(layout, config, *draft, tokens);
                    for (const auto& block : inputs.draft->layers) {
                        const auto& p = block.mlp.gate_up;
                        scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                            p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                            tokens, tokens));
                    }
                    for (const auto& block : inputs.draft->layers) {
                        add_scratch(layout, block.mlp.down, tokens, tokens);
                    }
                }
                matrix(layout, DType::BF16, dimension(config.hidden_size), chain * batch);
                matrix(layout, DType::BF16, dimension(config.hidden_size), chain * batch);
                if (plan.proposal_head == ProposalHead::Optimized) {
                    matrix(layout, DType::BF16, dimension(inputs.proposal->rows), chain * batch);
                } else {
                    matrix(layout, DType::BF16, dimension(config.vocab_size), chain * batch);
                }
                const auto& head = plan.proposal_head == ProposalHead::Optimized
                                       ? inputs.proposal->head
                                       : inputs.draft->output_head;
                linear_scratch(layout, head, chain * batch, chain * batch);
                return finish(layout);
            };

            out.dflash_context = dflash_context_capacity(chunk, 1, false);
            for (std::int32_t batch = 1;
                 batch <= static_cast<std::int32_t>(speculative_round_batches(plan)); ++batch) {
                const auto rows = static_cast<std::uint32_t>(batch);
                const auto round_drafts =
                    static_cast<std::int32_t>(speculative_round_window(plan, rows));
                if (round_drafts == 0) { continue; }
                const std::int32_t round_verify = round_drafts + 1;
                const std::int32_t aggregate    = round_verify * batch;
                WorkspaceLayoutBuilder target;
                matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
                target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                            GdnWorkspacePath::ReplayRecord, batch, round_verify, round_verify,
                            text_envelope);
                const std::size_t accept =
                    draft->dflash2.has_value() && !plan.side_drafts
                        ? ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                              inputs.public_tokens, {false}, round_drafts, round_drafts, batch,
                              batch)
                        : ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                              inputs.public_tokens, round_drafts, round_drafts, batch, batch);
                const std::size_t proposal = dflash_proposal_capacity(batch);
                // A row that ends appends every column its round may have brought.
                std::size_t append = 0;
                for (const std::uint32_t columns : launched_widths(plan, rows)) {
                    append = std::max(append, dflash_context_capacity(
                                                  static_cast<std::int32_t>(columns), batch, true));
                }
                out.dflash_round_append    = std::max(out.dflash_round_append, append);
                out.dflash_round =
                    std::max({out.dflash_round, finish(target), accept, append, proposal});
            }
        }
    }

    out.general_capacity =
        std::max({out.text_prefill, out.ordinary_round, out.mtp_prefill, out.mtp_round,
                  out.dflash_context, out.dflash_round, out.causal_score});
    // A Vision start adds its encoder's region above this (qwen3_5_workspace_plan).
    out.capacity = out.general_capacity;
    return out;
}

} // namespace ninferno::models::qwen3_5::detail
