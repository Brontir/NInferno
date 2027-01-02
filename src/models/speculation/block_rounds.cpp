// The rounds of a DFlash drafter under the Program: the drafter's state, its context append, its
// block pass and the round around them. The math is DFlashRound's (models/speculation/
// dflash_round.cu, one sequence under ninferno-dense) over the Program's batched state: the
// drafter's sliding layers keep their keys and values in fixed rings of each sequence's state
// image, its full layers in a paged pool of their own, and the committed target features of each
// lane wait in the pending buffer until the next round appends them.

#include "models/speculation/block_rounds.h"

#include "core/nvtx.h"
#include "models/qwen3_5/program/graph_execution.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/speculative/draft_chain.h"
#include "ninferno/ops/argmax.h"
#include "ninferno/ops/candidate_selector.h"
#include "ninferno/ops/dense_fused.h"
#include "ninferno/ops/dynamic_grouped_conv.h"
#include "ninferno/ops/gemma4_attention.h"
#include "ninferno/ops/embedding.h"
#include "ninferno/ops/kv_cache_append.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/linear_add.h"
#include "ninferno/ops/logit_softcap.h"
#include "ninferno/ops/logits_top16.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/prepare_ragged_prefix.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/scalar.h"
#include "ninferno/ops/scatter.h"
#include "ninferno/ops/silu_mul.h"
#include "ninferno/ops/sliding_window_attention.h"
#include "ninferno/ops/softmax_attention.h"
#include "ninferno/ops/speculative_round.h"
#include "ninferno/ops/suppress_tokens.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninferno::models::speculation {
namespace {

constexpr std::size_t kAlign = 256;

// An arena allocation of `elements` values of `bytes` each, with its alignment.
std::size_t carved(std::int64_t elements, std::size_t bytes = 2) {
    return static_cast<std::size_t>(elements) * bytes + kAlign;
}

// One drafter projection under the policy its loader prepared (BF16 activations, A8 where the
// format verifies a draft block on R8: ops::drafter_linear_policy).
void project(WorkspaceArena& work, const Tensor& x, const Projection& p, Tensor& out,
             cudaStream_t stream) {
    auto scope = work.scope();
    ops::linear(x, p.weight, out, p.policy, work, stream);
}

// sum += the projection of x, rounded to BF16 once (the accumulator is the GEMM's).
void project_add(WorkspaceArena& work, const Tensor& x, const Projection& p, Tensor& sum,
                 cudaStream_t stream) {
    auto scope = work.scope();
    ops::linear_add(x, p.weight, sum, p.policy, work, stream);
}

// A split projection's slice, stored (the first tap) or added (the others).
// DFlash2's dynamic convolution around a sublayer (ops/dynamic_grouped_conv.h): `prepared` takes
// the normed residual mixed with its previous block position; the returned finish coefficients
// [G, 2, block, batch] carry the convolution of the sublayer's output into the residual.
Tensor conv_prepare(WorkspaceArena& work, const Tensor& residual, const Tensor& norm, float eps,
                    const DFlashLayer::DynamicConv& conv, std::int32_t block, std::int32_t batch,
                    Tensor& prepared, cudaStream_t stream) {
    const std::int32_t h      = residual.ne[0];
    const std::int32_t groups = h / 16; // conv_group_size 16 (check_drafter)
    Tensor delta              = work.alloc(DType::BF16, {groups, 2, block, batch});
    Tensor out                = prepared.view({h, block, batch});
    auto scope                = work.scope();
    WorkspaceArena scratch(
        work.alloc_bytes(ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
            conv.kernel_projection.weight.qtype, block, block, batch, batch, h)));
    ops::rmsnorm_dynamic_grouped_conv_prepare(residual.view({h, block, batch}), norm, eps,
                                              conv.base_kernel, conv.kernel_projection.weight, out,
                                              delta, scratch, stream);
    return delta;
}

void conv_finish(WorkspaceArena& work, const Tensor& input, const Projection& projection,
                 const DFlashLayer::DynamicConv& conv, const Tensor& delta, Tensor& residual,
                 std::int32_t block, std::int32_t batch, cudaStream_t stream) {
    const std::int32_t h = residual.ne[0];
    Tensor sum           = residual.view({h, block, batch});
    auto scope           = work.scope();
    WorkspaceArena scratch(
        work.alloc_bytes(ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
            projection.weight.qtype, input.ne[0], block, block, batch, batch, h)));
    ops::linear_dynamic_grouped_conv_add(input, projection.weight, conv.base_kernel, delta, sum,
                                         scratch, stream);
}

std::size_t slice_bytes(const Projection& p, std::int32_t tokens) {
    return std::max(ops::linear_workspace_capacity_bytes(p, 1, tokens),
                    ops::linear_add_workspace_capacity_bytes(p, 1, tokens));
}

} // namespace

BlockTarget::EmbeddingNorm BlockTarget::draft_embedding_norm() const { return {}; }

bool BlockTarget::places_taps(std::int32_t) const { return false; }

void BlockTarget::move_columns(program::DFlashBatchContext&, const Tensor&, const Tensor&,
                               const Tensor&, const Tensor&) const {
    throw std::logic_error("this target's rounds verify no side drafts");
}

DrafterStateShape drafter_state_shape(const DFlashConfig& config, std::int32_t feature_rows,
                                      std::int32_t prefill_feature_rows) {
    DrafterStateShape out{.window               = static_cast<std::uint32_t>(config.sliding_window),
                          .kv_heads             = config.kv_heads,
                          .head_dim             = config.head_dim,
                          .feature_rows         = feature_rows,
                          .prefill_feature_rows = prefill_feature_rows};
    for (const std::int32_t window : config.windows) {
        ++(window == 0 ? out.full_layers : out.local_layers);
    }
    return out;
}

BlockRounds::BlockRounds(const DFlashDrafter& drafter, const BlockTarget& target,
                         const BlockShape& shape)
    : drafter_(drafter), target_(target), shape_(shape),
      feature_rows_(drafter.weights().feature_projection.weight.k) {
    check();
    const DFlashConfig& dc = drafter_.config();
    tap_slots_.assign(static_cast<std::size_t>(shape_.places), -1);
    for (std::size_t i = 0; i < dc.taps.size(); ++i) {
        tap_slots_[static_cast<std::size_t>(dc.taps[i])] = static_cast<std::int32_t>(i);
    }
    for (const std::int32_t slot : tap_slots_) {
        if (slot >= 0) { tap_order_.push_back(slot); }
    }
    split_features_ = !drafter_.weights().feature_slices.empty();
    for (const std::int32_t window : dc.windows) {
        std::uint32_t& count = window == 0 ? drafter_full_layers_ : drafter_local_layers_;
        drafter_index_.push_back(count++);
    }
}

SpeculativeBackend BlockRounds::backend() const noexcept {
    return drafter_.config().dflash2 ? SpeculativeBackend::DFlash2 : SpeculativeBackend::DFlash;
}

void BlockRounds::validate(const SpeculativeOptions& options) const {
    // A round verifies at most the drafts one block holds.
    const auto deepest = static_cast<std::uint32_t>(drafter_.config().block_size - 1);
    const auto within  = [&](std::uint32_t k) { return k <= deepest; };
    if (!within(options.draft_tokens) || !std::all_of(options.request_draft_tokens.begin(),
                                                      options.request_draft_tokens.end(), within)) {
        throw std::invalid_argument("DFlash draft window exceeds the drafter's block (at most " +
                                    std::to_string(deepest) + " drafts)");
    }
    if (options.proposal_head != ProposalHead::Full) {
        throw std::invalid_argument("a DFlash drafter scores with the target's own head");
    }
}

void BlockRounds::append_prefill(program::PrefillContext& state, const Tensor& features,
                                 const Tensor& positions) const {
    program::ExecutionCore& core = state.execution;
    if (state.dflash == nullptr || !core.io.dflash_prefill) {
        throw std::logic_error("DFlash prefill controls are unavailable");
    }
    // The chunk's own bindings, as the target's: its StateImage slot (a checkpoint may have forked
    // it) and its drafter KV row (decode may have used another compact row). The Program sets them
    // per chunk in the context; the decode frame is not prefill's. From pageable memory: staged
    // before the copy returns, whatever the stream still runs.
    const std::int32_t t = features.ne[1];
    const qwen3_5::DFlashPrefillIngress ingress{
        .append_count           = t,
        .state_destination_slot = state.state_destination_slot,
        .full_kv_table_row      = state.dflash_kv_table_row,
    };
    auto& frame = *core.io.dflash_prefill;
    CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &ingress, sizeof(ingress),
                               cudaMemcpyHostToDevice, core.device.stream));
    const auto exact = static_cast<std::uint32_t>(t);
    append_context(core, *state.dflash, features.view({prefill_feature_rows(), t, 1}),
                   positions.view({t, 1}), frame.append_count, frame.state_destination_slot,
                   frame.full_kv_table_row, {exact, exact}, split_features_);
}

ops::DenseQkvPrepare BlockRounds::qkv_prepare(const DFlashLayer& weights,
                                              const Tensor& positions) const {
    const DFlashConfig& dc = drafter_.config();
    ops::DenseQkvPrepare prep;
    prep.k_bias       = weights.key_bias;
    prep.v_bias       = weights.value_bias;
    prep.qk_norm      = ops::QkNorm::Head;
    prep.k_norm       = weights.key_norm;
    prep.eps          = dc.rms_norm_eps;
    prep.inv_freq     = drafter_.weights().rope_inv_freq;
    prep.rotary_dim   = dc.head_dim;
    prep.rotary_scale = dc.rope_attention_scaling;
    prep.positions    = positions;
    return prep;
}

void BlockRounds::prepare_keys_values(const DFlashLayer& weights, const Tensor& key_src,
                                      const Tensor& value_src, const Tensor& positions, Tensor key,
                                      Tensor value, cudaStream_t stream) const {
    ops::DenseQkvPrepare prep = qkv_prepare(weights, positions);
    prep.k_src                = key_src;
    prep.v_src                = value_src;
    prep.k_out                = key;
    prep.v_out                = value;
    ops::dense_qkv_prepare(prep, stream);
}

void BlockRounds::check() const {
    const DFlashConfig& dc = drafter_.config();
    if (dc.hidden_size != shape_.hidden || dc.vocab_size != shape_.logits ||
        dc.target_layers != shape_.layers ||
        drafter_.weights().feature_projection.weight.k !=
            static_cast<std::int64_t>(dc.taps.size()) * shape_.hidden) {
        throw std::invalid_argument("dflash: the drafter does not pair with this target");
    }
    std::vector<bool> tapped(static_cast<std::size_t>(shape_.places), false);
    for (const std::int32_t tap : dc.taps) {
        if (tap < 0 || tap >= shape_.places || tapped[static_cast<std::size_t>(tap)]) {
            throw std::invalid_argument("dflash: the drafter's tapped layers are not distinct "
                                        "layers of this target");
        }
        tapped[static_cast<std::size_t>(tap)] = true;
    }
    if (dc.block_size < 2 ||
        dc.block_size > static_cast<std::int32_t>(qwen3_5::kDFlashDecodeMaximumWidth)) {
        throw std::invalid_argument("dflash: the Program's round holds a block of 2 to " +
                                    std::to_string(qwen3_5::kDFlashDecodeMaximumWidth) +
                                    " columns; this drafter's is " + std::to_string(dc.block_size));
    }
    // DFlash2 runs on the Ops' registered domain: kernel 2, groups of 16 channels, a rank-256
    // selector over the head's sixteen best tokens (ops/dynamic_grouped_conv.h,
    // ops/candidate_selector.h).
    if (dc.dflash2 && (dc.dflash2->conv_kernel_size != 2 || dc.dflash2->conv_group_size != 16 ||
                       dc.dflash2->selector_rank != 256 || dc.dflash2->selector_top_k != 16)) {
        throw std::invalid_argument("dflash2: the Program's Ops take conv kernel 2, group 16, "
                                    "selector rank 256 and top 16");
    }
    const bool sliding =
        std::any_of(dc.windows.begin(), dc.windows.end(), [](std::int32_t w) { return w != 0; });
    if (sliding && !dc.sliding_block) {
        throw std::invalid_argument("dflash: the Program's sliding drafter attention is the block "
                                    "mask; this drafter's sliding layers are causal in the block");
    }
    // The drafter's attention runs on the profiles the Program's Ops register: D=128 with 32
    // query and 8 key/value heads, or D=64 with 64 and 8 (gpt-oss's drafter, whose layers read
    // their trained window, #564), a sliding layer's window 2048 or 4096, and a batch of at most
    // 8 rows.
    static_assert(kMaximumConcurrency <= 8, "the drafter's attention Ops take at most 8 rows");
    const bool window = !sliding || dc.sliding_window == 2048 || dc.sliding_window == 4096;
    const bool d128   = dc.head_dim == 128 && dc.query_heads == 32 && dc.kv_heads == 8 && window;
    const bool d64    = dc.head_dim == 64 && dc.query_heads == 64 && dc.kv_heads == 8 && window;
    if (!d128 && !d64) {
        throw std::invalid_argument(
            "dflash: the Program's drafter attention runs D=128 with 32 query and 8 key/value "
            "heads, or D=64 with 64 and 8, sliding windows 2048 or 4096; this drafter has D=" +
            std::to_string(dc.head_dim) + ", " + std::to_string(dc.query_heads) + " query and " +
            std::to_string(dc.kv_heads) + " key/value heads, window " +
            std::to_string(dc.sliding_window));
    }
}

void BlockRounds::workspace(const SequencePlanImpl& plan, WorkspacePlan& out) const {
    const auto chunk   = static_cast<std::int32_t>(std::min(plan.prefill_chunk, plan.capacity));
    const auto context = static_cast<std::int32_t>(plan.capacity);
    // A prefill chunk's append follows its forward, beside the chunk's ids, positions and rows.
    out.dflash_context = context_bytes(chunk, 1, false) + 2 * carved(chunk, 4) + carved(2, 4);
    out.dflash_round   = 0;
    for (std::int32_t batch = 1;
         batch <= static_cast<std::int32_t>(qwen3_5::detail::speculative_round_batches(plan));
         ++batch) {
        // The round's phases each start from an empty arena: the append of the compacted
        // features, the block pass, the verify (its tapped features and the target's call), and
        // the accept.
        const auto rows = static_cast<std::uint32_t>(batch);
        const auto window =
            static_cast<std::int32_t>(qwen3_5::detail::speculative_round_window(plan, rows));
        if (window == 0) { continue; }
        // The drafter's chain; a copy alone is a wider window without one.
        const auto chain           = static_cast<std::int32_t>(std::min(
            static_cast<std::uint32_t>(window), qwen3_5::detail::masked_draft_chain(plan)));
        const std::int32_t columns = (window + 1) * batch;
        const std::size_t verify =
            (target_.places_taps(columns) ? 0 : carved(std::int64_t(feature_rows_) * columns)) +
            target_.verify_bytes(context, columns);
        const std::size_t accept = ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
            shape_.public_tokens, 1, window, batch, batch);
        // A row that ends appends every column its round may have brought.
        std::size_t append = 0;
        for (const std::uint32_t width : qwen3_5::detail::launched_widths(plan, rows)) {
            append = std::max(append, context_bytes(static_cast<std::int32_t>(width), batch, true));
        }
        const std::size_t proposal = proposal_bytes(plan.capacity, chain, batch);
        out.dflash_round_append    = std::max(out.dflash_round_append, append);
        out.dflash_round           = std::max({out.dflash_round, append, proposal, verify, accept});
    }
}

std::size_t BlockRounds::context_bytes(std::int32_t width, std::int32_t batch,
                                       bool compact_input) const {
    const DFlashConfig& dc     = drafter_.config();
    const DFlashWeights& dw    = drafter_.weights();
    const std::int32_t columns = width * batch;
    const std::int64_t h       = dc.hidden_size;
    const std::int64_t kv_rows = std::int64_t(dc.kv_heads) * dc.head_dim;
    std::size_t bytes          = compact_input ? carved(std::int64_t(feature_rows_) * columns) : 0;
    bytes += 2 * carved(h * columns);       // the projected and the normed context
    bytes += 4 * carved(kv_rows * columns); // one layer's projected key and value, key and value
    std::size_t op = 0;
    if (!split_features_) {
        op = ops::linear_workspace_capacity_bytes(dw.feature_projection, 1, columns);
    } else if (compact_input) {
        // Also cover an explicit append from interleaved features. Only that path still
        // needs a tap's worth of contiguous scratch.
        bytes += carved(h * columns);
        op = slice_bytes(dw.feature_slices.front(), columns);
    }
    if (dw.context_kv) {
        bytes += carved(2 * kv_rows * dc.layers * columns);
        op = std::max(op, ops::linear_workspace_capacity_bytes(*dw.context_kv, 1, columns));
    } else {
        for (const auto& layer : dw.layers) {
            op = std::max({op, ops::linear_workspace_capacity_bytes(layer.context_key, 1, columns),
                           ops::linear_workspace_capacity_bytes(layer.context_value, 1, columns)});
        }
    }
    return bytes + op;
}

std::size_t BlockRounds::proposal_bytes(std::uint32_t capacity, std::int32_t drafts,
                                        std::int32_t batch) const {
    const DFlashConfig& dc     = drafter_.config();
    const DFlashWeights& dw    = drafter_.weights();
    const std::int32_t block   = dc.block_size;
    const std::int32_t columns = block * batch;
    const std::int32_t drafted = drafts * batch;
    const std::int64_t h       = dc.hidden_size;
    const std::int64_t q_rows  = std::int64_t(dc.query_heads) * dc.head_dim;
    const std::int64_t kv_rows = std::int64_t(dc.kv_heads) * dc.head_dim;
    const std::int64_t inter   = dc.intermediate_size;
    // The block's valid columns, ids and positions, its residual stream and its normed input.
    const std::size_t base = carved(batch, 4) + 2 * carved(columns, 4) + 2 * carved(h * columns);
    // Projected q/k/v, prepared q/k/v, the attention context and the branch.
    std::size_t attention =
        3 * carved(q_rows * columns) + 4 * carved(kv_rows * columns) + carved(h * columns);
    std::size_t mlp  = carved(h * columns) + 3 * carved(inter * columns);
    std::size_t tail = 2 * carved(h * drafted) + carved(std::int64_t(shape_.logits) * drafted);
    std::size_t op   = 0;
    if (!dc.dflash2) { // program::block_drafts
        tail += 2 * carved(std::int64_t(ops::kDraftChoices) * drafted, 4);
        op = ops::draft_choices_workspace_bytes(shape_.public_tokens, drafted);
    } else {
        // Each sublayer's convolution: the prepared input and its finish coefficients; the tail's
        // candidates and their scores, the selector's projection, and the Ops' own scratch.
        const std::int64_t groups = h / dc.dflash2->conv_group_size;
        const std::size_t conv    = carved(h * columns) + carved(groups * 2 * columns);
        attention += conv;
        mlp += conv;
        // The candidates and proposal q live in the round frame; the scores here.
        tail += carved(16 * std::int64_t(drafted), 4) +
                carved(std::int64_t(dc.dflash2->selector_rank) * drafted);
        for (const auto& layer : dw.layers) {
            for (const auto* branch : {&*layer.attention_conv, &*layer.mlp_conv}) {
                op =
                    std::max(op, ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                                     branch->kernel_projection.weight.qtype, block, block, batch,
                                     batch, static_cast<std::int32_t>(h)));
            }
            op = std::max({op,
                           ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                               layer.output.weight.qtype, static_cast<std::int32_t>(q_rows), block,
                               block, batch, batch, static_cast<std::int32_t>(h)),
                           ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                               layer.down.weight.qtype, static_cast<std::int32_t>(inter), block,
                               block, batch, batch, static_cast<std::int32_t>(h))});
        }
        op = std::max(
            {op, ops::linear_workspace_capacity_bytes(dw.selector->hidden_projection, 1, drafted),
             ops::candidate_selector_path_workspace_capacity_bytes(drafts, drafts, batch, batch)});
    }
    const ops::AttentionHeadGeometry geometry{dc.head_dim, dc.query_heads, dc.kv_heads};
    if (drafter_local_layers_ != 0) {
        op = ops::sliding_window_attention_workspace_capacity_bytes(
            geometry, static_cast<std::uint32_t>(dc.sliding_window), {0, capacity}, block, block,
            batch);
    }
    if (drafter_full_layers_ != 0) {
        op = std::max(op, ops::context_softmax_attention_workspace_capacity_bytes(
                              geometry, {0, capacity}, block, block, batch));
        if (dc.full_window > 0) {
            op = std::max(op, ops::context_window_attention_workspace_capacity_bytes(
                                  geometry, {0, capacity}, dc.full_window, block, block, batch));
        }
    }
    for (const auto& layer : dw.layers) {
        if (layer.qkv) {
            op = std::max(op, ops::linear_workspace_capacity_bytes(*layer.qkv, 1, columns));
        } else {
            op = std::max({op, ops::linear_workspace_capacity_bytes(layer.query, 1, columns),
                           ops::linear_workspace_capacity_bytes(layer.key, 1, columns),
                           ops::linear_workspace_capacity_bytes(layer.value, 1, columns)});
        }
        if (layer.gate_up) {
            op = std::max(op, ops::linear_workspace_capacity_bytes(*layer.gate_up, 1, columns));
        } else {
            op = std::max({op, ops::linear_workspace_capacity_bytes(layer.gate, 1, columns),
                           ops::linear_workspace_capacity_bytes(layer.up, 1, columns)});
        }
        op = std::max({op, ops::linear_workspace_capacity_bytes(layer.output, 1, columns),
                       ops::linear_workspace_capacity_bytes(layer.down, 1, columns)});
    }
    const Projection& head = target_.draft_head();
    op                     = std::max(op, ops::linear_workspace_capacity_bytes(head, 1, drafted));
    return base + std::max({attention, mlp, tail}) + op;
}

FeatureTap BlockRounds::feature_tap(const Tensor& sink) const {
    return FeatureTap{.slots = tap_slots_, .sink = sink};
}

FeatureTap BlockRounds::prefill_tap(const Tensor& sink, WorkspaceArena& work,
                                    cudaStream_t stream) const {
    FeatureTap tap = feature_tap(sink);
    if (!split_features_) { return tap; }
    const std::int32_t first = tap_order_.front();
    tap.project = [this, sink, &work, stream, first](std::int32_t slot, const Tensor& x) {
        const auto& slices      = drafter_.weights().feature_slices;
        const Projection& slice = slices[static_cast<std::size_t>(slot)];
        Tensor sum              = sink;
        if (slot == first) {
            project(work, x, slice, sum, stream);
        } else {
            project_add(work, x, slice, sum, stream);
        }
    };
    return tap;
}

std::int32_t BlockRounds::prefill_feature_rows() const {
    return split_features_ ? shape_.hidden : feature_rows_;
}

std::size_t BlockRounds::prefill_tap_bytes(std::int32_t chunk) const {
    if (!split_features_) { return 0; }
    return slice_bytes(drafter_.weights().feature_slices.front(), chunk);
}

void BlockRounds::project_features(WorkspaceArena& work, const Tensor& features, Tensor& out,
                                   cudaStream_t stream) const {
    const auto& slices         = drafter_.weights().feature_slices;
    const std::int32_t h       = shape_.hidden;
    const std::int32_t columns = out.ne[1];
    const bool planar          = features.ne[3] > 1;
    auto scope                 = work.scope();
    Tensor rows;
    if (!planar) rows = work.alloc(DType::BF16, {h, columns});
    for (const std::int32_t slot : tap_order_) {
        const Projection& slice = slices[static_cast<std::size_t>(slot)];
        if (planar) {
            rows = features.slice(3, slot, 1).view({h, columns});
        } else {
            ops::copy_bf16_rows(features.slice(0, slot * h, h), rows, stream);
        }
        if (slot == tap_order_.front()) {
            project(work, rows, slice, out, stream);
        } else {
            project_add(work, rows, slice, out, stream);
        }
    }
}

void BlockRounds::append_context(program::ExecutionCore& core, DFlashPersistentState& dflash,
                                 const Tensor& features, const Tensor& positions,
                                 const Tensor& commit_counts, const Tensor& lanes,
                                 const Tensor& table_rows,
                                 ops::KVCacheAppendPrefixExecutionEnvelope envelope,
                                 bool projected) const {
    const DFlashConfig& dc     = drafter_.config();
    const DFlashWeights& dw    = drafter_.weights();
    WorkspaceArena& work       = core.work;
    const cudaStream_t s       = core.device.stream;
    const std::int32_t width   = features.ne[1];
    const std::int32_t batch   = features.ne[2];
    const std::int32_t kv_rows = dc.kv_heads * dc.head_dim;
    nvtx::ScopedRange range(nvtx::Name::DFlashContextAppend, nvtx::Category::DFlash,
                            static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(batch));
    const bool planar = features.ne[3] > 1;
    if (width <= 0 || batch <= 0 || features.dtype != DType::BF16 ||
        features.ne[0] != (projected || planar ? shape_.hidden : feature_rows_) ||
        (projected && batch != 1) ||
        (planar && (projected || !split_features_ || width > dc.sliding_window ||
                    features.ne[3] != static_cast<std::int32_t>(dc.taps.size()))) ||
        !features.is_contiguous() || positions.dtype != DType::I32 || positions.ne[0] != width ||
        positions.ne[1] != batch || !positions.is_contiguous() ||
        commit_counts.dtype != DType::I32 || commit_counts.ne[0] != batch ||
        lanes.dtype != DType::I32 || lanes.ne[0] != batch || table_rows.dtype != DType::I32 ||
        table_rows.ne[0] != batch) {
        throw std::invalid_argument("DFlash context append inputs are invalid");
    }
    // A single sequence's append wider than the rings (a long prefill chunk) commits only its last
    // window columns to them, at their own positions; the full layers take every column.
    const std::int32_t window = dc.sliding_window;
    const bool oversized      = drafter_local_layers_ != 0 && batch == 1 && width > window;
    if (oversized && (envelope.min_count != static_cast<std::uint32_t>(width) ||
                      envelope.max_count != static_cast<std::uint32_t>(width))) {
        throw std::invalid_argument(
            "DFlash oversized local append requires an exact full-prefix commit");
    }
    const std::int32_t skipped = oversized ? width - window : 0;
    Tensor local_counts        = commit_counts;
    auto local_envelope        = envelope;
    if (oversized) {
        if (!core.io.dflash_prefill) {
            throw std::logic_error("DFlash prefill count storage is unavailable");
        }
        local_counts = core.io.dflash_prefill->local_append_count;
        ops::set_i32_scalar(local_counts, window, s);
        local_envelope = {static_cast<std::uint32_t>(window), static_cast<std::uint32_t>(window)};
    }

    // The context of every column some layer keeps: context_norm(feature_projection(features)).
    const std::int32_t first   = drafter_full_layers_ == 0 ? skipped : 0;
    const std::int32_t kept    = width - first;
    const std::int32_t columns = kept * batch;
    const Tensor input =
        planar ? features : features.slice(1, first, kept).view({features.ne[0], columns});
    Tensor projection;
    if (projected) {
        projection = input;
    } else {
        projection = work.alloc(DType::BF16, {dc.hidden_size, columns});
        if (split_features_) {
            project_features(work, input, projection, s);
        } else {
            project(work, input, dw.feature_projection, projection, s);
        }
    }
    Tensor context = work.alloc(DType::BF16, {dc.hidden_size, columns});
    ops::rmsnorm(projection, dw.context_norm, dc.rms_norm_eps, false, context, s);
    // Every layer's keys and values in one projection when the artifact packed them, rows
    // [k0; v0; k1; v1; ...].
    Tensor packed;
    if (dw.context_kv) {
        packed = work.alloc(DType::BF16, {2 * kv_rows * dc.layers, columns});
        project(work, context, *dw.context_kv, packed, s);
        // A packed projection makes every layer available at once. Oversized
        // appends do not share positions or counts between local and full layers.
        if (!oversized && columns <= 128 && dc.layers >= 2 &&
            dc.layers <= ops::kMaxProjectedPrefixLayers) {
            std::array<ops::KVCachePrefixLayer, ops::kMaxProjectedPrefixLayers> layers;
            bool bf16 = true;
            for (int i = 0; i < dc.layers; ++i) {
                const auto& w    = dw.layers[i];
                auto& layer      = layers[i];
                layer.source     = {packed.slice(0, 2 * i * kv_rows, kv_rows),
                                    packed.slice(0, (2 * i + 1) * kv_rows, kv_rows),
                                    w.key_bias,
                                    w.value_bias,
                                    w.key_norm,
                                    dw.rope_inv_freq,
                                    dc.rms_norm_eps,
                                    dc.rope_attention_scaling};
                const auto index = drafter_index_[i];
                if (dc.windows[i] != 0) {
                    const auto ring = dflash.local_layer(index);
                    bf16 &= !ring.int8;
                    layer.cache = ring;
                } else {
                    const auto paged = dflash.full_batch_layer(index);
                    bf16 &= paged.storage == KvCacheStorage::BFloat16;
                    layer.cache = paged;
                }
            }
            if (bf16) {
                ops::kv_cache_append_prefix(std::span(layers).first(dc.layers), positions,
                                            commit_counts, lanes, table_rows, envelope, s);
                return;
            }
        }
    }
    for (std::int32_t layer = 0; layer < dc.layers; ++layer) {
        auto scope          = work.scope();
        const auto& weights = dw.layers[static_cast<std::size_t>(layer)];
        const bool local    = dc.windows[static_cast<std::size_t>(layer)] != 0;
        // A local layer of an oversized append reads the last window columns (batch 1).
        const std::int32_t offset        = local ? skipped : 0;
        const std::int32_t layer_width   = width - offset;
        const std::int32_t layer_columns = layer_width * batch;
        // The projected keys and values: row slices of the packed projection, or their own.
        Tensor key_src, value_src;
        if (dw.context_kv) {
            const Tensor source = packed.slice(1, offset - first, layer_columns);
            key_src             = source.slice(0, 2 * layer * kv_rows, kv_rows);
            value_src           = source.slice(0, (2 * layer + 1) * kv_rows, kv_rows);
        } else {
            const Tensor source = context.slice(1, offset - first, layer_columns);
            key_src             = work.alloc(DType::BF16, {kv_rows, layer_columns});
            value_src           = work.alloc(DType::BF16, {kv_rows, layer_columns});
            project(work, source, weights.context_key, key_src, s);
            project(work, source, weights.context_value, value_src, s);
        }
        // Bias, the per-head key norm and the rotation, in one pass (no queries).
        const Tensor layer_positions = positions.slice(0, offset, layer_width);
        const std::uint32_t index    = drafter_index_[static_cast<std::size_t>(layer)];
        // The short BF16 prefix writer transforms each committed head in registers.
        // Longer prefills and quantized caches retain their two-stage paths.
        if (layer_columns <= 128 &&
            (local ? !dflash.local_layer(index).int8
                   : dflash.full_batch_layer(index).storage == KvCacheStorage::BFloat16)) {
            const ops::KVCachePrefixProjection source{
                key_src,          value_src,        weights.key_bias, weights.value_bias,
                weights.key_norm, dw.rope_inv_freq, dc.rms_norm_eps,  dc.rope_attention_scaling};
            if (local) {
                ops::kv_cache_append_prefix(source, layer_positions, local_counts, lanes,
                                            local_envelope, dflash.local_layer(index), s);
            } else {
                ops::kv_cache_append_prefix(source, layer_positions, commit_counts, table_rows,
                                            envelope, dflash.full_batch_layer(index), s);
            }
            continue;
        }
        Tensor value = work.alloc(DType::BF16, {dc.head_dim, dc.kv_heads, layer_width, batch});
        Tensor key   = work.alloc(DType::BF16, {dc.head_dim, dc.kv_heads, layer_width, batch});
        prepare_keys_values(weights, key_src, value_src, layer_positions.view({layer_columns}),
                            key.view({dc.head_dim, dc.kv_heads, layer_columns}),
                            value.view({dc.head_dim, dc.kv_heads, layer_columns}), s);
        if (local) {
            ops::kv_cache_append_prefix(key, value, layer_positions, local_counts, lanes,
                                        local_envelope, dflash.local_layer(index), s);
        } else {
            ops::kv_cache_append_prefix(key, value, layer_positions, commit_counts, table_rows,
                                        envelope, dflash.full_batch_layer(index), s);
        }
    }
}

void BlockRounds::propose(program::DFlashBatchContext& state, std::int32_t batch_size,
                          std::uint32_t k, program::DFlashEnvelopes envelopes) const {
    const DFlashConfig& dc            = drafter_.config();
    const DFlashWeights& dw           = drafter_.weights();
    program::ExecutionCore& core      = state.execution;
    WorkspaceArena& work              = core.work;
    const cudaStream_t s              = core.device.stream;
    qwen3_5::DFlashDecodeState& frame = state.frame;
    // The block the drafter was trained on, or only the anchor and the k drafts the round verifies
    // (program::dflash_draft_width: by default the block for one row, k + 1 columns from two).
    const std::int32_t block =
        program::dflash_draft_width(core, batch_size) == DFlashDraftWidth::Block
            ? dc.block_size
            : std::min(dc.block_size, static_cast<std::int32_t>(k) + 1);
    const std::int32_t columns = block * batch_size;
    const std::int32_t drafted = static_cast<std::int32_t>(k) * batch_size;
    const std::int32_t h       = dc.hidden_size;
    const std::int32_t d       = dc.head_dim;
    const std::int32_t q_rows  = dc.query_heads * d;
    const std::int32_t kv_rows = dc.kv_heads * d;
    const float eps            = dc.rms_norm_eps;
    nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash,
                            static_cast<std::uint64_t>(columns));
    const Tensor anchors   = frame.anchors.slice(0, 0, batch_size);
    const Tensor frontiers = frame.execution_frontiers.slice(0, 0, batch_size);
    const Tensor lanes     = frame.state_destination_slots.slice(0, 0, batch_size);
    const Tensor full_rows = frame.dflash_kv_table_rows.slice(0, 0, batch_size);

    work.reset();
    // The anchor, then block - 1 mask tokens, at the row's frontier and on; the round verifies the
    // first k drafts.
    Tensor valid     = work.alloc(DType::I32, {batch_size});
    Tensor ids       = work.alloc(DType::I32, {block, batch_size});
    Tensor positions = work.alloc(DType::I32, {block, batch_size});
    Tensor residual  = work.alloc(DType::BF16, {h, columns});
    // The normed input of the next sublayer: each residual update writes it (residual_norm).
    Tensor hn              = work.alloc(DType::BF16, {h, columns});
    const auto normed_rows = target_.draft_embedding_norm();
    const bool behind_norm = normed_rows.weight.data != nullptr;
    if (behind_norm || !ops::try_masked_embedding_rms(
                           anchors, frontiers, valid, dc.mask_token, target_.draft_table(), ids,
                           positions, residual, dw.layers.front().input_norm, hn, eps, true, s)) {
        ops::full_masked_embedding(anchors, frontiers, valid, dc.mask_token, target_.draft_table(),
                                   ids, positions, behind_norm ? hn : residual, s);
        if (behind_norm) {
            ops::rmsnorm(hn, normed_rows.weight, normed_rows.eps, false, residual, s);
        }
        ops::rmsnorm(residual, dw.layers.front().input_norm, eps, false, hn, s);
    }

    const auto depth    = static_cast<std::int32_t>(k);
    const bool sum_tail = !dc.dflash2 && h >= 512 && h <= ops::kRmsnormSumMaxWidth && h % 8 == 0;
    Tensor normed;
    const ops::AttentionHeadGeometry geometry{d, dc.query_heads, dc.kv_heads};
    const float scale = 1.0F / std::sqrt(static_cast<float>(d));
    for (std::int32_t layer = 0; layer < dc.layers; ++layer) {
        nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash,
                                      static_cast<std::uint64_t>(layer));
        const auto& weights = dw.layers[static_cast<std::size_t>(layer)];
        {
            nvtx::ScopedRange attention_range(nvtx::Name::DFlashAttention,
                                              nvtx::Category::Attention,
                                              static_cast<std::uint64_t>(layer));
            auto scope = work.scope();
            // DFlash2: the attention reads the normed residual through its dynamic convolution
            // (attention_conv), and its output returns through the convolution's finish.
            Tensor input = hn;
            Tensor delta;
            if (dc.dflash2) {
                input = work.alloc(DType::BF16, {h, columns});
                delta = conv_prepare(work, residual, weights.input_norm, eps,
                                     *weights.attention_conv, block, batch_size, input, s);
            }
            // The projected q/k/v: row slices of the packed projection, or each its own.
            Tensor query_src, key_src, value_src;
            if (weights.qkv) {
                Tensor packed = work.alloc(DType::BF16, {q_rows + 2 * kv_rows, columns});
                project(work, input, *weights.qkv, packed, s);
                query_src = packed.slice(0, 0, q_rows);
                key_src   = packed.slice(0, q_rows, kv_rows);
                value_src = packed.slice(0, q_rows + kv_rows, kv_rows);
            } else {
                query_src = work.alloc(DType::BF16, {q_rows, columns});
                key_src   = work.alloc(DType::BF16, {kv_rows, columns});
                value_src = work.alloc(DType::BF16, {kv_rows, columns});
                project(work, input, weights.query, query_src, s);
                project(work, input, weights.key, key_src, s);
                project(work, input, weights.value, value_src, s);
            }
            Tensor query = work.alloc(DType::BF16, {d, dc.query_heads, block, batch_size});
            Tensor key   = work.alloc(DType::BF16, {d, dc.kv_heads, block, batch_size});
            Tensor value = work.alloc(DType::BF16, {d, dc.kv_heads, block, batch_size});
            // Biases, the per-head q/k norms and the rotation, in one pass.
            ops::DenseQkvPrepare prep = qkv_prepare(weights, positions.view({columns}));
            prep.q_src                = query_src;
            prep.q_bias               = weights.query_bias;
            prep.q_norm               = weights.query_norm;
            prep.k_src                = key_src;
            prep.v_src                = value_src;
            prep.q_out                = query.view({d, dc.query_heads, columns});
            prep.k_out                = key.view({d, dc.kv_heads, columns});
            prep.v_out                = value.view({d, dc.kv_heads, columns});
            ops::dense_qkv_prepare(prep, s);
            // The block's own keys and values stay beside the committed context (the context
            // append of a later round writes the verified ones).
            Tensor attention = work.alloc(DType::BF16, {d, dc.query_heads, block, batch_size});
            const std::uint32_t index = drafter_index_[static_cast<std::size_t>(layer)];
            if (dc.windows[static_cast<std::size_t>(layer)] != 0) {
                ops::sliding_window_attention(query, key, value, positions, valid, lanes, geometry,
                                              static_cast<std::uint32_t>(dc.sliding_window), scale,
                                              state.dflash.local_layer(index), envelopes.local,
                                              work, attention, s);
            } else if (dc.full_window > 0) {
                // The drafter's full layers read its trained length (DFlashConfig::full_window).
                ops::context_window_attention(
                    query, key, value, frontiers, valid, full_rows, geometry, scale, dc.full_window,
                    state.dflash.full_batch_layer(index), envelopes.full, work, attention, s);
            } else {
                ops::context_softmax_attention(
                    query, key, value, frontiers, valid, full_rows, geometry, scale,
                    state.dflash.full_batch_layer(index), envelopes.full, work, attention, s);
            }
            if (dc.dflash2) {
                // residual += the convolution of o_proj(attention); the MLP norms it itself.
                conv_finish(work, attention.view({q_rows, block, batch_size}), weights.output,
                            *weights.attention_conv, delta, residual, block, batch_size, s);
            } else {
                Tensor branch = work.alloc(DType::BF16, {h, columns});
                project(work, attention.view({q_rows, columns}), weights.output, branch, s);
                // residual += branch (+ the output bias); hn = post_attention_norm(residual).
                ops::residual_norm({.x          = residual,
                                    .branch     = branch,
                                    .bias       = weights.output_bias,
                                    .eps        = eps,
                                    .out_weight = weights.post_attention_norm,
                                    .out        = hn},
                                   s);
            }
        }
        {
            nvtx::ScopedRange mlp_range(nvtx::Name::DFlashMlp, nvtx::Category::PostMixer,
                                        static_cast<std::uint64_t>(layer));
            auto scope               = work.scope();
            const std::int32_t inter = dc.intermediate_size;
            // DFlash2: the MLP reads the normed residual through its dynamic convolution.
            Tensor input = hn;
            Tensor delta;
            if (dc.dflash2) {
                input = work.alloc(DType::BF16, {h, columns});
                delta = conv_prepare(work, residual, weights.post_attention_norm, eps,
                                     *weights.mlp_conv, block, batch_size, input, s);
            }
            Tensor product = work.alloc(DType::BF16, {inter, columns});
            if (weights.gate_up) {
                Tensor gate_up = work.alloc(DType::BF16, {2 * inter, columns});
                project(work, input, *weights.gate_up, gate_up, s);
                ops::silu_mul(gate_up.slice(0, 0, inter), gate_up.slice(0, inter, inter), product,
                              s);
            } else {
                Tensor gate = work.alloc(DType::BF16, {inter, columns});
                Tensor up   = work.alloc(DType::BF16, {inter, columns});
                project(work, input, weights.gate, gate, s);
                project(work, input, weights.up, up, s);
                ops::silu_mul(gate, up, product, s);
            }
            if (dc.dflash2) {
                conv_finish(work, product.view({inter, block, batch_size}), weights.down,
                            *weights.mlp_conv, delta, residual, block, batch_size, s);
                continue;
            }
            Tensor branch = work.alloc(DType::BF16, {h, columns});
            project(work, product, weights.down, branch, s);
            // residual += branch; hn = the next layer's input_norm(residual).
            const bool last = layer + 1 == dc.layers;
            if (last && sum_tail) {
                // Only draft columns are live. Read both tails before the
                // branch scope ends and reuse hn for the packed final norm.
                const auto tail = [&](const Tensor& x) {
                    return x.view({h, block, batch_size}).slice(1, 1, depth);
                };
                normed = hn.slice(1, 0, drafted).view({h, depth, batch_size});
                ops::rmsnorm_sum(tail(residual), tail(branch), dw.final_norm, eps, normed, s);
                continue;
            }
            ops::residual_norm(
                {.x      = residual,
                 .branch = branch,
                 .eps    = eps,
                 .out_weight =
                     last ? Tensor{} : dw.layers[static_cast<std::size_t>(layer) + 1].input_norm,
                 .out = last ? Tensor{} : hn},
                s);
        }
    }

    // Columns 1..k of each row's block are its drafts (column 0 re-reads the anchor): the drafter's
    // final norm, then the target's head (its logit multiplier and soft cap are monotonic).
    if (!sum_tail) {
        const Tensor tail = residual.view({h, block, batch_size}).slice(1, 1, depth);
        normed            = work.alloc(DType::BF16, {h, depth, batch_size});
        ops::rmsnorm(tail, dw.final_norm, eps, false, normed, s);
    }
    normed        = normed.view({h, drafted});
    Tensor logits = work.alloc(DType::BF16, {shape_.logits, drafted});
    target_.draft_logits(work, normed, logits, s);
    ops::suppress_tokens(logits, shape_.suppressed_tokens, s);
    if (!dc.dflash2) {
        // Their probabilities are weighed, so they are of the logits the target draws from.
        if (shape_.softcap > 0.0F) {
            ops::logit_softcap(logits, shape_.softcap, s, shape_.logit_multiplier);
        }
        program::block_drafts(logits, shape_.public_tokens, nullptr, frame, depth, batch_size, work,
                              s);
        return;
    }
    Tensor drafts = frame.draft_tokens.slice(1, 0, batch_size).view({drafted});
    // DFlash2: each draft is one of the head's sixteen best tokens of its column, chosen along the
    // block by the candidate selector (the uncapped logits are its unary scores, as llama.cpp's
    // DFlash2 graph takes them without a cap of the drafter's own).
    // The round verifies k drafts a row: candidates, scores and the selector's projection are
    // packed [., k, batch] (the frame's own buffers hold a whole block's).
    // The candidates and their shares stay in the round's frame, for the choice of its columns. A
    // sampled row's are weighed with the noise of the target's draw (kDraftNoise).
    const std::int32_t rank = dc.dflash2->selector_rank;
    if (frame.candidate_ids.data == nullptr || frame.proposal_q.data == nullptr) {
        throw std::logic_error("dflash2: the round frame has no candidate or proposal buffers");
    }
    Tensor candidates  = frame.candidate_ids.slice(2, 0, batch_size);
    Tensor scores      = work.alloc(DType::FP32, {16, depth, batch_size});
    Tensor flat_ids    = candidates.view({16, drafted});
    Tensor flat_scores = scores.view({16, drafted});
    ops::logits_top16(logits, shape_.public_tokens, flat_ids, flat_scores, work, s);
    Tensor projected = work.alloc(DType::BF16, {rank, drafted});
    project(work, normed, dw.selector->hidden_projection, projected, s);
    Tensor proposal_q = frame.proposal_q.slice(2, 0, batch_size);
    Tensor chosen     = drafts.view({depth, batch_size});
    ops::candidate_selector_path(candidates, scores, projected.view({rank, depth, batch_size}),
                                 anchors, dw.selector->predecessor_codebook,
                                 dw.selector->successor_codebook, frontiers, frame.sampling, chosen,
                                 proposal_q, work, s, dc.dflash2->selector_softcap,
                                 ops::SelectorNoise{qwen3_5::detail::kDraftNoise});
}

std::function<void()>
BlockRounds::round(program::DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                   program::DFlashEnvelopes envelopes,
                   ops::CausalAttentionExecutionEnvelope target_envelope) const {
    return [this, &state, batch_size, k, envelopes, target_envelope] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumConcurrency) ||
            k == 0 ||
            (state.alone ? !qwen3_5::holds_rows(static_cast<std::uint64_t>(batch_size), k)
                         : k + 1U > static_cast<std::uint32_t>(drafter_.config().block_size))) {
            throw std::logic_error("DFlash decode batch is out of range");
        }
        program::ExecutionCore& core      = state.execution;
        WorkspaceArena& work              = core.work;
        const cudaStream_t s              = core.device.stream;
        qwen3_5::DFlashDecodeState& frame = state.frame;
        const std::int32_t b              = batch_size;
        // The columns the target verifies: the chain's, or in an engine with side drafts the
        // likeliest places of the chain and beside it.
        const std::int32_t width   = frame.verify_ids.ne[0];
        const std::int32_t columns = width * b;
        const bool beside          = state.verifies_sides();
        if (beside ? frame.candidate_ids.data == nullptr
                   : width != static_cast<std::int32_t>(k) + 1) {
            throw std::logic_error("DFlash decode frame does not match its launch window");
        }
        const std::int32_t features = feature_rows_;
        CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &state.host_ingress,
                                   sizeof(qwen3_5::DFlashDecodeIngress), cudaMemcpyHostToDevice,
                                   s));
        Tensor anchors          = frame.anchors.slice(0, 0, b);
        Tensor frontiers        = frame.execution_frontiers.slice(0, 0, b);
        Tensor context_starts   = frame.context_frontiers.slice(0, 0, b);
        Tensor extents          = frame.proposal_extents.slice(0, 0, b);
        Tensor valid_columns    = frame.target_valid_columns.slice(0, 0, b);
        Tensor text_rows        = frame.text_kv_table_rows.slice(0, 0, b);
        Tensor dflash_rows      = frame.dflash_kv_table_rows.slice(0, 0, b);
        Tensor active_lanes     = frame.active_lanes.slice(0, 0, b);
        Tensor destinations     = frame.state_destination_slots.slice(0, 0, b);
        Tensor append_positions = frame.append_positions.slice(1, 0, b);
        Tensor append_counts    = frame.append_counts.slice(0, 0, b);
        // A copy alone brings its drafts with it.
        Tensor drafts           = (state.alone ? frame.copies : frame.draft_tokens).slice(1, 0, b);
        Tensor verify_ids       = frame.verify_ids.slice(1, 0, b);
        Tensor verify_positions = frame.verify_positions.slice(1, 0, b);
        Tensor target_tokens    = frame.target_argmax.slice(1, 0, b);
        Tensor target_logits    = frame.target_logits.slice(2, 0, b);
        Tensor target_hidden    = frame.target_hidden.slice(2, 0, b);
        Tensor selected_hidden  = frame.target_continuation_hidden.slice(1, 0, b);
        Tensor licensed_tokens  = frame.licensed_tokens.slice(1, 0, b);
        Tensor licensed_counts  = frame.licensed_counts.slice(0, 0, b);
        Tensor accepted         = frame.accepted_drafts.slice(0, 0, b);
        // Every lane's pending target features, at this launch window's width.
        Tensor& pending = frame.pending_features.data != nullptr ? frame.pending_features
                                                                 : state.dflash.pending_features;

        // The features the last round's verify left for its accepted columns (none after a
        // prefill, which appended the whole prompt) join the drafter's context.
        work.reset();
        {
            // The split projection consumes one [H, width * B] matrix per tap. Gather
            // in that order while resolving lane ownership and padding the prefix.
            const auto& dc  = drafter_.config();
            const auto taps = static_cast<std::int32_t>(dc.taps.size());
            // The columns this launch appends (LaunchWindow::append).
            const std::int32_t append = append_positions.ne[0];
            Tensor compact            = split_features_ && append <= dc.sliding_window
                                            ? work.alloc(DType::BF16, {shape_.hidden, append, b, taps})
                                            : work.alloc(DType::BF16, {features, append, b});
            ops::prepare_ragged_prefix(pending.slice(1, 0, append), active_lanes, context_starts,
                                       frontiers, compact, append_positions, append_counts, s);
            append_context(core, state.dflash, compact, append_positions, append_counts,
                           destinations, dflash_rows, envelopes.append);
        }

        if (!state.alone) { propose(state, b, k, envelopes); }
        // The drafts reach the host now, stamped with the round's epoch, so the host computes a
        // constrained row's verify masks along them while the target verifies
        // (fill_dflash_draft_masks waits for the stamp), and first hands back the chain its grammar
        // makes of them. No such row goes with a copy alone.
        if (!state.alone) {
            ops::copy_to_pinned_host(state.host_egress.drafts.data(), drafts.data, drafts.bytes(),
                                     s);
            ops::copy_to_pinned_host(&state.host_egress.drafts_epoch,
                                     static_cast<const unsigned char*>(frame.ingress.data) +
                                         offsetof(qwen3_5::DFlashDecodeIngress, round_epoch),
                                     sizeof(std::uint32_t), s);
            ops::speculative_take_dictated_drafts(
                drafts, frame.dictates.slice(0, 0, b), frame.round_epoch,
                state.host_egress.dictated.data(), &state.host_egress.dictated_epoch,
                frame.sampling, s);
        }
        const ops::SpeculativeSideDrafts sides{.valid_columns =
                                                   frame.verified_columns.slice(0, 0, b),
                                               .places       = frame.verify_places.slice(1, 0, b),
                                               .last_columns = frame.last_columns.slice(0, 0, b),
                                               .moved_from   = frame.moved_from.slice(0, 0, b),
                                               .moved_to     = frame.moved_to.slice(0, 0, b)};
        const Tensor verify_drafts = frame.verify_drafts.slice(1, 0, b);
        const Tensor chain_extents = frame.chain_extents.slice(0, 0, b);
        const Tensor& verified     = beside ? sides.valid_columns : valid_columns;
        if (beside) {
            ops::SpeculativeDraftColumns chosen{
                .verify_ids     = verify_ids,
                .verify_drafts  = verify_drafts,
                .positions      = verify_positions,
                .places         = sides.places,
                .rope_positions = frame.target_rope_positions.slice(1, 0, b),
                .valid_columns  = sides.valid_columns,
                .chain_extents  = chain_extents,
                .chain_columns  = frame.chain_columns.slice(0, 0, b),
                .copied_drafts  = frame.copied_drafts.slice(0, 0, b)};
            const ops::SpeculativeCopies copies{.tokens = frame.copies.slice(1, 0, b),
                                                .misses = frame.copy_misses.slice(1, 0, b),
                                                .counts = frame.copy_counts.slice(0, 0, b),
                                                .odds   = qwen3_5::detail::kCopyOdds};
            ops::speculative_prepare_draft_columns(
                frame.candidate_ids.slice(2, 0, b), frame.proposal_q.slice(2, 0, b), anchors,
                drafts, frontiers, extents, frame.draft_room.slice(0, 0, b),
                frame.whole_chains.slice(0, 0, b),
                {.sharpness = qwen3_5::detail::kChoiceSharpness,
                 .cover     = qwen3_5::detail::kChoiceCover},
                chosen, s, &copies);
        } else {
            ops::speculative_prepare_verify_inputs(anchors, drafts, frontiers, extents, verify_ids,
                                                   verify_positions, s);
        }
        DecodeGraphDefinition::seam(s);

        // The target's verify under the policy plain decode runs: each row's anchor and first
        // extent drafts (the padding columns repeat its last real position and write no keys or
        // values), tapping the drafter's feature layers. Every verified column's features then
        // wait in its lane; the next round appends the accepted ones.
        work.reset();
        {
            nvtx::ScopedRange target_range(nvtx::Name::DecodeDFlashTarget, nvtx::Category::DFlash,
                                           static_cast<std::uint64_t>(columns));
            const Tensor places = sides.places.view({columns});
            auto scope          = work.scope();
            const bool direct   = target_.places_taps(columns);
            Tensor tapped       = direct ? pending : work.alloc(DType::BF16, {features, columns});
            FeatureTap tap      = feature_tap(tapped);
            if (direct) {
                tap.lanes         = &active_lanes;
                tap.valid_columns = &verified;
            }
            const Tensor output = target_hidden.view({shape_.hidden, columns});
            target_.verify(state,
                           {.ids         = verify_ids.view({columns}),
                            .positions   = verify_positions.view({columns}),
                            .batch       = b,
                            .table_rows  = text_rows,
                            .state_slots = destinations,
                            .stored      = verified,
                            .places      = beside ? &places : nullptr,
                            .envelope    = target_envelope},
                           tap, output);
            if (!direct) {
                ops::scatter_bf16_batch(tapped.view({features, width, b}), active_lanes, verified,
                                        pending, s);
            }
        }
        {
            auto scope    = work.scope();
            Tensor logits = target_logits.view({target_logits.ne[0], columns});
            // The argmax and the acceptance are all that reads these logits.
            ops::HeadReading reading{.token_domain = shape_.public_tokens,
                                     .configs      = frame.sampling,
                                     .lane_columns = width,
                                     .ids = static_cast<const std::int32_t*>(verify_ids.data)};
            const bool bounded = reading.suppress(shape_.suppressed_tokens);
            target_.verify_logits(work, target_hidden.view({shape_.hidden, columns}), logits,
                                  bounded ? &reading : nullptr, s);
            ops::suppress_tokens(logits, shape_.suppressed_tokens, s);
            Tensor argmax = target_tokens.view({columns});
            ops::speculative_argmax(logits, argmax, shape_.public_tokens, width, frame.sampling, s,
                                    frame.raw_columns);
        }
        {
            auto scope = work.scope();
            ops::speculative_accept_greedy_drafts(
                target_tokens, target_logits, beside ? verify_drafts : drafts,
                beside ? chain_extents : extents, frontiers, anchors, licensed_tokens,
                licensed_counts, accepted, shape_.public_tokens, frame.sampling, work, s,
                beside ? &sides : nullptr);
        }
        if (beside) {
            // An accepted side draft takes its place in the row's text, where the continuation, the
            // drafter's next append and the next rounds read it.
            ops::speculative_place_scatter_features(
                verify_ids, target_hidden, accepted, sides.last_columns, destinations,
                selected_hidden, state.continuation_hidden_store, pending, active_lanes, s);
            target_.move_columns(state, text_rows, destinations, sides.moved_from, sides.moved_to);
        } else {
            ops::speculative_select_scatter_hidden(target_hidden, accepted, destinations,
                                                   selected_hidden, state.continuation_hidden_store,
                                                   s);
        }
        ops::copy_to_pinned_host(&state.host_egress, frame.egress.data,
                                 qwen3_5::kDFlashDecodeRoundEgressBytes, s);
    };
}

} // namespace ninferno::models::speculation
