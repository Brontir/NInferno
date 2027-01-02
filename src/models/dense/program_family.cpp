#include "models/dense/program_family.h"

#include "core/device_class.h"
#include "models/dense/program_execution.h"
#include "models/qwen3_5/program/graph_execution.h"
#include "models/qwen3_5/program/ordinary_decode.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/ring_kv_bindings.h"
#include "models/qwen3_5/program/prefill_text_call.h"
#include "ninferno/ops/argmax.h"
#include "ninferno/ops/position.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/scalar.h"
#include "ninferno/ops/scatter.h"
#include "runtime/contract/timing.h"
#include "spec/engine_support.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::models::dense {
namespace detail {

DenseExecution::DenseExecution(const Model& model, const speculation::DFlashDrafter* drafter,
                               DeviceContext& device, std::int32_t public_tokens,
                               std::vector<TokenId> suppressed_tokens, ActivationMode activations,
                               EnginePurpose purpose)
    : model_(model), c_(model.config()), pass_(model, device),
      verify_head_(model.weights().output_head.weight),
      invariant_(activations == ActivationMode::Exact), purpose_(purpose),
      traits_{.hidden             = c_.hidden_size,
              .output_rows        = c_.vocab_size,
              .public_tokens      = public_tokens,
              .suppressed_tokens  = std::move(suppressed_tokens),
              .weight_bytes       = model.device_bytes() + (drafter ? drafter->device_bytes() : 0),
              .draft_feature_rows = drafter ? drafter->weights().feature_projection.weight.k : 0,
              // The target's positions, and its drafter's when the drafter records a limit.
              .max_positions =
                  drafter && drafter->config().max_positions != 0
                      ? std::min<std::uint64_t>(c_.max_positions, drafter->config().max_positions)
                      : static_cast<std::uint64_t>(c_.max_positions),
              .dflash_block_width = drafter != nullptr,
              .copy_rounds        = qwen3_5::detail::family_copy_rounds(StateFamily::DenseDecoder),
              .side_drafts        = qwen3_5::detail::family_side_drafts(StateFamily::DenseDecoder),
              .joined_prefill     = family_joins_prefill(StateFamily::DenseDecoder),
              .joint_prompts      = true} {
    if (public_tokens <= 0 || public_tokens > c_.vocab_size) {
        throw std::invalid_argument(
            "dense decoder public token domain exceeds the embedding rows");
    }
    // Each layer's place among its kind: a full layer's plane in the paged pool, a sliding
    // layer's ring in the state image.
    for (const LayerSpec& spec : c_.layer_specs) {
        std::uint32_t& count = spec.window == 0 ? full_layers_ : sliding_layers_;
        index_.push_back(count++);
    }
    if (full_layers_ == 0) {
        throw std::invalid_argument(
            "the dense decoder Program keeps its context in full-attention layers; this "
            "model has none");
    }
    if (drafter != nullptr) {
        rounds_.emplace(*drafter, static_cast<const speculation::BlockTarget&>(*this),
                        speculation::BlockShape{.hidden            = c_.hidden_size,
                                                .logits            = c_.vocab_size,
                                                .layers            = c_.layers,
                                                .places            = c_.layers,
                                                .public_tokens     = public_tokens,
                                                .suppressed_tokens = traits_.suppressed_tokens,
                                                .softcap           = c_.softcap.value_or(0.0F),
                                                .logit_multiplier  = c_.logit_multiplier});
    }
}

const speculation::BlockRounds& DenseExecution::rounds() const {
    if (!rounds_) { throw std::logic_error("a dense DFlash round without a drafter"); }
    return *rounds_;
}

models::LoadOptions DenseExecution::load_options() const {
    models::LoadOptions out{.purpose     = purpose_,
                            .speculative = speculative_backend(),
                            .activations =
                                invariant_ ? ActivationMode::Exact : ActivationMode::Fast};
    model_.expert_offload().write(out);
    return out;
}

void DenseExecution::validate_options(DeviceContext& device, const EngineOptions& options) const {
    if (options.enable_vision) {
        throw std::invalid_argument("dense decoder artifacts carry no Vision encoder");
    }
    if (options.speculative.backend != speculative_backend()) {
        throw std::invalid_argument(
            "the dense decoder speculates only with its DFlash or DFlash2 drafter (--spec dflash "
            "or dflash2 --drafter DRAFTER)");
    }
    if (rounds_) {
        // spec/engine_support.h tells the products the family's DFlash window; it must name the
        // Program's round.
        static_assert(
            spec::kDFlashBlockColumns ==
                static_cast<std::int32_t>(qwen3_5::kDFlashDecodeMaximumWidth) &&
            spec::engine_support("dense_decoder").dflash_depth == spec::kDFlashBlockColumns - 1 &&
            spec::engine_support("moe_decoder").dflash_depth == spec::kDFlashBlockColumns - 1 &&
            spec::engine_support("dense_decoder").dflash2 &&
            spec::engine_support("moe_decoder").dflash2 &&
            !spec::engine_support("dense_decoder").proposal_head &&
            spec::engine_support("dense_decoder").dflash_block_width &&
            spec::engine_support("moe_decoder").dflash_block_width);
        rounds_->validate(options.speculative);
    }
    qwen3_5::detail::validate_state_storage(
        dense::state_shape(c_, nullptr, 0, 0, traits_.public_tokens), options);
    qwen3_5::detail::validate_program_options(options, traits_.max_positions, 0,
                                              traits_.copy_rounds, traits_.side_drafts);
    try {
        require_device_support(device.device_class(), {.mma_bf16 = true},
                               "dense decoder family runtime");
    } catch (const std::runtime_error& e) { throw std::invalid_argument(e.what()); }
}

PersistentLayout DenseExecution::persistent_layout(const SequencePlanImpl& plan) const {
    return qwen3_5::detail::plan_persistent_layout(
        dense::state_shape(c_, rounds_ ? &rounds_->drafter().config() : nullptr,
                           traits_.draft_feature_rows,
                           rounds_ ? rounds_->prefill_feature_rows() : 0, traits_.public_tokens),
        plan);
}

WorkspacePlan DenseExecution::workspace_plan(const SequencePlanImpl& plan) const {
    // Every capacity query under the route profiles its calls run under
    // (ninferno/ops/prefill_routes.h): the invariant one under --activations exact, and the prefill
    // one for a prefill chunk, whose routes can take another workspace than a decode width's.
    const ops::ScopedInvariantRoutes routes(invariant_);
    WorkspacePlan out = target_workspace_plan(model_, traits_.public_tokens, plan);
    // A drafter's parts: the prefill's tapped features (under the prefill profile, as its calls
    // run), and its own arenas.
    if (rounds_) {
        const ops::ScopedPrefillRoutes prefill(true);
        out.text_prefill += rounds_->prefill_tap_bytes(
            static_cast<std::int32_t>(std::min(plan.prefill_chunk, plan.capacity)));
    }
    if (plan.features.masked_draft()) { rounds().workspace(plan, out); }
    out.general_capacity = std::max({out.text_prefill, out.ordinary_round, out.dflash_context,
                                     out.dflash_round, out.causal_score});
    out.capacity = out.general_capacity;
    return out;
}

std::uint32_t DenseExecution::prefill_call_tokens(std::uint32_t chunk, std::uint32_t cursor,
                                                  std::uint32_t end) const {
    return program::ungridded_call_tokens(chunk, end - cursor);
}

void DenseExecution::output_logits(const Tensor& hidden, Tensor& logits, WorkspaceArena& work,
                                   cudaStream_t) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    pass_.head(work, hidden, logits);
}

void DenseExecution::capture_ordinary_decode_batch(program::OrdinaryBatchContext& state,
                                                   std::int32_t batch_size,
                                                   ops::CausalAttentionExecutionEnvelope envelope,
                                                   DecodeGraphDefinition& definition) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    program::capture_graph(state, definition, ordinary_body(state, batch_size, envelope));
}

void DenseExecution::ordinary_decode_batch(program::OrdinaryBatchContext& state,
                                           std::int32_t batch_size,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           DecodeGraphExecutable* executable) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    // A row that forks from a checkpoint writes its first token in this launch: its destination
    // takes the source's rings first, and the launch then runs in place.
    for (std::int32_t row = 0; row < batch_size; ++row) {
        state.execution.state_images.copy_rings(state.host_ingress.state_source_slots[row],
                                                state.host_ingress.state_destination_slots[row],
                                                state.execution.device.stream);
    }
    program::run_prepared(state, executable, ordinary_body(state, batch_size, envelope));
}

std::int32_t DenseExecution::session_context(const program::ExecutionCore& core) {
    if (core.capacity == 0 ||
        core.capacity > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::logic_error("dense decoder session context is out of range");
    }
    return static_cast<std::int32_t>(core.capacity);
}

std::uint32_t DenseExecution::uncommitted_row_limit(const SequencePlanImpl& plan) const {
    return sliding_layers_ == 0 ? plan.capacity : widest_call(plan);
}

std::uint32_t DenseExecution::widest_call(const SequencePlanImpl& plan) {
    return qwen3_5::detail::ring_decoder_widest_call(plan);
}

std::vector<ops::Gemma4KvLayer>
DenseExecution::bindings(const qwen3_5::PagedKVCache& cache,
                         const qwen3_5::StateImageDevicePool& images, const Tensor& tables,
                         const Tensor& rows_full, const Tensor& rows_ring,
                         const Tensor& stored) const {
    return program::ring_decoder_bindings(
        cache, images, index_, [&](std::size_t i) { return c_.layer_specs[i].window; }, tables,
        rows_full, rows_ring, stored);
}

std::vector<ops::Gemma4KvLayer> DenseExecution::sequence_bindings(program::PrefillContext& state,
                                                                  std::int32_t slot,
                                                                  Tensor& rows) const {
    return program::ring_decoder_sequence_bindings(
        state, slot, rows, [&](const auto&... args) { return bindings(args...); });
}

std::function<void()>
DenseExecution::ordinary_body(program::OrdinaryBatchContext& state, std::int32_t batch_size,
                              ops::CausalAttentionExecutionEnvelope envelope) const {
    return program::ordinary_decode_body(
        state, batch_size, traits_.public_tokens, "dense decoder",
        [this, &state, batch_size, envelope](program::ExecutionCore& core, const Tensor& tokens,
                                             const Tensor& positions, const Tensor& table_rows,
                                             const Tensor& destinations) {
            const auto layers = bindings(state.text_cache, core.state_images,
                                         state.text_cache.batch_layer_view(0).block_tables,
                                         table_rows, destinations);
            return pass_.forward(core.work, tokens, positions,
                                 {.layers = layers, .batch = batch_size}, session_context(core),
                                 {.max_visible_keys = envelope.max_visible_keys, .max_tokens = 1});
        },
        [this](auto& work, const Tensor& hidden, Tensor& logits, const ops::HeadReading* reading) {
            pass_.head(work, hidden, logits, Activations::Recorded, {&verify_head_, reading});
        });
}

void DenseExecution::append_prefill_context(program::PrefillContext& state, const Tensor& features,
                                            const Tensor& positions) const {
    const ops::ScopedPrefillRoutes route_profile(true);
    const ops::ScopedInvariantRoutes routes(invariant_);
    rounds().append_prefill(state, features, positions);
}

void DenseExecution::draft_logits(WorkspaceArena& work, const Tensor& normed, Tensor& logits,
                                  cudaStream_t) const {
    pass_.uncapped_head(work, normed, logits, Activations::Recorded);
}

// A sandwich layer closes with both norms. Its rounded residual is still in registers.
bool DenseExecution::places_taps(std::int32_t columns) const {
    return c_.pre_norms() && c_.post_norms() && columns <= 128;
}

std::size_t DenseExecution::verify_bytes(std::int32_t context, std::int32_t columns) const {
    return DensePass::workspace_bytes(model_, context, columns, columns);
}

void DenseExecution::verify(program::DFlashBatchContext& state, const Verify& call,
                            const speculation::FeatureTap& tap, const Tensor& hidden) const {
    program::ExecutionCore& core = state.execution;
    const auto layers            = bindings(state.text_cache, core.state_images,
                                            state.text_cache.batch_layer_view(0).block_tables, call.table_rows,
                                            call.state_slots, call.stored);
    pass_.forward(core.work, call.ids, call.positions,
                  {.layers = layers, .batch = call.batch, .places = call.places},
                  session_context(core),
                  {.max_visible_keys = call.envelope.max_visible_keys,
                   .max_tokens       = call.ids.ne[0] / call.batch},
                  Activations::Recorded, &tap, &hidden);
}

void DenseExecution::verify_logits(WorkspaceArena& work, const Tensor& hidden, Tensor& logits,
                                   const ops::HeadReading* reading, cudaStream_t) const {
    pass_.head(work, hidden, logits, Activations::Recorded, {&verify_head_, reading});
}

void DenseExecution::move_columns(program::DFlashBatchContext& state, const Tensor& table_rows,
                                  const Tensor& state_slots, const Tensor& from,
                                  const Tensor& to) const {
    ops::gemma4_kv_move(bindings(state.text_cache, state.execution.state_images,
                                 state.text_cache.batch_layer_view(0).block_tables, table_rows,
                                 state_slots),
                        from, to, state.execution.device.stream);
}

void DenseExecution::dflash_append_context(
    program::DFlashAppendContext& state, const Tensor& features, const Tensor& positions,
    const Tensor& commit_counts, const Tensor& lanes, const Tensor& table_rows,
    ops::KVCacheAppendPrefixExecutionEnvelope envelope) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    rounds().append_context(state.execution, state.dflash, features, positions, commit_counts,
                            lanes, table_rows, envelope);
}

void DenseExecution::capture_dflash_decode_batch(
    program::DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
    program::DFlashEnvelopes envelopes, ops::CausalAttentionExecutionEnvelope target_envelope,
    DecodeGraphDefinition& definition) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    const ops::ScopedRoundLanes lanes(batch_size);
    program::capture_graph(state, definition,
                           rounds().round(state, batch_size, k, envelopes, target_envelope));
}

void DenseExecution::dflash_decode_batch(program::DFlashBatchContext& state,
                                         std::int32_t batch_size, std::uint32_t k,
                                         program::DFlashEnvelopes envelopes,
                                         ops::CausalAttentionExecutionEnvelope target_envelope,
                                         DecodeGraphExecutable* executable) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    const ops::ScopedRoundLanes lanes(batch_size);
    // A row that forks from a checkpoint writes its first token in this launch: its destination
    // takes the source's target rings first (the Program forked the drafter's rings at admission),
    // and the launch then runs in place.
    for (std::int32_t row = 0; row < batch_size; ++row) {
        state.execution.state_images.copy_rings(state.host_ingress.state_source_slots[row],
                                                state.host_ingress.state_destination_slots[row],
                                                state.execution.device.stream);
    }
    program::run_prepared(state, executable,
                          rounds().round(state, batch_size, k, envelopes, target_envelope));
}

program::PrefillChunkResult DenseExecution::prefill_text_chunk(
    program::PrefillContext& state, std::span<const TokenId> ids, std::uint32_t nominal_length,
    std::optional<std::uint32_t> split_frontier, bool finalize_at_end) const {
    runtime::ExecutionTimingRecorder timing;
    program::ExecutionCore& core = state.execution;
    const cudaStream_t s         = core.device.stream;
    const program::PrefillTextCall call = program::prefill_text_call(
        state, ids, nominal_length, split_frontier, finalize_at_end, "dense decoder",
        [this](std::uint32_t chunk, std::uint32_t cursor, std::uint32_t frontier) {
            return prefill_call_tokens(chunk, cursor, frontier);
        });
    const auto [base, len, t, is_last] = call;
    // The prefill route profile: a token's result does not depend on the call that carries it
    // (ninferno-dense runs its prefill under the same profile).
    const ops::ScopedPrefillRoutes route_profile(true);
    // --activations exact: every width on one summation order (a prefix-cache frontier may leave a
    // call of a single token).
    const ops::ScopedInvariantRoutes invariant_routes(invariant_);

    core.work.reset();
    if (state.state_source_slot != state.state_destination_slot) {
        // A fork's first write: the destination takes the source's rings, then runs in place.
        core.state_images.copy_rings(state.state_source_slot, state.state_destination_slot, s);
    }
    auto [device_ids, positions] = program::upload_prefill_text(core, ids, call);
    Tensor rows       = core.work.alloc(DType::I32, {2});
    const auto layers = sequence_bindings(state, state.state_destination_slot, rows);
    ops::set_i32_scalar(core.io.rope_delta, 0, s);

    // A DFlash drafter reads the target's residual stream after its tapped layers: the forward
    // copies them into the chunk's feature buffer, and the whole chunk is committed context.
    std::optional<FeatureTap> tap;
    if (state.dflash != nullptr) {
        tap = rounds().prefill_tap(state.dflash->prefill_features.slice(1, 0, t), core.work, s);
    }

    const bool last_output =
        reads_last_output_alone({.scores          = purpose_ == EnginePurpose::CausalScoring,
                                 .ends_prompt     = is_last,
                                 .ends_capture    = split_frontier && *split_frontier == base + len,
                                 .passes_captures = !state.passed_frontiers.empty(),
                                 .taps_last_layer = tap && tap->slots.back() >= 0});
    // A scoring pass at a round's width (ops::ScopedSpeedRoutesOnly) runs as a round does.
    const Activations activations =
        ops::prefill_routes_active() ? Activations::Prompt : Activations::Recorded;
    Tensor hidden = core.prefill_hidden.slice(1, 0, t);
    {
        auto scope          = core.work.scope();
        const Tensor normed = pass_.forward(
            core.work, device_ids, positions, {.layers = layers, .last_output = last_output},
            session_context(core), {.max_visible_keys = base + len, .max_tokens = t}, activations,
            tap ? &*tap : nullptr);
        const Tensor kept = last_output ? hidden.slice(1, t - 1, 1) : hidden;
        const Tensor read = last_output ? normed.slice(1, normed.ne[1] - 1, 1) : normed;
        CUDA_CHECK(
            cudaMemcpyAsync(kept.data, read.data, kept.bytes(), cudaMemcpyDeviceToDevice, s));
    }
    if (tap) {
        const std::int32_t appended = program::appended_columns(state, t);
        append_prefill_context(state, tap->sink.slice(1, 0, appended),
                               positions.slice(0, 0, appended));
    }
    const Tensor last = hidden.slice(1, t - 1, 1);
    program::finish_prefill_text(
        state, call, split_frontier, last, traits_.public_tokens,
        [this](auto& work, const Tensor& x, Tensor& logits) { pass_.head(work, x, logits); });
    timing.begin_wait();
    core.device.synchronize();
    timing.end_wait();
    core.work.reset();
    return {.processed_tokens = len, .finalized = is_last, .timing = timing.finish()};
}

void DenseExecution::prefill_joint(std::span<program::JointPrefillRow> rows) const {
    const ops::ScopedPrefillRoutes route_profile(true);
    const ops::ScopedInvariantRoutes invariant_routes(invariant_);
    const program::JointPrefillInputs call = program::begin_joint_prefill(rows);
    program::ExecutionCore& core           = rows.front().state.execution;
    const cudaStream_t s                   = core.device.stream;

    std::vector<KvPart> parts;
    const auto& cache = rows.front().state.text_cache;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto at = static_cast<std::int32_t>(r);
        parts.push_back(
            {.layers  = bindings(cache, core.state_images, cache.batch_layer_view(0).block_tables,
                                 call.table_rows.slice(0, at, 1), call.state_slots.slice(0, at, 1)),
             .columns = static_cast<std::int32_t>(rows[r].tokens),
             .max_visible_keys = rows[r].state.text_kv_base + rows[r].tokens});
    }
    const std::int32_t t = call.ids.ne[0];
    std::optional<FeatureTap> tap;
    if (const auto& dflash = rows.front().state.dflash; dflash != nullptr) {
        tap = rounds().prefill_tap(dflash->prefill_features.slice(1, 0, t), core.work, s);
    }
    Tensor hidden = core.prefill_hidden.slice(1, 0, t);
    {
        auto scope          = core.work.scope();
        const Tensor normed = pass_.forward(
            core.work, call.ids, call.positions, {.parts = parts}, session_context(core),
            {.max_visible_keys = call.max_visible_keys, .max_tokens = t}, Activations::Prompt,
            tap ? &*tap : nullptr);
        CUDA_CHECK(
            cudaMemcpyAsync(hidden.data, normed.data, hidden.bytes(), cudaMemcpyDeviceToDevice, s));
    }
    if (tap) {
        program::append_joint_prefill_context(
            rows, tap->sink, call.positions,
            [this](program::PrefillContext& state, const Tensor& features, const Tensor& at) {
                append_prefill_context(state, features, at);
            });
    }
    program::finish_joint_prefill(
        rows, hidden, traits_.public_tokens,
        [this](auto& work, const Tensor& x, Tensor& logits) { pass_.head(work, x, logits); });
}

} // namespace detail

qwen3_5::detail::WorkspacePlan
target_workspace_plan(const Model& model, std::int32_t public_tokens,
                      const qwen3_5::detail::SequencePlanImpl& plan) {
    const auto chunk   = static_cast<std::int32_t>(std::min(plan.prefill_chunk, plan.capacity));
    const auto batch   = static_cast<std::int32_t>(plan.max_concurrency);
    const auto context = static_cast<std::int32_t>(plan.capacity);
    qwen3_5::detail::WorkspacePlan out;
    // One call's activations and every Op's transient capacity, plus the sampler of the rows it
    // draws for.
    {
        const ops::ScopedPrefillRoutes prefill(true);
        out.text_prefill =
            DensePass::workspace_bytes(model, context, chunk, 1, Activations::Prompt) +
            ops::sampling_workspace_capacity_bytes(public_tokens, 1, 1);
    }
    out.ordinary_round = DensePass::workspace_bytes(model, context, batch, batch) +
                         ops::sampling_workspace_capacity_bytes(public_tokens, 1, batch);
    // Causal scoring (ninferno-perplexity): the Program's scoring tiles over the output head.
    if (plan.causal_scoring) {
        out.causal_score = qwen3_5::detail::causal_score_workspace_bytes(
            model.config().vocab_size, model.weights().output_head);
    }
    out.general_capacity = std::max({out.text_prefill, out.ordinary_round, out.causal_score});
    out.capacity         = out.general_capacity;
    return out;
}

StateShape state_shape(const Config& config, const speculation::DFlashConfig* drafter,
                       std::int32_t feature_rows, std::int32_t prefill_feature_rows,
                       std::int32_t public_tokens) {
    // A full layer's keys and values in the paged pool, a sliding layer's in its ring (the
    // family keeps one geometry for both).
    StateShape out{
        .family           = StateFamily::DenseDecoder,
        .kv_heads         = config.kv_heads,
        .head_dim         = config.head_dim,
        .sliding_kv_heads = config.kv_heads,
        .sliding_head_dim = config.head_dim,
        .window           = static_cast<std::uint32_t>(config.max_window()),
        .layers           = static_cast<std::uint32_t>(config.layer_specs.size()),
        .query_heads      = config.query_heads,
        .experts          = config.moe.has_value(),
        .hidden           = config.hidden_size,
        .output_rows      = config.vocab_size,
        .public_tokens    = public_tokens,
    };
    for (const LayerSpec& spec : config.layer_specs) {
        ++(spec.window == 0 ? out.full_layers : out.sliding_layers);
    }
    if (out.sliding_layers == 0) { out.sliding_kv_heads = out.sliding_head_dim = 0; }
    if (drafter != nullptr) {
        out.drafter =
            speculation::drafter_state_shape(*drafter, feature_rows, prefill_feature_rows);
    }
    return out;
}

std::unique_ptr<const qwen3_5::detail::ModelExecution>
make_program_execution(const Model& model, const speculation::DFlashDrafter* drafter,
                       DeviceContext& device, std::int32_t public_tokens,
                       std::vector<TokenId> suppressed_tokens, ActivationMode activations,
                       EnginePurpose purpose) {
    return std::make_unique<const detail::DenseExecution>(
        model, drafter, device, public_tokens, std::move(suppressed_tokens), activations, purpose);
}

} // namespace ninferno::models::dense
