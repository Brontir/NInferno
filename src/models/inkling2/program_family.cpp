#include "models/inkling2/program_family.h"

#include "core/device_class.h"
#include "models/inkling2/pass.h"
#include "models/qwen3_5/program/graph_execution.h"
#include "models/qwen3_5/program/ordinary_decode.h"
#include "models/qwen3_5/program/planning/sequence_plan.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/prefill_text_call.h"
#include "models/qwen3_5/program/ring_kv_bindings.h"
#include "models/speculation/block_rounds.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/scalar.h"
#include "runtime/contract/timing.h"
#include "spec/engine_support.h"

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::models::inkling2 {
namespace {

using qwen3_5::detail::ModelExecution;
using qwen3_5::detail::ModelTraits;
using qwen3_5::detail::PersistentLayout;
using qwen3_5::detail::SequencePlanImpl;
using qwen3_5::detail::WorkspacePlan;
namespace program = qwen3_5::execution;

// The kind of a visit slot: the kind of the layer its visit runs.
std::vector<LayerKind> slot_kinds(const Config& c) {
    const auto visits = visit_schedule(c);
    std::vector<LayerKind> out;
    for (const Visit& v : visits) {
        if (v.slot >= static_cast<std::int32_t>(out.size())) {
            out.resize(static_cast<std::size_t>(v.slot) + 1, LayerKind::Sliding);
        }
        out[static_cast<std::size_t>(v.slot)] = c.kinds[static_cast<std::size_t>(v.layer)];
    }
    return out;
}

class Inkling2Execution final : public ModelExecution, private speculation::BlockTarget {
public:
    Inkling2Execution(const Model& model, const speculation::DFlashDrafter* drafter,
                      std::int32_t public_tokens, std::vector<TokenId> suppressed_tokens,
                      ActivationMode activations, EnginePurpose purpose)
        : model_(model), c_(model.config()), pass_(model),
          verify_head_(model.weights().output_head.weight), kinds_(slot_kinds(c_)),
          invariant_(activations == ActivationMode::Exact), purpose_(purpose),
          traits_{.hidden            = c_.hidden_size,
                  .output_rows       = c_.vocab_rows,
                  .public_tokens     = public_tokens,
                  .suppressed_tokens = std::move(suppressed_tokens),
                  .weight_bytes = model.device_bytes() + (drafter ? drafter->device_bytes() : 0),
                  .draft_feature_rows =
                      drafter ? drafter->weights().feature_projection.weight.k : 0,
                  .max_positions      = static_cast<std::uint64_t>(c_.max_positions),
                  .dflash_block_width = drafter != nullptr,
                  .copy_rounds        = qwen3_5::detail::family_copy_rounds(StateFamily::Inkling2),
                  .joined_prefill     = family_joins_prefill(StateFamily::Inkling2),
                  .joint_prompts      = true} {
        if (public_tokens <= 0 || public_tokens > c_.vocab_rows) {
            throw std::invalid_argument("Inkling 2 public token domain exceeds the head's rows");
        }
        // Each visit slot's place among the slots of its kind: a full slot's plane in the paged
        // pool, a sliding slot's ring in the state image. Its convolution history is the linear
        // state's layer of the slot's own index.
        for (const LayerKind kind : kinds_) {
            std::uint32_t& count = kind == LayerKind::Full ? full_slots_ : sliding_slots_;
            index_.push_back(count++);
        }
        if (full_slots_ == 0 || sliding_slots_ == 0) {
            throw std::invalid_argument("Inkling 2 Program requires full and sliding visits");
        }
        if (drafter != nullptr) {
            // The drafter reads what a visit begins with, and the final-normed hidden behind the
            // last one.
            rounds_.emplace(
                *drafter, static_cast<const speculation::BlockTarget&>(*this),
                speculation::BlockShape{.hidden            = c_.hidden_size,
                                        .logits            = c_.vocab_rows,
                                        .layers            = c_.visits(),
                                        .places            = c_.visits() + 1,
                                        .public_tokens     = public_tokens,
                                        .suppressed_tokens = traits_.suppressed_tokens});
        }
    }

    [[nodiscard]] models::VerifyHead* verify_head() const override { return &verify_head_; }

    [[nodiscard]] const ModelTraits& traits() const noexcept override { return traits_; }

    [[nodiscard]] std::vector<std::string> tune_routes(cudaStream_t stream) const override {
        return qwen3_5::detail::tune_moe_layers(stream, [&](const auto& tune) {
            for (const auto& layer : model_.weights().layers) { tune(layer.moe, layer.moe_config); }
        });
    }

    [[nodiscard]] models::LoadOptions load_options() const override {
        models::LoadOptions out{.purpose     = purpose_,
                                .speculative = speculative_backend(),
                                .activations =
                                    invariant_ ? ActivationMode::Exact : ActivationMode::Fast};
        model_.expert_offload().write(out);
        return out;
    }

    [[nodiscard]] ExpertCache* expert_cache() const noexcept override {
        return model_.expert_cache();
    }

    void validate_options(DeviceContext& device, const EngineOptions& options) const override {
        if (options.enable_vision) {
            throw std::invalid_argument("Inkling 2 artifacts carry no Vision encoder");
        }
        static_assert(spec::engine_support("inkling2_text").mtp_depth == 0 &&
                      spec::engine_support("inkling2_text").dflash_depth ==
                          spec::kDFlashBlockColumns - 1 &&
                      spec::engine_support("inkling2_text").dflash2 &&
                      spec::engine_support("inkling2_text").dflash_block_width);
        if (options.speculative.backend != speculative_backend()) {
            throw std::invalid_argument("Inkling 2 speculates only with its DFlash2 drafter "
                                        "(--spec dflash2 --drafter DRAFTER)");
        }
        if (rounds_) { rounds_->validate(options.speculative); }
        qwen3_5::detail::validate_state_storage(state_shape(c_, traits_.public_tokens), options);
        qwen3_5::detail::validate_program_options(options, traits_.max_positions, 0);
        try {
            require_device_support(device.device_class(), {.mma_bf16 = true},
                                   "Inkling 2 family runtime");
        } catch (const std::runtime_error& e) { throw std::invalid_argument(e.what()); }
    }

    [[nodiscard]] PersistentLayout persistent_layout(const SequencePlanImpl& plan) const override {
        StateShape shape = state_shape(c_, traits_.public_tokens);
        if (rounds_) { shape.drafter = rounds_->state_shape(); }
        return qwen3_5::detail::plan_persistent_layout(shape, plan);
    }

    [[nodiscard]] WorkspacePlan workspace_plan(const SequencePlanImpl& plan) const override {
        const ops::ScopedInvariantRoutes routes(invariant_);
        WorkspacePlan out = target_workspace_plan(model_, traits_.public_tokens, plan);
        if (rounds_) {
            const ops::ScopedPrefillRoutes prefill(true);
            out.text_prefill += rounds_->prefill_tap_bytes(
                static_cast<std::int32_t>(std::min(plan.prefill_chunk, plan.capacity)));
        }
        if (plan.features.masked_draft()) { rounds().workspace(plan, out); }
        out.general_capacity = std::max({out.text_prefill, out.ordinary_round, out.dflash_context,
                                         out.dflash_round, out.causal_score});
        out.capacity         = out.general_capacity;
        return out;
    }

    [[nodiscard]] std::uint32_t prefill_call_tokens(std::uint32_t chunk, std::uint32_t cursor,
                                                    std::uint32_t end) const override {
        return program::ungridded_call_tokens(chunk, end - cursor);
    }

    void prefill_joint(std::span<program::JointPrefillRow> rows) const override;

    [[nodiscard]] program::PrefillChunkResult
    prefill_text_chunk(program::PrefillContext& state, std::span<const TokenId> ids,
                       std::uint32_t nominal_length, std::optional<std::uint32_t> split_frontier,
                       bool finalize_at_end) const override;

    void output_logits(const Tensor& hidden, Tensor& logits, WorkspaceArena& work,
                       cudaStream_t stream) const override {
        const ops::ScopedInvariantRoutes routes(invariant_);
        pass_.head(work, hidden, logits, stream);
    }

    void capture_ordinary_decode_batch(program::OrdinaryBatchContext& state,
                                       std::int32_t batch_size,
                                       ops::CausalAttentionExecutionEnvelope envelope,
                                       DecodeGraphDefinition& definition) const override {
        (void)envelope;
        const ops::ScopedInvariantRoutes routes(invariant_);
        program::capture_graph(state, definition, ordinary_body(state, batch_size));
    }

    void ordinary_decode_batch(program::OrdinaryBatchContext& state, std::int32_t batch_size,
                               ops::CausalAttentionExecutionEnvelope envelope,
                               DecodeGraphExecutable* executable) const override {
        (void)envelope;
        const ops::ScopedInvariantRoutes routes(invariant_);
        // A row that forks from a checkpoint writes its first token in this launch: its
        // destination takes the source's rings and convolution history first, and the launch
        // then runs in place.
        for (std::int32_t row = 0; row < batch_size; ++row) {
            settle_fork(state.execution, state.host_ingress.state_source_slots[row],
                        state.host_ingress.state_destination_slots[row]);
        }
        program::run_prepared(state, executable, ordinary_body(state, batch_size));
    }

    // The DFlash hooks (speculation::BlockRounds).
    void append_prefill_context(program::PrefillContext& state, const Tensor& features,
                                const Tensor& positions) const override {
        const ops::ScopedPrefillRoutes prefill_routes(true);
        const ops::ScopedInvariantRoutes routes(invariant_);
        rounds().append_prefill(state, features, positions);
    }

    void dflash_append_context(program::DFlashAppendContext& state, const Tensor& features,
                               const Tensor& positions, const Tensor& commit_counts,
                               const Tensor& lanes, const Tensor& table_rows,
                               ops::KVCacheAppendPrefixExecutionEnvelope envelope) const override {
        const ops::ScopedInvariantRoutes routes(invariant_);
        rounds().append_context(state.execution, state.dflash, features, positions, commit_counts,
                                lanes, table_rows, envelope);
    }

    void capture_dflash_decode_batch(program::DFlashBatchContext& state, std::int32_t batch_size,
                                     std::uint32_t k, program::DFlashEnvelopes envelopes,
                                     ops::CausalAttentionExecutionEnvelope target_envelope,
                                     DecodeGraphDefinition& definition) const override {
        const ops::ScopedInvariantRoutes routes(invariant_);
        const ops::ScopedRoundLanes lanes(batch_size);
        program::capture_graph(state, definition,
                               rounds().round(state, batch_size, k, envelopes, target_envelope));
    }

    void dflash_decode_batch(program::DFlashBatchContext& state, std::int32_t batch_size,
                             std::uint32_t k, program::DFlashEnvelopes envelopes,
                             ops::CausalAttentionExecutionEnvelope target_envelope,
                             DecodeGraphExecutable* executable) const override {
        const ops::ScopedInvariantRoutes routes(invariant_);
        const ops::ScopedRoundLanes lanes(batch_size);
        for (std::int32_t row = 0; row < batch_size; ++row) {
            settle_fork(state.execution, state.host_ingress.state_source_slots[row],
                        state.host_ingress.state_destination_slots[row]);
        }
        program::run_prepared(state, executable,
                              rounds().round(state, batch_size, k, envelopes, target_envelope));
    }

private:
    [[nodiscard]] SpeculativeBackend speculative_backend() const noexcept {
        return rounds_ ? rounds_->backend() : SpeculativeBackend::None;
    }

    [[nodiscard]] const speculation::BlockRounds& rounds() const {
        if (!rounds_) { throw std::logic_error("an Inkling 2 DFlash round without a drafter"); }
        return *rounds_;
    }

    // --- the drafter's rounds (speculation::BlockTarget) ---

    [[nodiscard]] const Weight& draft_table() const override {
        return model_.weights().token_embedding.weight;
    }

    [[nodiscard]] const Projection& draft_head() const override {
        return model_.weights().output_head;
    }

    // The drafter was trained on the normed embedding, its mask token's too.
    [[nodiscard]] EmbeddingNorm draft_embedding_norm() const override {
        return {model_.weights().embedding_norm, c_.rms_norm_eps};
    }

    void draft_logits(WorkspaceArena& work, const Tensor& normed, Tensor& logits,
                      cudaStream_t stream) const override {
        auto scope       = work.scope();
        const auto& head = model_.weights().output_head;
        ops::linear(normed, head.weight, logits, head.policy, work, stream);
    }

    [[nodiscard]] std::size_t verify_bytes(std::int32_t, std::int32_t columns) const override {
        return Pass::work_bytes(model_, columns);
    }

    void verify(program::DFlashBatchContext& state, const Verify& call,
                const speculation::FeatureTap& tap, const Tensor& hidden) const override {
        program::ExecutionCore& core = state.execution;
        const cudaStream_t s         = core.device.stream;
        const auto kv                = bindings(state.text_cache, core.state_images,
                                                state.text_cache.batch_layer_view(0).block_tables, call.table_rows,
                                                call.state_slots, call.stored);
        const auto conv              = conv_bindings(core.state_images.linear(), call.state_slots);
        const Tensor normed          = pass_.forward(
            core.work, call.ids, call.positions,
            {.kv = kv, .conv = conv, .batch = call.batch, .stored = call.stored}, s, &tap);
        CUDA_CHECK(
            cudaMemcpyAsync(hidden.data, normed.data, hidden.bytes(), cudaMemcpyDeviceToDevice, s));
    }

    void verify_logits(WorkspaceArena& work, const Tensor& hidden, Tensor& logits,
                       const ops::HeadReading* reading, cudaStream_t stream) const override {
        pass_.head(work, hidden, logits, stream, {&verify_head_, reading});
    }

    // --- the target ---

    static void settle_fork(program::ExecutionCore& core, std::int32_t from, std::int32_t to) {
        if (from == to) { return; }
        core.state_images.copy_rings(from, to, core.device.stream);
        core.state_images.linear().copy_slot(from, to, core.device.stream);
    }

    [[nodiscard]] std::vector<ops::Gemma4KvLayer>
    bindings(const qwen3_5::PagedKVCache& cache, const qwen3_5::StateImageDevicePool& images,
             const Tensor& tables, const Tensor& rows_full, const Tensor& rows_ring,
             const Tensor& stored = {}) const {
        return program::ring_decoder_bindings(
            cache, images, index_,
            [&](std::size_t i) { return kinds_[i] == LayerKind::Full ? 0 : c_.sliding_window; },
            tables, rows_full, rows_ring, stored);
    }

    // Every visit slot's convolution history: the linear state's layer of the slot, the batch
    // row's ring state slot `slots[b]` (BF16 [C, rows] a slot; the pool's slot axis is its
    // outermost).
    [[nodiscard]] std::vector<ops::Inkling2ConvState>
    conv_bindings(const qwen3_5::LinearAttentionStatePool& linear, const Tensor& slots) const {
        std::vector<ops::Inkling2ConvState> out;
        out.reserve(kinds_.size());
        for (std::size_t i = 0; i < kinds_.size(); ++i) {
            const Tensor conv = linear.layer_view(static_cast<std::uint32_t>(i)).conv;
            out.push_back({.data        = conv.data,
                           .stride      = conv.ne[0],
                           .rows        = static_cast<std::int32_t>(conv.ne[1]),
                           .slot_stride = static_cast<std::int64_t>(conv.ne[0]) * conv.ne[1],
                           .slots       = static_cast<const std::int32_t*>(slots.data)});
        }
        return out;
    }

    // Where the convolution states of a prompt's `tokens` in a call go: up to the first capture
    // that the call runs past into the sequence's own slot, then into the slots set aside for what
    // follows (PrefillContext::passed_frontiers).
    [[nodiscard]] std::vector<ConvPiece> conv_pieces(program::PrefillContext& state,
                                                     std::uint32_t tokens) const {
        program::ExecutionCore& core = state.execution;
        std::vector<ConvPiece> out;
        std::uint32_t at  = state.text_kv_base;
        const auto end_at = [&](std::uint32_t end, const qwen3_5::LinearAttentionStatePool& pool,
                                std::int32_t slot) {
            Tensor slots = core.work.alloc(DType::I32, {1});
            ops::set_i32_scalar(slots, slot, core.device.stream);
            out.push_back({.conv    = conv_bindings(pool, slots),
                           .slot    = slot,
                           .columns = static_cast<std::int32_t>(end - at)});
            at = end;
        };
        const std::uint32_t last = at + tokens;
        const auto& passed       = state.passed_frontiers;
        end_at(passed.empty() ? last : passed.front(), core.state_images.linear(),
               state.state_destination_slot);
        for (std::size_t i = 0; i < passed.size(); ++i) {
            if (state.passed_states == nullptr) {
                throw std::logic_error("an Inkling 2 call past a capture has no state for its end");
            }
            end_at(i + 1 < passed.size() ? passed[i + 1] : last, *state.passed_states,
                   state.passed_slot + static_cast<std::int32_t>(i));
        }
        return out;
    }

    std::function<void()> ordinary_body(program::OrdinaryBatchContext& state,
                                        std::int32_t batch_size) const {
        return program::ordinary_decode_body(
            state, batch_size, traits_.public_tokens, "Inkling 2",
            [this, &state, batch_size](program::ExecutionCore& core, const Tensor& tokens,
                                       const Tensor& positions, const Tensor& table_rows,
                                       const Tensor& destinations) {
                const auto kv   = bindings(state.text_cache, core.state_images,
                                           state.text_cache.batch_layer_view(0).block_tables,
                                           table_rows, destinations);
                const auto conv = conv_bindings(core.state_images.linear(), destinations);
                // One token a row: column b is batch row b.
                return pass_.forward(core.work, tokens, positions,
                                     {.kv = kv, .conv = conv, .batch = batch_size},
                                     core.device.stream);
            },
            [this, &state](auto& work, const Tensor& hidden, Tensor& logits,
                           const ops::HeadReading* reading) {
                pass_.head(work, hidden, logits, state.execution.device.stream,
                           {&verify_head_, reading});
            });
    }

    const Model& model_;
    const Config& c_;
    mutable Pass pass_;
    mutable models::VerifyHead verify_head_; // its bound is reserved at the start
    std::vector<LayerKind> kinds_; // a visit slot's kind
    bool invariant_;               // ActivationMode::Exact: the invariant route profile
    EnginePurpose purpose_;
    ModelTraits traits_;
    std::vector<std::uint32_t> index_; // a visit slot's place among the slots of its kind
    std::uint32_t full_slots_    = 0;
    std::uint32_t sliding_slots_ = 0;
    std::optional<speculation::BlockRounds> rounds_; // with a drafter
};

program::PrefillChunkResult Inkling2Execution::prefill_text_chunk(
    program::PrefillContext& state, std::span<const TokenId> ids, std::uint32_t nominal_length,
    std::optional<std::uint32_t> split_frontier, bool finalize_at_end) const {
    const program::PrefillTextCall call = program::prefill_text_call(
        state, ids, nominal_length, split_frontier, finalize_at_end, "Inkling 2",
        [this](std::uint32_t chunk, std::uint32_t cursor, std::uint32_t frontier) {
            return prefill_call_tokens(chunk, cursor, frontier);
        });
    runtime::ExecutionTimingRecorder timing;
    program::ExecutionCore& core       = state.execution;
    const cudaStream_t s               = core.device.stream;
    const auto [base, len, t, is_last] = call;
    const ops::ScopedInvariantRoutes invariant_routes(invariant_);
    const ops::ScopedPrefillRoutes prefill_routes(true);

    core.work.reset();
    // A fork's first write: the destination takes the source's rings and convolution history,
    // then runs in place.
    settle_fork(core, state.state_source_slot, state.state_destination_slot);
    auto [device_ids, positions] = program::upload_prefill_text(core, ids, call);
    // rows[0]: the one-row table's row; rows[1]: the sequence's state slot.
    Tensor rows   = core.work.alloc(DType::I32, {2});
    const auto kv = program::ring_decoder_sequence_bindings(
        state, state.state_destination_slot, rows,
        [&](const auto& cache, const auto& images, const Tensor& tables, const Tensor& rows_full,
            const Tensor& rows_ring) {
            return bindings(cache, images, tables, rows_full, rows_ring);
        });
    const std::array<PromptPart, 1> parts{{{.kv = kv, .pieces = conv_pieces(state, len)}}};

    std::optional<speculation::FeatureTap> tap;
    if (state.dflash != nullptr) {
        tap = rounds().prefill_tap(state.dflash->prefill_features.slice(1, 0, t), core.work, s);
    }
    Tensor hidden = core.prefill_hidden.slice(1, 0, t);
    {
        auto scope = core.work.scope();
        const Tensor normed = pass_.forward(core.work, device_ids, positions, {.parts = parts}, s,
                                            tap ? &*tap : nullptr);
        CUDA_CHECK(
            cudaMemcpyAsync(hidden.data, normed.data, hidden.bytes(), cudaMemcpyDeviceToDevice, s));
    }
    if (tap) {
        const std::int32_t appended = program::appended_columns(state, t);
        append_prefill_context(state, tap->sink.slice(1, 0, appended),
                               positions.slice(0, 0, appended));
    }
    const Tensor last = hidden.slice(1, t - 1, 1);
    program::finish_prefill_text(
        state, call, split_frontier, last, traits_.public_tokens,
        [this, s](auto& work, const Tensor& x, Tensor& logits) { pass_.head(work, x, logits, s); });
    timing.begin_wait();
    core.device.synchronize();
    timing.end_wait();
    core.work.reset();
    return {.processed_tokens = len, .finalized = is_last, .timing = timing.finish()};
}

void Inkling2Execution::prefill_joint(std::span<program::JointPrefillRow> rows) const {
    const ops::ScopedInvariantRoutes invariant_routes(invariant_);
    const ops::ScopedPrefillRoutes prefill_routes(true);
    const program::JointPrefillInputs call = program::begin_joint_prefill(rows);
    program::ExecutionCore& core           = rows.front().state.execution;
    const cudaStream_t s                   = core.device.stream;

    const auto& cache    = rows.front().state.text_cache;
    const Tensor& tables = cache.batch_layer_view(0).block_tables;
    std::vector<PromptPart> parts;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto at                  = static_cast<std::int32_t>(r);
        program::PrefillContext& state = rows[r].state;
        if (state.state_source_slot != state.state_destination_slot) { // the rings are copied
            core.state_images.linear().copy_slot(state.state_source_slot,
                                                 state.state_destination_slot, s);
        }
        parts.push_back(
            {.kv     = bindings(cache, core.state_images, tables, call.table_rows.slice(0, at, 1),
                                call.state_slots.slice(0, at, 1)),
             .pieces = conv_pieces(state, rows[r].tokens)});
    }
    const std::int32_t t = call.ids.ne[0];
    std::optional<speculation::FeatureTap> tap;
    if (const auto& dflash = rows.front().state.dflash; dflash != nullptr) {
        tap = rounds().prefill_tap(dflash->prefill_features.slice(1, 0, t), core.work, s);
    }
    Tensor hidden = core.prefill_hidden.slice(1, 0, t);
    {
        auto scope          = core.work.scope();
        const Tensor normed = pass_.forward(core.work, call.ids, call.positions, {.parts = parts},
                                            s, tap ? &*tap : nullptr);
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
        [this, s](auto& work, const Tensor& x, Tensor& logits) { pass_.head(work, x, logits, s); });
}

} // namespace

StateShape state_shape(const Config& config, std::int32_t public_tokens) {
    StateShape out{
        .family           = StateFamily::Inkling2,
        .kv_heads         = config.kv_heads,
        .head_dim         = config.head_dim,
        .sliding_kv_heads = config.kv_heads,
        .sliding_head_dim = config.head_dim,
        .window           = static_cast<std::uint32_t>(config.sliding_window),
        .conv_channels    = config.conv_channels(),
        .query_heads      = config.query_heads,
        .experts          = true,
        .hidden           = config.hidden_size,
        .output_rows      = config.vocab_rows,
        .public_tokens    = public_tokens,
    };
    for (const LayerKind kind : slot_kinds(config)) {
        ++(kind == LayerKind::Full ? out.full_layers : out.sliding_layers);
        ++out.recurrent_layers;
        ++out.layers;
    }
    return out;
}

std::unique_ptr<const ModelExecution>
make_program_execution(const Model& model, const speculation::DFlashDrafter* drafter,
                       DeviceContext& device, std::int32_t public_tokens,
                       std::vector<TokenId> suppressed_tokens, ActivationMode activations,
                       EnginePurpose purpose) {
    (void)device;
    return std::make_unique<const Inkling2Execution>(
        model, drafter, public_tokens, std::move(suppressed_tokens), activations, purpose);
}

WorkspacePlan target_workspace_plan(const Model& model, std::int32_t public_tokens,
                                    const SequencePlanImpl& plan) {
    const auto chunk = static_cast<std::int32_t>(std::min(plan.prefill_chunk, plan.capacity));
    const auto batch = static_cast<std::int32_t>(plan.max_concurrency);
    WorkspacePlan out;
    {
        const ops::ScopedPrefillRoutes prefill(true);
        out.text_prefill = Pass::work_bytes(model, chunk) +
                           ops::sampling_workspace_capacity_bytes(public_tokens, 1, 1);
    }
    out.ordinary_round = Pass::work_bytes(model, batch) +
                         ops::sampling_workspace_capacity_bytes(public_tokens, 1, batch);
    if (plan.causal_scoring) {
        out.causal_score = qwen3_5::detail::causal_score_workspace_bytes(
            model.config().vocab_rows, model.weights().output_head);
    }
    out.general_capacity = std::max({out.text_prefill, out.ordinary_round, out.causal_score});
    out.capacity         = out.general_capacity;
    return out;
}

} // namespace ninferno::models::inkling2
