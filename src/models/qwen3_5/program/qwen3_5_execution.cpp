#include "models/qwen3_5/program/qwen3_5_execution.h"

#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/prefill_cuts.h"
#include "ninferno/ops/qwen4_hc.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/suppress_tokens.h"
#include "spec/engine_support.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::models::qwen3_5::detail {

VisionControlPlan ModelExecution::plan_vision_control(const PreparedPromptData&) const {
    throw std::invalid_argument("this model has no Vision encoder");
}

std::size_t ModelExecution::vision_item_workspace_bytes(std::size_t, std::size_t,
                                                        const VisionWorkspacePlan&) const {
    throw std::invalid_argument("this model has no Vision encoder");
}

std::unique_ptr<execution::VisionPrefill>
ModelExecution::begin_vision_prefill(DeviceContext&, DeviceSpan, const VisionWorkspacePlan&,
                                     PreparedPromptData&, const VisionPrefillPlan&,
                                     std::size_t&) const {
    throw std::invalid_argument("this model has no Vision encoder");
}

execution::PrefillChunkResult
ModelExecution::prefill_multimodal_chunk(execution::PrefillContext&, const PreparedPromptData&,
                                         execution::VisionPrefill&, std::uint32_t,
                                         std::optional<std::uint32_t>, bool) const {
    throw std::invalid_argument("this model has no Vision encoder");
}

void ModelExecution::prefill_joint(std::span<execution::JointPrefillRow>) const {
    throw std::invalid_argument("this model reads one prompt a call");
}

void ModelExecution::sample_from_hidden(execution::PrefillContext& state, const Tensor& hidden,
                                        std::int32_t absolute_position,
                                        std::int32_t purpose) const {
    if (hidden.dtype != DType::BF16 || hidden.ne[0] != traits().hidden || hidden.ne[1] != 1 ||
        hidden.ne[2] != 1 || hidden.ne[3] != 1 || hidden.data == nullptr) {
        throw std::invalid_argument("sample_from_hidden requires BF16 [hidden,1]");
    }
    execution::ExecutionCore& core = state.execution;
    core.work.reset();
    Tensor logits = core.io.logits.slice(1, 0, 1);
    output_logits(hidden, logits, core.work, core.device.stream);
    ops::suppress_tokens(logits, traits().suppressed_tokens, core.device.stream);
    CUDA_CHECK(cudaMemcpyAsync(core.io.pos.data, &absolute_position, sizeof(absolute_position),
                               cudaMemcpyHostToDevice, core.device.stream));
    ops::sample(logits, core.io.token, traits().public_tokens, state.sampling, core.io.pos, purpose,
                core.work, core.device.stream);
    ops::token_logprobs(logits, core.io.token, traits().public_tokens, state.sampling,
                        core.io.token_logprobs, core.device.stream);
    core.work.reset();
}

namespace {

[[noreturn]] void no_backend(const char* backend) {
    throw std::logic_error(std::string("this model family does not run the ") + backend +
                           " speculative backend");
}

} // namespace

void ModelExecution::mtp_bridge_and_propose(execution::PrefillContext&, const Tensor&,
                                            const Tensor&, std::int32_t,
                                            std::span<const std::int32_t>, bool) const {
    no_backend("MTP");
}

void ModelExecution::mtp_bridge_multimodal(execution::PrefillContext&, const PreparedPromptData&,
                                           execution::VisionPrefill&,
                                           const execution::MtpBridgeInput&) const {
    no_backend("MTP");
}

void ModelExecution::capture_mtp_decode_batch(execution::MtpBatchContext&, std::int32_t,
                                              std::uint32_t, execution::MtpCausalAttentionEnvelopes,
                                              DecodeGraphDefinition&) const {
    no_backend("MTP");
}

void ModelExecution::mtp_decode_batch(execution::MtpBatchContext&, std::int32_t, std::uint32_t,
                                      execution::MtpCausalAttentionEnvelopes,
                                      DecodeGraphExecutable*) const {
    no_backend("MTP");
}

void ModelExecution::append_prefill_context(execution::PrefillContext&, const Tensor&,
                                            const Tensor&) const {
    no_backend("DFlash");
}

void ModelExecution::dflash_append_context(execution::DFlashAppendContext&, const Tensor&,
                                           const Tensor&, const Tensor&, const Tensor&,
                                           const Tensor&,
                                           ops::KVCacheAppendPrefixExecutionEnvelope) const {
    no_backend("DFlash");
}

void ModelExecution::capture_dflash_decode_batch(execution::DFlashBatchContext&, std::int32_t,
                                                 std::uint32_t, execution::DFlashEnvelopes,
                                                 ops::CausalAttentionExecutionEnvelope,
                                                 DecodeGraphDefinition&) const {
    no_backend("DFlash");
}

void ModelExecution::dflash_decode_batch(execution::DFlashBatchContext&, std::int32_t,
                                         std::uint32_t, execution::DFlashEnvelopes,
                                         ops::CausalAttentionExecutionEnvelope,
                                         DecodeGraphExecutable*) const {
    no_backend("DFlash");
}

Qwen35Execution::Qwen35Execution(const execution::Parameters& parameters)
    : parameters_(parameters),
      traits_{
          // Qwen4 carries its whole hyper-connection residual (TextContext::carried_hidden).
          .hidden =
              execution::dimension(parameters.model.config().text.qwen4
                                       ? parameters.model.config().text.qwen4->hc.residual_width(
                                             parameters.model.config().text.hidden_size)
                                       : parameters.model.config().text.hidden_size),
          .output_rows   = execution::dimension(parameters.model.config().text.vocab_size),
          .public_tokens = execution::dimension(parameters.model.resources().public_token_count),
          .suppressed_tokens = parameters.model.resources().suppressed_tokens,
          .weight_bytes      = parameters.model.storage_stats().device_capacity_bytes,
          .draft_feature_rows =
              parameters.draft ? parameters.draft->feature_projection.weight.k : 0,
          .max_positions =
              parameters.draft
                  ? std::min<std::uint64_t>(parameters.model.config().text.max_position_embeddings,
                                            parameters.model.config().draft->position_capacity())
                  : parameters.model.config().text.max_position_embeddings,
          .copy_rounds    = family_copy_rounds(models::StateFamily::Qwen35),
          .side_drafts    = family_side_drafts(parameters.model.config().text.qwen4
                                                   ? models::StateFamily::Qwen4
                                                   : models::StateFamily::Qwen35),
          .joined_prefill = family_joins_prefill(parameters.model.config().text.qwen4
                                                     ? models::StateFamily::Qwen4
                                                     : models::StateFamily::Qwen35) &&
                            !execution::debug_prefill_cuts_set(),
          .joint_prompts     = !parameters.model.config().text.qwen4,
          .heads_write_image = parameters.model.config().text.qwen4.has_value(),
      },
      invariant_(parameters.model.options().activations == ActivationMode::Exact) {}

models::LoadOptions Qwen35Execution::load_options() const { return parameters_.model.options(); }

void Qwen35Execution::validate_options(DeviceContext& device, const EngineOptions& options) const {
    validate_qwen3_5_options(parameters_, device, options);
    // The DFlash and DFlash2 rounds draft the anchor and the round's K drafts only
    // (execution/draft.cpp), at every width; spec/engine_support.h tells the products so.
    static_assert(!spec::engine_support("qwen3_5_text").dflash_block_width &&
                  !spec::engine_support("qwen3_5_moe_text").dflash_block_width);
    const auto block = [](DFlashDraftWidth width) { return width == DFlashDraftWidth::Block; };
    if (block(options.speculative.draft_width) ||
        std::any_of(options.speculative.load.begin(), options.speculative.load.end(),
                    [&](const SpeculationLoad& bound) { return block(bound.draft_width); })) {
        throw std::invalid_argument(
            "Qwen 3.5's DFlash drafters draft only the round's K + 1 columns (draft width "
            "drafts)");
    }
}

PersistentLayout Qwen35Execution::persistent_layout(const SequencePlanImpl& plan) const {
    return qwen3_5_persistent_layout(parameters_, plan);
}

// --activations exact: every call under the invariant route profile
// (ninferno/ops/prefill_routes.h), the capacity queries of the workspace plan included, as the
// Gemma 4, dense and Nemotron-H families size theirs. Without it a projection on the generic path
// (NVFP4 outside sm_120a, GGUF weights on every card) sums a column in another order at a decode or
// verify width than in a prefill.
WorkspacePlan Qwen35Execution::workspace_plan(const SequencePlanImpl& plan) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    return qwen3_5_workspace_plan(parameters_, plan);
}

VisionControlPlan Qwen35Execution::plan_vision_control(const PreparedPromptData& prompt) const {
    return qwen3_5::plan_vision_control(prompt, *parameters_.model.config().vision);
}

std::size_t Qwen35Execution::vision_item_workspace_bytes(std::size_t patches,
                                                         std::size_t merged_tokens,
                                                         const VisionWorkspacePlan& plan) const {
    return execution::VisionContext::workspace_bytes(
        *parameters_.model.config().vision, *parameters_.vision, patches, merged_tokens, plan);
}

std::unique_ptr<execution::VisionPrefill>
Qwen35Execution::begin_vision_prefill(DeviceContext& device, DeviceSpan workspace,
                                      const VisionWorkspacePlan& workspace_plan,
                                      PreparedPromptData& prompt, const VisionPrefillPlan& plan,
                                      std::size_t& handoff_peak_bytes) const {
    return std::make_unique<execution::VisionPrefillSession>(
        device, parameters_, workspace, workspace_plan, prompt, plan, handoff_peak_bytes);
}

std::uint32_t Qwen35Execution::joined_call_tokens(std::uint32_t chunk, std::uint32_t cursor,
                                                  std::uint32_t end,
                                                  std::span<const std::uint32_t> frontiers) const {
    // Exact activations run the recurrence token by token: it may stop anywhere.
    if (invariant_) { return prefill_call_tokens(chunk, cursor, end); }
    return execution::joined_call_end(chunk, cursor, end, frontiers) - cursor;
}

std::uint32_t Qwen35Execution::prefill_call_tokens(std::uint32_t chunk, std::uint32_t cursor,
                                                   std::uint32_t end) const {
    return execution::prefill_call_tokens(chunk, cursor, end);
}

execution::PrefillChunkResult Qwen35Execution::prefill_text_chunk(
    execution::PrefillContext& state, std::span<const TokenId> ids, std::uint32_t nominal_length,
    std::optional<std::uint32_t> split_frontier, bool finalize_at_end) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    return execution::prefill_text_chunk(state, ids, nominal_length, split_frontier,
                                         finalize_at_end);
}

void Qwen35Execution::prefill_joint(std::span<execution::JointPrefillRow> rows) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    execution::prefill_joint(rows);
}

execution::PrefillChunkResult Qwen35Execution::prefill_multimodal_chunk(
    execution::PrefillContext& state, const PreparedPromptData& prompt,
    execution::VisionPrefill& vision, std::uint32_t nominal_length,
    std::optional<std::uint32_t> split_frontier, bool finalize_at_end) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    return execution::prefill_multimodal_chunk(
        state, prompt, static_cast<execution::VisionPrefillSession&>(vision), nominal_length,
        split_frontier, finalize_at_end);
}

void Qwen35Execution::output_logits(const Tensor& hidden, Tensor& logits, WorkspaceArena& work,
                                    cudaStream_t stream) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    const auto& config = parameters_.model.config().text;
    if (parameters_.qwen4 && config.qwen4) {
        // Qwen4: the carried hidden is the final residual (BF16 [S*H, T]); the head mixer
        // (widened from it) gives the head's input, as the prefill's and decode's own heads.
        const auto h    = execution::dimension(config.hidden_size);
        const auto T    = hidden.ne[1];
        auto scope      = work.scope();
        Tensor residual = work.alloc(DType::FP32, {traits_.hidden, T});
        Tensor head     = work.alloc(DType::BF16, {h, T});
        const auto& mix = parameters_.qwen4->head;
        ops::Qwen4HcEntryInputs entry{ops::Qwen4HcEntry::Widen, Tensor{}, hidden, Tensor{}};
        ops::Qwen4HcMixOutputs out{residual, head, Tensor{}};
        {
            auto mix_scope = work.scope();
            ops::qwen4_hc_mix(entry, mix.weights, config.rms_norm_eps, mix.policy, out, work,
                              stream);
        }
        execution::project(head, parameters_.text.output_head, logits, work, stream);
        return;
    }
    execution::project(hidden, parameters_.text.output_head, logits, work, stream);
}

void Qwen35Execution::mtp_bridge_and_propose(execution::PrefillContext& state,
                                             const Tensor& next_token,
                                             const Tensor& previous_hidden, std::int32_t position,
                                             std::span<const std::int32_t> rope_position,
                                             bool build_proposal) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    execution::mtp_bridge_and_propose(state, next_token, previous_hidden, position, rope_position,
                                      build_proposal);
}

void Qwen35Execution::mtp_bridge_multimodal(execution::PrefillContext& state,
                                            const PreparedPromptData& prompt,
                                            execution::VisionPrefill& vision,
                                            const execution::MtpBridgeInput& bridge) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    execution::mtp_bridge_multimodal(
        state, prompt, static_cast<execution::VisionPrefillSession&>(vision), bridge);
}

void Qwen35Execution::capture_ordinary_decode_batch(execution::OrdinaryBatchContext& state,
                                                    std::int32_t batch_size,
                                                    ops::CausalAttentionExecutionEnvelope envelope,
                                                    DecodeGraphDefinition& definition) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    execution::capture_ordinary_decode_batch(state, batch_size, envelope, definition);
}

void Qwen35Execution::ordinary_decode_batch(execution::OrdinaryBatchContext& state,
                                            std::int32_t batch_size,
                                            ops::CausalAttentionExecutionEnvelope envelope,
                                            DecodeGraphExecutable* executable) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    execution::ordinary_decode_batch(state, batch_size, envelope, executable);
}

void Qwen35Execution::capture_mtp_decode_batch(execution::MtpBatchContext& state,
                                               std::int32_t batch_size, std::uint32_t k,
                                               execution::MtpCausalAttentionEnvelopes envelopes,
                                               DecodeGraphDefinition& definition) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    const ops::ScopedRoundLanes lanes(batch_size); // the drafter's calls too
    execution::capture_mtp_decode_batch(state, batch_size, k, envelopes, definition);
}

void Qwen35Execution::mtp_decode_batch(execution::MtpBatchContext& state, std::int32_t batch_size,
                                       std::uint32_t k,
                                       execution::MtpCausalAttentionEnvelopes envelopes,
                                       DecodeGraphExecutable* executable) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    const ops::ScopedRoundLanes lanes(batch_size); // the drafter's calls too
    execution::mtp_decode_batch(state, batch_size, k, envelopes, executable);
}

void Qwen35Execution::append_prefill_context(execution::PrefillContext& state,
                                             const Tensor& features,
                                             const Tensor& positions) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    execution::append_prefill_context(state, features, positions);
}

void Qwen35Execution::recommit_round(execution::ExecutionCore& core, const PagedKVCache& text_cache,
                                     const PagedKVCache* mtp_cache,
                                     const execution::VerifiedRows& rows,
                                     const Tensor& last) const {
    if (!parameters_.qwen4) { return; }
    execution::TextContext card(core.device, parameters_, core.work, {}, core.state_images.linear(),
                                core.io, core.prefill_hidden, core.prefill_chunk, 0, {},
                                &text_cache, mtp_cache);
    card.bind_qwen4_state(core.qwen4_state);
    card.qwen4_recommit_round(rows.ids, rows.cache_positions, rows.rope_positions,
                              rows.valid_columns, rows.text_kv_table_rows,
                              rows.mtp_kv_table_rows.data != nullptr ? &rows.mtp_kv_table_rows
                                                                     : nullptr,
                              rows.state_destination_slots, last);
}

void Qwen35Execution::dflash_append_context(
    execution::DFlashAppendContext& state, const Tensor& features, const Tensor& positions,
    const Tensor& commit_counts, const Tensor& lanes, const Tensor& table_rows,
    ops::KVCacheAppendPrefixExecutionEnvelope envelope) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    execution::dflash_append_context(state, features, positions, commit_counts, lanes, table_rows,
                                     envelope);
}

void Qwen35Execution::capture_dflash_decode_batch(
    execution::DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
    execution::DFlashEnvelopes envelopes, ops::CausalAttentionExecutionEnvelope target_envelope,
    DecodeGraphDefinition& definition) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    const ops::ScopedRoundLanes lanes(batch_size); // the drafter's calls too
    execution::capture_dflash_decode_batch(state, batch_size, k, envelopes, target_envelope,
                                           definition);
}

void Qwen35Execution::dflash_decode_batch(execution::DFlashBatchContext& state,
                                          std::int32_t batch_size, std::uint32_t k,
                                          execution::DFlashEnvelopes envelopes,
                                          ops::CausalAttentionExecutionEnvelope target_envelope,
                                          DecodeGraphExecutable* executable) const {
    const ops::ScopedInvariantRoutes routes(invariant_);
    const ops::ScopedRoundLanes lanes(batch_size); // the drafter's calls too
    execution::dflash_decode_batch(state, batch_size, k, envelopes, target_envelope, executable);
}

std::unique_ptr<const ModelExecution>
make_qwen3_5_execution(const execution::Parameters& parameters) {
    return std::make_unique<const Qwen35Execution>(parameters);
}

} // namespace ninferno::models::qwen3_5::detail
