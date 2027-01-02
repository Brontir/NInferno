#pragma once

// The dense family's execution under the Program (models/dense/program_family.h builds it): the
// target's forward over the Program's state and, with a DFlash drafter, the target's side of its
// rounds (models/speculation/block_rounds.h). Internal to the dense family.

#include "core/device.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "models/dense/config.h"
#include "models/dense/model.h"
#include "models/dense/target.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/model_family.h"
#include "models/speculation/block_rounds.h"
#include "ninferno/ops/dense_fused.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace ninferno::models::dense::detail {

using qwen3_5::detail::DFlashPersistentState;
using qwen3_5::detail::ModelExecution;
using qwen3_5::detail::ModelTraits;
using qwen3_5::detail::PersistentLayout;
using qwen3_5::detail::SequencePlanImpl;
using qwen3_5::detail::WorkspacePlan;
namespace program = qwen3_5::execution;

class DenseExecution final : public ModelExecution, private speculation::BlockTarget {
public:
    DenseExecution(const Model& model, const speculation::DFlashDrafter* drafter,
                   DeviceContext& device, std::int32_t public_tokens,
                   std::vector<TokenId> suppressed_tokens, ActivationMode activations,
                   EnginePurpose purpose);

    [[nodiscard]] const ModelTraits& traits() const noexcept override { return traits_; }
    [[nodiscard]] std::vector<std::string> tune_routes(cudaStream_t stream) const override {
        if (!model_.config().moe) { return {}; }
        return qwen3_5::detail::tune_moe_layers(stream, [&](const auto& tune) {
            for (const auto& layer : model_.weights().layers) {
                if (layer.moe) { tune(*layer.moe, model_.config().moe->op); }
            }
        });
    }
    [[nodiscard]] models::LoadOptions load_options() const override;

    [[nodiscard]] models::VerifyHead* verify_head() const override { return &verify_head_; }

    [[nodiscard]] ExpertCache* expert_cache() const noexcept override {
        return model_.expert_cache();
    }

    // The drafter's backend, None without one.
    [[nodiscard]] SpeculativeBackend speculative_backend() const noexcept {
        return rounds_ ? rounds_->backend() : SpeculativeBackend::None;
    }

    void validate_options(DeviceContext& device, const EngineOptions& options) const override;
    [[nodiscard]] PersistentLayout persistent_layout(const SequencePlanImpl& plan) const override;
    [[nodiscard]] WorkspacePlan workspace_plan(const SequencePlanImpl& plan) const override;

    [[nodiscard]] std::uint32_t prefill_call_tokens(std::uint32_t chunk, std::uint32_t cursor,
                                                    std::uint32_t end) const override;
    [[nodiscard]] program::PrefillChunkResult
    prefill_text_chunk(program::PrefillContext& state, std::span<const TokenId> ids,
                       std::uint32_t nominal_length, std::optional<std::uint32_t> split_frontier,
                       bool finalize_at_end) const override;

    void prefill_joint(std::span<program::JointPrefillRow> rows) const override;

    void output_logits(const Tensor& hidden, Tensor& logits, WorkspaceArena& work,
                       cudaStream_t) const override;

    // Full layers never read a key past the reader; a sliding ring holds the widest call's rows
    // beyond the largest window (ring_capacity).
    [[nodiscard]] std::uint32_t
    uncommitted_row_limit(const SequencePlanImpl& plan) const override;

    void capture_ordinary_decode_batch(program::OrdinaryBatchContext& state,
                                       std::int32_t batch_size,
                                       ops::CausalAttentionExecutionEnvelope envelope,
                                       DecodeGraphDefinition& definition) const override;
    void ordinary_decode_batch(program::OrdinaryBatchContext& state, std::int32_t batch_size,
                               ops::CausalAttentionExecutionEnvelope envelope,
                               DecodeGraphExecutable* executable) const override;

    // The DFlash hooks.
    void append_prefill_context(program::PrefillContext& state, const Tensor& features,
                                const Tensor& positions) const override;
    void dflash_append_context(program::DFlashAppendContext& state, const Tensor& features,
                               const Tensor& positions, const Tensor& commit_counts,
                               const Tensor& lanes, const Tensor& table_rows,
                               ops::KVCacheAppendPrefixExecutionEnvelope envelope) const override;
    void capture_dflash_decode_batch(program::DFlashBatchContext& state, std::int32_t batch_size,
                                     std::uint32_t k, program::DFlashEnvelopes envelopes,
                                     ops::CausalAttentionExecutionEnvelope target_envelope,
                                     DecodeGraphDefinition& definition) const override;
    void dflash_decode_batch(program::DFlashBatchContext& state, std::int32_t batch_size,
                             std::uint32_t k, program::DFlashEnvelopes envelopes,
                             ops::CausalAttentionExecutionEnvelope target_envelope,
                             DecodeGraphExecutable* executable) const override;

private:
    // --- the target (program_family.cpp) ---

    // The context of the session the Program serves (its plan's capacity, the resolved
    // max_context): a LongRoPE model's rotation mode follows it, as under ninferno-dense.
    static std::int32_t session_context(const program::ExecutionCore& core);

    // The most rows one call appends: a prefill chunk, or a speculative verify.
    [[nodiscard]] static std::uint32_t widest_call(const SequencePlanImpl& plan);

    // One binding per layer: a full layer reads the paged pool through `tables` (row rows_full[b]
    // of batch row b), a sliding layer its ring in state image rows_ring[b]. With `stored`, batch
    // row b writes the keys and values of its first stored[b] columns only (a verify's padding).
    [[nodiscard]] std::vector<ops::Gemma4KvLayer>
    bindings(const qwen3_5::PagedKVCache& cache, const qwen3_5::StateImageDevicePool& images,
             const Tensor& tables, const Tensor& rows_full, const Tensor& rows_ring,
             const Tensor& stored = {}) const;

    // The one-sequence bindings of a prefill: its table as a one-row table, its rings in state
    // image `slot`. The two row indices live in `rows` (I32 [2], carved by the caller).
    [[nodiscard]] std::vector<ops::Gemma4KvLayer>
    sequence_bindings(program::PrefillContext& state, std::int32_t slot, Tensor& rows) const;

    std::function<void()> ordinary_body(program::OrdinaryBatchContext& state,
                                        std::int32_t batch_size,
                                        ops::CausalAttentionExecutionEnvelope envelope) const;

    // --- the drafter's rounds (speculation::BlockTarget) ---

    [[nodiscard]] const Weight& draft_table() const override {
        return model_.weights().token_embedding;
    }

    [[nodiscard]] const Projection& draft_head() const override {
        return model_.weights().output_head;
    }

    void draft_logits(WorkspaceArena& work, const Tensor& normed, Tensor& logits,
                      cudaStream_t stream) const override;
    [[nodiscard]] bool places_taps(std::int32_t columns) const override;
    [[nodiscard]] std::size_t verify_bytes(std::int32_t context,
                                           std::int32_t columns) const override;
    void verify(program::DFlashBatchContext& state, const Verify& call,
                const speculation::FeatureTap& tap, const Tensor& hidden) const override;
    void verify_logits(WorkspaceArena& work, const Tensor& hidden, Tensor& logits,
                       const ops::HeadReading* reading, cudaStream_t stream) const override;
    void move_columns(program::DFlashBatchContext& state, const Tensor& table_rows,
                      const Tensor& state_slots, const Tensor& from,
                      const Tensor& to) const override;
    // The rounds, which a drafter alone has.
    [[nodiscard]] const speculation::BlockRounds& rounds() const;

    const Model& model_;
    const Config& c_;
    DensePass pass_;
    mutable models::VerifyHead verify_head_; // mutable: its bound is reserved at the start
    bool invariant_; // ActivationMode::Exact: the invariant route profile
    EnginePurpose purpose_;
    ModelTraits traits_;
    std::vector<std::uint32_t> index_; // each target layer's place among its kind
    std::uint32_t full_layers_    = 0;
    std::uint32_t sliding_layers_ = 0;
    std::optional<speculation::BlockRounds> rounds_; // with a drafter
};

} // namespace ninferno::models::dense::detail
