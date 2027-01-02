#pragma once

// The rounds of a DFlash or DFlash2 drafter (models/speculation/dflash.h) under the Program,
// whatever the target's family: the drafter's context append behind a prefill chunk and at the
// start of a round, its block pass, and the round around the target's verify. The family says what
// its target does (BlockTarget) and keeps the Program's hooks, the route profiles among them.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/planning/sequence_plan.h"
#include "models/speculation/dflash.h"
#include "models/speculation/draft_target.h"
#include "ninferno/ops/dense_fused.h"
#include "ninferno/ops/pruned_head.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ninferno::models::speculation {

namespace program = qwen3_5::execution;

// The target's side of a block drafter's round.
class BlockTarget {
public:
    // A verify of `batch` rows of the same number of columns.
    struct Verify {
        Tensor ids, positions; // I32 [T * B]
        std::int32_t batch = 1;
        Tensor table_rows;  // I32 [B]: each row's in the paged pool's tables
        Tensor state_slots; // I32 [B]: each row's state image
        Tensor stored;      // I32 [B]: the columns whose state the row writes
        // I32 [T * B] or null: where each column stands in its text, with side drafts beside the
        // chain; `positions` says where its keys and values go.
        const Tensor* places = nullptr;
        ops::CausalAttentionExecutionEnvelope envelope;
    };

    virtual ~BlockTarget() = default;

    // An RMSNorm of the table's rows; no weight: none.
    struct EmbeddingNorm {
        Tensor weight;
        float eps = 0;
    };

    // The token table the drafter's block embeds from, the target's norm behind it where the
    // drafter was trained behind that too, and the head it scores with.
    [[nodiscard]] virtual const Weight& draft_table() const = 0;
    [[nodiscard]] virtual EmbeddingNorm draft_embedding_norm() const;
    [[nodiscard]] virtual const Projection& draft_head() const = 0;
    // The head without a monotonic multiplier or soft cap.
    virtual void draft_logits(WorkspaceArena& work, const Tensor& normed, Tensor& logits,
                              cudaStream_t stream) const = 0;

    // Whether a verify of `columns` columns puts its taps into the lanes itself
    // (FeatureTap::lanes), and the workspace of one.
    [[nodiscard]] virtual bool places_taps(std::int32_t columns) const;
    [[nodiscard]] virtual std::size_t verify_bytes(std::int32_t context,
                                                   std::int32_t columns) const = 0;
    // The forward of a round, its final-normed hidden into `hidden` BF16 [H, T * B].
    virtual void verify(program::DFlashBatchContext& state, const Verify& call,
                        const FeatureTap& tap, const Tensor& hidden) const = 0;
    // The head of that verify. `reading`: what the round reads of its logits; null: any row.
    virtual void verify_logits(WorkspaceArena& work, const Tensor& hidden, Tensor& logits,
                               const ops::HeadReading* reading, cudaStream_t stream) const = 0;
    // The state of an accepted side draft, from its column's place to its place in the text
    // (ops::gemma4_kv_move). A family without side drafts has none to move.
    virtual void move_columns(program::DFlashBatchContext& state, const Tensor& table_rows,
                              const Tensor& state_slots, const Tensor& from,
                              const Tensor& to) const;
};

struct BlockShape {
    std::int32_t hidden        = 0;
    std::int32_t logits        = 0; // the head's rows
    std::int32_t layers        = 0; // as a drafter counts them (num_target_layers)
    std::int32_t places        = 0; // that it may tap: the forward's FeatureTap slots
    std::int32_t public_tokens = 0; // the ids a round may draft and accept
    std::vector<TokenId> suppressed_tokens; // but these (ModelTraits::suppressed_tokens)
    // The target's scale and soft cap of its logits (ops::logit_softcap), 0: none.
    float softcap = 0.0F, logit_multiplier = 1.0F;
};

// The state a drafter keeps (DrafterStateShape): `feature_rows` the rows of one pending feature
// column, `prefill_feature_rows` those of a prefill one.
[[nodiscard]] DrafterStateShape drafter_state_shape(const DFlashConfig& config,
                                                    std::int32_t feature_rows,
                                                    std::int32_t prefill_feature_rows);

class BlockRounds {
public:
    // Refuses a drafter the Program's round cannot run. Both must outlive it.
    BlockRounds(const DFlashDrafter& drafter, const BlockTarget& target, const BlockShape& shape);

    [[nodiscard]] const DFlashDrafter& drafter() const noexcept { return drafter_; }

    // DFlash2 for a drafter with a candidate selector, DFlash for another.
    [[nodiscard]] SpeculativeBackend backend() const noexcept;

    // Refuses options whose rounds the drafter's block does not hold.
    void validate(const SpeculativeOptions& options) const;

    // Rows of a round's pending feature column (taps x H), and of a prefill chunk's: H when the
    // projection is split by tap.
    [[nodiscard]] std::int32_t feature_rows() const noexcept { return feature_rows_; }

    [[nodiscard]] std::int32_t prefill_feature_rows() const;

    // The drafter's part of the state a family lays out.
    [[nodiscard]] DrafterStateShape state_shape() const {
        return drafter_state_shape(drafter_.config(), feature_rows_, prefill_feature_rows());
    }

    // The arenas of `plan`'s rounds and appends (dflash_context, dflash_round,
    // dflash_round_append).
    void workspace(const qwen3_5::detail::SequencePlanImpl& plan,
                   qwen3_5::detail::WorkspacePlan& out) const;
    // What a prefill chunk's split projection adds to its forward (a slice's linear or
    // linear_add); 0 when the projection is not split.
    [[nodiscard]] std::size_t prefill_tap_bytes(std::int32_t chunk) const;

    // A prefill chunk's tap into `sink`: its feature projection BF16 [H, T] when the drafter's is
    // split by tap (accumulated as the forward reaches each tapped place, in their order: the first
    // tap's slice stores, each later one adds with linear_add, one BF16 rounding of the sum per
    // tap), else the tapped features themselves.
    [[nodiscard]] FeatureTap prefill_tap(const Tensor& sink, WorkspaceArena& work,
                                         cudaStream_t stream) const;

    // Appends a prefill chunk's features (prefill_tap's sink) at `positions`.
    void append_prefill(program::PrefillContext& state, const Tensor& features,
                        const Tensor& positions) const;

    // Appends committed target features BF16 [taps*H, W, B] (a prefill chunk, B = 1, or a round's
    // compacted ragged batch) to the drafter's context: context_norm(feature_projection(x)), then
    // each layer's context key (key norm, RoPE) and value, the first commit_counts[b] columns of
    // row b at positions[:, b] into lane lanes[b] (local layers) or KV row table_rows[b] (full).
    // `projected`: `features` is already feature_projection(x) BF16 [H, W, 1] (prefill_tap()).
    void append_context(program::ExecutionCore& core,
                        qwen3_5::detail::DFlashPersistentState& dflash, const Tensor& features,
                        const Tensor& positions, const Tensor& commit_counts, const Tensor& lanes,
                        const Tensor& table_rows,
                        ops::KVCacheAppendPrefixExecutionEnvelope envelope,
                        bool projected = false) const;

    // The round: the append of the last round's accepted features, the proposal, the target's
    // verify with the feature tap and the accept.
    [[nodiscard]] std::function<void()>
    round(program::DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
          program::DFlashEnvelopes envelopes,
          ops::CausalAttentionExecutionEnvelope target_envelope) const;

private:
    using DFlashPersistentState = qwen3_5::detail::DFlashPersistentState;
    using SequencePlanImpl      = qwen3_5::detail::SequencePlanImpl;
    using WorkspacePlan         = qwen3_5::detail::WorkspacePlan;

    // Refuses a drafter the Program's DFlash round cannot run: a block wider than the round's 16
    // columns, sliding layers causal inside the block (the round's sliding attention is the block
    // mask), or a pairing its loader did not establish.
    void check() const;

    // The tap of the drafter's features into `sink` (BF16 [taps*H, T]): a round's verify.
    [[nodiscard]] FeatureTap feature_tap(const Tensor& sink) const;
    // The split projection accepts interleaved BF16 [taps*H, C] or contiguous planes
    // [H, W, B, taps] with C = W * B. Each tap's rows pass through its slice, summed in
    // their places' order into `out` BF16 [H, C].
    void project_features(WorkspaceArena& work, const Tensor& features, Tensor& out,
                          cudaStream_t stream) const;

    // A drafter layer's q/k/v preparation (dense_qkv_prepare) at `positions`: its key and value
    // biases, the per-head key norm and the drafter's rotation; the caller adds the queries.
    [[nodiscard]] ops::DenseQkvPrepare qkv_prepare(const DFlashLayer& weights,
                                                   const Tensor& positions) const;
    // Context keys and values [D, Hkv, C] of a layer from its projected ones [Hkv*D, C] (row
    // slices allowed): bias, key norm and rotation of the keys, bias of the values.
    void prepare_keys_values(const DFlashLayer& weights, const Tensor& key_src,
                             const Tensor& value_src, const Tensor& positions, Tensor key,
                             Tensor value, cudaStream_t stream) const;

    // The drafter's block pass: the anchor and block_size - 1 mask tokens at each row's frontier
    // through every drafter layer over its committed context, then the target's head on columns
    // 1..k, whose argmax rows (or the selector's path through its best) are the round's drafts.
    void propose(program::DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                 program::DFlashEnvelopes envelopes) const;

    [[nodiscard]] std::size_t context_bytes(std::int32_t width, std::int32_t batch,
                                            bool compact_input) const;
    [[nodiscard]] std::size_t proposal_bytes(std::uint32_t capacity, std::int32_t drafts,
                                             std::int32_t batch) const;

    const DFlashDrafter& drafter_;
    const BlockTarget& target_;
    BlockShape shape_;
    std::int32_t feature_rows_ = 0;
    // Each of the target's places' row block in the tapped features (-1: untapped), the row blocks
    // in the places' order, and whether the feature projection is split by tap
    // (DFlashWeights::feature_slices).
    std::vector<std::int32_t> tap_slots_;
    std::vector<std::int32_t> tap_order_;
    bool split_features_ = false;
    // Each drafter layer's place among its kind (its ring, or its plane of the full pool).
    std::vector<std::uint32_t> drafter_index_;
    std::uint32_t drafter_local_layers_ = 0;
    std::uint32_t drafter_full_layers_  = 0;
};

} // namespace ninferno::models::speculation
