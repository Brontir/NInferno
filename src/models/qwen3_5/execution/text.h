#pragma once
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/execution/prefill_calls.h"


#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "ninferno/ops/gdn_replay.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninferno/ops/draft_choices.h"
#include "ninferno/ops/gated_delta_net.h"
#include "ninferno/ops/pruned_head.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/softmax_attention.h"
#include "ninferno/ops/qwen4_ple.h"
#include "ninferno/ops/qwen4_qsa.h"
#include "ninferno/ops/sparse_moe.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/round_buffers.h"

#include <stdexcept>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "models/qwen3_5/execution/qwen4.h"

namespace ninferno::models::qwen3_5::execution {

using Phase = qwen3_5::TextPhase;

enum class GdnStateAction : std::uint8_t {
    UpdateInPlace,
    RecordForReplay,
};

struct NullTap {
    static constexpr bool enabled = false;
};

struct PrefillChunkResult {
    std::uint32_t processed_tokens = 0;
    bool finalized                 = false;
    runtime::ExecutionTiming timing;
};

// One request's tokens in a joint prefill call (TextContext::prefill_rows).
struct PrefillRow {
    std::span<const int> token_ids; // its whole prompt
    std::uint32_t begin  = 0;       // the first token the call reads
    std::uint32_t tokens = 0;
    // Ascending; its recurrence starts a new run of blocks at each (cut_prefill_parts).
    std::span<const std::uint32_t> execution_frontiers;
    // The captures it runs past: its state at the first goes to its destination, those at the next
    // ones and at its end to `passed_states` from `passed_slot` on.
    std::span<const std::uint32_t> passed_frontiers;
    LinearAttentionStatePool* passed_states = nullptr;
    Tensor passed_history; // Qwen4's planes of them (PrefillAheadLayout::history)
    std::int32_t passed_slot            = 0;
    std::int32_t state_source_slot      = 0;
    std::int32_t state_destination_slot = 0;
    std::int32_t rope_delta             = 0;
    std::int32_t kv_table_row           = 0;
    std::int32_t backend_kv_table_row   = 0; // Qwen4's MTP block's
    qwen3_5::PagedKVCacheView mtp_kv;
    const ops::SamplingConfig* sampling = nullptr;

    // The call reaches the prompt's end: it gives the row its first token.
    [[nodiscard]] bool finalizes() const noexcept { return begin + tokens == token_ids.size(); }
};

struct DFlashFeatureSink {
    static constexpr bool enabled = true;
    using PrefillConsumer         = std::function<void(const Tensor&, const Tensor&, bool)>;

    Tensor* features                  = nullptr;
    Tensor* positions                 = nullptr;
    Tensor* batch_features            = nullptr;
    const Tensor* batch_lanes         = nullptr;
    const Tensor* batch_valid_columns = nullptr;
    std::int32_t batch_width          = 0;
    std::int32_t batch_size           = 0;
    std::span<const std::uint32_t> layers;
    PrefillConsumer consume_prefill;
    std::uint32_t captured_mask = 0;
    std::int32_t active_tokens  = 0;

    void begin(const Tensor& value);
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream);
    void consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint);

private:
    Tensor feature_slice(std::size_t index, const Tensor& value) const;
};

class VisionPrefillSession;

// Where a Qwen4 call's PLE layer finds its n-gram tokens and convolution state
// (ninferno/ops/qwen4_ple.h): the token form, the state, the rows a sequence.
struct Qwen4QsaRowsView {
    ops::Qwen4QsaRows rows;
    std::int32_t width = 0;
    std::int32_t batch = 0;
};

struct Qwen4PleCall {
    ops::Qwen4PleTokens tokens;
    ops::Qwen4PleConvState state;
    ops::Qwen4PleRound round;
    std::int32_t rows_per_sequence = 0;
    std::int32_t sequences         = 0;
};

class TextContext {
public:
    TextContext(DeviceContext& ctx, const execution::Parameters& weights, WorkspaceArena& work,
                qwen3_5::PagedKVCacheView kv, LinearAttentionStatePool& state,
                qwen3_5::RoundState& io, Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                std::uint32_t text_kv_base,
                qwen3_5::PagedKVCacheView mtp_kv           = qwen3_5::PagedKVCacheView(),
                const qwen3_5::PagedKVCache* batch_text_kv = nullptr,
                const qwen3_5::PagedKVCache* batch_mtp_kv  = nullptr,
                std::int32_t rope_delta                    = 0);
    ~TextContext();

    TextContext(const TextContext&) = delete;

    // The program's Qwen4 state, before any Qwen4 call (configure_text_card's callers).
    void bind_qwen4_state(Qwen4RuntimeState* state) noexcept { q4_state_ = state; }
    TextContext& operator=(const TextContext&) = delete;

    void set_proposal_head(const LinearParameters* weight, const std::int32_t* ids,
                           int count) noexcept {
        proposal_head_     = weight;
        proposal_head_ids_ = ids;
        proposal_head_n_   = count;
    }

    void set_sampling(const ops::SamplingConfig* config) noexcept { sampling_config_ = config; }

    void set_prefill_split_frontier(std::int64_t position) noexcept {
        prefill_split_frontier_ = position;
    }

    // Of a call that runs over its prompt's execution frontiers: those, and the ones it passes for
    // checkpoints with a pool for the recurrent states past the first (PrefillContext).
    void set_joined_prefill(std::span<const std::uint32_t> execution_frontiers,
                            std::span<const std::uint32_t> passed_frontiers,
                            LinearAttentionStatePool* passed_states,
                            const Tensor& passed_history = {}) noexcept {
        execution_frontiers_ = execution_frontiers;
        passed_frontiers_    = passed_frontiers;
        passed_states_       = passed_states;
        passed_history_      = passed_history;
    }

    void set_rewrite_checkpoint_hidden_output(Tensor* output) noexcept {
        rewrite_checkpoint_hidden_output_ = output;
    }

    void set_mtp_proposal_extent(std::uint32_t extent) noexcept { mtp_proposal_extent_ = extent; }

    void set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot);
    // `owed_folds`: of the states that a recording call reads, null where every one is whole.
    void set_gdn_state_action(GdnStateAction action, const GdnReplayRecords* replay_records,
                              const ops::GdnOwedFolds* owed_folds = nullptr);

    [[nodiscard]] const LinearParameters* proposal_head() const noexcept { return proposal_head_; }

    [[nodiscard]] int proposal_head_n() const noexcept { return proposal_head_n_; }

    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(const qwen3_5::PreparedPromptData& input, std::uint32_t begin,
                  std::uint32_t nominal_length, VisionPrefillSession& vision, bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   VisionPrefillSession& vision,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    // One call over the rows of several requests, one behind the other: the matrices read their
    // weights once for all of them, the attention and the recurrence run a row at a time. The rows
    // that reach their prompts' ends leave, in the order of the rows, their last hidden, first
    // token, its log probabilities and (`propose`) the MTP head's first draft in columns
    // 0, 1, .. of the ordinary round's `hidden`, `sampled_tokens`, `logprobs` and `step_tokens`.
    // The caller waits for the device. Not for Qwen4.
    void prefill_rows(std::span<const PrefillRow> rows, bool propose);
    void prefill_rows(std::span<const PrefillRow> rows, bool propose, DFlashFeatureSink& sink);
    void ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                               const Tensor& rope_positions, const Tensor& kv_table_rows,
                               const Tensor& linear_state_source_slots,
                               const Tensor& linear_state_destination_slots,
                               ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                               Tensor& logits, const ops::SamplingConfig* sampling,
                               Tensor* continuation = nullptr);
    // `sampling`: the rows' on the device, the acceptance's; null: every row is greedy.
    // `target_tokens` is acceptance scratch, defined only for the greedy requests.
    // `sides`: columns beside the rows' chains (side drafts), their places counted as
    // cache_positions are.
    // With raw_columns, only the consumed raw prefix is defined.
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens,
                             const ops::SamplingConfig* sampling,
                             const ops::GdnSideColumns* sides = nullptr,
                             const std::int32_t* raw_columns  = nullptr);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens,
                             const ops::SamplingConfig* sampling, DFlashFeatureSink& sink,
                             const ops::GdnSideColumns* sides = nullptr,
                             const std::int32_t* raw_columns  = nullptr);
    // Every attention layer's keys and values of batch row b from position from[b] to to[b]
    // (ops::causal_kv_move).
    void move_text_keys(const Tensor& kv_table_rows, const Tensor& from, const Tensor& to);
    void mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                  const Tensor& cache_positions, const Tensor& rope_positions,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  ops::CausalAttentionExecutionEnvelope envelope,
                                  Tensor& mtp_hidden, const Tensor* commit_slots = nullptr);
    // `choices` also takes the step's best tokens.
    void mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens,
                           ops::DraftChoices* choices = nullptr);

    // For a one-column Qwen4 prefix bridge, fill the two position views
    // alongside the commit count and state slot. Axes live on the host.
    struct BridgeInput {
        int position;
        const int* axes;
    };

    void mtp_forward_batch(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                           ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                           int logits_column, Tensor* logits, Tensor* draft_token,
                           const Tensor* explicit_rope_positions = nullptr,
                           const Tensor* input_embeddings        = nullptr,
                           const BridgeInput* bridge             = nullptr);
    // Qwen4: after a verify round's acceptance, its PLE and QSA state along each sequence's
    // accepted rows (`accepted` device I32 [B]: the drafts each accepted).
    void qwen4_commit_round(const Tensor& ids, const Tensor& cache_positions,
                            const Tensor& rope_positions, const Tensor& valid_columns,
                            const Tensor& kv_table_rows, const Tensor& source_slots,
                            const Tensor& destination_slots, const Tensor& accepted);
    // The same again from what the round found, along rows 0 .. last[b] (device I32 [B]): the
    // request ended inside the rows the device accepted. `mtp_kv_table_rows` (or null: no MTP
    // round): the MTP block's tail too.
    void qwen4_recommit_round(const Tensor& ids, const Tensor& cache_positions,
                              const Tensor& rope_positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, const Tensor* mtp_kv_table_rows,
                              const Tensor& destination_slots, const Tensor& last);
    void mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                             const Tensor& position, ops::CausalAttentionExecutionEnvelope envelope,
                             Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token);
private:
    // Advances the PLE history and the trunk's QSA tails in `destination_slots` by a round's rows
    // up to each sequence's `last`.
    void qwen4_advance_round(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& destination_slots,
                             const Tensor& last);
    // The hidden a call hands on (prefill, decode and verify outputs, the MTP's input): the final
    // norm's H values, or Qwen4's whole residual (S*H, BF16).
    [[nodiscard]] std::int32_t carried_hidden() const {
        return config_.qwen4 ? dimension(config_.qwen4->hc.residual_width(config_.hidden_size))
                             : dimension(config_.hidden_size);
    }

    // The output head over `input` for a caller that reads of its logits what `reading` says (the
    // token domain and the suppressed tokens are the model's).
    void project_read(const Tensor& input, Tensor& logits, ops::HeadReading reading,
                      cudaStream_t stream);

    [[nodiscard]] bool mtp_enabled() const noexcept {
        return mtp_kv_.valid() || batch_mtp_kv_ != nullptr;
    }

    void attn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase);
    void gdn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase);
    // Sets prefill_parts_ for the chunk of `columns` tokens from `begin` on.
    void cut_prefill_parts(std::uint32_t begin, std::int32_t columns);
    // Appends a joint call's row, its first token at column `column`, to prefill_parts_.
    void append_row_parts(const PrefillRow& row, std::int32_t column);
    template <class Tap>
    void prefill_rows_impl(std::span<const PrefillRow> rows, bool propose, Tap& tap);
    // Its layers for Qwen4: `hidden` [H, T] for the head, `carried` the final residual.
    template <class Tap>
    void qwen4_prefill_rows(std::span<const PrefillRow> rows, Tensor& x, Tap& tap, Tensor& hidden,
                            Tensor& carried, const Tensor& table_rows, const Tensor& ids);
    struct AttendedRow;
    void mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase,
                  const ops::SparseMoeHints& hints);
    [[nodiscard]] ops::SparseMoeHints next_projection_hints(int layer) const;
    void run_layers(Tensor& x, Phase phase);
    template <class Tap>
    void run_layers(Tensor& x, Phase phase, Tap& tap);
    // Qwen4: the layers over the hyper-connection residual, from the embedding to the head
    // mixer's output (`hidden`, BF16 [H, T]); `carried`, when given, receives the final residual
    // as BF16 [S*H, T] (the hidden a Qwen4 program carries: the MTP head's h).
    template <class Tap>
    void qwen4_forward(const Tensor& embedding, Phase phase, Tap& tap, const Qwen4PleCall& ple,
                       Tensor& hidden, Tensor* carried, const Tensor* qsa_committed,
                       bool reads_head = true);
    void qwen4_ple(const Qwen4PleCall& ple, Tensor& residual);
    void qwen4_mtp_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                        ops::Qwen4HcMixOutputs& out);
    void qwen4_mtp_forward(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                           Tensor& mtp_hidden);
    void qwen4_mtp_append(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                          const Tensor& positions, const Tensor& rope_positions);
    // The call's QSA rows: the trunk's KV rows, or the MTP block's (`mtp`).
    [[nodiscard]] Qwen4QsaRowsView qwen4_qsa_rows(std::int32_t columns, bool mtp = false) const;
    [[nodiscard]] Qwen4QsaRowsView qwen4_qsa_rows(const AttendedRow& row) const;
    // State pieces take their n-gram tails from a host context array or the original prompts.
    struct Qwen4Piece;
    void cut_qwen4_pieces(std::span<const std::int32_t> context,
                          std::span<const PrefillRow> prompts = {});
    void qwen4_store_piece(const Qwen4Piece& piece, const Tensor& table_row, std::int32_t axes,
                           bool mtp);
    [[nodiscard]] ops::Qwen4QsaIndexCache qwen4_qsa_cache(std::int32_t fidx, bool mtp,
                                                          std::int32_t axes) const;
    [[nodiscard]] const Qwen4IndexerParameters* qwen4_indexer(bool mtp) const;
    [[nodiscard]] std::int32_t qwen4_dense_rows(std::int32_t columns, Phase phase,
                                                KvCacheStorage storage) const;
    void qwen4_qsa_attention(const Qwen4IndexerParameters& indexer, std::int32_t fidx, bool mtp,
                             const Tensor& hidden, std::int32_t dense, const Tensor& qn,
                             const Tensor& kn, const Tensor& v, const Tensor& gate, Tensor& a,
                             Phase phase);
    void qwen4_qsa_attend(const Qwen4IndexerParameters& indexer, std::int32_t fidx, bool mtp,
                          const Qwen4QsaRowsView& view, std::int32_t dense, const Tensor& queries,
                          const Tensor& keys, const Tensor& qn, const Tensor& kn, const Tensor& v,
                          const Tensor& gate, Tensor& a, Phase phase);
    // Update all trunk QSA tails from I32 [B] counts in the specified units; `begin`: the first of
    // the call's columns that `view` holds.
    void qwen4_qsa_commit(std::int32_t columns, const Tensor& committed, ops::Qwen4QsaCount count);
    void qwen4_qsa_commit(const Qwen4QsaRowsView& view, std::int32_t begin, const Tensor& committed,
                          ops::Qwen4QsaCount count);
    // The decode / verify PLE call of `ids` [W, B] (chain form over the token history).
    [[nodiscard]] Qwen4PleCall qwen4_chain_call(const Tensor& ids, std::int32_t width,
                                                std::int32_t batch, const Tensor& slots,
                                                bool keep_round);
    template <class Tap>
    void target_verify_batch_impl(
        const Tensor& ids, const Tensor& cache_positions, const Tensor& rope_positions,
        const Tensor& valid_columns, const Tensor& kv_table_rows,
        const Tensor& linear_state_source_slots, ops::CausalAttentionExecutionEnvelope envelope,
        Tensor& hidden, Tensor& logits, Tensor& target_tokens, const ops::SamplingConfig* sampling,
        Tap& tap, const ops::GdnSideColumns* sides, const std::int32_t* raw_columns);

    void mtp_forward_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                          Tensor& x, Tensor& ah);
    void mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden);
    void mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                          const Tensor* input_embeddings);
    void mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                           const Tensor& positions, const Tensor& rope_positions,
                           ops::CausalAttentionExecutionEnvelope envelope, bool final_chunk,
                           Tensor* final_hidden, Tensor* logits, Tensor* draft_token);
    void proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens,
                         ops::DraftChoices* choices = nullptr);

    struct MultimodalPrefill {
        std::span<const int> token_ids;
        std::span<const std::int32_t> positions;
        VisionPrefillSession* vision = nullptr;
        std::uint32_t begin          = 0;
        std::int32_t rope_delta      = 0;
    };

    struct TextPrefill {
        std::span<const int> token_ids;
        std::uint32_t begin = 0;
    };

    template <class Tap>
    [[nodiscard]] PrefillChunkResult
    prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                 const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end);
    DeviceContext& ctx_;
    const Parameters& parameters_;
    const TextConfig& config_;
    WorkspaceArena& work_;
    qwen3_5::PagedKVCacheView kv_;
    qwen3_5::PagedKVCacheView mtp_kv_;
    const qwen3_5::PagedKVCache* batch_text_kv_ = nullptr;
    const qwen3_5::PagedKVCache* batch_mtp_kv_  = nullptr;
    LinearAttentionStatePool& state_;
    qwen3_5::RoundState& io_;
    Tensor& prefill_hidden_;
    std::uint32_t prefill_chunk_;
    std::uint32_t text_kv_base_;
    const Tensor* active_cache_positions_                                          = nullptr;
    const Tensor* active_rope_positions_                                           = nullptr;
    const Tensor* active_kv_table_rows_                                            = nullptr;
    const Tensor* active_linear_state_source_slots_                                = nullptr;
    const Tensor* active_linear_state_destination_slots_                           = nullptr;
    const Tensor* active_valid_columns_                                            = nullptr;
    const ops::GdnSideColumns* active_sides_                                       = nullptr;
    const Tensor* active_backend_kv_table_rows_                                    = nullptr;
    const ops::CausalAttentionExecutionEnvelope* active_causal_attention_envelope_ = nullptr;
    std::int32_t active_sequence_batch_                                            = 0;
    std::int32_t active_sequence_width_                                            = 0;
    std::int32_t rope_delta_                                                       = 0;
    std::int32_t linear_state_source_slot_                                         = 0;
    std::int32_t linear_state_destination_slot_                                    = 0;
    GdnStateAction gdn_state_action_          = GdnStateAction::UpdateInPlace;
    const GdnReplayRecords* replay_records_   = nullptr;
    const ops::GdnOwedFolds* owed_folds_      = nullptr;
    std::int64_t prefill_split_frontier_      = -1;
    Tensor* rewrite_checkpoint_hidden_output_ = nullptr;
    std::span<const std::uint32_t> execution_frontiers_;
    std::span<const std::uint32_t> passed_frontiers_;
    LinearAttentionStatePool* passed_states_ = nullptr;

    // The running prefill chunk's columns apart for its recurrence: a part runs on from the state
    // the one before it left, the first of a sequence from that of its `source` slot, and leaves
    // its own in the sequence's `destination` slot (state -1) or in a slot of passed_states_.
    struct PrefillPart {
        std::int32_t end         = 0;
        std::int32_t state       = -1;
        std::int32_t source      = -1; // -1: runs on
        std::int32_t destination = 0;
    };

    std::vector<PrefillPart> prefill_parts_;

    // A joint call's rows for its attention: each its own keys, mask and table row.
    struct AttendedRow {
        std::int32_t begin = 0;
        std::int32_t count = 0;
        Tensor table_row; // I32 [1]
        ops::CausalAttentionExecutionEnvelope envelope;
        std::int32_t dense = 0; // of them, those the dense kernels take (qwen4_dense_rows)
    };

    // Columns of a Qwen4 prompt call that leave one state: a sequence's up to its first capture
    // inside, then up to each next one and to its end (prefill_parts_, by state).
    struct Qwen4Piece {
        std::int32_t begin = 0;
        std::int32_t end   = 0;
        std::int32_t home  = 0;    // the sequence's state slot
        bool first         = true; // of its sequence
        float* plane       = nullptr;
        std::int32_t slot  = 0; // of the plane, where its state goes
        Tensor home_id;         // I32 [1] `home` and `slot` on the device
        Tensor slot_id;
        Tensor count_id;
        Tensor table_row;                  // of the sequence's Text keys
        std::int32_t tokens[2] = {-1, -1}; // its last ones, the nearest first
    };

    // Of the call in hand; empty: it is one piece of one sequence.
    std::vector<Qwen4Piece> q4_pieces_;
    // Of the MTP block's call, its columns counted from that call's first.
    std::vector<Qwen4Piece> q4_mtp_pieces_;
    const Qwen4Piece* q4_mtp_piece_ = nullptr; // whose columns the block runs: where its tail goes
    bool q4_mtp_tail_held_          = false;   // the working tail is its sequence's already
    Tensor passed_history_;                    // set_joined_prefill

    std::vector<AttendedRow> attended_rows_; // empty: the call is one sequence's
    std::uint32_t mtp_proposal_extent_        = 0;

    const Weight* embed_                        = nullptr;
    const Tensor* final_norm_                   = nullptr;
    const LinearParameters* lm_head_            = nullptr;
    const LinearParameters* proposal_head_      = nullptr;
    const std::int32_t* proposal_head_ids_      = nullptr;
    int proposal_head_n_                        = 0;
    const ops::SamplingConfig* sampling_config_ = nullptr;
    const MtpParameters* mtp_                   = nullptr;
    // Qwen4: the sublayer input (the HC mixer's output) and the output a mixer stores to.
    const Tensor* q4_input_ = nullptr;
    Tensor* q4_output_      = nullptr;
    // The trunk QSA layers' raw indexer keys of the call, BF16 [128, T, layers] (for the commit),
    // and the MTP block's.
    Tensor q4_index_keys_;
    bool q4_mtp_ = false; // the mixers run Qwen4's MTP block (its cache, dense)
    // The program's Qwen4 state (ProgramImpl::qwen4_state; bind_qwen4_state), null elsewhere.
    Qwen4RuntimeState* q4_state_ = nullptr;

    [[nodiscard]] Qwen4RuntimeState& q4_state() const {
        if (q4_state_ == nullptr) {
            throw std::logic_error("Qwen4 state is not bound to this card");
        }
        return *q4_state_;
    }

    Tensor q4_mtp_index_keys_;
    // Rows a sequence the MTP call commits to its QSA tail, device I32 [B] (null: none). With
    // q4_mtp_slots_ (device I32 [B], the sequences' state slots) the call first loads the tail
    // from the slots' state plane and stores it back after the commit (the committed state);
    // without, the commit is a draft step's, kept in the working tail until the next load.
    const Tensor* q4_mtp_committed_ = nullptr;
    const Tensor* q4_mtp_slots_     = nullptr;
};

} // namespace ninferno::models::qwen3_5::execution
