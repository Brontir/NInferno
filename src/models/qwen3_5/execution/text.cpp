#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/program/joint_inputs.h"
#include "models/qwen3_5/execution/prefill_cuts.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/prompt_columns.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/program/ple_inputs.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/program/mtp_final.h"
#include "models/qwen3_5/execution/workspace.h"
#include "models/qwen3_5/execution/qwen4.h"
#include "models/qwen3_5/execution/qwen4_engram.h"

#include "core/nvtx.h"
#include "models/common/layer_dump.h"
#include "models/qwen3_5/execution/visual_scatter.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_control.h"
#include "ninferno/ops/argmax.h"
#include "ninferno/ops/attn_input_proj.h"
#include "ninferno/ops/causal_conv1d_silu.h"
#include "ninferno/ops/embedding.h"
#include "ninferno/ops/gated_delta_net.h"
#include "ninferno/ops/gated_rmsnorm.h"
#include "ninferno/ops/gdn_gating.h"
#include "ninferno/ops/gdn_gating_proj.h"
#include "ninferno/ops/gdn_input_proj.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/kv_cache_append.h"
#include "ninferno/ops/speculative_round.h"
#include "ninferno/ops/linear_add.h"
#include "ninferno/ops/linear_pair.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/mtp_pack.h"
#include "ninferno/ops/position.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/qwen4_hc.h"
#include "ninferno/ops/qwen4_qsa.h"
#include "ninferno/ops/residual_add.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/rope.h"
#include "ninferno/ops/sparse_moe.h"
#include "ninferno/ops/scatter.h"
#include "ninferno/ops/segmented_projection.h"
#include "ninferno/ops/scalar.h"
#include "ninferno/ops/sigmoid_mul.h"
#include "ninferno/ops/silu_mul.h"
#include "ninferno/ops/softmax_attention.h"
#include "ninferno/ops/suppress_tokens.h"
#include "runtime/contract/timing.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::models::qwen3_5::execution {
namespace {

void project(const Tensor& x, const LinearParameters& parameters, Tensor& out,
             WorkspaceArena& workspace, cudaStream_t stream) {
    ops::linear(x, parameters.weight, out, parameters.policy, workspace, stream);
}

void require_tensor_shape(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
                          const char* label) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    int i = 0;
    for (const std::int32_t dim : shape) {
        if (t.ne[i] != dim) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
        ++i;
    }
    for (; i < 4; ++i) {
        if (t.ne[i] != 1) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

void require_tensor_window(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                           const char* label) {
    if (cols <= 0) { throw std::invalid_argument(std::string(label) + " cols must be positive"); }
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    if (t.ne[0] != rows || t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

Tensor matrix_window(Tensor& t, std::int32_t cols) {
    if (cols <= 0) { throw std::invalid_argument("matrix_window cols must be positive"); }
    if (t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument("matrix_window shape mismatch");
    }
    return t.slice(1, 0, cols);
}

class ScopedPositions {
public:
    ScopedPositions(const Tensor*& slot, const Tensor& positions) : slot_(slot) {
        slot_ = &positions;
    }

    ScopedPositions(const ScopedPositions&)            = delete;
    ScopedPositions& operator=(const ScopedPositions&) = delete;

    ~ScopedPositions() { slot_ = nullptr; }

private:
    const Tensor*& slot_;
};

class ScopedEnvelope {
public:
    ScopedEnvelope(const ops::CausalAttentionExecutionEnvelope*& slot,
                   const ops::CausalAttentionExecutionEnvelope& envelope)
        : slot_(slot) {
        slot_ = &envelope;
    }

    ScopedEnvelope(const ScopedEnvelope&)            = delete;
    ScopedEnvelope& operator=(const ScopedEnvelope&) = delete;

    ~ScopedEnvelope() { slot_ = nullptr; }

private:
    const ops::CausalAttentionExecutionEnvelope*& slot_;
};

template <class T>
class ScopedValue {
public:
    ScopedValue(T& slot, T value) : slot_(slot), previous_(slot) { slot_ = value; }

    ScopedValue(const ScopedValue&)            = delete;
    ScopedValue& operator=(const ScopedValue&) = delete;

    ~ScopedValue() { slot_ = previous_; }

private:
    T& slot_;
    T previous_;
};

// Debug aids for prefill chunk-invariance work. Both cost nothing when unset.
//
// The debug prefill cuts (set_debug_prefill_cuts: the engine's --debug-prefill-cuts p1,p2,...)
// end a prefill call at each of those absolute positions, the way a restored or continued context
// meets the cache off the chunk grid.
//
// NINFERNO_QWEN_DUMP=<dir> (with NINFERNO_QWEN_DUMP_ROWS=lo:hi, models/common/layer_dump.h), an
// output-only diagnostic read once from the environment, appends the token columns of every
// prefill layer's intermediates whose absolute position lies in [lo,hi) to
// <dir>/L<layer>.<kind>.bin. Eager passes only (a captured stream is skipped); it synchronizes the
// device, so it localizes numerics and is never for timing.
const LayerDump* dump_config() {
    static const std::optional<LayerDump> config = read_layer_dump("NINFERNO_QWEN_DUMP");
    return config ? &*config : nullptr;
}

// ",a,b," when NINFERNO_QWEN_DUMP_KINDS=a,b limits the dump to those kinds; empty: all.
const std::string& dump_kinds() {
    static const std::string kinds = [] {
        const char* value = std::getenv("NINFERNO_QWEN_DUMP_KINDS");
        return value != nullptr ? std::string(",") + value + "," : std::string();
    }();
    return kinds;
}

// Ascending, replaced whole by set_debug_prefill_cuts (Engine construction) and read under the
// mutex by every prefill call: a reader keeps the list it took.
std::mutex g_prefill_cuts_mutex;
std::shared_ptr<const std::vector<long long>> g_prefill_cuts =
    std::make_shared<const std::vector<long long>>();

std::shared_ptr<const std::vector<long long>> prefill_cuts() {
    std::lock_guard lock(g_prefill_cuts_mutex);
    return g_prefill_cuts;
}

// Absolute position of the current prefill call's first column (-1 outside prefill) and the
// layer being run, for the dump.
thread_local long long t_dump_p0 = -1;
thread_local int t_dump_layer    = 0;

void dump(const Tensor& tensor, std::int32_t t, const char* kind, cudaStream_t stream) {
    const LayerDump* c = dump_config();
    if (c == nullptr || t_dump_p0 < 0 || t <= 0) { return; }
    const std::string& kinds = dump_kinds();
    if (!kinds.empty() && kinds.find(std::string(",") + kind + ",") == std::string::npos) {
        return;
    }
    if (!dumps_on(c, stream)) { return; }
    char name[64];
    std::snprintf(name, sizeof(name), "/L%02d.%s.bin", t_dump_layer, kind);
    write_device_rows(*c, tensor.data, tensor.bytes() / static_cast<std::size_t>(t), t, t_dump_p0,
                      c->dir + name, true);
}

} // namespace

void DFlashFeatureSink::begin(const Tensor& value) {
    const bool prefill = features != nullptr && positions != nullptr && batch_features == nullptr;
    const bool batch   = batch_features != nullptr && batch_lanes != nullptr &&
                       batch_valid_columns != nullptr && batch_width > 0 && batch_size > 0;
    if ((!prefill && !batch) || layers.empty()) {
        throw std::logic_error("DFlash feature sink is incomplete");
    }
    captured_mask = 0;
    active_tokens = batch ? batch_width * batch_size : value.ne[1];
    if (value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash batch feature source has an invalid width");
    }
}

Tensor DFlashFeatureSink::feature_slice(std::size_t index, const Tensor& value) const {
    Tensor* destination     = batch_features != nullptr ? batch_features : features;
    if (layers.size() > 32 || active_tokens <= 0 || value.dtype != DType::BF16 ||
        destination == nullptr ||
        value.ne[0] * static_cast<std::int64_t>(layers.size()) != destination->ne[0] ||
        value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash feature capture shape is invalid");
    }
    if (batch_features != nullptr && destination->ne[1] != batch_width) {
        throw std::logic_error("DFlash batch feature capture has an invalid width");
    }
    if (batch_features == nullptr && active_tokens > destination->ne[1]) {
        throw std::logic_error("DFlash prefill feature capture exceeds its buffer");
    }
    Tensor slice = destination->slice(0, static_cast<int>(index) * value.ne[0], value.ne[0]);
    return batch_features != nullptr ? slice : slice.slice(1, 0, active_tokens);
}

void DFlashFeatureSink::capture_layer(int layer, const Tensor& value, cudaStream_t stream) {
    const auto it = std::find(layers.begin(), layers.end(), layer);
    if (it == layers.end()) { return; }
    const std::size_t index = static_cast<std::size_t>(it - layers.begin());
    Tensor target           = feature_slice(index, value);
    if (batch_features != nullptr) {
        Tensor source = value.view({value.ne[0], batch_width, batch_size});
        ops::scatter_bf16_batch(source, *batch_lanes, *batch_valid_columns, target, stream);
    } else {
        const std::size_t width = static_cast<std::size_t>(value.ne[0]) * dtype_size(DType::BF16);
        CUDA_CHECK(cudaMemcpy2DAsync(target.data, target.nb[1], value.data, value.nb[1], width,
                                     active_tokens, cudaMemcpyDeviceToDevice, stream));
    }
    captured_mask |= 1U << index;
}

void DFlashFeatureSink::capture_positions(const Tensor& source, cudaStream_t stream) {
    const std::uint32_t complete_mask = layers.size() == 32 ? ~0U : ((1U << layers.size()) - 1U);
    if (captured_mask != complete_mask) {
        throw std::logic_error("DFlash target call did not publish every feature layer");
    }
    if (batch_features != nullptr) {
        if (source.dtype != DType::I32 || source.ne[0] != batch_width ||
            source.ne[1] != batch_size) {
            throw std::logic_error("DFlash batch feature positions are invalid");
        }
        return;
    }
    if (active_tokens <= 0 || source.dtype != DType::I32 || source.ne[0] != active_tokens ||
        positions == nullptr || active_tokens > positions->ne[0]) {
        throw std::logic_error("DFlash feature positions are invalid");
    }
    CUDA_CHECK(cudaMemcpyAsync(positions->data, source.data,
                               static_cast<std::size_t>(active_tokens) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToDevice, stream));
}

void DFlashFeatureSink::consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint) {
    if (!consume_prefill || tokens != active_tokens) {
        throw std::logic_error("DFlash prefill feature consumer is unavailable");
    }
    Tensor feature_window  = features->slice(1, 0, tokens);
    Tensor position_window = positions->slice(0, 0, tokens);
    consume_prefill(feature_window, position_window, rewrite_checkpoint);
}

TextContext::TextContext(DeviceContext& ctx, const execution::Parameters& weights,
                         WorkspaceArena& work, qwen3_5::PagedKVCacheView kv,
                         LinearAttentionStatePool& state, qwen3_5::RoundState& io,
                         Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                         std::uint32_t text_kv_base, qwen3_5::PagedKVCacheView mtp_kv,
                         const qwen3_5::PagedKVCache* batch_text_kv,
                         const qwen3_5::PagedKVCache* batch_mtp_kv, std::int32_t rope_delta)
    : ctx_(ctx), parameters_(weights), config_(weights.model.config().text), work_(work), kv_(kv),
      mtp_kv_(mtp_kv), state_(state), io_(io), prefill_hidden_(prefill_hidden),
      prefill_chunk_(prefill_chunk), text_kv_base_(text_kv_base), batch_text_kv_(batch_text_kv),
      batch_mtp_kv_(batch_mtp_kv), rope_delta_(rope_delta) {
    if (prefill_chunk_ == 0 ||
        prefill_chunk_ > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("TextContext effective prefill chunk must fit positive int32");
    }
    if (mtp_enabled() && !io_.mtp_decode && !io_.mtp) {
        throw std::invalid_argument("MTP TextContext requires MTP round state");
    }
    set_linear_state_slots(0, 0);
    embed_      = &parameters_.text.token_embedding;
    final_norm_ = &parameters_.text.final_norm;
    lm_head_    = &parameters_.text.output_head;
    mtp_        = parameters_.mtp ? &*parameters_.mtp : nullptr;
    if (mtp_enabled() && mtp_ == nullptr && !parameters_.qwen4_mtp) {
        throw std::invalid_argument("MTP state requires selected MTP parameters");
    }
    if (parameters_.proposal) {
        const auto& p = *parameters_.proposal;
        set_proposal_head(
            &p.head, p.token_ids ? static_cast<const std::int32_t*>(p.token_ids->data) : nullptr,
            dimension(p.rows));
    }
}

TextContext::~TextContext() = default;

void TextContext::set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot) {
    if (source_slot < 0 || source_slot >= state_.slot_count() || destination_slot < 0 ||
        destination_slot >= state_.slot_count()) {
        throw std::invalid_argument("TextContext Linear Attention slots are invalid");
    }
    linear_state_source_slot_      = source_slot;
    linear_state_destination_slot_ = destination_slot;
}

void TextContext::cut_prefill_parts(std::uint32_t begin, std::int32_t columns) {
    const std::uint32_t end = begin + static_cast<std::uint32_t>(columns);
    std::vector<std::uint32_t> ends{end};
    const auto cut_at = [&](std::span<const std::uint32_t> frontiers) {
        for (const std::uint32_t frontier : frontiers) {
            if (frontier > begin && frontier < end) { ends.push_back(frontier); }
        }
    };
    cut_at(passed_frontiers_);
    if (ends.size() > 1 && passed_states_ == nullptr) {
        throw std::logic_error("a prefill call past a checkpoint has no state for its end");
    }
    // Under exact activations the recurrence takes a token at a time, whatever the parts.
    if (!ops::invariant_routes_active()) { cut_at(execution_frontiers_); }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    prefill_parts_.clear();
    for (const std::uint32_t at : ends) {
        const auto passed = std::count_if(passed_frontiers_.begin(), passed_frontiers_.end(),
                                          [&](std::uint32_t f) { return f > begin && f < at; });
        prefill_parts_.push_back({.end    = static_cast<std::int32_t>(at - begin),
                                  .state  = static_cast<std::int32_t>(passed) - 1,
                                  .source = prefill_parts_.empty() ? linear_state_source_slot_ : -1,
                                  .destination = linear_state_destination_slot_});
    }
}

void TextContext::append_row_parts(const PrefillRow& row, std::int32_t column) {
    const std::uint32_t end = row.begin + row.tokens;
    // As cut_prefill_parts cuts a call of the row alone.
    std::vector<std::uint32_t> ends{end};
    const auto cut_at = [&](std::span<const std::uint32_t> frontiers) {
        for (const std::uint32_t frontier : frontiers) {
            if (frontier > row.begin && frontier < end) { ends.push_back(frontier); }
        }
    };
    cut_at(row.passed_frontiers);
    if (ends.size() > 1) {
        if (row.passed_states == nullptr) {
            throw std::logic_error(
                "a joint prefill row past a checkpoint has no state for its end");
        }
        passed_states_  = row.passed_states;
        passed_history_ = row.passed_history;
    }
    if (!ops::invariant_routes_active()) { cut_at(row.execution_frontiers); }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    std::int32_t source = row.state_source_slot;
    for (const std::uint32_t at : ends) {
        const auto passed = std::count_if(row.passed_frontiers.begin(), row.passed_frontiers.end(),
                                          [&](std::uint32_t f) { return f > row.begin && f < at; });
        prefill_parts_.push_back(
            {.end    = column + static_cast<std::int32_t>(at - row.begin),
             .state  = passed == 0 ? -1 : row.passed_slot + static_cast<std::int32_t>(passed) - 1,
             .source = source,
             .destination = row.state_destination_slot});
        source = -1;
    }
}

void TextContext::cut_qwen4_pieces(std::span<const std::int32_t> context,
                                   std::span<const PrefillRow> prompts) {
    q4_pieces_.clear();
    cudaStream_t s         = ctx_.stream;
    const auto& state      = q4_state();
    const auto ngram       = static_cast<std::size_t>(parameters_.qwen4->ple_hash.ngram);
    Qwen4PieceWords pack{};
    int pending            = 0;
    const auto device_word = [&](std::int32_t value) {
        Tensor out            = work_.alloc(DType::I32, {1});
        pack.words[pending++] = {static_cast<std::int32_t*>(out.data), value};
        if (pending == 24) {
            qwen4_write_piece_words(pack, pending, s);
            pending = 0;
        }
        return out;
    };
    std::int32_t begin = 0;
    std::size_t row    = 0; // one more than the sequence's place in attended_rows_
    bool first         = false;
    for (std::size_t at = 0; at < prefill_parts_.size(); ++at) {
        const PrefillPart& part = prefill_parts_[at];
        if (part.source >= 0) {
            ++row;
            first = true;
        }
        if (at + 1 != prefill_parts_.size() && prefill_parts_[at + 1].state == part.state &&
            prefill_parts_[at + 1].source < 0) {
            continue;
        }
        Qwen4Piece piece;
        piece.begin = begin;
        piece.end   = part.end;
        piece.home  = part.destination;
        piece.first = first;
        piece.plane =
            static_cast<float*>(part.state < 0 ? state.conv_history.data : passed_history_.data);
        if (piece.plane == nullptr) {
            throw std::logic_error(
                "Qwen4: a call past a checkpoint has no state plane for its end");
        }
        piece.slot      = part.state < 0 ? part.destination : part.state;
        piece.home_id   = device_word(piece.home);
        piece.slot_id   = device_word(piece.slot);
        piece.count_id  = device_word(piece.end - piece.begin);
        piece.table_row = !attended_rows_.empty() ? attended_rows_[row - 1].table_row
                          : active_kv_table_rows_ != nullptr
                              ? active_kv_table_rows_->view({1})
                              : Tensor(io_.text_kv_table_row).view({1});
        if (!prompts.empty()) {
            // The cut may be inside the row. Its last two raw IDs are relative to
            // that row's start in the joint call and may precede the resumed span.
            const auto& input = prompts[row - 1];
            const std::size_t end =
                std::size_t(input.begin) + (piece.end - attended_rows_[row - 1].begin);
            piece.tokens[0] = input.token_ids[end - 1];
            piece.tokens[1] = end > 1 ? input.token_ids[end - 2] : -1;
        } else {
            for (std::size_t back = 0; back < std::min<std::size_t>(ngram, 2); ++back) {
                piece.tokens[back] =
                    context[ngram * (static_cast<std::size_t>(piece.end) - 1) + back];
            }
        }
        q4_pieces_.push_back(piece);
        begin = part.end;
        first = false;
    }
    if (pending) qwen4_write_piece_words(pack, pending, s);
}

void TextContext::qwen4_store_piece(const Qwen4Piece& piece, const Tensor& table_row,
                                    std::int32_t axes, bool mtp) {
    qwen4_state_store(q4_state(), static_cast<const std::int32_t*>(piece.home_id.data), table_row,
                      1, axes, ctx_.stream, mtp,
                      {piece.plane, static_cast<const std::int32_t*>(piece.slot_id.data)});
}

void TextContext::set_gdn_state_action(GdnStateAction action,
                                       const GdnReplayRecords* replay_records,
                                       const ops::GdnOwedFolds* owed_folds) {
    if ((action == GdnStateAction::RecordForReplay) != (replay_records != nullptr)) {
        throw std::invalid_argument("TextContext GDN state action has inconsistent records");
    }
    gdn_state_action_ = action;
    replay_records_   = replay_records;
    owed_folds_       = owed_folds;
}

void TextContext::mtp_forward_stem(const Tensor& ids, const Tensor& hidden,
                                   const Tensor* input_embeddings, Tensor& x, Tensor& ah) {
    cudaStream_t s     = ctx_.stream;
    const int T        = ids.ne[0] * ids.ne[1];
    Tensor flat_ids    = ids.view({T});
    Tensor flat_hidden = hidden.view({dimension(config_.hidden_size), T});

    auto roots = workspace::mtp_stem(work_, config_, T, input_embeddings == nullptr);
    Tensor fc_in = roots.packed_input;
    const bool fused =
        input_embeddings == nullptr &&
        ops::try_embedding_mtp_pack(flat_ids, *embed_, mtp_->embedding_norm, flat_hidden,
                                    mtp_->hidden_norm, config_.rms_norm_eps, fc_in, s);
    Tensor emb;
    if (input_embeddings != nullptr) {
        if (input_embeddings->dtype != DType::BF16 ||
            input_embeddings->ne[0] != dimension(config_.hidden_size) ||
            input_embeddings->numel() !=
                static_cast<std::int64_t>(dimension(config_.hidden_size)) * T ||
            !input_embeddings->is_contiguous() || input_embeddings->data == nullptr) {
            throw std::invalid_argument("MTP input embeddings shape mismatch");
        }
        emb = input_embeddings->view({dimension(config_.hidden_size), T});
    } else if (!fused) {
        emb = roots.embedding;
        ops::embedding(flat_ids, *embed_, emb, s);
    }

    if (!fused && !ops::try_mtp_norm_pack(emb, flat_hidden, mtp_->embedding_norm, mtp_->hidden_norm,
                                          config_.rms_norm_eps, fc_in, s)) {
        Tensor e = roots.normalized_embedding;
        Tensor h = roots.normalized_hidden;
        ops::rmsnorm(emb, mtp_->embedding_norm, config_.rms_norm_eps, true, e, s);
        ops::rmsnorm(flat_hidden, mtp_->hidden_norm, config_.rms_norm_eps, true, h, s);
        ops::mtp_pack_fc_input(e, h, fc_in, s);
    }

    x = roots.residual;
    project(fc_in, mtp_->input_projection, x, work_, s);

    ah = roots.attention_hidden;
    ops::rmsnorm(x, mtp_->input_norm, config_.rms_norm_eps, true, ah, s);
}

void TextContext::mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden) {
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto projection = workspace::mtp_attention_projection(work_, config_, T);
    Tensor q              = projection.query.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_attention_heads), T});
    Tensor k              = projection.key.view({dimension(config_.attention->head_dim),
                                                 dimension(config_.attention->num_key_value_heads), T});
    Tensor gate           = projection.gate.view({dimension(config_.attention->head_dim),
                                                  dimension(config_.attention->num_attention_heads), T});
    Tensor v              = projection.value.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat         = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat      = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat         = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat         = v.view({dimension(config_.attention->key_width()), T});
    mtp_projection(ah, mtp_->projection, *config_.attention, q_flat, gate_flat, k_flat, v_flat,
                   work_, s);

    const auto results = workspace::mtp_attention_results(work_, config_, T);
    Tensor qn =
        results.normalized_query.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_key_value_heads), T});

    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    text_qk_norm_rope(rope_for_op, *config_.rope_parameters, *config_.attention,
                      config_.rms_norm_eps, mtp_->query_norm, mtp_->key_norm, q, k, qn, kn, ctx_.execution_view());

    Tensor a = results.attention.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T ||
            active_backend_kv_table_rows_ == nullptr || active_valid_columns_ == nullptr) {
            throw std::logic_error("MTP sequence batch binding is incomplete");
        }
        Tensor q_batch        = qn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_attention_heads), width,
                                         active_sequence_batch_});
        Tensor k_batch        = kn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_key_value_heads), width,
                                         active_sequence_batch_});
        Tensor v_batch        = v.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_key_value_heads), width,
                                        active_sequence_batch_});
        Tensor a_batch        = a.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_attention_heads), width,
                                        active_sequence_batch_});
        Tensor position_batch = positions.view({width, active_sequence_batch_});
        const Tensor gate_batch = gate.view({dimension(config_.attention->head_dim), dimension(config_.attention->num_attention_heads), width, active_sequence_batch_});
        ops::causal_softmax_attention(
            q_batch, k_batch, v_batch, position_batch, *active_valid_columns_,
            *active_backend_kv_table_rows_,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            batch_mtp_kv_->batch_layer_view(0), envelope, work_, a_batch, ctx_.execution_view(), &gate_batch);
    } else {
        ops::causal_softmax_attention(
            qn, kn, v, positions, Tensor{}, io_.backend_kv_table_row,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            batch_mtp_kv_->batch_layer_view(0), envelope, work_, a, ctx_.execution_view(), &gate);
    }

    const auto post = workspace::mtp_post_attention(work_, config_, T);
    Tensor o        = post.output;
    project(a.view({dimension(config_.attention->query_width()), T}), mtp_->output, o, work_, s);
    Tensor mh = post.post_mixer_hidden;
    if (!ops::try_mtp_residual_norm(x, o, mtp_->post_attention_norm, config_.rms_norm_eps, mh, s)) {
        ops::residual_add(o, x, s);
        ops::rmsnorm(x, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);
    }

    {
        auto post_mixer_scope = work_.scope();
        ffn(mh, mtp_->ffn, x, {}, work_, ctx_.execution_view(), true);
    }

    Tensor flat_mtp_hidden = mtp_hidden.view({dimension(config_.hidden_size), T});
    ops::rmsnorm(x, mtp_->final_norm, config_.rms_norm_eps, true, flat_mtp_hidden, s);
}

void TextContext::mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden, const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    nvtx::ScopedRange forward_range(nvtx::Name::MtpForward, nvtx::Category::Mtp,
                                    static_cast<std::uint64_t>(ids.numel()));
    if (config_.qwen4) {
        auto scratch_scope = work_.scope();
        ScopedPositions cache_binding(active_cache_positions_, positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        qwen4_mtp_forward(ids, hidden, input_embeddings, mtp_hidden);
        return;
    }
    auto scratch_scope = work_.scope();
    Tensor x;
    Tensor ah;
    mtp_forward_stem(ids, hidden, input_embeddings, x, ah);
    mtp_forward_tail(x, ah, positions, rope_positions, envelope, mtp_hidden);
}

void TextContext::mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden,
                                    const Tensor* input_embeddings, const Tensor& positions,
                                    const Tensor& rope_positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    bool final_chunk, Tensor* final_hidden, Tensor* logits,
                                    Tensor* draft_token) {
    if (!mtp_kv_.valid()) { throw std::runtime_error("MTP prefill is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP prefill chunk T must be in [1,prefill_chunk]");
    }
    nvtx::ScopedRange mtp_prefill_range(nvtx::Name::PrefillMtpChunk, nvtx::Category::Mtp,
                                        static_cast<std::uint64_t>(T));
    require_tensor_shape(ids, DType::I32, {T}, "MTP prefill ids");
    require_tensor_shape(hidden, DType::BF16, {carried_hidden(), T}, "MTP prefill hidden");
    require_tensor_shape(positions, DType::I32, {T}, "MTP prefill positions");
    if (rope_positions.dtype != DType::I32 || rope_positions.ne[0] != T ||
        (rope_positions.ne[1] != 1 && rope_positions.ne[1] != 3) || rope_positions.ne[2] != 1 ||
        rope_positions.ne[3] != 1 || !rope_positions.is_contiguous() ||
        rope_positions.data == nullptr) {
        throw std::invalid_argument("MTP prefill rope positions must be [T] or [T,3]");
    }
    if (final_chunk) {
        if (final_hidden == nullptr || logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP final prefill outputs are required");
        }
        require_tensor_shape(*final_hidden, DType::BF16, {carried_hidden(), 1},
                             "MTP final prefill hidden");
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP final prefill logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP final prefill draft token");
    }

    cudaStream_t s     = ctx_.stream;
    auto scratch_scope = work_.scope();
    if (config_.qwen4) {
        // Only the last column's output is read. The ones before it leave the block their keys, and
        // it goes through after them as a decode step's token does.
        Tensor committed = work_.alloc(DType::I32, {1});
        Tensor slot      = work_.alloc(DType::I32, {1});
        ops::set_i32_scalar(slot, linear_state_destination_slot_, s);
        ScopedValue<const Tensor*> commit_binding(q4_mtp_committed_, &committed);
        ScopedValue<const Tensor*> slot_binding(q4_mtp_slots_, &slot);
        // Columns [first, first + count) of the chunk, given to `call`.
        const auto part = [&](int first, int count, const auto& call) {
            if (count == 0) { return; }
            ops::set_i32_scalar(committed, count, s);
            Tensor rope = rope_positions;
            if (count < T && rope_positions.ne[1] == 1) {
                rope = rope_positions.slice(0, first, count);
            } else if (count < T) {
                rope                     = work_.alloc(DType::I32, {count, 3});
                const std::size_t column = sizeof(std::int32_t);
                CUDA_CHECK(
                    cudaMemcpy2DAsync(rope.data, column * count,
                                      static_cast<const std::int32_t*>(rope_positions.data) + first,
                                      column * T, column * count, 3, cudaMemcpyDeviceToDevice, s));
            }
            Tensor embeddings;
            if (input_embeddings != nullptr) {
                embeddings = input_embeddings->slice(1, first, count);
            }
            call(ids.slice(0, first, count), hidden.slice(1, first, count),
                 input_embeddings != nullptr ? &embeddings : nullptr,
                 positions.slice(0, first, count), rope);
        };
        const auto append = [&](const Tensor& i, const Tensor& h, const Tensor* e, const Tensor& at,
                                const Tensor& rope) { qwen4_mtp_append(i, h, e, at, rope); };
        const int read    = final_chunk ? 1 : 0;
        // A call past a capture appends up to it first: the tail there is the checkpoint's.
        ScopedValue<const Qwen4Piece*> piece_binding(q4_mtp_piece_, nullptr);
        ScopedValue<bool> held(q4_mtp_tail_held_, false);
        int first = 0;
        for (const Qwen4Piece& piece : q4_mtp_pieces_) {
            q4_mtp_piece_ = &piece;
            if (&piece == &q4_mtp_pieces_.back()) { break; }
            part(first, piece.end - first, append);
            q4_mtp_tail_held_ = true;
            first             = piece.end;
        }
        part(first, T - read - first, append);
        q4_mtp_tail_held_ = q4_mtp_tail_held_ || (!q4_mtp_pieces_.empty() && T - read != first);
        part(T - read, read,
             [&](const Tensor& i, const Tensor& h, const Tensor* e, const Tensor& at,
                 const Tensor& rope) {
                 mtp_forward_core(i, h, at, rope,
                                  {envelope.max_visible_keys, envelope.max_visible_keys},
                                  *final_hidden, e);
                 proposal_argmax(*final_hidden, *logits, *draft_token);
             });
        return;
    }
    Tensor x_last;
    Tensor ah_last;
    Tensor last_rope_position;
    if (final_chunk) {
        x_last  = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        ah_last = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        last_rope_position = rope_positions.ne[1] == 1 ? rope_positions.slice(0, T - 1, 1)
                                                       : work_.alloc(DType::I32, {1, 3});
    }

    {
        auto bulk_scope = work_.scope();
        Tensor x;
        Tensor ah;
        mtp_forward_stem(ids, hidden, input_embeddings, x, ah);

        Tensor k_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        Tensor v_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        mtp_kv_projection(ah, mtp_->projection, *config_.attention, k_flat, v_flat, work_, s);
        Tensor k = k_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor v = v_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor kn =
            work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_key_value_heads), T});
        ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, true, kn, s);
        text_rope(rope_positions, *config_.rope_parameters, kn, ctx_.execution_view());
        ops::kv_cache_append(kn, v, positions, mtp_kv_.layer_view(0), s);

        if (final_chunk) {
            const std::size_t column_bytes =
                static_cast<std::size_t>(dimension(config_.hidden_size)) * dtype_size(DType::BF16);
            const auto* x_src = static_cast<const unsigned char*>(x.data) +
                                static_cast<std::size_t>(T - 1) * column_bytes;
            const auto* ah_src = static_cast<const unsigned char*>(ah.data) +
                                 static_cast<std::size_t>(T - 1) * column_bytes;
            if (rope_positions.ne[1] == 3) {
                gather_mtp_tail(x_src, ah_src, dimension(config_.hidden_size),
                                static_cast<const int*>(rope_positions.data), T, x_last.data,
                                ah_last.data, static_cast<int*>(last_rope_position.data), s);
            } else {
                CUDA_CHECK(
                    cudaMemcpyAsync(x_last.data, x_src, column_bytes, cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ah_last.data, ah_src, column_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
    }

    if (final_chunk) {
        Tensor q_flat = work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        Tensor gate_flat =
            work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        mtp_query_gate_projection(ah_last, mtp_->projection, *config_.attention, q_flat, gate_flat,
                                  work_, s);
        Tensor q    = q_flat.view({dimension(config_.attention->head_dim),
                                   dimension(config_.attention->num_attention_heads), 1});
        Tensor gate = gate_flat.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), 1});
        Tensor qn =
            work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), 1});
        ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, true, qn, s);
        Tensor last_position = positions.slice(0, T - 1, 1);
        text_rope(last_rope_position, *config_.rope_parameters, qn, ctx_.execution_view());

        Tensor a = work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), 1});
        ops::causal_softmax_attention_cached(
            qn, last_position,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            mtp_kv_.layer_view(0), envelope, work_, a, ctx_.execution_view());
        ops::sigmoid_mul(gate, a, s);

        Tensor o = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        project(a.view({dimension(config_.attention->query_width()), 1}), mtp_->output, o, work_,
                s);
        Tensor mh = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        if (!ops::try_mtp_residual_norm(x_last, o, mtp_->post_attention_norm, config_.rms_norm_eps,
                                        mh, s)) {
            ops::residual_add(o, x_last, s);
            ops::rmsnorm(x_last, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);
        }
        {
            auto post_mixer_scope = work_.scope();
            ffn(mh, mtp_->ffn, x_last, {}, work_, ctx_.execution_view(), true);
        }
        ops::rmsnorm(x_last, mtp_->final_norm, config_.rms_norm_eps, true, *final_hidden, s);
        proposal_argmax(*final_hidden, *logits, *draft_token);
    }
}

void TextContext::proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens,
                                  ops::DraftChoices* choices) {
    auto proposal_scope = work_.scope();
    const int T         = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {carried_hidden(), T}, "proposal hidden");
    require_tensor_shape(proposal_tokens, DType::I32, {T}, "proposal tokens");
    require_tensor_window(logits, DType::BF16, dimension(config_.vocab_size), T, "proposal logits");
    nvtx::ScopedRange proposal_range(nvtx::Name::MtpProposal, nvtx::Category::Mtp,
                                     static_cast<std::uint64_t>(T));
    Tensor row = hidden;
    if (config_.qwen4) {
        // Qwen4: the MTP head mixer over the block's residual (widened from the BF16 carried
        // hidden) gives the row the heads read.
        const auto h    = dimension(config_.hidden_size);
        Tensor residual = work_.alloc(DType::FP32, {carried_hidden(), T});
        row             = work_.alloc(DType::BF16, {h, T});
        ops::Qwen4HcEntryInputs entry{ops::Qwen4HcEntry::Widen, Tensor{}, hidden, Tensor{}};
        ops::Qwen4HcMixOutputs out{residual, row, Tensor{}};
        const auto& m  = parameters_.qwen4_mtp->head;
        auto mix_scope = work_.scope();
        ops::qwen4_hc_mix(entry, m.weights, config_.rms_norm_eps, m.policy, out, work_,
                          ctx_.stream);
    }
    const std::int32_t public_rows = dimension(parameters_.model.resources().public_token_count);
    // The ranked draft head's rows (the artifact's proposal rows), or the output head's.
    const bool ranked = proposal_head_ != nullptr;
    Tensor drafted =
        ranked ? work_.alloc(DType::BF16, {proposal_head_n_, T}) : matrix_window(logits, T);
    if (ranked) {
        project(row, *proposal_head_, drafted, work_, ctx_.stream);
    } else if (config_.qwen4) {
        project(row, *lm_head_, drafted, work_, ctx_.stream);
    } else {
        project(row, mtp_->output_head, drafted, work_, ctx_.stream);
    }
    const std::int32_t* ids = ranked ? proposal_head_ids_ : nullptr;
    // A ranked head may still draft one of these: the verify refuses it.
    if (!ranked) {
        ops::suppress_tokens(drafted, parameters_.model.resources().suppressed_tokens, ctx_.stream);
    }
    const std::int32_t rows = ids != nullptr ? proposal_head_n_ : public_rows;
    if (choices != nullptr) {
        ops::draft_choices(drafted, rows, ids, proposal_tokens, *choices, work_, ctx_.stream);
        return;
    }
    ops::argmax(drafted, proposal_tokens, rows, ids, ctx_.stream);
}

void TextContext::mtp_forward_batch(const Tensor& ids, const Tensor& hidden,
                                    const Tensor& positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    Tensor& mtp_hidden, int logits_column, Tensor* logits,
                                    Tensor* draft_token, const Tensor* explicit_rope_positions,
                                    const Tensor* input_embeddings, const BridgeInput* bridge) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP batch T must be in [1,prefill_chunk]");
    }
    require_tensor_shape(ids, DType::I32, {T}, "MTP ids");
    require_tensor_shape(positions, DType::I32, {T}, "MTP positions");
    require_tensor_shape(hidden, DType::BF16, {carried_hidden(), T}, "MTP hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {carried_hidden(), T}, "MTP output hidden");
    if (logits_column >= T) { throw std::invalid_argument("MTP logits column out of range"); }
    if (logits_column >= 0) {
        if (logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP logits and draft_token outputs are required");
        }
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP draft token");
    }

    auto position_scope = work_.scope();
    Tensor generated_rope_positions;
    const Tensor* rope_positions = explicit_rope_positions;
    if (rope_positions == nullptr) {
        generated_rope_positions = work_.alloc(DType::I32, {T});
        ops::offset_i32_positions(positions, io_.rope_delta, generated_rope_positions, ctx_.stream);
        rope_positions = &generated_rope_positions;
    } else if (rope_positions->dtype != DType::I32 || rope_positions->ne[0] != T ||
               (rope_positions->ne[1] != 1 && rope_positions->ne[1] != 3) ||
               rope_positions->ne[2] != 1 || rope_positions->ne[3] != 1 ||
               !rope_positions->is_contiguous() || rope_positions->data == nullptr) {
        throw std::invalid_argument("MTP explicit rope positions must be [T] or [T,3]");
    }
    // Qwen4: the bridge's columns are the prompt's last tokens, committed.
    Tensor committed;
    Tensor slot;
    if (bridge && (!config_.qwen4 || T != 1 || !explicit_rope_positions ||
                   explicit_rope_positions->ne[1] != 3 || !bridge->axes)) {
        throw std::invalid_argument("Qwen4 bridge requires one column and three axes");
    }
    if (config_.qwen4) {
        committed = work_.alloc(DType::I32, {1});
        slot = work_.alloc(DType::I32, {1});
        if (bridge) {
            qwen4_bridge_inputs(
                bridge->position, bridge->axes, linear_state_destination_slot_,
                static_cast<int*>(positions.data), static_cast<int*>(rope_positions->data),
                static_cast<int*>(committed.data), static_cast<int*>(slot.data), ctx_.stream);
        } else {
            ops::set_i32_scalar(committed, T, ctx_.stream);
            ops::set_i32_scalar(slot, linear_state_destination_slot_, ctx_.stream);
        }
    }
    ScopedValue<const Tensor*> commit_binding(q4_mtp_committed_,
                                              config_.qwen4 ? &committed : nullptr);
    ScopedValue<const Tensor*> slot_binding(q4_mtp_slots_, config_.qwen4 ? &slot : nullptr);
    mtp_forward_core(ids, hidden, positions, *rope_positions, envelope, mtp_hidden,
                     input_embeddings);

    if (logits_column >= 0) {
        auto logits_scope = work_.scope();
        Tensor col        = mtp_hidden.slice(1, logits_column, 1);
        proposal_argmax(col, *logits, *draft_token);
    }
}

void TextContext::mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                                      const Tensor& position,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    require_tensor_shape(token, DType::I32, {1}, "MTP AR token");
    require_tensor_shape(position, DType::I32, {1}, "MTP AR position");
    require_tensor_shape(previous_hidden, DType::BF16, {carried_hidden(), 1},
                         "MTP AR previous hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {carried_hidden(), 1}, "MTP AR output hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), 1}, "MTP AR logits");
    require_tensor_shape(draft_token, DType::I32, {1}, "MTP AR draft token");

    auto position_scope  = work_.scope();
    Tensor rope_position = work_.alloc(DType::I32, {1});
    ops::offset_i32_positions(position, io_.rope_delta, rope_position, ctx_.stream);
    // Qwen4: a draft step's key joins the working tail (a later pool closes over it); the next
    // committing call loads the committed tail back.
    const Tensor one = config_.qwen4 ? q4_state().ones.slice(0, 0, 1) : Tensor{};
    ScopedValue<const Tensor*> commit_binding(q4_mtp_committed_, config_.qwen4 ? &one : nullptr);
    mtp_forward_core(token, previous_hidden, position, rope_position, envelope, mtp_hidden,
                     nullptr);
    auto logits_scope = work_.scope();
    proposal_argmax(mtp_hidden, logits, draft_token);
}

void TextContext::project_read(const Tensor& input, Tensor& logits, ops::HeadReading reading,
                               cudaStream_t stream) {
    const auto& resources = parameters_.model.resources();
    reading.token_domain  = dimension(resources.public_token_count);
    if (!reading.suppress(resources.suppressed_tokens) ||
        !parameters_.verify_head->project(input, logits, reading, work_, stream)) {
        project(input, *lm_head_, logits, work_, stream);
    }
}

void TextContext::ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                                        const Tensor& rope_positions, const Tensor& kv_table_rows,
                                        const Tensor& linear_state_source_slots,
                                        const Tensor& linear_state_destination_slots,
                                        ops::CausalAttentionExecutionEnvelope envelope,
                                        Tensor& hidden, Tensor& logits,
                                        const ops::SamplingConfig* sampling, Tensor* continuation) {
    const std::int32_t batch = ids.ne[0];
    if (batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("ordinary decode batch size must be in [1,8]");
    }
    require_tensor_shape(ids, DType::I32, {batch}, "ordinary decode ids");
    require_tensor_shape(cache_positions, DType::I32, {batch}, "ordinary decode cache positions");
    require_tensor_shape(rope_positions, DType::I32, {batch}, "ordinary decode RoPE positions");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "ordinary decode KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention source slots");
    require_tensor_shape(linear_state_destination_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention destination slots");
    require_tensor_shape(hidden, DType::BF16, {carried_hidden(), batch}, "ordinary decode hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), batch},
                         "ordinary decode logits");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> source_binding(active_linear_state_source_slots_,
                                                  &linear_state_source_slots);
        ScopedValue<const Tensor*> destination_binding(active_linear_state_destination_slots_,
                                                       &linear_state_destination_slots);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        const ops::ScopedRoundLanes lanes_binding(batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, 1);

        Tensor x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), batch});
        ops::embedding(ids, *embed_, x, stream);
        NullTap tap;
        bool stored = false;
        if (config_.qwen4) {
            const auto* source = static_cast<const std::int32_t*>(linear_state_source_slots.data);
            const auto* destination =
                static_cast<const std::int32_t*>(linear_state_destination_slots.data);
            qwen4_ple_move_slots(q4_state(), source, destination, batch, stream);
            qwen4_state_load(q4_state(), destination, kv_table_rows, batch, stream);
            const Qwen4PleCall call = qwen4_chain_call(
                ids, 1, batch, linear_state_destination_slots, /*keep_round=*/false);
            const Tensor committed = q4_state().ones.slice(0, 0, batch);
            Tensor head = work_.alloc(DType::BF16, {dimension(config_.hidden_size), batch});
            qwen4_forward(x, Phase::Verify, tap, call, head, &hidden, &committed);
            qwen4_ple_advance_tokens(q4_state(), static_cast<const std::int32_t*>(ids.data), 1,
                                     batch, destination, stream);
            qwen4_state_store(q4_state(), destination, kv_table_rows, batch,
                              static_cast<std::int32_t>(rope_positions.numel() / batch), stream);
            project_read(head, logits,
                         {.configs = sampling, .ids = static_cast<const std::int32_t*>(ids.data)},
                         stream);
        } else {
            run_layers(x, Phase::Verify, tap);
            if (continuation)
                stored = ops::try_rmsnorm_offset_store(x, *final_norm_, config_.rms_norm_eps,
                                                       hidden, linear_state_destination_slots,
                                                       *continuation, stream);
            if (!stored) ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, true, hidden, stream);
            project_read(hidden, logits,
                         {.configs = sampling, .ids = static_cast<const std::int32_t*>(ids.data)},
                         stream);
        }
        if (continuation && !stored)
            ops::scatter(hidden, linear_state_destination_slots, *continuation, stream);
    }
    work_.reset();
}

template <class Tap>
void TextContext::target_verify_batch_impl(
    const Tensor& ids, const Tensor& cache_positions, const Tensor& rope_positions,
    const Tensor& valid_columns, const Tensor& kv_table_rows,
    const Tensor& linear_state_source_slots, ops::CausalAttentionExecutionEnvelope envelope,
    Tensor& hidden, Tensor& logits, Tensor& target_tokens, const ops::SamplingConfig* sampling,
    Tap& tap, const ops::GdnSideColumns* sides, const std::int32_t* raw_columns) {
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || batch <= 0 ||
        !holds_rows(static_cast<std::uint64_t>(batch),
                    static_cast<std::uint64_t>(std::max(width - 1, 1)))) {
        throw std::invalid_argument("target verify batch shape is outside the supported domain");
    }
    const std::int32_t columns = width * batch;
    require_tensor_shape(ids, DType::I32, {width, batch}, "target verify batch ids");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "target verify batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "target verify batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "target verify batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "target verify batch KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "target verify batch Linear Attention slots");
    require_tensor_shape(hidden, DType::BF16, {carried_hidden(), width, batch},
                         "target verify batch hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), width, batch},
                         "target verify batch logits");
    require_tensor_shape(target_tokens, DType::I32, {width, batch}, "target verify batch tokens");
    if (sides != nullptr) {
        if (config_.qwen4) { throw std::logic_error("Qwen4 verifies no side drafts"); }
        require_tensor_shape(sides->places, DType::I32, {width, batch},
                             "target verify batch places");
        require_tensor_shape(sides->chain_columns, DType::I32, {batch},
                             "target verify batch chain columns");
    }

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> state_binding(active_linear_state_source_slots_,
                                                 &linear_state_source_slots);
        ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
        ScopedValue<const ops::GdnSideColumns*> sides_binding(active_sides_, sides);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        const ops::ScopedRoundLanes lanes_binding(batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);

        Tensor x        = work_.alloc(DType::BF16, {dimension(config_.hidden_size), columns});
        Tensor flat_ids = ids.view({columns});
        ops::embedding(flat_ids, *embed_, x, stream);
        if constexpr (Tap::enabled) { tap.begin(x); }
        Tensor flat_hidden = hidden.view({carried_hidden(), columns});
        Tensor flat_logits = logits.view({dimension(config_.vocab_size), columns});
        Tensor flat_tokens = target_tokens.view({columns});
        const std::int32_t public_tokens =
            dimension(parameters_.model.resources().public_token_count);
        // The tokens below and the acceptance are all that reads these logits.
        const auto read = [&](const Tensor& input) {
            project_read(input, flat_logits,
                         {.configs      = sampling,
                          .lane_columns = width,
                          .ids          = static_cast<const std::int32_t*>(flat_ids.data)},
                         stream);
            ops::suppress_tokens(flat_logits, parameters_.model.resources().suppressed_tokens,
                                 stream);
        };
        if (config_.qwen4) {
            // The round reads each sequence's PLE state at its source slot along the draft chain
            // and keeps its rows' QSA keys and PLE inputs for qwen4_commit_round.
            qwen4_state_load(q4_state(),
                             static_cast<const std::int32_t*>(linear_state_source_slots.data),
                             kv_table_rows, batch, stream);
            const Qwen4PleCall call = qwen4_chain_call(
                flat_ids, width, batch, linear_state_source_slots, /*keep_round=*/true);
            Tensor head = work_.alloc(DType::BF16, {dimension(config_.hidden_size), columns});
            qwen4_forward(x, Phase::Verify, tap, call, head, &flat_hidden, nullptr);
            read(head);
        } else {
            run_layers(x, Phase::Verify, tap);
            ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, true, flat_hidden, stream);
            read(flat_hidden);
        }
        if constexpr (requires { tap.capture_positions(cache_positions, stream); }) {
            tap.capture_positions(cache_positions, stream);
        }
        ops::speculative_argmax(flat_logits, flat_tokens, public_tokens, width, sampling, stream,
                                raw_columns);
    }
    work_.reset();
}

void TextContext::target_verify_batch(
    const Tensor& ids, const Tensor& cache_positions, const Tensor& rope_positions,
    const Tensor& valid_columns, const Tensor& kv_table_rows,
    const Tensor& linear_state_source_slots, ops::CausalAttentionExecutionEnvelope envelope,
    Tensor& hidden, Tensor& logits, Tensor& target_tokens, const ops::SamplingConfig* sampling,
    const ops::GdnSideColumns* sides, const std::int32_t* raw_columns) {
    NullTap tap;
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, envelope, hidden, logits, target_tokens,
                             sampling, tap, sides, raw_columns);
}

void TextContext::target_verify_batch(
    const Tensor& ids, const Tensor& cache_positions, const Tensor& rope_positions,
    const Tensor& valid_columns, const Tensor& kv_table_rows,
    const Tensor& linear_state_source_slots, ops::CausalAttentionExecutionEnvelope envelope,
    Tensor& hidden, Tensor& logits, Tensor& target_tokens, const ops::SamplingConfig* sampling,
    DFlashFeatureSink& sink, const ops::GdnSideColumns* sides, const std::int32_t* raw_columns) {
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, envelope, hidden, logits, target_tokens,
                             sampling, sink, sides, raw_columns);
}

void TextContext::mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                           const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& mtp_hidden, const Tensor* commit_slots) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kMaximumMtpVerifyWidth) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("MTP decode batch shape is outside the supported domain");
    }
    require_tensor_shape(ids, DType::I32, {width, batch}, "MTP decode batch ids");
    require_tensor_shape(hidden, DType::BF16, {carried_hidden(), width, batch},
                         "MTP decode batch target hidden");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "MTP decode batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "MTP decode batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "MTP decode batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "MTP decode batch KV rows");
    require_tensor_shape(mtp_hidden, DType::BF16, {carried_hidden(), width, batch},
                         "MTP decode batch hidden");

    ScopedValue<const Tensor*> backend_binding(active_backend_kv_table_rows_, &kv_table_rows);
    ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
    ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
    const ops::ScopedRoundLanes lanes_binding(batch);
    ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
    // Qwen4: every call advances the MTP block's QSA tail by its valid columns; the round's
    // alignment (commit_slots) loads it from the state slots first and stores it after, a draft
    // step only extends the working tail.
    ScopedValue<const Tensor*> commit_binding(q4_mtp_committed_,
                                              config_.qwen4 ? &valid_columns : nullptr);
    ScopedValue<const Tensor*> slot_binding(q4_mtp_slots_, config_.qwen4 ? commit_slots : nullptr);
    mtp_forward_core(ids, hidden, cache_positions, rope_positions, envelope, mtp_hidden, nullptr);
}

void TextContext::move_text_keys(const Tensor& kv_table_rows, const Tensor& from,
                                 const Tensor& to) {
    if (batch_text_kv_ == nullptr) { throw std::logic_error("Text KV move has no batch cache"); }
    std::vector<PagedKVBatchLayerView> layers;
    layers.reserve(batch_text_kv_->layers());
    for (std::uint32_t layer = 0; layer < batch_text_kv_->layers(); ++layer) {
        layers.push_back(batch_text_kv_->batch_layer_view(layer));
    }
    ops::causal_kv_move(layers, kv_table_rows, from, to, ctx_.stream);
}

void TextContext::mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens,
                                    ops::DraftChoices* choices) {
    const std::int32_t batch = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {carried_hidden(), batch},
                         "MTP proposal batch hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), batch},
                         "MTP proposal batch logits");
    require_tensor_shape(draft_tokens, DType::I32, {batch}, "MTP proposal batch tokens");
    proposal_argmax(hidden, logits, draft_tokens, choices);
}

void TextContext::attn_mix(const BlockParameters& w, Tensor& x, int fidx, Phase ph) {
    const auto& p  = std::get<AttentionParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    if (active_causal_attention_envelope_ == nullptr) {
        throw std::logic_error("Text GQA execution envelope is not set");
    }

    const auto projection = workspace::text_attention_projection(work_, config_, T);
    Tensor h              = projection.hidden;
    if (q4_input_ != nullptr) {
        h = *q4_input_; // Qwen4: the hyper-connection mixer's output, no input norm
    } else {
        ops::rmsnorm(x, w.input_norm, config_.rms_norm_eps, true, h, s);
    }

    Tensor q         = projection.query.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_attention_heads), T});
    Tensor gate      = projection.gate.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), T});
    Tensor k         = projection.key.view({dimension(config_.attention->head_dim),
                                            dimension(config_.attention->num_key_value_heads), T});
    Tensor v         = projection.value.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat    = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat    = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat    = v.view({dimension(config_.attention->key_width()), T});
    attention_projection(h, p, q_flat, gate_flat, k_flat, v_flat, work_, s);
    dump(h, T, "ah", s);
    dump(q_flat, T, "q", s);
    dump(gate_flat, T, "qg", s);
    dump(k_flat, T, "k", s);
    dump(v_flat, T, "v", s);

    const auto results = workspace::text_attention_results(work_, config_, T);
    Tensor qn =
        results.normalized_query.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_key_value_heads), T});
    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& rope_positions =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    text_qk_norm_rope(rope_for_op, *config_.rope_parameters, *config_.attention,
                      config_.rms_norm_eps, p.query_norm, p.key_norm, q, k, qn, kn, ctx_.execution_view());

    Tensor a = results.attention.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    // Qwen4's MTP block reads its own cache (the backend rows) and its own QSA pools and tail.
    const Tensor& kv_table_rows =
        q4_mtp_ ? (active_backend_kv_table_rows_ != nullptr ? *active_backend_kv_table_rows_
                                                            : io_.backend_kv_table_row)
        : active_kv_table_rows_ != nullptr ? *active_kv_table_rows_
                                           : io_.text_kv_table_row;
    const Qwen4IndexerParameters* indexer = q4_input_ != nullptr ? qwen4_indexer(q4_mtp_) : nullptr;
    const ops::AttentionHeadGeometry geometry{dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_attention_heads),
                                              dimension(config_.attention->num_key_value_heads)};
    const auto scale =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim)));
    const auto cache = (q4_mtp_ ? batch_mtp_kv_ : batch_text_kv_)->batch_layer_view(fidx);
    // The dense causal kernels take the first `dense` rows, QSA the others (after them: it reads
    // the keys they append).
    const std::int32_t dense = indexer != nullptr ? qwen4_dense_rows(T, ph, cache.storage) : T;
    if (!attended_rows_.empty()) {
        for (AttendedRow& row : attended_rows_) {
            row.dense = row.count;
            if (indexer != nullptr) {
                ScopedValue<const ops::CausalAttentionExecutionEnvelope*> own(
                    active_causal_attention_envelope_, &row.envelope);
                row.dense = qwen4_dense_rows(row.count, ph, cache.storage);
                if (row.dense == 0) { continue; }
            }
            const auto columns = [&](const Tensor& t, int dim) {
                return t.slice(dim, row.begin, row.dense);
            };
            auto envelope = row.envelope;
            envelope.max_visible_keys -= static_cast<std::uint32_t>(row.count - row.dense);
            envelope.min_visible_keys =
                std::min(envelope.min_visible_keys, envelope.max_visible_keys);
            auto scope             = work_.scope();
            Tensor a_rows          = columns(a, 2);
            const Tensor gate_rows = columns(gate, 2);
            ops::causal_softmax_attention(columns(qn, 2), columns(kn, 2), columns(v, 2),
                                          columns(cache_positions, 0), Tensor{}, row.table_row,
                                          geometry, scale, cache, envelope, work_, a_rows,
                                          ctx_.execution_view(), &gate_rows);
        }
    } else if (dense == T && active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("Text sequence batch binding does not match aggregate columns");
        }
        const auto batched = [&](const Tensor& t) {
            return t.view({t.ne[0], t.ne[1], width, active_sequence_batch_});
        };
        Tensor a_batch          = batched(a);
        const Tensor gate_batch = batched(gate);
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        ops::causal_softmax_attention(
            batched(qn), batched(kn), batched(v),
            cache_positions.view({width, active_sequence_batch_}), valid, kv_table_rows, geometry,
            scale, cache, *active_causal_attention_envelope_, work_, a_batch, ctx_.execution_view(),
            &gate_batch, active_sides_ != nullptr ? &active_sides_->places : nullptr);
    } else if (dense > 0) {
        const auto first = [&](const Tensor& t, int dim) {
            return dense < T ? t.slice(dim, 0, dense) : t;
        };
        auto envelope = *active_causal_attention_envelope_;
        envelope.max_visible_keys -= static_cast<std::uint32_t>(T - dense);
        envelope.min_visible_keys = std::min(envelope.min_visible_keys, envelope.max_visible_keys);
        Tensor a_rows             = first(a, 2);
        const Tensor gate_rows    = first(gate, 2);
        ops::causal_softmax_attention(first(qn, 2), first(kn, 2), first(v, 2),
                                      first(cache_positions, 0), Tensor{}, kv_table_rows, geometry,
                                      scale, cache, envelope, work_, a_rows, ctx_.execution_view(),
                                      &gate_rows);
    }
    if (indexer != nullptr) {
        qwen4_qsa_attention(*indexer, fidx, q4_mtp_, *q4_input_, dense, qn, kn, v, gate, a, ph);
    }
    // The Op has applied the sigmoid gate: "attn" is the o_proj input the HF oracle hooks.
    dump(qn, T, "qn", s);
    dump(kn, T, "kn", s);
    dump(a, T, "attn", s);

    if (q4_output_ != nullptr) {
        ops::linear(a.view({dimension(config_.attention->query_width()), T}), p.output.weight,
                    *q4_output_, p.output.policy, work_, s);
        dump(*q4_output_, T, "ao", s);
    } else {
        ops::linear_add(a.view({dimension(config_.attention->query_width()), T}), p.output.weight,
                        x, p.output.policy, work_, s);
        dump(x, T, "xa", s);
    }
}

// FUSION-SITE: qwen4_gdn_control_pair
// FUSION-SITE: gdn_gated_norm_regroup
void TextContext::gdn_mix(const BlockParameters& w, Tensor& x, int gidx, Phase ph) {
    const auto& p  = std::get<GdnParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto control = workspace::gdn_control(work_, config_, T);
    Tensor h           = control.hidden;
    Tensor g           = control.g;
    Tensor beta        = control.beta;
    if (q4_input_ != nullptr) {
        // Qwen4: the mixer's output, no input norm; the control is beta then alpha rows.
        h                    = *q4_input_;
        const auto& block_q4 = parameters_.qwen4->layers[static_cast<std::size_t>(t_dump_layer)];
        const auto heads     = dimension(config_.gdn->linear_num_value_heads);
        Tensor ba            = work_.alloc(DType::BF16, {2 * heads, T});
        bool done            = false;
        {
            auto call = work_.scope();
            if (const auto* single = std::get_if<LinearParameters>(&*block_q4.gdn_control)) {
                ops::linear(h, single->weight, ba, single->policy, work_, s);
            } else {
                const auto& seg = std::get<ops::SegmentedProjectionWeights>(*block_q4.gdn_control);
                done = ops::try_gdn_control_pair(h, seg, p.a_log, p.dt_bias, ba, g, beta, work_, s);
                if (!done) {
                    const ops::ProjectionOutput outputs[] = {{&ba, 0, 2 * heads}};
                    ops::segmented_projection(h, seg, outputs, work_, s);
                }
            }
        }
        if (!done) qwen4_gdn_gating(ba, p.a_log, p.dt_bias, g, beta, s);
    } else {
        gdn_norm_control(x, w.input_norm, config_.rms_norm_eps, p, h, g, beta, work_,
                         ctx_.execution_view());
    }

    const auto projection = workspace::gdn_projection(work_, config_, T);
    Tensor z  = projection.output_gate.view({dimension(config_.gdn->linear_value_head_dim),
                                             dimension(config_.gdn->linear_num_value_heads), T});
    Tensor qc = projection.query;
    Tensor kc = projection.key;
    Tensor vc = projection.value;
    // A speculative verify: what follows its projection is one launch, that of its gated norm.
    const bool recorded =
        ph == Phase::Verify && gdn_state_action_ == GdnStateAction::RecordForReplay;
    if (ph == Phase::Verify) {
        if (active_sequence_batch_ == 0 || active_linear_state_source_slots_ == nullptr) {
            throw std::logic_error(
                "Verify GDN requires an explicit sequence batch and state slots");
        }
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("GDN sequence batch binding does not match aggregate columns");
        }
        if (gdn_state_action_ == GdnStateAction::UpdateInPlace && width != 1) {
            throw std::logic_error("In-place batched GDN update requires width one");
        }
    }
    if (recorded) {
        if (replay_records_ == nullptr) {
            throw std::logic_error("Replay-record GDN has no record storage");
        }
        Tensor rows   = replay_records_->layer(gidx, active_sequence_batch_).conv;
        rows          = rows.view({rows.ne[0], T});
        Tensor z_flat = z.view({dimension(config_.gdn->value_width()), T});
        gdn_projection(h, p, rows, z_flat, work_, s);
    } else if (ph == Phase::Verify) {
        const std::int32_t width = active_sequence_width_;
        Tensor projection_input =
            h.view({dimension(config_.hidden_size), width, active_sequence_batch_});
        Tensor query_output =
            qc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
        Tensor key_output =
            kc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
        Tensor value_output =
            vc.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
        Tensor gate_output =
            z.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
        Tensor conv_states = state_.layer_view(static_cast<std::uint32_t>(gidx)).conv;
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        gdn_projection_snapshot(projection_input, p, *config_.gdn, conv_states, valid,
                                *active_linear_state_source_slots_,
                                *active_linear_state_destination_slots_, query_output, key_output,
                                value_output, gate_output, work_, s);
    } else {
        Tensor qkv    = workspace::gdn_prefill_conv(work_, config_, T);
        Tensor z_flat = z.view({dimension(config_.gdn->value_width()), T});
        gdn_projection(h, p, qkv, z_flat, work_, s);
        dump(h, T, "gh", s);
        dump(g, T, "g", s);
        dump(beta, T, "beta", s);
        dump(qkv, T, "qkv", s);
        dump(z_flat, T, "z", s);
        // Each column's convolution is its own, so a launch covers the parts that end in one state.
        const auto layer   = static_cast<std::uint32_t>(gidx);
        const auto joined  = [&] {
            if (!config_.qwen4 || prefill_parts_.size() < 4 || prefill_parts_.size() > 8 ||
                prefill_parts_.size() != attended_rows_.size())
                return false;
            int begin = 0;
            ops::CausalConvPrompt rows[8];
            int count = 0;
            for (const auto& part : prefill_parts_) {
                const int n = part.end - begin;
                if (part.state >= 0 || part.source < 0 || n < 1 || n > 8) return false;
                rows[count++] = {state_.conv_slot(layer, part.source),
                                 state_.conv_slot(layer, part.destination), n};
                begin         = part.end;
            }
            return ops::try_causal_conv1d_short_prompts(
                qkv, p.convolution, {rows, static_cast<std::size_t>(count)}, qc, kc, vc, s);
        };
        if (!joined()) {
            Tensor state;
            std::int32_t begin = 0;
            for (std::size_t at = 0; at < prefill_parts_.size(); ++at) {
                const PrefillPart& part = prefill_parts_[at];
                if (part.source >= 0) { state = state_.conv_slot(layer, part.source); }
                if (at + 1 != prefill_parts_.size() && prefill_parts_[at + 1].state == part.state &&
                    prefill_parts_[at + 1].source < 0) {
                    continue;
                }
                const auto columns = [&](const Tensor& t) {
                    return t.slice(1, begin, part.end - begin);
                };
                Tensor next = part.state < 0 ? state_.conv_slot(layer, part.destination)
                                             : passed_states_->conv_slot(layer, part.state);
                Tensor q = columns(qc), k = columns(kc), v = columns(vc);
                ops::causal_conv1d_silu_split(columns(qkv), p.convolution, state, next, q, k, v, s);
                state = next;
                begin = part.end;
            }
        }
        dump(qc, T, "cq", s);
        dump(kc, T, "ck", s);
        dump(vc, T, "cv", s);
    }

    Tensor q_recurrent = qc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});
    Tensor k_recurrent = kc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});

    Tensor vv = vc.view({dimension(config_.gdn->linear_value_head_dim),
                         dimension(config_.gdn->linear_num_value_heads), T});
    Tensor o  = workspace::gdn_recurrent_output(work_, config_, T)
                   .view({dimension(config_.gdn->linear_value_head_dim),
                          dimension(config_.gdn->linear_num_value_heads), T});
    const auto scale =
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim)));
    // A verify's tensors by sequence.
    const auto rows = [&](const Tensor& t) {
        return t.view({t.ne[0], t.ne[1], active_sequence_width_, active_sequence_batch_});
    };
    const auto gate_rows = [&](const Tensor& t) {
        return t.view({t.ne[0], active_sequence_width_, active_sequence_batch_});
    };
    if (ph == Phase::Verify && !recorded) {
        Tensor recurrent_states = state_.layer_view(static_cast<std::uint32_t>(gidx)).recurrent;
        Tensor out_rows         = rows(o);
        ops::gated_delta_net_batch_update(
            rows(q_recurrent), rows(k_recurrent), rows(vv), gate_rows(g), gate_rows(beta), scale,
            /*normalize_qk=*/true, recurrent_states, *active_linear_state_source_slots_,
            *active_linear_state_destination_slots_, out_rows, s);
    } else if (!recorded) {
        const auto layer   = static_cast<std::uint32_t>(gidx);
        const auto joint_recurrence = [&] {
            if (!config_.qwen4 || prefill_parts_.size() < 4 || prefill_parts_.size() > 8)
                return false;
            ops::GdnPrompt prompts[8]{};
            for (std::size_t i = 0; i < prefill_parts_.size(); i++) {
                const auto& part = prefill_parts_[i];
                if (part.source < 0 || part.state >= 0 || part.destination < 0) return false;
                prompts[i] = {state_.recurrent_slot(layer, part.source),
                              state_.recurrent_slot(layer, part.destination), part.end};
            }
            return ops::try_gated_delta_net_prompts(q_recurrent, k_recurrent, vv, g, beta, scale,
                                                    {prompts, prefill_parts_.size()}, work_, o,
                                                    ctx_.execution_view());
        };
        if (!joint_recurrence()) {
            Tensor state;
            std::int32_t begin = 0;
            for (const PrefillPart& piece : prefill_parts_) {
                if (piece.source >= 0) { state = state_.recurrent_slot(layer, piece.source); }
                const auto part = [&](const Tensor& t, int columns) {
                    return t.slice(columns, begin, piece.end - begin);
                };
                Tensor next = piece.state < 0 ? state_.recurrent_slot(layer, piece.destination)
                                              : passed_states_->recurrent_slot(layer, piece.state);
                Tensor out  = part(o, 2);
                // The launch before a later part's wrote the state it reads; a sequence's first
                // part reads one that no launch of this call writes.
                DeviceExecutionView execution = ctx_.execution_view();
                execution.state_loads_early   = piece.source >= 0;
                ops::gated_delta_net(part(q_recurrent, 2), part(k_recurrent, 2), part(vv, 2),
                                     part(g, 1), part(beta, 1), scale, /*normalize_qk=*/true, work_,
                                     state, next, out, execution);
                state = next;
                begin = piece.end;
            }
        }
    }

    Tensor on = workspace::gdn_normalized_output(work_, config_, T)
                    .view({dimension(config_.gdn->linear_value_head_dim),
                           dimension(config_.gdn->linear_num_value_heads), T});
    // An out_proj kept in llama.cpp's tiled value-head column order takes its input regrouped the
    // same way: the norm writes it so where it can (the same bytes), else a copy into the
    // recurrent output, which is dead after the norm.
    const auto groups = static_cast<std::int32_t>(config_.gdn->linear_num_key_heads);
    const bool tiled  = config_.gdn->output_heads_tiled;
    const bool fused  = tiled && (recorded || ops::gated_rmsnorm_regroups(o, p.norm, z, on));
    const auto gate   = config_.qwen4 && config_.qwen4->gdn_gate == GdnOutputGate::Sigmoid
                            ? ops::GateActivation::Sigmoid
                            : ops::GateActivation::Silu;
    if (recorded) {
        const GdnReplayRecordLayer records = replay_records_->layer(gidx, active_sequence_batch_);
        const auto states                  = state_.layer_view(static_cast<std::uint32_t>(gidx));
        ops::GdnMixRecord mix;
        mix.projected   = records.conv;
        mix.conv_weight = p.convolution;
        mix.conv_states = states.conv;
        mix.g           = gate_rows(g);
        mix.beta        = gate_rows(beta);
        mix.ssm_states  = states.recurrent;
        if (active_valid_columns_ != nullptr) { mix.valid_columns = *active_valid_columns_; }
        mix.initial_state_slots = *active_linear_state_source_slots_;
        mix.sides               = active_sides_;
        ops::GdnOwedLayer owed;
        if (owed_folds_ != nullptr) {
            owed     = owed_folds_->layer(gidx);
            mix.owed = &owed;
        }
        mix.norm                = p.norm;
        mix.gate                = rows(z);
        mix.scale               = scale;
        mix.eps                 = config_.rms_norm_eps;
        mix.groups              = tiled ? groups : 0;
        mix.activation          = gate;
        mix.key_record          = records.key;
        mix.value_record        = records.value;
        mix.gate_record         = records.gate;
        mix.out                 = rows(on);
        mix.query               = rows(q_recurrent);
        mix.key                 = rows(k_recurrent);
        mix.value               = rows(vv);
        mix.recurrent           = rows(o);
        ops::gated_delta_net_mix_record(mix, work_, s);
    } else if (fused) {
        ops::gated_rmsnorm_regrouped(o, p.norm, z, config_.rms_norm_eps, groups, on,
                                     ctx_.execution_view(), gate);
    } else {
        ops::gated_rmsnorm(o, p.norm, z, config_.rms_norm_eps, on, ctx_.execution_view(), gate);
    }
    dump(o, T, "o", s);
    dump(on, T, fused ? "on_tiled" : "on", s);

    Tensor projected = on;
    if (tiled && !fused) {
        ops::regroup_bf16_heads(on, groups, o, s);
        projected = o;
    }
    if (q4_output_ != nullptr) {
        ops::linear(projected.view({dimension(config_.gdn->value_width()), T}), p.output.weight,
                    *q4_output_, p.output.policy, work_, s);
        dump(*q4_output_, T, "go", s);
    } else {
        ops::linear_add(projected.view({dimension(config_.gdn->value_width()), T}), p.output.weight,
                        x, p.output.policy, work_, s);
        dump(x, T, "xg", s);
    }
}

ops::SparseMoeHints TextContext::next_projection_hints(int layer) const {
    const auto next = static_cast<std::size_t>(layer) + 1;
    return next < parameters_.text.layers.size() ? parameters_.text.layers[next].projection_prefetch
                                                 : ops::SparseMoeHints{};
}

void TextContext::mlp_tail(const BlockParameters& weights, Tensor& x, Phase,
                           const ops::SparseMoeHints& hints) {
    Tensor h = workspace::post_mixer_hidden(work_, config_, x.ne[1]);
    ops::rmsnorm(x, weights.post_attention_norm, config_.rms_norm_eps, true, h, ctx_.stream);
    dump(h, x.ne[1], "mh", ctx_.stream);
    ffn(h, weights.ffn, x, hints, work_, ctx_.execution_view());
    dump(x, x.ne[1], "x", ctx_.stream);
}

template <class Tap>
void TextContext::run_layers(Tensor& x, Phase ph, Tap& tap) {
    const bool prefill = ph == Phase::Prefill;
    // Prefill takes the token-invariant route profile; verify keeps the speed-tuned routes.
    const ops::ScopedPrefillRoutes route_profile(prefill);
    for (std::size_t layer = 0; layer < parameters_.text.layers.size(); ++layer) {
        const auto& block  = parameters_.text.layers[layer];
        const bool full    = config_.layer_types[layer] == MixerKind::FullAttention;
        const auto compact = dimension(config_.compact_layer_indices[layer]);
        t_dump_layer       = static_cast<int>(layer);
        nvtx::ScopedRange layer_range(
            full ? (prefill ? nvtx::Name::PrefillLayerFull : nvtx::Name::VerifyLayerFull)
                 : (prefill ? nvtx::Name::PrefillLayerGdn : nvtx::Name::VerifyLayerGdn),
            full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
        try {
            {
                nvtx::ScopedRange mixer_range(
                    full ? (prefill ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention)
                         : (prefill ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn),
                    full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
                auto scope = work_.scope();
                if (full) {
                    attn_mix(block, x, compact, ph);
                } else {
                    gdn_mix(block, x, compact, ph);
                }
            }
            {
                nvtx::ScopedRange range(prefill ? nvtx::Name::PrefillPostMixer
                                                : nvtx::Name::VerifyPostMixer,
                                        nvtx::Category::PostMixer, layer);
                auto scope = work_.scope();
                mlp_tail(block, x, ph, next_projection_hints(static_cast<int>(layer)));
            }
            if constexpr (Tap::enabled) {
                tap.capture_layer(static_cast<int>(layer), x, ctx_.stream);
            }
        } catch (const std::exception&) {
            rethrow_with_context("text/layers/" + std::to_string(layer) +
                                 (prefill ? " prefill" : " verify") +
                                 " columns=" + std::to_string(x.ne[1]));
        }
    }
}

void TextContext::run_layers(Tensor& x, Phase ph) {
    NullTap tap;
    run_layers(x, ph, tap);
}

Qwen4QsaRowsView TextContext::qwen4_qsa_rows(const AttendedRow& row) const {
    Qwen4QsaRowsView out;
    out.width               = row.count;
    out.batch               = 1;
    out.rows.positions      = active_cache_positions_->slice(0, row.begin, row.count);
    out.rows.rope_positions = active_rope_positions_->slice(0, row.begin, row.count);
    out.rows.positions      = out.rows.positions.view({row.count, 1});
    out.rows.rope_positions = out.rows.rope_positions.view({row.count, 1, 1});
    out.rows.table_rows     = row.table_row;
    return out;
}

Qwen4QsaRowsView TextContext::qwen4_qsa_rows(std::int32_t columns, bool mtp) const {
    const std::int32_t batch = active_sequence_batch_ != 0 ? active_sequence_batch_ : 1;
    const std::int32_t width = active_sequence_batch_ != 0 ? active_sequence_width_ : columns;
    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& rope_positions =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    const Tensor& kv_table_rows =
        mtp ? (active_backend_kv_table_rows_ != nullptr ? *active_backend_kv_table_rows_
                                                        : io_.backend_kv_table_row)
        : active_kv_table_rows_ != nullptr ? *active_kv_table_rows_
                                           : io_.text_kv_table_row;
    Qwen4QsaRowsView out;
    out.width               = width;
    out.batch               = batch;
    const std::int32_t axes = static_cast<std::int32_t>(rope_positions.numel() / columns);
    out.rows.positions      = cache_positions.view({width, batch});
    out.rows.rope_positions = rope_positions.view({width, batch, axes});
    if (active_valid_columns_ != nullptr) { out.rows.valid_columns = *active_valid_columns_; }
    out.rows.table_rows = kv_table_rows.view({batch});
    return out;
}

ops::Qwen4QsaIndexCache TextContext::qwen4_qsa_cache(std::int32_t fidx, bool mtp,
                                                     std::int32_t axes) const {
    const auto& state               = q4_state();
    const qwen3_5::PagedKVCache* kv = mtp ? batch_mtp_kv_ : batch_text_kv_;
    const auto layer                = static_cast<std::uint32_t>(fidx);
    const std::size_t tail =
        mtp ? static_cast<std::size_t>(batch_text_kv_->layers()) + static_cast<std::size_t>(fidx)
            : static_cast<std::size_t>(fidx);
    if (kv == nullptr || tail >= state.tail_keys.size()) {
        throw std::logic_error("Qwen4 QSA state is not bound to this program");
    }
    if (axes != 1 && axes != 3) { throw std::logic_error("Qwen4 QSA takes 1 or 3 RoPE axes"); }
    const Tensor pages = kv->indexer_pages(layer);
    ops::Qwen4QsaIndexCache out;
    out.pooled =
        pages.view({ops::kQwen4QsaIndexDim, ops::kQwen4QsaPoolsPerPage,
                    static_cast<std::int32_t>(
                        pages.numel() / (ops::kQwen4QsaIndexDim * ops::kQwen4QsaPoolsPerPage))});
    out.block_tables = kv->batch_layer_view(layer).block_tables;
    out.tail_keys    = state.tail_keys[tail];
    // A row's first-member position in the call's axes (qwen4_state_load fills both forms).
    out.tail_positions = axes == 3 ? state.tail_positions[tail] : state.tail_positions1[tail];
    return out;
}

// The indexer of the block in hand (the MTP block's when `mtp`), or null: no QSA.
const Qwen4IndexerParameters* TextContext::qwen4_indexer(bool mtp) const {
    if (!qwen4_qsa_available()) { return nullptr; }
    if (mtp) {
        const auto& block = parameters_.qwen4_mtp;
        return block && block->block.indexer ? &*block->block.indexer : nullptr;
    }
    const auto& layers = parameters_.qwen4->layers;
    if (t_dump_layer < 0 || static_cast<std::size_t>(t_dump_layer) >= layers.size()) {
        return nullptr;
    }
    const auto& indexer = layers[static_cast<std::size_t>(t_dump_layer)].indexer;
    return indexer ? &*indexer : nullptr;
}

// How many of a call's T rows, from the first on, the dense causal kernels take. Up to the dense
// context a row selects every key it sees, and those kernels are the faster there. A call within it
// is theirs whole. Of a prompt's call that passes it over INT8 keys the rows within are: a row's
// kernel, so its bytes, then follow its place in the context, not the call that carries it. Other
// calls that pass it are QSA's whole, and so is every call of the invariant profile, whose kernel
// gives a row the same bytes at any length, and of a geometry the dense kernels do not take
// (Qwen3.8-Flash-Next's 24 heads).
std::int32_t TextContext::qwen4_dense_rows(std::int32_t T, Phase ph, KvCacheStorage storage) const {
    if (ops::invariant_routes_active() ||
        !ops::causal_softmax_attention_supports(
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)})) {
        return 0;
    }
    const auto past =
        static_cast<std::int64_t>(active_causal_attention_envelope_->max_visible_keys) -
        static_cast<std::int64_t>(config_.qwen4->indexer.dense_context());
    if (past <= 0) { return T; }
    const bool by_row = ph == Phase::Prefill && active_sequence_batch_ == 0 &&
                        storage == KvCacheStorage::Int8Group64;
    return by_row ? static_cast<std::int32_t>(std::max<std::int64_t>(T - past, 0)) : 0;
}

// QSA (ninferno/ops/qwen4_qsa.h) for the attention layer `fidx` (the MTP block's when `mtp`):
// the indexer's raw keys (kept for the commit) and queries, the pools the call completes; then, for
// the rows from `dense` on, the selection and the sparse or masked attention into `a`.
void TextContext::qwen4_qsa_attention(const Qwen4IndexerParameters& indexer, std::int32_t fidx,
                                      bool mtp, const Tensor& hidden, std::int32_t dense,
                                      const Tensor& qn, const Tensor& kn, const Tensor& v,
                                      const Tensor& gate, Tensor& a, Phase ph) {
    cudaStream_t s   = ctx_.stream;
    const int T      = hidden.ne[1];
    const auto dim   = ops::kQwen4QsaIndexDim;
    const auto heads = ops::kQwen4QsaIndexHeads;
    // The raw keys stay until the commit (qwen4_forward's root); the queries are this call's.
    Tensor keys    = mtp ? (q4_mtp_index_keys_.data != nullptr ? q4_mtp_index_keys_.view({dim, T})
                                                               : work_.alloc(DType::BF16, {dim, T}))
                     : q4_index_keys_.data != nullptr ? q4_index_keys_.slice(2, fidx, 1).view({dim, T})
                                                      : work_.alloc(DType::BF16, {dim, T});
    Tensor queries = work_.alloc(DType::BF16, {dim * heads, T});
    // Every output column was supplied by dense attention. Keep
    // the original allocation order but skip the unused projection.
    if (ph == Phase::Prefill && !mtp && attended_rows_.size() >= 2 && attended_rows_.size() <= 8 &&
        std::all_of(attended_rows_.begin(), attended_rows_.end(), [](const AttendedRow& row) {
            return row.dense == row.count && row.count >= 1 && row.count <= 2051;
        })) {
        ops::Qwen4QsaRows prompts[8]{};
        int first = 0, i = 0;
        for (const auto& row : attended_rows_) {
            if (row.begin != first) throw std::logic_error("QSA joint prompts must be contiguous");
            prompts[i++] = qwen4_qsa_rows(row).rows;
            first += row.count;
        }
        auto call = work_.scope();
        ops::linear(hidden, indexer.key.weight, keys, indexer.key.policy, work_, s);
        const ops::Qwen4QsaIndexNorms norms{indexer.query_norm, indexer.key_norm,
                                            config_.rms_norm_eps,
                                            config_.rope_parameters->rope_theta};
        ops::qwen4_qsa_joint_pools(keys, norms, {prompts, attended_rows_.size()},
                                   qwen4_qsa_cache(fidx, false, 1), s);
        return;
    }
    {
        auto call = work_.scope();
        // The entire output already came from dense causal attention.
        // Leave the key projection scratch at its old offset. Require
        // enough work for two pool blocks per SM in preparation.
        const bool only_pools = attended_rows_.empty() && dense == T &&
                                T >= 8 * std::max(1, ctx_.execution_view().multiprocessor_count);
        // A QSA prefill may still need the causal bitmap (e.g. 24 heads).
        // If every visible pool fits, even that bitmap is independent of Q.
        const bool all_pools = ph == Phase::Prefill && attended_rows_.empty() && dense == 0 &&
                               active_causal_attention_envelope_->max_visible_keys <=
                                   config_.qwen4->indexer.dense_context();
        if (only_pools || all_pools)
            queries = Tensor{};
        else
            ops::linear(hidden, indexer.query.weight, queries, indexer.query.policy, work_, s);
        ops::linear(hidden, indexer.key.weight, keys, indexer.key.policy, work_, s);
    }
    if (attended_rows_.empty()) {
        qwen4_qsa_attend(indexer, fidx, mtp, qwen4_qsa_rows(T, mtp), dense, queries, keys, qn, kn,
                         v, gate, a, ph);
        return;
    }
    // A short joint continuation already packs the inputs in sequence order.
    // INT8 rows merge their own splits in order regardless of the batch.
    // The full score plane here is at most 32 * 4095 floats, well below
    // the tiling budget. The planner reserves the same total prefill width.
    const auto joint_sparse = [&] {
        if (ph != Phase::Prefill || mtp || attended_rows_.size() < 4 || attended_rows_.size() > 8 ||
            !active_cache_positions_ || !active_rope_positions_ || active_valid_columns_ ||
            ctx_.compute_capability() != 120 || qn.ne[1] != 16 ||
            batch_text_kv_->batch_layer_view(fidx).storage != KvCacheStorage::Int8Group64)
            return false;
        const auto batch = static_cast<std::int32_t>(attended_rows_.size());
        const auto width = attended_rows_[0].count;
        if (width < 1 || width > 4 || T != width * batch || active_cache_positions_->numel() != T ||
            active_rope_positions_->numel() != T ||
            active_causal_attention_envelope_->max_visible_keys >= 16384)
            return false;
        auto* tables = static_cast<std::int32_t*>(attended_rows_[0].table_row.data);
        if (!tables) return false;
        for (int i = 0; i < batch; ++i) {
            const auto& row = attended_rows_[i];
            if (row.count != width || row.begin != i * width || row.dense != 0 ||
                row.envelope.max_visible_keys < config_.qwen4->indexer.dense_context() + width ||
                row.table_row.dtype != DType::I32 || row.table_row.data != tables + i)
                return false;
        }
        Qwen4QsaRowsView view;
        view.width               = width;
        view.batch               = batch;
        view.rows.positions      = active_cache_positions_->view({width, batch});
        view.rows.rope_positions = active_rope_positions_->view({width, batch, 1});
        view.rows.table_rows     = Tensor(tables, DType::I32, {batch});
        auto scope               = work_.scope();
        qwen4_qsa_attend(indexer, fidx, false, view, 0, queries, keys, qn, kn, v, gate, a, ph);
        return true;
    };
    if (joint_sparse()) return;
    // A joint call: each sequence its own rows, pools and keys.
    for (const AttendedRow& row : attended_rows_) {
        ScopedValue<const ops::CausalAttentionExecutionEnvelope*> own(
            active_causal_attention_envelope_, &row.envelope);
        const auto of = [&](const Tensor& t, int at) { return t.slice(at, row.begin, row.count); };
        auto scope    = work_.scope();
        Tensor a_rows = of(a, 2);
        qwen4_qsa_attend(indexer, fidx, mtp, qwen4_qsa_rows(row), row.dense, of(queries, 1),
                         of(keys, 1), of(qn, 2), of(kn, 2), of(v, 2), of(gate, 2), a_rows, ph);
    }
}

// The rows of `view` by QSA: see qwen4_qsa_attention, which made their raw queries and keys.
void TextContext::qwen4_qsa_attend(const Qwen4IndexerParameters& indexer, std::int32_t fidx,
                                   bool mtp, const Qwen4QsaRowsView& view, std::int32_t dense,
                                   const Tensor& queries, const Tensor& keys, const Tensor& qn,
                                   const Tensor& kn, const Tensor& v, const Tensor& gate, Tensor& a,
                                   Phase ph) {
    cudaStream_t s   = ctx_.stream;
    const auto axes  = view.rows.rope_positions.ne[2];
    const auto cache = qwen4_qsa_cache(fidx, mtp, axes);
    const auto dim   = ops::kQwen4QsaIndexDim;
    const auto heads = ops::kQwen4QsaIndexHeads;
    Tensor query;
    if (queries.data) query = work_.alloc(DType::FP32, {dim, heads, view.width, view.batch});
    const ops::Qwen4QsaIndexNorms norms{indexer.query_norm, indexer.key_norm, config_.rms_norm_eps,
                                        config_.rope_parameters->rope_theta};
    const auto raw = queries.data ? queries.view({dim, heads, view.width, view.batch}) : Tensor{};
    if (queries.data || dense > 0) {
        // The INT8 prefill cut passes only the remaining rows to the selector.
        // Keep the projection width and all raw keys, including any pool that
        // spans this cut. Reserve the packed grid for long, mostly dense calls.
        const bool suffix = ph == Phase::Prefill && view.batch == 1 && queries.data &&
                            !view.rows.valid_columns.data && dense < view.width &&
                            view.width >= 1024 && 8LL * dense >= 7LL * view.width;
        ops::qwen4_qsa_index_prepare(raw, keys.view({dim, view.width, view.batch}), norms,
                                     view.rows, cache, query, s, nullptr, suffix ? dense : 0);
    }
    if (dense == view.width * view.batch) { return; }
    // The rows past the dense context: all of them, or one sequence's last.
    const std::int32_t width = view.width - dense;
    const auto rest          = [&](const Tensor& t, int dim) { return t.slice(dim, dense, width); };
    ops::Qwen4QsaRows rows   = view.rows;
    auto pools               = cache;
    if (dense > 0) {
        rows.positions = rest(rows.positions, 0);
        // Neither the selection nor the attention rotates; the axes of a slice would lie apart.
        rows.rope_positions = rows.positions.view({width, 1, 1});
        pools               = qwen4_qsa_cache(fidx, mtp, 1);
    }
    const auto envelope = *active_causal_attention_envelope_;
    const auto max_keys = static_cast<std::int32_t>(envelope.max_visible_keys);
    const ops::Qwen4QsaSelection selection =
        ops::qwen4_qsa_allocate_selection(work_, max_keys, width, view.batch);
    if (queries.data) {
        ops::qwen4_qsa_index_select(rest(query, 2), rows, pools, selection, s);
    } else {
        ops::qwen4_qsa_index_prepare(raw, keys.view({dim, view.width, view.batch}), norms,
                                     view.rows, cache, query, s, &selection);
    }
    const auto rows_of = [&](const Tensor& t) {
        return rest(t.view({t.ne[0], t.ne[1], view.width, view.batch}), 2);
    };
    const Tensor g4 = rows_of(gate);
    Tensor a4       = rows_of(a);
    const auto layer_view =
        (mtp ? batch_mtp_kv_ : batch_text_kv_)->batch_layer_view(static_cast<std::uint32_t>(fidx));
    if (ph != Phase::Prefill && width <= ops::kQwen4QsaMaxSparseRows) {
        ops::qwen4_qsa_sparse_attention(rows_of(qn), rows_of(kn), rows_of(v), rows, selection,
                                        layer_view, work_, a4, ctx_.execution_view(), &g4);
    } else {
        ops::qwen4_qsa_masked_attention(rows_of(qn), rows_of(kn), rows_of(v), rows, selection,
                                        layer_view, envelope, work_, a4, ctx_.execution_view(),
                                        &g4);
    }
}

void TextContext::qwen4_qsa_commit(std::int32_t columns, const Tensor& committed,
                                   ops::Qwen4QsaCount count) {
    qwen4_qsa_commit(qwen4_qsa_rows(columns), 0, committed, count);
}

void TextContext::qwen4_qsa_commit(const Qwen4QsaRowsView& view, std::int32_t begin,
                                   const Tensor& committed, ops::Qwen4QsaCount count) {
    const auto axes   = view.rows.rope_positions.ne[2];
    const auto layers = static_cast<std::int32_t>(q4_index_keys_.ne[2]);
    std::vector<Tensor> keys;
    std::vector<ops::Qwen4QsaIndexCache> caches;
    for (std::int32_t l = 0; l < layers; ++l) {
        const Tensor layer = q4_index_keys_.slice(2, l, 1);
        keys.push_back(layer.view({layer.ne[0], layer.ne[1]})
                           .slice(1, begin, view.width * view.batch)
                           .view({ops::kQwen4QsaIndexDim, view.width, view.batch}));
        caches.push_back(qwen4_qsa_cache(l, false, axes));
    }
    ops::qwen4_qsa_commit(keys, caches, view.rows, committed, ctx_.stream, count);
}

// Qwen4's MTP block (llama.cpp graph_mtp) to its attention's input: eh_proj over
// [enorm(emb) ; hnorm(h_s)] for every stream gives the residual, and the block's first mix of it
// `out`.
void TextContext::qwen4_mtp_stem(const Tensor& ids, const Tensor& hidden,
                                 const Tensor* input_embeddings, ops::Qwen4HcMixOutputs& out) {
    const auto& m      = *parameters_.qwen4_mtp;
    cudaStream_t s     = ctx_.stream;
    const int T        = static_cast<int>(ids.numel());
    const auto h       = dimension(config_.hidden_size);
    const auto streams = dimension(config_.qwen4->hc.count);
    const auto hc      = carried_hidden();
    const float eps    = config_.rms_norm_eps;
    auto stem          = work_.scope();
    Tensor emb;
    if (input_embeddings != nullptr) {
        emb = input_embeddings->view({h, T});
    } else {
        emb = work_.alloc(DType::BF16, {h, T});
        ops::embedding(ids.view({T}), *embed_, emb, s);
    }
    Tensor widened = work_.alloc(DType::BF16, {h, streams * T});
    {
        auto scope    = work_.scope();
        Tensor packed = work_.alloc(DType::BF16, {2 * h, streams * T});
        qwen4_mtp_pack(emb, hidden.view({hc, T}), m.embedding_norm, m.hidden_norm, eps, packed, s);
        ops::linear(packed, m.input_projection.weight, widened, m.input_projection.policy, work_,
                    s);
    }
    const ops::Qwen4HcEntryInputs entry{ops::Qwen4HcEntry::Widen, Tensor{}, widened.view({hc, T}),
                                        Tensor{}};
    ops::qwen4_hc_mix(entry, m.block.hc_attention.weights, eps, m.block.hc_attention.policy, out,
                      work_, s);
}

// The columns of a prompt whose output of the MTP block nobody reads: their keys and values go into
// its cache, their indexer keys into its pools and its tail, and that is all of the block they run.
void TextContext::qwen4_mtp_append(const Tensor& ids, const Tensor& hidden,
                                   const Tensor* input_embeddings, const Tensor& positions,
                                   const Tensor& rope_positions) {
    const auto& block     = parameters_.qwen4_mtp->base;
    const auto& attention = std::get<AttentionParameters>(block.mixer);
    const auto& heads     = *config_.attention;
    cudaStream_t s        = ctx_.stream;
    const int T           = static_cast<int>(ids.numel());
    const float eps       = config_.rms_norm_eps;
    auto call             = work_.scope();
    Tensor mixed          = work_.alloc(DType::BF16, {dimension(config_.hidden_size), T});
    // The attention's input alone is kept of the stem, and a column of it is that column's.
    for (int first = 0; first < T; first += workspace::kQwen4StemTokens) {
        const int count = std::min(T - first, workspace::kQwen4StemTokens);
        auto stem       = work_.scope();
        Tensor columns  = mixed.slice(1, first, count);
        ops::Qwen4HcMixOutputs out{
            work_.alloc(DType::FP32, {carried_hidden(), count}), columns,
            work_.alloc(DType::FP32, {dimension(config_.qwen4->hc.count), count})};
        Tensor embeddings;
        if (input_embeddings != nullptr) { embeddings = input_embeddings->slice(1, first, count); }
        qwen4_mtp_stem(ids.slice(0, first, count), hidden.slice(1, first, count),
                       input_embeddings != nullptr ? &embeddings : nullptr, out);
    }
    {
        auto append         = work_.scope();
        const auto key_rows = [&] {
            return work_.alloc(
                DType::BF16, {dimension(heads.head_dim), dimension(heads.num_key_value_heads), T});
        };
        Tensor k = key_rows(), v = key_rows(), kn = key_rows();
        Tensor k_flat = k.view({dimension(heads.key_width()), T});
        Tensor v_flat = v.view({dimension(heads.key_width()), T});
        attention_kv_projection(mixed, attention, heads, k_flat, v_flat, work_, s);
        ops::rmsnorm(k, attention.key_norm, eps, true, kn, s);
        text_rope(rope_positions, *config_.rope_parameters, kn, ctx_.execution_view());
        ops::kv_cache_append(kn, v, positions, mtp_kv_.layer_view(0), s);
    }
    const Qwen4IndexerParameters* indexer = qwen4_indexer(true);
    if (indexer == nullptr) { return; }
    ScopedPositions cache_binding(active_cache_positions_, positions);
    ScopedPositions rope_binding(active_rope_positions_, rope_positions);
    const auto view = qwen4_qsa_rows(T, true);
    const auto axes = view.rows.rope_positions.ne[2];
    if (q4_mtp_slots_ != nullptr && !q4_mtp_tail_held_) {
        qwen4_state_load(q4_state(), static_cast<const std::int32_t*>(q4_mtp_slots_->data),
                         view.rows.table_rows, view.batch, s, true);
    }
    Tensor flat = work_.alloc(DType::BF16, {ops::kQwen4QsaIndexDim, T});
    {
        auto linear = work_.scope();
        ops::linear(mixed, indexer->key.weight, flat, indexer->key.policy, work_, s);
    }
    const Tensor keys[1] = {flat.view({ops::kQwen4QsaIndexDim, view.width, view.batch})};
    const ops::Qwen4QsaIndexCache caches[1] = {qwen4_qsa_cache(0, true, axes)};
    Tensor queries;
    ops::qwen4_qsa_index_prepare(
        Tensor{}, keys[0],
        {indexer->query_norm, indexer->key_norm, eps, config_.rope_parameters->rope_theta},
        view.rows, caches[0], queries, s);
    ops::qwen4_qsa_commit(keys, caches, view.rows, *q4_mtp_committed_, s);
    if (q4_mtp_piece_ != nullptr) {
        qwen4_store_piece(*q4_mtp_piece_, view.rows.table_rows, axes, true);
    } else if (q4_mtp_slots_ != nullptr) {
        qwen4_state_store(q4_state(), static_cast<const std::int32_t*>(q4_mtp_slots_->data),
                          view.rows.table_rows, view.batch, axes, s, true);
    }
}

// The whole block: one attention block (its own mixers, its attention over the MTP cache, MoE)
// updates the residual, and `mtp_hidden` receives it as BF16 [S*H, T] (the next step's h; the head
// mixer runs in proposal_argmax). Positions, envelope and rows come from the caller's bindings.
void TextContext::qwen4_mtp_forward(const Tensor& ids, const Tensor& hidden,
                                    const Tensor* input_embeddings, Tensor& mtp_hidden) {
    const auto& m      = *parameters_.qwen4_mtp;
    cudaStream_t s     = ctx_.stream;
    const int T        = static_cast<int>(ids.numel());
    const auto h       = dimension(config_.hidden_size);
    const auto streams = dimension(config_.qwen4->hc.count);
    const auto hc      = carried_hidden();
    const float eps    = config_.rms_norm_eps;
    Tensor res[2]    = {work_.alloc(DType::FP32, {hc, T}), work_.alloc(DType::FP32, {hc, T})};
    Tensor inject[2] = {work_.alloc(DType::FP32, {streams, T}),
                        work_.alloc(DType::FP32, {streams, T})};
    Tensor mixed     = work_.alloc(DType::BF16, {h, T});
    Tensor block     = work_.alloc(DType::BF16, {h, T});
    // A committing call keeps the indexer's raw keys until its tail commit below, a round's
    // alignment until the round's end (qwen4_recommit_round).
    const bool qsa      = qwen4_qsa_available() && parameters_.qwen4_mtp->block.indexer.has_value();
    const bool commit   = qsa && q4_mtp_committed_ != nullptr;
    const bool aligns   = commit && q4_mtp_slots_ != nullptr && active_sequence_batch_ != 0;
    q4_mtp_index_keys_  = aligns   ? q4_state().round_mtp_index_keys.slice(1, 0, T)
                          : commit ? work_.alloc(DType::BF16, {ops::kQwen4QsaIndexDim, T})
                                   : Tensor{};
    const auto mtp_rows = qwen4_qsa_rows(T, true);
    if (qsa && q4_mtp_slots_ != nullptr && !q4_mtp_tail_held_) {
        qwen4_state_load(q4_state(), static_cast<const std::int32_t*>(q4_mtp_slots_->data),
                         mtp_rows.rows.table_rows, mtp_rows.batch, s, true);
    }
    {
        ops::Qwen4HcMixOutputs out{res[0], mixed, inject[0]};
        qwen4_mtp_stem(ids, hidden, input_embeddings, out);
    }
    {
        auto scope = work_.scope();
        q4_input_  = &mixed;
        q4_output_ = &block;
        q4_mtp_    = true;
        try {
            attn_mix(m.base, mixed, 0, Phase::Verify);
        } catch (...) {
            q4_input_  = nullptr;
            q4_output_ = nullptr;
            q4_mtp_    = false;
            throw;
        }
        q4_input_  = nullptr;
        q4_output_ = nullptr;
        q4_mtp_    = false;
    }
    if (commit) {
        const auto view      = qwen4_qsa_rows(T, true);
        const auto axes      = view.rows.rope_positions.ne[2];
        const Tensor keys[1] = {
            q4_mtp_index_keys_.view({ops::kQwen4QsaIndexDim, view.width, view.batch})};
        const ops::Qwen4QsaIndexCache caches[1] = {qwen4_qsa_cache(0, true, axes)};
        ops::qwen4_qsa_commit(keys, caches, view.rows, *q4_mtp_committed_, s);
        if (q4_mtp_piece_ != nullptr) {
            qwen4_store_piece(*q4_mtp_piece_, view.rows.table_rows, axes, true);
        } else if (q4_mtp_slots_ != nullptr) {
            qwen4_state_store(q4_state(), static_cast<const std::int32_t*>(q4_mtp_slots_->data),
                              view.rows.table_rows, view.batch, axes, s, true);
        }
    }
    q4_mtp_index_keys_ = Tensor{};
    {
        auto scope = work_.scope();
        ops::Qwen4HcEntryInputs entry{ops::Qwen4HcEntry::Combine, res[0], block, inject[0]};
        ops::Qwen4HcMixOutputs out{res[1], mixed, inject[1]};
        ops::qwen4_hc_mix(entry, m.block.hc_ffn.weights, eps, m.block.hc_ffn.policy, out, work_, s);
    }
    {
        auto scope = work_.scope();
        ffn(mixed, m.base.ffn, block, {}, work_, ctx_.execution_view(), false, true);
    }
    Tensor carried = mtp_hidden.view({hc, T});
    ops::qwen4_hc_combine_bf16(res[1], block, inject[1], carried, s);
}

// After a verify round's acceptance: the PLE convolution and token history along each
// sequence's accepted branch (into its destination slot) and every QSA layer's tail.
void TextContext::qwen4_commit_round(const Tensor& ids, const Tensor& cache_positions,
                                     const Tensor& rope_positions, const Tensor& valid_columns,
                                     const Tensor& kv_table_rows, const Tensor& source_slots,
                                     const Tensor& destination_slots, const Tensor& accepted) {
    // The whole slot (convolution and aux row) moves; the working tails and token history are the
    // round's (loaded from the source by the verify call). A copy stays for qwen4_recommit_round.
    qwen4_ple_move_slots(q4_state(), static_cast<const std::int32_t*>(source_slots.data),
                         static_cast<const std::int32_t*>(destination_slots.data), ids.ne[1],
                         ctx_.stream, /*keep=*/true);
    qwen4_advance_round(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                        destination_slots, accepted);
}

void TextContext::qwen4_recommit_round(const Tensor& ids, const Tensor& cache_positions,
                                       const Tensor& rope_positions, const Tensor& valid_columns,
                                       const Tensor& kv_table_rows, const Tensor* mtp_kv_table_rows,
                                       const Tensor& destination_slots, const Tensor& last) {
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    cudaStream_t s           = ctx_.stream;
    auto& state              = q4_state();
    const auto* destination  = static_cast<const std::int32_t*>(destination_slots.data);
    qwen4_return_slots(state, destination, kv_table_rows, batch, s);
    qwen4_advance_round(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                        destination_slots, last);
    if (mtp_kv_table_rows == nullptr || qwen4_indexer(true) == nullptr) { return; }
    qwen4_state_load(state, destination, *mtp_kv_table_rows, batch, s, true);
    ScopedPositions cache_binding(active_cache_positions_, cache_positions);
    ScopedPositions rope_binding(active_rope_positions_, rope_positions);
    ScopedValue<const Tensor*> kv_binding(active_backend_kv_table_rows_, mtp_kv_table_rows);
    ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
    ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
    ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
    const std::int32_t columns              = width * batch;
    const auto view                         = qwen4_qsa_rows(columns, true);
    const auto axes                         = view.rows.rope_positions.ne[2];
    const Tensor keys[1]                    = {state.round_mtp_index_keys.slice(1, 0, columns)
                                                   .view({ops::kQwen4QsaIndexDim, width, batch})};
    const ops::Qwen4QsaIndexCache caches[1] = {qwen4_qsa_cache(0, true, axes)};
    ops::qwen4_qsa_commit(keys, caches, view.rows, last, s, ops::Qwen4QsaCount::Drafts);
    qwen4_state_store(state, destination, *mtp_kv_table_rows, batch, axes, s, true);
}

void TextContext::qwen4_advance_round(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows, const Tensor& destination_slots,
                                      const Tensor& last) {
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    cudaStream_t s           = ctx_.stream;
    auto& state              = q4_state();
    const auto columns       = width * batch;
    const auto* destination  = static_cast<const std::int32_t*>(destination_slots.data);
    if (parameters_.qwen4->ple_layer >= 0) {
        ops::Qwen4PleConvState conv;
        conv.data = static_cast<float*>(state.conv_history.data);
        conv.slot_stride =
            static_cast<std::int64_t>(state.conv_history.ne[0]) * state.conv_history.ne[1];
        conv.slots = destination;
        ops::qwen4_ple_commit(conv, state.round_ple_inputs.slice(1, 0, columns), nullptr,
                              static_cast<const std::int32_t*>(last.data), width, batch,
                              static_cast<const std::int32_t*>(ids.data),
                              static_cast<std::int32_t*>(state.token_history.data),
                              parameters_.qwen4->ple_hash.ngram - 1, s);
    }
    if (qwen4_qsa_available()) {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
        q4_index_keys_ =
            qwen4_round_index_keys(q4_state(), columns, dimension(config_.full_attention_layers));
        qwen4_qsa_commit(columns, last.view({batch}), ops::Qwen4QsaCount::Drafts);
        q4_index_keys_ = Tensor{};
    }
    qwen4_state_store(q4_state(), destination, kv_table_rows, batch,
                      static_cast<std::int32_t>(rope_positions.numel() / columns), s);
}

void TextContext::qwen4_ple(const Qwen4PleCall& call, Tensor& residual) {
    const auto& q       = *parameters_.qwen4;
    const auto& pp      = *q.layers[static_cast<std::size_t>(q.ple_layer)].ple;
    cudaStream_t s      = ctx_.stream;
    const int T         = residual.ne[1];
    auto scope          = work_.scope();
    const auto gathered = static_cast<std::int32_t>(config_.qwen4->ple->gathered_width());
    Tensor emb          = work_.alloc(DType::BF16, {gathered, T});
    if (Qwen4EngramStage* stage = q4_state_ != nullptr ? q4_state_->engram : nullptr) {
        // The rows the host staged for this call's columns, copied in and decoded in order: a
        // prefill chunk's (the context form) from its prefill table, a round's from table 0.
        const int table = call.tokens.context != nullptr ? stage->prefill_table() : 0;
        stage->copy(T, s, table);
        ops::qwen4_ple_gather_staged(stage->table(), stage->heads(), q.ple_table_scale, emb, s);
    } else {
        ops::qwen4_ple_embed(q.ple_hash, call.tokens, T, *q.ple_table, q.ple_table_scale, emb, s,
                             q.ple_resident);
    }
    dump(emb, T, "ple_emb", s);
    const auto hc = dimension(config_.qwen4->hc.residual_width(config_.hidden_size));
    const auto h  = dimension(config_.hidden_size);
    Tensor key;
    Tensor value;
    if (pp.key_value) {
        Tensor kv = work_.alloc(DType::BF16, {hc + h, T});
        {
            auto call_scope = work_.scope();
            ops::linear(emb, pp.key_value->weight, kv, pp.key_value->policy, work_, s);
        }
        dump(kv, T, "ple_kv", s);
        key   = kv.slice(0, 0, hc);
        value = kv.slice(0, hc, h);
    } else {
        key             = work_.alloc(DType::BF16, {hc, T});
        value           = work_.alloc(DType::BF16, {h, T});
        auto call_scope = work_.scope();
        ops::linear(emb, pp.key.weight, key, pp.key.policy, work_, s);
        ops::linear(emb, pp.value.weight, value, pp.value.policy, work_, s);
    }
    const auto ws_bytes = ops::qwen4_ple_post_workspace_bytes(T, h);
    Tensor ws           = work_.alloc(DType::FP32, {static_cast<std::int32_t>((ws_bytes + 3) / 4)});
    Tensor res          = residual.view({h, dimension(config_.qwen4->hc.count), T});
    dump(residual, T, "ple_in", s);
    if (q4_pieces_.size() >= 4 && q4_pieces_.size() <= 8 && (h == 2048 || h == 2560) &&
        !call.round.parents && !call.round.normalized) {
        ops::Qwen4PlePrompt prompts[8]{};
        int at            = 0;
        std::size_t count = 0;
        for (const auto& piece : q4_pieces_) {
            const int width = piece.end - piece.begin;
            if (!piece.first || piece.begin != at || width < 1 || width > 127) break;
            auto* const history = piece.plane + call.state.slot_stride * piece.slot;
            bool shared         = false;
            for (std::size_t j = 0; j < count; ++j) shared |= (prompts[j].history == history);
            if (shared) break;
            prompts[count++] = {history, width};
            at               = piece.end;
        }
        // A split prompt consumes the preceding piece's state.
        // Only independent histories can share this grid.
        if (count == q4_pieces_.size() && at == T) {
            ops::qwen4_ple_post(key, value, res, res, pp.post, call.state, call.round, T, 1, ws, s,
                                {prompts, count});
            dump(residual, T, "ple_res", s);
            return;
        }
    }
    if (q4_pieces_.empty()) {
        ops::qwen4_ple_post(key, value, res, res, pp.post, call.state, call.round,
                            call.rows_per_sequence, call.sequences, ws, s);
    }
    // A captured prompt needs each intermediate history intact. Unlike
    // independent rows, pieces in that prompt form a single convolution.
    if (h == 2048 && q4_pieces_.size() >= 2 && q4_pieces_.size() <= 24 && !call.round.parents &&
        !call.round.normalized && !call.state.slots &&
        std::any_of(q4_pieces_.begin(), q4_pieces_.end(),
                    [](const Qwen4Piece& piece) { return !piece.first; })) {
        ops::Qwen4PleCuts cuts{};
        int at = 0;
        for (const auto& piece : q4_pieces_) {
            const int n = piece.end - piece.begin;
            if (piece.begin != at || n < 1 || n > 127 || !piece.plane || piece.slot < 0) break;
            if (piece.first) {
                if (cuts.count == 8) break;
                cuts.rows[cuts.count++].begin = at;
            }
            if (!cuts.count) break;
            auto& row = cuts.rows[cuts.count - 1];
            if (row.count == 3) break;
            auto* history = piece.plane + call.state.slot_stride * piece.slot;
            bool shared   = false;
            for (int b = 0; b < cuts.count; b++) {
                for (int p = 0; p < cuts.rows[b].count; p++)
                    shared |= cuts.rows[b].history[p] == history;
            }
            if (shared) break;
            row.history[row.count] = history;
            row.end[row.count++]   = piece.end - row.begin;
            at                     = piece.end;
        }
        if (at == T) {
            auto state = call.state;
            state.cuts = &cuts;
            ops::qwen4_ple_post(key, value, res, res, pp.post, state, call.round, T, 1, ws, s);
            dump(residual, T, "ple_res", s);
            return;
        }
    }
    // By piece: each behind its sequence's convolution history, or what the piece before it left.
    for (std::size_t i = 0; i < q4_pieces_.size(); ++i) {
        const Qwen4Piece& piece = q4_pieces_[i];
        auto state              = call.state;
        state.data              = piece.plane + call.state.slot_stride * piece.slot;
        if (!piece.first) {
            const Qwen4Piece& before = q4_pieces_[i - 1];
            const auto& history      = q4_state().conv_history;
            CUDA_CHECK(
                cudaMemcpyAsync(state.data, before.plane + call.state.slot_stride * before.slot,
                                static_cast<std::size_t>(history.ne[0]) *
                                    static_cast<std::size_t>(q4_state().conv_rows) * sizeof(float),
                                cudaMemcpyDeviceToDevice, s));
        }
        const std::int32_t count = piece.end - piece.begin;
        Tensor of_piece          = res.slice(2, piece.begin, count);
        ops::qwen4_ple_post(key.slice(1, piece.begin, count), value.slice(1, piece.begin, count),
                            of_piece, of_piece, pp.post, state, call.round, count, 1, ws, s);
    }
    dump(residual, T, "ple_res", s);
}

Qwen4PleCall TextContext::qwen4_chain_call(const Tensor& ids, std::int32_t width,
                                           std::int32_t batch, const Tensor& slots,
                                           bool keep_round) {
    const auto& state = q4_state();
    if (state.conv_history.data == nullptr) {
        throw std::logic_error("Qwen4 PLE state is not bound to this program");
    }
    Qwen4PleCall call;
    call.tokens.tokens            = static_cast<const std::int32_t*>(ids.data);
    call.tokens.history           = static_cast<const std::int32_t*>(state.token_history.data);
    call.tokens.slots             = static_cast<const std::int32_t*>(slots.data);
    call.tokens.rows_per_sequence = width;
    call.tokens.sequences         = batch;
    call.state.data               = static_cast<float*>(state.conv_history.data);
    call.state.slot_stride =
        static_cast<std::int64_t>(state.conv_history.ne[0]) * state.conv_history.ne[1];
    call.state.slots       = static_cast<const std::int32_t*>(slots.data);
    call.rows_per_sequence = width;
    call.sequences         = batch;
    if (keep_round) {
        // A verify round: the state is read, its rows' convolution inputs kept for the commit.
        call.round.normalized = static_cast<float*>(state.round_ple_inputs.data);
    }
    return call;
}

// Qwen4's layer loop (llama.cpp qwen4exp.cpp graph): the FP32 [S*H, T] hyper-connection residual
// from the embedding; per layer the PLE (its one layer), the attention / GDN mixer and the MoE,
// each between a mix and a combine (the combine fused into the next mix); the head mixer last.
template <class Tap>
void TextContext::qwen4_forward(const Tensor& embedding, Phase ph, Tap& tap,
                                const Qwen4PleCall& ple, Tensor& hidden, Tensor* carried,
                                const Tensor* qsa_committed, bool reads_head) {
    const auto& q      = *parameters_.qwen4;
    const auto& cfg    = *config_.qwen4;
    cudaStream_t s     = ctx_.stream;
    const int T        = embedding.ne[1];
    const auto h       = dimension(config_.hidden_size);
    const auto streams = dimension(cfg.hc.count);
    const auto hc      = dimension(cfg.hc.residual_width(config_.hidden_size));
    const float eps    = config_.rms_norm_eps;
    const bool prefill = ph == Phase::Prefill;
    const ops::ScopedPrefillRoutes route_profile(prefill);

    Tensor res[2]    = {work_.alloc(DType::FP32, {hc, T}), work_.alloc(DType::FP32, {hc, T})};
    Tensor inject[2] = {work_.alloc(DType::FP32, {streams, T}),
                        work_.alloc(DType::FP32, {streams, T})};
    Tensor mixed     = work_.alloc(DType::BF16, {h, T});
    Tensor block     = work_.alloc(DType::BF16, {h, T});
    // The raw indexer keys until the commit: this call's, or a verify round's kept past it.
    q4_index_keys_ =
        qsa_committed != nullptr
            ? work_.alloc(DType::BF16,
                          {ops::kQwen4QsaIndexDim, T, dimension(config_.full_attention_layers)})
            : qwen4_round_index_keys(q4_state(), T, dimension(config_.full_attention_layers));
    int cur = 0;
    int inj = 0;
    ops::Qwen4HcEntryInputs entry{ops::Qwen4HcEntry::Init, Tensor{}, embedding, Tensor{}};

    // A prompt's residual is in FP16 from the first combine behind the PLE, which adds into FP32.
    const auto halves = [](const Qwen4HcMixParameters& m) {
        return ops::qwen4_hc_half_residual(m.weights, m.policy);
    };
    const bool half = prefill && halves(q.head) &&
                      std::all_of(q.layers.begin(), q.layers.end(), [&](const auto& l) {
                          return halves(l.hc_attention) && halves(l.hc_ffn);
                      });
    bool past_ple = q.ple_layer < 0;

    const auto mix = [&](const Qwen4HcMixParameters& m, bool head, Tensor& out_mixed) {
        auto scope     = work_.scope();
        const int next = entry.kind == ops::Qwen4HcEntry::Plain ? cur : 1 - cur;
        if (half && past_ple && entry.kind == ops::Qwen4HcEntry::Combine) {
            res[next] = Tensor(res[next].data, DType::FP16, {hc, T});
        }
        ops::Qwen4HcMixOutputs out{res[next], out_mixed, head ? Tensor{} : inject[1 - inj]};
        ops::qwen4_hc_mix(entry, m.weights, eps, m.policy, out, work_, s);
        cur = next;
        if (!head) { inj = 1 - inj; }
    };

    const auto restore_q4 = [this] {
        q4_input_  = nullptr;
        q4_output_ = nullptr;
    };
    for (std::size_t layer = 0; layer < parameters_.text.layers.size(); ++layer) {
        const auto& block_p = parameters_.text.layers[layer];
        const auto& block_q = q.layers[layer];
        const bool full     = config_.layer_types[layer] == MixerKind::FullAttention;
        const auto compact  = dimension(config_.compact_layer_indices[layer]);
        t_dump_layer        = static_cast<int>(layer);
        nvtx::ScopedRange layer_range(
            full ? (prefill ? nvtx::Name::PrefillLayerFull : nvtx::Name::VerifyLayerFull)
                 : (prefill ? nvtx::Name::PrefillLayerGdn : nvtx::Name::VerifyLayerGdn),
            full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
        try {
            if (static_cast<std::int32_t>(layer) == q.ple_layer) {
                // The PLE adds into the residual the previous combine left: materialize it.
                if (entry.kind == ops::Qwen4HcEntry::Combine) {
                    ops::qwen4_hc_combine(res[cur], entry.block_out, entry.inject, res[cur], s);
                } else if (entry.kind != ops::Qwen4HcEntry::Plain) {
                    throw std::logic_error("Qwen4 PLE on the first layer is not supported");
                }
                qwen4_ple(ple, res[cur]);
                entry    = {ops::Qwen4HcEntry::Plain, res[cur], Tensor{}, Tensor{}};
                past_ple = true;
            } else if (entry.kind != ops::Qwen4HcEntry::Init) {
                entry.residual = res[cur];
            }
            {
                nvtx::ScopedRange mixer_range(
                    full ? (prefill ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention)
                         : (prefill ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn),
                    full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
                mix(block_q.hc_attention, false, mixed);
                dump(mixed, T, "hc_attn_mixed", s);
                if constexpr (Tap::enabled) {
                    // The drafter was trained on the row the next layer reads.
                    if (layer > 0) { tap.capture_layer(static_cast<int>(layer) - 1, mixed, s); }
                }
                auto scope = work_.scope();
                q4_input_  = &mixed;
                q4_output_ = &block;
                // The mixers read T from x and leave it alone when q4_output_ is set.
                if (full) {
                    attn_mix(block_p, mixed, compact, ph);
                } else {
                    gdn_mix(block_p, mixed, compact, ph);
                }
                restore_q4();
            }
            entry = {ops::Qwen4HcEntry::Combine, res[cur], block, inject[inj]};
            {
                nvtx::ScopedRange range(prefill ? nvtx::Name::PrefillPostMixer
                                                : nvtx::Name::VerifyPostMixer,
                                        nvtx::Category::PostMixer, layer);
                mix(block_q.hc_ffn, false, mixed);
                dump(mixed, T, "hc_ffn_mixed", s);
                auto scope = work_.scope();
                ffn(mixed, block_p.ffn, block, next_projection_hints(static_cast<int>(layer)),
                    work_, ctx_.execution_view(), false, true);
                dump(block, T, "ffn_out", s);
            }
            entry = {ops::Qwen4HcEntry::Combine, res[cur], block, inject[inj]};
        } catch (const std::exception&) {
            restore_q4();
            rethrow_with_context("text/layers/" + std::to_string(layer) +
                                 (prefill ? " prefill" : " verify") +
                                 " columns=" + std::to_string(T));
        }
    }
    t_dump_layer = 99;
    const bool carry_only = !Tap::enabled && prefill && !reads_head && half && h == 2048 &&
                            entry.kind == ops::Qwen4HcEntry::Combine &&
                            entry.residual.dtype == DType::FP16 && carried;
    if (carry_only) {
        ops::qwen4_hc_finish_carry(entry, *carried, s);
    } else {
        mix(q.head, true, hidden);
    }
    if constexpr (Tap::enabled) {
        tap.capture_layer(static_cast<int>(parameters_.text.layers.size()) - 1, hidden, s);
    }
    if (carried != nullptr && !carry_only) { qwen4_residual_to_bf16(res[cur], *carried, s); }
    if (qsa_committed != nullptr && qwen4_qsa_available() && q4_pieces_.empty()) {
        qwen4_qsa_commit(T, *qsa_committed, ops::Qwen4QsaCount::Rows);
    }
    const auto publish_tails = [&] {
        if (!prefill || q4_pieces_.size() < 2 || !qwen4_qsa_available() ||
            !active_cache_positions_ || !active_rope_positions_)
            return false;
        auto& state         = q4_state();
        const auto channels = std::int64_t(state.conv_history.ne[0]);
        Qwen4TailPrompt prompts[8]{};
        int count = 0, stop = 0, at = 0;
        for (const auto& piece : q4_pieces_) {
            if (piece.begin != at || piece.slot < 0 || !piece.plane || !piece.table_row.data ||
                piece.table_row.dtype != DType::I32)
                return false;
            if (piece.first) {
                if (count >= 8) return false;
                for (int i = 0; i < count; i++)
                    if (prompts[i].home == piece.home) return false;
                auto& row = prompts[count++];
                row.row   = static_cast<const std::int32_t*>(piece.table_row.data);
                row.home  = piece.home;
                row.begin = piece.begin;
                stop      = 0;
            }
            if (count == 0 || stop >= 3) return false;
            auto& row = prompts[count - 1];
            if (row.row != piece.table_row.data || row.home != piece.home) return false;
            auto* aux =
                piece.plane +
                (std::int64_t(piece.slot) * state.conv_history.ne[1] + state.conv_rows) * channels;
            row.cuts[stop++] = {aux, piece.end, {piece.tokens[0], piece.tokens[1]}};
            at               = piece.end;
        }
        return qwen4_publish_prompt_tails(state, q4_index_keys_, *active_cache_positions_,
                                          *active_rope_positions_,
                                          {prompts, static_cast<std::size_t>(count)}, s);
    };
    if (publish_tails()) {
        q4_index_keys_ = Tensor{};
        return;
    }
    auto* history = static_cast<std::int32_t*>(q4_state().token_history.data);
    for (const Qwen4Piece& piece : q4_pieces_) {
        if (qwen4_qsa_available()) {
            AttendedRow row;
            row.begin     = piece.begin;
            row.count     = piece.end - piece.begin;
            row.table_row = piece.table_row;
            qwen4_qsa_commit(qwen4_qsa_rows(row), piece.begin, piece.count_id,
                             ops::Qwen4QsaCount::Rows);
        }
        CUDA_CHECK(cudaMemcpyAsync(history + 2 * piece.home, piece.tokens, sizeof(piece.tokens),
                                   cudaMemcpyHostToDevice, s));
        qwen4_store_piece(piece, piece.table_row, 1, false);
    }
    q4_index_keys_ = Tensor{};
}

template <class Tap>
PrefillChunkResult
TextContext::prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                          const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end) {
    runtime::ExecutionTimingRecorder timing;
    if (ids.empty()) { throw std::invalid_argument("TextContext::prefill requires tokens"); }
    if (ids.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill token count exceeds int32");
    }
    cudaStream_t s           = ctx_.stream;
    const int T              = static_cast<int>(ids.size());
    const int chunk          = static_cast<int>(prefill_chunk_);
    const std::uint32_t base = text_kv_base_;

    if (text_prefill != nullptr) {
        if (multimodal != nullptr || base != text_prefill->begin ||
            text_prefill->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("text prefill chunk does not match its full prompt");
        }
    }
    if (multimodal != nullptr) {
        if (base != multimodal->begin ||
            multimodal->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("multimodal prefill suffix does not match its cache base");
        }
        if (multimodal->positions.size() != 3 * multimodal->token_ids.size()) {
            throw std::invalid_argument("multimodal positions must have shape [3,T]");
        }
        if (multimodal->vision == nullptr) {
            throw std::invalid_argument("multimodal prefill requires a Vision session");
        }
        rope_delta_ = multimodal->rope_delta;
    } else if (text_kv_base_ == 0) {
        rope_delta_ = 0;
    }
    ops::set_i32_scalar(io_.rope_delta, rope_delta_, s);

    // Prefix-append prefill continues an existing cache: positions are absolute (start at the
    // resident length) and KV/GDN state is not reset. For a reset prefill base == 0.
    if (static_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(T) >
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill absolute position exceeds int32");
    }
    const int base_i = static_cast<int>(base);

    const std::int64_t base64    = static_cast<std::int64_t>(base);
    const std::int64_t split_abs = prefill_split_frontier_;
    const bool has_split = split_abs > base64 && split_abs <= base64 + static_cast<std::int64_t>(T);
    const int split_rel  = has_split ? static_cast<int>(split_abs - base64) : -1;
    const bool prepare_mtp_prompt = mtp_enabled() && io_.mtp.has_value();
    if (prepare_mtp_prompt &&
        mtp_proposal_extent_ > static_cast<std::uint32_t>(io_.mtp->draft_tokens.ne[0])) {
        throw std::logic_error("MTP proposal extent exceeds the configured draft window");
    }
    const auto cuts = prefill_cuts();
    int t0          = 0;
    // Qwen4: host values the chunk's copies read (kept until the closing synchronize).
    std::vector<std::int32_t> ple_context_host;
    std::int32_t ple_token_tail[2]  = {-1, -1};
    std::int32_t ple_committed_host = 0;
    for (; t0 < T;) {
        int len = std::min(chunk, T - t0);
        // The next boundary inside this call: the split frontier or a debug cut. The call ends on
        // it, and a call that would end short of it leaves at least kPrefillMinTokens for the
        // next one (see prefill_call_tokens).
        long long boundary = split_rel > t0 ? split_rel : -1;
        for (const long long cut : *cuts) {
            const long long rel = cut - base64;
            if (rel > t0) {
                if (boundary < 0 || rel < boundary) { boundary = rel; }
                break;
            }
        }
        if (boundary > 0 && boundary <= t0 + len) {
            len = static_cast<int>(boundary - t0);
        } else if (boundary > t0 + len) {
            const auto cursor = static_cast<std::uint32_t>(base64 + t0);
            len               = static_cast<int>(
                prefill_call_tokens(static_cast<std::uint32_t>(len), cursor,
                                    static_cast<std::uint32_t>(base64 + boundary)));
        }
        work_.reset();

        VisionChunk vision_chunk;
        const std::uint32_t prompt_t0 = base + static_cast<std::uint32_t>(t0);
        if (multimodal != nullptr) {
            if (multimodal->vision == nullptr) {
                throw std::logic_error("multimodal prefill has no Vision session");
            }
            vision_chunk =
                multimodal->vision->prepare_chunk(prompt_t0, static_cast<std::uint32_t>(len));
            len = vision_chunk.length;
        }
        const bool is_last = finalize_at_end && (t0 + len == T);
        cut_prefill_parts(prompt_t0, len);
        nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                      static_cast<std::uint64_t>(len));
        bool resident_ple = false;
        int previous = -1, older = -1;
        if (config_.qwen4) {
            // The n-gram contexts of the chunk's columns from the prompt's tokens (the tokens
            // before the cache base come from the full prompt). --host-table disk starts reading
            // their engram rows now, on the stage's thread, while the chunk before still computes:
            // before any copy of this chunk's inputs, which may wait for the stream.
            const std::span<const int> all = multimodal != nullptr     ? multimodal->token_ids
                                             : text_prefill != nullptr ? text_prefill->token_ids
                                                                       : ids;
            const long long origin =
                multimodal != nullptr || text_prefill != nullptr ? base_i + t0 : t0;
            const int ngram = parameters_.qwen4->ple_hash.ngram;
            // The host stage reads the whole table, and a cut reads its boundary words.
            // A plain chunk only needs its two predecessors and the already uploaded IDs.
            resident_ple = (ngram == 2 || ngram == 3) && q4_state_ && !q4_state_->engram &&
                           all.data() + origin == ids.data() + t0 &&
                           std::none_of(prefill_parts_.begin(), prefill_parts_.end(),
                                        [](const PrefillPart& p) { return p.state >= 0; });
            if (resident_ple) {
                previous          = origin ? all[origin - 1] : -1;
                older             = origin > 1 ? all[origin - 2] : -1;
                ple_token_tail[0] = all[origin + len - 1];
                ple_token_tail[1] = len > 1 ? all[origin + len - 2] : previous;
            } else {
                ple_context_host.assign(static_cast<std::size_t>(ngram) * len, -1);
                for (int j = 0; j < len; ++j) {
                    for (int back = 0; back < ngram; ++back) {
                        const long long at = origin + j - back;
                        if (at >= 0 && at < static_cast<long long>(all.size())) {
                            ple_context_host[static_cast<std::size_t>(ngram) * j + back] =
                                all[static_cast<std::size_t>(at)];
                        }
                    }
                }
            }
            if (Qwen4EngramStage* stage = q4_state_ != nullptr ? q4_state_->engram : nullptr) {
                stage->stage_prefill(ple_context_host, len);
                // The next chunk's rows into the RAM cache while this one computes (the next
                // call starts after this one's closing synchronize): the prompt's next `chunk`
                // positions, whatever length the next call cuts.
                const long long next = origin + len;
                const long long end =
                    std::min<long long>(next + chunk, static_cast<long long>(all.size()));
                if (next < end) {
                    std::vector<std::int32_t> ahead(static_cast<std::size_t>(ngram * (end - next)),
                                                    -1);
                    for (long long j = 0; j < end - next; ++j) {
                        for (int back = 0; back < ngram; ++back) {
                            const long long at = next + j - back;
                            if (at >= 0) {
                                ahead[static_cast<std::size_t>(ngram * j + back)] =
                                    all[static_cast<std::size_t>(at)];
                            }
                        }
                    }
                    stage->prefetch(ahead, static_cast<std::int32_t>(end - next));
                }
            }
        }

        {
            std::vector<std::int32_t> local_scatter_indices;
            std::int32_t visual_begin = 0;
            if (vision_chunk.control != nullptr) {
                const auto scatter =
                    std::span<const std::int32_t>(vision_chunk.control->scatter_indices);
                const auto begin = std::lower_bound(scatter.begin(), scatter.end(), prompt_t0);
                const auto end   = std::lower_bound(begin, scatter.end(), prompt_t0 + len);
                const auto count = static_cast<std::int32_t>(end - begin);
                visual_begin     = static_cast<std::int32_t>(begin - scatter.begin());
                local_scatter_indices.resize(static_cast<std::size_t>(count));
                for (std::int32_t i = 0; i < count; ++i) {
                    local_scatter_indices[static_cast<std::size_t>(i)] =
                        begin[i] - static_cast<std::int32_t>(prompt_t0);
                }
            }

            const std::int32_t rope_axes = multimodal != nullptr ? 3 : (rope_delta_ != 0 ? 1 : 0);
            const auto roots             = workspace::text_prefill_roots(
                work_, config_, len, rope_axes,
                static_cast<std::int32_t>(local_scatter_indices.size()));
            Tensor ids_device = roots.ids;
            copy_from_host(ids.data() + t0, ids_device, s);

            Tensor positions = roots.positions;
            ops::fill_i32_positions(positions, base_i + t0, s);

            Tensor rope_positions = positions;
            std::vector<std::int32_t> rope_positions_host;
            if (multimodal != nullptr) {
                rope_positions = roots.rope_positions;
                rope_positions_host.resize(static_cast<std::size_t>(3) * len);
                const std::size_t prompt_tokens = multimodal->token_ids.size();
                for (int axis = 0; axis < 3; ++axis) {
                    const auto* src = multimodal->positions.data() +
                                      static_cast<std::size_t>(axis) * prompt_tokens + prompt_t0;
                    std::copy_n(src, len,
                                rope_positions_host.data() + static_cast<std::size_t>(axis) * len);
                }
                copy_from_host(rope_positions_host.data(), rope_positions, s);
            } else if (rope_delta_ != 0) {
                rope_positions = roots.rope_positions;
                ops::offset_i32_positions(positions, io_.rope_delta, rope_positions, s);
            }
            ScopedPositions scoped_cache(active_cache_positions_, positions);
            ScopedPositions scoped_rope(active_rope_positions_, rope_positions);
            const auto visible = static_cast<std::uint32_t>(base_i + t0 + len);
            const ops::CausalAttentionExecutionEnvelope chunk_envelope{visible, visible};
            ScopedEnvelope scoped_envelope(active_causal_attention_envelope_, chunk_envelope);

            Tensor x = roots.residual;
            ops::embedding(ids_device, *embed_, x, s);
            if (!local_scatter_indices.empty()) {
                Tensor indices_device = roots.scatter_indices;
                copy_from_host(local_scatter_indices.data(), indices_device, s);
                Tensor embeddings = vision_chunk.embeddings.slice(
                    1, visual_begin, static_cast<std::int32_t>(local_scatter_indices.size()));
                ops::scatter(embeddings, indices_device, x, s);
            }
            if constexpr (Tap::enabled) { tap.begin(x); }
            t_dump_p0 = static_cast<long long>(base_i) + t0;
            Tensor xf = prefill_hidden_.data != nullptr
                            ? matrix_window(prefill_hidden_, len)
                            : work_.alloc(DType::BF16, {carried_hidden(), len});
            // Qwen4: xf carries the final residual (BF16 [S*H, len], the MTP head's h); the head
            // mixer's output, which the head reads, is xh.
            Tensor xh = config_.qwen4
                            ? work_.alloc(DType::BF16, {dimension(config_.hidden_size), len})
                            : xf;
            if (config_.qwen4) {
                const int ngram = parameters_.qwen4->ple_hash.ngram;
                Tensor context  = work_.alloc(DType::I32, {ngram * len});
                if (!resident_ple) { copy_from_host(ple_context_host.data(), context, s); }
                auto& q4state = q4_state();
                if (q4state.conv_history.data == nullptr) {
                    throw std::logic_error("Qwen4 PLE state is not bound to this program");
                }
                const std::int64_t stride = static_cast<std::int64_t>(q4state.conv_history.ne[0]) *
                                            q4state.conv_history.ne[1];
                auto* conv = static_cast<float*>(q4state.conv_history.data);
                auto* hist = static_cast<std::int32_t*>(q4state.token_history.data);
                if (linear_state_source_slot_ != linear_state_destination_slot_) {
                    CUDA_CHECK(cudaMemcpyAsync(conv + stride * linear_state_destination_slot_,
                                               conv + stride * linear_state_source_slot_,
                                               static_cast<std::size_t>(stride) * sizeof(float),
                                               cudaMemcpyDeviceToDevice, s));
                }
                // The sequence's token history and QSA tails from its slot (a restored or
                // continued state brings its own), back after the chunk's commit.
                Tensor state_slot = work_.alloc(DType::I32, {1});
                Tensor committed;
                if (resident_ple) {
                    committed = work_.alloc(DType::I32, {1});
                    launch_ple_inputs(
                        static_cast<const int*>(ids_device.data), len, ngram, previous, older,
                        linear_state_destination_slot_, static_cast<int*>(context.data),
                        static_cast<int*>(state_slot.data), static_cast<int*>(committed.data), s);
                } else {
                    ops::set_i32_scalar(state_slot, linear_state_destination_slot_, s);
                }
                const auto state_rows = qwen4_qsa_rows(len);
                const auto* slot_ptr  = static_cast<const std::int32_t*>(state_slot.data);
                qwen4_state_load(q4_state(), slot_ptr, state_rows.rows.table_rows, 1, s);
                q4_pieces_.clear();
                if (std::any_of(prefill_parts_.begin(), prefill_parts_.end(),
                                [](const PrefillPart& part) { return part.state >= 0; })) {
                    cut_qwen4_pieces(ple_context_host);
                }
                q4_mtp_pieces_ = q4_pieces_;
                Qwen4PleCall call;
                call.tokens.context    = static_cast<const std::int32_t*>(context.data);
                call.state.data        = conv + stride * linear_state_destination_slot_;
                call.state.slot_stride = stride;
                call.rows_per_sequence = len;
                call.sequences         = 1;
                if (!resident_ple) {
                    ple_committed_host = len;
                    committed          = work_.alloc(DType::I32, {1});
                    copy_from_host(&ple_committed_host, committed, s);
                }
                qwen4_forward(x, Phase::Prefill, tap, call, xh, &xf, &committed, is_last);
                if (!resident_ple) {
                    const std::size_t last = static_cast<std::size_t>(ngram) * (len - 1);
                    ple_token_tail[0]      = ple_context_host[last];
                    ple_token_tail[1]      = ngram > 1 ? ple_context_host[last + 1] : -1;
                }
                if (q4_pieces_.empty()) {
                    const Qwen4TokenTail tail{ple_token_tail[0], ple_token_tail[1]};
                    qwen4_state_store(q4_state(), slot_ptr, state_rows.rows.table_rows, 1,
                                      state_rows.rows.rope_positions.ne[2], s, false,
                                      {.prompt = &tail});
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(hist + 2 * linear_state_destination_slot_,
                                               ple_token_tail, sizeof(ple_token_tail),
                                               cudaMemcpyHostToDevice, s));
                }
            } else {
                run_layers(x, Phase::Prefill, tap);
            }
            if constexpr (requires { tap.capture_positions(positions, s); }) {
                tap.capture_positions(positions, s);
            }
            if (!config_.qwen4) {
                ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, true, xf, s);
            }
            t_dump_layer = 99;
            dump(xf, len, "xf", s);
            t_dump_p0 = -1;

            if (is_last) {
                Tensor last_xf = xh.slice(1, len - 1, 1);
                Tensor logits  = matrix_window(io_.logits, 1);
                project(last_xf, *lm_head_, logits, work_, s);
                ops::suppress_tokens(logits, parameters_.model.resources().suppressed_tokens, s);
                // Set io_.pos to the bonus token's absolute position (base + T) before picking so
                // the sampler RNG is keyed by it (prefill purpose keeps it distinct from the first
                // decode step, which reuses the same io_.pos).
                ops::set_i32_scalar(io_.pos, base_i + T, s);
                ops::set_i32_scalar(io_.rope_pos, base_i + T + rope_delta_, s);
                if (sampling_config_ != nullptr) {
                    ops::sample(logits, io_.token,
                                dimension(parameters_.model.resources().public_token_count),
                                sampling_config_, io_.pos, ops::kSamplePurposePrefill, work_, s);
                    ops::token_logprobs(
                        logits, io_.token,
                        dimension(parameters_.model.resources().public_token_count),
                        sampling_config_, io_.token_logprobs, s);
                } else {
                    ops::argmax(logits, io_.token,
                                dimension(parameters_.model.resources().public_token_count), s);
                }
            }

            if (prepare_mtp_prompt) {
                const std::uint32_t alignment_tokens =
                    multimodal != nullptr ? static_cast<std::uint32_t>(multimodal->token_ids.size())
                    : text_prefill != nullptr
                        ? static_cast<std::uint32_t>(text_prefill->token_ids.size())
                        : static_cast<std::uint32_t>(T);
                const std::uint32_t alignment_begin =
                    multimodal != nullptr || text_prefill != nullptr
                        ? prompt_t0
                        : static_cast<std::uint32_t>(t0);
                const qwen3_5::MtpAlignmentWindow mtp_window = qwen3_5::plan_mtp_alignment_window(
                    alignment_tokens, alignment_begin, static_cast<std::uint32_t>(len));
                const std::span<const int> alignment_ids =
                    multimodal != nullptr     ? multimodal->token_ids
                    : text_prefill != nullptr ? text_prefill->token_ids
                                              : ids;
                const int prompt_columns =
                    len - static_cast<int>(mtp_window.final_column_uses_generated_token);
                Tensor mtp_ids = work_.alloc(DType::I32, {len});
                if (prompt_columns != 0) {
                    Tensor prompt_mtp_ids = mtp_ids.slice(0, 0, prompt_columns);
                    copy_from_host(alignment_ids.data() + mtp_window.shifted_embedding_begin,
                                   prompt_mtp_ids, s);
                }
                if (mtp_window.final_column_uses_generated_token) {
                    Tensor generated_mtp_id = mtp_ids.slice(0, len - 1, 1);
                    CUDA_CHECK(cudaMemcpyAsync(generated_mtp_id.data, io_.token.data,
                                               sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
                }

                Tensor mtp_input_embeddings;
                const Tensor* mtp_input_embeddings_ptr = nullptr;
                if (multimodal != nullptr) {
                    mtp_input_embeddings =
                        work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
                    ops::embedding(mtp_ids, *embed_, mtp_input_embeddings, s);
                    if (vision_chunk.control != nullptr) {
                        const qwen3_5::MtpVisualOverlap overlap = qwen3_5::shifted_visual_overlap(
                            vision_chunk.control->scatter_indices, alignment_tokens, mtp_window);
                        if (!overlap.empty()) {
                            Tensor shifted_indices = workspace::visual_scatter_indices(
                                work_, static_cast<std::int32_t>(overlap.size()));
                            qwen3_5::detail::scatter_shifted_visual_embeddings(
                                mtp_input_embeddings, vision_chunk.embeddings, overlap,
                                shifted_indices, s);
                        }
                    }
                    mtp_input_embeddings_ptr = &mtp_input_embeddings;
                }
                if (is_last && mtp_proposal_extent_ != 0) {
                    Tensor logits = matrix_window(io_.logits, 1);
                    Tensor draft0 = io_.mtp->draft_tokens.slice(0, 0, 1);
                    mtp_prefill_chunk(mtp_ids, xf, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, true, &io_.mtp->ar_hidden,
                                      &logits, &draft0);

                    Tensor ar_position = io_.mtp->position.slice(0, 0, 1);
                    ops::set_i32_scalar(ar_position, base_i + T, s);
                    for (int i = 1; i < static_cast<int>(mtp_proposal_extent_); ++i) {
                        Tensor prev_token = io_.mtp->draft_tokens.slice(0, i - 1, 1);
                        Tensor next_token = io_.mtp->draft_tokens.slice(0, i, 1);
                        Tensor next_hidden    = work_.alloc(DType::BF16, {carried_hidden(), 1});
                        const auto ar_visible = static_cast<std::uint32_t>(base_i + T + i);
                        const ops::CausalAttentionExecutionEnvelope ar_envelope{ar_visible,
                                                                                ar_visible};
                        mtp_forward_ar_step(prev_token, io_.mtp->ar_hidden, ar_position,
                                            ar_envelope, next_hidden, logits, next_token);
                        CUDA_CHECK(cudaMemcpyAsync(io_.mtp->ar_hidden.data, next_hidden.data,
                                                   io_.mtp->ar_hidden.bytes(),
                                                   cudaMemcpyDeviceToDevice, s));
                        ops::increment_i32_scalar(ar_position, s);
                    }
                } else {
                    mtp_prefill_chunk(mtp_ids, xf, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, false, nullptr, nullptr,
                                      nullptr);
                }
            }

            if (split_rel > 0 && t0 + len == split_rel &&
                rewrite_checkpoint_hidden_output_ != nullptr) {
                require_tensor_shape(*rewrite_checkpoint_hidden_output_, DType::BF16,
                                     {carried_hidden(), 1}, "rewrite checkpoint hidden output");
                const Tensor checkpoint_hidden = xf.slice(1, len - 1, 1);
                CUDA_CHECK(cudaMemcpyAsync(rewrite_checkpoint_hidden_output_->data,
                                           checkpoint_hidden.data, checkpoint_hidden.bytes(),
                                           cudaMemcpyDeviceToDevice, s));
            }
        }

        if constexpr (requires { tap.consume_prefill_chunk(len, false); }) {
            work_.reset();
            tap.consume_prefill_chunk(len, split_rel > 0 && t0 + len == split_rel);
        }

        t0 += len;
        break;
    }

    prefill_split_frontier_ = -1;

    timing.begin_wait();
    ctx_.synchronize();
    timing.end_wait();
    work_.reset();
    // A chunk whose engram rows failed to read computed on stale rows: never return its result.
    if (q4_state_ != nullptr && q4_state_->engram != nullptr) { q4_state_->engram->check(); }
    return PrefillChunkResult{.processed_tokens = static_cast<std::uint32_t>(t0),
                              .finalized        = finalize_at_end && t0 == T,
                              .timing           = timing.finish()};
}

// Qwen4's pass of a joint call: each row's convolution history, tokens and tails come from its own
// slot and go back into it, as in a call for it alone.
template <class Tap>
void TextContext::qwen4_prefill_rows(std::span<const PrefillRow> rows, Tensor& x, Tap& tap,
                                     Tensor& hidden, Tensor& carried, const Tensor& table_rows,
                                     const Tensor& ids) {
    cudaStream_t s = ctx_.stream;
    auto& state    = q4_state();
    if (state.conv_history.data == nullptr || state.engram != nullptr) {
        throw std::logic_error("Qwen4's PLE state does not take a joint prefill call");
    }
    const int len   = x.ne[1];
    const int ngram  = parameters_.qwen4->ple_hash.ngram;
    const auto count = static_cast<std::int32_t>(rows.size());
    Tensor context   = work_.alloc(DType::I32, {ngram * len});
    Tensor slot_ids  = work_.alloc(DType::I32, {count});
    std::vector<std::int32_t> tokens;
    const bool resident = ngram == 3 && count >= 2 && count <= 8;
    if (resident) {
        Qwen4PromptBorders borders{};
        int column = 0;
        for (int i = 0; i < count; ++i) {
            const auto& row = rows[i];
            const int end   = column + static_cast<int>(row.tokens);
            borders.rows[i] = {column, end, row.begin ? row.token_ids[row.begin - 1] : -1,
                               row.begin > 1 ? row.token_ids[row.begin - 2] : -1,
                               row.state_destination_slot};
            column          = end;
        }
        qwen4_prompt_windows(borders, count, len, static_cast<const int*>(ids.data),
                             static_cast<int*>(context.data), static_cast<int*>(slot_ids.data), s);
    } else {
        std::vector<std::int32_t> slots;
        tokens.reserve(static_cast<std::size_t>(ngram) * len);
        for (const PrefillRow& row : rows) {
            for (std::uint32_t at = row.begin; at < row.begin + row.tokens; ++at) {
                for (int back = 0; back < ngram; ++back) {
                    tokens.push_back(at >= static_cast<std::uint32_t>(back)
                                         ? row.token_ids[at - static_cast<std::uint32_t>(back)]
                                         : -1);
                }
            }
            slots.push_back(row.state_destination_slot);
        }
        copy_from_host(tokens.data(), context, s);
        copy_from_host(slots.data(), slot_ids, s);
    }
    const auto stride =
        static_cast<std::int64_t>(state.conv_history.ne[0]) * state.conv_history.ne[1];
    auto* conv = static_cast<float*>(state.conv_history.data);
    Qwen4Sources sources{};
    int changes      = 0;
    bool independent = count >= 2 && count <= 8 && stride == 81920;
    for (int i = 0; independent && i < count; ++i) {
        const auto& row = rows[i];
        const int dest  = row.state_destination_slot;
        const int src   = row.state_source_slot;
        sources.from[i] = src;
        if (src != dest) ++changes;
        for (int j = 0; j < i; ++j) {
            const auto& prev = rows[j];
            if (dest == prev.state_destination_slot || dest == prev.state_source_slot ||
                src == prev.state_destination_slot)
                independent = false;
        }
    }
    if (independent && changes >= 2) {
        qwen4_state_load(state, static_cast<const int*>(slot_ids.data), table_rows, count, s, false,
                         &sources);
    } else {
        for (const PrefillRow& row : rows) {
            if (row.state_source_slot == row.state_destination_slot) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(
                conv + stride * row.state_destination_slot, conv + stride * row.state_source_slot,
                static_cast<std::size_t>(stride) * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        qwen4_state_load(state, static_cast<const std::int32_t*>(slot_ids.data), table_rows, count,
                         s);
    }
    cut_qwen4_pieces(tokens, resident ? rows : std::span<const PrefillRow>{});
    Qwen4PleCall call;
    call.tokens.context    = static_cast<const std::int32_t*>(context.data);
    call.state.data        = conv;
    call.state.slot_stride = stride;
    call.rows_per_sequence = len;
    call.sequences         = 1;
    const Tensor every     = q4_state().ones.slice(0, 0, 1); // the pieces carry their own counts
    const bool reads_head =
        std::any_of(rows.begin(), rows.end(), [](const PrefillRow& r) { return r.finalizes(); });
    qwen4_forward(x, Phase::Prefill, tap, call, hidden, &carried, &every, reads_head);
}

template <class Tap>
void TextContext::prefill_rows_impl(std::span<const PrefillRow> rows, bool propose, Tap& tap) {
    if (rows.empty() || !io_.ordinary ||
        rows.size() > static_cast<std::size_t>(io_.ordinary->hidden.ne[1])) {
        throw std::invalid_argument("these rows cannot be read in one prefill call");
    }
    cudaStream_t s = ctx_.stream;
    std::vector<std::int32_t> ids;
    std::vector<PromptStart> starts;
    std::vector<std::int32_t> ends_host; // of the rows that take a token: its position
    std::uint32_t visible = 0;
    bool turned           = false; // a row's rotation is not at its positions
    prefill_parts_.clear();
    for (const PrefillRow& row : rows) {
        if (row.tokens == 0 || row.token_ids.size() < static_cast<std::size_t>(row.begin) ||
            row.token_ids.size() - row.begin < row.tokens) {
            throw std::invalid_argument("a joint prefill row is outside its prompt");
        }
        append_row_parts(row, static_cast<std::int32_t>(ids.size()));
        const auto first = row.token_ids.begin() + row.begin;
        ids.insert(ids.end(), first, first + row.tokens);
        starts.push_back({static_cast<int>(ids.size() - row.tokens), static_cast<int>(ids.size()),
                          static_cast<int>(row.begin), row.rope_delta, row.kv_table_row, 0});
        if (row.finalizes()) {
            ends_host.push_back(static_cast<std::int32_t>(row.begin + row.tokens));
        }
        visible = std::max(visible, row.begin + row.tokens);
        turned  = turned || row.rope_delta != 0;
    }
    const auto len = static_cast<std::int32_t>(ids.size());
    if (ids.size() > prefill_chunk_) {
        throw std::invalid_argument("joint prefill rows exceed the prefill chunk");
    }
    work_.reset();
    nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                  static_cast<std::uint64_t>(len));
    const auto roots  = workspace::text_prefill_roots(work_, config_, len, turned ? 1 : 0, 0);
    Tensor ids_device = roots.ids;
    Tensor positions      = roots.positions;
    Tensor rope_positions = turned ? roots.rope_positions : positions;
    Tensor table_rows = work_.alloc(DType::I32, {static_cast<std::int32_t>(rows.size())});
    upload_joint_inputs(ids, starts, static_cast<int*>(ids_device.data),
                        static_cast<int*>(positions.data),
                        turned ? static_cast<int*>(rope_positions.data) : nullptr,
                        static_cast<int*>(table_rows.data), nullptr, s);

    struct RowsScope {
        std::vector<AttendedRow>& rows;

        ~RowsScope() { rows.clear(); }
    } rows_scope{attended_rows_};

    for (std::size_t r = 0, column = 0; r < rows.size(); column += rows[r++].tokens) {
        const std::uint32_t keys = rows[r].begin + rows[r].tokens;
        attended_rows_.push_back({.begin     = static_cast<std::int32_t>(column),
                                  .count     = static_cast<std::int32_t>(rows[r].tokens),
                                  .table_row = table_rows.slice(0, static_cast<std::int32_t>(r), 1),
                                  .envelope  = {keys, keys},
                                  .dense     = 0});
    }
    ScopedPositions scoped_cache(active_cache_positions_, positions);
    ScopedPositions scoped_rope(active_rope_positions_, rope_positions);
    const ops::CausalAttentionExecutionEnvelope widest{visible, visible};
    ScopedEnvelope scoped_envelope(active_causal_attention_envelope_, widest);

    Tensor x = roots.residual;
    ops::embedding(ids_device, *embed_, x, s);
    if constexpr (Tap::enabled) { tap.begin(x); }
    Tensor xf = prefill_hidden_.data != nullptr ? matrix_window(prefill_hidden_, len)
                                                : work_.alloc(DType::BF16, {carried_hidden(), len});
    // What the head reads: of Qwen4 the head mixer's output, xf carries its final residual.
    Tensor xh =
        config_.qwen4 ? work_.alloc(DType::BF16, {dimension(config_.hidden_size), len}) : xf;
    if (config_.qwen4) {
        qwen4_prefill_rows(rows, x, tap, xh, xf, table_rows, ids_device);
    } else {
        run_layers(x, Phase::Prefill, tap);
        ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, true, xf, s);
    }
    if constexpr (requires { tap.capture_positions(positions, s); }) {
        tap.capture_positions(positions, s);
    }
    t_dump_layer = 99;

    const auto taking = static_cast<std::int32_t>(ends_host.size());
    auto& out         = *io_.ordinary;
    if (taking != 0) {
        Tensor hidden = config_.qwen4
                            ? work_.alloc(DType::BF16, {dimension(config_.hidden_size), taking})
                            : out.hidden.slice(1, 0, taking);
        Tensor logits = out.logits.slice(1, 0, taking);
        PromptColumns landing{};
        for (std::int32_t r = 0, taken = 0; r < static_cast<std::int32_t>(rows.size()); ++r) {
            if (!rows[static_cast<std::size_t>(r)].finalizes()) { continue; }
            const AttendedRow& row = attended_rows_[static_cast<std::size_t>(r)];
            const Tensor last      = xh.slice(1, row.begin + row.count - 1, 1);
            landing.columns[taken] = {last.data, hidden.slice(1, taken, 1).data};
            ++taken;
        }
        submit_prompt_columns(landing, taking, xh.slice(1, 0, 1).bytes(), s);
        {
            auto scope = work_.scope();
            project(hidden, *lm_head_, logits, work_, s);
        }
        ops::suppress_tokens(logits, parameters_.model.resources().suppressed_tokens, s);
        Tensor ends = work_.alloc(DType::I32, {taking});
        copy_from_host(ends_host.data(), ends, s);
        const auto tokens  = dimension(parameters_.model.resources().public_token_count);
        std::array<const ops::SamplingConfig*, kMaximumConcurrency> configs{};
        std::size_t next = 0;
        for (const PrefillRow& row : rows)
            if (row.finalizes()) configs.at(next++) = row.sampling;
        Tensor drawn = out.sampled_tokens.slice(0, 0, taking);
        ops::sample_prefill_rows(logits, drawn, tokens, configs.data(), ends, out.logprobs, work_,
                                 s);
    }

    if (mtp_enabled() && io_.mtp.has_value()) {
        // A joint Qwen4 call has finished reading its private head scratch.
        // Reuse it for the shifted ID vector and all per-client backend rows.
        Tensor shifted;
        Tensor backends;
        if (config_.qwen4 && rows.size() >= 2 && rows.size() <= 8 &&
            xh.bytes() >= (rows.size() + ids.size()) * sizeof(int)) {
            Qwen4Shift shift{};
            int draw = 0;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto& r    = rows[i];
                const auto& span = attended_rows_[i];
                const bool final = r.finalizes();
                shift.ends[i]    = {span.begin + span.count - 1, final ? draw++ : -1,
                                 final ? 0 : r.token_ids[r.begin + r.tokens],
                                    r.backend_kv_table_row};
            }
            shifted  = Tensor(xh.data, DType::I32, {len});
            backends = Tensor(static_cast<int*>(xh.data) + len, DType::I32,
                              {static_cast<int>(rows.size())});
            qwen4_prepare_backend(
                shift, static_cast<int>(rows.size()), len, static_cast<const int*>(ids_device.data),
                static_cast<const int*>(out.sampled_tokens.data), static_cast<int*>(shifted.data),
                static_cast<int*>(backends.data), s);
        }
        // The drafter's block reads one sequence at a time.
        const std::vector<AttendedRow> spans = std::exchange(attended_rows_, {});
        std::int32_t taken                   = 0;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const PrefillRow& row   = rows[r];
            const AttendedRow& span = spans[r];
            const bool final        = row.finalizes();
            auto scope              = work_.scope();
            const auto window       = qwen3_5::plan_mtp_alignment_window(
                static_cast<std::uint32_t>(row.token_ids.size()), row.begin, row.tokens);
            const std::int32_t from_prompt =
                span.count - static_cast<std::int32_t>(window.final_column_uses_generated_token);
            Tensor mtp_ids;
            if (shifted.data) {
                mtp_ids = shifted.slice(0, span.begin, span.count);
            } else {
                mtp_ids = work_.alloc(DType::I32, {span.count});
                if (from_prompt != 0) {
                    Tensor known = mtp_ids.slice(0, 0, from_prompt);
                    copy_from_host(row.token_ids.data() + window.shifted_embedding_begin, known, s);
                }
                if (final) {
                    CUDA_CHECK(cudaMemcpyAsync(mtp_ids.slice(0, span.count - 1, 1).data,
                                               out.sampled_tokens.slice(0, taken, 1).data,
                                               sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
                }
            }
            ScopedValue<qwen3_5::PagedKVCacheView> cache(mtp_kv_, row.mtp_kv);
            // Qwen4's keeps its keys in the paged store of the backend, its tail in the slot.
            ScopedValue<std::int32_t> own_slot(linear_state_destination_slot_,
                                               row.state_destination_slot);
            Tensor backend_row;
            if (backends.data) {
                backend_row = backends.slice(0, static_cast<int>(r), 1);
            } else if (config_.qwen4) {
                backend_row = work_.alloc(DType::I32, {1});
                copy_from_host(&row.backend_kv_table_row, backend_row, s);
            }
            q4_mtp_pieces_.clear();
            for (Qwen4Piece piece : q4_pieces_) {
                if (piece.begin < span.begin || piece.end > span.begin + span.count) { continue; }
                piece.begin -= span.begin;
                piece.end -= span.begin;
                q4_mtp_pieces_.push_back(piece);
            }
            ScopedValue<const Tensor*> own_row(active_backend_kv_table_rows_,
                                               config_.qwen4 ? &backend_row
                                                             : active_backend_kv_table_rows_);
            const Tensor hidden = xf.slice(1, span.begin, span.count);
            const Tensor at     = positions.slice(0, span.begin, span.count);
            const Tensor rope   = rope_positions.slice(0, span.begin, span.count);
            if (final && propose) {
                Tensor logits = matrix_window(io_.logits, 1);
                Tensor draft  = out.step_tokens.slice(0, taken, 1);
                mtp_prefill_chunk(mtp_ids, hidden, nullptr, at, rope, span.envelope, true,
                                  &io_.mtp->ar_hidden, &logits, &draft);
            } else {
                mtp_prefill_chunk(mtp_ids, hidden, nullptr, at, rope, span.envelope, false, nullptr,
                                  nullptr, nullptr);
            }
            taken += final ? 1 : 0;
        }
    }
    if constexpr (requires { tap.consume_prefill_chunk(len, false); }) {
        work_.reset();
        tap.consume_prefill_chunk(len, false);
    }
}

void TextContext::prefill_rows(std::span<const PrefillRow> rows, bool propose) {
    NullTap tap;
    prefill_rows_impl(rows, propose, tap);
}

void TextContext::prefill_rows(std::span<const PrefillRow> rows, bool propose,
                               DFlashFeatureSink& sink) {
    prefill_rows_impl(rows, propose, sink);
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    NullTap tap;
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, sink,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    NullTap tap;
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, sink,
                        finalize_at_end);
}

bool debug_prefill_cuts_set() { return !prefill_cuts()->empty(); }

void set_debug_prefill_cuts(const std::vector<std::uint64_t>& cuts) {
    std::vector<long long> sorted;
    sorted.reserve(cuts.size());
    for (const std::uint64_t cut : cuts) {
        if (cut > static_cast<std::uint64_t>(std::numeric_limits<long long>::max())) {
            throw std::invalid_argument("--debug-prefill-cuts: a position is out of range");
        }
        sorted.push_back(static_cast<long long>(cut));
    }
    std::sort(sorted.begin(), sorted.end());
    auto shared = std::make_shared<const std::vector<long long>>(std::move(sorted));
    std::lock_guard lock(g_prefill_cuts_mutex);
    g_prefill_cuts = std::move(shared);
}

} // namespace ninferno::models::qwen3_5::execution
