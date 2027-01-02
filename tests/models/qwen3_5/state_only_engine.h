#pragma once

// The served engine, scheduler, context cache and Program, over a model that is nothing but its
// state: the recurrent state, every KV row and every hidden column hold the hash of the text up to
// there. With sliding rings (StateOnly's `ring_window`) the state is the ring's last rows instead,
// and they are looked for where the ring's pages should be. A call first follows the rows back to
// the text's first token and compares them with the state, so whatever reaches it from another
// text, another place of the same text or a slot nobody wrote is found on the spot, and the token
// it answers with depends on every token before it. Needs a GPU for the engine's pools and
// samplers, no artifact.

#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/program/model_family.h"
#include "models/qwen3_5/program/ordinary_decode.h"
#include "models/qwen3_5/program/planning/sequence_bytes.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/prefill_text_call.h"
#include "models/qwen3_5/program/program.h"
#include "ninferno/ops/sampling.h"
#include "runtime/contract/timing.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/interleave_cost.h"
#include "runtime/engine/model_instance.h"
#include "structured/constraint.h"
#include "text/token_codec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninferno::test::state_only {

namespace ops    = ninferno::ops;
namespace qwen   = ninferno::models::qwen3_5;
namespace detail = ninferno::models::qwen3_5::detail;
namespace exec   = ninferno::models::qwen3_5::execution;
namespace rt     = ninferno::runtime;

using Text = std::uint64_t; // the hash of a text, 0 of none

// What a NaN leaves of a text: whatever goes on from it is one too, and its hidden is NaN.
constexpr Text kNotANumber = ~Text{0};

constexpr std::int32_t kHidden  = 16; // four bits of the hash a value, all of them finite
constexpr std::int32_t kTokens  = 260;
constexpr TokenId kStop         = 256;
constexpr std::uint32_t kWindow = 48; // of the drafter's sliding layer

// A prompt call this long keeps a round due for longer than it waits for anything.
constexpr std::chrono::nanoseconds kPastTheWait{ninferno::runtime::kBesideChunkNs + 10'000'000};

// ---- What the model knows of the texts it has seen, and what it found wrong.
class Texts {
public:
    [[nodiscard]] Text after(Text before, TokenId token) {
        if (before == kNotANumber) { return kNotANumber; }
        std::uint64_t x = before + 0x9E3779B97F4A7C15ULL * (static_cast<std::uint64_t>(token) + 1U);
        x ^= x >> 30U;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27U;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31U;
        const Text text = x == 0 || x == kNotANumber ? 1 : x;
        const std::lock_guard lock(mutex_);
        before_.emplace(text, before);
        return text;
    }

    // Rows [0, count) are the texts of one prompt, one token longer each, and end with `text`. What
    // a NaN has left of them is the engine's to find.
    void expect(std::span<const Text> rows, std::size_t count, Text text,
                const std::string& where) {
        if (text == kNotANumber) { return; }
        const std::lock_guard lock(mutex_);
        Text at = text;
        for (std::size_t row = count; row-- > 0;) {
            if (rows[row] != at) {
                fault(where + ": row " + std::to_string(row) + " of " + std::to_string(count) +
                      " is not of this text");
                return;
            }
            const auto found = before_.find(at);
            if (found == before_.end()) {
                fault(where + ": row " + std::to_string(row) + " holds a text nobody wrote");
                return;
            }
            at = found->second;
        }
        if (at != 0) { fault(where + ": the state is of a longer text than its rows"); }
    }

    void wrong(const std::string& what) {
        const std::lock_guard lock(mutex_);
        fault(what);
    }

    [[nodiscard]] std::vector<std::string> take_faults() {
        const std::lock_guard lock(mutex_);
        return std::exchange(faults_, {});
    }

private:
    void fault(std::string what) {
        if (faults_.size() < 8) { faults_.push_back(std::move(what)); }
    }

    std::mutex mutex_;
    std::unordered_map<Text, Text> before_;
    std::vector<std::string> faults_;
};

// What a text goes on with where a test has said so. Set while no engine runs.
inline std::unordered_map<Text, TokenId> written;

// The token a text goes on with: a letter, if none is written.
inline TokenId answer(Text text) {
    const auto found = written.find(text);
    return found != written.end() ? found->second : static_cast<TokenId>('a' + text % 26U);
}

// ---- Host copies, each of them after all the stream was given.
template <class T>
std::vector<T> read(const Tensor& from, cudaStream_t stream) {
    std::vector<T> out(from.bytes() / sizeof(T));
    CUDA_CHECK(
        cudaMemcpyAsync(out.data(), from.data, from.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
}

inline void write(void* to, const void* from, std::size_t bytes, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// A hidden column: 1 and four bits of the text below it.
constexpr std::uint16_t kNanBits = 0x7FC0U;

inline void to_hidden(Text text, std::uint16_t* column) {
    if (text == kNotANumber) {
        std::fill_n(column, kHidden, kNanBits);
        return;
    }
    for (std::int32_t i = 0; i < kHidden; ++i) {
        column[i] = static_cast<std::uint16_t>(0x3F80U | ((text >> (4 * i)) & 15U));
    }
}

inline Text of_hidden(const std::uint16_t* column) {
    if (column[0] == kNanBits) { return kNotANumber; }
    Text text = 0;
    for (std::int32_t i = 0; i < kHidden; ++i) { text |= Text{column[i] & 15U} << (4 * i); }
    return text;
}

// One sequence's rows, of the paged pool or of its drafter's ring: the first eight bytes of a key
// hold the text.
class Rows {
public:
    Rows(const ninferno::PagedKVBatchLayerView& layer, std::int32_t table_row, cudaStream_t stream)
        : keys_(layer.k_pages), stream_(stream) {
        table_ = read<std::int32_t>(layer.block_tables.slice(1, table_row, 1), stream);
    }

    Rows(const ninferno::PagedKVLayerView& layer, cudaStream_t stream)
        : keys_(layer.k_pages), stream_(stream) {
        table_ = read<std::int32_t>(layer.block_table, stream);
    }

    Rows(const ninferno::CyclicKVCacheLayerView& layer, std::int32_t slot, cudaStream_t stream)
        : keys_(layer.k.slice(3, slot, 1)), stream_(stream), ring_(layer.capacity) {}

    // A slot's sliding ring, which lies in pages.
    Rows(const qwen::StateImageDevicePool& images, std::int32_t slot, cudaStream_t stream)
        : keys_(images.ring_planes(0, 0).k), stream_(stream) {
        table_ = read<std::int32_t>(images.ring_table(0).slice(1, slot, 1), stream);
    }

    // Of the pool no more than these rows: it is megabytes, and every row of every round asks.
    [[nodiscard]] std::vector<Text> range(std::size_t first, std::size_t count) const {
        const auto bytes = static_cast<std::size_t>(keys_.nb[1]);
        std::vector<std::byte> rows(count * bytes);
        for (std::size_t from = 0, to = 0; from < count; from = to) { // a run that lies together
            const std::size_t at = offset(first + from);
            for (to = from + 1; to < count && offset(first + to) == at + (to - from) * bytes;) {
                ++to;
            }
            CUDA_CHECK(cudaMemcpyAsync(rows.data() + from * bytes,
                                       static_cast<const std::byte*>(keys_.data) + at,
                                       (to - from) * bytes, cudaMemcpyDeviceToHost, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<Text> out(count);
        for (std::size_t i = 0; i < count; ++i) {
            std::memcpy(&out[i], rows.data() + i * bytes, sizeof(Text));
        }
        return out;
    }

    void put(std::size_t first, std::span<const Text> texts) const {
        for (std::size_t i = 0; i < texts.size(); ++i) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(keys_.data) + offset(first + i),
                                       &texts[i], sizeof(Text), cudaMemcpyHostToDevice, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

private:
    // Of one head a page's rows follow those of the page before it, whichever of the two orders the
    // pool has.
    [[nodiscard]] std::size_t offset(std::size_t row) const {
        const auto bytes = static_cast<std::size_t>(keys_.nb[1]);
        if (ring_ != 0) { return row % ring_ * bytes; }
        const std::int32_t page = table_.at(row / ninferno::kPagedKVPageSize);
        if (page < 0 || page >= keys_.ne[2] * keys_.ne[3]) {
            throw std::logic_error("row " + std::to_string(row) + " has no page");
        }
        return (static_cast<std::size_t>(page) * ninferno::kPagedKVPageSize +
                row % ninferno::kPagedKVPageSize) *
               bytes;
    }

    Tensor keys_; // of 64 rows a page, or one slot's ring
    cudaStream_t stream_;
    std::vector<std::int32_t> table_;
    std::size_t ring_ = 0;
};

// ---- The model.
class StateOnly final : public detail::ModelExecution {
public:
    // With a DFlash drafter of one full and one sliding layer, with MTP heads, or without either.
    // A state takes 4 * state_dim * state_dim bytes and little more.
    // With `ring_window` a layer that sees that many tokens, whose rows lie in a ring of pages in
    // the sequence's image as Gemma 4's do, and no other state; without a drafter.
    explicit StateOnly(ninferno::SpeculativeBackend drafter, std::int32_t state_dim = 8,
                       std::uint32_t ring_window = 0)
        : drafter_(drafter), ring_window_(ring_window) {
        shape_  = {.family           = ninferno::models::StateFamily::Qwen35,
                   .full_layers      = 1,
                   .kv_heads         = 1,
                   .head_dim         = 64,
                   .recurrent_layers = 1,
                   .value_heads      = 1,
                   .value_dim        = state_dim,
                   .key_heads        = 1,
                   .key_dim          = state_dim,
                   .conv_kernel      = 4,
                   .hidden           = kHidden,
                   .output_rows      = kTokens,
                   .public_tokens    = kTokens};
        if (ring_window != 0) {
            shape_ = {.family           = ninferno::models::StateFamily::Gemma4,
                      .full_layers      = 1,
                      .kv_heads         = 1,
                      .head_dim         = 64,
                      .sliding_layers   = 1,
                      .sliding_kv_heads = 1,
                      .sliding_head_dim = 64,
                      .window           = ring_window,
                      .ring_call        = ninferno::models::kGemma4RingCallTokens,
                      .hidden           = kHidden,
                      .output_rows      = kTokens,
                      .public_tokens    = kTokens};
        }
        traits_ = {.hidden            = kHidden,
                   .output_rows       = kTokens,
                   .public_tokens     = kTokens,
                   .max_positions     = 1U << 20U,
                   .joined_prefill    = ninferno::models::family_joins_prefill(shape_.family),
                   .joint_prompts     = ring_window == 0,
                   .heads_write_image = drafter_ == ninferno::SpeculativeBackend::Mtp};
        if (drafter_ == ninferno::SpeculativeBackend::DFlash) {
            shape_.drafter             = {.full_layers          = 1,
                                          .local_layers         = 1,
                                          .window               = kWindow,
                                          .kv_heads             = 1,
                                          .head_dim             = 64,
                                          .feature_rows         = kHidden,
                                          .prefill_feature_rows = kHidden};
            traits_.draft_feature_rows = kHidden;
        }
    }

    // Called at the end of a prefill call, on the engine's thread: its first token's place, its
    // end, and the captures it ran past.
    std::function<void(std::uint32_t, std::uint32_t, std::size_t)> after_call;
    std::function<void()> in_decode; // called in every decode round, on the engine's thread
    // Called for every row of a decode round, on the engine's thread: the tokens read of its text.
    std::function<void(std::uint32_t)> after_row;
    // The next prefill call over this place computes a NaN there, once.
    mutable std::atomic<std::uint32_t> nan_at{kNowhere};
    static constexpr std::uint32_t kNowhere = ~std::uint32_t{0};
    // The next decode round computes a NaN in its first row, once.
    mutable std::atomic<bool> nan_in_round{false};
    mutable Texts texts;
    mutable std::size_t contexts = 0; // appends of the drafter's context
    mutable std::atomic<std::size_t> joint_calls{0};
    mutable std::atomic<std::size_t> joint_rows{0};

    [[nodiscard]] const detail::ModelTraits& traits() const noexcept override { return traits_; }

    [[nodiscard]] ninferno::models::LoadOptions load_options() const override {
        return {.speculative = drafter_, .activations = ninferno::ActivationMode::Exact};
    }

    void validate_options(ninferno::DeviceContext&,
                          const ninferno::EngineOptions& options) const override {
        detail::validate_state_storage(shape_, options);
        detail::validate_program_options(options, traits_.max_positions, 3);
    }

    [[nodiscard]] detail::PersistentLayout
    persistent_layout(const detail::SequencePlanImpl& plan) const override {
        return detail::plan_persistent_layout(shape_, plan);
    }

    [[nodiscard]] detail::WorkspacePlan
    workspace_plan(const detail::SequencePlanImpl&) const override {
        constexpr std::size_t kBytes = std::size_t{8} << 20U;
        return {.text_prefill        = kBytes,
                .ordinary_round      = kBytes,
                .mtp_prefill         = kBytes,
                .mtp_round           = kBytes,
                .dflash_context      = kBytes,
                .dflash_round        = kBytes,
                .dflash_round_append = kBytes,
                .general_capacity    = kBytes,
                .capacity            = kBytes};
    }

    [[nodiscard]] std::uint32_t prefill_call_tokens(std::uint32_t chunk, std::uint32_t cursor,
                                                    std::uint32_t end) const override {
        return std::min(chunk, end - cursor);
    }

    [[nodiscard]] exec::PrefillChunkResult
    prefill_text_chunk(exec::PrefillContext& state, std::span<const TokenId> ids,
                       std::uint32_t nominal_length, std::optional<std::uint32_t> split_frontier,
                       bool finalize_at_end) const override {
        rt::ExecutionTimingRecorder timing;
        exec::ExecutionCore& core        = state.execution;
        const cudaStream_t stream        = core.device.stream;
        const exec::PrefillTextCall call = exec::prefill_text_call(
            state, ids, nominal_length, split_frontier, finalize_at_end, "the state-only model",
            [this](std::uint32_t chunk, std::uint32_t cursor, std::uint32_t end) {
                return prefill_call_tokens(chunk, cursor, end);
            });
        core.work.reset();
        const std::string where = "prefill of " + std::to_string(call.base) + " to " +
                                  std::to_string(call.base + call.len);
        const Rows rows(state.text_kv.layer_view(0), stream);
        Text text = 0;
        if (ring_window_ != 0) {
            text = open_ring(core, rows, state.state_source_slot, state.state_destination_slot,
                             call.base, where);
        } else if (call.base != 0) {
            text = load(core.state_images.linear(), state.state_source_slot, stream);
        }
        texts.expect(rows.range(0, call.base), call.base, text, where);

        std::vector<Text> prefixes(call.len);
        std::vector<std::uint16_t> hidden(std::size_t{call.len} * kHidden);
        for (std::uint32_t i = 0; i < call.len; ++i) {
            text = texts.after(text, ids[call.base + i]);
            if (std::uint32_t at = call.base + i; nan_at.compare_exchange_strong(at, kNowhere)) {
                text = kNotANumber;
            }
            prefixes[i] = text;
            to_hidden(text, hidden.data() + std::size_t{i} * kHidden);
        }
        rows.put(call.base, prefixes);
        const Tensor columns = core.prefill_hidden.slice(1, 0, call.t);
        write(columns.data, hidden.data(), columns.bytes(), stream);
        // A drafter's features are the hidden columns, and their context rows come at once only up
        // to the first capture the call runs past.
        if (state.dflash != nullptr) {
            const Tensor features = state.dflash->prefill_features.slice(1, 0, call.t);
            write(features.data, hidden.data(), features.bytes(), stream);
            const std::int32_t own = exec::appended_columns(state, call.t);
            Tensor positions       = core.work.alloc(DType::I32, {own});
            ops::fill_i32_positions(positions, static_cast<std::int32_t>(call.base), stream);
            append_prefill_context(state, features.slice(1, 0, own), positions);
        }
        // The state at the first capture it runs past goes on in the sequence's image, those at
        // the next stops wait.
        std::vector<std::uint32_t> stops(state.passed_frontiers.begin(),
                                         state.passed_frontiers.end());
        stops.push_back(call.base + call.len);
        if (ring_window_ != 0) {
            // The rings hold the window below the first stop and all that follows it.
            auto& images            = core.state_images;
            const std::int32_t slot = state.state_destination_slot;
            const std::uint32_t end = call.base + call.len;
            if (stops.size() > 1) { images.widen_rings(slot, stops.front(), end); }
            const std::uint32_t kept = std::min(images.ring_rows(0, slot), call.len);
            Rows(images, slot, stream).put(end - kept, std::span<const Text>(prefixes).last(kept));
            stops.clear();
        }
        for (std::size_t i = 0; i < stops.size(); ++i) {
            ninferno::LinearAttentionStatePool& states = core.state_images.linear();
            const Text at = prefixes.at(stops[i] - call.base - 1U);
            if (i == 0) {
                store(states, state.state_destination_slot, at, stream);
            } else {
                store(*state.passed_states, state.passed_slot + static_cast<std::int32_t>(i) - 1,
                      at, stream);
            }
        }
        exec::finish_prefill_text(
            state, call, split_frontier, columns.slice(1, call.t - 1, 1), kTokens,
            [&](auto&, const Tensor& last, Tensor& logits) { head(last, logits, stream); });
        if (state.mtp_kv.valid()) {
            // The MTP heads' row of a token is of the text up to the token after it: the target's
            // next row, or what the prompt or its answer goes on with.
            const std::size_t end = std::size_t{call.base} + call.len;
            const TokenId next =
                end < ids.size() ? ids[end] : read<TokenId>(core.io.token, stream).front();
            const Rows heads(state.mtp_kv.layer_view(0), stream);
            std::vector<Text> ahead = rows.range(0, end);
            ahead.erase(ahead.begin());
            ahead.push_back(texts.after(text, next));
            const std::span<const Text> all(ahead);
            const std::vector<Text> before = heads.range(0, call.base);
            if (!std::equal(before.begin(), before.end(), all.begin())) {
                texts.wrong(where + ": the MTP heads' rows before it are another text's");
            }
            heads.put(call.base, all.subspan(call.base));
        }
        core.device.synchronize();
        core.work.reset();
        if (after_call) {
            after_call(call.base, call.base + call.len, state.passed_frontiers.size());
        }
        return {.processed_tokens = call.len, .finalized = call.is_last, .timing = timing.finish()};
    }

    // Each row as a call of its own would leave it, its outputs moved to where a joint call's go.
    void prefill_joint(std::span<exec::JointPrefillRow> rows) const override {
        exec::ExecutionCore& core = rows.front().state.execution;
        const cudaStream_t stream = core.device.stream;
        auto& out                 = *core.io.ordinary;
        std::vector<std::uint16_t> columns;
        std::int32_t taken = 0;
        for (exec::JointPrefillRow& row : rows) {
            const auto count = static_cast<std::int32_t>(row.tokens);
            (void)prefill_text_chunk(row.state, row.ids, row.tokens, std::nullopt, row.finalizes());
            const auto own = read<std::uint16_t>(core.prefill_hidden.slice(1, 0, count), stream);
            columns.insert(columns.end(), own.begin(), own.end());
            if (!row.finalizes()) { continue; }
            const auto token = read<TokenId>(core.io.token, stream);
            write(out.sampled_tokens.slice(0, taken, 1).data, token.data(), sizeof(TokenId),
                  stream);
            if (core.io.token_logprobs != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(out.logprobs + taken, core.io.token_logprobs,
                                           sizeof(ops::TokenLogprobs), cudaMemcpyDeviceToDevice,
                                           stream));
            }
            const Tensor last = out.hidden.slice(1, taken++, 1);
            write(last.data, own.data() + own.size() - kHidden, last.bytes(), stream);
        }
        write(core.prefill_hidden.data, columns.data(), columns.size() * sizeof(columns[0]),
              stream);
        // The features are the hidden columns.
        if (const auto* dflash = rows.front().state.dflash; dflash != nullptr) {
            write(dflash->prefill_features.data, columns.data(),
                  columns.size() * sizeof(columns[0]), stream);
        }
        ++joint_calls;
        joint_rows += rows.size();
    }

    // A row of the drafter's context is the text up to there, as the target's own row is: one in
    // the full layer's pages, one in the sliding layer's ring, which is part of the sequence's
    // image.
    void append_prefill_context(exec::PrefillContext& state, const Tensor& features,
                                const Tensor& positions) const override {
        const cudaStream_t stream = state.execution.device.stream;
        const auto columns        = read<std::uint16_t>(features, stream);
        const auto place          = read<std::int32_t>(positions, stream);
        const auto first          = static_cast<std::size_t>(place.front());
        const std::string where   = "the drafter's context of " + std::to_string(first) + " to " +
                                  std::to_string(first + place.size());
        std::vector<Text> texts_of(place.size());
        for (std::size_t i = 0; i < place.size(); ++i) {
            texts_of[i] = of_hidden(columns.data() + i * kHidden);
            if (place[i] != place.front() + static_cast<std::int32_t>(i)) {
                texts.wrong(where + ": its positions do not follow each other");
            }
        }
        const Rows target(state.text_kv.layer_view(0), stream);
        if (texts_of != target.range(first, place.size())) {
            texts.wrong(where + ": the features are of other tokens");
        }
        const auto append = [&](const Rows& rows, std::size_t kept, const std::string& layer) {
            if (rows.range(first - kept, kept) != target.range(first - kept, kept)) {
                texts.wrong(where + ": the " + layer +
                            " layer's rows before it are another text's");
            }
            rows.put(first, texts_of);
        };
        append(Rows(state.dflash->full_batch_layer(0), state.dflash_kv_table_row, stream), first,
               "full");
        append(Rows(state.dflash->local_layer(0), state.state_destination_slot, stream),
               std::min<std::size_t>(first, kWindow), "sliding");
        ++contexts;
    }

    // A prompt that goes on from a kept place brings the token after it, and the heads' row there
    // is made again from the hidden state kept of its last token. Heads that keep state in the
    // image find it there, in the sequence's own.
    void mtp_bridge_and_propose(exec::PrefillContext& state, const Tensor& next_token,
                                const Tensor& previous_hidden, std::int32_t position,
                                std::span<const std::int32_t>, bool build_proposal) const override {
        if (build_proposal) { throw std::logic_error("the state-only model does not draft"); }
        const cudaStream_t stream = state.execution.device.stream;
        const Text text           = of_hidden(read<std::uint16_t>(previous_hidden, stream).data());
        const auto row            = static_cast<std::size_t>(position);
        if (Rows(state.text_kv.layer_view(0), stream).range(row, 1).front() != text) {
            texts.wrong("the hidden state kept of token " + std::to_string(row) +
                        " is another token's");
        }
        if (load(state.execution.state_images.linear(), state.state_destination_slot, stream) !=
            text) {
            texts.wrong("the heads' row of token " + std::to_string(row) +
                        " is made again in an image that is not there yet");
        }
        const Text next = texts.after(text, read<TokenId>(next_token, stream).front());
        Rows(state.mtp_kv.layer_view(0), stream).put(row, std::span<const Text>(&next, 1));
    }

    // A state of a single text has nothing to fold, and no test of this file drafts.
    [[nodiscard]] ReplayFold replay_fold(const ninferno::GdnReplayRecords&,
                                         ninferno::LinearAttentionStatePool&) const override {
        return [](std::span<const ops::GdnReplayFoldRow>, cudaStream_t) {
            throw std::logic_error("the state-only model has no speculative round");
        };
    }

    void output_logits(const Tensor& hidden, Tensor& logits, ninferno::WorkspaceArena&,
                       cudaStream_t stream) const override {
        head(hidden, logits, stream);
    }

    void capture_ordinary_decode_batch(exec::OrdinaryBatchContext&, std::int32_t,
                                       ops::CausalAttentionExecutionEnvelope,
                                       ninferno::DecodeGraphDefinition&) const override {
        throw std::logic_error("the state-only model decodes on the host: use_cuda_graph is off");
    }

    void ordinary_decode_batch(exec::OrdinaryBatchContext& state, std::int32_t batch_size,
                               ops::CausalAttentionExecutionEnvelope,
                               ninferno::DecodeGraphExecutable*) const override {
        const cudaStream_t stream = state.execution.device.stream;
        if (in_decode) { in_decode(); }
        state.execution.work.reset();
        exec::ordinary_decode_body(
            state, batch_size, kTokens, "the state-only model",
            [&](exec::ExecutionCore& core, const Tensor& tokens, const Tensor& positions,
                const Tensor& table_rows, const Tensor& destinations) {
                const auto token = read<TokenId>(tokens, stream);
                const auto place = read<std::int32_t>(positions, stream);
                const auto table = read<std::int32_t>(table_rows, stream);
                const auto to    = read<std::int32_t>(destinations, stream);
                const Tensor out = core.work.alloc(DType::BF16, {kHidden, batch_size});
                std::vector<std::uint16_t> hidden(static_cast<std::size_t>(batch_size) * kHidden);
                for (std::int32_t row = 0; row < batch_size; ++row) {
                    const auto base = static_cast<std::size_t>(place[row]);
                    const Rows rows(state.text_cache.batch_layer_view(0), table[row], stream);
                    const std::int32_t from = state.host_ingress.state_source_slots[row];
                    const std::string where = "decode at " + std::to_string(base);
                    const Text text         = ring_window_ != 0
                                                  ? open_ring(core, rows, from, to[row], base, where)
                                                  : load(core.state_images.linear(), from, stream);
                    texts.expect(rows.range(0, base), base, text, where);
                    const Text next =
                        nan_in_round.exchange(false) ? kNotANumber : texts.after(text, token[row]);
                    rows.put(base, std::span<const Text>(&next, 1));
                    if (ring_window_ != 0) {
                        Rows(core.state_images, to[row], stream)
                            .put(base, std::span<const Text>(&next, 1));
                    } else {
                        store(core.state_images.linear(), to[row], next, stream);
                    }
                    to_hidden(next, hidden.data() + static_cast<std::size_t>(row) * kHidden);
                    if (after_row) { after_row(static_cast<std::uint32_t>(base + 1U)); }
                }
                write(out.data, hidden.data(), out.bytes(), stream);
                return out;
            },
            [&](auto&, const Tensor& hidden, Tensor& logits, const ops::HeadReading*) {
                head(hidden, logits, stream);
            })();
        // The sampler is left waiting for its mask, which the engine writes once this returns.
    }

private:
    // The ring of a sequence that stands at `base`, in the image its call writes (a copy of the one
    // it reads after a fork): the text its last row is of. The rows of the window are those of the
    // full layer.
    Text open_ring(exec::ExecutionCore& core, const Rows& full, std::int32_t from, std::int32_t to,
                   std::size_t base, const std::string& where) const {
        const cudaStream_t stream = core.device.stream;
        if (from != to) { core.state_images.copy_rings(from, to, stream); }
        if (base == 0) { return 0; }
        const std::size_t count = std::min<std::size_t>(base, ring_window_ - 1U);
        const std::vector<Text> held =
            Rows(core.state_images, to, stream).range(base - count, count);
        if (held != full.range(base - count, count)) {
            texts.wrong(where + ": the ring's rows are not the text's");
        }
        return held.back();
    }

    // Where a state holds its text: at both ends of its two parts, so that one copied while
    // another is written over it shows.
    static std::array<std::byte*, 4> places(const ninferno::LinearAttentionStatePool& states,
                                            std::int32_t slot) {
        std::array<std::byte*, 4> out{};
        std::size_t at = 0;
        for (const Tensor& part : {states.recurrent_slot(0, slot), states.conv_slot(0, slot)}) {
            auto* const first = static_cast<std::byte*>(part.data);
            out[at++]         = first;
            out[at++]         = first + part.bytes() - sizeof(Text);
        }
        return out;
    }

    static Text load(const ninferno::LinearAttentionStatePool& states, std::int32_t slot,
                     cudaStream_t stream) {
        std::array<Text, 4> found{};
        const auto from = places(states, slot);
        for (std::size_t i = 0; i < from.size(); ++i) {
            CUDA_CHECK(
                cudaMemcpyAsync(&found[i], from[i], sizeof(Text), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const bool whole = std::count(found.begin(), found.end(), found[0]) == 4;
        return whole ? found[0] : 1; // half of a state is none
    }

    static void store(const ninferno::LinearAttentionStatePool& states, std::int32_t slot,
                      Text text, cudaStream_t stream) {
        for (std::byte* const to : places(states, slot)) {
            CUDA_CHECK(cudaMemcpyAsync(to, &text, sizeof(text), cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // The answer stands four above the next letter and eight above the rest.
    static void head(const Tensor& hidden, Tensor& logits, cudaStream_t stream) {
        const auto columns = read<std::uint16_t>(hidden, stream);
        const auto count   = static_cast<std::size_t>(hidden.ne[1]);
        std::vector<float> values(count * kTokens, -4.0F);
        for (std::size_t c = 0; c < count; ++c) {
            const TokenId first         = answer(of_hidden(columns.data() + c * kHidden));
            values[c * kTokens + first] = 4.0F;
            values[c * kTokens + (first >= 'a' && first < 'z' ? first + 1 : TokenId{'a'})] = 0.0F;
        }
        std::vector<std::uint16_t> narrow(values.size());
        std::transform(values.begin(), values.end(), narrow.begin(), [](float x) {
            return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(x) >> 16U);
        });
        write(logits.data, narrow.data(), narrow.size() * sizeof(std::uint16_t), stream);
    }

    ninferno::SpeculativeBackend drafter_;
    std::uint32_t ring_window_ = 0;
    ninferno::models::StateShape shape_;
    detail::ModelTraits traits_;
};

// A token a byte, and one that ends an answer.
class Bytes final : public ninferno::text::TokenCodec {
public:
    Bytes() {
        for (int id = 0; id < kTokens; ++id) {
            bytes_.push_back(id < 256 ? std::string(1, static_cast<char>(id)) : std::string());
        }
    }

    [[nodiscard]] ninferno::text::BoundaryEncodedText
    encode_with_boundaries(std::string_view text, std::span<const std::size_t> byte_boundaries,
                           ninferno::text::EncodeOptions,
                           std::span<const ninferno::text::ByteSpan>) const override {
        ninferno::text::BoundaryEncodedText out;
        for (const char c : text) { out.input_ids.push_back(static_cast<unsigned char>(c)); }
        for (const std::size_t at : byte_boundaries) { out.boundaries.push_back({at, at}); }
        return out;
    }

    [[nodiscard]] std::string decode(std::span<const int> ids,
                                     ninferno::text::DecodeOptions) const override {
        std::string out;
        for (const int id : ids) { out += bytes_.at(static_cast<std::size_t>(id)); }
        return out;
    }

    [[nodiscard]] ninferno::text::DecodedTokenView decoded_token(int id) const override {
        return {.bytes = bytes_.at(static_cast<std::size_t>(id)), .special = id >= 256};
    }

    [[nodiscard]] const std::vector<int>& default_stop_token_ids() const noexcept override {
        return stops_;
    }

    [[nodiscard]] std::size_t vocab_size() const noexcept override { return bytes_.size(); }

    [[nodiscard]] bool is_special_token(int id) const noexcept override { return id >= 256; }

    [[nodiscard]] bool is_valid_token(int id) const noexcept override {
        return id >= 0 && id < kTokens;
    }

    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept override {
        return size == bytes_.size();
    }

    [[nodiscard]] std::optional<int> token_id(std::string_view content) const override {
        if (content.size() != 1) { return std::nullopt; }
        return static_cast<unsigned char>(content.front());
    }

private:
    std::vector<std::string> bytes_;
    std::vector<int> stops_{kStop};
};

inline ninferno::structured::GrammarVocabulary grammar_vocabulary() {
    ninferno::structured::GrammarVocabulary out;
    out.token_domain = kTokens;
    for (int id = 0; id < kTokens; ++id) {
        out.token_bytes.push_back(id < 256 ? std::string(1, static_cast<char>(id)) : std::string());
        out.special.push_back(id >= 256);
    }
    out.token_bytes[kStop] = "<stop>";
    out.stop_token_ids     = {kStop};
    return out;
}

// ---- The engine over it.
// The instance as the engine holds it, with a hook before every step the engine takes into the
// Program, on its thread: between a transaction's reservation and its first step as well, where no
// call of the model comes.
struct SteppedInstance : rt::ModelInstance {
    SteppedInstance(rt::FamilyLoad&& load, const qwen::Frontend& reads, std::uint32_t capacity)
        : rt::ModelInstance(std::move(load), reads, capacity), frontend(reads) {}

    // A server whose requests keep their lanes, as those with very large images do.
    struct Reads : qwen::Frontend {
        explicit Reads(const qwen::Frontend& frontend) : qwen::Frontend(frontend) {}

        bool keeps_lanes = false;

        [[nodiscard]] bool resumable(const qwen::PreparedPrompt& prompt) const {
            return !keeps_lanes && qwen::Frontend::resumable(prompt);
        }
    } frontend;

    struct Steps {
        qwen::Program* program = nullptr;
        std::function<void()> before;

        qwen::Program& operator*() const {
            if (before) { before(); }
            return *program;
        }

        qwen::Program* operator->() const { return &**this; }
    } program;
};

class Served {
public:
    using Core = rt::EngineCore<SteppedInstance>;

    explicit Served(ninferno::EngineOptions options, std::int32_t state_dim = 8,
                    std::uint32_t ring_window        = 0,
                    rt::ContextMachineCostModel cost = rt::generic_context_machine_cost_model())
        : options_(rt::normalize_engine_options(std::move(options))) {
        auto model =
            std::make_unique<StateOnly>(options_.speculative.backend, state_dim, ring_window);
        model_     = model.get();
        model->validate_options(device_, options_);
        instance_ = std::make_unique<SteppedInstance>(
            rt::FamilyLoad{.model = std::make_unique<Nothing>(), .execution = std::move(model)},
            frontend(options_.max_context), options_.max_context);
        auto planner = qwen::make_sequence_planner(*instance_->execution, device_, options_);
        const std::uint32_t pages = ninferno::paged_kv_pages(options_.kv_capacity.explicit_tokens);
        instance_->rt::ModelInstance::program = qwen::create_program(
            *instance_->execution, std::move(planner).finalize(pages), device_, {}, {});
        instance_->program.program = instance_->rt::ModelInstance::program.get();
        device_.synchronize();
        core_ = std::make_unique<Core>(*instance_, device_, options_, std::move(cost));
    }

    [[nodiscard]] StateOnly& model() { return *model_; }

    // To look at on the engine's thread alone: in the model's hooks.
    [[nodiscard]] const qwen::Program& program() const { return *instance_->program.program; }

    // Both are set while no request runs.
    void keep_lanes() { instance_->frontend.keeps_lanes = true; }

    void before_steps(std::function<void()> hook) { instance_->program.before = std::move(hook); }

    [[nodiscard]] Core::Submission submit(qwen::PreparedPromptData prompt, std::uint32_t tokens,
                                          bool reuse                         = true,
                                          rt::ResolvedRequestOptions request = {},
                                          bool streamed                      = false) {
        request.execution.requested_output_tokens = tokens;
        request.execution.allow_prefix_reuse      = reuse;
        qwen::PreparedPrompt prepared         = qwen::FrontendTestAccess::make(std::move(prompt));
        const ninferno::PromptSummary summary = prepared.summary();
        return core_->submit(std::move(prepared), summary, 0.0, std::move(request),
                             streamed ? ninferno::OutputConsumerMode::Streaming
                                      : ninferno::OutputConsumerMode::Aggregate,
                             {});
    }

    [[nodiscard]] ninferno::GenerationResult run(qwen::PreparedPromptData prompt,
                                                 std::uint32_t tokens, bool reuse = true,
                                                 rt::ResolvedRequestOptions request = {}) {
        return submit(std::move(prompt), tokens, reuse, std::move(request)).wait(nullptr, {});
    }

    [[nodiscard]] ninferno::RuntimeStats stats() const { return core_->runtime_stats(); }

private:
    struct Nothing final : rt::LoadedModel {};

    static qwen::Frontend frontend(std::uint32_t max_context) {
        qwen::FrontendResources resources{.tokenizer_config_json  = "{}",
                                          .chat_template_jinja    = "{{ messages[0].content }}"
                                                                    "{# <|channel> <channel|> #}",
                                          .generation_config_json = "{}",
                                          .tokenizer              = std::make_shared<const Bytes>(),
                                          .public_token_count     = kTokens};
        qwen::FrontendOptions options{.vision_component = false, .max_context = max_context};
        qwen::apply_hf_text_options(options);
        return qwen::make_frontend(resources, options);
    }

    ninferno::DeviceContext device_;
    ninferno::EngineOptions options_;
    StateOnly* model_ = nullptr;
    std::unique_ptr<SteppedInstance> instance_;
    std::unique_ptr<Core> core_;
};

inline ninferno::EngineOptions engine_options(std::uint32_t lanes, std::uint32_t states) {
    ninferno::EngineOptions options;
    options.artifact_path        = "none.ninferno";
    options.max_context          = 8192;
    options.kv_capacity          = ninferno::KvCapacityPolicy::explicit_capacity(lanes * 8192U);
    options.prefill_chunk        = 1024;
    options.activations          = ninferno::ActivationMode::Exact;
    options.kv_cache             = ninferno::KvCacheStorage::BFloat16;
    options.recurrent_state      = ninferno::RecurrentStateStorage::FP32;
    options.speculative.backend  = ninferno::SpeculativeBackend::None;
    options.enable_vision        = false;
    options.use_cuda_graph       = false;
    options.max_concurrency      = lanes;
    options.max_pending_requests = 8;
    options.context_cache.device_state_slots                = states;
    options.context_cache.host_state_slots                  = 0;
    options.context_cache.host_kv_capacity_bytes            = 0;
    options.context_cache.max_private_continuations         = states;
    options.context_cache.max_shared_prefixes               = 0;
    options.context_cache.max_long_anchors_per_continuation = 2;
    return options;
}

// `length` tokens of a text of its own a `seed`, with anchors after the first `anchors` tokens:
// whole pages of 64, as the cache rounds them down.
inline qwen::PreparedPromptData prompt(std::uint32_t seed, std::uint32_t length,
                                       std::initializer_list<std::uint32_t> anchors = {}) {
    qwen::PreparedPromptData out;
    std::uint32_t x = 2654435761U * (seed + 1U);
    for (std::uint32_t i = 0; i < length; ++i) {
        x = x * 1664525U + 1013904223U;
        out.token_ids.push_back(static_cast<TokenId>(32U + (x >> 24U) % 90U));
    }
    out.token_types.assign(length, 0);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::uint32_t i = 0; i < length; ++i) {
            out.positions.push_back(static_cast<std::int32_t>(i));
        }
    }
    std::uint32_t order = 0;
    for (const std::uint32_t at : anchors) {
        out.context_cache.opportunities.push_back(
            {.kind        = ninferno::PromptCacheMarkerKind::PrivateLongAnchor,
             .frontier    = at,
             .input_order = order++});
    }
    out.context_cache.update_session_index = false;
    return out;
}

// The same prompt to its token `at`, another text from there on.
inline qwen::PreparedPromptData fork(qwen::PreparedPromptData from, std::uint32_t at,
                                     std::uint32_t seed) {
    const qwen::PreparedPromptData other =
        prompt(seed, static_cast<std::uint32_t>(from.token_ids.size()));
    std::copy(other.token_ids.begin() + at, other.token_ids.end(), from.token_ids.begin() + at);
    return from;
}

} // namespace ninferno::test::state_only
