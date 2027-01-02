#pragma once

// One text prefill call of the Program's ring and hybrid families (dense, Gemma 4, Nemotron-H):
// what it covers of the prompt, its token ids and positions, and what follows the forward at a
// split frontier and on the prompt's last call.

#include "core/device.h"
#include "models/qwen3_5/program/joint_inputs.h"
#include "core/tensor.h"
#include "models/qwen3_5/program/context.h"
#include "ninferno/ops/argmax.h"
#include "ninferno/ops/position.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/scalar.h"
#include "ninferno/ops/suppress_tokens.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninferno::models::qwen3_5::execution {

struct PrefillTextCall {
    std::uint32_t base = 0; // the prompt's first token this call carries
    std::uint32_t len  = 0; // tokens it carries
    std::int32_t t     = 0; // len as a tensor width
    bool is_last       = false;
};

// This call: at most one chunk, ending on the split frontier when it falls inside it, and never
// leaving a narrow call before the frontier when it falls beyond (call_tokens(chunk, cursor,
// frontier), the family's prefill_call_tokens). `family` names the model in the refusal of a
// chunk outside the prompt.
template <class CallTokens>
[[nodiscard]] PrefillTextCall
prefill_text_call(const PrefillContext& state, std::span<const TokenId> ids,
                  std::uint32_t nominal_length, std::optional<std::uint32_t> split_frontier,
                  bool finalize_at_end, const char* family, CallTokens call_tokens) {
    const std::uint32_t base = state.text_kv_base;
    if (nominal_length == 0 || base >= ids.size() || nominal_length > ids.size() - base ||
        static_cast<std::uint64_t>(base) + nominal_length >
            static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string(family) + " prefill chunk is outside the prompt");
    }
    std::uint32_t len = std::min(nominal_length, state.execution.prefill_chunk);
    if (split_frontier && *split_frontier > base) {
        len = *split_frontier <= base + len ? *split_frontier - base
                                            : call_tokens(len, base, *split_frontier);
    }
    return {.base    = base,
            .len     = len,
            .t       = static_cast<std::int32_t>(len),
            .is_last = finalize_at_end && len == nominal_length};
}

struct PrefillTextInputs {
    Tensor ids;
    Tensor positions;
};

// The call's token ids (uploaded from the prompt) and absolute positions, in the work arena.
[[nodiscard]] inline PrefillTextInputs upload_prefill_text(ExecutionCore& core,
                                                           std::span<const TokenId> ids,
                                                           const PrefillTextCall& call) {
    const cudaStream_t s = core.device.stream;
    PrefillTextInputs out{.ids       = core.work.alloc(DType::I32, {call.t}),
                          .positions = core.work.alloc(DType::I32, {call.t})};
    CUDA_CHECK(cudaMemcpyAsync(out.ids.data, ids.data() + call.base, sizeof(TokenId) * call.len,
                               cudaMemcpyHostToDevice, s));
    ops::fill_i32_positions(out.positions, static_cast<std::int32_t>(call.base), s);
    return out;
}

// After the forward, `last` being the call's last normed hidden column: at a split frontier the
// checkpoint keeps it; on the prompt's last call head(work, last, logits) and the first draw
// (sampled, or the argmax) within `public_tokens`. The drawn token is keyed by its own absolute
// position, as every decode draw is.
template <class Head>
void finish_prefill_text(PrefillContext& state, const PrefillTextCall& call,
                         std::optional<std::uint32_t> split_frontier, const Tensor& last,
                         std::int32_t public_tokens, Head head) {
    ExecutionCore& core  = state.execution;
    const cudaStream_t s = core.device.stream;
    if (split_frontier && *split_frontier == call.base + call.len &&
        state.rewrite_checkpoint_hidden != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(state.rewrite_checkpoint_hidden->data, last.data, last.bytes(),
                                   cudaMemcpyDeviceToDevice, s));
    }
    if (!call.is_last) { return; }
    // One column whatever the call: a decode step's head, on its kernel.
    const ops::ScopedPrefillRoutes speed_routes(false);
    auto scope    = core.work.scope();
    Tensor logits = core.io.logits.slice(1, 0, 1);
    head(core.work, last, logits);
    ops::suppress_tokens(logits, core.model.traits().suppressed_tokens, s);
    const auto next = static_cast<std::int32_t>(call.base + call.len);
    ops::set_i32_scalar(core.io.pos, next, s);
    ops::set_i32_scalar(core.io.rope_pos, next, s);
    if (state.sampling != nullptr) {
        ops::sample(logits, core.io.token, public_tokens, state.sampling, core.io.pos,
                    ops::kSamplePurposePrefill, core.work, s);
        ops::token_logprobs(logits, core.io.token, public_tokens, state.sampling,
                            core.io.token_logprobs, s);
    } else {
        ops::argmax(logits, core.io.token, public_tokens, s);
    }
}

// A call over the prompts of several requests (ModelExecution::prefill_joint), whose columns follow
// one another.
struct JointPrefillInputs {
    Tensor ids;
    Tensor positions;
    Tensor table_rows;                  // I32 [rows]: each one's row of the cache's batch tables
    Tensor state_slots;                 // I32 [rows]: and its state image
    std::uint32_t max_visible_keys = 0; // of any row
};

// Empties the work arena, settles the rows' forks (each destination takes its source's rings, then
// runs in place) and uploads the call's inputs.
[[nodiscard]] inline JointPrefillInputs begin_joint_prefill(std::span<JointPrefillRow> rows) {
    if (rows.empty()) { throw std::invalid_argument("a joint prefill call has no rows"); }
    ExecutionCore& core  = rows.front().state.execution;
    const cudaStream_t s = core.device.stream;
    std::vector<std::int32_t> ids;
    std::vector<PromptStart> starts;
    JointPrefillInputs out;
    for (const JointPrefillRow& row : rows) {
        const std::uint32_t base = row.state.text_kv_base;
        if (row.tokens == 0 || base > row.ids.size() || row.ids.size() - base < row.tokens) {
            throw std::invalid_argument("a joint prefill row is outside its prompt");
        }
        core.state_images.copy_rings(row.state.state_source_slot, row.state.state_destination_slot,
                                     s);
        const auto first = row.ids.begin() + base;
        ids.insert(ids.end(), first, first + row.tokens);
        starts.push_back({static_cast<int>(ids.size() - row.tokens), static_cast<int>(ids.size()),
                          static_cast<int>(base), 0, row.state.text_kv_table_row,
                          row.state.state_destination_slot});
        out.max_visible_keys = std::max(out.max_visible_keys, base + row.tokens);
    }
    if (ids.size() > core.prefill_chunk) {
        throw std::invalid_argument("joint prefill rows exceed the prefill chunk");
    }
    core.work.reset();
    const auto n     = static_cast<int>(ids.size());
    const auto batch = static_cast<int>(starts.size());
    out.ids          = core.work.alloc(DType::I32, {n});
    out.positions    = core.work.alloc(DType::I32, {n});
    out.table_rows   = core.work.alloc(DType::I32, {batch});
    out.state_slots  = core.work.alloc(DType::I32, {batch});
    upload_joint_inputs(ids, starts, static_cast<int*>(out.ids.data),
                        static_cast<int*>(out.positions.data), nullptr,
                        static_cast<int*>(out.table_rows.data),
                        static_cast<int*>(out.state_slots.data), s);
    return out;
}

// Each row's columns of the tapped features go to its own drafter context, those before the first
// capture it runs past: append(state, features, positions).
template <class Append>
void append_joint_prefill_context(std::span<JointPrefillRow> rows, const Tensor& features,
                                  const Tensor& positions, Append append) {
    std::int32_t column = 0;
    for (JointPrefillRow& row : rows) {
        const auto count = static_cast<std::int32_t>(row.tokens);
        const auto own   = appended_columns(row.state, count);
        auto scope       = row.state.execution.work.scope();
        append(row.state, features.slice(1, column, own), positions.slice(0, column, own));
        column += count;
    }
}

// The first tokens of the rows whose prompts end in the call, in their order, where a round leaves
// its rows': `hidden` are the call's normed columns. Returns how many there are.
template <class Head>
std::int32_t finish_joint_prefill(std::span<JointPrefillRow> rows, const Tensor& hidden,
                                  std::int32_t public_tokens, Head head) {
    ExecutionCore& core  = rows.front().state.execution;
    const cudaStream_t s = core.device.stream;
    auto& out            = *core.io.ordinary;
    std::vector<std::int32_t> ends;
    std::int32_t column = 0;
    for (const JointPrefillRow& row : rows) {
        column += static_cast<std::int32_t>(row.tokens);
        if (!row.finalizes()) { continue; }
        const Tensor last = hidden.slice(1, column - 1, 1);
        const Tensor kept = out.hidden.slice(1, static_cast<std::int32_t>(ends.size()), 1);
        CUDA_CHECK(
            cudaMemcpyAsync(kept.data, last.data, last.bytes(), cudaMemcpyDeviceToDevice, s));
        ends.push_back(static_cast<std::int32_t>(row.ids.size()));
    }
    const auto taking = static_cast<std::int32_t>(ends.size());
    if (taking == 0) { return 0; }
    // A round's head, as after a prompt read alone (finish_prefill_text).
    const ops::ScopedPrefillRoutes speed_routes(false);
    auto scope    = core.work.scope();
    Tensor logits = out.logits.slice(1, 0, taking);
    head(core.work, out.hidden.slice(1, 0, taking), logits);
    ops::suppress_tokens(logits, core.model.traits().suppressed_tokens, s);
    Tensor positions = core.work.alloc(DType::I32, {taking});
    CUDA_CHECK(
        cudaMemcpyAsync(positions.data, ends.data(), positions.bytes(), cudaMemcpyHostToDevice, s));
    std::int32_t taken = 0;
    for (const JointPrefillRow& row : rows) {
        if (!row.finalizes()) { continue; }
        auto sampler = core.work.scope();
        Tensor one   = logits.slice(1, taken, 1);
        Tensor token = out.sampled_tokens.slice(0, taken, 1);
        ops::sample(one, token, public_tokens, row.state.sampling, positions.slice(0, taken, 1),
                    ops::kSamplePurposePrefill, core.work, s);
        ops::token_logprobs(one, token, public_tokens, row.state.sampling, out.logprobs + taken, s);
        ++taken;
    }
    return taking;
}

} // namespace ninferno::models::qwen3_5::execution
