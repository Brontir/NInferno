#pragma once

// Qwen4's execution pieces beside the Qwen 3.5 TextContext (docs/maintainer/qwen4-model.md): the
// per-sequence PLE state the program binds, and the small kernels its layer loop needs that no Op
// covers (the GatedDeltaNet control without Qwen 3.5's fused input norm, the PLE slot moves).

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <vector>

namespace ninferno::models::qwen3_5::execution {

// A Qwen4 joint prompt is already packed on the device. Only the two
// predecessors of each row need to come from its original host span.
struct Qwen4PromptBorders {
    struct Border {
        int begin, end, previous, older, slot;
    };

    Border rows[8];
};

void qwen4_prompt_windows(const Qwen4PromptBorders& borders, int count, int columns, const int* ids,
                          int* context, int* slots, cudaStream_t stream);

class Qwen4EngramStage; // qwen4_engram.h

// The per-sequence state, by linear-state slot, in the StateImage pool's history plane (FP32
// [S*H, conv_rows + 1, slots]: StateImages, snapshots and slot copies carry all of it): the PLE
// convolution history (its first conv_rows rows) and the aux row, which keeps the n-gram token
// history and every trunk QSA layer's tail (qwen4_state_load / qwen4_state_store; layout in
// qwen4_kernels.cu). A call works on the working copies below: the token history (I32 [2, slots]:
// entry e - 1 the token e positions before the next one, -1 none) and the tails by KV table row,
// which the QSA Ops index. Each program owns one (ProgramImpl::qwen4_state, bound by
// qwen4_bind_state before any capture) and hands it to its TextContexts: programs share nothing.
struct Qwen4RuntimeState {
    Tensor conv_history; // the whole plane
    std::int32_t conv_rows    = 0;
    std::int32_t trunk_layers = 0; // trunk QSA layers (the MTP block's tail follows them)
    Tensor token_history;
    // I32 [32]: ones (every row of a plain decode commits).
    Tensor ones;
    DeviceBuffer storage;
    // The QSA tails (ninferno/ops/qwen4_qsa.h), one per QSA layer (the trunk's, then the MTP
    // block's) a KV table row: the raw keys of the last token's pool BF16 [128, 4, rows] and the
    // RoPE position of its first member, I32 [3, rows] for calls with three RoPE axes and
    // I32 [1, rows] for calls with one (the Ops index a row by the call's axes).
    std::vector<Tensor> tail_keys;
    std::vector<Tensor> tail_positions;
    std::vector<Tensor> tail_positions1;
    DeviceBuffer tail_storage;
    std::size_t tail_layer_bytes = 0;
    std::int32_t tail_rows       = 0;
    // A verify round's state its commit reads after the acceptance: the QSA layers' raw indexer
    // keys BF16 [128, columns, layers], and the PLE convolution inputs FP32 [S*H, columns]. The
    // alignment's raw keys of the MTP block, BF16 [128, columns], and row b's slot as the round
    // found it, FP32 [S*H, conv_rows + 1, kMaximumConcurrency], serve a second commit: the host may
    // keep fewer tokens than the device accepted (TextContext::qwen4_recommit_round).
    Tensor round_index_keys;
    Tensor round_ple_inputs;
    Tensor round_mtp_index_keys;
    Tensor round_slots;
    DeviceBuffer round_storage;
    // --host-table disk: the engram table's rows the host stages before every call
    // (ProgramImpl::engram_stage); null where the table is in Device or pinned memory.
    Qwen4EngramStage* engram = nullptr;
};

// The verify round's raw-key store as [128, columns, layers] (Qwen4RuntimeState::round_index_keys).
[[nodiscard]] Tensor qwen4_round_index_keys(const Qwen4RuntimeState& state, std::int32_t columns,
                                            std::int32_t layers);

// Whether this build has the QSA Ops (until then Qwen4 attends densely).
[[nodiscard]] bool qwen4_qsa_available() noexcept;

// MTP consumes the next token in each independent prompt. Only the last
// token of a span can come from the host or a compact sampling result.
struct Qwen4Shift {
    struct Boundary {
        int last, sample, next, backend;
    };

    Boundary ends[8];
};

void qwen4_prepare_backend(const Qwen4Shift& shift, int rows, int tokens, const int* ids,
                           const int* sampled, int* shifted, int* backend, cudaStream_t stream);

// Binds the history plane (conv_rows PLE rows, then the aux row) and allocates the working token
// history for its slots and the QSA tails of trunk_layers + mtp_layers layers over table_rows KV
// table rows (again whenever the plane or the geometry differs from the bound one).
void qwen4_bind_state(Qwen4RuntimeState& state, const Tensor& plane, std::int32_t conv_rows,
                      std::int32_t trunk_layers, std::int32_t mtp_layers, std::int32_t table_rows);

// End-of-call state of a packed text prefill. Each prompt owns
// one disjoint working table row and token history slot. All cuts
// target distinct auxiliary rows. end is exclusive in packed columns.
struct Qwen4TailCut {
    float* aux;
    int end;
    int tokens[2];
};

struct Qwen4TailPrompt {
    const std::int32_t* row;
    int home;
    int begin;
    Qwen4TailCut cuts[3];
};

// Publish complete prompt pieces only. Every piece retains its own
// image. Working tokens and trunk tails end at the last cut. The
// MTP layer, if bound, is not part of this operation.
[[nodiscard]] bool qwen4_publish_prompt_tails(Qwen4RuntimeState& state, const Tensor& keys,
                                              const Tensor& ranks, const Tensor& positions,
                                              std::span<const Qwen4TailPrompt> prompts,
                                              cudaStream_t stream);

// Slots of a plane with the layout of Qwen4RuntimeState::conv_history: a state the sequence takes
// later (PrefillAheadLayout::history).

// On a prompt with no intermediate image, the final two tokens are known
// on the host. Carry them through the store instead of staging an H2D copy.
struct Qwen4TokenTail {
    int latest, previous;
};

struct Qwen4StatePlace {
    float* plane              = nullptr; // null: conv_history, at the call's own slots
    const std::int32_t* slots = nullptr; // device I32 [B]
    const Qwen4TokenTail* prompt = nullptr; // host pair, one trunk row only
};

struct Qwen4Sources {
    int from[8];
};

// Before a call: each sequence's working token history (at slots[b]) and its trunk QSA tails (at
// KV row rows[b]) from the aux row of slot slots[b]. After a call that committed: back into that
// aux row, or that of `place`; `axes` is the call's RoPE axes (a one-axis position stands for all
// three). Device I32
// [B] slots and rows. `mtp`: the MTP block's tail alone, at its own KV rows.
void qwen4_state_load(Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                      std::int32_t sequences, cudaStream_t stream, bool mtp = false,
                      const Qwen4Sources* sources = nullptr);
void qwen4_state_store(Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                       std::int32_t sequences, std::int32_t axes, cudaStream_t stream,
                       bool mtp = false, const Qwen4StatePlace& place = {});

// g[h, t] = -exp(a_log[h]) softplus(alpha[h, t] + dt_bias[h]), beta[h, t] = sigmoid(beta_in[h, t])
// from the control projection ba BF16 [2 heads, T] (beta rows, then alpha rows); FP32 outputs.
void qwen4_gdn_gating(const Tensor& ba, const Tensor& a_log, const Tensor& dt_bias, Tensor& g,
                      Tensor& beta, cudaStream_t stream);

// out[k, t] = BF16_RNE(residual[k, t]): the FP32 residual as the BF16 hidden the program carries.
void qwen4_residual_to_bf16(const Tensor& residual, Tensor& out, cudaStream_t stream);


// The reuse bridge has one column even on an exact prompt hit. Values
// travel with the launch, so the caller may release its host RoPE triple.
void qwen4_bridge_inputs(int position, const int* rope, int slot, int* at, int* axes, int* count,
                         int* destination, cudaStream_t stream);

// The MTP block's eh_proj input (llama.cpp graph_mtp): for every column t and stream s,
//   out[0:H, s, t]  = rmsnorm(embedding[:, t]) * enorm
//   out[H:2H, s, t] = rmsnorm(hidden[sH:(s+1)H, t]) * hnorm[sH:(s+1)H]
// embedding BF16 [H, T], hidden BF16 [S*H, T], enorm FP32 [H], hnorm FP32 [S*H] (multipliers as
// stored); out BF16 [2H, S, T].
void qwen4_mtp_pack(const Tensor& embedding, const Tensor& hidden, const Tensor& enorm,
                    const Tensor& hnorm, float eps, Tensor& out, cudaStream_t stream);

// Before a call that writes sequence b's PLE state at destination[b] from source[b]: copies the
// convolution and token history of each sequence whose slots differ. Device I32 [B] slots. `keep`:
// source[b] also goes to round_slots, row b.
void qwen4_ple_move_slots(Qwen4RuntimeState& state, const std::int32_t* source,
                          const std::int32_t* destination, std::int32_t sequences,
                          cudaStream_t stream, bool keep = false);

// Row b's slot as its round found it (round_slots) back into destination[b], device I32 [B].
// Publish the token and trunk tail history for live rows in that same launch.
void qwen4_return_slots(Qwen4RuntimeState& state, const std::int32_t* destination,
                        const Tensor& rows, std::int32_t sequences, cudaStream_t stream);

// After a plain call of `rows` rows a sequence: the token history of slot slots[b] (device I32
// [B]) becomes its last two tokens, tokens[t + rows * b] (device I32), older entries shifting in
// where rows < 2.
void qwen4_ple_advance_tokens(Qwen4RuntimeState& state, const std::int32_t* tokens,
                              std::int32_t rows, std::int32_t sequences, const std::int32_t* slots,
                              cudaStream_t stream);

// The state, history and column-count selectors for up to eight pieces.
// Each pointed-to scalar is a separate I32 allocated in the prompt's workspace.
struct Qwen4PieceWords {
    struct Word {
        std::int32_t* address;
        std::int32_t value;
    };

    Word words[24];
};

void qwen4_write_piece_words(const Qwen4PieceWords& pack, int count, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::execution
