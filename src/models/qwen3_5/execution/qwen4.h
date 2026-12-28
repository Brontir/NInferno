#pragma once

// Qwen4's execution pieces beside the Qwen 3.5 TextContext (docs/maintainer/qwen4-model.md): the
// per-sequence PLE state the program binds, and the small kernels its layer loop needs that no Op
// covers (the GatedDeltaNet control without Qwen 3.5's fused input norm, the PLE slot moves).

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace ninferno::models::qwen3_5::execution {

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
    // I32 [32, 8]: parent t - 1 of row t (-1 for row 0) for every sequence, the linear chains of
    // a verify round.
    Tensor chain_parents;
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
    // keys BF16 [128, columns, layers], the PLE convolution inputs FP32 [S*H, columns], and the
    // rows a sequence commits I32 [8].
    Tensor round_index_keys;
    Tensor round_ple_inputs;
    Tensor round_committed;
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

// Binds the history plane (conv_rows PLE rows, then the aux row) and allocates the working token
// history for its slots and the QSA tails of trunk_layers + mtp_layers layers over table_rows KV
// table rows (again whenever the plane or the geometry differs from the bound one).
void qwen4_bind_state(Qwen4RuntimeState& state, const Tensor& plane, std::int32_t conv_rows,
                      std::int32_t trunk_layers, std::int32_t mtp_layers, std::int32_t table_rows);

// Before a call: each sequence's working token history (at slots[b]) and its trunk QSA tails (at
// KV row rows[b]) from the aux row of slot slots[b]. After a call that committed: back into that
// aux row; `axes` is the call's RoPE axes (a one-axis position stands for all three). Device I32
// [B] slots and rows. `mtp`: the MTP block's tail alone, at its own KV rows.
void qwen4_state_load(Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                      std::int32_t sequences, cudaStream_t stream, bool mtp = false);
void qwen4_state_store(Qwen4RuntimeState& state, const std::int32_t* slots, const Tensor& rows,
                       std::int32_t sequences, std::int32_t axes, cudaStream_t stream,
                       bool mtp = false);

// g[h, t] = -exp(a_log[h]) softplus(alpha[h, t] + dt_bias[h]), beta[h, t] = sigmoid(beta_in[h, t])
// from the control projection ba BF16 [2 heads, T] (beta rows, then alpha rows); FP32 outputs.
void qwen4_gdn_gating(const Tensor& ba, const Tensor& a_log, const Tensor& dt_bias, Tensor& g,
                      Tensor& beta, cudaStream_t stream);

// out[k, t] = BF16_RNE(residual[k, t]): the FP32 residual as the BF16 hidden the program carries.
void qwen4_residual_to_bf16(const Tensor& residual, Tensor& out, cudaStream_t stream);

// The MTP block's eh_proj input (llama.cpp graph_mtp): for every column t and stream s,
//   out[0:H, s, t]  = rmsnorm(embedding[:, t]) * enorm
//   out[H:2H, s, t] = rmsnorm(hidden[sH:(s+1)H, t]) * hnorm[sH:(s+1)H]
// embedding BF16 [H, T], hidden BF16 [S*H, T], enorm FP32 [H], hnorm FP32 [S*H] (multipliers as
// stored); out BF16 [2H, S, T].
void qwen4_mtp_pack(const Tensor& embedding, const Tensor& hidden, const Tensor& enorm,
                    const Tensor& hnorm, float eps, Tensor& out, cudaStream_t stream);

// parents[t, b] = t - 1: the linear draft chain of every sequence (device I32 [W, B]).
void qwen4_fill_chain_parents(Tensor& parents, cudaStream_t stream);

// committed[b] = accepted[b] + 1: the rows of a verify round that commit (the anchor and its
// accepted drafts).
void qwen4_round_committed(const Tensor& accepted, Tensor& committed, cudaStream_t stream);

// Before a call that writes sequence b's PLE state at destination[b] from source[b]: copies the
// convolution and token history of each sequence whose slots differ. Device I32 [B] slots.
void qwen4_ple_move_slots(Qwen4RuntimeState& state, const std::int32_t* source,
                          const std::int32_t* destination, std::int32_t sequences,
                          cudaStream_t stream);

// A prefill chunk uses a host-known slot and the final two context IDs.
void qwen4_prefill_state_load(Qwen4RuntimeState& state, std::int32_t slot, const Tensor& rows,
                              cudaStream_t stream);
void qwen4_prefill_state_store(Qwen4RuntimeState& state, std::int32_t slot, const Tensor& rows,
                               std::int32_t axes, std::int32_t last, std::int32_t prev,
                               cudaStream_t stream);

// Copy each slot to its destination and restore decode metadata directly
// from its source. Distinct destinations cannot alias other sources.
void qwen4_decode_state_load(Qwen4RuntimeState& state, const std::int32_t* source,
                             const std::int32_t* destination, const Tensor& rows,
                             std::int32_t sequences, cudaStream_t stream);

// A plain decode advances the two-token history at each slot before storing the
// trunk state. tokens: one device I32 per sequence.
void qwen4_decode_state_store(Qwen4RuntimeState& state, const std::int32_t* slots,
                              const Tensor& rows, std::int32_t sequences, std::int32_t axes,
                              const std::int32_t* tokens, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::execution
