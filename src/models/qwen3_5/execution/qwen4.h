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

// The PLE state of the sequences, by linear-state slot: the convolution history (the StateImage
// pool's history plane, FP32 [8192, 9, slots]) and the n-gram token history (I32 [2, slots]:
// entry e - 1 the token e positions before the next one, -1 none). Bound once by the program
// (qwen4_bind_state) before any capture; process-wide, as one program serves a process.
struct Qwen4RuntimeState {
    Tensor conv_history;
    Tensor token_history;
    // I32 [32, 8]: parent t - 1 of row t (-1 for row 0) for every sequence, the linear chains of
    // a verify round.
    Tensor chain_parents;
    // I32 [32]: ones (every row of a plain decode commits).
    Tensor ones;
    DeviceBuffer storage;
    // The QSA tails (ninferno/ops/qwen4_qsa.h), one per QSA layer (the trunk's, then the MTP
    // block's) a KV table row: the open pool's raw keys BF16 [128, 4, rows] and the RoPE position
    // of its first member I32 [3, rows].
    std::vector<Tensor> tail_keys;
    std::vector<Tensor> tail_positions;
    DeviceBuffer tail_storage;
    // A verify round's state its commit reads after the acceptance: the QSA layers' raw indexer
    // keys BF16 [128, columns, layers], the PLE convolution inputs FP32 [S*H, columns], and the
    // rows a sequence commits I32 [8].
    Tensor round_index_keys;
    Tensor round_ple_inputs;
    Tensor round_committed;
    DeviceBuffer round_storage;
};

[[nodiscard]] Qwen4RuntimeState& qwen4_runtime_state();

// The verify round's raw-key store as [128, columns, layers] (Qwen4RuntimeState::round_index_keys).
[[nodiscard]] Tensor qwen4_round_index_keys(std::int32_t columns, std::int32_t layers);

// Whether this build has the QSA Ops (until then Qwen4 attends densely).
[[nodiscard]] bool qwen4_qsa_available() noexcept;

// Binds the history plane and allocates the token history for its slots and the QSA tails of
// `qsa_layers` layers over `table_rows` KV table rows (idempotent per plane).
void qwen4_bind_state(const Tensor& conv_history, std::int32_t qsa_layers, std::int32_t table_rows);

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
void qwen4_ple_move_slots(const std::int32_t* source, const std::int32_t* destination,
                          std::int32_t sequences, cudaStream_t stream);

// After a plain call of `rows` rows a sequence: the token history of slot slots[b] (device I32
// [B]) becomes its last two tokens, tokens[t + rows * b] (device I32), older entries shifting in
// where rows < 2.
void qwen4_ple_advance_tokens(const std::int32_t* tokens, std::int32_t rows, std::int32_t sequences,
                              const std::int32_t* slots, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::execution
