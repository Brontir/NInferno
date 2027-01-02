#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninferno/ops/gated_rmsnorm.h" // GateActivation

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::ops {

/**
 * Returns the transient arena capacity required by gated_delta_net for the given geometry. It is
 * zero when the private implementation requires no transient storage. The state/head dimension is
 * fixed at 128; `value_heads` must be at least `qk_heads` and divisible by it. The query covers
 * every T in the inclusive interval and throws for an invalid profile or interval.
 */
[[nodiscard]] std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t qk_heads,
                                                                   std::int32_t value_heads,
                                                                   std::int32_t min_tokens,
                                                                   std::int32_t max_tokens);

/**
 * Applies the Gated DeltaNet recurrence independently for each value head h. Let
 * G=value_heads/qk_heads; its Q/K head is qh=floor(h/G). Starting from S_h, for t in increasing
 * order:
 *
 *   alpha       = exp(g[h,t])
 *   delta       = beta[h,t] * (v[:,h,t] - alpha * S_h * k[:,qh,t])
 *   S_h         = alpha * S_h + outer(delta, k[:,qh,t])
 *   ideal[:,h,t] = scale * S_h * q[:,qh,t].
 *
 * Shapes/dtypes are contiguous q/k BF16 [128,Hqk,T], v/out BF16 [128,Hv,T], g/beta FP32 [Hv,T],
 * and state FP32 [128,128,Hv], where Hqk>=1, Hv>=Hqk, and Hv%Hqk==0. `scale` is 1/sqrt(128). When
 * `normalize_qk` is true, the recurrent implementation consumes raw q/k and applies
 * x / sqrt(sum(x^2) + 1e-6) independently to every 128-element row before using it. When false,
 * q/k are consumed as supplied. The oracle evaluates the complete recurrence and `ideal` naively
 * in FP64 from the represented inputs and FP32 initial state. The BF16 out is promoted and
 * compared directly with that result; output storage rounding belongs to the Op's numerical
 * criterion, not the oracle. The chunked route fuses normalization into preparation and stores
 * one private BF16 Q/K packet per Q/K head. FP32 control matrices and residuals feed native TF32
 * products; readout and state updates use BF16 MMA operands with FP32 accumulators. The master
 * state is FP32 within a chunk; a BF16 or FP16 state is rounded to its storage at every chunk end.
 * Scratch capacity is independent of normalize_qk.
 * The chunked route cuts a call into 16-token chunks from its first token, so its bytes depend on
 * where calls start: a split of one call in two is byte-equal only at a multiple of 16 tokens, and
 * there with every state storage.
 * Under the invariant route profile (ScopedInvariantRoutes, --activations exact) every call, of
 * any T, takes the recurrent kernel instead: one transition per token, the one decode and verify
 * use, so a split anywhere and a call per token give the same outputs and state; it needs no
 * workspace.
 * `execution` supplies the stream and physical SM count for launch decomposition.
 * Inputs and out do not overlap state or one another. `ws` supplies transient storage reported by
 * gated_delta_net_workspace_capacity_bytes; scratch is scoped to the call. T may be any positive
 * value.
 *
 * This overload reads and writes the same `ssm_state`, publishing the state after all T tokens.
 */
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     Tensor& ssm_state, Tensor& out, DeviceExecutionView execution);

/**
 * Distinct-state form of the same recurrence. `ssm_state_out` receives the final state;
 * `ssm_state_in` and `ssm_state_out` may be disjoint or exactly the same storage. No other
 * arguments may overlap either state.
 */
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     DeviceExecutionView execution);

/**
 * One-token update for B independent state-pool slots. q/k are contiguous BF16 [128,Hqk,1,B],
 * v/out are BF16 [128,Hv,1,B], g/beta are FP32 [Hv,1,B], `ssm_states` is contiguous FP32
 * [128,128,Hv,Slots], and both selector tensors are contiguous device I32 [B]. B is in [1,8].
 * Row b reads source_state_slots[b] and publishes the transition to
 * destination_state_slots[b]; selectors may be equal for an in-place row. Destination slots are
 * distinct across active rows. This form uses no arena allocation.
 */
// state_loads_early false: the kernel before this call wrote the states it reads (another step
// of the same slots), so its state loads wait for that kernel (no programmatic early start).
void gated_delta_net_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, float scale,
                                  bool normalize_qk, Tensor& ssm_states,
                                  const Tensor& source_state_slots,
                                  const Tensor& destination_state_slots, Tensor& out,
                                  cudaStream_t stream, bool state_loads_early = true);

/**
 * Columns beside a row's chain: the side drafts of a speculative verify. Of a row's
 * valid_columns[b] columns the first chain_columns[b] are one text; every column after them holds
 * another token for a place of that text. `places`, I32 [T,B], gives each column's place, from any
 * origin; a side column's parent is the chain's column one place before it. A side column starts
 * from what its parent leaves behind, and nothing starts from a side column.
 */
struct GdnSideColumns {
    Tensor places;
    Tensor chain_columns; // I32 [B], each in [1, valid_columns[b]]
};

// A layer's transitions that the slots' states still owe (GdnOwedFolds, gdn_replay.h).
struct GdnOwedLayer {
    Tensor key;   // BF16 [128,Hq,W,P]: W columns for each of P places
    Tensor value; // BF16 [128,Hv,W,P]
    Tensor gate;  // FP32 [2,Hv,W,P]
    Tensor slots; // I32 [S]: a slot's columns | its place << 8, 0 where it owes nothing
};

/**
 * Op: gated_delta_net_mix_record
 *
 * What follows the input projection of a verify call's Gated DeltaNet layer, in one launch that
 * modifies no state but those that owe transitions: for B = 1..8 rows of T = 2..16 columns, or one
 * row of up to 64,
 *   - the width-four causal convolution of the projected rows and its SiLU, from the history in
 *     the row's slot, which give the queries, keys and values;
 *   - the normalized recurrence over them, from the state in the row's slot;
 *   - gated_rmsnorm of its output, gated_rmsnorm_regrouped where `groups` is over 0.
 *
 * valid_columns counts each row's columns in use, in [1,T]; empty: all of them. Of those the raw
 * k, v and {g,beta} are recorded bit for bit: with `projected` all that the fold (gdn_replay.h)
 * needs for the state after any of them. The records past them keep what they held, and `out`
 * there is the norm of zeros.
 *
 * A column's output is, bit for bit, the one of causal_conv1d_silu, gated_delta_net (a transition a
 * token, its route under the invariant profile) and gated_rmsnorm over its text alone: the row's
 * columns up to it, or, for one of `sides` (which needs valid_columns), the chain's up to its
 * parent and itself.
 *
 * The inputs, the state, the outputs and the scratch are pairwise non-overlapping.
 */
struct GdnMixRecord {
    Tensor projected;           // BF16 [C,T,B], the q, k and v rows: C = 256 Hq + 128 Hv
    Tensor conv_weight;         // BF16 [C,4]
    Tensor conv_states;         // BF16 [C,3,S]
    Tensor g, beta;             // FP32 [Hv,T,B]
    Tensor ssm_states;          // FP32, FP16 or BF16 [128,128,Hv,S]
    Tensor valid_columns;       // I32 [B], or empty: T of every row
    Tensor initial_state_slots; // I32 [B]
    const GdnSideColumns* sides = nullptr;
    // Where a row's slot owes transitions the call folds them first: it stores the state in the
    // slot, as the fold (gdn_replay.h) would have, and starts from it. Null: no slot does.
    const GdnOwedLayer* owed = nullptr;
    Tensor norm;                      // BF16 [128], the gated norm's weight
    Tensor gate;                      // BF16 [128,Hv,T,B], its z
    float scale               = 0.0F; // 1 / sqrt(128)
    float eps                 = 0.0F; // of the norm
    std::int32_t groups       = 0;
    GateActivation activation = GateActivation::Silu;

    Tensor key_record;   // BF16 [128,Hq,T,B]
    Tensor value_record; // BF16 [128,Hv,T,B]
    Tensor gate_record;  // FP32 [2,Hv,T,B]
    Tensor out;          // BF16 [128,Hv,T,B]

    // The call's own memory, a layer's q, k, v and recurrent output: contents undefined after it.
    Tensor query, key;       // BF16 [128,Hq,T,B]
    Tensor value, recurrent; // BF16 [128,Hv,T,B]
};

void gated_delta_net_mix_record(const GdnMixRecord& call, WorkspaceArena& workspace,
                                cudaStream_t stream);

// Expanded GDP rows. Q/K/V are BF16 [128,H,T], g and beta are FP32
// [H,T]. Q and K are normalized as for gated_delta_net(...,true,...).
struct GdpPlanes {
    const Tensor& q;
    const Tensor& k;
    const Tensor& v;
    const Tensor& g;
    const Tensor& beta;
    float scale;
};

// T=B*steps, with all B sequences of one step adjacent. Advance the
// selected distinct FP32 slots [128,128,H,S] in place. Publish only
// the last B columns of out [128,H,T]. Earlier columns are untouched.
// slots is I32 [B] with valid indices. All tensors are contiguous and
// disjoint. Unsupported calls return false without launching.
[[nodiscard]] bool try_gdp_decode(const GdpPlanes& in, Tensor& states, const Tensor& slots,
                                  Tensor& out, cudaStream_t stream);

// Row-major GDP prefill. As for decode, with consecutive expanded
// columns for each row and a readout on the last step of every token.
// Rows run in order, even when two rows select the same state slot.
// Return false without launching if this layout or route is unsupported.
[[nodiscard]] bool try_gdp_prefill(const GdpPlanes& in, Tensor& states, const Tensor& slots,
                                   int steps, Tensor& out, cudaStream_t stream);

// Read-only GDP verification. In this layout every sequence owns
// consecutive expanded columns. Publish the first value_dim rows of
// each head on the last step of each token only. No state is committed.
// Earlier output columns and padding are untouched. The selectors can
// repeat. Return false for unsupported calls or the chunked route.
[[nodiscard]] bool try_gdp_verify(const GdpPlanes& in, const Tensor& states, const Tensor& slots,
                                  int steps, int value_dim, Tensor& out, cudaStream_t stream);

// State-only GDP commit. K and V are BF16 [128,H,T], g and beta are
// FP32 [H,T]. Advance the normalized recurrent state [128,128,H] FP32
// without evaluating any queries. Input and output states may be
// identical or disjoint. Unsupported calls leave the destination untouched.
[[nodiscard]] bool try_gdp_commit(const Tensor& k, const Tensor& v, const Tensor& g,
                                  const Tensor& beta, const Tensor& source, Tensor& destination,
                                  cudaStream_t stream);

struct GdnPrompt {
    Tensor source;
    Tensor destination;
    std::int32_t end;
};

// One normalized prefill call per row on the supplied contiguous Q/K/V and gate planes.
// 'end' is the exclusive column in those planes. The rows have independent states and must
// have the same head counts and storage. The same disjointness rules as gated_delta_net
// apply. Returns false before launching if unsupported or without enough unused scratch.
[[nodiscard]] bool try_gated_delta_net_prompts(const Tensor& q, const Tensor& k, const Tensor& v,
                                               const Tensor& g, const Tensor& beta, float scale,
                                               std::span<const GdnPrompt> rows, WorkspaceArena& ws,
                                               Tensor& out, DeviceExecutionView execution);

} // namespace ninferno::ops
