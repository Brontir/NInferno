#pragma once

// The Qwen4 family's hyper-connection Ops (llama.cpp src/models/qwen4exp.cpp: build_hc_mix,
// build_hc_combine and the wide residual's initialisation). Each states its
// mathematics per token column t; tests/ops/test_qwen4_hc.cpp evaluates it in FP64 from the
// represented inputs.
//
// The residual is S = 4 parallel streams of H values, FP32 [S*H, T]: stream s of column t is
// R[s*H .. s*H + H - 1, t] (llama.cpp's [n_embd, hc, T]). Every sublayer (40 trunk layers x
// attention and FFN, the MTP block's two) reads it through a mix and writes back through a
// combine; the head mix (and the MTP head's) is the mix without the inject rows, and is the model's
// output norm.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninferno/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::ops {

/// The residual's streams (hyper_connection.count) and the mix's low rank (low_rank).
inline constexpr std::int32_t kQwen4HcStreams = 4;
inline constexpr std::int32_t kQwen4HcRank    = 256;
/// The columns a pass of the fused decode / verify kernels takes; wider calls have tiles of their
/// own.
inline constexpr std::int32_t kQwen4HcFusedMaxTokens = 16;

/**
 * What the mix does to the residual before it mixes (the update the previous step owes):
 *
 *   Combine  R'[sH + c, t] = R[sH + c, t] + 2 sigmoid(inject[s, t]) * block_out[c, t]
 *            (build_hc_combine of the previous sublayer, its block output and inject)
 *   Init     R'[sH + c, t] = block_out[c, t]          (the embedding, copied to every stream)
 *   Widen    R'[k, t]      = block_out[k, t]           (a BF16 [S*H, T] residual: MTP eh_proj)
 *   Plain    R'            = R                         (already updated, e.g. by the PLE)
 *
 * residual: FP32 [S*H, T] (Combine, Plain), or for Combine FP16 (kQwen4HcHalfUnit); block_out:
 * BF16 [H, T] (Combine, Init) or BF16 [S*H, T] (Widen); inject: FP32 [S, T] (Combine). Unused
 * tensors may be empty.
 */
enum class Qwen4HcEntry : std::uint8_t { Combine, Init, Widen, Plain };

struct Qwen4HcEntryInputs {
    Qwen4HcEntry kind = Qwen4HcEntry::Combine;
    Tensor residual;
    Tensor block_out;
    Tensor inject;
};

/**
 * One mix's parameters. gamma: FP32 [S*H], already 1 + w (the converter folds it; hc_*_norm).
 * up: [S*H, R] (hc_*_up), R the low rank (256 in Qwen4-35B-A3B, 320 in Qwen3.8-Flash-Next).
 * down: [R + J, S*H] with J = 4 inject rows (a sublayer's hc_*_down_inject: the R low-rank rows,
 * then the 4 inject rows) or J = 0 (a head's hc_head_down, or a sublayer whose inject rows are
 * `inject`). inject: empty, or FP32 [S, S*H], the inject rows stored apart from down
 * (Qwen3.8-Flash-Next's F32 hc_*_inject beside a Q8_0 hc_*_down). The formats of down and up:
 * GGUF Q8_0 (q8_g32_fp16 RowSplit), Q4_K and Q5_K (GgmlBlocks), Q6_K (GgmlPlanes) and BF16
 * (Contiguous), as unsloth's quantizations ship them; down and up may differ. The fused and the
 * int8 kernels take R = 256 with merged inject rows; other weights take the unfused form at any
 * width.
 */
struct Qwen4HcMixWeights {
    Tensor gamma;
    Weight down;
    Weight up;
    Tensor inject;
};

/// An FP16 residual holds its values over this. Two to the 20th fits, and a value of a thousandth
/// still has all eleven bits.
inline constexpr float kQwen4HcHalfUnit = 16.0F;

/// Whether a mix may take and give its residual in FP16, half the bytes: a prompt's Combine in the
/// int8 form, whose int8 activations round it far coarser. Every mix of the pass has to.
[[nodiscard]] bool qwen4_hc_half_residual(const Qwen4HcMixWeights& weights, LinearPolicy policy);

/// residual: FP32 [S*H, T], or FP16 (qwen4_hc_half_residual); mixed: BF16 [H, T]; inject: FP32 [S,
/// T] when down has inject rows, else empty.
struct Qwen4HcMixOutputs {
    Tensor residual;
    Tensor mixed;
    Tensor inject;
};

/**
 * Op: hyper-connection mix (build_hc_mix after the entry update), per column t:
 *
 *   R'                                       the entry update (Qwen4HcEntry)
 *   xn[sH + c]   = R'[sH + c] / sqrt(mean_c' R'[sH + c']^2 + eps) * gamma[sH + c]
 *   y[n]         = (1/S) sum_k down[n, k] xn[k]                   n < 256 + J
 *   lo[n]        = silu(y[n])                                     n < 256
 *   inject[j]    = y[256 + j]                                     j < J
 *   gate[k]      = sum_n up[k, n] lo[n]                           k < S*H
 *   mixed[c]     = (1/S) sum_s xn[sH + c] sigmoid(gate[sH + c])   c < H
 *
 * and out.residual = R' (the residual the block's combine then adds to, and for the head mix
 * after the last layer the MTP head's h). H = mixed.ne[0] (a multiple of 512), T = mixed.ne[1].
 *
 * Three forms, by the profile, the width and the board. The fused one: the entry update, the
 * grouped norm and the down projection with its SiLU (each CTA recomputes its slice of the norm,
 * the four 1/rms factors multiply the per-stream partial sums, the slices are summed in a fixed
 * order), then the up projection with the gate, the norm and the stream mean in its epilogue.
 * Everything is FP32 up to the BF16 mixed. The int8 one: the same split, with gamma R' rounded to
 * int8 and lo to two (16 bits), a scale a group of 32 values, or either to BF16 where it meets BF16
 * weights. Of either form a column's bytes do not depend on the width. The unfused one: the entry
 * update and norm (xn rounded to BF16), linear() for down and up (BF16 outputs), and the
 * elementwise SiLU and gate-mix kernels.
 *
 * Where the policy allows A8 or both projections are BF16, down is Q8_0 or BF16 and the board's
 * tensor cores take the formats, every call takes the int8 form, a prompt's and a round's. The
 * invariant route profile (ops/prefill_routes.h) has one form for every call too, the fused but on
 * Turing. The others go by width: decode and verify calls take the fused form, wider ones the
 * unfused.
 *
 * Aliasing: out.residual equals entry.residual exactly in Plain (nothing is written), and is
 * disjoint from it otherwise (ping-pong buffers; the decode kernels read R while others write
 * R'). out.inject is disjoint from entry.inject. out.mixed may be entry.block_out itself, but not
 * overlap it otherwise: the int8 form reads block_out in both of its passes, a channel of a column
 * the second time right before it writes that channel of mixed. `policy` is the projections'.
 * `workspace` provides qwen4_hc_mix_workspace_bytes of call-scoped storage; the decode form takes
 * its ticket from the arena's ticket page (arena_tickets::kQwen4Hc) or zeroes one in its workspace.
 */
[[nodiscard]] std::size_t qwen4_hc_mix_workspace_bytes(std::int32_t hidden,
                                                       const Qwen4HcMixWeights& weights,
                                                       LinearPolicy policy,
                                                       std::int32_t max_tokens);

void qwen4_hc_mix(const Qwen4HcEntryInputs& entry, const Qwen4HcMixWeights& weights, float eps,
                  LinearPolicy policy, Qwen4HcMixOutputs& out, WorkspaceArena& workspace,
                  cudaStream_t stream);

/// The Q8 prompt head, FP16 Combine over four streams of 2,048 elements.
/// Write only the requested 1..8 columns in hidden [2048,T] and every
/// column in carried [8192,T]. Both are disjoint BF16 outputs. Requires
/// 512..4096 tokens and the full-width mix workspace.
void qwen4_hc_terminal_mix(const Qwen4HcEntryInputs& entry, const Qwen4HcMixWeights& weights,
                           float eps, LinearPolicy policy, std::span<const std::int32_t> columns,
                           Tensor& hidden, Tensor& carried, WorkspaceArena& workspace,
                           cudaStream_t stream);

/**
 * Op: combine alone (build_hc_combine), for a residual update no mix follows directly (the one
 * before the PLE of layer 1):
 *
 *   out[sH + c, t] = residual[sH + c, t] + 2 sigmoid(inject[s, t]) * block_out[c, t]
 *
 * residual, out: FP32 [S*H, T] (out may alias residual exactly); block_out: BF16 [H, T]; inject:
 * FP32 [S, T].
 */
void qwen4_hc_combine(const Tensor& residual, const Tensor& block_out, const Tensor& inject,
                      Tensor& out, cudaStream_t stream);

/// Combine directly to BF16 [4H, T] for a carried residual. Inputs
/// match qwen4_hc_combine. Output must be disjoint from all inputs.
void qwen4_hc_combine_bf16(const Tensor& residual, const Tensor& block_out, const Tensor& inject,
                           Tensor& out, cudaStream_t stream);

/**
 * Op: grouped RMSNorm of the residual (the MTP block's hnorm on h):
 *
 *   out[sH + c, t] = residual[sH + c, t] / sqrt(mean_c' residual[sH + c', t]^2 + eps)
 *                    * weight[sH + c]
 *
 * residual: FP32 [S*H, T]; weight: FP32 [S*H]; out: BF16 [S*H, T]. H a multiple of 512.
 */
void qwen4_hc_group_rmsnorm(const Tensor& residual, const Tensor& weight, float eps, Tensor& out,
                            cudaStream_t stream);

} // namespace ninferno::ops
