#pragma once

// The Qwen4 (GGUF qwen4exp) PLE / engram Ops of the n-gram embedding layer (llama.cpp
// src/models/qwen4exp.cpp: llm_graph_input_qwen4exp_ple::set_input, build_inp_ple, build_ple).
// Each states its mathematics per token column; tests/ops/test_qwen4_ple.cpp ports the reference
// verbatim (the hash) and evaluates the rest in FP64 from the represented inputs.
//
// One PLE layer of a step is, in order:
//   qwen4_ple_embed     token n-grams -> 16 table rows -> emb [H, N]          (one launch)
//   linear              key = ple_key emb [4H, N], value = ple_value emb [H, N] (BF16
//                       weights through ops::linear; one [5H, H] call when the two weights
//                       are stored as one parent, key rows first)
//   qwen4_ple_post      gate, norms, dilated causal conv, SiLU, residual add
//   qwen4_ple_commit    speculative rounds only: the accepted branch into the conv state
//
// Columns: N = T * B, column j = b * T + t (B sequences of T rows each, as llama.cpp's equal-length
// ubatch and the verify rows lay them out).

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::ops {

/// The n-gram size the Ops carry (llama.cpp ple.ngram_size; Qwen4 publishes 3).
inline constexpr std::int32_t kQwen4PleMaxNgram = 3;
/// The most table rows a column gathers: (ngram - 1) * heads_per_ngram (Qwen4: 2 * 8).
inline constexpr std::int32_t kQwen4PleMaxHeads = 16;
/// The most values a table row holds (embedding_length_per_layer_input: Qwen4-35B-A3B 128,
/// Qwen3.8-Flash-Next 160; a multiple of 32).
inline constexpr std::int32_t kQwen4PleMaxDim = 512;
/// The hyper-connection streams of the residual the layer adds into (its hidden width H: 2048 in
/// Qwen4-35B-A3B, 2560 in Qwen3.8-Flash-Next, a multiple of 256, read from the value's rows).
inline constexpr std::int32_t kQwen4PleStreams = 4;
/// The conv: kernel 4, dilation = ngram = 3, so each sequence keeps the last 9 conv inputs.
inline constexpr std::int32_t kQwen4PleConvKernel   = 4;
inline constexpr std::int32_t kQwen4PleConvDilation = 3;
inline constexpr std::int32_t kQwen4PleConvHistory  = 9;
/// The most rows of one sequence a call with parent indices (a speculative round) takes.
inline constexpr std::int32_t kQwen4PleMaxRoundRows = 64;

/**
 * The hash constants (GGUF qwen4exp.ple.*). heads() = (ngram - 1) * heads_per_ngram <=
 * kQwen4PleMaxHeads; 2 <= ngram <= kQwen4PleMaxNgram; head_offsets[h] + head_vocab[h] < 2^31.
 */
struct Qwen4PleHash {
    std::int32_t ngram           = 3;
    std::int32_t heads_per_ngram = 8;
    std::int32_t eos             = 0; // ple.eos_token_id
    std::uint64_t multipliers[kQwen4PleMaxNgram]{};
    std::uint32_t head_offsets[kQwen4PleMaxHeads]{};
    std::uint32_t head_vocab[kQwen4PleMaxHeads]{};

    [[nodiscard]] constexpr std::int32_t heads() const { return (ngram - 1) * heads_per_ngram; }
};

/**
 * The rows of one column (llama.cpp set_input, verbatim). With context[0] the column's own token
 * and context[s] the token s positions back (s = 1 .. ngram-1; any negative value: no token, as
 * before the sequence start or a cell the cache no longer holds):
 *
 *   ctx[0] = context[0]
 *   ctx[s] = eos                      once context[s'] < 0 or context[s'] == eos for some s' <= s
 *          = context[s]               otherwise
 *   mixed_n = XOR_{i<n} (uint64(ctx[i]) * multipliers[i])          (uint64 wrap), n = 2..ngram
 *   rows[(n-2) * heads_per_ngram + g] = mixed_n % head_vocab[h] + head_offsets[h]
 *
 * The column's own EOS does not cut its context. The caller maps a position whose input is an
 * embedding (an image) to the image token id (ple.image_token_id, or eos where the file has none),
 * as the reference stores ple_embd_token in the cell; that holds for the predecessors too.
 * Host form: the reference of the device Ops and the rows of a host-side gather.
 */
// The host buffers cover consecutive columns, each with ngram inputs and heads() output rows.
void qwen4_ple_hash_rows(const Qwen4PleHash& hash, const std::int32_t* context, std::int32_t* rows,
                         std::int32_t columns = 1);

/**
 * Where a call finds its columns' n-gram contexts. Exactly one form is set.
 *
 * Context form (`context` non-null): device I32 [ngram, N], the host-built context of each column
 * (context[s + ngram * j], s as in qwen4_ple_hash_rows).
 *
 * Chain form (`tokens` non-null), for rows whose tokens exist only on the device (an in-graph
 * draft chain or tree): tokens device I32 [T, B], the rows' own tokens; parents device I32 [T, B]
 * or null, row t's predecessor within its sequence (null: t - 1; -1: the round's root, before row
 * 0); history device I32 [ngram - 1, Slots], history[e - 1 + (ngram - 1) * slot] the token e
 * positions before the root (-1: none); slots device I32 [B] or null (b). The predecessor s steps
 * back walks the parents; a walk that leaves the round after i steps reads history at e = s - i.
 * A parent index is < its row.
 */
struct Qwen4PleTokens {
    const std::int32_t* context    = nullptr;
    const std::int32_t* tokens     = nullptr;
    const std::int32_t* parents    = nullptr;
    const std::int32_t* history    = nullptr;
    const std::int32_t* slots      = nullptr;
    std::int32_t rows_per_sequence = 0; // T (chain form)
    std::int32_t sequences         = 0; // B (chain form)
};

/**
 * Op: the table rows of every column, device I32 [heads, N] (rows[h + heads * j]), from either
 * token form; the same value as qwen4_ple_hash_rows on each column's context.
 */
void qwen4_ple_rows(const Qwen4PleHash& hash, const Qwen4PleTokens& tokens, std::int32_t columns,
                    Tensor& rows, cudaStream_t stream);

/**
 * Op: gather and dequantize (llama.cpp build_inp_ple):
 *
 *   out[h * D + d, j] = scale * dequant(table)[rows[h + heads * j], d]
 *
 * rows: device I32 [heads, N] with every row in [0, table.n). table: logical [n, D] in
 * GGML_IQ4_NL or GGML_Q5_1 (GgmlPlanes), Q8_G32_FP16 (RowSplit, ggml Q8_0's values) or BF16
 * (Contiguous); its planes may be device memory or mapped pinned host memory
 * (cudaHostGetDevicePointer), which the kernel reads directly. dequant is ggml's (IQ4_NL
 * d * kvalues_iq4nl[q]; Q5_1 q * d + m; Q8 q * d), in FP32, times `scale` (the table's
 * per_layer_token_embd.scale, 1 where absent). out: contiguous BF16 or FP32 [heads * D, N], one
 * rounding of the FP32 product. Graph-capturable; no workspace, no state.
 */
void qwen4_ple_gather(const Tensor& rows, const Weight& table, float scale, Tensor& out,
                      cudaStream_t stream);

/// Dequantize the first N * heads rows of a staged table in order, applying
/// scale. The table formats match qwen4_ple_gather. Output is contiguous,
/// 16-byte aligned BF16 [heads * D, N]. No row index array is needed.
void qwen4_ple_gather_staged(const Weight& table, std::int32_t heads, float scale, Tensor& out,
                             cudaStream_t stream);

/// Op: qwen4_ple_rows followed by qwen4_ple_gather in one launch (the rows are not stored).
/// Pass resident only for a table known to be in device memory.
void qwen4_ple_embed(const Qwen4PleHash& hash, const Qwen4PleTokens& tokens, std::int32_t columns,
                     const Weight& table, float scale, Tensor& out, cudaStream_t stream,
                     bool resident = false);

/**
 * The PLE layer's own weights: norm_key, norm_query, norm_conv contiguous FP32 [H, 4] (the
 * GGUF's [4H] vectors), conv contiguous FP32 [4, 4H] (ple_conv1d; conv[k + 4 c]; the GGUF's F16
 * values widened exactly). eps: attention.layer_norm_rms_epsilon.
 */
struct Qwen4PleWeights {
    Tensor norm_key;
    Tensor norm_query;
    Tensor norm_conv;
    Tensor conv;
    float eps = 1e-6F;
};

/// A packed call with intermediate capture points. Each row has one
/// original history and up to two extra snapshots. The first pointer is
/// both input and first output. All outputs are disjoint [4H,9] planes.
/// Ends are relative to the row's start, in increasing order.
struct Qwen4PleCuts {
    struct Row {
        float* history[3];
        int end[3];
        int begin, count;
    };

    Row rows[8];
    int count;
};

/**
 * Each sequence's conv history: the FP32 [4H, 9] plane (channel fastest; column i holds the conv
 * input 9 - i rows before the next row, i = 8 the latest) at data + slot * slot_stride, slot =
 * slots[b] (device I32 [B]; null: b). Planes of distinct sequences are disjoint. Zero at a
 * sequence start (llama.cpp clears a recurrent row).
 */
struct Qwen4PleConvState {
    float* data               = nullptr;
    std::int64_t slot_stride  = 0; // floats
    const std::int32_t* slots = nullptr;
    // Plain post only. For a packed H=2048 capture call (B=1, 1..127 columns per
    // piece), use the supplied host descriptors in place of data and omit slots.
    const Qwen4PleCuts* cuts = nullptr;
};

/**
 * A speculative round's rows (both null: plain call). With normalized set, null parents
 * describe a linear chain (predecessor t - 1). Explicit parents: device I32 [T, B], row t's
 * parent within its sequence (-1: the root, whose predecessor is the committed state; a parent
 * index is < its row), T <= kQwen4PleMaxRoundRows. normalized: device FP32 [4H, N], receives
 * every row's conv input u (below) for qwen4_ple_commit. A call with a round reads the conv state
 * and leaves it unchanged.
 */
struct Qwen4PleRound {
    const std::int32_t* parents = nullptr;
    float* normalized           = nullptr;
};

/// FP32 scratch of qwen4_ple_post at N columns of hidden width H (H / 4 N bytes: 512 N at H 2048).
[[nodiscard]] std::size_t qwen4_ple_post_workspace_bytes(std::int32_t columns, std::int32_t hidden);

/// A complete prompt in a joint post call and the beginning of its
/// independent nine-plane history. Counts are in packed column order.
struct Qwen4PlePrompt {
    float* history;
    std::int32_t columns;
};

/**
 * Op: the PLE layer after its two projections (llama.cpp build_ple), per column j and stream s:
 *
 *   n(x)      = x / sqrt(mean_c x[c]^2 + eps) over the stream's H values
 *   key_s     = n(key[s*H .. +H, j]) * norm_key[:, s]
 *   query_s   = n(residual_in[:, s, j]) * norm_query[:, s]
 *   a_s       = (key_s . query_s) / sqrt(H)
 *   gate_s    = sigmoid(sign(a_s) * sqrt(max(|a_s|, 1e-6)))           (sign(0) = 0)
 *   gated_s   = value[:, j] * gate_s
 *   u[c, j]   = n(gated_s)[c'] * norm_conv[c', s]                      (c = s * H + c')
 *   y[c, j]   = SiLU(sum_{k<4} conv[k, c] * u[c, anc(j, 3 * (3 - k))])
 *   residual_out[:, s, j] = residual_in[:, s, j] + gated_s + y[s*H .., j]
 *
 * anc(j, 0) = j; anc(j, d) is the row d steps back along the sequence (t - d), or with a round
 * along its parents; a walk that leaves the call's rows after i steps reads the conv state's
 * column 9 - (d - i). Without a round the call then replaces each state with the last nine u of
 * (state ++ its T rows), so prefill in chunks equals prefill in one call.
 *
 * key: BF16 [4H, N], value BF16 [H, N], each element-contiguous along dimension 0 with any
 * 16-byte-aligned column stride (row views of one [10240, N] projection output). residual_in,
 * residual_out: contiguous FP32 [H, 4, N], the same storage or disjoint. workspace: FP32
 * qwen4_ple_post_workspace_bytes(N). T >= 1, B >= 1. FP32 arithmetic; residual_out is FP32.
 * CUDA-graph capturable, no host synchronization. With prompts, use
 * B = 1, T = sum(columns), H of 2048 or 2560 and a plain round. The
 * 4..8 segments have 1..127 columns each and disjoint histories
 * addressed by prompts instead of state. Two regular launches.
 */
void qwen4_ple_post(const Tensor& key, const Tensor& value, const Tensor& residual_in,
                    Tensor& residual_out, const Qwen4PleWeights& weights,
                    const Qwen4PleConvState& state, const Qwen4PleRound& round,
                    std::int32_t rows_per_sequence, std::int32_t sequences, const Tensor& workspace,
                    cudaStream_t stream, std::span<const Qwen4PlePrompt> prompts = {});

/**
 * Op: commit a speculative round's accepted branch. tips: device I32 [B], the last accepted row of
 * each sequence (-1: none accepted; that sequence's state stays). For tip >= 0 the state becomes
 * the nine u along the branch ending at the tip: column 8 - d = normalized[:, anc(tip, d)], or the
 * old column 9 - (d - i) where the walk leaves the round after i steps (null parents: a chain with
 * predecessor t - 1). normalized: FP32 [4H, T, B] from qwen4_ple_post's round. With `history`
 * non-null (the chain form's token history, I32 [ngram - 1, Slots], the same slots) and `tokens`
 * (I32 [T, B]) the token history moves along the same branch: entry e - 1 = tokens[anc(tip, e -
 * 1)], or the old entry where the walk leaves the round.
 */
void qwen4_ple_commit(const Qwen4PleConvState& state, const Tensor& normalized,
                      const std::int32_t* parents, const std::int32_t* tips,
                      std::int32_t rows_per_sequence, std::int32_t sequences,
                      const std::int32_t* tokens, std::int32_t* history,
                      std::int32_t history_entries, cudaStream_t stream);

} // namespace ninferno::ops
