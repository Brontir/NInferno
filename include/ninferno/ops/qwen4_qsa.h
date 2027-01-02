#pragma once

// Qwen4 sparse attention (QSA): the lightning indexer over pooled keys, the per-row top-512
// pool selection and attention over the selected keys (docs/maintainer/qwen4-qsa.md). Each Op
// states its mathematics per row; the FP64 oracle is tests/ops/qwen4_qsa_oracle.h.
//
// Rows. A call serves B sequences of W rows each, [W, B] columns. positions is device I32 [W, B]:
// the cache ordinals (ranks) of the rows, sequential per sequence, so row i of sequence b has rank
// r = positions[0, b] + i and positions[0, b] = L_b is the number of committed tokens before the
// call. rope_positions is device I32 [W, B, A] (A = 1: text, A = 3: M-RoPE axes; element
// (i, b, a) at (a * B + b) * W + i). valid_columns is device I32 [B] (V_b live rows, a prefix) or
// an empty Tensor (every row live). table_rows is device I32 [B]: the KV block-table row and the
// tail row of each sequence. Rows i >= V_b are inert: they read nothing, write no state and their
// outputs are zero.

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninferno/ops/softmax_attention.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::ops {

inline constexpr std::int32_t kQwen4QsaIndexDim     = 128; // indexer head size
inline constexpr std::int32_t kQwen4QsaIndexHeads   = 4;   // indexer query heads
inline constexpr std::int32_t kQwen4QsaPool         = 4;   // keys per pool (compress ratio)
inline constexpr std::int32_t kQwen4QsaTopPools     = 512; // indexer top_k 2048 / 4
inline constexpr std::int32_t kQwen4QsaPoolsPerPage = kPagedKVPageSize / kQwen4QsaPool;
inline constexpr std::int32_t kQwen4QsaRotaryDim    = 64;
/// The most rows per sequence the union-sparse attention and the per-block row masks take.
inline constexpr std::int32_t kQwen4QsaMaxSparseRows = 16;

/**
 * Per-layer indexer state of the sequences (docs/maintainer/qwen4-qsa.md section 5).
 *
 * pooled: BF16 [128, 16, Nphysical]. Physical KV page g holds the pooled keys of its 16 pools:
 * pool j of the sequence whose block table maps logical page j / 16 to g is row j % 16.
 * block_tables: I32 [Nlogical, rows], the attention KV's tables.
 * tail_keys: BF16 [128, 4, rows]. For table row t whose sequence has L > 0 committed tokens, the
 * members of the pool its last token is in: with h = 4 floor((L - 1) / 4), slots m < L - h hold the
 * raw indexer keys of ranks h + m; other slots are unspecified. A whole pool stays there until the
 * next token, for a call may begin at rank L - 1 and make the last token's row again.
 * tail_positions: I32 [A, rows], the RoPE position of rank h.
 */
struct Qwen4QsaIndexCache {
    Tensor pooled;
    Tensor block_tables;
    Tensor tail_keys;
    Tensor tail_positions;
};

struct Qwen4QsaRows {
    Tensor positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor table_rows;
};

/** The indexer's norms (FP32 [128] each) and rotation: rmsnorm epsilon and the RoPE base. */
struct Qwen4QsaIndexNorms {
    Tensor q_norm;
    Tensor k_norm;
    float eps        = 1.0e-6F;
    float rope_theta = 0.0F;
};

struct Qwen4QsaSelection;

/**
 * Op: indexer queries and the pools the call completes.
 *
 * index_q is the indexer q_proj output, contiguous BF16 [128, 4, W, B]; index_k the k_proj output
 * (the raw keys kr), contiguous BF16 [128, W, B]. For every live row (rank r, RoPE position p):
 *
 *   query[:, h, i, b] = rope(index_q[:, h, i, b] / sqrt(mean(index_q[:, h, i, b]^2) + eps)
 *                            * q_norm, p)                                    FP32 [128, 4, W, B]
 *
 * and for every pool j whose last member 4j + 3 is a live row of the call (members of rank < L_b
 * come from the tail, the others from index_k):
 *
 *   m = mean of the four raw keys (FP32),  n = m / sqrt(mean(m^2) + eps) * k_norm,
 *   pooled row of pool j = BF16_RNE(rope(n, RoPE position of rank 4j)).
 *
 * rope turns the NeoX pairs (i, i + 32), i < 32, by p[axis] * theta^(-2i/64), axis = i % 3 for
 * A = 3 and 0 for A = 1; dimensions 64..127 are unchanged. Inert rows get query 0. The pooled
 * slots of the completed pools are the only cache bytes written; their pages must be
 * materialized. CUDA Graph capturable for fixed W, B and tensor views; one launch.
 *
 * query_begin > 0 restricts query writes to [query_begin, W). This takes
 * one unpadded sequence, both query tensors and query_begin < W.
 * All completed pools are still prepared from the original ranks.
 *
 * index_q and query both empty: retain the pools without preparing queries. In this case
 * all may specify an output selection with at most kQwen4QsaTopPools complete pools.
 * Every visible block is selected: also write its row_blocks, as in index_select.
 */
void qwen4_qsa_index_prepare(const Tensor& index_q, const Tensor& index_k,
                             const Qwen4QsaIndexNorms& norms, const Qwen4QsaRows& rows,
                             const Qwen4QsaIndexCache& cache, Tensor& query, cudaStream_t stream,
                             const Qwen4QsaSelection* all = nullptr, std::int32_t query_begin = 0);

/**
 * The selection of a call, caller-owned device buffers sized by max_keys, the largest r + 1 of a
 * live row the call can see (its envelope):
 *
 *   pools  = floor(max_keys / 4)       blocks = pools + 1       words = ceil(blocks / 32)
 *
 * scores:       FP32 [pools, S, B]   s(r, j) for j < nv(r), S = score_rows of the W rows at a
 *                                    time: the index Op scores and selects the rows in tiles of S
 *                                    (#1577), so the buffer keeps the last tile's; other entries
 *                                    unspecified.
 * row_blocks:   I32  [words, W, B]   bit j % 32 of word j / 32: block j (keys 4j..4j+3) is
 *                                    attended by the row: j selected, or j the row's tail block.
 */
struct Qwen4QsaSelection {
    Tensor scores;
    Tensor row_blocks;
    std::int32_t max_keys = 0;
};

/// Retain the completed pools of two to eight joint text prompts.
/// index_k is their packed BF16 [128, sum(width)] projection. Each
/// descriptor denotes a distinct sequence with all rows live, one
/// rotary axis, widths 1..2051 and disjoint writable cache rows.
void qwen4_qsa_joint_pools(const Tensor& index_k, const Qwen4QsaIndexNorms& norms,
                           std::span<const Qwen4QsaRows> prompts, const Qwen4QsaIndexCache& cache,
                           cudaStream_t stream);

/// The rows a selection's scores hold at a time (#1577): all W while their scores take at most
/// kQwen4QsaScoreBudgetBytes, else as many as fit, a multiple of 16 (at least 16). A prefill
/// chunk's scores grew with chunk x context (4096 x 844K keys: 3.3 GiB) though only the bitmap
/// (32 times smaller) outlives the selection.
inline constexpr std::size_t kQwen4QsaScoreBudgetBytes = std::size_t{128} << 20;
[[nodiscard]] std::int32_t qwen4_qsa_score_rows(std::int32_t max_keys, std::int32_t width,
                                                std::int32_t batch);
/// The selection's bytes; score_rows 0 takes qwen4_qsa_score_rows.
[[nodiscard]] std::size_t qwen4_qsa_selection_bytes(std::int32_t max_keys, std::int32_t width,
                                                    std::int32_t batch,
                                                    std::int32_t score_rows = 0);
/// Carves a selection from the arena (its scope must outlive the attention that reads it);
/// score_rows 0 takes qwen4_qsa_score_rows (a test passes fewer to tile a narrow call).
[[nodiscard]] Qwen4QsaSelection qwen4_qsa_allocate_selection(WorkspaceArena& arena,
                                                             std::int32_t max_keys,
                                                             std::int32_t width, std::int32_t batch,
                                                             std::int32_t score_rows = 0);

/**
 * Op: indexer scores and top-k (docs section 4). query is the prepare output; the cache holds the
 * pooled keys of every pool a live row can see (committed pools and those prepare wrote). For a
 * live row of rank r, nv = floor((r + 1) / 4):
 *
 *   s(r, j) = sum_h max(query[:, h] . pooled_j, 0) / sqrt(128)                 j < nv
 *   Sel(r)  = all j < nv                                 if nv <= 512
 *           = the 512 j < nv of largest s(r, j), equal scores taken lowest j first, otherwise
 *   attended blocks = Sel(r), plus block nv when (r + 1) % 4 != 0 (the tail; the attention
 *   masks its keys after r)
 *
 * The products take the query in BF16, as the keys are, from sm_80 on; a score's bytes follow its
 * row and pool alone. Written to selection.row_blocks (every word of every row). The pooled keys
 * are shared within a group of rows. CUDA Graph capturable. Two launches per
 * score tile, five for long SM120 rows with a stable candidate filter.
 */
void qwen4_qsa_index_select(const Tensor& query, const Qwen4QsaRows& rows,
                            const Qwen4QsaIndexCache& cache, const Qwen4QsaSelection& selection,
                            cudaStream_t stream);

/**
 * Op: sparse attention for decode and verify rounds (W <= 16).
 *
 * q/out are contiguous BF16 [256, H, W, B] with H = 16 (Qwen4-35B-A3B) or 24 (Qwen3.8-Flash-Next)
 * query heads, k/v contiguous BF16 [256, 2, W, B], the cache is the 2-KV-head D256 layer view in
 * BFloat16, Fp8E4M3Row256 or Int8Group64 storage. The live rows' k/v are
 * appended at their ranks first (kv_cache_append semantics). Then every live row attends, with the
 * oracle of softmax_attention.h, the key set
 *
 *   J(r) = { k : block floor(k / 4) attended by the row (selection.row_blocks), k <= r }.
 *
 * Int8Group64 (sm_80+) runs the row kernel: every row reads its own blocks, in tiles and splits of
 * its own, so its bytes do not depend on the call that carries it. The other storages run the
 * union-sparse kernel: it reads each block of the sequence's union once for all its rows (bytes <=
 * the dense read and <= W x the one-row read), or, under the invariant route profile
 * (prefill_routes.h), each row's own blocks as the row kernel does. gate, when given, multiplies
 * the output by sigmoid(gate) as causal_softmax_attention does. Inert rows produce exact zeros.
 */
void qwen4_qsa_sparse_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Qwen4QsaRows& rows, const Qwen4QsaSelection& selection,
                                PagedKVBatchLayerView cache, WorkspaceArena& workspace, Tensor& out,
                                DeviceExecutionView execution, const Tensor* gate = nullptr);

/// `heads`: the query heads (16 or 24).
[[nodiscard]] std::size_t
qwen4_qsa_sparse_attention_workspace_bytes(KvCacheStorage storage, std::int32_t max_keys,
                                           std::int32_t width, std::int32_t batch,
                                           std::int32_t heads, DeviceExecutionView execution);

/**
 * Op: the same attention for any W, prefill included. Same inputs, append and result as
 * causal_softmax_attention restricted to J(r); envelope as there. For 16 heads BFloat16 storage
 * runs the dense causal kernels with selection.row_blocks as a key mask or, for long prompts
 * on sm_80+, takes the union of each pair of rows (outside the invariant route profile).
 * Int8Group64 runs the kernel of qwen4_qsa_sparse_attention. Fp8E4M3Row256 (sm_80+) runs the dense
 * prompt kernel with the same key mask, or the union-sparse one over groups of 8 rows; the choice
 * is a fixed rule of the call's shape (docs/maintainer/qwen4-qsa.md section 7), never of the data.
 * With 24 query heads (Qwen3.8-Flash-Next) and under the invariant route profile every storage runs
 * its sparse kernel (the dense kernels' instances are 16-head ones, and their choice follows the
 * call).
 */
void qwen4_qsa_masked_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Qwen4QsaRows& rows, const Qwen4QsaSelection& selection,
                                PagedKVBatchLayerView cache,
                                CausalAttentionExecutionEnvelope envelope,
                                WorkspaceArena& workspace, Tensor& out,
                                DeviceExecutionView execution, const Tensor* gate = nullptr);

/// The workspace qwen4_qsa_masked_attention takes for this storage, envelope, W, B and query
/// heads (16 or 24).
[[nodiscard]] std::size_t qwen4_qsa_masked_attention_workspace_bytes(
    KvCacheStorage storage, CausalAttentionExecutionEnvelope envelope, std::int32_t width,
    std::int32_t batch, std::int32_t heads, DeviceExecutionView execution);

enum class Qwen4QsaCount { Rows, Drafts };

/**
 * Op: commit after acceptance, every QSA layer in one launch. committed is device I32 [B], the
 * number c_b <= V_b of the call's rows that become committed. Rows gives c_b directly. Drafts
 * excludes the anchor and gives c_b - 1 (including -1 when no row commits).
 * L'_b = L_b + c_b where L_b is the call's first rank. For each layer and sequence the tail becomes
 * that of L'_b (Qwen4QsaIndexCache), the keys of ranks >= L_b from index_k[layer], the layer's BF16
 * [128, W, B] raw keys of the call. A sequence with c_b = 0 keeps the tail it has.
 */
void qwen4_qsa_commit(std::span<const Tensor> index_k, std::span<const Qwen4QsaIndexCache> caches,
                      const Qwen4QsaRows& rows, const Tensor& committed, cudaStream_t stream,
                      Qwen4QsaCount count = Qwen4QsaCount::Rows);

} // namespace ninferno::ops
