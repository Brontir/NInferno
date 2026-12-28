#pragma once

#include "ninferno/ops/attention_geometry.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::ops {

inline constexpr std::uint32_t kCausalAttentionMaximumVisibleKeys = 1048576;

struct CausalAttentionExecutionEnvelope {
    std::uint32_t min_visible_keys = 0;
    std::uint32_t max_visible_keys = 0;
};

struct ContextAttentionExecutionEnvelope {
    std::uint32_t min_context = 0;
    std::uint32_t max_context = 0;
};

/**
 * Shared numerical contract.
 *
 * Every entry computes stable scaled dot-product Softmax Attention. Query head h reads KV head
 * floor(h / (Hq/Hkv)). Public BF16 inputs and persistent cache rows are interpreted after their
 * storage boundary. In the BFloat16 cache profile, K is stored as BF16 and V as
 * FP16_RNE(BF16 input). For a declared visible key set J, the independent mathematical oracle is
 *
 *   score[j]       = scale * dot(FP64(q[:,h,i]), FP64(k[:,kvh,j]))
 *   probability[j] = exp(score[j] - max(score)) / sum_x exp(score[x] - max(score))
 *   ideal[:,h,i]   = sum_j probability[j] * FP64(v[:,kvh,j]).
 *
 * Dot products, stable Softmax, and the value reduction are evaluated naively in FP64. The BF16
 * Op output is promoted to FP64 for comparison; storage rounding belongs to the Op criterion and
 * is not reproduced by the oracle.
 *
 * Quantized cache rows use the exact persistent representation defined by kv_cache_append.
 * INT8 and FP8 K rows represent R*K; NVFP4 and K8V4 additionally store R*V, where R=H256/16
 * is the fixed orthonormal Hadamard transform. The oracle evaluates R*q from the public BF16 q
 * in FP64, uses exact decoded persistent K/V values, and applies R^T to the complete value
 * reduction when V is rotated. This is the same logical formula in the cache's stored basis.
 * It does not quantize or round q, probabilities, partial sums or decoded vectors to copy a
 * kernel's private arithmetic. Newly appended rows cross their specified persistent codec
 * boundary before attention observes them.
 *
 * Kernels may select native BF16/FP16/INT8/FP8 operands, internal reductions, staging precision
 * and decomposition. These are qualified implementation profiles, not extra public tensor
 * boundaries. Every cache route is checked directly against the independent mathematical oracle
 * with its named numerical criterion; route-to-route parity is supplementary evidence only.
 * Those criteria apply to the registered geometries, tested extents, conformance matrix, and
 * target-representative activation range; they are not universal error bounds for arbitrary
 * adversarial BF16 tensors.
 */

/**
 * Dense, non-causal single-segment attention.
 *
 * The registered profile is D=72, Hq=Hkv=16, scale=1/sqrt(72). q/k/v are BF16 [72,16,T]
 * with contiguous feature and head dimensions; their token stride may be padded. out is contiguous
 * BF16 [72,16,T]. Every query attends all T keys. q/k/v/out are mutually non-overlapping, inputs
 * are unchanged, out is completely overwritten, and the Op has no persistent state side effect.
 * The single segment needs no transient workspace.
 */
void softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                       AttentionHeadGeometry geometry, float scale, WorkspaceArena& workspace,
                       Tensor& out, cudaStream_t stream);

/**
 * Packed block-diagonal dense attention for the same D72/H16 profile.
 *
 * cu_seqlens is contiguous device I32 [S+1], starts at 0, ends at T, and is strictly increasing.
 * Each range [cu_seqlens[s],cu_seqlens[s+1]) is an independent non-causal segment; no score crosses
 * a segment boundary. q/k/v/out have the dtype, layout, alias, numerical, mutation, and state
 * contract of softmax_attention. Opaque tile descriptors are allocated from workspace for the
 * duration of the call; a single segment consumes no capacity.
 */
void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale, const Tensor& cu_seqlens,
                              WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Equal-length form of packed_softmax_attention. T is divisible by segment_length and consecutive
 * ranges [s*segment_length,(s+1)*segment_length) are the independent segments. Segment descriptors
 * are derived directly, so this form needs no workspace or descriptor-setup launch.
 */
void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale,
                              std::int32_t segment_length, Tensor& out, cudaStream_t stream);

/**
 * Return caller-owned transient capacity for every legal (T,S) pair in the inclusive envelope.
 * A pair is legal when 1 <= S <= T. An envelope with no legal pair throws; a legal single-segment
 * envelope may return zero.
 */
[[nodiscard]] std::size_t packed_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t min_segments, std::int32_t max_segments);

/**
 * Append K/V for B independent rows and compute causal grouped-query attention.
 *
 * The registered profiles are [D,Hq,Hkv]=[256,24,4] (group 6) and [256,16,2] (group 8), with
 * scale=1/sqrt(256). q/out are contiguous BF16 [D,Hq,W,B], k/v are contiguous BF16
 * [D,Hkv,W,B], positions are contiguous device I32 [W,B], kv_table_rows is contiguous device I32
 * [B], and the cache is BF16, INT8-G64, row-scaled FP8-E4M3FN, NVFP4-G16, or K8V4. valid_columns is
 * either contiguous device I32 [B] or an empty Tensor meaning every row has W live columns. This
 * dense/masked topology is chosen by the caller and never inferred by copying device metadata to
 * the host. B=1 accepts every positive W in the current prompt/decode domain; B=2..8 accepts
 * W=1..16.
 *
 * Let Vb be W for dense input or valid_columns[b] otherwise. For live column j<Vb with absolute
 * position p=positions[j,b], query head h attends cache rows [0,p] through table row
 * kv_table_rows[b]. The current k/v row is appended before it is observed, so the formula is the
 * shared oracle above over J=[0,p]. Each masked row has a live prefix [0,Vb); its live positions
 * are sequential and address populated histories. A nonempty row repeats its last live position
 * through the inert tail; an empty row uses zero positions. Other tail values are safe dummies.
 * Tail columns do not mutate cache and produce exact BF16 zero.
 *
 * Attention consumes the paged cache directly. Caller-owned transient storage is bounded by the
 * capacity query below; implementations that need no partial state return zero capacity.
 *
 * The caller guarantees that the maximum p+1 over live rows lies within envelope. The envelope is
 * a host launch/workspace resource promise over that batch maximum, not a mask and not persistent
 * state. A masked physical width may exceed max_visible_keys when its live prefix is shorter.
 * With fixed tensor views, geometry and cache storage, calls with W<=16 remain CUDA Graph
 * update-compatible across valid envelopes. Live row lengths determine the KV work partition within
 * each capture. Inputs, output, every cache plane/table, and live workspace suballocations are
 * pairwise non-overlapping. The Op overwrites every addressed cache row but owns no cache
 * allocation, frontier, request identity, or commit authority. `execution` supplies the stream and
 * positive physical SM count used for launch and workspace planning; capacity queries must use the
 * same count as execution.
 *
 * gate, when given, is contiguous BF16 shaped like out, and out becomes exactly what
 * ops::sigmoid_mul(*gate, out) would make of the ungated result. Routes whose merge owns the final
 * store fold the multiply into it; the others apply the standalone kernel inside the Op.
 *
 * places, when given, is contiguous device I32 [W,B] and puts columns beside a row's chain: a
 * verify's side drafts, stored after it. Column j stands in its text at places[j,b], a row of the
 * cache as positions[j,b] is; its own key and value are stored at positions[j,b] like every
 * column's. places = positions is a column of the chain. One with places < positions sees the
 * chain's keys before its place, and its own: J = [0,places) + {positions}. valid_columns is given
 * then, W is 2 to 16, and neither the invariant route profile nor the prefill one
 * (prefill_routes.h) has such calls.
 */
void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution,
                              const Tensor* gate = nullptr, const Tensor* places = nullptr);

/**
 * Op: move one position's keys and values of every batch row, in every layer given.
 *
 *   For each layer, each batch row b with from[b] >= 0 and every KV head h:
 *     row(to[b], h) = row(from[b], h) in each of the layer's planes: the keys, the values and,
 *   where the storage has them, their scales; row(p, h) is the storage of position p in the pages
 *   of table row kv_table_rows[b].
 *
 * An accepted side draft's keys and values go this way from past the chain to the draft's own
 * place (causal_softmax_attention's `places`). layers: views of one cache, so of one storage, one
 * geometry and one block table; kv_table_rows, from, to: contiguous device I32 [B], read on the
 * device only. from[b] = -1 moves nothing of row b; any other from[b] and to[b] are two positions
 * whose pages the row has mapped. A bit-exact copy; every other byte is unchanged. No workspace.
 * Stream-ordered and capture-safe: one launch for up to 112 layers, whatever the rows move.
 */
void causal_kv_move(std::span<const PagedKVBatchLayerView> layers, const Tensor& kv_table_rows,
                    const Tensor& from, const Tensor& to, cudaStream_t stream);

/**
 * Read-only single-sequence causal attention over an already populated cache.
 *
 * q/out are contiguous BF16 [256,24|16,T], positions is contiguous sequential device I32 [T],
 * and cache geometry, visible rows, scale, numerical oracle, envelope, alias, and workspace rules
 * are the same as causal_softmax_attention. The Op accepts no new K/V and leaves every cache byte
 * unchanged; out is completely overwritten.
 */
void causal_softmax_attention_cached(const Tensor& q, const Tensor& positions,
                                     AttentionHeadGeometry geometry, float scale,
                                     const PagedKVLayerView& cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, Tensor& out,
                                     DeviceExecutionView execution);

/// Whether this head geometry has causal_softmax_attention kernels (D 256 and one of the compiled
/// query/KV head pairs); the op and its workspace query refuse any other.
[[nodiscard]] bool causal_softmax_attention_supports(AttentionHeadGeometry geometry) noexcept;

/**
 * Return transient capacity for every W in the inclusive interval at one exact batch size. The
 * head geometry, cache dtype, execution envelope and device SM count are fixed
 * implementation-profile inputs.
 * Invalid profiles or intervals throw. The returned capacity may be zero.
 */
[[nodiscard]] std::size_t causal_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_tokens,
    std::int32_t max_tokens, DeviceExecutionView execution);

/**
 * Non-causal grouped-query attention over persistent context plus one live query block.
 *
 * The registered profiles are [D,Hq,Hkv] = [128,32,8] (group 4) and [64,64,8] (group 8), with
 * scale=1/sqrt(D), T=1..16, and B=1..8. q/out are contiguous BF16 [D,Hq,T,B], query_k/query_v
 * are contiguous BF16 [D,Hkv,T,B], and context_lengths, valid_columns, and table_rows are
 * contiguous device I32 [B]. The read-only paged BFloat16 context uses head-major BF16 K and FP16
 * V planes [D,64,Nphysical,Hkv].
 *
 * For row b, let L=context_lengths[b] and V=valid_columns[b]. Every live query i<V attends the
 * complete logical set consisting of context rows [0,L) followed by every temporary query K/V row
 * [0,V). There is no causal triangle. Columns i>=V are inert and produce exact BF16 zero. The
 * context and temporary query K/V remain separate physical segments; every input and cache byte is
 * unchanged, and out is the only observable mutation and is completely overwritten.
 *
 * The caller guarantees envelope.min_context <= L <= envelope.max_context and materialized block
 * table entries for every logical page intersecting [0,L). The envelope may affect finite launch
 * selection and workspace capacity, never the admitted key set or numerical result. Inputs,
 * context, output, and live workspace allocations are pairwise non-overlapping.
 */
void context_softmax_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                               const Tensor& context_lengths, const Tensor& valid_columns,
                               const Tensor& table_rows, AttentionHeadGeometry geometry,
                               float scale, const PagedKVBatchLayerView& context,
                               ContextAttentionExecutionEnvelope envelope,
                               WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Return transient capacity for every T in the inclusive optimized interval at the exact batch
 * size. The execution envelope is fixed; invalid profiles or intervals throw.
 */
[[nodiscard]] std::size_t context_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, ContextAttentionExecutionEnvelope envelope,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t batch_size);

/**
 * context_softmax_attention over the last `window` context rows alone, either registered profile:
 * every live query i<V attends context rows [max(L-window,0), L) and the query rows [0,V). The
 * rows below the window are not read. With L <= window it is mathematically
 * context_softmax_attention (the kernel splits differ, so the bytes may not). Keys are cached
 * rotated at their own positions, as for the plain op. window > 0.
 */
void context_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                              const Tensor& context_lengths, const Tensor& valid_columns,
                              const Tensor& table_rows, AttentionHeadGeometry geometry, float scale,
                              std::int32_t window, const PagedKVBatchLayerView& context,
                              ContextAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, cudaStream_t stream);

[[nodiscard]] std::size_t context_window_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, ContextAttentionExecutionEnvelope envelope, std::int32_t window,
    std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t batch_size);

/**
 * FOLD (arXiv 2610.20392) over the inputs of context_softmax_attention, D128 [32, 8] only, with
 * the context's keys cached UNROTATED (q and the query keys rotated at their positions, theta 1e7):
 * the last `window` context rows with each key turned to its own position, and the query rows; the
 * rows before them (the far memory) as cached against each query turned by -(L - window - V), so a
 * row at p reads them at the shared position L - window - V, their scores times `alpha`. The two are normalized apart and merged by their masses: the window's sum
 * of exponentiated scores, the far memory's l_alpha norm of them. With L <= window it is
 * context_softmax_attention.
 */
struct ContextFold {
    std::int32_t window = 0; // > 0
    float alpha         = 2.0F;
};

void context_fold_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                            const Tensor& context_lengths, const Tensor& valid_columns,
                            const Tensor& table_rows, AttentionHeadGeometry geometry, float scale,
                            ContextFold fold, const PagedKVBatchLayerView& context,
                            ContextAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                            Tensor& out, cudaStream_t stream);

[[nodiscard]] std::size_t context_fold_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, ContextAttentionExecutionEnvelope envelope,
    std::int32_t window, std::int32_t min_tokens, std::int32_t max_tokens, std::int32_t batch_size);

} // namespace ninferno::ops
