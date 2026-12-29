#pragma once

// DeepSeek sparse attention (DSA) as Mistral 5 (NemoChonk) runs it: a lightning indexer scores
// every earlier key of a query, the query attends to its top_k keys only (#1608).
// Reference: vLLM PR #75326, vllm/models/mistral/mistral_large5/nvidia/indexer.py
// (MistralLarge5Indexer) and sparse_mqa.py.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninferno/ops/gemma4_attention.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops {

/// The indexer's key width (the reference serves 128 only).
inline constexpr std::int32_t kDsaIndexDim = 128;
/// The most indexer query heads a call takes.
inline constexpr std::int32_t kDsaMaxIndexHeads = 8;

/**
 * One attention layer's indexer keys: BF16, one 128-value row a position, laid out as the
 * layer's KV (gemma4_attention.h Gemma4KvLayer, one head): keys is [128, capacity(, images)] with
 * position p of batch row b in slot p of image rows[b], or a page pool [128, 64, pages] with
 * position p of batch row b in row block_tables[p / 64, rows[b]] * 64 + p % 64. rows empty: one
 * batch row on image 0. stored, when given, I32 [B]: batch row b writes its first stored[b]
 * tokens only (a verify call's padding columns repeat its last position).
 */
struct DsaIndexCache {
    Tensor keys;
    Tensor block_tables;
    Tensor rows;
    Tensor stored;
};

/**
 * Op: the indexer keys of a call's tokens. k_raw is contiguous BF16 [128, T], T = W * B with
 * column t in batch row t / W at positions[t] (I32 [T]); norm_weight and norm_bias are BF16
 * [128]. Writes, in FP32 then rounded to BF16,
 *
 *   key = (k - mean(k)) / sqrt(var(k) + eps) * weight + bias       (LayerNorm, biased variance)
 *
 * into the cache at the column's position. One launch; CUDA Graph capturable.
 */
void dsa_index_keys(const Tensor& k_raw, const Tensor& norm_weight, const Tensor& norm_bias,
                    float eps, const Tensor& positions, std::int32_t batch,
                    const DsaIndexCache& cache, cudaStream_t stream);

// The sparse branch also projects a normalized query input. Its
// [H,T] activation and destination and [H] weights and bias are
// contiguous BF16. The stored-column mask applies only to keys.
struct DsaQueryNorm {
    const Tensor& input;
    const Tensor& weight;
    const Tensor& bias;
    Tensor& output;
};

// Write the same keys as dsa_index_keys and the same query input as
// layer_norm. Both outputs are disjoint from one another and the inputs.
// Returns false, writing neither, for unsupported shapes.
[[nodiscard]] bool try_dsa_prepare_index(const Tensor& k_raw, const Tensor& norm_weight,
                                         const Tensor& norm_bias, float eps,
                                         const Tensor& positions, int batch,
                                         const DsaIndexCache& cache, const DsaQueryNorm& query,
                                         cudaStream_t stream);

/**
 * Op: each query column's key set. q is contiguous BF16 [128, H, T] (H <= kDsaMaxIndexHeads
 * indexer heads), head_weights BF16 [H, T] (the projection's raw weights). Column t at position
 * p of its batch row sees the N = p + 1 keys 0..p of the cache (its own call's keys written by
 * dsa_index_keys first). With
 *
 *   score(t, s) = sum_h weight_scale * head_weights[h, t] * max(q[:, h, t] . key_s, 0)
 *
 * (FP32 dot products of the BF16 values), the key set is every s < N when N <= top_k, else the
 * top_k s < N of largest score, equal scores taken lowest s first. indices (I32 [top_k, T])
 * receives the set in increasing s, then -1; counts (I32 [T]) its size. max_keys bounds N over
 * every column of every call under the same workspace (it sizes the workspace, never a mask).
 * Scores by tiles of keys and columns over the whole grid, then a radix select: a block a column,
 * or a long history's in chunks (ops/dsa/select_split.h, the same set). Launches per tile of
 * columns; CUDA Graph capturable for fixed shapes, valid for every N the promise covers.
 */
void dsa_select(const Tensor& q, const Tensor& head_weights, float weight_scale,
                const Tensor& positions, std::int32_t batch, const DsaIndexCache& cache,
                std::int32_t top_k, std::int32_t max_keys, WorkspaceArena& workspace,
                Tensor& indices, Tensor& counts, cudaStream_t stream);

/// The workspace dsa_select takes for T columns and at most max_keys keys a column.
[[nodiscard]] std::size_t dsa_select_workspace_bytes(std::int32_t max_keys, std::int32_t tokens);

/**
 * Op: multi-query attention over each column's selected keys. q is dsa's query layout, BF16
 * [D, Hq, T] (dense_qkv_prepare's q_out, D = 256, Hq <= 16); kv is the layer's KV with one head
 * (Gemma4KvLayer, window 0, BF16 planes or one-byte row codes with their scales, the call's keys
 * and values appended first); indices and counts
 * are dsa_select's. For column t and head h:
 *
 *   out[:, h, t] = sum_{s in S(t)} softmax_s(scale * q[:, h, t] . K_s) V_s
 *
 * over S(t) = indices[0 .. counts[t]), in FP32 with online softmax, rounded to BF16. A narrow call
 * splits each column's set over several blocks (two waves of the SMs) and merges the parts. CUDA
 * Graph capturable. Columns with counts 0 write zeros.
 */
void dsa_sparse_attention(const Tensor& q, const Gemma4KvLayer& kv, std::int32_t batch,
                          const Tensor& indices, const Tensor& counts, float scale,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/// The workspace dsa_sparse_attention takes for T columns of `heads` query heads (a narrow call
/// splits each column's keys over several blocks and merges their parts).
[[nodiscard]] std::size_t dsa_sparse_attention_workspace_bytes(std::int32_t tokens,
                                                               std::int32_t heads);

} // namespace ninferno::ops
