#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "core/arena.h"
#include "ninferno/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>

namespace ninferno::ops {

// The noise of the target's draw in the choice of a sampled row's drafts (candidate_selector_path).
struct SelectorNoise {
    float weight = 0.0F;
};

// Capacity for every K/B pair in the inclusive intervals, K=1..15 and B=1..8.
[[nodiscard]] std::size_t candidate_selector_path_workspace_capacity_bytes(std::int32_t min_steps,
                                                                           std::int32_t max_steps,
                                                                           std::int32_t min_batch,
                                                                           std::int32_t max_batch);

/**
 * Op: candidate_selector_path
 *
 * For K in [1,15] and B in [1,8], the inputs are contiguous candidate_ids I32 [16,K,B],
 * unary_scores FP32 [16,K,B], projected_hidden BF16 [256,K,B], anchors I32 [B],
 * predecessor_codebook and successor_codebook BF16 [256,V] (V token rows: Qwen's 248320, Muse
 * Glimmer 1.5's 202048), base_positions I32 [B], and a
 * device-resident SamplingConfig[B], or none. Candidate rank is the fastest axis. The 16 candidate
 * ids in each row are distinct, and all candidate and anchor token ids lie in [0,V) (Qwen:
 * [0,248077)); the registered vocabulary, artifact binding, and linear_topk producer establish that
 * trusted value contract.
 *
 * Starting with predecessor=anchors[b], each position i in [0,K) computes:
 *
 *   edge[c] = unary_scores[c,i,b]
 *           + sum_r predecessor_codebook[r,predecessor]
 *                   * projected_hidden[r,i,b]
 *                   * successor_codebook[r,candidate_ids[c,i,b]].
 *
 * With a softcap s > 0 (0: none) every edge[c] is s * tanh(edge[c] / s) from here on.
 *
 * A row with configs[b].temperature<=0, and every row without configs, selects the lowest candidate
 * rank attaining max(edge) and writes the FP32 softmax of edge: what the drafter thinks of each
 * candidate, not a distribution its draft was drawn from. A positive-temperature row
 * writes the FP32 softmax of edge/temperature, then draws a candidate with counter key
 * (configs[b].seed,base_positions[b]+i,kSamplePurposeDFlash2Proposal). The selected global id is
 * written to drafts[i,b] and becomes the next predecessor. With `noise`, w its weight, a row of
 * positive temperature t draws nothing of its own: it takes edge[c] - w * t * log(E[c]) for its
 * edges, E[c] the noise the target draws with there for candidate c (sampling.h: key
 * base_positions[b]+i, purpose decode), and goes on as a row of temperature 0. Its q are then no
 * distribution a draft was drawn from (speculative_accept_sparse_drafts).
 *
 * Where a row's config has penalties or a bias, a candidate's score first takes what sample() would
 * add to its logit, from the counts as they stand (the row's committed tokens, none of its drafts),
 * -80 at the least. The Op ignores all other SamplingConfig fields and never updates token_counts.
 *
 * drafts is contiguous I32 [K,B] and proposal_q is contiguous FP32 [16,K,B]. Both outputs are
 * completely overwritten. Inputs, outputs, codebooks, and the config array must be pairwise
 * non-overlapping. The Op has no persistent state or internal allocation. Caller workspace is
 * transient and must not overlap any input or output.
 */
void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, WorkspaceArena& workspace,
                             cudaStream_t stream, float softcap = 0.0F,
                             std::optional<SelectorNoise> noise = std::nullopt);

/**
 * The same Op over codebooks given as Weights of logical shape [V,256] (token rows, rank
 * columns): contiguous BF16 runs as above; any other format the generic projection path decodes
 * (a published GGUF Q4_0 or Q8_0 codebook, NVFP4, ...) is read element by element as its FP32
 * dequantized value, so every sum above takes the exact dequantized codebook entries. Both
 * codebooks are BF16, or neither is. They may share storage; neither may overlap another operand.
 */
void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, WorkspaceArena& workspace,
                             cudaStream_t stream, float softcap = 0.0F,
                             std::optional<SelectorNoise> noise = std::nullopt);

} // namespace ninferno::ops
