#pragma once

#include "core/tensor.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/speculative_round.h"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

void argmax_verification_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                std::int32_t width, const SamplingConfig* configs,
                                cudaStream_t stream, const std::int32_t* raw_columns);

void speculative_prepare_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                              const Tensor& base_positions,
                                              const Tensor& current_extents, Tensor& verify_ids,
                                              Tensor& positions, cudaStream_t stream);
void speculative_prepare_verify_ids_launch(const Tensor& anchors, const Tensor& drafts,
                                           const Tensor& current_extents, Tensor& verify_ids,
                                           cudaStream_t stream);

void speculative_take_dictated_drafts_launch(Tensor& drafts, const Tensor& dictates,
                                             const Tensor& epoch, const std::int32_t* host_drafts,
                                             const std::uint32_t* host_release,
                                             const SamplingConfig* configs, cudaStream_t stream);

void speculative_accept_greedy_drafts_launch(const Tensor& target_tokens, const Tensor& logits,
                                             const Tensor& drafts, const Tensor& current_extents,
                                             Tensor& lengths, Tensor& anchors,
                                             Tensor& licensed_tokens, Tensor& licensed_counts,
                                             Tensor& accepted, std::int32_t token_domain,
                                             const SamplingConfig* configs, DeviceSpan workspace,
                                             cudaStream_t stream,
                                             const SpeculativeSideDrafts* sides);

void speculative_accept_sparse_drafts_launch(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    bool raw_greedy, DeviceSpan workspace, cudaStream_t stream);

void speculative_draft_columns_launch(const Tensor& choices, const Tensor& probabilities,
                                      const Tensor& anchors, const Tensor& drafts,
                                      const Tensor& base_positions, const Tensor& current_extents,
                                      const Tensor& room, const Tensor& whole_chains,
                                      SpeculativeChoiceLaw law, SpeculativeDraftColumns& out,
                                      cudaStream_t stream, const SpeculativeCopies* copies);

void speculative_select_accepted_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                               Tensor& out, cudaStream_t stream);

void speculative_place_side_drafts_launch(Tensor& verify_ids, Tensor& hidden,
                                          const Tensor& accepted_drafts, const Tensor& last_columns,
                                          cudaStream_t stream);

void speculative_place_side_columns_launch(Tensor& columns, const Tensor& lanes,
                                           const Tensor& accepted_drafts,
                                           const Tensor& last_columns, cudaStream_t stream);

void proposal_remap_token_ids_launch(Tensor& proposal_tokens, const std::int32_t* id_map,
                                     std::int32_t n, cudaStream_t stream);

void speculative_place_scatter_hidden_launch(Tensor& verify_ids, Tensor& hidden,
                                             const Tensor& accepted, const Tensor& last_columns,
                                             const Tensor& destinations, Tensor& selected,
                                             Tensor& store, cudaStream_t stream);

void speculative_place_scatter_features_launch(Tensor& verify_ids, Tensor& hidden,
                                               const Tensor& accepted, const Tensor& last_columns,
                                               const Tensor& destinations, Tensor& selected,
                                               Tensor& store, Tensor& features, const Tensor& lanes,
                                               cudaStream_t stream);

void speculative_select_scatter_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                              const Tensor& destinations, Tensor& selected,
                                              Tensor& store, cudaStream_t stream);

} // namespace ninferno::ops::detail
