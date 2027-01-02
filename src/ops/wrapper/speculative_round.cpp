#include "ninferno/ops/speculative_round.h"
#include "ninferno/ops/argmax.h"
#include "ops/common/sampling_workspace.h"
#include "ops/common/tensor_checks.h"
#include "ops/launcher/speculative_round.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

constexpr std::int32_t kSparseMaxDrafts  = 15;
constexpr std::int32_t kSparseCandidates = 16;
constexpr std::int32_t kSparseMaxBatch   = 8;

void require_dtype(const Tensor& t, DType dtype, const char* op, const char* name) {
    if (t.dtype != dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid dtype for " + name);
    }
    require_contiguous_nonnull(t, op, name);
}

void require_scalar(const Tensor& t, DType dtype, const char* op, const char* name) {
    require_dtype(t, dtype, op, name);
    if (t.ne[0] != 1 || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid scalar shape for " + name);
    }
}

void require_vector(const Tensor& t, DType dtype, std::int32_t n, const char* op,
                    const char* name) {
    require_dtype(t, dtype, op, name);
    if (n <= 0 || t.ne[0] != n || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid vector shape for " + name);
    }
}

void require_matrix(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                    const char* op, const char* name) {
    require_dtype(t, dtype, op, name);
    if (rows <= 0 || cols <= 0 || t.ne[0] != rows || t.ne[1] != cols || t.ne[2] != 1 ||
        t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid matrix shape for " + name);
    }
}

void require_tensor3(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1,
                     std::int32_t n2, const char* op, const char* name) {
    require_dtype(t, dtype, op, name);
    if (n0 <= 0 || n1 <= 0 || n2 <= 0 || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 ||
        t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

} // namespace

namespace {

// One row's sampler workspace: the accept kernels take the multi-block route only for a row of
// at most kSamplerMaxColumns (drafts + 1) candidates, and the single-block one past it.
std::size_t accept_row_bytes(std::int32_t token_domain, std::int32_t min_drafts,
                             std::int32_t max_drafts) {
    if (min_drafts + 1 > kSamplerMaxColumns) { return 0; }
    return sampling_workspace_capacity_bytes(token_domain, min_drafts + 1, max_drafts + 1);
}

} // namespace

void speculative_argmax(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                        std::int32_t width, const SamplingConfig* configs, cudaStream_t stream,
                        const std::int32_t* raw_columns) {
    constexpr const char* op = "speculative_argmax";
    if (width <= 0 || logits.ne[1] % width || valid_rows <= 0 || valid_rows > logits.ne[0])
        throw std::invalid_argument("speculative_argmax: invalid width or token domain");
    require_matrix(logits, DType::BF16, logits.ne[0], logits.ne[1], op, "logits");
    require_vector(out, DType::I32, logits.ne[1], op, "out");
    if (!configs) {
        argmax(logits, out, valid_rows, stream);
        return;
    }
    detail::argmax_verification_launch(logits, out, valid_rows, width, configs, stream,
                                       raw_columns);
}

std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(std::int32_t token_domain,
                                                                      std::int32_t min_drafts,
                                                                      std::int32_t max_drafts,
                                                                      std::int32_t min_batch,
                                                                      std::int32_t max_batch) {
    if (token_domain <= 0 || min_drafts <= 0 || max_drafts < min_drafts || min_batch <= 0 ||
        max_batch < min_batch || max_drafts == std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("speculative accept workspace: invalid draft interval");
    }
    const std::size_t row_bytes = accept_row_bytes(token_domain, min_drafts, max_drafts);
    if (row_bytes != 0 &&
        static_cast<std::size_t>(max_batch) > std::numeric_limits<std::size_t>::max() / row_bytes) {
        throw std::overflow_error("speculative accept workspace capacity overflows size_t");
    }
    return row_bytes * static_cast<std::size_t>(max_batch);
}

std::size_t speculative_accept_sparse_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, SpeculativeAcceptExecutionEnvelope envelope, std::int32_t min_drafts,
    std::int32_t max_drafts, std::int32_t min_batch, std::int32_t max_batch) {
    if (token_domain < kSparseCandidates || min_drafts < 1 || max_drafts < min_drafts ||
        max_drafts > kSparseMaxDrafts || min_batch < 1 || max_batch < min_batch ||
        max_batch > kSparseMaxBatch) {
        throw std::invalid_argument("sparse speculative accept workspace: unsupported profile");
    }
    if (envelope.all_rows_greedy_without_penalties) { return 0; }
    const std::size_t row_bytes = accept_row_bytes(token_domain, min_drafts, max_drafts);
    return row_bytes * static_cast<std::size_t>(max_batch);
}

namespace {

void require_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                           const Tensor& base_positions, const Tensor& current_extents,
                           const Tensor& verify_ids, const Tensor& positions, const char* op) {
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1) { throw std::invalid_argument("speculative_prepare_verify_inputs: K must be >=1"); }
    if (batch < 1) {
        throw std::invalid_argument("speculative_prepare_verify_inputs: B must be >=1");
    }
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(base_positions, DType::I32, batch, op, "base_positions");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_matrix(verify_ids, DType::I32, k + 1, batch, op, "verify_ids");
    require_matrix(positions, DType::I32, k + 1, batch, op, "positions");
}

} // namespace

void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, cudaStream_t stream) {
    constexpr const char* op = "speculative_prepare_verify_inputs";
    require_verify_inputs(anchors, drafts, base_positions, current_extents, verify_ids, positions,
                          op);
    detail::speculative_prepare_verify_inputs_launch(
        anchors, drafts, base_positions, current_extents, verify_ids, positions, stream);
}

void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    cudaStream_t stream) {
    constexpr const char* op = "speculative_prepare_verify_ids";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1 || batch < 1) {
        throw std::invalid_argument("speculative_prepare_verify_ids: K and B must be positive");
    }
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_matrix(verify_ids, DType::I32, k + 1, batch, op, "verify_ids");
    detail::speculative_prepare_verify_ids_launch(anchors, drafts, current_extents, verify_ids,
                                                  stream);
}

void speculative_take_dictated_drafts(Tensor& drafts, const Tensor& dictates, const Tensor& epoch,
                                      const std::int32_t* host_drafts,
                                      const std::uint32_t* host_release,
                                      const SamplingConfig* configs, cudaStream_t stream) {
    constexpr const char* op = "speculative_take_dictated_drafts";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1 || batch < 1 || host_drafts == nullptr || host_release == nullptr ||
        configs == nullptr) {
        throw std::invalid_argument(
            "speculative_take_dictated_drafts: positive K and B, and the host's buffers expected");
    }
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(dictates, DType::I32, batch, op, "dictates");
    require_vector(epoch, DType::I32, 1, op, "epoch");
    detail::speculative_take_dictated_drafts_launch(drafts, dictates, epoch, host_drafts,
                                                    host_release, configs, stream);
}

void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, cudaStream_t stream,
                                      const SpeculativeSideDrafts* sides) {
    constexpr const char* op = "speculative_accept_greedy_drafts";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1) { throw std::invalid_argument("speculative_accept_greedy_drafts: K must be >=1"); }
    if (batch < 1) {
        throw std::invalid_argument("speculative_accept_greedy_drafts: B must be >=1");
    }
    require_matrix(target_tokens, DType::I32, k + 1, batch, op, "target_tokens");
    require_dtype(logits, DType::BF16, op, "logits");
    if (logits.ne[0] <= 0 || logits.ne[1] != k + 1 || logits.ne[2] != batch || logits.ne[3] != 1) {
        throw std::invalid_argument(
            "speculative_accept_greedy_drafts: logits must be [physical_rows,K+1,B]");
    }
    if (token_domain <= 0 || token_domain > logits.ne[0]) {
        throw std::invalid_argument(
            "speculative_accept_greedy_drafts: token_domain must be in [1, logits.ne[0]]");
    }
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_vector(lengths, DType::I32, batch, op, "lengths");
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(licensed_tokens, DType::I32, k + 1, batch, op, "licensed_tokens");
    require_vector(licensed_counts, DType::I32, batch, op, "licensed_counts");
    require_vector(accepted, DType::I32, batch, op, "accepted");
    if (configs == nullptr) {
        throw std::invalid_argument("speculative_accept_greedy_drafts: configs must be non-null");
    }
    if (sides != nullptr) {
        require_vector(sides->valid_columns, DType::I32, batch, op, "side drafts' valid_columns");
        require_matrix(sides->places, DType::I32, k + 1, batch, op, "side drafts' places");
        require_vector(sides->last_columns, DType::I32, batch, op, "side drafts' last_columns");
        require_vector(sides->moved_from, DType::I32, batch, op, "side drafts' moved_from");
        require_vector(sides->moved_to, DType::I32, batch, op, "side drafts' moved_to");
    }
    auto scratch_scope = workspace.scope();
    const std::size_t bytes =
        speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch, batch);
    const DeviceSpan scratch = bytes == 0 ? DeviceSpan{} : workspace.alloc_bytes(bytes);
    detail::speculative_accept_greedy_drafts_launch(
        target_tokens, logits, drafts, current_extents, lengths, anchors, licensed_tokens,
        licensed_counts, accepted, token_domain, configs, scratch, stream, sides);
}

void speculative_accept_sparse_drafts(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    SpeculativeAcceptExecutionEnvelope envelope, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* op = "speculative_accept_sparse_drafts";
    if (token_domain < kSparseCandidates || logits.ne[0] < token_domain) {
        throw std::invalid_argument(
            "speculative_accept_sparse_drafts: token_domain must be 16 to the logits' rows");
    }
    const std::int32_t k = drafts.ne[0];
    if (k < 1 || k > kSparseMaxDrafts)
        throw std::invalid_argument("speculative_accept_sparse_drafts: K must be 1..15");
    const std::int32_t columns = k + 1;
    const std::int32_t batch   = drafts.ne[1];
    if (batch < 1 || batch > kSparseMaxBatch) {
        throw std::invalid_argument("speculative_accept_sparse_drafts: B must be 1..8");
    }
    require_matrix(target_tokens, DType::I32, columns, batch, op, "target_tokens");
    require_tensor3(logits, DType::BF16, logits.ne[0], columns, batch, op, "logits");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_tensor3(candidate_ids, DType::I32, kSparseCandidates, k, batch, op, "candidate_ids");
    require_tensor3(proposal_q, DType::FP32, kSparseCandidates, k, batch, op, "proposal_q");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_vector(round_lengths, DType::I32, batch, op, "round_lengths");
    require_vector(round_anchors, DType::I32, batch, op, "round_anchors");
    require_matrix(licensed_tokens, DType::I32, columns, batch, op, "licensed_tokens");
    require_vector(licensed_counts, DType::I32, batch, op, "licensed_counts");
    require_vector(accepted_drafts, DType::I32, batch, op, "accepted_drafts");
    if (configs == nullptr) {
        throw std::invalid_argument("speculative_accept_sparse_drafts: configs must be non-null");
    }

    auto scratch_scope      = workspace.scope();
    const std::size_t bytes = speculative_accept_sparse_drafts_workspace_capacity_bytes(
        token_domain, envelope, k, k, batch, batch);
    const DeviceSpan scratch = bytes == 0 ? DeviceSpan{} : workspace.alloc_bytes(bytes);
    detail::speculative_accept_sparse_drafts_launch(
        target_tokens, logits, drafts, candidate_ids, proposal_q, current_extents, round_lengths,
        round_anchors, licensed_tokens, licensed_counts, accepted_drafts, token_domain, configs,
        envelope.all_rows_greedy_without_penalties, scratch, stream);
}

void speculative_prepare_draft_columns(const Tensor& choices, const Tensor& probabilities,
                                       const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       const Tensor& room, const Tensor& whole_chains,
                                       SpeculativeChoiceLaw law, SpeculativeDraftColumns& out,
                                       cudaStream_t stream, const SpeculativeCopies* copies) {
    constexpr const char* op   = "speculative_prepare_draft_columns";
    const std::int32_t ranks   = choices.ne[0];
    const std::int32_t k       = drafts.ne[0];
    const std::int32_t batch   = drafts.ne[1];
    const std::int32_t columns = out.verify_ids.ne[0];
    if (ranks < 2 || ranks > 16 || k < 1 || k > 15 || batch < 1 || columns < 2 || columns > 32) {
        throw std::invalid_argument("speculative_prepare_draft_columns: choices [2..16,K,B], "
                                    "drafts [K,B], K 1..15 and 2..32 columns expected");
    }
    if (!(law.sharpness > 0.0F && law.sharpness <= 4.0F && law.cover > 0.0F && law.cover <= 1.0F)) {
        throw std::invalid_argument(
            "speculative_prepare_draft_columns: sharpness in (0, 4] and cover in (0, 1] expected");
    }
    require_tensor3(choices, DType::I32, ranks, k, batch, op, "choices");
    require_tensor3(probabilities, DType::FP32, ranks, k, batch, op, "probabilities");
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(base_positions, DType::I32, batch, op, "base_positions");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_vector(room, DType::I32, batch, op, "room");
    require_vector(whole_chains, DType::I32, batch, op, "whole_chains");
    require_matrix(out.verify_ids, DType::I32, columns, batch, op, "verify_ids");
    require_matrix(out.verify_drafts, DType::I32, columns - 1, batch, op, "verify_drafts");
    require_matrix(out.positions, DType::I32, columns, batch, op, "positions");
    require_matrix(out.places, DType::I32, columns, batch, op, "places");
    require_matrix(out.rope_positions, DType::I32, columns, batch, op, "rope_positions");
    require_vector(out.valid_columns, DType::I32, batch, op, "valid_columns");
    require_vector(out.chain_extents, DType::I32, batch, op, "chain_extents");
    require_vector(out.chain_columns, DType::I32, batch, op, "chain_columns");
    require_vector(out.copied_drafts, DType::I32, batch, op, "copied_drafts");
    if (copies != nullptr) {
        require_matrix(copies->tokens, DType::I32, columns - 1, batch, op, "copies' tokens");
        require_matrix(copies->misses, DType::FP32, columns - 1, batch, op, "copies' misses");
        require_vector(copies->counts, DType::I32, batch, op, "copies' counts");
        if (!(copies->odds > 0.0F)) {
            throw std::invalid_argument(
                "speculative_prepare_draft_columns: positive odds of the copies expected");
        }
    }
    detail::speculative_draft_columns_launch(choices, probabilities, anchors, drafts,
                                             base_positions, current_extents, room, whole_chains,
                                             law, out, stream, copies);
}

void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        cudaStream_t stream) {
    constexpr const char* op = "speculative_select_accepted_hidden";
    require_dtype(hidden, DType::BF16, op, "hidden");
    if (hidden.ne[0] <= 0 || hidden.ne[1] <= 0 || hidden.ne[2] <= 0 || hidden.ne[3] != 1) {
        throw std::invalid_argument("speculative_select_accepted_hidden: invalid hidden shape");
    }
    require_vector(selectors, DType::I32, hidden.ne[2], op, "selectors");
    require_dtype(out, DType::BF16, op, "out");
    if (out.ne[0] != hidden.ne[0] || out.ne[1] != hidden.ne[2] || out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument("speculative_select_accepted_hidden: invalid output shape");
    }
    detail::speculative_select_accepted_hidden_launch(hidden, selectors, out, stream);
}

void speculative_place_side_drafts(Tensor& verify_ids, Tensor& hidden,
                                   const Tensor& accepted_drafts, const Tensor& last_columns,
                                   cudaStream_t stream) {
    constexpr const char* op = "speculative_place_side_drafts";
    require_dtype(hidden, DType::BF16, op, "hidden");
    require_dtype(verify_ids, DType::I32, op, "verify_ids");
    if (hidden.ne[0] <= 0 || hidden.ne[1] <= 0 || hidden.ne[2] <= 0 || hidden.ne[3] != 1) {
        throw std::invalid_argument("speculative_place_side_drafts: invalid hidden shape");
    }
    if (verify_ids.ne[0] != hidden.ne[1] || verify_ids.ne[1] != hidden.ne[2] ||
        verify_ids.ne[2] != 1 || verify_ids.ne[3] != 1) {
        throw std::invalid_argument("speculative_place_side_drafts: invalid verify_ids shape");
    }
    require_vector(accepted_drafts, DType::I32, hidden.ne[2], op, "accepted_drafts");
    require_vector(last_columns, DType::I32, hidden.ne[2], op, "last_columns");
    detail::speculative_place_side_drafts_launch(verify_ids, hidden, accepted_drafts, last_columns,
                                                 stream);
}

namespace {

void require_feature_lanes(const Tensor& columns, const Tensor& lanes, const char* op) {
    if (columns.data == nullptr || columns.dtype != DType::BF16 || columns.ne[0] <= 0 ||
        columns.ne[1] <= 0 || columns.ne[2] <= 0 || columns.ne[3] != 1 ||
        columns.nb[0] != static_cast<std::int64_t>(sizeof(std::uint16_t)) ||
        columns.nb[1] != columns.nb[0] * columns.ne[0] ||
        columns.nb[2] < columns.nb[1] * columns.ne[1]) {
        throw std::invalid_argument(
            "speculative_place_side_columns: columns must be BF16 [D,T,L], contiguous in a lane");
    }
    const std::int32_t batch = lanes.ne[0];
    require_vector(lanes, DType::I32, batch, op, "lanes");
    if (batch > columns.ne[2]) {
        throw std::invalid_argument("speculative_place_side_columns: more rows than lanes");
    }
}

} // namespace

void speculative_place_side_columns(Tensor& columns, const Tensor& lanes,
                                    const Tensor& accepted_drafts, const Tensor& last_columns,
                                    cudaStream_t stream) {
    constexpr const char* op = "speculative_place_side_columns";
    require_feature_lanes(columns, lanes, op);
    const auto batch = lanes.ne[0];
    require_vector(accepted_drafts, DType::I32, batch, op, "accepted_drafts");
    require_vector(last_columns, DType::I32, batch, op, "last_columns");
    detail::speculative_place_side_columns_launch(columns, lanes, accepted_drafts, last_columns,
                                                  stream);
}

void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map, std::int32_t n,
                              cudaStream_t stream) {
    constexpr const char* op = "proposal_remap_token_ids";
    require_dtype(proposal_tokens, DType::I32, op, "proposal_tokens");
    if (proposal_tokens.ne[0] <= 0 || proposal_tokens.ne[1] != 1 || proposal_tokens.ne[2] != 1 ||
        proposal_tokens.ne[3] != 1) {
        throw std::invalid_argument(
            "proposal_remap_token_ids: proposal_tokens must be a non-empty vector");
    }
    if (id_map == nullptr || n <= 0) {
        throw std::invalid_argument("proposal_remap_token_ids: id_map must be non-null and n>0");
    }
    detail::proposal_remap_token_ids_launch(proposal_tokens, id_map, n, stream);
}

namespace {

void require_continuation(const Tensor& verify_ids, const Tensor& hidden, const Tensor& accepted,
                          const Tensor& last_columns, const Tensor& destinations,
                          const Tensor& selected, const Tensor& store, const char* op) {
    const auto rows = hidden.ne[0], cols = hidden.ne[1], batch = hidden.ne[2];
    require_matrix(verify_ids, DType::I32, cols, batch, op, "verify_ids");
    require_tensor3(hidden, DType::BF16, rows, cols, batch, op, "hidden");
    require_vector(accepted, DType::I32, batch, op, "accepted");
    require_vector(last_columns, DType::I32, batch, op, "last_columns");
    require_vector(destinations, DType::I32, batch, op, "destinations");
    require_matrix(selected, DType::BF16, rows, batch, op, "selected");
    require_matrix(store, DType::BF16, rows, store.ne[1], op, "store");
}

} // namespace

void speculative_place_scatter_hidden(Tensor& verify_ids, Tensor& hidden, const Tensor& accepted,
                                      const Tensor& last_columns, const Tensor& destinations,
                                      Tensor& selected, Tensor& store, cudaStream_t stream) {
    constexpr const char* op = "speculative_place_scatter_hidden";
    require_continuation(verify_ids, hidden, accepted, last_columns, destinations, selected, store,
                         op);
    detail::speculative_place_scatter_hidden_launch(verify_ids, hidden, accepted, last_columns,
                                                    destinations, selected, store, stream);
}

void speculative_place_scatter_features(Tensor& verify_ids, Tensor& hidden, const Tensor& accepted,
                                        const Tensor& last_columns, const Tensor& destinations,
                                        Tensor& selected, Tensor& store, Tensor& features,
                                        const Tensor& lanes, cudaStream_t stream) {
    constexpr const char* op = "speculative_place_scatter_features";
    require_continuation(verify_ids, hidden, accepted, last_columns, destinations, selected, store,
                         op);
    require_feature_lanes(features, lanes, op);
    if (features.ne[1] < hidden.ne[1] || lanes.ne[0] != hidden.ne[2] ||
        features.nb[2] % sizeof(std::uint16_t) != 0) {
        throw std::invalid_argument(
            "speculative_place_scatter_features: incompatible feature lanes");
    }
    detail::speculative_place_scatter_features_launch(verify_ids, hidden, accepted, last_columns,
                                                      destinations, selected, store, features,
                                                      lanes, stream);
}

void speculative_select_scatter_hidden(const Tensor& hidden, const Tensor& selectors,
                                       const Tensor& destinations, Tensor& selected, Tensor& store,
                                       cudaStream_t stream) {
    constexpr const char* op = "speculative_select_scatter_hidden";
    const auto rows = hidden.ne[0], batch = hidden.ne[2];
    require_tensor3(hidden, DType::BF16, rows, hidden.ne[1], batch, op, "hidden");
    require_vector(selectors, DType::I32, batch, op, "selectors");
    require_vector(destinations, DType::I32, batch, op, "destinations");
    require_matrix(selected, DType::BF16, rows, batch, op, "selected");
    require_matrix(store, DType::BF16, rows, store.ne[1], op, "store");
    detail::speculative_select_scatter_hidden_launch(hidden, selectors, destinations, selected,
                                                     store, stream);
}

} // namespace ninferno::ops
