#pragma once

#include "core/tensor.h"
#include "ninferno/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops {

struct SpeculativeAcceptExecutionEnvelope {
    // Execution promise: every row has temperature<=0, both penalties disabled and no token mask.
    // When false, the general route remains valid for any supported mixture of greedy, stochastic
    // and token-masked rows.
    bool all_rows_greedy_without_penalties = false;
};

// Token masks (SamplingConfig::token_mask) apply per verify column: column i of row b uses mask
// row i, which the caller computes for the prefix anchor + drafts[0..i-1]. A draft that its
// column's mask disallows can never equal the masked target choice, so it is rejected by the
// ordinary acceptance rule, and the correction/bonus token is drawn from the masked distribution.
// A masked row always takes the adjusted-logit route; target_tokens is not consulted for it.

// Caller-owned transient capacity for every draft-count and batch-size pair in the inclusive
// domains. token_domain is the fixed sampling profile; invalid domains throw.
[[nodiscard]] std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t min_drafts, std::int32_t max_drafts,
    std::int32_t min_batch, std::int32_t max_batch);

/**
 * Op: speculative_prepare_verify_inputs
 *
 * Math / indexing:
 *   For row b and 0<=j<=K:
 *     verify_ids[j,b] = anchors[b]                         when j=0
 *                       drafts[j-1,b]                     when 0<j<=Pcur[b]
 *                       anchors[b]                        otherwise;
 *     positions[j,b]  = base_positions[b] + min(j,Pcur[b]).
 *
 * Logical shapes:
 *   All tensors are contiguous I32. anchors/base_positions/current_extents are [B], drafts is
 *   [K,B] with K>=1 and B>=1, and verify_ids/positions are [K+1,B]. Each current extent is in
 *   [0,K]. Inputs and outputs do not overlap.
 *
 * Effects:
 *   Writes every physical output element, including safe invalid-tail values. Inputs remain
 *   unchanged.
 *
 * Workspace:
 *   None.
 */
void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, cudaStream_t stream);

/**
 * Prepare only the target verification ids when the caller already owns the matching position
 * matrix. Shapes and id semantics are identical to speculative_prepare_verify_inputs; the
 * existing positions remain untouched.
 */
void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    cudaStream_t stream);

/**
 * Op: speculative_take_dictated_drafts
 *
 * The drafts a drafter made on the device, replaced by what the host made of them: a constrained
 * row's drafts with the text its grammar dictates.
 *
 * Math / indexing:
 *   Row b with dictates[b] != 0: drafts[j,b] = host_drafts[b * K + j] for 0<=j<K, once the host has
 *   released the call: *host_release, a counter, has reached epoch[0]. Another row keeps its
 *   drafts, and a call without such a row waits for nothing.
 *
 * Logical shapes:
 *   drafts is contiguous I32 [K,B] with K>=1 and B>=1, dictates I32 [B], epoch I32 [1];
 *   host_drafts (B * K tokens) and host_release lie in pinned host memory. The host writes the
 *   tokens first and stores the counter with release order. configs holds B rows in device memory.
 *
 * Bounded wait:
 *   As the samplers wait for a token mask (SamplingConfig::token_mask_release), with the row's
 *   token_mask_progress and token_mask_fault: past the bound the row's fault flag is raised and its
 *   drafts stay. Such a row has to have a token mask, whose release may not be awaited before this
 *   call in stream order.
 *
 * Workspace:
 *   None.
 */
void speculative_take_dictated_drafts(Tensor& drafts, const Tensor& dictates, const Tensor& epoch,
                                      const std::int32_t* host_drafts,
                                      const std::uint32_t* host_release,
                                      const SamplingConfig* configs, cudaStream_t stream);

// The side drafts of a verify: columns past a row's chain that hold another token for a place of
// the chain. Such a column was computed over the chain up to its parent, the column before that
// place, and itself (gemma4_attention's `places`), so where the chain breaks right after its parent
// and the row's token there is the side draft, its logits give the token after it as well.
struct SpeculativeSideDrafts {
    // In. valid_columns, I32 [B]: one plus the row's drafts, the chain's current_extents[b] and the
    // side drafts after them (side column c holds drafts[c-1,b]). places, I32 [K+1,B]: the place of
    // every column in the row's text, from any origin; a side column's is its parent's plus one.
    Tensor valid_columns;
    Tensor places;
    // Out, I32 [B]. last_columns: the column whose logits gave the row's last token. moved_from and
    // moved_to: the positions of the accepted side draft's keys and values, where its column wrote
    // them and where the row's text has it, or -1 in both for a row that accepted none.
    Tensor last_columns;
    Tensor moved_from;
    Tensor moved_to;
};

/// Number of raw winners consumed by this request. Compute after
/// installing its final mask. The live bound includes all side columns.
inline int raw_winner_columns(const SamplingConfig& config, int live) {
    const bool adjusted = config.presence_penalty != 0.0F || config.frequency_penalty != 0.0F ||
                          config.repetition_penalty != 1.0F || config.logit_bias ||
                          config.token_mask;
    return config.temperature > 0.0F || adjusted ? 0 : live;
}

/// Prepare raw winners only as scratch for speculative_accept_greedy_drafts.
/// Contiguous BF16 [physical_rows,width*batch] and disjoint I32 [width*batch].
/// Configs has one device entry per request and is unchanged through acceptance.
/// Null configs means all greedy. Positive-temperature requests have unspecified
/// output cells, since their acceptance uses the sampling lists instead.
/// With raw_columns, supply an immutable device int per request,
/// computed by raw_winner_columns from the same configs and an upper
/// bound on every column read by acceptance. Entries outside that
/// prefix may also remain untouched. Smaller grids may still write
/// every id. Without configs all entries are defined.
void speculative_argmax(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                        std::int32_t width, const SamplingConfig* configs, cudaStream_t stream,
                        const std::int32_t* raw_columns = nullptr);

/**
 * Op: speculative_accept_greedy_drafts
 *
 * Algorithm:
 *   Independently for each row b, greedy mode accepts the longest available draft prefix matching
 *   the per-column penalty-adjusted argmax and commits that argmax at the first mismatch (or the
 *   bonus column). With both penalties disabled, target_tokens is the exact raw-logit fast path.
 *   Sampling mode does the same with each column's draw: sample()'s of column i with configs[b]
 *   at the logical position lengths[b]+i (the old length) and the purpose decode, the token a
 *   single decode step draws there. So the tokens do not depend on the drafts, however those were
 *   chosen.
 *   With `sides`, a row that accepted A < Pcur[b] drafts and whose correction token t is the side
 *   draft of a column c with parent A also takes the token after t: column c's penalty-adjusted
 *   argmax, or its draw at the logical position lengths[b]+A+1. The
 *   penalties count the tokens before a side draft's column, its own among them. Such a row's t is
 *   its last accepted draft (A is one more below) and the token after t its correction token. A row
 *   with a token mask has no side drafts.
 *
 * Logical shapes:
 *   All Tensor storage is contiguous. target_tokens/licensed_tokens are I32 [K+1,B], drafts is
 *   I32 [K,B], logits is BF16 [physical_rows,K+1,B], and current_extents/lengths/anchors/
 *   licensed_counts/accepted are I32 [B]. token_domain is in [1,physical_rows], K>=1, B>=1, and
 *   configs points to a device-resident SamplingConfig[B]. Tensor arguments, configs, and
 *   configs[b].token_counts do not overlap except for the explicitly mutated objects.
 *
 * Numeric:
 *   Sampling filtering, penalties, normalization, and RNG semantics are those of sampling.h.
 *
 * Effects:
 *   For each row, let A be the accepted draft count and L=A+1. licensed_tokens[0:A,b] receives
 *   accepted drafts, licensed_tokens[A,b] receives the correction/bonus token, and the remaining
 *   physical slots are zero. licensed_counts[b]=L; accepted[b]=A; anchors[b] becomes the
 *   correction/bonus token; lengths[b]+=L. In every mode, each produced token increments
 *   configs[b].token_counts when that pointer is non-null. current_extents and all other inputs
 *   remain unchanged. Request statistics are
 *   deliberately outside this Op.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_greedy_drafts_workspace_capacity_bytes().
 */
void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, cudaStream_t stream,
                                      const SpeculativeSideDrafts* sides = nullptr);

// Caller-owned transient capacity over the inclusive draft-count and batch intervals.
// The raw-greedy execution envelope requires no workspace.
[[nodiscard]] std::size_t speculative_accept_sparse_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, SpeculativeAcceptExecutionEnvelope envelope, std::int32_t min_drafts,
    std::int32_t max_drafts, std::int32_t min_batch, std::int32_t max_batch);

/**
 * Op: speculative_accept_sparse_drafts
 *
 * Algorithm:
 *   This is the variable-K, 16-candidate form of speculative rejection sampling.
 *   For row b, let P=clamp(current_extents[b],0,K). Only target columns 0..P are live.
 *   Greedy rows accept the longest prefix matching the penalty-adjusted target argmax,
 *   then emit that argmax as correction/bonus. Positive-temperature rows construct p
 *   using sampling.h penalties and filters. A live draft d is accepted with probability
 *   min(1,p(d)/q(d)); first rejection samples normalized max(p-q,0). After accepting all
 *   P drafts, the terminal token is sampled from target column P.
 *
 * Logical shapes and registered profile:
 *   All Tensor storage is contiguous. target_tokens/licensed_tokens are I32 [K+1,B].
 *   logits is BF16 [R,K+1,B]; drafts is I32 [K,B]; candidate_ids is I32 [16,K,B];
 *   proposal_q is FP32 [16,K,B]. current_extents, round_lengths, round_anchors,
 *   licensed_counts, and accepted_drafts are I32 [B].
 *   16 <= token_domain <= R, K=1..15, B=1..8. Each live draft
 *   position has distinct global candidate ids in [0,token_domain). proposal_q is the
 *   normalized FP32 distribution used to draw that draft; the draft occurs with positive q.
 *   For greedy rows without penalties, live target_tokens are the unpenalized target argmax
 *   over the valid token domain, with lower ids breaking ties.
 *
 * Numeric:
 *   proposal_q is consumed directly; it is not reconstructed from selector scores or expanded to
 *   a dense vocabulary distribution. Target logits are interpreted through sampling.h. Column i's
 *   penalty overlay is drafts[0..i-1], because the column is consumed only after that prefix was
 *   accepted. RNG purposes are the existing speculative accept/correction/bonus domains and use
 *   logical positions derived from the old round length.
 *
 * Effects:
 *   Let A be the accepted draft count and L=A+1. licensed_tokens[0:A,b] receives accepted drafts,
 *   licensed_tokens[A,b] receives the correction/bonus token, and the physical tail is zero.
 *   licensed_counts[b]=L, accepted_drafts[b]=A, round_anchors[b] becomes the correction/bonus
 *   token, and round_lengths[b]+=L. These length/anchor values are provisional round buffers.
 *   configs and configs[b].token_counts are read-only; persistent token counts and model state are
 *   committed only after the caller chooses a final prefix of the licensed output. All other
 *   inputs remain unchanged.
 *
 * Execution:
 *   all_rows_greedy_without_penalties=true promises the matching device configs and enables the
 *   raw target_tokens route. A false flag selects the general route and supports mixed rows.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_sparse_drafts_workspace_capacity_bytes().
 */
void speculative_accept_sparse_drafts(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    SpeculativeAcceptExecutionEnvelope envelope, WorkspaceArena& workspace, cudaStream_t stream);

// What a drafter's shares say of the target's tokens (speculative_prepare_draft_columns): the
// chance of a choice is `cover` times its share to the power `sharpness`, over the sum of those
// powers.
struct SpeculativeChoiceLaw {
    float sharpness = 1.0F; // in (0, 4]
    float cover     = 1.0F; // in (0, 1]
};

// A second chain of every row, copied from its own text (speculative_prepare_draft_columns):
// counts[b] tokens, tokens[i,b] for place i, each with the chance misses[i,b] that it fails where
// the chain held before it. `odds` weighs it against a draft that names another token.
struct SpeculativeCopies {
    Tensor tokens; // I32 [T-1,B]
    Tensor misses; // FP32 [T-1,B], in (0,1)
    Tensor counts; // I32 [B], in [0,T-1]
    float odds = 1.0F;
};

/**
 * Op: speculative_prepare_draft_columns
 *
 * speculative_prepare_verify_inputs for a round that verifies the likeliest places of a row's draft
 * tree: the first drafts of its chain and side drafts beside them, chosen among the tokens the
 * drafter weighed for each place.
 *
 * Math / indexing:
 *   Row b's drafter drafted a chain of current_extents[b] drafts and weighed the tokens
 *   choices[:,i,b] for place i with the shares p[c]=probabilities[c,i,b]. The chance of choice c
 *   there is
 *
 *     t(c,i) = law.cover * p[c]^law.sharpness / sum_j p[j]^law.sharpness,
 *
 *   that the chain holds up to place i the product H(i) of the chances of drafts 0..i-1, and that
 *   the choice brings a token H(i)*t(c,i), at most the chain's own there. The row verifies the
 *   min(T-1,room[b]) choices of the largest chances; equal ones: the earlier place, and there the
 *   chain's draft first, then the lower rank. So the chain's are its first E drafts, every other
 *   stands beside one of them, and those m are its side drafts, likeliest first:
 *   chain_extents[b]=E, chain_columns[b]=E+1. A row with whole_chains[b]!=0, or without any chance,
 *   verifies its chain alone, E the least of its extent, T-1 and room[b]. Which drafts are verified
 *   depends on what they are, so an accept that corrects for a proposal distribution
 *   (speculative_accept_sparse_drafts) cannot follow.
 *
 *   With `copies`, row b has a second chain, copies.tokens[:,b]. Let F be the first place where the
 *   two name different tokens. Before it, with h=copies.misses[i,b] and t the chance of the draft,
 *   the draft holds with the chance 1-(1-t)*h and the chances of the other choices are multiplied
 *   by h. Without an F inside both chains the drafter's goes on with the copy past its last
 *   place. At F, with c=copies.odds*(1-h)/h, d=t/(1-t) and w=1+c+d, the draft holds with the
 *   chance d/w, the copy's token with c/w, and the chances of the other choices are divided by
 *   w*(1-t). Past F a chain has the chances of its own tokens alone, 1-h for the copy's. The row
 *   verifies the tree, along the drafter's chain or along the copy's, whose min(T-1,room[b])
 *   largest chances sum to more; of equal sums that with the longer chain, then the drafter's.
 *   The other chain's token at F is the last of equal ones there. copied_drafts[b] is the number
 *   of chain drafts past the drafter's own. A row with whole_chains[b]!=0 has no copy.
 *
 *   With last=E+m, for 0<=j<T:
 *
 *     verify_ids[j,b]      = anchors[b] at j=0 and j>last, the chain's draft j-1 at 0<j<=E, the
 *                            side draft j-E at E<j<=last;
 *     verify_drafts[j-1,b] = verify_ids[j,b], j>0;
 *     positions[j,b]       = base_positions[b]+min(j,last);
 *     places[j,b]          = the same up to j=E, a side draft's base_positions[b]+i+1 for place i;
 *     rope_positions[j,b]  = rope_positions[0,b]+places[j,b]-base_positions[b];
 *     valid_columns[b]     = last+1.
 *
 *   A padding column (j>last) has the last column's place. The law and the order are
 *   choose_draft_columns' on the host (src/models/qwen3_5/program/planning/side_drafts.h).
 *
 * Shapes / effects:
 *   Contiguous I32 but for probabilities, FP32: choices and probabilities [N,K,B] with N in [2,16]
 *   and distinct choices a place, drafts[i,b] one of choices[:,i,b] (else the first stands for it),
 *   drafts [K,B], anchors, base_positions, current_extents (in [0,K]), room, whole_chains,
 *   valid_columns, chain_extents, chain_columns and copied_drafts [B], verify_ids, positions,
 *   places and rope_positions [T,B], verify_drafts [T-1,B], K in [1,15], T in [2,32]. Writes every
 *   element of the outputs; rope_positions[0,:] is an input. No overlap, no workspace.
 */
struct SpeculativeDraftColumns {
    Tensor verify_ids;     // I32 [T,B]
    Tensor verify_drafts;  // I32 [T-1,B]
    Tensor positions;      // I32 [T,B]
    Tensor places;         // I32 [T,B]
    Tensor rope_positions; // I32 [T,B]
    Tensor valid_columns;  // I32 [B]
    Tensor chain_extents;  // I32 [B]
    Tensor chain_columns;  // I32 [B]
    Tensor copied_drafts;  // I32 [B]
};

void speculative_prepare_draft_columns(const Tensor& choices, const Tensor& probabilities,
                                       const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       const Tensor& room, const Tensor& whole_chains,
                                       SpeculativeChoiceLaw law, SpeculativeDraftColumns& out,
                                       cudaStream_t stream,
                                       const SpeculativeCopies* copies = nullptr);

/**
 * Op: speculative_select_accepted_hidden
 *
 * Math / indexing:
 *   out[:,b] = hidden[:,selectors[b],b].
 *
 * Shape / numeric / effects:
 *   hidden is contiguous BF16 [D,T,B], selectors is contiguous I32 [B] with every value in [0,T),
 *   and out is distinct contiguous BF16 [D,B]. The Op exactly copies BF16 bits, writes all of out,
 *   and uses no workspace or other state.
 */
void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        cudaStream_t stream);

/**
 * Op: speculative_place_side_drafts
 *
 * Math / indexing:
 *   For each row b with last_columns[b] != accepted_drafts[b], an accepted side draft's
 *   (SpeculativeSideDrafts):
 *     verify_ids[accepted_drafts[b],b] = verify_ids[last_columns[b],b],
 *     hidden[:,accepted_drafts[b],b]   = hidden[:,last_columns[b],b],
 *   the place its token has in the row's text. Columns 0 to accepted_drafts[b] then hold what the
 *   round accepted, in the text's order, as they do in a round without side drafts.
 *
 * Shape / numeric / effects:
 *   verify_ids is contiguous I32 [T,B], hidden contiguous BF16 [D,T,B], accepted_drafts and
 *   last_columns contiguous I32 [B] with every value in [0,T). A bit-exact copy; every other
 *   column is unchanged. No workspace or other state.
 */
void speculative_place_side_drafts(Tensor& verify_ids, Tensor& hidden,
                                   const Tensor& accepted_drafts, const Tensor& last_columns,
                                   cudaStream_t stream);

/**
 * Op: speculative_place_side_columns
 *
 * Math / indexing:
 *   For each row b with last_columns[b] != accepted_drafts[b], an accepted side draft's:
 *     columns[:,accepted_drafts[b],lanes[b]] = columns[:,last_columns[b],lanes[b]],
 *   as speculative_place_side_drafts does for the rows' hidden states, here for values kept by
 * lane.
 *
 * Shape / numeric / effects:
 *   columns is BF16 [D,T,L] with contiguous columns and any stride between lanes; lanes (distinct,
 *   in [0,L)), accepted_drafts and last_columns (in [0,T)) are contiguous I32 [B]. A bit-exact
 *   copy; every other column is unchanged. No workspace or other state.
 */
void speculative_place_side_columns(Tensor& columns, const Tensor& lanes,
                                    const Tensor& accepted_drafts, const Tensor& last_columns,
                                    cudaStream_t stream);

/**
 * Op: proposal_remap_token_ids
 *
 * Math / indexing:
 *   proposal_tokens[i]' = id_map[proposal_tokens[i]] for every proposal token.
 *
 * Effects:
 *   Updates the contiguous non-empty I32 proposal_tokens vector in place; every input id is in
 *   [0,count), and id_map is a distinct device I32 array [count]. There is no workspace or other
 *   state side effect.
 */
void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map,
                              std::int32_t count, cudaStream_t stream);

/**
 * Op: speculative_place_scatter_hidden
 *
 * Place the accepted side draft's ID and hidden column as in
 * speculative_place_side_drafts. Select the resulting column at accepted[b]
 * into selected[:,b] and store[:,destinations[b]]. Contiguous I32 verify_ids
 * [T,B] and accepted, last_columns, destinations [B]. Both column indices are
 * in [0,T), destination slots in [0,C) are distinct. Disjoint contiguous BF16
 * hidden [D,T,B], selected [D,B] and store [D,C]. Other columns, IDs and slots
 * remain unchanged. No workspace.
 */
void speculative_place_scatter_hidden(Tensor& verify_ids, Tensor& hidden, const Tensor& accepted,
                                      const Tensor& last_columns, const Tensor& destinations,
                                      Tensor& selected, Tensor& store, cudaStream_t stream);

/**
 * Op: speculative_place_scatter_features
 *
 * As speculative_place_scatter_hidden, plus the same side move in each
 * request's pending feature lane. The separate BF16 features [F,T,L] are
 * contiguous within each lane, with a lane stride of at least F*T elements.
 * The contiguous I32 lanes [B] are distinct indices in [0,L). Only column
 * accepted[b] of lane lanes[b] can change. No workspace.
 */
void speculative_place_scatter_features(Tensor& verify_ids, Tensor& hidden, const Tensor& accepted,
                                        const Tensor& last_columns, const Tensor& destinations,
                                        Tensor& selected, Tensor& store, Tensor& features,
                                        const Tensor& lanes, cudaStream_t stream);

/**
 * Op: speculative_select_scatter_hidden
 *
 * selected[:,b] = hidden[:,selectors[b],b]
 * store[:,destinations[b]] = selected[:,b]
 *
 * Exact BF16 copies. Hidden [D,T,B], selected [D,B] and store [D,C] are contiguous
 * and disjoint. Both indices are contiguous I32 [B]. Selectors are in [0,T), and
 * the destination slots in [0,C) are distinct. All other slots remain unchanged.
 * No workspace.
 */
void speculative_select_scatter_hidden(const Tensor& hidden, const Tensor& selectors,
                                       const Tensor& destinations, Tensor& selected, Tensor& store,
                                       cudaStream_t stream);

} // namespace ninferno::ops
