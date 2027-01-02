#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninferno/ops/sampling.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninferno::ops {

// The tokens a draft step reports for each row: its draft and the seven next best.
inline constexpr std::int32_t kDraftChoices = 8;

// What the target draws by where a step's drafts will stand (sampling.h): its noise, and the
// request's penalties and bias. A row has `steps` columns, one after another: column b is step
// s = b % steps of row r = b / steps, and its draft follows the token at place
// positions[r] + offset + s.
struct DraftNoise {
    const SamplingConfig* configs = nullptr; // [B / steps], as sample()'s; null: none
    Tensor positions;                        // I32 [B / steps]
    std::int32_t offset = 0;
    float weight        = 0.0F; // of the noise against the drafter's own probabilities
    std::int32_t steps  = 1;
};

// What a draft step reports besides its draft: I32 and FP32 [kDraftChoices, B], and the Op's I32
// [>= B] counters, zero between calls.
struct DraftChoices {
    Tensor tokens;
    Tensor probabilities;
    Tensor arrived;
    DraftNoise noise;
};

// Transient capacity of draft_choices for `rows` logits a column and up to `batch` columns.
[[nodiscard]] std::size_t draft_choices_workspace_bytes(std::int32_t rows, std::int32_t batch);

/**
 * A draft step's tokens from the drafter's logits: the draft, and what it might have been instead.
 *
 *   v_0, v_1, ...      the first `rows` rows of column b in descending order of
 *                      float(logits[v,b]), equal values by the lower row, a NaN as -inf
 *                      (argmax()'s order);
 *   tokens[r,b]        = id_map[v_r], or v_r where id_map is null;
 *   probabilities[r,b] = exp(logits[v_r,b]) / sum_{v < rows} exp(logits[v,b]);
 *   next[b]            = tokens[0,b], what argmax() and proposal_remap_token_ids() give.
 *
 * With choices.noise, a column whose row's configs[r].temperature T is positive reports the same
 * eight tokens weighed by what the target will draw: with E_r the noise of token v_r at that place
 * (sampling.h) and p_r its probability above,
 *
 *   w_r = p_r * E_r^(-noise.weight * T),
 *
 * the tokens go by descending w, equal ones by the rank above, their probabilities are the w scaled
 * to the sum of the eight p, and next[b] is the first. A column whose best logit is infinite has no
 * noise.
 *
 * Where configs[r] has a penalty or a bias, at any temperature, w_r is p_r * e^(d_r) * E_r^(...)
 * with d_r what sample() would add to the logit of token v_r from the counts as they stand (the
 * row's committed tokens, none of its drafts), -80 at the least. The eight are still the best of
 * the plain logits. The w are then scaled to m / (1 - sum p + m), m the sum of the p_r * e^(d_r):
 * the other tokens keep their logits. A token mask is not read.
 *
 * logits is contiguous BF16 [R,B] with 8 <= rows <= R and rows <= 2^20, tokens past `rows` being
 * none a draft may have; id_map is null or a device I32 [rows] array; next is contiguous I32 [B],
 * tokens I32 and probabilities FP32 [8,B] (rank fastest), all completely written. A column whose
 * best logit is infinite has no probabilities (NaN).
 *
 * One launch: each block takes a tile of a column's rows, and the last block of a column merges
 * its tiles. `arrived`, contiguous I32 [>= B], counts them: zero before the first call, zero again
 * after each, so one buffer serves every call on a stream and nothing else writes it.
 *
 * The inputs are unchanged and no output overlaps them. Transient storage:
 * draft_choices_workspace_bytes(). Numeric: FP32 exponentials and sums in a fixed order, so equal
 * logits give equal bytes.
 */
void draft_choices(const Tensor& logits, std::int32_t rows, const std::int32_t* id_map,
                   Tensor& next, DraftChoices& choices, WorkspaceArena& workspace,
                   cudaStream_t stream);

// Same contract as draft_choices on logits transformed by logit_softcap
// and rounded back to BF16. Leaves logits unmodified. Returns false
// without writing anything when the grid is too small to fuse.
bool try_capped_draft_choices(const Tensor& logits, std::int32_t rows, const std::int32_t* id_map,
                              Tensor& next, DraftChoices& choices, WorkspaceArena& workspace,
                              float cap, float scale, cudaStream_t stream);

/**
 * Whether chains that have `done` drafts each draft one more.
 *
 * A row's chance to hold so far is the product of its drafts' probabilities, kept in held[b] from
 * step to step (written whole at done == 1). A row below `row_floor` ends its chain here, and all
 * end where the chances of the rows that go on come to less than `floor` a row: extents[b] becomes
 * `done`. So it does for a row with caps[b] <= done, which wants no more drafts than that and adds
 * nothing to the others' chances. Otherwise sets `next` (DecodeGraphDefinition::part). A row whose
 * extents[b] <= done has ended before.
 *
 * Where run_all[0] is not 0, `next` is set in any case and the chains end as they would.
 *
 * probabilities is draft_choices' FP32 [kDraftChoices,B] of the last step; held FP32 and extents
 * I32 are contiguous [B], caps I32 [B], run_all I32 [1]. Deterministic.
 */
void draft_chain_continue(const Tensor& probabilities, std::int32_t done, float floor,
                          float row_floor, const Tensor& caps, const Tensor& run_all, Tensor& held,
                          Tensor& extents, cudaGraphConditionalHandle next, cudaStream_t stream);

} // namespace ninferno::ops
