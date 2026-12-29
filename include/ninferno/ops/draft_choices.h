#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace ninferno::ops {

// The tokens a draft step reports for each row: its draft and the seven next best.
inline constexpr std::int32_t kDraftChoices = 8;

// What a draft step reports besides its draft: I32 and FP32 [kDraftChoices, B], and the Op's I32
// [>= B] counters, zero between calls.
struct DraftChoices {
    Tensor tokens;
    Tensor probabilities;
    Tensor arrived;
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

/**
 * Whether chains that have `done` drafts each draft one more.
 *
 * A row's chance to hold so far is the product of its drafts' probabilities, kept in held[b] from
 * step to step (written whole at done == 1). A row below `row_floor` ends its chain here, and all
 * end where the chances of the rows that go on come to less than `floor` a row: extents[b] becomes
 * `done`. Otherwise sets `next` (DecodeGraphDefinition::part). A row whose extents[b] <= done has
 * ended before.
 *
 * Where run_all[0] is not 0, `next` is set in any case and the chains end as they would.
 *
 * probabilities is draft_choices' FP32 [kDraftChoices,B] of the last step; held FP32 and extents
 * I32 are contiguous [B], run_all I32 [1]. Deterministic.
 */
void draft_chain_continue(const Tensor& probabilities, std::int32_t done, float floor,
                          float row_floor, const Tensor& run_all, Tensor& held, Tensor& extents,
                          cudaGraphConditionalHandle next, cudaStream_t stream);

} // namespace ninferno::ops
