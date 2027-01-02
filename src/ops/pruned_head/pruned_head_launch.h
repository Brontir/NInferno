#pragma once

#include "core/cuda_stream.h"
#include "ninferno/ops/head_copy_tile.h"
#include "ninferno/ops/pruned_head.h"
#include "ops/generic/generic_gemm.h"

#include <cstdint>
#include <optional>

namespace ninferno::ops::detail {

// A round gains what the copy leaves of a whole head's time (head_copy_leaves) less what its kept
// rows take. The gains add up, to kMostCredit of a whole head's time at most. Where they fall below
// nought the count begins again, and rounds that compute every row come before one tries the bound:
// none the first time, then 1, 3, 7, 15 and at last kRestRounds. Each round with the most credit
// halves the next rest.
inline constexpr std::int32_t kRestRounds = 31;
inline constexpr float kMostCredit        = 0.25F;
// A kept row lies alone and takes half as much again as a row of the whole head.
inline constexpr float kLoneRow = 1.5F;

// The order in which a register-MMA route sums a logit: its warps along K (1, 2, 4, 8 or 16) and
// the blocks of its cluster.
struct SumOrder {
    int k_warps = 1;
    int ranks   = 1;
};

// The order in which pruned_head() sums the head at this width: ops::linear's own, but for a route
// with one warp on all of K past 16 columns, in whose place it takes eight warps. Not so inside the
// invariant profile, where a token has one order at every width. None where the route's order is
// none the op has: the call is not its own.
[[nodiscard]] std::optional<SumOrder> head_order(const Weight& head, std::int32_t columns,
                                                 const WorkspaceArena& workspace);

// pruned_head() for a head summed in `order`, its copy read by `copy` (null: the board's own form,
// head_copy_tile).
void pruned_head_in_order(const Tensor& hidden, const Weight& head, const HeadBound& bound,
                          Tensor& logits, const HeadReading& reading, SumOrder order,
                          cudaStream_t stream, std::optional<HeadCopyTile> copy = {});

// What the kernels of a pruned_head() call share.
struct PrunedHeadCall {
    generic::GemmArgs head;
    generic::GemmArgs copy;
    const float* errors = nullptr;
    const void* hidden  = nullptr; // BF16 [k, columns]
    void* logits        = nullptr; // BF16 [rows, columns]
    std::int32_t rows = 0, k = 0, columns = 0;
    HeadReading reading;
    // What the copy leaves of a whole head's time (head_copy_leaves).
    float leaves = 0.0F;
    // The bound's scratch: the rounds still to sit out, those the next rest has and the credit,
    // for calls of this width, which outlive the call; the count of the rows kept (below zero: all,
    // unlisted) and their list; a column's |h| and bar; the best row of each turn of sixteen in
    // each column.
    std::int32_t* rest  = nullptr;
    std::int32_t* pause = nullptr;
    float* credit       = nullptr;
    std::int32_t* count = nullptr;
    std::int32_t* kept  = nullptr;
    float* norms        = nullptr;
    float* bars         = nullptr;
    std::int32_t* best  = nullptr; // [turns, columns]
    std::int32_t turns  = 0;       // whole 16-byte vectors
};

// The planes of a Q6_G64_FP16 copy and its rows' errors.
struct HeadBoundPlanes {
    std::uint8_t* codes  = nullptr;
    std::uint8_t* high   = nullptr;
    std::uint8_t* scales = nullptr;
    float* errors        = nullptr;
    std::int32_t groups  = 0; // of 64 values a row, the padding's too
};

void head_bound_launch(const void* head, std::int32_t rows, std::int32_t k,
                       const HeadBoundPlanes& out, cudaStream_t stream);

void pruned_head_launch(const PrunedHeadCall& call, SumOrder order, HeadCopyTile copy, int sm_count,
                        cudaStream_t stream);

} // namespace ninferno::ops::detail
