#pragma once

#include "core/arena.h"
#include "core/cuda_stream.h"
#include "core/device_class.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "ninferno/ops/sampling.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::ops {

// A decode round reads an output head's best token in every column, or its 64 best, and computes
// all of its rows. pruned_head() leaves out the rows that provably are not among them.
//
// For a row w = q + e, with q its Q6 copy, and a column h
//
//     <w, h>  <=  <q, h> + |e| |h|                                             (Cauchy-Schwarz)
//
// so one pass over the copy, two fifths of a BF16 head's bytes, bounds every logit from above. The
// least of any k logits of a column bounds its k-th best from below. A row whose upper bound lies
// under that bar in every column is out; the others are computed from the head itself, in an
// order of sums of ops::linear(). The roundings of the three sums and of their BF16 results are
// part of the bound (ops/pruned_head/pruned_head.cu).

// The widest call, in columns: as far as it was timed.
inline constexpr std::int32_t kPrunedHeadColumns = 32;
// The most tokens HeadReading::suppress takes.
inline constexpr std::int32_t kPrunedHeadSuppressed = 8;

// What the op keeps on the device beside a head, in one allocation: the copy, above every row's
// |e| the roundings that grow with |h|, and its scratch. One call at a time.
struct HeadBound {
    Weight copy;
    Tensor errors; // FP32 [rows]
    DeviceSpan scratch;
};

// Whether a head can have one: BF16, whole groups along K, whole vectors along the rows, on a
// device whose tensor cores take BF16. This and the bytes are the memory plan's too, which links
// no Op.
[[nodiscard]] inline bool head_bound_supports(QType format, std::int32_t rows, std::int32_t k) {
    return format == QType::BF16 && rows > 0 && rows % 8 == 0 && k > 0 && k % 64 == 0 &&
           device_class().features.mma_bf16_native;
}

// The parts of its storage, each a multiple of 256 bytes.
struct HeadBoundBytes {
    std::size_t copy    = 0;
    std::size_t errors  = 0;
    std::size_t scratch = 0;

    [[nodiscard]] std::size_t total() const { return copy + errors + scratch; }
};

[[nodiscard]] inline WeightGeometry head_copy_geometry(std::int32_t rows, std::int32_t k) {
    const std::uint64_t shape[]{static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(k)};
    return weight_geometry(QType::Q6_G64_FP16, QuantLayout::RowSplit, shape);
}

// The rows' sixteens, whose best rows the scratch holds, in whole 16-byte vectors.
[[nodiscard]] constexpr std::int32_t head_bound_turns(std::int32_t rows) {
    return (rows + 63) / 64 * 4;
}

// 0.79 bytes a weight in all.
[[nodiscard]] inline HeadBoundBytes head_bound_bytes(std::int32_t rows, std::int32_t k) {
    const auto aligned     = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    const std::size_t each = aligned(static_cast<std::size_t>(rows) * 4); // FP32 or int32 a row
    return {.copy   = aligned(head_copy_geometry(rows, k).bytes),
            .errors = each,
            // Three numbers for each of three widths, and a count; |h| and the bar of a column; the
            // rows kept; the turns' best rows.
            .scratch = 256 + kPrunedHeadColumns * 8 + each +
                       static_cast<std::size_t>(head_bound_turns(rows)) * kPrunedHeadColumns * 4};
}

// The bound of a head in `storage` (head_bound_bytes, 256-byte aligned), which it views, and its
// contents, once the head's own are on the device.
[[nodiscard]] HeadBound head_bound_view(std::int32_t rows, std::int32_t k, DeviceSpan storage);
void fill_head_bound(const Weight& head, const HeadBound& bound, cudaStream_t stream);

// What is read of the logits: of a column its best token where the column's lane is greedy, else
// the lane's best top_k, 64 at most, after its penalties and bias.
struct HeadReading {
    std::int32_t token_domain     = 0;       // the rows below it alone are read
    const SamplingConfig* configs = nullptr; // device-resident, one a lane; null: every lane greedy
    std::int32_t lane_columns     = 1;       // column t is lane t / lane_columns'
    // The columns' own tokens (device I32 [T]), a round's drafts among them, which a lane's
    // penalties count. Required with `configs`.
    const std::int32_t* ids = nullptr;
    // logit_softcap(softcap) comes before the reading (0: none). It is monotone, but it may make
    // one value of two.
    float softcap = 0.0F;
    // The rows suppress_tokens() overwrites before the reading. None of them may set a bar: it
    // would lie above rows that are read.
    std::int32_t suppressed[kPrunedHeadSuppressed]{};
    std::int32_t suppressed_count = 0;

    // False for more tokens than fit: such a reading takes the whole head.
    [[nodiscard]] bool suppress(std::span<const std::int32_t> tokens) {
        if (tokens.size() > static_cast<std::size_t>(kPrunedHeadSuppressed)) { return false; }
        for (const std::int32_t token : tokens) { suppressed[suppressed_count++] = token; }
        return true;
    }
};

/**
 * The logits of `hidden` (BF16 [k, T]) for such a reading: the rows it can come to hold the bits
 * ops::linear(hidden, head, logits) with `workspace` gives them, every other one of `logits` (BF16
 * [rows, T]) the lowest finite value. Past 16 columns, outside the invariant profile, they are the
 * bits of the register MMA with eight warps where ops::linear takes a route with one (the staged
 * tiles): in that order all rows take no longer here than there. All rows are computed when a lane
 * reports log probabilities, has a token mask or may raise a logit, and for some rounds after
 * rounds in which the bound held back too few rows to pay for itself.
 *
 * Returns false, and launches nothing, for a call wider than kPrunedHeadColumns and where the
 * head's own route at this width sums in an order the op does not have.
 */
[[nodiscard]] bool pruned_head(const Tensor& hidden, const Weight& head, const HeadBound& bound,
                               Tensor& logits, const HeadReading& reading,
                               const WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninferno::ops
