#pragma once

#include "core/weight.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_wide.h"
#include "ops/generic/registered_claim.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/fp8/fp8_policy.h"
#include "ops/linear_swiglu/q4a8/q4a8_linear_swiglu.h"

#include <cstddef>
#include <cstdint>

namespace ninferno::test {

// Workspace capacity queries cover both route profiles (ninferno/ops/prefill_routes.h). On the
// cards where int8 prefill activations pay (prefill_a8_format), a Q4/Q5/Q6 G64 call of 17 columns
// or more takes the int8 tiers only inside a prefill: outside one it runs A16 within a query sized
// for both, so its high water may stay below the query. Everywhere else the two must match.
inline bool qx_query_covers_prefill_a8(QType qtype, std::int32_t columns) {
    if (ops::prefill_routes_active()) return false;
    // ninfer-all's dedicated int8 kernels (q4a8) run inside a prefill only, from 128 columns.
    if (columns >= 128 && ((qtype == QType::Q4_G64_FP16 && ops::detail::q4a8_swiglu_pays()) ||
                           ((qtype == QType::Q4_G64_FP16 || qtype == QType::Q5_G64_FP16) &&
                            ops::detail::a8_add_pays()))) {
        return true;
    }
    return (qtype == QType::Q4_G64_FP16 || qtype == QType::Q5_G64_FP16 ||
            qtype == QType::Q6_G64_FP16) &&
           ops::detail::generic::prefill_a8_format(qtype) &&
           columns >= ops::detail::generic::kQ8PrefillA8Tokens;
}

// Nor need a call its shape's own kernels run, which take no workspace, match a query sized for the
// routes a start's duel may give it to.
inline bool query_covers_duel(const ops::detail::generic::Problem& problem, std::int32_t columns) {
    return ops::detail::generic::registered_workspace_bytes(problem, columns, columns) > 0;
}

// Nor a call of 17 columns or more of a format the wide tile reads: a query by the format holds
// its planes and the ring tile's, and a call takes one of the two, or its shape's own kernels.
inline bool query_covers_prefill_tiles(QType qtype, std::int32_t columns) {
    return ops::detail::generic::wide_supports(qtype) &&
           columns >= ops::detail::generic::kPrefillBandMinTokens;
}

// FP8 with a multiplier a row does where its registered shapes have no kernels of their own: there
// they are the generic path's.
inline bool fp8_query_covers_tiles(QType qtype, std::int32_t columns) {
    return ops::detail::fp8_row_scaled(qtype) && !ops::detail::fp8_shape_kernels(qtype) &&
           query_covers_prefill_tiles(qtype, columns);
}

// Nor a prompt's call of an NVFP4 matrix read as two FP4 rows (ops/fp4_pairs): it holds the wide
// tile's planes and uses less.
inline bool query_covers_fp4_pairs(QType qtype, std::int32_t rows) {
    return qtype == QType::NVFP4 &&
           ops::detail::generic::fp4_pairs_take(ops::detail::generic::WeightCodec::Nvfp4,
                                                ops::detail::generic::Epilogue::Store, rows);
}

// Under the invariant route profile (--activations exact) a query covers every narrower call as
// well: the last pass of a wide one may be of any width.
inline bool workspace_query_holds(std::size_t peak, std::size_t query, bool covers_more) {
    return covers_more || ops::invariant_routes_active() ? peak <= query : peak == query;
}

} // namespace ninferno::test
