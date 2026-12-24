#pragma once

// The widths of a prompt's calls whose sums go by the width (ninferno/ops/prefill_routes.h).

#include "core/weight.h"
#include "ninferno/ops/linear.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring_shape.h"

#include <cstdint>

namespace ninferno::test {

// The widest prefill call of `weight` that runs on the int8 ring tile; 0 where none does, and a
// token's bytes are the same in a call of any width.
inline std::int32_t ring_prefill_tokens(const Weight& weight, ops::LinearPolicy policy) {
    namespace generic          = ops::detail::generic;
    const generic::Route route = generic::select_route(
        {weight.qtype, policy, weight.n, weight.k, generic::Epilogue::Store}, weight, 17, true);
    return route.family == generic::Family::RingMma ? generic::ring_pass_tokens(route.schedule) : 0;
}

} // namespace ninferno::test
