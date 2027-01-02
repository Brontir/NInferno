#pragma once

// The widths of a prompt's calls whose sums go by the width (ninferno/ops/prefill_routes.h).

#include "core/weight.h"
#include "ninferno/ops/linear.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring_shape.h"

#include <cstdint>

namespace ninferno::test {

// The widest prefill call of `weight` that runs on the int8 ring tile, or without a tensor core for
// integers (Volta) on its FP16 one (kVoltaHmmaMaxTokens); 0 where none does, and a token's bytes
// are the same in a call of any width.
inline std::int32_t narrow_prefill_tokens(const Weight& weight, ops::LinearPolicy policy) {
    namespace generic          = ops::detail::generic;
    const generic::Route route = generic::select_route(
        {weight.qtype, policy, weight.n, weight.k, generic::Epilogue::Store}, weight, 17, true);
    if (route.family == generic::Family::RingMma) {
        return generic::ring_pass_tokens(route.schedule);
    }
    const generic::Problem problem{weight.qtype, policy, weight.n, weight.k,
                                   generic::Epilogue::Store};
    const bool tiled =
        generic::select_route(problem, weight, 2048, true).family == generic::Family::TiledMma;
    return tiled && route.family == generic::Family::RegisterMma &&
                   !ninferno::device_class().features.mma_tensor
               ? generic::kVoltaHmmaMaxTokens
               : 0;
}

} // namespace ninferno::test
