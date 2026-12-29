#include "ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.h"

#include "core/weight.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm.h"
#include "ops/linear/fp8/fp8_policy.h"

#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_geometry.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail {

bool fp8_linear_swiglu_registered(std::int32_t gate_up_rows, std::int32_t k) noexcept {
    return gate_up_rows == Fp8N34816K5120::kOutputRows && k == Fp8N34816K5120::kInputRows;
}

namespace {

enum class Fp8LinearSwiGluRoute : std::uint8_t {
    A16,
    A8,
};

Fp8LinearSwiGluRoute resolve_route(LinearPolicy policy, std::int32_t tokens) {
    if (tokens <= 0) { throw std::invalid_argument("fp8 linear_swiglu: T must be positive"); }
    tokens = prefill_route_tokens(tokens);
    if (policy == LinearPolicy::A16Only) { return Fp8LinearSwiGluRoute::A16; }
    if (!allows_a8(policy)) {
        throw std::invalid_argument("fp8 linear_swiglu admits only A16 or A8");
    }
    if (!fp8_a8_allowed(policy)) { return Fp8LinearSwiGluRoute::A16; }
    return tokens >= 5 ? Fp8LinearSwiGluRoute::A8 : Fp8LinearSwiGluRoute::A16;
}

void launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (fp8_narrow_generic(weight.qtype, weight.k, x.ne[1])) {
        return generic::run(generic::swiglu_call(x, weight, out), LinearPolicy::A16Only, nullptr,
                            stream);
    }
    if (x.ne[1] == 1) return fp8_linear_swiglu_decode_launch(x, weight, out, stream);
    if (x.ne[1] <= 4) return fp8_linear_swiglu_small_t_launch(x, weight, out, stream);
    fp8_linear_swiglu_matrix_launch(x, weight, out, stream);
}

} // namespace

std::size_t fp8_linear_swiglu_workspace_capacity_bytes(LinearPolicy policy, std::int32_t min_tokens,
                                                       std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("fp8 linear_swiglu workspace: invalid token interval");
    }
    (void)resolve_route(policy, min_tokens);
    return resolve_route(policy, max_tokens) == Fp8LinearSwiGluRoute::A8
               ? fp8_a8_workspace_capacity_bytes(
                     max_tokens, Fp8N34816K5120::kInputRows,
                     fp8_linear_swiglu_partial_capacity_bytes(max_tokens))
               : 0;
}

void fp8_linear_swiglu_dispatch(const Tensor& x, const Weight& weight, Tensor& out,
                                LinearPolicy policy, WorkspaceArena& workspace,
                                cudaStream_t stream) {
    if (resolve_route(policy, x.ne[1]) == Fp8LinearSwiGluRoute::A16) {
        launch_a16(x, weight, out, stream);
        return;
    }
    fp8_linear_swiglu_a8_launch(x, weight, out, workspace, stream);
}

} // namespace ninferno::ops::detail
