#include "ops/linear/fp8/fp8_dispatch.h"

#include "ninferno/ops/prefill_routes.h"
#include "ops/common/shape_routes.h"
#include "ops/generic/generic_gemm.h"
#include "ops/linear/fp8/fp8_shapes.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/fp8/fp8_policy.h"
#include "ops/common/route_probe.h"
#include "ops/route_pins.h"
#include <array>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {
const std::array kShapes{&kFp8N14336K5120, &kFp8N16384K5120, &kFp8N34816K5120,
                         &kFp8N5120K6144,  &kFp8N5120K17408, &kFp8N248320K5120};

const Fp8LinearShape& resolve_shape(std::int32_t n, std::int32_t k, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("fp8 linear: unsupported policy");
    if (const auto* shape = find_shape(kShapes, n, k)) { return *shape; }
    throw std::invalid_argument("fp8 linear: unsupported shape");
}
} // namespace

bool fp8_linear_registered(std::int32_t n, std::int32_t k) {
    return find_shape(kShapes, n, k) != nullptr;
}

std::size_t fp8_linear_workspace_capacity_bytes(std::int32_t n, std::int32_t k, LinearPolicy policy,
                                                std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("fp8 linear workspace: invalid token interval");
    const auto& shape = resolve_shape(n, k, policy);
    return fp8_a8_allowed(policy) && route_quantized_activations(shape.uses_a8(
                                         min_tokens, prefill_route_tokens(max_tokens)))
               ? fp8_a8_workspace_capacity_bytes(
                     max_tokens, k,
                     shape.partial_capacity_bytes ? shape.partial_capacity_bytes(max_tokens) : 0)
               : 0;
}

void fp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                  WorkspaceArena* workspace, cudaStream_t stream) {
    validate_fp8_weight(weight, "fp8 linear");
    if (x.ne[1] <= 0) throw std::invalid_argument("fp8 linear: T must be positive");
    const auto& shape         = resolve_shape(weight.n, weight.k, policy);
    const std::int32_t tokens = prefill_route_tokens(x.ne[1]);
    bool a8 = fp8_a8_allowed(policy) && route_quantized_activations(shape.uses_a8(tokens, tokens));
    // A route pin decides where no route probe does: a16 keeps BF16 activations (no pin names the
    // FP8 activations of these shapes).
    if (a8 && route_probe_state.quantized_act < 0) {
        if (const auto pinned = pinned_shape_quantized(tokens, std::nullopt)) a8 = *pinned;
    }
    note_shape_activations(tokens, std::nullopt, a8);
    if (!a8) {
        if (!fp8_narrow_generic(weight.qtype, weight.k, x.ne[1]))
            return shape.a16(x, weight, out, stream);
        return generic::run(generic::store_call(x, weight, out), LinearPolicy::A16Only, nullptr,
                            stream);
    }
    if (workspace == nullptr)
        throw std::invalid_argument("fp8 A8 linear requires caller workspace");
    auto scope         = workspace->scope();
    const auto scratch = allocate_fp8_a8_workspace(
        *workspace, x.ne[1], weight.k,
        shape.partial_capacity_bytes ? shape.partial_capacity_bytes(x.ne[1]) : 0);
    shape.a8(x, weight, out, scratch, stream);
}
} // namespace ninferno::ops::detail
