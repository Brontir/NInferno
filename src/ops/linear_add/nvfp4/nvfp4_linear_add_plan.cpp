#include "ops/linear_add/nvfp4/nvfp4_linear_add_plan.h"
#include "core/weight.h"

#include "ninferno/ops/prefill_routes.h"
#include "ops/common/route_probe.h"
#include "ops/generic/generic_gemm.h"
#include "ops/linear/nvfp4/nvfp4_layout.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {

enum class Nvfp4LinearAddRoute : std::uint8_t {
    A16,
    A16Exact, // A16Only: tensor-core A16 invariant in T (nvfp4_a16_exact.cuh)
    A4,
};

// A16Only is the exact contract (ActivationMode::Exact): one token-invariant A16 route at every
// width. AllowA8 has no 8-bit form here and keeps the tuned A16 routes, but for a prefill call of
// 17 tokens or more, which the wrapper hands to the generic W4A8 (generic::owned_prefill_w4a8).

// Speculative verify of 2..8 tokens takes the exact family's reg_mma route: RTX 5090, Qwen3.8-27B
// NVFP4 (an nsys census, MTP3 at 24K): SwiGLU 34816x5120 at T = 4 64.8 us against the small-T fused
// 69.2, down 5120x17408 34.1 against SIMT 41.9. Serve (two rounds each): MTP3 24K
// 174.9 -> 182.8 t/s, MTP3 C1 (T = 4) +5 %, DFlash 5 C1 (T = 6) +6 %; at T = 16 (MTP3 C4) it
// lost 5 %, so wider calls keep their routes.
// A route probe forcing the quantized route keeps it (fused activation routes test).
constexpr std::int32_t kNvfp4AddVerifyExactMaxTokens = 8;

bool nvfp4_verify_exact(std::int32_t tokens) {
    return tokens >= 2 && tokens <= kNvfp4AddVerifyExactMaxTokens &&
           route_probe_state.quantized_act != 1;
}

// The first width of the A4 route under AllowA4: 8 from the A16 / A4 selection of "select measured
// nvfp4 activation routes" (no board or timing in the repository); K = 6144's edge moved from 7 to
// 17 with no stated timing.
constexpr std::int32_t kNvfp4AddFirstA4TokensK6144 = 17;
constexpr std::int32_t kNvfp4AddFirstA4Tokens      = 8;

Nvfp4LinearAddRoute resolve_route(std::int32_t output_rows, std::int32_t input_rows,
                                  LinearPolicy policy, std::int32_t tokens) {
    if (tokens <= 0 || !nvfp4_linear_add_registered(output_rows, input_rows)) {
        throw std::invalid_argument("nvfp4 linear_add: unsupported shape");
    }
    tokens = prefill_route_tokens(tokens);
    if (policy == LinearPolicy::A16Only || nvfp4_verify_exact(tokens)) {
        return Nvfp4LinearAddRoute::A16Exact;
    }
    if (policy == LinearPolicy::AllowA8) { return Nvfp4LinearAddRoute::A16; }
    if (!allows_a4(policy)) { throw std::invalid_argument("nvfp4 linear_add: unsupported policy"); }
    const std::int32_t first_a4 =
        input_rows == 6144 ? kNvfp4AddFirstA4TokensK6144 : kNvfp4AddFirstA4Tokens;
    return route_quantized_activations(tokens >= first_a4) ? Nvfp4LinearAddRoute::A4
                                                           : Nvfp4LinearAddRoute::A16;
}

// A16Exact outside A16Only is the verify band (nvfp4_verify_exact): the exact kernel at 2..8 tokens
// under a policy that is not the exact contract, recorded as a16_verify.
const char* route_name(Nvfp4LinearAddRoute route, LinearPolicy policy) {
    switch (route) {
    case Nvfp4LinearAddRoute::A16:
        return "a16";
    case Nvfp4LinearAddRoute::A16Exact:
        return policy == LinearPolicy::A16Only ? "a16_exact" : "a16_verify";
    case Nvfp4LinearAddRoute::A4:
        return "a4";
    }
    return "?";
}


} // namespace

std::size_t nvfp4_linear_add_workspace_capacity_bytes(std::int32_t output_rows,
                                                      std::int32_t input_rows, LinearPolicy policy,
                                                      std::int32_t min_tokens,
                                                      std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("nvfp4 linear_add workspace: invalid token interval");
    }
    (void)resolve_route(output_rows, input_rows, policy, min_tokens);
    return resolve_route(output_rows, input_rows, policy, max_tokens) == Nvfp4LinearAddRoute::A4
               ? nvfp4_a4_workspace_capacity_bytes(max_tokens, input_rows)
               : 0;
}

void nvfp4_linear_add_dispatch(const Tensor& x, const Weight& weight, Tensor& residual,
                               LinearPolicy policy, WorkspaceArena& workspace,
                               cudaStream_t stream) {
    const Nvfp4LinearAddRoute route = resolve_route(weight.n, weight.k, policy, x.ne[1]);
    generic::record_projection_route("linear_add", route_name(route, policy), x.ne[1], weight.n,
                                     weight.k);
    if (route == Nvfp4LinearAddRoute::A16Exact) {
        nvfp4_linear_add_exact_launch(x, weight, residual, stream);
        return;
    }
    if (route == Nvfp4LinearAddRoute::A16) {
        nvfp4_linear_add_a16_launch(x, weight, residual, stream);
        return;
    }
    auto scope                     = workspace.scope();
    const Nvfp4A4Workspace scratch = allocate_nvfp4_a4_workspace(workspace, x.ne[1], weight.k);
    nvfp4_linear_add_a4_launch(x, weight, residual, scratch, stream);
}

} // namespace ninferno::ops::detail
