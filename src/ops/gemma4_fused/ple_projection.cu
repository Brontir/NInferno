#include "ninferno/ops/gemma4_ple_output.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/pdl.cuh"
#include "core/weight_walk.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/route_authorities.h"
#include "ops/linear/linear_registry.h"
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ninferno::ops {
namespace {
// One row tile gives twice the CTA count of a two-row schedule.
// Once the token grid grows, each additional CTA requests the same
// weight partition again. Retain the original Store in that case.
constexpr bool ple_return_span(int row_warps, int tokens) {
    return row_warps == 1 ? tokens <= 8 : row_warps == 2;
}

static_assert(ple_return_span(1, 8));
static_assert(!ple_return_span(1, 9));
static_assert(ple_return_span(2, 9));
static_assert(ple_return_span(2, 64));

// K256 is eight consecutive steps. Each K warp owns one, two or four.
// Preserve the original fragments and reduction order for the selected split.
template <int WM, int WK, int NT>
__global__ void __launch_bounds__(WM* WK * 32)
    ple_return_kernel(const std::uint8_t* codes, const __nv_bfloat16* x, __nv_bfloat16* out,
                      int rows, int tokens) {
    namespace g     = detail::generic;
    constexpr int k = 256;
    static_assert(WK == 2 || WK == 4 || WK == 8);
    constexpr int steps = 8 / WK;
    const int lane      = int(threadIdx.x) & 31;
    const int warp      = int(threadIdx.x) / 32;
    const int wm = warp / WK, wk = warp % WK;
    const int quad  = lane & 3;
    const int row   = (int(blockIdx.x) * WM + wm) * 16 + lane / 4;
    const int first = int(blockIdx.y) * NT * 8;
    const g::GemmArgs a{.k = k, .codes = codes};
    g::Bf16Decoder::Run runs[steps][1][1][2];
#pragma unroll
    for (int j = 0; j < steps; ++j) {
        const int at     = (wk + j * WK) * 32 + quad * 8;
        runs[j][0][0][0] = g::Bf16Decoder::load(a, row, at);
        runs[j][0][0][1] = g::Bf16Decoder::load(a, row + 8, at);
    }
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const __nv_bfloat16* cols[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
        const int col = first + 8 * u + lane / 4;
        cols[u]       = col < tokens ? x + col * k : nullptr;
    }
    float acc[1][1][NT][4] = {};
#pragma unroll
    for (int j = 0; j < steps; ++j) {
        g::mma_step<g::Bf16Decoder, NT, 2, 1, 1>(acc, runs[j], cols, (wk + j * WK) * 32, quad, k);
    }
    // Reduce the two eight-row halves independently. Each float2 holds
    // adjacent token columns of one row. All warps publish before either
    // reducing warp reads. The row pairs never share an output position.
    __shared__ float2 part[WM][NT][2][WK][32];
#pragma unroll
    for (int u = 0; u < NT; ++u) {
        auto* f                  = acc[0][0][u];
        part[wm][u][0][wk][lane] = make_float2(f[0], f[1]);
        part[wm][u][1][wk][lane] = make_float2(f[2], f[3]);
    }
    __syncthreads();
    if (wk >= 2) return;
#pragma unroll
    for (int u = 0; u < NT; ++u) {
        auto v = part[wm][u][wk][0][lane];
#pragma unroll
        for (int w = 1; w < WK; ++w) {
            auto q = part[wm][u][wk][w][lane];
            v.x += q.x;
            v.y += q.y;
        }
        int t = first + 8 * u + 2 * quad;
        int r = row + wk * 8;

        if (t < tokens) out[t * rows + r] = __float2bfloat16_rn(v.x);
        if (t + 1 < tokens) out[(t + 1) * rows + r] = __float2bfloat16_rn(v.y);
    }
}
} // namespace

bool try_gemma4_ple_output(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                           WorkspaceArena& workspace, cudaStream_t stream) {
    namespace g = detail::generic;
    const int n = weight.n, k = weight.k, t = x.ne[1];
    if (t < 1 || t > 64 || n < 32 || n > std::numeric_limits<int>::max() / t || n % 32 ||
        k != 256 || weight.qtype != QType::BF16 || weight.layout != QuantLayout::Contiguous ||
        weight.padded_shape[1] != k || !aligned_to(weight.qdata, 16) || weight.k_order ||
        weight.payload_bytes < std::size_t(n) * k * 2 || !device_class().features.mma_tensor)
        return false;
    const auto plane = [&](const Tensor& v, int rows) {
        return v.dtype == DType::BF16 && v.ne[0] == rows && v.ne[1] == t && v.ne[2] == 1 &&
               v.ne[3] == 1 && aligned_to(v.data, 16) && v.is_contiguous();
    };
    if (!plane(x, k) || !plane(out, n) || overlaps(out, x) ||
        overlaps(weight.qdata, std::size_t(n) * k * 2, x.data, x.bytes()) ||
        overlaps(weight.qdata, std::size_t(n) * k * 2, out.data, out.bytes()))
        return false;

    // Ask the same question as the standalone linear call. A different warp
    // split can change rounding, even for one token.
    const auto decision = detail::linear_decision(weight, policy, t);
    if (decision.claim == detail::LinearClaim::Owned || !g::supports(weight)) return false;
    const g::ScopedFollowed followed(WeightWalk::reads_ahead(stream));
    const g::Problem problem{weight.qtype, decision.policy, n, k, g::Epilogue::Store};
    const auto call = g::store_call(x, weight, out);
    g::tune_dense(problem, call, stream);
    const auto free = workspace.capacity() - workspace.used();
    const auto at   = reinterpret_cast<std::uintptr_t>(workspace.base()) + workspace.used();
    const auto pad  = (-at) & std::uintptr_t(255);
    const g::CallLayout layout{
        .ldx = k, .tokens = t, .rows = n, .workspace_free = free >= pad ? free - pad : 0};
    const auto selected = g::launch_answer(problem, weight, prefill_routes_active(), layout);
    if (selected.executed.family != g::Family::RegisterMma) return false;
    const auto s = g::rmma_schedule_info(selected.executed.schedule);
    if (s.m_tiles != 1 || s.cluster != 1 || !ple_return_span(s.warps_m, t)) return false;
    const auto launch = [&]<int WM, int WK, int NT>() {
        const auto* w  = static_cast<const std::uint8_t*>(weight.qdata);
        const auto* in = static_cast<const __nv_bfloat16*>(x.data);
        auto* dst      = static_cast<__nv_bfloat16*>(out.data);
        const dim3 grid(n / (WM * 16), (t + 8 * NT - 1) / (8 * NT));
        constexpr int threads = WM * WK * 32;
        auto kernel           = ple_return_kernel<WM, WK, NT>;
        if (pdl::supported() && t <= g::kPdlPrefetchMaxTokens) {
            CUDA_CHECK(
                pdl::launch_dependent({grid, dim3(threads), 0, stream}, kernel, w, in, dst, n, t));
        } else {
            kernel<<<grid, threads, 0, stream>>>(w, in, dst, n, t);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    if (s.warps_m == 1 && s.warps_k == 8 && s.n_tiles == 1)
        launch.template operator()<1, 8, 1>();
    else if (s.warps_m == 1 && s.warps_k == 4 && s.n_tiles == 1)
        launch.template operator()<1, 4, 1>();
    else if (s.warps_m == 2 && s.warps_k == 2 && s.n_tiles == 1)
        launch.template operator()<2, 2, 1>();
    else if (s.warps_m == 2 && s.warps_k == 2 && s.n_tiles == 2)
        launch.template operator()<2, 2, 2>();
    else
        return false;
    g::stands_for(call, decision.policy, selected, ".ple_output", stream);
    return true;
}
} // namespace ninferno::ops
