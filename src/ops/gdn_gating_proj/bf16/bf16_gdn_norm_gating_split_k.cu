// The launch of the GDN norm + control kernel split in K (bf16_gdn_norm_gating_split_k.cuh), its
// workspace, and the calls that take it on the current device (ops/generic/segmented_gating.h).
#include "core/device.h"
#include "core/device_class.h"
#include "core/layout.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_split_k.cuh"
#include "ops/generic/segmented_gating.h"

#include <algorithm>
#include <cstddef>

namespace ninferno::ops::detail::generic {

bool gdn_norm_gating_splits(std::int32_t d, std::int32_t heads, std::int32_t tokens) {
    const DeviceClass& device = device_class();
    return gdn_control_splits(d, heads, tokens, gdn_simt_threads(d), device.sms,
                              device.compute_capability(),
                              device.features.mma_tensor && !device.features.mma_slow);
}

std::size_t gdn_norm_gating_split_k_workspace_bytes(std::int32_t d, std::int32_t heads,
                                                    std::int32_t tokens) {
    // The widest pass, or the widest call of one tile of tokens, whose every split leaves its dots.
    const std::size_t partial =
        std::max(gdn_split::partial_bytes(d, heads, std::min(tokens, gdn_split::kPassTokens)),
                 gdn_split::partial_bytes(d, heads, std::min(tokens, gdn_split::kMostTokens)));
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(partial);
    (void)layout.alloc_bytes(sizeof(int)); // the ticket of an arena without a page
    return layout.peak_bytes(1);
}

namespace {

// A warp owns 16 rows per MMA, and both control projections contribute H rows.
// Bound simultaneous operands and accumulators by the number of row pairs
// needed for this grid. The last row tile keeps its existing bounds checks.
template <bool SeparateFold>
auto control_kernel(const GdnSplitCall& call) {
    auto pick = [&]<int Rows>() {
        if constexpr (SeparateFold) {
            if (call.D <= 8 * gdn_split::kThreads)
                return call.a_scales ? gdn_control_parts_kernel<true, Rows, true>
                                     : gdn_control_parts_kernel<false, Rows, true>;
            return call.a_scales ? gdn_control_parts_kernel<true, Rows>
                                 : gdn_control_parts_kernel<false, Rows>;
        } else
            return call.a_scales ? gdn_norm_gating_split_k_kernel<true, true, Rows>
                                 : gdn_norm_gating_split_k_kernel<false, true, Rows>;
    };
    if (2 * call.H <= 32) return pick.template operator()<32>();
    if (2 * call.H <= 64) return pick.template operator()<64>();
    return pick.template operator()<gdn_split::kMostRows>();
}

// A call of one tile of tokens, or a wide call's pass.
void launch_pass(GdnSplitCall call, WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope   = workspace.scope();
    call.grid    = gdn_split::grid_of(call.D, call.H, call.tokens);
    call.partial = static_cast<float*>(
        workspace.alloc_bytes(gdn_split::partial_bytes(call.D, call.H, call.tokens)).data);
    // A full pass has enough fold CTAs to amortize a launch. Keep the two grids
    // adjacent while x, h, partials and both control matrices fit together in L2.
    // Charge both BF16 and Q8 the larger BF16 footprint.
    if (call.tokens == gdn_split::kPassTokens) {
        using namespace gdn_split;
        const std::size_t working = partial_bytes(call.D, call.H, call.tokens) +
                                    2 * sizeof(__nv_bfloat16) * call.D * (call.tokens + call.H);
        if (working <= class_l2_bytes(device_class())) {
            const auto parts = control_kernel<true>(call);
            parts<<<call.grid.parts(), kThreads, shared_bytes(call.H, call.tokens), stream>>>(call);
            CUDA_CHECK(cudaGetLastError());
            gdn_control_fold_kernel<<<call.grid.folds, kThreads, 0, stream>>>(call);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    int* ticket = workspace.ticket_page();
    if (ticket != nullptr) {
        ticket += arena_tickets::kGdnControl;
    } else {
        ticket = static_cast<int*>(workspace.alloc_bytes(sizeof(int)).data);
        CUDA_CHECK(cudaMemsetAsync(ticket, 0, sizeof(int), stream));
    }
    call.ticket       = reinterpret_cast<unsigned*>(ticket);
    const bool wide   = gdn_split::wide(call.tokens);
    const auto kernel = wide            ? control_kernel<false>(call)
                        : call.a_scales ? gdn_norm_gating_split_k_kernel<true, false>
                                        : gdn_norm_gating_split_k_kernel<false, false>;
    kernel<<<static_cast<unsigned>(call.grid.ctas()), gdn_split::kThreads,
             static_cast<std::size_t>(gdn_split::shared_bytes(call.H, call.tokens)), stream>>>(
        call);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_gdn_norm_gating_split_k(const Tensor& x, const Tensor& norm_weight, float eps,
                                    const GdnControlRows& a, const GdnControlRows& b,
                                    const Tensor& A_log, const Tensor& dt_bias,
                                    WorkspaceArena& workspace, Tensor& h, Tensor& g, Tensor& beta,
                                    cudaStream_t stream) {
    GdnSplitCall call;
    call.x        = static_cast<const __nv_bfloat16*>(x.data);
    call.norm     = static_cast<const __nv_bfloat16*>(norm_weight.data);
    call.a        = a.rows;
    call.b        = b.rows;
    call.a_scales = static_cast<const unsigned short*>(a.scales);
    call.b_scales = static_cast<const unsigned short*>(b.scales);
    call.a_log    = static_cast<const float*>(A_log.data);
    call.bias     = static_cast<const float*>(dt_bias.data);
    call.h        = static_cast<__nv_bfloat16*>(h.data);
    call.g        = static_cast<float*>(g.data);
    call.beta     = static_cast<float*>(beta.data);
    call.D        = x.ne[0];
    call.H        = g.ne[0];
    call.eps      = eps;
    for (std::int32_t left = x.ne[1]; left > 0; left -= call.tokens) {
        call.tokens = std::min(left, gdn_split::kPassTokens);
        launch_pass(call, workspace, stream);
        call.x += static_cast<std::ptrdiff_t>(call.tokens) * call.D;
        call.h += static_cast<std::ptrdiff_t>(call.tokens) * call.D;
        call.g += static_cast<std::ptrdiff_t>(call.tokens) * call.H;
        call.beta += static_cast<std::ptrdiff_t>(call.tokens) * call.H;
    }
}

} // namespace ninferno::ops::detail::generic
