// The launch of the GDN norm + control kernel split in K (bf16_gdn_norm_gating_split_k.cuh), its
// workspace, and the calls that take it on the current device (ops/generic/segmented_gating.h).
#include "core/device.h"
#include "core/device_class.h"
#include "core/layout.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_split_k.cuh"
#include "ops/generic/segmented_gating.h"

namespace ninferno::ops::detail::generic {

bool gdn_norm_gating_splits(std::int32_t d, std::int32_t heads, std::int32_t tokens) {
    const DeviceClass& device = device_class();
    return gdn_control_splits(d, heads, tokens, gdn_norm_gating_simt_threads(d), device.sms,
                              device.compute_capability(),
                              device.features.mma_tensor && !device.features.mma_slow);
}

std::size_t gdn_norm_gating_split_k_workspace_bytes(std::int32_t d, std::int32_t heads,
                                                    std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(gdn_split::partial_bytes(d, heads, tokens));
    (void)layout.alloc_bytes(sizeof(int)); // the ticket of an arena without a page
    return layout.peak_bytes(1);
}

void launch_gdn_norm_gating_split_k(const Tensor& x, const Tensor& norm_weight, float eps,
                                    const GdnControlRows& a, const GdnControlRows& b,
                                    const Tensor& A_log, const Tensor& dt_bias,
                                    WorkspaceArena& workspace, Tensor& h, Tensor& g, Tensor& beta,
                                    cudaStream_t stream) {
    auto scope = workspace.scope();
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
    call.tokens   = x.ne[1];
    call.eps      = eps;
    call.grid     = gdn_split::grid_of(call.D, call.H, call.tokens);
    call.partial  = static_cast<float*>(
        workspace.alloc_bytes(gdn_split::partial_bytes(call.D, call.H, call.tokens)).data);
    int* ticket = workspace.ticket_page();
    if (ticket != nullptr) {
        ticket += arena_tickets::kGdnControl;
    } else {
        ticket = static_cast<int*>(workspace.alloc_bytes(sizeof(int)).data);
        CUDA_CHECK(cudaMemsetAsync(ticket, 0, sizeof(int), stream));
    }
    call.ticket       = reinterpret_cast<unsigned*>(ticket);
    const auto kernel = a.scales != nullptr ? gdn_norm_gating_split_k_kernel<true>
                                            : gdn_norm_gating_split_k_kernel<false>;
    kernel<<<static_cast<unsigned>(call.grid.ctas()), gdn_split::kThreads,
             static_cast<std::size_t>(gdn_split::shared_bytes(call.H, call.tokens)), stream>>>(
        call);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::generic
