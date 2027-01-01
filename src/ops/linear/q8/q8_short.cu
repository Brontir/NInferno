#include "ops/linear/q8/q8_short.cuh"

#include "core/device_class.h"
#include "core/weight_walk.h"
#include "ninferno/ops/linear_q8_short.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/route_authorities.h"
#include "ops/linear/linear_registry.h"

namespace ninferno::ops {

bool try_linear_q8_short(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                         WorkspaceArena& workspace, cudaStream_t stream) {
    namespace g = detail::generic;
    const int t = x.ne[1], n = w.n, k = w.k;
    if (t < 1 || t > 8 || n < 128 || n > 1024 || n % 16 || k < 1024 || k > 4096 || k % 32 ||
        w.qtype != QType::Q8_G32_FP16 || w.layout != QuantLayout::RowSplit || !w.qdata ||
        !w.scales || w.padded_shape[1] != k || w.group != 32 || w.group_size != 32 ||
        w.scale_dtype != DType::FP16 || w.scale_nb[0] != 2 || w.scale_nb[1] != k / 16 ||
        w.k_order || !aligned_to(w.qdata, 8) || !aligned_to(w.scales, 2) ||
        !valid_linear_policy(policy) || !device_class().features.mma_bf16_native ||
        detail::linear_shape_registered(w.qtype, n, k))
        return false;
    // Each CTA occupies sixteen warps. Keep the low-latency path
    // within one CTA per SM, where the grid does not rely on overlap.
    if (n / 16 > device_class().sms) return false;
    const auto plane = [&](const Tensor& tensor, int rows) {
        return tensor.dtype == DType::BF16 && tensor.ne[0] == rows && tensor.ne[1] == t &&
               tensor.ne[2] == 1 && tensor.ne[3] == 1 && tensor.data && tensor.is_contiguous() &&
               aligned_to(tensor.data, 16);
    };
    const auto bytes = std::size_t(n) * k;
    if (!plane(x, k) || !plane(out, n) || overlaps(x, out) ||
        w.payload_bytes < bytes + bytes / 16 || overlaps(w.qdata, bytes, out.data, out.bytes()) ||
        overlaps(w.scales, bytes / 16, out.data, out.bytes()))
        return false;

    // Ask the same question as linear(), including the ordinary policy
    // adjustment and the actual available workspace. Never replace a ring.
    const auto decision = detail::linear_decision(w, policy, t);
    if (decision.claim == detail::LinearClaim::Owned) return false;
    const g::ScopedFollowed followed(WeightWalk::reads_ahead(stream));
    const g::Problem problem{w.qtype, decision.policy, n, k, g::Epilogue::Store};
    const auto call = g::store_call(x, w, out);
    g::tune_dense(problem, call, stream);
    const auto free = workspace.capacity() - workspace.used();
    const auto at   = reinterpret_cast<std::uintptr_t>(workspace.base()) + workspace.used();
    const auto pad  = (-at) & std::uintptr_t(255);
    const g::CallLayout layout{
        .ldx = k, .tokens = t, .rows = n, .workspace_free = free >= pad ? free - pad : 0};
    const auto plan = g::launch_answer(problem, w, prefill_routes_active(), layout);
    if (plan.executed.family != g::Family::RegisterMma) return false;
    const auto r = g::rmma_schedule_info(plan.executed.schedule);
    if (r.cluster != 1 || r.warps_m != 1 || r.m_tiles != 1 || r.n_tiles != 1 || r.warps_k != 16)
        return false;
    auto a   = g::weight_args(w);
    a.x      = x.data;
    a.ldx    = k;
    a.tokens = t;
    a.out[0] = out.data;
    a.rows = a.ld[0] = a.segment_end[0] = n;
    g::launch_q8_short(a, stream);
    g::stands_for(call, decision.policy, plan, ".q8-short", stream);
    return true;
}

} // namespace ninferno::ops
