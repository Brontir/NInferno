#include "ops/inkling2/sink.cuh"

#include "core/device_class.h"
#include "core/weight_walk.h"
#include "ninferno/ops/inkling2.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/route_authorities.h"
#include "ops/linear/linear_registry.h"

namespace ninferno::ops {

bool try_inkling2_sink(const Tensor& x, const Weight& w, Tensor& out, DeviceArena& work,
                       cudaStream_t stream) {
    namespace g           = detail::generic;
    constexpr auto policy = LinearPolicy::A16Only;
    const int t = x.ne[1], n = w.n, k = w.k;
    if (t < 1 || t > 8 || n < 8 || n > 64 || n % 8 || k < 1024 || k > 4096 || k % 32 ||
        w.qtype != QType::BF16 || w.layout != QuantLayout::Contiguous || !w.qdata ||
        w.padded_shape[1] != k || w.k_order || !aligned_to(w.qdata, 16) ||
        !device_class().features.mma_bf16_native ||
        detail::linear_shape_registered(QType::BF16, n, k))
        return false;
    const auto plane = [&](const Tensor& tensor, int rows) {
        return tensor.dtype == DType::BF16 && tensor.ne[0] == rows && tensor.ne[1] == t &&
               tensor.ne[2] == 1 && tensor.ne[3] == 1 && tensor.data && tensor.is_contiguous() &&
               aligned_to(tensor.data, 16);
    };
    const auto bytes = std::size_t(n) * k * sizeof(std::uint16_t);
    if (!plane(x, k) || !plane(out, n) || overlaps(x, out) || w.payload_bytes < bytes ||
        overlaps(w.qdata, bytes, out.data, out.bytes()))
        return false;

    const g::ScopedFollowed followed(WeightWalk::reads_ahead(stream));
    const g::Problem problem{w.qtype, policy, n, k, g::Epilogue::Store};
    const auto call = g::store_call(x, w, out);
    g::tune_dense(problem, call, stream);
    const auto free = work.capacity() - work.used();
    const auto at   = reinterpret_cast<std::uintptr_t>(work.base()) + work.used();
    const auto pad  = (-at) & std::uintptr_t(255);
    const g::CallLayout layout{
        .ldx = k, .tokens = t, .rows = n, .workspace_free = free >= pad ? free - pad : 0};
    const auto plan = g::launch_answer(problem, w, prefill_routes_active(), layout);
    if (plan.executed.family != g::Family::RegisterMma) return false;
    const auto r = g::rmma_schedule_info(plan.executed.schedule);
    if (r.cluster != 1 || r.warps_m != 1 || r.m_tiles != 1 || r.n_tiles != 1 ||
        (r.warps_k != 8 && r.warps_k != 16))
        return false;
    g::launch_sink(x.data, w.qdata, out.data, n, k, t, r.warps_k, stream);
    g::stands_for(call, policy, plan, ".sink", stream);
    return true;
}

} // namespace ninferno::ops
