#include "ninferno/ops/inkling2.h"

#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/route_authorities.h"
#include "ops/linear/linear_registry.h"

namespace ninferno::ops {
bool try_inkling2_control_pair(const Tensor& x, const Weight& a, const Weight& b,
                               const Weight& pair, Tensor& gain, Tensor& forget, DeviceArena& work,
                               cudaStream_t stream) {
    namespace g           = detail::generic;
    constexpr auto policy = LinearPolicy::A16Only;
    const int t = x.ne[1], h = a.n, k = a.k;
    if (t < 1 || t > 64 || h < 1024 || h > 4096 || h % 128 != 0 || k < 32 || k > 128 ||
        k % 32 != 0 || detail::linear_shape_registered(QType::BF16, h, k))
        return false;
    const auto plane = [&](const Tensor& x, int rows) {
        return x.dtype == DType::BF16 && x.ne[0] == rows && x.ne[1] == t && x.ne[2] == 1 &&
               x.ne[3] == 1 && x.data && x.is_contiguous() && aligned_to(x.data, 16);
    };
    if (!plane(x, k) || !plane(gain, h) || !plane(forget, h) || overlaps(gain, forget) ||
        overlaps(x, gain) || overlaps(x, forget))
        return false;
    const auto weights = [&](const Weight& w, int rows) {
        return w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous && w.k == k &&
               w.n == rows && w.padded_shape[1] == k && w.qdata && aligned_to(w.qdata, 16) &&
               !w.k_order;
    };
    const auto half = std::size_t(h) * k * sizeof(std::uint16_t);
    if (!weights(a, h) || !weights(b, h) || !weights(pair, 2 * h) ||
        pair.payload_bytes < 2 * half || a.qdata != pair.qdata ||
        static_cast<const std::byte*>(pair.qdata) + half != b.qdata ||
        overlaps(pair.qdata, 2 * half, gain.data, gain.bytes()) ||
        overlaps(pair.qdata, 2 * half, forget.data, forget.bytes()))
        return false;

    // Select and record the two real problems. Asking for an independent
    // schedule at twice the width can change the reduction order.
    const g::Problem problem{a.qtype, policy, h, k, g::Epilogue::Store};
    const auto f = g::store_call(x, a, gain), s = g::store_call(x, b, forget);
    g::tune_dense(problem, f, stream);
    g::tune_dense(problem, s, stream);
    const auto free = work.capacity() - work.used();
    const auto at   = reinterpret_cast<std::uintptr_t>(work.base()) + work.used();
    const auto pad  = (-at) & std::uintptr_t(255);
    const g::CallLayout layout{
        .ldx = k, .tokens = t, .rows = h, .workspace_free = free >= pad ? free - pad : 0};
    const auto p = g::launch_answer(problem, a, prefill_routes_active(), layout);
    const auto q = g::launch_answer(problem, b, prefill_routes_active(), layout);
    if (p.executed != q.executed || p.executed.family != g::Family::RegisterMma) return false;
    auto both            = f;
    both.weight          = &pair;
    both.rows            = 2 * h;
    both.out[1]          = &forget;
    both.segment_rows[1] = h;
    both.segments        = 2;
    auto scope           = work.scope();
    g::run_route(p.executed, both, &work, stream);
    g::stands_for(f, policy, p, ".control", stream);
    g::stands_for(s, policy, q, ".control", stream);
    return true;
}
} // namespace ninferno::ops
