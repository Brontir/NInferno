#include "ninferno/ops/inkling2.h"

#include "core/device_class.h"
#include "core/weight_walk.h"
#include "ops/inkling2/control_down.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/route_authorities.h"
#include "ops/linear/linear_registry.h"

namespace ninferno::ops {
bool try_inkling2_control_down(const Tensor (&pair)[3], const Weight* const (&down)[3],
                               Tensor (&out)[3], DeviceArena& work, cudaStream_t stream) {
    namespace g           = detail::generic;
    constexpr auto policy = LinearPolicy::A16Only;
    const int t = pair[0].ne[1], h = out[0].ne[0], k = pair[0].ne[0];
    if (t < 1 || t > 8 || h < 32 || h > 128 || h % 16 || k < 2048 || k > 8192 || k % 32 ||
        !device_class().features.mma_bf16_native ||
        detail::linear_shape_registered(QType::BF16, h, k))
        return false;
    const auto plane = [&](const Tensor& x, int rows) {
        return x.dtype == DType::BF16 && x.ne[0] == rows && x.ne[1] == t && x.ne[2] == 1 &&
               x.ne[3] == 1 && x.data && x.is_contiguous() && aligned_to(x.data, 16);
    };
    const auto bytes = std::size_t(h) * k * sizeof(std::uint16_t);
    g::ControlDown p{};
    p.tokens = t;
    p.rows   = h;
    p.k      = k;
    for (int j = 0; j < 3; ++j) {
        if (!down[j] || !plane(pair[j], k) || !plane(out[j], h)) return false;
        const auto& w = *down[j];
        if (w.qtype != QType::BF16 || w.layout != QuantLayout::Contiguous || w.k != k || w.n != h ||
            w.padded_shape[1] != k || !w.qdata || !aligned_to(w.qdata, 16) ||
            w.payload_bytes < bytes || w.k_order)
            return false;
        p.input[j]  = pair[j].data;
        p.weight[j] = static_cast<const unsigned char*>(w.qdata);
        p.output[j] = out[j].data;
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if ((i < j && overlaps(out[i], out[j])) || overlaps(pair[i], out[j]) ||
                overlaps(p.weight[i], bytes, out[j].data, out[j].bytes()))
                return false;

    // Keep the three original answers, including the selected order of the K reduction.
    const g::ScopedFollowed followed(WeightWalk::reads_ahead(stream));
    const g::Problem problem{QType::BF16, policy, h, k, g::Epilogue::Store};
    const auto free = work.capacity() - work.used();
    const auto at   = reinterpret_cast<std::uintptr_t>(work.base()) + work.used();
    const auto pad  = (-at) & std::uintptr_t(255);
    const g::CallLayout layout{
        .ldx = k, .tokens = t, .rows = h, .workspace_free = free >= pad ? free - pad : 0};
    g::Call calls[3];
    g::Launch plans[3];
    for (int j = 0; j < 3; ++j) {
        calls[j] = g::store_call(pair[j], *down[j], out[j]);
        g::tune_dense(problem, calls[j], stream);
        plans[j] = g::launch_answer(problem, *down[j], prefill_routes_active(), layout);
        if (plans[j].executed.family != g::Family::RegisterMma ||
            plans[j].executed != plans[0].executed)
            return false;
    }
    const auto r = g::rmma_schedule_info(plans[0].executed.schedule);
    if (r.cluster != 1 || r.warps_m != 1 || r.m_tiles != 1 || r.n_tiles != 1 ||
        (r.warps_k != 8 && r.warps_k != 16))
        return false;
    g::launch_control_down(p, r.warps_k, stream);
    for (int j = 0; j < 3; ++j) g::stands_for(calls[j], policy, plans[j], ".control-down", stream);
    return true;
}

namespace {
namespace g                = detail::generic;
constexpr auto kPairPolicy = LinearPolicy::A16Only;

struct PairPlan {
    g::Call gain, forget;
    g::Launch first, second;
};

bool plan_pair(const Tensor& x, const Weight& a, const Weight& b, const Weight& pair, Tensor& gain,
               Tensor& forget, DeviceArena& work, cudaStream_t stream, PairPlan& plan) {
    constexpr auto policy = kPairPolicy;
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
    plan = {f, s, p, q};
    return true;
}

void record_pair(const PairPlan& plan, cudaStream_t stream) {
    g::stands_for(plan.gain, kPairPolicy, plan.first, ".control", stream);
    g::stands_for(plan.forget, kPairPolicy, plan.second, ".control", stream);
}
} // namespace

bool try_inkling2_control_pair(const Tensor& x, const Weight& a, const Weight& b,
                               const Weight& pair, Tensor& gain, Tensor& forget, DeviceArena& work,
                               cudaStream_t stream) {
    PairPlan plan;
    if (!plan_pair(x, a, b, pair, gain, forget, work, stream, plan)) return false;
    auto both            = plan.gain;
    both.weight          = &pair;
    both.rows            = 2 * a.n;
    both.out[1]          = &forget;
    both.segment_rows[1] = a.n;
    both.segments        = 2;
    auto scope           = work.scope();
    g::run_route(plan.first.executed, both, &work, stream);
    record_pair(plan, stream);
    return true;
}

bool try_inkling2_control_expand(Inkling2ControlExpansion (&calls)[3], DeviceArena& work,
                                 cudaStream_t stream) {
    const int tokens = calls[0].x.ne[1], h = calls[0].gain_out.ne[0];
    if (tokens < 1 || tokens > 8 || !device_class().features.mma_bf16_native) return false;
    PairPlan plans[3];
    g::ControlExpand p{};
    p.rows   = h;
    p.tokens = tokens;
    for (int j = 0; j < 3; ++j) {
        auto& c = calls[j];
        if (!c.gain || !c.forget || !c.packed || c.x.ne[0] != 64 || c.x.ne[1] != tokens ||
            c.gain_out.ne[0] != h ||
            !plan_pair(c.x, *c.gain, *c.forget, *c.packed, c.gain_out, c.forget_out, work, stream,
                       plans[j]) ||
            plans[j].first.executed != plans[0].first.executed)
            return false;
        p.input[j]          = c.x.data;
        p.weight[j]         = static_cast<const unsigned char*>(c.packed->qdata);
        p.output[2 * j]     = c.gain_out.data;
        p.output[2 * j + 1] = c.forget_out.data;
    }
    const auto r = g::rmma_schedule_info(plans[0].first.executed.schedule);
    if (r.cluster != 1 || r.m_tiles != 1 || r.n_tiles != 1 ||
        (r.warps_k != 1 && r.warps_k != 2 && r.warps_k != 4))
        return false;
    // plan_pair checked each pair. Reject overlap across the three calls too.
    const std::size_t weights = std::size_t(h) * 2 * 64 * sizeof(std::uint16_t);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (i == j) continue;
            for (const Tensor* out : {&calls[j].gain_out, &calls[j].forget_out}) {
                if (overlaps(calls[i].x, *out) || overlaps(calls[i].gain_out, *out) ||
                    overlaps(calls[i].forget_out, *out) ||
                    overlaps(p.weight[i], weights, out->data, out->bytes()))
                    return false;
            }
        }
    }
    g::launch_control_expand(p, r.warps_k, stream);
    for (const auto& plan : plans) record_pair(plan, stream);
    return true;
}

bool try_inkling2_control_update(const Tensor& x, const Weight& gain, const Weight& forget,
                                 const Weight& packed, const Tensor& current, const Tensor& message,
                                 Tensor& out, Tensor& scratch, DeviceArena& work,
                                 cudaStream_t stream) {
    const int tokens = x.ne[1], h = gain.n;
    if (tokens < 1 || tokens > 8 || x.ne[0] != 64 || !device_class().features.mma_bf16_native)
        return false;
    const auto fits = [&](const Tensor& t) {
        return t.dtype == DType::BF16 && t.data && t.ne[0] == h && t.ne[1] == tokens &&
               t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous() && aligned_to(t.data, 2) &&
               !overlaps(t, out) && !overlaps(t, scratch);
    };
    if (!fits(current) || !fits(message)) return false;
    PairPlan plan;
    if (!plan_pair(x, gain, forget, packed, out, scratch, work, stream, plan)) return false;
    const auto r = g::rmma_schedule_info(plan.first.executed.schedule);
    if (r.cluster != 1 || r.m_tiles != 1 || r.n_tiles != 1 ||
        (r.warps_k != 1 && r.warps_k != 2 && r.warps_k != 4))
        return false;
    const g::ControlUpdate p{x.data,       current.data,
                             message.data, static_cast<const unsigned char*>(packed.qdata),
                             out.data,     h,
                             tokens};
    g::launch_control_update(p, r.warps_k, stream);
    record_pair(plan, stream);
    return true;
}
} // namespace ninferno::ops
