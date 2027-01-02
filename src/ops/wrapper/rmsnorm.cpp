// ninferno::ops - rmsnorm wrapper: public api validation and launcher dispatch.
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/gated_rmsnorm.h"

#include "ops/common/arch_limits.h"
#include "ops/common/tensor_checks.h"
#include "ops/launcher/rmsnorm.h" // detail::rmsnorm_launch

#include <cmath>
#include <initializer_list>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

void require_same_shape(const Tensor& a, const Tensor& b, const char* b_label) {
    for (int d = 0; d < 4; ++d) {
        if (a.ne[d] != b.ne[d]) {
            throw std::invalid_argument(std::string("rmsnorm: x/") + b_label +
                                        " shapes must match");
        }
    }
}

} // namespace

namespace {

void rmsnorm_impl(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                  const Tensor* z, Tensor& out, std::int32_t multiprocessor_count,
                  cudaStream_t stream, std::int32_t groups = 0, bool sigmoid_gate = false) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        (z != nullptr && z->dtype != DType::BF16)) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out must be BF16");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm: eps must be positive and finite");
    }

    const std::int64_t n = numel_allow_zero(x, "rmsnorm", "x");
    (void)numel_allow_zero(out, "rmsnorm", "out");
    (void)numel_allow_zero(weight, "rmsnorm", "weight");
    require_same_shape(x, out, "out");
    if (z != nullptr) {
        (void)numel_allow_zero(*z, "rmsnorm", "z");
        require_same_shape(x, *z, "z");
    }
    if (weight.ne[0] != x.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("rmsnorm: weight must be 1-D with ne[0] == x.ne[0]");
    }
    if (n == 0) { return; }
    const std::int64_t rows = n / x.ne[0];
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    if (!x.is_contiguous()) {
        // Plain RMSNorm may skip a gap between contiguous [D, K] planes.
        // Check the physical span as well as the logical element count.
        const std::int64_t width = 2LL * x.ne[0];
        const std::int64_t plane = width * x.ne[1];
        if (unit_offset || z != nullptr || x.ne[3] != 1 || x.ne[2] < 2 || x.nb[0] != 2 ||
            x.nb[1] != width || x.nb[2] < plane || x.nb[2] % 2 != 0 ||
            x.nb[2] > (std::numeric_limits<std::int64_t>::max() - plane) / (x.ne[2] - 1)) {
            throw std::invalid_argument("rmsnorm: invalid input plane layout");
        }
    }
    if (!weight.is_contiguous() || !out.is_contiguous() || (z != nullptr && !z->is_contiguous())) {
        throw std::invalid_argument("rmsnorm: weight/z/out must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || out.data == nullptr ||
        (z != nullptr && z->data == nullptr)) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out data must be non-null");
    }

    if (groups > 0 && (x.ne[1] <= 0 || x.ne[1] % groups != 0)) {
        throw std::invalid_argument("gated_rmsnorm_regrouped: groups must divide the heads");
    }
    detail::rmsnorm_launch(x, weight, eps, unit_offset, z, out, multiprocessor_count, x.ne[1],
                           groups, stream, sigmoid_gate);
}

} // namespace

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream) {
    rmsnorm_impl(x, weight, eps, unit_offset, nullptr, out, 0, stream);
}

void rmsnorm_sum(const Tensor& x, const Tensor& branch, const Tensor& weight, float eps,
                 Tensor& out, cudaStream_t stream) {
    constexpr auto op = "rmsnorm_sum";
    const auto d      = x.ne[0];
    if (d < 512 || d > kRmsnormSumMaxWidth || d % 2 || x.ne[1] <= 0 || x.ne[2] <= 0 ||
        x.ne[2] > kMaxGridYZ || x.ne[3] != 1 || !(eps > 0) || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm_sum: invalid dimensions or epsilon");
    }
    require_same_shape(x, branch, "branch");
    require_same_shape(x, out, "out");
    require_shape(weight, d, 1, 1, 1, op, "weight");
    require_contiguous_nonnull(weight, op, "weight");
    require_contiguous_nonnull(out, op, "out");
    const Tensor* operands[] = {&x, &branch, &weight, &out};
    for (const auto* t : operands) {
        if (t->dtype != DType::BF16 || !t->data || reinterpret_cast<std::uintptr_t>(t->data) % 4) {
            throw std::invalid_argument("rmsnorm_sum: expected pair-aligned BF16 tensors");
        }
    }
    const auto plane = 2LL * d * x.ne[1];
    if (x.nb[0] != 2 || branch.nb[0] != 2 || x.nb[1] != 2LL * d || branch.nb[1] != 2LL * d ||
        x.nb[2] != branch.nb[2] || x.nb[2] < plane || x.nb[2] % 4 ||
        (x.ne[2] > 1 &&
         x.nb[2] > (std::numeric_limits<std::int64_t>::max() - plane) / (x.ne[2] - 1))) {
        throw std::invalid_argument("rmsnorm_sum: invalid plane layout");
    }
    const auto bytes            = static_cast<std::size_t>(plane + (x.ne[2] - 1) * x.nb[2]);
    const OperandRange ranges[] = {{x.data, bytes, "x"},
                                   {branch.data, bytes, "branch"},
                                   {weight.data, weight.bytes(), "weight"},
                                   {out.data, out.bytes(), "out"}};
    constexpr std::pair<std::size_t, std::size_t> read_only[] = {{0, 1}, {0, 2}, {1, 2}};
    require_disjoint(ranges, op, read_only);
    detail::rmsnorm_sum_launch(x, branch, weight, eps, out, stream);
}

void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps, Tensor& out,
                   DeviceExecutionView execution, GateActivation gate) {
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("gated_rmsnorm: positive multiprocessor count required");
    }
    rmsnorm_impl(x, weight, eps, false, &z, out, execution.multiprocessor_count, execution.stream,
                 0, gate == GateActivation::Sigmoid);
}

bool gated_rmsnorm_regroups(const Tensor& x, const Tensor& weight, const Tensor& z,
                            const Tensor& out) {
    const std::int64_t d = x.ne[0];
    const auto aligned   = [](const Tensor& t) {
        return (reinterpret_cast<std::uintptr_t>(t.data) & 3U) == 0;
    };
    const auto apart = [&](const Tensor& t) {
        const auto* a = static_cast<const char*>(out.data);
        const auto* b = static_cast<const char*>(t.data);
        return a + out.bytes() <= b || b + t.bytes() <= a;
    };
    const auto same_shape = [&](const Tensor& t) {
        for (int i = 0; i < 4; ++i) {
            if (t.ne[i] != x.ne[i]) return false;
        }
        return true;
    };
    return d >= 64 && d <= 256 && d % 64 == 0 && x.dtype == DType::BF16 && z.dtype == DType::BF16 &&
           out.dtype == DType::BF16 && x.is_contiguous() && z.is_contiguous() &&
           out.is_contiguous() && same_shape(z) && same_shape(out) && aligned(x) &&
           aligned(weight) && aligned(z) && aligned(out) && apart(x) && apart(z);
}

void gated_rmsnorm_regrouped(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                             std::int32_t groups, Tensor& out, DeviceExecutionView execution,
                             GateActivation gate) {
    if (execution.multiprocessor_count <= 0 || groups <= 0 ||
        !gated_rmsnorm_regroups(x, weight, z, out)) {
        throw std::invalid_argument("gated_rmsnorm_regrouped: positive SM count and groups, D "
                                    "64..256 by 64, aligned tensors, out apart from x and z");
    }
    rmsnorm_impl(x, weight, eps, false, &z, out, execution.multiprocessor_count, execution.stream,
                 groups, gate == GateActivation::Sigmoid);
}

namespace {
bool fused_operand(const Tensor& x, int d, int t = 1) {
    return x.dtype == DType::BF16 && x.ne[0] == d && x.ne[1] == t && x.ne[2] == 1 && x.ne[3] == 1 &&
           x.data != nullptr && x.is_contiguous() &&
           (reinterpret_cast<std::uintptr_t>(x.data) & 3U) == 0;
}

bool fused_row(const Tensor& x, const Tensor& weight, float eps) {
    const int d = x.ne[0];
    return d >= 512 && d <= 8192 && d % 2 == 0 && x.ne[1] > 0 && std::isfinite(eps) && eps > 0 &&
           fused_operand(x, d, x.ne[1]) && fused_operand(weight, d);
}

bool apart(const Tensor& out, std::initializer_list<const Tensor*> reads) {
    for (const Tensor* x : reads) {
        if (overlaps(out.data, out.bytes(), x->data, x->bytes())) return false;
    }
    return true;
}
} // namespace

bool try_rmsnorm_offset_store(const Tensor& x, const Tensor& weight, float eps, Tensor& out,
                              const Tensor& destinations, Tensor& store, cudaStream_t stream) {
    const int d = x.ne[0], rows = x.ne[1];
    if (rows > 8 || !fused_row(x, weight, eps) || !fused_operand(out, d, rows) ||
        store.ne[1] < rows || !fused_operand(store, d, store.ne[1]) ||
        destinations.dtype != DType::I32 || destinations.ne[0] != rows || destinations.ne[1] != 1 ||
        destinations.ne[2] != 1 || destinations.ne[3] != 1 || !destinations.data ||
        !destinations.is_contiguous() ||
        (reinterpret_cast<std::uintptr_t>(destinations.data) & 3u) ||
        !apart(out, {&x, &weight, &destinations}) ||
        !apart(store, {&x, &weight, &destinations, &out}))
        return false;
    detail::rmsnorm_offset_store_launch(x, weight, eps, out, destinations, store, stream);
    return true;
}

bool try_rmsnorm_concat(const Tensor& a, const Tensor& wa, const Tensor& b, const Tensor& wb,
                        float eps, Tensor& out, cudaStream_t stream) {
    const int d = a.ne[0], t = a.ne[1];
    if (!fused_row(a, wa, eps) || !fused_operand(b, d, t) || !fused_operand(wb, d) ||
        !fused_operand(out, 2 * d, t) || !apart(out, {&a, &b, &wa, &wb}))
        return false;
    detail::rmsnorm_transform_launch(detail::RmsTransform::Concat, a, wa, &b, &wb, out, nullptr,
                                     eps, stream);
    return true;
}

bool try_rmsnorm_dual(const Tensor& x, const Tensor& wa, const Tensor& wb, float eps, Tensor& a,
                      Tensor& b, cudaStream_t stream) {
    const int d = x.ne[0], t = x.ne[1];
    if (!fused_row(x, wa, eps) || !fused_operand(wb, d) || !fused_operand(a, d, t) ||
        !fused_operand(b, d, t) || !apart(a, {&x, &wa, &wb, &b}) || !apart(b, {&x, &wa, &wb}))
        return false;
    detail::rmsnorm_transform_launch(detail::RmsTransform::Dual, x, wa, nullptr, &wb, a, &b, eps,
                                     stream);
    return true;
}

bool try_rmsnorm_add_inplace(Tensor& x, const Tensor& branch, const Tensor& weight, float eps,
                             cudaStream_t stream) {
    if (!fused_row(x, weight, eps) || !fused_operand(branch, x.ne[0], x.ne[1]) ||
        !apart(x, {&branch, &weight}))
        return false;
    detail::rmsnorm_transform_launch(detail::RmsTransform::Add, x, weight, &branch, nullptr, x,
                                     nullptr, eps, stream);
    return true;
}

bool try_rmsnorm_three(const Tensor (&x)[3], const Tensor (&weight)[3], float eps, Tensor (&out)[3],
                       cudaStream_t stream) {
    const int d = x[0].ne[0], t = x[0].ne[1];
    for (int i = 0; i < 3; ++i) {
        if (!fused_row(x[i], weight[i], eps) || x[i].ne[0] != d || x[i].ne[1] != t ||
            !fused_operand(out[i], d, t))
            return false;
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            if (!apart(out[i], {&x[j], &weight[j]}) || (j < i && overlaps(out[i], out[j])))
                return false;
    }
    detail::rmsnorm_three_launch(x, weight, eps, out, stream);
    return true;
}

} // namespace ninferno::ops
