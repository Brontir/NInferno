#include "ninferno/ops/gated_delta_net.h"

#include "core/device.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/linear_attention/gated_delta_net/common.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

struct Geometry {
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t tokens;
};

void require_dtype(const Tensor& t, DType dtype, const char* name) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string("gated_delta_net: ") + name); }
}

void require_shape(const Tensor& t, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* name) {
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        throw std::invalid_argument(std::string("gated_delta_net: invalid shape for ") + name);
    }
}

void require_contiguous_nonnull(const Tensor& t, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " data must be non-null");
    }
}

Geometry require_geometry(const Tensor& q, const Tensor& v) {
    const Geometry geometry{q.ne[1], v.ne[1], q.ne[2]};
    if (q.ne[0] != detail::gated_delta_net::kStateDim) {
        throw std::invalid_argument("gated_delta_net: state/head dimension must be 128");
    }
    if (!detail::gated_delta_net::are_head_counts_valid(geometry.qk_heads, geometry.value_heads)) {
        throw std::invalid_argument(
            "gated_delta_net: value heads must be at least q/k heads and divisible by them");
    }
    if (geometry.tokens <= 0) {
        throw std::invalid_argument("gated_delta_net: T must be positive");
    }
    return geometry;
}

// The recurrent state is FP32, BF16 or FP16 (GdnStateStorage).
void require_state_dtype(const Tensor& t, const char* name) {
    if (t.dtype != DType::FP32 && t.dtype != DType::BF16 && t.dtype != DType::FP16) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " must be FP32, BF16 or FP16");
    }
}

void require_scale(float scale) {
    const float expected_scale =
        1.0f / std::sqrt(static_cast<float>(detail::gated_delta_net::kStateDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected_scale) > 1.0e-6f) {
        throw std::invalid_argument("gated_delta_net: scale must be 1/sqrt(128)");
    }
}

Geometry validate_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, const Tensor& ssm_state,
                            const Tensor& out) {
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_state_dtype(ssm_state, "ssm_state");

    const Geometry geometry = require_geometry(q, v);
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "out");
    require_shape(g, geometry.value_heads, geometry.tokens, 1, 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, 1, 1, "beta");
    require_shape(ssm_state, detail::gated_delta_net::kStateDim, detail::gated_delta_net::kStateDim,
                  geometry.value_heads, 1, "ssm_state");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_state, "ssm_state");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

Geometry validate_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                         const Tensor& g, const Tensor& beta, float scale,
                                         const Tensor& ssm_states, const Tensor& source_state_slots,
                                         const Tensor& destination_state_slots, const Tensor& out) {
    constexpr std::int32_t kMaximumBatch = 8;
    require_dtype(q, DType::BF16, "q must be BF16");
    require_dtype(k, DType::BF16, "k must be BF16");
    require_dtype(v, DType::BF16, "v must be BF16");
    require_dtype(out, DType::BF16, "out must be BF16");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_state_dtype(ssm_states, "ssm_states");
    require_dtype(source_state_slots, DType::I32, "source_state_slots must be I32");
    require_dtype(destination_state_slots, DType::I32, "destination_state_slots must be I32");

    const Geometry geometry  = require_geometry(q, v);
    const std::int32_t batch = q.ne[3];
    if (batch <= 0 || batch > kMaximumBatch || geometry.tokens != 1) {
        throw std::invalid_argument("gated_delta_net: batch update requires B=1..8 and W=1");
    }
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "out");
    require_shape(g, geometry.value_heads, geometry.tokens, batch, 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, batch, 1, "beta");
    if (ssm_states.ne[0] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[1] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[2] != geometry.value_heads || ssm_states.ne[3] <= 0) {
        throw std::invalid_argument("gated_delta_net: invalid shape for pooled ssm_states");
    }
    require_shape(source_state_slots, batch, 1, 1, 1, "source_state_slots");
    require_shape(destination_state_slots, batch, 1, 1, 1, "destination_state_slots");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_states, "ssm_states");
    require_contiguous_nonnull(source_state_slots, "source_state_slots");
    require_contiguous_nonnull(destination_state_slots, "destination_state_slots");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

void validate_chunked(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, const Tensor& ssm_state_in,
                      const Tensor& ssm_state_out, const Tensor& out) {
    // ssm_state_out carries the running-state contract validated by validate_recurrent;
    // ssm_state_in is an equally-shaped read view (may alias ssm_state_out for in-place).
    const Geometry geometry = validate_recurrent(q, k, v, g, beta, scale, ssm_state_out, out);
    require_dtype(ssm_state_in, ssm_state_out.dtype, "ssm_state_in and ssm_state_out must match");
    require_shape(ssm_state_in, detail::gated_delta_net::kStateDim,
                  detail::gated_delta_net::kStateDim, geometry.value_heads, 1, "ssm_state_in");
    require_contiguous_nonnull(ssm_state_in, "ssm_state_in");
}

// The token-serial recurrent kernel or the chunked scan.
//
// The chunked scan cuts a call into 16-token chunks counted from the call's first token (the last
// one padded) and folds each chunk into the state as one block product, which rounds differently
// from the same tokens taken one at a time or cut into other chunks. A call boundary that is not a
// multiple of 16 tokens after the previous one therefore changes the bytes of every later token.
//
// Under the invariant route profile (--activations exact) every call takes the recurrent kernel,
// whatever its width: one transition per token, the same one decode, verify and replay run, so a
// token's output and the state after it do not depend on where its prompt was cut, on a prefix
// cache restore (whatever position it starts from), on a KV-lease re-prefill or on speculation.
// That costs the chunked scan's tensor-core throughput on long prefill calls.
//
// Otherwise, under the prefill route profile a call of any width takes the chunked path (the
// recurrent kernel's q/k normalization rounds differently, so a token of a short prefill call would
// not match the same token in a longer one); decode and verify calls below 16 tokens keep the
// recurrent kernel.
bool takes_recurrent_path(std::int32_t tokens) noexcept {
    return invariant_routes_active() ||
           (tokens < detail::gated_delta_net::chunked::kMinTokens && !prefill_routes_active());
}

} // namespace

std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t qk_heads,
                                                     std::int32_t value_heads,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    if (!detail::gated_delta_net::are_head_counts_valid(qk_heads, value_heads) || min_tokens <= 0 ||
        max_tokens < min_tokens) {
        throw std::invalid_argument("gated_delta_net workspace: invalid profile or interval");
    }
    namespace chunked = detail::gated_delta_net::chunked;
    // The query takes the call's path (planning sizes each phase under the profiles it runs
    // under): the recurrent kernel needs none.
    return takes_recurrent_path(max_tokens)
               ? 0
               : chunked::workspace_layout(qk_heads, value_heads, max_tokens).total_bytes;
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     Tensor& ssm_state, Tensor& out, DeviceExecutionView execution) {
    gated_delta_net(q, k, v, g, beta, scale, normalize_qk, ws, ssm_state, ssm_state, out,
                    execution);
}

void gated_delta_net_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, float scale,
                                  bool normalize_qk, Tensor& ssm_states,
                                  const Tensor& source_state_slots,
                                  const Tensor& destination_state_slots, Tensor& out,
                                  cudaStream_t stream, bool state_loads_early) {
    validate_recurrent_batch_update(q, k, v, g, beta, scale, ssm_states, source_state_slots,
                                    destination_state_slots, out);

    detail::gated_delta_net::launch_recurrent_batch_update(
        q, k, v, g, beta, scale, normalize_qk, ssm_states, source_state_slots,
        destination_state_slots, out, stream, state_loads_early);
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     DeviceExecutionView execution) {
    validate_chunked(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out);
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("gated_delta_net: invalid SM count");
    }
    namespace chunked = detail::gated_delta_net::chunked;
    if (takes_recurrent_path(q.ne[2])) {
        detail::gated_delta_net::launch_recurrent_inout(
            q, k, v, g, beta, scale, normalize_qk, ssm_state_in, ssm_state_out, out,
            execution.stream, execution.state_loads_early);
        return;
    }
    auto scope         = ws.scope();
    const auto layout  = chunked::workspace_layout(q.ne[1], v.ne[1], q.ne[2]);
    const auto backing = ws.alloc_bytes(layout.total_bytes);
    auto* qk           = static_cast<chunked::QkChunk*>(layout.qk.bind(backing).data);
    auto* control      = static_cast<chunked::ControlChunk*>(layout.control.bind(backing).data);
    const chunked::Arguments args{static_cast<const __nv_bfloat16*>(q.data),
                                  static_cast<const __nv_bfloat16*>(k.data),
                                  static_cast<const __nv_bfloat16*>(v.data),
                                  static_cast<const float*>(g.data),
                                  static_cast<const float*>(beta.data),
                                  ssm_state_in.data,
                                  ssm_state_out.data,
                                  static_cast<__nv_bfloat16*>(out.data),
                                  q.ne[1],
                                  v.ne[1],
                                  q.ne[2],
                                  scale,
                                  ssm_state_out.dtype};
    chunked::launch_prepare(args, qk, control, normalize_qk, execution);
    chunked::launch_recurrence(args, qk, control, execution);
}

bool try_gated_delta_net_prompts(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                                 const Tensor& beta, float scale, std::span<const GdnPrompt> rows,
                                 WorkspaceArena& ws, Tensor& out, DeviceExecutionView execution) {
    namespace chunked = detail::gated_delta_net::chunked;
    if (takes_recurrent_path(1) || rows.size() < 4 || rows.size() > 8 || q.ne[1] != 16 ||
        v.ne[1] != 32 || rows.back().end != q.ne[2] ||
        execution.multiprocessor_count < v.ne[1] * 4 ||
        chunked::value_tile(v.ne[1], execution.multiprocessor_count) != 32)
        return false;

    const auto layout =
        chunked::workspace_layout(q.ne[1], v.ne[1], int(rows.size()) * chunked::kChunkSize);
    const auto available = ws.capacity() - ws.used();
    const auto padding   = (-ws.used()) & std::size_t(255);
    if (padding > available || layout.total_bytes > available - padding) return false;
    // Every row is padded independently to one packet. No cut may alter token order
    // or make a later row consume an earlier row's updated state.
    chunked::PromptRows prompts{};
    int begin = 0;
    for (std::size_t i = 0; i < rows.size(); i++) {
        const auto& row = rows[i];
        if (row.end <= begin || row.end > q.ne[2] || row.end - begin > chunked::kChunkSize ||
            row.destination.dtype != rows.front().destination.dtype)
            return false;
        validate_chunked(q, k, v, g, beta, scale, row.source, row.destination, out);
        for (const auto& other : rows) {
            if (&row == &other && row.destination.data == row.source.data) continue;
            if (overlaps(row.destination, other.source) ||
                (&row != &other && overlaps(row.destination, other.destination)))
                return false;
        }
        const auto offset = begin * v.ne[1];
        prompts.rows[i]   = {static_cast<const __nv_bfloat16*>(q.data) + begin * q.ne[1] * 128,
                             static_cast<const __nv_bfloat16*>(k.data) + begin * q.ne[1] * 128,
                             static_cast<const __nv_bfloat16*>(v.data) + offset * 128,
                             static_cast<const float*>(g.data) + offset,
                             static_cast<const float*>(beta.data) + offset,
                             row.source.data,
                             row.destination.data,
                             static_cast<__nv_bfloat16*>(out.data) + offset * 128,
                             q.ne[1],
                             v.ne[1],
                             row.end - begin,
                             scale,
                             row.destination.dtype};
        begin             = row.end;
    }
    auto scope         = ws.scope();
    const auto backing = ws.alloc_bytes(layout.total_bytes);
    auto* qk           = static_cast<chunked::QkChunk*>(layout.qk.bind(backing).data);
    auto* control      = static_cast<chunked::ControlChunk*>(layout.control.bind(backing).data);
    chunked::prepare_prompts(prompts, int(rows.size()), qk, control, execution.stream);
    chunked::advance_prompts(prompts, int(rows.size()), qk, control, execution.stream);
    return true;
}

namespace {

bool gdp_tensor(const Tensor& x, DType dtype, int d, int n = 1, int t = 1, int b = 1) {
    return x.dtype == dtype && x.data && x.ne[0] == d && x.ne[1] == n && x.ne[2] == t &&
           x.ne[3] == b && x.is_contiguous();
}

bool valid_gdp_planes(const GdpPlanes& in, const Tensor& states, const Tensor& slots,
                      const Tensor& out) {
    const int h = in.q.ne[1], t = in.q.ne[2], b = slots.ne[0];
    if (h <= 0 || t <= 0 || b < 1 || b > 8 || t % b != 0 || states.ne[3] <= 0 ||
        !std::isfinite(in.scale) || !(in.scale > 0))
        return false;
    if (!gdp_tensor(in.g, DType::FP32, h, t) || !gdp_tensor(in.beta, DType::FP32, h, t) ||
        !gdp_tensor(slots, DType::I32, b) ||
        !gdp_tensor(states, DType::FP32, 128, 128, h, states.ne[3]) ||
        !aligned_to(states.data, 16) || !gdp_tensor(out, DType::BF16, 128, h, t) ||
        overlaps(states, out) || overlaps(slots, out) || overlaps(in.g, out) ||
        overlaps(in.beta, out) || overlaps(slots, states) || overlaps(in.g, states) ||
        overlaps(in.beta, states))
        return false;
    for (const Tensor* x : {&in.q, &in.k, &in.v}) {
        if (!gdp_tensor(*x, DType::BF16, 128, h, t) || !aligned_to(x->data, 8) ||
            overlaps(*x, out) || overlaps(*x, states))
            return false;
    }
    return true;
}

} // namespace

bool try_gdp_decode(const GdpPlanes& in, Tensor& states, const Tensor& slots, Tensor& out,
                    cudaStream_t stream) {
    if (!valid_gdp_planes(in, states, slots, out)) return false;
    const int steps = in.q.ne[2] / slots.ne[0];
    if (steps < 2 || steps > 8) return false;
    detail::gated_delta_net::launch_gdp_decode(in, states, slots, out, stream);
    return true;
}

bool try_gdp_prefill(const GdpPlanes& in, Tensor& states, const Tensor& slots, int steps,
                     Tensor& out, cudaStream_t stream) {
    if (!valid_gdp_planes(in, states, slots, out)) return false;
    const int n = in.q.ne[2] / slots.ne[0];
    if (steps < 2 || steps > 4 || n < 2 * steps || n % steps || n > 6 || !takes_recurrent_path(n))
        return false;
    detail::gated_delta_net::launch_gdp_prefill(in, states, slots, steps, out, stream);
    return true;
}

bool try_gdp_verify(const GdpPlanes& in, const Tensor& states, const Tensor& slots, int steps,
                    int value_dim, Tensor& out, cudaStream_t stream) {
    if (!valid_gdp_planes(in, states, slots, out)) return false;
    const int batch = slots.ne[0], n = in.q.ne[2] / batch;
    // The full recurrence switches to its staged or wave-parallel
    // kernel beyond six columns. Only compete there when multiple
    // sequences and at least half the padded state can be skipped.
    if (steps < 2 || steps > 4 || n % steps != 0 || n < 2 * steps || n >= 16 || value_dim < 8 ||
        value_dim > 128 || value_dim % 8 != 0 || !takes_recurrent_path(n) ||
        (n > 6 && (batch == 1 || value_dim > 64)))
        return false;
    detail::gated_delta_net::launch_gdp_verify(in, states, slots, steps, value_dim, out, stream);
    return true;
}

bool try_gdp_commit(const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& beta,
                    const Tensor& source, Tensor& destination, cudaStream_t stream) {
    const int h = k.ne[1], t = k.ne[2];
    if (h <= 0 || t < 2 || t > 6 || !takes_recurrent_path(t) ||
        !gdp_tensor(k, DType::BF16, 128, h, t) || !aligned_to(k.data, 8) ||
        !gdp_tensor(v, DType::BF16, 128, h, t) || !gdp_tensor(g, DType::FP32, h, t) ||
        !gdp_tensor(beta, DType::FP32, h, t) || !gdp_tensor(source, DType::FP32, 128, 128, h) ||
        !aligned_to(source.data, 16) || !gdp_tensor(destination, DType::FP32, 128, 128, h) ||
        !aligned_to(destination.data, 16) ||
        (source.data != destination.data && overlaps(source, destination)) ||
        overlaps(destination, k) || overlaps(destination, v) || overlaps(destination, g) ||
        overlaps(destination, beta))
        return false;
    detail::gated_delta_net::launch_gdp_commit(k, v, g, beta, source, destination, stream);
    return true;
}

} // namespace ninferno::ops
