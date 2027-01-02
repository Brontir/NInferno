#include "models/gemma4/target.h"
#include "models/gemma4/output_columns.h"
#include "models/gemma4/workspace.h"

#include "core/debug_poison.h"
#include "core/decode_graph.h"
#include "core/nvtx.h"
#include "core/weight_walk.h"
#include "models/common/layer_dump.h"
#include "ninferno/ops/embedding.h"
#include "ninferno/ops/gemma4_fused.h"
#include "ninferno/ops/gemma4_ple_gate.h"
#include "ninferno/ops/gemma4_ple_output.h"
#include "ninferno/ops/linear_swiglu.h"
#include "ninferno/ops/logit_softcap.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/segmented_projection.h"
#include "ops/linear/linear_registry.h"
#include "ops/moe/moe_internal.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <algorithm>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninferno::models::gemma4 {
namespace {

// Debug aid: NINFERNO_GEMMA4_DUMP=<dir> appends, per layer and per intermediate, the token columns
// whose absolute position lies in NINFERNO_GEMMA4_DUMP_ROWS=lo:hi (default: all) to
// <dir>/L<layer>.<kind>.bin. Eager passes only (a captured graph is skipped); it synchronizes
// the device, so it is for localizing numerics, never for timing.
const LayerDump* dump_config() {
    static const std::optional<LayerDump> config = read_layer_dump("NINFERNO_GEMMA4_DUMP");
    return config ? &*config : nullptr;
}

// A pass dumps when the switch is on and its stream is not being captured.
bool dumping(cudaStream_t stream) { return dumps_on(dump_config(), stream); }

// Appends the columns of a token-major buffer (`column_bytes` per token, `t` tokens starting at
// absolute position p0) that fall in the configured row window.
void dump_columns(const void* data, std::size_t column_bytes, std::int32_t t, long long p0,
                  std::int32_t layer, const char* kind) {
    char name[64];
    std::snprintf(name, sizeof(name), "/L%02d.%s.bin", layer, kind);
    write_device_rows(*dump_config(), data, column_bytes, t, p0, dump_config()->dir + name, true);
}

void dump_tensor(const Tensor& tensor, std::int32_t t, long long p0, std::int32_t layer,
                 const char* kind) {
    dump_columns(tensor.data, tensor.bytes() / static_cast<std::size_t>(t), t, p0, layer, kind);
}

// Whether a sliding layer's ring is too short for `tokens` columns in one call: its binding (a
// ring of k.ne[1] rows: the session Target's planes or a state image's) holds fewer than
// window + tokens - 1 rows, so a call's writes would overwrite keys inside its first query's
// window. The binding says it, not
// the allocator's convention (#1266): a ring sized for the whole chunk (KV sharing) never
// splits, and the planner and the pass cannot disagree. Pages are a ring where their table names
// them again (Gemma4KvLayer::ring_rows). A full binding holds no ring.
bool ring_short(const ops::Gemma4KvLayer& binding, std::int32_t tokens) {
    if (binding.window <= 0) return false;
    if (binding.block_tables.data != nullptr && binding.ring_rows == 0) return false;
    const std::int32_t rows =
        binding.block_tables.data != nullptr ? binding.ring_rows : binding.k.ne[1];
    return rows < static_cast<std::int64_t>(binding.window) + tokens - 1;
}

// Slot storage in the workspace for the keys and values of a call of `tokens` columns that `ring`
// is too short for (target_op_bytes counts it).
ops::Gemma4KvLayer call_storage(DeviceArena& work, const ops::Gemma4KvLayer& ring,
                                std::int32_t tokens) {
    const std::int32_t heads = ring.block_tables.data != nullptr ? ring.k.ne[3] : ring.k.ne[2];
    ops::Gemma4KvLayer rows{.k      = work.alloc(ring.k.dtype, {ring.k.ne[0], tokens, heads}),
                            .v      = work.alloc(ring.k.dtype, {ring.k.ne[0], tokens, heads}),
                            .window = ring.window};
    if (ring.k_scale.data != nullptr) {
        rows.k_scale = work.alloc(DType::FP32, {tokens, heads});
        rows.v_scale = work.alloc(DType::FP32, {tokens, heads});
    }
    rows.turned = ring.turned;
    return rows;
}

} // namespace

bool debug_dumping(cudaStream_t stream) { return dumping(stream); }

void debug_dump(const void* device_data, std::size_t bytes, const char* name) {
    write_device_bytes(device_data, bytes, dump_config()->dir + "/" + name + ".bin", true);
}

KvPlanes allocate_kv_planes(std::int32_t head_dim, std::int32_t capacity, std::int32_t kv_heads,
                            std::int32_t window, bool fp8) {
    const std::int64_t values = std::int64_t(head_dim) * capacity * kv_heads;
    const auto bytes          = fp8 ? static_cast<std::size_t>(values) : bf16_bytes(values);
    const DType dtype         = fp8 ? ops::kGemma4RowDtype : DType::BF16;
    KvPlanes planes;
    planes.k           = DeviceBuffer(bytes);
    planes.v           = DeviceBuffer(bytes);
    if (fp8) {
        const std::size_t scale_bytes = sizeof(float) * std::size_t(capacity) * kv_heads;
        planes.k_scale      = DeviceBuffer(scale_bytes);
        planes.v_scale      = DeviceBuffer(scale_bytes);
        planes.view.k_scale = Tensor(planes.k_scale.p, DType::FP32, {capacity, kv_heads});
        planes.view.v_scale = Tensor(planes.v_scale.p, DType::FP32, {capacity, kv_heads});
    }
    if (const auto poison = debug_poison_byte()) {
        planes.k.fill(*poison);
        planes.v.fill(*poison);
        if (fp8) {
            planes.k_scale.fill(*poison);
            planes.v_scale.fill(*poison);
        }
    }
    planes.view.k      = Tensor(planes.k.p, dtype, {head_dim, capacity, kv_heads});
    planes.view.v      = Tensor(planes.v.p, dtype, {head_dim, capacity, kv_heads});
    planes.view.window = window;
    return planes;
}

void project(const Tensor& x, const Projection& p, Tensor& out, DeviceArena& work,
             cudaStream_t stream, Activations activations) {
    auto scope = work.scope();
    ops::linear(x, p.weight, out,
                activations == Activations::Verify ? ops::verify_linear_policy(p.policy) : p.policy, work,
                stream);
}

// project with Call::release_next (ops::linear_release_next): true when the launch lets the next
// kernel start early, which must then wait before it reads `out`.
static bool project_release_next(const Tensor& x, const Projection& p, Tensor& out,
                                 DeviceArena& work, cudaStream_t stream, Activations activations) {
    auto scope = work.scope();
    return ops::linear_release_next(
        x, p.weight, out,
        activations == Activations::Verify ? ops::verify_linear_policy(p.policy) : p.policy, work, stream);
}

namespace {

// Projections of one x side by side (ops::project_side_by_side: a GGUF layer's [q; k] and its v
// in a wider type on the R8 kernel). False leaves them to the caller.
bool project_side_by_side(const Tensor& x, std::span<const Projection* const> projections,
                          std::span<Tensor* const> outputs, DeviceArena& work, cudaStream_t stream,
                          Activations activations) {
    if (projections.size() != outputs.size() ||
        projections.size() > ops::kSideBySideMaxProjections) {
        return false;
    }
    ops::SideBySideProjection requests[ops::kSideBySideMaxProjections];
    for (std::size_t i = 0; i < projections.size(); ++i) {
        const Projection& p = *projections[i];
        requests[i]         = {&p.weight,
                       activations == Activations::Verify ? ops::verify_linear_policy(p.policy) : p.policy,
                               outputs[i]};
    }
    return ops::project_side_by_side(x, std::span(requests, projections.size()), work, stream);
}

} // namespace

TargetPass::TargetPass(const Model& model, DeviceContext& device)
    : model_(model), c_(model.config()), device_(device), side_(device), fork_(device),
      join_(device) {}

Target::Target(const Model& model, DeviceContext& device, DeviceArena& work,
               std::int32_t max_context, std::int32_t prefill_chunk, bool kv_fp8, bool kv_fp8_full)
    : model_(model), device_(device), work_(work), pass_(model, device) {
    const Config& c = model.config();
    kv_.reserve(c.layers);
    std::vector<std::size_t> plane(c.layers);
    for (std::int32_t i = 0; i < c.layers; ++i) {
        // A layer that reads shared keys and values binds its source's planes.
        if (!c.owns_kv(i)) {
            plane[i] = plane[c.kv_source[i]];
            continue;
        }
        const auto& g      = c.geometry(c.kinds[i]);
        const bool sliding = c.kinds[i] == LayerKind::Sliding;
        // A sliding layer keeps a ring: a call of T queries reaches back window-1 keys before its
        // first query, so window + T - 1 slots hold every key any of them can see. T is the
        // prefill chunk, or at most kRingCallTokens where a wider call's rows wait in the workspace
        // (Config::short_rings); the ring is one slot wider (window + T). It keeps that size
        // even when the context is shorter: the attention op needs window + T - 1 slots for a
        // T-token call whatever the context (a 1024-token context with a 512 chunk failed its
        // first prefill with a 1024-slot ring).
        const std::int32_t ring_call =
            c.short_rings() ? std::min(prefill_chunk, static_cast<std::int32_t>(kRingCallTokens))
                            : prefill_chunk;
        const std::int32_t capacity = sliding ? c.sliding_window + ring_call : max_context;
        plane[i] = kv_.size();
        kv_.push_back(allocate_kv_planes(g.head_dim, capacity, g.kv_heads,
                                         sliding ? c.sliding_window : 0,
                                         kv_fp8 || (kv_fp8_full && !sliding)));
    }
    for (std::int32_t i = 0; i < c.layers; ++i) { views_.push_back(kv_[plane[i]].view); }
}

void Target::poison_kv() noexcept {
    const auto poison = debug_poison_byte();
    if (!poison) { return; }
    // Debug only: errors are sticky and surface at the next checked call.
    for (auto& layer : kv_) {
        (void)cudaMemsetAsync(layer.k.p, *poison, layer.k.bytes, device_.stream);
        (void)cudaMemsetAsync(layer.v.p, *poison, layer.v.bytes, device_.stream);
        if (layer.k_scale.p != nullptr) {
            (void)cudaMemsetAsync(layer.k_scale.p, *poison, layer.k_scale.bytes, device_.stream);
            (void)cudaMemsetAsync(layer.v_scale.p, *poison, layer.v_scale.bytes, device_.stream);
        }
    }
}

std::uint64_t Target::kv_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& layer : kv_) {
        bytes += layer.k.bytes + layer.v.bytes + layer.k_scale.bytes + layer.v_scale.bytes;
    }
    return bytes;
}

std::size_t Target::workspace_bytes(const Model& model, std::int32_t max_context,
                                    std::int32_t prefill_chunk, std::int32_t head_columns,
                                    CodedRows coded) {
    const auto& c = model.config();
    // Every projection a layer runs, as the plan without the weights lists them too
    // (models/gemma4/workspace.h): one function sizes both.
    std::vector<WorkspaceLinear> linears;
    const auto add = [&](const Projection& p, bool geglu = false) {
        if (p.weight.n == 0) { return; } // a sharing layer's key; k_eq_v's value
        linears.push_back({p.weight.qtype, p.weight.n, p.weight.k, p.policy, geglu});
    };
    if (c.ple()) { add(model.weights().ple_projection); }
    std::size_t routed = 0;
    for (const auto& layer : model.weights().layers) {
        if (c.ple()) {
            add(layer.ple_gate);
            add(layer.ple_output);
        }
        add(layer.output);
        add(layer.gate_up, layer.gate_up.weight.n > 0 && ops::linear_geglu_supports(layer.gate_up.weight));
        add(layer.down);
        if (layer.qkv) {
            add(*layer.qkv);
            add(layer.value);
        } else {
            for (const Projection* p : {&layer.query, &layer.key, &layer.value}) { add(*p); }
        }
        if (layer.generic_moe) {
            routed = std::max(routed, ops::moe_workspace_bytes(*layer.generic_moe, layer.generic_moe_config,
                                                               1, prefill_chunk));
        }
    }
    const Projection& head = model.weights().output_head;
    const WorkspaceLinear head_linear{head.weight.qtype, head.weight.n, head.weight.k, head.policy};
    return target_activation_bytes(c, prefill_chunk, head_columns) +
           target_op_bytes(c, linears, head_linear, max_context, prefill_chunk, head_columns,
                           routed, c.short_rings() ? static_cast<std::int32_t>(kRingCallTokens) : 0,
                           coded) +
           kTargetWorkspaceReserve;
}

// One pass of every layer over the T columns of x whose absolute positions are in `pos`.
// `h` enters holding input_norm(x) of layer 0 and leaves holding final_norm(x): each layer's
// closing residual update writes the next reader's normalized input in the same launch.
// FUSION-SITE: gemma4_target_geglu
void TargetPass::layers(DeviceArena& work_, Tensor& x, Tensor& h, Tensor pos, KvBindings kv,
                        ops::Gemma4AttentionEnvelope envelope, Activations activations,
                        const FeatureTap* tap, const Tensor* ple,
                        const Tensor* final_output) const {
    const cudaStream_t s     = device_.stream;
    std::int32_t t           = x.ne[1];
    std::int32_t batch       = kv.batch;
    const auto bound         = [&](std::span<const ops::Gemma4KvLayer> bindings) {
        return static_cast<std::int32_t>(bindings.size()) == c_.layers;
    };
    if (batch < 1 || t % batch != 0 || (kv.parts.empty() && !bound(kv.layers))) {
        throw std::invalid_argument("Gemma 4 forward: KV bindings do not match the layers or T");
    }
    if (!kv.parts.empty()) {
        std::int64_t columns = 0;
        for (const KvPart& part : kv.parts) {
            columns = part.columns > 0 && bound(part.layers) ? columns + part.columns : t + 1LL;
        }
        if (columns != t || batch != 1 || kv.image_block || kv.outputs.size() != kv.parts.size()) {
            throw std::invalid_argument("Gemma 4 forward: the parts do not make up the call");
        }
    }
    // A batched call runs attention over [.., T/B, B]; every other step is per column.
    std::int32_t row_tokens = t / batch;
    // Only a one-row call keeps its rows in the workspace (below), so a batched call must fit every
    // sliding ring whole.
    if (batch > 1) {
        for (const ops::Gemma4KvLayer& binding : kv.layers) {
            if (ring_short(binding, row_tokens)) {
                throw std::logic_error(
                    "Gemma 4 forward: a batched call wider than the sliding rings hold");
            }
        }
    }
    Tensor attention_pos = batch == 1 ? pos : pos.view({row_tokens, batch});
    Tensor attention_places;
    if (kv.places != nullptr) {
        attention_places = batch == 1 ? *kv.places : kv.places->view({row_tokens, batch});
    }
    const Tensor* const places = kv.places != nullptr ? &attention_places : nullptr;
    const auto eps       = c_.rms_norm_eps;
    const bool dump      = dumping(s);
    long long p0         = 0;
    if (dump) {
        std::int32_t first = 0;
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaMemcpy(&first, pos.data, sizeof(first), cudaMemcpyDeviceToHost));
        p0 = first;
        dump_tensor(h, t, p0, 0, "in");
    }
    // Behind the attention of the last layer with keys and values of its own nothing of a token but
    // its output is left to compute, so the call goes on with the tokens whose outputs are read
    // (KvBindings::outputs): the feed-forward of that layer, and the layers behind it that read
    // another's keys (E2B: 20 of 35).
    std::int32_t last_owner = c_.layers - 1;
    while (last_owner > 0 && !c_.owns_kv(last_owner)) { --last_owner; }
    const auto outputs = static_cast<std::int32_t>(kv.outputs.size());
    const bool narrows = outputs != 0 && (outputs < t || !kv.parts.empty());
    if (narrows && (batch != 1 || tap != nullptr || final_output != nullptr || places != nullptr ||
                    ((outputs > 1 || !kv.parts.empty()) && !bound(kv.output_layers)))) {
        throw std::invalid_argument("Gemma 4 forward: only a prompt's call returns some of its "
                                    "outputs, and it taps no layer");
    }
    Tensor ple_rows = ple != nullptr ? *ple : Tensor{};
    for (std::int32_t i = 0; i < c_.layers; ++i) {
        const auto& layer       = model_.weights().layers[i];
        const auto& g           = c_.geometry(layer.kind);
        const auto d            = g.head_dim;
        const auto q_rows       = c_.query_heads * d;
        const auto kv_rows      = g.kv_heads * d;
        const Tensor& next_norm = i + 1 < c_.layers ? model_.weights().layers[i + 1].input_norm
                                                    : model_.weights().final_norm;
        auto scope              = work_.scope();
        try {
            nvtx::ScopedRange range(layer.kind == LayerKind::Full ? nvtx::Name::PrefillLayerFull
                                                                  : nvtx::Name::PrefillLayerGdn,
                                    nvtx::Category::Attention, i);

            // Raw projections, then norms, RoPE and v_norm in one launch.
            Tensor q_src, k_src, v_src;
            Tensor q = work_.alloc(DType::BF16, {d, c_.query_heads, t});
            // Whether the last projection released the preparation (project_release_next; a
            // side-by-side launch does not). Not under a dump, which copies between them.
            bool qkv_released       = false;
            const auto project_last = [&](const Projection& p, Tensor& out) {
                if (dump) {
                    project(h, p, out, work_, s, activations);
                } else {
                    qkv_released = project_release_next(h, p, out, work_, s, activations);
                }
            };
            if (!c_.owns_kv(i)) {
                // KV sharing: queries only, over the keys and values its source layer wrote
                // (kv.layers[i] binds the source's cache).
                q_src = work_.alloc(DType::BF16, {q_rows, t});
                project(h, layer.query, q_src, work_, s, activations);
                ops::gemma4_q_prepare(q_src, d, layer.query_norm, eps, pos, g.rope_theta,
                                      g.rotary_pairs, q, s, kv.layers[i].turned);
            } else if (layer.qkv) {
                Tensor packed = work_.alloc(DType::BF16, {layer.qkv->weight.n, t});
                q_src = packed.slice(0, 0, q_rows);
                k_src = packed.slice(0, q_rows, kv_rows);
                if (layer.qkv->weight.n == q_rows + 2 * kv_rows) {
                    project_last(*layer.qkv, packed);
                    v_src = packed.slice(0, q_rows + kv_rows, kv_rows);
                } else if (layer.value.weight.n != 0) {
                    // [q; k] packed, v apart in its own type (beside it in one launch where the
                    // side-by-side route admits both).
                    v_src = work_.alloc(DType::BF16, {kv_rows, t});
                    const Projection* p[] = {&*layer.qkv, &layer.value};
                    Tensor* o[]           = {&packed, &v_src};
                    if (!project_side_by_side(h, p, o, work_, s, activations)) {
                        project(h, *layer.qkv, packed, work_, s, activations);
                        project_last(layer.value, v_src);
                    }
                } else {
                    project_last(*layer.qkv, packed);
                    v_src = k_src; // k_eq_v
                }
            } else {
                q_src = work_.alloc(DType::BF16, {q_rows, t});
                k_src = work_.alloc(DType::BF16, {kv_rows, t});
                const bool has_v = layer.value.weight.n != 0;
                if (has_v) { v_src = work_.alloc(DType::BF16, {kv_rows, t}); }
                const Projection* p[] = {&layer.query, &layer.key, &layer.value};
                Tensor* o[]           = {&q_src, &k_src, &v_src};
                const std::size_t n   = has_v ? 3 : 2;
                if (!project_side_by_side(h, std::span(p).first(n), std::span(o).first(n), work_, s,
                                          activations)) {
                    project(h, layer.query, q_src, work_, s, activations);
                    if (has_v) {
                        project(h, layer.key, k_src, work_, s, activations);
                        project_last(layer.value, v_src);
                    } else {
                        project_last(layer.key, k_src);
                    }
                }
                if (!has_v) { v_src = k_src; }
            }
            // Norms, RoPE and v_norm in one launch; keys and values land in this layer's cache
            // slots directly.
            // The rows of a call too wide for a sliding layer's ring (ring_short) stay in the
            // workspace until the layer has attended: in the ring they would overwrite keys its
            // first queries still see. Only a model whose layers read no other layer's ring has
            // rings so short (Config::short_rings: a reader finds the source's last rows alone).
            // Pages take a call straight as long as it ends within their rows: nothing is
            // overwritten yet.
            Tensor context = work_.alloc(DType::BF16, {d, c_.query_heads, t});
            // The columns [first, first + n) of a one-row call, over the keys and values of
            // `binding`.
            const auto attend = [&](const ops::Gemma4KvLayer& binding, std::int32_t first,
                                    std::int32_t n, ops::Gemma4AttentionEnvelope own) {
                const bool turns =
                    binding.ring_rows == 0 ||
                    own.max_visible_keys > static_cast<std::uint32_t>(binding.ring_rows);
                const bool apart = c_.short_rings() && turns && ring_short(binding, n);
                // The attention checks the ring against its envelope: this call's own width, where
                // the ring does not hold the widest one.
                own.max_tokens  = ring_short(binding, own.max_tokens) ? n : own.max_tokens;
                own.unit_values = true;
                own.coded_rows  = binding.k_scale.data != nullptr;
                auto rows_scope = work_.scope();
                const ops::Gemma4KvLayer rows =
                    apart ? call_storage(work_, binding, n) : ops::Gemma4KvLayer{};
                const Tensor at = pos.slice(0, first, n);
                Tensor queries  = q.slice(2, first, n);
                if (c_.owns_kv(i)) {
                    ops::gemma4_qkv_prepare(q_src.slice(1, first, n), k_src.slice(1, first, n),
                                            v_src.slice(1, first, n), d, layer.query_norm,
                                            layer.key_norm, eps, at, g.rope_theta, g.rotary_pairs,
                                            queries, apart ? rows : binding, s,
                                            qkv_released && first == 0, kv.places);
                }
                {
                    // Ops that own a workspace see all of it as theirs; give them a carved span.
                    auto attention_scope = work_.scope();
                    WorkspaceArena scratch(work_.alloc_bytes(std::max<std::size_t>(
                        ops::gemma4_attention_batch_workspace_bytes(
                            work_, 1, d, c_.query_heads, g.kv_heads, own, binding.window),
                        256)));
                    Tensor out      = context.slice(2, first, n);
                    const auto mask = kv.image_block && binding.window > 0
                                          ? ops::Gemma4AttentionMask::Block
                                          : ops::Gemma4AttentionMask::Causal;
                    ops::gemma4_attention(queries, at, binding, c_.attention_scale, own, scratch,
                                          out, s, mask, nullptr, places, apart ? &rows : nullptr);
                }
                if (apart) { ops::gemma4_kv_copy(rows, binding, at, s); }
            };
            if (!kv.parts.empty()) {
                std::int32_t first = 0;
                for (const KvPart& part : kv.parts) {
                    attend(part.layers[i], first, part.columns,
                           {part.max_visible_keys, part.columns});
                    first += part.columns;
                }
            } else if (batch == 1) {
                attend(kv.layers[i], 0, t, envelope);
            } else {
                ops::Gemma4AttentionEnvelope promise = envelope;
                promise.unit_values                  = true;
                promise.coded_rows                   = kv.layers[i].k_scale.data != nullptr;
                if (c_.owns_kv(i)) {
                    ops::gemma4_qkv_prepare(q_src, k_src, v_src, d, layer.query_norm,
                                            layer.key_norm, eps, pos, g.rope_theta, g.rotary_pairs,
                                            q, kv.layers[i], s, qkv_released, kv.places);
                }
                auto attention_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(std::max<std::size_t>(
                    ops::gemma4_attention_batch_workspace_bytes(
                        work_, batch, d, c_.query_heads, g.kv_heads, promise, kv.layers[i].window),
                    256)));
                const Tensor q_rows = q.view({d, c_.query_heads, row_tokens, batch});
                Tensor context_rows = context.view({d, c_.query_heads, row_tokens, batch});
                ops::gemma4_attention(q_rows, attention_pos, kv.layers[i], c_.attention_scale,
                                      promise, scratch, context_rows, s,
                                      ops::Gemma4AttentionMask::Causal, nullptr, places);
            }
            if (narrows && i == last_owner) {
                // All five views have independent allocations. Keep the singleton
                // view and the general serial fallback without allocating staging.
                const bool compacted = [&] {
                    if (outputs <= 1 || outputs > 8) return false;
                    NarrowColumns plan{};
                    int n            = 0;
                    const auto plane = [&](const Tensor& tensor, int dim) {
                        if (!tensor.is_contiguous() || tensor.ne[dim] != t) return false;
                        const auto bytes = tensor.slice(dim, 0, 1).bytes();
                        if (bytes % 4 || bytes > 0x7fffffffu) return false;
                        plan.plane[n++] = {tensor.data, static_cast<unsigned>(bytes / 4)};
                        return true;
                    };
                    if (!plane(context, 2) || !plane(x, 1) || !plane(h, 1) || !plane(pos, 0) ||
                        (ple && !plane(ple_rows, 1)))
                        return false;
                    std::copy(kv.outputs.begin(), kv.outputs.end(), plan.source);
                    return narrow_columns(plan, n, outputs, t, s);
                }();
                const auto keep = [&](Tensor& columns, int dim) {
                    const Tensor all = columns;
                    if (outputs == 1) {
                        columns = all.slice(dim, kv.outputs[0], 1);
                        return;
                    }
                    if (compacted) {
                        columns = all.slice(dim, 0, outputs);
                        return;
                    }
                    // In place: a column moves toward the front, past none that is still to move.
                    for (std::int32_t j = 0; j < outputs; ++j) {
                        if (kv.outputs[j] == j) { continue; }
                        const Tensor from = all.slice(dim, kv.outputs[j], 1);
                        CUDA_CHECK(cudaMemcpyAsync(all.slice(dim, j, 1).data, from.data,
                                                   from.bytes(), cudaMemcpyDeviceToDevice, s));
                    }
                    columns = all.slice(dim, 0, outputs);
                };
                keep(context, 2);
                keep(x, 1);
                keep(h, 1);
                keep(pos, 0);
                if (ple != nullptr) { keep(ple_rows, 1); }
                t                   = outputs;
                batch               = outputs;
                row_tokens          = 1;
                envelope.max_tokens = 1;
                attention_pos       = batch == 1 ? pos : pos.view({row_tokens, batch});
                if (batch > 1 || !kv.parts.empty()) { kv.layers = kv.output_layers; }
                kv.parts = {};
            }
            if (dump) {
                dump_tensor(q, t, p0, i, "q");
                dump_tensor(context, t, p0, i, "attn");
            }
            Tensor branch = work_.alloc(DType::BF16, {c_.hidden_size, t});
            // The residual update below joins the output projection when its launch released it
            // (not under a dump: the copy of `branch` would sit between them).
            const bool released =
                !dump && project_release_next(context.view({q_rows, t}), layer.output, branch,
                                              work_, s, activations);
            if (dump)
                project(context.view({q_rows, t}), layer.output, branch, work_, s, activations);
            if (dump) { dump_tensor(branch, t, p0, i, "ao"); }

            // Residual update after attention, emitting the feed-forward inputs.
            Tensor ffn_input = work_.alloc(DType::BF16, {c_.hidden_size, t});
            Tensor expert_input =
                layer.has_moe() ? work_.alloc(DType::BF16, {c_.hidden_size, t}) : Tensor{};
            // The generic MoE's router reads rmsnorm(x) with the folded router scale: a third
            // output of the same update, off the expert branch's critical path.
            Tensor router_input =
                layer.generic_moe ? work_.alloc(DType::BF16, {c_.hidden_size, t}) : Tensor{};
            const ops::ResidualNormOutput ffn_inputs[] = {{layer.pre_ffn_norm, ffn_input},
                                                          {layer.pre_moe_norm, expert_input},
                                                          {layer.router_norm, router_input}};
            const std::size_t outputs = layer.generic_moe ? 3 : layer.has_moe() ? 2 : 1;
            Tensor product;
            bool prepared_geglu   = false;
            const auto ffn_policy = activations == Activations::Verify
                                        ? ops::verify_linear_policy(layer.gate_up.policy)
                                        : layer.gate_up.policy;
            if (!dump && !layer.has_moe() && t <= 8 && ops::allows_a8(ffn_policy) &&
                ops::linear_geglu_supports(layer.gate_up.weight)) {
                product        = work_.alloc(DType::BF16, {c_.intermediate[i], t});
                prepared_geglu = ops::try_gemma4_residual_geglu(
                    x, branch, layer.post_attention_norm, eps, ffn_inputs[0], layer.gate_up.weight,
                    product, ffn_policy, work_, s, released);
            }
            if (!prepared_geglu) {
                ops::gemma4_residual_norm(x, {branch}, layer.post_attention_norm, eps, 1.0F,
                                          std::span(ffn_inputs, outputs), s, released);
            }
            if (dump) {
                dump_tensor(x, t, p0, i, "h1");
                dump_tensor(ffn_input, t, p0, i, "ffin");
                if (layer.has_moe()) { dump_tensor(expert_input, t, p0, i, "ein"); }
            }

            // Feed-forward: a dense GeGLU MLP, joined on the MoE model by the expert bank.
            // The two branches read only what the update above wrote, so the expert bank runs
            // on a side stream (a parallel branch of the captured graph) while the dense MLP
            // runs here. Its output and workspace are carved before either starts, so the two
            // branches never share arena bytes.
            Tensor experts;
            std::optional<WorkspaceArena> moe_scratch;
            if (layer.generic_moe) {
                // The generic MoE Op (experts not in NVFP4): its router reads router_input (the
                // residual update's third output), the experts read expert_input.
                const auto& gm = *layer.generic_moe;
                experts        = work_.alloc(DType::BF16, {c_.hidden_size, t});
                moe_scratch.emplace(
                    work_.alloc_bytes(ops::moe_workspace_bytes(gm, layer.generic_moe_config, t, t))
                        .beside());
                fork_.record(s);
                fork_.wait(side_.get());
                ops::moe(expert_input, gm, layer.generic_moe_config, ops::MoeEpilogue::Store,
                         experts, *moe_scratch, side_.get(), &router_input);
                join_.record(side_.get());
            } else if (layer.moe) {
                experts = work_.alloc(DType::BF16, {c_.hidden_size, t});
                moe_scratch.emplace(
                    work_.alloc_bytes(ops::gemma4_moe_workspace_bytes(t, t)).beside());
                fork_.record(s);
                fork_.wait(side_.get());
                ops::gemma4_moe(x, expert_input, *layer.moe, eps, experts, *moe_scratch,
                                side_.get(), layer.moe_activations);
                join_.record(side_.get());
            }
            if (!product.data) product = work_.alloc(DType::BF16, {c_.intermediate[i], t});
            if (!prepared_geglu && ops::linear_geglu_supports(layer.gate_up.weight)) {
                // GeGLU in the projection's epilogue: no BF16 gate/up plane, no second kernel.
                auto geglu_scope = work_.scope();
                WorkspaceArena scratch(work_.alloc_bytes(
                    std::max<std::size_t>(ops::linear_geglu_workspace_capacity_bytes(
                                              layer.gate_up.weight.qtype, layer.gate_up.weight.n,
                                              layer.gate_up.weight.k, ffn_policy, t, t),
                                          256)));
                ops::linear_geglu(ffn_input, layer.gate_up.weight, product, ffn_policy, scratch, s);
            } else if (!prepared_geglu) {
                Tensor gate_up = work_.alloc(DType::BF16, {layer.gate_up.weight.n, t});
                project(ffn_input, layer.gate_up, gate_up, work_, s, activations);
                ops::gelu_tanh_mul(gate_up, product, s);
            }
            project(product, layer.down, branch, work_, s, activations);
            if (layer.has_moe()) {
                // Above the calls whose router selects and plans too, this last kernel becomes
                // ready together with the experts' first stage, and behind it it waited until all
                // of that stage had its place: 25 us a layer on an RTX 3090. In a shorter call the
                // stage runs by then, and going ahead only made it longer.
                if (t > ops::detail::moe::kRouterSimtMaxTokens) {
                    DecodeGraphDefinition::urgent(s);
                }
                join_.wait(s);
                WeightWalk::passes(s, layer.generic_moe
                                          ? ops::moe_expected_bytes(*layer.generic_moe,
                                                                    layer.generic_moe_config, t)
                                          : ops::gemma4_moe_expected_bytes(*layer.moe, t));
            }
            if (dump) {
                dump_tensor(branch, t, p0, i, "mlp");
                if (layer.has_moe()) { dump_tensor(experts, t, p0, i, "moe"); }
                if (layer.moe) {
                    // Every MoE route carves its selection first: ids I32 [8*cap], then the
                    // route weights FP32 [8*cap] at the next 256-byte boundary.
                    const std::int32_t cap = std::min<std::int32_t>(t, 4096);
                    const auto* base       = static_cast<const char*>(moe_scratch->base());
                    const std::size_t ids  = std::size_t(8) * cap * 4;
                    dump_columns(base, 32, t, p0, i, "sel");
                    dump_columns(base + (ids + 255) / 256 * 256, 32, t, p0, i, "rw");
                }
            }

            // A feature tap sees the rounded, scaled stream after the last
            // update, including the per-layer embedding block where present.
            Tensor feature;
            const Tensor* destination = nullptr;
            if (tap != nullptr && tap->slots[i] >= 0) {
                if (tap->project) {
                    throw std::logic_error("Gemma 4 taps features into the sink only "
                                           "(FeatureTap::project is the dense decoder's)");
                }
                feature     = tap->sink.slice(0, tap->slots[i] * c_.hidden_size, c_.hidden_size);
                destination = &feature;
            }

            // The feed-forward branch: the dense MLP, joined on the MoE model by the experts.
            const ops::ResidualBranch joined =
                layer.has_moe() ? ops::ResidualBranch{branch, &layer.post_mlp_norm, &experts,
                                                      &layer.post_moe_norm}
                                : ops::ResidualBranch{branch};
            // The final layer has consumed h. Its closing norm serves the verifier directly.
            if (i + 1 == c_.layers && final_output != nullptr) h = *final_output;
            if (ple != nullptr) {
                // The per-layer embedding block reads the stream after the feed-forward update,
                // and the layer scalar applies after it:
                //   x += norm(output(gelu_tanh(gate(x)) * ple_i), post_ple_norm);  x *= scale.
                ops::gemma4_residual_norm(x, joined, layer.post_ffn_norm, eps, 1.0F, {}, s);
                const std::int32_t pw = c_.ple_width;
                Tensor gate           = work_.alloc(DType::BF16, {pw, t});
                Tensor gated          = work_.alloc(DType::BF16, {pw, t});
                const auto up         = ple_rows.slice(0, i * pw, pw);
                const auto policy_of  = [&](const auto& projection) {
                    return activations == Activations::Verify
                                ? ops::verify_linear_policy(projection.policy)
                                : projection.policy;
                };
                if (!ops::try_gemma4_ple_gate(x, layer.ple_gate.weight, up, gated,
                                              policy_of(layer.ple_gate), work_, s)) {
                    project(x, layer.ple_gate, gate, work_, s, activations);
                    ops::gelu_tanh_mul(gate, up, gated, s);
                }
                const auto& output = layer.ple_output;
                if (!ops::try_gemma4_ple_output(gated, output.weight, branch, policy_of(output),
                                                work_, s)) {
                    project(gated, output, branch, work_, s, activations);
                }
                ops::gemma4_residual_norm(x, {branch}, layer.post_ple_norm, eps, layer.output_scale,
                                          {{next_norm, h}}, s, false, destination);
            } else {
                // A programmatic dependent of the down projection (and, through the join, of the
                // experts): its weights load under them; it waits before it reads either branch.
                ops::gemma4_residual_norm(x, joined, layer.post_ffn_norm, eps, layer.output_scale,
                                          {{next_norm, h}}, s, !dump, destination);
            }
            if (dump) { dump_tensor(x, t, p0, i, "x"); }
        } catch (const std::exception&) {
            rethrow_with_context("text/layers/" + std::to_string(i) + " T=" + std::to_string(t));
        }
    }
}

void Model::embed(const Tensor& ids, Tensor& out, cudaStream_t stream) const {
    ops::embedding(ids, weights_.token_embedding, out, stream);
    if (config_.embedding_scale != 1.0F) { ops::scale_bf16(out, config_.embedding_scale, stream); }
}

Tensor TargetPass::forward(DeviceArena& work, const Tensor& ids, const Tensor& pos, KvBindings kv,
                           ops::Gemma4AttentionEnvelope envelope, Activations activations,
                           const FeatureTap* tap, const Tensor* embeddings,
                           const Tensor* final_output) const {
    const std::int32_t t = ids.ne[0];
    const auto& w        = model_.weights();
    Tensor x             = work.alloc(DType::BF16, {c_.hidden_size, t});
    Tensor h             = work.alloc(DType::BF16, {c_.hidden_size, t});
    bool normalized      = false;
    if (embeddings != nullptr) {
        // An image's soft tokens enter as they are: the reference scatters them over the scaled
        // text embeddings, unscaled.
        if (embeddings->dtype != DType::BF16 || !embeddings->is_contiguous() ||
            embeddings->ne[0] != c_.hidden_size || embeddings->ne[1] != t || c_.ple() ||
            kv.batch != 1) {
            throw std::invalid_argument("Gemma 4 forward: image embeddings must be BF16 [hidden, T] "
                                        "of one sequence on a model without per-layer inputs");
        }
        CUDA_CHECK(cudaMemcpyAsync(x.data, embeddings->data, x.bytes(), cudaMemcpyDeviceToDevice,
                                   device_.stream));
    } else if (ops::try_embedding_norm(ids, w.token_embedding, c_.embedding_scale,
                                       w.layers.front().input_norm, c_.rms_norm_eps, x, h,
                                       device_.stream)) {
        normalized = true;
    } else if (c_.embedding_scale != 1.f) {
        // A preserved token table has not absorbed the embedding scale.
        ops::embedding(ids, w.token_embedding, x, device_.stream);
        normalized = ops::try_gemma4_scale_norm(x, c_.embedding_scale, w.layers.front().input_norm,
                                                c_.rms_norm_eps, h, device_.stream);
        if (!normalized) ops::scale_bf16(x, c_.embedding_scale, device_.stream);
    } else {
        model_.embed(ids, x, device_.stream);
    }
    // Per-layer inputs: the table rows of each token plus the normed projection of its embedding,
    // one P-wide slice per layer, alive for the whole pass.
    Tensor ple;
    if (c_.ple()) {
        ple = work.alloc(DType::BF16, {c_.layers * c_.ple_width, t});
        project(x, w.ple_projection, ple, work, device_.stream, activations);
        if (!ops::try_gemma4_ple_lookup(ids, w.ple_table, w.ple_norm, c_.rms_norm_eps,
                                        c_.ple_projection_scale, c_.ple_embedding_scale,
                                        c_.ple_input_scale, ple, device_.stream)) {
            auto scope  = work.scope();
            Tensor rows = work.alloc(DType::BF16, {c_.layers * c_.ple_width, t});
            ops::embedding(ids, w.ple_table, rows, device_.stream);
            ops::gemma4_ple_inputs(ple, rows, w.ple_norm, c_.rms_norm_eps, c_.ple_projection_scale,
                                   c_.ple_embedding_scale, c_.ple_input_scale, ple, device_.stream);
        }
    }
    if (!normalized)
        ops::rmsnorm(x, w.layers.front().input_norm, c_.rms_norm_eps, false, h, device_.stream);
    layers(work, x, h, pos, kv, envelope, activations, tap, c_.ple() ? &ple : nullptr,
           final_output);
    return h;
}

void TargetPass::head(DeviceArena& work, const Tensor& normed, Tensor& out,
                      const ops::HeadReading* reading) const {
    const cudaStream_t s = device_.stream;
    bool projected       = false;
    if (reading != nullptr) {
        ops::HeadReading capped = *reading;
        capped.softcap          = c_.softcap.value_or(0.0F);
        projected               = model_.verify_head()->project(normed, out, capped, work, s);
    }
    if (!projected) { project(normed, model_.weights().output_head, out, work, s); }
    if (c_.softcap) { ops::logit_softcap(out, *c_.softcap, s); }
}

void TargetPass::uncapped_head(DeviceArena& work, const Tensor& normed, Tensor& out,
                               Activations activations) const {
    project(normed, model_.weights().output_head, out, work, device_.stream, activations);
}

Tensor Target::forward(const Tensor& ids, const Tensor& pos, ops::Gemma4AttentionEnvelope envelope,
                       Activations activations, const FeatureTap* tap) {
    return pass_.forward(work_, ids, pos, {.layers = views_}, envelope, activations, tap);
}

void Target::head(const Tensor& normed, Tensor& out) { pass_.head(work_, normed, out); }

void Target::uncapped_head(const Tensor& normed, Tensor& out, Activations activations) {
    pass_.uncapped_head(work_, normed, out, activations);
}

speculation::TargetShape Target::shape() const noexcept {
    const auto& c = model_.config();
    return {c.hidden_size, c.vocab_size, c.layers};
}

Tensor Target::draft_forward(const Tensor& ids, const Tensor& pos,
                             ops::Gemma4AttentionEnvelope envelope, bool verify,
                             const FeatureTap* tap) {
    return forward(ids, pos, envelope, verify ? Activations::Verify : Activations::Recorded, tap);
}

void Target::greedy_logits(const Tensor& normed, Tensor& out, bool verify) {
    uncapped_head(normed, out, verify ? Activations::Verify : Activations::Recorded);
}

void Target::draft_embedding(const Tensor& ids, Tensor& out) {
    // The drafter reads the rows scaled by sqrt(H). A table kept as published (a GGUF's) has not
    // absorbed that scale.
    model_.embed(ids, out, device_.stream);
}

} // namespace ninferno::models::gemma4
