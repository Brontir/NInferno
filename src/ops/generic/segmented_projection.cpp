#include "ninferno/ops/segmented_projection.h"

#include "core/checked.h"
#include "core/device_class.h"
#include "core/layout.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/gemma4_fused.h"
#include "ninferno/ops/rmsnorm.h"
#include "ninferno/ops/silu_mul.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_split_k.h"
#include "ops/gdn_input_proj/gdn_projected_conv.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/segmented_gating.h"
#include "ops/linear/linear_registry.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::ops {
namespace {

namespace generic = detail::generic;

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

// A contiguous tensor read as [first dimension, all remaining extents].
Tensor as_matrix(const Tensor& t) {
    return t.view({t.ne[0], t.ne[1] * t.ne[2] * t.ne[3]});
}

bool same_parent(const ProjectionSlice& a, const ProjectionSlice& b) {
    return a.parent.qdata == b.parent.qdata && a.parent.qtype == b.parent.qtype &&
           a.policy == b.policy && a.row_begin + a.rows == b.row_begin &&
           a.parent.input_scale_divisor == b.parent.input_scale_divisor;
}

std::size_t slice_capacity(const ProjectionSlice& s, std::int32_t min_tokens,
                           std::int32_t max_tokens) {
    // Consecutive slices of one parent can become a call up to the parent's rows. The ring tile's
    // CTAs, and with them its workspace, need not grow with the rows.
    std::size_t most = 0;
    for (const std::int32_t rows : {s.rows, std::max(s.rows, s.parent.n)}) {
        most =
            std::max(most, generic::workspace_capacity_bytes({s.parent.qtype, s.policy, rows,
                                                              s.parent.k, generic::Epilogue::Store},
                                                             &s.parent, min_tokens, max_tokens));
    }
    return most;
}

// Runs the projection: consecutive slices of one parent become one call; each call's rows are
// spread over the outputs they intersect.
// FUSION-SITE: vec_shared_quantize
void project(const Tensor& x_matrix, const SegmentedProjectionWeights& w,
             std::span<const ProjectionOutput> outputs, WorkspaceArena& workspace,
             cudaStream_t stream) {
    require(!w.slices.empty(), "segmented projection: no slices");
    std::int32_t output_rows = 0;
    for (const auto& o : outputs) {
        require(o.tensor != nullptr && o.rows > 0 && o.row_offset >= 0,
                "segmented projection: invalid output region");
        output_rows += o.rows;
    }
    require(output_rows == w.rows(), "segmented projection: outputs do not cover the rows");
    // Everything below is scratch: the outputs are the caller's.
    auto scope = workspace.scope();

    // ggml's vector kernel quantizes its x to q8_1 in every call: where two or more slice groups
    // take it (a GGUF layer's q/k/v/z or gate/up of mixed formats), x is quantized once for all.
    // A call whose route turns out otherwise ignores the activation; one that takes the kernel
    // without it quantizes x itself.
    std::optional<generic::PreparedActivation> prepared;
    std::size_t parent_groups = 1;
    for (std::size_t g = 1; g < w.slices.size(); ++g) {
        if (!same_parent(w.slices[g - 1], w.slices[g])) ++parent_groups;
    }
    const auto tokens = x_matrix.ne[1];
    if (parent_groups >= 2 && tokens > 0 && tokens <= generic::kGgmlVecMaxTokens) {
        const auto bytes = generic::ggml_vec_activation_bytes(x_matrix.ne[0], tokens);
        // Check the space the projections will see after sharing the quantized activation,
        // including both 256-byte alignment steps.
        const auto base  = reinterpret_cast<std::uintptr_t>(workspace.base());
        const auto start = align_up(base + workspace.used(), 256, "shared activation");
        const auto next  = align_up(start + bytes, 256, "projection workspace") - base;
        const auto free  = next <= workspace.capacity() ? workspace.capacity() - next : 0;
        int vec_groups   = 0;
        for (std::size_t g = 0; g < w.slices.size();) {
            std::size_t h       = g + 1;
            std::int32_t g_rows = w.slices[g].rows;
            while (h < w.slices.size() && same_parent(w.slices[h - 1], w.slices[h])) {
                g_rows += w.slices[h].rows;
                ++h;
            }
            const ProjectionSlice& s = w.slices[g];
            if (generic::ggml_vec_takes_tuned(x_matrix, s.parent, s.policy, s.row_begin, g_rows,
                                              free, stream)) {
                ++vec_groups;
            }
            g = h;
        }
        // Sharing must leave the ordinary workspace for every slice, including those that run
        // a different route. In a short arena the allocation could otherwise change their route.
        if (vec_groups >= 2 && std::ranges::all_of(w.slices, [&](const ProjectionSlice& s) {
                return slice_capacity(s, tokens, tokens) <= free;
            })) {
            void* q8 = workspace.alloc_bytes(bytes).data;
            prepared = generic::ggml_vec_quantize(x_matrix, q8, stream);
        }
    }

    std::int32_t logical = 0; // logical row of the current slice group
    std::size_t i        = 0;
    // Every call reads x and writes its own output rows, so a call may run alongside the one
    // before it (generic::Call::join_previous) once that one lets it start (release_next). The
    // chain asks only what the launches grant: a call runs once the next one is known (the last
    // releases nothing), and the next asks to join only if run() reports that this one released
    // (generic::launch_overlap: a route that does not release, such as the pre-quantized R8 form
    // or a device without programmatic dependent launch, gives the next call no join to ask for).
    std::optional<generic::Call> pending;
    LinearPolicy pending_policy = LinearPolicy::A16Only;
    const auto launch           = [&](bool next) {
        pending->release_next = next;
        bool released         = false;
        generic::run(*pending, pending_policy, &workspace, stream, &released);
        return released;
    };
    while (i < w.slices.size()) {
        std::size_t j        = i + 1;
        std::int32_t rows    = w.slices[i].rows;
        while (j < w.slices.size() && same_parent(w.slices[j - 1], w.slices[j])) {
            rows += w.slices[j].rows;
            ++j;
        }
        // Logical rows [logical, logical + rows) of parent rows [row_begin, row_begin + rows).
        const ProjectionSlice& first = w.slices[i];
        std::int32_t done            = 0;
        while (done < rows) {
            // The weight is the whole parent, the call's rows in call.rows: run() prices those
            // rows' share of its bytes, not the parent (bytes_per_weight, #640).
            generic::Call call;
            call.x         = &x_matrix;
            call.weight    = &first.parent;
            call.row_begin = first.row_begin + done;
            call.epilogue  = generic::Epilogue::Store;
            call.segments  = 0;
            call.prepared        = prepared ? &*prepared : nullptr;
            std::int32_t o_begin = 0;
            std::int32_t taken   = 0;
            for (const auto& o : outputs) {
                const std::int32_t lo = std::max(o_begin, logical + done + taken);
                const std::int32_t hi = std::min(o_begin + o.rows, logical + rows);
                if (lo < hi && lo == logical + done + taken &&
                    call.segments < generic::kMaxSegments) {
                    call.out[call.segments]            = o.tensor;
                    call.out_row_offset[call.segments] = o.row_offset + (lo - o_begin);
                    call.segment_rows[call.segments]   = hi - lo;
                    ++call.segments;
                    taken += hi - lo;
                }
                o_begin += o.rows;
            }
            require(taken > 0, "segmented projection: output mapping failed");
            call.rows          = taken;
            call.join_previous = pending.has_value() && launch(true);
            pending        = call;
            pending_policy = first.policy;
            done += taken;
        }
        logical += rows;
        i = j;
    }
    launch(false);
}

std::size_t projection_capacity(const SegmentedProjectionWeights& w, std::int32_t min_tokens,
                                std::int32_t max_tokens) {
    std::size_t bytes  = 0;
    std::size_t shared = 0; // project()'s q8_1 activation for the vector kernel's calls
    for (const auto& s : w.slices) {
        if (generic::ggml_vec_format(s.parent.qtype) && allows_a8(s.policy) &&
            (s.parent.k % static_cast<std::int32_t>(ggml_block_values(s.parent.qtype))) == 0 &&
            min_tokens <= generic::kGgmlVecMaxTokens) {
            shared =
                std::max(shared, generic::ggml_vec_activation_bytes(
                                     s.parent.k, std::min(max_tokens, generic::kGgmlVecMaxTokens)) +
                                     256);
        }
        bytes = std::max(bytes, slice_capacity(s, min_tokens, max_tokens));
    }
    return bytes + shared;
}

// The two halves of a [gate; up] projection as one weight's consecutive rows each, or nullopt.
std::optional<std::pair<generic::PairHalf, generic::PairHalf>>
gated_halves(const SegmentedProjectionWeights& w) {
    const std::int32_t half = w.rows() / 2;
    if (w.rows() != 2 * half || half <= 0) return std::nullopt;
    std::optional<generic::PairHalf> gate, up;
    std::int32_t logical = 0;
    for (std::size_t i = 0; i < w.slices.size();) {
        std::size_t j     = i + 1;
        std::int32_t rows = w.slices[i].rows;
        while (j < w.slices.size() && same_parent(w.slices[j - 1], w.slices[j])) {
            rows += w.slices[j].rows;
            ++j;
        }
        const generic::PairHalf h{&w.slices[i].parent, w.slices[i].policy, w.slices[i].row_begin};
        if (logical == 0 && rows == half) {
            gate = h;
        } else if (logical == half && rows == half) {
            up = h;
        } else {
            return std::nullopt;
        }
        logical += rows;
        i = j;
    }
    if (!gate || !up) return std::nullopt;
    return std::pair{*gate, *up};
}

} // namespace

std::size_t segmented_swiglu_workspace_capacity_bytes(const SegmentedProjectionWeights& weights,
                                                      std::int32_t min_tokens,
                                                      std::int32_t max_tokens) {
    require(min_tokens > 0 && max_tokens >= min_tokens,
            "segmented swiglu workspace: invalid token interval");
    // The separate path: the [gate; up] rows in BF16, then the projection's own workspace.
    const std::size_t separate =
        static_cast<std::size_t>(weights.rows()) * max_tokens * sizeof(std::uint16_t) + 256 +
        projection_capacity(weights, min_tokens, max_tokens);
    return std::max(
        separate, segmented_swiglu_pair_workspace_capacity_bytes(weights, min_tokens, max_tokens));
}

std::size_t
segmented_swiglu_pair_workspace_capacity_bytes(const SegmentedProjectionWeights& weights,
                                               std::int32_t min_tokens, std::int32_t max_tokens) {
    require(min_tokens > 0 && max_tokens >= min_tokens,
            "segmented swiglu workspace: invalid token interval");
    if (!gated_halves(weights)) return 0;
    const std::int32_t half = weights.rows() / 2;
    std::size_t bytes       = 0;
    if (generic::ggml_gated_pair_for(min_tokens) == generic::GgmlGatedPair::Vec) {
        bytes = generic::ggml_vec_gated_pair_bytes(
            weights.columns(), half, std::min(max_tokens, generic::kGgmlVecMaxTokens));
    }
    // The matrix kernel's band, or its prefill slice where that route holds (its route decides
    // per call; sized for its widest width).
    if (generic::ggml_gated_pair_for(max_tokens) == generic::GgmlGatedPair::Mmq) {
        const auto halves = *gated_halves(weights);
        const std::int32_t slice =
            std::min(generic::ggml_mmq_slice_tokens(halves.first.weight->qtype),
                     generic::ggml_mmq_slice_tokens(halves.second.weight->qtype));
        bytes = std::max(bytes, generic::ggml_mmq_gated_pair_bytes(weights.columns(), half,
                                                                   std::min(max_tokens, slice)));
    }
    return bytes;
}

bool segmented_swiglu_pair(const Tensor& x, const SegmentedProjectionWeights& weights, bool gelu,
                           Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t half = weights.rows() / 2;
    const Tensor xm         = as_matrix(x);
    if (weights.rows() != 2 * half || out.dtype != DType::BF16 || out.ne[0] != half ||
        out.ne[1] != xm.ne[1] || !out.is_contiguous()) {
        return false;
    }
    const auto halves = gated_halves(weights);
    if (!halves) return false;
    if (generic::ggml_gated_pair_for(xm.ne[1]) == generic::GgmlGatedPair::Vec) {
        return generic::ggml_vec_gated_pair(xm, halves->first, halves->second, half, gelu, out,
                                            workspace, nullptr, stream);
    }
    return generic::ggml_mmq_gated_pair(xm, halves->first, halves->second, half, gelu, out,
                                        workspace, stream);
}

void segmented_swiglu(const Tensor& x, const SegmentedProjectionWeights& weights, bool gelu,
                      Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t half = weights.rows() / 2;
    const Tensor xm         = as_matrix(x);
    require(weights.rows() == 2 * half && out.dtype == DType::BF16 && out.ne[0] == half &&
                out.ne[1] == xm.ne[1] && out.is_contiguous(),
            "segmented swiglu: out must be BF16 [rows / 2, T]");
    if (segmented_swiglu_pair(x, weights, gelu, out, workspace, stream)) return;
    auto scope     = workspace.scope();
    Tensor gate_up = workspace.alloc(DType::BF16, {weights.rows(), xm.ne[1]});
    {
        auto call = workspace.scope();
        const std::array outputs{ProjectionOutput{&gate_up, 0, weights.rows()}};
        project(xm, weights, outputs, workspace, stream);
    }
    if (gelu) {
        gelu_tanh_mul(gate_up, out, stream);
    } else {
        silu_mul(gate_up.slice(0, 0, half), gate_up.slice(0, half, half), out, stream);
    }
}

std::size_t segmented_projection_workspace_capacity_bytes(const SegmentedProjectionWeights& weights,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens) {
    require(min_tokens > 0 && max_tokens >= min_tokens,
            "segmented projection workspace: invalid token interval");
    return projection_capacity(weights, min_tokens, max_tokens);
}

void segmented_projection(const Tensor& x, const SegmentedProjectionWeights& weights,
                          std::span<const ProjectionOutput> outputs, WorkspaceArena& workspace,
                          cudaStream_t stream) {
    require(x.ne[0] == weights.columns(), "segmented projection: x rows differ from K");
    const Tensor x_matrix = as_matrix(x);
    project(x_matrix, weights, outputs, workspace, stream);
}

std::size_t segmented_gdn_conv_workspace_capacity_bytes(const SegmentedProjectionWeights& weights,
                                                        std::int32_t channels,
                                                        std::int32_t batch_size,
                                                        std::int32_t min_width,
                                                        std::int32_t max_width) {
    require(channels > 0 && batch_size > 0 && min_width > 0 && max_width >= min_width,
            "segmented GDN conv workspace: invalid domain");
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {channels, max_width * batch_size});
    const std::size_t projection =
        projection_capacity(weights, min_width * batch_size, max_width * batch_size);
    if (projection != 0) (void)layout.alloc_bytes(projection);
    return layout.peak_bytes(1);
}

void segmented_gdn_input_proj_conv_snapshot(
    const Tensor& x, const SegmentedProjectionWeights& weights, const Tensor& conv_weight,
    Tensor& conv_states, const Tensor& valid_columns, const Tensor& initial_state_slots,
    const Tensor& snapshot_base_slots, Tensor& query, Tensor& key, Tensor& value, Tensor& z,
    WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t channels = query.ne[0] + key.ne[0] + value.ne[0];
    const std::int32_t width    = x.ne[1];
    const std::int32_t batch    = x.ne[2];
    require(weights.rows() == channels + z.ne[0], "segmented GDN snapshot: row profile differs");
    auto scope       = workspace.scope();
    Tensor projected = workspace.alloc(DType::BF16, {channels, width * batch});
    Tensor z_matrix  = as_matrix(z);
    const ProjectionOutput outputs[] = {{&projected, 0, channels}, {&z_matrix, 0, z.ne[0]}};
    project(as_matrix(x), weights, outputs, workspace, stream);
    Tensor projected_block(projected.data, DType::BF16, {channels, width, batch});
    detail::gdn_projected_conv_snapshot_launch(projected_block, conv_weight, conv_states,
                                               valid_columns, initial_state_slots,
                                               snapshot_base_slots, query, key, value, stream);
}

void segmented_gdn_input_proj_conv_record(
    const Tensor& x, const SegmentedProjectionWeights& weights, const Tensor& conv_weight,
    const Tensor& conv_states, const Tensor& valid_columns, const Tensor& initial_state_slots,
    Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& z,
    WorkspaceArena& workspace, cudaStream_t stream, const GdnSideColumns* sides) {
    const std::int32_t channels = query.ne[0] + key.ne[0] + value.ne[0];
    require(weights.rows() == channels + z.ne[0] && conv_record.ne[0] == channels,
            "segmented GDN record: row profile differs");
    auto scope             = workspace.scope();
    Tensor record_matrix   = as_matrix(conv_record);
    Tensor z_matrix        = as_matrix(z);
    const ProjectionOutput outputs[] = {{&record_matrix, 0, channels}, {&z_matrix, 0, z.ne[0]}};
    project(as_matrix(x), weights, outputs, workspace, stream);
    if (sides != nullptr) {
        detail::gdn_projected_conv_sides_launch(conv_record, conv_weight, conv_states,
                                                valid_columns, *sides, initial_state_slots, query,
                                                key, value, true, stream);
        return;
    }
    detail::gdn_projected_conv_record_launch(conv_record, conv_weight, conv_states, valid_columns,
                                             initial_state_slots, query, key, value, stream);
}

std::size_t segmented_gdn_norm_gating_workspace_capacity_bytes(
    const SegmentedProjectionWeights& weights, std::int32_t min_tokens, std::int32_t max_tokens) {
    require(min_tokens > 0 && max_tokens >= min_tokens,
            "segmented GDN control workspace: invalid token interval");
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {weights.rows(), max_tokens});
    std::size_t projection = projection_capacity(weights, min_tokens, max_tokens);
    {
        const ScopedInvariantRoutes prompt; // a prefill's
        projection = std::max(projection, projection_capacity(weights, min_tokens, max_tokens));
    }
    if (projection != 0) (void)layout.alloc_bytes(projection);
    // The fused kernel split in K: a prefill's calls of any width.
    const std::int32_t heads = weights.rows() / 2, d = weights.columns();
    if (!detail::gdn_split::reads(d, heads)) return layout.peak_bytes(1);
    return std::max(layout.peak_bytes(1),
                    generic::gdn_norm_gating_split_k_workspace_bytes(d, heads, max_tokens));
}

namespace {

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

// Rows [row, row + rows) of the bank as the fused control kernel reads them: they lie in one slice
// of a contiguous BF16 parent, or of a Q8_G32_FP16 row-split parent whose rows are K codes (no
// padding) with K / 32 FP16 scales each. Empty otherwise.
generic::GdnControlRows control_bank_rows(const SegmentedProjectionWeights& w, std::int32_t row,
                                          std::int32_t rows) {
    std::int32_t logical = 0;
    for (const auto& s : w.slices) {
        if (row >= logical && row + rows <= logical + s.rows) {
            const Weight& p           = s.parent;
            const std::size_t first   = static_cast<std::size_t>(s.row_begin) + (row - logical);
            const std::size_t columns = static_cast<std::size_t>(p.k);
            if (p.qtype == QType::BF16 && p.layout == QuantLayout::Contiguous &&
                p.qdata != nullptr && p.scales == nullptr && p.qhigh == nullptr) {
                const auto* data = static_cast<const std::uint8_t*>(p.qdata) +
                                   first * columns * sizeof(std::uint16_t);
                if (aligned16(data)) return {data, nullptr};
            }
            if (p.qtype == QType::Q8_G32_FP16 && p.layout == QuantLayout::RowSplit &&
                p.qdata != nullptr && p.scales != nullptr && p.qhigh == nullptr &&
                p.k % 32 == 0 && p.padded_shape[1] == p.k) {
                const auto* codes  = static_cast<const std::uint8_t*>(p.qdata) + first * columns;
                const auto* scales = static_cast<const std::uint8_t*>(p.scales) +
                                     first * (columns / 32) * sizeof(std::uint16_t);
                if ((reinterpret_cast<std::uintptr_t>(codes) & 7U) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(scales) & 1U) == 0) {
                    return {codes, scales};
                }
            }
            return {};
        }
        logical += s.rows;
    }
    return {};
}

} // namespace

std::int32_t segmented_fused_control_max_tokens() noexcept {
    if (invariant_routes_active()) return 0;
    return prefill_routes_active() ? std::numeric_limits<std::int32_t>::max()
                                   : kSegmentedFusedControlMaxTokens;
}

// FUSION-SITE: segmented_gdn_control
void segmented_gdn_norm_gating_proj(const Tensor& x, const Tensor& norm_weight, float eps,
                                    const SegmentedProjectionWeights& weights, const Tensor& A_log,
                                    const Tensor& dt_bias, WorkspaceArena& workspace, Tensor& h,
                                    Tensor& g, Tensor& beta, cudaStream_t stream) {
    const std::int32_t heads  = weights.rows() / 2;
    const std::int32_t tokens = x.ne[1] * x.ne[2] * x.ne[3];
    require(weights.rows() == 2 * heads && heads > 0, "segmented GDN control: A/B rows differ");
    require(g.ne[0] == heads && beta.ne[0] == heads && A_log.ne[0] == heads &&
                dt_bias.ne[0] == heads,
            "segmented GDN control: head count differs");
    // BF16 or Q8 a/b (a GGUF model's Q8_0 control): the norm, both projections and the gates in one
    // kernel. A decode or verify call takes the form that suits it and the board
    // (gdn_control_splits), a prefill's the one split in K whatever its width, for a token's bytes
    // there are the same in a call of any. The composed form below costs four dependent launches.
    // Q8 rows are read at 16-bit activations (the composed form's routes may quantize h to int8).
    // The fused forms sum K in orders of their own, so they stay out of the invariant route
    // profile.
    const std::int32_t d = x.ne[0];
    const bool prompt    = prefill_routes_active();
    if (tokens <= segmented_fused_control_max_tokens() && d % 8 == 0 && weights.columns() == d &&
        aligned16(x.data) && aligned16(norm_weight.data) && aligned16(h.data)) {
        const generic::GdnControlRows a = control_bank_rows(weights, 0, heads);
        const generic::GdnControlRows b = control_bank_rows(weights, heads, heads);
        if (a.rows != nullptr && b.rows != nullptr &&
            (a.scales == nullptr) == (b.scales == nullptr)) {
            Tensor x_matrix    = as_matrix(x);
            Tensor h_matrix    = as_matrix(h);
            Tensor g_matrix    = as_matrix(g);
            Tensor beta_matrix = as_matrix(beta);
            if (prompt ? detail::gdn_split::reads(d, heads)
                       : generic::gdn_norm_gating_splits(d, heads, tokens)) {
                generic::launch_gdn_norm_gating_split_k(x_matrix, norm_weight, eps, a, b, A_log,
                                                        dt_bias, workspace, h_matrix, g_matrix,
                                                        beta_matrix, stream);
                return;
            }
            if (!prompt) {
                generic::launch_gdn_norm_gating_simt(x_matrix, norm_weight, eps, a, b, A_log,
                                                     dt_bias, h_matrix, g_matrix, beta_matrix,
                                                     stream);
                return;
            }
        }
    }
    rmsnorm(x, norm_weight, eps, true, h, stream);
    auto scope = workspace.scope();
    Tensor ab  = workspace.alloc(DType::BF16, {2 * heads, tokens});
    const ProjectionOutput outputs[] = {{&ab, 0, 2 * heads}};
    {
        // A prefill's calls take the exact profile's routes: K split among a CTA's warps, the same
        // sums at every width. The prefill profile's own tiles hold 128 rows and more and go
        // through K in one chain, which these few rows wait for in a call of any width.
        const ScopedInvariantRoutes prompt(invariant_routes_active() || prefill_routes_active());
        project(as_matrix(h), weights, outputs, workspace, stream);
    }
    Tensor g_matrix    = as_matrix(g);
    Tensor beta_matrix = as_matrix(beta);
    generic::launch_gdn_gating_runtime(ab, A_log, dt_bias, g_matrix, beta_matrix, stream);
}

bool project_side_by_side(const Tensor& x, std::span<const SideBySideProjection> projections,
                          DeviceArena& work, cudaStream_t stream) {
    const std::int32_t t = x.ne[1];
    if (!device_class().features.pdl || t < 1 || t > kSideBySideMaxTokens || x.ne[2] != 1 ||
        x.ne[3] != 1 || projections.size() < 2 || projections.size() > kSideBySideMaxProjections) {
        return false;
    }
    // Reused across layers and steps: one pass runs at a time per thread.
    thread_local SegmentedProjectionWeights weights;
    weights.slices.clear();
    ProjectionOutput regions[kSideBySideMaxProjections];
    for (std::size_t i = 0; i < projections.size(); ++i) {
        const auto& p = projections[i];
        if (p.weight == nullptr || p.output == nullptr || p.output->ne[0] != p.weight->n ||
            p.output->ne[1] != t || !generic::supports(*p.weight)) {
            return false;
        }
        weights.slices.push_back({*p.weight, 0, p.weight->n, p.policy});
        regions[i] = {p.output, 0, p.weight->n};
    }
    const auto capacity =
        std::max<std::size_t>(segmented_projection_workspace_capacity_bytes(weights, t, t), 256);
    for (const auto& p : projections) {
        if (!detail::side_by_side_admits(x, *p.weight, p.policy, capacity)) return false;
    }
    auto scope = work.scope();
    WorkspaceArena scratch(work.alloc_bytes(capacity));
    segmented_projection(x, weights, std::span(regions, projections.size()), scratch, stream);
    return true;
}

} // namespace ninferno::ops
