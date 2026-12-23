#include "ops/generic/route_query.h"
#include "ops/generic/shortlist.h"

#include "core/sha256.h"
#include "core/weight_view.h"
#include "ops/common/route_probe.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_select_internal.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>

namespace ninferno::ops::detail::generic {

namespace {

// The weight as the converter lays it out, its bytes never read: an aligned address stands in.
// Filled in place: its view and weight point into its parent.
struct DescribedWeight {
    WeightParent parent;
    WeightView view;
    Weight weight;

    DescribedWeight()                                  = default;
    DescribedWeight(const DescribedWeight&)            = delete;
    DescribedWeight& operator=(const DescribedWeight&) = delete;
};

// `planes`: a row view's plane offsets past 16 bytes (SeenProblem::planes, #724), laid on the
// described planes so the selector's alignment refusals answer as on the recorded call.
void describe_weight(DescribedWeight& out, QType qtype, Epilogue epilogue, std::int32_t n,
                     std::int32_t k, std::int32_t parent_rows,
                     std::optional<QuantLayout> layout = std::nullopt, PlaneOffsets planes = {}) {
    const std::uint64_t own = epilogue == Epilogue::SwiGlu ? 2ULL * static_cast<std::uint64_t>(n)
                                                           : static_cast<std::uint64_t>(n);
    const bool nvfp4        = qtype == QType::NVFP4;
    out.parent.data         = reinterpret_cast<const std::byte*>(std::uintptr_t{1} << 32);
    out.parent.weight_scale_divisor = nvfp4 ? 1.0F : 0.0F;
    // The stored matrix whole, as the engine passes a projection slice (ops/weight_input.cpp
    // projection_slice: native_weight of the complete parent, the call's rows in Problem::n).
    const std::uint64_t stored =
        std::max<std::uint64_t>(own, static_cast<std::uint64_t>(parent_rows));
    const std::uint64_t shape[2] = {stored, static_cast<std::uint64_t>(k)};
    out.parent.geometry =
        weight_geometry(qtype, layout.value_or(default_weight_layout(qtype)), shape);
    out.view.shape   = {stored, static_cast<std::uint64_t>(k)};
    out.view.parts   = {WeightRegion{&out.parent, 0, stored * static_cast<std::uint64_t>(k)}};
    out.weight       = native_weight(out.view, nvfp4 ? 1.0F : 0.0F);
    const auto shift = [](const void*& plane, std::uint8_t by) {
        if (plane != nullptr) plane = static_cast<const std::byte*>(plane) + by;
    };
    shift(out.weight.qdata, planes.qdata);
    shift(out.weight.qhigh, planes.qhigh);
    shift(out.weight.scales, planes.scales);
}

// workspace_free_route with the evidence of the walk that gave the route it hands on: the
// selection's own where the call keeps its route; for a call without workspace, the automatic
// A16 walk's (the FP8 block tile) or the A16 heuristic's (W4A4, W4A8, I8), the walks
// workspace_free_route makes.
RouteAnswer workspace_free_answer(const RouteAnswer& selected, const Problem& problem,
                                  const Weight& weight, std::int32_t tokens, bool prefill,
                                  bool workspace) {
    const Route kept =
        workspace_free_route(selected.route, problem, weight, tokens, prefill, workspace);
    if (kept == selected.route) return selected;
    // The route is workspace_free_route's own (the run path's); the evidence is that of the walk
    // it makes: the automatic A16 walk for the FP8 block tile, the A16 heuristic otherwise.
    const Problem a16{problem.qtype, LinearPolicy::A16Only, problem.n, problem.k, problem.epilogue};
    const RouteAnswer walk =
        selected.route.family == Family::Fp8BlockMma
            ? auto_answer(ask_below_profiles(tokens, prefill), a16, weight)
            : heuristic_answer(ask_below_profiles(tokens, prefill), a16, weight);
    return RouteAnswer{kept, walk.evidence};
}

// The engine's call as route_query describes it: `n` rows, K-wide contiguous x unless `ldx` says.
CallLayout engine_call(std::int32_t n, std::int32_t k, std::int32_t tokens, Epilogue epilogue,
                       std::optional<std::size_t> workspace_free, bool x_aligned16, int ldx,
                       int segments) {
    // An x the caller says is off 16 bytes may be off 8 too: the FP8 tile's rule takes the
    // conservative answer (review on #1276).
    return CallLayout{.x_aligned16    = x_aligned16,
                      .x_aligned8     = x_aligned16,
                      .ldx            = ldx != 0 ? ldx : k,
                      .tokens         = tokens,
                      .rows           = n,
                      .segments       = segments,
                      .epilogue       = epilogue,
                      .workspace_free = workspace_free};
}

} // namespace

std::string relative_probe_digest() {
    // A fixed anonymous board avoids looking up a particular card or inheriting
    // a caller's device, dimensions, clocks, pins or route policy.
    constexpr int cc = NINFERNO_BUILD_ARCH;
    const auto d =
        board_class(BoardClassSpec{.major        = cc / 10,
                                   .minor        = cc % 10,
                                   .sms          = 64,
                                   .global_bytes = 24ULL << 30,
                                   .driver = BoardDriverView{32U << 20, 2000000, 10000000, 256}});
    const ScopedDeviceClass device(d);
    const ops::ScopedInvariantRoutes invariant(false);
    const ops::ScopedPrefillRoutes prefill(false);
    const ops::ScopedRoundLanes lanes(1);
    const RouteProbe probe(0);
    std::string bytes;
    const auto sample = [&](QType q, LinearPolicy policy, Epilogue ep, int n, int k, int t) {
        DescribedWeight w;
        describe_weight(w, q, ep, n, k, 0);
        append_relative_probe(bytes, d, Problem{q, policy, n, k, ep}, w.weight, t);
    };
    constexpr auto a8  = LinearPolicy::AllowA8;
    constexpr auto a16 = LinearPolicy::A16Only;
    sample(QType::BF16, a16, Epilogue::Store, 4096, 4096, 1);
    sample(QType::Q8_G32_FP16, a8, Epilogue::Store, 8192, 256, 4);
    sample(QType::GGML_Q3_K, a8, Epilogue::AddResidual, 5120, 6144, 4);
    sample(QType::GGML_Q4_K, a16, Epilogue::Store, 248320, 5120, 4);
    sample(QType::GGML_Q4_K, a8, Epilogue::SwiGlu, 2048, 4096, 1);
    sample(QType::GGML_Q5_K, a8, Epilogue::Store, 4032, 3072, 8);
    sample(QType::GGML_Q6_K, a8, Epilogue::Store, 4096, 6144, 12);
    sample(QType::GGML_IQ4_XS, a8, Epilogue::SwiGlu, 4096, 2048, 24);
    return sha256_hex(bytes);
}

std::optional<RouteAnswer> route_answer_query(const DeviceClass& device, QType qtype,
                                              LinearPolicy policy, Epilogue epilogue,
                                              std::int32_t n, std::int32_t k, std::int32_t tokens,
                                              bool prefill, std::int32_t parent_rows,
                                              std::optional<QuantLayout> layout,
                                              PlaneOffsets planes) {
    if (n <= 0 || k <= 0 || tokens <= 0 || parent_rows < 0) return std::nullopt;
    const ScopedDeviceClass scoped(device);
    // The asked profile, not the caller's: the selection reads it too (the group-sums plane's
    // resources, rmma_group_sums), as resolved_route_query and describe_call do.
    const ops::ScopedPrefillRoutes profile(prefill);
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, parent_rows, layout, planes);
    if (!supports(described.weight)) return std::nullopt;
    const Problem problem{qtype, policy, n, k, epilogue};
    return select_answer(problem, described.weight, tokens, prefill);
}

std::optional<bool> answered_before_tuner_query(const DeviceClass& device, QType qtype,
                                                LinearPolicy policy, Epilogue epilogue,
                                                std::int32_t n, std::int32_t k, std::int32_t tokens,
                                                bool prefill) {
    if (n <= 0 || k <= 0 || tokens <= 0) return std::nullopt;
    const ScopedDeviceClass scoped(device);
    const ops::ScopedPrefillRoutes profile(prefill);
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, 0, std::nullopt);
    if (!supports(described.weight)) return std::nullopt;
    const Problem problem{qtype, policy, n, k, epilogue};
    return answered_before_tuner(problem, described.weight, tokens, prefill,
                                 heuristic_route(problem, described.weight, tokens, prefill));
}

std::optional<Route> route_query(const DeviceClass& device, QType qtype, LinearPolicy policy,
                                 Epilogue epilogue, std::int32_t n, std::int32_t k,
                                 std::int32_t tokens, bool prefill, std::int32_t parent_rows,
                                 std::optional<QuantLayout> layout, PlaneOffsets planes) {
    const auto answer = route_answer_query(device, qtype, policy, epilogue, n, k, tokens, prefill,
                                           parent_rows, layout, planes);
    if (!answer) return std::nullopt;
    return answer->route;
}

double described_bytes_per_weight(QType qtype, LinearPolicy policy, Epilogue epilogue,
                                  std::int32_t n, std::int32_t k, std::int32_t parent_rows,
                                  std::optional<QuantLayout> layout) {
    if (n <= 0 || k <= 0 || parent_rows < 0) {
        throw std::invalid_argument("described_bytes_per_weight: N and K must be positive");
    }
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, parent_rows, layout);
    return bytes_per_weight(described.weight, Problem{qtype, policy, n, k, epilogue});
}

std::optional<ResolvedRoute>
resolved_route_query(const DeviceClass& device, QType qtype, LinearPolicy policy, Epilogue epilogue,
                     std::int32_t n, std::int32_t k, std::int32_t tokens,
                     std::optional<std::size_t> workspace_free, bool prefill,
                     std::int32_t parent_rows, bool x_aligned16, int ldx, int segments) {
    if (n <= 0 || k <= 0 || tokens <= 0 || parent_rows < 0) return std::nullopt;
    const ScopedDeviceClass scoped(device);
    // The call's profile, which its resolution reads too (the group-sums plane: rmma_group_sums).
    const ops::ScopedPrefillRoutes profile(prefill);
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, parent_rows);
    if (!supports(described.weight)) return std::nullopt;
    const Problem problem{qtype, policy, n, k, epilogue};
    // As run() hands it on: a call without workspace takes A16 where its family needs some.
    const auto call =
        engine_call(n, k, tokens, epilogue, workspace_free, x_aligned16, ldx, segments);
    const Route asked = workspace_free_route(
        select_launch_answer(problem, described.weight, prefill, call).route, problem,
        described.weight, tokens, prefill, workspace_free.has_value());
    return resolve_route(asked, described.weight, call);
}

namespace {

// Ranking and offline training must agree on the caller's arena and the actual R8 variant.
template <class Candidate>
std::vector<Candidate> checked_candidates(
    const DeviceClass& device, const Problem& p, int tokens,
    std::optional<std::size_t> workspace_free, int lanes, bool prefill, int parent_rows,
    std::vector<Candidate> (*enumerate)(const Ask&, const Problem&, const Weight&), auto route_of) {
    if (p.n <= 0 || p.k <= 0 || tokens <= 0 || prefill ||
        (parent_rows != 0 && parent_rows < call_weight_rows(p)))
        return {};
    const ScopedDeviceClass scoped(device);
    const ops::ScopedRoundLanes round(lanes);
    const ops::ScopedPrefillRoutes profile(prefill);
    DescribedWeight described;
    describe_weight(described, p.qtype, p.epilogue, p.n, p.k, parent_rows);
    const auto& w   = described.weight;
    auto candidates = enumerate(resolve_ask(tokens, prefill), p, w);
    if (candidates.empty()) return candidates;
    const auto call     = engine_call(p.n, p.k, tokens, p.epilogue, workspace_free, true, 0, 1);
    const auto capacity = workspace_capacity_bytes(p, &w, tokens, tokens);
    std::erase_if(candidates, [&](const Candidate& candidate) {
        const auto r = route_of(candidate);
        if (!(workspace_free_route(r, p, w, tokens, prefill, workspace_free.has_value()) == r))
            return true;
        const auto run = resolve_route(r, w, call);
        if (run.reason != Demotion::None || !(run.executed == r)) return true;
        // A short arena can switch R8 from pre-quantized planes to CTA quantization
        // without changing its schedule name. Its score then describes another launch.
        if (run.r8_prequantized != r8_prequantized_takes(r, p.qtype, p.k, tokens, capacity))
            return true;
        return executed_workspace_bytes(r, run.r8_prequantized, p.qtype, p.k, p.n, p.epilogue,
                                        tokens) > workspace_free.value_or(0);
    });
    return candidates;
}

} // namespace

std::vector<RelativeCandidate> relative_candidates_query(const DeviceClass& device,
                                                         const Problem& p, int tokens,
                                                         std::optional<std::size_t> workspace_free,
                                                         int lanes, bool prefill, int parent_rows) {
    return checked_candidates(device, p, tokens, workspace_free, lanes, prefill, parent_rows,
                              relative_candidates,
                              [](const RelativeCandidate& c) { return c.route; });
}

RelativeAbstain relative_abstain_query(const DeviceClass& device, const Problem& p, int tokens,
                                       int lanes, bool prefill, int parent_rows) {
    if (p.n <= 0 || p.k <= 0 || tokens <= 0 ||
        (parent_rows != 0 && parent_rows < call_weight_rows(p)))
        return RelativeAbstain::Call;
    const ScopedDeviceClass scoped(device);
    const ops::ScopedRoundLanes round(lanes);
    const ops::ScopedPrefillRoutes profile(prefill);
    DescribedWeight described;
    describe_weight(described, p.qtype, p.epilogue, p.n, p.k, parent_rows);
    return relative_abstain(resolve_ask(tokens, prefill), p, described.weight);
}

DuelMenu duel_menu_query(const DeviceClass& device, const Problem& p, int tokens, int lanes,
                         bool prefill, int parent_rows) {
    if (p.n <= 0 || p.k <= 0 || tokens <= 0 ||
        (parent_rows != 0 && parent_rows < call_weight_rows(p)))
        return {};
    const ScopedDeviceClass scoped(device);
    const ops::ScopedRoundLanes round(lanes);
    const ops::ScopedPrefillRoutes profile(prefill);
    DescribedWeight described;
    describe_weight(described, p.qtype, p.epilogue, p.n, p.k, parent_rows);
    return duel_menu(resolve_ask(tokens, prefill), p, described.weight);
}

std::vector<Route> relative_fit_candidates_query(const DeviceClass& device, const Problem& p,
                                                 int tokens,
                                                 std::optional<std::size_t> workspace_free,
                                                 int lanes, bool prefill, int parent_rows) {
    return checked_candidates(device, p, tokens, workspace_free, lanes, prefill, parent_rows,
                              relative_fit_candidates, [](Route r) { return r; });
}

std::vector<Route> shortlist_candidates_query(const DeviceClass& device, const Problem& p,
                                              int tokens, std::optional<std::size_t> workspace_free,
                                              int lanes, bool prefill, int parent_rows) {
    constexpr int max_dim = 1 << 24;
    if (p.n < 1 || p.n > max_dim || p.k < 1 || p.k > max_dim || (tokens != 1 && tokens != 4) ||
        prefill || (parent_rows != 0 && parent_rows != call_weight_rows(p)))
        return {};
    const ScopedDeviceClass scoped(device);
    const ops::ScopedRoundLanes round(lanes);
    const ops::ScopedPrefillRoutes profile(prefill);
    DescribedWeight described;
    describe_weight(described, p.qtype, p.epilogue, p.n, p.k, parent_rows);
    auto ask   = resolve_ask(tokens, prefill);
    ask.policy = RoutePolicy::Shortlist;
    return shortlist_candidates(ask, p, described.weight, device, workspace_free);
}

namespace {

RouteDescription describe_resolved(const DescribedWeight& described, const Problem& problem,
                                   const ResolvedRoute& resolved_in, std::int32_t tokens,
                                   std::optional<std::size_t> workspace_free, bool with_kernel) {
    const Weight& w               = described.weight;
    const ResolvedRoute& resolved = resolved_in;
    // Volta's prefill band runs a tiled call as CUTLASS over a decoded FP16 copy of the weight
    // rows (run_route, launch_volta_cutlass) when the call has workspace that holds a chunk
    // (volta_cutlass_call_runs): the chunk that fits is the workspace it takes. A CUTLASS-only
    // format (no tile of its own) without that room was demoted by resolve_route already
    // (volta_tiled_refused, Demotion::VoltaCopy): described as the route it runs.
    std::optional<std::size_t> chunk_workspace;
    if (resolved.executed.family == Family::TiledMma) {
        try {
            const WeightCodec codec = codec_of(w);
            const bool swiglu       = problem.epilogue == Epilogue::SwiGlu;
            if (volta_cutlass_call_runs(codec, problem.n, problem.k, tokens, swiglu,
                                        workspace_free)) {
                chunk_workspace = volta_cutlass_chunk_bytes(problem.n, problem.k, tokens, swiglu,
                                                            *workspace_free);
            }
        } catch (const std::exception&) {
            // a format without a codec has no CUTLASS copy: the tiled figure stands
        }
    }
    const Route ran = resolved.executed;
    RouteDescription out;
    out.resolved        = resolved;
    out.workspace_bytes = executed_workspace_bytes(ran, resolved.r8_prequantized, problem.qtype,
                                                   problem.k, problem.n, problem.epilogue, tokens);
    if (chunk_workspace) out.workspace_bytes = *chunk_workspace;
    // The register MMA's group-sums plane, where the call reads it (#619).
    if (resolved.group_sums) {
        out.workspace_bytes = rmma_group_sums_bytes(codec_of(w), problem.k, tokens);
    }
    out.tile = route_tile(ran, problem.epilogue, tokens);
    // The traffic and the price take the call's share of the described parent themselves
    // (bytes_per_weight), as the selector does.
    out.traffic      = route_traffic(ran, w, problem, tokens);
    out.prepared     = prepared_rule(resolved, w);
    out.cost_seconds = route_cost_seconds(problem, w, ran, tokens);
    if (with_kernel) {
        try {
            out.kernel = route_resources(ran, w, problem.epilogue, tokens, problem.n,
                                         ran.family == Family::R8Mma
                                             ? std::optional<bool>(resolved.r8_prequantized)
                                             : std::nullopt,
                                         resolved.group_sums);
        } catch (const std::exception&) {} // no CUDA device to read the binary from
    }
    return out;
}

const char* representation_name(PreparedRepresentation r) noexcept {
    switch (r) {
    case PreparedRepresentation::GgmlQ8_1:
        return "ggml_q8_1";
    case PreparedRepresentation::W4a8Blocks:
        return "w4a8_blocks";
    case PreparedRepresentation::I8Blocks64:
        return "i8_blocks64";
    case PreparedRepresentation::GgmlQ8_1Mmq:
        return "ggml_q8_1_mmq";
    case PreparedRepresentation::Nvfp4:
        return "nvfp4";
    }
    return "unknown";
}

} // namespace

std::optional<RouteDescription> describe_route(const DeviceClass& device, Route asked, QType qtype,
                                               LinearPolicy policy, Epilogue epilogue,
                                               std::int32_t n, std::int32_t k, std::int32_t tokens,
                                               std::optional<std::size_t> workspace_free,
                                               std::int32_t parent_rows, bool with_kernel) {
    if (n <= 0 || k <= 0 || tokens <= 0 || parent_rows < 0) return std::nullopt;
    const ScopedDeviceClass scoped(device);
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, parent_rows);
    if (!supports(described.weight) || !route_admits(asked, described.weight, policy)) {
        return std::nullopt;
    }
    const Problem problem{qtype, policy, n, k, epilogue};
    const ResolvedRoute resolved = resolve_route(
        asked, described.weight, engine_call(n, k, tokens, epilogue, workspace_free, true, 0, 1));
    return describe_resolved(described, problem, resolved, tokens, workspace_free, with_kernel);
}

std::optional<RouteDescription> describe_call(const DeviceClass& device, QType qtype,
                                              LinearPolicy policy, Epilogue epilogue,
                                              std::int32_t n, std::int32_t k, std::int32_t tokens,
                                              std::optional<std::size_t> workspace_free,
                                              bool prefill, std::int32_t parent_rows,
                                              bool with_kernel) {
    if (n <= 0 || k <= 0 || tokens <= 0 || parent_rows < 0) return std::nullopt;
    const ScopedDeviceClass scoped(device);
    // The call's profile, which its resolution and kernel read too (the group-sums plane).
    const ops::ScopedPrefillRoutes profile(prefill);
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, parent_rows);
    if (!supports(described.weight)) return std::nullopt;
    const Problem problem{qtype, policy, n, k, epilogue};
    const RouteAnswer answer = workspace_free_answer(
        select_launch_answer(problem, described.weight, tokens, prefill, workspace_free), problem,
        described.weight, tokens, prefill, workspace_free.has_value());
    const Route asked            = answer.route;
    const ResolvedRoute resolved = resolve_route(
        asked, described.weight, engine_call(n, k, tokens, epilogue, workspace_free, true, 0, 1));
    RouteDescription out =
        describe_resolved(described, problem, resolved, tokens, workspace_free, with_kernel);
    out.evidence = answer.evidence;
    return out;
}

std::string describe_text(const RouteDescription& d) {
    const auto whole = [](double v) { return std::to_string(static_cast<std::uint64_t>(v)); };
    std::string out =
        "asked=" + route_name(d.resolved.asked) + " runs=" + route_name(d.resolved.executed);
    if (d.resolved.reason != Demotion::None) {
        out += " demoted=" + std::string(demotion_name(d.resolved.reason));
    }
    if (d.resolved.r8_prequantized) out += " r8_prequantized";
    out += " workspace=" + std::to_string(d.workspace_bytes);
    if (d.tile) {
        out += " tile=" + std::to_string(d.tile->out_rows) + "x" + std::to_string(d.tile->tokens);
        if (d.tile->k_split > 1) out += " ksplit=" + std::to_string(d.tile->k_split);
    }
    if (d.traffic) {
        out += " weight_bytes=" + whole(d.traffic->weight_bytes) +
               " activation_bytes=" + whole(d.traffic->activation_bytes) +
               " output_bytes=" + whole(d.traffic->output_bytes);
    }
    if (d.prepared)
        out += std::string(" prepared=") + representation_name(d.prepared->representation);
    if (d.cost_seconds) {
        // Locale-independent: std::to_chars, three decimals.
        char digits[64];
        const auto end = std::to_chars(digits, digits + sizeof(digits), *d.cost_seconds * 1e6,
                                       std::chars_format::fixed, 3);
        out += " cost_us=" + std::string(digits, end.ptr);
    }
    if (d.kernel) {
        const KernelResources& k = *d.kernel;
        out += " regs=" + std::to_string(k.registers) + " local=" + std::to_string(k.local_bytes) +
               " smem=" + std::to_string(k.static_smem) + "+" + std::to_string(k.dynamic_smem) +
               " threads=" + std::to_string(k.threads) + " grid=" + std::to_string(k.grid_x) + "x" +
               std::to_string(k.grid_y) + "x" + std::to_string(k.grid_z);
    }
    if (d.evidence) out += " " + evidence_text(*d.evidence);
    return out;
}

std::vector<PricedRouteQuery> priced_routes_query(const DeviceClass& device, QType qtype,
                                                  LinearPolicy policy, Epilogue epilogue,
                                                  std::int32_t n, std::int32_t k,
                                                  std::int32_t tokens) {
    std::vector<PricedRouteQuery> out;
    if (n <= 0 || k <= 0 || tokens <= 0) return out;
    const ScopedDeviceClass scoped(device);
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, 0);
    if (!supports(described.weight)) return out;
    const Problem problem{qtype, policy, n, k, epilogue};
    price_routes(problem, described.weight, tokens,
                 [&](Route r, double seconds) { out.push_back({r, seconds}); });
    return out;
}

std::optional<KernelResources> rmma_resources_query(const DeviceClass& device, int schedule,
                                                    QType qtype, Epilogue epilogue, std::int32_t n,
                                                    std::int32_t k, std::int32_t tokens) {
    if (n <= 0 || k <= 0 || tokens <= 0) return std::nullopt;
    const ScopedDeviceClass scoped(device);
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, 0);
    if (!supports(described.weight)) return std::nullopt;
    try {
        return rmma_resources(schedule, described.weight, epilogue, tokens, n);
    } catch (const std::exception&) {
        return std::nullopt; // as price_routes' rmma_kept: no facts, priced by threads alone
    }
}

bool route_admitted_query(const DeviceClass& device, Route route, QType qtype, LinearPolicy policy,
                          Epilogue epilogue, std::int32_t n, std::int32_t k) {
    if (n <= 0 || k <= 0) return false;
    const ScopedDeviceClass scoped(device);
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, 0);
    return supports(described.weight) && route_admits(route, described.weight, policy);
}

std::uint64_t described_weight_bytes(QType qtype, Epilogue epilogue, std::int32_t n, std::int32_t k,
                                     std::int32_t parent_rows) {
    DescribedWeight described;
    describe_weight(described, qtype, epilogue, n, k, parent_rows);
    return described.weight.payload_bytes;
}

} // namespace ninferno::ops::detail::generic
