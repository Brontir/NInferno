// The generic path's workspace (refactor B1): the planes a quantized activation takes from the
// caller's arena (activation_planes, the one description run_route allocates by), a route's bytes
// (route_workspace_bytes), the register MMA's group-sums plane (rmma_group_sums_bytes, #619), and
// the capacity a caller reserves for a token interval
// (workspace_capacity_bytes, volta_prefill_workspace_bytes). Declared in generic_gemm.h and
// generic_select_internal.h.
#include "core/format_facts.h"
#include "core/layout.h"
#include "core/per_device.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/common/route_probe.h"
#include "ops/generic/format_traits.h"
#include "ops/generic/generic_fp8_block.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ggml_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/generic_wide.h"
#include "ops/generic/ggml_mmq/ggml_mmq.h"
#include "ops/linear/nvfp4/nvfp4_layout.h"
#include "ops/route_pins.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninferno::ops::detail::generic {

// The quantized activation's planes a route reads from the caller's workspace, in bytes and in
// the order run_route allocates them (each 256-aligned): the codes, the scales and the sums (W4A4
// has no sums plane: 0). One description for both, so the workspace a query sizes is the one the
// launch takes. I8 pads tokens (i8_padded_tokens) and groups K by 64; W4A8 reads rows of whole
// tiles (w4a8_ld), R8's verify rows of K, both in blocks of 32; W4A4 two codes a byte and one
// scale per 16 values.
ActivationPlanes activation_planes(Route route, std::int32_t k, std::int32_t tokens) {
    switch (route.family) {
    case Family::I8Mma: {
        const auto t      = static_cast<std::size_t>(i8_padded_tokens(tokens));
        const auto groups = static_cast<std::size_t>(k / 64);
        return {t * static_cast<std::size_t>(k), t * groups * sizeof(float),
                t * groups * sizeof(int)};
    }
    case Family::W4a8Mma:
    case Family::R8Mma: {
        const std::int32_t ld = route.family == Family::W4a8Mma ? w4a8_ld(k) : k;
        const auto t          = static_cast<std::size_t>(tokens);
        const auto blocks     = static_cast<std::size_t>(ld / 32);
        return {t * static_cast<std::size_t>(ld), t * blocks * sizeof(float),
                t * blocks * sizeof(float)};
    }
    case Family::W4a4Mma: {
        const auto t = static_cast<std::size_t>(tokens);
        return {t * static_cast<std::size_t>(k / 2), nvfp4_a4_scale_bytes(tokens, k), 0};
    }
    case Family::Fp8BlockMma: { // an E4M3 code a value, at most an FP32 scale a 128
        const auto t = static_cast<std::size_t>(
            fp8_block_terms(route.schedule) == 2 ? fp8_pair_rows(tokens) : tokens);
        return {t * static_cast<std::size_t>(k),
                t * static_cast<std::size_t>(k / kFp8BlockK) * sizeof(float), 0};
    }
    default:
        return {};
    }
}

std::size_t route_workspace_bytes(Route route, std::int32_t k, std::int32_t tokens) {
    if (route.family == Family::GgmlVec) return vec_workspace_bytes(k, tokens);
    // R8 at verify widths reads the W4A8 planes (run_route's r8_pre: every r8_verify_compiled
    // format, whichever device routes to it).
    const bool r8_verify =
        route.family == Family::R8Mma && tokens >= 2 && tokens <= kR8VerifyTokens;
    if (route.family != Family::I8Mma && route.family != Family::W4a8Mma &&
        route.family != Family::W4a4Mma && route.family != Family::Fp8BlockMma && !r8_verify) {
        return 0;
    }
    const ActivationPlanes planes = activation_planes(route, k, tokens);
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(planes.codes, 256);
    (void)layout.alloc_bytes(planes.scales, 256);
    if (planes.sums > 0) (void)layout.alloc_bytes(planes.sums, 256);
    return layout.peak_bytes(1);
}

std::size_t executed_workspace_bytes(Route route, bool r8_prequantized, QType qtype, std::int32_t k,
                                     std::int32_t rows, Epilogue epilogue, std::int32_t tokens) {
    switch (route.family) {
    case Family::GgmlMmq:
        return mmq_workspace_bytes(k, epilogue == Epilogue::SwiGlu ? 2 * rows : rows,
                                   std::min(tokens, kMmqPrefillSlice));
    case Family::GgmlVec:
        return vec_workspace_bytes(k, std::min(tokens, ggml_mmq::kVecMaxColumns));
    case Family::RingMma:
        return ring_workspace_bytes(route.schedule, *format_facts(qtype).codec, k, rows, epilogue,
                                    tokens);
    case Family::WideMma:
        return fp4_pairs_take(*format_facts(qtype).codec, epilogue, rows)
                   ? fp4_pair_workspace_bytes(k, tokens)
                   : wide_workspace_bytes(k, rows, epilogue, tokens);
    case Family::R8Mma:
        return r8_prequantized ? route_workspace_bytes(route, k, tokens) : 0;
    default:
        return route_workspace_bytes(route, k, tokens);
    }
}

int rmma_group_sums_values(WeightCodec codec) noexcept {
    switch (codec) {
    case WeightCodec::GgmlQ4K:
    case WeightCodec::GgmlQ5K:
    case WeightCodec::GgmlQ41:
    case WeightCodec::GgmlQ51:
        return 32;
    case WeightCodec::GgmlQ2K:
        return 16;
    default:
        return 0;
    }
}

std::int32_t rmma_group_sums_ld(std::int32_t k, int values) noexcept {
    if (values <= 0) return 0;
    // Whole 128-value K steps (every min-term decoder's: 4 x kRun 32), 128 / values groups each.
    return (k + 127) / 128 * (128 / values);
}

std::size_t rmma_group_sums_bytes(WeightCodec codec, std::int32_t k, std::int32_t tokens) {
    const int values = rmma_group_sums_values(codec);
    if (values == 0 || tokens <= 0) return 0;
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(static_cast<std::size_t>(tokens) *
                                 static_cast<std::size_t>(rmma_group_sums_ld(k, values)) *
                                 sizeof(float),
                             256);
    return layout.peak_bytes(1);
}

namespace {
// Whether the HMMA kernel reads a weight: its format, whole K runs.
bool volta_hmma_reads(QType qtype, std::int32_t k) {
    if (current_features().mma_tensor) return false;
    Weight w{};
    w.qtype = qtype;
    try {
        const WeightCodec codec = codec_of(w);
        return volta_hmma_codec(codec) && (k % volta_hmma_k_multiple(codec)) == 0;
    } catch (const std::exception&) { return false; }
}

// Every width of an interval up to max_tokens runs the HMMA kernel, which reads the quantized
// weight itself (no FP16 copy): one it reads, at the speed profile's widths (volta_hmma_max_tokens;
// inside a prefill every call takes the tiled route, prefill_route_tokens).
bool volta_hmma_interval(QType qtype, std::int32_t k, std::int32_t max_tokens) {
    return prefill_route_tokens(max_tokens) <= volta_hmma_max_tokens() &&
           volta_hmma_reads(qtype, k);
}
} // namespace

std::size_t volta_prefill_workspace_bytes(QType qtype, std::int32_t rows, std::int32_t k,
                                          std::int32_t max_tokens, bool swiglu) {
    if (prefill_route_tokens(max_tokens) < kPrefillBandMinTokens ||
        volta_hmma_interval(qtype, k, max_tokens) ||
        !volta_cutlass_runs(volta_cutlass_only_qtype(qtype), max_tokens) ||
        !volta_cutlass_qtype(qtype))
        return 0;
    return volta_cutlass_workspace_bytes(rows, k, max_tokens, swiglu);
}

namespace {
std::size_t route_planes_capacity_bytes(const Problem& problem, const Weight* weight,
                                        std::int32_t min_tokens, std::int32_t max_tokens);
} // namespace

// The route planes, and a prefill call of an FP8 weight on the E4M3 MMA (fp8_block_a8_admits): its
// activation codes and scales (Fp8BlockMma's planes), sized wherever its rule can act. Under
// --prefill-route a16 the pinned walk never reaches that rule: no planes are reserved for it.
std::size_t laid_out_capacity_bytes(const Problem& problem, const Weight* weight,
                                    std::int32_t min_tokens, std::int32_t max_tokens) {
    const std::size_t planes = route_planes_capacity_bytes(problem, weight, min_tokens, max_tokens);
    if (ops::route_pins().prefill == PrefillRoute::A16 || !fp8_block_a8_admits(problem, max_tokens))
        return planes;
    const Route tile{Family::Fp8BlockMma,
                     static_cast<std::uint8_t>(heuristic_fp8_block(problem, max_tokens))};
    return std::max(planes, route_workspace_bytes(tile, problem.k, max_tokens));
}

namespace {

// The capacities of one board's token intervals. A plan asks for the same few shapes at every
// layer, kind of round and rung, and an answer goes through all widths of the interval and asks the
// CUDA runtime at each which board it is for.
struct CapacityMemo {
    // What an answer is read from beside the board and the weight: the problem, the interval, the
    // calling thread's route profile and probe, and the process's pins and policy.
    using Ask = std::array<std::int32_t, 18>;

    std::mutex mutex;
    std::map<Ask, std::vector<std::pair<Weight, std::size_t>>> answers;
};

CapacityMemo::Ask capacity_ask(const Problem& p, bool bound, std::int32_t min_tokens,
                               std::int32_t max_tokens) {
    const RoutePins pins = route_pins();
    return {static_cast<std::int32_t>(p.qtype),
            static_cast<std::int32_t>(p.policy),
            static_cast<std::int32_t>(p.epilogue),
            p.n,
            p.k,
            min_tokens,
            max_tokens,
            bound,
            prefill_routes_active(),
            invariant_routes_active(),
            round_lanes(),
            static_cast<std::int32_t>(pins.prefill),
            static_cast<std::int32_t>(pins.decode),
            static_cast<std::int32_t>(pins.moe),
            static_cast<std::int32_t>(route_policy()),
            route_probe_state.tokens_as,
            route_probe_state.quantized_act,
            group_sums_plane_enabled()};
}

// What an admission reads of a weight: its format, shape and layout, of its planes which there are
// and where they start on 256 bytes, and whether it has a divisor for four-bit activations and a
// bound of its values (Weight::peak).
bool same_weight(const Weight& a, const Weight& b) {
    const auto place = [](const void* p) {
        const auto at = reinterpret_cast<std::uintptr_t>(p);
        return at == 0 ? 0 : 256 + at % 256;
    };
    const auto divides = [](const Weight& w) {
        return std::isfinite(w.input_scale_divisor) && w.input_scale_divisor > 0;
    };
    return a.qtype == b.qtype && a.layout == b.layout && a.n == b.n && a.k == b.k &&
           a.group == b.group && a.group_size == b.group_size && a.ndim == b.ndim &&
           std::ranges::equal(a.shape, b.shape) &&
           std::ranges::equal(a.padded_shape, b.padded_shape) && a.scale_dtype == b.scale_dtype &&
           std::ranges::equal(a.scale_ne, b.scale_ne) &&
           std::ranges::equal(a.scale_nb, b.scale_nb) && place(a.qdata) == place(b.qdata) &&
           place(a.qhigh) == place(b.qhigh) && place(a.scales) == place(b.scales) &&
           place(a.k_order) == place(b.k_order) && divides(a) == divides(b) &&
           (a.peak == nullptr) == (b.peak == nullptr);
}

} // namespace

std::size_t workspace_capacity_bytes(const Problem& problem, const Weight* weight,
                                     std::int32_t min_tokens, std::int32_t max_tokens) {
    const auto anew = [&] {
        return laid_out_capacity_bytes(problem, weight, min_tokens, max_tokens);
    };
    if (min_tokens == max_tokens) return anew(); // a call's own width: no interval to go through
    static PerDevice<std::shared_ptr<CapacityMemo>> memos;
    std::shared_ptr<CapacityMemo> memo;
    try {
        memo = memos.get([](int) { return std::make_shared<CapacityMemo>(); });
    } catch (const std::exception&) { return anew(); } // no board to keep it for
    const auto ask  = capacity_ask(problem, weight != nullptr, min_tokens, max_tokens);
    const Weight of = weight != nullptr ? *weight : Weight{};
    const auto kept = [&]() -> const std::size_t* {
        const auto same = memo->answers.find(ask);
        if (same == memo->answers.end()) return nullptr;
        const auto it = std::ranges::find_if(
            same->second, [&](const auto& a) { return same_weight(a.first, of); });
        return it == same->second.end() ? nullptr : &it->second;
    };
    {
        const std::lock_guard<std::mutex> lock(memo->mutex);
        if (const std::size_t* bytes = kept()) return *bytes;
    }
    const std::size_t bytes = anew();
    const std::lock_guard<std::mutex> lock(memo->mutex);
    if (kept() == nullptr) memo->answers[ask].emplace_back(of, bytes);
    return bytes;
}

namespace {
std::size_t route_planes_capacity_bytes(const Problem& problem, const Weight* weight,
                                        std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("generic linear workspace: invalid token interval");
    }
    // A u4 weight stored in another column order gathers its input into [K, T] first, ahead of
    // any int8 planes (run allocates both). The callers that size a workspace by format alone
    // reserve it for every u4 weight. Before, the gather was all a u4 weight reserved, short of
    // the W4A8 / R8 planes its routes allocate after it.
    std::size_t gather = 0;
    if (u4_zp_group(problem.qtype) && (weight == nullptr || weight->k_order != nullptr)) {
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc_bytes(
            static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(problem.k) * 2, 256);
        gather = layout.peak_bytes(1);
    }
    const auto with_gather = [gather](std::size_t planes) {
        if (gather == 0) return planes;
        if (planes == 0) return gather;
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc_bytes(gather, 256);
        (void)layout.alloc_bytes(planes, 256);
        return layout.peak_bytes(1);
    };
    // The W4A4 plane grows with T; any W4A4 route in the interval is bounded by the largest T.
    // A build without the W4A4 kernels (sm_89, sm_86) runs those calls on W4A8 (below).
    const std::int8_t forced = route_probe_state.quantized_act;
    const bool band          = prefill_route_tokens(max_tokens) >= kPrefillBandMinTokens;
    const bool a4            = problem.qtype == QType::NVFP4 && w4a4_schedule_count() > 0 &&
                    allows_a4(problem.policy) &&
                    (weight == nullptr || allows_w4a4(*weight, problem.policy)) && forced != 0 &&
                    (band || forced == 1);
    if (a4) {
        // And the ring tile's, which a round and the invariant profile take under that policy too.
        std::size_t planes =
            route_workspace_bytes(Route{Family::W4a4Mma, 0}, problem.k, max_tokens);
        const std::size_t ring = ring_capacity_bytes(problem, weight, min_tokens, max_tokens);
        if (ring > 0) planes = std::max(planes, ring + kGgmlArenaSlack);
        return with_gather(planes);
    }
    // The W4A8 planes likewise (int8 codes, FP32 scales and sums). Without tensor mma.sync a call
    // of 17 tokens or more whose format has a tiled codec takes the tiled route whatever the policy
    // allows (volta_tiled_route) and reads no planes: an exact query of such a width reserved them.
    const bool volta_tiled = !current_features().mma_tensor && volta_tiled_qtype(problem.qtype);
    const bool a8          = w4a8_supports(problem.qtype) && allows_a8(problem.policy) &&
                    w4a8_k_admits(problem.qtype, problem.k) &&
                    (weight == nullptr || allows_w4a8(*weight, problem.policy)) && forced != 0 &&
                    ((band && !volta_tiled) || forced == 1);
    // R8 at verify widths reads the same planes (the activation quantized once per call). Every
    // format with the pre-quantized form: the dense tuner may give it R8 at verify widths.
    const bool r8_verify = r8_verify_compiled(problem.qtype) && allows_a8(problem.policy) &&
                           (problem.k % r8_k_values(problem.qtype)) == 0 &&
                           (weight == nullptr || allows_r8(*weight, problem.policy)) &&
                           forced != 0 && max_tokens >= 2 && min_tokens <= kR8VerifyTokens;
    // ggml's matrix kernel: its activation, the FP32 plane (SwiGlu: gate and up rows) and the
    // stream-k fixup, at the widest call of its band in the interval.
    std::size_t mmq = 0;
    if (weight == nullptr || mmq_admits(*weight, problem.policy)) {
        // A prefill runs any width of 17 tokens or more in slices of at most kMmqPrefillSlice: an
        // interval wholly above the slice (513..1024) still needs one slice's planes.
        const bool prefill    = ggml_mmq_format(problem.qtype);
        const std::int32_t hi = prefill ? max_tokens : std::min(max_tokens, kMmqMaxTokens);
        const std::int32_t t  = std::min(max_tokens, prefill ? kMmqPrefillSlice : kMmqMaxTokens);
        if (ggml_mmq_format(problem.qtype) && allows_a8(problem.policy) && forced != 0 &&
            prefill_route_tokens(hi) >= std::max(min_tokens, kMmqMinTokens) &&
            (problem.n % ggml_mmq::kRowMultiple) == 0 && (problem.k % ggml_mmq::kKMultiple) == 0 &&
            ggml_mmq::device_supported()) {
            const std::int32_t plane_rows =
                problem.epilogue == Epilogue::SwiGlu ? 2 * problem.n : problem.n;
            mmq = mmq_workspace_bytes(problem.k, plane_rows, t) + kGgmlArenaSlack;
        }
    }
    // ggml's vector kernel: its activation at the widest call of 1..8 tokens in the interval (a
    // part of eight of a wider call where it takes one, vec_max_tokens).
    if (ggml_vec_format(problem.qtype) && allows_a8(problem.policy) && forced != 0 &&
        (problem.k % 32) == 0 && min_tokens <= vec_max_tokens() &&
        (weight == nullptr || vec_admits(*weight, problem.policy))) {
        mmq = std::max(
            mmq, vec_workspace_bytes(problem.k,
                                     std::min<std::int32_t>(max_tokens, ggml_mmq::kVecMaxColumns)) +
                     kGgmlArenaSlack);
    }
    // The int8 ring tile at its verify widths.
    if (const std::size_t ring =
            forced != 0 ? ring_capacity_bytes(problem, weight, min_tokens, max_tokens) : 0;
        ring > 0) {
        mmq = std::max(mmq, ring + kGgmlArenaSlack);
    }
    // The wide tile of the prefill profile; a route probe answers before it.
    if (forced < 0) {
        mmq = std::max(mmq, wide_capacity_bytes(problem, weight, min_tokens, max_tokens));
    }
    // Volta's tiled route decodes into FP16 rows for CUTLASS (volta_cutlass_runs).
    const bool only = weight != nullptr ? volta_cutlass_only(codec_of(*weight))
                                        : volta_cutlass_only_qtype(problem.qtype);
    const std::size_t volta =
        volta_cutlass_runs(only, max_tokens) &&
                !volta_hmma_interval(problem.qtype, problem.k, max_tokens) &&
                (weight == nullptr || tiled_takes(codec_of(*weight)) || only)
            ? volta_cutlass_workspace_bytes(problem.n, problem.k, max_tokens,
                                            problem.epilogue == Epilogue::SwiGlu)
            : 0;
    mmq = std::max(mmq, volta);
    // Volta's HMMA kernel takes the activation of a call of its widths staged as f16 fragments.
    if (volta_hmma_reads(problem.qtype, problem.k)) {
        mmq = std::max(mmq, volta_hmma_room_bytes(problem.k, max_tokens));
    }
    // The register MMA's group-sums plane of a min-term format (rmma_group_sums): at any width of
    // the interval, since a prefill profile's last chunk takes it below kPrefillBandMinTokens too.
    // Tensor-core MMA only (Volta's build adds its sums), and only where the plane is on (off by
    // default, group_sums_plane_enabled): no call reads it otherwise.
    if (const auto codec = format_facts(problem.qtype).codec;
        codec && group_sums_plane_enabled() && current_features().mma_tensor) {
        mmq = std::max(mmq, rmma_group_sums_bytes(*codec, problem.k, max_tokens));
    }
    if (!a8 && !r8_verify) return with_gather(mmq);
    const std::size_t i8 =
        format_traits(problem.qtype).qx_g64
            ? route_workspace_bytes(Route{Family::I8Mma, 0}, problem.k, max_tokens)
            : 0;
    return with_gather(std::max(
        {mmq, i8, route_workspace_bytes(Route{Family::W4a8Mma, 0}, problem.k, max_tokens)}));
}
} // namespace

} // namespace ninferno::ops::detail::generic
