// Host side of the wide tile (generic_wide.h): its admission, its launch's grid and its workspace.
// A host object of the selector's closure (host_sources.cmake).

#include "ops/generic/generic_wide.h"

#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/layout.h"
#include "ops/common/native_nvfp4.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_fp8_block.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>

namespace ninferno::ops::detail::generic {
namespace {

static_assert(kWideMmaFacts.stage_k == kWideStageK && kWideMmaFacts.tile_rows == kWideRows &&
              kWideMmaFacts.column_step == kWideColumnStep);

bool wide_on_device() {
    try {
        return has_features(device_class().features, route_requires(Route{Family::WideMma, 0}));
    } catch (const std::exception&) { return false; }
}

bool on_16_bytes(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

// The tile counts a plane's bytes in 32 bits (plane_load); no plane has more than Q8_0's, one a
// value.
bool wide_extent(QType qtype, std::int64_t n, std::int32_t k) {
    return wide_takes_k(qtype, k) && n * k <= std::numeric_limits<std::uint32_t>::max();
}

// A BF16 or FP8 matrix of fewer rows keeps the register MMA and the staged tile in a prompt: a CTA
// of the wide tile, 256 rows, is part empty or one of few (decisions 448, 449).
constexpr std::int32_t kWidePlainRows = 1024;

// Whether a prompt's call of the problem is the tile's, for a weight it admits. By the shape alone,
// so that a token's bytes do not depend on the call's width.
bool prompt_takes(const Problem& p) {
    const bool blocks = p.qtype == QType::FP8_E4M3FN_B128_F32;
    // On an RTX 50 the E4M3 tile is the faster one, where K is whole blocks of it: with an
    // activation of one row beside W4A4 or of two (fp8_row_terms), and with block multipliers where
    // the policy has 8-bit activations.
    if (p.k % kFp8BlockK == 0) {
        if (fp8_row_scaled(p.qtype) && fp8_row_terms(p.policy) != 0) return false;
        if (blocks && current_features().mma_mxf4nvf4 && allows_a8(p.policy)) return false;
    }
    const bool plain = p.qtype == QType::BF16 || fp8_row_scaled(p.qtype) || blocks;
    return !plain || (p.epilogue == Epilogue::SwiGlu ? 2 * p.n : p.n) >= kWidePlainRows;
}

std::size_t pass_bytes(std::int32_t k, std::int32_t rows, Epilogue epilogue, std::int32_t tokens) {
    const WidePlanes p = wide_planes(wide_launch_grid(k, rows, epilogue, tokens));
    WorkspaceLayoutBuilder layout;
    for (const std::size_t bytes : {p.values, p.scales, p.sums, p.flags}) {
        (void)layout.alloc_bytes(bytes, 256);
    }
    return layout.peak_bytes(1);
}

} // namespace

bool wide_compiled(WeightCodec codec) noexcept {
    switch (codec) {
#define NINFERNO_WIDE_CASE(CODEC, TYPE) case WeightCodec::CODEC:
        NINFERNO_WIDE_CODECS(NINFERNO_WIDE_CASE)
#undef NINFERNO_WIDE_CASE
        return true;
    default:
        return false;
    }
}

bool wide_supports(QType qtype) {
    const auto codec = format_facts(qtype).codec;
    return codec.has_value() && wide_compiled(*codec);
}

bool wide_takes_k(QType qtype, std::int32_t k) {
    const auto codec = format_facts(qtype).codec;
    if (!codec || !wide_compiled(*codec) || k < kWideStageK) return false;
    return k % (wide_short_rows(*codec) ? kWideQuarterK : kWideStageK) == 0;
}

int wide_schedule_count() noexcept { return 1; }

ScheduleRefusal wide_refusal(int index, const Weight& w) {
    if (index < 0 || index >= wide_schedule_count()) return ScheduleRefusal::NotDeclared;
    if (!supports(w) || !wide_supports(w.qtype)) return ScheduleRefusal::Format;
    if (w.qtype == QType::BF16 && w.peak == nullptr) return ScheduleRefusal::Format;
    if (!wide_on_device()) return ScheduleRefusal::Instruction;
    if (!on_16_bytes(w.qdata) || !on_16_bytes(w.qhigh) || !on_16_bytes(w.scales)) {
        return ScheduleRefusal::Alignment;
    }
    return wide_extent(w.qtype, w.n, w.k) ? ScheduleRefusal::None : ScheduleRefusal::Extent;
}

WideGrid wide_launch_grid(std::int32_t k, std::int32_t rows, Epilogue epilogue,
                          std::int32_t tokens) {
    const DeviceClass& d = device_class();
    return wide_grid(epilogue == Epilogue::SwiGlu ? (rows + 7) / 8 * 16 : rows, wide_superblocks(k),
                     tokens,
                     wide_board(d.sms, static_cast<double>(class_l2_bytes(d)),
                                d.facts.dram_bytes_per_s(), d.facts.reference_clock_hz()));
}

bool fp4_pairs_take(WeightCodec codec, Epilogue epilogue, std::int32_t rows) {
    return codec == WeightCodec::Nvfp4 && kNativeNvfp4 && current_features().mma_mxf4nvf4 &&
           (epilogue == Epilogue::SwiGlu ? 2 : 1) * rows >= kFp4PairRows;
}

std::size_t fp4_pair_workspace_bytes(std::int32_t k, std::int32_t tokens) {
    const std::int32_t pass = std::min(tokens, kWidePassTokens);
    WorkspaceLayoutBuilder layout;
    (void)allocate_nvfp4_a4_workspace(layout, fp4_pair_rows(pass), k);
    (void)layout.alloc_bytes(static_cast<std::size_t>(pass) * sizeof(float), 256);
    return layout.peak_bytes(1);
}

std::size_t wide_workspace_bytes(std::int32_t k, std::int32_t rows, Epilogue epilogue,
                                 std::int32_t tokens) {
    const std::int32_t rest = tokens % kWidePassTokens;
    std::size_t most        = 0;
    if (tokens >= kWidePassTokens) most = pass_bytes(k, rows, epilogue, kWidePassTokens);
    return rest > 0 ? std::max(most, pass_bytes(k, rows, epilogue, rest)) : most;
}

std::size_t wide_capacity_bytes(const Problem& p, const Weight* weight, std::int32_t min_tokens,
                                std::int32_t max_tokens) {
    if (prefill_route_tokens(max_tokens) < kPrefillBandMinTokens || !prompt_takes(p)) { return 0; }
    const bool takes = weight != nullptr ? wide_refusal(0, *weight) == ScheduleRefusal::None
                                         : wide_supports(p.qtype) &&
                                               wide_extent(p.qtype, p.n, p.k) && wide_on_device();
    if (!takes) return 0;
    if (fp4_pairs_take(*format_facts(p.qtype).codec, p.epilogue, p.n)) {
        return fp4_pair_workspace_bytes(p.k, max_tokens);
    }
    if (min_tokens == max_tokens) { return wide_workspace_bytes(p.k, p.n, p.epilogue, max_tokens); }
    // By steps of the units' columns: what the CTAs leave one another need not grow with the call.
    // What a call of more than a pass leaves for its last one can be of any width.
    std::int32_t t   = max_tokens > kWidePassTokens ? 1 : min_tokens;
    std::size_t most = 0;
    for (;; t += kWideColumnStep) {
        const std::int32_t step = (t + kWideColumnStep - 1) / kWideColumnStep * kWideColumnStep;
        most                    = std::max(most, pass_bytes(p.k, p.n, p.epilogue, step));
        if (step >= std::min(max_tokens, kWidePassTokens)) return most;
    }
}

std::optional<Route> wide_prefill_route(const Problem& problem, const Weight& weight,
                                        std::int32_t tokens) {
    const Route wide{Family::WideMma, 0};
    // Where W4A4 runs, a policy of four bits is its.
    if (w4a4_schedule_count() > 0 && allows_w4a4(weight, problem.policy)) return std::nullopt;
    if (tokens < kPrefillBandMinTokens || !prompt_takes(problem) ||
        !route_admits(wide, weight, problem.policy)) {
        return std::nullopt;
    }
    return wide;
}

} // namespace ninferno::ops::detail::generic
