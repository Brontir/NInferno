#include "spec/analyzer_price.h"

#include "core/ascii.h"
#include "core/device_class.h"
#include "core/format_facts.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/route_analyzer.h"
#include "spec/round_cost.h"

#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace ninferno::spec {
namespace {

// A facts' linear format as the format facts name it: a GGUF type ("gguf:q4_k") is ggml's, a
// 16- or 32-bit float one BF16 (the selector reads them alike), any other by its own name.
std::optional<QType> qtype_of(std::string_view format) {
    std::string name = ascii_lower(format);
    if (name.starts_with("gguf:")) {
        name = name.substr(5);
        name = name == "f32" || name == "f16" || name == "bf16" ? "bf16" : "ggml_" + name;
    } else if (name == "f32" || name == "fp32" || name == "f16") {
        name = "bf16";
    }
    return find_format(name);
}

// The ring tile's route where the dispatch gives it an int8 verify ahead of any ranking: its own
// rule (ring_verify_schedule), asked of the card's board.
std::optional<std::string> ring_route(const CardRates& card,
                                      const ops::detail::generic::Problem& problem,
                                      std::int32_t tokens) {
    namespace generic = ops::detail::generic;
    const ScopedDeviceClass board(
        synthetic_device_class(0, card.compute_capability / 10, card.compute_capability % 10,
                               card.sms, static_cast<std::size_t>(card.l2_bytes), 0));
    const auto schedule = generic::ring_verify_schedule(problem, tokens);
    if (!schedule) { return std::nullopt; }
    return generic::route_name(
        generic::Route{generic::Family::RingMma, static_cast<std::uint8_t>(*schedule)});
}

} // namespace

void register_analyzer_linear_price(bool ring) {
    set_linear_price([ring](const CardRates& card, std::string_view format, std::int64_t n,
                            std::int64_t k, std::int32_t tokens) -> double {
        namespace ra        = ops::route_analyzer;
        const auto q        = qtype_of(format);
        constexpr auto most = std::int64_t(std::numeric_limits<std::int32_t>::max());
        if (!q || n < 1 || k < 1 || n > most || k > most || tokens < 1) { return 0.0; }
        const auto board = ra::card_of(card.compute_capability, card.sms, card.clock_hz * 1e-6,
                                       card.dram_bytes_per_s * 1e-9);
        if (!board) { return 0.0; }
        const ra::Call call{*q, ops::detail::generic::Epilogue::Store, std::int32_t(n),
                            std::int32_t(k), tokens};
        try {
            const ops::detail::generic::Problem problem{*q, ops::LinearPolicy::AllowA8, call.n,
                                                        call.k, call.epilogue};
            if (const auto tile = ring ? ring_route(card, problem, tokens) : std::nullopt) {
                if (const auto ns = ra::price_ns(*board, call, *tile)) { return *ns; }
            }
            const auto ranked = ra::rank(*board, call);
            return ranked.empty() ? 0.0 : ranked.front().ns;
        } catch (const std::exception&) { return 0.0; }
    });
}

} // namespace ninferno::spec
