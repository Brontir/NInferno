#include "spec/analyzer_price.h"

#include "core/ascii.h"
#include "core/format_facts.h"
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

} // namespace

void register_analyzer_linear_price() {
    set_linear_price([](const CardRates& card, std::string_view format, std::int64_t n,
                        std::int64_t k, std::int32_t tokens) -> double {
        namespace ra        = ops::route_analyzer;
        const auto q        = qtype_of(format);
        constexpr auto most = std::int64_t(std::numeric_limits<std::int32_t>::max());
        if (!q || n < 1 || k < 1 || n > most || k > most || tokens < 1) { return 0.0; }
        const auto board = ra::card_of(card.compute_capability, card.sms, card.clock_hz * 1e-6,
                                       card.dram_bytes_per_s * 1e-9);
        if (!board) { return 0.0; }
        try {
            const auto ranked =
                ra::rank(*board, ra::Call{*q, ops::detail::generic::Epilogue::Store,
                                          std::int32_t(n), std::int32_t(k), tokens});
            // The dispatcher asks the r8 (A8 GEMV) routes at one token only (route_authorities:
            // tuned_r8 at tokens == 1): a verify of two rows or more runs the A16 routes and the
            // MMQ kernels, so its price is theirs (#1546: the plain step's r8 against the
            // verify's rmma is the round's step, x1.12-1.24 on five chips).
            for (const auto& r : ranked) {
                if (tokens >= 2 && r.route.starts_with("r8.")) { continue; }
                return r.ns;
            }
            return 0.0;
        } catch (const std::exception&) { return 0.0; }
    });
}

} // namespace ninferno::spec
