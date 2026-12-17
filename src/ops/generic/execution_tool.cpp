#include "ops/generic/route_analyzer_tool.h"

#include "ninferno/option_enums.h"
#include "ops/generic/execution_analysis.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninferno::tools {
namespace {
namespace ra = ops::route_analyzer;
namespace g  = ops::detail::generic;
using Json   = nlohmann::json;

void fields(const Json& row, std::initializer_list<std::string_view> names) {
    if (!row.is_object()) throw std::invalid_argument("expected an object");
    for (const auto& [key, value] : row.items()) {
        if (std::find(names.begin(), names.end(), key) == names.end()) {
            throw std::invalid_argument("unknown field: " + key);
        }
    }
}

std::uint64_t number(const Json& row, const char* key, std::uint64_t max,
                     std::optional<std::uint64_t> fallback = std::nullopt) {
    if (!row.contains(key) && fallback) return *fallback;
    const auto& value = row.at(key);
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() > max) {
        throw std::invalid_argument(std::string("invalid unsigned integer: ") + key);
    }
    return value.get<std::uint64_t>();
}

int integer(const Json& row, const char* key, int max, int fallback = -1) {
    if (!row.contains(key) && fallback >= 0) return fallback;
    return static_cast<int>(number(row, key, max));
}

DeviceClass device_of(const Json& row) {
    BoardClassSpec spec;
    spec.pci_device_id    = integer(row, "pci_id", 0xffff, 0);
    spec.pci_subsystem_id = static_cast<std::uint32_t>(number(row, "subsystem_id", UINT32_MAX, 0));
    spec.global_bytes     = number(row, "global_bytes", SIZE_MAX, 0);
    const auto* sku       = find_gpu_facts(spec.pci_device_id);
    const int cc          = integer(row, "cc", 999, sku ? sku->major * 10 + sku->minor : -1);
    spec.major            = cc / 10;
    spec.minor            = cc % 10;
    spec.sms              = integer(row, "sms", 65535, sku ? sku->sms : -1);
    if (cc < 10 || spec.sms == 0 ||
        (sku && (spec.major != sku->major || spec.minor != sku->minor))) {
        throw std::invalid_argument("invalid cc or sms for this board");
    }
    if (row.contains("driver")) {
        const auto& driver = row.at("driver");
        fields(driver, {"l2_bytes", "sm_clock_khz", "memory_clock_khz", "memory_bus_bits"});
        spec.driver = BoardDriverView{number(driver, "l2_bytes", SIZE_MAX, 0),
                                      integer(driver, "sm_clock_khz", 1000000000, 0),
                                      integer(driver, "memory_clock_khz", 1000000000, 0),
                                      integer(driver, "memory_bus_bits", 65536, 0)};
    }
    return board_class(spec);
}

Json optional_number(std::optional<double> x) { return x ? Json(*x) : Json(nullptr); }

Json analyze_work(const DeviceClass& d, const Json& stages) {
    if (!stages.is_array() || stages.empty())
        throw std::invalid_argument("expected serial launches");
    Json launches               = Json::array();
    std::optional<double> total = 0;
    for (const auto& stage : stages) {
        fields(stage,
               {"dram_bytes", "fp32_fma", "bf16_ops", "s8_ops", "ctas", "warp_instructions"});
        const ra::LaunchWork work{number(stage, "dram_bytes", UINT64_MAX, 0),
                                  number(stage, "fp32_fma", UINT64_MAX, 0),
                                  number(stage, "bf16_ops", UINT64_MAX, 0),
                                  number(stage, "s8_ops", UINT64_MAX, 0),
                                  number(stage, "ctas", UINT64_MAX, 0),
                                  number(stage, "warp_instructions", UINT64_MAX, 0)};
        if (!(work.dram_bytes || work.fp32_fma || work.bf16_ops || work.s8_ops ||
              work.warp_instructions))
            throw std::invalid_argument("a launch must declare nonzero work");
        const auto roof = ra::launch_roofline(d, work);
        launches.push_back(
            {{"dram_ns", optional_number(roof.dram_ns)},
             {"fp32_ns", optional_number(roof.fp32_ns)},
             {"bf16_ns", optional_number(roof.bf16_ns)},
             {"s8_ns", optional_number(roof.s8_ns)},
             {"issue_ns", optional_number(roof.issue_ns)},
             {"ideal_ns", optional_number(roof.ideal_ns)},
             {"limiting", roof.ideal_ns ? Json(roof.limiting_term) : Json(nullptr)}});
        if (total && roof.ideal_ns)
            *total += *roof.ideal_ns;
        else
            total.reset();
    }
    return {{"work", launches},
            {"ideal_ns", optional_number(total)},
            {"ns", nullptr},
            {"source", "roofline"},
            {"facts", to_string(d.facts.source)}};
}

ra::ExecutionQuery projection(const Json& row) {
    const auto fmt = row.at("format").get<std::string>();
    auto type      = ra::format_of_name(fmt);
    if (!type) type = find_format(fmt);
    if (!type) throw std::invalid_argument("unknown format");
    ra::ExecutionQuery q;
    auto& c = q.call;
    c.qtype = *type;
    // Keep the synthetic view, projection strides and activation indexing representable.
    constexpr int max_dim = 1 << 24;
    c.n                   = integer(row, "n", max_dim);
    c.k                   = integer(row, "k", max_dim);
    c.tokens              = integer(row, "tokens", max_dim);
    const auto ep         = row.value("epilogue", "store");
    if (ep == "swiglu")
        c.epilogue = g::Epilogue::SwiGlu;
    else if (ep == "add")
        c.epilogue = g::Epilogue::AddResidual;
    else if (ep != "store")
        throw std::invalid_argument("expected store, swiglu or add");
    const auto policy = row.value("policy", "a8");
    if (policy == "a16")
        q.policy = ops::LinearPolicy::A16Only;
    else if (policy == "a4")
        q.policy = ops::LinearPolicy::AllowA4;
    else if (policy != "a8")
        throw std::invalid_argument("expected a16, a8 or a4");
    q.lanes       = integer(row, "lanes", 8, 0);
    q.prefill     = row.value("prefill", false);
    q.parent_rows = integer(row, "parent_rows", 2 * max_dim, 0);
    if (row.contains("workspace_bytes")) {
        if (row.at("workspace_bytes").is_null())
            q.workspace_free.reset();
        else
            q.workspace_free = number(row, "workspace_bytes", SIZE_MAX);
    }
    return q;
}

Json product_terms(const DeviceClass& d, const ra::TileWork& p) {
    const auto roof =
        ra::launch_roofline(d, {.bf16_ops          = p.bf16_ops,
                                .s8_ops            = p.s8_ops,
                                .ctas              = p.ctas,
                                .warp_instructions = p.warp_instructions.value_or(0)});
    return {{"ctas", p.ctas},
            {"bf16_ops", p.bf16_ops},
            {"s8_ops", p.s8_ops},
            {"warp_instructions", p.warp_instructions ? Json(*p.warp_instructions) : Json(nullptr)},
            {"issue_ns", optional_number(roof.issue_ns)},
            {"bf16_ns", optional_number(roof.bf16_ns)},
            {"s8_ns", optional_number(roof.s8_ns)}};
}

ra::TileWork prototype(const ra::Call& call, const Json& spec) {
    fields(spec, {"rows", "tokens", "step_k", "pipe", "warp_instructions_per_step"});
    const auto pipe = spec.at("pipe").get<std::string>();
    if (pipe != "s8" && pipe != "bf16") throw std::invalid_argument("expected s8 or bf16");
    ra::ProductTile tile{static_cast<unsigned>(number(spec, "rows", UINT32_MAX)),
                         static_cast<unsigned>(number(spec, "tokens", UINT32_MAX)),
                         static_cast<unsigned>(number(spec, "step_k", UINT32_MAX)),
                         pipe == "s8" ? ra::ProductPipe::S8 : ra::ProductPipe::Bf16, std::nullopt};
    if (spec.contains("warp_instructions_per_step"))
        tile.warp_instructions_per_step = number(spec, "warp_instructions_per_step", UINT64_MAX);
    auto work = ra::tiled_product(call, tile);
    if (!work) throw std::invalid_argument("empty or overflowing prototype");
    return *work;
}

Json analyze(const Json& row, const ra::Settings& settings) {
    if (row.contains("work")) {
        fields(row, {"pci_id", "subsystem_id", "global_bytes", "cc", "sms", "driver", "work"});
        return analyze_work(device_of(row), row.at("work"));
    }
    fields(row, {"pci_id", "subsystem_id", "global_bytes", "cc", "sms", "driver", "format",
                 "epilogue", "n", "k", "tokens", "policy", "lanes", "prefill", "parent_rows",
                 "workspace_bytes", "prototype"});
    const auto d      = device_of(row);
    const auto query  = projection(row);
    const auto a      = ra::analyze_execution(d, query, settings);
    const auto& b     = a.device;
    const auto source = a.cost.source == ra::PriceSource::Analyzer   ? "analyzer"
                        : a.cost.source == ra::PriceSource::Selector ? "selector"
                                                                     : "unavailable";
    Json out{{"facts", to_string(b.source)},
             {"chip", d.chip},
             {"sms", d.sms},
             {"chip_from_pci", b.chip_from_pci},
             {"sm_rate_transfer_refuted", b.sm_rate_transfer_refuted},
             {"latency_transferred", b.card ? Json(b.latency_transferred) : Json(nullptr)},
             {"snapshot", b.card ? Json(b.card->arch) : Json(nullptr)},
             {"cold_weight_ns", optional_number(a.cold_weight_ns)},
             {"rank_first", a.rank_first ? Json(a.rank_first->route) : Json(nullptr)},
             {"rank_ns", a.rank_first ? Json(a.rank_first->ns) : Json(nullptr)},
             {"executed", nullptr},
             {"ns", optional_number(a.cost.ns)},
             {"source", source},
             {"launch", settings.launch == ra::LaunchMode::Graph ? "graph" : "stream"}};
    if (!a.reason.empty()) out["reason"] = a.reason;
    if (a.cost.mmq_columns) out["mmq_columns"] = a.cost.mmq_columns;
    if (a.product) out["product"] = product_terms(d, *a.product);
    if (row.contains("prototype"))
        out["prototype"] = product_terms(d, prototype(query.call, row.at("prototype")));
    if (a.execution) {
        const auto& e             = *a.execution;
        out["asked"]              = g::route_name(e.resolved.asked);
        out["executed"]           = g::route_name(e.resolved.executed);
        out["demotion"]           = g::demotion_name(e.resolved.reason);
        out["r8_prequantized"]    = e.resolved.r8_prequantized;
        out["group_sums"]         = e.resolved.group_sums;
        out["workspace_required"] = e.workspace_bytes;
        if (e.evidence) {
            out["authority"]    = e.evidence->source;
            out["evidence"]     = g::evidence_kind_name(e.evidence->kind);
            out["route_policy"] = route_policy_name(e.evidence->policy);
            if (!e.evidence->donor.empty()) out["donor"] = e.evidence->donor;
        }
    }
    return out;
}
} // namespace

int execution_queries(std::istream& input, const ra::Settings& settings) {
    bool failed = false;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        try {
            std::cout << analyze(Json::parse(line), settings).dump() << '\n';
        } catch (const std::exception& e) {
            failed = true;
            std::cout << Json{{"error", e.what()}}.dump(-1, ' ', false,
                                                        Json::error_handler_t::replace)
                      << '\n';
        }
    }
    return failed || input.bad() ? 2 : 0;
}

} // namespace ninferno::tools
