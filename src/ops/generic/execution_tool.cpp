#include "ops/generic/route_analyzer_tool.h"

#include "ninferno/option_enums.h"
#include "ops/generic/execution_analysis.h"
#include "ops/generic/relative_score.h"
#include "ops/route_pins.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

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

Json rounded_ns(std::optional<double> x) {
    if (!x || !(*x > 0) || *x >= static_cast<double>(UINT64_MAX)) return nullptr;
    return static_cast<std::uint64_t>(std::round(*x));
}

std::optional<KernelShape> resources(const Json& row) {
    if (!row.contains("resources")) return std::nullopt;
    const auto& spec = row.at("resources");
    fields(spec, {"threads", "registers", "static_shared_bytes", "dynamic_shared_bytes",
                  "dynamic_shared_opt_in"});
    KernelShape shape;
    shape.threads               = integer(spec, "threads", std::numeric_limits<int>::max());
    shape.registers             = integer(spec, "registers", std::numeric_limits<int>::max());
    shape.static_shared_bytes   = number(spec, "static_shared_bytes", SIZE_MAX, 0);
    shape.dynamic_shared_bytes  = number(spec, "dynamic_shared_bytes", SIZE_MAX, 0);
    shape.dynamic_shared_opt_in = spec.value("dynamic_shared_opt_in", false);
    return shape;
}

Json geometry(const ra::LaunchGeometry& g, std::uint64_t ctas) {
    const auto count  = [](std::uint64_t n) { return n ? Json(n) : Json(nullptr); };
    const auto status = g.status == ra::ResourceStatus::NotRequested    ? "not_requested"
                        : g.status == ra::ResourceStatus::Fits          ? "fits"
                        : g.status == ra::ResourceStatus::ExceedsLimits ? "exceeds_limits"
                                                                        : "unknown";
    Json result{{"ctas", count(ctas)},
                {"sm_rounds", count(g.sm_rounds)},
                {"last_round_ctas", count(g.last_round_ctas)},
                {"resident_ctas_per_sm", count(g.resident_ctas_per_sm)},
                {"wave_capacity", count(g.wave_capacity)},
                {"waves", count(g.waves)},
                {"last_wave_ctas", count(g.last_wave_ctas)},
                {"last_wave_fill",
                 g.waves ? Json(double(g.last_wave_ctas) / g.wave_capacity) : Json(nullptr)},
                {"status", status}};
    if (!g.reason.empty()) result["reason"] = g.reason;
    return result;
}

Json missing_rates(const ra::LaunchRoofline& roof) {
    Json result = Json::object();
    for (const auto& [term, reason] : roof.missing_rates) result[std::string(term)] = reason;
    return result;
}

Json analyze_work(const DeviceClass& d, const Json& stages) {
    if (!stages.is_array() || stages.empty())
        throw std::invalid_argument("expected serial launches");
    Json launches               = Json::array();
    std::optional<double> total = 0;
    for (const auto& stage : stages) {
        fields(stage, {"dram_bytes", "fp32_fma", "bf16_ops", "s8_ops", "ctas", "warp_instructions",
                       "resources"});
        const ra::LaunchWork work{number(stage, "dram_bytes", UINT64_MAX, 0),
                                  number(stage, "fp32_fma", UINT64_MAX, 0),
                                  number(stage, "bf16_ops", UINT64_MAX, 0),
                                  number(stage, "s8_ops", UINT64_MAX, 0),
                                  number(stage, "ctas", UINT64_MAX, 0),
                                  number(stage, "warp_instructions", UINT64_MAX, 0),
                                  resources(stage)};
        if (stage.contains("ctas") && !work.ctas)
            throw std::invalid_argument("ctas must be positive when supplied");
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
             {"geometry", geometry(roof.geometry, work.ctas)},
             {"missing_rates", missing_rates(roof)},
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
            {"cc", d.compute_capability()},
            {"sms", d.sms},
            {"chip", d.chip},
            {"chip_from_pci", d.chip_from_pci},
            {"reference_clock_khz",
             d.facts.reference_clock_khz > 0 ? Json(d.facts.reference_clock_khz) : Json(nullptr)},
            {"dram_gbps", d.dram_gbps() > 0 ? Json(d.dram_gbps()) : Json(nullptr)},
            {"facts", to_string(d.facts.source)}};
}

ra::ExecutionQuery projection(const Json& row) {
    const auto fmt = row.at("format").get<std::string>();
    auto type      = ra::format_of_name(fmt);
    if (!type) type = find_format(fmt);
    // The route spelling of a format the cost law has no row for (fp8b128): the name
    // the route tables, the tuner and the fit's scope use.
    if (!type) type = find_route(fmt);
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
    q.lanes         = integer(row, "lanes", 8, 0);
    q.prefill       = row.value("prefill", false);
    q.compare       = row.value("compare", false);
    q.finite_launch = row.value("finite_launch", false);
    q.parent_rows   = integer(row, "parent_rows", 2 * max_dim, 0);
    if (row.contains("workspace_bytes")) {
        if (row.at("workspace_bytes").is_null())
            q.workspace_free.reset();
        else
            q.workspace_free = number(row, "workspace_bytes", SIZE_MAX);
    }
    return q;
}

Json product_terms(const DeviceClass& d, const ra::TileWork& p,
                   std::optional<KernelShape> shape = std::nullopt) {
    const auto roof = ra::launch_roofline(d, {.bf16_ops          = p.bf16_ops,
                                              .s8_ops            = p.s8_ops,
                                              .ctas              = p.ctas,
                                              .warp_instructions = p.warp_instructions.value_or(0),
                                              .resources         = shape});
    return {{"ctas", p.ctas},
            {"geometry", geometry(roof.geometry, p.ctas)},
            {"missing_rates", missing_rates(roof)},
            {"bf16_ops", p.bf16_ops},
            {"s8_ops", p.s8_ops},
            {"warp_instructions", p.warp_instructions ? Json(*p.warp_instructions) : Json(nullptr)},
            {"issue_ns", optional_number(roof.issue_ns)},
            {"bf16_ns", optional_number(roof.bf16_ns)},
            {"s8_ns", optional_number(roof.s8_ns)}};
}

ra::TileWork prototype(const ra::Call& call, const Json& spec) {
    fields(spec, {"rows", "tokens", "step_k", "pipe", "warp_instructions_per_step", "resources"});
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

const char* source_name(ra::PriceSource source) {
    if (source == ra::PriceSource::Analyzer) return "analyzer";
    if (source == ra::PriceSource::Selector) return "selector";
    return "unavailable";
}

Json wave(const ra::ResidencyWave& w) {
    return {{"bus_ns", w.bus_ns},           {"sm_ns", w.sm_ns},
            {"issue_ns", w.issue_ns},       {"tensor_ns", w.tensor_ns},
            {"critical_ns", w.critical_ns}, {"ns", w.ns}};
}

Json residency(const ra::ResidencyCost& r) {
    if (!r.ns) return {{"ns", nullptr}, {"reason", r.reason}};
    return {{"ns", *r.ns},
            {"ctas", r.ctas},
            {"k_steps", r.k_steps},
            {"resident_ctas_per_sm", r.resident_ctas},
            {"full_waves", r.full_waves},
            {"tail_ctas", r.tail_ctas},
            {"full", wave(r.full)},
            {"tail", wave(r.tail)},
            {"quant_ns", r.quant_ns},
            {"quant_launch_ns", r.quant_launch_ns},
            {"launch_ns", r.launch_ns},
            {"launch_extrapolated", r.launch_extrapolated},
            {"output_ns", r.output_ns}};
}

Json comparison(const ra::ExecutionAnalysis& analysis, bool finite_launch) {
    auto rows                      = Json::array();
    const ra::Alternative* minimum = nullptr;
    std::size_t priced             = 0;
    for (const auto& a : analysis.alternatives) {
        Json row{{"route", a.route},
                 {"ns", optional_number(a.cost.ns)},
                 {"source", source_name(a.cost.source)}};
        if (!a.reason.empty()) row["reason"] = a.reason;
        if (!a.executed.empty()) row["executed"] = a.executed;
        if (a.workspace_bytes) {
            row["workspace_required"] = *a.workspace_bytes;
            row["same_summation"]     = a.same_summation ? Json(*a.same_summation) : Json(nullptr);
        }
        if (a.cost.mmq_columns) row["mmq_columns"] = a.cost.mmq_columns;
        if (a.residency) row["residency"] = residency(*a.residency);
        if (finite_launch) row["finite_launch_ns"] = rounded_ns(a.finite_launch_ns);
        if (a.cost.ns) {
            ++priced;
            if (!minimum || *a.cost.ns < *minimum->cost.ns) minimum = &a;
        }
        rows.push_back(std::move(row));
    }
    return {{"candidates", std::move(rows)},
            {"priced", priced},
            {"minimum_route", minimum ? Json(minimum->route) : Json(nullptr)},
            {"minimum_ns", minimum ? Json(*minimum->cost.ns) : Json(nullptr)}};
}

// A lab file can complete a missing price model. It must not supply a GPU's
// identity, clocks or hardware limits, replace shipped costs, or change selection.
struct LabTiming {
    int pci_id = 0;
    ra::Card card;
};

double positive(const Json& value) {
    if (!value.is_number()) throw std::invalid_argument("expected a positive timing fact");
    const double n = value.get<double>();
    if (!std::isfinite(n) || n <= 0) throw std::invalid_argument("invalid timing fact");
    return n;
}

LabTiming timing_of(const Json& data) {
    fields(data, {"schema",  "pci_id",  "cc",     "chip",     "sms",
                  "arch",    "l0",      "node",   "stream",   "mma_lat",
                  "hmma",    "lat",     "fill",   "l1lat",    "l2lat_ns",
                  "int_cyc", "fp_cyc",  "shfl",   "smem_lat", "l1cyc",
                  "l2bpc",   "dramlat", "l2trip", "ceil",     "bytes_per_clock_free",
                  "imma_n",  "imma_w",  "floor",  "latency",  "visit",
                  "narrow"});
    if (data.at("schema") != "ninferno-lab-timing/1")
        throw std::invalid_argument("unsupported lab timing schema");
    LabTiming result;
    result.pci_id   = integer(data, "pci_id", 0xffff);
    const auto d    = device_of({{"pci_id", data.at("pci_id")}});
    const auto arch = g::kernel_facts::sass_arch_of(d, true);
    if (!arch || !d.chip_from_pci || data.at("chip") != d.chip || data.at("arch") != *arch ||
        integer(data, "cc", 999) != d.compute_capability() ||
        integer(data, "sms", 65535) != d.sms ||
        ra::analysis_device(d).reason != "missing_timing_facts")
        throw std::invalid_argument(
            "profile must match a board with a snapshot and missing timings");

    auto& c = result.card;
    ra::set_board_limits(c, d.compute_capability(), d.sms, d.facts.reference_clock_khz * 1e-3,
                         d.dram_gbps());
    c.arch     = *arch;
    c.l0       = positive(data.at("l0"));
    c.node     = positive(data.at("node"));
    c.stream   = positive(data.at("stream"));
    c.mma_lat  = positive(data.at("mma_lat"));
    c.hmma     = positive(data.at("hmma"));
    c.lat      = positive(data.at("lat"));
    c.fill     = positive(data.at("fill"));
    c.l1lat    = positive(data.at("l1lat"));
    c.l2lat_ns = positive(data.at("l2lat_ns"));
    c.int_cyc  = positive(data.at("int_cyc"));
    c.fp_cyc   = positive(data.at("fp_cyc"));
    c.shfl     = positive(data.at("shfl"));
    c.smem_lat = positive(data.at("smem_lat"));
    c.l1cyc    = positive(data.at("l1cyc"));
    c.l2bpc    = positive(data.at("l2bpc"));
    c.dramlat  = positive(data.at("dramlat"));
    c.l2trip   = positive(data.at("l2trip"));
    c.ceil     = positive(data.at("ceil"));
    if (c.ceil > 1) throw std::invalid_argument("invalid DRAM ceiling");
    c.p_sm = positive(data.at("bytes_per_clock_free")) * c.clk;
    if (data.contains("imma_n")) c.imma_n = positive(data.at("imma_n"));
    if (data.contains("imma_w")) c.imma_w = positive(data.at("imma_w"));
    if (data.contains("narrow")) {
        const auto& n = data.at("narrow");
        fields(n, {"cap", "wf", "bank"});
        c.nr_cap  = positive(n.at("cap"));
        c.nr_wf   = positive(n.at("wf"));
        c.nr_bank = integer(n, "bank", 8);
        if (c.nr_bank != 4 && c.nr_bank != 8) throw std::invalid_argument("invalid bank width");
    }
    const auto curve = [&](const char* name, auto& dest, bool share, bool visit) {
        const auto& rows = data.at(name);
        if (!rows.is_array() || rows.size() < 2)
            throw std::invalid_argument(std::string("missing curve: ") + name);
        for (const auto& pair : rows) {
            if (!pair.is_array() || pair.size() != 2 || !pair[0].is_number())
                throw std::invalid_argument("expected coordinate pair");
            const double x = pair[0].get<double>(), y = positive(pair[1]);
            if (!std::isfinite(x) ||
                (share ? x < 0 || x > 1 : x < 1 || x > INT_MAX || x != std::floor(x)) ||
                (visit && y > 1) || (!dest.empty() && x <= dest.back().first))
                throw std::invalid_argument(std::string("invalid or unordered curve: ") + name);
            using X = typename std::decay_t<decltype(dest)>::value_type::first_type;
            dest.emplace_back(static_cast<X>(x), y);
        }
    };
    curve("floor", c.floor, false, false);
    curve("latency", c.latency, true, false);
    curve("visit", c.visit, false, true);
    if (c.floor.front().first != 1 || c.latency.front().first != 0 || !std::isfinite(c.p_sm))
        throw std::invalid_argument("incomplete lab timing profile");
    return result;
}

// Offline feature extraction is independent of route admission and of the active policy.
// Preserve the caller's order, including repeated names and unsupported feature rows.
// Beside each row, the route's kernel family: the selector holds its margin on a change of
// family, and the fitter reads the family here, never off a route's spelling.
struct Features {
    Json inputs   = Json::array();
    Json families = Json::array();
};

Features features(const Json& names, const DeviceClass& d, const g::Problem& p, int tokens) {
    if (!names.is_array() || names.size() > 256)
        throw std::invalid_argument("features_for expects an array of at most 256 route names");
    Features rows;
    for (const auto& value : names) {
        if (!value.is_string() || value.get_ref<const std::string&>().size() > 64)
            throw std::invalid_argument("invalid route name in features_for");
        const auto route = g::parse_route(value.get_ref<const std::string&>());
        if (!route) throw std::invalid_argument("unknown route in features_for");
        const auto inputs = g::relative_inputs(d, p, tokens, *route);
        rows.inputs.push_back(inputs ? Json(*inputs) : Json(nullptr));
        rows.families.push_back(g::family_name(route->family));
    }
    return rows;
}

Json analyze(const Json& row, const ra::Settings& settings, const std::optional<LabTiming>& lab) {
    if (row.contains("work")) {
        if (lab) throw std::invalid_argument("lab timing applies only to projections");
        fields(row, {"pci_id", "subsystem_id", "global_bytes", "cc", "sms", "driver", "work"});
        return analyze_work(device_of(row), row.at("work"));
    }
    fields(row, {"pci_id",
                 "subsystem_id",
                 "global_bytes",
                 "cc",
                 "sms",
                 "driver",
                 "format",
                 "epilogue",
                 "n",
                 "k",
                 "tokens",
                 "policy",
                 "lanes",
                 "prefill",
                 "parent_rows",
                 "workspace_bytes",
                 "prototype",
                 "compare",
                 "finite_launch",
                 "relative",
                 "shortlist_candidates",
                 "fit_candidates",
                 "features_for"});
    const auto d = device_of(row);
    auto query   = projection(row);
    if (row.contains("relative") && !row.at("relative").is_boolean())
        throw std::invalid_argument("relative must be a boolean");
    if (row.contains("shortlist_candidates") && !row.at("shortlist_candidates").is_boolean())
        throw std::invalid_argument("shortlist_candidates must be a boolean");
    const bool relative = row.value("relative", false);
    if (row.contains("fit_candidates") && !row.at("fit_candidates").is_boolean())
        throw std::invalid_argument("fit_candidates must be a boolean");
    const bool fit = row.value("fit_candidates", false);
    if (fit && (!relative || !row.contains("features_for")))
        throw std::invalid_argument("fit_candidates requires relative and features_for");
    // A row names its policy whatever the process default is: the relative ranking where it
    // asks for it, the evidence walk otherwise, so a report of either does not move with the
    // release's default.
    const ops::ScopedRoutePolicy policy(relative ? RoutePolicy::Relative : RoutePolicy::Evidence);
    if (lab) {
        if (d.pci_device_id != static_cast<unsigned>(lab->pci_id) || d.facts.memory_share != 1 ||
            !d.chip_from_pci || row.contains("driver") || row.contains("global_bytes") ||
            row.contains("subsystem_id"))
            throw std::invalid_argument("lab timing is for the profiled stock GPU only");
        query.lab_timing = &lab->card;
    }
    const auto a  = ra::analyze_execution(d, query, settings);
    const auto& b = a.device;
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
             {"source", source_name(a.cost.source)},
             {"launch", settings.launch == ra::LaunchMode::Graph ? "graph" : "stream"}};
    if (!a.reason.empty()) out["reason"] = a.reason;
    const auto& c = query.call;
    const g::Problem problem{c.qtype, query.policy, c.n, c.k, c.epilogue};
    if (relative) {
        out["relative_fit"] = g::relative_fit_status();
        // False where the fit ranks by races of earlier kernels, and then whether the change was
        // reviewed (relative_fit_aged.txt); where it was not, a refit is due.
        out["relative_fit_raced"]    = g::relative_fit_raced();
        out["relative_fit_reviewed"] = g::relative_fit_reviewed();
        // The widest call of this weight format the fit's races hold, 0 for a format outside it.
        out["fit_tokens"] = g::relative_fit_tokens(c.qtype);
        // The board as the trees read it, whether the races hold it, and whether another
        // board carries the width.
        const auto board      = g::relative_board(d);
        out["relative_board"] = board ? Json(*board) : Json(nullptr);
        out["fit_board"]      = g::relative_fit_holds(d);
        out["fit_carried"]    = g::relative_fit_carries(c.tokens);
        // The score lead under which the evidence walk's route stands.
        out["fit_margin"] = g::relative_fit_margin();
        auto& routes = out["shortlist"] = Json::array();
        auto& scores = out["relative_scores"] = Json::array();
        if (a.execution) {
            for (const auto& candidate :
                 g::relative_candidates_query(d, problem, c.tokens, query.workspace_free,
                                              query.lanes, query.prefill, query.parent_rows)) {
                routes.push_back(g::route_name(candidate.route));
                scores.push_back(candidate.score);
            }
        }
        if (!routes.empty() && !class_l2_bytes(d)) out["relative_l2_imputed"] = true;
        // What a duel (--start-timing) would time for this call, the route it takes without one
        // first; absent where nothing is to be timed.
        for (const auto route :
             g::duel_menu_query(d, problem, c.tokens, query.lanes, query.prefill, query.parent_rows)
                 .routes) {
            out["duel"].push_back(g::route_name(route));
        }
        // The one reason the engine leaves this call to Evidence, "none" where it ranks it.
        out["relative_abstain"] = g::relative_abstain_name(g::relative_abstain_query(
            d, problem, c.tokens, query.lanes, query.prefill, query.parent_rows));
    }
    if (fit) {
        out["fit_source_sha256"]  = g::relative_source_digest();
        out["fit_kernel_sha256"]  = g::relative_kernel_digest();
        out["fit_feature_sha256"] = g::relative_feature_digest();
        out["fit_ring_sha256"]    = g::relative_ring_digest();
        out["fit_arch"]           = NINFERNO_BUILD_ARCH;
        auto& menu = out["fit_candidates"] = Json::array();
        // The ones among them the inputs do not describe: raced for a later fit, and no part of
        // this one's ranking, so a race without them is whole.
        auto& bare = out["fit_undescribed"] = Json::array();
        if (a.execution) {
            for (const auto& route :
                 g::relative_fit_candidates_query(d, problem, c.tokens, query.workspace_free,
                                                  query.lanes, query.prefill, query.parent_rows)) {
                menu.push_back(g::route_name(route));
                if (!g::relative_inputs(d, problem, c.tokens, route)) bare.push_back(menu.back());
            }
        }
    }
    if (row.value("shortlist_candidates", false)) {
        // What a table timed from this menu is bound to (shortlist.h). Empty without a snapshot.
        out["kernel_sha256"] = g::relative_kernel_digest();
        auto& menu = out["shortlist_candidates"] = Json::array();
        for (const auto& route :
             g::shortlist_candidates_query(d, problem, c.tokens, query.workspace_free, query.lanes,
                                           query.prefill, query.parent_rows)) {
            menu.push_back(g::route_name(route));
        }
    }
    if (row.contains("features_for")) {
        auto rows                = features(row.at("features_for"), d, problem, c.tokens);
        out["relative_inputs"]   = std::move(rows.inputs);
        out["relative_families"] = std::move(rows.families);
    }
    if (lab) {
        out["timing_source"]     = "lab";
        out["narrow_load_facts"] = lab->card.nr_bank > 0;
    }
    if (query.finite_launch) {
        out["finite_launch_ns"] = rounded_ns(a.finite_launch_ns);
        const auto estimate     = ra::execution_forecast(query, settings, a);
        out["forecast_ns"]      = optional_number(estimate.ns);
        out["forecast_method"]  = estimate.method;
        if (!estimate.family.empty())
            out["transfer"] = {{"family", estimate.family}, {"inputs", estimate.inputs}};
    }
    if (query.compare) out["comparison"] = comparison(a, query.finite_launch);
    if (a.cost.mmq_columns) out["mmq_columns"] = a.cost.mmq_columns;
    if (a.product) out["product"] = product_terms(d, *a.product);
    if (row.contains("prototype")) {
        const auto& spec = row.at("prototype");
        out["prototype"] = product_terms(d, prototype(query.call, spec), resources(spec));
    }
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

int execution_queries(std::istream& input, const ra::Settings& settings, std::istream* lab_timing) {
    std::optional<LabTiming> lab;
    if (lab_timing) {
        try {
            lab = timing_of(Json::parse(*lab_timing));
        } catch (const std::exception& e) {
            std::cerr << "route-analyzer: invalid lab timing: " << e.what() << '\n';
            return 2;
        }
    }
    bool failed = false;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        try {
            std::cout << analyze(Json::parse(line), settings, lab).dump() << '\n';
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
