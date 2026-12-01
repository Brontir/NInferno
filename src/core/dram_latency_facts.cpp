#include "core/dram_latency_facts.h"

#include "core/embedded_dram_latency_facts.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <stdexcept>

namespace ninferno {

namespace {
using Json = nlohmann::json;

DramLatencyRow parse_row(const std::string& chip, const Json& j) {
    DramLatencyRow row;
    row.chip = chip;
    row.card = j.at("card").get<std::string>();
    for (const Json& p : j.at("rows")) {
        if (!p.is_array() || p.size() != 2) throw std::runtime_error("a row is not [share, ns]");
        const double share = p.at(0).get<double>(), ns = p.at(1).get<double>();
        if (!(share >= 0.0 && share <= 1.0)) throw std::runtime_error("a share outside 0..1");
        if (!(ns > 0.0) || !std::isfinite(ns)) throw std::runtime_error("a wait not positive");
        if (!row.points.empty() && !(share > row.points.back().share)) {
            throw std::runtime_error("the shares do not rise");
        }
        row.points.push_back({share, ns});
    }
    if (row.points.empty()) throw std::runtime_error("no rows");
    return row;
}
} // namespace

double DramLatencyRow::ns_at(double share) const {
    if (share <= points.front().share) return points.front().ns;
    for (std::size_t i = 1; i < points.size(); ++i) {
        if (share <= points[i].share) {
            const DramLatencyPoint &a = points[i - 1], &b = points[i];
            return a.ns + (b.ns - a.ns) * (share - a.share) / (b.share - a.share);
        }
    }
    return points.back().ns;
}

std::vector<DramLatencyRow> parse_dram_latency_facts(std::string_view json_text) {
    const Json root    = Json::parse(json_text);
    const Json& schema = root.at("schema");
    if (!schema.is_number_integer() || schema.get<long long>() != 1) {
        throw std::runtime_error("dram latency facts: schema is not 1");
    }
    std::vector<DramLatencyRow> rows;
    for (const auto& [chip, j] : root.at("chips").items()) {
        try {
            rows.push_back(parse_row(chip, j));
        } catch (const std::exception& e) {
            throw std::runtime_error("dram latency facts: " + chip + ": " + e.what());
        }
    }
    return rows;
}

std::span<const DramLatencyRow> dram_latency_facts_table() {
    static const std::vector<DramLatencyRow> table =
        parse_dram_latency_facts(embedded::kDramLatencyFactsJson);
    return table;
}

std::optional<DramLatencyRow> dram_latency_row(std::string_view chip) {
    for (const DramLatencyRow& r : dram_latency_facts_table()) {
        if (r.chip == chip) return r;
    }
    return std::nullopt;
}

} // namespace ninferno
