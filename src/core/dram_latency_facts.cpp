#include "core/dram_latency_facts.h"

#include "core/embedded_dram_latency_facts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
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
    if (j.contains("visit")) {
        if (!j.at("visit").is_array()) throw std::runtime_error("visit is not an array");
        for (const Json& p : j.at("visit")) {
            if (!p.is_array() || p.size() != 2)
                throw std::runtime_error("a visit is not [bytes, share]");
            const double bytes = p.at(0).get<double>(), f = p.at(1).get<double>();
            if (!(bytes > 0.0) || !std::isfinite(bytes))
                throw std::runtime_error("visit bytes not positive");
            if (!(f > 0.0 && f <= 1.0)) throw std::runtime_error("a visit share outside (0, 1]");
            if (!row.visit.empty() && !(bytes > row.visit.back().first)) {
                throw std::runtime_error("the visit bytes do not rise");
            }
            row.visit.emplace_back(bytes, f);
        }
    }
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

double DramLatencyRow::visit_at(double bytes) const { return visit_share(visit, bytes); }

double visit_share(std::span<const std::pair<double, double>> visit, double bytes) {
    if (visit.empty()) return 1.0;
    bytes = std::max(bytes, 0.0);
    std::pair<double, double> a{0.0, 0.0};
    for (const auto& b : visit) {
        if (bytes <= b.first)
            return a.second + (b.second - a.second) * (bytes - a.first) / (b.first - a.first);
        a = b;
    }
    const double end = 2.0 * a.first;
    if (bytes >= end) return 1.0;
    return a.second + (1.0 - a.second) * (bytes - a.first) / (end - a.first);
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
