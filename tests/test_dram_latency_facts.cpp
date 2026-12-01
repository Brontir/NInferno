// The loaded DRAM latency reader (core/dram_latency_facts.h), no GPU: the compiled-in table equals
// src/core/data/dram_latency_facts.json row by row; the wait between rows is the straight line
// through them and is clamped at both ends; the dies the lab measured have a row and others are
// unknown; the visit curve reads through 0 and reaches 1; and a malformed table is refused.
#include "core/dram_latency_facts.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#ifndef NINFERNO_SOURCE_DIR
#    error "NINFERNO_SOURCE_DIR must name the source tree"
#endif

namespace {

using namespace ninferno;
using Json = nlohmann::json;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

bool refused(const std::string& text) {
    try {
        (void)parse_dram_latency_facts(text);
    } catch (const std::exception&) { return true; }
    return false;
}

} // namespace

int main() {
    std::ifstream in(std::string(NINFERNO_SOURCE_DIR) + "/src/core/data/dram_latency_facts.json");
    std::stringstream ss;
    ss << in.rdbuf();
    const Json file  = Json::parse(ss.str());
    const auto table = dram_latency_facts_table();
    expect(table.size() == file.at("chips").size(), "one row a chip of the file");
    for (const auto& [chip, j] : file.at("chips").items()) {
        const auto row = dram_latency_row(chip);
        expect(row.has_value(), chip + " has a row");
        if (!row) continue;
        expect(row->card == j.at("card").get<std::string>(), chip + ": its card");
        expect(row->points.size() == j.at("rows").size(), chip + ": its rows");
        for (std::size_t i = 0; i < row->points.size() && i < j.at("rows").size(); ++i) {
            expect(row->points[i].share == j.at("rows")[i][0].get<double>() &&
                       row->points[i].ns == j.at("rows")[i][1].get<double>(),
                   chip + ": row " + std::to_string(i));
        }
        const std::size_t nv = j.contains("visit") ? j.at("visit").size() : 0;
        expect(row->visit.size() == nv, chip + ": its visit rows");
        for (std::size_t i = 0; i < row->visit.size() && i < nv; ++i) {
            expect(row->visit[i].first == j.at("visit")[i][0].get<double>() &&
                       row->visit[i].second == j.at("visit")[i][1].get<double>(),
                   chip + ": visit row " + std::to_string(i));
        }
    }
    for (const char* chip : {"ad102", "ad103", "ad104", "ad106", "ga102", "ga106", "gb202", "gb203",
                             "gv100", "tu102"}) {
        expect(dram_latency_row(chip).has_value(), std::string("the lab measured ") + chip);
    }
    expect(!dram_latency_row("gh100").has_value(), "a die nobody measured is unknown");

    // Linear between rows, clamped at both ends.
    const auto rows = parse_dram_latency_facts(
        R"({"schema": 1, "chips": {"x": {"card": "c", "rows": [[0.0, 200], [0.5, 220], [0.9, 420]]}}})");
    const DramLatencyRow& r = rows.at(0);
    expect(r.ns_at(0.0) == 200 && r.ns_at(0.25) == 210 && r.ns_at(0.5) == 220,
           "linear between the first rows");
    expect(std::abs(r.ns_at(0.7) - 320) < 1e-9, "linear between the last rows");
    expect(r.ns_at(-1) == 200 && r.ns_at(0.95) == 420, "clamped at both ends");

    // The visit curve: from 0 at 0 bytes, linear between rows, 1 at twice the last row's bytes.
    const auto vrows = parse_dram_latency_facts(
        R"({"schema": 1, "chips": {"x": {"card": "c", "rows": [[0.0, 200]], "visit": [[32, 0.25], [64, 0.5], [128, 0.9]]}}})");
    const DramLatencyRow& v = vrows.at(0);
    expect(std::abs(v.visit_at(16) - 0.125) < 1e-12 && v.visit_at(32) == 0.25 &&
               std::abs(v.visit_at(48) - 0.375) < 1e-12 && v.visit_at(128) == 0.9,
           "the visit curve: through 0, linear between rows");
    expect(std::abs(v.visit_at(192) - 0.95) < 1e-12 && v.visit_at(256) == 1.0 &&
               v.visit_at(4096) == 1.0,
           "the visit curve: to 1 at twice the last row's bytes, 1 past it");
    expect(r.visit_at(8) == 1.0, "no visit curve: every visit at the full rate");
    expect(v.visit_at(0) == 0.0 && v.visit_at(-8) == 0.0,
           "the visit curve: 0 at 0 bytes and below");
    expect(
        refused(
            R"({"schema": 1, "chips": {"x": {"card": "c", "rows": [[0.0, 1]], "visit": null}}})"),
        "a visit that is not an array is refused");
    expect(
        refused(
            R"({"schema": 1, "chips": {"x": {"card": "c", "rows": [[0.0, 1]], "visit": [[0, 0.5]]}}})"),
        "visit bytes of 0 are refused");
    expect(
        refused(
            R"({"schema": 1, "chips": {"x": {"card": "c", "rows": [[0.0, 1]], "visit": [[64, 0.5], [32, 0.2]]}}})"),
        "visit bytes that do not rise are refused");
    expect(
        refused(
            R"({"schema": 1, "chips": {"x": {"card": "c", "rows": [[0.0, 1]], "visit": [[32, 1.2]]}}})"),
        "a visit share past 1 is refused");
    expect(refused(R"({"schema": 2, "chips": {}})"), "another schema is refused");
    expect(refused(R"({"schema": 1, "chips": {"x": {"card": "c", "rows": []}}})"),
           "a chip with no rows is refused");
    expect(refused(R"({"schema": 1, "chips": {"x": {"card": "c", "rows": [[0.5, 1], [0.4, 2]]}}})"),
           "shares that do not rise are refused");
    expect(refused(R"({"schema": 1, "chips": {"x": {"card": "c", "rows": [[1.5, 1]]}}})"),
           "a share past 1 is refused");
    expect(refused(R"({"schema": 1, "chips": {"x": {"card": "c", "rows": [[0.1, 0]]}}})"),
           "a wait that is not positive is refused");
    if (failures == 0)
        std::cout << "dram latency facts: " << table.size() << " dies, all checks pass\n";
    return failures == 0 ? 0 : 1;
}
