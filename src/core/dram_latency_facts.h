#pragma once

// Loaded DRAM latency facts: the ns a dependent load waits while the rest of the die streams at a
// share of its bus, measured per die by the latload probe on one card of it
// (tools/bench/latload/, its rows in core/data/dram_latency_facts.json written by curves.py,
// compiled in). The route analyzer's round law (#1291 step 3) reads the latency a round's weight
// loads see at the share of the bus the round holds. Per die: the probe card and its rows
// [share, ns] in the order of the load, from the unloaded wait up to the first load level at the
// die's read ceiling, as measured (a die whose wait dips under load keeps the dip). Between rows
// the latency is the straight line through them; below the first row the first, past the last
// the last (the round law caps the share at the ceiling). A die without a row is unknown
// (dram_latency_row gives nullopt). This header and its source need no CUDA.

#include <optional>
#include <span>
#include <utility>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno {

struct DramLatencyPoint {
    double share = 0; // of the bus the stream holds, 0..1
    double ns    = 0; // a dependent load's wait at that share
};

struct DramLatencyRow {
    std::string chip; // gpu_facts.json's "chip" ("ad102")
    std::string card; // the card the probe ran on
    std::vector<DramLatencyPoint> points;
    // The visit curve (lineprobe, #1291): [bytes of a row visited at once, share of the full-line
    // rate], bytes rising; empty where the die has no lineprobe run.
    std::vector<std::pair<double, double>> visit;

    // The wait at `share` of the bus: linear between the rows, clamped at both ends.
    [[nodiscard]] double ns_at(double share) const;
    // The share of the full-line rate a visit of `bytes` of a row gets: linear between the rows,
    // from 0 at 0 bytes, 1 at twice the last row's bytes and past it; 1 with no curve.
    [[nodiscard]] double visit_at(double bytes) const;
};

// The share of the full-line rate a visit of `bytes` of a row gets on a die with this visit curve:
// linear between the rows, from 0 at 0 bytes, 1 at twice the last row's bytes and past it; 1 with
// no curve.
[[nodiscard]] double visit_share(std::span<const std::pair<double, double>> visit, double bytes);

// The table, parsed once from the compiled-in file; throws on a malformed one.
[[nodiscard]] std::span<const DramLatencyRow> dram_latency_facts_table();
[[nodiscard]] std::optional<DramLatencyRow> dram_latency_row(std::string_view chip);

// Parses a table's text (the compiled-in file, or a test's); throws std::runtime_error on a
// schema other than 1, a chip with no rows, a share outside 0..1 or not
// rising, or a wait that is not positive.
[[nodiscard]] std::vector<DramLatencyRow> parse_dram_latency_facts(std::string_view json_text);

} // namespace ninferno
