#pragma once

// What the loads a server runs say of a choice made once for all of them: its drafter and the depth
// it drafts at, or a start with a drafter against one without (DECISIONS 117, 352, 390, 450).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninferno::spec {

// The loads a server of `streams` streams is priced at: it runs every load up to them, and the
// benchmark's runs measure the doubling ones (tools/bench/perf_matrix.py and the oracle sweeps: 1,
// 2, 4, 8); so 1, 2, 4, ... below `streams`, and `streams` itself. Empty for 0.
[[nodiscard]] inline std::vector<std::uint32_t> server_loads(std::uint32_t streams) {
    std::vector<std::uint32_t> out;
    for (std::uint64_t load = 1; load < streams; load *= 2) {
        out.push_back(static_cast<std::uint32_t>(load));
    }
    if (streams > 0) { out.push_back(streams); }
    return out;
}

// What load `at` of `loads` (server_loads) weighs in ln of a price over them: the streams asked for
// half, the lighter loads the other half between them. Who asks for N says that N at once is what
// they plan for; who is alone on such a server still has a say.
[[nodiscard]] inline double load_weight(const std::vector<std::uint32_t>& loads, std::size_t at) {
    if (loads.size() == 1) { return 1.0; }
    return at + 1 == loads.size() ? 0.5 : 0.5 / static_cast<double>(loads.size() - 1);
}

// The most a choice may lose, in ln of its speed, at the load asked for against the best one there:
// what it wins at the lighter loads does not pay for more. Served pairs of two builds that choose
// the same lie this far apart.
inline constexpr double kAskedLoadLoss = 0.01;

// A choice's ln speed against one common other: over the loads by load_weight, and at the load
// asked for alone.
struct OverLoads {
    double mean  = 0;
    double asked = 0;
};

// The first of `choices` over the loads: the greatest mean of those that lose no more than
// kAskedLoadLoss at the load asked for to the best one there. `stands`, where it is one of them,
// gives way only to a mean greater by more than `tie`. `choices` is not empty.
[[nodiscard]] inline std::size_t first_over_loads(const std::vector<OverLoads>& choices,
                                                  std::size_t stands = 0, double tie = 0) {
    double asked = choices[0].asked;
    for (const OverLoads& c : choices) { asked = std::max(asked, c.asked); }
    const auto holds  = [&](std::size_t i) { return choices[i].asked >= asked - kAskedLoadLoss; };
    std::size_t first = choices.size();
    if (stands < choices.size() && holds(stands)) { first = stands; }
    for (std::size_t i = 0; i < choices.size(); ++i) {
        if (!holds(i)) { continue; }
        if (first == choices.size() || choices[i].mean > choices[first].mean + tie) { first = i; }
    }
    return first;
}

} // namespace ninferno::spec
