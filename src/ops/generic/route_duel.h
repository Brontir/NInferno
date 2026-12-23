#pragma once

// The duel (--route-duel, off by default): the few routes the relative ranking puts first for a
// call of the loaded model, timed against each other on this board and on the model's own
// weights, and the winner kept in a file for the starts after it. The ranking orders the routes
// of boards and shapes no race has seen; what it gets wrong there is mostly the order of its
// first few, which lie a few percent apart (docs/maintainer/route-regret.md, "The duel").
//
// Everything about a duel but the timing is here, and nothing here reads a clock: which width
// stands for a call, which routes are timed and in what order, who won, and the file.
// route_duel_run.cpp times the calls a start's own graphs launch.

#include "ninferno/option_enums.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/route_authorities.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno::ops::detail::generic {

// The width a call of `tokens` is dueled at. Past eight tokens one width, the upper edge, stands
// for a tile of eight: the kernels run the tile whole. Up to eight tokens every width is its own.
[[nodiscard]] constexpr std::int32_t duel_width(std::int32_t tokens) {
    return tokens <= 8 ? tokens : (tokens + 7) / 8 * 8;
}

// What a duel of one call times. `routes[0]` is the route the call takes without a duel, which a
// winner has to beat; then the ranking's first ones and the evidence walk's. `gap`: the score of
// the ranking's second route over its first; `lag`: that of `routes[0]` over it, where the walk's
// route serves. Fewer than two routes: nothing to time.
struct DuelMenu {
    std::vector<Route> routes;
    float gap = 0;
    float lag = 0;
};

[[nodiscard]] DuelMenu duel_menu(const Ask& ask, const Problem& problem, const Weight& weight);

// One call's duel, without a clock: the caller times the routes turn() names, once each and in
// that order, and hands the times back. A route far behind after the first turn is timed no more.
class Duel {
public:
    explicit Duel(std::size_t routes) : samples_(routes) {}

    [[nodiscard]] std::vector<std::size_t> turn() const; // empty: the duel is over

    void add(std::size_t route, double us) { samples_[route].push_back(us); }

    [[nodiscard]] std::size_t winner() const;
    [[nodiscard]] double median_us(std::size_t route) const; // of the samples so far

private:
    std::vector<std::vector<double>> samples_;
};

// What a duel is worth to the start's budget, before any timing.
struct DuelBid {
    double round_us  = 0; // what the call takes of the model's rounds: its launches x its time
    double timing_us = 0; // what its duel takes
    float gap        = 0; // DuelMenu::gap
    float lag        = 0; // DuelMenu::lag
};

// The calls worth a duel, in the order the budget is spent in: the most time expected back for a
// microsecond of timing first, until all that are left would save next to nothing of the rounds,
// whose dense calls take `rounds_us` together.
[[nodiscard]] std::vector<std::size_t> duel_order(std::span<const DuelBid> bids, double rounds_us);

// What a duel left of one call at one width.
struct DuelResult {
    std::optional<Route> route; // nullopt: the start's budget ended before the call's turn
    std::vector<std::pair<Route, double>> times_us;
};

// Turns the duel on for the calling thread's device: `directory` holds the file ("": NInferno's
// cache directory) and `driver` names the display driver. A result belongs to the board, its
// driver and the build's projection kernels; TuneMode::On reads those of the file, Retune none.
void set_route_duel(TuneMode mode, const std::filesystem::path& directory, std::string_view driver);
[[nodiscard]] TuneMode route_duel_mode();
[[nodiscard]] std::optional<DuelResult> duel_result(const Problem& problem, std::int32_t width);
void keep_duel_result(const Problem& problem, std::int32_t width, DuelResult result);
void save_duel_results(); // throws where the file cannot be written
// The kept results as the decision fingerprint names them: "none", or their count and sha256.
[[nodiscard]] std::string route_duel_source();

// The winner a call takes: nullopt where no duel was held, where the winner is not one of the
// routes this very width would have been dueled on, and where a round keeps the walk's matrix
// kernel (round_keeps_matrix).
[[nodiscard]] std::optional<Route> dueled_route(const Ask& ask, const Problem& problem,
                                                const Weight& weight);

} // namespace ninferno::ops::detail::generic
