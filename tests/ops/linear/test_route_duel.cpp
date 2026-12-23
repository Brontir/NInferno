// The duel without a device (ops/generic/route_duel.h): who is timed again, who wins, what the
// budget is spent on first, and which calls take a kept winner. The calls are ranked on a board of
// the build's architecture; where the fit has none, or is stale, that half is skipped.
#include "core/device_class.h"
#include "ops/generic/relative_score.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_query.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::ops::detail::generic;
using Routes = std::vector<std::size_t>;

int failures = 0;

void check(bool ok, std::string_view what) {
    if (ok) return;
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

// Hands `us` back turn after turn, as steady kernels would, and counts the timings.
std::size_t steady(const std::vector<double>& us, std::size_t& timings) {
    Duel duel(us.size());
    timings = 0;
    for (auto turn = duel.turn(); !turn.empty(); turn = duel.turn()) {
        for (const auto r : turn) duel.add(r, us[r]);
        timings += turn.size();
    }
    return duel.winner();
}

void check_duel() {
    std::size_t timings = 0;
    check(steady({100, 90, 91, 120}, timings) == 1, "the fastest route wins");
    check(timings == 4 + 2 + 2, "routes over 5 % behind are timed once, the others three times");
    check(steady({100, 99.5, 130}, timings) == 0, "a gain under 1 % keeps the route of the call");
    check(steady({200, 100, 130}, timings) == 1 && timings == 3, "one route left ends the duel");
    check(steady({100}, timings) == 0 && timings == 1, "one route is no duel");

    Duel noisy(2);
    check(noisy.turn() == Routes{0, 1}, "the first turn times every route");
    noisy.add(0, 100), noisy.add(1, 104);
    check(noisy.turn() == Routes{1, 0}, "a route 4 % behind stays in, and the turn runs back");
    noisy.add(0, 101), noisy.add(1, 90);
    noisy.add(0, 180), noisy.add(1, 91);
    check(noisy.turn().empty() && noisy.median_us(0) == 101 && noisy.median_us(1) == 91 &&
              noisy.winner() == 1,
          "the median of three samples decides, whatever one of them read");

    // The first sample of route 1 was an outlier on the fast side: route 0 was dropped on it.
    Duel dropped(3);
    dropped.add(0, 100), dropped.add(1, 80), dropped.add(2, 82);
    check(dropped.turn() == Routes{2, 1}, "the call's own route can be dropped");
    dropped.add(1, 99), dropped.add(2, 82), dropped.add(1, 99), dropped.add(2, 82);
    check(dropped.winner() == 2, "a route that was dropped does not win");
}

void check_order() {
    const std::array bids{DuelBid{.round_us = 100, .timing_us = 100, .gap = 0},
                          DuelBid{.round_us = 900, .timing_us = 300, .gap = 0},
                          DuelBid{.round_us = 900, .timing_us = 300, .gap = 3},
                          DuelBid{.round_us = 100, .timing_us = 100, .gap = 0}};
    check(duel_order(bids, 1000) == Routes{1, 0, 3, 2},
          "time back for a microsecond of timing first, close scores before clear ones");
    // The last two would save 3.7 us and 3.0 us together: too little of rounds of 2700 us.
    check(duel_order(bids, 2700) == Routes{1, 0}, "what saves next to nothing is not timed");
    check(duel_order({}, 0).empty(), "no call, no duel");
    const std::array walked{DuelBid{.round_us = 100, .timing_us = 100, .gap = 0},
                            DuelBid{.round_us = 100, .timing_us = 100, .gap = 3, .lag = 2}};
    check(duel_order(walked, 1000) == Routes{1, 0},
          "a call whose route the ranking puts far back comes before two close scores");
}

void check_width() {
    for (int t = 1; t <= 8; ++t) check(duel_width(t) == t, "each width to 8 tokens is its own");
    check(duel_width(9) == 16 && duel_width(16) == 16 && duel_width(28) == 32,
          "past 8 tokens the upper edge of the tile");
}

void check_calls(const std::filesystem::path& directory) {
    BoardClassSpec spec;
    spec.major         = NINFERNO_BUILD_ARCH / 10;
    spec.minor         = NINFERNO_BUILD_ARCH % 10;
    spec.pci_device_id = spec.major == 8    ? (spec.minor == 6 ? 0x2204 : 0x2684)
                         : spec.major == 12 ? 0x2B85
                                            : 0x1E07;
    spec.sms         = spec.major == 8 ? (spec.minor == 6 ? 82 : 128) : spec.major == 12 ? 170 : 68;
    const auto board = board_class(spec);
    const ScopedDeviceClass scoped(board);
    const ops::ScopedRoutePolicy policy(RoutePolicy::Relative);
    const Problem p{QType::GGML_Q4_K, ops::LinearPolicy::AllowA8, 17408, 5120, Epilogue::SwiGlu};
    const auto route = [&](int tokens) {
        return *route_answer_query(board, p.qtype, p.policy, p.epilogue, p.n, p.k, tokens);
    };

    set_route_duel(TuneMode::Off, directory, "1.0");
    const auto menu = duel_menu_query(board, p, 4, 1, false, 0).routes;
    if (menu.size() < 2) {
        std::cerr << "no ranked menu on this build (fit " << relative_fit_status()
                  << "): the kept winners are not checked\n";
        return;
    }
    const auto without = route(4);
    check(menu.front() == without.route, "a menu starts with the route the call takes");
    const Route winner = menu.back();

    keep_duel_result(p, 4, {winner, {}});
    check(route(4).route == without.route, "no winner answers while the duel is off");
    set_route_duel(TuneMode::On, directory, "1.0");
    check(route(4).route == without.route && route_duel_source() == "none", "no file, no winner");
    keep_duel_result(p, 4, {winner, {{winner, 10.5}, {without.route, 11.5}}});
    const auto won = route(4);
    check(won.route == winner && won.evidence.source == "duel" &&
              won.evidence.kind == Evidence::Kind::Measured,
          "a winner is what the call takes, as a measurement of this board");
    check(route(5).evidence.source != "duel", "a width to 8 tokens does not answer for another");
    keep_duel_result(p, 3, {std::nullopt, {}});
    check(route(3).evidence.source != "duel" && duel_result(p, 3).has_value(),
          "a call the budget left out keeps its route and is known");
    const auto source = route_duel_source();
    save_duel_results();

    set_route_duel(TuneMode::On, directory, "1.0");
    const auto read = duel_result(p, 4);
    check(route(4).route == winner && route_duel_source() == source && read &&
              read->times_us.size() == 2 && duel_result(p, 3).has_value(),
          "a second start reads the same winners");
    set_route_duel(TuneMode::On, directory, "2.0");
    check(route(4).route == without.route, "another driver's timings do not answer");
    set_route_duel(TuneMode::Retune, directory, "1.0");
    check(!duel_result(p, 4), "retune reads no winner");

    // Past 8 tokens a winner answers for its whole tile, but only where the width's own menu has
    // it.
    set_route_duel(TuneMode::On, directory, "3.0");
    const auto edge = duel_menu_query(board, p, 16, 1, false, 0).routes;
    if (!edge.empty()) {
        keep_duel_result(p, 16, {edge.back(), {}});
        for (int t = 9; t <= 16; ++t) {
            const auto own  = duel_menu_query(board, p, t, 1, false, 0).routes;
            const bool held = std::ranges::find(own, edge.back()) != own.end();
            check((route(t).evidence.source == "duel") == held,
                  "the winner of a tile answers the widths whose menu holds it");
        }
    }
    set_route_duel(TuneMode::Off, {}, "");

    // A board no race holds, at a width the fit is not carried to: without a duel the walk serves,
    // the menu starts with its route, and the ranking still fills it.
    spec.sms -= 8;
    const auto unseen = board_class(spec);
    const ScopedDeviceClass other(unseen);
    int t = 1;
    while (t <= 32 && relative_fit_carries(t)) ++t;
    if (t > 32 || relative_fit_holds(unseen)) return; // carried everywhere: no such call
    const auto longer = duel_menu_query(unseen, p, t, 1, false, 0);
    const auto walked = *route_answer_query(unseen, p.qtype, p.policy, p.epilogue, p.n, p.k, t);
    check(walked.evidence.source != "relative" && longer.routes.size() > 2 &&
              longer.routes.front() == walked.route && longer.lag >= 0,
          "a board the fit is not carried to duels the walk's route against the ranking's first");
}

} // namespace

int main(int argc, char** argv) {
    const std::filesystem::path directory = argc > 1 ? argv[1] : "route_duel_test";
    std::filesystem::remove_all(directory);
    check_duel();
    check_order();
    check_width();
    check_calls(directory);
    std::filesystem::remove_all(directory);
    if (failures == 0) std::cout << "route duel: ok\n";
    return failures == 0 ? 0 : 1;
}
