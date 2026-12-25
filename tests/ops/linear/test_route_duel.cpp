// The duel without a device (ops/generic/route_duel.h): who is timed again, who wins, what other
// work on the board does to it, what the budget is spent on first, which calls take a kept winner,
// and the file two starts share. The calls are ranked on a board of the build's architecture; where
// the fit has none, or is stale, that half is skipped.
#include "core/device_class.h"
#include "core/weight_view.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_ring_shape.h"
#include "ops/generic/relative_score.h"
#include "ops/generic/route_authorities.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_query.h"
#include "ops/generic/route_table.h"

#ifndef _WIN32
#    include <sys/wait.h>
#    include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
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

constexpr double kFiller = 1000; // a row's filler, which the routes' times come on top of

// Plays the duel of routes whose rows take `us` beside the filler; every `every`-th row (0: none)
// is `late` longer, as one is that shares the board. Returns the duel when it is over.
Duel play(const std::vector<double>& us, int every = 0, double late = 0, int offset = 0) {
    Duel duel(us.size());
    int row          = offset;
    const auto timed = [&](double t) { return t + (every > 0 && ++row % every == 0 ? late : 0); };
    for (auto turn = duel.turn(); !turn.empty(); turn = duel.turn()) {
        std::vector<double> rows{timed(kFiller)};
        for (const auto r : turn) rows.push_back(timed(kFiller + us[r]));
        duel.add(turn, rows);
    }
    return duel;
}

void check_duel() {
    const Duel quiet = play({100, 90, 91, 120});
    check(quiet.winner() == 1 && quiet.row_us(1) == 90, "the fastest route wins");
    check(
        quiet.rows() == 2 * 5 + 2 * 4 && quiet.lengthened() == 0,
        "a route over 5 % behind is timed twice, but the call's own and the close ones four times");
    check(play({100, 99.5, 130}).winner() == 0, "a gain under 1 % keeps the route of the call");
    const Duel alone = play({100, 130, 140});
    check(alone.winner() == 0 && alone.rows() == 2 * 4, "one route left ends the duel");
    check(play({100}).winner() == 0, "one route is no duel");

    Duel turns(2);
    check(turns.turn() == Routes{0, 1}, "the first turn times every route");
    turns.add(Routes{0, 1}, std::array{kFiller, kFiller + 100, kFiller + 104});
    check(turns.turn() == Routes{1, 0}, "and the second too, another one first");
}

// What other work on the board does to a duel: it lengthens some rows, of the filler too.
void check_busy() {
    const std::vector<double> us{100, 90, 96, 93, 120};
    int rows = 0, lengthened = 0;
    for (int offset = 0; offset < 40; ++offset) {
        const Duel desktop = play(us, 9, 400, offset); // a frame falls on a row in nine
        check(desktop.winner() == 1, "a lengthened row in nine leaves the winner as it is");
        rows += desktop.rows(), lengthened += desktop.lengthened();
    }
    check(lengthened > 0 && !board_busy(rows, lengthened), "a desktop's frames are no busy board");
    rows = lengthened = 0;
    for (int offset = 0; offset < 40; ++offset) {
        const Duel shared = play(us, 3, 400, offset);
        rows += shared.rows(), lengthened += shared.lengthened();
    }
    check(board_busy(rows, lengthened), "a program that takes a row in three is one");
    check(!board_busy(0, 0), "no row, no busy board");

    Duel stepped(3); // work that falls into step with the turns: on the same place of every one
    for (auto turn = stepped.turn(); !turn.empty(); turn = stepped.turn()) {
        std::vector<double> times{kFiller};
        for (std::size_t i = 0; i < turn.size(); ++i)
            times.push_back(kFiller + 100 - static_cast<double>(turn[i]) + (i == 1 ? 400 : 0));
        stepped.add(turn, times);
    }
    check(stepped.winner() == 2 && board_busy(stepped.rows(), stepped.lengthened()),
          "work in step with the turns hits every route's rows by turns");

    Duel hidden(2); // and in step with the rows of one route: none of them is the quiet one
    for (int turn = 0; turn < 2; ++turn)
        hidden.add(Routes{0, 1}, std::array{kFiller, kFiller + 100, kFiller + 490});
    check(hidden.winner() == 0 && hidden.lengthened() == 0,
          "a duel cannot tell it from a slow one");
    hidden.add(play({100, 90}));
    check(hidden.winner() == 1 && hidden.lengthened() == 2 && hidden.rows() == 2 * 3 + 4 * 3,
          "the rows of the call's next duel do");

    Duel drowned(2);
    for (int turn = 0; turn < 2; ++turn) {
        drowned.add(Routes{0, 1}, std::array{kFiller + 400, kFiller + 100, kFiller + 90});
    }
    check(!drowned.sound() && play(us, 3, 400).sound(),
          "a row no longer than the filler alone makes no duel");
    check(drowned.lengthened() == 2 && board_busy(drowned.rows(), drowned.lengthened()),
          "and the filler's rows all count as lengthened, though each took as long as the other");
}

void check_order() {
    const std::array bids{DuelBid{.round_us = 100, .timing_us = 100, .gap = 0},
                          DuelBid{.round_us = 900, .timing_us = 300, .gap = 0},
                          DuelBid{.round_us = 900, .timing_us = 300, .gap = 3},
                          DuelBid{.round_us = 100, .timing_us = 100, .gap = 0}};
    const auto rounds = [](double us) { return std::map<std::int32_t, double>{{0, us}}; };
    check(duel_order(bids, rounds(1000)) == Routes{1, 0, 3, 2},
          "time back for a microsecond of timing first, close scores before clear ones");
    // The last two would save 3.7 us and 3.0 us together: too little of rounds of 2700 us.
    check(duel_order(bids, rounds(2700)) == Routes{1, 0},
          "what saves next to nothing is not timed");
    check(duel_order({}, {}).empty(), "no call, no duel");
    // 3.7 us back are nothing to a width whose rounds take 2700, and worth their time to one of
    // 900. What rounds of 10 us can save is not, however large a part of them it is.
    const std::array widths{DuelBid{.width = 1, .round_us = 100, .timing_us = 100, .gap = 0},
                            DuelBid{.width = 2, .round_us = 100, .timing_us = 100, .gap = 0},
                            DuelBid{.width = 3, .round_us = 10, .timing_us = 100, .gap = 0}};
    check(duel_order(widths, {{1, 2700}, {2, 900}, {3, 10}}) == Routes{1},
          "a call of a width that takes little of the rounds is timed for its own");
    const std::array walked{DuelBid{.round_us = 100, .timing_us = 100, .gap = 0},
                            DuelBid{.round_us = 100, .timing_us = 100, .gap = 3, .lag = 2}};
    check(duel_order(walked, rounds(1000)) == Routes{1, 0},
          "a call whose route the ranking puts far back comes before two close scores");
    const std::array sure{DuelBid{.round_us = 100, .timing_us = 100, .gap = 6},
                          DuelBid{.round_us = 100, .timing_us = 100, .gap = 6, .unranked = true}};
    check(duel_order(sure, rounds(200)) == Routes{1},
          "a clear lead is not timed again, unless the ring tile stands beside it unranked");
}

void check_width() {
    for (int t = 1; t <= 8; ++t) check(duel_width(t) == t, "each width to 8 tokens is its own");
    check(duel_width(9) == 16 && duel_width(16) == 16 && duel_width(28) == 32,
          "past 8 tokens the upper edge of the tile");
}

BoardClassSpec raced_board() {
    BoardClassSpec spec;
    spec.major         = NINFERNO_BUILD_ARCH / 10;
    spec.minor         = NINFERNO_BUILD_ARCH % 10;
    spec.pci_device_id = spec.major == 8    ? (spec.minor == 6 ? 0x2204 : 0x2684)
                         : spec.major == 12 ? 0x2B85
                                            : 0x1E07;
    spec.sms = spec.major == 8 ? (spec.minor == 6 ? 82 : 128) : spec.major == 12 ? 170 : 68;
    return spec;
}

// The next start of the program: it has only the file.
void next_start(const std::filesystem::path& directory, std::string_view driver,
                bool companion = false) {
    set_route_duel(TuneMode::Off, {}, "");
    set_route_duel(TuneMode::On, directory, driver, companion);
}

std::string why_not_saved() {
    try {
        save_duel_results();
    } catch (const std::exception& error) { return error.what(); }
    return {};
}

void check_file(const std::filesystem::path& directory) {
    const auto board = board_class(raced_board());
    const ScopedDeviceClass scoped(board);
    const Problem p{QType::GGML_Q4_K, ops::LinearPolicy::AllowA8, 1024, 5120, Epilogue::Store};
    const Route route{Family::RegisterMma, 0};

    next_start(directory, "1.0");
    keep_duel_result({p, 1}, {route, {{route_name(route), 10.5}}});
    save_duel_results();
    std::ifstream saved_file(directory / "route_duel.json");
    const std::string text{std::istreambuf_iterator<char>(saved_file), {}};
    check(text.find(duel_kernel_digest()) != text.npos &&
              text.find(relative_kernel_digest()) == text.npos,
          "winners are kept under the kernels of the fit and the ring tile's together");
    next_start(directory, "2.0");
    check(!duel_result({p, 1}), "another driver's timings do not answer");
    keep_duel_result({p, 2}, {route, {}});
    save_duel_results();
    next_start(directory, "1.0");
    check(duel_result({p, 1}) && duel_result({p, 1})->times_us.size() == 1 && !duel_result({p, 2}),
          "but they stay in the file for their own");
    next_start(directory, "1.0", true);
    check(duels_for_companion() && !duel_result({p, 1}),
          "a winner without a companion does not answer for rounds beside one");
    keep_duel_result({p, 3}, {route, {}});
    save_duel_results();
    next_start(directory, "1.0");
    check(!duels_for_companion() && duel_result({p, 1}) && !duel_result({p, 3}),
          "nor the other way round");

#ifndef _WIN32
    // Starts at once share the file: what each adds, one entry after another, is there in the end.
    constexpr int kStarts = 6, kEntries = 12;
    std::vector<pid_t> starts;
    for (int i = 0; i < kStarts; ++i) {
        const pid_t child = ::fork();
        if (child == 0) {
            next_start(directory, "3.0");
            for (int e = 0; e < kEntries; ++e) {
                keep_duel_result({p, 1 + i * kEntries + e}, {route, {}});
                save_duel_results();
            }
            ::_exit(0);
        }
        starts.push_back(child);
    }
    bool saved = true;
    for (const pid_t child : starts) {
        int status = 0;
        saved      = ::waitpid(child, &status, 0) == child && status == 0 && saved;
    }
    next_start(directory, "3.0");
    int found = 0;
    for (int w = 1; w <= kStarts * kEntries; ++w) found += duel_result({p, w}).has_value();
    check(saved && found == kStarts * kEntries, "starts at once lose none of each other's winners");
#endif

    std::ofstream(directory / "route_duel.json") << "{ not a duel's file";
    next_start(directory, "1.0");
    check(!duel_result({p, 1}), "a broken file holds no winner");
    keep_duel_result({p, 1}, {route, {}});
    save_duel_results();
    next_start(directory, "1.0");
    check(duel_result({p, 1}).has_value(), "and the next start writes a whole one");
    std::ifstream whole_file(directory / "route_duel.json");
    std::string judged{std::istreambuf_iterator<char>(whole_file), {}};
    whole_file.close();
    const auto rules = judged.find("ninferno-route-duel/");
    check(rules != judged.npos, "a file names the rules that judged it");
    if (rules != judged.npos) judged.replace(judged.find('/', rules) + 1, 1, "0");
    std::ofstream(directory / "route_duel.json") << judged;
    next_start(directory, "1.0");
    check(!duel_result({p, 1}), "winners that other rules judged do not answer");

    // Where the file cannot be written the winners serve the process that timed them.
    next_start(directory / "route_duel.json", "1.0"); // a file in the directory's place
    keep_duel_result({p, 1}, {route, {}});
    check(!why_not_saved().empty() && duel_result({p, 1}), "a file that cannot be written says so");
#ifndef _WIN32
    // Nor does one that cannot be looked for end the start.
    std::filesystem::create_directory_symlink("loop", directory / "loop");
    next_start(directory / "loop", "1.0");
    keep_duel_result({p, 1}, {route, {}});
    check(!why_not_saved().empty() && duel_result({p, 1}), "a cache directory that loops");
#endif
    set_route_duel(TuneMode::Off, {}, "");
    check(!duel_result({p, 1}), "nothing answers while the duel is off");
}

void check_calls(const std::filesystem::path& directory) {
    auto spec        = raced_board();
    const auto board = board_class(spec);
    const ScopedDeviceClass scoped(board);
    const ops::ScopedRoutePolicy policy(RoutePolicy::Relative);
    const Problem p{QType::GGML_Q4_K, ops::LinearPolicy::AllowA8, 17408, 5120, Epilogue::SwiGlu};
    const std::array model{SeenProblem{p}};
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

    keep_duel_result({p, 4}, {winner, {}});
    check(route(4).route == without.route, "no winner answers while the duel is off");
    set_route_duel(TuneMode::On, directory, "1.0");
    check(route(4).route == without.route && route_duel_source(model) == "none",
          "no file, no winner");
    keep_duel_result({p, 4},
                     {winner, {{route_name(winner), 10.5}, {route_name(without.route), 11.5}}});
    const auto won = route(4);
    check(won.route == winner && won.evidence.source == "duel" &&
              won.evidence.kind == Evidence::Kind::Measured,
          "a winner is what the call takes, as a measurement of this board");
    check(route(5).evidence.source != "duel", "a width to 8 tokens does not answer for another");
    const auto source = route_duel_source(model);
    save_duel_results();

    next_start(directory, "1.0");
    const auto read = duel_result({p, 4});
    check(route(4).route == winner && route_duel_source(model) == source && read &&
              read->times_us.size() == 2,
          "a second start reads the same winner");
    Problem foreign = p;
    foreign.n       = 1024;
    keep_duel_result({foreign, 4}, {winner, {}});
    check(route_duel_source(model) == source, "another model's winners are not this one's source");
    set_route_duel(TuneMode::Retune, directory, "1.0");
    check(!duel_result({p, 4}), "retune reads no winner");
    keep_duel_result({p, 3}, {winner, {}});
    save_duel_results();
    next_start(directory, "1.0");
    check(duel_result({p, 3}) && !duel_result({p, 4}),
          "nor does the next start find one that retune did not time");

    // Past 8 tokens a winner answers for its whole tile, but only where the width's own menu has
    // it.
    set_route_duel(TuneMode::On, directory, "3.0");
    const auto edge = duel_menu_query(board, p, 16, 1, false, 0).routes;
    if (!edge.empty()) {
        keep_duel_result({p, 16}, {edge.back(), {}});
        for (int t = 9; t <= 16; ++t) {
            const auto own  = duel_menu_query(board, p, t, 1, false, 0).routes;
            const bool held = std::ranges::find(own, edge.back()) != own.end();
            check((route(t).evidence.source == "duel") == held,
                  "the winner of a tile answers the widths whose menu holds it");
        }
    }
    set_route_duel(TuneMode::Off, {}, "");

    // A board no race holds, at a width the fit is not carried to: without a duel the walk serves,
    // the menu starts with its route, and the ranking still fills it. A matrix of too little work
    // for the ring tile, whose rule leaves a wide call no menu (check_ring).
    spec.sms -= 8;
    const auto unseen = board_class(spec);
    const ScopedDeviceClass other(unseen);
    int t = 1;
    while (t <= 32 && relative_fit_carries(t)) ++t;
    if (t > 32 || relative_fit_holds(unseen)) return; // carried everywhere: no such call
    Problem q         = p;
    q.qtype           = QType::GGML_Q2_K;
    q.n               = 1024;
    q.k               = 2048;
    const auto longer = duel_menu_query(unseen, q, t, 1, false, 0);
    const auto walked = *route_answer_query(unseen, q.qtype, q.policy, q.epilogue, q.n, q.k, t);
    check(walked.evidence.source != "relative" && longer.routes.size() > 2 &&
              longer.routes.front() == walked.route && longer.lag >= 0,
          "a board the fit is not carried to duels the walk's route against the ranking's first");
}

// The ring tile, which the ranking has no inputs for: a duel times it at its first widths, where
// its rule names it and where it does not, and past eight tokens its rule needs none.
void check_ring(const std::filesystem::path& directory) {
    const auto board = board_class(raced_board());
    const ScopedDeviceClass scoped(board);
    const ops::ScopedRoutePolicy policy(RoutePolicy::Relative);
    const Problem p{QType::GGML_Q4_K, ops::LinearPolicy::AllowA8, 5120, 17408, Epilogue::Store};
    const auto menu = [&](int tokens) {
        return duel_menu_query(board, p, tokens, 1, false, 0).routes;
    };
    const Route ring{Family::RingMma, kRingA8};
    if (menu(4).size() < 2 || !has_features(board.features, route_requires(ring))) return;
    const auto held = [&](int tokens) {
        const auto routes = menu(tokens);
        return std::ranges::find(routes, ring) != routes.end();
    };
    check(!held(kRingMinTokens - 1) && held(kRingMinTokens) && held(8) && menu(12).empty(),
          "the ring tile is timed to eight tokens, and nothing is past them");
    // A format whose rule asks the tile's work at every width (ring_verify_by_work), and a matrix
    // of too little of it.
    Problem loose = p;
    loose.qtype   = QType::GGML_Q2_K;
    loose.n       = 1024;
    loose.k       = 2048;
    const auto by = duel_menu_query(board, loose, 6, 1, false, 0);
    check(by.unranked == (std::ranges::find(by.routes, ring) != by.routes.end()) &&
              !duel_menu_query(board, p, 6, 1, false, 0).unranked,
          "no rule and no score is behind it there, and the menu says so");
    // A matrix of too little work for the tile's CTAs (ring_verify_pays). To eight tokens its
    // rule names the tile all the same and a duel has the word; past them the ranking has the
    // call, and the tile is timed beside it unranked.
    Problem small  = p;
    small.n        = 1024;
    small.k        = 2048;
    const auto few = duel_menu_query(board, small, 8, 1, false, 0);
    const auto far = duel_menu_query(board, small, 12, 1, false, 0);
    check(!few.routes.empty() && few.routes.front() == ring && !few.unranked,
          "a small matrix keeps the tile to eight tokens");
    check(!far.routes.empty() && far.routes.front() != ring &&
              far.unranked == (std::ranges::find(far.routes, ring) != far.routes.end()),
          "and is ranked past them");
    // Where a companion reads the weights ahead of the calls the tile has it there too, its int8
    // activations and not those of 16 bits.
    for (const auto policy : {ops::LinearPolicy::AllowA8, ops::LinearPolicy::A16Only}) {
        small.policy     = policy;
        const auto tiled = [&] {
            const auto a = route_answer_query(board, small.qtype, policy, small.epilogue, small.n,
                                              small.k, 12);
            return a->route.family == Family::RingMma && a->evidence.source == "ring-verify-rule";
        };
        const bool alone = tiled();
        const ScopedFollowed followed(true);
        check(!alone && tiled() == (policy == ops::LinearPolicy::AllowA8),
              "the calls a companion follows are the int8 tile's");
        const ScopedFollowed other(false);
        check(!tiled(), "and no others");
    }
    const auto answer = [&] {
        return *route_answer_query(board, p.qtype, p.policy, p.epilogue, p.n, p.k, 6);
    };
    set_route_duel(TuneMode::On, directory, "ring");
    const auto routes = menu(6);
    check(routes.front() == answer().route, "the route of the call without a duel comes first");
    for (const Route winner : {ring, routes[routes.front() == ring ? 1 : 0]}) {
        keep_duel_result({p, 6}, {winner, {}});
        check(answer().route == winner && answer().evidence.source == "duel",
              "the winner takes the call, the tile's or from it");
    }
    set_route_duel(TuneMode::Off, {}, "");
}

// Beside a companion no duel is held on the ring tile. Where its rule gives it a call it keeps the
// call, and the rounds take it for all their other calls that can have it, or for none.
void check_rounds(const std::filesystem::path& directory) {
    const auto board = board_class(raced_board());
    const ScopedDeviceClass scoped(board);
    const ops::ScopedRoutePolicy policy(RoutePolicy::Relative);
    const Route ring{Family::RingMma, kRingA8};
    const auto matrix = [](std::int32_t rows) {
        return Problem{QType::GGML_Q4_K, ops::LinearPolicy::AllowA8, rows, 5120, Epilogue::Store};
    };
    const auto menu = [&](int tokens) {
        return duel_menu_query(board, matrix(17408), tokens, 1, false, 0).routes;
    };
    if (menu(4).size() < 2 || !has_features(board.features, route_requires(ring))) return;
    const auto on_tile = [&](std::int32_t rows, int tokens) {
        const Problem p = matrix(rows);
        const auto answer =
            *route_answer_query(board, p.qtype, p.policy, p.epilogue, p.n, p.k, tokens);
        return answer.route == ring && answer.evidence.source == "duel";
    };
    const auto round = [&](int sequences, std::initializer_list<std::int32_t> matrices) {
        TileRound r{.lanes = sequences, .asks = true};
        for (const auto rows : matrices) r.calls.push_back({{matrix(rows), sequences}, ring});
        return r;
    };
    const auto always = [](const TileRound&) { return true; };

    const auto contests = [&](int tokens) {
        const auto routes = menu(tokens);
        return std::ranges::find(routes, ring) != routes.end();
    };
    check(contests(4) && contests(8), "without a companion a duel sets the tile against others");
    next_start(directory, "1.0", true);
    check(!contests(4) && menu(4).size() > 1 && menu(8).empty(),
          "beside one none does, and none contests what the tile's rule gives it");

    // One and four sequences are timed: what the tile makes both quicker by is enough for a round
    // of one token, not for one of four. The rounds of two and three have no turn.
    std::array rounds{round(1, {17408, 1024}), round(4, {17408, 1024}), round(2, {17408}),
                      round(3, {17408, 2048})};
    rounds[2].asks = false;
    int timed      = 0;
    TileReport report;
    give_tiles(
        report, rounds, "m",
        [&](const TileRound& r) {
            const bool tile = on_tile(17408, r.lanes);
            check(tile == on_tile(1024, r.lanes) && tile == (timed++ % 2 == 1),
                  "a round is timed without the tile, then with it for all its calls");
            return tile ? 98.4 : 100.0;
        },
        [](const TileRound& r) { return r.lanes != 3; });
    check(timed == 4 && report.rounds == 2 && report.given == 3, "two rounds, both ways");
    const auto as_judged = [&] {
        return on_tile(17408, 1) && on_tile(1024, 1) && !on_tile(17408, 4) && !on_tile(1024, 4);
    };
    check(as_judged(), "the way that is quicker by enough stays");
    check(on_tile(17408, 2) && !on_tile(17408, 3),
          "a round without a turn takes the word on its matrix at the nearest width");
    check(!duel_result({matrix(2048), 3}), "of a matrix no round had there is no word");
    check(duel_result({matrix(1024), 4})->undueled() && !duel_result({matrix(1024), 1})->undueled(),
          "a duel may still time what the tile did not get");
    save_duel_results();
    next_start(directory, "1.0", true);
    check(as_judged(), "the next start reads the same");
    const auto lines = round_verdicts("m");
    check(lines.size() == 2 && round_verdicts("another").empty() &&
              lines[0] == "a round of 1 x 1 takes 98 us with the companion's tile for 3 calls, "
                          "100 without" &&
              lines[1].ends_with("for 3 calls, 100 without: it stays without"),
          "and can say why");

    // A start records a call its shape's own kernel ran with that kernel, and once the kernel lost
    // it as one of the generic path. The verdict holds for either, and so does an earlier winner.
    const auto one_call = [&](std::int32_t rows, bool own) {
        return std::array{TileRound{.asks = true, .calls = {{{matrix(rows), 1, own}, ring}}}};
    };
    const auto took   = [](double us) { return [us](const TileRound&) { return us; }; };
    const auto halves = [&](const TileRound& r) {
        return on_tile(r.calls[0].call.problem.n, 1) ? 50.0 : 100.0;
    };
    give_tiles(report, one_call(8192, true), "m", halves, always);
    check(on_tile(8192, 1) && !one_call(8192, false)[0].open(),
          "the tile takes a call from its shape's own kernel, and the next start knows it");
    const Route winner = menu(1).back();
    keep_duel_result({matrix(6144), 1, true}, {winner, {{route_name(winner), 7.5}}});
    check(one_call(6144, false)[0].open(), "no round has judged what a duel took from it");
    give_tiles(report, one_call(6144, false), "m", took(100), always);
    check(!one_call(6144, false)[0].open() && answering_duel({matrix(6144), 1})->route == winner,
          "where the tile does not help the duel's winner stays");

    // A timing that fails leaves the calls as they were, those a duel had timed too.
    const std::array failing{round(1, {2048, 4096})};
    keep_duel_result({matrix(4096), 1}, {std::nullopt, {{std::string(kOwnKernel), 7.5}}});
    bool threw = false;
    try {
        give_tiles(
            report, failing, "m",
            [&](const TileRound&) {
                if (on_tile(2048, 1)) throw std::runtime_error("no memory");
                return 100.0;
            },
            always);
    } catch (const std::runtime_error&) { threw = true; }
    const auto timed_before = duel_result({matrix(4096), 1});
    check(threw && !duel_result({matrix(2048), 1}) && timed_before && !timed_before->round &&
              timed_before->times_us.size() == 1,
          "a round that fails changes nothing");
    set_route_duel(TuneMode::Off, {}, "");
}

// A call an op has a kernel of its own for: the routes have to beat that kernel, and only a route
// that did takes the call from it.
void check_own(const std::filesystem::path& directory) {
    const auto board = board_class(raced_board());
    const ScopedDeviceClass scoped(board);
    const ops::ScopedRoutePolicy policy(RoutePolicy::Relative);
    const Problem p{QType::Q8_G32_FP16, ops::LinearPolicy::A16Only, 2048, 4096, Epilogue::Store};
    const auto menu = duel_menu_query(board, p, 4, 1, false, 0).routes;
    if (menu.size() < 2) return; // no ranked menu on this build (check_calls says so)
    // The weight's description; nothing reads its bytes.
    const std::uint64_t shape[2] = {2048, 4096};
    WeightParent parent;
    parent.data     = reinterpret_cast<const std::byte*>(std::uintptr_t{1} << 32);
    parent.geometry = weight_geometry(p.qtype, default_weight_layout(p.qtype), shape);
    WeightView view;
    view.shape          = {shape[0], shape[1]};
    view.parts          = {WeightRegion{&parent, 0, shape[0] * shape[1]}};
    const Weight weight = native_weight(view, 0.0F);
    const auto taken    = [&] { return dueled_over_own(resolve_ask(4, false), p, weight); };
    const auto winner   = [&] { return dueled_route(resolve_ask(4, false), p, weight); };

    next_start(directory, "1.0");
    keep_duel_result({p, 4}, {menu.back(), {}});
    check(!taken() && winner() == menu.back(),
          "a duel its shape's own kernel had no part in moves no call off it");
    save_duel_results();
    next_start(directory, "2.0");
    keep_duel_result({p, 4, true}, {std::nullopt, {{std::string(kOwnKernel), 7.5}}});
    check(!taken() && !answering_duel({p, 4}), "a kernel no route beat keeps its call");
    save_duel_results();
    next_start(directory, "2.0");
    const auto read = duel_result({p, 4, true});
    check(read && !read->route && read->times_us.size() == 1 && !taken() && !duel_result({p, 4}),
          "the file says so to the next start");

    next_start(directory, "3.0");
    keep_duel_result({p, 4, true}, {menu.back(), {}});
    check(taken() && winner() == menu.back(), "a route that beat it takes the call, and serves it");
    check(answering_duel({p, 4}) && !answering_duel({p, 5}),
          "and the next start, which finds the call on the generic path, does not time it again");
    set_route_duel(TuneMode::Off, {}, "");
    check(!taken(), "nothing takes it while the duel is off");
}

// A gate and an up weight of one activation. One launch does the work of their two calls where each
// half alone would run on that launch's kernel by its own answer or by the evidence walk's: what
// else is quicker for a half alone does not part them, but the tile beside a companion does.
void check_pairs(const std::filesystem::path& directory) {
    const auto board = board_class(raced_board());
    const ScopedDeviceClass scoped(board);
    constexpr std::int32_t kRows = 17408, kValues = 5120;
    constexpr std::array kFormats{
        QType::GGML_Q2_K,   QType::GGML_Q3_K,   QType::GGML_Q4_K,    QType::GGML_Q5_K,
        QType::GGML_Q6_K,   QType::GGML_IQ1_S,  QType::GGML_IQ1_M,   QType::GGML_IQ2_XXS,
        QType::GGML_IQ2_XS, QType::GGML_IQ2_S,  QType::GGML_IQ3_XXS, QType::GGML_IQ3_S,
        QType::GGML_IQ4_XS, QType::GGML_IQ4_NL, QType::GGML_Q4_0,    QType::GGML_Q5_0};
    // Descriptions: nothing reads the bytes.
    void* const data = reinterpret_cast<void*>(std::uintptr_t{1} << 32);
    std::vector<Weight> weights;
    for (const QType q : kFormats) {
        const std::uint64_t shape[2] = {kRows, kValues};
        WeightParent parent;
        parent.data     = static_cast<const std::byte*>(data);
        parent.geometry = weight_geometry(q, default_weight_layout(q), shape);
        WeightView view;
        view.shape = {shape[0], shape[1]};
        view.parts = {WeightRegion{&parent, 0, shape[0] * shape[1]}};
        weights.push_back(native_weight(view, 0.0F));
    }
    const auto weight = [&](QType q) -> const Weight& {
        return weights[static_cast<std::size_t>(std::ranges::find(kFormats, q) - kFormats.begin())];
    };
    const auto laid = [&](std::int32_t tokens) {
        return CallLayout{.ldx = kValues, .tokens = tokens, .rows = kRows};
    };
    const auto alone = [&](const Weight& w, std::int32_t tokens) {
        const Problem p{w.qtype, ops::LinearPolicy::AllowA8, kRows, kValues, Epilogue::Store};
        CallLayout call     = laid(tokens);
        call.workspace_free = workspace_capacity_bytes(p, &w, tokens, tokens);
        return launch_answer(p, w, ops::prefill_routes_active(), call).executed.family;
    };
    const auto runs = [&](Family family, const Weight& gate, const Weight& up,
                          std::int32_t tokens) {
        const auto half = [](const Weight& w) {
            return PairHalf{&w, ops::LinearPolicy::AllowA8, 0};
        };
        return gated_pair_launches(family, half(gate), half(up), ops::prefill_routes_active(),
                                   laid(tokens))
            .has_value();
    };
    int pairs            = 0;
    const auto as_halves = [&](RoutePolicy policy, std::int32_t tokens) {
        std::vector<std::array<Family, 2>> answers; // of each half alone: its own, the walk's
        for (const Weight& w : weights) {
            const ops::ScopedRoutePolicy walk(
                policy == RoutePolicy::Relative ? RoutePolicy::Evidence : policy);
            const Family walked = alone(w, tokens);
            const ops::ScopedRoutePolicy own(policy);
            answers.push_back({alone(w, tokens), walked});
        }
        const ops::ScopedRoutePolicy own(policy);
        for (std::size_t g = 0; g < weights.size(); ++g) {
            for (std::size_t u = 0; u < weights.size(); ++u) {
                for (const Family family : {Family::GgmlVec, Family::GgmlMmq}) {
                    const auto takes = [&](std::size_t half) {
                        return std::ranges::find(answers[half], family) != answers[half].end();
                    };
                    const bool both = takes(g) && takes(u);
                    pairs += both;
                    if (runs(family, weights[g], weights[u], tokens) == both) continue;
                    check(false, "a pair of " + std::string(qtype_name(kFormats[g])) + " and " +
                                     std::string(qtype_name(kFormats[u])) + " at " +
                                     std::to_string(tokens) + " tokens where both halves take it");
                }
            }
        }
    };
    for (const auto policy : {RoutePolicy::Relative, RoutePolicy::Evidence, RoutePolicy::Legacy}) {
        for (const int lanes : {1, 2, 3, 4}) {
            const ops::ScopedRoundLanes round(lanes);
            for (std::int32_t tokens = lanes; tokens <= 16; tokens += lanes)
                as_halves(policy, tokens);
        }
        const ops::ScopedPrefillRoutes prompt(true);
        for (const std::int32_t tokens : {8, 64, 512, 2048}) as_halves(policy, tokens);
    }
    check(pairs > 0, "and some of them are taken");

    // What a duel found for a half alone leaves the pair together; what a start's rounds gave the
    // half, with the pairs in them, they gave the pair.
    const ops::ScopedRoutePolicy policy(RoutePolicy::Relative);
    const ops::ScopedRoundLanes round(4);
    const Weight &gate = weight(QType::GGML_IQ3_XXS), &up = weight(QType::GGML_IQ4_XS);
    const auto call = [&](const Weight& w) {
        return DuelCall{{w.qtype, ops::LinearPolicy::AllowA8, kRows, kValues, Epilogue::Store}, 4};
    };
    const auto paired = [&] { return runs(Family::GgmlVec, gate, up, 4); };
    check(paired(), "four tokens of two codebook formats run as a pair");
    const auto menu = duel_menu_query(board, call(up).problem, 4, 4, false, 0).routes;
    next_start(directory, "pairs");
    for (const Route& route : menu) {
        keep_duel_result(call(up), {route, {}});
        check(paired(), "and with " + route_name(route) + " quicker for one half alone");
    }
    const Route ring{Family::RingMma, kRingA8};
    if (has_features(board.features, route_requires(ring)) && !menu.empty()) {
        next_start(directory, "pairs", true);
        keep_duel_result(call(up),
                         {ring, {}, RoundVerdict{.model = "m", .lanes = 4, .tile = true}});
        check(alone(up, 4) == Family::RingMma, "a round's tile has the half");
        check(!paired() && !runs(Family::GgmlVec, up, gate, 4), "and with it the pair");
    }
    set_route_duel(TuneMode::Off, {}, "");
}

} // namespace

int main(int argc, char** argv) {
    const std::filesystem::path directory = argc > 1 ? argv[1] : "route_duel_test";
    std::filesystem::remove_all(directory);
    check_duel();
    check_busy();
    check_order();
    check_width();
    check_calls(directory);
    std::filesystem::remove_all(directory);
    check_ring(directory);
    std::filesystem::remove_all(directory);
    check_rounds(directory);
    std::filesystem::remove_all(directory);
    check_own(directory);
    std::filesystem::remove_all(directory);
    check_pairs(directory);
    std::filesystem::remove_all(directory);
    check_file(directory);
    std::filesystem::remove_all(directory);
    if (failures == 0) std::cout << "route duel: ok\n";
    return failures == 0 ? 0 : 1;
}
