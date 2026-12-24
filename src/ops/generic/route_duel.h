#pragma once

// The duel (--start-timing): the few routes the relative ranking puts first for a call of the
// loaded model, timed against each other on this board and on the model's own weights, and the
// winner kept in a file for the starts after it. The ranking orders the routes of boards and
// shapes no race has seen; what it gets wrong there is mostly the order of its first few, which
// lie a few percent apart (docs/maintainer/route-regret.md, "The duel").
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

// The name of a shape's own kernel beside the routes'.
inline constexpr std::string_view kOwnKernel = "own";

// The routes a duel of one call times: first the one the generic path takes without a duel, then
// the ranking's first ones, the evidence walk's, and the ring tile where it can run the call.
// `gap`: the score of the ranking's second route over its first; `lag`: that of `routes[0]` over
// it, where the walk's route serves; `unranked`: the ring tile is among them with no rule behind
// it. The winner has to beat `routes[0]`, or the own kernel of the weight's shape where that one
// runs the call (DuelCall::own). Without another kernel to beat it there is nothing to time.
struct DuelMenu {
    std::vector<Route> routes;
    float gap     = 0;
    float lag     = 0;
    bool unranked = false;
};

[[nodiscard]] DuelMenu duel_menu(const Ask& ask, const Problem& problem, const Weight& weight);

// The identity of the kernels a duel of this build times: the relative fit's
// (relative_kernel_digest) and the ring tile's, which that one leaves out, since no race of a fit
// timed the tile. The winners are kept under it.
[[nodiscard]] std::string_view duel_kernel_digest();

// A graph's companion (core/weight_walk.h) reads the weight of the ring tile's next call while the
// light kernels of a round run. A duel times a call after another and sees nothing of that: a call
// of `us` there takes this much less in a round, where its route is one the companion helps.
[[nodiscard]] bool helped_by_companion(Route route);
[[nodiscard]] double companion_us(double us);

// One call's duel, without a clock: the caller times a row of launches of each route turn()
// names, in that order, beside a row of the filler that stands between them, and hands the times
// back. Whatever else the board does meanwhile, a desktop's frames or another program's kernels,
// only lengthens a row, so a route's time is that of its fastest row. A route far behind after two
// turns is timed no more, but for the first, which the others have to beat.
class Duel {
public:
    explicit Duel(std::size_t routes) : rows_(routes + 1) {}

    // Counts what a companion takes off each of the `launches` in a row of `route` (companion_us).
    void beside_companion(std::size_t route, int launches) {
        helped_   = route;
        launches_ = launches;
    }

    [[nodiscard]] std::vector<std::size_t> turn() const; // empty: the duel is over

    // The times of a turn's rows: the filler's, then the routes' in the order turn() gave.
    void add(std::span<const std::size_t> routes, std::span<const double> us);

    // The rows of another duel between the same routes.
    void add(const Duel& other);

    [[nodiscard]] std::size_t winner() const;
    [[nodiscard]] double row_us(std::size_t route) const; // without the filler

    // The rows so far, and those of them that other work on the board lengthened.
    [[nodiscard]] int rows() const;
    [[nodiscard]] int lengthened() const;
    // Whether every route's row outlasts the filler's. Where one does not, other work lengthened
    // the filler in every turn, and the times mean nothing.
    [[nodiscard]] bool sound() const;

private:
    [[nodiscard]] std::size_t turns() const { return rows_.back().size(); }

    [[nodiscard]] std::vector<std::size_t> close() const;   // still timed
    [[nodiscard]] double round_us(std::size_t route) const; // the row's calls in a round

    std::vector<std::vector<double>> rows_; // a route's, and the filler's last
    std::optional<std::size_t> helped_;     // beside_companion
    int launches_ = 0;
};

// Whether other work took so much of the board during `rows` timed rows, of which it lengthened
// `lengthened`, that the winners are not to be trusted.
[[nodiscard]] bool board_busy(int rows, int lengthened);

// What a duel is worth to the start's budget, before any timing.
struct DuelBid {
    double round_us  = 0;     // what the call takes of the model's rounds: its launches x its time
    double timing_us = 0;     // what its duel takes
    float gap        = 0;     // DuelMenu::gap
    float lag        = 0;     // DuelMenu::lag
    bool unranked    = false; // DuelMenu::unranked: no score says where the ring tile lies
    bool own         = false; // DuelCall::own: nor where the call's own kernel does
};

// The calls worth a duel, in the order the budget is spent in: the most time expected back for a
// microsecond of timing first, until all that are left would save next to nothing of the rounds,
// whose dense calls take `rounds_us` together.
[[nodiscard]] std::vector<std::size_t> duel_order(std::span<const DuelBid> bids, double rounds_us);

// The call a result is kept for: its problem at a duel_width. `own`: the call of an op with kernels
// of its own for the weight's shape, which the shape's kernel runs without a duel
// (registered_claim.h) and which the routes then have to beat.
struct DuelCall {
    Problem problem;
    std::int32_t width = 0;
    bool own           = false;
};

// Its winner, none where the shape's own kernel stays, and what a launch of each kernel took.
struct DuelResult {
    std::optional<Route> route;
    std::vector<std::pair<std::string, double>> times_us; // by route_name, or "own"
};

// Turns the duel on for the calling thread's device: `directory` holds the file ("": NInferno's
// cache directory), `driver` names the display driver, and `companion` says whether the round
// graphs run beside one (companion_us). A result belongs to the board, its driver, the build's
// projection kernels and `companion`; TuneMode::On adds those of the file to what the process has,
// Retune forgets both, Off all.
void set_route_duel(TuneMode mode, const std::filesystem::path& directory, std::string_view driver,
                    bool companion = false);
// Whether the round graphs of the calling thread's device run beside a companion, as told there.
[[nodiscard]] bool duels_for_companion();
[[nodiscard]] std::optional<DuelResult> duel_result(const DuelCall& call);
// The one that decides a call launched now: for a call of the generic path also that of the duel in
// which a route took it from its shape's own kernel.
[[nodiscard]] std::optional<DuelResult> answering_duel(const DuelCall& call);
void keep_duel_result(const DuelCall& call, DuelResult result);
// Adds what the process has to the file, beside what other processes left there. Throws where it
// cannot be written.
void save_duel_results();
// The winners of a model's calls as the decision fingerprint names them: "none", or their count
// and sha256. The file holds those of every model the board has run.
[[nodiscard]] std::string route_duel_source(std::span<const SeenProblem> calls);

// The winner a call takes: nullopt where no duel was held, where the winner is not one of the
// routes this very width would have been dueled on, and where a round keeps the walk's matrix
// kernel (round_keeps_matrix).
[[nodiscard]] std::optional<Route> dueled_route(const Ask& ask, const Problem& problem,
                                                const Weight& weight);
// Whether that winner beat the own kernel of the weight's shape, which then leaves the call to it.
[[nodiscard]] bool dueled_over_own(const Ask& ask, const Problem& problem, const Weight& weight);

} // namespace ninferno::ops::detail::generic
