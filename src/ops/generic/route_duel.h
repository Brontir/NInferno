#pragma once

// The duel (--start-timing): the few routes the relative ranking puts first for a call of the
// loaded model, timed against each other on this board and on the model's own weights, and the
// winner kept in a file for the starts after it. The ranking orders the routes of boards and
// shapes no race has seen; what it gets wrong there is mostly the order of its first few, which
// lie a few percent apart (docs/maintainer/route-regret.md, "The duel"). A board the ranking's
// fit has races of duels them too: with the ranking alone an RTX 3090 served one request of
// Qwen3.8-27B 1.3 % slower than with the duels of every call.
//
// And the rounds' word on the tile of a board with a companion (--round-tiles, below), which is
// no duel: a round is timed whole, with the tile for all its calls and without it, and its
// verdicts have a file of their own.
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
#include <functional>
#include <map>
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
// the ranking's first ones and the evidence walk's. `gap`: the score of the ranking's second route
// over its first; `lag`: that of `routes[0]` over it, where the walk's route serves. The winner has
// to beat `routes[0]`, or the own kernel of the weight's shape where that one runs the call
// (DuelCall::own). Without another kernel to beat it there is nothing to time. To eight tokens the
// ring tile is one of them wherever it can run the call, however far back it scores.
struct DuelMenu {
    std::vector<Route> routes;
    float gap = 0;
    float lag = 0;
};

[[nodiscard]] DuelMenu duel_menu(const Ask& ask, const Problem& problem, const Weight& weight);

// Whether `menu`, the call's, has the ring tile to beat its first route, and the tile's price, as a
// round runs the call, is near the cheapest other route's (kTileNear). It prices every route: for
// the start that weighs a duel, not for the dispatch, which asks for the menu at every launch.
[[nodiscard]] bool tile_near(const Ask& ask, const Problem& problem, const Weight& weight,
                             const DuelMenu& menu);

// The identity of the kernels a duel of this build times: the relative fit's
// (relative_kernel_digest) and the ring tile's, which that one leaves out, since no race of a fit
// timed the tile. The winners are kept under it.
[[nodiscard]] std::string_view duel_kernel_digest();

// One call's duel, without a clock: the caller times a row of launches of each route turn()
// names, in that order, beside a row of the filler that stands between them, and hands the times
// back. Whatever else the board does meanwhile, a desktop's frames or another program's kernels,
// only lengthens a row, so a route's time is that of its fastest row. A route far behind after two
// turns is timed no more, but for the first, which the others have to beat.
class Duel {
public:
    explicit Duel(std::size_t routes) : rows_(routes + 1) {}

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

    [[nodiscard]] std::vector<std::size_t> close() const; // still timed

    std::vector<std::vector<double>> rows_; // a route's, and the filler's last
};

// Whether other work took so much of the board during `rows` timed rows, of which it lengthened
// `lengthened`, that the winners are not to be trusted.
[[nodiscard]] bool board_busy(int rows, int lengthened);

// Whether a board left its pace (Pace, below) in so many of a start's `duels`, `unpaced` of them,
// that the others are not to be trusted either. Beside another program's copies that took half of
// an RTX 2080 Ti's time, 14 to 18 of a start's 21 duels lost the pace and the three or four that
// kept one were timed 1.4 to 1.9 times too long, one route more than another: the pace they kept
// was the other program's. The same board, hot, lost the pace in two of 21 at most.
[[nodiscard]] bool board_unpaced(int duels, int unpaced);

// The pace of a board while a start times on it: what a fixed row of the timer's own takes
// (round_timer.h), without a clock. A board changes its pace by itself, and a row timed meanwhile
// says nothing of its kernel. An RTX 2080 Ti runs every row 14 % shorter from the 36th
// millisecond of work on. Hot from the minute of measures that a model's first start takes, one
// fell into its hardware's thermal slowdown (the driver's count of it rose by 0.2 to 0.3 s a
// start) for 3 to 50 ms at a time, through a quarter of a duel's rows: each 1.5 times longer, one
// kernel more than another. And one that has had little to do runs at the clocks it idles at
// (woke_since, below). A route's fastest row mends none of them: the stretches outlast every turn
// of a call, or take the same route's row in two. The timer waits for a settled pace before it
// times, counts a turn whose rows each lie between two of its own that kept the pace, and waits
// behind any other for the pace to come back.
class Pace {
public:
    // Before a wait. `back`: for the pace the board had, which a turn left; the wait is over as
    // soon as a few rows in a row keep it again.
    void wait(bool back = false);

    // A time of the fixed row, `ms` after the wait began. True once the wait is over: the pace is
    // back, or the rows of the last 50 ms lie level, at the pace the board has now.
    bool add(double ms, double us);

    // Ends a wait that was not over in time: the last rows are the pace.
    void take_last();

    [[nodiscard]] bool settled() const noexcept { return us_ > 0; }

    [[nodiscard]] double us() const noexcept { return us_; }

    // Whether a row of `us` keeps the settled pace, within what a quiet board's clocks move it by.
    // One that does moves the pace a little.
    [[nodiscard]] bool keeps(double us);

    // The paces that took the place of another one off them: what was timed before such a change
    // and what was timed behind it do not compare.
    [[nodiscard]] int moved() const noexcept { return moved_; }

private:
    struct Row {
        double ms, us;
    };

    [[nodiscard]] double level(std::size_t from, std::size_t to) const; // the median of rows_'s
    void take(double us);

    std::vector<Row> rows_; // of this wait
    double us_ = 0;
    bool back_ = false; // the wait is for the pace to come back
    int kept_  = 0;     // the rows in a row that kept it
    int moved_ = 0;
};

// Whether a board timed at the pace `then_us` was still on its way to its work, by the pace
// `now_us` it has since: faster by more than a row may lie off a settled pace. A board lowers its
// clocks while it has little to do, and a start leaves it little between its warm-up and its
// duels wherever the host is slow or busy. An RTX 2080 Ti is at 0.71 of its top clock after 1.6 to
// 2 s without work, or with work for a twelfth of the time, and stays there through the first 150
// to 250 ms of the work that follows, its pace level all the while: register arithmetic takes
// 1.40 times as long, a read of memory 1.01, the timer's row 1.24. So the kernels that wait for
// their arithmetic lose to those that wait for the memory: of five starts beside a busy host
// (a load average of 16) four timed their largest calls so, and a SwiGLU call of four tokens took
// the register MMA, 4.5 % slower at the board's working clocks than the kernel it has there. What
// a start timed at such a pace it times again (route_duel_run.h, hold_duels).
[[nodiscard]] bool woke_since(double then_us, double now_us);

// What a duel is worth to the start's budget, before any timing.
struct DuelBid {
    std::int32_t width = 0;     // DuelCall::width
    double round_us  = 0;     // what the call takes of the model's rounds: its launches x its time
    double timing_us = 0;     // what its duel takes
    float gap        = 0;     // DuelMenu::gap
    float lag        = 0;     // DuelMenu::lag
    bool own           = false; // DuelCall::own: no score says where the call's own kernel lies
    bool tile          = false; // tile_near: nor do the scores say it of the ring tile
};

// The calls worth a duel, in the order the budget is spent in: the most time expected back for a
// microsecond of timing first. Those left out would together save next to nothing of the rounds of
// their width, whose dense calls take `rounds_us` of it, or of an even share of all the rounds
// where that is more: a width that few rounds run is not worth the start's time.
[[nodiscard]] std::vector<std::size_t> duel_order(std::span<const DuelBid> bids,
                                                  const std::map<std::int32_t, double>& rounds_us);

// The call a result is kept for: its problem at a duel_width. `own`: the call of an op with kernels
// of its own for the weight's shape, which the shape's kernel runs without a duel
// (registered_claim.h) and which the routes then have to beat.
struct DuelCall {
    Problem problem;
    std::int32_t width = 0;
    bool own           = false;
};

// The route a call takes, none where it keeps the kernel it has without a duel, and what decided:
// the time of a launch of each kernel.
struct DuelResult {
    std::optional<Route> route;
    std::vector<std::pair<std::string, double>> times_us; // by route_name, or "own"
};

// What a start tells of the calling thread's device.
struct DuelSetup {
    TuneMode timing = TuneMode::Off;    // --start-timing: On, the winners serve and the start may
                                        // hold duels; Retune, after forgetting the device's
    RoundTiles tiles = RoundTiles::Off; // how its rounds give the tile (--round-tiles)
    bool companion   = false;           // its round graphs run beside one (core/weight_walk.h)
};

// Sets the duels and the rounds' tile up for the calling thread's device: `directory` holds their
// files, route_duel.json and round_tiles.json ("": NInferno's cache directory), and `driver` names
// the display driver. A winner and a verdict belong to the board, its driver, the build's
// projection kernels and `companion`; those of the files are added to what the process has.
// Under TuneMode::Off no winner serves, and without a companion or RoundTiles::Auto no verdict
// does. What the device had and no longer takes is dropped, and under TuneMode::Retune all it
// had: the start times its calls and rounds again. Another device's stays as its own start left
// it, each device of a process being set up by itself.
void set_route_duel(const DuelSetup& setup, const std::filesystem::path& directory,
                    std::string_view driver);
// Whether the round graphs of the calling thread's device run beside a companion, as told there.
[[nodiscard]] bool beside_companion();
// Whether that companion follows the calls of `route`: the ring tile's int8 ones. What such a call
// is worth the rounds say (rounds_tile), no call timed alone.
[[nodiscard]] bool followed_by_companion(Route route);
// How its rounds give the tile: Off without a companion.
[[nodiscard]] RoundTiles round_tiles();
[[nodiscard]] std::optional<DuelResult> duel_result(const DuelCall& call);
// The one that decides a call launched now: for a call of the generic path also that of the duel in
// which a route took it from its shape's own kernel.
[[nodiscard]] std::optional<DuelResult> answering_duel(const DuelCall& call);
void keep_duel_result(const DuelCall& call, DuelResult result);
void forget_duel_result(const DuelCall& call);
// Adds what the process has to the file, beside what other processes left there. Throws where it
// cannot be written.
void save_duel_results();

// On a board whose rounds run beside a companion (core/weight_walk.h) the int8 ring tile is no
// matter of one call. The companion reads the tile's next weight while the light kernels of a round
// run, and the kernels it does not follow wait for its places on more than half of the SMs. So it
// pays where it follows the large calls of a round all, and loses where it follows a few, and the
// row of one call shows neither. To eight tokens, then, no duel sets the tile against another
// kernel there: where its rule gives it a call it keeps the call, and the rounds take it for all
// their other calls that can have it, or for none (--round-tiles: Auto by their timed verdicts,
// On for every round, Off for none). The fit's own boards time their rounds too: the ranking was
// fitted to calls, and a round's sum of them is another matter there as well.

// The tile of a call that is for the rounds to decide.
[[nodiscard]] std::optional<Route> rounds_tile(const Ask& ask, const Problem& problem,
                                               const Weight& weight);
// That tile where the rounds gave it to the call: as the generic path has it, or over its shape's
// own kernel (`own`).
[[nodiscard]] std::optional<Route> given_tile(const Ask& ask, const Problem& problem,
                                              const Weight& weight, bool own = false);

// A round of a model, timed with the kernels its calls have and with the companion's tile for all
// of them that can take it (give_tiles).
struct RoundVerdict {
    std::string model;         // whose round: the artifact's source identity
    int lanes = 0, tokens = 0; // its sequences, and the tokens of each
    double without_us = 0, with_us = 0;
    bool tile = false; // it stays
};

// A kind of round of a model, with its calls for the rounds to decide.
struct TileRound {
    struct Call {
        DuelCall call;
        Route tile;
    };

    int lanes = 1, tokens = 1; // its sequences, and the tokens of each
    double reads_us = 0;       // of its dense calls' weights, less than the round takes
    double worth_us = 0;       // what the tile may save of it, by how often a model runs it
    bool asks       = false;   // worth timing
    std::vector<Call> calls;

    [[nodiscard]] bool open() const; // one of its calls has no verdict yet
};

struct TileReport {
    int rounds     = 0;    // timed
    int given      = 0;    // calls that took the tile
    int on_tile    = 0;    // calls of the rounds that have it, from this start or an earlier one
    double seconds = 0;    // with the Program that ran the rounds
    std::string error;     // what ended the timing, if anything did
    std::string unwritten; // why the verdicts serve this start alone, where the file took none

    [[nodiscard]] std::string text() const; // a line of the start's log, empty with nothing to say
};

// Times the open rounds that ask, in their order, without the tile and with it: `us` runs one with
// the kernels its calls have then, and `time_for` says whether there is time for both. It stays
// where it makes the round quicker. A call no timed round has takes the word on its matrix at the
// nearest width. `model`: RoundVerdict.
void give_tiles(TileReport& report, std::span<const TileRound> rounds, std::string_view model,
                const std::function<double(const TileRound&)>& us,
                const std::function<bool(const TileRound&)>& time_for);

// Counts the calls of `rounds` that have the tile (TileReport::on_tile), and writes the verdicts
// where the start timed a round (save_round_tiles; TileReport::unwritten where it cannot).
void close_tiles(TileReport& report, std::span<const TileRound> rounds);
// Adds the verdicts the process has to the file, beside what other processes left there. Throws
// where it cannot be written.
void save_round_tiles();

// What the rounds of `model` said, a sentence each.
[[nodiscard]] std::vector<std::string> round_verdicts(std::string_view model);

// The winners of a model's calls as the decision fingerprint names them: "none", or their count
// and sha256. The file holds those of every model the board has run.
[[nodiscard]] std::string route_duel_source(std::span<const SeenProblem> calls);
// And the rounds' verdicts on them, likewise.
[[nodiscard]] std::string round_tiles_source(std::span<const SeenProblem> calls);

// The tile of the rounds where they gave it to the call, else the winner it takes: nullopt where
// neither has a word on it, where
// the winner is not one of the routes this very width would have been dueled on, and where a round
// keeps the walk's matrix kernel (round_keeps_matrix).
[[nodiscard]] std::optional<Route> dueled_route(const Ask& ask, const Problem& problem,
                                                const Weight& weight);
// Whether that winner beat the own kernel of the weight's shape, which then leaves the call to it.
[[nodiscard]] bool dueled_over_own(const Ask& ask, const Problem& problem, const Weight& weight);
// Whether the own kernel won: a duel timed it, and no route beat it.
[[nodiscard]] bool own_won_duel(const Ask& ask, const Problem& problem);

} // namespace ninferno::ops::detail::generic
