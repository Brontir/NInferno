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

// What a duel is worth to the start's budget, before any timing.
struct DuelBid {
    std::int32_t width = 0;     // DuelCall::width
    double round_us  = 0;     // what the call takes of the model's rounds: its launches x its time
    double timing_us = 0;     // what its duel takes
    float gap        = 0;     // DuelMenu::gap
    float lag        = 0;     // DuelMenu::lag
    bool unranked    = false; // DuelMenu::unranked: no score says where the ring tile lies
    bool own         = false; // DuelCall::own: nor where the call's own kernel does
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

// A round of a model, timed with the kernels its calls have and with the companion's tile for all
// of them that can take it (give_tiles).
struct RoundVerdict {
    std::string model;         // whose round: the artifact's source identity
    int lanes = 0, tokens = 0; // its sequences, and the tokens of each
    double without_us = 0, with_us = 0;
    bool tile = false; // it stays
};

// The route a call takes, none where it keeps the kernel it has without a duel, and what decided:
// the time of a launch of each kernel, or the round.
struct DuelResult {
    std::optional<Route> route;
    std::vector<std::pair<std::string, double>> times_us; // by route_name, or "own"
    std::optional<RoundVerdict> round;

    // Whether a duel may still time the call: the rounds only kept the tile off it.
    [[nodiscard]] bool undueled() const { return round && !round->tile && times_us.empty(); }
};

// Turns the duel on for the calling thread's device: `directory` holds the file ("": NInferno's
// cache directory), `driver` names the display driver, and `companion` says whether the round
// graphs run beside one (rounds_tile). A result belongs to the board, its driver, the build's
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
// their other calls that can have it, or for none.

// The tile of a call that is for the rounds to decide.
[[nodiscard]] std::optional<Route> rounds_tile(const Ask& ask, const Problem& problem,
                                               const Weight& weight);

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
    int rounds     = 0; // timed
    int given      = 0; // calls that took the tile
    double seconds = 0; // with the Program that ran the rounds
    std::string error;  // what ended the timing, if anything did
};

// Times the open rounds that ask, in their order, without the tile and with it: `us` runs one with
// the kernels its calls have then, and `time_for` says whether there is time for both. It stays
// where it makes the round quicker. A call no timed round has takes the word on its matrix at the
// nearest width. `model`: RoundVerdict.
void give_tiles(TileReport& report, std::span<const TileRound> rounds, std::string_view model,
                const std::function<double(const TileRound&)>& us,
                const std::function<bool(const TileRound&)>& time_for);

// What the rounds of `model` said, a sentence each.
[[nodiscard]] std::vector<std::string> round_verdicts(std::string_view model);

// The winners of a model's calls as the decision fingerprint names them: "none", or their count
// and sha256. The file holds those of every model the board has run.
[[nodiscard]] std::string route_duel_source(std::span<const SeenProblem> calls);

// The winner a call takes, or the tile of the rounds: nullopt where neither has a word on it, where
// the winner is not one of the routes this very width would have been dueled on, and where a round
// keeps the walk's matrix kernel (round_keeps_matrix).
[[nodiscard]] std::optional<Route> dueled_route(const Ask& ask, const Problem& problem,
                                                const Weight& weight);
// Whether that winner beat the own kernel of the weight's shape, which then leaves the call to it.
[[nodiscard]] bool dueled_over_own(const Ask& ask, const Problem& problem, const Weight& weight);
// Whether the own kernel won: a duel timed it, and no route beat it.
[[nodiscard]] bool own_won_duel(const Ask& ask, const Problem& problem);

} // namespace ninferno::ops::detail::generic
