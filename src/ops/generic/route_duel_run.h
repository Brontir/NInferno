#pragma once

// A start's duels and its rounds' word on the tile (route_duel.h), with a device: the dense calls
// its round graphs launch are recorded while a Program captures them. Beside a companion the
// kinds of round no earlier start has settled are replayed with the tile and without it, and the
// calls no earlier start has settled are timed on the model's own weights (round_timer.h), both
// before the served Program captures its graphs.

#include "ops/generic/generic_gemm.h"
#include "ops/generic/round_timer.h"
#include "ops/generic/route_duel.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::ops::detail::generic {

// A dense call of a decode or verify round, with the weights of its first layers.
struct RecordedCall : TimedCall {
    int lanes    = 1; // the sequences of the round
    int launches = 0; // over every graph recorded
    int paired   = 0; // of them, those another call's launch did the work of
};

// Records the calls the calling thread captures into graphs while it lives. One a thread at a time.
class DenseCallRecorder {
public:
    // A graph's calls: which of calls(), and how often it launches them.
    struct Graph {
        unsigned long long capture = 0;
        int lanes = 1, tokens = 1; // its sequences, and the tokens of each (ops::round_tokens)
        std::map<std::size_t, int> launches;
    };

    DenseCallRecorder();
    ~DenseCallRecorder();
    DenseCallRecorder(const DenseCallRecorder&)            = delete;
    DenseCallRecorder& operator=(const DenseCallRecorder&) = delete;

    [[nodiscard]] std::span<const RecordedCall> calls() const noexcept { return calls_; }

    [[nodiscard]] std::span<const Graph> graphs() const noexcept { return graphs_; }

private:
    friend void record_call(const Problem& problem, const Call& call, const OwnLaunch& own,
                            bool paired, cudaStream_t stream);
    std::vector<RecordedCall> calls_;
    std::vector<Graph> graphs_;
    std::size_t last_bytes_ = 0; // of the last graph's last call's weight
};

// Whether the calling thread records its calls: a start does, before its rounds and duels.
[[nodiscard]] bool records_dense_calls() noexcept;

// The dispatchers' hooks: nothing on a thread without a recorder. A call of the generic path
// (generic::run), and one a registered shape's own kernel runs (run_registered).
void record_dense_call(const Problem& problem, const Call& call, cudaStream_t stream);
// A half of a gated pair of one launch: the rounds time the tile for it, and no duel, which would
// time it alone.
void record_paired_call(const Problem& problem, const Call& call, cudaStream_t stream);
void record_own_call(const Call& call, LinearPolicy policy, const OwnLaunch& own,
                     cudaStream_t stream);

// What a start's duels may take.
struct DuelLimits {
    double seconds    = 0;
    std::size_t bytes = 0; // of device memory, at once
};

// The kinds of round recorded that have calls for the rounds to decide (rounds_tile), those with
// the most to save first.
[[nodiscard]] std::vector<TileRound> tile_rounds(const DenseCallRecorder& recorder);

// give_tiles by the clock, for `seconds` at most. `us`: what a replay of a round takes, by its
// sequences and the tokens of each.
void time_tiles(TileReport& report, std::span<const TileRound> rounds, std::string_view model,
                const std::function<double(int lanes, int tokens)>& us, double seconds);

struct DuelReport {
    int held          = 0; // duels this start timed
    int changed       = 0; // of them won by another route than the one the call took
    int known         = 0; // calls an earlier start timed
    int known_changed = 0; // of them, those on another route than they would take
    int left          = 0; // calls not worth a duel, past the seconds, or without a sound one
    int not_worth     = 0; // of them, where none was timed: all that would save too little together
    int no_room       = 0; // calls worth one whose rows need more than the bytes
    int failed        = 0; // duels that threw
    int rows          = 0; // timed over all duels
    int lengthened    = 0; // of them, by other work on the board (Duel::lengthened)
    int retaken       = 0; // turns taken again, at the pace the board had left (round_timer.h)
    int unsettled     = 0; // waits for a pace that ended without one
    int unpaced       = 0; // calls whose duel the board left its pace in: they keep their routes
    int again         = 0; // calls timed again: a board on its way to its work had (woke_since)
    int again_left    = 0; // calls such a board had timed that were not timed again: the next
                           // start's
    int duels         = 0; // held in all, a call's again and again each
    int duels_unpaced = 0; // of them, those the board left its pace in
    std::string error;     // what the first of them threw
    bool busy = false;     // other work had the board (board_busy), or it kept no pace
                           // (board_unpaced): no winner is kept
    std::string unwritten; // why the winners serve this start alone, where the file took none
    double seconds = 0;

    [[nodiscard]] std::string text() const; // a line of the start's log
};

// Holds the duels of `calls` that are worth one (duel_order) on the current device, within
// `limits`, and keeps the winners and writes them; a call without one keeps its route, and the next
// start considers it again. Where the board comes to a faster pace under the duels, by more than a
// row may lie off a pace (woke_since), the calls timed until then are timed again, the worthiest
// first, while the seconds last; the report tells those from the ones left to the next start. A
// call its rounds gave the tile has none. The calling thread's route policy, device and `stream`
// are the engine's.
DuelReport hold_duels(std::span<const RecordedCall> calls, const DuelLimits& limits,
                      cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
