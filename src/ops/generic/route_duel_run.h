#pragma once

// A start's duels (route_duel.h), with a device: the dense calls its round graphs launch are
// recorded while a Program captures them, and those no earlier start has settled are timed on the
// model's own weights (round_timer.h) before the served Program captures its graphs.

#include "ops/generic/generic_gemm.h"
#include "ops/generic/round_timer.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace ninferno::ops::detail::generic {

// A dense call of a decode or verify round, with the weights of its first layers.
struct RecordedCall : TimedCall {
    int lanes    = 1; // the sequences of the round
    int launches = 0; // over every graph recorded
};

// Records the calls the calling thread captures into graphs while it lives. One a thread at a time.
class DenseCallRecorder {
public:
    DenseCallRecorder();
    ~DenseCallRecorder();
    DenseCallRecorder(const DenseCallRecorder&)            = delete;
    DenseCallRecorder& operator=(const DenseCallRecorder&) = delete;

    [[nodiscard]] std::span<const RecordedCall> calls() const noexcept { return calls_; }

private:
    friend void record_call(const Problem& problem, const Call& call, const OwnLaunch& own,
                            cudaStream_t stream);
    std::vector<RecordedCall> calls_;
    unsigned long long capture_ = 0; // the graph being captured, and its last call's weight
    std::size_t last_bytes_     = 0;
};

// The dispatchers' hooks: nothing on a thread without a recorder. A call of the generic path
// (generic::run), and one a registered shape's own kernel runs (run_registered).
void record_dense_call(const Problem& problem, const Call& call, cudaStream_t stream);
void record_own_call(const Call& call, LinearPolicy policy, const OwnLaunch& own,
                     cudaStream_t stream);

// What a start's duels may take.
struct DuelLimits {
    double seconds    = 0;
    std::size_t bytes = 0; // of device memory, at once
};

struct DuelReport {
    int held          = 0; // duels this start timed
    int changed       = 0; // of them won by another route than the one the call took
    int known         = 0; // calls an earlier start timed
    int known_changed = 0; // of them, those on another route than they would take
    int left          = 0; // calls not worth a duel, past the seconds, or without a sound one
    int no_room       = 0; // calls worth one whose rows need more than the bytes
    int failed        = 0; // duels that threw
    int rows          = 0; // timed over all duels
    int lengthened    = 0; // of them, by other work on the board (Duel::lengthened)
    std::string error;     // what the first of them threw
    bool busy = false;     // other work had the board (board_busy): no winner is kept
    std::string unwritten; // why the winners serve this start alone, where the file took none
    double seconds = 0;

    [[nodiscard]] std::string text() const; // a line of the start's log
};

// Holds the duels of `calls` that are worth one (duel_order) on the current device, within
// `limits`, and keeps and writes the winners; a call without one keeps its route, and the next
// start considers it again. The calling thread's route policy, device and `stream` are the
// engine's.
DuelReport hold_duels(std::span<const RecordedCall> calls, const DuelLimits& limits,
                      cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
