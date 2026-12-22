#pragma once

// A start's duels (route_duel.h), with a device: the dense calls its round graphs launch are
// recorded while a Program captures them, and those no earlier start has settled are timed on the
// model's own weights (round_timer.h) before the served Program captures its graphs.

#include "ops/generic/generic_gemm.h"
#include "ops/generic/round_timer.h"

#include <cuda_runtime.h>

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
    friend void record_dense_call(const Problem& problem, const Call& call, cudaStream_t stream);
    std::vector<RecordedCall> calls_;
};

// The dispatcher's hook (generic::run): nothing on a thread without a recorder.
void record_dense_call(const Problem& problem, const Call& call, cudaStream_t stream);

struct DuelReport {
    int held    = 0;   // duels this start timed
    int changed = 0;   // of them won by another route than the one the call took
    int left    = 0;   // calls the budget did not reach: they keep their route in later starts
    int known   = 0;   // calls an earlier start settled
    int failed  = 0;   // duels that threw: their calls keep their route too
    std::string error; // what the first of them threw
    double seconds = 0;
};

// Holds the duels of `calls` on the current device for about `budget_seconds`, those expected to
// save the most of a round first, and keeps and writes the results. The calling thread's route
// policy, device and `stream` are the engine's; nothing else may use the device meanwhile.
DuelReport hold_duels(std::span<const RecordedCall> calls, double budget_seconds,
                      cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
