#pragma once

// A start's duels (route_duel.h), with a device: the dense calls its round graphs launch are
// recorded while a Program captures them, and those no earlier start has settled are timed on the
// model's own weights before the served Program captures its own.

#include "core/tensor.h"
#include "core/weight.h"
#include "ops/generic/generic_gemm.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace ninferno::ops::detail::generic {

// A dense call of a decode or verify round. Its activation and outputs were the Program's, which
// may be gone: their shapes count and not their addresses. Its weights are the model's.
struct RecordedCall {
    Problem problem;
    std::int32_t tokens = 0;
    int lanes           = 1; // the sequences of the round
    int launches        = 0; // over every graph recorded
    Call call;
    Tensor x;
    std::array<Tensor, kMaxSegments> out;
    std::vector<Weight> weights; // of different layers, one launch of a timed graph each
};

// Records the calls the calling thread makes while it lives. One a thread at a time.
class DenseCallRecorder {
public:
    DenseCallRecorder();
    ~DenseCallRecorder();
    DenseCallRecorder(const DenseCallRecorder&)            = delete;
    DenseCallRecorder& operator=(const DenseCallRecorder&) = delete;

    [[nodiscard]] std::span<const RecordedCall> calls() const noexcept { return calls_; }

private:
    friend void record_dense_call(const Problem& problem, const Call& call);
    std::vector<RecordedCall> calls_;
};

// The dispatcher's hook (generic::run): nothing on a thread without a recorder.
void record_dense_call(const Problem& problem, const Call& call);

struct DuelReport {
    int held       = 0; // duels this start timed
    int changed    = 0; // of them won by another route than the one the call took
    int left       = 0; // calls the budget did not reach: they keep their route in later starts
    int known      = 0; // calls an earlier start settled
    double seconds = 0;
};

// Holds the duels of `calls` on the current device for about `budget_seconds`, those expected to
// save the most of a round first, and keeps and writes the results. The calling thread's route
// policy, device and `stream` are the engine's; nothing else may use the device meanwhile.
DuelReport hold_duels(std::span<const RecordedCall> calls, double budget_seconds,
                      cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
