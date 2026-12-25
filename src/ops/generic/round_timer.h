#pragma once

// Times routes of a dense call as a model's round runs them, replayed as a CUDA graph: launches in
// a row on the weights of different layers, each with nothing of the one before left in the caches
// (TuneTimer::evict) and right behind the kernel that writes its activations. A start's duels
// (route_duel_run.h) and the races the ranking is fitted on (route_tune_tool.cpp, --round 1) both
// time with it.
//
// A turn's rows count at the board's settled pace only (route_duel.h, Pace). A board that may be
// at the clocks it idles at is woken first, as before any sample of a TuneTimer (core/tune_timer.h,
// wake_board): the pace of such a board lies as level as any. The timer has a row of its own, the
// same for every call: it launches that row and the call's in turn until the board has settled
// (82 ms on an RTX 2080 Ti, whose rows are 14 % longer for the first 36), and times it before
// each row of a turn and behind the last. Where one of them was off the pace, by more than
// a board's clocks move it, the turn is taken again once the pace is back: three rows on (a
// desktop's frame), behind the stretch of a hot board's thermal slowdown, or at the pace the
// board has settled at instead (off_pace(), moved(): what the caller timed across either does
// not count).
// A wait ends after 0.3 s whatever the board does, and a timer whose waits have taken a second,
// and a fifth of its life, times the board as it comes: a start does not hang on a board that
// other work loads.
//
// The kernel before counts on the boards that let a launch start under it (sm_90 and up): a
// projection of two launches, a quantizer and the product, hides both under a long one and one
// under a short one. On an RTX 5090 thirty calls timed behind a kernel that only wrote their
// activations put another route first than a round of their neighbours in seven, at 1.0 % of its
// time; behind a norm or a projection in five, at 0.2 %. On an RTX 4070 Ti either agreed.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/tensor.h"
#include "core/tune_timer.h"
#include "core/weight.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/registered_claim.h"
#include "ops/generic/route_duel.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninferno::ops::detail::generic {

// A call to time. Its activations, outputs and workspace are the timer's own: of `call`'s tensors
// only the values a token takes count, and `call.weight` not at all.
struct TimedCall {
    Problem problem;
    std::int32_t tokens = 0;
    Call call;
    std::int32_t x_values = 0;
    std::array<std::int32_t, kMaxSegments> out_values{};
    std::vector<Weight> weights; // of one shape, a layer's each; a launch reads them in turn
    std::size_t before_bytes = 0; // the weight of the projection before it in a round
    OwnLaunch own;               // the shape's own kernel, where it runs the call
};

// The launches of a race's row, by the weight each of them reads: enough of them for the timer's
// grain, and few of the large ones, which take a millisecond and more.
[[nodiscard]] int round_launches(std::size_t weight_bytes);

// The device memory a race of the call takes, the timer's own included.
[[nodiscard]] std::size_t round_race_bytes(const TimedCall& call, int launches);

// A row's graph. The definition lives as long as the graph instantiated from it.
struct RoundRow {
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
};

class RoundTimer {
public:
    // `signal_bytes`: the signals of the workspace its launches get (ArenaPage), as a model's.
    RoundTimer(cudaStream_t stream, std::size_t signal_bytes);

    // The turns taken again because the board had left its pace; the waits that ended without a
    // pace, back or new; the turns timed off the pace in the end, taken again in vain or past the
    // waits a timer spends; and the paces that took the place of another (Pace::moved).
    [[nodiscard]] int retaken() const noexcept { return retaken_; }

    [[nodiscard]] int unsettled() const noexcept { return unsettled_; }

    [[nodiscard]] int off_pace() const noexcept { return off_pace_; }

    [[nodiscard]] int moved() const noexcept { return pace_.moved(); }

    // The board's pace now, 0 before the first row is timed: what was timed at a slower one may
    // have been timed on a board on its way to its work (woke_since).
    [[nodiscard]] double pace_us() const noexcept { return pace_.us(); }

private:
    friend class RoundRace;

    // The times of a turn's rows, microseconds each, at the board's settled pace wherever it
    // keeps one.
    [[nodiscard]] std::vector<double> time(std::span<DecodeGraphExecutable* const> rows);
    // Launches the timer's row and `row` in turn until the board's pace has settled: a board that
    // has rested raises its clocks again. `back`: or until the pace it had is back, behind a turn
    // that left it. Returns the milliseconds it waited for the pace: a hold of the stream that
    // woke the board meanwhile (wake_board) is none of them, the wait begins behind it.
    double settle(DecodeGraphExecutable& row, bool back);
    [[nodiscard]] bool waits() const; // whether a turn off the pace is still waited for

    cudaStream_t stream_;
    std::size_t signal_bytes_;
    TuneTimer timer_;
    std::optional<DeviceArena> scratch_;           // grows to the largest call timed
    std::chrono::steady_clock::time_point busy_{}; // when the last timed row ended
    std::optional<RoundRow> paced_;                // the row that tells the pace
    Pace pace_;
    std::chrono::steady_clock::time_point born_ = std::chrono::steady_clock::now();
    double waited_ms_                           = 0; // by the turns taken again
    int retaken_ = 0, unsettled_ = 0, off_pace_ = 0;
};

// The routes of one call on a timer, `launches` of them a row; one race a timer at a time.
class RoundRace {
public:
    RoundRace(RoundTimer& timer, const TimedCall& call, int launches);

    // Readies a route: false where the call's own layout does not take it and another would run.
    [[nodiscard]] bool add(Route route);
    void add_own(); // readies TimedCall::own

    // Times a row of the filler alone, then one of each of the routes named, by the order they were
    // added in: microseconds a row, the filler's first.
    [[nodiscard]] std::vector<double> time(std::span<const std::size_t> routes);

private:
    using Row = RoundRow;

    template <class Launch>
    Row row(Launch&& launch);
    template <class Launch>
    bool add_kernel(Launch&& launch);
    void fill(int i);

    RoundTimer& timer_;
    Call call_;
    OwnLaunch own_;
    int launches_;
    Tensor x_;
    std::size_t before_bytes_;
    // Where a norm makes the activations: the residual, what the projection before adds to it, and
    // the norm's gain.
    std::optional<Tensor> hidden_;
    Tensor branch_, gain_;
    std::array<Tensor, kMaxSegments> out_;
    std::vector<Weight> weights_;
    std::optional<DeviceArena> workspace_;
    std::vector<Row> rows_;
    std::optional<Row> filler_; // a row without the call
};

} // namespace ninferno::ops::detail::generic
