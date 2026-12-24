#pragma once

// Times routes of a dense call as a model's round runs them, replayed as a CUDA graph: launches in
// a row on the weights of different layers, each with nothing of the one before left in the caches
// (TuneTimer::evict) and right behind the kernel that writes its activations. A start's duels
// (route_duel_run.h) and the races the ranking is fitted on (route_tune_tool.cpp, --round 1) both
// time with it.
//
// The kernel before counts on the boards that let a launch start under it (sm_90 and up): a
// projection of two launches, a quantizer and the product, hides both under a long one and one
// under a short one. On an RTX 5090 thirty calls timed behind a kernel that only wrote their
// activations put another route first than a round of their neighbours in seven, at 1.0 % of its
// time; behind a norm or a projection in five, at 0.2 %. On an RTX 4070 Ti either agreed.
//
// A call of a round that runs beside a companion (core/weight_walk.h) is timed beside one. It holds
// registers and shared memory of half of the SMs, and a kernel whose CTAs need those starts some of
// them late: a round of Gemma 4 12B on an RTX 4090 with ggml's vector kernel for its gate and up
// took 11.6 ms beside the companion, not 11.0. Ahead of a row's launches it reads nothing.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/tensor.h"
#include "core/tune_timer.h"
#include "core/weight.h"
#include "core/weight_walk.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/registered_claim.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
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

class RoundTimer {
public:
    // `signal_bytes`: the signals of the workspace its launches get (ArenaPage), as a model's.
    RoundTimer(cudaStream_t stream, std::size_t signal_bytes);

private:
    friend class RoundRace;

    // Launches the row until a board that has rested raises its clocks again.
    void raise_clocks(DecodeGraphExecutable& row);

    cudaStream_t stream_;
    std::size_t signal_bytes_;
    TuneTimer timer_;
    std::unique_ptr<WeightWalk> companion_;        // from the first race that asks for one on
    std::optional<DeviceArena> scratch_;           // grows to the largest call timed
    std::chrono::steady_clock::time_point busy_{}; // when the last timed row ended
};

// The routes of one call on a timer, `launches` of them a row; one race a timer at a time.
class RoundRace {
public:
    // `beside`: the rows run beside the board's companion, if it has one (weight_walk_rule).
    RoundRace(RoundTimer& timer, const TimedCall& call, int launches, bool beside = false);

    // Readies a route: false where the call's own layout does not take it and another would run.
    [[nodiscard]] bool add(Route route);
    void add_own(); // readies TimedCall::own

    // Times a row of the filler alone, then one of each of the routes named, by the order they were
    // added in: microseconds a row, the filler's first.
    [[nodiscard]] std::vector<double> time(std::span<const std::size_t> routes);

private:
    // A row's graph. The definition lives as long as the graph instantiated from it.
    struct Row {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
    };

    template <class Launch>
    Row row(Launch&& launch);
    template <class Launch>
    bool add_kernel(Launch&& launch);
    void fill(int i);

    RoundTimer& timer_;
    WeightWalk* companion_ = nullptr; // the timer's, where the rows run beside it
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
