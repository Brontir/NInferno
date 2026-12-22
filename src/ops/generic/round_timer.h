#pragma once

// Times routes of a dense call as a model's round runs them: launches in a row on the weights of
// different layers, each behind what a round runs between two launches of one kernel
// (TuneTimer::fill_round), replayed as a CUDA graph. A start's duels (route_duel_run.h) and the
// races the ranking is fitted on (route_tune_tool.cpp, --round 1) both time with it.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/tensor.h"
#include "core/tune_timer.h"
#include "core/weight.h"
#include "ops/generic/generic_gemm.h"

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
};

class RoundTimer {
public:
    explicit RoundTimer(cudaStream_t stream);

private:
    friend class RoundRace;

    // Launches the row until a board that has rested raises its clocks again.
    void raise_clocks(DecodeGraphExecutable& row);

    cudaStream_t stream_;
    TuneTimer timer_;
    std::optional<DeviceArena> scratch_;           // grows to the largest call timed
    std::chrono::steady_clock::time_point busy_{}; // when the last timed row ended
};

// The routes of one call on a timer; one race a timer at a time.
class RoundRace {
public:
    RoundRace(RoundTimer& timer, const TimedCall& call);

    // Readies a route: false where the call's own layout does not take it and another would run.
    [[nodiscard]] bool add(Route route);

    // Times each of the routes named, by the order they were added in, once: microseconds a launch,
    // less what the same row takes without the call.
    [[nodiscard]] std::vector<double> time(std::span<const std::size_t> routes);

    [[nodiscard]] int launches() const noexcept { return launches_; } // in a row

private:
    // A row's graph. The definition lives as long as the graph instantiated from it.
    struct Row {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
    };

    template <class Launch>
    Row row(Launch&& launch);
    void fill(int i);
    void launch(Route route, int i);

    RoundTimer& timer_;
    Call call_;
    int launches_;
    bool norm_; // a norm wrote the activations
    Tensor x_;
    std::array<Tensor, kMaxSegments> out_;
    std::vector<Weight> weights_;
    std::optional<DeviceArena> workspace_;
    std::vector<Row> rows_;
    std::optional<Row> filler_; // a row without the call
};

} // namespace ninferno::ops::detail::generic
