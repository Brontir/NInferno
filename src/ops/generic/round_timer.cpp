#include "ops/generic/round_timer.h"

#include "core/device.h"
#include "core/device_class.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace ninferno::ops::detail::generic {
namespace {

// The launches of a row. An event's time stamp ticks every 1.024 us on the consumer boards: over
// eight launches an eighth of a microsecond, too coarse for the few microseconds a small weight
// takes.
constexpr int kLaunches             = 8;
constexpr int kLaunchesOfSmall      = 24;
constexpr std::uint64_t kSmallBytes = 8U << 20;
constexpr int kRowsAtOnce           = 64; // the rows of one time() call
constexpr std::size_t kScratchAlign = 256;
// A board at rest takes about this long to raise its clocks; the first times would be of slow ones.
constexpr std::chrono::milliseconds kWarm{150};

int launches_of(const TimedCall& c) {
    return c.weights.front().payload_bytes < kSmallBytes ? kLaunchesOfSmall : kLaunches;
}

// The addresses the launches need so that none finds its weight in the L2, beside the filler that
// reads one L2 between two of them: the layers' own, and copies where they are too few.
int copies_needed(const TimedCall& c, std::size_t l2_bytes) {
    const auto& w = c.weights.front();
    if (w.payload == nullptr || w.payload_bytes == 0) return 0;
    const auto apart = (2 * l2_bytes + w.payload_bytes - 1) / w.payload_bytes;
    const int need   = static_cast<int>(std::min<std::size_t>(apart, kLaunches));
    return std::max(0, need - static_cast<int>(c.weights.size()));
}

std::size_t aligned(std::size_t bytes) {
    return (bytes + kScratchAlign - 1) / kScratchAlign * kScratchAlign;
}

std::size_t workspace_bytes(const TimedCall& c) {
    return std::max<std::size_t>(
        workspace_capacity_bytes(c.problem, &c.weights.front(), c.tokens, c.tokens), 1);
}

std::size_t scratch_bytes(const TimedCall& c, std::size_t l2_bytes) {
    std::size_t values = static_cast<std::size_t>(c.x_values);
    for (int s = 0; s < c.call.segments; ++s) values += static_cast<std::size_t>(c.out_values[s]);
    return values * static_cast<std::size_t>(c.tokens) * 2 +
           static_cast<std::size_t>(copies_needed(c, l2_bytes)) *
               aligned(c.weights.front().payload_bytes) +
           aligned(workspace_bytes(c)) +
           static_cast<std::size_t>(c.call.segments + 2) * kScratchAlign;
}

// Moves every plane of `w` that lies in its payload to the same place in a copy of it.
Weight at_copy(Weight w, const void* copy) {
    const auto* from = static_cast<const std::byte*>(w.payload);
    const auto move  = [&, bytes = w.payload_bytes](const void*& p) {
        const auto* plane = static_cast<const std::byte*>(p);
        if (plane >= from && plane < from + bytes) {
            p = static_cast<const std::byte*>(copy) + (plane - from);
        }
    };
    move(w.payload), move(w.qdata), move(w.qhigh), move(w.scales);
    move(w.weight_divisors), move(w.k_order);
    return w;
}

} // namespace

RoundTimer::RoundTimer(cudaStream_t stream) : stream_(stream), timer_(stream, 0, kRowsAtOnce) {}

void RoundTimer::raise_clocks(DecodeGraphExecutable& row) {
    using Clock = std::chrono::steady_clock;
    for (const auto start = Clock::now(); !warm_ && Clock::now() - start < kWarm;) {
        row.launch(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    warm_ = true;
}

RoundRace::RoundRace(RoundTimer& timer, const TimedCall& c)
    : timer_(timer), call_(c.call), launches_(launches_of(c)),
      norm_(c.problem.epilogue != Epilogue::AddResidual), weights_(c.weights) {
    const std::size_t l2_bytes = device_class().l2_bytes;
    if (const auto bytes = scratch_bytes(c, l2_bytes);
        !timer.scratch_ || bytes > timer.scratch_->capacity()) {
        timer.scratch_.reset(); // first: a board may have room for one of them only
        timer.scratch_.emplace(bytes);
    }
    DeviceArena& scratch = *timer.scratch_;
    scratch.reset();
    x_                  = scratch.alloc(DType::BF16, {c.x_values, c.tokens});
    call_.x             = &x_;
    call_.prepared      = nullptr;
    call_.join_previous = call_.release_next = false;
    for (int s = 0; s < call_.segments; ++s) {
        out_[s]      = scratch.alloc(DType::BF16, {c.out_values[s], c.tokens});
        call_.out[s] = &out_[s];
        CUDA_CHECK(cudaMemsetAsync(out_[s].data, 0, out_[s].bytes(), timer.stream_));
    }
    for (int i = copies_needed(c, l2_bytes); i > 0; --i) {
        const Weight& w       = c.weights[static_cast<std::size_t>(i) % c.weights.size()];
        const DeviceSpan copy = scratch.alloc_bytes(w.payload_bytes, kScratchAlign);
        CUDA_CHECK(cudaMemcpyAsync(copy.data, w.payload, w.payload_bytes, cudaMemcpyDeviceToDevice,
                                   timer.stream_));
        weights_.push_back(at_copy(w, copy.data));
    }
    workspace_.emplace(scratch.alloc_bytes(workspace_bytes(c), kScratchAlign));
}

void RoundRace::fill(int i) { timer_.timer_.fill_round(i, x_.data, x_.bytes(), norm_); }

void RoundRace::launch(Route route, int i) {
    fill(i);
    call_.weight = &weights_[static_cast<std::size_t>(i) % weights_.size()];
    run_route(route, call_, &*workspace_, timer_.stream_);
}

template <class Launch>
RoundRace::Row RoundRace::row(Launch&& launch) {
    Row r;
    r.definition.capture(timer_.stream_, [&] {
        for (int i = 0; i < launches_; ++i) launch(i);
    });
    r.graph.instantiate(r.definition);
    return r;
}

bool RoundRace::add(Route route) {
    const auto demotions = route_demotion_count();
    launch(route, 0); // loads the kernels, which a capture must not
    if (route_demotion_count() != demotions) return false;
    rows_.push_back(row([&](int i) { launch(route, i); }));
    return true;
}

std::vector<double> RoundRace::time(std::span<const std::size_t> routes) {
    const auto rows_us = [&](std::span<DecodeGraphExecutable* const> rows) {
        return timer_.timer_.each_us(rows.size(),
                                     [&](std::size_t i, cudaStream_t s) { rows[i]->launch(s); });
    };
    if (filler_us_ < 0) {
        Row filler = row([&](int i) { fill(i); });
        timer_.raise_clocks(rows_.at(routes.front()).graph);
        DecodeGraphExecutable* const thrice[] = {&filler.graph, &filler.graph, &filler.graph};
        auto us                               = rows_us(thrice);
        std::ranges::sort(us);
        filler_us_ = us[1];
    }
    std::vector<DecodeGraphExecutable*> rows;
    for (const std::size_t r : routes) rows.push_back(&rows_.at(r).graph);
    auto us = rows_us(rows);
    for (double& t : us) t = (t - filler_us_) / launches_;
    return us;
}

} // namespace ninferno::ops::detail::generic
