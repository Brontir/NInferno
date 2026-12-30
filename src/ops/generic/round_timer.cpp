#include "ops/generic/round_timer.h"

#include "core/device.h"
#include "core/device_class.h"
#include "ninferno/ops/gemma4_fused.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace ninferno::ops::detail::generic {
namespace {

// The launches of a race's row. An event's time stamp ticks every 1.024 us on the consumer boards:
// over eight launches an eighth of a microsecond, too coarse for the few microseconds a small
// weight takes.
constexpr int kLaunches             = 8;
constexpr int kLaunchesOfSmall      = 24;
constexpr int kLaunchesOfLarge      = 2; // a model's head: one weight, and no other layer's
constexpr std::size_t kSmallBytes   = std::size_t{8} << 20;
constexpr std::size_t kLargeBytes   = std::size_t{256} << 20;
constexpr int kRowsAtOnce           = 128; // the rows of one time() call, the timer's between them
constexpr std::size_t kScratchAlign = 256;
// A board that has rested this long may run its first rows at another pace: it is found again.
constexpr std::chrono::milliseconds kRest{50};
// The timer's own row lasts about this long, for an event's tick to be half a percent of it.
constexpr double kPaceRowUs = 200.0;
constexpr int kPaceLaunches = 16; // at most
// A wait for a pace ends after this long, with one or not: a board that other work loads keeps
// none, and a start does not wait for it. A turn off the pace is taken again this many times (a
// hot RTX 2080 Ti spent a quarter of its rows in slowdown), while the waits of the timer's turns
// together took less than kWaitsMs or than kWaitShare of its life (a start's duels live three
// seconds, a race of a fit an hour).
constexpr double kSettleMostMs = 300.0;
constexpr int kRetakes         = 4;
constexpr double kWaitsMs      = 1000.0;
constexpr double kWaitShare    = 0.2;
// The activations of a call come from the layer's norm, or from another projection where the call
// adds to the residual (a feed-forward's or an attention's last) or reads more values than any
// model's hidden state has.
constexpr std::int32_t kWidestHidden = 8192;

bool behind_a_norm(const TimedCall& c) {
    return c.problem.epilogue != Epilogue::AddResidual && c.x_values <= kWidestHidden;
}

// The addresses the launches need so that none finds its weight in the L2, beside the filler that
// reads one L2 between two of them: the layers' own, and copies where they are too few.
int copies_needed(const TimedCall& c, int launches, std::size_t l2_bytes) {
    const auto& w = c.weights.front();
    if (w.payload == nullptr || w.payload_bytes == 0) return 0;
    const auto apart = (2 * l2_bytes + w.payload_bytes - 1) / w.payload_bytes;
    const int need = static_cast<int>(std::min<std::size_t>(apart, std::min(launches, kLaunches)));
    return std::max(0, need - static_cast<int>(c.weights.size()));
}

std::size_t aligned(std::size_t bytes) {
    return (bytes + kScratchAlign - 1) / kScratchAlign * kScratchAlign;
}

std::size_t workspace_bytes(const TimedCall& c) {
    return std::max<std::size_t>(
        workspace_capacity_bytes(c.problem, &c.weights.front(), c.tokens, c.tokens), 1);
}

std::size_t scratch_bytes(const TimedCall& c, int launches, std::size_t l2_bytes) {
    std::size_t values = static_cast<std::size_t>(c.x_values);
    for (int s = 0; s < c.call.segments; ++s) values += static_cast<std::size_t>(c.out_values[s]);
    if (behind_a_norm(c)) values += static_cast<std::size_t>(c.x_values) * 3; // hidden_ to gain_
    return values * static_cast<std::size_t>(c.tokens) * 2 +
           static_cast<std::size_t>(copies_needed(c, launches, l2_bytes)) *
               aligned(c.weights.front().payload_bytes) +
           aligned(workspace_bytes(c)) +
           static_cast<std::size_t>(c.call.segments + 5) * kScratchAlign;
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

int round_launches(std::size_t weight_bytes) {
    return weight_bytes < kSmallBytes    ? kLaunchesOfSmall
           : weight_bytes >= kLargeBytes ? kLaunchesOfLarge
                                         : kLaunches;
}

RoundTimer::RoundTimer(cudaStream_t stream, std::size_t signal_bytes)
    : stream_(stream), signal_bytes_(signal_bytes), timer_(stream, 0, kRowsAtOnce) {}

double RoundTimer::settle(DecodeGraphExecutable& row, bool back) {
    using Clock = std::chrono::steady_clock;
    if (!paced_) {
        // What a model's round leaves of a kernel's traces, and nothing of any call: as many of
        // them as last kPaceRowUs.
        auto us = timer_.each_us(
            4, [&](std::size_t i, cudaStream_t) { timer_.evict(static_cast<int>(i)); });
        const double one   = std::max(*std::ranges::min_element(us), 1.0);
        const int launches = std::clamp(static_cast<int>(kPaceRowUs / one + 0.5), 1, kPaceLaunches);
        paced_.emplace();
        paced_->definition.capture(stream_, [&] {
            for (int i = 0; i < launches; ++i) timer_.evict(i);
        });
        paced_->graph.instantiate(paced_->definition);
    }
    auto start    = Clock::now();
    const auto ms = [&] {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    pace_.wait(back);
    bool over = false;
    while (!over && ms() < kSettleMostMs) {
        // The call's row between two of the timer's keeps the board at the work it is timed at.
        const auto us = timer_.each_us(
            2, [&](std::size_t i, cudaStream_t s) { (i == 0 ? paced_->graph : row).launch(s); });
        // A board woken in the wait (the host launched too slowly to keep it at work): the rows
        // before say nothing of its pace, and the wait begins behind the wake.
        if (timer_.woke()) {
            start = Clock::now();
            pace_.wait(back);
            continue;
        }
        over = pace_.add(ms(), us.front());
    }
    if (!over) {
        pace_.take_last();
        ++unsettled_;
    }
    return ms();
}

bool RoundTimer::waits() const {
    const std::chrono::duration<double, std::milli> life = std::chrono::steady_clock::now() - born_;
    return waited_ms_ < std::max(kWaitsMs, kWaitShare * life.count());
}

std::vector<double> RoundTimer::time(std::span<DecodeGraphExecutable* const> rows) {
    using Clock = std::chrono::steady_clock;
    if (!pace_.settled() || Clock::now() - busy_ >= kRest) settle(*rows.back(), false);
    std::vector<double> us;
    for (int take = 0;; ++take) {
        // The timer's row before each of the turn's and behind the last: a hot board's slow
        // stretches are as short as 2 ms, and a turn of six routes takes five.
        us        = timer_.each_us(2 * rows.size() + 1, [&](std::size_t i, cudaStream_t s) {
            (i % 2 == 0 ? paced_->graph : *rows[i / 2]).launch(s);
        });
        busy_     = Clock::now();
        bool kept = true;
        for (std::size_t i = 0; i < us.size(); i += 2) kept = pace_.keeps(us[i]) && kept;
        if (kept) break;
        if (take == kRetakes || !waits()) {
            ++off_pace_;
            break;
        }
        ++retaken_;
        waited_ms_ += settle(*rows.back(), true);
    }
    std::vector<double> timed;
    for (std::size_t i = 1; i < us.size(); i += 2) timed.push_back(us[i]);
    return timed;
}

std::size_t round_race_bytes(const TimedCall& call, int launches) {
    const std::size_t l2_bytes = device_class().l2_bytes;
    return scratch_bytes(call, launches, l2_bytes) + 2 * l2_bytes; // and the timer's flush
}

RoundRace::RoundRace(RoundTimer& timer, const TimedCall& c, int launches)
    : timer_(timer), call_(c.call), own_(c.own), launches_(launches), before_bytes_(c.before_bytes),
      weights_(c.weights) {
    const std::size_t l2_bytes = device_class().l2_bytes;
    if (const auto bytes = scratch_bytes(c, launches, l2_bytes);
        !timer.scratch_ || bytes > timer.scratch_->capacity()) {
        timer.scratch_.reset(); // first: a board may have room for one of them only
        timer.scratch_.emplace(bytes, timer.signal_bytes_);
    }
    DeviceArena& scratch = *timer.scratch_;
    scratch.reset();
    x_      = scratch.alloc(DType::BF16, {c.x_values, c.tokens});
    call_.x = &x_;
    if (behind_a_norm(c)) {
        hidden_ = scratch.alloc(DType::BF16, {c.x_values, c.tokens});
        branch_ = scratch.alloc(DType::BF16, {c.x_values, c.tokens});
        gain_   = scratch.alloc(DType::BF16, {c.x_values});
        for (const Tensor& zero : {*hidden_, gain_}) {
            CUDA_CHECK(cudaMemsetAsync(zero.data, 0, zero.bytes(), timer.stream_));
        }
    }
    call_.prepared      = nullptr;
    call_.join_previous = call_.release_next = false;
    for (int s = 0; s < call_.segments; ++s) {
        out_[s]      = scratch.alloc(DType::BF16, {c.out_values[s], c.tokens});
        call_.out[s] = &out_[s];
        CUDA_CHECK(cudaMemsetAsync(out_[s].data, 0, out_[s].bytes(), timer.stream_));
    }
    for (int i = copies_needed(c, launches, l2_bytes); i > 0; --i) {
        const Weight& w       = c.weights[static_cast<std::size_t>(i) % c.weights.size()];
        const DeviceSpan copy = scratch.alloc_bytes(w.payload_bytes, kScratchAlign);
        CUDA_CHECK(cudaMemcpyAsync(copy.data, w.payload, w.payload_bytes, cudaMemcpyDeviceToDevice,
                                   timer.stream_));
        weights_.push_back(at_copy(w, copy.data));
    }
    workspace_.emplace(scratch.alloc_bytes(workspace_bytes(c), kScratchAlign));
}

void RoundRace::fill(int i) {
    TuneTimer& timer = timer_.timer_;
    timer.evict(i, before_bytes_);
    // As the models have it: a norm joins the projection before it, and the call starts under the
    // norm; behind a projection alone the call starts at its end.
    const Tensor& product = hidden_ ? branch_ : x_;
    timer.project(product.data, product.bytes(), before_bytes_, i, hidden_.has_value());
    if (hidden_) {
        ops::gemma4_residual_norm(*hidden_, {branch_}, gain_, 1e-6F, 1.0F, {{gain_, x_}},
                                  timer_.stream_, true);
    }
}

template <class Launch>
RoundRace::Row RoundRace::row(Launch&& launch) {
    Row r;
    r.definition.capture(timer_.stream_, [&] {
        for (int i = 0; i < launches_; ++i) launch(i);
    });
    r.graph.instantiate(r.definition);
    // The first launch of a graph copies it to the device, in the time of its row: on a Quadro
    // GV100 (driver 580.178) a row of 340 us took 410, and a quiet board's start called it busy.
    r.graph.launch(timer_.stream_);
    return r;
}

template <class Launch>
bool RoundRace::add_kernel(Launch&& launch) {
    const auto behind = [&](int i) {
        fill(i);
        call_.weight = &weights_[static_cast<std::size_t>(i) % weights_.size()];
        launch();
    };
    const auto demotions = route_demotion_count();
    behind(0); // loads the kernels, which a capture must not
    if (route_demotion_count() != demotions) return false;
    rows_.push_back(row(behind));
    return true;
}

bool RoundRace::add(Route route) {
    return add_kernel([&] { run_route(route, call_, &*workspace_, timer_.stream_); });
}

void RoundRace::add_own() {
    (void)add_kernel([&] { own_(call_, timer_.stream_); });
}

std::vector<double> RoundRace::time(std::span<const std::size_t> routes) {
    if (!filler_) filler_ = row([&](int i) { fill(i); });
    std::vector<DecodeGraphExecutable*> rows{&filler_->graph};
    for (const std::size_t r : routes) rows.push_back(&rows_.at(r).graph);
    return timer_.time(rows);
}

} // namespace ninferno::ops::detail::generic
