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
constexpr int kRowsAtOnce           = 64; // the rows of one time() call
constexpr std::size_t kScratchAlign = 256;
// A board that has rested this long has lowered its clocks, and takes about so long to raise them.
constexpr std::chrono::milliseconds kRest{50};
constexpr std::chrono::milliseconds kWarm{150};
// The activations of a call come from the layer's norm, or from another projection where the call
// adds to the residual (a feed-forward's or an attention's last) or reads more values than any
// model's hidden state has.
constexpr std::int32_t kWidestHidden = 8192;
// A companion takes its SMs while they are idle, as at the start of a round, whose first kernels
// are small. On one the filler's reads hold it would keep the split of shared memory they run under
// for the whole row, and no kernel with shared memory would start beside it.
constexpr double kSettleUs = 50;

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

void RoundTimer::raise_clocks(DecodeGraphExecutable& row) {
    using Clock      = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (start - busy_ < kRest) return;
    while (Clock::now() - start < kWarm) {
        row.launch(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

std::size_t round_race_bytes(const TimedCall& call, int launches) {
    const std::size_t l2_bytes = device_class().l2_bytes;
    return scratch_bytes(call, launches, l2_bytes) + 2 * l2_bytes; // and the timer's flush
}

RoundRace::RoundRace(RoundTimer& timer, const TimedCall& c, int launches, bool beside)
    : timer_(timer), call_(c.call), own_(c.own), launches_(launches), before_bytes_(c.before_bytes),
      weights_(c.weights) {
    if (const auto shape = weight_walk_rule(device_class()); beside && shape) {
        if (!timer.companion_) {
            timer.companion_ = std::make_unique<WeightWalk>(WeightWalkShape{
                .blocks = shape->blocks, .warps = shape->warps, .ahead_bytes = shape->ahead_bytes});
        }
        companion_ = timer.companion_.get();
    }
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
    timer.evict(i);
    // More than a companion's window, so that it leaves the next launch's weight alone.
    WeightWalk::passes(timer_.stream_, device_class().l2_bytes);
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
    // A companion leaves the last call it follows alone, and a warp of it the last that has a share
    // for it. So a row ends with two that no kernel begins, with a share for every warp and nothing
    // to read, behind all the fillers' bytes: the companion waits for the first of them, in its
    // places, to the row's end, whichever kernel the row launches and in a row of the filler alone.
    const int warps = companion_ == nullptr ? 0 : companion_->warps();
    const WalkCall last{
        .rows = 32 * warps, .tile_rows = 32, .tiles = warps, .steps = 1, .shares = warps};
    Row r;
    r.definition.capture(
        timer_.stream_,
        [&] {
            if (companion_ != nullptr) timer_.timer_.wait(kSettleUs);
            for (int i = 0; i < launches_; ++i) launch(i);
            for (int i = 0; i < 2; ++i) { (void)WeightWalk::marks(timer_.stream_, last); }
        },
        companion_);
    r.graph.instantiate(r.definition);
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
    timer_.raise_clocks(*rows.back());
    auto us      = timer_.timer_.each_us(rows.size(),
                                         [&](std::size_t i, cudaStream_t s) { rows[i]->launch(s); });
    timer_.busy_ = std::chrono::steady_clock::now();
    return us;
}

} // namespace ninferno::ops::detail::generic
