#pragma once

// The load-time tuners' timer (ops/generic/generic_tune.cpp, ops/moe/moe_tune.cpp): a call after a
// cold-L2 flush, the median of its timed repetitions after untimed warm-up ones.
//
// The flush reads a buffer of 2x L2 (at most 256 MiB) zeroed once. A cudaMemsetAsync over it would
// evict the timed call's lines too but leave up to the whole L2 dirty, and the timed call would pay
// the write-back to DRAM (RTX 4090: a 15 MB streaming read 27.6 us after a memset flush, 19.6 us
// after a read flush; the benches' L2FlushBuffer reads too). Where the device has no room for the
// buffer, the times read a warm L2: the ranking mostly holds.

#include "core/arena.h"
#include "core/filler_step.h"
#include "ninferno/option_enums.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno {

// A tuner summary's time: microseconds with one decimal.
[[nodiscard]] inline std::string format_us(double us) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", us);
    return text;
}

// Brings the current device's board back to the clocks of its work before something is timed on
// `stream`, where it may have left them: one thread holds the stream for 0.4 s, and what is
// launched behind it waits. A board lowers its clocks while it works less than about half the time
// (a third does not hold them, a half does). After two seconds of that its arithmetic takes 1.43
// times as long on an RTX 2080 Ti, 1.09 on an RTX 4090 and an RTX 3060, 1.05 to 1.08 on an RTX
// 3090, an RTX 4070 Ti and an RTX 4070 Ti SUPER, and reads of memory 1.00 to 1.01 (an RTX 5090
// and an RTX 5070 Ti kept their clocks through ten seconds of rest); and the work that follows
// runs so for its first 80 to 300 ms, however much of it there is. A single thread's ends that as
// soon, and takes no warp slot from what is timed behind it
// (tools/bench/board_wake/board_wake.cu).
//
// Nothing is launched while the board is known to be at work: for 1.5 s behind a hold, and behind
// a TuneTimer's samples for as long as they keep it working half of the time. A TuneTimer calls
// this before its samples. A timing of another kind does before its first launch: a start leaves
// its board with nothing for a second and more before it times (the host captures the graphs of
// the prefill widths), beside other work on the host for two to five. True where it held.
bool wake_board(cudaStream_t stream);

class TuneTimer {
public:
    TuneTimer(cudaStream_t stream, int warm, int reps);
    ~TuneTimer();
    TuneTimer(const TuneTimer&)            = delete;
    TuneTimer& operator=(const TuneTimer&) = delete;

    // The median of `reps` timed run(stream) calls past `warm` untimed ones, each after a flush.
    template <class Run>
    float median_us(Run&& run) {
        woke_ = wake_board(stream_);
        for (int r = 0; r < warm_ + reps_; ++r) {
            flush();
            lead();
            record(start_[static_cast<std::size_t>(r)]);
            run(stream_);
            record(stop_[static_cast<std::size_t>(r)]);
        }
        return median();
    }

    // One timed run(i, stream) for each i below `count` (at most warm + reps), each after a flush:
    // the times of a turn between several candidates, in their order.
    template <class Run>
    std::vector<double> each_us(std::size_t count, Run&& run) {
        woke_ = wake_board(stream_);
        for (std::size_t i = 0; i < count; ++i) {
            flush();
            record(start_.at(i));
            run(i, stream_);
            record(stop_.at(i));
        }
        return elapsed_us(0, count);
    }

    // Launches what a model's round leaves of a kernel's traces before it runs the kernel again: a
    // read of one L2 of other bytes, less the `projection` bytes that project(i) reads behind it,
    // and 132 KB of straight code. `i` counts the launches of a row (core/filler_step.h).
    //
    // A kernel launched over and over finds its code in the caches. In a round the other calls'
    // kernels have taken its place on the multiprocessors and their weights its place in the L2,
    // and it comes from memory each time: ggml's vector kernel of a K = 17408 projection, 100 to
    // 200 KB of code, took 4 to 8 us more in a round of other calls than in a row of its own on
    // an RTX 3060 and an RTX 3090, 5 to 15 us more on an RTX 5090, 6 to 20 us on an RTX 4070 Ti.
    void evict(int i, std::size_t projection = 0);

    // Launches a projection that writes `bytes` at `x` after it has read `projection` bytes of
    // memory, one L2 at most. `release`: the next launch may start under it (core/pdl.cuh). It
    // holds its SMs under the split of their memory that kernels with shared memory ask for: beside
    // another split none of those starts.
    void project(void* x, std::size_t bytes, std::size_t projection, int i, bool release);

    // A wait of `us` microseconds on the stream before each sample's start, outside the timed
    // window (0, the default: none): a sample of many short calls is enqueued by the host while
    // the GPU waits, so the times are the GPU's and not the host's launch rate.
    void set_lead_us(double us) noexcept { lead_us_ = us; }

    // Whether each sample follows an L2 flush: false where the buffer could not be had (no L2
    // reported, no room), and the samples then read a warm L2.
    [[nodiscard]] bool flushes() const noexcept { return flush_.bytes > 0; }

    // Whether the last samples followed a wake of the board (wake_board): those before them were
    // timed on a board that worked too little to keep its clocks.
    [[nodiscard]] bool woke() const noexcept { return woke_; }

private:
    void flush();
    [[nodiscard]] FillerStep filler(std::size_t projection, int i) const;
    void lead();
    void record(cudaEvent_t event);
    // Waits for the stream, and tells how long the samples kept the board at work (wake_board).
    std::vector<double> elapsed_us(std::size_t first, std::size_t count);
    float median();

    cudaStream_t stream_;
    int warm_, reps_;
    double lead_us_ = 0.0;
    bool woke_      = false;
    DeviceBuffer flush_;
    std::vector<cudaEvent_t> start_, stop_;
};

} // namespace ninferno
