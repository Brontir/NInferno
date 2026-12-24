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

class TuneTimer {
public:
    TuneTimer(cudaStream_t stream, int warm, int reps);
    ~TuneTimer();
    TuneTimer(const TuneTimer&)            = delete;
    TuneTimer& operator=(const TuneTimer&) = delete;

    // The median of `reps` timed run(stream) calls past `warm` untimed ones, each after a flush.
    template <class Run>
    float median_us(Run&& run) {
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
        for (std::size_t i = 0; i < count; ++i) {
            flush();
            record(start_.at(i));
            run(i, stream_);
            record(stop_.at(i));
        }
        return elapsed_us(0, count);
    }

    // Launches what a model's round leaves of a kernel's traces before it runs the kernel again: a
    // read of one L2 of other bytes and 132 KB of straight code. `i` counts the launches of a row.
    //
    // A kernel launched over and over finds its code in the caches. In a round the other calls'
    // kernels have taken its place on the multiprocessors and their weights its place in the L2,
    // and it comes from memory each time: ggml's vector kernel of a K = 17408 projection, 100 to
    // 200 KB of code, took 4 to 8 us more in a round of other calls than in a row of its own on
    // an RTX 3060 and an RTX 3090, 5 to 15 us more on an RTX 5090, 6 to 20 us on an RTX 4070 Ti.
    void evict(int i);

    // Launches a kernel that writes `bytes` at `x`, for the next launch to find in the L2.
    void write(void* x, std::size_t bytes);

    // The same as a projection does that is written to be followed (core/pdl.cuh): the next launch
    // may start at once, and waits for what this one writes at its end. Under it a dependent's
    // launch and the first read of its code cost nothing. Its weight does: until the end this one
    // reads `read` bytes of memory, of what evict(i) left alone and one L2 at most. Beside a kernel
    // that only took its time a route's first reads were free, and the routes that make the most
    // of them before they wait won: Gemma 4 E4B's 2560x10240 of Q6_K on an RTX 5090, r8.w8r2
    // against r8.w8r1, -4.6 us, where a round takes 0.4 more with it.
    void write_late(void* x, std::size_t bytes, std::size_t read, int i);

    // Launches one thread that holds the stream for `us` microseconds, for a kernel of another
    // stream to take its SMs meanwhile.
    void wait(double us);

    // A wait of `us` microseconds on the stream before each sample's start, outside the timed
    // window (0, the default: none): a sample of many short calls is enqueued by the host while
    // the GPU waits, so the times are the GPU's and not the host's launch rate.
    void set_lead_us(double us) noexcept { lead_us_ = us; }

    // Whether each sample follows an L2 flush: false where the buffer could not be had (no L2
    // reported, no room), and the samples then read a warm L2.
    [[nodiscard]] bool flushes() const noexcept { return flush_.bytes > 0; }

private:
    void flush();
    void lead();
    void record(cudaEvent_t event);
    std::vector<double> elapsed_us(std::size_t first, std::size_t count); // waits for the stream
    float median();

    cudaStream_t stream_;
    int warm_, reps_;
    double lead_us_ = 0.0;
    DeviceBuffer flush_;
    std::vector<cudaEvent_t> start_, stop_;
};

} // namespace ninferno
