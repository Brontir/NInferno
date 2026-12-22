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

// Launches kernels that compute nothing and are 132 KB of straight code together. A kernel launched
// after them fetches its own code from memory, as inside a model's round, where the other kernels
// of a layer have pushed it out of the multiprocessors' instruction caches. Timed after itself a
// kernel finds its code there: ggml's vector kernel of a K = 17408 projection, 110 to 130 KB, took
// 4 to 8 us less that way on an RTX 3060 and an RTX 3090 than in a round of other calls.
void launch_foreign_code(cudaStream_t stream);

} // namespace ninferno
