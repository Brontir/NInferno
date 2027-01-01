#pragma once

// Whether the thread that launches GPU work should sleep until that work ends rather than spin on
// it. Spinning wakes up at once and keeps the core's clock up, so on a host with a core to spare
// it is the faster wait. Where every core is busy the scheduler counts a spinning thread as one
// more busy program and gives its core away for milliseconds at a time, during which a finished
// round waits for its successor; a sleeping thread has used no CPU and gets a core as soon as the
// GPU is done.
//
// Which of the two holds is a fact Linux keeps: the time a thread was ready to run and had no core
// (/proc/thread-self/schedstat, its second number). The rule reads it once in a window, never in
// every round. It moves only when the host returns from a wait, never what a round computes.
// Elsewhere (Windows, a kernel without the file) and under a CPU quota, which stops a thread
// whatever it does, nothing is read and RoundPacing's probes choose alone.

#include <chrono>
#include <cstdint>

namespace ninferno {

// The rule over the readings.
class HostCpuWait {
public:
    using Clock = std::chrono::steady_clock;

    // Readings are at least this far apart. A pair much further apart spans a pause (no request),
    // and says nothing.
    static constexpr double kWindowSeconds = 0.25;
    static constexpr double kPauseSeconds  = 1.0;
    // The thread starts to sleep after a window in which it had no core for more than kBusyShare
    // of the time: 5 ms, more than one turn of another program (3 ms). It spins again after
    // kFreeWindows windows in a row with less than kFreeShare. On 28 logical cores a spinning
    // thread waited 0.02 % of the time beside 14 busy programs and 2 to 18 % beside 28; a sleeping
    // one 0.8 to 2 % beside 28, and less than 0.02 % on an idle host.
    static constexpr double kBusyShare          = 0.02;
    static constexpr double kFreeShare          = 0.002;
    static constexpr std::uint32_t kFreeWindows = 8;

    [[nodiscard]] bool sleeps() const noexcept { return sleeps_; }

    // Whether the next reading is due at `now`.
    [[nodiscard]] bool due(Clock::time_point now) const noexcept {
        return !read_ || std::chrono::duration<double>(now - last_).count() >= kWindowSeconds;
    }

    // A reading at `now`: the nanoseconds the thread has waited for a core since it began.
    void read(std::uint64_t waited_ns, Clock::time_point now) noexcept {
        const double span = std::chrono::duration<double>(now - last_).count();
        if (read_ && span > 0.0 && span <= kPauseSeconds && waited_ns >= waited_ns_) {
            const double share = static_cast<double>(waited_ns - waited_ns_) * 1e-9 / span;
            free_              = share < kFreeShare ? free_ + 1 : 0;
            if (share > kBusyShare) { sleeps_ = true; }
            if (free_ >= kFreeWindows) { sleeps_ = false; }
        }
        read_      = true;
        last_      = now;
        waited_ns_ = waited_ns;
    }

    // Another thread waits from now on: its readings start again, the wait chosen stays.
    void another_thread() noexcept { read_ = false; }

private:
    bool sleeps_ = false;
    bool read_   = false;
    Clock::time_point last_{};
    std::uint64_t waited_ns_ = 0;
    std::uint32_t free_      = 0;
};

} // namespace ninferno
