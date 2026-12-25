#pragma once

// Measurements at a board's own clocks. A board that is cooled badly lowers its clocks under a load
// of seconds: an RTX 4070 Ti of the lab goes from 2,760 MHz to 810 .. 1,400 at 70 C, ten seconds
// into its load, and stays there for a minute and a half. What is timed then is the fan's, and of
// two things timed in turn the second loses to the first.

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <utility>

namespace ninferno {

// What the driver counts of it (NVML's clocks event reasons, the software's and the hardware's
// thermal slowdown together).
class HeatSource {
public:
    virtual ~HeatSource() = default;
    // Whether heat holds the clocks down now; false where the driver does not say.
    [[nodiscard]] virtual bool slowed() const = 0;
    // The seconds of it so far, from any start: they grow when it holds them. nullopt where the
    // driver says nothing. The driver's counters add a stretch when the stretch ends: slowed()
    // tells of the one that lasts.
    [[nodiscard]] virtual std::optional<double> seconds() const = 0;
};

// The driver's, of a CUDA ordinal. Without NVML, or a card it does not know: never slowed.
[[nodiscard]] std::unique_ptr<HeatSource> board_heat(int device);

// Takes a measurement again when heat slowed it, after a rest of ten seconds that doubles with
// each slowed one in a row. What runs first after a rest is not kept: a board comes back from its
// idle clocks in 80 to 300 ms (tools/bench/board_wake). Four tries a measurement and five minutes
// of rest in all: a board that never cools is measured as it is, and slowed() says how often.
class CoolRuns {
public:
    using Milliseconds                   = std::chrono::milliseconds;
    static constexpr int kTries          = 4;
    static constexpr Milliseconds kRest  = std::chrono::seconds(10);
    static constexpr Milliseconds kInAll = std::chrono::minutes(5);

    explicit CoolRuns(
        std::unique_ptr<HeatSource> heat,
        std::function<void(Milliseconds)> sleep =
            [](Milliseconds t) { std::this_thread::sleep_for(t); })
        : heat_(std::move(heat)), sleep_(std::move(sleep)) {}

    // The result of the last try.
    template <class Run>
    auto operator()(Run&& run) {
        Milliseconds rest = kRest;
        if (heat_->slowed() && cool(rest)) { (void)run(); }
        for (int tried = 1;; ++tried) {
            const auto before = heat_->seconds();
            auto result       = run();
            if (!heat_->slowed() && heat_->seconds() == before) { return result; }
            if (tried == kTries || !cool(rest)) {
                ++slowed_;
                return result;
            }
            (void)run();
            ++again_;
            rest *= 2;
        }
    }

    [[nodiscard]] int again() const noexcept { return again_; } // measurements taken again

    [[nodiscard]] int slowed() const noexcept { return slowed_; } // and kept slowed

    [[nodiscard]] double rested_seconds() const noexcept {
        return std::chrono::duration<double>(rested_).count();
    }

private:
    // Rests, unless that takes it past kInAll.
    bool cool(Milliseconds rest) {
        if (rested_ + rest > kInAll) { return false; }
        sleep_(rest);
        rested_ += rest;
        return true;
    }

    std::unique_ptr<HeatSource> heat_;
    std::function<void(Milliseconds)> sleep_;
    Milliseconds rested_{0};
    int again_  = 0;
    int slowed_ = 0;
};

} // namespace ninferno
