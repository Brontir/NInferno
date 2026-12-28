// CoolRuns (core/board_heat.h): a measurement that heat slowed is taken again after a rest, and a
// board that never cools cannot supply a timing.

#include "core/board_heat.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using ninferno::CoolRuns;
using ninferno::ThermalSlowdown;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (ok) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

template <class Run>
void expect_slowdown(Run run, const std::string& what) {
    try {
        run();
    } catch (const ThermalSlowdown&) { return; }
    expect(false, what);
}

// The driver's word as the test sets it.
struct Board {
    bool slowed = false;
    std::optional<double> seconds{100.0};
    std::vector<double> rests;
};

struct Told final : ninferno::HeatSource {
    explicit Told(Board& b) : board(b) {}

    bool slowed() const override { return board.slowed; }

    std::optional<double> seconds() const override { return board.seconds; }

    Board& board;
};

CoolRuns runs_on(Board& board) {
    return CoolRuns(std::make_unique<Told>(board), [&board](CoolRuns::Milliseconds t) {
        board.rests.push_back(std::chrono::duration<double>(t).count());
        board.slowed = false; // a rest cools it
    });
}

} // namespace

int main() {
    {
        Board board;
        auto cool = runs_on(board);
        int ran   = 0;
        expect(cool([&] { return ++ran; }) == 1 && board.rests.empty() && cool.again() == 0,
               "a cool board is measured once");
    }
    {
        // A stretch that ended inside the request, then one that still lasts at its end.
        Board board;
        auto cool        = runs_on(board);
        int ran          = 0;
        const int result = cool([&] {
            ++ran;
            if (ran == 1) { *board.seconds += 0.5; }
            if (ran == 3) { board.slowed = true; }
            return ran;
        });
        expect(result == 5 && board.rests == std::vector<double>{10, 20} && cool.again() == 2 &&
                   cool.rested_seconds() == 30,
               "a slowed request runs again after 10 s and 20 s of rest, the first of each not "
               "kept: ran " +
                   std::to_string(ran));
    }
    {
        // Hot before it starts: the engine's own start heated it.
        Board board;
        board.slowed = true;
        auto cool    = runs_on(board);
        int ran      = 0;
        expect(cool([&] { return ++ran; }) == 2 && board.rests == std::vector<double>{10} &&
                   cool.again() == 0,
               "a board that is slowed already rests and wakes before the first try");
    }
    {
        Board board;
        auto cool         = runs_on(board);
        int ran           = 0;
        const auto slowed = [&] {
            *board.seconds += 1;
            return ++ran;
        };
        expect_slowdown([&] { (void)cool(slowed); }, "a fourth slowed try must not be used");
        expect(ran == 2 * CoolRuns::kTries - 1 && cool.again() == 3 &&
                   board.rests == std::vector<double>{10, 20, 40},
               "exactly four tries and three warm-ups on a board that never cools");
    }
    {
        // A load pass has its own short warm-up. Only the successful pass counts.
        Board board;
        auto cool  = runs_on(board);
        int passes = 0, wakes = 0;
        const auto pass = [&] {
            if (++passes < CoolRuns::kTries) { ++*board.seconds; }
            return passes;
        };
        expect(cool(pass, [&] { ++wakes; }) == 4 && passes == 4 && wakes == 3,
               "a fourth clean pass is kept without warming up on the full corpus");
    }
    {
        // Each measurement settles on its second try. Rest is shared across all of them.
        Board board;
        auto cool  = runs_on(board);
        int passes = 0, wakes = 0;
        const auto pass = [&] {
            if (++passes % 2 == 1) { ++*board.seconds; }
            return passes;
        };
        const auto measure = [&] { return cool(pass, [&] { ++wakes; }); };
        for (int i = 1; i <= 30; ++i) {
            expect(measure() == 2 * i, "the last ten seconds of rest are available too");
        }
        expect_slowdown(measure, "a pass cannot rest beyond the tune's five minutes");
        board.slowed = true;
        expect_slowdown(measure, "an already hot board cannot start with no rest left");
        expect(cool.rested_seconds() == 300 && passes == 61 && wakes == 30,
               "neither the last slowed pass nor a hot start gets an extra attempt");
    }
    {
        // Without counters we can still see the flag at either end of the request.
        Board board;
        board.seconds.reset();
        auto cool = runs_on(board);
        int ran   = 0;
        expect(cool([&] { return ++ran; }) == 1 && cool.again() == 0, "no counters, no slowdown");
        ran = 0;
        expect(cool([&] {
                   board.slowed = ran++ == 0;
                   return ran;
               }) == 3,
               "no counters, a slowdown at the end");
        // The warm-up itself can heat the board again. A pass starting hot is tainted
        // even when the flag clears before it ends and there are no counters.
        board.slowed    = true;
        int wakes       = 0;
        ran             = 0;
        const auto wake = [&] { board.slowed = ++wakes == 1; };
        expect(cool(
                   [&] {
                       board.slowed = false;
                       return ++ran;
                   },
                   wake) == 2 &&
                   wakes == 2,
               "a pass starting hot after warm-up runs again");
    }
    if (failures != 0) { return 1; }
    std::printf("board heat: retries, shared rest budget and refusal of slowed samples passed\n");
    return 0;
}
