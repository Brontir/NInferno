// CoolRuns (core/board_heat.h): a measurement that heat slowed is taken again after a rest, and a
// board that never cools does not hold it up for good.

#include "core/board_heat.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using ninferno::CoolRuns;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (ok) { return; }
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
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
        expect(cool([&] { return ++ran; }) == 1 && board.rests.empty() && cool.again() == 0 &&
                   cool.slowed() == 0,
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
                   cool.slowed() == 0 && cool.rested_seconds() == 30,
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
        expect(cool(slowed) == 2 * CoolRuns::kTries - 1 && cool.slowed() == 1 &&
                   cool.again() == 3 && cool.rested_seconds() == 70,
               "a board that never cools keeps its fourth try");
        for (int i = 0; i < 20; ++i) { (void)cool(slowed); }
        expect(cool.rested_seconds() <= 300 && cool.slowed() == 21,
               "and rests five minutes in all, rested " + std::to_string(cool.rested_seconds()));
    }
    {
        // A driver that does not count: only what lasts at the request's end is seen.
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
    }
    if (failures != 0) { return 1; }
    std::printf("board heat: a slowed measurement is taken again, for five minutes of rest\n");
    return 0;
}
