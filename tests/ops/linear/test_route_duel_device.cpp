// A start's duels on a device (ops/generic/route_duel_run.h): the calls a graph captures are
// recorded with their layers' weights and an eager or prefill call is not; a duel times the menu
// and keeps one of it; the selection then answers with the winner; a second start reads the file,
// times nothing and selects alike. A call past the seconds or the memory, and every call of a start
// that shares the board with other work, keeps its route, and the next start times it. A call its
// shape's own kernel runs is timed on that kernel too, and goes where the winner says. Beside a
// companion (core/weight_walk.h) the rounds recorded decide on the ring tile first.
#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/per_device.h"
#include "core/tune_timer.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/route_table.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring_shape.h"
#include "ops/generic/registered_claim.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_duel_run.h"
#include "ops/generic/route_query.h"
#include "ops/linear/linear_registry.h"
#include "support/temp_dir.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::test;
using namespace ninferno::test::linear;
namespace generic = ninferno::ops::detail::generic;
using namespace generic;

constexpr std::int32_t kRows = 1024, kValues = 5120, kTokens = 4;
constexpr DuelLimits kEnough{.seconds = 10, .bytes = std::size_t{1} << 30};
constexpr int kStarts = 3; // of a call that needs the board to itself, at most

int failures = 0;

void check(bool ok, std::string_view what) {
    if (ok) return;
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

struct Layer {
    quantized_weight::PackedWeight host;
    DeviceBuffer payload;
    Weight weight;

    Layer(QType qtype, std::int32_t rows, std::int32_t values, std::uint32_t seed)
        : host(quantized_weight::make_patterned_weight(qtype, rows, values, seed)),
          payload(host.payload.size()) {
        payload.copy_from_host(host.payload.data(), payload.bytes);
        weight = host.device_weight(payload.p);
    }
};

std::vector<Layer> three_layers(QType qtype, std::int32_t rows, std::int32_t values) {
    std::vector<Layer> layers;
    for (std::uint32_t seed = 1; seed <= 3; ++seed) layers.emplace_back(qtype, rows, values, seed);
    return layers;
}

// Captures `launch` of each layer into a graph that never runs.
template <class Launch>
void capture(const std::vector<Layer>& layers, cudaStream_t stream, Launch&& launch) {
    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    for (const Layer& layer : layers) launch(layer.weight);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_check(cudaGraphDestroy(graph), "destroy");
}

// Another program's work on the board while it lives: a copy in video memory and kernels on every
// multiprocessor, one to eight times over in no order, then a pause, by the board's clock. By the
// host's it slept too long beside a build on every thread of the machine.
//
// A row is told as lengthened by the fastest of its kind, so no two rows may meet the same work.
// With a millisecond of work and one of pause a row was all inside the work or all outside, and a
// route whose rows all were inside showed nothing. With 100 us of each every row of an RTX 5090
// held two or three of both: all took 2.7 times as long, none was longer than another, and 16
// starts of 40 took the board for a quiet one (#2349). They kept the winner of the quiet board,
// nine of the nine looked at. Beside work of no one length none of 32 starts did so.
//
// The copy alone takes the memory and leaves the multiprocessors to the duel: beside it an RTX
// 2080 Ti at the clocks of its work kept its pace in all 16 duels of a start and showed 1 to 20 %
// of the rows lengthened, under what tells a busy board, twice of two. A start was called busy
// there only while the board still raised its clocks under the duels (3 to 13 of 16 off the pace,
// one start of six not), which a wake before the first row ends (core/tune_timer.h). With the
// kernels 49 to 91 % of the rows were lengthened, twenty starts of twenty.
class OtherWork {
public:
    explicit OtherWork(int device) : thread_([this, device] { run(device); }) {
        while (!started_) std::this_thread::yield();
    }

    ~OtherWork() {
        stop_ = true;
        thread_.join();
    }

private:
    void run(int device) {
        constexpr std::size_t kBytes = std::size_t{32} << 20;
        cuda_check(cudaSetDevice(device), "device");
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreate(&stream), "stream");
        {
            DeviceBuffer from(kBytes), to(kBytes);
            TuneTimer turns(stream, 0, 64);
            int turn = 0;
            for (; !stop_; started_ = true) {
                turns.set_lead_us(turns.median_us([&](cudaStream_t s) {
                    // The top three bits of a multiplicative hash of the turn.
                    const auto times =
                        1U + (static_cast<std::uint32_t>(turn++) * 2654435761U >> 29U);
                    for (std::uint32_t i = 0; i < times; ++i) {
                        cuda_check(
                            cudaMemcpyAsync(to.p, from.p, kBytes, cudaMemcpyDeviceToDevice, s),
                            "copy");
                        turns.evict(static_cast<int>(i % 2));
                    }
                }));
            }
        }
        cuda_check(cudaStreamDestroy(stream), "destroy stream");
    }

    std::atomic<bool> started_{false}, stop_{false};
    std::thread thread_;
};

// A start of the engine: it has what the earlier ones wrote, not what they kept in memory.
// `companion`: its rounds run beside one.
void start(const std::filesystem::path& directory, std::string_view driver,
           bool companion = false) {
    set_route_duel({}, {}, "");
    set_route_duel({.timing = TuneMode::On, .tiles = RoundTiles::Auto, .companion = companion},
                   directory, driver);
}

// The duels of a start that has the board to itself. One that does not keeps no winner, and the
// next one times the calls again: here a second later.
DuelReport quiet_start(std::span<const RecordedCall> calls, cudaStream_t stream) {
    auto report = hold_duels(calls, kEnough, stream);
    for (int more = kStarts - 1; report.busy && more > 0; --more) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        report = hold_duels(calls, kEnough, stream);
    }
    std::cout << report.lengthened << " of " << report.rows << " rows lengthened, "
              << report.retaken << " turns taken again, " << report.unsettled
              << " waits without a pace, " << report.unpaced
              << " calls whose duel the board left its pace in\n";
    return report;
}

// What an op reserves for a registered shape's calls holds every route a duel may set against the
// shape's own kernel: a winner without room would leave the call to a route that nothing timed.
void check_own_workspace() {
    using ops::LinearPolicy;
    for (const auto& [qtype, policy] : {std::pair{QType::Q8_G32_FP16, LinearPolicy::A16Only},
                                        std::pair{QType::Q8_G32_FP16, LinearPolicy::AllowA8},
                                        std::pair{QType::NVFP4, LinearPolicy::AllowA8}}) {
        const Problem problem{qtype, policy, 12288, 2048, Epilogue::Store};
        for (std::int32_t tokens = 1; tokens <= kRingMaxColumns; ++tokens) {
            const auto reserved = registered_workspace_bytes(problem, tokens, tokens);
            for (const Route r :
                 duel_menu_query(device_class(), problem, tokens, 1, false, 0).routes) {
                const auto taken = executed_workspace_bytes(r, true, qtype, problem.k, problem.n,
                                                            problem.epilogue, tokens);
                check(taken <= reserved, "a registered shape's calls have room for " +
                                             route_name(r) + " at " + std::to_string(tokens) +
                                             " tokens: " + std::to_string(taken) + " bytes, " +
                                             std::to_string(reserved) + " reserved");
            }
        }
    }
}

// The call of a registered Q8_G32 shape below the ring tile's band, which the own kernel of the
// shape runs without a duel.
void check_own(cudaStream_t stream) {
    constexpr std::int32_t rows = 2048, values = 4096, tokens = 4;
    const Problem problem{QType::Q8_G32_FP16, ops::LinearPolicy::A16Only, rows, values,
                          Epilogue::Store};
    const auto layers = three_layers(problem.qtype, rows, values);
    DeviceBuffer x_values(static_cast<std::size_t>(values) * tokens * 2);
    DeviceBuffer out_values(static_cast<std::size_t>(rows) * tokens * 2);
    x_values.fill(0);
    Tensor x(x_values.p, DType::BF16, {values, tokens});
    Tensor out(out_values.p, DType::BF16, {rows, tokens});
    const auto claim = [&] {
        return ops::detail::linear_decision(layers.front().weight, problem.policy, tokens).claim;
    };
    const auto recorded = [&] {
        DenseCallRecorder recorder;
        capture(layers, stream, [&](const Weight& w) { ops::linear(x, w, out, stream); });
        return std::vector<RecordedCall>(recorder.calls().begin(), recorder.calls().end());
    };

    const TempDir directory("ninferno-route-duel-own");
    start(directory.path(), "1.0");
    auto calls = recorded();
    if (owned_bf16_emulated(problem.qtype)) {
        check(calls.size() == 1 && !calls[0].own && claim() == RegisteredClaim::Bf16Emulated,
              "without a BF16 MMA the generic path has the call of a registered shape");
        return;
    }
    check(calls.size() == 1 && calls[0].own && calls[0].launches == 3,
          "the call of a shape's own kernel is recorded with it");
    auto report       = quiet_start(calls, stream);
    const auto result = duel_result({problem, tokens, true});
    check(report.held == 1 && report.failed == 0 && result && result->times_us.size() > 1 &&
              result->times_us.front().first == kOwnKernel,
          "its duel times that kernel beside the routes");
    if (!result) return;
    for (const auto& [name, us] : result->times_us) std::cout << name << ' ' << us << " us\n";
    const bool moved = result->route.has_value();
    check(claim() == (moved ? RegisteredClaim::Duel : RegisteredClaim::Owned),
          "the call goes where the winner says");

    start(directory.path(), "1.0");
    calls  = recorded();
    report = hold_duels(calls, kEnough, stream);
    check(calls.size() == 1 && static_cast<bool>(calls[0].own) != moved && report.known == 1 &&
              report.known_changed == moved && report.held == 0,
          "and the next start launches it there, says so and times nothing");
    set_route_duel({}, {}, "");
}

// The wake of a board (core/tune_timer.h): behind a rest that takes one to the clocks it idles at,
// a timer's samples take what they took at work. Without the wake an RTX 2080 Ti's row took 1.24
// times as long. A board that serves slower for a reason of its own (the limit of its power, its
// heat) does so behind 800 ms of work too: the row is held against the slower of the two.
void check_wake(cudaStream_t stream) {
    constexpr std::size_t kRow = 32;
    TuneTimer timer(stream, 0, static_cast<int>(kRow));
    const auto row_us = [&] {
        auto us = timer.each_us(
            kRow, [&](std::size_t i, cudaStream_t) { timer.evict(static_cast<int>(i)); });
        std::ranges::nth_element(us, us.begin() + kRow / 2);
        return us[kRow / 2];
    };
    const auto at_work = [&] {
        using Clock      = std::chrono::steady_clock;
        const auto until = Clock::now() + std::chrono::milliseconds(800);
        double us        = row_us();
        while (Clock::now() < until) us = row_us();
        return us;
    };
    const double before = at_work();
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    const double woken = row_us();
    const bool held    = timer.woke();
    (void)row_us();
    const bool held_again = timer.woke();
    const double after    = at_work();
    check(held, "behind a rest a hold of the stream comes before a timer's samples");
    check(woken < 1.08 * std::max(before, after), "which run at the clocks of work again");
    check(!held_again, "and a board at work is not held");
}

// A start's line names the calls whose timing the board left its pace in, and those it timed
// while it was still coming to its pace.
void check_line() {
    DuelReport report;
    report.held    = 20;
    report.changed = 3;
    report.unpaced = 1;
    report.seconds = 0.6;
    check(report.text() == "route duel: 20 calls timed in 0.6 s, 3 took another route; the board "
                           "left its pace in the timing of 1 call, left to the next start",
          "a start says how many calls a board that left its pace took from its duels");
    report.held    = 0;
    report.unpaced = 2;
    check(
        report.text() ==
            "route duel: the board left its pace in the timing of 2 calls, left to the next start",
        "and says so where it timed nothing else");
    report.busy          = true;
    report.rows          = 420;
    report.lengthened    = 65;
    report.duels         = 21;
    report.duels_unpaced = 18;
    report.seconds       = 2.4;
    check(report.text() == "route duel: the GPU kept no pace, hot or busy with other work, and "
                           "2.4 s of timing decided nothing; every route stays, and the next "
                           "start times again",
          "a start that lost the pace in most duels says that it kept no winner");
    report.lengthened = 120;
    check(report.text().starts_with("route duel: the GPU was busy with other work, and 2.4 s"),
          "and one whose rows other work lengthened says that");
    DuelReport woken;
    woken.held    = 21;
    woken.changed = 5;
    woken.again   = 3;
    woken.seconds = 0.7;
    check(woken.text() == "route duel: 21 calls timed in 0.7 s, 5 took another route; the board "
                          "was still coming to its pace under 3 calls, timed again",
          "a start says how many calls it timed again behind a board that came to its pace late");
    woken.again_left = 2;
    check(woken.text() == "route duel: 21 calls timed in 0.7 s, 5 took another route; the board "
                          "was still coming to its pace under 5 calls, 3 timed again, 2 left to "
                          "the next start",
          "and how many of them the seconds left to the next start");
    woken.again = 0;
    check(woken.text().ends_with("the board was still coming to its pace under 2 calls, left to "
                                 "the next start"),
          "which it does not call timed again where none was");
    DuelReport none;
    none.left = none.not_worth = 48;
    check(none.text() == "route duel: no call timed: the 48 calls with another kernel to try "
                         "would save too little together",
          "a start whose calls are not worth a duel says why it timed none");
    none.not_worth = 0;
    check(none.text() == "route duel: no call timed",
          "and one that had no time for them says only that");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    const auto& device = device_class();
    const ops::ScopedRoutePolicy policy(RoutePolicy::Relative);
    const Problem problem{QType::GGML_Q4_K, ops::LinearPolicy::AllowA8, kRows, kValues,
                          Epilogue::Store};
    const TempDir directory("ninferno-route-duel");
    start(directory.path(), "1.0");
    if (duel_menu_query(device, problem, kTokens, 1, false, 0).routes.size() < 2) {
        // The routes have no order to try; a shape's own kernel still duels the walk's.
        std::cout << "the ranking scores nothing on this board: only the duels of own kernels\n";
        cudaStream_t own_stream = nullptr;
        cuda_check(cudaStreamCreate(&own_stream), "stream");
        check_own_workspace();
        check_line();
        check_own(own_stream);
        cuda_check(cudaStreamDestroy(own_stream), "destroy stream");
        if (failures == 0) std::cout << "route duel on a device: ok\n";
        return failures == 0 ? 0 : 1;
    }
    const auto selected = [&] {
        return *route_answer_query(device, problem.qtype, problem.policy, problem.epilogue,
                                   problem.n, problem.k, kTokens);
    };

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "stream");
    const auto layers = three_layers(problem.qtype, kRows, kValues);
    DeviceBuffer x_values(static_cast<std::size_t>(kValues) * kTokens * 2);
    DeviceBuffer out_values(static_cast<std::size_t>(kRows) * kTokens * 2);
    x_values.fill(0);
    Tensor x(x_values.p, DType::BF16, {kValues, kTokens});
    Tensor out(out_values.p, DType::BF16, {kRows, kTokens});
    DeviceArena workspace(std::max<std::size_t>(
        workspace_capacity_bytes(problem, &layers.front().weight, kTokens, kTokens), 256));

    const auto captured = [&] {
        capture(layers, stream, [&](const Weight& w) {
            workspace.reset();
            generic::linear(x, w, out, problem.policy, &workspace, stream);
        });
    };

    std::vector<RecordedCall> calls;
    std::vector<TileRound> rounds;
    start(directory.path(), "1.0", true); // for the rounds: a companion beside them
    // Its route there is another than without one where the ranking puts the ring tile first: the
    // rounds decide about the tile beside a companion.
    const auto beside = selected();
    {
        DenseCallRecorder recorder;
        generic::linear(x, layers.front().weight, out, problem.policy, &workspace, stream);
        {
            const ops::ScopedPrefillRoutes prefill(true);
            captured();
        }
        check(recorder.calls().empty(), "an eager or prefill call is no round's");
        captured();
        calls.assign(recorder.calls().begin(), recorder.calls().end());
        {
            const ops::ScopedRoundLanes two(2, kTokens / 2);
            captured();
        }
        {
            // A verify of two tokens whose drafter's block is wider, and the first round once more,
            // for a longer context.
            const ops::ScopedRoundLanes drafted(1, 2);
            captured();
        }
        captured();
        rounds = tile_rounds(recorder);
    }
    check(calls.size() == 1 && calls[0].tokens == kTokens && calls[0].launches == 3 &&
              calls[0].weights.size() == 3,
          "the captured call is recorded once, with its launches and its layers' weights");

    start(directory.path(), "1.0");
    const auto without = selected();
    const auto kept    = [&] {
        return !duel_result({problem, kTokens}) && selected().route == without.route;
    };

    auto report = hold_duels(calls, {.seconds = 0, .bytes = kEnough.bytes}, stream);
    check(report.left == 1 && report.held == 0 && kept(),
          "a call past the seconds keeps its route");
    report = hold_duels(calls, {.seconds = kEnough.seconds, .bytes = 0}, stream);
    check(report.no_room == 1 && report.held == 0 && kept(),
          "a call whose rows find no memory keeps its route");
    {
        const OtherWork work(current_device_ordinal_or_none());
        report = hold_duels(calls, kEnough, stream);
    }
    std::cout << report.lengthened << " of " << report.rows << " rows lengthened by other work, "
              << report.duels_unpaced << " of " << report.duels
              << " duels off the board's pace beside it\n";
    check(report.busy && kept(), "a start beside other work keeps every route");
    if (failures != 0) {
        if (const auto times = duel_result({problem, kTokens})) {
            for (const auto& [name, us] : times->times_us)
                std::cerr << name << ' ' << us << " us\n";
        }
    }
    start(directory.path(), "1.0");
    check(kept(), "and writes none");

    report = quiet_start(calls, stream);
    check(report.held == 1 && report.failed == 0 && !report.busy &&
              report.known + report.left + report.no_room == 0,
          "the call is dueled");
    const auto result = duel_result({problem, kTokens});
    const auto menu   = duel_menu_query(device, problem, kTokens, 1, false, 0).routes;
    check(result && std::ranges::find(menu, *result->route) != menu.end() &&
              menu[0] == without.route,
          "a route of the menu wins, the call's own route first in it");
    check(result &&
              std::ranges::all_of(result->times_us,
                                  [](const auto& t) { return t.second > 0 && t.second < 1000; }),
          "every route of the menu has a launch's time");
    const auto winner = selected();
    check(result && winner.route == result->route && winner.evidence.source == "duel",
          "the selection answers with the winner");

    start(directory.path(), "1.0");
    check(selected().route == winner.route, "the file gives the next start the same route");
    report = hold_duels(calls, kEnough, stream);
    check(report.known == 1 && report.held == 0, "the next start times nothing");

    start(directory.path(), "2.0");
    check(kept(), "another driver's winners are none of this one's");
    start(directory.path(), "1.0", true);
    const auto kept_beside = [&] {
        return !duel_result({problem, kTokens}) && selected().route == beside.route;
    };
    check(kept_beside(), "nor is one timed without a companion a winner for rounds beside one");
    if (!rounds.empty()) { // a board the ring tile runs on
        const TileRound& one = rounds[0];
        const auto kind      = [&](int lanes, int tokens) {
            return std::ranges::count_if(
                rounds, [&](const TileRound& r) { return r.lanes == lanes && r.tokens == tokens; });
        };
        check(rounds.size() == 3 && kind(1, 1) + kind(1, 2) == 2 && kind(2, kTokens / 2) == 1,
              "a round is told by its sequences and what each verifies");
        check(one.asks && one.calls.size() == 1 && one.calls[0].call.width == kTokens &&
                  one.reads_us > 0 &&
                  std::ranges::is_sorted(rounds, std::greater{}, &TileRound::worth_us),
              "each kind recorded asks for the tile once");
        const auto timed = [&](double with, double seconds) {
            TileReport tiles;
            time_tiles(
                tiles, rounds, "test",
                [&](int, int) { return selected().route == one.calls[0].tile ? with : 100.0; },
                seconds);
            return tiles;
        };
        check(timed(90, 0).rounds == 0 && kept_beside(), "no round is timed past the seconds");
        report = quiet_start(calls, stream);
        check(report.held == 1, "a call no round has judged is dueled");
        start(directory.path(), "3.0", true);
        auto tiles = timed(90, 1);
        close_tiles(tiles, rounds);
        report = hold_duels(calls, kEnough, stream);
        check(tiles.rounds == 1 && tiles.on_tile >= 1 && tiles.unwritten.empty() &&
                  report.held == 0 && report.known == 0 && selected().route == one.calls[0].tile &&
                  selected().evidence.source == "round-tiles",
              "one on the rounds' tile is not");
        start(directory.path(), "3.0", true);
        check(selected().route == one.calls[0].tile && timed(100, 1).rounds == 0,
              "the next start finds it there and times no round");
        start(directory.path(), "4.0", true);
        tiles = timed(100, 1);
        close_tiles(tiles, rounds);
        report           = hold_duels(calls, kEnough, stream);
        const auto words = round_verdicts("test");
        check(report.busy || (report.held == 1 && duel_result({problem, kTokens}) &&
                              !words.empty() && words[0].ends_with("it stays without")),
              "where the tile does not help the duel times the call, and the round's word stays");
    }
    start(directory.path() / "route_duel.json", "2.0"); // no directory
    report               = quiet_start(calls, stream);
    const auto unwritten = duel_result({problem, kTokens});
    check(report.held == 1 && !report.unwritten.empty() && unwritten &&
              selected().route == unwritten->route,
          "where the file cannot be written the winner serves this start");

    set_route_duel({}, {}, "");
    check_own_workspace();
    check_line();
    check_own(stream);
    check_wake(stream);
    cuda_check(cudaStreamDestroy(stream), "destroy stream");
    if (failures == 0) std::cout << "route duel on a device: ok\n";
    return failures == 0 ? 0 : 1;
}
