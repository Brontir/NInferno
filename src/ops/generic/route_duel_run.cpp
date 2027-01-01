#include "ops/generic/generic_ring.h"
#include "ops/generic/route_duel_run.h"

#include "core/device.h"
#include "core/device_class.h"
#include "core/kernel_recording.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_query.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace ninferno::ops::detail::generic {
namespace {

// The layers whose weights a recorded call keeps: the launches of a race's row.
constexpr std::size_t kLayers = 8;
// The duels whose rows tell whether other work has the board; those of fewer may mislead.
constexpr int kTelling = 16;

thread_local DenseCallRecorder* recorder = nullptr;

using CallKey = std::tuple<int, int, int, std::int32_t, std::int32_t, std::int32_t, bool>;

CallKey key_of(const Problem& p, std::int32_t tokens, bool own) {
    return {static_cast<int>(p.qtype),
            static_cast<int>(p.policy),
            static_cast<int>(p.epilogue),
            p.n,
            p.k,
            tokens,
            own};
}

// The recorded calls one duel answers for: a problem at the widths of one tile.
struct Group {
    const RecordedCall* call = nullptr; // the one that takes most of a round
    double most              = 0;
    double launches          = 0; // weighted, over the group
    std::int32_t width       = 0;
    int lanes                = 0; // the fewest of its rounds: one sequence's hold no route back
    DuelMenu menu;

    [[nodiscard]] bool own() const { return call->own != nullptr; }

    [[nodiscard]] DuelCall key() const { return {call->problem, width, own()}; }

    // Whether `result` moves the call off the kernel it takes without a duel: the shape's own where
    // the duel timed it, for the start after a route has won records the call without that kernel.
    [[nodiscard]] bool moved_by(const DuelResult& result) const {
        const bool over_own = own() || std::ranges::any_of(result.times_us, [](const auto& t) {
                                  return t.first == kOwnKernel;
                              });
        return over_own ? result.route.has_value()
                        : !menu.routes.empty() && result.route != menu.routes[0];
    }
};

// How often a model runs a round, as far as a start can know: one of a single sequence and a full
// one count twice, and where the model speculates its plain rounds, a token a sequence, are rare.
// Measured on the recorded rounds of four models this order of the budget loses 0.02 % of a round
// to the order their true frequencies give.
double round_weight(int lanes, int full, bool rare) {
    return (rare ? 0.1 : 1.0) * (lanes == 1 || lanes == full ? 2.0 : 1.0);
}

double weighted_launches(const RecordedCall& c, bool speculates, int full) {
    const bool plain = speculates && c.tokens == c.lanes && c.tokens > 1;
    return (c.launches - c.paired) * round_weight(c.lanes, full, plain);
}

std::vector<Group> groups_of(std::span<const RecordedCall> calls) {
    bool speculates = false;
    int full        = 1;
    for (const auto& c : calls) {
        speculates = speculates || c.tokens > c.lanes;
        full       = std::max(full, c.lanes);
    }
    std::map<CallKey, Group> groups;
    for (const auto& c : calls) {
        if (c.launches == c.paired) continue;
        const auto width = duel_width(c.tokens);
        Group& g         = groups[key_of(c.problem, width, c.own != nullptr)];
        const double w   = weighted_launches(c, speculates, full);
        g.width          = width;
        g.lanes          = g.call == nullptr ? c.lanes : std::min(g.lanes, c.lanes);
        g.launches += w;
        if (g.call == nullptr || w > g.most) {
            g.call = &c;
            g.most = w;
        }
    }
    std::vector<Group> out;
    for (auto& [key, g] : groups) out.push_back(std::move(g));
    return out;
}

// Reading the weight bounds the time of any route from below, and that is all the choice of the
// duels needs of it.
double call_us(const Problem& p, const DeviceClass& device) {
    return static_cast<double>(described_weight_bytes(p.qtype, p.epilogue, p.n, p.k)) * 1e-3 /
               std::max(device.dram_gbps(), 1.0) +
           2;
}

// The launches of a duel's row: half of a race's, in twice the turns. The shorter a row, the
// likelier it ends before other work on the board begins.
int duel_launches(const TimedCall& c) {
    return std::max(1, round_launches(c.weights.front().payload_bytes) / 2);
}

// What a duel is worth to the budget and what it takes of it.
DuelBid bid_of(const Group& g, const DeviceClass& device) {
    // What a route costs beside its launches: its kernel's first load, its graph (RTX 3060, 3090).
    constexpr double kRouteUs = 1000;
    // Two turns of every route and two of about half.
    const double launches = 3.0 * duel_launches(*g.call);
    const double us       = call_us(g.call->problem, device);
    const double evict_us =
        static_cast<double>(device.l2_bytes) * 1e-3 / std::max(device.dram_gbps(), 1.0) + 10;
    return {.width     = g.width,
            .round_us  = g.launches * us,
            .timing_us = static_cast<double>(g.menu.routes.size() + g.own()) *
                         (launches * (us + evict_us) + kRouteUs),
            .gap = g.menu.gap,
            .lag = g.menu.lag,
            .own = g.own()};
}

// The group's call as its duel times it.
TimedCall timed_call(const Group& g) {
    TimedCall call = *g.call;
    call.tokens    = g.width;
    return call;
}

// A group's duel: the routes the call's layout takes and the rows that timed them.
struct Held {
    const Group* group;
    std::vector<std::optional<Route>> routes; // none: the shape's own kernel
    int launches;                             // a row's
    Duel duel;
    // Whether the board kept one pace through the duel's turns (round_timer.h). The rows of a
    // duel it left its pace in decide nothing: some were timed off it, or at another.
    bool paced = true;
    // The board's pace behind the duel's first turn, 0 where no row was timed: a board that is
    // faster later by more than a pace allows was on its way to its work here (woke_since).
    double pace_us = 0;

    [[nodiscard]] int lengthened() const { return duel.sound() ? duel.lengthened() : duel.rows(); }

    [[nodiscard]] DuelResult result() const {
        DuelResult result{routes[duel.winner()], {}};
        for (std::size_t r = 0; duel.rows() > 0 && r < routes.size(); ++r) {
            result.times_us.emplace_back(routes[r] ? route_name(*routes[r])
                                                   : std::string(kOwnKernel),
                                         duel.row_us(r) / launches);
        }
        return result;
    }
};

// nullopt where the call's own layout does not take the route it has without a duel: its launch
// then leaves the ranking (select_launch_answer), and so its duel.
std::optional<Held> hold(const Group& g, RoundTimer& timer) {
    const int launches = duel_launches(*g.call);
    RoundRace race(timer, timed_call(g), launches);
    std::vector<std::optional<Route>> routes;
    if (g.own()) {
        race.add_own();
        routes.emplace_back();
    }
    for (const Route route : g.menu.routes) {
        if (race.add(route)) {
            routes.emplace_back(route);
        } else if (routes.empty()) {
            return std::nullopt;
        }
    }
    Duel duel(routes.size());
    bool paced     = true;
    double pace_us = 0;
    if (routes.size() > 1) { // else the layout takes no other
        const int off = timer.off_pace();
        std::optional<int> paces; // the board's, behind the duel's first turn
        for (auto turn = duel.turn(); !turn.empty(); turn = duel.turn()) {
            duel.add(turn, race.time(turn));
            if (!paces) {
                paces   = timer.moved();
                pace_us = timer.pace_us();
            }
        }
        paced = timer.off_pace() == off && paces.value_or(timer.moved()) == timer.moved();
    }
    return Held{&g, std::move(routes), launches, std::move(duel), paced, pace_us};
}

} // namespace

DenseCallRecorder::DenseCallRecorder() {
    if (recorder != nullptr) throw std::logic_error("this thread records its dense calls already");
    recorder = this;
}

DenseCallRecorder::~DenseCallRecorder() { recorder = nullptr; }

bool records_dense_calls() noexcept { return recorder != nullptr; }

void record_call(const Problem& problem, const Call& call, const OwnLaunch& own, bool paired,
                 cudaStream_t stream) {
    if (recorder == nullptr || prefill_routes_active()) return;
    auto status                = cudaStreamCaptureStatusNone;
    unsigned long long capture = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &capture));
    // No round replays an eager call, or what the kernel warm-up records.
    if (status != cudaStreamCaptureStatusActive || KernelRecording::on(stream)) return;
    const int lanes = std::max(1, round_lanes());
    auto& graphs    = recorder->graphs_;
    if (graphs.empty() || graphs.back().capture != capture) {
        graphs.push_back(
            {.capture = capture, .lanes = lanes, .tokens = std::max(1, round_tokens())});
        recorder->last_bytes_ = 0;
    }
    const std::size_t before  = std::exchange(recorder->last_bytes_, call.weight->payload_bytes);
    const std::int32_t tokens = call.x->ne[1];
    auto& calls               = recorder->calls_;
    auto it                   = std::ranges::find_if(calls, [&](const RecordedCall& c) {
        return c.lanes == lanes && key_of(c.problem, c.tokens, c.own != nullptr) ==
                                       key_of(problem, tokens, own != nullptr);
    });
    if (it == calls.end()) {
        RecordedCall c;
        c.problem  = problem;
        c.tokens   = tokens;
        c.lanes    = lanes;
        c.call     = call;
        c.own      = own;
        c.x_values = call.x->ne[0];
        for (int s = 0; s < call.segments; ++s) c.out_values[s] = call.out[s]->ne[0];
        it = calls.insert(calls.end(), std::move(c));
    }
    ++it->launches;
    it->paired += paired;
    ++graphs.back().launches[static_cast<std::size_t>(it - calls.begin())];
    it->before_bytes = before; // the last layer's: a graph's first call has none before it
    const bool seen = std::ranges::any_of(
        it->weights, [&](const Weight& w) { return w.qdata == call.weight->qdata; });
    if (!seen && it->weights.size() < kLayers) it->weights.push_back(*call.weight);
}

void record_dense_call(const Problem& problem, const Call& call, cudaStream_t stream) {
    record_call(problem, call, {}, false, stream);
}

void record_paired_call(const Problem& problem, const Call& call, cudaStream_t stream) {
    record_call(problem, call, {}, true, stream);
}

void record_own_call(const Call& call, LinearPolicy policy, const OwnLaunch& own,
                     cudaStream_t stream) {
    record_call({call.weight->qtype, policy, call.rows, call.weight->k, call.epilogue}, call, own,
                false, stream);
}

std::vector<TileRound> tile_rounds(const DenseCallRecorder& recorder) {
    // What the tile beside a companion took off the rounds of one to four sequences of Gemma 4 E4B:
    // 6 to 15 % on an RTX 5090, 7 to 8 % on an RTX 4070 Ti.
    constexpr double kSaves = 0.1;
    // Rounds that would save less than this share of them all together are not asked.
    constexpr double kWorth = 0.0025;
    if (round_tiles() != RoundTiles::Auto) return {};
    // A Program's graphs of one round for contexts of several lengths launch the same calls.
    std::map<std::pair<int, int>, const DenseCallRecorder::Graph*> kinds;
    int full = 1;
    for (const auto& g : recorder.graphs()) {
        kinds.try_emplace({g.lanes, g.tokens}, &g);
        full = std::max(full, g.lanes);
    }
    const bool speculates =
        std::ranges::any_of(kinds, [](const auto& kind) { return kind.first.second > 1; });
    std::vector<TileRound> rounds;
    double all_us = 0;
    for (const auto& [kind, graph] : kinds) {
        TileRound round{.lanes = kind.first, .tokens = kind.second};
        const ScopedRoundLanes lanes(round.lanes);
        double tiles_us = 0;
        for (const auto& [at, launches] : graph->launches) {
            const RecordedCall& c = recorder.calls()[at];
            const double us       = launches * call_us(c.problem, device_class());
            round.reads_us += us;
            const auto tile =
                rounds_tile(resolve_ask(c.tokens, false), c.problem, c.weights.front());
            if (!tile) continue;
            round.calls.push_back({{c.problem, duel_width(c.tokens), c.own != nullptr}, *tile});
            tiles_us += us;
        }
        const double weight = round_weight(round.lanes, full, speculates && round.tokens == 1);
        all_us += weight * round.reads_us;
        round.worth_us = weight * kSaves * tiles_us;
        if (!round.calls.empty()) rounds.push_back(std::move(round));
    }
    std::ranges::stable_sort(rounds, std::greater{}, &TileRound::worth_us);
    double left = 0;
    for (auto r = rounds.rbegin(); r != rounds.rend(); ++r) {
        left += r->worth_us;
        r->asks = left >= kWorth * all_us;
    }
    return rounds;
}

void time_tiles(TileReport& report, std::span<const TileRound> rounds, std::string_view model,
                const std::function<double(int lanes, int tokens)>& us, double seconds) {
    using Clock        = std::chrono::steady_clock;
    const auto started = Clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(Clock::now() - started).count();
    };
    // Three replays with each kernel, of a round that takes longer than its weights' reads.
    constexpr double kReplays = 6 * 1.3;
    double longest = 0, begun = 0;
    const auto time_for = [&](const TileRound& r) {
        const double now = elapsed();
        if (report.rounds > 0) longest = std::max(longest, now - begun);
        begun = now;
        return now + std::max(longest, kReplays * r.reads_us * 1e-6) <= seconds;
    };
    give_tiles(
        report, rounds, model, [&](const TileRound& r) { return us(r.lanes, r.tokens); }, time_for);
}

DuelReport hold_duels(std::span<const RecordedCall> calls, const DuelLimits& limits,
                      cudaStream_t stream) {
    using Clock        = std::chrono::steady_clock;
    const auto started = Clock::now();
    DuelReport report;
    const auto write = [&] {
        if (report.busy || report.held == 0) return;
        try {
            save_duel_results();
        } catch (const std::exception& error) { report.unwritten = error.what(); }
    };
    const auto seconds = [&] {
        return std::chrono::duration<double>(Clock::now() - started).count();
    };
    std::vector<Group> groups;
    std::vector<DuelBid> bids;
    std::map<std::int32_t, double> rounds_us; // by width
    std::set<QType> overtook;                 // the formats of a tile that did (tile_overtook)
    for (Group& g : groups_of(calls)) {
        rounds_us[g.width] += g.launches * call_us(g.call->problem, device_class());
        const ScopedRoundLanes lanes(g.lanes);
        g.menu = duel_menu(resolve_ask(g.width, false), g.call->problem, g.call->weights.front());
        // No duel of a call its rounds gave the tile.
        if (g.menu.routes.empty() || given_tile(resolve_ask(g.width, false), g.call->problem,
                                                g.call->weights.front(), g.own()))
            continue;
        if (const auto known = answering_duel(g.key())) {
            ++report.known;
            report.known_changed += g.moved_by(*known);
            if (tile_overtook(g.menu, *known)) overtook.insert(g.call->problem.qtype);
        } else if (g.own() || g.menu.routes.size() > 1) { // another kernel to beat the call's
            bids.push_back(bid_of(g, device_class()));
            groups.push_back(std::move(g));
        }
    }
    const auto worth = [&] {
        for (std::size_t i = 0; i < bids.size(); ++i) {
            const auto& routes = groups[i].menu.routes;
            const auto tile    = [](Route r) { return r.family == Family::RingMma; };
            bids[i].tile       = groups[i].width <= kRingContestedTokens && !routes.empty() &&
                           overtook.contains(groups[i].call->problem.qtype) && !tile(routes[0]) &&
                           std::ranges::any_of(routes, tile);
        }
        return duel_order(bids, rounds_us);
    };
    const auto order = worth();
    report.left      = static_cast<int>(groups.size() - order.size());
    if (order.empty()) {
        report.not_worth = report.left;
        write();
        return report;
    }

    RoundTimer timer(stream, linear_signal_bytes());
    std::vector<Held> duels;
    const auto held = [&](const Group& g) {
        std::optional<Held> duel;
        try {
            duel = hold(g, timer);
            if (!duel) ++report.left;
            if (duel) ++report.duels;
            if (duel && !duel->paced) ++report.duels_unpaced;
        } catch (const std::exception& error) {
            if (report.failed++ == 0) report.error = error.what();
        }
        return duel;
    };
    const auto busy = [&] {
        report.rows = report.lengthened = 0;
        for (const Held& h : duels) {
            report.rows += h.duel.rows();
            report.lengthened += h.lengthened();
        }
        return board_busy(report.rows, report.lengthened) ||
               board_unpaced(report.duels, report.duels_unpaced);
    };
    // A board that came to a faster pace was on its way to its work until then (woke_since), the
    // wake before the first row notwithstanding: what it timed at the pace it had is dropped, the
    // duel it came to its pace in too, which is none it left its pace in.
    const auto timed_on_the_way = [&](const Held& h) {
        if (!woke_since(h.pace_us, timer.pace_us())) return false;
        --report.duels;
        report.duels_unpaced -= !h.paced;
        return true;
    };
    // The calls whose timing was dropped so, and whether each was timed again since.
    std::map<const Group*, bool> on_the_way;
    // The calls to time, the worthiest first; those dropped come back to the front.
    std::deque<const Group*> todo;
    for (const std::size_t i : order) todo.push_back(&groups[i]);
    // Behind them, once, the calls that are worth a duel by what the first ones told of the tile.
    bool told       = false;
    const auto more = [&] {
        if (!todo.empty() || told) return !todo.empty();
        told = true;
        for (const Held& h : duels) {
            if (h.paced && h.duel.sound() && tile_overtook(h.group->menu, h.result()))
                overtook.insert(h.group->call->problem.qtype);
        }
        for (const std::size_t i : worth()) {
            if (std::ranges::find(order, i) != order.end()) continue;
            todo.push_back(&groups[i]);
            --report.left;
        }
        return !todo.empty();
    };
    while (more()) {
        const Group& g = *todo.front();
        todo.pop_front();
        if (report.busy || seconds() >= limits.seconds) {
            ++report.left;
            continue;
        }
        if (round_race_bytes(timed_call(g), duel_launches(*g.call)) > limits.bytes) {
            ++report.no_room;
            continue;
        }
        if (auto duel = held(g)) {
            duels.push_back(std::move(*duel));
            if (const auto dropped = on_the_way.find(&g); dropped != on_the_way.end()) {
                dropped->second = true;
            }
        }
        std::vector<const Group*> again;
        std::erase_if(duels, [&](const Held& h) {
            if (!timed_on_the_way(h)) return false;
            again.push_back(h.group);
            on_the_way[h.group] = false;
            return true;
        });
        todo.insert(todo.begin(), again.begin(), again.end());
        report.busy = std::ssize(duels) >= kTelling && busy();
    }
    // A start with few calls times them again and again, for the rows to tell. Work with a period
    // of its own can run in step with one call's rows: it lengthens a route's as much in every turn
    // of a duel, and only the rows of the call's other duels show it.
    for (auto held_so_far = std::ssize(duels);
         !duels.empty() && held_so_far < kTelling && seconds() < limits.seconds;) {
        held_so_far += std::ssize(duels);
        std::erase_if(duels, [&](Held& h) {
            if (seconds() >= limits.seconds) return false;
            auto again = held(*h.group);
            if (!again || !again->paced) return !again;
            // Rows timed on the way to a pace are not added to: the later ones take their place.
            if (h.paced && !woke_since(h.pace_us, again->pace_us)) {
                h.duel.add(again->duel);
            } else {
                h = std::move(*again);
            }
            return false;
        });
    }
    // What the seconds left no time to take again is the next start's.
    report.left += static_cast<int>(std::erase_if(duels, [&](const Held& h) {
        if (!timed_on_the_way(h)) return false;
        on_the_way[h.group] = false;
        return true;
    }));
    for (const auto& [call, timed_again] : on_the_way) {
        ++(timed_again ? report.again : report.again_left);
    }
    // Other work shows in every row timed, those of the duels the board left its pace in too.
    report.busy = busy();
    report.unpaced = static_cast<int>(std::erase_if(duels, [](const Held& h) { return !h.paced; }));
    // Nor does a duel count whose times mean nothing.
    report.left +=
        static_cast<int>(std::erase_if(duels, [](const Held& h) { return !h.duel.sound(); }));
    report.held = static_cast<int>(duels.size());
    for (const Held& h : duels) report.changed += h.group->moved_by(h.result());
    for (const Held& h : duels) {
        if (!report.busy) keep_duel_result(h.group->key(), h.result());
    }
    write();
    report.retaken   = timer.retaken();
    report.unsettled = timer.unsettled();
    report.seconds   = seconds();
    return report;
}

std::string DuelReport::text() const {
    const auto count = [](int n, std::string what) {
        return std::to_string(n) + ' ' + what + (n == 1 ? "" : "s");
    };
    const auto took = [](double s) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.1f s", s);
        return std::string(text);
    };
    std::string line;
    const auto say = [&](const std::string& part) {
        line += (line.empty() ? "route duel: " : "; ") + part;
    };
    if (busy) {
        // By the rows other work lengthened, or by the duels the board left its pace in.
        const bool by_pace = !board_busy(rows, lengthened);
        say(std::string(by_pace ? "the GPU kept no pace, hot or busy with other work"
                                : "the GPU was busy with other work") +
            ", and " + took(seconds) +
            " of timing decided nothing; every route stays, and the next start times again");
        return line;
    }
    if (held > 0) {
        say(count(held, "call") + " timed in " + took(seconds) + ", " + std::to_string(changed) +
            " took another route");
    }
    if (known > 0) {
        say(count(known, "call") + " timed by an earlier start, " + std::to_string(known_changed) +
            " on another route");
    }
    // A start with nothing to time against says nothing: its calls all have the tile of their
    // rounds, or one kernel each. One whose calls with a rival would save too little says so.
    if (line.empty() && left > 0) {
        say(not_worth == left ? "no call timed: the " + count(not_worth, "call") +
                                    " with another kernel to try would save too little together"
                              : "no call timed");
    }
    // A board that is hot, at the limit of its power or under other work: what it timed while
    // its pace changed decides nothing.
    if (unpaced > 0) {
        say("the board left its pace in the timing of " + count(unpaced, "call") +
            ", left to the next start");
    }
    // A board that came to its pace only while the start timed, the wake behind it (wake_board):
    // what it timed before was timed again, or is the next start's where the seconds were over.
    if (again + again_left > 0) {
        say("the board was still coming to its pace under " + count(again + again_left, "call") +
            (again_left == 0 ? ", timed again"
             : again == 0    ? ", left to the next start"
                             : ", " + std::to_string(again) + " timed again, " +
                                std::to_string(again_left) + " left to the next start"));
    }
    if (no_room > 0) say("no free memory to time " + count(no_room, "call"));
    if (failed > 0) say(count(failed, "call") + " failed (" + error + ")");
    if (!unwritten.empty()) say("not kept for the next start: " + unwritten);
    return line;
}

} // namespace ninferno::ops::detail::generic
