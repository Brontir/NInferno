#include "ops/generic/route_duel_run.h"

#include "core/device.h"
#include "core/device_class.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_query.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <optional>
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

// How often a round launches the call, as far as a start can know: a round of one sequence and a
// full one count twice, and where the model speculates its plain rounds, a token a sequence, are
// rare. Measured on the recorded rounds of four models this order of the budget loses 0.02 % of a
// round to the order their true frequencies give.
double weighted_launches(const RecordedCall& c, bool speculates, int full) {
    const bool plain = speculates && c.tokens == c.lanes && c.tokens > 1;
    const bool usual = c.lanes == 1 || c.lanes == full;
    return c.launches * (plain ? 0.1 : 1.0) * (usual ? 2.0 : 1.0);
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
    return {.round_us  = g.launches * us,
            .timing_us = static_cast<double>(g.menu.routes.size() + g.own()) *
                         (launches * (us + evict_us) + kRouteUs),
            .gap      = g.menu.gap,
            .lag      = g.menu.lag,
            .unranked = g.menu.unranked,
            .own      = g.own()};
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
    // The companion follows the ring tile's int8 calls. One that has none of them in its menu, a
    // model's head or a step of a single token, has no companion beside it in a round either.
    const bool beside =
        duels_for_companion() && std::ranges::any_of(g.menu.routes, helped_by_companion);
    RoundRace race(timer, timed_call(g), launches, beside);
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
    for (std::size_t r = 0; beside && r < routes.size(); ++r) {
        if (routes[r] && helped_by_companion(*routes[r])) duel.beside_companion(r, launches);
    }
    if (routes.size() > 1) { // else the layout takes no other
        for (auto turn = duel.turn(); !turn.empty(); turn = duel.turn())
            duel.add(turn, race.time(turn));
    }
    return Held{&g, std::move(routes), launches, std::move(duel)};
}

} // namespace

DenseCallRecorder::DenseCallRecorder() {
    if (recorder != nullptr) throw std::logic_error("this thread records its dense calls already");
    recorder = this;
}

DenseCallRecorder::~DenseCallRecorder() { recorder = nullptr; }

void record_call(const Problem& problem, const Call& call, const OwnLaunch& own,
                 cudaStream_t stream) {
    if (recorder == nullptr || prefill_routes_active()) return;
    auto status                = cudaStreamCaptureStatusNone;
    unsigned long long capture = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &capture));
    if (status != cudaStreamCaptureStatusActive) return; // no round replays it
    const std::size_t before =
        std::exchange(recorder->capture_, capture) == capture ? recorder->last_bytes_ : 0;
    recorder->last_bytes_     = call.weight->payload_bytes;
    const std::int32_t tokens = call.x->ne[1];
    const int lanes           = std::max(1, round_lanes());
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
    it->before_bytes = before; // the last layer's: a graph's first call has none before it
    const bool seen = std::ranges::any_of(
        it->weights, [&](const Weight& w) { return w.qdata == call.weight->qdata; });
    if (!seen && it->weights.size() < kLayers) it->weights.push_back(*call.weight);
}

void record_dense_call(const Problem& problem, const Call& call, cudaStream_t stream) {
    record_call(problem, call, {}, stream);
}

void record_own_call(const Call& call, LinearPolicy policy, const OwnLaunch& own,
                     cudaStream_t stream) {
    record_call({call.weight->qtype, policy, call.rows, call.weight->k, call.epilogue}, call, own,
                stream);
}

DuelReport hold_duels(std::span<const RecordedCall> calls, const DuelLimits& limits,
                      cudaStream_t stream) {
    using Clock        = std::chrono::steady_clock;
    const auto started = Clock::now();
    DuelReport report;
    const auto seconds = [&] {
        return std::chrono::duration<double>(Clock::now() - started).count();
    };
    std::vector<Group> groups;
    std::vector<DuelBid> bids;
    double rounds_us = 0;
    for (Group& g : groups_of(calls)) {
        rounds_us += g.launches * call_us(g.call->problem, device_class());
        const ScopedRoundLanes lanes(g.lanes);
        g.menu = duel_menu(resolve_ask(g.width, false), g.call->problem, g.call->weights.front());
        if (const auto known = answering_duel(g.key())) {
            ++report.known;
            report.known_changed += g.moved_by(*known);
        } else if (g.menu.routes.size() > (g.own() ? 0U : 1U)) {
            bids.push_back(bid_of(g, device_class()));
            groups.push_back(std::move(g));
        }
    }
    const auto order = duel_order(bids, rounds_us);
    report.left      = static_cast<int>(groups.size() - order.size());
    if (order.empty()) return report;

    RoundTimer timer(stream, linear_signal_bytes());
    std::vector<Held> duels;
    const auto held = [&](const Group& g) {
        std::optional<Held> duel;
        try {
            duel = hold(g, timer);
            if (!duel) ++report.left;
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
        return board_busy(report.rows, report.lengthened);
    };
    for (const std::size_t i : order) {
        const Group& g = groups[i];
        if (report.busy || seconds() >= limits.seconds) {
            ++report.left;
            continue;
        }
        if (round_race_bytes(timed_call(g), duel_launches(*g.call)) > limits.bytes) {
            ++report.no_room;
            continue;
        }
        if (auto duel = held(g)) duels.push_back(std::move(*duel));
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
            const auto again = held(*h.group);
            if (again) h.duel.add(again->duel);
            return !again;
        });
    }
    report.busy = busy();
    // Nor does a duel count whose times mean nothing.
    report.left +=
        static_cast<int>(std::erase_if(duels, [](const Held& h) { return !h.duel.sound(); }));
    report.held = static_cast<int>(duels.size());
    for (const Held& h : duels) report.changed += h.group->moved_by(h.result());
    if (!report.busy && !duels.empty()) {
        for (const Held& h : duels) keep_duel_result(h.group->key(), h.result());
        try {
            save_duel_results();
        } catch (const std::exception& error) { report.unwritten = error.what(); }
    }
    report.seconds = seconds();
    return report;
}

std::string DuelReport::text() const {
    const auto calls = [](int n) { return std::to_string(n) + (n == 1 ? " call" : " calls"); };
    char took[32];
    std::snprintf(took, sizeof(took), "%.1f s", seconds);
    std::string line = "route duel: ";
    if (busy) {
        line += "the GPU was busy with other work, and " + std::string(took) +
                " of timing decided nothing; every route stays, and the next start times again";
        return line;
    }
    if (held > 0) {
        line += calls(held) + " timed in " + took + ", " + std::to_string(changed) +
                " took another route";
    }
    if (known > 0) {
        line += (held > 0 ? "; " : "") + calls(known) + " timed by an earlier start, " +
                std::to_string(known_changed) + " on another route";
    }
    if (held + known == 0) line += "no call timed";
    if (no_room > 0) line += "; no free memory to time " + calls(no_room);
    if (failed > 0) line += "; " + calls(failed) + " failed (" + error + ")";
    if (!unwritten.empty()) line += "; not kept for the next start: " + unwritten;
    return line;
}

} // namespace ninferno::ops::detail::generic
