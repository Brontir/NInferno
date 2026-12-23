#include "ops/generic/route_duel_run.h"

#include "core/device.h"
#include "core/device_class.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_query.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace ninferno::ops::detail::generic {
namespace {

// The layers whose weights a recorded call keeps: the launches of a timed row.
constexpr std::size_t kLayers = 8;

thread_local DenseCallRecorder* recorder = nullptr;

using CallKey = std::tuple<int, int, int, std::int32_t, std::int32_t, std::int32_t>;

CallKey key_of(const Problem& p, std::int32_t tokens) {
    return {static_cast<int>(p.qtype),
            static_cast<int>(p.policy),
            static_cast<int>(p.epilogue),
            p.n,
            p.k,
            tokens};
}

// The recorded calls one duel answers for: a problem at the widths of one tile.
struct Group {
    const RecordedCall* call = nullptr; // the one that takes most of a round
    double most              = 0;
    double launches          = 0; // weighted, over the group
    std::int32_t width       = 0;
    int lanes                = 0; // the fewest of its rounds: one sequence's hold no route back
    DuelMenu menu;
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
        Group& g         = groups[key_of(c.problem, width)];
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

// What a duel is worth to the budget and what it takes of it.
DuelBid bid_of(const Group& g, const DeviceClass& device) {
    // What a route costs beside its launches: its kernel's first load, its graph (RTX 3060, 3090).
    constexpr double kRouteUs = 1000;
    // One turn of every route and two of about half.
    const double launches = 2.0 * round_launches(g.call->weights.front().payload_bytes);
    const double us       = call_us(g.call->problem, device);
    const double evict_us =
        static_cast<double>(device.l2_bytes) * 1e-3 / std::max(device.dram_gbps(), 1.0) + 10;
    return {.round_us = g.launches * us,
            .timing_us =
                static_cast<double>(g.menu.routes.size()) * (launches * (us + evict_us) + kRouteUs),
            .gap = g.menu.gap,
            .lag = g.menu.lag};
}

DuelResult hold(const Group& g, RoundTimer& timer) {
    TimedCall call = *g.call;
    call.tokens    = g.width;
    RoundRace race(timer, call);
    std::vector<Route> routes;
    for (const Route route : g.menu.routes) {
        if (race.add(route)) {
            routes.push_back(route);
        } else if (routes.empty()) {
            // The call's own layout does not take the first of the menu: the launch then leaves
            // the ranking (select_launch_answer), and so its duel.
            return {};
        }
    }
    Duel duel(routes.size());
    for (auto turn = duel.turn(); !turn.empty(); turn = duel.turn()) {
        const auto us = race.time(turn);
        for (std::size_t i = 0; i < turn.size(); ++i) duel.add(turn[i], us[i]);
    }
    DuelResult result{.route = routes[duel.winner()], .times_us = {}};
    for (std::size_t r = 0; r < routes.size(); ++r) {
        result.times_us.emplace_back(routes[r], duel.median_us(r));
    }
    return result;
}

} // namespace

DenseCallRecorder::DenseCallRecorder() {
    if (recorder != nullptr) throw std::logic_error("this thread records its dense calls already");
    recorder = this;
}

DenseCallRecorder::~DenseCallRecorder() { recorder = nullptr; }

void record_dense_call(const Problem& problem, const Call& call, cudaStream_t stream) {
    if (recorder == nullptr || prefill_routes_active()) return;
    auto capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusActive) return; // no round replays it
    const std::int32_t tokens = call.x->ne[1];
    const int lanes           = std::max(1, round_lanes());
    auto& calls               = recorder->calls_;
    auto it                   = std::ranges::find_if(calls, [&](const RecordedCall& c) {
        return c.lanes == lanes && key_of(c.problem, c.tokens) == key_of(problem, tokens);
    });
    if (it == calls.end()) {
        RecordedCall c;
        c.problem  = problem;
        c.tokens   = tokens;
        c.lanes    = lanes;
        c.call     = call;
        c.x_values = call.x->ne[0];
        for (int s = 0; s < call.segments; ++s) c.out_values[s] = call.out[s]->ne[0];
        it = calls.insert(calls.end(), std::move(c));
    }
    ++it->launches;
    const bool seen = std::ranges::any_of(
        it->weights, [&](const Weight& w) { return w.qdata == call.weight->qdata; });
    if (!seen && it->weights.size() < kLayers) it->weights.push_back(*call.weight);
}

DuelReport hold_duels(std::span<const RecordedCall> calls, double budget_seconds,
                      cudaStream_t stream) {
    using Clock        = std::chrono::steady_clock;
    const auto started = Clock::now();
    const auto seconds = [&] {
        return std::chrono::duration<double>(Clock::now() - started).count();
    };
    DuelReport report;
    std::vector<Group> groups;
    std::vector<DuelBid> bids;
    double rounds_us = 0;
    for (Group& g : groups_of(calls)) {
        rounds_us += g.launches * call_us(g.call->problem, device_class());
        if (duel_result(g.call->problem, g.width)) {
            ++report.known;
            continue;
        }
        const ScopedRoundLanes lanes(g.lanes);
        g.menu = duel_menu(resolve_ask(g.width, false), g.call->problem, g.call->weights.front());
        if (g.menu.routes.size() < 2) continue;
        bids.push_back(bid_of(g, device_class()));
        groups.push_back(std::move(g));
    }
    if (groups.empty()) return report;

    RoundTimer timer(stream);
    std::vector<DuelResult> results(groups.size()); // of a call without a duel: no route
    for (const std::size_t i : duel_order(bids, rounds_us)) {
        if (seconds() >= budget_seconds) break;
        const Group& g = groups[i];
        try {
            results[i] = hold(g, timer);
            ++report.held;
            const Route without = g.menu.routes.front();
            if (!(results[i].route.value_or(without) == without)) ++report.changed;
        } catch (const std::exception& error) {
            if (report.failed++ == 0) report.error = error.what();
        }
    }
    report.left = static_cast<int>(groups.size()) - report.held - report.failed;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        keep_duel_result(groups[i].call->problem, groups[i].width, std::move(results[i]));
    }
    save_duel_results();
    report.seconds = seconds();
    return report;
}

} // namespace ninferno::ops::detail::generic
