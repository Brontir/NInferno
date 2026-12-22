#include "ops/generic/route_duel_run.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/tune_timer.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/route_query.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <tuple>

namespace ninferno::ops::detail::generic {
namespace {

using Clock = std::chrono::steady_clock;

// The launches of a timed graph, each on a weight of its own as consecutive layers read theirs.
constexpr int kLaunches = 8;
// A board at rest takes about this long to raise its clocks; the first times would be of slow ones.
constexpr double kWarmSeconds = 0.15;
// What a route costs beside its launches: its kernel's first load, its graph (RTX 3060, 3090).
constexpr double kRouteUs = 1000;

thread_local DenseCallRecorder* recorder = nullptr;

double seconds_since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

using GroupKey = std::tuple<int, int, int, std::int32_t, std::int32_t, std::int32_t>;

GroupKey key_of(const Problem& p, std::int32_t tokens) {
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
    std::map<GroupKey, Group> groups;
    for (const auto& c : calls) {
        const auto width = duel_width(c.tokens);
        Group& g         = groups[key_of(c.problem, width)];
        const double w   = weighted_launches(c, speculates, full);
        g.width          = width;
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

// Moves every plane of `w` by the distance between two copies of its payload.
Weight at_copy(Weight w, const void* copy) {
    const auto shift =
        static_cast<const std::byte*>(copy) - static_cast<const std::byte*>(w.payload);
    const auto move = [&](const void*& p) {
        if (p != nullptr) p = static_cast<const std::byte*>(p) + shift;
    };
    move(w.payload), move(w.qdata), move(w.qhigh), move(w.scales);
    move(w.weight_divisors), move(w.k_order);
    return w;
}

// The addresses a timed graph needs so that no launch finds its weight in the L2: the layers' own
// where there are enough of them, or enough bytes between two reads of one, copies for the rest.
int copies_needed(const RecordedCall& c, std::size_t l2_bytes) {
    const auto& w = c.weights.front();
    if (w.payload == nullptr || w.payload_bytes == 0) return 0;
    const auto apart = (2 * l2_bytes + w.payload_bytes - 1) / w.payload_bytes;
    const int need   = static_cast<int>(std::min<std::size_t>(apart, kLaunches));
    return std::max(0, need - static_cast<int>(c.weights.size()));
}

std::size_t aligned(std::size_t bytes) { return (bytes + 511) / 256 * 256; }

std::size_t scratch_bytes(const Group& g, std::size_t l2_bytes) {
    const auto& c     = *g.call;
    const auto width  = static_cast<std::size_t>(g.width);
    std::size_t bytes = aligned(static_cast<std::size_t>(c.x.ne[0]) * width * 2);
    for (int s = 0; s < c.call.segments; ++s) {
        bytes += aligned(static_cast<std::size_t>(c.out[s].ne[0]) * width * 2);
    }
    bytes += aligned(workspace_capacity_bytes(c.problem, &c.weights.front(), g.width, g.width));
    return bytes + static_cast<std::size_t>(copies_needed(c, l2_bytes)) *
                       aligned(c.weights.front().payload_bytes);
}

// The timing side of the duels: one scratch region, one timer, the price of the foreign code.
class Runner {
public:
    Runner(std::size_t bytes, std::size_t l2_bytes, cudaStream_t stream)
        : stream_(stream), l2_bytes_(l2_bytes), scratch_(bytes), timer_(stream, 0, kFits) {
        foreign_.capture(stream_, [&] {
            for (int i = 0; i < kLaunches; ++i) launch_foreign_code(stream_);
        });
    }

    DuelResult hold(const Group& g);

private:
    static constexpr int kFits = 16; // the timed graphs of a turn, more than any menu holds

    struct Timed {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
    };

    void time_foreign_code(Timed& first);

    cudaStream_t stream_;
    std::size_t l2_bytes_;
    DeviceArena scratch_;
    TuneTimer timer_;
    DecodeGraphDefinition foreign_;
    double foreign_us_ = -1; // of one launch's foreign code
};

void Runner::time_foreign_code(Timed& first) {
    // The clocks are raised by what the duels run.
    for (const auto t = Clock::now(); seconds_since(t) < kWarmSeconds;) {
        first.graph.launch(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    DecodeGraphExecutable graph;
    graph.instantiate(foreign_);
    auto us = timer_.each_us(5, [&](std::size_t, cudaStream_t s) { graph.launch(s); });
    std::ranges::sort(us);
    foreign_us_ = us[us.size() / 2] / kLaunches;
}

DuelResult Runner::hold(const Group& g) {
    const RecordedCall& c = *g.call;
    const auto scope      = scratch_.scope();
    Tensor x              = scratch_.alloc(DType::BF16, {c.x.ne[0], g.width});
    // Finite activations: no kernel's time depends on them, but no NaN need reach a debug check.
    CUDA_CHECK(cudaMemsetAsync(x.data, 0x3c, x.bytes(), stream_));
    std::array<Tensor, kMaxSegments> out;
    Call call          = c.call;
    call.x             = &x;
    call.prepared      = nullptr;
    call.join_previous = call.release_next = false;
    for (int s = 0; s < call.segments; ++s) {
        out[s]      = scratch_.alloc(DType::BF16, {c.out[s].ne[0], g.width});
        call.out[s] = &out[s];
        CUDA_CHECK(cudaMemsetAsync(out[s].data, 0, out[s].bytes(), stream_));
    }
    std::vector<Weight> weights = c.weights;
    for (int i = copies_needed(c, l2_bytes_); i > 0; --i) {
        const Weight& w       = c.weights[static_cast<std::size_t>(i) % c.weights.size()];
        const DeviceSpan copy = scratch_.alloc_bytes(w.payload_bytes, 256);
        CUDA_CHECK(cudaMemcpyAsync(copy.data, w.payload, w.payload_bytes, cudaMemcpyDeviceToDevice,
                                   stream_));
        weights.push_back(at_copy(w, copy.data));
    }
    const DeviceSpan planes = scratch_.alloc_bytes(
        std::max<std::size_t>(
            workspace_capacity_bytes(c.problem, &c.weights.front(), g.width, g.width), 1),
        256);
    DeviceArena workspace(planes);
    const auto launch = [&](Route route, int i) {
        call.weight = &weights[static_cast<std::size_t>(i) % weights.size()];
        run_route(route, call, &workspace, stream_);
    };

    const auto& routes = g.menu.routes;
    std::vector<Timed> timed(routes.size());
    for (std::size_t r = 0; r < routes.size(); ++r) {
        launch(routes[r], 0); // loads the kernel, which a capture must not
        timed[r].definition.capture(stream_, [&] {
            for (int i = 0; i < kLaunches; ++i) {
                launch_foreign_code(stream_);
                launch(routes[r], i);
            }
        });
        timed[r].graph.instantiate(timed[r].definition);
    }
    if (foreign_us_ < 0) time_foreign_code(timed.front());

    Duel duel(routes.size());
    for (auto turn = duel.turn(); !turn.empty(); turn = duel.turn()) {
        const auto us = timer_.each_us(
            turn.size(), [&](std::size_t i, cudaStream_t s) { timed[turn[i]].graph.launch(s); });
        for (std::size_t i = 0; i < turn.size(); ++i) {
            duel.add(turn[i], us[i] / kLaunches - foreign_us_);
        }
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

void record_dense_call(const Problem& problem, const Call& call) {
    if (recorder == nullptr || prefill_routes_active()) return;
    const std::int32_t tokens = call.x->ne[1];
    const int lanes           = std::max(1, round_lanes());
    auto& calls               = recorder->calls_;
    auto it                   = std::ranges::find_if(calls, [&](const RecordedCall& c) {
        return c.lanes == lanes && key_of(c.problem, c.tokens) == key_of(problem, tokens);
    });
    if (it == calls.end()) {
        RecordedCall c{.problem = problem,
                       .tokens  = tokens,
                       .lanes   = lanes,
                       .call    = call,
                       .x       = *call.x,
                       .out     = {},
                       .weights = {}};
        for (int s = 0; s < call.segments; ++s) c.out[s] = *call.out[s];
        it = calls.insert(calls.end(), std::move(c));
    }
    ++it->launches;
    const bool seen = std::ranges::any_of(
        it->weights, [&](const Weight& w) { return w.qdata == call.weight->qdata; });
    if (!seen && it->weights.size() < kLaunches) it->weights.push_back(*call.weight);
}

DuelReport hold_duels(std::span<const RecordedCall> calls, double budget_seconds,
                      cudaStream_t stream) {
    const auto started = Clock::now();
    const auto& device = device_class();
    const double gbps  = std::max(device.dram_gbps(), 1.0);
    DuelReport report;
    auto groups = groups_of(calls);
    std::erase_if(groups, [&](Group& g) {
        if (duel_result(g.call->problem, g.width)) {
            ++report.known;
            return true;
        }
        const ScopedRoundLanes lanes(g.call->lanes);
        g.menu = duel_menu(resolve_ask(g.width, false), g.call->problem, g.call->weights.front());
        return g.menu.routes.size() < 2;
    });
    if (groups.empty()) return report;

    std::vector<DuelBid> bids;
    std::size_t scratch = 0;
    for (const Group& g : groups) {
        // Reading the weight bounds the time of any route from below, and that is all the order
        // of the budget needs.
        const auto& p = g.call->problem;
        const double call_us =
            static_cast<double>(described_weight_bytes(p.qtype, p.epilogue, p.n, p.k)) / gbps *
                1e-3 +
            2;
        const auto candidates = static_cast<double>(g.menu.routes.size());
        bids.push_back({.round_us  = g.launches * call_us,
                        .timing_us = candidates * (2 * kLaunches * call_us + kRouteUs),
                        .gap       = g.menu.gap});
        scratch = std::max(scratch, scratch_bytes(g, device.l2_bytes));
    }
    Runner runner(scratch, device.l2_bytes, stream);
    for (const std::size_t i : duel_order(bids)) {
        const Group& g = groups[i];
        const auto& p  = g.call->problem;
        if (seconds_since(started) >= budget_seconds) {
            keep_duel_result(p, g.width, {});
            ++report.left;
            continue;
        }
        const ScopedRoundLanes lanes(g.call->lanes);
        auto result = runner.hold(g);
        ++report.held;
        report.changed += *result.route == g.menu.routes.front() ? 0 : 1;
        keep_duel_result(p, g.width, std::move(result));
    }
    save_duel_results();
    report.seconds = seconds_since(started);
    return report;
}

} // namespace ninferno::ops::detail::generic
