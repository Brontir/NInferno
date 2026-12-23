#include "ops/generic/route_duel.h"

#include "core/cache_file.h"
#include "core/device_class.h"
#include "core/sha256.h"
#include "core/sys.h"
#include "ops/generic/relative_score.h"
#include "ops/generic/relative_selector.h"
#include "ops/generic/route_table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <numeric>
#include <utility>

namespace ninferno::ops::detail::generic {
namespace {

// The constants below were chosen on the races of the eight fitted boards, each ranked by a fit
// that had not seen it, for the recorded rounds of four models (docs/maintainer/route-regret.md).

// The shortlist: this many of the ranking's first routes, within this score of its first. A
// board the fit is not carried to, where the walk serves without a duel, takes the longer one:
// the ranking knows its kernels only from other boards.
struct Shortlist {
    std::size_t routes;
    float span;
};

constexpr Shortlist kTrusted{6, 3.0F};
constexpr Shortlist kUnseen{8, 6.0F};
// The first turn times every route once and drops those this far behind the best; two more turns
// settle the rest, by the median.
constexpr double kDrop       = 0.05;
constexpr std::size_t kTurns = 3;
// What a winner has to gain on the route the call takes without a duel. Two timings of one
// kernel differ by less; a smaller gain is not worth other bytes.
constexpr double kLead = 0.01;
// The share of a call's time a duel saves: this much where the ranking's first two scores are
// equal, and less by this rate over their gap; and this much a point of score the route it takes
// without one lies behind the first.
constexpr double kGain     = 0.037;
constexpr double kGainRate = 0.8;
constexpr double kLagGain  = 0.04;
constexpr double kMostGain = 0.5;
// Calls whose duels would save less than this share of the rounds together keep their routes.
constexpr double kWorth = 0.0025;

constexpr std::string_view kSchema = "ninferno-route-duel/1";
constexpr const char* kSection     = "duels";

using Json = nlohmann::json;

struct Store {
    std::mutex mutex;
    TuneMode mode = TuneMode::Off;
    std::filesystem::path file;
    std::map<int, std::string> boards;         // by device: what its results are kept under
    std::map<std::string, DuelResult> results; // by board and call, as the file names them
};

Store& store() {
    static Store s;
    return s;
}

// "<board>|q4k|a8|swiglu|n17408|k5120|t8"; the store's lock is held.
std::string entry_name(const Store& s, const Problem& p, std::int32_t width) {
    const auto board = s.boards.find(device_class().device);
    return (board == s.boards.end() ? std::string("?") : board->second) + '|' +
           qtype_name(p.qtype) + '|' + (p.policy == LinearPolicy::A16Only ? "a16" : "a8") + '|' +
           epilogue_name(p.epilogue) + "|n" + std::to_string(p.n) + "|k" + std::to_string(p.k) +
           "|t" + std::to_string(width);
}

// Everything a timing depends on but the call: the board, its driver, the build's kernels.
std::string board_name(const DeviceClass& d, std::string_view driver) {
    char pci[16];
    std::snprintf(pci, sizeof(pci), "0x%04x", static_cast<unsigned>(d.pci_device_id));
    return std::string(pci) + ':' + std::to_string(d.sms) + "sm|" + std::string(driver) + '|' +
           std::string(relative_kernel_digest());
}

Json to_json(const DuelResult& r) {
    Json times = Json::object();
    for (const auto& [route, us] : r.times_us) times[route_name(route)] = us;
    return {{"route", r.route ? Json(route_name(*r.route)) : Json(nullptr)}, {"us", times}};
}

std::optional<DuelResult> from_json(const Json& entry) {
    DuelResult r;
    if (!entry.at("route").is_null()) {
        r.route = parse_route(entry.at("route").get<std::string>());
        if (!r.route) return std::nullopt; // a route this build does not have
    }
    for (const auto& [name, us] : entry.at("us").items()) {
        if (const auto route = parse_route(name)) r.times_us.emplace_back(*route, us.get<double>());
    }
    return r;
}

} // namespace

DuelMenu duel_menu(const Ask& ask, const Problem& problem, const Weight& weight) {
    DuelMenu menu;
    auto ranked = relative_shortlist(ask, problem, weight);
    if (ranked.empty()) return menu;
    if (ranked.size() > 1) menu.gap = ranked[1].score - ranked[0].score;
    const Route walk = evidence_route(ask, problem, weight);
    const auto add   = [&](Route r) {
        if (std::ranges::find(menu.routes, r) == menu.routes.end()) menu.routes.push_back(r);
    };
    add(relative_route(ask, problem, weight).value_or(walk));
    const float first = ranked.front().score;
    if (const auto taken = std::ranges::find(ranked, menu.routes[0], &RelativeCandidate::route);
        taken != ranked.end())
        menu.lag = taken->score - first;
    const auto& list = relative_candidates(ask, problem, weight).empty() ? kUnseen : kTrusted;
    ranked.resize(std::min(ranked.size(), list.routes));
    std::erase_if(ranked, [&](const RelativeCandidate& c) { return c.score - first > list.span; });
    for (const auto& c : ranked) add(c.route);
    add(walk);
    std::erase_if(menu.routes, [&](Route r) { return round_keeps_matrix(ask, walk, r); });
    return menu;
}

std::vector<std::size_t> Duel::turn() const {
    std::vector<std::size_t> in(samples_.size());
    std::iota(in.begin(), in.end(), std::size_t{0});
    if (samples_.empty() || samples_.front().empty()) return in;
    std::size_t turns = 0;
    double best       = median_us(0);
    for (const std::size_t r : in) {
        turns = std::max(turns, samples_[r].size());
        best  = std::min(best, median_us(r));
    }
    std::erase_if(in, [&](std::size_t r) {
        return samples_[r].size() < turns || median_us(r) > best * (1 + kDrop);
    });
    if (turns >= kTurns || in.size() < 2) in.clear();
    // Every other turn runs the other way: a drift of the clocks falls on all alike.
    if (turns % 2 == 1) std::ranges::reverse(in);
    return in;
}

double Duel::median_us(std::size_t route) const {
    auto s = samples_[route];
    if (s.empty()) return INFINITY;
    std::ranges::nth_element(s, s.begin() + static_cast<std::ptrdiff_t>(s.size() / 2));
    return s[s.size() / 2];
}

std::size_t Duel::winner() const {
    std::size_t turns = 0;
    for (const auto& s : samples_) turns = std::max(turns, s.size());
    std::size_t best = 0;
    for (std::size_t r = 1; r < samples_.size(); ++r) {
        // A route that was dropped lost to one that was not.
        const bool stayed = samples_[r].size() == turns, held = samples_[best].size() == turns;
        if (stayed != held ? stayed : median_us(r) < median_us(best)) best = r;
    }
    return median_us(best) <= median_us(0) * (1 - kLead) ? best : 0;
}

std::vector<std::size_t> duel_order(std::span<const DuelBid> bids, double rounds_us) {
    std::vector<std::size_t> order(bids.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto saved = [&](std::size_t i) {
        const double share = kGain * std::exp(-kGainRate * bids[i].gap) + kLagGain * bids[i].lag;
        return bids[i].round_us * std::min(share, kMostGain);
    };
    const auto rate = [&](std::size_t i) { return saved(i) / std::max(bids[i].timing_us, 1.0); };
    std::ranges::stable_sort(order,
                             [&](std::size_t a, std::size_t b) { return rate(a) > rate(b); });
    double left = 0;
    while (!order.empty() && left + saved(order.back()) < kWorth * rounds_us) {
        left += saved(order.back());
        order.pop_back();
    }
    return order;
}

void set_route_duel(TuneMode mode, const std::filesystem::path& directory,
                    std::string_view driver) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    s.mode = mode;
    if (mode == TuneMode::Off) return;
    s.file             = (directory.empty() ? sys::cache_dir() : directory) / "route_duel.json";
    const auto& device = device_class();
    const auto board   = board_name(device, driver);
    s.boards[device.device] = board;
    const auto ours = [&](const std::string& name) { return name.starts_with(board + '|'); };
    std::erase_if(s.results, [&](const auto& r) { return ours(r.first); });
    if (mode == TuneMode::Retune) return;
    const auto document = read_cache_file(s.file, kSchema, kSection);
    if (!document) return;
    for (const auto& [name, entry] : (*document)[kSection].items()) {
        if (!ours(name)) continue;
        try {
            if (auto result = from_json(entry))
                s.results.insert_or_assign(name, std::move(*result));
        } catch (const std::exception&) {} // no entry this build writes: the call is dueled again
    }
}

TuneMode route_duel_mode() {
    std::lock_guard lock(store().mutex);
    return store().mode;
}

std::optional<DuelResult> duel_result(const Problem& problem, std::int32_t width) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (s.mode == TuneMode::Off) return std::nullopt;
    const auto it = s.results.find(entry_name(s, problem, width));
    return it == s.results.end() ? std::nullopt : std::optional(it->second);
}

void keep_duel_result(const Problem& problem, std::int32_t width, DuelResult result) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (s.mode == TuneMode::Off) return;
    s.results.insert_or_assign(entry_name(s, problem, width), std::move(result));
}

void save_duel_results() {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    Json document{{"schema", kSchema}, {kSection, Json::object()}};
    for (const auto& [name, result] : s.results) document[kSection][name] = to_json(result);
    save_cache_file(s.file, document, kSchema, kSection);
}

std::string route_duel_source() {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    std::string text;
    std::size_t count = 0;
    for (const auto& [name, result] : s.results) {
        if (!result.route) continue;
        text += name + ' ' + route_name(*result.route) + '\n';
        ++count;
    }
    return count == 0 ? "none" : std::to_string(count) + " calls sha256:" + sha256_hex(text);
}

std::optional<Route> dueled_route(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (ask.policy != RoutePolicy::Relative || ask.profile != Profile::Speed) return std::nullopt;
    const auto width  = duel_width(ask.tokens);
    const auto result = duel_result(problem, width);
    if (!result || !result->route) return std::nullopt;
    const auto menu = duel_menu(ask, problem, weight).routes;
    return std::ranges::find(menu, *result->route) == menu.end() ? std::nullopt : result->route;
}

} // namespace ninferno::ops::detail::generic
