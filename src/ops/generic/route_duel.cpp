#include "ops/generic/route_duel.h"

#include "core/cache_file.h"
#include "core/device_class.h"
#include "core/sha256.h"
#include "core/sys.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/relative_score.h"
#include "ops/generic/relative_selector.h"
#include "ops/generic/route_table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <mutex>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <tuple>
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
// Two turns time every route and drop those this far behind the best; two more settle the rest.
constexpr double kDrop       = 0.05;
constexpr std::size_t kOfAll = 2;
constexpr std::size_t kTurns = 4;
// What a winner has to gain on the route the call takes without a duel. Two timings of one
// kernel differ by less; a smaller gain is not worth other bytes.
constexpr double kLead = 0.01;
// What the companion's tile has to gain on a round to stay. A round of one token waits for the
// memory with the tile too, and gains in service what a start's replays say. One of more needs the
// clock, which a board at its power limit holds 1.5 % higher while it is cool, as in a start, and
// gains up to 2.2 % less in service (an RTX 4070 Ti SUPER and an RTX 5070 Ti). More replays do not
// tell: on the latter ninety took what the first did.
constexpr double kTileLead         = 0.02;
constexpr double kTileLeadOneToken = 0.01;
// A row this far over the fastest of its kind was lengthened by other work on the board: on a
// quiet RTX 4070 Ti SUPER none of 6,000 rows was. Of the rows of a start's duels, desktop frames
// of 0.4 and 1.7 ms lengthened 5 to 13 % and another program's 24 ms bursts 15 %, and the winners
// lost 0.2 % to the best routes at most; beside a program that never rested it was 26 %, and one
// winner in ten was slower than the route it replaced.
constexpr double kLengthened = 1.03;
constexpr double kBusy       = 0.20;
// The share of a call's time a duel saves: this much where the ranking's first two scores are
// equal, and less by this rate over their gap; and this much a point of score the route it takes
// without one lies behind the first.
constexpr double kGain     = 0.037;
constexpr double kGainRate = 0.8;
constexpr double kLagGain  = 0.04;
constexpr double kMostGain = 0.5;
// And this much where the shape's own kernel holds the call: of the time of the Q8_G32 calls of two
// models' rounds the best routes saved 0 to 3 % at one stream and 5 to 25 % at eight (RTX 3090,
// 4090 and 5090).
constexpr double kOwnGain = 0.05;
// And this much more where the ring tile is timed with no rule behind it: it took 2.0 and 1.9 % off
// the time of 78 calls of 2 to 4 tokens (an RTX 5090 and an RTX 5070 Ti, six formats, 26 shapes),
// however far apart the ranking's first two were. Without it a call the ranking is sure of would
// never meet the ring tile.
constexpr double kRingGain = 0.02;
// Calls of one width whose duels would save less than this share of its rounds together keep their
// routes. A share of the rounds of all widths fell on few of them: where three and four sequences
// had the companion's tile, the calls left out were those of one and two, whose rounds took 0.4 %
// longer (Qwen3.8 27B UD-IQ3_XXS, RTX 5070 Ti).
constexpr double kWorth = 0.0025;

// The number stands for the rules that judged the entries of a file: a build that would judge the
// same times otherwise raises it, and its first start times them again.
constexpr std::string_view kSchema = "ninferno-route-duel/3";
constexpr const char* kSection     = "duels";

using Json = nlohmann::json;

struct Store {
    std::mutex mutex;
    TuneMode mode = TuneMode::Off;
    std::filesystem::path file;
    std::map<int, std::string> boards;         // by device: what its results are kept under
    std::map<int, bool> companions;            // by device: whether its rounds run beside one
    std::map<std::string, DuelResult> results; // by board and call, as the file names them
};

Store& store() {
    static Store s;
    return s;
}

// "<board>|q4k|a8|swiglu|n17408|k5120|t", which a width ends; the store's lock is held.
std::string call_name(const Store& s, const Problem& p) {
    const auto board = s.boards.find(device_class().device);
    return (board == s.boards.end() ? std::string("?") : board->second) + '|' +
           qtype_name(p.qtype) + '|' + (p.policy == LinearPolicy::A16Only ? "a16" : "a8") + '|' +
           epilogue_name(p.epilogue) + "|n" + std::to_string(p.n) + "|k" + std::to_string(p.k) +
           "|t";
}

std::string entry_name(const Store& s, const DuelCall& c) {
    return call_name(s, c.problem) + std::to_string(c.width) + (c.own ? "|own" : "");
}

// Everything a winner depends on but the call: the board, whether its rounds run beside a
// companion, its driver, the build's kernels.
std::string board_name(const DeviceClass& d, std::string_view driver, bool companion) {
    char pci[16];
    std::snprintf(pci, sizeof(pci), "0x%04x", static_cast<unsigned>(d.pci_device_id));
    return std::string(pci) + ':' + std::to_string(d.sms) + "sm" + (companion ? "+walk" : "") +
           '|' + std::string(driver) + '|' + std::string(duel_kernel_digest());
}

std::string winner_name(const DuelResult& r) {
    return r.route ? route_name(*r.route) : std::string(kOwnKernel);
}

Json to_json(const DuelResult& r) {
    Json times = Json::object();
    for (const auto& [name, us] : r.times_us) times[name] = us;
    Json entry{{"route", winner_name(r)}, {"us", times}};
    if (r.round) {
        entry["round"] = {{"model", r.round->model},           {"lanes", r.round->lanes},
                          {"tokens", r.round->tokens},         {"tile", r.round->tile},
                          {"without_us", r.round->without_us}, {"with_us", r.round->with_us}};
    }
    return entry;
}

std::optional<DuelResult> from_json(const Json& entry) {
    const auto name = entry.at("route").get<std::string>();
    DuelResult r{parse_route(name), {}, {}};
    if (!r.route && name != kOwnKernel) return std::nullopt; // one this build does not have
    for (const auto& [timed, us] : entry.at("us").items()) {
        r.times_us.emplace_back(timed, us.get<double>());
    }
    if (const auto round = entry.find("round"); round != entry.end()) {
        r.round = {.model      = round->at("model").get<std::string>(),
                   .lanes      = round->at("lanes").get<int>(),
                   .tokens     = round->at("tokens").get<int>(),
                   .without_us = round->at("without_us").get<double>(),
                   .with_us    = round->at("with_us").get<double>(),
                   .tile       = round->at("tile").get<bool>()};
    }
    return r;
}

double fastest(const std::vector<double>& rows) { return *std::ranges::min_element(rows); }

// What a row takes: the mean of those that lie above the fastest by the rounding of their two time
// stamps alone. A stamp ticks every 1.024 us on the consumer boards, a quarter of a microsecond a
// call over a row of four, as much as separates the first routes of a call of 12.
double quiet_us(const std::vector<double>& rows) {
    constexpr double kStampsUs = 2 * 1.024;
    const double least         = fastest(rows);
    double sum                 = 0;
    int n                      = 0;
    for (const double us : rows) {
        if (us <= least + kStampsUs) sum += us, ++n;
    }
    return sum / n;
}

// The ring tile as a call of this width launches it without its rule, if it can.
std::optional<Route> ring_of(const Problem& problem, const Weight& weight, std::int32_t tokens) {
    const Route ring{Family::RingMma,
                     static_cast<std::uint8_t>(ring_call_schedule(problem, tokens))};
    const bool runs = route_admits(ring, weight, problem.policy) &&
                      candidate_speed_width(ring, problem, weight, tokens);
    return runs ? std::optional(ring) : std::nullopt;
}

// Whether a companion of this board's rounds follows the calls of `route`: the tile's int8 ones.
bool followed(const std::optional<Route>& route) {
    return route && route->family == Family::RingMma && route->schedule != kRingExact &&
           duels_for_companion();
}

} // namespace

std::string_view duel_kernel_digest() {
    static const std::string identity =
        sha256_hex(std::string("duel-kernels/1\n") + std::string(relative_kernel_digest()) + '\n' +
                   NINFERNO_DUEL_SHA256);
    return identity;
}

DuelMenu duel_menu(const Ask& ask, const Problem& problem, const Weight& weight) {
    DuelMenu menu;
    // Where the rule gives the ring tile the call, another kernel can still be the faster one to
    // eight tokens (a matrix of 1024 rows on an RTX 5070 Ti, Q3_K on an RTX 3090). Past them none
    // was, and none is beside a companion (rounds_tile).
    const auto ruled = ring_verify_route(problem, weight, ask.tokens, ask.followed);
    if (ruled && (ask.tokens > kRingContestedTokens || followed(ruled))) return menu;
    auto ranked = relative_shortlist(ask, problem, weight);
    if (ranked.empty()) return menu;
    // No score says how far the ring lies from the others.
    if (ranked.size() > 1 && !ruled) menu.gap = ranked[1].score - ranked[0].score;
    const Route walk = evidence_route(ask, problem, weight);
    const auto add   = [&](Route r) {
        if (std::ranges::find(menu.routes, r) == menu.routes.end()) menu.routes.push_back(r);
    };
    add(ruled ? *ruled : relative_route(ask, problem, weight).value_or(walk));
    const float first = ranked.front().score;
    if (const auto taken = std::ranges::find(ranked, menu.routes[0], &RelativeCandidate::route);
        taken != ranked.end())
        menu.lag = taken->score - first;
    const auto& list = relative_candidates(ask, problem, weight).empty() ? kUnseen : kTrusted;
    ranked.resize(std::min(ranked.size(), list.routes));
    std::erase_if(ranked, [&](const RelativeCandidate& c) { return c.score - first > list.span; });
    for (const auto& c : ranked) add(c.route);
    add(walk);
    // The ranking has no inputs of the ring tile: where no rule names it, nothing but a duel can,
    // or the rounds beside a companion.
    const auto ring = ring_of(problem, weight, ask.tokens);
    const bool here = ring && ask.tokens >= kRingMinTokens && !followed(ring);
    if (here) add(*ring);
    std::erase_if(menu.routes, [&](Route r) { return round_keeps_matrix(ask, walk, r); });
    menu.unranked = !ruled && here && std::ranges::find(menu.routes, *ring) != menu.routes.end();
    return menu;
}

std::optional<Route> rounds_tile(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (ask.tokens > kRingContestedTokens ||
        ring_verify_route(problem, weight, ask.tokens, ask.followed))
        return std::nullopt;
    const auto tile = ring_of(problem, weight, ask.tokens);
    return followed(tile) ? tile : std::nullopt;
}

double Duel::row_us(std::size_t route) const {
    return quiet_us(rows_[route]) - quiet_us(rows_.back());
}

std::vector<std::size_t> Duel::close() const {
    std::vector<std::size_t> in(rows_.size() - 1);
    std::iota(in.begin(), in.end(), std::size_t{0});
    if (turns() < kOfAll) return in;
    std::erase_if(in, [&](std::size_t r) { return rows_[r].size() < turns(); });
    double best = row_us(in.front());
    for (const std::size_t r : in) best = std::min(best, row_us(r));
    std::erase_if(in, [&](std::size_t r) { return r != 0 && row_us(r) > best * (1 + kDrop); });
    return in;
}

std::vector<std::size_t> Duel::turn() const {
    auto in = close();
    if (turns() >= kTurns || in.size() < 2) in.clear();
    // Another route first every turn. Other work can fall into step with the turns, taking the
    // board where the duel leaves it: it then lengthens the row of one place, not of one route.
    if (!in.empty())
        std::ranges::rotate(in, in.begin() + std::ssize(rows_.back()) % std::ssize(in));
    return in;
}

void Duel::add(std::span<const std::size_t> routes, std::span<const double> us) {
    rows_.back().push_back(us[0]);
    for (std::size_t i = 0; i < routes.size(); ++i) rows_[routes[i]].push_back(us[i + 1]);
}

void Duel::add(const Duel& other) {
    for (std::size_t r = 0; r < rows_.size(); ++r)
        rows_[r].insert(rows_[r].end(), other.rows_[r].begin(), other.rows_[r].end());
}

std::size_t Duel::winner() const {
    if (turns() == 0) return 0; // one route is no duel
    std::size_t best = 0;
    for (std::size_t r = 1; r + 1 < rows_.size(); ++r) {
        if (row_us(r) < row_us(best)) best = r;
    }
    return row_us(best) <= row_us(0) * (1 - kLead) ? best : 0;
}

int Duel::rows() const {
    std::size_t n = 0;
    for (const auto& r : rows_) n += r.size();
    return static_cast<int>(n);
}

int Duel::lengthened() const {
    if (turns() == 0) return 0;
    // Every row holds the filler's work: a quiet row of the filler outlasts none of them.
    double quickest = fastest(rows_.back());
    for (const auto& r : rows_) quickest = std::min(quickest, fastest(r));
    std::ptrdiff_t n = 0;
    for (const auto& r : rows_) {
        const double quiet = &r == &rows_.back() ? quickest : fastest(r);
        n += std::ranges::count_if(r, [&](double us) { return us > kLengthened * quiet; });
    }
    return static_cast<int>(n);
}

bool Duel::sound() const {
    if (turns() == 0) return true;
    for (std::size_t r = 0; r + 1 < rows_.size(); ++r) {
        if (row_us(r) <= 0) return false;
    }
    return true;
}

bool board_busy(int rows, int lengthened) { return lengthened > kBusy * rows; }

std::vector<std::size_t> duel_order(std::span<const DuelBid> bids,
                                    const std::map<std::int32_t, double>& rounds_us) {
    std::vector<std::size_t> order(bids.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto saved = [&](std::size_t i) {
        const double share = bids[i].own
                                 ? kOwnGain
                                 : kGain * std::exp(-kGainRate * bids[i].gap) +
                                       kLagGain * bids[i].lag + (bids[i].unranked ? kRingGain : 0);
        return bids[i].round_us * std::min(share, kMostGain);
    };
    const auto rate = [&](std::size_t i) { return saved(i) / std::max(bids[i].timing_us, 1.0); };
    std::ranges::stable_sort(order,
                             [&](std::size_t a, std::size_t b) { return rate(a) > rate(b); });
    double even_us = 0;
    for (const auto& [width, us] : rounds_us) even_us += us / static_cast<double>(rounds_us.size());
    std::map<std::int32_t, double> left;
    const auto worth_it = [&](std::size_t i) {
        double& lost = left[bids[i].width];
        if (lost + saved(i) >= kWorth * std::max(rounds_us.at(bids[i].width), even_us)) return true;
        lost += saved(i);
        return false;
    };
    // From the least time back for a microsecond on.
    std::vector<std::size_t> worth;
    std::ranges::copy_if(order | std::views::reverse, std::back_inserter(worth), worth_it);
    std::ranges::reverse(worth);
    return worth;
}

void set_route_duel(TuneMode mode, const std::filesystem::path& directory, std::string_view driver,
                    bool companion) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    s.mode = mode;
    if (mode == TuneMode::Off) {
        s.results.clear();
        return;
    }
    const auto folder           = directory.empty() ? sys::cache_dir() : directory;
    s.file                      = folder.empty() ? folder : folder / "route_duel.json";
    const auto& device          = device_class();
    const auto board            = board_name(device, driver, companion);
    s.boards[device.device]     = board;
    s.companions[device.device] = companion;
    const auto ours = [&](const std::string& name) { return name.starts_with(board + '|'); };
    if (mode == TuneMode::Retune) {
        std::erase_if(s.results, [&](const auto& r) { return ours(r.first); });
        return;
    }
    const auto document = read_cache_file(s.file, kSchema, kSection);
    if (!document) return;
    for (const auto& [name, entry] : (*document)[kSection].items()) {
        if (!ours(name)) continue;
        try {
            if (auto result = from_json(entry)) s.results.try_emplace(name, std::move(*result));
        } catch (const std::exception&) {} // no entry this build writes: the call is dueled again
    }
}

bool duels_for_companion() {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    const auto it = s.companions.find(device_class().device);
    return it != s.companions.end() && it->second;
}

std::optional<DuelResult> duel_result(const DuelCall& call) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (s.mode == TuneMode::Off) return std::nullopt;
    const auto it = s.results.find(entry_name(s, call));
    return it == s.results.end() ? std::nullopt : std::optional(it->second);
}

void keep_duel_result(const DuelCall& call, DuelResult result) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (s.mode == TuneMode::Off) return;
    s.results.insert_or_assign(entry_name(s, call), std::move(result));
}

void forget_duel_result(const DuelCall& call) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    s.results.erase(entry_name(s, call));
}

void save_duel_results() {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (s.file.empty()) throw std::runtime_error("no cache directory (HOME unset)");
    Json document{{"schema", kSchema}, {kSection, Json::object()}};
    for (const auto& [name, result] : s.results) document[kSection][name] = to_json(result);
    // Retune: a call its seconds did not reach keeps no winner of an earlier start either.
    const auto board = s.boards.find(device_class().device);
    const std::string forgotten =
        s.mode == TuneMode::Retune && board != s.boards.end() ? board->second + '|' : "";
    save_cache_file(s.file, document, kSchema, kSection, forgotten);
}

namespace {

bool same_problem(const Problem& a, const Problem& b) {
    return a.qtype == b.qtype && a.policy == b.policy && a.epilogue == b.epilogue && a.n == b.n &&
           a.k == b.k;
}

// Times a round both ways and leaves its calls with what was the quicker. A call that has the tile
// already, from another round, keeps it.
RoundVerdict heard(const TileRound& round, std::string_view model,
                   const std::function<double(const TileRound&)>& us) {
    struct Former {
        const TileRound::Call* c;
        std::optional<DuelResult> kept;
        DuelResult answer; // of `kept`, or of the duel that took the call from its own kernel
    };

    std::vector<Former> former;
    for (const TileRound::Call& c : round.calls) {
        auto answer = answering_duel(c.call).value_or(DuelResult{});
        if (answer.route != c.tile) former.push_back({&c, duel_result(c.call), std::move(answer)});
    }
    RoundVerdict verdict{.model = std::string(model), .lanes = round.lanes, .tokens = round.tokens};
    const auto put = [&] {
        for (const Former& f : former) {
            DuelResult now = f.answer;
            if (verdict.tile) now.route = f.c->tile;
            now.round = verdict;
            keep_duel_result(f.c->call, std::move(now));
        }
    };
    verdict.without_us = us(round);
    verdict.tile       = true;
    put();
    try {
        verdict.with_us = us(round);
    } catch (...) {
        for (Former& f : former) {
            if (f.kept) {
                keep_duel_result(f.c->call, std::move(*f.kept));
            } else {
                forget_duel_result(f.c->call);
            }
        }
        throw;
    }
    const double lead = round.lanes * round.tokens == 1 ? kTileLeadOneToken : kTileLead;
    verdict.tile      = verdict.with_us < verdict.without_us * (1 - lead);
    put();
    return verdict;
}

// A start records a call its shape's own kernel lost as one of the generic path.
std::optional<RoundVerdict> verdict_on(const DuelCall& call) {
    const auto result = answering_duel(call);
    return result ? result->round : std::nullopt;
}

// The verdict on the call's matrix at the width nearest to its own.
std::optional<RoundVerdict> nearest_verdict(const DuelCall& call,
                                            std::span<const TileRound> rounds) {
    std::optional<RoundVerdict> nearest;
    int apart = 0;
    for (const TileRound& r : rounds) {
        for (const TileRound::Call& c : r.calls) {
            const int widths = std::abs(c.call.width - call.width);
            if (!same_problem(c.call.problem, call.problem) || (nearest && widths >= apart))
                continue;
            if (auto verdict = verdict_on(c.call)) {
                nearest = std::move(verdict);
                apart   = widths;
            }
        }
    }
    return nearest;
}

} // namespace

bool TileRound::open() const {
    return std::ranges::any_of(calls, [](const Call& c) { return !verdict_on(c.call); });
}

void give_tiles(TileReport& report, std::span<const TileRound> rounds, std::string_view model,
                const std::function<double(const TileRound&)>& us,
                const std::function<bool(const TileRound&)>& time_for) {
    for (const TileRound& r : rounds) {
        if (!r.asks || !r.open() || !time_for(r)) continue;
        const RoundVerdict verdict = heard(r, model, us);
        ++report.rounds;
        if (verdict.tile) report.given += static_cast<int>(r.calls.size());
    }
    std::vector<std::pair<const TileRound::Call*, RoundVerdict>> others;
    for (const TileRound& r : rounds) {
        for (const TileRound::Call& c : r.calls) {
            if (verdict_on(c.call)) continue;
            if (auto verdict = nearest_verdict(c.call, rounds))
                others.emplace_back(&c, std::move(*verdict));
        }
    }
    for (auto& [c, verdict] : others) {
        auto result = answering_duel(c->call).value_or(DuelResult{});
        if (verdict.tile) result.route = c->tile;
        report.given += verdict.tile;
        result.round = std::move(verdict);
        keep_duel_result(c->call, std::move(result));
    }
}

std::vector<std::string> round_verdicts(std::string_view model) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    const auto board = s.boards.find(device_class().device);
    if (s.mode == TuneMode::Off || board == s.boards.end()) return {};
    std::map<std::tuple<int, int, double, double, bool>, int> calls; // of a verdict
    for (const auto& [name, r] : s.results) {
        if (!r.round || r.round->model != model || !name.starts_with(board->second + '|')) continue;
        const RoundVerdict& v = *r.round;
        ++calls[{v.lanes, v.tokens, v.without_us, v.with_us, v.tile}];
    }
    std::vector<std::string> lines;
    for (const auto& [verdict, n] : calls) {
        const auto& [lanes, tokens, without_us, with_us, tile] = verdict;
        char line[160];
        std::snprintf(line, sizeof(line),
                      "a round of %d x %d takes %.0f us with the companion's tile for %d call%s, "
                      "%.0f without%s",
                      lanes, tokens, with_us, n, n == 1 ? "" : "s", without_us,
                      tile ? "" : ": it stays without");
        lines.emplace_back(line);
    }
    return lines;
}

std::string route_duel_source(std::span<const SeenProblem> calls) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    std::map<std::string, std::string> winners;
    for (const SeenProblem& call : calls) {
        const auto name = call_name(s, call.problem);
        for (auto it = s.results.lower_bound(name);
             it != s.results.end() && it->first.starts_with(name); ++it) {
            winners.emplace(it->first, winner_name(it->second));
        }
    }
    std::string text;
    for (const auto& [name, route] : winners) text += name + ' ' + route + '\n';
    return winners.empty() ? "none"
                           : std::to_string(winners.size()) + " calls sha256:" + sha256_hex(text);
}

std::optional<DuelResult> answering_duel(const DuelCall& call) {
    auto result = duel_result(call);
    if (!result && !call.own) {
        result = duel_result({call.problem, call.width, true});
        if (result && !result->route) result.reset();
    }
    return result;
}

namespace {

// The route that won `duel`, where the call's own menu holds it, or the rounds gave it.
std::optional<Route> winner_of(const Ask& ask, const Problem& problem, const Weight& weight,
                               const std::optional<DuelResult>& duel) {
    if (!duel || !duel->route) return std::nullopt;
    if (duel->route == rounds_tile(ask, problem, weight)) return duel->route;
    const auto menu = duel_menu(ask, problem, weight).routes;
    return std::ranges::find(menu, *duel->route) == menu.end() ? std::nullopt : duel->route;
}

bool takes_duels(const Ask& ask) {
    return ask.policy == RoutePolicy::Relative && ask.profile == Profile::Speed;
}

} // namespace

std::optional<Route> dueled_route(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (!takes_duels(ask)) return std::nullopt;
    return winner_of(ask, problem, weight, answering_duel({problem, duel_width(ask.tokens)}));
}

bool dueled_over_own(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (!takes_duels(ask)) return false;
    return winner_of(ask, problem, weight, duel_result({problem, duel_width(ask.tokens), true}))
        .has_value();
}

bool own_won_duel(const Ask& ask, const Problem& problem) {
    if (!takes_duels(ask)) return false;
    const auto duel = duel_result({problem, duel_width(ask.tokens), true});
    return duel && !duel->route && !duel->undueled();
}

} // namespace ninferno::ops::detail::generic
