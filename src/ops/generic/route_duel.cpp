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
// What a winner has to gain on the route the call takes without a duel: more than its lead moves
// between two starts that time the same call. Six starts a board, each timing every call again, a
// rival's lead in one start against the same in another, percent: RTX 3090 (76 calls of
// Qwen3.8-27B UD-Q4_K_S) 0.6 at the median, 2.5 for 95 of 100 pairs; RTX 4070 Ti (27 calls of
// Qwen3.8-9B) 0.3 and 1.6. Winners that the other five starts put behind the route they replaced,
// a start: 0.33 of 33.5 at a lead of 1 %, none of 28.3 at 2 % and none of 20.3 at 3 % on the
// first board, and 0.17 of 7.3, none of 5.5 and none of 4.2 on the second. Of the time the
// winners save by the mean of all six starts 2 % keeps 96 and 89 %, 3 % keeps 82 and 75.
constexpr double kLead = 0.02;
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
// A board's pace has settled when the timer's row took the same for this long: each quarter of
// the time lies within kLevel of the whole, by the median of its rows, kLevelRows of them at
// least. A slow window of an RTX 2080 Ti holds one pace for 10 ms at most. A row within kOffPace
// of the settled pace keeps it, and moves it by kFollow of the difference: a quiet board's rows
// wander by what its clocks do under the calls' different loads (an RTX 3090's 166 to 181 us
// about 170 over the 290 turns of a start, an RTX 4090's and an RTX 2080 Ti's within 3 %), and a
// slow window's are 19 % over at its edge and 40 to 85 % inside. Its last 15 ms, 4 to 7 % over,
// pass in the wait that the window's first turn begins.
constexpr double kSettledMs      = 50.0;
constexpr std::size_t kQuarters  = 4;
constexpr std::size_t kLevelRows = 2;
constexpr double kLevel          = 0.01;
constexpr double kOffPace        = 0.12;
constexpr double kFollow         = 0.25;
// The pace is back when this many rows in a row keep it: a slowdown's stretches lie 50 ms and
// more apart, and a level stretch of 50 ms is not waited for between them.
constexpr int kBack = 3;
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

// The file of the winners, and that of the rounds' verdicts on the tile. The number stands for
// the rules that judged the entries of a file: a build that would judge the same times otherwise
// raises it, and its first start times them again. The two kinds of entry were one file's until
// schema 3. Schemas 5 through 9 change the incumbent of some duels: a close race keeps a different
// route. A mixed graph may also start its wider calls on another route, so recheck its tile
// verdict. Schema 10 separates races with and without a verify rule. An old
// result for a registered kernel can otherwise answer above that boundary.
constexpr std::string_view kSchema      = "ninferno-route-duel/10";
constexpr const char* kSection          = "duels";
constexpr std::string_view kRoundSchema = "ninferno-round-tiles/2";
constexpr const char* kRoundSection     = "rounds";

using Json = nlohmann::json;

// A device as its last start set it up (DuelSetup). Each device of a process has its own: an
// engine that starts on a second card changes nothing of the first one's.
struct Card {
    std::string board;                  // what its results are kept under
    bool companion   = false;           // its round graphs run beside one
    bool duels       = false;           // its winners serve
    bool again       = false;           // the start times all of them again (TuneMode::Retune)
    RoundTiles tiles = RoundTiles::Off; // and Off without a companion
};

struct Store {
    std::mutex mutex;
    std::filesystem::path file, rounds_file;
    std::map<int, Card> cards;                    // by device
    std::map<std::string, DuelResult> results;    // by board and call, as the file names them
    std::map<std::string, RoundVerdict> verdicts; // the rounds' on a call's tile, likewise
};

Store& store() {
    static Store s;
    return s;
}

// The calling thread's device, as set up or as no start has; the store's lock is held.
const Card& this_card(const Store& s) {
    static const Card kNone;
    const auto it = s.cards.find(device_class().device);
    return it == s.cards.end() ? kNone : it->second;
}

// "<board>|q4k|a8|swiglu|n17408|k5120|t", which a width ends; the store's lock is held.
std::string call_name(const Store& s, const Problem& p) {
    const std::string& board = this_card(s).board;
    return (board.empty() ? std::string("?") : board) + '|' + qtype_name(p.qtype) + '|' +
           (p.policy == LinearPolicy::A16Only ? "a16" : "a8") + '|' + epilogue_name(p.epilogue) +
           "|n" + std::to_string(p.n) + "|k" + std::to_string(p.k) + "|t";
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
    return Json{{"route", winner_name(r)}, {"us", times}, {"allowed_first", r.allowed_first}};
}

std::optional<DuelResult> from_json(const Json& entry) {
    const auto name = entry.at("route").get<std::string>();
    DuelResult r{parse_route(name), {}};
    if (!r.route && name != kOwnKernel) return std::nullopt; // one this build does not have
    entry.at("allowed_first").get_to(r.allowed_first);
    for (const auto& [timed, us] : entry.at("us").items()) {
        r.times_us.emplace_back(timed, us.get<double>());
    }
    return r;
}

Json to_json(const RoundVerdict& v) {
    return Json{{"model", v.model}, {"lanes", v.lanes},           {"tokens", v.tokens},
                {"tile", v.tile},   {"without_us", v.without_us}, {"with_us", v.with_us}};
}

RoundVerdict verdict_from_json(const Json& entry) {
    return {.model      = entry.at("model").get<std::string>(),
            .lanes      = entry.at("lanes").get<int>(),
            .tokens     = entry.at("tokens").get<int>(),
            .without_us = entry.at("without_us").get<double>(),
            .with_us    = entry.at("with_us").get<double>(),
            .tile       = entry.at("tile").get<bool>()};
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
           beside_companion();
}

} // namespace

std::string_view duel_kernel_digest() {
    static const std::string identity =
        sha256_hex(std::string("duel-kernels/1\n") + std::string(relative_kernel_digest()) + '\n' +
                   NINFERNO_DUEL_SHA256);
    return identity;
}

std::int32_t duel_width(const Problem& problem, std::int32_t tokens) {
    const auto band = duel_band(tokens);
    if (tokens == band || !ring_k(problem.k) || !ring_on_device()) return band;
    // Keep distinct exact tiles apart even when their menus have the same names.
    if (!allows_a8(problem.policy)) {
        if (ring_verify_band(problem, band) == kRingExact)
            return ring_columns(kRingExact, tokens) / ring_planes_of(kRingExact);
        return band;
    }
    // Within a single-plane tile the verify rule can start partway through.
    // Below it the shape's own kernel may race. Above it the tile owns the
    // call, so a win against that kernel cannot replace the tile. The work
    // increases with width. Find the last width below the rule in this band.
    if (!ring_verify_schedule(problem, band) || ring_verify_schedule(problem, tokens)) return band;
    auto last = band - 1;
    while (last > tokens && ring_verify_schedule(problem, last)) --last;
    return last;
}

DuelMenu duel_menu(const Ask& ask, const Problem& problem, const Weight& weight) {
    DuelMenu menu;
    // A tile beside its companion is for the rounds to judge, never an isolated call.
    const auto ruled = ring_verify_route(problem, weight, ask.tokens);
    if (ruled && followed(ruled)) return menu;
    auto ranked = relative_shortlist(ask, problem, weight);
    if (ranked.empty()) return menu;
    // The rule gives even a wide verify to the tile where there is enough work for its CTAs.
    // The ranking has no score for it. Let just the first alternative challenge it there:
    // timing the full list at every width would compete with the narrow calls for the budget.
    if (ruled && ask.tokens > kRingContestedTokens) {
        if (ranked.front().route == *ruled) return menu;
        menu.routes = {*ruled, ranked.front().route};
        if (untimed_relative(ask, problem, weight, ruled))
            std::swap(menu.routes.front(), menu.routes.back());
        return menu;
    }
    // No score says how far the ring lies from the others.
    if (ranked.size() > 1 && !ruled) menu.gap = ranked[1].score - ranked[0].score;
    const Route walk = evidence_route(ask, problem, weight);
    const auto add   = [&](Route r) {
        if (std::ranges::find(menu.routes, r) == menu.routes.end()) menu.routes.push_back(r);
    };
    const auto choice = untimed_relative(ask, problem, weight, ruled);
    add(choice ? choice->route : ruled.value_or(walk));
    const float first = ranked.front().score;
    if (const auto taken = std::ranges::find(ranked, menu.routes[0], &RelativeCandidate::route);
        taken != ranked.end())
        menu.lag = taken->score - first;
    const auto& list = relative_candidates(ask, problem, weight).empty() ? kUnseen : kTrusted;
    ranked.resize(std::min(ranked.size(), list.routes));
    std::erase_if(ranked, [&](const RelativeCandidate& c) { return c.score - first > list.span; });
    for (const auto& c : ranked) add(c.route);
    add(walk);
    // The fit has no score for the ring. Keep it in the race even when the narrow
    // matrix rule has already put it first, except beside a companion.
    const auto ring = ring_of(problem, weight, ask.tokens);
    const bool here = ring && ask.tokens >= kRingMinTokens && !followed(ring);
    if (here) add(*ring);
    std::erase_if(menu.routes, [&](Route r) { return round_keeps_matrix(ask, walk, r); });
    menu.unranked = !ruled && here && std::ranges::find(menu.routes, *ring) != menu.routes.end();
    return menu;
}

std::optional<Route> rounds_tile(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (ask.tokens > kRingContestedTokens || ring_verify_route(problem, weight, ask.tokens))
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

// A retained incumbent is not proof of a lead over the first route of a
// different menu. Record the decisions once. The raw times need not be consulted
// on a cache hit, and the names alone can enter the fingerprint.
void DuelResult::restrict_transfer() {
    if (!route) return;
    const auto winner = route_name(*route);
    allowed_first     = {winner};
    const auto it =
        std::ranges::find_if(times_us, [&](const auto& t) { return t.first == winner; });
    if (it == times_us.end() || !(it->second > 0)) return;
    for (const auto& [name, us] : times_us) {
        if (name != winner && it->second <= us * (1 - kLead)) allowed_first.push_back(name);
    }
    std::ranges::sort(allowed_first);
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

bool board_unpaced(int duels, int unpaced) { return unpaced > kBusy * duels; }

double Pace::level(std::size_t from, std::size_t to) const {
    std::vector<double> us;
    for (std::size_t i = from; i < to; ++i) us.push_back(rows_[i].us);
    const auto middle = us.begin() + std::ssize(us) / 2;
    std::ranges::nth_element(us, middle);
    return *middle;
}

void Pace::wait(bool back) {
    rows_.clear();
    back_ = back && settled();
    kept_ = 0;
}

void Pace::take(double us) {
    if (settled() && std::abs(us - us_) > kOffPace * us_) ++moved_;
    us_ = us;
}

bool Pace::add(double ms, double us) {
    if (back_) {
        kept_ = keeps(us) ? kept_ + 1 : 0;
        if (kept_ == kBack) return true;
    }
    rows_.push_back({ms, us});
    // The rows of the last kSettledMs, once the wait is that long.
    if (ms - rows_.front().ms < kSettledMs) return false;
    std::size_t from = rows_.size() - 1;
    while (from > 0 && ms - rows_[from - 1].ms <= kSettledMs) --from;
    const std::size_t rows = rows_.size() - from;
    if (rows < kQuarters * kLevelRows) return false;
    const double all = level(from, rows_.size());
    for (std::size_t q = 0; q < kQuarters; ++q) {
        const double part = level(from + rows * q / kQuarters, from + rows * (q + 1) / kQuarters);
        if (std::abs(part - all) > kLevel * all) return false;
    }
    take(all);
    return true;
}

void Pace::take_last() {
    if (rows_.empty()) return;
    std::size_t from = rows_.size() - 1;
    while (from > 0 && rows_.back().ms - rows_[from - 1].ms <= kSettledMs) --from;
    take(level(from, rows_.size()));
}

bool Pace::keeps(double us) {
    if (!settled()) return true;
    const bool kept = std::abs(us - us_) <= kOffPace * us_;
    if (kept) us_ += kFollow * (us - us_);
    return kept;
}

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

void set_route_duel(const DuelSetup& setup, const std::filesystem::path& directory,
                    std::string_view driver) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    const auto& device = device_class();
    Card& card         = s.cards[device.device];
    const auto board   = board_name(device, driver, setup.companion);
    // What the device has under its name, and what its last start left under another one (with a
    // companion, or without).
    const auto ours = [&](const std::string& name) { return name.starts_with(board + '|'); };
    const auto had  = [&, before = card.board](const std::string& name) {
        return ours(name) || (!before.empty() && name.starts_with(before + '|'));
    };
    card.board     = board;
    card.companion = setup.companion;
    card.duels     = setup.timing != TuneMode::Off;
    card.again     = setup.timing == TuneMode::Retune;
    card.tiles     = setup.companion ? setup.tiles : RoundTiles::Off;
    // A start that takes none of them drops what its device had, unless another device of the
    // same board still takes it (two cards of one kind share their entries); one that times them
    // all again drops them for the board.
    const auto another_takes = [&](const std::string& name, bool verdicts) {
        return std::ranges::any_of(s.cards, [&](const auto& other) {
            const Card& c = other.second;
            return other.first != device.device && !c.board.empty() &&
                   name.starts_with(c.board + '|') &&
                   (verdicts ? c.tiles == RoundTiles::Auto : c.duels);
        });
    };
    const auto drop = [&](auto& kept, bool taken, bool verdicts) {
        std::erase_if(kept, [&](const auto& entry) {
            if (!had(entry.first)) return false;
            return card.again || (!taken && !another_takes(entry.first, verdicts));
        });
    };
    drop(s.results, card.duels, false);
    drop(s.verdicts, card.tiles == RoundTiles::Auto, true);
    const auto folder = directory.empty() ? sys::cache_dir() : directory;
    if (card.duels) s.file = folder.empty() ? folder : folder / "route_duel.json";
    if (card.tiles == RoundTiles::Auto) {
        s.rounds_file = folder.empty() ? folder : folder / "round_tiles.json";
    }
    if (card.again) return;
    // An entry no build writes is left out: the call is dueled, or its round timed, again.
    if (card.duels) {
        if (const auto document = read_cache_file(s.file, kSchema, kSection)) {
            for (const auto& [name, entry] : (*document)[kSection].items()) {
                if (!ours(name)) continue;
                try {
                    if (auto result = from_json(entry))
                        s.results.try_emplace(name, std::move(*result));
                } catch (const std::exception&) {}
            }
        }
    }
    if (card.tiles == RoundTiles::Auto) {
        if (const auto document = read_cache_file(s.rounds_file, kRoundSchema, kRoundSection)) {
            for (const auto& [name, entry] : (*document)[kRoundSection].items()) {
                if (!ours(name)) continue;
                try {
                    s.verdicts.try_emplace(name, verdict_from_json(entry));
                } catch (const std::exception&) {}
            }
        }
    }
}

bool beside_companion() {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    return this_card(s).companion;
}

RoundTiles round_tiles() {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    return this_card(s).tiles;
}

std::optional<DuelResult> duel_result(const DuelCall& call) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (!this_card(s).duels) return std::nullopt;
    const auto it = s.results.find(entry_name(s, call));
    return it == s.results.end() ? std::nullopt : std::optional(it->second);
}

void keep_duel_result(const DuelCall& call, DuelResult result) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (!this_card(s).duels) return;
    s.results.insert_or_assign(entry_name(s, call), std::move(result));
}

void forget_duel_result(const DuelCall& call) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    s.results.erase(entry_name(s, call));
}

namespace {

// Retune: a call or a round its seconds did not reach keeps nothing of an earlier start either.
// The names of the file's entries that go; the store's lock is held.
std::string forgotten(const Store& s) {
    const Card& card = this_card(s);
    return card.again && !card.board.empty() ? card.board + '|' : std::string();
}

} // namespace

void save_duel_results() {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (s.file.empty()) throw std::runtime_error("no cache directory (HOME unset)");
    Json document{{"schema", kSchema}, {kSection, Json::object()}};
    for (const auto& [name, result] : s.results) document[kSection][name] = to_json(result);
    save_cache_file(s.file, document, kSchema, kSection, forgotten(s));
}

void save_round_tiles() {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (s.rounds_file.empty()) throw std::runtime_error("no cache directory (HOME unset)");
    Json document{{"schema", kRoundSchema}, {kRoundSection, Json::object()}};
    for (const auto& [name, verdict] : s.verdicts) document[kRoundSection][name] = to_json(verdict);
    save_cache_file(s.rounds_file, document, kRoundSchema, kRoundSection, forgotten(s));
}

namespace {

// The rounds' verdict kept for exactly this call, where they decide by verdicts.
std::optional<RoundVerdict> round_verdict(const DuelCall& call) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (this_card(s).tiles != RoundTiles::Auto) return std::nullopt;
    const auto it = s.verdicts.find(entry_name(s, call));
    return it == s.verdicts.end() ? std::nullopt : std::optional(it->second);
}

void keep_round_verdict(const DuelCall& call, RoundVerdict verdict) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    if (this_card(s).tiles != RoundTiles::Auto) return;
    s.verdicts.insert_or_assign(entry_name(s, call), std::move(verdict));
}

void forget_round_verdict(const DuelCall& call) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    s.verdicts.erase(entry_name(s, call));
}

bool same_problem(const Problem& a, const Problem& b) {
    return a.qtype == b.qtype && a.policy == b.policy && a.epilogue == b.epilogue && a.n == b.n &&
           a.k == b.k;
}

// The verdict that decides a call launched now. A start records a call its shape's own kernel
// lost as one of the generic path: such a call has the verdict it got with that kernel, where a
// route took it from there, the tile or a duel's winner.
std::optional<RoundVerdict> verdict_on(const DuelCall& call) {
    auto verdict = round_verdict(call);
    if (!verdict && !call.own) {
        const DuelCall own{call.problem, call.width, true};
        verdict = round_verdict(own);
        if (verdict && !verdict->tile) {
            const auto duel = duel_result(own);
            if (!duel || !duel->route) verdict.reset();
        }
    }
    return verdict;
}

// Times a round both ways and leaves its calls with what was the quicker. A call that has the tile
// already, from another round, keeps it.
RoundVerdict heard(const TileRound& round, std::string_view model,
                   const std::function<double(const TileRound&)>& us) {
    struct Former {
        const TileRound::Call* c;
        std::optional<RoundVerdict> kept;
    };

    std::vector<Former> former;
    for (const TileRound::Call& c : round.calls) {
        const auto has = verdict_on(c.call);
        if (!has || !has->tile) former.push_back({&c, round_verdict(c.call)});
    }
    RoundVerdict verdict{.model = std::string(model), .lanes = round.lanes, .tokens = round.tokens};
    const auto put = [&] {
        for (const Former& f : former) keep_round_verdict(f.c->call, verdict);
    };
    verdict.without_us = us(round);
    verdict.tile       = true;
    put();
    try {
        verdict.with_us = us(round);
    } catch (...) {
        for (Former& f : former) {
            if (f.kept) {
                keep_round_verdict(f.c->call, std::move(*f.kept));
            } else {
                forget_round_verdict(f.c->call);
            }
        }
        throw;
    }
    const double lead = round.lanes * round.tokens == 1 ? kTileLeadOneToken : kTileLead;
    verdict.tile      = verdict.with_us < verdict.without_us * (1 - lead);
    put();
    return verdict;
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
        report.given += verdict.tile;
        keep_round_verdict(c->call, std::move(verdict));
    }
}

void close_tiles(TileReport& report, std::span<const TileRound> rounds) {
    std::vector<const DuelCall*> counted;
    for (const TileRound& r : rounds) {
        for (const TileRound::Call& c : r.calls) {
            const auto verdict = verdict_on(c.call);
            if (!verdict || !verdict->tile) continue;
            const bool seen = std::ranges::any_of(counted, [&](const DuelCall* o) {
                return same_problem(o->problem, c.call.problem) && o->width == c.call.width &&
                       o->own == c.call.own;
            });
            if (!seen) counted.push_back(&c.call);
        }
    }
    report.on_tile = static_cast<int>(counted.size());
    if (report.rounds == 0) return;
    try {
        save_round_tiles();
    } catch (const std::exception& error) { report.unwritten = error.what(); }
}

std::string TileReport::text() const {
    const auto count = [](int n, std::string what) {
        return std::to_string(n) + ' ' + what + (n == 1 ? "" : "s");
    };
    std::string line;
    const auto say = [&](const std::string& part) {
        line += (line.empty() ? "round tiles: " : "; ") + part;
    };
    if (rounds > 0) {
        char took[32];
        std::snprintf(took, sizeof(took), "%.1f s", seconds);
        say(count(rounds, "round") + " timed in " + took +
            (given > 0 ? " gave " + count(given, "call") : " gave no call") +
            " the tile a companion reads ahead for");
    } else if (on_tile > 0) {
        say(count(on_tile, "call") + " on the tile an earlier start's rounds gave " +
            (on_tile == 1 ? "it" : "them"));
    }
    if (!error.empty()) say("the rounds' timing ended early (" + error + ")");
    if (!unwritten.empty()) say("not kept for the next start: " + unwritten);
    return line;
}

std::vector<std::string> round_verdicts(std::string_view model) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    const Card& card = this_card(s);
    if (card.tiles != RoundTiles::Auto || card.board.empty()) return {};
    std::map<std::tuple<int, int, double, double, bool>, int> calls; // of a verdict
    for (const auto& [name, v] : s.verdicts) {
        if (v.model != model || !name.starts_with(card.board + '|')) continue;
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
            auto decision = winner_name(it->second);
            for (const auto& first : it->second.allowed_first) decision += " over " + first;
            winners.emplace(it->first, std::move(decision));
        }
    }
    std::string text;
    for (const auto& [name, route] : winners) text += name + ' ' + route + '\n';
    return winners.empty() ? "none"
                           : std::to_string(winners.size()) + " calls sha256:" + sha256_hex(text);
}

std::string round_tiles_source(std::span<const SeenProblem> calls) {
    Store& s = store();
    std::lock_guard lock(s.mutex);
    std::map<std::string, bool> tiles;
    for (const SeenProblem& call : calls) {
        const auto name = call_name(s, call.problem);
        for (auto it = s.verdicts.lower_bound(name);
             it != s.verdicts.end() && it->first.starts_with(name); ++it) {
            tiles.emplace(it->first, it->second.tile);
        }
    }
    std::string text;
    for (const auto& [name, tile] : tiles) text += name + (tile ? " tile\n" : " none\n");
    return tiles.empty() ? "none"
                         : std::to_string(tiles.size()) + " calls sha256:" + sha256_hex(text);
}

std::optional<DuelResult> answering_duel(const DuelCall& call) {
    auto result = duel_result(call);
    if (!result && !call.own) {
        result = duel_result({call.problem, call.width, true});
        if (result && !result->route) result.reset();
    }
    return result;
}

std::optional<Route> DuelResult::winner_in(std::span<const Route> menu) const {
    if (!route || std::ranges::find(menu, *route) == menu.end()) return std::nullopt;
    if (!allowed_first.empty() &&
        std::ranges::find(allowed_first, route_name(menu.front())) == allowed_first.end())
        return std::nullopt;
    return route;
}

namespace {

std::optional<Route> winner_of(const Ask& ask, const Problem& problem, const Weight& weight,
                               const std::optional<DuelResult>& duel) {
    if (!duel || !duel->route) return std::nullopt;
    return duel->winner_in(duel_menu(ask, problem, weight).routes);
}

bool takes_duels(const Ask& ask) {
    return ask.policy == RoutePolicy::Relative && ask.profile == Profile::Speed;
}

} // namespace

std::optional<Route> given_tile(const Ask& ask, const Problem& problem, const Weight& weight,
                                bool own) {
    if (!takes_duels(ask)) return std::nullopt;
    const RoundTiles mode = round_tiles();
    if (mode == RoundTiles::Off) return std::nullopt;
    const auto tile = rounds_tile(ask, problem, weight);
    if (!tile || mode == RoundTiles::On) return tile;
    const DuelCall call{problem, duel_width(problem, ask.tokens), own};
    const auto verdict = own ? round_verdict(call) : verdict_on(call);
    return verdict && verdict->tile ? tile : std::nullopt;
}

std::optional<Route> dueled_route(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (!takes_duels(ask)) return std::nullopt;
    if (const auto tile = given_tile(ask, problem, weight)) return tile;
    return winner_of(ask, problem, weight,
                     answering_duel({problem, duel_width(problem, ask.tokens)}));
}

bool dueled_over_own(const Ask& ask, const Problem& problem, const Weight& weight) {
    if (!takes_duels(ask)) return false;
    if (given_tile(ask, problem, weight, true)) return true;
    return winner_of(ask, problem, weight,
                     duel_result({problem, duel_width(problem, ask.tokens), true}))
        .has_value();
}

bool own_won_duel(const Ask& ask, const Problem& problem) {
    if (!takes_duels(ask)) return false;
    const auto duel = duel_result({problem, duel_width(problem, ask.tokens), true});
    return duel && !duel->route;
}

} // namespace ninferno::ops::detail::generic
