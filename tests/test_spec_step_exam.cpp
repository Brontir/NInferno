// The price of a decode step (spec/round_cost.h) against the stands (DECISIONS 193): the plain
// steps and rounds of
//   - the registry's tunes (one request; spec-tune's wall time of a round),
//   - the tunes of ten boards the constants were fitted on (tests/fixtures/round_cost/tunes.json;
//     what the files hold that these and the servers below ran: models.json),
//   - servers under a steady load of one to eight requests (tests/fixtures/round_cost/steady.json,
//     tools/bench/steady_rounds.py: every request beside every other all along, none reading its
//     prompt meanwhile),
// each priced as a start prices it, with the route analyzer's matrices (the same on every build,
// for a board of any architecture). What is asked of it:
//   - the time: how far a price is off inside a group (one source, board and model: what ranks the
//     configurations of a board) and as the group's own level (the analyzer's price of the matrices
//     is a few per cent off as a whole on a board and model), and the worst cell;
//   - the choice under load: of every depth a start considers at one count of requests, what the
//     one the price ranks first loses to the fastest that ran there, the tokens a round those of
//     the registry, or those a start derives for a depth the registry lacks (a line of their own);
//     where the first ran nowhere there it is counted, not judged;
//   - the choice of a start: what the registry gives it on a board (spec::pair_choice), against
//     what that board's tune took;
//   - a board the constants have not seen: the same time and choice of each board's cells at the
//     fit without them (the holdout record of the constants, core/fitted_holdouts.h);
//   - the open sets: cells whose price has a known fault, by the issue it is open under (a row's
//     "open" in steady.json). They are priced and printed every run and judged by none of the
//     above; once their source would hold its limits of time and choice with them the exam fails,
//     until they stand among its own cells (not in the boards' own build, which may hold them while
//     the plans of other builds do not: own_board);
//   - the constants themselves: a refit gains less than kRefitGain on these cells or its choices
//     lose more, and the small kernels beside the matrices take what profiles of a step show
//     (tests/fixtures/round_cost/beside.json, tools/bench/step_kernels.py).
//   --fit prints that fit, each board's error at the fit without it, and every cell's error; run it
//   on a new kernel's cells and carry the constants over. --cells prints the cells and what a law
//   may count of them, for another law.
// No GPU.
#include "core/ascii.h"
#include "core/fitted_holdouts.h"
#include "core/format_facts.h"
#include "core/machine_facts.h"
#include "ninferno/ops/head_copy_price.h"
#include "spec/analyzer_price.h"
#include "spec/engine_support.h"
#include "spec/offload_price.h"
#include "spec/pairs.h"
#include "spec/registry.h"
#include "spec/round_cost.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace sp = ninferno::spec;
namespace nops = ninferno::ops;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// What the exam allows, percent: what it finds and little more, so that a part of the law that
// stops working shows. A build of another architecture finds as much within a tenth, one choice
// aside: the dispatch knows the calls of the boards it is built for best (route_query).
constexpr double kRefitGain    = 0.1;                    // three times it of the level
constexpr double kMissRefitGain = 0.3;                    // of the misses' error in a step's price
constexpr double kHoldoutDrift = 0.5;                    // of the score its record states
// Of each board's cells. 11.5 is for the RTX 2080 Ti, priced 11.4 % too low: the price has its
// matrices 8 % too low at one request and 14 % at four (#2500), and a recurrent layer's control
// counted twice had hidden a part of it. With #2500 the limit goes back to 11.0 or lower.
constexpr double kBoardWithin = 5.7, kBoardLevel = 11.5;

struct Allowed {
    const char* source;
    double within, level, worst;  // of the time
    double mean_loss, worst_loss; // of the choice at one count of requests
};

// 4.6 of "steady exact" is one choice's, 4.5: Qwen3.8 27B UD-IQ3_XXS at four requests on the RTX
// 4070 Ti SUPER, three MTP drafts taken for five of DFlash2 (#2573, DECISIONS 452). The next
// loses 4.1.
// Its level, 6.8 %, is set by the cells of Qwen3.5 4B and 9B timed on 1.1.2027 with the drafters'
// matrices on the ring tile (DECISIONS 474): 6 to 22 % too dear on the RTX 5070 Ti, 2 % too cheap
// to 17 % too dear on the RTX 4070 Ti, and the RTX 3060's. Their rounds got up to 10 % shorter on
// the last day before that tile and up to 20 % with it, and the price of the kernels followed in
// part.
constexpr Allowed kAllowed[] = {
    {"tune", 2.7, 5.6, 23.0, 0.45, 3.3},
    {"registry", 2.9, 5.2, 24.0, 0.6, 4.6},
    {"steady exact", 3.3, 6.9, 25.0, 0.8, 4.6},
    {"steady", 4.1, 6.7, 27.0, 0.3, 4.8},
};
constexpr double kUntimed = 20; // of a source's choices, those that ran nowhere there
// Of the choices where a depth's tokens are derived. Three of the five are Qwen3.5-9B's on an RTX
// 2080 Ti, the worst at six requests, where one draft is taken for four (DECISIONS 246).
constexpr double kDerivedMeanLoss = 3.7, kDerivedWorstLoss = 7.2;
constexpr double kStartMeanLoss = 0.6, kStartWorstLoss = 4.9;    // of a start's choice
constexpr double kUnseenMeanLoss = 0.35, kUnseenWorstLoss = 4.8; // on a board left out of the fit
// Of kLaunches: how far the profiles' median may stand from it, and how near most of them lie.
constexpr double kLaunchesDrift = 0.05, kLaunchesNear = 0.25;
// Qwen4's mix on a Quadro GV100: rms over the cells, and one cell.
constexpr double kMixOff = 6, kMixWorst = 14;

// A file that was measured: what it holds, the rows of its drafters' heads, and the drafters.
struct Model {
    std::string repo, commit, quant, engine;
    double bits = 0;                             // a weight's
    std::map<std::string, std::string> drafters; // kind -> org/name@commit
    sp::ProposalRows rows;
    sp::RoundFacts facts;

    [[nodiscard]] std::string name() const { return repo.substr(repo.find('/') + 1) + " " + quant; }
};

struct Cell {
    std::string source, model, config; // the model "name QUANT", "plain" or a label
    std::uint32_t board  = 0;
    std::int32_t streams = 1;
    double ms            = 0;     // a step's: of plain decode, or a round
    bool every_mode      = false; // 16-bit activations or the exact kernels: not in the fit
    std::string open;             // the issue its price's fault is open under: printed, not judged
    sp::StepTerms terms;
    const Model* file = nullptr; // whose facts price it

    [[nodiscard]] double priced() const { return terms.seconds() * 1e3; }
};

std::string board_name(std::uint32_t board) {
    const auto* row  = ninferno::find_gpu_facts(board);
    std::string name = row != nullptr ? row->name : std::to_string(board);
    for (const std::string_view maker : {"GeForce ", "Quadro "}) {
        if (name.starts_with(maker)) { name.erase(0, maker.size()); }
    }
    return name;
}

// Whether this build multiplies on `board`. It ranks the kernels of its own architecture's boards by
// the stored races (relative_fit_status) and takes the older rules for any other, so a board's
// matrices have two prices: the one its server reads, and the one other builds' plans do.
bool own_board(std::uint32_t board) {
    const auto* row = ninferno::find_gpu_facts(board);
    return row != nullptr && row->major * 10 + row->minor == NINFERNO_BUILD_ARCH;
}

nlohmann::json fixture(const char* name) {
    std::ifstream in(std::string(NINFERNO_SOURCE_DIR) + "/tests/fixtures/round_cost/" + name);
    return nlohmann::json::parse(in);
}

// The files the fixtures' cells ran (models.json).
const std::vector<Model>& models() {
    static const std::vector<Model> read = [] {
        std::vector<Model> out;
        const auto held = fixture("models.json");
        for (const auto& row : held.at("rows")) {
            Model m;
            m.repo     = row.at("repo").get<std::string>();
            m.commit   = row.at("commit").get<std::string>();
            m.quant    = row.at("quant").get<std::string>();
            m.engine   = row.at("engine").get<std::string>();
            m.bits     = row.at("bits").get<double>();
            m.drafters = row.at("drafters").get<std::map<std::string, std::string>>();
            m.facts    = sp::parse_round_facts(row.at("facts"));
            m.rows.q4  = row.value("proposal_q4", false);
            for (const auto& [mode, n] : row.at("proposal_rows").items()) {
                m.rows.rows[mode] = n.get<std::uint64_t>();
            }
            out.push_back(std::move(m));
        }
        return out;
    }();
    return read;
}

// The file a row names by its repository and quantization, of its commit before another, that
// carries a drafter of `mode`, if one is asked for.
const Model* file_of(const nlohmann::json& row, std::string_view mode) {
    const auto repo = row.at("repo").get<std::string>(), quant = row.at("quant").get<std::string>(),
               commit  = row.value("commit", std::string());
    const Model* found = nullptr;
    for (const auto& m : models()) {
        if (ninferno::ascii_lower(m.repo) != ninferno::ascii_lower(repo) || m.quant != quant ||
            (!mode.empty() && !m.facts.drafters.contains(std::string(mode)))) {
            continue;
        }
        if (commit.starts_with(m.commit)) { return &m; }
        if (found == nullptr) { found = &m; }
    }
    return found;
}

// The files of the registry's records that name their board, in its order.
const std::deque<std::pair<Model, const sp::MeasuredPair*>>& records() {
    static const auto read = [] {
        std::deque<std::pair<Model, const sp::MeasuredPair*>> out;
        for (const auto& p : sp::Registry::builtin().pairs()) {
            if (!p.round_facts || p.lab_board == 0 || !sp::pair_current(p)) { continue; }
            const auto at = p.target_repo.find('@'), space = p.target_repo.rfind(' ');
            Model m;
            m.repo     = p.target_repo.substr(0, at);
            m.commit   = p.target_repo.substr(at + 1, space - at - 1);
            m.quant    = p.target_repo.substr(space + 1);
            m.engine   = p.engine;
            m.bits     = p.target_bits;
            m.drafters = p.drafters;
            m.rows     = p.tune.proposal_rows;
            m.facts    = *p.round_facts;
            out.emplace_back(std::move(m), &p);
        }
        return out;
    }();
    return read;
}

std::string mode_of(const std::string& label) { return label.substr(0, label.find(':')); }

std::uint32_t board_of(const nlohmann::json& row) {
    return std::uint32_t(std::stoul(row.at("board").get<std::string>(), nullptr, 16));
}

// The modes in which a row's server multiplied its whole output head: it had no memory for the
// bound, or its build none for plain steps ("whole_head": "plain" and drafters' modes).
sp::ModeSet whole_heads_of(const nlohmann::json& row) {
    sp::ModeSet out;
    for (const auto& name : row.value("whole_head", std::vector<std::string>{})) {
        out.add(name == "plain" ? sp::Mode::None : sp::SpecConfig::parse(name + ":1").mode);
    }
    return out;
}

std::optional<sp::StepTerms>
terms_of(const Model& file, std::uint32_t board, const std::string& label, std::int32_t streams,
         ninferno::ActivationMode activations = ninferno::kDefaultActivationMode,
         sp::ModeSet whole_heads              = {}) {
    auto card        = sp::card_rates_of_board(board);
    card.activations = activations;
    card.whole_heads = whole_heads;
    const sp::StepPrices prices(file.facts, card);
    if (label == "plain") { return prices.terms({}, {}, streams); }
    const auto config = sp::SpecConfig::parse(label);
    return prices.terms(config, config.proposal_head ? file.rows : sp::ProposalRows{}, streams);
}

// The activations a row of rounds ran with: "fast", the default, or "exact".
ninferno::ActivationMode activations_of(const std::string& name) {
    return name == "fast" ? ninferno::ActivationMode::Fast : ninferno::ActivationMode::Exact;
}

std::vector<Cell> cells() {
    std::vector<Cell> out;
    std::string oldest; // of the fixtures' rows: the day, then the build
    int unpriced   = 0;
    const auto add = [&](Cell cell, const std::optional<sp::StepTerms>& terms) {
        const std::int64_t rows =
            std::int64_t(cell.streams) *
            (cell.config == "plain" ? 1 : sp::SpecConfig::parse(cell.config).k + 1);
        if (!terms && rows > sp::kMostPricedRows) { return; } // no start chooses it
        if (!terms) {
            std::cerr << "no price: " << board_name(cell.board) << " " << cell.model << " "
                      << cell.config << " x" << cell.streams << '\n';
            ++unpriced;
            return;
        }
        cell.terms = *terms;
        out.push_back(std::move(cell));
    };
    for (const auto& [file, p] : records()) {
        std::map<std::string, std::pair<double, double>> steps; // label -> seconds, steps
        for (const auto& m : p->tune.measurements) {
            auto& s = steps[m.config.enabled() ? m.config.label() : "plain"];
            s.first += m.seconds;
            s.second += m.config.enabled() ? double(m.rounds) : double(m.tokens);
        }
        for (const auto& [label, s] : steps) {
            if (s.second <= 0) { continue; }
            add({.source = "registry",
                 .model  = file.name(),
                 .config = label,
                 .board  = p->lab_board,
                 .ms     = s.first / s.second * 1e3,
                 .file   = &file},
                terms_of(file, p->lab_board, label, 1));
        }
    }
    constexpr std::array<std::pair<const char*, const char*>, 2> kMeasured = {
        {{"tune", "tunes.json"}, {"steady", "steady.json"}}};
    for (const auto& [source, name] : kMeasured) {
        const auto measured = fixture(name);
        for (const auto& row : measured.at("rows")) {
            // Its age: a cell of an older engine is another round's time
            // (tools/audit/cells_due.py).
            for (const char* field : {"build", "date", "driver"}) {
                expect(!row.value(field, std::string()).empty(),
                       std::string(name) + " has a row of " + row.at("repo").get<std::string>() +
                           " without its " + field);
            }
            const std::string age =
                row.value("date", std::string()) + ", build " + row.value("build", std::string());
            if (oldest.empty() || age < oldest) { oldest = age; }
            const auto activations = row.value("activations", std::string("fast"));
            for (const auto& [label, by_streams] : row.at("ms").items()) {
                const Model* file = file_of(row, label == "plain" ? "" : mode_of(label));
                if (file == nullptr) {
                    expect(false, "models.json has not " + row.at("repo").get<std::string>());
                    continue;
                }
                for (const auto& [streams, ms] : by_streams.items()) {
                    add({.source  = source,
                         .model   = file->name() + (activations == "fast" ? "" : " " + activations),
                         .config  = label,
                         .board   = board_of(row),
                         .streams = std::int32_t(std::stoi(streams)),
                         .ms      = ms.get<double>(),
                         .every_mode = activations != "fast",
                         .open       = row.value("open", std::string()),
                         .file       = file},
                        terms_of(*file, board_of(row), label, std::stoi(streams),
                                 activations_of(activations), whole_heads_of(row)));
                }
            }
        }
    }
    if (!oldest.empty()) { std::printf("the oldest cells: %s\n", oldest.c_str()); }
    expect(unpriced == 0, std::to_string(unpriced) + " cells without a price");
    return out;
}

// The law's constants, in the order counts() gives what they multiply.
constexpr std::size_t kConstants                     = 3;
using Constants                                      = std::array<double, kConstants>;
constexpr std::array<const char*, kConstants> kNames = {"kRowWork", "kExpertRow", "kRecurrentRow"};
constexpr Constants kShipped = {sp::kRowWork, sp::kExpertRow, sp::kRecurrentRow};

Constants counts(const Cell& c) {
    const auto& t = c.terms;
    return {t.row_work, t.expert_row, t.recurrent_row};
}

// What no fit moves: the matrices, the states moved and the small kernels beside them, seconds.
double given(const Cell& c) {
    return c.terms.matrices + c.terms.states + sp::kLaunches * c.terms.launches;
}

double priced(const Cell& c, const Constants& with) {
    double s     = given(c);
    const auto n = counts(c);
    for (std::size_t i = 0; i < n.size(); ++i) { s += with[i] * n[i]; }
    return s * 1e3;
}

// The cells one choice is made among: a source's of one model on one board.
using Groups =
    std::map<std::tuple<std::string, std::uint32_t, std::string>, std::vector<const Cell*>>;

Groups groups_of(const std::vector<const Cell*>& cells) {
    Groups out;
    for (const auto* c : cells) { out[{c->source, c->board, c->model}].push_back(c); }
    return out;
}

// How far a price is off, percent: inside the groups (what ranks a board's configurations) and the
// groups' own level (what the analyzer's price of the matrices is off on that board and model).
struct Off {
    double within = 0, level = 0;
};

Off off(const std::vector<const Cell*>& cells, const std::function<double(const Cell&)>& ms) {
    double within = 0, level = 0;
    for (const auto& [key, group] : groups_of(cells)) {
        double sum = 0, squares = 0;
        for (const auto* c : group) {
            const double e = std::log(c->ms / ms(*c));
            sum += e;
            squares += e * e;
        }
        const double n = double(group.size());
        within += squares - sum * sum / n;
        level += sum * sum / n;
    }
    const double n = std::max(1.0, double(cells.size()));
    return {100 * std::sqrt(within / n), 100 * std::sqrt(level / n)};
}

// The constants that fit `cells` best, none below 0: relative least squares where each group has an
// error of its own (the analyzer's price of a board's matrices, off as a whole) kLevelOverCells
// times that of its cells. The constants then follow what tells the cells of a group apart, and are
// not bent to mend what no constant shared by all boards can.
constexpr double kLevelOverCells = 2.5;

Constants fit(const std::vector<const Cell*>& cells) {
    constexpr int n = int(kConstants);
    std::array<std::array<double, n>, n> a{};
    std::array<double, n> b{}, scale{};
    for (const auto* c : cells) {
        const auto x = counts(*c);
        for (int i = 0; i < n; ++i) { scale[i] = std::max(scale[i], x[i] / c->ms); }
    }
    const auto add = [&](const Constants& x, double y, double weight) {
        for (int i = 0; i < n; ++i) {
            b[i] += weight * x[i] * y;
            for (int j = 0; j < n; ++j) { a[i][j] += weight * x[i] * x[j]; }
        }
    };
    for (const auto& [key, group] : groups_of(cells)) {
        Constants mean{};
        double mean_y = 0;
        for (const auto* c : group) {
            Constants x = counts(*c);
            for (int i = 0; i < n; ++i) { x[i] = scale[i] > 0 ? x[i] / c->ms / scale[i] : 0; }
            const double y = (c->ms * 1e-3 - given(*c)) / c->ms;
            add(x, y, 1);
            for (int i = 0; i < n; ++i) { mean[i] += x[i] / double(group.size()); }
            mean_y += y / double(group.size());
        }
        const double n_cells = double(group.size());
        add(mean, mean_y, n_cells * (1 / (1 + kLevelOverCells * kLevelOverCells * n_cells) - 1));
    }
    // Every subset of the constants left at 0 is solved, the best one with none negative taken.
    Constants best{};
    double least = 0; // the sum of squares below that of none
    for (unsigned kept = 1; kept < 1u << n; ++kept) {
        std::vector<int> at;
        for (int i = 0; i < n; ++i) {
            if ((kept >> i & 1) != 0 && scale[i] > 0) { at.push_back(i); }
        }
        const std::size_t m = at.size();
        std::vector<std::vector<double>> w(m, std::vector<double>(m + 1));
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < m; ++j) { w[i][j] = a[at[i]][at[j]]; }
            w[i][m] = b[at[i]];
        }
        bool solved = m > 0;
        for (std::size_t i = 0; i < m && solved; ++i) {
            std::size_t pivot = i;
            for (std::size_t r = i + 1; r < m; ++r) {
                if (std::abs(w[r][i]) > std::abs(w[pivot][i])) { pivot = r; }
            }
            std::swap(w[i], w[pivot]);
            solved = std::abs(w[i][i]) > 1e-12;
            for (std::size_t r = 0; r < m && solved; ++r) {
                if (r == i) { continue; }
                const double f = w[r][i] / w[i][i];
                for (std::size_t j = i; j <= m; ++j) { w[r][j] -= f * w[i][j]; }
            }
        }
        if (!solved) { continue; }
        Constants x{};
        double gain   = 0;
        bool positive = true;
        for (std::size_t i = 0; i < m; ++i) {
            const double v = w[i][m] / w[i][i];
            positive       = positive && v >= 0;
            gain += v * b[at[i]];
            x[at[i]] = v / scale[at[i]];
        }
        if (positive && gain > least) {
            least = gain;
            best  = x;
        }
    }
    return best;
}

std::string without_head(std::string label) {
    if (const auto at = label.find("+head"); at != std::string::npos) { label.resize(at); }
    return label;
}

// The registry's record of a model (sp::repo_model); nullptr: none.
const sp::MeasuredPair* record_of(const std::string& model) {
    for (const auto& [file, p] : records()) {
        if (sp::repo_model(file.repo) == model) { return p; }
    }
    return nullptr;
}

// The configuration's label without the drafter's own head, which only some records name.
std::string label_of(const sp::SpecConfig& config) {
    return config.enabled() ? without_head(config.label()) : "plain";
}

// A registry record at a board's times (`ms` a step by label_of, at one request): the tokens a
// round it measured, and those a start derives for a depth it lacks (sp::priced_gain), at those
// times. A configuration without a time takes any: what a start derives from it is priced over it
// and does not depend on it.
sp::Profile at_times(const sp::MeasuredPair& record, const std::map<std::string, double>& ms) {
    sp::Profile out    = record.tune;
    const auto time_of = [&](const sp::SpecConfig& config) {
        const auto at = ms.find(label_of(config));
        return at == ms.end() ? 1.0 : at->second;
    };
    out.round_price_one.clear();
    for (auto& m : out.measurements) {
        m.seconds = time_of(m.config) * 1e-3 * double(m.config.enabled() ? m.rounds : m.tokens);
        for (sp::SpecConfig at = m.config; at.k > 0; --at.k) {
            out.round_price_one[at.label()] = time_of(at);
        }
    }
    return out;
}

struct Loss {
    double loss = 0;
    std::string what;
    std::string choice{}; // whose: source, board, model and count of requests (ranking)
};

// What the law's choices lose at the counts of requests that were timed.
struct Ranking {
    std::vector<Loss> of_measured;    // between depths whose tokens the record measured
    std::vector<Loss> of_derived;     // the taken one's or the fastest's are derived (priced_gain)
    std::vector<std::string> untimed; // the taken one ran nowhere there: nothing to judge it by
};

// Of every depth a start considers with the drafters that ran at a count of requests (plain
// decode, and each depth to the deepest the record measured), the one priced fastest against the
// fastest that ran, over the mix of the corpus's sections at the registry's tokens a round.
Ranking ranking(const std::vector<const Cell*>& cells,
                const std::function<double(const Cell&)>& ms) {
    std::map<std::tuple<std::string, std::uint32_t, std::string, std::int32_t>,
             std::vector<const Cell*>>
        at;
    for (const auto* c : cells) { at[{c->source, c->board, c->model, c->streams}].push_back(c); }
    Ranking out;
    for (const auto& [key, group] : at) {
        const auto& [source, board, model, streams] = key;
        const auto* record = record_of(sp::repo_model(group.front()->file->repo));
        if (record == nullptr) { continue; }
        std::map<std::string, double> taken, priced;
        std::map<std::string, const Cell*> ran; // a cell of each drafter's, by mode
        for (const auto* c : group) {
            taken[without_head(c->config)]  = c->ms;
            priced[without_head(c->config)] = ms(*c);
            if (c->config != "plain") { ran[mode_of(c->config)] = c; }
        }
        std::vector<sp::SpecConfig> depths; // those with a price
        std::set<std::string> measured;     // by the record
        for (const auto& m : record->tune.measurements) {
            if (!m.config.enabled()) { continue; }
            const auto one = ran.find(sp::mode_name(m.config.mode));
            if (one == ran.end()) { continue; }
            measured.insert(label_of(m.config));
            for (sp::SpecConfig depth = m.config; depth.k > 0; --depth.k) {
                const auto label = label_of(depth);
                if (std::any_of(depths.begin(), depths.end(),
                                [&](const auto& d) { return label_of(d) == label; })) {
                    continue;
                }
                if (!priced.contains(label)) {
                    Cell cell       = *one->second;
                    auto config     = sp::SpecConfig::parse(cell.config);
                    config.k        = depth.k;
                    cell.config     = config.label();
                    const auto cost = terms_of(*cell.file, board, cell.config, streams,
                                               cell.every_mode ? ninferno::ActivationMode::Exact
                                                               : ninferno::ActivationMode::Fast);
                    if (!cost) { continue; } // wider than any round a start prices
                    cell.terms    = *cost;
                    priced[label] = ms(cell);
                }
                depths.push_back(depth);
            }
        }
        // Plain decode where it was not timed: any time, the same for both, and no choice.
        const bool plain = taken.contains("plain");
        taken.try_emplace("plain", 1.0);
        priced.try_emplace("plain", 1.0);
        const auto by_time = at_times(*record, taken), by_price = at_times(*record, priced);
        std::string chosen = plain ? "plain" : "", fastest = chosen;
        double chosen_rate = plain ? 1 : 0, fastest_rate = chosen_rate,
               rate_of_chosen = chosen_rate;
        int ranked            = plain ? 1 : 0;
        for (const auto& depth : depths) {
            const auto label = label_of(depth);
            const auto told  = sp::priced_gain(by_price, depth, std::nullopt);
            const auto rate  = taken.contains(label) ? sp::priced_gain(by_time, depth, std::nullopt)
                                                     : std::nullopt;
            if (told && *told > chosen_rate) {
                chosen_rate    = *told;
                chosen         = label;
                rate_of_chosen = rate.value_or(0);
            }
            if (!rate) { continue; }
            ++ranked;
            if (*rate > fastest_rate) {
                fastest_rate = *rate;
                fastest      = label;
            }
        }
        const std::string what = board_name(board) + ", " + model + " x" + std::to_string(streams) +
                                 ": " + chosen + " for " + fastest;
        if (rate_of_chosen <= 0) {
            out.untimed.push_back(what);
            continue;
        }
        if (ranked < 2) { continue; }
        const auto is_measured = [&](const std::string& label) {
            return label == "plain" || measured.contains(label);
        };
        (is_measured(chosen) && is_measured(fastest) ? out.of_measured : out.of_derived)
            .push_back(
                {100 * (1 - rate_of_chosen / fastest_rate), what,
                 source + " " + board_name(board) + " " + model + " x" + std::to_string(streams)});
    }
    return out;
}

// What choices lose on the mean by two prices, over those that both let judge, percent.
std::pair<double, double> mean_losses(const Ranking& one, const Ranking& other) {
    std::map<std::string, double> of_one;
    for (const auto* losses : {&one.of_measured, &one.of_derived}) {
        for (const auto& l : *losses) { of_one[l.choice] = l.loss; }
    }
    double first = 0, second = 0;
    int both = 0;
    for (const auto* losses : {&other.of_measured, &other.of_derived}) {
        for (const auto& l : *losses) {
            const auto at = of_one.find(l.choice);
            if (at == of_one.end()) { continue; }
            first += at->second;
            second += l.loss;
            ++both;
        }
    }
    const double n = std::max(both, 1);
    return {first / n, second / n};
}

sp::GpuKey key_of(std::uint32_t board) {
    const auto* row = ninferno::find_gpu_facts(board);
    sp::GpuKey g;
    const int cc         = row->major * 10 + row->minor;
    g.chain              = {row->chip + ":" + std::to_string(row->sms) + "sm", row->chip,
                            "sm" + std::to_string(cc), "*"};
    g.own_keys           = 3;
    g.memory_bytes       = static_cast<std::uint64_t>(row->vram_gib * double(1ull << 30));
    g.sms                = row->sms;
    g.compute_capability = cc;
    g.sm_clock_khz       = row->boost_mhz * 1000;
    g.dram_gbps          = row->bus_bits / 8.0 * row->gbps;
    g.l2_bytes           = row->l2_mib * double(1 << 20);
    g.mma_slow           = row->mma_slow;
    g.nvfp4              = cc >= 120;
    return g;
}

// What a start runs at one request on a board that tuned the model (tunes.json), against the
// fastest there at the registry's tokens a round. The tunes ran the chains alone; a round that
// chooses its columns (EngineSupport::draft_columns) takes and yields what those add to it by the
// law (columns_served).
struct Starts {
    std::vector<Loss> judged;
    // Of the starts whose chains stop themselves, the same question asked of the depth as of any
    // other drafter's: printed, not judged (DECISIONS 354).
    std::vector<Loss> depth_of_stopped;
};

Starts starts() {
    Starts out;
    const auto measured = fixture("tunes.json");
    for (const auto& row : measured.at("rows")) {
        const Model* file  = file_of(row, "");
        const auto* record = file != nullptr ? record_of(sp::repo_model(file->repo)) : nullptr;
        if (record == nullptr) { continue; }
        std::map<std::string, double> ms;
        std::set<std::string> modes; // of the drafters that ran there: another may not fit the card
        for (const auto& [label, by_streams] : row.at("ms").items()) {
            ms[without_head(label)] = by_streams.at("1").get<double>();
            if (label != "plain") { modes.insert(mode_of(label)); }
        }
        std::vector<std::string> kinds;
        for (const auto& d : record->tune.drafters) {
            const auto mode = sp::drafter_kind_mode(d.kind);
            if (mode && modes.contains(std::string(sp::mode_name(*mode)))) {
                kinds.push_back(d.kind);
            }
        }
        const auto board = board_of(row);
        auto gpu         = key_of(board);
        gpu.whole_heads  = whole_heads_of(row);
        sp::SelectOptions options;
        options.facts         = std::make_shared<sp::RoundFacts>(file->facts);
        options.proposal_rows = file->rows;
        options.served        = sp::engine_family_support(file->engine);
        const auto choice =
            sp::pair_choice(sp::Registry::builtin().pairs(), "", file->engine, kinds, file->bits,
                            options, {}, file->repo + "@" + file->commit, &gpu);
        const auto tune = at_times(*record, ms);
        const auto of_depth = [&](const sp::SpecConfig& config) { // 0: it did not run there
            if (!config.enabled()) { return 1.0; }
            if (!ms.contains(label_of(config))) { return 0.0; }
            const sp::ColumnsServed columns =
                choice ? sp::columns_served(choice->profile, config, 1) : sp::ColumnsServed{};
            return sp::priced_gain(tune, config, std::nullopt).value_or(0) * columns.yield /
                   columns.over;
        };
        // One request's chains that stop themselves run the same rounds at every depth a start may
        // choose (DECISIONS 354): each depth's time there says the same gain again, and what is
        // judged is the drafter, by their mean. What the depth alone would lose is printed beside.
        const bool stops =
            choice && choice->profile.stops_chains && !choice->profile.chains.empty();
        const auto gain = [&](const sp::SpecConfig& config) {
            if (!stops || config.mode != sp::Mode::Mtp) { return of_depth(config); }
            std::map<std::string, double> depths;
            for (const auto& m : tune.measurements) {
                if (m.config.mode != sp::Mode::Mtp) { continue; }
                if (const double g = of_depth(m.config); g > 0) { depths[label_of(m.config)] = g; }
            }
            double sum = 0;
            for (const auto& [label, g] : depths) { sum += g; }
            return depths.empty() ? 0.0 : sum / double(depths.size());
        };
        const auto runs  = choice ? choice->profile.overall.config : sp::SpecConfig{};
        const auto label = runs.enabled() ? runs.label() : std::string("plain");
        const auto loss  = [&](const auto& gain_of) -> std::optional<Loss> {
            double most         = 1;
            std::string fastest = "plain";
            for (const auto& m : tune.measurements) {
                if (!m.config.enabled()) { continue; }
                if (const double g = gain_of(m.config); g > most) {
                    most    = g;
                    fastest = m.config.label();
                }
            }
            const double at        = gain_of(runs);
            const std::string what = board_name(board) + ", " + file->name() + ": " + label +
                                     " for " + fastest + " (" +
                                     (choice ? choice->source : "no record") + ")";
            if (at <= 0) {
                std::printf("  not measured there: %s\n", what.c_str());
                return std::nullopt;
            }
            return Loss{100 * (1 - at / most), what};
        };
        if (const auto l = loss(gain)) { out.judged.push_back(*l); }
        if (!stops) { continue; }
        if (const auto l = loss(of_depth)) { out.depth_of_stopped.push_back(*l); }
    }
    return out;
}

// The depths of the chains that stop themselves: every loss, against no limit.
void print_depths(std::vector<Loss> losses) {
    if (losses.empty()) { return; }
    std::sort(losses.begin(), losses.end(),
              [](const Loss& a, const Loss& b) { return a.loss > b.loss; });
    double sum = 0;
    for (const auto& l : losses) { sum += l.loss; }
    std::printf("  of these, %zu run chains that stop themselves; by their depth's own time they "
                "lose %.2f %% on the mean, %.1f %% at worst (not judged)\n",
                losses.size(), sum / double(losses.size()), losses.front().loss);
    for (const auto& l : losses) {
        if (l.loss >= 0.05) { std::printf("    %5.1f %%  %s\n", l.loss, l.what.c_str()); }
    }
}

// Whether choices lose no more than allowed, on the mean and at worst.
bool lose_little(const std::vector<Loss>& losses, double mean, double worst) {
    double sum = 0, most = 0;
    for (const auto& l : losses) {
        sum += l.loss;
        most = std::max(most, l.loss);
    }
    return sum <= mean * double(losses.size()) && most <= worst;
}

double report(const char* what, std::vector<Loss> losses, double mean, double worst, bool all) {
    if (losses.empty()) { return 0; }
    std::sort(losses.begin(), losses.end(),
              [](const Loss& a, const Loss& b) { return a.loss > b.loss; });
    double sum = 0;
    for (const auto& l : losses) { sum += l.loss; }
    sum /= double(losses.size());
    std::printf("%s: %zu choices lose %.2f %% on the mean, %.1f %% at worst\n", what, losses.size(),
                sum, losses.front().loss);
    for (const auto& l : losses) {
        if (l.loss >= (all ? 0.05 : 2.5)) {
            std::printf("  %5.1f %%  %s\n", l.loss, l.what.c_str());
        }
    }
    expect(lose_little(losses, mean, worst),
           std::string(what) + ": a choice loses too much (" + losses.front().what + ")");
    return sum;
}

// Each board's constants at the fit of the other boards' cells.
std::map<std::uint32_t, Constants> held_out(const std::vector<const Cell*>& cells) {
    std::map<std::uint32_t, Constants> out;
    for (const auto* c : cells) { out.try_emplace(c->board); }
    for (auto& [board, without] : out) {
        std::vector<const Cell*> others;
        std::copy_if(cells.begin(), cells.end(), std::back_inserter(others),
                     [&](const Cell* c) { return c->board != board; });
        without = fit(others);
    }
    return out;
}

void print_fit(const std::vector<Cell>& all, const std::vector<const Cell*>& fitted,
               const Constants& best, const std::map<std::uint32_t, Constants>& without) {
    for (std::size_t i = 0; i < kConstants; ++i) {
        std::printf("  %-16s shipped %.4g, fit %.4g\n", kNames[i], kShipped[i], best[i]);
    }
    std::map<std::uint32_t, std::vector<const Cell*>> boards;
    for (const auto* c : fitted) { boards[c->board].push_back(c); }
    for (const auto& [board, here] : boards) {
        const Off at  = off(here, [&](const Cell& c) { return priced(c, best); });
        const Off out = off(here, [&](const Cell& c) { return priced(c, without.at(c.board)); });
        std::printf(
            "  %-22s %3zu cells: %.2f %% within, %.2f %% level at the fit; %.2f and %.2f at the "
            "fit without it\n",
            board_name(board).c_str(), here.size(), at.within, at.level, out.within, out.level);
    }
    for (const auto& c : all) {
        std::printf("  cell %-6s %-18s %-44s %-14s x%d  %8.3f ms  %8.3f priced  %+6.1f %%\n",
                    c.source.c_str(), board_name(c.board).c_str(), c.model.c_str(),
                    c.config.c_str(), c.streams, c.ms, c.priced(), 100 * (c.priced() / c.ms - 1));
    }
}

// Every cell with what a law may count of it, a JSON line each: the matrices' price, the passes'
// weights and rows, the target's matrices and recurrent columns, the card's rates.
void print_cells(const std::vector<Cell>& all) {
    for (const auto& c : all) {
        const auto& facts = c.file->facts;
        const auto card   = sp::card_rates_of_board(c.board);
        const auto config =
            c.config == "plain" ? sp::SpecConfig{} : sp::SpecConfig::parse(c.config);
        const auto launches = [](const sp::PassFacts& pass) {
            int n = 0;
            for (const auto& g : pass.linears) { n += g.expert ? 0 : g.count; }
            return n;
        };
        nlohmann::json line{{"source", c.source},
                            {"card", board_name(c.board)},
                            {"model", c.model},
                            {"config", c.config},
                            {"C", c.streams},
                            {"rows", c.streams * (config.enabled() ? config.k + 1 : 1)},
                            {"ms", c.ms},
                            {"exact", c.every_mode},
                            {"open", c.open},
                            {"sms", card.sms},
                            {"ghz", card.clock_hz * 1e-9},
                            {"gbps", card.dram_bytes_per_s * 1e-9},
                            {"matrices_ms", c.terms.matrices * 1e3},
                            {"experts_ms", c.terms.experts * 1e3},
                            {"launches_ms", c.terms.launches * 1e3},
                            {"states_ms", c.terms.states * 1e3},
                            {"row_work", c.terms.row_work},
                            {"expert_row", c.terms.expert_row},
                            {"weights", facts.target.params},
                            {"experts", facts.target.experts},
                            {"columns", facts.target.recurrent},
                            {"launches", launches(facts.target)}};
        if (config.enabled()) {
            const auto& d            = facts.drafters.at(sp::mode_name(config.mode));
            line["k"]                = config.k;
            line["passes"]           = d.per_draft ? config.k : 1;
            line["drafter_rows"]     = d.rows;
            line["drafter_launches"] = launches(d.pass);
        }
        std::cout << line.dump() << '\n';
    }
}

// The distinct experts of a call as routed (tests/fixtures/round_cost/expert_spread.json), against
// spec/moe_spread.h: {popularity, row power}, fitted with every model in, and each with its own
// out.
using Spread                    = std::array<double, 2>;
constexpr Spread kShippedSpread = {sp::kMoePopularity, sp::kMoeRowPower};

struct SpreadCell {
    std::string model;
    double pick          = 0,
           read          = 0; // experts a token routes to, and a call's distinct ones, of a layer's
    std::int32_t streams = 1, rows = 1;

    [[nodiscard]] double off(const Spread& with) const {
        return std::log(read / (pick * sp::moe_call_spread(pick, rows, streams, with[0], with[1])));
    }
};

double rms(const std::vector<SpreadCell>& cells, const Spread& with) {
    double sum = 0;
    for (const auto& c : cells) { sum += c.off(with) * c.off(with); }
    return cells.empty() ? 0 : 100 * std::sqrt(sum / double(cells.size()));
}

// Gauss-Newton on the logarithms of the two.
Spread fit_spread(const std::vector<SpreadCell>& cells) {
    constexpr double step = 1e-4;
    Spread at             = kShippedSpread;
    for (int round = 0; round < 30; ++round) {
        double aa = 0, ab = 0, bb = 0, ay = 0, by = 0;
        for (const auto& c : cells) {
            const double y  = c.off(at);
            const double da = (y - c.off({at[0] * (1 + step), at[1]})) / step;
            const double db = (y - c.off({at[0], at[1] * (1 + step)})) / step;
            aa += da * da, ab += da * db, bb += db * db, ay += da * y, by += db * y;
        }
        const double det = aa * bb - ab * ab;
        if (!(det > 0)) { break; }
        at[0] *= std::exp(std::clamp((bb * ay - ab * by) / det, -0.5, 0.5));
        at[1] *= std::exp(std::clamp((aa * by - ab * ay) / det, -0.5, 0.5));
    }
    return at;
}

void exam_spread(bool full) {
    std::vector<SpreadCell> cells;
    std::set<std::string> models;
    const auto routed = fixture("expert_spread.json");
    for (const auto& row : routed.at("rows")) {
        const double experts = row.at("experts").get<double>();
        cells.push_back({.model   = row.at("model").get<std::string>(),
                         .pick    = row.at("used").get<double>() / experts,
                         .read    = row.at("distinct").get<double>() / experts,
                         .streams = row.at("streams").get<std::int32_t>(),
                         .rows    = row.at("rows").get<std::int32_t>()});
        models.insert(cells.back().model);
    }
    const Spread best    = fit_spread(cells);
    const double shipped = rms(cells, kShippedSpread), refit = rms(cells, best);
    double unseen = 0;
    for (const auto& model : models) {
        std::vector<SpreadCell> own, others;
        for (const auto& c : cells) { (c.model == model ? own : others).push_back(c); }
        const double out = rms(own, fit_spread(others));
        unseen += out * out * double(own.size());
        if (full) {
            std::printf("  %-44s %2zu calls: %.1f %% off, %.1f %% at the other models' fit\n",
                        model.c_str(), own.size(), rms(own, kShippedSpread), out);
        }
    }
    unseen = std::sqrt(unseen / double(cells.size()));
    std::printf(
        "the experts a call reads, %zu calls of %zu models: %.1f %% off, %.1f %% at a refit "
        "(kMoePopularity %.3f, kMoeRowPower %.3f), %.1f %% for a model left out of it\n",
        cells.size(), models.size(), shipped, refit, best[0], best[1], unseen);
    expect(shipped - refit < kRefitGain,
           "the constants of spec/moe_spread.h are not these calls' fit (--fit prints it)");
    const double recorded = std::atof(std::string(ninferno::fitted::h_moe_spread.error).c_str());
    expect(std::abs(unseen - recorded) < kHoldoutDrift,
           "the holdout record of the experts a call reads states another error (h_moe_spread, "
           "core/fitted_holdouts.h)");
}

// The kernel of an output head's copy (tests/fixtures/round_cost/head_copy.json), against
// ninferno/ops/head_copy_price.h: a law for each of its token tiles.
struct CopyCell {
    std::uint32_t board = 0;
    double n = 0, k = 0, us = 0;
    std::int32_t columns = 0;

    // The price over the measurement, less one.
    [[nodiscard]] double off(const nops::HeadCopyLaw& law, const sp::CardRates& card) const {
        return 1e6 *
                   nops::head_copy_seconds(law, n, k, columns, card.sms, card.clock_hz,
                                           card.dram_bytes_per_s) /
                   us -
               1;
    }
};

double rms(const std::vector<CopyCell>& cells, const nops::HeadCopyLaw& law) {
    static std::map<std::uint32_t, sp::CardRates> cards;
    double sum = 0;
    for (const auto& c : cells) {
        const auto [card, fresh] = cards.try_emplace(c.board);
        if (fresh) { card->second = sp::card_rates_of_board(c.board); }
        const double off = c.off(law, card->second);
        sum += off * off;
    }
    return cells.empty() ? 0 : 100 * std::sqrt(sum / double(cells.size()));
}

// Downhill from `law`, a constant at a time, by steps that halve where none helps. A constant of
// nought stays one: the law's form is not refitted.
nops::HeadCopyLaw fit_copies(const std::vector<CopyCell>& cells, nops::HeadCopyLaw law) {
    constexpr double kLeastGain = 1e-4; // of a percent
    double least                = rms(cells, law);
    for (double step = 0.1; step > 1e-4;) {
        bool better = false;
        for (double nops::HeadCopyLaw::* of :
             {&nops::HeadCopyLaw::store, &nops::HeadCopyLaw::power, &nops::HeadCopyLaw::base,
              &nops::HeadCopyLaw::column, &nops::HeadCopyLaw::crowd}) {
            for (const double by : {1 + step, 1 / (1 + step)}) {
                nops::HeadCopyLaw trial = law;
                trial.*of *= by;
                if (const double off = rms(cells, trial); off < least - kLeastGain) {
                    least  = off;
                    law    = trial;
                    better = true;
                }
            }
        }
        if (!better) { step /= 2; }
    }
    return law;
}

void exam_head_copy(bool full) {
    const auto measured = fixture("head_copy.json");
    std::map<int, std::vector<CopyCell>> by_tiles;
    for (const auto& row : measured.at("rows")) {
        for (const auto& at : row.at("us")) {
            const auto columns = at.at(0).get<std::int32_t>();
            by_tiles[nops::head_copy_tile(columns, 0, 0, 0).token_tiles].push_back(
                {.board = static_cast<std::uint32_t>(
                     std::stoul(row.at("board").get<std::string>(), nullptr, 16)),
                 .n       = row.at("n").get<double>(),
                 .k       = row.at("k").get<double>(),
                 .us      = at.at(1).get<double>(),
                 .columns = columns});
        }
    }
    double unseen     = 0;
    std::size_t count = 0;
    std::string said;
    for (const auto& [tiles, cells] : by_tiles) {
        const nops::HeadCopyLaw& law = nops::head_copy_law(cells.front().columns);
        const double shipped = rms(cells, law), refit = rms(cells, fit_copies(cells, law));
        std::set<std::uint32_t> boards;
        for (const auto& c : cells) { boards.insert(c.board); }
        double out = 0;
        for (const auto board : boards) {
            std::vector<CopyCell> own, others;
            for (const auto& c : cells) { (c.board == board ? own : others).push_back(c); }
            const double off = rms(own, fit_copies(others, law));
            out += off * off * double(own.size());
            if (full) {
                std::printf("  %-44s %2zu copies by %d tiles: %.1f %% off, %.1f %% at the other "
                            "boards' fit\n",
                            board_name(board).c_str(), own.size(), tiles, rms(own, law), off);
            }
        }
        unseen += out;
        count += cells.size();
        char text[120];
        std::snprintf(text, sizeof text, "; to %d columns %.1f %%, %.1f %%, %.1f %%", 8 * tiles,
                      shipped, refit, std::sqrt(out / double(cells.size())));
        said += text;
        expect(shipped - refit < kRefitGain,
               "the constants of ninferno/ops/head_copy_price.h are not these copies' fit, " +
                   std::to_string(tiles) + " tiles");
    }
    unseen = std::sqrt(unseen / double(count));
    std::printf("an output head's copy, %zu calls, off, at a refit and for a board left out of "
                "it: %.1f %% for the last%s\n",
                count, unseen, said.c_str());
    const double recorded = std::atof(std::string(ninferno::fitted::h_head_copy.error).c_str());
    expect(std::abs(unseen - recorded) < kHoldoutDrift,
           "the holdout record of a head's copy states another error (h_head_copy, "
           "core/fitted_holdouts.h)");
}

// The share of a call's experts the offload's cache misses
// (tests/fixtures/round_cost/expert_misses.json), against spec/offload_price.h: what the cache
// lacks to a power, a factor, a power, the growth with the requests and the factor of a drafter's
// own block for each model type; how much oftener the experts that further rows add are missed, and
// its growth with the requests, in common. Judged by what a wrong
// share does to the price of a step: its error times the copies' part of the step's time, which is
// half of it where kEvenMiss of the experts are missed (Qwen3.6 35B NVFP4 on PCIe 4 x16; a little
// less on PCIe 3).
constexpr double kEvenMiss = 0.15;

struct MissCell {
    std::string type, start; // the model type; the server's start the cell is of
    double held = 0, missed = 0, added = 0;
    std::int32_t streams = 1;
    bool drafter         = false; // calls of the drafter's own block

    [[nodiscard]] double weight() const { return missed / (missed + kEvenMiss); }
};

struct MissLaw {
    double added = sp::kOffloadMissAdded, added_growth = sp::kOffloadMissAddedGrowth;
    std::map<std::string, sp::OffloadMisses> models;

    [[nodiscard]] double off(const MissCell& c) const {
        const auto& own    = models.at(c.type);
        const double lacks = -std::log(c.held);
        const double x =
            std::pow(double(c.streams), own.growth) * (c.drafter ? own.drafter : 1.0) * own.share *
            std::pow(lacks, own.power) *
            ((1 - c.added) + c.added * added * std::pow(double(c.streams), added_growth));
        return c.weight() * std::log(c.missed / -std::expm1(-x));
    }
};

double rms(const std::vector<MissCell>& cells, const MissLaw& law) {
    double sum = 0;
    for (const auto& c : cells) { sum += law.off(c) * law.off(c); }
    return cells.empty() ? 0 : 100 * std::sqrt(sum / double(cells.size()));
}

// Gauss-Newton from `law`, every model type of the same weight. Cells of one cache size do not tell
// a model's power from its share (gpt-oss with one of its two left out): a faint pull to the common
// power settles it there, and moves no fit of two sizes by what is printed.
MissLaw fit_misses(const std::vector<MissCell>& cells, MissLaw law) {
    constexpr double step = 1e-4, pull = 1e-4;
    std::map<std::string, std::size_t> count;
    std::set<std::string> blocks;
    for (const auto& c : cells) {
        ++count[c.type];
        if (c.drafter) { blocks.insert(c.type); }
    }
    for (int round = 0; round < 12; ++round) {
        std::vector<double*> at{&law.added, &law.added_growth};
        for (auto& [type, own] : law.models) {
            if (count.contains(type)) {
                at.push_back(&own.share);
                at.push_back(&own.power);
                at.push_back(&own.growth);
            }
            if (blocks.contains(type)) { at.push_back(&own.drafter); }
        }
        const std::size_t n = at.size();
        std::vector<std::vector<double>> m(n, std::vector<double>(n + 1, 0));
        std::vector<double> y;
        for (const auto& c : cells) { y.push_back(law.off(c)); }
        std::vector<std::vector<double>> slope(n);
        for (std::size_t a = 0; a < n; ++a) {
            const double was = *at[a];
            *at[a]           = was + step;
            for (std::size_t i = 0; i < cells.size(); ++i) {
                slope[a].push_back((y[i] - law.off(cells[i])) / step);
            }
            *at[a] = was;
        }
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const double weight = 1 / double(count[cells[i].type]);
            for (std::size_t a = 0; a < n; ++a) {
                for (std::size_t b = 0; b < n; ++b) {
                    m[a][b] += weight * slope[a][i] * slope[b][i];
                }
                m[a][n] += weight * slope[a][i] * y[i];
            }
        }
        for (std::size_t a = 0; a < n; ++a) {
            for (const auto& [type, own] : law.models) {
                if (at[a] == &own.power) {
                    m[a][a] += pull;
                    m[a][n] += pull * (sp::kOffloadMisses.power - own.power);
                }
            }
        }
        for (std::size_t a = 0; a < n; ++a) { // elimination: the matrix is positive definite
            if (!(m[a][a] > 0)) { return law; }
            for (std::size_t b = 0; b < n; ++b) {
                if (b == a) { continue; }
                const double by = m[b][a] / m[a][a];
                for (std::size_t c = a; c <= n; ++c) { m[b][c] -= by * m[a][c]; }
            }
        }
        for (std::size_t a = 0; a < n; ++a) { *at[a] += std::clamp(m[a][n] / m[a][a], -0.3, 0.3); }
    }
    return law;
}

void exam_misses(bool full) {
    std::vector<MissCell> cells;
    std::set<std::string> starts;
    MissLaw shipped_law;
    const auto counted = fixture("expert_misses.json");
    for (const auto& row : counted.at("rows")) {
        MissCell c{.type    = row.at("type").get<std::string>(),
                   .start   = {},
                   .held    = row.at("held").get<double>(),
                   .missed  = row.at("missed").get<double>(),
                   .streams = row.at("streams").get<std::int32_t>(),
                   .drafter = row.at("part").get<std::string>() == "drafter"};
        const auto rows   = row.at("rows").get<std::int32_t>();
        const double pick = row.at("used").get<double>() / row.at("experts").get<double>();
        c.added           = 1 - sp::moe_call_spread(pick, 1, c.streams) /
                          sp::moe_call_spread(pick, rows, c.streams);
        c.start = row.at("model").get<std::string>() + " " + std::to_string(c.held) + " " +
                  row.at("depth").dump();
        starts.insert(c.start);
        shipped_law.models[c.type] = sp::offload_misses(c.type);
        cells.push_back(std::move(c));
    }
    const MissLaw best   = fit_misses(cells, shipped_law);
    const double shipped = rms(cells, shipped_law), refit = rms(cells, best);
    double unseen = 0;
    for (const auto& start : starts) {
        std::vector<MissCell> own, others;
        for (const auto& c : cells) { (c.start == start ? own : others).push_back(c); }
        const double out = rms(own, fit_misses(others, best));
        unseen += out * out * double(own.size());
    }
    unseen = std::sqrt(unseen / double(cells.size()));
    std::printf(
        "the experts a call misses, %zu cells of %zu starts: a step's price %.1f %% off, %.1f %% "
        "at a refit (kOffloadMissAdded %.3f, kOffloadMissAddedGrowth %.3f), %.1f %% for a start "
        "left out of it\n",
        cells.size(), starts.size(), shipped, refit, best.added, best.added_growth, unseen);
    for (const auto& [type, own] : best.models) {
        double sum = 0;
        int n      = 0;
        for (const auto& c : cells) {
            if (c.type == type) {
                sum += shipped_law.off(c);
                ++n;
            }
        }
        if (full) {
            const auto& ours = shipped_law.models.at(type);
            std::printf("  %-20s {%.3f, %.2f, %.2f, %.2f} at a refit, {%.3f, %.2f, %.2f, %.2f} "
                        "shipped, %d cells %+.0f %% on the mean\n",
                        type.c_str(), own.share, own.power, own.growth, own.drafter, ours.share,
                        ours.power, ours.growth, ours.drafter, n, 100 * sum / n);
        }
        expect(std::abs(sum / n) < 0.05, "the misses of " + type + " are not what the price takes");
    }
    expect(shipped - refit < kMissRefitGain,
           "the constants of spec/offload_price.h are not these cells' fit (--fit prints it)");
    const double recorded =
        std::atof(std::string(ninferno::fitted::h_offload_misses.error).c_str());
    expect(std::abs(unseen - recorded) < kHoldoutDrift,
           "the holdout record of the experts a call misses states another error "
           "(h_offload_misses, core/fitted_holdouts.h)");
}

// The experts a copy round misses beyond the rounds of the chains near it
// (tests/fixtures/round_cost/expert_copies.json), against spec/offload_price.h: of those its rows
// add by the law of a call's distinct experts, copy_share times what the cache lacks to copy_power,
// times the growth with the requests. A cell weighs s / (s + 0.05) for its share s: a copy that
// misses next to nothing costs next to nothing.
void exam_copies(bool full) {
    struct CopyCell {
        double held = 0;
        double x = 0, y = 0, weight = 0; // ln(1 - held), ln(its share without the requests' growth)
    };

    struct Line {
        double at = 0, slope = 0; // y = at + slope x
    };

    std::map<std::string, std::vector<CopyCell>> models;
    const auto counted = fixture("expert_copies.json");
    for (const auto& row : counted.at("rows")) {
        const auto type    = row.at("type").get<std::string>();
        const double used  = row.at("used").get<double>();
        const double pick  = used / row.at("experts").get<double>();
        const double held  = row.at("held").get<double>();
        const auto streams = row.at("streams").get<std::int32_t>();
        const double added =
            used * (sp::moe_call_spread(pick, 1.0 + sp::kCopyRoundDrafts, streams) -
                    sp::moe_call_spread(pick, 1.0 + row.at("drafts").get<double>(), streams));
        const double share = row.at("missed").get<double>() / added;
        models[type].push_back(
            {held, std::log(1 - held),
             std::log(share) - sp::offload_misses(type).growth * std::log(double(streams)),
             share / (share + 0.05)});
    }
    const auto fitted = [](const std::vector<CopyCell>& cells, double without) {
        double w = 0, x = 0, y = 0, xx = 0, xy = 0;
        for (const auto& c : cells) {
            if (c.held == without) { continue; }
            const double k = c.weight * c.weight;
            w += k;
            x += k * c.x;
            y += k * c.y;
            xx += k * c.x * c.x;
            xy += k * c.x * c.y;
        }
        const double slope = (xy - x * y / w) / (xx - x * x / w);
        return Line{(y - slope * x) / w, slope};
    };
    double unseen = 0;
    int n         = 0;
    for (const auto& [type, cells] : models) {
        const sp::OffloadMisses ours = sp::offload_misses(type);
        const Line best              = fitted(cells, -1);
        double apart                 = 0; // the shipped line's distance from the best one
        for (const auto& c : cells) {
            apart            = std::max(apart,
                                        c.weight * std::abs(std::log(ours.copy_share) + ours.copy_power * c.x -
                                                            best.at - best.slope * c.x));
            const Line other = fitted(cells, c.held);
            const double off = c.weight * (other.at + other.slope * c.x - c.y);
            unseen += off * off;
            ++n;
        }
        if (full) {
            std::printf("  %-20s %zu cells: copy_share %.3f, copy_power %.3f at a refit, %.3f and "
                        "%.3f shipped\n",
                        type.c_str(), cells.size(), std::exp(best.at), best.slope, ours.copy_share,
                        ours.copy_power);
        }
        expect(apart < 0.02, "the misses of a copy round of " + type +
                                 " are not what the price takes (offload_misses)");
    }
    unseen = 100 * std::sqrt(unseen / double(std::max(1, n)));
    std::printf("the experts a copy round misses, %d cells of %zu models: %.1f %% off at a cache "
                "left out of the fit\n",
                n, models.size(), unseen);
    const double recorded =
        std::atof(std::string(ninferno::fitted::h_offload_copies.error).c_str());
    expect(std::abs(unseen - recorded) < kHoldoutDrift,
           "the holdout record of a copy round's misses states another error (h_offload_copies, "
           "core/fitted_holdouts.h)");
}

} // namespace

// The experts side drafts add to a call (tests/fixtures/round_cost/expert_sides.json), over those
// of its chain, against moe_chain_rows.
void exam_side_rows() {
    struct Cell {
        std::string model;
        double pick = 0, chain = 0, sides = 0, over = 0;
    };

    std::vector<Cell> cells;
    std::set<std::string> models;
    const auto routed = fixture("expert_sides.json");
    for (const auto& row : routed.at("rows")) {
        const auto added = row.at("added").get<std::vector<double>>();
        const auto chain = row.at("chain").get<std::size_t>();
        const double own =
            std::accumulate(added.begin(), added.begin() + std::ptrdiff_t(chain), 0.0);
        double read = own;
        for (std::size_t at = chain; at < added.size(); ++at) {
            read += added[at];
            cells.push_back({.model = row.at("model").get<std::string>(),
                             .pick = row.at("used").get<double>() / row.at("experts").get<double>(),
                             .chain = double(chain),
                             .sides = double(at + 1 - chain),
                             .over  = read / own});
        }
        models.insert(row.at("model").get<std::string>());
    }
    // As moe_chain_rows with `share` for kMoeSideRow; `out`: without the calls of that model.
    const auto off = [&](double share, const std::string& only, const std::string& out) {
        double sum = 0, n = 0;
        for (const Cell& c : cells) {
            if ((!only.empty() && c.model != only) || c.model == out) { continue; }
            const double priced = sp::moe_call_spread(c.pick, c.chain + share * c.sides) /
                                  sp::moe_call_spread(c.pick, c.chain);
            sum += std::pow(std::log(c.over / priced), 2);
            n += 1;
        }
        return 100 * std::sqrt(sum / n);
    };
    const auto fit = [&](const std::string& out) {
        double best = 1;
        for (double share = 0.05; share < 1.2; share += 0.005) {
            if (off(share, "", out) < off(best, "", out)) { best = share; }
        }
        return best;
    };
    const double shipped = off(sp::kMoeSideRow, "", ""), best = fit("");
    double unseen = 0;
    for (const auto& model : models) {
        const double out = off(fit(model), model, "");
        unseen += out * out *
                  double(std::ranges::count(cells, model, [](const Cell& c) { return c.model; }));
    }
    unseen = std::sqrt(unseen / double(cells.size()));
    std::printf("the experts side drafts add, %zu calls of %zu models: %.1f %% off, %.1f %% at a "
                "refit (kMoeSideRow %.2f), %.1f %% for a model left out of it, %.1f %% where each "
                "is a row of the chain\n",
                cells.size(), models.size(), shipped, off(best, "", ""), best, unseen,
                off(1, "", ""));
    expect(shipped - off(best, "", "") < kRefitGain,
           "kMoeSideRow of spec/moe_spread.h is not these calls' fit");
    const double recorded = std::atof(std::string(ninferno::fitted::h_moe_sides.error).c_str());
    expect(std::abs(unseen - recorded) < kHoldoutDrift,
           "the holdout record of the experts a side draft reads states another error "
           "(h_moe_sides, core/fitted_holdouts.h)");
}

// What the experts that side drafts alone route to miss (expert_side_misses.json), against
// kOffloadMissSide times a request's first row.
void exam_side_misses() {
    struct Cell {
        std::string model;
        double held = 0, missed = 0; // of the experts the side drafts add
    };

    std::vector<Cell> cells;
    std::set<double> caches;
    const auto counted = fixture("expert_side_misses.json");
    std::map<double, std::pair<double, double>> chain; // by the part held: distinct, missed a call
    for (const auto& row : counted.at("rows")) {
        const double held = row.at("held"), distinct = row.at("distinct"),
                     missed = row.at("missed");
        if (row.at("sides") == 0) {
            chain[held] = {distinct, missed};
            continue;
        }
        const auto& own = chain.at(held);
        cells.push_back({.model  = row.at("type").get<std::string>(),
                         .held   = held,
                         .missed = (missed - own.second) / (distinct - own.first)});
        caches.insert(held);
    }
    // ln of counted over priced, rms, over the cells of cache `only` (0: all) without `out`'s.
    const auto off = [&](double times, double only, double out) {
        double sum = 0, n = 0;
        for (const Cell& c : cells) {
            if ((only > 0 && c.held != only) || c.held == out) { continue; }
            const double priced =
                sp::offload_miss_share(c.held, sp::offload_misses(c.model), 1, 0, times);
            sum += std::pow(std::log(c.missed / priced), 2);
            n += 1;
        }
        return 100 * std::sqrt(sum / n);
    };
    const auto fit = [&](double out) {
        double best = 1;
        for (double times = 1; times < 8; times += 0.01) {
            if (off(times, 0, out) < off(best, 0, out)) { best = times; }
        }
        return best;
    };
    const double shipped = off(sp::kOffloadMissSide, 0, 0), best = fit(0);
    double unseen = 0;
    for (const double held : caches) { unseen += std::pow(off(fit(held), held, 0), 2); }
    unseen = std::sqrt(unseen / double(caches.size()));
    std::printf("the misses side drafts add, %zu calls at %zu caches: %.1f %% off, %.1f %% at a "
                "refit (kOffloadMissSide %.2f), %.1f %% for a cache left out of it, %.1f %% where "
                "they miss as further rows do\n",
                cells.size(), caches.size(), shipped, off(best, 0, 0), best, unseen,
                off(sp::kOffloadMissAdded, 0, 0));
    expect(shipped - off(best, 0, 0) < kRefitGain,
           "kOffloadMissSide of spec/offload_price.h is not these calls' fit");
    const double recorded = std::atof(std::string(ninferno::fitted::h_offload_sides.error).c_str());
    expect(std::abs(unseen - recorded) < kHoldoutDrift,
           "the holdout record of what side drafts miss states another error (h_offload_sides, "
           "core/fitted_holdouts.h)");
}

// The small kernels beside the matrices, off profiles of plain steps: what is left of a step less
// its matrices and what the constants a and r price, in empty graph nodes a matrix.
void exam_launches(bool full) {
    struct Profile {
        std::uint32_t board = 0;
        double nodes = 0, share = 0; // empty nodes a matrix; one of them, of the step
    };

    std::vector<Profile> seen;
    const auto profiles = fixture("beside.json");
    for (const auto& row : profiles.at("rows")) {
        const auto repo   = row.at("repo").get<std::string>(),
                   quant  = row.at("quant").get<std::string>();
        const auto board  = board_of(row);
        const Model* file = file_of(row, "");
        const auto terms  = file != nullptr ? terms_of(*file, board, "plain", 1) : std::nullopt;
        if (!terms || terms->launches <= 0) {
            expect(false, "no price of a plain step of " + repo + " " + quant);
            continue;
        }
        const double left =
            (row.at("step_ms").get<double>() - row.at("matrices_ms").get<double>()) * 1e-3 -
            terms->states - sp::kRowWork * terms->row_work -
            sp::kRecurrentRow * terms->recurrent_row;
        seen.push_back({board, left / terms->launches,
                        terms->launches * 1e3 / row.at("step_ms").get<double>()});
        if (full) {
            std::printf("  %-22s %-44s %.2f empty nodes a matrix\n", board_name(board).c_str(),
                        (repo + " " + quant).c_str(), seen.back().nodes);
        }
    }
    const auto median = [&](std::uint32_t without) {
        std::vector<double> nodes;
        for (const auto& p : seen) {
            if (p.board != without) { nodes.push_back(p.nodes); }
        }
        std::sort(nodes.begin(), nodes.end());
        return nodes.empty() ? 0.0 : nodes[nodes.size() / 2];
    };
    double squares = 0;
    for (const auto& p : seen) {
        const double off = (p.nodes - median(p.board)) * p.share;
        squares += off * off;
    }
    const double unseen = 100 * std::sqrt(squares / std::max<double>(1, double(seen.size())));
    const auto near     = std::count_if(seen.begin(), seen.end(), [](const Profile& p) {
        return std::abs(p.nodes / sp::kLaunches - 1) <= kLaunchesNear;
    });
    std::printf("the small kernels beside a matrix: %.2f empty graph nodes in the median of %zu "
                "profiles (kLaunches %.2f), %td within %.0f %% of it; a board left out: %.2f %% of "
                "a step off\n",
                median(0), seen.size(), sp::kLaunches, near, 100 * kLaunchesNear, unseen);
    expect(std::abs(median(0) / sp::kLaunches - 1) < kLaunchesDrift && 2 * near > std::ssize(seen),
           "kLaunches is not what the profiles show");
    const double recorded = std::atof(std::string(ninferno::fitted::h_launches.error).c_str());
    expect(std::abs(unseen - recorded) < kHoldoutDrift,
           "the holdout record of kLaunches states another error (h_launches, "
           "core/fitted_holdouts.h)");
}

// Every model's steps have a price on a board of every architecture, at 16-bit activations too: a
// round without one decodes plainly from two requests on. (Gemma 4 26B's experts of 704 and 2,112
// columns had none under the exact profile, whose ring tile takes whole superblocks alone.)
void exam_priced() {
    std::vector<const Model*> files;
    for (const auto& file : models()) { files.push_back(&file); }
    for (const auto& [file, record] : records()) { files.push_back(&file); }
    std::set<std::string> without;
    for (const std::uint32_t board : {0x1E07U, 0x2504U, 0x2782U, 0x2C05U}) {
        for (const auto mode : {ninferno::ActivationMode::Fast, ninferno::ActivationMode::Exact}) {
            for (const auto* file : files) {
                const auto ask = [&](const std::string& label) {
                    if (!terms_of(*file, board, label, 4, mode)) {
                        without.insert(board_name(board) + ", " + file->name() + ", " + label +
                                       (mode == ninferno::ActivationMode::Exact ? ", exact" : ""));
                    }
                };
                ask("plain");
                for (const auto& [drafter, facts] : file->facts.drafters) { ask(drafter + ":3"); }
            }
        }
    }
    for (const auto& what : without) { expect(false, "no price of a step: " + what); }
}

// The price of one matrix over `rows` rows on `board`, ns; 0: none.
double matrix_ns(const sp::LinearGroup& matrix, std::uint32_t board, ninferno::ActivationMode mode,
                 std::int32_t rows) {
    sp::RoundFacts one;
    one.target.bytes = one.target.params = double(matrix.n) * double(matrix.k);
    one.target.linears                   = {matrix};
    auto card                            = sp::card_rates_of_board(board);
    card.activations                     = mode;
    const auto terms                     = sp::StepPrices(one, card).terms({}, {}, rows);
    return terms ? terms->matrices * 1e9 : 0.0;
}

// One matrix at the activations its use records and the run keeps: 16-bit ones cost a wide verify
// the tile's eight-bit kernels, under --activations int8 none stays at 16 bits, under exact all do.
void exam_activations() {
    using ninferno::ActivationMode;
    const auto ns = [](bool a16, ActivationMode mode) {
        return matrix_ns({.format = "gguf:Q4_K", .n = 4096, .k = 4096, .count = 1, .a16 = a16},
                         0x2504, mode, 24); // RTX 3060
    };
    const double fast = ns(false, ActivationMode::Fast), kept = ns(true, ActivationMode::Fast);
    expect(fast > 0 && kept > 1.2 * fast,
           "24 rows at 16-bit activations take longer: " + std::to_string(kept) + " ns to " +
               std::to_string(fast));
    expect(ns(true, ActivationMode::Int8) == fast, "int8 lifts a use's 16-bit activations");
    expect(ns(false, ActivationMode::Exact) == ns(true, ActivationMode::Exact) &&
               ns(false, ActivationMode::Exact) > 1.2 * fast,
           "exact keeps every matrix at 16 bits");
}

// Qwen4's hyper-connection mix on a Quadro GV100: the time of one, down and up, in
// ninferno_qwen4_hc_bench (tests/fixtures/round_cost/mix.json, us: the 83 mixes of a round in a
// row), over 1 to 48 columns in five pairs of formats. Up to eight columns it runs kernels of its
// own (DECISIONS 400); above, linear() for each side and four small kernels beside them, which this
// price does not count: said, not judged.
void exam_mix() {
    const auto mix = [](const char* key, std::int64_t n, std::int64_t k, sp::MixPart part,
                        const nlohmann::json& pair, std::uint32_t board, int columns) {
        return matrix_ns(
            {.format = pair.at(key).get<std::string>(), .n = n, .k = k, .count = 1, .mix = part},
            board, ninferno::ActivationMode::Exact, columns);
    };
    const auto bench = fixture("mix.json");
    const auto board = bench.at("board").get<std::uint32_t>();

    struct Off {
        double squares = 0, sum = 0, worst = 0;
        int cells = 0;
    } own, linear;

    for (const auto& pair : bench.at("pairs")) {
        for (std::size_t i = 0; i < bench.at("columns").size(); ++i) {
            const int columns = bench.at("columns")[i].get<int>();
            const double us =
                1e-3 * (mix("down", 260, 8192, sp::MixPart::Down, pair, board, columns) +
                        mix("up", 8192, 256, sp::MixPart::Up, pair, board, columns));
            const double off = 100 * (us / pair.at("us")[i].get<double>() - 1);
            Off& at          = columns <= 8 ? own : linear;
            at.squares += off * off;
            at.sum += off;
            at.worst = std::abs(off) > std::abs(at.worst) ? off : at.worst;
            ++at.cells;
        }
    }
    const double rms = std::sqrt(own.squares / own.cells);
    std::printf(
        "Qwen4's mix on %s: %.1f %% off over %d cells to eight columns, %.0f %% in the worst; "
        "above, by its two matrices alone, %.0f %% in the mean\n",
        board_name(board).c_str(), rms, own.cells, own.worst, linear.sum / linear.cells);
    expect(rms < kMixOff && std::abs(own.worst) < kMixWorst, "the price of Qwen4's mix");
    // Another board's mix keeps the price of the calls of its shapes.
    const auto& pair = bench.at("pairs").front();
    expect(mix("down", 260, 8192, sp::MixPart::Down, pair, 0x2684, 4) ==
               mix("down", 260, 8192, sp::MixPart::None, pair, 0x2684, 4),
           "an RTX 4090's mix as the call of its shape");
}

// A matrix whose input the ring tile does not take (generic::ring_k) goes to another kernel, and is
// priced by that one: by its bytes no dearer than its neighbor of a width the tile does take.
void exam_widths() {
    for (const std::uint32_t board : {0x2204U, 0x2B85U}) { // RTX 3090, RTX 5090
        const auto a_byte = [&](std::int64_t k) {
            return matrix_ns({.format = "gguf:Q8_0", .n = 2816, .k = k, .count = 1}, board,
                             ninferno::ActivationMode::Exact, 1) /
                   double(k);
        };
        const double beside = a_byte(2688) / a_byte(2816);
        expect(beside > 0.9 && beside < 1.1, "2,688 columns by their bytes over 2,816 on " +
                                                 board_name(board) + ": " + std::to_string(beside));
    }
}

// Every format the engine multiplies has a price. A four-bit integer weight with a zero point a 32
// values reads 13 % more than one with a zero point a 128. What that costs a matrix of 4,096 x
// 4,096 over 8 rows is the bench's, by the fastest register-MMA kernel of each: 10 to 19 % by the
// board (DECISIONS 497). Before groups of 32 had kernel facts the price had their bytes' 13 %
// everywhere.
void exam_formats() {
    using ninferno::ActivationMode;
    for (const auto& f : ninferno::kFormatFacts) {
        if (!f.codec) { continue; }
        for (const std::uint32_t board : {0x1E07U, 0x2504U, 0x2684U, 0x2B85U}) {
            for (const auto mode : {ActivationMode::Fast, ActivationMode::Exact}) {
                const sp::LinearGroup matrix{
                    .format = std::string(f.name), .n = 4096, .k = 4096, .count = 1};
                const double narrow = matrix_ns(matrix, board, mode, 1),
                             wide   = matrix_ns(matrix, board, mode, 32);
                expect(narrow > 0 && wide > 0.95 * narrow,
                       "a price of " + matrix.format + " on " + board_name(board) + ": " +
                           std::to_string(narrow) + ", " + std::to_string(wide));
            }
        }
    }
    constexpr std::pair<std::uint32_t, double> kBench[] = {{0x2504, 1.189}, {0x2204, 1.106},
                                                           {0x2805, 1.116}, {0x2782, 1.174},
                                                           {0x2684, 1.104}, {0x2C05, 1.101}};
    for (const auto& [board, bench] : kBench) {
        const auto grouped = [&](const char* format) {
            return matrix_ns({.format = format, .n = 4096, .k = 4096, .count = 1}, board,
                             ActivationMode::Fast, 8);
        };
        const double more = grouped("u4_g32_zp_fp16") / grouped("u4_g128_zp_fp16");
        // 1.05 priced for the RTX 3060, and in their own build 0.95 for the RTX 3090.
        expect(std::abs(more / bench - 1) < (own_board(board) ? 0.15 : 0.12),
               "groups of 32 over groups of 128 on " + board_name(board) + ": " +
                   std::to_string(more) + ", timed " + std::to_string(bench));
    }
}

int main(int argc, char** argv) {
    sp::register_analyzer_linear_price();
    const auto all               = cells();
    const std::string_view asked = argc > 1 ? argv[1] : "";
    if (asked == "--cells") {
        print_cells(all);
        return 0;
    }
    const bool full = asked == "--fit";
    std::vector<const Cell*> fitted;
    for (const auto& c : all) {
        if (!c.every_mode && c.open.empty()) { fitted.push_back(&c); }
    }
    const Constants best = fit(fitted);
    const auto without   = held_out(fitted);
    if (full) { print_fit(all, fitted, best, without); }
    // The constants: what the cells fit, on every board.
    {
        const Off shipped = off(fitted, [](const Cell& c) { return priced(c, kShipped); });
        const Off refit   = off(fitted, [&](const Cell& c) { return priced(c, best); });
        std::printf("%zu cells: %.2f %% off within a group and %.2f %% in its level at the shipped "
                    "constants, %.2f and %.2f at a refit\n",
                    fitted.size(), shipped.within, shipped.level, refit.within, refit.level);
        // The price is there to choose by, so a refit has to lose less there too. On 2.1.2027 one
        // gained 0.10 within a group, lost 0.17 in the level, moved 129 of 616 starts, and its
        // choices lost more: 0.19 % for 0.16 % under a steady load, 0.25 % for 0.14 % in the
        // tunes (DECISIONS 506).
        std::vector<const Cell*> judged;
        for (const auto& c : all) {
            if (c.open.empty()) { judged.push_back(&c); }
        }
        const auto [lose, would_lose] =
            mean_losses(ranking(judged, [](const Cell& c) { return priced(c, kShipped); }),
                        ranking(judged, [&](const Cell& c) { return priced(c, best); }));
        std::printf("the choices lose %.3f %% on the mean at the shipped constants, %.3f at a "
                    "refit\n",
                    lose, would_lose);
        const bool closer = shipped.within - refit.within >= kRefitGain ||
                            shipped.level - refit.level >= 3 * kRefitGain;
        expect(!closer || would_lose >= lose,
               "the constants of spec/round_cost.h are not these cells' fit (--fit prints it)");
        std::map<std::uint32_t, std::vector<const Cell*>> boards;
        for (const auto* c : fitted) { boards[c->board].push_back(c); }
        for (const auto& [board, here] : boards) {
            const Off own = off(here, [](const Cell& c) { return priced(c, kShipped); });
            char told[64];
            std::snprintf(told, sizeof told, ": %.2f %% off within a group, %.2f %% in its level",
                          own.within, own.level);
            expect(own.within <= kBoardWithin && own.level <= kBoardLevel,
                   board_name(board) + told);
        }
    }
    // A board the constants have not seen.
    {
        const auto ms    = [&](const Cell& c) { return priced(c, without.at(c.board)); };
        const Off unseen = off(fitted, ms);
        std::printf(
            "a board left out of the fit: %.2f %% off within a group, %.2f %% in its level\n",
            unseen.within, unseen.level);
        const Ranking ranked = ranking(fitted, ms);
        report("a board left out of the fit, the ranking at one count", ranked.of_measured,
               kUnseenMeanLoss, kUnseenWorstLoss, full);
        std::printf("a board left out of the fit: %zu choices of derived tokens and %zu that ran "
                    "nowhere there stand below, by source\n",
                    ranked.of_derived.size(), ranked.untimed.size());
        const double recorded = std::atof(std::string(ninferno::fitted::h_step.error).c_str());
        expect(std::abs(unseen.within - recorded) < kHoldoutDrift,
               "the holdout record of the law's constants states another error (h_step, "
               "core/fitted_holdouts.h)");
    }
    // The time and the ranking of each source.
    std::map<std::string, std::vector<const Cell*>> by_source;
    std::map<std::pair<std::string, std::string>, std::vector<const Cell*>> open; // source, issue
    for (const auto& c : all) {
        const std::string source = c.source + (c.every_mode ? " exact" : "");
        (c.open.empty() ? by_source[source] : open[{source, c.open}]).push_back(&c);
    }
    const auto as_priced = [](const Cell& c) { return c.priced(); };
    std::vector<Loss> derived;
    const auto allowed_of = [](const std::string& source) {
        return std::find_if(std::begin(kAllowed), std::end(kAllowed),
                            [&](const Allowed& a) { return source.starts_with(a.source); });
    };
    // Whether the price of `cells` holds what their source allows; `named`: prints how far off it
    // is.
    const auto holds = [&](const std::vector<const Cell*>& cells, const Allowed& allowed,
                           const std::string& named) {
        const Cell* worst = cells.front();
        for (const auto* c : cells) {
            if (std::abs(c->priced() / c->ms - 1) > std::abs(worst->priced() / worst->ms - 1)) {
                worst = c;
            }
        }
        const Off priced_off = off(cells, as_priced);
        const double most    = 100 * (worst->priced() / worst->ms - 1);
        if (!named.empty()) {
            std::printf(
                "%s: %zu cells priced %.1f %% off within a group, %.1f %% in its level, at worst "
                "%+.1f %% (%s, %s %s x%d)\n",
                named.c_str(), cells.size(), priced_off.within, priced_off.level, most,
                board_name(worst->board).c_str(), worst->model.c_str(), worst->config.c_str(),
                worst->streams);
        }
        return priced_off.within <= allowed.within && priced_off.level <= allowed.level &&
               std::abs(most) <= allowed.worst;
    };
    for (const auto& [key, open_cells] : open) {
        const auto& [source, issue] = key;
        const auto allowed          = allowed_of(source);
        (void)holds(open_cells, *allowed, source + ", open under " + issue + ", not judged");
        std::vector<const Cell*> with = by_source[source];
        with.insert(with.end(), open_cells.begin(), open_cells.end());
        const Ranking ranked = ranking(with, as_priced);
        const bool chooses =
            lose_little(ranked.of_measured, allowed->mean_loss, allowed->worst_loss) &&
            lose_little(ranked.of_derived, kDerivedMeanLoss, kDerivedWorstLoss);
        // A fault of the older rules alone is none in the boards' own build.
        const bool own = std::ranges::all_of(
            open_cells, [](const Cell* c) { return own_board(c->board); });
        expect(own || !holds(with, *allowed, "") || !chooses,
               source + " holds its limits with the cells open under " + issue +
                   ": take \"open\" off their rows in steady.json");
    }
    for (const auto& [source, own_cells] : by_source) {
        if (own_cells.empty()) { continue; }
        const auto allowed = allowed_of(source);
        expect(holds(own_cells, *allowed, source), source + ": the price is too far off");
        const Ranking ranked = ranking(own_cells, as_priced);
        report((source + ", the ranking at one count").c_str(), ranked.of_measured,
               allowed->mean_loss, allowed->worst_loss, full);
        derived.insert(derived.end(), ranked.of_derived.begin(), ranked.of_derived.end());
        const std::size_t choices =
            ranked.of_measured.size() + ranked.of_derived.size() + ranked.untimed.size();
        std::printf("%s: %zu of %zu choices ran nowhere there, not judged\n", source.c_str(),
                    ranked.untimed.size(), choices);
        for (const auto& what : ranked.untimed) {
            if (full) { std::printf("    not timed: %s\n", what.c_str()); }
        }
        expect(100 * double(ranked.untimed.size()) <= kUntimed * double(choices),
               source + ": too many choices are of a depth that nobody timed (--fit names them)");
    }
    report("a depth whose tokens are derived, the ranking at one count", derived, kDerivedMeanLoss,
           kDerivedWorstLoss, full);
    const Starts begun = starts();
    report("a start", begun.judged, kStartMeanLoss, kStartWorstLoss, full);
    print_depths(begun.depth_of_stopped);
    exam_launches(full);
    exam_spread(full);
    exam_head_copy(full);
    exam_side_rows();
    exam_side_misses();
    exam_misses(full);
    exam_copies(full);
    exam_activations();
    exam_widths();
    exam_mix();
    exam_formats();
    exam_priced();
    std::cout << "spec step exam: " << (failures == 0 ? "PASS" : "FAILED") << '\n';
    return failures == 0 ? 0 : 1;
}
