#include "spec/pairs.h"

#include "artifact/reader.h"
#include "core/ascii.h"
#include "core/hub_revision.h"
#include "core/machine_facts.h"
#include "core/quant_label.h"
#include "spec/engine_support.h"
#include "spec/registry.h"
#include "spec/server_loads.h"
#include "spec/thinking_share.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <vector>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace ninferno::spec {

namespace {

using Json = nlohmann::json;

// The defaults a profile carries, each over its corpus sections (spec/profile.h select()).
struct Default {
    Choice Profile::*choice;
    std::vector<std::string> families;
};
const std::vector<Default>& defaults() {
    static const std::vector<Default> out = {
        {&Profile::overall, {"math", "code", "prose", "thinking"}},
        {&Profile::non_thinking, {"math", "code", "prose"}},
        {&Profile::thinking, {"thinking"}},
    };
    return out;
}

// The speculation mode a drafter kind drafts in.
Mode mode_of_kind(std::string_view kind) {
    if (kind == "mtp" || kind == "gemma4_assistant" || kind == "nemotron_h_mtp") {
        return Mode::Mtp;
    }
    if (kind == "dflash") { return Mode::DFlash; }
    if (kind == "dflash2") { return Mode::DFlash2; }
    throw std::invalid_argument("not a drafter kind: " + std::string(kind));
}

// One label over one section, its repeated measurements summed.
struct Sum {
    double tokens = 0, seconds = 0, rounds = 0, drafted = 0, accepted = 0;
};

// A pair's measurements by (label, family).
using Sums = std::map<std::pair<std::string, std::string>, Sum>;
Sums sums(const MeasuredPair& pair) {
    Sums out;
    for (const auto& m : pair.tune.measurements) {
        auto& s = out[{m.config.label(), m.family}];
        s.tokens += double(m.tokens);
        s.seconds += m.seconds;
        s.rounds += double(m.rounds);
        s.drafted += double(m.drafted);
        s.accepted += double(m.accepted);
    }
    return out;
}

// How one label does over a default's sections on one pair (each section by its share of the mix,
// section_weight, as select() weighs them). nullopt when a section was not measured.
struct Over {
    double speed            = 0; // plain decode's cost over this label's
    double tokens_per_round = 1;
    double acceptance       = 0;
    double floor            = 0; // a round's seconds over plain's seconds per token
    // The speed were each section's drafted tokens accepted at kFineTuneAcceptance of its rate:
    // a section's rounds cost the seconds measured and yield rounds + kFineTuneAcceptance x
    // accepted tokens, then the sections weigh as above.
    double fine_tune_speed = 0;
};

std::optional<Over> over(const Sums& table, const std::string& label,
                         const std::vector<std::string>& families, double thinking) {
    double cost = 0, plain_cost = 0, rounds = 0, drafted = 0, accepted = 0;
    double fine_tune_cost = 0, round_cost = 0, weight = 0;
    for (const auto& f : families) {
        const auto m = table.find({label, f});
        const auto p = table.find({"plain", f});
        if (m == table.end() || p == table.end() || m->second.tokens <= 0 ||
            p->second.tokens <= 0) {
            return std::nullopt;
        }
        const double w            = section_weight(f, thinking);
        const double section_cost = m->second.seconds / m->second.tokens;
        cost += w * section_cost;
        // The section's rounds cost the seconds measured and yield, a draft accepted at
        // kFineTuneAcceptance of its rate, (rounds + kFineTuneAcceptance x accepted) tokens for
        // rounds + accepted.
        fine_tune_cost +=
            w * section_cost * (m->second.rounds + m->second.accepted) /
            std::max(1.0, m->second.rounds + kFineTuneAcceptance * m->second.accepted);
        plain_cost += w * p->second.seconds / p->second.tokens;
        if (m->second.rounds > 0) { round_cost += w * m->second.seconds / m->second.rounds; }
        weight += w;
        rounds += m->second.rounds;
        drafted += m->second.drafted;
        accepted += m->second.accepted;
    }
    if (cost <= 0 || rounds <= 0) { return std::nullopt; }
    Over out;
    out.speed            = plain_cost / cost;
    out.tokens_per_round = (accepted + rounds) / rounds;
    out.acceptance       = drafted > 0 ? accepted / drafted : 0.0;
    out.floor            = (round_cost / weight) / (plain_cost / weight);
    out.fine_tune_speed  = plain_cost / fine_tune_cost;
    return out;
}

Choice plain_choice() {
    Choice c;
    c.tok_s       = 1.0;
    c.plain_tok_s = 1.0;
    return c;
}

} // namespace

nlohmann::json pair_json(const MeasuredPair& pair) {
    Json out{{"target", pair.target},       {"target_repo", pair.target_repo},
             {"engine", pair.engine},       {"target_bits", pair.target_bits},
             {"generation", pair.generation}, {"tune", to_json(pair.tune)}};
    if (!pair.drafters.empty()) { out["drafters"] = pair.drafters; }
    if (!pair.answers_for.empty()) { out["answers_for"] = pair.answers_for; }
    if (pair.round_facts) { out["round_facts"] = round_facts_json(*pair.round_facts); }
    if (pair.lab_board != 0) {
        char id[16];
        std::snprintf(id, sizeof id, "0x%04X", pair.lab_board);
        out["lab_board"] = id;
    }
    return out;
}

MeasuredPair parse_pair(const nlohmann::json& doc) {
    MeasuredPair out;
    try {
        out.target      = doc.at("target").get<std::string>();
        out.target_repo = doc.value("target_repo", std::string());
        out.engine      = doc.at("engine").get<std::string>();
        out.target_bits = doc.at("target_bits").get<double>();
        out.generation  = doc.at("generation").get<std::string>();
        out.tune        = profile_from_json(doc.at("tune"));
        if (const auto it = doc.find("drafters"); it != doc.end()) {
            out.drafters = it->get<std::map<std::string, std::string>>();
        }
        if (const auto it = doc.find("answers_for"); it != doc.end()) {
            out.answers_for = it->get<std::map<std::string, std::string>>();
        }
        if (const auto it = doc.find("round_facts"); it != doc.end()) {
            out.round_facts = parse_round_facts(*it);
        }

        if (const auto it = doc.find("lab_board"); it != doc.end()) {
            const auto text = it->get<std::string>();
            char* end       = nullptr;
            const auto id   = std::strtoul(text.c_str(), &end, 16);
            if (text.size() < 3 || !text.starts_with("0x") || end == nullptr || *end != '\0' ||
                id == 0 || id > 0xFFFF) {
                throw std::runtime_error("speculation pair: lab_board \"" + text +
                                         "\" is no PCI product id (0x2782)");
            }
            out.lab_board = static_cast<std::uint32_t>(id);
        }
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("speculation pair: ") + error.what());
    }
    if (out.target.empty() || out.engine.empty() || out.generation.empty()) {
        throw std::runtime_error("speculation pair: target, engine and generation are required");
    }
    return out;
}

bool pair_current(const MeasuredPair& pair) { return pair.tune.key.engine == kSpecEngineVersion; }

std::string repo_model(std::string_view repo) {
    std::string name = ascii_lower(repo.substr(0, repo.find_first_of("@ ")));
    if (const auto owner = name.rfind('/'); owner != std::string::npos) {
        name.erase(0, owner + 1);
    }
    // "Qwen_Qwen3.8-27B": a quantizer's own prefix, the owner of what it quantized.
    if (const auto mark = name.find('_');
        mark != std::string::npos && name.find_first_of("-.0123456789") > mark) {
        name.erase(0, mark + 1);
    }
    // The words that say how the weights are stored, not which they are.
    static constexpr std::string_view kStored[] = {"gguf", "mtp",     "i1",     "ud",   "awq",
                                                   "gptq", "fp8",     "int4",   "int8", "4bit",
                                                   "8bit", "imatrix", "dynamic"};
    std::string out;
    for (std::size_t at = 0; at <= name.size();) {
        const std::size_t end  = std::min(name.find('-', at), name.size());
        const std::string word = name.substr(at, end - at);
        at                     = end + 1;
        if (word.empty() || quant_label_bits(word) ||
            std::find(std::begin(kStored), std::end(kStored), word) != std::end(kStored)) {
            continue;
        }
        out += (out.empty() ? "" : "-") + word;
    }
    return out;
}

std::string gpu_generation(const GpuKey& gpu) {
    for (const auto& key : gpu.chain) {
        if (key.size() > 2 && key.starts_with("sm") &&
            std::all_of(key.begin() + 2, key.end(), [](unsigned char c) {
                return std::isdigit(c) || std::isalpha(c);
            }) &&
            std::isdigit(static_cast<unsigned char>(key[2]))) {
            return key;
        }
    }
    return {};
}

namespace {

Profile not_current(const MeasuredPair& pair) {
    Profile plain;
    plain.overall = plain.thinking = plain.non_thinking = plain_choice();
    plain.disabled = RuntimeDisable{"measured by speculation engine " + pair.tune.key.engine +
                                        ", this build runs " + kSpecEngineVersion,
                                    "registry"};
    return plain;
}

// The seconds of a plain step and of a round of the chain alone, by configuration label.
struct StepSeconds {
    double plain = 0; // 0: not known
    std::map<std::string, double> round;
    // One request's Profile::side_price.
    std::map<std::string, std::vector<double>> sides;
    // One request's Profile::next_draft and Profile::stopped_price.
    std::map<std::string, double> next;
    std::map<std::string, std::vector<std::vector<double>>> stopped;

    [[nodiscard]] bool known() const noexcept { return plain > 0 && !round.empty(); }
};

// The rounds of `tune` as a start drafts them: through the proposal head of its artifact in the
// modes that one serves (`head_rows`; nullptr: not known, as measured), with the full head in the
// others, whatever the lab's artifact had. What two cards measured with the head and without it is
// one configuration then.
void drafted_through(Profile& tune, const ProposalRows* head_rows) {
    if (head_rows == nullptr) { return; }
    const auto as_started = [&](SpecConfig& config) {
        if (config.enabled()) { config.proposal_head = head_rows->of(mode_name(config.mode)) > 0; }
    };
    for (auto& m : tune.measurements) { as_started(m.config); }
    if (tune.fit_fallback) { as_started(tune.fit_fallback->config); }
}

// The drafts a row verifies at most, side drafts among them (the Program's round domain).
constexpr std::int32_t kMostRowDrafts = 15;

// An entry of Profile::side_price: empty where the drafter has no side drafts or nothing prices
// them.
std::vector<double> side_prices(const StepPrices& prices, const SpecConfig& config,
                                const ProposalRows& rows, std::int32_t streams) {
    std::vector<double> over;
    if (!drafts_beside_chains(config.mode)) { return over; }
    const auto alone = prices.round(config, rows, streams);
    for (std::int32_t sides = 1; alone && config.k + sides <= kMostRowDrafts; ++sides) {
        const auto with = prices.round(config, rows, streams, sides);
        if (!with) { break; }
        over.push_back(*with / *alone);
    }
    return over;
}

// An entry of Profile::stopped_price: empty where a round has no price.
std::vector<std::vector<double>> stopped_prices(const StepPrices& prices, const SpecConfig& config,
                                                const ProposalRows& rows) {
    std::vector<std::vector<double>> out;
    const auto whole = prices.round(config, rows);
    if (!whole) { return out; }
    SpecConfig chain = config;
    for (chain.k = 1; chain.k <= kMostStoppedDrafts; ++chain.k) {
        std::vector<double> over;
        for (std::int32_t sides = 0; chain.k + sides <= kMostRowDrafts; ++sides) {
            const auto round = prices.round(chain, rows, 1, sides);
            if (!round) { break; }
            over.push_back(*round / *whole);
        }
        if (over.empty()) { break; }
        out.push_back(std::move(over));
    }
    return out;
}

// An entry of Profile::next_draft.
std::optional<double> next_price(const StepPrices& prices, const SpecConfig& config,
                                 const ProposalRows& rows, std::int32_t streams) {
    SpecConfig longer = config;
    ++longer.k;
    const auto own  = prices.round(config, rows, streams);
    const auto next = prices.round(longer, rows, streams);
    if (!own || !next) { return std::nullopt; }
    return *next / *own - 1.0;
}

// Every configuration `tune` measured, priced by `prices`. `head_rows`: the proposal head of the
// artifact that runs (nullptr: none known, the tune's own for a "+head" configuration and the full
// head for any other, as spec-tune drafts).
StepSeconds priced_steps(const Profile& tune, const StepPrices& prices,
                         const ProposalRows* head_rows) {
    StepSeconds out;
    out.plain = prices.plain().value_or(0);
    if (out.plain <= 0) { return out; }
    std::set<std::string> labels;
    for (const auto& m : tune.measurements) {
        if (m.config.enabled() && m.rounds > 0) { labels.insert(m.config.label()); }
    }
    for (const auto& label : labels) {
        const auto config        = SpecConfig::parse(label);
        const ProposalRows lab   = config.proposal_head ? tune.proposal_rows : ProposalRows{};
        const ProposalRows& rows = head_rows != nullptr ? *head_rows : lab;
        if (const auto round = prices.round(config, rows)) {
            out.round[label] = *round;
            if (auto sides = side_prices(prices, config, rows, 1); !sides.empty()) {
                out.sides[label] = std::move(sides);
            }
            if (config.mode != Mode::Mtp) { continue; }
            if (const auto next = next_price(prices, config, rows, 1)) { out.next[label] = *next; }
            if (auto stopped = stopped_prices(prices, config, rows); !stopped.empty()) {
                out.stopped[label] = std::move(stopped);
            }
        }
    }
    return out;
}

std::map<std::string, double> round_costs(const Profile& tune);

// The steps no price covers, in plain steps: the median over the records' own rounds, of at most
// kPortableDepth drafts.
StepSeconds measured_steps(const std::vector<const MeasuredPair*>& pairs,
                           const ProposalRows* head_rows) {
    std::map<std::string, std::vector<double>> each;
    for (const auto* pair : pairs) {
        Profile tune = pair->tune;
        drafted_through(tune, head_rows);
        for (const auto& [label, cost] : round_costs(tune)) {
            if (SpecConfig::parse(label).k <= kPortableDepth) { each[label].push_back(cost); }
        }
    }
    StepSeconds out;
    out.plain = 1;
    for (auto& [label, v] : each) {
        std::sort(v.begin(), v.end());
        const std::size_t n = v.size();
        out.round[label]    = n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
    }
    return out;
}

// The measurements at `steps`: a token of plain decode takes the plain step, each round its
// configuration's; the tokens (E) stay measured, and where rounds choose their columns
// (Profile::draft_columns) both are the round's with the columns a server gives it. A configuration
// `steps` does not hold is left out, and so is a section plain decode did not measure. The fit
// fallback at the same steps.
void set_steps(Profile& p, const StepSeconds& steps) {
    std::set<std::string> plain; // the sections plain decode measured
    for (const auto& m : p.measurements) {
        if (!m.config.enabled() && m.tokens > 0) { plain.insert(m.family); }
    }
    std::erase_if(p.measurements, [&](const Measurement& m) {
        return m.config.enabled() && (m.rounds <= 0 || !steps.round.contains(m.config.label()) ||
                                      !plain.contains(m.family));
    });
    p.side_price.clear();
    for (const auto& [label, over] : steps.sides) { p.side_price[label][1] = over; }
    p.next_draft.clear();
    for (const auto& [label, over] : steps.next) { p.next_draft[label][1] = over; }
    p.stopped_price = steps.stopped;
    for (auto& m : p.measurements) {
        if (!m.config.enabled()) {
            m.seconds = double(m.tokens) * steps.plain;
            continue;
        }
        const ColumnsServed columns = columns_served(p, m.config, 1, &m);
        m.seconds = double(m.rounds) * steps.round.at(m.config.label()) * columns.over;
        m.tokens  = std::llround(double(m.tokens) * columns.yield);
    }
    if (p.fit_fallback && p.fit_fallback->config.enabled()) {
        const std::string drafter = p.fit_fallback->drafter;
        auto priced               = measured_choice(p, p.fit_fallback->config);
        if (priced) {
            priced->drafter = drafter;
            p.fit_fallback  = std::move(priced);
        } else {
            p.fit_fallback.reset();
        }
    }
}

// The price of the requests' joint rounds (#303): for every configuration a choice can name and
// every depth up to it, R_1 / R_C at C = 2..kPricedStreams streams, R_C a round over a plain step
// of C requests (StepPrices::round_cost), and the columns of side drafts over the chains' round
// alone (side_price). Where rounds choose their columns (Profile::draft_columns), R is the round
// with the columns a server gives it, for the tokens the chain alone yields: a gain at one request
// times R_1 / R_C is the gain at C with both counts' own columns. The configurations are the three
// choices, the served and portable ones, the
// fit fallback and every measured one: a later reselection (the plan's per-mode drafter axis, an
// engine that runs only the served choices) picks among these, and a choice the table does not
// price keeps the one-request gain as a ceiling at concurrency. The load table's depths are among
// these: a bound runs that depth. `head_rows` as priced_steps takes them, `tune_rows` the tune's
// own.
void price_joint(Profile& p, const StepPrices& prices, const ProposalRows* head_rows,
                 const ProposalRows& tune_rows) {
    p.joint_scale.clear();
    p.round_price_one.clear();
    p.side_price.clear();
    p.copy_price.clear();
    p.next_draft.clear();
    p.stopped_price.clear();
    p.plain_step_scale.clear();
    const auto one_step = prices.plain();
    if (!one_step) { return; }
    for (std::int32_t streams = 2; streams <= kPricedStreams; ++streams) {
        if (const auto step = prices.plain(streams)) {
            p.plain_step_scale[streams] = *step / *one_step;
        }
    }
    std::vector<SpecConfig> configs;
    std::set<std::string> seen;
    const auto add = [&](const SpecConfig& config) {
        if (config.enabled() && seen.insert(config.label()).second) { configs.push_back(config); }
    };
    for (const Choice* c : {&p.overall, &p.thinking, &p.non_thinking}) { add(c->config); }
    for (const auto* served : {&p.served, &p.portable}) {
        if (!*served) { continue; }
        for (const Choice* c :
             {&(*served)->overall, &(*served)->thinking, &(*served)->non_thinking}) {
            add(c->config);
        }
    }
    if (p.fit_fallback) { add(p.fit_fallback->config); }
    for (const Measurement& m : p.measurements) { add(m.config); }
    for (SpecConfig config : configs) {
        const ProposalRows rows    = head_rows != nullptr   ? *head_rows
                                     : config.proposal_head ? tune_rows
                                                            : ProposalRows{};
        const std::int32_t deepest = config.k;
        for (std::int32_t k = 1; k <= deepest; ++k) {
            config.k                = k;
            const std::string label = config.label();
            if (p.round_price_one.contains(label)) { continue; } // a deeper configuration's
            for (std::int32_t streams = 1; streams <= kPricedStreams; ++streams) {
                if (auto over = side_prices(prices, config, rows, streams); !over.empty()) {
                    p.side_price[label][streams] = std::move(over);
                }
            }
            if (config.mode == Mode::Mtp) {
                for (std::int32_t streams = 1; streams <= kPricedStreams; ++streams) {
                    if (const auto next = next_price(prices, config, rows, streams)) {
                        p.next_draft[label][streams] = *next;
                    }
                }
                if (auto stopped = stopped_prices(prices, config, rows); !stopped.empty()) {
                    p.stopped_price[label] = std::move(stopped);
                }
            }
            const auto cost = [&](std::int32_t streams) -> std::optional<double> {
                const auto chains = prices.round_cost(config, rows, streams);
                if (!chains) { return std::nullopt; }
                const ColumnsServed columns = columns_served(p, config, streams);
                return *chains * columns.over / columns.yield;
            };
            const auto one = cost(1);
            if (!one) { continue; }
            std::map<std::int32_t, double> by_streams;
            for (std::int32_t streams = 2; streams <= kPricedStreams; ++streams) {
                if (const auto joint = cost(streams)) { by_streams[streams] = *one / *joint; }
            }
            if (by_streams.empty()) {
                p.side_price.erase(label);
                p.next_draft.erase(label);
                p.stopped_price.erase(label);
                continue;
            }
            p.joint_scale[label]     = std::move(by_streams);
            p.round_price_one[label] = *one;
        }
    }
}

// The facts a start's rounds are priced by with `pair`'s drafters: the asking file's own
// (SelectOptions::facts), beside them the pair's drafters it does not store; the pair's where the
// file is not known; nullopt where neither is.
std::optional<RoundFacts> facts_for(const MeasuredPair& pair, const SelectOptions& options) {
    if (!options.facts) { return pair.round_facts; }
    return pair.round_facts ? facts_beside(*options.facts, *pair.round_facts) : *options.facts;
}

// Whether the rounds of a start choose their columns: its Engine family's do (`support`; nullptr:
// not known), and the activation mode has side drafts.
bool chooses_columns(const EngineSupport* support, ActivationMode activations) {
    return support != nullptr && support->draft_columns && activations != ActivationMode::Exact;
}

// select() over `pair`'s tokens a round at `steps`; `draft_columns` and `stops_chains` Profile's.
Profile chosen_at(const MeasuredPair& pair, const StepSeconds& steps, const SelectOptions& options,
                  bool draft_columns = false, bool stops_chains = false) {
    Profile p       = pair.tune;
    p.draft_columns = draft_columns;
    p.stops_chains  = stops_chains;
    if (options.thinking_share) { p.thinking_share = *options.thinking_share; }
    set_steps(p, steps);
    p.served.reset();
    p.portable.reset();
    SelectOptions select_options   = options;
    select_options.portable_within = 0;
    select(p, select_options);
    return p;
}

} // namespace

std::string weights_identity(std::vector<std::string> sha256s) {
    if (sha256s.empty() ||
        std::any_of(sha256s.begin(), sha256s.end(), [](const auto& d) { return d.empty(); })) {
        return {};
    }
    std::sort(sha256s.begin(), sha256s.end());
    std::string out;
    for (const auto& s : sha256s) { out += (out.empty() ? "" : ",") + s; }
    return out;
}

std::optional<std::string> artifact_weights(const std::filesystem::path& artifact) {
    const artifact::Reader reader(artifact);
    return provenance_weights(reader.directory().provenance);
}

std::optional<std::string> provenance_weights(const Json& provenance) {
    const auto inputs = provenance.find("inputs");
    if (inputs == provenance.end() || !inputs->is_array()) { return std::nullopt; }
    for (const auto& input : *inputs) {
        if (!input.is_object() || input.value("role", std::string()) != "base") { continue; }
        std::vector<std::string> digests;
        for (const auto& file : input.value("files", Json::array())) {
            const auto digest = file.value("sha256", std::string());
            if (digest.empty()) { return std::nullopt; }
            digests.push_back(digest);
        }
        if (digests.empty()) { return std::nullopt; }
        return weights_identity(std::move(digests));
    }
    return std::nullopt;
}

Profile profile_for_pair(const MeasuredPair& pair, const SelectOptions& options) {
    if (!pair_current(pair)) { return not_current(pair); }
    Profile p        = chosen_at(pair, measured_steps({&pair}, nullptr), options);
    p.in_plain_steps = true;
    set_unpriced_load(p);
    return p;
}

namespace {

// A round's cost per configuration label in one tune: in each section plain decode measured too,
// its seconds per round over plain decode's seconds per token (repeats pooled); the mean over the
// sections.
std::map<std::string, double> round_costs(const Profile& tune) {
    using Pooled = std::pair<double, double>;           // seconds, and tokens or rounds
    std::map<std::string, Pooled> plain;                // by section
    std::map<std::pair<std::string, std::string>, Pooled> rounds; // by label and section
    for (const auto& m : tune.measurements) {
        if (!m.config.enabled()) {
            if (m.tokens > 0) {
                plain[m.family].first += m.seconds;
                plain[m.family].second += static_cast<double>(m.tokens);
            }
        } else if (m.rounds > 0) {
            auto& r = rounds[{m.config.label(), m.family}];
            r.first += m.seconds;
            r.second += static_cast<double>(m.rounds);
        }
    }
    std::map<std::string, Pooled> sums; // by label: the sections' costs, and their count
    for (const auto& [key, r] : rounds) {
        const auto p = plain.find(key.second);
        if (p == plain.end() || p->second.first <= 0) { continue; }
        auto& s = sums[key.first];
        s.first += (r.first / r.second) / (p->second.first / p->second.second);
        s.second += 1;
    }
    std::map<std::string, double> out;
    for (const auto& [label, s] : sums) { out[label] = s.first / s.second; }
    return out;
}

} // namespace

std::map<std::string, double> profile_round_costs(const Profile& profile) {
    Profile whole = profile;
    for (Measurement& m : whole.measurements) {
        if (m.config.enabled()) { m.seconds /= columns_served(profile, m.config, 1, &m).over; }
    }
    return round_costs(whole);
}

namespace {

// A card: its GPU class id and the board's facts that decide a round's price: chip, SM count,
// reference clock, memory bus width and data rate, memory size (the facts table's row of the
// record's PCI product id). Two board names of one chip with the same facts (the RTX 3060 and its
// Lite Hash Rate board, the RTX 2080 Ti and its Rev. A board) are one card; boards that differ in
// any of them are two cards, each priced by its own rates (pool_cards). A board the table has no
// row for stands as its id; a record naming no board is the class's card ("0").
std::string card_of(const MeasuredPair& pair) {
    std::string board = "0";
    if (pair.lab_board != 0) {
        if (const GpuFactsRow* row = find_gpu_facts(pair.lab_board)) {
            board = row->chip + "," + std::to_string(row->sms) + "sm," +
                    std::to_string(row->boost_mhz) + "mhz," + std::to_string(row->bus_bits) +
                    "bit," + std::to_string(row->gbps) + "gbps," + std::to_string(row->vram_gib) +
                    "gib";
        } else {
            board = "id" + std::to_string(pair.lab_board);
        }
    }
    return pair.tune.key.gpu + "/" + board;
}

// How many physical cards `pairs` were measured on: a named board is a card of its class (boards
// of the same facts are one, card_of); a record naming no board is its class's card, a card of its
// own only where no record of its class names one.
std::size_t card_count(const std::vector<const MeasuredPair*>& pairs) {
    std::map<std::string, std::set<std::string>> boards; // by class: the named boards' cards
    for (const auto* p : pairs) { boards[p->tune.key.gpu]; }
    for (const auto* p : pairs) {
        if (p->lab_board != 0) { boards[p->tune.key.gpu].insert(card_of(*p)); }
    }
    std::size_t n = 0;
    for (const auto& [gpu, named] : boards) { n += std::max<std::size_t>(named.size(), 1); }
    return n;
}

// The records in their own order: GPU class id, generation, then content (the record's JSON, each
// rendered once), so the registry's order never decides which record is first.
std::vector<const MeasuredPair*> in_content_order(std::vector<const MeasuredPair*> pairs) {
    std::vector<std::tuple<std::string, std::string, std::string, const MeasuredPair*>> keyed;
    for (const auto* p : pairs) {
        keyed.emplace_back(p->tune.key.gpu, p->generation, pair_json(*p).dump(), p);
    }
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) {
        return std::tie(std::get<0>(a), std::get<1>(a), std::get<2>(a)) <
               std::tie(std::get<0>(b), std::get<1>(b), std::get<2>(b));
    });
    for (std::size_t i = 0; i < keyed.size(); ++i) { pairs[i] = std::get<3>(keyed[i]); }
    return pairs;
}

// One record per card (its GPU class id), the first in `pairs`' order.
// A card is its class and board (card_of); a record naming no board is its class's card, left out
// where a record of its class names one (card_count).
std::vector<const MeasuredPair*> one_per_card(const std::vector<const MeasuredPair*>& pairs) {
    std::set<std::string> named;
    for (const auto* pair : pairs) {
        if (pair->lab_board != 0) { named.insert(pair->tune.key.gpu); }
    }
    std::vector<const MeasuredPair*> out;
    std::set<std::string> cards;
    for (const auto* pair : pairs) {
        if (pair->lab_board == 0 && named.contains(pair->tune.key.gpu)) { continue; }
        if (cards.insert(card_of(*pair)).second) { out.push_back(pair); }
    }
    return out;
}

} // namespace

namespace {

// The records of one target as one: the tokens every card's rounds yielded pooled (they are the
// pair's on any card), the drafters and round facts of all of them. The first record names it, and
// its fit fallback stands. `pairs` is not empty.
MeasuredPair pooled(const std::vector<const MeasuredPair*>& pairs) {
    MeasuredPair out = *pairs.front();
    for (std::size_t i = 1; i < pairs.size(); ++i) {
        const Profile& tune = pairs[i]->tune;
        out.tune.measurements.insert(out.tune.measurements.end(), tune.measurements.begin(),
                                     tune.measurements.end());
        for (const auto& [family, cuts] : tune.chains) { add_cuts(out.tune.chains[family], cuts); }
        for (const auto& d : tune.drafters) {
            const auto known =
                std::find_if(out.tune.drafters.begin(), out.tune.drafters.end(),
                             [&](const DrafterRecord& r) { return r.name == d.name; });
            if (known == out.tune.drafters.end()) { out.tune.drafters.push_back(d); }
        }
        for (const auto& [mode, rows] : tune.proposal_rows.rows) {
            out.tune.proposal_rows.rows.emplace(mode, rows);
        }
        if (!out.tune.fit_fallback) { out.tune.fit_fallback = tune.fit_fallback; }
        if (!pairs[i]->round_facts) { continue; }
        out.round_facts = out.round_facts ? facts_beside(*out.round_facts, *pairs[i]->round_facts)
                                          : *pairs[i]->round_facts;
    }
    return out;
}

} // namespace

std::vector<LoadBound> banded_load(const std::vector<std::int32_t>& depths) {
    std::vector<LoadBound> out;
    for (std::size_t i = 0; i < depths.size(); ++i) {
        if (out.empty() || depths[i] != out.back().depth) {
            out.push_back(LoadBound{.lanes = static_cast<std::int32_t>(i) + 2, .depth = depths[i]});
        }
        if (depths[i] == 0) { break; }
    }
    return out;
}

ServedChoices engine_runs(const Profile& p) {
    return p.served ? *p.served : ServedChoices{p.overall, p.thinking, p.non_thinking};
}

bool prices_two_streams(const Profile& p) {
    // facts_load serves every choice with one bound, and a choice it cannot price vetoes every
    // depth: a profile with one choice unpriced at two streams (#1321's 5070 Ti Qwen3.8 27B: a
    // DFlash2 thinking choice beside an MTP default, before DECISIONS 107 priced its block) would
    // decode plainly from two streams, the MTP's gain forgone (C4 203 tok/s plain against 270
    // forced mtp:3). So two streams are priced only where every choice the Engine runs is, at some
    // depth up to its own.
    const ServedChoices runs = engine_runs(p);
    bool any                 = false;
    for (const Choice* c : {&runs.overall, &runs.thinking, &runs.non_thinking}) {
        if (!c->config.enabled()) { continue; }
        bool priced = false;
        for (std::int32_t k = 1; k <= c->config.k && !priced; ++k) {
            SpecConfig at     = c->config;
            at.k              = k;
            const auto scales = p.joint_scale.find(at.label());
            priced            = scales != p.joint_scale.end() && scales->second.contains(2);
        }
        if (!priced) { return false; }
        any = true;
    }
    return any;
}

// The load bounds of a profile priced for another card, from the round cost on that card's rates
// (Profile::joint_scale). A bound serves every choice at once: under a bound of d at C streams a
// choice runs min(d, its own depth), at that depth's one-request gain times R_1 / R_C there. So
// the bound at C is the depth d at which every enabled choice gains (each product above 1, each
// depth priced and its gain known), and among those the one whose gains, sorted, are greatest
// least first (leximin: the least gain over the choices, then the next least, ...), the shallower
// only where every gain ties: the bound is judged by the choice it serves worst, then by the next
// (a choice that runs its own depth under both of two bounds does not decide between them), which
// with one choice is that choice's best depth. The depth at the count before (at two streams the
// choices' own) stays while the best leads it by at most kDepthTie. Plain decode where no depth
// serves them all. The cost of serving every choice: one that loses, even slightly, at every depth
// makes the count decode plainly for all of them, forgoing another choice's gain however large.
// Each count ranks every priced depth on its own (DECISIONS 117, #1412): the depth that serves a
// count best is the one whose C x (depth + 1) rows fill the verify's tiles there, which need not
// fall as C grows (RTX 3060, Qwen3.5-9B-MTP, forced: mtp:2 best at C2, mtp:3 8 % ahead of it at
// C4). The greedy order before it (each count within the bound of the count before: a table never
// rose) ran depth 2 at C4 there, and depth 2 at C8 on the RTX 4090's Gemma 4 26B where depth 3 was
// 6 % faster. The table is cut at the first count where no depth serves them all (plain decode from
// there on: a row turned plain does not resume, banded_load); under the expert offload where the
// server's loads are served best (last_drafted). Past kPricedStreams streams (a plain step of more
// rows than the rounds were measured at), or where a depth is not priced (a joint verify past
// kMostPricedRows rows: load_gain), it is not run; plain decode from the first stream count nothing
// is priced for. The compute term of a joint verify overtakes the weight bytes at a row count that
// grows with SMs x clock x int8 rate over DRAM rate, which is what the price
// carries. A choice's gain at a shallower depth is over its own sections, as its own gain at its
// depth is: every section for the overall default (nullopt), the thinking or the other sections for
// the thinking and non-thinking ones. That gain is over the mix of those sections, without select's
// rule that a default loses to plain decode on none of them: the bound governs throughput over the
// mix, so a depth may pass here while one section loses.
namespace {

// One choice facts_load serves, judged on a group of sections (nullopt: every section).
// `own_gain`: at its own depth the choice's own one-request gain (Choice::speedup), else the
// profile's measurements of those sections at every depth, or a depth it did not measure derived
// from a deeper one it did (priced_gain: the tune skips depth 1 on most pairs, which left the
// 2080 Ti's gemma-4 12B at depth 2 from two streams where depth 1 gains more, #1486).
struct LoadEntry {
    const Choice* choice;
    std::optional<bool> sections;
    bool own_gain;
};

double mean_log(const std::vector<double>& gains) {
    double sum = 0;
    for (const double g : gains) { sum += std::log(g); }
    return sum / static_cast<double>(gains.size());
}

// The counts from two on that draft before plain decode begins, of those with the gains `ln` (of
// the choice each count serves worst), on a server started for `asked` requests. Plain decode once
// begun does not end, so what lies behind a count that loses decides over it too: under the expert
// offload a plain step of eight requests misses nearly what a drafted one does, and the gain that
// falls up to three requests comes back (DECISIONS 355). The end that serves the server's loads
// best by load_weight, of those within kAskedLoadLoss of the best at the load asked for (352);
// between two loads, the better one for the counts there.
std::size_t last_drafted(const std::vector<double>& ln, std::int32_t asked) {
    const auto loads = server_loads(static_cast<std::uint32_t>(asked));
    const auto at    = [&](std::size_t drafted, std::int32_t streams) {
        const auto i = static_cast<std::size_t>(streams - 2);
        return streams >= 2 && i < drafted ? ln[i] : 0.0;
    };
    double best = 0;
    for (std::size_t n = 0; n <= ln.size(); ++n) { best = std::max(best, at(n, asked)); }
    std::size_t last = 0;
    std::pair<double, double> most{-std::numeric_limits<double>::infinity(), 0};
    for (std::size_t n = 0; n <= ln.size(); ++n) {
        if (at(n, asked) < best - kAskedLoadLoss) { continue; }
        std::pair<double, double> sum{0, 0}; // over the loads; over every count
        for (std::size_t i = 0; i < loads.size(); ++i) {
            sum.first += load_weight(loads, i) * at(n, static_cast<std::int32_t>(loads[i]));
        }
        for (std::size_t i = 0; i < n; ++i) { sum.second += ln[i]; }
        if (sum > most) {
            most = sum;
            last = n;
        }
    }
    return last;
}

std::vector<LoadBound> load_over(const Profile& p, const std::vector<LoadEntry>& entries) {
    // An entry's gain at C streams under a bound of `bound`: its choice runs min(bound, its own
    // depth), at that depth's one-request gain times R_1 / R_C there; nullopt where either is
    // unknown. Both are the round's a server runs, with its columns where it chooses them
    // (columns_served, DECISIONS 232).
    const auto gain_under = [&](const LoadEntry& e, std::int32_t bound,
                                std::int32_t streams) -> std::optional<double> {
        const Choice& c   = *e.choice;
        SpecConfig at     = c.config;
        at.k              = std::min(bound, c.config.k);
        const auto priced = p.joint_scale.find(at.label());
        if (priced == p.joint_scale.end()) { return std::nullopt; }
        const auto scale = priced->second.find(streams);
        if (scale == priced->second.end()) { return std::nullopt; }
        const auto gain = e.own_gain && at.k == c.config.k ? std::optional<double>(c.speedup())
                                                           : priced_gain(p, at, e.sections);
        if (!gain) { return std::nullopt; }
        return *gain * scale->second;
    };
    const std::int32_t asked = std::min(p.load_asked, kPricedStreams);
    const auto started       = std::max(p.load_asked, static_cast<std::int32_t>(p.start_streams));
    // The entries' gains under a bound of `bound`, ascending; empty where one of them does not
    // gain, or is not priced where last_drafted weighs the losses.
    const auto gains_under = [&](std::int32_t bound, std::int32_t streams) {
        std::vector<double> gains;
        for (const LoadEntry& e : entries) {
            const auto gain = gain_under(e, bound, streams);
            if (!gain || *gain <= (asked > 1 ? 0 : 1)) { return std::vector<double>{}; }
            gains.push_back(*gain);
        }
        std::sort(gains.begin(), gains.end());
        return gains;
    };
    std::int32_t deepest = 0;
    for (const LoadEntry& e : entries) { deepest = std::max(deepest, e.choice->config.k); }
    std::vector<std::int32_t> depths; // from 2 streams on, up to the first plain
    std::vector<double> ln;           // their least gains
    for (std::int32_t streams = 2; streams <= kPricedStreams; ++streams) {
        std::int32_t depth = 0;
        std::vector<double> served; // the entries' gains at `depth`
        std::int32_t cap = deepest; // Profile::load_cap's bound at this count
        for (const LoadBound& b : p.load_cap) {
            if (b.lanes <= streams) { cap = std::min(deepest, b.depth); }
        }
        for (std::int32_t d = 1; d <= cap; ++d) {
            std::vector<double> gains = gains_under(d, streams);
            // Leximin: the least gain first, then the next least, ...; the shallower on a tie. At
            // the load the start is for the chats' mix decides: the section served worst there kept
            // a depth that lost 2.2 % of it (RTX 4060 Ti, 4B under `exact`, DECISIONS 450).
            if (!gains.empty() &&
                (served.empty() ||
                 (streams == started ? mean_log(served) < mean_log(gains) : served < gains))) {
                served = std::move(gains);
                depth  = d;
            }
        }
        // The depth at the count before (at two streams the choices' own) stays where the best
        // leads it by no more than the price can tell (kDepthTie). Not at the load asked for: that
        // one has its own best depth, not a lighter load's (Gemma 4 for four requests, RTX 4090:
        // two drafts stayed from two requests and serve 3.5 % slower than four, DECISIONS 355).
        const std::int32_t before = depths.empty() ? deepest : depths.back();
        if (depth != 0 && before != depth && before <= cap && streams != started) {
            const std::vector<double> kept = gains_under(before, streams);
            if (!kept.empty() && (kept.front() > 1 || served.front() <= 1) &&
                served.front() <= kept.front() * kDepthTie &&
                mean_log(served) <= mean_log(kept) + std::log(kDepthTie)) {
                depth  = before;
                served = kept;
            }
        }
        if (depth == 0) { break; }
        depths.push_back(depth);
        ln.push_back(std::log(served.front()));
    }
    if (asked > 1) { depths.resize(last_drafted(ln, asked)); }
    depths.push_back(0);
    return banded_load(depths);
}

} // namespace

std::vector<LoadBound> facts_load(const Profile& p) {
    // The choices the table bounds are those the Engine runs: the served ones where the profile
    // has them (engine_choices: the Engine cannot run its own). The fit fallback is not among
    // them: it runs only where the default does not fit, as every choice of a profile of its own
    // (product::served_fit_fallback), which derives its own table; so a fallback that loses at a
    // depth does not keep the default from it.
    const ServedChoices runs = engine_runs(p);
    std::vector<LoadEntry> entries;
    for (const auto& [c, thinking] :
         {std::pair<const Choice*, std::optional<bool>>{&runs.overall, std::nullopt},
          std::pair<const Choice*, std::optional<bool>>{&runs.thinking, true},
          std::pair<const Choice*, std::optional<bool>>{&runs.non_thinking, false}}) {
        if (c->config.enabled()) { entries.push_back({c, thinking, true}); }
    }
    return load_over(p, entries);
}

std::optional<std::vector<LoadBound>> facts_load_one(const Profile& p, const Choice& runs,
                                                     bool thinking) {
    if (!runs.config.enabled()) { return std::nullopt; }
    // The groups of sections the server's requests decode: the answer (math, code, prose), and
    // the thinking section where the server thinks.
    std::vector<LoadEntry> entries;
    for (const bool group : {true, false}) {
        if (group && !thinking) { continue; }
        if (measured_gain(p, runs.config, group)) { entries.push_back({&runs, group, false}); }
    }
    if (entries.empty()) { return std::nullopt; }
    return load_over(p, entries);
}

Profile runnable_of(const Profile& profile, const RoundFacts& facts) {
    Profile runnable = profile;
    const auto keep  = [&](Choice& c) {
        if (c.config.enabled() && !facts.drafters.contains(mode_name(c.config.mode))) {
            c.config = SpecConfig{};
        }
    };
    for (Choice* c : {&runnable.overall, &runnable.thinking, &runnable.non_thinking}) { keep(*c); }
    if (runnable.served) {
        for (Choice* c : {&runnable.served->overall, &runnable.served->thinking,
                          &runnable.served->non_thinking}) {
            keep(*c);
        }
    }
    return runnable;
}

void price_load(Profile& profile, const RoundFacts& facts, const CardRates& card,
                const ProposalRows* rows) {
    // Only the choices whose drafter the facts hold: one whose drafter is missing (an unreadable
    // sidecar) is not served (product served_of), so it bounds nothing; priced, it would find no
    // scale and make the table plain for the choices that run (Codex on #1319).
    Profile runnable         = runnable_of(profile, facts);
    const ServedChoices runs = engine_runs(runnable);
    if (!runs.overall.config.enabled() && !runs.thinking.config.enabled() &&
        !runs.non_thinking.config.enabled()) {
        // No choice the Engine runs has its drafter's facts: nothing to price (an empty table
        // would bound nothing; no scales left from an earlier price).
        profile.joint_scale.clear();
        profile.round_price_one.clear();
        profile.side_price.clear();
        profile.copy_price.clear();
        profile.next_draft.clear();
        profile.stopped_price.clear();
        profile.plain_step_scale.clear();
        set_unpriced_load(profile);
        return;
    }
    price_joint(runnable, StepPrices(facts, card), rows, profile.proposal_rows);
    profile.load             = facts_load(runnable); // before its scales move out
    profile.joint_scale      = std::move(runnable.joint_scale);
    profile.round_price_one  = std::move(runnable.round_price_one);
    profile.side_price       = std::move(runnable.side_price);
    profile.copy_price       = std::move(runnable.copy_price);
    profile.next_draft       = std::move(runnable.next_draft);
    profile.stopped_price    = std::move(runnable.stopped_price);
    profile.plain_step_scale = std::move(runnable.plain_step_scale);
    profile.load_basis       = "facts";
}

bool depths_over_loads(Profile& p, const EngineSupport& support) {
    const std::vector<std::uint32_t> loads = server_loads(p.start_streams);
    if (loads.size() < 2 || p.joint_scale.empty()) { return false; }
    const auto choose = [&](Choice& c, std::optional<bool> sections) {
        struct Depth {
            SpecConfig config;
            double one                                   = 0; // its gain at one request
            const std::map<std::int32_t, double>* scales = nullptr;
        };
        std::map<std::int32_t, Depth> depths;
        for (const Measurement& m : p.measurements) {
            SpecConfig config = c.config;
            config.k          = m.config.k;
            if (!(m.config == config) || depths.contains(config.k) || !support.runs(config)) {
                continue;
            }
            const auto scales = p.joint_scale.find(config.label());
            const auto gain   = measured_gain(p, config, sections);
            if (scales == p.joint_scale.end() || !gain) { continue; }
            depths.emplace(config.k, Depth{config, *gain, &scales->second});
        }
        if (depths.size() < 2 || !depths.contains(c.config.k)) { return false; }
        // ln of a depth's speed over plain decode's; at a load the best depth up to it, or plain.
        std::vector<const Depth*> order;
        std::vector<OverLoads> speeds;
        std::vector<double> best(loads.size(), 0.0);
        std::size_t stands = 0;
        for (const auto& [k, depth] : depths) {
            if (k == c.config.k) { stands = order.size(); }
            OverLoads speed;
            for (std::size_t i = 0; i < loads.size(); ++i) {
                double here = std::log(depth.one);
                if (loads[i] > 1) {
                    const auto scale = depth.scales->find(static_cast<std::int32_t>(loads[i]));
                    if (scale != depth.scales->end() && scale->second > 0) {
                        best[i] = std::max(best[i], here + std::log(scale->second));
                    }
                    here = best[i];
                }
                speed.mean += load_weight(loads, i) * here;
                speed.asked = here;
            }
            order.push_back(&depth);
            speeds.push_back(speed);
        }
        const std::size_t first = first_over_loads(speeds, stands);
        if (first == stands) { return false; }
        const auto measured = measured_choice(p, order[first]->config);
        if (!measured) { return false; }
        c.config                 = order[first]->config;
        c.tok_s                  = c.plain_tok_s * order[first]->one;
        c.tokens_per_round       = measured->tokens_per_round;
        c.acceptance             = measured->acceptance;
        c.floor_tokens_per_round = measured->floor_tokens_per_round;
        return true;
    };
    bool changed   = false;
    const auto all = [&](Choice& overall, Choice& thinking, Choice& non_thinking) {
        for (const auto& [c, sections] :
             {std::pair<Choice*, std::optional<bool>>{&overall, std::nullopt},
              std::pair<Choice*, std::optional<bool>>{&thinking, true},
              std::pair<Choice*, std::optional<bool>>{&non_thinking, false}}) {
            if (c->config.enabled() && support.runs(c->config)) {
                changed = choose(*c, sections) || changed;
            }
        }
    };
    all(p.overall, p.thinking, p.non_thinking);
    if (p.served) { all(p.served->overall, p.served->thinking, p.served->non_thinking); }
    return changed;
}

Profile profile_for_target(const std::vector<const MeasuredPair*>& measured,
                           const SelectOptions& options, const GpuKey* gpu, std::string* note) {
    // The records in an order of their own (GPU class id, then content): the registry's order
    // never decides which card's measurement is taken.
    const std::vector<const MeasuredPair*> ordered = in_content_order(measured);
    std::vector<const MeasuredPair*> current;
    for (const auto* pair : ordered) {
        if (pair_current(*pair)) { current.push_back(pair); }
    }
    if (current.empty()) {
        return ordered.empty() ? Profile{} : not_current(*ordered.front());
    }
    MeasuredPair all         = pooled(current);
    const ProposalRows* rows = options.proposal_rows ? &*options.proposal_rows : nullptr;
    drafted_through(all.tune, rows);
    const auto facts = facts_for(all, options);
    const auto card  = gpu != nullptr ? card_rates(*gpu) : CardRates{};
    const bool columns =
        chooses_columns(options.served ? &*options.served : nullptr,
                        gpu != nullptr ? gpu->activations : kDefaultActivationMode);
    if (facts && card.known()) {
        const StepPrices prices(*facts, card);
        if (const StepSeconds steps = priced_steps(all.tune, prices, rows); steps.known()) {
            Profile p =
                chosen_at(all, steps, options, columns,
                          options.served && options.served->stops_chains && gpu->stop_chains);
            price_joint(p, prices, rows, all.tune.proposal_rows);
            p.load       = facts_load(p);
            p.load_basis = "facts";
            if (note != nullptr) {
                char step[32];
                std::snprintf(step, sizeof step, "%.2f", steps.plain * 1e3);
                *note = "a plain step priced " + std::string(step) +
                        " ms and its rounds from the weights read on this card; load bounds " +
                        load_label(p.load);
            }
            return p;
        }
    }
    // Nothing prices a step here: the rounds the lab's cards measured, in plain steps.
    const std::vector<const MeasuredPair*> cards = one_per_card(current);
    if (note != nullptr) {
        *note = "rounds: the median of " + std::to_string(cards.size()) + " lab card(s) (" +
                (gpu == nullptr  ? "no card rates"
                 : !facts        ? "no round facts for this target"
                 : !card.known() ? "no facts for this card"
                                 : "no price of its matrices on this card") +
                ")";
    }
    Profile p        = chosen_at(all, measured_steps(cards, rows), options, columns);
    p.in_plain_steps = true;
    set_unpriced_load(p);
    return p;
}

std::vector<const MeasuredPair*> pair_group(const std::vector<MeasuredPair>& pairs,
                                            std::string_view engine, std::string_view kind,
                                            double target_bits, std::string_view drafter,
                                            std::size_t least_cards) {
    const Mode mode = mode_of_kind(kind);
    std::vector<const MeasuredPair*> eligible;
    for (const auto& pair : pairs) {
        if (pair.engine != engine) { continue; }
        // That drafter kind, not another of its mode (MTP layers, Gemma's assistant and
        // Nemotron's MTP block all propose as MTP).
        const bool kind_of = std::any_of(pair.tune.drafters.begin(), pair.tune.drafters.end(),
                                         [&](const DrafterRecord& d) { return d.kind == kind; });
        const bool drafts  = std::any_of(
            pair.tune.measurements.begin(), pair.tune.measurements.end(),
            [&](const Measurement& m) { return m.config.mode == mode; });
        if (kind_of && drafts) { eligible.push_back(&pair); }
    }
    // In content order (in_content_order): which of one card's records of a target stands (the
    // first in that order), and the group's order, never depend on the registry's.
    // Records naming their board first: a record naming none matches every board of its class,
    // so taken first it would hide each named board's own record (Codex).
    std::vector<const MeasuredPair*> ordered = in_content_order(std::move(eligible));
    std::stable_partition(ordered.begin(), ordered.end(),
                          [](const MeasuredPair* p) { return p->lab_board != 0; });
    // One card's record of a target once: a card is its class and board (a record naming no board
    // is its class's card, as pool_cards pools them).
    const auto of = [&](const auto& taken) {
        std::vector<const MeasuredPair*> out;
        for (const auto* pair : ordered) {
            if (!taken(*pair)) { continue; }
            const bool again = std::any_of(out.begin(), out.end(), [&](const MeasuredPair* p) {
                return p->target == pair->target && p->tune.key.gpu == pair->tune.key.gpu &&
                       p->generation == pair->generation &&
                       (p->lab_board == 0 || pair->lab_board == 0 || card_of(*p) == card_of(*pair));
            });
            if (!again) { out.push_back(pair); }
        }
        if (card_count(out) < least_cards) { out.clear(); }
        return out;
    };
    // The pairs that drafted with the very drafter asked for before those of its kind, the target's
    // bit class before any.
    const auto same_drafter = [&](const MeasuredPair& p) {
        const auto at = p.drafters.find(std::string(kind));
        return !drafter.empty() && at != p.drafters.end() &&
               ascii_lower(HubRevision::parse(at->second).repo) ==
                   ascii_lower(HubRevision::parse(drafter).repo);
    };
    const auto same_class = [&](const MeasuredPair& p) {
        return (p.target_bits < 4) == (target_bits < 4);
    };
    for (const bool drafter_too : {true, false}) {
        for (const bool class_too : {true, false}) {
            if (drafter_too && drafter.empty()) { continue; }
            auto group = of([&](const MeasuredPair& p) {
                return pair_current(p) && (!drafter_too || same_drafter(p)) &&
                       (!class_too || same_class(p));
            });
            if (!group.empty()) { return group; }
        }
    }
    return {};
}

namespace {

// A group's pair with its measurements by (label, family).
struct GroupMember {
    const MeasuredPair* pair;
    Sums table;
};

// How a label does over a group: the pairs that measured it over these sections and the mean of
// their gains at a fine-tune's acceptance (Over::fine_tune_speed); nullopt when fewer than
// `least_cards` cards measured it.
struct LabelGain {
    double gain = 0;
    std::vector<Over> each;
};

std::optional<LabelGain> label_gain(const std::vector<GroupMember>& members,
                                    const std::string& label,
                                    const std::vector<std::string>& families,
                                    std::size_t least_cards, double thinking) {
    LabelGain out;
    std::vector<const MeasuredPair*> measured;
    for (const auto& m : members) {
        if (const auto o = over(m.table, label, families, thinking)) {
            out.each.push_back(*o);
            out.gain += o->fine_tune_speed;
            measured.push_back(m.pair);
        }
    }
    if (card_count(measured) < least_cards) { return std::nullopt; }
    out.gain /= double(out.each.size());
    return out;
}

} // namespace

std::optional<Profile> profile_for_group(const std::vector<const MeasuredPair*>& group,
                                         std::string_view kind, const EngineSupport* support,
                                         const StepPrices* prices, const ProposalRows* head_rows,
                                         double thinking) {
    if (group.empty()) { return std::nullopt; }
    const Mode mode    = mode_of_kind(kind);
    const bool columns = prices != nullptr && chooses_columns(support, prices->activations());
    // Two cards tell a card's own trait of a round's time from the group's; a priced round has
    // none.
    const std::size_t least_cards = prices != nullptr ? 1 : kGroupCards;
    std::vector<GroupMember> members;
    for (const auto* pair : group) {
        MeasuredPair at = *pair;
        drafted_through(at.tune, head_rows);
        at.tune.draft_columns = columns;
        at.tune.thinking_share = thinking;
        if (prices != nullptr) { set_steps(at.tune, priced_steps(at.tune, *prices, head_rows)); }
        members.push_back({pair, sums(at)});
    }

    Profile out;
    out.key.engine    = kSpecEngineVersion;
    out.draft_columns = columns;
    out.thinking_share = thinking;
    for (const auto* pair : group) {
        for (const auto& d : pair->tune.drafters) {
            if (d.kind == kind && out.drafters.empty()) {
                DrafterRecord r = d;
                r.status        = "preliminary";
                r.reason        = "no measurement of this pair: the group of " +
                           std::to_string(group.size()) + " measured pairs";
                out.drafters.push_back(std::move(r));
            }
        }
    }
    const std::string drafter = out.drafters.empty() ? std::string(kind) : out.drafters[0].name;

    for (const auto& d : defaults()) {
        Choice& choice = out.*(d.choice);
        choice         = plain_choice();
        // The labels of this kind any pair measured over these sections, up to kPortableDepth where
        // nothing prices their rounds.
        std::set<std::string> labels;
        for (const auto& m : members) {
            for (const auto& [key, sum] : m.table) {
                const auto config = SpecConfig::parse(key.first);
                if (config.mode == mode && (prices != nullptr || config.k <= kPortableDepth) &&
                    (support == nullptr || support->runs(config))) {
                    labels.insert(key.first);
                }
            }
        }
        // The label a target nobody measured gains most with even when its acceptance is a
        // fine-tune's (label_gain): no plain decode for want of a label every pair measured, or
        // for the group's weakest pair (DECISIONS 49).
        std::string chosen;
        LabelGain best;
        for (const auto& label : labels) {
            if (auto g = label_gain(members, label, d.families, least_cards, thinking);
                g && g->gain > best.gain) {
                chosen = label;
                best   = std::move(*g);
            }
        }
        if (chosen.empty() || best.gain < kPreliminaryGain) { continue; }
        double tokens = 0, acceptance = 0, floor = 0;
        for (const auto& o : best.each) {
            tokens += o.tokens_per_round / double(best.each.size());
            acceptance += o.acceptance / double(best.each.size());
            floor = std::max(floor, o.floor);
        }
        choice.config                 = SpecConfig::parse(chosen);
        choice.drafter                = drafter;
        choice.tok_s                  = best.gain; // over plain decode's 1, at a fine-tune's acceptance
        choice.tokens_per_round       = tokens;
        choice.acceptance             = acceptance;
        choice.floor_tokens_per_round = floor;
    }
    set_unpriced_load(out); // the start prices it from the artifact's facts (price_load)
    return out;
}

double label_bits(std::string_view label) { return quant_label_bits(label).value_or(16); }

std::string artifact_quant(const std::filesystem::path& artifact) {
    const artifact::Reader reader(artifact);
    return reader.directory().provenance.value("quant", std::string());
}

std::optional<Mode> drafter_kind_mode(std::string_view kind) {
    try {
        return mode_of_kind(kind);
    } catch (const std::invalid_argument&) { return std::nullopt; }
}

namespace {

// A pair's target_repo, "org/name@commit QUANT": its repository revision and its quantization.
std::string_view repo_revision_of(const MeasuredPair& pair) {
    return std::string_view(pair.target_repo).substr(0, pair.target_repo.find(' '));
}
std::string quant_of(const MeasuredPair& pair) {
    const auto space = pair.target_repo.rfind(' ');
    return space == std::string::npos ? pair.target_repo : pair.target_repo.substr(space + 1);
}

// What pair_choice is asked: the target, its engine family and bit class, the drafters it carries
// (their kinds and modes, and the identity of each one attached).
struct PairQuery {
    std::string_view target, engine;
    const std::vector<std::string>& kinds;
    double target_bits;
    const std::map<std::string, std::string>& attached;
    std::set<Mode> modes;
};

// Whether the pair's record of `kind` is one of the drafter `id` (repo@revision): it was measured
// with it, or answers for it (MeasuredPair::answers_for). nullopt: the pair names no drafter of the
// kind (built into the target, or not recorded).
std::optional<bool> records_drafter(const MeasuredPair& pair, const std::string& kind,
                                    std::string_view id) {
    const auto measured = pair.drafters.find(kind);
    if (measured == pair.drafters.end()) { return std::nullopt; }
    const HubRevision asked = HubRevision::parse(id);
    if (HubRevision::parse(measured->second).same_as(asked)) { return true; }
    const auto stands = pair.answers_for.find(kind);
    return stands != pair.answers_for.end() && HubRevision::parse(stands->second).same_as(asked);
}

// A pair's measurements over the drafters the query's target carries only: nullopt where another
// engine measured it, or other drafters only.
std::optional<MeasuredPair> carried_of(const MeasuredPair& pair, const PairQuery& query) {
    if (!pair_current(pair)) { return std::nullopt; }
    MeasuredPair p = pair;
    // A kind measured with another drafter than the one attached: not measured for it.
    std::set<Mode> carried = query.modes;
    for (const auto& [kind, id] : query.attached) {
        if (records_drafter(p, kind, id).value_or(true)) { continue; }
        if (const auto mode = drafter_kind_mode(kind)) { carried.erase(*mode); }
    }
    std::erase_if(p.tune.measurements, [&](const Measurement& m) {
        return m.config.enabled() && !carried.contains(m.config.mode);
    });
    std::erase_if(p.tune.drafters, [&](const DrafterRecord& d) {
        return std::find(query.kinds.begin(), query.kinds.end(), d.kind) == query.kinds.end();
    });
    if (std::none_of(p.tune.measurements.begin(), p.tune.measurements.end(),
                     [](const Measurement& m) { return m.config.enabled(); })) {
        return std::nullopt;
    }
    return p;
}

// One card's tunes (spec-tune measures one drafter at a time) are one measurement of the pair:
// their runs pooled, so its choice weighs every drafter the card measured. A load table or fit
// fallback is the one drafter's it was measured with: kept only when the tunes agree. Records of
// two different cards of one class (both named; boards of the same facts are one card, card_of) are
// two cards: each card's rates price its own rounds; a record naming none joins its class's first
// card. The records are pooled in content order (in_content_order): the pooled measurements (summed
// in that order), drafters and target fields, each mode's round facts (the first record in that
// order that has them) and the order of the cards (GPU class id) never depend on the registry's
// order.
std::vector<MeasuredPair> pool_cards(std::vector<MeasuredPair> records) {
    std::vector<const MeasuredPair*> order;
    for (const auto& r : records) { order.push_back(&r); }
    std::vector<MeasuredPair> measured;
    for (const auto* r : in_content_order(std::move(order))) { measured.push_back(*r); }
    std::vector<MeasuredPair> cards;
    for (auto& p : measured) {
        const auto same = std::find_if(cards.begin(), cards.end(), [&](const MeasuredPair& c) {
            return c.tune.key.gpu == p.tune.key.gpu && c.generation == p.generation &&
                   (c.lab_board == 0 || p.lab_board == 0 || card_of(c) == card_of(p));
        });
        if (same == cards.end()) {
            cards.push_back(std::move(p));
            continue;
        }
        Profile& into = same->tune;
        into.measurements.insert(into.measurements.end(), p.tune.measurements.begin(),
                                 p.tune.measurements.end());
        for (const auto& d : p.tune.drafters) {
            const auto known = std::find_if(into.drafters.begin(), into.drafters.end(),
                                            [&](const DrafterRecord& r) { return r.name == d.name; });
            if (known == into.drafters.end()) { into.drafters.push_back(d); }
        }
        // Each record's facts price its own drafters' rounds: the pooled pair carries every mode's
        // (the same weights, so one target), whatever the records' order.
        if (p.round_facts) {
            if (!same->round_facts) {
                same->round_facts = p.round_facts;
            } else {
                for (const auto& [mode, d] : p.round_facts->drafters) {
                    same->round_facts->drafters.emplace(mode, d);
                }
            }
        }
        if (same->lab_board == 0) { same->lab_board = p.lab_board; }
        if (into.load != p.tune.load) { into.load.clear(); }
        if (!into.fit_fallback || !p.tune.fit_fallback ||
            into.fit_fallback->config != p.tune.fit_fallback->config) {
            into.fit_fallback.reset();
        }
    }
    return cards;
}

// The target's own measurements (carried_of each), one per card.
std::vector<MeasuredPair> own_cards(const std::vector<MeasuredPair>& pairs, const PairQuery& query) {
    std::vector<MeasuredPair> own;
    for (const auto& pair : pairs) {
        if (pair.target != query.target) { continue; }
        if (auto p = carried_of(pair, query)) { own.push_back(std::move(*p)); }
    }
    return pool_cards(std::move(own));
}

// The measured quantizations of the target's model (repo_model) nearest to it in bits per weight,
// each measured with a drafter the target carries (a nearer one measured with another drafter gives
// way to the next): their measurements one per card, and their names.
struct Siblings {
    std::vector<MeasuredPair> cards;
    std::set<std::string> names;
};

Siblings nearest_siblings(const std::vector<MeasuredPair>& pairs, const PairQuery& query,
                          std::string_view repo) {
    const std::string model = repo_model(repo);
    std::vector<std::pair<const MeasuredPair*, MeasuredPair>> carried;
    double nearest = std::numeric_limits<double>::infinity();
    for (const auto& pair : pairs) {
        if (model.empty() || pair.engine != query.engine || pair.target == query.target ||
            repo_model(pair.target_repo) != model) {
            continue;
        }
        if (auto p = carried_of(pair, query)) {
            nearest = std::min(nearest, std::abs(pair.target_bits - query.target_bits));
            carried.emplace_back(&pair, std::move(*p));
        }
    }
    Siblings out;
    std::vector<MeasuredPair> at_nearest;
    for (auto& [pair, p] : carried) {
        if (std::abs(pair->target_bits - query.target_bits) != nearest) { continue; }
        out.names.insert(pair->target_repo.substr(0, pair->target_repo.find('@')) + " " +
                         quant_of(*pair));
        at_nearest.push_back(std::move(p));
    }
    out.cards = pool_cards(std::move(at_nearest));
    return out;
}

// The round facts of the member of `repo` (the model asked for: another model's facts would price
// another size) nearest `bits` that records them (the lowest bits among equals).
std::optional<RoundFacts> nearest_facts_of(const std::vector<const MeasuredPair*>& group,
                                           double bits, std::string_view repo) {
    const MeasuredPair* best = nullptr;
    for (const auto* p : group) {
        if (!p->round_facts || repo.empty() || repo_model(p->target_repo) != repo_model(repo)) {
            continue;
        }
        if (best == nullptr ||
            std::abs(p->target_bits - bits) < std::abs(best->target_bits - bits) ||
            (std::abs(p->target_bits - bits) == std::abs(best->target_bits - bits) &&
             p->target_bits < best->target_bits)) {
            best = p;
        }
    }
    return best ? best->round_facts : std::nullopt;
}

// The facts a group's rounds are priced by for the target asked: its own file's (else those of the
// member of its repository nearest in bits), and beside them the drafter it does not store, of that
// member or of one that drafted with the very drafter attached.
std::optional<RoundFacts> group_facts(const std::vector<const MeasuredPair*>& group,
                                      const std::string& kind, const PairQuery& query,
                                      std::string_view repo, const SelectOptions& options) {
    std::optional<RoundFacts> facts = nearest_facts_of(group, query.target_bits, repo);
    if (options.facts) { facts = facts ? facts_beside(*options.facts, *facts) : *options.facts; }
    const auto attached = query.attached.find(kind);
    if (!facts || attached == query.attached.end()) { return facts; }
    for (const auto* pair : group) {
        if (pair->round_facts && records_drafter(*pair, kind, attached->second).value_or(false)) {
            return facts_beside(*facts, *pair->round_facts);
        }
    }
    return facts;
}

std::vector<const MeasuredPair*> pointers(const std::vector<MeasuredPair>& pairs) {
    std::vector<const MeasuredPair*> out;
    for (const auto& p : pairs) { out.push_back(&p); }
    return out;
}

} // namespace

std::optional<PairChoice> pair_choice(const std::vector<MeasuredPair>& pairs,
                                      std::string_view target, std::string_view engine,
                                      const std::vector<std::string>& kinds, double target_bits,
                                      const SelectOptions& options,
                                      const std::map<std::string, std::string>& attached,
                                      std::string_view repo, const GpuKey* gpu) {
    PairQuery query{.target = target, .engine = engine, .kinds = kinds,
                    .target_bits = target_bits, .attached = attached, .modes = {}};
    for (const auto& kind : kinds) {
        if (const auto mode = drafter_kind_mode(kind)) { query.modes.insert(*mode); }
    }
    // What the serving Engine of the family runs: the choices are selected over it (a pair's
    // fastest configuration may be one it does not run, its served choice then stands).
    // An engine family it does not know leaves the selection as asked.
    SelectOptions served = options;
    if (!served.served && engine_family_support(engine).any()) {
        served.served = engine_family_support(engine);
    }
    const EngineSupport* support = served.served ? &*served.served : nullptr;
    // How much of the start's chats is thinking weighs the sections of the mix (DECISIONS 346).
    std::string weighed;
    const ThinkingShare* share = thinking_share_of(options.model_type, engine);
    if (gpu != nullptr && !gpu->thinks) {
        served.thinking_share = 0;
        weighed = "chats do not think here, so the thinking section counts for nothing";
    } else if (gpu != nullptr && share != nullptr) {
        served.thinking_share = share->share;
        weighed = "chats taken to be " + std::to_string(std::lround(100 * share->share)) +
                  " % thinking (measured on " + std::string(share->measured_on) +
                  (share->own ? ")" : ", the nearest model measured)");
    }

    const auto priced = [&](const std::string& note) {
        return (note.empty() ? note : "; " + note) + (weighed.empty() ? weighed : "; " + weighed);
    };
    // 1. Its own measurements.
    if (const auto own = own_cards(pairs, query); !own.empty()) {
        std::string note;
        auto profile = profile_for_target(pointers(own), served, gpu, &note);
        return PairChoice{.profile = std::move(profile),
                          .basis   = "measured",
                          .source  = "registry pair " + own.front().target_repo + " (" +
                                    std::to_string(own.size()) + " lab card(s))" + priced(note),
                          .step  = PairStep::Own,
                          .facts = facts_for(pooled(pointers(own)), options)};
    }
    // 2. Not measured, but another quantization of the same model was, whoever stored it: the
    // nearest in bits. The weights are the same and quantized otherwise, so its drafters are
    // accepted alike (within 5 % from 2 to 8 bits a weight, DECISIONS 193) and its rounds are
    // priced from the file asked: no fine-tune's guard, which a fine-tune (another model) keeps
    // (step 3).
    if (const auto siblings = nearest_siblings(pairs, query, repo); !siblings.cards.empty()) {
        std::string named;
        for (const auto& n : siblings.names) { named += (named.empty() ? "" : ", ") + n; }
        std::string note;
        auto profile = profile_for_target(pointers(siblings.cards), served, gpu, &note);
        return PairChoice{.profile = std::move(profile),
                          .basis   = "preliminary",
                          .source  = "registry sibling " + named + " (" +
                                    std::to_string(siblings.cards.size()) +
                                    " lab card(s); these weights not measured)" + priced(note),
                          .step  = PairStep::Sibling,
                          .facts = facts_for(pooled(pointers(siblings.cards)), options)};
    }
    // 3. Nobody measured it: the group of each kind it carries, the fastest overall.
    std::optional<PairChoice> best;
    for (const auto& kind : kinds) {
        if (!drafter_kind_mode(kind)) { continue; }
        const auto named   = attached.find(kind);
        const auto drafter = named == attached.end() ? std::string_view() : named->second;
        // Its rounds at this file's weights on this card, where they are priced: a group of one
        // card's records then, else of two cards' or more.
        auto group = pair_group(pairs, engine, kind, target_bits, drafter, 1);
        auto facts = group_facts(group, kind, query, repo, options);
        std::optional<StepPrices> prices;
        if (facts && gpu != nullptr &&
            facts->drafters.contains(mode_name(*drafter_kind_mode(kind)))) {
            prices.emplace(*facts, card_rates(*gpu));
            if (!prices->known()) { prices.reset(); }
        }
        if (!prices) {
            group = pair_group(pairs, engine, kind, target_bits, drafter);
            facts = group_facts(group, kind, query, repo, options);
        }
        auto profile = profile_for_group(group, kind, support, prices ? &*prices : nullptr,
                                         options.proposal_rows ? &*options.proposal_rows : nullptr,
                                         served.thinking_share.value_or(kCorpusThinking));
        if (!profile) { continue; }
        if (!best || profile->overall.speedup() > best->profile.overall.speedup()) {
            best = PairChoice{.profile = std::move(*profile),
                              .basis   = "preliminary",
                              .source  = "registry group " + std::string(engine) + " + " + kind +
                                        " (" + std::to_string(group.size()) +
                                        " measured pairs; this one not measured)" + priced({}),
                              .step  = PairStep::Group,
                              .facts = std::move(facts)};
        }
    }
    return best;
}

std::vector<LoadExamRow> load_exam(const Registry& registry) {
    // A GPU class's lab board, from the pairs' lab cards ("ad102:128sm" and "ad102").
    std::map<std::string, std::uint32_t> boards;
    for (const auto& pair : registry.pairs()) {
        if (pair.lab_board == 0) { continue; }
        const auto& key = pair.tune.key.gpu;
        boards.emplace(key, pair.lab_board);
        boards.emplace(key.substr(0, key.find(':')), pair.lab_board);
    }
    const auto repo_of = [](std::string_view r) { return std::string(r.substr(0, r.find('@'))); };
    std::vector<LoadExamRow> out;
    for (const auto& model : registry.models()) {
        for (const auto& published : model.profiles) {
            if (!published.contains("load")) { continue; }
            LoadExamRow row;
            row.gpu = published.value("gpu_class", std::string());
            Profile measured;
            try {
                measured = profile_from_published(published);
            } catch (const std::exception& e) {
                row.skipped = std::string("does not parse: ") + e.what();
                out.push_back(row);
                continue;
            }
            row.config   = measured.overall.config.label();
            row.gain     = measured.overall.speedup();
            row.measured = measured.load;
            std::vector<std::string> repos;
            for (const auto& r : published.value("applies_to", nlohmann::json::array())) {
                if (r.is_string()) { repos.push_back(r.get<std::string>()); }
            }
            if (repos.empty()) { repos = model.repos; }
            row.target_repo  = model.id + " " + (repos.empty() ? std::string() : repos.front());
            const auto board = boards.find(row.gpu);
            const CardRates card =
                board != boards.end() ? card_rates_of_board(board->second) : CardRates{};
            if (!card.known()) {
                row.skipped = "no lab board of this class";
                out.push_back(row);
                continue;
            }
            const std::string mode    = measured.overall.config.enabled()
                                            ? mode_name(measured.overall.config.mode)
                                            : std::string();
            const MeasuredPair* facts = nullptr;
            for (const auto& pair : registry.pairs()) {
                if (!pair.round_facts || mode.empty() ||
                    !pair.round_facts->drafters.contains(mode) ||
                    std::find(repos.begin(), repos.end(), repo_of(pair.target_repo)) ==
                        repos.end()) {
                    continue;
                }
                const bool here = pair.tune.key.gpu.starts_with(row.gpu);
                if (facts == nullptr || (here && !facts->tune.key.gpu.starts_with(row.gpu))) {
                    facts = &pair;
                }
            }
            if (facts == nullptr) {
                row.skipped = "no registry pair of its weights and drafter has round facts";
                out.push_back(row);
                continue;
            }
            Profile priced = measured;
            price_load(priced, *facts->round_facts, card, nullptr);
            row.target_bits = facts->target_bits;
            row.priced      = priced.load;
            out.push_back(row);
        }
    }
    return out;
}

} // namespace ninferno::spec
