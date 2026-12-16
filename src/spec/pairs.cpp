#include "spec/pairs.h"

#include "artifact/reader.h"
#include "core/ascii.h"
#include "core/hub_revision.h"
#include "core/machine_facts.h"
#include "core/quant_label.h"
#include "spec/engine_support.h"
#include "spec/registry.h"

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
                         const std::vector<std::string>& families) {
    double cost = 0, plain_cost = 0, rounds = 0, drafted = 0, accepted = 0;
    double fine_tune_cost = 0, round_cost = 0, weight = 0;
    for (const auto& f : families) {
        const auto m = table.find({label, f});
        const auto p = table.find({"plain", f});
        if (m == table.end() || p == table.end() || m->second.tokens <= 0 ||
            p->second.tokens <= 0) {
            return std::nullopt;
        }
        const double w            = section_weight(f);
        const double section_cost = m->second.seconds / m->second.tokens;
        cost += w * section_cost;
        // The section's rounds cost the seconds measured and yield, a draft accepted at
        // kFineTuneAcceptance of its rate, rounds + kFineTuneAcceptance x accepted tokens.
        fine_tune_cost +=
            w * (m->second.rounds > 0 ? m->second.seconds / (m->second.rounds +
                                                             kFineTuneAcceptance * m->second.accepted)
                                      : section_cost);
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

std::map<std::string, double> round_costs(const Profile& tune);

// Each round of the measurements priced at `estimate` (by configuration label, plain decode steps
// a round): its seconds become its rounds x that price x plain decode's seconds a token in its
// section; its tokens (E) stay measured. A configuration the estimate does not price, or a section
// plain decode did not measure, is left out. The fit fallback scales by the estimate over the lab
// card's own price.
void price_by_facts(Profile& p, const RoundCostEstimate& estimate) {
    std::map<std::string, std::pair<double, double>> plain; // by section: seconds, tokens
    for (const auto& m : p.measurements) {
        if (!m.config.enabled() && m.tokens > 0) {
            plain[m.family].first += m.seconds;
            plain[m.family].second += double(m.tokens);
        }
    }
    const auto measured = round_costs(p);
    std::erase_if(p.measurements, [&](const Measurement& m) {
        if (!m.config.enabled()) { return false; }
        const auto s = plain.find(m.family);
        return m.rounds <= 0 || !estimate.cost.contains(m.config.label()) || s == plain.end() ||
               s->second.first <= 0;
    });
    for (auto& m : p.measurements) {
        if (!m.config.enabled()) { continue; }
        const auto& s = plain.at(m.family);
        m.seconds = double(m.rounds) * estimate.cost.at(m.config.label()) * s.first / s.second;
    }
    if (p.fit_fallback && p.fit_fallback->config.enabled()) {
        const auto label = p.fit_fallback->config.label();
        const auto e     = estimate.cost.find(label);
        const auto lab   = measured.find(label);
        if (e != estimate.cost.end() && lab != measured.end() && lab->second > 0) {
            const double r = e->second / lab->second;
            p.fit_fallback->tok_s /= r;
            p.fit_fallback->floor_tokens_per_round *= r;
        } else {
            p.fit_fallback.reset();
        }
    }
}

std::map<std::string, std::vector<RoundLaunches>> round_launches(const Profile& tune);

// The price of the requests' joint verify (#303), on `lab` rates for a profile at home: for every
// configuration a choice can name and every depth up to it, R_1 / R_C at C = 2..kPricedStreams
// streams (a plain step of C rows within the measured rows) where the round cost prices it
// (load_gain at a gain of 1: a verify of up to kVerifyColumnRows rows at its tiles' rows,
// joint_round_cost), on the lab board's rates and
// the lab artifact's draft head (the one the load table was measured on). Nothing without the
// pair's facts or the board's rates. The configurations are the three choices, the served and
// portable ones, the fit fallback and every measured one: a later reselection (the plan's per-mode
// drafter axis, an engine that runs only the served choices) picks among these, and a choice the
// table does not price keeps the one-request gain as a ceiling at concurrency. The load table's
// depths are among these: a bound runs that depth. `pair` is the record the profile was selected
// on, or the asking card's own record (generation_median).
//
// On another card (`head_rows` the artifact's proposal head there, as round_cost_estimate takes
// it) the same function at that card's rates: the table the load bound is derived from
// (facts_load).
//
// A pair's round on another card is priced by the bytes (price_by_facts) and then raised by the
// lab card's measured excess over its bytes (round_cost_estimate: cost *= excess), while R_1 / R_C
// here is the bytes' ratio alone. Their product is the joint verify's gain only if that excess
// scales R_1 and R_C alike (a share of every round's cost, which cancels in the ratio). If it is a
// fixed cost per round (launches, a sync) it weighs more on the one-stream round than on a joint
// one of the same launches, R_1 / R_C is then too low and the table errs towards plain decode (the
// launch term of round_launches is added to both where counted, which is the part of it known).
void price_joint(Profile& p, const RoundFacts& facts, const Profile& tune,
                 const CardRates& lab_rates, const ProposalRows* head_rows) {
    // Past 8 verify rows the target's own linears at the analyzer's price on this board (#1526),
    // from the facts priced here, unless the caller gave the curve.
    CardRates lab = lab_rates;
    if (!lab.verify) { lab.verify = verify_linears(facts.target, lab); }
    p.joint_scale.clear();
    p.round_price_one.clear();
    p.plain_step_scale.clear();
    if (!lab.known()) { return; }
    // A plain step of C streams over one stream's, on the same rates: the weights read once, the
    // rows' compute C times, and the launches of a plain step (its kernels pooled over the tune's
    // plain decode, where counted and `lab` has a launch time) alike at any C. The KV and attention
    // bytes, which grow with C, are left out as in R_C, so the price errs low at more streams.
    double step_kernels = 0, steps = 0;
    for (const Measurement& m : tune.measurements) {
        if (!m.config.enabled() && m.graph_kernels > 0 && m.graph_rounds > 0) {
            step_kernels += double(m.graph_kernels);
            steps += double(m.graph_rounds);
        }
    }
    const double step_launch =
        steps > 0 && lab.launch_bytes() > 0 ? lab.launch_bytes() * step_kernels / steps : 0.0;
    const double one_step = plain_step_cost(facts, lab.kappa(), 1) + step_launch;
    for (std::int32_t streams = 2; one_step > 0 && streams <= kPricedStreams; ++streams) {
        p.plain_step_scale[streams] =
            (plain_step_cost(facts, lab.kappa(), streams, lab.generation) + step_launch) / one_step;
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
    const auto launches = round_launches(tune);
    for (SpecConfig config : configs) {
        const ProposalRows rows    = head_rows != nullptr   ? *head_rows
                                     : config.proposal_head ? tune.proposal_rows
                                                            : ProposalRows{};
        const std::int32_t deepest = config.k;
        for (std::int32_t k = 1; k <= deepest; ++k) {
            config.k = k;
            // The kernels a round's graphs launch are one round's whatever the streams (a joint
            // verify is wider, not longer in launches), so both R_1 and R_C carry the same launch
            // term, priced as round_cost_estimate prices them: a configuration's round is its
            // sections' rounds averaged, each with its own counts (a depth the lab did not
            // count takes a deeper one's, below), so the scale is the averaged R_1 over the
            // averaged R_C, not the sections' ratios averaged. The launches count where `lab` (the
            // card both rounds are priced on) has a launch time, whatever the measuring card's:
            // round_cost_estimate needs both cards' because it raises the bytes by the measuring
            // card's measured excess, which holds the launches where that card has no launch time
            // (counting them again would count them twice); this ratio is of two rounds priced on
            // one card and carries no measured excess, so its launches are counted on that card or
            // not at all. A depth the tune did not count (it skipped the depth) takes the counts of
            // the shallowest deeper depth it counted, of the same mode and head: priced without
            // any, its round looked cheaper than the counted ones beside it by every launch, and
            // priced_gain made depth 1 a winner it is not (RTX 4070 Ti, gemma-4 12B: 2:1 ran
            // 21 % slower at C=2 than master's depth 3, #1486). The deeper depth's counts are an
            // upper bound (one draft pass fewer): its price errs high, towards the measured depth.
            auto counted = launches.find(config.label());
            for (SpecConfig deeper = config; counted == launches.end() && deeper.k < deepest;) {
                ++deeper.k;
                counted = launches.find(deeper.label());
            }
            const std::vector<RoundLaunches> sections =
                counted != launches.end() && lab.launch_bytes() > 0
                    ? counted->second
                    : std::vector<RoundLaunches>{RoundLaunches{}};
            auto& by_streams = p.joint_scale[config.label()];
            double one_price = 0; // R_1, the same at every stream count it is priced beside
            for (std::int32_t streams = 2; streams <= kPricedStreams; ++streams) {
                double one   = 0;
                double joint = 0;
                bool priced  = true;
                for (const RoundLaunches& section : sections) {
                    // load_gain holds the bounds of a priced joint round (the verify's rows, the
                    // drafter's pass); where it prices one, both rounds below are priced.
                    if (!load_gain(facts, config, lab.kappa(), 1.0, streams, rows,
                                   lab.launch_bytes(), section, lab.mma_tiles, lab.generation,
                                   lab.verify.get())) {
                        priced = false;
                        break;
                    }
                    one += *joint_round_cost(facts, config, lab.kappa(), rows, lab.launch_bytes(),
                                             section, 1, lab.mma_tiles, lab.generation,
                                             lab.verify.get());
                    joint += *joint_round_cost(facts, config, lab.kappa(), rows, lab.launch_bytes(),
                                               section, streams, lab.mma_tiles, lab.generation,
                                               lab.verify.get());
                }
                if (priced) {
                    by_streams[streams] = one / joint;
                    one_price           = one;
                }
            }
            if (by_streams.empty()) {
                p.joint_scale.erase(config.label());
            } else {
                p.round_price_one[config.label()] = one_price;
            }
        }
    }
}

// price_joint over a measured pair's record: its facts, its tune's launches and proposal head.
void price_joint(Profile& p, const MeasuredPair& pair, const CardRates& lab,
                 const ProposalRows* head_rows = nullptr) {
    if (!pair.round_facts) {
        p.joint_scale.clear();
        p.round_price_one.clear();
        p.plain_step_scale.clear();
        return;
    }
    price_joint(p, *pair.round_facts, pair.tune, lab, head_rows);
}

// select() over the pair's measurements: every depth and its load bounds at home, else the
// portable ones, each round's seconds scaled by `round_costs` (by configuration label: what a round
// costs on the card asked for over the measuring one), or priced by `facts` (price_by_facts). With
// costs given, a configuration without one is left out: its round's cost here is unknown, and at
// the measuring card's price it would look cheaper than the ones costed.
Profile selected(const MeasuredPair& pair, bool home, const SelectOptions& options,
                 const RoundCostRatios& round_costs = {},
                 const RoundCostEstimate* facts     = nullptr) {
    Profile p = pair.tune;
    if (facts != nullptr && facts->known) {
        price_by_facts(p, *facts);
    } else if (round_costs.known) {
        const auto cost = [&](const SpecConfig& c) {
            const auto r = round_costs.ratio.find(c.label());
            return r != round_costs.ratio.end() ? std::optional<double>{r->second} : std::nullopt;
        };
        std::erase_if(p.measurements,
                      [&](const Measurement& m) { return m.config.enabled() && !cost(m.config); });
        for (auto& m : p.measurements) {
            if (m.config.enabled()) { m.seconds *= *cost(m.config); }
        }
        if (p.fit_fallback && p.fit_fallback->config.enabled()) {
            if (const auto r = cost(p.fit_fallback->config)) {
                p.fit_fallback->tok_s /= *r;
                p.fit_fallback->floor_tokens_per_round *= *r;
            } else {
                p.fit_fallback.reset();
            }
        }
    }
    if (!home) {
        std::erase_if(p.measurements,
                      [](const Measurement& m) { return m.config.k > kPortableDepth; });
        set_unpriced_load(p); // priced for the asking card where facts exist (price_load)
        if (p.fit_fallback && p.fit_fallback->config.k > kPortableDepth) {
            p.fit_fallback.reset();
        }
    }
    p.served.reset();
    p.portable.reset();
    SelectOptions select_options    = options;
    select_options.portable_within = 0;
    select(p, select_options);
    if (home) {
        if (!p.load.empty()) { p.load_basis = "measured"; }
        price_joint(p, pair, card_rates_of_board(pair.lab_board));
    }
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
    return pair_current(pair) ? selected(pair, false, options) : not_current(pair);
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
    return round_costs(profile);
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

// Per configuration label, the median over `pairs` of each one's round cost (round_costs; an even
// count: the mean of the middle two).
std::map<std::string, double> median_round_costs(const std::vector<const MeasuredPair*>& pairs) {
    std::map<std::string, std::vector<double>> each;
    for (const auto* pair : pairs) {
        for (const auto& [label, cost] : round_costs(pair->tune)) { each[label].push_back(cost); }
    }
    std::map<std::string, double> out;
    for (auto& [label, v] : each) {
        std::sort(v.begin(), v.end());
        const std::size_t n = v.size();
        out[label]          = n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
    }
    return out;
}

// What scales `base`'s rounds to `wanted` costs, by configuration label (selected() leaves out a
// configuration without one).
RoundCostRatios ratios_to(const MeasuredPair& base, const std::map<std::string, double>& wanted) {
    RoundCostRatios out;
    const auto have = round_costs(base.tune);
    for (const auto& [label, cost] : wanted) {
        if (const auto h = have.find(label); h != have.end() && h->second > 0) {
            out.ratio[label] = cost / h->second;
        }
    }
    out.known = !out.ratio.empty();
    return out;
}

// The record whose rounds carry `costs`: the one that measured the most of its configurations
// (a configuration the base did not measure would be left out), then `preferred` (the card's own),
// then the first in `pairs`' order (by GPU class id).
const MeasuredPair& base_of(const std::vector<const MeasuredPair*>& pairs,
                            const std::map<std::string, double>& costs,
                            const MeasuredPair* preferred) {
    const auto covered = [&](const MeasuredPair* p) {
        const auto have = round_costs(p->tune);
        return std::count_if(costs.begin(), costs.end(),
                             [&](const auto& c) { return have.contains(c.first); });
    };
    const MeasuredPair* best = nullptr;
    long best_n              = -1;
    for (const auto* p : pairs) {
        const long n = static_cast<long>(covered(p));
        if (n > best_n || (n == best_n && p == preferred)) {
            best   = p;
            best_n = n;
        }
    }
    return *best;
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


// The kernels a round's graphs launched by configuration label (Measurement::graph_kernels over
// its rounds) and a plain step's (over plain decode's tokens), one entry per section that priced
// the label (plain decode timed and counted there), whatever its rounds: the estimate prices each
// section's round and averages those prices, as round_costs() averages the sections' measured
// costs (a mean of ratios, not the ratio of mean counts). A label without counts in such a section
// is left out.
std::map<std::string, std::vector<RoundLaunches>> round_launches(const Profile& tune) {
    using Pooled = std::pair<double, double>; // kernels, rounds or steps
    std::map<std::string, Pooled> steps;      // by section
    std::map<std::string, double> timed;      // plain decode's seconds by section
    std::map<std::pair<std::string, std::string>, Pooled> rounds; // by label and section
    for (const auto& m : tune.measurements) {
        if (!m.config.enabled() && m.tokens > 0) { timed[m.family] += m.seconds; }
        if (m.graph_kernels <= 0 || m.graph_rounds <= 0) { continue; }
        auto& r = m.config.enabled() ? rounds[{m.config.label(), m.family}] : steps[m.family];
        r.first += double(m.graph_kernels);
        r.second += double(m.graph_rounds);
    }
    std::map<std::string, std::vector<RoundLaunches>> out;
    for (const auto& [key, r] : rounds) {
        const auto s = steps.find(key.second);
        const auto t = timed.find(key.second);
        if (s == steps.end() || t == timed.end() || t->second <= 0) { continue; }
        out[key.first].push_back(RoundLaunches{.round = r.first / r.second,
                                               .step  = s->second.first / s->second.second});
    }
    return out;
}

// A generation's name for a source ("sm75" -> "turing"); the key itself when unnamed.
std::string generation_name(std::string_view generation) {
    static const std::map<std::string, std::string, std::less<>> names = {
        {"sm70", "volta"},  {"sm75", "turing"}, {"sm80", "ampere"},     {"sm86", "ampere"},
        {"sm87", "ampere"}, {"sm89", "ada"},    {"sm90", "hopper"},     {"sm100", "blackwell"},
        {"sm103", "blackwell"}, {"sm120", "blackwell"}, {"sm121", "blackwell"}};
    const auto it = names.find(generation);
    return it != names.end() ? it->second : std::string(generation);
}

} // namespace

// pairs.h.
bool stale_rounds(const Profile& tune) {
    std::map<std::tuple<Mode, bool, std::int32_t>, std::pair<double, double>> by; // kernels, rounds
    for (const auto& m : tune.measurements) {
        if (!m.config.enabled() || m.graph_kernels <= 0 || m.graph_rounds <= 0) { continue; }
        auto& k = by[{m.config.mode, m.config.proposal_head, m.config.k}];
        k.first += double(m.graph_kernels);
        k.second += double(m.graph_rounds);
    }
    std::optional<std::pair<Mode, bool>> group; // the mode and head of the depth before
    double before = 0;
    for (const auto& [key, k] : by) { // by mode, head, then depth
        const std::pair<Mode, bool> g{std::get<0>(key), std::get<1>(key)};
        const double per_round = k.first / k.second;
        if (group == g && per_round < before - 0.5) { return true; }
        group  = g;
        before = per_round;
    }
    return false;
}

RoundCostEstimate round_cost_estimate(const MeasuredPair& pair, const GpuKey& gpu,
                                      const ProposalRows* head_rows, bool own) {
    RoundCostEstimate out;
    if (!pair.round_facts) { return out; }
    const CardRates card = card_rates(gpu);
    const CardRates home = card_rates_of_board(pair.lab_board);
    if (!card.known()) { return out; }
    // A stale engine's measured rounds are the facts' exam, not their price (stale_rounds).
    const bool stale = stale_rounds(pair.tune);
    std::string raised, deep;
    const auto launches = round_launches(pair.tune);
    const auto measured_costs = round_costs(pair.tune);
    for (const auto& [label, measured] : measured_costs) {
        const auto config = SpecConfig::parse(label);
        if (!config.enabled()) { continue; }
        // Past kPortableDepth the facts do not price a round (its verify kernels change tiles):
        // the lab card's own measurement stands there, on that card only.
        if (config.k > kPortableDepth) {
            if (own) {
                out.cost[label] = measured;
                deep += (deep.empty() ? "" : ", ") + label;
            }
            continue;
        }
        // A start whose artifact serves this drafter through its proposal head drafts every round
        // through it (product model_draft_head), whatever the label: where the lab measured the
        // "+head" twin too, a label measured with the full head is not what the start runs. Its
        // acceptance is the full head's, and priced at the start's head rows it would look both
        // cheaper and more accepting than either measurement (Qwen4's sibling quantizations took
        // mtp:3 over the measured mtp:2+head this way).
        if (!config.proposal_head && head_rows != nullptr &&
            head_rows->of(mode_name(config.mode)) > 0) {
            SpecConfig twin    = config;
            twin.proposal_head = true;
            if (measured_costs.contains(twin.label())) { continue; }
        }
        // The lab drafted a "+head" configuration through its artifact's proposal head, any other
        // with the full head (spec-tune: ProposalHead::Full); a start drafts through the head
        // wherever its artifact's serves the drafter (product model_draft_head), whatever the label.
        const ProposalRows lab      = config.proposal_head ? pair.tune.proposal_rows : ProposalRows{};
        // Launches priced on both cards or on neither (a lab card of a generation without a
        // launch time would leave them in the measured excess, counting them twice).
        const auto it = launches.find(label);
        const bool both = card.launch_bytes() > 0 && (stale || home.launch_bytes() > 0);
        const std::vector<RoundLaunches> counted =
            it != launches.end() && both ? it->second : std::vector<RoundLaunches>{RoundLaunches{}};
        // Each section's round priced with its own counts, then averaged (round_launches).
        const auto priced = [&](double kappa, const ProposalRows& rows,
                                double launch_bytes) -> std::optional<double> {
            double sum = 0;
            for (const RoundLaunches& section : counted) {
                const auto r = round_cost(*pair.round_facts, config, kappa, rows, launch_bytes,
                                          section);
                if (!r) { return std::nullopt; }
                sum += *r;
            }
            return sum / static_cast<double>(counted.size());
        };
        const auto here =
            priced(card.kappa(), head_rows != nullptr ? *head_rows : lab, card.launch_bytes());
        if (!here) { continue; }
        double cost = *here;
        // What the bytes do not show, as the lab card measured it (Gemma 4's verify, Q8_0 targets,
        // gpt-oss, Qwen4's MoE rounds of 07.12: +10-30 % at every depth): scales the estimate up
        // only, and only where the lab's rounds are the engine's own (not stale_rounds: a stale
        // engine's extra kernels are no cost of the round now; DECISIONS 118, #1471). Before, the
        // 9B MTP pairs of 30.10 raised every card's price by their stale verify route: R 3-17 %
        // over the stands' on gb20x and ga10x, the facts within +-4 % on six cards (RTX 5090
        // mtp:3+head: 1.533 priced, 1.322 measured, 1.332 by the facts).
        if (!stale && home.known()) {
            if (const auto there = priced(home.kappa(), lab, home.launch_bytes());
                there && *there > 0) {
                if (const double excess = measured / *there; excess > 1 + kRoundCostAgreement) {
                    cost *= excess;
                    char pct[48];
                    std::snprintf(pct, sizeof pct, "%s +%.0f %%", label.c_str(),
                                  100 * (excess - 1));
                    raised += (raised.empty() ? "" : ", ") + std::string(pct);
                }
            }
        }
        out.cost[label] = cost;
    }
    out.known = std::any_of(out.cost.begin(), out.cost.end(), [](const auto& c) {
        return SpecConfig::parse(c.first).k <= kPortableDepth;
    });
    if (!out.known) {
        out.cost.clear();
        return out;
    }
    char eta[96];
    std::snprintf(eta, sizeof eta, "%s, eta %.3f%s", card.generation.c_str(), card.eta,
                  card.eta_cards < 2 ? " from one lab card" : "");
    out.note =
        "rounds priced from the weights' bytes and this card's rates (" + std::string(eta) + ")";
    if (stale) {
        out.note +=
            "; the lab's rounds a stale engine's (their kernels fall with depth): the facts alone";
    }
    if (!raised.empty()) {
        out.note +=
            "; conservative where the lab card measured rounds dearer than their bytes: " + raised;
    }
    if (!deep.empty()) {
        out.note +=
            "; past " + std::to_string(kPortableDepth) + " drafts its own measurement: " + deep;
    }
    return out;
}

namespace {

// Whether a lab board is the very board asked for by its rates (DRAM bandwidth and int8 rate within
// 1 %); a board whose rates are unknown counts as the same.
bool same_rates(const CardRates& here, const CardRates& lab) {
    if (lab.dram_bytes_per_s <= 0 || here.dram_bytes_per_s <= 0) { return true; }
    return std::abs(here.dram_bytes_per_s / lab.dram_bytes_per_s - 1) < 0.01 &&
           std::abs(here.int8_ops_per_s / lab.int8_ops_per_s - 1) < 0.01;
}

// How far a lab board is from the board asked for by its rates (DRAM bandwidth and int8 rate,
// |log| of each ratio summed); infinite where a rate is unknown.
double rate_distance(const CardRates& here, const CardRates& lab) {
    if (here.dram_bytes_per_s <= 0 || here.int8_ops_per_s <= 0 || lab.dram_bytes_per_s <= 0 ||
        lab.int8_ops_per_s <= 0) {
        return std::numeric_limits<double>::infinity();
    }
    return std::abs(std::log(here.dram_bytes_per_s / lab.dram_bytes_per_s)) +
           std::abs(std::log(here.int8_ops_per_s / lab.int8_ops_per_s));
}

// The card itself measured it: its tokens a round, at its generation's median round cost when
// another lab card of the generation measured it too (generation_median). Its own keys are its
// class id and chip (a tune's key.gpu is either; the architecture is every card of it, not this
// one), and where the pair names its lab board, that board's rates too: another board of the class
// (an RTX 3060 8 GB beside the 12 GB lab card, an RTX 4500 Ada beside the 4070 Ti) is priced by the
// facts where its generation has them.
const MeasuredPair* own_lab_pair(const std::vector<const MeasuredPair*>& home, const GpuKey& gpu) {
    if (gpu.chain.empty()) { return nullptr; }
    const std::size_t own = std::min<std::size_t>(gpu.own_keys == 0 ? 1 : gpu.own_keys, 2);
    const CardRates here  = card_rates(gpu);
    for (const auto* pair : home) {
        for (std::size_t i = 0; i < own && i < gpu.chain.size(); ++i) {
            if (pair->tune.key.gpu == gpu.chain[i] &&
                same_rates(here, card_rates_of_board(pair->lab_board))) {
                return pair;
            }
        }
    }
    return nullptr;
}

// A record priced for this card by the facts: its tokens a round (the pair's, on any card), its
// rounds the facts' (round_cost_estimate). The card's own record first (`own_pair`, DECISIONS
// 118: its every measured depth kept, past kPortableDepth at its measured rounds), then the
// others'. A pair with facts is taken over another card's measurement without them even of this
// generation: R is computed for this card either way, and a raw measurement of another card is the
// very transfer the facts replace. This generation's records first (every one of them, a card's
// second record too), then the others; within each the lab board nearest this card by its rates
// (rate_distance: the measured excess over the bytes a pair carries is its board's, so a small card
// takes a small lab card's, not whichever class id sorts first), then by GPU class id, so the
// registry's order never decides. Ahead of the generation's agreeing lab cards too: their deeper
// depths and load table are theirs, not a card that measured nothing (kPortableDepth bounds an
// estimate).
std::optional<Profile> priced_by_facts_for(const std::vector<const MeasuredPair*>& current,
                                           std::string_view generation, const GpuKey& gpu,
                                           const MeasuredPair* own_pair,
                                           const SelectOptions& options, std::string* note) {
    const CardRates here = card_rates(gpu);
    const auto distance  = [&](const MeasuredPair* pair) {
        return rate_distance(here, card_rates_of_board(pair->lab_board));
    };
    std::vector<const MeasuredPair*> order = current;
    std::stable_sort(order.begin(), order.end(), [&](const MeasuredPair* a, const MeasuredPair* b) {
        // The card's own record first (its tokens a round: DECISIONS 118).
        if ((a == own_pair) != (b == own_pair)) { return a == own_pair; }
        const bool ha = a->generation == generation, hb = b->generation == generation;
        if (ha != hb) { return ha; }
        const double da = distance(a), db = distance(b);
        return da != db ? da < db : a->tune.key.gpu < b->tune.key.gpu;
    });
    const ProposalRows* rows = options.proposal_rows ? &*options.proposal_rows : nullptr;
    for (const auto* pair : order) {
        const bool own = pair == own_pair;
        if (const auto estimate = round_cost_estimate(*pair, gpu, rows, own); estimate.known) {
            // On its own card every measured depth stays (past kPortableDepth at its measured
            // round, round_cost_estimate), as at home before.
            Profile p = selected(*pair, own, options, {}, &estimate);
            price_joint(p, *pair, here, rows);
            p.load       = facts_load(p);
            p.load_basis = "facts";
            if (note != nullptr) {
                *note = estimate.note + "; load bounds " + load_label(p.load) +
                        " from the joint verify's price on this card";
            }
            return p;
        }
    }
    return std::nullopt;
}

// This generation's lab cards (two or more): their median round cost per configuration, on the
// record that measured the most configurations (the card's own among equals; tokens a round are the
// pair's on any card). Two or more that choose alike keep every measured depth and their load
// bounds when equal, as long as the median keeps their choice; the joint verify is then priced on
// `own_pair`'s board (the asking card's own record) where there is one, else on that record's.
Profile generation_median(const std::vector<const MeasuredPair*>& home,
                          const MeasuredPair* own_pair, std::string_view generation,
                          const SelectOptions& options, std::string* note) {
    const auto costs         = median_round_costs(home);
    const MeasuredPair& base = base_of(home, costs, own_pair);
    const auto ratios        = ratios_to(base, costs);
    std::vector<Profile> each;
    for (const auto* pair : home) { each.push_back(selected(*pair, true, options)); }
    const auto same = [&](Choice Profile::* c) {
        return std::all_of(each.begin(), each.end(), [&](const Profile& p) {
            return (p.*c).config == (each.front().*c).config;
        });
    };
    if (note != nullptr) {
        *note = "rounds: the median of " + std::to_string(home.size()) + " lab cards of " +
                generation_name(generation);
    }
    const auto choices = {&Profile::overall, &Profile::thinking, &Profile::non_thinking};
    if (std::all_of(choices.begin(), choices.end(), same)) {
        Profile out     = selected(base, true, options, ratios);
        const bool kept = std::all_of(choices.begin(), choices.end(), [&](Choice Profile::* c) {
            return (out.*c).config == (each.front().*c).config;
        });
        if (kept) {
            // The watchdog's break-even: the highest any agreeing card measured.
            for (Choice Profile::* c : choices) {
                for (const Profile& p : each) {
                    (out.*c).floor_tokens_per_round =
                        std::max((out.*c).floor_tokens_per_round, (p.*c).floor_tokens_per_round);
                }
            }
            const bool loads = std::all_of(each.begin(), each.end(), [&](const Profile& p) {
                return p.load == each.front().load;
            });
            if (!loads || out.load.empty()) { set_unpriced_load(out); }
            // The joint verify is priced on the asking card's own record where it has one (its
            // board's rates, its facts and launch counts), not on the base record's board: the
            // base is the record that measured the most configurations, which may be another
            // card's. An own record that cannot price (no facts, no rates for its board) prices
            // nothing: the gain stays a ceiling there, not another board's price.
            if (own_pair != nullptr && own_pair != &base) {
                price_joint(out, *own_pair, card_rates_of_board(own_pair->lab_board));
            }
            return out;
        }
    }
    return selected(base, false, options, ratios);
}

// No lab card of this generation and no facts: the median round cost per configuration of every lab
// card that measured the target, said as a transfer.
Profile transferred(const std::vector<const MeasuredPair*>& current, const GpuKey* gpu,
                    std::string_view generation, const SelectOptions& options, std::string* note) {
    const auto away  = one_per_card(current);
    const auto costs = median_round_costs(away);
    if (note != nullptr) {
        const std::string why =
            gpu == nullptr             ? std::string("no card rates")
            : card_rates(*gpu).known() ? std::string("no round facts for this target")
            : generation.empty()       ? std::string("no facts for this card")
                                       : "no facts for " + generation_name(generation);
        *note = "transferred: median of " + std::to_string(away.size()) +
                " lab cards of other generations (" + why + ")";
    }
    const MeasuredPair& base = base_of(away, costs, nullptr);
    return selected(base, false, options, ratios_to(base, costs));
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
// with one choice is that choice's best depth. Plain decode where no depth serves them all. The
// cost of serving every choice: one that loses, even slightly, at every depth makes the count
// decode plainly for all of them, forgoing another choice's gain however large. Each count ranks
// every priced depth on its own (DECISIONS 117, #1412): the depth that serves a count best is the
// one whose C x (depth + 1) rows fill the verify's tiles there, which need not fall as C grows (RTX
// 3060, Qwen3.5-9B-MTP, forced: mtp:2 best at C2, mtp:3 8 % ahead of it at C4). The greedy order
// before it (each count within the bound of the count before: a table never rose) ran depth 2 at
// C4 there, and depth 2 at C8 on the RTX 4090's Gemma 4 26B where depth 3 was 6 % faster. The
// table is cut at the first count where no depth serves them all (plain decode from there on: a
// row turned plain does not resume, banded_load).
// Past kPricedStreams streams (a plain step of more rows than the rounds were measured at), or
// where a depth is not priced (a joint verify past kVerifyColumnRows rows, or a drafter's pass past
// kPricedVerifyRows on a card without mma.sync tiles: load_gain), it is not run; plain decode from
// the first stream count nothing is priced for. The compute term of a joint verify overtakes the
// weight bytes at a row count that grows with SMs x clock x int8 rate over DRAM rate, which is what
// the price carries. A choice's gain at a shallower depth is over its own sections, as its own gain
// at its depth is: every section for the overall default (nullopt), the thinking or the other
// sections for the thinking and non-thinking ones. That gain is over the mix of those sections,
// without select's rule that a default loses to plain decode on none of them: the bound governs
// throughput over the mix, so a depth may pass here while one section loses.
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

std::vector<LoadBound> load_over(const Profile& p, const std::vector<LoadEntry>& entries) {
    // An entry's gain at C streams under a bound of `bound`: its choice runs min(bound, its own
    // depth), at that depth's one-request gain times R_1 / R_C there; nullopt where either is
    // unknown.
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
    std::int32_t deepest = 0;
    for (const LoadEntry& e : entries) { deepest = std::max(deepest, e.choice->config.k); }
    std::vector<std::int32_t> depths; // from 2 streams on, up to the first plain
    for (std::int32_t streams = 2;
         streams <= kPricedStreams + 1 && (depths.empty() || depths.back() > 0); ++streams) {
        std::int32_t depth = 0;
        std::vector<double> served; // the entries' gains at `depth`, ascending (empty: plain)
        for (std::int32_t d = 1; d <= deepest; ++d) {
            std::vector<double> gains;
            for (const LoadEntry& e : entries) {
                const auto gain = gain_under(e, d, streams);
                if (!gain || *gain <= 1.0) {
                    gains.clear();
                    break;
                }
                gains.push_back(*gain);
            }
            if (gains.empty()) { continue; }
            std::sort(gains.begin(), gains.end());
            // Leximin: the least gain first, then the next least, ...; the shallower on a tie.
            if (served.empty() || served < gains) {
                served = std::move(gains);
                depth  = d;
            }
        }
        depths.push_back(depth);
    }
    return banded_load(depths);
}

} // namespace

double offload_call_spread(const PassFacts& pass, double rows, std::int32_t streams) noexcept {
    if (pass.experts <= 0 || pass.experts_used <= 0) { return 0; }
    const double u = double(pass.experts_used) / double(pass.experts);
    const double n =
        std::pow(double(std::max(1, streams)), 0.8) * (1 + 0.6 * std::max(0.0, rows - 1));
    return (1 - std::pow(1 - u, n)) / u;
}

double offload_miss_share(double cache_fraction, double spread) noexcept {
    const double c = std::clamp(cache_fraction, 0.0, 1.0);
    if (c >= 1) { return 0; }
    return std::min(1.0, 0.36 * std::pow(1 - c, 2.89) * std::pow(std::max(1.0, spread), 0.52));
}

namespace {

// The bytes one call of `pass` reads over PCIe: its distinct experts (offload_call_spread) times
// the share the cache misses of them, at the pass's bytes an expert.
double offload_call_bytes(const PassFacts& pass, double rows, std::int32_t streams,
                          double cache_fraction) {
    const double spread = offload_call_spread(pass, rows, streams);
    return pass.expert_bytes / double(pass.experts) * double(pass.experts_used) * spread *
           offload_miss_share(cache_fraction, spread);
}

// The seconds a round of `config` over `streams` requests spends copying its misses (plain decode:
// config {}): the verify's 1 + `drafted` rows, each drafter pass its own rows.
double offload_miss_seconds(const RoundFacts& facts, const SpecConfig& config,
                            const OffloadPrice& price, std::int32_t streams, double drafted) {
    double missed = offload_call_bytes(facts.target, config.enabled() ? 1 + drafted : 1, streams,
                                       price.cache_fraction);
    if (config.enabled()) {
        if (const auto d = facts.drafters.find(mode_name(config.mode)); d != facts.drafters.end()) {
            const int passes = d->second.per_draft ? config.k : 1;
            missed += passes * offload_call_bytes(d->second.pass, d->second.rows, streams,
                                                  price.cache_fraction);
        }
    }
    return missed / price.link_bytes_per_s;
}

// One request's plain step on `card`: its weights at the DRAM rate it reaches, its operations and
// its launches.
double offload_plain_seconds(const PassFacts& t, const CardRates& card, double plain_kernels) {
    const double active = double(t.experts_used) / double(t.experts);
    const double read =
        card.eta_dram > 0 ? card.eta_dram * card.dram_bytes_per_s : card.dram_bytes_per_s;
    return (t.bytes + t.expert_bytes * active +
            card.kappa() * 2 * (t.params + t.expert_params * active)) /
               read +
           plain_kernels * card.launch_seconds;
}

bool offload_priced(const RoundFacts& facts, const CardRates& card, const OffloadPrice& price) {
    return facts.target.experts > 0 && facts.target.expert_bytes > 0 &&
           price.link_bytes_per_s > 0 && card.dram_bytes_per_s > 0 &&
           offload_miss_share(price.cache_fraction, 1) > 0;
}

} // namespace

double offload_round_steps(const RoundFacts& facts, const SpecConfig& config, const CardRates& card,
                           const OffloadPrice& price, double plain_kernels, double drafted) {
    if (!offload_priced(facts, card, price)) { return 0; }
    return offload_miss_seconds(facts, config, price, 1, drafted < 0 ? config.k : drafted) /
           offload_plain_seconds(facts.target, card, plain_kernels);
}

bool price_expert_offload(Profile& p, const RoundFacts& facts, const CardRates& card,
                          const OffloadPrice& price, const SelectOptions& options) {
    if (!offload_priced(facts, card, price)) { return false; }
    // A plain step's seconds as the profile measured each corpus section (the unit its rounds'
    // misses are added in) and its kernels a step (the plain step's launches on this card).
    std::map<std::string, std::pair<double, double>> step;
    for (const auto& m : p.measurements) {
        if (!m.config.enabled() && m.tokens > 0) {
            step[m.family] = {m.seconds / double(m.tokens),
                              m.graph_rounds > 0 ? double(m.graph_kernels) / double(m.graph_rounds)
                                                 : 0.0};
        }
    }
    if (step.empty()) { return false; }
    for (auto& m : p.measurements) {
        const auto s = step.find(m.family);
        if (s == step.end()) { continue; }
        const double drafted =
            m.config.enabled() && m.rounds > 0 ? double(m.drafted) / double(m.rounds) : -1.0;
        const double steps =
            offload_round_steps(facts, m.config, card, price, s->second.second, drafted);
        m.seconds += s->second.first * steps * double(m.config.enabled() ? m.rounds : m.tokens);
    }
    // The joint verify's scale at C streams (R_1 / R_C, the load table's input) with the misses of
    // C requests in both: their distinct experts grow with the requests, and so does the share the
    // cache misses (RTX 5070 Ti at 6 GiB: 25.9, 30.4, 34.3 % at C = 1, 2, 4).
    // Each configuration's drafted rows a round, as the profile measured them (pooled over its
    // sections); its depth where it measured none.
    std::map<std::string, std::pair<double, double>> drafted_of;
    for (const auto& m : p.measurements) {
        if (m.config.enabled() && m.rounds > 0) {
            auto& d = drafted_of[m.config.label()];
            d.first += double(m.drafted);
            d.second += double(m.rounds);
        }
    }
    const double plain = offload_plain_seconds(facts.target, card, step.begin()->second.second);
    for (auto& [label, by_streams] : p.joint_scale) {
        const auto one = p.round_price_one.find(label);
        if (one == p.round_price_one.end() || one->second <= 0) { continue; }
        const SpecConfig config = SpecConfig::parse(label);
        const auto measured     = drafted_of.find(label);
        const double drafted    = measured != drafted_of.end() && measured->second.second > 0
                                      ? measured->second.first / measured->second.second
                                      : double(config.k);
        const double r1 =
            (one->second * plain + offload_miss_seconds(facts, config, price, 1, drafted)) /
            (plain + offload_miss_seconds(facts, SpecConfig{}, price, 1, 0));
        for (auto& [streams, scale] : by_streams) {
            if (scale <= 0) { continue; }
            const auto ps        = p.plain_step_scale.find(streams);
            const double plain_c = plain * (ps != p.plain_step_scale.end() ? ps->second : 1.0);
            const double rc =
                (one->second / scale * plain_c +
                 offload_miss_seconds(facts, config, price, streams, drafted)) /
                (plain_c + offload_miss_seconds(facts, SpecConfig{}, price, streams, 0));
            scale = r1 / rc;
        }
        one->second = r1;
    }
    p.served.reset();
    p.portable.reset();
    select(p, options);
    return true;
}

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
    const Profile tune = profile; // its measurements' launch counts, where it holds any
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
        profile.plain_step_scale.clear();
        set_unpriced_load(profile);
        return;
    }
    price_joint(runnable, facts, tune, card, rows);
    profile.load             = facts_load(runnable); // before its scales move out
    profile.joint_scale      = std::move(runnable.joint_scale);
    profile.round_price_one  = std::move(runnable.round_price_one);
    profile.plain_step_scale = std::move(runnable.plain_step_scale);
    profile.load_basis       = "facts";
}

// The steps in order: a record priced by the facts on this card (priced_by_facts_for: the card's
// own record first, DECISIONS 118), else this generation's lab cards (generation_median, or the one
// there is: a card whose rates or whose own record's facts are unknown), else a transfer from other
// generations (transferred).
Profile profile_for_target(const std::vector<const MeasuredPair*>& measured,
                           std::string_view generation, const SelectOptions& options,
                           const GpuKey* gpu, std::string* note) {
    // The records in an order of their own (GPU class id, then content): the registry's order
    // never decides which card's measurement is taken.
    const std::vector<const MeasuredPair*> ordered = in_content_order(measured);
    std::vector<const MeasuredPair*> current, of_generation;
    for (const auto* pair : ordered) {
        if (!pair_current(*pair)) { continue; }
        current.push_back(pair);
        if (!generation.empty() && pair->generation == generation) { of_generation.push_back(pair); }
    }
    // Two cards, not two records of one card (one_per_card).
    const std::vector<const MeasuredPair*> home = one_per_card(of_generation);
    if (current.empty()) {
        return ordered.empty() ? Profile{} : not_current(*ordered.front());
    }
    const MeasuredPair* own_pair = gpu != nullptr ? own_lab_pair(home, *gpu) : nullptr;
    // A lab card prices its own record by the facts too (DECISIONS 118, #1471): its measured
    // rounds are the facts' exam. An own record without facts keeps its measurement (another
    // card's record would price it, but its tokens a round are this card's own).
    if (gpu != nullptr && (own_pair == nullptr || own_pair->round_facts)) {
        if (auto priced = priced_by_facts_for(current, generation, *gpu, own_pair, options, note)) {
            return std::move(*priced);
        }
    }
    if (home.size() >= 2) { return generation_median(home, own_pair, generation, options, note); }
    if (own_pair != nullptr) { return selected(*own_pair, false, options); }
    if (!home.empty()) { return selected(*home.front(), false, options); }
    return transferred(current, gpu, generation, options, note);
}

std::vector<const MeasuredPair*> pair_group(const std::vector<MeasuredPair>& pairs,
                                            std::string_view engine, std::string_view kind,
                                            double target_bits) {
    const Mode mode = mode_of_kind(kind);
    std::vector<const MeasuredPair*> eligible;
    for (const auto& pair : pairs) {
        if (pair.engine != engine || !pair_current(pair)) { continue; }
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
    std::vector<const MeasuredPair*> low, high;
    // Records naming their board first: a record naming none matches every board of its class,
    // so taken first it would hide each named board's own record (Codex).
    std::vector<const MeasuredPair*> ordered = in_content_order(std::move(eligible));
    std::stable_partition(ordered.begin(), ordered.end(),
                          [](const MeasuredPair* p) { return p->lab_board != 0; });
    for (const auto* record : ordered) {
        const MeasuredPair& pair = *record;
        auto& into = pair.target_bits < 4 ? low : high;
        // One card's record of a target once: a card is its class and board (a record naming no
        // board is its class's card, as pool_cards pools them).
        const bool again = std::any_of(into.begin(), into.end(), [&](const MeasuredPair* p) {
            return p->target == pair.target && p->tune.key.gpu == pair.tune.key.gpu &&
                   p->generation == pair.generation &&
                   (p->lab_board == 0 || pair.lab_board == 0 || card_of(*p) == card_of(pair));
        });
        if (!again) { into.push_back(&pair); }
    }
    // A group's choice is a lab constant for targets nobody measured: fitted on two cards or more.
    const auto enough = [](const std::vector<const MeasuredPair*>& group) {
        return card_count(group) >= kGroupCards;
    };
    const bool below  = target_bits < 4;
    const auto& same  = below ? low : high;
    const auto& other = below ? high : low;
    if (enough(same)) { return same; }
    if (same.empty() && enough(other)) { return other; }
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
// kGroupCards cards measured it.
struct LabelGain {
    double gain = 0;
    std::vector<Over> each;
};
std::optional<LabelGain> label_gain(const std::vector<GroupMember>& members, const std::string& label,
                                    const std::vector<std::string>& families) {
    LabelGain out;
    std::vector<const MeasuredPair*> measured;
    for (const auto& m : members) {
        if (const auto o = over(m.table, label, families)) {
            out.each.push_back(*o);
            out.gain += o->fine_tune_speed;
            measured.push_back(m.pair);
        }
    }
    if (card_count(measured) < kGroupCards) { return std::nullopt; }
    out.gain /= double(out.each.size());
    return out;
}

} // namespace

std::optional<Profile> profile_for_group(const std::vector<const MeasuredPair*>& group,
                                         std::string_view kind, const EngineSupport* support) {
    if (group.empty()) { return std::nullopt; }
    const Mode mode = mode_of_kind(kind);
    std::vector<GroupMember> members;
    for (const auto* pair : group) { members.push_back({pair, sums(*pair)}); }

    Profile out;
    out.key.engine = kSpecEngineVersion;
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
        // The labels of this kind up to kPortableDepth any pair measured over these sections.
        std::set<std::string> labels;
        for (const auto& m : members) {
            for (const auto& [key, sum] : m.table) {
                const auto config = SpecConfig::parse(key.first);
                if (config.mode == mode && config.k <= kPortableDepth &&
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
            if (auto g = label_gain(members, label, d.families); g && g->gain > best.gain) {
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

// Drafts pay alike within a bit class: below 4 bits, or 4 and above.
bool same_bit_class(double a, double b) { return (a < 4) == (b < 4); }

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

// A pair's measurements over the drafters the query's target carries only, of the current engine
// version (pair_current): nullopt where it is stale or measured other drafters only.
std::optional<MeasuredPair> carried_of(const MeasuredPair& pair, const PairQuery& query) {
    if (!pair_current(pair)) { return std::nullopt; }
    MeasuredPair p = pair;
    // A kind measured with another drafter than the one attached: not measured for it.
    std::set<Mode> carried = query.modes;
    for (const auto& [kind, id] : query.attached) {
        const auto measured = p.drafters.find(kind);
        if (measured == p.drafters.end() ||
            HubRevision::parse(measured->second).same_as(HubRevision::parse(id))) {
            continue;
        }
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

// The measured quantizations of the target's repository revision (`repo_at_commit`,
// org/name@commit) nearest to it in bits per weight within its bit class, each measured with a
// drafter the target carries (a nearer one measured with another drafter gives way to the next):
// their measurements one per card, and their quantization labels. Each sibling's own bits count,
// before one card's records are pooled (a pooled record keeps its first pair's).
struct Siblings {
    std::vector<MeasuredPair> cards;
    std::set<std::string> quants;
};

// `below`: siblings of the bit class under the target's (a 4-bit target, siblings under 4 bits) in
// place of its own class's: a lower-bit quantization of the same weights accepts at most as many
// drafts (its quantization noise is larger), so its profile bounds the target's from below
// (#1315: Gemma 4 31B UD-Q4_K_XL, whose Q3_K_S sibling was measured, took its group's fine-tune
// gain of 1.45 at one request where it measures 2.83).
// `any_commit`: the repository's quantizations measured at another commit (the model is the
// repository's, a commit only its files: DECISIONS 118, #1471), those of the commit measured last
// (the latest tune among the nearest in bits) where several commits measured siblings as near.
Siblings nearest_siblings(const std::vector<MeasuredPair>& pairs, const PairQuery& query,
                          std::string_view repo_at_commit, bool below = false,
                          bool any_commit = false) {
    std::vector<std::pair<const MeasuredPair*, MeasuredPair>> carried;
    double nearest = std::numeric_limits<double>::infinity();
    const HubRevision asked = HubRevision::parse(repo_at_commit);
    for (const auto& pair : pairs) {
        const auto revision = repo_revision_of(pair);
        const auto at       = revision.find('@');
        const HubRevision measured = HubRevision::parse(revision);
        // The same repository (case aside), at the same commit (a prefix of it) unless any_commit.
        const bool same = any_commit ? ascii_lower(measured.repo) == ascii_lower(asked.repo)
                                     : measured.same_as(asked);
        if (at == std::string_view::npos || at + 1 == revision.size() || !same ||
            pair.engine != query.engine || pair.target == query.target ||
            (below ? !(pair.target_bits < 4 && query.target_bits >= 4)
                   : !same_bit_class(pair.target_bits, query.target_bits))) {
            continue;
        }
        if (auto p = carried_of(pair, query)) {
            nearest = std::min(nearest, std::abs(pair.target_bits - query.target_bits));
            carried.emplace_back(&pair, std::move(*p));
        }
    }
    // Among commits, the one whose nearest siblings were measured last: its files are the newest
    // the lab measured of the repository (another commit's may be an earlier upload of them).
    // The registry's order never decides: on equal times the smaller commit id.
    std::string commit, latest;
    if (any_commit) {
        for (const auto& [pair, p] : carried) {
            if (std::abs(pair->target_bits - query.target_bits) != nearest) { continue; }
            const std::string at_commit =
                ascii_lower(HubRevision::parse(repo_revision_of(*pair)).revision);
            if (commit.empty() || pair->tune.created > latest ||
                (pair->tune.created == latest && at_commit < commit)) {
                latest = pair->tune.created;
                commit = at_commit;
            }
        }
    }
    Siblings out;
    std::vector<MeasuredPair> at_nearest;
    for (auto& [pair, p] : carried) {
        if (std::abs(pair->target_bits - query.target_bits) != nearest) { continue; }
        if (any_commit &&
            ascii_lower(HubRevision::parse(repo_revision_of(*pair)).revision) != commit) {
            continue;
        }
        out.quants.insert(quant_of(*pair));
        at_nearest.push_back(std::move(p));
    }
    out.cards = pool_cards(std::move(at_nearest));
    return out;
}

// The round facts of the member of `repo` (the model asked for: another model's facts would price
// another size) nearest `bits` that records them (the lowest bits among equals).
std::optional<RoundFacts> nearest_facts_of(const std::vector<const MeasuredPair*>& group,
                                           double bits, std::string_view repo) {
    const auto name_of = [](std::string_view r) { return ascii_lower(r.substr(0, r.find('@'))); };
    const MeasuredPair* best = nullptr;
    for (const auto* p : group) {
        if (!p->round_facts || repo.empty() || name_of(p->target_repo) != name_of(repo)) {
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

std::vector<const MeasuredPair*> pointers(const std::vector<MeasuredPair>& pairs) {
    std::vector<const MeasuredPair*> out;
    for (const auto& p : pairs) { out.push_back(&p); }
    return out;
}

} // namespace

std::optional<PairChoice> pair_choice(const std::vector<MeasuredPair>& pairs,
                                      std::string_view target, std::string_view engine,
                                      const std::vector<std::string>& kinds, double target_bits,
                                      std::string_view generation, const SelectOptions& options,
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

    // 1. Its own measurements.
    const auto priced = [](const std::string& note) { return note.empty() ? note : "; " + note; };
    if (const auto own = own_cards(pairs, query); !own.empty()) {
        std::string note;
        auto profile = profile_for_target(pointers(own), generation, served, gpu, &note);
        return PairChoice{.profile = std::move(profile),
                          .basis   = "measured",
                          .source  = "registry pair " + own.front().target_repo + " (" +
                                    std::to_string(own.size()) + " lab card(s))" + priced(note),
                          .step  = PairStep::Own,
                          .facts = own.front().round_facts};
    }
    // 2. Not measured, but another quantization of the same model was: the sibling nearest in
    // bits (the weights the same and quantized otherwise, so its drafters are accepted alike: no
    // fine-tune's guard). Of the same repository revision first; else of the same repository at
    // another commit (DECISIONS 118, #1471): a quantizer's repository holds one model's
    // quantizations, and a commit changes its files (a script, a README, a re-upload of a
    // quantization, an updated MTP layer), not the model. A fine-tune is another repository and
    // keeps the group's fine-tune guard (step 3). Until then a script fix (unsloth's
    // Qwen4-35B-A3B-GGUF 252c8a4e over 400b9113, the weights unchanged) sent UD-IQ1_S to its group
    // at a fine-tune's acceptance: x1.22 at one request where the RTX 4070 Ti measures x1.62-1.67.
    if (const auto at = repo.find('@'); at != std::string_view::npos && at + 1 < repo.size()) {
        auto siblings    = nearest_siblings(pairs, query, repo);
        bool below       = siblings.cards.empty();
        if (below) { siblings = nearest_siblings(pairs, query, repo, true); }
        bool elsewhere = false;
        if (siblings.cards.empty()) {
            elsewhere = true;
            below     = false;
            siblings  = nearest_siblings(pairs, query, repo, false, true);
            if (siblings.cards.empty()) {
                below    = true;
                siblings = nearest_siblings(pairs, query, repo, true, true);
            }
        }
        if (!siblings.cards.empty()) {
            std::string named;
            for (const auto& q : siblings.quants) { named += (named.empty() ? "" : ", ") + q; }
            std::string note;
            auto profile = profile_for_target(pointers(siblings.cards), generation, served, gpu,
                                              &note);
            return PairChoice{
                .profile = std::move(profile),
                .basis   = "preliminary",
                .source =
                    "registry sibling " + std::string(repo.substr(0, at)) + " " + named + " (" +
                    std::to_string(siblings.cards.size()) +
                    " lab card(s); this quantization not measured" +
                    (below ? std::string(", a lower-bit one: its gain a floor") : std::string()) +
                    (elsewhere ? ", at the repository's commit " +
                                     HubRevision::parse(repo_revision_of(siblings.cards.front()))
                                         .revision.substr(0, 8)
                               : std::string()) +
                    ")" + priced(note),
                .step  = PairStep::Sibling,
                .facts = siblings.cards.front().round_facts};
        }
    }
    // 3. Nobody measured it: the group of each kind it carries, the fastest overall.
    std::optional<PairChoice> best;
    for (const auto& kind : kinds) {
        if (!drafter_kind_mode(kind)) { continue; }
        const auto group = pair_group(pairs, engine, kind, target_bits);
        auto profile     = profile_for_group(group, kind, support);
        if (!profile) { continue; }
        if (!best || profile->overall.speedup() > best->profile.overall.speedup()) {
            best = PairChoice{.profile = std::move(*profile),
                              .basis   = "preliminary",
                              .source  = "registry group " + std::string(engine) + " + " + kind +
                                        " (" + std::to_string(group.size()) +
                                        " measured pairs; this one not measured)",
                              .step  = PairStep::Group,
                              .facts = nearest_facts_of(group, target_bits, repo)};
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
