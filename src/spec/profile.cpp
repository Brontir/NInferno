#include "spec/profile.h"
#include "core/ascii.h"

#include "spec/registry.h"

#include "core/cache_file.h"
#include "core/units.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace ninferno::spec {

std::set<Mode> drafting_modes(const Profile& profile) {
    std::set<Mode> out;
    for (const Measurement& m : profile.measurements) {
        if (m.config.enabled()) { out.insert(m.config.mode); }
    }
    if (profile.measurements.empty()) {
        for (const Choice* c : {&profile.overall, &profile.thinking, &profile.non_thinking}) {
            if (c->config.enabled()) { out.insert(c->config.mode); }
        }
        if (profile.fit_fallback && profile.fit_fallback->config.enabled()) {
            out.insert(profile.fit_fallback->config.mode);
        }
    }
    return out;
}

namespace {

using Json = nlohmann::json;

Measurement& add_into(Measurement& total, const Measurement& m) {
    total.prompts += m.prompts;
    total.tokens += m.tokens;
    total.seconds += m.seconds;
    total.rounds += m.rounds;
    total.drafted += m.drafted;
    total.accepted += m.accepted;
    total.compared += m.compared;
    total.identical += m.identical;
    total.graph_kernels += m.graph_kernels;
    total.graph_rounds += m.graph_rounds;
    return total;
}

// Measurements summed per (configuration label, family).
std::map<std::pair<std::string, std::string>, Measurement>
aggregate(const std::vector<Measurement>& all) {
    std::map<std::pair<std::string, std::string>, Measurement> out;
    for (const auto& m : all) {
        auto& total = out[{m.config.label(), m.family}];
        if (total.prompts == 0 && total.tokens == 0) {
            total.config = m.config;
            total.family = m.family;
        }
        add_into(total, m);
    }
    return out;
}

double seconds_per_token(const Measurement& m) {
    return m.tokens > 0 ? m.seconds / double(m.tokens) : 0.0;
}

// A section's seconds per token weighted by its share of the mix (section_weight).
double weighted_cost(const Measurement& m, double thinking) {
    return section_weight(m.family, thinking) * seconds_per_token(m);
}

Choice plain_choice(double plain_tok_s) {
    Choice c;
    c.tok_s       = plain_tok_s;
    c.plain_tok_s = plain_tok_s;
    return c;
}

Json choice_json(const Choice& c) {
    return Json{{"config", c.config.label()}, {"drafter", c.drafter},
                {"tok_s", c.tok_s},           {"plain_tok_s", c.plain_tok_s},
                {"speedup", c.speedup()},     {"tokens_per_round", c.tokens_per_round},
                {"acceptance", c.acceptance}, {"floor_tokens_per_round", c.floor_tokens_per_round}};
}

Choice choice_from(const Json& j) {
    Choice c;
    c.config                 = SpecConfig::parse(j.at("config").get<std::string>());
    c.drafter                = j.value("drafter", std::string());
    c.tok_s                  = j.value("tok_s", 0.0);
    c.plain_tok_s            = j.value("plain_tok_s", 0.0);
    c.tokens_per_round       = j.value("tokens_per_round", 1.0);
    c.acceptance             = j.value("acceptance", 0.0);
    c.floor_tokens_per_round = j.value("floor_tokens_per_round", 0.0);
    return c;
}

Json served_json(const ServedChoices& s) {
    return Json{{"default", choice_json(s.overall)},
                {"non_thinking", choice_json(s.non_thinking)},
                {"thinking", choice_json(s.thinking)}};
}

// A published or local "served" (or "portable") object; absent, or not an object: none.
std::optional<ServedChoices> served_from(const Json& doc, const char* key = "served") {
    const auto it = doc.find(key);
    if (it == doc.end() || !it->is_object()) { return std::nullopt; }
    ServedChoices s;
    s.overall      = choice_from(it->at("default"));
    s.non_thinking = it->contains("non_thinking") ? choice_from((*it)["non_thinking"]) : s.overall;
    s.thinking     = it->contains("thinking") ? choice_from((*it)["thinking"]) : s.overall;
    return s;
}

// A published or local "load" table; absent: none.
std::vector<LoadBound> load_from(const Json& doc) {
    std::vector<LoadBound> out;
    const auto it = doc.find("load");
    if (it == doc.end()) { return out; }
    if (!it->is_array()) { throw std::runtime_error("spec profile: \"load\" is not a list"); }
    for (const auto& entry : *it) {
        LoadBound bound{.lanes = entry.at("lanes").get<std::int32_t>(),
                        .depth = entry.at("depth").get<std::int32_t>()};
        if (const auto width = entry.find("draft_width"); width != entry.end()) {
            const auto named = draft_width_from(width->get<std::string>());
            if (!named) {
                throw std::runtime_error("spec profile: a load bound's \"draft_width\" is block or "
                                         "drafts, got " +
                                         width->dump());
            }
            bound.width = *named;
        }
        out.push_back(bound);
    }
    // Validated as the text form is.
    return parse_load(load_label(out));
}

Json load_json(const std::vector<LoadBound>& load) {
    Json out = Json::array();
    for (const auto& b : load) {
        Json bound{{"lanes", b.lanes}, {"depth", b.depth}};
        if (b.width != DraftWidth::Default) { bound["draft_width"] = draft_width_name(b.width); }
        out.push_back(std::move(bound));
    }
    return out;
}

// A published or local "fit_fallback" choice; absent, or not an object: none.
std::optional<Choice> fit_fallback_from(const Json& doc) {
    const auto it = doc.find("fit_fallback");
    if (it == doc.end() || !it->is_object()) { return std::nullopt; }
    return choice_from(*it);
}

} // namespace

double section_weight(std::string_view family, double thinking) {
    if (family == "code") { return 7.0; }
    if (family == "math") { return 4.0; }
    if (family == "prose") { return 8.0; }
    if (family == "thinking") {
        if (thinking == kCorpusThinking) { return 1.0; }
        const double share = std::clamp(thinking, 1e-9, 0.99);
        return (7.0 + 4.0 + 8.0) * share / (1.0 - share);
    }
    return 0.0;
}

std::optional<Choice> measured_choice(const Profile& profile, const SpecConfig& config) {
    if (!config.enabled()) { return std::nullopt; }
    const auto table        = aggregate(profile.measurements);
    const std::string label = config.label();
    double plain_cost = 0, cost = 0, weight = 0, round_cost = 0, rounds = 0, drafted = 0,
           accepted = 0;
    for (const auto& [key, plain] : table) {
        if (key.first != "plain" || plain.tokens == 0) { continue; }
        const auto it = table.find({label, key.second});
        if (it == table.end() || it->second.tokens == 0) { return std::nullopt; }
        const Measurement& m = it->second;
        plain_cost += weighted_cost(plain, profile.thinking_share);
        cost += weighted_cost(m, profile.thinking_share);
        const double share = section_weight(key.second, profile.thinking_share);
        weight += share;
        if (m.rounds > 0) { round_cost += share * m.seconds / double(m.rounds); }
        rounds += double(m.rounds);
        drafted += double(m.drafted);
        accepted += double(m.accepted);
    }
    if (plain_cost <= 0 || cost <= 0) { return std::nullopt; }
    Choice out                 = plain_choice(weight / plain_cost);
    out.config                 = config;
    out.tok_s                  = weight / cost;
    out.tokens_per_round       = rounds > 0 ? (accepted + rounds) / rounds : 1.0;
    out.acceptance             = drafted > 0 ? accepted / drafted : 0.0;
    out.floor_tokens_per_round = rounds > 0 ? round_cost / plain_cost : 0.0;
    return out;
}

void select(Profile& profile, const SelectOptions& options) {
    if (options.thinking_share) { profile.thinking_share = *options.thinking_share; }
    const double thinking = profile.thinking_share;
    const auto table = aggregate(profile.measurements);
    const auto get        = [&](const std::string& label,
                         const std::string& family) -> const Measurement* {
        const auto it = table.find({label, family});
        return it == table.end() || it->second.tokens == 0 ? nullptr : &it->second;
    };
    std::set<std::string> families, labels;
    for (const auto& [key, m] : table) {
        labels.insert(key.first);
        if (key.first == "plain") { families.insert(key.second); }
    }
    const double gain      = 1.0 + options.min_gain;
    const auto load_factor = [&](const std::string& label) {
        const auto it = options.load_mean.find(label);
        return it == options.load_mean.end() || it->second <= 0 ? 1.0 : it->second;
    };

    // Drafters first: a mode whose drafter was rejected offers no configuration. A drafter is
    // judged on every section at once, each weighing the same (a wrong drafter loses on all of
    // them; one that loses only on prose still serves thinking), never on the one section it suits.
    std::set<std::string> rejected_modes;
    for (auto& d : profile.drafters) {
        double best = 0, drafted = 0, accepted = 0;
        bool measured = false;
        for (const auto& label : labels) {
            if (label == "plain" || mode_name(SpecConfig::parse(label).mode) != d.mode) {
                continue;
            }
            double cost = 0, plain_cost = 0;
            bool complete       = !families.empty();
            const double served = load_factor(label);
            for (const auto& f : families) {
                const auto* m = get(label, f);
                if (m == nullptr) {
                    complete = false;
                    continue;
                }
                measured = true;
                drafted += double(m->drafted);
                accepted += double(m->accepted);
                cost += seconds_per_token(*m) / served;
                plain_cost += seconds_per_token(*get("plain", f));
            }
            if (complete && cost > 0) { best = std::max(best, plain_cost / cost); }
        }
        d.best_speedup = best;
        d.acceptance   = drafted > 0 ? accepted / drafted : 0.0;
        if (!measured) {
            d.status = "untested";
            d.reason = "no configuration measured within the time budget";
        } else if (best >= gain) {
            d.status = "accepted";
            d.reason.clear();
        } else {
            d.status = "rejected";
            std::ostringstream why;
            why.precision(3);
            why << "no configuration beat plain decode by " << options.min_gain * 100
                << "% over the mix (best x" << best << ", acceptance " << d.acceptance << ")";
            d.reason = why.str();
            rejected_modes.insert(d.mode);
        }
    }
    // Where one request's chains stop themselves (Profile::stops_chains), every depth of its
    // drafter decodes one request in the same rounds, and the depth is what two requests and more
    // draft: `m`'s seconds and tokens with chains as deep as its configuration, by which a depth is
    // chosen and a round's floor is set (such chains are not the watchdog's to judge).
    Profile whole;
    if (profile.stops_chains && !profile.chains.empty()) {
        whole              = profile;
        whole.stops_chains = false;
    }
    const auto whole_chains = [&](Measurement m) {
        if (whole.chains.empty() || m.config.mode != Mode::Mtp) { return m; }
        const ColumnsServed stopped = columns_served(profile, m.config, 1, &m);
        const ColumnsServed deep    = columns_served(whole, m.config, 1, &m);
        m.seconds *= deep.over / stopped.over;
        m.tokens = std::llround(double(m.tokens) * deep.yield / stopped.yield);
        return m;
    };
    const auto usable = [&](const std::string& label) {
        if (label == "plain") { return true; }
        return !rejected_modes.contains(mode_name(SpecConfig::parse(label).mode));
    };

    // The defaults, each over its sections of the mix and the labels `allowed` admits. With
    // `within` above 0, the shallowest configuration (the fewest drafts, then the fastest) whose
    // speed is within that fraction of the best instead, with the best's drafter and proposal
    // head: another drafter would move the load table and the fit fallback measured with the
    // best's off the kind they were measured for.
    const auto choose = [&](const std::function<bool(const std::string&)>& allowed, double within) {
        ServedChoices out;
        // Whether `a` is the shallower of two candidates within reach of the best (then faster).
        const auto shallower = [](std::int32_t a_depth, double a_rate, std::int32_t b_depth,
                                  double b_rate) {
            return a_depth != b_depth ? a_depth < b_depth : a_rate > b_rate;
        };
        const auto same_drafter = [](const SpecConfig& a, const SpecConfig& b) {
            return a.mode == b.mode && a.proposal_head == b.proposal_head;
        };
        // A default over corpus sections, each weighted by its share of the mix (section_weight).
        const auto group = [&](const std::vector<std::string>& wanted, double gain) {
            std::vector<std::string> members;
            for (const auto& f : wanted) {
                if (families.contains(f)) { members.push_back(f); }
            }
            Choice best;
            if (members.empty()) { return best; }
            double plain_cost = 0, weight = 0;
            for (const auto& f : members) {
                plain_cost += weighted_cost(*get("plain", f), thinking);
                weight += section_weight(f, thinking);
            }
            best = plain_choice(weight / plain_cost);
            struct Candidate {
                SpecConfig config;
                double cost = 0, round_cost = 0, rounds = 0, drafted = 0, accepted = 0;
                double one_cost   = 0; // at one request (cost: at the served load's mean)
                double whole_cost = 0; // cost with chains as deep as config (whole_chains)
                bool holds        = true; // every section runs at section_floor of plain decode
            };
            std::vector<Candidate> candidates;
            for (const auto& label : labels) {
                if (label == "plain" || !usable(label) || !allowed(label)) { continue; }
                Candidate c{.config = SpecConfig::parse(label)};
                const double served = load_factor(label);
                bool complete       = true;
                for (const auto& f : members) {
                    const auto* m = get(label, f);
                    if (m == nullptr) {
                        complete = false;
                        break;
                    }
                    // A default runs every section it covers: one that loses to plain decode on
                    // any of them is not a candidate, however much it wins on the others.
                    c.holds =
                        c.holds &&
                        m->tok_s() * std::max(served, options.load_mean.empty() ? served : 1.0) >=
                            get("plain", f)->tok_s() * options.section_floor;
                    c.cost += weighted_cost(*m, thinking) / served;
                    c.one_cost += weighted_cost(*m, thinking);
                    const Measurement deep = whole_chains(*m);
                    c.whole_cost += weighted_cost(deep, thinking) / served;
                    if (m->rounds > 0) {
                        c.round_cost +=
                            section_weight(f, thinking) * deep.seconds / double(m->rounds);
                    }
                    c.rounds += double(m->rounds);
                    c.drafted += double(m->drafted);
                    c.accepted += double(m->accepted);
                }
                if (complete) { candidates.push_back(c); }
            }
            // Where the loads of the server choose the depth, one depth that holds admits its
            // drafter: the load table runs any of them (DECISIONS 355).
            const auto admitted = [&](const Candidate& c) {
                return c.holds || (!options.load_mean.empty() &&
                                   std::ranges::any_of(candidates, [&](const Candidate& other) {
                                       return other.holds && same_drafter(other.config, c.config);
                                   }));
            };
            std::vector<bool> taken;
            for (const Candidate& c : candidates) { taken.push_back(admitted(c)); }
            std::size_t next = 0;
            std::erase_if(candidates, [&](const Candidate&) { return !taken[next++]; });
            // The cheapest over plain decode's cost less the gain (the last of equals).
            double best_cost        = plain_cost / gain;
            const Candidate* chosen = nullptr;
            for (const Candidate& c : candidates) {
                if (c.cost <= best_cost) {
                    best_cost = c.cost;
                    chosen    = &c;
                }
            }
            if (chosen == nullptr) { return best; }
            const auto asked_cost = [&](const Candidate& c) {
                const auto at = options.load_asked.find(c.config.label());
                return at != options.load_asked.end() ? c.one_cost / at->second
                                                      : std::numeric_limits<double>::infinity();
            };
            if (!options.load_asked.empty()) {
                const double reach       = best_cost * options.load_tie;
                const SpecConfig drafter = chosen->config;
                for (const Candidate& c : candidates) {
                    if (c.cost <= reach && same_drafter(c.config, drafter) &&
                        asked_cost(c) < asked_cost(*chosen)) {
                        chosen = &c;
                    }
                }
            }
            if (!whole.chains.empty() && options.load_mean.empty()) {
                // Its drafter won; from here on a depth costs what its whole chains do. Not where
                // load_mean has what two requests and more draft.
                const SpecConfig drafter = chosen->config;
                for (Candidate& c : candidates) {
                    const bool pays = c.cost <= plain_cost / gain;
                    c.cost          = c.whole_cost;
                    if (pays && same_drafter(c.config, drafter) && c.cost < chosen->whole_cost) {
                        chosen = &c;
                    }
                }
                best_cost = chosen->whole_cost;
            }
            if (within > 0) {
                const Candidate* cheapest = chosen;
                const double reach        = std::min(best_cost / (1.0 - within), plain_cost / gain);
                for (const Candidate& c : candidates) {
                    if (c.cost <= reach && same_drafter(c.config, cheapest->config) &&
                        shallower(c.config.k, 1.0 / c.cost, chosen->config.k, 1.0 / chosen->cost)) {
                        chosen = &c;
                    }
                }
            }
            best.config = chosen->config;
            best.tok_s  = weight / chosen->one_cost;
            best.tokens_per_round =
                chosen->rounds > 0 ? (chosen->accepted + chosen->rounds) / chosen->rounds : 1.0;
            best.acceptance = chosen->drafted > 0 ? chosen->accepted / chosen->drafted : 0.0;
            best.floor_tokens_per_round =
                chosen->rounds > 0 ? chosen->round_cost / plain_cost : 0.0;
            return best;
        };
        // Chats that do not think have no thinking section to gain on.
        out.overall       = thinking > 0 ? group({"math", "code", "prose", "thinking"}, gain)
                                         : group({"math", "code", "prose"}, gain);
        const double kind = out.overall.config.enabled()
                                ? 1.0 + options.kind_gain.value_or(options.min_gain)
                                : gain;
        out.non_thinking  = group({"math", "code", "prose"}, kind);
        out.thinking      = group({"thinking"}, kind);

        // Name the drafter each choice runs.
        const auto name_drafter = [&](Choice& c) {
            c.drafter.clear();
            if (!c.config.enabled()) { return; }
            for (const auto& d : profile.drafters) {
                if (d.mode == mode_name(c.config.mode)) {
                    c.drafter = d.name.empty() ? d.kind : d.name;
                    return;
                }
            }
            c.drafter = mode_name(c.config.mode);
        };
        name_drafter(out.overall);
        name_drafter(out.non_thinking);
        name_drafter(out.thinking);
        return out;
    };

    const ServedChoices all = choose([](const std::string&) { return true; }, 0.0);
    profile.overall         = all.overall;
    profile.non_thinking    = all.non_thinking;
    profile.thinking        = all.thinking;
    profile.served.reset();
    if (options.served) {
        const EngineSupport support = *options.served;
        const auto runs             = [&](const Choice& c) { return support.runs(c.config); };
        const bool every = runs(all.overall) && runs(all.non_thinking) && runs(all.thinking);
        if (!every) {
            profile.served = choose(
                [&](const std::string& label) { return support.runs(SpecConfig::parse(label)); },
                0.0);
        }
    }
    // The portable choices, over what the serving Engine runs when it is known.
    profile.portable.reset();
    if (options.portable_within > 0) {
        profile.portable = choose(
            [&](const std::string& label) {
                return !options.served || options.served->runs(SpecConfig::parse(label));
            },
            options.portable_within);
    }
}

Json to_json(const Profile& p) {
    Json drafters = Json::array();
    for (const auto& d : p.drafters) {
        drafters.push_back(Json{{"name", d.name},
                                {"kind", d.kind},
                                {"mode", d.mode},
                                {"artifact", d.artifact},
                                {"artifact_id", d.artifact_id},
                                {"repo", d.repo},
                                {"status", d.status},
                                {"reason", d.reason},
                                {"best_speedup", d.best_speedup},
                                {"acceptance", d.acceptance}});
    }
    Json chains = Json::object();
    for (const auto& [family, cuts] : p.chains) {
        Json& rows = chains[family] = Json::array();
        for (const ChainCut& cut : cuts) {
            rows.push_back(
                {{"floor", cut.floor}, {"accepted", cut.accepted}, {"rounds", cut.rounds}});
        }
    }
    Json measurements = Json::array();
    for (const auto& m : p.measurements) {
        Json& j = measurements.emplace_back(Json{{"config", m.config.label()},
                                                 {"family", m.family},
                                                 {"prompts", m.prompts},
                                                 {"tokens", m.tokens},
                                                 {"seconds", m.seconds},
                                                 {"tok_s", m.tok_s()},
                                                 {"rounds", m.rounds},
                                                 {"drafted", m.drafted},
                                                 {"accepted", m.accepted},
                                                 {"tokens_per_round", m.tokens_per_round()},
                                                 {"acceptance", m.acceptance()},
                                                 {"compared", m.compared},
                                                 {"identical", m.identical}});
        if (m.graph_kernels > 0 && m.graph_rounds > 0) {
            j["graph_kernels"] = m.graph_kernels;
            j["graph_rounds"]  = m.graph_rounds;
        }
    }
    Json out{{"schema", 1},
             {"key",
              {{"artifact_id", p.key.artifact_id},
               {"drafters", p.key.drafters},
               {"gpu", p.key.gpu},
               {"engine", p.key.engine}}},
             {"artifact", p.artifact},
             {"created", p.created},
             {"settings", p.settings},
             {"tune_seconds", p.tune_seconds},
             {"default", choice_json(p.overall)},
             {"non_thinking", choice_json(p.non_thinking)},
             {"thinking", choice_json(p.thinking)},
             {"drafters", drafters},
             {"skipped", p.skipped},
             {"measurements", measurements}};
    if (!chains.empty()) { out["chains"] = std::move(chains); }
    if (!p.proposal_rows.empty()) {
        Json rows = Json::object();
        for (const auto& [mode, n] : p.proposal_rows.rows) { rows[mode] = n; }
        out["proposal_rows"] = std::move(rows);
        if (p.proposal_rows.q4) { out["proposal_q4"] = true; }
    }
    if (p.served) { out["served"] = served_json(*p.served); }
    if (p.portable) { out["portable"] = served_json(*p.portable); }
    if (p.fit_fallback) { out["fit_fallback"] = choice_json(*p.fit_fallback); }
    if (!p.load.empty()) { out["load"] = load_json(p.load); }
    if (p.context_limit != 0) { out["context_limit"] = p.context_limit; }
    if (p.disabled) {
        out["disabled"] = Json{{"reason", p.disabled->reason}, {"when", p.disabled->when}};
    }
    return out;
}

Profile profile_from_json(const Json& doc) {
    if (doc.value("schema", 0) != 1) { throw std::runtime_error("spec profile: unknown schema"); }
    Profile p;
    const auto& key   = doc.at("key");
    p.key.artifact_id = key.value("artifact_id", std::string());
    p.key.drafters    = key.value("drafters", std::string());
    p.key.gpu         = key.value("gpu", std::string());
    p.key.engine      = key.value("engine", std::string());
    p.artifact        = doc.value("artifact", std::string());
    p.created         = doc.value("created", std::string());
    p.settings        = doc.value("settings", std::string());
    // Older spec-tune builds kept the last slowed try. The only record of that
    // fact is this suffix, which would be lost on publication by spec-reselect.
    constexpr std::string_view suffix = " requests slowed by the board's heat";
    if (p.settings.ends_with(suffix)) {
        const auto prefix =
            std::string_view(p.settings).substr(0, p.settings.size() - suffix.size());
        const auto comma = prefix.rfind(", ");
        if (comma != std::string_view::npos) {
            const auto count = prefix.substr(comma + 2);
            if (!count.empty() && count.front() != '0' &&
                count.find_first_not_of("0123456789") == std::string_view::npos) {
                throw std::runtime_error("spec profile: thermal slowdown in saved timings, "
                                         "run spec-tune again after the board cools");
            }
        }
    }
    p.tune_seconds = doc.value("tune_seconds", 0.0);
    if (const auto it = doc.find("proposal_rows"); it != doc.end()) {
        for (const auto& [mode, n] : it->items()) {
            if (!n.is_number_unsigned() || n.get<std::uint64_t>() == 0) {
                throw std::runtime_error("spec profile: proposal_rows of " + mode +
                                         " is no positive row count");
            }
            p.proposal_rows.rows[mode] = n.get<std::uint64_t>();
        }
    }
    p.proposal_rows.q4 = doc.value("proposal_q4", false);
    p.overall          = choice_from(doc.at("default"));
    p.non_thinking     = choice_from(doc.at("non_thinking"));
    p.thinking         = choice_from(doc.at("thinking"));
    for (const auto& d : doc.value("drafters", Json::array())) {
        DrafterRecord r;
        r.name         = d.value("name", std::string());
        r.kind         = d.value("kind", std::string());
        r.mode         = d.value("mode", std::string());
        r.artifact     = d.value("artifact", std::string());
        r.artifact_id  = d.value("artifact_id", std::string());
        r.repo         = d.value("repo", std::string());
        r.status       = d.value("status", std::string());
        r.reason       = d.value("reason", std::string());
        r.best_speedup = d.value("best_speedup", 0.0);
        r.acceptance   = d.value("acceptance", 0.0);
        p.drafters.push_back(std::move(r));
    }
    for (const auto& m : doc.value("measurements", Json::array())) {
        Measurement x;
        x.config        = SpecConfig::parse(m.at("config").get<std::string>());
        x.family        = m.value("family", std::string());
        x.prompts       = m.value("prompts", std::int64_t{0});
        x.tokens        = m.value("tokens", std::int64_t{0});
        x.seconds       = m.value("seconds", 0.0);
        x.rounds        = m.value("rounds", std::int64_t{0});
        x.drafted       = m.value("drafted", std::int64_t{0});
        x.accepted      = m.value("accepted", std::int64_t{0});
        x.compared      = m.value("compared", std::int64_t{0});
        x.identical     = m.value("identical", std::int64_t{0});
        x.graph_kernels = m.value("graph_kernels", std::int64_t{0});
        x.graph_rounds  = m.value("graph_rounds", std::int64_t{0});
        p.measurements.push_back(std::move(x));
    }
    const Json chains = doc.value("chains", Json::object());
    for (const auto& [family, rows] : chains.items()) {
        for (const auto& row : rows) {
            ChainCut cut{.floor    = row.at("floor").get<double>(),
                         .accepted = row.at("accepted").get<std::int64_t>()};
            const Json& rounds = row.at("rounds");
            if (rounds.size() != cut.rounds.size()) {
                throw std::runtime_error("spec profile: chains of " + family +
                                         " with another count of lengths");
            }
            for (std::size_t i = 0; i < cut.rounds.size(); ++i) {
                cut.rounds[i] = rounds[i].get<std::int64_t>();
            }
            p.chains[family].push_back(cut);
        }
    }
    p.skipped       = doc.value("skipped", std::vector<std::string>{});
    p.served        = served_from(doc);
    p.portable      = served_from(doc, "portable");
    p.fit_fallback  = fit_fallback_from(doc);
    p.load          = load_from(doc);
    p.context_limit = doc.value("context_limit", 0U);
    if (const auto it = doc.find("disabled"); it != doc.end() && it->is_object()) {
        p.disabled =
            RuntimeDisable{it->value("reason", std::string()), it->value("when", std::string())};
    }
    return p;
}

std::filesystem::path default_profile_path(const std::filesystem::path& artifact) {
    return std::filesystem::path(artifact.string() + ".spec_profile.json");
}

std::optional<Profile> read_profile(const std::filesystem::path& path, std::string* error) {
    std::ifstream stream(path);
    if (!stream) {
        if (error) { *error = "no profile at " + path.string(); }
        return std::nullopt;
    }
    try {
        return profile_from_json(Json::parse(stream));
    } catch (const std::exception& e) {
        if (error) { *error = path.string() + ": " + e.what(); }
        return std::nullopt;
    }
}

void write_json_file(const std::filesystem::path& path, const Json& doc) {
    write_file_atomic(path, doc.dump(1) + '\n');
}

void write_profile(const std::filesystem::path& path, const Profile& profile) {
    write_json_file(path, to_json(profile));
}

std::string key_mismatch(const ProfileKey& recorded, const ProfileKey& expected) {
    if (recorded.artifact_id != expected.artifact_id) { return "artifact id"; }
    if (recorded.drafters != expected.drafters) { return "drafters"; }
    if (recorded.gpu != expected.gpu) { return "GPU"; }
    if (recorded.engine != expected.engine) { return "engine version"; }
    return {};
}

std::string drafter_key(std::vector<std::string> ids) {
    std::sort(ids.begin(), ids.end());
    std::string out;
    for (const auto& id : ids) { out += (out.empty() ? "" : ",") + id; }
    return out;
}

const Choice& pick(const Profile& profile, std::optional<bool> thinking) {
    static const Choice plain;
    if (profile.disabled) { return plain; }
    if (thinking) { return *thinking ? profile.thinking : profile.non_thinking; }
    return profile.overall;
}

double per_request_gain(const Profile& profile, bool thinking_default) {
    const Choice& fixed = pick(profile, thinking_default);
    const Choice& own   = pick(profile, !thinking_default);
    if (fixed.config.label() == own.config.label()) { return 1.0; }
    const auto table = aggregate(profile.measurements);
    const std::vector<std::string> sections =
        thinking_default ? std::vector<std::string>{"math", "code", "prose"}
                         : std::vector<std::string>{"thinking"};
    // A section's seconds per token at a configuration; 0 when not measured.
    const auto cost = [&](const SpecConfig& config) {
        double out = 0;
        for (const auto& f : sections) {
            const auto it =
                table.find({config.enabled() ? config.label() : std::string("plain"), f});
            if (it == table.end() || it->second.tokens == 0) { return 0.0; }
            out += weighted_cost(it->second, profile.thinking_share);
        }
        return out;
    };
    const double at_fixed = cost(fixed.config);
    const double at_own   = cost(own.config);
    return at_fixed > 0 && at_own > 0 ? at_fixed / at_own : 1.0;
}

std::optional<double> measured_gain(const Profile& profile, const SpecConfig& config,
                                    std::optional<bool> thinking) {
    if (!config.enabled()) { return std::nullopt; }
    const auto table = aggregate(profile.measurements);
    const std::vector<std::string> sections =
        !thinking   ? std::vector<std::string>{"math", "code", "prose", "thinking"}
        : *thinking ? std::vector<std::string>{"thinking"}
                    : std::vector<std::string>{"math", "code", "prose"};
    // The sections plain decode measured, as select's groups take them; the configuration must
    // be measured on each.
    double plain = 0, at = 0;
    for (const auto& f : sections) {
        const auto p = table.find({"plain", f});
        if (p == table.end() || p->second.tokens == 0) { continue; }
        const auto c = table.find({config.label(), f});
        if (c == table.end() || c->second.tokens == 0) { return std::nullopt; }
        plain += weighted_cost(p->second, profile.thinking_share);
        at += weighted_cost(c->second, profile.thinking_share);
    }
    if (plain <= 0 || at <= 0) { return std::nullopt; }
    return plain / at;
}

namespace {

// Tokens a round yields at depth `depth` when each draft is accepted with probability `a` while
// the ones before it were: (1 - a^(depth+1)) / (1 - a).
double geometric_tokens(double a, std::int32_t depth) {
    double out = 0, term = 1;
    for (std::int32_t i = 0; i <= depth; ++i) {
        out += term;
        term *= a;
    }
    return out;
}

// The a in [0, 1] at which geometric_tokens(a, depth) is `tokens` (it rises with a), by bisection.
double geometric_rate(double tokens, std::int32_t depth) {
    if (tokens <= 1.0) { return 0.0; }
    if (tokens >= double(depth) + 1.0) { return 1.0; }
    double lo = 0, hi = 1;
    for (int i = 0; i < 60; ++i) {
        const double mid                                  = 0.5 * (lo + hi);
        (geometric_tokens(mid, depth) < tokens ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

} // namespace

namespace {

// The gain of `config`, `price` its round price, by a published profile, which keeps the choices it
// made without the sections measured: that of the choice requests of `thinking` run, where it is as
// deep or deeper, at the tokens a round and the round price of `config`'s depth over its own.
std::optional<double> published_gain(const Profile& profile, const SpecConfig& config, double price,
                                     std::optional<bool> thinking) {
    const ServedChoices runs =
        profile.served ? *profile.served
                       : ServedChoices{profile.overall, profile.thinking, profile.non_thinking};
    const Choice& c = !thinking ? runs.overall : *thinking ? runs.thinking : runs.non_thinking;
    SpecConfig same = c.config;
    same.k          = config.k;
    if (!(same == config) || c.config.k < config.k || c.tok_s <= 0 || c.plain_tok_s <= 0) {
        return std::nullopt;
    }
    if (c.config.k == config.k) { return c.speedup(); }
    const auto own = profile.round_price_one.find(c.config.label());
    if (own == profile.round_price_one.end() || own->second <= 0 || c.tokens_per_round <= 1.0) {
        return std::nullopt;
    }
    const double shallow =
        geometric_tokens(geometric_rate(c.tokens_per_round, c.config.k), config.k);
    return c.speedup() * shallow / c.tokens_per_round * own->second / price;
}

} // namespace

std::optional<double> priced_gain(const Profile& profile, const SpecConfig& config,
                                  std::optional<bool> thinking) {
    if (const auto measured = measured_gain(profile, config, thinking)) { return measured; }
    if (!config.enabled()) { return std::nullopt; }
    const auto price = profile.round_price_one.find(config.label());
    if (price == profile.round_price_one.end() || price->second <= 0) { return std::nullopt; }
    if (profile.measurements.empty()) {
        return published_gain(profile, config, price->second, thinking);
    }
    // The shallowest deeper depth of the same configuration measured on these sections.
    std::optional<SpecConfig> deeper;
    for (const Measurement& m : profile.measurements) {
        SpecConfig same = m.config;
        same.k          = config.k;
        if (!m.config.enabled() || m.config.k <= config.k || !(same == config) ||
            (deeper && deeper->k <= m.config.k) || !measured_gain(profile, m.config, thinking)) {
            continue;
        }
        deeper = m.config;
    }
    if (!deeper) { return std::nullopt; }
    const auto deeper_price = profile.round_price_one.find(deeper->label());
    if (deeper_price == profile.round_price_one.end() || deeper_price->second <= 0) {
        return std::nullopt;
    }
    const double price_ratio = price->second / deeper_price->second;
    const auto table         = aggregate(profile.measurements);
    const std::vector<std::string> sections =
        !thinking   ? std::vector<std::string>{"math", "code", "prose", "thinking"}
        : *thinking ? std::vector<std::string>{"thinking"}
                    : std::vector<std::string>{"math", "code", "prose"};
    double plain = 0, at = 0;
    for (const auto& f : sections) {
        const auto p = table.find({"plain", f});
        if (p == table.end() || p->second.tokens == 0) { continue; }
        const Measurement& k = table.at({deeper->label(), f}); // measured_gain held it
        // A round's tokens from the drafts accepted (1 + k x acceptance), not from the rounds
        // counted: the tune's round count is not one per k drafts in every record (the RTX 2080
        // Ti's gemma-4 12B pair: 4.26 tokens a round at depth 2 on code, past k + 1 = 3).
        const double tokens =
            k.drafted > 0 ? 1.0 + double(deeper->k) * k.acceptance() : k.tokens_per_round();
        const double shallow = geometric_tokens(geometric_rate(tokens, deeper->k), config.k);
        plain += weighted_cost(p->second, profile.thinking_share);
        at += weighted_cost(k, profile.thinking_share) * tokens / shallow * price_ratio;
    }
    if (plain <= 0 || at <= 0) { return std::nullopt; }
    return plain / at;
}

double mended_share(std::int32_t sides, std::int32_t depth) noexcept {
    if (sides < 0 || depth <= 0) { return 0.0; }
    const double k      = depth;
    const double places = 1.0 + 0.047 * std::pow(k - 1.0, 1.5) + (0.11 + 0.89 / k) * double(sides);
    return 1.0 - std::pow(places, -0.84);
}

double stopped_side_tokens(std::int32_t sides) noexcept {
    return sides <= 0 ? 0.0 : 0.63 * double(sides) / (double(sides) + 2.5);
}

namespace {

// What a round of a chain yields on a group of sections: `chain` tokens, and `breaks`, its chance
// to break.
struct ChainRounds {
    double weight, chain, breaks;
    std::string family{}; // the section, where they are one's
};

// The tokens a round of a measured chain yields: from the drafts accepted, not from the rounds
// counted (priced_gain).
double chain_tokens(const Measurement& m) {
    return m.drafted > 0 ? 1.0 + double(m.config.k) * m.acceptance() : m.tokens_per_round();
}

// A chain of `config` from the rounds of one of its mode at a measured depth, the drafts accepted
// as a geometric run.
ChainRounds chain_rounds(double tokens, std::int32_t measured_depth, const SpecConfig& config,
                         double weight) {
    const double rate = geometric_rate(tokens, measured_depth);
    return {.weight = weight,
            .chain  = geometric_tokens(rate, config.k),
            .breaks = 1.0 - std::pow(rate, double(config.k))};
}

// The sections of a chain of `config`: as the profile measured its mode and head at the depth
// nearest to this one (the shallower of two as near), else from the choices the Engine runs, whose
// tokens a round a published profile keeps without the sections. Empty where neither has them.
std::vector<ChainRounds> sections_of(const Profile& profile, const SpecConfig& config) {
    const auto nearer = [&](const SpecConfig& c, const SpecConfig& best) {
        SpecConfig same = c;
        same.k          = config.k;
        if (!c.enabled() || !(same == config)) { return false; }
        const std::int32_t off = std::abs(c.k - config.k);
        const std::int32_t was = std::abs(best.k - config.k);
        return !best.enabled() || off < was || (off == was && c.k < best.k);
    };
    std::vector<ChainRounds> out;
    SpecConfig nearest;
    for (const Measurement& m : profile.measurements) {
        if (m.rounds > 0 && nearer(m.config, nearest)) { nearest = m.config; }
    }
    if (nearest.enabled()) {
        // Its own measurements alone: a pair's profile holds thousands, and a start asks here for
        // every depth at every load.
        std::vector<Measurement> own;
        for (const Measurement& m : profile.measurements) {
            if (m.config == nearest) { own.push_back(m); }
        }
        for (const auto& [key, m] : aggregate(own)) {
            const double weight = section_weight(key.second, profile.thinking_share);
            if (m.rounds <= 0 || weight <= 0) { continue; }
            out.push_back(chain_rounds(chain_tokens(m), nearest.k, config, weight));
            out.back().family = key.second;
        }
        return out;
    }
    const ServedChoices runs =
        profile.served ? *profile.served
                       : ServedChoices{profile.overall, profile.thinking, profile.non_thinking};
    const auto add = [&](const Choice& c, double weight) {
        if (c.tokens_per_round > 1.0 && nearer(c.config, SpecConfig{})) {
            out.push_back(chain_rounds(c.tokens_per_round, c.config.k, config, weight));
        }
    };
    add(runs.thinking, section_weight("thinking", profile.thinking_share));
    add(runs.non_thinking,
        section_weight("math") + section_weight("code") + section_weight("prose"));
    if (out.empty()) { add(runs.overall, 1.0); }
    return out;
}

// The price of more columns for `config` at `streams` requests (Profile::side_price); null where it
// has none. An artifact without a proposal head drafts with the full one at the depths its profile
// measured and priced with it, or the other way round (a column more costs the target the same):
// `config` is then the one it is priced as.
const std::vector<double>* column_prices(const Profile& profile, SpecConfig& config,
                                         std::int32_t streams) {
    SpecConfig other    = config;
    other.proposal_head = !config.proposal_head;
    for (const SpecConfig& as : {config, other}) {
        const auto priced = profile.side_price.find(as.label());
        if (priced == profile.side_price.end()) { continue; }
        config        = as;
        const auto at = priced->second.find(streams);
        return at == priced->second.end() ? nullptr : &at->second;
    }
    return nullptr;
}

// The rounds of the tokens of `mix` with `share` of the breaks mended.
double rounds_mended(const std::vector<ChainRounds>& mix, double share) {
    double sum = 0;
    for (const ChainRounds& s : mix) { sum += s.weight / (s.chain + s.breaks * share); }
    return sum;
}

// The tokens a round of the whole chain yields over `mix`.
double tokens_of(const std::vector<ChainRounds>& mix) {
    double weight = 0;
    for (const ChainRounds& s : mix) { weight += s.weight; }
    return weight / rounds_mended(mix, 0.0);
}

// The count of columns past the chain's of `depth` drafts whose rounds take the least time over
// `mix`, `prices` their price for 1, 2, ... of them (null: not priced, none), and what they cost.
struct Columns {
    std::int32_t sides = 0;
    double over        = 1.0;
};

Columns best_columns(const std::vector<ChainRounds>& mix, const std::vector<double>* prices,
                     std::int32_t depth) {
    Columns best;
    if (prices == nullptr) { return best; }
    double least = rounds_mended(mix, mended_share(0, depth));
    for (std::size_t i = 0; i < prices->size(); ++i) {
        const auto sides  = static_cast<std::int32_t>(i) + 1;
        const double over = (*prices)[i];
        const double time = rounds_mended(mix, mended_share(sides, depth)) * over;
        if (over > 0 && time < least) {
            least = time;
            best  = {.sides = sides, .over = over};
        }
    }
    return best;
}

} // namespace

std::int32_t priced_side_drafts(const Profile& profile, const SpecConfig& asked,
                                std::int32_t streams) {
    SpecConfig config  = asked;
    const auto* prices = column_prices(profile, config, streams);
    return prices == nullptr ? 0
                             : best_columns(sections_of(profile, config), prices, config.k).sides;
}

std::optional<double> priced_copy_tokens(const Profile& profile, const SpecConfig& asked,
                                         std::int32_t streams) {
    SpecConfig config  = asked;
    const auto* prices = column_prices(profile, config, streams);
    const auto wide    = static_cast<std::size_t>(std::max(0, kCopyRoundDrafts - config.k));
    const auto mix     = sections_of(profile, config);
    if (prices == nullptr || wide == 0 || prices->size() < wide || mix.empty()) {
        return std::nullopt;
    }
    const ColumnsServed own = columns_served(profile, config, streams);
    double round            = (*prices)[wide - 1];
    if (const auto copied = profile.copy_price.find(config.label());
        copied != profile.copy_price.end() && copied->second.contains(streams)) {
        round = copied->second.at(streams);
    }
    const double dearer = round / own.over - 1.0;
    return std::max(0.0, double(streams) * tokens_of(mix) * own.yield * dearer);
}

std::int32_t stopped_side_drafts(const Profile& profile, const SpecConfig& asked,
                                 std::int32_t drafts) {
    // Priced with the other head where not with its own, as column_prices.
    for (const bool head : {asked.proposal_head, !asked.proposal_head}) {
        SpecConfig config    = asked;
        config.proposal_head = head;
        const auto priced    = profile.stopped_price.find(config.label());
        if (priced == profile.stopped_price.end()) { continue; }
        const auto mix = sections_of(profile, config);
        if (drafts < 1 || drafts > std::ssize(priced->second) || mix.empty()) { return 0; }
        const std::vector<double>& round = priced->second[static_cast<std::size_t>(drafts) - 1];
        const double rate                = tokens_of(mix);
        std::int32_t best                = 0;
        double most                      = 0;
        for (std::size_t m = 1; m < round.size(); ++m) {
            const auto sides  = static_cast<std::int32_t>(m);
            const double gain = stopped_side_tokens(sides) - rate * (round[m] - round[0]);
            if (gain > most) {
                most = gain;
                best = sides;
            }
        }
        return best;
    }
    return 0;
}

namespace {

// The most drafts a chain of `cuts` has.
std::int32_t longest_of(const std::vector<ChainCut>& cuts) {
    std::int32_t longest = 0;
    for (const ChainCut& cut : cuts) {
        for (std::size_t i = 0; i < cut.rounds.size(); ++i) {
            if (cut.rounds[i] > 0) {
                longest = std::max(longest, static_cast<std::int32_t>(i) + 1);
            }
        }
    }
    return longest;
}

// One request's rounds whose chains stop at `floor` against those of the whole chain of `asked`,
// over the sections `of` (columns_served); nullopt where the tune kept no such chains of one of
// them, or nothing prices their lengths.
//
// The chains were one more run of the tune, and half its prompts are sampled: another text, whose
// rounds yield more or fewer tokens than those of the runs they are held against (two boards' runs
// of Qwen4 35B by 13 % on prose). So what a floor costs is read inside that run, its rounds at the
// floor over those of its whole chains, and the whole chains yield what the fixed depth did.
std::optional<ColumnsServed> stopped_chains(const Profile& profile, const SpecConfig& asked,
                                            const std::vector<ChainRounds>& of, double floor) {
    if (of.empty()) { return std::nullopt; }
    SpecConfig config = asked;
    auto priced       = profile.stopped_price.find(config.label());
    if (priced == profile.stopped_price.end()) {
        config.proposal_head = !config.proposal_head;
        priced               = profile.stopped_price.find(config.label());
    }
    if (priced == profile.stopped_price.end()) { return std::nullopt; }
    std::int32_t longest = 0;
    for (const auto& [family, cuts] : profile.chains) {
        longest = std::max(longest, longest_of(cuts));
    }
    SpecConfig deepest = config;
    deepest.k          = longest;
    std::map<std::string, double> deep; // by section, what a round of the whole chain yields
    for (const ChainRounds& s : sections_of(profile, deepest)) { deep[s.family] = s.chain; }
    double whole = 0, rounds = 0, time = 0, drafted = 0; // of the sections' tokens, by weight
    for (const ChainRounds& s : of) {
        const auto kept = profile.chains.find(s.family);
        const auto at =
            kept == profile.chains.end() ? std::nullopt : chains_at(kept->second, floor);
        const auto fixed = deep.find(s.family);
        if (!at || fixed == deep.end()) { return std::nullopt; }
        const double unstopped = chains_at(kept->second, kept->second.front().floor)->tokens;
        double tokens = fixed->second * at->tokens / unstopped, over = 0, length = 0;
        for (std::size_t i = 0; i < at->share.size(); ++i) {
            if (at->share[i] <= 0) { continue; }
            if (i >= priced->second.size()) { return std::nullopt; }
            const std::vector<double>& round = priced->second[i];
            const auto drafts                = static_cast<std::int32_t>(i) + 1;
            const std::int32_t sides =
                profile.draft_columns ? stopped_side_drafts(profile, asked, drafts) : 0;
            over += at->share[i] * round.at(static_cast<std::size_t>(sides));
            tokens += at->share[i] * stopped_side_tokens(sides);
            length += at->share[i] * double(drafts);
        }
        whole += s.weight / s.chain;
        rounds += s.weight / tokens;
        time += s.weight / tokens * over;
        drafted += s.weight / tokens * length;
    }
    return ColumnsServed{
        .over = time / rounds, .yield = whole / rounds, .drafts = drafted / rounds};
}

} // namespace

std::optional<double> priced_chain_floor(const Profile& profile, const SpecConfig& asked,
                                         std::int32_t streams) {
    // The tune's own chains, where it kept them: the floor of the least time of those it was cut
    // at.
    if (streams == 1 && !profile.chains.empty()) {
        // Priced with the other head where not with its own.
        SpecConfig config = asked;
        if (!profile.stopped_price.contains(config.label())) {
            config.proposal_head = !config.proposal_head;
        }
        const std::vector<ChainRounds> mix = sections_of(profile, config);
        std::optional<double> best;
        double least = std::numeric_limits<double>::infinity();
        for (const double floor : kChainFloors) {
            const auto served = stopped_chains(profile, config, mix, floor);
            if (!served) { break; }
            if (const double time = served->over / served->yield; time < least) {
                least = time;
                best  = floor;
            }
        }
        if (best) { return best; }
    }
    // Priced with the other head where not with its own, as column_prices.
    for (const bool head : {asked.proposal_head, !asked.proposal_head}) {
        SpecConfig config    = asked;
        config.proposal_head = head;
        const auto priced    = profile.next_draft.find(config.label());
        if (priced == profile.next_draft.end()) { continue; }
        const auto over = priced->second.find(streams);
        const auto mix  = sections_of(profile, config);
        if (over == priced->second.end() || over->second <= 0 || mix.empty()) {
            return std::nullopt;
        }
        return std::clamp(std::pow(over->second * tokens_of(mix) / 0.7, 0.4), kLeastChainFloor,
                          kMostChainFloor);
    }
    return std::nullopt;
}

ColumnsServed columns_served(const Profile& profile, const SpecConfig& asked, std::int32_t streams,
                             const Measurement* section) {
    if (profile.stops_chains && streams == 1 && asked.mode == Mode::Mtp &&
        !profile.chains.empty()) {
        // A section's own only where the mix has them all: the scales are the mix's.
        const auto floor = priced_chain_floor(profile, asked, streams);
        const auto mix = floor ? stopped_chains(profile, asked, sections_of(profile, asked), *floor)
                               : std::nullopt;
        if (mix) {
            if (section == nullptr) { return *mix; }
            ChainRounds own = chain_rounds(chain_tokens(*section), section->config.k, asked, 1.0);
            own.family      = section->family;
            if (const auto served = stopped_chains(profile, asked, {own}, *floor)) {
                return *served;
            }
        }
    }
    if (!profile.draft_columns || !drafts_beside_chains(asked.mode)) { return {}; }
    SpecConfig config                  = asked;
    const auto* prices                 = column_prices(profile, config, streams);
    const std::vector<ChainRounds> mix = sections_of(profile, config);
    const std::vector<ChainRounds> of =
        section == nullptr ? mix
                           : std::vector<ChainRounds>{chain_rounds(chain_tokens(*section),
                                                                   section->config.k, config, 1.0)};
    if (mix.empty()) { return {}; }
    const Columns columns = best_columns(mix, prices, config.k);
    return {.over = columns.over,
            .yield =
                rounds_mended(of, 0.0) / rounds_mended(of, mended_share(columns.sides, config.k))};
}

bool memory_in_range(std::string_view range, std::uint64_t memory_bytes) {
    if (range.empty()) { return true; }
    if (memory_bytes == 0) { return false; }
    const auto op_end = range.find_first_not_of("<>=");
    const auto op     = range.substr(0, op_end);
    auto rest         = std::string(ascii_lower(std::string(range.substr(op_end))));
    if (!rest.ends_with("gib")) { return false; }
    rest.resize(rest.size() - 3);
    char* end        = nullptr;
    const double gib = std::strtod(rest.c_str(), &end);
    if (end == rest.c_str() || *end != '\0') { return false; }
    const double value = to_gib(memory_bytes);
    if (op == ">=") { return value >= gib; }
    if (op == ">") { return value > gib; }
    if (op == "<=") { return value <= gib; }
    if (op == "<") { return value < gib; }
    return false;
}

bool published_measured_here(const Json& published, std::string_view repo, std::string_view quant) {
    const auto bare = [](std::string_view r) {
        return ascii_lower(std::string(r.substr(0, r.find('@'))));
    };
    const auto measured = published.value("quant", std::string());
    if (repo.empty() || quant.empty() || measured.empty() ||
        ascii_lower(measured) != ascii_lower(std::string(quant))) {
        return false;
    }
    const auto measured_repo = published.value("measured_repo", std::string());
    if (!measured_repo.empty()) { return bare(measured_repo) == bare(repo); }
    // A profile that names no measured repository: its applies_to, when it names this one alone
    // (a list of several says where it applies, not which was measured).
    const auto applies = published.value("applies_to", Json::array());
    return applies.size() == 1 && applies[0].is_string() &&
           bare(applies[0].get<std::string>()) == bare(repo);
}

const Json* select_published(const Json& profiles, const GpuKey& gpu, std::string_view repo,
                             const std::vector<std::string>* available, std::string_view quant) {
    if (!profiles.is_array()) { return nullptr; }
    const auto applies = [&](const Json& p, bool any) {
        if (!memory_in_range(p.value("mem", std::string()), gpu.memory_bytes)) { return false; }
        for (const auto& need : p.value("requires", Json::array())) {
            if (!gpu.nvfp4 && need.is_string() &&
                split_variant(need.get<std::string>()).second == "nvfp4") {
                return false;
            }
        }
        if (available != nullptr) {
            for (const auto& need : p.value("requires", Json::array())) {
                if (!need.is_string() || std::find(available->begin(), available->end(),
                                                   need.get<std::string>()) == available->end()) {
                    return false;
                }
            }
        }
        const auto list = p.value("applies_to", Json::array());
        if (list.empty()) { return any; }
        if (any) { return false; } // a repository-specific profile is not "any"
        for (const auto& item : list) {
            if (item.is_string() && !repo.empty() &&
                ascii_lower(item.get<std::string>()) == ascii_lower(std::string(repo))) {
                return true;
            }
        }
        return false;
    };
    // Within one class: first a profile measured on this repository's very quantization
    // (published_measured_here, #1508), then the repository's own, then any variant's: a
    // measurement of another variant's weights (a fine-tune's base, another publisher's file of
    // the same label) never outranks the repository's own. Within a level, the profile that uses
    // the most of the attached drafters: an artifact that carries DFlash2 takes the profile
    // measured with it, whatever the order the registry lists the profiles in (ties: the first
    // listed).
    for (const auto& cls : gpu.chain) {
        for (const int level : {0, 1, 2}) {
            const Json* best       = nullptr;
            std::size_t best_needs = 0;
            for (const auto& p : profiles) {
                if (p.value("gpu_class", std::string()) != cls) { continue; }
                if (level == 0 ? !published_measured_here(p, repo, quant) ||
                                     !(applies(p, false) || applies(p, true))
                               : !applies(p, level == 2)) {
                    continue;
                }
                const auto needs = p.value("requires", Json::array()).size();
                if (best == nullptr || needs > best_needs) {
                    best       = &p;
                    best_needs = needs;
                }
            }
            if (best != nullptr) { return best; }
        }
    }
    return nullptr;
}

std::string similarity_note(const GpuKey& gpu, const Json& published) {
    const auto cls = published.value("gpu_class", std::string());
    if (cls == "*" || gpu.own_keys == 0) { return {}; }
    const auto own_end =
        gpu.chain.begin() + static_cast<std::ptrdiff_t>(std::min(gpu.own_keys, gpu.chain.size()));
    if (std::find(gpu.chain.begin(), own_end, cls) != own_end) { return {}; }
    return "the " + cls + " profile stands in for " +
           (gpu.chain.empty() ? std::string("this GPU") : gpu.chain.front()) +
           ": no profile of its own class; " + cls + " is the most similar GPU measured";
}

bool measured_elsewhere(const GpuKey& gpu, const Json& published) {
    if (gpu.own_keys == 0) { return false; }
    const auto cls = published.value("gpu_class", std::string());
    if (cls == "*") { return true; }
    const auto own_end =
        gpu.chain.begin() + static_cast<std::ptrdiff_t>(std::min(gpu.own_keys, gpu.chain.size()));
    return std::find(gpu.chain.begin(), own_end, cls) == own_end;
}

void set_unpriced_load(Profile& profile) {
    profile.load       = {LoadBound{.lanes = 2, .depth = 0}};
    profile.load_basis = "none";
}

Profile profile_from_published(const Json& published) {
    Profile p;
    p.overall = choice_from(published.at("default"));
    p.non_thinking =
        published.contains("non_thinking") ? choice_from(published["non_thinking"]) : p.overall;
    p.thinking = published.contains("thinking") ? choice_from(published["thinking"]) : p.overall;
    p.settings = published.value("measured_on", std::string());
    p.served   = served_from(published);
    p.fit_fallback = fit_fallback_from(published);
    p.load         = load_from(published);
    if (!p.load.empty()) { p.load_basis = "measured"; } // a published table is a measured one
    p.context_limit = published.value("context_limit", 0U);
    return p;
}

Json published_from_profile(const Profile& profile, const std::string& gpu_class,
                            const std::string& gpu_name, const std::vector<std::string>& applies_to,
                            const std::string& measured_on) {
    Json out{{"gpu_class", gpu_class},
             {"gpu", gpu_name},
             {"applies_to", applies_to},
             {"measured_on", measured_on},
             {"source", "spec-tune " + profile.created + " (" + profile.key.engine + ", " +
                            std::to_string(static_cast<int>(profile.tune_seconds)) + " s)"},
             {"default", choice_json(profile.overall)},
             {"non_thinking", choice_json(profile.non_thinking)},
             {"thinking", choice_json(profile.thinking)}};
    if (profile.served) { out["served"] = served_json(*profile.served); }
    if (profile.portable) { out["portable"] = served_json(*profile.portable); }
    if (profile.fit_fallback) { out["fit_fallback"] = choice_json(*profile.fit_fallback); }
    if (!profile.load.empty()) { out["load"] = load_json(profile.load); }
    if (profile.context_limit != 0) { out["context_limit"] = profile.context_limit; }
    // A choice of a drafter variant ("<name>.<variant>": NInferno's own quantization, built beside
    // the published drafter) requires it: where the model has it not attached, select_published
    // takes the class's profile of the published drafters, never one naming a drafter it lacks.
    Json required      = Json::array();
    const auto require = [&](const Choice& c) {
        if (c.config.enabled() && !split_variant(c.drafter).second.empty() &&
            std::find(required.begin(), required.end(), c.drafter) == required.end()) {
            required.push_back(c.drafter);
        }
    };
    const auto require_all = [&](const auto& choices) {
        require(choices.overall);
        require(choices.non_thinking);
        require(choices.thinking);
    };
    require_all(profile);
    if (profile.served) { require_all(*profile.served); }
    if (profile.portable) { require_all(*profile.portable); }
    if (profile.fit_fallback) { require(*profile.fit_fallback); }
    if (!required.empty()) { out["requires"] = std::move(required); }
    return out;
}

std::string_view draft_width_name(DraftWidth width) noexcept {
    switch (width) {
    case DraftWidth::Block:
        return "block";
    case DraftWidth::Drafts:
        return "drafts";
    default:
        return "";
    }
}

std::optional<DraftWidth> draft_width_from(std::string_view name) noexcept {
    if (name == "block") { return DraftWidth::Block; }
    if (name == "drafts") { return DraftWidth::Drafts; }
    return std::nullopt;
}

std::vector<LoadBound> parse_load(std::string_view text) {
    std::vector<LoadBound> out;
    if (text.empty() || text == "none") { return out; }
    const auto refuse = [&] {
        return std::invalid_argument("speculation load: expected LANES:DEPTH[:block|drafts],... "
                                     "with lanes ascending from 2, depths in [0,15], none but 0 "
                                     "after a 0 and no width at 0, got '" +
                                     std::string(text) + "'");
    };
    const auto number = [&](std::string_view item) {
        std::int32_t value = 0;
        if (item.empty() || item.size() > 3) { throw refuse(); }
        for (const char c : item) {
            if (c < '0' || c > '9') { throw refuse(); }
            value = value * 10 + (c - '0');
        }
        return value;
    };
    std::size_t start = 0;
    while (start <= text.size()) {
        const auto end   = std::min(text.find(',', start), text.size());
        const auto item  = text.substr(start, end - start);
        const auto colon = item.find(':');
        if (colon == std::string_view::npos) { throw refuse(); }
        const auto second = item.find(':', colon + 1);
        LoadBound bound{.lanes = number(item.substr(0, colon)),
                        .depth = number(item.substr(colon + 1, second - colon - 1))};
        if (second != std::string_view::npos) {
            const auto width = draft_width_from(item.substr(second + 1));
            if (!width || bound.depth == 0) { throw refuse(); }
            bound.width = *width;
        }
        if (bound.lanes < 2 || bound.depth > 15 ||
            (!out.empty() &&
             (bound.lanes <= out.back().lanes || (out.back().depth == 0 && bound.depth != 0)))) {
            throw refuse();
        }
        out.push_back(bound);
        start = end + 1;
    }
    return out;
}

std::vector<LoadBound> load_table(const std::vector<LoadChoice>& choices, std::int32_t window) {
    std::vector<LoadBound> out;
    std::int32_t previous = 1;
    for (const LoadChoice& choice : choices) {
        if (choice.concurrency <= previous) {
            throw std::invalid_argument("spec-tune --load: concurrencies must ascend from 2");
        }
        // Plain rows draft at no width.
        const LoadBound bound{.lanes = previous + 1,
                              .depth = choice.depth,
                              .width = choice.depth == 0 ? DraftWidth::Default : choice.width};
        previous = choice.concurrency;
        if (out.empty() ? bound.depth == window && bound.width == DraftWidth::Default
                        : (out.back().depth == bound.depth && out.back().width == bound.width) ||
                              out.back().depth == 0) {
            continue;
        }
        out.push_back(bound);
    }
    return out;
}

std::string load_label(const std::vector<LoadBound>& load) {
    if (load.empty()) { return "none"; }
    std::string out;
    for (const auto& b : load) {
        out += (out.empty() ? "" : ",") + std::to_string(b.lanes) + ":" + std::to_string(b.depth);
        if (b.width != DraftWidth::Default) { out += ":" + std::string(draft_width_name(b.width)); }
    }
    return out;
}

Json reselect(Profile& profile, const ReselectOptions& options) {
    if (profile.measurements.empty()) {
        throw std::invalid_argument("spec-reselect: the profile keeps no measurements");
    }
    if (options.gpu_class.empty()) { throw std::invalid_argument("spec-reselect: no GPU class"); }
    if (profile.served && !options.served) {
        throw std::invalid_argument(
            "spec-reselect: the saved profile has served choices (the serving Engine runs less "
            "than the tune measured): name the Engine's model type (--engine)");
    }
    select(profile, {.served = options.served});
    return published_from_profile(profile, options.gpu_class, options.gpu_name, options.applies_to,
                                  options.measured_on);
}

} // namespace ninferno::spec
