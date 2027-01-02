#include "spec/offload_price.h"

#include "spec/config.h"
#include "spec/moe_spread.h"
#include "spec/pairs.h"
#include "spec/server_loads.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno::spec {

OffloadMisses offload_misses(std::string_view model_type) noexcept {
    // Fitted: tests/test_spec_step_exam.cpp prints a refit (--fit).
    constexpr OffloadMisses other = kOffloadMisses; // what nobody counted for a model
    constexpr std::array<std::pair<std::string_view, OffloadMisses>, 6> kCounted{{
        {"gemma4_text", {0.075, 1.97, 0.85, other.drafter, 0.214, 2.956}},
        {"inkling2_text", {0.108, 1.77, 0.538, other.drafter, other.copy_share, other.copy_power}},
        {"moe_decoder", {0.232, 1.55, 0.522, other.drafter, other.copy_share, other.copy_power}},
        {"nemotron_h", {0.286, 1.36, 0.247, 0, other.copy_share, other.copy_power}},
        {"qwen3_5_moe_text", {0.132, 1.664, 0.385, 1.075, 0.527, 2.005}},
        {"qwen4_moe_text", {0.087, 1.752, 0.439, 2.27, 1.112, 1.627}},
    }};
    for (const auto& [type, misses] : kCounted) {
        if (type == model_type) { return misses; }
    }
    return kOffloadMisses;
}

double offload_miss_share(double cache_fraction, const OffloadMisses& misses, std::int32_t streams,
                          double added, double times) noexcept {
    const double lacks = -std::log(std::clamp(cache_fraction, 1e-6, 1.0));
    if (lacks <= 0) { return 0; }
    const double requests = std::max(1, streams);
    const double further  = kOffloadMissAdded * std::pow(requests, kOffloadMissAddedGrowth);
    return -std::expm1(-times * std::pow(requests, misses.growth) * misses.share *
                       std::pow(lacks, misses.power) * ((1 - added) + added * further));
}

namespace {

// The bytes one call of `pass` reads over PCIe: its distinct experts (moe_call_spread) times
// the share the cache misses of them, at the pass's bytes an expert. The cache holds the same share
// of a drafter's experts as of the target's, for each layer has its part of the slots; `misses`
// says how much more often they are missed (OffloadMisses::drafter; 1: the target's). `sides` side
// drafts beside those rows add experts (moe_chain_rows) that miss at a rate of their own.
double offload_call_bytes(const PassFacts& pass, double rows, std::int32_t streams,
                          const OffloadPrice& price, double misses = 1, std::int32_t sides = 0) {
    // A dense pass (Gemma 4's assistant drafter) reads no routed experts: nothing to miss.
    if (pass.experts <= 0 || pass.experts_used <= 0 || pass.expert_bytes <= 0) { return 0; }
    const double routed = double(pass.experts_used) / double(pass.experts);
    const double read   = moe_call_spread(routed, rows, streams);
    const double added  = 1 - moe_call_spread(routed, 1, streams) / read;
    const double beside =
        sides > 0 ? moe_call_spread(routed, moe_chain_rows(rows + sides, sides), streams) - read
                  : 0;
    return pass.expert_bytes * pass.expert_runs * routed *
           (read * offload_miss_share(price.cache_fraction, price.misses, streams, added, misses) +
            beside * offload_miss_share(price.cache_fraction, price.misses, streams, 0,
                                        kOffloadMissSide));
}

// The cache's share for a round of `config`.
double cache_fraction_of(const OffloadPrice& price, const SpecConfig& config) {
    const auto own = config.enabled() ? price.drafter_fraction.find(mode_name(config.mode))
                                      : price.drafter_fraction.end();
    return own != price.drafter_fraction.end() ? own->second : price.cache_fraction;
}

// The seconds a round of `config` over `streams` requests spends copying its misses (plain decode:
// config {}): the verify's 1 + `drafted` rows with `sides` side drafts beside them, each drafter
// pass its own rows.
double offload_miss_seconds(const RoundFacts& facts, const SpecConfig& config, OffloadPrice price,
                            std::int32_t streams, double drafted, std::int32_t sides = 0) {
    price.cache_fraction = cache_fraction_of(price, config);
    const auto d =
        config.enabled() ? facts.drafters.find(mode_name(config.mode)) : facts.drafters.end();
    double missed = offload_call_bytes(facts.target, config.enabled() ? 1 + drafted : 1, streams,
                                       price, 1, config.enabled() ? sides : 0);
    if (d != facts.drafters.end()) {
        const int passes = d->second.per_draft ? config.k : 1;
        missed += passes * offload_call_bytes(d->second.pass, d->second.rows, streams, price,
                                              price.misses.drafter);
    }
    return missed / price.link_bytes_per_s;
}

// Not where every start holds all it routes to: nothing is missed then. One drafter's experts may
// not fit where a plain start's do.
bool offload_priced(const RoundFacts& facts, const OffloadPrice& price) {
    const bool misses =
        price.cache_fraction < 1 ||
        std::ranges::any_of(price.drafter_fraction, [](const auto& own) { return own.second < 1; });
    return facts.target.experts > 0 && facts.target.expert_bytes > 0 &&
           price.link_bytes_per_s > 0 && misses;
}

// A plain step without misses in the profile's seconds: this card's own, or plain steps
// (Profile::in_plain_steps), of which one is what this card takes for it; `units`: those seconds
// over this card's.
struct PlainStep {
    double seconds = 0, units = 1;
};

std::optional<PlainStep> plain_step_of(const Profile& p, const RoundFacts& facts,
                                       const CardRates& card) {
    std::map<std::string, double> step; // as the profile holds each corpus section's
    for (const auto& m : p.measurements) {
        if (!m.config.enabled() && m.tokens > 0) { step[m.family] = m.seconds / double(m.tokens); }
    }
    if (step.empty()) { return std::nullopt; }
    PlainStep out{.seconds = step.begin()->second};
    if (p.in_plain_steps) {
        const auto here = StepPrices(facts, card).plain();
        if (!here || *here <= 0) { return std::nullopt; }
        out.units = out.seconds / *here;
    }
    return out;
}

// A published profile keeps its choices and what each gained, not the measurements behind them.
// Those gains as measurements in plain steps (Profile::in_plain_steps), so that its rounds can be
// weighed with their misses (#2700). Each kind of text gets its own choice's depth and every
// shallower one: the round takes what the choice's took times this card's price of the one over
// the other, and its tokens follow from what a draft of that kind is accepted at. Not a deeper one
// of the same drafter, which was measured and lost. false, and nothing done, where a plain decode
// was measured or a choice does not say what it gained.
bool measure_by_choices(Profile& p) {
    if (std::ranges::any_of(p.measurements,
                            [](const auto& m) { return !m.config.enabled() && m.tokens > 0; })) {
        return false;
    }
    const auto known = [](const Choice& c) {
        return c.config.enabled() && c.plain_tok_s > 0 && c.tok_s > 0 && c.tokens_per_round > 1;
    };
    const std::array<const Choice*, 2> kinds = {&p.non_thinking, &p.thinking};
    if (!std::ranges::all_of(kinds, [&](const Choice* c) { return known(*c); })) { return false; }
    std::map<std::string, std::pair<SpecConfig, double>> rounds; // by label, in plain steps
    for (const Choice* const c : kinds) {
        const double own = c->tokens_per_round / c->speedup();
        rounds.insert_or_assign(c->config.label(), std::pair{c->config, own});
        const auto priced = p.round_price_one.find(c->config.label());
        if (priced == p.round_price_one.end() || priced->second <= 0) { continue; }
        SpecConfig shallower = c->config;
        while (--shallower.k > 0) {
            const auto one = p.round_price_one.find(shallower.label());
            if (one == p.round_price_one.end()) { continue; }
            rounds.try_emplace(shallower.label(), shallower, own * one->second / priced->second);
        }
    }
    const auto tokens_of = [](double accepted, int drafts) { // of a round, its drafts a chain
        double sum = 1, all = 1;
        for (int i = 0; i < drafts; ++i) { sum += all *= accepted; }
        return sum;
    };
    constexpr double kTokens = 1e6;
    p.measurements.clear();
    for (const Choice* const text : kinds) {
        double low = 0, high = 1; // the part of its drafts accepted after an accepted one
        for (int i = 0; i < 40; ++i) {
            const double mid = (low + high) / 2;
            (tokens_of(mid, text->config.k) < text->tokens_per_round ? low : high) = mid;
        }
        const bool thinks = text == &p.thinking;
        for (const char* const section : {"code", "math", "prose", "thinking"}) {
            if ((std::string_view(section) == "thinking") != thinks) { continue; }
            p.measurements.push_back(
                {.family = section, .tokens = std::llround(kTokens), .seconds = kTokens});
            for (const auto& [label, round] : rounds) {
                const auto& [config, steps] = round;
                if (config.mode == text->config.mode && config.k > text->config.k) { continue; }
                const double tokens = tokens_of(low, config.k);
                const double count  = kTokens / tokens;
                p.measurements.push_back({.config   = config,
                                          .family   = section,
                                          .tokens   = std::llround(kTokens),
                                          .seconds  = count * steps,
                                          .rounds   = std::llround(count),
                                          .drafted  = std::llround(count * config.k),
                                          .accepted = std::llround(count * (tokens - 1))});
            }
        }
    }
    p.in_plain_steps = true;
    return true;
}

// The rate of a start that serves `runs`, under the profile's load bounds, over that of one without
// the drafter and with the cache it leaves (OffloadPrice::plain_fraction), in ln: over the loads
// the server runs, as the pool rule weighs them, and at the one asked for, half of the requests
// thinking. `plain`: a plain step without misses in the profile's seconds; `units`: those
// seconds over this card's.
OverLoads drafter_start_gain(const Profile& p, const ServedChoices& runs, const RoundFacts& facts,
                             const OffloadPrice& price, double plain, double units) {
    OffloadPrice alone   = price;
    alone.cache_fraction = price.plain_fraction;
    const auto load      = facts_load(p);
    const auto gain_of   = [&](const Choice& choice, bool thinking, std::int32_t streams) {
        SpecConfig at = choice.config;
        for (const LoadBound& b : load) {
            if (b.lanes <= streams) { at.k = std::min(choice.config.k, b.depth); }
        }
        if (!at.enabled() || at.k <= 0) { return 1.0; }
        const auto one   = measured_gain(p, at, thinking);
        const auto scale = p.joint_scale.find(at.label());
        const bool joint =
            streams > 1 && scale != p.joint_scale.end() && scale->second.contains(streams);
        return one ? *one * (joint ? scale->second.at(streams) : 1.0) : 1.0;
    };
    OverLoads out;
    double weight = 0; // of the loads a step is priced at
    const std::vector<std::uint32_t> loads =
        server_loads(static_cast<std::uint32_t>(std::clamp(price.streams, 1, kPricedStreams)));
    for (std::size_t i = 0; i < loads.size(); ++i) {
        const auto streams = static_cast<std::int32_t>(loads[i]);
        const auto over    = p.plain_step_scale.find(streams);
        if (streams > 1 && over == p.plain_step_scale.end()) { continue; }
        const double step    = plain * (streams > 1 ? over->second : 1.0);
        const auto step_with = [&](const OffloadPrice& at) {
            return step + units * offload_miss_seconds(facts, SpecConfig{}, at, streams, 0);
        };
        const double drafts =
            (gain_of(runs.thinking, true, streams) + gain_of(runs.non_thinking, false, streams)) /
            2;
        out.asked = std::log(drafts * step_with(alone) / step_with(price));
        out.mean += load_weight(loads, i) * out.asked;
        weight += load_weight(loads, i);
    }
    if (weight > 0) { out.mean /= weight; }
    return out;
}

struct DepthFactors {
    std::map<std::string, double> mean, asked; // SelectOptions::load_mean and load_asked
};

// What each configuration's one-request gain is multiplied by where a depth is chosen for all the
// loads of the server (SelectOptions::load_mean; load_asked: at the load asked for alone): its gain
// over them by load_weight (DECISIONS 352), each load at the depth the load table of a start with
// it runs there, over its one-request gain. A deeper verify's misses grow slower with the requests
// than a plain step's (they overlap), so a depth that is behind at one request can lead at eight. A
// depth that is slower at the load asked for by over kAskedLoadLoss than another of its drafter's
// is out: kOut. One factor common to the others raises them until the first is at its one-request
// gain at least: a depth that wins at one request and loses from two on is the table's to drop
// there (2:0), not a reason to run one request plain (RTX 4090 and 5070 Ti, Qwen4: -11 and -12 %).
// Raised each by itself they all came out at their one-request gains, and eight requests ran the
// depth of one (DECISIONS 355).
DepthFactors depth_factors(const Profile& p, const OffloadPrice& price, bool thinking) {
    constexpr double kOut = 1e-6; // a speed no candidate is taken at
    const std::vector<std::uint32_t> loads =
        server_loads(static_cast<std::uint32_t>(std::clamp(price.streams, 1, kPricedStreams)));
    if (loads.size() == 1) { return {}; }
    std::map<std::string, std::pair<double, OverLoads>> gains; // at one request; over the loads
    std::map<Mode, double> asked;                              // the best a drafter does there
    for (const auto& [label, by_streams] : p.joint_scale) {
        Choice runs;
        runs.config      = SpecConfig::parse(label);
        const auto one   = priced_gain(p, runs.config, std::nullopt);
        const auto table = facts_load_one(p, runs, thinking);
        if (!one || *one <= 0 || !table) { continue; }
        OverLoads over;
        for (std::size_t i = 0; i < loads.size(); ++i) {
            const auto streams = static_cast<std::int32_t>(loads[i]);
            SpecConfig at      = runs.config;
            for (const LoadBound& bound : *table) {
                if (bound.lanes <= streams) { at.k = std::min(runs.config.k, bound.depth); }
            }
            over.asked = 0; // plain decode's, or that of a round without a price
            if (i == 0) {
                over.asked = std::log(*one);
            } else if (const auto scale = p.joint_scale.find(at.label());
                       at.k > 0 && scale != p.joint_scale.end()) {
                const auto gain  = priced_gain(p, at, std::nullopt);
                const auto joint = scale->second.find(streams);
                if (gain && *gain > 0 && joint != scale->second.end() && joint->second > 0) {
                    over.asked = std::log(*gain * joint->second);
                }
            }
            over.mean += load_weight(loads, i) * over.asked;
        }
        gains[label]     = {std::log(*one), over};
        const auto known = asked.find(runs.config.mode);
        if (known == asked.end() || over.asked > known->second) {
            asked[runs.config.mode] = over.asked;
        }
    }
    const auto holds = [&](const std::string& label, const OverLoads& over) {
        return over.asked >= asked.at(SpecConfig::parse(label).mode) - kAskedLoadLoss;
    };
    double first = -std::numeric_limits<double>::infinity(), raise = 0; // in ln
    for (const auto& [label, gain] : gains) {
        const auto& [one, over] = gain;
        if (holds(label, over) && over.mean > first) {
            first = over.mean;
            raise = std::max(0.0, one - over.mean);
        }
    }
    DepthFactors factors;
    for (const auto& [label, gain] : gains) {
        const auto& [one, over] = gain;
        factors.mean[label]     = holds(label, over) ? std::exp(over.mean - one + raise) : kOut;
        factors.asked[label]    = std::exp(over.asked - one);
    }
    return factors;
}

} // namespace

double offload_round_seconds(const RoundFacts& facts, const SpecConfig& config,
                             const OffloadPrice& price, std::int32_t streams, double drafted,
                             std::int32_t sides) {
    if (!offload_priced(facts, price)) { return 0; }
    return offload_miss_seconds(facts, config, price, streams, drafted < 0 ? config.k : drafted,
                                sides);
}

double offload_copy_seconds(const RoundFacts& facts, const SpecConfig& config,
                            const OffloadPrice& price, std::int32_t streams, double drafted) {
    if (!offload_priced(facts, price)) { return 0; }
    const PassFacts& verify = facts.target;
    const double routed     = double(verify.experts_used) / double(verify.experts);
    const double further = std::max(0.0, moe_call_spread(routed, 1.0 + kCopyRoundDrafts, streams) -
                                             moe_call_spread(routed, 1.0 + drafted, streams));
    const double lacks   = 1 - std::clamp(cache_fraction_of(price, config), 0.0, 1.0);
    const double missed =
        std::min(1.0, std::pow(double(std::max(1, streams)), price.misses.growth) *
                          price.misses.copy_share * std::pow(lacks, price.misses.copy_power));
    return verify.expert_bytes * verify.expert_runs * routed * further * missed /
           price.link_bytes_per_s;
}

bool price_expert_offload(Profile& p, const RoundFacts& facts, const CardRates& card,
                          const OffloadPrice& price, const SelectOptions& options) {
    if (!offload_priced(facts, price)) { return false; }
    const bool inferred = measure_by_choices(p);
    // The bounds without the offload cap those with it (Profile::load_cap).
    p.load_asked = 0;
    p.load_cap   = facts_load(p);
    p.load_asked = std::clamp(price.streams, 1, kPricedStreams);
    const auto own = plain_step_of(p, facts, card);
    if (!own) { return false; }
    const auto [plain, units] = *own;
    std::set<std::string> plain_sections; // the corpus sections with a plain decode
    for (const auto& m : p.measurements) {
        if (!m.config.enabled() && m.tokens > 0) { plain_sections.insert(m.family); }
    }
    // What the misses of one round take, in those seconds: its verify's 1 + `drafted` rows with
    // `sides` side drafts beside them.
    const auto missed = [&](const SpecConfig& config, std::int32_t streams, double drafted,
                            std::int32_t sides = 0) {
        return units * offload_round_seconds(facts, config, price, streams, drafted, sides);
    };
    // Each configuration's drafted rows a round as the profile measured them (pooled over its
    // sections); its depth where it measured none.
    std::map<std::string, std::pair<double, double>> measured;
    for (const auto& m : p.measurements) {
        if (m.config.enabled() && m.rounds > 0) {
            auto& d = measured[m.config.label()];
            d.first += double(m.drafted);
            d.second += double(m.rounds);
        }
    }
    const auto drafted_of = [&](const SpecConfig& config) {
        const auto d = measured.find(config.label());
        return d != measured.end() ? d->second.first / d->second.second : double(config.k);
    };
    const auto plain_step = [&](std::int32_t streams) {
        const auto over = p.plain_step_scale.find(streams);
        return plain * (streams > 1 && over != p.plain_step_scale.end() ? over->second : 1.0);
    };
    // The round of the chains alone without misses, by label and streams: a price holds the
    // columns a server gives the round, over what they add to the chain's tokens
    // (Profile::round_price_one). They are chosen anew below, for a side draft misses experts too.
    std::map<std::string, std::map<std::int32_t, double>> chains;
    for (const auto& [label, by_streams] : p.joint_scale) {
        const auto one = p.round_price_one.find(label);
        if (one == p.round_price_one.end() || one->second <= 0) { continue; }
        const SpecConfig config = SpecConfig::parse(label);
        const auto chain        = [&](std::int32_t streams, double round) {
            const ColumnsServed columns = columns_served(p, config, streams);
            chains[label][streams] = round * plain_step(streams) * columns.yield / columns.over;
        };
        chain(1, one->second);
        for (const auto& [streams, scale] : by_streams) {
            if (scale > 0) { chain(streams, one->second / scale); }
        }
    }
    std::vector<ColumnsServed> was;
    for (const auto& m : p.measurements) {
        was.push_back(m.config.enabled() ? columns_served(p, m.config, 1, &m) : ColumnsServed{});
    }
    for (auto& [label, by_streams] : p.side_price) {
        const SpecConfig config = SpecConfig::parse(label);
        const double drafted    = drafted_of(config);
        for (auto& [streams, over] : by_streams) {
            const auto chain = chains[label].find(streams);
            if (chain == chains[label].end()) { continue; }
            const double alone = chain->second + missed(config, streams, drafted);
            // Copies verify kCopyRoundDrafts drafts a row (priced_copy_tokens).
            if (const auto wide = std::size_t(std::max(0, kCopyRoundDrafts - config.k));
                wide > 0 && wide <= over.size()) {
                const double further =
                    units * offload_copy_seconds(facts, config, price, streams, drafted);
                p.copy_price[label][streams] =
                    (over[wide - 1] * chain->second + missed(config, streams, drafted) + further) /
                    alone;
            }
            for (std::size_t i = 0; i < over.size(); ++i) {
                over[i] = (over[i] * chain->second +
                           missed(config, streams, drafted, static_cast<std::int32_t>(i) + 1)) /
                          alone;
            }
        }
    }
    // The rounds of a chain that stopped itself miss the experts of its own drafts, of those and of
    // the columns beside them: one request's round is the mix of these lengths (columns_served).
    for (auto& [label, by_drafts] : p.stopped_price) {
        const auto own = chains.find(label);
        if (own == chains.end()) { continue; }
        const SpecConfig config = SpecConfig::parse(label);
        const double round      = own->second.at(1);
        const double alone      = round + missed(config, 1, drafted_of(config));
        for (std::size_t k = 0; k < by_drafts.size(); ++k) {
            SpecConfig chain = config;
            chain.k          = static_cast<std::int32_t>(k) + 1;
            for (std::size_t m = 0; m < by_drafts[k].size(); ++m) {
                double& over = by_drafts[k][m];
                over         = (over * round +
                        missed(chain, 1, double(chain.k), static_cast<std::int32_t>(m))) /
                       alone;
            }
        }
    }
    for (std::size_t i = 0; i < p.measurements.size(); ++i) {
        Measurement& m = p.measurements[i];
        if (!plain_sections.contains(m.family)) { continue; }
        if (!m.config.enabled()) {
            m.seconds += double(m.tokens) * missed(m.config, 1, 0);
            continue;
        }
        const double drafted =
            m.rounds > 0 ? double(m.drafted) / double(m.rounds) : double(m.config.k);
        const ColumnsServed columns = columns_served(p, m.config, 1, &m);
        m.seconds = (m.seconds / was[i].over + double(m.rounds) * missed(m.config, 1, drafted)) *
                    columns.over;
        m.tokens = std::llround(double(m.tokens) * columns.yield / was[i].yield);
    }
    // The joint verify's scale at C streams (R_1 / R_C, the load table's input) with the misses of
    // C requests in both: their distinct experts grow with the requests, and so does the share the
    // cache misses.
    for (auto& [label, by_streams] : p.joint_scale) {
        const auto own = chains.find(label);
        if (own == chains.end()) { continue; }
        const SpecConfig config = SpecConfig::parse(label);
        const double drafted    = drafted_of(config);
        const auto alone        = [&](std::int32_t streams) {
            return own->second.at(streams) + missed(config, streams, drafted);
        };
        const auto cost = [&](std::int32_t streams) {
            const ColumnsServed columns = columns_served(p, config, streams);
            return alone(streams) * columns.over / columns.yield /
                   (plain_step(streams) + missed(SpecConfig{}, streams, 0));
        };
        // A draft more decodes experts too, whose misses are in both rounds' price.
        if (const auto next = p.next_draft.find(label); next != p.next_draft.end()) {
            SpecConfig longer = config;
            ++longer.k;
            for (auto& [streams, over] : next->second) {
                if (!own->second.contains(streams)) { continue; }
                over = ((1.0 + over) * own->second.at(streams) +
                        missed(longer, streams, drafted + 1.0)) /
                           alone(streams) -
                       1.0;
            }
        }
        const double one = cost(1);
        for (auto& [streams, scale] : by_streams) {
            if (scale > 0) { scale = one / cost(streams); }
        }
        p.round_price_one.at(label) = one;
    }
    // Each depth weighed at what a start with it serves over the loads of this server.
    SelectOptions served = options;
    served.section_floor = 0.90;
    served.kind_gain     = 0; // the start is weighed whole, with and without the drafter, below
    const DepthFactors over_loads =
        depth_factors(p, price, options.thinking_share.value_or(p.thinking_share) > 0);
    served.load_mean  = over_loads.mean;
    served.load_asked = over_loads.asked;
    served.load_tie   = kDepthTie;
    // Depths that nobody measured on this card: the shallowest close to the best, as the registry's
    // choices for such cards are taken. Six inferred drafts served 3 % less than five measured.
    if (inferred) { served.portable_within = SelectOptions{}.portable_within; }
    p.served.reset();
    p.portable.reset();
    select(p, served);
    if (inferred && p.portable) {
        p.overall      = p.portable->overall;
        p.thinking     = p.portable->thinking;
        p.non_thinking = p.portable->non_thinking;
        p.served.reset();
        p.portable.reset();
    }
    const ServedChoices runs = engine_runs(p);
    p.drafter_start          = 0;
    p.drafter_start_asked    = 0;
    bool pays                = true; // a start with the drafter against one without
    if ((runs.overall.config.enabled() || runs.thinking.config.enabled() ||
         runs.non_thinking.config.enabled()) &&
        price.plain_fraction > price.cache_fraction) {
        const OverLoads gain  = drafter_start_gain(p, runs, facts, price, plain, units);
        p.drafter_start       = std::exp(gain.mean);
        p.drafter_start_asked = std::exp(gain.asked);
        pays                  = first_over_loads({{}, gain}, 1) == 1;
    }
    if (!pays) {
        served.min_gain = std::numeric_limits<double>::infinity();
        p.served.reset();
        p.portable.reset();
        p.fit_fallback.reset();
        select(p, served);
        for (auto& drafter : p.drafters) {
            if (drafter.status == "rejected") {
                drafter.reason = "a start without it serves the requests asked for faster: its "
                                 "weights and experts take the expert cache's room";
            }
        }
    }
    // The fit fallback's cached speed and floor (gain_of prefers them to the measurements) from
    // the priced measurements too; one the profile did not measure keeps no cached speed, so its
    // gain is the priced measurements' (measured_gain).
    if (p.fit_fallback && p.fit_fallback->config.enabled()) {
        const std::string drafter = p.fit_fallback->drafter;
        if (auto priced = measured_choice(p, p.fit_fallback->config)) {
            *p.fit_fallback         = *priced;
            p.fit_fallback->drafter = drafter;
        } else {
            p.fit_fallback->tok_s = p.fit_fallback->plain_tok_s = 0;
        }
    }
    return true;
}

std::optional<double> start_rate(Profile p, const RoundFacts& facts, const CardRates& card,
                                 OffloadPrice price, bool drafts, const SelectOptions& options) {
    measure_by_choices(p);
    const auto own = plain_step_of(p, facts, card);
    if (!own && !p.in_plain_steps) {
        // Nothing says what its drafter gains. Both starts as plain decode, by this card's step.
        if (!drafts) { price.cache_fraction = price.plain_fraction; }
        const auto step = StepPrices(facts, card).plain(price.streams);
        if (!step || *step <= 0) { return std::nullopt; }
        const double missed = offload_priced(facts, price)
                                  ? offload_miss_seconds(facts, {}, price, price.streams, 0)
                                  : 0;
        return *step / (*step + missed);
    }
    if (!own) { return std::nullopt; }
    if (!offload_priced(facts, price)) {
        price.cache_fraction = price.plain_fraction = price.link_bytes_per_s = 1; // nothing misses
    } else if (!price_expert_offload(p, facts, card, price, options)) {
        return std::nullopt;
    }
    const ServedChoices runs = drafts ? engine_runs(p) : ServedChoices{};
    if (!runs.overall.config.enabled() && !runs.thinking.config.enabled() &&
        !runs.non_thinking.config.enabled()) {
        price.cache_fraction = price.plain_fraction; // what the start without one holds
    }
    price.plain_fraction = 1;
    return std::exp(drafter_start_gain(p, runs, facts, price, own->seconds, own->units).asked);
}

} // namespace ninferno::spec
