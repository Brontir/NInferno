#include "spec/offload_price.h"

#include "spec/config.h"
#include "spec/moe_spread.h"
#include "spec/pairs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno::spec {

OffloadMisses offload_misses(std::string_view model_type) noexcept {
    // Fitted: tests/test_spec_step_exam.cpp prints a refit (--fit).
    constexpr std::array<std::pair<std::string_view, OffloadMisses>, 6> kCounted{{
        {"gemma4_text", {0.506, 2.46}},
        {"inkling2_text", {0.427, 2.31}},
        {"moe_decoder", {0.574, 1.97}},
        {"nemotron_h", {0.546, 1.69}},
        {"qwen3_5_moe_text", {0.449, 2.5}},
        {"qwen4_moe_text", {0.331, 2.47}},
    }};
    for (const auto& [type, misses] : kCounted) {
        if (type == model_type) { return misses; }
    }
    return kOffloadMisses;
}

double offload_miss_share(double cache_fraction, const OffloadMisses& misses, std::int32_t streams,
                          double added) noexcept {
    const double lacks = 1 - std::clamp(cache_fraction, 0.0, 1.0);
    if (lacks <= 0) { return 0; }
    const double first = misses.share * std::pow(lacks, misses.power);
    const double further =
        kOffloadMissAdded * std::pow(lacks, kOffloadMissAddedPower * misses.power);
    return std::min(1.0, std::pow(double(std::max(1, streams)), kOffloadMissStreams) *
                             ((1 - added) * first + added * further));
}

namespace {

// The bytes one call of `pass` reads over PCIe: its distinct experts (moe_call_spread) times
// the share the cache misses of them, at the pass's bytes an expert. The cache holds the same share
// of a drafter's experts as of the target's: each layer has its part of the slots.
double offload_call_bytes(const PassFacts& pass, double rows, std::int32_t streams,
                          const OffloadPrice& price) {
    // A dense pass (Gemma 4's assistant drafter) reads no routed experts: nothing to miss.
    if (pass.experts <= 0 || pass.experts_used <= 0 || pass.expert_bytes <= 0) { return 0; }
    const double routed = double(pass.experts_used) / double(pass.experts);
    const double read   = moe_call_spread(routed, rows, streams);
    const double added  = 1 - moe_call_spread(routed, 1, streams) / read;
    return pass.expert_bytes * routed * read *
           offload_miss_share(price.cache_fraction, price.misses, streams, added);
}

// The seconds a round of `config` over `streams` requests spends copying its misses (plain decode:
// config {}): the verify's 1 + `drafted` rows, each drafter pass its own rows.
double offload_miss_seconds(const RoundFacts& facts, const SpecConfig& config, OffloadPrice price,
                            std::int32_t streams, double drafted) {
    if (config.enabled()) {
        const auto own = price.drafter_fraction.find(mode_name(config.mode));
        if (own != price.drafter_fraction.end()) { price.cache_fraction = own->second; }
    }
    const auto d =
        config.enabled() ? facts.drafters.find(mode_name(config.mode)) : facts.drafters.end();
    double missed =
        offload_call_bytes(facts.target, config.enabled() ? 1 + drafted : 1, streams, price);
    if (d != facts.drafters.end()) {
        const int passes = d->second.per_draft ? config.k : 1;
        missed += passes * offload_call_bytes(d->second.pass, d->second.rows, streams, price);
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

// The rate of a start that serves `runs`, under the profile's load bounds, over that of one without
// the drafter and with the cache it leaves (OffloadPrice::plain_fraction): the mean of one, two,
// four and eight requests as far as the server takes them, the loads the pool rule weighs, half of
// them thinking. `plain`: a plain step without misses in the profile's seconds; `units`: those
// seconds over this card's.
double drafter_start_gain(const Profile& p, const ServedChoices& runs, const RoundFacts& facts,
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
    double sum = 0;
    int loads  = 0;
    for (const std::int32_t streams : {1, 2, 4, 8}) {
        if (streams > std::max(1, price.streams)) { break; }
        const auto over = p.plain_step_scale.find(streams);
        if (streams > 1 && over == p.plain_step_scale.end()) { continue; }
        const double step    = plain * (streams > 1 ? over->second : 1.0);
        const auto step_with = [&](const OffloadPrice& at) {
            return step + units * offload_miss_seconds(facts, SpecConfig{}, at, streams, 0);
        };
        const double drafts =
            (gain_of(runs.thinking, true, streams) + gain_of(runs.non_thinking, false, streams)) /
            2;
        sum += drafts * step_with(alone) / step_with(price);
        ++loads;
    }
    return loads > 0 ? sum / loads : 1.0;
}

} // namespace

double offload_round_seconds(const RoundFacts& facts, const SpecConfig& config,
                             const OffloadPrice& price, std::int32_t streams, double drafted) {
    if (!offload_priced(facts, price)) { return 0; }
    return offload_miss_seconds(facts, config, price, streams, drafted < 0 ? config.k : drafted);
}

bool price_expert_offload(Profile& p, const RoundFacts& facts, const CardRates& card,
                          const OffloadPrice& price, const SelectOptions& options) {
    if (!offload_priced(facts, price)) { return false; }
    // The bounds without the offload cap those with it (Profile::load_cap).
    p.load_cap = facts_load(p);
    // A plain step's seconds as the profile holds each corpus section's.
    std::map<std::string, double> step;
    for (const auto& m : p.measurements) {
        if (!m.config.enabled() && m.tokens > 0) { step[m.family] = m.seconds / double(m.tokens); }
    }
    if (step.empty()) { return false; }
    // The misses in the profile's seconds: this card's own, or plain steps
    // (Profile::in_plain_steps), of which one is what this card takes for it.
    const double plain = step.begin()->second;
    double units       = 1.0;
    if (p.in_plain_steps) {
        const auto here = StepPrices(facts, card).plain();
        if (!here || *here <= 0) { return false; }
        units = plain / *here;
    }
    for (auto& m : p.measurements) {
        if (!step.contains(m.family)) { continue; }
        const double drafted =
            m.config.enabled() && m.rounds > 0 ? double(m.drafted) / double(m.rounds) : -1.0;
        m.seconds += units * offload_round_seconds(facts, m.config, price, 1, drafted) *
                     double(m.config.enabled() ? m.rounds : m.tokens);
    }
    // The joint verify's scale at C streams (R_1 / R_C, the load table's input) with the misses of
    // C requests in both: their distinct experts grow with the requests, and so does the share the
    // cache misses. Each configuration's drafted rows a round as the profile measured them (pooled
    // over its sections); its depth where it measured none.
    std::map<std::string, std::pair<double, double>> drafted_of;
    for (const auto& m : p.measurements) {
        if (m.config.enabled() && m.rounds > 0) {
            auto& d = drafted_of[m.config.label()];
            d.first += double(m.drafted);
            d.second += double(m.rounds);
        }
    }
    // A round's price there is over what its columns add to the chain's tokens
    // (Profile::round_price_one), and so are its misses.
    const auto miss = [&](const SpecConfig& config, std::int32_t streams, double drafted) {
        return units * offload_round_seconds(facts, config, price, streams, drafted) /
               columns_served(p, config, streams).yield;
    };
    for (auto& [label, by_streams] : p.joint_scale) {
        const auto one = p.round_price_one.find(label);
        if (one == p.round_price_one.end() || one->second <= 0) { continue; }
        const SpecConfig config = SpecConfig::parse(label);
        const auto measured     = drafted_of.find(label);
        const double drafted    = measured != drafted_of.end() && measured->second.second > 0
                                      ? measured->second.first / measured->second.second
                                      : double(config.k);
        const double r1 =
            (one->second * plain + miss(config, 1, drafted)) / (plain + miss(SpecConfig{}, 1, 0));
        // A draft more decodes experts too, whose misses are in both rounds' price.
        const auto next     = p.next_draft.find(label);
        const auto one_more = [&](std::int32_t streams, double round) {
            if (next == p.next_draft.end()) { return; }
            const auto over = next->second.find(streams);
            if (over == next->second.end()) { return; }
            SpecConfig longer = config;
            ++longer.k;
            over->second = ((1.0 + over->second) * round + miss(longer, streams, drafted + 1.0)) /
                               (round + miss(config, streams, drafted)) -
                           1.0;
        };
        one_more(1, one->second * plain);
        // So does a column beside a chain that stopped itself.
        if (const auto stopped = p.stopped_price.find(label); stopped != p.stopped_price.end()) {
            const ColumnsServed columns = columns_served(p, config, 1);
            const double round          = one->second * plain * columns.yield / columns.over;
            const auto missed           = [&](const SpecConfig& c, double verified) {
                return units * offload_round_seconds(facts, c, price, 1, verified);
            };
            const double whole = round + missed(config, drafted);
            for (std::size_t k = 0; k < stopped->second.size(); ++k) {
                SpecConfig chain = config;
                chain.k          = static_cast<std::int32_t>(k) + 1;
                for (std::size_t m = 0; m < stopped->second[k].size(); ++m) {
                    double& over = stopped->second[k][m];
                    over         = (over * round +
                            missed(chain, moe_chain_rows(double(k + 1 + m), double(m)))) /
                           whole;
                }
            }
        }
        for (auto& [streams, scale] : by_streams) {
            if (scale <= 0) { continue; }
            const auto ps        = p.plain_step_scale.find(streams);
            const double plain_c = plain * (ps != p.plain_step_scale.end() ? ps->second : 1.0);
            one_more(streams, one->second / scale * plain_c);
            const double rc = (one->second / scale * plain_c + miss(config, streams, drafted)) /
                              (plain_c + miss(SpecConfig{}, streams, 0));
            scale = r1 / rc;
        }
        one->second = r1;
    }
    // Each depth weighed at its gain's mean over one to eight requests where that is above its
    // one-request gain (SelectOptions::load_mean): under offload a deeper verify's misses grow
    // slower with the requests than a plain step's (they overlap), so a depth that loses at one
    // request can win from two on. Never below: a depth that wins at one request and loses from
    // two on is the load bounds' to drop there (2:0), not a reason to run one request plain
    // (RTX 4090 and 5070 Ti, Qwen4: weighed at the mean, C1 ran plain, -11 and -12 %).
    SelectOptions served = options;
    served.section_floor = 0.90;
    for (const auto& [label, by_streams] : p.joint_scale) {
        double sum = 1;
        int n      = 1;
        for (const auto& [streams, scale] : by_streams) {
            if (streams >= 2 && streams <= 8 && scale > 0) {
                sum += scale;
                ++n;
            }
        }
        served.load_mean[label] = std::max(1.0, sum / n);
    }
    p.served.reset();
    p.portable.reset();
    select(p, served);
    const ServedChoices runs = engine_runs(p);
    p.drafter_start          = 0;
    if ((runs.overall.config.enabled() || runs.thinking.config.enabled() ||
         runs.non_thinking.config.enabled()) &&
        price.plain_fraction > price.cache_fraction) {
        p.drafter_start = drafter_start_gain(p, runs, facts, price, plain, units);
    }
    if (p.drafter_start > 0 && p.drafter_start < 1) {
        served.min_gain = std::numeric_limits<double>::infinity();
        p.served.reset();
        p.portable.reset();
        p.fit_fallback.reset();
        select(p, served);
        for (auto& drafter : p.drafters) {
            if (drafter.status == "rejected") {
                drafter.reason = "a start without it serves one to eight requests faster: its "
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

} // namespace ninferno::spec
