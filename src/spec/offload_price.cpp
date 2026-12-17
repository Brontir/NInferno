#include "spec/offload_price.h"

#include "spec/config.h"
#include "spec/pairs.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>

namespace ninferno::spec {

double offload_call_spread(const PassFacts& pass, double rows, std::int32_t streams) noexcept {
    if (pass.experts <= 0 || pass.experts_used <= 0) { return 0; }
    const double u = double(pass.experts_used) / double(pass.experts);
    // Routing is skewed: draws land on a pool smaller than the experts (v > u).
    const double v = std::min(0.99, 0.719 * std::pow(u, 0.577));
    const double n = double(std::max(1, streams)) * (1 + 0.649 * std::max(0.0, rows - 1));
    return (1 - std::pow(1 - v, n)) / v;
}

double offload_miss_share(double cache_fraction, double routed, std::int32_t streams, double rows,
                          bool drafter_experts) noexcept {
    const double c = std::clamp(cache_fraction, 0.0, 1.0);
    if (c >= 1) { return 0; }
    return std::min(1.0,
                    0.377 * std::pow(1 - c, 2.883) * std::pow(std::max(1e-6, 32 * routed), 0.477) *
                        std::pow(double(std::max(1, streams)), 0.336) *
                        std::pow(std::max(1.0, rows), 0.148) * (drafter_experts ? 1.177 : 1.0));
}

namespace {

// The bytes one call of `pass` reads over PCIe: its distinct experts (offload_call_spread) times
// the share the cache misses of them, at the pass's bytes an expert.
double offload_call_bytes(const PassFacts& pass, double rows, std::int32_t streams,
                          double cache_fraction, bool drafter_experts) {
    // A dense pass (Gemma 4's assistant drafter) reads no routed experts: nothing to miss.
    if (pass.experts <= 0 || pass.experts_used <= 0 || pass.expert_bytes <= 0) { return 0; }
    const double routed = double(pass.experts_used) / double(pass.experts);
    return pass.expert_bytes * routed * offload_call_spread(pass, rows, streams) *
           offload_miss_share(cache_fraction, routed, streams, rows, drafter_experts);
}

// The seconds a round of `config` over `streams` requests spends copying its misses (plain decode:
// config {}): the verify's 1 + `drafted` rows, each drafter pass its own rows.
double offload_miss_seconds(const RoundFacts& facts, const SpecConfig& config,
                            const OffloadPrice& price, std::int32_t streams, double drafted) {
    const auto d =
        config.enabled() ? facts.drafters.find(mode_name(config.mode)) : facts.drafters.end();
    // A drafter reading routed experts of its own shares the cache with the trunk's layers.
    const bool drafter_experts = d != facts.drafters.end() && d->second.pass.experts > 0 &&
                                 d->second.pass.experts_used > 0 && d->second.pass.expert_bytes > 0;
    double missed = offload_call_bytes(facts.target, config.enabled() ? 1 + drafted : 1, streams,
                                       price.cache_fraction, drafter_experts);
    if (d != facts.drafters.end()) {
        const int passes = d->second.per_draft ? config.k : 1;
        missed += passes * offload_call_bytes(d->second.pass, d->second.rows, streams,
                                              price.cache_fraction, drafter_experts);
    }
    return missed / price.link_bytes_per_s;
}

// One request's plain step on `card` from the bytes and parameters a token reads: at the DRAM
// rate the card reaches, its operations (kappa) and its launches.
double pass_seconds(double bytes, double params, const CardRates& card, double plain_kernels) {
    if (card.dram_bytes_per_s <= 0) { return 0; }
    const double read =
        card.eta_dram > 0 ? card.eta_dram * card.dram_bytes_per_s : card.dram_bytes_per_s;
    return (bytes + card.kappa() * 2 * params) / read + plain_kernels * card.launch_seconds;
}

double offload_plain_seconds(const PassFacts& t, const CardRates& card, double plain_kernels) {
    const double active = double(t.experts_used) / double(t.experts);
    return pass_seconds(t.bytes + t.expert_bytes * active, t.params + t.expert_params * active,
                        card, plain_kernels);
}

bool offload_priced(const RoundFacts& facts, const OffloadPrice& price) {
    return facts.target.experts > 0 && facts.target.expert_bytes > 0 &&
           price.link_bytes_per_s > 0 && offload_miss_share(price.cache_fraction) > 0;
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
    // A plain step's seconds as the profile measured each corpus section and its kernels a step.
    std::map<std::string, std::pair<double, double>> step;
    for (const auto& m : p.measurements) {
        if (!m.config.enabled() && m.tokens > 0) {
            step[m.family] = {m.seconds / double(m.tokens),
                              m.graph_rounds > 0 ? double(m.graph_kernels) / double(m.graph_rounds)
                                                 : 0.0};
        }
    }
    if (step.empty()) { return false; }
    // This card's seconds in the profile's: the measured weights' plain pass on the board that
    // measured them over the served weights' on this card, both priced from facts (what the price
    // leaves out of either cancels). The card's own tune of the served weights: 1. RTX 5090
    // (Qwen4, its own lab card): the pass priced 1.6 ms against a measured 3.0 ms step, which as a
    // divisor doubled every miss; a UD-IQ3_XXS profile served for UD-Q4_K_M weights reads 11 %
    // fewer bytes a token than the served weights.
    double units         = 1;
    const double kernels = step.begin()->second.second;
    const double here    = offload_plain_seconds(facts.target, card, kernels);
    const CardRates lab  = p.lab_board != 0 ? card_rates_of_board(p.lab_board) : card;
    const double there   = p.lab_pass_bytes > 0
                               ? pass_seconds(p.lab_pass_bytes, p.lab_pass_params, lab, kernels)
                               : offload_plain_seconds(facts.target, lab, kernels);
    if (here > 0 && there > 0) { units = there / here; }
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
    const double plain = step.begin()->second.first;
    const auto miss    = [&](const SpecConfig& config, std::int32_t streams, double drafted) {
        return units * offload_round_seconds(facts, config, price, streams, drafted);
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
        for (auto& [streams, scale] : by_streams) {
            if (scale <= 0) { continue; }
            const auto ps        = p.plain_step_scale.find(streams);
            const double plain_c = plain * (ps != p.plain_step_scale.end() ? ps->second : 1.0);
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
    p.load_min_gain = 1.10;
    p.served.reset();
    p.portable.reset();
    select(p, served);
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
