#include "spec/offload_price.h"

#include "spec/config.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>

namespace ninferno::spec {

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

} // namespace ninferno::spec
