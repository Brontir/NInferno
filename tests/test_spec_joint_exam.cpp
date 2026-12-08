// The speculation price against the stands (#1471, DECISIONS 116): the lab registry's pairs priced
// for each stand's card as a plan prices them (spec::pair_choice on the card's key, the joint
// verify by spec::price_load on its rates), beside what the stand measured
// (tests/fixtures/spec_load/joint_exam.json, written by tools/fits/round_cost/joint_exam.py from
// the stands' lx sweeps and server logs; no number here is typed by hand):
//   - a round's price at one request R_1 within 5 % of the stand's (E x plain decode's tok/s a
//     request over the configuration's);
//   - the joint verify's R_1 / R_C within 8 % of the stand's where it verifies at most
//     kPricedVerifyRows rows (C x (k + 1) <= 8: mtp:2 and mtp:3 at two streams; past them the
//     numerator's tiles are step 2 of #1471, not this law);
//   - at each count the depth the price ranks first (plain decode among them, and at C >= 2 the
//     depths within kPricedVerifyRows rows) runs within 3 % of the fastest the stand measured
//     among those;
//   - a model priced from its siblings (no pair of its own weights): its one-request gain within
//     15 % of the stand's (its rounds are priced on a sibling's facts, so R_1 is not examined).
// A cell the law does not yet meet is listed in kKnown with its cause (strict: a listed cell that
// passes fails the test, so the list shrinks as the law does). No GPU.

#include "core/hub_revision.h"
#include "core/machine_facts.h"
#include "spec/pairs.h"
#include "spec/registry.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sp = ninferno::spec;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// The cells the law does not meet yet, each with its cause (#1471's audit; key: host,
// quantization, configuration or count, check).
struct Known {
    const char* key;
    const char* cause;
};
constexpr Known kKnown[] = {
    {"l5070 Q4_K_M mtp:5+head R_1",
     "the facts +6 % over the stand at 6 rows on the RTX 5070 Ti (gb20x's one small-T eta; the "
     "audit's item 1 exception): step 2's route times"},
    {"l3060 Q4_K_M mtp:3+head C2 R1/RC",
     "the stand's plain step at C2 (1.12 one-request steps) above its C3's (1.11): R_1 / R_C 1.03 "
     "measured, a noisy cell"},
    {"l2080 Q4_K_M C1 pick",
     "the tokens a round of the lab's section mix rise slower with depth than the chat's (the "
     "audit's item 4): mtp:3 priced first, mtp:4 4 % faster"},
};
int known_open = 0;

// expect() for the cell `key`: a known cell reports its cause instead of failing, and fails once
// it is met (the list is then stale).
void check(bool ok, const std::string& key, const std::string& what) {
    for (const Known& k : kKnown) {
        if (key != k.key) { continue; }
        if (ok) {
            std::cerr << "FAIL: a known cell is met, drop it from kKnown: " << key << '\n';
            ++failures;
        } else {
            std::cout << "   known: " << key << ": " << k.cause << '\n';
            ++known_open;
        }
        return;
    }
    expect(ok, what);
}

constexpr double kRoundTolerance = 0.05; // R_1
constexpr double kJointTolerance = 0.08; // R_1 / R_C within kPricedVerifyRows rows
constexpr double kPickRegret     = 0.03; // the depth the price ranks first
constexpr double kSiblingGain    = 0.15; // a sibling-priced model's one-request gain

// A stand's card as a plan keys it: its class, chip and arch, its rates (the board's facts row).
sp::GpuKey key_of_board(std::uint32_t pci) {
    const ninferno::GpuFactsRow* row = ninferno::find_gpu_facts(pci);
    sp::GpuKey g;
    if (row == nullptr) { return g; }
    const int cc         = row->major * 10 + row->minor;
    g.chain              = {row->chip + ":" + std::to_string(row->sms) + "sm", row->chip,
                            "sm" + std::to_string(cc), "*"};
    g.own_keys           = 3;
    g.memory_bytes       = static_cast<std::uint64_t>(row->vram_gib * double(1ull << 30));
    g.sms                = row->sms;
    g.compute_capability = cc;
    g.sm_clock_khz       = row->boost_mhz * 1000;
    g.dram_gbps          = row->bus_bits / 8.0 * row->gbps;
    g.nvfp4              = cc >= 120;
    g.mma_slow           = row->mma_slow;
    return g;
}

std::string pct(double a, double b) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%+.1f %%", 100 * (a / b - 1));
    return buf;
}

} // namespace

int main() {
    std::ifstream in(std::string(NINFERNO_SOURCE_DIR) + "/tests/fixtures/spec_load/joint_exam.json");
    const nlohmann::json exam = nlohmann::json::parse(in);
    const auto& registry      = sp::Registry::builtin();
    int r1_cells = 0, joint_cells = 0, pick_cells = 0;
    for (const auto& row : exam.at("rows")) {
        const std::string host  = row.at("host");
        const auto& model       = row.at("model");
        const std::string quant = model.at("quant");
        const std::string name  = host + " " + quant;
        const auto pci = static_cast<std::uint32_t>(std::stoul(row.at("board").get<std::string>(), nullptr, 16));
        const sp::GpuKey gpu = key_of_board(pci);
        const sp::CardRates card = sp::card_rates(gpu);
        expect(card.known(), name + ": the card's rates are known");
        const std::string repo =
            ninferno::HubRevision{model.at("repo"), model.at("commit")}.id();
        const auto choice = sp::pair_choice(
            registry.pairs(), model.at("weights").get<std::string>(), model.at("engine").get<std::string>(),
            model.at("kinds").get<std::vector<std::string>>(), sp::label_bits(quant),
            sp::gpu_generation(gpu), {}, {}, repo, &gpu);
        expect(choice.has_value() && choice->facts.has_value(), name + ": the registry prices it");
        if (!choice || !choice->facts) { continue; }
        sp::Profile profile = choice->profile;
        // The joint verify as a plan prices it: the resolved facts on the card's rates.
        sp::price_load(profile, *choice->facts, card, nullptr);
        const bool own = choice->step == sp::PairStep::Own;
        const auto costs = sp::profile_round_costs(profile);
        std::cout << name << ": " << choice->source << '\n';
        const auto gain = [&](const sp::SpecConfig& c) -> std::optional<double> {
            if (const auto g = sp::measured_gain(profile, c, std::nullopt)) { return g; }
            if (profile.overall.config == c) { return profile.overall.speedup(); }
            return std::nullopt;
        };
        const auto scale = [&](const std::string& label, int streams) -> std::optional<double> {
            const auto by = profile.joint_scale.find(label);
            if (by == profile.joint_scale.end()) { return std::nullopt; }
            const auto at = by->second.find(streams);
            return at == by->second.end() ? std::nullopt : std::optional<double>(at->second);
        };
        for (const auto& [cfg, m] : row.at("configs").items()) {
            const std::string label = m.at("label");
            const auto config       = sp::SpecConfig::parse(label);
            const auto g            = gain(config);
            std::cout << "   " << label << ": gain " << (g ? std::to_string(*g) : "-") << " stand "
                      << m.at("gain").get<double>();
            if (own && m.contains("r1")) {
                const double stand = m.at("r1");
                const auto priced  = costs.find(label);
                const bool ok      = priced != costs.end() &&
                                std::abs(priced->second / stand - 1) <= kRoundTolerance;
                std::cout << " | R_1 " << (priced != costs.end() ? std::to_string(priced->second) : "-")
                          << " stand " << stand
                          << (priced != costs.end() ? " " + pct(priced->second, stand) : "");
                check(ok, name + " " + label + " R_1",
                      name + " " + label + ": R_1 within 5 % of the stand's");
                ++r1_cells;
            }
            if (!own) {
                const double stand = m.at("gain");
                expect(g && std::abs(*g / stand - 1) <= kSiblingGain,
                       name + " " + label + ": a sibling's one-request gain within 15 % of the stand's" +
                           (g ? " (" + pct(*g, stand) + ")" : " (not priced)"));
            }
            for (const auto& [c, stand] : m.at("r1_rc").items()) {
                const int streams = std::stoi(c);
                if (streams * (config.k + 1) > sp::kPricedVerifyRows) { continue; }
                const auto priced = scale(label, streams);
                std::cout << " | R1/RC C" << streams << " "
                          << (priced ? std::to_string(*priced) : "-") << " stand "
                          << stand.get<double>()
                          << (priced ? " " + pct(*priced, stand.get<double>()) : "");
                check(priced && std::abs(*priced / stand.get<double>() - 1) <= kJointTolerance,
                      name + " " + label + " C" + c + " R1/RC",
                      name + " " + label + " C" + c + ": R_1 / R_C within 8 % of the stand's");
                ++joint_cells;
            }
            std::cout << '\n';
        }
        // The depth each count's price ranks first, against the stand's fastest among the same.
        for (const auto& [c, plain_rate] : row.at("plain_rate").items()) {
            const int streams = std::stoi(c);
            std::string best = "plain", pick = "plain";
            double best_rate = plain_rate.get<double>(), pick_price = 1.0;
            std::map<std::string, double> rate{{"plain", best_rate}};
            for (const auto& [cfg, m] : row.at("configs").items()) {
                const auto config = sp::SpecConfig::parse(m.at("label").get<std::string>());
                if (streams > 1 && streams * (config.k + 1) > sp::kPricedVerifyRows) { continue; }
                if (!m.at("rate").contains(c)) { continue; }
                const double r = m.at("rate").at(c);
                rate[cfg]      = r;
                if (r > best_rate) {
                    best_rate = r;
                    best      = cfg;
                }
                const auto g = gain(config);
                const auto s = streams == 1 ? std::optional<double>(1.0) : scale(config.label(), streams);
                if (g && s && *g * *s > pick_price) {
                    pick_price = *g * *s;
                    pick       = cfg;
                }
            }
            if (rate.size() < 2) { continue; }
            const double regret = 1 - rate.at(pick) / best_rate;
            char line[160];
            std::snprintf(line, sizeof line, "   C%d: priced first %s, the stand's fastest %s: regret %.1f %%\n",
                          streams, pick.c_str(), best.c_str(), 100 * regret);
            std::cout << line;
            check(regret <= kPickRegret, name + " C" + c + " pick",
                  name + " C" + c + ": the priced pick " + pick +
                      " within 3 % of the stand's fastest " + best);
            ++pick_cells;
        }
    }
    expect(r1_cells >= 20 && joint_cells >= 10 && pick_cells >= 14,
           "the exam covers the stands' cells (" + std::to_string(r1_cells) + " R_1, " +
               std::to_string(joint_cells) + " R_1 / R_C, " + std::to_string(pick_cells) + " picks)");
    std::cout << "known cells open: " << known_open << " of " << std::size(kKnown) << '\n';
    std::cout << (failures == 0 ? "spec joint exam: ok\n" : "spec joint exam: FAILED\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
