// Speculation per measured pair (spec/pairs.h), on the lab's own spec-tune measurements
// (tests/fixtures/spec_pairs: Qwen3.5-9B with DFlash and MTP, gpt-oss-20b with DFlash, on an RTX
// 4070 Ti / 4090 (sm89) and an RTX 5070 Ti (sm120)).

#include "core/quant_label.h"
#include "core/hub_revision.h"
#include "spec/engine_support.h"
#include "spec/manifest.h"
#include "spec/pairs.h"
#include "spec/registry.h"
#include "spec/thinking_share.h"
#include "spec/round_cost.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <memory>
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

// A fixture as a record of this build's engine, whatever version measured it.
sp::MeasuredPair load(const std::string& name) {
    std::ifstream in(std::string(NINFERNO_SOURCE_DIR) + "/tests/fixtures/spec_pairs/" + name +
                     ".json");
    auto pair            = sp::parse_pair(nlohmann::json::parse(in));
    pair.tune.key.engine = sp::kSpecEngineVersion;
    return pair;
}

} // namespace

int main() {
    const auto ada_q4    = load("df9_89");            // 9B Q4_K_M + DFlash, RTX 4070 Ti
    const auto bw_q4     = load("edf_base_q4_120a");  // the same pair, RTX 5070 Ti
    const auto bw_q8     = load("edf_base_q8_120a");
    const auto bw_iq2    = load("edf_base_iq2_120a");
    const auto hauhau    = load("edf_hauhau_120a");   // a fine-tune of 9B, the base's DFlash
    const auto oss_bw    = load("gptoss_dflash");
    const auto oss_ada   = load("gptoss_dflash_89");
    const auto mtp_q4    = load("ev_base_q4_120a");
    const auto mtp_iq2   = load("ev_base_iq2_120a");

    // A pair's JSON reads back as it was written.
    {
        const auto again = sp::parse_pair(sp::pair_json(ada_q4));
        expect(again.target == ada_q4.target && again.generation == "sm89" &&
                   again.tune.measurements.size() == ada_q4.tune.measurements.size(),
               "a pair round-trips through its JSON");
    }
    // Nothing prices a step (no card asked, or no facts of the weights): the rounds are the lab
    // cards' own, in plain steps, so no choice drafts deeper than such a round carries to another
    // card (kPortableDepth) nor for a second request, however many cards agree on a deeper one (Ada
    // verifies the 9B's dflash:15 cheaply).
    {
        const auto one = sp::profile_for_target({&ada_q4});
        expect(one.thinking.config.enabled() && one.thinking.config.k <= sp::kPortableDepth,
               "one lab card: the portable depth: " + one.thinking.config.label());
        auto second         = ada_q4; // the same measurement on a second Ada card
        second.tune.key.gpu = "ad102:128sm";
        const auto two      = sp::profile_for_target({&ada_q4, &second});
        expect(two.thinking.config.enabled() && two.thinking.config.k <= sp::kPortableDepth,
               "two lab cards that agree: still the portable depth: " +
                   two.thinking.config.label());
        expect(two.load.size() == 1 && two.load[0].lanes == 2 && two.load[0].depth == 0,
               "one request at a time");
        expect(two.thinking.floor_tokens_per_round > 1.0,
               "a choice carries its break-even for the watchdog");
        expect(two.in_plain_steps && two.load_basis == "none",
               "its seconds count plain steps, its load bounds are nobody's price");
    }
    // The rounds nothing prices: per configuration the median of the lab cards that measured it
    // (two records of one card one card), whatever the records' order, and said so. The tokens a
    // round are every record's, pooled.
    {
        const auto on = [](sp::MeasuredPair p, const char* gpu, const char* gen, double scale) {
            p.tune.key.gpu = gpu;
            p.generation   = gen;
            for (auto& m : p.tune.measurements) {
                if (m.config.enabled()) { m.seconds *= scale; }
            }
            return p;
        };
        const auto a    = on(ada_q4, "ad104:60sm", "sm89", 1.0);
        const auto b    = on(ada_q4, "ad102:128sm", "sm89", 1.0);
        const auto c    = on(ada_q4, "ga106:28sm", "sm86", 1.2);
        const auto d    = on(ada_q4, "gb203:70sm", "sm120", 1.1);
        const auto e    = on(ada_q4, "gv100:80sm", "sm70", 1.3);
        const auto base = sp::profile_round_costs(a.tune);
        std::string note;
        const auto all  = sp::profile_for_target({&a, &b, &c, &d, &e}, {}, nullptr, &note);
        const auto cost = sp::profile_round_costs(all);
        bool median     = !cost.empty();
        for (const auto& [label, r] : cost) {
            median = median && std::abs(r / base.at(label) - 1.1) < 1e-9; // 1, 1, 1.1, 1.2, 1.3
        }
        expect(median, "no price: the median of every lab card's R");
        expect(note == "rounds: the median of 5 lab card(s) (no card rates)", "said so: " + note);
        const auto repeated = sp::profile_round_costs(sp::profile_for_target({&a, &a, &e}));
        expect(!repeated.empty() &&
                   std::abs(repeated.begin()->second / base.at(repeated.begin()->first) - 1.15) <
                       1e-9,
               "one card's record twice is one card (1, 1.3)");
        const std::vector<const sp::MeasuredPair*> records = {&a, &b, &c, &d, &e};
        std::vector<std::size_t> idx                       = {0, 1, 2, 3, 4};
        const auto json                                    = sp::to_json(all).dump();
        bool same                                          = true;
        do {
            std::vector<const sp::MeasuredPair*> shuffled;
            for (const auto i : idx) { shuffled.push_back(records[i]); }
            std::string n;
            same = same &&
                   sp::to_json(sp::profile_for_target(shuffled, {}, nullptr, &n)).dump() == json &&
                   n == note;
        } while (same && std::next_permutation(idx.begin(), idx.end()));
        expect(same, "the records' order never moves the profile or its source");
        // A configuration only some cards measured: the median of those that did, and it stays
        // whichever record sorts first.
        auto partial = on(ada_q4, "aa000:1sm", "sm86", 1.2);
        std::erase_if(partial.tune.measurements,
                      [](const auto& m) { return m.config.label() == "dflash:7"; });
        const auto some = sp::profile_round_costs(sp::profile_for_target({&a, &partial, &e}));
        expect(some.contains("dflash:7") &&
                   std::abs(some.at("dflash:7") / base.at("dflash:7") - 1.15) < 1e-9,
               "a configuration's median over the cards that measured it (1, 1.3)");
        // The tokens a round: a second card's record that accepted more moves the pair's.
        auto lucky = b;
        for (auto& m : lucky.tune.measurements) {
            if (m.config.label() == "dflash:7") { m.tokens *= 2; }
        }
        const auto tokens = [](const sp::Profile& p) {
            double n = 0, rounds = 0;
            for (const auto& m : p.measurements) {
                if (m.config.label() == "dflash:7") {
                    n += double(m.tokens);
                    rounds += double(m.rounds);
                }
            }
            return n / rounds;
        };
        expect(std::abs(tokens(sp::profile_for_target({&a, &lucky})) /
                            tokens(sp::profile_for_target({&a})) -
                        1.5) < 1e-9,
               "the tokens a round of every card's record, pooled");
    }
    // The rounds priced on the card asked from the facts of the weights (spec/round_cost.h), here
    // by a price of made-up numbers: the measured seconds do not matter, a deeper draft than
    // kPortableDepth may be chosen, and the load table is the joint rounds'.
    {
        auto pair = ada_q4;
        std::ifstream in(std::string(NINFERNO_SOURCE_DIR) + "/src/spec/data/drafter_registry.json");
        const auto registry = nlohmann::json::parse(in);
        for (const auto& pj : registry.at("pairs")) {
            const auto p = sp::parse_pair(pj);
            if (p.round_facts && p.round_facts->drafters.contains("dflash") &&
                p.target_repo.find("Qwen3.5-9B") != std::string::npos) {
                pair.round_facts = p.round_facts;
                break;
            }
        }
        expect(pair.round_facts.has_value(),
               "the registry has a Qwen3.5-9B pair with DFlash's facts");
        sp::GpuKey gpu;
        gpu.compute_capability = 89;
        gpu.sms                = 60;
        gpu.sm_clock_khz       = 2610000;
        gpu.dram_gbps          = 504;
        // Every row a hundredth of the matrix more: a deep verify costs next to nothing.
        sp::set_linear_price([](const sp::CardRates&, const sp::LinearGroup& g, std::int32_t rows) {
            return 1e-3 * double(g.n) * double(g.k) * (1 + 0.01 * rows);
        });
        std::string note;
        const auto cheap = sp::profile_for_target({&pair}, {}, &gpu, &note);
        expect(cheap.overall.config.k > sp::kPortableDepth && !cheap.in_plain_steps &&
                   cheap.load_basis == "facts" && note.starts_with("a plain step priced "),
               "priced: the deep draft where a verify's row is cheap: " +
                   cheap.overall.config.label() + " (" + note + ")");
        auto slower = pair; // what the lab card took is not read
        for (auto& m : slower.tune.measurements) { m.seconds *= m.config.enabled() ? 3 : 1; }
        expect(sp::to_json(sp::profile_for_target({&slower}, {}, &gpu)).dump() ==
                   sp::to_json(cheap).dump(),
               "priced: the measured seconds of a record do not matter");
        // The file that runs is priced by its own weights, the record's by the record's: here one
        // of matrices over eight times the rows, whose drafter is the record's.
        {
            sp::SelectOptions running;
            auto own = *pair.round_facts;
            own.drafters.clear();
            for (auto& g : own.target.linears) { g.n *= 8; }
            running.facts = std::make_shared<const sp::RoundFacts>(own);
            const auto mine =
                sp::profile_round_costs(sp::profile_for_target({&pair}, running, &gpu));
            const sp::StepPrices by_own(sp::facts_beside(own, *pair.round_facts),
                                        sp::card_rates(gpu)),
                by_record(*pair.round_facts, sp::card_rates(gpu));
            bool priced = !mine.empty();
            for (const auto& [label, cost] : mine) {
                const auto config = sp::SpecConfig::parse(label);
                const auto at = by_own.round_cost(config), record = by_record.round_cost(config);
                priced = priced && at && record && std::abs(cost / *at - 1) < 1e-9 &&
                         *record > 1.02 * cost;
            }
            expect(priced, "a file's rounds priced by its own weights, not by the record's");
        }
        // Two cards that measured one target, one of them through a proposal head: a start drafts
        // through its own artifact's, so it is one configuration, of both cards' tokens.
        {
            auto headed = pair;
            for (auto& m : headed.tune.measurements) {
                m.config.proposal_head = m.config.enabled();
                m.tokens += m.config.enabled() ? m.rounds : 0;
            }
            headed.tune.proposal_rows.rows["dflash"] = 32768;
            headed.tune.key.gpu                      = "gb203:70sm";
            const auto tokens                        = [](const sp::Profile& p, bool head) {
                double n = 0, rounds = 0;
                for (const auto& m : p.measurements) {
                    if (!m.config.enabled()) { continue; }
                    if (m.config.proposal_head != head) { return 0.0; }
                    n += double(m.tokens);
                    rounds += double(m.rounds);
                }
                return n / rounds;
            };
            sp::SelectOptions started;
            started.proposal_rows   = headed.tune.proposal_rows;
            const auto through_head = sp::profile_for_target({&pair, &headed}, started, &gpu);
            started.proposal_rows   = sp::ProposalRows{};
            const auto with_full    = sp::profile_for_target({&pair, &headed}, started, &gpu);
            const double alone      = tokens(sp::profile_for_target({&pair}, {}, &gpu), false);
            expect(std::abs(tokens(through_head, true) - alone - 0.5) < 1e-9 &&
                       through_head.overall.config.proposal_head &&
                       std::abs(tokens(with_full, false) - alone - 0.5) < 1e-9 &&
                       with_full.overall.config.enabled() &&
                       !with_full.overall.config.proposal_head,
                   "one configuration, through the head of the artifact that starts");
            // So the fit fallback of a target, and the choice of a group nobody measured.
            auto falls = headed;
            for (const auto& m : falls.tune.measurements) {
                if (m.config.enabled() && m.config.k == 3) {
                    falls.tune.fit_fallback         = sp::Choice{};
                    falls.tune.fit_fallback->config = m.config;
                }
            }
            for (const bool head : {true, false}) {
                const auto rows       = head ? headed.tune.proposal_rows : sp::ProposalRows{};
                started.proposal_rows = rows;
                const auto fallback = sp::profile_for_target({&falls}, started, &gpu).fit_fallback;
                expect(fallback && fallback->config.k == 3 &&
                           fallback->config.proposal_head == head,
                       "the fit fallback through the head of the artifact that starts");
                const sp::StepPrices prices(*pair.round_facts, sp::card_rates(gpu));
                const auto group =
                    sp::profile_for_group({&pair, &headed}, "dflash", nullptr, &prices, &rows);
                expect(group && group->overall.config.enabled() &&
                           group->overall.config.proposal_head == head,
                       "a group's choice through the head of the artifact that starts");
            }
        }
        // The side drafts of a drafter that takes them: what each count of columns adds to the
        // round, at every count of requests.
        {
            auto mtp        = mtp_q4;
            mtp.round_facts = pair.round_facts;
            mtp.round_facts->drafters.clear();
            sp::DraftFacts layer;
            layer.pass.bytes = layer.pass.params = 1e6;
            layer.pass.linears = {{.format = "gguf:Q4_K", .n = 1000, .k = 1000, .count = 1}};
            mtp.round_facts->drafters["mtp"] = layer;
            const auto profile               = sp::profile_for_target({&mtp}, {}, &gpu);
            const sp::StepPrices prices(*mtp.round_facts, sp::card_rates(gpu));
            const auto config = profile.overall.config;
            const auto at     = profile.side_price.find(config.label());
            expect(config.enabled() && at != profile.side_price.end() &&
                       at->second.size() == std::size_t(sp::kPricedStreams),
                   "side drafts priced at every count of requests");
            if (at != profile.side_price.end() && at->second.contains(2)) {
                const auto& two = at->second.at(2);
                expect(std::ssize(two) == 15 - config.k &&
                           std::abs(two[2] / (*prices.round(config, {}, 2, 3) /
                                              *prices.round(config, {}, 2)) -
                                    1) < 1e-9,
                       "three side drafts a row over the chains' round alone");
            }
            const auto block = sp::profile_for_target({&pair}, {}, &gpu);
            expect(block.side_price.contains(block.overall.config.label()),
                   "a drafter that drafts a block has its side drafts priced too");

            // Where the Engine's rounds choose their columns, a configuration is weighed as the
            // round a server runs: the chains' time and tokens with those of its side drafts, each
            // count of requests with its own (DECISIONS 232).
            sp::SelectOptions qwen;
            qwen.served         = sp::engine_support("qwen3_5_text");
            const auto served   = sp::profile_for_target({&mtp}, qwen, &gpu);
            const auto alone    = sp::profile_for_target({&mtp}, {}, &gpu);
            const auto best     = served.overall.config;
            const auto gain     = sp::measured_gain(served, best, std::nullopt),
                       chains   = sp::measured_gain(alone, best, std::nullopt);
            const auto at_one   = sp::columns_served(served, best, 1),
                       at_eight = sp::columns_served(served, best, 8);
            expect(served.draft_columns && !alone.draft_columns && at_one.yield > 1.05 &&
                       at_one.over > 1 && at_one.over < at_one.yield && gain && chains &&
                       std::abs(*gain / (*chains * at_one.yield / at_one.over) - 1) < 0.02,
                   "a round with its side drafts yields more for its time");
            expect(sp::columns_served(alone, best, 1).yield == 1 &&
                       sp::columns_served(alone, best, 1).over == 1,
                   "the chains alone where the Engine's rounds have none");
            expect(std::abs(sp::profile_round_costs(served).at(best.label()) /
                                sp::profile_round_costs(alone).at(best.label()) -
                            1) < 1e-9,
                   "a plan's round cost is the chains' alone, as a tune times it");
            const auto cost = [&](std::int32_t streams, const sp::ColumnsServed& columns) {
                return *prices.round_cost(best, {}, streams) * columns.over / columns.yield;
            };
            expect(std::abs(served.joint_scale.at(best.label()).at(8) /
                                (cost(1, at_one) / cost(8, at_eight)) -
                            1) < 1e-9,
                   "under load each count's round has its own columns");
            sp::GpuKey exact  = gpu;
            exact.activations = ninferno::ActivationMode::Exact;
            expect(sp::to_json(sp::profile_for_target({&mtp}, qwen, &exact)).dump() ==
                       sp::to_json(sp::profile_for_target({&mtp}, {}, &exact)).dump(),
                   "no side drafts under exact activations");

            // Two drafters of one price a round, both with side drafts (DECISIONS 534): the one
            // whose chains hold 2 % more tokens leads, whether those are counted or not.
            auto two                            = mtp;
            two.round_facts->drafters["dflash"] = layer;
            std::erase_if(two.tune.measurements, [](const sp::Measurement& m) {
                return m.config.enabled() && m.config.k != 3;
            });
            auto rival = two.tune.measurements;
            std::erase_if(rival, [](const sp::Measurement& m) { return !m.config.enabled(); });
            for (auto& m : rival) {
                m.config.mode = sp::Mode::DFlash;
                m.tokens += m.tokens / 50;
                m.accepted += m.tokens / 50;
            }
            two.tune.measurements.insert(two.tune.measurements.end(), rival.begin(), rival.end());
            two.tune.drafters.push_back({.name = "dflash", .kind = "dflash"});
            expect(sp::profile_for_target({&two}, {}, &gpu).overall.config.mode ==
                           sp::Mode::DFlash &&
                       sp::profile_for_target({&two}, qwen, &gpu).overall.config.mode ==
                           sp::Mode::DFlash,
                   "the better chains lead with their side drafts too");

            // A drafter that is the better one in thinking alone drafts where the chats think (as
            // much as its family's do), the other where they do not (DECISIONS 346).
            auto split = two;
            for (auto& m : split.tune.measurements) {
                if (m.config.mode != sp::Mode::DFlash) { continue; }
                const double scale = m.family == "thinking" ? 1.2 : 0.9;
                m.tokens           = std::llround(double(m.tokens) * scale);
                m.accepted         = m.tokens - m.rounds;
            }
            const auto at_share = [&](bool thinks) {
                sp::GpuKey card = exact;
                card.thinks     = thinks;
                return sp::pair_choice({split}, split.target, "qwen3_5", {"mtp", "dflash"},
                                       split.target_bits, {}, {}, "", &card);
            };
            const auto thinking = at_share(true), quiet = at_share(false);
            expect(thinking && quiet && thinking->profile.overall.config.mode == sp::Mode::DFlash &&
                       quiet->profile.overall.config.mode == sp::Mode::Mtp,
                   "a start's drafter follows how much of its chats is thinking");
            expect(thinking->source.find(" % thinking (measured on ") != std::string::npos &&
                       quiet->source.find("chats do not think here") != std::string::npos,
                   "a start's line says the share: " + thinking->source + " / " + quiet->source);

            // A model nobody measured: one card's records are its group where its own rounds are
            // priced, two cards' or more where they are not.
            const std::vector<sp::MeasuredPair> one = {mtp};
            sp::SelectOptions file;
            file.facts        = std::make_shared<const sp::RoundFacts>(*mtp.round_facts);
            const auto priced = sp::pair_choice(one, "", "qwen3_5", {"mtp"}, 4.9, file, {},
                                                "somebody/another-model@1", &gpu);
            expect(priced && priced->step == sp::PairStep::Group &&
                       priced->profile.overall.config.enabled(),
                   "a group of one card where the rounds are priced");
            expect(!sp::pair_choice(one, "", "qwen3_5", {"mtp"}, 4.9, file, {},
                                    "somebody/another-model@1", nullptr),
                   "no group of one card where nothing prices a round");
        }
        // A row as dear as the pass: no draft pays.
        sp::set_linear_price([](const sp::CardRates&, const sp::LinearGroup& g, std::int32_t rows) {
            return 1e-3 * double(g.n) * double(g.k) * rows;
        });
        const auto dear = sp::profile_for_target({&pair}, {}, &gpu);
        expect(!dear.overall.config.enabled(),
               "priced: plain decode where a row costs a pass: " + dear.overall.config.label());
        // A price that does not know the matrices is no price.
        sp::set_linear_price(
            [](const sp::CardRates&, const sp::LinearGroup&, std::int32_t) { return 0.0; });
        std::string none;
        const auto unpriced = sp::profile_for_target({&pair}, {}, &gpu, &none);
        expect(unpriced.in_plain_steps && unpriced.overall.config.k <= sp::kPortableDepth &&
                   none.find("no price of its matrices on this card") != std::string::npos,
               "no price of the matrices: the lab card's rounds: " + none);
        sp::set_linear_price({});
    }
    // The thinking section weighs its part of the tokens, the others keep their proportions.
    {
        const double rest =
            sp::section_weight("code") + sp::section_weight("math") + sp::section_weight("prose");
        for (const double share : {sp::kCorpusThinking, 0.5, 0.65}) {
            const double thinking = sp::section_weight("thinking", share);
            expect(std::abs(thinking / (thinking + rest) - share) < 1e-9,
                   "the thinking section weighs its share of the tokens");
        }
        expect(sp::section_weight("code", 0.65) == sp::section_weight("code") &&
                   sp::section_weight("thinking", 0) < 1e-6,
               "the other sections keep their weights");
        // Every model an Engine drafts for has a share, by its own type; one whose type is not read
        // has that of its engine's first.
        for (const char* type :
             {"qwen3_5_text", "qwen3_5_moe_text", "qwen4_moe_text", "gemma4_text", "nemotron_h",
              "nemochonk", "dense_decoder", "moe_decoder", "inkling2_text"}) {
            const auto* own = sp::thinking_share_of(type, sp::engine_family_of(type));
            expect(own != nullptr && own->model_type == type && own->share > 0 && own->share < 1 &&
                       !own->measured_on.empty(),
                   std::string("a share of thinking for ") + type);
        }
        expect(sp::thinking_share_of("", "qwen3_5")->model_type == "qwen3_5_text" &&
                   sp::thinking_share_of("llama", "") == nullptr,
               "the share of a type not read, and of one no Engine runs");
    }
    // The identity of weights: sorted digests, so the listing's order does not matter.
    expect(sp::weights_identity({"bb", "aa"}) == "aa,bb", "weights identity is order-free");
    // A target nobody measured: its group's depth, best on average over the pairs measured.
    {
        const std::vector<sp::MeasuredPair> others = {ada_q4, bw_q8, hauhau, bw_iq2, oss_bw};
        const auto group = sp::pair_group(others, "qwen3_5", "dflash", 4.9);
        expect(group.size() == 3, "the group: the Qwen3.5 DFlash pairs of 4 bits and more (" +
                                      std::to_string(group.size()) + ")");
        const auto choice = sp::profile_for_group(group, "dflash");
        expect(choice && choice->thinking.config.label() == "dflash:7" &&
                   choice->non_thinking.config.label() == "dflash:7",
               "9B Q4 left out: the group's DFlash depth 7");
        expect(choice && choice->drafters.size() == 1 && choice->drafters[0].status == "preliminary",
               "the group's drafter is preliminary");
        // Measured, the same target took depth 7 too (within a few percent of the group's).
        const auto own = sp::profile_for_pair(bw_q4);
        expect(own.thinking.config.label() == "dflash:7", "its own measurement agrees: " +
                                                              own.thinking.config.label());
    }
    // Below 4 bits drafts pay less: a 2-bit target's group is the 2-bit pairs.
    {
        // The same pairs on a second card (an Ada one).
        auto q4_ada = mtp_q4, iq2_ada = mtp_iq2;
        q4_ada.tune.key.gpu = iq2_ada.tune.key.gpu = "ad104:60sm";
        q4_ada.generation = iq2_ada.generation = "sm89";
        const std::vector<sp::MeasuredPair> mtp = {mtp_q4, mtp_iq2, q4_ada, iq2_ada};
        const auto low  = sp::pair_group(mtp, "qwen3_5", "mtp", 2.7);
        const auto high = sp::pair_group(mtp, "qwen3_5", "mtp", 4.9);
        expect(low.size() == 2 && low[0]->target_bits < 4 && high.size() == 2 &&
                   high[0]->target_bits >= 4,
               "the bit class splits the group");
        // One card's measurements are no lab constant: no group from them.
        const std::vector<sp::MeasuredPair> one = {mtp_q4, mtp_iq2, mtp_q4};
        expect(sp::pair_group(one, "qwen3_5", "mtp", 4.9).empty() &&
                   sp::pair_group(one, "qwen3_5", "mtp", 2.7).empty(),
               "a group measured on one card is no group");
        // Another drafter of the same mode is not this kind's group.
        expect(sp::pair_group(mtp, "qwen3_5", "gemma4_assistant", 4.9).empty(),
               "a group is of the drafter kind, not only of its mode");
        // Two boards of one class and a record of that class naming no board, in either order:
        // the named boards stand as two cards (the unnamed record no longer hides them).
        auto board_a = mtp_q4, board_b = mtp_q4, unnamed = mtp_q4;
        board_a.tune.key.gpu = board_b.tune.key.gpu = unnamed.tune.key.gpu = "ad104:60sm";
        board_a.generation = board_b.generation = unnamed.generation = "sm89";
        board_a.lab_board = 0x2782;
        board_b.lab_board = 0x2783;
        unnamed.lab_board = 0;
        unnamed.tune.drafters.front().status = "aaa-first";
        for (const auto& order : {std::vector<sp::MeasuredPair>{unnamed, board_a, board_b},
                                  std::vector<sp::MeasuredPair>{board_b, board_a, unnamed}}) {
            const auto group = sp::pair_group(order, "qwen3_5", "mtp", 4.9);
            expect(group.size() == 2 && group[0]->lab_board != 0 && group[1]->lab_board != 0,
                   "named boards of one class stand beside a record naming none (" +
                       std::to_string(group.size()) + ")");
        }
        // One chip under its two board names is one card (a card is its chip's facts, not the
        // name): the RTX 3060 and its Lite Hash Rate board, the RTX 2080 Ti and its Rev. A board.
        const auto named = [&](std::uint32_t board, const char* gpu, const char* generation) {
            auto pair         = mtp_q4;
            pair.tune.key.gpu = gpu;
            pair.generation   = generation;
            pair.lab_board    = board;
            return pair;
        };
        for (const auto& twins :
             {std::vector<sp::MeasuredPair>{named(0x2503, "ga106:28sm", "sm86"),
                                            named(0x2504, "ga106:28sm", "sm86")},
              std::vector<sp::MeasuredPair>{named(0x1E04, "tu102:68sm", "sm75"),
                                            named(0x1E07, "tu102:68sm", "sm75")}}) {
            expect(sp::pair_group(twins, "qwen3_5", "mtp", 4.9).empty(),
                   "two board names of one chip are one card: no group of two cards");
            // A second chip beside them: two cards, the twins' records one of them.
            auto both = twins;
            both.push_back(named(0x2684, "ad102:128sm", "sm89"));
            expect(sp::pair_group(both, "qwen3_5", "mtp", 4.9).size() == 2,
                   "the twin boards' record of a target once, beside another card's");
        }
        // A target's own tune records under two board names of one chip are one card's: pooled
        // into one measurement (one lab card), not two unpooled records of which one is dropped.
        {
            const std::vector<sp::MeasuredPair> lite = {named(0x2503, "ga106:28sm", "sm86"),
                                                        named(0x2504, "ga106:28sm", "sm86")};
            const auto twin = sp::pair_choice(lite, lite[0].target, "qwen3_5", {"mtp"}, 4.9);
            expect(twin && twin->source.find("(1 lab card(s))") != std::string::npos,
                   "a target's records under two board names of one chip are one lab card");
        }
        // Two cards of one class (the same chip and SM count, another memory configuration or
        // rate) stand as two.
        expect(sp::pair_group(
                   {named(0x2782, "ad104:60sm", "sm89"), named(0x27B1, "ad104:60sm", "sm89")},
                   "qwen3_5", "mtp", 4.9)
                       .size() == 2,
               "two different cards of one class count as two");
        // Boards equal but for the reference clock are priced apart: two cards (Tesla V100 SXM2
        // 16GB 1530 MHz and PCIe 16GB 1380 MHz).
        expect(sp::pair_group(
                   {named(0x1DB1, "gv100:80sm", "sm70"), named(0x1DB4, "gv100:80sm", "sm70")},
                   "qwen3_5", "mtp", 4.9)
                       .size() == 2,
               "boards of one chip with other clocks count as two");
        // A board the facts table has no row for stands as its id: two ids two cards, one id one.
        expect(sp::pair_group(
                   {named(0x7771, "ad104:60sm", "sm89"), named(0x7772, "ad104:60sm", "sm89")},
                   "qwen3_5", "mtp", 4.9)
                       .size() == 2,
               "two boards without a facts row count as two");
        expect(sp::pair_group(
                   {named(0x7771, "ad104:60sm", "sm89"), named(0x7771, "ad104:60sm", "sm89")},
                   "qwen3_5", "mtp", 4.9)
                   .empty(),
               "one board without a facts row is one card");
        // A record naming no board is its class's card: beside another class's, two cards; beside
        // a named board of its own class, no card of its own.
        expect(sp::pair_group({named(0, "ad104:60sm", "sm89"), named(0, "ga106:28sm", "sm86")},
                              "qwen3_5", "mtp", 4.9)
                       .size() == 2,
               "records naming no board are their classes' cards");
        expect(sp::pair_group({named(0, "ad104:60sm", "sm89"), named(0x2782, "ad104:60sm", "sm89")},
                              "qwen3_5", "mtp", 4.9)
                   .empty(),
               "a record naming no board is no second card beside its class's named board");
    }
    // Three cards, no depth all of them measured (one 1-3, one 3-5, one 1 and 5): each depth on
    // two cards stands, the group speculates (it decoded plainly for want of a common label).
    {
        const auto keep = [](sp::MeasuredPair pair, const std::string& gpu,
                             std::initializer_list<const char*> labels) {
            pair.tune.key.gpu = gpu;
            std::erase_if(pair.tune.measurements, [&](const sp::Measurement& m) {
                if (!m.config.enabled()) { return false; }
                const auto label = m.config.label();
                return std::none_of(labels.begin(), labels.end(),
                                    [&](const char* l) { return label == l; });
            });
            return pair;
        };
        const std::vector<sp::MeasuredPair> apart = {
            keep(mtp_q4, "gb203:70sm", {"mtp:1", "mtp:2", "mtp:3"}),
            keep(mtp_q4, "ad104:60sm", {"mtp:3", "mtp:4", "mtp:5"}),
            keep(mtp_q4, "ad102:128sm", {"mtp:1", "mtp:5"})};
        const auto group = sp::pair_group(apart, "qwen3_5", "mtp", 4.9);
        const auto choice = sp::profile_for_group(group, "mtp");
        expect(group.size() == 3 && choice && choice->overall.config.enabled() &&
                   choice->overall.speedup() >= sp::kPreliminaryGain,
               "no depth common to every card: the group still speculates (" +
                   (choice ? choice->overall.config.label() : std::string("none")) + ")");
    }
    // gpt-oss without thinking gains 1-2 % over plain decode: at a fine-tune's acceptance it would
    // lose, so a target nobody measured decodes plainly there.
    {
        const std::vector<sp::MeasuredPair> oss = {oss_bw, oss_ada};
        const auto choice = sp::profile_for_group(sp::pair_group(oss, "dense", "dflash", 4.25),
                                                  "dflash");
        expect(choice && !choice->non_thinking.config.enabled(),
               "a group that would not pay at a fine-tune's acceptance decodes plainly");
    }
    // Nothing measured for an engine and kind: no choice.
    {
        const std::vector<sp::MeasuredPair> none = {oss_bw};
        expect(!sp::profile_for_group(sp::pair_group(none, "gemma4", "mtp", 4.5), "mtp"),
               "no pair of the group: no choice");
    }
    // A pair another speculation engine measured: no choice from it, not in a group.
    {
        auto old           = bw_q8;
        old.tune.key.engine = "ninferno-spec-0";
        const auto p       = sp::profile_for_pair(old);
        expect(!sp::pair_current(old) && !p.overall.config.enabled() && p.disabled.has_value(),
               "an old engine version's pair decodes plainly");
        const std::vector<sp::MeasuredPair> stale = {old};
        expect(sp::pair_group(stale, "qwen3_5", "dflash", 8.5).empty(),
               "an old engine version's pair is in no group");
    }
    // What the registry's pairs give a target: its own measurement, else its group's.
    {
        auto mtp_ada         = mtp_q4; // its MTP measurement on a second card
        mtp_ada.tune.key.gpu = "ad104:60sm";
        mtp_ada.generation   = "sm89";
        const std::vector<sp::MeasuredPair> all = {ada_q4, bw_q4,  bw_q8,  bw_iq2,
                                                   hauhau, oss_bw, mtp_q4, mtp_ada};
        const auto own = sp::pair_choice(all, bw_q4.target, "qwen3_5", {"dflash"}, 4.9);
        expect(own && own->basis == "measured" && own->profile.thinking.config.label() == "dflash:7",
               "a measured target takes its own measurement");
        const auto unknown = sp::pair_choice(all, "sha:not-measured", "qwen3_5", {"dflash"}, 4.9);
        expect(unknown && unknown->basis == "preliminary" &&
                   unknown->profile.thinking.config.mode == sp::Mode::DFlash,
               "an unmeasured target takes its group's");
        // Measured with DFlash, carrying only its MTP layers: unmeasured for those.
        const auto other = sp::pair_choice(all, bw_q4.target, "qwen3_5", {"mtp"}, 4.9);
        expect(other && other->basis == "preliminary" &&
                   other->profile.thinking.config.mode != sp::Mode::DFlash,
               "measured with another drafter: the carried drafter's group");
        expect(!sp::pair_choice(all, "sha:x", "gemma4", {"gemma4_assistant"}, 4.5),
               "no measurement and no group: nothing");
        // A record answers for the drafter measured, and for the one it names (answers_for).
        auto record        = bw_q4;
        record.drafters    = {{"dflash", "o/drafter@aaaa1111"}};
        record.answers_for = {{"dflash", "o/trained-further@bbbb2222"}};
        const auto of      = [&](const sp::MeasuredPair& pair, const char* drafter) {
            return sp::pair_choice({pair}, bw_q4.target, "qwen3_5", {"dflash"}, 4.9, {},
                                        {{"dflash", drafter}});
        };
        const auto read = sp::parse_pair(sp::pair_json(record));
        for (const char* drafter : {"o/drafter@aaaa1111", "o/trained-further@bbbb2222"}) {
            const auto got = of(read, drafter);
            expect(got && got->basis == "measured" &&
                       got->profile.thinking.config.label() == "dflash:7",
                   std::string("a record answers for ") + drafter);
        }
        const auto third = of(read, "o/other@cccc3333");
        expect(!third || third->basis != "measured", "and for no third drafter");
        record.answers_for.clear();
        const auto bare = of(record, "o/trained-further@bbbb2222");
        expect(!bare || bare->basis != "measured", "nor for one it does not name");
    }
    // What a record answers for is the drafter its model's registry entry attaches: a name left
    // behind after the entry moved on would serve nobody.
    // Parsed here: use_file() below wants a process that has not read builtin() yet.
    std::ifstream shipped_file(std::string(NINFERNO_SOURCE_DIR) +
                               "/src/spec/data/drafter_registry.json");
    const std::string shipped_text((std::istreambuf_iterator<char>(shipped_file)), {});
    const sp::Registry shipped_registry = sp::Registry::parse(shipped_text);
    for (const sp::MeasuredPair& pair : shipped_registry.pairs()) {
        for (const auto& [kind, id] : pair.answers_for) {
            const std::string repo = pair.target_repo.substr(0, pair.target_repo.find('@'));
            const auto* entry      = shipped_registry.by_repo(repo);
            const bool attached =
                entry != nullptr &&
                std::any_of(entry->drafters.begin(), entry->drafters.end(), [&](const auto& d) {
                    return d.kind == kind && d.repo + "@" + d.revision == id;
                });
            expect(attached && pair.drafters.contains(kind) && pair.drafters.at(kind) != id,
                   pair.target_repo + ": answers for the registry's own " + kind);
        }
    }
    // A repository's model by its name: the owner, a quantizer's prefix and the words that say how
    // the weights are stored aside; a fine-tune names its own.
    {
        for (const auto& [repo, model] : {
                 std::pair<const char*, const char*>{"unsloth/Qwen3.8-27B-GGUF", "qwen3.8-27b"},
                 {"unsloth/Qwen3.8-27B-GGUF@4ca720788d1e UD-IQ3_XXS", "qwen3.8-27b"},
                 {"bartowski/Qwen_Qwen3.8-27B-GGUF", "qwen3.8-27b"},
                 {"Qwen/Qwen3.8-27B", "qwen3.8-27b"},
                 {"unsloth/Qwen3.5-9B-MTP-GGUF", "qwen3.5-9b"},
                 {"AxionML/Qwen3.5-9B-NVFP4", "qwen3.5-9b"},
                 {"mradermacher/Huihui-Qwen3.8-27B-abliterated-i1-GGUF",
                  "huihui-qwen3.8-27b-abliterated"},
             }) {
            expect(sp::repo_model(repo) == model,
                   std::string(repo) + " holds " + model + " (" + sp::repo_model(repo) + ")");
        }
    }
    // Not measured, but another quantization of its model was: the nearest in bits, whoever stored
    // it and at whatever commit, not the group's fine-tune guard.
    {
        auto q4        = mtp_q4;
        q4.target      = "sha:q4";
        q4.target_repo = "org/m-GGUF@c0ffee Q4_K_M";
        q4.target_bits = 4;
        auto q8        = q4;
        q8.target      = "sha:q8";
        q8.target_repo = "org/m-GGUF@c0ffee Q8_0";
        q8.target_bits = 8;
        auto q5xl        = q4;
        q5xl.target      = "sha:q5xl";
        q5xl.target_repo = "org/m-GGUF@c0ffee UD-Q5_K_XL";
        q5xl.target_bits = 5;
        const std::vector<sp::MeasuredPair> all = {q4, q8, bw_iq2, mtp_iq2};
        // The nearest of one card's siblings, not its first (one card's records are pooled).
        const std::vector<sp::MeasuredPair> three = {q4, q5xl, q8};
        const auto q5m =
            sp::pair_choice(three, "sha:q5m", "qwen3_5", {"mtp"}, 5, {}, {}, "org/m-GGUF@c0ffee");
        const auto q8x =
            sp::pair_choice(three, "sha:q8x", "qwen3_5", {"mtp"}, 8, {}, {}, "org/m-GGUF@c0ffee");
        expect(q5m && q5m->source.find("sibling org/m-GGUF UD-Q5_K_XL (") != std::string::npos &&
                   q8x && q8x->source.find("sibling org/m-GGUF Q8_0 (") != std::string::npos,
               "the sibling of the same bits among one card's siblings");
        const auto q5 =
            sp::pair_choice(all, "sha:q5", "qwen3_5", {"mtp"}, 5, {}, {}, "org/m-GGUF@c0ffee");
        expect(q5 && q5->basis == "preliminary" &&
                   q5->source.find("registry sibling org/m-GGUF Q4_K_M (") == 0 &&
                   q5->profile.overall.config.label() ==
                       sp::pair_choice(all, "sha:q4", "qwen3_5", {"mtp"}, 4)
                           ->profile.overall.config.label(),
               "an unmeasured quantization takes its nearest measured sibling's choice");
        const auto q6 =
            sp::pair_choice(all, "sha:q6", "qwen3_5", {"mtp"}, 6, {}, {}, "org/m-GGUF@c0ffee");
        expect(q6 && q6->source.find("org/m-GGUF Q4_K_M, org/m-GGUF Q8_0") != std::string::npos,
               "two siblings equally near: both");
        // Of the other bit class, at another commit or at one not known, by another quantizer.
        for (const auto& [repo, bits] : {std::pair<const char*, double>{"org/m-GGUF@c0ffee", 2},
                                         {"org/m-GGUF@beef", 5},
                                         {"org/m-GGUF", 5},
                                         {"other/org_M-i1-GGUF@f00d", 5}}) {
            const auto near = sp::pair_choice(all, "sha:x", "qwen3_5", {"mtp"}, bits, {}, {}, repo);
            expect(near && near->step == sp::PairStep::Sibling &&
                       near->source.find("sibling org/m-GGUF Q4_K_M (") != std::string::npos,
                   std::string(repo) + ": the model's nearest quantization (" +
                       (near ? near->source : std::string("none")) + ")");
        }
        const auto other =
            sp::pair_choice(all, "sha:q5", "qwen3_5", {"mtp"}, 5, {}, {}, "org/other-GGUF@c0ffee");
        expect(!other || other->source.find("sibling") == std::string::npos,
               "another model: the group, never a sibling");
        // The nearest sibling measured with another drafter than the one attached gives way to
        // the next one measured with it, not to the group.
        auto old_q5      = q5xl;
        old_q5.drafters  = {{"mtp", "org/m-GGUF@0ld"}};
        auto with_q8     = q8;
        with_q8.drafters = {{"mtp", "org/m-GGUF@c0ffee"}};
        const std::vector<sp::MeasuredPair> drafted = {old_q5, with_q8};
        const auto q6x = sp::pair_choice(drafted, "sha:q6x", "qwen3_5", {"mtp"}, 6, {},
                                         {{"mtp", "org/m-GGUF@c0ffee"}}, "org/m-GGUF@c0ffee");
        expect(q6x && q6x->source.find("sibling org/m-GGUF Q8_0 (") != std::string::npos,
               "a nearer sibling of another drafter: the next one of the attached drafter");
    }
    // A record of another engine version answers nothing, neither its target nor a sibling.
    {
        auto q4             = mtp_q4;
        q4.target           = "sha:q4";
        q4.target_repo      = "org/m-GGUF@c0ffee Q4_K_M";
        q4.target_bits      = 4;
        auto old            = q4;
        old.tune.key.engine = "ninferno-spec-2";
        auto q8             = q4;
        q8.target           = "sha:q8";
        q8.target_repo      = "org/m-GGUF@c0ffee Q8_0";
        q8.target_bits      = 8;
        const auto source   = [&](const std::vector<sp::MeasuredPair>& pairs) {
            const auto choice = sp::pair_choice(pairs, "sha:q4", "qwen3_5", {"mtp"}, 4, {}, {},
                                                  "org/m-GGUF@c0ffee");
            return choice ? choice->source : std::string("none");
        };
        expect(source({q4}).starts_with("registry pair org/m-GGUF@c0ffee Q4_K_M (1 lab card(s))"),
               "a target's own record: " + source({q4}));
        expect(source({old, q8}).starts_with("registry sibling org/m-GGUF Q8_0 (1 lab"),
               "its record of another version gives way to a sibling's");
        expect(source({old}) == "none", "a record of another version answers nothing");
    }
    // A group's records with the very drafter attached before its other ones.
    {
        const auto drafted = [&](const char* model, const char* card, const char* drafter) {
            auto pair         = mtp_q4;
            pair.target       = std::string("sha:") + model + card;
            pair.target_repo  = std::string("org/") + model + "-GGUF@c0ffee Q4_K_M";
            pair.tune.key.gpu = card;
            pair.drafters     = {{"mtp", drafter}};
            return pair;
        };
        const std::vector<sp::MeasuredPair> all = {
            drafted("a", "ad104:60sm", "org/one@1"), drafted("b", "ad102:128sm", "org/one@1"),
            drafted("c", "ad104:60sm", "org/two@1"), drafted("d", "ad102:128sm", "org/two@1")};
        const auto named   = sp::pair_group(all, "qwen3_5", "mtp", 4, "org/two@2");
        const auto unnamed = sp::pair_group(all, "qwen3_5", "mtp", 4);
        expect(named.size() == 2 && unnamed.size() == 4 &&
                   named.front()->drafters.at("mtp") == "org/two@1",
               "the group of the drafter attached (" + std::to_string(named.size()) + " of " +
                   std::to_string(unnamed.size()) + ")");
    }
    // One card's tunes of one target, a drafter each (MTP, then DFlash): one measurement of the
    // pair over both drafters, in either order.
    {
        auto mtp   = mtp_q4;
        mtp.target = bw_q4.target;
        for (const auto& pairs : {std::vector<sp::MeasuredPair>{mtp, bw_q4},
                                  std::vector<sp::MeasuredPair>{bw_q4, mtp}}) {
            const auto both =
                sp::pair_choice(pairs, bw_q4.target, "qwen3_5", {"mtp", "dflash"}, 4.9);
            expect(both && both->basis == "measured" &&
                       both->profile.thinking.config.label() == "dflash:7" &&
                       both->source.find("(1 lab card(s))") != std::string::npos,
                   "one card's MTP and DFlash tunes are pooled: DFlash, the faster, chosen");
        }
    }
    // Each request at its own thinking flag's depth, or all at the default's (spec::
    // per_request_gain): on Ada the 9B's DFlash drafts 15 with thinking and 7 without. With
    // thinking on by default the requests without it lose 4 % at depth 15 on the benchmark mix
    // (2 % with the sections weighing the same: the mix leans to prose, where depth 15 loses);
    // with it off, those with it lose 16 % at depth 7.
    {
        sp::Profile p = ada_q4.tune;
        sp::select(p);
        expect(p.thinking.config.label() == "dflash:15" && p.non_thinking.config.label() == "dflash:7",
               "Ada 9B DFlash: 15 with thinking, 7 without: " + p.thinking.config.label() + " / " +
                   p.non_thinking.config.label());
        const double on  = sp::per_request_gain(p, true);
        const double off = sp::per_request_gain(p, false);
        expect(on > 1.03 && on < 1.05, "thinking by default: the others lose 4 %: " + std::to_string(on));
        expect(off > 1.10, "thinking off by default: the thinking requests lose over 10 %: " +
                               std::to_string(off));
        sp::Profile same = bw_q4.tune;
        sp::select(same);
        expect(sp::per_request_gain(same, true) == 1.0 && sp::per_request_gain(same, false) == 1.0,
               "one configuration for both flags: nothing to gain");
        // The gain of a depth on the measurements (#303: the depth a load table bounds a
        // configuration to): the choice's own is its speedup; a depth never measured has none.
        const auto own = sp::measured_gain(p, p.non_thinking.config, false);
        expect(own && std::abs(*own / p.non_thinking.speedup() - 1) < 1e-9,
               "the choice's depth: its own gain");
        sp::SpecConfig deep = p.non_thinking.config;
        deep.k              = 99;
        expect(!sp::measured_gain(p, deep, false), "a depth never measured: no gain");
        expect(!sp::measured_gain(p, sp::SpecConfig{}, false), "plain decode: no gain");
    }
    // A record of an older engine version never pools with the current one, in either order.
    {
        auto stale       = bw_q4;
        stale.tune.key.engine = "stale-engine";
        for (auto& m : stale.tune.measurements) {
            if (m.config.enabled()) { m.seconds *= 0.25; } // it would win were it pooled
        }
        const auto alone = sp::pair_choice({bw_q4}, bw_q4.target, "qwen3_5", {"dflash"}, 4.9);
        const auto first =
            sp::pair_choice({stale, bw_q4}, bw_q4.target, "qwen3_5", {"dflash"}, 4.9);
        const auto last = sp::pair_choice({bw_q4, stale}, bw_q4.target, "qwen3_5", {"dflash"}, 4.9);
        expect(alone && first && last && first->basis == "measured" && last->basis == "measured" &&
                   first->profile.thinking.config == alone->profile.thinking.config &&
                   last->profile.thinking.config == alone->profile.thinking.config &&
                   first->profile.thinking.tok_s == alone->profile.thinking.tok_s &&
                   last->profile.thinking.tok_s == alone->profile.thinking.tok_s,
               "a stale record leaves the choice as the current one alone makes it");
    }
    // A pair's fastest configuration the family's Engine does not run (Qwen's MTP drafts at most
    // 5): its served choices are what the Engine runs.
    {
        auto deep = mtp_q4;
        for (auto& m : deep.tune.measurements) {
            if (m.config.enabled() && m.config.k == 4) {
                m.config.k = 7;
                m.seconds *= 0.5;
            }
        }
        const auto choice = sp::pair_choice({deep}, deep.target, "qwen3_5", {"mtp"}, 4.9);
        const auto runs   = [](const sp::Choice& c) { return !c.config.enabled() || c.config.k <= 5; };
        expect(choice && choice->profile.served &&
                   runs(choice->profile.served->overall) && runs(choice->profile.served->thinking) &&
                   runs(choice->profile.served->non_thinking),
               "the Engine's choices stand beside a faster one it does not run");
    }
    // A pair measured with another drafter of the kind (the registry replaced its repository or
    // revision) is not measured for the one attached; the same drafter, or one not recorded, is.
    {
        auto with = bw_q4;
        with.drafters = {{"dflash", "z-lab/Qwen3.5-9B-DFlash@5fc3b3d4"}};
        const auto same  = sp::pair_choice({with}, with.target, "qwen3_5", {"dflash"}, 4.9, {},
                                           {{"dflash", "z-lab/Qwen3.5-9B-DFlash@5fc3b3d474760f18"}});
        const auto other = sp::pair_choice({with}, with.target, "qwen3_5", {"dflash"}, 4.9, {},
                                           {{"dflash", "z-lab/Qwen3.5-9B-DFlash@0123abcd"}});
        expect(same && same->basis == "measured", "the drafter measured: measured");
        expect(!other || other->basis != "measured", "another revision of the drafter: not measured");
        const auto same_revision = [](const char* a, const char* b) {
            return ninferno::HubRevision::parse(a).same_as(ninferno::HubRevision::parse(b));
        };
        expect(same_revision("Org/D@abc", "org/d@abcdef") && !same_revision("org/d@abc", "org/d@abd") &&
                   !same_revision("org/d", "org/e") && same_revision("", "org/d@x") &&
                   ninferno::HubRevision::parse("org/d@abc").id() == "org/d@abc" &&
                   ninferno::HubRevision{"org/d", ""}.id() == "org/d",
               "drafter identities");
        const auto back = sp::parse_pair(sp::pair_json(with));
        expect(back.drafters == with.drafters, "the measured drafters round-trip through the JSON");
    }
    // Bits per weight from a quantization label.
    expect(sp::label_bits("Q4_K_M") == 4 && sp::label_bits("UD-IQ2_M") == 2 &&
               sp::label_bits("MXFP4") == 4 && sp::label_bits("") == 16 &&
               sp::label_bits("TQ1_0") == 1 && sp::label_bits("UD-TQ2_0") == 2 &&
               sp::label_bits("F32") == 32 && sp::label_bits("model") == 16,
           "quantization labels' bits");
    expect(ninferno::quant_label_bits("UD-Q4_K_XL") == 4 && ninferno::quant_label_bits("bf16") == 16 &&
               ninferno::quant_label_bits("Q8_0") == 8 && !ninferno::quant_label_bits("") &&
               !ninferno::quant_label_bits("model") && !ninferno::quant_label_bits("aq4"),
           "a label's width, none where it names none");
    // The generation of a device: its chain's architecture key.
    {
        sp::GpuKey gpu;
        gpu.chain = {"ad104:60sm", "ad104", "sm89", "ad102", "*"};
        expect(sp::gpu_generation(gpu) == "sm89", "an Ada card's generation");
    }
    // A pair's profile keeps the model's published floors (a head fallback reads them), as a
    // published profile does: the registry with this pair, resolved for a planned target.
    {
        std::ifstream in(std::string(NINFERNO_SOURCE_DIR) + "/src/spec/data/drafter_registry.json");
        nlohmann::json doc = nlohmann::json::parse(in);
        // The pair measured with DFlash and with MTP (the RTX 5070 Ti's MTP runs stand in): the
        // choice drafts with DFlash, and MTP, measured too, is attached for the drafter axis.
        auto both = ada_q4;
        for (const auto& m : mtp_q4.tune.measurements) {
            if (m.config.enabled()) { both.tune.measurements.push_back(m); }
        }
        // Round facts from the registry's own pairs (the fixture records none), so the plan's
        // facts below have something to find.
        for (const auto& pj : doc["pairs"]) {
            const auto p = sp::parse_pair(pj);
            if (p.round_facts && p.round_facts->drafters.contains("mtp") &&
                p.round_facts->drafters.contains("dflash")) {
                both.round_facts = p.round_facts;
                break;
            }
        }
        doc["pairs"]       = nlohmann::json::array({sp::pair_json(both)});
        const auto path    = std::filesystem::temp_directory_path() / "ninferno_spec_pairs_registry.json";
        std::ofstream(path) << doc.dump();
        sp::Registry::use_file(path);
        const sp::ModelEntry* entry = sp::Registry::builtin().by_id("qwen3.5-9b");
        expect(entry != nullptr, "the registry has qwen3.5-9b");
        if (entry != nullptr) {
            sp::GpuKey gpu;
            gpu.chain = {"ad104:60sm", "ad104", "sm89", "ad102", "*"};
            const auto resolved = sp::resolve_planned_speculation(
                std::nullopt, entry, {"mtp", "dflash"}, gpu, "planned", ada_q4.target, "Q4_K_M",
                "qwen3_5");
            expect(resolved.basis == "measured" && resolved.floor_sources.is_array() &&
                       !resolved.floor_sources.empty(),
                   "a pair's profile keeps the model's published floors: " + resolved.basis);
            expect(resolved.drafters.contains("dflash") && resolved.drafters.contains("mtp"),
                   "every measured drafter is attached, not only the chosen one's");
            // A start that can run no DFlash drafter (a host table read from the disk): the model
            // is resolved as one without it, over MTP.
            sp::GpuKey disk     = gpu;
            disk.block_drafters = false;
            const auto left =
                sp::resolve_planned_speculation(std::nullopt, entry, {"mtp", "dflash"}, disk,
                                                "planned", ada_q4.target, "Q4_K_M", "qwen3_5");
            expect(left.found() && !left.drafters.contains("dflash") &&
                       left.drafters.contains("mtp") &&
                       !sp::drafting_modes(left.profile).contains(sp::Mode::DFlash),
                   "a start without block drafters is offered one: " +
                       left.profile.overall.config.label());
            // A target no pair measured (other weights, another bit class: no sibling): the plan's
            // load facts are this model's own pair's (its repo in any case, any commit), never
            // another model's (#1315 review).
            std::string repo = both.target_repo.substr(0, both.target_repo.find('@'));
            for (auto& c : repo) {
                c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            }
            expect(both.round_facts.has_value(), "the test pair carries round facts");
            const auto unmeasured = sp::resolve_planned_speculation(
                std::nullopt, entry, {"mtp", "dflash"}, gpu, "planned", "", "Q8_0", "qwen3_5",
                repo + "@0000000000000000000000000000000000000000");
            expect(unmeasured.planned_facts.has_value(),
                   "an unmeasured target of the pair's model takes that model's facts");
            const auto other = sp::resolve_planned_speculation(
                std::nullopt, entry, {"mtp", "dflash"}, gpu, "planned", "", "Q8_0", "qwen3_5",
                "Other/Model@0123456789");
            expect(!other.planned_facts.has_value(), "another model's facts never price a plan");
        }
        std::filesystem::remove(path);
    }
    // A round's cost in a profile (what the plan reports as "round_cost"): per section a round's
    // seconds over plain decode's seconds a token, the mean over the sections.
    {
        sp::Profile p;
        const auto m = [](const char* label, const char* family, std::int64_t tokens, double seconds,
                          std::int64_t rounds) {
            sp::Measurement out;
            out.config  = sp::SpecConfig::parse(label);
            out.family  = family;
            out.tokens  = tokens;
            out.seconds = seconds;
            out.rounds  = rounds;
            return out;
        };
        p.measurements = {m("plain", "math", 100, 10.0, 0), m("plain", "code", 100, 5.0, 0),
                          m("mtp:3", "math", 300, 4.0, 20),   // 0.2 s a round over 0.1: 2
                          m("mtp:3", "code", 300, 3.0, 20),   // 0.15 over 0.05: 3
                          m("mtp:3", "prose", 300, 3.0, 20)}; // no plain decode of prose: left out
        const auto cost = sp::profile_round_costs(p);
        expect(cost.size() == 1 && cost.contains("mtp:3") && std::abs(cost.at("mtp:3") - 2.5) < 1e-9,
               "a round's cost is the mean over the sections plain decode measured too");
        expect(sp::profile_round_costs(sp::Profile{}).empty(), "no measurements: no round cost");
    }
    // A depth the tune did not measure is priced from the shallowest deeper one it did (#1486):
    // per section, a geometric acceptance fitted to that depth's tokens per round, at the round
    // price of the two depths (Profile::round_price_one).
    {
        sp::Profile p;
        const auto m = [](const char* label, const char* family, std::int64_t tokens,
                          double seconds, std::int64_t rounds, std::int64_t accepted) {
            sp::Measurement out;
            out.config   = sp::SpecConfig::parse(label);
            out.family   = family;
            out.tokens   = tokens;
            out.seconds  = seconds;
            out.rounds   = rounds;
            out.drafted  = rounds * out.config.k;
            out.accepted = accepted;
            return out;
        };
        // mtp:2 at 2.44 tokens a round (a = 0.8: 1 + 0.8 + 0.64), 2x plain decode's speed; mtp:3
        // measured too (the deeper one is not the one read).
        p.measurements = {m("plain", "math", 100, 10.0, 0, 0),
                          m("mtp:2", "math", 244, 12.2, 100, 144),
                          m("mtp:3", "math", 295, 14.0, 100, 195)};
        const auto at1 = sp::SpecConfig::parse("mtp:1");
        expect(!sp::priced_gain(p, at1, std::nullopt),
               "an unmeasured depth with no round price is not priced");
        p.round_price_one = {{"mtp:1", 0.75}, {"mtp:2", 1.0}, {"mtp:3", 1.2}};
        const auto one    = sp::priced_gain(p, at1, std::nullopt);
        // mtp:2: 0.05 s a token; mtp:1 yields 1.8 tokens a round at 0.75 of the price:
        // 0.05 x 2.44 / 1.8 x 0.75 = 0.050833 s a token, against plain decode's 0.1.
        expect(one && std::abs(*one - 0.1 / (0.05 * 2.44 / 1.8 * 0.75)) < 1e-6,
               "depth 1 is derived from depth 2's acceptance and the two round prices");
        // A record whose round count is not one per k drafts (fewer rounds than drafted / k: past
        // k + 1 tokens a round) keeps the same derivation: it reads the drafts accepted.
        p.measurements[1].rounds = 50;
        const auto fewer         = sp::priced_gain(p, at1, std::nullopt);
        expect(fewer && one && std::abs(*fewer - *one) < 1e-9,
               "the derivation reads the drafts accepted, not the rounds counted");
        const auto two = sp::priced_gain(p, sp::SpecConfig::parse("mtp:2"), std::nullopt);
        expect(two && std::abs(*two - 2.0) < 1e-9, "a measured depth keeps its measured gain");
        expect(!sp::priced_gain(p, at1, true), "no measured section of the group: nothing derived");
        p.round_price_one.erase("mtp:2");
        expect(!sp::priced_gain(p, at1, std::nullopt),
               "no price at the measured depth: the shallower one is not derived");
    }
    // A published profile has no measurements, but the choice each kind of request runs, with its
    // speeds and its tokens a round: a shallower depth is derived from that one (DECISIONS 188).
    {
        sp::Profile p;
        const auto choice = [](const char* label, double tok_s, double tokens) {
            sp::Choice c;
            c.config           = sp::SpecConfig::parse(label);
            c.drafter          = "dflash2";
            c.tok_s            = tok_s;
            c.plain_tok_s      = 50.0;
            c.tokens_per_round = tokens;
            return c;
        };
        p.overall = p.non_thinking = choice("dflash2:3", 150.0, 3.439); // a = 0.9
        p.thinking                 = choice("dflash2:1", 80.0, 1.6);
        p.round_price_one          = {{"dflash2:1", 1.0}, {"dflash2:2", 1.1}, {"dflash2:3", 1.2}};
        const auto at2             = sp::SpecConfig::parse("dflash2:2");
        for (const std::optional<bool> thinking :
             {std::optional<bool>{}, std::optional<bool>{false}}) {
            const auto two = sp::priced_gain(p, at2, thinking);
            expect(two && std::abs(*two - 3.0 * 2.71 / 3.439 * 1.2 / 1.1) < 1e-6,
                   "a published choice at a shallower depth: its gain at that depth's tokens and "
                   "round price");
        }
        const auto own = sp::priced_gain(p, sp::SpecConfig::parse("dflash2:3"), std::nullopt);
        expect(own && std::abs(*own - 3.0) < 1e-9, "at its own depth, its own gain");
        expect(!sp::priced_gain(p, at2, true),
               "deeper than the choice those requests run: unknown");
        expect(!sp::priced_gain(p, sp::SpecConfig::parse("mtp:1"), std::nullopt),
               "another drafter's configuration: unknown");
        p.overall.tok_s = 0;
        expect(!sp::priced_gain(p, at2, std::nullopt),
               "a choice published without its speed: unknown");
    }
    std::cout << (failures == 0 ? "spec pairs: ok\n" : "spec pairs: FAILED\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
