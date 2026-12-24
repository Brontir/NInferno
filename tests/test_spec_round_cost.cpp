// A speculation round's cost from facts (spec/round_cost.h): the formula on the registry's own
// pairs (golden numbers from tools/fits/round_cost/fit_eta.py), the cards' rates from the
// PCI-ID table, and a pair-removal consistency check: the plan's speedup for a card whose own pair
// is left out, against that pair's measurement. It is no hold-out of the fit (kSmallTEta rests on
// these cards' rounds); the hold-out evidence is fit_eta.py's cross-fit (DECISIONS 53). No GPU.

#include "artifact/schema.h"
#include "core/machine_facts.h"
#include "spec/artifact_round_facts.h"
#include "spec/manifest.h"
#include "spec/offload_price.h"
#include "spec/pairs.h"
#include "spec/registry.h"
#include "spec/round_cost.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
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

bool near(double a, double b, double rel) { return std::abs(a / b - 1) <= rel; }

const sp::MeasuredPair& pair_of(std::string_view repo_prefix, std::string_view gpu) {
    for (const auto& p : sp::Registry::builtin().pairs()) {
        if (std::string_view(p.target_repo).starts_with(repo_prefix) && p.tune.key.gpu == gpu) {
            return p;
        }
    }
    std::cerr << "no registry pair " << repo_prefix << " on " << gpu << '\n';
    std::exit(1);
}

// A synthetic fixture: a registry pair with its "+head" configurations relabelled as drafted
// through the full head, for the checks of full-head pricing (their tune's rows unused) and the
// facts' goldens written on those labels.
const sp::MeasuredPair& full_head_pair(std::string_view repo_prefix, std::string_view gpu) {
    static std::map<std::string, sp::MeasuredPair> full_head;
    const std::string key = std::string(repo_prefix) + "|" + std::string(gpu);
    if (const auto it = full_head.find(key); it != full_head.end()) { return it->second; }
    for (const auto& p : sp::Registry::builtin().pairs()) {
        if (std::string_view(p.target_repo).starts_with(repo_prefix) && p.tune.key.gpu == gpu) {
            sp::MeasuredPair out = p;
            for (auto& m : out.tune.measurements) { m.config.proposal_head = false; }
            const auto strip = [](auto& choices) {
                choices.overall.config.proposal_head      = false;
                choices.thinking.config.proposal_head     = false;
                choices.non_thinking.config.proposal_head = false;
            };
            strip(out.tune);
            if (out.tune.served) { strip(*out.tune.served); }
            if (out.tune.portable) { strip(*out.tune.portable); }
            if (out.tune.fit_fallback) { out.tune.fit_fallback->config.proposal_head = false; }
            return full_head.emplace(key, std::move(out)).first->second;
        }
    }
    std::cerr << "no registry pair " << repo_prefix << " on " << gpu << '\n';
    std::exit(1);
}

// A card as a start sees it (spec::gpu_identity): its class chain and its rates.
sp::GpuKey card(const char* id, const char* chip, const char* arch, int cc, int sms, int clock_mhz,
                double dram_gbps) {
    sp::GpuKey g;
    g.chain              = {id, chip, arch, "*"};
    g.own_keys           = 3;
    g.memory_bytes       = 12ull << 30;
    g.sms                = sms;
    g.compute_capability = cc;
    g.sm_clock_khz       = clock_mhz * 1000;
    g.dram_gbps          = dram_gbps;
    g.nvfp4              = cc >= 120;
    return g;
}

// A configuration's measured speedup over a profile's sections, weighted by the mix as `select`
// weighs them (section_weight); 0 when a section is not measured.
double mix_gain(const sp::Profile& profile, const sp::SpecConfig& config) {
    double plain = 0, at = 0;
    for (const char* family : {"math", "code", "prose", "thinking"}) {
        double ps = 0, pt = 0, cs = 0, ct = 0;
        for (const auto& m : profile.measurements) {
            if (m.family != family) { continue; }
            if (!m.config.enabled()) {
                ps += m.seconds;
                pt += double(m.tokens);
            } else if (m.config == config) {
                cs += m.seconds;
                ct += double(m.tokens);
            }
        }
        if (pt == 0 || ct == 0) { return 0; }
        plain += sp::section_weight(family) * ps / pt;
        at += sp::section_weight(family) * cs / ct;
    }
    return at > 0 ? plain / at : 0;
}

constexpr const char* kQ9 = "unsloth/Qwen3.5-9B-MTP-GGUF@9716a636ee4bddc3fed678220b7a33dd2a4160ae Q4_K_M";

} // namespace

int main() {
    // The facts read back as written; malformed facts are refused.
    {
        const auto& q9 = pair_of(kQ9, "ad104:60sm");
        expect(q9.round_facts.has_value() && q9.lab_board == 0x2782,
               "the registry's pairs carry their round facts and lab board");
        const auto again = sp::parse_round_facts(sp::round_facts_json(*q9.round_facts));
        expect(again == *q9.round_facts, "round facts round-trip through their JSON");
        const auto pair_again = sp::parse_pair(sp::pair_json(q9));
        expect(pair_again.round_facts == q9.round_facts && pair_again.lab_board == 0x2782,
               "a pair's round facts and lab board round-trip");
        auto bad                       = sp::round_facts_json(*q9.round_facts);
        bad["drafters"]["eagle9"]      = bad["drafters"]["mtp"];
        expect(sp::parse_round_facts(bad).drafters.size() == q9.round_facts->drafters.size(),
               "a drafter of a mode this build does not know is left out, the facts kept");
        auto no_used                              = sp::round_facts_json(*q9.round_facts);
        no_used["target"]["expert_bytes"]          = 10.0;
        no_used["target"]["expert_params"]         = 10.0;
        no_used["target"]["experts"]               = 8;
        no_used["target"]["experts_used"]          = 0;
        bool refused                              = false;
        try {
            (void)sp::parse_round_facts(no_used);
        } catch (const std::runtime_error&) { refused = true; }
        expect(refused, "experts with none used are refused");
        expect(q9.round_facts->drafters.at("dflash").head.has_value() &&
                   q9.round_facts->drafters.at("mtp").head.has_value() &&
                   q9.round_facts->drafters.at("mtp").head->linears ==
                       q9.round_facts->drafters.at("dflash").head->linears,
               "the target's head apart: DFlash's over the drafted rows, MTP's per draft");
        // The linears: the target's matrices hold nearly all its parameters (norms, convolutions
        // and gates left), one output head among them, the one DFlash runs over the drafted rows.
        const auto& facts = *q9.round_facts;
        double held       = 0;
        int heads         = 0;
        for (const auto& g : facts.target.linears) {
            held += double(g.n) * double(g.k) * g.count;
            heads += g.head ? 1 : 0;
        }
        const double all = facts.target.params + facts.target.expert_params;
        expect(held <= all && held >= 0.97 * all && heads == 1,
               "the target's linears hold its parameters, one head among them");
        std::vector<sp::LinearGroup> head;
        for (const auto& g : facts.target.linears) {
            if (g.head) { head.push_back(g); }
        }
        expect(facts.drafters.at("dflash").head->linears == head &&
                   !facts.drafters.at("mtp").pass.linears.empty(),
               "DFlash's head is the target's; the MTP pass lists its linears");
        auto zero                             = sp::round_facts_json(facts);
        zero["target"]["linears"][0]["count"] = 0;
        bool refused_linear                   = false;
        try {
            (void)sp::parse_round_facts(zero);
        } catch (const std::runtime_error&) { refused_linear = true; }
        expect(refused_linear, "a linear counted zero times is refused");
        // The activations a linear's use records: the head's alone where the facts do not say.
        auto recorded = sp::parse_round_facts(sp::round_facts_json(facts));
        expect(std::all_of(recorded.target.linears.begin(), recorded.target.linears.end(),
                           [](const sp::LinearGroup& g) { return g.a16 == g.head; }),
               "facts that name no activations: the output head keeps BF16");
        for (auto& g : recorded.target.linears) { g.a16 = !g.head; }
        expect(sp::parse_round_facts(sp::round_facts_json(recorded)) == recorded,
               "the recorded activations round-trip");
    }
    // An MoE pass's experts: k/E for one row, towards k/E + 0.30 (1 - k/E) for many.
    {
        sp::PassFacts moe{.bytes = 1, .params = 1, .expert_bytes = 1, .expert_params = 1,
                          .experts = 256, .experts_used = 8};
        expect(std::abs(sp::moe_read_fraction(moe, 1) - 8.0 / 256) < 1e-12 &&
                   std::abs(sp::moe_read_fraction(moe, 100000) - (8.0 / 256 + 0.30 * (1 - 8.0 / 256))) <
                       1e-9,
               "routed experts read: k/E a row, 0.30 of independent routing for many");
        // Requests route apart: two of one row each read the union of two independent picks.
        expect(std::abs(sp::moe_read_fraction(moe, 1, 2) - (1 - std::pow(1 - 8.0 / 256, 2))) < 1e-12 &&
                   sp::moe_read_fraction(moe, 3, 1) == sp::moe_read_fraction(moe, 3),
               "MoE read fraction across requests");
        expect(sp::moe_read_fraction(sp::PassFacts{.bytes = 1, .params = 1}, 8) == 1.0,
               "a dense pass reads all its weights");
    }
    // The cards' rates (PCI-ID table) and kappa = BW / (eta x int8 peak).
    {
        const auto rtx4070ti = sp::card_rates_of_board(0x2782);
        const auto gv100     = sp::card_rates_of_board(0x1DBA);
        const auto rtx3060   = sp::card_rates_of_board(0x2503);
        expect(rtx4070ti.generation == "ada" && near(rtx4070ti.kappa(), 0.0098217, 1e-5),
               "RTX 4070 Ti: kappa " + std::to_string(rtx4070ti.kappa()));
        // A generation with one lab card has no eta (a constant rests on two cards): no estimate.
        expect(gv100.generation == "volta" &&
                   near(gv100.int8_ops_per_s, 512.0 * 80 * 1627e6, 1e-9) && !gv100.known(),
               "Volta (dp4a's rate): one lab card, no eta yet");
        // Turing's two lab cards (RTX 2080 Ti, RTX 2070 SUPER: #1331), both boards of the 2080 Ti.
        const auto rtx2070s = sp::card_rates_of_board(0x1E84);
        expect(rtx2070s.generation == "turing" && rtx2070s.known() && rtx2070s.eta_cards == 2 &&
                   sp::card_rates_of_board(0x1E04).known() &&
                   sp::card_rates_of_board(0x1E07).known() &&
                   near(rtx2070s.kappa(), 448e9 / (0.162 * 2048.0 * 40 * 1770e6), 1e-9),
               "Turing: eta from its two lab cards, kappa " + std::to_string(rtx2070s.kappa()));
        // Ampere's two lab cards (RTX 3060, RTX 3090: #794).
        expect(rtx3060.generation == "ga10x" && rtx3060.known() && rtx3060.eta_cards == 2 &&
                   sp::card_rates_of_board(0x2204).known(),
               "Ampere: eta from its two lab cards");
        // Blackwell's two lab cards (RTX 5070 Ti, RTX 5090: DECISIONS 56). The eta is the header's
        // row (fit_eta.py re-reads it when the registry changes; tests/test_round_cost_eta_fit.py
        // pins it).
        double gb20x_eta = 0;
        for (const auto& row : sp::kSmallTEta)
            if (row.generation == "gb20x") gb20x_eta = row.eta;
        const auto rtx5070ti = sp::card_rates_of_board(0x2C05);
        const auto rtx5090   = sp::card_rates_of_board(0x2B85);
        expect(rtx5070ti.generation == "gb20x" && rtx5070ti.known() && rtx5070ti.eta_cards == 2 &&
                   rtx5090.known() && gb20x_eta > 0 &&
                   near(rtx5090.kappa(), 1792e9 / (gb20x_eta * 2048.0 * 170 * 2407e6), 1e-9),
               "Blackwell: eta from two lab cards, kappa " + std::to_string(rtx5090.kappa()));
        const auto from_key = sp::card_rates(card("ad104:60sm", "ad104", "sm89", 89, 60, 2610, 504));
        expect(near(from_key.kappa(), rtx4070ti.kappa(), 1e-9), "a GpuKey's rates as the board's");
        expect(!sp::card_rates(80, 108, 1410000, 1555).known() &&
                   !sp::card_rates_of_board(0x1234).known() && !sp::card_rates(89, 0, 0, 0).known(),
               "no estimate for a generation without eta (A100), an unknown board, or no rates");
    }
    // R(k) golden numbers (fit_eta.py on the same facts): at the RTX 4070 Ti's kappa, at none
    // (bytes alone) and at 0.05.
    {
        struct Golden {
            const char* repo;
            const char* gpu;
            const char* config;
            double r4070ti, r_bytes, r_k005;
        };

        const Golden golden[] = {
            {kQ9, "ad104:60sm", "mtp:3", 1.672812, 1.587408, 1.975274},
            {kQ9, "ad104:60sm", "dflash:7", 1.728930, 1.431237, 2.783223},
            {"unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "gb203:70sm", "dflash:5", 1.857668, 1.660462,
             2.564459},
            {"unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "gb203:70sm", "mtp:2", 1.603740, 1.554161,
             1.781435},
            {"ggml-org/gpt-oss-20b-GGUF", "gb203:70sm", "dflash:3", 2.021061, 1.905428, 2.435942},
        };
        const double k4070 = sp::card_rates_of_board(0x2782).kappa();
        for (const auto& g : golden) {
            const auto& p     = full_head_pair(g.repo, g.gpu);
            const auto config = sp::SpecConfig::parse(g.config);
            const auto a = sp::round_cost(*p.round_facts, config, k4070);
            const auto b = sp::round_cost(*p.round_facts, config, 0.0);
            const auto c = sp::round_cost(*p.round_facts, config, 0.05);
            expect(a && b && c && near(*a, g.r4070ti, 1e-5) && near(*b, g.r_bytes, 1e-5) &&
                       near(*c, g.r_k005, 1e-5),
                   std::string("R of ") + g.repo + " " + g.config);
        }
        expect(!sp::round_cost(*pair_of(kQ9, "ad104:60sm").round_facts, sp::SpecConfig{}, k4070),
               "plain decode has no round");
        // A joint verify of C streams (#303): one stream is the round above; beyond
        // kVerifyColumnRows rows a round is not priced. A DFlash block at C >= 2 is (DECISIONS
        // 107). A dense target's gain falls with C: its weights are read once a pass whatever the
        // rows, so the verify's C x (k + 1) rows add only operations, and the plain step of C rows
        // gains as much from sharing that read. An MoE's may rise: its plain step of C rows already
        // reads more experts, and the verify's read saturates (moe_read_fraction). Two requests
        // read their experts apart.
        for (const auto& g : golden) {
            const auto& p     = full_head_pair(g.repo, g.gpu);
            const auto config = sp::SpecConfig::parse(g.config);
            const auto one = sp::load_gain(*p.round_facts, config, k4070, 2.0, 1, {}, 0, {}, true);
            expect(one && near(*one, 2.0, 1e-12),
                   std::string("one stream's load gain is its own, ") + g.repo + " " + g.config);
            const bool dense = p.round_facts->target.experts == 0;
            for (std::int32_t streams = 2; streams <= 8; ++streams) {
                const auto gain =
                    sp::load_gain(*p.round_facts, config, k4070, 2.0, streams, {}, 0, {}, true);
                const bool priced = streams * (config.k + 1) <= sp::kVerifyColumnRows;
                expect(gain.has_value() == priced && (!gain || (*gain > 0 && (!dense || *gain < 2.0))),
                       std::string("the load gain at ") + std::to_string(streams) +
                           " streams is priced within the measured rows (a dense target's falls), " +
                           g.repo + " " + g.config);
                if (gain) {
                    std::printf("load gain %s %s C=%d: %.4f of 2\n", g.repo, g.config, streams,
                                *gain);
                }
            }
        }
        // The priced rows, said outright: mtp:3 verifies 4 rows a stream (two streams 8, three 12,
        // sixteen streams 64, seventeen 68), a DFlash drafter drafts a block of 16 rows a stream
        // (two streams 32).
        {
            const auto& facts = *pair_of(kQ9, "ad104:60sm").round_facts;
            const auto mtp    = sp::SpecConfig::parse("mtp:3");
            const auto gain   = [&](const char* label, std::int32_t streams, bool tiles) {
                return sp::load_gain(facts, sp::SpecConfig::parse(label), k4070, 2.0, streams, {},
                                       0, {}, tiles);
            };
            expect(gain("mtp:3", 2, true) && gain("mtp:3", 3, true) && gain("mtp:7", 8, true) &&
                       !gain("mtp:8", 8, true),
                   "mtp:3 priced at two and three streams; a verify of 64 rows priced, of 72 not");
            // From two streams the drafter runs k + 1 columns a stream, not its block (the
            // engine's default width, dflash_draft_width): a block of 4 rows prices the same round
            // at two streams, a different one at one.
            {
                sp::RoundFacts narrow             = facts;
                narrow.drafters.at("dflash").rows = 4;
                const auto c3                     = sp::SpecConfig::parse("dflash:3");
                const auto at = [&](const sp::RoundFacts& f, std::int32_t streams) {
                    return sp::joint_round_cost(f, c3, k4070, {}, 0, {}, streams, true);
                };
                expect(at(facts, 2) && at(narrow, 2) &&
                           near(*at(facts, 2), *at(narrow, 2), 1e-12) && at(facts, 1) &&
                           at(narrow, 1) && *at(facts, 1) > *at(narrow, 1),
                       "DFlash at two streams drafts k + 1 columns a stream; at one, its block");
            }
            // DFlash's block of 16 rows a stream priced from two streams (DECISIONS 107, #1337):
            // its gain falls with the streams, below the one-request 2.
            const auto d2 = gain("dflash:3", 2, true), d8 = gain("dflash:3", 8, true);
            expect(d2 && d8 && *d2 < 2.0 && *d8 < *d2,
                   "dflash:3 priced at two and eight streams, falling with them");
            // Without mma.sync tiles (Volta's tiled route, Pascal's none) nothing past 8 rows.
            expect(gain("mtp:3", 2, false) && !gain("mtp:3", 3, false) && !gain("mtp:7", 8, false),
                   "without mma.sync tiles a joint verify past 8 rows is not priced");
            // From two streams DFlash drafts k + 1 columns a stream (dflash_draft_width): dflash:7
            // at three streams runs 24 rows of its own, past its 16-row block, without tiles.
            expect(!gain("dflash:7", 3, false) && !gain("dflash:3", 5, false),
                   "without mma.sync tiles a DFlash pass past its block is not priced");
            // #1526: past 8 rows a verify's dense operations by the route analyzer's linears on the
            // card (VerifyLinears, verify_dense_cost): the small-T price of 8 rows, the linears'
            // step from 8 rows, and a further row at kRowRestShare of the small-T row price less
            // the linears' own slope. A band of the curve flat (9-16, 17-32) costs that rest alone
            // a row.
            {
                const double row     = k4070 * 2.0 * facts.target.params;
                const double outside = sp::kRowRestShare * row / 2; // the slope takes the half
                sp::VerifyLinears v;
                v.dram_bytes_per_s = 504e9;
                v.seconds.assign(sp::kVerifyColumnRows, 0.0);
                for (std::int32_t t = 1; t <= sp::kVerifyColumnRows; ++t) {
                    v.seconds[t - 1] = 10e-3 + (t <= 8    ? row / 2 / 504e9 * (t - 1)
                                                : t <= 16 ? 2e-3
                                                : t <= 32 ? 3.5e-3
                                                          : 6e-3);
                }
                const auto dense = [&](std::int32_t r) {
                    return sp::verify_dense_cost(facts.target, r, k4070, v);
                };
                expect(v.covers(9) && v.covers(64) && !v.covers(65) &&
                           !sp::VerifyLinears{}.covers(9),
                       "the curve covers 1..64 rows once its 1 and 8 are priced");
                expect(near(dense(24) - dense(17), outside * 7, 1e-9 * dense(24)) &&
                           near(dense(32) - dense(24), outside * 8, 1e-9 * dense(32)),
                       "inside a flat band a row costs the work outside the linears alone");
                expect(near(dense(9), row * 8 + 504e9 * (v.seconds[8] - v.seconds[7]) + outside,
                            1e-9 * dense(9)),
                       "at 9 rows: 8 rows' small-T price, the linears' step, one row's rest");
                const auto with = [&](std::int32_t streams, const char* label) {
                    return sp::joint_round_cost(facts, sp::SpecConfig::parse(label), k4070, {}, 0,
                                                {}, streams, true, {}, &v);
                };
                const auto without = [&](std::int32_t streams, const char* label) {
                    return sp::joint_round_cost(facts, sp::SpecConfig::parse(label), k4070, {}, 0,
                                                {}, streams, true);
                };
                expect(with(2, "mtp:3") && without(2, "mtp:3") &&
                           near(*with(2, "mtp:3"), *without(2, "mtp:3"), 1e-12),
                       "within 8 rows the curve changes nothing");
                // At 8 streams depth 3 (32 rows) against depth 2 (24): one band on the card, a
                // third more rows in the tiles' price.
                const double tiles_ratio = *without(8, "mtp:3") / *without(8, "mtp:2");
                const double curve_ratio = *with(8, "mtp:3") / *with(8, "mtp:2");
                expect(curve_ratio < tiles_ratio, "24 and 32 rows in one band: depth 3 at 8 "
                                                  "streams dearer by less than the tiles say");
            }
            // The curve from the facts' own linears (verify_linears): every dense group at the
            // registered price times its count, the experts apart; none without a price or a
            // board; none where a linear has no price at 1 or 8 columns.
            {
                sp::PassFacts pass;
                pass.linears       = {{"gguf:q4_k", 4096, 4096, 10, false, false, false},
                                      {"gguf:q6_k", 1000, 4096, 1, true, false, true},
                                      {"gguf:q4_k", 512, 4096, 64, false, true, false}};
                sp::CardRates card = sp::card_rates(89, 66, 2610000, 504.0);
                sp::set_linear_price({});
                expect(!sp::verify_linears(pass, card), "no price registered: no curve");
                sp::set_linear_price(
                    [](const sp::CardRates&, const sp::LinearGroup& g, std::int32_t tokens) {
                        return g.a16 ? 100.0 : double(g.n) * (tokens <= 8 ? 1.0 : 2.0);
                    });
                const auto v = sp::verify_linears(pass, card);
                expect(v && v->covers(64) && near(v->seconds[0], (10 * 4096 + 100) * 1e-9, 1e-15) &&
                           near(v->seconds[8], (10 * 8192 + 100) * 1e-9, 1e-15),
                       "the dense groups and the head by their counts, the experts apart");
                expect(!sp::verify_linears(pass, sp::CardRates{}), "no board: no curve");
                expect(v && v->dispatched == v->seconds, "one price: one curve");
                // The dispatch's own routes (the ring tile, launched from a graph): a curve apart.
                sp::set_linear_price(
                    [](const sp::CardRates&, const sp::LinearGroup& g, std::int32_t tokens) {
                        return double(g.n) * (tokens <= 8 ? tokens : 9.0);
                    },
                    0.5,
                    [](const sp::CardRates&, const sp::LinearGroup& g, std::int32_t tokens) {
                        return double(g.n) * (tokens <= 8 ? 3.0 : 5.0);
                    });
                const auto tile  = sp::verify_linears(pass, card);
                const double one = (10 * 4096 + 1000) * 1e-9;
                expect(tile && near(tile->seconds[7], 8 * one, 1e-12) &&
                           near(tile->dispatched[0], 3 * one, 1e-12) &&
                           near(tile->dispatched[7], 3 * one, 1e-12) &&
                           near(tile->dispatched[8], 5 * one, 1e-12) &&
                           near(tile->seconds[8], 9 * one, 1e-12),
                       "the dispatch's routes have a curve of their own");
                // Two columns beside six: the tile's step, none, and half of what a row costs
                // beside the linears' own slope. Ten: the step to the wide tile as well.
                if (tile) {
                    pass.params         = 1e10;
                    const double kappa  = 0.01;
                    const double slope  = card.dram_bytes_per_s * one;
                    const double beside = 0.5 * (kappa * 2.0 * pass.params - slope);
                    expect(beside > 0 &&
                               near(sp::verify_columns_cost(pass, 6, 8, kappa, *tile), 2 * beside,
                                    1e-12) &&
                               near(sp::verify_columns_cost(pass, 6, 16, kappa, *tile),
                                    10 * beside + card.dram_bytes_per_s * 2 * one, 1e-12),
                           "a verify's further columns cost the dispatch's step and their rest");
                    sp::RoundFacts round;
                    round.target          = pass;
                    round.target.bytes    = 7e9;
                    round.drafters["mtp"] = {
                        .pass = {.bytes = 1e8, .params = 1e8}, .rows = 1, .per_draft = true};
                    const auto mtp5  = sp::SpecConfig::parse("mtp:5");
                    const auto price = [&](std::int32_t streams, std::int32_t sides) {
                        return *sp::joint_round_cost(round, mtp5, kappa, {}, 0, {}, streams, true,
                                                     {}, tile.get(), sides);
                    };
                    const auto plain = [&](std::int32_t streams) {
                        return round.target.bytes + kappa * 2.0 * streams * pass.params;
                    };
                    for (const auto& [streams, sides] :
                         {std::pair<int, int>{1, 2}, {1, 10}, {2, 3}}) {
                        expect(near(price(streams, sides) - price(streams, 0),
                                    sp::verify_columns_cost(pass, 6 * streams,
                                                            (6 + sides) * streams, kappa, *tile) /
                                        plain(streams),
                                    1e-9),
                               "side drafts are priced as a verify's further columns");
                    }
                }
                sp::set_linear_price({});
            }
        }
        // Which cards' verify GEMMs run mma.sync's tiles (#795): sm_75 on. The Quadro GV100
        // (Volta: its verify of 17 tokens or more takes the tiled route's 128-token blocks) does
        // not, so a pair it measured is never priced past 8 rows (Volta has no small-T eta either:
        // no joint price at all); a Pascal board would not (no MMA): the rule's cut, by compute
        // capability (no Pascal board is in the facts table).
        {
            expect(!sp::card_rates_of_board(0x1DBA).mma_tiles &&
                       sp::card_rates_of_board(0x1E07).mma_tiles &&
                       sp::card_rates_of_board(0x2684).mma_tiles &&
                       sp::card_rates_of_board(0x2C05).mma_tiles,
                   "mma.sync tiles: not the GV100; the RTX 2080 Ti, 4090 and 5070 Ti");
            expect(!sp::card_rates(61, 28, 1582000, 484).mma_tiles &&
                       !sp::card_rates(70, 80, 1627000, 870).mma_tiles &&
                       sp::card_rates(75, 68, 1545000, 616).mma_tiles &&
                       !sp::card_rates(75, 24, 1770000, 288, true).mma_tiles,
                   "mma.sync tiles from sm_75: not Pascal, not Volta, not a GTX 16 board");
            // A GTX 16 board (TU116: mma.sync without tensor cores) by its PCI row and by its key.
            sp::GpuKey gtx        = card("tu116:24sm", "tu116", "sm75", 75, 24, 1770, 288);
            const bool tensor_key = sp::card_rates(gtx).mma_tiles;
            gtx.mma_slow          = true;
            expect(!sp::card_rates_of_board(0x2182).mma_tiles && tensor_key &&
                       !sp::card_rates(gtx).mma_tiles,
                   "the GTX 1660 Ti has no mma.sync tiles, by its row and by its key");
            // Nor Turing's eta (#1331: fitted on the tensor cores' rate): its rounds unpriced.
            expect(!sp::card_rates_of_board(0x2182).known() && !sp::card_rates(gtx).known() &&
                       sp::card_rates(75, 24, 1770000, 288).known(),
                   "the GTX 1660 Ti has no eta, by its row and by its key");
            int volta = 0;
            for (const auto& p : sp::Registry::builtin().pairs()) {
                if (p.lab_board != 0x1DBA || !p.round_facts) { continue; }
                ++volta;
                const sp::Profile home = sp::profile_for_target({&p}, "sm70");
                for (const auto& [label, by_streams] : home.joint_scale) {
                    const auto at = sp::SpecConfig::parse(label);
                    for (const auto& [streams, scale] : by_streams) {
                        expect(streams * (at.k + 1) <= sp::kPricedVerifyRows,
                               "a GV100 pair's joint verify priced within 8 rows only: " + label);
                    }
                }
                for (const auto& [mode, d] : p.round_facts->drafters) {
                    const auto config = sp::SpecConfig::parse(mode + ":3");
                    expect(!sp::load_gain(*p.round_facts, config,
                                          sp::card_rates_of_board(0x2684).kappa(), 2.0, 3, {}, 0,
                                          {}, sp::card_rates_of_board(0x1DBA).mma_tiles),
                           "a GV100 pair at the GV100's tiles: 12 rows not priced");
                }
            }
            expect(volta > 0, "the registry has GV100 pairs");
        }
        // The joint verify past kPricedVerifyRows (#795): its operations at its tiles' rows (one
        // column of 8-token MMA tiles, a power of two of them), its bytes once; within the measured
        // rows the round is round_cost's to the bit.
        {
            for (const auto& [rows, tiles] :
                 std::vector<std::pair<std::int32_t, std::int32_t>>{{1, 1},
                                                                    {5, 5},
                                                                    {8, 8},
                                                                    {9, 16},
                                                                    {12, 16},
                                                                    {16, 16},
                                                                    {17, 24},
                                                                    {24, 24},
                                                                    {32, 32},
                                                                    {33, 40},
                                                                    {64, 64},
                                                                    {65, 0}}) {
                expect(sp::verify_tile_rows(rows) == tiles,
                       "a verify of " + std::to_string(rows) + " rows computes " +
                           std::to_string(tiles) + " rows of tiles");
            }
            for (const auto& p : sp::Registry::builtin().pairs()) {
                if (!p.round_facts) { continue; }
                for (const auto& [mode, d] : p.round_facts->drafters) {
                    for (std::int32_t k = 1; k <= 7; ++k) {
                        auto config = sp::SpecConfig::parse(mode + ":" + std::to_string(k));
                        for (std::int32_t streams = 1; streams * (k + 1) <= sp::kPricedVerifyRows;
                             ++streams) {
                            const auto a =
                                sp::round_cost(*p.round_facts, config, k4070, {}, 0, {}, streams);
                            const auto b = sp::joint_round_cost(*p.round_facts, config, k4070, {},
                                                                0, {}, streams);
                            const auto c = sp::joint_round_cost(*p.round_facts, config, k4070, {},
                                                                0, {}, streams, true);
                            expect(a && b && c && *a == *b && *a == *c,
                                   "within the measured rows the joint round is round_cost's: " +
                                       p.target_repo + " " + config.label());
                        }
                    }
                }
            }
            // Past them, by hand: the 27B's mtp:3 at three streams verifies 12 rows, priced as 16
            // rows of operations over its bytes once; the drafter's passes and the plain step as
            // round_cost's (3 rows each).
            const auto& facts  = *pair_of("unsloth/Qwen3.8-27B-GGUF", "gb203:70sm").round_facts;
            const double k4090 = sp::card_rates_of_board(0x2684).kappa();
            const auto pass    = [&](const sp::PassFacts& f, double rows) {
                return f.bytes + k4090 * 2.0 * rows * f.params;
            };
            const auto& mtp      = facts.drafters.at("mtp");
            const double draft   = pass(mtp.pass, 3) + pass(*mtp.head, 3);
            const double by_hand = (pass(facts.target, 16) + 3 * draft) / pass(facts.target, 3);
            const auto config    = sp::SpecConfig::parse("mtp:3");
            const auto joint     = sp::joint_round_cost(facts, config, k4090, {}, 0, {}, 3, true);
            expect(joint && near(*joint, by_hand, 1e-12),
                   "mtp:3 at three streams: 12 verify rows priced at 16");
            const auto counted = sp::round_cost(facts, config, k4090, {}, 0, {}, 3);
            expect(counted && *joint > *counted, "the tiles' rows price the round dearer");
            expect(!sp::joint_round_cost(facts, config, k4090, {}, 0, {}, 3),
                   "without mma.sync tiles (the default) 12 rows are not priced");
            expect(!sp::joint_round_cost(facts, sp::SpecConfig::parse("mtp:7"), k4090, {}, 0, {}, 9,
                                         true),
                   "a joint verify past kVerifyColumnRows rows (72) is not priced");
            // The RTX 4090's R_1 / R_C of the 27B's mtp:3 (Qwen3.8 27B, #795): at 4 streams 16 rows
            // and at 8 streams 32, whole tiles both; at 5 streams 20 rows in three tiles, 24
            // (#1315). Printed for the comparison with the lab's measured gains a request (x1.816
            // at C = 4, x1.502 at C = 8; the one-request gain the product prices them from is
            // test_plan_drafter_kinds's). Pinned: the values written down from the facts before the
            // consumers read them.
            const std::map<std::int32_t, double> written{
                {2, 0.9395}, {3, 0.8240}, {4, 0.8463}, {5, 0.7583}, {8, 0.7253}};
            for (std::int32_t streams = 2; streams <= 8; ++streams) {
                const auto scale =
                    sp::load_gain(facts, config, k4090, 1.0, streams, {}, 0, {}, true);
                expect(scale && *scale > 0 && *scale < 1,
                       "the 27B's mtp:3 priced on the RTX 4090 at " + std::to_string(streams) +
                           " streams");
                if (const auto w = written.find(streams); w != written.end()) {
                    expect(scale && std::abs(*scale - w->second) < 5e-5,
                           "the 27B's mtp:3 R_1 / R_C on the RTX 4090 at " +
                               std::to_string(streams) + " streams as written down");
                }
                std::printf("Qwen3.8 27B mtp:3 RTX 4090 C=%d (%d verify rows, %d of tiles): "
                            "R_1 / R_C %.4f\n",
                            streams, streams * 4, sp::verify_tile_rows(streams * 4),
                            scale ? *scale : 0.0);
            }
        }
        // Against measurements on the RTX 4090, Qwen3.6-35B-A3B UD-Q4_K_M (2026-11-04). The plain
        // step (held within 3 %): graph durations of one server, one request then two at once,
        // 3.964 ms and 4.805 ms, 1.212 one-request steps. The round (reported, not held): spec-tune
        // then spec-tune --load 2, dflash:3+head 1.884x plain at one request (3.20 tokens a round),
        // C = 2 bound 3 1.609x (3.12 a round), so R_1 / R_2 = (1.609 / 3.12) / (1.884 / 3.20) =
        // 0.876, both load cells holding the requests' turnover (the plain one 1.356 a step).
        // That joint round drafts 32 rows, past the priced rows (load_gain refuses it): the R_1 /
        // R_2 printed is round_cost outside its measured range. Launches are left out of both
        // sides here (launch_bytes 0).
        {
            const auto& p      = full_head_pair("unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "gb203:70sm");
            const double k4090 = sp::card_rates_of_board(0x2684).kappa();
            const auto pass    = [&](std::int32_t streams) {
                return sp::plain_step_cost(*p.round_facts, k4090, streams);
            };
            const auto config = sp::SpecConfig::parse("dflash:3+head");
            const auto r1 = sp::round_cost(*p.round_facts, config, k4090, p.tune.proposal_rows, 0, {}, 1);
            const auto r2 = sp::round_cost(*p.round_facts, config, k4090, p.tune.proposal_rows, 0, {}, 2);
            std::printf("Qwen3.6-35B-A3B RTX 4090: two-row plain step %.3f one-row steps (measured "
                        "1.212); dflash:3+head R_1 / R_2 %.3f (measured 0.876 at load)\n",
                        pass(2) / pass(1), r1 && r2 ? *r1 / *r2 : 0.0);
            expect(std::abs(pass(2) / pass(1) - 1.212) < 0.03 * 1.212,
                   "the two-request plain step within 3 % of its graph durations (RTX 4090)");
        }
        // Against a measurement (reported, not held: the load cells ran another engine build
        // and corpus than the pair's one-request rounds): Gemma 4 26B A4B QAT UD-Q4_K_XL with its
        // MTP on the RTX 5080, C = 2 over plain at C = 2, bound 2 610.0 / 388.0 and bound 3
        // 645.7 / 388.0 (drafter_registry.json, load_measured_on, 2026-09-28).
        {
            const auto& p     = pair_of("unsloth/gemma-4-26B-A4B-it-qat-GGUF", "gb203:70sm");
            const double k5080 = sp::card_rates_of_board(0x2C02).kappa();
            for (const char* label : {"mtp:2", "mtp:3"}) {
                const auto config = sp::SpecConfig::parse(label);
                const auto ratio  = sp::load_gain(*p.round_facts, config, k5080, 1.0, 2);
                std::printf("Gemma 26B QAT RTX 5080 %s: R_1 / R_2 %.4f\n", label, ratio ? *ratio : 0.0);
            }
        }
    }
    // The joint verify's price in a profile at home (#303): two Ada lab cards that choose alike
    // give the profile R_1 / R_C of its choice at every depth up to it and every priced stream
    // count, the round cost's own (load_gain at a gain of 1) on the lab board's rates. A priced
    // scale is what a plan's estimate multiplies the one-request gain by.
    {
        // The registry's rows carry kernel counts, which add the launch term (the block below);
        // without them the scale is the round cost's own ratio.
        auto lab = pair_of(kQ9, "ad104:60sm");
        for (auto& m : lab.tune.measurements) { m.graph_kernels = m.graph_rounds = 0; }
        // A measured configuration no choice names and too slow to be one (the shallowest MTP row,
        // which the round cost prices, with the other draft head, at ten times its decode time):
        // a reselection can still name it, so it is priced too.
        {
            const sp::Measurement* shallowest = nullptr;
            for (const auto& m : lab.tune.measurements) {
                if (m.config.mode == sp::Mode::Mtp &&
                    (!shallowest || m.config.k < shallowest->config.k)) {
                    shallowest = &m;
                }
            }
            expect(shallowest != nullptr, "the pair measured MTP");
            if (shallowest) {
                sp::Measurement slow      = *shallowest;
                slow.config.proposal_head = !slow.config.proposal_head;
                slow.seconds *= 10;
                lab.tune.measurements.push_back(slow);
            }
        }
        auto second         = lab; // the same measurement on a second Ada card
        second.tune.key.gpu = "ad102:128sm";
        const auto home     = sp::profile_for_target({&lab, &second}, "sm89");
        const double kappa  = sp::card_rates_of_board(lab.lab_board).kappa();
        // The plain step of C streams at the rows share of the lab board's generation (DECISIONS
        // 118).
        const std::string generation = sp::card_rates_of_board(lab.lab_board).generation;
        expect(!home.joint_scale.empty(), "a home profile prices its joint verify");
        const auto direct_at = [&](const sp::SpecConfig& at, std::int32_t streams) {
            return sp::load_gain(*lab.round_facts, at, kappa, 1.0, streams,
                                 at.proposal_head ? lab.tune.proposal_rows : sp::ProposalRows{}, 0,
                                 {}, true, generation);
        };
        // Every priced entry is load_gain's.
        int compared = 0;
        for (const auto& [label, by_streams] : home.joint_scale) {
            const auto at = sp::SpecConfig::parse(label);
            for (const auto& [streams, scale] : by_streams) {
                const auto direct = direct_at(at, streams);
                expect(direct && near(scale, *direct, 1e-12) && scale > 0 && std::isfinite(scale),
                       "the joint scale is load_gain's at " + label + " x" +
                           std::to_string(streams));
                ++compared;
            }
        }
        // And every depth up to the non-thinking choice (mtp:3+head on this pair) is priced
        // wherever the round cost prices it.
        const sp::SpecConfig chosen = home.non_thinking.config;
        expect(chosen.enabled() && chosen.mode == sp::Mode::Mtp,
               "the non-thinking choice drafts with MTP on this pair");
        for (std::int32_t k = 1; k <= chosen.k; ++k) {
            sp::SpecConfig at = chosen;
            at.k              = k;
            const auto found  = home.joint_scale.find(at.label());
            for (std::int32_t streams = 2; streams <= sp::kPricedStreams; ++streams) {
                const bool listed =
                    found != home.joint_scale.end() && found->second.contains(streams);
                expect(listed == direct_at(at, streams).has_value(),
                       "priced exactly where the round cost prices " + at.label() + " x" +
                           std::to_string(streams));
            }
        }
        expect(compared > 0, "the joint scale was compared with load_gain");
        // The plain step's price at 2..kPricedStreams streams (#777) on the same rates: the
        // weights read once, so above one stream's and below C of them, never falling with C;
        // without a launch time on the board, plain_step_cost's ratio itself.
        const sp::CardRates lab_rates = sp::card_rates_of_board(lab.lab_board);
        expect(home.plain_step_scale.size() == std::size_t(sp::kPricedStreams - 1),
               "the plain step priced at every count the joint verify may be");
        double previous = 1.0;
        for (const auto& [streams, scale] : home.plain_step_scale) {
            expect(scale >= previous && scale >= 1.0 && scale <= double(streams),
                   "a plain step of " + std::to_string(streams) + " streams costs " +
                       std::to_string(scale) + " of one stream's");
            if (lab_rates.launch_bytes() <= 0) {
                expect(near(scale,
                            sp::plain_step_cost(*lab.round_facts, kappa, streams, generation) /
                                sp::plain_step_cost(*lab.round_facts, kappa, 1, generation),
                            1e-12),
                       "the plain step's price is plain_step_cost's at " + std::to_string(streams));
            }
            previous = scale;
        }
        // Not only the choices: every measured configuration is priced (a reselection, the plan's
        // per-mode drafter axis or an engine that runs only the served choices, picks among them).
        std::set<std::string> by_choice; // what pricing the choices' depths alone would cover
        for (const sp::Choice* c : {&home.overall, &home.thinking, &home.non_thinking}) {
            for (std::int32_t k = 1; c->config.enabled() && k <= c->config.k; ++k) {
                sp::SpecConfig at = c->config;
                at.k              = k;
                by_choice.insert(at.label());
            }
        }
        int unchosen = 0;
        for (const auto& m : home.measurements) {
            if (!m.config.enabled()) { continue; }
            if (!by_choice.contains(m.config.label()) && direct_at(m.config, 2)) { ++unchosen; }
            const auto found = home.joint_scale.find(m.config.label());
            expect((found != home.joint_scale.end() && found->second.contains(2)) ==
                       direct_at(m.config, 2).has_value(),
                   "a measured configuration is priced where the round cost prices it: " +
                       m.config.label());
        }
        expect(unchosen > 0, "the pair has a measured configuration that no choice names");
        // The price of side drafts (Profile::side_price): the same round with that many more
        // columns a row over the chains' alone, for MTP, up to 15 drafts a row.
        const auto beside = [&](const sp::SpecConfig& at, std::int32_t streams,
                                std::int32_t sides) {
            return sp::joint_round_cost(*lab.round_facts, at, kappa,
                                        at.proposal_head ? lab.tune.proposal_rows
                                                         : sp::ProposalRows{},
                                        0, {}, streams, true, generation, nullptr, sides);
        };
        std::size_t side_prices = 0;
        for (const auto& [label, by_streams] : home.side_price) {
            const auto at = sp::SpecConfig::parse(label);
            expect(at.mode == sp::Mode::Mtp && by_streams.contains(1),
                   "side drafts are priced beside an MTP chain, from one stream on: " + label);
            for (const auto& [streams, over] : by_streams) {
                // 15 drafts a row at most, and a joint verify is priced to kVerifyColumnRows.
                const std::int32_t most = std::min(15, sp::kVerifyColumnRows / streams - 1) - at.k;
                expect(over.size() == std::size_t(most),
                       "every count a joint verify can hold is priced: " + label);
                const auto alone = beside(at, streams, 0);
                double previous  = 1.0;
                for (std::size_t i = 0; i < over.size(); ++i) {
                    const auto with = beside(at, streams, std::int32_t(i) + 1);
                    expect(alone && with && near(over[i], *with / *alone, 1e-12) &&
                               over[i] >= previous,
                           "a side draft's price is its column's in the joint round: " + label +
                               " x" + std::to_string(streams) + " +" + std::to_string(i + 1));
                    previous = over[i];
                    ++side_prices;
                }
            }
        }
        expect(side_prices > 0 && home.side_price.contains(chosen.label()),
               "the choice's side drafts are priced");
        // One card of the generation is no home (the portable choice): the joint verify is
        // priced only for a profile at home.
        expect(sp::profile_for_target({&lab}, "sm89").joint_scale.empty() &&
                   sp::profile_for_target({&lab}, "sm89").plain_step_scale.empty(),
               "a profile that is not at home prices no joint verify and no plain step");
    }
    // A MoE's side drafts have no price (joint_round_cost), so a start takes none.
    {
        const auto& lab     = pair_of("unsloth/gemma-4-26B-A4B-it-qat-GGUF", "gb203:70sm");
        auto second         = lab; // the same measurement on a second Blackwell card
        second.tune.key.gpu = "gb202:170sm";
        const auto home     = sp::profile_for_target({&lab, &second}, "sm120");
        expect(lab.round_facts->target.experts > 0 && !home.joint_scale.empty() &&
                   home.side_price.empty(),
               "a MoE prices its joint verify and no side drafts");
    }
    // How many more columns a row takes: the count whose round yields the most tokens for its
    // price, from the chain's own measurements and the share of its breaks that many give back.
    {
        expect(sp::mended_share(0, 1) == 0 && near(sp::mended_share(0, 5), 0.197670, 1e-5) &&
                   near(sp::mended_share(2, 5), 0.369669, 1e-5) &&
                   near(sp::mended_share(10, 5), 0.631880, 1e-5) &&
                   near(sp::mended_share(8, 7), 0.585848, 1e-5) &&
                   near(sp::mended_share(14, 1), 0.845653, 1e-5) && sp::mended_share(-1, 5) == 0,
               "the share of the breaks that columns at the likeliest places give back");
        for (std::int32_t depth = 1; depth <= 14; ++depth) {
            for (std::int32_t sides = 1; sides <= 15 - depth; ++sides) {
                expect(sp::mended_share(sides, depth) >= sp::mended_share(sides - 1, depth) &&
                           sp::mended_share(sides, depth) <= 1.0,
                       "one more side draft mends no less");
            }
        }
        const sp::SpecConfig mtp5 = sp::SpecConfig::parse("mtp:5");
        const auto sides_of       = [](const sp::Profile& profile, const sp::SpecConfig& config,
                                 std::int32_t streams) {
            return sp::priced_columns(profile, config, streams).sides;
        };
        sp::Profile p;
        p.chooses_columns = true;
        sp::Measurement m;
        m.config       = mtp5;
        m.family       = "math";
        m.rounds       = 1000;
        m.drafted      = 5000;
        m.accepted     = 2100;
        m.tokens       = 3100;
        m.seconds      = 10;
        p.measurements = {m};
        p.side_price   = {{"mtp:5",
                           {{1, std::vector<double>(10, 1.0)},
                            {2, {1.005, 1.01, 1.2, 1.2, 1.2}},
                            {3, {1.2, 1.2, 1.4}}}},
                          {"mtp:3", {{1, {1.0, 1.0}}}},
                          {"mtp:4+head", {{1, {1.0}}}}};
        expect(sides_of(p, mtp5, 1) == 10, "columns that cost nothing are all taken");
        expect(sides_of(p, mtp5, 2) == 2,
               "the count stops where the next column costs more than it mends");
        expect(sides_of(p, mtp5, 3) == 0, "none where every count costs more");
        expect(sides_of(p, mtp5, 4) == 0, "none at a count of streams not priced");
        expect(sides_of(p, sp::SpecConfig::parse("mtp:3"), 1) == 2,
               "a depth not measured reads the nearest one's acceptance");
        expect(sides_of(p, sp::SpecConfig::parse("mtp:4+head"), 1) == 0,
               "none where its drafter was not measured");
        expect(sides_of(p, sp::SpecConfig::parse("mtp:2"), 1) == 0,
               "none where the depth is not priced");
        // Two sections of as many tokens: the hard one holds twice the time and most of the breaks,
        // so two side drafts save the mix 4.7 % of its rounds, and 3.7 % of the pooled round's.
        m.rounds             = 200;
        m.drafted            = 1000;
        m.accepted           = 800;
        m.tokens             = 1000;
        sp::Measurement hard = m;
        hard.family          = "prose";
        hard.rounds          = 400;
        hard.drafted         = 2000;
        hard.accepted        = 560;
        p.measurements       = {m, hard};
        p.side_price         = {{"mtp:5", {{1, {1.2, 1.044}}, {2, {1.2, 1.055}}}}};
        expect(sides_of(p, mtp5, 1) == 2 && sides_of(p, mtp5, 2) == 0,
               "the breaks weigh by the time their section takes");
        // A token's time: with the count that pays, else with none, whose columns bring a share of
        // the breaks back all the same; the hard section alone gains more than the mix.
        const auto over = [&](std::int32_t streams, std::optional<bool> thinking = std::nullopt) {
            return sp::priced_columns(p, mtp5, streams, thinking).time;
        };
        const double none = over(2);
        expect(near(none, 0.9408, 1e-3) && over(1) < none && over(3) == none,
               "the chosen columns shorten a token's time with side drafts and without");
        expect(over(1, false) == over(1) && over(1, true) == over(1),
               "both sections are answers, and a group without rounds of its own reads the mix");
        expect(sp::priced_columns(p, sp::SpecConfig::parse("dflash:5"), 1).time == 1.0,
               "a drafter whose rounds verify whole chains");
        p.measurements = {hard};
        expect(over(1) < none, "the hard section gains more than the mix");
        p.chooses_columns = false;
        expect(over(1) == 1.0 && sides_of(p, mtp5, 1) == 0,
               "a family whose rounds verify whole chains");
        // A published profile keeps its choices' tokens a round and no measurements.
        {
            sp::Profile published;
            published.chooses_columns = true;
            published.side_price      = {{"mtp:5", {{1, {1.2, 1.044}}, {2, {1.2, 1.055}}}}};
            expect(sides_of(published, mtp5, 1) == 0 &&
                       sp::priced_columns(published, mtp5, 1).time == 1.0,
                   "nothing known of its rounds");
            published.overall.config           = mtp5;
            published.overall.tokens_per_round = 3.4; // the two sections pooled
            const auto pooled                  = sp::priced_columns(published, mtp5, 1);
            expect(pooled.sides == 0 && near(pooled.time, 0.9588, 1e-3),
                   "the default's rounds: two side drafts save 3.5 % of them for 4.4");
            published.non_thinking                  = published.overall;
            published.non_thinking.tokens_per_round = 2.4;
            const auto hard_text                    = sp::priced_columns(published, mtp5, 1);
            expect(hard_text.sides == 2 && hard_text.time < pooled.time,
                   "the answers' own choice goes before it");
            published.non_thinking.config = sp::SpecConfig::parse("mtp:5+head");
            expect(sp::priced_columns(published, mtp5, 1).time == pooled.time,
                   "a choice with another head says nothing of it");
            const auto headed =
                sp::priced_columns(published, sp::SpecConfig::parse("mtp:5+head"), 1);
            expect(headed.time == pooled.time && headed.sides == pooled.sides,
                   "a head nobody priced reads the other one's");
        }
        // The depth at several streams, by the whole chain's price and with the chosen columns:
        // three streams have room for ten drafts a row for next to nothing at depth 3 and none at
        // depth 5, whose chain alone is worth 3 % more there.
        p.measurements        = {m, hard};
        sp::Measurement plain = m;
        plain.config          = sp::SpecConfig{};
        plain.rounds = plain.drafted = plain.accepted = 0;
        plain.tokens                                  = 1000;
        plain.seconds                                 = 30;
        p.measurements.push_back(plain);
        plain.family = "prose";
        p.measurements.push_back(plain);
        p.overall.config      = mtp5;
        p.overall.tok_s       = 2.0;
        p.overall.plain_tok_s = 1.0;
        p.round_price_one     = {{"mtp:3", 0.9}, {"mtp:5", 1.0}};
        const auto shallow    = sp::priced_gain(p, sp::SpecConfig::parse("mtp:3"), std::nullopt);
        expect(shallow.has_value(), "a shallower depth's gain from the deeper one's");
        p.joint_scale = {{"mtp:3", {{3, 0.8 * 2.0 / *shallow}}}, {"mtp:5", {{3, 0.8 * 1.03}}}};
        p.side_price  = {{"mtp:3", {{3, std::vector<double>(10, 1.01)}}},
                         {"mtp:5", {{3, std::vector<double>(10, 1.5)}}}};
        for (const bool chooses : {false, true}) {
            p.chooses_columns         = chooses;
            p.joint_scale["mtp:3"][2] = p.joint_scale["mtp:3"][3];
            p.joint_scale["mtp:5"][2] = p.joint_scale["mtp:5"][3];
            p.side_price["mtp:3"][2]  = p.side_price["mtp:3"][3];
            p.side_price["mtp:5"][2]  = p.side_price["mtp:5"][3];
            const std::string load    = sp::load_label(sp::facts_load(p));
            expect(load == (chooses ? "2:3,4:0" : "2:5,4:0"),
                   "the depth under load with the columns it leaves room for: " + load);
        }
    }
    // Under the generation median the profile is selected on the record that measured the most
    // configurations, which may be another card's. A card with a lab record of its own is priced
    // by the facts on that record (DECISIONS 118), its joint verify on its own board's rates: here
    // an RTX 4090 asks, its record measured one configuration fewer than the RTX 4070 Ti's, and
    // every priced entry is load_gain's at the RTX 4090's rates, not the RTX 4070 Ti's.
    {
        auto wide = pair_of(kQ9, "ad104:60sm");
        for (auto& m : wide.tune.measurements) { m.graph_kernels = m.graph_rounds = 0; }
        auto own         = wide;
        own.tune.key.gpu = "ad102:128sm";
        own.lab_board    = 0x2684;
        // A measured configuration no choice runs (the deepest such): without it the own record
        // covers one configuration fewer, so the profile is selected on the other card's record.
        const auto both = sp::profile_for_target({&wide, &own}, "sm89");
        const auto runs = [&](const sp::SpecConfig& c) {
            return c == both.overall.config || c == both.thinking.config ||
                   c == both.non_thinking.config ||
                   (both.fit_fallback && c == both.fit_fallback->config);
        };
        std::optional<sp::SpecConfig> dropped;
        for (const auto& m : own.tune.measurements) {
            if (m.config.enabled() && m.rounds > 0 && !runs(m.config) &&
                (!dropped || m.config.k > dropped->k)) {
                dropped = m.config;
            }
        }
        expect(dropped.has_value(), "the pair measured a configuration no choice runs");
        if (dropped) {
            std::erase_if(own.tune.measurements,
                          [&](const sp::Measurement& m) { return m.config == *dropped; });
        }
        const sp::GpuKey rtx4090 = card("ad102:128sm", "ad102", "sm89", 89, 128, 2520, 1008);
        const auto asked         = sp::profile_for_target({&wide, &own}, "sm89", {}, &rtx4090);
        const double kappa_own   = sp::card_rates_of_board(own.lab_board).kappa();
        const double kappa_wide  = sp::card_rates_of_board(wide.lab_board).kappa();
        expect(kappa_own > 0 && kappa_wide > 0 && !near(kappa_own, kappa_wide, 0.01),
               "the two boards' rates differ");
        expect(both.overall.config.enabled() && !asked.joint_scale.empty() &&
                   asked.load_basis == "facts",
               "the own record priced by the facts, its joint verify too");
        const auto at_kappa = [&](const sp::SpecConfig& at, std::int32_t streams, double kappa) {
            return sp::load_gain(*own.round_facts, at, kappa, 1.0, streams,
                                 at.proposal_head ? own.tune.proposal_rows : sp::ProposalRows{}, 0,
                                 {}, true, "ada");
        };
        int compared = 0, apart = 0;
        for (const auto& [label, by_streams] : asked.joint_scale) {
            const auto at = sp::SpecConfig::parse(label);
            for (const auto& [streams, scale] : by_streams) {
                const auto here  = at_kappa(at, streams, kappa_own);
                const auto there = at_kappa(at, streams, kappa_wide);
                expect(here && near(scale, *here, 1e-12),
                       "the joint scale is priced on the asking card's own board at " + label +
                           " x" + std::to_string(streams));
                if (there && !near(scale, *there, 1e-9)) { ++apart; }
                ++compared;
            }
        }
        expect(compared > 0 && apart == compared,
               "every entry of the own board's price differs from the other record's board's");
        // No card named: the record the profile was selected on prices it, as before.
        const auto unnamed = sp::profile_for_target({&wide, &own}, "sm89");
        bool on_base       = !unnamed.joint_scale.empty();
        for (const auto& [label, by_streams] : unnamed.joint_scale) {
            const auto at = sp::SpecConfig::parse(label);
            for (const auto& [streams, scale] : by_streams) {
                const auto there = at_kappa(at, streams, kappa_wide);
                on_base          = on_base && there && near(scale, *there, 1e-12);
            }
        }
        expect(on_base, "with no card named the selected record's board prices the joint verify");
        // An own record without facts prices nothing (its measurement stands, not the other
        // record's board's price); one without a board is priced by the facts on the asking
        // card's own rates (they are known: the record's board is not needed, DECISIONS 118).
        auto no_facts = own;
        no_facts.round_facts.reset();
        expect(sp::profile_for_target({&wide, &no_facts}, "sm89", {}, &rtx4090).joint_scale.empty(),
               "an own record without facts prices no joint verify");
        auto no_board      = own;
        no_board.lab_board = 0;
        {
            const auto unboarded = sp::profile_for_target({&wide, &no_board}, "sm89", {}, &rtx4090);
            bool on_card         = !unboarded.joint_scale.empty();
            for (const auto& [label, by_streams] : unboarded.joint_scale) {
                const auto at = sp::SpecConfig::parse(label);
                for (const auto& [streams, scale] : by_streams) {
                    const auto here = at_kappa(at, streams, sp::card_rates(rtx4090).kappa());
                    on_card         = on_card && here && near(scale, *here, 1e-12);
                }
            }
            expect(on_card, "an own record without a board: priced on the asking card's rates");
        }
        // The own record's launch counts are in its price too: with them kept (the other record's
        // stay zeroed) an entry is priced apart from the same entry without them.
        auto counted         = pair_of(kQ9, "ad104:60sm");
        counted.tune.key.gpu = own.tune.key.gpu;
        counted.lab_board    = own.lab_board;
        if (dropped) {
            std::erase_if(counted.tune.measurements,
                          [&](const sp::Measurement& m) { return m.config == *dropped; });
        }
        const auto with_counts = sp::profile_for_target({&wide, &counted}, "sm89", {}, &rtx4090);
        int shared = 0, moved = 0;
        for (const auto& [label, by_streams] : asked.joint_scale) {
            const auto other = with_counts.joint_scale.find(label);
            if (other == with_counts.joint_scale.end()) { continue; }
            for (const auto& [streams, scale] : by_streams) {
                const auto at = other->second.find(streams);
                if (at == other->second.end()) { continue; }
                ++shared;
                if (!near(scale, at->second, 1e-9)) { ++moved; }
            }
        }
        expect(with_counts.overall.config == asked.overall.config && shared > 0 && moved > 0,
               "the own record's launch counts are in the joint verify's price");
    }
    // The draft head over the rows an artifact's proposal head carries (#205: MTP reads its own
    // 57,344-row prefix of the 147,456 rows it read before, Qwen3.5-9B Q4_K_M, Q6_K head). The
    // rounds/s gain R(147,456) / R(57,344) - 1 against hard50's on the RTX 4060 Ti:
    // +9.4 / +12.9 / +16.5 / +19.6 % at mtp:2..5.
    {
        const auto& facts = *pair_of(kQ9, "ad104:60sm").round_facts;
        const double k4060 = sp::card_rates_of_board(0x2805).kappa();
        const sp::ProposalRows before{{{"mtp", 147456}}}, after{{{"mtp", 57344}}};
        const double measured[] = {0.094, 0.129, 0.165, 0.196};
        for (int k = 2; k <= 5; ++k) {
            const auto config = sp::SpecConfig::parse("mtp:" + std::to_string(k));
            const auto r0     = sp::round_cost(facts, config, k4060, before);
            const auto r1     = sp::round_cost(facts, config, k4060, after);
            expect(r0 && r1 && std::abs(*r0 / *r1 - 1 - measured[k - 2]) < 0.007,
                   "the MTP head's rows: rounds/s gain within 0.7 pp of hard50's at mtp:" +
                       std::to_string(k));
        }
        const auto config = sp::SpecConfig::parse("mtp:3");
        expect(sp::round_cost(facts, config, k4060) ==
                       sp::round_cost(facts, config, k4060, sp::ProposalRows{{{"dflash", 1024}}}) &&
                   sp::round_cost(facts, config, k4060) ==
                       sp::round_cost(facts, config, k4060, sp::ProposalRows{{{"mtp", 1u << 30}}}),
               "another mode's rows, or rows past the head's, leave the full head");
        const auto dflash = sp::SpecConfig::parse("dflash:7");
        expect(*sp::round_cost(facts, dflash, k4060, sp::ProposalRows{{{"dflash", 147456}}}) <
                   *sp::round_cost(facts, dflash, k4060),
               "DFlash's head over the k drafts reads the proposal rows too");
        // A checkpoint's head (BF16 here): its proposal rows are stored Q4_G64_FP16 (4.25 bits a
        // value), a GGUF's in the head's own format (its bytes' share, above).
        {
            sp::RoundFacts f;
            f.target = sp::PassFacts{.bytes = 1000, .params = 1000};
            sp::DraftFacts d;
            d.pass = sp::PassFacts{.bytes = 100, .params = 100};
            d.head = sp::PassFacts{.bytes = 2.0 * 1000 * 64, .params = 1000.0 * 64};
            d.head->linears = {{.format = "bf16", .n = 1000, .k = 64, .count = 1, .head = true}};
            f.drafters["mtp"] = d;
            const auto c = sp::SpecConfig::parse("mtp:2");
            const auto r = sp::round_cost(f, c, 0.0, sp::ProposalRows{{{"mtp", 100}}});
            expect(r && near(*r, (1000 + 2 * (100 + 100 * 64 * 4.25 / 8)) / 1000, 1e-12),
                   "a checkpoint's proposal rows at Q4_G64_FP16's 4.25 bits");
        }
        // Each kernel a round's graphs launch, and a plain step's, at the card's launch time:
        // R = (C_round + L n_round) / (C_step + L n_step), L = t0 x eta_dram x BW.
        {
            sp::RoundFacts f;
            f.target          = sp::PassFacts{.bytes = 1000, .params = 1000};
            f.drafters["mtp"] = sp::DraftFacts{.pass = sp::PassFacts{.bytes = 100, .params = 100}};
            const auto c      = sp::SpecConfig::parse("mtp:2");
            const auto r = sp::round_cost(f, c, 0.0, {}, 2.0, sp::RoundLaunches{.round = 50, .step = 30});
            expect(r && near(*r, (1000 + 200 + 2.0 * 50) / (1000 + 2.0 * 30), 1e-12),
                   "a round's kernel launches and a plain step's");
            expect(sp::round_cost(f, c, 0.0, {}, 2.0, sp::RoundLaunches{.round = 50}) ==
                       sp::round_cost(f, c, 0.0),
                   "launches not counted for the plain step: none added");
            const auto ada = sp::card_rates_of_board(0x2782);
            expect(near(ada.launch_bytes(), 1.5e-6 * 0.946 * ada.dram_bytes_per_s, 1e-12) &&
                       sp::card_rates_of_board(0x2503).launch_bytes() == 0 &&
                       sp::card_rates_of_board(0x2C05).launch_bytes() == 0,
                   "Ada's launch time; Ampere and gb20x none (not fitted)");
        }
        // The class table's case (#1315): nothing the Engine runs is priced at two streams. The
        // choices are the served ones where the profile has them, at any depth up to their own.
        {
            sp::Profile p;
            p.overall.config       = sp::SpecConfig::parse("mtp:3");
            p.joint_scale["mtp:2"] = {{2, 0.9}, {3, 0.8}};
            expect(sp::prices_two_streams(p), "a shallower depth of the own default is priced");
            p.joint_scale.erase("mtp:2");
            p.joint_scale["mtp:3"] = {{3, 0.8}};
            expect(!sp::prices_two_streams(p), "three streams only: two are not priced");
            p.joint_scale["mtp:3"][2] = 0.9;
            sp::ServedChoices served;
            served.overall.config = sp::SpecConfig::parse("dflash:7");
            p.served              = served;
            expect(!sp::prices_two_streams(p), "the Engine serves a choice unpriced at two "
                                               "streams: the own MTP's price is not it");
            p.joint_scale["dflash:7"] = {{2, 0.95}};
            expect(sp::prices_two_streams(p), "the served choice priced");
            // One choice unpriced at two streams (a DFlash2 thinking choice beside an MTP
            // default, #1321) vetoes every depth of facts_load's one bound: not priced.
            p.served.reset();
            p.thinking.config = sp::SpecConfig::parse("dflash2:7");
            expect(
                !sp::prices_two_streams(p),
                "an MTP default beside a thinking choice unpriced at two streams counts as priced");
            // A choice whose drafter the facts lack is not served: it does not count
            // (runnable_of, as price_load prices; Opus on #1327).
            sp::RoundFacts mtp_only;
            mtp_only.drafters["mtp"] = {};
            expect(sp::prices_two_streams(sp::runnable_of(p, mtp_only)),
                   "a DFlash2 choice whose drafter the facts lack still counts");
            p.joint_scale["dflash2:7"] = {{2, 0.9}};
            expect(sp::prices_two_streams(p), "every choice priced at two streams");
        }
        // A tune's graph kernels round-trip, and an estimate prices them: more kernels a round,
        // a dearer round.
        {
            auto counted = pair_of(kQ9, "ad104:60sm");
            const std::string mtp3 = "mtp:3+head";
            for (auto& m : counted.tune.measurements) {
                m.graph_rounds  = std::max<std::int64_t>(m.config.enabled() ? m.rounds : m.tokens, 1);
                m.graph_kernels = (m.config.enabled() ? 500 : 311) * m.graph_rounds;
            }
            const auto again = sp::parse_pair(sp::pair_json(counted));
            expect(again.tune.measurements.front().graph_kernels ==
                           counted.tune.measurements.front().graph_kernels &&
                       again.tune.measurements.front().graph_rounds ==
                           counted.tune.measurements.front().graph_rounds,
                   "graph kernels and their launches round-trip");
            const auto rtx4060 = card("ad106:34sm", "ad106", "sm89", 89, 34, 2535, 288);
            const auto with    = sp::round_cost_estimate(counted, rtx4060);
            const auto without = sp::round_cost_estimate(pair_of(kQ9, "ad104:60sm"), rtx4060);
            expect(with.known && without.known && with.cost.at(mtp3) != without.cost.at(mtp3),
                   "counted launches enter the estimate");
            // Each section counts once, as in its measured cost: a section of other kernel
            // counts that ran ten times the rounds moves nothing.
            const std::string first = counted.tune.measurements.front().family;
            auto mixed              = counted;
            for (auto& m : mixed.tune.measurements) {
                if (m.family != first) { m.graph_kernels += 200 * m.graph_rounds; }
            }
            auto longer = mixed;
            for (auto& m : longer.tune.measurements) {
                if (m.family == first) {
                    m.graph_kernels *= 10;
                    m.graph_rounds *= 10;
                }
            }
            const auto a = sp::round_cost_estimate(mixed, rtx4060);
            const auto b = sp::round_cost_estimate(longer, rtx4060);
            expect(std::any_of(mixed.tune.measurements.begin(), mixed.tune.measurements.end(),
                               [&](const auto& m) { return m.family != first; }) &&
                       a.known && b.known && near(a.cost.at(mtp3), b.cost.at(mtp3), 1e-12),
                   "launch counts average over the sections, not their rounds");
        }
        // price_joint's launch path (#303): with the lab's kernel counts, the joint scale is
        // load_gain's with the same launch term on R_1 and R_C, (verify_C + draft_C + L n_round) /
        // (plain_C + L n_step) over the one-stream's, not the no-launch ratio.
        {
            const auto& base_lab = pair_of(kQ9, "ad104:60sm");
            auto lab             = base_lab;
            // Only mtp:3 (with or without the head) drafts (4 rows a stream: priced at two
            // streams); the registry's own choice may be a DFlash block or a depth past the priced
            // rows, which has no scale.
            std::erase_if(lab.tune.measurements, [](const auto& m) {
                return m.config.enabled() && (m.config.mode != sp::Mode::Mtp || m.config.k != 3);
            });
            for (auto& m : lab.tune.measurements) {
                m.graph_rounds =
                    std::max<std::int64_t>(m.config.enabled() ? m.rounds : m.tokens, 1);
                m.graph_kernels = (m.config.enabled() ? 500 : 311) * m.graph_rounds;
            }
            auto second         = lab;
            second.tune.key.gpu = "ad102:128sm";
            const auto home     = sp::profile_for_target({&lab, &second}, "sm89");
            const auto chosen   = home.overall.config;
            const auto rates    = sp::card_rates_of_board(lab.lab_board);
            const auto found    = home.joint_scale.find(chosen.label());
            expect(chosen.enabled() && rates.launch_bytes() > 0 &&
                       found != home.joint_scale.end() && found->second.contains(2),
                   "a counted lab prices its choice's joint verify at two streams");
            if (chosen.enabled() && rates.launch_bytes() > 0 && found != home.joint_scale.end() &&
                found->second.contains(2)) {
                const sp::ProposalRows rows =
                    chosen.proposal_head ? lab.tune.proposal_rows : sp::ProposalRows{};
                const sp::RoundLaunches counted{.round = 500, .step = 311};
                const auto with =
                    sp::load_gain(*lab.round_facts, chosen, rates.kappa(), 1.0, 2, rows,
                                  rates.launch_bytes(), counted, true, rates.generation);
                const auto without = sp::load_gain(*lab.round_facts, chosen, rates.kappa(), 1.0, 2,
                                                   rows, 0, {}, true, rates.generation);
                const double scale = found->second.at(2);
                expect(with && without && near(scale, *with, 1e-12),
                       "the joint scale carries the lab's kernel launches");
                expect(with && without && std::abs(*with - *without) > 1e-9 &&
                           std::abs(scale - *without) > 1e-9,
                       "the launch term moves the scale off the no-launch ratio");
                // The no-launch scale is the same pair without counts (the earlier block's value).
                auto first_plain = lab; // the same filtered pair, its kernel counts erased
                for (auto& m : first_plain.tune.measurements) {
                    m.graph_kernels = m.graph_rounds = 0;
                }
                auto second_plain         = first_plain;
                second_plain.tune.key.gpu = "ad102:128sm";
                const auto plain_home =
                    sp::profile_for_target({&first_plain, &second_plain}, "sm89");
                const auto plain = plain_home.joint_scale.find(chosen.label());
                expect(plain != plain_home.joint_scale.end() && plain->second.contains(2) &&
                           without && near(plain->second.at(2), *without, 1e-12),
                       "without counts the scale is the no-launch ratio");
                // Sections of other kernel counts: the scale is the sections' R_1 averaged over
                // their R_C averaged, as the estimate averages a configuration's round, not the
                // sections' own ratios averaged.
                auto uneven             = lab;
                const std::string first = uneven.tune.measurements.front().family;
                std::set<std::string> drafted;
                std::set<std::string> timed;
                for (auto& m : uneven.tune.measurements) {
                    if (m.config.enabled() && m.family != first) {
                        m.graph_kernels += 4000 * m.graph_rounds;
                    }
                    if (m.config.enabled() && m.config.label() == chosen.label()) {
                        drafted.insert(m.family);
                    }
                    if (!m.config.enabled() && m.tokens > 0 && m.seconds > 0) {
                        timed.insert(m.family);
                    }
                }
                auto uneven_second         = uneven;
                uneven_second.tune.key.gpu = "ad102:128sm";
                const auto uneven_home = sp::profile_for_target({&uneven, &uneven_second}, "sm89");
                const auto mixed       = uneven_home.joint_scale.find(chosen.label());
                double one             = 0;
                double joint           = 0;
                double ratios          = 0;
                int sections           = 0;
                for (const std::string& family : drafted) {
                    if (!timed.contains(family)) { continue; }
                    const sp::RoundLaunches section{.round = family == first ? 500.0 : 4500.0,
                                                    .step  = 311};
                    const auto r1 = sp::joint_round_cost(*lab.round_facts, chosen, rates.kappa(),
                                                         rows, rates.launch_bytes(), section, 1,
                                                         true, rates.generation);
                    const auto rc = sp::joint_round_cost(*lab.round_facts, chosen, rates.kappa(),
                                                         rows, rates.launch_bytes(), section, 2,
                                                         true, rates.generation);
                    if (!r1 || !rc) { continue; }
                    one += *r1;
                    joint += *rc;
                    ratios += *r1 / *rc;
                    ++sections;
                }
                expect(uneven_home.overall.config == chosen && sections >= 2 &&
                           mixed != uneven_home.joint_scale.end() && mixed->second.contains(2) &&
                           near(mixed->second.at(2), one / joint, 1e-12),
                       "uneven sections: the averaged R_1 over the averaged R_C");
                expect(sections >= 2 && std::abs(one / joint - ratios / sections) > 1e-9,
                       "which the sections' ratios averaged would miss");
            }
        }
        // The lab's rows ride in its tune (spec-tune records them): they round-trip; zero rows are
        // refused.
        auto pair                            = full_head_pair(kQ9, "ad104:60sm");
        pair.tune.proposal_rows              = after;
        const auto again                     = sp::parse_pair(sp::pair_json(pair));
        expect(again.tune.proposal_rows == after, "a tune's proposal rows round-trip");
        auto zero                            = sp::pair_json(pair);
        zero["tune"]["proposal_rows"]["mtp"] = 0;
        bool refused                         = false;
        try {
            (void)sp::parse_pair(zero);
        } catch (const std::runtime_error&) { refused = true; }
        expect(refused, "zero proposal rows are refused");
        // The lab card's own rounds at its rows, the card's at its artifact's: a lab artifact of
        // the full head and a card's of MTP's prefix price the card's MTP rounds cheaper.
        const auto rtx4060ti = card("ad106:34sm", "ad106", "sm89", 89, 34, 2535, 288);
        const auto lab       = sp::round_cost_estimate(full_head_pair(kQ9, "ad104:60sm"), rtx4060ti);
        const auto mine      = sp::round_cost_estimate(full_head_pair(kQ9, "ad104:60sm"), rtx4060ti, &after);
        expect(lab.known && mine.known && mine.cost.at("mtp:3") < lab.cost.at("mtp:3") &&
                   mine.cost.at("dflash:7") == lab.cost.at("dflash:7"),
               "the card's artifact rows price its MTP rounds; DFlash's (not named) stay");
        // A tune's "mtp:3" drafted with the full head whatever rows its artifact had: its own
        // rounds priced so (only a "+head" label drafted through the rows).
        const auto plain_labels = sp::round_cost_estimate(pair, rtx4060ti);
        expect(plain_labels.known && plain_labels.cost.at("mtp:3") == lab.cost.at("mtp:3"),
               "a configuration without +head was measured with the full head");
        // A start whose artifact serves MTP through its head drafts every MTP round through it:
        // where the lab measured the "+head" twin, the full-head label (its acceptance the full
        // head's) is left out. Qwen4's sibling quantizations took mtp:3 over the measured
        // mtp:2+head when both were priced at the start's head rows.
        {
            const auto& q4 = pair_of("unsloth/Qwen4-35B-A3B-GGUF", "ad102:128sm");
            const sp::ProposalRows head{{{"mtp", 57344}}};
            const auto with    = sp::round_cost_estimate(q4, rtx4060ti, &head);
            const auto without = sp::round_cost_estimate(q4, rtx4060ti);
            expect(with.known && without.known && !with.cost.contains("mtp:2") &&
                       !with.cost.contains("mtp:3") && with.cost.contains("mtp:2+head") &&
                       without.cost.contains("mtp:2") && without.cost.contains("mtp:2+head"),
                   "a start with the head prices only the +head twins it runs");
            sp::SelectOptions headed;
            headed.proposal_rows = head;
            const sp::Profile p  = sp::profile_for_target({&q4}, "sm89", headed, &rtx4060ti);
            expect(p.overall.config.proposal_head && p.thinking.config.proposal_head &&
                       p.non_thinking.config.proposal_head,
                   "a Qwen4 sibling start with the head takes a measured +head choice, got " +
                       p.overall.config.label());
        }
        // An artifact's rows: its proposal head where a Use binds it to the drafter, MTP its
        // own prefix (drafter_rows), DFlash all of them; DFlash2 none (the whole domain).
        namespace art = ninferno::artifact;
        art::Directory dir;
        for (const char* c : {"text", "mtp", "dflash", "dflash2"}) { dir.components[c] = {}; }
        dir.components["text"].proposal =
            art::Proposal{.indexed = true, .rows = 147456, .drafter_rows = {{"mtp", 57344}}};
        for (const char* c : {"mtp", "dflash", "dflash2"}) {
            dir.uses[{"proposal/head", std::string(c) + "/final_hidden"}] = {};
        }
        expect(sp::artifact_proposal_rows(dir) == sp::ProposalRows{{{"mtp", 57344}, {"dflash", 147456}}},
               "an artifact's proposal rows: MTP its prefix, DFlash all, DFlash2 none");
        // A head without row views (row-scaled FP8 here): MTP reads all its rows.
        art::TensorObject fp8;
        fp8.id     = "head";
        fp8.layout = "row_scale_v1";
        dir.objects.push_back(fp8);
        dir.bindings["proposal/head"].parts.push_back({.object = {.index = 0}, .begin = 0, .end = 1});
        expect(sp::artifact_proposal_rows(dir).of("mtp") == 147456,
               "a head with no row views: MTP reads all its rows");
        dir.bindings.clear();
        dir.objects.clear();
        dir.uses.erase({"proposal/head", "mtp/final_hidden"});
        expect(sp::artifact_proposal_rows(dir).of("mtp") == 0, "a head not bound to MTP: its full head");
        dir.components["text"].proposal.reset();
        expect(sp::artifact_proposal_rows(dir).empty(), "no proposal head: the full head");
    }
    // Round facts read off an artifact's directory (#1315): the target's matrices summed by the
    // component whose input reads them, each slice once; routed experts apart with the config's
    // split; the output head apart as a GGUF linear; a built-in MTP's own matrices without the
    // target head it reads; a separate DFlash drafter's block rows with the target's head.
    {
        namespace art     = ninferno::artifact;
        const auto tensor = [](const char* id, art::Shape shape, const char* format,
                               std::uint64_t bytes) {
            art::TensorObject t;
            t.id     = id;
            t.shape  = std::move(shape);
            t.format = format;
            t.bytes  = bytes;
            return art::Object{t};
        };
        const auto whole = [](std::size_t object) {
            art::Binding b;
            b.whole_object = true;
            b.parts.push_back({.object = {.index = object}});
            return b;
        };
        art::Directory dir;
        dir.components["text"].config = {{"moe", {{"num_experts", 4}, {"num_experts_per_tok", 2}}}};
        dir.components["mtp"].target  = "text";
        dir.objects                   = {tensor("q", {8, 16}, "q8_g32_fp16", 128),
                                         tensor("experts", {32, 16}, "ggml_q4_k", 512),
                                         tensor("head", {32, 16}, "ggml_q6_k", 256),
                                         tensor("mtp_q", {8, 16}, "q8_g32_fp16", 64)};
        dir.bindings["text/layers/0/attn/q"]         = whole(0);
        dir.uses[{"text/layers/0/attn/q", "text/x"}] = {.parameter = "text/layers/0/attn/q",
                                                        .input     = "text/x"};
        dir.uses[{"text/layers/0/attn/q", "text/y"}] = {.parameter = "text/layers/0/attn/q",
                                                        .input     = "text/y"};
        for (std::uint64_t i = 0; i < 4; ++i) {
            const std::string p = "text/layers/0/mlp/experts/" + std::to_string(i) + "/up";
            art::Binding b;
            b.parts.push_back({.object = {.index = 1}, .begin = i * 128, .end = (i + 1) * 128});
            dir.bindings[p]         = b;
            dir.uses[{p, "text/x"}] = {.parameter = p, .input = "text/x"};
        }
        dir.bindings["text/output_head"]             = whole(2);
        dir.uses[{"text/output_head", "text/final"}] = {.parameter = "text/output_head",
                                                        .input     = "text/final"};
        dir.uses[{"text/output_head", "mtp/final"}]  = {.parameter = "text/output_head",
                                                        .input     = "mtp/final"};
        dir.bindings["mtp/layers/0/q"]               = whole(3);
        dir.uses[{"mtp/layers/0/q", "mtp/x"}] = {.parameter = "mtp/layers/0/q", .input = "mtp/x"};

        art::Directory dflash;
        dflash.components["text"].config           = {{"model_type", "dflash"}, {"block_size", 8}};
        dflash.objects                             = {tensor("d_q", {10, 10}, "q8_g32_fp16", 100)};
        dflash.bindings["text/layers/0/q"]         = whole(0);
        dflash.uses[{"text/layers/0/q", "text/x"}] = {.parameter = "text/layers/0/q",
                                                      .input     = "text/x"};
        const art::Directory* separate[]           = {&dflash};

        const auto facts = sp::artifact_round_facts(dir, separate);
        expect(facts.has_value(), "an artifact's round facts read");
        if (facts) {
            const sp::PassFacts& t = facts->target;
            expect(t.bytes == 384 && t.params == 640 && t.expert_bytes == 512 &&
                       t.expert_params == 512 && t.experts == 4 && t.experts_used == 2,
                   "the target: its matrices once, the head in, the experts apart by the config");
            // Every matrix a group (#1526: the verify curve prices them), the head one of them.
            std::vector<sp::LinearGroup> heads;
            for (const auto& g : t.linears) {
                if (g.head) { heads.push_back(g); }
            }
            expect(heads.size() == 1 && heads[0].format == "gguf:Q6_K" && heads[0].n == 32 &&
                       heads[0].k == 16 && heads[0].count == 1,
                   "the target's output head, a GGUF linear by its stored format");
            expect(t.linears.size() > 1 &&
                       std::any_of(t.linears.begin(), t.linears.end(),
                                   [](const sp::LinearGroup& g) { return g.expert; }) &&
                       std::any_of(t.linears.begin(), t.linears.end(),
                                   [](const sp::LinearGroup& g) { return !g.head && !g.expert; }),
                   "the target's other matrices listed too, the routed experts flagged");
            const auto mtp = facts->drafters.find("mtp");
            expect(mtp != facts->drafters.end() && mtp->second.pass.bytes == 64 &&
                       mtp->second.pass.params == 128 && mtp->second.rows == 1 &&
                       mtp->second.per_draft && mtp->second.head && mtp->second.head->bytes == 256,
                   "the built-in MTP: its own matrices per draft, the target's head apart");
            const auto df = facts->drafters.find("dflash");
            expect(df != facts->drafters.end() && df->second.pass.bytes == 100 &&
                       df->second.rows == 8 && !df->second.per_draft && df->second.head &&
                       df->second.head->bytes == 256,
                   "a separate DFlash drafter: its block's rows a round, the target's head");
        }
        // No target to read: nothing.
        art::Directory empty;
        expect(!sp::artifact_round_facts(empty).has_value(), "no target component: no facts");
    }
    // A card nobody measured the pair on: the facts price its rounds, the lab card's measurement
    // raising them where it found rounds dearer than their bytes, and say so.
    {
        const auto& gemma = pair_of("unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606 Q4_K_M",
                                    "ad104:60sm");
        const auto rtx4060ti = card("ad106:34sm", "ad106", "sm89", 89, 34, 2535, 288);
        const auto est       = sp::round_cost_estimate(gemma, rtx4060ti);
        expect(est.known && est.cost.contains("mtp:3"), "Gemma 4's rounds priced for another card");
        // A lab card that measured its rounds dearer than their bytes raises the estimate and says
        // so (the fresh 4070 Ti pair measures them at their bytes: a copy made 50 % dearer).
        // Its counts erased: the registry's tune is a stale engine's (its kernels a round fall from
        // mtp:3 to mtp:4), whose rounds raise nothing (DECISIONS 118).
        auto dearer = gemma;
        for (auto& m : dearer.tune.measurements) {
            if (m.config.enabled()) { m.seconds *= 1.5; }
            m.graph_kernels = m.graph_rounds = 0;
        }
        const auto raised = sp::round_cost_estimate(dearer, rtx4060ti);
        expect(raised.known && raised.note.find("conservative") != std::string::npos &&
                   raised.cost.at("mtp:3") > est.cost.at("mtp:3"),
               "rounds dearer than their bytes on the lab card: raised, said: " + raised.note);
        auto stale = gemma;
        for (auto& m : stale.tune.measurements) {
            if (m.config.enabled()) { m.seconds *= 1.5; }
        }
        const auto kept = sp::round_cost_estimate(stale, rtx4060ti);
        expect(kept.known && kept.note.find("stale engine") != std::string::npos &&
                   kept.note.find("conservative") == std::string::npos &&
                   near(kept.cost.at("mtp:3"), est.cost.at("mtp:3"), 1e-12),
               "a stale engine's dearer rounds raise nothing, said: " + kept.note);
        const auto q9         = pair_of(kQ9, "ad104:60sm");
        const auto deep       = sp::round_cost_estimate(q9, rtx4060ti);
        expect(deep.known && !deep.cost.contains("dflash:11+head") && deep.cost.contains("dflash:7+head"),
               "deeper than kPortableDepth is not estimated away from the lab card");
        auto no_facts        = q9;
        no_facts.round_facts.reset();
        expect(!sp::round_cost_estimate(no_facts, rtx4060ti).known &&
                   !sp::round_cost_estimate(q9, sp::GpuKey{{"*"}, 0, false}).known,
               "no facts, or no rates: no estimate (the measured ratios stand)");
        // Two lab cards of its generation (RTX 4090, RTX 4070 Ti): the nearer by rates prices it,
        // whichever class id sorts first (the 4060 Ti is the 4070 Ti's size, not the 4090's).
        const auto& gemma_4090 = pair_of(
            "unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606 Q4_K_M", "ad102:128sm");
        std::string both_note, near_note;
        (void)sp::profile_for_target({&gemma_4090, &gemma}, "sm89", {}, &rtx4060ti, &both_note);
        (void)sp::profile_for_target({&gemma}, "sm89", {}, &rtx4060ti, &near_note);
        expect(!both_note.empty() && both_note == near_note,
               "the nearest lab board's pair prices a card of its generation: " + both_note);
    }
    // The load bounds of a pair priced for another card are derived from the round cost on that
    // card's rates, not from its multiprocessors: at C streams the depth (of those measured, up to
    // each choice's) that gains most over plain decode, its one-request gain times R_1 / R_C, plain
    // where none gains, the shallowest of the choices' (one table serves them all), each count on
    // its own and recorded where the depth changes (DECISIONS 117). From theory, not read back from
    // the product's tables: C x (k + 1) verify rows are priced at C = 2..kPricedStreams (8)
    // streams up to kVerifyColumnRows (64), past 8 rows at their tiles' rows (#795); a DFlash
    // choice is priced from 2 streams at its k + 1 columns a stream (DECISIONS 107; before it, its
    // block was not priced there and held the 9B's profile at plain from 2: 2:0, now 2:3,9:0, the
    // test's own run of the price). Both tables below are that computed result (the test's own
    // run), not a measurement: at each count the depth whose C x (k + 1) rows fill their 8-row
    // tiles best. Gemma's 2:3,3:4,4:3,5:2,6:3,7:2,9:0: depth 3 verifies 8 rows at 2 streams and 16
    // at 4, depth 4 15 rows (16 of tiles) at 3, depth 2 15 at 5 and 21 (24) at 7, depth 3 24 at 6;
    // 9 streams are past the priced counts (plain). The registry's kernel counts change none of
    // it: a joint verify launches what a wide one does at every depth (wide_launches). The 9B's
    // 2:3,3:7,4:3,9:0: depth 7's 24 rows fill three tiles at 3 streams. Rows past 8 are priced
    // below what they cost on the cards #1412 profiled (its second tile), so this 3:7 is the
    // price's error showing, which the greedy order hid (DECISIONS 117).
    {
        const auto no_counts = [](sp::MeasuredPair pair) {
            for (auto& m : pair.tune.measurements) { m.graph_kernels = m.graph_rounds = 0; }
            return pair;
        };
        const std::string gemma =
            "unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606 Q4_K_M";
        const sp::GpuKey small = card("ad106:34sm", "ad106", "sm89", 89, 34, 2535, 288);
        const sp::GpuKey large = card("ad102:128sm", "ad102", "sm89", 89, 128, 2520, 1008);

        struct Expected {
            std::string target;
            const char* expected; // on both cards, with the registry's kernel counts and without
        };

        for (const auto& [target, expected] : {Expected{std::string(kQ9), "2:3,3:7,4:3,9:0"},
                                               Expected{gemma, "2:3,3:4,4:3,5:2,6:3,7:2,9:0"}}) {
            // With the registry's kernel counts (the launch term in both rounds); without them the
            // scale below is the round cost's own ratio.
            const auto counted = pair_of(target, "ad104:60sm");
            for (const sp::GpuKey* rtx : {&small, &large}) {
                const sp::Profile p = sp::profile_for_target({&counted}, "sm89", {}, rtx);
                expect(sp::load_label(p.load) == expected, target.substr(0, 24) +
                                                               " with kernel counts: load " +
                                                               sp::load_label(p.load));
            }
            const auto lab = no_counts(counted);
            std::vector<sp::Profile> by_card;
            for (const sp::GpuKey* rtx : {&small, &large}) {
                sp::Profile p = sp::profile_for_target({&lab}, "sm89", {}, rtx);
                expect(p.load_basis == "facts" && sp::load_label(p.load) == expected,
                       target.substr(0, 24) + ": load " + sp::load_label(p.load) + ", expected " +
                           expected);
                by_card.push_back(std::move(p));
            }
            if (target == gemma) {
                const sp::Profile& p = by_card[0];
                // The depth a joint verify is priced at 2 streams for (C x (k + 1) <= 8).
                auto config = p.overall.config;
                config.k    = 3;
                const sp::ProposalRows rows =
                    config.proposal_head ? lab.tune.proposal_rows : sp::ProposalRows{};
                double previous = 0;
                for (std::size_t i = 0; i < 2; ++i) {
                    const sp::GpuKey& rtx = i == 0 ? small : large;
                    const auto ratio =
                        sp::load_gain(*lab.round_facts, config, sp::card_rates(rtx).kappa(), 1.0, 2,
                                      rows, 0, {}, true, sp::card_rates(rtx).generation);
                    const auto found      = by_card[i].joint_scale.find(config.label());
                    // The plumbing (this card's rates, the head rows, the depth's table), not
                    // load_gain's math, which the checks above pin.
                    expect(ratio && found != by_card[i].joint_scale.end() &&
                               found->second.contains(2) &&
                               std::abs(found->second.at(2) - *ratio) < 1e-9,
                           "R_1 / R_2 of " + config.label() + " on the card's own rates");
                    if (ratio) {
                        expect(i == 0 || std::abs(*ratio - previous) > 1e-6,
                               "the joint verify's price differs between the two cards");
                        previous = *ratio;
                    }
                }
            }
        }
        // The asking card's draft head (SelectOptions::proposal_rows, what its artifact serves):
        // the joint verify is priced with those rows, for every configuration (a start drafts
        // through the head whatever the label), not the lab artifact's. Qwen's MTP drafter reads
        // a head in its round facts (Gemma's does not, so its price does not depend on the rows).
        const auto qwen = no_counts(pair_of(std::string(kQ9), "ad104:60sm"));
        sp::SelectOptions with_head;
        with_head.proposal_rows    = sp::ProposalRows{{{"mtp", 4096}}};
        const sp::Profile headed   = sp::profile_for_target({&qwen}, "sm89", with_head, &small);
        const sp::Profile unheaded = sp::profile_for_target({&qwen}, "sm89", {}, &small);
        std::string compared;
        for (const auto& [label, by_streams] : headed.joint_scale) {
            const sp::SpecConfig config = sp::SpecConfig::parse(label);
            if (config.mode != sp::Mode::Mtp || !by_streams.contains(2)) { continue; }
            const auto at_head = sp::load_gain(
                *qwen.round_facts, config, sp::card_rates(small).kappa(), 1.0, 2,
                *with_head.proposal_rows, 0, {}, true, sp::card_rates(small).generation);
            expect(at_head && std::abs(by_streams.at(2) - *at_head) < 1e-9,
                   "R_1 / R_2 of " + label + " with the asking card's head rows");
            const auto other = unheaded.joint_scale.find(label);
            expect(other != unheaded.joint_scale.end() && other->second.contains(2) &&
                       std::abs(by_streams.at(2) - other->second.at(2)) > 1e-6,
                   "the head rows change the joint verify's price of " + label);
            compared = label;
            break;
        }
        expect(!compared.empty(), "an MTP configuration of the Qwen pair is priced at two streams");
        // A choice whose drafter the facts lack (an unreadable sidecar) is not served, so it
        // bounds nothing: the MTP default keeps the table it has alone (Codex on #1319).
        {
            sp::RoundFacts mtp_only = *qwen.round_facts;
            mtp_only.drafters.erase("dflash");
            sp::Profile alone  = unheaded;
            alone.thinking     = sp::Choice{};
            alone.non_thinking = sp::Choice{};
            alone.served.reset();
            sp::Profile mixed          = alone;
            mixed.thinking.config      = sp::SpecConfig::parse("dflash:7");
            mixed.thinking.tok_s       = 2.0;
            mixed.thinking.plain_tok_s = 1.0;
            sp::price_load(alone, mtp_only, sp::card_rates(small), nullptr);
            sp::price_load(mixed, mtp_only, sp::card_rates(small), nullptr);
            expect(alone.overall.config.mode == sp::Mode::Mtp && alone.load.size() > 1 &&
                       sp::load_label(mixed.load) == sp::load_label(alone.load),
                   "a DFlash choice without its facts leaves the MTP table (" +
                       sp::load_label(mixed.load) + " vs " + sp::load_label(alone.load) + ")");
            sp::Profile none_run             = mixed;
            none_run.overall                 = sp::Choice{};
            none_run.joint_scale["dflash:7"] = {{2, 0.9}}; // a scale left from an earlier price
            sp::price_load(none_run, mtp_only, sp::card_rates(small), nullptr);
            expect(sp::load_label(none_run.load) == "2:0" && none_run.load_basis == "none" &&
                       none_run.joint_scale.empty() && !sp::prices_two_streams(none_run),
                   "no choice the Engine runs has its facts: unpriced 2:0, not an empty table (" +
                       sp::load_label(none_run.load) + ", " + none_run.load_basis + ")");
        }
    }
    // facts_load on its own (synthetic tables): at each count the depth whose gain times
    // R_1 / R_C is above 1, plain decode where none is (a product of exactly 1 included), and the
    // table ends at the first plain count.
    {
        sp::Profile p;
        p.overall.config      = sp::SpecConfig::parse("mtp:1");
        p.overall.tok_s       = 2.0; // a gain of 2 at its own depth
        p.overall.plain_tok_s = 1.0;
        const std::string one = p.overall.config.label();
        p.joint_scale[one]    = {{2, 0.8}, {3, 0.5}, {4, 0.9}};
        expect(sp::load_label(sp::facts_load(p)) == "2:1,3:0",
               "2 x 0.5 = 1 at three streams: plain there, not depth 1 (" +
                   sp::load_label(sp::facts_load(p)) + ")");
        p.joint_scale[one][3] = 0.51;
        expect(sp::load_label(sp::facts_load(p)) == "2:1,5:0",
               "above 1 through four streams, unpriced at five: plain from five (" +
                   sp::load_label(sp::facts_load(p)) + ")");
        p.joint_scale.clear();
        expect(sp::load_label(sp::facts_load(p)) == "2:0", "nothing priced: plain from two");
    }
    // The overall default's gain at a shallower depth is over every section, as its own gain is:
    // mtp:1 doubles the speed of math, code and prose and runs the thinking section at a tenth,
    // so over the mix it gains 0.2 / 0.195; at R_1 / R_2 = 0.6 the non-thinking sections' gain
    // (2 x 0.6 = 1.2) would draft at two streams, the overall one (0.615) does not.
    {
        sp::Profile p;
        p.overall.config       = sp::SpecConfig::parse("mtp:2");
        p.overall.tok_s        = 2.0;
        p.overall.plain_tok_s  = 1.0;
        sp::SpecConfig shallow = p.overall.config;
        shallow.k              = 1;
        for (const char* family : {"math", "code", "prose", "thinking"}) {
            const bool thinking = std::string(family) == "thinking";
            p.measurements.push_back({.family = family, .tokens = 100, .seconds = 1.0});
            p.measurements.push_back({.config  = shallow,
                                      .family  = family,
                                      .tokens  = 100,
                                      .seconds = thinking ? 10.0 : 0.5});
        }
        p.joint_scale[shallow.label()] = {{2, 0.6}};
        const auto overall             = sp::measured_gain(p, shallow, std::nullopt);
        const auto non_thinking        = sp::measured_gain(p, shallow, false);
        expect(overall && std::abs(*overall - 0.2 / 0.195) < 1e-9 && non_thinking &&
                   std::abs(*non_thinking - 2.0) < 1e-9,
               "the gain over every section and over the non-thinking ones");
        expect(sp::load_label(sp::facts_load(p)) == "2:0",
               "the overall default's shallower depth at its own sections' gain: plain (" +
                   sp::load_label(sp::facts_load(p)) + ")");
    }
    // One bound serves every choice: under it each runs min(bound, its own depth), and every one
    // must gain there. An overall mtp:3 that gains at depth 3 only (1.2 against 0.84 at depth 1,
    // depth 2 unpriced) beside a thinking mtp:1 that gains at 1 (1.4): the bound at two streams is
    // 3 (the thinking choice still runs 1), not the thinking choice's 1, which the overall one
    // would run at a loss.
    {
        sp::Profile p;
        p.overall.config         = sp::SpecConfig::parse("mtp:3");
        p.overall.tok_s          = 2.0;
        p.overall.plain_tok_s    = 1.0;
        p.thinking.config        = sp::SpecConfig::parse("mtp:1");
        p.thinking.tok_s         = 2.0;
        p.thinking.plain_tok_s   = 1.0;
        const sp::SpecConfig one = p.thinking.config;
        for (const char* family : {"math", "code", "prose", "thinking"}) {
            const bool thinking = std::string(family) == "thinking";
            p.measurements.push_back({.family = family, .tokens = 100, .seconds = 1.0});
            p.measurements.push_back(
                {.config = one, .family = family, .tokens = 100, .seconds = thinking ? 0.5 : 0.85});
        }
        const auto overall_at_one = sp::measured_gain(p, one, std::nullopt);
        expect(overall_at_one && std::abs(*overall_at_one - 0.2 / 0.1665) < 1e-9,
               "the overall default's gain at depth 1 over the mix");
        p.joint_scale[one.label()]              = {{2, 0.7}};
        p.joint_scale[p.overall.config.label()] = {{2, 0.6}};
        expect(sp::load_label(sp::facts_load(p)) == "2:3,3:0",
               "a bound every choice gains under: 3 at two streams (" +
                   sp::load_label(sp::facts_load(p)) + ")");
        // The thinking choice loses at its only depth (2 x 0.45): no bound serves both, plain.
        p.joint_scale[one.label()] = {{2, 0.45}};
        expect(sp::load_label(sp::facts_load(p)) == "2:0",
               "no depth serves every choice: plain (" + sp::load_label(sp::facts_load(p)) + ")");
        // Leximin, not the least gain alone: a thinking mtp:1 at x1.1 runs depth 1 under a bound
        // of 1 and of 3 alike (1.1 x 0.95 = 1.045, the least under both), so it does not decide;
        // the overall default gains more under 3 (2 x 0.6 = 1.2) than under 1 (1.2012 x 0.95 =
        // 1.141), so the bound is 3, not the shallower of a tie on the least gain.
        p.thinking.tok_s           = 1.1;
        p.joint_scale[one.label()] = {{2, 0.95}};
        expect(sp::load_label(sp::facts_load(p)) == "2:3,3:0",
               "a choice indifferent to the depth does not decide: 3 (" +
                   sp::load_label(sp::facts_load(p)) + ")");
        // The overall default alone, depth 1 best at two streams (1.2012 x 0.95 against
        // 2 x 0.55) and losing at three (x 0.5), while depth 3 gains at three (2 x 0.6): each
        // count ranks every priced depth (DECISIONS 117), so three streams run depth 3, not plain
        // decode under the bound of two streams (the greedy order before it gave 2:1,3:0). Four
        // streams are not priced: plain from there. These R_1 / R_C are synthetic, chosen for the
        // rule: R_1 / R_3 above R_1 / R_2 (a joint verify of three streams cheaper per round than
        // of two) is not physical.
        p.thinking                              = {};
        p.joint_scale[one.label()]              = {{2, 0.95}, {3, 0.5}};
        p.joint_scale[p.overall.config.label()] = {{2, 0.55}, {3, 0.6}};
        expect(sp::load_label(sp::facts_load(p)) == "2:1,3:3,4:0",
               "each count ranks every depth: 1 at two streams, 3 at three (" +
                   sp::load_label(sp::facts_load(p)) + ")");
    }
    // One configuration for every request (facts_load_one: no per-request choice): a thinking
    // mtp:3 (x2.5 on the thinking section, x1.25 on the answers) beside a non-thinking mtp:1
    // (x1.538 on the answers, x1.667 thinking). facts_load lets each run its own depth: under 3
    // the non-thinking one still runs 1, so 3 (thinking 2.5 x 0.8 = 2). Run for every request,
    // mtp:3 drafts the answers too: under 3 they gain 1.25 x 0.8 = 1 (no gain), under 1
    // 1.538 x 0.9, so the bound is 1 (#1350: the 5090 35B ran dflash:7 where depth 3 gained).
    {
        sp::Profile p;
        p.thinking.config          = sp::SpecConfig::parse("mtp:3");
        p.thinking.tok_s           = 2.5;
        p.thinking.plain_tok_s     = 1.0;
        p.non_thinking.config      = sp::SpecConfig::parse("mtp:1");
        p.non_thinking.tok_s       = 1.0 / 0.65;
        p.non_thinking.plain_tok_s = 1.0;
        for (const char* family : {"math", "code", "prose", "thinking"}) {
            const bool thinking = std::string(family) == "thinking";
            p.measurements.push_back({.family = family, .tokens = 100, .seconds = 1.0});
            p.measurements.push_back({.config  = p.thinking.config,
                                      .family  = family,
                                      .tokens  = 100,
                                      .seconds = thinking ? 0.4 : 0.8});
            p.measurements.push_back({.config  = p.non_thinking.config,
                                      .family  = family,
                                      .tokens  = 100,
                                      .seconds = thinking ? 0.6 : 0.65});
        }
        p.joint_scale["mtp:1"] = {{2, 0.9}};
        p.joint_scale["mtp:3"] = {{2, 0.8}};
        expect(sp::load_label(sp::facts_load(p)) == "2:3,3:0",
               "each choice at its own depth: 3 (" + sp::load_label(sp::facts_load(p)) + ")");
        const auto one = sp::facts_load_one(p, p.thinking, true);
        expect(one && sp::load_label(*one) == "2:1,3:0",
               "one configuration for every request, judged on the answers too: 1 (" +
                   (one ? sp::load_label(*one) : std::string("none")) + ")");
        sp::Choice unmeasured;
        unmeasured.config = sp::SpecConfig::parse("mtp:2");
        expect(!sp::facts_load_one(p, unmeasured, true),
               "a configuration measured on no section: none");
        // A server without thinking: one group, the answers (mtp:1 there: 1.538 x 0.9).
        const auto answers = sp::facts_load_one(p, p.non_thinking, false);
        expect(answers && sp::load_label(*answers) == "2:1,3:0",
               "the answers alone: 1 (" + (answers ? sp::load_label(*answers) : "none") + ")");
        // The thinking group alone decides nothing when the server does not think: a profile
        // measured on the thinking section only gives no table without thinking.
        sp::Profile only = p;
        std::erase_if(only.measurements,
                      [](const sp::Measurement& m) { return m.family != "thinking"; });
        expect(!sp::facts_load_one(only, only.thinking, false) &&
                   sp::facts_load_one(only, only.thinking, true),
               "thinking off: the thinking section is no group of the server's");
        // The worst group vetoes a depth: with depth 1's price at 0.6 the answers lose under 1
        // (1.538 x 0.6) and under 3 (1.25 x 0.8 = 1), so plain from two streams although the
        // thinking section gains under 3 (2.5 x 0.8).
        sp::Profile veto          = p;
        veto.joint_scale["mtp:1"] = {{2, 0.6}};
        const auto vetoed         = sp::facts_load_one(veto, veto.thinking, true);
        expect(vetoed && sp::load_label(*vetoed) == "2:0",
               "a depth any group loses at is not run: plain (" +
                   (vetoed ? sp::load_label(*vetoed) : "none") + ")");
    }
    // The table bounds the choices the Engine runs: the served ones where the profile has them,
    // not the fit fallback (#713: it runs under a table of its own). The profile chose mtp:3 (x2,
    // 2 x 0.6 = 1.2 at two streams) but the Engine runs mtp:2 (x1.5, 1.5 x 0.6 = 0.9: a loss);
    // depth 1 gains for it (1.2012 x 0.95 over the mix), so the bound is 1, not the unrunnable
    // choice's 3. A fit fallback mtp:1 at x1.05 (1.05 x 0.95 < 1) loses at every bound; it no
    // longer keeps the default from depth 3 (it made the table plain from two streams).
    {
        sp::Profile p;
        p.overall.config      = sp::SpecConfig::parse("mtp:3");
        p.overall.tok_s       = 2.0;
        p.overall.plain_tok_s = 1.0;
        p.thinking = p.non_thinking = p.overall;
        sp::Choice runs             = p.overall;
        runs.config.k               = 2;
        runs.tok_s                  = 1.5;
        p.served                    = sp::ServedChoices{runs, runs, runs};
        sp::SpecConfig one          = p.overall.config;
        one.k                       = 1;
        for (const char* family : {"math", "code", "prose", "thinking"}) {
            const bool thinking = std::string(family) == "thinking";
            p.measurements.push_back({.family = family, .tokens = 100, .seconds = 1.0});
            p.measurements.push_back(
                {.config = one, .family = family, .tokens = 100, .seconds = thinking ? 0.5 : 0.85});
        }
        p.joint_scale[one.label()]              = {{2, 0.95}};
        p.joint_scale[runs.config.label()]      = {{2, 0.6}};
        p.joint_scale[p.overall.config.label()] = {{2, 0.6}};
        expect(sp::load_label(sp::facts_load(p)) == "2:1,3:0",
               "the served choice bounds the table: 1, not the unrunnable 3 (" +
                   sp::load_label(sp::facts_load(p)) + ")");
        p.served.reset();
        expect(sp::load_label(sp::facts_load(p)) == "2:3,3:0",
               "without served choices the profile's own: 3 (" + sp::load_label(sp::facts_load(p)) +
                   ")");
        sp::Choice fallback = p.overall;
        fallback.config     = one;
        fallback.tok_s      = 1.05;
        p.fit_fallback      = fallback;
        expect(sp::load_label(sp::facts_load(p)) == "2:3,3:0",
               "a fit fallback that loses at every bound leaves the default's table: 3 (" +
                   sp::load_label(sp::facts_load(p)) + ")");
    }
    // Each choice counts once, over its own sections, and a fit fallback equal to the overall
    // choice does not weigh it twice in the leximin order (it does not enter the table). The
    // overall mtp:2 gains A1 at depth 1 and 1.3 at 2; the thinking mtp:2 gains 1.9 at 1 and A1 at
    // 2 (a tie on the least gain, exact: x 0.5). Once each, depth 1 wins on the next gain (1.9
    // against 1.3); with the overall counted twice, depth 2 would (1.3 against A1).
    {
        sp::Profile p;
        p.overall.config      = sp::SpecConfig::parse("mtp:2");
        p.overall.tok_s       = 2.6;
        p.overall.plain_tok_s = 1.0;
        sp::SpecConfig one    = p.overall.config;
        one.k                 = 1;
        for (const char* family : {"math", "code", "prose", "thinking"}) {
            const bool thinking = std::string(family) == "thinking";
            p.measurements.push_back({.family = family, .tokens = 100, .seconds = 1.0});
            p.measurements.push_back(
                {.config = one, .family = family, .tokens = 100, .seconds = thinking ? 0.5 : 0.8});
        }
        p.joint_scale[one.label()]              = {{2, 0.95}};
        p.joint_scale[p.overall.config.label()] = {{2, 0.5}};
        const double a1                         = *sp::measured_gain(p, one, std::nullopt) * 0.95;
        p.thinking                              = p.overall;
        p.thinking.tok_s                        = a1 / 0.5;
        expect(sp::load_label(sp::facts_load(p)) == "2:1,3:0",
               "overall and thinking once each: depth 1 (" + sp::load_label(sp::facts_load(p)) +
                   ")");
        p.fit_fallback = p.overall;
        expect(sp::load_label(sp::facts_load(p)) == "2:1,3:0",
               "a fit fallback equal to the overall choice counts once: depth 1 (" +
                   sp::load_label(sp::facts_load(p)) + ")");
    }
    // A table writes a bound wherever the depth changes, up to the first plain count (a row
    // turned plain does not resume: nothing after a 0 is written).
    expect(sp::load_label(sp::banded_load({3, 3, 2, 0})) == "2:3,4:2,5:0", "falls are recorded");
    expect(sp::load_label(sp::banded_load({2, 2, 3, 2})) == "2:2,4:3,5:2", "a rise is recorded");
    expect(sp::load_label(sp::banded_load({2, 0, 3})) == "2:2,3:0", "nothing after a 0");
    expect(sp::load_label(sp::banded_load({})) == "none", "no count: no table");
    // A verify that fills its tiles at a higher count (#1412, DECISIONS 117): mtp:3 (x2 at one
    // request) and its depth 2 (x1/0.55 = 1.818 on every section), R_1 / R_C at 2, 3, 4 streams
    // 0.9, 0.8, 0.6 for depth 2 and 0.8, 0.75, 0.65 for depth 3. Depth 2 serves two streams
    // (1.636 against 1.6), depth 3 three and four (1.5 against 1.455, 1.3 against 1.091); five
    // are not priced. The greedy order held depth 2 from two streams on (2:2,5:0).
    {
        sp::Profile p;
        p.overall.config      = sp::SpecConfig::parse("mtp:3");
        p.overall.tok_s       = 2.0;
        p.overall.plain_tok_s = 1.0;
        sp::SpecConfig two    = p.overall.config;
        two.k                 = 2;
        for (const char* family : {"math", "code", "prose", "thinking"}) {
            p.measurements.push_back({.family = family, .tokens = 100, .seconds = 1.0});
            p.measurements.push_back(
                {.config = two, .family = family, .tokens = 100, .seconds = 0.55});
        }
        p.joint_scale[two.label()]              = {{2, 0.9}, {3, 0.8}, {4, 0.6}};
        p.joint_scale[p.overall.config.label()] = {{2, 0.8}, {3, 0.75}, {4, 0.65}};
        expect(sp::load_label(sp::facts_load(p)) == "2:2,3:3,5:0",
               "a deeper depth serves a higher count again (" + sp::load_label(sp::facts_load(p)) +
                   ")");
    }
    // The card that measured a pair prices its own record (its tune keyed by class id or chip) by
    // the facts (DECISIONS 118): its tokens a round, its rounds the facts', past kPortableDepth its
    // own measured ones; without the card's rates (a GpuKey of none) its measurement stands.
    {
        const auto rtx4070ti = card("ad104:60sm", "ad104", "sm89", 89, 60, 2610, 504);
        auto chip_keyed      = pair_of(kQ9, "ad104:60sm");
        chip_keyed.tune.key.gpu = "ad104";
        for (const auto* p : {&pair_of(kQ9, "ad104:60sm"), static_cast<const sp::MeasuredPair*>(&chip_keyed)}) {
            std::string note;
            const auto own  = sp::profile_for_target({p}, "sm89", {}, &rtx4070ti, &note);
            const bool deep = std::any_of(
                own.measurements.begin(), own.measurements.end(),
                [](const sp::Measurement& m) { return m.config.k > sp::kPortableDepth; });
            expect(note.find("rounds priced from the weights' bytes") != std::string::npos &&
                       note.find("past 7 drafts its own measurement") != std::string::npos && deep,
                   "the measuring card's own record (" + p->tune.key.gpu +
                       "): the facts, its deep depths measured: " + note);
        }
        // Another board of the lab card's class (RTX 4500 Ada: 432 GB/s against the 4070 Ti's 504):
        // not the lab card, priced by the facts.
        const auto rtx4500 = card("ad104:60sm", "ad104", "sm89", 89, 60, 2580, 432);
        std::string other_note;
        (void)sp::profile_for_target({&pair_of(kQ9, "ad104:60sm")}, "sm89", {}, &rtx4500,
                                     &other_note);
        expect(!other_note.empty(), "another board of the lab card's class: priced by the facts");
        auto arch_keyed          = chip_keyed;
        arch_keyed.tune.key.gpu  = "sm89";
        std::string note;
        (void)sp::profile_for_target({&arch_keyed}, "sm89", {}, &rtx4070ti, &note);
        expect(!note.empty(), "an architecture key is no card's own: priced by the facts");
        // Ampere has eta since #794 (two lab cards): another board of the lab card's class is
        // priced by the facts, as on Ada.
        const auto rtx3060_8gb = card("ga106:28sm", "ga106", "sm86", 86, 28, 1777, 240);
        std::string ampere_note;
        (void)sp::profile_for_target({&pair_of(kQ9, "ga106:28sm")}, "sm86", {}, &rtx3060_8gb,
                                     &ampere_note);
        expect(!ampere_note.empty(),
               "Ampere: another board of the lab card's class, priced by the facts");
        // Volta (Turing until #1331): no eta and no lab pair of this target on Volta. The median R
        // of every lab card that measured it, said as a transfer; never the registry's first pair
        // (the RTX 4070 Ti's own R, DECISIONS 57).
        const auto gv100 = card("gv100:80sm", "gv100", "sm70", 70, 80, 1627, 870);
        std::vector<const sp::MeasuredPair*> q9;
        std::map<std::string, std::vector<double>> each;
        for (const auto& p : sp::Registry::builtin().pairs()) {
            // The other generations' pairs (the Quadro GV100's own left out).
            if (std::string_view(p.target_repo) != kQ9 || p.generation == "sm70") { continue; }
            q9.push_back(&p);
            for (const auto& [label, r] : sp::profile_round_costs(p.tune)) { each[label].push_back(r); }
        }
        std::string volta_note;
        const auto volta            = sp::profile_for_target(q9, "sm70", {}, &gv100, &volta_note);
        const auto cost             = sp::profile_round_costs(volta);
        const sp::MeasuredPair* ada = nullptr;
        for (const auto* p : q9) {
            if (p->tune.key.gpu == "ad104:60sm") { ada = p; }
        }
        const auto ada_r = sp::profile_round_costs(ada->tune);
        bool median = q9.size() >= 2 && cost.contains("mtp:2+head") &&
                      cost.contains("mtp:3+head");
        for (const auto& [label, r] : cost) {
            auto v = each.at(label);
            std::sort(v.begin(), v.end());
            const double m = v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
            median = median && near(r, m, 1e-9);
        }
        expect(median && !near(cost.at("mtp:2+head"), ada_r.at("mtp:2+head"), 0.01),
               "Volta takes the lab cards' median R, not the RTX 4070 Ti's");
        expect(volta_note == "transferred: median of " + std::to_string(q9.size()) +
                                 " lab cards of other generations (no facts for volta)",
               "the transfer is said: " + volta_note);
        auto reversed = q9;
        std::reverse(reversed.begin(), reversed.end());
        expect(sp::to_json(sp::profile_for_target(reversed, "sm70", {}, &gv100)).dump() ==
                   sp::to_json(volta).dump(),
               "the registry's order never moves Volta's profile");
        // Turing has eta since #1331 (two lab cards): another board of the RTX 2070 SUPER's class
        // (a Tesla T4: tu104 at 40 SMs, its own clock and memory) is priced by the facts.
        const auto tesla_t4 = card("tu104:40sm", "tu104", "sm75", 75, 40, 1590, 320);
        std::string turing_note;
        (void)sp::profile_for_target({&pair_of(kQ9, "tu104:40sm")}, "sm75", {}, &tesla_t4,
                                     &turing_note);
        expect(turing_note.find("turing, eta 0.162") != std::string::npos &&
                   turing_note.find("from one lab card") == std::string::npos,
               "Turing: another board of the lab card's class, priced by the facts: " +
                   turing_note);
    }
    // Two lab cards of the generation that agree: their deep depths and load table are theirs; a
    // card that measured nothing is priced by the facts, no deeper than kPortableDepth (Codex P2
    // on #161); a lab board keeps the measurement.
    {
        const auto& ada   = pair_of(kQ9, "ad102:128sm"); // its thinking pick drafts 11 deep
        auto twin         = ada; // the same measurement on a second Ada card: they agree
        twin.tune.key.gpu = "ad104:60sm";
        twin.lab_board    = 0x2782;
        const std::vector<const sp::MeasuredPair*> both = {&ada, &twin};
        const auto agreed    = sp::profile_for_target(both, "sm89");
        const auto rtx4060ti = card("ad106:34sm", "ad106", "sm89", 89, 34, 2535, 288);
        std::string note;
        const auto priced  = sp::profile_for_target(both, "sm89", {}, &rtx4060ti, &note);
        const auto shallow = [](const sp::Profile& p) {
            return p.overall.config.k <= sp::kPortableDepth &&
                   p.thinking.config.k <= sp::kPortableDepth &&
                   p.non_thinking.config.k <= sp::kPortableDepth;
        };
        expect(!shallow(agreed), "the agreeing lab cards choose a deep depth: " +
                                     agreed.thinking.config.label());
        expect(!note.empty() && shallow(priced),
               "an unmeasured Ada card: facts, no deeper than kPortableDepth: " +
                   priced.thinking.config.label());
        // What the plan reports as "round_cost" (spec::profile_round_costs of the resolved
        // profile) is, for a profile priced by the facts, the facts' R(k) itself: the user kit
        // holds a measured R(k) to it (tools/kit/validate.py).
        {
            std::string one_note;
            const auto one   = sp::profile_for_target({&ada}, "sm89", {}, &rtx4060ti, &one_note);
            const auto facts = sp::round_cost_estimate(ada, rtx4060ti);
            const auto costs = sp::profile_round_costs(one);
            bool same = !one_note.empty() && facts.known && costs.size() == facts.cost.size();
            for (const auto& [label, cost] : costs) {
                const auto it = facts.cost.find(label);
                same = same && it != facts.cost.end() && near(cost, it->second, 1e-9);
            }
            expect(same, "the priced profile's round costs are the facts' estimate");
        }
        // A lab board itself: its own record by the facts (DECISIONS 118), every measured depth
        // kept (past kPortableDepth at its measured rounds), the median no more.
        const auto rtx4070ti = card("ad104:60sm", "ad104", "sm89", 89, 60, 2610, 504);
        std::string own_note;
        const auto own = sp::profile_for_target(both, "sm89", {}, &rtx4070ti, &own_note);
        expect(own_note.find("rounds priced from the weights' bytes") != std::string::npos &&
                   own_note.find("past 7 drafts its own measurement") != std::string::npos &&
                   own.load_basis == "facts",
               "a lab board prices its own record by the facts: " + own_note);
    }
    // One card's two tunes (spec-tune measures one drafter at a time), each with its own mode's
    // facts: pooled, both drafters are priced, whatever the records' order.
    {
        const auto& whole = pair_of(kQ9, "ad104:60sm");
        auto only = [&](sp::Mode mode, const char* name) {
            auto p = whole;
            std::erase_if(p.tune.measurements, [&](const sp::Measurement& m) {
                return m.config.enabled() && m.config.mode != mode;
            });
            std::erase_if(p.round_facts->drafters, [&](const auto& d) { return d.first != name; });
            return p;
        };
        const auto mtp    = only(sp::Mode::Mtp, "mtp");
        const auto dflash = only(sp::Mode::DFlash, "dflash");
        const auto rtx4060ti = card("ad106:34sm", "ad106", "sm89", 89, 34, 2535, 288);
        const std::vector<std::string> kinds = {"mtp", "dflash"};
        const auto choose = [&](std::vector<sp::MeasuredPair> records) {
            return sp::pair_choice(records, whole.target, "qwen3_5", kinds, 4.0, "sm89", {},
                                   whole.drafters, {}, &rtx4060ti);
        };
        const auto ab = choose({mtp, dflash});
        const auto ba = choose({dflash, mtp});
        const auto modes = [](const sp::Profile& p) {
            std::set<sp::Mode> out;
            for (const auto& m : p.measurements) {
                if (m.config.enabled()) { out.insert(m.config.mode); }
            }
            return out;
        };
        expect(ab && ba && modes(ab->profile) == std::set<sp::Mode>{sp::Mode::Mtp, sp::Mode::DFlash} &&
                   modes(ba->profile) == modes(ab->profile),
               "two tunes of one card, each with its mode's facts: both drafters priced");
        expect(ab && ba && ab->profile.overall.config == ba->profile.overall.config &&
                   ab->profile.thinking.config == ba->profile.thinking.config &&
                   std::abs(ab->profile.overall.speedup() - ba->profile.overall.speedup()) < 1e-9,
               "the pooled choice does not depend on the records' order");
        // Every order of the records gives the same plan. One card (the RTX 4070 Ti) has four tunes
        // that an order could tell apart: two MTP tunes whose mode's round facts differ, plain
        // decode measured at other speeds in each (sums of three or more terms), two DFlash tunes
        // (pair_group keeps one of them), one naming no lab board; two other cards.
        const auto tuned = [](sp::MeasuredPair p, double plain, double spec, std::uint32_t board) {
            for (auto& m : p.tune.measurements) { m.seconds *= m.config.enabled() ? spec : plain; }
            p.lab_board = board;
            return p;
        };
        auto mtp_b = tuned(mtp, 1.1, 1.05, 0x2782);
        mtp_b.round_facts->drafters.at("mtp").rows += 1;
        const std::vector<sp::MeasuredPair> records = {
            tuned(mtp, 1.0, 1.0, 0x2782), mtp_b, tuned(dflash, 1.2, 1.0, 0),
            tuned(dflash, 1.3, 1.03, 0x2782), pair_of(kQ9, "ad102:128sm"), pair_of(kQ9, "ga106:28sm")};
        const auto rtx4070ti = card("ad104:60sm", "ad104", "sm89", 89, 60, 2610, 504);
        const auto rtx2080ti = card("tu102:68sm", "tu102", "sm75", 75, 68, 1545, 616);
        const std::string repo(std::string_view(kQ9).substr(0, std::string_view(kQ9).find(' ')));
        const auto plan_of = [&](const std::vector<sp::MeasuredPair>& in) {
            std::string out;
            const auto add = [&](const std::optional<sp::PairChoice>& c) {
                out += c ? c->basis + "|" + c->source + "|" + sp::to_json(c->profile).dump() + "\n"
                         : std::string("none\n");
            };
            for (const auto* gpu : {&rtx4060ti, &rtx4070ti, &rtx2080ti}) {
                add(sp::pair_choice(in, whole.target, "qwen3_5", kinds, 4.0,
                                    gpu == &rtx2080ti ? "sm75" : "sm89", {}, whole.drafters, {}, gpu));
            }
            add(sp::pair_choice(in, "another-quantization", "qwen3_5", kinds, 4.0, "sm89", {},
                                whole.drafters, repo, &rtx4060ti));
            const auto group = sp::pair_group(in, "qwen3_5", "dflash", 4.0);
            for (const auto* p : group) { out += sp::pair_json(*p).dump() + ","; }
            const auto grouped = sp::profile_for_group(group, "dflash", nullptr);
            out += "|" + (grouped ? sp::to_json(*grouped).dump() : std::string("none")) + "\n";
            return out;
        };
        const auto reference = plan_of(records);
        std::vector<std::size_t> idx = {0, 1, 2, 3, 4, 5};
        bool same = !reference.empty();
        int orders = 0;
        do {
            std::vector<sp::MeasuredPair> shuffled;
            for (const auto i : idx) { shuffled.push_back(records[i]); }
            same = same && plan_of(shuffled) == reference;
            ++orders;
        } while (same && std::next_permutation(idx.begin(), idx.end()));
        expect(same && orders == 720, "all 720 orders of the records give the same plans");
        // Two boards of one class (an RTX 4500 Ada's tune beside the 4070 Ti's, both ad104:60sm)
        // are two cards, each finding its own record, priced by the facts on its own rates
        // (DECISIONS 118: no median of the two).
        const std::vector<sp::MeasuredPair> boards = {tuned(mtp, 1.0, 1.0, 0x2782),
                                                      tuned(mtp, 1.0, 1.3, 0x27B1)};
        const auto rtx4500 = card("ad104:60sm", "ad104", "sm89", 89, 60, 2580, 432);
        const auto two     = sp::pair_choice(boards, whole.target, "qwen3_5", kinds, 4.0, "sm89", {},
                                             whole.drafters, {}, &rtx4070ti);
        const auto other   = sp::pair_choice(boards, whole.target, "qwen3_5", kinds, 4.0, "sm89", {},
                                             whole.drafters, {}, &rtx4500);
        const auto r = [](const std::optional<sp::PairChoice>& c) {
            return c ? sp::profile_round_costs(c->profile) : std::map<std::string, double>{};
        };
        const auto facts_of = [](const sp::MeasuredPair& p, const sp::GpuKey& g) {
            return sp::round_cost_estimate(p, g, nullptr, true).cost.at("mtp:3+head");
        };
        expect(two && other && two->source.find("(2 lab card(s))") != std::string::npos &&
                   !r(two).empty() && !r(other).empty() &&
                   near(r(two).at("mtp:3+head"), facts_of(boards[0], rtx4070ti), 1e-9) &&
                   near(r(other).at("mtp:3+head"), facts_of(boards[1], rtx4500), 1e-9),
               "two boards of one class are two cards, each priced by the facts on its own: " +
                   (two ? two->source : std::string()));
        // So in a group: the two boards are two cards (enough for a group's choice); a record naming
        // no board is its class's card's.
        const std::vector<sp::MeasuredPair> group_boards = {tuned(dflash, 1.0, 1.0, 0x2782),
                                                            tuned(dflash, 1.0, 1.1, 0x27B1),
                                                            tuned(dflash, 1.0, 1.2, 0)};
        expect(sp::pair_group(group_boards, "qwen3_5", "dflash", 4.0).size() == 2,
               "two boards of one class are a group of two cards; an unnamed board's record is one of them");
        // Two targets on one card, one record naming its board and one naming none: one card, no
        // group (a group's choice rests on two cards).
        auto unnamed_other   = tuned(dflash, 1.0, 1.0, 0);
        unnamed_other.target = "other-weights";
        expect(sp::pair_group({tuned(dflash, 1.0, 1.0, 0x2782), unnamed_other}, "qwen3_5", "dflash", 4.0)
                   .empty(),
               "a record naming no board is its class's card in a group's count");
        const auto one = sp::pair_choice({tuned(mtp, 1.0, 1.0, 0), tuned(dflash, 1.0, 1.0, 0x2782)},
                                         whole.target, "qwen3_5", kinds, 4.0, "sm89", {}, whole.drafters,
                                         {}, &rtx4070ti);
        expect(one && one->source.find("(1 lab card(s))") != std::string::npos && one->basis == "measured",
               "a tune naming no board joins its class's card: " + (one ? one->source : std::string()));
    }
    // Pair removal: the plan's speedup on a card with its own pair left out (the facts price the
    // other cards' measurements for it), against that pair's measurement (the same target, its
    // drafters as a start carries them). A consistency check, not a hold-out of eta.
    {
        const auto& registry = sp::Registry::builtin();
        struct Removed {
            const char* gpu;
            sp::GpuKey key;
        };

        const Removed removed[] = {
            {"ad102:128sm", card("ad102:128sm", "ad102", "sm89", 89, 128, 2520, 1008)},
            {"ga106:28sm", card("ga106:28sm", "ga106", "sm86", 86, 28, 1777, 360)},
            {"ga102:82sm", card("ga102:82sm", "ga102", "sm86", 86, 82, 1695, 936)},
            {"gb202:170sm", card("gb202:170sm", "gb202", "sm120", 120, 170, 2407, 1792)},
            {"gb203:70sm", card("gb203:70sm", "gb203", "sm120", 120, 70, 2452, 896)},
            {"tu102:68sm", card("tu102:68sm", "tu102", "sm75", 75, 68, 1545, 616)},
            {"tu104:40sm", card("tu104:40sm", "tu104", "sm75", 75, 40, 1770, 448)},
        };
        const auto& own_pair = pair_of(kQ9, "ad104:60sm");
        const std::vector<std::string> kinds = {"mtp", "dflash"};
        for (const auto& h : removed) {
            std::vector<sp::MeasuredPair> without;
            for (const auto& p : registry.pairs()) {
                if (p.tune.key.gpu != h.gpu) { without.push_back(p); }
            }
            const std::string generation = h.key.chain[2];
            // The card's own measurement: its pairs alone (with every card's, two agreeing lab
            // cards of the generation would answer with the first card's profile).
            std::vector<sp::MeasuredPair> own_only;
            for (const auto& p : registry.pairs()) {
                if (p.tune.key.gpu == h.gpu) { own_only.push_back(p); }
            }
            // Its measured rounds (no card asked: a lab card's own record is priced by the facts
            // since DECISIONS 118).
            const auto measured  = sp::pair_choice(own_only, own_pair.target, "qwen3_5", kinds, 4.0,
                                                   generation, {}, own_pair.drafters, {}, nullptr);
            const auto predicted = sp::pair_choice(without, own_pair.target, "qwen3_5", kinds, 4.0,
                                                   generation, {}, own_pair.drafters, {}, &h.key);
            if (!measured || !predicted) {
                expect(false, std::string("no choice for ") + h.gpu);
                continue;
            }
            const double m = measured->profile.overall.speedup();
            const double p = predicted->profile.overall.speedup();
            std::printf("pair removed %-12s measured %s x%.3f  predicted %s x%.3f  (%+.1f %%)\n  %s\n",
                        h.gpu, measured->profile.overall.config.label().c_str(), m,
                        predicted->profile.overall.config.label().c_str(), p, 100 * (p / m - 1),
                        predicted->source.c_str());
            // Ada, Blackwell, Ampere (#794) and Turing (#1331) have eta (two lab cards or more);
            // Volta (one) keeps the previous transfer.
            const bool facts = h.key.compute_capability == 89 || h.key.compute_capability == 120 ||
                               h.key.compute_capability == 86 || h.key.compute_capability == 75;
            expect((predicted->source.find("rounds priced from the weights' bytes") !=
                    std::string::npos) == facts,
                   std::string("the card's rounds are priced by the facts only with eta: ") + h.gpu);
            // The RTX 5070 Ti's 9B rounds verifying 6-8 rows are cheaper than their facts
            // (-7..-12 %, DECISIONS 56): its plan's speedup stays low by up to 15 %, the pick right.
            const double within = h.key.compute_capability == 120 && h.key.sms == 70 ? 0.15 : 0.10;
            // Where two configurations are within a few percent on the mix (dflash:7+head and
            // mtp:4+head on the fresh tunes) the prediction may take either: what it costs is the
            // measured speedup its pick gives up against the card's own best.
            const double kept = mix_gain(measured->profile, predicted->profile.overall.config);
            std::printf("  its pick measured x%.3f (%+.1f %% of the best)\n", kept,
                        100 * (kept / m - 1));
            // A card whose own tune is a stale engine's (sp::stale_rounds, DECISIONS 118: the 9B
            // pairs of 30.10 and 18.11, a verify of up to 4 rows ~100 kernels a round dearer than
            // now) measured rounds the price no longer holds: the stands' sweeps are its exam
            // (test_spec_joint_exam.cpp), not this measurement.
            const bool stale = std::any_of(own_only.begin(), own_only.end(), [&](const auto& q) {
                return q.target == own_pair.target && sp::stale_rounds(q.tune);
            });
            if (facts && !stale) {
                expect(near(p, m, within) && kept >= 0.95 * m,
                       std::string("speedup without its pair within the bound, its pick within 5 % "
                                   "of the measured best: ") +
                           h.gpu);
            }
        }
    }
    // What the shipped registry's plans can price today (#303): the plan weighs the joint verify's
    // price only at a count of streams the load table lets speculate. No measured pair of the
    // registry carries a load table, and a profile without one speculates from no count above one
    // request (plain from two streams), at home or not, so no plan of a registry target carries a
    // joint price. The day a pair gets a load table this fails: the change is then seen and this
    // is updated with the plans it now prices.
    {
        const auto& registry = sp::Registry::builtin();
        std::size_t scanned  = 0;
        std::set<std::string> targets;
        for (const auto& p : registry.pairs()) {
            expect(p.tune.load.empty(), "a registry pair carries no load table: " + p.target_repo);
            targets.insert(p.target);
        }
        for (const std::string& target : targets) {
            const auto group = registry.measured(target);
            std::set<std::string> generations;
            for (const auto* p : group) { generations.insert(p->generation); }
            for (const std::string& generation : generations) {
                const auto profile = sp::profile_for_target(group, generation);
                ++scanned;
                const bool plain_from_two = profile.load.size() == 1 &&
                                            profile.load.front().lanes <= 2 &&
                                            profile.load.front().depth == 0;
                expect(plain_from_two || profile.disabled.has_value() ||
                           !(profile.overall.config.enabled() ||
                             profile.thinking.config.enabled() ||
                             profile.non_thinking.config.enabled()),
                       "a registry target's profile speculates for one request only: " + target +
                           " on " + generation);
            }
        }
        expect(scanned > 0, "the registry scan covered its targets");
    }
    // What #795 moves (printed, not held): every registry target priced for every card of the
    // facts table whose rates the round cost knows, its facts load table now against the table of
    // the joint prices within kPricedVerifyRows rows only (master's: those are equal to the bit,
    // and master priced no others). Only the tables that move are printed, then the counts.
    {
        const auto& registry = sp::Registry::builtin();
        std::set<std::string> targets;
        for (const auto& p : registry.pairs()) { targets.insert(p.target); }
        int priced = 0, moved = 0;
        for (const auto& row : ninferno::gpu_facts_table()) {
            if (!row.target || !sp::card_rates_of_board(row.pci_device_id).known()) { continue; }
            const std::string id         = row.chip + ":" + std::to_string(row.sms) + "sm";
            const int cc                 = row.major * 10 + row.minor;
            const std::string generation = "sm" + std::to_string(cc);
            const sp::GpuKey gpu = card(id.c_str(), row.chip.c_str(), generation.c_str(), cc,
                                        row.sms, row.boost_mhz, row.bus_bits / 8.0 * row.gbps);
            for (const std::string& target : targets) {
                const auto group = registry.measured(target);
                if (group.empty()) { continue; }
                const sp::Profile p = sp::profile_for_target(group, generation, {}, &gpu);
                if (p.load_basis != "facts") { continue; }
                ++priced;
                sp::Profile before = p;
                for (auto& [label, by_streams] : before.joint_scale) {
                    const auto at = sp::SpecConfig::parse(label);
                    std::erase_if(by_streams, [&](const auto& entry) {
                        return entry.first * (at.k + 1) > sp::kPricedVerifyRows;
                    });
                }
                const std::string now = sp::load_label(sp::facts_load(p));
                const std::string was = sp::load_label(sp::facts_load(before));
                if (now != was) {
                    ++moved;
                    std::printf("load table moved: %s on %s (%s): %s -> %s\n",
                                group.front()->target_repo.c_str(), row.name.c_str(), id.c_str(),
                                was.c_str(), now.c_str());
                }
            }
        }
        std::printf("load tables: %d facts-priced (target, card), %d moved\n", priced, moved);
    }
    // #618 step 6: the drafter is priced on the board (B2), on the registry's path
    // (profile_for_target, DECISIONS 87). For every target board of the facts table, its key as a
    // plan builds it (its class, chip and arch; its SMs, the clock it is priced at, a laptop's
    // bottom of the boost range; its memory rate, memory, L2 and mma_slow):
    //  - boards that share the chip, SMs and rates get the same drafter, depth and load table
    //    whatever their memory, L2 or name (the profile reads the rates alone);
    //  - a board whose rates match none of the target's lab boards, in a generation whose rates
    //    the round cost knows (kSmallTEta), is priced by its own facts (load_basis "facts").
    // A lab board itself, and the generations without those rates, take the lab cards'
    // measurement (their own, the generation's median or a transfer): DECISIONS 87.
    {
        const auto& registry = sp::Registry::builtin();
        std::set<std::string> targets;
        for (const auto& p : registry.pairs()) { targets.insert(p.target); }
        const auto key_of = [](const ninferno::GpuFactsRow& row) {
            const std::string id   = row.chip + ":" + std::to_string(row.sms) + "sm";
            const int cc           = row.major * 10 + row.minor;
            const std::string arch = "sm" + std::to_string(cc);
            const int clock        = row.boost_min_mhz > 0 ? row.boost_min_mhz : row.boost_mhz;
            sp::GpuKey g   = card(id.c_str(), row.chip.c_str(), arch.c_str(), cc, row.sms, clock,
                                  row.bus_bits / 8.0 * row.gbps);
            g.memory_bytes = static_cast<std::uint64_t>(row.vram_gib * double(1ull << 30));
            g.l2_bytes     = row.l2_mib * double(1 << 20);
            g.mma_slow     = row.mma_slow;
            return g;
        };
        const auto same = [](double a, double b) { return std::abs(a - b) <= 1e-9 * std::abs(b); };
        std::map<std::string, std::pair<std::string, std::string>> by_rates; // -> board, choices
        int boards = 0, compared = 0, by_facts = 0;
        for (const auto& row : ninferno::gpu_facts_table()) {
            if (!row.target) { continue; }
            const sp::GpuKey gpu         = key_of(row);
            const std::string generation = gpu.chain[2];
            const sp::CardRates here     = sp::card_rates(gpu);
            std::string choices;
            for (const std::string& target : targets) {
                const auto group = registry.measured(target);
                if (group.empty()) { continue; }
                const sp::Profile p = sp::profile_for_target(group, generation, {}, &gpu);
                choices += target + "=" + p.overall.config.label() + "/" +
                           p.thinking.config.label() + "/" + p.non_thinking.config.label() + "/" +
                           sp::load_label(p.load) + ";";
                bool lab_rates = false;
                for (const auto* pair : group) {
                    const sp::CardRates at = sp::card_rates_of_board(pair->lab_board);
                    lab_rates = lab_rates || (same(at.dram_bytes_per_s, here.dram_bytes_per_s) &&
                                              same(at.int8_ops_per_s, here.int8_ops_per_s));
                }
                if (here.known() && !lab_rates && !p.disabled) {
                    ++by_facts;
                    expect(p.load_basis == "facts", row.name + ", " + target +
                                                        ": no lab board of its rates, priced by "
                                                        "its own facts (" +
                                                        p.load_basis + ")");
                }
            }
            ++boards;
            const std::string rates = gpu.chain[0] + "@" + std::to_string(gpu.sm_clock_khz) + "/" +
                                      std::to_string(gpu.dram_gbps) + (gpu.mma_slow ? "/slow" : "");
            const auto [at, fresh] = by_rates.emplace(rates, std::pair{row.name, choices});
            if (!fresh) {
                ++compared;
                expect(at->second.second == choices,
                       "same chip and rates, same drafter: " + row.name + " and " +
                           at->second.first + " (" + rates + ")");
            }
        }
        expect(boards > 0 && by_facts > 0, "the scan met boards priced by their own facts");
        std::printf("drafter by board: %d boards, %d compared with a board of the same chip and "
                    "rates, %d (target, board) priced by the board's facts\n",
                    boards, compared, by_facts);
    }
    // The expert offload's miss price (#1570). A Qwen4-35B-A3B-like target on an RTX 5090-like
    // card: 1.6 GB dense, 21.15 GB of 256 routed experts (8 a token), an MTP layer of 256; a plain
    // step of 900 kernels. Depths 1-3 measured as a near-full cache runs them (d3 best).
    {
        using namespace ninferno::spec;
        expect(std::abs(offload_miss_share(0.416) - 0.377 * std::pow(0.584, 2.883)) < 1e-12 &&
                   offload_miss_share(1.0) == 0 &&
                   std::abs(offload_miss_share(-1) - 0.377) < 1e-12 &&
                   offload_miss_share(0.0, 1.0 / 32, 64, 4) == 1.0,
               "offload miss share: 0.377 (1 - c)^2.883 over a clamped fraction, at most 1");
        expect(std::abs(offload_miss_share(0.416, 1.0 / 32, 4) / offload_miss_share(0.416) -
                        std::pow(4.0, 0.336)) < 1e-12 &&
                   std::abs(offload_miss_share(0.416, 1.0 / 32, 1, 4) / offload_miss_share(0.416) -
                            std::pow(4.0, 0.148)) < 1e-12 &&
                   std::abs(offload_miss_share(0.416, 1.0 / 16) / offload_miss_share(0.416) -
                            std::pow(2.0, 0.477)) < 1e-12,
               "more requests, more rows, or a model routing to more experts: more misses");
        expect(std::abs(offload_miss_share(0.416, 1.0 / 32, 1, 2, true) /
                            offload_miss_share(0.416, 1.0 / 32, 1, 2) -
                        1.177) < 1e-12,
               "a drafter reading routed experts of its own: 1.177x the trunk's share");
        const PassFacts routed{0, 0, 1e9, 1e9, 256, 8, {}};
        const double v = 0.719 * std::pow(8.0 / 256, 0.577);
        expect(std::abs(offload_call_spread(routed, 1, 1) - 1) < 1e-12 &&
                   std::abs(offload_call_spread(routed, 2, 1) - (1 - std::pow(1 - v, 1.649)) / v) <
                       1e-12 &&
                   std::abs(offload_call_spread(routed, 1, 4) - (1 - std::pow(1 - v, 4.0)) / v) <
                       1e-12,
               "a call's spread: g(C (1 + 0.649 (rows - 1))) over a skewed pool");
        RoundFacts facts;
        facts.target = PassFacts{1.6e9, 2.8e9, 21.15e9, 32.2e9, 256, 8, {}};
        DraftFacts mtp;
        mtp.pass              = PassFacts{0.4e9, 0.2e9, 0.53e9, 0.8e9, 256, 8, {}};
        mtp.rows              = 1;
        mtp.per_draft         = true;
        facts.drafters["mtp"] = mtp;
        CardRates card;
        card.dram_bytes_per_s = 1.79e12;
        card.int8_ops_per_s   = 1.6e15;
        card.eta              = 0.157;
        card.eta_dram         = 0.85;
        card.launch_seconds   = 2.4e-6;
        OffloadPrice price{0.416, 25e9};
        const auto seconds = [&](int k) {
            SpecConfig c;
            if (k > 0) { c = SpecConfig::parse("mtp:" + std::to_string(k)); }
            return offload_round_seconds(facts, c, price);
        };
        expect(seconds(0) > 0 && seconds(1) > seconds(0) && seconds(2) > seconds(1) &&
                   seconds(3) > seconds(2),
               "a round's misses grow with the depth");
        expect(offload_round_seconds(facts, SpecConfig::parse("mtp:3"), OffloadPrice{1.0, 25e9}) ==
                   0,
               "a cache holding every expert adds nothing");
        const auto profile_of = [] {
            Profile p;
            const auto add = [&](const std::string& label, double e, double r) {
                for (const char* family : {"math", "code", "prose", "thinking"}) {
                    Measurement m;
                    if (!label.empty()) { m.config = SpecConfig::parse(label); }
                    m.family        = family;
                    m.tokens        = 10000;
                    m.rounds        = label.empty() ? 0 : std::int64_t(10000 / e);
                    m.accepted      = label.empty() ? 0 : m.tokens - m.rounds;
                    m.drafted       = label.empty() ? 0 : m.rounds * m.config.k;
                    m.seconds       = (label.empty() ? 10000 : double(m.rounds) * r) * 3.7e-3;
                    m.graph_kernels = label.empty() ? 900 * 10000 : 0;
                    m.graph_rounds  = label.empty() ? 10000 : 0;
                    p.measurements.push_back(m);
                }
            };
            add("", 1, 1);
            add("mtp:1", 1.75, 1.15);
            add("mtp:2", 2.27, 1.25);
            add("mtp:3", 2.59, 1.35);
            select(p);
            return p;
        };
        Profile near_full = profile_of();
        expect(near_full.overall.config.label() == "mtp:3", "without offload the profile drafts 3");
        Profile small = profile_of();
        // tools/spec/offload_law_mirror.py: gains d1 1.166, d2 1.192, d3 1.126.
        expect(price_expert_offload(small, facts, card, price) && small.overall.config.enabled() &&
                   small.overall.config.label() != "mtp:3",
               "at 41.6 % of the experts cached the miss price drafts fewer than 3 (RTX 5090 8 "
               "GiB, C1: d1 194.1, d3 186.5, plain 179.4 tok/s); got " +
                   small.overall.config.label());
        // The joint verify's scale at C streams with the misses of C requests: the deeper round's
        // misses grow faster with the requests, so its scale falls further than the shallower's.
        {
            Profile joint          = profile_of();
            joint.joint_scale      = {{"mtp:1", {{2, 0.95}, {4, 0.85}}},
                                      {"mtp:2", {{2, 0.93}, {4, 0.80}}},
                                      {"mtp:3", {{2, 0.90}, {4, 0.75}}}};
            joint.round_price_one  = {{"mtp:1", 1.15}, {"mtp:2", 1.25}, {"mtp:3", 1.35}};
            joint.plain_step_scale = {{2, 1.2}, {4, 1.5}};
            const auto before      = joint.joint_scale;
            const auto cap         = facts_load(joint);
            (void)price_expert_offload(joint, facts, card, price);
            // A depth's gain at C streams: its one-request gain (tokens a round over R_1) times
            // R_1 / R_C, as load_over weighs it.
            const auto gain4 = [&](const char* label) {
                const auto m =
                    std::find_if(joint.measurements.begin(), joint.measurements.end(),
                                 [&](const Measurement& x) { return x.config.label() == label; });
                return m->tokens_per_round() / joint.round_price_one.at(label) *
                       joint.joint_scale.at(label).at(4);
            };
            // tools/spec/offload_law_mirror.py: 1.001, 1.010, 0.965. Four requests' misses grow
            // less with the depth than one's (RTX 4090 6 GiB served, a d3 call's misses over a
            // plain one's: 3.7 at C1, 3.2 at C4), so the price moves the joint scales less than the
            // one-request gains.
            const double g1 = gain4("mtp:1"), g2 = gain4("mtp:2"), g3 = gain4("mtp:3");
            expect(joint.load_min_gain == 1.10 && Profile{}.load_min_gain == 1.0,
                   "offload-priced load bounds keep a depth only at a 10 % gain");
            expect(joint.load_cap == cap && Profile{}.load_cap.empty(),
                   "the bounds without the offload cap those with it");
            expect(joint.joint_scale != before && std::abs(g1 - 1.001) < 0.01 &&
                       std::abs(g2 - 1.010) < 0.01 && std::abs(g3 - 0.965) < 0.01,
                   "the misses of four requests price the joint verify as the mirror does: got " +
                       std::to_string(g1) + " " + std::to_string(g2) + " " + std::to_string(g3));
        }
        // A depth weighed over the served requests (SelectOptions::load_mean, #1570): mtp:2 gains
        // 1.016 at one request, under the 3 % plain decode needs, and 1.2x that on average over
        // one to eight requests: chosen, at its one-request speed.
        {
            Profile q;
            for (const auto& [label, e, r] :
                 {std::tuple<const char*, double, double>{"", 1, 1}, {"mtp:2", 1.30, 1.28}}) {
                for (const char* family : {"math", "code", "prose", "thinking"}) {
                    Measurement m;
                    if (*label != 0) { m.config = SpecConfig::parse(label); }
                    m.family   = family;
                    m.tokens   = 10000;
                    m.rounds   = *label == 0 ? 0 : std::int64_t(10000 / e);
                    m.accepted = *label == 0 ? 0 : m.tokens - m.rounds;
                    m.drafted  = *label == 0 ? 0 : m.rounds * m.config.k;
                    m.seconds  = (*label == 0 ? 10000 : double(m.rounds) * r) * 3.7e-3;
                    q.measurements.push_back(m);
                }
            }
            select(q);
            const bool plain_alone = !q.overall.config.enabled();
            SelectOptions o;
            o.load_mean["mtp:2"] = 1.2;
            select(q, o);
            expect(plain_alone && q.overall.config.label() == "mtp:2" &&
                       std::abs(q.overall.speedup() - 1.30 / 1.28) < 0.01,
                   "a depth that wins over the served requests is chosen at its one-request "
                   "speed; got " +
                       q.overall.config.label() + " " + std::to_string(q.overall.speedup()));
        }
        // A lab pair's seconds are its lab board's: a miss on a slower card counts as the lab's
        // plain pass over this card's (RTX 5090's pair served on an RTX 3090).
        {
            Profile own = profile_of(), lab = profile_of();
            lab.lab_board          = 0x2B85;
            const CardRates ampere = card_rates_of_board(0x2204);
            (void)price_expert_offload(own, facts, ampere, price);
            (void)price_expert_offload(lab, facts, ampere, price);
            const auto plain_seconds = [](const Profile& p) {
                double s = 0;
                for (const auto& m : p.measurements) {
                    if (!m.config.enabled()) { s += m.seconds; }
                }
                return s;
            };
            expect(ampere.dram_bytes_per_s > 0 && plain_seconds(lab) < plain_seconds(own),
                   "misses priced on an RTX 3090 count less in an RTX 5090 pair's seconds");
        }
        // A dense drafter (Gemma 4's assistant) reads no routed experts: its passes miss nothing,
        // and every price stays finite (RTX 5090 Gemma 4 3 GiB: a 0 / 0 made every gain NaN and
        // the start served plain at 62 tok/s where d3 runs 88 at C8).
        {
            RoundFacts dense = facts;
            DraftFacts assistant;
            assistant.pass        = PassFacts{0.4e9, 0.2e9, 0, 0, 0, 0, {}};
            assistant.rows        = 1;
            assistant.per_draft   = true;
            dense.drafters["mtp"] = assistant;
            const double d3       = offload_round_seconds(dense, SpecConfig::parse("mtp:3"), price);
            expect(std::isfinite(d3) && d3 > 0 &&
                       d3 < offload_round_seconds(facts, SpecConfig::parse("mtp:3"), price),
                   "a dense drafter's passes add no misses, and the price stays finite");
            Profile gemma = profile_of();
            (void)price_expert_offload(gemma, dense, card, price);
            bool finite = true;
            for (const auto& m : gemma.measurements) {
                finite = finite && std::isfinite(m.seconds);
            }
            expect(finite && gemma.overall.config.enabled(),
                   "a dense drafter's profile keeps finite seconds and drafts");
        }
        Profile big = profile_of();
        (void)price_expert_offload(big, facts, card, OffloadPrice{0.9, 25e9});
        expect(big.overall.config.label() == "mtp:3",
               "at 90 % cached it stays at 3 (RTX 3090 auto: d3 best at C1); got " +
                   big.overall.config.label());
    }
    if (failures == 0) { std::cout << "round cost: all passed\n"; }
    return failures == 0 ? 0 : 1;
}
