// The price of the expert offload's misses in a speculation profile (spec/offload_price.h, #1570):
// the depth and the load bounds of a MoE whose routed experts are partly on the host. No GPU.
#include "spec/moe_spread.h"
#include "spec/offload_price.h"
#include "spec/pairs.h"
#include "spec/profile.h"
#include "spec/round_cost.h"
#include "spec/server_loads.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

} // namespace

int main() {
    // The expert offload's miss price (#1570). A Qwen4-35B-A3B-like target on an RTX 5090-like
    // card: 1.6 GB dense, 21.15 GB of 256 routed experts (8 a token), an MTP layer of 256; a plain
    // step of 900 kernels. Depths 1-3 measured as a near-full cache runs them (d3 best).
    {
        using namespace ninferno::spec;
        // The share is 1 - exp(-x): `of` gives x back.
        const auto of      = [](double share) { return -std::log1p(-share); };
        const double alone = of(offload_miss_share(0.416));
        const double most  = offload_miss_share(0.1, kOffloadMisses, 8, 0.5);
        expect(std::abs(alone - kOffloadMisses.share *
                                    std::pow(-std::log(0.416), kOffloadMisses.power)) < 1e-12 &&
                   offload_miss_share(1.0) == 0 && offload_miss_share(2.0) == 0 &&
                   offload_miss_share(-1) == offload_miss_share(0) &&
                   offload_miss_share(0) > 0.99 &&
                   offload_miss_share(0, offload_misses("nemotron_h"), 1, 0, 0) == 0 &&
                   most > 0.5 && most < 1,
               "offload miss share: a power of -ln of what the cache holds, over a clamped "
               "fraction, under 1");
        expect(std::abs(of(offload_miss_share(0.416, kOffloadMisses, 4)) / alone -
                        std::pow(4.0, kOffloadMisses.growth)) < 1e-12 &&
                   std::abs(of(offload_miss_share(0.416, kOffloadMisses, 1, 1)) -
                            kOffloadMissAdded * alone) < 1e-12 &&
                   std::abs(of(offload_miss_share(0.416, kOffloadMisses, 1, 0, 2)) - 2 * alone) <
                       1e-12,
               "more requests: more misses; the rows of drafts and a drafter's block at rates of "
               "their own");
        expect(offload_misses("gemma4_text").power > offload_misses("nemotron_h").power &&
                   offload_misses("nobody_counted").power == kOffloadMisses.power,
               "a model's own misses, the common ones for a model nobody counted");
        RoundFacts facts;
        facts.target = PassFacts{1.6e9, 2.8e9, 21.15e9, 32.2e9, 256, 8, {}};
        DraftFacts mtp;
        mtp.pass              = PassFacts{0.4e9, 0.2e9, 0.53e9, 0.8e9, 256, 8, {}};
        mtp.rows              = 1;
        mtp.per_draft         = true;
        facts.drafters["mtp"] = mtp;
        const CardRates card  = card_rates_of_board(0x2B85); // an RTX 5090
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
        // Each drafter's rounds miss what the cache of a start with it misses: a DFlash drafter has
        // no experts in the cache, so it holds more of the target's than beside an MTP block.
        {
            RoundFacts both = facts;
            DraftFacts dflash;
            dflash.pass             = PassFacts{0.4e9, 0.2e9, 0, 0, 0, 0, {}};
            dflash.rows             = 0;
            both.drafters["dflash"] = dflash;
            OffloadPrice own        = price;
            own.drafter_fraction    = {{"mtp", 0.416}, {"dflash", 0.45}};
            OffloadPrice at         = price;
            at.cache_fraction       = 0.45;
            const auto of           = [&](const char* config, const OffloadPrice& p) {
                return offload_round_seconds(both, SpecConfig::parse(config), p);
            };
            expect(of("dflash:3", own) == of("dflash:3", at) &&
                       of("dflash:3", own) < of("dflash:3", price) &&
                       of("mtp:3", own) == of("mtp:3", price) &&
                       offload_round_seconds(both, SpecConfig{}, own) == seconds(0),
                   "a drafter's rounds are priced with the cache its own start has");
            // Room for every expert, but not for the MTP block's beside them.
            OffloadPrice full     = price;
            full.cache_fraction   = 1;
            full.drafter_fraction = {{"mtp", 0.97}, {"dflash", 1}};
            expect(offload_round_seconds(both, SpecConfig{}, full) == 0 &&
                       of("dflash:3", full) == 0 && of("mtp:3", full) > 0,
                   "a start that holds every expert misses none, one that does not still does");
            // A drafter whose experts stay on the board: its rounds miss the verify's alone, as a
            // drafter's without experts at the same cache.
            OffloadPrice apart     = own;
            apart.drafter_fraction = {};
            apart.misses.drafter   = 0;
            expect(std::abs(of("mtp:3", apart) - of("dflash:3", apart)) < 1e-12 &&
                       of("mtp:3", apart) < of("mtp:3", price) &&
                       offload_misses("nemotron_h").drafter == 0,
                   "a drafter's block outside the cache misses nothing");
        }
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
            // tools/spec/offload_law_mirror.py: 0.926, 0.889, 0.831. At depth 3 a call of Qwen4
            // misses 3.6 times what a plain one does at one request and 3.4 times at four, half its
            // experts held (tests/fixtures/round_cost/expert_misses.json).
            const double g1 = gain4("mtp:1"), g2 = gain4("mtp:2"), g3 = gain4("mtp:3");
            expect(joint.load_cap == cap && Profile{}.load_cap.empty(),
                   "the bounds without the offload cap those with it");
            expect(joint.joint_scale != before && std::abs(g1 - 0.926) < 0.01 &&
                       std::abs(g2 - 0.889) < 0.01 && std::abs(g3 - 0.831) < 0.01,
                   "the misses of four requests price the joint verify as the mirror does: got " +
                       std::to_string(g1) + " " + std::to_string(g2) + " " + std::to_string(g3));
            // Where rounds choose their columns a round's price is over what they add to its tokens
            // (Profile::round_price_one), and its misses are too: the same rounds, the same scales.
            Profile columns          = profile_of();
            columns.draft_columns    = true;
            columns.joint_scale      = before;
            columns.plain_step_scale = joint.plain_step_scale;
            std::map<std::string, double> yield;
            for (const auto& [label, r] : {std::pair<std::string, double>{"mtp:1", 1.15},
                                           {"mtp:2", 1.25},
                                           {"mtp:3", 1.35}}) {
                yield[label] = columns_served(columns, SpecConfig::parse(label), 1).yield;
                columns.round_price_one[label] = r / yield[label];
            }
            (void)price_expert_offload(columns, facts, card, price);
            bool same = yield.at("mtp:3") > 1.02;
            for (const auto& [label, y] : yield) {
                const auto over = [](double x, double of) { return std::abs(x / of - 1); };
                same            = same &&
                       over(columns.round_price_one.at(label) * y,
                            joint.round_price_one.at(label)) < 1e-9 &&
                       over(columns.joint_scale.at(label).at(4),
                            joint.joint_scale.at(label).at(4)) < 1e-9;
            }
            expect(same, "a round's misses are over what its columns yield, as its price is");
            // A side draft reads experts the cache holds least: its rows' misses are in its price
            // too, and a server gives its rounds fewer of them, or none (#2341, RTX 4060 Ti, Qwen4
            // UD-IQ2_XXS, two requests: a draft a row and a side draft beside each).
            Profile sides          = profile_of();
            sides.draft_columns    = true;
            sides.joint_scale      = before;
            sides.plain_step_scale = joint.plain_step_scale;
            sides.round_price_one  = joint.round_price_one;
            const std::vector<double> held{1.02, 1.05, 1.09};
            for (const char* label : {"mtp:1", "mtp:2", "mtp:3"}) {
                for (const std::int32_t streams : {1, 2, 4}) {
                    sides.side_price[label][streams] = held;
                }
            }
            const SpecConfig d1   = SpecConfig::parse("mtp:1");
            const auto columns_at = [&](std::int32_t streams) {
                return columns_served(sides, d1, streams);
            };
            const ColumnsServed was = columns_at(2);
            const double chain      = sides.round_price_one.at("mtp:1") /
                                 sides.joint_scale.at("mtp:1").at(2) * 1.2 * 3.7e-3 * was.yield /
                                 was.over;
            const std::int32_t free = priced_side_drafts(sides, d1, 2);
            (void)price_expert_offload(sides, facts, card, price);
            const auto missed = [&](std::int32_t m) {
                return offload_round_seconds(facts, d1, price, 2, 1.0, m);
            };
            bool priced = free > 0 && priced_side_drafts(sides, d1, 2) < free;
            for (std::int32_t m = 1; m <= 3; ++m) {
                const auto i = static_cast<std::size_t>(m - 1);
                priced =
                    priced && std::abs(sides.side_price.at("mtp:1").at(2)[i] -
                                       (held[i] * chain + missed(m)) / (chain + missed(0))) < 1e-9;
            }
            expect(priced, "a side draft's misses are in its price: " + std::to_string(free) +
                               " of them without, " +
                               std::to_string(priced_side_drafts(sides, d1, 2)) + " with");
            // A copy round's rows miss more of the experts they add than side drafts do: its copies
            // have to promise more tokens than the round of as many side drafts would ask for.
            const SpecConfig d3     = SpecConfig::parse("mtp:3");
            Profile copies          = profile_of();
            copies.draft_columns    = true;
            copies.joint_scale      = before;
            copies.plain_step_scale = joint.plain_step_scale;
            copies.round_price_one  = {{"mtp:1", 1.15}, {"mtp:2", 1.25}, {"mtp:3", 1.35}};
            for (std::int32_t m = 1; m <= kCopyRoundDrafts - d3.k; ++m) {
                copies.side_price["mtp:3"][1].push_back(1 + 0.03 * m);
            }
            const auto held_copies = priced_copy_tokens(copies, d3, 1);
            (void)price_expert_offload(copies, facts, card, price);
            const auto copied   = priced_copy_tokens(copies, d3, 1);
            Profile as_sides    = copies;
            as_sides.copy_price = {};
            const auto drafted  = priced_copy_tokens(as_sides, d3, 1);
            expect(held_copies && drafted && copied && *held_copies < *drafted &&
                       *drafted < *copied,
                   "the tokens a copy has to promise: " + std::to_string(held_copies.value_or(-1)) +
                       " with every expert held, " + std::to_string(copied.value_or(-1)) +
                       " with misses");
        }
        // A drafter whose weights and experts take the cache's room (OffloadPrice::plain_fraction):
        // chosen where a start without it would cache no more, plain decode where the room it
        // takes costs one to eight requests more than its drafts bring.
        {
            const auto chosen = [&](double plain_fraction, std::int32_t streams) {
                Profile p          = profile_of();
                p.joint_scale      = {{"mtp:1", {{2, 0.95}, {4, 0.85}, {8, 0.75}}},
                                      {"mtp:2", {{2, 0.93}, {4, 0.80}, {8, 0.70}}},
                                      {"mtp:3", {{2, 0.90}, {4, 0.75}, {8, 0.65}}}};
                p.round_price_one  = {{"mtp:1", 1.15}, {"mtp:2", 1.25}, {"mtp:3", 1.35}};
                p.plain_step_scale = {{2, 1.2}, {4, 1.5}, {8, 2.0}};
                OffloadPrice at    = price;
                at.plain_fraction  = plain_fraction;
                at.streams         = streams;
                (void)price_expert_offload(p, facts, card, at);
                return p.overall.config.enabled();
            };
            expect(chosen(0, 8) && chosen(0.416, 8), "no room taken: the drafter stays");
            expect(!chosen(0.65, 8) && !chosen(0.65, 1),
                   "a start without the drafter holds half as many experts again: plain decode");
            // A little more room: its drafts pay at one and two requests, and a start for eight is
            // slower at eight (DECISIONS 352).
            expect(chosen(0.421, 1) && chosen(0.421, 2) && !chosen(0.421, 4) && !chosen(0.421, 8),
                   "the requests asked for decide between the two starts");
        }
        // A kind of text that gains less than the toll for holding a drafter: its drafts run where
        // the start that holds it was weighed whole, and plain decode where no drafter is held.
        {
            const auto thinking = [&](double answers, std::optional<double> kind_gain) {
                Profile p;
                for (const char* family : {"math", "code", "prose", "thinking"}) {
                    const double gain = std::string(family) == "thinking" ? 1.02 : answers;
                    p.measurements.push_back({.family = family, .tokens = 1000, .seconds = 1.0});
                    p.measurements.push_back({.config  = SpecConfig::parse("mtp:2"),
                                              .family  = family,
                                              .tokens  = 1000,
                                              .seconds = 1.0 / gain,
                                              .rounds  = 500});
                }
                SelectOptions weighed;
                weighed.kind_gain = kind_gain;
                select(p, weighed);
                return p.thinking.config.enabled();
            };
            expect(!thinking(1.3, std::nullopt) && thinking(1.3, 0.0) && !thinking(1.02, 0.0),
                   "where the server holds the drafter, a kind of text drafts as soon as it gains");
        }
        // The depth is the one of the loads the server is started for (DECISIONS 355): these deeper
        // rounds lose at one request and lead at eight, and both gains fall first, as Gemma 4
        // 26B's do with a third of its experts held.
        {
            RoundFacts dense = facts;
            DraftFacts assistant;
            assistant.pass        = PassFacts{0.4e9, 0.2e9, 0, 0, 0, 0, {}};
            assistant.rows        = 1;
            assistant.per_draft   = true;
            dense.drafters["mtp"] = assistant;
            // The law's gains of two and three drafts: 1.465 and 1.462 at one request, 1.141 and
            // 1.136 at four, 1.137 and 1.183 at eight.
            const auto depth = [&](std::int32_t streams, double held = 0.5, double three = 0.95,
                                   double rise = 0.12, double prose = 1) {
                Profile p = profile_of();
                // Three drafts: what prose loses code and mathematics gain, by section_weight.
                const double others = 1 - (prose - 1) * section_weight("prose") /
                                              (section_weight("code") + section_weight("math"));
                for (auto& m : p.measurements) {
                    if (m.config.k != 3 || m.family == "thinking") { continue; }
                    m.seconds *= m.family == "prose" ? prose : others;
                }
                p.round_price_one = {{"mtp:1", 1.15}, {"mtp:2", 1.25}, {"mtp:3", 1.35}};
                for (std::int32_t c = 2; c <= 8; ++c) {
                    p.joint_scale["mtp:1"][c] = 1.0;
                    p.joint_scale["mtp:2"][c] = 1.0 + 0.03 * (c - 2);
                    p.joint_scale["mtp:3"][c] = three + rise * (c - 2);
                    p.plain_step_scale[c]     = 0.75 * c;
                }
                OffloadPrice at{held, 25e9};
                at.misses  = offload_misses("gemma4_text");
                at.streams = streams;
                (void)price_expert_offload(p, dense, card, at);
                return p.overall.config.enabled() ? p.overall.config.k : 0;
            };
            const int one = depth(1), eight = depth(8);
            expect(one == 2 && eight == 3,
                   "a server for one and one for eight choose depths of their own; got " +
                       std::to_string(one) + " and " + std::to_string(eight));
            // Two drafts lead by 3.2 % at one request and by 5.5 % at two, and lose 2.0 % to three
            // at four: a server for four takes three, whatever two win below (DECISIONS 352).
            const int four = depth(4, 0.35, 1.0, 0.4), alone = depth(1, 0.35, 1.0, 0.4);
            expect(four == 3 && alone == 2,
                   "a depth that loses over 1 % at the requests asked for is out; got " +
                       std::to_string(four) + " for four and " + std::to_string(alone) +
                       " for one");
            // Two lead by 3.2 % at one request and by 0.2 % over the loads, less than the price can
            // tell, and three by 0.4 % at the four requests asked for.
            const int level = depth(4, 0.35, 1.39, 0.08);
            expect(level == 3, "of depths level over the loads the one ahead at the requests asked "
                               "for is taken; got " +
                                   std::to_string(level));
            // Three lead by 0.8 % at four and lose at two: the asked load does not keep two's
            // depth.
            const int own = depth(4, 0.35, 1.0, 0.3);
            expect(own == 3,
                   "the load asked for has its own best depth; got " + std::to_string(own));
            // A depth under the floor of one section stays where another depth of its drafter
            // holds it: Gemma 4's prose with a fifth of its experts held turned a start for four
            // plain.
            const int uneven = depth(4, 0.35, 1.0, 0.4, 2.0);
            expect(uneven == 3, "the loads choose among the depths of a drafter that holds the "
                                "floor at one of them; got " +
                                    std::to_string(uneven));
        }
        // The choice over a server's loads (DECISIONS 352): the asked one weighs half, and who
        // loses over 1 % there is out whatever it wins below.
        {
            const auto loads = server_loads(8);
            expect(loads == std::vector<std::uint32_t>{1, 2, 4, 8} &&
                       load_weight(loads, 3) == 0.5 &&
                       std::abs(load_weight(loads, 0) - 1.0 / 6.0) < 1e-15 &&
                       load_weight(server_loads(1), 0) == 1.0,
                   "the loads of eight requests and their weights");
            expect(first_over_loads({{0.05, -0.06}, {0.0, 0.0}}) == 1 &&
                       first_over_loads({{0.05, -0.009}, {0.0, 0.0}}, 1) == 0 &&
                       first_over_loads({{0.0, 0.0}, {0.0, 0.0}}, 1) == 1 &&
                       first_over_loads({{0.2, -0.02}, {0.1, 0.0}, {0.15, 0.005}}) == 2,
                   "over the loads, of those that hold the asked one");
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
        // A profile in plain steps (nothing priced a round on this card): a miss is the share of a
        // step this card takes that it copies for; without a price of that step nothing is said.
        {
            Profile own = profile_of(), steps = profile_of();
            for (auto& m : steps.measurements) { m.seconds /= 3.7e-3; }
            steps.in_plain_steps = true;
            Profile unpriced     = steps;
            expect(!price_expert_offload(unpriced, facts, card, price),
                   "no price of a step: the misses stay out of a profile in plain steps");
            RoundFacts listed = facts;
            listed.target.linears.push_back(
                {.format = "gguf:Q4_K", .n = 1024, .k = 1024, .count = 1});
            set_linear_price([](const CardRates&, const LinearGroup&, std::int32_t) {
                return 2.2e6; // ns: with the rest of the law a step of some 3.7 ms
            });
            const double here = *StepPrices(listed, card).plain();
            // A published profile measured no plain decode: a start of it is priced by this card's
            // step and the misses, whatever it drafts with (#2699).
            {
                Profile published = profile_of();
                published.measurements.clear();
                Profile said      = published; // its choices with what they gained
                published.overall = published.thinking = published.non_thinking = {};
                OffloadPrice all{.cache_fraction = 1, .plain_fraction = 1, .streams = 8};
                OffloadPrice some   = price;
                some.streams        = 8;
                some.cache_fraction = some.plain_fraction = 0.1;
                OffloadPrice more                         = some;
                more.cache_fraction = more.plain_fraction = 0.5;
                const auto whole = start_rate(published, listed, card, all, true);
                const auto tenth = start_rate(published, listed, card, some, true);
                const auto half  = start_rate(published, listed, card, more, false);
                expect(whole && tenth && half && std::abs(*whole - 1) < 1e-9 && *tenth < *half &&
                           *half < 1,
                       "a start of a profile without a plain measurement has a price");
                // One that says what its choices gained is weighed with the misses (#2700).
                for (Choice* c : {&said.overall, &said.thinking, &said.non_thinking}) {
                    *c = {.config           = SpecConfig::parse("mtp:3"),
                          .drafter          = "mtp",
                          .tok_s            = 180,
                          .plain_tok_s      = 100,
                          .tokens_per_round = 2.9};
                }
                Profile few = said, most = said;
                OffloadPrice nearly   = some;
                nearly.cache_fraction = nearly.plain_fraction = 0.99;
                nearly.streams = some.streams = 1;
                expect(price_expert_offload(few, listed, card, some) &&
                           !few.thinking.config.enabled() && !few.non_thinking.config.enabled(),
                       "a published drafter whose rounds miss too many experts is left out");
                expect(price_expert_offload(most, listed, card, nearly) &&
                           most.thinking.config.label() == "mtp:3" &&
                           most.non_thinking.config.label() == "mtp:3",
                       "and kept where the cache holds nearly all of them");
                expect(most.thinking.floor_tokens_per_round > 2.9 / 1.8,
                       "the watchdog's floor has the misses of a round in it");
                // The depths nobody published are compared by the card's price of their rounds.
                said.round_price_one = {{"mtp:1", 1.25}, {"mtp:2", 1.45}, {"mtp:3", 1.61}};
                std::set<std::int32_t> depths;
                std::int32_t last = 3;
                bool falls        = true;
                for (int held = 99; held > 10; held -= 2) {
                    Profile p         = said;
                    OffloadPrice at   = nearly;
                    at.cache_fraction = at.plain_fraction = held / 100.0;
                    falls                = falls && price_expert_offload(p, listed, card, at);
                    const std::int32_t k = p.thinking.config.k;
                    falls                = falls && k <= last;
                    last                 = k;
                    depths.insert(k);
                }
                expect(falls && depths.contains(3) && depths.contains(0) && depths.size() > 2,
                       "fewer experts in the cache, fewer drafts, and none in the end");
                // Its answers drafted two where three had lost: no start gives them three.
                Profile two      = said;
                two.non_thinking = {.config           = SpecConfig::parse("mtp:2"),
                                    .drafter          = "mtp",
                                    .tok_s            = 160,
                                    .plain_tok_s      = 100,
                                    .tokens_per_round = 2.3};
                expect(price_expert_offload(two, listed, card, nearly) &&
                           two.non_thinking.config.k <= 2 && two.overall.config.k <= 2,
                       "no kind of text drafts deeper than its own published depth");
            }
            const auto plain  = [](const Profile& p) {
                double s = 0;
                for (const auto& m : p.measurements) {
                    if (!m.config.enabled()) { s += m.seconds; }
                }
                return s;
            };
            const double before = plain(steps);
            expect(price_expert_offload(steps, listed, card, price) &&
                       std::abs((plain(steps) - before) / before -
                                offload_round_seconds(listed, SpecConfig{}, price) / here) < 1e-9,
                   "in plain steps a miss weighs over the step this card takes");
            const double own_before = plain(own);
            expect(price_expert_offload(own, listed, card, price) &&
                       std::abs((plain(own) - own_before) / own_before -
                                offload_round_seconds(listed, SpecConfig{}, price) / 3.7e-3) < 1e-9,
                   "in this card's seconds a miss is its own time");
            set_linear_price({});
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
    std::cout << "spec offload price: " << (failures == 0 ? "PASS" : "FAILED") << '\n';
    return failures == 0 ? 0 : 1;
}
