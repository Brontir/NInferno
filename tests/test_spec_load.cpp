// The load table of a speculation profile (spec::facts_load, facts_load_one, banded_load) and the
// side drafts beside its chains (spec::priced_side_drafts), on tables of made-up prices: which
// depth runs at each count of requests, given what the depths gain at one request and what the
// joint rounds cost. No GPU.
#include "spec/corpus.h"
#include "spec/pairs.h"
#include "spec/profile.h"

#include <algorithm>
#include <cmath>
#include <iostream>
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

bool near(double a, double b, double rel) { return std::abs(a / b - 1) <= rel; }

} // namespace

int main() {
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
            return sp::priced_side_drafts(profile, config, streams);
        };
        sp::Profile p;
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
        // A published profile keeps its choices' tokens a round and no measurements.
        {
            sp::Profile published;
            published.side_price = {{"mtp:5", {{1, {1.2, 1.044}}, {2, {1.2, 1.055}}}}};
            expect(sides_of(published, mtp5, 1) == 0, "nothing known of its rounds");
            published.overall.config           = mtp5;
            published.overall.tokens_per_round = 3.4; // the two sections pooled
            expect(sides_of(published, mtp5, 1) == 0,
                   "the default's rounds: two side drafts save 3.5 % of them for 4.4");
            published.non_thinking                  = published.overall;
            published.non_thinking.tokens_per_round = 2.4;
            expect(sides_of(published, mtp5, 1) == 2, "the answers' own choice goes before it");
            const auto headed = sp::SpecConfig::parse("mtp:5+head");
            expect(sides_of(published, headed, 1) == 2,
                   "a head nobody priced reads the other one's");
            published.non_thinking.config = headed;
            expect(sides_of(published, mtp5, 1) == 0,
                   "a choice with another head says nothing of it");
        }
    }
    // What copies must promise: C x E x (the round of 15 drafts a row / the own round - 1).
    {
        sp::Profile p;
        p.overall.config           = sp::SpecConfig::parse("mtp:13");
        p.overall.tokens_per_round = 2.5;
        p.side_price               = {{"mtp:13", {{1, {1.1, 1.4}}, {2, {1.5, 2.0}}, {3, {1.2}}}}};
        const auto tokens          = [&](const char* config, std::int32_t streams) {
            return sp::priced_copy_tokens(p, sp::SpecConfig::parse(config), streams);
        };
        expect(tokens("mtp:13", 1) && near(*tokens("mtp:13", 1), 1.0, 1e-9) &&
                   near(*tokens("mtp:13", 2), 5.0, 1e-9),
               "copies pay for the time of the wider round");
        expect(tokens("mtp:13+head", 2).has_value(), "a head nobody priced reads the other one's");
        expect(!tokens("mtp:13", 3) && !tokens("mtp:13", 4) && !tokens("mtp:5", 1),
               "none where the round of 15 drafts has no price");
        p.side_price["mtp:13"][1] = {0.9, 0.95};
        expect(tokens("mtp:13", 1) == 0.0, "a wider round that costs no more asks none");
        // Beside a round with side drafts of its own: over that round's price and tokens.
        p.draft_columns           = true;
        p.side_price["mtp:13"][1] = {1.001, 1.4};
        const auto own            = sp::columns_served(p, sp::SpecConfig::parse("mtp:13"), 1);
        expect(own.over == 1.001 && own.yield > 1.0 &&
                   near(*tokens("mtp:13", 1), 2.5 * own.yield * (1.4 / 1.001 - 1.0), 1e-9),
               "a round's own side drafts count");
        p.overall = {};
        expect(!tokens("mtp:13", 1), "none where the rounds' tokens are not known");
    }
    // The floor of a chain that stops itself: (c x E / 0.7)^0.4 of the next draft's price c and the
    // chain's tokens E.
    {
        sp::Profile p;
        p.overall.config           = sp::SpecConfig::parse("mtp:3");
        p.overall.tokens_per_round = 2.5;
        p.next_draft               = {{"mtp:3", {{1, 0.123}, {2, 0.0}}}};
        const auto floor_of        = [&](const char* config, std::int32_t streams) {
            return sp::priced_chain_floor(p, sp::SpecConfig::parse(config), streams);
        };
        expect(floor_of("mtp:3", 1) && near(*floor_of("mtp:3", 1), 0.719613, 1e-5),
               "a draft of 0.31 tokens' time goes on at 0.72");
        expect(floor_of("mtp:3+head", 1).has_value(), "a head nobody priced reads the other one's");
        expect(!floor_of("mtp:3", 2) && !floor_of("mtp:3", 3) && !floor_of("mtp:2", 1),
               "none where the next draft has no price");
        p.next_draft["mtp:3"][1] = 0.02;
        const auto cheap         = floor_of("mtp:3", 1);
        p.overall                = {};
        expect(cheap && *cheap < 0.4 && !floor_of("mtp:3", 1),
               "a cheap draft goes on sooner; none where the rounds' tokens are not known");
    }
    // A request's rounds replayed at other floors: every cut decodes the same five tokens.
    {
        const std::vector<ninferno::ChainRound> text{{2, {0.9F, 0.8F, 0.5F}}, {1, {0.9F}}};
        const auto cuts = sp::chain_cuts(text, 3);
        const auto at   = [&](double floor) {
            for (const sp::ChainCut& c : cuts) {
                if (c.floor == floor) { return c; }
            }
            return sp::ChainCut{};
        };
        const auto lengths = [](const sp::ChainCut& c) {
            return std::vector<std::int64_t>(c.rounds.begin(), c.rounds.begin() + 3);
        };
        using Lengths = std::vector<std::int64_t>;
        expect(cuts.size() == sp::kChainFloors.size() && at(0.2).accepted == 3 &&
                   lengths(at(0.2)) == Lengths{1, 0, 1},
               "at the lowest floor the rounds are the recorded ones");
        expect(at(0.8).accepted == 3 && lengths(at(0.8)) == Lengths{1, 1, 0},
               "a chain cut after two drafts skips the one that broke");
        expect(at(0.95).accepted == 2 && lengths(at(0.95)) == Lengths{3, 0, 0},
               "a shorter chain starts inside a recorded round");
        const std::vector<ninferno::ChainRound> broke{{0, {0.5F, 0.9F, 0.9F}}};
        const auto on = sp::chain_cuts(broke, 3);
        expect(lengths(on[2]) == Lengths{0, 0, 1} && lengths(on[3]) == Lengths{0, 1, 0} &&
                   lengths(on[4]) == Lengths{1, 0, 0},
               "a chain that broke goes on by its own chances");
        expect(sp::chain_cuts({}, 3).empty() && !sp::chains_at({}, 0.5), "no rounds, no cuts");
        const auto between = sp::chains_at(cuts, 0.85);
        expect(between && near(between->tokens, 0.5 * (2.5 + 5.0 / 3.0), 1e-9) &&
                   near(between->share[0], 0.75, 1e-9) && near(between->share[1], 0.25, 1e-9),
               "between two floors, by the shares");
        std::vector<sp::ChainCut> twice = cuts;
        sp::add_cuts(twice, cuts);
        expect(twice[0].accepted == 6 && twice[0].rounds[2] == 2, "two requests are summed");
    }
    // One request's round where chains stop themselves: what the floor leaves of the whole chain's
    // tokens and the mean price of their lengths. The chains' own text yields 4 tokens a round
    // whole, where the fixed depth's yielded 2.5: only the share is taken, 3.2 of 4.
    {
        sp::Profile p;
        const auto mtp3 = sp::SpecConfig::parse("mtp:3");
        sp::ChainCut uncut{.floor = 0.2, .accepted = 300}, cut{.floor = 0.5, .accepted = 220};
        uncut.rounds[2] = 100;
        cut.rounds[0] = cut.rounds[2] = 50;
        for (const char* family : sp::kFamilies) {
            sp::Measurement m;
            m.config   = mtp3;
            m.family   = family;
            m.rounds   = 100;
            m.drafted  = 300;
            m.accepted = 150;
            p.measurements.push_back(m);
            p.chains[family] = {uncut, cut};
        }
        p.next_draft    = {{"mtp:3", {{1, 0.1}, {2, 0.1}}}};
        p.stopped_price = {{"mtp:3", {{0.5}, {0.8}, {1.0}}}};
        const auto one  = [&] { return sp::columns_served(p, mtp3, 1); };
        expect(one().over == 1 && one().yield == 1,
               "an engine whose chains do not stop themselves");
        p.stops_chains = true;
        expect(near(one().over, 0.75, 1e-9) && near(one().drafts, 2.0, 1e-9) &&
                   near(one().yield, 0.8, 1e-6),
               "four fifths of the tokens in three quarters of the time");
        // The floor is the one of the least time among those the chains were cut at, not the law's:
        // whole chains take 1 of the time a token, cut ones 0.75 / 0.8.
        const auto floor = [&](const char* of) {
            return sp::priced_chain_floor(p, sp::SpecConfig::parse(of), 1).value_or(0);
        };
        expect(near(floor("mtp:3"), 0.5, 1e-9) && near(floor("mtp:3+head"), 0.5, 1e-9),
               "the chains recorded choose the floor");
        p.stopped_price["mtp:3"] = {{0.9}, {0.95}, {1.0}};
        expect(near(floor("mtp:3"), 0.2, 1e-9), "short rounds as dear as long ones: no stop");
        p.stopped_price["mtp:3"]     = {{0.5}, {0.8}, {1.0}};
        const sp::ColumnsServed code = sp::columns_served(p, mtp3, 1, &p.measurements.front());
        expect(near(code.over, 0.75, 1e-9) && near(code.yield, 0.8, 1e-6), "a section's own");
        expect(sp::columns_served(p, mtp3, 2).yield == 1, "two requests draft whole chains");
        expect(sp::profile_from_json(sp::to_json(p)).chains == p.chains, "a profile keeps them");
        p.chains.erase("code");
        expect(one().yield == 1, "a section without them: the whole chain for all");
    }
    // The side drafts of a chain that stopped itself: the count whose tokens are worth most more
    // than their time, a round of the whole chain being worth its own E tokens.
    {
        expect(sp::stopped_side_tokens(0) == 0 && sp::stopped_side_tokens(-1) == 0 &&
                   near(sp::stopped_side_tokens(1), 0.18, 1e-9) &&
                   near(sp::stopped_side_tokens(5), 0.42, 1e-9),
               "the tokens side drafts add where a drafter was in doubt");
        sp::Profile p;
        p.overall.config           = sp::SpecConfig::parse("mtp:3");
        p.overall.tokens_per_round = 2.5;
        // A column of 0.07 of the round takes the time of 0.175 tokens, one of 0.08 that of 0.2.
        p.stopped_price     = {{"mtp:3",
                                {{0.5, 0.57, 0.64},
                                 {0.8, 0.88, 0.96},
                                 {1.0, 1.02, 1.04, 1.06, 1.08},
                                 {1.1, 1.3, 1.11},
                                 {1.2}}}};
        const auto sides_of = [&](const char* config, std::int32_t drafts) {
            return sp::stopped_side_drafts(p, sp::SpecConfig::parse(config), drafts);
        };
        expect(sides_of("mtp:3", 1) == 1, "the first is worth its column, the second is not");
        expect(sides_of("mtp:3", 2) == 0, "none where the first costs more than it brings");
        expect(sides_of("mtp:3", 3) == 3, "cheap columns are taken until the gain flattens");
        expect(sides_of("mtp:3", 4) == 2, "a dear first column does not hide the next");
        expect(sides_of("mtp:3", 5) == 0 && sides_of("mtp:3", 6) == 0 && sides_of("mtp:3", 0) == 0,
               "none where no more columns are priced");
        expect(sides_of("mtp:3+head", 1) == 1, "a head nobody priced reads the other one's");
        expect(sides_of("mtp:2", 1) == 0, "none for a chain nobody priced");
        p.overall = {};
        expect(sides_of("mtp:3", 1) == 0, "none where the rounds' tokens are not known");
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
        // A server started for so many requests (Profile::load_asked): the gains fall under 1 at
        // two and come back, as Nemotron's do with 31 % of its experts held.
        p.joint_scale[one]      = {{2, 0.49}, {3, 0.5},  {4, 0.52}, {5, 0.53},
                                   {6, 0.54}, {7, 0.55}, {8, 0.57}};
        const auto for_requests = [&](std::int32_t asked) {
            p.load_asked = asked;
            return sp::load_label(sp::facts_load(p));
        };
        expect(for_requests(0) == "2:0" && for_requests(1) == "2:0" && for_requests(2) == "2:0" &&
                   for_requests(4) == "2:1,9:0" && for_requests(8) == "2:1,9:0",
               "the load asked for decides over a loss on the way to it (" + for_requests(0) +
                   "; " + for_requests(2) + "; " + for_requests(4) + "; " + for_requests(8) + ")");
        // What falls and stays down ends where it starts to lose, whatever is asked for; a loss of
        // over 1 % at the asked load is never taken for a gain below it.
        p.joint_scale[one] = {{2, 0.9}, {3, 0.6}, {4, 0.48}, {5, 0.47}, {6, 0.46}, {7, 0.45}};
        expect(for_requests(4) == "2:1,4:0" && for_requests(8) == "2:1,4:0",
               "two and three requests draft, four do not (" + for_requests(4) + "; " +
                   for_requests(8) + ")");
        p.load_asked = 0;
        p.joint_scale.clear();
        expect(sp::load_label(sp::facts_load(p)) == "2:0", "nothing priced: plain from two");
    }
    // The depth of a start's choice goes by the loads it is started for (DECISIONS 450): what loses
    // more than a hundredth at the load asked for is out, whatever a hair it leads by alone.
    {
        sp::Profile p;
        const auto measure = [&](const char* config, double tokens_a_second) {
            sp::Measurement m;
            m.config  = sp::SpecConfig::parse(config);
            m.family  = "code";
            m.tokens  = 1000;
            m.rounds  = 400;
            m.seconds = 1000 / tokens_a_second;
            p.measurements.push_back(m);
        };
        measure("plain", 100);
        measure("mtp:2", 140.5);
        measure("mtp:3", 140.4);
        measure("mtp:4", 139.8);
        p.joint_scale = {{"mtp:2", {{2, 0.90}, {4, 0.95}, {8, 1.00}}},
                         {"mtp:3", {{2, 0.92}, {4, 0.99}, {8, 1.06}}},
                         {"mtp:4", {{2, 0.92}, {4, 0.90}, {8, 0.85}}}};
        sp::EngineSupport support;
        support.mtp_depth  = 5;
        const auto started = [&](std::uint32_t streams, const sp::EngineSupport& can) {
            sp::Profile at         = p;
            at.overall.config      = sp::SpecConfig::parse("mtp:2");
            at.overall.tok_s       = 140.5;
            at.overall.plain_tok_s = 100;
            at.start_streams       = streams;
            const bool moved       = sp::depths_over_loads(at, can);
            expect(moved == (at.overall.config.k != 2), "it says whether a depth moved");
            return at.overall;
        };
        expect(started(1, support).config.k == 2, "one request: the depth chosen there");
        const sp::Choice eight = started(8, support);
        expect(eight.config.k == 3 && near(eight.speedup(), 1.404, 1e-9),
               "eight: the depth that wins there, its gain at one request its own");
        p.joint_scale["mtp:4"] = {{2, 0.93}, {4, 0.90}, {8, 0.85}};
        expect(started(2, support).config.k == 4, "two: the depth ahead by any lead");
        support.mtp_depth = 2;
        expect(started(8, support).config.k == 2, "no depth the Engine does not run");
        support.mtp_depth      = 5;
        p.joint_scale["mtp:3"] = {{2, 0.90}, {4, 0.95}, {8, 1.0007}};
        p.joint_scale["mtp:4"] = {{2, 0.90}, {4, 0.90}, {8, 0.85}};
        expect(started(8, support).config.k == 2, "the depth that stands, where none is ahead");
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
        // At three streams depth 3 leads depth 2 (1.818 x 0.8) by 0.5 %, less than a price tells
        // apart: the depth of two streams stays. By 1.5 % it goes.
        p.joint_scale[two.label()]              = {{2, 0.9}, {3, 0.8}};
        p.joint_scale[p.overall.config.label()] = {{2, 0.8}, {3, 1.005 * 0.8 / 1.1}};
        expect(sp::load_label(sp::facts_load(p)) == "2:2,4:0",
               "a lead of half a percent keeps the depth (" + sp::load_label(sp::facts_load(p)) +
                   ")");
        p.start_streams = 3;
        expect(sp::load_label(sp::facts_load(p)) == "2:2,3:3,4:0",
               "but not at the load its start is for (" + sp::load_label(sp::facts_load(p)) + ")");
        p.start_streams                            = 0;
        p.joint_scale[p.overall.config.label()][3] = 1.015 * 0.8 / 1.1;
        expect(sp::load_label(sp::facts_load(p)) == "2:2,3:3,4:0",
               "a lead of one and a half does not (" + sp::load_label(sp::facts_load(p)) + ")");
    }
    // Chats that think gain 2 at three drafts and 1.5 at two, the others 1.2 and 1.25. A load the
    // start is not for takes the depth of those it serves worst, the one it is for the mix's.
    {
        sp::Profile p;
        const auto deep = sp::SpecConfig::parse("mtp:3"), flat = sp::SpecConfig::parse("mtp:2");
        for (auto [c, gain] : {std::pair<sp::Choice*, double>{&p.overall, 1.6},
                               std::pair<sp::Choice*, double>{&p.thinking, 2.0},
                               std::pair<sp::Choice*, double>{&p.non_thinking, 1.2}}) {
            c->config      = deep;
            c->tok_s       = gain;
            c->plain_tok_s = 1.0;
        }
        for (const char* family : {"math", "code", "prose", "thinking"}) {
            const bool thinks = std::string(family) == "thinking";
            p.measurements.push_back({.family = family, .tokens = 100, .seconds = 1.0});
            p.measurements.push_back({.config  = flat,
                                      .family  = family,
                                      .tokens  = 100,
                                      .seconds = thinks ? 1 / 1.5 : 1 / 1.25});
        }
        p.joint_scale = {{deep.label(), {{2, 0.9}}}, {flat.label(), {{2, 0.9}}}};
        expect(sp::load_label(sp::facts_load(p)) == "2:2,3:0",
               "by the chats served worst (" + sp::load_label(sp::facts_load(p)) + ")");
        p.start_streams = 2;
        expect(sp::load_label(sp::facts_load(p)) == "2:3,3:0",
               "by the mix at the load asked for (" + sp::load_label(sp::facts_load(p)) + ")");
    }
    std::cout << "spec load: " << (failures == 0 ? "PASS" : "FAILED") << '\n';
    return failures == 0 ? 0 : 1;
}
