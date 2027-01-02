// The price of a decode step from facts (spec/round_cost.h): which passes a plain step and a round
// make, over how many rows, and what the law adds to their matrices, on a card and a price of
// made-up numbers; the facts themselves as a file states them. What the law is worth against the
// stands' steps and rounds: tests/test_spec_step_exam.cpp. No GPU.
#include "artifact/schema.h"
#include "core/format_facts.h"
#include "core/launch_facts.h"
#include "ninferno/ops/head_copy_price.h"
#include "ninferno/ops/pruned_head_rule.h"
#include "spec/artifact_round_facts.h"
#include "spec/manifest.h"
#include "spec/moe_spread.h"
#include "spec/pairs.h"
#include "spec/registry.h"
#include "spec/round_cost.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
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

bool near(double a, double b, double rel = 1e-9) { return std::abs(a - b) <= rel * std::abs(b); }

const sp::MeasuredPair& pair_of(std::string_view repo_prefix, std::string_view gpu) {
    for (const auto& p : sp::Registry::builtin().pairs()) {
        if (std::string_view(p.target_repo).starts_with(repo_prefix) && p.tune.key.gpu == gpu) {
            return p;
        }
    }
    std::cerr << "no registry pair " << repo_prefix << " on " << gpu << '\n';
    std::exit(1);
}

constexpr const char* kQ9 =
    "unsloth/Qwen3.5-9B-MTP-GGUF@9716a636ee4bddc3fed678220b7a33dd2a4160ae Q4_K_M";

// The calls a price was asked for: the matrix's rows and columns, its format, the token rows.
struct Asked {
    std::string format;
    std::int64_t n = 0, k = 0;
    std::int32_t rows                   = 0;
    bool operator==(const Asked&) const = default;
};

std::vector<Asked> asked;

// A made-up price: a nanosecond a value read, and a tenth of it a row.
double toy_ns(const sp::LinearGroup& g, std::int32_t rows) {
    return double(g.n) * double(g.k) * (1 + 0.1 * rows);
}

} // namespace

int main() {
    sp::set_linear_price([](const sp::CardRates&, const sp::LinearGroup& g, std::int32_t rows) {
        asked.push_back({g.format, g.n, g.k, rows});
        return toy_ns(g, rows);
    });
    // A model of one matrix and one head, 1,000 recurrent columns, a MTP drafter of one matrix that
    // reads the head, a DFlash drafter of a block of 16.
    const sp::LinearGroup layer{.format = "gguf:Q4_K", .n = 100, .k = 200, .count = 3};
    const sp::LinearGroup output{
        .format = "gguf:Q6_K", .n = 1000, .k = 10, .count = 1, .head = true, .a16 = true};
    const sp::LinearGroup mtp_layer{.format = "conv:q4_g64", .n = 50, .k = 40, .count = 1};
    const sp::LinearGroup block_layer{.format = "conv:q8", .n = 30, .k = 20, .count = 2};
    sp::RoundFacts facts;
    facts.target           = {.bytes = 50000, .params = 70000, .linears = {layer, output}};
    facts.target.recurrent = 1000;
    sp::PassFacts head{.bytes = 8000, .params = 10000, .linears = {output}};
    facts.head               = head;
    facts.drafters["mtp"]    = {.pass      = {.bytes = 1000, .params = 2000, .linears = {mtp_layer}},
                                .rows      = 1,
                                .per_draft = true,
                                .head      = head};
    facts.drafters["dflash"] = {.pass = {.bytes = 700, .params = 1200, .linears = {block_layer}},
                                .rows = 16,
                                .per_draft = false,
                                .head      = head};
    const sp::CardRates card = sp::card_rates(89, 10, 1000000, 100); // 10 SMs, 1 GHz, 100 GB/s
    const double clocks      = 10 * 1e9;
    const auto config        = [](const char* label) { return sp::SpecConfig::parse(label); };
    const auto ms            = [&](const sp::LinearGroup& g, std::int32_t rows) {
        return double(g.count) * toy_ns(g, rows) * 1e-9;
    };
    const double node = ninferno::launch_seconds(8, 9, ninferno::LaunchKind::GraphNode).value();
    // A plain step of C requests: the target's matrices over C rows and the law's rest.
    {
        const sp::StepPrices prices(facts, card);
        const auto one = prices.terms({}), two = prices.terms({}, {}, 2);
        expect(prices.known() && one && two, "a card of known rates and a price: known");
        expect(near(one->matrices, ms(layer, 1) + ms(output, 1)) &&
                   near(two->matrices, ms(layer, 2) + ms(output, 2)),
               "a plain step's matrices, each over the requests' rows");
        expect(near(one->row_work, 70000 / clocks) && near(two->row_work, 2 * 70000 / clocks) &&
                   near(one->recurrent_row, 1000 / clocks) &&
                   near(two->recurrent_row, 2 * 1000 / clocks),
               "the target's weights and recurrent columns, once a row");
        expect(near(one->launches, 4 * node) && near(two->launches, 4 * node),
               "a graph node a matrix launched, whatever its rows");
        expect(
            near(*prices.plain(2), two->matrices + two->states + sp::kLaunches * two->launches +
                                       sp::kRowWork * two->row_work +
                                       sp::kRecurrentRow * two->recurrent_row),
            "a plain step's seconds: its matrices, the states moved and the law's constants over "
            "its counts");
        // A column's 128 elements in FP16, read once a request.
        const double state = 1000 * 128 * 2.0 / card.dram_bytes_per_s;
        expect(near(one->states, state) && near(two->states, 2 * state),
               "a plain step reads each request's recurrent state");
        expect(near(*prices.matrices(1), one->matrices), "the matrices alone");
        expect(!prices.plain(0) && prices.plain(64) && !prices.plain(65),
               "priced to the widest token column");
    }
    // A BF16 output head (ops::head_call): a step of up to kPrunedHeadColumns rows reads the head's
    // copy, a wider one and a drafter the head. So does a start without memory for the copy, in the
    // modes it says, and an architecture without BF16 products.
    {
        sp::LinearGroup big{
            .format = "bf16", .n = 128000, .k = 1024, .count = 1, .head = true, .a16 = true};
        const auto step = [&](const sp::SpecConfig& runs, const sp::CardRates& on,
                              std::int32_t streams) {
            sp::RoundFacts own        = facts;
            own.target.linears.back() = own.drafters["mtp"].head->linears.back() = big;
            asked.clear();
            return sp::StepPrices(own, on).terms(runs, {}, streams).value();
        };
        const auto read = [&](const char* format, std::int32_t rows) {
            return std::ranges::find(asked, Asked{format, big.n, big.k, rows}) != asked.end();
        };
        constexpr std::int32_t kWidest = ninferno::ops::kPrunedHeadColumns;
        static_assert(kWidest % 4 == 0);
        step(config("mtp:3"), card, kWidest / 4);
        expect(!read("bf16", kWidest) && read("bf16", kWidest / 4),
               "the widest verify that leaves rows out reads the copy, its drafts the head");
        step(config("mtp:3"), card, kWidest / 4 + 1);
        expect(read("bf16", kWidest + 4), "a wider round reads the head");
        const auto bounded = step(sp::SpecConfig{}, card, 2);
        expect(!read("bf16", 2), "a plain step reads the copy");
        for (const auto mode : {ninferno::ActivationMode::Fast, ninferno::ActivationMode::Exact}) {
            sp::GpuKey start;
            start.activations = mode;
            expect(sp::card_rates(start).whole_heads == sp::ModeSet{},
                   "a start with the copy is priced with it, under exact too (525)");
        }
        sp::CardRates full = card;
        full.whole_heads.add(sp::Mode::Mtp);
        step(config("mtp:3"), full, 1);
        expect(read("bf16", 4), "a start without memory for the copy");
        step(sp::SpecConfig{}, full, 1);
        expect(!read("bf16", 1), "which has it in another mode");
        full.whole_heads.add(sp::Mode::None);
        const auto whole  = step(sp::SpecConfig{}, full, 2);
        const double head = toy_ns(big, 2) * 1e-9;
        const double copy = ninferno::ops::head_copy_seconds(
            ninferno::ops::head_copy_law(2), double(big.n), double(big.k), 2, card.sms,
            card.clock_hz, card.dram_bytes_per_s);
        expect(near(whole.matrices - bounded.matrices, head - copy) &&
                   near(whole.launches, bounded.launches) && near(whole.row_work, bounded.row_work),
               "the copy's seconds stand in the head's place");
        // Sampled chats of a family whose bound keeps rows pay for them, and for no more than the
        // whole head.
        const auto keeping = [&](double keeps) {
            sp::RoundFacts own        = facts;
            own.target.linears.back() = big;
            own.head_keeps            = keeps;
            return sp::StepPrices(own, card).terms({}, {}, 2)->matrices - bounded.matrices;
        };
        const double lone = 1.5 * sp::head_kept_share(0.03, 2, 2) * head;
        expect(near(keeping(0.03), lone, 1e-6) && near(keeping(10), head - copy, 1e-6),
               "the rows a bound keeps, and the whole head at most");
        expect(near(sp::head_kept_share(0.03, 4, 16), 1 - std::exp(-0.03 * 8)) &&
                   sp::head_kept_share(0, 4, 16) == 0,
               "requests read other rows, one request's rows much the same");
        step(config("mtp:3"), sp::card_rates(75, 10, 1000000, 100), 1);
        expect(read("bf16", 4), "an RTX 20 has no BF16 products");
        // What the engine keeps beside a head holds what the rule says a call reads, and no less.
        namespace ops     = ninferno::ops;
        const auto verify = ops::head_call(ops::HeadPhase::Verify, ninferno::QType::BF16, big.n,
                                           big.k, kWidest, true);
        expect(verify.bound && verify.bytes == 128000ULL * (1024 / 64 * 50 + 4),
               "the bytes of the copy and the rows' errors");
        const auto drafts = ops::head_call(ops::HeadPhase::Drafter, ninferno::QType::BF16, big.n,
                                           big.k, kWidest, true);
        expect(!drafts.bound && drafts.bytes == 128000ULL * 1024 * 2, "a drafter's head");
        big.format = "gguf:Q6_K";
        step(config("mtp:3"), card, 1);
        expect(read("gguf:Q6_K", 4), "a head that is no BF16");
        big.format = "bf16";
        big.n      = 8000;
        step(config("mtp:3"), card, 1);
        expect(read("bf16", 4), "a head of 16 MB");
    }
    // The control of a recurrent layer, two matrices of a row a head: one of the small kernels
    // beside the matrices up to kControlRows rows, two matrices past them and in the exact mode.
    {
        sp::RoundFacts hybrid = facts;
        const sp::LinearGroup control{.format = "gguf:F32", .n = 4, .k = 200, .count = 6};
        hybrid.target.recurrent = 4 * 3 * sp::kStateRow; // three layers of four heads
        hybrid.target.linears.push_back(control);
        const auto extra = [&](const sp::CardRates& on, std::int32_t rows) {
            const auto with  = sp::StepPrices(hybrid, on).terms({}, {}, rows);
            const auto alone = sp::StepPrices(facts, on).terms({}, {}, rows);
            expect(near(with->launches - alone->launches, 6 * node),
                   "what stands beside two matrices a layer, at any width");
            return with->matrices - alone->matrices;
        };
        expect(extra(card, sp::kControlRows) == 0, "a control to 32 rows is no matrix");
        expect(near(extra(card, sp::kControlRows + 1), ms(control, 33)), "past them it is two");
        sp::CardRates exact = card;
        exact.activations   = ninferno::ActivationMode::Exact;
        expect(near(extra(exact, 32), ms(control, 32)), "two in the exact mode");
        auto& last  = hybrid.target.linears.back();
        last.format = "nvfp4";
        expect(near(extra(card, 32), ms(last, 32)), "two in a format the kernel does not read");
        last   = control;
        last.n = 5;
        expect(near(extra(card, 32), ms(last, 32)), "no control: its rows are not the heads'");
    }
    // A round: the target over the chain's rows, the drafter's passes, the head it reads.
    {
        const sp::StepPrices prices(facts, card);
        const auto mtp3  = prices.terms(config("mtp:3")),
                   joint = prices.terms(config("mtp:3"), {}, 2);
        expect(mtp3 && near(mtp3->matrices,
                            ms(layer, 4) + ms(output, 4) + 3 * (ms(mtp_layer, 1) + ms(output, 1))),
               "MTP drafts token by token: a pass and the head a draft, one row each");
        expect(joint && near(joint->matrices,
                             ms(layer, 8) + ms(output, 8) + 3 * (ms(mtp_layer, 2) + ms(output, 2))),
               "two requests together: twice the rows in every pass");
        expect(near(mtp3->row_work, (4 * 70000 + 3 * 2000) / clocks) &&
                   near(joint->row_work, 2 * mtp3->row_work) &&
                   near(mtp3->recurrent_row, 4 * 1000 / clocks),
               "every pass's weights and the target's recurrent columns, once a row");
        expect(near(mtp3->launches, (4 + 3 * 2) * node), "the drafter's and its head's, a pass");
        expect(near(*prices.round(config("mtp:3")),
                    mtp3->matrices + mtp3->states + sp::kLaunches * mtp3->launches +
                        sp::kRowWork * mtp3->row_work + sp::kRecurrentRow * mtp3->recurrent_row),
               "a round's seconds");
        // By the requests and not by the rows: the fold moves a state in and out once more.
        const double state = 1000 * 128 * 2.0 / card.dram_bytes_per_s;
        expect(near(mtp3->states, 3 * state) && near(joint->states, 6 * state) &&
                   near(prices.terms(config("mtp:1"))->states, 3 * state),
               "a round moves each request's state three times, whatever it drafts");
        auto exact        = card;
        exact.activations = ninferno::ActivationMode::Exact;
        expect(near(sp::StepPrices(facts, exact).terms(config("mtp:3"))->states, 6 * state),
               "in FP32 under exact activations");
        auto dense             = facts;
        dense.target.recurrent = 0;
        expect(sp::StepPrices(dense, card).terms(config("mtp:3"))->states == 0,
               "a model without recurrent layers moves none");
        const auto block = prices.terms(config("dflash:7")),
                   pair  = prices.terms(config("dflash:7"), {}, 2);
        expect(block && near(block->matrices,
                             ms(layer, 8) + ms(output, 8) + ms(block_layer, 16) + ms(output, 7)),
               "DFlash drafts its whole block at once for one request, its head over the drafts");
        expect(pair && near(pair->matrices,
                            ms(layer, 16) + ms(output, 16) + ms(block_layer, 16) + ms(output, 14)),
               "from two requests on it drafts the columns the round verifies");
        // A family that never drafts the whole block (Qwen's): the anchor and the k drafts, however
        // wide the drafter's block is.
        sp::RoundFacts narrow          = facts;
        narrow.drafters["dflash"].rows = 0;
        const sp::StepPrices own(narrow, card);
        const auto three = own.terms(config("dflash:3")), wide = own.terms(config("dflash:15"));
        expect(three &&
                   near(three->matrices,
                        ms(layer, 4) + ms(output, 4) + ms(block_layer, 4) + ms(output, 3)) &&
                   wide &&
                   near(wide->matrices,
                        ms(layer, 16) + ms(output, 16) + ms(block_layer, 16) + ms(output, 15)),
               "a drafter of k + 1 columns, for one request too");
        const auto sides = prices.terms(config("mtp:3"), {}, 2, 2);
        expect(sides && near(sides->matrices, joint->matrices + ms(layer, 12) + ms(output, 12) -
                                                  ms(layer, 8) - ms(output, 8)),
               "side drafts widen the verify alone");
        expect(prices.round(config("mtp:3")) && !prices.round({}) &&
                   !prices.round(config("dflash2:3")) && !prices.terms({}, {}, 1, 1),
               "no round without drafts, nor for a drafter the facts do not hold");
        expect(prices.round(config("mtp:7"), {}, 8) && !prices.round(config("mtp:8"), {}, 8) &&
                   !prices.round(config("mtp:7"), {}, 8, 1),
               "a verify of 64 rows priced, of 72 not");
        expect(near(*prices.round_cost(config("mtp:3"), {}, 2),
                    *prices.round(config("mtp:3"), {}, 2) / *prices.plain(2)),
               "a round's cost: over a plain step of the same requests");
    }
    // The facts of the file that runs beside a record's: its own drafter stays as it holds it, one
    // it does not hold is the record's, over the output head of the file.
    {
        sp::RoundFacts own = facts, record = facts;
        own.drafters.erase("dflash");
        own.head->bytes             = 9000;
        record.target.bytes         = 1;
        record.drafters["mtp"].pass = record.drafters["dflash"].pass;
        record.drafters["mtp"].rows = 2;
        const auto beside           = sp::facts_beside(own, record);
        expect(beside.target == own.target && beside.drafters.size() == 2 &&
                   beside.drafters.at("mtp") == own.drafters.at("mtp"),
               "the file's target and the drafter it holds");
        const auto& given = beside.drafters.at("dflash");
        expect(given.pass == record.drafters.at("dflash").pass && given.rows == 16 &&
                   given.head == own.head && !(given.head == record.drafters.at("dflash").head),
               "the record's other drafter, over the file's own output head");
    }
    // The head over the rows an artifact's proposal head keeps: a GGUF target's converted before in
    // its own format, one stored in NInferno's Q4 so.
    {
        const sp::StepPrices prices(facts, card);
        const sp::ProposalRows own{{{"mtp", 400}}}, q4{{{"mtp", 400}}, true}, all{{{"mtp", 5000}}};
        sp::LinearGroup short_own = output, short_q4 = output;
        short_own.n = short_q4.n = 400;
        short_q4.format          = "conv:q4_g64";
        const auto extra         = [&](const sp::ProposalRows& rows) {
            return prices.terms(config("mtp:1"), rows)->matrices -
                   prices.terms(config("mtp:1"))->matrices;
        };
        expect(near(extra(own), ms(short_own, 1) - ms(output, 1), 1e-6) &&
                   near(extra(q4), ms(short_q4, 1) - ms(output, 1), 1e-6) && extra(all) == 0,
               "the drafter's head over the proposal head's rows");
        asked.clear();
        (void)sp::StepPrices(facts, card).terms(config("mtp:2"), q4);
        const bool in_q4 = std::any_of(asked.begin(), asked.end(), [](const Asked& a) {
            return a.format == "conv:q4_g64" && a.n == 400 && a.rows == 1;
        });
        expect(!in_q4, "a matrix over so many rows is asked once a process");
        expect(extra(sp::ProposalRows{{{"dflash", 400}}}) == 0,
               "another drafter's rows are not its own");
    }
    // A MoE: the experts a call reads are priced as one matrix of them all, over the rows of the
    // tiles they run; a bank without a price, by the bytes it reads at the DRAM's rate.
    {
        // Two matrices an expert.
        const sp::LinearGroup bank{
            .format = "gguf:Q4_K", .n = 512, .k = 64, .count = 512, .expert = true};
        sp::RoundFacts moe       = facts;
        moe.target.expert_bytes  = 1e6;
        moe.target.expert_params = 2e6;
        moe.target.experts       = 256;
        moe.target.experts_used  = 8;
        moe.target.linears.push_back(bank);
        const sp::StepPrices dense(facts, card), prices(moe, card);
        const auto routed = [&](std::int32_t rows, std::int32_t streams) {
            const double read = 256 * sp::moe_read_fraction(moe.target, rows, streams);
            const auto tiles  = sp::moe_expert_tiles(rows * streams * 8 / read);
            const auto below  = std::int64_t(std::bit_floor(std::uint64_t(read)));
            const auto of     = [&](std::int64_t size) {
                sp::LinearGroup all = bank;
                all.n               = bank.n * size;
                all.count           = 2;
                double sum          = 0;
                for (std::int32_t r = 1; r <= sp::kMoeTileRows; ++r) {
                    if (tiles[std::size_t(r)] > 0) { sum += tiles[std::size_t(r)] * ms(all, r); }
                }
                return sum;
            };
            return std::lerp(of(below), of(2 * below), read / double(below) - 1);
        };
        expect(near(prices.terms({})->experts, routed(1, 1)) &&
                   near(prices.terms({})->matrices, dense.terms({})->matrices + routed(1, 1)) &&
                   near(prices.terms({}, {}, 4)->matrices,
                        dense.terms({}, {}, 4)->matrices + routed(1, 4)) &&
                   near(prices.terms(config("mtp:3"), {}, 2)->matrices,
                        dense.terms(config("mtp:3"), {}, 2)->matrices + routed(4, 2)),
               "a MoE's step: the experts its rows read, over the rows of their tiles");
        const auto one = prices.terms({}), round = prices.terms(config("mtp:3"), {}, 2);
        expect(near(one->row_work, (70000 + 2e6 * 8 / 256) / clocks) &&
                   near(one->expert_row, 2e6 * 8 / 256 / clocks) &&
                   near(round->expert_row, 8 * one->expert_row),
               "the work a row: the weights of the experts a token routes to, apart from the rest");
        expect(near(one->launches, dense.terms({})->launches),
               "the experts' launches are in their own price");
        expect(near(*prices.plain(), one->matrices + one->states + sp::kLaunches * one->launches +
                                         sp::kRowWork * one->row_work +
                                         sp::kExpertRow * one->expert_row +
                                         sp::kRecurrentRow * one->recurrent_row),
               "a MoE's plain step in seconds");
        const auto deep   = prices.terms(config("mtp:5")),
                   beside = prices.terms(config("mtp:3"), {}, 1, 2);
        expect(beside && near(beside->expert_row, deep->expert_row) &&
                   beside->experts > prices.terms(config("mtp:3"))->experts &&
                   beside->experts < deep->experts,
               "a side draft decodes as a draft more does and reads fewer experts");
        // A shared expert runs beside the router and the experts (ops/moe/moe.cpp): the longer of
        // the two chains is the layer's, and of the work of both nothing overlaps.
        {
            expect(sp::joint_seconds(5, 2, 3, 1) == 5 && sp::joint_seconds(3, 1, 5, 2) == 5 &&
                       sp::joint_seconds(5, 4, 3, 2) == 6,
                   "two chains beside each other: the longer, or the work of both");
            // A launch of 20 us and a rate past it.
            sp::set_linear_price([](const sp::CardRates&, const sp::LinearGroup& g,
                                    std::int32_t rows) { return 20000 + toy_ns(g, rows); });
            const auto with = [&](std::int64_t rows, sp::MoePart as) {
                sp::RoundFacts more = moe;
                more.target.linears.push_back({.format = "gguf:Q4_K",
                                               .n      = 16,
                                               .k      = 64,
                                               .count  = 1,
                                               .moe    = sp::MoePart::Router});
                more.target.linears.push_back(
                    {.format = "gguf:Q4_K", .n = rows, .k = 64, .count = 2, .moe = as});
                return *sp::StepPrices(more, card).terms(config("mtp:3"));
            };
            const auto apart = with(32, sp::MoePart::None), few = with(32, sp::MoePart::Shared),
                       many = with(4096, sp::MoePart::Shared), far = with(4096, sp::MoePart::None);
            const auto time = [&](std::int64_t rows, std::int32_t of) {
                return (20000 + toy_ns({.n = rows, .k = 64}, of)) * 1e-9;
            };
            expect(apart.beside == 0 && near(few.beside, 2 * time(32, 4)) &&
                       near(few.matrices, apart.matrices - few.beside),
                   "a short shared expert takes no time of the step beside its experts");
            const double chain = time(16, 4) + many.experts;
            expect(near(many.beside, far.matrices - many.matrices) && many.beside > 0 &&
                       many.beside < std::min(chain, 2 * time(4096, 4)),
                   "a long one takes what is left of its work");
        }
        sp::set_linear_price([](const sp::CardRates&, const sp::LinearGroup& g, std::int32_t rows) {
            return g.expert ? 0.0 : toy_ns(g, rows);
        });
        expect(near(prices.terms({}, {}, 4)->experts,
                    1e6 * sp::moe_read_fraction(moe.target, 1, 4) / 100e9),
               "experts of an unpriced bank: their bytes at the DRAM's rate");
        sp::set_linear_price([](const sp::CardRates&, const sp::LinearGroup& g, std::int32_t rows) {
            asked.push_back({g.format, g.n, g.k, rows});
            return toy_ns(g, rows);
        });
    }
    // Gemma 4 26B's NVFP4 experts have kernels of their own: an expert is read once a call, past 16
    // rows at the DRAM's rate, to 16 at what an SM takes in. The same whether a file lists an
    // expert's gate and up apart or as the one matrix that a converted file stores (525).
    for (const bool stored : {false, true}) {
        const auto bank = [](std::int64_t n, std::int64_t k, std::int64_t count) {
            return sp::LinearGroup{
                .format = "nvfp4", .n = n, .k = k, .count = count, .expert = true};
        };
        sp::RoundFacts gemma       = facts;
        gemma.target.expert_bytes  = 1e6;
        gemma.target.expert_params = 2e6;
        gemma.target.experts       = 128;
        gemma.target.experts_used  = 8;
        gemma.target.linears.push_back(stored ? bank(1408, 2816, 128) : bank(704, 2816, 256));
        gemma.target.linears.push_back(bank(2816, 704, 128));
        const sp::StepPrices prices(gemma, card);
        const auto read = [&](std::int32_t rows, double rate) {
            return 1e6 * sp::moe_read_fraction(gemma.target, rows, 4) / rate;
        };
        expect(near(prices.terms(config("mtp:4"), {}, 4)->experts, read(5, 100e9)) &&
                   near(prices.terms(config("mtp:3"), {}, 4)->experts,
                        read(4, std::min(100e9, sp::kGemma4SmallBytes * clocks))),
               std::string("Gemma 4's experts by their bytes, gate and up ") +
                   (stored ? "stored as one" : "apart"));
    }
    // The experts a call reads: a token's for one row, fewer more for each further row of the same
    // request than of another one, never past the layer's.
    {
        const sp::PassFacts moe{.bytes         = 1,
                                .params        = 1,
                                .expert_bytes  = 1,
                                .expert_params = 1,
                                .experts       = 256,
                                .experts_used  = 8};
        const double pick = 8.0 / 256;
        expect(near(sp::moe_read_fraction(moe, 1), pick) &&
                   sp::moe_read_fraction(moe, 2, 1) > pick &&
                   sp::moe_read_fraction(moe, 1, 2) > sp::moe_read_fraction(moe, 2, 1) &&
                   sp::moe_read_fraction(moe, 1, 2) < 2 * pick,
               "a second request's row reads more new experts than a second row of the first");
        double last = 0;
        for (std::int32_t streams = 1; streams <= 4096; streams *= 2) {
            const double read = sp::moe_read_fraction(moe, 1, streams);
            expect(read > last && read < 1 && read <= streams * pick + 1e-12,
                   "more requests read more of the layer's experts, never them all");
            last = read;
        }
        // Drawn evenly, eight rows would read 256 (1 - (31 / 32)^8) = 57 experts.
        expect(256 * sp::moe_read_fraction(moe, 1, 8) > 40 &&
                   256 * sp::moe_read_fraction(moe, 1, 8) < 57,
               "a skewed routing reads fewer experts than an even one");
        expect(sp::moe_read_fraction(moe, 3, 1) == sp::moe_read_fraction(moe, 3),
               "one request: the same");
        expect(sp::moe_read_fraction(sp::PassFacts{.bytes = 1, .params = 1}, 8) == 1.0,
               "a dense pass reads all its weights");
    }
    // The tiles of an expert read: one of one row where a call gives each a single one, no row lost
    // whatever the mean, and a price that grows with it row by row.
    {
        const auto rows_of = [](double mean) {
            const auto tiles = sp::moe_expert_tiles(mean);
            double rows = 0, run = 0;
            for (std::size_t r = 1; r < tiles.size(); ++r) {
                rows += double(r) * tiles[r];
                run += tiles[r];
            }
            return std::pair(rows, run);
        };
        const auto alone = sp::moe_expert_tiles(1);
        expect(alone[1] == 1 && rows_of(1) == std::pair(1.0, 1.0),
               "one row an expert: one tile of it");
        double last = 1;
        for (double mean = 1.1; mean < 40; mean *= 1.1) {
            const auto [rows, run] = rows_of(mean);
            expect(near(rows, mean, 1e-6), "every row of an expert is in one of its tiles");
            expect(run >= last && run < 1 + mean / sp::kMoeTileRows + 0.01,
                   "more rows an expert run as many tiles or more, eight rows in one");
            last = run;
        }
        const auto some = sp::moe_expert_tiles(2.5);
        expect(some[1] > 0.2 && some[2] > 0.2 && some[3] > 0.15 && some[8] > 0,
               "experts of one call get different counts of rows");
    }
    // Nothing to price: a card of unknown rates, facts without matrices, a matrix without a price,
    // no price registered.
    {
        expect(!sp::StepPrices(facts, {}).known() && !sp::StepPrices(facts, {}).plain(),
               "a card of unknown rates");
        sp::RoundFacts bare = facts;
        bare.target.linears.clear();
        expect(!sp::StepPrices(bare, card).known(), "facts that list no matrices");
        bare = facts;
        bare.drafters.at("mtp").pass.linears.clear();
        const sp::StepPrices no_drafter(bare, card);
        expect(no_drafter.plain() && !no_drafter.round(config("mtp:3")),
               "a drafter whose matrices are not listed: a plain step alone");
        asked.clear();
        (void)sp::StepPrices(facts, card).plain();
        expect(asked.empty(), "the prices of a board's matrices are kept");
        sp::set_linear_price([](const sp::CardRates&, const sp::LinearGroup& g, std::int32_t rows) {
            return g.head ? 0.0 : toy_ns(g, rows);
        });
        expect(!sp::StepPrices(facts, card).known(), "a matrix without a price prices no step");
        sp::set_linear_price({});
        expect(!sp::StepPrices(facts, card).known(), "no price registered");
    }
    // The cards' rates, off a key and off the PCI-ID table.
    {
        const auto rtx4070ti = sp::card_rates_of_board(0x2782);
        expect(rtx4070ti.known() && rtx4070ti.compute_capability == 89 && rtx4070ti.sms == 60 &&
                   near(rtx4070ti.clock_hz, 2610e6) && near(rtx4070ti.dram_bytes_per_s, 504e9),
               "an RTX 4070 Ti by its PCI id");
        expect(sp::card_rates_of_board(0x1E04).known() && sp::card_rates_of_board(0x1DBA).known() &&
                   sp::card_rates_of_board(0x2B85).known(),
               "Turing, Volta and Blackwell boards");
        expect(!sp::card_rates_of_board(0x2182).known(), "a GTX 16 board has no kernel's price");
        expect(!sp::card_rates_of_board(0x1234).known() && !sp::card_rates_of_board(0).known() &&
                   !sp::card_rates(89, 0, 0, 0).known(),
               "an unknown board, or no rates");
        sp::GpuKey key;
        key.compute_capability = 89;
        key.sms                = 60;
        key.sm_clock_khz       = 2610000;
        key.dram_gbps          = 504;
        const auto of_key      = sp::card_rates(key);
        expect(of_key.sms == rtx4070ti.sms && of_key.clock_hz == rtx4070ti.clock_hz &&
                   of_key.dram_bytes_per_s == rtx4070ti.dram_bytes_per_s,
               "a key's rates as the board's");
        key.mma_slow = true;
        expect(!sp::card_rates(key).known(), "a key of a board without tensor cores");
    }
    // The published formats a fact names.
    {
        using ninferno::QType;
        expect(sp::format_of_facts("gguf:Q8_0") == QType::Q8_G32_FP16 &&
                   sp::format_of_facts("gguf:F16") == sp::format_of_facts("bf16") &&
                   sp::format_of_facts("conv:q4_g64") == QType::Q4_G64_FP16 &&
                   sp::format_of_facts("conv:q8") == QType::Q8_G32_FP16 &&
                   sp::format_of_facts("fp8") == QType::FP8_E4M3FN_ROW_BF16 &&
                   sp::format_of_facts("gguf:Q4_K").has_value() &&
                   !sp::format_of_facts("gguf:Q9_9"),
               "formats by their names in the facts");
    }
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
        expect(facts.target.recurrent > 0 &&
                   sp::round_facts_json(facts)["target"]["recurrent"] == facts.target.recurrent,
               "a gated delta net's columns among the target's facts");
        // The activations a linear's use records: the head's alone where the facts do not say.
        auto recorded = sp::parse_round_facts(sp::round_facts_json(facts));
        expect(std::all_of(recorded.target.linears.begin(), recorded.target.linears.end(),
                           [](const sp::LinearGroup& g) { return g.a16 == g.head; }),
               "facts that name no activations: the output head keeps BF16");
        for (auto& g : recorded.target.linears) { g.a16 = !g.head; }
        expect(sp::parse_round_facts(sp::round_facts_json(recorded)) == recorded,
               "the recorded activations round-trip");
    }
    {
        // An artifact's rows: its proposal head where a Use binds it to the drafter, MTP its
        // own prefix (drafter_rows), DFlash and DFlash2 all of them (DFlash2's whatever it asked).
        namespace art = ninferno::artifact;
        art::Directory dir;
        for (const char* c : {"text", "mtp", "dflash", "dflash2"}) { dir.components[c] = {}; }
        dir.components["text"].proposal = art::Proposal{
            .indexed = true, .rows = 147456, .drafter_rows = {{"mtp", 57344}, {"dflash2", 65536}}};
        for (const char* c : {"mtp", "dflash", "dflash2"}) {
            dir.uses[{"proposal/head", std::string(c) + "/final_hidden"}] = {};
        }
        expect(sp::artifact_proposal_rows(dir) ==
                   sp::ProposalRows{{{"mtp", 57344}, {"dflash", 147456}, {"dflash2", 147456}}},
               "an artifact's proposal rows: MTP its prefix, DFlash and DFlash2 all");
        // A head without row views (row-scaled FP8 here): MTP reads all its rows.
        art::TensorObject fp8;
        fp8.id     = "head";
        fp8.layout = "row_scale_v1";
        dir.objects.push_back(fp8);
        dir.bindings["proposal/head"].parts.push_back(
            {.object = {.index = 0}, .begin = 0, .end = 1});
        expect(sp::artifact_proposal_rows(dir).of("mtp") == 147456 &&
                   !sp::artifact_proposal_rows(dir).q4,
               "a head with no row views: MTP reads all its rows");
        dir.objects.clear();
        fp8.layout = "row_split_k128_v1";
        fp8.format = "q4_g64_fp16";
        dir.objects.push_back(fp8);
        expect(sp::artifact_proposal_rows(dir).of("mtp") == 57344 &&
                   sp::artifact_proposal_rows(dir).q4,
               "a head stored in Q4 says so");
        dir.bindings.clear();
        dir.objects.clear();
        dir.uses.erase({"proposal/head", "mtp/final_hidden"});
        expect(sp::artifact_proposal_rows(dir).of("mtp") == 0,
               "a head not bound to MTP: its full head");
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
        dir.components["text"].config                = {{"model_type", "qwen3_5_moe_text"},
                                                        {"moe", {{"num_experts", 4}, {"num_experts_per_tok", 2}}}};
        dir.components["mtp"].target  = "text";
        dir.objects                                  = {tensor("q", {8, 16}, "q8_g32_fp16", 128),
                                                        tensor("experts", {32, 16}, "ggml_q4_k", 512),
                                                        tensor("head", {32, 16}, "ggml_q6_k", 256),
                                                        tensor("mtp_q", {8, 16}, "q8_g32_fp16", 64),
                                                        tensor("gdn_out", {4, 24}, "q8_g32_fp16", 96),
                                                        tensor("gdn_in", {12, 24}, "ggml_q5_k", 144),
                                                        tensor("attention", {12, 24}, "ggml_q3_k", 144),
                                                        tensor("swiglu", {12, 16}, "ggml_iq4_xs", 96),
                                                        tensor("rates", {8, 24}, "ggml_iq3_s", 72),
                                                        tensor("shared_score", {1, 24}, "bf16", 48),
                                                        tensor("shared", {12, 16}, "ggml_q8_0", 204),
                                                        tensor("router", {4, 24}, "bf16", 192),
                                                        tensor("mix_down", {4, 12}, "ggml_q5_0", 33),
                                                        tensor("mix_up", {12, 4}, "ggml_q5_0", 33)};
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
        dir.bindings["text/layers/1/gdn/output"]             = whole(4);
        dir.uses[{"text/layers/1/gdn/output", "text/gated"}] = {
            .parameter = "text/layers/1/gdn/output", .input = "text/gated"};
        // Slices of one object: a gated delta net's three of one published matrix, a gated
        // attention's queries and gates of another with its keys between them, and a SwiGLU's two,
        // published apart.
        const auto sliced = [&](std::size_t object, std::uint64_t elements,
                                const std::vector<std::string>& parameters) {
            for (std::uint64_t i = 0; i < parameters.size(); ++i) {
                art::Binding b;
                b.parts.push_back({.object = {.index = object},
                                   .begin  = i * elements,
                                   .end    = (i + 1) * elements});
                dir.bindings[parameters[i]]         = b;
                dir.uses[{parameters[i], "text/x"}] = {.parameter = parameters[i],
                                                       .input     = "text/x"};
            }
        };
        sliced(5, 96,
               {"text/layers/1/gdn/query", "text/layers/1/gdn/key", "text/layers/1/gdn/value"});
        sliced(6, 96,
               {"text/layers/0/attention/query", "text/layers/0/attention/key",
                "text/layers/0/attention/gate"});
        sliced(7, 96, {"text/layers/0/mlp/gate", "text/layers/0/mlp/up"});
        sliced(8, 96, {"text/layers/1/gdn/a_projection", "text/layers/1/gdn/b_projection"});
        sliced(9, 24, {"text/layers/0/moe/shared_score"});
        sliced(10, 96, {"text/layers/0/moe/shared/gate", "text/layers/0/moe/shared/up"});
        sliced(11, 96, {"text/layers/0/moe/router"});
        sliced(12, 48, {"text/layers/0/hc_ffn/down_inject"});
        sliced(13, 48, {"text/layers/0/hc_ffn/up"});
        dir.bindings["mtp/layers/0/q"]               = whole(3);
        dir.uses[{"mtp/layers/0/q", "mtp/x"}] = {.parameter = "mtp/layers/0/q", .input = "mtp/x"};

        art::Directory dflash;
        dflash.components["text"].config           = {{"model_type", "dflash"}, {"block_size", 8}};
        dflash.objects                             = {tensor("d_q", {10, 10}, "q8_g32_fp16", 100),
                                                      tensor("d_o", {10, 6}, "q8_g32_fp16", 60),
                                                      tensor("d_f", {6, 10}, "q4_g64_fp16", 30)};
        dflash.bindings["text/layers/0/q"]         = whole(0);
        dflash.uses[{"text/layers/0/q", "text/x"}] = {.parameter = "text/layers/0/q",
                                                      .input     = "text/x"};
        // Published at 16 bits, both record so.
        for (const std::size_t i : {std::size_t(1), std::size_t(2)}) {
            const std::string p        = "text/layers/0/" + std::string(i == 1 ? "o" : "f");
            dflash.bindings[p]         = whole(i);
            dflash.uses[{p, "text/x"}] = {.parameter         = p,
                                          .input             = "text/x",
                                          .activation_policy = art::ActivationPolicy::A16Only};
        }
        const art::Directory* separate[]           = {&dflash};

        const auto facts = sp::artifact_round_facts(dir, separate);
        expect(facts.has_value(), "an artifact's round facts read");
        if (facts) {
            const sp::PassFacts& t = facts->target;
            expect(t.bytes == 1446 && t.params == 2104 && t.recurrent == 24 &&
                       t.expert_bytes == 512 && t.expert_params == 512 && t.experts == 4 &&
                       t.experts_used == 2,
                   "the target: its matrices once, the head in, a recurrent layer's columns, the "
                   "experts apart by the config");
            // The matrices are the published ones, as the registry's facts list them: a start
            // priced a plain step of Qwen3.8 27B at 19.3 ms by its slices, 17.7 by its matrices.
            const auto held = [](const sp::PassFacts& pass, const char* format) {
                std::vector<std::pair<std::int64_t, int>> rows; // rows, matrices
                for (const auto& g : pass.linears) {
                    if (!g.expert && g.format == format) { rows.emplace_back(g.n, g.count); }
                }
                std::sort(rows.begin(), rows.end());
                return rows;
            };
            using Rows = std::vector<std::pair<std::int64_t, int>>;
            expect(held(t, "gguf:Q5_K") == Rows{{12, 1}},
                   "a gated delta net's queries, keys and values are one matrix");
            expect(held(t, "gguf:Q3_K") == Rows{{4, 1}, {8, 1}},
                   "a gated attention's queries and gates are one matrix, its keys another");
            expect(held(t, "gguf:IQ4_XS") == Rows{{6, 2}}, "a SwiGLU's two matrices are two");
            expect(held(t, "gguf:IQ3_S") == Rows{{4, 2}}, "a delta net's two rates are two");
            // A looped core (Inkling 2): a pass runs layer 0 three times, layer 1 once (#2700).
            art::Directory looped                           = dir;
            looped.components["text"].config["loop_config"] = {
                {"core_start", 0}, {"core_end", 1}, {"num_passes", 3}};
            const auto again = sp::artifact_round_facts(looped, separate);
            expect(again && again->target.expert_runs == 3 && t.expert_runs == 1 &&
                       again->target.expert_bytes == t.expert_bytes &&
                       held(again->target, "gguf:IQ4_XS") == Rows{{6, 6}} &&
                       held(again->target, "gguf:Q5_K") == Rows{{12, 1}} &&
                       again->target.bytes > t.bytes && again->head == facts->head &&
                       again->drafters == facts->drafters,
                   "a looped layer's matrices count once a run, its experts are stored once");
            expect(held(t, "bf16") == Rows{{4, 1}},
                   "the one row that scores a shared expert is a vector");
            const auto parts = [](const sp::PassFacts& pass, sp::MoePart part) {
                std::int64_t rows = 0;
                for (const auto& g : pass.linears) { rows += g.moe == part ? g.n * g.count : 0; }
                return rows;
            };
            expect(parts(t, sp::MoePart::Router) == 4 && parts(t, sp::MoePart::Shared) == 12,
                   "a layer's router and its shared expert are known by their names");
            const auto side = [&](sp::MixPart part) {
                std::int64_t rows = 0;
                for (const auto& g : t.linears) { rows += g.mix == part ? g.n * g.count : 0; }
                return rows;
            };
            expect(side(sp::MixPart::Down) == 4 && side(sp::MixPart::Up) == 12,
                   "a hyper-connection mix's two matrices are known by their names");
            auto other                                    = dir;
            other.components["text"].config["model_type"] = "qwen4_moe_text";
            const auto qwen4 = sp::artifact_round_facts(other, separate);
            expect(qwen4 && held(qwen4->target, "gguf:IQ3_S") == Rows{{8, 1}},
                   "Qwen4 publishes the two rates as one matrix");
            other.components["text"].config["model_type"] = "moe_decoder";
            const auto apart = sp::artifact_round_facts(other, separate);
            expect(apart && held(apart->target, "gguf:Q3_K") == Rows{{4, 3}},
                   "another family publishes the queries and the gates apart");
            expect(apart && apart->drafters.at("dflash").rows == 8,
                   "a family that drafts the whole block for one request: the drafter's block");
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
            expect(df != facts->drafters.end() && df->second.pass.bytes == 190 &&
                       df->second.rows == 0 && !df->second.per_draft && df->second.head &&
                       df->second.head->bytes == 256,
                   "a separate DFlash drafter: the round's columns, the target's head");
            // The engine gives a drafter's Q8 projections eight-bit activations whatever their uses
            // record (ops::drafter_linear_policy), and its Q4 ones none.
            expect(df != facts->drafters.end() && df->second.pass.linears.size() == 3 &&
                       std::all_of(df->second.pass.linears.begin(), df->second.pass.linears.end(),
                                   [](const sp::LinearGroup& g) {
                                       return g.a16 == (g.format == "q4_g64_fp16");
                                   }),
                   "a drafter's matrices keep BF16 activations where the engine does");
        }
        // A DFlash2 drafter of its own: the same model type, its architecture tells. A profile that
        // drafts with it found no facts under "dflash", and its server decoded plainly from two
        // requests on (Muse Glimmer 1.5).
        dflash.components["text"].config["architectures"] = art::Json::array({"DFlash2DraftModel"});
        const auto two                                    = sp::artifact_round_facts(dir, separate);
        expect(two && two->drafters.contains("dflash2") && !two->drafters.contains("dflash") &&
                   facts && two->drafters.at("dflash2") == facts->drafters.at("dflash"),
               "a separate DFlash2 drafter is no DFlash one");
        // No target to read: nothing.
        art::Directory empty;
        expect(!sp::artifact_round_facts(empty).has_value(), "no target component: no facts");
    }
    // The matrices a start counts off its file are those the registry's facts list for the same
    // weights (tests/fixtures/round_cost/artifacts.json): a plan is priced by the one, the server
    // by the other.
    {
        namespace art = ninferno::artifact;
        std::ifstream in(std::string(NINFERNO_SOURCE_DIR) +
                         "/tests/fixtures/round_cost/artifacts.json");
        const auto fixture   = nlohmann::json::parse(in);
        const auto directory = [](const nlohmann::json& row) {
            art::Directory dir;
            for (const auto& [name, c] : row.at("components").items()) {
                dir.components[name].config = c.at("config");
                if (c.contains("target")) { dir.components[name].target = c.at("target"); }
            }
            for (const auto& stored : row.at("tensors")) {
                art::TensorObject tensor;
                tensor.format = stored.at(0);
                tensor.shape  = stored.at(1).get<art::Shape>();
                tensor.bytes  = stored.at(2);
                dir.objects.push_back(tensor);
            }
            for (const auto& use : row.at("uses")) {
                const auto parameter = use.at(0).get<std::string>(),
                           input     = use.at(1).get<std::string>();
                art::Binding binding;
                for (const auto& part : use.at(3)) {
                    binding.whole_object = part.size() == 1;
                    binding.parts.push_back({.object = {.index = part.at(0).get<std::size_t>()}});
                    if (binding.whole_object) { continue; }
                    binding.parts.back().begin = part.at(1);
                    binding.parts.back().end   = part.at(2);
                }
                dir.bindings[parameter]      = std::move(binding);
                dir.uses[{parameter, input}] = {
                    .parameter         = parameter,
                    .input             = input,
                    .activation_policy = use.at(2) == 1 ? art::ActivationPolicy::A16Only
                                                        : art::ActivationPolicy::AllowA8};
            }
            return dir;
        };
        // How many of each: format, rows, columns, a head. The routed experts are not in the file.
        using Matrix       = std::tuple<int, std::int64_t, std::int64_t, bool>;
        const auto counted = [](const sp::PassFacts& pass) {
            std::map<Matrix, int> out;
            for (const auto& g : pass.linears) {
                const auto format = sp::format_of_facts(g.format);
                if (!g.expert) { out[{format ? int(*format) : -1, g.n, g.k, g.head}] += g.count; }
            }
            return out;
        };
        const auto same = [&](const sp::PassFacts& own, const sp::PassFacts& listed,
                              const std::string& what) {
            auto a = counted(own), b = counted(listed);
            std::string differ;
            for (const auto& [matrix, n] : a) { b[matrix] -= n; }
            for (const auto& [m, n] : b) {
                if (n == 0) { continue; }
                differ += " " + std::to_string(-n) + " of " + std::to_string(std::get<1>(m)) + "x" +
                          std::to_string(std::get<2>(m)) + " in format " +
                          std::to_string(std::get<0>(m));
            }
            expect(!a.empty() && differ.empty(),
                   what + ": the start's matrices are the registry's:" + differ);
            expect(own.recurrent == listed.recurrent, what + ": the recurrent columns");
        };
        for (const auto& row : fixture.at("rows")) {
            const auto dir = directory(row);
            std::vector<art::Directory> own;
            for (const auto& d : row.value("drafters", nlohmann::json::array())) {
                own.push_back(directory(d));
            }
            std::vector<const art::Directory*> separate;
            for (const auto& d : own) { separate.push_back(&d); }
            const auto facts = sp::artifact_round_facts(dir, separate);
            const auto name  = row.at("repo").get<std::string>() + "@" +
                              row.at("commit").get<std::string>(),
                       quant               = " " + row.at("quant").get<std::string>();
            const sp::MeasuredPair* record = nullptr;
            for (const auto& p : sp::Registry::builtin().pairs()) {
                if (p.round_facts && p.target_repo.starts_with(name) &&
                    p.target_repo.ends_with(quant) &&
                    (record == nullptr ||
                     p.round_facts->drafters.size() > record->round_facts->drafters.size())) {
                    record = &p;
                }
            }
            expect(facts && record != nullptr, name + quant + ": its facts and a record of it");
            if (!facts || record == nullptr) { continue; }
            same(facts->target, record->round_facts->target, name + quant);
            for (const auto& [mode, listed] : record->round_facts->drafters) {
                const auto at = facts->drafters.find(mode);
                expect(at != facts->drafters.end(), name + quant + ": its " + mode + " drafter");
                if (at == facts->drafters.end()) { continue; }
                same(at->second.pass, listed.pass, name + quant + " " + mode);
                expect(at->second.rows == listed.rows && at->second.per_draft == listed.per_draft &&
                           at->second.head.has_value() == listed.head.has_value(),
                       name + quant + " " + mode + ": the rows and the head it reads");
            }
        }
    }
    std::cout << "spec round cost: " << (failures == 0 ? "PASS" : "FAILED") << '\n';
    return failures == 0 ? 0 : 1;
}
