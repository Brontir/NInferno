#include "spec/round_cost.h"

#include "core/generation.h"
#include "core/machine_facts.h"
#include "spec/profile.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninferno::spec {

namespace {

using Json = nlohmann::json;

// Q4_G64_FP16: 4-bit codes and a binary16 scale a 64 values (convert stored_bits).
constexpr double kProposalQ4BitsPerValue = 4.25;

Json pass_json(const PassFacts& p) {
    Json out{{"bytes", p.bytes}, {"params", p.params}};
    if (p.experts > 0) {
        out["expert_bytes"]  = p.expert_bytes;
        out["expert_params"] = p.expert_params;
        out["experts"]       = p.experts;
        out["experts_used"]  = p.experts_used;
    }
    if (!p.linears.empty()) {
        Json groups = Json::array();
        for (const auto& g : p.linears) {
            groups.push_back(Json{{"format", g.format}, {"n", g.n}, {"k", g.k}, {"count", g.count},
                                  {"head", g.head}, {"expert", g.expert}});
        }
        out["linears"] = std::move(groups);
    }
    return out;
}

PassFacts parse_pass(const Json& doc) {
    PassFacts p;
    p.bytes         = doc.at("bytes").get<double>();
    p.params        = doc.at("params").get<double>();
    p.expert_bytes  = doc.value("expert_bytes", 0.0);
    p.expert_params = doc.value("expert_params", 0.0);
    p.experts       = doc.value("experts", 0);
    p.experts_used  = doc.value("experts_used", 0);
    if (p.bytes <= 0 || p.params <= 0 || p.expert_bytes < 0 || p.expert_params < 0 ||
        p.experts < 0 || p.experts_used < 0 || p.experts_used > p.experts ||
        (p.experts > 0 && p.experts_used == 0) ||
        ((p.experts > 0) != (p.expert_bytes > 0))) {
        throw std::runtime_error("round facts: a pass's bytes, parameters or experts are malformed");
    }
    if (const auto groups = doc.find("linears"); groups != doc.end()) {
        for (const auto& g : *groups) {
            LinearGroup l;
            l.format = g.at("format").get<std::string>();
            l.n      = g.at("n").get<std::int64_t>();
            l.k      = g.at("k").get<std::int64_t>();
            l.count  = g.at("count").get<std::int32_t>();
            l.head   = g.value("head", false);
            l.expert = g.value("expert", false);
            if (l.format.empty() || l.n < 1 || l.k < 1 || l.count < 1) {
                throw std::runtime_error("round facts: a linear's format, rows, columns or count are malformed");
            }
            p.linears.push_back(std::move(l));
        }
    }
    return p;
}

// The law below (bytes + kappa x operations) of a pass over `rows` rows of each of `streams`
// requests decoded together. With `tiles`, a pass of more than kPricedVerifyRows rows computes its
// dense operations at verify_tile_rows (a joint verify); its routed experts' by their rows.
double law_cost(const PassFacts& p, std::int32_t rows, double kappa, std::int32_t streams,
                bool tiles) {
    const double active = p.experts > 0 ? double(p.experts_used) / double(p.experts) : 1.0;
    const double bytes  = p.bytes + p.expert_bytes * moe_read_fraction(p, rows, streams);
    if (!tiles || rows * streams <= kPricedVerifyRows) {
        const double ops =
            2.0 * double(rows) * double(streams) * (p.params + p.expert_params * active);
        return bytes + kappa * ops;
    }
    const double dense   = 2.0 * double(verify_tile_rows(rows * streams)) * p.params;
    const double experts = 2.0 * double(rows) * double(streams) * p.expert_params * active;
    return bytes + kappa * (dense + experts);
}

// What analyzed_cost gives: the pass's price, or none (the law's: nothing it prices, or linears
// holding more than the pass), `refused` where it prices a linear at one row but not at the
// pass's rows (past the widths it answers: the round it is in takes the law, round_price).
struct Analyzed {
    std::optional<double> cost;
    bool refused = false;
};

// The pass with its dense linears shaped by `linear_ns` (LinearCostFn, #1350): each priced linear
// at its one-row law price (stored bytes + kappa x 2 n k, times its count) x ns(rows x streams) /
// ns(1); the rest of the pass (its other bytes and parameters, the head's and the experts'
// linears, and the linears no format or no price at one row names) by the law, with `tiles` as
// law_cost takes it.
Analyzed analyzed_cost(const PassFacts& p, std::int32_t rows, double kappa, std::int32_t streams,
                       bool tiles, const LinearCostFn& linear_ns) {
    const std::int64_t wide = std::int64_t(rows) * std::int64_t(streams);
    if (wide < 1 || wide > std::numeric_limits<std::int32_t>::max()) { return {}; }
    const auto tokens   = std::int32_t(wide);
    double linear_bytes = 0, linear_params = 0, linears = 0;
    bool priced = false;
    for (const LinearGroup& g : p.linears) {
        if (g.head || g.expert) { continue; }
        const auto format = linear_format(g.format);
        if (!format) { continue; }
        const auto one = linear_ns(g, 1);
        if (!one || !(*one > 0)) { continue; } // no price on this card at any width: the law's
        const auto at = tokens == 1 ? one : linear_ns(g, tokens);
        if (!at || !(*at > 0)) { return {.cost = std::nullopt, .refused = true}; }
        const double params = double(g.n) * double(g.k) * double(g.count);
        const double bytes  = params * stored_bits(*format) / 8.0;
        linear_bytes += bytes;
        linear_params += params;
        linears += (bytes + kappa * 2.0 * params) * (*at / *one);
        priced = true;
    }
    if (!priced || linear_bytes > p.bytes || linear_params > p.params) { return {}; }
    PassFacts rest = p;
    rest.bytes -= linear_bytes;
    rest.params -= linear_params;
    return {.cost = law_cost(rest, rows, kappa, streams, tiles) + linears};
}

// A pass over `rows` rows of each of `streams` requests: analyzed_cost where `linear_ns` prices
// it, else the law; `refused` set where analyzed_cost refused it.
double pass_cost(const PassFacts& p, std::int32_t rows, double kappa, std::int32_t streams = 1,
                 bool tiles = false, const LinearCostFn* linear_ns = nullptr,
                 bool* refused = nullptr) {
    if (linear_ns != nullptr && *linear_ns) {
        const Analyzed a = analyzed_cost(p, rows, kappa, streams, tiles, *linear_ns);
        if (a.cost) { return *a.cost; }
        if (a.refused && refused != nullptr) { *refused = true; }
    }
    return law_cost(p, rows, kappa, streams, tiles);
}

// A head's facts over `rows` of its rows (0: all), as the converter stores a proposal head
// (convert/checks.cpp add_official_proposal, planned_proposal_bytes): a GGUF target's rows in its
// head's own format (its bytes' share; measured, RTX 4070 Ti: the Q6_K rows' GEMV 1038.5 / 405.7 us
// at 147,456 / 57,344 rows, 94 % of the DRAM rate both), a checkpoint's gathered rows re-encoded
// Q4_G64_FP16 (4.25 bits a value). Unchanged when its facts list no head linear, or `rows` covers
// them.
PassFacts head_over_rows(const PassFacts& head, std::uint64_t rows) {
    std::int64_t all = 0;
    bool gguf        = true;
    for (const auto& g : head.linears) {
        if (!g.head) { continue; }
        all += g.n;
        gguf = gguf && g.format.starts_with("gguf:");
    }
    if (rows == 0 || all <= 0 || rows >= std::uint64_t(all)) { return head; }
    const double share = double(rows) / double(all);
    PassFacts out      = head;
    out.params *= share;
    out.bytes = gguf ? head.bytes * share : out.params * kProposalQ4BitsPerValue / 8;
    for (auto& g : out.linears) {
        if (!g.head) { continue; }
        g.n = std::max<std::int64_t>(1, std::int64_t(std::llround(double(g.n) * share)));
        if (!gguf) { g.format = "conv:q4_g64"; }
    }
    return out;
}

CardRates rates(int major, int minor, int sms, double clock_hz, double dram_bytes_per_s,
                bool mma_slow = false) {
    CardRates out;
    if (major <= 0 || sms <= 0 || clock_hz <= 0 || dram_bytes_per_s <= 0) { return out; }
    out.mma_tiles             = (major > 7 || (major == 7 && minor >= 5)) && !mma_slow;
    const GenerationRow& row = generation_row(major, minor);
    const double per_sm_clock = row.s8 > 0 ? row.s8 : kDp4aOpsPerSmClock;
    out.dram_bytes_per_s      = dram_bytes_per_s;
    out.int8_ops_per_s        = per_sm_clock * double(sms) * clock_hz;
    // A lent row's measured small-T efficiency and launch time are another generation's: none here
    // (#300), the round's cost then without them.
    out.generation            = generation_known(major, minor) ? row.name : "";
    for (const auto& e : kSmallTEta) {
        if (e.generation == out.generation) {
            out.eta       = e.eta;
            out.eta_cards = e.cards;
        }
    }
    out.launch_seconds = launch_node_seconds(out.generation);
    for (const auto& l : kLaunchTime) {
        if (l.generation == out.generation) { out.eta_dram = l.eta_dram; }
    }
    return out;
}

} // namespace

std::optional<QType> linear_format(std::string_view format) {
    std::optional<QType> q;
    if (format == "conv:q8") {
        q = QType::Q8_G32_FP16;
    } else if (format == "conv:q4_g64") {
        q = QType::Q4_G64_FP16;
    } else if (format == "f16") {
        q = QType::BF16;
    } else if (format.starts_with("gguf:")) {
        std::string type(format.substr(5));
        for (auto& c : type) { c = char(std::tolower(static_cast<unsigned char>(c))); }
        q = type == "q8_0"                    ? std::optional<QType>(QType::Q8_G32_FP16)
            : type == "f16" || type == "bf16" ? std::optional<QType>(QType::BF16)
                                              : find_format("ggml_" + type);
    } else {
        q = find_format(format);
    }
    if (q && (*q == QType::FP32 || *q == QType::INT32)) { return std::nullopt; }
    return q;
}

nlohmann::json round_facts_json(const RoundFacts& facts) {
    Json drafters = Json::object();
    for (const auto& [mode, d] : facts.drafters) {
        Json j         = pass_json(d.pass);
        j["rows"]      = d.rows;
        j["per_draft"] = d.per_draft;
        if (d.head) { j["head"] = pass_json(*d.head); }
        drafters[mode] = std::move(j);
    }
    return Json{{"target", pass_json(facts.target)}, {"drafters", std::move(drafters)}};
}

RoundFacts parse_round_facts(const nlohmann::json& doc) {
    RoundFacts out;
    try {
        out.target = parse_pass(doc.at("target"));
        for (const auto& [mode, d] : doc.at("drafters").items()) {
            if (mode != "mtp" && mode != "dflash" && mode != "dflash2") { continue; }
            DraftFacts f;
            f.pass      = parse_pass(d);
            f.rows      = d.at("rows").get<std::int32_t>();
            f.per_draft = d.at("per_draft").get<bool>();
            if (const auto h = d.find("head"); h != d.end()) { f.head = parse_pass(*h); }
            if (f.rows < 1) { throw std::runtime_error("round facts: a drafter's rows below 1"); }
            out.drafters[mode] = f;
        }
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("round facts: ") + error.what());
    }
    return out;
}

double moe_read_fraction(const PassFacts& pass, std::int32_t rows) noexcept {
    if (pass.experts <= 0) { return 1.0; }
    const double pick  = double(pass.experts_used) / double(pass.experts);
    const double apart = 1.0 - std::pow(1.0 - pick, double(rows));
    return pick + kMoeRoutedShare * (apart - pick);
}

double moe_read_fraction(const PassFacts& pass, std::int32_t rows, std::int32_t streams) noexcept {
    const double one = moe_read_fraction(pass, rows);
    return streams <= 1 ? one : 1.0 - std::pow(1.0 - one, double(streams));
}

CardRates card_rates(int compute_capability, int sms, int sm_clock_khz, double dram_gbps,
                     bool mma_slow) {
    return rates(compute_capability / 10, compute_capability % 10, sms, sm_clock_khz * 1e3,
                 dram_gbps * 1e9, mma_slow);
}

CardRates card_rates(const GpuKey& gpu) {
    return card_rates(gpu.compute_capability, gpu.sms, gpu.sm_clock_khz, gpu.dram_gbps,
                      gpu.mma_slow);
}

CardRates card_rates_of_board(std::uint32_t pci_device_id) {
    const GpuFactsRow* row = pci_device_id != 0 ? find_gpu_facts(pci_device_id) : nullptr;
    if (row == nullptr) { return {}; }
    return rates(row->major, row->minor, row->sms, row->boost_mhz * 1e6,
                 row->bus_bits / 8.0 * row->gbps * 1e9, row->mma_slow);
}

namespace {

// `linear_ns` (empty: the law alone) shapes every pass's dense linears it prices: the plain
// step's, the verify's and the drafter's (pass_cost); the head's pass is its head linears, the
// law's. Where it refuses the target's plain step or verify (past the widths it answers), the
// whole round is the law's, and `refused` says so: a plain step shaped by it under a verify by the
// law would price the round's two large terms by two shapes (#1350: on GA106, which it answers to
// T 8, a 12-row verify by the law over a 3-row plain step flat in its rows priced the 9B's DFlash
// below plain from 7 streams). A drafter's pass it refuses is the law's alone: an addend of its
// own, both prices agreeing at one row (the DFlash block's 16 rows at one stream, past T 8 on most
// chips, would otherwise leave every DFlash round there to the law).
std::optional<double> round_price(const RoundFacts& facts, const SpecConfig& config, double kappa,
                                  const ProposalRows& head_rows, double launch_bytes,
                                  const RoundLaunches& launches, std::int32_t streams, bool tiles,
                                  const LinearCostFn& linear_ns, bool* refused = nullptr) {
    if (!config.enabled() || config.k < 1 || streams < 1) { return std::nullopt; }
    const std::string mode = mode_name(config.mode);
    const auto d           = facts.drafters.find(mode);
    if (d == facts.drafters.end()) { return std::nullopt; }
    const DraftFacts& draft_facts = d->second;
    const LinearCostFn* priced    = linear_ns ? &linear_ns : nullptr;
    bool refusal                  = false;
    const double plain = pass_cost(facts.target, 1, kappa, streams, false, priced, &refusal);
    const double verify =
        pass_cost(facts.target, config.k + 1, kappa, streams, tiles, priced, &refusal);
    const double passes           = draft_facts.per_draft ? double(config.k) : 1.0;
    double head                   = 0;
    if (draft_facts.head) {
        const PassFacts read = head_over_rows(*draft_facts.head, head_rows.of(mode));
        head = draft_facts.per_draft ? passes * pass_cost(read, draft_facts.rows, kappa, streams)
                                     : pass_cost(read, config.k, kappa, streams);
    }
    // A drafter that drafts a block at once (DFlash) runs its whole block for one row, and from two
    // rows on only the anchor and the k drafts the round verifies (the engine's default width:
    // program::dflash_draft_width, k + 1 columns a row, at most the block; #1337). A width a load
    // bound or --dflash-draft-width forces is not priced: the default's is.
    const std::int32_t draft_rows = !draft_facts.per_draft && streams >= 2
                                        ? std::min(draft_facts.rows, config.k + 1)
                                        : draft_facts.rows;
    const double draft =
        passes * pass_cost(draft_facts.pass, draft_rows, kappa, streams, false, priced) + head;
    if (refusal) {
        if (refused != nullptr) { *refused = true; }
        return round_price(facts, config, kappa, head_rows, launch_bytes, launches, streams, tiles,
                           {});
    }
    if (launch_bytes > 0 && launches.known()) {
        return (verify + draft + launch_bytes * launches.round) / (plain + launch_bytes * launches.step);
    }
    return (verify + draft) / plain;
}

} // namespace

std::optional<double> round_cost(const RoundFacts& facts, const SpecConfig& config, double kappa,
                                 const ProposalRows& head_rows, double launch_bytes,
                                 const RoundLaunches& launches, std::int32_t streams,
                                 const LinearCostFn& linear_ns) {
    return round_price(facts, config, kappa, head_rows, launch_bytes, launches, streams, false,
                       linear_ns);
}

std::int32_t verify_tile_rows(std::int32_t rows) noexcept {
    if (rows <= kPricedVerifyRows) { return std::max<std::int32_t>(rows, 0); }
    if (rows > kVerifyColumnRows) { return 0; }
    return kVerifyTokenTile * ((rows + kVerifyTokenTile - 1) / kVerifyTokenTile);
}

namespace {

std::optional<double> joint_price(const RoundFacts& facts, const SpecConfig& config, double kappa,
                                  const ProposalRows& head_rows, double launch_bytes,
                                  const RoundLaunches& launches, std::int32_t streams,
                                  bool mma_tiles, const LinearCostFn& linear_ns, bool* refused) {
    const std::int64_t rows = std::int64_t(streams) * (std::int64_t(config.k) + 1);
    if (!config.enabled() || streams < 1 || rows > kVerifyColumnRows ||
        (!mma_tiles && rows > kPricedVerifyRows)) {
        return std::nullopt;
    }
    return round_price(facts, config, kappa, head_rows, launch_bytes, launches, streams, true,
                       linear_ns, refused);
}

} // namespace

std::optional<double> joint_round_cost(const RoundFacts& facts, const SpecConfig& config,
                                       double kappa, const ProposalRows& head_rows,
                                       double launch_bytes, const RoundLaunches& launches,
                                       std::int32_t streams, bool mma_tiles,
                                       const LinearCostFn& linear_ns) {
    return joint_price(facts, config, kappa, head_rows, launch_bytes, launches, streams, mma_tiles,
                       linear_ns, nullptr);
}

std::optional<JointRounds> joint_rounds(const RoundFacts& facts, const SpecConfig& config,
                                        double kappa, const ProposalRows& head_rows,
                                        double launch_bytes, const RoundLaunches& launches,
                                        std::int32_t streams, bool mma_tiles,
                                        const LinearCostFn& linear_ns) {
    bool refused = false;
    auto one   = joint_price(facts, config, kappa, head_rows, launch_bytes, launches, 1, mma_tiles,
                             linear_ns, &refused);
    auto joint = joint_price(facts, config, kappa, head_rows, launch_bytes, launches, streams,
                             mma_tiles, linear_ns, &refused);
    if (refused) {
        one = joint_price(facts, config, kappa, head_rows, launch_bytes, launches, 1, mma_tiles, {},
                          nullptr);
        joint = joint_price(facts, config, kappa, head_rows, launch_bytes, launches, streams,
                            mma_tiles, {}, nullptr);
    }
    if (!one || !joint) { return std::nullopt; }
    return JointRounds{.one = *one, .joint = *joint};
}

double plain_step_cost(const RoundFacts& facts, double kappa, std::int32_t streams,
                       const LinearCostFn& linear_ns) {
    return pass_cost(facts.target, 1, kappa, streams, false, linear_ns ? &linear_ns : nullptr);
}

std::optional<double> load_gain(const RoundFacts& facts, const SpecConfig& config, double kappa,
                                double speedup, std::int32_t streams, const ProposalRows& head_rows,
                                double launch_bytes, const RoundLaunches& launches, bool mma_tiles,
                                const LinearCostFn& linear_ns) {
    if (streams < 1 || speedup <= 0) { return std::nullopt; }
    if (streams == 1) { return speedup; }
    // A drafter's joint pass past kPricedVerifyRows on a card without mma.sync tiles runs a route
    // nobody priced (DECISIONS 107: the block is priced at its rows only where the tiles are).
    // (the rows it runs a stream: round_price's draft_rows, k + 1 for DFlash from two streams).
    const auto d = facts.drafters.find(mode_name(config.mode));
    if (!mma_tiles && d != facts.drafters.end()) {
        const std::int32_t rows =
            d->second.per_draft ? d->second.rows : std::min(d->second.rows, config.k + 1);
        if (streams * rows > std::max(kPricedVerifyRows, d->second.rows)) { return std::nullopt; }
    }
    const auto rounds = joint_rounds(facts, config, kappa, head_rows, launch_bytes, launches,
                                     streams, mma_tiles, linear_ns);
    if (!rounds || rounds->one <= 0 || rounds->joint <= 0) { return std::nullopt; }
    return speedup * rounds->one / rounds->joint;
}

} // namespace ninferno::spec
