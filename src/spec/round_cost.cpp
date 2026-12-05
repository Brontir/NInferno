#include "spec/round_cost.h"

#include "core/generation.h"
#include "core/machine_facts.h"
#include "spec/profile.h"

#include <algorithm>
#include <cmath>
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

// A pass over `rows` rows of each of `streams` requests decoded together. With `tiles`, a pass of
// more than kPricedVerifyRows rows computes its dense operations at verify_tile_rows (a joint
// verify); its routed experts' by their rows.
double pass_cost(const PassFacts& p, std::int32_t rows, double kappa, std::int32_t streams = 1,
                 bool tiles = false) {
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
    // The rows were fitted on boards whose verify runs the tensor cores at the row's s8 rate: a
    // board whose mma.sync has none (mma_slow: the GTX 16 boards beside Turing's row, #1331)
    // reaches neither that rate nor that share of it. No eta there: its rounds stay unpriced.
    if (mma_slow) {
        out.eta       = 0;
        out.eta_cards = 0;
    }
    out.launch_seconds = launch_node_seconds(out.generation);
    for (const auto& l : kLaunchTime) {
        if (l.generation == out.generation) { out.eta_dram = l.eta_dram; }
    }
    return out;
}

} // namespace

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

std::optional<double> round_price(const RoundFacts& facts, const SpecConfig& config, double kappa,
                                  const ProposalRows& head_rows, double launch_bytes,
                                  const RoundLaunches& launches, std::int32_t streams, bool tiles) {
    if (!config.enabled() || config.k < 1 || streams < 1) { return std::nullopt; }
    const std::string mode = mode_name(config.mode);
    const auto d           = facts.drafters.find(mode);
    if (d == facts.drafters.end()) { return std::nullopt; }
    const DraftFacts& draft_facts = d->second;
    const double plain            = pass_cost(facts.target, 1, kappa, streams);
    const double verify           = pass_cost(facts.target, config.k + 1, kappa, streams, tiles);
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
    const double draft = passes * pass_cost(draft_facts.pass, draft_rows, kappa, streams) + head;
    if (launch_bytes > 0 && launches.known()) {
        return (verify + draft + launch_bytes * launches.round) / (plain + launch_bytes * launches.step);
    }
    return (verify + draft) / plain;
}

} // namespace

std::optional<double> round_cost(const RoundFacts& facts, const SpecConfig& config, double kappa,
                                 const ProposalRows& head_rows, double launch_bytes,
                                 const RoundLaunches& launches, std::int32_t streams) {
    return round_price(facts, config, kappa, head_rows, launch_bytes, launches, streams, false);
}

std::int32_t verify_tile_rows(std::int32_t rows) noexcept {
    if (rows <= kPricedVerifyRows) { return std::max<std::int32_t>(rows, 0); }
    if (rows > kVerifyColumnRows) { return 0; }
    return kVerifyTokenTile * ((rows + kVerifyTokenTile - 1) / kVerifyTokenTile);
}

std::optional<double> joint_round_cost(const RoundFacts& facts, const SpecConfig& config,
                                       double kappa, const ProposalRows& head_rows,
                                       double launch_bytes, const RoundLaunches& launches,
                                       std::int32_t streams, bool mma_tiles) {
    const std::int64_t rows = std::int64_t(streams) * (std::int64_t(config.k) + 1);
    if (!config.enabled() || streams < 1 || rows > kVerifyColumnRows ||
        (!mma_tiles && rows > kPricedVerifyRows)) {
        return std::nullopt;
    }
    return round_price(facts, config, kappa, head_rows, launch_bytes, launches, streams, true);
}

double plain_step_cost(const RoundFacts& facts, double kappa, std::int32_t streams) {
    return pass_cost(facts.target, 1, kappa, streams);
}

std::optional<double> load_gain(const RoundFacts& facts, const SpecConfig& config, double kappa,
                                double speedup, std::int32_t streams, const ProposalRows& head_rows,
                                double launch_bytes, const RoundLaunches& launches,
                                bool mma_tiles) {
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
    const auto one =
        joint_round_cost(facts, config, kappa, head_rows, launch_bytes, launches, 1, mma_tiles);
    const auto joint = joint_round_cost(facts, config, kappa, head_rows, launch_bytes, launches,
                                        streams, mma_tiles);
    if (!one || !joint || *one <= 0 || *joint <= 0) { return std::nullopt; }
    return speedup * *one / *joint;
}

} // namespace ninferno::spec
