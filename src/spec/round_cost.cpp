#include "spec/round_cost.h"

#include "core/ascii.h"
#include "core/format_facts.h"
#include "core/generation.h"
#include "core/machine_facts.h"
#include "product/choice/choice_constants.h"
#include "spec/profile.h"

#include <algorithm>
#include <map>
#include <mutex>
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
            if (g.a16 != g.head) { groups.back()["a16"] = g.a16; }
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
            l.a16    = g.value("a16", l.head);
            if (l.format.empty() || l.n < 1 || l.k < 1 || l.count < 1) {
                throw std::runtime_error("round facts: a linear's format, rows, columns or count are malformed");
            }
            p.linears.push_back(std::move(l));
        }
    }
    return p;
}

// A pass over `rows` rows of each of `streams` requests decoded together. With `tiles`, a pass of
// more than kPricedVerifyRows rows prices its dense operations by `verify` where it covers them
// (verify_dense_cost), else at verify_tile_rows (a joint verify); its routed experts' by their
// rows.
double pass_cost(const PassFacts& p, std::int32_t rows, double kappa, std::int32_t streams = 1,
                 bool tiles = false, const VerifyLinears* verify = nullptr) {
    const double active = p.experts > 0 ? double(p.experts_used) / double(p.experts) : 1.0;
    const double bytes  = p.bytes + p.expert_bytes * moe_read_fraction(p, rows, streams);
    if (!tiles || rows * streams <= kPricedVerifyRows) {
        const double ops =
            2.0 * double(rows) * double(streams) * (p.params + p.expert_params * active);
        return bytes + kappa * ops;
    }
    const double experts = 2.0 * double(rows) * double(streams) * p.expert_params * active;
    if (verify != nullptr && verify->covers(rows * streams)) {
        return bytes + verify_dense_cost(p, rows * streams, kappa, *verify) + kappa * experts;
    }
    const double dense = 2.0 * double(verify_tile_rows(rows * streams)) * p.params;
    return bytes + kappa * (dense + experts);
}

// The routes a pass's weights decode on, by its linears' formats as the choice classes a file's
// (product/choice weight_class_of): a codebook or 4-bit float format anywhere is Other, then IQ4,
// the K-quants, Q8_0. Facts without linears (written before they were listed): Other.
product::choice::WeightClass weight_class_of_pass(const PassFacts& p) {
    using product::choice::WeightClass;
    const auto class_of = [](std::string_view format) {
        const auto q = format_of_facts(format);
        return q ? scheduling_class(*q) : SchedulingClass::Other;
    };
    bool k = false, q8 = false, iq4 = false;
    for (const auto& g : p.linears) {
        switch (class_of(g.format)) {
        case SchedulingClass::KQuant:
            k = true;
            break;
        case SchedulingClass::Q8:
            q8 = true;
            break;
        case SchedulingClass::IQ4:
            iq4 = true;
            break;
        case SchedulingClass::Other:
            return WeightClass::Other;
        case SchedulingClass::Unquantized:
            break;
        }
    }
    return iq4  ? WeightClass::IQ4
           : k  ? WeightClass::KQuant
           : q8 ? WeightClass::Q8
                : WeightClass::Other;
}

// The share of the DRAM rate `rows` rows' weight reads reach on `generation`'s routes of a weight
// class (product/choice kRowsEta, the plain decode law's: linear in log2 rows between the
// generation's points from kDramEta at one row, the last point's beyond), as the plain decode law
// reads it (choice.cpp rows_eta): a generation without rows takes kTransferGeneration's, a class
// without rows the K-quants'. The generation's own DRAM share scales every row alike, so it
// cancels in rows_share_step.
double rows_share(std::string_view generation, product::choice::WeightClass weights, double rows) {
    using namespace product::choice;
    const auto has = [](std::string_view g, WeightClass w) {
        return std::any_of(std::begin(kRowsEta), std::end(kRowsEta),
                           [&](const RowsEta& r) { return r.generation == g && r.weights == w; });
    };
    std::string_view gen = generation;
    if (!has(gen, weights) && !has(gen, WeightClass::KQuant)) { gen = kTransferGeneration; }
    const WeightClass cls = has(gen, weights) ? weights : WeightClass::KQuant;
    double lo_rows = 1, lo_eta = kDramEta;
    for (const RowsEta& r : kRowsEta) {
        if (r.generation != gen || r.weights != cls) { continue; }
        if (rows <= r.rows) {
            const double t = std::log2(rows / lo_rows) / std::log2(r.rows / lo_rows);
            return lo_eta + t * (r.eta - lo_eta);
        }
        lo_rows = r.rows;
        lo_eta  = r.eta;
    }
    return lo_eta;
}

// A head's facts over `rows` of its rows (0: all), as the converter stores a proposal head
// (convert/checks.cpp add_official_proposal, planned_proposal_bytes): its gathered rows re-encoded
// Q4_G64_FP16 (4.25 bits a value); those of a GGUF target converted before (ProposalRows::q4) in
// its head's own format (its bytes' share; measured, RTX 4070 Ti: the Q6_K rows' GEMV 1038.5 /
// 405.7 us at 147,456 / 57,344 rows, 94 % of the DRAM rate both). Unchanged when its facts list no
// head linear, or `rows` covers them.
PassFacts head_over_rows(const PassFacts& head, std::uint64_t rows, bool q4) {
    std::int64_t all = 0;
    bool gguf        = !q4;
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
    out.compute_capability = major * 10 + minor;
    out.sms                = sms;
    out.clock_hz           = clock_hz;
    out.launch_seconds = launch_node_seconds(out.generation);
    for (const auto& l : kLaunchTime) {
        if (l.generation == out.generation) { out.eta_dram = l.eta_dram; }
    }
    return out;
}

} // namespace

std::optional<QType> format_of_facts(std::string_view format) {
    std::string name = ascii_lower(format);
    if (name.starts_with("gguf:")) {
        name = name.substr(5);
        if (name == "q8_0") { return QType::Q8_G32_FP16; }
        name = name == "f32" || name == "f16" || name == "bf16" ? "bf16" : "ggml_" + name;
    } else if (name == "f32" || name == "fp32" || name == "f16") {
        name = "bf16";
    }
    return find_format(name);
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
    CardRates out =
        card_rates(gpu.compute_capability, gpu.sms, gpu.sm_clock_khz, gpu.dram_gbps, gpu.mma_slow);
    out.l2_bytes    = gpu.l2_bytes;
    out.activations = gpu.activations;
    return out;
}

CardRates card_rates_of_board(std::uint32_t pci_device_id) {
    const GpuFactsRow* row = pci_device_id != 0 ? find_gpu_facts(pci_device_id) : nullptr;
    if (row == nullptr) { return {}; }
    CardRates out = rates(row->major, row->minor, row->sms, row->boost_mhz * 1e6,
                          row->bus_bits / 8.0 * row->gbps * 1e9, row->mma_slow);
    out.l2_bytes  = row->l2_mib * 1024 * 1024;
    return out;
}

namespace {

// The plain step of `streams` requests decoded together (plain_step_cost). One request's is the
// facts' pass of one row. With a `generation`, from two streams on, the weights' bytes are read at
// the share of the DRAM rate the plain decode law prices that many rows at (rows_share, kRowsEta:
// one row's R8 GEMV reads near the DRAM rate, two rows' vec / MMQ kernels less of it), the compute
// one row's, where that is dearer than the facts' pass of those rows (the routed experts' bytes as
// moe_read_fraction reads them either way). Without one, the facts' pass (one share at any rows).
double plain_pass(const PassFacts& t, double kappa, std::int32_t streams,
                  std::string_view generation) {
    const double facts = pass_cost(t, 1, kappa, streams);
    if (streams < 2 || generation.empty()) { return facts; }
    const auto weights = weight_class_of_pass(t);
    const double step =
        rows_share(generation, weights, 1) / rows_share(generation, weights, streams);
    const double active = t.experts > 0 ? double(t.experts_used) / double(t.experts) : 1.0;
    const double shared = t.bytes * step + t.expert_bytes * moe_read_fraction(t, 1, streams) +
                          kappa * 2.0 * (t.params + t.expert_params * active);
    return std::max(facts, shared);
}

// The verify of `streams` chains of `rows` columns with `sides` more beside each (no MoE's:
// joint_round_cost): those at the price of a verify's further columns where the curve knows both
// widths, else as rows of the chains.
double verify_cost(const PassFacts& p, std::int32_t rows, std::int32_t sides, double kappa,
                   std::int32_t streams, bool tiles, const VerifyLinears* verify) {
    const std::int32_t chains = rows * streams;
    const std::int32_t all    = (rows + sides) * streams;
    if (sides == 0 || verify == nullptr || !verify->covers(all) ||
        !(verify->dispatched[all - 1] > 0 && verify->dispatched[chains - 1] > 0)) {
        return pass_cost(p, rows + sides, kappa, streams, tiles, verify);
    }
    return pass_cost(p, rows, kappa, streams, tiles, verify) +
           verify_columns_cost(p, chains, all, kappa, *verify);
}

std::optional<double> round_price(const RoundFacts& facts, const SpecConfig& config, double kappa,
                                  const ProposalRows& head_rows, double launch_bytes,
                                  const RoundLaunches& launches, std::int32_t streams, bool tiles,
                                  std::string_view generation = {},
                                  const VerifyLinears* verify = nullptr, std::int32_t sides = 0) {
    if (!config.enabled() || config.k < 1 || streams < 1) { return std::nullopt; }
    const std::string mode = mode_name(config.mode);
    const auto d           = facts.drafters.find(mode);
    if (d == facts.drafters.end()) { return std::nullopt; }
    const DraftFacts& draft_facts = d->second;
    const double plain            = plain_pass(facts.target, kappa, streams, generation);
    const double verify_pass =
        verify_cost(facts.target, config.k + 1, sides, kappa, streams, tiles, verify);
    const double passes           = draft_facts.per_draft ? double(config.k) : 1.0;
    double head                   = 0;
    if (draft_facts.head) {
        const PassFacts read = head_over_rows(*draft_facts.head, head_rows.of(mode), head_rows.q4);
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
        return (verify_pass + draft + launch_bytes * launches.round) /
               (plain + launch_bytes * launches.step);
    }
    return (verify_pass + draft) / plain;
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

namespace {

// A row's dense operations at the small-T rate, in the price's bytes.
double small_row(const PassFacts& p, double kappa) { return kappa * 2.0 * p.params; }

// What a further row takes beside the linears (VerifyLinears::rest_share).
double further_row_rest(const PassFacts& p, double kappa, const VerifyLinears& verify) {
    const double slope = verify.dram_bytes_per_s *
                         (verify.seconds[kPricedVerifyRows - 1] - verify.seconds[0]) /
                         double(kPricedVerifyRows - 1);
    return verify.rest_share * std::max(0.0, small_row(p, kappa) - slope);
}

} // namespace

double verify_dense_cost(const PassFacts& p, std::int32_t rows, double kappa,
                         const VerifyLinears& verify) noexcept {
    const double anchor = verify.seconds[kPricedVerifyRows - 1];
    return small_row(p, kappa) * double(kPricedVerifyRows) +
           verify.dram_bytes_per_s * std::max(0.0, verify.seconds[rows - 1] - anchor) +
           further_row_rest(p, kappa, verify) * double(rows - kPricedVerifyRows);
}

double verify_columns_cost(const PassFacts& p, std::int32_t from, std::int32_t to, double kappa,
                           const VerifyLinears& verify) noexcept {
    const double step = verify.dispatched[to - 1] - verify.dispatched[from - 1];
    return verify.dram_bytes_per_s * std::max(0.0, step) +
           further_row_rest(p, kappa, verify) * double(to - from);
}

namespace {

struct LinearPrice {
    LinearPriceNs ns;
    double rest_share = kRowRestShare;
    LinearPriceNs dispatched;
};

LinearPrice& linear_price() {
    static LinearPrice price;
    return price;
}

// The curves already built by the registered price, by board and linears.
struct VerifyCurves {
    std::mutex mutex;
    std::map<std::string, std::shared_ptr<const VerifyLinears>> by_key;
};

VerifyCurves& verify_curves() {
    static VerifyCurves curves;
    return curves;
}

} // namespace

void set_linear_price(LinearPriceNs price, double rest_share, LinearPriceNs dispatched) {
    linear_price() = {std::move(price), rest_share, std::move(dispatched)};
    const std::lock_guard<std::mutex> lock(verify_curves().mutex);
    verify_curves().by_key.clear();
}

std::shared_ptr<const VerifyLinears> verify_linears(const PassFacts& target,
                                                    const CardRates& card) {
    const LinearPriceNs& price      = linear_price().ns;
    const LinearPriceNs& dispatched = linear_price().dispatched;
    if (!price || card.compute_capability <= 0 || card.sms <= 0 || card.clock_hz <= 0 ||
        card.dram_bytes_per_s <= 0) {
        return nullptr;
    }
    std::vector<const LinearGroup*> dense;
    std::string key = std::to_string(card.compute_capability) + ":" + std::to_string(card.sms) +
                      ":" + std::to_string(card.clock_hz) + ":" +
                      std::to_string(card.dram_bytes_per_s) + ":" + std::to_string(card.l2_bytes) +
                      ":" + std::to_string(int(card.activations));
    for (const LinearGroup& g : target.linears) {
        if (g.expert || g.count <= 0 || g.n <= 0 || g.k <= 0) { continue; }
        dense.push_back(&g);
        key += "|" + g.format + ":" + std::to_string(g.n) + ":" + std::to_string(g.k) + ":" +
               std::to_string(g.count) + (g.a16 ? ":a16" : "");
    }
    if (dense.empty()) { return nullptr; }
    VerifyCurves& curves = verify_curves();
    {
        const std::lock_guard<std::mutex> lock(curves.mutex);
        if (const auto it = curves.by_key.find(key); it != curves.by_key.end()) {
            return it->second;
        }
    }
    auto out              = std::make_shared<VerifyLinears>();
    out->dram_bytes_per_s = card.dram_bytes_per_s;
    out->rest_share       = linear_price().rest_share;
    const auto at         = [&](const LinearPriceNs& one, std::int32_t t) {
        double ns = 0;
        for (const LinearGroup* g : dense) {
            const double call = one(card, *g, t);
            if (!(call > 0)) { return 0.0; }
            ns += double(g->count) * call;
        }
        return ns * 1e-9;
    };
    for (std::int32_t t = 1; t <= kVerifyColumnRows; ++t) {
        out->seconds.push_back(at(price, t));
        out->dispatched.push_back(dispatched ? at(dispatched, t) : out->seconds.back());
    }
    std::shared_ptr<const VerifyLinears> done;
    if (out->seconds[0] > 0 && out->seconds[kPricedVerifyRows - 1] > 0) { done = std::move(out); }
    const std::lock_guard<std::mutex> lock(curves.mutex);
    curves.by_key.emplace(key, done);
    return done;
}

std::optional<double> joint_round_cost(const RoundFacts& facts, const SpecConfig& config,
                                       double kappa, const ProposalRows& head_rows,
                                       double launch_bytes, const RoundLaunches& launches,
                                       std::int32_t streams, bool mma_tiles,
                                       std::string_view generation, const VerifyLinears* verify,
                                       std::int32_t sides) {
    const std::int64_t rows =
        std::int64_t(streams) * (std::int64_t(config.k) + 1 + std::int64_t(sides));
    if (!config.enabled() || streams < 1 || sides < 0 || rows > kVerifyColumnRows ||
        (!mma_tiles && rows > kPricedVerifyRows) || (sides > 0 && facts.target.experts > 0)) {
        return std::nullopt;
    }
    return round_price(facts, config, kappa, head_rows, launch_bytes, launches, streams, true,
                       generation, verify, sides);
}

double plain_step_cost(const RoundFacts& facts, double kappa, std::int32_t streams,
                       std::string_view generation) {
    return plain_pass(facts.target, kappa, streams, generation);
}

std::optional<double> load_gain(const RoundFacts& facts, const SpecConfig& config, double kappa,
                                double speedup, std::int32_t streams, const ProposalRows& head_rows,
                                double launch_bytes, const RoundLaunches& launches, bool mma_tiles,
                                std::string_view generation, const VerifyLinears* verify) {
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
    const auto one   = joint_round_cost(facts, config, kappa, head_rows, launch_bytes, launches, 1,
                                        mma_tiles, generation, verify);
    const auto joint = joint_round_cost(facts, config, kappa, head_rows, launch_bytes, launches,
                                        streams, mma_tiles, generation, verify);
    if (!one || !joint || *one <= 0 || *joint <= 0) { return std::nullopt; }
    return speedup * *one / *joint;
}

} // namespace ninferno::spec
