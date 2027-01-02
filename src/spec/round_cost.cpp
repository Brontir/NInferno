#include "spec/round_cost.h"

#include "core/ascii.h"
#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/launch_facts.h"
#include "core/machine_facts.h"
#include "ninferno/ops/head_copy_price.h"
#include "ninferno/ops/pruned_head_rule.h"
#include "spec/profile.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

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
        if (p.expert_runs != 1) { out["expert_runs"] = p.expert_runs; }
    }
    if (p.recurrent > 0) { out["recurrent"] = p.recurrent; }
    if (!p.linears.empty()) {
        Json groups = Json::array();
        for (const auto& g : p.linears) {
            groups.push_back(Json{{"format", g.format}, {"n", g.n}, {"k", g.k}, {"count", g.count},
                                  {"head", g.head}, {"expert", g.expert}});
            if (g.a16 != g.head) { groups.back()["a16"] = g.a16; }
            if (g.moe != MoePart::None) {
                groups.back()["moe"] = g.moe == MoePart::Router ? "router" : "shared";
            }
            if (g.mix != MixPart::None) {
                groups.back()["mix"] = g.mix == MixPart::Down ? "down" : "up";
            }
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
    p.expert_runs   = doc.value("expert_runs", 1.0);
    p.recurrent     = doc.value("recurrent", 0.0);
    if (p.bytes <= 0 || p.params <= 0 || p.expert_bytes < 0 || p.expert_params < 0 ||
        p.experts < 0 || p.experts_used < 0 || p.experts_used > p.experts || p.recurrent < 0 ||
        !(p.expert_runs >= 1) || (p.experts > 0 && p.experts_used == 0) ||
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
            const auto part = g.value("moe", std::string());
            l.moe           = part == "router"   ? MoePart::Router
                              : part == "shared" ? MoePart::Shared
                                                 : MoePart::None;
            const auto mix  = g.value("mix", std::string());
            l.mix = mix == "down" ? MixPart::Down : mix == "up" ? MixPart::Up : MixPart::None;
            if (l.format.empty() || l.n < 1 || l.k < 1 || l.count < 1) {
                throw std::runtime_error("round facts: a linear's format, rows, columns or count are malformed");
            }
            p.linears.push_back(std::move(l));
        }
    }
    return p;
}

// A head's facts over `rows` of its rows (0: all), as the converter stores a proposal head
// (convert/checks.cpp add_official_proposal, planned_proposal_bytes): its gathered rows re-encoded
// Q4_G64_FP16 (4.25 bits a value); those of a GGUF target converted before (ProposalRows::q4) in
// its head's own format (its bytes' share). Unchanged when its facts list no head linear, or `rows`
// covers them.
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

} // namespace

RoundFacts facts_beside(RoundFacts own, const RoundFacts& other) {
    for (const auto& [mode, theirs] : other.drafters) {
        if (own.drafters.contains(mode)) { continue; }
        DraftFacts drafter = theirs;
        if (drafter.head && own.head) { drafter.head = own.head; }
        own.drafters.emplace(mode, std::move(drafter));
    }
    return own;
}

std::optional<QType> format_of_facts(std::string_view format) {
    std::string name = ascii_lower(format);
    if (name.starts_with("gguf:")) {
        name = name.substr(5);
        if (name == "q8_0") { return QType::Q8_G32_FP16; }
        if (name == "mxfp4" || name == "nvfp4") { return find_format(name); }
        name = name == "f32" || name == "f16" || name == "bf16" ? "bf16" : "ggml_" + name;
    } else if (name == "f32" || name == "fp32" || name == "f16") {
        name = "bf16";
    } else if (name == "conv:q4_g64") {
        return QType::Q4_G64_FP16;
    } else if (name == "conv:q8") {
        return QType::Q8_G32_FP16;
    } else if (name == "fp8") { // a checkpoint's, a scale a row or a matrix
        return QType::FP8_E4M3FN_ROW_BF16;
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
            if (f.rows < (f.per_draft ? 1 : 0)) {
                throw std::runtime_error("round facts: a drafter's rows are malformed");
            }
            out.drafters[mode] = f;
        }
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("round facts: ") + error.what());
    }
    return out;
}

double moe_read_fraction(const PassFacts& pass, std::int32_t rows) noexcept {
    return moe_read_fraction(pass, rows, 1);
}

double moe_read_fraction(const PassFacts& pass, double rows, std::int32_t streams) noexcept {
    if (pass.experts <= 0) { return 1.0; }
    const double pick = double(pass.experts_used) / double(pass.experts);
    return pick * moe_call_spread(pick, rows, streams);
}

CardRates card_rates(int compute_capability, int sms, int sm_clock_khz, double dram_gbps,
                     bool mma_slow) {
    if (mma_slow) { return {}; }
    return CardRates{.compute_capability = compute_capability,
                     .sms                = sms,
                     .clock_hz           = sm_clock_khz * 1e3,
                     .dram_bytes_per_s   = dram_gbps * 1e9};
}

CardRates card_rates(const GpuKey& gpu) {
    CardRates out =
        card_rates(gpu.compute_capability, gpu.sms, gpu.sm_clock_khz, gpu.dram_gbps, gpu.mma_slow);
    out.pci_device_id = gpu.pci_device_id;
    out.l2_bytes      = gpu.l2_bytes;
    out.activations   = gpu.activations;
    out.whole_heads   = gpu.whole_heads;
    return out;
}

CardRates card_rates_of_board(std::uint32_t pci_device_id) {
    const GpuFactsRow* row = pci_device_id != 0 ? find_gpu_facts(pci_device_id) : nullptr;
    if (row == nullptr) { return {}; }
    CardRates out     = card_rates(row->major * 10 + row->minor, row->sms, row->boost_mhz * 1000,
                                   row->bus_bits / 8.0 * row->gbps, row->mma_slow);
    out.pci_device_id = pci_device_id;
    out.l2_bytes      = row->l2_mib * 1024 * 1024;
    return out;
}

namespace {

LinearPriceNs& linear_price() {
    static LinearPriceNs price;
    return price;
}

// Whether `g`, of a pass with `recurrent` columns, holds the two matrices of each recurrent layer's
// control, and one kernel runs them over `rows` rows (kControlRows), in the formats it reads. They
// are told by their rows: one a head, each head kStateRow columns.
bool one_control(const LinearGroup& g, double recurrent, std::int32_t rows,
                 ActivationMode activations) {
    if (recurrent <= 0 || rows > kControlRows || activations == ActivationMode::Exact) {
        return false;
    }
    const auto format = format_of_facts(g.format);
    return (format == QType::BF16 || format == QType::Q8_G32_FP16) && g.count % 2 == 0 &&
           double(g.n) * g.count * kStateRow == 2 * recurrent;
}

// Matrices a pass runs one after another, on one board: seconds by rows, each width asked once.
class Matrices {
public:
    Matrices(CardRates card, std::vector<LinearGroup> groups, double recurrent)
        : card_(std::move(card)), groups_(std::move(groups)), recurrent_(recurrent) {
        seconds_.fill(-1);
    }

    // nullopt where a matrix has no price over so many rows.
    [[nodiscard]] std::optional<double> over(std::int32_t rows) {
        if (rows < 1 || rows > kMostPricedRows || !linear_price()) { return std::nullopt; }
        const std::lock_guard<std::mutex> lock(mutex_);
        double& at = seconds_[static_cast<std::size_t>(rows - 1)];
        if (at < 0) {
            double ns = 0;
            for (const LinearGroup& g : groups_) {
                if (one_control(g, recurrent_, rows, card_.activations)) { continue; }
                const double call = linear_price()(card_, g, rows);
                if (!(call > 0)) {
                    ns = 0;
                    break;
                }
                ns += double(g.halves ? g.count / 2 : g.count) * call;
            }
            at = ns * 1e-9;
        }
        return at > 0 ? std::optional<double>(at) : std::nullopt;
    }

private:
    CardRates card_;
    std::vector<LinearGroup> groups_;
    double recurrent_ = 0;
    std::mutex mutex_;
    std::array<double, kMostPricedRows> seconds_; // -1: not asked, 0: no price
};

// The matrices already asked for, by board and groups, until another price is registered.
struct Asked {
    std::mutex mutex;
    std::map<std::string, std::shared_ptr<Matrices>> by_key;
};

Asked& asked() {
    static Asked matrices;
    return matrices;
}

// Null where there is none.
std::shared_ptr<Matrices> matrices_of(std::vector<LinearGroup> groups, const CardRates& card,
                                      double recurrent = 0) {
    std::erase_if(groups,
                  [](const LinearGroup& g) { return g.count <= 0 || g.n <= 0 || g.k <= 0; });
    if (groups.empty()) { return nullptr; }
    std::string key = std::to_string(card.pci_device_id) + ":" +
                      std::to_string(card.compute_capability) + ":" + std::to_string(card.sms) +
                      ":" + std::to_string(card.clock_hz) + ":" +
                      std::to_string(card.dram_bytes_per_s) + ":" + std::to_string(card.l2_bytes) +
                      ":" + std::to_string(int(card.activations)) + ":" + std::to_string(recurrent);
    for (const LinearGroup& g : groups) {
        key += "|" + g.format + ":" + std::to_string(g.n) + ":" + std::to_string(g.k) + ":" +
               std::to_string(g.count) + (g.a16 ? ":a16" : "") + (g.expert ? ":expert" : "") +
               (g.mix == MixPart::None   ? ""
                : g.mix == MixPart::Down ? ":down"
                                         : ":up") +
               (g.halves ? ":halves" : "");
    }
    const std::lock_guard<std::mutex> lock(asked().mutex);
    auto& at = asked().by_key[key];
    if (!at) { at = std::make_shared<Matrices>(card, std::move(groups), recurrent); }
    return at;
}

// Tells the gates and ups of NVFP4 and of int4 with a zero point for 32 values, which one kernel
// multiplies: two calls of half the rows gain twice as much from 8 to 16 rows by their price as
// that kernel takes (DECISIONS 525, 497). They are told by their shape, twice as many as the
// matrices that turn their product back. The other formats keep the two calls that the constants
// were fitted with.
void mark_halves(std::vector<LinearGroup>& groups) {
    const auto dense = [](const LinearGroup& g) { return !g.head && g.mix == MixPart::None; };
    const auto count = [&](std::int64_t n, std::int64_t k) {
        std::int64_t all = 0;
        for (const LinearGroup& g : groups) {
            if (dense(g) && g.n == n && g.k == k) { all += g.count; }
        }
        return all;
    };
    for (LinearGroup& g : groups) {
        const auto q = format_of_facts(g.format);
        g.halves     = (q == QType::NVFP4 || q == QType::U4_G32_ZP_FP16) && dense(g) &&
                   (g.expert || g.n > g.k) && g.count % 2 == 0 &&
                   count(g.n, g.k) == 2 * count(g.k, g.n);
    }
}

// A pass's dense matrices: null where it lists none (facts written before they were listed).
std::shared_ptr<Matrices> dense_of(const PassFacts& pass, const CardRates& card) {
    auto groups = pass.linears;
    std::erase_if(groups, [](const LinearGroup& g) { return g.expert; });
    mark_halves(groups);
    return matrices_of(std::move(groups), card, pass.recurrent);
}

// The matrices of `part` alone, each `size` times as many rows: null where the pass lists none.
std::shared_ptr<Matrices> part_of(const PassFacts& pass, MoePart part, std::int64_t size,
                                  const CardRates& card) {
    auto groups = pass.linears;
    std::erase_if(groups, [&](const LinearGroup& g) { return g.moe != part; });
    for (LinearGroup& g : groups) { g.n *= size; }
    return matrices_of(std::move(groups), card);
}

// `size` of each layer's routed experts as one matrix a bank: null where the pass lists no bank.
std::shared_ptr<Matrices> experts_of(const PassFacts& pass, std::int64_t size,
                                     const CardRates& card) {
    auto groups = pass.linears;
    std::erase_if(groups, [](const LinearGroup& g) { return !g.expert; });
    mark_halves(groups);
    for (LinearGroup& g : groups) {
        g.n *= size;
        g.count /= pass.experts;
    }
    return matrices_of(std::move(groups), card);
}

} // namespace

double joint_seconds(double one, double one_work, double other, double other_work) noexcept {
    return std::max({one, other, one_work + other_work});
}

double head_kept_share(double keeps, std::int32_t streams, std::int32_t rows) noexcept {
    if (!(keeps > 0) || streams < 1 || rows < 1) { return 0; }
    return 1 - std::exp(-keeps * std::sqrt(double(streams) * double(rows)));
}

void set_linear_price(LinearPriceNs price) {
    linear_price() = std::move(price);
    const std::lock_guard<std::mutex> lock(asked().mutex);
    asked().by_key.clear();
}

struct StepPrices::Impl {
    RoundFacts facts;
    CardRates card;
    double node = 0; // an empty graph node on the card's architecture, seconds; 0: unknown
    std::shared_ptr<Matrices> target;
    std::map<std::string, std::shared_ptr<Matrices>> drafters; // by mode
    // The output head a mode's drafter reads, over the rows asked.
    mutable std::map<std::pair<std::string, std::uint64_t>, std::shared_ptr<Matrices>> heads;

    Impl(const RoundFacts& f, const CardRates& c) : facts(f), card(c) {
        if (!card.known()) { return; }
        node = launch_seconds(card.compute_capability / 10, card.compute_capability % 10,
                              LaunchKind::GraphNode)
                   .value_or(0);
        target = dense_of(facts.target, card);
        for (const auto& [mode, d] : facts.drafters) {
            drafters.emplace(mode, dense_of(d.pass, card));
        }
    }

    // The target's matrices as a step of `mode` over `rows` rows reads them. Where it leaves rows
    // of the output head out (ops::head_call), the head's copy stands in its place, and the rows
    // kept with it: `copy` seconds. A step costs no more than the whole head, as the op gives the
    // bound up where it does not pay.
    struct Read {
        std::shared_ptr<Matrices> matrices;
        double copy = 0;
    };

    [[nodiscard]] Read target_of(Mode mode, std::int32_t rows, std::int32_t streams) const {
        if (!target || card.whole_heads.has(mode)) { return {target}; }
        const bool native =
            device_features_for(card.compute_capability / 10, card.compute_capability % 10)
                .mma_bf16_native;
        const auto phase  = mode == Mode::None ? ops::HeadPhase::PlainStep : ops::HeadPhase::Verify;
        PassFacts read    = facts.target;
        const double lone = ops::kLoneHeadRow * head_kept_share(facts.head_keeps, streams, rows);
        double copy       = 0;
        std::erase_if(read.linears, [&](const LinearGroup& g) {
            const auto format = g.head ? format_of_facts(g.format) : std::nullopt;
            if (!format || !ops::head_call(phase, *format, g.n, g.k, rows, native).bound) {
                return false;
            }
            double one =
                ops::head_copy_seconds(ops::head_copy_law(rows), double(g.n), double(g.k), rows,
                                       card.sms, card.clock_hz, card.dram_bytes_per_s);
            if (lone > 0) {
                const double whole = linear_price() ? linear_price()(card, g, rows) * 1e-9 : 0;
                one                = std::max(one, std::min(one + lone * whole, whole));
            }
            copy += g.count * one;
            return true;
        });
        return copy > 0 ? Read{dense_of(read, card), copy} : Read{target};
    }

    // Adds `times` passes over `rows` rows, `rows / streams` of each request; false where its
    // matrices have no price.
    // `sides` of each stream's rows are side drafts.
    bool add(StepTerms& step, const PassFacts& pass, const std::shared_ptr<Matrices>& matrices,
             std::int32_t rows, std::int32_t streams, double times, std::int32_t sides = 0) const {
        const auto dense = matrices ? matrices->over(rows) : std::nullopt;
        if (!dense) { return false; }
        const Chain routed = pass.experts > 0 ? experts(pass, rows, streams, sides) : Chain{};
        const double saved = pass.experts > 0 ? beside(pass, rows, routed) : 0.0;
        step.matrices += times * (*dense + routed.seconds - saved);
        step.experts += times * routed.seconds;
        step.beside += times * saved;
        step.launches += times * launches(pass) * node;
        const double weights = routed_weights(pass);
        step.row_work += times * double(rows) * (pass.params + weights) / clocks_per_s();
        step.expert_row += times * double(rows) * weights / clocks_per_s();
        step.recurrent_row += times * double(rows) * pass.recurrent / clocks_per_s();
        return true;
    }

    // The target's recurrent states moved to and from memory (kStateRow): a plain step reads each
    // request's and the write drains behind the kernels that follow; a round reads them for its
    // verify (gated_delta_net_mix_record), and the fold reads and writes them once more with the
    // drafts that were accepted (GdnReplayFoldPlan::execute). Whoever changes one of the passes
    // changes the 3 (DECISIONS 412).
    [[nodiscard]] double states(std::int32_t streams, bool drafts) const {
        const double element = card.activations == ActivationMode::Exact ? 4 : 2; // FP32, else FP16
        return double(streams) * facts.target.recurrent * kStateRow * element * (drafts ? 3 : 1) /
               card.dram_bytes_per_s;
    }

    [[nodiscard]] double clocks_per_s() const { return double(card.sms) * card.clock_hz; }

    // Kernels that follow one another: their seconds, and what of them is work (joint_seconds).
    struct Chain {
        double seconds = 0;
        double work    = 0;
    };

    // The matrices of `part` over `rows` rows. A price is a launch and a rate past it, so what
    // twice the matrix takes more is the matrix's work.
    [[nodiscard]] Chain part(const PassFacts& pass, MoePart of, std::int32_t rows) const {
        const auto once  = part_of(pass, of, 1, card);
        const auto one   = once ? once->over(rows) : std::nullopt;
        const auto twice = one ? part_of(pass, of, 2, card)->over(rows) : std::nullopt;
        if (!twice) { return {}; }
        return {.seconds = *one, .work = std::clamp(*twice - *one, 0.0, *one)};
    }

    // What a pass saves by its shared expert beside `routed`, the experts of its rows. The router
    // comes before the experts on their stream; the shared expert waits for neither.
    [[nodiscard]] double beside(const PassFacts& pass, std::int32_t rows,
                                const Chain& routed) const {
        const Chain shared = part(pass, MoePart::Shared, rows);
        if (shared.seconds <= 0) { return 0; }
        const Chain router = part(pass, MoePart::Router, rows);
        const double chain = router.seconds + routed.seconds;
        return chain + shared.seconds -
               joint_seconds(chain, router.work + routed.work, shared.seconds, shared.work);
    }

    // Whether the experts run on the kernels of Gemma 4 26B, which are made for these shapes in
    // NVFP4 (ops/gemma4_moe). They read an expert once for all of its rows in the call.
    [[nodiscard]] static bool gemma4_experts(const PassFacts& pass) {
        if (pass.experts != 128 || pass.experts_used != 8) { return false; }
        bool any = false;
        for (const LinearGroup& g : pass.linears) {
            if (!g.expert) { continue; }
            any = true;
            // Its gate and up, apart or stored as one matrix.
            const bool gate_up = (g.n == 704 || g.n == 2 * 704) && g.k == 2816;
            if (format_of_facts(g.format) != QType::NVFP4 ||
                !(gate_up || (g.n == 2816 && g.k == 704))) {
                return false;
            }
        }
        return any;
    }

    // The rate those kernels read at: from 2 to 16 rows (its kSmallTMax) they widen every value to
    // FP32 and an SM takes in kGemma4SmallBytes a clock, past that the DRAM's.
    [[nodiscard]] double gemma4_expert_rate(std::int32_t rows) const {
        return rows <= 16 ? std::min(card.dram_bytes_per_s, kGemma4SmallBytes * clocks_per_s())
                          : card.dram_bytes_per_s;
    }

    // The routed experts a call of `rows` rows reads. A call reads and decodes each once a
    // tile of the rows routed to it, so they are priced as one matrix of them all over the rows of
    // the tiles they run; at the DRAM rate of their bytes where that has no price. The matrix is
    // asked at the powers of two beside their number: a price is a launch and a rate past it, and
    // every width of a round reads another number of them.
    [[nodiscard]] Chain experts(const PassFacts& pass, std::int32_t rows, std::int32_t streams,
                                std::int32_t sides) const {
        const double share =
            moe_read_fraction(pass, moe_chain_rows(rows / streams, sides), streams);
        const double read  = std::max(1.0, share * pass.experts);
        const double bytes = share * pass.expert_bytes * pass.expert_runs;
        const auto at_rate = [&](double rate) {
            return Chain{.seconds = bytes / rate, .work = bytes / rate};
        };
        if (rows > 1 && gemma4_experts(pass)) { return at_rate(gemma4_expert_rate(rows)); }
        const auto tiles   = moe_expert_tiles(double(rows) * pass.experts_used / read);
        const auto seconds = [&](std::int64_t size) {
            const auto banks = experts_of(pass, size, card);
            double sum       = 0;
            for (std::int32_t r = 1; r <= kMoeTileRows; ++r) {
                const double some = tiles[static_cast<std::size_t>(r)];
                if (some <= 0) { continue; }
                const auto one = banks ? banks->over(r) : std::nullopt;
                if (!one) { return 0.0; }
                sum += some * *one;
            }
            return sum;
        };
        const auto below =
            static_cast<std::int64_t>(std::bit_floor(static_cast<std::uint64_t>(read)));
        const double few  = seconds(below);
        const double more = few > 0 ? seconds(2 * below) : 0;
        if (more <= 0) { return at_rate(card.dram_bytes_per_s); }
        const double all = std::lerp(few, more, read / double(below) - 1);
        return {.seconds = all, .work = std::clamp((more - few) * read / double(below), 0.0, all)};
    }

    // A pass's matrices, its routed experts apart.
    [[nodiscard]] static double launches(const PassFacts& pass) {
        double count = 0;
        for (const LinearGroup& g : pass.linears) { count += g.expert ? 0 : g.count; }
        return count;
    }

    // The weights of the experts one token routes to.
    [[nodiscard]] static double routed_weights(const PassFacts& pass) {
        return pass.experts > 0
                   ? pass.expert_params * pass.expert_runs * pass.experts_used / pass.experts
                   : 0.0;
    }

    [[nodiscard]] std::shared_ptr<Matrices> head_of(const std::string& mode, const PassFacts& head,
                                                    const ProposalRows& rows) const {
        auto& at = heads[{mode + (rows.q4 ? "q4" : ""), rows.of(mode)}];
        if (!at) { at = dense_of(head_over_rows(head, rows.of(mode), rows.q4), card); }
        return at;
    }
};

StepPrices::StepPrices(const RoundFacts& facts, const CardRates& card)
    : impl_(std::make_unique<Impl>(facts, card)) {}

StepPrices::~StepPrices()                                = default;
StepPrices::StepPrices(StepPrices&&) noexcept            = default;
StepPrices& StepPrices::operator=(StepPrices&&) noexcept = default;

bool StepPrices::known() const { return matrices(1).has_value(); }

ActivationMode StepPrices::activations() const { return impl_->card.activations; }

std::optional<double> StepPrices::matrices(std::int32_t rows) const {
    return impl_->target ? impl_->target->over(rows) : std::nullopt;
}

std::optional<StepTerms> StepPrices::terms(const SpecConfig& config, const ProposalRows& head_rows,
                                           std::int32_t streams, std::int32_t sides) const {
    const PassFacts& target = impl_->facts.target;
    const bool drafts       = config.enabled();
    if (streams < 1 || sides < 0 || (drafts && config.k < 1) || (sides > 0 && !drafts)) {
        return std::nullopt;
    }
    const std::int64_t rows =
        std::int64_t(streams) * (drafts ? std::int64_t(config.k) + 1 + sides : 1);
    if (rows > kMostPricedRows) { return std::nullopt; }
    StepTerms step;
    const auto read = impl_->target_of(config.mode, std::int32_t(rows), streams);
    if (!impl_->add(step, target, read.matrices, std::int32_t(rows), streams, 1, sides)) {
        return std::nullopt;
    }
    step.matrices += read.copy;
    step.states = impl_->states(streams, drafts);
    if (!drafts) { return step; }
    const std::string mode = mode_name(config.mode);
    const auto d           = impl_->facts.drafters.find(mode);
    if (d == impl_->facts.drafters.end()) { return std::nullopt; }
    const DraftFacts& drafter = d->second;
    // A drafter that drafts a block at once runs over the anchor and the k drafts the round
    // verifies, its whole block for one request where its family does
    // (program::dflash_draft_width). A width --dflash-draft-width or a load bound forces is not
    // priced: the default's is.
    const bool own          = drafter.per_draft || (streams < 2 && drafter.rows > 0);
    const std::int32_t each = own ? drafter.rows : config.k + 1;
    const double passes     = drafter.per_draft ? double(config.k) : 1.0;
    if (!impl_->add(step, drafter.pass, impl_->drafters.at(mode), each * streams, streams,
                    passes)) {
        return std::nullopt;
    }
    if (drafter.head) {
        const auto read = impl_->head_of(mode, *drafter.head, head_rows);
        const auto one  = read ? read->over(drafter.per_draft ? each * streams : config.k * streams)
                               : std::nullopt;
        if (!one) { return std::nullopt; }
        step.matrices += passes * *one;
        step.launches += passes * impl_->node;
    }
    return step;
}

std::optional<double> StepPrices::plain(std::int32_t streams) const {
    const auto step = terms(SpecConfig{}, {}, streams);
    return step ? std::optional<double>(step->seconds()) : std::nullopt;
}

std::optional<double> StepPrices::round(const SpecConfig& config, const ProposalRows& head_rows,
                                        std::int32_t streams, std::int32_t sides) const {
    const auto step = config.enabled() ? terms(config, head_rows, streams, sides) : std::nullopt;
    return step ? std::optional<double>(step->seconds()) : std::nullopt;
}

std::optional<double> StepPrices::round_cost(const SpecConfig& config,
                                             const ProposalRows& head_rows, std::int32_t streams,
                                             std::int32_t sides) const {
    const auto priced = round(config, head_rows, streams, sides);
    const auto step   = priced ? plain(streams) : std::nullopt;
    if (!step || *step <= 0) { return std::nullopt; }
    return *priced / *step;
}

} // namespace ninferno::spec
