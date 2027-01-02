#include "product/choice/choice.h"

#include "core/board_facts.h"
#include "core/device_class.h"
#include "core/generation.h"
#include "core/measured_boards.h"
#include "core/isa_facts.h"
#include "core/launch_facts.h"
#include "core/mmq_columns.h"
#include "ninferno/ops/pruned_head_rule.h"
#include "ops/generic/generic_wide_shape.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/mmq_unit.h"
#include "ops/moe/moe_wide_formats.h"
#include "ops/softmax_attention/gemma4/prompt_cut.h"
#include "ops/softmax_attention/gemma4/row_codec.h"
#include "runtime/engine/quant_rule.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <iomanip>
#include <map>
#include <mutex>
#include <span>
#include <sstream>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace ninferno::product::choice {

std::string_view generation_of(const CardFacts& card) noexcept {
    return generation_row(card.major, card.minor).name;
}

CardFacts card_facts_of(const DeviceClass& device) {
    CardFacts out;
    out.major            = device.major;
    out.minor            = device.minor;
    out.sms              = device.sms;
    out.clock_hz         = device.facts.reference_clock_khz * 1e3;
    out.dram_bytes_per_s = device.facts.dram_bytes_per_s();
    out.l2_bytes         = device.facts.l2_mib * (1 << 20);
    out.fp4              = device.features.mma_mxf4nvf4;
    return out;
}

namespace {

// The generation row's tensor rate per SM and clock for a route (Fp4: twice the int8 rate). A
// generation without an int8 MMA (Volta) takes its BF16 rate for the int8 route's compute.
double peak(const CardFacts& card, Route route) noexcept {
    const GenerationRow& row = generation_row(card.major, card.minor);
    const double s8          = row.s8 > 0 ? row.s8 : row.bf16;
    const double rate        = route == Route::Bf16 ? row.bf16 : route == Route::Fp4 ? 2 * s8 : s8;
    return board_facts::tensor_flops_per_s(card.sms, card.clock_hz, rate);
}

// The generation's own row of a per-generation table, else kTransferGeneration's (`transferred`).
template <class Row, std::size_t N>
const Row* generation_row_of(const Row (&rows)[N], std::string_view generation, bool& transferred) noexcept {
    for (const std::string_view gen : {generation, kTransferGeneration}) {
        for (const Row& row : rows) {
            if (row.generation == gen) {
                transferred = transferred || gen != generation;
                return &row;
            }
        }
    }
    transferred = true;
    return nullptr;
}

// A row of kKernelCost or kRowsEta that rests on one card prices only its boards' estimate: marked.
template <class Row, std::size_t N>
const Row* measured_row_of(const Row (&rows)[N], std::string_view generation, bool& transferred) noexcept {
    const Row* row = generation_row_of(rows, generation, transferred);
    if (row != nullptr && row->cards < 2) { transferred = true; }
    return row;
}

// The launch share of one kernel's residual on compute capability major.minor
// (core/launch_facts.h), as #613 PR-8c decomposed the census: a weight-reading kernel's graph node
// (the PDL node from sm_90 on, where the engine joins a decode GEMV to its producer) and the
// dispatch ramp of its ~1024-CTA grid; a small kernel's plain graph node (PR-8c: PDL does not hide
// the epilogues' and the small kernels' launch). nullopt where the architecture has no launch
// facts.
std::optional<double> launch_share(int major, int minor, bool gemv) {
    const LaunchKind kind = gemv && major >= 9 ? LaunchKind::GraphNodePdl : LaunchKind::GraphNode;
    const std::optional<double> node = launch_seconds(major, minor, kind);
    if (!node) return std::nullopt;
    if (!gemv) return node;
    const std::optional<Ramp> ramp = ramp_seconds(major, minor, 1024.0);
    if (!ramp) return std::nullopt;
    return *node + ramp->seconds;
}

double dram_eta(std::string_view generation) noexcept {
    for (const DramEta& row : kDramEtaOf) {
        if (row.generation == generation) { return row.eta; }
    }
    return kDramEta;
}

// The share of the DRAM rate the weight reads of `rows` rows of a weight class reach (kRowsEta:
// linear in log2 rows between the generation's points, kDramEta's at one row, the last point's
// beyond), scaled by the generation's own DRAM share. A generation without rows takes Ada's, a class
// without rows the K-quants' (transferred either way); a row of one card marks it too.
double rows_eta(std::string_view generation, WeightClass weights, double rows, bool& transferred) noexcept {
    double lo_rows = 1, lo_eta = kDramEta;
    std::string_view gen = generation;
    const auto has = [&](std::string_view g, WeightClass w) {
        return std::any_of(std::begin(kRowsEta), std::end(kRowsEta),
                           [&](const RowsEta& r) { return r.generation == g && r.weights == w; });
    };
    // A generation's own rows: the class's, else its K-quants'; without either, Ada's.
    if (!has(gen, weights) && !has(gen, WeightClass::KQuant)) {
        gen         = kTransferGeneration;
        transferred = transferred || rows > 1;
    }
    WeightClass cls = weights;
    if (!has(gen, cls)) {
        cls         = WeightClass::KQuant;
        transferred = true;
    }
    const double scale = dram_eta(generation) / kDramEta;
    for (const RowsEta& r : kRowsEta) {
        if (r.generation != gen || r.weights != cls) { continue; }
        if (r.cards < 2 && rows > 1) { transferred = true; } // one card: its boards' estimate only
        if (rows <= r.rows) {
            const double t = std::log2(rows / lo_rows) / std::log2(r.rows / lo_rows);
            return scale * (lo_eta + t * (r.eta - lo_eta));
        }
        lo_rows = r.rows;
        lo_eta  = r.eta;
    }
    return scale * lo_eta;
}

// The bytes a SM-clock a weight class's reads reach at `rows` rows where the SMs bound them
// (kWeightSmRate: linear in log2 rows between points, the last's beyond); 0 where none does. A class
// without its own row takes the generation's K-quant row (transferred) unless kRowsEta prices it there.
double weight_sm_rate(std::string_view generation, WeightClass weights, double rows, bool& transferred) noexcept {
    const auto has = [&](WeightClass w) {
        return std::any_of(std::begin(kWeightSmRate), std::end(kWeightSmRate),
                           [&](const WeightSmRate& r) { return r.generation == generation && r.weights == w; });
    };
    WeightClass cls = weights;
    if (!has(cls)) {
        const bool tabled = std::any_of(std::begin(kRowsEta), std::end(kRowsEta), [&](const RowsEta& r) {
            return r.generation == generation && r.weights == weights;
        });
        if (tabled || !has(WeightClass::KQuant)) { return 0; }
        cls         = WeightClass::KQuant;
        transferred = true;
    }
    double lo_rows = 0, lo_rate = 0;
    for (const WeightSmRate& r : kWeightSmRate) {
        if (r.generation != generation || r.weights != cls) { continue; }
        if (r.cards < 2) { transferred = true; } // one card: its boards' estimate only
        if (rows <= r.rows) {
            if (lo_rows == 0) { return r.bytes_per_sm_clock; }
            const double t = std::log2(rows / lo_rows) / std::log2(r.rows / lo_rows);
            return lo_rate + t * (r.bytes_per_sm_clock - lo_rate);
        }
        lo_rows = r.rows;
        lo_rate = r.bytes_per_sm_clock;
    }
    return lo_rate;
}

// The seconds beyond their time at `share` of the DRAM rate a one-row step's named trunk linears take
// where their R8 instructions bound them (kR8DecodeIssue at kR8IssueRate); 0 on a generation without
// a rate, for a linear of no row (its read at the DRAM rate) and an MoE's routed experts.
double r8_issue_excess(const ModelFacts& model, const CardFacts& card, std::string_view generation,
                       double share, bool& transferred) noexcept {
    const R8IssueRate* rate = nullptr;
    for (const R8IssueRate& r : kR8IssueRate) {
        if (r.generation == generation) { rate = &r; }
    }
    if (rate == nullptr || card.sms <= 0 || card.clock_hz <= 0 || share <= 0) { return 0; }
    const double issue = card.sms * card.clock_hz * rate->warp_inst_per_sm_clock;
    double excess      = 0;
    bool used          = false;
    for (const LinearShape& l : model.linears) {
        if (l.expert || l.format.empty()) { continue; }
        for (const R8DecodeIssue& f : kR8DecodeIssue) {
            if (f.generation != generation || f.format != l.format) { continue; }
            const double bytes = l.per_token * l.n * l.k * f.bits / 8;
            const double extra = bytes / 1024 * f.warp_inst_per_kib / issue - bytes / (share * card.dram_bytes_per_s);
            if (extra > 0) {
                excess += extra;
                used = true;
            }
        }
    }
    if (used && rate->cards < 2) { transferred = true; }
    return excess;
}

// An MoE's routed banks' share of the DRAM rate at `rows` concurrent rows (kMoeRoutedEta: linear
// in log2 rows from kDramEta at one row), scaled by the generation's own DRAM share; a generation
// without rows takes Ada's, a row of one card marks it (transferred either way). By the kernel pair
// the op runs the routed stages on (`route`, the op's route query: #616 step 7): the generation's
// rows of that pair; a pair it has no rows of takes its measured pair's, transferred past one row
// (one row's share is kDramEta's whatever the pair). No `route` (not asked): the measured pair's.
double moe_routed_eta(std::string_view generation, const MoeStepRoute* route, double rows,
                      bool& transferred) noexcept {
    std::string_view gen = generation;
    const auto of_gen    = [&](const MoeRoutedEta& r) { return r.generation == gen; };
    if (std::none_of(std::begin(kMoeRoutedEta), std::end(kMoeRoutedEta), of_gen)) {
        gen         = kTransferGeneration;
        transferred = transferred || rows > 1;
    }
    const MoeRoutedEta& measured =
        *std::find_if(std::begin(kMoeRoutedEta), std::end(kMoeRoutedEta), of_gen);
    ExpertKernel gate_up = measured.gate_up, down = measured.down;
    if (route != nullptr) {
        const bool own = std::any_of(
            std::begin(kMoeRoutedEta), std::end(kMoeRoutedEta), [&](const MoeRoutedEta& r) {
                return of_gen(r) && r.gate_up == route->gate_up && r.down == route->down;
            });
        if (own) {
            gate_up = route->gate_up;
            down    = route->down;
        } else {
            transferred = transferred || rows > 1;
        }
    }
    const double scale = dram_eta(generation) / kDramEta;
    double lo_rows = 1, lo_eta = kDramEta;
    for (const MoeRoutedEta& r : kMoeRoutedEta) {
        if (r.generation != gen || r.gate_up != gate_up || r.down != down) { continue; }
        if (r.cards < 2 && rows > 1) { transferred = true; }
        if (rows <= r.rows) {
            const double t = std::log2(rows / lo_rows) / std::log2(r.rows / lo_rows);
            return scale * (lo_eta + t * (r.eta - lo_eta));
        }
        lo_rows = r.rows;
        lo_eta  = r.eta;
    }
    return scale * lo_eta;
}

// The kernels a step of `rows` rows launches (kDecodeLaunches by the family's layers): an MoE's
// family's MoE row (its graph whatever the quantization); else the family's row for the class; else
// the family's K-quant row, the family's other row, Qwen 3.5's row for the class, Qwen 3.5's
// first row, in that order (transferred).
struct StepKernels {
    double gemv  = 0;
    double small = 0;
};

// A row's kernels at the model's layers: the layers' share scales; the once-a-step kernels do not.
// A looped schedule launches a layer's kernels at every visit (ModelFacts::revisit_share: its
// census row counts the visits of its model).
StepKernels kernels_of(const ModelFacts& model, const DecodeLaunches& row, double rows, bool& transferred) noexcept {
    if (model.layers == 0) { transferred = true; } // unknown layers: the census model's
    const double scale =
        model.layers > 0 ? model.layers * (1 + model.revisit_share) / row.layers : 1.0;
    const int at       = rows <= 1 ? 0 : rows <= 4 ? 1 : 2;
    return {row.fixed_gemv + (row.gemv - row.fixed_gemv) * scale,
            row.fixed_small + (row.small[at] - row.fixed_small) * scale};
}

// The census of `family`'s decode graph at the model's layers.
StepKernels census_kernels(const ModelFacts& model, std::string_view family, WeightClass weights,
                           double rows, bool& transferred) noexcept {
    const auto find = [](std::string_view name, WeightClass w) -> const DecodeLaunches* {
        for (const DecodeLaunches& r : kDecodeLaunches) {
            if (!r.moe && r.family == name && r.weights == w) { return &r; } // a dense model's rows
        }
        return nullptr;
    };
    if (model.moe()) {
        for (const DecodeLaunches& r : kDecodeLaunches) {
            if (r.moe && r.family == family) { return kernels_of(model, r, rows, transferred); }
        }
        transferred = true; // an MoE without its graph's census: a dense row's launches
    }
    const DecodeLaunches* row = find(family, weights);
    if (row == nullptr) {
        transferred = true;
        row         = find(family, WeightClass::KQuant);
    }
    for (const DecodeLaunches& r : kDecodeLaunches) {
        if (row == nullptr && !r.moe && r.family == family) { row = &r; }
    }
    if (row == nullptr) { row = find(kDecodeLaunches[0].family, weights); }
    if (row == nullptr) { row = &kDecodeLaunches[0]; }
    return kernels_of(model, *row, rows, transferred);
}

// A step's kernels: the family's own census; a family without one that runs on another's graph
// (ModelFacts::decode_graph), that graph's and the kernels its own ops add, counted, not measured
// (transferred).
StepKernels step_kernels(const ModelFacts& model, WeightClass weights, double rows,
                         bool& transferred) noexcept {
    const bool own = std::any_of(std::begin(kDecodeLaunches), std::end(kDecodeLaunches),
                                 [&](const DecodeLaunches& r) { return r.family == model.family; });
    if (own || model.decode_graph.empty()) {
        return census_kernels(model, model.family, weights, rows, transferred);
    }
    transferred     = true;
    StepKernels out = census_kernels(model, model.decode_graph, weights, rows, transferred);
    out.gemv += model.added_weight_kernels;
    out.small += model.added_small_kernels;
    return out;
}

const PrefillEta* prefill_row(bool moe, std::string_view generation, Route route) noexcept {
    for (const PrefillEta& row : kPrefillEta) {
        if (row.moe == moe && row.generation == generation && row.route == route) { return &row; }
    }
    return nullptr;
}

bool has_prefill_rows(std::string_view generation) noexcept {
    return std::any_of(std::begin(kPrefillEta), std::end(kPrefillEta),
                       [&](const PrefillEta& row) { return row.generation == generation; });
}

namespace {

const GenerationRow* generation_named(std::string_view name) noexcept {
    for (const GenerationRow& row : kGenerations) {
        if (row.name == name) { return &row; }
    }
    return nullptr;
}

// The generation's BF16 MMA is composed from other instructions (Turing's f16 k8 pairs, Volta's
// FP32 FMAs: DeviceFeatures::mma_bf16_native false).
bool bf16_composed(const GenerationRow& row) noexcept {
    return !device_features_for(row.major, row.minor_lo).mma_bf16_native;
}

// Two generations run one BF16 tensor path: both compose it, or both run it natively at one rate.
bool same_bf16_path(const GenerationRow& a, const GenerationRow& b) noexcept {
    return bf16_composed(a) == bf16_composed(b) && (bf16_composed(a) || a.bf16 == b.bf16);
}

// A prefill row of one generation as another reads it. A BF16 row carried between the two composed
// generations keeps its throughput: it is re-expressed in the reader's BF16 unit (Turing's row
// against the spec 512 read by Volta against its fitted 1536, as both read it while Turing's row
// held the same 1536, #781). Every other row is carried as its share of the peak, as before.
double carried_eta(const PrefillEta& row, std::string_view reader) noexcept {
    const GenerationRow* from = generation_named(row.generation);
    const GenerationRow* to   = generation_named(reader);
    if (row.route != Route::Bf16 || from == nullptr || to == nullptr || from == to ||
        !bf16_composed(*from) || !bf16_composed(*to) || to->bf16 <= 0) {
        return row.eta;
    }
    return row.eta * from->bf16 / to->bf16;
}

} // namespace

// The generation whose prefill rows one without its own takes: kTransferGeneration, unless another
// generation with rows runs the same BF16 tensor path (same_bf16_path: Volta's composed one is
// Turing's; the native ones at the same rate per SM) and the transfer generation does not.
std::string_view prefill_stand_in(std::string_view generation) noexcept {
    const GenerationRow* own      = generation_named(generation);
    const GenerationRow* transfer = generation_named(kTransferGeneration);
    if (own != nullptr && (transfer == nullptr || !same_bf16_path(*transfer, *own))) {
        for (const GenerationRow& row : kGenerations) {
            if (row.name != generation && same_bf16_path(row, *own) && has_prefill_rows(row.name)) {
                return row.name;
            }
        }
    }
    return kTransferGeneration;
}

// The prefill efficiency of (kind, generation, route): its own row, else its kind's on the
// transfer generation; a route its kind has no row for takes its kind's int8 row times the dense
// rows' ratio of the two routes (the route's cost is the kernels', not the model kind's); else the
// dense row, an MoE's times its kind's ratio to the dense row on the transfer generation (the
// grouped GEMMs' cost against the dense ones' is the kernels', as above); another generation's:
// prefill_stand_in's. `transferred` when not its own.
double prefill_eta(bool moe, std::string_view generation, Route route, bool& transferred) noexcept {
    const Route base            = route == Route::Fp4 ? Route::Int8 : route;
    const std::string_view away = prefill_stand_in(generation);
    transferred                 = transferred || route == Route::Fp4;
    // A generation's own rows first, its route's or its int8 row at the dense rows' ratio (Volta's
    // exact route: its int8 row times Turing's ratio, not Turing's exact row); then the stand-in's.
    for (const std::string_view gen : {generation, away}) {
        if (const PrefillEta* row = prefill_row(moe, gen, base)) {
            transferred = transferred || gen != generation || row->cards < 2;
            return carried_eta(*row, generation);
        }
        const PrefillEta* own_int8 = prefill_row(moe, gen, Route::Int8);
        if (own_int8 == nullptr) { continue; }
        for (const std::string_view dense_gen : {gen, generation, away}) {
            const PrefillEta* dense_route = prefill_row(false, dense_gen, base);
            const PrefillEta* dense_int8  = prefill_row(false, dense_gen, Route::Int8);
            if (dense_route != nullptr && dense_int8 != nullptr) {
                transferred = true;
                return own_int8->eta * carried_eta(*dense_route, generation) / dense_int8->eta;
            }
        }
    }
    const PrefillEta* transfer_moe   = prefill_row(true, kTransferGeneration, Route::Int8);
    const PrefillEta* transfer_dense = prefill_row(false, kTransferGeneration, Route::Int8);
    const double kind = moe && transfer_moe != nullptr && transfer_dense != nullptr
                            ? transfer_moe->eta / transfer_dense->eta
                            : 1.0;
    if (moe && kind != 1.0) {
        // The dense model's efficiency on this route, as a dense model resolves it (its own int8
        // row at the dense ratio before a stand-in's route row), at the kind's ratio.
        bool dense_transferred = false;
        transferred            = true;
        return prefill_eta(false, generation, route, dense_transferred) * kind;
    }
    for (const std::string_view gen : {generation, away}) {
        if (const PrefillEta* row = prefill_row(false, gen, base)) {
            transferred = true;
            return carried_eta(*row, generation) * kind;
        }
    }
    transferred = true;
    return kPrefillEta[2].eta;
}

double exact_eta(std::string_view generation, bool& transferred) noexcept {
    const RouteEta* row = generation_row_of(kExactComputeEta, generation, transferred);
    return row != nullptr ? row->eta : kExactComputeEta[0].eta;
}

// The kKvSmRate row of `model`'s family, full-layer geometry and `kv` on `generation` (nullptr:
// none, the codec's factor stands).
const KvSmRate* kv_sm_rate(const ModelFacts& model, std::string_view generation,
                           KvCacheStorage kv) noexcept {
    const double full_heads =
        model.full_layers > 0 && model.full_head_dim > 0
            ? std::round(model.full_attention_width / (model.full_layers * 2 * model.full_head_dim))
            : 0;
    for (const KvSmRate& r : kKvSmRate) {
        if (r.generation == generation && r.family == model.family && r.kv == kv &&
            r.head_dim == model.full_head_dim && r.heads == full_heads &&
            r.kv_heads == model.full_kv_heads) {
            return &r;
        }
    }
    return nullptr;
}

double kv_read_factor(std::string_view generation, KvCacheStorage kv, bool& transferred) noexcept {
    if (kv == KvCacheStorage::Int8Group64) { return 1.0; } // the reference codec
    for (const std::string_view gen : {generation, kTransferGeneration}) {
        for (const KvReadFactor& row : kKvReadFactor) {
            if (row.generation == gen && row.kv == kv) {
                transferred = transferred || gen != generation;
                return row.factor;
            }
        }
    }
    transferred = true;
    return 1.0;
}

// The measured term of (axis, value) of `family` on `generation`: its own row, else the model
// constant's.
const KldTerm* measured_term(Axis axis, std::string_view value, std::string_view generation,
                             std::string_view family) noexcept {
    const KldTerm* constant = nullptr;
    for (const KldTerm& term : kKldTerms) {
        if (term.family != family || term.axis != axis || term.value != value) { continue; }
        if (term.generation == generation) { return &term; }
        if (term.generation.empty()) { constant = &term; }
    }
    return constant;
}

bool family_measured(std::string_view family) noexcept {
    return std::any_of(std::begin(kKldTerms), std::end(kKldTerms),
                       [&](const KldTerm& t) { return t.family == family; });
}

// The worst measured term of an axis: an unmeasured value never counts as more accurate.
double worst_term(Axis axis) noexcept {
    double worst = 0;
    for (const KldTerm& term : kKldTerms) {
        if (term.axis == axis) { worst = std::max(worst, term.kld); }
    }
    return worst;
}

double attention_eta(std::string_view generation, bool& transferred) noexcept {
    for (const std::string_view gen : {generation, prefill_stand_in(generation)}) {
        for (const GenerationEta& row : kPrefillAttentionEta) {
            if (row.generation == gen) {
                transferred = transferred || gen != generation || row.cards < 2;
                return row.eta;
            }
        }
    }
    transferred = true;
    return kPrefillAttentionEta[0].eta;
}

// What a prompt's tokens run of the model's linears and of its attention, all but the last one
// (ModelFacts::prompt_params): less than 1 for Gemma 4 E2B and E4B, 15 and 24 of whose 35 and 42
// layers have keys of their own.
double prompt_linears_share(const ModelFacts& model) noexcept {
    return model.prompt_params > 0 && model.prompt_params < model.active_params
               ? model.prompt_params / model.active_params
               : 1;
}

double prompt_attention_share(const ModelFacts& model) noexcept {
    const double own    = model.full_layers + model.sliding_layers;
    const double attend = model.full_attending_layers + model.sliding_attending_layers;
    return own > 0 && attend > own ? own / attend : 1;
}

// The seconds a prompt of n tokens spends in attention over itself: a token at position t attends
// over t positions on the full layers and min(t, window) on the sliding ones, 2 flops each per
// width, at the BF16 tensor rate.
double attention_seconds(const ModelFacts& model, const CardFacts& card, double n,
                         bool& transferred) noexcept {
    if (n <= 0) { return 0; }
    const double w       = model.window;
    const double full    = n * n / 2;
    const double sliding = w <= 0 || n <= w ? n * n / 2 : n * w - w * w / 2;
    const double flops   = 2 * (model.full_attention_width * full + model.sliding_attention_width * sliding);
    return flops / (attention_eta(generation_of(card), transferred) * peak(card, Route::Bf16));
}

// An MoE's prefill share at a chunk (kMoeChunkShare, linear in log2 of the tokens each expert takes).
double chunk_share(const ModelFacts& model, std::uint32_t chunk) noexcept {
    const double x = static_cast<double>(chunk) * model.experts_per_token / std::max(model.experts, 1);
    const std::size_t n = std::size(kMoeChunkShare);
    if (x <= kMoeChunkShare[0].tokens_per_expert) { return kMoeChunkShare[0].share; }
    for (std::size_t i = 1; i < n; ++i) {
        const ChunkShare& lo = kMoeChunkShare[i - 1];
        const ChunkShare& hi = kMoeChunkShare[i];
        if (x <= hi.tokens_per_expert) {
            const double t = std::log2(x / lo.tokens_per_expert) /
                             std::log2(hi.tokens_per_expert / lo.tokens_per_expert);
            return lo.share + t * (hi.share - lo.share);
        }
    }
    return kMoeChunkShare[n - 1].share;
}

// The quantization term at `bits` (choice_constants.h kQuantKld) and what it rests on. A point is
// these weights' measurement only when `files` are the very file measured at its bits (#299: a label and its
// bits also match another repository's quantization, or files of unknown identity); the same
// family's point of the label at the same bits is then a proxy for them, its value the same.
// Otherwise log KLD is linear in bits between the two measured points around `bits`; below the
// measured range, the lowest pair's slope; above it, a straight line to 0 at the reference's bits;
// at or above them, 0. The reference's own label is 0 on any model (the curve is against it).
struct QuantKld {
    double kld        = 0;
    Evidence evidence = Evidence::Interpolated;
};

// The model whose curve kQuantKld holds, by its weights (ModelFacts::params), or none.
const QuantKldModel* quant_kld_model(double params) noexcept {
    for (const QuantKldModel& m : kQuantKldModels) {
        if (std::abs(m.params - params) < 0.5) { return &m; }
    }
    return nullptr;
}

// A point decides on two cards, or on one where its model records its reference's checksum (a
// model constant: another card's run checks it against the same reference NLL).
bool point_counts(const QuantKldPoint& p) noexcept {
    if (p.cards >= kQuantKldCards) { return true; }
    const QuantKldModel* m = quant_kld_model(p.params);
    return m != nullptr && m->reference_nll > 0;
}

QuantKld quant_kld(double bits, std::string_view label, std::string_view files, bool same_family,
                   double params) {
    // The model's own curve where kQuantKld holds one (#618 step 9), else the default's (the 9B's):
    // another model of the family, or another family, reads that one.
    const QuantKldModel* own  = same_family ? quant_kld_model(params) : nullptr;
    const double curve_params = own != nullptr ? own->params : kQuantKldDefaultParams;
    double reference_bits     = 0;
    std::vector<const QuantKldPoint*> points;
    for (const QuantKldPoint& p : kQuantKld) {
        if (std::abs(p.params - curve_params) >= 0.5) { continue; }
        // A point that does not count (point_counts) is neither the label's value nor a curve
        // point: an output-affecting choice rests on two cards (AGENTS.md) or on a checked
        // reference. The reference is 0 by definition.
        if (p.kld > 0 && !point_counts(p)) { continue; }
        // A point stands for its bits alone: the same file counted at other bits (an artifact's
        // tensors apart from a drafter's) takes the interpolation, as before (#299 changes no value).
        const bool same_bits  = std::abs(p.bits_per_weight - bits) < 0.05;
        const bool same_file  = !files.empty() && files == p.file && same_bits;
        // A label's point stands for the same family at the same bits (another model's Q4_K_M has
        // other bits per weight and takes the interpolation).
        const bool same_label = same_family && !label.empty() && p.label == label && same_bits;
        if (p.kld <= 0 && p.label == label) {
            return {0, same_file ? Evidence::Measured : Evidence::Reference};
        }
        if (same_file || same_label) { return {p.kld, same_file ? Evidence::Measured : Evidence::Proxy}; }
        if (p.kld <= 0) {
            reference_bits = std::max(reference_bits, p.bits_per_weight);
        } else {
            points.push_back(&p);
        }
    }
    if (bits >= reference_bits || points.empty()) { return {}; }
    if (points.size() == 1) { return {points.front()->kld}; }
    std::sort(points.begin(), points.end(),
              [](const QuantKldPoint* a, const QuantKldPoint* b) { return a->bits_per_weight < b->bits_per_weight; });
    if (const QuantKldPoint& top = *points.back(); bits > top.bits_per_weight) {
        return {top.kld * (reference_bits - bits) / (reference_bits - top.bits_per_weight)};
    }
    std::size_t i = 0;
    while (i + 2 < points.size() && points[i + 1]->bits_per_weight <= bits) { ++i; }
    const QuantKldPoint& lo = *points[i];
    const QuantKldPoint& hi = *points[i + 1];
    const double t = (bits - lo.bits_per_weight) / (hi.bits_per_weight - lo.bits_per_weight);
    return {std::exp(std::log(lo.kld) + t * (std::log(hi.kld) - std::log(lo.kld)))};
}

bool qwen_family(const ModelFacts& model) noexcept {
    return model.family == "qwen3_5_text" || model.family == "qwen3_5_moe_text" ||
           model.family == "qwen4_moe_text";
}

std::string activation_name(ActivationMode mode) {
    return mode == ActivationMode::Exact ? "exact" : mode == ActivationMode::Int8 ? "int8" : "fast";
}

// The canonical enumeration of each axis (the order allowed_axes lists them in): a value not in
// it goes last in its own order; a value listed twice once.
constexpr KvCacheStorage kKvTieOrder[] = {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64,
                                          KvCacheStorage::Fp8E4M3Row256, KvCacheStorage::Fp8KeyNvfp4Value,
                                          KvCacheStorage::Nvfp4Group16};
constexpr ActivationMode kActivationTieOrder[] = {ActivationMode::Fast, ActivationMode::Exact,
                                                  ActivationMode::Int8};

template <typename T, std::size_t N>
void canonical(std::vector<T>& values, const T (&order)[N]) {
    const auto rank = [&](T v) {
        return static_cast<std::size_t>(std::find(std::begin(order), std::end(order), v) - std::begin(order));
    };
    std::stable_sort(values.begin(), values.end(), [&](T a, T b) { return rank(a) < rank(b); });
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

// The order among candidates: the larger worth, then the longer context held (held_context), then
// the enumeration order. The context per stream a candidate holds: its own, or the context of the
// pool the rule keeps for a drafter of none (#1349: the pool rule priced that pool's fewer contexts
// against plain decode's over the mix, so a tie at the asked streams does not price them again).
std::uint32_t held_context(const Scored& s) noexcept {
    return s.pool_contexts > 0 ? std::max(s.own_context, s.pool_context) : s.own_context;
}

bool better(const Scored& a, std::size_t ia, const Scored& b, std::size_t ib) {
    if (std::abs(a.worth - b.worth) > kWorthTie) { return a.worth > b.worth; }
    if (held_context(a) != held_context(b)) { return held_context(a) > held_context(b); }
    return ia < ib;
}

std::string fixed(double value, int digits) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(digits) << value;
    return out.str();
}

// What a scored candidate holds, as its OwnContextFn answered.
OwnContext held_of(const Scored& s) noexcept {
    OwnContext out(s.own_context);
    out.pool_contexts = s.pool_contexts;
    out.pool_context  = s.pool_context;
    out.chunk         = s.served_chunk;
    out.survival      = s.survival_context;
    out.longest       = s.longest;
    return out;
}

} // namespace

// What linear_prefill and prefill_attention_tiled_seconds answered, by what a candidate changes of
// what they read; the model, the card and the quantization stay.
class PrefillRates {
public:
    // The class and the banks' GEMM of a candidate's view of the quantization (prefill_quant), its
    // route and activations, the chunk's tokens, and whether the tiles price it.
    using Linears =
        std::tuple<WeightClass, ExpertBanks, Route, ActivationMode, std::uint32_t, bool>;
    using Attention = std::tuple<KvCacheStorage, double, std::uint32_t>; // the prompt, the chunk

    template <typename Work>
    double of(const Linears& asked, bool& transferred, const Work& work) {
        return kept(linears_, asked, transferred, work);
    }

    template <typename Work>
    double of(const Attention& asked, bool& transferred, const Work& work) {
        return kept(attention_, asked, transferred, work);
    }

private:
    struct Answer {
        double value     = 0;
        bool transferred = false;
    };

    template <typename Key, typename Work>
    static double kept(std::map<Key, Answer>& answers, const Key& asked, bool& transferred,
                       const Work& work) {
        auto it = answers.find(asked);
        if (it == answers.end()) {
            Answer answer;
            answer.value = work(answer.transferred);
            it           = answers.emplace(asked, answer).first;
        }
        transferred = transferred || it->second.transferred;
        return it->second.value;
    }

    std::map<Linears, Answer> linears_;
    std::map<Attention, Answer> attention_;
};

namespace {

// The request mix's time a candidate is weighed by: request_seconds at the asked streams, a
// drafter's as plain decode's there over the mean of what the drafter saves at each load the server
// runs up to them (server_loads, by load_weight in ln: DECISIONS 117's price of one drafter
// against another). Priced at the asked streams alone, a drafter that its load table turns plain
// there weighed nothing and lost to plain decode for its memory, though it is the lighter loads
// that it saves most at. `asked`, where given: the time at the asked streams alone.
double weighed_seconds(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                       const Candidate& c, const Task& task, SpeedBasis* basis, PrefillRates* rates,
                       double* asked = nullptr) {
    if (c.drafter == 0) {
        const double plainly = request_seconds(model, card, quant, c, task, basis, rates);
        if (asked != nullptr) { *asked = plainly; }
        return plainly;
    }
    Candidate bare                         = c;
    bare.drafter                           = 0;
    const std::vector<std::uint32_t> loads = server_loads(task.concurrency);
    double plain = 0, saved = 0; // the last load's, the asked streams; ln over the loads
    for (std::size_t i = 0; i < loads.size(); ++i) {
        Task at        = task;
        at.concurrency       = loads[i];
        plain          = request_seconds(model, card, quant, bare, at, nullptr, rates);
        const double drafted = request_seconds(model, card, quant, c, at, basis, rates);
        saved += load_weight(loads, i) * std::log(plain / drafted);
        if (asked != nullptr) { *asked = drafted; }
    }
    return plain / std::exp(saved);
}

// Drafter `d`'s price over the server's loads and at the asked one, in ln (`d` 1-based).
spec::OverLoads drafter_loads(const ModelFacts& model, std::size_t d) {
    const double mean = std::log(model.drafter_load_price[d - 1]);
    return {mean, model.drafter_asked_price.size() == model.drafters.size()
                      ? std::log(model.drafter_asked_price[d - 1])
                      : 0.0};
}

// Whether a start takes what of Auto's steps its choice holds: the context a drafter leaves is then
// weighed against the time it saves (context_wait). An asked context is held or not, a pinned pool
// is the same beside every candidate, and the quantization rule compares its rows by their steps.
bool weighs_context(const Task& task) noexcept {
    return task.contexts.size() > 1 && !task.first_step && !task.pool_pinned;
}

// What the request mix waits for context beside `c`, in ln of its time (DECISIONS 295). Its long
// requests fill Auto's first step (DECISIONS 73). Where every stream cannot have that much at once
// they take turns in the pool, and a stream alone works them through in parts: each takes the step
// over what a stream has as many times as long. Where the pool has less for each stream than the
// mix's requests hold on average, fewer requests run than there are streams, and every one waits,
// the short ones too.
double context_wait(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                    const Candidate& c, const Task& task, const OwnContext& held,
                    PrefillRates& rates) {
    const std::uint32_t streams = std::max<std::uint32_t>(task.concurrency, 1);
    const std::uint32_t pool    = held.longest != 0 ? held.longest : held.survival;
    const double each           = std::max(held.tokens, pool / streams);
    const std::uint32_t lp      = task.long_prompt();
    if (!weighs_context(task) || lp == 0 || each == 0) { return 0; }
    const double turns = kMixLongRequests / (kMixShortRequests + kMixLongRequests) *
                         std::log(std::max(1.0, task.asked_context() / each));
    if (streams == 1) { return turns; }
    // The time each kind holds its tokens.
    const double brief = kMixShortRequests * single_request_seconds(model, card, quant, c, task,
                                                                    task.prompt, nullptr, &rates);
    const double full =
        kMixLongRequests * single_request_seconds(model, card, quant, c, task, lp, nullptr, &rates);
    const double mean =
        (brief * (task.prompt + task.answer) + full * (lp + task.answer)) / (brief + full);
    return std::max(turns, std::log(mean / each));
}

// The prefill chunk a scored candidate runs.
std::uint32_t chunk_of(const Scored& s) noexcept {
    return s.served_chunk != 0 ? s.served_chunk : s.candidate.chunk;
}

// What `s` loses of the request mix to a prefill chunk narrower than `wide`, in ln: a drafter's
// price over the loads (drafter_loads) is of the decode alone, and one that only fits beside a
// narrow chunk takes longer over every prompt.
spec::OverLoads narrow_chunk_cost(const ModelFacts& model, const CardFacts& card,
                                  const QuantOption& quant, const Scored& s, std::uint32_t wide,
                                  const Task& task, PrefillRates& rates) {
    if (chunk_of(s) >= wide) { return {}; }
    Candidate c = s.candidate;
    spec::OverLoads own, widest;
    c.chunk     = chunk_of(s);
    own.mean    = weighed_seconds(model, card, quant, c, task, nullptr, &rates, &own.asked);
    c.chunk     = wide;
    widest.mean = weighed_seconds(model, card, quant, c, task, nullptr, &rates, &widest.asked);
    return {std::log(own.mean / widest.mean), std::log(own.asked / widest.asked)};
}

// `rates`: of the model on its card; `reference_rates`: of the reference model on its own.
Scored score(const ModelFacts& model, const ModelFacts& reference_model, const CardFacts& card,
             const std::optional<Reference>& ref, const QuantOption& quant, const Candidate& c,
             const Task& task, const OwnContextFn& own_context, PrefillRates& rates,
             PrefillRates& reference_rates) {
    Scored s;
    s.candidate   = c;
    if (c.drafter > 0 && c.drafter <= model.drafters.size()) { s.drafter = model.drafters[c.drafter - 1].label; }
    const OwnContext held = own_context ? own_context(c) : OwnContext{};
    s.own_context         = held.tokens;
    s.pool_contexts       = held.pool_contexts;
    s.pool_context        = held.pool_context;
    s.survival_context    = held.survival;
    s.longest             = held.longest;
    // Priced at the chunk the admitting plan runs where it is narrower (OwnContext::chunk): a
    // drafter on a rung below the floor quality prefills in narrower chunks (#1389).
    Candidate priced = c;
    if (held.chunk > 0 && held.chunk < c.chunk) {
        s.served_chunk = held.chunk;
        priced.chunk   = held.chunk;
    }
    s.speed        = speed_of(model, card, quant, priced, task.concurrency,
                              task.prompt + task.answer / 2.0, task.prompt, &rates);
    s.accuracy    = accuracy_of(model, quant, c, card);
    s.prefill_band = prefill_band_of(model, card, quant, priced, s.speed.basis, task.prompt);
    s.seconds      = weighed_seconds(model, card, quant, priced, task, nullptr, &rates);
    if (ref) {
        s.decision_seconds = weighed_seconds(reference_model, ref->card, quant, priced, task,
                                             &s.decision_basis, &reference_rates, &s.asked_seconds);
        s.worth = -std::log(s.decision_seconds) - task.accuracy_weight * s.accuracy.kld;
    }
    return s;
}

} // namespace

double kernel_cost_seconds(const KernelCost& row, int major, int minor, bool gemv, bool* rebased) {
    const double measured = gemv ? row.gemv : row.small;
    if (major == row.major && minor == row.minor) return measured;
    // The card's own first: most boards off the census architectures have no launch facts.
    const std::optional<double> own = launch_share(major, minor, gemv);
    if (!own) return measured;
    const std::optional<double> census = launch_share(row.major, row.minor, gemv);
    if (!census) return measured;
    if (rebased != nullptr) { *rebased = true; }
    return measured - *census + *own;
}

bool is_qwen_family(const ModelFacts& model) noexcept { return qwen_family(model); }

Coupled coupled_storages(const ModelFacts& model, KvCacheStorage kv, ActivationMode activations,
                         const Pins& pins) noexcept {
    Coupled out{KvCacheStorage::BFloat16, RecurrentStateStorage::FP32};
    const bool narrow_kv = kv != KvCacheStorage::BFloat16;
    out.ring = pins.ring.value_or(model.window > 0 && model.fp8_ring && narrow_kv
                                      ? KvCacheStorage::Fp8E4M3Row256
                                      : KvCacheStorage::BFloat16);
    if (model.recurrent) {
        out.state = pins.state.value_or(activations == ActivationMode::Exact || !narrow_kv
                                            ? RecurrentStateStorage::FP32
                                            : RecurrentStateStorage::FP16);
    }
    return out;
}

Route route_of(const QuantOption& quant, ActivationMode activations, const CardFacts& card) noexcept {
    if (activations == ActivationMode::Exact) { return Route::Bf16; }
    if (quant.nvfp4) {
        return activations == ActivationMode::Fast && card.fp4 ? Route::Fp4 : Route::Int8;
    }
    return quant.int8_route ? Route::Int8 : Route::Bf16;
}

namespace {

// The quantization as a candidate's prefill reads it: under --activations int8 the start runs
// every routed bank at AllowA8 (models::effective_policy), so the banks' GEMM is their formats'
// (QuantOption::expert_banks_int8, #769).
QuantOption prefill_quant(const QuantOption& quant, ActivationMode activations) {
    QuantOption out = quant;
    if (activations == ActivationMode::Int8 && quant.expert_banks_int8) {
        out.expert_banks = *quant.expert_banks_int8;
    }
    return out;
}

// A linear's weight format: as the file names it, else the label's where that is one format alone.
std::optional<QType> linear_format(const LinearShape& l, const QuantOption& quant) {
    if (!l.format.empty()) { return find_format(l.format); }
    const std::optional<std::set<QType>> label = label_formats(quant.label);
    if (!label || label->size() != 1) { return std::nullopt; }
    return *label->begin();
}

// The kernel the selector runs a trunk linear's prefill call of `tokens` tokens on
// (ModelFacts::prefill_routes, #613 PR-9); Unknown where none is asked: no query, an expert's bank
// (its route is QuantOption::expert_banks), exact
// activations (the 16-bit route, priced as such), Volta (its prefill is its CUTLASS route's,
// volta_linears_seconds, DECISIONS 70), or a linear whose format neither the file nor the label
// names. Of an NVFP4 quantization and of one off the int8 route (BF16, FP8) the wide tile alone is
// an answer (decisions 446, 448, 449), and none where NVFP4's prompts run W4A4, which the query
// does not ask for: their other routes keep the shares' price.
PrefillKernel selected_kernel(const ModelFacts& model, const QuantOption& quant,
                              const CardFacts& card, const LinearShape& l, double tokens,
                              ActivationMode activations) {
    if (!model.prefill_routes || l.expert ||
        (quant.nvfp4 && route_of(quant, activations, card) == Route::Fp4) ||
        activations == ActivationMode::Exact || tokens <= 0 ||
        (card.major == 7 && card.minor < 5)) {
        return PrefillKernel::Unknown;
    }
    LinearShape asked = l;
    if (asked.format.empty()) {
        const std::optional<QType> format = linear_format(l, quant);
        if (!format) { return PrefillKernel::Unknown; }
        asked.format = std::string(format_facts(*format).name);
    }
    const PrefillKernel kernel =
        model.prefill_routes(asked, static_cast<std::uint32_t>(std::ceil(tokens)), activations);
    const bool tile_alone = quant.nvfp4 || !quant.int8_route;
    return tile_alone && kernel != PrefillKernel::Wide ? PrefillKernel::Unknown : kernel;
}

// The share of the trunk's linear weights (a token's: n x k x per_token) the selector runs on a
// 16-bit kernel at a prefill call of `tokens` tokens (selected_kernel); 0 where none is asked.
double a16_weight_share(const ModelFacts& model, const QuantOption& quant, const CardFacts& card,
                        double tokens, ActivationMode activations) {
    if (!model.prefill_routes) { return 0; }
    double a16 = 0, all = 0;
    for (const LinearShape& l : model.linears) {
        const double weights = l.n * l.k * l.per_token;
        all += weights;
        if (selected_kernel(model, quant, card, l, tokens, activations) == PrefillKernel::A16) {
            a16 += weights;
        }
    }
    return all > 0 ? a16 / all : 0;
}

// The flops of a prefill's linears that no tile law prices, each at its activations' share of the
// generation's peak (prefill_eta's dense rows): a format no law reads (DECISIONS 66), and a linear
// the selector runs on another kernel than the law assumes and the choice has no law for (#613
// PR-9), a 16-bit kernel's at the BF16 share.
struct ShareFlops {
    double a8  = 0;
    double a16 = 0;
};

// Their seconds; nullopt where a share they need has no rate.
std::optional<double> share_seconds(const ShareFlops& flops, const CardFacts& card) {
    const std::string_view gen = generation_of(card);
    double seconds             = 0;
    for (const auto& [f, route] :
         {std::pair{flops.a8, Route::Int8}, std::pair{flops.a16, Route::Bf16}}) {
        if (f <= 0) { continue; }
        bool share_transferred = false;
        const double rate = prefill_eta(false, gen, route, share_transferred) * peak(card, route);
        if (rate <= 0) { return std::nullopt; }
        seconds += f / rate;
    }
    return seconds;
}

// A dense model's int8 route on the int8 tiles (Q8 weights): the tile's clock count at the model's
// hidden width (2 x 64 x 64 operations a tile over c0 + K c1 SM-clocks, against the s8 rate a
// SM-clock), Turing's measured row, else the generation's int8 row, transferred.
double tiles_eta(const CardFacts& card, double hidden, bool& transferred) noexcept {
    const std::string_view generation = generation_of(card);
    for (const TilesEta& row : kPrefillTilesEta) {
        if (row.generation != generation) { continue; }
        // One card: its boards' estimate only; a lent row: another generation's (#300).
        transferred = transferred || row.cards < 2 || !generation_known(card.major, card.minor);
        const double s8 = generation_row(card.major, card.minor).s8;
        if (row.c1 > 0 && hidden > 0 && s8 > 0) {
            return 2.0 * 64 * 64 / ((row.c0 / hidden + row.c1) * s8);
        }
        if (row.eta > 0) { return row.eta; }
        break;
    }
    transferred = true;
    return prefill_eta(false, generation, Route::Int8, transferred);
}

// A chunk of `tokens` on the int8 route by its tiles and the small kernels beside them (DECISIONS 66:
// prefill_linears_seconds, prefill_small_seconds), seconds; 0 where either has no row (the shares
// below stand). One card's census of the small kernels prices only its own boards.
double tiled_chunk_seconds(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                           Route route, double tokens, bool& transferred,
                           ActivationMode activations);

// The linears' prefill rate (tokens a second) with chunks of `filled` tokens: by the tiles where
// they have a row (`tiles`; decode's compute bound keeps the shares), else the generation's share
// of the peak, an MoE's chunk filling its experts only as far as its tokens reach (its share of the
// saturated rate). On the share, the linears the selector runs on a 16-bit kernel (#613 PR-9,
// a16_weight_share) take the BF16 share of their weights' flops, Transferred.
// The parameters a token computes over: the layers it runs and the output head; a looped schedule
// (ModelFacts::revisit_share) its layers once more a revisit.
double token_params(const ModelFacts& model) noexcept {
    const double once = model.active_params > 0 ? model.active_params : model.params;
    return once + model.revisit_share * std::max(0.0, once - model.head_params);
}

// The row of a prompt's linears under exact activations on the 16-bit ring (kPrefillExactEta): null
// where the ring does not run or nobody measured it.
const PrefillExactEta* exact_prefill_row(const ModelFacts& model, const QuantOption& quant,
                                         std::string_view generation) noexcept {
    if (quant.nvfp4 ? model.moe() : quant.weights == WeightClass::Q8 || !quant.int8_route) {
        return nullptr;
    }
    const ExactPrefill kind = quant.nvfp4   ? ExactPrefill::Nvfp4
                              : model.moe() ? ExactPrefill::Moe
                                            : ExactPrefill::Dense;
    for (const PrefillExactEta& row : kPrefillExactEta) {
        if (row.generation == generation && row.kind == kind) { return &row; }
    }
    return nullptr;
}

double linear_prefill_now(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                          Route route, std::uint32_t filled, bool& transferred,
                          ActivationMode activations, bool tiles) {
    // A prefill of banks on a kept format the file does not tell (Gemma 4's GGUF MXFP4 experts,
    // QuantOption::expert_banks_assumed) is Transferred on every path: the tiles, and the share
    // below where the tiles have no row or the linears beside the banks are not Q8. (`tiles` off:
    // decode's compute bound, which reads no prefill route.)
    if (tiles && model.moe() && quant.expert_banks_assumed) { transferred = true; }
    if (tiles && filled > 0) {
        const double seconds =
            tiled_chunk_seconds(model, card, quant, route, filled, transferred, activations);
        if (seconds > 0) { return filled / seconds; }
    }
    const double params = token_params(model);
    if (params <= 0) { return 0; }
    const std::string_view gen = generation_of(card);
    // Decode's compute bound (`tiles` off) stays with the register tiles' rows.
    const PrefillExactEta* const exact = tiles && activations == ActivationMode::Exact
                                             ? exact_prefill_row(model, quant, gen)
                                             : nullptr;
    if (exact != nullptr) {
        transferred = transferred || exact->cards < 2 || !generation_known(card.major, card.minor);
    }
    const double eta = exact != nullptr ? exact->eta
                       : route == Route::Int8 && quant.weights == WeightClass::Q8 && !model.moe()
                           ? tiles_eta(card, model.hidden, transferred)
                           : prefill_eta(model.moe(), gen, route, transferred);
    double rate = eta * peak(card, route) / (2 * params);
    if (tiles && route != Route::Bf16) {
        if (const double a16 = a16_weight_share(model, quant, card, filled, activations); a16 > 0) {
            const double a16_rate = prefill_eta(model.moe(), gen, Route::Bf16, transferred) *
                                    peak(card, Route::Bf16) / (2 * params);
            transferred = true;
            rate        = rate > 0 && a16_rate > 0 ? 1 / ((1 - a16) / rate + a16 / a16_rate) : 0;
        }
    }
    if (model.moe() && model.experts_per_token > 0) {
        rate *= chunk_share(model, filled);
    }
    return rate;
}

// The same, asked of `rates` where given.
double linear_prefill(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                      Route route, std::uint32_t filled, bool& transferred,
                      ActivationMode activations, PrefillRates* rates, bool tiles = true) {
    const auto work = [&](bool& moved) {
        return linear_prefill_now(model, card, quant, route, filled, moved, activations, tiles);
    };
    if (rates == nullptr) { return work(transferred); }
    return rates->of(
        PrefillRates::Linears{quant.weights, quant.expert_banks, route, activations, filled, tiles},
        transferred, work);
}

// prefill_attention_tiled_seconds likewise.
double tiled_attention(const ModelFacts& model, const CardFacts& card, KvCacheStorage kv,
                       double prompt, std::uint32_t chunk, bool& transferred, PrefillRates* rates) {
    const auto work = [&](bool& moved) {
        return prefill_attention_tiled_seconds(model, card, kv, prompt, chunk, &moved);
    };
    if (rates == nullptr) { return work(transferred); }
    return rates->of(PrefillRates::Attention{kv, prompt, chunk}, transferred, work);
}

// A dense model's Q8_0 / K-quant linears on Volta's CUTLASS route (kVoltaPrefillCost); 0 for another
// class or a K-quant label without its format.
double volta_linears_seconds(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                             double tokens, bool* transferred) noexcept {
    const VoltaPrefillCost& cost = kVoltaPrefillCost;
    double decode                = 0;
    if (quant.weights == WeightClass::Q8) {
        decode = cost.q8;
    } else if (quant.weights == WeightClass::KQuant) {
        // The label's K-quant format (label_formats: Q4_K_M's Q4_K).
        if (const std::optional<std::set<QType>> label = label_formats(quant.label)) {
            for (const auto& [q, d] :
                 {std::pair{QType::GGML_Q4_K, cost.q4k}, std::pair{QType::GGML_Q5_K, cost.q5k},
                  std::pair{QType::GGML_Q6_K, cost.q6k}}) {
                if (label->count(q) > 0) { decode = d; }
            }
        }
    }
    if (decode <= 0) { return 0; }
    // CUTLASS is built for sm_70 alone (CMakeLists.txt): sm_72's tree runs the tiles and the scalar path.
    if (card.major != 7 || card.minor != 0 || tokens < kVoltaCutlassMinTokens) { return 0; }
    if (decode != cost.q6k && tokens < kVoltaCopyMinTokens && card.dram_bytes_per_s < kVoltaCopyMinDramBps) {
        return 0;
    }
    if (transferred != nullptr && cost.cards < 2) { *transferred = true; }
    const double sms = card.sms, slots = 2 * card.sms;
    double clocks = 0, bytes = 0;
    for (const LinearShape& l : model.linears) {
        const double step = std::max(256.0, std::floor(kVoltaChunkBytes / (l.k * 2) / 128) * 128);
        for (double r0 = 0; r0 < l.n; r0 += step) {
            const double rows  = std::min(step, l.n - r0);
            const double tiles = std::ceil(tokens / 128) * std::ceil(rows / 128);
            clocks += l.per_token * (std::ceil(tiles / slots) * 2 * l.k * cost.tile_step + rows * l.k * decode / sms);
        }
        bytes += l.per_token * tokens * l.k * 4; // the cast to FP16
        if (l.gated) {
            bytes += l.per_token * tokens * l.n / 2 * 10;
        } else if (l.n != model.hidden) { // a fused projection's epilogue (a plain one the GEMM stores)
            bytes += l.per_token * tokens * l.n * 6;
        }
    }
    return clocks / card.clock_hz + bytes / (dram_eta("volta") * card.dram_bytes_per_s);
}

// The generation's tile row of `kernel` (kTileCost), nullptr where it has none.
const TileCost* tile_cost(std::string_view generation, TileKernel kernel) noexcept {
    for (const TileCost& row : kTileCost) {
        if (row.generation == generation && row.kernel == kernel) { return &row; }
    }
    return nullptr;
}

// A grid of `ctas` tiles' time in tiles: its rounds of SMs x resident CTAs, each `resident` tiles'
// time; a grid of no more CTAs than SMs runs one a SM alone (kLoneTile).
double tile_rounds(const TileCost& c, double ctas, double sms) noexcept {
    const double resident = std::max(c.resident, 1);
    return resident > 1 && ctas <= sms ? kLoneTile : std::ceil(ctas / (sms * resident)) * resident;
}

// The FP16 tile's row where a prompt's routed bank runs on it (ops/moe prefill_fp16_authority: the
// generation's formats at the K steps they have, but under exact activations), else nullptr.
const TileCost* fp16_bank_cost(const ModelFacts& model, const LinearShape& l,
                               const QuantOption& quant, std::string_view generation,
                               ActivationMode activations) {
    const TileCost* cost = tile_cost(generation, TileKernel::Fp16);
    if (cost == nullptr || activations == ActivationMode::Exact) { return nullptr; }
    const std::optional<QType> format = linear_format(l, quant);
    const int step = format ? ops::detail::moe::moe_wide_step(*format, generation == "gb20x") : 0;
    return step > 0 && std::fmod(l.k, step) == 0 ? cost : nullptr;
}

// A trunk linear on the tiles of `c` over a chunk of `tokens` (64 tokens x 64 rows a tile, the
// whole K deep: DECISIONS 66), seconds.
double trunk_tile_seconds(const LinearShape& l, const TileCost& c, const CardFacts& card,
                          double tokens) noexcept {
    const double tile = (c.c0 + l.k * c.c1) / card.clock_hz;
    return l.per_token * tile_rounds(c, std::ceil(tokens / 64) * std::ceil(l.n / 64), card.sms) *
           tile;
}

// A trunk linear on the wide tile (kWideTileCost) over a chunk of `tokens`, seconds. A generation
// without a row takes Blackwell's, `transferred`.
double wide_seconds(const LinearShape& l, const QuantOption& quant, const CardFacts& card,
                    double tokens, bool* transferred) {
    using namespace ops::detail::generic;
    const WideTileCost* cost = nullptr;
    for (const WideTileCost& row : kWideTileCost) {
        if (row.generation == generation_of(card)) { cost = &row; }
    }
    if (transferred != nullptr && (cost == nullptr || cost->cards < 2)) { *transferred = true; }
    if (cost == nullptr) { cost = std::end(kWideTileCost) - 1; }
    const WideBoard board = wide_board(std::max(static_cast<int>(card.sms), 1), card.l2_bytes,
                                       card.dram_bytes_per_s, card.clock_hz);
    // A pass at a time: each ends in a wave of its own.
    const auto pass = [&](int width) {
        const int superblocks = wide_superblocks(std::max(static_cast<int>(l.k), 1));
        return width > 0
                   ? wide_clocks(wide_grid(static_cast<int>(l.n), superblocks, width, board), board)
                   : 0;
    };
    const int whole = static_cast<int>(std::ceil(tokens));
    const auto clocks =
        whole / kWidePassTokens * pass(kWidePassTokens) + pass(whole % kWidePassTokens);
    const std::optional<QType> format = linear_format(l, quant);
    const bool nibbles                = format == QType::GGML_Q4_K || format == QType::GGML_Q4_0;
    return l.per_token * ((nibbles ? 1 : kWideOtherFormat) * cost->clocks *
                              static_cast<double>(clocks) / card.clock_hz +
                          2 * 2 * l.k * tokens / (cost->copy * card.dram_bytes_per_s));
}

// Whether a linear's file names Q8_0 for it (q8_g32_fp16: the W4A8 int8 tile's codec,
// q8_prefill_a8).
bool q8_linear(const LinearShape& l) noexcept {
    return !l.format.empty() && find_format(l.format) == QType::Q8_G32_FP16;
}

// Where the selector runs a trunk linear on another kernel than `assumed`, the one a tile law
// prices it by (#613 PR-9): the linear priced on the selector's route instead, its seconds added to
// `seconds` where the choice has a law for that route (a Q8_0 linear's int8 tile on the W4A8
// tiles, kTileCost), else its flops to `shares` at its activations' share. A Q8_0 linear the law
// prices at its file's K step (`assumed` MMQ or the K-quant W4A8 tiles) takes its int8 tile where
// the selector runs the W4A8 tiles. False where the law's kernel stands: not asked, or the
// selector's answer is `assumed` on the law's own tile. `transferred` as the law the linear moves
// to says (its row's cards, as the int8 tiles' own path reads it), and always for a share.
bool priced_off_route(const ModelFacts& model, const QuantOption& quant, const CardFacts& card,
                      const LinearShape& l, double tokens, ActivationMode activations,
                      PrefillKernel assumed, bool own_tile, double& seconds, ShareFlops& shares,
                      bool* transferred) {
    const PrefillKernel kind = selected_kernel(model, quant, card, l, tokens, activations);
    if (kind == PrefillKernel::Unknown || (kind == assumed && own_tile)) { return false; }
    if (kind == PrefillKernel::Wide) {
        seconds += wide_seconds(l, quant, card, tokens, transferred);
        return true;
    }
    if (kind == PrefillKernel::W4a8 && q8_linear(l)) {
        if (const TileCost* int8 = tile_cost(generation_of(card), TileKernel::Int8)) {
            if (transferred != nullptr && int8->cards < 2) { *transferred = true; }
            seconds += trunk_tile_seconds(l, *int8, card, tokens);
            return true;
        }
    }
    if (transferred != nullptr) { *transferred = true; }
    (kind == PrefillKernel::A16 ? shares.a16 : shares.a8) += 2 * l.per_token * tokens * l.k * l.n;
    return true;
}

// A dense model's K-quant or IQ4_XS linears on ggml's matrix kernel (kMmqTileCost) where the card's
// nearest measured board takes it, else on the W4A8 tiles (kW4a8KquantCost); 0 where the generation
// has no row or a linear's format was not read. A linear the selector runs on another kernel
// (priced_off_route) is priced on it.
double mmq_linears_seconds(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                           double tokens, bool* transferred, ActivationMode activations) {
    const ::ninferno::Board board{card.major, card.minor, card.sms, card.l2_bytes / (1 << 20),
                                card.dram_bytes_per_s / 1e9};
    const bool mmq             = measured::mmq_prefill_pays(board);
    if (mmq && tokens < kMmqMinTokens) { return 0; } // a call under the prefill band: not read (the share)
    const std::string_view gen = generation_of(card);
    const MmqTileCost* cost    = nullptr;
    for (const MmqTileCost& row : mmq ? std::span<const MmqTileCost>(kMmqTileCost) : std::span<const MmqTileCost>(kW4a8KquantCost)) {
        if (row.generation == gen) { cost = &row; }
    }
    if (cost == nullptr) { return 0; }

    // The formats whose K step the row reads, their bits a weight from the format facts (a block's
    // bytes over its values). Q3_K: a Q3_K mix (WeightClass::Other), its K step read on the
    // census's Q3_K_M calls. IQ4_XS: an IQ4_XS file (WeightClass::IQ4), its step read on the
    // census's calls (IQ4_NL: not read). Q4_1: a Q4_1 file (WeightClass::Other), its step read
    // where the census was (q41; else not read).
    struct Format {
        QType q;
        double step;
    };

    const Format formats[] = {{QType::GGML_Q3_K, cost->q3},      {QType::GGML_Q4_K, cost->q4},
                              {QType::GGML_Q5_K, cost->q5},      {QType::GGML_Q6_K, cost->q6},
                              {QType::GGML_IQ4_XS, cost->iq4xs}, {QType::GGML_Q4_1, cost->q41}};
    const double q6k_bits  = ggml_bits_per_value(QType::GGML_Q6_K);
    // A linear's format as its file names it (artifact::format_name); none where not named.
    const auto format_of = [](const LinearShape& l) -> std::optional<QType> {
        return l.format.empty() ? std::nullopt : find_format(l.format);
    };
    // Where the file names its linears' formats each takes its own (an unread one: the share), whatever
    // the class (UD-Q4_K_XL: IQ4 by its iq4_xs tensors). Else another class's label (Other: a format
    // beside the label's own) is priced only as a Q3_K mix, an IQ4_XS label only as its class's.
    const bool named = std::any_of(model.linears.begin(), model.linears.end(),
                                   [](const LinearShape& l) { return !l.format.empty(); });
    // The format the file is priced as: where it names its linears' formats, the read format of
    // most of their weights (a Q8_0 or 16-bit linear among them takes its step); else the label's
    // (label_formats: a hub row's Q4_K_M, Q3_K_M, IQ4_XS or Q4_1), its bits a weight past that
    // format's toward Q6_K.
    const Format* format = nullptr;
    if (named) {
        double most = 0;
        for (const Format& f : formats) {
            double weights = 0;
            for (const LinearShape& l : model.linears) {
                if (format_of(l) == f.q) { weights += l.per_token * l.k * l.n; }
            }
            if (weights > most) { most = weights, format = &f; }
        }
    } else if (const std::optional<std::set<QType>> label = label_formats(quant.label)) {
        for (const Format& f : formats) {
            if (label->count(f.q) > 0) { format = &f; }
        }
    }
    const Format* const iq4xs = &formats[4];
    const Format* const q41   = &formats[5];
    // A codebook IQ linear's step on this generation's tile (kMmqIqStep; MMQ only, the W4A8 tiles run
    // none), nullptr where not read.
    const auto iq_step = [&](std::string_view name) -> const MmqIqStep* {
        if (!mmq) { return nullptr; }
        for (const MmqIqStep& row : kMmqIqStep) {
            if (row.generation == gen && row.format == name) { return &row; }
        }
        return nullptr;
    };
    const bool reads_iq =
        named && std::any_of(model.linears.begin(), model.linears.end(),
                             [&](const LinearShape& l) { return iq_step(l.format) != nullptr; });
    // A file of codebook IQ linears and none of those formats: the IQ steps alone, its Q8_0 and
    // 16-bit linears at no step (the share).
    static constexpr Format kNoFormat{QType::BF16, 0};
    if (format == nullptr && reads_iq) { format = &kNoFormat; }
    if (format == nullptr || (format->step <= 0 && !reads_iq) ||
        (!named && (format == iq4xs ? quant.weights != WeightClass::IQ4
                                    : format != q41 && quant.weights != WeightClass::KQuant &&
                                          ggml_bits_per_value(format->q) >= 4))) {
        return 0;
    }
    const double bits = ggml_bits_per_value(format->q);
    const double toward =
        bits < q6k_bits ? std::clamp((quant.bits_per_weight - bits) / (q6k_bits - bits), 0.0, 1.0)
                        : 0;
    const double sms = card.sms, label_step = format->step + (cost->q6 - format->step) * toward;
    // A linear whose file names its format takes that format's step. Else the file's: its bits
    // toward Q6_K stand for the mix where no linear is named (the label's); where the file names
    // them (its Q6_K parts priced as theirs), its format's own step (a Q8_0 or 16-bit linear among
    // them).
    bool reads_q41            = false; // a Q4_1 linear's step, read on q41_cards cards
    bool reads_iq_transferred = false; // an IQ linear's step read on one card
    const auto step_of        = [&](const LinearShape& l) {
        const std::optional<QType> q = format_of(l);
        for (const Format& f : formats) {
            if (q == f.q) {
                reads_q41 = reads_q41 || &f == q41;
                return f.step;
            }
        }
        if (const MmqIqStep* row = iq_step(l.format)) {
            reads_iq_transferred = reads_iq_transferred || row->cards < 2;
            return row->step;
        }
        // A format not read (IQ4_NL: a 64 x 64 W4A8 tile; MXFP4, NVFP4: their block-scaled routes):
        // none (the share, with_unread). Q8_0 and 16-bit linears among the named ones take the
        // file's step where the selector is not asked (asked: their own routes, priced_off_route).
        if (!l.format.empty() && q != QType::Q8_G32_FP16 && q != QType::BF16) { return 0.0; }
        reads_q41 = reads_q41 || format == q41;
        return named ? format->step : label_step;
    };
    double clocks = 0, bytes = 0, launch_s = 0;
    // A linear of a format not read takes the share (the dense int8 prefill rate on its flops) beside
    // the read ones' tiles: one such tensor no longer drops the whole file's tiles for the share
    // (Qwen3.8 27B UD-Q6_K, two IQ4_NL ffn_gate of 400 linears: 3975 tokens/s on the RTX 4090 against
    // 3166 measured; its MMQ tiles 562 ms against the census's 587). None read: 0, the share whole.
    double unread_flops = 0;
    // The linears the selector runs on another kernel than the tiles' (priced_off_route): the
    // seconds of those the choice has a law for, the shares of the rest.
    double moved_seconds = 0;
    ShareFlops moved;
    const auto with_unread = [&](double seconds) {
        if (transferred != nullptr && seconds > 0 && ((reads_q41 && cost->q41_cards < 2) || reads_iq_transferred)) {
            *transferred = true;
        }
        seconds += moved_seconds;
        ShareFlops shares = moved;
        shares.a8 += unread_flops;
        if (seconds <= 0 || (shares.a8 <= 0 && shares.a16 <= 0)) {
            return seconds > 0 ? seconds : 0.0;
        }
        if (transferred != nullptr) { *transferred = true; }
        const std::optional<double> share = share_seconds(shares, card);
        return share ? seconds + *share : 0.0;
    };
    // The W4A8 tiles from 128 tokens (kW4a8WideMinTokens; a narrower call takes the 64-row, 32-row or
    // vector kernels, not read: the share) on sm_120 (sm_121 runs Q4_K / Q6_K on the classic tile).
    // A Q3_K label whose linears are not named: its Q3_K and Q4_K parts take two tiles (the share).
    if (!mmq && (tokens < kW4a8KquantTokens || card.major != 12 || card.minor != 0 ||
                 (bits < 4 && !named))) {
        return 0;
    }
    if (transferred != nullptr && cost->cards < 2) { *transferred = true; }
    if (!mmq) { // the W4A8 tiles: a call's grid of 128-token x 64-row tiles, a tile a CTA in rounds
        for (const LinearShape& l : model.linears) {
            if (priced_off_route(model, quant, card, l, tokens, activations, PrefillKernel::W4a8,
                                 !q8_linear(l), moved_seconds, moved, transferred)) {
                continue;
            }
            const double step = step_of(l);
            if (step <= 0) {
                unread_flops += 2 * l.per_token * tokens * l.k * l.n;
                continue;
            }
            // A Q3_K file's linear of no K format (Q3_K .. Q6_K, the first four of `formats`): its
            // step is the 64 x 64 tile's (the share).
            const std::optional<QType> q = format_of(l);
            const bool k_format =
                std::any_of(formats, formats + 4, [&](const Format& f) { return q == f.q; });
            if (bits < 4 && !k_format) { return 0; }
            if (q == QType::GGML_Q3_K) { // the classic 64 x 64 tile, two a SM (kW4a8Q3kTile)
                const double tiles = std::ceil(l.n / kW4a8Q3kTile) * std::ceil(tokens / kW4a8Q3kTile);
                clocks += l.per_token * std::ceil(tiles / (kW4a8Q3kResident * sms)) * l.k * step;
                continue;
            }
            const double tiles = std::ceil(l.n / kW4a8KquantRows) * std::ceil(tokens / kW4a8KquantTokens);
            clocks += l.per_token * std::ceil(tiles / sms) * (cost->c0 + l.k * step);
        }
        return with_unread(clocks / card.clock_hz);
    }
    for (const LinearShape& l : model.linears) {
        if (priced_off_route(model, quant, card, l, tokens, activations, PrefillKernel::Mmq, true,
                             moved_seconds, moved, transferred)) {
            continue;
        }
        // A gated pair runs as two grids of n / 2 rows; its SwiGLU writes one row of the two.
        const double grids = l.gated ? 2 : 1, n = l.n / grids, step = step_of(l);
        if (step <= 0) {
            unread_flops += 2 * l.per_token * tokens * l.k * l.n;
            continue;
        }
        // The format the kernel's table is chosen by (mmq_columns::work_tiles_format): the
        // linear's own, else the file's (Q4_K, Q6_K). A name the matrix kernel does not run
        // (bf16, q8_g32_fp16) has no tile of its own (widest_tile: 128).
        const QType q = l.format.empty() ? format->q : find_format(l.format).value_or(QType::BF16);
        const bool measured_format = mmq_columns::work_tiles_format(q, card.major, card.minor);
        // A guard for a future Q2_K step row: today step_of prices Q2_K as the int8 share, so no
        // Q2_K linear reaches here (cost_route, ops/generic/generic_cost.cpp, has the live cap).
        // The widest tile the card's shared memory holds for the linear's format (a label's
        // format: its tile's, Q3_K .. Q4_1 of `formats`).
        const int widest = mmq_columns::widest_tile(q, card.major, card.minor);
        // One grid's shape on this card: what a generation with a launch law prices the widths by
        // (core/mmq_columns.h width_cost, the kernel's own ranking).
        const mmq_columns::LaunchFacts facts{static_cast<int>(n), static_cast<int>(l.k), card.sms,
                                             card.clock_hz, card.dram_bytes_per_s};
        const MmqLaunchLaw* law = mmq_columns::launch_law(card.major, card.minor, measured_format);
        // The counted unit (ops/generic/mmq_unit.h, #613 PR-5), the selector's switch
        // (mmq_unit::counted): the release engine's mul_mat_q counts for the card's arch and its
        // isa_probe facts; the fixup's graph node from the launch facts.
        // On the architectures it was scored on alone (mmq_unit::counted_board).
        const std::optional<mmq_unit::CountedBoard> counted_board =
            mmq_unit::counted_board(card.major, card.minor);
        for (double done = 0; done < tokens; done += kMmqSliceTokens) {
            const double t = std::min(kMmqSliceTokens, tokens - done);
            // The column tile the kernel's table takes (core/mmq_columns.h).
            const int width      = mmq_columns::pick(static_cast<int>(t), card.major, card.minor,
                                                     measured_format, widest, facts);
            const double columns = width;
            const std::optional<double> counted =
                counted_board
                    ? mmq_unit::launch_seconds(counted_board->arch, q, counted_board->isa,
                                               facts.rows, facts.k, static_cast<int>(t), width,
                                               card.sms, card.clock_hz, card.dram_bytes_per_s,
                                               counted_board->node_seconds)
                    : std::nullopt;
            if (counted) {
                // The launch's units at the counted unit, its fixup and graph node inside.
                launch_s += grids * l.per_token * (*counted + counted_board->node_seconds);
            } else if (law != nullptr && mmq_columns::priced(facts)) {
                // The launch the kernel runs (DECISIONS 78): its longest CTA's units at the
                // format's 128-column step scaled by the law's unit share, the fixup's bytes and
                // its launch where it splits tiles.
                const mmq_columns::ColumnLaunch launch = mmq_columns::launch_of(
                    facts.rows, facts.k, static_cast<int>(t), width, card.sms);
                const double waves = launch.split ? 1.0 : std::ceil(launch.tiles / sms);
                clocks += grids * l.per_token *
                          (cost->c0 * waves + launch.units * mmq_columns::kUnitK * step *
                                                  mmq_columns::unit_share(launch, *law));
                if (launch.fixup) {
                    bytes += grids * l.per_token * mmq_columns::fixup_bytes(launch);
                    launch_s += grids * l.per_token * law->launch_seconds;
                }
            } else {
                const double tiles = std::ceil(n / kMmqTile) * std::ceil(t / columns);
                const double waves = std::ceil(tiles / sms);
                const double k_step =
                    l.k * step *
                    mmq_columns::step_share(
                        width, mmq_columns::tile_fixed(card.major, card.minor, measured_format));
                if (100 * tiles >= 90 * sms * waves) {
                    clocks += grids * l.per_token * waves * (cost->c0 + k_step);
                } else { // stream-k: the SMs share the tiles' K steps; the fixup adds the split
                         // tiles
                    clocks += grids * l.per_token * (cost->c0 + tiles * k_step / sms);
                    bytes += grids * l.per_token * sms * kMmqTile * columns * 4 * 2;
                }
            }
            bytes += l.per_token * t * (grids * l.k * kMmqInputBytes + l.n * kMmqOutputBytes + n * kMmqWrittenBytes);
        }
    }
    return with_unread(clocks / card.clock_hz + bytes / card.dram_bytes_per_s + launch_s);
}

} // namespace

double prefill_linears_seconds(const ModelFacts& model, const CardFacts& card,
                               const QuantOption& quant, double tokens, bool* transferred,
                               ActivationMode activations) {
    if (model.linears.empty() || tokens <= 0 || card.sms <= 0 || card.clock_hz <= 0 ||
        card.dram_bytes_per_s <= 0) {
        return 0;
    }
    const bool moe = model.moe() && model.experts_per_token > 0;
    // A dense model whose every linear the selector runs on the wide tile: its law alone, whatever
    // the quantization's class. Where some take other kernels the laws below price each on its own.
    if (!moe) {
        double seconds = 0;
        bool all = true, read = false;
        for (const LinearShape& l : model.linears) {
            if (selected_kernel(model, quant, card, l, tokens, activations) !=
                PrefillKernel::Wide) {
                all = false;
                break;
            }
            seconds += wide_seconds(l, quant, card, tokens, &read);
        }
        if (all) {
            if (transferred != nullptr && read) { *transferred = true; }
            return seconds;
        }
    }
    const std::string_view gen = generation_of(card);
    const auto cost            = [gen](TileKernel kernel) { return tile_cost(gen, kernel); };
    // The banks' GEMM (product/plan expert_prefill_of): MXFP4 takes the block-scaled MMA on
    // Blackwell, Ada converts it to int8. The linears beside them take the classic int8 tiles when
    // their weights are Q8_0; a K-quant's take a tile by format and card (generic_select.cpp
    // w4a8_ws_wins: Q6_K on Blackwell the 128 x 64 producer-warp tile), not yet priced.
    // A dense model's linears likewise: the int8 tiles for Q8_0 weights (q8_prefill_a8).
    // On RTX 30 and 40 a bank may take the FP16 tile instead, by its format (fp16_bank_cost).
    const bool fp16 =
        moe && std::all_of(model.linears.begin(), model.linears.end(), [&](const LinearShape& l) {
            return !l.expert || fp16_bank_cost(model, l, quant, gen, activations) != nullptr;
        });
    TileKernel banks = TileKernel::Int8; // with fp16 no price: each bank reads its own below
    switch (fp16 ? ExpertBanks::Int8 : moe ? quant.expert_banks : ExpertBanks::Int8) {
    case ExpertBanks::Int8: banks = TileKernel::Int8; break;
    case ExpertBanks::A16: banks = TileKernel::A16; break;
    case ExpertBanks::Mxfp4: banks = gen == "gb20x" ? TileKernel::Mx : TileKernel::Int8; break;
    case ExpertBanks::Unknown: return 0;
    }
    // A route on a kept format the file does not tell (Gemma 4's GGUF MXFP4 experts): its bytes
    // and kernel differ by what the loader keeps.
    if (moe && quant.expert_banks_assumed && transferred != nullptr) { *transferred = true; }
    if (!moe && gen == "volta") { return volta_linears_seconds(model, card, quant, tokens, transferred); }
    // A K-quant mix, an IQ4_XS file, or another class's label with a K-quant format in it (Q3_K_M:
    // mmq_linears_seconds reads the format, 0 for none).
    if (!moe && (quant.weights == WeightClass::KQuant || quant.weights == WeightClass::IQ4 ||
                 quant.weights == WeightClass::Other)) {
        const double mmq =
            mmq_linears_seconds(model, card, quant, tokens, transferred, activations);
        if (mmq > 0 || quant.weights == WeightClass::KQuant) { return mmq; }
    }
    if ((moe ? quant.rest_weights : quant.weights) != WeightClass::Q8) { return 0; }
    const TileCost* rest = cost(TileKernel::Int8);
    const TileCost* bank = cost(banks);
    if (rest == nullptr || bank == nullptr) { return 0; }
    if (transferred != nullptr && rest->cards < 2) { *transferred = true; }
    const double picks = moe ? model.experts_per_token : 1;
    const double slots = std::ceil(tokens) * picks;
    const double jobs  = moe ? std::ceil(slots / kExpertJobSlots) + std::min<double>(slots, model.experts) : 0;

    double seconds = 0, hidden = 0, moe_layers = 0;
    // A trunk linear the selector runs on another kernel than the int8 tile (priced_off_route): its
    // share beside the tiles.
    ShareFlops moved;
    for (const LinearShape& l : model.linears) {
        if (l.expert && moe) {
            // A layer's bank is one call over its jobs; the gate and up come first (K the hidden).
            const TileCost* own = fp16_bank_cost(model, l, quant, gen, activations);
            const TileCost& c   = own != nullptr ? *own : *bank;
            const double tile   = (c.c0 + l.k * c.c1) / card.clock_hz;
            const double layers = l.per_token / picks;
            if (transferred != nullptr && c.cards < 2) { *transferred = true; }
            if (hidden == 0) { hidden = l.k, moe_layers = layers; }
            seconds += layers * tile_rounds(c, jobs * std::ceil(l.n / c.rows), card.sms) * tile;
        } else if (!priced_off_route(model, quant, card, l, tokens, activations,
                                     PrefillKernel::W4a8, true, seconds, moved, transferred)) {
            seconds += trunk_tile_seconds(l, *rest, card, tokens);
        }
    }
    // The routing gathers every pick's token row into its expert's run and scatters the result
    // back: 16-bit rows of the hidden width, read and written, a layer.
    seconds += moe_layers * tokens * picks * hidden * 2 * 2 / (dram_eta(gen) * card.dram_bytes_per_s);
    // No linear left on a tile (every one moved to a share): 0, the share whole (linear_prefill),
    // as mmq_linears_seconds gives where none is read.
    if (seconds <= 0) { return 0; }
    if (moved.a8 > 0 || moved.a16 > 0) {
        const std::optional<double> share = share_seconds(moved, card);
        return share ? seconds + *share : 0;
    }
    return seconds;
}

double prefill_small_seconds(const ModelFacts& model, const CardFacts& card, double tokens) noexcept {
    if (tokens <= 0 || card.sms <= 0 || card.clock_hz <= 0 || card.dram_bytes_per_s <= 0) { return 0; }
    const std::string_view gen = generation_of(card);
    for (const SmallKernelCost& row : kSmallKernelCost) {
        if (row.generation != gen) { continue; }
        const double scan  = tokens * model.recurrent_state_elements * row.scan_clocks / (card.sms * card.clock_hz);
        const double bytes = tokens * model.layers * model.hidden * row.pass_bytes;
        return scan + bytes / card.dram_bytes_per_s;
    }
    return 0;
}

namespace {

// CTAs of `seconds` each, dealt in issue order to `slots` places, each to the one that frees first:
// when the last frees.
double deal(const std::vector<double>& ctas, int slots) {
    std::vector<double> free(static_cast<std::size_t>(std::max(slots, 1)), 0.0);
    for (const double t : ctas) {
        std::pop_heap(free.begin(), free.end(), std::greater<>());
        free.back() += t;
        std::push_heap(free.begin(), free.end(), std::greater<>());
    }
    return *std::max_element(free.begin(), free.end());
}

// One layer's call of Gemma 4's prompt kernels, `n` tokens after `prefix`, as the launch deals its
// CTAs (ops/softmax_attention/gemma4/prompt_cut.h).
struct GemmaPromptLayer {
    bool sliding;
    int head_dim, window, group, kv_heads;
};

double gemma_prompt_call_seconds(const GemmaPromptCost& cost, const CardFacts& card,
                                 const GemmaPromptLayer& layer, int prefix, int n) {
    using namespace ::ninferno::ops;
    const int keys = prefix + n; // of the call's last row
    const bool cut = gemma4_prompt_cuts(layer.head_dim, layer.window, keys);
    const Gemma4PromptSchedule plan =
        gemma4_prompt_schedule(layer.head_dim, n, layer.group, layer.kv_heads, keys, card.sms,
                               gemma4_rows_turned_on(card.major * 10 + card.minor));
    const bool narrow    = plan.rows == kGemma4PromptNarrowRows;
    const double share   = !narrow ? 1.0 : layer.sliding ? cost.sliding_narrow : cost.full_narrow;
    const double start   = share * (layer.sliding ? cost.sliding_start : cost.full_start);
    const double key     = share * (layer.sliding ? cost.sliding_key : cost.full_key);
    const int row_blocks = plan.items / layer.kv_heads;
    const int tokens     = std::max(plan.rows / layer.group, 1);
    // The keys of an item, whole tiles; a KV head's last rows first.
    const auto keys_of = [&](int item) {
        const int block = row_blocks - 1 - item % row_blocks;
        const int last  = prefix + std::min((block + 1) * tokens, n);
        const int first =
            layer.window > 0 ? std::max(0, prefix + block * tokens - layer.window + 1) : 0;
        return kGemma4PromptTileKeys *
               (div_up(last, kGemma4PromptTileKeys) - first / kGemma4PromptTileKeys);
    };
    // The keys and values that some row sees, a byte a value.
    const int seen    = layer.window > 0 ? std::min(keys, layer.window + n - 1) : keys;
    const double read = 2.0 * layer.head_dim * layer.kv_heads * seen /
                        (kGemmaPromptDramShare * card.dram_bytes_per_s);
    const auto call_seconds = [&](double clocks) {
        return kGemmaPromptLaunchSeconds + std::max(clocks / card.clock_hz, read);
    };
    std::vector<double> ctas;
    if (!cut) {
        for (int item = 0; item < plan.items; ++item) {
            ctas.push_back(start + key * keys_of(item));
        }
        // Two CTAs of 64 rows of heads of 256 share an SM (`pairs`: two of 16 as well); one alone
        // takes `lone` times the share of two.
        const double lone = layer.sliding && (!narrow || cost.pairs) ? cost.sliding_lone : 1.0;
        return call_seconds(
            std::max(deal(ctas, card.sms), lone * *std::max_element(ctas.begin(), ctas.end())));
    }
    for (int item = 0; item < plan.sweeps; ++item) {
        const int of = keys_of(item);
        ctas.push_back(start + key * of + cost.full_turn * (gemma4_prompt_blocks(of) - 1));
    }
    const int tail = plan.items - plan.sweeps;
    double clocks  = 0.0;
    int part       = 0;
    do {
        for (int at = 0; at < plan.a_launch && part < plan.parts; ++at, ++part) {
            const int of =
                keys_of(plan.sweeps + part % tail) - part / tail * kGemma4PromptBlockKeys;
            ctas.push_back(of > 0 ? start + key * std::min(of, kGemma4PromptBlockKeys) : 0.0);
        }
        clocks += deal(ctas, card.sms);
        ctas.clear();
    } while (part < plan.parts);
    return call_seconds(clocks);
}

// Gemma 4's attention by its CTAs: over FP8 rows the prompt kernel's where the generation has it
// (kGemmaPromptCost), else kGemmaAttentionCost's; a layer type whose tile was not read keeps its
// share, as attention_seconds prices it.
double gemma_attention_tiled_seconds(const ModelFacts& model, const CardFacts& card,
                                     KvCacheStorage kv_codec, double prompt, std::uint32_t chunk,
                                     bool* transferred) {
    const std::string_view gen = generation_of(card);
    const GemmaPromptCost* prompt_cost = nullptr;
    if (kv_codec == KvCacheStorage::Fp8E4M3Row256) {
        for (const auto& row : kGemmaPromptCost) {
            if (row.generation == gen) { prompt_cost = &row; }
        }
    }
    const GemmaAttentionCost* cost = nullptr;
    for (const GemmaAttentionCost& row : kGemmaAttentionCost) {
        if (row.generation == gen) { cost = &row; }
    }
    if (cost == nullptr || chunk == 0) { return 0; }
    const int cards = prompt_cost != nullptr ? prompt_cost->cards : cost->cards;
    if (transferred != nullptr && cards < 2) { *transferred = true; }
    bool share_transferred = false;
    const double share     = attention_eta(gen, share_transferred) * peak(card, Route::Bf16);
    // As the device launches it (ops/softmax_attention/gemma4 chain_pays): a lent row does not
    // carry the measured preference (#300).
    const bool chains      = attention_chain_measured(card.major, card.minor);
    const double window    = model.window;
    double seconds         = 0;
    const auto layer_type = [&](bool sliding) {
        const double own      = sliding ? model.sliding_layers : model.full_layers;
        const double attend   = sliding ? model.sliding_attending_layers : model.full_attending_layers;
        const double layers   = attend > 0 ? attend : own;
        const double width  = sliding ? model.sliding_attention_width : model.full_attention_width;
        const double dim    = sliding ? model.sliding_head_dim : model.full_head_dim;
        const double kv     = sliding ? model.sliding_kv_heads : model.full_kv_heads;
        if (layers <= 0 || width <= 0) { return; }
        const double heads = dim > 0 ? std::round(width / (layers * 2 * dim)) : 0;
        const double group = kv > 0 ? heads / kv : 0;
        if (prompt_cost != nullptr && dim == (sliding ? 256 : 512) && group >= 1 && group <= 32) {
            const GemmaPromptLayer layer{sliding, static_cast<int>(dim),
                                         sliding ? static_cast<int>(window) : 0,
                                         static_cast<int>(group), static_cast<int>(kv)};
            for (double prefix = 0; prefix < prompt; prefix += chunk) {
                seconds += layers * gemma_prompt_call_seconds(
                                        *prompt_cost, card, layer, static_cast<int>(prefix),
                                        static_cast<int>(std::min<double>(chunk, prompt - prefix)));
            }
            return;
        }
        const bool read    = sliding ? dim == 256 && group >= 1 && group <= 32 : dim == 512 && group == 16;
        if (!read) {
            // attention_seconds' pairs up to x tokens: x^2 / 2, past the window x w - w^2 / 2.
            const auto pairs = [&](double x) {
                return sliding && window > 0 && x > window ? x * window - window * window / 2 : x * x / 2;
            };
            seconds += 2 * width * pairs(prompt) / share;
            if (transferred != nullptr && share_transferred) { *transferred = true; }
            return;
        }
        const double tokens  = std::floor(32 / group); // a block's tokens (block_rows / G)
        const double per_key = (sliding ? cost->sliding : cost->full) / card.clock_hz;
        const double slots   = card.sms * (sliding ? 2.0 : 1.0);
        std::vector<double> ctas;
        for (double prefix = 0; prefix < prompt; prefix += chunk) {
            const double n      = std::min<double>(chunk, prompt - prefix);
            const double blocks = std::ceil(n / tokens) + 1;
            ctas.clear();
            for (double h = 0; h < kv; ++h) {
                for (double b = blocks - 1; b >= 0; --b) {
                    if (b * tokens >= n) { continue; } // the spare block past the rows: empty
                    double keys = prefix + std::min((b + 1) * tokens, n);
                    if (sliding && window > 0) { keys = std::min(keys, window); }
                    ctas.push_back(keys * per_key);
                }
            }
            // The launch's grid counts the spare block (launch.cu chain_pays), and a call of a decode's
            // width never chains (chain_plan).
            const double grid  = blocks * kv;
            const double waves = std::ceil(grid / slots);
            if (!sliding && chains && n > kGemmaChainMinTokens && grid < 0.9 * waves * slots) {
                double work = 0;
                for (const double t : ctas) { work += t; }
                seconds += layers * work / card.sms; // persistent: the work spread over the SMs
            } else {
                seconds += layers * deal(ctas, static_cast<int>(slots));
            }
        }
    };
    layer_type(true);
    layer_type(false);
    return seconds;
}

} // namespace

namespace {
double prefill_attention_tiled_seconds_now(const ModelFacts& model, const CardFacts& card,
                                           KvCacheStorage kv, double prompt, std::uint32_t chunk,
                                           bool* transferred);
} // namespace

double prefill_attention_tiled_seconds(const ModelFacts& model, const CardFacts& card, KvCacheStorage kv,
                                       double prompt, std::uint32_t chunk, bool* transferred) {
    if (prompt > 0 && card.sms > 0 && card.clock_hz > 0 && model.family == "gemma4_text") {
        return gemma_attention_tiled_seconds(model, card, kv, prompt, chunk, transferred);
    }
    // A pure function of what it reads below (the model's attention geometry, the board's SMs,
    // clock, bytes and generation, the codec, the prompt and the chunk), priced per candidate and
    // context a choice weighs: half of a --plan's time walked the same prompts' chunks again
    // (#1400). Computed once per key and thread; the key holds every input exactly.
    std::ostringstream spelled;
    spelled << std::hexfloat << model.family.size() << ':' << model.family << '|'
            << static_cast<double>(model.full_layers) << '|' << model.full_head_dim << '|'
            << model.sliding_attention_width << '|' << model.full_attention_width << '|'
            << model.full_kv_heads << '|' << card.sms << '|' << card.clock_hz << '|'
            << card.dram_bytes_per_s << '|' << card.l2_bytes << '|' << generation_of(card) << '|'
            << peak(card, Route::Bf16) << '|' << static_cast<int>(kv) << '|' << prompt << '|'
            << chunk;
    const std::string key = spelled.str();

    struct Priced {
        double seconds;
        bool transferred;
    };

    thread_local std::map<std::string, Priced, std::less<>> priced;
    if (const auto it = priced.find(key); it != priced.end()) {
        if (transferred != nullptr && it->second.transferred) { *transferred = true; }
        return it->second.seconds;
    }
    bool moved = false;
    const double seconds =
        prefill_attention_tiled_seconds_now(model, card, kv, prompt, chunk, &moved);
    if (priced.size() >= 4096) { priced.clear(); }
    priced.emplace(key, Priced{seconds, moved});
    if (transferred != nullptr && moved) { *transferred = true; }
    return seconds;
}

namespace {
const AttentionPromptCost* attention_prompt_cost(std::string_view generation,
                                                 KvCacheStorage kv) noexcept {
    for (const AttentionPromptCost& row : kAttentionPromptCost) {
        if (row.generation == generation && row.kv == kv) { return &row; }
    }
    return nullptr;
}

// The SM-clocks of a row of a call of Qwen4's sparse attention, `width` rows that end at `keys`, on
// a generation whose prompt kernel is priced (kQwen4PromptCost), or on Turing.
double qwen4_prompt_row_clocks(std::string_view generation, KvCacheStorage kv, int width,
                               double keys) noexcept {
    namespace ops     = ::ninferno::ops;
    const bool turing = generation == "turing";
    // A query row's clocks a key in the prompt kernel over a format.
    const auto key_clocks = [&](KvCacheStorage of) {
        if (turing) { return kQwen4TuringKeyClocks; }
        const AttentionPromptCost* cost = attention_prompt_cost(generation, of);
        return cost == nullptr ? 0.0 : cost->cta / ops::causal_prompt_ctas(of).rows / 2048;
    };
    // The keys that `rows` neighbours choose between them.
    const auto chosen_by = [&](int rows) {
        return std::min(keys, ops::kQwen4QsaRowKeys * std::pow(rows, kQwen4UnionGrowth));
    };
    const Qwen4PromptCost* cost = nullptr;
    for (const Qwen4PromptCost& row : kQwen4PromptCost) {
        if (row.kv == kv) { cost = &row; }
    }
    if (cost == nullptr) { return 0; }
    double row = 0;
    if (keys <=
        ops::kQwen4QsaDenseKeys) { // Turing's: elsewhere the prompt kernel's schedule has them
        row = ops::qwen4_qsa_seen_keys(width, keys) * key_clocks(kv);
    } else if (kv == KvCacheStorage::Int8Group64 && !turing) {
        row = cost->own * chosen_by(1) * key_clocks(kv);
    } else if (kv == KvCacheStorage::BFloat16 && !turing &&
               ops::qwen4_qsa_bf16_pairs_take(width, keys)) {
        row = cost->own * chosen_by(2) * key_clocks(kv);
    } else if (kv != KvCacheStorage::BFloat16 &&
               (turing || !ops::qwen4_qsa_fp8_masked_takes(width, keys))) {
        row = kQwen4UnionKey * chosen_by(ops::kQwen4QsaUnionRows) *
              key_clocks(KvCacheStorage::BFloat16);
    } else {
        row = (cost->seen * ops::qwen4_qsa_seen_keys(width, keys) + cost->chosen * chosen_by(1)) *
              key_clocks(kv);
    }
    return kQwen4PromptHeads * row;
}

double prefill_attention_tiled_seconds_now(const ModelFacts& model, const CardFacts& card,
                                           KvCacheStorage kv, double prompt, std::uint32_t chunk,
                                           bool* transferred) {
    const bool qwen4 = model.family == "qwen4_moe_text";
    if (prompt <= 0 || chunk == 0 || model.full_layers == 0 ||
        model.full_head_dim != kAttentionPromptHeadDim || model.sliding_attention_width > 0 ||
        (model.family.rfind("qwen3_5", 0) != 0 && !qwen4) || card.sms <= 0 || card.clock_hz <= 0) {
        return 0;
    }
    const AttentionPromptCost* cost = attention_prompt_cost(generation_of(card), kv);
    const int heads                 = static_cast<int>(
        std::round(model.full_attention_width / (model.full_layers * 2 * model.full_head_dim)));
    if (heads < 1 || (qwen4 && heads != kQwen4PromptHeads)) { return 0; }
    if (qwen4 && generation_of(card) == "turing") {
        if (transferred != nullptr) { *transferred = true; } // one board's
        double clocks = 0;
        for (double prefix = 0; prefix < prompt; prefix += chunk) {
            const int width = static_cast<int>(std::min<double>(chunk, prompt - prefix));
            clocks += width * qwen4_prompt_row_clocks("turing", kv, width, prefix + width);
        }
        return model.full_layers * clocks / card.sms / card.clock_hz;
    }
    if (cost == nullptr) { return 0; }
    if (transferred != nullptr && cost->cards < 2) { *transferred = true; }
    const int kv_heads = model.full_kv_heads > 0 ? static_cast<int>(std::round(model.full_kv_heads))
                                                 : std::min(heads, kAttentionPromptKvHeads);
    double sweeps      = 0; // in percent of a sweep's CTA over 2048 keys
    double sparse      = 0; // SM-clocks of Qwen4's rows past the keys they select whole
    for (double prefix = 0; prefix < prompt; prefix += chunk) {
        const int width = static_cast<int>(std::min<double>(chunk, prompt - prefix));
        const int keys  = static_cast<int>(prefix) + width;
        // The rows that the prompt kernel takes (TextContext::qwen4_dense_rows).
        const int past  = qwen4 ? std::max(keys - ::ninferno::ops::kQwen4QsaDenseKeys, 0) : 0;
        const int dense = past == 0                           ? width
                          : kv == KvCacheStorage::Int8Group64 ? std::max(width - past, 0)
                                                              : 0;
        if (dense < width) {
            sparse +=
                (width - dense) * qwen4_prompt_row_clocks(generation_of(card), kv, width, keys);
        }
        if (dense == 0) { continue; }
        const int seen = static_cast<int>(prefix) + dense;
        sweeps +=
            ::ninferno::ops::causal_prompt_schedule(::ninferno::ops::causal_prompt_ctas(kv), heads,
                                                    kv_heads, dense, seen, card.sms,
                                                    ::ninferno::ops::causal_prompt_workspace_bytes(
                                                        heads, kv_heads, dense, seen, card.sms))
                .cost;
    }
    return model.full_layers * (sweeps / 100 * cost->cta + sparse / card.sms) / card.clock_hz;
}
} // namespace

namespace {

double tiled_chunk_seconds(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                           Route route, double tokens, bool& transferred,
                           ActivationMode activations) {
    if (route != Route::Int8) { return 0; }
    bool tiles_transferred = false;
    const double linears =
        prefill_linears_seconds(model, card, quant, tokens, &tiles_transferred, activations);
    const double small     = linears > 0 ? prefill_small_seconds(model, card, tokens) : 0;
    if (small <= 0) { return 0; }
    transferred = transferred || tiles_transferred;
    const std::string_view gen = generation_of(card);
    for (const SmallKernelCost& row : kSmallKernelCost) {
        if (row.generation == gen) { transferred = transferred || row.cards < 2; }
    }
    return linears + small;
}

} // namespace

namespace {

// The calls a prefill runs after the prompt's chunks (ModelFacts::prompt_tail_calls): each a few
// tokens through every layer, a plain decode step's reads at the prompt's depth (DECISIONS 62:
// two such calls on Qwen3.5 9B, 2 x the weights over the DRAM rate predicted 22.5 / 11.3 / 12.7 ms
// on the RTX 4070 Ti / 4090 / 5070 Ti, the profiled tail 20.0 / 10.4 / 12.6). `transferred`: the
// one-row decode estimate it rests on is not Own.
double tail_calls_seconds(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                          const Candidate& candidate, double prompt, bool& transferred,
                          PrefillRates* rates) {
    if (model.prompt_tail_calls == 0) { return 0; }
    Candidate plain   = candidate;
    plain.drafter     = 0;
    const Speed speed = speed_of(model, card, quant, plain, 1, prompt, 0, rates);
    transferred       = transferred || speed.basis != SpeedBasis::Own;
    return speed.decode_per_stream > 0 ? model.prompt_tail_calls / speed.decode_per_stream : 0;
}

// The bytes of the output head that a plain step of `rows` requests does not read: the copy stands
// in for the rows that cannot win (ops::head_call). The drafters' gains are over that step
// (spec/round_cost.cpp, target_of), under `exact` over one that reads the head whole.
double head_bytes_left_out(const ModelFacts& model, const CardFacts& card,
                           ActivationMode activations, double rows) {
    if (model.bf16_head_rows <= 0 || activations == ActivationMode::Exact) { return 0; }
    const auto call = ops::head_call(
        ops::HeadPhase::PlainStep, QType::BF16, static_cast<std::int64_t>(model.bf16_head_rows),
        static_cast<std::int64_t>(model.hidden), static_cast<std::int64_t>(rows),
        device_features_for(card.major, card.minor).mma_bf16_native);
    return call.bound ? 2 * model.bf16_head_rows * model.hidden - static_cast<double>(call.bytes)
                      : 0;
}

} // namespace

Speed speed_of(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
               const Candidate& candidate, std::uint32_t concurrency, double context,
               std::uint32_t prompt, PrefillRates* rates) {
    Speed out;
    const std::string_view gen = generation_of(card);
    const Route route          = route_of(quant, candidate.activations, card);
    const double rows          = std::max<std::uint32_t>(concurrency, 1);
    const double params        = token_params(model);

    bool transferred = false;
    const double kv    = model.kv_bytes_per_token ? model.kv_bytes_per_token(candidate.kv) : 0;
    const double state = model.state_bytes ? model.state_bytes(candidate.state) : 0;
    const double ring  = model.ring_bytes_per_token ? model.ring_bytes_per_token(candidate.ring) : 0;
    const double window_rows = model.window > 0 ? std::min<double>(context, model.window) : 0;
    // A row's own reads: its KV over the context, its recurrent state (read and written), its ring.
    // A kernel the SMs bound (kKvSmRate: the family's own kernel, in place of the codec's factor
    // read on another family's) reads its KV no faster than SMs x clock x its rate, nor than the
    // DRAM: the KV counts as the bytes the DRAM reads in that time. Else the codec's factor
    // (kKvReadFactor: the generation's own row, else the transfer generation's, transferred).
    double kv_factor        = 0;
    const KvSmRate* sm_rate = kv_sm_rate(model, gen, candidate.kv);
    if (sm_rate != nullptr && card.sms > 0 && card.clock_hz > 0) {
        const double rate = candidate.activations == ActivationMode::Exact && sm_rate->exact > 0
                                ? sm_rate->exact
                                : sm_rate->bytes_per_sm_clock;
        kv_factor         = std::max(1.0, dram_eta(gen) * card.dram_bytes_per_s /
                                              (card.sms * card.clock_hz * rate));
        if (sm_rate->cards < 2) { transferred = true; }
    } else {
        kv_factor = kv_read_factor(gen, candidate.kv, transferred);
    }
    // Past the keys a sparse attention selects, a row reads those alone, and the index whole.
    const bool selects     = model.selected_keys > 0 && context > model.selected_keys;
    const double keys      = selects ? model.selected_keys : context;
    const double index     = selects ? context * model.index_bytes_per_token : 0;
    const double row_bytes = keys * kv * kv_factor + index + 2 * state + window_rows * ring;
    // The exact route's compute beyond the fast route's (choice_constants.h kExactComputeEta).
    const double exact = route == Route::Bf16 ? rows * 2 * params /
                                                    (exact_eta(gen, transferred) * peak(card, Route::Int8))
                                              : 0;
    if (route == Route::Fp4) { transferred = true; } // decodes as the int8 route (not measured)

    // A model from facts (choice_constants.h): the weights a step reads (not the input table, of
    // which it gathers one row, nor the MTP layers or own drafter plain decode leaves; an MoE's
    // routed banks at the share of them its rows route to, DECISIONS 65), at the share of the DRAM
    // rate C rows' reads reach, the rows' own reads, the launches; no less than the rows' flops at
    // the prefill route's rate.
    const double table = model.input_table_bytes > 0 ? model.input_table_bytes
                                                     : model.input_table_params * quant.bits_per_weight / 8;
    double weights     = std::max(0.0, quant.weight_bytes - table);
    // An MoE's routed banks: the experts any of the rows routes to, each read once, at their own
    // share of the DRAM rate (kMoeRoutedEta). Concurrent rows are separate requests and route
    // independently (1 - (1 - k/E)^C of the banks, which kMoeRoutedEta was fitted with; the
    // speculation round's rows, consecutive tokens of one text, read moe_call_spread's,
    // spec/moe_spread.h).
    double routed_read = 0;
    if (model.moe() && model.params > 0) {
        const double routed = quant.routed_expert_bytes > 0
                                  ? std::min(weights, quant.routed_expert_bytes)
                                  : weights * std::clamp(model.routed_expert_params / model.params, 0.0, 1.0);
        const double pick   = std::clamp(static_cast<double>(model.experts_per_token) / model.experts, 0.0, 1.0);
        const double apart  = 1 - std::pow(1 - pick, rows);
        weights -= routed;
        routed_read = routed * apart;
    }
    if (model.revisit_share > 0) {
        // A looped schedule reads its layers' weights once more a revisit, and at every visit the
        // banks that visit's rows route to; the output head once (an untied head as its table is
        // stored, else its parameters at the file's bits).
        const double head =
            std::min(weights, table > 0 ? table : model.head_params * quant.bits_per_weight / 8);
        weights += model.revisit_share * (weights - head);
        routed_read *= 1 + model.revisit_share;
        // The banks' share of the DRAM rate and the kernels' costs were fitted on schedules that
        // run a layer once, and no exam holds a looped one's error: planned over measured ran
        // 0.99 to 1.13 on eight boards (Inkling-2-Mini, 2026-12), 1.34 and 2.32 on two more.
        transferred = true;
    }
    weights -= std::min(weights, head_bytes_left_out(model, card, candidate.activations, rows));
    // A generation's own row (one card's marks the estimate transferred), else Ada's (transferred).
    const KernelCost* cost = measured_row_of(kKernelCost, gen, transferred);
    // A dense model of another class: no census of its routes. An MoE's rest reads at the K-quant
    // rows, the rows its routed banks' share was measured against (kMoeRoutedEta); on a generation
    // without its own routed row (Volta), at its own linears' class (rest_weights).
    if (quant.weights == WeightClass::Other && !model.moe()) { transferred = true; }
    const bool moe_row     = std::any_of(std::begin(kMoeRoutedEta), std::end(kMoeRoutedEta),
                                         [&](const MoeRoutedEta& r) { return r.generation == gen; });
    const WeightClass rest = !model.moe() ? quant.weights : moe_row ? WeightClass::KQuant : quant.rest_weights;
    const StepKernels kernels = step_kernels(model, quant.weights, rows, transferred);
    // A row rebased to the card's own launch share (another architecture's census) was not measured
    // on this card's architecture: the estimate is transferred (#997), as a row of another
    // generation is marked.
    bool rebased = false;
    const double launches =
        cost != nullptr
            ? kernels.gemv * kernel_cost_seconds(*cost, card.major, card.minor, true, &rebased) +
                  kernels.small *
                      kernel_cost_seconds(*cost, card.major, card.minor, false, &rebased)
            : 0;
    if (rebased) { transferred = true; }
    // A class the SMs bound (kWeightSmRate): its reads at the longer of the DRAM rate and the SMs'.
    // An MoE's rest by its own linears' class (rest_weights), its routed banks by the file's.
    const auto sm_share = [&](WeightClass w) {
        const double rate = weight_sm_rate(gen, w, rows, transferred);
        return rate > 0 ? card.sms * card.clock_hz * rate / card.dram_bytes_per_s : 0.0;
    };
    const double rest_sm = sm_share(model.moe() ? quant.rest_weights : quant.weights);
    const double share   = rest_sm > 0 ? std::min(dram_eta(gen), rest_sm) : rows_eta(gen, rest, rows, transferred);
    double reads = weights / (share * card.dram_bytes_per_s) +
                   rows * row_bytes / (dram_eta(gen) * card.dram_bytes_per_s);
    // One row reads its linears on R8 (int8 activations): a format whose instructions bound it, longer.
    if (rows == 1 && route != Route::Bf16) { reads += r8_issue_excess(model, card, gen, share, transferred); }
    if (routed_read > 0) {
        // The kernels the op runs the routed stages on at these rows (ModelFacts::moe_routes: its
        // own route query), each pair's share of the routed bytes at that pair's share of the DRAM
        // rate; not asked: the pair kMoeRoutedEta was measured on.
        std::vector<MoeStepRoute> routes;
        if (model.moe_routes) {
            routes = model.moe_routes(static_cast<std::uint32_t>(rows), candidate.activations);
        }
        double asked = 0;
        for (const MoeStepRoute& r : routes) { asked += std::max(0.0, r.share); }
        // The banks decode on the same SMs: no faster than the class's rate (not measured on Volta).
        const double sm = sm_share(quant.weights);
        const auto at   = [&](const MoeStepRoute* r) {
            const double eta = moe_routed_eta(gen, r, rows, transferred);
            return (sm > 0 ? std::min(eta, sm) : eta) * card.dram_bytes_per_s;
        };
        if (asked > 0) {
            for (const MoeStepRoute& r : routes) {
                if (r.share <= 0) { continue; }
                reads += r.share / asked * routed_read / at(&r);
                // A kind the query gave no kernels for: moe_routed_eta's measured pair,
                // Transferred.
                if (rows > 1 &&
                    (r.gate_up == ExpertKernel::Unknown || r.down == ExpertKernel::Unknown)) {
                    out.why = "MoE route not answered";
                }
            }
        } else {
            reads += routed_read / at(nullptr);
            // No query to ask (#766): the measured pair's share, but not the op's answer. One row
            // reads at kDramEta whatever the pair (moe_routed_eta), so it stays as it is.
            // With no query asked, banks assumed (below) name the reason where both hold; an
            // asked query that gave no kernels keeps "MoE route not answered" (above).
            if (model.moe_route_unqueried && rows > 1) {
                transferred = true;
                if (!quant.expert_banks_assumed) { out.why = "MoE route not queried"; }
            }
        }
        // Banks whose kept format the file does not tell (QuantOption::expert_banks_assumed:
        // Gemma 4's GGUF MXFP4 experts, which the loader keeps as NVFP4, BF16 or Q8 by their
        // bytes; a split MoE GGUF's parts): the bytes priced are the file's and the pair is the
        // one asked of its format, at any row, so the step is Transferred (the prefill's term
        // already makes it so, #813) and names why (#784).
        if (quant.expert_banks_assumed) {
            transferred = true;
            if (out.why.empty()) { out.why = "MoE banks assumed"; }
        }
    }
    bool flops_transferred = false;
    // Decode never takes the int8 tiles (q8_prefill_a8 is a prefill route): MMQ's rate.
    QuantOption decode_quant = quant;
    decode_quant.weights     = WeightClass::KQuant;
    const double flops_rate =
        linear_prefill(model, card, decode_quant, route, kDefaultChunk, flops_transferred,
                       candidate.activations, rates, false) *
        2 * params;
    const double flops       = flops_rate > 0 ? rows * 2 * params / flops_rate : 0;
    const double step        = std::max(reads + launches + exact, flops);
    // The step rests on the flops' rate where it binds: its basis then counts.
    if (flops > reads + launches + exact) { transferred = transferred || flops_transferred; }
    out.decode_per_stream = step > 0 && std::isfinite(step) ? 1 / step : 0;
    // A drafter's measured gain over plain decode at the depth its load table lets these many
    // streams draft (a gain no measurement gives is not counted: DrafterOption::measured). Not
    // part of the basis: the gain is the speculation profile resolved for the plan's board
    // (DrafterOption: a lab card's measurement, or the pair's tokens a round over R(k) on the
    // board's facts, DECISIONS 87), not a rate of this card's generation; SpeedBasis covers the
    // plain-decode estimate it multiplies.
    if (candidate.drafter > 0 && candidate.drafter <= model.drafters.size()) {
        const DrafterOption& d = model.drafters[candidate.drafter - 1];
        if (d.measured_at(static_cast<std::uint32_t>(rows))) {
            out.decode_per_stream *= d.speedup_at(static_cast<std::uint32_t>(rows));
        }
    }

    bool prefill_transferred = false;
    const std::uint32_t filled = prompt > 0 ? std::min(candidate.chunk, prompt) : candidate.chunk;
    out.prefill = linear_prefill(model, card, prefill_quant(quant, candidate.activations), route,
                                 filled, prefill_transferred, candidate.activations, rates) /
                  prompt_linears_share(model);
    if (prompt > 0 && out.prefill > 0) {
        // Exact activations run every route invariant (ScopedInvariantRoutes): attention on the grouped
        // kernels at every width, never the prompt kernel.
        const bool exact       = candidate.activations == ActivationMode::Exact;
        const double tiled     = exact ? 0
                                       : tiled_attention(model, card, candidate.kv, prompt,
                                                         candidate.chunk, prefill_transferred, rates);
        const double attention = tiled > 0 ? tiled : attention_seconds(model, card, prompt, prefill_transferred);
        out.prefill = prompt / (prompt / out.prefill + attention * prompt_attention_share(model) +
                                tail_calls_seconds(model, card, quant, candidate, prompt,
                                                   prefill_transferred, rates));
    }
    out.basis       = !generation_known(card.major, card.minor) ? SpeedBasis::LentGeneration
                      : transferred || prefill_transferred        ? SpeedBasis::Transferred
                                                                  : SpeedBasis::Own;
    out.transferred = out.basis != SpeedBasis::Own;
    // A lent generation's estimate rests on another generation's rows whatever the route: the
    // lent row is its reason, not the MoE step's.
    if (out.basis != SpeedBasis::Transferred) { out.why = {}; }
    return out;
}

namespace {

// A label's tokens (split at '-', '_', '.', ' '), upper-cased.
std::vector<std::string> label_tokens(std::string_view label) {
    std::vector<std::string> out(1);
    for (const char ch : label) {
        if (ch == '-' || ch == '_' || ch == '.' || ch == ' ') {
            if (!out.back().empty()) { out.emplace_back(); }
        } else {
            out.back() += static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        }
    }
    if (out.back().empty()) { out.pop_back(); }
    return out;
}

// The labels that spell a format otherwise than the table does (format_facts name, ggml's
// without its "ggml_"): ggml's Q8_0, kept as q8_g32_fp16; a bare Q8 (the label's last word: not
// Q8_KV, Q8_K_R8); unsloth's Q8_K_XL / _L / _M / _S, Q8_0 with 16-bit tensors.
struct LabelSpelling {
    std::string_view words; // as a label spells them, '_' between words
    bool last;              // only as the label's last words
    QType format;
    bool bf16; // and 16-bit tensors beside it
};

constexpr LabelSpelling kLabelSpellings[] = {
    {"Q8_0", false, QType::Q8_G32_FP16, false},   {"Q8", true, QType::Q8_G32_FP16, false},
    {"Q8_K_XL", false, QType::Q8_G32_FP16, true}, {"Q8_K_L", false, QType::Q8_G32_FP16, true},
    {"Q8_K_M", false, QType::Q8_G32_FP16, true},  {"Q8_K_S", false, QType::Q8_G32_FP16, true},
};

} // namespace

WeightClass weight_class_of(std::span<const QType> formats) noexcept {
    bool k = false, q8 = false, iq4 = false;
    for (const QType q : formats) {
        switch (scheduling_class(q)) {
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

namespace {

std::optional<std::set<QType>> parse_label_formats(std::string_view label) {
    const std::vector<std::string> t = label_tokens(label);
    std::set<QType> out;
    // Whether `spelling` (words joined by '_') is the label's words from i on, not followed by
    // another engine's repacked layout (Q4_K_R4, Q8_0_R8, IQ4_XS_R8: their routes are not ours);
    // `last`: and ends the label.
    const auto at = [&](std::size_t i, std::string_view spelling, bool last) {
        const std::vector<std::string> words = label_tokens(spelling);
        if (words.empty() || i + words.size() > t.size()) { return false; }
        for (std::size_t j = 0; j < words.size(); ++j) {
            if (t[i + j] != words[j]) { return false; }
        }
        const std::size_t end = i + words.size();
        if (last && end != t.size()) { return false; }
        return !(end < t.size() && t[end].size() >= 2 && t[end][0] == 'R' &&
                 std::isdigit(static_cast<unsigned char>(t[end][1])));
    };
    for (std::size_t i = 0; i < t.size(); ++i) {
        for (const FormatFacts& f : kFormatFacts) {
            const std::string_view name = f.name.starts_with("ggml_")
                                              ? f.name.substr(std::string_view("ggml_").size())
                                              : f.name;
            if (at(i, name, false)) { out.insert(f.q); }
        }
        for (const LabelSpelling& s : kLabelSpellings) {
            if (!at(i, s.words, s.last)) { continue; }
            out.insert(s.format);
            if (s.bf16) { out.insert(QType::BF16); }
        }
    }
    if (out.empty()) { return std::nullopt; }
    return out;
}

} // namespace

std::optional<std::set<QType>> label_formats(std::string_view label) {
    // A pure function of the label that a plan asks per quantization for every candidate it
    // prices (#1400: a quarter of a --plan's time re-parsed the same labels): parsed once each.
    // A process sees a few hundred labels at most; the bound only keeps a long-running UI's
    // memory flat.
    static std::mutex mutex;
    static std::map<std::string, std::optional<std::set<QType>>, std::less<>> parsed;
    {
        std::lock_guard lock(mutex);
        if (const auto it = parsed.find(label); it != parsed.end()) { return it->second; }
    }
    auto out = parse_label_formats(label);
    std::lock_guard lock(mutex);
    if (parsed.size() >= 4096) { parsed.clear(); }
    return parsed.emplace(std::string(label), std::move(out)).first->second;
}

WeightClass label_class(std::string_view label) {
    const std::optional<std::set<QType>> formats = label_formats(label);
    if (!formats) { return WeightClass::Other; }
    const std::vector<QType> read(formats->begin(), formats->end());
    return weight_class_of(read);
}

bool class_measured(const CardFacts& card, WeightClass weights) noexcept {
    const std::string_view gen = generation_of(card);
    return std::any_of(std::begin(kRowsEta), std::end(kRowsEta), [&](const RowsEta& r) {
        return r.generation == gen && r.weights == weights && r.cards >= 2;
    });
}

double worth_band(const CardFacts& card) noexcept {
    const std::string_view gen = generation_of(card);
    for (const PredictionError& e : kDecodePredictionError) {
        if (e.generation == gen) { return e.rms; }
    }
    return 0;
}

Resolution resolution_of(const CardFacts& board, SpeedBasis estimates) noexcept {
    const auto own_row = [](std::string_view gen) -> const PredictionError* {
        for (const PredictionError& e : kDecodePredictionError) {
            if (e.generation == gen) { return &e; }
        }
        return nullptr;
    };
    const bool known           = generation_known(board.major, board.minor);
    const std::string_view gen = generation_of(board);
    const PredictionError* own = known ? own_row(gen) : nullptr;
    // The floor: the Own band of the rows the estimates rest on (the board's generation's, or on a
    // compute capability with no generation row the lent generation's, generation_of: its rows
    // price the board), else of the rows they are carried from (kTransferGeneration's). A wider
    // basis is never resolved more finely than that, and never decided beyond it. The floor that
    // decides rests on two or more lab cards: a one-card row of the generation falls back to the
    // lender's row of two or more, never to 0.
    const PredictionError* priced   = own_row(gen);
    const PredictionError* lender   = own_row(kTransferGeneration);
    const auto two_cards            = [](const PredictionError* e) { return e && e->cards >= 2; };
    const PredictionError* deciding = two_cards(priced)   ? priced
                                      : two_cards(lender) ? lender
                                                          : nullptr;
    const PredictionError* base     = priced ? priced : lender;
    const double floor              = base ? base->rms : 0.0;
    const double decided_floor      = deciding ? deciding->rms : 0.0;
    const Resolution assumed{ResolutionBasis::Unmeasured,
                             std::max(kUnmeasuredCarryDecodeError, floor), false, decided_floor};
    if (!known || estimates == SpeedBasis::LentGeneration) { return assumed; }
    if (estimates == SpeedBasis::Own && own != nullptr) {
        return {ResolutionBasis::Own, own->rms, own->cards >= 2, decided_floor};
    }
    if (own != nullptr) {
        // A generation with its own error whose estimate is Transferred (a weight class without
        // its rows, a row of one card): no carry onto those was measured, the assumed worst case.
        return {ResolutionBasis::Transferred, assumed.rms, false, decided_floor};
    }
    for (const TransferredError& e : kTransferredDecodeError) {
        if (e.target == gen) {
            return {ResolutionBasis::Transferred, std::max(e.rms, floor), e.cards >= 2,
                    decided_floor};
        }
    }
    return assumed; // ga100, thor: no row of either kind (hopper, gb100: lent rows, above)
}

double single_request_seconds(const ModelFacts& model, const CardFacts& card,
                              const QuantOption& quant, const Candidate& candidate,
                              const Task& task, std::uint32_t prompt, SpeedBasis* basis,
                              PrefillRates* rates) {
    const double middle = prompt + task.answer / 2.0;
    const Speed speed =
        speed_of(model, card, quant, candidate, task.concurrency, middle, prompt, rates);
    if (basis != nullptr) { *basis = widest(*basis, speed.basis); }
    if (speed.prefill <= 0 || speed.decode_per_stream <= 0) { return INFINITY; }
    // The prompt's linears run as whole chunks and a final partial one, each at its own rate (an
    // MoE's prefill depends on how full a chunk is); its attention runs over the whole prompt.
    const Route route         = route_of(quant, candidate.activations, card);
    const std::uint32_t chunk = std::max<std::uint32_t>(candidate.chunk, 1);
    const std::uint32_t whole = prompt / chunk * chunk;
    const std::uint32_t rest  = prompt - whole;
    bool transferred          = false;
    const double tiled =
        candidate.activations == ActivationMode::Exact
            ? 0
            : tiled_attention(model, card, candidate.kv, prompt, chunk, transferred, rates);
    double linears          = 0;
    const QuantOption banks = prefill_quant(quant, candidate.activations);
    if (whole > 0) {
        linears += whole / linear_prefill(model, card, banks, route, chunk, transferred,
                                          candidate.activations, rates);
    }
    if (rest > 0) {
        linears += rest / linear_prefill(model, card, banks, route, rest, transferred,
                                         candidate.activations, rates);
    }
    const double prefill_seconds =
        linears * prompt_linears_share(model) +
        (tiled > 0 ? tiled : attention_seconds(model, card, prompt, transferred)) *
            prompt_attention_share(model) +
        tail_calls_seconds(model, card, quant, candidate, prompt, transferred, rates);
    if (basis != nullptr && transferred) { *basis = widest(*basis, SpeedBasis::Transferred); }
    return prefill_seconds + task.answer / speed.decode_per_stream;
}

double request_seconds(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                       const Candidate& candidate, const Task& task, SpeedBasis* basis,
                       PrefillRates* rates) {
    if (basis != nullptr) { *basis = SpeedBasis::Own; }
    const double shorter =
        single_request_seconds(model, card, quant, candidate, task, task.prompt, basis, rates);
    const std::uint32_t long_prompt = task.long_prompt();
    if (long_prompt == 0) { return shorter; }
    const double longer =
        single_request_seconds(model, card, quant, candidate, task, long_prompt, basis, rates);
    const double weight = kMixLongRequests / (kMixShortRequests + kMixLongRequests);
    return std::exp((1 - weight) * std::log(shorter) + weight * std::log(longer));
}

std::string request_mix_text(const Task& task) {
    const std::string answer = "+" + std::to_string(task.answer);
    if (task.long_prompt() == 0) {
        return "a " + std::to_string(task.prompt) + answer + "-token request";
    }
    return "the request mix: " + std::to_string(static_cast<int>(kMixShortRequests)) + " of " +
           std::to_string(task.prompt) + answer + ", " +
           std::to_string(static_cast<int>(kMixLongRequests)) + " of " +
           std::to_string(task.long_prompt()) + answer + " tokens";
}

bool accuracy_decides(std::string_view generation, std::string_view family, std::string* why) {
    const auto say = [&](std::string text) {
        if (why) { *why = std::move(text); }
        return false;
    };
    if (!family_measured(family)) {
        return say("no accuracy terms were measured on " + std::string(family));
    }
    for (const KldTerm& term : kKldTerms) {
        if (term.family == family && term.axis == Axis::Kv && term.cards < 2) {
            return say("the KV codecs' accuracy terms rest on one lab card");
        }
    }
    const KldTerm* act = measured_term(Axis::Activations, "int8", generation, family);
    if (act == nullptr) {
        return say("the int8 activations' accuracy on " + std::string(generation) + " is not measured");
    }
    if (act->cards < 2) {
        return say("the int8 activations' accuracy on " + std::string(generation) + " rests on one lab card");
    }
    return true;
}

std::optional<Reference> reference_of(const CardFacts& card, const Gates& gates) {
    const std::string_view gen = generation_of(card);
    // A generation the lab has no row of borrows the nearest one's rows to run and to estimate,
    // never to decide (#300): its reference card is that generation's, not its own.
    if (!generation_known(card.major, card.minor)) {
        Reference out;
        out.card = card;
        out.why  = "compute capability " + std::to_string(card.major) + "." + std::to_string(card.minor) +
                  " has no generation row of its own: " + std::string(gen) +
                  "'s rates stand in for the estimate, not for a decision";
        out.generation = gen;
        out.lent       = true;
        return out;
    }
    for (const ReferenceCard& r : kReferenceCards) {
        if (r.generation != gen) { continue; }
        Reference out;
        out.card          = {.major = card.major, .minor = card.minor, .sms = r.sms, .clock_hz = r.clock_hz,
                             .dram_bytes_per_s = r.dram_bytes_per_s, .fp4 = card.fp4};
        out.decides       = r.kv_two_cards;
        out.activations_decide = r.kv_two_cards && r.exact_two_cards;
        out.chunk_decides      = gates.moe_chunk;
        out.generation         = r.generation;
        out.cards              = r.cards;
        if (card.minor != r.minor) {
            // A capability no lab card of the generation has (#863: the GB10, 12.1, under gb20x's
            // 12.0 cards): the rows price its estimate, never a decision.
            out.decides = out.activations_decide = out.chunk_decides = false;
            out.other_capability                                     = true;
            out.why = "compute capability " + std::to_string(card.major) + "." +
                      std::to_string(card.minor) + " is not its " + std::string(gen) +
                      " lab cards' (" + std::to_string(card.major) + "." + std::to_string(r.minor) +
                      "): their rates stand in for the estimate, not for a decision";
            return out;
        }
        if (!out.decides) { out.why = std::string(gen) + "'s KV factors rest on one lab card"; }
        return out;
    }
    return std::nullopt;
}

std::vector<ClosedGate> closed_gates(const ModelFacts& model, const CardFacts& card,
                                     const Gates& gates) {
    std::vector<ClosedGate> out;
    const std::string gen(generation_of(card));
    // The switches' speed factors (reference_of): the order choose() reads them in.
    const std::optional<Reference> ref = reference_of(card, gates);
    if (!ref) {
        out.push_back({"switches", "no_reference_card", "reference_factors", gen, "", 0});
    } else if (ref->lent) {
        out.push_back({"switches", "lent_generation", "generation_row", gen, "", 0});
    } else if (ref->other_capability) {
        out.push_back(
            {"switches", "reference_other_capability", "capability_lab_cards", gen, "", 0});
    } else if (!ref->decides) {
        out.push_back({"switches", "reference_one_card", "reference_factors", gen, "", 1});
    }
    // The switches' accuracy terms (accuracy_decides' order); a gate the caller opens or closes
    // (Gates::accuracy) stands for their cards, never for a family without terms
    // (decides_switches).
    const std::string& family = model.family;
    if (!family_measured(family)) {
        out.push_back({"switches", "family_unmeasured", "family_kld_terms", "", family, 0});
    } else if (!gates.accuracy.value_or(false)) {
        const std::size_t before = out.size();
        int kv_cards             = 2;
        for (const KldTerm& term : kKldTerms) {
            if (term.family == family && term.axis == Axis::Kv) {
                kv_cards = std::min(kv_cards, term.cards);
            }
        }
        if (kv_cards < 2) {
            out.push_back(
                {"switches", "kv_terms_one_card", "kv_kld_second_card", "", family, kv_cards});
        }
        const KldTerm* act = measured_term(Axis::Activations, "int8", gen, family);
        if (act == nullptr) {
            out.push_back({"switches", "int8_unmeasured", "int8_kld", gen, family, 0});
        } else if (act->cards < 2) {
            out.push_back({"switches", "int8_one_card", "int8_kld", gen, family, act->cards});
        }
        // The terms rest on two cards: only a closed Gates::accuracy keeps them out.
        if (gates.accuracy.has_value() && out.size() == before) {
            out.push_back({"switches", "accuracy_gate_closed", "", "", "", 0});
        }
    }
    // The quantizations' trade (weighs_quantizations): the curve of the family on two cards (a
    // gate the caller sets stands for the cards).
    if (family != kQuantKldFamily) {
        out.push_back({"quant", "quant_curve_unmeasured", "quant_curve", "", family, 0});
    } else if (!gates.accuracy.has_value() && kQuantKldCards < 2) {
        out.push_back({"quant", "quant_curve_one_card", "quant_curve", "", family, kQuantKldCards});
    } else if (!decides_switches(model, card, gates)) {
        // The curve rests on two cards, but the trade waits on the switches' closed gate.
        out.push_back({"quant", "quant_switches_closed", "", gen, family, 0});
    }
    return out;
}

PrefillBand prefill_band_of(const ModelFacts& model, const CardFacts& card,
                            const QuantOption& quant, const Candidate& candidate, SpeedBasis basis,
                            std::uint32_t prompt) noexcept {
    PrefillBand out;
    out.moe                           = model.moe();
    out.prompt                        = prompt;
    const std::string_view gen        = generation_of(card);
    const PrefillPredictionError* row = nullptr;
    if (generation_known(card.major, card.minor)) {
        for (const PrefillPredictionError& e : kPrefillPredictionError) {
            if (e.generation == gen) { row = &e; }
        }
    }
    if (row != nullptr) {
        out.stated_rms   = row->rms;
        out.stated_worst = row->worst;
        out.cards        = row->cards;
    }
    if (out.moe) {
        out.why_code = "moe_unchecked";
    } else if (row == nullptr || row->cards < 2) {
        out.why_code = "generation_unchecked";
    } else if (route_of(quant, candidate.activations, card) != Route::Int8) {
        out.why_code = "not_fast_route";
    } else if (basis != SpeedBasis::Own) {
        out.why_code = "transferred";
    } else if (prompt < kPrefillErrorFromPrompt) {
        out.why_code = "short_prompt";
    } else if (prompt > kPrefillErrorToPrompt) {
        out.why_code = "long_prompt";
    } else {
        out.holds = true;
    }
    return out;
}

const AnswerScale* answer_scale_of(std::string_view family) noexcept {
    for (const AnswerScale& s : kAnswerScales) {
        if (s.family == family) { return &s; }
    }
    return nullptr;
}

std::optional<double> answer_points(const Accuracy& accuracy, const AnswerScale* scale,
                                    std::string_view* why_code) noexcept {
    const auto say = [&](std::string_view code) -> std::optional<double> {
        if (why_code != nullptr) { *why_code = code; }
        return std::nullopt;
    };
    if (scale == nullptr) { return say("family_not_calibrated"); }
    for (const Term& t : accuracy.terms) {
        if (t.axis != Axis::Quant) { continue; }
        // The calibrated model's own measured files (the curve's points are its), never another
        // model's estimate on the same family key. Q8_0 being the curve's zero
        // (Evidence::Reference) says nothing of the model: a 27B's Q8_0 is 0 against its own Q8_0,
        // not on the 9B's file. Only the measured file's identity (Evidence::Measured, the
        // reference's file included) makes the term the calibrated model's.
        // And the model of the curve is the scale's: another measured model's own file (#618 step
        // 9) is measured on its own curve, not calibrated on the scale's.
        if (t.transferred || t.evidence != Evidence::Measured || t.curve_model != scale->model) {
            return say("model_not_calibrated");
        }
        if (why_code != nullptr) { *why_code = {}; }
        return scale->points_per_kld * t.kld;
    }
    return say("model_not_calibrated");
}

ChunkBasis chunk_basis_of(const ModelFacts& model, const CardFacts& card, const Gates& gates) {
    if (!gates.moe_chunk || !model.moe()) { return ChunkBasis::None; }
    const std::string_view gen = generation_of(card);
    // The generation the shares were measured on, with its reference card: they decide.
    if (const auto ref = reference_of(card, gates);
        ref && ref->chunk_decides && gen == kMoeChunkCurveGeneration) {
        return ChunkBasis::Own;
    }
    if (!generation_known(card.major, card.minor)) { return ChunkBasis::Transferred; }
    // Another generation whose own MoE prefill rate rests on two lab cards: its saturated rate
    // times the measured shares' slope, carried unchanged, estimates the chunk but never decides
    // it (#300: another generation's rows estimate, they do not decide), until a sweep on two of
    // its own cards verified the estimate (kMoeChunkVerified): then the carried curve decides on
    // the generation's boards (its reference row's, not a borrowed or lent one).
    for (const PrefillEta& row : kPrefillEta) {
        if (!row.moe || row.generation != gen || row.cards < 2) { continue; }
        const auto ref = reference_of(card, gates);
        for (const VerifiedChunkCurve& v : kMoeChunkVerified) {
            if (v.generation == gen && v.cards >= 2 && ref && ref->chunk_decides && !ref->lent) {
                return ChunkBasis::VerifiedCurve;
            }
        }
        return ChunkBasis::CarriedCurve;
    }
    return ChunkBasis::Transferred;
}

bool kv_decides(const ModelFacts& model, std::string_view generation, KvCacheStorage kv) noexcept {
    if (kv == KvCacheStorage::Int8Group64) { return true; } // the reference codec
    if (const KvSmRate* r = kv_sm_rate(model, generation, kv)) { return r->cards >= 2; }
    // A codec whose read follows the geometry on this generation (it has a kKvSmRate row there) is
    // priced at another geometry by its factor row, which was read on one: an estimate there,
    // never a decision (#863 item 2: Ada's NVFP4, read on Qwen3.5-9B's). Any family's row marks
    // the codec so on the generation: a later DRAM-bound family of the same codec there would need
    // a row of its own (choice_constants.h kKvReadFactor's note).
    for (const KvSmRate& r : kKvSmRate) {
        if (r.generation == generation && r.kv == kv) { return false; }
    }
    for (const KvReadFactor& row : kKvReadFactor) {
        if (row.generation == generation && row.kv == kv) { return row.cards >= 2; }
    }
    return false;
}

bool decides_switches(const ModelFacts& model, const CardFacts& card, const Gates& gates) {
    const auto ref = reference_of(card, gates);
    // A gate opens the terms a family has; it never lends another family's.
    if (!ref || !ref->decides || !family_measured(model.family)) { return false; }
    return gates.accuracy ? *gates.accuracy : accuracy_decides(generation_of(card), model.family);
}

bool weighs_quantizations(const ModelFacts& model, const CardFacts& card, const Gates& gates) {
    return decides_switches(model, card, gates) && model.family == kQuantKldFamily &&
           (gates.accuracy ? *gates.accuracy : kQuantKldCards >= 2);
}

namespace {

// The KLD two quantizations' answers cannot tell apart: the family's answer scale's noise over its
// points per KLD (0.2 / 40 = 0.005 for Qwen3.5); 0 where the family has no scale.
double answer_noise_kld(std::string_view family) noexcept {
    const AnswerScale* scale = answer_scale_of(family);
    return scale != nullptr && scale->points_per_kld > 0
               ? scale->noise_points / scale->points_per_kld
               : 0;
}

// #618 step 9's transfer rule: the default curve's point of `label` stands for a model of the
// family that has no curve of its own (QualityAuthority::Transfer) where every measured model's
// point of the label lies within the answer noise of it, and the model's weights lie within the
// measured models' range (no extrapolation in size). The tolerance is the answer scale's, declared
// before these curves were measured, not read off them.
bool label_transfers(std::string_view family, std::string_view label, double params) noexcept {
    const double tolerance = answer_noise_kld(family);
    if (tolerance <= 0 || label.empty()) { return false; }
    double reference = -1;
    for (const QuantKldPoint& p : kQuantKld) {
        if (std::abs(p.params - kQuantKldDefaultParams) < 0.5 && p.label == label) {
            reference = p.kld;
        }
    }
    if (reference < 0) { return false; }
    // The sizes that measured the label bound the range: a size beyond them is an extrapolation.
    double lightest = 0;
    double heaviest = 0;
    int others      = 0;
    for (const QuantKldModel& m : kQuantKldModels) {
        for (const QuantKldPoint& p : kQuantKld) {
            if (std::abs(p.params - m.params) >= 0.5 || p.label != label || !point_counts(p)) {
                continue;
            }
            if (std::abs(p.kld - reference) > tolerance) { return false; }
            lightest = lightest == 0 ? m.params : std::min(lightest, m.params);
            heaviest = std::max(heaviest, m.params);
            if (std::abs(m.params - kQuantKldDefaultParams) >= 0.5) { ++others; }
        }
    }
    return others > 0 && params >= lightest && params <= heaviest;
}

} // namespace

QualityAuthority quant_authority(const ModelFacts& model, const QuantOption& quant) {
    if (quant.bits_per_weight <= 0) { return QualityAuthority::Unknown; }
    // The curves are the default family's measurements (kQuantKldFamily): on another family every
    // term is the curve's estimate. A model of the family with its own curve has its files
    // measured (Direct) or estimated; one without may take the default curve's label (Transfer).
    const bool own_curve = model.family == kQuantKldFamily;
    const QuantKld q =
        quant_kld(quant.bits_per_weight, quant.label, quant.files, own_curve, model.params);
    if (own_curve && q.evidence == Evidence::Measured) { return QualityAuthority::Direct; }
    // The transferred value is the 9B label's own point (Evidence::Proxy: the row's bits within
    // 0.05 of it), never an interpolation between its points: a label at other bits, or a file
    // whose label is not its quantization, stays an estimate.
    if (own_curve && q.evidence == Evidence::Proxy && quant_kld_model(model.params) == nullptr &&
        label_transfers(model.family, quant.label, model.params)) {
        return QualityAuthority::Transfer;
    }
    return QualityAuthority::Estimate;
}

Accuracy accuracy_of(const ModelFacts& model, const QuantOption& quant, const Candidate& candidate,
                     const CardFacts& card) {
    Accuracy out;
    const bool other_family    = !family_measured(model.family);
    const bool other_curve     = model.family != kQuantKldFamily;
    const std::string_view gen = generation_of(card);
    // A family without terms of its own borrows the default family's (an estimate to show only).
    const std::string_view family = other_family ? kKldDefaultFamily : std::string_view(model.family);
    // A switch's term is measured or a stand-in; the quantization's says which of four it is.
    const auto add = [&](Axis axis, std::string value, double kld, bool measured, std::string source,
                         std::optional<Evidence> evidence = std::nullopt) {
        const bool transferred = (axis == Axis::Quant ? other_curve : other_family) && kld > 0;
        const Evidence e = evidence.value_or(measured ? Evidence::Measured : Evidence::StandIn);
        out.terms.push_back(
            {axis, std::move(value), kld, e == Evidence::Measured, transferred, std::move(source), e});
    };
    // The quantization: the measured curve (choice_constants.h).
    // Unknown bits (0) have no place on the curve: no term, and the quantization stays the rule's
    // (plan_quants weighs the quantizations only where every row's bits are known).
    const QuantKld q =
        quant.bits_per_weight > 0
            ? quant_kld(quant.bits_per_weight, quant.label, quant.files, !other_curve, model.params)
            : QuantKld{.evidence = Evidence::StandIn};
    // The curve read: the model's own (kQuantKldModels), else the default's.
    const QuantKldModel* own_model = other_curve ? nullptr : quant_kld_model(model.params);
    const std::string curve(own_model != nullptr ? own_model->source : kQuantKldSource);
    std::string quant_source = "interpolated by bits per weight on " + curve;
    if (quant.bits_per_weight <= 0) {
        quant_source = "unknown bits per weight: not weighed";
    } else if (q.evidence == Evidence::Measured) {
        quant_source = curve;
    } else if (q.evidence == Evidence::Reference) {
        quant_source = "the reference: a Q8_0 is 0 against itself (the curve is against Q8_0)";
    } else if (q.evidence == Evidence::Proxy) {
        quant_source = std::string("the label's measurement on other files (") +
                       (quant.files.empty() ? "these files' identity is unknown" : "not these files") +
                       "): " + curve;
    }
    add(Axis::Quant, quant.label, q.kld, q.evidence == Evidence::Measured, std::move(quant_source),
        q.evidence);
    const QuantKldModel* read =
        own_model != nullptr ? own_model : quant_kld_model(kQuantKldDefaultParams);
    if (read != nullptr) { out.terms.back().curve_model = std::string(read->name); }

    const std::string kv{kv_cache_storage_name(candidate.kv)};
    if (candidate.kv == KvCacheStorage::BFloat16) {
        add(Axis::Kv, kv, 0, true, "the reference");
    } else if (const KldTerm* term = measured_term(Axis::Kv, kv, gen, family)) {
        add(Axis::Kv, kv, term->kld, true, std::string(term->source));
    } else {
        add(Axis::Kv, kv, worst_term(Axis::Kv), false, "not measured: the axis's worst");
    }
    if (model.window > 0) {
        const std::string ring{kv_cache_storage_name(candidate.ring)};
        if (candidate.ring == KvCacheStorage::BFloat16) {
            add(Axis::Ring, ring, 0, true, "the reference");
        } else if (const KldTerm* term = measured_term(Axis::Ring, ring, gen, family)) {
            add(Axis::Ring, ring, term->kld, true, std::string(term->source));
        } else {
            const KldTerm* proxy = measured_term(Axis::Kv, ring, gen, family);
            add(Axis::Ring, ring, proxy ? proxy->kld : worst_term(Axis::Kv), false,
                "not measured: the KV codec's term stands in");
        }
    }
    if (model.recurrent) {
        const std::string state{recurrent_state_storage_name(candidate.state)};
        if (candidate.state == RecurrentStateStorage::FP32) {
            add(Axis::State, state, 0, true, "the reference");
        } else if (const KldTerm* term = measured_term(Axis::State, state, gen, family)) {
            add(Axis::State, state, term->kld, true, std::string(term->source));
        } else {
            add(Axis::State, state, worst_term(Axis::State), false, "not measured: the axis's worst");
        }
    }
    const Route route = route_of(quant, candidate.activations, card);
    if (route == Route::Bf16) {
        add(Axis::Activations, "bf16", 0, true, "the reference");
    } else if (route == Route::Int8) {
        // The generation's own row, else the model constant's; none: the axis's worst.
        const KldTerm* term = measured_term(Axis::Activations, "int8", gen, family);
        if (term != nullptr) {
            add(Axis::Activations, "int8", term->kld, true, std::string(term->source));
        } else {
            add(Axis::Activations, "int8", worst_term(Axis::Activations), false,
                "not measured on " + std::string(gen) + ": the axis's worst");
        }
    } else {
        add(Axis::Activations, "fp4", worst_term(Axis::Activations), false,
            "not measured: the axis's worst");
    }
    // The switches' terms were measured against one quantization and combine as the root of the
    // sum of their squares (the product default: measured 0.0040, root sum square 0.0044); how the
    // quantization's own error combines with them is not measured, so it adds on top (the
    // conservative side: a coarse quantization never makes a switch's error look free).
    double switches = 0;
    double own      = 0;
    for (const Term& term : out.terms) {
        if (term.axis == Axis::Quant) {
            own += term.kld;
        } else {
            switches += term.kld * term.kld;
        }
    }
    out.kld = own + std::sqrt(switches);
    return out;
}

Allowed allowed_axes(const ModelFacts& model, KvCacheStorage automatic_kv) {
    Allowed out;
    out.automatic_kv = automatic_kv;
    if (model.family == "qwen4_moe_text") {
        // Qwen4's QSA attention reads BF16, INT8 groups and FP8 rows (validate_state_storage).
        out.kv          = {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64,
                           KvCacheStorage::Fp8E4M3Row256};
        out.activations = {ActivationMode::Fast, ActivationMode::Exact, ActivationMode::Int8};
    } else if (qwen_family(model)) {
        out.kv = {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                  KvCacheStorage::Fp8KeyNvfp4Value, KvCacheStorage::Nvfp4Group16};
        out.activations = {ActivationMode::Fast, ActivationMode::Exact, ActivationMode::Int8};
    } else if (model.family == "inkling2_text") {
        // Inkling 2's attention reads BF16 planes only (sequence_bytes.cpp validate_state_storage).
        out.kv          = {KvCacheStorage::BFloat16};
        out.activations = {ActivationMode::Fast, ActivationMode::Exact};
    } else {
        out.kv          = {KvCacheStorage::BFloat16, KvCacheStorage::Fp8E4M3Row256};
        out.activations = {ActivationMode::Fast, ActivationMode::Exact};
    }
    if (std::find(out.kv.begin(), out.kv.end(), automatic_kv) == out.kv.end()) {
        out.kv.push_back(automatic_kv);
    }
    return out;
}

namespace {

// The generation reference is a declared mean, not a board with a PCI identity or a route table.
// It is priced with the generation's tile laws and measured MoE pair: the callbacks capture the
// planned board and inform only that board's displayed estimates, never B1 (#930).
ModelFacts reference_view(const ModelFacts& model) {
    ModelFacts out          = model;
    out.prefill_routes      = {};
    out.moe_routes          = {};
    out.moe_route_unqueried = false;
    return out;
}

// `only`: the one drafter weighed beside plain decode (choose() below); nullopt: every one.
Choice choose_beside(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                     const Allowed& allowed, const Pins& pins, const Task& task,
                     const OwnContextFn& own_context, const Gates& gates,
                     std::optional<std::size_t> only) {
    Choice out;
    // What a caller shows beside the choice (#618 step 11): the gates, the reference card, the
    // bands the board's estimates carry. None of it decides anything.
    const std::optional<Reference> ref = reference_of(card, gates);
    out.reference                      = ref;
    // Built once, including when candidates are repriced at a smaller context.
    const ModelFacts reference_model = reference_view(model);
    PrefillRates rates, reference_rates;
    out.gates_closed                   = closed_gates(model, card, gates);
    out.board_resolutions              = {resolution_of(card, SpeedBasis::Own),
                                          resolution_of(card, SpeedBasis::Transferred),
                                          resolution_of(card, SpeedBasis::LentGeneration)};
    if (pins.activations == ActivationMode::Exact && model.recurrent && pins.state &&
        *pins.state != RecurrentStateStorage::FP32) {
        out.why      = "--activations exact refuses the rounded recurrent state pinned";
        out.why_code = "pin_refused";
        return out;
    }
    out.by_worth       = decides_switches(model, card, gates);
    out.gate_code      = "open";
    if (!out.by_worth) {
        const auto first = std::find_if(out.gates_closed.begin(), out.gates_closed.end(),
                                        [](const ClosedGate& g) { return g.axis == "switches"; });
        out.gate_code    = first != out.gates_closed.end() ? std::string(first->code) : "closed";
    }
    // The resolution of a comparison the resolution rule weighs (#618): typed by the wider basis of
    // its two estimates (resolution_of); with the gate closed, the reference card's generation's
    // one number (worth_band), Own on a known generation, a number carried onto the board where
    // the rows are lent, deciding whatever the estimates rest on.
    const auto band_of = [&](SpeedBasis estimates) -> Resolution {
        if (!ref) { return {}; }
        if (gates.typed_resolution) { return resolution_of(card, estimates); }
        return {generation_known(card.major, card.minor) ? ResolutionBasis::Own
                                                         : ResolutionBasis::Transferred,
                worth_band(ref->card), true, worth_band(ref->card)};
    };
    const Resolutions bands = {band_of(SpeedBasis::Own), band_of(SpeedBasis::Transferred),
                               band_of(SpeedBasis::LentGeneration)};
    out.resolutions         = bands;

    out.chunk_basis                    = chunk_basis_of(model, card, gates);
    out.chunk_by_speed =
        (out.chunk_basis == ChunkBasis::Own || out.chunk_basis == ChunkBasis::VerifiedCurve) &&
        !pins.chunk;
    // The enumeration order breaks exact ties (better()): one canonical order of each axis's
    // values (allowed_axes'), never the order a caller listed them in (#301).
    std::vector<KvCacheStorage> kvs = pins.kv ? std::vector<KvCacheStorage>{*pins.kv} : allowed.kv;
    std::vector<ActivationMode> modes =
        pins.activations ? std::vector<ActivationMode>{*pins.activations} : allowed.activations;
    canonical(kvs, kKvTieOrder);
    canonical(modes, kActivationTieOrder);
    // The chunk: pinned, else an MoE's measured widths (only the default eligible unless the
    // shares decide), else the default.
    std::vector<std::uint32_t> chunks;
    if (pins.chunk) {
        chunks = {*pins.chunk};
    } else if (model.moe()) {
        chunks.assign(std::begin(kMoeChunks), std::end(kMoeChunks));
    } else {
        chunks = {kDefaultChunk};
    }
    const std::uint32_t default_chunk = pins.chunk.value_or(kDefaultChunk);
    // The drafter: pinned (--spec given), else plain decode and each the model carries, by label.
    // The enumeration order breaks exact ties (better()), so it must not follow the order the
    // manifest or the profile happens to list the drafters in.
    std::vector<std::size_t> drafters;
    if (pins.drafter) {
        drafters.push_back(*pins.drafter);
    } else {
        for (std::size_t d = 0; d <= model.drafters.size(); ++d) { drafters.push_back(d); }
        std::stable_sort(drafters.begin() + 1, drafters.end(), [&](std::size_t a, std::size_t b) {
            return model.drafters[a - 1].label < model.drafters[b - 1].label;
        });
    }
    for (const KvCacheStorage kv : kvs) {
        for (const ActivationMode mode : modes) {
            // --activations exact refuses a rounded recurrent state the user pinned.
            if (mode == ActivationMode::Exact && model.recurrent && pins.state &&
                *pins.state != RecurrentStateStorage::FP32) {
                continue;
            }
            // Qwen4's BF16 QSA prefill has no invariant form (validate_state_storage).
            if (mode == ActivationMode::Exact && kv == KvCacheStorage::BFloat16 &&
                model.family == "qwen4_moe_text") {
                continue;
            }
            const Coupled coupled = coupled_storages(model, kv, mode, pins);
            for (const std::size_t drafter : drafters) {
                for (const std::uint32_t chunk : chunks) {
                    out.scored.push_back(
                        score(model, reference_model, card, ref, quant,
                              {kv, coupled.ring, coupled.state, mode, chunk, drafter}, task,
                              own_context, rates, reference_rates));
                }
            }
        }
    }
    // The family's defaults: the automatic KV codec and --activations fast, unless pinned.
    const KvCacheStorage default_kv          = pins.kv.value_or(allowed.automatic_kv);
    const ActivationMode default_activations = pins.activations.value_or(ActivationMode::Fast);
    // A candidate the selection may take: any under the worth; only the family's defaults else.
    // The chunk is free where its shares decide (it has no accuracy term: the worth among chunks is
    // their speed on the reference card), else the default.
    // Where the worth does not decide, the drafter is the server's resolved profile's.
    // A drafter is weighed only where its gain is measured at the task's streams: one published
    // without its speeds, or without the depth its load table bounds them to (#303), would weigh
    // a gain of 1 and lose to plain decode for its memory alone. Such a drafter is left out of
    // the worth, not the others with it (#1330: the 27B's unpriced DFlash2 thinking drafter kept
    // its measured MTP from being weighed). The profile's own drafter must be measured for the
    // worth to decide at all: else plain decode or another drafter would displace it on a gain
    // nobody measured.
    const std::size_t default_drafter = pins.drafter.value_or(model.default_drafter);
    const std::uint32_t streams       = std::max<std::uint32_t>(task.concurrency, 1);
    const auto weighable              = [&](std::size_t d) {
        return d == 0 || model.drafters[d - 1].measured_at(streams);
    };
    // ... and only where something besides the profile's own choice is left to weigh.
    bool other_weighable = false;
    for (std::size_t d = 0; d <= model.drafters.size(); ++d) {
        other_weighable = other_weighable || (d != default_drafter && weighable(d));
    }
    out.drafter_by_worth = out.by_worth && !pins.drafter && other_weighable &&
                           default_drafter <= model.drafters.size() && weighable(default_drafter);
    if (out.drafter_by_worth) {
        for (std::size_t d = 1; d <= model.drafters.size(); ++d) {
            if (!weighable(d)) { out.drafter_not_measured.push_back(d); }
        }
    }
    // Under the worth, the activations only where the exact-route factor decides too and the user
    // pinned no mode (a pinned one is theirs, as a pinned chunk or drafter is), and each KV codec
    // only where its own read cost on the generation rests on two lab cards (kv_decides).
    out.activations_by_worth = out.by_worth && ref && ref->activations_decide && !pins.activations;
    if (out.by_worth) {
        for (const KvCacheStorage kv : kvs) {
            if (!kv_decides(model, generation_of(card), kv)) { out.kv_not_decided.push_back(kv); }
        }
    }
    const auto kv_by_worth = [&](KvCacheStorage kv) {
        return out.by_worth && std::find(out.kv_not_decided.begin(), out.kv_not_decided.end(),
                                         kv) == out.kv_not_decided.end();
    };
    // Raised when the profile's own drafter holds no context at all (below): 1, the other
    // drafters measured at these streams are eligible; 2, every other drafter, as the start's fit
    // fallbacks serve one that fits. Never plain decode for it: speculation stays the default.
    int widened = 0;
    // Raised where kNarrowChunks are candidates too (add_narrow, below): the drafters', where none
    // has room at the default chunk; all, where nothing holds the asked context.
    bool narrowed = false;
    // What the selection may take whatever the drafter: the chunk and the activations, then the KV
    // codec too.
    const auto runs = [&](const Scored& s) {
        const bool chunk_ok = out.chunk_by_speed || s.candidate.chunk == default_chunk ||
                              (narrowed && s.candidate.chunk < default_chunk);
        return chunk_ok &&
               (out.activations_by_worth || s.candidate.activations == default_activations);
    };
    const auto stored = [&](const Scored& s) {
        return runs(s) && (kv_by_worth(s.candidate.kv) || s.candidate.kv == default_kv);
    };
    const auto weighed = [&](const Scored& s) { // its drafter
        if (only) { return s.candidate.drafter == 0 || s.candidate.drafter == *only; }
        const bool wide = s.candidate.drafter != 0 &&
                          (widened >= 2 || (widened == 1 && weighable(s.candidate.drafter)));
        return wide || s.candidate.drafter == default_drafter ||
               (out.drafter_by_worth && weighable(s.candidate.drafter));
    };
    const auto eligible = [&](const Scored& s) { return stored(s) && weighed(s); };
    // Each stream's own context in turn (a pinned one, or Auto's steps): the first that holds an
    // eligible candidate takes its best.
    // The request mix is priced at the context being tried: its long prompt is the context less
    // the answer, so a step below the largest asked (Auto's 16K, 8K) prices a shorter one, never a
    // prompt the stream cannot hold. The candidates were scored at the largest asked context; a
    // step whose long prompt differs scores them again.
    // The resolution rule weighs a comparison with the best worth at the band of the wider basis of
    // the two estimates (#618): one that does not decide (Resolution::decides: a one-card or
    // assumed error) is resolved at its Own floor, the Own band it widens, never beyond (AGENTS.md:
    // a lab constant decides only on two cards). The choice reports the best worth's own band.
    std::optional<std::size_t> chosen;
    std::uint32_t settled = 0;
    bool resolved         = false;
    std::size_t anchor    = 0;
    Task priced           = task;
    std::optional<OwnContext> alone; // what plain decode holds on a longer step than any drafter
    // One step: the best of the eligible candidates that hold it, in `chosen` (nullopt: none does);
    // a drafter whose start takes no request of `request` tokens is left out (0: none is). Returns
    // whether a drafter is among them.
    const auto try_step = [&](std::uint32_t context, std::uint32_t request) {
        chosen.reset();
        out.drafter_by_load_out.clear();
        out.drafter_by_asked_out.clear();
        bool drafts = false;
        Task at     = task;
        at.contexts = {context};
        if (at.long_prompt() != priced.long_prompt()) {
            for (Scored& s : out.scored) {
                s = score(model, reference_model, card, ref, quant, s.candidate, at, own_context,
                          rates, reference_rates);
            }
            priced = at;
        }
        std::vector<std::size_t> holding;
        for (std::size_t i = 0; i < out.scored.size(); ++i) {
            const Scored& s = out.scored[i];
            if (!eligible(s) || !held_of(s).holds(context)) { continue; }
            if (s.candidate.drafter != 0 && s.longest != 0 && s.longest < request) { continue; }
            holding.push_back(i);
            drafts = drafts || s.candidate.drafter != 0;
            if (!chosen || better(s, i, out.scored[*chosen], *chosen)) { chosen = i; }
        }
        // A drafter that answers the request mix sooner than plain decode's best is served, over
        // whatever codec it has room for: speculation comes before the codec's error, as each
        // request's own context comes before both. Among several the one the load price ranks first
        // (ModelFacts::drafter_load_price, DECISIONS 117), else the best worth. None that loses
        // at the streams asked for, to plain decode or to another drafter (DECISIONS 390).
        if (chosen && out.drafter_by_worth) {
            std::vector<std::optional<std::size_t>> best_of(model.drafters.size() + 1);
            for (const std::size_t i : holding) {
                auto& best = best_of[out.scored[i].candidate.drafter];
                if (!best || better(out.scored[i], i, out.scored[*best], *best)) { best = i; }
            }
            const bool priced_loads = model.drafter_load_price.size() == model.drafters.size();
            const auto wait         = [&](const Scored& s, const OwnContext& held) {
                return context_wait(reference_model, ref->card, quant, s.candidate, task, held,
                                            reference_rates);
            };
            // Plain decode's on the longest step it holds, the drafter's here.
            double plain_wait = 0;
            if (best_of[0]) {
                const Scored& bare = out.scored[*best_of[0]];
                plain_wait         = wait(bare, alone.value_or(held_of(bare)));
            }
            std::vector<std::size_t> ahead; // of plain decode
            for (std::size_t d = 1; d <= model.drafters.size(); ++d) {
                const auto& own = best_of[d];
                if (!own) { continue; }
                if (best_of[0]) {
                    const Scored &bare = out.scored[*best_of[0]], &s = out.scored[*own];
                    const double waits = plain_wait - wait(s, held_of(s));
                    if (std::log(bare.decision_seconds / s.decision_seconds) + waits <= kWorthTie ||
                        std::log(bare.asked_seconds / s.asked_seconds) < -spec::kAskedLoadLoss) {
                        continue;
                    }
                }
                ahead.push_back(d);
            }
            const auto price_of = [&](std::size_t d) {
                const spec::OverLoads gain = drafter_loads(model, d);
                const spec::OverLoads cost =
                    narrow_chunk_cost(reference_model, ref->card, quant, out.scored[*best_of[d]],
                                      default_chunk, priced, reference_rates);
                return spec::OverLoads{gain.mean - cost.mean, gain.asked - cost.asked};
            };
            std::size_t pick = 0;
            if (priced_loads && !ahead.empty()) {
                std::vector<spec::OverLoads> prices;
                for (const std::size_t d : ahead) { prices.push_back(price_of(d)); }
                pick = ahead[spec::first_over_loads(prices)];
            } else {
                for (const std::size_t d : ahead) {
                    if (pick == 0 || better(out.scored[*best_of[d]], *best_of[d],
                                            out.scored[*best_of[pick]], *best_of[pick])) {
                        pick = d;
                    }
                }
            }
            if (priced_loads && pick != 0) {
                const spec::OverLoads taken = price_of(pick);
                for (std::size_t d = 1; d <= model.drafters.size(); ++d) {
                    if (d == pick || !best_of[d]) { continue; }
                    const spec::OverLoads other = price_of(d);
                    const bool slower =
                        other.mean > taken.mean && other.asked < taken.asked - spec::kAskedLoadLoss;
                    (slower ? out.drafter_by_asked_out : out.drafter_by_load_out).push_back(d);
                }
            }
            if (best_of[pick]) {
                chosen = best_of[pick];
                std::erase_if(holding, [&](std::size_t i) {
                    const std::size_t d = out.scored[i].candidate.drafter;
                    return d != 0 && d != pick;
                });
            }
        }
        if (chosen) {
            const std::size_t best = *chosen;
            chosen                 = resolve_within_resolution(out.scored, holding, best, bands);
            resolved               = *chosen != best;
            anchor                 = best;
            settled                = context;
            for (const std::size_t i : holding) {
                out.scored[i].weighed_at = resolution_width(resolution_for(
                    bands, widest(out.scored[best].decision_basis, out.scored[i].decision_basis)));
            }
        }
        return drafts;
    };
    // The candidates `admits` takes at the default chunk, at the narrower ones too: their working
    // memory is smaller, and the worth prices their prompts (DECISIONS 197). An MoE's below
    // kMoeNarrowestChunk are the `last` ones: drafters that still answer the usual request sooner
    // than plain decode does at the default chunk.
    const auto add_narrow = [&](const auto& admits, bool last = false) {
        const auto seconds = [&](const Candidate& c) {
            return single_request_seconds(model, card, quant, c, task, task.prompt, nullptr,
                                          &rates);
        };
        const std::size_t listed = out.scored.size();
        for (std::size_t i = 0; i < listed; ++i) {
            const Candidate wide = out.scored[i].candidate;
            if (wide.chunk != default_chunk || !admits(out.scored[i])) { continue; }
            Candidate bare = wide;
            bare.drafter   = 0;
            for (const std::uint32_t chunk : kNarrowChunks) {
                Candidate c = wide;
                c.chunk     = chunk;
                if ((model.moe() && chunk < kMoeNarrowestChunk) != last ||
                    (last && seconds(c) >= seconds(bare)) ||
                    std::any_of(out.scored.begin(), out.scored.end(),
                                [&](const Scored& s) { return s.candidate == c; })) {
                    continue;
                }
                out.scored.push_back(score(model, reference_model, card, ref, quant, c, priced,
                                           own_context, rates, reference_rates));
            }
        }
        narrowed = true;
    };
    // Auto's steps are this rule's own, not the user's ask: one plain decode holds alone does not
    // take a drafter from the model (DECISIONS 188). The walk goes on to the first shorter step a
    // drafter holds with room for a long request (runtime::drafter_keeps), and it is served from
    // there where it beats plain decode there; else plain decode has the longest step it holds.
    // Where plain decode is served over the model's drafters, the walk is taken once more with the
    // drafters at narrower prefill chunks, whose working memory is smaller: the worth prices their
    // prompts. Not only where none has room: one that just fits, at a short context, and is not
    // worth it hid the narrower ones from a start with more memory (#2343). An asked context has
    // one step. The quantization rule reads a row's first step whatever holds it
    // (Task::first_step).
    std::uint32_t plain_reach = 0; // the longest request plain decode takes, where it is weighed so
    const auto settle         = [&] {
        const bool waits = !task.first_step &&
                           std::any_of(out.scored.begin(), out.scored.end(), [&](const Scored& s) {
                               return s.candidate.drafter != 0 && eligible(s);
                           });
        std::uint32_t plain_alone = 0;
        // Whether plain decode was served for want of room: every step it holds, no drafter does.
        const auto walk = [&] {
            std::uint32_t request = 0;
            bool room             = false;
            plain_alone           = 0;
            for (const std::uint32_t context : task.contexts) {
                const bool drafts = try_step(context, request);
                if (!chosen) { continue; }
                if (out.scored[*chosen].candidate.drafter != 0) {
                    out.plain_context = plain_alone;
                    return false;
                }
                room = room || drafts;
                if (room || !waits) { break; }
                if (plain_alone == 0) {
                    plain_alone = context;
                    plain_reach = out.scored[*chosen].longest;
                    alone       = held_of(out.scored[*chosen]);
                    request     = runtime::drafter_keeps(plain_reach);
                }
            }
            if (plain_alone != 0) { try_step(plain_alone, 0); }
            return waits && !room && plain_alone != 0;
        };
        out.drafterless = walk();
        if (narrowed || pins.chunk) { return; }
        for (const bool last : {false, true}) {
            const bool bare = waits && chosen && out.scored[*chosen].candidate.drafter == 0;
            if (last ? !out.drafterless || !model.moe() : !bare) { return; }
            add_narrow([&](const Scored& s) { return s.candidate.drafter != 0 && eligible(s); },
                       last);
            out.drafterless = walk();
        }
    };
    settle();
    // The profile's own drafter holds no context (a measured DFlash2 profile whose drafter leaves
    // too little memory for the asked streams, #1508) and the worth does not weigh the drafters:
    // the choice is not left without a candidate; it takes the best that holds one, a drafter
    // measured at these streams before one never measured.
    for (const int step : {1, 2}) {
        if (chosen || pins.drafter || out.drafter_by_worth || default_drafter == 0) { break; }
        widened = step;
        settle();
    }
    // What the rule's own candidates leave short: none holds the asked context (#1599: RTX 3090,
    // gemma-4-31B UD-Q4_K_XL at --max-concurrency 8: the family's bf16 window rings leave no rung,
    // FP8 rings 15,680 tokens for the 8 lanes), each request gets a shorter step than Auto's first,
    // or no drafter has room. A request's context and the drafter come before the means (DECISIONS
    // 216): every KV codec and every chunk is a candidate there, and what a start gives its
    // requests orders them by the quantization rule's steps: the context each holds of its own,
    // then the longest request; at the same steps the storages and the drafter the rule weighs,
    // then the worth, which prices the rougher codec's error and the narrower chunk's prompts
    // (without a reference card on the board's own estimate). A drafter counts as on the steps
    // above (DECISIONS 188): while it leaves the longest request what runtime::drafter_keeps asks
    // beside the best plain decode's at the default chunk. Else plain decode is served. Below the
    // asked context the plan's survival rung warns as before.
    const std::uint32_t asked = task.contexts.empty() ? 0 : task.contexts.back();
    bool beyond_defaults      = false; // chosen among those, not the rule's own
    bool drafter_kept         = false; // for the drafter, where plain decode was the rule's own
    // The context each stream is served: its own up to the asked one, that of the pool the rule
    // keeps for a drafter, else its survival rung's.
    const auto served_of = [&](const Scored& s) {
        const OwnContext held = held_of(s);
        if (held.tokens != 0) { return std::min(held.tokens, asked); }
        return held.pool_contexts != 0 ? held.pool_context : held.survival;
    };
    const auto plain    = [&](const Scored& s) { return s.candidate.drafter == 0; };
    const auto own_step = [&](const Scored& s) -> std::uint32_t {
        const OwnContext held = held_of(s);
        for (const std::uint32_t step : task.contexts) {
            if (held.holds(step)) { return step; }
        }
        return 0;
    };
    if (!chosen || out.drafterless || settled < task.contexts.front()) {
        // Plain decode chosen beside drafters with room: the worth's, whatever the means.
        const bool plain_wins = chosen && plain(out.scored[*chosen]) && !out.drafterless;
        const auto before     = std::tuple{out, chosen, settled, resolved, anchor, priced};
        widened               = 0; // `eligible` is the rule's own drafter again
        // The longest request the start that serves a candidate takes, and the step it holds: an
        // asked context, below them their last one halved.
        const auto reach = [&](const Scored& s) {
            return std::max(
                {s.longest, s.own_context, served_of(s), s.pool_contexts * s.pool_context});
        };
        const auto step_of = [&](std::uint32_t tokens) -> std::uint32_t {
            for (const std::uint32_t step : task.contexts) {
                if (tokens >= step) { return step; }
            }
            std::uint32_t step = asked;
            while (step > tokens) { step /= 2; }
            return step;
        };
        // The rule's own storages: beside a reference card those the worth weighs, without one the
        // default codec at the default chunk. Another drafter of the model that holds the step in
        // them comes before the rule's own over a rougher codec.
        const auto usual = [&](const Scored& s) {
            return ref ? stored(s)
                       : s.candidate.kv == default_kv && s.candidate.chunk == default_chunk;
        };
        const auto gives = [&](const Scored& s) {
            return std::tuple{own_step(s), step_of(reach(s)), usual(s), weighed(s)};
        };
        const auto worth = [&](const Scored& s) {
            return ref ? s.worth : -std::log(s.seconds) - task.accuracy_weight * s.accuracy.kld;
        };
        const auto best_of = [&](const auto& admitted) -> std::optional<std::size_t> {
            std::optional<std::size_t> best;
            for (std::size_t i = 0; i < out.scored.size(); ++i) {
                const Scored& s = out.scored[i];
                if (served_of(s) == 0 || !runs(s) || !admitted(s)) { continue; }
                if (!best) {
                    best = i;
                    continue;
                }
                const Scored& b = out.scored[*best];
                const auto x = gives(s), y = gives(b);
                const double gap         = worth(s) - worth(b);
                const std::uint32_t wide = s.candidate.chunk, other = b.candidate.chunk;
                // Where the estimate prices no chunk (Q8_0 on Turing), the wider one: it costs no
                // prompt anything.
                const bool above = x != y                      ? x > y
                                   : std::abs(gap) > kWorthTie ? gap > 0
                                   : wide != other             ? wide > other
                                                               : better(s, i, b, *best);
                if (above) { best = i; }
            }
            return best;
        };
        // The candidates are scored again at the step the pick reached before the worth breaks the
        // ties (Codex on #1603: a 1,024-token rung was ranked by the long request of the last step
        // settle() tried, which it cannot serve).
        const auto pick = [&](const auto& admitted) -> std::optional<std::size_t> {
            const std::optional<std::size_t> first = best_of(admitted);
            if (!first) { return first; }
            const std::uint32_t own = own_step(out.scored[*first]);
            Task at                 = task;
            at.contexts             = {own != 0 ? own : step_of(reach(out.scored[*first]))};
            if (at.long_prompt() != priced.long_prompt()) {
                for (Scored& s : out.scored) {
                    s = score(model, reference_model, card, ref, quant, s.candidate, at,
                              own_context, rates, reference_rates);
                }
                priced = at;
            }
            const std::size_t last = *best_of(admitted);
            settled                = own != 0 ? own : served_of(out.scored[last]);
            return last;
        };
        std::uint32_t row_step = 0;
        if (const auto bare = best_of(plain)) {
            plain_reach = reach(out.scored[*bare]);
            // The quantization rule reads a file at the first step that holds it, whatever holds it
            // there (Task::first_step): a drafter on a shorter one would let a smaller file win as
            // the largest that fits. The start of the file it picks takes the drafter, or one
            // within a step stands in (runtime::drafting_stand_in, #2326).
            if (task.first_step) { row_step = own_step(out.scored[*bare]); }
        }
        // An explicit --spec has no plain decode beside it: it stays with what it holds.
        const auto drafting = [&](const Scored& s) {
            return !plain(s) && (!only || weighed(s)) && own_step(s) >= row_step &&
                   reach(s) >= runtime::drafter_keeps(plain_reach);
        };
        std::optional<std::size_t> room;
        if (!pins.chunk) { add_narrow(runs); }
        if (!plain_wins) {
            room = pick(drafting);
            if (!room && !pins.chunk && model.moe()) {
                add_narrow([&](const Scored& s) { return !plain(s) && runs(s); }, true);
                room = pick(drafting);
            }
        }
        if (!room) { room = pick(plain); }
        // Over the rule's own means only for a longer step, or for the drafter on one of the steps
        // (the asked one, where a context is asked). Plain decode over the profile's own drafter,
        // which has no plain decode weighed beside it without a reference card, by the same
        // measure.
        const auto gains = [&](const Scored& r, const Scored& own) {
            if (plain(own) && !plain(r)) { return own_step(r) != 0; }
            const bool kept = plain(r) && !plain(own) && (out.drafter_by_worth || drafting(own));
            return !kept && own_step(r) > own_step(own);
        };
        if (chosen && !gains(out.scored[*room], out.scored[*chosen])) {
            std::tie(out, chosen, settled, resolved, anchor, priced) = before;
        } else if (room) {
            const Scored& s   = out.scored[*room];
            drafter_kept      = out.drafterless && !plain(s);
            chosen            = room;
            beyond_defaults   = true;
            anchor            = *room;
            resolved          = false;
            out.plain_context = 0;
            out.for_room      = !stored(s) || s.candidate.chunk < default_chunk;
            out.drafterless   = plain(s) && !plain_wins && !pins.drafter && !model.drafters.empty();
        }
    }
    // A drafter the rule's own candidates keep at a narrower chunk (DECISIONS 197) is for room too.
    if (chosen && out.scored[*chosen].candidate.chunk < default_chunk) { out.for_room = true; }
    const Resolution& band =
        resolution_for(bands, chosen ? out.scored[anchor].decision_basis : SpeedBasis::Own);
    out.resolution         = band.rms;
    out.resolution_basis   = band.basis;
    out.resolution_decides = band.decides;
    out.resolution_floor   = band.floor;
    if (!chosen) {
        out.why = "no candidate holds " + std::to_string(task.contexts.empty() ? 0 : task.contexts.back()) +
                  " tokens for each of " + std::to_string(task.concurrency) + " streams";
        out.why_code = "no_fit";
        return out;
    }
    out.why_code = out.by_worth ? "by_worth" : "defaults";
    // Why the family's defaults stand, where they do.
    std::string defaults_why;
    if (!ref) {
        defaults_why = std::string(generation_of(card)) + " has no reference card";
    } else if (!ref->decides) {
        defaults_why = ref->why;
    } else if (accuracy_decides(generation_of(card), model.family, &defaults_why)) {
        // The terms rest on two cards (no reason written): a closed Gates::accuracy kept them out.
        defaults_why = "the accuracy gate is closed";
    }
    out.chosen                     = chosen;
    out.context                    = settled;
    out.resolved_within_resolution = resolved;
    out.anchor                     = anchor;
    out.anchor_worth               = out.scored[anchor].worth;
    for (Scored& s : out.scored) {
        // Below the asked context, a candidate fits the context settled on as it is served.
        s.fits = held_of(s).holds(settled) || (beyond_defaults && served_of(s) >= settled);
    }
    const Scored& c = out.scored[*chosen];
    // The chunk a carried curve predicts (an estimate to verify, never a pick): the widest-chunk
    // candidates of the chosen configuration that hold the settled context, on the board's own
    // rates; a wider chunk must be faster by more than the tie to displace the narrower.
    if (out.chunk_basis == ChunkBasis::CarriedCurve && !pins.chunk &&
        c.candidate.chunk >= default_chunk) {
        double best = request_seconds(model, card, quant, c.candidate, priced, nullptr, &rates);
        out.chunk_estimate = c.candidate.chunk;
        for (const std::uint32_t chunk : kMoeChunks) {
            Candidate v = c.candidate;
            v.chunk     = chunk;
            if (chunk == c.candidate.chunk || (own_context && !own_context(v).holds(settled))) {
                continue;
            }
            const double seconds = request_seconds(model, card, quant, v, priced, nullptr, &rates);
            if ((chunk < out.chunk_estimate && seconds <= best * (1 + kWorthTie)) ||
                seconds < best * (1 - kWorthTie)) {
                best               = seconds;
                out.chunk_estimate = chunk;
            }
        }
    }
    // The plain decode of a larger worth that the drafter came before (its KV codec errs less).
    const Scored* finer = nullptr;
    if (out.by_worth && !pins.drafter && !plain(c)) {
        for (const Scored& s : out.scored) {
            if (plain(s) && eligible(s) && s.fits &&
                s.worth > (finer != nullptr ? finer->worth : c.worth) + kWorthTie) {
                finer = &s;
            }
        }
    }
    // Below its steps a candidate is served on a rung whose pool the streams share.
    const bool each = !beyond_defaults || c.own_context >= settled;
    out.why =
        quant.label + (each ? ": every stream holds " : ": one request holds up to ") +
        std::to_string(settled) + " tokens" +
        (out.plain_context != 0
             ? " beside the drafter (" + std::to_string(out.plain_context) + " only without one)"
             : std::string()) +
        "; KV " + std::string(kv_cache_storage_name(c.candidate.kv)) + ", activations " +
        activation_name(c.candidate.activations) +
        (out.by_worth
             ? (resolved
                    ? (std::log(c.decision_seconds / out.scored[anchor].decision_seconds) <=
                               c.weighed_at + kWorthTie
                           ? ": the more accurate one inside the speed estimate's resolution (" +
                                 fixed(100 * c.weighed_at, 1) + " %) of the best worth"
                           : ": more accurate than and no slower than the pick inside the "
                             "speed estimate's resolution of the best worth")
                    : std::string(": the best worth")) +
                   " on the " + std::string(generation_of(card)) + " reference card (" +
                   fixed(c.decision_seconds, 2) + " s on " + request_mix_text(priced) +
                   " there, KLD " + fixed(c.accuracy.kld, 4) + ")" +
                   (out.resolution_decides
                        ? std::string()
                        : "; the best worth's speed estimate is " +
                              std::string(resolution_basis_name(out.resolution_basis)) +
                              ": its band, " + fixed(100 * out.resolution, 1) +
                              " %, rests on one lab card or is assumed, so the rule weighed it "
                              "at its own floor, " +
                              fixed(100 * out.resolution_floor, 1) + " %")
             : ": the family's defaults (" + defaults_why + ")") +
        (out.by_worth && !out.activations_by_worth && !pins.activations
             ? "; activations: the family's default (" + std::string(generation_of(card)) +
                   "'s exact-route factor does not rest on two lab cards)"
             : std::string()) +
        (out.chunk_by_speed ? "; chunk " + std::to_string(c.candidate.chunk) +
                                  ": the fastest prefill on the reference card"
                            : "") +
        (narrowed && c.candidate.chunk < default_chunk
             ? "; chunk " + std::to_string(c.candidate.chunk) +
                   (beyond_defaults ? ": a longer request than at "
                                    : ": the drafter has no room at ") +
                   std::to_string(default_chunk)
             : std::string()) +
        (model.drafters.empty() ? std::string() : "; speculation " + c.drafter) +
        (finer != nullptr ? " (plain decode has room for KV " +
                                std::string(kv_cache_storage_name(finer->candidate.kv)) +
                                " and would take " + fixed(finer->decision_seconds, 2) + " s)"
                          : std::string()) +
        (out.drafterless ? " (beside a drafter a request would have less than " +
                               std::to_string(runtime::drafter_keeps(plain_reach)) + " of the " +
                               std::to_string(plain_reach) + " tokens it has without one)"
                         : std::string()) +
        (!beyond_defaults ? std::string()
         : drafter_kept   ? "; no drafter has room among the candidates the rule weighs: the best "
                            "beyond them"
         : settled < asked || !each
             ? "; no candidate holds " + std::to_string(asked) + " tokens for each of " +
                   std::to_string(task.concurrency) +
                   " streams: the best of those with the longest request"
             : "; the candidates the rule weighs hold no " + std::to_string(settled) +
                   " tokens for each of " + std::to_string(task.concurrency) +
                   " streams: the best that does beyond them");
    // The coupled storages' other values beside the chosen (to explain them; never chosen).
    std::vector<Candidate> variants;
    if (model.recurrent && !pins.state) {
        for (const RecurrentStateStorage st :
             {RecurrentStateStorage::FP32, RecurrentStateStorage::FP16, RecurrentStateStorage::BF16}) {
            if (st == c.candidate.state ||
                (c.candidate.activations == ActivationMode::Exact && st != RecurrentStateStorage::FP32)) {
                continue;
            }
            Candidate v = c.candidate;
            v.state     = st;
            variants.push_back(v);
        }
    }
    if (model.window > 0 && model.fp8_ring && !pins.ring) {
        for (const KvCacheStorage ring : {KvCacheStorage::BFloat16, KvCacheStorage::Fp8E4M3Row256}) {
            if (ring == c.candidate.ring) { continue; }
            Candidate v = c.candidate;
            v.ring      = ring;
            variants.push_back(v);
        }
    }
    for (const Candidate& v : variants) {
        Scored s  = score(model, reference_model, card, ref, quant, v, priced, own_context, rates,
                          reference_rates);
        s.variant = true;
        s.fits    = held_of(s).holds(settled);
        out.scored.push_back(std::move(s));
    }
    return out;
}

} // namespace

Choice choose(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
              const Allowed& allowed, const Pins& pins, const Task& task,
              const OwnContextFn& own_context, const Gates& gates) {
    Choice out = choose_beside(model, card, quant, allowed, pins, task, own_context, gates, {});
    if (!weighs_context(task) || !out.drafter_by_worth || !out.chosen ||
        model.drafters.size() < 2) {
        return out;
    }
    // Weighed all at once, the drafters that hold the first step leave the others out, however
    // little these miss it by. So each has its own start beside plain decode, with the codec and
    // the chunk of that start's order (DECISIONS 216), and the starts are weighed: what each
    // drafter gains over the loads (DECISIONS 117), less the wait for context and the codec's
    // error.
    const auto ref                   = reference_of(card, gates);
    const ModelFacts reference_model = reference_view(model);
    const bool priced_loads          = model.drafter_load_price.size() == model.drafters.size();
    const std::uint32_t default_chunk = pins.chunk.value_or(kDefaultChunk);
    PrefillRates rates, reference_rates;

    struct Start {
        std::size_t drafter;
        spec::OverLoads gain;  // in ln of the request mix's time
        spec::OverLoads worth; // and less what it costs
        std::string text;
    };

    std::vector<Start> starts;
    std::vector<Choice> own_starts; // theirs
    for (std::size_t d = 1; d <= model.drafters.size(); ++d) {
        if (std::ranges::find(out.drafter_not_measured, d) != out.drafter_not_measured.end()) {
            continue;
        }
        Choice own = choose_beside(model, card, quant, allowed, pins, task, own_context, gates, d);
        if (!own.chosen || own.scored[*own.chosen].candidate.drafter != d) { continue; }
        const Scored s =
            score(model, reference_model, card, ref, quant, own.scored[*own.chosen].candidate, task,
                  own_context, rates, reference_rates);
        spec::OverLoads gain{-std::log(s.decision_seconds), -std::log(s.asked_seconds)};
        if (priced_loads) {
            const spec::OverLoads narrow = narrow_chunk_cost(reference_model, ref->card, quant, s,
                                                             default_chunk, task, reference_rates);
            gain                         = drafter_loads(model, d);
            gain                         = {gain.mean - narrow.mean, gain.asked - narrow.asked};
        }
        const double cost = context_wait(reference_model, ref->card, quant, s.candidate, task,
                                         held_of(s), reference_rates) +
                            task.accuracy_weight * s.accuracy.kld;
        starts.push_back({d,
                          gain,
                          {gain.mean - cost, gain.asked - cost},
                          s.drafter + " over KV " +
                              std::string(kv_cache_storage_name(s.candidate.kv)) + ", " +
                              std::to_string(s.longest != 0 ? s.longest : s.survival_context) +
                              " tokens in all"});
        own_starts.push_back(std::move(own));
    }
    if (starts.empty()) { return out; }
    // Out is a start slower at the load asked for than one that is worth more there. One that only
    // costs more, in context or by its codec's error, stays: the worth over the loads weighs that.
    const auto slower_as_asked = [&](const Start& s) {
        return std::ranges::any_of(starts, [&](const Start& other) {
            return other.gain.asked - s.gain.asked > spec::kAskedLoadLoss &&
                   other.worth.asked - s.worth.asked > spec::kAskedLoadLoss;
        });
    };
    std::size_t taken = starts.size();
    for (std::size_t i = 0; i < starts.size(); ++i) {
        if (slower_as_asked(starts[i])) { continue; }
        if (taken == starts.size() || starts[i].worth.mean > starts[taken].worth.mean + kWorthTie) {
            taken = i;
        }
    }
    std::optional<Choice> best = std::move(own_starts[taken]);
    best->drafter_by_load_out.clear();
    best->drafter_by_asked_out.clear();
    for (const Start& s : starts) {
        if (s.drafter == starts[taken].drafter) { continue; }
        const double more  = s.gain.mean - starts[taken].gain.mean;
        const double asked = s.gain.asked - starts[taken].gain.asked;
        if (more > kWorthTie) {
            (asked < -spec::kAskedLoadLoss ? best->drafter_by_asked_out
                                           : best->drafter_by_context_out)
                .push_back(s.drafter);
        } else if (priced_loads) {
            best->drafter_by_load_out.push_back(s.drafter);
        }
        best->why += "; weighed against " + s.text + ", x" + fixed(std::exp(more), 2) +
                     " as fast (x" + fixed(std::exp(asked), 2) + " at the streams asked for)";
    }
    return std::move(*best);
}

std::size_t resolve_within_resolution(const std::vector<Scored>& scored,
                                      const std::vector<std::size_t>& eligible, std::size_t anchor,
                                      double resolution) noexcept {
    const Resolution one{ResolutionBasis::Own, resolution, resolution > 0, resolution};
    return resolve_within_resolution(scored, eligible, anchor, Resolutions{one, one, one});
}

namespace {

// Between two candidates of equal KLD (#918: the drafters of one set of storages, whose accuracy
// terms are the same), the fewer seconds by more than the tie, then the lower index: the index
// alone handed the pick to the earliest listed, often plain decode, whatever the drafters' worth.
// As fast: the index.
bool faster_or_first(const Scored& s, std::size_t i, const Scored& p, std::size_t at) noexcept {
    const double gap = std::log(s.decision_seconds / p.decision_seconds);
    if (gap < -kWorthTie) { return true; }
    if (gap > kWorthTie) { return false; }
    return i < at;
}

} // namespace

std::size_t resolve_within_resolution(const std::vector<Scored>& scored,
                                      const std::vector<std::size_t>& eligible, std::size_t anchor,
                                      const Resolutions& bands) noexcept {
    std::size_t pick = anchor;
    const Scored& a  = scored[anchor];
    if (!(a.decision_seconds > 0)) { return pick; }
    for (const std::size_t i : eligible) {
        const Scored& s = scored[i];
        // Strictly more accurate (a NaN KLD never is), and not slower than the resolution of the
        // two's comparison: its full width where it decides, else its Own floor (a one-card or
        // assumed band never widens the decision).
        if (!(s.decision_seconds > 0) || !(s.accuracy.kld + kWorthTie < a.accuracy.kld)) {
            continue;
        }
        const double width =
            resolution_width(resolution_for(bands, widest(a.decision_basis, s.decision_basis)));
        if (!(width > 0) || std::log(s.decision_seconds / a.decision_seconds) > width + kWorthTie) {
            continue;
        }
        const Scored& p = scored[pick];
        if (pick == anchor || s.accuracy.kld < p.accuracy.kld - kWorthTie ||
            (std::abs(s.accuracy.kld - p.accuracy.kld) <= kWorthTie &&
             faster_or_first(s, i, p, pick))) {
            pick = i;
        }
    }
    // A moved pick is never dominated: among the candidates no slower and strictly more accurate
    // than it, or as accurate and faster by more than the tie (#918), the one of the lowest KLD,
    // then the fewer seconds, then the lowest index, takes it (comparisons of unequal widths could
    // otherwise leave it out). Such a pick may lie beyond its own comparison's width of the
    // anchor; it is no slower than one inside its band. Every step lowers the KLD by more than the
    // tie, or keeps it and lowers the seconds by more than the tie: the pass ends.
    for (bool again = pick != anchor; again;) {
        again           = false;
        const Scored& p = scored[pick];
        std::optional<std::size_t> by;
        for (const std::size_t i : eligible) {
            const Scored& s = scored[i];
            const bool more_accurate = s.accuracy.kld + kWorthTie < p.accuracy.kld;
            const bool as_accurate_faster =
                std::abs(s.accuracy.kld - p.accuracy.kld) <= kWorthTie &&
                std::log(s.decision_seconds / p.decision_seconds) < -kWorthTie;
            if (!(s.decision_seconds > 0) || s.decision_seconds > p.decision_seconds ||
                !(more_accurate || as_accurate_faster)) {
                continue;
            }
            const bool lower = !by || s.accuracy.kld < scored[*by].accuracy.kld - kWorthTie;
            const bool tie = by && std::abs(s.accuracy.kld - scored[*by].accuracy.kld) <= kWorthTie;
            if (lower || (tie && faster_or_first(s, i, scored[*by], *by))) { by = i; }
        }
        if (by) {
            pick  = *by;
            again = true;
        }
    }
    return pick;
}

std::vector<Alternative> explain(const Choice& choice) {
    std::vector<Alternative> out;
    if (!choice.chosen) { return out; }
    const Scored& chosen = choice.scored[*choice.chosen];
    const Candidate& c   = chosen.candidate;
    // The band of a comparison by the wider basis of its two estimates, and the width the rule
    // weighs it at (#618).
    const auto band_of = [&](const Scored& x, const Scored& y) -> const Resolution& {
        return resolution_for(choice.resolutions, widest(x.decision_basis, y.decision_basis));
    };
    const auto width_text = [&](const Resolution& b) {
        return fixed(100 * resolution_width(b), 1) + " % decode rms" +
               (b.decides ? std::string()
                          : ", " + std::string(resolution_basis_name(b.basis)) + ": its " +
                                fixed(100 * b.rms, 1) +
                                " % rests on one lab card or is assumed, so the Own floor");
    };
    // Why the best worth was passed over: the chosen lies inside the band of their comparison, or
    // (the dominance guard) beyond it, no slower than a candidate inside it and more accurate.
    const auto anchor_text = [&](const Scored& a) {
        const Resolution& b = band_of(a, chosen);
        const bool inside   = a.decision_seconds > 0 && chosen.decision_seconds > 0 &&
                            std::log(chosen.decision_seconds / a.decision_seconds) <=
                                resolution_width(b) + kWorthTie;
        return inside ? "inside the speed estimate's resolution (" + width_text(b) +
                            "): the chosen is the more accurate"
                      : std::string("beyond the speed estimate's resolution (") + width_text(b) +
                            "), but no slower than a candidate inside it and more accurate: the "
                            "chosen dominates that one";
    };
    const auto value_of = [&](const Scored& s, Axis axis) -> std::string {
        switch (axis) {
        case Axis::Kv: return std::string(kv_cache_storage_name(s.candidate.kv));
        case Axis::Ring: return std::string(kv_cache_storage_name(s.candidate.ring));
        case Axis::State: return std::string(recurrent_state_storage_name(s.candidate.state));
        case Axis::Activations: return activation_name(s.candidate.activations);
        case Axis::Chunk: return std::to_string(s.candidate.chunk);
        case Axis::Drafter: return s.drafter;
        case Axis::Quant: break; // one quantization: not an axis of the choice
        }
        return "";
    };
    // The chosen candidate but for `axis`: a main axis keeps the other main axes (its coupled
    // storages follow it: exact takes the FP32 state), a coupled one keeps everything else. Beside
    // a drafter at a narrower chunk plain decode is the one at the default chunk, its own.
    const auto same_but = [&](const Candidate& x, Axis axis) {
        const bool own_chunk = axis == Axis::Drafter && x.drafter == 0 && c.chunk < kDefaultChunk;
        const bool main      = (axis == Axis::Kv || x.kv == c.kv) &&
                          (axis == Axis::Activations || x.activations == c.activations) &&
                          (axis == Axis::Chunk || x.chunk == c.chunk || own_chunk) &&
                          (axis == Axis::Drafter || x.drafter == c.drafter);
        if (axis != Axis::State && axis != Axis::Ring) { return main; }
        return main && (axis == Axis::State || x.state == c.state) && (axis == Axis::Ring || x.ring == c.ring);
    };
    for (const Axis axis : {Axis::Kv, Axis::Activations, Axis::Drafter, Axis::Chunk, Axis::State,
                            Axis::Ring}) {
        const bool coupled = axis == Axis::State || axis == Axis::Ring;
        for (const Scored& s : choice.scored) {
            if (s.variant != coupled && &s != &chosen) { continue; }
            if (!same_but(s.candidate, axis)) { continue; }
            if (&s == &chosen) {
                // The chosen value of an axis is listed only when the axis has another value beside.
                const bool any = std::any_of(choice.scored.begin(), choice.scored.end(), [&](const Scored& v) {
                    return &v != &chosen && v.variant == coupled && same_but(v.candidate, axis);
                });
                if (!any) { continue; }
            }
            Alternative alt;
            alt.axis   = axis;
            alt.scored = &s;
            alt.value  = value_of(s, axis);
            if (&s == &chosen) {
                // the chosen value
            } else if (axis == Axis::Drafter &&
                       std::ranges::find(choice.drafter_by_context_out, s.candidate.drafter) !=
                           choice.drafter_by_context_out.end()) {
                alt.why_code = "less_context";
                alt.why_not  = "it gains more, and not enough for the context it leaves the "
                               "requests or the rougher KV codec it needs";
            } else if (axis == Axis::Drafter &&
                       std::ranges::find(choice.drafter_by_asked_out, s.candidate.drafter) !=
                           choice.drafter_by_asked_out.end()) {
                alt.why_code = "slower_as_asked";
                alt.why_not = "it gains more at fewer streams, and is slower at the ones asked for";
            } else if (!s.fits) {
                alt.why_code = "no_fit";
                alt.why_not  = "does not hold the asked context (" + std::to_string(s.own_context) + " each)";
                // A faster drafter the asked context and streams leave out: said with its gain.
                if (axis == Axis::Drafter && s.speed.decode_per_stream > chosen.speed.decode_per_stream) {
                    alt.why_not += ", though it decodes x" +
                                   fixed(s.speed.decode_per_stream / chosen.speed.decode_per_stream, 2) +
                                   " as fast";
                }
            } else if (coupled) {
                alt.why_code = "coupled";
                alt.why_not  = "follows the KV codec and the activations (pin it with its flag)";
            } else if (axis == Axis::Drafter &&
                       std::find(choice.drafter_by_load_out.begin(),
                                 choice.drafter_by_load_out.end(),
                                 s.candidate.drafter) != choice.drafter_by_load_out.end()) {
                alt.why_code = "lower_over_loads";
                alt.why_not  = "another drafter gains more over the loads the server runs (1, 2, "
                               "4, ... streams up to the asked ones)";
            } else if (axis == Axis::Drafter &&
                       (!choice.drafter_by_worth ||
                        std::find(choice.drafter_not_measured.begin(),
                                  choice.drafter_not_measured.end(),
                                  s.candidate.drafter) != choice.drafter_not_measured.end())) {
                alt.why_code = choice.by_worth ? "unmeasured" : "default";
                alt.why_not  = choice.drafter_by_worth ? "left out of the worth (its gain is not "
                                                         "measured at these streams on this card)"
                               : choice.by_worth ? "the speculation profile's choice stands (its "
                                                   "gain is not measured on this card)"
                                                 : "the speculation profile's choice stands (no "
                                                   "decision constants for this generation)";
            } else if (choice.by_worth && axis == Axis::Activations &&
                       !choice.activations_by_worth) {
                alt.why_code = "default";
                alt.why_not  = "the family's default stands (the exact route's factor on this "
                               "generation does not rest on two lab cards)";
            } else if (choice.by_worth && axis == Axis::Kv &&
                       std::find(choice.kv_not_decided.begin(), choice.kv_not_decided.end(),
                                 s.candidate.kv) != choice.kv_not_decided.end()) {
                alt.why_code = "default";
                alt.why_not  = "the family's default stands (this codec's read cost on this "
                               "generation does not rest on two lab cards at this model's "
                               "geometry)";
            } else if (axis == Axis::Chunk ? !choice.chunk_by_speed : !choice.by_worth) {
                alt.why_code = "default";
                alt.why_not  = axis == Axis::Chunk
                                   ? "the default chunk stands (no measured chunk shares decide here)"
                                   : "the family's default stands (no decision constants for this generation)";
            } else if (choice.resolved_within_resolution && &s == &choice.scored[choice.anchor]) {
                // The best worth, passed over by the resolution rule for the more accurate one
                // (the code stays within_resolution where the dominance guard moved the pick
                // beyond its own comparison's width: the text says so).
                alt.why_code = "within_resolution";
                alt.why_not  = "worth " + fixed(s.worth - chosen.worth, 3) + " above the chosen, " +
                              anchor_text(s) + " (KLD " + fixed(chosen.accuracy.kld, 4) +
                              " against " + fixed(s.accuracy.kld, 4) + ")";
            } else if (s.worth > chosen.worth + kWorthTie) {
                // Not the anchor, yet above the moved pick. Inside the band of its comparison with
                // the anchor (no slower than it by more than that width, #618) the chosen is the
                // most accurate; outside it, the rule does not weigh this one at all
                // (resolve_within_resolution).
                const Scored& a      = choice.scored[choice.anchor];
                const Resolution& ab = band_of(a, s);
                const bool inside    = s.decision_seconds > 0 && a.decision_seconds > 0 &&
                                    std::log(s.decision_seconds / a.decision_seconds) <=
                                        resolution_width(ab) + kWorthTie;
                alt.why_code = inside ? "within_resolution" : "outside_resolution";
                alt.why_not  = "worth " + fixed(s.worth - chosen.worth, 3) + " above the chosen, " +
                              (inside ? std::string("which is the more accurate inside the speed "
                                                    "estimate's resolution of the best worth")
                                      : "but slower than the best worth by more than the speed "
                                        "estimate's resolution (" +
                                            width_text(ab) +
                                            "): the rule picks the most accurate inside that band");
            } else if (std::abs(s.worth - chosen.worth) <= kWorthTie &&
                       held_context(s) != held_context(chosen)) {
                alt.why_code = "tie_context";
                alt.why_not  = "the same worth: the chosen keeps more context per stream";
            } else if (std::abs(s.worth - chosen.worth) <= kWorthTie) {
                alt.why_code = "tie_order";
                alt.why_not  = axis == Axis::Activations
                                   ? "the same in every respect (fast and int8 take one route on these weights): the listing's order"
                                   : axis == Axis::Drafter
                                         ? "the same in every respect for this request: the drafters' label order"
                                         : "the same in every respect for this request: the listing's order";
            } else if (s.decision_seconds > 0 && chosen.decision_seconds > 0 &&
                       chosen.worth - s.worth <=
                           std::min(
                               resolution_width(band_of(s, chosen)),
                               std::abs(std::log(s.decision_seconds / chosen.decision_seconds))) +
                               kWorthTie &&
                       chosen.worth - s.worth > kWorthTie) {
                // It loses by less than the estimate's uncertainty about the two's speeds: the
                // width of their own comparison's band (by the wider of the two bases, #618: a
                // one-card or assumed band at its Own floor), and no more than their speeds differ
                // (configurations that run nearly the same kernels err alike). Indistinguishable
                // within the estimate; a gap of accuracy beyond their speeds' difference stays a
                // loss.
                // The tie's slack absorbs the rounding between the worth's and this log's paths:
                // at equal accuracy the gap is the speed difference exactly.
                alt.why_code = "within_resolution";
                alt.why_not  = "worth " + fixed(s.worth - chosen.worth, 3) +
                              " against the chosen, inside the speed estimate's resolution (" +
                              width_text(band_of(s, chosen)) + "): the point estimate decides";
            } else {
                alt.why_code = "lower_worth";
                alt.why_not  = "worth " + fixed(s.worth - chosen.worth, 3) + " against the chosen";
            }
            out.push_back(std::move(alt));
        }
    }
    // The best worth the resolution rule passed over is always listed, also where it differs from
    // the chosen on more than one main axis (same_but then never admits it): under the first
    // main axis it differs on.
    if (choice.resolved_within_resolution) {
        const Scored& anchor = choice.scored[choice.anchor];
        const bool listed    = std::any_of(out.begin(), out.end(),
                                           [&](const Alternative& a) { return a.scored == &anchor; });
        if (!listed && &anchor != &chosen) {
            const Candidate& x = anchor.candidate;
            const Axis axis    = x.kv != c.kv                     ? Axis::Kv
                                 : x.activations != c.activations ? Axis::Activations
                                 : x.drafter != c.drafter         ? Axis::Drafter
                                 : x.chunk != c.chunk             ? Axis::Chunk
                                 : x.state != c.state             ? Axis::State
                                                                  : Axis::Ring;
            Alternative alt;
            alt.axis   = axis;
            alt.scored = &anchor;
            // Its value names every main axis it differs on, so the row is not read as the
            // one-axis swap listed above it.
            for (const Axis other : {Axis::Kv, Axis::Activations, Axis::Drafter, Axis::Chunk}) {
                if (value_of(anchor, other) == value_of(chosen, other)) { continue; }
                alt.value += (alt.value.empty() ? "" : " + ") + value_of(anchor, other);
            }
            if (alt.value.empty()) { alt.value = value_of(anchor, axis); }
            alt.why_code = "within_resolution";
            alt.why_not = "worth " + fixed(anchor.worth - chosen.worth, 3) + " above the chosen, " +
                          anchor_text(anchor) + " (KLD " + fixed(chosen.accuracy.kld, 4) +
                          " against " + fixed(anchor.accuracy.kld, 4) +
                          "); the best worth, which differs on more than this axis";
            out.push_back(std::move(alt));
        }
    }
    return out;
}

std::vector<RowBound> order_bounds(std::vector<RowBound> bounds) {
    std::stable_sort(bounds.begin(), bounds.end(),
                     [](const RowBound& a, const RowBound& b) { return a.worth > b.worth; });
    return bounds;
}

bool bound_in_reach(double bound, double top, double band) noexcept {
    return !(bound < top - band);
}

RowRank rank_rows(const std::vector<ServedRow>& rows, double band, const RanksAbove& ranks_above) {
    RowRank out;
    out.top = -INFINITY;
    for (const ServedRow& r : rows) { out.top = std::max(out.top, r.anchor_worth); }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const ServedRow& s = rows[i];
        if (s.worth < out.top - band) { continue; }
        if (!out.best) {
            out.best   = i;
            out.reason = RankReason::Only;
            continue;
        }
        const ServedRow& b = rows[*out.best];
        std::optional<RankReason> why;
        if (s.kld < b.kld - kWorthTie) {
            why = RankReason::LowerKld;
        } else if (std::abs(s.kld - b.kld) <= kWorthTie) {
            if (s.worth > b.worth + kWorthTie) {
                why = RankReason::HigherWorth;
            } else if (std::abs(s.worth - b.worth) <= kWorthTie && ranks_above(s.index, b.index)) {
                why = RankReason::RuleOrder;
            }
        }
        if (why) {
            out.best   = i;
            out.reason = *why;
        }
    }
    return out;
}

std::string_view quant_axis_why_name(QuantAxisWhy w) noexcept {
    switch (w) {
    case QuantAxisWhy::NotWeighed:
        return "not_weighed";
    case QuantAxisWhy::Unsupported:
        return "unsupported";
    case QuantAxisWhy::OffTier:
        return "off_tier";
    case QuantAxisWhy::Estimate:
        return "estimate";
    case QuantAxisWhy::Unmeasured:
        return "unmeasured";
    case QuantAxisWhy::NoChoice:
        return "no_choice";
    case QuantAxisWhy::OutOfReach:
        return "out_of_reach";
    case QuantAxisWhy::ShortContext:
        return "short_context";
    case QuantAxisWhy::OutOfBand:
        return "out_of_band";
    case QuantAxisWhy::Ranked:
        return "ranked";
    case QuantAxisWhy::Chosen:
        return "chosen";
    }
    return "not_weighed";
}

QuantAxisPick choose_quants(const ModelFacts& quality_model, const CardFacts& card,
                            const QuantAxis& axis) {
    const std::vector<QuantAxisRow>& rows = axis.rows;
    QuantAxisPick out;
    out.why.assign(rows.size(), QuantAxisWhy::NotWeighed);
    // Only a measurement of a row's own files, or a transfer of the family curve (#618 step 9: the
    // curve within the answer noise of every measured size), decides on its accuracy (#368,
    // quant_authority): the trade weighs the rows that have one, against the rule's pick only
    // where it has one too; an estimate is shown, never decisive.
    const auto authorized = [&](const QuantAxisRow& row) {
        const QualityAuthority a = quant_authority(quality_model, row.quant);
        return a == QualityAuthority::Direct || a == QualityAuthority::Transfer;
    };
    // Only where every supported row's bits place it on the quantization curve (an unknown one has
    // no accuracy term and would look exact).
    const bool bits_known = std::all_of(rows.begin(), rows.end(), [](const QuantAxisRow& row) {
        return !row.supported || row.rule_bits > 0;
    });
    out.weighs            = axis.rule_pick < rows.size() && bits_known &&
                 weighs_quantizations(quality_model, card) && axis.rule_pick_own_tier;
    if (!out.weighs) { return out; }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].supported && !authorized(rows[i])) { out.estimates.push_back(i); }
    }
    out.withheld = !authorized(rows[axis.rule_pick]);
    if (out.withheld) { return out; }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        out.why[i] = !rows[i].supported ? QuantAxisWhy::Unsupported : QuantAxisWhy::OffTier;
    }
    // Two rows' worths within the generation's measured decode error are a tie: the lower KLD wins
    // (DECISIONS 60), then the rule's order.
    const double band = std::max(kWorthTie, worth_band(card));
    // A row whose weights take routes this generation did not measure on two cards
    // (class_measured: Other's codebook IQ*, Q4_0/1, FP4 anywhere; IQ4 off Ada) has a transferred
    // speed: it wins no decision while a measured row is in the tier.
    const auto measured = [&](const QuantAxisRow& row) {
        return class_measured(card, row.quant.weights);
    };
    const bool any_measured = std::any_of(rows.begin(), rows.end(), [&](const QuantAxisRow& row) {
        return row.on_tier && measured(row) && authorized(row);
    });
    std::vector<RowBound> bounds;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const QuantAxisRow& row = rows[i];
        if (!row.on_tier || !row.choose_at) { continue; }
        if (!authorized(row)) {
            out.why[i] = QuantAxisWhy::Estimate;
            continue;
        }
        if (any_measured && !measured(row)) {
            out.why[i] = QuantAxisWhy::Unmeasured;
            continue;
        }
        const auto bound = row.choose_at(false);
        if (bound && bound->chosen) {
            bounds.push_back({i, bound->anchor_worth});
            out.why[i] = QuantAxisWhy::OutOfReach; // until it is served
        } else {
            out.why[i] = QuantAxisWhy::NoChoice;
        }
    }
    bounds = order_bounds(std::move(bounds));
    std::vector<Scored> served_scored;
    std::vector<ServedRow> served;
    double top = -INFINITY; // the best worth served
    for (const auto& [i, bound] : bounds) {
        if (!bound_in_reach(bound, top, band)) { break; }
        const auto at = rows[i].choose_at(true);
        if (!at || !at->chosen) {
            out.why[i] = QuantAxisWhy::NoChoice;
            continue;
        }
        if (at->context < axis.target_context) {
            out.why[i] = QuantAxisWhy::ShortContext;
            continue;
        }
        const Scored& sc = at->scored[*at->chosen];
        served_scored.push_back(sc);
        served.push_back({i, at->context, sc.worth, sc.accuracy.kld, at->anchor_worth});
        top = std::max(top, at->anchor_worth);
    }
    // Within the band of the best worth served (the rows' anchors, #301): a row is eligible by the
    // worth of the configuration it would serve, so a row whose choice already moved inside its
    // own resolution cannot trail the top by more than one band in all.
    const RowRank ranking = rank_rows(served, band, axis.ranks_above);
    for (const ServedRow& r : served) {
        out.why[r.index] =
            r.worth < ranking.top - band ? QuantAxisWhy::OutOfBand : QuantAxisWhy::Ranked;
    }
    if (ranking.best) {
        out.row           = served[*ranking.best].index;
        out.context       = served[*ranking.best].context;
        out.scored        = served_scored[*ranking.best];
        out.why[*out.row] = QuantAxisWhy::Chosen;
    }
    return out;
}

} // namespace ninferno::product::choice
