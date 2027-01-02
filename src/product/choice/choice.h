#pragma once

// The configuration choice: one rule for every place that picks how a model is served when the
// user leaves it to the engine (ninferno-serve without the flags, --plan --no-load, ninferno-ui's
// /api/plan). From facts only (the model's shape, the card's generation, the user's task), no
// measurement on the user's machine:
//
//   memory     the own context each stream holds at a configuration (the plan without the
//              weights: runtime/engine/plan_dry_run.h, through OwnContextFn);
//   speed      the seconds of a typical request at it (decode and prefill, choice_constants.h);
//   accuracy   its KLD against the exact reference (choice_constants.h's measured terms).
//
// A drafter is one more axis: plain decode or one of the drafters the
// model carries and the serving Engine runs, each at the configuration chosen for it (the lab's
// measured pair, its group's, a published profile), its memory in the plan and its gain in the
// decode speed; it changes no output (greedy verification), so no accuracy term.
//
// The choice is made at one quantization (a listing row's weights): its candidates are the KV
// codecs x activation modes x drafters x prefill chunks (an MoE's) the model, the card and the
// user's pins allow; the ring and the recurrent state follow the KV codec and the activations
// (coupled_storages), and their other values are scored beside the chosen one to explain them. A
// candidate fits when each stream holds the asked context of its own. Where the generation's
// constants and the accuracy terms rest on two lab cards (Gates), the largest worth
// -ln(T) - lambda KLD wins, T priced on the generation's reference card (choice_constants.h: what a
// decision may read); else the family's defaults stand. An MoE's chunk is the fastest on the
// reference card where its shares rest on two lab cards (it has no accuracy term). Every candidate
// keeps the estimates on the board itself for a caller to show (explain). Which quantization a
// listing serves is the quant rule's, weighed by the worth of each row's own choice where the
// quantization curve decides (product/plan/plan_quants.cpp, weighs_quantizations).
//
// Pure: no CUDA, no files, no clock.

#include "product/choice/choice_constants.h"

#include "core/format_facts.h"
#include "ninferno/types.h"
#include "spec/server_loads.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno {
struct DeviceClass; // core/device_class.h
} // namespace ninferno

namespace ninferno::product::choice {

// ---- Facts.

struct CardFacts {
    int major = 0, minor = 0;   // compute capability
    int sms = 0;                // multiprocessors
    double clock_hz = 0;        // reference SM clock (the PCI-ID table's)
    double dram_bytes_per_s = 0;
    double l2_bytes = 0;        // the L2 cache (0: unknown)
    bool fp4 = false;           // FP4 tensor cores (NVFP4 weights run W4A4)
};

// The card facts of a device class whose `facts` (machine_facts: the reference clock, which on a
// laptop is the bottom of its published boost range, the memory rate, the L2) and `features` are
// filled, as the device query and product::gpu_key_of's synthetic class fill them. gpu_key_of
// takes its rates from here and product::choice_card_of reads them back, so this is what the plan
// prices; a host test of a gpu_facts.json board builds the class and calls it.
[[nodiscard]] CardFacts card_facts_of(const DeviceClass& device);

// One way to decode beside plain decode: a drafter the model carries at the configuration chosen
// for it, and its gain.
struct DrafterOption {
    std::string label;     // the configuration, as --spec-config takes it ("mtp:4", "dflash:7")
    std::string drafter;   // the drafter's name in the artifact or manifest
    // Decode of one stream against plain decode's (the tune's choice). It carries no SpeedBasis:
    // a request's basis (request_seconds) types the plain-decode estimate the gain multiplies, not
    // the gain, whose evidence is `basis` and `measured` below (a known gap, #618).
    double speedup = 1;
    // From this many streams a round of every stream decodes plainly (the load table's first
    // bound at depth 0); 0: any number speculates.
    std::uint32_t plain_from_streams = 0;
    std::string basis;     // where the gain comes from (measured, preliminary, the registry's)
    // Whether a measurement gives the gain (a profile of this card or a similar one, a lab pair);
    // false for a choice published without its speeds (the "*" profile): its gain is unknown, so
    // the drafter axis is not weighed and the profile's choice stands (never plain decode for a
    // gain of 1 nobody measured).
    bool measured = true;

    // Where the load table bounds the configuration's depth (#303): from `streams` streams on, the
    // gain of one request at the bounded depth, measured or priced from a deeper one's
    // (spec::priced_gain; 1 where neither is known: a gain no measurement gives is not counted).
    // One request's gain: the verify of the streams' rows
    // together costs more than one request's, which `joint` prices where it can. Ascending by
    // streams; empty: `speedup` wherever it speculates.
    struct LoadGain {
        std::uint32_t streams = 0;
        double speedup        = 1;
        std::uint32_t depth   = 0;    // the depth drafted from `streams` on
        bool bounded          = false; // below the configuration's
        bool measured         = true;
    };
    std::vector<LoadGain> load;

    // The joint verify's price at `streams` streams (#303): R_1(k) / R_C(k) at the depth in force
    // there (spec::load_gain), by which the one-request gain at that depth is scaled. Ascending
    // by streams; a count of streams not listed is not priced (see speedup_at).
    struct JointScale {
        std::uint32_t streams = 0;
        double scale          = 1;
    };

    std::vector<JointScale> joint;

    // The load table's gain at `streams` streams, before the joint price: plain decode's 1 from
    // plain_from_streams on, else the table's at its last bound below, else `speedup`.
    [[nodiscard]] double base_gain_at(std::uint32_t streams) const noexcept {
        if (plain_from_streams != 0 && streams >= plain_from_streams) { return 1; }
        double gain = speedup;
        for (const LoadGain& g : load) {
            if (g.streams > streams) { break; }
            gain = g.speedup;
        }
        return gain;
    }

    // The count whose joint price supplies the gain at `streams` streams, with that entry's scale;
    // `streams` 0: no price does, the gain is base_gain_at (a ceiling). The hold rule, once: the
    // gain at a count is base_gain_at scaled by the joint verify's price at that count, and never
    // more than the least gain priced at a smaller count (the gain does not climb back as the load
    // grows, priced there or not). Nothing is priced where the drafter is not counted: at a count
    // whose own bound is unmeasured (`measured_at` is false there, the estimate counts x1, so no
    // smaller count's price is held to it), and from an entry whose bound is unmeasured (it holds
    // a placeholder gain). A scale above 1 supplies nothing, at its own count or held to a larger
    // one: a joint verify never costs less than one request's, so such a scale is not a price.
    struct PriceSource {
        std::uint32_t streams = 0;
        double scale          = 1;
        double gain           = 0; // the gain counted at the asked streams
    };

    [[nodiscard]] PriceSource price_source_at(std::uint32_t streams) const noexcept {
        PriceSource out;
        out.gain = base_gain_at(streams);
        if (plain_from_streams != 0 && streams >= plain_from_streams) {
            out.gain = 1;
            return out;
        }
        // A gain nobody measured is not priced: the drafter's, or the bound's in force here.
        if (!measured || !bound_measured_at(streams)) { return out; }
        for (const JointScale& j : joint) {
            if (j.streams > streams) { break; }
            if (!bound_measured_at(j.streams) || j.scale > 1) { continue; }
            const double priced = base_gain_at(j.streams) * j.scale;
            if (priced < out.gain) { out = {j.streams, j.scale, priced}; }
        }
        return out;
    }

    // The gain at `streams` streams (price_source_at): below 1 where the round at that load no
    // longer pays, so the choice weighs plain decode. Before any count is priced it is the
    // one-request ceiling.
    [[nodiscard]] double speedup_at(std::uint32_t streams) const noexcept {
        return price_source_at(streams).gain;
    }

    // Whether the gain at `streams` streams rests on a joint verify's price (priced there or held
    // from a smaller count), not on a one-request ceiling.
    [[nodiscard]] bool joint_priced_at(std::uint32_t streams) const noexcept {
        return price_source_at(streams).streams != 0;
    }

    // Whether the gain at the load table's bound in force at `streams` streams is known at its
    // depth (true before any bound and from plain_from_streams on).
    [[nodiscard]] bool bound_measured_at(std::uint32_t streams) const noexcept {
        if (plain_from_streams != 0 && streams >= plain_from_streams) { return true; }
        bool known = true;
        for (const LoadGain& g : load) {
            if (g.streams > streams) { break; }
            known = g.measured;
        }
        return known;
    }

    // Whether a measurement gives the gain at `streams` streams: `measured`, and the load table's
    // bound in force there known at its depth. Plain decode's from plain_from_streams on is no gain
    // to measure.
    [[nodiscard]] bool measured_at(std::uint32_t streams) const noexcept {
        return measured && bound_measured_at(streams);
    }
};

// A trunk linear by shape (runtime::PlanLinear): N outputs x K inputs, run per_token times a token
// (a routed expert's bank: picks x layers, its grid counting jobs, not tokens).
struct LinearShape {
    double n = 0, k = 0, per_token = 0;
    bool expert = false;
    bool gated  = false; // a gated FFN's gate and up: two matrices of n / 2 rows, one input
    // Its weights' storage format where the file names one (ggml_q4_k, ...; runtime::PlanLinear);
    // "": the quantization's label stands for it.
    std::string format;
};

// The kernel a trunk linear's prefill call runs on, as the generic selector answers it (#613 PR-9,
// ModelFacts::prefill_routes): ggml's matrix kernel; the W4A8 tiles, classic or producer-warp (a
// Q8_0 linear's int8 tile among them); another kernel of 8- or 4-bit activations (I8, R8, the
// vector kernel, W4A4); one of 16-bit activations (the register, tiled and staged MMA, the scalar
// route; Volta's CUTLASS runs a tiled call); the wide tile. Unknown: not asked, or not answered.
enum class PrefillKernel : std::uint8_t { Unknown, Mmq, W4a8, OtherA8, A16, Wide };

// The kernels of a routed layer's two grouped stages at a decode width, and the share of the
// routed bytes the layers that take them hold (ModelFacts::moe_routes).
struct MoeStepRoute {
    ExpertKernel gate_up = ExpertKernel::Unknown;
    ExpertKernel down    = ExpertKernel::Unknown;
    double share         = 1;
};

struct ModelFacts {
    std::string family;               // model_type (qwen3_5_text, gemma4_text, ...)
    double params = 0;                // every weight
    double active_params = 0;         // the layers a token runs and the output head
    int experts = 0, experts_per_token = 0;
    double routed_expert_params = 0;  // all routed experts' weights (0: dense)
    double input_table_params = 0;    // an untied input embedding table (a step reads one row; 0 when tied)
    // Its bytes as stored (a GGUF's token_embd may be another format than the average: Qwen3.5-9B
    // Q4_K_M stores it Q4_K, 4.5 bits against 5.3 on average); 0: unknown, input_table_params at
    // the average bits stands in.
    double input_table_bytes = 0;
    std::uint32_t layers = 0;         // the trunk's layers (a decode step launches kernels per layer)
    // A looped schedule (PlanTargetShape::revisit_share; Inkling 2): the layer visits a token makes
    // beyond one a layer, over the layers. A step launches its layers' kernels, reads their weights
    // and computes over them 1 + revisit_share times; `linears` already count a token's runs.
    double revisit_share = 0;
    double prompt_params = 0; // PlanTargetShape::prompt_params (0: active_params)
    // The output head's weights (vocabulary x hidden): what a step reads once whatever the
    // schedule.
    double head_params = 0;
    // The rows of an output head stored as BF16, of which a narrow step leaves out those that
    // cannot win (ops::head_call); 0: of another format, or unknown.
    double bf16_head_rows = 0;
    // A family without a launch census of its own that runs on another family's decode graph
    // (PlanTargetShape::decode_graph: Qwen4 on the Qwen 3.5 executor): that graph's census
    // (kDecodeLaunches) and the kernels its own ops add a step, counted from its geometry.
    std::string decode_graph;
    double added_weight_kernels = 0, added_small_kernels = 0;
    double hidden = 0;                // the hidden width (the K of a dense model's linears; 0: unknown)
    // The whole-model calls a prefill runs after the prompt's chunks (the generation prompt's
    // execution boundaries: PlanTargetShape::prompt_tail_calls), each a decode step's reads.
    std::uint32_t prompt_tail_calls = 0;
    // Per-token and per-lane bytes of the state a step reads, by storage
    // (runtime::plan_kv_bytes_per_token, plan_ring_bytes_per_token, plan_state_bytes).
    std::function<std::uint64_t(KvCacheStorage)> kv_bytes_per_token;
    std::function<std::uint64_t(KvCacheStorage)> ring_bytes_per_token; // unset: no sliding layers
    // A sparse attention over the full layers (Qwen4, NemoChonk): the keys a row reads at most, and
    // the index it scans over every earlier token to select them, in bytes a token over the layers
    // (0: a row reads every key).
    std::uint32_t selected_keys  = 0;
    double index_bytes_per_token = 0;
    std::function<std::uint64_t(RecurrentStateStorage)> state_bytes;    // unset: no recurrent layers
    std::uint32_t window = 0;         // the sliding window (0: none)
    // A token's attention: heads x (key + value) summed over the full layers (over every earlier
    // token) and the sliding ones (over at most the window); 2 flops each per position.
    double full_attention_width = 0, sliding_attention_width = 0;
    // The full-attention layers and their head width (a key's; 0: unknown): the prompt kernel's grid.
    std::uint32_t full_layers = 0;
    double full_head_dim      = 0;
    double full_kv_heads      = 0; // a full layer's KV heads (0: unknown)
    // The sliding layers likewise (Gemma 4's own attention kernel deals both).
    std::uint32_t sliding_layers = 0;
    double sliding_head_dim      = 0;
    double sliding_kv_heads      = 0;
    // The layers that attend (a KV-shared layer reads an earlier layer's keys: the widths sum over
    // these; 0: the layers above).
    std::uint32_t full_attending_layers = 0, sliding_attending_layers = 0;
    bool recurrent = false;           // Gated DeltaNet layers (a --state-dtype to choose)
    bool fp8_ring  = false;           // its sliding rings take FP8 (Gemma 4, dense decoders)
    std::vector<LinearShape> linears; // the trunk's linears (empty: unknown)
    // The recurrent layers' state of one sequence, elements over every layer (0: none); a prefill's
    // chunked scan runs over it once a token.
    double recurrent_state_elements = 0;
    // The drafters it carries, beside plain decode (Candidate::drafter 0); and the one the server
    // takes where the worth does not decide (its resolved profile's: an index into the candidates'
    // drafters, 0 for plain).
    std::vector<DrafterOption> drafters;
    std::size_t default_drafter = 0;
    // Each drafter's price over the loads the server runs, beside `drafters` (product DrafterAxis,
    // DECISIONS 117, 334); empty where they are not all priced. Where it is given,
    // the worth decides plain decode against drafting (it prices their memory), and among the
    // drafters that beat plain decode this price decides: the worth prices a drafter at the task's
    // streams alone, while the server runs every load up to them. The default drafter is the one
    // it ranks first.
    std::vector<double> drafter_load_price;
    // The same at the load asked for alone, beside it: a drafter that loses more than
    // spec::kAskedLoadLoss there to another one is out whatever it wins below (DECISIONS 390).
    // Empty: not given, none is out for it.
    std::vector<double> drafter_asked_price;
    // Board estimates only: the synthetic generation reference uses the measured pair, without
    // either board callback or moe_route_unqueried (#930).
    // The kernels the MoE op runs a decode step's routed banks on at `rows` rows (#616 step 7): its
    // own route query on the card's class (product/plan with_moe_routes: ops/moe moe_route_query),
    // by the routed bytes of the layers each kernel pair takes. Unset, or empty: not asked, and the
    // step takes the pair its kMoeRoutedEta rows were measured on.
    std::function<std::vector<MoeStepRoute>(std::uint32_t rows, ActivationMode activations)>
        moe_routes;
    // No route query could be asked: the program registers none (ninferno-ui, #766), or the facts
    // list no routed layers to ask about (a hub row priced from another quantization's header,
    // #799); with_moe_routes sets it. The step still takes the measured pair's share, but its
    // estimate is Transferred past one row ("MoE route not queried"): which pair the op runs was
    // never asked.
    bool moe_route_unqueried = false;
    // The kernel a trunk linear's prefill call of `tokens` tokens runs on under `activations`
    // (#613 PR-9): the generic selector's own answer (ops/generic route_query, prefill = true) on
    // the card's class (product/plan with_prefill_routes), so the estimate prices the route the
    // selector runs, never one it would not. `linear` is one of `linears` (never an expert's bank:
    // the banks' route is QuantOption::expert_banks), its format the file's, or the quantization's
    // where the file names none and the label names one (label_formats). Asked only on the int8
    // route of a quantization that is not NVFP4. Unset: not asked, and the prefill prices the
    // kernels its tile laws assume. The synthetic generation reference always uses those laws:
    // this board-bound query does not enter its decision price (#930).
    std::function<PrefillKernel(const LinearShape& linear, std::uint32_t tokens,
                                ActivationMode activations)>
        prefill_routes;
    [[nodiscard]] bool moe() const noexcept { return experts > 1 && routed_expert_params > 0; }
};

// One quantization of the model (a listing row).
// The GEMM an MoE's routed banks prefill on (runtime::ExpertPrefill, product/plan expert_prefill_of).
enum class ExpertBanks : std::uint8_t { Unknown, Int8, A16, Mxfp4 };

struct QuantOption {
    std::string label;          // as --quant takes it
    // Its files (spec::weights_identity of their SHA-256 digests; "" unknown): a label's measured
    // accuracy point is those files' alone (choice_constants.h kQuantKld).
    std::string files;
    double bits_per_weight = 0;
    double weight_bytes    = 0; // what one decode step reads (product::quant_option_of)
    // Of them, an MoE's routed expert banks as stored (0: unknown, their parameters' share stands in);
    // a step reads the share of them its rows route to.
    double routed_expert_bytes = 0;
    bool supported         = true;
    bool int8_route        = true;  // its linears take int8 activations (every GGUF format: AllowA8)
    bool nvfp4             = false; // NVFP4 weights
    // The routes its weights take (weight_class_of): Q8 prefills on the generic int8 tiles, not
    // ggml's MMQ (a GGUF's Q8_0 converts to q8_g32_fp16, which the int8 tiers take: ops/generic
    // q8_prefill_a8); an Other's decode speed is transferred and it wins no decision on worth
    // (plan_quants).
    WeightClass weights = WeightClass::KQuant;
    // An MoE's prefill apart (DECISIONS 66): its routed banks' GEMM, and the class of its linears
    // outside them (attention, the shared expert); Unknown: the MoE rows price the whole.
    ExpertBanks expert_banks = ExpertBanks::Unknown;
    // The banks' GEMM under --activations int8 (every bank at AllowA8: their formats decide);
    // none: expert_banks. `expert_banks_assumed`: the route rests on a format the file does not
    // tell (Gemma 4's GGUF MXFP4 experts), so an estimate on it is Transferred.
    std::optional<ExpertBanks> expert_banks_int8;
    bool expert_banks_assumed = false;
    WeightClass rest_weights = WeightClass::KQuant;
};

// The card's generation as the per-generation tables name it ("ada", "gb20x", ...).
[[nodiscard]] std::string_view generation_of(const CardFacts& card) noexcept;

// The weight class of a quantization's stored formats, by each one's scheduling class
// (format_facts.h): a K-quant mix may carry Q8_0 and plain tensors, an IQ4 mix K-quant ones too;
// any other format makes it Other, and plain words alone are Other.
[[nodiscard]] WeightClass weight_class_of(std::span<const QType> formats) noexcept;

// The formats a quantization's label names, for a hub row that has no tensor table: each format
// the table spells (format_facts name, ggml's without its "ggml_": Q4_K_M and UD-Q4_K_XL name Q4_K,
// IQ4_XS, MXFP4, BF16), ggml's Q8_0 and a bare Q8 (q8_g32_fp16), unsloth's Q8_K_XL / _L / _M / _S
// (Q8_0 with 16-bit tensors). Not another engine's repacked layouts (Q4_K_R4, Q8_0_R8): none
// where the label names no format.
[[nodiscard]] std::optional<std::set<QType>> label_formats(std::string_view label);

// A label's weight class: its formats' (label_formats), Other where it names none.
[[nodiscard]] WeightClass label_class(std::string_view label);

// Whether this card's generation measured the class's decode routes on two cards (kRowsEta).
[[nodiscard]] bool class_measured(const CardFacts& card, WeightClass weights) noexcept;

// The band within which two quantizations' worths are a tie on this card's decisions (the
// generation's measured decode error, kDecodePredictionError; 0 where none is measured).
[[nodiscard]] double worth_band(const CardFacts& card) noexcept;

// What a comparison's speed resolution rests on (#618): the basis of the estimates it compares (the
// widest of them, SpeedBasis) on the board's generation. None: no reference, so no estimate
// decides. Own: every compared estimate is Own and the generation states its measured decode error
// (kDecodePredictionError). Transferred: an estimate is Transferred; the measured carry of
// kTransferGeneration's rows onto the board's generation where one is stated
// (kTransferredDecodeError, by target), else (a generation with its own error whose estimate
// rests on a class or row not measured on two of its cards) the unmeasured carry. Unmeasured: the
// estimates are lent (a compute capability with no generation row of its own: Hopper and GB100
// among them), or a known generation has neither row (ga100, thor): an assumed worst case, the
// largest measured carry (all
// of them Ada onto older generations; no measured row bounds a carry onto a newer architecture or
// below Volta (Pascal)): a label, not a bound (kUnmeasuredCarryDecodeError).
enum class ResolutionBasis : std::uint8_t { None, Own, Transferred, Unmeasured };

[[nodiscard]] constexpr std::string_view resolution_basis_name(ResolutionBasis basis) noexcept {
    return basis == ResolutionBasis::None          ? "none"
           : basis == ResolutionBasis::Own         ? "own"
           : basis == ResolutionBasis::Transferred ? "transferred"
                                                   : "unmeasured";
}

struct Resolution {
    ResolutionBasis basis = ResolutionBasis::None;
    double rms            = 0; // ln(predicted / measured), root mean square
    // The band may decide at its full width: its row rests on two or more lab cards (an Own row
    // today; no transfer row does). False: a one-card or assumed number, which never widens a
    // decision: a comparison resting on it is resolved at `floor` only.
    bool decides = false;
    // The Own band of two or more lab cards it widens (the board generation's
    // kDecodePredictionError, else kTransferGeneration's): the estimates are indistinguishable at
    // least within it, so a comparison resting on a band that does not decide is still resolved
    // within it, never beyond. 0: no such row. Equal to `rms` for an Own band that decides.
    double floor = 0;
};

// The width a comparison resting on `r` is resolved at: its full width where it decides, else its
// Own floor.
[[nodiscard]] constexpr double resolution_width(const Resolution& r) noexcept {
    return r.decides ? r.rms : r.floor;
}

// What the user asks: the context each stream holds of its own (the contexts in turn: a pinned
// one, or Auto's targets runtime::quant_own_targets gives), the streams, the request shape. The
// request is a mix (DECISIONS 73): the short one (prompt + answer) and a long one whose prompt
// fills the asked context (long_prompt).
struct Task {
    std::vector<std::uint32_t> contexts = {32768};
    std::uint32_t concurrency = 1;
    std::uint32_t prompt      = kRequestPrompt;
    std::uint32_t answer      = kRequestAnswer;
    double accuracy_weight    = kAccuracyWeight;
    // The first of `contexts` any candidate holds is settled on, plain decode's alone too. A start
    // goes on to a shorter one a drafter holds (choose()); the quantization rule compares its rows
    // by the longest step each reaches.
    bool first_step = false;
    // The streams share a pool the user pinned: no shorter context makes room beside it, and a
    // start without a choice is refused, so where nothing holds its context plain decode is taken
    // on its survival rung like a drafter is.
    bool pool_pinned = false;

    // The context the worth is priced at: the largest asked (choose() scores every candidate at
    // it, and again at a step it settles on below it).
    [[nodiscard]] std::uint32_t asked_context() const noexcept {
        std::uint32_t asked = 0;
        for (const std::uint32_t c : contexts) { asked = std::max(asked, c); }
        return asked;
    }

    // The long request's prompt: the asked context less the answer, up to kLongPrompt; 0 where it
    // would not be longer than the short request's (the worth then prices the short one alone).
    [[nodiscard]] std::uint32_t long_prompt() const noexcept {
        const std::uint32_t asked = asked_context();
        const std::uint32_t room  = asked > answer ? asked - answer : 0;
        const std::uint32_t lp    = std::min(room, kLongPrompt);
        return lp > prompt ? lp : 0;
    }
};

// What the user pinned with flags; the choice keeps it.
struct Pins {
    std::optional<KvCacheStorage> kv;
    std::optional<KvCacheStorage> ring;
    std::optional<RecurrentStateStorage> state;
    std::optional<ActivationMode> activations;
    std::optional<std::uint32_t> chunk; // --prefill-chunk
    std::optional<std::size_t> drafter; // --spec given (0: none); a Candidate::drafter
};

// The storages that follow the KV codec and the activations (the owner's rule, 23.10): the sliding
// rings in the KV cache's kind (FP8 under any narrower KV codec where the family's rings take FP8,
// else BF16), the recurrent state one step finer than the KV cache (FP32 under BF16 KV, FP16 under
// a narrower one; FP32 under exact, which refuses a rounded state). Pinned values stay.
struct Coupled {
    KvCacheStorage ring;
    RecurrentStateStorage state;
};
[[nodiscard]] Coupled coupled_storages(const ModelFacts& model, KvCacheStorage kv,
                                       ActivationMode activations, const Pins& pins) noexcept;

struct Candidate {
    KvCacheStorage kv = KvCacheStorage::BFloat16;
    KvCacheStorage ring = KvCacheStorage::BFloat16;
    RecurrentStateStorage state = RecurrentStateStorage::FP32;
    ActivationMode activations = ActivationMode::Fast;
    std::uint32_t chunk = kDefaultChunk; // the widest prefill chunk (the ladder may narrow it)
    std::size_t drafter = 0; // 0: plain decode; i: ModelFacts::drafters[i - 1]

    friend bool operator==(const Candidate&, const Candidate&) = default;
};

// ---- The three estimates.

// The route a candidate's linears take on this card.
[[nodiscard]] Route route_of(const QuantOption& quant, ActivationMode activations,
                             const CardFacts& card) noexcept;

// What a speed estimate rests on (#300). Own: the card's generation's rows, each on two lab cards;
// Transferred: a constant from another generation (kTransferGeneration) or one lab card of this
// one; LentGeneration: the card's compute capability has no row of its own (core/generation.h
// generation_known) and the nearest generation's rates, efficiencies and constants stand in.
// In order of width: a comparison of several estimates rests on the widest of their bases.
enum class SpeedBasis { Own, Transferred, LentGeneration };
[[nodiscard]] constexpr std::string_view speed_basis_name(SpeedBasis basis) noexcept {
    return basis == SpeedBasis::Own ? "own" : basis == SpeedBasis::Transferred ? "transferred" : "lent_generation";
}

[[nodiscard]] constexpr SpeedBasis widest(SpeedBasis a, SpeedBasis b) noexcept {
    return a < b ? b : a;
}

// The resolution of a comparison on `board` between estimates whose widest basis is `estimates`
// (ResolutionBasis). Never narrower than the Own band the estimates rest on or are carried from
// (the board's generation's kDecodePredictionError, else kTransferGeneration's): a one-card or
// assumed row only widens the number, never the decision (Resolution::decides false: the
// comparison is resolved at that Own floor). The one function choose() types the resolution rule's
// comparisons and Choice::resolution with; the plan JSON and the replay report what it set.
[[nodiscard]] Resolution resolution_of(const CardFacts& board, SpeedBasis estimates) noexcept;

// The resolution of a comparison by the widest basis of its two estimates, indexed by SpeedBasis.
using Resolutions = std::array<Resolution, 3>;

[[nodiscard]] constexpr const Resolution& resolution_for(const Resolutions& bands,
                                                         SpeedBasis basis) noexcept {
    return bands[static_cast<std::size_t>(basis)];
}

struct Speed {
    double decode_per_stream = 0; // tokens a second each stream decodes at the context given
    double prefill           = 0; // prompt tokens a second
    bool transferred         = false; // basis != Own
    SpeedBasis basis         = SpeedBasis::Own;
    // A reason the decode estimate is Transferred, where a rule names one: "MoE route not queried"
    // (no route query, ModelFacts::moe_route_unqueried), "MoE route not answered" (the query gave
    // no kernels for a layer kind), "MoE banks assumed" (QuantOption::expert_banks_assumed: the
    // routed banks' kept format, so their bytes and pair, is not the file's to tell; #784). Other
    // rules may widen the basis too and are not named; empty
    // where the basis is Own or lent_generation (the lent row is the reason there).
    std::string_view why;
};

// The prefill rates of one model and quantization on one card, as they are worked out: a choice
// asks for the same few dozen of them for every candidate, up to 10,000 times (choice.cpp).
class PrefillRates;

// Decode at `context` tokens in the window with `concurrency` rows, and prefill of a `prompt`
// (0: long enough to fill every chunk), on `card`. `rates`: of this model, quantization and card.
[[nodiscard]] Speed speed_of(const ModelFacts& model, const CardFacts& card,
                             const QuantOption& quant, const Candidate& candidate,
                             std::uint32_t concurrency, double context, std::uint32_t prompt = 0,
                             PrefillRates* rates = nullptr);

// One request of `prompt` tokens in and `answer` out on one stream of `concurrency`: the prompt at
// the prefill rate, the answer at the decode rate at the middle of its window.
// `basis`, where given, is widened to the basis of every rate the request reads (its decode,
// prefill, attention and tail calls).
[[nodiscard]] double single_request_seconds(const ModelFacts& model, const CardFacts& card,
                                            const QuantOption& quant, const Candidate& candidate,
                                            const Task& task, std::uint32_t prompt,
                                            SpeedBasis* basis   = nullptr,
                                            PrefillRates* rates = nullptr);

using spec::load_weight;
using spec::server_loads;

// The task's request mix (DECISIONS 73): the geometric mean of the short request (task.prompt) and
// the long one (task.long_prompt()) weighted by kMixShortRequests and kMixLongRequests, so that
// ln of it is the weighted mean of the two requests' ln(T), the time the worth prices. The short
// request alone where the task has no long one. `basis`, where given: the widest basis of both
// requests' estimates.
[[nodiscard]] double request_seconds(const ModelFacts& model, const CardFacts& card,
                                     const QuantOption& quant, const Candidate& candidate,
                                     const Task& task, SpeedBasis* basis = nullptr,
                                     PrefillRates* rates = nullptr);

// The mix in words, for a reason or a listing: "a 2048+512-token request" without a long one, else
// "the request mix: 20 of 2048+512 tokens, 6 of 24576+512".
[[nodiscard]] std::string request_mix_text(const Task& task);

// Which measured constant sets rest on two lab cards (choice_constants.h) and so may decide. The
// defaults are the constants'; a caller never sets them (a test opens or closes them to check what
// they gate).
struct Gates {
    // The accuracy terms the worth decides by (a family's KV codecs' and activations', the
    // quantization curve): nullopt, from their cards (accuracy_decides, kQuantKldCards).
    std::optional<bool> accuracy;
    bool moe_chunk = kMoeChunkTwoCards; // the MoE chunk shares
    // The resolution typed per comparison by the bases of its two estimates (#618, resolution_of),
    // and a band that does not decide (Resolution::decides) moves no pick. False: the reference
    // card's generation's one number (worth_band) for every comparison, whatever the estimates
    // rest on, the rule before #618; a test closes it to list what the typing changes.
    bool typed_resolution = true;
};

// Whether the switches' terms the worth decides by (the KV codecs' and the int8 activations') were
// measured on `family` and rest on two lab cards on `generation`; `why` says which does not.
[[nodiscard]] bool accuracy_decides(std::string_view generation, std::string_view family,
                                    std::string* why = nullptr);

// The reference card a decision prices on for a board's generation (choice_constants.h), whether
// the generation's speed factors decide (the KV factors on two lab cards; the activations also the
// exact-route factor), and whether an MoE's chunk does (its shares on two). nullopt: no reference
// card.
struct Reference {
    CardFacts card;
    // The KV factors decide (the KV codec by worth, kv_decides per codec); the exact-route factor
    // too (the activations by worth).
    bool decides = false;
    bool activations_decide = false;
    bool chunk_decides = false;
    std::string why; // "" when the factors decide, else why the family's defaults stand
    // Whose rows it is (#618 step 11, what a caller shows as "decided on"): the generation, and
    // the lab cards its reference card is the mean of (kReferenceCards). `lent`: a compute
    // capability with no generation row, priced on the board itself at the nearest generation's
    // rates (`cards` empty), which never decides.
    std::string_view generation;
    std::string_view cards;
    bool lent = false;
    // A compute capability of the generation that none of its lab cards has (#863: the GB10, 12.1,
    // under gb20x's 12.0 cards): the reference card's rows, which never decide for it.
    bool other_capability = false;
};

// A gate that keeps a decision on the family's defaults (#618 step 11), as a code a caller words,
// with the measurement that would open it. Codes: lent_generation, no_reference_card,
// reference_other_capability (#863), reference_one_card (the KV codec: its speed factors);
// family_unmeasured,
// kv_terms_one_card, int8_unmeasured, int8_one_card (their accuracy terms); accuracy_gate_closed
// (a test's Gates::accuracy, nothing to measure); quant_curve_unmeasured, quant_curve_one_card (the
// quantizations' trade, plan_quants), quant_switches_closed (the curve rests on two cards but the
// trade waits on a closed gate of the switches: what opens that opens it). The measurements
// (`opens_with`): generation_row (the compute capability's generation row, core/generation.h, then
// its reference card), capability_lab_cards (the KV read factors on two lab cards of the board's
// own compute capability), reference_factors (the KV read factors on two lab cards of the
// generation; the activations also need the exact-route factor, Reference::activations_decide),
// family_kld_terms (the KV codecs' and the int8 activations' KLD terms on the family, two lab
// cards), kv_kld_second_card, int8_kld (on the generation, two lab cards), quant_curve (the
// quantization curve on the family, two lab cards); "" for none.
struct ClosedGate {
    std::string_view axis; // "switches" (the KV codec and the activations) or "quant"
    std::string_view code;
    std::string_view opens_with;
    std::string generation; // the generation it is closed on ("" where it is the family's)
    std::string family;     // the model family ("" where it is the generation's)
    int cards = 0;          // the lab cards the constant behind it rests on now
};

// A prefill's linears over a chunk of `tokens` by their tiles (DECISIONS 66): every linear's rounds
// of tiles, an MoE's experts by jobs and its routing's gather and scatter of the tokens' rows;
// seconds, 0 where the card's generation or the weights' GEMM has no row (a dense model: Q8_0
// weights; an MoE: its banks' route and Q8_0 beside them).
// `transferred` (when given) is set where a tile row rests on one card.
// Where the selector answers a trunk linear's route (ModelFacts::prefill_routes, under
// `activations`), the linear is priced on that route: by the law of the kernel it names where the
// choice has one (MMQ's tiles, the W4A8 tiles; a Q8_0 linear's int8 tile, kTileCost), else at its
// activations' share of the generation's peak (a 16-bit kernel's at the BF16 share); `transferred`
// is set for a linear moved to a share or to a law read on one card.
[[nodiscard]] double prefill_linears_seconds(const ModelFacts& model, const CardFacts& card,
                                             const QuantOption& quant, double tokens,
                                             bool* transferred          = nullptr,
                                             ActivationMode activations = ActivationMode::Fast);
// The rest of a prefill's chunk of `tokens` beside its linears and attention (DECISIONS 66): the
// recurrent layers' chunked scan in SM-clocks, the norms, activations' quantization, convolution
// and gates in bytes over the DRAM rate; seconds, 0 where the generation has no census.
[[nodiscard]] double prefill_small_seconds(const ModelFacts& model, const CardFacts& card,
                                           double tokens) noexcept;
// A prompt's full attention by its CTAs (DECISIONS 68): the INT8-KV, BF16-KV and FP8-KV prompt
// kernels' and Gemma 4's grid per chunk of `chunk` tokens, each CTA's keys at its SM-clocks a key, dealt to the SMs in launch order;
// seconds over every full layer, 0 where the kernel or the generation has no row.
[[nodiscard]] double prefill_attention_tiled_seconds(const ModelFacts& model, const CardFacts& card,
                                                     KvCacheStorage kv, double prompt,
                                                     std::uint32_t chunk, bool* transferred = nullptr);

[[nodiscard]] std::optional<Reference> reference_of(const CardFacts& card, const Gates& gates = {});

// Every gate closed for `model` on this card, in the order choose() reads them (the first of the
// switches' is why the family's defaults stand: Choice::gate_code); empty where the worth decides
// the switches and weighs the quantizations.
[[nodiscard]] std::vector<ClosedGate> closed_gates(const ModelFacts& model, const CardFacts& card,
                                                   const Gates& gates = {});

// The measured error of the prefill estimate of `candidate`'s `prompt`-token request on this card,
// its speed resting on `basis` (kPrefillPredictionError; shown, never decides). It holds only for
// what it was measured on: a dense model on the fast (int8) route, an Own estimate, a prompt of
// from_prompt .. to_prompt tokens, a generation with a row. Else `holds` is false and `why_code`
// says why: moe_unchecked, generation_unchecked (no row: one lab card or none), not_fast_route
// (exact, BF16, FP4), transferred (the estimate is not Own), short_prompt, long_prompt.
// `stated_rms` and `stated_worst` are the generation's row (0: none) whatever it holds.
struct PrefillBand {
    bool moe                  = false;
    bool holds                = false;
    double stated_rms         = 0;
    double stated_worst       = 0;
    int cards                 = 0;
    std::uint32_t from_prompt = kPrefillErrorFromPrompt;
    std::uint32_t to_prompt   = kPrefillErrorToPrompt;
    std::uint32_t prompt      = 0;
    std::string_view why_code;
};

[[nodiscard]] PrefillBand prefill_band_of(const ModelFacts& model, const CardFacts& card,
                                          const QuantOption& quant, const Candidate& candidate,
                                          SpeedBasis basis, std::uint32_t prompt) noexcept;

// The answer scale a KLD converts to on `family` (kAnswerScales); nullptr: not calibrated there.
// It applies only to the quantization's own term against Q8_0 on the calibrated model's measured
// files (answer_points).
[[nodiscard]] const AnswerScale* answer_scale_of(std::string_view family) noexcept;

// What a quantization's term means in answers: the scale times its KLD against Q8_0, where the
// scale exists and the term is the calibrated model's own measured point (Evidence::Measured: the
// measured file itself, Q8_0's included); nullopt otherwise, `why_code` (when given) saying why:
// family_not_calibrated, model_not_calibrated (another model of the family, its Q8_0 too: being
// the curve's zero says nothing of the model; or a point not measured on its files).
struct Accuracy;
[[nodiscard]] std::optional<double> answer_points(const Accuracy& accuracy,
                                                  const AnswerScale* scale,
                                                  std::string_view* why_code = nullptr) noexcept;

// What an MoE's chunk decision rests on: Own (the generation the shares were measured on, priced on
// its reference card: it decides), CarriedCurve (another generation whose MoE prefill rate rests on
// two lab cards: its saturated rate times the shares' slope, carried unchanged, estimates the best
// chunk (Choice::chunk_estimate) but never decides it: another generation's rows estimate, #300),
// VerifiedCurve (a carried curve a sweep on two of the generation's cards verified,
// kMoeChunkVerified: it decides, by speed), Transferred (neither: the default chunk stands, no
// estimate), None (not an MoE, or the gate is closed).
enum class ChunkBasis : std::uint8_t { None, Own, CarriedCurve, VerifiedCurve, Transferred };

[[nodiscard]] constexpr std::string_view chunk_basis_name(ChunkBasis basis) noexcept {
    switch (basis) {
    case ChunkBasis::None:
        return "none";
    case ChunkBasis::Own:
        return "own";
    case ChunkBasis::CarriedCurve:
        return "carried_curve";
    case ChunkBasis::VerifiedCurve:
        return "verified_curve";
    case ChunkBasis::Transferred:
        return "transferred";
    }
    return "none";
}

[[nodiscard]] ChunkBasis chunk_basis_of(const ModelFacts& model, const CardFacts& card,
                                        const Gates& gates = {});
// Whether `kv`'s read cost on `generation` for `model` rests on two lab cards (INT8: the reference
// codec, priced at kDramEta): its kKvSmRate row for the model's family and geometry, else its own
// kKvReadFactor row, except for a codec with a kKvSmRate row of another geometry on the generation
// (its read follows the geometry: the factor row only prices, #863). The worth takes a codec only
// where it does (principle 4); one carried from another generation, or of one card, prices the
// estimate but stays the default or a pin.
[[nodiscard]] bool kv_decides(const ModelFacts& model, std::string_view generation,
                              KvCacheStorage kv) noexcept;
// Whether the worth decides the KV codec and the activations for `model` on this card: its
// generation's KV factors decide and its family's switch terms rest on two cards
// (accuracy_decides); else the family's defaults stand. The activations need the exact-route
// factor too (Reference::activations_decide, Choice::activations_by_worth), each KV codec its own
// read cost (kv_decides).
[[nodiscard]] bool decides_switches(const ModelFacts& model, const CardFacts& card,
                                    const Gates& gates = {});
// Whether the worth also weighs a listing's quantizations (plan_quants, each row at its own
// choice): the curve was measured on its family (kQuantKldFamily); else the quant rule's largest
// stands.
[[nodiscard]] bool weighs_quantizations(const ModelFacts& model, const CardFacts& card,
                                        const Gates& gates = {});

// What a term's KLD rests on (#299). Measured: these weights' files (a quantization) or the
// family's own switch; Proxy: the same label's measurement on other files (another repository's
// quantization, or files whose identity is unknown); Interpolated: the curve between measured
// files by bits per weight; StandIn: the axis's worst measured term, or another codec's;
// Reference: 0 by definition (a quantization's Q8_0 against itself: the curve is against Q8_0, not
// against the original weights).
enum class Evidence { Measured, Proxy, Interpolated, StandIn, Reference };
[[nodiscard]] constexpr std::string_view evidence_name(Evidence evidence) noexcept {
    switch (evidence) {
    case Evidence::Measured:
        return "measured";
    case Evidence::Proxy:
        return "proxy";
    case Evidence::Interpolated:
        return "interpolated";
    case Evidence::StandIn:
        return "stand-in";
    case Evidence::Reference:
        return "reference";
    }
    return "stand-in";
}

// Whether a quantization's accuracy term may decide between quantizations (#368), apart from what
// it shows (Evidence). Direct: these files were measured at these bits (Evidence::Measured; the
// curve's own Q8_0 file too: every term is a KLD against it, so between quantizations its 0 is
// exact, though not an error of 0 against the original weights).
// Transfer: a validated rule carries another quantization's measurement to them (none is
// registered: a same label at the same bits, a family's curve or a Q8_0 reference alone is not
// one). Estimate: a value to show (Proxy, Interpolated, StandIn, Reference). Unknown: no place on
// the curve (unknown bits). plan_quants trades accuracy for speed only between Direct rows, and
// only where the rule's own pick is one; elsewhere the rule's largest stands.
enum class QualityAuthority { Direct, Transfer, Estimate, Unknown };
[[nodiscard]] constexpr std::string_view quality_authority_name(QualityAuthority a) noexcept {
    switch (a) {
    case QualityAuthority::Direct:
        return "direct";
    case QualityAuthority::Transfer:
        return "transfer";
    case QualityAuthority::Estimate:
        return "estimate";
    case QualityAuthority::Unknown:
        return "unknown";
    }
    return "unknown";
}
[[nodiscard]] QualityAuthority quant_authority(const ModelFacts& model, const QuantOption& quant);

struct Term {
    Axis axis;
    std::string value;
    double kld = 0;
    bool measured = true;    // evidence == Measured
    bool transferred = false; // measured on another family (kKldDefaultFamily, kQuantKldFamily)
    std::string source;
    Evidence evidence = Evidence::Measured;
    // The quantization's term: the model whose curve it read (QuantKldModel::name); "" otherwise.
    std::string curve_model;
};

struct Accuracy {
    double kld = 0; // the quantization's term plus the root sum square of the switches'
    std::vector<Term> terms;
};

[[nodiscard]] Accuracy accuracy_of(const ModelFacts& model, const QuantOption& quant,
                                   const Candidate& candidate, const CardFacts& card);

// ---- The choice.

struct Scored {
    Candidate candidate;
    std::uint32_t own_context = 0; // the longest context each stream holds of its own (0: none)
    // A drafter whose pool holds fewer whole contexts than streams, kept by the pool rule at
    // `pool_context` (OwnContext): its whole contexts (0: not such a drafter).
    std::uint32_t pool_contexts = 0;
    std::uint32_t pool_context  = 0;
    // The prefill chunk the plan that admitted it runs, where narrower than the candidate's
    // (OwnContext::chunk; 0: the candidate's): its speed and seconds are priced at it.
    std::uint32_t served_chunk = 0;
    // The context of the survival rung its plan serves where it holds none of its own
    // (OwnContext::survival): read by the choice only where no candidate holds the asked one.
    std::uint32_t survival_context = 0;
    std::uint32_t longest          = 0; // OwnContext::longest
    bool fits =
        false; // own_context, or a pool the rule keeps, holds the context the choice settled on
    Speed speed;                   // on the board (an estimate to show)
    Accuracy accuracy;
    // The request mix's time: request_seconds at the asked streams, a drafter's as plain decode's
    // there over the mean of what the drafter saves at each load the server runs (server_loads, by
    // load_weight in ln). On the board (an estimate to show), and on the reference card
    // (0: none).
    double seconds            = 0;
    double decision_seconds   = 0;
    double asked_seconds      = 0;               // decision_seconds at the asked streams alone
    SpeedBasis decision_basis = SpeedBasis::Own; // what decision_seconds rests on (request_seconds)
    // The width the resolution rule weighed it at against the best worth: resolution_width of the
    // band of the wider of the two bases (Choice::resolutions). 0: not held, or no reference.
    double weighed_at   = 0;
    double worth = 0;              // -ln(decision_seconds) - lambda kld (0 without a reference)
    bool variant = false;          // a coupled storage's other value beside the chosen (not eligible)
    std::string drafter = "plain";        // its drafter's configuration (DrafterOption::label)
    // The measured error of its prefill estimate (`speed`, at the task's short prompt), shown only.
    PrefillBand prefill_band;
};

// What a candidate holds (the plan without the weights): the own context per stream, 0 when none,
// and for a drafter that holds none, where the pool rule keeps it (product::pool_rule, DECISIONS
// 73: its pool of fewer whole contexts than streams priced against plain decode's over the mix,
// plain decode at the same storages holding the context of its own), its whole contexts and the
// context they are of (#1349). The choice admits such a drafter at that context: the pool rule,
// which decides it after the choice as well, decides its fit, and the worth only ranks it. The
// rung that admits it is priced, not refused (#1389, #1459): on a survival rung too, and with one
// stream (no automatic pool: its context its own, `tokens`), its narrower prefill chunk in its
// speed (`chunk`).
struct OwnContext {
    OwnContext(std::uint32_t own = 0) noexcept
        : tokens(own) {} // NOLINT(google-explicit-constructor)

    std::uint32_t tokens        = 0;
    std::uint32_t pool_contexts = 0; // 0: no pool the rule keeps
    std::uint32_t pool_context  = 0; // the context of each of those
    // The prefill chunk the admitting plan runs (0: the candidate's own): score() prices the
    // candidate at it where it is narrower (a rung below the floor quality halves the chunk).
    std::uint32_t chunk = 0;
    // Where it holds no context of its own: the context of the survival rung its plan serves (0:
    // none fits). Never a hold (holds() ignores it): the choice reads it only where no candidate
    // holds the asked context, and takes the one serving the most (#1599).
    std::uint32_t survival = 0;
    // The longest request the start that serves it takes under an automatic context: its plan's
    // context, the whole pool where its streams share one (0: not told).
    std::uint32_t longest = 0;
    // The pages of the sliding rings the start's plan leaves a request (PlanRung::ring_pages; 0:
    // whole rings, or none).
    std::uint32_t ring_pages = 0;

    // What one request may take, whichever way the start holds it.
    [[nodiscard]] std::uint32_t reach() const noexcept {
        return std::max({tokens, longest, pool_contexts > 0 ? pool_context : 0U, survival});
    }

    [[nodiscard]] bool holds(std::uint32_t context) const noexcept {
        return tokens >= context || (pool_contexts > 0 && pool_context >= context);
    }
};

using OwnContextFn = std::function<OwnContext(const Candidate&)>;

struct Choice {
    std::vector<Scored> scored;        // every candidate in enumeration order, then the variants
    std::optional<std::size_t> chosen; // into scored; nullopt: nothing fits
    std::uint32_t context = 0;         // the own context per stream the choice settled on
    // The longer of Auto's steps that plain decode alone holds, passed over for the drafter chosen
    // at `context`; 0: none.
    std::uint32_t plain_context = 0;
    // Plain decode is served for want of room: every drafter leaves the longest request too little
    // (runtime::drafter_keeps). Not told where the choice stops at its first step
    // (Task::first_step).
    bool drafterless = false;
    // Taken for its room, where the rule's own candidates hold less or leave a drafter none: a KV
    // codec past those weighed, or a narrower prompt chunk.
    bool for_room = false;
    bool by_worth = false;             // the worth decided the KV codec and activations (else the defaults)
    // The worth decided the activations too (by_worth and the reference card's exact-route factor
    // on two lab cards, Reference::activations_decide); else the default (or the pin) stood.
    bool activations_by_worth = false;
    // Under by_worth, the KV codecs the worth does not take (kv_decides false: their read cost on
    // the generation rests on fewer than two lab cards, or the SMs bound it there and no SM-rate
    // row of this model's geometry exists, #863); each stays only as the default or a pin.
    std::vector<KvCacheStorage> kv_not_decided;
    bool chunk_by_speed = false;       // an MoE's chunk was the fastest (else the default stood)
    ChunkBasis chunk_basis = ChunkBasis::None; // what the chunk decision rests on
    // CarriedCurve: the chunk the carried curve predicts fastest on this board (an estimate for an
    // A/B to verify; the pick stays the default). 0: none.
    std::uint32_t chunk_estimate = 0;
    // The worth decided the drafter (else the profile's choice stood: no decision constants, or a
    // drafter whose gain no measurement gives).
    bool drafter_by_worth = false;
    // Under drafter_by_worth, the drafters left out of the worth (their gain is not measured at
    // the task's streams: the profile's choice stands against them, #1330), by option index.
    std::vector<std::size_t> drafter_not_measured;
    // Under ModelFacts::drafter_load_price, the drafters that beat plain decode by worth and that
    // the load price ranked below the chosen one, by option index (DECISIONS 117).
    std::vector<std::size_t> drafter_by_load_out;
    // The drafters that gain more than the chosen one and lose it to the context their start leaves
    // the requests, or to the error of the KV codec it needs, by option index (DECISIONS 295).
    std::vector<std::size_t> drafter_by_context_out;
    // The drafters that gain more than the chosen one over the loads and lose more than
    // spec::kAskedLoadLoss to it at the load asked for, by option index (DECISIONS 390).
    std::vector<std::size_t> drafter_by_asked_out;
    // The speed estimate's resolution wherever a reference exists (#301; the chunk axis needs it
    // where the worth does not decide): the error of the best worth's estimate (resolution_of;
    // with typed_resolution closed, the reference card's generation's measured decode error,
    // worth_band), the speed term's uncertainty in worth (-ln seconds) units; 0 without one. An
    // alternative that loses by no more than the smaller of it and the two's speed difference is
    // indistinguishable (explain: within_resolution); the point estimate decides, unless a
    // candidate that far from the best worth is strictly more accurate
    // (resolved_within_resolution).
    double resolution = 0;
    // What `resolution` rests on: resolution_of over the best worth's decision_basis, the band of
    // every comparison the resolution rule weighed (a comparison with a wider estimate rests on a
    // band that does not decide): the board's generation's own rows, a transfer, or an assumption.
    ResolutionBasis resolution_basis = ResolutionBasis::None;
    // That band decides at its full width (Resolution::decides). False (a one-card or assumed
    // row): the rule weighed the best worth's comparisons at `resolution_floor` only.
    bool resolution_decides = false;
    double resolution_floor = 0; // Resolution::floor of that band
    // The band of a comparison by the wider basis of its two estimates (resolution_of), as the
    // rule and explain() weigh it; all None without a reference.
    Resolutions resolutions{};
    // The resolution moved the pick (#301, DECISIONS 75): among the candidates whose speed is
    // inside `resolution` of the best worth's (the anchor), the one of strictly lower modelled KLD
    // took it (resolve_within_resolution). False: the anchor stood. `anchor` indexes the best
    // worth in `scored`; `anchor_worth` is its worth (the cross-quantization band's top and bound;
    // a row is admitted by the worth it serves, so one allowance applies, not two).
    bool resolved_within_resolution = false;
    std::size_t anchor              = 0;
    double anchor_worth             = 0;
    std::string why; // "" when the factors decide, else why the family's defaults stand
    // What a caller shows in words of its own (#618 step 11). `why_code`: by_worth (the worth
    // decided the switches), defaults (a gate kept the family's defaults: `gate_code`), no_fit,
    // pin_refused (exact with a rounded state pinned); a caller that refuses a pin before
    // choosing sets its own (product/plan: activations_not_run, kv_not_run). `gate_code`: "open"
    // where the worth decides the switches, else the first closed gate of the switches
    // (ClosedGate::code); `gates_closed` every closed gate (closed_gates).
    std::string why_code;
    std::string gate_code;
    std::vector<ClosedGate> gates_closed;
    // The reference card the decision priced on (reference_of; nullopt: none, no decision).
    std::optional<Reference> reference;
    // The band of an estimate ON THE BOARD by its basis (resolution_of(board, basis)): what the
    // estimates shown carry, beside the decision's bands above (`resolutions`, on the reference
    // card's comparisons). Set whatever the reference.
    Resolutions board_resolutions{};
};

// The axes' values the model and the card allow (a family's KV codecs, int8 activations only on
// Qwen 3.5/3.6), before the pins, and the family's automatic KV codec on this card
// (runtime::plan_family_storage).
struct Allowed {
    std::vector<KvCacheStorage> kv;
    std::vector<ActivationMode> activations;
    KvCacheStorage automatic_kv = KvCacheStorage::BFloat16;
};
[[nodiscard]] Allowed allowed_axes(const ModelFacts& model, KvCacheStorage automatic_kv);
// Whether the model is of the Qwen 3.5/3.6 families (their paged KV pool, int8 activations).
[[nodiscard]] bool is_qwen_family(const ModelFacts& model) noexcept;

[[nodiscard]] Choice choose(const ModelFacts& model, const CardFacts& card, const QuantOption& quant,
                            const Allowed& allowed, const Pins& pins, const Task& task,
                            const OwnContextFn& own_context, const Gates& gates = {});

// What each other value of an axis would change against the chosen candidate (the others kept).
struct Alternative {
    Axis axis;
    std::string value;
    const Scored* scored = nullptr;
    std::string why_not;  // "" for the chosen value
    std::string
        why_code; // "" (chosen), no_fit, lower_worth, within_resolution, outside_resolution,
                  // tie_context, tie_order, default, unmeasured, coupled
};
[[nodiscard]] std::vector<Alternative> explain(const Choice& choice);

// The tie rule inside the speed estimate's resolution (#301, DECISIONS 75, the order of
// DECISIONS 60's band between quantizations). `eligible` lists indices into `scored` (the
// candidates that hold the asked context); `anchor` is the one with the best worth among them. A
// candidate wins only if its modelled KLD is lower than the anchor's by more than kWorthTie and its
// request time is longer by no more than the resolution of the two's comparison (worth units: ln
// of the time ratio): `bands` by the wider of their decision_basis (#618), at resolution_width (a
// band that does not decide: its Own floor, never beyond). Among the winners the lowest KLD, then
// (equal KLD, as the drafters of one set of storages have: #918) the fewer seconds by more than
// kWorthTie, then the lowest index in `scored`; none: the anchor. A moved pick is never dominated:
// where eligible candidates are no slower and strictly more accurate than it, or as accurate and
// faster (#918), the one of the
// lowest KLD (then the fewer seconds, then index) takes it, which may lie beyond its own
// comparison's width (explain says so; with the widths equal, as on every generation today, it
// never moves anything). Context beyond what was asked is headroom (DECISIONS 73) and does not
// count. A resolution of 0 returns `anchor`.
[[nodiscard]] std::size_t resolve_within_resolution(const std::vector<Scored>& scored,
                                                    const std::vector<std::size_t>& eligible,
                                                    std::size_t anchor,
                                                    const Resolutions& bands) noexcept;
// One deciding band for every comparison, whatever its estimates rest on (the rule before #618).
// A resolution of 0 returns `anchor`.
[[nodiscard]] std::size_t resolve_within_resolution(const std::vector<Scored>& scored,
                                                    const std::vector<std::size_t>& eligible,
                                                    std::size_t anchor, double resolution) noexcept;

// ---- The quantization axis (#618 step 5) ----
// The choice weighs a listing's quantizations against each other, each at its own configuration
// choice (choose at that row's weights): the rows that keep the rule pick's tier and side of the
// quality floor, whose accuracy rests on a measurement or a transfer (quant_authority), and, while
// any such row's weights take routes this generation measured on two cards (class_measured), only
// those. Rows go in the order of the best worth their weights could reach (an upper bound, no
// memory planned); a row is served (its memory planned, one plan a step) only while its bound can
// still land within `band` of the best worth served. Among the rows served at or above the
// target context: within `band` of the best anchor worth, the lower KLD, then the higher worth,
// then the rule's order. The caller (product/plan/plan_quants.cpp) supplies the facts and the
// plans; this decides.
//
// Pure ranking parts, plain values (tests/test_rank_rows.cpp):
// a row's best worth its weights could reach.
struct RowBound {
    std::size_t index = 0; // the row's place in the caller's rows
    double worth      = 0;
};

// A row served at its own choice.
struct ServedRow {
    std::size_t index     = 0;
    std::uint32_t context = 0;
    double worth          = 0; // the served configuration's
    double kld            = 0;
    double anchor_worth   = 0; // the best worth its choice settled around (#301): sets the top
};
// What settled the winner against the rows seen before it: depends on the order by design, and
// never read for the pick (only `best` is); tests and diagnostics only.
enum class RankReason : std::uint8_t {
    Only,        // the first row inside the band
    LowerKld,    // the lower KLD (DECISIONS 60)
    HigherWorth, // the same KLD, the higher worth
    RuleOrder,   // worth and KLD tied: the rule's order
};

struct RowRank {
    std::optional<std::size_t> best; // position in the rows handed over
    double top        = 0;           // the best worth among them
    RankReason reason = RankReason::Only;
};

// The rule's order between two rows of the caller (runtime::quant_ranks_above on their
// candidates): whether row `a` ranks above row `b`.
using RanksAbove = std::function<bool(std::size_t a, std::size_t b)>;
// The bounds from the highest worth down; equal bounds keep their order.
[[nodiscard]] std::vector<RowBound> order_bounds(std::vector<RowBound> bounds);
// Whether a row with this bound can still land inside `band` of the best worth served so far.
[[nodiscard]] bool bound_in_reach(double bound, double top, double band) noexcept;
// Among the rows whose worth is within `band` of the best anchor worth: the lower KLD, then the
// higher worth, then the rule's order.
[[nodiscard]] RowRank rank_rows(const std::vector<ServedRow>& rows, double band,
                                const RanksAbove& ranks_above);

// One listing row as the axis sees it. `choose_at(steps)` is the row's configuration choice at its
// weights: steps false, its own context unbounded (no memory planned: the bound); true, the
// context in the ladder's steps (its memory planned). nullopt: no choice there.
struct QuantAxisRow {
    QuantOption quant;        // as the choice prices it (product::quant_option_of)
    bool supported   = false; // the start runs it
    double rule_bits = 0;     // the bits the rule's candidate carries (0: unknown)
    bool on_tier     = false; // supported, and on the rule pick's side of the quality floor
    std::function<std::optional<Choice>(bool steps)> choose_at;
};

// The axis: the rows, the rule's pick among them (runtime::largest_fitting_quant) and whether its
// tier holds the own context per stream (Own, OwnStepped, OwnBelowFloor: the tiers the worth may
// trade within), the context it reached, and the rule's order.
struct QuantAxis {
    std::vector<QuantAxisRow> rows;
    std::size_t rule_pick        = 0;
    bool rule_pick_own_tier      = false;
    std::uint32_t target_context = 0;
    RanksAbove ranks_above;
};

// Why a row of the axis is or is not the pick (the axis' explain, #618 step 5), in the order the
// axis settles it.
enum class QuantAxisWhy : std::uint8_t {
    NotWeighed,  // the axis does not weigh (QuantAxisPick::weighs false) or the rule's pick is
                 // withheld
    Unsupported, // the start does not run it
    OffTier,     // another side of the quality floor than the rule's pick
    Estimate,    // its accuracy is only an estimate (quant_authority): shown, never decisive
    Unmeasured, // its routes are not measured on two cards here while a measured row is in the tier
    NoChoice,   // no configuration fits at its weights
    OutOfReach, // its bound cannot land within the band of the best worth served
    ShortContext, // its choice falls short of the target context
    OutOfBand,    // served, its worth outside the band of the best anchor
    Ranked,       // served and within the band, another row won on KLD, worth or the rule's order
    Chosen,       // the pick
};
[[nodiscard]] std::string_view quant_axis_why_name(QuantAxisWhy w) noexcept;

struct QuantAxisPick {
    std::vector<QuantAxisWhy> why; // one a row, in the rows' order
    // Whether the worth weighs the rows at all: every supported row's bits known, a generation and
    // family the curve decides on (weighs_quantizations), the rule's pick in an own-context tier.
    bool weighs = false;
    // Weighed, the rows whose accuracy is only an estimate (shown, never decisive), and whether the
    // rule's pick is one (then nothing is traded against it).
    std::vector<std::size_t> estimates;
    bool withheld = false;
    std::optional<std::size_t> row; // the winner's place in the rows; nullopt: none served
    std::uint32_t context = 0;      // the context its choice reached
    Scored scored;                  // its chosen configuration
};

[[nodiscard]] QuantAxisPick choose_quants(const ModelFacts& quality_model, const CardFacts& card,
                                          const QuantAxis& axis);

} // namespace ninferno::product::choice
