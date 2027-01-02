#pragma once

// The plan without the weights (ninferno-serve --plan --no-load, ninferno-ui /api/plan, the quant a
// hub GGUF repository is fetched at): the startup plan ladder of plan_ladder.h, built and selected
// by the same functions a start runs (plan_axes, plan_ladder_inputs, plan_margins, plan_ladder,
// prune_plan_ladder, select_plan_rung), from facts only:
//
//   the model   PlanModelFacts: the shape a GGUF header, a config.json or an artifact's text
//               config names (attention, sliding and recurrent layers, the widths a prefill chunk
//               holds), the family's model_type and the weight bytes (the artifact's tensors, a
//               GGUF's tensor table, else the listed file sizes: WeightBasis says which);
//   the device  PlanDeviceFacts: the VRAM class, the compute capability (the automatic KV codec),
//               the SMs (plan_warm_up_allowance) and the discrete facts the class reserve reads
//               (WDDM, a display, a GPU sharing the host's memory), from the CUDA device or from a
//               named board of core/data/gpu_facts.json (a what-if);
//   the options EngineOptions, as the server builds them.
//
// Each rung's bytes are a start's where the facts name the model's state whole
// (PlanModelFacts::offline_bytes, estimate_basis "family_planner"): the family planner's own byte
// functions (models/qwen3_5/program/planning/sequence_bytes.h) lay out the same persistent state
// (the paged KV of the full layers and of the MTP layer, the recurrent states and their replay
// records, the sliding rings, a DFlash drafter's KV and ring, the Program's buffers) and plan the
// same CUDA graph allowance a start plans for the same options. What a start measures and the dry
// run cannot: the workspace (its Op scratch the bound weights' routes size: plan_workspace_estimate
// here), and the free memory after the weights (and after the load-time route tuner has freed its
// buffers: whatever the tuner leaves resident, the documented exception) where the dry run takes
// either the free memory now less the weights or an idle card's (the VRAM less a declared driver
// and desktop share). Facts that do not name the state (estimate_basis "approximate", and why)
// take plan_rung_estimate's bytes. The started plan is the authority; the dry run says "estimate".
// Pure: no files, no clock, and no CUDA but the class of a CUDA device the facts name that is not
// this thread's current one (dry_run_plan).

#include "core/layout.h"
#include "models/qwen3_5/program/planning/state_shape.h"
#include "ninferno/types.h"
#include "runtime/contract/expert_offload.h"
#include "runtime/engine/plan_ladder.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno {
struct DeviceClass;
} // namespace ninferno

namespace ninferno::artifact {
struct Directory;
class Reader;
} // namespace ninferno::artifact

namespace ninferno::models::qwen3_5::detail {
struct SequencePlanImpl;
} // namespace ninferno::models::qwen3_5::detail

namespace ninferno::runtime {

// ---- The seams a start and the dry run share (construct_or_plan reads them too).

// What the ladder of a start is built from: the artifact's context, the options, and the device's
// discrete facts. Nothing measured.
struct PlanAxes {
    std::uint32_t context_ceiling    = 0; // N: the asked context, or the model's own under the caps
    bool context_automatic           = true;
    bool context_capped              = false; // N is an automatic context's cap
    std::uint32_t concurrency        = 1;
    bool kv_automatic                = true;
    std::uint32_t kv_explicit_tokens = 0;       // an explicit --kv-capacity (kv_automatic false)
    std::uint64_t headroom_bytes     = 0;       // an automatic pool's base margin
    std::optional<std::uint32_t> states_pinned; // --device-state-slots (0 with the cache off)
    std::uint32_t states_minimum = 1;           // 0 when a Host tier keeps StateImages
    std::uint32_t prefill_chunk  = 1024;
    bool chunk_automatic         = true;
    // An automatic chunk's widest (plan_widest_chunk of the model's routed experts; 0: none).
    std::uint32_t widest_chunk   = 0;
    // What the choice narrowed an automatic chunk from (EngineOptions).
    std::uint32_t narrowed_from  = 0;
    std::uint64_t class_reserve  = 0; // plan_class_reserve of the device
    std::uint64_t warm_up        = 0; // plan_warm_up_allowance of the device
    std::uint32_t round_tokens   = 1; // the widest decode round: draft window + 1
    // PlanLadderInputs': none without a KV lease.
    std::uint32_t whole_ring_pages  = 0;
    std::uint32_t ring_pages_pinned = 0;
    bool dense                      = false;
};

// The widest decode round a request asks for, the axes' round_tokens: the deepest launch window
// (the draft depth and every per-request one) and its target token. A start's warm-up reads it;
// a copy window is the family planner's (sequence_planning_inputs) and not part of it.
[[nodiscard]] std::uint32_t plan_round_tokens(const SpeculativeOptions& speculative) noexcept;

// Whether a start's plan has an automatic axis (the context, the chunk, the KV pool, or the cached
// states), so it measures the kernel warm-up and resets the CUDA stack limit before it reads the
// free memory (model_instance.cpp, automatic_fit).
[[nodiscard]] bool plan_automatic_fit(const EngineOptions& options) noexcept;

// The context ceiling of a start: an explicit --max-context, else the model's own, under an
// automatic context's cap (a nonzero max_context with max_context_automatic) and an explicit KV
// capacity (which bounds one sequence).
[[nodiscard]] std::uint32_t plan_context_ceiling(const EngineOptions& options,
                                                 std::uint32_t native_context);

// How the context cache's Host tier is sized (ContextCacheOptions::host_tier_automatic).
enum class HostTierSizing {
    Off,       // the context cache is disabled
    Explicit,  // the options' slots and KV bytes, kept; construction refuses what the host cannot
               // pin
    Automatic, // defaults the Engine fits to what the host can pin (zero on a GPU that shares the
               // host's memory: a Host tier would pin the memory the Device pool draws on)
};

// The Host tier as the options and the platform configure it, never what the host can pin now
// (the fit to MemAvailable sizes an automatic tier at construction and moves nothing the plan
// ladder or the fingerprint reads).
struct HostTierSpec {
    HostTierSizing sizing  = HostTierSizing::Off;
    std::uint32_t slots    = 0; // Host StateImages
    std::uint64_t kv_bytes = 0; // Host KV capacity
};

// The private continuations a start keeps without an explicit count: room for eight conversations
// beside the active ones.
[[nodiscard]] std::uint32_t default_private_continuations(std::uint32_t concurrency);

// The one resolution of the Host tier, shared by the Engine's construction and the dry run (both
// normalize the options first; it gives the same answer before and after). An automatic tier keeps
// two StateImages a conversation (its endpoint and the turn an edit returns to): at least twice
// the private continuations.
[[nodiscard]] HostTierSpec resolve_host_tier_spec(const ContextCacheOptions& cache,
                                                  std::uint32_t concurrency, bool integrated);

// The axes of `options` (normalized: normalize_engine_options) for a model of `native_context`.
// `experts`, `experts_per_token`: the model's routed experts and how many a token selects (0:
// dense) and the card's `compute_capability`, for the widest automatic chunk (plan_ladder.h
// plan_widest_chunk); `model_type`, the family's (plan_family_widens); `ring_pages`: a whole
// sliding ring's (ModelTraits::ring_pages).
[[nodiscard]] PlanAxes plan_axes(const EngineOptions& options, std::uint32_t native_context,
                                 bool host_states_configured, std::uint64_t class_reserve,
                                 std::uint64_t warm_up, std::uint32_t experts = 0,
                                 std::uint32_t experts_per_token = 0,
                                 std::string_view model_type = {}, std::uint32_t ring_pages = 0,
                                 int compute_capability = 0);

// The ladder inputs of a concurrency: `pins` false gives an advice ladder (every sizing axis
// automatic but the chunk, which `chunk_pinned` keeps).
[[nodiscard]] PlanLadderInputs plan_ladder_inputs(const PlanAxes& axes, std::uint32_t concurrency,
                                                  bool pins, bool chunk_pinned);

// What the selection keeps beside a rung of the served ladder, and of an advice ladder.
[[nodiscard]] PlanMargins plan_margins(const PlanAxes& axes);
[[nodiscard]] PlanMargins plan_advice_margins(const PlanAxes& axes);

// The longest context a concurrency's advice ladder (every sizing axis automatic; the chunk kept
// when `chunk_kept`) fits, nullopt: none.
using PlanLongestContextFn =
    std::function<std::optional<std::uint32_t>(std::uint32_t concurrency, bool chunk_kept)>;

// Each concurrency below `concurrency` that fits a longer context than `served_context` (nullopt:
// nothing fits at the served one), the highest first, until one fits the `ceiling`.
[[nodiscard]] std::vector<ConcurrencyFit>
plan_lower_concurrency_fits(std::uint32_t concurrency, std::optional<std::uint32_t> served_context,
                            std::uint32_t ceiling, bool chunk_kept,
                            const PlanLongestContextFn& longest);

// What fits instead when no rung of the served ladder does (a start's refusal advice, the dry
// run's fits_instead): the longest context at the asked `concurrency` when the context, the pool or
// the states were asked for (`pinned`), then each lower concurrency that fits longer
// (plan_lower_concurrency_fits); with an explicit --prefill-chunk (`chunk_pinned`) nothing fits
// with, what the narrower chunks fit (`narrowed`).
struct PlanFitsInstead {
    std::vector<ConcurrencyFit> fits;
    bool narrowed = false;
};

[[nodiscard]] PlanFitsInstead plan_fits_instead(std::uint32_t concurrency, std::uint32_t ceiling,
                                                bool pinned, bool chunk_pinned,
                                                const PlanLongestContextFn& longest);

// The family's automatic storages, by model_type: the KV codec and the recurrent state under
// --activations fast. One table for the Engine (family_registry.h automatic_kv_cache,
// automatic_recurrent_state), the plan without the weights and the configuration choice.
struct PlanFamilyStorage {
    KvCacheStorage kv               = KvCacheStorage::BFloat16;
    RecurrentStateStorage recurrent = RecurrentStateStorage::FP32;
    bool int8_prompt = false; // a prompt kernel multiplies its rows' int8 codes (kv_storage_on)
};

// The family's own, whatever the GPU. nullopt: no family declares the model_type.
[[nodiscard]] std::optional<PlanFamilyStorage> family_storage(std::string_view model_type);

// A family's KV codec on a GPU of `compute_capability` (major * 10 + minor): FP8 rows fall back to
// BF16 where the chip has no E4M3 instructions (the cvt the codec decodes with; DeviceFeatures::
// mma_fp8 marks the same sm_89 instruction set, a fact of the chip). They stay where the card's
// engine writes them as int8 codes and a prompt kernel multiplies those (Gemma 4 from sm_75 on;
// DECISIONS 144 and 360): not in the exact mode, which reads them through BF16.
[[nodiscard]] KvCacheStorage kv_storage_on(const PlanFamilyStorage& family, int compute_capability,
                                           ActivationMode activations);

// family_storage with its KV codec on a GPU of `compute_capability` (kv_storage_on).
[[nodiscard]] std::optional<PlanFamilyStorage> plan_family_storage(std::string_view model_type,
                                                                   int compute_capability,
                                                                   ActivationMode activations);

// ---- Facts.

enum class WeightBasis : std::uint8_t {
    Artifact,    // the converted artifact's tensor bytes
    GgufTensors, // a GGUF's tensor table (every tensor's type and shape read from its header)
    FileSize,    // the listed file sizes ("estimated from file size": header and padding counted)
    Unknown,
};

[[nodiscard]] std::string_view weight_basis_name(WeightBasis basis) noexcept;

// The GEMM an MoE's routed banks prefill on (product/plan expert_prefill_of: the banks' formats and
// their stored layout, as ops/moe w4a8_bank_refusal decides it bank by bank: the route of the most
// of the banks' bytes). Unknown: dense, not known, or the build's (an NVFP4 layer at AllowA4: W4A4
// kernels or not, #796).
enum class ExpertPrefill : std::uint8_t {
    Unknown,
    Int8,  // the grouped W4A8 reads the bank: int8 activations on the int8 MMA (dp4a without one)
    A16,   // a bank it does not read (a codebook i-quant in fragment order): the 16-bit register MMA
    Mxfp4, // MXFP4 banks: int8 as Int8, or the block-scaled MMA where the build has it (sm_120a)
};

// Which of a layer's weights a linear multiplies (product/plan: a GGUF's tensors by name).
enum class LinearRole : std::uint8_t { Other, AttentionIn, AttentionOut, MixerIn, MixerOut, FfnUp, FfnDown };

// One linear a token runs in prefill (DECISIONS 66): N output rows, K deep, `per_token` times (its
// layers; a routed expert's, its picks a token across the layers).

struct PlanLinear {
    double n         = 0;
    double k         = 0;
    double per_token = 0;
    bool expert      = false; // a routed expert's bank (its grid counts jobs, not tokens)
    bool gated       = false; // a gated FFN's gate and up: two matrices of n / 2 rows, one input
    LinearRole role  = LinearRole::Other;
    // Its weights' storage format (convert::format_of_ggml: "ggml_q4_k", ...) where the file names
    // one; "": the quantization's label stands for it. A role whose layers differ in format is
    // one linear a format, per_token its layers' share.
    std::string format;

    friend bool operator==(const PlanLinear&, const PlanLinear&) = default;
};

// The routed layers of one kind (#616 step 7): their banks' storage formats and stored layouts
// (artifact::format_name and layout_name spellings; a GGUF's banks in the layout the converter
// gives them, convert::expert_bank_layout Auto), each bank's K (a gate/up bank's: the router's
// width, or a zero-padded one above it; a down bank's: the expert width), whether a gate is there
// (a gated FFN; Nemotron-H's experts are up and down only), the experts' activation policy, the
// layers of this kind and their routed bytes. What the MoE op's route query is asked for
// (set_plan_moe_route_query). The policy is the layer's as a start reads it (ops::moe_policy of its
// two banks'): an artifact's recorded one (each bank's Use: activation_policy), a GGUF bank's the
// converter's for the encoding it keeps where the tensor table tells it (plan_facts.cpp
// gguf_expert_policy); A16Only where either bank, or any object of a bank, is known A16 (#796);
// else Unknown where a bank records none, or the recipe or the weights' bytes
// decide (a GGUF NVFP4 bank with an activation divisor, Gemma 4's MXFP4 experts). A layer whose
// banks are not read whole (a format not parsed, a bank missing) is one kind with empty formats
// (and Unknown policy): the query is not asked for it, and its bytes are priced as an unknown
// route. A layer whose gates and ups have two formats names the second in up_format (else empty).
enum class PlanExpertPolicy : std::uint8_t { Unknown, A16Only, AllowA8, AllowA4 };

struct PlanExpertLayers {
    std::string gate_up_format, down_format;
    std::string gate_up_layout, down_layout;
    std::string up_format, up_layout;
    std::uint64_t gate_up_k = 0, down_k = 0;
    bool gated              = true;
    PlanExpertPolicy policy = PlanExpertPolicy::Unknown;
    std::uint32_t layers    = 0;
    std::uint64_t bytes     = 0;

    friend bool operator==(const PlanExpertLayers&, const PlanExpertLayers&) = default;
};

// A separate Gemma 4 assistant's facts its own pass is sized on (gemma4::DrafterPass::
// workspace_bytes, #302): its width, its feed-forward, its head's rows, and the formats its head
// and its projections are (a converted artifact's) or may be stored in (before the conversion:
// convert::drafter_quant_formats and the published BF16), as artifact format names; empty: not
// known. The backbone width, the query heads and the head geometry are the target's (the load
// refuses another).
struct PlanDrafterGeometry {
    std::uint32_t hidden       = 0;
    std::uint32_t intermediate = 0;
    std::uint32_t head_rows    = 0;
    std::vector<std::string> head_formats;
    std::vector<std::string> projection_formats;

    friend bool operator==(const PlanDrafterGeometry&, const PlanDrafterGeometry&) = default;
};

// Qwen4's mechanisms as the facts read them (product/plan/plan_facts.cpp qwen4_extras: a GGUF
// header's qwen4exp.* keys, an artifact's or a checkpoint's text config; 0: not read): the
// hyper-connection streams and their mixers' rank, the QSA indexer's heads, key width, kept keys
// and compress ratio, the PLE layer's n-gram, heads a gram, table row width and convolution taps
// (ple_ngram 0: no PLE layer), the MTP blocks. What the dry run sizes Qwen4's context-dependent
// workspace from where no artifact binds the model (#1386).
struct PlanQwen4Geometry {
    std::uint32_t hc_streams = 0, hc_low_rank = 0;
    std::uint32_t indexer_heads = 0, indexer_key = 0, indexer_top_k = 0, compress_ratio = 0;
    std::uint32_t ple_ngram = 0, ple_heads_per_ngram = 0, ple_dim = 0, ple_conv_kernel = 0;
    std::uint32_t mtp_layers = 0;

    friend bool operator==(const PlanQwen4Geometry&, const PlanQwen4Geometry&) = default;
};

// The families whose start reads an HF text frontend and whose workspace the start's own planner
// sizes since #615 W3: the dense decoder (dense_decoder, moe_decoder) and NemotronH. One list for
// plan_facts.cpp (binds_directory) and plan_workspace.cpp (the query and the tokenizer count).
inline bool hf_decoder_family(std::string_view model_type) {
    return model_type == "dense_decoder" || model_type == "moe_decoder" ||
           model_type == "nemotron_h" || model_type == "nemochonk";
}

struct PlanModelFacts {
    std::string model_type;   // the family (qwen3_5_text, gemma4_text, dense_decoder, ...); ""
    std::string architecture; // as the source names it (GGUF general.architecture, HF class)
    std::uint32_t native_context = 0;
    // Full-attention layers (their KV grows with the context): count, KV heads, key and value
    // widths. A model whose layers differ in KV heads counts the sum in full_kv_heads_total.
    std::uint32_t full_layers         = 0;
    std::uint32_t full_kv_heads_total = 0; // summed over the full layers
    std::uint32_t full_key_dim        = 0;
    std::uint32_t full_value_dim      = 0;
    // Sliding-window layers (a ring of window + the widest ring call - 1 rows per sequence, at
    // most max_context: the chunk, or where the family's rings are short
    // min(chunk, StateShape::ring_call) and never under a decode round; Gemma 4's in whole pages,
    // with a few spare ones for all the lanes, ring_pages).
    std::uint32_t sliding_layers         = 0;
    std::uint32_t sliding_kv_heads_total = 0;
    std::uint32_t sliding_key_dim        = 0;
    std::uint32_t sliding_value_dim      = 0;
    std::uint32_t window                 = 0;
    // The layers that attend, their own KV or an earlier layer's (a KV-shared layer reads one
    // before it: Gemma 4 E2B / E4B); the widths above sum over these.
    std::uint32_t full_attending_layers    = 0;
    std::uint32_t sliding_attending_layers = 0;
    // Recurrent layers (Gated DeltaNet, Mamba2): the state matrix elements of one sequence, all
    // layers (stored in the --state-dtype), and the convolution window bytes (BF16).
    std::uint32_t recurrent_layers         = 0;
    std::uint64_t recurrent_state_elements = 0;
    std::uint64_t recurrent_conv_bytes     = 0;
    // The widths one prefill row holds: hidden, the widest feed-forward a token runs, the vocab.
    std::uint32_t hidden     = 0;
    std::uint32_t ffn_active = 0;
    std::uint32_t vocab      = 0;
    // What a family's workspace query reads beside them (set_plan_workspace_query; 0: unknown):
    // the trunk's layers, the first attention layer's query heads, the widest dense MLP, the
    // routed experts, and the per-layer input width (Gemma 4 PLE; ple_known false: not read).
    std::uint32_t layers      = 0;
    std::uint32_t query_heads = 0;
    std::uint32_t dense_ffn   = 0;
    std::uint32_t experts     = 0;
    std::uint32_t experts_used = 0; // the experts a token routes to
    // The routed banks' storage formats as a GGUF's *_exps tensors name them (the gate/up side's
    // and the down side's; empty: not read): linears keeps its expert entries unsplit.
    std::vector<std::string> expert_up_formats;
    std::vector<std::string> expert_down_formats;
    // The output head's storage format and rows as a GGUF stores it (output.weight; tied: the
    // token table it is tied to, token_embd.weight; empty: not read).
    std::string head_format;
    std::uint64_t head_rows   = 0;

    // A plan of a file whose tensors nobody counted knows the format alone: the vocabulary then.
    [[nodiscard]] std::uint64_t rows_of_head() const noexcept {
        return head_rows != 0 ? head_rows : vocab;
    }

    std::uint32_t ple_width   = 0;
    bool ple_known            = false;
    // Qwen4's mechanisms (qwen4_moe_text; nullopt for any other family or where not read).
    std::optional<PlanQwen4Geometry> qwen4;
    double params            = 0; // every weight (0: unknown)
    // The weights' elements as a whole GGUF tensor table counts them (0: unknown): the
    // denominator of bits_per_weight, exact where the geometry's parameter count above is an
    // estimate (Gemma 4's runs 18 % over its tensors). A host table's rows are in neither count.
    double weight_elements = 0;

    // `bytes` of weights over the weights: weight_elements where counted, else params; 0 when
    // neither is known. What the quantization rule's floors and the accuracy curve read. The
    // caller leaves a host table's bytes out (host_table_bytes): Qwen4's is a third to a half of a
    // file and as wide in a 2-bit one as in a 4-bit one, and no layer multiplies it.
    [[nodiscard]] double bits_per_weight(double bytes) const noexcept {
        const double of = weight_elements > 0 ? weight_elements : params;
        return of > 0 ? bytes * 8 / of : 0;
    }
    // The weights the Device holds (the target's; a separate drafter's apart).
    std::uint64_t weight_bytes  = 0;
    WeightBasis weight_basis    = WeightBasis::Unknown;
    std::uint64_t drafter_bytes = 0; // a separate drafter's weights, when one is planned
    // A separate Gemma 4 assistant's geometry, when it is planned and its config was read.
    std::optional<PlanDrafterGeometry> drafter_geometry;
    // The share of weight_bytes a start uploads only for its speculation: the MTP layers (a GGUF's
    // NextN blocks, an artifact's mtp component: loaded under MTP only) and the model's own DFlash
    // drafter (an artifact's dflash / dflash2 component: under DFlash only). 0: none or unknown.
    std::uint64_t mtp_bytes         = 0;
    std::uint64_t own_drafter_bytes = 0;
    // The proposal head's (an artifact's proposal/head and proposal/token_ids), loaded only when
    // a run drafts with it (ProposalHead::Optimized; a drafter it serves promotes to it, product::
    // model_draft_head). 0: none or unknown.
    std::uint64_t proposal_bytes = 0;
    // The drafters it serves: a Use on mtp/final_hidden, dflash/final_hidden, dflash2/final_hidden.
    bool proposal_serves_mtp     = false;
    bool proposal_serves_dflash  = false;
    bool proposal_serves_dflash2 = false;
    // What MTP and DFlash load of them where each reads its own leading rows alone (0: all).
    std::uint64_t proposal_mtp_bytes    = 0;
    std::uint64_t proposal_dflash_bytes = 0;

    [[nodiscard]] std::uint64_t proposal_loaded(SpeculativeBackend backend) const noexcept {
        const std::uint64_t own = backend == SpeculativeBackend::Mtp      ? proposal_mtp_bytes
                                  : backend == SpeculativeBackend::DFlash ? proposal_dflash_bytes
                                                                          : 0;
        return own != 0 ? own : proposal_bytes;
    }

    [[nodiscard]] bool proposal_serves(SpeculativeBackend backend) const noexcept {
        return backend == SpeculativeBackend::Mtp       ? proposal_serves_mtp
               : backend == SpeculativeBackend::DFlash  ? proposal_serves_dflash
               : backend == SpeculativeBackend::DFlash2 ? proposal_serves_dflash2
                                                        : false;
    }
    // The output head's stored bytes (a whole GGUF tensor table's output.weight, or the token
    // table it is tied to), 0 when unknown: what a proposal head gathered from it is priced by.
    std::uint64_t head_bytes = 0;
    // An untied model's token embedding table's stored bytes (a GGUF's token_embd.weight beside
    // its output.weight), 0 when tied or unknown: a decode step never reads it whole.
    std::uint64_t embedding_bytes = 0;
    // The parsed GGUF header's token_embd.weight bytes, tied or not (one part of a split file
    // cannot say), 0: none in that table.
    std::uint64_t token_table_bytes = 0;
    // The routed experts' stored bytes (a whole GGUF table's *_exps tensors: the trunk's, and the
    // MTP layers' apart), 0 when dense or unknown: a pass reads them at its rows' routed share.
    std::uint64_t routed_expert_bytes = 0, mtp_routed_expert_bytes = 0;
    // The trunk's linears by shape (empty: the geometry did not name them).
    std::vector<PlanLinear> linears;
    // Their prefill GEMM (the trunk's banks; the most of their bytes where layers differ), at the
    // policy the banks run at under fast activations; under --activations int8, where the start
    // runs every bank at AllowA8 (models::effective_policy), by their formats alone: the formats
    // the file names, which for an assumed bank (below: Gemma 4's GGUF MXFP4) is the header's
    // MXFP4, not the NVFP4, BF16 or Q8 site the loader keeps; the assumed flag keeps an estimate
    // on it Transferred.
    ExpertPrefill expert_prefill = ExpertPrefill::Unknown;
    ExpertPrefill expert_prefill_int8 = ExpertPrefill::Unknown;
    // The route rests on banks whose kept format the header does not tell (Gemma 4's GGUF MXFP4
    // experts: NVFP4, BF16 or Q8 by the loader's probe and recipe): an estimate on it is
    // Transferred.
    bool expert_prefill_assumed = false;
    // The trunk's routed layers by kind (empty: not read; the MTP layers' apart).
    std::vector<PlanExpertLayers> expert_layers;
    // The trunk's routed layers' bytes in layer order (the binding pins a numeric prefix and
    // leaves the rest in the file, #1574; expert_layers coalesces kinds out of order). Empty:
    // not read, the kinds expanded stand in.
    std::vector<std::uint64_t> routed_layer_bytes;
    // What an expert cache that does not hold every expert pins beside the banks: the scales of
    // NVFP4 experts that share a tile, laid out anew (models::ExpertCache::own_scale_tiles). An
    // artifact's; 0: none share one.
    std::uint64_t own_scale_bytes = 0;
    // Where a whole GGUF's tensor data starts (its tensor table ends just before), 0: not a GGUF.
    std::uint64_t gguf_data_offset = 0;
    // A drafter's full-attention KV per token (DFlash's own layers), 0 when none or unknown: the
    // approximate estimate's (the family planner reads state.drafter).
    std::uint64_t drafter_kv_bytes_per_token = 0;
    // The vision encoder's weights, on the Device under --vision (0: none or unknown).
    std::uint64_t vision_bytes = 0;
    // A table a start may keep in pinned, device-mapped host memory instead of on the Device
    // (per_layer_token_embd: Qwen4's engram of 11.5 to 41 GB, of which a token gathers 16 rows;
    // Gemma 4 E2B's and E4B's, one row a token, which every start keeps there): a share of
    // weight_bytes, 0 when none or unknown. dry_run_plan places it (DryRunPlan::
    // host_table_placement).
    std::uint64_t host_table_bytes = 0;
    // The persistent state the family's planner lays out (models::StateShape), when the facts name
    // it whole: the rung bytes are then the family planner's (estimate_basis "family_planner").
    // Its drafter: a DFlash drafter's own state (an artifact's dflash component, or a separate
    // drafter's config the caller read); a DFlash plan without one is approximate. offline_bytes
    // false: plan_rung_estimate's bytes, `offline_reason` why.
    bool offline_bytes = false;
    std::string offline_reason;
    models::StateShape state;
    // The parsed directory of the artifact the facts are read from (plan_facts_of_directory, a
    // Qwen 3.5, Qwen4, dense decoder, NemotronH or Inkling 2 artifact's), null for any other
    // source: what the family's workspace query binds the model over, as a start binds it (#615;
    // its payload is never read). Shared: facts copy.
    std::shared_ptr<const artifact::Directory> artifact_directory;
    // The ids the artifact's tokenizer makes public (a start's public_token_count: the sampler's
    // domain, the bound of an indexed proposal head), read from its resources when the facts come
    // from the artifact's file (plan_tokenizer_tokens); 0: not read (a directory alone). The
    // embedding rows (vocab) may be more.
    std::uint32_t tokenizer_tokens = 0;

    // Whether the shape is enough to plan: a context and some attention.
    [[nodiscard]] bool known() const noexcept {
        return native_context != 0 && full_layers + sliding_layers != 0;
    }

    friend bool operator==(const PlanModelFacts&, const PlanModelFacts&) = default;
};

struct PlanDeviceFacts {
    std::string name;
    std::string source; // "GPU 0" | "named board" ...
    std::uint64_t total_bytes   = 0;
    int compute_capability      = 0;
    std::uint32_t pci_device_id = 0;     // PCI product id (0: unknown): the speculation profile key
    // A registered variant of the product (gpu_facts subsystems, #903: the TITAN V CEO Edition of
    // 0x1DBA); 0: none named, the product row's board.
    std::uint32_t pci_subsystem_id = 0;
    // A card in the machine whose driver did not give its subsystem (DeviceClass
    // pci_subsystem_unread): priced as the slowest board its row lists, as its start is.
    bool pci_subsystem_unread   = false;
    int sms                     = 0;     // multiprocessors (0: unknown)
    bool paravirtual            = false; // WDDM: native Windows or WSL 2
    bool drives_display         = false;
    bool integrated             = false;
    // The free Device memory now, before any weights (a live device); nullopt: an idle card,
    // plan_idle_free_bytes.
    std::optional<std::uint64_t> free_bytes;
    // The CUDA ordinal the facts were read from (product::plan_device_of_cuda); -1: none, a board
    // known by its facts alone (a named board, NVML's stats).
    int cuda_device = -1;
    // What this host may pin now (core pinned_host_limit) where the facts are this machine's
    // (product::plan_device_of_cuda, plan_device_of_stats); nullopt: unread, or a board known by
    // its facts alone. dry_run_plan checks a host-placed table against it (#1373).
    std::optional<std::uint64_t> host_pin_limit;
};

// The device class the plan reads for a board known by its facts (#829): core's board_class with
// an empty driver view, so the chip from the PCI id or the SM count, the architecture's limits,
// the board table's facts, no L2 size or driver clocks, the architecture's features not
// intersected with this build's. What a named board's
// rung sizing (dry_run_plan), its speculation key (product::gpu_key_of) and its MoE routes
// (register_plan_moe_route_query) read; a rule that reads what the class leaves out can answer
// otherwise than on the real card.
[[nodiscard]] DeviceClass plan_device_class(const PlanDeviceFacts& device);

// What a CUDA context takes of an idle card before any weights (DECISIONS 231): its save areas go
// by the SMs. What a start of a headless Linux card has free with its weights is short of the
// driver's total by 73 MiB on an RTX 3060 (28 SMs), 76 on a 4060 Ti (34), 128 on a 4070 Ti (60),
// 123 on a 4070 Ti SUPER (66), 93 on a 2080 Ti (68), 133 on a 5070 Ti (70), 153 on a Quadro GV100
// (80), 163 on a 3090 (82), 212 on a 4090 (128) and 264 on a 5090 (170). 88 MiB and 1.5 for each SM
// leave the start 48 to 97 MiB more than the plan, and the least any of 3,325 starts had 5 more. A
// board of an architecture none of these has, of an unknown SM count, sharing the host's memory or
// under WDDM: 512 MiB, unmeasured.
[[nodiscard]] std::uint64_t plan_idle_context_bytes(const PlanDeviceFacts& device) noexcept;
// What a desktop the card drives holds (Linux 256 MiB; Windows and WSL 2 1.5 GiB: 1.0-1.9 measured
// on the RTX 5090 desktop).
inline constexpr std::uint64_t kPlanIdleLinuxDesktopBytes   = std::uint64_t{256} << 20;
inline constexpr std::uint64_t kPlanIdleWindowsDesktopBytes = std::uint64_t{1536} << 20;
[[nodiscard]] std::uint64_t plan_idle_free_bytes(const PlanDeviceFacts& device) noexcept;

// A named board's memory as the driver reports it: the marketed VRAM less what the driver keeps,
// 440 MiB or 1.8 %. Eight of the ten boards read up to 114 MiB more under Linux, an RTX 5070 Ti 11
// less (15.56 GiB), a Quadro GV100 312 more.
[[nodiscard]] std::uint64_t plan_board_total_bytes(double vram_gib) noexcept;

// ---- The estimate of a rung's bytes.

// Declared, not measured: a CUDA graph set per launch configuration (16 MiB a lane: DFlash at C=8
// takes about 130 MiB a depth set) and the Program's own fixed buffers.
inline constexpr std::uint64_t kPlanGraphBytesPerLane = std::uint64_t{16} << 20;
inline constexpr std::uint64_t kPlanFixedRuntimeBytes = std::uint64_t{64} << 20;

struct PlanRungBytes {
    std::uint64_t kv        = 0; // the pool's pages (the MTP layer's and the drafter's beside)
    std::uint64_t states    = 0; // recurrent states of the active lanes and the cached states
    std::uint64_t rings     = 0; // sliding rings of the same sequences (a drafter's among them)
    std::uint64_t workspace = 0; // the prefill chunk's activations, the decode logits (estimated)
    // How the workspace was sized: "start" (the family's query: a start's own capacity functions
    // over the facts), else "formula" with why the query did not answer (#302).
    std::string workspace_basis;
    // The prefill chunk's arena region by region where the family's query records them (Qwen 3.5,
    // #615 W5): the op that takes each, its offset and bytes. Empty under the formula.
    std::vector<WorkspaceRegion> workspace_regions;
    std::uint64_t graphs    = 0; // the CUDA graph allowance
    // The rest of the persistent layout: page tables, replay records, the drafter's features, the
    // Program's round and sampling buffers, alignment (the approximate estimate: a declared share),
    // and the workspace's page of signals (PlanWorkspaceAnswer::signals).
    std::uint64_t fixed = 0;
    // One StateImage as the Host tier pins it (not in total(): the pin's page tables are).
    std::uint64_t host_state_image = 0;

    [[nodiscard]] std::uint64_t total() const noexcept {
        return kv + states + rings + workspace + graphs + fixed;
    }
};

// Bytes per KV token of the full layers at a codec (the paged storage layouts of
// core/paged_kv_storage.h, any head width); a ring's per token at its codec.
[[nodiscard]] std::uint64_t plan_kv_bytes_per_token(const PlanModelFacts& model,
                                                    KvCacheStorage storage);
[[nodiscard]] std::uint64_t plan_ring_bytes_per_token(const PlanModelFacts& model,
                                                      KvCacheStorage storage);
// One sequence's recurrent state at a --state-dtype.
[[nodiscard]] std::uint64_t plan_state_bytes(const PlanModelFacts& model,
                                             RecurrentStateStorage storage);

// The approximate estimate (facts without the state's shape): the full layers' KV pages (and a
// drafter's per token), the recurrent states and rings of the active and cached sequences,
// plan_workspace_estimate, a declared graph allowance and fixed share.
[[nodiscard]] PlanRungBytes plan_rung_estimate(const PlanModelFacts& model, const PlanRung& rung,
                                               const EngineOptions& options,
                                               std::uint32_t concurrency);

// The workspace of a rung (both bases: a start sizes it over the bound weights' routes): the
// family's own query where one is registered and answers (set_plan_workspace_query: the same Op
// capacity queries a start sizes its arena with, over the facts), else about twelve hidden-wide
// BF16 rows a token and three of the widest feed-forward it runs, and FP32 logits of a decode
// column: the wider of a prompt's chunk and a round.
// `plan`: the sequence plan the rung lays out (plan_rung_bytes'; nullptr on the approximate path).
// `basis` (when given): PlanRungBytes::workspace_basis. `signals`: PlanWorkspaceAnswer::signals.
[[nodiscard]] std::uint64_t plan_workspace_estimate(
    const PlanModelFacts& model, const PlanRung& rung, const EngineOptions& options,
    std::uint32_t concurrency, const models::qwen3_5::detail::SequencePlanImpl* plan = nullptr,
    std::string* basis = nullptr, std::vector<WorkspaceRegion>* regions = nullptr,
    std::uint64_t* signals = nullptr);

// A family's workspace from its facts (#302): the arena a start would size for the rung's context,
// chunk and `concurrency` under `options`, or no bytes where the facts do not carry what it needs,
// with why (plan_workspace_estimate's formula then stands; "" where the family has no query); with
// bytes, `why` may say what they cover (PlanRungBytes::workspace_basis "start: ..."). The
// engine registers it (it links the Ops this library does not: register_plan_workspace_queries);
// unset, the formula stands everywhere.
// Without bytes, `added` is what the family's start takes beside the formula's route scratch and
// activations, sized by the start's own functions where the facts carry the geometry they read
// (Qwen4: its context-dependent terms, models/qwen3_5 qwen4_context_workspace, #1386); the
// estimate is then the formula plus it, and `why` says so. 0: none. `at_least` is a stage of the
// arena the formula's scratch does not stand beside, whole: the estimate is not below it.
struct PlanWorkspaceAnswer {
    std::optional<std::uint64_t> bytes;
    std::string why;
    std::vector<WorkspaceRegion> regions; // the prefill arena's, where the planner records them
    std::uint64_t added    = 0;
    std::uint64_t at_least = 0;
    // What the start allocates beside the arena, whether the query sizes that or not: the arena's
    // page of signals (core/arena.h ArenaPage::signals, ops::linear_signal_bytes).
    std::uint64_t signals = 0;
};
using PlanWorkspaceQuery = std::function<PlanWorkspaceAnswer(
    const PlanModelFacts& model, const PlanRung& rung, const EngineOptions& options,
    std::uint32_t concurrency, const models::qwen3_5::detail::SequencePlanImpl* plan)>;
// What the query reads of the calling thread beside its arguments (the device class, the route
// profile), as one string: two asks alike in both have one answer. nullopt: the answer is not to be
// kept.
using PlanSizingState = std::function<std::optional<std::string>()>;
// `state` unset: the device class alone, and nothing kept where none is substituted.
void set_plan_workspace_query(PlanWorkspaceQuery query, PlanSizingState state = {});

// A planning scope, in which the dry runs keep the ladders they lay out and a family's workspace
// query its answers (#1505): one choice lays out the same rung's arenas many times (every
// candidate, every speculation step, both host table placements, the ladders of the fits-instead
// advice), and an artifact's arenas walk every Op of every layer.
// The ladders: what a repository's quantizations, a choice's candidates and its probes of a context
// differ in is mostly the weights' bytes, which decide what is selected, not what is laid out (a
// plan of Qwen3.8 27B's 26 files at four streams: 8,000 dry runs, 2.5 million rungs, 40 s). A
// ladder is laid out from its facts and options without what no layout reads, and kept by them
// (plan_dry_run.cpp, LadderKey).
// The workspaces: inside the outermost scope of this thread the registered query answers a
// repeated rung from its memo, keyed by everything its planner reads that may differ inside the
// scope (the described start, the sequence plan's members it reads, the device class and the route
// profile), and lays out a new rung over the answers its Op capacity queries already gave for the
// same start and context (the layers and the rungs repeat them). What it does not key is the
// process-wide route state: the route tables, the tuners' records and modes, and the pins. An
// Engine's construction sets them, and a live Engine changes them lazily too: its first calls
// load a board's table and record tuned routes. A scope's answers are the ones its first layout
// of each rung saw; the planner's callers open one around planning alone (no Engine is
// constructed inside it, and a choice runs before its start's Engine exists), and a scope beside
// a live Engine that is still tuning may keep an answer that the Engine's later records would
// change. Nested scopes
// share the outermost one's memos; they are dropped when that scope ends. Outside any scope every
// ladder and query is laid out afresh. Under NINFERNO_PLAN_MEMO_CHECK=1 every answer a memo gives
// is laid out afresh too, a ladder's from all the facts and options, and a difference aborts the
// process.
class ScopedPlanWorkspaceMemo {
public:
    ScopedPlanWorkspaceMemo();
    ~ScopedPlanWorkspaceMemo();
    ScopedPlanWorkspaceMemo(const ScopedPlanWorkspaceMemo&)            = delete;
    ScopedPlanWorkspaceMemo& operator=(const ScopedPlanWorkspaceMemo&) = delete;

private:
    std::shared_ptr<void> memo_;    // the outermost scope's: the query's own type
    std::shared_ptr<void> ladders_; // and the dry runs'
    bool outermost_ = false;
};

// While one is open on this thread, a plan says only whether it fits and on which rung
// (DryRunPlan::probed): the other rungs are not laid out, and of a plan that does not fit neither
// the reason nor what fits instead is worked out. For a caller that asks many plans what they hold
// and shows none of them.
class ScopedPlanProbe {
public:
    ScopedPlanProbe() noexcept;
    ~ScopedPlanProbe();
    ScopedPlanProbe(const ScopedPlanProbe&)            = delete;
    ScopedPlanProbe& operator=(const ScopedPlanProbe&) = delete;

private:
    bool outer_ = false;
};

// The memo of this thread's outermost ScopedPlanWorkspaceMemo, for the registered query to fill
// (empty until it does), or nullptr outside any scope.
[[nodiscard]] std::shared_ptr<void>* plan_workspace_memo() noexcept;
// NINFERNO_PLAN_MEMO_CHECK=1: every answer of a scope's memos laid out again and compared.
[[nodiscard]] bool plan_memo_checked() noexcept;

// The public ids of an artifact's tokenizer (PlanModelFacts::tokenizer_tokens), read from the
// resources of the artifact `reader` has open, as a start reads them; nullopt where they cannot be
// read. The engine registers it beside the workspace queries (it links the families' frontends);
// unset, nullopt. The caller keeps the count (a start reads the facts several times).
using PlanTokenizerQuery =
    std::function<std::optional<std::uint32_t>(const artifact::Reader& reader)>;
void set_plan_tokenizer_query(PlanTokenizerQuery query);
[[nodiscard]] std::optional<std::uint32_t> plan_tokenizer_tokens(const artifact::Reader& reader);

// The kernel a routed layer's grouped stage runs (#616 step 7), as the MoE op's route query answers
// (ops/moe moe_route_query, the op's own cascade on the device's class): R8 (int8 activations, one
// CTA a job), the 16-bit register MMA, the grouped W4A8 (the int8 tier), Volta's HMMA. Unknown: no
// answer (no query registered, or the op refuses the layer).
enum class PlanExpertKernel : std::uint8_t { Unknown, R8, RegisterMma, W4a8, VoltaHmma };

struct PlanExpertRoute {
    PlanExpertKernel gate_up = PlanExpertKernel::Unknown;
    PlanExpertKernel down    = PlanExpertKernel::Unknown;
    std::string authority; // the op's authority that answered (moe::authority_name)
};

// The route a decode call of `tokens` tokens of `layers` takes on `device` under `activations`:
// the experts at the policy the start runs them at (models::effective_policy of the recorded one:
// Fast the recorded, Int8 AllowA8, Exact A16 under the invariant profile). The engine registers
// it (it links the Ops this library does not: register_plan_moe_route_query); unset, nullopt
// everywhere, and a plan's MoE step takes the measured route's price (product/choice speed_of).
using PlanMoeRouteQuery = std::function<std::optional<PlanExpertRoute>(
    const PlanDeviceFacts& device, const PlanModelFacts& model, const PlanExpertLayers& layers,
    std::uint32_t tokens, ActivationMode activations)>;
void set_plan_moe_route_query(PlanMoeRouteQuery query);
// The registered query (an empty function where none is).
[[nodiscard]] const PlanMoeRouteQuery& plan_moe_route_query();

// The kernel a trunk linear's prefill call runs (#613 PR-9), as the generic selector answers it
// (ops/generic route_query, prefill = true, on the device's class): ggml's matrix kernel, the W4A8
// tiles (classic or producer-warp), another kernel of 8- or 4-bit activations (I8, R8, the vector
// kernel, W4A4), one of 16-bit activations (the register, tiled and staged MMA, the scalar
// route), or the wide tile (16-bit activations too, their products added in FP16). Unknown: no
// answer (the selector does not read such a weight, or the format is not one the format facts
// name).
enum class PlanPrefillKernel : std::uint8_t { Unknown, Mmq, W4a8, OtherA8, A16, Wide };

// The kernel a prefill call of `tokens` tokens of an `n` x `k` linear stored as `format` (the
// format facts' name: "ggml_q4_k", "q8_g32_fp16"; a gated pair `gated`, `n` both matrices' rows,
// called as SwiGLU on n / 2) takes on `device` under `activations`: Exact A16 only, Fast and Int8
// with int8 activations allowed. Under Fast that is the policy a GGUF's quantized linears record;
// its BF16 and F16 linears record A16Only, which asks the same: the selector admits no A8 route
// for a 16-bit weight, so it answers A16 under either policy.
// The engine registers it (it links the Ops this library does not:
// register_plan_prefill_route_query); unset, the choice's prefill prices the kernels its tile laws
// assume (product/choice ModelFacts::prefill_routes).
using PlanPrefillRouteQuery = std::function<PlanPrefillKernel(
    const PlanDeviceFacts& device, std::string_view format, double n, double k, bool gated,
    std::uint32_t tokens, ActivationMode activations)>;
void set_plan_prefill_route_query(PlanPrefillRouteQuery query);
// The registered query (an empty function where none is).
[[nodiscard]] const PlanPrefillRouteQuery& plan_prefill_route_query();

// A rung's bytes by the family planner's byte functions (model.offline_bytes): the persistent
// layout and the CUDA graph allowance a start plans for `options` (normalized) at the rung's
// context, cached states, chunk and `concurrency`, its pages clamped to the plan's range as a
// start clamps an automatic pool's (`kv_explicit`: kept), and plan_workspace_estimate. The graphs
// are this thread's device_class()'s. Throws std::invalid_argument (or std::overflow_error) for a
// plan the family cannot lay out.
[[nodiscard]] PlanRungBytes plan_rung_bytes(const PlanModelFacts& model, const PlanRung& rung,
                                            const EngineOptions& options, std::uint32_t concurrency,
                                            bool kv_explicit);

// ---- The dry run.

// The Device bytes of a host table read from the disk (HostTablePlacement::Disk): the staged rows
// of the widest call (16 rows of up to 136 bytes for each column of a 4096-token chunk: ~9 MB)
// and their row index, rounded up.
inline constexpr std::uint64_t kDiskTableStagingBytes = std::uint64_t(16) << 20;

// Whether a start leaves the model's host table in its file: asked (--host-table disk), or by
// default where the host cannot pin it now (#1373). False for a model without one.
[[nodiscard]] bool host_table_on_disk(const PlanModelFacts& model, const PlanDeviceFacts& device,
                                      HostTablePlacement asked) noexcept;

struct DryRunRung {
    PlanRung rung;
    PlanRungBytes bytes;
    std::uint64_t needed = 0; // free after the weights it needs (every margin; survival: Soft)
};

// The rungs of a dry run, read only: the dry runs that lay out one ladder share it.
class DryRunLadder {
public:
    DryRunLadder() = default;

    explicit DryRunLadder(std::shared_ptr<const std::vector<DryRunRung>> rungs) noexcept
        : rungs_(std::move(rungs)) {}

    [[nodiscard]] std::size_t size() const noexcept { return rungs_ ? rungs_->size() : 0; }

    [[nodiscard]] bool empty() const noexcept { return size() == 0; }

    [[nodiscard]] const DryRunRung* begin() const noexcept {
        return rungs_ ? rungs_->data() : nullptr;
    }

    [[nodiscard]] const DryRunRung* end() const noexcept { return begin() + size(); }

    [[nodiscard]] const DryRunRung& operator[](std::size_t rung) const { return (*rungs_)[rung]; }

    [[nodiscard]] const DryRunRung& front() const { return rungs_->front(); }

    [[nodiscard]] const DryRunRung& back() const { return rungs_->back(); }

private:
    std::shared_ptr<const std::vector<DryRunRung>> rungs_;
};

struct DryRunPlan {
    bool planned        = false; // the facts were enough to plan (else `reason`)
    bool fits           = false; // a rung was selected
    std::size_t rung    = 0;     // 0-based index into `ladder` (when fits)
    // Inside a ScopedPlanProbe: the rung selected; `ladder` is empty and `rung` 0.
    std::optional<DryRunRung> probed;
    PlanReserve reserve = PlanReserve::Kept;
    DryRunLadder ladder;
    PlanAxes axes;
    PlanMargins margins;
    KvCacheStorage kv_cache          = KvCacheStorage::BFloat16;
    RecurrentStateStorage recurrent  = RecurrentStateStorage::FP32;
    std::uint64_t total_bytes        = 0;
    std::uint64_t free_bytes         = 0; // before the weights
    bool free_measured               = false;
    // The target's (its MTP layers under MTP only, its own drafter under DFlash only), a separate
    // drafter's, the vision encoder's under --vision.
    std::uint64_t weight_bytes       = 0;
    std::uint64_t free_after_weights = 0; // less head_bound_bytes
    // What the start gives the output head's bound (LoadSummary::head_bound_bytes).
    std::uint64_t head_bound_bytes = 0;
    // The head could have a bound, and the plan has no memory for it (plan_gives).
    bool head_bound_refused = false;
    // The model's host table (PlanModelFacts::host_table_bytes): "host" (pinned, read through its
    // device mapping; not in weight_bytes, its bytes in host_table_bytes), "device" only under
    // --host-table device or where the host cannot pin it (host_ram_short); "" without one.
    std::string host_table_placement;
    std::uint64_t host_table_bytes = 0;
    // The host could not pin the table now (PlanDeviceFacts::host_pin_limit, #1373): under Auto
    // the Device keeps it (placement "device", where any rung fits there); otherwise the plan is
    // refused (refused_code "host_ram_short") where the host placement would otherwise fit;
    // host_table_bytes is then the table's either way. host_pin_limit: the limit the plan read.
    bool host_ram_short = false;
    std::optional<std::uint64_t> host_pin_limit;
    // Under expert offload (EngineOptions::expert_offload not Off): the Device cache of routed
    // experts the plan holds, MiB (ExpertOffload::Auto: sized here; the load builds this size).
    std::optional<std::uint32_t> expert_cache_mib;
    // Under expert offload, where the host can pin less than every routed expert (#1574): the
    // layers whose banks stay in the artifact's file (their misses read from it a call at a time
    // through a pinned bounce, expert_fetch_bounce_bytes), the rest pinned and mapped as before.
    // 0: every layer pinned (or the limit unread).
    std::uint32_t expert_file_layers        = 0;
    std::uint32_t expert_bank_layers        = 0; // the routed layers counted (MTP's included)
    std::uint64_t expert_pinned_bytes       = 0; // the pinned layers' banks, own_scale_bytes
    std::uint64_t expert_fetch_bounce_bytes = 0;
    // The side drafts the served start's launches would run (MemorySummary::side_drafts).
    std::vector<SideDrafts> side_drafts;
    // Its launches whose chains stop themselves (MemorySummary::sure_chains).
    std::vector<SureChains> sure_chains;
    // Where the rung bytes come from: "family_planner" (the family planner's byte functions; the
    // workspace estimated) or "approximate" (plan_rung_estimate), and why.
    std::string estimate_basis = "approximate";
    std::string estimate_reason;
    // When nothing fits (or the facts do not plan): why, in plain words; and what fits instead,
    // as a start's refusal advises it (plan_fits_instead: the asked concurrency first when an axis
    // was pinned, then each lower one that fits longer; none inside a ScopedPlanProbe).
    std::string reason;
    // A refusal before the memory (the start refuses the options whatever fits): its code
    // ("activations_not_run"), "" when none. The plan then does not fit and `reason` says why.
    std::string refused_code;
    std::vector<ConcurrencyFit> fits_instead;

    // The rung selected, or null.
    [[nodiscard]] const DryRunRung* chosen() const noexcept {
        if (probed) { return fits ? &*probed : nullptr; }
        return fits && rung < ladder.size() ? &ladder[rung] : nullptr;
    }

    // Whole contexts the selected rung's pool holds (tenths), 0 when none fits.
    [[nodiscard]] double pool_contexts() const noexcept;
    // Whether every lane holds a whole context of its own on the selected rung (the pool did not
    // step below C contexts), not a survival rung.
    [[nodiscard]] bool private_contexts() const noexcept;
};

// What the requests of a server need of its KV where the routed experts may lie in system RAM: the
// cache of an automatic offload leaves it free. One request of `context` tokens (the asked ceiling,
// at most kExpertOffloadContext), and a pool of kExpertOffloadLaneTokens for each request at once:
// the longest request of the mix the pool rule weighs a drafter by. With one full context for four
// lanes that rule dropped the MTP head of Qwen3.6 35B on an RTX 5070 Ti, whose KV of 16,384 tokens
// takes a hundredth of the card.
inline constexpr std::uint32_t kExpertOffloadContext    = 32768;
inline constexpr std::uint32_t kExpertOffloadLaneTokens = 16384;
// Of a whole model on the card less is asked before its experts leave it (DECISIONS 469): a chat of
// this many tokens for each request. Four chats of 6,600 tokens did not wait for each other in a
// pool of 48K, and did for 1.3 to 2.7 s in one of 8K.
inline constexpr std::uint32_t kWholeModelLaneTokens = 8192;

struct RequestNeed {
    std::uint32_t context  = 0;
    std::uint64_t kv_pages = 0;

    [[nodiscard]] bool held_by(const PlanRung& rung) const noexcept {
        return rung.max_context >= context && rung.kv_pages >= kv_pages;
    }
};

[[nodiscard]] RequestNeed
request_need(const PlanAxes& axes, std::uint32_t lane_tokens = kExpertOffloadLaneTokens) noexcept;

// Whether `wide`, the plan at a wider prefill `chunk`, serves that chunk with the context, the pool
// and the cached states of `plan`: from memory that nothing else would take.
[[nodiscard]] bool plan_width_holds(const DryRunPlan& wide, std::uint32_t chunk,
                                    const DryRunPlan& plan);

// The plan of `options` for a model and a device from facts (see the header comment). `options`
// as the server builds them (kv_cache_automatic, recurrent_state_automatic, context-cache defaults
// as GenerationService sets them; normalized here as normalize_engine_options would for the
// family). Never throws for a plan that does not fit; throws std::invalid_argument for options the
// Engine refuses (validate_engine_options' checks the dry run can make).
// The registered queries it sizes rungs with read the device class (device_class()): it answers
// `device`'s for the call (ScopedDeviceClass, #829). A board known by its facts (cuda_device -1,
// with its compute capability and SMs) answers plan_device_class; a CUDA device other than this
// thread's current one (plan_device_of_cuda reads one without making it current) answers its own
// class; the current device's is read as it is.
[[nodiscard]] DryRunPlan dry_run_plan(const PlanModelFacts& model, const PlanDeviceFacts& device,
                                      EngineOptions options);

} // namespace ninferno::runtime
