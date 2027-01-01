#pragma once

// The largest quantization that fits (the owner's flow: the user picks a model, may type the
// context, and sees the largest quant that fits that context x streams on the card): every
// quantization of a model planned without its weights (product/plan/plan_speculation.h over
// runtime/engine/plan_dry_run.h), the rule runtime::largest_fitting_quant picks one, and the
// dry run's report as JSON ("ninferno-dry-plan/1", docs/reference/serving.md) and text. One code
// path for ninferno-serve --plan --no-load, the quant a hub GGUF repository is fetched at without
// --quant, and ninferno-ui's /api/plan and /api/quants.

#include "convert/checks.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_speculation.h"
#include "runtime/engine/plan_dry_run.h"
#include "product/choice/choice.h"
#include "runtime/engine/quant_rule.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninferno::convert {
struct FetchOptions;
} // namespace ninferno::convert

namespace ninferno::product {

// A GGUF quantization's own tensor table, its header read (plan_facts_of_gguf of an unsplit
// file): the bytes a start of it uploads and its NextN (MTP) layers' share, as the converter moves
// them (a converted artifact kept in a GGUF's place: its tensors and own drafter, as its own plan
// counts them). A row with one prices these, not the listed file size (header and padding).
struct GgufTensorTable {
    std::uint64_t tensor_bytes      = 0;
    std::uint64_t mtp_bytes         = 0;
    std::uint64_t own_drafter_bytes = 0; // a converted artifact's own drafter, inside tensor_bytes
    runtime::WeightBasis basis      = runtime::WeightBasis::GgufTensors; // Artifact for one
    // A GGUF table's own stored routed-expert banks (trunk, MTP layers) and token table: a mixed
    // quantization encodes them at other widths than its dense tensors, so the file's total does
    // not scale another row's (Codex on #202). Unset: scaled from the parsed row's.
    std::optional<std::uint64_t> routed_expert_bytes;
    std::optional<std::uint64_t> mtp_routed_expert_bytes;
    std::optional<std::uint64_t> token_table_bytes;
    // The host table inside the file (PlanModelFacts::host_table_bytes). Unset: row_host_table's
    // estimate.
    std::optional<std::uint64_t> host_table_bytes;
    // Its linears by their tensors' formats (plan_facts split_linears_by_format); empty: none named.
    // Another row's are not this one's: a row without its own keeps the label's.
    std::vector<runtime::PlanLinear> linears;
    // Its routed layers by kind (PlanModelFacts::expert_layers, #616 step 7); empty: none read.
    // Another row's are not this one's, whatever its bytes: a row without its own has none.
    std::vector<runtime::PlanExpertLayers> expert_layers;
    // Its routed layers' bytes in layer order (PlanModelFacts::routed_layer_bytes).
    std::vector<std::uint64_t> routed_layer_bytes;
    std::uint64_t own_scale_bytes = 0; // PlanModelFacts::own_scale_bytes
    // Its routed banks' prefill GEMM (PlanModelFacts::expert_prefill, _int8, _assumed; #769):
    // likewise its own only, whatever its bytes (Unknown: the MoE rows price the whole).
    runtime::ExpertPrefill expert_prefill      = runtime::ExpertPrefill::Unknown;
    runtime::ExpertPrefill expert_prefill_int8 = runtime::ExpertPrefill::Unknown;
    bool expert_prefill_assumed                = false;
    // Its weight formats (PlanTargetShape::weight_formats, layer_formats, rest_layer_formats;
    // #811): its routes, its weight class and whether the tiles price its prefill. Likewise its
    // own only, whatever its bytes (empty: none read, the label names them).
    std::vector<std::string> weight_formats;
    std::vector<std::string> layer_formats;
    std::vector<std::string> rest_layer_formats;
    // Its routed banks' and output head's formats (PlanModelFacts::expert_up_formats,
    // expert_down_formats, head_format; #834): the workspace plan sizes the MoE layer and the head
    // by them. Likewise its own only, whatever its bytes (empty: none read, the formula stands).
    std::vector<std::string> expert_up_formats;
    std::vector<std::string> expert_down_formats;
    std::string head_format;
    // What a decode round of the file reads (PlanSourceFacts::round_facts); null: none read.
    std::shared_ptr<const spec::RoundFacts> round_facts;
    // Why the engine does not read the file at all (a tensor type it does not know): its row is
    // not served. "" when it does.
    std::string refused;
};

// Whether a read table prices its row (ninferno-ui counts it, and plans its repository again):
// its tensors, or a split part's banks' prefill route (#775) or tensors' formats (#811).
[[nodiscard]] inline bool table_prices_row(const GgufTensorTable& table) noexcept {
    return table.tensor_bytes > 0 || table.expert_prefill != runtime::ExpertPrefill::Unknown ||
           table.expert_prefill_int8 != runtime::ExpertPrefill::Unknown ||
           !table.weight_formats.empty();
}

// The table from the facts of a head read (nullopt: no tensor table). A split part's: no tensor
// bytes (its file size stands), only the prefill route and the formats of the tensors it lists (a
// sample of the file's); nullopt without either.
[[nodiscard]] std::optional<GgufTensorTable> gguf_tensor_table(const PlanSourceFacts& facts);

// The table of a hub file's header as its row takes it: empty where it tells no more than the file
// size does, refused where the file holds no layers of a model.
[[nodiscard]] GgufTensorTable table_of_gguf_header(const convert::GgufFile& head,
                                                   std::uint64_t file_bytes);

// One file group of a repository listing (convert::RepoQuant's fields the plan reads).
struct QuantListing {
    std::string quant;  // as --quant takes it ("" for safetensors weights)
    std::string format; // gguf | ninferno | safetensors
    std::uint64_t bytes = 0;
    int bits            = 0; // from the label, 0 when it says none
    bool drafter        = false;
    // A checkpoint converted at start (safetensors): its weights after the start's recipe
    // (checkpoint_converted_bytes), nullopt when not known before the start.
    std::optional<std::uint64_t> converted_bytes;
    // Its files' identity (spec::weights_identity of the listing's digests; "" unknown): the key
    // of the lab's speculation pairs.
    std::string weights;
    // Its output head's stored bytes (output.weight, or the token table it is tied to) read from
    // its own GGUF header (read_head_bytes); 0: not read.
    std::uint64_t head_bytes = 0;
    // A GGUF's own tensor table when its header was read (nullopt: the file size stands).
    std::optional<GgufTensorTable> table;
    // A split GGUF's last part's bytes (0: one file): Qwen4's per-layer token table where the
    // model has one (row_host_table).
    std::uint64_t last_part_bytes = 0;
};

// The weights and the state of the drafters a start attaches beside the target (the subject's
// attached_drafters, as the converter's drafter plan takes them): of one converted here, its file's
// (supplied_drafter_memory: the file the subject's speculation names); else a GGUF drafter file's
// size from the target's own `listing`, a drafter repository's from its listing at the declared
// revision (the hub's default branch may move) as the converter stores it beside a target of
// `target_model_type` (convert::companion_drafter_bytes: a Qwen DFlash companion's projections at
// Q8, or as the registry declares), a DFlash drafter's state from that revision's config.json.
// One code for every plan of a model not converted yet: ninferno-serve --plan --no-load and its
// start's memory check, ninferno-ui's /api/plan. `fetch` nullptr (offline): only the target's
// listing is read. What is not known stays 0 / nullopt.
struct AttachedDrafterMemory {
    std::uint64_t bytes = 0;
    std::optional<models::DrafterStateShape> state;
    // Whether the target takes the converter's default proposal head (a Qwen target), and what a
    // pass of its DFlash or DFlash2 companion reads as converted: what the head is priced on, per
    // quantization with the row's MTP layers (DryRunInputs::proposal_drafter).
    bool proposal_planned = false;
    convert::BlockDrafter proposal_drafter;
    // A Gemma 4 assistant's geometry and formats, what its pass's workspace is sized on: a
    // converted artifact's bound ones (supplied_drafter_memory), an attached repository's from its
    // config with the formats its conversion may store it in (none for a published encoding).
    std::optional<runtime::PlanDrafterGeometry> assistant;
};
[[nodiscard]] AttachedDrafterMemory
attached_drafter_memory(const SpeculationSubject& subject, const std::vector<QuantListing>& listing,
                        std::string_view target_model_type, std::uint32_t target_hidden,
                        const convert::FetchOptions* fetch);

// The memory of a drafter artifact given with --drafter, which drafts in place of the model's
// own: its tensors' bytes, and a DFlash drafter's state from its components' config (beside a
// target of hidden width `target_hidden`). Throws when the artifact cannot be read.
[[nodiscard]] AttachedDrafterMemory
supplied_drafter_memory(const std::filesystem::path& artifact, std::uint32_t target_hidden);

// The memory of the drafter a start of a converted artifact uploads beside it, in a file of its own
// (Gemma 4's assistant, gpt-oss's DFlash, Muse Glimmer's DFlash2): the largest of those the
// subject's speculation names. Nothing for a drafter that is a component of the artifact.
[[nodiscard]] AttachedDrafterMemory resolved_drafter_memory(const SpeculationSubject& subject,
                                                            std::uint32_t target_hidden);

// A safetensors checkpoint's weights after the recipe a start converts it with (convert.cpp's
// default recipe choice): a recipe that keeps the published encodings (dense BF16, a published
// checkpoint) keeps its bytes; Qwen3.5/3.6 MoE BF16 takes qwen3_6_35b_a3b's (routed experts Q4
// gate/up, Q5 down, the rest Q8; declared bits per weight with their group scales). nullopt for a
// recipe whose size the plan does not know before the start.
[[nodiscard]] std::optional<std::uint64_t> checkpoint_converted_bytes(const nlohmann::json& config,
                                                                      std::uint64_t bytes);

// The axes the user pinned with flags (what is not pinned the configuration choice picks:
// product/plan/plan_choice.h), as the command line or the launch gave them, never inferred from the
// resolved options.
struct ChoicePins {
    bool kv          = false; // --kv-dtype other than auto
    bool activations = false; // --activations given
    bool state       = false; // --state-dtype given
    bool ring        = false; // --sliding-kv-dtype given
    bool chunk       = false; // --prefill-chunk given
};

// What a dry run plans with: the device, its profile key, the Engine options the server builds,
// the speculation asked for and the subject it is resolved for, and the axes the user pinned.
struct DryRunInputs {
    runtime::PlanDeviceFacts device;
    spec::GpuKey gpu;
    EngineOptions options;
    SpeculationAsk ask;
    const SpeculationSubject* subject = nullptr;
    // A quantization's own subject (the lab's speculation pairs are of its weights); unset, or
    // nullptr from it: `subject` for every quantization.
    std::function<const SpeculationSubject*(const QuantListing&)> subject_of;
    std::uint64_t drafter_bytes       = 0; // a separate drafter's weights, when known
    // The default proposal head a Qwen conversion with MTP layers or a DFlash or DFlash2
    // companion adds, priced for each quantization (proposal_bytes_at): whether one is planned and
    // what the companion's pass reads.
    bool proposal_planned = false;
    convert::BlockDrafter proposal_drafter;
    // The row's own head (QuantListing::head_bytes, inputs_for); 0: the facts' head stands.
    std::uint64_t proposal_row_head_bytes = 0;
    // A DFlash drafter's state read from its config before it is downloaded (nullopt: unknown).
    std::optional<models::DrafterStateShape> drafter_state;
    // A separate Gemma 4 assistant's geometry (AttachedDrafterMemory::assistant; nullopt: unknown).
    std::optional<runtime::PlanDrafterGeometry> drafter_geometry;
    ChoicePins pins;
};

// The inputs of a launch with its context capped at `context` and still automatic (ninferno-serve
// --max-context-cap X: a row's launch_context; the free memory picks the rung under that ceiling).
[[nodiscard]] DryRunInputs under_context_cap(const DryRunInputs& inputs, std::uint32_t context);

// The default proposal head's bytes (convert::planned_proposal_bytes) at `facts`' weights: the
// row's own head where its header was read, else the facts' head as it is (a head's format is
// the file's, not a share of the weights); 0 when the inputs plan none.
[[nodiscard]] std::uint64_t proposal_bytes_at(const PlanSourceFacts& facts,
                                              const DryRunInputs& inputs);
// That head whole: its bytes, the drafters it serves and the rows each reads.
[[nodiscard]] convert::PlannedProposal proposal_at(const PlanSourceFacts& facts,
                                                   const DryRunInputs& inputs);

// `inputs` for one quantization: its own subject when DryRunInputs::subject_of gives one.
[[nodiscard]] DryRunInputs inputs_for(const DryRunInputs& inputs, const QuantListing& quant);

// The rule's ask from the inputs: the context (automatic or pinned), the streams, the model's own.
[[nodiscard]] runtime::QuantAsk quant_ask_of(const DryRunInputs& inputs,
                                             std::uint32_t native_context);

// The card's memory as sold: the driver's total rounded up to whole GiB (23.99 GiB: 24).
[[nodiscard]] std::uint32_t card_gb(const runtime::PlanDeviceFacts& device) noexcept;

// A plan's reason as a code and its numbers (docs/reference/serving.md): "" (fits),
// shape_unknown, weights_too_big, smallest_plan_short, survival_only.
struct PlanReasonCode {
    std::string code;
    nlohmann::json params = nlohmann::json::object();
};

[[nodiscard]] PlanReasonCode plan_reason_code(const runtime::DryRunPlan& plan);

// What ninferno-ui's launch asks a server for (LaunchRequest: --max-context, --max-concurrency,
// --kv-dtype, --spec, --activations exact), as ninferno-serve's parser and engine_options_of turn
// those flags into Engine options and a speculation ask (a CPU test checks the two agree).
struct LaunchAsk {
    std::uint32_t max_context     = 0; // 0: automatic
    std::uint32_t max_concurrency = 1;
    std::string kv_dtype;      // "" (auto) or bf16 | int8 | fp8 | nvfp4 | k8v4
    std::string spec = "auto"; // auto | none | mtp | dflash | dflash2
    bool exact       = false;  // the exact preset: --activations exact with a BF16 KV cache
    // --activations: "" (automatic: the configuration choice's) or exact | fast | int8. The exact
    // preset takes exact whatever this says.
    std::string activations;
    // Whether the activations are pinned (the choice keeps them) rather than chosen.
    [[nodiscard]] bool activations_pinned() const noexcept { return exact || !activations.empty(); }
};

struct LaunchPlanOptions {
    EngineOptions options;
    SpeculationAsk ask;
};

[[nodiscard]] LaunchPlanOptions launch_options(const LaunchAsk& launch);

// Whether a launch of several requests under an automatic context takes a ceiling at `context`,
// what each of them holds of its own. `pool` is the plan without one, whose streams share its KV
// pool, `capped` the plan under it. The ceiling keeps what every request is promised (the first of
// quant_own_targets, 32,768 tokens): out of a pool one long request would take it from the others.
// Below that it promises the step `context` reaches. Where the pool holds as much for all of them
// at once (or as the plan under the ceiling, which may hold less beside a drafter), one may be
// longer too, and a ceiling would only refuse it (DECISIONS 187). It stays where the pool leaves no
// room for the drafter.
[[nodiscard]] bool launch_takes_ceiling(const PlannedSpeculation& pool,
                                        const PlannedSpeculation& capped, std::uint32_t context,
                                        const runtime::QuantAsk& ask);

struct QuantRow {
    QuantListing listing;
    runtime::QuantCandidate candidate;
    runtime::WeightBasis basis = runtime::WeightBasis::FileSize;
    bool converted             = false; // planned at a checkpoint's converted size
    std::uint64_t weight_bytes = 0;     // what the plan counts (the converted size when converted)
    std::uint64_t host_table_bytes = 0; // of them, a table a start keeps in RAM (row_host_table)
    std::optional<std::uint64_t> mtp_bytes; // its own NextN share (a tensor table), else the shape's
    std::string unsupported_code;       // "" | drafter_file | converted_size_unknown | above_8_bits
                                        // | nvfp4_card
    std::string why_unsupported;        // "" when supported
    PlannedSpeculation planned;         // empty plan when not planned
    runtime::QuantFit fit;
    // What a launch passes as --max-context: under an automatic context with several streams and
    // an own fit the streams would otherwise share, the own context; the asked one when pinned;
    // 0 (automatic) otherwise, and where the pool they share holds an own context shorter than
    // 32,768 tokens for each of them at once (one may then be longer, DECISIONS 187).
    std::uint32_t launch_context = 0;
    // The own context of each stream beside the drafter the pick's start keeps, where shorter than
    // what plain decode alone holds (choice::Choice::plain_context, DECISIONS 188); 0: not shorter.
    std::uint32_t drafter_context = 0;
    bool largest                  = false; // the rule's pick
    // The choice model's speed at the plan's storages (product/choice/choice.h): one stream of the
    // asked ones decoding at `estimate_depth` tokens in its window (a quarter of the asked context,
    // under Auto of its first step min(native, 32K); the same for every row, so the rows compare;
    // at least 512: an empty context flatters decode), the prefill, and the seconds of the request
    // mix (choice::request_seconds: a kRequestPrompt + kRequestAnswer request and, in the geometric
    // mean, a request_long_prompt + kRequestAnswer one; 0: the short one alone). Not set for a row
    // not planned.
    std::optional<choice::Speed> estimate;
    std::uint32_t estimate_depth = 0;
    // The drafter the estimate decodes with ("dflash:7"), "" when it counts none: plain decode,
    // or a drafter the plan serves whose gain no measurement gives (the choice's drafter axis).
    std::string estimate_drafter;
    double request_seconds       = 0;
    std::uint32_t request_long_prompt = 0;
    // The plan counts a default proposal head whose size its own header did not give (the
    // parsed header's head taken as this row's).
    bool proposal_head_assumed = false;
    // The model has a drafter nobody measured on this file, and its header was not read: nothing
    // tells what its rounds cost (plan_quants_read reads it where a larger pick decodes plainly).
    bool drafter_unread = false;
    // Whether the row's accuracy term may decide between quantizations (choice::quant_authority:
    // direct, transfer, estimate, unknown); the trade weighs the direct and transfer rows.
    choice::QualityAuthority quality_authority = choice::QualityAuthority::Unknown;
};

struct QuantPlan {
    runtime::QuantAsk ask;      // what the rule was asked
    std::vector<QuantRow> rows; // the listing's order (drafters and sidecars left out)
    std::optional<std::size_t> chosen;
    std::optional<runtime::QuantPick> pick;
    // "UD-Q6_K_XL: the largest that fits on this RTX 4090 (24 GB) at auto context (49,152 each)
    // x 1 stream" or why none (English, the CLI); `rule_code` and `rule_params` the same as data.
    std::string rule;
    std::string rule_code; // largest_fits | best_worth | none_fits | none_served
    // The worth picked the quantization within the rule's tier (product/choice: a GPU generation
    // that decides and the measured quantization curve); `largest` is then the rule's own pick.
    bool by_worth = false;
    std::optional<std::size_t> largest_index;
    // Under --spec auto, the rule's largest where it decodes plainly and a quantization of its tier
    // that drafts at the asked streams was picked instead (#1437), or one that keeps its drafter
    // where this one has no room for its own (runtime::drafting_stand_in); nullopt otherwise.
    std::optional<std::size_t> plain_largest_index;
    // The worth weighed the rows against a rule's pick with measured accuracy
    // (choice::QuantAxisPick weighs and not withheld): its verdict stands, whichever row it kept,
    // and the drafting step (#1437) does not run.
    bool worth_weighed = false;
    // What the worth weighed against the rule's largest, each at its own choice on the generation's
    // reference card (choice::Scored::decision_seconds, accuracy): the largest's time per request
    // over the pick's, and its KLD less the pick's (the trade lambda priced).
    struct Trade {
        double time_ratio = 0;
        double kld_delta  = 0;
    };
    std::optional<Trade> trade;
    // Where the worth would weigh the quantizations (#368): the supported rows whose accuracy is
    // an estimate, neither a measurement of their own files nor a transfer
    // (choice::quant_authority; they take no part in the trade), and whether the rule's own pick is
    // one of them (no trade then: the rule's largest stands).
    std::vector<std::string> quality_estimates;
    bool quality_withheld = false;
    nlohmann::json rule_params = nlohmann::json::object();
};

// Every listed quantization of a model whose shape `shape` is (any quantization's header: the
// shape does not depend on it), planned as `inputs` ask, and the rule's pick. A row above 8 bits
// per weight, a drafter or sidecar, and a format the engine does not serve are listed unsupported.
[[nodiscard]] QuantPlan plan_quants(const PlanSourceFacts& shape,
                                    const std::vector<QuantListing>& listing,
                                    const DryRunInputs& inputs);

// The bytes of the table a start of the row places in host memory (PlanModelFacts::
// host_table_bytes): its own header's, else for Qwen4's engram a split file's last part or as large
// as the smallest file's, for Gemma 4 E2B's and E4B's table its share of the file's elements.
[[nodiscard]] std::uint64_t row_host_table(const PlanSourceFacts& shape, const QuantRow& row);

// The facts a row is planned at: the shape at the row's bytes and basis, its own NextN share when
// its tensor table was read. One code for every plan of a row (the table, the pick, now).
[[nodiscard]] PlanSourceFacts row_facts(const PlanSourceFacts& shape, const QuantRow& row);

// plan_quants, with the chosen GGUF row priced by its own tensor table: read (`read_table`, the
// caller's header read of that quantization; nullopt when it cannot) when the listing has none,
// and the table planned again with it, until the chosen row has its own (a table can move the
// choice) or its read fails; then the row ranked next above it, still at its file size (header
// and padding counted: a row just over the line may fit by its tensors), is read once: when it
// does not become the pick, the rows above it (larger) are not read. Nothing chosen: the
// lowest-ranked row at its file size is read once. Under --spec auto a pick that decodes plainly
// stands against files whose drafting only their own tables price: those below it are read too,
// from the largest down, until one drafts and fits as the pick does (none lower than the pick may
// give up for a drafter, kPlanDraftingBitsDrop, unless the worth weighs the rows). One code for
// ninferno-serve --plan --no-load and ninferno-ui's /api/plan: the bytes a row shows are the ones
// its start reads.
// The reader returns nullopt when the read fails, an empty table (tensor_bytes 0) when the header
// was read but holds no whole table (a split file's part).
using ReadTensorTable = std::function<std::optional<GgufTensorTable>(const std::string& quant)>;
[[nodiscard]] QuantPlan plan_quants_read(const PlanSourceFacts& shape,
                                         std::vector<QuantListing>& listing,
                                         const DryRunInputs& inputs,
                                         const ReadTensorTable& read_table);

// The expert offload's price for the drafters of a start planned by `inputs`; nullopt without the
// offload or where nothing prices it.
[[nodiscard]] std::optional<std::pair<spec::OffloadPrice, spec::GpuKey>>
offload_price_of(const PlanSourceFacts& facts, const DryRunInputs& inputs);

// One model at its own weights.
[[nodiscard]] PlannedSpeculation plan_model(const PlanSourceFacts& facts,
                                            const DryRunInputs& inputs);

// Whether a quantization's row drafts at the asked streams (its planned speculation serves a
// drafter at a depth above zero there): what the automatic pick keeps under --spec auto (#1437)
// and what a start's cached quantization is held to.
[[nodiscard]] bool quant_row_drafts(const QuantRow& row);

// Whether a row decodes plainly at the asked streams only by what nobody measured: a preliminary
// resolution (a sibling's or the group's pair, this quantization unmeasured), drafting at depth 0
// or choosing plain decode, a drafter served at depth 0 under a placeholder load table (basis
// none), or no profile where the file's header was not read (QuantRow::drafter_unread). Its
// speculation is unknown, not off: it never moves the automatic pick to a smaller quantization
// (#1437). A drafter that does not fit beside the row's weights is off, whoever measured it.
[[nodiscard]] bool quant_row_plain_unknown(const QuantRow& row);

// The cached quantization a start without --quant keeps (other flags never download another file
// silently): the rule's among the cached ones that run at the ask (own or shared), and, where the
// pick passed a plain largest over for one that drafts (#1437), among those that draft before any
// that would decode plainly. nullptr: none cached runs here.
[[nodiscard]] const QuantRow*
cached_quant_to_keep(const QuantPlan& plan, const std::function<bool(const std::string&)>& cached);

// The rule's line ("<quant>: the largest that fits on this <device> (<N> GB) at <ctx> x <C>
// streams, ..."), and the line when nothing fits (what fits instead, from the smallest
// quantization's plan); fills plan.rule_code and plan.rule_params with the same as data.
[[nodiscard]] std::string quant_rule_line(QuantPlan& plan, const DryRunInputs& inputs);

// The cross-row ranking of the quantizations is the choice's (choice::choose_quants, #618 step 5):
// its pure parts under the names the plan's tests use.
using choice::bound_in_reach;
using choice::order_bounds;
using RowBound   = choice::RowBound;
using RankReason = choice::RankReason;
using RowRank    = choice::RowRank;

// A row served at its own choice, with the rule's view of it (its candidate: the rule's order).
struct RankedRow {
    std::size_t index     = 0;
    std::uint32_t context = 0;
    double worth          = 0; // the served configuration's
    double kld            = 0;
    double anchor_worth   = 0; // the best worth its choice settled around (#301): sets the top
    runtime::QuantCandidate candidate;
};

// choice::rank_rows over these rows, the rule's order read from their candidates
// (runtime::quant_ranks_above).
[[nodiscard]] RowRank rank_rows(const std::vector<RankedRow>& rows, double band);

// A plan of a model at given inputs: plan_model, or at a configuration choice's drafter.
using PlanAt = std::function<PlannedSpeculation(const DryRunInputs&)>;

// The longest context each of the inputs' streams holds on its own for a model at its weights
// (0: none): the served plan's when private, else the longest of the declared probe contexts
// (8K .. the model's own) whose plan at that pinned context (`plan_at`, plan_model when empty)
// keeps every stream's own, and the drafter `keeps` (None: whatever drafter it serves).
[[nodiscard]] std::uint32_t own_context_of(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                                           const PlannedSpeculation& served,
                                           const PlanAt& plan_at    = {},
                                           SpeculativeBackend keeps = SpeculativeBackend::None);

// Whether the streams share a pool the user pinned beside an automatic context (--kv-capacity): it
// is theirs whatever context each takes, so no shorter context makes room for a candidate and none
// is a stream's own (DECISIONS 188).
[[nodiscard]] bool shares_pinned_pool(const EngineOptions& options) noexcept;

// Whether every stream of `inputs` holds `context` of its own (the plan at that pinned context).
[[nodiscard]] bool holds_own_context(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                                     std::uint32_t context);

// JSON pieces of "ninferno-dry-plan/1" (docs/reference/serving.md, "The plan without the
// weights").
[[nodiscard]] nlohmann::json plan_json(const runtime::DryRunPlan& plan, bool ladder);
[[nodiscard]] nlohmann::json planned_json(const PlannedSpeculation& planned, bool ladder);
[[nodiscard]] nlohmann::json device_json(const runtime::PlanDeviceFacts& device,
                                         const runtime::DryRunPlan& plan);
[[nodiscard]] nlohmann::json model_json(const PlanSourceFacts& facts, const std::string& source,
                                        const std::string& kind);
[[nodiscard]] nlohmann::json ask_json(const EngineOptions& options, const SpeculationAsk& ask,
                                      bool kv_automatic);
[[nodiscard]] nlohmann::json quant_plan_json(const QuantPlan& plan);

// The whole document: `quants` empty for a single model (its plan alone).
[[nodiscard]] nlohmann::json dry_plan_document(const PlanSourceFacts& facts,
                                               const std::string& source, const std::string& kind,
                                               const DryRunInputs& inputs,
                                               const PlannedSpeculation& planned,
                                               const QuantPlan* quants);

// The same as text for a terminal: the quant table when there is one, the chosen plan's ladder
// with the rung marked, its speculation and the advice.
[[nodiscard]] std::string render_dry_plan_text(const PlanSourceFacts& facts,
                                               const std::string& source,
                                               const DryRunInputs& inputs,
                                               const PlannedSpeculation& planned,
                                               const QuantPlan* quants);

} // namespace ninferno::product
