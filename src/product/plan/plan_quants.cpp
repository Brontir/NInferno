#include "product/plan/plan_quants.h"

#include "product/plan/nvfp4_card.h"
#include "product/plan/plan_choice.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "convert/checks.h"
#include "convert/drafters.h"
#include "convert/fetch.h"
#include "convert/gguf.h"
#include "core/ascii.h"
#include "core/device_class.h"
#include "core/machine_facts.h"
#include "spec/engine_support.h"
#include "spec/pairs.h"
#include "spec/round_cost.h"

#include "product/activation_options.h"
#include "product/numeric_options.h"
#include "product/speculative_options.h"
#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <map>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <optional>
#include <set>
#include <sstream>
#include <variant>

namespace ninferno::product {

namespace {

using Json            = nlohmann::json;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::string grouped(std::uint64_t value) {
    std::string digits = std::to_string(value);
    for (int at = static_cast<int>(digits.size()) - 3; at > 0; at -= 3) {
        digits.insert(static_cast<std::size_t>(at), ",");
    }
    return digits;
}

std::string gib(std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof text, "%.2f GiB", static_cast<double>(bytes) / kGiB);
    return text;
}

// Rounded to a step (0.1, 0.01, ...): by the step's inverse, so 61.4 prints as 61.4.
double round_to(double x, double step) {
    const double inverse = std::round(1.0 / step);
    return inverse >= 1 ? std::round(x * inverse) / inverse : std::round(x / step) * step;
}

std::string context_text(const EngineOptions& options) {
    return options.max_context_automatic ? std::string("auto") : grouped(options.max_context);
}

std::string class_text(const runtime::PlanDeviceFacts& device) {
    return std::to_string(card_gb(device)) + " GB";
}

struct Unsupported {
    std::string code;
    std::string text;
};

// Why a listed quantization is not planned (an empty code when it is).
Unsupported unsupported(const QuantListing& q, double bits_per_weight,
                        const runtime::PlanDeviceFacts& device) {
    if (q.drafter) { return {"drafter_file", "a drafter or sidecar file, not a model"}; }
    if (q.table && !q.table->refused.empty()) { return {"unreadable", q.table->refused}; }
    if (q.format == "safetensors") {
        if (q.converted_bytes) { return {}; }
        return {"converted_size_unknown",
                "converted at start by its recipe: its size after conversion is planned at the "
                "start"};
    }
    if (q.bits > 8 || (q.bits == 0 && bits_per_weight > 9.0)) {
        return {"above_8_bits", "above 8 bits per weight: the engine serves 8 bits or fewer"};
    }
    // NVFP4 weights run on cards with FP4 tensor cores (compute capability 10.0 and up): a listing
    // whose label names NVFP4 (choice::label_formats).
    const std::optional<std::set<QType>> named = choice::label_formats(q.quant);
    if (named && named->count(QType::NVFP4) > 0 && !nvfp4_planned_on(device.compute_capability)) {
        return {"nvfp4_card", "NVFP4 weights need an RTX 50 / Blackwell card"};
    }
    return {};
}

// The probe contexts own_context_of tries, ascending (the model's own last).
std::vector<std::uint32_t> probe_contexts(std::uint32_t native) {
    std::vector<std::uint32_t> out;
    for (const std::uint32_t c : {8192U, 12288U, 16384U, 24576U, 32768U, 49152U, 65536U, 98304U,
                                  131072U, 196608U, 262144U, 393216U, 524288U, 786432U, 1048576U}) {
        if (c < native) { out.push_back(c); }
    }
    out.push_back(native);
    return out;
}

// The inputs at a pinned context (ninferno-serve --max-context X with these streams: an
// automatic pool with several, launch_options' rule).
DryRunInputs at_context(const DryRunInputs& inputs, std::uint32_t context) {
    DryRunInputs out                  = inputs;
    out.options.max_context           = context;
    out.options.max_context_automatic = false;
    // An automatic pool keeps what the user leaves free (--kv-auto-headroom-mib) at a probe too.
    if (out.options.max_concurrency <= 1) {
        out.options.kv_capacity = KvCapacityPolicy::explicit_capacity(context);
    } else if (inputs.options.kv_capacity.mode != KvCapacityMode::Automatic) {
        out.options.kv_capacity = KvCapacityPolicy::automatic();
    }
    return out;
}

bool own_plan(const runtime::DryRunPlan& plan) {
    const runtime::DryRunRung* chosen = plan.chosen();
    return chosen != nullptr && !chosen->rung.survival && plan.private_contexts();
}

std::string reserve_name(runtime::PlanReserve reserve) {
    return std::string(runtime::plan_reserve_name(reserve));
}

} // namespace

namespace {

// Each stream's part of the pool they share under an automatic context (no pool shared: as much as
// asked).
std::uint32_t part_of_pool(const PlannedSpeculation& planned, const runtime::QuantAsk& ask) {
    const runtime::DryRunRung* rung = planned.plan.chosen();
    if (!ask.automatic || ask.concurrency <= 1 || rung == nullptr || own_plan(planned.plan)) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    return static_cast<std::uint32_t>(rung->rung.kv_pages / ask.concurrency *
                                      runtime::kAutomaticContextGrain);
}

// A ceiling on a request that follows from the pool, not from a probed context, in whole Ki tokens.
constexpr std::uint32_t kCeilingGrain = 1024;

// The longest of the rule's steps (runtime::quant_own_targets) a context reaches; itself below
// them.
std::uint32_t step_reached(std::uint32_t context, const runtime::QuantAsk& ask) {
    for (const std::uint32_t step : runtime::quant_own_targets(ask)) {
        if (context >= step) { return step; }
    }
    return context;
}

} // namespace

namespace {

// Whether a start gives less than its row was ranked by for want of room: no drafter, or one kept
// beside a shorter step or over rougher storages.
bool concedes(const runtime::QuantFit& start, const runtime::QuantFit& row,
              const runtime::QuantAsk& ask) {
    if (start.drafter != runtime::QuantDrafter::Kept) {
        return start.drafter == runtime::QuantDrafter::NoRoom;
    }
    return step_reached(start.own_context, ask) < step_reached(row.own_context, ask) ||
           start.storages_kld > row.storages_kld + 1e-9;
}

} // namespace

bool launch_takes_ceiling(const PlannedSpeculation& pool, const PlannedSpeculation& capped,
                          std::uint32_t context, const runtime::QuantAsk& ask) {
    const std::uint32_t step = step_reached(context, ask);
    if (step == runtime::quant_own_targets(ask).front()) { return true; }
    const runtime::DryRunRung* shared = pool.plan.chosen();
    const runtime::DryRunRung* under  = capped.plan.chosen();
    if (shared == nullptr || shared->rung.survival) { return true; }
    const auto drafts = [](const PlannedSpeculation& p) {
        return p.speculation.engine.backend != SpeculativeBackend::None;
    };
    const std::uint64_t each = runtime::plan_context_pages(step);
    const std::uint64_t held = std::min<std::uint64_t>(
        each * ask.concurrency, under == nullptr ? 0U : under->rung.kv_pages);
    return shared->rung.kv_pages < held || (drafts(capped) && !drafts(pool));
}

LaunchPlanOptions launch_options(const LaunchAsk& launch) {
    LaunchPlanOptions out;
    EngineOptions& o          = out.options;
    o.max_context             = launch.max_context;
    o.max_context_automatic   = launch.max_context == 0;
    o.max_concurrency         = launch.max_concurrency == 0 ? 1U : launch.max_concurrency;
    o.max_pending_requests    = 16;
    o.pending_timeout_ms      = 600000;
    o.prefill_chunk           = 1024;
    o.prefill_chunk_automatic = true;
    o.kv_lease_window         = 4096;
    // ninferno-ui's launch: exact takes a BF16 KV cache unless one is named (make_launch).
    const std::string kv        = launch.kv_dtype == "auto" ? std::string() : launch.kv_dtype;
    o.kv_cache_automatic        = kv.empty() && !launch.exact;
    o.kv_cache                  = o.kv_cache_automatic ? KvCacheStorage::BFloat16
                                  : kv.empty()         ? KvCacheStorage::BFloat16
                                                       : parse_kv_dtype(kv);
    o.recurrent_state           = RecurrentStateStorage::FP32;
    o.recurrent_state_automatic = true;
    o.activations               = launch.exact                 ? ActivationMode::Exact
                                  : launch.activations.empty() ? kDefaultActivationMode
                                                               : parse_activation_mode(launch.activations);
    // ninferno-serve: an automatic context or several slots take an automatic pool, one slot at
    // an explicit context exactly its tokens.
    o.kv_capacity                       = o.max_context_automatic || o.max_concurrency > 1
                                              ? KvCapacityPolicy::automatic()
                                              : KvCapacityPolicy::explicit_capacity(o.max_context);
    o.context_cache                     = ContextCacheOptions{};
    o.context_cache.host_tier_automatic = true;
    SpeculationAsk& ask                 = out.ask;
    if (launch.spec.empty() || launch.spec == "auto") {
        ask.automatic = true;
        // A launch passes no --spec-select: the server decides per request by the profile.
        ask.per_request_from_profile = true;
    } else {
        ask.automatic          = false;
        ask.given.backend      = parse_speculative_backend(launch.spec);
        ask.depth_from_profile = ask.given.backend != SpeculativeBackend::None;
    }
    o.speculative = ask.given;
    return out;
}

DryRunInputs inputs_for(const DryRunInputs& inputs, const QuantListing& quant) {
    DryRunInputs out = inputs;
    out.proposal_row_head_bytes = quant.head_bytes;
    if (inputs.subject_of) {
        if (const SpeculationSubject* own = inputs.subject_of(quant)) { out.subject = own; }
    }
    return out;
}

convert::PlannedProposal proposal_at(const PlanSourceFacts& facts, const DryRunInputs& inputs) {
    const auto& m = facts.model;
    if (!inputs.proposal_planned) { return {}; }
    // What the passes read: without a table that stays in host memory (Qwen4's per-layer token
    // embeddings, 11.5 GB of a file of 28.7), of which a token takes a row. With it the verify
    // looked heavier than it is, and the head was planned at 147,456 rows where the converter
    // keeps 81,920.
    const std::uint64_t read_bytes = m.weight_bytes - std::min(m.host_table_bytes, m.weight_bytes);
    // The quantization's own MTP layers (its subject's components: a repository's quantizations
    // differ), their bytes where the facts count them, else one decoder layer's share of the
    // weights without the head and the embedding table (a checkpoint keeping mtp.* inside its
    // shards, a split GGUF's header): an MTP layer is one decoder layer and its projection.
    const bool mtp = inputs.subject != nullptr ? inputs.subject->components.contains("mtp")
                                               : facts.shape.builtin_mtp;
    double mtp_bytes = 0;
    if (mtp && m.mtp_bytes != 0) {
        mtp_bytes = static_cast<double>(m.mtp_bytes);
    } else if (mtp && facts.shape.num_hidden_layers != 0) {
        // One decoder layer and the MTP layer's own input projection (eh_proj: [H, 2H]) at the
        // weights' bits (Codex on #192: the projection is the MTP pass's, not a layer's share).
        const double trunk = static_cast<double>(
            read_bytes > 2 * m.head_bytes ? read_bytes - 2 * m.head_bytes : read_bytes);
        const double hidden     = static_cast<double>(m.hidden);
        const double projection =
            2 * hidden * hidden * m.bits_per_weight(static_cast<double>(read_bytes)) / 8;
        mtp_bytes = trunk / static_cast<double>(facts.shape.num_hidden_layers) + projection;
    }
    // A MoE MTP layer's routed experts are read as its one row routes them (the converter's
    // default_proposal: moe_read_fraction of the MTP pass at 1 row; Codex on #192), their share
    // of the layer the model's routed share. The published MTP tensors are the converted ones:
    // keep_published keeps every GGUF block matrix as published (the recipe's Q8 table decodes
    // them, convert.cpp), so the facts' bytes are the stored bytes.
    // What the layers store stays out of the target's pass (Codex on #192); only the price of a
    // pass is the routed read.
    double mtp_read = mtp_bytes;
    const bool by_params = facts.shape.routed_expert_params > 0 && m.params > 0;
    if (mtp_bytes > 0 && facts.shape.experts > 0 && facts.shape.experts_per_token > 0 &&
        ((m.mtp_routed_expert_bytes != 0 && m.mtp_bytes != 0) || by_params)) {
        const double routed =
            by_params ? std::min(1.0, facts.shape.routed_expert_params / m.params) : 0.0;
        spec::PassFacts pass;
        // The MTP layers' routed banks as stored where the table counts them (Codex on #199: a
        // mixed-quant model's experts are not their parameter share of the bytes).
        pass.expert_bytes = m.mtp_routed_expert_bytes != 0 && m.mtp_bytes != 0
                                ? std::min(mtp_bytes, static_cast<double>(m.mtp_routed_expert_bytes))
                                : mtp_bytes * routed;
        pass.bytes        = mtp_bytes - pass.expert_bytes;
        pass.experts      = facts.shape.experts;
        pass.experts_used = facts.shape.experts_per_token;
        mtp_read          = pass.bytes + pass.expert_bytes * spec::moe_read_fraction(pass, 1);
    }
    if (inputs.proposal_drafter.bytes <= 0 && mtp_bytes <= 0) { return {}; }
    const double head = static_cast<double>(
        inputs.proposal_row_head_bytes != 0 ? inputs.proposal_row_head_bytes : m.head_bytes);
    // The target's verify pass as the converter prices it (Codex on #199): its weights less the
    // MTP layers and an untied token embedding (the header's, else the vocabulary's rows at the
    // weights' bytes per parameter), a MoE's routed experts apart (the model's routed share).
    std::optional<spec::PassFacts> target;
    {
        double embedding = static_cast<double>(m.embedding_bytes);
        if (embedding == 0 && !facts.shape.tied_embeddings && m.params > 0) {
            // At the bits of the weights the passes read: neither the parameters nor the bytes
            // here count a table in host memory.
            embedding = static_cast<double>(m.vocab) * static_cast<double>(m.hidden) *
                        m.bits_per_weight(static_cast<double>(read_bytes)) / 8;
        }
        const double stored = static_cast<double>(read_bytes) - mtp_bytes - embedding;
        const bool routed   = facts.shape.experts > 0 && facts.shape.experts_per_token > 0 &&
                            (m.routed_expert_bytes != 0 || by_params);
        if (stored > 0 && (embedding > 0 || routed)) {
            spec::PassFacts pass;
            if (routed) {
                pass.expert_bytes =
                    m.routed_expert_bytes != 0
                        ? std::min(stored, static_cast<double>(m.routed_expert_bytes))
                        : stored * std::min(1.0, facts.shape.routed_expert_params / m.params);
                pass.experts      = facts.shape.experts;
                pass.experts_used = facts.shape.experts_per_token;
            }
            pass.bytes = stored - pass.expert_bytes;
            target     = pass;
        }
    }
    return convert::planned_proposal(
        head, static_cast<double>(read_bytes), mtp_bytes, inputs.proposal_drafter, m.vocab,
        m.hidden, facts.shape.experts > 0, mtp_read, target ? &*target : nullptr);
}

std::uint64_t proposal_bytes_at(const PlanSourceFacts& facts, const DryRunInputs& inputs) {
    return proposal_at(facts, inputs).bytes;
}

// The expert offload's price for the drafters of a start planned by `inputs`; nullopt without the
// offload or where nothing prices it.
std::optional<std::pair<spec::OffloadPrice, spec::GpuKey>>
offload_price_of(const PlanSourceFacts& facts, const DryRunInputs& inputs) {
    const EngineOptions& options = inputs.options;
    if (options.expert_offload == ExpertOffload::Off || inputs.subject == nullptr ||
        !inputs.ask.automatic) {
        return std::nullopt;
    }
    OffloadStart start;
    start.speculation = [&](const SpeculationSubject& drafting) {
        const auto served = served_speculation(drafting, inputs.ask.thinking,
                                               per_request_of(inputs.ask, &drafting));
        return served ? with_given_settings(served->engine, inputs.ask.given) : inputs.ask.given;
    };
    start.cache_mib = [&](const SpeculativeOptions& speculative) {
        if (options.expert_offload != ExpertOffload::Auto) { return options.expert_cache_mib; }
        EngineOptions planned = options;
        planned.speculative   = speculative;
        runtime::PlanModelFacts model = facts.model;
        attach_drafter(model, inputs.subject, speculative, inputs.drafter_bytes,
                       inputs.drafter_state);
        const auto plan = runtime::dry_run_plan(model, inputs.device, planned);
        if (!plan.expert_cache_mib) { throw std::runtime_error("no routed experts to offload"); }
        return *plan.expert_cache_mib;
    };
    start.other_drafters = true;
    start.model_type     = facts.model.model_type;
    // A board that is not in this machine: its link at all sixteen lanes.
    const PcieLink link =
        inputs.device.cuda_device >= 0
            ? query_pcie_link(inputs.device.cuda_device)
            : PcieLink{
                  static_cast<unsigned>(runtime::plan_device_class(inputs.device).facts.pcie_gen),
                  16};
    start.link_bytes_per_s = pcie_copy_bytes_per_s(link);
    start.streams = static_cast<std::int32_t>(std::max<std::uint32_t>(options.max_concurrency, 1));
    const auto price = offload_price(*inputs.subject, start);
    if (!price) { return std::nullopt; }
    return std::pair{*price, inputs.gpu};
}

PlannedSpeculation plan_model(const PlanSourceFacts& facts, const DryRunInputs& inputs) {
    // The default proposal head is part of the converted target's weights, loaded only under a
    // drafter it serves (dry_run_plan's proposal_bytes rule).
    PlanSourceFacts at = facts;
    if (const auto proposal = proposal_at(facts, inputs); proposal.bytes != 0) {
        at.model.weight_bytes += proposal.bytes;
        at.model.proposal_bytes += proposal.bytes;
        at.model.proposal_serves_mtp     = proposal.rows.of("mtp") != 0;
        at.model.proposal_serves_dflash  = proposal.rows.of("dflash") != 0;
        at.model.proposal_serves_dflash2 = proposal.rows.of("dflash2") != 0;
        // Each row and its id take the same bytes: a drafter's own rows their share.
        std::uint64_t rows = 0;
        for (const auto& [mode, asked] : proposal.rows.rows) { rows = std::max(rows, asked); }
        const auto share = [&](std::string_view mode) {
            return rows != 0 ? proposal.bytes / rows * proposal.rows.of(mode) : 0;
        };
        at.model.proposal_mtp_bytes    = share("mtp");
        at.model.proposal_dflash_bytes = share("dflash");
    }
    at.model.drafter_geometry         = inputs.drafter_geometry;
    const SpeculationSubject* subject = inputs.subject;
    std::optional<SpeculationSubject> bounded;
    if (subject != nullptr) {
        bounded = subject_by_memory(*subject, at.model, inputs.device, inputs.options, inputs.ask,
                                    inputs.drafter_bytes, inputs.drafter_state);
        if (bounded) { subject = &*bounded; }
    }
    // Under the expert offload the start speculates by a profile with the misses in it.
    std::optional<SpeculationSubject> priced;
    if (const auto offload = offload_price_of(at, inputs)) {
        priced = *subject;
        (void)price_offload(*priced, offload->first, offload->second);
        subject = &*priced;
    }
    return plan_with_speculation(at, inputs.device, inputs.options, subject, inputs.ask,
                                 inputs.drafter_bytes, inputs.drafter_state);
}

runtime::QuantAsk quant_ask_of(const DryRunInputs& inputs, std::uint32_t native_context) {
    // An automatic context under --max-context-cap: the targets never pass the cap.
    const bool automatic = inputs.options.max_context_automatic;
    std::uint32_t native = native_context;
    if (automatic && inputs.options.max_context != 0) {
        native =
            native == 0 ? inputs.options.max_context : std::min(native, inputs.options.max_context);
    }
    return runtime::QuantAsk{.automatic   = automatic,
                             .context     = automatic ? 0U : inputs.options.max_context,
                             .concurrency = std::max(1U, inputs.options.max_concurrency),
                             .native      = native,
                             .exact       = inputs.options.activations == ActivationMode::Exact};
}

std::uint32_t card_gb(const runtime::PlanDeviceFacts& device) noexcept {
    constexpr std::uint64_t kOne = std::uint64_t{1} << 30;
    return static_cast<std::uint32_t>((device.total_bytes + kOne - 1) / kOne);
}

PlanReasonCode plan_reason_code(const runtime::DryRunPlan& plan) {
    PlanReasonCode out;
    if (!plan.refused_code.empty()) {
        out.code = plan.refused_code;
        if (plan.refused_code == "host_ram_short") {
            out.params = {{"host_bytes", plan.host_table_bytes},
                          {"pin_limit_bytes", plan.host_pin_limit.value_or(0)}};
        }
        return out;
    }
    if (!plan.planned) {
        out.code = "shape_unknown";
        return out;
    }
    if (const runtime::DryRunRung* chosen = plan.chosen()) {
        if (chosen->rung.survival) {
            out.code   = "survival_only";
            out.params = {{"context", chosen->rung.max_context},
                          {"reserve_bytes", plan.axes.class_reserve}};
        }
        return out;
    }
    if (plan.weight_bytes >= plan.free_bytes) {
        out.code   = "weights_too_big";
        out.params = {{"weights_bytes", plan.weight_bytes}, {"free_bytes", plan.free_bytes}};
        return out;
    }
    const std::uint64_t needed = plan.ladder.empty() ? 0 : plan.ladder.back().needed;
    out.code                   = "smallest_plan_short";
    out.params                 = {
        {"weights_bytes", plan.weight_bytes},
        {"needed_bytes", needed},
        {"free_after_weights_bytes", plan.free_after_weights},
        {"short_bytes", needed > plan.free_after_weights ? needed - plan.free_after_weights : 0},
        {"context", plan.ladder.empty() ? 0U : plan.ladder.back().rung.max_context},
        {"concurrency", plan.axes.concurrency}};
    return out;
}

namespace {

// A GGUF drafter file beside the target's quantizations: the largest listed drafter file whose
// name holds the declared one.
std::uint64_t gguf_drafter_bytes(const spec::DrafterDecl& d,
                                 const std::vector<QuantListing>& listing) {
    std::uint64_t bytes = 0;
    for (const QuantListing& q : listing) {
        if (q.drafter && ascii_lower(q.quant).find(ascii_lower(d.gguf)) != std::string::npos) {
            bytes = std::max(bytes, q.bytes);
        }
    }
    return bytes;
}

// A restricted head (restrict_head) replaces the GGUF file's embedding table with proposal_rows
// rows gathered to BF16, read from the file's metadata (its repository named; the target's own is
// not known here). Where the metadata cannot be read, the file's size stands.
std::uint64_t gguf_restricted_bytes(const spec::DrafterDecl& d, std::uint64_t bytes,
                                    const convert::FetchOptions& fetch) {
    if (!d.proposal_rows || !bytes || d.repo.empty() || !convert::resolve_ranking(d.ranking, {})) {
        return bytes;
    }
    try {
        auto ask = fetch;
        ask.include.clear();
        ask.quant    = d.gguf;
        ask.revision = d.revision;
        // Read as gguf_head_config does: 16 MiB, four times more while truncated.
        std::optional<convert::GgufFile> file;
        for (std::uint64_t want = 16ULL << 20; !file; want *= 4) {
            const auto head = convert::fetch_gguf_head(d.repo, ask, want);
            try {
                file =
                    convert::parse_gguf_head(reinterpret_cast<const std::byte*>(head.bytes.data()),
                                             head.bytes.size(), head.size, head.path);
            } catch (const convert::GgufTruncated&) {
                if (head.bytes.size() >= head.size || want >= (256ULL << 20)) { throw; }
            }
        }
        for (const auto& t : file->tensors) {
            if (t.name != "token_embd.weight" || t.ne.size() != 2) { continue; }
            if (t.ne[1] > d.proposal_rows) {
                bytes -= std::min(bytes, t.bytes);
                bytes += d.proposal_rows * t.ne[0] * 2;
            }
        }
    } catch (const std::exception&) {}
    return bytes;
}

// A drafter repository as published at its declared revision.
struct PublishedDrafter {
    std::uint64_t bytes = 0; // its largest quantization that is no drafter file
    // Published already encoded (a GGUF, a label under 16 bits, a quantization_config):
    // quantize_drafter keeps its matrices as they are, so its size stands.
    bool encoded = false;
    std::optional<nlohmann::json> config; // read only where a step below needs it
    // The head table's bits as published: BF16, or an encoding's own bits when its
    // quantization_config says them (0: unknown, the published size stands).
    std::uint64_t head_bits = 16;
};

PublishedDrafter published_drafter(const spec::DrafterDecl& /*d*/, const std::string& spec,
                                   const convert::FetchOptions& fetch, bool read_config) {
    PublishedDrafter out;
    try {
        for (const auto& q : convert::list_quants(spec, fetch).quants) {
            if (!q.drafter && q.bytes > out.bytes) {
                out.bytes   = q.bytes;
                out.encoded = q.format != "safetensors" || (q.bits > 0 && q.bits < 16);
            }
        }
    } catch (const std::exception&) {}
    if (read_config) {
        try {
            out.config = convert::fetch_config(spec, fetch);
        } catch (const std::exception&) {}
    }
    if (out.config && out.config->contains("quantization_config")) { out.encoded = true; }
    out.head_bits = out.encoded ? 0 : 16;
    if (out.config && out.config->contains("quantization_config") &&
        (*out.config)["quantization_config"].is_object()) {
        out.head_bits = (*out.config)["quantization_config"].value("bits", std::uint64_t{0});
    }
    return out;
}

// A restricted head (gemma4.cpp restrict_head) keeps proposal_rows rows of the published
// [vocab, H] embedding table the assistant's head is read from, also when the other matrices stay
// as published. The gathered rows are decoded to BF16 (an encoding is not kept through the
// gather). Only when the conversion finds the ranking (resolve_ranking, as attach_drafters):
// without it the full head is converted. The repository the start names is not known here; the
// installed and built-in rankings are what a start finds without one. Returns whether the head
// keeps proposal_rows rows.
bool restrict_published_head(const spec::DrafterDecl& d, PublishedDrafter& published) {
    if (!d.proposal_rows || !published.config || !published.head_bits ||
        !convert::resolve_ranking(d.ranking, {})) {
        return false;
    }
    const nlohmann::json& config = *published.config;
    const nlohmann::json& text = config.contains("text_config") && config["text_config"].is_object()
                                     ? config["text_config"]
                                     : config;
    const auto vocab           = text.value("vocab_size", std::uint64_t{0});
    const auto hidden          = text.value("hidden_size", std::uint64_t{0});
    if (vocab <= d.proposal_rows) { return false; }
    published.bytes -= std::min(published.bytes, vocab * hidden * published.head_bits / 8);
    published.bytes += d.proposal_rows * hidden * 2;
    return true;
}

// A separate DFlash drafter keeps its feature projection [H, taps x H] in BF16 (convert.cpp
// quantize_drafter); the rest takes the kind's quantization. Without its config its encoding and
// the projection's size are unknown: the published size stands.
// The quantization a separate drafter is converted to: its declared quant, else the one its
// recipe names (dflash_q8: Q8 projections, a DFlash2 drafter of a dense target, #1617). Without
// one the published BF16 bytes stand, which overprices a Q8 drafter about twice and made a 24 GB
// start take a larger quantization without room for it (#1617).
std::string declared_drafter_quant(const spec::DrafterDecl& d) {
    if (!d.quant.empty()) { return d.quant; }
    if (d.recipe == "dflash_q8") { return "q8"; }
    return {};
}

std::uint64_t separate_drafter_bytes(const spec::DrafterDecl& d, std::string_view target_model_type,
                                     const PublishedDrafter& published, bool dflash,
                                     std::string_view declared_quant) {
    std::uint64_t kept = 0;
    if (dflash) {
        const nlohmann::json& config = *published.config;
        const auto hidden            = config.value("hidden_size", std::uint64_t{0});
        // Muse's config carries the taps at the top level, z-lab's under dflash_config
        // (gemma4.cpp block_dflash_config).
        const nlohmann::json& fields =
            config.contains("dflash_config") ? config["dflash_config"] : config;
        const auto taps = fields.value("target_layer_ids", nlohmann::json::array()).size();
        kept            = std::min<std::uint64_t>(published.bytes, 2 * hidden * hidden * taps);
    }
    return kept + convert::companion_drafter_bytes(target_model_type, d.kind, declared_quant,
                                                   published.bytes - kept);
}

// A Gemma 4 assistant's pass (#302): its published text_config's widths (the converter's
// assistant_config reads the same), its head's rows, and the formats its conversion may store a
// projection in: the declared quantization's (convert::drafter_quant_formats) and BF16, the
// published values it keeps for what it does not quantize. Several declared assistants: the widest
// of each dimension, every format. A field of another type is not read.
void widen_assistant_geometry(const spec::DrafterDecl& d, const nlohmann::json& text,
                              bool restricted,
                              std::optional<runtime::PlanDrafterGeometry>& assistant) {
    try {
        runtime::PlanDrafterGeometry g;
        g.hidden       = text.value("hidden_size", std::uint32_t{0});
        g.intermediate = text.value("intermediate_size", std::uint32_t{0});
        g.head_rows    = restricted ? static_cast<std::uint32_t>(d.proposal_rows)
                                    : text.value("vocab_size", std::uint32_t{0});
        // The recipe's own Q8 (gemma4_assistant_q8) quantizes without --drafter-quant.
        std::set<std::string> formats{std::string(artifact::format_name(QType::BF16))};
        std::vector<QType> written = convert::drafter_quant_formats(d.quant);
        if (d.recipe == "gemma4_assistant_q8") { written.push_back(QType::Q8_G32_FP16); }
        for (const QType q : written) { formats.insert(std::string(artifact::format_name(q))); }
        if (assistant) {
            g.hidden       = std::max(g.hidden, assistant->hidden);
            g.intermediate = std::max(g.intermediate, assistant->intermediate);
            g.head_rows    = std::max(g.head_rows, assistant->head_rows);
            formats.insert(assistant->projection_formats.begin(),
                           assistant->projection_formats.end());
        }
        g.projection_formats.assign(formats.begin(), formats.end());
        g.head_formats = g.projection_formats;
        assistant      = std::move(g);
    } catch (const std::exception&) {}
}

// The file of the subject's drafter `name` where it is converted here (a separate artifact, not a
// component of the target).
std::optional<std::filesystem::path> converted_drafter(const SpeculationSubject& subject,
                                                       const std::string& name) {
    if (!subject.resolved) { return std::nullopt; }
    const auto it = subject.resolved->drafters.find(name);
    std::error_code gone;
    if (it == subject.resolved->drafters.end() ||
        !std::filesystem::is_regular_file(it->second, gone)) {
        return std::nullopt;
    }
    return it->second;
}

} // namespace

AttachedDrafterMemory
attached_drafter_memory(const SpeculationSubject& subject, const std::vector<QuantListing>& listing,
                        std::string_view target_model_type, std::uint32_t target_hidden,
                        const convert::FetchOptions* fetch) {
    AttachedDrafterMemory out;
    // A Qwen target (Qwen 3.5 and Qwen4: the families whose Engine drafts through the ranked
    // proposal head) takes the default proposal head where it has MTP layers or a DFlash or DFlash2
    // companion (convert::default_proposal), priced per quantization (proposal_bytes_at).
    out.proposal_planned = spec::engine_support(target_model_type).proposal_head;
    for (const spec::DrafterDecl& d : subject.attached_drafters) {
        // One converted here is counted from its file, the one the plan names.
        if (const auto file = converted_drafter(subject, d.name)) {
            const AttachedDrafterMemory own = supplied_drafter_memory(*file, target_hidden);
            out.bytes                       = std::max(out.bytes, own.bytes);
            if (!out.state) { out.state = own.state; }
            if (!out.assistant) { out.assistant = own.assistant; }
            continue;
        }
        std::uint64_t bytes = 0;
        if (!d.gguf.empty()) {
            bytes = gguf_drafter_bytes(d, listing);
            // A drafter file in another repository than the target's (Meta's GGUF DFlash2
            // drafter of an unsloth Muse Glimmer 1.5): its own repository's listing prices it.
            // Unpriced, the plan fitted a 1.8 GB drafter in nothing and the 16 GB start gave
            // its context to it (110,208 planned, 8,192 served).
            if (bytes == 0 && fetch != nullptr && !d.repo.empty()) {
                try {
                    const std::string spec = d.repo + (d.revision.empty() ? "" : "@" + d.revision);
                    for (const auto& q : convert::list_quants(spec, *fetch).quants) {
                        if (q.drafter &&
                            ascii_lower(q.quant).find(ascii_lower(d.gguf)) != std::string::npos) {
                            bytes = std::max(bytes, q.bytes);
                        }
                    }
                } catch (const std::exception&) {}
            }
            if (fetch != nullptr) { bytes = gguf_restricted_bytes(d, bytes, *fetch); }
            // Its state by the file's header, as another drafter's by its config.json. Estimated
            // instead, Glimmer 1.5's gave eight requests on 16 GB twice the context a start has.
            if (!out.state && fetch != nullptr && !d.repo.empty() &&
                (d.kind == "dflash" || d.kind == "dflash2")) {
                try {
                    auto ask = *fetch;
                    ask.include.clear();
                    ask.quant       = d.gguf;
                    ask.revision    = d.revision;
                    const auto head = convert::fetch_gguf_header(d.repo, ask);
                    out.state       = plan_drafter_state_of_config(
                        convert::gguf_drafter_config(head.file, head.path), target_hidden);
                } catch (const std::exception&) {} // the estimate stands
            }
        } else if (!d.repo.empty() && fetch != nullptr) {
            const std::string spec = d.repo + (d.revision.empty() ? "" : "@" + d.revision);
            const bool dflash      = d.kind == "dflash" || d.kind == "dflash2";
            const bool assistant   = d.kind == "gemma4_assistant";
            PublishedDrafter published =
                published_drafter(d, spec, *fetch,
                                  dflash || assistant || d.proposal_rows ||
                                      (d.component.empty() && !d.quant.empty()));
            const bool restricted = restrict_published_head(d, published);
            bytes                 = published.bytes;
            if (!d.component.empty()) {
                const std::uint64_t tables =
                    d.kind == "dflash2" && published.config
                        ? convert::dflash2_codebook_bytes(*published.config)
                        : 0;
                bytes = convert::companion_drafter_bytes(target_model_type, d.kind, d.quant, bytes,
                                                         tables);
                // A Qwen target converted with a DFlash or DFlash2 companion takes the proposal
                // head the converter's default_proposal chooses: priced per quantization from that
                // row's weights (proposal_bytes_at), so here only what the companion's pass reads.
                if (out.proposal_planned && dflash) {
                    out.proposal_drafter = {static_cast<double>(bytes - std::min(bytes, tables)),
                                            d.kind};
                }
            } else if (const std::string declared = declared_drafter_quant(d);
                       !declared.empty() && published.config && !published.encoded) {
                bytes = separate_drafter_bytes(d, target_model_type, published, dflash, declared);
            }
            if (!out.state && dflash && published.config) {
                out.state = plan_drafter_state_of_config(*published.config, target_hidden);
            }
            // A published encoding is kept as it is: its geometry is not read here.
            if (assistant && published.config && !published.encoded &&
                published.config->contains("text_config") &&
                (*published.config)["text_config"].is_object()) {
                widen_assistant_geometry(d, (*published.config)["text_config"], restricted,
                                         out.assistant);
            }
        }
        out.bytes = std::max(out.bytes, bytes);
    }
    return out;
}

namespace {

// A converted Gemma 4 assistant's geometry from its text component's config, the keys its loader
// reads (gemma4::parse_drafter_config: hidden_size, intermediate_size, head_rows or vocab_size;
// read here, the product does not link the model layer), and its bound formats: each projection
// the pass runs (gemma4/load_mtp.cpp: the pre and post projections, a layer's query, output, gate,
// up and down) and the head's. nullopt for another drafter or a field not a count.
std::optional<runtime::PlanDrafterGeometry> assistant_geometry(const artifact::Directory& dir) {
    const auto text = dir.components.find("text");
    if (text == dir.components.end() ||
        text->second.config.value("model_type", std::string()) != "gemma4_assistant") {
        return std::nullopt;
    }
    runtime::PlanDrafterGeometry out;
    try {
        const nlohmann::json& c = text->second.config;
        out.hidden       = c.value("hidden_size", std::uint32_t{0});
        out.intermediate = c.value("intermediate_size", std::uint32_t{0});
        out.head_rows    = c.contains("head_rows") ? c.value("head_rows", std::uint32_t{0})
                                                   : c.value("vocab_size", std::uint32_t{0});
    } catch (const std::exception&) {
        return std::nullopt;
    }
    std::set<std::string> projections, heads;
    const auto projection = [](std::string_view name) {
        if (name == "text/pre_projection" || name == "text/post_projection") { return true; }
        if (!name.starts_with("text/layers/")) { return false; }
        for (const std::string_view role :
             {"/attention/query", "/attention/output", "/mlp/gate", "/mlp/up", "/mlp/down"}) {
            if (name.ends_with(role)) { return true; }
        }
        return false;
    };
    for (const auto& [name, binding] : dir.bindings) {
        const bool head = name == "text/output_head";
        if (!head && !projection(name)) { continue; }
        for (const auto& piece : binding.parts) {
            if (piece.object.index >= dir.objects.size()) { continue; }
            const auto* tensor = std::get_if<artifact::TensorObject>(&dir.objects[piece.object.index]);
            if (tensor == nullptr) { continue; }
            (head ? heads : projections).insert(tensor->format);
        }
    }
    out.head_formats.assign(heads.begin(), heads.end());
    out.projection_formats.assign(projections.begin(), projections.end());
    return out;
}

} // namespace

AttachedDrafterMemory supplied_drafter_memory(const std::filesystem::path& artifact,
                                              std::uint32_t target_hidden) {
    const artifact::Reader reader(artifact);
    const auto& dir = reader.directory();
    AttachedDrafterMemory out;
    for (const auto& object : dir.objects) {
        if (const auto* tensor = std::get_if<artifact::TensorObject>(&object)) {
            out.bytes += tensor->bytes;
        }
    }
    for (const auto& [name, component] : dir.components) {
        if (!out.state) { out.state = plan_drafter_state_of_config(component.config, target_hidden); }
    }
    out.assistant = assistant_geometry(dir);
    return out;
}

AttachedDrafterMemory resolved_drafter_memory(const SpeculationSubject& subject,
                                              std::uint32_t target_hidden) {
    AttachedDrafterMemory out;
    if (!subject.resolved) { return out; }
    for (const auto& [name, where] : subject.resolved->drafters) {
        const auto file = converted_drafter(subject, name);
        if (!file) { continue; } // a component of the target's artifact
        AttachedDrafterMemory own = supplied_drafter_memory(*file, target_hidden);
        if (own.bytes > out.bytes) { out = std::move(own); }
    }
    return out;
}

std::optional<std::uint64_t> checkpoint_converted_bytes(const Json& config, std::uint64_t bytes) {
    const Json& text       = config.contains("text_config") && config["text_config"].is_object()
                                 ? config["text_config"]
                                 : config;
    const std::string type = text.value("model_type", config.value("model_type", std::string()));
    const bool qwen        = type.rfind("qwen3_5", 0) == 0 || type.rfind("qwen3_6", 0) == 0;
    const bool moe         = text.contains("num_experts") && !text["num_experts"].is_null();
    // An encoded checkpoint (a quantization_config) runs as published by the recipes that keep it.
    if (!qwen || !moe || config.contains("quantization_config")) { return bytes; }
    // qwen3_6_35b_a3b: routed experts gate/up Q4, down Q5 (Q6 on three layers), the rest Q8; a
    // group of 32 weights carries a BF16 scale: Q4 4.5, Q5 5.5, Q8 8.5 bits per weight.
    const double layers  = text.value("num_hidden_layers", 0.0);
    const double experts = text.value("num_experts", 0.0);
    const double hidden  = text.value("hidden_size", 0.0);
    const double inter   = text.value("moe_intermediate_size", 0.0);
    const double params  = static_cast<double>(bytes) / 2.0; // BF16
    const double routed  = layers * experts * 3.0 * hidden * inter;
    if (routed <= 0 || routed >= params) { return std::nullopt; }
    const double bits = routed * (2.0 * 4.5 + 5.5) / 3.0 + (params - routed) * 8.5;
    return static_cast<std::uint64_t>(bits / 8.0);
}

std::uint32_t own_context_of(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                             const PlannedSpeculation& served, const PlanAt& plan_at,
                             SpeculativeBackend keeps) {
    const runtime::DryRunPlan& plan = served.plan;
    if (!plan.planned) { return 0; }
    if (own_plan(plan)) { return plan.chosen()->rung.max_context; }
    // One stream under an automatic context starts as planned here (no launch context caps it):
    // a probe at a pinned context takes an explicit capacity, which keeps no class reserve, so it
    // would call own a context the start serves on a survival rung without the reserve.
    if (!inputs.options.max_context_automatic || inputs.options.max_concurrency <= 1) { return 0; }
    // The streams share a pool the user pinned, whatever context each takes: none is their own.
    if (shares_pinned_pool(inputs.options)) { return 0; }
    // An automatic context: the longest pinned context that keeps every stream's own (the plan
    // is monotone in the context: a shorter one fits whenever a longer one does).
    const runtime::ScopedPlanProbe probe;
    const std::vector<std::uint32_t> probes = probe_contexts(facts.model.native_context);
    std::size_t lo = 0, hi = probes.size(); // [lo, hi): the first not own
    std::uint32_t best = 0;
    while (lo < hi) {
        const std::size_t mid            = lo + (hi - lo) / 2;
        const DryRunInputs pinned        = at_context(inputs, probes[mid]);
        const PlannedSpeculation planned = plan_at ? plan_at(pinned) : plan_model(facts, pinned);
        if (own_plan(planned.plan) &&
            (keeps == SpeculativeBackend::None || planned.speculation.engine.backend == keeps)) {
            best = planned.plan.chosen()->rung.max_context;
            lo   = mid + 1;
        } else {
            hi = mid;
        }
    }
    return best;
}

bool shares_pinned_pool(const EngineOptions& options) noexcept {
    return options.max_context_automatic && options.kv_capacity.mode == KvCapacityMode::Explicit;
}

bool holds_own_context(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                       std::uint32_t context) {
    const runtime::ScopedPlanProbe probe;
    return own_plan(plan_model(facts, at_context(inputs, context)).plan);
}

RowRank rank_rows(const std::vector<RankedRow>& rows, double band) {
    std::vector<choice::ServedRow> served;
    served.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const RankedRow& r = rows[i];
        served.push_back({i, r.context, r.worth, r.kld, r.anchor_worth});
    }
    return choice::rank_rows(served, band, [&](std::size_t a, std::size_t b) {
        return runtime::quant_ranks_above(rows[a].candidate, rows[b].candidate);
    });
}

bool quant_row_drafts(const QuantRow& row) {
    return row.candidate.supported &&
           row.planned.speculation.engine.backend != SpeculativeBackend::None &&
           row.planned.speculation.depth_at_concurrency > 0;
}

bool quant_row_plain_unknown(const QuantRow& row) {
    const SpeculationReport& s = row.planned.speculation;
    if (!row.candidate.supported || quant_row_drafts(row)) { return false; }
    // Its drafter does not fit beside these weights, nor any the start would fall back to, or it
    // leaves the KV pool too little and gives way (product::pool_rule).
    const bool no_room = s.engine.backend == SpeculativeBackend::None &&
                         std::any_of(s.fallbacks.begin(), s.fallbacks.end(), [](const auto& at) {
                             return (at.step == "profile" && at.tried && !at.fits) ||
                                    (at.step == "pool_plain" && at.served);
                         });
    if (no_room) { return false; }
    if (row.drafter_unread) { return true; }
    // A preliminary resolution (a sibling's or the group's pair, this quantization unmeasured),
    // whether it drafts at depth 0 or its choice is plain decode.
    if (s.basis == "preliminary") { return true; }
    // A drafter served at depth 0 by a placeholder load table (set_unpriced_load: basis none).
    return s.engine.backend != SpeculativeBackend::None && s.load_basis == "none";
}

const QuantRow* cached_quant_to_keep(const QuantPlan& plan,
                                     const std::function<bool(const std::string&)>& cached) {
    const auto largest_of = [&](bool drafting) -> const QuantRow* {
        std::vector<runtime::QuantCandidate> candidates;
        std::vector<runtime::QuantFit> fits;
        for (const QuantRow& r : plan.rows) {
            const bool runs = r.fit.state == runtime::QuantFitState::Own ||
                              r.fit.state == runtime::QuantFitState::Shared;
            candidates.push_back(r.candidate);
            fits.push_back(runs && cached(r.listing.quant) && (!drafting || quant_row_drafts(r))
                               ? r.fit
                               : runtime::QuantFit{});
        }
        const auto pick = runtime::largest_fitting_quant(candidates, fits, plan.ask);
        return pick ? &plan.rows[pick->index] : nullptr;
    };
    const QuantRow* drafting = plan.plain_largest_index ? largest_of(true) : nullptr;
    return drafting != nullptr ? drafting : largest_of(false);
}

namespace {

// Each row's choice at its weights (choose_at_weights at the rule's tier), made once for each way
// of asking its own context. A row's depends on no other row, so plan_quants_read keeps them from
// one plan of the table to the next and forgets the row whose table it has read.
class RowChoices {
public:
    // `row`: the table's row at `index`.
    const std::optional<ServedChoice>& of(const PlanSourceFacts& shape, const DryRunInputs& inputs,
                                          std::size_t index, const QuantRow& row,
                                          OwnContext memory) {
        const auto [it, first] = kept_.try_emplace({index, memory});
        if (first) {
            it->second = choose_at_weights(row_facts(shape, row), inputs_for(inputs, row.listing),
                                           inputs.pins, row.listing.quant, memory, true);
        }
        return it->second;
    }

    void forget(std::size_t index) {
        std::erase_if(kept_, [&](const auto& entry) { return entry.first.first == index; });
    }

private:
    std::map<std::pair<std::size_t, OwnContext>, std::optional<ServedChoice>> kept_;
};

// Whether a start of the subject has a drafter to choose: one attached, or its own MTP layers.
bool has_drafter(const SpeculationSubject& subject) {
    return !subject.attached_drafters.empty() ||
           std::any_of(subject.components.begin(), subject.components.end(),
                       [](const auto& kind) { return spec::drafter_kind_mode(kind).has_value(); });
}

QuantPlan plan_rows(const PlanSourceFacts& shape, const std::vector<QuantListing>& listing,
                    const DryRunInputs& inputs, RowChoices& choices) {
    // Every row's choice, speculation steps and own-context probes lay out many rungs alike: one
    // memo of their arenas (#1505).
    const runtime::ScopedPlanWorkspaceMemo memo;
    QuantPlan out;
    out.ask                     = quant_ask_of(inputs, shape.model.native_context);
    const runtime::QuantAsk ask = out.ask;
    std::vector<runtime::QuantCandidate> candidates;
    std::vector<runtime::QuantFit> fits;
    // The speed of a typical request at the storages a row's plan serves with (the row's
    // estimate: shown, and redone when the launch's context changes).
    const auto estimate_row = [&](QuantRow& row, const std::optional<StartAxes>& row_axes) {
        row.estimate_drafter.clear();
        // The speed of a typical request at the storages this row's plan serves with.
        const PlanSourceFacts facts = row_facts(shape, row);
        choice::ModelFacts model     = choice_model_of(facts);
        with_moe_routes(model, facts, inputs.device);
        with_prefill_routes(model, inputs.device);
        const choice::CardFacts card = choice_card_of(inputs.gpu);
        // The quantization as the choice prices it (product::quant_option_of: one rule for a
        // hub row, the CLI's plan and a start's artifact).
        const choice::QuantOption q = quant_option_of(facts, row.listing.quant);
        choice::Candidate c;
        c.kv          = row.planned.plan.kv_cache;
        c.state       = row.planned.plan.recurrent;
        c.ring        = row_axes && row_axes->ring ? *row_axes->ring : inputs.options.sliding_kv_cache;
        c.activations = row_axes && row_axes->activations ? *row_axes->activations
                                                          : inputs.options.activations;
        if (row_axes && row_axes->chunk) { c.chunk = *row_axes->chunk; }
        // The drafter this row's plan serves, at the gain the choice weighs it with: the
        // row's speed is of what the row would run.
        const SpeculativeBackend served = row.planned.speculation.engine.backend;
        if (const DryRunInputs own = inputs_for(inputs, row.listing);
            served != SpeculativeBackend::None && own.subject != nullptr) {
            const DrafterAxis axis = drafter_axis(*own.subject, own.ask);
            for (std::size_t i = 0; i < axis.served.size(); ++i) {
                if (axis.served[i].engine.backend == served) {
                    model.drafters       = axis.options;
                    c.drafter            = i + 1;
                    // Only a measured gain is counted (speed_of); the estimate names it.
                    if (axis.options[i].measured) { row.estimate_drafter = axis.options[i].label; }
                    break;
                }
            }
        }
        choice::Task task;
        task.concurrency    = std::max<std::uint32_t>(inputs.options.max_concurrency, 1);
        const std::uint32_t context =
            ask.context != 0 ? ask.context : runtime::quant_own_targets(ask).front();
        task.contexts           = {context};
        row.request_long_prompt = task.long_prompt();
        row.estimate_depth = std::max<std::uint32_t>(512, context / 4);
        row.estimate = choice::speed_of(model, card, q, c, task.concurrency, row.estimate_depth,
                                        task.prompt);
        row.request_seconds = choice::request_seconds(model, card, q, c, task);
    };
    // A row's plan and fit at the choice a start of it serves, the ceiling its launch passes and
    // its estimate.
    const auto plan_row = [&](QuantRow& row, const std::optional<ServedChoice>& served) {
        const PlanSourceFacts facts = row_facts(shape, row);
        const DryRunInputs own      = inputs_for(inputs, row.listing);
        const PlanAt served_plan    = [&](const DryRunInputs& asked) {
            if (!served) { return plan_model(facts, asked); }
            const DryRunInputs at      = inputs_at_choice(asked, *served, inputs.pins);
            PlannedSpeculation planned = plan_model(facts, at);
            return plan_at_choice(facts, at, *served, inputs.pins, std::move(planned));
        };
        row.planned                      = served_plan(own);
        std::uint32_t each               = own_context_of(facts, own, row.planned, served_plan);
        const SpeculativeBackend drafter = row.planned.speculation.engine.backend;
        const std::uint32_t part         = part_of_pool(row.planned, ask);
        const std::uint32_t first        = runtime::quant_own_targets(ask).front();
        // What plain decode would hold in the place of the drafter the start keeps is promised to
        // nobody (DECISIONS 223): each request has its part of the pool, or the longer step a
        // ceiling gives each beside the same drafter.
        if (drafter != SpeculativeBackend::None && part < each) {
            const bool longer = step_reached(part, ask) < step_reached(each, ask);
            each              = std::max(part < first ? part : part / kCeilingGrain * kCeilingGrain,
                            longer ? own_context_of(facts, own, row.planned, served_plan, drafter)
                                                : 0U);
        }
        // Below the first step the pool gives as much to all at once without a ceiling.
        if (part < std::min(each, first) && step_reached(part, ask) >= step_reached(each, ask)) {
            each = part;
        }
        row.fit         = runtime::quant_fit_of(row.planned.plan, each, ask);
        row.fit.drafter = served && served->choice.drafterless ? runtime::QuantDrafter::NoRoom
                          : quant_row_drafts(row)              ? runtime::QuantDrafter::Kept
                                                               : runtime::QuantDrafter::None;
        if (served && served->choice.chosen) {
            const choice::Accuracy& a = served->choice.scored[*served->choice.chosen].accuracy;
            row.fit.for_room          = served->choice.for_room;
            row.fit.kld               = a.kld;
            row.fit.storages_kld      = a.kld;
            for (const choice::Term& term : a.terms) {
                if (term.axis == choice::Axis::Quant) { row.fit.storages_kld -= term.kld; }
            }
        }
        row.launch_context = ask.automatic ? 0U : ask.context;
        if (ask.automatic && ask.concurrency > 1 && row.fit.state == runtime::QuantFitState::Own &&
            !own_plan(row.planned.plan)) {
            // The plan the launch serves under that cap (the one the row shows: the ladder,
            // the speculation, fits_now), not the uncapped pool the streams would share.
            PlannedSpeculation capped = served_plan(under_context_cap(own, row.fit.own_context));
            if (launch_takes_ceiling(row.planned, capped, row.fit.own_context, ask)) {
                row.launch_context = row.fit.own_context;
                row.planned        = std::move(capped);
            }
        }
        const std::string& basis = row.planned.speculation.basis;
        row.drafter_unread       = row.listing.format == "gguf" && !row.listing.table &&
                             (basis == "none" || basis == "preliminary") &&
                             own.subject != nullptr && has_drafter(*own.subject);
        if (row.planned.plan.planned) {
            estimate_row(row,
                         served ? std::optional(start_axes(*served, inputs.pins)) : std::nullopt);
        }
    };
    for (const QuantListing& q : listing) {
        if (q.drafter) { continue; }
        QuantRow row;
        row.listing      = q;
        row.converted    = q.format == "safetensors" && q.converted_bytes.has_value();
        row.weight_bytes = q.converted_bytes.value_or(q.bytes);
        row.basis        = q.format == "ninferno" ? runtime::WeightBasis::Artifact
                                                  : runtime::WeightBasis::FileSize;
        // A GGUF whose header was read: its tensors, as its start uploads them.
        if (q.format == "gguf" && q.table && q.table->tensor_bytes > 0) {
            row.weight_bytes = q.table->tensor_bytes;
            row.basis        = q.table->basis;
            row.mtp_bytes    = q.table->mtp_bytes;
        }
        // One size source per quantization: the shape's own file keeps the header's tensor
        // bytes; every other the listed file sizes.
        if (!row.converted && !row.mtp_bytes && shape.model.weight_bytes == q.bytes &&
            shape.model.weight_basis != runtime::WeightBasis::Unknown) {
            row.basis = shape.model.weight_basis;
        }
        row.proposal_head_assumed = q.head_bytes == 0 && inputs.proposal_planned &&
                                    proposal_bytes_at(row_facts(shape, row), inputs_for(inputs, q)) != 0;
        row.candidate.label      = q.quant;
        row.candidate.bytes      = row.weight_bytes;
        row.candidate.label_bits = q.bits;
        // The bits of the target alone (an artifact table's own drafter and a host table left out,
        // as the choice's quant_option_of prices it).
        row.host_table_bytes = row_host_table(shape, row);
        const std::uint64_t aside =
            (row.mtp_bytes && q.table ? q.table->own_drafter_bytes : 0) + row.host_table_bytes;
        row.candidate.bits_per_weight = shape.model.bits_per_weight(
            static_cast<double>(row.weight_bytes - std::min(aside, row.weight_bytes)));
        const Unsupported why   = unsupported(q, row.candidate.bits_per_weight, inputs.device);
        row.unsupported_code    = why.code;
        row.why_unsupported     = why.text;
        row.candidate.supported = why.code.empty();
        // The configuration choice a start of this quantization serves, and every plan of the row
        // at its storages and (--spec auto) its drafter (plan_at_choice), the probes of its own
        // context among them: as the plan of that quantization named shows it.
        std::optional<ServedChoice> served;
        if (row.candidate.supported &&
            (inputs.pins.activations || inputs.pins.kv || !inputs.ask.automatic)) {
            // A pin the model does not run (--activations, --kv-dtype, an explicit --spec): the
            // start refuses it; the row's plan says so (refused, not a fit at a setting that never
            // runs).
            const PlanSourceFacts facts = row_facts(shape, row);
            if (const PinRefusal refusal = pin_refusal(facts, inputs); !refusal.code.empty()) {
                row.candidate.supported = false;
                row.unsupported_code    = refusal.code;
                row.why_unsupported     = refusal.why;
                row.planned             = plan_model(facts, inputs_for(inputs, q));
                refuse_unrun_pins(facts, inputs, row.planned);
            }
        }
        if (row.candidate.supported) {
            // The row's tier as before DECISIONS 116: a drafter only the start admits (below the
            // floor quality, one stream's plan) does not move the row; the row chosen is planned
            // at the start's choice below.
            served = choices.of(shape, inputs, out.rows.size(), row, OwnContext::Exact);
        }
        if (row.candidate.supported) {
            plan_row(row, served);
        } else {
            row.fit.state = row.unsupported_code == "converted_size_unknown"
                                ? runtime::QuantFitState::Unknown
                                : runtime::QuantFitState::Unsupported;
        }
        candidates.push_back(row.candidate);
        fits.push_back(row.fit);
        out.rows.push_back(std::move(row));
    }
    out.pick = runtime::largest_fitting_quant(candidates, fits, ask);
    // Each row's accuracy authority (choice::quant_authority), kept for the plan JSON
    // (`quality_authority`, #618 step 11).
    const choice::ModelFacts quality_model = choice_model_of(shape);
    for (QuantRow& row : out.rows) {
        row.quality_authority = choice::quant_authority(
            quality_model, quant_option_of(row_facts(shape, row), row.listing.quant));
    }
    // A GPU generation that decides weighs the quantizations by worth within the rule's tier, each
    // row at its own choice (product/plan/plan_choice.h), a tie to the rule's order: the choice's
    // quantization axis decides (choice::choose_quants, #618 step 5: whether it weighs at all, the
    // authority and measured-class gates, the bound order, the band, the KLD, the rule's order).
    // This hands it the rows' facts and their choices at their weights, and reports; the plans,
    // and the launch's cap below, stay here. Elsewhere the rule's largest stands.
    if (out.pick) {
        const ChoicePins& pins = inputs.pins;
        // The axis asks the stepped choice of a row it serves; the trade below asks it of the
        // largest again.
        const auto served_at = [&](std::size_t i,
                                   bool steps) -> const std::optional<ServedChoice>& {
            return choices.of(shape, inputs, i, out.rows[i],
                              steps ? OwnContext::Steps : OwnContext::Unbounded);
        };
        choice::QuantAxis axis;
        axis.rows.reserve(out.rows.size());
        for (std::size_t i = 0; i < out.rows.size(); ++i) {
            const QuantRow& row = out.rows[i];
            choice::QuantAxisRow a;
            a.quant     = quant_option_of(row_facts(shape, row), row.listing.quant);
            a.supported = row.candidate.supported;
            a.rule_bits = row.candidate.bits_per_weight; // what the choice reads
            a.on_tier   = row.candidate.supported &&
                        out.pick->below_floor == runtime::below_quality_floor(row.candidate);
            a.choose_at = [&served_at, i](bool steps) -> std::optional<choice::Choice> {
                const auto& at = served_at(i, steps);
                if (!at) { return std::nullopt; }
                return at->choice;
            };
            axis.rows.push_back(std::move(a));
        }
        axis.rule_pick          = out.pick->index;
        axis.rule_pick_own_tier = runtime::own_tier(out.pick->tier);
        axis.target_context     = out.pick->target_context;
        axis.ranks_above    = [&](std::size_t a, std::size_t b) {
            return runtime::quant_ranks_above(out.rows[a].candidate, out.rows[b].candidate);
        };
        const choice::QuantAxisPick ranking =
            choice::choose_quants(quality_model, choice_card_of(inputs.gpu), axis);
        for (const std::size_t i : ranking.estimates) {
            out.quality_estimates.push_back(out.rows[i].listing.quant);
        }
        out.quality_withheld                  = ranking.withheld;
        out.worth_weighed                     = ranking.weighs && !ranking.withheld;
        const std::optional<std::size_t> best = ranking.row;
        const std::uint32_t best_context      = ranking.context;
        const choice::Scored best_scored      = ranking.scored;
        if (best && *best != out.pick->index) {
            // The largest at its own choice: what the trade was against.
            if (const auto& at = served_at(out.pick->index, true);
                at && at->choice.chosen && best_scored.decision_seconds > 0) {
                const choice::Scored& l = at->choice.scored[*at->choice.chosen];
                out.trade = QuantPlan::Trade{.time_ratio = l.decision_seconds / best_scored.decision_seconds,
                                             .kld_delta  = l.accuracy.kld - best_scored.accuracy.kld};
            }
            out.largest_index = out.pick->index;
            out.pick->index   = *best;
            out.by_worth      = true;
            // The launch keeps the own context per stream the row's choice reached (several
            // streams under an automatic context: never a pool they silently share), as the rule's
            // pick does: its preliminary plan was made at the family's defaults.
            QuantRow& row = out.rows[*best];
            // A plan that already gives each stream its own context needs no ceiling (one would
            // only lower it); otherwise the row's plan is the one under the ceiling the launch
            // passes, so that the plan shown, its now view and the start agree.
            // One stream: the row's plan takes the longest context that fits, which may leave out
            // the drafter its worth was scored with (an 8 GB card: Q5_K_S with mtp at 32K, plain at
            // 64K); the launch then keeps the context the worth was scored at, as the owner's order
            // has it (the wanted context, then the drafter).
            const bool shared_pool  = ask.concurrency > 1 && !own_plan(row.planned.plan);
            const bool drafter_lost = ask.concurrency == 1 && best_scored.drafter != "plain" &&
                                      row.planned.speculation.engine.backend == SpeculativeBackend::None;
            bool capped_here = false;
            if (ask.automatic && best_context != 0 && row.launch_context != best_context &&
                (shared_pool || drafter_lost)) {
                const PlanSourceFacts facts = row_facts(shape, row);
                const DryRunInputs own      = inputs_for(inputs, row.listing);
                const auto& served    = choices.of(shape, inputs, *best, row, OwnContext::Exact);
                const auto planned_at = [&](const DryRunInputs& asked) {
                    if (!served) { return plan_model(facts, asked); }
                    const DryRunInputs at = inputs_at_choice(asked, *served, pins);
                    return plan_at_choice(facts, at, *served, pins, plan_model(facts, at));
                };
                PlannedSpeculation capped = planned_at(under_context_cap(own, best_context));
                // Several streams keep the pool where a ceiling promises nothing; one stream capped
                // for its drafter keeps the cap only where the drafter returns.
                std::optional<PlannedSpeculation> pool;
                if (shared_pool) {
                    pool        = planned_at(own);
                    capped_here = launch_takes_ceiling(*pool, capped, best_context, ask);
                } else {
                    capped_here = capped.speculation.engine.backend != SpeculativeBackend::None;
                }
                if (capped_here || pool) {
                    row.launch_context = capped_here ? best_context : 0;
                    row.planned        = capped_here ? std::move(capped) : std::move(*pool);
                    if (row.planned.plan.planned) {
                        estimate_row(row, served ? start_axes(*served, pins)
                                                 : std::optional<StartAxes>());
                    }
                }
            }
            row.fit.state       = runtime::QuantFitState::Own;
            row.fit.own_context = capped_here ? best_context : std::max(row.fit.own_context, best_context);
        }
    }
    // Speculation by default (#1437, DECISIONS 113): under --spec auto, where the rule's largest
    // decodes plainly at the asked streams while a quantization of its tier drafts there, and the
    // worth gave no verdict (on a generation that decides it weighs every row at its own choice,
    // drafter and all, and its verdict stands whichever row it kept), the pick is the largest of
    // those that draft. The largest plain one stands where none drafts; where the largest that
    // does is more than kPlanDraftingBitsDrop bits per weight below (measured, both known, bits
    // above Q8_0's counted as Q8_0's: kPlanDraftingBitsSaturation); and where a row on the way
    // down is plain only by an unmeasured bound (quant_row_plain_unknown: its speculation is
    // unknown, not off). Neither a tier nor the target context is given up for
    // a drafter (no shared pool, no shorter context each, no floor quality, no desktop reserve).
    if (out.pick && !out.by_worth && !out.worth_weighed && inputs.ask.automatic &&
        !quant_row_drafts(out.rows[out.pick->index])) {
        std::vector<runtime::QuantFit> drafting = fits;
        for (std::size_t i = 0; i < drafting.size(); ++i) {
            if (!quant_row_drafts(out.rows[i]) && !quant_row_plain_unknown(out.rows[i])) {
                drafting[i].state = runtime::QuantFitState::No;
            }
        }
        const auto drafted = runtime::largest_fitting_quant(candidates, drafting, ask);
        if (drafted && quant_row_drafts(out.rows[drafted->index]) &&
            drafted->tier == out.pick->tier &&
            drafted->target_context >= out.pick->target_context &&
            runtime::within_drafting_drop(candidates[out.pick->index],
                                          candidates[drafted->index])) {
            out.plain_largest_index = out.pick->index;
            out.pick                = drafted;
        }
    }
    // The pick planned at the choice its start makes: at an explicit context that choice may admit
    // a drafter on a rung the rule's tiers do not count (below the floor quality, or one stream's
    // plan: DECISIONS 116), under an automatic one a drafter that holds a shorter step than plain
    // decode does (DECISIONS 188).
    const auto started = [&](std::size_t i) -> std::optional<QuantRow> {
        QuantRow row      = out.rows[i];
        const auto served = choose_at_weights(
            row_facts(shape, row), inputs_for(inputs, row.listing), inputs.pins, row.listing.quant);
        if (!served) { return std::nullopt; }
        plan_row(row, served);
        return row;
    };
    std::optional<QuantRow> start;
    if (out.pick && inputs.ask.automatic) { start = started(out.pick->index); }
    // Under Auto's own steps, where that start has no room for its drafter, or only beside a
    // shorter step or for a rougher KV cache, a file within a step of it that keeps its own beside
    // more stands in (DECISIONS 216, runtime::drafting_stand_in), each judged as its own start
    // serves it.
    if (start && ask.automatic && concedes(start->fit, out.rows[out.pick->index].fit, ask)) {
        const std::size_t first = out.pick->index;
        std::map<std::size_t, QuantRow> starts;
        std::vector<runtime::QuantFit> at_start(out.rows.size());
        at_start[first] = start->fit;
        for (std::size_t i = 0; i < out.rows.size(); ++i) {
            const bool runs = fits[i].state == runtime::QuantFitState::Own ||
                              fits[i].state == runtime::QuantFitState::Shared;
            if (i == first || !runs ||
                !runtime::within_drafting_step(candidates[first], candidates[i])) {
                continue;
            }
            if (auto row = started(i)) {
                at_start[i] = row->fit;
                starts.emplace(i, std::move(*row));
            }
        }
        const auto kept = runtime::drafting_stand_in(candidates, at_start, first, ask);
        if (kept && kept->index != first) {
            out.rows[first].fit   = start->fit;
            start                 = std::move(starts.at(kept->index));
            out.rows[kept->index] = *start;
            // A smaller file given up needs no word: the pick is the largest there is.
            out.plain_largest_index.reset();
            if (runtime::quant_ranks_above(candidates[first], candidates[kept->index])) {
                out.plain_largest_index = first;
            }
            out.pick     = kept;
            out.by_worth = false;
            out.largest_index.reset();
            out.trade.reset();
        }
    }
    if (out.pick) {
        out.chosen                        = out.pick->index;
        out.rows[out.pick->index].largest = true;
    }
    // The row chosen keeps its tier; the plan shown, and the ceiling the launch passes, are the
    // start's.
    if (start) {
        QuantRow& row   = out.rows[*out.chosen];
        const auto same = [](const PlannedSpeculation& a, const PlannedSpeculation& b) {
            return a.speculation.engine.backend == b.speculation.engine.backend &&
                   a.speculation.engine.draft_tokens == b.speculation.engine.draft_tokens;
        };
        if (!same(start->planned, row.planned)) {
            // What the drafter it starts with leaves each stream of the row's own context.
            const std::uint32_t beside =
                std::min(std::max(start->fit.own_context, start->launch_context),
                         part_of_pool(start->planned, ask));
            if (start->planned.speculation.engine.backend != SpeculativeBackend::None &&
                beside < row.fit.own_context) {
                start->drafter_context = beside;
            }
            start->fit     = row.fit;
            start->largest = row.largest;
            row            = std::move(*start);
        }
    }
    out.rule = quant_rule_line(out, inputs);
    return out;
}

} // namespace

QuantPlan plan_quants(const PlanSourceFacts& shape, const std::vector<QuantListing>& listing,
                      const DryRunInputs& inputs) {
    RowChoices choices;
    return plan_rows(shape, listing, inputs, choices);
}


namespace {

// The worth's trade in words: "Q8_0: 26 % more time per request for 0.0030 less KLD; lambda 25:
// 0.001 KLD is worth 2.5 % of a request's time".
std::string trade_words(const std::optional<QuantPlan::Trade>& trade) {
    if (!trade) { return ""; }
    std::ostringstream out;
    out << std::fixed << std::setprecision(0) << ": " << std::abs(trade->time_ratio - 1) * 100 << " % "
        << (trade->time_ratio >= 1 ? "more" : "less") << " time per request for " << std::setprecision(4)
        << std::abs(trade->kld_delta) << (trade->kld_delta <= 0 ? " less" : " more") << " KLD; lambda "
        << std::setprecision(0) << choice::kAccuracyWeight << ": 0.001 KLD is worth " << std::setprecision(1)
        << choice::kAccuracyWeight * 0.1 << " % of a request's time";
    return out.str();
}

// The largest quantization the rule passed over for the pick's longer pool, where the streams share
// one or the desktop's reserve is given up (nullptr: none).
const QuantRow* passed_over(const QuantPlan& plan) {
    const QuantRow& picked = plan.rows[plan.pick->index];
    const QuantRow* out    = nullptr;
    for (const QuantRow& r : plan.rows) {
        if (r.candidate.supported && r.fit.state == picked.fit.state &&
            r.fit.context < plan.pick->target_context &&
            runtime::quant_ranks_above(r.candidate, (out ? out : &picked)->candidate)) {
            out = &r;
        }
    }
    return out;
}

// The larger quantization the pick was taken for (plain_largest_index): why it decodes plainly and
// how much slower that is, both by the rows' estimates; in words, and in the rule's `params`. ""
// without one.
std::string plain_largest_words(const QuantPlan& plan, Json& params) {
    if (!plan.plain_largest_index) { return ""; }
    const QuantRow& picked = plan.rows[plan.pick->index];
    const QuantRow& larger = plan.rows[*plan.plain_largest_index];
    const bool no_room     = larger.fit.drafter == runtime::QuantDrafter::NoRoom;
    // Its start keeps a drafter (concedes()): beside less for each request, or a rougher KV cache.
    const bool kept    = larger.fit.drafter == runtime::QuantDrafter::Kept;
    const bool shorter = step_reached(larger.fit.own_context, plan.ask) <
                         step_reached(picked.fit.own_context, plan.ask);
    params["plain_largest"] = larger.listing.quant;
    params["plain_no_room"] = no_room;
    if (kept) { params["plain_each"] = shorter ? larger.fit.own_context : 0U; }
    std::ostringstream out;
    out << (no_room || kept ? "the larger " : "") << larger.listing.quant;
    if (kept && shorter) {
        out << " leaves each request " << grouped(larger.fit.own_context)
            << " tokens beside its drafter";
    } else if (kept) {
        out << " needs a rougher KV cache beside its drafter";
    } else {
        out << (no_room ? " has no room for its drafter" : " would decode plainly");
    }
    if (!kept && picked.estimate && larger.estimate && !picked.estimate_drafter.empty() &&
        larger.estimate_drafter.empty() && larger.estimate->decode_per_stream > 0) {
        const double slower =
            picked.estimate->decode_per_stream / larger.estimate->decode_per_stream;
        if (slower >= 1.05) {
            params["plain_times_slower"] = round_to(slower, 0.1);
            out << ", about " << std::fixed << std::setprecision(1) << slower << " times slower";
        }
    }
    return out.str();
}

} // namespace

std::string quant_rule_line(QuantPlan& plan, const DryRunInputs& inputs) {
    const std::uint32_t streams = std::max(1U, inputs.options.max_concurrency);
    const std::string stream_text =
        std::to_string(streams) + (streams == 1 ? " stream" : " streams");
    const std::string where = "this " + inputs.device.name + " (" + class_text(inputs.device) + ")";
    const bool automatic    = inputs.options.max_context_automatic;
    // "auto context", "auto context (at most 49,152)" under --max-context-cap, or the pinned one.
    const std::string context_words =
        !automatic ? grouped(inputs.options.max_context)
        : inputs.options.max_context != 0
            ? "auto context (at most " + grouped(inputs.options.max_context) + ")"
            : std::string("auto context");
    QuantPlan& mutable_plan = plan;
    Json& params            = mutable_plan.rule_params;
    params                  = {{"concurrency", streams},
                               {"card_gb", card_gb(inputs.device)},
                               {"automatic", automatic},
                               {"context", automatic ? 0U : inputs.options.max_context},
                               {"context_cap", automatic ? inputs.options.max_context : 0U}};
    if (plan.pick) {
        const QuantRow& row         = plan.rows[plan.pick->index];
        const runtime::QuantPick& k = *plan.pick;
        const std::uint32_t context = row.launch_context != 0    ? row.launch_context
                                      : row.fit.own_context != 0 ? row.fit.own_context
                                                                 : row.fit.context;
        mutable_plan.rule_code      = plan.by_worth              ? "best_worth"
                                      : plan.plain_largest_index ? "largest_drafting"
                                                                 : "largest_fits";
        params["quant"]             = row.listing.quant;
        const std::string plain_largest = plain_largest_words(plan, params);
        if (plan.by_worth && plan.largest_index) {
            params["largest"] = plan.rows[*plan.largest_index].listing.quant;
            if (plan.trade) {
                params["time_ratio"]      = round_to(plan.trade->time_ratio, 0.001);
                params["kld_delta"]       = round_to(plan.trade->kld_delta, 0.0001);
                params["accuracy_weight"] = choice::kAccuracyWeight;
            }
        }
        if (!plan.quality_estimates.empty() || plan.quality_withheld) {
            params["quality_estimates"] = plan.quality_estimates;
            params["quality_withheld"]  = plan.quality_withheld;
        }
        params["tier"]              = std::string(runtime::quant_pick_tier_name(k.tier));
        params["planned_context"]   = context;
        params["below_floor"]       = k.below_floor;
        params["low_quality"]       = k.low_quality;
        std::string line =
            row.listing.quant +
            (plan.by_worth && plan.largest_index
                 ? ": the best balance of speed and accuracy (the largest that fits is " +
                       plan.rows[*plan.largest_index].listing.quant + trade_words(plan.trade) +
                       ") on "
             : plan.plain_largest_index
                 ? ": the largest that fits with speculation (" + plain_largest + ") on "
                 : ": the largest that fits on ") +
            where + " at " + context_words + " × " + stream_text;
        switch (k.tier) {
        case runtime::QuantPickTier::Own:
        case runtime::QuantPickTier::OwnStepped:
        case runtime::QuantPickTier::OwnBelowFloor:
            if (automatic && streams > 1 && row.launch_context == 0 &&
                !own_plan(row.planned.plan) && row.planned.plan.chosen() != nullptr) {
                // No ceiling (launch_takes_ceiling): the pool holds that for all, and one may be
                // longer.
                const std::uint32_t longest = row.planned.plan.chosen()->rung.max_context;
                const bool shorter          = row.drafter_context != 0;
                const std::uint32_t each    = shorter ? row.drafter_context : context;
                line += ", " + grouped(each) + " for each stream at once, up to " +
                        grouped(longest) + " for one";
                params["planned_context"] = each;
                params["longest_context"] = longest;
                if (shorter) {
                    line += " (" + grouped(context) + " each only without the drafter)";
                    params["plain_context"] = context;
                }
            } else {
                line +=
                    ", " + grouped(context) + (streams > 1 ? " for each stream on its own" : "");
                if (row.drafter_context != 0) {
                    line +=
                        " (" + grouped(row.drafter_context) + " beside the drafter it starts with)";
                    params["drafter_context"] = row.drafter_context;
                }
            }
            if (k.tier == runtime::QuantPickTier::OwnStepped && automatic) {
                line += " (no larger quantization holds " +
                        grouped(runtime::quant_own_targets(
                                    quant_ask_of(inputs, row.planned.plan.axes.context_ceiling))
                                    .front()) +
                        " each)";
            }
            break;
        case runtime::QuantPickTier::Shared:
        case runtime::QuantPickTier::SharedBelowFloor:
            line += ": the " + std::to_string(streams) + " streams share " +
                    (shares_pinned_pool(inputs.options)
                         ? "the pool of " + grouped(inputs.options.kv_capacity.explicit_tokens) +
                               " tokens asked (--kv-capacity)"
                         : "one pool of " + grouped(row.fit.context) +
                               " tokens (no quantization gives each its own context)");
            break;
        case runtime::QuantPickTier::Desktop:
            line += ": only by giving up the memory kept for the desktop (the screen may stutter)";
            break;
        }
        if (const QuantRow* larger = runtime::own_tier(k.tier) ? nullptr : passed_over(plan)) {
            line += "; the larger " + larger->listing.quant + " would hold " +
                    grouped(larger->fit.context);
            params["larger"]         = larger->listing.quant;
            params["larger_context"] = larger->fit.context;
        }
        if (k.low_quality) {
            line += "; below 3 bits per weight: the answers lose quality";
        } else if (k.below_floor) {
            line += "; below 3.5 bits per weight: nothing above that fits";
            if (plan.plain_largest_index) { line += " with speculation"; }
        }
        // The withheld trade was the plain largest's (the worth weighs before the drafting step).
        if (plan.quality_withheld && !plan.plain_largest_index) {
            line += "; its accuracy was not measured on these files, so speed is not traded for it";
        }
        return line;
    }
    // Nothing fits: the smallest supported quantization's reason and what fits instead.
    const QuantRow* smallest = nullptr;
    for (const QuantRow& row : plan.rows) {
        if (row.candidate.supported &&
            (smallest == nullptr || row.candidate.bytes < smallest->candidate.bytes)) {
            smallest = &row;
        }
    }
    const std::string ask = context_words + " × " + stream_text;
    if (smallest == nullptr) {
        mutable_plan.rule_code = "none_served";
        return "no quantization of this repository is served here (" + ask + ")";
    }
    mutable_plan.rule_code       = "none_fits";
    const runtime::DryRunPlan& p = smallest->planned.plan;
    const PlanReasonCode reason  = plan_reason_code(p);
    params["smallest"]           = smallest->listing.quant;
    params["reason_code"]        = reason.code;
    params["reason_params"]      = reason.params;
    Json instead                 = Json::array();
    for (const ConcurrencyFit& fit : p.fits_instead) {
        instead.push_back({{"concurrency", fit.max_concurrency}, {"context", fit.max_context}});
    }
    params["fits_instead"] = std::move(instead);
    std::string line       = "no quantization fits " + ask + " on " + where + "; the smallest, " +
                       smallest->listing.quant + ": " +
                       (p.reason.empty() ? std::string("does not fit") : p.reason);
    for (const ConcurrencyFit& fit : p.fits_instead) {
        line += "; --max-concurrency " + std::to_string(fit.max_concurrency) + " fits " +
                grouped(fit.max_context) + " tokens";
    }
    return line;
}

Json plan_json(const runtime::DryRunPlan& plan, bool ladder) {
    const auto bytes_json = [](const runtime::PlanRungBytes& b) {
        return Json{{"kv", b.kv},         {"states", b.states},
                    {"rings", b.rings},   {"workspace", b.workspace},
                    {"graphs", b.graphs}, {"fixed", b.fixed},
                    {"total", b.total()}, {"workspace_basis", b.workspace_basis}};
    };
    const auto rung_json = [&](const runtime::DryRunRung& r) {
        return Json{{"context", r.rung.max_context},
                    {"kv_tokens",
                     static_cast<std::uint64_t>(r.rung.kv_pages) * runtime::kAutomaticContextGrain},
                    {"cached_states", r.rung.cached_states},
                    {"ring_tokens", r.rung.ring_pages * runtime::kAutomaticContextGrain},
                    {"prefill_chunk", r.rung.prefill_chunk},
                    {"step", std::string(runtime::plan_step_name(r.rung.step))},
                    {"survival", r.rung.survival},
                    {"bytes", bytes_json(r.bytes)},
                    {"needed_bytes", r.needed}};
    };
    Json out = {{"planned", plan.planned},
                {"fits", plan.fits},
                {"estimate", true},
                {"kv_dtype", std::string(kv_cache_storage_name(plan.kv_cache))},
                {"state_dtype", plan.recurrent == RecurrentStateStorage::FP32   ? "fp32"
                                : plan.recurrent == RecurrentStateStorage::BF16 ? "bf16"
                                                                                : "f16"},
                {"rungs", plan.ladder.size()},
                {"weights_bytes", plan.weight_bytes},
                {"free_bytes", plan.free_bytes},
                {"free_after_weights_bytes", plan.free_after_weights},
                {"head_bound_bytes", plan.head_bound_bytes},
                {"class_reserve_bytes", plan.axes.class_reserve},
                {"base_margin_bytes", plan.margins.base},
                {"allowance_bytes", plan.margins.allowance},
                {"context_ceiling", plan.axes.context_ceiling},
                {"estimate_basis", plan.estimate_basis},
                {"estimate_reason", plan.estimate_reason},
                {"reason", plan.reason}};
    if (!plan.host_table_placement.empty()) {
        out["host_table"] = {{"placement", plan.host_table_placement},
                             {"host_bytes", plan.host_table_bytes},
                             {"ram_short", plan.host_ram_short}};
        if (plan.host_pin_limit) { out["host_table"]["pin_limit_bytes"] = *plan.host_pin_limit; }
    }
    const PlanReasonCode reason = plan_reason_code(plan);
    out["reason_code"]          = reason.code;
    out["reason_params"]        = reason.params;
    Json instead = Json::array();
    for (const ConcurrencyFit& fit : plan.fits_instead) {
        instead.push_back({{"concurrency", fit.max_concurrency}, {"context", fit.max_context}});
    }
    out["fits_instead"] = std::move(instead);
    if (const runtime::DryRunRung* chosen = plan.chosen()) {
        out["rung"]             = plan.rung + 1;
        out["reserve"]          = reserve_name(plan.reserve);
        out["reserve_kept"]     = plan.reserve == runtime::PlanReserve::Kept;
        out["chosen"]           = rung_json(*chosen);
        // The chosen rung's prefill arena region by region (#615 W5), where the planner records
        // them: the op that takes each region, its offset and bytes.
        Json regions = Json::array();
        for (const WorkspaceRegion& r : chosen->bytes.workspace_regions) {
            regions.push_back(
                {{"op", r.op}, {"offset", r.offset}, {"bytes", r.bytes}, {"scratch", r.scratch}});
        }
        out["workspace_regions"] = std::move(regions);
        out["context"]          = chosen->rung.max_context;
        out["pool_contexts"]    = round_to(plan.pool_contexts(), 0.1);
        out["private_contexts"] = plan.private_contexts();
        out["description"]      = runtime::describe_plan_rung(chosen->rung, plan.axes.concurrency);
    } else {
        out["rung"]             = 0;
        out["reserve"]          = "";
        out["reserve_kept"]     = false;
        out["chosen"]           = nullptr;
        out["workspace_regions"] = Json::array();
        out["context"]          = 0;
        out["pool_contexts"]    = 0;
        out["private_contexts"] = false;
        out["description"]      = "";
    }
    if (ladder) {
        Json rungs = Json::array();
        for (const runtime::DryRunRung& r : plan.ladder) { rungs.push_back(rung_json(r)); }
        out["ladder"] = std::move(rungs);
    }
    return out;
}

Json planned_json(const PlannedSpeculation& planned, bool ladder) {
    Json out           = plan_json(planned.plan, ladder);
    out["speculation"] = to_json(planned.speculation);
    return out;
}

Json device_json(const runtime::PlanDeviceFacts& device, const runtime::DryRunPlan& plan) {
    Json out = {{"name", device.name},
                {"source", device.source},
                {"total_bytes", device.total_bytes},
                {"class_bytes", device.total_bytes / runtime::kPlanVramClassGrainBytes *
                                    runtime::kPlanVramClassGrainBytes},
                {"compute_capability", device.compute_capability},
                {"pci_device_id", device.pci_device_id},
                {"wddm", device.paravirtual},
                {"display", device.drives_display},
                {"integrated", device.integrated},
                {"card_gb", card_gb(device)},
                {"free_basis", device.free_bytes ? "measured" : "idle_card"},
                {"free_bytes", plan.free_bytes},
                {"class_reserve_bytes",
                 runtime::plan_class_reserve(device.total_bytes, device.paravirtual,
                                             device.drives_display, device.integrated)},
                {"desktop_bytes", !device.drives_display ? std::uint64_t{0}
                                  : device.paravirtual   ? runtime::kPlanIdleWindowsDesktopBytes
                                                         : runtime::kPlanIdleLinuxDesktopBytes}};
    // A registered variant of the product id (#903: the TITAN V CEO Edition of 0x1DBA), named by
    // --plan-device or read from the card, where its row lists that subsystem: the board the plan
    // priced, beside the product id. Any other card's subsystem (its maker's) prices the row's
    // board and is left out.
    if (const GpuFactsRow* row = find_gpu_facts(device.pci_device_id);
        row != nullptr && device.pci_subsystem_id != 0 &&
        std::any_of(row->subsystems.begin(), row->subsystems.end(),
                    [&](const GpuFactsSubsystem& v) { return v.id == device.pci_subsystem_id; })) {
        out["pci_subsystem_id"] = device.pci_subsystem_id;
    }
    return out;
}

// Whether the plan read what the model's passes read off its own tensors (an artifact's directory,
// a GGUF's header); else the registry's record of the model prices its rounds.
bool priced_from_own_tensors(const PlanSourceFacts& facts) {
    return facts.round_facts != nullptr ||
           facts.model.weight_basis == runtime::WeightBasis::Artifact;
}

Json model_json(const PlanSourceFacts& facts, const std::string& source, const std::string& kind) {
    const runtime::PlanModelFacts& m = facts.model;
    return {{"source", source},
            {"kind", kind},
            {"architecture", m.architecture},
            {"family", m.model_type},
            {"native_context", m.native_context},
            {"params", m.params},
            {"shape_known", m.known()},
            {"weights_bytes", m.weight_bytes},
            {"weights_basis", std::string(runtime::weight_basis_name(m.weight_basis))},
            {"own_facts", priced_from_own_tensors(facts)},
            {"kv_bytes_per_token",
             {{"bf16", runtime::plan_kv_bytes_per_token(m, KvCacheStorage::BFloat16)},
              {"int8", runtime::plan_kv_bytes_per_token(m, KvCacheStorage::Int8Group64)},
              {"fp8", runtime::plan_kv_bytes_per_token(m, KvCacheStorage::Fp8E4M3Row256)},
              {"nvfp4", runtime::plan_kv_bytes_per_token(m, KvCacheStorage::Nvfp4Group16)},
              {"k8v4", runtime::plan_kv_bytes_per_token(m, KvCacheStorage::Fp8KeyNvfp4Value)}}},
            {"window", m.window},
            {"active_params", facts.shape.active_params},
            {"attention_width",
             {{"full", facts.shape.full_attention_width},
              {"sliding", facts.shape.sliding_attention_width}}},
            {"builtin_mtp", facts.shape.builtin_mtp}};
}

Json ask_json(const EngineOptions& options, const SpeculationAsk& ask, bool kv_automatic) {
    return {{"context", options.max_context_automatic ? Json("auto") : Json(options.max_context)},
            {"concurrency", options.max_concurrency},
            {"kv_dtype", kv_automatic ? std::string("auto")
                                      : std::string(kv_cache_storage_name(options.kv_cache))},
            {"spec", ask.automatic ? std::string("auto")
                     : ask.given.backend == SpeculativeBackend::None
                         ? std::string("none")
                         : std::string(speculative_backend_name(ask.given.backend)) + ":" +
                               std::to_string(ask.given.draft_tokens)}};
}

Json quant_plan_json(const QuantPlan& plan) {
    Json rows = Json::array();
    for (const QuantRow& row : plan.rows) {
        Json item = {
            {"quant", row.listing.quant},
            {"format", row.listing.format},
            {"bits", row.listing.bits},
            {"bits_per_weight", round_to(row.candidate.bits_per_weight, 0.01)},
            {"weights_bytes", row.weight_bytes},
            {"host_table_bytes", row.host_table_bytes},
            {"weights_basis", row.converted ? std::string("converted")
                                            : std::string(runtime::weight_basis_name(row.basis))},
            {"supported", row.candidate.supported},
            {"unsupported_code", row.unsupported_code},
            {"why_unsupported", row.why_unsupported},
            {"state", std::string(runtime::quant_fit_state_name(row.fit.state))},
            {"own_context", row.fit.own_context},
            {"launch_context", row.launch_context},
            {"drafter_context", row.drafter_context},
            {"below_floor", row.candidate.supported && runtime::below_quality_floor(row.candidate)},
            {"low_quality",
             row.candidate.supported && runtime::quant_rank_bits(row.candidate) > 0 &&
                 runtime::quant_rank_bits(row.candidate) < runtime::kPlanLowQualityBits},
            {"proposal_head_assumed", row.proposal_head_assumed},
            {"drafter_bytes", row.planned.plan.weight_bytes > row.weight_bytes
                                  ? row.planned.plan.weight_bytes - row.weight_bytes
                                  : 0},
            {"fits", row.fit.state == runtime::QuantFitState::Own},
            {"fits_shared", row.fit.state == runtime::QuantFitState::Shared},
            {"largest", row.largest}};
        item["quality_authority"] =
            std::string(choice::quality_authority_name(row.quality_authority));
        item["plan"] = row.planned.plan.planned ? planned_json(row.planned, false) : Json(nullptr);
        if (row.estimate) {
            item["estimate"] = {
                {"decode_tok_s", round_to(row.estimate->decode_per_stream, 0.1)},
                {"prefill_tok_s", round_to(row.estimate->prefill, 1.0)},
                {"depth", row.estimate_depth},
                {"drafter", row.estimate_drafter},
                {"request_seconds", round_to(row.request_seconds, 0.001)},
                {"prompt", choice::kRequestPrompt},
                {"answer", choice::kRequestAnswer},
                {"long_prompt", row.request_long_prompt},
                {"transferred", row.estimate->transferred},
                {"speed_basis", std::string(choice::speed_basis_name(row.estimate->basis))}};
            if (!row.estimate->why.empty()) {
                item["estimate"]["speed_why"] = std::string(row.estimate->why);
            }
        } else {
            item["estimate"] = nullptr;
        }
        rows.push_back(std::move(item));
    }
    Json pick = nullptr;
    if (plan.pick) {
        const QuantRow& row = plan.rows[plan.pick->index];
        pick                = {{"quant", row.listing.quant},
                               {"tier", std::string(runtime::quant_pick_tier_name(plan.pick->tier))},
                               {"target_context", plan.pick->target_context},
                               {"context", plan.rule_params.value("longest_context",
                                                                  plan.rule_params.value("planned_context", 0U))},
                               {"concurrency", plan.rule_params.value("concurrency", 1U)},
                               {"card_gb", plan.rule_params.value("card_gb", 0U)},
                               {"below_floor", plan.pick->below_floor},
                               {"low_quality", plan.pick->low_quality}};
    }
    return {{"quants", std::move(rows)},
            {"chosen", plan.chosen ? Json(plan.rows[*plan.chosen].listing.quant) : Json(nullptr)},
            {"pick", std::move(pick)},
            {"rule", plan.rule},
            {"rule_code", plan.rule_code},
            {"rule_params", plan.rule_params}};
}

Json dry_plan_document(const PlanSourceFacts& facts, const std::string& source,
                       const std::string& kind, const DryRunInputs& inputs,
                       const PlannedSpeculation& planned, const QuantPlan* quants) {
    Json out = {{"schema", "ninferno-dry-plan/1"},
                {"estimate", true},
                {"model", model_json(facts, source, kind)},
                {"device", device_json(inputs.device, planned.plan)},
                {"ask", ask_json(inputs.options, inputs.ask, inputs.options.kv_cache_automatic)},
                {"plan", planned_json(planned, true)}};
    if (quants != nullptr) {
        Json q        = quant_plan_json(*quants);
        out["quants"] = std::move(q["quants"]);
        out["chosen"]      = std::move(q["chosen"]);
        out["pick"]        = std::move(q["pick"]);
        out["rule"]        = std::move(q["rule"]);
        out["rule_code"]   = std::move(q["rule_code"]);
        out["rule_params"] = std::move(q["rule_params"]);
    } else {
        out["quants"]      = Json::array();
        out["chosen"]      = nullptr;
        out["pick"]        = nullptr;
        out["rule"]        = "";
        out["rule_code"]   = "";
        out["rule_params"] = Json::object();
    }
    return out;
}

std::string render_dry_plan_text(const PlanSourceFacts& facts, const std::string& source,
                                 const DryRunInputs& inputs, const PlannedSpeculation& planned,
                                 const QuantPlan* quants) {
    std::ostringstream out;
    const runtime::DryRunPlan& plan        = planned.plan;
    const runtime::PlanDeviceFacts& device = inputs.device;
    out << "plan without the weights (an estimate; the start is the authority)\n";
    out << "model  | " << source << " (" << facts.model.architecture << ", family "
        << (facts.model.model_type.empty() ? std::string("none") : facts.model.model_type)
        << ", own context " << grouped(facts.model.native_context) << ")\n";
    if (!priced_from_own_tensors(facts)) {
        out << "facts  | the file's tensors were not read (a checkpoint, or no listing and no "
               "header "
               "here): a round is priced from the registry's record of the model, and what a start "
               "keeps in host memory counts as the GPU's. A plan that does not fit may fit\n";
    }
    out << "device | " << device.name << " (" << device.source << ", " << class_text(device)
        << (device.paravirtual ? ", WDDM" : "") << (device.drives_display ? ", display" : "")
        << "), " << (device.free_bytes ? "free now " : "idle card ") << gib(plan.free_bytes)
        << "\n";
    out << "ask    | context " << context_text(inputs.options) << " × "
        << inputs.options.max_concurrency << " streams, KV "
        << (inputs.options.kv_cache_automatic ? "auto"
                                              : kv_cache_storage_name(inputs.options.kv_cache))
        << " (" << kv_cache_storage_name(plan.kv_cache) << "), spec "
        << ask_json(inputs.options, inputs.ask, false)["spec"].get<std::string>() << "\n";
    if (quants != nullptr) {
        out << "quants | (largest that fits first; * the rule's pick)\n";
        std::vector<const QuantRow*> order;
        for (const QuantRow& row : quants->rows) { order.push_back(&row); }
        std::stable_sort(order.begin(), order.end(), [](const QuantRow* a, const QuantRow* b) {
            return runtime::quant_ranks_above(a->candidate, b->candidate);
        });
        for (const QuantRow* row : order) {
            char line[256];
            std::snprintf(line, sizeof line, "  %c %-14s %5.2f bpw %9s  ", row->largest ? '*' : ' ',
                          row->listing.quant.c_str(), row->candidate.bits_per_weight,
                          gib(row->listing.bytes).c_str());
            out << line;
            switch (row->fit.state) {
            case runtime::QuantFitState::Unsupported:
                out << "not served: " << row->why_unsupported;
                break;
            case runtime::QuantFitState::Unknown:
                out << "not planned: "
                    << (row->why_unsupported.empty() ? row->planned.plan.reason
                                                     : row->why_unsupported);
                break;
            case runtime::QuantFitState::Own:
                out << "fits, "
                    << grouped(row->fit.own_context != 0 ? row->fit.own_context : row->fit.context)
                    << (inputs.options.max_concurrency > 1 ? " each" : "");
                if (row->launch_context != 0 && inputs.options.max_context_automatic) {
                    out << " (--max-context " << row->launch_context << ")";
                }
                break;
            case runtime::QuantFitState::Shared:
                out << "fits as one shared pool of " << grouped(row->fit.context);
                break;
            case runtime::QuantFitState::Desktop:
                out << "fits only without the desktop's reserve";
                break;
            case runtime::QuantFitState::No:
                out << "does not fit";
                break;
            }
            out << " ("
                << (row->converted ? std::string_view("converted")
                                   : runtime::weight_basis_name(row->basis));
            if (row->host_table_bytes != 0) {
                out << "; " << gib(row->host_table_bytes) << " of it a table kept in RAM";
            }
            out << ")\n";
        }
        out << "quant  | " << quants->rule << "\n";
    }
    if (!plan.planned) {
        out << "plan   | " << plan.reason << "\n";
        return out.str();
    }
    for (std::size_t i = 0; i < plan.ladder.size(); ++i) {
        const runtime::DryRunRung& r = plan.ladder[i];
        out << (plan.fits && i == plan.rung ? "  > " : "    ") << "rung " << (i + 1) << " "
            << runtime::plan_step_name(r.rung.step) << (r.rung.survival ? " (survival)" : "")
            << ": " << runtime::describe_plan_rung(r.rung, plan.axes.concurrency) << "; "
            << gib(r.bytes.total()) << ", needs " << gib(r.needed) << "\n";
    }
    if (plan.fits) {
        out << "plan   | rung " << (plan.rung + 1) << " of " << plan.ladder.size() << " ("
            << reserve_name(plan.reserve) << "): "
            << runtime::describe_plan_rung(plan.ladder[plan.rung].rung, plan.axes.concurrency)
            << "\n";
        if (!plan.private_contexts()) {
            const runtime::PlanRung& rung = plan.ladder[plan.rung].rung;
            out << "plan   | one pool of "
                << runtime::describe_pool_share(
                       std::uint64_t{rung.kv_pages} * runtime::kAutomaticContextGrain,
                       plan.axes.concurrency,
                       std::min(rung.max_context, runtime::kPlanUsefulContext))
                << "\n";
        }
        if (const runtime::PlanRung& rung = plan.ladder[plan.rung].rung;
            rung.ring_pages != 0 && plan.axes.whole_ring_pages != 0) {
            out << "plan   | the sliding layers' rings: one pool of "
                << runtime::describe_ring_share(rung.ring_pages, plan.axes.whole_ring_pages,
                                                plan.axes.concurrency, rung.cached_states)
                << "\n";
        }
        if (plan.host_table_placement == "disk") {
            out << "plan   | the host table is read from the disk a call at a time: this machine "
                   "can pin "
                << gib(plan.host_pin_limit.value_or(0)) << " of system RAM now (#1373)\n";
        }
    } else {
        out << "plan   | does not fit: " << plan.reason << "\n";
        for (const ConcurrencyFit& fit : plan.fits_instead) {
            out << "         --max-concurrency " << fit.max_concurrency << " fits "
                << grouped(fit.max_context) << " tokens\n";
        }
    }
    const SpeculationReport& s = planned.speculation;
    out << "spec   | " << s.ask << " -> " << s.label;
    if (!s.source.empty()) { out << " (" << s.basis << ": " << s.source << ")"; }
    out << "\n";
    if (s.engine.backend != SpeculativeBackend::None) {
        out << "         load " << spec::load_label(s.load) << ", at "
            << inputs.options.max_concurrency << " streams depth " << s.depth_at_concurrency;
        if (!s.side_drafts.empty()) { out << ", side drafts " << side_drafts_label(s.side_drafts); }
        if (!s.sure_chains.empty()) {
            out << ", chains stop themselves " << sure_chains_label(s.sure_chains);
        }
        out << "\n";
    }
    if (!s.full_head.empty()) { out << "         " << s.full_head << "\n"; }
    if (s.with_thinking && s.without_thinking) {
        const auto text = [](const SpeculationReport::ThinkingVariant& v) {
            std::ostringstream o;
            o << v.label;
            if (v.speedup > 0) { o << " x" << std::fixed << std::setprecision(2) << v.speedup; }
            return o.str();
        };
        out << "         thinking " << text(*s.with_thinking) << ", without "
            << text(*s.without_thinking)
            << (s.per_request ? " (each request its own)" : " (one for every request)") << "\n";
    }
    for (const SpeculationFallbackStep& f : s.fallbacks) {
        out << "         " << (f.served ? "> " : "  ") << f.step << " " << f.label << ": "
            << (f.fits ? "fits" : "does not fit") << (f.note.empty() ? "" : " (" + f.note + ")")
            << "\n";
    }
    return out.str();
}

// The inputs of a launch with its context capped at `context` and still automatic (ninferno-serve
// --max-context-cap X: the free memory picks the rung under that ceiling, the step-down rungs
// kept), the way a row's launch_context starts.
DryRunInputs under_context_cap(const DryRunInputs& inputs, std::uint32_t context) {
    DryRunInputs out                  = inputs;
    out.options.max_context           = context;
    out.options.max_context_automatic = true;
    return out;
}

std::optional<GgufTensorTable> gguf_tensor_table(const PlanSourceFacts& facts) {
    const bool route = facts.model.expert_prefill != runtime::ExpertPrefill::Unknown ||
                       facts.model.expert_prefill_int8 != runtime::ExpertPrefill::Unknown;
    // A split part's head (its own tensors only): no whole table, its file size stands; the
    // route its banks prefill on is still its own file's, the row's own (#775: row_facts takes
    // it from the row's table only). The route is read off the first part's banks alone and a
    // later part may hold banks of another format, so it is an assumed one: an estimate on it is
    // Transferred (QuantOption::expert_banks_assumed), not the file's own. Its weight formats
    // likewise (#811): those of the tensors the part lists, a sample of its file's. A later part
    // may add a format (a mixed recipe's other layers), never another file's: closer than the
    // label, which may name none of them (a gpt-oss file's MXFP4 banks under an F16 or Q4_K
    // label). The parsed part read them before too (with_weights kept the shape's at equal bytes).
    // Not its banks' and head's formats (#834): the workspace takes the widest over every pair
    // of bank formats, and a sample that misses a later part's would size it short; none, and
    // the formula stands. A sample can only lower the row's route claim (a route read off it is an
    // assumed one), and its formats are a subset of the file's. Where the part read no route the
    // facts' own mark stays (#835): the same rule as plan_facts, assumed() or any route read off a
    // split part.
    const auto& shape = facts.shape;
    if (facts.model.weight_basis == runtime::WeightBasis::FileSize &&
        facts.model.gguf_data_offset != 0 && (route || !shape.weight_formats.empty())) {
        return GgufTensorTable{.expert_prefill      = facts.model.expert_prefill,
                               .expert_prefill_int8 = facts.model.expert_prefill_int8,
                               .expert_prefill_assumed =
                                   route || facts.model.expert_prefill_assumed,
                               .weight_formats     = shape.weight_formats,
                               .layer_formats      = shape.layer_formats,
                               .rest_layer_formats = shape.rest_layer_formats};
    }
    if (facts.model.weight_basis != runtime::WeightBasis::GgufTensors ||
        facts.model.weight_bytes == 0) {
        return std::nullopt;
    }
    GgufTensorTable table{.tensor_bytes            = facts.model.weight_bytes,
                          .mtp_bytes               = facts.model.mtp_bytes,
                          .own_drafter_bytes       = facts.model.own_drafter_bytes,
                          .routed_expert_bytes     = facts.model.routed_expert_bytes,
                          .mtp_routed_expert_bytes = facts.model.mtp_routed_expert_bytes,
                          .token_table_bytes       = facts.model.token_table_bytes,
                          .host_table_bytes        = facts.model.host_table_bytes};
    const bool named = std::any_of(facts.model.linears.begin(), facts.model.linears.end(),
                                   [](const runtime::PlanLinear& l) { return !l.format.empty(); });
    if (named) { table.linears = facts.model.linears; }
    table.expert_layers          = facts.model.expert_layers;
    table.routed_layer_bytes     = facts.model.routed_layer_bytes;
    table.own_scale_bytes        = facts.model.own_scale_bytes;
    table.expert_prefill         = facts.model.expert_prefill;
    table.expert_prefill_int8    = facts.model.expert_prefill_int8;
    table.expert_prefill_assumed = facts.model.expert_prefill_assumed;
    table.weight_formats         = shape.weight_formats;
    table.layer_formats          = shape.layer_formats;
    table.rest_layer_formats     = shape.rest_layer_formats;
    table.expert_up_formats      = facts.model.expert_up_formats;
    table.expert_down_formats    = facts.model.expert_down_formats;
    table.head_format            = facts.model.head_format;
    table.round_facts            = facts.round_facts;
    return table;
}

GgufTensorTable table_of_gguf_header(const convert::GgufFile& head, std::uint64_t file_bytes) {
    const PlanSourceFacts facts = plan_facts_of_gguf(head, file_bytes);
    if (facts.model.known()) { return gguf_tensor_table(facts).value_or(GgufTensorTable{}); }
    GgufTensorTable none;
    none.refused = "holds no layers of a model";
    return none;
}

std::uint64_t row_host_table(const PlanSourceFacts& shape, const QuantRow& row) {
    const auto& m = shape.model;
    if (!has_host_table(m)) { return 0; }
    if (row.listing.table && row.listing.table->host_table_bytes) {
        return *row.listing.table->host_table_bytes;
    }
    // Gemma 4 E2B and E4B come in one piece, their table about as wide as the file's other
    // matrices: its share of the elements. At the smallest file's own bytes the larger ones' layers
    // seemed wider than they are (E4B's BF16 23 bits a weight, its UD-Q5_K_XL more than its Q6_K).
    if (m.model_type == "gemma4_text" && m.weight_elements > 0 &&
        row.weight_bytes != m.weight_bytes) {
        const double table = static_cast<double>(m.ple_width) * m.layers * m.vocab;
        return static_cast<std::uint64_t>(static_cast<double>(row.weight_bytes) * table /
                                          (table + m.weight_elements));
    }
    // A split file keeps it alone in its last part. Where the last part is smaller than the table
    // of the smallest file, whose header the shape is, it holds the last layers of a file cut by
    // size; that file, and one in one piece, holds a table at least as large as the smallest's.
    const std::uint64_t bytes = std::max(row.listing.last_part_bytes, m.host_table_bytes);
    return bytes < row.weight_bytes ? bytes : 0;
}

PlanSourceFacts row_facts(const PlanSourceFacts& shape, const QuantRow& row) {
    PlanSourceFacts out        = with_weights(shape, row.weight_bytes, row.basis);
    out.model.host_table_bytes = row_host_table(shape, row);
    // The source artifact's directory (the start's forms) only for the row that is that file:
    // equal bytes do not make another packing's or quantization's bindings this file's (codex on
    // #832). Identity is the files' digests; unknown on either side, the row has no directory.
    if (row.listing.weights.empty() || row.listing.weights != shape.shape.weights) {
        out.model.artifact_directory.reset();
    }
    // Its own files (the shape's are another row's): their measurement, if any, is its own.
    out.shape.weights = row.listing.weights;
    // Its linears' formats from its own table; the shape's are another file's (the label stands).
    if (row.listing.table && !row.listing.table->linears.empty()) {
        out.model.linears = row.listing.table->linears;
    } else {
        for (runtime::PlanLinear& l : out.model.linears) { l.format.clear(); }
    }
    // A row's own table: its NextN share and its own drafter as the table counts them (none for a
    // GGUF; an artifact's own), never the shape's scaled.
    if (row.mtp_bytes) {
        out.model.mtp_bytes         = *row.mtp_bytes;
        out.model.own_drafter_bytes = row.listing.table ? row.listing.table->own_drafter_bytes : 0;
    }
    // Its routed layers by kind from its own table only: the shape's are another file's even at
    // equal bytes (with_weights keeps them there), and a row without its table has none (the MoE
    // step then takes the measured pair's share, marked unqueried by with_moe_routes, #799).
    out.model.expert_layers = row.listing.table ? row.listing.table->expert_layers
                                                : std::vector<runtime::PlanExpertLayers>{};
    out.model.routed_layer_bytes =
        row.listing.table ? row.listing.table->routed_layer_bytes : std::vector<std::uint64_t>{};
    out.model.own_scale_bytes = row.listing.table ? row.listing.table->own_scale_bytes : 0;
    // Its banks' prefill route likewise (#775): the shape's is another file's formats and policy
    // even at equal bytes; without its table, Unknown (choice prefill_linears_seconds: the MoE
    // rows price the whole prefill).
    const GgufTensorTable unread_table;
    const GgufTensorTable& own       = row.listing.table ? *row.listing.table : unread_table;
    out.model.expert_prefill         = own.expert_prefill;
    out.model.expert_prefill_int8    = own.expert_prefill_int8;
    out.model.expert_prefill_assumed = own.expert_prefill_assumed;
    // A Gemma 4 row whose label names MXFP4 banks, its header not read (a plan that reads none:
    // the catalog, /api/quants): the kept site its header would not tell either (NVFP4, BF16 or
    // Q8 by the loader's probe), so an estimate on it is Transferred as a read one's is.
    // A table that read neither a route nor a format (the UI's past-128-MiB or failed read caches
    // an engaged empty one) is no header either (codex on #833).
    const bool header_read = own.expert_prefill != runtime::ExpertPrefill::Unknown ||
                             own.expert_prefill_int8 != runtime::ExpertPrefill::Unknown ||
                             !own.weight_formats.empty();
    if (!header_read && out.model.model_type == "gemma4_text") {
        const std::optional<std::set<QType>> named = choice::label_formats(row.listing.quant);
        out.model.expert_prefill_assumed           = named && named->count(QType::MXFP4) > 0;
    }
    // Its weight formats likewise (#811): the routes, the weight class and whether the tiles
    // price its prefill (product::quant_option_of). The shape's are another file's even at equal
    // bytes; without its table, none (the label names them, as for a hub row).
    out.shape.weight_formats     = own.weight_formats;
    out.shape.layer_formats      = own.layer_formats;
    out.shape.rest_layer_formats = own.rest_layer_formats;
    // Its banks' and head's formats likewise (#834): the workspace plan sizes the MoE layer and
    // the head by them, and the shape's are another file's even at equal bytes; without its
    // table, none (plan_workspace: the formula stands).
    out.model.expert_up_formats   = own.expert_up_formats;
    out.model.expert_down_formats = own.expert_down_formats;
    out.model.head_format         = own.head_format;
    // Its stored routed banks and token table where its table counted them (a GGUF's).
    if (const auto& table = row.listing.table) {
        if (table->routed_expert_bytes) {
            out.model.routed_expert_bytes = *table->routed_expert_bytes;
        }
        if (table->mtp_routed_expert_bytes) {
            out.model.mtp_routed_expert_bytes = *table->mtp_routed_expert_bytes;
        }
        if (table->token_table_bytes) {
            // The untied embedding a verify never reads is the token table (with_weights scaled
            // the parsed row's); a tied model reads it as its head and counts none.
            if (out.model.embedding_bytes != 0) { out.model.embedding_bytes = *table->token_table_bytes; }
            out.model.token_table_bytes = *table->token_table_bytes;
            // The untied input table a step leaves unread is this row's own, at its own width
            // (with_weights scaled the shape's by the file size).
            if (out.shape.input_table_bytes != 0) {
                out.shape.input_table_bytes = *table->token_table_bytes;
            }
        }
    }
    return out;
}

QuantPlan plan_quants_read(const PlanSourceFacts& shape, std::vector<QuantListing>& listing,
                           const DryRunInputs& inputs, const ReadTensorTable& read_table) {
    // A table can move the choice (the bits cross the floor, the worth changes): read again until
    // the chosen row has its own table or it cannot be read; each row at most once.
    const runtime::ScopedPlanWorkspaceMemo memo; // of all the plans below
    const artifact::ScopedDirectories directories;
    RowChoices choices;
    QuantPlan plan = plan_rows(shape, listing, inputs, choices);
    std::set<std::string> tried; // each row read at most once
    // A row still at its file size, supported or refused only by the width the file size gives
    // (no label bits: header and padding counted, its tensors may be 8 bits or fewer).
    const auto unread = [&](const QuantRow& r) {
        const bool by_file_width = r.unsupported_code == "above_8_bits" && r.listing.bits == 0;
        return r.listing.format == "gguf" && !r.listing.table &&
               (r.candidate.supported || by_file_width) && !tried.contains(r.listing.quant);
    };
    // The row ranked next above the pick still at its file size: a larger one that may fit.
    const auto next_above = [&](const QuantRow& chosen) {
        const QuantRow* next = nullptr;
        for (const QuantRow& r : plan.rows) {
            if (unread(r) && runtime::quant_ranks_above(r.candidate, chosen.candidate) &&
                (next == nullptr || runtime::quant_ranks_above(next->candidate, r.candidate))) {
                next = &r;
            }
        }
        return next;
    };
    // The largest below a pick that decodes plainly whose drafting only its table prices; none on
    // the other side of the quality floor, from where the rule takes nothing in the pick's place.
    const auto next_drafting = [&](const QuantRow& chosen) {
        const QuantRow* next = nullptr;
        if (!inputs.ask.automatic || quant_row_drafts(chosen)) { return next; }
        const bool low = runtime::below_quality_floor(chosen.candidate);
        for (const QuantRow& r : plan.rows) {
            if (unread(r) && r.drafter_unread && runtime::below_quality_floor(r.candidate) == low &&
                runtime::quant_ranks_above(chosen.candidate, r.candidate) &&
                (plan.worth_weighed ||
                 runtime::within_drafting_drop(chosen.candidate, r.candidate)) &&
                (next == nullptr || runtime::quant_ranks_above(r.candidate, next->candidate))) {
                next = &r;
            }
        }
        return next;
    };
    bool above_read = false, drafting_read = false; // nothing more to read above, below the pick
    for (std::size_t step = 0; step <= listing.size() && read_table; ++step) {
        const QuantRow* chosen = plan.chosen ? &plan.rows[*plan.chosen] : nullptr;
        // The row to read: the chosen one without its table, else those beside it; nothing chosen:
        // the lowest-ranked one at its file size (it may fit by its tensors).
        const QuantRow* next = nullptr;
        bool below           = false;
        if (chosen == nullptr) {
            for (const QuantRow& r : plan.rows) {
                if (unread(r) && (next == nullptr ||
                                  runtime::quant_ranks_above(next->candidate, r.candidate))) {
                    next = &r;
                }
            }
        } else if (chosen->listing.format == "gguf" && !chosen->listing.table) {
            next = chosen;
        } else {
            if (!above_read) { next = next_above(*chosen); }
            if (next == nullptr && !drafting_read) {
                next  = next_drafting(*chosen);
                below = next != nullptr;
            }
        }
        if (next == nullptr || tried.contains(next->listing.quant)) { break; }
        const std::string quant = next->listing.quant;
        tried.insert(quant);
        const auto table = read_table(quant);
        // A read that fails leaves the file size, and nothing more is read.
        if (!table) { break; }
        const bool above  = chosen != nullptr && next != chosen && !below;
        std::size_t index = 0; // of its row
        for (auto& q : listing) {
            if (q.drafter) { continue; }
            if (q.format == "gguf" && q.quant == quant) {
                q.table = table;
                choices.forget(index);
            }
            ++index;
        }
        // Read, no whole table (a split file's part): its file size stands; the next row is read.
        if (table->tensor_bytes == 0) {
            plan = plan_rows(shape, listing, inputs, choices); // the rows carry the listing as read
            continue;
        }
        plan = plan_rows(shape, listing, inputs, choices);
        if (!plan.chosen) { break; } // the lowest does not fit by its tensors
        // The row above did not become the pick: those above it are larger and fit no better.
        if (above && plan.rows[*plan.chosen].listing.quant != quant) { above_read = true; }
        // One that drafts and holds what the pick does was weighed at its price: those below it are
        // smaller.
        const auto row = std::find_if(plan.rows.begin(), plan.rows.end(),
                                      [&](const QuantRow& r) { return r.listing.quant == quant; });
        if (below && plan.pick && row != plan.rows.end() && quant_row_drafts(*row) &&
            row->fit.state == plan.rows[*plan.chosen].fit.state &&
            (runtime::own_tier(plan.pick->tier) ? row->fit.own_context : row->fit.context) >=
                plan.pick->target_context) {
            drafting_read = true;
        }
    }
    return plan;
}

} // namespace ninferno::product
