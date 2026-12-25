#include "runtime/engine/plan_dry_run.h"

#include "core/device_class.h"
#include "core/per_device.h"
#include "models/qwen3_5/program/planning/sequence_bytes.h"
#include "ops/softmax_attention/gemma4/row_codec.h"
#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <numeric>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninferno::runtime {

namespace {

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

std::uint64_t ceil_div(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }

// One K or V vector of `width` elements at a codec, with its scales (core/paged_kv_storage.h's
// layouts, for any width: the Engine refuses a codec a head width has no kernel for).
std::uint64_t vector_bytes(KvCacheStorage storage, std::uint64_t width, bool key) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return 2 * width;
    case KvCacheStorage::Int8Group64:
        return width + 2 * ceil_div(width, 64);
    case KvCacheStorage::Fp8E4M3Row256:
        return width + 2;
    case KvCacheStorage::Nvfp4Group16:
        return width / 2 + ceil_div(width, 16);
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return key ? width + 2 : width / 2 + ceil_div(width, 16);
    }
    return 2 * width;
}

// The logits columns of the widest round of `rows` rows the workspace estimate counts: for each the
// deepest draft depth, a chain with its side drafts or a copy window wider still, and the anchor;
// or those of one row's copy alone. The windows are resolved
// (models::qwen3_5::detail::resolve_windows): an automatic copy window counts for nothing. Not the
// axes' round_tokens (plan_round_tokens), which a start's warm-up reads as the draft window + 1.
std::uint64_t workspace_round_columns(const SpeculativeOptions& speculative, std::uint64_t rows) {
    std::uint32_t window = speculative.draft_tokens, alone = 0;
    for (const std::uint32_t k : speculative.request_draft_tokens) { window = std::max(window, k); }
    for (const auto& shape :
         models::qwen3_5::detail::launch_window_shapes(speculative, kMaximumConcurrency)) {
        std::uint32_t& widest = shape.alone ? alone : window;
        widest                = std::max(widest, shape.drafts);
    }
    return std::max(rows * (window + 1U), std::uint64_t{alone} + 1U);
}

std::string gib_text(std::uint64_t bytes) {
    const std::uint64_t hundredths = (bytes * 100ULL + kGiB - 1ULL) >> 30;
    const std::string cents        = std::to_string(hundredths % 100);
    return std::to_string(hundredths / 100) + "." + (cents.size() < 2 ? "0" : "") + cents + " GiB";
}

} // namespace

// ---- Seams.

bool plan_automatic_fit(const EngineOptions& options) noexcept {
    return options.max_context_automatic || options.prefill_chunk_automatic ||
           options.kv_capacity.mode == KvCapacityMode::Automatic ||
           (options.context_cache.enabled && !options.context_cache.device_state_slots.has_value());
}

std::uint32_t plan_round_tokens(const SpeculativeOptions& speculative) noexcept {
    std::uint32_t window = speculative.draft_tokens;
    for (const std::uint32_t k : speculative.request_draft_tokens) { window = std::max(window, k); }
    return window + 1U;
}

std::uint32_t plan_context_ceiling(const EngineOptions& options, std::uint32_t native_context) {
    if (!options.max_context_automatic) { return options.max_context; }
    if (native_context == 0) { throw std::logic_error("the model reports no position capacity"); }
    std::uint32_t ceiling = native_context;
    if (options.max_context != 0) { ceiling = std::min(ceiling, options.max_context); }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit) {
        ceiling = std::min(ceiling, options.kv_capacity.explicit_tokens);
    }
    return ceiling;
}

std::uint32_t default_private_continuations(std::uint32_t concurrency) {
    return std::max(2U * concurrency, concurrency + 8U);
}

HostTierSpec resolve_host_tier_spec(const ContextCacheOptions& cache, std::uint32_t concurrency,
                                    bool integrated) {
    if (!cache.enabled) { return {}; }
    if (!cache.host_tier_automatic) {
        return {.sizing   = HostTierSizing::Explicit,
                .slots    = cache.host_state_slots,
                .kv_bytes = cache.host_kv_capacity_bytes};
    }
    if (integrated) { return {.sizing = HostTierSizing::Automatic}; }
    const std::uint32_t private_continuations =
        cache.max_private_continuations.value_or(default_private_continuations(concurrency));
    return {.sizing   = HostTierSizing::Automatic,
            .slots    = std::max(cache.host_state_slots, 2U * private_continuations),
            .kv_bytes = cache.host_kv_capacity_bytes};
}

PlanAxes plan_axes(const EngineOptions& options, std::uint32_t native_context,
                   bool host_states_configured, std::uint64_t class_reserve, std::uint64_t warm_up,
                   std::uint32_t experts, std::uint32_t experts_per_token,
                   std::string_view model_type) {
    PlanAxes axes;
    axes.context_ceiling    = plan_context_ceiling(options, native_context);
    axes.context_automatic  = options.max_context_automatic;
    axes.concurrency        = options.max_concurrency;
    axes.kv_automatic       = options.kv_capacity.mode == KvCapacityMode::Automatic;
    axes.kv_explicit_tokens = axes.kv_automatic ? 0U : options.kv_capacity.explicit_tokens;
    axes.headroom_bytes     = options.kv_capacity.automatic_headroom_bytes;
    axes.states_pinned   = options.context_cache.enabled ? options.context_cache.device_state_slots
                                                         : std::optional<std::uint32_t>(0U);
    axes.states_minimum  = host_states_configured ? 0U : 1U;
    axes.prefill_chunk   = options.prefill_chunk;
    axes.chunk_automatic = options.prefill_chunk_automatic;
    // The choice's chunk (prefill_chunk_widens false) is the widest already: no wider rung.
    // A family not yet started wide (plan_family_widens) keeps its configured chunk too.
    axes.widest_chunk       = options.prefill_chunk_automatic && options.prefill_chunk_widens &&
                                plan_family_widens(model_type)
                                  ? plan_widest_chunk(experts, experts_per_token)
                                  : 0U;
    axes.narrowed_from = options.prefill_chunk_automatic ? options.prefill_chunk_narrowed_from : 0U;
    axes.class_reserve      = class_reserve;
    axes.warm_up            = warm_up;
    axes.round_tokens       = plan_round_tokens(options.speculative);
    return axes;
}

PlanMargins plan_margins(const PlanAxes& axes) {
    const bool automatic_fit = axes.context_automatic || axes.chunk_automatic ||
                               axes.kv_automatic || !axes.states_pinned.has_value();
    return PlanMargins{
        .base      = axes.kv_automatic ? axes.headroom_bytes : 0,
        .reserve   = axes.kv_automatic ? axes.class_reserve : 0,
        .allowance = automatic_fit ? axes.warm_up : 0,
    };
}

PlanMargins plan_advice_margins(const PlanAxes& axes) {
    return PlanMargins{
        .base      = axes.kv_automatic ? axes.headroom_bytes : kDefaultKvCapacityHeadroomBytes,
        .reserve   = axes.class_reserve,
        .allowance = axes.warm_up,
    };
}

PlanLadderInputs plan_ladder_inputs(const PlanAxes& axes, std::uint32_t concurrency, bool pins,
                                    bool chunk_pinned) {
    const PlanMargins margins = pins ? plan_margins(axes) : plan_advice_margins(axes);
    return PlanLadderInputs{
        .context_ceiling  = axes.context_ceiling,
        .context_pinned   = pins && !axes.context_automatic,
        .concurrency      = concurrency,
        .kv_tokens_pinned = pins && !axes.kv_automatic
                                ? std::optional<std::uint32_t>(axes.kv_explicit_tokens)
                                : std::nullopt,
        .states_pinned    = axes.states_pinned,
        .states_default   = automatic_cached_device_states(concurrency),
        .states_minimum   = axes.states_minimum,
        .prefill_chunk    = axes.prefill_chunk,
        .chunk_pinned     = chunk_pinned,
        // One stream at a time: a wider automatic chunk stalls no other stream's decode (#1483).
        .widest_chunk = !chunk_pinned && concurrency == 1 ? axes.widest_chunk : 0U,
        // The served ladder alone: the advice's name the longest context, at the narrowest chunk.
        .narrowed_from = pins ? axes.narrowed_from : 0U,
        // A class reserve beside the pool (a discrete fact: the driver model, the display, an
        // integrated GPU): the survival range then has its rungs without it.
        .class_reserve = margins.reserve > margins.base,
    };
}

std::vector<ConcurrencyFit> plan_lower_concurrency_fits(std::uint32_t concurrency,
                                                        std::optional<std::uint32_t> served_context,
                                                        std::uint32_t ceiling, bool chunk_kept,
                                                        const PlanLongestContextFn& longest) {
    std::vector<ConcurrencyFit> out;
    for (std::uint32_t lower = concurrency - 1U; lower >= 1U && concurrency >= 1U; --lower) {
        const std::optional<std::uint32_t> fit = longest(lower, chunk_kept);
        if (fit && (!served_context || *fit > *served_context)) {
            out.push_back({.max_concurrency = lower, .max_context = *fit});
            served_context = fit;
        }
        if (served_context && *served_context >= ceiling) { break; }
    }
    return out;
}

PlanFitsInstead plan_fits_instead(std::uint32_t concurrency, std::uint32_t ceiling, bool pinned,
                                  bool chunk_pinned, const PlanLongestContextFn& longest) {
    const auto what_fits = [&](bool chunk_kept) {
        std::vector<ConcurrencyFit> out;
        if (pinned) {
            if (const auto here = longest(concurrency, chunk_kept)) {
                out.push_back({.max_concurrency = concurrency, .max_context = *here});
            }
        }
        if (concurrency > 1) {
            const std::vector<ConcurrencyFit> lower = plan_lower_concurrency_fits(
                concurrency,
                out.empty() ? std::nullopt : std::optional<std::uint32_t>(out.back().max_context),
                ceiling, chunk_kept, longest);
            out.insert(out.end(), lower.begin(), lower.end());
        }
        return out;
    };
    PlanFitsInstead out{.fits = what_fits(chunk_pinned)};
    if (out.fits.empty() && chunk_pinned) {
        // An explicit --prefill-chunk nothing fits with: what the narrower chunks fit.
        out.fits     = what_fits(false);
        out.narrowed = !out.fits.empty();
    }
    return out;
}

namespace {

// The families' automatic storages: the one table (family_registry.cpp's Engine reads it through
// family_storage too). Qwen 3.5 / 3.6 keep INT8 K/V groups and an FP16 recurrent state under
// --activations fast; Gemma 4 keeps its full layers' pool in FP8 rows (RTX 5090 long1 26B at
// 218K decodes 173 -> 221 t/s, 31B at 98K 55 -> 63), int8 codes on RTX 30; the dense
// decoders keep FP8 rows (E4M3 and a scale per row): half the K/V a long decode step reads
// (gpt-oss ~24.6 KB a context token in BF16). Nemotron-H keeps the defaults.
struct FamilyStorageRow {
    std::string_view model_type;
    PlanFamilyStorage storage;
};

// A family added to family_registry.cpp's kFamilies adds its row here (test_family_table checks).
constexpr FamilyStorageRow kFamilyStorage[] = {
    {"qwen3_5_text", {KvCacheStorage::Int8Group64, RecurrentStateStorage::FP16}},
    {"qwen3_5_moe_text", {KvCacheStorage::Int8Group64, RecurrentStateStorage::FP16}},
    {"gemma4_text",
     {KvCacheStorage::Fp8E4M3Row256, RecurrentStateStorage::FP32, /*int8_prompt=*/true}},
    {"dense_decoder", {KvCacheStorage::Fp8E4M3Row256, RecurrentStateStorage::FP32}},
    {"moe_decoder", {KvCacheStorage::Fp8E4M3Row256, RecurrentStateStorage::FP32}},
    {"nemotron_h", {KvCacheStorage::BFloat16, RecurrentStateStorage::FP32}},
    {"nemochonk", {KvCacheStorage::BFloat16, RecurrentStateStorage::FP32}},
    {"inkling2_text", {KvCacheStorage::BFloat16, RecurrentStateStorage::FP32}},
    // Qwen4: Qwen 3.6's storage (every QSA path reads its KV codecs: ninferno/ops/qwen4_qsa.h).
    {"qwen4_moe_text", {KvCacheStorage::Int8Group64, RecurrentStateStorage::FP16}},
};

} // namespace

std::optional<PlanFamilyStorage> family_storage(std::string_view model_type) {
    for (const FamilyStorageRow& row : kFamilyStorage) {
        if (row.model_type == model_type) { return row.storage; }
    }
    return std::nullopt;
}

KvCacheStorage kv_storage_on(const PlanFamilyStorage& family, int compute_capability,
                             ActivationMode activations) {
    // FP8 rows halve the K/V bytes a long step reads only where the GPU converts E4M3 in hardware
    // (the codec's cvt, ops/common/fp8_e4m3.cuh: sm_89 on, the same instruction set as the E4M3
    // mma.sync, so DeviceFeatures::mma_fp8 stands for both); below it the attention widens
    // every code in software and the step slows down (RTX 3090, gpt-oss-20b at 88K: 136 -> 91
    // t/s, short requests 233 -> 208).
    const bool e4m3 = device_features_for(compute_capability / 10, compute_capability % 10).mma_fp8;
    const bool int8 = family.int8_prompt && activations != ActivationMode::Exact &&
                      ops::gemma4_rows_turned_on(compute_capability);
    return family.kv == KvCacheStorage::Fp8E4M3Row256 && !e4m3 && !int8 ? KvCacheStorage::BFloat16
                                                                        : family.kv;
}

std::optional<PlanFamilyStorage> plan_family_storage(std::string_view model_type,
                                                     int compute_capability,
                                                     ActivationMode activations) {
    std::optional<PlanFamilyStorage> out = family_storage(model_type);
    if (out) { out->kv = kv_storage_on(*out, compute_capability, activations); }
    return out;
}

// ---- Facts.

std::string_view weight_basis_name(WeightBasis basis) noexcept {
    switch (basis) {
    case WeightBasis::Artifact:
        return "artifact";
    case WeightBasis::GgufTensors:
        return "gguf_tensors";
    case WeightBasis::FileSize:
        return "file_size";
    case WeightBasis::Unknown:
        break;
    }
    return "unknown";
}

std::uint64_t plan_idle_free_bytes(const PlanDeviceFacts& device) noexcept {
    std::uint64_t taken = kPlanIdleContextBytes;
    if (device.drives_display) {
        taken += device.paravirtual ? kPlanIdleWindowsDesktopBytes : kPlanIdleLinuxDesktopBytes;
    }
    return device.total_bytes > taken ? device.total_bytes - taken : 0;
}

DeviceClass plan_device_class(const PlanDeviceFacts& device) {
    // An explicit empty driver view: no driver L2 and no driver clocks (#612 step 10). Its readers
    // take the registry row's L2 through class_l2_bytes (board_of, the NVFP4 half-L2 rule, the
    // sparse MoE decode prefetch limit; #1082, #1084); l2_bytes itself stays 0.
    return board_class({.pci_device_id        = device.pci_device_id,
                        .major                = device.compute_capability / 10,
                        .minor                = device.compute_capability % 10,
                        .sms                  = device.sms,
                        .global_bytes         = static_cast<std::size_t>(device.total_bytes),
                        .driver               = BoardDriverView{},
                        .pci_subsystem_id     = device.pci_subsystem_id,
                        .pci_subsystem_unread = device.pci_subsystem_unread});
}

std::uint64_t plan_board_total_bytes(double vram_gib) noexcept {
    if (!(vram_gib > 0)) { return 0; }
    const long double bytes = static_cast<long double>(vram_gib) * 0.975L * kGiB;
    // Down to whole MiB.
    return static_cast<std::uint64_t>(bytes) >> 20 << 20;
}

// ---- Estimate.

std::uint64_t plan_kv_bytes_per_token(const PlanModelFacts& model, KvCacheStorage storage) {
    return static_cast<std::uint64_t>(model.full_kv_heads_total) *
           (vector_bytes(storage, model.full_key_dim, true) +
            vector_bytes(storage, model.full_value_dim, false));
}

std::uint64_t plan_ring_bytes_per_token(const PlanModelFacts& model, KvCacheStorage storage) {
    return static_cast<std::uint64_t>(model.sliding_kv_heads_total) *
           (vector_bytes(storage, model.sliding_key_dim, true) +
            vector_bytes(storage, model.sliding_value_dim, false));
}

std::uint64_t plan_state_bytes(const PlanModelFacts& model, RecurrentStateStorage storage) {
    const std::uint64_t element = storage == RecurrentStateStorage::FP32 ? 4 : 2;
    return model.recurrent_state_elements * element + model.recurrent_conv_bytes;
}

PlanRungBytes plan_rung_estimate(const PlanModelFacts& model, const PlanRung& rung,
                                 const EngineOptions& options, std::uint32_t concurrency) {
    PlanRungBytes out;
    const std::uint64_t chunk = std::min(rung.prefill_chunk, rung.max_context);
    out.kv                    = static_cast<std::uint64_t>(rung.kv_pages) * kAutomaticContextGrain *
             (plan_kv_bytes_per_token(model, options.kv_cache) + model.drafter_kv_bytes_per_token);
    const std::uint64_t sequences = static_cast<std::uint64_t>(concurrency) + rung.cached_states;
    out.states                    = sequences * plan_state_bytes(model, options.recurrent_state);
    if (model.sliding_layers != 0 && model.window != 0) {
        // The widest ring call as the layout takes it (sequence_bytes.cpp ring_decoder_widest_call
        // and ring_widest_call): the chunk, at most the context, never fewer columns than a
        // decode round's; a family with short rings (StateShape::ring_call) holds at most that
        // many. The ring is window + that call - 1 rows whatever the context, as the layout
        // allocates it (the attention requires them, #1266).
        // A round's columns as the layout's draft window takes them: the widest launch window
        // (resolved as the plan resolves them) and the anchor.
        const std::uint64_t round = workspace_round_columns(
            models::qwen3_5::detail::resolve_windows(
                options, models::qwen3_5::detail::family_copy_rounds(model.state.family),
                models::qwen3_5::detail::family_side_drafts(model.state.family)),
            1);
        const std::uint64_t widest = std::max<std::uint64_t>(chunk, round); // chunk <= context
        const std::uint64_t ring_call =
            model.state.ring_call != 0
                ? std::max<std::uint64_t>(std::min<std::uint64_t>(widest, model.state.ring_call),
                                          round)
                : widest;
        const std::uint64_t rows = model.window + ring_call - 1;
        out.rings = sequences * rows * plan_ring_bytes_per_token(model, options.sliding_kv_cache);
    }
    out.workspace = plan_workspace_estimate(model, rung, options, concurrency, nullptr,
                                            &out.workspace_basis);
    if (options.use_cuda_graph) {
        std::set<std::uint32_t> depths;
        if (options.speculative.backend != SpeculativeBackend::None) {
            depths.insert(options.speculative.draft_tokens);
            for (const std::uint32_t k : options.speculative.request_draft_tokens) {
                depths.insert(k);
            }
        }
        out.graphs = kPlanGraphBytesPerLane * concurrency * (1 + depths.size());
    }
    out.fixed = kPlanFixedRuntimeBytes;
    out.host_state_image =
        plan_state_bytes(model, options.recurrent_state) +
        (model.sliding_layers != 0 ? static_cast<std::uint64_t>(model.window) *
                                         plan_ring_bytes_per_token(model, options.sliding_kv_cache)
                                   : 0);
    return out;
}

namespace {
PlanWorkspaceQuery& workspace_query() {
    static PlanWorkspaceQuery query;
    return query;
}
} // namespace

void set_plan_workspace_query(PlanWorkspaceQuery query) { workspace_query() = std::move(query); }

namespace {
thread_local std::shared_ptr<void>* t_workspace_memo = nullptr; // the outermost scope's
} // namespace

ScopedPlanWorkspaceMemo::ScopedPlanWorkspaceMemo() {
    if (t_workspace_memo == nullptr) {
        t_workspace_memo = &memo_;
        outermost_       = true;
    }
}

ScopedPlanWorkspaceMemo::~ScopedPlanWorkspaceMemo() {
    if (outermost_) { t_workspace_memo = nullptr; }
}

std::shared_ptr<void>* plan_workspace_memo() noexcept { return t_workspace_memo; }

namespace {
PlanTokenizerQuery& tokenizer_query() {
    static PlanTokenizerQuery query;
    return query;
}
} // namespace

void set_plan_tokenizer_query(PlanTokenizerQuery query) { tokenizer_query() = std::move(query); }

std::optional<std::uint32_t> plan_tokenizer_tokens(const artifact::Reader& reader) {
    const PlanTokenizerQuery& query = tokenizer_query();
    if (!query) { return std::nullopt; }
    return query(reader);
}

namespace {
PlanMoeRouteQuery& moe_route_query() {
    static PlanMoeRouteQuery query;
    return query;
}
} // namespace

void set_plan_moe_route_query(PlanMoeRouteQuery query) { moe_route_query() = std::move(query); }

const PlanMoeRouteQuery& plan_moe_route_query() { return moe_route_query(); }

namespace {
PlanPrefillRouteQuery& prefill_route_query() {
    static PlanPrefillRouteQuery query;
    return query;
}
} // namespace

void set_plan_prefill_route_query(PlanPrefillRouteQuery query) {
    prefill_route_query() = std::move(query);
}

const PlanPrefillRouteQuery& plan_prefill_route_query() { return prefill_route_query(); }

std::uint64_t plan_workspace_estimate(const PlanModelFacts& model, const PlanRung& rung,
                                      const EngineOptions& options, std::uint32_t concurrency,
                                      const models::qwen3_5::detail::SequencePlanImpl* plan,
                                      std::string* basis, std::vector<WorkspaceRegion>* regions,
                                      std::uint64_t* signals) {
    if (regions != nullptr) { regions->clear(); }
    if (signals != nullptr) { *signals = 0; }
    std::string why;
    std::uint64_t added = 0; // the family's own terms beside the formula (PlanWorkspaceAnswer)
    if (const PlanWorkspaceQuery& query = workspace_query(); query) {
        PlanWorkspaceAnswer answer = query(model, rung, options, concurrency, plan);
        if (signals != nullptr) { *signals = answer.signals; }
        if (answer.bytes) {
            if (basis != nullptr) { *basis = answer.why.empty() ? "start" : "start: " + answer.why; }
            if (regions != nullptr) { *regions = std::move(answer.regions); }
            return *answer.bytes;
        }
        why   = std::move(answer.why);
        added = answer.added;
    }
    if (basis != nullptr) { *basis = why.empty() ? "formula" : "formula: " + why; }
    const std::uint64_t chunk = std::min(rung.prefill_chunk, rung.max_context);
    const std::uint64_t round = workspace_round_columns(options.speculative, concurrency);
    if (model.hidden == 0) { return (std::uint64_t{256} << 20) + added; }
    // About twelve hidden-wide BF16 rows a token (norms, residual, attention projections) and
    // three of the widest feed-forward it runs (catalog.h's estimate, checked on the RTX 4090
    // log of Qwen3.6 35B: 79 MiB at chunk 1024), and FP32 logits of every decode column.
    return chunk * (12ULL * model.hidden + 3ULL * model.ffn_active) * 2ULL +
           round * model.vocab * 4ULL + added;
}

PlanRungBytes plan_rung_bytes(const PlanModelFacts& model, const PlanRung& rung,
                              const EngineOptions& options, std::uint32_t concurrency,
                              bool kv_explicit) {
    namespace detail = models::qwen3_5::detail;
    if (!model.offline_bytes) {
        throw std::logic_error("plan_rung_bytes needs the facts of the model's state");
    }
    // The options a start plans this rung with (construct_or_plan, planned_at), its launch windows
    // resolved by the family's rule as the start's planner resolves them
    // (sequence_planning_inputs).
    const bool copy_rounds                   = detail::family_copy_rounds(model.state.family);
    const bool side_drafts                   = detail::family_side_drafts(model.state.family);
    EngineOptions planned                    = options;
    planned.max_context                      = rung.max_context;
    planned.max_concurrency                  = concurrency;
    planned.prefill_chunk                    = rung.prefill_chunk;
    planned.context_cache.device_state_slots = rung.cached_states;
    planned.speculative = detail::resolve_windows(planned, copy_rounds, side_drafts);
    const detail::SequencePlanningInputs inputs =
        detail::sequence_planning_inputs(planned, copy_rounds, 0, false, side_drafts);
    const detail::SequencePageRange range =
        detail::sequence_page_range(inputs.capacity, inputs.max_concurrency);
    // An automatic pool's pages are the planner's curve's (a start clamps them the same way); an
    // explicit --kv-capacity outside it is refused.
    const std::uint32_t pages =
        kv_explicit ? rung.kv_pages : std::clamp(rung.kv_pages, range.minimum, range.maximum);
    if (pages < range.minimum || pages > range.maximum) {
        throw std::invalid_argument(
            "kv_capacity is outside the usable range for max_context and max_concurrency");
    }
    const auto plan                       = detail::sequence_plan_shell(inputs, pages);
    const detail::PersistentLayout layout = detail::plan_persistent_layout(model.state, *plan);
    detail::plan_graph_allowance(*plan, false);

    PlanRungBytes out;
    out.kv             = layout.kv_payload_bytes;
    const auto& images = layout.state_images;
    if (images.linear) {
        for (const auto& region : images.linear->conv) { out.states += region.bytes; }
        for (const auto& region : images.linear->recurrent) { out.states += region.bytes; }
    }
    out.states += images.continuation_hidden.region.bytes;
    for (const auto& group : images.rings) {
        for (const auto* planes : {&group.k, &group.v, &group.k_scale, &group.v_scale}) {
            for (const auto& plane : *planes) { out.rings += plane.region.bytes; }
        }
    }
    if (images.dflash_local) {
        for (const auto* planes : {&images.dflash_local->k, &images.dflash_local->v}) {
            for (const auto& plane : *planes) { out.rings += plane.region.bytes; }
        }
    }
    const std::uint64_t held = out.kv + out.states + out.rings;
    if (held > layout.bytes) { throw std::logic_error("the persistent layout's regions overlap"); }
    out.fixed            = layout.bytes - held;
    out.graphs           = plan->graph_allowance_bytes;
    // The workspace's round logits over the resolved window's columns, as the start's are.
    std::uint64_t signals = 0;
    out.workspace         = plan_workspace_estimate(model, rung, planned, concurrency, plan.get(),
                                                    &out.workspace_basis, &out.workspace_regions, &signals);
    out.fixed += signals;
    out.host_state_image = images.host.image_bytes;
    return out;
}

// ---- Dry run.

double DryRunPlan::pool_contexts() const noexcept {
    const DryRunRung* c = chosen();
    if (c == nullptr) { return 0; }
    const std::uint32_t pages = plan_context_pages(c->rung.max_context);
    return pages == 0 ? 0 : static_cast<double>(c->rung.kv_pages) / pages;
}

bool DryRunPlan::private_contexts() const noexcept {
    const DryRunRung* c = chosen();
    if (c == nullptr || c->rung.survival) { return false; }
    return static_cast<std::uint64_t>(c->rung.kv_pages) >=
           static_cast<std::uint64_t>(plan_context_pages(c->rung.max_context)) * axes.concurrency;
}

namespace {

// normalize_engine_options' share the plan reads, for the family the facts name.
EngineOptions normalized_for_plan(EngineOptions options, const PlanModelFacts& model,
                                  int compute_capability) {
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.max_context == 0 && !options.max_context_automatic) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_chunk == 0) {
        throw std::invalid_argument("prefill chunk must be nonzero");
    }
    const std::optional<PlanFamilyStorage> family =
        plan_family_storage(model.model_type, compute_capability, options.activations);
    if (options.recurrent_state_automatic) {
        options.recurrent_state           = options.activations == ActivationMode::Exact || !family
                                                ? RecurrentStateStorage::FP32
                                                : family->recurrent;
        options.recurrent_state_automatic = false;
    }
    if (options.kv_cache_automatic) {
        options.kv_cache           = family ? family->kv : KvCacheStorage::BFloat16;
        options.kv_cache_automatic = false;
    }
    ContextCacheOptions& cache = options.context_cache;
    if (!cache.enabled) {
        cache.device_state_slots     = 0;
        cache.host_state_slots       = 0;
        cache.host_kv_capacity_bytes = 0;
        return options;
    }
    const std::uint32_t concurrency = options.max_concurrency;
    // (The count stays unset here as it was: construction resolves it.)
    const HostTierSpec tier = resolve_host_tier_spec(cache, concurrency, false);
    if (tier.sizing == HostTierSizing::Automatic) { cache.host_state_slots = tier.slots; }
    return options;
}

// The side drafts a start with `options` gives the rows of its launches, by depth and rows.
std::vector<SideDrafts> planned_side_drafts(const PlanModelFacts& model,
                                            const EngineOptions& options) {
    namespace detail = models::qwen3_5::detail;
    const SpeculativeOptions speculative =
        detail::resolve_windows(options, detail::family_copy_rounds(model.state.family),
                                detail::family_side_drafts(model.state.family));
    const auto shapes  = detail::launch_window_shapes(speculative, options.max_concurrency);
    const auto batches = detail::launch_window_batches(
        shapes, speculative.load, options.max_concurrency, options.max_concurrency);
    std::vector<SideDrafts> out;
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        for (std::uint32_t rows = 1; rows <= options.max_concurrency; ++rows) {
            if (shapes[i].sides == 0 || !detail::window_runs_batch(batches[i], rows)) { continue; }
            out.push_back({.draft_tokens = detail::window_chain(shapes[i]),
                           .rows         = rows,
                           .columns      = shapes[i].sides});
        }
    }
    return out;
}

// The class dry_run_plan sizes `device`'s rungs under (#829): a board known by its facts alone, its
// plan_device_class; a CUDA device other than this thread's current one, its own
// (plan_device_of_cuda reads a busy card without making it current, and the queries read the
// current device's class); nullopt: the current device's, read as it is.
std::optional<DeviceClass> sizing_class(const PlanDeviceFacts& device) {
    if (device.cuda_device < 0) {
        if (device.compute_capability == 0 || device.sms == 0) { return std::nullopt; }
        return plan_device_class(device);
    }
    if (current_device_ordinal_or_none() == device.cuda_device) { return std::nullopt; }
    try {
        return device_class(device.cuda_device);
    } catch (const std::exception&) {
        return std::nullopt; // a device that cannot be read now: the queries read as they find it
    }
}

} // namespace

namespace {

DryRunPlan dry_run_plan_placed(const PlanModelFacts& model, const PlanDeviceFacts& device,
                               EngineOptions options) {
    // The registered queries sizing the rungs read the device class: `device`'s (#829).
    std::optional<ScopedDeviceClass> board;
    if (std::optional<DeviceClass> sizing = sizing_class(device)) {
        board.emplace(std::move(*sizing));
    }
    DryRunPlan out;
    out.total_bytes   = device.total_bytes;
    out.free_measured = device.free_bytes.has_value();
    out.free_bytes    = device.free_bytes.value_or(plan_idle_free_bytes(device));
    // The weights a start uploads for these options: the MTP layers only under MTP, the model's
    // own DFlash drafter only under DFlash (the family load reads only the component the
    // speculation names).
    const SpeculativeBackend backend = options.speculative.backend;
    // The proposal head only when it drafts: asked for, or under a drafter it serves with no
    // separate one in its place (product::model_draft_head).
    const std::uint64_t unloaded =
        (backend != SpeculativeBackend::Mtp ? model.mtp_bytes : 0) +
        (backend != SpeculativeBackend::DFlash && backend != SpeculativeBackend::DFlash2
             ? model.own_drafter_bytes
             : 0) +
        (options.speculative.proposal_head == ProposalHead::Optimized ||
                 (options.speculative.drafter.empty() && model.proposal_serves(backend))
             ? 0
             : model.proposal_bytes);
    out.weight_bytes = (model.weight_bytes > unloaded ? model.weight_bytes - unloaded : 0) +
                       model.drafter_bytes + (options.enable_vision ? model.vision_bytes : 0);
    out.free_after_weights =
        out.free_bytes > out.weight_bytes ? out.free_bytes - out.weight_bytes : 0;
    if (!model.known()) {
        out.reason = "the model's shape is unknown (no context length or attention geometry in "
                     "its header or config): the plan needs the start";
        return out;
    }
    options       = normalized_for_plan(std::move(options), model, device.compute_capability);
    out.kv_cache  = options.kv_cache;
    out.recurrent = options.recurrent_state;
    out.side_drafts = planned_side_drafts(model, options);

    // The bytes' basis: the family planner's byte functions when the facts name the state whole
    // (and, for a DFlash plan, its drafter's).
    const bool masked_draft = options.speculative.backend == SpeculativeBackend::DFlash ||
                              options.speculative.backend == SpeculativeBackend::DFlash2;
    bool family_planner = model.offline_bytes;
    if (!family_planner) {
        out.estimate_reason = model.offline_reason.empty()
                                  ? "the facts do not name the model's state"
                                  : model.offline_reason;
    } else if (masked_draft && !model.state.drafter) {
        family_planner = false;
        out.estimate_reason =
            "the DFlash drafter's shape is unknown: its KV and ring are estimated";
    }
    if (family_planner) {
        // What the family refuses before any plan (its storage, its drafter).
        try {
            models::qwen3_5::detail::validate_state_storage(model.state, options);
            if (masked_draft && model.state.family == models::StateFamily::Qwen35 &&
                (options.speculative.backend == SpeculativeBackend::DFlash2) !=
                    model.state.drafter->dflash2) {
                throw std::invalid_argument(
                    "selected masked draft backend is not supported by this target");
            }
        } catch (const std::invalid_argument& refusal) {
            out.reason = refusal.what();
            return out;
        }
        out.estimate_basis  = "family_planner";
        out.estimate_reason = "the family planner's persistent state and graph allowance; the "
                              "workspace estimated (its Op scratch the bound weights' routes size)";
    }

    ContextCacheOptions& cache = options.context_cache;
    // An automatic Host tier on a GPU sharing the host's memory is off (construct_or_plan).
    const HostTierSpec tier =
        resolve_host_tier_spec(cache, options.max_concurrency, device.integrated);
    if (tier.sizing == HostTierSizing::Automatic) {
        cache.host_state_slots       = tier.slots;
        cache.host_kv_capacity_bytes = static_cast<std::size_t>(tier.kv_bytes);
    }
    const bool host_states            = tier.slots != 0;
    const std::uint64_t class_reserve = plan_class_reserve(
        device.total_bytes, device.paravirtual, device.drives_display, device.integrated);
    const DeviceClass card = plan_device_class(device);
    out.axes               = plan_axes(options, model.native_context, host_states, class_reserve,
                                       plan_warm_up_allowance(card, model.experts != 0), model.experts,
                                       model.experts_used, model.model_type);
    out.margins            = plan_margins(out.axes);

    // The Host tier's pinning (2 MiB of page tables per pinned GiB), from a rung's StateImage as
    // the planner's host_state_image_bytes gives it.
    const auto pin_bytes_of = [&](const PlanRungBytes& b) -> std::uint64_t {
        if (!cache.enabled) { return 0; }
        const std::uint64_t pinned =
            cache.host_kv_capacity_bytes +
            (cache.host_state_slots != 0
                 ? b.host_state_image * static_cast<std::uint64_t>(cache.host_state_slots)
                 : 0ULL);
        return pinned >> 9;
    };
    const auto bytes_of = [&](const PlanRung& rung, std::uint32_t concurrency,
                              bool kv_explicit) -> std::optional<PlanRungBytes> {
        if (!family_planner) { return plan_rung_estimate(model, rung, options, concurrency); }
        return plan_rung_bytes(model, rung, options, concurrency, kv_explicit);
    };

    struct Built {
        std::vector<PlanRung> rungs;
        std::vector<std::optional<PlanRungBytes>> bytes;
    };

    // A ladder of a concurrency (`pins`: the served one), as a start builds it: a shape the family
    // cannot lay out is the user's option at the top rung of the served ladder (refused), and is
    // skipped anywhere else.
    const auto build = [&](std::uint32_t concurrency, bool pins, bool chunk_pinned) {
        const bool kv_explicit = pins && !out.axes.kv_automatic;
        const std::vector<PlanRung> candidates =
            plan_ladder(plan_ladder_inputs(out.axes, concurrency, pins, chunk_pinned));
        const auto bytes_at = [&](const PlanRung& rung, bool top) -> std::optional<PlanRungBytes> {
            try {
                return bytes_of(rung, concurrency, kv_explicit);
            } catch (const std::invalid_argument&) {
                if (top) { throw; }
            } catch (const std::overflow_error&) {
                if (top) { throw; }
            }
            return std::nullopt;
        };
        std::vector<std::optional<PlanRungBytes>> candidate_bytes;
        candidate_bytes.reserve(candidates.size());
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            candidate_bytes.push_back(bytes_at(candidates[i], pins && i == 0));
        }
        Built built;
        built.rungs = prune_plan_ladder(candidates, [&](std::size_t index) {
            return candidate_bytes[index]
                       ? std::optional<std::uint64_t>(candidate_bytes[index]->total())
                       : std::nullopt;
        });
        // A kept rung that is a candidate as it was takes the bytes laid out for it above (#1400:
        // each layout is a family planner's whole persistent layout); a rung the pruning changed,
        // or one without bytes at the top of the served ladder (its refusal is thrown there), is
        // laid out again.
        for (std::size_t i = 0; i < built.rungs.size(); ++i) {
            const bool top  = pins && i == 0;
            const auto same = std::find(candidates.begin(), candidates.end(), built.rungs[i]) -
                              candidates.begin();
            if (static_cast<std::size_t>(same) < candidates.size() &&
                candidate_bytes[static_cast<std::size_t>(same)] && (!top || same == 0)) {
                built.bytes.push_back(candidate_bytes[static_cast<std::size_t>(same)]);
                continue;
            }
            built.bytes.push_back(bytes_at(built.rungs[i], top));
        }
        return built;
    };
    const auto cost_of = [&](const Built& built) {
        return PlanRungCostFn(
            [&built, &pin_bytes_of](std::size_t index) -> std::optional<PlanRungCost> {
                const std::optional<PlanRungBytes>& b = built.bytes.at(index);
                if (!b) { return std::nullopt; }
                return PlanRungCost{.bytes      = b->total(),
                                    .held_bytes = b->total() - b->graphs,
                                    .pin_bytes  = pin_bytes_of(*b)};
            });
    };

    const bool chunk_pinned = !out.axes.chunk_automatic;
    Built served;
    try {
        served = build(out.axes.concurrency, true, chunk_pinned);
    } catch (const std::exception& refusal) { // the family refuses the asked shape
        out.reason = refusal.what();
        return out;
    }
    const PlanRungCostFn cost = cost_of(served);
    for (std::size_t index = 0; index < served.rungs.size(); ++index) {
        const PlanRung& rung = served.rungs[index];
        const std::optional<PlanRungCost> c = cost(index);
        out.ladder.push_back(DryRunRung{
            .rung   = rung,
            .bytes  = served.bytes[index].value_or(PlanRungBytes{}),
            .needed = c ? plan_needed_bytes(*c, out.margins,
                                            rung.survival ? PlanReserve::Soft : PlanReserve::Kept)
                        : 0});
    }
    out.planned = true;
    const std::optional<PlanSelection> selected =
        select_plan_rung(served.rungs, cost, out.free_after_weights, out.margins);
    if (selected) {
        out.fits    = true;
        out.rung    = selected->rung;
        out.reserve = selected->reserve;
        return out;
    }
    // Nothing fits: why, and what fits instead as a start's refusal advises it.
    const PlanMargins advice = plan_advice_margins(out.axes);
    const bool pinned =
        !out.axes.context_automatic || !out.axes.kv_automatic || out.axes.states_pinned.has_value();
    out.fits_instead =
        plan_fits_instead(
            out.axes.concurrency, out.axes.context_ceiling, pinned, chunk_pinned,
            [&](std::uint32_t concurrency, bool chunk_kept) -> std::optional<std::uint32_t> {
                const Built ladder = build(concurrency, false, chunk_kept);
                const std::optional<PlanSelection> fit =
                    select_plan_rung(ladder.rungs, cost_of(ladder), out.free_after_weights, advice);
                if (!fit) { return std::nullopt; }
                return ladder.rungs[fit->rung].max_context;
            })
            .fits;
    const DryRunRung& last = out.ladder.back();
    if (out.weight_bytes >= out.free_bytes) {
        out.reason = "the weights (" + gib_text(out.weight_bytes) + ") do not fit the " +
                     gib_text(out.free_bytes) + " the card has free";
    } else {
        const std::optional<PlanRungCost> low = cost(served.rungs.size() - 1);
        const std::uint64_t tier =
            low ? plan_needed_bytes(*low, out.margins,
                                    out.margins.allowance != 0 ? PlanReserve::WarmUp
                                                               : PlanReserve::Soft)
                : 0;
        out.reason = "beside the weights (" + gib_text(out.weight_bytes) + ") the smallest plan, " +
                     describe_plan_rung(last.rung, out.axes.concurrency) + ", needs " +
                     gib_text(tier) + "; " + gib_text(out.free_after_weights) + " is free, " +
                     gib_text(tier > out.free_after_weights ? tier - out.free_after_weights : 0) +
                     " more is needed";
    }
    return out;
}

// Auto expert offload: the context a request keeps at least beside the cache (tokens), and the
// slack left beyond the rung that holds it a lane of concurrency: the kernel warm-up keeps more
// than the rung's allowance (RTX 4070 Ti, Qwen4 UD-Q4_K_M, --max-concurrency 8: 608 MiB kept
// against a 64 MiB allowance moved the plan from rung 133 to 164).
constexpr std::uint32_t kExpertOffloadContext   = 32768;
constexpr std::uint64_t kExpertOffloadSlack     = std::uint64_t{256} << 20;
constexpr std::uint64_t kExpertOffloadSlackLane = std::uint64_t{80} << 20;

DryRunPlan dry_run_plan_tables(const PlanModelFacts& model, const PlanDeviceFacts& device,
                               EngineOptions options);

// Expert offload (EngineOptions::expert_offload, models/common/expert_cache.h): the
// routed experts live in mapped host memory and the Device holds the expert cache and its staging
// slots in their place. Returns the cache's bytes (0 without offload) and leaves `model` as the
// Device holds it. The cache: expert_cache_mib under Fixed; under Auto what the plan leaves free
// beside a rung of kExpertOffloadContext tokens.
std::uint64_t place_expert_offload(PlanModelFacts& model, const PlanDeviceFacts& device,
                                   const EngineOptions& options) {
    if (options.expert_offload == ExpertOffload::Off) { return 0; }
    const std::uint64_t routed = model.routed_expert_bytes + model.mtp_routed_expert_bytes;
    if (routed == 0 || routed >= model.weight_bytes) { return 0; }
    const std::uint64_t rest = model.weight_bytes - routed;
    // Staging (expert_cache.h, kExpertStagingSlots): a slot for each expert of the largest layer
    // (Qwen4-35B-A3B: 256, Gemma 4 26B-A4B: 128), that is one layer's bank, and the call tables.
    // Without the layers' facts (a split GGUF's part), Qwen4-35B-A3B's geometry: 41 x 256 experts.
    std::uint64_t bank = 256 * (routed / 10496 + 1536);
    if (!model.expert_layers.empty()) {
        bank = 0;
        for (const auto& group : model.expert_layers) {
            if (group.layers != 0) { bank = std::max(bank, group.bytes / group.layers); }
        }
    }
    const std::uint64_t staging = bank + (std::uint64_t{160} << 20);
    std::uint64_t cache         = 0;
    if (options.expert_offload == ExpertOffload::Fixed) {
        cache = std::min(std::uint64_t{options.expert_cache_mib} << 20, routed);
    } else {
        // Auto: the plan without a cache prices its ladder at this card; the cache takes what
        // is free beyond the cheapest rung that still holds kExpertOffloadContext tokens a
        // request (or the asked ceiling, when lower) at the asked chunk and concurrency, so the
        // cache never starves the KV of what the requests need (a fixed 2.5 GiB reserve left the
        // RTX 4070 Ti 8K tokens at --max-concurrency 8: the wider calls' workspace and graphs).
        PlanModelFacts bare    = model;
        bare.weight_bytes      = rest + staging;
        bare.mtp_bytes         = model.mtp_bytes > model.mtp_routed_expert_bytes
                                     ? model.mtp_bytes - model.mtp_routed_expert_bytes
                                     : 0;
        const DryRunPlan probe = dry_run_plan_tables(bare, device, options);
        const std::uint32_t target =
            probe.axes.context_ceiling != 0
                ? std::min(kExpertOffloadContext, probe.axes.context_ceiling)
                : kExpertOffloadContext;
        std::optional<std::uint64_t> needed;
        for (const auto& r : probe.ladder) {
            if (r.rung.survival || r.rung.max_context < target ||
                r.rung.prefill_chunk < std::min(options.prefill_chunk, probe.axes.prefill_chunk)) {
                continue;
            }
            needed = needed ? std::min(*needed, r.needed) : r.needed;
        }
        const std::uint64_t slack =
            kExpertOffloadSlack + kExpertOffloadSlackLane * std::max(1U, options.max_concurrency);
        if (needed && probe.free_after_weights > *needed + slack) {
            cache = std::min(probe.free_after_weights - *needed - slack, routed);
        }
    }
    model.weight_bytes = rest + cache + staging;
    // The MTP layer's routed experts left with the others: what an unloaded MTP takes off the
    // Device is its remaining bytes only.
    model.mtp_bytes = model.mtp_bytes > model.mtp_routed_expert_bytes
                          ? model.mtp_bytes - model.mtp_routed_expert_bytes
                          : 0;
    return cache;
}

// The plan with the model's host table placed (dry_run_plan, after the expert offload).
DryRunPlan dry_run_plan_tables(const PlanModelFacts& model, const PlanDeviceFacts& device,
                               EngineOptions options) {
    // Its ladders, the fits-instead advice's and both host table placements lay out many rungs
    // alike (#1505).
    const ScopedPlanWorkspaceMemo memo;
    if (model.host_table_bytes == 0 || model.host_table_bytes > model.weight_bytes) {
        return dry_run_plan_placed(model, device, std::move(options));
    }
    // The host table lives in pinned host memory the Device reads in place: a lookup table of
    // 16 rows a token (~1.2 KB a decode round) is no use of Device memory, which goes to the KV
    // instead. Where the host cannot pin it now (#1373) it stays in the artifact's file, its rows
    // read a call at a time through a RAM row cache (Disk; the Device holds only the staged rows
    // of the widest call, kDiskTableStagingBytes). The Device holds it only when asked
    // (--host-table device; the engine loads it so).
    const HostTablePlacement forced          = options.host_table;
    const std::optional<std::uint64_t> limit = device.host_pin_limit;
    const bool ram_short                     = limit.has_value() && model.host_table_bytes > *limit;
    if (forced == HostTablePlacement::Device) {
        DryRunPlan on_device           = dry_run_plan_placed(model, device, std::move(options));
        on_device.host_table_placement = "device";
        on_device.host_pin_limit       = limit;
        return on_device;
    }
    const bool disk =
        forced == HostTablePlacement::Disk || (forced == HostTablePlacement::Auto && ram_short);
    PlanModelFacts off_device = model;
    off_device.weight_bytes -= model.host_table_bytes;
    if (disk) { off_device.weight_bytes += kDiskTableStagingBytes; }
    DryRunPlan out           = dry_run_plan_placed(off_device, device, std::move(options));
    out.host_table_placement = disk ? "disk" : "host";
    out.host_table_bytes     = model.host_table_bytes;
    out.host_pin_limit       = limit;
    // Refused only where the table's RAM is what stops it: a plan that does not fit the card
    // even with the table off it keeps its own reason (the card is the limit).
    out.host_ram_short = ram_short && !disk;
    if (out.host_ram_short && out.fits) {
        out.fits         = false;
        out.refused_code = "host_ram_short";
        out.fits_instead.clear(); // priced with the table on the host, which cannot pin it
        out.reason = "the model's host table (" + gib_text(model.host_table_bytes) +
                     ") is read from pinned system RAM, and this machine can pin " +
                     gib_text(*limit) +
                     " now: close programs to free RAM, or pass --host-table disk (its rows read "
                     "from the disk a call at a time)";
    }
    return out;
}

// Under expert offload, the routed layers' banks the host can pin (#1574): in layer order while
// the pin limit, less the pinned host table and a bounce of the largest layer's bank, holds them;
// the rest stay in the artifact's file. Without the layers' facts, Qwen4-35B-A3B's geometry (41
// layers of the routed bytes).
void place_expert_banks(DryRunPlan& out, const PlanModelFacts& model,
                        std::optional<std::uint64_t> limit) {
    const std::uint64_t routed = model.routed_expert_bytes + model.mtp_routed_expert_bytes;
    if (routed == 0) { return; }
    // In layer order: the loader pins a numeric prefix (codex on #1586: kinds expanded put a
    // mixed-format model's small layers first and underestimated the prefix it pins).
    std::vector<std::uint64_t> layers = model.routed_layer_bytes;
    for (const auto& group :
         layers.empty() ? model.expert_layers : std::vector<PlanExpertLayers>{}) {
        for (std::uint32_t i = 0; i < group.layers; ++i) {
            layers.push_back(group.bytes / group.layers);
        }
    }
    if (layers.empty()) { layers.assign(41, routed / 41); }
    // The MTP block's routed experts where the layers' facts leave them out: the binding counts
    // it as the last routed layer (models::LoadOptions::expert_file_layers).
    const std::uint64_t listed = std::accumulate(layers.begin(), layers.end(), std::uint64_t{0});
    if (listed < routed) { layers.push_back(routed - listed); }
    const std::uint64_t largest = *std::max_element(layers.begin(), layers.end());
    out.expert_bank_layers      = static_cast<std::uint32_t>(layers.size());
    if (!limit) {
        for (const auto bytes : layers) { out.expert_pinned_bytes += bytes; }
        return;
    }
    const std::uint64_t table = out.host_table_placement == "host" ? out.host_table_bytes : 0;
    const std::uint64_t all   = std::accumulate(layers.begin(), layers.end(), std::uint64_t{0});
    if (table + all <= *limit) {
        out.expert_pinned_bytes = all;
        return;
    }
    out.expert_fetch_bounce_bytes = largest;
    const std::uint64_t budget =
        *limit > table + largest ? *limit - table - largest : std::uint64_t{0};
    std::uint32_t pinned = 0;
    for (const auto bytes : layers) {
        if (out.expert_pinned_bytes + bytes > budget) { break; }
        out.expert_pinned_bytes += bytes;
        ++pinned;
    }
    out.expert_file_layers = out.expert_bank_layers - pinned;
}

} // namespace

DryRunPlan dry_run_plan(const PlanModelFacts& model_in, const PlanDeviceFacts& device,
                        EngineOptions options) {
    PlanModelFacts model      = model_in;
    const std::uint64_t cache = place_expert_offload(model, device, options);
    const bool offload        = options.expert_offload != ExpertOffload::Off;
    DryRunPlan out            = dry_run_plan_tables(model, device, std::move(options));
    out.expert_cache_mib      = offload ? std::optional<std::uint32_t>(cache >> 20) : std::nullopt;
    if (offload) { place_expert_banks(out, model_in, device.host_pin_limit); }
    return out;
}
} // namespace ninferno::runtime
