#include "serve/generation_service.h"
#include "serve/auto_pool.h"

#include "product/media_acquire/acquire.h"
#include "product/plan/plan_choice.h"
#include "product/plan/plan_facts.h"
#include "product/speculative_options.h"
#include "core/device_class.h"
#include "runtime/engine/plan_ladder.h"
#include "spec/gpu_identity.h"
#include "spec/offload_price.h"
#include "spec/pairs.h"
#include "serve/request_validation.h"
#include "serve/translate.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace ninferno::serve {

struct RequestCapacity {
    explicit RequestCapacity(std::size_t limit) : maximum(limit) {}

    std::mutex mutex;
    std::size_t active = 0;
    const std::size_t maximum;
};

struct RequestLifetime {
    RequestLifetime(std::shared_ptr<RequestCapacity> owner,
                    std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point limit)
        : capacity(std::move(owner)), started(begin), deadline(limit) {}

    ~RequestLifetime() {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
    }

    std::shared_ptr<RequestCapacity> capacity;
    std::chrono::steady_clock::time_point started;
    std::chrono::steady_clock::time_point deadline;
};

ApiError request_error_to_api_error(const ninferno::RequestError& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninferno::RequestErrorKind::ContextLengthExceeded:
        error.status = 400;
        error.code   = "context_length_exceeded";
        // Agent harnesses compact and retry only on an overflow they recognise, by its text:
        // Anthropic's "prompt is too long" (Claude Code) and llama.cpp's "exceeds the available
        // context size" (Pi and others). The capacity details follow.
        error.message = std::string(kContextOverflowPhrase) + exception.what();
        break;
    case ninferno::RequestErrorKind::ThinkingBudgetCapacityInsufficient:
        error.param.clear();
        error.status = 400;
        error.code   = "thinking_budget_capacity_insufficient";
        break;
    case ninferno::RequestErrorKind::MediaBudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninferno::RequestErrorKind::InvalidMedia:
        error.status = 400;
        error.code   = "invalid_media";
        break;
    case ninferno::RequestErrorKind::Overloaded:
        error.param.clear();
        error.status = 429;
        error.type   = "rate_limit_error";
        error.code   = "server_overloaded";
        break;
    case ninferno::RequestErrorKind::QueueTimeout:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninferno::RequestErrorKind::Cancelled:
        error.param.clear();
        error.status = 499;
        error.type   = "request_cancelled";
        error.code   = "client_disconnected";
        break;
    case ninferno::RequestErrorKind::Unavailable:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "service_unavailable";
        break;
    case ninferno::RequestErrorKind::NumericalFailure:
        error.param.clear();
        error.status = 500;
        error.type   = "server_error";
        error.code   = "numerical_failure";
        break;
    }
    return error;
}

namespace {

using Clock = std::chrono::steady_clock;

// What a numerical failure's message adds: what ran, so the report says where to look (the
// kernels of these weight formats on this GPU class, or the artifact itself).
std::string numerical_failure_context(const ninferno::LoadSummary& load) {
    std::string formats;
    for (const std::string& format : load.weight_formats) {
        formats += (formats.empty() ? "" : ",") + format;
    }
    return " (model " + load.model_name + ", " + load.architecture + ", weights " +
           (formats.empty() ? std::string("unknown") : formats) + ", GPU class " + load.gpu_class +
           "). Other requests are unaffected. A repeat on the same prompt points at a kernel route "
           "of these weight formats on this GPU class or at a damaged artifact: reconvert the "
           "model, or report the line above with the request log.";
}

[[noreturn]] void throw_preparation_cancelled();

[[noreturn]] void throw_media_error(const ninferno::product::media_acquire::Error& exception) {
    ApiError error;
    error.param   = "messages";
    error.message = exception.what();
    switch (exception.kind()) {
    case ninferno::product::media_acquire::ErrorKind::BudgetExceeded:
        error.status = 400;
        error.code   = "media_budget_exceeded";
        break;
    case ninferno::product::media_acquire::ErrorKind::RemoteRejected:
        error.status = 400;
        error.code   = "invalid_media_url";
        break;
    case ninferno::product::media_acquire::ErrorKind::RemoteUnavailable:
        error.status = 502;
        error.type   = "server_error";
        error.code   = "media_fetch_failed";
        break;
    case ninferno::product::media_acquire::ErrorKind::RemoteTimeout:
        error.status = 504;
        error.type   = "server_error";
        error.code   = "media_fetch_timeout";
        break;
    case ninferno::product::media_acquire::ErrorKind::DeadlineExceeded:
        error.param.clear();
        error.status = 503;
        error.type   = "server_error";
        error.code   = "request_queue_timeout";
        break;
    case ninferno::product::media_acquire::ErrorKind::Cancelled:
        throw_preparation_cancelled();
    }
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_invalid_input(const std::exception& exception, const char* code) {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = code;
    error.message = exception.what();
    throw ApiException(std::move(error));
}

[[noreturn]] void throw_preparation_cancelled() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected during media preparation";
    throw ApiException(std::move(error));
}

ninferno::OwnedMedia acquire_media(const ContentPart& part, Clock::time_point deadline,
                                   const std::function<bool()>& is_cancelled,
                                   std::size_t& remaining_bytes, const ServeOptions& options) {
    require_remote_media_allowed(part, options);
    const bool allow_remote = remote_media_enabled(options);
    if (remaining_bytes == 0) {
        throw_media_error(ninferno::product::media_acquire::Error(
            ninferno::product::media_acquire::ErrorKind::BudgetExceeded,
            "request media exceeds aggregate byte limit"));
    }
    ninferno::product::media_acquire::Policy policy;
    policy.max_bytes    = std::min(policy.max_bytes, remaining_bytes);
    policy.allow_remote = allow_remote;
    policy.deadline     = deadline;
    policy.is_cancelled = is_cancelled;
    std::vector<std::uint8_t> source_bytes;
    try {
        source_bytes = ninferno::product::media_acquire::acquire_bytes(part.source, policy);
    } catch (const ninferno::product::media_acquire::Error& exception) {
        throw_media_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_media");
    }

    remaining_bytes -= source_bytes.size();
    ninferno::OwnedMedia media;
    media.kind =
        part.kind == ContentKind::Image ? ninferno::MediaKind::Image : ninferno::MediaKind::Video;
    media.media_type = part.source.media_type;
    switch (part.source.kind) {
    case ninferno::product::media_acquire::SourceKind::Path:
    case ninferno::product::media_acquire::SourceKind::Url:
        media.source_name = part.source.value;
        break;
    case ninferno::product::media_acquire::SourceKind::Data:
        media.source_name = "inline-data";
        break;
    case ninferno::product::media_acquire::SourceKind::Bytes:
        media.source_name = "inline-bytes";
        break;
    }
    media.bytes               = std::move(source_bytes);
    media.image_resize_policy = part.image_resize_policy;
    return media;
}

[[noreturn]] void throw_request_error(const ninferno::RequestError& exception) {
    throw ApiException(request_error_to_api_error(exception));
}

void check_preparation_control(Clock::time_point deadline,
                               const std::function<bool()>& is_cancelled) {
    if (is_cancelled && is_cancelled()) { throw_preparation_cancelled(); }
    if (Clock::now() >= deadline) {
        throw_request_error(ninferno::RequestError(RequestErrorKind::QueueTimeout,
                                                 "inference request expired during preparation"));
    }
}

// The engine's log probabilities with each token's bytes.
std::vector<ServedLogprob> served_logprobs(const ninferno::Engine& engine,
                                           const std::vector<ninferno::GeneratedLogprob>& entries) {
    std::vector<ninferno::TokenId> ids;
    for (const ninferno::GeneratedLogprob& entry : entries) {
        ids.push_back(entry.token);
        for (const ninferno::TokenLogprob& alternative : entry.top) {
            ids.push_back(alternative.token);
        }
    }
    std::vector<std::string> bytes = engine.token_bytes(ids);
    std::vector<ServedLogprob> out;
    out.reserve(entries.size());
    std::size_t next = 0;
    for (const ninferno::GeneratedLogprob& entry : entries) {
        ServedLogprob served{.bytes = std::move(bytes[next++]), .logprob = entry.logprob};
        served.top.reserve(entry.top.size());
        for (const ninferno::TokenLogprob& alternative : entry.top) {
            served.top.push_back(
                ServedTokenLogprob{.bytes = std::move(bytes[next++]), .logprob = alternative.logprob});
        }
        out.push_back(std::move(served));
    }
    return out;
}

class ServiceOutputSink final : public ninferno::OutputSink {
public:
    ServiceOutputSink(const StreamSink& sink, const ninferno::Engine& engine)
        : sink_(&sink), engine_(&engine) {}

    void start(ninferno::GenerationStart start) override {
        if (sink_->on_start) { sink_->on_start(start); }
    }

    void progress(ninferno::PromptProgress progress) override {
        if (sink_->on_progress) { sink_->on_progress(progress); }
    }

    void timing(ninferno::GenerationTimingObservation timing) override {
        if (sink_->on_timing) { sink_->on_timing(timing); }
    }

    void publish(ninferno::OutputDelta delta) override {
        if (delta.text.empty()) { return; }
        if (delta.channel == ninferno::OutputChannel::Reasoning) {
            if (sink_->on_reasoning) { sink_->on_reasoning(delta.text); }
        } else {
            if (sink_->on_content) { sink_->on_content(delta.text); }
        }
    }

    void tool_call(ninferno::ToolCallDelta delta) override {
        if (sink_->on_tool_call) { sink_->on_tool_call(delta); }
    }

    void logprobs(std::vector<ninferno::GeneratedLogprob> entries) override {
        if (sink_->on_logprobs && !entries.empty()) {
            sink_->on_logprobs(served_logprobs(*engine_, entries));
        }
    }

private:
    const StreamSink* sink_          = nullptr;
    const ninferno::Engine* engine_ = nullptr;
};

// A same-session follow-up consumes the previous turn's continuation, and its own turn closure
// replaces the previous one, so while it runs no checkpoint is left where the conversation
// branched: an edited or replaced last message re-read the whole conversation
// (ValerioDolci/capy-flash#3). A private long-anchor opportunity at the boundary before the
// final message makes the prefill capture that branch point; the Engine keeps and replaces it
// as an explicit anchor, within its per-continuation anchor limit. Client markers keep their
// slots: the anchor takes a free one, and none where a marker already sits.
void add_turn_anchor(ninferno::PromptInput& input) {
    if (input.messages.size() < 2 ||
        input.context_cache.markers.size() >= ninferno::kMaximumExplicitPromptCacheMarkers) {
        return;
    }
    const auto boundary = static_cast<std::uint32_t>(input.messages.size() - 1U);
    for (const PromptCacheMarker& marker : input.context_cache.markers) {
        if (marker.location == ninferno::PromptCacheMarkerLocation::MessageBoundary &&
            marker.after_message_count == boundary) {
            return;
        }
    }
    input.context_cache.markers.push_back(PromptCacheMarker{
        .after_message_count = boundary,
        .kind                = ninferno::PromptCacheMarkerKind::PrivateLongAnchor,
        .evidence            = ninferno::SharedCandidateEvidence::None,
        .location            = ninferno::PromptCacheMarkerLocation::MessageBoundary,
    });
}

// A --spec auto fallback that a capacity refusal forced, for the decision fingerprint: the free
// memory chose it, so it is taint (sources and taint "spec_fit_fallback"; successive fallbacks
// join with "+").
void mark_fit_fallback(SpeculativeOptions& speculative, std::string_view label) {
    std::string& value = speculative.decision_sources["spec_fit_fallback"];
    value += (value.empty() ? "" : "+") + std::string(label);
}

} // namespace

std::string speculation_fallback(const GenerationMetrics& metrics, std::string_view startup) {
    if (metrics.speculative_context_plain) { return "context_plain"; }
    if (metrics.speculative_load_plain) { return "load_plain"; }
    if (metrics.speculative_watchdog_tripped) { return "watchdog_plain"; }
    if (metrics.speculative_step_downs != 0) { return "step_down"; }
    return startup.empty() ? std::string("none") : std::string(startup);
}

std::string auto_plain_reason(const std::string& refused, const std::string& why,
                              bool prefill_chunk_explicit) {
    return "--spec auto (" + refused +
           ") does not fit on this device, so the server decodes "
           "plainly (" +
           why + ")" +
           (prefill_chunk_explicit
                ? "; with --prefill-chunk left automatic the server also narrows the chunk "
                  "before it decodes plainly"
                : "");
}

std::string auto_then_plain_refusal(const std::string& refused, const std::string& plain) {
    return "--spec auto (" + refused +
           ") does not fit on this device, and plain decode does not fit either: " + plain;
}

// The full contexts of an automatic KV pool's tokens (0 when the pool is explicit).
std::uint32_t whole_contexts(const ninferno::MemorySummary& memory) {
    if (memory.kv_capacity_mode != ninferno::KvCapacityMode::Automatic || memory.max_context == 0) {
        return 0;
    }
    return static_cast<std::uint32_t>(memory.kv_capacity / memory.max_context);
}

// The full contexts the pool rule weighs a drafter's pool by (0 where it does not apply): an
// automatic KV pool's, at an asked context or an automatic one on a survival rung. An automatic
// context elsewhere was sized with the pool, not the other way round; on a survival rung it fell
// below the plan's floor beside the drafter, and the rule weighs that pool against plain decode's
// trial (#1597: RTX 2080 SUPER, gemma-4-12b Q4_K_M at --max-concurrency 8, mtp:5 served on rung
// 194, 1,024 tokens x 1 context, refusing longer prompts: 145 tok/s at C1, C4 and C8 alike).
std::uint32_t pool_contexts(const ninferno::MemorySummary& memory) {
    if (memory.max_context_automatic && !memory.plan.chosen.survival) { return 0; }
    return whole_contexts(memory);
}

// The pool as the pool rule reads it: its full contexts, its KV tokens, the asked context and the
// prefill chunk of its plan's rung (the Program's where no plan says it: a plan read before its
// build, pool_fit(PlanSummary), has no Program yet) (none where the pool is explicit).
product::PoolSize pool_size(const ninferno::MemorySummary& memory) {
    const std::uint32_t contexts = whole_contexts(memory);
    if (contexts == 0) { return {}; }
    return {.contexts    = contexts,
            .tokens      = memory.kv_capacity,
            .context     = static_cast<std::uint32_t>(memory.max_context),
            .survival    = memory.plan.chosen.survival,
            .chunk       = memory.plan.chosen.prefill_chunk != 0
                               ? memory.plan.chosen.prefill_chunk
                               : static_cast<std::uint32_t>(memory.prefill_chunk),
            .below_floor = memory.max_context_automatic && memory.plan.chosen.survival &&
                           memory.max_context < ninferno::runtime::kPlanContextFloor};
}

// What the pool rule reads of a build (serve/auto_pool.h): from the served Engine's memory, or from
// the plan the free memory picked for it before the kernel warm-up (EngineOptions::plan_gate).
PoolFit pool_fit(const ninferno::MemorySummary& memory) {
    return {.contexts  = pool_contexts(memory),
            .pool      = pool_size(memory),
            .kv_tokens = memory.kv_capacity,
            .survival  = memory.plan.chosen.survival};
}

// A plan of an Engine built with `options`, read as that Engine's memory on the plan's rung.
PoolFit pool_fit(const ninferno::PlanSummary& plan, const ninferno::EngineOptions& options) {
    ninferno::MemorySummary memory;
    memory.kv_capacity_mode      = options.kv_capacity.mode;
    memory.max_context_automatic = options.max_context_automatic;
    memory.max_context           = plan.chosen.max_context;
    memory.kv_capacity           = plan.chosen.kv_tokens;
    memory.plan                  = plan;
    return pool_fit(memory);
}

void require_remote_media_allowed(const ContentPart& part, const ServeOptions& options) {
    if (part.source.kind != ninferno::product::media_acquire::SourceKind::Url ||
        remote_media_enabled(options)) {
        return;
    }
    // Refused before anything is asked of the network, saying what to send instead and how the
    // operator turns fetching on.
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = "remote_media_disabled";
    error.message = remote_media_disabled_message(options);
    throw ApiException(std::move(error));
}

ninferno::EngineOptions engine_options_of(const ServeOptions& options) {
    ninferno::EngineOptions engine_options;
    engine_options.artifact_path           = options.artifact_path;
    engine_options.chat_template_path      = options.chat_template_path;
    engine_options.device                  = options.device;
    // An automatic context under --max-context-cap: its ceiling (plan_context_ceiling).
    engine_options.max_context =
        options.max_context != 0 ? options.max_context : options.max_context_cap;
    engine_options.max_context_automatic   = options.max_context == 0;
    engine_options.kv_capacity             = options.kv_capacity;
    engine_options.max_concurrency         = options.max_concurrency;
    engine_options.max_pending_requests    = options.max_pending_requests;
    engine_options.pending_timeout_ms      = options.pending_timeout_ms;
    engine_options.concurrent_prefill      = options.concurrent_prefill;
    engine_options.answer_share            = options.answer_share;
    // Under expert offload a prefill call copies its layer's missed experts once, so the copies
    // scale with the number of calls: an automatic chunk starts at 4096 (RTX 3060, Qwen4 UD-Q4_K_M,
    // 21K prompt: 1024-token calls spent 14.4 s of 25.8 s copying).
    const bool offload                     = options.expert_offload != ninferno::ExpertOffload::Off;
    engine_options.prefill_chunk           = offload && !options.prefill_chunk_explicit
                                                 ? std::max<std::uint32_t>(options.prefill_chunk, 4096)
                                                 : options.prefill_chunk;
    engine_options.prefill_chunk_automatic = !options.prefill_chunk_explicit;
    engine_options.prefill_chunk_widens    = !options.prefill_chunk_by_choice;
    engine_options.prefill_chunk_narrowed_from = options.prefill_chunk_narrowed_from;
    engine_options.kv_lease_window         = options.kv_lease_window;
    engine_options.ring_pages                  = options.ring_pages;
    engine_options.kv_cache                = options.kv_cache.value_or(KvCacheStorage::BFloat16);
    engine_options.kv_cache_automatic      = !options.kv_cache.has_value();
    engine_options.sliding_kv_cache        = options.sliding_kv_cache;
    engine_options.recurrent_state = options.recurrent_state.value_or(RecurrentStateStorage::FP32);
    engine_options.recurrent_state_automatic = !options.recurrent_state.has_value();
    engine_options.activations               = options.activations;
    engine_options.rope_yarn_factor          = options.rope_yarn_factor;
    engine_options.host_table                = options.host_table;
    engine_options.host_table_cache_percent  = options.host_table_cache_percent;
    engine_options.expert_offload            = options.expert_offload;
    engine_options.expert_cache_mib          = options.expert_cache_mib;
    engine_options.expert_cpu                = options.expert_cpu;
    engine_options.enable_vision             = options.enable_vision;
    engine_options.use_cuda_graph            = options.use_cuda_graph;
    engine_options.pacing                    = options.pacing;
    engine_options.maintainer                = options.maintainer;
    engine_options.speculative               = options.speculative;
    engine_options.context_cache             = options.context_cache;
    engine_options.context_cost.preset_path  = options.context_cost_presets;
    engine_options.media_cache_bytes         = options.media_cache_bytes;
    engine_options.media_live_bytes          = options.media_live_bytes;
    engine_options.media_preprocess_threads  = options.media_preprocess_threads;
    return engine_options;
}

void GenerationService::price_offload(product::SpeculationSubject& subject) {
    if (options_.expert_offload == ninferno::ExpertOffload::Off || !subject.resolved ||
        !subject.resolved->found() || !subject.resolved->facts) {
        return;
    }
    const int device = ninferno::resolve_device(options_.device);
    product::OffloadStart start;
    start.speculation = [&](const product::SpeculationSubject& drafting) {
        if (options_.speculation_from_profile) {
            if (const auto served = product::served_speculation(drafting, chats_think(),
                                                                options_.per_request_speculation)) {
                return product::with_given_settings(served->engine, options_.speculative);
            }
        }
        return options_.speculative;
    };
    // Sized as the start sizes it: with its speculation (the drafter's weights and its verify
    // widths' workspace take device memory from the cache). The price may move the depth within a
    // drafter, which moves the workspace only.
    start.cache_mib = [&](const SpeculativeOptions& speculative) {
        ninferno::EngineOptions sized = engine_options_of(options_);
        sized.speculative             = speculative;
        sized.host_table              = product::plan_host_table(sized);
        return product::plan_expert_cache(sized); // --expert-offload MIB: that size
    };
    start.other_drafters = options_.speculation_from_profile;
    start.model_type     = product::plan_facts_of_artifact(options_.artifact_path).model.model_type;
    // The link's rate from its facts (generation and width), never a timing on this machine: the
    // staging copy reads idle Gen4 x16 hosts at 21-23 GB/s against 23.6 priced, Gen3 x16 at
    // 12.3-13.1 against 11.8 (DECISIONS 121).
    start.link_bytes_per_s = ninferno::pcie_copy_bytes_per_s(ninferno::query_pcie_link(device));
    start.streams          = static_cast<std::int32_t>(options_.max_concurrency);
    const auto offloaded   = product::offload_price(subject, start);
    if (!offloaded) { return; } // the start says why; the profile stays unpriced
    const spec::OffloadPrice& price = *offloaded;
    spec::Profile& profile = subject.resolved->profile;
    const auto choices     = [&] {
        return profile.overall.config.label() + ", thinking " + profile.thinking.config.label() +
               ", answer " + profile.non_thinking.config.label();
    };
    // The overall gain of every measured depth, before and after the price: what the line shows.
    const auto gains = [&] {
        std::set<std::string> labels;
        for (const auto& m : profile.measurements) {
            if (m.config.enabled()) { labels.insert(m.config.label()); }
        }
        std::string out;
        for (const auto& label : labels) {
            const auto g =
                spec::measured_gain(profile, spec::SpecConfig::parse(label), std::nullopt);
            if (!g) { continue; }
            char one[96];
            std::snprintf(one, sizeof one, "%s%s %.2f", out.empty() ? "" : ", ", label.c_str(), *g);
            out += one;
        }
        return out;
    };
    const std::string before       = choices();
    const std::string gains_before = gains();
    if (!product::price_offload(subject, price, spec::gpu_identity(device).key)) { return; }
    std::string bounds;
    for (const auto& b : profile.load) {
        bounds +=
            (bounds.empty() ? "" : ",") + std::to_string(b.lanes) + ":" + std::to_string(b.depth);
    }
    std::string by_drafter;
    for (const auto& [mode, fraction] : price.drafter_fraction) {
        char one[48];
        std::snprintf(one, sizeof one, ", %.0f %% with %s", 100 * fraction, mode.c_str());
        by_drafter += one;
    }
    char note[2048];
    std::snprintf(
        note, sizeof note,
        "expert offload: misses priced at %.1f GB/s (cache %.0f %% of the routed experts%s, "
        "%.0f %% of a plain call's experts missed): %s -> %s; load bounds %s; gains %s -> %s",
        price.link_bytes_per_s / 1e9, 100 * price.cache_fraction, by_drafter.c_str(),
        100 * spec::offload_miss_share(price.cache_fraction, price.misses), before.c_str(),
        choices().c_str(), bounds.empty() ? "none" : bounds.c_str(), gains_before.c_str(),
        gains().c_str());
    subject.resolved->notes.push_back(note);
    std::fprintf(stderr, "speculation | %s\n", note);
    // The joint verify's priced gains a step (one-request gain times R_1 / R_C) at each stream
    // count: what the load bounds were chosen from, beside the measured C-stream rates.
    std::string joint;
    for (const auto& [label, by_streams] : profile.joint_scale) {
        const auto one = profile.round_price_one.find(label);
        const auto g   = spec::measured_gain(profile, spec::SpecConfig::parse(label), std::nullopt);
        if (one == profile.round_price_one.end() || !g) { continue; }
        joint += (joint.empty() ? "" : "; ") + label + " 1:" + std::to_string(*g).substr(0, 4);
        for (const auto& [streams, scale] : by_streams) {
            joint += " " + std::to_string(streams) + ":" + std::to_string(*g * scale).substr(0, 4);
        }
    }
    if (!joint.empty()) {
        std::fprintf(stderr, "speculation | expert offload: joint gains %s\n", joint.c_str());
    }
    if (profile.drafter_start > 0) {
        std::fprintf(stderr,
                     "speculation | expert offload: a start with the drafter serves %.2f of one "
                     "without it over the loads, %.3f at the requests asked for; that one's cache "
                     "holds %.0f %% of the experts\n",
                     profile.drafter_start, profile.drafter_start_asked,
                     100 * price.plain_fraction);
    }
}

bool GenerationService::chats_think() const {
    return product::chats_think(options_.artifact_path, options_.enable_thinking);
}

const product::SpeculationSubject& GenerationService::speculation_subject() {
    if (!speculation_subject_) {
        // The start's streams decide where a class's measured profile replaces a preliminary
        // pair (spec::GpuKey::streams), as the plan before the start decided it.
        spec::GpuKey gpu = spec::gpu_identity(options_.device).key;
        gpu.streams      = options_.max_concurrency;
        gpu.activations  = options_.activations;
        gpu.stop_chains  = options_.speculative.stop_chains;
        gpu.thinks       = chats_think();
        gpu.block_drafters =
            product::plan_host_table(engine_options_of(options_)) != HostTablePlacement::Disk;
        auto subject =
            product::speculation_subject(options_.artifact_path, gpu, options_.spec_profile);
        subject = product::subject_by_memory(std::move(subject), engine_options_of(options_),
                                             {.given       = options_.speculative,
                                              .thinking    = gpu.thinks,
                                              .per_request = options_.per_request_speculation});
        if (options_.speculation_mode) {
            subject = product::subject_of_mode(std::move(subject), *options_.speculation_mode);
        }
        price_offload(subject);
        speculation_subject_ = std::move(subject);
    }
    return *speculation_subject_;
}

namespace {

double expected_prompt_rate(const ninferno::EngineOptions& options) {
    try {
        return product::prompt_rate_of(product::plan_facts_of_artifact(options.artifact_path),
                                       product::plan_device_of_cuda(options.device, false),
                                       spec::gpu_identity(options.device).key, options);
    } catch (const std::exception&) { return 0; }
}

} // namespace

GenerationService::GenerationService(ServeOptions options, StartupObserver startup_observer)
    : options_(std::move(options)) {
    ninferno::EngineOptions engine_options = engine_options_of(options_);
    // A tune named by --spec-profile serves or the server does not start (whatever --spec says).
    product::require_named_tune(options_.artifact_path, options_.device, options_.spec_profile);
    // An explicit --spec without --drafter drafts with the drafter that came with the model.
    if (engine_options.speculative.drafter.empty()) {
        engine_options.speculative.drafter =
            product::model_drafter(options_.artifact_path, engine_options.speculative.backend);
    }
    // MTP and DFlash draft with the artifact's proposal head when it has one for them.
    engine_options.speculative.proposal_head = product::model_draft_head(
        options_.artifact_path, engine_options.speculative.backend,
        engine_options.speculative.drafter, engine_options.speculative.proposal_head);
    // An explicit --spec without --draft-tokens drafts at the depth the model's profile runs that
    // backend with on this GPU (its default for the server's thinking flag), else at the default.
    if (options_.draft_tokens_from_model) {
        // The profile's depth for this backend (product::profile_depth, as the plan reads it).
        std::string source;
        const SpeculativeBackend backend = engine_options.speculative.backend;
        const auto& resolved             = speculation_subject().resolved;
        if (const auto depth =
                product::profile_depth(speculation_subject(), backend, chats_think(), &source)) {
            engine_options.speculative.draft_tokens = *depth;
            draft_depth_source_                     = "the model's profile (" + source + ")";
        } else {
            engine_options.speculative.draft_tokens = product::default_draft_tokens(backend);
            draft_depth_source_ = resolved && resolved->found()
                                      ? "the default (the model's profile drafts otherwise)"
                                      : "the default (the model has no profile for this GPU)";
        }
        options_.speculative.draft_tokens = engine_options.speculative.draft_tokens;
        engine_options.speculative.sure_chains =
            product::priced_sure_chains(engine_options.speculative, speculation_subject());
        options_.speculative.sure_chains = engine_options.speculative.sure_chains;
    }
    if (engine_options.speculative.backend != SpeculativeBackend::None) {
        engine_options.speculative.copy_costs =
            product::priced_copy_costs(engine_options.speculative, speculation_subject());
        options_.speculative.copy_costs = engine_options.speculative.copy_costs;
    }
    // An explicit --spec mtp or dflash2 takes its side drafts by the price of the model's own
    // rounds, as the served choice does (product::served_speculation).
    if (drafts_beside_chains(engine_options.speculative.backend) &&
        engine_options.speculative.side_draft_tokens == SpeculativeOptions::kSideDraftsAuto) {
        engine_options.speculative.side_drafts =
            product::priced_side_drafts(engine_options.speculative, speculation_subject());
        options_.speculative.side_drafts = engine_options.speculative.side_drafts;
    }
    if (options_.speculation_from_profile && !options_.per_request_given) {
        options_.per_request_speculation =
            product::per_request_pays(speculation_subject(), chats_think());
    }
    if (options_.speculation_from_profile) {
        served_speculation_ = product::served_speculation(speculation_subject(), chats_think(),
                                                          options_.per_request_speculation);
        if (served_speculation_) {
            engine_options.speculative =
                product::with_given_settings(served_speculation_->engine, options_.speculative);
        } else {
            speculation_absent_notes_ =
                product::speculation_notes(options_.artifact_path, options_.device,
                                           options_.spec_profile);
        }
    }
    // --spec-load replaces the profile's bounds under load (or bounds an explicit --spec), and
    // --draft-width the profile's widths. Under --spec auto a forced or bound width applies only
    // where the served choice drafts with DFlash and the model's Engine family runs the width;
    // otherwise it is dropped with a note (product::fit_draft_widths), so a width never keeps a
    // server from starting (an explicit --spec keeps it as given, for the Engine to refuse).
    // A plain decode the configuration choice picked under --spec auto drafts nothing either: a
    // --draft-width given for the auto choice is dropped with it.
    if (options_.speculation_from_profile || options_.speculation_plain_by_choice) {
        engine_options.speculative.draft_width = DFlashDraftWidth::Default;
    }
    const auto bound_load = [&](SpeculativeOptions& speculative) {
        if (served_speculation_ && options_.speculative.draft_width != DFlashDraftWidth::Default) {
            speculative.draft_width = options_.speculative.draft_width;
        }
        if (options_.speculation_load) {
            speculative.load = product::engine_load(*options_.speculation_load,
                                                    product::speculative_window(speculative));
        }
        if (!served_speculation_) { return; }
        for (std::string& note : product::fit_draft_widths(
                 speculative, product::engine_support(options_.artifact_path))) {
            served_speculation_->notes.push_back(std::move(note));
        }
        served_speculation_->engine.load        = speculative.load;
        served_speculation_->engine.draft_width = speculative.draft_width;
    };
    bound_load(engine_options.speculative);
    engine_options.startup_observer = std::move(startup_observer);
    // A host table (Qwen4's engram) where the plan places it at this card's free memory now, for
    // the speculation the Engine runs (its MTP block, proposal head and their workspace, #1386):
    // placed again for each Engine built below, so a fit fallback, the pool rule's trials and plain
    // decode are each placed for what they run (Opus on #1409).
    // The expert cache (--expert-offload auto) is sized the same way, after the table is placed.
    const HostTablePlacement asked_table        = engine_options.host_table;
    const ninferno::ExpertOffload asked_offload = engine_options.expert_offload;
    std::uint32_t asked_chunk                   = engine_options.prefill_chunk;
    // The axes the choice took for its drafter, and those of plain decode in its place (#2376).
    const KvCacheStorage drafter_kv = engine_options.kv_cache;
    const auto lay_out = [&, drafting = product::plain_axes_of(engine_options)](bool plain) {
        if (!options_.plain_axes) { return; }
        product::apply_plain_axes(engine_options, plain ? *options_.plain_axes : drafting);
        asked_chunk = engine_options.prefill_chunk;
    };
    const auto placed                           = [&](ninferno::EngineOptions& options) {
        options.host_table     = asked_table;
        options.host_table     = product::plan_host_table(options);
        options.expert_offload = asked_offload;
        options.prefill_chunk  = asked_chunk;
        if (asked_offload == ninferno::ExpertOffload::Auto) {
            options.expert_cache_mib = product::plan_expert_cache(options);
            options.expert_offload   = ninferno::ExpertOffload::Fixed;
            std::fprintf(stderr, "expert cache | auto: %u MiB\n", options.expert_cache_mib);
        }
        if (asked_offload != ninferno::ExpertOffload::Off) {
            options.prompt_rate = expected_prompt_rate(options);
        }
        options.prefill_chunk = product::plan_expert_chunk(options);
        if (options.prefill_chunk != asked_chunk) {
            std::fprintf(stderr,
                         "expert cache | prompts are read %u tokens a call, for one copy of the "
                         "experts it lacks\n",
                         options.prefill_chunk);
        }
        options.expert_file_layers = product::plan_expert_file_layers(options);
        if (options.expert_file_layers != 0) {
            std::fprintf(stderr,
                         "expert cache | %u routed layers' banks stay in the file: the host "
                         "cannot pin them now, and their misses are read from it, which is slower "
                         "(--expert-offload off keeps the experts on the GPU, where they fit)\n",
                         options.expert_file_layers);
        }
    };
    // How a build may stop at its plan (EngineOptions::plan_gate, #1480). --spec auto weighs a
    // drafter's pool against plain decode's and the MTP head's (the pool rule below,
    // serve/auto_pool.h) on the plans the free memory picks for them before any kernel warm-up,
    // and warms up only the Engine it serves: a drafter's build stops at its plan where the rule
    // applies to it (Rule), and each configuration the rule weighs is only planned (Probe). Such a
    // build loads the weights and picks its rung as the start does before its warm-up; the RTX
    // 3060 started a 9B with three builds and three warm-ups, 90-171 s against 40-62 s.
    enum class Gate { None, Rule, Probe };
    // The plan a gate stopped the last build at; shared with the gate, which the Engine keeps in
    // its options no longer than its construction (Engine::options() drops it).
    const auto gated      = std::make_shared<std::optional<PoolFit>>();
    const auto new_engine = [&](Gate gate) {
        placed(engine_options);
        ninferno::EngineOptions options = engine_options;
        if (gate == Gate::None) { return std::make_unique<ninferno::Engine>(std::move(options)); }
        gated->reset();
        // Read by the thread that uploads the weights too.
        const auto declining            = std::make_shared<std::atomic<bool>>(false);
        const std::uint32_t concurrency = options_.max_concurrency;
        options.plan_gate               = [gated, declining, gate, concurrency,
                             planned = engine_options](const ninferno::PlanSummary& plan) {
            const PoolFit fit = pool_fit(plan, planned);
            // Outside the pool rule's range (product::pool_rule) the drafter stays: built on.
            if (gate == Gate::Rule &&
                (fit.contexts == 0 || (fit.contexts >= concurrency && !fit.pool.below_floor))) {
                return true;
            }
            *gated     = fit;
            *declining = true;
            return false;
        };
        // A declined plan is no refusal: the phases it leaves open end Declined, not Failed.
        if (options.startup_observer.callback) {
            options.startup_observer.callback = [inner = options.startup_observer.callback,
                                                 declining](ninferno::StartupEvent event) {
                if (*declining && event.status == ninferno::StartupStatus::Failed) {
                    event.status = ninferno::StartupStatus::Declined;
                }
                inner(event);
            };
        }
        return std::make_unique<ninferno::Engine>(std::move(options));
    };
    // The --plan dry run stops here: the ladder of the first Engine the server would build.
    if (options_.plan_only) {
        ServePlan dry;
        placed(engine_options);
        dry.plan        = ninferno::plan_engine(engine_options);
        dry.speculation = engine_options.speculative.backend == SpeculativeBackend::None
                              ? std::string("plain")
                              : product::speculation_label(engine_options.speculative);
        if (dry.plan.rung == 0 && served_speculation_) {
            ninferno::EngineOptions plain = engine_options;
            plain.speculative             = SpeculativeOptions{};
            placed(plain);
            dry.plain = ninferno::plan_engine(plain);
        }
        plan_ = std::move(dry);
        return;
    }
    // A load bound at a depth the menu does not capture needs graphs of its own. When the Engine
    // refuses the plan and moving such bounds to captured depths (product::snap_load_to_captured)
    // changes it, the moved plan is tried once; if it is refused as well, the first refusal stands
    // (a context too long for the device is not a graph shortage).
    // A build its gate stopped at the moved plan (PlanDeclined) moved the bounds as one that ran.
    const auto build = [&](Gate gate) {
        try {
            engine_ = new_engine(gate);
        } catch (const ninferno::CapacityError& refused) {
            const SpeculativeOptions asked = engine_options.speculative;
            if (!product::snap_load_to_captured(engine_options.speculative,
                                                engine_options.max_concurrency)) {
                throw;
            }
            mark_fit_fallback(engine_options.speculative, "captured_load");
            bool declined = false;
            try {
                engine_ = new_engine(gate);
            } catch (const ninferno::PlanDeclined&) {
                declined = true;
            } catch (const ninferno::CapacityError&) {
                engine_options.speculative = asked;
                throw refused;
            }
            if (served_speculation_) {
                served_speculation_->engine.load = engine_options.speculative.load;
                const std::string why =
                    "load " + product::speculation_load_label(asked.load) +
                    " does not fit with graphs of its own on this device: bounds at captured "
                    "depths instead";
                served_speculation_->notes.push_back(why);
                // A fit fallback like the profile's own (startup and request fallback reports).
                if (served_speculation_->fit_fallback.empty()) {
                    served_speculation_->fit_fallback = why;
                }
            }
            if (declined) { throw ninferno::PlanDeclined("the moved plan was declined"); }
        }
    };

    // A prompt token's prefill by chunk, in one request's plain decode steps, as the plan prices it
    // (#1531): the pool rule weighs each pool's prefill chunk by it. None where the artifact's
    // facts or the card cannot be read (the rule then weighs the answers alone, as before).
    const product::StreamPrice prefill_price = [&]() -> product::StreamPrice {
        try {
            const product::PlanSourceFacts facts =
                product::plan_facts_of_artifact(options_.artifact_path);
            const spec::GpuKey gpu = spec::gpu_identity(options_.device).key;
            // At the storages and activations this Engine is built with (Codex on #1533).
            return product::prefill_token_price_of(
                facts, product::plan_device_of_cuda(options_.device, false), gpu,
                product::candidate_storages_of(facts, engine_options, gpu.compute_capability));
        } catch (const std::exception&) { return {}; }
    }();
    // Plans what `engine_options` say without building it: nullopt where nothing fits. `built`: a
    // family without a plan to stop at built it instead, and it stands.
    const auto planned_fit = [&](bool& built) -> std::optional<PoolFit> {
        engine_.reset();
        built = false;
        try {
            build(Gate::Probe);
            built = true;
            return pool_fit(engine_->memory_summary());
        } catch (const ninferno::PlanDeclined&) {
            return *gated;
        } catch (const ninferno::CapacityError&) { return std::nullopt; }
    };
    // Plain decode in a drafter's place: on its own axes, as a --spec none start, and only where
    // those do not fit at all on the drafter's (plan_with_speculation's order).
    const bool two_plains       = product::plain_axes_differ(engine_options, options_.plain_axes);
    bool plain_on_its_own       = true;
    const auto plain_fit_of_two = [&](bool& built) {
        plain_on_its_own = true;
        lay_out(true);
        const std::optional<PoolFit> own = planned_fit(built);
        if (!two_plains || own) { return own; }
        lay_out(false);
        const std::optional<PoolFit> drafters = planned_fit(built);
        plain_on_its_own                      = !drafters;
        if (drafters) { return drafters; }
        engine_.reset();
        built = false;
        lay_out(true);
        return own;
    };
    // What the pool rule weighed for the drafter served (set where it ran), for the start log.
    struct Weighed {
        PoolOutcome outcome;
        std::string drafted_label;
        SpeculativeOptions speculative;
        product::ServedSpeculation drafted;
        std::uint32_t plain_tokens = 0;
        product::PoolSize plain_size; // plain decode's pool in its trial (#1389)
    };

    std::optional<Weighed> weighed;
    // Serves the speculation chosen (the profile's, or a fit fallback's): built, and for a drafter
    // --spec auto chose, weighed by the pool rule first (serve/auto_pool.h), which builds what it
    // keeps once. Throws CapacityError where the drafter is refused, at its plan or at its build.
    const auto serve_choice = [&] {
        weighed.reset();
        const bool rule = served_speculation_ && served_speculation_->drafts() &&
                          options_.speculation_from_profile;
        try {
            build(rule ? Gate::Rule : Gate::None);
        } catch (const ninferno::PlanDeclined&) {
            // Planned only: the pool rule weighs it and builds what it keeps.
        }
        if (!rule) { return; }
        Weighed w;
        // The drafter's pool: the plan its gate stopped its build at (the rule applies), else the
        // built Engine's (the rule does not, or the warm-up moved the plan into its range).
        const PoolFit drafting     = engine_ ? pool_fit(engine_->memory_summary()) : **gated;
        w.drafted_label            = product::speculation_label(engine_options.speculative);
        w.speculative              = engine_options.speculative;
        w.drafted                  = *served_speculation_;
        std::uint32_t with_drafter = drafting.contexts; // as the rule last weighed it
        // The head's settings as its plan ran them (bounds moved to captured depths among them).
        std::optional<std::pair<SpeculativeOptions, product::ServedSpeculation>> head_settings;
        const auto head_served = [&] {
            served_speculation_ = head_settings->second;
            served_speculation_->fit_fallback =
                w.drafted_label + " leaves the KV pool " + std::to_string(with_drafter) + " of " +
                std::to_string(options_.max_concurrency) + " full contexts beside its drafter";
        };
        PoolSteps steps;
        // The model's own MTP head weighs far less than a separate drafter, so it can leave the
        // pool every context plain decode does, and drafting still pays at these loads (RTX 4090,
        // Qwen3.8 27B at --max-context 32768 and --max-concurrency 4: dflash2 K=7 left 3 of 4
        // contexts and the server decoded plainly at 48.9 tok/s a request; MTP 3 88.8, at 8: 46.2
        // against 69.4; RTX 3090 at 8: plain 38.3 tok/s a request in 5 contexts, MTP 3 51.1 in 4).
        // It runs where its pool prices at least plain decode's over DECISIONS 73's mix
        // (product::pool_head_price, #777): its load table's gain at each number of active
        // streams, each pool serving as many requests as its KV tokens hold (pool_slots). Where
        // the facts do not price that (no round-cost row for the card's generation, a literal
        // table), the rule before #777 decides: the head where it holds four fifths of plain
        // decode's contexts (the RTX 3090 above).
        // --spec auto with an automatic KV pool (product::pool_rule): requests waiting for pages
        // cost more than drafting saves (RTX 4090, gpt-oss-20b 4 x 129K: auto pool 262K of 516K
        // tokens, 34.9 tok/s aggregate; plain 506K, 239.4). An explicit --spec keeps its drafter.
        steps.weigh = [&](const PoolFit& drafter, const PoolSteps::Plain& plain,
                          const PoolSteps::Head& head) {
            with_drafter = drafter.contexts;
            return product::pool_rule(
                speculation_subject(), options_.per_request_speculation, drafter.contexts,
                options_.max_concurrency,
                [&]() -> product::PoolSize {
                    engine_options.speculative = SpeculativeOptions{};
                    mark_fit_fallback(engine_options.speculative, "pool_plain");
                    const std::optional<PoolFit> fit = plain();
                    if (!fit) { return product::PoolSize{}; }
                    w.plain_tokens   = fit->kv_tokens;
                    w.plain_size     = fit->pool;
                    return fit->pool;
                },
                [&](product::ServedSpeculation& served) -> std::optional<product::PoolSize> {
                    lay_out(false);
                    const std::optional<PoolFit> fit = head(served);
                    engine_options.speculative       = head_settings->first;
                    head_served();
                    if (!fit) { return std::nullopt; }
                    // The table the build runs (--spec-load, bounds moved to captured depths):
                    // the pool rule prices the head at those depths (Codex on #791).
                    served.engine.load = served_speculation_->engine.load;
                    return fit->pool;
                },
                product::pool_running_mode(w.drafted), &w.drafted, drafter.pool, prefill_price);
        };
        // Each configuration the rule weighs is planned, not built: its plan before the warm-up,
        // nullopt where nothing fits.
        steps.probe = [&](PoolBuilt which, product::ServedSpeculation* head,
                          bool& built) -> std::optional<PoolFit> {
            if (which == PoolBuilt::Head) {
                auto served = *head;
                engine_options.speculative =
                    product::with_given_settings(served.engine, options_.speculative);
                mark_fit_fallback(engine_options.speculative, "pool_head");
                served_speculation_ = std::move(served);
                bound_load(engine_options.speculative);
            }
            const std::optional<PoolFit> fit =
                which == PoolBuilt::Plain ? plain_fit_of_two(built) : planned_fit(built);
            if (which == PoolBuilt::Head) {
                head_settings = {engine_options.speculative, *served_speculation_};
            }
            return fit;
        };
        steps.serve = [&](PoolBuilt which, bool build_it) {
            lay_out(false);
            if (which == PoolBuilt::Drafter) {
                served_speculation_        = w.drafted;
                engine_options.speculative = w.speculative;
            } else if (which == PoolBuilt::Head) {
                engine_options.speculative = head_settings->first;
                head_served();
            } else {
                engine_options.speculative = SpeculativeOptions{};
                mark_fit_fallback(engine_options.speculative, "pool_plain");
                lay_out(plain_on_its_own);
            }
            if (build_it) {
                engine_.reset();
                if (which == PoolBuilt::Plain) {
                    engine_ = new_engine(Gate::None);
                } else {
                    build(Gate::None);
                }
            }
            return pool_fit(engine_->memory_summary());
        };
        w.outcome =
            weigh_and_build(drafting, engine_ ? PoolBuilt::Drafter : PoolBuilt::None, steps);
        weighed = std::move(w);
    };
    try {
        serve_choice();
    } catch (const ninferno::CapacityError& refused) {
        // The profile's choice does not fit the requested context beside its drafter: the
        // profile's fit fallback runs instead (spec::Profile::fit_fallback), and the startup log
        // says so. When that does not fit either, or the profile has none, --spec auto decodes
        // plainly rather than keep a server from starting that plain decode lets start. An
        // explicit --spec keeps the refusal.
        // A plain choice that does not fit has no drafter to step back from: plain decode's
        // refusal stands, as the CLI's and the plan's.
        if (!served_speculation_ || !served_speculation_->drafts()) { throw; }
        const std::string refused_label = product::speculation_label(engine_options.speculative);
        const std::string first_refusal = refused.what();
        std::string why                 = first_refusal;
        // The start's order (product::fit_fallbacks): the profile's fit fallback, the deepest
        // shallower draft (a few builds; the Engine's plan ladder has already narrowed an automatic
        // prefill chunk: 1024 halved down to 128), the model's own MTP head. An explicit
        // --prefill-chunk stays as given and the shallower drafts are tried beside it: --spec auto
        // asks for what fits, and a depth step costs far less than plain decode (RTX 4080 SUPER,
        // Qwen3.8-27B IQ3 dflash2 K=7 missed 26 MB at max_context 32768 with --prefill-chunk 2048
        // and decoded a 24K prompt plainly at 50.9 tok/s against 99.9 speculating). A candidate
        // replaces the served speculation and is served as the choice is (serve_choice: its pool
        // weighed, what the rule keeps built, dropping one an earlier candidate built, so each is
        // planned on the whole device): true when it is served.
        const product::ServedSpeculation profile_choice = *served_speculation_;
        const auto fits = [&](const product::ServedSpeculation& candidate,
                              product::FallbackStep step) {
            engine_.reset();
            lay_out(false);
            auto served         = candidate;
            served.fit_fallback =
                product::fit_refusal(refused_label, engine_options.max_context, first_refusal,
                                     engine_options.max_context_automatic);
            engine_options.speculative =
                product::with_given_settings(served.engine, options_.speculative);
            mark_fit_fallback(engine_options.speculative,
                              step == product::FallbackStep::FitFallback
                                  ? std::string_view("profile_fit_fallback")
                                  : std::string_view(product::fallback_step_name(step)));
            served_speculation_ = std::move(served);
            bound_load(engine_options.speculative);
            try {
                serve_choice();
                return true;
            } catch (const ninferno::CapacityError& again) {
                why = again.what();
                return false;
            }
        };
        const bool built = product::fit_fallbacks(speculation_subject(), profile_choice,
                                                  options_.per_request_speculation, fits)
                               .has_value();
        if (!built) {
            weighed.reset();
            engine_.reset();
            speculation_plain_reason_ =
                auto_plain_reason(refused_label, why, options_.prefill_chunk_explicit);
            served_speculation_.reset();
            engine_options.speculative = SpeculativeOptions{};
            mark_fit_fallback(engine_options.speculative, "plain");
            // When plain decode does not fit either, the refusal is plain decode's, and it says
            // that --spec auto was refused first.
            bool stands = false;
            if (two_plains) { (void)plain_fit_of_two(stands); }
            try {
                if (!stands) { engine_ = new_engine(Gate::None); }
            } catch (const ninferno::CapacityError& plain) {
                throw ninferno::CapacityError(auto_then_plain_refusal(refused_label, plain.what()));
            }
        }
    }
    if (weighed) {
        const product::PoolDecision& pool = weighed->outcome.decision;
        const PoolFit& drafting           = weighed->outcome.drafter;
        const std::string& drafted_label  = weighed->drafted_label;
        // The drafter built after plain decode's trial may land a rung lower than the one the rule
        // weighed first (#1337: RTX 3090, Qwen3.6-35B-A3B UD-Q4_K_M, DFlash weighed in 1 context
        // on a rung that was not a survival one, built again on survival rung 66 with about 0.02
        // GiB less free memory). A build whose pool holds fewer tokens than the one weighed is
        // priced again by the same rule at the pool it got (#1389: a rung is priced, never a
        // verdict by its name), against plain decode's trial pool; the head, weighed already, is
        // not built again.
        bool lost_again = false;
        std::optional<product::PoolDecision> repriced;
        if (pool.keep == product::PoolKeep::Drafter && pool.plain != 0) {
            const PoolFit built = pool_fit(engine_->memory_summary());
            if (built.kv_tokens < drafting.kv_tokens) {
                repriced = product::pool_rule(
                    speculation_subject(), options_.per_request_speculation, built.contexts,
                    options_.max_concurrency, [&] { return weighed->plain_size; },
                    [](product::ServedSpeculation&) -> std::optional<product::PoolSize> {
                        return std::nullopt;
                    },
                    product::pool_running_mode(weighed->drafted), &weighed->drafted, built.pool,
                    prefill_price);
                lost_again = repriced->keep == product::PoolKeep::Plain;
            }
        }
        if (lost_again) {
            const ninferno::MemorySummary fallen = engine_->memory_summary();
            std::string reason =
                "--spec auto (" + drafted_label + ") built again after plain decode's trial " +
                "holds a smaller pool (" + std::to_string(fallen.kv_capacity) + " tokens, " +
                std::to_string(fallen.plan.chosen.cached_device_states) + " cached states" +
                (fallen.plan.chosen.survival ? ", a survival rung" : "") +
                ") beside plain decode's " + std::to_string(pool.plain) +
                " full contexts in its trial (" + std::to_string(weighed->plain_tokens) + ")";
            if (repriced->head_price) {
                char price[32];
                std::snprintf(price, sizeof price, "%.3f", *repriced->head_price);
                reason += "; " + repriced->priced + "'s pool decodes the benchmark's mix at x" +
                          std::string(price) + " of plain decode's";
            }
            if (!repriced->weighed.empty()) { reason += "; weighed " + repriced->weighed; }
            reason += ", so the server decodes plainly (an explicit --spec keeps the drafter)";
            engine_.reset();
            engine_options.speculative = SpeculativeOptions{};
            mark_fit_fallback(engine_options.speculative, "pool_plain");
            lay_out(plain_on_its_own);
            try {
                engine_ = new_engine(Gate::None);
                served_speculation_.reset();
                speculation_plain_reason_ = reason;
            } catch (const ninferno::CapacityError&) {
                // Plain decode no longer fits after this start's builds (#1352): the drafter on
                // its smaller pool serves rather than nothing.
                served_speculation_        = weighed->drafted;
                engine_options.speculative = weighed->speculative;
                lay_out(false);
                build(Gate::None);
            }
        } else if (pool.keep == product::PoolKeep::Plain) {
            speculation_plain_reason_ = "--spec auto (" + drafted_label + ") leaves the KV pool " +
                                        std::to_string(drafting.contexts) + " of " +
                                        std::to_string(options_.max_concurrency) +
                                        " full contexts (" + std::to_string(drafting.kv_tokens) +
                                        " tokens) beside its drafter; plain decode holds " +
                                        std::to_string(pool.plain) + " (" +
                                        std::to_string(weighed->plain_tokens) + ")";
            if (pool.head_price) {
                char price[32];
                std::snprintf(price, sizeof price, "%.3f", *pool.head_price);
                speculation_plain_reason_ += "; " + pool.priced +
                                             "'s pool decodes the benchmark's mix at x" +
                                             std::string(price) + " of plain decode's";
            }
            if (!pool.weighed.empty()) { speculation_plain_reason_ += "; weighed " + pool.weighed; }
            speculation_plain_reason_ +=
                ", so the server decodes plainly (an explicit --spec keeps the drafter)";
            served_speculation_.reset();
        }
        const std::uint32_t with_drafter = drafting.contexts;
        // What the rule weighed where it kept a drafter or the head, in the start log (#1337: a
        // kept drafter said nothing of the pool it was kept in).
        if (served_speculation_) {
            const ninferno::MemorySummary served = engine_->memory_summary();
            served_speculation_->notes.push_back(
                with_drafter == 0 || with_drafter >= options_.max_concurrency
                    ? std::string("the pool rule does not apply (") +
                          (with_drafter == 0 ? "no whole contexts of an automatic pool"
                                             : "every stream holds a whole context") +
                          ")"
                    : "the pool rule: " + std::to_string(with_drafter) + " of " +
                          std::to_string(options_.max_concurrency) +
                          " full contexts beside the drafter as weighed" +
                          (pool.plain != 0 ? ", plain decode " + std::to_string(pool.plain) : "") +
                          (pool.weighed.empty() ? std::string() : "; weighed " + pool.weighed) +
                          (served.plan.chosen.survival ? "; served on a survival rung" : ""));
        }
    }
    // The prefill chunk an automatic fit narrowed to fit the served context. Whether the drafter
    // is why is not said: the loaded components (the target with its drafter) cannot be planned
    // again without the drafter to compare.
    if (served_speculation_ && !options_.prefill_chunk_explicit &&
        engine_->options().prefill_chunk < options_.prefill_chunk) {
        served_speculation_->notes.push_back(
            "prefill chunk " + std::to_string(engine_->options().prefill_chunk) + " (of " +
            std::to_string(options_.prefill_chunk) + ") to fit the served context");
    }
    // What runs since startup, for /v1/models, the startup log, and every request when the
    // server does not choose per request (choose_speculation).
    if (served_speculation_) {
        const spec::MenuChoice& primary = served_speculation_->menu.primary;
        const bool fell_back            = !served_speculation_->fit_fallback.empty();
        startup_speculation_            = {
                       .config    = primary.config.enabled() ? primary.config.label() : "plain",
                       .selection = options_.per_request_speculation ? "thinking" : "fixed",
                       .reason    = fell_back ? served_speculation_->fit_fallback
                                              : "profile " + served_speculation_->source,
                       .fallback  = fell_back ? "fit_fallback" : "none",
        };
    } else if (!speculation_plain_reason_.empty()) {
        if (engine_options.kv_cache != drafter_kv) {
            speculation_plain_reason_ +=
                "; its KV " + std::string(kv_cache_storage_name(engine_options.kv_cache)) +
                ", as without a drafter, not the " +
                std::string(kv_cache_storage_name(drafter_kv)) + " chosen beside one";
        }
        startup_speculation_ = {.selection = "startup",
                                .reason    = speculation_plain_reason_,
                                .fallback  = "startup_plain"};
    } else if (options_.speculation_from_profile) {
        std::string why = "no speculation profile for this model on this GPU";
        for (const std::string& note : speculation_absent_notes_) {
            why += (&note == &speculation_absent_notes_.front() ? " (" : "; ") + note;
        }
        if (!speculation_absent_notes_.empty()) { why += ")"; }
        startup_speculation_ = {.selection = "startup", .reason = std::move(why)};
    } else if (options_.speculation_plain_by_choice) {
        // --spec auto ran nothing: the configuration choice weighed plain decode the best (#283).
        startup_speculation_ = {.selection = "startup",
                                .reason    = "the configuration choice decodes plainly"};
    } else {
        const SpeculativeOptions& given = engine_->options().speculative;
        const bool drafts               = given.backend != SpeculativeBackend::None;
        startup_speculation_ = {.config    = drafts ? product::speculation_label(given) : "plain",
                                .selection = "explicit",
                                .reason    = "--spec"};
    }
    // The plan ladder's rung the free memory picked, for every request record.
    plan_level_ = engine_->memory_summary().plan.rung;
    // An explicit --spec runs the engine's own watchdog floor.
    if (!served_speculation_ && engine_->options().speculative.backend != SpeculativeBackend::None) {
        startup_speculation_.floor = engine_->options().speculative.acceptance_floor;
    }
    request_capacity_ = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests);
    count_capacity_ = std::make_shared<RequestCapacity>(
        static_cast<std::size_t>(options_.max_concurrency) + options_.max_pending_requests);
}

ServePlan GenerationService::plan(ServeOptions options) {
    options.plan_only = true;
    GenerationService service(std::move(options));
    return std::move(*service.plan_);
}

std::shared_ptr<RequestLifetime>
GenerationService::acquire_request_lifetime(DeadlinePolicy deadline_policy) const {
    return acquire_lifetime(request_capacity_, deadline_policy, "inference request queue is full");
}

std::shared_ptr<RequestLifetime>
GenerationService::acquire_lifetime(const std::shared_ptr<RequestCapacity>& capacity,
                                    DeadlinePolicy deadline_policy,
                                    const char* full_message) const {
    const auto started = Clock::now();
    {
        std::lock_guard lock(capacity->mutex);
        if (capacity->active >= capacity->maximum) {
            throw_request_error(ninferno::RequestError(RequestErrorKind::Overloaded, full_message));
        }
        ++capacity->active;
    }
    try {
        const Clock::time_point deadline =
            deadline_policy == DeadlinePolicy::UnboundedStartup
                ? Clock::time_point::max()
                : started + std::chrono::milliseconds(options_.pending_timeout_ms);
        return std::make_shared<RequestLifetime>(capacity, started, deadline);
    } catch (...) {
        std::lock_guard lock(capacity->mutex);
        --capacity->active;
        throw;
    }
}

PreparedRequest GenerationService::prepare(const GenerationRequest& request,
                                           GenerationConsumerMode consumer_mode,
                                           ninferno::GenerationObservationOptions observation,
                                           std::function<bool()> is_cancelled,
                                           ContextCacheHints context_cache) const {
    return prepare_impl(
        request, consumer_mode, observation, std::move(is_cancelled), std::move(context_cache),
        options_.allow_prefix_reuse ? CacheParticipation::ReadWrite : CacheParticipation::Disabled,
        DeadlinePolicy::ClientPendingTimeout);
}

PreparedRequest GenerationService::prepare_impl(const GenerationRequest& request,
                                                GenerationConsumerMode consumer_mode,
                                                ninferno::GenerationObservationOptions observation,
                                                std::function<bool()> is_cancelled,
                                                ContextCacheHints context_cache,
                                                CacheParticipation cache_participation,
                                                DeadlinePolicy deadline_policy) const {
    is_cancelled = abortable(std::move(is_cancelled));
    PreparedRequest prepared;
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    ninferno::RequestOptions request_options  = to_request_options(
        request, options_, semantics, cache_participation == CacheParticipation::ReadWrite);
    prepared.thinking_budget     = request_options.execution.thinking.budget;
    prepared.reasoning_effort    = semantics.reasoning_effort;
    prepared.preserve_thinking   = semantics.preserve_thinking;
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    if (request.draft_tokens) { check_draft_depth(*request.draft_tokens); }
    prepared.lifetime = acquire_request_lifetime(deadline_policy);

    try {
        const PreparationControl control{
            .deadline     = prepared.lifetime->deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        const auto chat_prompt = [&] {
            const auto acquisition_started = Clock::now();
            std::size_t remaining_media_bytes =
                std::min(options_.max_request_bytes, ninferno::kMaximumPromptMediaBytes);
            ninferno::PromptInput input =
                to_prompt_input(request, semantics, [&](const ContentPart& part) {
                    return acquire_media(part, prepared.lifetime->deadline, is_cancelled,
                                         remaining_media_bytes, options_);
                });
            prepared.discard_tool_calls = input.options.tool_calls_discarded;
            std::vector<PromptCacheMarker> protocol_markers =
                std::move(input.context_cache.markers);
            const bool protocol_allows_engine_automatic =
                input.context_cache.allow_engine_automatic_shared_prefixes;
            input.context_cache = std::move(context_cache);
            input.context_cache.markers.insert(input.context_cache.markers.end(),
                                               std::make_move_iterator(protocol_markers.begin()),
                                               std::make_move_iterator(protocol_markers.end()));
            input.context_cache.allow_engine_automatic_shared_prefixes =
                input.context_cache.allow_engine_automatic_shared_prefixes &&
                protocol_allows_engine_automatic;
            if (cache_participation == CacheParticipation::ReadWrite) { add_turn_anchor(input); }
            prepared.acquisition_seconds =
                std::chrono::duration<double>(Clock::now() - acquisition_started).count();
            check_preparation_control(prepared.lifetime->deadline, is_cancelled);
            return engine_->prepare(std::move(input), control);
        };
        ninferno::PreparedPrompt prompt =
            request.raw_prompt
                ? prepare_raw_prompt(*request.raw_prompt,
                                     cache_participation == CacheParticipation::ReadWrite)
                : chat_prompt();
        check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        if (request.output_constraint) {
            request_options.constraint.compiled = compile_output_constraint(
                *request.output_constraint, prompt.summary().starts_in_reasoning,
                request_options.output.raw || request_options.output.preserve_special_tokens,
                control.cancellation);
            check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        }
        prepared.enable_thinking = prompt.summary().thinking();
        prepared.effort_taken    = prompt.summary().effort_taken;
        // A token the prompt bans (the tool-call opener under tool_choice none) is a -100 bias
        // that wins over the request's own entry for it.
        for (const ninferno::TokenId banned : prompt.summary().banned_tokens) {
            auto& biases = request_options.execution.sampling.logit_bias;
            std::erase_if(biases,
                          [&](const ninferno::LogitBias& entry) { return entry.token == banned; });
            biases.push_back(
                ninferno::LogitBias{.token = banned, .bias = -ninferno::kLogitBiasLimit});
        }
        // tool_choice none on a format whose call is a message of its own: the header of that
        // message is closed by a constraint (a bias cannot, " to" is a word). A request with a
        // constraint of its own keeps it (#546). Under ignore_eos it is not installed: a
        // constrained output stops at the checkpoint's stop tokens (Engine::submit), which
        // ignore_eos asks not to do; the cut alone answers there.
        if (!prompt.summary().refusal_tag.empty() && !request.output_constraint &&
            !request.ignore_eos) {
            OutputConstraintRequest steer;
            steer.kind       = ninferno::OutputConstraintKind::StructuralTag;
            steer.definition = prompt.summary().refusal_tag;
            steer.param      = "tool_choice";
            // The tag spells the header the output begins with (#578): the matcher reads it
            // instead of dropping it, so a recipient is refused at its first token.
            steer.reads_answer_header = true;
            try {
                request_options.constraint.compiled = compile_output_constraint(
                    steer, prompt.summary().starts_in_reasoning,
                    request_options.output.raw || request_options.output.preserve_special_tokens,
                    control.cancellation);
                prepared.steer_constraint = request_options.constraint.compiled != nullptr;
            } catch (const ApiException& exception) {
                // A plain none request never fails for its steer: the cut alone answers.
                std::fprintf(stderr, "[serve] tool_choice none steer not applied: %s\n",
                             exception.what());
            }
            check_preparation_control(prepared.lifetime->deadline, is_cancelled);
        }
        // A budget applies where the output thinks: from the prompt's start, or from the opener
        // the model writes itself (Gemma 4). --default-thinking-budget applies where the template
        // can end thinking early; a budget the request itself gives on a template that cannot is
        // refused as before.
        if (!prepared.enable_thinking ||
            (!request.thinking_budget && !prompt.summary().thinking_budget_control)) {
            request_options.execution.thinking.budget.reset();
            prepared.thinking_budget.reset();
        }
        // A logit_bias token past the vocabulary is the field's error (the Engine checks again).
        const auto& biases             = request_options.execution.sampling.logit_bias;
        const std::uint64_t vocab_size =
            biases.empty() ? 0 : engine_->load_summary().metadata.vocab_size;
        for (const ninferno::LogitBias& entry : biases) {
            if (static_cast<std::uint64_t>(entry.token) >= vocab_size) {
                ApiError error;
                error.status  = 400;
                error.param   = "logit_bias";
                error.code    = "invalid_logit_bias";
                error.message = "logit_bias names token " + std::to_string(entry.token) +
                                ", past the model's vocabulary (" + std::to_string(vocab_size) +
                                ")";
                throw ApiException(std::move(error));
            }
        }
        choose_speculation(prepared.enable_thinking, request.draft_tokens, request_options,
                           prepared);
        prepared.prompt_tokens = static_cast<int>(prompt.summary().prompt_tokens);
        prepared.preparation   = prompt.preparation_stats();
        prepared.prepare_seconds =
            std::chrono::duration<double>(Clock::now() - prepared.lifetime->started).count();
        prepared.generation = engine_->submit(std::move(prompt), std::move(request_options),
                                              consumer_mode == GenerationConsumerMode::Streaming
                                                  ? ninferno::OutputConsumerMode::Streaming
                                                  : ninferno::OutputConsumerMode::Aggregate,
                                              observation, prepared.lifetime->deadline);
        prepared.sampling   = prepared.generation.resolved_sampling();
    } catch (const ApiException&) { throw; } catch (const ninferno::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
    return prepared;
}

ninferno::PreparedPrompt GenerationService::prepare_raw_prompt(const RawPrompt& raw,
                                                               bool reuses_prefixes) const {
    std::vector<ninferno::TokenId> tokens = raw.tokens;
    if (!raw.text.empty()) { tokens = engine_->tokenize_text(raw.text); }
    // A text starts as a document does for this model (Gemma 4's <bos>); token ids are taken as
    // they are.
    if (raw.tokens.empty()) {
        if (const std::optional<ninferno::TokenId> start = engine_->document_start_token();
            start && (tokens.empty() || tokens.front() != *start)) {
            tokens.insert(tokens.begin(), *start);
        }
    }
    if (tokens.empty()) { bad_request("prompt is empty", "prompt", "invalid_prompt"); }
    const std::uint32_t parts_at =
        reuses_prefixes ? raw_prompts_.parts_at(tokens) : ninferno::kPartsNowhere;
    try {
        return engine_->prepare_tokens(std::move(tokens), reuses_prefixes, parts_at);
    } catch (const std::out_of_range& exception) {
        bad_request(exception.what(), "prompt", "invalid_prompt");
    }
}

void GenerationService::check_draft_depth(std::uint32_t depth) const {
    const std::uint32_t window = product::speculative_window(engine_->options().speculative);
    if (depth <= window) { return; }
    bad_request(window == 0 ? "ninferno.draft_tokens: this server decodes plainly (no drafter is "
                              "loaded), so only 0 is accepted"
                            : "ninferno.draft_tokens must be at most " + std::to_string(window) +
                                  ", the deepest draft depth this server captured at startup",
                "ninferno.draft_tokens", "draft_depth_out_of_range");
}

void GenerationService::choose_speculation(bool thinking, std::optional<std::uint32_t> draft_tokens,
                                           ninferno::RequestOptions& request_options,
                                           PreparedRequest& prepared) const {
    prepared.speculation_fallback = startup_speculation_.fallback;
    prepared.plan_level           = plan_level_;
    if (draft_tokens) {
        // The request's own depth (prepare_impl refused one past the window before any work).
        const SpeculativeOptions& engine = engine_->options().speculative;
        RequestSpeculation speculation   = product::named_request_speculation(
            served_speculation_ ? &served_speculation_->menu : nullptr, engine, *draft_tokens);
        // The label in the form the rest of the server's requests take: the profile's config at
        // depth K under --spec auto, the explicit --spec's otherwise.
        std::string config = "plain";
        if (*draft_tokens > 0 && served_speculation_) {
            const spec::SpeculationMenu& menu = served_speculation_->menu;
            spec::SpecConfig at = menu.primary.config.enabled() ? menu.primary.config : menu.overall.config;
            at.mode             = menu.mode;
            at.k                = static_cast<int>(*draft_tokens);
            config              = at.label();
        } else if (*draft_tokens > 0) {
            SpeculativeOptions label = engine;
            label.draft_tokens       = *draft_tokens;
            config                   = product::speculation_label(label);
        }
        prepared.speculation_config    = std::move(config);
        prepared.speculation_selection = "request";
        prepared.speculation_reason    = "ninferno.draft_tokens";
        prepared.speculation_fallback  = "none";
        prepared.speculation_floor     = speculation.acceptance_floor;
        request_options.execution.speculation = std::move(speculation);
        return;
    }
    if (!served_speculation_) {
        prepared.speculation_config    = startup_speculation_.config;
        prepared.speculation_selection = startup_speculation_.selection;
        prepared.speculation_reason    = startup_speculation_.reason;
        prepared.speculation_floor     = startup_speculation_.floor;
        return;
    }
    const spec::SpeculationMenu& menu = served_speculation_->menu;
    const spec::MenuChoice* choice    = &menu.primary;
    if (!options_.per_request_speculation) {
        prepared.speculation_selection = "fixed";
        prepared.speculation_reason    = "--spec-select fixed";
    } else {
        choice                         = &menu.pick(thinking);
        prepared.speculation_selection = "thinking";
        prepared.speculation_reason    = thinking ? "thinking request" : "non-thinking request";
        request_options.execution.speculation = product::request_speculation(menu, *choice);
    }
    prepared.speculation_config = choice->config.enabled() ? choice->config.label() : "plain";
    prepared.speculation_note   = choice->note;
    // The fit fallback the server runs in place of the profile's choice: why.
    if (!served_speculation_->fit_fallback.empty()) {
        prepared.speculation_note +=
            (prepared.speculation_note.empty() ? "fit fallback: " : "; fit fallback: ") +
            served_speculation_->fit_fallback;
    }
    prepared.speculation_floor =
        choice->config.enabled() ? product::watchdog_floor(choice->floor) : 0.0;
}

std::shared_ptr<const ninferno::OutputConstraint>
GenerationService::compile_output_constraint(const OutputConstraintRequest& constraint,
                                             bool follows_reasoning, bool special_tokens_visible,
                                             const CancellationView& cancellation) const {
    ninferno::OutputConstraintSpec spec;
    spec.kind                   = constraint.kind;
    spec.definition             = constraint.definition;
    spec.choices                = constraint.choices;
    spec.compact_json           = constraint.compact_json;
    spec.tools                  = constraint.tools;
    spec.tool_requirement       = constraint.tool_requirement;
    spec.named_tool             = constraint.named_tool;
    spec.parallel_tool_calls    = constraint.parallel_tool_calls;
    spec.answer_schema          = constraint.answer_schema;
    spec.follows_reasoning      = follows_reasoning;
    spec.special_tokens_visible = special_tokens_visible;
    spec.reads_answer_header    = constraint.reads_answer_header;
    try {
        return engine_->compile_output_constraint(spec, cancellation);
    } catch (const ninferno::OutputConstraintError& exception) {
        ApiError error;
        error.param   = constraint.param;
        error.code    = exception.code();
        error.message = exception.what();
        if (exception.code() == "constraint_compiler_busy") {
            error.status = 503;
            error.type   = "server_error";
        }
        throw ApiException(std::move(error));
    }
}

std::function<bool()> GenerationService::abortable(std::function<bool()> is_cancelled) const {
    return [this, external = std::move(is_cancelled)] {
        return aborting_.load() || (external && external());
    };
}

int GenerationService::count_prompt_tokens(const GenerationRequest& request,
                                           std::function<bool()> is_cancelled) const {
    is_cancelled                 = abortable(std::move(is_cancelled));
    const bool request_has_media = request.media_item_count() != 0;
    if (request_has_media && !options_.enable_vision) {
        const std::invalid_argument error("Vision is disabled for this server");
        throw_invalid_input(error, "vision_disabled");
    }
    const std::shared_ptr<RequestLifetime> lifetime = acquire_lifetime(
        count_capacity_, DeadlinePolicy::ClientPendingTimeout, "token count queue is full");
    const Clock::time_point deadline        = lifetime->deadline;
    const ResolvedPromptSemantics semantics = resolve_prompt_semantics(request, options_);
    try {
        std::size_t remaining_media_bytes =
            std::min(options_.max_request_bytes, ninferno::kMaximumPromptMediaBytes);
        ninferno::PromptInput input =
            to_prompt_input(request, semantics, [&](const ContentPart& part) {
                return acquire_media(part, deadline, is_cancelled, remaining_media_bytes, options_);
            });
        check_preparation_control(deadline, is_cancelled);
        const PreparationControl control{
            .deadline     = deadline,
            .cancellation = CancellationView(is_cancelled),
        };
        const int prompt_tokens =
            static_cast<int>(engine_->count_tokens(std::move(input), control));
        check_preparation_control(deadline, is_cancelled);
        return prompt_tokens;
    } catch (const ApiException&) { throw; } catch (const ninferno::RequestError& exception) {
        throw_request_error(exception);
    } catch (const std::invalid_argument& exception) {
        throw_invalid_input(exception, "invalid_prompt");
    }
}

bool GenerationService::await_admission(PreparedRequest& prepared,
                                        std::function<bool()> is_cancelled) {
    return prepared.generation.wait_admitted(
        ninferno::CancellationView(abortable(std::move(is_cancelled))));
}

GenerationOutcome GenerationService::run(PreparedRequest& prepared, const StreamSink* sink,
                                         std::function<bool()> is_cancelled) {
    std::unique_ptr<ServiceOutputSink> output_sink;
    if (sink != nullptr) { output_sink = std::make_unique<ServiceOutputSink>(*sink, *engine_); }
    ninferno::OutputSink* public_sink = output_sink.get();
    const ninferno::CancellationView cancellation(
        [external = abortable(std::move(is_cancelled)), sink]() {
            return external() || (sink != nullptr && sink->is_cancelled && sink->is_cancelled());
        });

    ninferno::GenerationResult result;
    try {
        result = prepared.generation.wait(public_sink, cancellation);
    } catch (const ninferno::RequestError& exception) {
        if (exception.kind() != ninferno::RequestErrorKind::NumericalFailure) {
            throw_request_error(exception);
        }
        ApiError error = request_error_to_api_error(exception);
        error.message += numerical_failure_context(load_summary());
        throw ApiException(std::move(error));
    }
    if (result.constraint.violated && prepared.steer_constraint) {
        // The header steer is the server's, not the client's: the output stands, and a call the
        // model wrote past it is cut as without the steer.
        std::fprintf(stderr, "[serve] tool_choice none steer not enforced: %s\n",
                     result.constraint.violation.c_str());
    } else if (result.constraint.violated) {
        // Never present unenforced output as conforming.
        ApiError error;
        error.status  = 500;
        error.type    = "server_error";
        error.code    = "structured_output_violation";
        error.message = "the requested output constraint could not be enforced: " +
                        result.constraint.violation;
        if (result.constraint.too_slow) {
            // Not a 5xx, which clients send again on their own.
            error.status = 400;
            error.type   = "invalid_request_error";
            error.code   = "constraint_too_slow";
        }
        throw ApiException(std::move(error));
    }
    GenerationOutcome outcome;
    if (prepared.sampling.logprobs >= 0) {
        outcome.logprobs = served_logprobs(*engine_, result.logprobs);
    }
    outcome.text                = std::move(result.content);
    outcome.reasoning           = std::move(result.reasoning);
    outcome.prompt_tokens       = static_cast<int>(result.prompt.prompt_tokens);
    outcome.completion_tokens   = static_cast<int>(result.generated_token_ids.size());
    outcome.reasoning_tokens    = static_cast<int>(result.reasoning_tokens);
    outcome.reasoning_span_tokens = result.reasoning_span_tokens;
    outcome.thinking            = result.thinking;
    outcome.finish_reason       = result.finish_reason;
    outcome.matched_stop_string = std::move(result.matched_stop_string);

    outcome.metrics.prepare_seconds = prepared.prepare_seconds;
    outcome.metrics.ttft_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.first_token_seconds - result.timings.prepare_seconds);
    outcome.metrics.vision_seconds          = result.timings.vision_seconds;
    outcome.metrics.prefill_seconds         = result.timings.prefill_seconds;
    outcome.metrics.decode_seconds          = result.timings.decode_seconds;
    outcome.metrics.prompt_wall_seconds     = result.timings.prompt_wall_seconds;
    outcome.metrics.generation_wall_seconds = result.timings.generation_wall_seconds;
    outcome.metrics.total_seconds =
        prepared.prepare_seconds +
        std::max(0.0, result.timings.total_seconds - result.timings.prepare_seconds);
    outcome.metrics.engine_timing               = result.engine_timing;
    outcome.metrics.prefix_cache_hit_tokens     = result.reused_prompt_tokens;
    outcome.metrics.prefix_reuse_path           = result.prefix_reuse_path;
    outcome.metrics.materialization             = result.materialization;
    outcome.metrics.speculative_backend         = result.speculative.backend;
    outcome.metrics.speculative_draft_window    = result.speculative.draft_window;
    outcome.metrics.speculative_rounds          = result.speculative.rounds;
    outcome.metrics.speculative_draft_tokens    = result.speculative.drafted_tokens;
    outcome.metrics.speculative_accepted_tokens = result.speculative.accepted_tokens;
    outcome.metrics.speculative_fallback_steps  = result.speculative.fallback_steps;
    outcome.metrics.speculative_constraint_fallback_steps =
        result.speculative.constraint_fallback_steps;
    outcome.metrics.speculative_accepted_per_position =
        std::move(result.speculative.accepted_per_position);
    outcome.metrics.speculative_config                = prepared.speculation_config;
    outcome.metrics.speculative_selection             = prepared.speculation_selection;
    outcome.metrics.speculative_reason                = prepared.speculation_reason;
    outcome.metrics.speculative_note                  = prepared.speculation_note;
    outcome.metrics.speculative_floor                 = prepared.speculation_floor;
    outcome.metrics.speculative_plain_steps           = result.speculative.plain_steps;
    outcome.metrics.speculative_wide_rounds           = result.speculative.wide_rounds;
    outcome.metrics.speculative_capped_rounds         = result.speculative.capped_rounds;
    outcome.metrics.speculative_copy_rounds           = result.speculative.copy_rounds;
    outcome.metrics.speculative_copy_accepted         = result.speculative.copy_accepted_tokens;
    outcome.metrics.speculative_side_drafted          = result.speculative.side_drafted_tokens;
    outcome.metrics.speculative_mended_rounds         = result.speculative.mended_rounds;
    outcome.metrics.speculative_trips_held            = result.speculative.shared_trip_deferrals;
    outcome.metrics.speculative_load_plain            = result.speculative.load_plain;
    outcome.metrics.speculative_context_plain         = result.speculative.context_plain;
    outcome.metrics.speculative_watchdog_tripped      = result.speculative.watchdog_tripped;
    outcome.metrics.speculative_watchdog_round        = result.speculative.watchdog_round;
    outcome.metrics.speculative_step_downs            = result.speculative.step_downs;
    outcome.metrics.speculative_final_draft_window    = result.speculative.final_draft_window;
    outcome.metrics.speculative_fallback =
        speculation_fallback(outcome.metrics, prepared.speculation_fallback);
    outcome.metrics.constraint_masked_positions = result.constraint.masked_positions;
    outcome.metrics.constraint_dictated_tokens   = result.constraint.dictated_tokens;
    outcome.metrics.constraint_mask_host_seconds = result.constraint.mask_host_seconds;

    outcome.tool_calls      = std::move(result.tool_calls);
    outcome.tool_call_parse = result.tool_call_parse;
    if (prepared.discard_tool_calls && !outcome.tool_calls.empty()) {
        // tool_choice none: the calls were read out of the text (PromptOptions::
        // tool_calls_discarded) and are not the answer.
        outcome.tool_calls_discarded = static_cast<std::uint32_t>(outcome.tool_calls.size());
        outcome.tool_calls.clear();
    }
    return outcome;
}

void GenerationService::warmup() {
    GenerationRequest request;
    ChatTurn turn;
    turn.role = ChatRole::User;
    ContentPart content;
    content.kind     = ContentKind::Text;
    content.text     = "hi";
    content.type_raw = "text";
    turn.content.push_back(std::move(content));
    request.messages.push_back(std::move(turn));
    request.max_tokens = 4;
    PreparedRequest prepared =
        prepare_impl(request, GenerationConsumerMode::Aggregate, {}, {}, {},
                     CacheParticipation::Disabled, DeadlinePolicy::UnboundedStartup);
    // The grammar vocabulary, a tenth of a second of the host's work, is built meanwhile.
    auto vocabulary = std::async(std::launch::async, [this] {
        return engine_->compile_output_constraint(
            {.kind = ninferno::OutputConstraintKind::JsonObject});
    });
    run(prepared, nullptr);
    (void)vocabulary.get();

    // Exercise the device mask path once, so a platform that cannot map host memory fails at
    // startup rather than on the first structured request.
    request.output_constraint = OutputConstraintRequest{
        .kind = ninferno::OutputConstraintKind::JsonObject, .param = "warmup"};
    request.enable_thinking   = false;
    PreparedRequest constrained =
        prepare_impl(request, GenerationConsumerMode::Aggregate, {}, {}, {},
                     CacheParticipation::Disabled, DeadlinePolicy::UnboundedStartup);
    run(constrained, nullptr);
}

} // namespace ninferno::serve
