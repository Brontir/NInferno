#include "ninferno/engine.h"

#include "artifact/file_io.h"
#include "core/debug_poison.h"
#include "core/host_cpu_quota.h"
#include "core/device.h"
#include "core/device_class.h"
#include "core/host_memory.h"
#include "core/nvtx.h"
#include "core/paged_kv_cache.h"
#include "core/sha256.h"
#include "core/startup.h"
#include "models/qwen3_5/execution/prefill_cuts.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/route_table.h"
#include "ops/route_options.h"
#include "ops/route_pins.h"
#include "ops/generic/shortlist.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/route_duel.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/route_table.h"
#include "ops/generic/generic_gemm.h"
#include "runtime/engine/backend.h"
#include "runtime/engine/decision_fingerprint.h"
#include "runtime/engine/decision_routes.h"
#include "runtime/engine/process_options_lease.h"
#include "runtime/engine/decision_sources.h"
#include "runtime/engine/family_registry.h"
#include "runtime/engine/model_instance.h"
#include "structured/constraint.h"
#include "structured/output_constraint.h"
#include "structured/schema_support.h"
#include "text/ordered_json.h"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace ninferno {
namespace {

using runtime::ProcessOptionsLease;

// The maintainer options, on the device just bound. `first`: no other engine is alive, so every
// process-wide value is set afresh. A shared shortlist must also match this Engine's device.
void apply_maintainer_options(const MaintainerOptions& m, const DeviceContext& device, bool first) {
    if (m.route_policy == RoutePolicy::Shortlist) {
        const auto& board = device.device_class();
        if (first) {
            ops::detail::generic::load_shortlist(m.route_dir, &board);
        } else {
            ops::detail::generic::validate_shortlist_device(board);
        }
    }
    if (first) {
        // Every device back to the default lookup in --route-dir (an earlier engine's explicit
        // table dropped), before this engine's own table, if any, loads.
        ops::set_route_table_dir(m.route_dir);
    }
    if (!m.route_table.empty() &&
        (first || !ops::route_table_loaded(utf8_path(m.route_table)))) {
        (void)ops::load_route_table_option(m.route_table);
    }
    if (!first) { return; }
    ops::set_route_pins({m.prefill_route, m.decode_route, m.moe_path});
    if (m.route_policy != RoutePolicy::Shortlist) { ops::detail::generic::clear_shortlist(); }
    ops::set_route_policy(m.route_policy);
    ops::detail::generic::set_dense_tune(m.dense_tune, m.tune_cache);
    ops::set_moe_tune(m.moe_tune, m.tune_cache);
    models::qwen3_5::execution::set_debug_prefill_cuts(m.debug_prefill_cuts);
    set_debug_poison(m.debug_poison, m.debug_poison_skip);
    artifact::set_artifact_io(m.artifact_io);
}

// A route pin whose family this build and GPU hold no kernel of is refused before any weight is
// read, naming the families that run here (ops/route_pins.h).
template <class Family, std::size_t N>
void refuse_pin_off_device(Family pin, const Family (&all)[N], const char* option,
                           const char* (*name)(Family) noexcept) {
    if (ops::detail::generic::pin_family_on_device(pin)) { return; }
    std::string here;
    for (const Family f : all) {
        if (!ops::detail::generic::pin_family_on_device(f)) { continue; }
        here += (here.empty() ? "" : ", ") + std::string(name(f));
    }
    throw std::invalid_argument(std::string(option) + " " + name(pin) + ": this build and GPU (" +
                                device_class().id() + ") have no " + name(pin) +
                                " kernels; the families that run here: " + here);
}

void refuse_pins_off_device(const MaintainerOptions& m) {
    static constexpr PrefillRoute kPrefill[] = {PrefillRoute::A16, PrefillRoute::W4a8,
                                                PrefillRoute::I8, PrefillRoute::Mmq,
                                                PrefillRoute::W4a4};
    static constexpr DecodeRoute kDecode[]   = {DecodeRoute::A16, DecodeRoute::R8, DecodeRoute::Vec,
                                                DecodeRoute::Mmq};
    refuse_pin_off_device(m.prefill_route, kPrefill, "--prefill-route", &prefill_route_name);
    refuse_pin_off_device(m.decode_route, kDecode, "--decode-route", &decode_route_name);
}

DeviceContext initialize_device(const EngineOptions& options, ProcessOptionsLease& lease) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    DeviceContext device(options.device, options.pacing.cuda_sync);
    // The automatic wait: a CPU quota stops a thread that sleeps as well, so there the probes of
    // RoundPacing choose.
    if (options.pacing.cuda_sync == CudaSyncSchedule::Spin &&
        options.pacing.wait == DecodeWait::Auto && !read_host_cpu_quota().set()) {
        device.sleep_while_cores_are_busy();
    }
    refuse_pins_off_device(options.maintainer);
    apply_maintainer_options(options.maintainer, device, lease.first());
    lease.applied();
    phase.complete();
    return device;
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    if (const std::uint32_t window = options.stop.repetition_window;
        window != 0 && (window < kRepetitionMinimumWindow || window > kRepetitionMaximumWindow)) {
        throw std::invalid_argument("repetition_window must be 0 or in [" +
                                    std::to_string(kRepetitionMinimumWindow) + ", " +
                                    std::to_string(kRepetitionMaximumWindow) + "]");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.execution.speculation             = options.execution.speculation;
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.constraint                        = std::move(options.constraint);
    return resolved;
}

runtime::HostFacts host_facts() {
    runtime::HostFacts host;
    host.logical_cores = usable_logical_cores();
    try {
        if (const auto memory = read_host_memory()) { host.ram_bytes = memory->total_bytes; }
    } catch (const std::exception&) {}
    return host;
}

// The decision fingerprint of a constructed Engine (runtime/engine/decision_fingerprint.h): the
// facts, sources and environment are collected here, where CUDA and files may be read, and handed
// to the pure collectors. `requested`: the options as the caller passed them; `resolved`:
// Engine::options() after the plan.
void fingerprint_decisions_or_throw(LoadSummary& load, const EngineOptions& requested,
                                    const EngineOptions& resolved, const MemorySummary& memory) {
    runtime::DecisionInputs in;
    int driver_version = 0;
    if (cudaDriverGetVersion(&driver_version) != cudaSuccess) {
        (void)cudaGetLastError();
        driver_version = 0;
    }
    runtime::HostFacts host = host_facts();
    host.cpu_quota_us       = load.cpu_quota_us;
    host.cpu_period_us      = load.cpu_quota_period_us;
    in.facts =
        runtime::facts_of(device_class(resolved.device), build_features(), driver_version, host);
    // The kernel facts this start's prices read (#612 step 10): the committed snapshot of the
    // label its kernels run (sass_arch), by its text's digest; "none" where the device runs PTX the
    // driver compiled and the prices read no snapshot, or none is committed for its label.
    {
        namespace kf                    = ops::detail::generic::kernel_facts;
        const auto label                = kf::sass_arch();
        const std::string digest        = label ? kf::snapshot_sha256(*label) : std::string();
        in.facts["kernel_facts_sha256"] = digest.empty() ? std::string("none") : digest;
    }
    in.build   = runtime::build_of();
    in.options = runtime::options_of(
        requested, load.source_identity.empty() ? std::string("unreadable") : load.source_identity,
        load.prefill_signature, runtime::drafter_identity(requested.speculative.drafter));
    for (const auto& [key, value] : requested.speculative.decision_sources) {
        in.sources[key] = value;
    }
    const ops::RouteTableStatus routes = ops::route_table_status();
    std::string route_table;
    if (routes.loaded) {
        in.sources["route_table"] =
            utf8_file_name(path_from_utf8(routes.path)) + " sha256:" + routes.content_sha256;
        in.sources["route_table.class"] = routes.gpu_class;
        route_table                     = routes.content_sha256;
        if (!routes.lender_sha256.empty()) {
            in.sources["route_table.lenders"] = routes.lender_sha256;
            route_table += " + " + routes.lender_sha256;
        }
    } else {
        in.sources["route_table"] = "none";
    }
    if (requested.maintainer.route_policy == RoutePolicy::Shortlist) {
        in.sources["shortlist"] = ops::detail::generic::shortlist_source();
    }
    for (auto& [key, value] : ops::detail::generic::dense_tune_sources()) {
        in.sources[key] = std::move(value);
    }
    // What a start's own timings left: the duels' winners, where it held them, and the rounds'
    // verdicts on the companion's tile.
    if (runtime::takes_route_duels(requested)) {
        in.sources["route_duel"] =
            ops::detail::generic::route_duel_source(ops::detail::generic::seen_problems());
    }
    if (runtime::round_tiles_of(requested, device_class(resolved.device)) == RoundTiles::Auto) {
        in.sources["round_tiles"] =
            ops::detail::generic::round_tiles_source(ops::detail::generic::seen_problems());
    }
    for (auto& [key, value] : ops::moe_tune_sources()) { in.sources[key] = std::move(value); }
    in.sources["context_cost.presets"] =
        runtime::context_cost_presets_source(requested.context_cost.preset_path);
    // The bytes the served Frontend compiled, not a later read of the path; a plan built without a
    // Frontend names the file as it reads now.
    in.sources["chat_template"] = !load.chat_template_source.empty()
                                      ? load.chat_template_source
                                      : runtime::chat_template_source(requested.chat_template_path);
    for (auto& [key, value] : runtime::context_cost_sources_of(load.context_cost)) {
        in.sources[key] = std::move(value);
    }
    in.plan     = runtime::plan_of(resolved, memory, ops::route_table_breakpoints(17), route_table,
                                   load.decode_steps_per_round);
    in.taint    = runtime::taint_of(in);
    {
        const auto seen = ops::detail::generic::seen_problems();
        // Under the start's --route-policy, which the options section records (route_policy_of).
        in.routes = runtime::routes_of(device_class(resolved.device), seen, memory.prefill_chunk,
                                       resolved.activations == ActivationMode::Exact,
                                       resolved.maintainer.route_policy);
        in.route_evidence = runtime::route_evidence_of(
            device_class(resolved.device), seen, memory.prefill_chunk,
            resolved.activations == ActivationMode::Exact, resolved.maintainer.route_policy);
    }
    in.observed = runtime::observed_of(memory);
    in.observed.merge(runtime::observed_of(device_class(resolved.device)));
    in.observed.merge(runtime::artifact_ids_of(
        load.artifact_id.empty() ? std::string("unreadable") : load.artifact_id,
        runtime::drafter_artifact_id(requested.speculative.drafter)));
    const runtime::DecisionFingerprint fingerprint = runtime::decision_fingerprint(in);
    load.decision_fingerprint                      = fingerprint.value;
    load.decision_manifest                         = fingerprint.manifest;
    load.decision_canonical                        = fingerprint.canonical;
    load.decision_observed                         = fingerprint.observed;
    load.decision_routes                           = fingerprint.routes;
    load.decision_route_evidence                   = fingerprint.route_evidence;
    load.metadata.decision_fingerprint             = fingerprint.value;
    load.metadata.decision_manifest                = fingerprint.manifest;
    load.decision_taint.clear();
    for (const auto& [what, detail] : in.taint) {
        load.decision_taint.push_back(what + "=" + detail);
    }
}

// Fingerprinting never stops a start: an input that cannot be read (a file, a name the platform
// cannot convert) leaves the fingerprint "unreadable" and says why in the taint.
void fingerprint_decisions(LoadSummary& load, const EngineOptions& requested,
                           const EngineOptions& resolved, const MemorySummary& memory) {
    // Which board: beside the fingerprint, not in it (core/device_identity.h).
    try {
        const DeviceIdentity& board     = device_class(resolved.device).identity;
        // An unreported address or UUID stays empty (ModelMetadata), never a sentinel's text.
        if (pci_known(board)) { load.metadata.device_pci_bus_id = pci_bus_id_text(board); }
        if (uuid_known(board)) { load.metadata.device_uuid = uuid_text(board); }
    } catch (const std::exception&) {}
    std::string why;
    try {
        fingerprint_decisions_or_throw(load, requested, resolved, memory);
        return;
    } catch (const std::exception& error) { why = error.what(); } catch (...) {
        why = "unknown error";
    }
    load.decision_fingerprint          = "unreadable";
    load.decision_manifest             = "unreadable";
    load.metadata.decision_fingerprint = "unreadable";
    load.metadata.decision_manifest    = "unreadable";
    load.decision_canonical.clear();
    load.decision_observed.clear();
    load.decision_routes.clear();
    load.decision_route_evidence.clear();
    load.decision_taint = {"fingerprint=unreadable: " + why};
}

std::string context_capacity_error(std::size_t prompt_tokens, std::uint32_t max_context) {
    return "prepared prompt has " + std::to_string(prompt_tokens) +
           " tokens, exceeding Engine max_context " + std::to_string(max_context);
}

} // namespace

class PreparedPrompt::Impl {
public:
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         std::unique_ptr<runtime::PromptBox> prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    std::unique_ptr<runtime::PromptBox> value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    return impl_ != nullptr && impl_->value ? impl_->value->token_ids()
                                            : std::span<const TokenId>{};
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<void> keep_alive, std::unique_ptr<runtime::SubmissionBox> submission,
         ResolvedSamplingParameters sampling, OutputConsumerMode consumer_mode)
        : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)),
          sampling_(sampling), consumer_mode_(consumer_mode) {}

    // A sink for a streamed request, none for an aggregated one: checked before the handle is
    // consumed, so a wrong call leaves the request running and the handle waitable.
    void check_sink(const OutputSink* sink) const {
        if ((consumer_mode_ == OutputConsumerMode::Streaming) != (sink != nullptr)) {
            throw std::invalid_argument(
                "GenerationHandle wait sink does not match its submitted consumer mode");
        }
    }

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return submission_->wait(sink, cancellation);
    }

    bool wait_admitted(const CancellationView& cancellation) {
        return submission_->wait_admitted(cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    // Declared first, destroyed last: the Engine outlives the submission that reads its core.
    std::shared_ptr<void> keep_alive_;
    std::unique_ptr<runtime::SubmissionBox> submission_;
    ResolvedSamplingParameters sampling_;
    OutputConsumerMode consumer_mode_ = OutputConsumerMode::Aggregate;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

bool GenerationHandle::wait_admitted(const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    return impl_->wait_admitted(cancellation);
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    impl_->check_sink(sink);
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options)
        : Impl(engine_options, runtime::admit_engine_options(engine_options)) {}

    // `requested`: the options as the caller passed them, which the decision fingerprint records.
    Impl(const EngineOptions& requested, EngineOptions normalized)
        : options(std::move(normalized)), process_options(options),
          device(initialize_device(options, process_options)) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        // This start's own record of the generic path's problems (decision_routes.h).
        ops::detail::generic::clear_seen_problems();
        backend             = runtime::make_backend(options, device);
        // The gate is the construction's (EngineOptions::plan_gate): it may hold the caller's
        // state, which need not outlive the call.
        options.plan_gate = nullptr;
        // Engine::options() reports the effective values: the resolved cached state count, an
        // automatic max_context, the prefill chunk and an automatic Host tier too.
        const MemorySummary memory               = backend->memory_summary();
        options.max_context                      = memory.max_context;
        options.prefill_chunk                    = memory.prefill_chunk;
        options.ring_pages                       = paged_kv_pages(memory.plan.chosen.ring_tokens);
        options.context_cache.device_state_slots = memory.cached_device_states;
        if (memory.host_tier_automatic) {
            options.context_cache.host_state_slots       = memory.host_state_capacity_slots;
            options.context_cache.host_kv_capacity_bytes = memory.host_kv_capacity_bytes;
        }
        load                = backend->load_summary();
        load.cuda_sync_mode = device.sync_mode();
        load.metadata.plan  = memory.plan;
        sampling_defaults   = backend->sampling_defaults();
        fingerprint_decisions(load, requested, options, memory);
    }

    ~Impl() noexcept {
        device.bind_to_current_thread_noexcept();
        backend.reset();
        try {
            device.synchronize();
        } catch (...) {}
    }

    // Built on first use: the grammar vocabulary covers the whole token domain, so an Engine that
    // never serves a constrained request pays nothing for it.
    [[nodiscard]] structured::ConstraintCompiler& constraint_compiler() const {
        std::lock_guard lock(constraint_mutex);
        if (!compiler) {
            compiler =
                std::make_unique<structured::ConstraintCompiler>(backend->grammar_vocabulary());
        }
        return *compiler;
    }

    // Every token's bytes (Engine::token_bytes), built on first use.
    [[nodiscard]] const std::vector<std::string>& token_vocabulary() const {
        std::lock_guard lock(vocabulary_mutex);
        if (!vocabulary) { vocabulary = backend->grammar_vocabulary().token_bytes; }
        return *vocabulary;
    }

    EngineOptions options;
    // Before the device: alive while the engine is, released after its backend is gone.
    ProcessOptionsLease process_options;
    DeviceContext device;
    std::unique_ptr<runtime::Backend> backend;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
    mutable std::mutex constraint_mutex;
    mutable std::unique_ptr<structured::ConstraintCompiler> compiler;
    mutable std::mutex vocabulary_mutex;
    mutable std::optional<std::vector<std::string>> vocabulary;
};

Engine::Engine(EngineOptions options) {
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    runtime::PreparedBox prepared = impl_->backend->prepare(std::move(input), control);
    const PromptSummary& info     = prepared.summary;
    const SamplingMode sampling_mode =
        info.thinking() ? SamplingMode::Thinking : SamplingMode::NonThinking;
    if (info.prompt_tokens > impl_->backend->prompt_capacity()) {
        throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
    }
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        info, prepared.preparation, sampling_mode, std::move(prepared.prompt)));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const std::uint32_t capacity = impl_->backend->prompt_capacity();
    if (token_ids.size() > capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           context_capacity_error(token_ids.size(), capacity));
    }
    runtime::PreparedBox prepared =
        impl_->backend->prepare_tokens(std::move(token_ids), allow_prefix_identity);
    if (prepared.summary.prompt_tokens > capacity) {
        throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
    }
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(prepared.summary,
                                                                 prepared.preparation,
                                                                 SamplingMode::Thinking,
                                                                 std::move(prepared.prompt)));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->backend->tokenize_text(text);
}

std::vector<std::string> Engine::token_bytes(std::span<const TokenId> tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    const std::vector<std::string>& vocabulary = impl_->token_vocabulary();
    std::vector<std::string> out;
    out.reserve(tokens.size());
    for (const TokenId token : tokens) {
        out.push_back(token >= 0 && static_cast<std::size_t>(token) < vocabulary.size()
                          ? vocabulary[static_cast<std::size_t>(token)]
                          : std::string());
    }
    return out;
}

std::optional<TokenId> Engine::document_start_token() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->backend->document_start_token();
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target) {
    ScoreDetail none;
    return score_tokens(std::move(tokens), first_target, ScoreDetailRequest{}, none);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target,
                                        const ScoreDetailRequest& request, ScoreDetail& detail) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    if (request.top_k > 64 || request.given_k > 64) {
        throw std::invalid_argument("score_tokens: top_k and given_k must be at most 64");
    }
    const std::size_t targets = tokens.size() - first_target;
    if (request.given_ids.size() != targets * request.given_k) {
        throw std::invalid_argument("score_tokens: given_ids must hold given_k ids per target");
    }
    PreparedPrompt prompt      = prepare_tokens(std::move(tokens), false);
    const std::size_t expected = prompt.summary().prompt_tokens - first_target;
    detail                     = {};
    std::vector<float> result =
        impl_->backend->score(std::move(prompt.impl_->value), first_target, request, detail);
    if (result.size() != expected || detail.top_ids.size() != expected * request.top_k ||
        detail.top_logprobs.size() != expected * request.top_k ||
        detail.given_logprobs.size() != expected * request.given_k) {
        throw std::logic_error("target Program returned an invalid causal score count");
    }
    return result;
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->backend->count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

std::shared_ptr<const OutputConstraint>
Engine::compile_output_constraint(const OutputConstraintSpec& spec,
                                  const CancellationView& cancellation) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("compile_output_constraint requires a Generation Engine");
    }
    structured::ConstraintCompiler& compiler = impl_->constraint_compiler();
    const auto given_up                      = [&] { return cancellation.requested(); };
    if (spec.kind != OutputConstraintKind::ToolCalls) {
        if (!spec.engine_rendered) {
            return std::make_shared<const OutputConstraint>(compiler.compile(spec, given_up),
                                                            &compiler);
        }
        // Only the tool-call markup rendered below is the Engine's own: a caller's structural tag
        // keeps its EBNF formats priced as free grammars (structured::declares_free_grammar).
        OutputConstraintSpec caller = spec;
        caller.engine_rendered      = false;
        return std::make_shared<const OutputConstraint>(compiler.compile(caller, given_up),
                                                        &compiler);
    }
    // Tool calls are model markup: the Frontend renders it as a structural tag after every strict
    // argument schema passed the same support policy as a response_format schema.
    std::vector<ToolCallConstraintTool> tools = spec.tools;
    for (ToolCallConstraintTool& tool : tools) {
        if (!tool.strict) { continue; }
        const nlohmann::ordered_json schema = text::parse_ordered_json(tool.parameters_json);
        if (schema.is_discarded() || !schema.is_object()) {
            throw OutputConstraintError("invalid_schema", "tool '" + tool.name +
                                                              "' parameters are not a JSON object");
        }
        try {
            tool.parameters_json = structured::normalize_tool_parameters_schema(schema).dump();
        } catch (const OutputConstraintError& error) {
            throw OutputConstraintError(error.code(),
                                        "tool '" + tool.name + "' parameters: " + error.what());
        }
    }
    OutputConstraintSpec rendered = spec;
    rendered.kind                 = OutputConstraintKind::StructuralTag;
    rendered.engine_rendered      = true;
    rendered.tools.clear();
    // With an answer schema the text answer is that JSON: the markup alternative is calls only.
    const ToolCallRequirement requirement =
        !spec.answer_schema.empty() && spec.tool_requirement == ToolCallRequirement::Optional
            ? ToolCallRequirement::Required
            : spec.tool_requirement;
    try {
        rendered.definition = impl_->backend->tool_call_structural_tag(
            tools, requirement, spec.named_tool, spec.parallel_tool_calls);
    } catch (const std::invalid_argument& error) {
        throw OutputConstraintError("invalid_tool_constraint", error.what());
    }
    return std::make_shared<const OutputConstraint>(compiler.compile(rendered, given_up),
                                                    &compiler);
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (observation.live_timings) { observation.phase_timings = true; }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    if (const auto& constraint = options.constraint.compiled) {
        {
            std::lock_guard lock(impl_->constraint_mutex);
            if (constraint->compiled() == nullptr || constraint->owner() != impl_->compiler.get()) {
                throw std::invalid_argument("output constraint was not compiled by this Engine");
            }
        }
        const bool visible = options.output.raw || options.output.preserve_special_tokens;
        if (structured::vocabulary_view(*constraint->compiled()).special_tokens_visible != visible) {
            throw std::invalid_argument(
                "output constraint special-token visibility does not match OutputOptions");
        }
        // A constrained output ends where its grammar does: the grammar admits the checkpoint's
        // stop tokens only once it is complete, so they stay stops under ignore_eos too. Without
        // them the accepted stop token did not end the output, and the next round's mask failed
        // the request (HTTP 500 structured_output_violation).
        options.stop.include_model_defaults = true;
    }
    // Checked here, not at planning on the engine thread, so a bad id is the caller's error.
    const std::uint64_t vocab_size = impl_->load.metadata.vocab_size;
    for (const LogitBias& entry : options.execution.sampling.logit_bias) {
        if (static_cast<std::uint64_t>(entry.token) >= vocab_size) {
            throw std::invalid_argument("logit_bias names token " + std::to_string(entry.token) +
                                        ", past the model's vocabulary (" +
                                        std::to_string(vocab_size) + ")");
        }
    }
    // Log probabilities come from the plain sampler: one sampled token a step.
    if (options.execution.sampling.logprobs) {
        options.execution.speculation = RequestSpeculation{};
    }
    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options));
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            context_capacity_error(prompt_summary.prompt_tokens, impl_->options.max_context));
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission final : runtime::SubmissionBox {
            GenerationResult result;

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
                // The sink matches the consumer mode (GenerationHandle::Impl::check_sink).
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                // A stream gets its one GenerationStart (engine.h) even with nothing to emit.
                if (sink != nullptr) { sink->start(GenerationStart{.prompt = result.prompt}); }
                return std::move(result);
            }

            // Nothing queues: its stream starts at once.
            bool wait_admitted(const CancellationView&) override { return true; }
        };

        auto immediate = std::make_unique<ImmediateSubmission>();

        immediate->result.prompt                     = prompt_summary;
        immediate->result.finish_reason              = FinishReason::OutputLimit;
        immediate->result.thinking.configured_budget = resolved_options.execution.thinking.budget;
        immediate->result.timings.prepare_seconds    = prepare_seconds;
        immediate->result.timings.total_seconds      = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling, consumer_mode));
    }

    auto submission = impl_->backend->submit(std::move(prompt.impl_->value), prompt_summary,
                                             prepare_seconds, std::move(resolved_options),
                                             consumer_mode, observation, pending_deadline);
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
        impl_, std::move(submission), resolved_sampling, consumer_mode));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

ModelMetadata Engine::model_metadata() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load.metadata;
}

PlanSummary plan_engine(EngineOptions options) {
    const EngineOptions normalized = runtime::normalize_engine_options(std::move(options));
    // The maintainer options (a route table among them) apply to the dry run as to a start, under
    // the same process-wide lease, held while it plans.
    ProcessOptionsLease process_options(normalized);
    DeviceContext device = initialize_device(normalized, process_options);
    return runtime::plan_model(normalized, device);
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->backend->memory_summary();
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->backend->media_cache_summary();
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->backend->runtime_stats();
}

bool Engine::is_available() const {
    return impl_ != nullptr && impl_->backend != nullptr && impl_->backend->is_available();
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr || impl_->backend == nullptr) { return; }
    impl_->backend->reset_memory_peaks();
}

KeptSessionRelease Engine::release_kept_session(std::string_view session) {
    if (impl_ == nullptr || impl_->backend == nullptr) { return KeptSessionRelease::None; }
    return impl_->backend->release_kept_session(session);
}

} // namespace ninferno
