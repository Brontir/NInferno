#pragma once

// Small fixed-capacity request execution for every backend.

#include "core/debug_poison.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/nvtx.h"
#include "ninferno/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/contract/token_mask.h"
#include "runtime/engine/request_record.h"
#include "structured/output_constraint.h"
#include "runtime/engine/context_cache/resource_manager.h"
#include "runtime/engine/interleave_cost.h"
#include "runtime/engine/scheduler.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/memory_summary.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace ninferno::runtime {

template <class Instance>
class EngineCore {

public:
    using ModelContract      = typename Instance::ModelContract;
    using Program            = typename ModelContract::Program;
    using BasePlan           = typename ModelContract::RequestBasePlan;
    using Plan               = typename ModelContract::AdmissionCandidate;
    using SequenceHandle     = typename ModelContract::SequenceHandle;
    using CaptureOffer       = typename ModelContract::CaptureOffer;
    using PendingBatch       = typename ModelContract::PendingBatch;
    using PreparedPrompt     = typename ModelContract::PreparedPrompt;
    using OutputSession      = typename ModelContract::OutputSession;
    using PublishedOutput    = typename ModelContract::PublishedOutput;
    using Request            = RequestRecord<ModelContract>;
    using Scheduling         = Scheduler<Request>;
    using FifoSnapshot       = typename Scheduling::FifoSnapshot;
    using RoundMembership    = typename Scheduling::RoundMembership;
    using ControlMembership  = typename Scheduling::ControlMembership;
    using ActiveAdmissionSet = typename Scheduling::ActiveAdmissionSet;
    using ExecutionAction    = typename Scheduling::ExecutionAction;
    using AdmissionGrant     = typename Scheduling::AdmissionGrant;
    using ResourceManagement = ResourceManager<ModelContract>;
    using ResourceInspection = typename ResourceManagement::Inspection;
    using Clock              = std::chrono::steady_clock;

    // A model whose frontend continues a prompt by the tokens generated for it resumes a request
    // preempted under a KV lease instead of ending it at its lease.
    static constexpr bool kPreemptible =
        requires(Instance& instance, const PreparedPrompt& prompt,
                 std::span<const TokenId> generated) {
            { instance.frontend.resumable(prompt) } -> std::convertible_to<bool>;
            { instance.frontend.copy(prompt) } -> std::same_as<PreparedPrompt>;
            { instance.frontend.continued(prompt, generated) } -> std::same_as<PreparedPrompt>;
        };

    EngineCore(Instance& instance, DeviceContext& device, const EngineOptions& options,
               ContextMachineCostModel context_cost)
        : instance_(instance), device_(device), max_context_(options.max_context),
          max_concurrency_(options.max_concurrency), answer_share_(options.answer_share),
          max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                           options.max_pending_requests),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
          kv_lease_(options.kv_lease_window != 0),
          resources_(max_concurrency_, options.context_cache.max_private_continuations.value(),
                     options.context_cache.max_shared_prefixes.value(),
                     options.context_cache.enabled,
                     options.context_cache.max_long_anchors_per_continuation.value_or(0),
                     std::move(context_cost)) {
        if (max_concurrency_ == 0 || max_concurrency_ > kMaximumConcurrency ||
            options.max_pending_requests == 0 || pending_timeout_.count() <= 0) {
            throw std::invalid_argument("Engine core bounds are invalid");
        }
        scheduler_.allow_concurrent_prefill(options.concurrent_prefill);
        scheduler_.allow_joint_prefill(!options.concurrent_prefill && max_concurrency_ > 1);
        joint_prompts_pay_ = !instance_.program->prompt_states_on_host();
        resources_.set_kept_tokens(options.context_cache.kept_tokens);
        if (!options.context_cache.max_private_continuations ||
            !options.context_cache.max_shared_prefixes) {
            throw std::logic_error("target admission capacity does not match the Engine");
        }
        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_                   = std::thread([this, startup = std::move(startup)]() mutable {
            try {
                device_.bind_to_current_thread();
                startup.set_value();
            } catch (...) {
                startup.set_exception(std::current_exception());
                return;
            }
            worker_loop();
            // Every request the worker owned is answered before it returns (fail_all_locked).
            worker_exited_.store(true, std::memory_order_release);
        });
        try {
            started.get();
        } catch (...) {
            if (worker_.joinable()) { worker_.join(); }
            throw;
        }
    }

    ~EngineCore() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        if (worker_.joinable()) { worker_.join(); }
    }

    EngineCore(const EngineCore&)            = delete;
    EngineCore& operator=(const EngineCore&) = delete;

    class Submission {
    public:
        Submission() noexcept = default;

        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            const bool streaming = request_->consumer_mode == OutputConsumerMode::Streaming;
            if (streaming != (sink != nullptr)) {
                throw std::invalid_argument(
                    "GenerationHandle wait sink does not match its submitted consumer mode");
            }
            EngineCore* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

        // Blocks until the request is admitted (true) or ends before it (false: wait() then
        // reports why, a queue timeout or a cancellation). A cancellation that fires while it
        // waits cancels the request. The submission stays waitable.
        bool wait_admitted(const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            return owner_->wait_for_admission(*request_, cancellation);
        }

    private:
        Submission(EngineCore& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) {
                owner_->abandon_request(std::move(request_));
            }
            owner_ = nullptr;
        }

        EngineCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;

        friend class EngineCore;
    };

    Submission submit(PreparedPrompt prompt, PromptSummary prompt_summary, double prepare_seconds,
                      ResolvedRequestOptions options, OutputConsumerMode consumer_mode,
                      GenerationObservationOptions observation,
                      Clock::time_point pending_deadline = {}) {
        const Clock::time_point submitted = Clock::now();
        if (pending_deadline == Clock::time_point{}) {
            pending_deadline = submitted + pending_timeout_;
        }
        if (submitted >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired before submission");
        }

        std::uint64_t request_id        = 0;
        std::uint64_t publication_order = 0;
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (outstanding_ >= max_outstanding_) {
                throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
            }
            if (next_request_id_ == 0 || next_publication_order_ == 0) {
                throw std::overflow_error("request identity space exhausted");
            }
            ++outstanding_;
            request_id        = next_request_id_++;
            publication_order = next_publication_order_++;
        }

        std::shared_ptr<Request> request;
        try {
            const std::uint32_t capacity_output =
                max_context_ - prompt_summary.prompt_tokens + static_cast<std::uint32_t>(1);
            const std::uint32_t output_limit =
                std::min(options.execution.requested_output_tokens, capacity_output);
            // answer_room: a budget that leaves a quarter of the output limit to the answer.
            ThinkingControlOptions& thinking = options.execution.thinking;
            const bool room = thinking.answer_room && !thinking.budget &&
                              prompt_summary.thinking_budget_control && prompt_summary.thinking() &&
                              output_limit / kAnswerRoomShare > 0;
            thinking.answer_room = room; // true only where the budget is the answer room
            if (room) { thinking.budget = output_limit - output_limit / kAnswerRoomShare; }
            // An output constraint's grammar opens at the first reasoning close, so the output
            // splits there too; without one a quoted close stays reasoning text.
            const auto make_output = [&] {
                return instance_.frontend.make_output_session(prompt, options.stop, options.output,
                                                              thinking,
                                                              !options.constraint.compiled);
            };
            auto output = make_output();
            try {
                output.validate_generation_capacity(output_limit);
            } catch (const std::invalid_argument& error) {
                if (!room) {
                    throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                                       error.what());
                }
                // A limit too small for the control suffix and an answer: no room is kept.
                thinking.budget.reset();
                thinking.answer_room = false;
                output = make_output();
            }
            request = std::make_shared<Request>(request_id, publication_order, std::move(prompt),
                                                std::move(output), prompt_summary, prepare_seconds,
                                                std::move(options), consumer_mode, observation,
                                                pending_deadline, submitted);
            if (const auto& constraint = request->options.constraint.compiled) {
                request->constraint.emplace(
                    constraint->compiled(), prompt_summary.starts_in_reasoning,
                    prompt_summary.reasoning_open_allowed && !request->options.output.raw,
                    !request->options.output.raw);
            }
        } catch (...) {
            release_reserved_capacity();
            throw;
        }

        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                --outstanding_;
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            pending_.push_back(request);
        }
        request_admission_check();
        queue_cv_.notify_one();
        return Submission(*this, std::move(request));
    }

    [[nodiscard]] MemorySummary memory_summary() const {
        std::scoped_lock lock(execution_mutex_);
        return summarize_memory(instance_);
    }

    [[nodiscard]] RuntimeStats runtime_stats() const {
        std::lock_guard lock(stats_mutex_);
        return published_stats_;
    }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_ && !failed_;
    }

    void reset_memory_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
        } catch (...) {}
    }

    // Engine::release_kept_session: between rounds, under the execution lock every resource
    // decision takes.
    KeptSessionRelease release_kept_session(std::string_view session) {
        using Key = typename ModelContract::CacheSessionKey;
        Key key;
        if (session.empty() || session.size() > key.bytes.size()) { return KeptSessionRelease::None; }
        key.size = static_cast<decltype(key.size)>(session.size());
        std::copy(session.begin(), session.end(), key.bytes.begin());
        std::scoped_lock lock(execution_mutex_);
        return resources_.release_kept_session(key);
    }

private:
    enum class HostWorkClass : std::uint8_t {
        Decode,
        Prefill,
        Control,
    };

    using EngineHostPhase = RequestEngineHostPhase;

    [[nodiscard]] static nvtx::Name phase_range_name(EngineHostPhase phase) noexcept {
        switch (phase) {
        case EngineHostPhase::Boundary:
            return nvtx::Name::EngineBoundary;
        case EngineHostPhase::CommitOutput:
            return nvtx::Name::EngineCommitOutput;
        case EngineHostPhase::Maintenance:
            return nvtx::Name::EngineMaintenance;
        }
        return nvtx::Name::EngineBoundary;
    }

    struct ActiveExposure {
        std::shared_ptr<Request> request;
        std::uint32_t lane = 0;
    };

    struct ActiveExposureSet {
        std::array<ActiveExposure, kMaximumConcurrency> entries{};
        std::size_t size = 0;
    };

    struct HostPhaseMeasurement {
        Clock::time_point started;
        std::uint64_t accounted_before = 0;
        ActiveExposureSet exposed;
    };

    [[nodiscard]] static std::uint64_t elapsed_ns(Clock::time_point started,
                                                  Clock::time_point finished) noexcept {
        const auto count =
            std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count();
        return count > 0 ? static_cast<std::uint64_t>(count) : 0;
    }

    [[nodiscard]] ActiveExposureSet active_exposure_set() const {
        ActiveExposureSet result;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            result.entries[result.size++] = ActiveExposure{.request = slots_[lane], .lane = lane};
        }
        return result;
    }

    [[nodiscard]] HostPhaseMeasurement begin_host_phase() const {
        return HostPhaseMeasurement{
            .started          = Clock::now(),
            .accounted_before = worker_accounted_elapsed_ns_,
            .exposed          = active_exposure_set(),
        };
    }

    void set_host_work_class(HostWorkClass work_class,
                             std::span<const std::uint32_t> decode_lanes = {}) noexcept {
        current_host_work_class_   = work_class;
        current_decode_lane_count_ = decode_lanes.size();
        for (std::size_t i = 0; i < decode_lanes.size(); ++i) {
            current_decode_lanes_[i] = decode_lanes[i];
        }
    }

    [[nodiscard]] bool current_decode_contains(std::uint32_t lane) const noexcept {
        return std::find(current_decode_lanes_.begin(),
                         current_decode_lanes_.begin() +
                             static_cast<std::ptrdiff_t>(current_decode_lane_count_),
                         lane) != current_decode_lanes_.begin() +
                                      static_cast<std::ptrdiff_t>(current_decode_lane_count_);
    }

    void add_class_host_time(std::uint64_t host_ns, std::uint64_t device_wait_ns) noexcept {
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        switch (current_host_work_class_) {
        case HostWorkClass::Decode:
            stats.decode_host_ns += host_ns;
            stats.decode_device_wait_ns += device_wait_ns;
            break;
        case HostWorkClass::Prefill:
            stats.prefill_host_ns += host_ns;
            stats.prefill_device_wait_ns += device_wait_ns;
            break;
        case HostWorkClass::Control:
            stats.control_host_ns += host_ns;
            stats.control_device_wait_ns += device_wait_ns;
            break;
        }
    }

    void expose_engine_phase(const ActiveExposureSet& exposed, EngineHostPhase phase,
                             std::uint64_t elapsed) noexcept {
        for (std::size_t i = 0; i < exposed.size; ++i) {
            const ActiveExposure& exposure = exposed.entries[i];
            RequestHostTiming& timing      = exposure.request->host_timing;
            timing.expose_engine(phase, elapsed,
                                 current_host_work_class_ == HostWorkClass::Decode &&
                                     current_decode_contains(exposure.lane));
        }
    }

    void finish_engine_phase(const HostPhaseMeasurement& measurement,
                             EngineHostPhase phase) noexcept {
        const std::uint64_t wall    = elapsed_ns(measurement.started, Clock::now());
        const std::uint64_t nested  = worker_accounted_elapsed_ns_ - measurement.accounted_before;
        const std::uint64_t own     = wall > nested ? wall - nested : 0;
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        switch (phase) {
        case EngineHostPhase::Boundary:
            stats.engine_boundary_ns += own;
            break;
        case EngineHostPhase::CommitOutput:
            stats.engine_commit_output_ns += own;
            break;
        case EngineHostPhase::Maintenance:
            stats.engine_maintenance_ns += own;
            break;
        }
        add_class_host_time(own, 0);
        expose_engine_phase(measurement.exposed, phase, own);
        worker_accounted_elapsed_ns_ += own;
    }

    void record_program_timing(runtime::ExecutionTiming timing,
                               const ActiveExposureSet& exposed) noexcept {
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        stats.program_submit_ns += timing.submit_host_ns;
        stats.program_post_ns += timing.post_host_ns;
        stats.device_wait_ns += timing.device_wait_ns;
        add_class_host_time(timing.host_ns(), timing.device_wait_ns);
        for (std::size_t i = 0; i < exposed.size; ++i) {
            const ActiveExposure& exposure = exposed.entries[i];
            RequestHostTiming& request     = exposure.request->host_timing;
            request.expose_program(timing, current_host_work_class_ == HostWorkClass::Decode &&
                                               current_decode_contains(exposure.lane));
        }
        worker_accounted_elapsed_ns_ += timing.elapsed_ns();
    }

    void finish_program_call(const HostPhaseMeasurement& measurement,
                             runtime::ExecutionTiming timing) noexcept {
        const std::uint64_t wall     = elapsed_ns(measurement.started, Clock::now());
        const std::uint64_t nested   = worker_accounted_elapsed_ns_ - measurement.accounted_before;
        const std::uint64_t observed = timing.elapsed_ns() + nested;
        if (wall > observed) { timing.submit_host_ns += wall - observed; }
        record_program_timing(timing, measurement.exposed);
    }

    void record_detail(std::uint64_t RuntimeHostWorkStats::*elapsed_member,
                       std::uint64_t RuntimeHostWorkStats::*invocation_member,
                       Clock::time_point started) noexcept {
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        stats.*elapsed_member += elapsed_ns(started, Clock::now());
        ++(stats.*invocation_member);
    }

    class DetailScope {
    public:
        DetailScope(EngineCore& owner, std::uint64_t RuntimeHostWorkStats::*elapsed_member,
                    std::uint64_t RuntimeHostWorkStats::*invocation_member,
                    nvtx::Name range_name) noexcept
            : owner_(owner), elapsed_member_(elapsed_member), invocation_member_(invocation_member),
              started_(Clock::now()) {
            range_.emplace(range_name, nvtx::Category::Control);
        }

        ~DetailScope() {
            range_.reset();
            owner_.record_detail(elapsed_member_, invocation_member_, started_);
        }

        DetailScope(const DetailScope&)            = delete;
        DetailScope& operator=(const DetailScope&) = delete;

    private:
        EngineCore& owner_;
        std::uint64_t RuntimeHostWorkStats::*elapsed_member_;
        std::uint64_t RuntimeHostWorkStats::*invocation_member_;
        Clock::time_point started_;
        std::optional<nvtx::ScopedRange> range_;
    };

    class EnginePhaseScope {
    public:
        EnginePhaseScope(EngineCore& owner, EngineHostPhase phase)
            : owner_(owner), phase_(phase), measurement_(owner.begin_host_phase()) {
            range_.emplace(phase_range_name(phase), nvtx::Category::Runtime);
        }

        ~EnginePhaseScope() { finish(); }

        EnginePhaseScope(const EnginePhaseScope&)            = delete;
        EnginePhaseScope& operator=(const EnginePhaseScope&) = delete;

        void pause_range() noexcept { range_.reset(); }

        void resume_range() noexcept {
            if (active_ && !range_) {
                range_.emplace(phase_range_name(phase_), nvtx::Category::Runtime);
            }
        }

        void finish() noexcept {
            if (!active_) { return; }
            range_.reset();
            owner_.finish_engine_phase(measurement_, phase_);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        EngineHostPhase phase_;
        HostPhaseMeasurement measurement_;
        std::optional<nvtx::ScopedRange> range_;
        bool active_ = true;
    };

    class ProgramCallScope {
    public:
        explicit ProgramCallScope(EngineCore& owner)
            : owner_(owner), measurement_(owner.begin_host_phase()) {}

        ~ProgramCallScope() noexcept { finish(failed_timing_); }

        ProgramCallScope(const ProgramCallScope&)            = delete;
        ProgramCallScope& operator=(const ProgramCallScope&) = delete;

        [[nodiscard]] runtime::ExecutionTiming& failed_timing() noexcept { return failed_timing_; }

        void finish(runtime::ExecutionTiming timing) noexcept {
            if (!active_) { return; }
            owner_.finish_program_call(measurement_, timing);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        HostPhaseMeasurement measurement_;
        runtime::ExecutionTiming failed_timing_;
        bool active_ = true;
    };

    void publish_runtime_stats() {
        HostPhaseMeasurement measurement = begin_host_phase();
        std::optional<nvtx::ScopedRange> phase_range;
        phase_range.emplace(nvtx::Name::EngineMaintenance, nvtx::Category::Runtime);
        const Clock::time_point detail_started = Clock::now();
        std::optional<nvtx::ScopedRange> detail_range;
        detail_range.emplace(nvtx::Name::StatsPublication, nvtx::Category::Control);
        RuntimeStats snapshot = cumulative_stats_;
        resources_.populate_runtime_stats(*instance_.program, snapshot);
        {
            std::lock_guard lock(queue_mutex_);
            snapshot.waiting_requests = static_cast<std::uint32_t>(pending_.size());
        }
        snapshot.prefilling_requests = 0;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (scheduler_.owns_prefill_lane(lane) && slots_[lane] != nullptr &&
                !slots_[lane]->capture_pending) {
                ++snapshot.prefilling_requests;
            }
        }
        snapshot.materializing_requests = materializing_.has_value() ? 1U : 0U;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            ++snapshot.running_requests;
            if (slots_[lane]->is_decode_ready()) { ++snapshot.decode_ready_requests; }
            if (slots_[lane]->capture_pending) { ++snapshot.capture_pending_requests; }
            if (slots_[lane]->terminal_reason) { ++snapshot.terminal_pending_requests; }
        }
        detail_range.reset();
        record_detail(&RuntimeHostWorkStats::stats_publication_ns,
                      &RuntimeHostWorkStats::stats_publication_invocations, detail_started);
        phase_range.reset();
        finish_engine_phase(measurement, EngineHostPhase::Maintenance);
        snapshot.host_work = cumulative_stats_.host_work;
        std::lock_guard lock(stats_mutex_);
        published_stats_ = snapshot;
    }

    void record_prefix_selection(const RequestPlanSummary& summary) noexcept {
        switch (summary.prefix_reuse_path) {
        case PrefixReusePath::Root:
            ++cumulative_stats_.root_selections;
            break;
        case PrefixReusePath::PrivateEndpoint:
            ++cumulative_stats_.private_endpoint_selections;
            break;
        case PrefixReusePath::PrivateTurnClosure:
            ++cumulative_stats_.private_turn_closure_selections;
            break;
        case PrefixReusePath::PrivateResponseReplay:
            ++cumulative_stats_.private_response_replay_selections;
            break;
        case PrefixReusePath::PrivateLongAnchor:
            ++cumulative_stats_.private_long_anchor_selections;
            break;
        case PrefixReusePath::SharedStablePrefix:
            ++cumulative_stats_.shared_stable_prefix_selections;
            break;
        case PrefixReusePath::PrivateTruncatedEndpoint:
            ++cumulative_stats_.private_truncated_endpoint_selections;
            break;
        }
        cumulative_stats_.reused_prompt_tokens += summary.reusable_prompt_tokens;
        cumulative_stats_.last_selected_frontier_tokens = summary.reusable_prompt_tokens;
    }

    // A streamed request's admission publishes its generation start (under its mutex), which
    // its wait consumes later.
    bool wait_for_admission(Request& request, const CancellationView& cancellation) {
        if (request.consumer_mode != OutputConsumerMode::Streaming) {
            throw std::invalid_argument("only a streamed request waits for its admission");
        }
        for (;;) {
            {
                std::unique_lock lock(request.mutex);
                request.cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request.response_done || request.stream_start.has_value();
                });
                if (request.stream_start.has_value()) { return true; }
                if (request.response_done) { return false; }
            }
            bool cancel = false;
            try {
                cancel = cancellation.requested();
            } catch (...) {
                request.cancelled.store(true, std::memory_order_release);
                request_admission_check();
                queue_cv_.notify_one();
                throw;
            }
            if (cancel) {
                request.cancelled.store(true, std::memory_order_release);
                request_admission_check();
                queue_cv_.notify_one();
                return false;
            }
            if (worker_exited_.load(std::memory_order_acquire)) { return false; }
        }
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        struct ConsumerGuard {
            EngineCore* owner;
            std::shared_ptr<Request> request;

            ~ConsumerGuard() { owner->release_consumer(request); }
        } guard{this, request};

        std::exception_ptr caller_error;
        std::optional<GenerationStart> start;
        std::optional<PromptProgress> progress;
        std::vector<typename Request::StreamEvent> events;
        for (;;) {
            start.reset();
            progress.reset();
            events.clear();
            bool done = false;
            {
                std::unique_lock lock(request->mutex);
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->response_done || request->stream_start.has_value() ||
                           request->stream_progress.has_value() || !request->events.empty();
                });
                start = std::move(request->stream_start);
                request->stream_start.reset();
                progress = std::move(request->stream_progress);
                request->stream_progress.reset();
                events.swap(request->events);
                done = request->response_done;
            }

            if (caller_error == nullptr && sink != nullptr) {
                try {
                    if (start) { sink->start(std::move(*start)); }
                    if (progress) { sink->progress(std::move(*progress)); }
                    for (auto& event : events) {
                        if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                            sink->timing(std::move(*timing));
                        } else if (auto* logprobs =
                                       std::get_if<std::vector<GeneratedLogprob>>(&event)) {
                            sink->logprobs(std::move(*logprobs));
                        } else if (auto* call = std::get_if<ToolCallDelta>(&event)) {
                            sink->tool_call(std::move(*call));
                        } else {
                            sink->publish(std::move(std::get<OutputDelta>(event)));
                        }
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    request_admission_check();
                    queue_cv_.notify_one();
                }
            }

            if (caller_error == nullptr) {
                try {
                    if (cancellation.requested()) {
                        request->cancelled.store(true, std::memory_order_release);
                        request_admission_check();
                        queue_cv_.notify_one();
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    request_admission_check();
                    queue_cv_.notify_one();
                }
            }
            if (!done) {
                // A backstop: a request the exited worker never answered (an invariant broken on
                // its failure path) fails here instead of waiting forever.
                if (worker_exited_.load(std::memory_order_acquire)) {
                    std::lock_guard lock(request->mutex);
                    if (!request->response_done) {
                        throw RequestError(RequestErrorKind::Unavailable,
                                           "the inference engine stopped without answering the "
                                           "request");
                    }
                }
                continue;
            }

            if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
            std::lock_guard lock(request->mutex);
            if (request->error != nullptr) { std::rethrow_exception(request->error); }
            return std::move(request->result);
        }
    }

    enum class AdmissionProgress : std::uint8_t {
        None,
        ControlProgress,
    };

    // Coalesces admission-visible queue/resource changes. Ordinary prefill/decode progress does not
    // re-arm a temporarily blocked inspection.
    void request_admission_check() noexcept {
        admission_check_pending_.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool consume_admission_check() noexcept {
        return admission_check_pending_.exchange(false, std::memory_order_acq_rel);
    }

    struct MaterializingRequest {
        std::shared_ptr<Request> request;
        LaneId destination;
        GenerationBudget budget;
        RequestPlanSummary summary;
        BackfillClass backfill_class   = BackfillClass::None;
        std::uint64_t protection_epoch = 0;
        Clock::time_point started;
    };

    [[nodiscard]] std::optional<GenerationTimingObservation>
    record_committed_output(const std::shared_ptr<Request>& request,
                            std::uint32_t accepted_tokens) {
        if (accepted_tokens == 0) { return std::nullopt; }
        const bool observe_wall =
            request->observation.phase_timings || request->observation.live_timings;
        const bool need_now         = !request->first_token || observe_wall;
        const Clock::time_point now = need_now ? Clock::now() : Clock::time_point{};
        if (!request->first_token) { request->first_token = now; }
        if (!observe_wall) { return std::nullopt; }
        if (!request->admitted_at || !request->first_token) {
            throw std::logic_error("committed output has no observed admission boundary");
        }
        request->last_token = now;
        if (!request->observation.live_timings) { return std::nullopt; }
        if (request->generated.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("generated token count exceeds observation domain");
        }
        return GenerationTimingObservation{
            .generated_tokens      = static_cast<std::uint32_t>(request->generated.size()),
            .injected_tokens       = request->injected,
            .prompt_elapsed_ns     = elapsed_ns(*request->admitted_at, *request->first_token),
            .generation_elapsed_ns = elapsed_ns(*request->first_token, *request->last_token),
        };
    }

    // `sampled`: the round's records of the tokens, or null for tokens the engine injected, which
    // were not sampled: logprob 0, no alternatives.
    static void append_logprobs(Request& request, std::span<const TokenId> tokens,
                                const ops::TokenLogprobs* sampled) {
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            GeneratedLogprob entry{.token = tokens[i]};
            if (sampled != nullptr && sampled[i].count >= 0) {
                const ops::TokenLogprobs& record = sampled[i];
                entry.logprob                    = record.sampled;
                entry.top.reserve(static_cast<std::size_t>(record.count));
                for (std::int32_t k = 0; k < record.count; ++k) {
                    entry.top.push_back(
                        TokenLogprob{.token = record.ids[k], .logprob = record.values[k]});
                }
            }
            request.logprobs.push_back(std::move(entry));
        }
    }

    void append_output(const std::shared_ptr<Request>& request, PublishedOutput output,
                       std::optional<GenerationTimingObservation> timing = std::nullopt) {
        const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
        // A stream gets the tokens' log probabilities before the text they produce.
        std::vector<GeneratedLogprob> fresh;
        if (streaming && request->logprobs.size() > request->published_logprobs) {
            fresh.assign(request->logprobs.begin() +
                             static_cast<std::ptrdiff_t>(request->published_logprobs),
                         request->logprobs.end());
            request->published_logprobs = request->logprobs.size();
        }
        if (output.empty() && !timing && fresh.empty()) { return; }
        {
            std::lock_guard lock(request->mutex);
            if (streaming && timing) { request->events.emplace_back(std::move(*timing)); }
            if (!fresh.empty()) { request->events.emplace_back(std::move(fresh)); }
            for (OutputDelta& delta : output) {
                std::string& full = delta.channel == OutputChannel::Reasoning ? request->reasoning
                                                                              : request->content;
                full += delta.text;
                if (streaming) { request->events.emplace_back(std::move(delta)); }
            }
            if (streaming && output.tool_call) {
                request->events.emplace_back(std::move(*output.tool_call));
            }
        }
        if (streaming) { request->cv.notify_one(); }
    }

    void publish_prompt_progress(const std::shared_ptr<Request>& request) {
        if (!request->observation.prompt_progress) { return; }
        if (!request->admitted_begin || !request->admitted_at) {
            throw std::logic_error("prompt progress has no admitted request boundary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens ||
            request->computed_prompt_tokens > begin.prompt_tokens - begin.reused_prompt_tokens) {
            throw std::logic_error("prompt progress exceeds the admitted prompt frontier");
        }
        const PromptProgress progress{
            .total_prompt_tokens     = begin.prompt_tokens,
            .reused_prompt_tokens    = begin.reused_prompt_tokens,
            .processed_prompt_tokens = begin.reused_prompt_tokens + request->computed_prompt_tokens,
            .elapsed_ns              = elapsed_ns(*request->admitted_at, Clock::now()),
        };
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->stream_progress = progress;
        }
        request->cv.notify_one();
    }

    void publish_generation_start(const std::shared_ptr<Request>& request, BeginSummary begin) {
        if (request->admitted_begin) {
            throw std::logic_error("request admission published generation start twice");
        }
        request->admitted_begin = begin;
        if (request->observation.phase_timings || request->observation.live_timings ||
            request->observation.prompt_progress) {
            request->admitted_at = Clock::now();
        }
        if (request->consumer_mode != OutputConsumerMode::Streaming) { return; }
        {
            std::lock_guard lock(request->mutex);
            if (request->stream_start || request->response_done) {
                throw std::logic_error("streaming request has an invalid generation-start state");
            }
            request->stream_start = GenerationStart{
                .prompt               = request->prompt_summary,
                .reused_prompt_tokens = begin.reused_prompt_tokens,
            };
        }
        request->cv.notify_one();
    }

    void release_reserved_capacity() noexcept {
        std::lock_guard lock(queue_mutex_);
        if (outstanding_ != 0) { --outstanding_; }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->response_done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        request_admission_check();
        queue_cv_.notify_one();
        release_consumer(request);
    }

    bool mark_completed(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        return release;
    }

    void release_planning_state(const std::shared_ptr<Request>& request) noexcept {
        request->base_plan.reset();
    }

    void complete_error(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        release_planning_state(request);
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->error         = std::move(error);
            request->response_done = true;
        }
        if (mark_completed(request)) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    void complete_success(const std::shared_ptr<Request>& request, FinishReason reason) {
        HostPhaseMeasurement completion = begin_host_phase();
        double prompt_wall_seconds      = 0.0;
        double generation_wall_seconds  = 0.0;
        if (request->observation.phase_timings && request->first_token) {
            if (!request->admitted_at || !request->last_token) {
                throw std::logic_error("observed request completed without stable timing bounds");
            }
            prompt_wall_seconds =
                std::chrono::duration<double>(*request->first_token - *request->admitted_at)
                    .count();
            generation_wall_seconds =
                std::chrono::duration<double>(*request->last_token - *request->first_token).count();
        }
        release_planning_state(request);
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        if (!request->queue_wait_recorded) {
            request->host_timing.queue_wait_ns = elapsed_ns(request->submitted, Clock::now());
            request->queue_wait_recorded       = true;
        }
        GenerationResult result;
        result.prompt                  = request->prompt_summary;
        result.generated_token_ids     = std::move(request->generated);
        result.logprobs                = std::move(request->logprobs);
        result.content                 = std::move(request->content);
        result.reasoning               = std::move(request->reasoning);
        result.tool_calls              = request->output.take_tool_calls();
        result.tool_call_parse         = request->output.tool_call_parse_diagnostics();
        // An empty thought (Gemma 4 opens and closes one after a tool result with thinking off)
        // is two marker tokens, not reasoning a client is billed for.
        result.reasoning_tokens = result.reasoning.find_first_not_of(" \t\r\n") == std::string::npos
                                      ? 0
                                      : request->output.reasoning_tokens();
        result.reasoning_span_tokens   = request->output.reasoning_span_tokens();
        result.finish_reason           = reason;
        result.preemptions             = request->preemptions;
        result.matched_stop_string     = request->output.matched_stop_string();
        result.timings.prepare_seconds = request->prepare_seconds;
        if (request->begin) {
            result.reused_prompt_tokens = request->begin->reused_prompt_tokens;
            result.prefix_reuse_path    = request->begin->prefix_reuse_path;
        }
        result.timings                 = request->generation_timings;
        result.timings.prepare_seconds = request->prepare_seconds;
        result.speculative             = std::move(request->speculative_stats);
        result.thinking                = request->output.thinking_stats();
        result.materialization         = request->materialization_diagnostics;
        if (request->constraint) {
            result.constraint                 = request->constraint->stats();
            result.constraint.dictated_tokens = request->dictated;
        }
        if (request->first_token) {
            result.timings.first_token_seconds =
                request->prepare_seconds +
                std::chrono::duration<double>(*request->first_token - request->submitted).count();
        }
        result.timings.prompt_wall_seconds     = prompt_wall_seconds;
        result.timings.generation_wall_seconds = generation_wall_seconds;
        result.timings.total_seconds =
            request->prepare_seconds +
            std::chrono::duration<double>(Clock::now() - request->submitted).count();
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        finish_engine_phase(completion, EngineHostPhase::CommitOutput);
        result.engine_timing = request->host_timing.public_snapshot();
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->result        = std::move(result);
            request->response_done = true;
        }
        if (mark_completed(request)) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    // One step of reading a request's output: its text, channels and stop strings, the calls of its
    // tool syntax. It works on whatever bytes the model wrote, so what it throws is the failure of
    // this request alone, which ends with it once its lane can be released; the others go on. False
    // when it threw, now or before. Running out of host memory is nobody's own and is passed on.
    template <typename Step>
    [[nodiscard]] bool read_output(Request& request, Step&& step) {
        if (request.output_error) { return false; }
        try {
            step();
            return true;
        } catch (const std::bad_alloc&) { throw; } catch (const std::exception& failure) {
            // Not the exception's own type: an invalid_argument would blame the client's request.
            request.output_error = std::make_exception_ptr(std::runtime_error(
                std::string("the model's output could not be read: ") + failure.what()));
            std::fprintf(
                stderr,
                "ninferno: a request's output could not be read (%s) after %zu tokens; the "
                "request fails, the others go on\n",
                failure.what(), request.generated.size());
            return false;
        }
    }

    // Ends the output of a cancelled request; false when reading it threw.
    [[nodiscard]] bool finish_cancelled_output(const std::shared_ptr<Request>& request) {
        PublishedOutput output;
        if (!read_output(*request, [&] {
                (void)request->output.preview_terminal(FinishReason::Cancelled);
                output = request->output.commit_preview();
            })) {
            return false;
        }
        append_output(request, std::move(output));
        return true;
    }

    void complete_cancelled(const std::shared_ptr<Request>& request) {
        if (finish_cancelled_output(request)) {
            complete_success(request, FinishReason::Cancelled);
        } else {
            complete_error(request, request->output_error);
        }
    }

    void complete_detached_cancelled(const std::shared_ptr<Request>& request) {
        try {
            complete_cancelled(request);
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            complete_error(request, error);
            throw;
        }
    }

    void remove_completed_slot(std::uint32_t lane) {
        if (scheduler_.owns_prefill_lane(lane)) { scheduler_.clear_prefill_lane(lane); }
        slots_[lane].reset();
        ++slot_releases_;
        request_admission_check();
    }

    // Rows a commit released, completed once its rows are applied (and on the way out of a
    // failed one): its own lane, and the reason a cancelled row ended with.
    struct ReleasedRows {
        std::array<std::shared_ptr<Request>, kMaximumConcurrency> requests{};
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<FinishReason, kMaximumConcurrency> reasons{};
        std::array<std::uint8_t, kMaximumConcurrency> faults{}; // a faulted row's kRowFault*
        std::size_t count = 0;

        void add(const std::shared_ptr<Request>& request, std::uint32_t lane,
                 FinishReason reason = FinishReason::None, std::uint8_t fault = 0) noexcept {
            requests[count] = request;
            lanes[count]    = lane;
            reasons[count]  = reason;
            faults[count]   = fault;
            ++count;
        }
    };

    // Completes the released rows of a commit: the terminal ones with their reason, the faulted
    // ones (a NaN or an infinity, or a token outside the vocabulary) with a numerical failure, or
    // with what reading their output threw.
    void complete_released(const ReleasedRows& terminal, const ReleasedRows& faulted) {
        for (std::size_t index = 0; index < terminal.count; ++index) {
            complete_success(terminal.requests[index], terminal.reasons[index]);
            remove_completed_slot(terminal.lanes[index]);
        }
        for (std::size_t index = 0; index < faulted.count; ++index) {
            if (faulted.requests[index]->output_error) {
                complete_error(faulted.requests[index], faulted.requests[index]->output_error);
                remove_completed_slot(faulted.lanes[index]);
                continue;
            }
            const std::size_t generated = faulted.requests[index]->generated.size();
            const std::string where =
                generated == 0 ? std::string("at the end of the prompt")
                               : "after " + std::to_string(generated) + " generated tokens";
            complete_error(faulted.requests[index],
                           std::make_exception_ptr(RequestError(
                               RequestErrorKind::NumericalFailure,
                               faulted.faults[index] == kRowFaultTokenDomain
                                   ? "the model selected a token outside its vocabulary " + where
                                   : "the model computed a NaN or an infinity in its final "
                                     "hidden state " + where)));
            remove_completed_slot(faulted.lanes[index]);
        }
    }

    [[nodiscard]] std::array<bool, kMaximumConcurrency> snapshot_cancellations() const noexcept {
        std::array<bool, kMaximumConcurrency> cancelled{};
        // An already-issued active unit may finish while another row owns the global resource
        // transaction.  Its cancellation cannot release topology until that transaction reaches
        // a stable terminal state.
        if (instance_.program->has_context_transaction()) { return cancelled; }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                cancelled[lane] = slots_[lane]->cancelled.load(std::memory_order_acquire);
            }
        }
        return cancelled;
    }

    bool settle_terminal_requests(HostPhaseMeasurement& boundary) {
        const bool manager_transaction = resources_.context_transaction_kind().has_value();
        const bool program_transaction = instance_.program->has_context_transaction();
        if (manager_transaction != program_transaction) {
            throw std::logic_error("Engine and Program disagree before terminal settlement");
        }
        if (program_transaction) { return false; }

        bool changed = false;
        for (;;) {
            std::optional<std::uint32_t> selected;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request == nullptr || !request->terminal_reason) { continue; }
                if (!selected ||
                    request->publication_order < slots_[*selected]->publication_order) {
                    selected = lane;
                }
            }
            if (!selected) { break; }

            const std::uint32_t lane = *selected;
            const auto request       = slots_[lane];
            // An answer with a dictated end: the sequence still stands where its last round left
            // it.
            const bool dictated = request->dictated != 0;
            if (!request->is_model_finished() || request->capture_pending || !request->sequence ||
                !request->lane || request->lane->value != lane ||
                (!dictated &&
                 resources_.lane_state(LaneId{lane}) != LogicalLaneState::TerminalPending)) {
                throw std::logic_error("terminal-pending request has invalid ownership");
            }
            const FinishReason reason = *request->terminal_reason;
            auto finished =
                resources_.finish(*instance_.program, *request->lane, *request->sequence,
                                  /*cancelled=*/dictated);
            request->generation_timings = finished.timings;
            request->speculative_stats  = std::move(finished.speculative);
            request->terminal_reason.reset();

            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            if (request->output_error) {
                complete_error(request, request->output_error);
            } else {
                complete_success(request, reason);
            }
            remove_completed_slot(lane);
            boundary = begin_host_phase();
            changed  = true;
        }
        if (changed) { publish_runtime_stats(); }
        return changed;
    }

    void cancel_active_requests(const std::array<bool, kMaximumConcurrency>& cancelled_at_boundary,
                                HostPhaseMeasurement& boundary) {
        if (instance_.program->has_context_transaction()) { return; }
        bool changed = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || (!cancelled_at_boundary[lane] && !request->output_error)) {
                continue;
            }
            if (request->capture_pending) { continue; }
            if (!request->sequence || !request->lane || request->lane->value != lane) {
                throw std::logic_error("active cancellation has no sequence binding");
            }
            // Catalogued at its committed frontier where the Program can, so the conversation the
            // request consumed stays reusable; discarded otherwise.
            auto settled = resources_.finish(*instance_.program, *request->lane, *request->sequence,
                                             /*cancelled=*/true);
            request->generation_timings = settled.timings;
            request->speculative_stats  = std::move(settled.speculative);
            if (scheduler_.owns_prefill_lane(lane)) { scheduler_.clear_prefill_lane(lane); }
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            complete_cancelled(request);
            remove_completed_slot(lane);
            boundary = begin_host_phase();
            changed  = true;
        }
        if (changed) { publish_runtime_stats(); }
    }

    [[nodiscard]] bool expire_pending_requests() {
        std::vector<std::shared_ptr<Request>> cancelled;
        std::vector<std::shared_ptr<Request>> expired;
        bool have_pending = false;
        {
            std::lock_guard lock(queue_mutex_);
            const auto now = Clock::now();
            for (auto it = pending_.begin(); it != pending_.end();) {
                if ((*it)->cancelled.load(std::memory_order_acquire)) {
                    cancelled.push_back(*it);
                    it = pending_.erase(it);
                } else if (now >= (*it)->deadline) {
                    expired.push_back(*it);
                    it = pending_.erase(it);
                } else {
                    ++it;
                }
            }
            have_pending = !pending_.empty();
        }
        for (const auto& request : cancelled) { scheduler_.on_waiting_removed(request->id); }
        for (const auto& request : expired) { scheduler_.on_waiting_removed(request->id); }
        try {
            for (const auto& request : cancelled) { complete_detached_cancelled(request); }
            for (const auto& request : expired) {
                complete_error(request,
                               std::make_exception_ptr(RequestError(
                                   RequestErrorKind::QueueTimeout,
                                   "inference request expired while waiting for admission")));
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            for (const auto& request : cancelled) { complete_error(request, error); }
            for (const auto& request : expired) { complete_error(request, error); }
            throw;
        }
        if (!cancelled.empty() || !expired.empty()) {
            request_admission_check();
            publish_runtime_stats();
        }
        return have_pending;
    }

    void commit_pending(PendingBatch&& pending, std::span<const std::uint32_t> lane_indices,
                        bool decode_round,
                        const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        const std::size_t row_count = lane_indices.size();
        if (row_count == 0 || row_count != pending.row_count() || pending.row_stride() == 0 ||
            (!pending.row_counts().empty() && pending.row_counts().size() != row_count) ||
            (!pending.row_faults().empty() && pending.row_faults().size() != row_count) ||
            pending.tokens().size() < static_cast<std::size_t>(pending.row_stride()) * row_count) {
            const auto discarded = instance_.program->abort_pending(std::move(pending));
            std::array<LaneId, kMaximumConcurrency> invalid_lanes{};
            for (std::size_t row = 0; row < row_count; ++row) {
                invalid_lanes[row] = LaneId{lane_indices[row]};
            }
            resources_.apply_discard(std::span<const LaneId>(invalid_lanes.data(), row_count),
                                     discarded);
            throw std::logic_error("pending batch returned an invalid ragged layout");
        }

        std::array<LaneId, kMaximumConcurrency> lanes{};
        std::array<CommitDecision, kMaximumConcurrency> decisions{};
        std::array<FinishReason, kMaximumConcurrency> finish_reasons{};
        std::array<ContinuationAction, kMaximumConcurrency> continuations{};
        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        // A released row commits nothing and leaves the Program: a cancelled one finishes as
        // Cancelled, a faulted one (its round computed a NaN or an infinity) fails.
        enum class RowRelease : std::uint8_t { None, Cancelled, Faulted };
        std::array<RowRelease, kMaximumConcurrency> releases{};
        // A faulted row's kRowFault*, read before the commit consumes the pending batch.
        std::array<std::uint8_t, kMaximumConcurrency> row_fault{};
        const auto released = [&](std::size_t row) noexcept {
            return releases[row] != RowRelease::None;
        };
        const auto next_state = [&](std::size_t row) noexcept {
            return continuations[row] == ContinuationAction::ApplyTargetControl
                       ? EngineRequestState::ControlReady
                       : EngineRequestState::DecodeReady;
        };
        bool generated_staged = false;
        ReleasedRows terminal_rows;
        ReleasedRows faulted_rows;
        for (std::size_t row = 0; row < row_count; ++row) {
            lanes[row] = LaneId{lane_indices[row]};
        }
        const auto rollback_generated = [&]() noexcept {
            if (!generated_staged) { return; }
            for (std::size_t row = 0; row < row_count; ++row) {
                const auto& request = slots_[lane_indices[row]];
                if (request != nullptr && request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                }
                if (request != nullptr && request->logprobs.size() > generated_sizes[row]) {
                    request->logprobs.resize(generated_sizes[row]);
                }
            }
            generated_staged = false;
        };
        constexpr CommitDecision kReleasedRow{
            .accepted_tokens = 0, .terminal = true, .cancelled = true};
        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane = lane_indices[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->sequence || !request->lane ||
                    request->lane->value != lane || !request->budget) {
                    throw std::logic_error("pending row has no active Engine request");
                }
                if (decode_round) { ++request->host_timing.decode_rounds; }
                if (cancelled_at_unit_start[lane]) {
                    releases[row] = RowRelease::Cancelled;
                } else if (!pending.row_faults().empty() && pending.row_faults()[row] != 0U) {
                    releases[row]  = RowRelease::Faulted;
                    row_fault[row] = pending.row_faults()[row];
                } else if (request->output_error) {
                    releases[row] = RowRelease::Faulted;
                }
                const std::int32_t raw_count =
                    pending.row_counts().empty() ? 1 : pending.row_counts()[row];
                if (raw_count <= 0 || raw_count > static_cast<std::int32_t>(pending.row_stride())) {
                    throw std::logic_error("pending row has an invalid licensed extent");
                }
                const std::uint32_t count = static_cast<std::uint32_t>(raw_count);
                const auto row_tokens     = pending.tokens().subspan(row * pending.row_stride(),
                                                                     static_cast<std::size_t>(count));
                generated_sizes[row]      = request->generated.size();
                if (released(row)) {
                    decisions[row] = kReleasedRow;
                    continue;
                }
                OutputDecision decision;
                if (!read_output(*request, [&] {
                        decision =
                            request->output.preview_model(row_tokens, request->budget->remaining(),
                                                          request->budget->limit_reason());
                    })) {
                    releases[row]  = RowRelease::Faulted;
                    decisions[row] = kReleasedRow;
                    continue;
                }
                if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                    (!decision.finished() && decision.accepted_tokens != count) ||
                    (decision.finished() && decision.continuation != ContinuationAction::Decode) ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                    throw std::logic_error("output policy returned an invalid licensed prefix");
                }
                decisions[row] = CommitDecision{
                    .accepted_tokens              = decision.accepted_tokens,
                    .terminal                     = decision.finished(),
                    .cancelled                    = false,
                    .prefix_execution_split_after = decision.prefix_execution_split_after,
                };
                finish_reasons[row] = decision.finish_reason;
                continuations[row]  = decision.continuation;
            }
            // A cancellation waits for the end of an open transaction (snapshot_cancellations). A
            // fault cannot: the round is computed and its row commits nothing.
            if (std::any_of(releases.begin(), releases.end(),
                            [](RowRelease release) { return release != RowRelease::None; })) {
                finish_context_transaction();
            }
            generated_staged = true;
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t accepted = decisions[row].accepted_tokens;
                if (accepted == 0) { continue; }
                const auto& request = slots_[lane_indices[row]];
                if (request->generated.size() > request->generated.capacity() ||
                    accepted > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error("admission did not reserve generated-token capacity");
                }
                const auto first = pending.tokens().begin() +
                                   static_cast<std::ptrdiff_t>(row * pending.row_stride());
                request->generated.insert(request->generated.end(), first,
                                          first + static_cast<std::ptrdiff_t>(accepted));
                if (request->options.execution.sampling.logprobs >= 0) {
                    append_logprobs(
                        *request,
                        std::span<const TokenId>(&*first, static_cast<std::size_t>(accepted)),
                        pending.logprobs().empty()
                            ? nullptr
                            : &pending.logprobs()[row * pending.row_stride()]);
                }
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            rollback_generated();
            const auto discarded = instance_.program->abort_pending(std::move(pending));
            if (discarded.status == ConsumeStatus::Consumed) {
                resources_.apply_discard(std::span<const LaneId>(lanes.data(), row_count),
                                         discarded);
            } else if (!instance_.program->has_context_transaction()) {
                throw std::logic_error("Program could not abort a failed pending batch");
            }
            std::rethrow_exception(error);
        }

        std::optional<typename ModelContract::CommitResult> committed_storage;
        try {
            phase.pause_range();
            ProgramCallScope program_call(*this);
            auto committed = instance_.program->commit(
                std::move(pending), std::span<const CommitDecision>(decisions.data(), row_count),
                CommitObservation::ReleasedRowsOnly, &program_call.failed_timing());
            program_call.finish(committed.timing);
            committed_storage.emplace(std::move(committed));
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            if (!instance_.program->has_context_transaction()) {
                resources_.release_failed_commit(std::span<const LaneId>(lanes.data(), row_count));
            }
            throw;
        }
        generated_staged = false;
        auto& committed  = *committed_storage;
        if (committed.row_count != row_count) {
            throw std::logic_error("Runtime commit result is not row aligned");
        }
        for (std::size_t row = 0; row < row_count; ++row) {
            const CommitDisposition expected = released(row) ? CommitDisposition::CancelledReleased
                                               : decisions[row].terminal
                                                   ? CommitDisposition::Finishable
                                                   : CommitDisposition::Active;
            if (committed.rows[row].disposition != expected) {
                throw std::logic_error("Runtime commit row disposition is invalid");
            }
            if (committed.captures[row].has_value() &&
                (decode_round || expected != CommitDisposition::Active)) {
                throw std::logic_error("Runtime exposed a capture outside a committed Begin row");
            }
        }
        resources_.apply_commit(std::span<const LaneId>(lanes.data(), row_count), committed);
        // The constraints advance only along the committed prefix: rejected drafts and tokens after
        // an accepted stop never reach them. Here, while the device still works on the commit. One
        // may leave nothing but an end (RequestConstraint::dictated_end), which no round computes.
        std::array<std::vector<TokenId>, kMaximumConcurrency> dictated{};
        for (std::size_t row = 0; row < row_count; ++row) {
            const auto& request          = slots_[lane_indices[row]];
            const std::uint32_t accepted = decisions[row].accepted_tokens;
            if (released(row) || accepted == 0 || !request->constraint) { continue; }
            request->constraint->commit(
                std::span<const TokenId>(request->generated).last(accepted));
            const std::uint32_t remaining = request->budget->remaining();
            if (!decisions[row].terminal && continuations[row] == ContinuationAction::Decode &&
                request->options.execution.sampling.logprobs < 0 && remaining > accepted) {
                dictated[row] = request->constraint->dictated_end(remaining - accepted);
            }
        }
        bool terminal_in_batch = false;
        for (std::size_t row = 0; row < row_count; ++row) {
            terminal_in_batch =
                terminal_in_batch || decisions[row].terminal || !dictated[row].empty();
        }

        for (std::size_t row = 0; row < row_count; ++row) {
            const auto& request = slots_[lane_indices[row]];
            if (released(row)) {
                request->generation_timings = committed.rows[row].timings;
                request->speculative_stats  = std::move(committed.rows[row].speculative);
            }
        }

        if (decode_round) {
            ++cumulative_stats_.decode_rounds;
            cumulative_stats_.decode_row_rounds += row_count;
            for (std::size_t row = 0; row < row_count; ++row) {
                if (!released(row)) {
                    cumulative_stats_.committed_decode_tokens += decisions[row].accepted_tokens;
                }
            }
        }

        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane     = lane_indices[row];
                const auto& request          = slots_[lane];
                if (releases[row] == RowRelease::Faulted) {
                    faulted_rows.add(request, lane, FinishReason::None, row_fault[row]);
                    continue;
                }
                if (releases[row] == RowRelease::Cancelled) {
                    if (finish_cancelled_output(request)) {
                        terminal_rows.add(request, lane, FinishReason::Cancelled);
                    } else {
                        faulted_rows.add(request, lane);
                    }
                    continue;
                }
                const std::uint32_t accepted = decisions[row].accepted_tokens;
                request->budget->commit(accepted);
                if (decode_round) { Scheduling::consume_service_work(*request, accepted); }
                PublishedOutput published;
                if (!read_output(*request, [&] { published = request->output.commit_preview(); })) {
                    // The row is committed: it ends at the next boundary, as a cancelled one does.
                    continuations[row] = ContinuationAction::Decode;
                    dictated[row].clear();
                }
                auto timing = record_committed_output(request, accepted);
                append_output(request, std::move(published), std::move(timing));
                if (!dictated[row].empty()) {
                    if (committed.captures[row]) {
                        instance_.program->skip_capture(std::move(*committed.captures[row]));
                        committed.captures[row].reset();
                    }
                    end_as_dictated(request, std::move(dictated[row]));
                } else if (decisions[row].terminal) {
                    request->model_state     = EngineRequestState::ModelFinished;
                    request->terminal_reason = finish_reasons[row];
                } else if (committed.captures[row]) {
                    if (!request->is_prefilling()) {
                        throw std::logic_error("prompt-frontier capture lost its prefill owner");
                    }
                    const EngineRequestState post_capture_state = next_state(row);
                    if (terminal_in_batch) {
                        instance_.program->skip_capture(std::move(*committed.captures[row]));
                        request->model_state = post_capture_state;
                    } else {
                        reserve_active_capture(request, std::move(*committed.captures[row]),
                                               post_capture_state);
                    }
                    committed.captures[row].reset();
                    if (!request->capture_pending) { request->model_state = post_capture_state; }
                } else {
                    request->model_state = next_state(row);
                }
            }
        } catch (...) {
            phase.finish();
            complete_released(terminal_rows, faulted_rows);
            throw;
        }
        phase.finish();
        complete_released(terminal_rows, faulted_rows);
    }

    // Publishes the end of an answer that its constraint dictates behind the committed tokens. The
    // sequence is finished where it stands (settle_terminal_requests).
    void end_as_dictated(const std::shared_ptr<Request>& request, std::vector<TokenId> tokens) {
        PublishedOutput published;
        OutputDecision decision;
        if (!read_output(*request, [&] {
                decision  = request->output.preview_model(tokens, request->budget->remaining(),
                                                          request->budget->limit_reason());
                published = request->output.commit_preview();
            })) {
            request->model_state = EngineRequestState::DecodeReady; // it ends at the next boundary
            return;
        }
        if (!decision.finished() || decision.accepted_tokens == 0 ||
            decision.accepted_tokens > tokens.size()) {
            throw std::logic_error("output policy went on past a dictated end");
        }
        tokens.resize(decision.accepted_tokens); // a stop string may end it earlier
        if (tokens.size() > request->generated.capacity() - request->generated.size()) {
            throw std::logic_error("admission did not reserve generated-token capacity");
        }
        request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
        request->budget->commit(decision.accepted_tokens);
        request->constraint->commit(tokens);
        request->dictated = decision.accepted_tokens;
        request->injected += decision.accepted_tokens;
        auto timing = record_committed_output(request, decision.accepted_tokens);
        append_output(request, std::move(published), std::move(timing));
        request->model_state     = EngineRequestState::ModelFinished;
        request->terminal_reason = decision.finish_reason;
    }

    [[nodiscard]] std::shared_ptr<Request> active_capture_owner() const {
        std::shared_ptr<Request> request;
        for (std::uint32_t candidate = 0; candidate < max_concurrency_; ++candidate) {
            if (slots_[candidate] == nullptr || !slots_[candidate]->capture_pending) { continue; }
            if (request != nullptr) {
                throw std::logic_error("multiple requests own one active-capture transaction");
            }
            request = slots_[candidate];
            if (!request->lane || request->lane->value != candidate || !request->sequence) {
                throw std::logic_error("capture-pending request has no active sequence binding");
            }
        }
        return request;
    }

    void reserve_active_capture(const std::shared_ptr<Request>& request, CaptureOffer&& offer,
                                EngineRequestState post_capture_state) {
        if (!request->lane || !request->sequence || request->capture_pending ||
            post_capture_state == EngineRequestState::Materializing ||
            post_capture_state == EngineRequestState::Waiting ||
            post_capture_state == EngineRequestState::ModelFinished) {
            throw std::logic_error("committed capture offer has invalid Engine ownership");
        }
        std::uint64_t waiting = 0;
        std::vector<std::shared_ptr<Request>> next; // the requests the lanes take next
        {
            std::lock_guard lock(queue_mutex_);
            waiting = pending_.size();
            next.assign(pending_.begin(),
                        pending_.begin() + static_cast<std::ptrdiff_t>(
                                               std::min<std::size_t>(waiting, max_concurrency_)));
        }
        std::vector<const BasePlan*> next_plans;
        for (const std::shared_ptr<Request>& candidate : next) {
            if (!candidate->options.execution.allow_prefix_reuse) { continue; }
            // A prompt that cannot be planned is refused where it is admitted.
            try {
                ensure_base_plan(candidate);
                next_plans.push_back(&*candidate->base_plan);
            } catch (const std::exception&) {}
        }
        std::uint64_t blocked = waiting;
        for (const auto& active : slots_) {
            if (active != nullptr && active != request && !active->terminal_reason) { ++blocked; }
        }
        const auto saturate = [](std::uint64_t value) {
            return value > std::numeric_limits<std::uint32_t>::max()
                       ? std::numeric_limits<std::uint32_t>::max()
                       : static_cast<std::uint32_t>(value);
        };
        // Requests not yet admitted: they take the next Device StateImages (the rule is in the
        // Program's storage/state_store.h).
        // The decision's host time is telemetry for the declared work units of a search
        // (materialization_budget.h); it decides nothing.
        const auto decision_started = std::chrono::steady_clock::now();
        const auto reserved         = resources_.reserve_active_capture(
            *instance_.program, *request->lane, std::move(offer), saturate(blocked),
            saturate(waiting), CancellationFlagView{&request->cancelled}, next_plans);
        if (const std::uint32_t targets = resources_.last_capture_targets(); targets != 0) {
            const auto elapsed =
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - decision_started)
                                               .count());
            ++cumulative_stats_.capture_searches;
            cumulative_stats_.capture_targets_assessed += targets;
            cumulative_stats_.capture_search_ns += elapsed;
            cumulative_stats_.capture_search_max_ns =
                std::max(cumulative_stats_.capture_search_max_ns, elapsed);
        }
        if (reserved == ResourceManagement::ActiveCaptureReserveResult::Skipped) { return; }
        request->capture_pending    = true;
        request->post_capture_state = post_capture_state;
        (void)progress_context_transaction(false);
    }

    void
    resolve_prefill_progress(const std::shared_ptr<Request>& request,
                             typename ModelContract::PrefillProgress&& progress,
                             const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        ++cumulative_stats_.host_work.prefill_units;
        ++request->host_timing.prefill_units;
        cumulative_stats_.computed_prefill_tokens += progress.processed_prompt_tokens;
        if (progress.service_units != 0) {
            Scheduling::consume_service_work(*request, progress.service_units);
        }
        if (!request->admitted_begin) {
            throw std::logic_error("prefill progress has no committed admission summary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens) {
            throw std::logic_error("admitted prefix exceeds its prompt");
        }
        const std::uint32_t suffix_tokens = begin.prompt_tokens - begin.reused_prompt_tokens;
        if (request->computed_prompt_tokens > suffix_tokens ||
            progress.processed_prompt_tokens > suffix_tokens - request->computed_prompt_tokens) {
            throw std::logic_error("prefill unit exceeded the admitted prompt suffix");
        }
        request->computed_prompt_tokens += progress.processed_prompt_tokens;
        if (progress.complete && request->computed_prompt_tokens != suffix_tokens) {
            throw std::logic_error("completed prefill did not reach the admitted prompt frontier");
        }
        if (progress.processed_prompt_tokens != 0 && !request->resumed) {
            publish_prompt_progress(request);
        }
        if (progress.capture) {
            if (progress.complete || progress.pending) {
                throw std::logic_error("prefill capture offer overlaps prompt completion");
            }
            reserve_active_capture(request, std::move(*progress.capture),
                                   EngineRequestState::Prefill);
            progress.capture.reset();
            return;
        }
        if (!progress.complete) { return; }
        if (!request->lane || !progress.pending) {
            throw std::logic_error("completed prefill has no lane or pending token");
        }
        if (!request->admitted_begin || progress.summary != *request->admitted_begin) {
            throw std::logic_error("runtime Begin summary differs from committed admission");
        }
        const std::uint32_t lane = request->lane->value;
        if (scheduler_.owns_prefill_lane(lane)) {
            scheduler_.clear_prefill_lane(lane);
            request_admission_check();
        }
        if (!request->resumed) { request->begin = progress.summary; }
        const std::array<std::uint32_t, 1> lanes{lane};
        phase.finish();
        commit_pending(std::move(*progress.pending), lanes, false, cancelled_at_unit_start);
        progress.pending.reset();
    }

    // Whether a waiting prompt with this many tokens to read goes before the round that is due
    // (prompt_joins_next_round). --concurrent-prefill shares the GPU by its own credit.
    [[nodiscard]] bool prompt_joins_round(std::uint64_t tokens) const noexcept {
        if (scheduler_.concurrent_prefill() || !round_waits_since_) { return false; }
        std::uint64_t held_ns = 0;
        for (const auto& request : slots_) {
            if (request && request->is_decode_ready()) {
                held_ns = std::max(held_ns, request->held_by_prompts_ns);
            }
        }
        return prompt_joins_next_round(round_waited_ns(), held_ns, tokens, last_unit_tokens_,
                                       last_unit_ns_);
    }

    // Since the first prefill unit after the last round started.
    [[nodiscard]] std::uint64_t round_waited_ns() const noexcept {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                 *round_waits_since_)
                .count());
    }

    // The tokens one call may read of this prefilling request with those of others; 0: none.
    [[nodiscard]] std::uint32_t joint_tokens(const Request& request) const {
        if (!request.sequence || request.capture_pending) { return 0; }
        return instance_.program->joint_prefill_tokens(*request.sequence);
    }

    // What waits of the prompts that hold the prefill together (Scheduler::allow_joint_prefill).
    struct JointPrompts {
        std::uint32_t lanes  = 0;
        std::uint64_t tokens = 0;     // of them all up to where each stops next
        bool open            = false; // one more may join them: each can share, a lane is free
        bool read            = false; // one was read already, in another's call, and has to say so
        bool copying         = false; // one waits for the copies of a capture
    };

    [[nodiscard]] JointPrompts joint_prompts() const {
        JointPrompts out;
        if (scheduler_.concurrent_prefill() || max_concurrency_ == 1 ||
            !instance_.program->joins_prompts() || !joint_prompts_pay_ ||
            (instance_.program->prompt_states_on_host() &&
             requests_served() < kJointPromptRequests)) {
            return out;
        }
        bool shared = false;
        bool room   = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            room = room || !slots_[lane];
            if (!scheduler_.owns_prefill_lane(lane) || !slots_[lane] || !slots_[lane]->sequence) {
                continue;
            }
            const Request& request     = *slots_[lane];
            const std::uint32_t tokens = joint_tokens(request);
            shared                     = (out.lanes++ == 0 || shared) && tokens != 0;
            out.tokens += tokens;
            out.read = out.read || instance_.program->joint_prefill_waits(*request.sequence) ||
                       instance_.program->prefill_read_ahead(*request.sequence);
            out.copying = out.copying || request.capture_pending;
        }
        out.open =
            shared && room && out.tokens < joint_prompt_limit() && !next_goes_on_from_prompt_;
        return out;
    }

    // Whether a request that could join the prompts being read had better wait for them
    // (kJointPromptShared).
    [[nodiscard]] bool goes_on_from_prompt(const Request& request,
                                           const RequestPlanSummary& plan) const {
        if (scheduler_.concurrent_prefill() || !scheduler_.prefilling()) { return false; }
        return instance_.program->shared_with_prefilling(request.prompt) >=
               plan.reusable_prompt_tokens + kJointPromptShared;
    }

    [[nodiscard]] std::uint32_t joint_prompt_limit() const noexcept {
        return std::min(kJointPromptTokens, instance_.program->prefill_chunk());
    }

    // Those with a lane and those that wait for one.
    [[nodiscard]] std::size_t requests_served() const {
        const auto lanes = static_cast<std::size_t>(std::count_if(
            slots_.begin(), slots_.end(), [](const auto& request) { return request != nullptr; }));
        std::lock_guard lock(queue_mutex_);
        return lanes + pending_.size();
    }

    [[nodiscard]] bool have_waiting_requests() const {
        std::lock_guard lock(queue_mutex_);
        return !pending_.empty();
    }

    // Whether the admitted prompts wait for a request whose state is being copied in, to be read
    // with it.
    [[nodiscard]] bool prompts_wait_for_another() const noexcept {
        if (!materializing_) { return false; }
        const RequestPlanSummary& summary = materializing_->summary;
        return summary.prompt_tokens - summary.reusable_prompt_tokens <= kJointPromptTokens &&
               elapsed_ns(materializing_->started, Clock::now()) <= kJointPromptWaitNs;
    }

    // Whether the round that is due waits for copies of a few milliseconds: those of the state a
    // joining prompt goes on from, or those that keep a state of a request which would miss the
    // round, in the middle of its prompt (`prompt_joins`) or at its end.
    [[nodiscard]] bool round_waits_for_copies(bool prompt_joins) const noexcept {
        if (scheduler_.concurrent_prefill() || !round_waits_since_) { return false; }
        if (materializing_ && prompt_joins_round(materializing_->summary.prompt_tokens -
                                                 materializing_->summary.reusable_prompt_tokens)) {
            return true;
        }
        return round_waited_ns() <= kBesideChunkNs &&
               std::any_of(slots_.begin(), slots_.end(), [&](const auto& request) {
                   return request && request->capture_pending &&
                          (request->post_capture_state == EngineRequestState::DecodeReady ||
                           prompt_joins);
               });
    }

    // Returns the prefill work the step ran.
    PrefillWork
    run_prefill_step(const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange prefill_range(nvtx::Name::Prefill, nvtx::Category::Prefill);
        EnginePhaseScope setup(*this, EngineHostPhase::CommitOutput);
        // A request whose last unit ended inside an image keeps the prefill until the image is
        // done: --concurrent-prefill would otherwise encode another request's image over its
        // handoff, and it would read that image's soft tokens as its own.
        if (vision_handoff_lane_ && !scheduler_.owns_prefill_lane(*vision_handoff_lane_)) {
            vision_handoff_lane_.reset();
        }
        const auto runnable = [this](std::uint32_t l) {
            return !slots_[l]->capture_pending &&
                   (!vision_handoff_lane_ || *vision_handoff_lane_ == l);
        };
        auto prefill_lane = scheduler_.next_prefill_lane(runnable);
        if (!scheduler_.concurrent_prefill() && !vision_handoff_lane_) {
            // First those whose tokens a call has read already, then the shortest.
            std::uint64_t least = std::numeric_limits<std::uint64_t>::max();
            for (std::uint32_t l = 0; l < max_concurrency_; ++l) {
                if (!scheduler_.owns_prefill_lane(l) || !runnable(l) || !slots_[l]->sequence) {
                    continue;
                }
                const std::uint32_t tokens = joint_tokens(*slots_[l]);
                const std::uint64_t left =
                    instance_.program->joint_prefill_waits(*slots_[l]->sequence) ||
                            instance_.program->prefill_read_ahead(*slots_[l]->sequence)
                        ? 0
                    : tokens == 0 ? std::numeric_limits<std::uint64_t>::max() - 1
                                  : tokens;
                if (left < least) {
                    least        = left;
                    prefill_lane = l;
                }
            }
        }
        if (!prefill_lane) { throw std::logic_error("no request owns staged prefill"); }
        const std::uint32_t lane = *prefill_lane;
        scheduler_.note_prefill_served(lane);
        const auto request       = slots_[lane];
        if (request == nullptr || !request->is_prefilling() || request->capture_pending) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        if (!request->sequence) {
            throw std::logic_error("prefill request has no sequence handle");
        }
        setup.finish();
        // Past its head start beside running answers, a prompt's chunk is as short as keeps them
        // going.
        const bool beside = answer_share_ != 0 && !scheduler_.concurrent_prefill() &&
                            !scheduler_.build_round_membership(slots_, max_concurrency_).empty();
        const bool shares = beside && request->beside_answers_ns > kPromptHeadStartNs;
        const std::uint32_t widest =
            shares ? beside_chunk_tokens(instance_.program->prefill_chunk(), prompt_token_ns_) : 0;
        const auto unit_started = std::chrono::steady_clock::now();
        ProgramCallScope program_call(*this);
        // The other short prompts that wait are read in the same call.
        std::vector<std::uint32_t> prefill_lanes{lane};
        std::vector<SequenceHandle> beside_it;
        if (std::uint64_t tokens = joint_tokens(*request);
            tokens != 0 && !shares && !scheduler_.concurrent_prefill()) {
            for (std::uint32_t l = 0; l < max_concurrency_; ++l) {
                if (l == lane || !scheduler_.owns_prefill_lane(l) || !runnable(l)) { continue; }
                const std::uint32_t own = joint_tokens(*slots_[l]);
                if (own == 0 || tokens + own > joint_prompt_limit()) { continue; }
                tokens += own;
                prefill_lanes.push_back(l);
                beside_it.push_back(*slots_[l]->sequence);
            }
            // A joint call stops where each of them has to, a call of one runs past a capture: two
            // such prompts are read in two calls either way.
            std::uint32_t joint = 0, alone = 0;
            for (const std::uint32_t l : prefill_lanes) {
                const auto calls = instance_.program->joint_prefill_calls(*slots_[l]->sequence);
                joint            = std::max(joint, calls.joint);
                alone += calls.alone;
            }
            if (joint >= alone) {
                prefill_lanes.resize(1);
                beside_it.clear();
            }
        }
        UnitMasks masks(*this, prefill_lanes);
        // What a call for this prompt alone is about to read; 0: it reads others too, or the step
        // takes what an earlier call has read and runs nothing.
        const std::uint32_t read_alone = beside_it.empty() ? joint_tokens(*request) : 0;
        auto progress                  = instance_.program->advance_prefill(
            *request->sequence, &program_call.failed_timing(), masks.source(), widest, beside_it);
        const auto unit_ns =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - unit_started)
                                           .count());
        if (progress.work.tokens >= kBesideChunkTokens && progress.work.vision_items == 0) {
            prompt_token_ns_ = unit_ns / progress.work.tokens;
        }
        if (read_alone != 0 && read_alone <= kShortPromptTokens &&
            instance_.program->prompt_states_on_host()) {
            const std::uint64_t tokens = request->admitted_begin
                                             ? request->admitted_begin->prompt_tokens
                                             : std::numeric_limits<std::uint64_t>::max();
            joint_prompts_pay_         = joint_prompts_pay(
                resources_.state_copy_ns(instance_.program->state_copy_work(tokens)), unit_ns);
        }
        // A call's fixed cost hides what the few tokens of a prompt's tail take.
        constexpr std::uint64_t kTailTokens = 64;
        if (progress.work.vision_items != 0) {
            last_unit_tokens_ = 0;
        } else if (progress.work.tokens >= kTailTokens || last_unit_tokens_ == 0) {
            last_unit_tokens_ = progress.work.tokens;
            last_unit_ns_     = unit_ns;
        }
        if (!round_waits_since_) {
            round_waits_since_ = unit_started;
        } else if (!scheduler_.concurrent_prefill()) {
            for (const auto& waiting : slots_) {
                if (waiting && waiting->is_decode_ready()) {
                    waiting->held_by_prompts_ns += unit_ns;
                }
            }
        }
        // Nothing is owed after a prompt's last chunk: its request decodes with the rest.
        answers_owed_ns_ = 0;
        if (beside) { request->beside_answers_ns += unit_ns; }
        if (shares && !progress.complete) {
            answers_owed_ns_ = answer_share_credit(unit_ns, answer_share_);
        }
        program_call.finish(progress.timing);
        vision_handoff_lane_ =
            progress.holds_vision_handoff ? std::optional<std::uint32_t>(lane) : std::nullopt;
        const PrefillWork processed = progress.work;
        resolve_prefill_progress(request, std::move(progress), cancelled_at_unit_start);
        // Each chunk boundary admits the next waiting request under --concurrent-prefill.
        if (scheduler_.concurrent_prefill() && scheduler_.owns_prefill_lane(lane)) {
            request_admission_check();
        }
        publish_runtime_stats();
        return processed;
    }

    [[nodiscard]] FifoSnapshot pending_snapshot() const {
        std::lock_guard lock(queue_mutex_);
        return Scheduling::fifo_snapshot(pending_);
    }

    [[nodiscard]] bool erase_pending(const std::shared_ptr<Request>& request) {
        std::lock_guard lock(queue_mutex_);
        const auto it = std::find(pending_.begin(), pending_.end(), request);
        if (it == pending_.end()) { return false; }
        pending_.erase(it);
        return true;
    }

    void on_waiting_removed(const std::shared_ptr<Request>& request) noexcept {
        scheduler_.on_waiting_removed(request->id);
    }

    void ensure_base_plan(const std::shared_ptr<Request>& request) {
        if (!request->base_plan) {
            if constexpr (kPreemptible) {
                request->options.execution.resumable = resumable(*request);
            }
            request->base_plan.emplace(
                instance_.program->plan_request(request->prompt, request->options.execution));
        }
        const RequestPlanSummary& summary = request->base_plan->summary();
        if (summary.service_work_quanta == 0) {
            throw std::logic_error("target request plan has invalid admission accounting");
        }
    }

    [[nodiscard]] ResourceInspection inspect_admission(const std::shared_ptr<Request>& request,
                                                       PlanningAllowance allowance) {
        // The queue deadline is checked before inspection; it does not shorten the search, whose
        // allowance is counted work (materialization_budget.h).
        allowance.cancellation = &request->cancelled;
        return resources_.inspect(*instance_.program, request->prompt, *request->base_plan,
                                  request->publication_order, allowance);
    }

    [[nodiscard]] AdmissionProgress remove_pending_error(const std::shared_ptr<Request>& request,
                                                         std::exception_ptr error) {
        if (!erase_pending(request)) { return AdmissionProgress::None; }
        on_waiting_removed(request);
        complete_error(request, std::move(error));
        publish_runtime_stats();
        return AdmissionProgress::ControlProgress;
    }

    [[nodiscard]] AdmissionProgress progress_context_transaction(bool yield_requested) {
        const std::optional<ContextTransactionKind> kind = resources_.context_transaction_kind();
        if (kind.has_value() != instance_.program->has_context_transaction()) {
            throw std::logic_error("Engine and Program disagree on context-transaction ownership");
        }
        if (!kind) { return AdmissionProgress::None; }
        DetailScope detail(*this, &RuntimeHostWorkStats::context_progress_ns,
                           &RuntimeHostWorkStats::context_progress_invocations,
                           nvtx::Name::ContextProgress);
        ++cumulative_stats_.host_work.control_units;

        const std::shared_ptr<Request> capture = active_capture_owner();
        std::atomic<bool> yield{yield_requested};
        CancellationFlagView cancellation{&yield};
        switch (*kind) {
        case ContextTransactionKind::Materialization: {
            if (!materializing_ || capture) {
                throw std::logic_error("materialization has conflicting Engine ownership");
            }
            const MaterializingRequest& control = *materializing_;
            const std::uint32_t lane            = control.destination.value;
            const auto& request                 = control.request;
            if (request == nullptr || !request->is_materializing() || request->lane ||
                request->sequence || request->budget || lane >= max_concurrency_ ||
                slots_[lane] != nullptr) {
                throw std::logic_error("materializing request has invalid Engine ownership");
            }
            cancellation = CancellationFlagView{&request->cancelled};
            break;
        }
        case ContextTransactionKind::ActiveCapture:
            if (materializing_ || !capture) {
                throw std::logic_error("active capture has conflicting Engine ownership");
            }
            cancellation = CancellationFlagView{&capture->cancelled};
            break;
        }

        auto outcome = resources_.progress_context_transaction(*instance_.program, cancellation);
        return std::visit(
            [&](auto&& terminal) -> AdmissionProgress {
                using Outcome = std::decay_t<decltype(terminal)>;
                if constexpr (std::is_same_v<Outcome, ContextTransactionInProgress>) {
                    return AdmissionProgress::ControlProgress;
                } else if constexpr (std::is_same_v<
                                         Outcome,
                                         typename ResourceManagement::MaterializationOutcome>) {
                    if (*kind != ContextTransactionKind::Materialization || !materializing_) {
                        throw std::logic_error(
                            "materialization outcome has no Engine control record");
                    }
                    MaterializingRequest& control = *materializing_;
                    const std::uint32_t lane      = control.destination.value;
                    const auto request            = control.request;
                    if (terminal.status == ContextTransactionStatus::Aborted) {
                        if (terminal.activation) {
                            throw std::logic_error(
                                "aborted materialization retained an activation");
                        }
                        materializing_.reset();
                        complete_detached_cancelled(request);
                        request_admission_check();
                        publish_runtime_stats();
                        return AdmissionProgress::ControlProgress;
                    }
                    if (terminal.status != ContextTransactionStatus::Published ||
                        !terminal.activation) {
                        throw std::logic_error("published materialization has no adoption token");
                    }
                    auto activation = std::move(*terminal.activation);
                    terminal.activation.reset();
                    const SequenceHandle sequence = activation.sequence();
                    resources_.adopt(*instance_.program, std::move(activation));
                    request->sequence.emplace(sequence);
                    request->budget.emplace(std::move(control.budget));
                    request->lane.emplace(control.destination);
                    request->remaining_service_work      = control.summary.service_work_quanta;
                    request->backfill_epoch              = control.protection_epoch;
                    request->backfill_class              = control.backfill_class;
                    request->materialization_diagnostics = terminal.diagnostics;
                    request->model_state                 = EngineRequestState::Prefill;
                    if (!request->queue_wait_recorded) {
                        request->host_timing.queue_wait_ns =
                            elapsed_ns(request->submitted, Clock::now());
                        request->queue_wait_recorded = true;
                    }
                    slots_[lane] = request;
                    record_prefix_selection(control.summary);
                    materializing_.reset();
                    scheduler_.set_prefill_lane(lane);
                    request_admission_check();
                    publish_runtime_stats();
                    return AdmissionProgress::ControlProgress;
                } else if constexpr (std::is_same_v<
                                         Outcome,
                                         typename ResourceManagement::ActiveCaptureOutcome>) {
                    if (*kind != ContextTransactionKind::ActiveCapture || !capture) {
                        throw std::logic_error("active-capture outcome has no Engine owner");
                    }
                    if (terminal.status == ContextTransactionStatus::Published) {
                        ++cumulative_stats_.active_captures_completed;
                    } else if (terminal.status == ContextTransactionStatus::Aborted) {
                        ++cumulative_stats_.active_captures_aborted;
                    } else {
                        throw std::logic_error("active capture returned an invalid terminal state");
                    }
                    capture->capture_pending = false;
                    capture->model_state     = capture->post_capture_state;
                    request_admission_check();
                    publish_runtime_stats();
                    return AdmissionProgress::ControlProgress;
                }
                throw std::logic_error("unknown resource transaction outcome");
            },
            std::move(outcome));
    }

    // Waits for the end of the open resource transaction, if any: the copies of an admission or of
    // a capture, a few milliseconds.
    void finish_context_transaction() {
        while (instance_.program->has_context_transaction()) {
            (void)progress_context_transaction(false);
            if (instance_.program->has_context_transaction()) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }

    [[nodiscard]] AdmissionProgress
    admit_planned_request(const std::shared_ptr<Request>& request,
                          typename ResourceManagement::Choice&& choice, AdmissionGrant grant) {
        if (Clock::now() >= request->deadline) {
            const AdmissionProgress progress = remove_pending_error(
                request, std::make_exception_ptr(RequestError(
                             RequestErrorKind::QueueTimeout,
                             "inference request expired while waiting for admission")));
            if (progress == AdmissionProgress::ControlProgress) { request_admission_check(); }
            return progress;
        }
        if (request->cancelled.load(std::memory_order_acquire)) {
            if (!erase_pending(request)) { return AdmissionProgress::None; }
            on_waiting_removed(request);
            complete_detached_cancelled(request);
            request_admission_check();
            publish_runtime_stats();
            return AdmissionProgress::ControlProgress;
        }

        const LaneId destination         = choice.destination();
        const std::uint32_t lane         = destination.value;
        const RequestPlanSummary summary = choice.summary();
        if (grant.request_id() != request->id ||
            grant.service_work_quanta() != summary.service_work_quanta ||
            !scheduler_.validate_grant(grant)) {
            throw std::logic_error("admission choice lost its Scheduler grant");
        }
        GenerationBudget prepared_budget(summary.effective_output_tokens,
                                         summary.effective_limit_reason);
        try {
            request->generated.reserve(request->generated.size() +
                                       summary.effective_output_tokens);
            if constexpr (kPreemptible) {
                if (kv_lease_ && !request->preempt_source && resumable(*request)) {
                    request->preempt_source.emplace(instance_.frontend.copy(request->prompt));
                }
            }
        } catch (...) {
            const AdmissionProgress progress =
                remove_pending_error(request, std::current_exception());
            if (progress == AdmissionProgress::ControlProgress) { request_admission_check(); }
            return progress;
        }
        MaterializingRequest control{
            .request          = request,
            .destination      = destination,
            .budget           = std::move(prepared_budget),
            .summary          = summary,
            .backfill_class   = grant.backfill_class(),
            .protection_epoch = grant.protection_epoch(),
            .started          = Clock::now(),
        };

        if (materializing_ || slots_[lane] != nullptr) {
            throw std::logic_error("reserved materialization destination is not empty");
        }
        // The reservation takes the prompt: if it fails, the request cannot be admitted again, so
        // it is answered with the failure here (still in the FIFO, which every failure path
        // answers) and the failure goes on to the worker, which decides whether the Engine
        // goes on.
        typename ResourceManagement::MaterializationReserveResult reserved{};
        try {
            reserved = resources_.reserve_materialization(
                *instance_.program, std::move(choice), std::move(request->prompt),
                CancellationFlagView{&request->cancelled});
        } catch (...) {
            (void)remove_pending_error(request, std::current_exception());
            throw;
        }
        if (reserved == ResourceManagement::MaterializationReserveResult::Stale) {
            request_admission_check();
            return AdmissionProgress::ControlProgress;
        }
        if (reserved == ResourceManagement::MaterializationReserveResult::Aborted) {
            if (!erase_pending(request)) {
                throw std::logic_error("aborted materialization lost its waiting request");
            }
            on_waiting_removed(request);
            complete_detached_cancelled(request);
            request_admission_check();
            publish_runtime_stats();
            return AdmissionProgress::ControlProgress;
        }
        if (!erase_pending(request)) {
            throw std::logic_error("admitted request disappeared from the FIFO queue");
        }
        release_planning_state(request);
        request->model_state = EngineRequestState::Materializing;
        materializing_.emplace(std::move(control));
        scheduler_.commit_admission(std::move(grant));
        const BeginSummary admitted{.prompt_tokens        = summary.prompt_tokens,
                                    .reused_prompt_tokens = summary.reusable_prompt_tokens,
                                    .prefix_reuse_path    = summary.prefix_reuse_path};
        if (request->resumed) {
            request->admitted_begin = admitted;
            std::fprintf(stderr,
                         "[engine] a preempted request resumes in lane %u: %u of its %u tokens "
                         "cached\n",
                         lane, admitted.reused_prompt_tokens, admitted.prompt_tokens);
        } else {
            publish_generation_start(request, admitted);
        }

        publish_runtime_stats();
        return progress_context_transaction(false);
    }

    AdmissionProgress try_admit_one() {
        // The request being inspected or admitted: a failure contained after a throw here answers
        // it, which a throw left queued (the next boundary would inspect it again and throw again).
        struct AdmissionSubject {
            std::shared_ptr<Request>& subject;
            int exceptions = std::uncaught_exceptions();
            ~AdmissionSubject() {
                if (std::uncaught_exceptions() == exceptions) { subject.reset(); }
            }
        } admission_guard{admission_subject_};
        const auto other_runnable = static_cast<std::uint32_t>(
            std::count_if(slots_.begin(), slots_.end(), [](const auto& request) {
                return request && !request->capture_pending &&
                       (request->is_decode_ready() || request->is_prefilling());
            }));
        // Every inspection at this boundary (the head and each backfill) charges one ledger.
        PlanningLedger planning_ledger;
        const PlanningAllowance allowance =
            PlanningAllowance::boundary(other_runnable, &planning_ledger);
        DetailScope detail(*this, &RuntimeHostWorkStats::admission_policy_ns,
                           &RuntimeHostWorkStats::admission_policy_invocations,
                           nvtx::Name::AdmissionPolicy);
        bool control_progress = false;
        for (;;) {
            const FifoSnapshot queued = pending_snapshot();
            if (queued.empty()) {
                scheduler_.observe_fifo_head(std::nullopt);
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }
            const std::shared_ptr<Request>& head = queued.head();
            scheduler_.observe_fifo_head(head->id);
            if (head->cancelled.load(std::memory_order_acquire)) {
                if (erase_pending(head)) {
                    on_waiting_removed(head);
                    complete_detached_cancelled(head);
                    publish_runtime_stats();
                    control_progress = true;
                }
                continue;
            }
            if (Clock::now() >= head->deadline) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::QueueTimeout,
                              "inference request expired while waiting for admission")));
                control_progress = true;
                continue;
            }

            if (head->resumed && head->resume_after_releases == slot_releases_ &&
                std::any_of(slots_.begin(), slots_.end(),
                            [](const auto& request) { return request != nullptr; })) {
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }
            try {
                ensure_base_plan(head);
            } catch (...) {
                (void)remove_pending_error(head, std::current_exception());
                control_progress = true;
                continue;
            }
            admission_subject_   = head;
            auto head_inspection = inspect_admission(head, allowance);
            if (head_inspection.readiness == Readiness::PermanentlyInfeasible) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::ContextLengthExceeded,
                              "request reservation exceeds Engine shared KV capacity")));
                control_progress = true;
                continue;
            }
            if (head_inspection.readiness == Readiness::Ready ||
                head_inspection.readiness == Readiness::NeedsTransfer) {
                if (!head_inspection.choice) {
                    throw std::logic_error("ready resource inspection has no admission choice");
                }
                if (goes_on_from_prompt(*head, head_inspection.choice->summary())) {
                    // It is planned again when no prompt is being read.
                    next_goes_on_from_prompt_ = true;
                    admission_check_pending_.store(true, std::memory_order_release);
                    return control_progress ? AdmissionProgress::ControlProgress
                                            : AdmissionProgress::None;
                }
                AdmissionGrant grant = scheduler_.grant_head(
                    head->id, head_inspection.choice->summary().service_work_quanta);
                return admit_planned_request(head, std::move(*head_inspection.choice),
                                             std::move(grant));
            }

            const ActiveAdmissionSet active =
                scheduler_.active_admission_set(slots_, max_concurrency_);
            if (active.size == 0) {
                throw std::logic_error("isolated-feasible request is blocked in an idle Engine");
            }
            if (!scheduler_.protect_blocked_head(head->id, active.span(),
                                                 instance_.program->resource_revision())) {
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }
            const std::optional<std::uint64_t> protection_epoch = scheduler_.protection_epoch();
            if (!protection_epoch) {
                throw std::logic_error("blocked FIFO head has no protection epoch");
            }

            std::array<SequenceHandle, kMaximumConcurrency> persistent_borrowers{};
            std::size_t persistent_borrower_count = 0;
            for (const auto& active_request : slots_) {
                if (active_request == nullptr ||
                    active_request->backfill_class != BackfillClass::Persistent ||
                    active_request->backfill_epoch != *protection_epoch) {
                    continue;
                }
                if (!active_request->sequence) {
                    throw std::logic_error("persistent borrower has no sequence reservation");
                }
                persistent_borrowers[persistent_borrower_count++] = *active_request->sequence;
            }

            for (const std::shared_ptr<Request>& candidate : queued.backfill_candidates()) {
                if (candidate->cancelled.load(std::memory_order_acquire)) {
                    if (erase_pending(candidate)) {
                        on_waiting_removed(candidate);
                        complete_detached_cancelled(candidate);
                        publish_runtime_stats();
                        control_progress = true;
                    }
                    continue;
                }
                if (Clock::now() >= candidate->deadline) {
                    (void)remove_pending_error(
                        candidate, std::make_exception_ptr(RequestError(
                                       RequestErrorKind::QueueTimeout,
                                       "inference request expired while waiting for admission")));
                    control_progress = true;
                    continue;
                }
                try {
                    ensure_base_plan(candidate);
                } catch (...) {
                    (void)remove_pending_error(candidate, std::current_exception());
                    control_progress = true;
                    continue;
                }
                admission_subject_        = candidate;
                auto candidate_inspection = inspect_admission(candidate, allowance);
                if (candidate_inspection.readiness == Readiness::PermanentlyInfeasible) {
                    (void)remove_pending_error(
                        candidate, std::make_exception_ptr(RequestError(
                                       RequestErrorKind::ContextLengthExceeded,
                                       "request reservation exceeds Engine shared KV capacity")));
                    control_progress = true;
                    continue;
                }
                if ((candidate_inspection.readiness != Readiness::Ready &&
                     candidate_inspection.readiness != Readiness::NeedsTransfer) ||
                    !candidate_inspection.choice) {
                    continue;
                }
                const auto proof = resources_.prove_persistent_backfill(
                    *instance_.program, *head->base_plan, *candidate_inspection.choice,
                    std::span<const SequenceHandle>(persistent_borrowers.data(),
                                                    persistent_borrower_count));
                if (!proof) { continue; }
                const RequestPlanSummary& candidate_plan = candidate_inspection.choice->summary();
                auto grant =
                    scheduler_.qualify_backfill(candidate->id, candidate_plan.service_work_quanta,
                                                active.span(), proof->resource_revision());
                if (grant) {
                    return admit_planned_request(candidate, std::move(*candidate_inspection.choice),
                                                 std::move(*grant));
                }
            }
            return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
        }
    }

    // Row-aligned view of the constrained requests of one execution unit. Rounds without a
    // constrained row pass no source, so the Program's unconstrained route is unchanged.
    class UnitMasks final : public TokenMaskSource {
    public:
        UnitMasks(EngineCore& core, std::span<const std::uint32_t> lanes) noexcept
            : core_(core), lanes_(lanes) {}

        [[nodiscard]] TokenMaskSource* source() noexcept {
            for (std::size_t row = 0; row < lanes_.size(); ++row) {
                if (constraint(row) != nullptr) { return this; }
            }
            return nullptr;
        }

        [[nodiscard]] bool constrained(std::size_t row) const noexcept override {
            return constraint(row) != nullptr;
        }

        void fill(std::size_t row, std::span<const TokenId> drafts, std::uint32_t* masks,
                  std::size_t stride_words, std::uint32_t* progress) noexcept override {
            if (structured::RequestConstraint* state = constraint(row)) {
                state->fill_round(drafts, masks, stride_words, progress);
            }
        }

        [[nodiscard]] bool dictates(std::size_t row) const noexcept override {
            const structured::RequestConstraint* state = constraint(row);
            return state != nullptr && state->dictates();
        }

        [[nodiscard]] DictatedChain dictate(std::size_t row, std::span<const TokenId> drafts,
                                            std::span<TokenId> chain) noexcept override {
            structured::RequestConstraint* state = constraint(row);
            if (state == nullptr) { return {}; }
            const structured::DictatedChain out = state->dictate(drafts, chain);
            return {.length = out.length, .from = out.from};
        }

        [[nodiscard]] MaskRowClass row_class(std::size_t row) const noexcept override {
            const structured::RequestConstraint* state = constraint(row);
            return mask_row_class(state != nullptr && state->free_grammar_rows());
        }

        void fault(std::size_t row) noexcept override {
            if (structured::RequestConstraint* state = constraint(row)) {
                state->record_device_fault();
            }
        }

    private:
        [[nodiscard]] structured::RequestConstraint* constraint(std::size_t row) const noexcept {
            if (row >= lanes_.size()) { return nullptr; }
            const auto& request = core_.slots_[lanes_[row]];
            return request != nullptr && request->constraint ? &*request->constraint : nullptr;
        }

        EngineCore& core_;
        std::span<const std::uint32_t> lanes_;
    };

    void run_decode_round(const RoundMembership& membership,
                          const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange decode_range(nvtx::Name::Decode, nvtx::Category::Decode,
                                       static_cast<std::uint64_t>(membership.size));
        ProgramCallScope program_call(*this);
        UnitMasks masks(*this, membership.lane_span());
        auto pending = instance_.program->decode(membership.sequence_span(),
                                                 membership.budget_span(),
                                                 &program_call.failed_timing(), masks.source());
        program_call.finish(pending.execution_timing());
        // NINFERNO_DEBUG_CUDA_ERROR_FILE: a survivable error with the round issued, not committed
        debug_transient_cuda_error_point();
        commit_pending(std::move(pending), membership.lane_span(), true, cancelled_at_unit_start);
        publish_runtime_stats();
    }

    // KV lease (EngineOptions::kv_lease_window): a decoding sequence whose lease its pools could
    // not extend first gets what no running request reads: checkpoints move to Host, cached context
    // is released, then what cached conversations hold only together, then checkpoints of the
    // running requests, its own last. When one is still short, the request admitted last that can
    // resume from its text leaves its lane and its pages go to the others (vLLM's recompute
    // preemption: the older requests keep running). Where none can, one still short waits, its
    // pages kept and no request admitted meanwhile, while any other request can run: those finish
    // and free pages. Only when every running request is short and none can resume does the one
    // admitted last have its remaining budget bounded to what its lease covers, so it ends there
    // (FinishReason::DeviceMemory) instead of a launch past its pages. So the oldest request always
    // reaches its end, and one alone does: every pool holds a whole request.
    void apply_device_kv_lease_settlements() {
        // Room kept for a forced thinking-control span (a few tokens of the chat template).
        constexpr std::uint32_t kControlReserveTokens = 16;
        std::array<bool, kMaximumConcurrency> short_lane{};
        // A context transaction (an admission) in flight runs, and leases resume after it: cached
        // context is not released under it.
        const bool transaction = instance_.program->has_context_transaction();
        bool progress          = transaction;
        std::optional<std::uint32_t> victim;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr) { continue; }
            request->lease_parked = false;
            if (!request->is_decode_ready() || !request->sequence || !request->budget) {
                // A prefill or a control span runs on pages it already holds, a finished answer
                // gives its pages back.
                progress = true;
                continue;
            }
            if (auto shortfall = instance_.program->device_kv_lease_shortfall(*request->sequence)) {
                if (!transaction) {
                    // Of ring pages a checkpoint gives its own without going itself.
                    if (shortfall->full.ring != 0 &&
                        instance_.program->move_checkpoints_for_rings(shortfall->full.ring)) {
                        shortfall =
                            instance_.program->device_kv_lease_shortfall(*request->sequence);
                    }
                    if (shortfall) {
                        (void)resources_.reclaim_device_kv_for_lease(
                            *instance_.program, shortfall->full, shortfall->minimum);
                        give_way_for_lease(*request->sequence);
                    }
                }
                if (transaction || !instance_.program->resume_device_kv_lease(*request->sequence)) {
                    short_lane[lane] = true;
                    if (!victim ||
                        request->publication_order > slots_[*victim]->publication_order) {
                        victim = lane;
                    }
                    continue;
                }
            }
            progress = true;
        }
        if constexpr (kPreemptible) {
            // Parking short lanes behind the ones still running leaves the round a lane or two
            // wide for as long as those take to finish: a preemption frees pages at once.
            if (victim && !transaction) {
                std::optional<std::uint32_t> latest;
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    const auto& request = slots_[lane];
                    if (request == nullptr || !request->is_decode_ready() || !request->sequence ||
                        !request->budget || !preemptible(lane, kControlReserveTokens)) {
                        continue;
                    }
                    if (!latest ||
                        request->publication_order > slots_[*latest]->publication_order) {
                        latest = lane;
                    }
                }
                if (latest) {
                    preempt_lease_victim(*latest);
                    // The others grow into the freed pages from the next boundary.
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        if (short_lane[lane] && lane != *latest) { slots_[lane]->lease_parked = true; }
                    }
                    return;
                }
            }
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (!short_lane[lane]) { continue; }
            const auto& request = slots_[lane];
            if (progress || lane != *victim) {
                request->lease_parked = true;
                continue;
            }
            if (!request->lease_shortfall_reported) {
                request->lease_shortfall_reported = true;
                report_lease_cut(lane);
            }
            if (const std::optional<std::uint32_t> limit =
                    instance_.program->device_kv_lease_settlement_tokens(*request->sequence,
                                                                         kControlReserveTokens)) {
                request->budget->cap_remaining(*limit);
            }
        }
    }

    // Takes from cached context what the sequence's smallest step still lacks, one owner at a time.
    void give_way_for_lease(const SequenceHandle& sequence) {
        for (;;) {
            const auto shortfall = instance_.program->device_kv_lease_shortfall(sequence);
            if (!shortfall) { return; }
            const auto& lacking = shortfall->minimum;
            if (lacking.main == 0 && lacking.backend == 0 && lacking.ring == 0) { return; }
            // A Host image that an owner gave up takes a checkpoint.
            if (lacking.ring != 0 && instance_.program->move_checkpoints_for_rings(lacking.ring)) {
                continue;
            }
            if (!resources_.give_way_for_lease(*instance_.program, sequence, lacking)) { return; }
        }
    }

    // An answer ends for want of pages. Only other running requests may hold those: anything else
    // is a fault of this engine, and the line names it.
    void report_lease_cut(std::uint32_t lane) {
        const auto& cut       = slots_[lane];
        const auto shortfall  = instance_.program->device_kv_lease_shortfall(*cut->sequence);
        const auto lacking    = shortfall ? shortfall->minimum : decltype(shortfall->minimum){};
        const auto idle       = instance_.program->idle_device_kv_pages();
        std::uint32_t running = 0;
        bool oldest           = true;
        for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
            if (slots_[other] == nullptr) { continue; }
            ++running;
            oldest = oldest && slots_[other]->publication_order >= cut->publication_order;
        }
        const bool fault = oldest || (lacking.main != 0 && idle.main != 0) ||
                           (lacking.backend != 0 && idle.backend != 0) ||
                           (lacking.ring != 0 && idle.ring != 0);
        std::fprintf(stderr,
                     "[engine] %sthe answer of lane %u ends after %zu tokens for want of device "
                     "memory: it lacks %u KV pages, %u of the drafter and %u of the sliding rings; "
                     "%u running requests hold them, and cached context %u, %u and %u\n",
                     fault ? "ERROR, please report: " : "", lane, cut->generated.size(),
                     lacking.main, lacking.backend, lacking.ring, running, idle.main, idle.backend,
                     idle.ring);
    }

    // A request resumable from its prompt and text: all but one whose images and videos are too
    // large to keep for the answer (Frontend::resumable). What it generated shapes its answer
    // in more ways than the text says, and the resumed request keeps them (preempt_lease_victim):
    // the grammar state of a constraint and the count of a thinking budget, in the request's own
    // RequestConstraint and OutputSession, and the tokens that presence and frequency penalties
    // count. A repetition penalty marks the prompt's tokens and the output's alike. preemptible()
    // never takes a request whose control suffix is pending.
    [[nodiscard]] bool resumable(const Request& request) const {
        return instance_.frontend.resumable(request.prompt);
    }

    // A request that can leave its lane and resume: it kept its prompt, has budget beyond the
    // control reserve, and another request holds a lane, which finishes and frees pages.
    [[nodiscard]] bool preemptible(std::uint32_t lane, std::uint32_t reserve) const {
        const auto& request = slots_[lane];
        if (!request->preempt_source || request->capture_pending || request->is_control_ready() ||
            request->budget->remaining() <= reserve) {
            return false;
        }
        for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
            if (other != lane && slots_[other] != nullptr) { return true; }
        }
        return false;
    }

    // KV lease: a lease is short and the victim leaves its lane instead of ending at its lease.
    // Its conversation is catalogued as a cancelled one's, and it queues again at the head with its
    // prompt continued by what it generated, its remaining budget as its output; it resumes once
    // another request has finished, and recomputes only what the cache lost meanwhile. Its stream
    // and start stand.
    void preempt_lease_victim(std::uint32_t lane) {
        const auto request = slots_[lane];
        if (!request->sequence || !request->lane || request->lane->value != lane ||
            !request->budget || !request->preempt_source) {
            throw std::logic_error("lease victim has no resumable sequence binding");
        }
        const std::uint32_t remaining = request->budget->remaining();
        auto settled = resources_.finish(*instance_.program, *request->lane, *request->sequence,
                                         /*cancelled=*/true);
        request->generation_timings = settled.timings;
        request->speculative_stats  = std::move(settled.speculative);
        request->prompt = instance_.frontend.continued(*request->preempt_source, request->generated);
        request->options.execution.requested_output_tokens = remaining;
        request->options.execution.answered_tokens =
            static_cast<std::uint32_t>(request->generated.size());
        request->budget.reset();
        request->sequence.reset();
        request->lane.reset();
        request->base_plan.reset();
        request->computed_prompt_tokens = 0;
        request->remaining_service_work = 0;
        request->backfill_epoch         = 0;
        request->backfill_class         = BackfillClass::None;
        request->lease_parked           = false;
        request->model_state            = EngineRequestState::Waiting;
        request->deadline               = Clock::time_point::max();
        request->resumed                = true;
        ++request->preemptions;
        std::fprintf(stderr,
                     "[engine] KV leases cannot grow: the request of lane %u leaves its lane "
                     "after %zu tokens and resumes later\n",
                     lane, request->generated.size());
        // Not a completion: a preempted request resumes after one, not after another preemption.
        if (scheduler_.owns_prefill_lane(lane)) { scheduler_.clear_prefill_lane(lane); }
        request->resume_after_releases = slot_releases_;
        {
            std::lock_guard lock(queue_mutex_);
            pending_.push_front(request);
        }
        slots_[lane].reset();
        request_admission_check();
        publish_runtime_stats();
    }

    [[nodiscard]] bool any_lease_parked() const noexcept {
        return std::any_of(slots_.begin(), slots_.end(), [](const auto& request) {
            return request != nullptr && request->lease_parked;
        });
    }

    void run_control_batch(const ControlMembership& membership) {
        nvtx::ScopedRange control_range(nvtx::Name::ControlBatch, nvtx::Category::Control,
                                        static_cast<std::uint64_t>(membership.size));
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        if (membership.empty() || membership.row_stride == 0 ||
            membership.tokens.size() !=
                static_cast<std::size_t>(membership.row_stride) * membership.size) {
            throw std::logic_error("thinking control membership is invalid");
        }

        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        std::array<std::optional<std::uint32_t>, kMaximumConcurrency> prefix_execution_splits{};
        bool generated_staged         = false;
        const auto rollback_generated = [&]() noexcept {
            if (!generated_staged) { return; }
            for (std::size_t row = 0; row < membership.size; ++row) {
                const auto& request = slots_[membership.lanes[row]];
                if (request != nullptr && request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                }
                if (request != nullptr && request->logprobs.size() > generated_sizes[row]) {
                    request->logprobs.resize(generated_sizes[row]);
                }
            }
            generated_staged = false;
        };

        for (std::size_t row = 0; row < membership.size; ++row) {
            const auto& request = slots_[membership.lanes[row]];
            if (request == nullptr) {
                throw std::logic_error("thinking control membership lost its request");
            }
            generated_sizes[row] = request->generated.size();
        }
        generated_staged = true;
        try {
            for (std::size_t row = 0; row < membership.size; ++row) {
                const std::uint32_t lane = membership.lanes[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->is_control_ready() ||
                    request->capture_pending || !request->budget || !request->sequence ||
                    !request->lane || request->lane->value != lane) {
                    throw std::logic_error("thinking control row lost its active request");
                }
                const std::span<const TokenId> tokens =
                    std::span<const TokenId>(membership.tokens)
                        .subspan(row * membership.row_stride, membership.row_stride);
                const OutputDecision decision =
                    request->output.preview_control(tokens, request->budget->remaining());
                if (decision.accepted_tokens != membership.row_stride || decision.finished() ||
                    decision.continuation != ContinuationAction::Decode ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                    throw std::logic_error("target control preview returned an invalid decision");
                }
                prefix_execution_splits[row] = decision.prefix_execution_split_after;
                if (request->generated.size() > request->generated.capacity() ||
                    tokens.size() > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error(
                        "admission did not reserve thinking-control token capacity");
                }
                request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
                if (request->options.execution.sampling.logprobs >= 0) {
                    append_logprobs(*request, tokens, nullptr);
                }
            }
            phase.pause_range();
            ProgramCallScope program_call(*this);
            const runtime::ExecutionTiming timing = instance_.program->append_forced_tokens(
                membership.sequence_span(), membership.tokens, membership.row_stride,
                std::span<const std::optional<std::uint32_t>>(prefix_execution_splits.data(),
                                                              membership.size),
                &program_call.failed_timing());
            program_call.finish(timing);
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            throw;
        }
        generated_staged = false;

        ++cumulative_stats_.host_work.control_units;
        for (const std::uint32_t lane : membership.lane_span()) {
            ++slots_[lane]->host_timing.control_units;
        }

        for (std::size_t row = 0; row < membership.size; ++row) {
            const std::uint32_t lane = membership.lanes[row];
            const auto& request      = slots_[lane];
            request->budget->commit(membership.row_stride);
            if (request->constraint) {
                request->constraint->commit(std::span<const TokenId>(membership.tokens)
                                                .subspan(row * membership.row_stride,
                                                         membership.row_stride));
            }
            Scheduling::consume_service_work(*request, membership.row_stride);
            cumulative_stats_.committed_decode_tokens += membership.row_stride;
            request->injected += membership.row_stride;
            auto timing = record_committed_output(request, membership.row_stride);
            PublishedOutput published;
            (void)read_output(*request, [&] { published = request->output.commit_preview(); });
            append_output(request, std::move(published), std::move(timing));
            request->model_state = EngineRequestState::DecodeReady;
        }
        publish_runtime_stats();
    }

    // An exception that ended a worker unit. Requests are answered with `error`. A device failure
    // ends the Engine; a transient CUDA error fails the unit's requests and the Engine goes on.
    struct WorkerFailure {
        std::exception_ptr error;
        bool device_failed = false;
        bool transient     = false;
        // Neither the device's nor a CUDA error: a defect or an invalid state met while serving
        // the unit's requests (an output decoding or a media prefill that throws). The device is
        // healthy and the Program is reset with the unit's requests, so the Engine goes on.
        bool contained = false;
        std::string detail; // what() of the raised exception
    };

    // A second transient CUDA error within this window ends the Engine as a device failure does,
    // so a condition the reset did not cure ends in a restart (within 3 to 5 minutes).
    static constexpr std::chrono::minutes kTransientCudaErrorWindow{5};
    // Contained failures in a row (no decode token committed between them) that end the Engine.
    static constexpr std::uint32_t kContainedFailureStreak = 3;

    [[nodiscard]] static std::exception_ptr unavailable(const std::string& message) noexcept {
        try {
            return std::make_exception_ptr(RequestError(RequestErrorKind::Unavailable, message));
        } catch (...) { return std::current_exception(); }
    }

    // A device synchronization reports a context's sticky error (a device-side fault, an illegal
    // address, a lost device), which a healthy device never has. With one, any exception is the
    // device's failure: the Engine ends, every request is answered Unavailable (HTTP 503 with
    // Retry-After) and the server exits for its supervisor to restart it, as vLLM and SGLang do.
    // A CudaError the device survives (a failed allocation, a bad launch configuration) is
    // transient and answered Unavailable too, as is running out of memory outside CUDA's error
    // codes (host std::bad_alloc, a graph instantiation without Device memory): the unit's work is
    // lost, the Engine is not. Any other exception keeps its kind.
    [[nodiscard]] static WorkerFailure classify_failure(std::exception_ptr raised) noexcept {
        std::string detail;
        bool cuda_error = false;
        bool memory     = false;
        try {
            std::rethrow_exception(raised);
        } catch (const CudaError& failure) {
            cuda_error = true;
            try {
                detail = failure.what();
            } catch (...) {}
        } catch (const std::bad_alloc&) {
            memory = true;
            try {
                detail = "host memory exhausted";
            } catch (...) {}
        } catch (const GraphMemoryError& failure) {
            memory = true;
            try {
                detail = failure.what();
            } catch (...) {}
        } catch (const std::exception& failure) {
            try {
                detail = failure.what();
            } catch (...) {}
        } catch (...) {}
        (void)cudaGetLastError(); // a launch error is not the context's; the sync below decides
        const bool device_failed = cudaDeviceSynchronize() != cudaSuccess;
        try {
            if (device_failed) {
                return {unavailable("the GPU failed (" + detail + "); the server is restarting"),
                        true, false, false, detail};
            }
            if (memory) {
                return {unavailable("out of memory (" + detail + "); retry the request"), false,
                        true, false, detail};
            }
            if (!cuda_error) { return {raised, false, false, true, detail}; }
            return {unavailable("a CUDA error (" + detail + "); retry the request"), false, true,
                    false, detail};
        } catch (...) {
            // The messages need memory too (an out-of-memory failure may leave none): the raw
            // failure, classified the same way.
            return {raised, device_failed, !device_failed && (memory || cuda_error),
                    !device_failed && !memory && !cuda_error, {}};
        }
    }

    // The worker holds execution_mutex_ across the failing operation and this cleanup, so no
    // Program introspection can observe a partially cleared physical state. After a device
    // failure the Program is not cleaned up: its cleanup synchronizes the device, and a failed
    // synchronization inside that noexcept path would terminate the process before the requests
    // are answered. The Engine is failed for good and the process exits, which frees the rest.
    void fail_all_locked(WorkerFailure failure) noexcept {
        const std::exception_ptr& error = failure.error;
        const bool device_failed        = failure.device_failed;
        std::deque<std::shared_ptr<Request>> pending;
        {
            std::lock_guard lock(queue_mutex_);
            failed_ = true;
            pending.swap(pending_);
        }
        fail_started_locked(error, !device_failed);
        for (const auto& request : pending) { complete_error(request, error); }
        // Every request is answered; the stats are best effort past this point.
        try {
            publish_runtime_stats();
        } catch (...) {}
    }

    // Answers the active requests and the one materializing with `error`. With `clean_program`
    // the Program and the resource catalog are reset as well; a failed device is not touched.
    void fail_started_locked(const std::exception_ptr& error, bool clean_program) noexcept {
        scheduler_.reset();
        const std::shared_ptr<Request> materializing_request =
            materializing_ ? materializing_->request : nullptr;
        materializing_.reset();
        if (clean_program) {
            instance_.program->fail_all_cleanup();
            resources_.clear_after_program_cleanup();
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                complete_error(slots_[lane], error);
                slots_[lane].reset();
            }
        }
        if (materializing_request != nullptr) { complete_error(materializing_request, error); }
    }

    // After a transient CUDA error the device is healthy but the unit's work is lost: the active
    // requests and the one materializing are answered with `error`, the Program and the resource
    // catalog are reset as after an Engine failure (the reusable context cache goes with them),
    // and the queue is kept, so the Engine goes on with the requests that had not started.
    void recover_after_transient_locked(const std::exception_ptr& error) noexcept {
        fail_started_locked(error, true);
        request_admission_check();
    }

    // Lets the Program copy to Host what the next requests would wait for: as many as are served
    // now, each of which makes room for another. The copies end on their own: nobody waits for them
    // here, also not when the worker goes to sleep.
    void copy_ahead() {
        if constexpr (requires { instance_.program->copy_checkpoints_ahead(1U); }) {
            const auto served = static_cast<std::uint32_t>(
                std::count_if(slots_.begin(), slots_.begin() + max_concurrency_,
                              [](const auto& slot) { return slot != nullptr; }));
            instance_.program->copy_checkpoints_ahead(std::max(served, 1U));
        }
    }

    void worker_loop() noexcept {
        std::optional<std::chrono::steady_clock::time_point> last_transient_error;
        bool previous_unit_was_decode = false;
        std::uint64_t decode_credit   = 0; // predicted ns of decode owed (scheduler.h)
        for (;;) {
            {
                std::unique_lock lock(queue_mutex_);
                if (!stopping_ && pending_.empty()) {
                    bool active = materializing_.has_value();
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        active = active || slots_[lane] != nullptr;
                    }
                    if (!active) {
                        queue_cv_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
                    }
                }
                if (stopping_) {
                    lock.unlock();
                    const auto error = std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is shutting down"));
                    std::scoped_lock execution_lock(execution_mutex_);
                    fail_all_locked({error, false});
                    return;
                }
            }

            std::unique_lock execution_lock(execution_mutex_);
            try {
                debug_freeze_point(); // NINFERNO_DEBUG_FREEZE_FILE: a hung executor, for /health
                                      // tests
                debug_device_fault_point(); // NINFERNO_DEBUG_TRAP_FILE: a device-side assert
                set_host_work_class(HostWorkClass::Control);
                HostPhaseMeasurement boundary = begin_host_phase();
                const bool have_pending       = expire_pending_requests();
                (void)progress_context_transaction(have_pending);
                (void)settle_terminal_requests(boundary);
                const auto cancelled_at_boundary = snapshot_cancellations();
                cancel_active_requests(cancelled_at_boundary, boundary);
                apply_device_kv_lease_settlements();
                RoundMembership membership =
                    scheduler_.build_round_membership(slots_, max_concurrency_);
                const bool admission_check_pending =
                    admission_check_pending_.load(std::memory_order_acquire);
                // An open StateImage Fork blocks planning like a resource transaction does. The
                // check stays armed, so admission resumes at the boundary after the Fork settles.
                if (!scheduler_.prefilling()) { next_goes_on_from_prompt_ = false; }
                const bool prompts_open = have_pending && joint_prompts().open;
                if (prompts_open && admission_check_pending &&
                    !instance_.program->has_context_transaction()) {
                    instance_.program->settle_forks_by_copy();
                }
                const bool planning_blocked = instance_.program->has_context_transaction() ||
                                              instance_.program->has_unsettled_state_fork();
                // A request waiting on lease pages keeps them from newcomers, so it cannot wait
                // forever behind a stream of admissions.
                if (!any_lease_parked() &&
                    scheduler_.should_attempt_admission(have_pending, admission_check_pending,
                                                        !membership.empty(),
                                                        previous_unit_was_decode, planning_blocked,
                                                        prompt_joins_round(1), prompts_open) &&
                    consume_admission_check()) {
                    (void)try_admit_one();
                    // One that had nothing to copy is there already: then the next.
                    if (!materializing_ &&
                        admission_check_pending_.load(std::memory_order_acquire) &&
                        have_waiting_requests() && joint_prompts().open) {
                        set_host_work_class(HostWorkClass::Control);
                        finish_engine_phase(boundary, EngineHostPhase::Boundary);
                        continue;
                    }
                    membership = scheduler_.build_round_membership(slots_, max_concurrency_);
                }
                copy_ahead();

                // Cancellation is sampled once for the execution unit. A request arriving while
                // the GPU unit is in flight is observed at the next worker boundary; commit does
                // not reinterpret an already-issued unit with a later atomic read.
                const auto cancelled_at_unit_start = snapshot_cancellations();
                cancel_active_requests(cancelled_at_unit_start, boundary);
                const ControlMembership control_membership =
                    scheduler_.build_control_membership(slots_, max_concurrency_);
                if (!control_membership.empty()) {
                    set_host_work_class(HostWorkClass::Control);
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    run_control_batch(control_membership);
                    previous_unit_was_decode = true;
                    continue;
                }
                membership = scheduler_.build_round_membership(slots_, max_concurrency_);

                bool prefill_runnable = false;
                bool prompt_joins     = false;
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    if (!scheduler_.owns_prefill_lane(lane)) { continue; }
                    if (slots_[lane] == nullptr || !slots_[lane]->is_prefilling()) {
                        throw std::logic_error("prefill owner has no active Engine request");
                    }
                    prefill_runnable = prefill_runnable || !slots_[lane]->capture_pending;
                    if (const auto& begin = slots_[lane]->admitted_begin) {
                        prompt_joins =
                            prompt_joins_round(begin->prompt_tokens - begin->reused_prompt_tokens);
                    }
                }
                // A prompt that holds the prefill alone goes on as it did before there were joint
                // calls.
                if (const JointPrompts joint = joint_prompts(); joint.read && joint.lanes > 1) {
                    // It costs the device nothing, but each keeps its state in turn.
                    prefill_runnable = !instance_.program->has_context_transaction();
                    prompt_joins     = true;
                } else if (joint.copying || (joint.open && prompts_wait_for_another())) {
                    prefill_runnable = false;
                } else if (joint.lanes > 1 && joint.tokens != 0) {
                    prompt_joins = prompt_joins_round(joint.tokens);
                }
                const ExecutionAction action =
                    !membership.empty() && !previous_unit_was_decode && !prefill_runnable &&
                            round_waits_for_copies(prompt_joins)
                        ? ExecutionAction::Wait
                        : scheduler_.choose_execution(
                              !membership.empty(), prefill_runnable, previous_unit_was_decode,
                              scheduler_.concurrent_prefill() ? decode_credit > 0
                                                              : answers_owed_ns_ > 0,
                              prompt_joins);
                if (action == ExecutionAction::Prefill) {
                    set_host_work_class(HostWorkClass::Prefill);
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    const PrefillWork processed = run_prefill_step(cancelled_at_unit_start);
                    if (scheduler_.concurrent_prefill()) {
                        std::uint32_t prefilling = 0;
                        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                            prefilling += scheduler_.owns_prefill_lane(lane) ? 1U : 0U;
                        }
                        decode_credit = fair_decode_credit(
                            prefill_unit_ns(resources_.cost_model(), processed),
                            static_cast<std::uint32_t>(
                                scheduler_.build_round_membership(slots_, max_concurrency_)
                                    .lane_span()
                                    .size()),
                            std::max(prefilling, 1U));
                    }
                    previous_unit_was_decode = false;
                    continue;
                }
                if (action == ExecutionAction::Decode) {
                    set_host_work_class(HostWorkClass::Decode, membership.lane_span());
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    // The round's predicted cost from its lanes' contexts as it starts.
                    std::array<std::uint64_t, kMaximumConcurrency> contexts{};
                    std::size_t lanes = 0;
                    for (const std::uint32_t lane : membership.lane_span()) {
                        const auto& request = slots_[lane];
                        contexts[lanes++] =
                            request == nullptr
                                ? 0
                                : (request->admitted_begin ? request->admitted_begin->prompt_tokens
                                                           : 0U) +
                                      static_cast<std::uint64_t>(request->generated.size());
                    }
                    const std::uint64_t round_ns = std::max<std::uint64_t>(
                        1, decode_round_ns(resources_.cost_model().prefill,
                                           instance_.decode_round_shape,
                                           std::span<const std::uint64_t>(contexts.data(), lanes)));
                    const auto round_started = std::chrono::steady_clock::now();
                    run_decode_round(membership, cancelled_at_unit_start);
                    decode_credit -= std::min(decode_credit, round_ns);
                    const auto took = static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - round_started)
                            .count());
                    answers_owed_ns_ -= std::min(answers_owed_ns_, took);
                    round_waits_since_.reset();
                    previous_unit_was_decode = true;
                    continue;
                }
                set_host_work_class(HostWorkClass::Control);
                finish_engine_phase(boundary, EngineHostPhase::Boundary);
            } catch (...) {
                WorkerFailure failure        = classify_failure(std::current_exception());
                HostPhaseMeasurement cleanup = begin_host_phase();
                const auto now               = std::chrono::steady_clock::now();
                // Contained failures in a row with no decode token committed between them: the
                // Engine is broken rather than one request, and the server restarts.
                const bool contained_streak =
                    failure.contained &&
                    cumulative_stats_.committed_decode_tokens == committed_at_contained_ &&
                    ++contained_streak_ >= kContainedFailureStreak;
                if (failure.contained && !contained_streak) {
                    // One request's defect must not stop the server for every client. The request
                    // that was being admitted gets the failure (a throw left it queued); the
                    // started ones are answered Unavailable (they did nothing wrong, and a retry
                    // runs), the Program and the resource catalog are reset as after a transient
                    // error, and the queue goes on.
                    if (cumulative_stats_.committed_decode_tokens != committed_at_contained_) {
                        contained_streak_ = 1;
                    }
                    committed_at_contained_ = cumulative_stats_.committed_decode_tokens;
                    std::fprintf(stderr,
                                 "ninferno: request failure (%s); the requests in flight are "
                                 "answered 503, the Engine goes on\n",
                                 failure.detail.c_str());
                    if (const std::shared_ptr<Request> subject = std::move(admission_subject_)) {
                        (void)remove_pending_error(subject, failure.error);
                    }
                    ++cumulative_stats_.engine_resets;
                    recover_after_transient_locked(
                        unavailable("a request in flight failed and the Engine was reset (" +
                                    failure.detail + "); retry the request"));
                    try {
                        publish_runtime_stats();
                    } catch (...) {}
                    finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                    previous_unit_was_decode = false;
                    continue;
                }
                if (contained_streak) {
                    std::fprintf(stderr,
                                 "ninferno: %d request failures with no token committed between "
                                 "them; the server restarts\n",
                                 static_cast<int>(kContainedFailureStreak));
                    // Every request in flight and queued is answered as the restart it is (503
                    // with Retry-After), not with the last request's own defect.
                    failure.error = unavailable("request failures in a row (" + failure.detail +
                                                "); the server is restarting");
                }
                if (failure.transient) {
                    const bool repeated = last_transient_error &&
                                          now - *last_transient_error < kTransientCudaErrorWindow;
                    last_transient_error = now;
                    if (!repeated) {
                        std::fprintf(stderr,
                                     "ninferno: transient error (%s); the unit's requests failed, "
                                     "the Engine goes on\n",
                                     failure.detail.c_str());
                        ++cumulative_stats_.engine_resets;
                        recover_after_transient_locked(failure.error);
                        try {
                            publish_runtime_stats();
                        } catch (...) {}
                        finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                        previous_unit_was_decode = false;
                        continue;
                    }
                    std::fprintf(stderr,
                                 "ninferno: a second transient error within %d "
                                 "minutes; the server restarts\n",
                                 static_cast<int>(kTransientCudaErrorWindow.count()));
                    failure.error = unavailable("a second transient error within minutes (" +
                                                failure.detail + "); the server is restarting");
                }
                if (!failure.detail.empty()) {
                    std::fprintf(stderr, "ninferno: the Engine failed: %s\n",
                                 failure.detail.c_str());
                }
                fail_all_locked(failure);
                finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                try {
                    publish_runtime_stats();
                } catch (...) {}
                return;
            }
            // A request waits for the copies of an open transaction: they take a few milliseconds.
            const auto pause =
                std::chrono::microseconds(instance_.program->has_context_transaction() ? 50 : 1000);
            execution_lock.unlock();
            std::unique_lock wait_lock(queue_mutex_);
            queue_cv_.wait_for(wait_lock, pause);
        }
    }

    Instance& instance_;
    DeviceContext& device_;
    const std::uint32_t max_context_;
    const std::uint32_t max_concurrency_;
    const std::uint32_t answer_share_;  // percent of the GPU beside a prompt (EngineOptions)
    std::uint64_t prompt_token_ns_ = 0; // of the last wide prefill unit, as timed
    std::uint64_t answers_owed_ns_ = 0; // decode owed before the prompt's next chunk
    // The last prefill unit as timed, tails aside (no tokens: it read an image), and the start of
    // the first one since the last round.
    std::uint64_t last_unit_tokens_ = 0;
    std::uint64_t last_unit_ns_     = 0;
    std::optional<std::chrono::steady_clock::time_point> round_waits_since_;
    bool joint_prompts_pay_ = false; // as the last short prompt read alone told (joint_prompts_pay)
    const std::size_t max_outstanding_;
    const std::chrono::milliseconds pending_timeout_;
    const bool kv_lease_;
    ResourceManagement resources_;

    mutable std::mutex execution_mutex_;
    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<Request>> pending_;
    std::size_t outstanding_              = 0;
    std::uint64_t next_request_id_        = 1;
    std::uint64_t next_publication_order_ = 1;
    std::array<std::shared_ptr<Request>, kMaximumConcurrency> slots_{};
    std::optional<MaterializingRequest> materializing_;
    // The request at the head of the queue waits for the prompts being read (goes_on_from_prompt).
    bool next_goes_on_from_prompt_ = false;
    // try_admit_one's request under inspection (AdmissionSubject).
    std::shared_ptr<Request> admission_subject_;
    // The contained failures in a row and the committed decode tokens at the last one.
    std::uint32_t contained_streak_         = 0;
    std::uint64_t committed_at_contained_   = 0;
    // Requests that have finished and left their lanes; a preempted request resumes after one.
    std::uint64_t slot_releases_ = 0;
    Scheduling scheduler_;
    // The lane whose last prefill unit ended inside an image (PrefillProgress::holds_vision_handoff).
    std::optional<std::uint32_t> vision_handoff_lane_;
    std::atomic<bool> admission_check_pending_{false};
    std::uint64_t worker_accounted_elapsed_ns_ = 0;
    HostWorkClass current_host_work_class_     = HostWorkClass::Control;
    std::array<std::uint32_t, kMaximumConcurrency> current_decode_lanes_{};
    std::size_t current_decode_lane_count_ = 0;
    RuntimeStats cumulative_stats_;
    RuntimeStats published_stats_;
    bool stopping_ = false;
    bool failed_   = false;
    std::atomic<bool> worker_exited_{false}; // worker_loop returned
    std::thread worker_;
};

} // namespace ninferno::runtime
