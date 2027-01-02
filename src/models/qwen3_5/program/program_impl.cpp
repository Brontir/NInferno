#include "models/common/expert_cache.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/qwen4.h"
#include "models/qwen3_5/program/qwen3_5_execution.h"
#include "models/qwen3_5/program/planning/sequence_bytes.h"
#include "core/device_class.h"
#include "core/debug_poison.h"
#include "core/startup.h"
#include "core/device.h"
#include "core/host_cpu_quota.h"
#include "core/host_memory.h"
#include "ninferno/ops/argmax.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/target_logprobs.h"
#include "ninferno/ops/token_distribution.h"
#include "structured/vocabulary.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

static_assert(std::is_nothrow_move_assignable_v<SpeculativeStats>);

namespace {

std::uint32_t normalized_private_capacity(const ContextCacheOptions& options);

std::uint32_t normalized_private_capacity(const ContextCacheOptions& options) {
    if (!options.max_private_continuations || *options.max_private_continuations == 0) {
        throw std::logic_error("Qwen3.5 context cache private capacity is not normalized");
    }
    return *options.max_private_continuations;
}

} // namespace

ProgramImpl::ProgramImpl(const ModelExecution& model_in, const SequencePlanImpl& plan,
                         DeviceContext& device_in, const StartupObserver& startup_observer,
                         HostTierPins&& host_pins, const RoundTrial& trial)
    : model(model_in), device(device_in), capacity(plan.capacity), kv_capacity(plan.kv_capacity),
      max_concurrency(plan.max_concurrency), context_cache(plan.context_cache),
      continuation_capacity(normalized_private_capacity(plan.context_cache)),
      shared_prefix_capacity(plan.context_cache.max_shared_prefixes.value_or(0)),
      prefill_chunk(plan.prefill_chunk), kv_lease_window(plan.kv_lease_window),
      draft_window(plan.draft_window), own_window(drafter_window(plan)),
      default_draft_depth(plan.default_draft_depth), speculative_backend(plan.speculative_backend),
      kv_storage(plan.kv_storage), kv_rows_int8(plan_kv_rows_int8(plan)),
      proposal_head(plan.proposal_head), draft_width(plan.draft_width),
      watchdog_policy{plan.acceptance_floor, plan.watchdog_window, plan.watchdog_min_rounds},
      shared_trip_floor(plan.shared_trip_floor), copy_window_drafts(plan.ngram_draft_tokens),
      copy_min_match(plan.ngram_min_match), copy_costs(plan.copy_costs),
      side_drafts(plan.side_drafts), sure_chains(plan.sure_chains), keep_chains(plan.keep_chains),
      default_step_down(plan.step_down), speculation_load(plan.load),
      speculation_context_limit(plan.context_limit),
      speculative_batch_limit(plan.speculative_batch_limit), vision_enabled(plan.features.vision),
      use_cuda_graph(plan.use_cuda_graph), causal_scoring(plan.causal_scoring),
      kv_payload_bytes(plan.persistent.kv_payload_bytes),
      graph_allowance_bytes(plan.graph_allowance_bytes), graph_rules(detail::graph_rules(plan)),
      workspace_plan(plan.workspace), weight_walk_mode(plan.weight_walk),
      persistent(plan.persistent.bytes),
      workspace_storage(plan.workspace.capacity, plan.workspace.signals),
      work(DeviceSpan{workspace_storage.base(), plan.workspace.general_capacity,
                      workspace_storage.page()}),
      continuation_states(continuation_capacity), continuation_slots(continuation_capacity),
      shared_prefix_states(shared_prefix_capacity), shared_prefix_slots(shared_prefix_capacity),
      round_host(plan.causal_scoring ? std::nullopt
                                     : std::make_optional<PinnedHostBuffer>(
                                           kRoundHostLogprobsOffset + sizeof(ops::TokenLogprobs))),
      score_logprobs_host(plan.causal_scoring ? std::make_optional<PinnedHostBuffer>(
                                                    kCausalScoreTile * sizeof(float))
                                              : std::nullopt),
      ordinary_host(!plan.causal_scoring ? std::make_optional<PinnedHostBuffer>(
                                               sizeof(qwen3_5::OrdinaryDecodeIngress) +
                                               sizeof(qwen3_5::OrdinaryDecodeEgress))
                                         : std::nullopt),
      mtp_host(plan.speculative_backend == SpeculativeBackend::Mtp
                   ? std::make_optional<PinnedHostBuffer>(sizeof(qwen3_5::MtpDecodeIngress) +
                                                          sizeof(qwen3_5::MtpDecodeEgress))
                   : std::nullopt),
      dflash_host(is_masked_draft_backend(plan.speculative_backend)
                      ? std::make_optional<PinnedHostBuffer>(sizeof(qwen3_5::DFlashDecodeIngress) +
                                                             sizeof(qwen3_5::DFlashDecodeEgress))
                      : std::nullopt),
      context_source_ready_(device_in), context_completion_(device_in),
      speculative_tail_ready_(device_in),
      context_transfer_timers_{CudaEventTimer(device_in, device_in.transfer_stream),
                               CudaEventTimer(device_in, device_in.transfer_stream),
                               CudaEventTimer(device_in, device_in.transfer_stream)} {
    if (&model != plan.model || model.load_options() != plan.features) {
        throw std::invalid_argument("Program model does not match the frozen sequence plan");
    }
    if (workspace_plan.general_capacity == 0 ||
        workspace_plan.vision.has_value() != vision_enabled ||
        causal_scoring != plan.persistent.score_hidden.has_value() ||
        causal_scoring != (workspace_plan.causal_score != 0) ||
        (workspace_plan.vision &&
         workspace_plan.vision->general_capacity_bytes != workspace_plan.general_capacity)) {
        throw std::invalid_argument("Qwen3.5 workspace plan does not match startup features");
    }
    const DeviceSpan backing = persistent.alloc_bytes(plan.persistent.bytes, 256);
    if (!plan.context_cache.max_private_continuations || !plan.context_cache.max_shared_prefixes) {
        throw std::logic_error("Qwen3.5 context cache options are not normalized");
    }
    const std::uint64_t address_capacity64 =
        static_cast<std::uint64_t>(*plan.context_cache.max_private_continuations) +
        *plan.context_cache.max_shared_prefixes;
    if (address_capacity64 == 0 || address_capacity64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Qwen3.5 KV address-space capacity exceeds uint32");
    }
    // One unpublished descriptor is reserved for the single in-flight active-capture snapshot.
    // Published private/shared address spaces remain bounded by P + S; the transaction slot lets a
    // full shared catalog replace one entry without releasing the old checkpoint before the new
    // snapshot has been prepared.
    if (address_capacity64 == std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Qwen3.5 KV transaction address capacity exceeds uint32");
    }
    const auto address_capacity      = static_cast<std::uint32_t>(address_capacity64 + 1U);
    const auto logical_page_capacity = [&](const DeviceKVPagePool& pool) {
        const HostKVPageLayout host_layout = plan_host_kv_page_layout(pool.geometry());
        const std::uint64_t host_pages =
            plan.context_cache.host_kv_capacity_bytes / host_layout.page_stride;
        const std::uint64_t total = static_cast<std::uint64_t>(pool.capacity_pages()) + host_pages;
        if (total > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("Qwen3.5 logical KV page capacity exceeds uint32");
        }
        return static_cast<std::uint32_t>(total);
    };

    decoder = std::make_unique<qwen3_5::DecoderState>(backing, plan.persistent.decoder);
    text_host_kv_page_stride =
        plan_host_kv_page_layout(decoder->text_kv.page_pool().geometry()).page_stride;
    text_kv_pages = std::make_unique<LogicalKVPageStore>(
        decoder->text_kv.page_pool(), logical_page_capacity(decoder->text_kv.page_pool()));
    text_kv_addresses = std::make_unique<KVAddressSpaceStore>(
        *text_kv_pages, decoder->text_kv.execution_tables(), address_capacity,
        decoder->text_kv.execution_tables().logical_page_capacity());
    state_images =
        std::make_unique<qwen3_5::StateImageDevicePool>(backing, plan.persistent.state_images);
    if (const ExpertCache* cache = model.expert_cache();
        cache != nullptr && cache->missed_bytes() > 0 && plan.prefill_chunk_automatic &&
        !causal_scoring) {
        lent_prompt_widths = lent_widths(plan);
        lent_prompt_prices = {.missed_bytes = cache->missed_bytes(),
                              .link_rate    = pcie_copy_bytes_per_s(query_pcie_link(plan.device)),
                              .prompt_rate  = plan.prompt_rate};
    }
    // Qwen4: its per-slot state plane (the PLE convolution history, then the aux row of the
    // token history and the QSA tails; startup.cpp qwen3_5_state_shape), every Qwen4 program.
    if (state_images->history().data != nullptr) {
        const Tensor& plane = state_images->history();
        execution::qwen4_bind_state(
            *qwen4_state, plane, plane.ne[1] - 1,
            static_cast<std::int32_t>(decoder->text_kv.layers()),
            decoder->mtp_kv ? static_cast<std::int32_t>(decoder->mtp_kv->layers()) : 0,
            decoder->text_kv.batch_layer_view(0).block_tables.ne[1]);
        // --host-table disk: the table is read from the artifact a call at a time; the widest
        // call is a prefill chunk or a speculative launch's columns.
        const auto& q4 = static_cast<const detail::Qwen35Execution&>(model).parameters().qwen4;
        if (q4 && q4->ple_file && q4->ple_file_geometry) {
            if (is_masked_draft_backend(speculative_backend)) {
                throw std::invalid_argument(
                    "the engram table read from the disk (--host-table disk) runs MTP or plain "
                    "decode: a DFlash round drafts inside the round, past the host's staging");
            }
            const std::uint32_t verify_columns = speculative_round_columns(plan);
            const std::uint32_t max_columns    = std::max(
                {lent_prompt_widths.empty() ? prefill_chunk : lent_prompt_widths.back().tokens,
                 verify_columns, max_concurrency});
            const std::uint64_t cache_rows =
                q4->ple_file->rows * plan.features.host_table_cache_percent / 100U;
            engram_stage = std::make_unique<execution::Qwen4EngramStage>(
                *q4->ple_file, *q4->ple_file_geometry, q4->ple_hash, max_columns, cache_rows,
                kEngramIoThreads);
            qwen4_state->engram = engram_stage.get();
            std::fprintf(stderr,
                         "[engram] the table is read from %s a call at a time: %llu of its "
                         "%llu rows cached in RAM (%.2f GiB), %u columns staged at most\n",
                         q4->ple_file->path.string().c_str(),
                         static_cast<unsigned long long>(cache_rows),
                         static_cast<unsigned long long>(q4->ple_file->rows),
                         double(engram_stage->cache_bytes()) / double(1ULL << 30), max_columns);
        }
    }
    // Host StateImages and Host KV are pinned: refuse, with the numbers, before pinning more than
    // the host can spare (a pinned-memory overcommit stalls or reboots the host, it does not fail).
    const std::uint64_t host_image_bytes = state_images->host_layout().image_bytes;
    const std::uint64_t pinned_host_bytes =
        host_image_bytes * plan.context_cache.host_state_slots +
        static_cast<std::uint64_t>(plan.context_cache.host_kv_capacity_bytes);
    // The pins the engine measured for this tier (host_pins) are pinned already and out of
    // MemAvailable: the check is of what more this pins itself.
    const std::uint64_t host_state_total = host_image_bytes * plan.context_cache.host_state_slots;
    const auto host_kv_total =
        static_cast<std::uint64_t>(plan.context_cache.host_kv_capacity_bytes);
    if ((host_pins.states && host_state_total == 0) || (host_pins.kv && host_kv_total == 0)) {
        throw std::logic_error("the Host tier's pins are for a tier the plan does not have");
    }
    // The engine pinned what the plan measured; the finalized plan must ask for those sizes.
    if ((host_pins.states && host_pins.states->size() != host_state_total) ||
        (host_pins.kv && host_pins.kv->size() != host_kv_total)) {
        throw std::logic_error(
            "the Host tier's pins do not match the finalized plan: StateImages pinned " +
            std::to_string(host_pins.states ? host_pins.states->size() : 0) + " B, planned " +
            std::to_string(host_state_total) + " B (" +
            std::to_string(plan.context_cache.host_state_slots) + " x " +
            std::to_string(host_image_bytes) + "); Host KV pinned " +
            std::to_string(host_pins.kv ? host_pins.kv->size() : 0) + " B, planned " +
            std::to_string(host_kv_total) + " B");
    }
    const HostTierBytes to_pin{.state_slots =
                                   host_pins.states ? 0 : plan.context_cache.host_state_slots,
                               .states = host_pins.states ? 0 : host_state_total,
                               .kv     = host_pins.kv ? 0 : host_kv_total};
    const std::optional<HostMemory> host_memory = read_host_memory();
    if (host_memory && to_pin.states + to_pin.kv != 0) {
        require_host_tier_fits(to_pin, *host_memory);
    }
    // The room for copies ahead of need, beyond the tier: an image for each request served at once,
    // or as many as the host can spare too.
    const HostTierBytes tier{.states = host_state_total, .kv = host_kv_total};
    std::uint32_t spare_states = std::max(max_concurrency, 2U);
    while (spare_states != 0 && host_memory &&
           !fits_beside_host_tier(host_image_bytes * spare_states, tier,
                                  tier.states + tier.kv - to_pin.states - to_pin.kv,
                                  *host_memory)) {
        --spare_states;
    }
    if (plan.context_cache.host_state_slots != 0) {
        const std::uint64_t host_state_bytes =
            static_cast<std::uint64_t>(state_images->host_layout().image_bytes) *
            plan.context_cache.host_state_slots;
        StartupPhaseScope host_state_phase(startup_observer, StartupPhase::HostStatePin,
                                           StartupProgressUnit::Bytes, host_state_bytes);
        host_state_images = std::make_unique<qwen3_5::HostStatePool>(
            state_images->host_layout(), plan.context_cache.host_state_slots,
            std::move(host_pins.states), spare_states);
        if (host_state_images->spares() != 0) { copy_ahead_stream_.emplace(device_in); }
        for (std::uint32_t copy = 0; copy < host_state_images->spares(); ++copy) {
            copy_ahead_clocks_.push_back(
                {.completion = CudaCompletionEvent(device_in),
                 .timer      = CudaEventTimer(device_in, copy_ahead_stream_->get())});
        }
        host_state_phase.complete(host_state_bytes, host_state_bytes);
    }
    const std::uint64_t logical_state_capacity =
        static_cast<std::uint64_t>(state_images->slot_count()) +
        plan.context_cache.host_state_slots;
    if (logical_state_capacity > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Qwen3.5 logical StateImage capacity exceeds uint32");
    }
    state_images->write_tables_on(device.stream);
    state_store = std::make_unique<StateImageStore>(
        *state_images, host_state_images.get(), static_cast<std::uint32_t>(logical_state_capacity));
    if (const std::optional<unsigned char> poison = debug_poison_byte_for("state")) {
        state_store->enable_debug_poison(*poison, device.stream);
    }
    pressure_private_owner_scratch_.resize(continuation_capacity);
    pressure_shared_owner_scratch_.resize(shared_prefix_capacity);
    pressure_private_drop_scratch_.resize(continuation_capacity);
    const std::size_t pressure_checkpoint_capacity =
        2U + context_cache.max_long_anchors_per_continuation.value_or(0U);
    for (auto& dropped : pressure_private_drop_scratch_) {
        dropped.reserve(pressure_checkpoint_capacity);
    }
    pressure_state_scratch_.reserve(static_cast<std::size_t>(logical_state_capacity));
    if (plan.persistent.replay_records) {
        replay_records.emplace(backing, *plan.persistent.replay_records);
    }
    if (plan.persistent.owed_folds) {
        state_images->leave_folds(backing, *plan.persistent.owed_folds, device.stream);
    }
    // A family whose state images must be replayed to the accepted prefix plans replay records;
    // one whose speculative rows leave nothing to undo (rings: rejected rows are never visible)
    // plans none.
    if (replay_records.has_value() && speculative_backend == SpeculativeBackend::None) {
        throw std::logic_error("ReplaySSM records do not match the sequence plan");
    }
    if (plan.persistent.dflash) {
        // A drafter without sliding layers keeps no lane-local state (its full layers page).
        CyclicKVCache* local = state_images->dflash_local();
        if (local == nullptr && !plan.persistent.dflash->full) {
            throw std::logic_error("DFlash state has neither local rings nor full-layer pages");
        }
        dflash.emplace(backing, *plan.persistent.dflash, local);
    }
    if (dflash.has_value() != plan.features.masked_draft()) {
        throw std::logic_error("DFlash state does not match the frozen sequence plan");
    }
    if (qwen3_5::PagedKVCache* backend = backend_kv_cache()) {
        backend_host_kv_page_stride =
            plan_host_kv_page_layout(backend->page_pool().geometry()).page_stride;
        backend_kv_pages = std::make_unique<LogicalKVPageStore>(
            backend->page_pool(), logical_page_capacity(backend->page_pool()));
        backend_kv_addresses = std::make_unique<KVAddressSpaceStore>(
            *backend_kv_pages, backend->execution_tables(), address_capacity,
            backend->execution_tables().logical_page_capacity());
    }
    pressure_text_page_scratch_.resize(text_kv_pages->capacity());
    pressure_text_selected_pages_.reserve(text_kv_pages->capacity());
    if (backend_kv_pages) {
        pressure_backend_page_scratch_.resize(backend_kv_pages->capacity());
        pressure_backend_selected_pages_.reserve(backend_kv_pages->capacity());
    }
    if (plan.context_cache.host_kv_capacity_bytes != 0) {
        std::vector<HostKVPageLayout> layouts;
        layouts.push_back(plan_host_kv_page_layout(decoder->text_kv.page_pool().geometry()));
        if (const qwen3_5::PagedKVCache* backend = backend_kv_cache()) {
            HostKVPageLayout backend_layout =
                plan_host_kv_page_layout(backend->page_pool().geometry());
            if (backend_layout != layouts.front()) { layouts.push_back(std::move(backend_layout)); }
        }
        StartupPhaseScope host_kv_phase(
            startup_observer, StartupPhase::HostKvPin, StartupProgressUnit::Bytes,
            static_cast<std::uint64_t>(plan.context_cache.host_kv_capacity_bytes));
        host_kv_arena = std::make_unique<HostKVArena>(
            plan.context_cache.host_kv_capacity_bytes,
            std::span<const HostKVPageLayout>(layouts.data(), layouts.size()),
            std::move(host_pins.kv));
        host_kv_phase.complete(
            static_cast<std::uint64_t>(plan.context_cache.host_kv_capacity_bytes),
            static_cast<std::uint64_t>(plan.context_cache.host_kv_capacity_bytes));
        std::size_t minimum_stride = layouts.front().page_stride;
        for (const HostKVPageLayout& layout : layouts) {
            minimum_stride = std::min(minimum_stride, layout.page_stride);
        }
        const std::size_t extent_capacity =
            plan.context_cache.host_kv_capacity_bytes / minimum_stride;
        if (extent_capacity > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("Qwen3.5 Host KV extent capacity exceeds uint32");
        }
        if (extent_capacity != 0) {
            host_kv_extents = std::make_unique<HostKVExtentStore>(
                *host_kv_arena, static_cast<std::uint32_t>(extent_capacity));
        }
    }

    io = qwen3_5::RoundState(backing, plan.persistent.round);
    if (io.mtp.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("round-state MTP extension does not match the sequence plan");
    }
    if (io.mtp_decode.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("MTP decode frame does not match the sequence plan");
    }
    if (io.ordinary.has_value() != !causal_scoring) {
        throw std::logic_error("ordinary decode frame does not match the sequence plan");
    }
    if (io.dflash_prefill.has_value() != is_masked_draft_backend(speculative_backend)) {
        throw std::logic_error("DFlash prefill scratch does not match the sequence plan");
    }
    if (io.dflash_decode.has_value() != is_masked_draft_backend(speculative_backend)) {
        throw std::logic_error("DFlash decode frame does not match the sequence plan");
    }
    if (plan.launch_windows.empty() != (speculative_backend == SpeculativeBackend::None) ||
        plan.launch_window_shapes.size() != plan.launch_windows.size() ||
        (!plan.launch_windows.empty() &&
         *std::max_element(plan.launch_windows.begin(), plan.launch_windows.end()) !=
             widest_window(plan))) {
        throw std::logic_error("speculative launch windows do not match the sequence plan");
    }
    launch_windows.reserve(plan.launch_windows.size());
    for (std::size_t w = 0; w < plan.launch_windows.size(); ++w) {
        const LaunchWindowShape& shape = plan.launch_window_shapes[w];
        const std::uint32_t drafts     = plan.launch_windows[w];
        if (shape.drafts != drafts || shape.sides >= drafts) {
            throw std::logic_error("a launch window's shape does not match the sequence plan");
        }
        LaunchWindow& window = launch_windows.emplace_back();
        window.drafts        = drafts;
        window.sides         = shape.sides;
        window.depth         = launch_window_depth(plan.launch_window_shapes, w);
        window.append        = window.depth + 1U;
        if (shape.copies) {
            if (w == 0 || drafts > copy_window_drafts) {
                throw std::logic_error("a copy window does not match the sequence plan");
            }
            window.copy   = true;
            window.alone  = shape.alone;
            if (shape.alone) { window.depth = 1U; }
            window.append = drafts + 1U;
        }
        window.min_batch = shape.min_batch;
        window.rows      = shape.rows;
        window.batches   = plan.launch_window_batches.at(w);
        window.graph_bytes =
            w < plan.launch_window_graph_bytes.size() ? plan.launch_window_graph_bytes[w] : 0;
        // Its frame and records hold as many rows as its widest launch has.
        const auto rows = static_cast<std::uint32_t>(std::max(std::bit_width(window.batches), 1));
        if (io.mtp_decode) {
            window.mtp = io.mtp_decode->laid_out(
                rows, drafts, deepest_chain(sure_chains, window.depth, window.alone, rows));
        }
        if (io.dflash_decode) {
            window.dflash = io.dflash_decode->laid_out(
                rows, drafts, shape.alone ? 0U : window_chain(shape), window.append);
            window.dflash->pending_features =
                dflash->pending_features.slice(1, 0, static_cast<std::int32_t>(drafts) + 1);
        }
        if (replay_records) {
            window.records     = replay_records->laid_out(static_cast<std::int32_t>(rows),
                                                          static_cast<std::int32_t>(drafts) + 1);
            window.family_fold = model.replay_fold(*window.records, state_images->linear());
            if (!window.family_fold) {
                window.fold.emplace(*window.records, state_images->linear().all_layers_view());
            }
        }
    }
    prefill_hidden = plan.persistent.prefill_hidden.bind(backing);
    if (const auto& ahead = plan.persistent.prefill_ahead) {
        prefill_ahead.emplace();
        prefill_ahead->hidden = ahead->hidden.bind(backing);
        if (ahead->recurrent) { prefill_ahead->recurrent.emplace(backing, *ahead->recurrent); }
        if (ahead->history) { prefill_ahead->history = ahead->history->bind(backing); }
        if (ahead->features) { prefill_ahead->features = ahead->features->bind(backing); }
    }
    constexpr std::size_t kSmallState = std::size_t{1} << 20; // a family without one: a hidden
    prompt_states_on_host = plan.persistent.state_images.host.image_bytes > kSmallState &&
                            context_cache.device_state_slots.value_or(0) < max_concurrency;
    if (plan.persistent.score_hidden) {
        score_hidden = plan.persistent.score_hidden->bind(backing);
    }
    if (plan.persistent.token_counts) {
        token_counts = plan.persistent.token_counts->bind(backing);
    }
    if (plan.persistent.sampling_config) {
        sampling_config = plan.persistent.sampling_config->bind(backing);
    }
    if (plan.persistent.logit_bias) { logit_bias_table = plan.persistent.logit_bias->bind(backing); }
    active_continuations.fill(continuation_capacity);
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) { lane_epochs[lane] = 1; }
    for (std::uint32_t index = 0; index < continuation_capacity; ++index) {
        SequenceState& sequence = continuation_states[index];
        sequence.ledger.reserve(static_cast<std::size_t>(capacity) + 1ULL);
        sequence.prefix_identity.reserve(static_cast<std::size_t>(capacity) + 1ULL);
        sequence.prefix_digests.reserve(static_cast<std::size_t>(capacity) + 1ULL);
        sequence.long_anchors.reserve(context_cache.max_long_anchors_per_continuation.value_or(0));
        // One retained shared resume source can coexist with every fixed per-request candidate.
        sequence.shared_prefix_references.reserve(8U);
    }
    materialization_ledger_.reserve(static_cast<std::size_t>(capacity) + 1ULL);
    materialization_identity_.reserve(static_cast<std::size_t>(capacity) + 1ULL);
    materialization_prefix_digests_.reserve(static_cast<std::size_t>(capacity) + 1ULL);

    set_device_i32(io.text_kv_table_row, 0);
    if (!causal_scoring) { set_device_i32(io.backend_kv_table_row, 0); }

    // A prompt whose kernels are only recorded (the start's) reads its token before any was
    // written.
    if (round_host) { std::memset(round_host->data(), 0, round_host->size()); }
    host_tokens = round_host ? static_cast<TokenId*>(round_host->data()) : nullptr;
    host_token_logprobs =
        round_host ? reinterpret_cast<ops::TokenLogprobs*>(static_cast<unsigned char*>(
                                                               round_host->data()) +
                                                           kRoundHostLogprobsOffset)
                   : nullptr;
    if (!causal_scoring) {
        const auto domain = static_cast<std::uint32_t>(model.traits().public_tokens);
        token_masks = std::make_unique<runtime::TokenMaskStaging>(
            max_concurrency, draft_window + 1U, structured::mask_words_for(domain));
    }
    if (ordinary_host) {
        ordinary_host_ingress = static_cast<qwen3_5::OrdinaryDecodeIngress*>(ordinary_host->data());
        ordinary_host_egress  = reinterpret_cast<qwen3_5::OrdinaryDecodeEgress*>(
            static_cast<unsigned char*>(ordinary_host->data()) +
            sizeof(qwen3_5::OrdinaryDecodeIngress));
        *ordinary_host_ingress = {};
        *ordinary_host_egress  = {};
        // The settings are validated in every generation engine. A CUDA Graph engine paces its
        // rounds; it runs several steps per round only where rows past a stop leave nothing to
        // undo (each step is one graph launch) and never in a speculative engine, whose rounds
        // only choose how the host waits.
        uncommitted_row_limit  = model.uncommitted_row_limit(plan);
        const bool speculative = speculative_backend != SpeculativeBackend::None;
        const bool runs_ahead  = !speculative && uncommitted_row_limit > 0;
        // The CPU quota and the logical cores are machine facts read once per process
        // (host_cpu_quota.h); both enter the decision fingerprint's host facts.
        static const HostCpuQuota cpu_quota = read_host_cpu_quota();
        static const bool quota_limits      = cpu_quota.limits_run_ahead(usable_logical_cores());
        const RoundPacing pacing(
            plan.decode_pacing.steps, plan.decode_pacing.wait, qwen3_5::kMaximumOrdinaryDecodeSteps,
            runs_ahead ? std::min(qwen3_5::kMaximumOrdinaryDecodeSteps, uncommitted_row_limit + 1U)
                       : 1U,
            quota_limits);
        const bool paced = use_cuda_graph;
        if (paced) {
            round_pacing = pacing;
            round_timer.emplace(device, device.stream, /*blocking_stop=*/true);
        }
        decode_pacing =
            DecodePacingFacts{.steps_per_round        = paced ? pacing.steps() : 1U,
                              .verify_tokens_per_lane = speculative ? own_window + 1U : 1U,
                              .cpu_quota_us           = cpu_quota.quota_us,
                              .cpu_period_us          = cpu_quota.period_us};
        // A step count this engine cannot run is reported once per process.
        const std::optional<std::uint32_t> fixed = pacing.fixed_steps();
        if (fixed && *fixed > 1 && (!paced || !runs_ahead)) {
            const char* reason = "this model's recurrent state cannot run ahead";
            if (speculative) { reason = "a speculative engine does not run ahead"; }
            if (!use_cuda_graph) { reason = "CUDA graphs are off"; }
            static std::once_flag reported;
            std::call_once(reported, [&] {
                std::fprintf(stderr,
                             "--decode-steps %u is ignored: %s; ordinary decode runs one step "
                             "per round\n",
                             *fixed, reason);
            });
        }
    }
    if (mtp_host) {
        mtp_host_ingress = static_cast<qwen3_5::MtpDecodeIngress*>(mtp_host->data());
        mtp_host_egress  = reinterpret_cast<qwen3_5::MtpDecodeEgress*>(
            static_cast<unsigned char*>(mtp_host->data()) + sizeof(qwen3_5::MtpDecodeIngress));
        *mtp_host_ingress = {};
        *mtp_host_egress  = {};
    }
    if (dflash_host) {
        dflash_host_ingress = static_cast<qwen3_5::DFlashDecodeIngress*>(dflash_host->data());
        dflash_host_egress  = reinterpret_cast<qwen3_5::DFlashDecodeEgress*>(
            static_cast<unsigned char*>(dflash_host->data()) +
            sizeof(qwen3_5::DFlashDecodeIngress));
        *dflash_host_ingress = {};
        *dflash_host_egress  = {};
    }
    CUDA_CHECK(cudaMemsetAsync(io.rope_delta.data, 0, io.rope_delta.bytes(), device.stream));
    if (io.mtp) {
        CUDA_CHECK(
            cudaMemsetAsync(io.mtp->position.data, 0, io.mtp->position.bytes(), device.stream));
    }
    // Zero between the calls of ops::draft_choices.
    for (const Tensor* arrived :
         {io.mtp_decode ? &io.mtp_decode->choices_arrived : nullptr,
          io.dflash_decode ? &io.dflash_decode->choices_arrived : nullptr}) {
        if (arrived == nullptr || arrived->data == nullptr) { continue; }
        CUDA_CHECK(cudaMemsetAsync(arrived->data, 0, arrived->bytes(), device.stream));
    }
    if (!causal_scoring) {
        CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
        CUDA_CHECK(
            cudaMemsetAsync(sampling_config.data, 0, sampling_config.bytes(), device.stream));
    }
    device.synchronize();
    if (use_cuda_graph) {
        StartupPhaseScope graph_phase(startup_observer, StartupPhase::CudaGraphPrepare);
        prepare_graphs(trial);
        graph_phase.complete();
    }
    work.reset();
    work.reset_peak();
    workspace_logical_peak_bytes = 0;
}

ProgramImpl::~ProgramImpl() noexcept {
    if (copy_ahead_stream_) { (void)cudaStreamSynchronize(copy_ahead_stream_->get()); }
    if (device.transfer_stream != nullptr) { (void)cudaStreamSynchronize(device.transfer_stream); }
    if (device.stream != nullptr) { (void)cudaStreamSynchronize(device.stream); }
}

std::vector<float> ProgramImpl::causal_score(PreparedPromptData&& prompt,
                                             std::uint32_t first_target,
                                             const ScoreDetailRequest& request,
                                             ScoreDetail& detail) {
    if (!causal_scoring || !score_hidden || !score_logprobs_host ||
        workspace_plan.causal_score == 0) {
        throw std::logic_error("Program was not constructed for causal scoring");
    }
    if (speculative_backend != SpeculativeBackend::None || vision_enabled || use_cuda_graph ||
        context_cache.enabled) {
        throw std::logic_error("causal scoring Program has generation-only startup features");
    }
    const std::size_t token_count_size = prompt.token_ids.size();
    if (token_count_size < 2 || token_count_size > capacity) {
        throw std::invalid_argument("causal score token count must be in [2,capacity]");
    }
    if (first_target == 0 || first_target >= token_count_size) {
        throw std::invalid_argument("causal score first_target is outside the token window");
    }
    if (prompt.has_media()) {
        throw std::invalid_argument("causal scoring accepts text tokens only");
    }

    const auto token_count                     = static_cast<std::uint32_t>(token_count_size);
    const std::uint32_t predictor_count        = token_count - 1U;
    const std::uint32_t scored_predictor_begin = first_target - 1U;
    const std::uint32_t entitlement            = paged_kv_pages(predictor_count);
    if (entitlement == 0) { throw std::logic_error("causal score has no KV entitlement"); }

    std::optional<StateImageHandle> state;
    std::optional<KVAddressSpaceHandle> address;
    const auto cleanup = [&] {
        bool released = true;
        if (address) {
            if (text_kv_addresses->active(*address)) { text_kv_addresses->deactivate(*address); }
            released = text_kv_addresses->release(*address) && released;
            address.reset();
        }
        if (state) {
            released = state_store->release(*state) && released;
            state.reset();
        }
        if (!released) { throw std::logic_error("causal score resources could not be released"); }
    };

    std::vector<float> output;
    output.reserve(token_count_size - first_target);
    const std::size_t top_k   = request.top_k;
    const std::size_t given_k = request.given_k;
    if (top_k > static_cast<std::size_t>(ops::kTokenTopkMax) ||
        given_k > static_cast<std::size_t>(ops::kTokenTopkMax) ||
        request.given_ids.size() != (token_count_size - first_target) * given_k) {
        throw std::invalid_argument("causal score detail request has an invalid shape");
    }
    detail.top_ids.clear();
    detail.top_logprobs.clear();
    detail.given_logprobs.clear();
    std::vector<TokenId> staged_targets;
    staged_targets.reserve(kCausalScoreTile);
    std::uint32_t staged_columns = 0;

    try {
        state = state_store->reserve_reset(entitlement, device.stream);
        if (!state) { throw std::bad_alloc(); }
        address = text_kv_addresses->create_active(entitlement, 0, device.stream);
        if (!address) { throw std::bad_alloc(); }
        if (text_kv_addresses->bound_row(*address) != 0) {
            throw std::logic_error("causal score did not bind the unique Main KV row");
        }
        text_kv_addresses->ensure_mapped_to_tokens(*address, predictor_count, device.stream);

        const std::int32_t state_slot = state_store->physical_slot(*state);
        const auto flush              = [&] {
            if (staged_columns == 0) { return; }
            if (staged_columns != staged_targets.size() || staged_columns > kCausalScoreTile) {
                throw std::logic_error("causal score staging has an invalid shape");
            }
            work.reset();
            mark_workspace_usage(workspace_plan.causal_score);
            const auto columns = static_cast<std::int32_t>(staged_columns);
            Tensor logits      = work.alloc(DType::BF16, {model.traits().output_rows, columns});
            Tensor target_ids = work.alloc(DType::I32, {columns});
            Tensor logprobs   = work.alloc(DType::FP32, {columns});
            Tensor hidden     = score_hidden->slice(1, 0, columns);
            model.output_logits(hidden, logits, work, device.stream);
            CUDA_CHECK(cudaMemcpyAsync(target_ids.data, staged_targets.data(), target_ids.bytes(),
                                                    cudaMemcpyHostToDevice, device.stream));
            // The given-id route emits the target too, after uploading
            // this tile's reference ids. Keep one normalization pass.
            if (given_k == 0) {
                ops::target_logprobs(logits, target_ids, model.traits().public_tokens, logprobs,
                                     device.stream);
            }
            // The distribution detail (ScoreDetailRequest): this tile's columns are targets
            // output.size() .. + columns.
            const auto read_back = [&](const Tensor& t, auto& into, std::size_t count) {
                const std::size_t at = into.size();
                into.resize(at + count);
                CUDA_CHECK(cudaMemcpyAsync(into.data() + at, t.data, count * sizeof(into[0]),
                                           cudaMemcpyDeviceToHost, device.stream));
            };
            if (top_k > 0) {
                const auto k = static_cast<std::int32_t>(top_k);
                Tensor ids   = work.alloc(DType::I32, {k, columns});
                Tensor lps   = work.alloc(DType::FP32, {k, columns});
                ops::logprob_topk(logits, model.traits().public_tokens, ids, lps, device.stream);
                read_back(ids, detail.top_ids, top_k * staged_columns);
                read_back(lps, detail.top_logprobs, top_k * staged_columns);
            }
            if (given_k > 0) {
                const auto k = static_cast<std::int32_t>(given_k);
                Tensor ids   = work.alloc(DType::I32, {k, columns});
                Tensor lps   = work.alloc(DType::FP32, {k, columns});
                CUDA_CHECK(cudaMemcpyAsync(ids.data,
                                           request.given_ids.data() + output.size() * given_k,
                                           ids.bytes(), cudaMemcpyHostToDevice, device.stream));
                ops::target_logprobs(logits, target_ids, model.traits().public_tokens, logprobs,
                                     ids, lps, device.stream);
                read_back(lps, detail.given_logprobs, given_k * staged_columns);
            }
            CUDA_CHECK(cudaMemcpyAsync(score_logprobs_host->data(), logprobs.data, logprobs.bytes(),
                                                    cudaMemcpyDeviceToHost, device.stream));
            // Diagnostic (NINFERNO_SCORE_LOGITS=<file>): append each scored column's logits over
            // the public token domain as FP32, for distribution-level comparison (KL, top-1)
            // against an external reference. They are the BF16 logits the log probabilities were
            // computed from, widened exactly; no workspace is added.
            if (const char* logits_path = std::getenv("NINFERNO_SCORE_LOGITS");
                logits_path != nullptr && *logits_path) {
                const auto rows   = static_cast<std::size_t>(logits.ne[0]);
                const auto usable = std::min<std::size_t>(
                    rows, static_cast<std::size_t>(model.traits().public_tokens));
                std::vector<std::uint16_t> words(rows * staged_columns);
                CUDA_CHECK(cudaMemcpyAsync(words.data(), logits.data,
                                           words.size() * sizeof(std::uint16_t),
                                           cudaMemcpyDeviceToHost, device.stream));
                device.synchronize();
                std::vector<float> values(usable * staged_columns);
                for (std::size_t column = 0; column < staged_columns; ++column) {
                    for (std::size_t row = 0; row < usable; ++row) {
                        const std::uint32_t bits =
                            static_cast<std::uint32_t>(words[column * rows + row]) << 16;
                        std::memcpy(&values[column * usable + row], &bits, sizeof(float));
                    }
                }
                std::ofstream dump(logits_path, std::ios::binary | std::ios::app);
                dump.write(reinterpret_cast<const char*>(values.data()),
                           static_cast<std::streamsize>(values.size() * sizeof(float)));
            }
            // Diagnostic (NINFERNO_SCORE_ARGMAX=<file>): append each scored column's argmax id, for
            // top-1 agreement against an external reference. target_ids is free once the log
            // probabilities are computed, so the ids reuse it; no workspace is added.
            if (const char* argmax_path = std::getenv("NINFERNO_SCORE_ARGMAX");
                argmax_path != nullptr && *argmax_path) {
                ops::argmax(logits, target_ids, model.traits().public_tokens, device.stream);
                std::vector<std::int32_t> ids(staged_columns);
                CUDA_CHECK(cudaMemcpyAsync(ids.data(), target_ids.data,
                                           ids.size() * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToHost, device.stream));
                device.synchronize();
                std::ofstream dump(argmax_path, std::ios::binary | std::ios::app);
                dump.write(reinterpret_cast<const char*>(ids.data()),
                           static_cast<std::streamsize>(ids.size() * sizeof(std::int32_t)));
            }
            device.synchronize();
            const auto* host = static_cast<const float*>(score_logprobs_host->data());
            output.insert(output.end(), host, host + staged_columns);
            staged_targets.clear();
            staged_columns = 0;
            work.reset();
        };

        std::uint32_t cursor = 0;
        while (cursor < predictor_count) {
            const std::uint32_t nominal =
                request.step_tokens == 0 ? model.prefill_call_tokens(prefill_chunk, cursor,
                                                                     predictor_count)
                : cursor < scored_predictor_begin
                    ? model.prefill_call_tokens(prefill_chunk, cursor, scored_predictor_begin)
                    : std::min(request.step_tokens, predictor_count - cursor);
            execution::PrefillContext schedule_state{
                {device, model, work, *state_images, nullptr, io, prefill_hidden, prefill_chunk,
                 capacity, proposal_head, draft_width, &speculation_load, qwen4_state.get()},
                decoder->text_kv.execution_view(text_kv_addresses->execution_row(*address)),
                {},
                decoder->text_kv,
                nullptr,
                nullptr,
                cursor,
                nullptr,
                nullptr,
                state_slot,
                state_slot};
            mark_workspace_usage(workspace_plan.text_prefill);
            // Targets scored a decode step's or a round's tokens per call take that call's
            // routes (the speed profile, the release's ranking among them), not a prefill
            // chunk's of the same width.
            const ops::ScopedSpeedRoutesOnly as_decode(request.step_tokens != 0 &&
                                                       cursor >= scored_predictor_begin);
            const execution::PrefillChunkResult result =
                model.prefill_text_chunk(schedule_state, std::span<const TokenId>(prompt.token_ids),
                                         nominal, std::nullopt, false);
            if (result.finalized || result.processed_tokens == 0 ||
                result.processed_tokens > nominal) {
                throw std::logic_error("causal score Prefill made invalid progress");
            }
            const std::uint32_t chunk_begin = cursor;
            cursor += result.processed_tokens;
            text_kv_addresses->commit_frontier(*address, cursor);

            std::uint32_t selected = std::max(chunk_begin, scored_predictor_begin);
            while (selected < cursor) {
                const std::uint32_t available = cursor - selected;
                const std::uint32_t room      = kCausalScoreTile - staged_columns;
                const std::uint32_t count     = std::min(available, room);
                Tensor source =
                    prefill_hidden.slice(1, static_cast<std::int32_t>(selected - chunk_begin),
                                         static_cast<std::int32_t>(count));
                Tensor destination = score_hidden->slice(
                    1, static_cast<std::int32_t>(staged_columns), static_cast<std::int32_t>(count));
                CUDA_CHECK(cudaMemcpyAsync(destination.data, source.data, source.bytes(),
                                           cudaMemcpyDeviceToDevice, device.stream));
                for (std::uint32_t column = 0; column < count; ++column) {
                    staged_targets.push_back(prompt.token_ids[selected + column + 1U]);
                }
                selected += count;
                staged_columns += count;
                if (staged_columns == kCausalScoreTile) { flush(); }
            }
        }
        flush();
        if (output.size() != token_count_size - first_target) {
            throw std::logic_error("causal score produced the wrong number of logprobs");
        }
        cleanup();
        return output;
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        try {
            cleanup();
        } catch (...) {}
        throw;
    }
}

void ProgramImpl::order_transfers(cudaStream_t stream) {
    context_source_ready_.record(device.stream);
    context_source_ready_.wait(stream);
}

void ProgramImpl::start_context_transfer_timer(runtime::ContextResourceClass resource) {
    order_transfers();
    context_transfer_timers_[context_resource_index(resource)].start();
}

void ProgramImpl::stop_context_transfer_timer(runtime::ContextResourceClass resource) {
    context_transfer_timers_[context_resource_index(resource)].record_stop();
}

runtime::ContextTransferObservation ProgramImpl::context_transfer_observation(
    runtime::ContextResourceClass resource, runtime::ContextTransferDirection direction,
    TransferWork work, std::uint32_t page_count, std::uint64_t state_images) const {
    const double elapsed_ns =
        static_cast<double>(
            context_transfer_timers_[context_resource_index(resource)].elapsed_ms()) *
        1'000'000.0;
    const std::uint64_t measured_ns =
        elapsed_ns >= static_cast<double>(std::numeric_limits<std::uint64_t>::max())
            ? std::numeric_limits<std::uint64_t>::max()
            : std::max<std::uint64_t>(1, static_cast<std::uint64_t>(elapsed_ns + 0.5));
    return runtime::ContextTransferObservation{
        .resource  = resource,
        .direction = direction,
        .units =
            resource == runtime::ContextResourceClass::State ? state_images : work.payload_bytes,
        .page_count = page_count,
        .work       = work,
        .elapsed_ns = measured_ns,
    };
}

MemorySummary ProgramImpl::memory_summary() const noexcept {
    MemorySummary out;
    out.device          = device.device;
    out.max_context     = capacity;
    out.kv_capacity     = kv_capacity;
    out.kv_cache        = kv_storage;
    out.kv_rows_int8          = kv_rows_int8;
    const std::size_t weights = model.traits().weight_bytes;
    out.weights               = ArenaMemorySummary{weights, weights, weights};
    out.sequence =
        ArenaMemorySummary{persistent.capacity(), persistent.used(), persistent.peak_used()};
    std::size_t active_handoff_bytes = 0;
    for (const RequestControl& request : requests) {
        if (request.prefill && request.prefill->vision) {
            active_handoff_bytes =
                std::max(active_handoff_bytes, request.prefill->vision->active_handoff_bytes());
        }
    }
    std::size_t active_workspace_bytes = work.used();
    if (workspace_plan.vision && active_handoff_bytes != 0) {
        active_workspace_bytes =
            std::max(active_workspace_bytes,
                     workspace_plan.vision->handoff_offset_bytes + active_handoff_bytes);
    }
    out.workspace = ArenaMemorySummary{workspace_storage.capacity(), active_workspace_bytes,
                                       std::max(work.peak_used(), workspace_logical_peak_bytes)};
    if (workspace_plan.vision) {
        out.vision_workspace = VisionWorkspaceMemorySummary{
            .aggregate_prompt_tokens = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(capacity, kMaximumPromptVisionTokens)),
            .max_item_tokens        = workspace_plan.vision->max_merged_tokens,
            .general_capacity_bytes = workspace_plan.vision->general_capacity_bytes,
            .encode_peak_bytes      = workspace_plan.vision->encode_peak_bytes,
            .handoff_offset_bytes   = workspace_plan.vision->handoff_offset_bytes,
            .handoff_capacity_bytes = workspace_plan.vision->handoff_capacity_bytes,
            .handoff_active_bytes   = active_handoff_bytes,
            .handoff_peak_bytes     = vision_handoff_peak_bytes,
        };
    }
    out.workspace_logical_peak_bytes = workspace_logical_peak_bytes;
    out.cuda_graph_allowance_bytes   = graph_allowance_bytes;
    out.cuda_graphs                  = graph_shapes;
    out.cuda_graphs_planned          = graph_shapes_planned;
    out.sure_chains                  = sure_chains;
    for (const LaunchWindow& window : launch_windows) {
        // The first and last batch its graphs cover (0 and 0: none).
        std::uint32_t first = 0;
        std::uint32_t last  = 0;
        for (std::uint32_t batch = 1; batch <= speculative_batch_limit; ++batch) {
            if (!window_runs_batch(window.batches, batch)) { continue; }
            first = first == 0 ? batch : first;
            last  = batch;
            if (window.sides != 0 && !window.copy) {
                out.side_drafts.push_back(
                    {.draft_tokens = window_chain(window), .rows = batch, .columns = window.sides});
            }
        }
        const std::uint32_t drafts = window.copy ? window.drafts : window_chain(window);
        out.speculative_graph_windows.push_back({.draft_tokens    = drafts,
                                                 .first_batch     = first,
                                                 .last_batch      = last,
                                                 .allowance_bytes = window.graph_bytes});
    }
    out.prefill_chunk                = prefill_chunk;
    if (const ExpertCache* cache = model.expert_cache(); !lent_prompt_widths.empty()) {
        const LentWidth* wide  = lent_width(lent_prompt_widths, lent_prompt_prices,
                                            cache->lendable_bytes(), prefill_chunk, capacity);
        out.lent_prompt_tokens = wide != nullptr ? wide->tokens : 0;
    }
    out.kv_payload_bytes             = kv_payload_bytes;
    if (host_state_images) {
        out.host_state_capacity_slots = host_state_images->capacity();
        out.host_state_occupied_slots = host_state_images->occupied();
    }
    if (host_kv_arena) {
        out.host_kv_capacity_bytes = host_kv_arena->capacity_bytes();
        out.host_kv_occupied_bytes = host_kv_arena->occupied_bytes();
    }
    return out;
}

void ProgramImpl::reset_memory_peaks() noexcept {
    persistent.reset_peak();
    work.reset_peak();
    std::size_t active_handoff_bytes = 0;
    for (const RequestControl& request : requests) {
        if (request.prefill && request.prefill->vision) {
            active_handoff_bytes =
                std::max(active_handoff_bytes, request.prefill->vision->active_handoff_bytes());
        }
    }
    vision_handoff_peak_bytes    = active_handoff_bytes;
    workspace_logical_peak_bytes = work.used();
    if (workspace_plan.vision && active_handoff_bytes != 0) {
        workspace_logical_peak_bytes =
            std::max(workspace_logical_peak_bytes,
                     workspace_plan.vision->handoff_offset_bytes + active_handoff_bytes);
    }
}

} // namespace ninferno::models::qwen3_5::detail
