#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "ninferno/ops/prefill_routes.h"
#include "core/nvtx.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

namespace {

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label);

template <class Prepare>
void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device,
                              Prepare&& prepare);

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label) {
    if (profiles.empty() || profiles.front().min != 0 || profiles.back().max != max_frontier) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage has invalid endpoints");
    }
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (profiles[i].min > profiles[i].max ||
            (i != 0 && profiles[i].min != profiles[i - 1].max + 1)) {
            throw std::logic_error(std::string(label) + " CUDA Graph coverage has a gap");
        }
    }
}

template <class Prepare>
void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device,
                              Prepare&& prepare) {
    if (family.profiles.empty()) {
        throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
    }

    // Classes handed to profiles whose planned class CUDA rejects, past every planned one.
    std::uint32_t next_class = 0;
    for (const DecodeGraphProfile& profile : family.profiles) {
        next_class = std::max(next_class, profile.topology_class + 1U);
    }
    for (const DecodeGraphTopology& topology : family.topologies) {
        next_class = std::max(next_class, topology.topology_class + 1U);
    }
    // (planned class, the class a rejected profile of it moved to).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> moved;
    // The rejected profiles, told in one line after the loop (a line each flooded a Qwen4 start
    // with twenty), the first named.
    std::size_t mismatched = 0;
    std::size_t split_off  = 0;
    std::string first_mismatch;
    // Served correctly, at the cost of the split-off executables' memory and instantiation; the
    // plan merged kernel routes CUDA cannot update across and should be fixed.
    const auto report_mismatches = [&] {
        if (mismatched == 0) { return; }
        std::fprintf(stderr,
                     "warning: %s CUDA Graph: %zu of %zu profiles do not match their planned "
                     "topology class (first %s); %zu split-off executable(s) serve them\n",
                     label, mismatched, family.profiles.size(), first_mismatch.c_str(), split_off);
    };
    const auto topology_of = [&](std::uint32_t topology_class) -> DecodeGraphTopology* {
        for (DecodeGraphTopology& topology : family.topologies) {
            if (topology.topology_class == topology_class) { return &topology; }
        }
        return nullptr;
    };

    // Every profile is installed on its class's executable once here, so replay never meets a
    // rejected update. A profile CUDA rejects (its captured nodes differ from the class's: the
    // plan merged two kernel routes) moves to a sibling that takes it, or to a topology of its
    // own; the plan should be fixed, but the engine serves.
    for (std::size_t i = 0; i < family.profiles.size(); ++i) {
        DecodeGraphProfile& profile = family.profiles[i];
        if (!profile.definition.ready()) {
            throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
        }
        if (DecodeGraphTopology* existing = topology_of(profile.topology_class)) {
            if (existing->installed_profile == i) { continue; }
            if (existing->executable.try_update(profile.definition)) {
                existing->installed_profile = i;
                continue;
            }
            existing->installed_profile.reset(); // its parameters are unspecified now
            const std::uint32_t planned = profile.topology_class;
            bool placed                 = false;
            for (const auto& [from, to] : moved) {
                if (from != planned) { continue; }
                DecodeGraphTopology* sibling = topology_of(to);
                if (sibling->executable.try_update(profile.definition)) {
                    sibling->installed_profile = i;
                    profile.topology_class     = to;
                    placed                     = true;
                    break;
                }
                sibling->installed_profile.reset();
            }
            if (mismatched++ == 0) {
                first_mismatch = "profile " + std::to_string(i) + ": batch " +
                                 std::to_string(profile.batch_size) + ", frontiers " +
                                 std::to_string(profile.min_execution_frontier) + ".." +
                                 std::to_string(profile.max_execution_frontier) + ", class " +
                                 std::to_string(planned);
            }
            if (placed) { continue; }
            ++split_off;
            moved.emplace_back(planned, next_class);
            profile.topology_class = next_class++;
        }

        family.topologies.emplace_back();
        DecodeGraphTopology& topology = family.topologies.back();
        topology.topology_class       = profile.topology_class;
        // The Program's graphs are built with the Engine: a shortage here is the plan's capacity
        // shortage, which --spec auto answers with a shallower draft or plain decode.
        try {
            topology.executable.instantiate(profile.definition);
        } catch (const GraphMemoryError& error) {
            // The split-off executables may be what ran the graph memory out: said before the
            // capacity fallback takes over.
            report_mismatches();
            throw CapacityError(error.what());
        }
        topology.installed_profile = i;
    }
    report_mismatches();

    // Each executable is left with its first profile, uploaded and then launched. No other profile
    // is uploaded: an upload its executable's launch does not follow slows every kernel of the
    // process (DecodeGraphExecutable::upload), and a replay launches the profile it installs.
    for (DecodeGraphTopology& topology : family.topologies) {
        const auto first = std::find_if(
            family.profiles.begin(), family.profiles.end(), [&](const DecodeGraphProfile& profile) {
                return profile.topology_class == topology.topology_class;
            });
        if (first == family.profiles.end()) {
            throw std::logic_error(std::string(label) + " CUDA Graph topology has no definitions");
        }
        const auto first_index = static_cast<std::size_t>(first - family.profiles.begin());
        if (topology.installed_profile != first_index) {
            topology.executable.update(first->definition);
            topology.installed_profile = first_index;
        }
        prepare(first->min_execution_frontier, first->batch_size); // may throw: before the upload
        topology.executable.upload(device.stream);
        device.synchronize();
        topology.executable.launch(device.stream);
        device.synchronize();
    }
}

// What a replay of the graph takes in microseconds, by the device's clock, on representative inputs
// (`prepare`).
template <class Prepare>
double replay_us(const DecodeGraphDefinition& definition, DeviceContext& device,
                 Prepare&& prepare) {
    struct Event {
        cudaEvent_t event = nullptr;

        Event() { CUDA_CHECK(cudaEventCreate(&event)); }

        ~Event() { (void)cudaEventDestroy(event); }
    } from, to;

    DecodeGraphExecutable executable;
    executable.instantiate(definition);
    executable.upload(device.stream);
    const auto replay = [&] {
        prepare();
        device.synchronize();
        CUDA_CHECK(cudaEventRecord(from.event, device.stream));
        executable.launch(device.stream);
        CUDA_CHECK(cudaEventRecord(to.event, device.stream));
        device.synchronize();
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, from.event, to.event));
        return ms * 1e3;
    };
    (void)replay(); // brings the kernels' code in
    // Other work on the board only makes a replay longer: the quickest counts, once another agrees.
    constexpr double kAgree = 1.0025;
    constexpr int kMost     = 4;
    std::array<double, 2> us{replay(), replay()};
    std::ranges::sort(us);
    for (int n = 2; n < kMost && us[1] > us[0] * kAgree; ++n) {
        us[1] = std::min(us[1], replay());
        std::ranges::sort(us);
    }
    return us[0];
}

} // namespace

void ProgramImpl::prepare_graphs(const RoundTrial& trial) {
    if (!use_cuda_graph) { return; }
    if (auto shape = weight_walk_rule(device.device_class());
        shape && weight_walk_mode != WeightWalkMode::Off) {
        // Nor does a round timed for a trial of its kernels run a trial of its companion.
        if (weight_walk_mode == WeightWalkMode::On || trial) { shape->trial = 0; }
        weight_walk = std::make_unique<WeightWalk>(*shape);
    }
    nvtx::ScopedRange prepare_range(nvtx::Name::CudaGraphPrepare, nvtx::Category::Graph);

    std::array<StateImageHandle, kMaximumConcurrency> capture_states{};
    for (std::uint32_t row = 0; row < max_concurrency; ++row) {
        std::optional<StateImageHandle> state = state_store->reserve_reset(device.stream);
        if (!state) { throw std::bad_alloc(); }
        capture_states[row] = *state;
    }
    const auto capture_state_slot = [&](std::uint32_t row) {
        return state_store->physical_slot(capture_states.at(row));
    };

    std::vector<KVAddressSpaceHandle> text_capture_allocations;
    std::vector<KVAddressSpaceHandle> mtp_capture_allocations;
    std::vector<KVAddressSpaceHandle> dflash_capture_allocations;
    const auto reserve_capture_rows = [&](qwen3_5::PagedKVCache& cache,
                                          KVAddressSpaceStore& addresses,
                                          std::vector<KVAddressSpaceHandle>& allocations,
                                          const char* label) {
        DeviceKVPagePool& pool       = cache.page_pool();
        KVExecutionTablePool& tables = cache.execution_tables();
        if (pool.capacity_pages() < max_concurrency) {
            throw std::invalid_argument(std::string(label) +
                                        " cannot provide one Paged KV page per concurrent request");
        }
        allocations.reserve(max_concurrency);
        for (std::uint32_t row = 0; row < max_concurrency; ++row) {
            std::optional<KVAddressSpaceHandle> allocation =
                addresses.create_active(1, static_cast<std::int32_t>(row), device.stream);
            if (!allocation) { throw std::bad_alloc(); }
            allocations.push_back(*allocation);
            addresses.ensure_mapped_to_tokens(*allocation, 1, device.stream);

            // Capture profiles exercise arbitrary context envelopes. Repeating each row's private
            // page across its temporary table keeps every dummy read/write address valid without
            // reserving C full contexts solely for graph construction.
            tables.publish_repeated(addresses.execution_row(*allocation).handle(),
                                    addresses.physical_page(*allocation, 0),
                                    tables.logical_page_capacity(), device.stream);
        }
    };
    reserve_capture_rows(decoder->text_kv, *text_kv_addresses, text_capture_allocations,
                         "target KV cache");
    if (speculative_backend == SpeculativeBackend::Mtp && decoder->mtp_cache() != nullptr) {
        reserve_capture_rows(*decoder->mtp_cache(), *backend_kv_addresses, mtp_capture_allocations,
                             "MTP KV cache");
    } else if (dflash && dflash->full) {
        reserve_capture_rows(*dflash->full, *backend_kv_addresses, dflash_capture_allocations,
                             "DFlash Full KV cache");
    }
    device.synchronize();

    const auto clear_stable_controls = [&] {
        std::vector<Tensor> controls{
            io.token,
            io.pos,
            io.rope_pos,
            io.rope_delta,
        };
        if (io.mtp) {
            controls.push_back(io.mtp->position);
            controls.push_back(io.mtp->draft_tokens);
            controls.push_back(io.mtp->target_input_ids);
            controls.push_back(io.mtp->target_positions);
        }
        if (io.dflash_prefill) { controls.push_back(io.dflash_prefill->local_append_count); }
        for (const Tensor& tensor : controls) {
            CUDA_CHECK(cudaMemsetAsync(tensor.data, 0, tensor.bytes(), device.stream));
        }
    };
    const auto zero_capture_pages =
        [&](qwen3_5::PagedKVCache& cache, const KVAddressSpaceStore& addresses,
            const std::vector<KVAddressSpaceHandle>& allocations, std::uint32_t batch_size) {
            std::vector<DeviceKVPageHandle> pages;
            pages.reserve(batch_size);
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                pages.push_back(addresses.physical_page(allocations[row], 0));
            }
            cache.page_pool().zero_pages(pages, device.stream);
        };
    // Representative inputs for a launch at `drafts`, `sides` of them side drafts (the speculative
    // ingress rows are strided by the launch's window).
    const auto prepare_representative = [&](std::uint32_t frontier, std::uint32_t batch_size,
                                            std::uint32_t drafts, std::uint32_t sides = 0) {
        if (batch_size == 0 || batch_size > max_concurrency) {
            throw std::logic_error("CUDA Graph representative batch is invalid");
        }
        work.reset();
        clear_stable_controls();
        zero_capture_pages(decoder->text_kv, *text_kv_addresses, text_capture_allocations,
                           batch_size);
        if (decoder->mtp_cache() != nullptr) {
            zero_capture_pages(*decoder->mtp_cache(), *backend_kv_addresses,
                               mtp_capture_allocations, batch_size);
        }
        if (dflash && dflash->full) {
            zero_capture_pages(*dflash->full, *backend_kv_addresses, dflash_capture_allocations,
                               batch_size);
        }
        for (std::uint32_t row = 0; row < batch_size; ++row) {
            state_images->zero_slot(capture_state_slot(row), device.stream);
            if (dflash) {
                const Tensor pending =
                    dflash->pending_features.slice(2, static_cast<std::int32_t>(row), 1);
                CUDA_CHECK(cudaMemsetAsync(pending.data, 0, pending.bytes(), device.stream));
            }
        }
        set_device_i32(io.pos, checked_i32(frontier, "graph representative position"));
        set_device_i32(io.rope_pos, checked_i32(frontier, "graph representative rope position"));
        if (io.mtp) {
            set_device_i32(io.mtp->position,
                           checked_i32(frontier, "graph representative MTP position"));
        }
        if (io.dflash_decode) {
            *dflash_host_ingress       = {};
            *dflash_host_egress        = {};
            const std::uint32_t chain  = drafts - sides;
            const std::uint32_t extent = std::min(chain, capacity - frontier - 1U);
            const std::uint32_t width  = drafts + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                dflash_host_ingress->anchors[row] = 0;
                dflash_host_ingress->execution_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash frontier");
                dflash_host_ingress->context_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash context frontier");
                dflash_host_ingress->proposal_valid_columns[row] =
                    static_cast<std::int32_t>(chain + 1U);
                dflash_host_ingress->proposal_extents[row] = static_cast<std::int32_t>(extent);
                dflash_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                dflash_host_ingress->draft_room[row] =
                    static_cast<std::int32_t>(draft_columns_room(drafts, frontier, capacity));
                for (std::uint32_t column = 0; column < width; ++column) {
                    dflash_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + std::min(column, extent),
                                    "graph representative DFlash target RoPE position");
                }
                dflash_host_ingress->text_kv_table_rows[row]      = static_cast<std::int32_t>(row);
                dflash_host_ingress->dflash_kv_table_rows[row]    = static_cast<std::int32_t>(row);
                dflash_host_ingress->active_lanes[row]            = static_cast<std::int32_t>(row);
                dflash_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                dflash_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                dflash_host_ingress->sampling[row]                = {};
            }
        }
        if (io.mtp_decode) {
            *mtp_host_ingress          = {};
            *mtp_host_egress           = {};
            const std::uint32_t extent = std::min(drafts, capacity - frontier - 1U);
            const std::uint32_t width  = drafts + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                mtp_host_ingress->anchors[row] = 0;
                mtp_host_ingress->base_frontiers[row] =
                    checked_i32(frontier, "graph representative MTP frontier");
                mtp_host_ingress->remaining_budgets[row] =
                    checked_i32(capacity, "graph representative MTP budget");
                mtp_host_ingress->current_extents[row] = static_cast<std::int32_t>(extent);
                mtp_host_ingress->chain_columns[row]   = static_cast<std::int32_t>(extent + 1U);
                mtp_host_ingress->verify_extents[row]  = static_cast<std::int32_t>(extent);
                mtp_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t step = 0; step < drafts; ++step) {
                    mtp_host_ingress->current_drafts[row * drafts + step] = 0;
                }
                for (std::uint32_t column = 0; column < width; ++column) {
                    const std::int32_t place = checked_i32(frontier + std::min(column, extent),
                                                           "graph representative MTP place");
                    mtp_host_ingress->target_places[row * width + column]         = place;
                    mtp_host_ingress->target_rope_positions[row * width + column] = place;
                }
                mtp_host_ingress->text_kv_table_rows[row]      = static_cast<std::int32_t>(row);
                mtp_host_ingress->mtp_kv_table_rows[row]       = static_cast<std::int32_t>(row);
                mtp_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                mtp_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                mtp_host_ingress->rope_deltas[row]             = 0;
                mtp_host_ingress->sampling[row]                = {};
            }
        }
        if (io.ordinary) {
            *ordinary_host_ingress = {};
            *ordinary_host_egress  = {};
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                ordinary_host_ingress->tokens[row] = 0;
                ordinary_host_ingress->cache_positions[row] =
                    checked_i32(frontier, "graph representative ordinary position");
                ordinary_host_ingress->rope_positions[row] =
                    checked_i32(frontier, "graph representative ordinary RoPE position");
                ordinary_host_ingress->text_kv_table_rows[row] = static_cast<std::int32_t>(row);
                ordinary_host_ingress->state_source_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->sampling[row]                = {};
            }
        }
    };
    const auto execution_core = [&](const GdnReplayRecords* records) {
        return execution::ExecutionCore{device,
                                        model,
                                        work,
                                        *state_images,
                                        records,
                                        io,
                                        prefill_hidden,
                                        prefill_chunk,
                                        capacity,
                                        proposal_head,
                                        draft_width,
                                        &speculation_load,
                                        qwen4_state.get(),
                                        weight_walk.get()};
    };
    const auto representative_for = [&](std::uint32_t drafts, std::uint32_t sides = 0) {
        return [&, drafts, sides](std::uint32_t frontier, std::uint32_t batch_size) {
            prepare_representative(frontier, batch_size, drafts, sides);
        };
    };

    const auto ordinary_profiles = ordinary_graph_profiles(capacity);
    validate_graph_profiles(ordinary_profiles, capacity - 1, "ordinary");
    execution::OrdinaryBatchContext ordinary_state{
        execution_core(replay_records ? &*replay_records : nullptr),
        decoder->text_kv,
        *io.ordinary,
        *ordinary_host_ingress,
        *ordinary_host_egress,
        state_images->continuation_hidden_store()};
    // The step outside a graph: it loads the kernels' code.
    const auto warm_ordinary = [&] {
        const GraphExecutionProfile first = ordinary_profiles.front();
        prepare_representative(first.min, 1, draft_window);
        device.synchronize();
        model.ordinary_decode_batch(ordinary_state, 1, {first.min + 1, first.max + 1}, nullptr);
        device.synchronize();
    };
    const auto capture_ordinary = [&](std::uint32_t batch_size,
                                      const GraphExecutionProfile& planned,
                                      DecodeGraphDefinition& definition) {
        const ops::CausalAttentionExecutionEnvelope envelope{planned.min + 1, planned.max + 1};
        const auto batch = static_cast<std::int32_t>(batch_size);
        const ops::ScopedRoundLanes round(batch, 1);
        model.capture_ordinary_decode_batch(ordinary_state, batch, envelope, definition);
    };

    // The same of a launch window, over its narrowed frame and records.
    const auto window_profiles = [&](const LaunchWindow& window, std::uint32_t batch_size) {
        // A round without a drafter has the target's ranges alone, those of an MTP round.
        const bool mtp = speculative_backend == SpeculativeBackend::Mtp || window.alone;
        auto planned   = mtp ? mtp_graph_profiles(capacity, window.drafts)
                             : dflash_graph_profiles(speculative_backend, capacity,
                                                     window_chain(window), batch_size);
        validate_graph_profiles(planned, capacity - 1, mtp ? "MTP" : "DFlash");
        return planned;
    };
    const auto mtp_state = [&](LaunchWindow& window) {
        return execution::MtpBatchContext{
            execution_core(window.records ? &*window.records : nullptr),
            decoder->text_kv,
            decoder->mtp_cache(),
            *window.mtp,
            *mtp_host_ingress,
            *mtp_host_egress,
            state_images->continuation_hidden_store(),
            window.depth,
            side_drafts,
            window.alone};
    };
    const auto dflash_state = [&](LaunchWindow& window) {
        return execution::DFlashBatchContext{
            execution_core(window.records ? &*window.records : nullptr),
            decoder->text_kv,
            *dflash,
            *window.dflash,
            *dflash_host_ingress,
            *dflash_host_egress,
            state_images->continuation_hidden_store(),
            side_drafts,
            window.alone};
    };
    // The side drafts of a window's representative inputs: a DFlash row's, whose chain is
    // shorter than its verified columns; an MTP round's host records the whole window.
    const auto representative_sides = [&](const LaunchWindow& window) {
        return speculative_backend == SpeculativeBackend::Mtp ? 0U : window.sides;
    };
    const auto dflash_target_envelope = [&](std::uint32_t frontier, std::uint32_t drafts) {
        return ops::CausalAttentionExecutionEnvelope{
            1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                   capacity, static_cast<std::uint64_t>(frontier) + drafts + 1ULL))};
    };
    const auto warm_window = [&](LaunchWindow& window) {
        const std::uint32_t k             = window.drafts;
        const GraphExecutionProfile first = window_profiles(window, 1).front();
        prepare_representative(first.min, 1, k, representative_sides(window));
        device.synchronize();
        if (speculative_backend == SpeculativeBackend::Mtp) {
            auto state = mtp_state(window);
            model.mtp_decode_batch(
                state, 1, k, mtp_causal_attention_envelopes(first.max, k, window.depth, capacity),
                nullptr);
        } else {
            // The round drafts `chain` tokens and verifies `k`.
            const std::uint32_t chain = window_chain(window);
            auto state                = dflash_state(window);
            model.dflash_decode_batch(state, 1, chain, dflash_envelopes(first.max, window.append),
                                      dflash_target_envelope(first.max, k), nullptr);
        }
        device.synchronize();
    };
    const auto capture_window = [&](LaunchWindow& window, std::uint32_t batch_size,
                                    const GraphExecutionProfile& planned,
                                    DecodeGraphDefinition& definition) {
        const std::uint32_t k = window.drafts;
        const auto batch      = static_cast<std::int32_t>(batch_size);
        const ops::ScopedRoundLanes round(batch, static_cast<int>(k) + 1);
        if (speculative_backend == SpeculativeBackend::Mtp) {
            auto state = mtp_state(window);
            model.capture_mtp_decode_batch(
                state, batch, k,
                mtp_causal_attention_envelopes(planned.max, k, window.depth, capacity), definition);
        } else {
            const std::uint32_t chain = window_chain(window);
            auto state                = dflash_state(window);
            model.capture_dflash_decode_batch(state, batch, chain,
                                              dflash_envelopes(planned.max, window.append),
                                              dflash_target_envelope(planned.max, k), definition);
        }
    };
    const bool speculates = speculative_backend == SpeculativeBackend::Mtp ||
                            is_masked_draft_backend(speculative_backend);

    if (trial) {
        trial([&](int lanes, int tokens) {
            const auto batch     = static_cast<std::uint32_t>(lanes);
            const auto drafts    = static_cast<std::uint32_t>(tokens - 1);
            const auto speculate = std::ranges::find_if(launch_windows, [&](const auto& w) {
                return drafts > 0 && w.drafts == drafts && window_runs_batch(w.batches, batch);
            });
            if (drafts > 0 && speculate == launch_windows.end()) {
                throw std::invalid_argument("no round of " + std::to_string(lanes) + " x " +
                                            std::to_string(tokens) + " tokens");
            }
            DecodeGraphDefinition definition;
            const auto first = drafts == 0 ? ordinary_profiles.front()
                                           : window_profiles(*speculate, batch).front();
            if (drafts == 0) {
                capture_ordinary(batch, first, definition);
            } else {
                capture_window(*speculate, batch, first, definition);
            }
            return replay_us(definition, device, [&] {
                if (drafts == 0) {
                    prepare_representative(first.min, batch, draft_window);
                } else {
                    prepare_representative(first.min, batch, drafts,
                                           representative_sides(*speculate));
                }
            });
        });
    } else {
        // Plain decode graphs in every generation engine: a speculative engine decodes a request
        // whose acceptance watchdog tripped with them, beside its speculative launch.
        warm_ordinary();
        const std::uint32_t ordinary_batch_limit = max_concurrency;
        ordinary_graphs.profiles.reserve(ordinary_profiles.size() * ordinary_batch_limit);
        for (std::uint32_t batch_size = 1; batch_size <= ordinary_batch_limit; ++batch_size) {
            for (const GraphExecutionProfile planned : ordinary_profiles) {
                ordinary_graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = ordinary_graphs.profiles.back();
                profile.batch_size             = batch_size;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class =
                    planned.topology_class * ordinary_batch_limit + (batch_size - 1U);
                capture_ordinary(batch_size, planned, profile.definition);
            }
        }
        // One set of speculative graphs per launch window, for the speculative batches the window
        // runs under the load bounds (LaunchWindow::batches).
        for (LaunchWindow& window : launch_windows) {
            if (window.batches == 0 || !speculates) { continue; } // no batch runs it
            warm_window(window);
            for (std::uint32_t batch_size = window.min_batch; batch_size <= speculative_batch_limit;
                 ++batch_size) {
                if (!window_runs_batch(window.batches, batch_size)) { continue; }
                for (const GraphExecutionProfile planned : window_profiles(window, batch_size)) {
                    window.graphs.profiles.emplace_back();
                    DecodeGraphProfile& profile    = window.graphs.profiles.back();
                    profile.batch_size             = batch_size;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class =
                        planned.topology_class * max_concurrency + (batch_size - 1U);
                    capture_window(window, batch_size, planned, profile.definition);
                }
            }
        }

        instantiate_graph_family(ordinary_graphs, "ordinary", device,
                                 representative_for(draft_window));
        for (LaunchWindow& window : launch_windows) {
            if (window.graphs.profiles.empty()) { continue; } // no batch runs this window
            instantiate_graph_family(
                window.graphs, speculative_backend == SpeculativeBackend::Mtp ? "MTP" : "DFlash",
                device, representative_for(window.drafts, representative_sides(window)));
        }
    }

    clear_stable_controls();
    state_images->zero_all(device.stream);
    if (dflash) {
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_features.data, 0,
                                   dflash->prefill_features.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_positions.data, 0,
                                   dflash->prefill_positions.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->pending_features.data, 0,
                                   dflash->pending_features.bytes(), device.stream));
    }
    CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
    device.synchronize();
    for (std::uint32_t row = 0; row < max_concurrency; ++row) {
        if (!state_store->release(capture_states[row])) {
            throw std::logic_error("CUDA Graph capture StateImage could not be released");
        }
    }

    const auto release_capture_rows = [](KVAddressSpaceStore& addresses,
                                         std::vector<KVAddressSpaceHandle>& allocations) {
        for (const KVAddressSpaceHandle allocation : allocations) {
            addresses.deactivate(allocation);
            if (!addresses.release(allocation)) {
                throw std::logic_error("CUDA Graph capture KV address space could not be released");
            }
        }
        allocations.clear();
    };
    if (!dflash_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, dflash_capture_allocations);
    }
    if (!mtp_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, mtp_capture_allocations);
    }
    release_capture_rows(*text_kv_addresses, text_capture_allocations);
}


} // namespace ninferno::models::qwen3_5::detail
