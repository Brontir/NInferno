#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_clock.h"
#include "models/qwen3_5/program/context_work.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>

namespace ninferno::models::qwen3_5::detail {

bool ProgramImpl::valid_sequence(SequenceHandle handle) const noexcept {
    if (ContractAccess::owner(handle) != this) { return false; }
    const std::uint32_t lane = ContractAccess::lane(handle).value;
    if (lane >= max_concurrency || ContractAccess::epoch(handle) != lane_epochs[lane]) {
        return false;
    }
    if (active_continuations[lane] >= continuation_capacity ||
        continuation_slots[active_continuations[lane]].role != ContinuationSlotRole::Active) {
        return false;
    }
    const Lifecycle lifecycle = requests[lane].lifecycle;
    return lifecycle == Lifecycle::Prefilling || lifecycle == Lifecycle::Active ||
           lifecycle == Lifecycle::Pending || lifecycle == Lifecycle::Finishable;
}

bool ProgramImpl::valid_continuation(const ContinuationHandle& handle) const noexcept {
    if (ContractAccess::owner(handle) != this) { return false; }
    const std::uint32_t index = ContractAccess::index(handle);
    return index < continuation_capacity &&
           ContractAccess::epoch(handle) == continuation_slots[index].generation &&
           continuation_slots[index].role == ContinuationSlotRole::Catalogued;
}

bool ProgramImpl::valid_shared_prefix(const SharedPrefixHandle& handle) const noexcept {
    if (ContractAccess::owner(handle) != this) { return false; }
    const std::uint32_t index = ContractAccess::index(handle);
    return index < shared_prefix_capacity &&
           ContractAccess::epoch(handle) == shared_prefix_slots[index].generation &&
           shared_prefix_slots[index].role == SharedPrefixSlotRole::Catalogued;
}

bool ProgramImpl::valid_capture_offer(const CaptureOffer& offer) const noexcept {
    if (ContractAccess::owner(offer) != this) { return false; }
    const std::uint32_t lane = ContractAccess::lane(offer).value;
    if (lane >= max_concurrency || ContractAccess::epoch(offer) != lane_epochs[lane] ||
        (requests[lane].lifecycle != Lifecycle::Prefilling &&
         requests[lane].lifecycle != Lifecycle::Active) ||
        !requests[lane].prefill) {
        return false;
    }
    const RequestControl::Prefill& prefill = *requests[lane].prefill;
    return prefill.pending_capture_offer != 0 &&
           prefill.pending_capture_offer == ContractAccess::id(offer) &&
           prefill.next_capture < prefill.capture_groups.size() &&
           prefill.cursor == prefill.capture_groups[prefill.next_capture].frontier;
}

bool ProgramImpl::materialization_pins(std::uint32_t index,
                                       std::uint64_t generation) const noexcept {
    const MaterializationTransaction* transaction_ptr =
        std::get_if<MaterializationTransaction>(&context_transaction_);
    if (transaction_ptr == nullptr) { return false; }
    const MaterializationTransaction& transaction = *transaction_ptr;
    if (transaction.has_source && transaction.source_index == index &&
        transaction.source_generation == generation) {
        return true;
    }
    for (std::size_t victim = 0; victim < transaction.victim_count; ++victim) {
        if (!transaction.victim_released[victim] && transaction.victim_indices[victim] == index &&
            transaction.victim_generations[victim] == generation) {
            return true;
        }
    }
    return false;
}

bool ProgramImpl::valid_pending(const PendingBatch& pending) const noexcept {
    if (ContractAccess::owner(pending) != this || !pending_transaction_ ||
        ContractAccess::transaction(pending) != pending_transaction_->id) {
        return false;
    }
    const auto rows = ContractAccess::rows(pending);
    if (rows.size() != pending_transaction_->size) { return false; }
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (!valid_sequence(rows[row]) ||
            ContractAccess::lane(rows[row]).value != pending_transaction_->lanes[row] ||
            ContractAccess::epoch(rows[row]) != pending_transaction_->epochs[row] ||
            requests[pending_transaction_->lanes[row]].lifecycle != Lifecycle::Pending) {
            return false;
        }
    }
    return true;
}

void ProgramImpl::invalidate_lane(std::uint32_t lane) noexcept {
    if (lane >= max_concurrency) { return; }
    ++lane_epochs[lane];
    if (lane_epochs[lane] == 0) { ++lane_epochs[lane]; }
}

SequenceState& ProgramImpl::active_sequence(std::uint32_t lane) {
    if (lane >= max_concurrency) { throw std::out_of_range("active lane is out of range"); }
    const std::uint32_t index = active_continuations[lane];
    if (index >= continuation_capacity ||
        continuation_slots[index].role != ContinuationSlotRole::Active) {
        throw std::logic_error("active lane has no continuation binding");
    }
    return continuation_states[index];
}

const SequenceState& ProgramImpl::active_sequence(std::uint32_t lane) const {
    if (lane >= max_concurrency) { throw std::out_of_range("active lane is out of range"); }
    const std::uint32_t index = active_continuations[lane];
    if (index >= continuation_capacity ||
        continuation_slots[index].role != ContinuationSlotRole::Active) {
        throw std::logic_error("active lane has no continuation binding");
    }
    return continuation_states[index];
}

bool ProgramImpl::can_release_continuation_slot_strict(std::uint32_t index) const {
    if (index >= continuation_capacity || !state_store || !text_kv_addresses || !text_kv_pages ||
        continuation_slots[index].role != ContinuationSlotRole::Catalogued) {
        return false;
    }
    const SequenceState& sequence = continuation_states[index];
    if (sequence.state.fork_pending || !sequence.shared_prefix_references.empty() || !sequence.kv ||
        !text_kv_addresses->can_release(sequence.kv->text)) {
        return false;
    }
    if (sequence.kv->backend) {
        if (!backend_kv_addresses || !backend_kv_pages ||
            !backend_kv_addresses->can_release(*sequence.kv->backend)) {
            return false;
        }
    }

    const auto validate_state = [&](StateImageHandle handle, bool release_object) {
        if (!state_store->valid(handle)) { return false; }
        const std::uint32_t owned = owned_checkpoint_references(sequence, handle);
        const std::uint32_t total = state_store->checkpoint_references(handle);
        if (owned > total ||
            (owned != 0 && state_store->role(handle) != StateImageRole::CheckpointImmutable)) {
            return false;
        }
        return !release_object || total != owned ||
               state_store->can_release_after_checkpoint_references(handle, owned);
    };
    const auto repeated_before_anchor = [&](std::size_t anchor_index, StateImageHandle handle) {
        if (handle == sequence.state.read || handle == sequence.state.write ||
            (sequence.rewrite_state && handle == *sequence.rewrite_state)) {
            return true;
        }
        for (std::size_t prior = 0; prior < anchor_index; ++prior) {
            if (sequence.long_anchors[prior].state == handle) { return true; }
        }
        return false;
    };

    if (sequence.endpoint_valid) {
        if (!validate_state(sequence.state.read, !sequence.state.read_has_external_owner() ||
                                                     sequence.state.read == sequence.state.write)) {
            return false;
        }
        if (sequence.state.write != sequence.state.read &&
            !validate_state(sequence.state.write, true)) {
            return false;
        }
    } else if (state_store->valid(sequence.state.read) ||
               state_store->valid(sequence.state.write) || sequence.state.borrows_read()) {
        return false;
    }
    if (sequence.rewrite_state && *sequence.rewrite_state != sequence.state.read &&
        *sequence.rewrite_state != sequence.state.write &&
        !validate_state(*sequence.rewrite_state, true)) {
        return false;
    }
    for (std::size_t anchor = 0; anchor < sequence.long_anchors.size(); ++anchor) {
        const StateImageHandle handle = sequence.long_anchors[anchor].state;
        if (!repeated_before_anchor(anchor, handle) && !validate_state(handle, true)) {
            return false;
        }
    }
    if (sequence.reserved_state) {
        const StateImageHandle handle = *sequence.reserved_state;
        bool repeated = handle == sequence.state.read || handle == sequence.state.write ||
                        (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            repeated = repeated || anchor.state == handle;
        }
        if (!repeated && !validate_state(handle, true)) { return false; }
    }
    return true;
}

void ProgramImpl::release_continuation_slot_strict(std::uint32_t index) noexcept {
    try {
        if (!can_release_continuation_slot_strict(index)) { std::terminate(); }
        SequenceState& sequence = continuation_states[index];
        release_sequence_kv_strict(sequence);
        release_sequence_state_strict(sequence);
        retire_continuation_slot(index);
    } catch (...) { std::terminate(); }
}

void ProgramImpl::release_continuation_slot_best_effort(std::uint32_t index) noexcept {
    if (index >= continuation_capacity ||
        continuation_slots[index].role == ContinuationSlotRole::Free) {
        return;
    }
    SequenceState& sequence = continuation_states[index];
    release_active_shared_references(sequence);
    release_sequence_kv(sequence);
    release_sequence_state(sequence);
    retire_continuation_slot(index);
}

void ProgramImpl::retire_continuation_slot(std::uint32_t index) noexcept {
    if (index >= continuation_capacity) { std::terminate(); }
    SequenceState& sequence     = continuation_states[index];
    sequence.execution_frontier = 0;
    sequence.ledger_frontier    = 0;
    sequence.ledger.clear();
    sequence.prefix_identity.clear();
    sequence.prefix_digests.clear();
    sequence.rope_delta              = 0;
    sequence.text_kv_valid           = 0;
    sequence.prefill_exact_frontier  = 0;
    sequence.mtp_kv_valid            = 0;
    sequence.dflash_context_frontier = 0;
    sequence.mtp_draft_count         = 0;
    sequence.mtp_choice_count        = 0;
    sequence.tail_hidden_valid       = false;
    sequence.endpoint_valid          = false;
    sequence.rewrite_checkpoint      = {};
    sequence.rebuild_work            = {};
    sequence.rebuild_tail_begin      = 0;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] == index) {
            active_continuations[lane] = continuation_capacity;
        }
    }
    ContinuationSlot& slot = continuation_slots[index];
    slot.role              = ContinuationSlotRole::Free;
    if (++slot.generation == 0) { ++slot.generation; }
}

detail::PhysicalResources ProgramImpl::state_resources(StateImageHandle state) const {
    return {.device = {.images = state_store->device_images(state)},
            .host   = {.state_slots = state_store->host_images(state)}};
}

std::vector<std::uint32_t>
ProgramImpl::ring_pages_of(std::span<const StateImageHandle> states) const {
    std::vector<std::uint32_t> out;
    out.reserve(states.size());
    for (const StateImageHandle state : states) {
        out.push_back(state_store->device_images(state).ring_pages);
    }
    return out;
}

detail::PhysicalResources
ProgramImpl::sequence_exclusive_state_resources(const SequenceState& sequence) const {
    if (!state_store) {
        throw std::logic_error("sequence StateImage resources have no physical store");
    }
    detail::PhysicalResources out;
    std::array<StateImageHandle, 4> states{};
    std::uint32_t state_count = 0;
    const auto add_state      = [&](StateImageHandle handle) {
        if (!state_store->valid(handle)) {
            throw std::logic_error("sequence owner has a stale StateImage");
        }
        if (!state_exclusive_to_sequence(sequence, handle)) { return; }
        for (std::uint32_t index = 0; index < state_count; ++index) {
            if (states[index] == handle) { return; }
        }
        states[state_count++] = handle;
        out                   = checked_resource_sum(out, state_resources(handle));
    };
    const bool has_read_state  = sequence.state.read.valid();
    const bool has_write_state = sequence.state.write.valid();
    if (has_read_state != has_write_state) {
        throw std::logic_error("sequence owner has a partial primary StateImage pair");
    }
    if (sequence.state.borrows_read() &&
        (!sequence.state.fork_pending || sequence.state.read == sequence.state.write)) {
        throw std::logic_error("sequence has an invalid borrowed StateImage source");
    }
    if (has_read_state) {
        if (!sequence.state.borrows_read() || sequence.state.read == sequence.state.write) {
            add_state(sequence.state.read);
        }
        add_state(sequence.state.write);
    }
    if (sequence.rewrite_state) { add_state(*sequence.rewrite_state); }
    if (sequence.reserved_state) { add_state(*sequence.reserved_state); }
    for (std::size_t anchor_index = 0; anchor_index < sequence.long_anchors.size();
         ++anchor_index) {
        const StateImageHandle handle = sequence.long_anchors[anchor_index].state;
        if (!state_store->valid(handle)) {
            throw std::logic_error("sequence owner has a stale long-anchor StateImage");
        }
        if (!state_exclusive_to_sequence(sequence, handle)) { continue; }
        bool seen = false;
        for (std::uint32_t index = 0; index < std::min<std::uint32_t>(state_count, states.size());
             ++index) {
            if (states[index] == handle) { seen = true; }
        }
        for (std::size_t prior = 0; !seen && prior < anchor_index; ++prior) {
            if (sequence.long_anchors[prior].state == handle) { seen = true; }
        }
        if (!seen) { out = checked_resource_sum(out, state_resources(handle)); }
    }
    return out;
}

detail::PhysicalResources
ProgramImpl::owner_exclusive_resources(const SequenceState& sequence) const {
    if (!state_store || !text_kv_addresses || !text_kv_pages) {
        throw std::logic_error("sequence owner resources have no physical stores");
    }
    detail::PhysicalResources out = sequence_exclusive_state_resources(sequence);

    {
        if (!sequence.kv) { throw std::logic_error("sequence owner has no KV address bundle"); }
        const auto add_kv = [&](const KVAddressSpaceStore& addresses,
                                const LogicalKVPageStore& pages, KVAddressSpaceHandle address,
                                std::uint32_t& device_pages) {
            if (!addresses.valid(address)) { throw std::logic_error("stale KV address space"); }
            for (std::uint32_t page = 0; page < addresses.mapped_pages(address); ++page) {
                const LogicalKVPageHandle logical = addresses.logical_page(address, page);
                // A shared logical page contributes to aggregate occupancy once. Releasing this
                // address cannot free either replica while another address still references it,
                // so it is not part of this owner's exact transition effect.
                if (pages.address_references(logical) > 1) { continue; }
                if (pages.device_resident(logical)) { ++device_pages; }
                if (pages.host_resident(logical)) {
                    if (!host_kv_extents) {
                        throw std::logic_error("missing Host KV extent store");
                    }
                    const HostKVPageReplica& replica = pages.host_replica(logical);
                    const std::size_t stride =
                        host_kv_extents->view(replica.extent).layout().page_stride;
                    if (stride > std::numeric_limits<std::size_t>::max() - out.host.kv_bytes) {
                        throw std::overflow_error("resident Host KV byte count overflow");
                    }
                    out.host.kv_bytes += stride;
                }
            }
            if (addresses.active(address)) {
                const std::uint32_t mapped      = addresses.mapped_pages(address);
                const std::uint32_t entitlement = addresses.entitlement(address);
                if (entitlement < mapped ||
                    entitlement - mapped >
                        std::numeric_limits<std::uint32_t>::max() - device_pages) {
                    throw std::logic_error("owner active KV entitlement is inconsistent");
                }
                device_pages += entitlement - mapped;
            }
        };
        add_kv(*text_kv_addresses, *text_kv_pages, sequence.kv->text, out.device.main_kv_pages);
        if (sequence.kv->backend) {
            if (!backend_kv_addresses || !backend_kv_pages) {
                throw std::logic_error("missing Backend KV stores");
            }
            add_kv(*backend_kv_addresses, *backend_kv_pages, *sequence.kv->backend,
                   out.device.backend_kv_pages);
        }
    }
    return out;
}

detail::PhysicalResources
ProgramImpl::checkpoint_exclusive_resources(const SequenceState& sequence) const noexcept {
    detail::PhysicalResources out;
    const auto count = [&](StateImageHandle state) {
        if (!state_exclusive_to_sequence(sequence, state)) { return; }
        out = checked_resource_sum(out, state_resources(state));
    };
    if (sequence.rewrite_state) { count(*sequence.rewrite_state); }
    for (auto anchor = sequence.long_anchors.begin(); anchor != sequence.long_anchors.end();
         ++anchor) {
        const bool counted =
            sequence.rewrite_state == anchor->state ||
            std::any_of(sequence.long_anchors.begin(), anchor,
                        [&](const auto& other) { return other.state == anchor->state; });
        if (!counted) { count(anchor->state); }
    }
    return out;
}

detail::PhysicalResources ProgramImpl::lane_resources(std::uint32_t lane) const {
    detail::PhysicalResources out = owner_exclusive_resources(active_sequence(lane));
    out.device.active_lanes       = 1;
    return out;
}

detail::PhysicalResources
ProgramImpl::owner_exclusive_resources(const SharedPrefixState& shared) const {
    if (!state_store || !text_kv_addresses || !text_kv_pages) {
        throw std::logic_error("shared owner resources have no physical stores");
    }
    detail::PhysicalResources out;
    {
        if (!shared.kv || !shared.identity || !state_store->valid(shared.state)) {
            throw std::logic_error("shared prefix has incomplete resident physical state");
        }
        if (state_store->checkpoint_references(shared.state) == 0) {
            throw std::logic_error("shared prefix StateImage has no checkpoint reference");
        }
        if (state_store->checkpoint_references(shared.state) == 1) {
            out = state_resources(shared.state);
        }
        const auto add_kv = [&](const KVAddressSpaceStore& addresses,
                                const LogicalKVPageStore& pages, KVAddressSpaceHandle address,
                                std::uint32_t& device_pages) {
            if (!addresses.valid(address)) { throw std::logic_error("stale shared KV address"); }
            for (std::uint32_t page = 0; page < addresses.mapped_pages(address); ++page) {
                const LogicalKVPageHandle logical = addresses.logical_page(address, page);
                if (pages.address_references(logical) != 1) { continue; }
                if (pages.device_resident(logical)) { ++device_pages; }
                if (pages.host_resident(logical)) {
                    if (!host_kv_extents) {
                        throw std::logic_error("missing Host KV extent store");
                    }
                    const HostKVPageReplica& replica = pages.host_replica(logical);
                    const std::size_t stride =
                        host_kv_extents->view(replica.extent).layout().page_stride;
                    if (stride > std::numeric_limits<std::size_t>::max() - out.host.kv_bytes) {
                        throw std::overflow_error("shared Host KV byte count overflow");
                    }
                    out.host.kv_bytes += stride;
                }
            }
        };
        add_kv(*text_kv_addresses, *text_kv_pages, shared.kv->text, out.device.main_kv_pages);
        if (shared.kv->backend) {
            if (!backend_kv_addresses || !backend_kv_pages) {
                throw std::logic_error("missing shared Backend KV stores");
            }
            add_kv(*backend_kv_addresses, *backend_kv_pages, *shared.kv->backend,
                   out.device.backend_kv_pages);
        }
    }
    return out;
}

detail::PhysicalResources ProgramImpl::physical_occupancy() const noexcept {
    detail::PhysicalResources out;
    for (const RequestControl& request : requests) {
        if (request.lifecycle != Lifecycle::Empty) { ++out.device.active_lanes; }
    }
    if (state_store) {
        out.device.images    = state_store->device_occupied();
        out.host.state_slots = state_store->host_occupied();
    }
    if (text_kv_pages) {
        const DeviceKVPagePool& pool = text_kv_pages->physical_pool();
        out.device.main_kv_pages     = pool.allocated_pages() + pool.reserved_pages();
    }
    if (backend_kv_pages) {
        const DeviceKVPagePool& pool = backend_kv_pages->physical_pool();
        out.device.backend_kv_pages  = pool.allocated_pages() + pool.reserved_pages();
    }
    if (host_kv_arena) { out.host.kv_bytes = host_kv_arena->occupied_bytes(); }
    return out;
}

StateImageHandle ProgramImpl::resumed_checkpoint(const ResourceCandidateState& admission) const {
    if (admission.has_shared_source) {
        return shared_prefix_states[admission.shared_source_index].state;
    }
    if (!admission.has_source) { return {}; }
    return selected_state(continuation_states[admission.source_index], admission.reuse,
                          admission.selected_checkpoint);
}

// Without the checkpoints all of whose references go: with a consumed source, by the capture, by
// the pressure. Their images are part of what the candidate frees or takes over anyway.
std::vector<StateImageHandle>
ProgramImpl::movable_checkpoints(const ResourceCandidateState& candidate,
                                 bool before_pressure) const {
    std::vector<StateImageHandle> states = state_store->movable_checkpoints();
    const SequenceState* const consumed =
        candidate.has_source && candidate.source_mode == runtime::PrivateSourceMode::ConsumeToActive
            ? &continuation_states[candidate.source_index]
            : nullptr;
    std::erase_if(states, [&](StateImageHandle state) {
        std::uint32_t going = candidate.replacements.references(state);
        bool endpoint       = false; // of a session that goes: no counted reference holds it
        if (consumed != nullptr) {
            going += consumed_state_references(*consumed, state, candidate.rewrite_disposition,
                                               candidate.reuse_base);
            endpoint = state == consumed->state.read;
        }
        const std::size_t owners = before_pressure ? candidate.pressure_options.size() : 0;
        for (std::size_t index = 0; index < owners; ++index) {
            const detail::PressureDecision& option = candidate.pressure_options[index];
            const SequenceState& owner = continuation_states[candidate.pressure_indices[index]];
            if (option.evicts_continuation) {
                going += owned_checkpoint_references(owner, state);
                endpoint = endpoint || state == owner.state.read;
            }
            for (const runtime::CheckpointRef checkpoint : option.dropped_checkpoints) {
                if (checkpoint_state(owner, checkpoint) != state) { continue; }
                const bool ends = checkpoint.kind == runtime::CheckpointKind::SessionEndpoint;
                going += ends ? 0U : 1U;
                endpoint = endpoint || ends;
            }
        }
        const std::size_t prefixes = before_pressure ? candidate.shared_pressure_options.size() : 0;
        for (std::size_t index = 0; index < prefixes; ++index) {
            const std::uint32_t prefix = candidate.shared_pressure_indices[index];
            going += candidate.shared_pressure_options[index].evicts_continuation &&
                             shared_prefix_states[prefix].state == state
                         ? 1U
                         : 0U;
        }
        return (going != 0 || endpoint) && going == state_store->checkpoint_references(state);
    });
    const auto last = std::find(states.begin(), states.end(), resumed_checkpoint(candidate));
    if (last != states.end()) { std::rotate(last, last + 1, states.end()); }
    return states;
}

// Whether every reference to `state` goes with the capture.
bool ProgramImpl::replaced_by_capture(const detail::CaptureReplacements& replacements,
                                      StateImageHandle state) const {
    const std::uint32_t references = replacements.references(state);
    return references != 0 && references == state_store->checkpoint_references(state);
}

std::vector<StateImageHandle>
ProgramImpl::movable_checkpoints(const detail::CaptureReplacements& replacements) const {
    ResourceCandidateState capture;
    capture.replacements = replacements;
    return movable_checkpoints(capture);
}

std::uint32_t ProgramImpl::kept_checkpoints(const SequenceState& capturing,
                                            const detail::CaptureReplacements& replacements) const {
    std::vector<StateImageHandle> kept;
    const auto keep = [&](StateImageHandle state) {
        if (state_store->valid(state) && std::find(kept.begin(), kept.end(), state) == kept.end()) {
            kept.push_back(state);
        }
    };
    const auto keep_all = [&](const SequenceState& sequence) {
        const bool replaces = &sequence == &capturing;
        if (sequence.rewrite_state &&
            !(replaces && replacements.states[0] == *sequence.rewrite_state)) {
            keep(*sequence.rewrite_state);
        }
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            if (!(replaces && replacements.states[1] == anchor.state)) { keep(anchor.state); }
        }
    };
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] >= continuation_capacity) { continue; }
        const SequenceState& sequence = active_sequence(lane);
        keep_all(sequence);
        for (const std::uint32_t shared : sequence.shared_prefix_references) {
            keep(shared_prefix_states[shared].state);
        }
        if (sequence.branched_from) {
            const SequenceState& source = continuation_states[*sequence.branched_from];
            keep(source.state.read);
            keep_all(source);
        }
    }
    return static_cast<std::uint32_t>(kept.size());
}

// A move takes a Host slot, and pressure may be what frees it.
std::pair<detail::PhysicalResources, std::uint32_t>
ProgramImpl::peak_with_moves(const detail::CheckpointMovePlan& plan,
                             const detail::PhysicalDelta& pressure,
                             std::span<const std::uint32_t> movable) const {
    detail::PhysicalDelta delta = pressure;
    const auto peak             = [&] {
        return positive_resource_difference(checked_resource_sum(plan.peak_before, delta.added),
                                                        delta.removed);
    };
    const std::uint32_t moves =
        state_store ? checkpoints_to_move(peak().device.images, state_store->device_free(), movable)
                    : 0U;
    const auto moved = movable.first(moves);
    delta.removed    = checked_resource_sum(
        delta.removed,
        {.device = {.images = {.count      = moves,
                                  .ring_pages = std::accumulate(moved.begin(), moved.end(), 0U)}}});
    delta.added.host.state_slots += moves;
    return {peak(), moves};
}

void ProgramImpl::plan_checkpoint_moves(detail::PhysicalDemand& demand,
                                        detail::CheckpointMovePlan& plan,
                                        const detail::PhysicalDelta& pressure) const {
    const auto [peak, moves]        = peak_with_moves(plan, pressure, plan.movable);
    demand.physical_peak_additional = peak;
    plan.transfers.clear();
    if (moves == 0) { return; }
    TransferWork work = state_image_transfer_work(state_images->host_layout());
    work.payload_bytes *= moves;
    work.copy_operations *= moves;
    plan.transfers.push_back({
        .resource   = runtime::ContextResourceClass::State,
        .direction  = runtime::ContextTransferDirection::DeviceToHost,
        .units      = moves,
        .page_count = 0,
        .work       = work,
    });
}

detail::PhysicalResources
ProgramImpl::materialization_deficit(const ResourceCandidateState& admission) const {
    // Pressure is relative to this candidate's real peak. Treating every dimension as scarce
    // would forbid Device-to-Host demotion even when Host capacity is available.
    const detail::PhysicalResources required =
        checked_resource_sum(physical_occupancy(), admission.demand.physical_peak_additional);
    return positive_resource_difference(required, admission_capacity());
}

detail::PhysicalResources
ProgramImpl::guided_materialization_deficit(const ResourceCandidateState& admission,
                                            const detail::PhysicalDelta& pressure) const {
    // Pressure acts on the candidate's complete peak, not on its already-clamped deficit.  Applying
    // a demotion directly to a zero Host deficit would otherwise manufacture Host pressure even
    // when the arena has ample slack and steer the heuristic toward unnecessary destruction.
    // A checkpoint that pressure takes off the Device leaves an image free, and there is one fewer
    // to move; the composed candidate counts them one by one.
    const detail::CheckpointMovePlan& moves = admission.checkpoint_moves;
    const std::span<const std::uint32_t> movable =
        std::span(moves.movable)
            .subspan(
                std::min<std::size_t>(moves.movable.size(), pressure.removed.device.images.count));
    const detail::PhysicalResources required =
        checked_resource_sum(physical_occupancy(), peak_with_moves(moves, pressure, movable).first);
    return positive_resource_difference(required, admission_capacity());
}

bool ProgramImpl::physical_peak_fits(detail::PhysicalResources peak) const noexcept {
    const detail::PhysicalResources occupied = physical_occupancy();
    const detail::PhysicalResources limits   = admission_capacity();
    const auto fits_u32 = [](std::uint32_t used, std::uint32_t added, std::uint32_t capacity) {
        return added <= capacity && used <= capacity - added;
    };
    const auto fits_size = [](std::size_t used, std::size_t added, std::size_t capacity) {
        return added <= capacity && used <= capacity - added;
    };
    return fits_u32(occupied.device.active_lanes, peak.device.active_lanes,
                    limits.device.active_lanes) &&
           fits_u32(occupied.device.images.count, peak.device.images.count,
                    limits.device.images.count) &&
           fits_u32(occupied.device.images.ring_pages, peak.device.images.ring_pages,
                    limits.device.images.ring_pages) &&
           fits_u32(occupied.device.main_kv_pages, peak.device.main_kv_pages,
                    limits.device.main_kv_pages) &&
           fits_u32(occupied.device.backend_kv_pages, peak.device.backend_kv_pages,
                    limits.device.backend_kv_pages) &&
           fits_u32(occupied.host.state_slots, peak.host.state_slots, limits.host.state_slots) &&
           fits_size(occupied.host.kv_bytes, peak.host.kv_bytes, limits.host.kv_bytes);
}

bool ProgramImpl::checkpoint_tail_hidden_valid(const SequenceState& sequence,
                                               std::optional<runtime::CheckpointRef> checkpoint) {
    if (!checkpoint) { throw std::logic_error("private restore has no selected checkpoint"); }
    switch (checkpoint->kind) {
    case runtime::CheckpointKind::SessionEndpoint:
        return sequence.endpoint_valid && sequence.tail_hidden_valid;
    case runtime::CheckpointKind::TurnClosure:
    case runtime::CheckpointKind::ResponseReplay:
        return sequence.rewrite_checkpoint.valid &&
               sequence.rewrite_checkpoint.frontier == checkpoint->frontier &&
               sequence.rewrite_checkpoint.tail_hidden_valid;
    case runtime::CheckpointKind::LongAnchor:
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            if (anchor.frontier == checkpoint->frontier && anchor.ordinal == checkpoint->ordinal) {
                return anchor.tail_hidden_valid;
            }
        }
        return false;
    case runtime::CheckpointKind::SharedStablePrefix:
        break;
    }
    throw std::logic_error("private restore selected a shared checkpoint");
}

StateImageHandle
ProgramImpl::selected_state(const SequenceState& sequence, ReusePath reuse,
                            std::optional<runtime::CheckpointRef> checkpoint) const {
    if (is_endpoint_reuse(reuse)) {
        if (!sequence.endpoint_valid || !state_store->valid(sequence.state.read)) {
            throw std::logic_error("private endpoint StateImage is stale");
        }
        return sequence.state.read;
    }
    if (is_rewrite_checkpoint_restore(reuse) && sequence.rewrite_state &&
        state_store->valid(*sequence.rewrite_state)) {
        return *sequence.rewrite_state;
    }
    if (reuse == ReusePath::PrivateLongAnchor) {
        if (!checkpoint || checkpoint->kind != runtime::CheckpointKind::LongAnchor) {
            throw std::logic_error("long-anchor materialization has no selected checkpoint");
        }
        const auto anchor = std::find_if(sequence.long_anchors.begin(), sequence.long_anchors.end(),
                                         [&](const LongAnchorCheckpoint& candidate) {
                                             return candidate.frontier == checkpoint->frontier &&
                                                    candidate.ordinal == checkpoint->ordinal;
                                         });
        if (anchor != sequence.long_anchors.end() && state_store->valid(anchor->state)) {
            return anchor->state;
        }
    }
    throw std::logic_error("materialization path has no selected StateImage");
}

std::uint32_t
ProgramImpl::consumed_state_references(const SequenceState& sequence, StateImageHandle state,
                                       RewriteCheckpointDisposition rewrite_disposition,
                                       std::uint32_t reuse_base) noexcept {
    std::uint32_t references = 0;
    if (rewrite_disposition != RewriteCheckpointDisposition::RetainExisting &&
        sequence.rewrite_state && *sequence.rewrite_state == state) {
        ++references;
    }
    for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
        if (anchor.frontier > reuse_base && anchor.state == state) { ++references; }
    }
    return references;
}

std::uint32_t
ProgramImpl::selected_state_consumed_references(const SequenceState& sequence, ReusePath reuse,
                                                RewriteCheckpointDisposition rewrite_disposition,
                                                std::optional<runtime::CheckpointRef> checkpoint,
                                                std::uint32_t reuse_base) const {
    const StateImageHandle selected = selected_state(sequence, reuse, checkpoint);
    if (is_rewrite_checkpoint_restore(reuse) &&
        (!sequence.rewrite_state || *sequence.rewrite_state != selected)) {
        throw std::logic_error("selected rewrite StateImage is unavailable");
    }
    const std::uint32_t consumed_references =
        consumed_state_references(sequence, selected, rewrite_disposition, reuse_base);
    const std::uint32_t references = state_store->checkpoint_references(selected);
    if (consumed_references > references) {
        throw std::logic_error("selected StateImage reference inventory is inconsistent");
    }
    return consumed_references;
}

bool ProgramImpl::selected_state_requires_fork(const SequenceState& sequence, ReusePath reuse,
                                               RewriteCheckpointDisposition rewrite_disposition,
                                               std::optional<runtime::CheckpointRef> checkpoint,
                                               std::uint32_t reuse_base) const {
    const StateImageHandle selected = selected_state(sequence, reuse, checkpoint);
    return state_store->checkpoint_references(selected) !=
           selected_state_consumed_references(sequence, reuse, rewrite_disposition, checkpoint,
                                              reuse_base);
}

// Every lane admits into a Device state slot of its own (a restore or a prefill). Without a Host
// tier to move it to, an optional state that an active lane keeps on the Device (a retained rewrite
// checkpoint, a sparse anchor) is no pressure victim while the lane runs, so it holds its slot
// against the free lanes. Gemma 4 31B at C=4 on a 16 GB card has as many Device state slots as
// lanes: its first restore kept the rewrite copy on the Device, and the fourth request waited 2-3 s
// for a running one to end.
bool ProgramImpl::device_slot_spare_for_optional_state() const noexcept {
    if (host_state_images != nullptr) { return true; }
    std::uint64_t held = static_cast<std::uint64_t>(max_concurrency) + 1U;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (requests[lane].lifecycle != Lifecycle::Empty &&
            active_continuations[lane] < continuation_capacity) {
            held += checkpoint_exclusive_resources(continuation_states[active_continuations[lane]])
                        .device.images.count;
        }
    }
    return held <= state_images->slot_count();
}

bool ProgramImpl::can_retain_rewrite_checkpoint(const PreparedPromptData& prompt,
                                                const RewriteCheckpointSpec& desired,
                                                const SequenceState& sequence, ReusePath reuse,
                                                std::uint32_t reuse_base) const {
    if (!sequence.rewrite_checkpoint.valid || !sequence.rewrite_state ||
        !state_store->valid(*sequence.rewrite_state) ||
        !qwen3_5::detail::prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                                         sequence.rewrite_checkpoint.frontier)) {
        return false;
    }
    // A turn keeps no checkpoint above the frontier it goes on from. The keys between the two are
    // cut, and a request that ends before it has read them again would leave a point without keys.
    if (sequence.rewrite_checkpoint.frontier > reuse_base) { return false; }
    if (sequence.rewrite_checkpoint.frontier == desired.frontier) { return true; }
    return is_rewrite_checkpoint_restore(reuse) &&
           sequence.rewrite_checkpoint.frontier == reuse_base && desired.frontier <= reuse_base;
}

std::uint32_t ProgramImpl::device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                  KVAddressSpaceHandle address,
                                                  std::uint32_t frontier) const {
    const std::uint32_t required = paged_kv_pages(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    std::uint32_t resident = 0;
    for (std::uint32_t page = 0; page < required; ++page) {
        if (pages.device_resident(addresses.logical_page(address, page))) { ++resident; }
    }
    return resident;
}

std::uint32_t ProgramImpl::shared_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                  KVAddressSpaceHandle address,
                                                  std::uint32_t frontier) const {
    const std::uint32_t required = paged_kv_pages(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    std::uint32_t shared = 0;
    for (std::uint32_t page = 0; page < required; ++page) {
        if (pages.address_references(addresses.logical_page(address, page)) <= 1) { continue; }
        if (page + 1U == required && frontier % static_cast<std::uint32_t>(kPagedKVPageSize) != 0) {
            continue;
        }
        ++shared;
    }
    return shared;
}

std::uint32_t ProgramImpl::shared_device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                         KVAddressSpaceHandle address,
                                                         std::uint32_t frontier) const {
    const std::uint32_t required = paged_kv_pages(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    std::uint32_t resident = 0;
    for (std::uint32_t page = 0; page < required; ++page) {
        const LogicalKVPageHandle logical = addresses.logical_page(address, page);
        if (pages.address_references(logical) > 1 && pages.device_resident(logical)) { ++resident; }
    }
    return resident;
}

bool ProgramImpl::partial_tail_cow_required(const KVAddressSpaceStore& addresses,
                                            KVAddressSpaceHandle address,
                                            std::uint32_t frontier) const {
    if (frontier == 0 || frontier % static_cast<std::uint32_t>(kPagedKVPageSize) == 0) {
        return false;
    }
    const std::uint32_t required = paged_kv_pages(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    const LogicalKVPageHandle tail = addresses.logical_page(address, required - 1U);
    return pages.address_references(tail) > 1 || !pages.device_resident(tail);
}

std::uint32_t
ProgramImpl::missing_shared_device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                   KVAddressSpaceHandle address,
                                                   std::uint32_t frontier) const {
    const std::uint32_t required = paged_kv_pages(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    std::uint32_t missing = 0;
    for (std::uint32_t page = 0; page < required; ++page) {
        const LogicalKVPageHandle logical = addresses.logical_page(address, page);
        if (pages.address_references(logical) > 1 && !pages.device_resident(logical)) { ++missing; }
    }
    return missing;
}

std::size_t ProgramImpl::host_kv_prefix_bytes(const KVAddressSpaceStore& addresses,
                                              KVAddressSpaceHandle address,
                                              std::uint32_t frontier) const noexcept {
    if (!host_kv_extents) { return 0; }
    try {
        const LogicalKVPageStore& pages =
            (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
        const std::uint32_t required_pages = paged_kv_pages(frontier);
        if (required_pages > addresses.mapped_pages(address)) { return 0; }
        std::size_t bytes = 0;
        for (std::uint32_t page = 0; page < required_pages; ++page) {
            const LogicalKVPageHandle logical = addresses.logical_page(address, page);
            if (pages.address_references(logical) > 1) { continue; }
            if (!pages.host_resident(logical)) { continue; }
            if (page + 1U == required_pages &&
                frontier % static_cast<std::uint32_t>(kPagedKVPageSize) != 0 &&
                partial_tail_cow_required(addresses, address, frontier)) {
                continue;
            }
            const std::uint32_t begin = page * static_cast<std::uint32_t>(kPagedKVPageSize);
            const std::uint32_t selected_columns =
                std::min(static_cast<std::uint32_t>(kPagedKVPageSize), frontier - begin);
            if (selected_columns != pages.committed_columns(logical)) {
                // A destructive private rewrite changes this tail page's content epoch, so its
                // old Host replica cannot remain part of the active entitlement.
                continue;
            }
            const std::size_t stride =
                host_kv_extents->view(pages.host_replica(logical).extent).layout().page_stride;
            if (stride > std::numeric_limits<std::size_t>::max() - bytes) { return 0; }
            bytes += stride;
        }
        return bytes;
    } catch (...) { return 0; }
}

qwen3_5::CheckpointSummary
ProgramImpl::checkpoint_summary(const SequenceState& sequence, runtime::CheckpointRef checkpoint,
                                StateImageHandle state, runtime::PrefillWork rebuild_work) const {
    if (!sequence.kv) { throw std::logic_error("checkpoint summary has no KV address space"); }
    if (checkpoint.frontier == 0) {
        throw std::logic_error("checkpoint summary has an empty frontier");
    }
    if (!state_store->valid(state)) {
        throw std::logic_error("checkpoint summary has a stale StateImage");
    }
    if (state_store->residency(state) == StateReplicaResidency::None) {
        throw std::logic_error("checkpoint StateImage has no published replica");
    }
    const std::uint32_t backend_frontier = backend_kv_frontier(checkpoint.frontier);
    const std::uint32_t identity_tag = static_cast<std::uint32_t>(speculative_backend) |
                                       (static_cast<std::uint32_t>(proposal_head) << 8U) |
                                       (static_cast<std::uint32_t>(kv_storage) << 16U);
    return qwen3_5::CheckpointSummary{
        .ref   = checkpoint,
        .scope = runtime::CheckpointScope::Private,
        .shortlist_key =
            {
                .digests      = sequence.prefix_digests.at(checkpoint.frontier),
                .frontier     = checkpoint.frontier,
                .identity_tag = identity_tag,
            },
        .required_kv =
            {
                .main_frontier    = checkpoint.frontier,
                .backend_frontier = backend_frontier,
                .main_pages       = paged_kv_pages(checkpoint.frontier),
                .backend_pages    = paged_kv_pages(backend_frontier),
            },
        .rebuild_work = validated_rebuild_work(rebuild_work, checkpoint.frontier),
    };
}

qwen3_5::ContinuationSummary
ProgramImpl::continuation_summary(const SequenceState& sequence) const {
    qwen3_5::ContinuationSummary summary;
    summary.long_anchors.reserve(sequence.long_anchors.size());
    populate_continuation_summary(sequence, summary);
    return summary;
}

void ProgramImpl::populate_continuation_summary(const SequenceState& sequence,
                                                qwen3_5::ContinuationSummary& summary) const {
    validate_long_anchor_ordinals(sequence.long_anchors,
                                  context_cache.max_long_anchors_per_continuation.value_or(0));
    if (summary.long_anchors.capacity() < sequence.long_anchors.size()) {
        throw std::logic_error("continuation summary backing was not reserved");
    }
    summary.endpoint.reset();
    summary.rewrite.reset();
    summary.long_anchors.clear();
    summary.active_references = 0;
    if (sequence.endpoint_valid) {
        const runtime::CheckpointRef endpoint{
            .kind     = runtime::CheckpointKind::SessionEndpoint,
            .frontier = sequence.execution_frontier,
        };
        runtime::PrefillWork endpoint_work = sequence.rebuild_work;
        summary.endpoint =
            checkpoint_summary(sequence, endpoint, sequence.state.read, endpoint_work);
    }
    if (sequence.rewrite_checkpoint.valid) {
        if (!sequence.rewrite_state) {
            throw std::logic_error("rewrite checkpoint has no StateImage");
        }
        const runtime::CheckpointRef rewrite{
            .kind     = checkpoint_kind(sequence.rewrite_checkpoint.kind),
            .frontier = sequence.rewrite_checkpoint.frontier,
        };
        summary.rewrite = checkpoint_summary(sequence, rewrite, *sequence.rewrite_state,
                                             sequence.rewrite_checkpoint.rebuild_work);
    }
    for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
        summary.long_anchors.push_back(
            checkpoint_summary(sequence,
                               runtime::CheckpointRef{.kind = runtime::CheckpointKind::LongAnchor,
                                                      .frontier = anchor.frontier,
                                                      .ordinal  = anchor.ordinal},
                               anchor.state, anchor.rebuild_work));
    }
    if (!summary.endpoint && !summary.rewrite && summary.long_anchors.empty()) {
        throw std::logic_error("private continuation has no checkpoint");
    }
    const auto* begin = continuation_states.data();
    const auto* end   = begin + continuation_capacity;
    if (&sequence >= begin && &sequence < end) {
        const std::size_t index = static_cast<std::size_t>(&sequence - begin);
        summary.active_references =
            continuation_slots[index].role == ContinuationSlotRole::Active ? 1U : 0U;
    }
}

qwen3_5::SharedPrefixSummary
ProgramImpl::shared_prefix_summary(const SharedPrefixState& shared) const {
    if (!shared.kv || !shared.identity || shared.frontier == 0 ||
        !state_store->valid(shared.state)) {
        throw std::logic_error("shared-prefix summary source is incomplete");
    }
    if (state_store->residency(shared.state) == StateReplicaResidency::None) {
        throw std::logic_error("shared-prefix StateImage has no published replica");
    }
    return qwen3_5::SharedPrefixSummary{
        .checkpoint =
            {
                .ref =
                    {
                        .kind     = runtime::CheckpointKind::SharedStablePrefix,
                        .frontier = shared.frontier,
                    },
                .scope         = runtime::CheckpointScope::Shared,
                .shortlist_key = shared.identity->shortlist_key,
                .required_kv =
                    {
                        .main_frontier    = shared.frontier,
                        .backend_frontier = shared.backend_frontier,
                        .main_pages       = paged_kv_pages(shared.frontier),
                        .backend_pages    = paged_kv_pages(shared.backend_frontier),
                    },
                .rebuild_work = validated_rebuild_work(shared.rebuild_work, shared.frontier),
            },
        .active_references = shared.active_references,
    };
}

PrefillProgress ProgramImpl::advance_prefill(SequenceHandle sequence,
                                             runtime::ExecutionTiming* failed_timing,
                                             runtime::TokenMaskSource* masks, std::uint32_t widest,
                                             std::span<const SequenceHandle> beside) {
    if (pending_transaction_ || !valid_sequence(sequence)) {
        throw std::logic_error("prefill sequence capability is invalid");
    }
    struct ActiveMaskScope {
        ProgramImpl& program;
        ~ActiveMaskScope() { program.active_masks = nullptr; }
    } mask_scope{*this};
    active_masks = masks;
    const std::uint32_t lane = ContractAccess::lane(sequence).value;
    if (requests[lane].lifecycle != Lifecycle::Prefilling) {
        throw std::logic_error("prefill advance requires a prefilling sequence");
    }
    if (!beside.empty()) {
        std::vector<std::uint32_t> lanes{lane};
        for (const SequenceHandle other : beside) {
            lanes.push_back(ContractAccess::lane(other).value);
        }
        if (joint_prefill_tokens(sequence) == 0 ||
            std::any_of(beside.begin(), beside.end(), [&](const SequenceHandle other) {
                return joint_prefill_tokens(other) == 0;
            })) {
            throw std::logic_error("a sequence cannot share its prefill call");
        }
        prefill_joint(lanes);
    }
    try {
        const auto& prefill = requests[lane].prefill;
        // An image's units end where its encoder does.
        const bool narrower =
            widest != 0 && widest < prefill_chunk && prefill && !prefill->vision &&
                              !prefill->ahead && !prefill->joint;
        const std::uint64_t units = narrower ? prefill_units_left(*prefill, prefill->cursor) : 0;
        runtime::PrefillStepResult step =
            advance_prefill_raw(lane, narrower ? widest : prefill_chunk, failed_timing);
        if (failed_timing != nullptr) { *failed_timing += step.timing; }
        PrefillProgress progress = wrap_prefill(lane, std::move(step));
        const auto& staged       = requests[lane].prefill;
        if (narrower && !progress.complete && staged && !staged->ahead) {
            progress.service_units = units - prefill_units_left(*staged, staged->cursor);
        }
        progress.holds_vision_handoff = !progress.complete && staged && staged->vision &&
                                        staged->vision->active_handoff_bytes() != 0;
        return progress;
    } catch (...) {
        const Clock::time_point cleanup_started = Clock::now();
        clear_execution_failure_lanes(std::span<const std::uint32_t>(&lane, 1));
        if (failed_timing != nullptr) {
            failed_timing->post_host_ns += elapsed_ns(cleanup_started);
        }
        throw;
    }
}

bool ProgramImpl::can_clear_lane_strict(const SequenceState& sequence) const {
    const auto* begin = continuation_states.data();
    const auto* end   = begin + continuation_capacity;
    if (&sequence < begin || &sequence >= end || !state_store || !text_kv_addresses ||
        !text_kv_pages || !sequence.kv) {
        return false;
    }
    const std::uint32_t continuation = static_cast<std::uint32_t>(&sequence - begin);
    if (continuation_slots[continuation].role != ContinuationSlotRole::Active ||
        !text_kv_addresses->can_release_after_deactivate(sequence.kv->text) ||
        (sequence.kv->backend &&
         (!backend_kv_addresses || !backend_kv_pages ||
          !backend_kv_addresses->can_release_after_deactivate(*sequence.kv->backend)))) {
        return false;
    }

    for (std::size_t position = 0; position < sequence.shared_prefix_references.size();
         ++position) {
        const std::uint32_t index = sequence.shared_prefix_references[position];
        if (index >= shared_prefix_capacity ||
            shared_prefix_slots[index].role != SharedPrefixSlotRole::Catalogued) {
            return false;
        }
        const std::uint32_t required = static_cast<std::uint32_t>(std::count(
            sequence.shared_prefix_references.begin(),
            sequence.shared_prefix_references.begin() + static_cast<std::ptrdiff_t>(position + 1U),
            index));
        if (shared_prefix_states[index].active_references < required) { return false; }
    }

    // The source of a pending fork is another owner's or, after a capture, the lane's own.
    if (!state_store->valid(sequence.state.read) || !state_store->valid(sequence.state.write) ||
        (sequence.state.fork_pending &&
         !state_store->can_abort_fork(sequence.state.read, sequence.state.write))) {
        return false;
    }
    enum class ForkEndpoint : std::uint8_t { None, Source, Destination };
    const auto validate_state = [&](StateImageHandle handle, bool release_object,
                                    ForkEndpoint fork_endpoint = ForkEndpoint::None) {
        if (!state_store->valid(handle)) { return false; }
        const std::uint32_t owned = owned_checkpoint_references(sequence, handle);
        const std::uint32_t total = state_store->checkpoint_references(handle);
        if (owned > total ||
            (owned != 0 && state_store->role(handle) != StateImageRole::CheckpointImmutable &&
             fork_endpoint != ForkEndpoint::Destination)) {
            return false;
        }
        if (!release_object || total != owned) { return true; }
        if (fork_endpoint == ForkEndpoint::Source) {
            return state_store->can_release_source_after_fork_abort(sequence.state.read,
                                                                    sequence.state.write, owned);
        }
        if (fork_endpoint == ForkEndpoint::Destination) {
            return state_store->can_release_destination_after_fork_abort(
                sequence.state.read, sequence.state.write, owned);
        }
        return state_store->can_release_after_checkpoint_references(handle, owned);
    };
    const auto duplicates_binding = [&](StateImageHandle handle) {
        return handle == sequence.state.read || handle == sequence.state.write;
    };

    if (!validate_state(sequence.state.read,
                        !sequence.state.read_has_external_owner() ||
                            sequence.state.read == sequence.state.write,
                        sequence.state.fork_pending ? ForkEndpoint::Source : ForkEndpoint::None)) {
        return false;
    }
    if (sequence.state.write != sequence.state.read &&
        !validate_state(sequence.state.write, true,
                        sequence.state.fork_pending ? ForkEndpoint::Destination
                                                    : ForkEndpoint::None)) {
        return false;
    }
    if (sequence.rewrite_state && !duplicates_binding(*sequence.rewrite_state) &&
        !validate_state(*sequence.rewrite_state, true)) {
        return false;
    }
    for (std::size_t index = 0; index < sequence.long_anchors.size(); ++index) {
        const StateImageHandle handle = sequence.long_anchors[index].state;
        bool repeated                 = duplicates_binding(handle) ||
                        (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (std::size_t prior = 0; !repeated && prior < index; ++prior) {
            repeated = sequence.long_anchors[prior].state == handle;
        }
        if (!repeated && !validate_state(handle, true)) { return false; }
    }
    if (sequence.reserved_state) {
        const StateImageHandle handle = *sequence.reserved_state;
        bool repeated                 = duplicates_binding(handle) ||
                        (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            repeated = repeated || anchor.state == handle;
        }
        if (!repeated && !validate_state(handle, true)) { return false; }
    }
    return true;
}

void ProgramImpl::release_active_shared_references_strict(SequenceState& sequence) noexcept {
    for (const std::uint32_t index : sequence.shared_prefix_references) {
        if (index >= shared_prefix_capacity ||
            shared_prefix_slots[index].role != SharedPrefixSlotRole::Catalogued ||
            shared_prefix_states[index].active_references == 0) {
            std::terminate();
        }
        --shared_prefix_states[index].active_references;
    }
    sequence.shared_prefix_references.clear();
    sequence.branched_from.reset();
}

bool ProgramImpl::clear_lane_strict(SequenceState& sequence, RequestControl& request) noexcept {
    try {
        if (!can_clear_lane_strict(sequence)) { return false; }
    } catch (...) { return false; }
    const auto* begin                = continuation_states.data();
    const std::uint32_t continuation = static_cast<std::uint32_t>(&sequence - begin);
    release_active_shared_references_strict(sequence);
    release_active_sequence_kv_strict(sequence);
    release_active_sequence_state_strict(sequence);
    retire_continuation_slot(continuation);
    request.prefill.reset();
    request.lifecycle            = Lifecycle::Empty;
    request.pending              = {};
    request.publish_continuation = true;
    request.lease_ceiling        = 0;
    request.lease_settled        = false;
    request.lease_space_limited  = false;
    request.lease_full_target    = {};
    request.lease_minimum_target = {};
    return true;
}

void ProgramImpl::clear_execution_failure_lanes(std::span<const std::uint32_t> lanes) noexcept {
    // A concurrent resource transaction may pin or inspect these active owners. Engine-wide
    // cleanup aborts that transaction before releasing lanes, preserving the only safe order.
    if (has_context_transaction()) { return; }
    for (const std::uint32_t lane : lanes) {
        if (lane >= max_concurrency || active_continuations[lane] >= continuation_capacity) {
            continue;
        }
        clear_lane_best_effort(active_sequence(lane), requests[lane]);
        invalidate_lane(lane);
    }
}

void ProgramImpl::clear_lane_best_effort(SequenceState& sequence,
                                         RequestControl& request) noexcept {
    request.prefill.reset();
    request.lifecycle            = Lifecycle::Empty;
    request.pending              = {};
    request.publish_continuation = true;
    request.lease_ceiling        = 0;
    request.lease_settled        = false;
    request.lease_space_limited  = false;
    request.lease_full_target    = {};
    request.lease_minimum_target = {};
    const auto* begin            = continuation_states.data();
    const auto* end              = begin + continuation_capacity;
    if (&sequence >= begin && &sequence < end) {
        release_continuation_slot_best_effort(static_cast<std::uint32_t>(&sequence - begin));
    }
}

StateImageSelectors ProgramImpl::state_selectors(const SequenceState& sequence) {
    const StateImageSelectors selectors = state_slots(sequence);
    state_images->settle_folds(selectors.source, device.stream);
    return selectors;
}

void ProgramImpl::freeze_state(StateImageHandle state, std::uint32_t frontier) {
    state_images->settle_folds(state_store->physical_slot(state), device.stream);
    state_store->freeze(state, frontier);
}

void ProgramImpl::folds_launched(const LaunchRows& part) {
    ops::GdnOwedFolds* folds = state_images->owed_folds();
    if (folds == nullptr) { return; }
    for (std::size_t row = 0; row < part.size; ++row) {
        folds->folded(state_slots(active_sequence(part.lanes[row])).source);
    }
}

StateImageSelectors ProgramImpl::round_state_selectors(const SequenceState& sequence) {
    const StateImageSelectors selectors = state_slots(sequence);
    // A fork's source is a checkpoint, which owes nothing.
    if (ops::GdnOwedFolds* folds = state_images->owed_folds()) {
        folds->prepare(selectors.source, device.stream);
    }
    return selectors;
}

StateImageSelectors ProgramImpl::state_slots(const SequenceState& sequence) const {
    if (!state_store || !state_store->valid(sequence.state.read) ||
        !state_store->valid(sequence.state.write)) {
        throw std::logic_error("sequence has no active StateImage binding");
    }
    return state_store->selectors(sequence.state.read, sequence.state.write);
}

std::uint32_t ProgramImpl::owned_checkpoint_references(const SequenceState& sequence,
                                                       StateImageHandle state) const noexcept {
    std::uint32_t references = 0;
    if (sequence.rewrite_state && *sequence.rewrite_state == state) { ++references; }
    for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
        if (anchor.state == state) { ++references; }
    }
    return references;
}

std::optional<StateImageHandle> ProgramImpl::checkpoint_state(const SequenceState& sequence,
                                                              runtime::CheckpointRef checkpoint) {
    switch (checkpoint.kind) {
    case runtime::CheckpointKind::SessionEndpoint:
        return sequence.endpoint_valid ? std::optional(sequence.state.read) : std::nullopt;
    case runtime::CheckpointKind::TurnClosure:
    case runtime::CheckpointKind::ResponseReplay:
        return sequence.rewrite_state;
    case runtime::CheckpointKind::LongAnchor:
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            if (anchor.frontier == checkpoint.frontier && anchor.ordinal == checkpoint.ordinal) {
                return anchor.state;
            }
        }
        return std::nullopt;
    default:
        return std::nullopt;
    }
}

bool ProgramImpl::state_exclusive_to_sequence(const SequenceState& sequence,
                                              StateImageHandle state) const noexcept {
    if (!state_store || !state_store->valid(state)) { return false; }
    return state_store->checkpoint_references(state) ==
           owned_checkpoint_references(sequence, state);
}

void ProgramImpl::refresh_state_views(SequenceState& sequence) {
    sequence.tail_hidden               = {};
    sequence.rewrite_checkpoint_hidden = {};
    if (state_store->valid(sequence.state.read) && state_store->valid(sequence.state.write) &&
        state_store->residency(sequence.state.read) != StateReplicaResidency::HostOnly &&
        state_store->residency(sequence.state.write) != StateReplicaResidency::HostOnly) {
        const StateImageHandle committed =
            sequence.state.fork_pending ? sequence.state.read : sequence.state.write;
        sequence.tail_hidden =
            state_images->continuation_hidden_slot(state_store->physical_slot(committed));
    }
    if (sequence.rewrite_state && state_store->valid(*sequence.rewrite_state) &&
        state_store->residency(*sequence.rewrite_state) != StateReplicaResidency::HostOnly) {
        sequence.rewrite_checkpoint_hidden = state_images->continuation_hidden_slot(
            state_store->physical_slot(*sequence.rewrite_state));
    }
}

void ProgramImpl::reserve_state_entitlement(SequenceState& sequence, std::uint32_t slots,
                                            std::uint32_t kv_pages) {
    const std::uint32_t owned = sequence_exclusive_state_resources(sequence).device.images.count;
    if (slots == 0 || owned > slots) {
        throw std::logic_error("sequence StateImage entitlement is inconsistent");
    }
    if (owned == slots) { return; }
    if (slots - owned != 1 || sequence.reserved_state) {
        throw std::logic_error("sequence StateImage reservation is not a single destination");
    }
    std::optional<StateImageHandle> reserved = state_store->reserve_destination(kv_pages);
    if (!reserved) { throw std::bad_alloc(); }
    sequence.reserved_state = *reserved;
    if (sequence_exclusive_state_resources(sequence).device.images.count != slots) {
        throw std::logic_error("sequence StateImage entitlement did not materialize exactly");
    }
}

void ProgramImpl::settle_state_fork(SequenceState& sequence) {
    if (!sequence.state.fork_pending) { return; }
    if (has_context_transaction()) {
        throw std::logic_error("StateImage Fork settlement overlaps a resource transaction");
    }
    const StateImageHandle source      = sequence.state.read;
    const StateImageHandle destination = sequence.state.write;
    const bool external_source         = sequence.state.read_has_external_owner();
    state_store->commit_fork(source, destination);
    sequence.state = ActiveStateBinding{.read = destination, .write = destination};
    if (!external_source && state_store->checkpoint_references(source) == 0 &&
        !state_store->release(source)) {
        throw std::logic_error("unreferenced StateImage fork source could not be released");
    }
    refresh_state_views(sequence);
}

bool ProgramImpl::has_unsettled_state_fork() const noexcept {
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const std::uint32_t continuation = active_continuations[lane];
        if (continuation < continuation_capacity &&
            continuation_states[continuation].state.fork_pending) {
            return true;
        }
    }
    return false;
}

void ProgramImpl::release_active_sequence_state_strict(SequenceState& sequence) noexcept {
    const auto fail = []() noexcept { std::terminate(); };
    if (!state_store) { fail(); }
    try {
        if (sequence.state.fork_pending) {
            state_store->abort_fork(sequence.state.read, sequence.state.write);
        }
        if (sequence.rewrite_state) {
            state_store->release_checkpoint_reference(*sequence.rewrite_state);
        }
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            state_store->release_checkpoint_reference(anchor.state);
        }

        const auto release_if_unreferenced = [&](StateImageHandle handle, bool lifetime_owned) {
            if (!lifetime_owned || !state_store->valid(handle) ||
                state_store->checkpoint_references(handle) != 0) {
                return;
            }
            if (!state_store->release(handle)) { fail(); }
        };
        const auto duplicates_binding = [&](StateImageHandle handle) {
            return handle == sequence.state.read || handle == sequence.state.write;
        };

        release_if_unreferenced(sequence.state.write, true);
        if (sequence.state.read != sequence.state.write) {
            release_if_unreferenced(sequence.state.read, !sequence.state.read_has_external_owner());
        }
        if (sequence.rewrite_state) {
            release_if_unreferenced(*sequence.rewrite_state,
                                    !duplicates_binding(*sequence.rewrite_state));
        }
        for (std::size_t index = 0; index < sequence.long_anchors.size(); ++index) {
            const StateImageHandle handle = sequence.long_anchors[index].state;
            bool repeated                 = duplicates_binding(handle) ||
                            (sequence.rewrite_state && handle == *sequence.rewrite_state);
            for (std::size_t prior = 0; !repeated && prior < index; ++prior) {
                repeated = sequence.long_anchors[prior].state == handle;
            }
            release_if_unreferenced(handle, !repeated);
        }
        if (sequence.reserved_state) {
            const StateImageHandle handle = *sequence.reserved_state;
            bool repeated                 = duplicates_binding(handle) ||
                            (sequence.rewrite_state && handle == *sequence.rewrite_state);
            for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
                repeated = repeated || anchor.state == handle;
            }
            release_if_unreferenced(handle, !repeated);
        }
    } catch (...) { fail(); }

    sequence.state          = {};
    sequence.rewrite_state  = std::nullopt;
    sequence.reserved_state = std::nullopt;
    sequence.endpoint_valid = false;
    sequence.long_anchors.clear();
    sequence.tail_hidden               = {};
    sequence.rewrite_checkpoint_hidden = {};
}

void ProgramImpl::release_sequence_state_strict(SequenceState& sequence) noexcept {
    const auto fail = []() noexcept { std::terminate(); };
    if (!state_store || sequence.state.fork_pending) { fail(); }

    try {
        if (sequence.rewrite_state) {
            state_store->release_checkpoint_reference(*sequence.rewrite_state);
        }
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            state_store->release_checkpoint_reference(anchor.state);
        }

        const auto release_if_unreferenced = [&](StateImageHandle handle, bool lifetime_owned) {
            if (!lifetime_owned || !state_store->valid(handle) ||
                state_store->checkpoint_references(handle) != 0) {
                return;
            }
            if (!state_store->release(handle)) { fail(); }
        };
        const auto repeated_before_anchor = [&](std::size_t anchor_index, StateImageHandle handle) {
            if ((sequence.endpoint_valid &&
                 (handle == sequence.state.read || handle == sequence.state.write)) ||
                (sequence.rewrite_state && handle == *sequence.rewrite_state)) {
                return true;
            }
            for (std::size_t prior = 0; prior < anchor_index; ++prior) {
                if (sequence.long_anchors[prior].state == handle) { return true; }
            }
            return false;
        };

        if (sequence.endpoint_valid) {
            release_if_unreferenced(sequence.state.write, true);
            if (sequence.state.read != sequence.state.write) {
                release_if_unreferenced(sequence.state.read,
                                        !sequence.state.read_has_external_owner());
            }
        }
        if (sequence.rewrite_state) {
            const StateImageHandle handle = *sequence.rewrite_state;
            const bool duplicates_endpoint =
                sequence.endpoint_valid &&
                (handle == sequence.state.read || handle == sequence.state.write);
            release_if_unreferenced(handle, !duplicates_endpoint);
        }
        for (std::size_t index = 0; index < sequence.long_anchors.size(); ++index) {
            const StateImageHandle handle = sequence.long_anchors[index].state;
            release_if_unreferenced(handle, !repeated_before_anchor(index, handle));
        }
        if (sequence.reserved_state) {
            const StateImageHandle handle = *sequence.reserved_state;
            bool repeated                 = sequence.endpoint_valid &&
                            (handle == sequence.state.read || handle == sequence.state.write);
            repeated = repeated || (sequence.rewrite_state && handle == *sequence.rewrite_state);
            for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
                repeated = repeated || anchor.state == handle;
            }
            release_if_unreferenced(handle, !repeated);
        }
    } catch (...) { fail(); }

    sequence.state          = {};
    sequence.rewrite_state  = std::nullopt;
    sequence.reserved_state = std::nullopt;
    sequence.endpoint_valid = false;
    sequence.long_anchors.clear();
    sequence.tail_hidden               = {};
    sequence.rewrite_checkpoint_hidden = {};
}

void ProgramImpl::release_sequence_state(SequenceState& sequence) noexcept {
    if (!state_store) { return; }
    if (sequence.state.fork_pending && state_store->valid(sequence.state.read) &&
        state_store->valid(sequence.state.write)) {
        try {
            state_store->abort_fork(sequence.state.read, sequence.state.write);
        } catch (...) {}
    }

    try {
        if (sequence.rewrite_state && state_store->valid(*sequence.rewrite_state) &&
            state_store->checkpoint_references(*sequence.rewrite_state) != 0) {
            state_store->release_checkpoint_reference(*sequence.rewrite_state);
        }
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            if (state_store->valid(anchor.state) &&
                state_store->checkpoint_references(anchor.state) != 0) {
                state_store->release_checkpoint_reference(anchor.state);
            }
        }
    } catch (...) {}

    const auto releasable = [&](StateImageHandle handle) { return state_store->valid(handle); };
    if (releasable(sequence.state.write)) { (void)state_store->release(sequence.state.write); }
    if (!sequence.state.read_has_external_owner() && sequence.state.read != sequence.state.write &&
        releasable(sequence.state.read)) {
        (void)state_store->release(sequence.state.read);
    }
    if (sequence.rewrite_state) {
        const StateImageHandle handle = *sequence.rewrite_state;
        const bool duplicates_binding =
            handle == sequence.state.write ||
            (!sequence.state.read_has_external_owner() && handle == sequence.state.read);
        if (!duplicates_binding && releasable(handle)) { (void)state_store->release(handle); }
    }
    for (std::size_t index = 0; index < sequence.long_anchors.size(); ++index) {
        const StateImageHandle handle = sequence.long_anchors[index].state;
        bool duplicate =
            handle == sequence.state.write ||
            (!sequence.state.read_has_external_owner() && handle == sequence.state.read) ||
            (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (std::size_t previous = 0; !duplicate && previous < index; ++previous) {
            duplicate = sequence.long_anchors[previous].state == handle;
        }
        if (!duplicate && releasable(handle)) { (void)state_store->release(handle); }
    }
    if (sequence.reserved_state) {
        const StateImageHandle handle = *sequence.reserved_state;
        bool duplicate =
            handle == sequence.state.write ||
            (!sequence.state.read_has_external_owner() && handle == sequence.state.read) ||
            (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            duplicate = duplicate || anchor.state == handle;
        }
        if (!duplicate && releasable(handle)) { (void)state_store->release(handle); }
    }
    sequence.state          = {};
    sequence.rewrite_state  = std::nullopt;
    sequence.reserved_state = std::nullopt;
    sequence.endpoint_valid = false;
    sequence.long_anchors.clear();
    sequence.tail_hidden               = {};
    sequence.rewrite_checkpoint_hidden = {};
}

void ProgramImpl::release_active_shared_references(SequenceState& sequence) noexcept {
    for (const std::uint32_t index : sequence.shared_prefix_references) {
        if (index >= shared_prefix_capacity ||
            shared_prefix_slots[index].role != SharedPrefixSlotRole::Catalogued ||
            shared_prefix_states[index].active_references == 0) {
            continue;
        }
        --shared_prefix_states[index].active_references;
    }
    sequence.shared_prefix_references.clear();
    sequence.branched_from.reset();
}

qwen3_5::PagedKVCache* ProgramImpl::backend_kv_cache() noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return decoder->mtp_cache(); }
    if (dflash && dflash->full) { return &*dflash->full; }
    return nullptr;
}

const qwen3_5::PagedKVCache* ProgramImpl::backend_kv_cache() const noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return decoder->mtp_cache(); }
    if (dflash && dflash->full) { return &*dflash->full; }
    return nullptr;
}

std::uint32_t ProgramImpl::backend_kv_frontier(std::uint32_t main_frontier) const noexcept {
    return backend_kv_cache() != nullptr
               ? detail::backend_frontier_at(speculative_backend, main_frontier)
               : 0U;
}

std::uint32_t ProgramImpl::backend_kv_valid(const SequenceState& sequence) const noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) {
        return backend_kv_cache() != nullptr ? sequence.mtp_kv_valid : 0U;
    }
    if (is_masked_draft_backend(speculative_backend)) {
        return backend_kv_cache() != nullptr ? sequence.dflash_context_frontier : 0U;
    }
    return 0;
}

void ProgramImpl::resize_sequence_kv_entitlement(SequenceState& sequence, std::uint32_t text_pages,
                                                 std::uint32_t backend_pages) {
    if (!sequence.kv || text_pages == 0 ||
        (sequence.kv->backend.has_value() != (backend_pages != 0))) {
        throw std::invalid_argument("KV resize entitlement does not match the sequence bundle");
    }
    text_kv_addresses->resize_entitlement(sequence.kv->text, text_pages);
    if (sequence.kv->backend) {
        backend_kv_addresses->resize_entitlement(*sequence.kv->backend, backend_pages);
    }
}

void ProgramImpl::bind_sequence_kv(SequenceState& sequence) {
    if (!sequence.kv) { throw std::logic_error("KV allocation bundle is unavailable"); }
    const std::int32_t row = static_cast<std::int32_t>(sequence.lane);
    const bool text_active = text_kv_addresses->active(sequence.kv->text);
    const bool backend_active =
        sequence.kv->backend && backend_kv_addresses->active(*sequence.kv->backend);
    if (sequence.kv->backend && text_active != backend_active) {
        throw std::logic_error("KV address-space activation is not bundle-atomic");
    }
    try {
        if (!text_active) {
            text_kv_addresses->activate(sequence.kv->text,
                                        text_kv_addresses->mapped_pages(sequence.kv->text), row,
                                        device.stream);
            if (sequence.kv->backend) {
                backend_kv_addresses->activate(
                    *sequence.kv->backend,
                    backend_kv_addresses->mapped_pages(*sequence.kv->backend), row, device.stream);
            }
        }
        publish_kv_rows(sequence);
    } catch (...) {
        if (!text_active) {
            if (sequence.kv->backend && backend_kv_addresses->active(*sequence.kv->backend)) {
                backend_kv_addresses->deactivate(*sequence.kv->backend);
            }
            if (text_kv_addresses->active(sequence.kv->text)) {
                text_kv_addresses->deactivate(sequence.kv->text);
            }
        }
        throw;
    }
}

void ProgramImpl::publish_kv_rows(const SequenceState& sequence) {
    if (!sequence.kv || !text_kv_addresses->active(sequence.kv->text)) {
        throw std::logic_error("sequence has no active KV execution mapping");
    }
    const std::int32_t row = text_kv_addresses->bound_row(sequence.kv->text);
    const std::int32_t backend_row =
        sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend) : 0;
    set_device_i32(io.text_kv_table_row, row);
    set_device_i32(io.backend_kv_table_row, backend_row);
}

void ProgramImpl::unbind_sequence_kv(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    try {
        if (sequence.kv->backend && backend_kv_addresses->active(*sequence.kv->backend)) {
            backend_kv_addresses->deactivate(*sequence.kv->backend);
        }
    } catch (...) {}
    try {
        if (text_kv_addresses->active(sequence.kv->text)) {
            text_kv_addresses->deactivate(sequence.kv->text);
        }
    } catch (...) {}
}

void ProgramImpl::ensure_sequence_kv_lease(SequenceState& sequence, std::uint32_t main_tokens,
                                           std::uint32_t backend_tokens) {
    // Only a decoding sequence grows its lease: admission and prefill hold exactly the
    // entitlement their plan declared. A settled lease waits for resume_device_kv_lease.
    RequestControl& request = requests[sequence.lane];
    if (kv_lease_window == 0 || request.lifecycle != Lifecycle::Active || request.lease_settled) {
        return;
    }
    const std::uint32_t cushion    = kv_lease_cushion_pages();
    const std::uint32_t text_pages = text_kv_addresses->entitlement(sequence.kv->text);
    const std::uint32_t backend_pages =
        sequence.kv->backend ? backend_kv_addresses->entitlement(*sequence.kv->backend) : 0U;
    const std::uint32_t ring_pages = state_store->device_images(sequence.state.write).ring_pages;
    // The most the sequence can use: every frontier up to its ceiling, and the drafts a round may
    // still verify past it. A lease holding that needs no cushion beyond it.
    const std::uint32_t backend_ceiling = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        capacity, static_cast<std::uint64_t>(request.lease_ceiling) + 2ULL * draft_window + 1ULL));
    const std::uint32_t reach           = paged_kv_pages(backend_ceiling);
    const bool main_thin = text_pages < reach && paged_kv_pages(main_tokens) + cushion > text_pages;
    const bool backend_thin = sequence.kv->backend.has_value() && backend_tokens != 0 &&
                              backend_pages < reach &&
                              paged_kv_pages(backend_tokens) + cushion > backend_pages;
    const auto ring_pages_for = [&](std::uint32_t tokens) {
        return state_store->image_for(ring_lease_pages(tokens)).ring_pages;
    };
    const std::uint32_t ring_reach = ring_pages_for(request.lease_ceiling);
    const bool ring_thin           = ring_pages < std::min(ring_reach, ring_pages_for(main_tokens));
    if (!main_thin && !backend_thin && !ring_thin) { return; }

    const auto target = [reach](std::uint32_t pool, std::uint32_t held, std::uint32_t wanted) {
        return std::min(pool, std::max(held, std::min(reach, wanted)));
    };
    const auto page    = static_cast<std::uint32_t>(kPagedKVPageSize);
    const auto targets = [&](std::uint32_t extra_tokens) {
        qwen3_5::DeviceKVPages out;
        out.main = main_thin || backend_thin
                       ? target(text_kv_pages->physical_pool().capacity_pages(), text_pages,
                                paged_kv_pages(
                                    std::min(request.lease_ceiling, main_tokens + extra_tokens)) +
                                    cushion)
                       : text_pages;
        if (sequence.kv->backend) {
            out.backend =
                backend_thin
                    ? target(
                          backend_kv_pages->physical_pool().capacity_pages(), backend_pages,
                          paged_kv_pages(std::min(backend_ceiling, backend_tokens + extra_tokens)) +
                              cushion)
                    : backend_pages;
        }
        // A page of positions at a time: what one lane does not need yet, another may.
        out.ring =
            ring_thin ? std::min(ring_reach, ring_pages_for(main_tokens + page)) : ring_pages;
        return out;
    };
    const auto grow = [&](qwen3_5::DeviceKVPages wanted) {
        if ((main_thin && wanted.main <= text_pages) ||
            (backend_thin && wanted.backend <= backend_pages)) {
            return false;
        }
        if (!state_store->resize_rings(sequence.state.write, wanted.ring)) {
            throw std::bad_alloc();
        }
        try {
            resize_sequence_kv_entitlement(sequence, wanted.main, wanted.backend);
        } catch (...) {
            (void)state_store->resize_rings(sequence.state.write, ring_pages);
            throw;
        }
        return true;
    };
    // A full window first; a pool that cannot spare one may still spare two page groups or one.
    // While an admission is in flight its planned pages stay its own: the lease settles as one the
    // pools cannot extend, and resumes once the admission has reserved them.
    const bool admission_in_flight   = has_context_transaction();
    bool space_limited               = admission_in_flight;
    for (const std::uint32_t extra_tokens : {std::max(kv_lease_window, prefill_chunk), 2U * page,
                                             page}) {
        if (admission_in_flight) { break; }
        try {
            if (grow(targets(extra_tokens))) { return; }
        } catch (const std::bad_alloc&) { space_limited = true; }
    }
    // A lease that already holds what the request reserves without one (kv_lease_window 0: its
    // prompt and every output token, and an MTP head's draft lookahead, as request_plan sizes
    // them) decodes as it would there: its growth past that is cushion the pools could not spare,
    // not a shortfall, and must not end the answer before its output limit. Under a context cache
    // that fills the pool (one 24K request at C1, 32K pages) it did, 1 to 19 tokens short.
    const std::uint32_t unleased_main = paged_kv_pages(request.lease_ceiling);
    std::uint32_t unleased_backend    = 0;
    if (sequence.kv->backend) {
        unleased_backend =
            paged_kv_pages(speculative_backend == SpeculativeBackend::Mtp
                               ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                     capacity, static_cast<std::uint64_t>(request.lease_ceiling) +
                                                   draft_window - 1ULL))
                               : request.lease_ceiling);
    }
    if (text_pages >= unleased_main && backend_pages >= unleased_backend &&
        ring_pages >= state_store->image_for(unleased_main).ring_pages) {
        return;
    }
    // The pools cannot extend it: the sequence settles where its lease still covers a launch
    // (device_kv_lease_settlement_tokens), unless the engine frees cached context first.
    request.lease_settled        = true;
    request.lease_space_limited  = space_limited;
    request.lease_full_target    = targets(std::max(kv_lease_window, prefill_chunk));
    request.lease_minimum_target = targets(page);
}

std::optional<std::uint32_t>
ProgramImpl::device_kv_lease_settlement_tokens(SequenceHandle sequence,
                                               std::uint32_t forced_span_tokens) const noexcept {
    if (!valid_sequence(sequence)) { return std::nullopt; }
    const std::uint32_t lane = ContractAccess::lane(sequence).value;
    if (lane >= max_concurrency || !requests[lane].lease_settled) { return std::nullopt; }
    const SequenceState& state = active_sequence(lane);
    if (!state.kv) { return std::nullopt; }
    // Kept unused: the widest launch past the frontier, and a forced control span.
    const std::uint32_t step = std::max(draft_window + 1U, forced_span_tokens);
    const auto covered_tokens = [](std::uint32_t pages) {
        return pages * static_cast<std::uint32_t>(kPagedKVPageSize);
    };
    std::uint32_t covered = covered_tokens(text_kv_addresses->entitlement(state.kv->text));
    if (state.kv->backend) {
        // The backend runs a draft window ahead of the text frontier.
        const std::uint32_t backend =
            covered_tokens(backend_kv_addresses->entitlement(*state.kv->backend));
        covered = std::min(covered, backend > draft_window ? backend - draft_window : 0U);
    }
    // A ring that is not whole holds the positions up to its pages' end.
    const std::uint32_t ring = state_store->device_images(state.state.write).ring_pages;
    if (ring < state_store->image_for(paged_kv_pages(capacity)).ring_pages) {
        covered = std::min(covered, covered_tokens(ring));
    }
    const std::uint32_t frontier = state.execution_frontier;
    const std::uint32_t slack    = covered > frontier + step ? covered - frontier - step : 0U;
    const std::uint32_t forced   = forced_span_tokens == 0 ? 0U : forced_span_tokens + 1U;
    return std::max({1U, slack, forced});
}

std::optional<qwen3_5::DeviceKVLeaseShortfall>
ProgramImpl::device_kv_lease_shortfall(SequenceHandle sequence) const noexcept {
    if (!valid_sequence(sequence)) { return std::nullopt; }
    const std::uint32_t lane = ContractAccess::lane(sequence).value;
    if (lane >= max_concurrency) { return std::nullopt; }
    const RequestControl& request = requests[lane];
    if (!request.lease_settled || !request.lease_space_limited) { return std::nullopt; }
    const SequenceState& state = active_sequence(lane);
    if (!state.kv) { return std::nullopt; }
    const auto missing = [](std::uint32_t wanted, std::uint32_t held, std::uint32_t free) {
        const std::uint32_t need = wanted > held ? wanted - held : 0U;
        return need > free ? need - free : 0U;
    };
    qwen3_5::DeviceKVLeaseShortfall out;
    const std::uint32_t text_held = text_kv_addresses->entitlement(state.kv->text);
    const std::uint32_t text_free = text_kv_pages->physical_pool().available_pages();
    out.full.main    = missing(request.lease_full_target.main, text_held, text_free);
    out.minimum.main = missing(request.lease_minimum_target.main, text_held, text_free);
    if (state.kv->backend) {
        const std::uint32_t held = backend_kv_addresses->entitlement(*state.kv->backend);
        const std::uint32_t free = backend_kv_pages->physical_pool().available_pages();
        out.full.backend    = missing(request.lease_full_target.backend, held, free);
        out.minimum.backend = missing(request.lease_minimum_target.backend, held, free);
    }
    const std::uint32_t ring_held = state_store->device_images(state.state.write).ring_pages;
    const std::uint32_t ring_free = state_store->device_free().ring_pages;
    out.full.ring                 = missing(request.lease_full_target.ring, ring_held, ring_free);
    out.minimum.ring = missing(request.lease_minimum_target.ring, ring_held, ring_free);
    return out;
}

bool ProgramImpl::resume_device_kv_lease(SequenceHandle sequence) noexcept {
    const std::optional<qwen3_5::DeviceKVLeaseShortfall> shortfall =
        device_kv_lease_shortfall(sequence);
    if (!shortfall || shortfall->minimum.main != 0 || shortfall->minimum.backend != 0 ||
        shortfall->minimum.ring != 0) {
        return false;
    }
    RequestControl& request      = requests[ContractAccess::lane(sequence).value];
    request.lease_settled        = false;
    request.lease_space_limited  = false;
    request.lease_full_target    = {};
    request.lease_minimum_target = {};
    return true;
}

bool ProgramImpl::move_checkpoints_for_rings(std::uint32_t pages) {
    if (!state_store || has_context_transaction()) { return false; }
    const std::uint32_t wanted = state_store->device_free().ring_pages + pages;
    std::vector<CheckpointMove> moves;
    order_transfers();
    std::uint32_t freed = state_store->device_free().ring_pages;
    for (const StateImageHandle state : state_store->movable_checkpoints()) {
        if (freed >= wanted) { break; }
        const std::uint32_t held = state_store->device_images(state).ring_pages;
        CheckpointMove move{.state = state, .transfer = std::nullopt};
        if (state_store->host_images(state) == 0) {
            std::optional<StateImageTransfer> transfer =
                state_store->begin_device_to_host(state, device.transfer_stream);
            if (!transfer) { continue; } // no room there: only those with a copy on Host go
            move.transfer.emplace(std::move(*transfer));
        }
        moves.push_back(std::move(move));
        freed += held;
    }
    if (moves.empty()) { return false; }
    CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
    if (state_store->copying_ahead()) { end_copy_ahead(); }
    publish_checkpoint_moves(moves);
    advance_resource_revision();
    return true;
}

bool ProgramImpl::owner_gives_way(const SequenceKVBundle& kv,
                                  std::span<const StateImageHandle> states,
                                  const qwen3_5::DeviceKVPages& lacking) const {
    const auto idle_pages = [](const KVAddressSpaceStore& addresses,
                               const LogicalKVPageStore& pages, KVAddressSpaceHandle address) {
        for (std::uint32_t page = 0; page < addresses.mapped_pages(address); ++page) {
            if (pages.idle_on_device(addresses.logical_page(address, page))) { return true; }
        }
        return false;
    };
    if (lacking.main != 0 && idle_pages(*text_kv_addresses, *text_kv_pages, kv.text)) {
        return true;
    }
    if (lacking.backend != 0 && kv.backend &&
        idle_pages(*backend_kv_addresses, *backend_kv_pages, *kv.backend)) {
        return true;
    }
    if (lacking.ring == 0) { return false; }
    const auto holds_ring = [&](StateImageHandle state) {
        return state_store->device_images(state).ring_pages != 0;
    };
    const std::vector<StateImageHandle> movable = state_store->movable_checkpoints();
    const bool moves = std::any_of(movable.begin(), movable.end(), holds_ring);
    return std::any_of(states.begin(), states.end(), [&](StateImageHandle state) {
        return holds_ring(state) || (moves && state_store->host_images(state) != 0);
    });
}

bool ProgramImpl::gives_way(const ContinuationHandle& continuation,
                            const qwen3_5::DeviceKVPages& lacking) const noexcept {
    if (!valid_continuation(continuation)) { return false; }
    const std::uint32_t index = ContractAccess::index(continuation);
    try {
        // A branch that has not made its own copy yet pins the state it reads: an owner that alone
        // holds it is not releasable then.
        if (!can_release_continuation_slot_strict(index)) { return false; }
        const SequenceState& owner = continuation_states[index];
        std::vector<StateImageHandle> states;
        if (owner.endpoint_valid) { states.push_back(owner.state.read); }
        if (owner.rewrite_state) { states.push_back(*owner.rewrite_state); }
        for (const LongAnchorCheckpoint& anchor : owner.long_anchors) {
            states.push_back(anchor.state);
        }
        return owner_gives_way(*owner.kv, states, lacking);
    } catch (...) { return false; }
}

bool ProgramImpl::gives_way(const SharedPrefixHandle& shared,
                            const qwen3_5::DeviceKVPages& lacking) const noexcept {
    if (!valid_shared_prefix(shared)) { return false; }
    const std::uint32_t index = ContractAccess::index(shared);
    try {
        if (!can_release_unused_prefix(index, SharedPrefixSlotRole::Catalogued)) { return false; }
        const SharedPrefixState& owner = shared_prefix_states[index];
        return owner_gives_way(*owner.kv, {&owner.state, 1}, lacking);
    } catch (...) { return false; }
}

void ProgramImpl::forget_source(const ContinuationHandle& continuation) noexcept {
    const std::uint32_t index = ContractAccess::index(continuation);
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] >= continuation_capacity) { continue; }
        SequenceState& sequence = continuation_states[active_continuations[lane]];
        if (sequence.branched_from == index) { sequence.branched_from.reset(); }
    }
    advance_resource_revision();
}

void ProgramImpl::forget_source(const SharedPrefixHandle& shared) noexcept {
    const std::uint32_t index = ContractAccess::index(shared);
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] >= continuation_capacity) { continue; }
        std::erase(continuation_states[active_continuations[lane]].shared_prefix_references, index);
    }
    shared_prefix_states[index].active_references = 0;
    advance_resource_revision();
}

bool ProgramImpl::drop_running_checkpoint(SequenceHandle needing) {
    if (!state_store || has_context_transaction() || !valid_sequence(needing)) { return false; }
    std::vector<SequenceState*> running;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] >= continuation_capacity) { continue; }
        running.push_back(&continuation_states[active_continuations[lane]]);
    }
    const SequenceState& own = active_sequence(ContractAccess::lane(needing).value);
    std::optional<StateImageHandle> dropped;
    for (const StateImageHandle state : state_store->device_checkpoints()) {
        std::uint32_t held = 0;
        for (const SequenceState* const sequence : running) {
            held += owned_checkpoint_references(*sequence, state);
        }
        if (held == 0 || held != state_store->checkpoint_references(state) ||
            state_store->device_images(state).ring_pages == 0) {
            continue;
        }
        const bool others = owned_checkpoint_references(own, state) == 0;
        if (others || !dropped) { dropped = state; }
        if (others) { break; }
    }
    if (!dropped) { return false; }
    for (SequenceState* const sequence : running) {
        if (sequence->rewrite_state == *dropped) {
            state_store->release_checkpoint_reference(*dropped);
            sequence->rewrite_state.reset();
            sequence->rewrite_checkpoint        = {};
            sequence->rewrite_checkpoint_hidden = {};
        }
        std::erase_if(sequence->long_anchors, [&](const LongAnchorCheckpoint& anchor) {
            if (anchor.state != *dropped) { return false; }
            state_store->release_checkpoint_reference(anchor.state);
            return true;
        });
    }
    if (!state_store->release(*dropped)) {
        throw std::logic_error("a dropped checkpoint of a running sequence remained pinned");
    }
    advance_resource_revision();
    return true;
}

qwen3_5::DeviceKVPages ProgramImpl::idle_device_kv_pages() const noexcept {
    qwen3_5::DeviceKVPages out{.main = text_kv_pages->idle_device_pages()};
    if (backend_kv_pages) { out.backend = backend_kv_pages->idle_device_pages(); }
    if (!state_store) { return out; }
    std::vector<StateImageHandle> running;
    const auto count = [&](StateImageHandle state) {
        if (state_store->valid(state) &&
            std::find(running.begin(), running.end(), state) == running.end()) {
            running.push_back(state);
        }
    };
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] >= continuation_capacity) { continue; }
        const SequenceState& sequence = continuation_states[active_continuations[lane]];
        count(sequence.state.write);
        if (sequence.state.fork_pending) { count(sequence.state.read); }
        if (sequence.reserved_state) { count(*sequence.reserved_state); }
    }
    out.ring = state_store->device_occupied().ring_pages;
    for (const StateImageHandle state : running) {
        out.ring -= state_store->device_images(state).ring_pages;
    }
    return out;
}

qwen3_5::DeviceKVPages
ProgramImpl::retained_device_kv_pages(const ContinuationHandle& continuation) const noexcept {
    if (!valid_continuation(continuation)) { return {}; }
    try {
        const detail::PhysicalResources owned =
            owner_exclusive_resources(continuation_states[ContractAccess::index(continuation)]);
        return {.main    = owned.device.main_kv_pages,
                .backend = owned.device.backend_kv_pages,
                .ring    = owned.device.images.ring_pages};
    } catch (...) { return {}; }
}

qwen3_5::DeviceKVPages
ProgramImpl::retained_device_kv_pages(const SharedPrefixHandle& shared) const noexcept {
    if (!valid_shared_prefix(shared)) { return {}; }
    try {
        const detail::PhysicalResources owned =
            owner_exclusive_resources(shared_prefix_states[ContractAccess::index(shared)]);
        return {.main    = owned.device.main_kv_pages,
                .backend = owned.device.backend_kv_pages,
                .ring    = owned.device.images.ring_pages};
    } catch (...) { return {}; }
}

void ProgramImpl::ensure_sequence_kv_mapped(SequenceState& sequence, std::uint32_t main_tokens,
                                            std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > capacity) {
        throw std::logic_error("KV materialization request is outside the sequence bundle");
    }
    if (backend_tokens != 0 && !sequence.kv->backend) {
        throw std::logic_error("backend KV materialization requested without an allocation");
    }
    ensure_sequence_kv_lease(sequence, main_tokens, backend_tokens);
    text_kv_addresses->ensure_mapped_to_tokens(sequence.kv->text, main_tokens, device.stream);
    if (backend_tokens != 0) {
        backend_kv_addresses->ensure_mapped_to_tokens(*sequence.kv->backend, backend_tokens,
                                                      device.stream);
    }
}

void ProgramImpl::commit_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                                     std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > capacity ||
        (backend_tokens != 0 && !sequence.kv->backend)) {
        throw std::logic_error("KV commit request is outside the sequence bundle");
    }
    text_kv_addresses->commit_frontier(sequence.kv->text, main_tokens);
    if (sequence.kv->backend) {
        backend_kv_addresses->commit_frontier(*sequence.kv->backend, backend_tokens);
    }
}

void ProgramImpl::trim_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                                   std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > main_tokens) {
        throw std::logic_error("KV trim request is outside the sequence bundle");
    }
    if (backend_tokens != 0 && !sequence.kv->backend) {
        throw std::logic_error("backend KV trim requested without an allocation");
    }
    text_kv_addresses->destructive_truncate(sequence.kv->text, main_tokens);
    if (sequence.kv->backend) {
        backend_kv_addresses->destructive_truncate(*sequence.kv->backend, backend_tokens);
    }
}

void ProgramImpl::release_sequence_growth_entitlement(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    try {
        text_kv_addresses->release_growth_entitlement(sequence.kv->text);
        if (sequence.kv->backend) {
            backend_kv_addresses->release_growth_entitlement(*sequence.kv->backend);
        }
    } catch (...) {}
}

void ProgramImpl::release_active_sequence_kv_strict(SequenceState& sequence) noexcept {
    if (!sequence.kv || !text_kv_addresses ||
        !text_kv_addresses->can_release_after_deactivate(sequence.kv->text) ||
        (sequence.kv->backend &&
         (!backend_kv_addresses ||
          !backend_kv_addresses->can_release_after_deactivate(*sequence.kv->backend)))) {
        std::terminate();
    }
    if (sequence.kv->backend &&
        !backend_kv_addresses->release_after_deactivate(*sequence.kv->backend)) {
        std::terminate();
    }
    if (!text_kv_addresses->release_after_deactivate(sequence.kv->text)) { std::terminate(); }
    sequence.kv.reset();
    if (host_kv_extents) { (void)host_kv_extents->release_unreferenced(); }
}

void ProgramImpl::release_sequence_kv_strict(SequenceState& sequence) noexcept {
    if (!sequence.kv || !text_kv_addresses || !text_kv_addresses->can_release(sequence.kv->text)) {
        std::terminate();
    }
    if (sequence.kv->backend &&
        (!backend_kv_addresses || !backend_kv_addresses->can_release(*sequence.kv->backend))) {
        std::terminate();
    }
    if (sequence.kv->backend && !backend_kv_addresses->release(*sequence.kv->backend)) {
        std::terminate();
    }
    if (!text_kv_addresses->release(sequence.kv->text)) { std::terminate(); }
    sequence.kv.reset();
    if (host_kv_extents) { (void)host_kv_extents->release_unreferenced(); }
}

void ProgramImpl::release_sequence_kv(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    unbind_sequence_kv(sequence);
    if (sequence.kv->backend && backend_kv_addresses) {
        (void)backend_kv_addresses->release(*sequence.kv->backend);
    }
    if (text_kv_addresses) { (void)text_kv_addresses->release(sequence.kv->text); }
    sequence.kv.reset();
    if (host_kv_extents) { (void)host_kv_extents->release_unreferenced(); }
}

qwen3_5::PagedKVCacheView ProgramImpl::text_kv_view(const SequenceState& sequence) const {
    if (!sequence.kv || !text_kv_addresses->active(sequence.kv->text)) {
        throw std::logic_error("sequence has no active KV execution mapping");
    }
    return decoder->text_kv.execution_view(text_kv_addresses->execution_row(sequence.kv->text));
}

qwen3_5::PagedKVCacheView ProgramImpl::mtp_kv_view(const SequenceState& sequence) const {
    // A drafter that reads the target's KV (Gemma 4's assistant) has no MTP KV of its own to view.
    if (speculative_backend != SpeculativeBackend::Mtp || decoder->mtp_cache() == nullptr) {
        return {};
    }
    if (!sequence.kv || !sequence.kv->backend ||
        !backend_kv_addresses->active(*sequence.kv->backend)) {
        throw std::logic_error("sequence has no active MTP KV execution mapping");
    }
    return decoder->mtp_cache()->execution_view(
        backend_kv_addresses->execution_row(*sequence.kv->backend));
}

void ProgramImpl::set_device_i32(Tensor& tensor, std::int32_t value) {
    CUDA_CHECK(
        cudaMemcpyAsync(tensor.data, &value, sizeof(value), cudaMemcpyHostToDevice, device.stream));
}

void ProgramImpl::ordered_reset(SequenceState& sequence) {
    if (!state_store->valid(sequence.state.write)) {
        throw std::logic_error("pre-reset StateImage reservation is missing");
    } else {
        if (sequence.state.fork_pending || sequence.state.read != sequence.state.write ||
            state_store->role(sequence.state.write) != StateImageRole::ActiveMutable) {
            throw std::logic_error("StateImage reset requires a private mutable destination");
        }
    }
    refresh_state_views(sequence);
    work.reset();
    set_device_i32(io.pos, 0);
    set_device_i32(io.rope_pos, 0);
    set_device_i32(io.rope_delta, 0);
    if (io.mtp) { set_device_i32(io.mtp->position, 0); }
    sequence.text_kv_valid           = 0;
    sequence.prefill_exact_frontier  = 0;
    sequence.mtp_kv_valid            = 0;
    sequence.dflash_context_frontier = 0;
}


} // namespace ninferno::models::qwen3_5::detail
