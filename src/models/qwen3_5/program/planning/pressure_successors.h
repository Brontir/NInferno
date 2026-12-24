#pragma once

#include "core/fnv.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/program_impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

inline std::uint64_t explicit_pressure_identity(const PressureDecision& decision) noexcept {
    std::uint64_t identity = decision.shared_owner ? 0x5348415245445052ULL : 0x5052495641544550ULL;
    const auto mix         = [&](std::uint64_t value) { identity = fnv::mix(identity, value); };
    for (const PressureStateDecision change : decision.state_changes) {
        mix(static_cast<std::uint8_t>(change));
    }
    const auto mix_kv = [&](std::span<const PressureKVDecision> changes, std::uint64_t tag) {
        for (const PressureKVDecision& change : changes) {
            mix(tag);
            mix(change.begin_page);
            mix(change.page_count);
            mix(static_cast<std::uint8_t>(change.kind));
        }
    };
    mix_kv(decision.main_kv_changes, 0x4d41494eULL);
    mix_kv(decision.backend_kv_changes, 0x4241434bULL);
    return identity == 0 ? 1 : identity;
}

inline PressureDecision combine_checkpoint_and_replica_target(PressureDecision checkpoint,
                                                              PressureDecision replica) {
    if (checkpoint.dropped_checkpoints.empty() || !replica.dropped_checkpoints.empty() ||
        checkpoint.evicts_continuation || replica.evicts_continuation ||
        checkpoint.shared_owner != replica.shared_owner || !checkpoint.state_changes.empty() ||
        !checkpoint.main_kv_changes.empty() || !checkpoint.backend_kv_changes.empty()) {
        throw std::logic_error("pressure owner target composition is structurally invalid");
    }
    checkpoint.state_changes      = std::move(replica.state_changes);
    checkpoint.main_kv_changes    = std::move(replica.main_kv_changes);
    checkpoint.backend_kv_changes = std::move(replica.backend_kv_changes);
    checkpoint.effect.removed =
        checked_resource_sum(checkpoint.effect.removed, replica.effect.removed);
    checkpoint.effect.added = checked_resource_sum(checkpoint.effect.added, replica.effect.added);
    checkpoint.transfer_requirements.insert(checkpoint.transfer_requirements.end(),
                                            replica.transfer_requirements.begin(),
                                            replica.transfer_requirements.end());
    std::uint64_t identity = checkpoint.id ^ 0x434f4d42494e4544ULL;
    identity ^= replica.id + 0x9e3779b97f4a7c15ULL + (identity << 6U) + (identity >> 2U);
    checkpoint.id = identity == 0 ? 1 : identity;
    return checkpoint;
}

// The prefill between two checkpoints of one owner.
inline runtime::PrefillWork interval_rebuild_work(const CheckpointSummary& begin,
                                                  const CheckpointSummary& end,
                                                  std::uint32_t prefill_chunk) {
    if (end.ref.frontier < begin.ref.frontier ||
        end.rebuild_work.vision_items < begin.rebuild_work.vision_items ||
        end.rebuild_work.vision_patches < begin.rebuild_work.vision_patches) {
        throw std::logic_error("checkpoint rebuild interval is not monotonic");
    }
    return runtime::make_prefill_work(
        begin.ref.frontier, end.ref.frontier - begin.ref.frontier,
        end.rebuild_work.vision_items - begin.rebuild_work.vision_items,
        end.rebuild_work.vision_patches - begin.rebuild_work.vision_patches, prefill_chunk);
}

// An owner's checkpoints from the root up. A checkpoint comes back from one before it.
inline bool checkpoint_precedes(runtime::CheckpointRef left,
                                runtime::CheckpointRef right) noexcept {
    return std::tuple{left.frontier, left.kind, left.ordinal} <
           std::tuple{right.frontier, right.kind, right.ordinal};
}

// How each checkpoint of `dropped` comes back once all of them are gone.
inline std::vector<CheckpointRebuild>
checkpoint_rebuilds(const ContinuationSummary& summary,
                    std::span<const runtime::CheckpointRef> dropped, std::uint32_t prefill_chunk) {
    std::vector<const CheckpointSummary*> checkpoints;
    checkpoints.reserve(2U + summary.long_anchors.size());
    if (summary.endpoint) { checkpoints.push_back(&*summary.endpoint); }
    if (summary.rewrite) { checkpoints.push_back(&*summary.rewrite); }
    for (const CheckpointSummary& anchor : summary.long_anchors) { checkpoints.push_back(&anchor); }
    const auto is = [](runtime::CheckpointRef ref) {
        return [ref](const CheckpointSummary* checkpoint) { return checkpoint->ref == ref; };
    };
    std::vector<CheckpointRebuild> rebuilds;
    rebuilds.reserve(dropped.size());
    for (const runtime::CheckpointRef ref : dropped) {
        const auto lost = std::find_if(checkpoints.begin(), checkpoints.end(), is(ref));
        if (lost == checkpoints.end()) {
            throw std::logic_error("dropped checkpoint is not in its owner's inventory");
        }
        const CheckpointSummary* kept = nullptr;
        for (const CheckpointSummary* checkpoint : checkpoints) {
            if (checkpoint_precedes(checkpoint->ref, ref) &&
                (kept == nullptr || checkpoint_precedes(kept->ref, checkpoint->ref)) &&
                std::find(dropped.begin(), dropped.end(), checkpoint->ref) == dropped.end()) {
                kept = checkpoint;
            }
        }
        rebuilds.push_back(kept == nullptr ? CheckpointRebuild{.work = (*lost)->rebuild_work}
                                           : CheckpointRebuild{.kept = kept->ref,
                                                               .work = interval_rebuild_work(
                                                                   *kept, **lost, prefill_chunk)});
    }
    return rebuilds;
}

// The replica changes of `target` that are left once `checkpoint` is dropped and the owner keeps
// `retained`: a page that goes away with the checkpoint does not also move to Host.
inline PressureDecision changes_left_by_drop(const PressureDecision& target,
                                             runtime::CheckpointRef checkpoint,
                                             const TargetKVRequirement& retained) {
    PressureDecision left;
    left.shared_owner = target.shared_owner;
    for (const PressureStateDecision change : target.state_changes) {
        const bool endpoint = change == PressureStateDecision::DropEndpointHostDuplicate &&
                              checkpoint.kind == runtime::CheckpointKind::SessionEndpoint;
        const bool rewrite = change == PressureStateDecision::DropRewriteHostDuplicate &&
                             (checkpoint.kind == runtime::CheckpointKind::TurnClosure ||
                              checkpoint.kind == runtime::CheckpointKind::ResponseReplay);
        if (!endpoint && !rewrite) { left.state_changes.push_back(change); }
    }
    const auto clip = [](std::span<const PressureKVDecision> changes, std::uint32_t pages) {
        std::vector<PressureKVDecision> out;
        for (PressureKVDecision change : changes) {
            if (change.begin_page >= pages) { continue; }
            change.page_count = std::min(change.page_count, pages - change.begin_page);
            out.push_back(change);
        }
        return out;
    };
    left.main_kv_changes    = clip(target.main_kv_changes, retained.main_pages);
    left.backend_kv_changes = clip(target.backend_kv_changes, retained.backend_pages);
    return left;
}

// The complete targets a private owner offers next to `current` while `residual` is short: each
// checkpoint it could still drop, and its replicas moved or dropped for one resource or for all.
//   drop_option(dropped)                       what dropping these checkpoints together frees
//   replica_option(requested, retained, dropped)  `current` and the replicas that give `requested`
//                                                 out of the pages `retained` (null: all) leaves
//   replica_changes(changes)                      these changes with their effect and copies
// The first two answer nullopt where the owner has nothing to give.
template <class DropOption, class ReplicaOption, class ReplicaChanges>
[[nodiscard]] std::vector<PressureDecision>
private_pressure_successors(const ContinuationSummary& summary, PhysicalResources residual,
                            const PressureDecision* current, DropOption&& drop_option,
                            ReplicaOption&& replica_option, ReplicaChanges&& replica_changes) {
    std::vector<PressureDecision> successors;
    if (current != nullptr && current->evicts_continuation) { return successors; }
    const auto append_unique = [&](PressureDecision option) {
        if (current != nullptr && option == *current) { return; }
        if (std::find(successors.begin(), successors.end(), option) == successors.end()) {
            successors.push_back(std::move(option));
        }
    };

    const std::vector<runtime::CheckpointRef> dropped =
        current != nullptr ? current->dropped_checkpoints : std::vector<runtime::CheckpointRef>{};
    const bool changes_replicas = current != nullptr && (!current->state_changes.empty() ||
                                                         !current->main_kv_changes.empty() ||
                                                         !current->backend_kv_changes.empty());
    const auto append_checkpoint_successor = [&](runtime::CheckpointRef checkpoint) {
        if (std::find(dropped.begin(), dropped.end(), checkpoint) != dropped.end()) { return; }
        std::vector<runtime::CheckpointRef> target_drops = dropped;
        target_drops.push_back(checkpoint);
        std::optional<PressureDecision> drop =
            drop_option(std::span<const runtime::CheckpointRef>(target_drops));
        if (!drop) { return; }
        if (changes_replicas) {
            const std::optional<TargetKVRequirement> retained =
                retained_requirement_after_drops(summary, drop->dropped_checkpoints);
            if (!retained) { return; }
            PressureDecision left = changes_left_by_drop(*current, checkpoint, *retained);
            if (!left.state_changes.empty() || !left.main_kv_changes.empty() ||
                !left.backend_kv_changes.empty()) {
                drop = combine_checkpoint_and_replica_target(std::move(*drop),
                                                             replica_changes(std::move(left)));
            }
        }
        append_unique(std::move(*drop));
    };
    if (summary.endpoint) { append_checkpoint_successor(summary.endpoint->ref); }
    if (summary.rewrite) { append_checkpoint_successor(summary.rewrite->ref); }
    for (const CheckpointSummary& anchor : summary.long_anchors) {
        append_checkpoint_successor(anchor.ref);
    }

    const std::optional<TargetKVRequirement> retained =
        dropped.empty() ? std::optional<TargetKVRequirement>()
                        : retained_requirement_after_drops(summary, dropped);
    if (!dropped.empty() && !retained) { return successors; }
    std::vector<PhysicalResources> endpoints;
    endpoints.reserve(8);
    const auto endpoint = [&](PhysicalResources value) {
        if (value != PhysicalResources{} &&
            std::find(endpoints.begin(), endpoints.end(), value) == endpoints.end()) {
            endpoints.push_back(value);
        }
    };
    endpoint(residual);
    if (residual.host.state_slots != 0) {
        PhysicalResources value;
        value.host.state_slots = residual.host.state_slots;
        endpoint(value);
    }
    if (residual.device.main_kv_pages != 0) {
        PhysicalResources exact;
        exact.device.main_kv_pages = residual.device.main_kv_pages;
        endpoint(exact);
        PhysicalResources full;
        full.device.main_kv_pages = std::numeric_limits<std::uint32_t>::max();
        endpoint(full);
    }
    if (residual.device.backend_kv_pages != 0) {
        PhysicalResources exact;
        exact.device.backend_kv_pages = residual.device.backend_kv_pages;
        endpoint(exact);
        PhysicalResources full;
        full.device.backend_kv_pages = std::numeric_limits<std::uint32_t>::max();
        endpoint(full);
    }
    if (residual.host.kv_bytes != 0) {
        PhysicalResources host;
        host.host.kv_bytes = residual.host.kv_bytes;
        endpoint(host);
        PhysicalResources full_host;
        full_host.host.kv_bytes = std::numeric_limits<std::size_t>::max();
        endpoint(full_host);
    }

    for (const PhysicalResources requested : endpoints) {
        std::optional<PressureDecision> replica =
            replica_option(requested, retained ? &*retained : nullptr,
                           std::span<const runtime::CheckpointRef>(dropped));
        if (!replica) { continue; }
        if (dropped.empty()) {
            append_unique(std::move(*replica));
        } else if (std::optional<PressureDecision> drop =
                       drop_option(std::span<const runtime::CheckpointRef>(dropped))) {
            append_unique(
                combine_checkpoint_and_replica_target(std::move(*drop), std::move(*replica)));
        }
    }
    return successors;
}

} // namespace ninferno::models::qwen3_5::detail
