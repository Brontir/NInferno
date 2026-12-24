#pragma once

#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/program_impl.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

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

} // namespace ninferno::models::qwen3_5::detail
