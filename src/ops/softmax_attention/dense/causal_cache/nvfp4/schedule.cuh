#pragma once
#include "ops/common/arch_limits.h"
#include "ops/softmax_attention/common/causal_geometry.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/slab_rule.h"

namespace ninferno::ops::detail {
// NINFERNO-SPECIAL(arch:sm75): the grouped kernel's P tile keeps 64 columns for a 32-key tile (its
// swizzle folds the row over eight 8-column chunks), which leaves 64 query rows with a 32-key stage
// at 65 KiB, over Turing's 64 KiB. A build under 99 KiB keeps 32 columns there and folds the row
// over the tile's own four chunks; the tuned layout stays everywhere else.
inline constexpr bool kNvfp4KvCompactP = kMaxSharedBytesPerBlock < 99 * 1024;

// The grouped kernel's shared memory: Q, the K/V code and FP16 stage, P, the row rescales and the
// group scales (the kernel asserts the same sum).
template <int RowTiles, int Keys, bool CompactKV>
inline constexpr int kNvfp4KvGroupedSharedBytes =
    RowTiles * 16 * 256 * 2 + (CompactKV ? 3 : 5) * Keys * 256 +
    RowTiles * 16 * (Keys == 32 && !kNvfp4KvCompactP ? 64 : Keys) * 2 + RowTiles * 16 * 4 +
    2 * Keys * 16;

template <int Tokens, int Warps, int Keys, int MinBlocks, bool Compact, bool Dynamic = true>
struct Nvfp4KvGroupedMmaSchedule {
    static_assert(Tokens > 0 && Warps > 0 && Warps <= 16 && MinBlocks > 0);
    static_assert(Keys == 32 || Keys == 64);
    static constexpr int kTokenTile = Tokens, kWarps = Warps, kThreads = Warps * 32;
    static constexpr int kKeyRows = Keys, kMinBlocks = MinBlocks;
    static constexpr bool kCompactKVStage = Compact, kDynamicArena = Dynamic;
    static constexpr int kArenaBytes = (Compact ? 3 : 5) * Keys * 256;
    static constexpr bool kSlab      = false;
    using Grouped                    = Nvfp4KvGroupedMmaSchedule;
};

// The slab kernel's schedule (slab_mma.cuh, #849): kNvfp4KvSlabWarps warps, each owning a
// kNvfp4KvSlabKeys-key slab of every Warps * SlabKeys keys with a warp-private cp.async ring of
// kNvfp4KvSlabStages stages, one CTA per SM. `Grouped` is the grouped schedule the instance takes
// otherwise; the aligned launches (the invariant route profile) keep it.
template <int Tokens, int Rows, class GroupedSchedule>
struct Nvfp4KvSlabSchedule {
    static_assert(Tokens > 0 && Rows >= Tokens && !GroupedSchedule::kSlab);
    static constexpr bool kSlab     = true;
    using Grouped                   = GroupedSchedule;
    static constexpr int kTokenTile = Tokens, kWarps = kNvfp4KvSlabWarps, kThreads = kWarps * 32;
    static constexpr int kSlabKeys = kNvfp4KvSlabKeys, kStages = kNvfp4KvSlabStages;
    static constexpr int kStageBytes = kNvfp4KvSlabStageBytes, kMinBlocks = 1;
    static constexpr int kArenaBytes = kNvfp4KvSlabArenaBytes;
    static constexpr int kRows = Rows, kSharedBytes = nvfp4_kv_slab_shared_bytes(Rows);
    static constexpr bool kFitsSharedLimit = kSharedBytes <= int(kMaxSharedBytesPerBlock);
};

struct Nvfp4KvMergeSchedule {
    static constexpr int kDChunk = 256, kThreads = 256;
};
} // namespace ninferno::ops::detail
