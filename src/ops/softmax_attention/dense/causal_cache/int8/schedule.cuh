#pragma once

#include "ops/common/arch_limits.h"
#include "ops/common/companion_room.h"
#include "ops/softmax_attention/common/causal_geometry.h"

namespace ninferno::ops::detail {

// `Decode`: the tile of a decode graph, alone on its SM. A warp reads its rows of Q and its share
// of the new keys all at once, and the kernel beside the graph keeps its registers.
template <int TokenTile, int Warps, int KeyTile, int MinBlocks = 1, bool Decode = false,
          bool DynamicArena = true>
struct Int8KvGroupedMmaSchedule {
    static_assert(TokenTile > 0 && Warps > 0 && Warps <= 16 && MinBlocks > 0);
    static_assert(!Decode || MinBlocks == 1);
    static_assert(KeyTile == 32 || KeyTile == 64);
    static constexpr int kTokenTile     = TokenTile;
    static constexpr int kWarps         = Warps;
    static constexpr int kThreads       = Warps * 32;
    static constexpr int kKeyRows       = KeyTile;
    static constexpr int kMinBlocks     = MinBlocks;
    static constexpr bool kDecode       = Decode;
    static constexpr int kBoundThreads =
        Decode ? launch_threads_beside_companion(kThreads) : kThreads;
    static constexpr bool kDynamicArena = DynamicArena;
    static constexpr int kArenaBytes    = 4 * KeyTile * 256;

    // Two producer warps per row tile split the key tile's QK columns when that still leaves half
    // of the CTA streaming V; they meet on the row max and sum. Prompts and the invariant route
    // profile keep one of four row tiles: the sum's order is in their bytes.
    template <int RowTiles>
    static constexpr int kQkSplit = Warps >= 4 * RowTiles && (RowTiles <= 3 || Decode) ? 2 : 1;
};

// One QK warp per row tile; four PV warps split the output D axis.
template <int QueryTile = 64, int KeyTile = 64, int MaxRegisters = 120>
struct Int8KvTiledMmaSchedule {
    static_assert(QueryTile == 16 || QueryTile == 32 || QueryTile == 64);
    static_assert(KeyTile == 32 || KeyTile == 64);
    static_assert(MaxRegisters > 0 && MaxRegisters <= 255);
    static constexpr int kQueryRows       = QueryTile;
    static constexpr int kKeyRows         = KeyTile;
    static constexpr int kRowTiles        = QueryTile / 16;
    static constexpr int kDConsumers      = 4;
    static constexpr int kWarps           = kRowTiles * kDConsumers;
    static constexpr int kThreads         = kWarps * 32;
    static constexpr int kProducerWarps   = kRowTiles;
    static constexpr int kProducerThreads = kProducerWarps * 32;
    static constexpr int kMaxRegisters    = MaxRegisters;
    static constexpr int kQBytes          = QueryTile * 256;
    static constexpr int kQScaleBytes     = QueryTile * 4 * 4;
    static constexpr int kKBytes          = KeyTile * 256;
    static constexpr int kVBytes          = KeyTile * 256;
    static constexpr int kVStageBytes     = KeyTile * 256 * 2;
    static constexpr int kPBytes          = QueryTile * KeyTile * 2;
    static constexpr int kScaleBytes      = 2 * KeyTile * 4 * 2;
    static constexpr int kStatsBytes      = 2 * QueryTile * 4;
    static constexpr int kSharedBytes = kQBytes + kQScaleBytes + kKBytes + kVBytes + kVStageBytes +
                                        kPBytes + kScaleBytes + kStatsBytes;
    static_assert(kSharedBytes <= 99 * 1024);
    static constexpr bool kFitsSharedLimit =
        static_cast<std::size_t>(kSharedBytes) <= kMaxSharedBytesPerBlock;
};

// The most columns a CTA merges: causal_merge_shape.h narrows them by the call and the board.
struct Int8KvMergeSchedule {
    static constexpr int kDChunk  = 256;
    static constexpr int kThreads = 256;
};

} // namespace ninferno::ops::detail
