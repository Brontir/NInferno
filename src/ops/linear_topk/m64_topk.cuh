#pragma once

#include "ops/common/score_id_order.cuh"
#include "ops/common/top16.cuh"

#include <cub/warp/warp_merge_sort.cuh>
#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail {

// One-byte heads dequantize eight values per item. The 128-column,
// K64 tile has exactly one such item per lane with four m16n32
// warps across each row group. Keep two activation buffers so the
// next input copy can run alongside the next weight copy.
template <int TileColumns, int BlockK, int Rows>
struct M64ByteSchedule {
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    static constexpr int kActivationStages =
        Rows == 64 && TileColumns == 128 && BlockK == 64 ? 2 : 1;
#else
    static constexpr int kActivationStages = 1;
#endif
    static constexpr int kColumnWarps  = kActivationStages == 2 ? 4
                                         : TileColumns == 120   ? 3
                                         : TileColumns <= 48    ? TileColumns / 8
                                                                : 2;
    static constexpr int kWarps        = 4 * kColumnWarps;
    static constexpr int kThreads      = kWarps * 32;
    static constexpr int kBlockColumns = TileColumns;
    static_assert(kActivationStages == 1 || kThreads * 8 == 64 * BlockK);
};


// One warp reduces a 64-row tile. For wide, single-pass schedules, each
// reducer serves at least eight columns. Prune after each compare-exchange
// merge rather than ranking all 64 entries. Smaller schedules and the
// two-pass Q8 producer retain their block-merge ordering.
template <int Columns, int BlockK, int Rows = 64>
struct M64WarpTopK {
    static constexpr int kInput = Rows == 64 ? 2 : 3;
    // NINFERNO-SPECIAL(arch:sm80+): native BF16 MMA leaves a larger share
    // of the producer time in its epilogue. Older schedules keep CUB.
    // Use the build target in both host and device compilation: this
    // decision also sets the dynamic shared storage allocated at launch.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    static constexpr bool kPrune =
        Rows == 64 && Columns % 32 == 0 && Columns * BlockK * 2 >= 16 * 1024;
#else
    static constexpr bool kPrune = false;
#endif
    static constexpr int kOutput = kPrune ? 1 : kInput;
    using Sort                   = cub::WarpMergeSort<std::uint64_t, kInput, 32>;

    struct Empty {};

    using TempStorage = std::conditional_t<kPrune, Empty, typename Sort::TempStorage>;

    __device__ __forceinline__ static void select(std::uint64_t (&keys)[kInput],
                                                  TempStorage& scratch) {
        if constexpr (kPrune) {
            const auto a     = top16::sort(keys[0]);
            const auto b     = top16::sort<true>(keys[1]);
            const auto half  = top16::finish(a > b ? a : b);
            const auto other = __shfl_xor_sync(0xffffffffU, half, 31);
            keys[0]          = top16::finish(half > other ? half : other);
        } else {
            Sort(scratch).Sort(keys, ScoreIdOrderGreater{});
        }
    }
};

} // namespace ninferno::ops::detail
