#pragma once

// A16 IQ1 gate/up. Keep the existing job layout, weight loads, scale
// application and K reduction. Change the representation of one operand.
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

using Iq1GateTile = generic::RmmaSchedule<1, 8, 1, 1>;
using Iq1RowsTile = generic::RmmaSchedule<4, 1, 1, 1>;

template <class Base, class Tile>
struct Iq1Gate : Base {
    using Run                   = typename Base::Run;
    static constexpr bool kIq1M = std::is_same_v<Base, generic::GgmlIq1MDecoder>;
    static_assert(kIq1M || std::is_same_v<Base, generic::GgmlIq1SDecoder>);
    // Pre-expand the IQ1_M selectors only when eight K warps share the
    // table. Four row warps would pay twice as much staging per thread.
    static constexpr bool kPaired    = kIq1M && Tile::kWarpsK > 1;
    static constexpr int kEntries    = Base::kTableWords;
    static constexpr int kTableWords = kPaired ? 2 * kEntries : kEntries;
    static constexpr int kThreads    = Tile::kThreads;
    static_assert(kEntries == 2048 && kEntries % kThreads == 0);

    // Every selector nibble is a byte index below 8. The grid contains
    // only 0, 1, 2 and the generated selectors only 0..5. Plain prmt
    // needs no extra masks for the sign-replicating selectors 8..15.
    __device__ static __forceinline__ unsigned pick(unsigned a, unsigned b, unsigned sel) {
        unsigned v;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(sel));
        return v;
    }

    // One selector byte per trit. The low nibble selects the low BF16
    // byte, the high nibble its high byte. For either sign of the delta
    // the outer values have high bytes BF and 3F, and the middle value
    // has low byte 00. Only the other three bytes need a sign choice.
    __device__ static __forceinline__ unsigned selectors(unsigned trits) {
        return pick(0x00512340U, 0, trits);
    }

    __device__ static __forceinline__ unsigned* table() {
        __shared__ __align__(8) unsigned words[kTableWords];
        return words;
    }

    __device__ static __forceinline__ void stage() { stage_into(table()); }

    __device__ static __forceinline__ void stage_into(unsigned* dst) {
        unsigned grid[kEntries / kThreads];
#pragma unroll
        for (int i = 0; i < kEntries / kThreads; ++i)
            grid[i] = generic::ggml_iq::kIq1sGrid[threadIdx.x + i * kThreads];
#pragma unroll
        for (int i = 0; i < kEntries / kThreads; ++i) {
            const unsigned index = threadIdx.x + i * kThreads;
            if constexpr (kPaired) {
                // IQ1_M changes delta every eight values. Stage both halves
                // together so neighboring lanes read different shared banks.
                reinterpret_cast<uint2*>(dst)[index] =
                    make_uint2(selectors(grid[i]), selectors(grid[i] >> 16));
            } else {
                dst[index] = grid[i];
            }
        }
    }

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        pair_from(r, j, lo, hi, table());
    }

    __device__ static __forceinline__ void pair_from(const Run& r, int j, unsigned& lo,
                                                     unsigned& hi, const unsigned* src) {
        const unsigned low  = ((j < 4 ? r.idx.x : r.idx.y) >> (8 * (j & 3))) & 255U;
        const unsigned side = threadIdx.x & 1U;
        unsigned idx;
        bool minus;
        if constexpr (kIq1M) {
            const unsigned nib = (j < 4 ? r.qh.x : r.qh.y) >> (8 * (j & 3));
            idx                = low | ((nib & 7U) << 8);
            minus              = (nib & 8U) != 0;
        } else {
            const unsigned word = Base::qh_word(r, j >> 1);
            const unsigned g    = 2U * (j & 1) + ((threadIdx.x >> 1) & 1U);
            idx                 = low | (((word >> (3U * g)) & 7U) << 8);
            minus               = (word & 0x8000U) != 0;
        }
        unsigned sel;
        if constexpr (kPaired) {
            sel = src[2 * idx + side];
        } else {
            sel = selectors(src[idx] >> (16U * side));
        }
        // 0x40, 0x23, 0x51 select BF60/3E00/3F90 or BF90/BE00/3F60.
        const unsigned variable = minus ? 0x00be6090U : 0x003e9060U;
        lo                      = pick(variable, 0x00003fbfU, sel);
        hi                      = pick(variable, 0x00003fbfU, sel >> 16);
    }
};

template <class Base>
struct Iq1Steps {
    template <int Threads>
    using At = Iq1Gate<Base, StepTile<Threads / 32>>;
};

template <class Base>
void launch_iq1_moe(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                    cudaStream_t stream) {
    if (launch_step_tile<Iq1Steps<Base>, kStepGateUp | kStepUp | kStepDown>(stage, schedule, args,
                                                                            grid, stream)) {
        return;
    }
    if (stage == Stage::GateUp && args.sub_tiles == 1 && build_features().mma_tensor) {
        const auto tile    = schedule_info(schedule);
        const auto matches = [&](auto t) {
            return tile.warps_m == t.kWarpsM && tile.warps_k == t.kWarpsK &&
                   tile.m_tiles == t.kMTiles && tile.n_tiles == t.kNTiles;
        };
        if (matches(Iq1GateTile{})) {
            launch_moe_schedule<Iq1Gate<Base, Iq1GateTile>, Iq1GateTile, Stage::GateUp>(args, grid,
                                                                                        stream);
            return;
        }
        if (matches(Iq1RowsTile{})) {
            launch_moe_schedule<Iq1Gate<Base, Iq1RowsTile>, Iq1RowsTile, Stage::GateUp>(args, grid,
                                                                                        stream);
            return;
        }
    }
    launch_moe<Base>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
