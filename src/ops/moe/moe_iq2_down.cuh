#pragma once

// IQ2_XS and IQ2_S register MMA GateUp, Up and Down, one subtile per job.
#include "ops/moe/moe_iq2_levels.cuh"
#include "ops/moe/moe_step_tile.cuh"
#include "ops/moe/moe_iq_prompt_down.cuh"

#include <type_traits>

namespace ninferno::ops::detail::moe {

using Iq2DownTile = generic::RmmaSchedule<4, 1, 1, 1>;

// A CTA (128 threads for Down, 256 for GateUp) expands each level nibble into the two byte
// selectors of the exact positive BF16 value. The high-byte selectors (4, 5) become (6, 7) for a
// negative value. IQ2_XS has a second table of those sign masks including parity. IQ2_S has four
// independent sign bits per lane.
template <class Base, int Threads>
struct Iq2Signs : Base {
    using Run = typename Base::Run;
    static_assert(Threads == 128 || Threads == 256);
    static constexpr bool kParity = std::is_same_v<Base, generic::GgmlIq2XsDecoder>;
    static_assert(kParity || std::is_same_v<Base, generic::GgmlIq2SDecoder> ||
                  std::is_same_v<Base, generic::GgmlIq2SFragDecoder>);
    static constexpr int kWords      = Base::kTableWords;
    static constexpr int kTableWords = kWords + (kParity && !Base::kF16 ? 256 : 0);

    __device__ static __forceinline__ unsigned* table() {
        __shared__ __align__(8) unsigned words[kTableWords];
        return words;
    }

    __device__ static __forceinline__ unsigned signs(unsigned nibble) {
        return ((nibble * 0x00204081U) & 0x01010101U) << 5;
    }

    __device__ static __forceinline__ void stage() {
        const unsigned tid = threadIdx.x;
        if constexpr (Base::kF16) {
            // FP16 requires more than eight distinct operand bytes. Keep its
            // original decoder and use the known CTA size to unroll the copy.
            const auto* src = kParity ? generic::ggml_iq::kIq2xsGrid : generic::ggml_iq::kIq2sGrid;
            unsigned grid[kWords / Threads];
#pragma unroll
            for (int i = 0; i < kWords / Threads; ++i) grid[i] = src[tid + i * Threads];
#pragma unroll
            for (int i = 0; i < kWords / Threads; ++i) Base::table()[tid + i * Threads] = grid[i];
        } else {
            const auto* src = kParity ? kIq2xsLevels : kIq2sLevels;
            constexpr int N = kWords / (2 * Threads);
            unsigned levels[N];
#pragma unroll
            for (int i = 0; i < N; ++i) levels[i] = src[tid + i * Threads];
            auto* pairs = reinterpret_cast<uint2*>(table());
            if constexpr (kParity) {
                // The sign table has 128 entries.
                if (Threads == 128 || tid < 128) {
                    const unsigned mask = tid | ((static_cast<unsigned>(__popc(tid)) & 1U) << 7);
                    pairs[512 + tid]    = make_uint2(signs(mask & 15U), signs(mask >> 4));
                }
            }
#pragma unroll
            for (int i = 0; i < N; ++i) {
                // 8 -> 0x4100, 25 -> 0x41c8, 43 -> 0x422c.
                constexpr unsigned bytes = 0x00524140U;
                pairs[tid + i * Threads] = make_uint2(__byte_perm(bytes, 0, levels[i]),
                                                      __byte_perm(bytes, 0, levels[i] >> 16));
            }
        }
    }

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        if constexpr (Base::kF16) {
            Base::pair(r, j, lo, hi);
        } else {
            const unsigned side = threadIdx.x & 1U;
            unsigned sel;
            if constexpr (kParity) {
                const unsigned e = (generic::uint4_word(r.q, j >> 1) >> (16 * (j & 1))) & 0xffffU;
                sel = table()[2 * (e & 511U) + side] | table()[1024 + 2 * (e >> 9) + side];
            } else {
                const unsigned idx = (((j < 4 ? r.idx.x : r.idx.y) >> (8 * (j & 3))) & 0xffU) |
                                     (((r.qh >> (4 * j)) & 3U) << 8);
                const unsigned sg = ((j < 4 ? r.sg.x : r.sg.y) >> (8 * (j & 3))) & 0xffU;
                sel               = table()[2 * idx + side] | signs((sg >> (4 * side)) & 15U);
            }
            lo = __byte_perm(0x002cc800U, 0xc2c14241U, sel);
            hi = __byte_perm(0x002cc800U, 0xc2c14241U, sel >> 16);
        }
    }
};

// Keep the schedule dependent so nvcc discards split-K scratch for WK == 1.
template <class Decoder, class Schedule = Iq2DownTile>
__global__ __launch_bounds__(Iq2DownTile::kThreads,
                             Iq2DownTile::kMinBlocks) void iq2_down_moe_gemm_kernel(GemmArgs a) {
    constexpr Stage S             = Stage::Down;
    constexpr bool kRelocated     = false;
    constexpr bool kSingleSubtile = true;
#include "ops/moe/moe_gemm_body.inc"
}

// IQ2_S: each qh byte supplies two successive index bytes with their high
// two bits. Interleave even bytes with qh and odd bytes with qh >> 4.
// Each fixed byte permute then supplies two 10-bit indices. Shift the
// sign word once per four groups and fold signs()' final shift into the
// multiplier, putting the four sign selectors directly in bits 5,13,21,29.
template <class Base, int Threads>
struct Iq2SPairs : Iq2Signs<Base, Threads> {
    using Parent = Iq2Signs<Base, Threads>;
    using Run    = typename Base::Run;
    static_assert(!Parent::kParity && !Base::kF16);

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned side = threadIdx.x & 1U;
        const unsigned x    = j < 4 ? r.idx.x : r.idx.y;
        const unsigned high = r.qh >> (4 * (j & 1));
        const unsigned bytes =
            j < 4 ? ((j & 1) ? 0x5341U : 0x5240U) : ((j & 1) ? 0x7361U : 0x7260U);
        const unsigned two   = __byte_perm(x, high, bytes) & 0x03ff03ffU;
        const unsigned idx   = j & 2 ? two >> 16 : two & 1023U;
        const unsigned word  = (j < 4 ? r.sg.x : r.sg.y) >> (4 * side);
        const unsigned signs = (word >> (8 * (j & 3))) & 15U;
        const unsigned sel =
            Parent::table()[2 * idx + side] | ((signs * 0x04081020U) & 0x20202020U);
        lo = __byte_perm(0x002cc800U, 0xc2c14241U, sel);
        hi = __byte_perm(0x002cc800U, 0xc2c14241U, sel >> 16);
    }
};

template <class Base, bool Down = false>
struct Iq2Steps {
    // Use the build target in both host and device passes. Base::kF16
    // describes only the device pass on Turing and cannot select a kernel.
    static constexpr bool kBytePairs =
        NINFERNO_BUILD_ARCH >= 80 && !std::is_same_v<Base, generic::GgmlIq2XsDecoder>;
    // Only the four-warp Down earned the switch. With eight warps,
    // a short Down leaves half of them idle and can regress on Ada.
    template <int Threads>
    using At = std::conditional_t<kBytePairs && (!Down || Threads == StepTile<4>::kThreads),
                                  Iq2SPairs<Base, Threads>, Iq2Signs<Base, Threads>>;
};

template <class Base>
void launch_iq2_moe(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                    cudaStream_t stream) {
    using Steps = Iq2Steps<Base>;
    if constexpr (kStepPairs && std::is_same_v<Base, generic::GgmlIq2XsDecoder>) {
        if (launch_step_tile<Steps, kStepGateUp, true>(stage, schedule, args, grid, stream)) return;
    }
    if constexpr (Steps::kBytePairs) {
        // With two projections, a final round that leaves some warps idle
        // can lose on full eight-column jobs. Keep its original decoder.
        if (stage == Stage::GateUp && args.w.k % (8 * kStepValues<Base>) != 0) {
            using Partial = StepDecoder<Iq2Signs<Base, StepTile<8>::kThreads>>;
            if (launch_step_tile<Partial, kStepGateUp>(stage, schedule, args, grid, stream)) return;
            return launch_moe<Base>(stage, schedule, args, grid, stream);
        }
    }
    if (stage == Stage::Down) {
        if (launch_step_tile<Iq2Steps<Base, true>, kStepDown>(stage, schedule, args, grid, stream))
            return;
    } else if (launch_step_tile<Steps, kStepGateUp | kStepUp>(stage, schedule, args, grid,
                                                              stream)) {
        return;
    }
    if (stage == Stage::Down && args.sub_tiles == 1 && args.expert_codes == nullptr) {
        const auto tile = schedule_info(schedule);
        if constexpr (std::is_same_v<Base, generic::GgmlIq2SFragDecoder>) {
            using Signs = Iq2Signs<Base, IqPromptTile::kThreads>;
            using Pairs = typename Steps::template At<IqPromptTile::kThreads>;
            if (tile.warps_m == 4 && tile.warps_k == 1 && tile.m_tiles == 1 &&
                launch_iq_prompt_down<Signs, Pairs>(args, grid, tile.n_tiles, stream))
                return;
        }
        if (tile.warps_m == Iq2DownTile::kWarpsM && tile.warps_k == Iq2DownTile::kWarpsK &&
            tile.m_tiles == Iq2DownTile::kMTiles && tile.n_tiles == Iq2DownTile::kNTiles) {
            CUDA_CHECK(
                pdl::launch({grid, dim3(Iq2DownTile::kThreads), 0, stream}, args.pdl != 0, false,
                            iq2_down_moe_gemm_kernel<Iq2Signs<Base, Iq2DownTile::kThreads>>, args));
            return;
        }
    }
    launch_moe<Base>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
