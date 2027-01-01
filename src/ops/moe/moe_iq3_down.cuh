#pragma once

// IQ3_XXS grouped register MMA GateUp, Up and Down, published and fragment banks.
#include "ops/moe/moe_iq_prompt_down.cuh"
#include "ops/moe/moe_iq_short_down.cuh"
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

using Iq3DownTile = generic::RmmaSchedule<4, 1, 1, 1>;

template <class Base>
struct Iq3Signs : Base {
    using Run = typename Base::Run;

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned idx = ((j < 4 ? r.idx.x : r.idx.y) >> (8 * (j & 3))) & 0xffU;
        generic::byte_codes<0, Base::kF16>(Base::table()[idx], lo, hi);
        const unsigned t     = (generic::uint4_word(r.ss, j >> 1) >> (14 * (j & 1))) & 127U;
        const unsigned signs = t | ((static_cast<unsigned>(__popc(t)) & 1U) << 7);
        const unsigned v     = signs >> (4U * (threadIdx.x & 1U));
        // FP16 and BF16 place the sign at bit 15. Shifts 15 and 30 put
        // bits 0 and 1 of v at 15 and 31. Shifts 13 and 28 do the same
        // for bits 2 and 3. v has at most eight bits, so neither product
        // can carry from the lower copy into the upper one.
        lo ^= (v * 0x40008000U) & 0x80008000U;
        hi ^= (v * 0x10002000U) & 0x80008000U;
    }
};

template <class Base>
struct Iq3DownSigns : Iq3Signs<Base> {
    static_assert(Base::kTableWords == 2 * Iq3DownTile::kThreads);

    // Keep the grid's two loads in flight together. Each CTA still
    // stages the original 256 words, with the original barrier.
    __device__ static __forceinline__ void stage() {
        const unsigned tid = threadIdx.x;
        const unsigned a   = generic::ggml_iq::kIq3xxsGrid[tid];
        const unsigned b   = generic::ggml_iq::kIq3xxsGrid[Iq3DownTile::kThreads + tid];
        Base::table()[tid] = a;
        Base::table()[Iq3DownTile::kThreads + tid] = b;
    }
};

// A five-CTA register budget helps short loops. At four or more
// full blocks it can cost throughput on every iteration.
constexpr bool short_iq3xxs_down(std::int64_t k) { return short_iq_prompt_down(k); }

static_assert(short_iq3xxs_down(256) && short_iq3xxs_down(512) && short_iq3xxs_down(768));
static_assert(!short_iq3xxs_down(0) && !short_iq3xxs_down(384));
static_assert(!short_iq3xxs_down(1024) && !short_iq3xxs_down(2048));

// One block of 256 IQ3_XXS values is two consecutive register MMA steps.
// Issue both before decoding either, preserving their K order. Whole
// rows and one sub-tile remove tail checks and the runtime job divisor.
// Limit registers to allow five four-warp CTAs per SM. Loading both
// halves together otherwise leaves room for as few as three.
template <class Base, bool Relocated>
__global__ __launch_bounds__(Iq3DownTile::kThreads, 5) void iq3xxs_down(GemmArgs a) {
    using Decoder = Iq3DownSigns<Base>;
    iq_short_down<Decoder, Relocated>(a);
}

template <class Base>
bool launch_iq3xxs_prompt_down(const GemmArgs& a, dim3 grid, int tiles, cudaStream_t stream) {
    return launch_iq_prompt_down<Iq3DownSigns<Base>>(a, grid, tiles, stream);
}

template <class Base>
void launch_iq3xxs_moe(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                       cudaStream_t stream) {
    using Steps = StepDecoder<Iq3Signs<Base>>;
    if constexpr (kStepPairs) {
        if (launch_step_tile<Steps, kStepGateUp, true>(stage, schedule, args, grid, stream)) return;
    }
    if (launch_step_tile<Steps, kStepGateUp | kStepUp | kStepDown>(stage, schedule, args, grid,
                                                                   stream)) {
        return;
    }
    if (stage == Stage::Down && args.sub_tiles == 1) {
        const auto tile = schedule_info(schedule);
        if constexpr (std::is_same_v<Base, generic::GgmlIq3XxsFragDecoder>) {
            if (tile.warps_m == 4 && tile.warps_k == 1 && tile.m_tiles == 1 &&
                launch_iq3xxs_prompt_down<Base>(args, grid, tile.n_tiles, stream))
                return;
        }
        if (tile.warps_m == Iq3DownTile::kWarpsM && tile.warps_k == Iq3DownTile::kWarpsK &&
            tile.m_tiles == Iq3DownTile::kMTiles && tile.n_tiles == Iq3DownTile::kNTiles) {
            if (args.row_step == 1 && args.rows % Iq3DownTile::kRowsPerCta == 0 &&
                short_iq3xxs_down(args.w.k) && build_features().mma_tensor) {
                CUDA_CHECK(pdl::launch(
                    {grid, dim3(Iq3DownTile::kThreads), 0, stream}, args.pdl != 0, false,
                    args.expert_codes ? iq3xxs_down<Base, true> : iq3xxs_down<Base, false>, args));
                return;
            }
            if (args.expert_codes) {
                launch_moe<Base>(stage, schedule, args, grid, stream);
                return;
            }
            CUDA_CHECK(
                pdl::launch({grid, dim3(Iq3DownTile::kThreads), 0, stream}, args.pdl != 0, false,
                            moe_gemm_kernel<Iq3DownSigns<Base>, Iq3DownTile, Stage::Down>, args));
            return;
        }
    }
    launch_moe<Base>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
