#pragma once

// IQ3_XXS grouped register MMA Down, published and fragment banks.
#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

using Iq3DownTile = generic::RmmaSchedule<4, 1, 1, 1>;

template <class Base>
struct Iq3DownSigns : Base {
    using Run = typename Base::Run;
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
void launch_iq3xxs_moe(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                       cudaStream_t stream) {
    if (stage == Stage::Down && args.sub_tiles == 1 && args.expert_codes == nullptr) {
        const auto tile = schedule_info(schedule);
        if (tile.warps_m == Iq3DownTile::kWarpsM && tile.warps_k == Iq3DownTile::kWarpsK &&
            tile.m_tiles == Iq3DownTile::kMTiles && tile.n_tiles == Iq3DownTile::kNTiles) {
            CUDA_CHECK(
                pdl::launch({grid, dim3(Iq3DownTile::kThreads), 0, stream}, args.pdl != 0, false,
                            moe_gemm_kernel<Iq3DownSigns<Base>, Iq3DownTile, Stage::Down>, args));
            return;
        }
    }
    launch_moe<Base>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
