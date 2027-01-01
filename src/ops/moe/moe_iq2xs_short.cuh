#pragma once

#include "ops/moe/moe_iq2_down.cuh"
#include "ops/moe/moe_iq_short_down.cuh"

namespace ninferno::ops::detail::moe {

// For n in [0,15], these bits give 4 + n/4. The subtraction
// gives (n + 0.5)/4 exactly. A half and a five-bit significand
// also have an exact finite product in FP32, including subnormals.
struct ShortIq2Xs : Iq2Signs<generic::GgmlIq2XsDecoder, Iq2DownTile::kThreads> {
    __device__ static __forceinline__ float sub_scale(const Run& r, int g) {
        const unsigned nib = (r.sc >> (4 * g)) & 15U;
        const float q      = __uint_as_float(0x40800000U | (nib << 19)) - 3.875F;
        return generic::half_bits(r.d) * q;
    }
};

template <bool Relocated>
__global__ __launch_bounds__(Iq2DownTile::kThreads, 4) void iq2xs_short(GemmArgs a) {
    iq_short_down<ShortIq2Xs, Relocated>(a);
}

inline bool launch_iq2xs_short(Stage stage, int schedule, const GemmArgs& a, dim3 grid,
                               cudaStream_t stream) {
    if (stage != Stage::Down || a.sub_tiles != 1 || a.row_step != 1 ||
        a.rows % Iq2DownTile::kRowsPerCta || a.w.k < 256 || a.w.k > 768 || a.w.k % 256 ||
        a.w.groups_per_row != a.w.k / 256 || !build_features().mma_bf16_native)
        return false;
    const auto t = schedule_info(schedule);
    if (t.warps_m != Iq2DownTile::kWarpsM || t.warps_k != Iq2DownTile::kWarpsK ||
        t.m_tiles != Iq2DownTile::kMTiles || t.n_tiles != Iq2DownTile::kNTiles)
        return false;
    const auto kernel = a.expert_codes ? iq2xs_short<true> : iq2xs_short<false>;
    CUDA_CHECK(
        pdl::launch({grid, dim3(Iq2DownTile::kThreads), 0, stream}, a.pdl != 0, false, kernel, a));
    return true;
}

} // namespace ninferno::ops::detail::moe
