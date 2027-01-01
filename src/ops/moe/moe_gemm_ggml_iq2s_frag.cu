// Generic MoE grouped GEMM, ggml_iq2_s banks in ggml_frag_v1: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq2_down.cuh"
#include "ops/moe/moe_iq_prompt_up.cuh"
#include "ops/moe/moe_iq_short_down.cuh"

namespace ninferno::ops::detail::moe {

#if NINFERNO_BUILD_ARCH >= 80
namespace {

// For n in [0,15], these bits give 4 + n/4. The subtraction
// gives (n + 0.5)/4 exactly. A half and a five-bit significand
// also have an exact finite product in FP32, including subnormals.
struct ShortIq2SFrag : Iq2SPairs<generic::GgmlIq2SFragDecoder, Iq2DownTile::kThreads> {
    __device__ static __forceinline__ float sub_scale(const Run& r, int g) {
        const unsigned nib = (r.sc >> (4 * g)) & 15U;
        const float q      = __uint_as_float(0x40800000U | (nib << 19)) - 3.875F;
        return generic::half_bits(r.d) * q;
    }
};

template <bool Relocated>
__global__ __launch_bounds__(Iq2DownTile::kThreads, 4) void iq2s_frag_short(GemmArgs a) {
    iq_short_down<ShortIq2SFrag, Relocated>(a);
}

inline bool launch_iq2s_frag_short(Stage stage, int schedule, const GemmArgs& a, dim3 grid,
                                   cudaStream_t stream) {
    if (stage != Stage::Down || a.sub_tiles != 1 || a.row_step != 1 ||
        a.rows % Iq2DownTile::kRowsPerCta || a.w.k != 512 || a.w.groups_per_row != a.w.k / 256 ||
        !build_features().mma_bf16_native)
        return false;
    const auto t = schedule_info(schedule);
    if (t.warps_m != Iq2DownTile::kWarpsM || t.warps_k != Iq2DownTile::kWarpsK ||
        t.m_tiles != Iq2DownTile::kMTiles || t.n_tiles != Iq2DownTile::kNTiles)
        return false;
    const auto kernel = a.expert_codes ? iq2s_frag_short<true> : iq2s_frag_short<false>;
    CUDA_CHECK(
        pdl::launch({grid, dim3(Iq2DownTile::kThreads), 0, stream}, a.pdl != 0, false, kernel, a));
    return true;
}

} // namespace
#endif

void launch_gemm_ggml_iq2s_frag(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                                cudaStream_t stream) {
    using Base = generic::GgmlIq2SFragDecoder;
    if (launch_iq_prompt_up<Iq2Signs<Base, 128>, Iq2Steps<Base>::At<128>>(stage, schedule, args,
                                                                          grid, stream))
        return;
#if NINFERNO_BUILD_ARCH >= 80
    if (launch_iq2s_frag_short(stage, schedule, args, grid, stream)) return;
#endif
    launch_iq2_moe<generic::GgmlIq2SFragDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
