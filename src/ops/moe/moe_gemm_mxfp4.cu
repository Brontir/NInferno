// Generic MoE grouped GEMM, mxfp4 weights: every compiled schedule and stage.
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

namespace {

#ifdef NINFERNO_WITHOUT_NVFP4
// The step tile's read of a whole step. Mxfp4SpreadDecoder reads the four exponents of a row whose
// groups are no multiple of four byte by byte, each behind a check of its own, and so one after the
// other: more than half of the tile's waits for memory with gpt-oss's K of 2,880 (RTX 3090).
struct StepRead : generic::Mxfp4SpreadDecoder {
    __device__ static __forceinline__ Run load(const generic::GemmArgs& a, int row, int k0) {
        const int q = (k0 >> 5) & 3, first = (k0 >> 5) & ~3, groups = a.k >> 5;
        if (first + 4 > groups || (groups & 1) != 0) return Mxfp4SpreadDecoder::load(a, row, k0);
        const std::uint8_t* p = a.codes + static_cast<std::int64_t>(row) * (a.k / 2) + first * 16;
        const auto* e         = reinterpret_cast<const std::uint16_t*>(
            a.scales + static_cast<std::int64_t>(row) * groups + first);
        Run r;
        r.codes = make_uint4(
            generic::ld_stream_u32(p + 4 * q), generic::ld_stream_u32(p + 16 + 4 * q),
            generic::ld_stream_u32(p + 32 + 4 * q), generic::ld_stream_u32(p + 48 + 4 * q));
        const unsigned low = e[0], high = e[1];
        r.exps = low | high << 16;
        return r;
    }
};
#else
using StepRead = generic::Mxfp4RmmaDecoder;
#endif

} // namespace

void launch_gemm_mxfp4(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                       cudaStream_t stream) {
    using Decoders             = StepDecoder<StepRead>;
    constexpr unsigned kStages = kStepGateUp | kStepUp | kStepDown;
    if (launch_step_tile<Decoders, kStages>(stage, schedule, args, grid, stream)) return;
#if NINFERNO_BUILD_ARCH >= 80 && defined(NINFERNO_WITHOUT_NVFP4)
    // Jobs of 16 slots (with_sixteens in moe.cpp).
    if (launch_step_tile<Decoders, kStages, false, 2>(stage, schedule, args, grid, stream)) return;
#endif
    launch_moe<generic::Mxfp4RmmaDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
