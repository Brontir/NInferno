// Generic MoE grouped GEMM, nvfp4 weights: every compiled schedule and stage.
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89
// NINFERNO-SPECIAL(arch:sm80..sm88): native BF16 tensor instructions, software E4M3 conversion.
struct Nvfp4Signs : generic::Nvfp4Decoder {
    static constexpr bool kWholeNvfp4Down = true;

    __device__ static __forceinline__ __nv_bfloat162 half_scale(unsigned b) {
        // Put the sign, exponent and fraction in the FP32 positions. Its bias is 127
        // instead of 7. A factor of 2^119 therefore gives half the original scale.
        // The seven smallest magnitudes start as subnormal FP32. Keep gradual underflow
        // explicitly. The product is normal or signed zero for every finite code.
        const unsigned m    = b & 127U;
        const unsigned bits = m == 127U ? 0x7fc00000U : ((b & 128U) << 24) | (m << 20);
        float v;
        asm("mul.rn.f32 %0,%1,%2;" : "=f"(v) : "f"(__uint_as_float(bits)), "f"(0x1p119F));
        return __float2bfloat162_rn(v);
    }

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned word = j < 2 ? r.codes.x : r.codes.y;
        const unsigned c    = word >> ((j & 1) * 16);
        const unsigned idx  = c & 0x7777U;
        const unsigned l    = __byte_perm(generic::kE2m1x2Low0, generic::kE2m1x2Low1, idx);
        // Place bits 3, 7, 11 and 15 at the sign positions, including negative zero.
        const unsigned signs = __byte_perm(c, c << 4, 0x1504U) & 0x80808080U;
        const unsigned h = __byte_perm(generic::kE2m1x2High0, generic::kE2m1x2High1, idx) | signs;
        const unsigned a = __byte_perm(l, h, 0x5140U);
        const unsigned b = __byte_perm(l, h, 0x7362U);
        const auto scale = half_scale(r.scale);
        const auto u     = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), scale);
        const auto v     = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), scale);
        lo               = *reinterpret_cast<const unsigned*>(&u);
        hi               = *reinterpret_cast<const unsigned*>(&v);
    }
};
#endif

void launch_gemm_nvfp4(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                       cudaStream_t stream) {
#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89
    using Schedule = generic::RmmaSchedule<2, 2, 1, 1>;
    // Two full iterations of the double-buffered loop per warp, through the upper
    // bound of this split. A complete grid permits omitting the row and K guards.
    constexpr int kStep = 4 * Nvfp4Signs::kRun;
    constexpr int kWave = Schedule::kWarpsK * kStep;
    if (stage == Stage::Down && schedule == 2 && args.sub_tiles == 1 && args.row_step == 1 &&
        args.bias == nullptr && args.expert_codes == nullptr && args.expert_rows == args.rows &&
        args.rows % Schedule::kRowsPerCta == 0 &&
        grid.x == static_cast<unsigned>(args.rows / Schedule::kRowsPerCta) &&
        (args.w.divisors == nullptr || args.w.divisor_rows == args.expert_rows) &&
        args.w.k % kStep == 0 && args.w.k >= 4 * kWave && args.w.k <= kDownWarpSteps * kWave) {
        CUDA_CHECK(pdl::launch({grid, dim3(Schedule::kThreads), 0, stream}, args.pdl != 0, false,
                               moe_gemm_kernel<Nvfp4Signs, Schedule, Stage::Down>, args));
        return;
    }
#endif
#if NINFERNO_BUILD_ARCH < 120
    // On an RTX 5090 it is 2 to 7 % slower than the general kernel from four columns on.
#    if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89
    // RTX 3060, eight tokens of Inkling 2: gate and up 520 -> 466 us, Down 233 -> 227. On RTX 40 the
    // signs were not what the tile waited for (#2609, DECISIONS 503).
    using Decoders = StepDecoder<Nvfp4Signs>;
#    else
    using Decoders = StepDecoder<generic::Nvfp4Decoder>;
#    endif
    if (launch_step_tile<Decoders, kStepGateUp | kStepUp | kStepDown>(stage, schedule, args, grid,
                                                                      stream))
        return;
#endif
    launch_moe<generic::Nvfp4Decoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
