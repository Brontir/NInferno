// Generic NVFP4 W4A4 schedules.
#include "ops/generic/generic_w4a4.cuh"

#include "core/device.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_schedules.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include <stdexcept>

namespace ninferno::ops::detail::generic {
namespace {

template <class S, Epilogue E>
void launch_schedule(const GemmArgs& args, float input_divisor, std::uint8_t* codes,
                     std::uint8_t* scales, cudaStream_t stream) {
    using Rows =
        std::conditional_t<E == Epilogue::SwiGlu, SwiGluTokenMajorMmaRows<S>, Nvfp4IdentityRows>;
    using Tile = Nvfp4A4TmaTile<S, TileFinishOutput, W4a4TileFinish<E>, Rows>;
    // A described launch (route_resources) names the matrix kernel, not the quantizer.
    if (KernelResources* described = kernel_describe_target()) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, Tile::kKernel));
        describe_kernel(*described, attributes, Tile::grid(args.rows, args.tokens), S::kThreads,
                        Tile::kSharedBytes, false);
        return;
    }
    launch_nvfp4_a4_quantize(args.x, args.ldx, args.k, args.tokens, input_divisor,
                             {codes, scales, nvfp4_a4_scale_bytes(args.tokens, args.k)},
                             S::kScaleLayout, stream);
    const Nvfp4A4RowSpan span{args.row_begin, args.rows,
                              E == Epilogue::SwiGlu ? args.up_offset : 0};
    Tile::launch({.x            = codes,
                  .x_scales     = scales,
                  .codes        = args.codes,
                  .scales       = args.scales,
                  .rows         = span.first + span.up_offset + span.count,
                  .k            = args.k,
                  .tokens       = args.tokens,
                  .alpha        = 1.0F, // the epilogue scales: a row has its own divisor
                  .scale_layout = S::kScaleLayout},
                 span, {}, {args, {1.0F / input_divisor}}, stream);
}

} // namespace

void launch_w4a4(int schedule, Epilogue epilogue, const GemmArgs& args, float input_divisor,
                 std::uint8_t* codes, std::uint8_t* scales, cudaStream_t stream) {
    const auto launch = [&]<class S>() {
        switch (epilogue) {
#define NINFERNO_W4A4_EPILOGUE(E)                                                                  \
    case Epilogue::E:                                                                              \
        return launch_schedule<S, Epilogue::E>(args, input_divisor, codes, scales, stream);
            NINFERNO_W4A4_EPILOGUE(Store)
            NINFERNO_W4A4_EPILOGUE(AddResidual)
            NINFERNO_W4A4_EPILOGUE(SwiGlu)
#undef NINFERNO_W4A4_EPILOGUE
        }
        throw std::invalid_argument("generic W4A4: unknown epilogue");
    };
    switch (schedule) {
#define NINFERNO_GENERIC_CASE(I, BM, BN, ST)                                                       \
    case I:                                                                                        \
        static_assert(BN == Nvfp4A4TmaMmaSchedule<BM, ST, 1>::kBlockRows);                         \
        return launch.template operator()<Nvfp4A4TmaMmaSchedule<BM, ST, 1>>();
        NINFERNO_GENERIC_W4A4_SCHEDULES(NINFERNO_GENERIC_CASE)
#undef NINFERNO_GENERIC_CASE
    default:
        throw std::invalid_argument("generic W4A4: unknown schedule");
    }
}

} // namespace ninferno::ops::detail::generic
