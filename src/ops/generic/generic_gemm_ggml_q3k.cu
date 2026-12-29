// Generic register-MMA projection, ggml_q3_k weights: every compiled schedule and epilogue.
#include "ops/generic/generic_gemm_launch.cuh"

#include "ops/generic/q3_store_full.cuh"

namespace ninferno::ops::detail::generic {

static_assert(rmma_decoder_traits_match<GgmlQ3KDecoder>(rmma_decoder_of(WeightCodec::GgmlQ3K, 0)),
              "generic_rmma_decoders.h: the GgmlQ3K row differs from GgmlQ3KDecoder");

void launch_rmma_ggml_q3k(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream) {
    if (epilogue == Epilogue::Store && schedule >= 0 && schedule < rmma_schedule_count() &&
        rmma_q3_store_full_call(args, rmma_schedule_info(schedule))) {
#if NINFERNO_BUILD_ARCH == 75
        launch_rmma_kernel<GgmlQ3KFullDecoder, Q3StoreSchedule, Epilogue::Store, false>(args,
                                                                                        stream);
        return;
#else
        // A substituted Turing board uses its own snapshot even in a binary
        // targeting another GPU. Do not instantiate the device kernel here.
        if (KernelResources* desc = kernel_describe_target()) {
            const auto& facts = rmma_kernel_facts<GgmlQ3KFullDecoder, Q3StoreSchedule,
                                                  Epilogue::Store, false, RmmaSums::OnesMma>();
            if (facts)
                describe_kernel(*desc, *facts, dim3(args.rows / Q3StoreSchedule::kRowsPerCta, 1, 1),
                                Q3StoreSchedule::kThreads,
                                static_cast<std::size_t>(args.spread_smem), false);
            return;
        }
#endif
    }
    launch_rmma<GgmlQ3KDecoder>(schedule, epilogue, args, stream);
}

} // namespace ninferno::ops::detail::generic
