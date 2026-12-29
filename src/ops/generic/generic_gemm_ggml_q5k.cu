// Generic register-MMA projection, ggml_q5_k weights: every compiled schedule and epilogue.
#include "ops/generic/q45_store.cuh"

namespace ninferno::ops::detail::generic {

static_assert(rmma_decoder_traits_match<GgmlQ5KQuadDecoder>(rmma_decoder_of(WeightCodec::GgmlQ5K,
                                                                            0)),
              "generic_rmma_decoders.h: the GgmlQ5K row differs from GgmlQ5KQuadDecoder");

#if NINFERNO_BUILD_ARCH == 86 || NINFERNO_BUILD_ARCH == 120
template <>
__global__
__launch_bounds__(256, 2) void rmma_kernel<GgmlQ45KStoreDecoder<5>, Q45Store8, Epilogue::Store,
                                           false, RmmaSums::OnesMma>(GemmArgs a) {
    q45_store<GgmlQ45KStoreDecoder<5>, 8>(a);
}

template <>
__global__
__launch_bounds__(512, 1) void rmma_kernel<GgmlQ45KStoreDecoder<5>, Q45Store16, Epilogue::Store,
                                           false, RmmaSums::OnesMma>(GemmArgs a) {
    q45_store<GgmlQ45KStoreDecoder<5>, 16>(a);
}
#endif

void launch_rmma_ggml_q5k(int schedule, Epilogue epilogue, const GemmArgs& args,
                          cudaStream_t stream) {
    if (epilogue == Epilogue::Store && schedule >= 0 && schedule < rmma_schedule_count() &&
        rmma_q45_store_call(args, rmma_schedule_info(schedule))) {
        if (rmma_schedule_info(schedule).warps_k == 8)
            launch_q45_store<5, Q45Store8>(args, stream);
        else
            launch_q45_store<5, Q45Store16>(args, stream);
        return;
    }
    launch_rmma<GgmlQ5KQuadDecoder>(schedule, epilogue, args, stream);
}

} // namespace ninferno::ops::detail::generic
