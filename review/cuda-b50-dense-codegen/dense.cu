// Control instantiations of existing dense W4A8 kernels.
#include "ops/generic/generic_w4a8.cuh"

namespace ninferno::ops::detail::generic {

template <class C> constexpr bool has_pair_loader = requires(int r, int k) { C::scale_row(r, k); };
#define CHECK_CODEC(Name, C) static_assert(!has_pair_loader<C>);
NINFERNO_W4A8_CODECS(CHECK_CODEC)
#undef CHECK_CODEC

#define SCHEDULE(ID, BM, BN, WM, WN, P) using S##ID = W4a8Schedule<BM, BN, WM, WN>;
NINFERNO_GENERIC_W4A8_SCHEDULES(SCHEDULE)
#undef SCHEDULE
#define DENSE(C, S, E) \
    template __global__ void w4a8_kernel<C, S, Epilogue::E>(GemmArgs, W4a8Activation)
#define PRODUCER(C, E) \
    static_assert(!has_pair_loader<typename W4a8WsCodec<C>::type>); \
    template __global__ void w4a8_ws_kernel<C, S5, Epilogue::E, 3, 4>(GemmArgs, W4a8Activation)

DENSE(W4a8Iq2Xs, S0, Store);
DENSE(W4a8Iq2Xs, S1, AddResidual);
DENSE(W4a8Iq2Xs, S2, SwiGlu);
DENSE(W4a8Iq2Xs, S3, Store);
DENSE(W4a8Iq2Xs, S4, SwiGlu);
PRODUCER(W4a8Iq2Xs, AddResidual);

DENSE(W4a8Q45K<4>, S0, AddResidual);
DENSE(W4a8Q45K<4>, S1, SwiGlu);
DENSE(W4a8Q45K<4>, S2, Store);
DENSE(W4a8Q45K<4>, S3, SwiGlu);
DENSE(W4a8Q45K<4>, S4, Store);
PRODUCER(W4a8Q45K<4>, SwiGlu);

DENSE(W4a8Iq3Xxs, S2, SwiGlu);
DENSE(W4a8Iq3S, S4, AddResidual);
DENSE(W4a8Q6K, S1, Store);
DENSE(W4a8Ggml32<Ggml32::IQ4_NL>, S0, Store);
PRODUCER(W4a8Iq3Xxs, SwiGlu);
PRODUCER(W4a8Iq3S, Store);
#undef DENSE
#undef PRODUCER
} // namespace ninferno::ops::detail::generic
