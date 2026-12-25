// The launch of the wide tile (Family::WideMma): a call's passes, each to its codec's kernels
// (generic_wide_launch.cuh), and the launch that prepares the activation before them.

#include "ops/generic/generic_wide_launch.cuh"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace ninferno::ops::detail::generic {

void launch_wide_prepare(WideOrder order, const GemmArgs& a, int columns, const wide::Activation& x,
                         int flags, bool under, cudaStream_t stream) {
#if !defined(NINFERNO_BUILD_ARCH) || NINFERNO_BUILD_ARCH >= 80
    const auto kernel =
        order == WideOrder::Halves     ? wide::wide_prepare_kernel<WideOrder::Halves>
        : order == WideOrder::Quarters ? wide::wide_prepare_kernel<WideOrder::Quarters>
        : order == WideOrder::Eighths  ? wide::wide_prepare_kernel<WideOrder::Eighths>
        : order == WideOrder::Nibbles  ? wide::wide_prepare_kernel<WideOrder::Nibbles>
        : order == WideOrder::Pairs    ? wide::wide_prepare_kernel<WideOrder::Pairs>
                                       : wide::wide_prepare_kernel<WideOrder::Straight>;
    const int ctas    = wide_prepare_ctas(wide_unit_tokens(a.tokens, columns));
    const auto shared = static_cast<std::size_t>(wide::prepare_shared(a.k));
    static ::ninferno::PerDevice<wide::AskedSplit> asked[kWideOrders];
    wide::ask_device(asked[static_cast<int>(order)], kernel, wide::kPrepareMost, under);
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(ctas)), dim3(wide::kPrepareThreads), shared, stream}, kernel,
        static_cast<const __nv_bfloat16*>(a.x), a.ldx, a.k, a.tokens, columns, x, flags, ctas));
#endif
}

template <bool Gated>
void launch_wide_collect(const wide::CallArgs<Gated>& a, const WideGrid& work,
                         const wide::Activation& x, cudaStream_t stream) {
#if !defined(NINFERNO_BUILD_ARCH) || NINFERNO_BUILD_ARCH >= 80
    static_assert(std::size(kWideColumns) == 3);
    const int width = work.columns == kWideColumns[0] ? 0 : work.columns == kWideColumns[1] ? 1 : 2;
    const auto kernel =
        width == 0   ? wide::wide_collect_kernel<kWideColumns[0], wide::CallArgs<Gated>>
        : width == 1 ? wide::wide_collect_kernel<kWideColumns[1], wide::CallArgs<Gated>>
                     : wide::wide_collect_kernel<kWideColumns[2], wide::CallArgs<Gated>>;
    const int warps = wide_collect_warps(work, device_class().sms);
    const int ctas  = (work.collectors() + warps - 1) / warps;
    static ::ninferno::PerDevice<wide::AskedSplit> asked[std::size(kWideColumns)];
    wide::ask_device(asked[width], kernel, 0, work.under);
    CUDA_CHECK(
        pdl::launch_dependent({dim3(static_cast<unsigned>(ctas)),
                               dim3(static_cast<unsigned>(32 * warps)), kWideOutputBytes, stream},
                              kernel, a, x, work));
#endif
}

template void launch_wide_collect(const wide::CallArgs<false>&, const WideGrid&,
                                  const wide::Activation&, cudaStream_t);
template void launch_wide_collect(const wide::CallArgs<true>&, const WideGrid&,
                                  const wide::Activation&, cudaStream_t);

// generic_wide_launch.cuh; generic_wide_kquant.cu, _ggml32.cu and _codebook.cu instantiate it.
#define NINFERNO_WIDE_DECLARED(CODEC, TYPE)                                                        \
    extern template void launch_wide_codec<WeightCodec::CODEC>(Epilogue, const GemmArgs&,          \
                                                               WorkspaceArena*, cudaStream_t);
NINFERNO_WIDE_CODECS(NINFERNO_WIDE_DECLARED)
#undef NINFERNO_WIDE_DECLARED

void launch_wide(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                 WorkspaceArena* workspace, cudaStream_t stream) {
    for (int first = 0; first < args.tokens; first += kWidePassTokens) {
        const GemmArgs pass =
            token_slice(args, first, std::min(kWidePassTokens, args.tokens - first));
        switch (codec) {
#define NINFERNO_WIDE_CASE(CODEC, TYPE)                                                            \
    case WeightCodec::CODEC:                                                                       \
        launch_wide_codec<WeightCodec::CODEC>(epilogue, pass, workspace, stream);                  \
        break;
            NINFERNO_WIDE_CODECS(NINFERNO_WIDE_CASE)
#undef NINFERNO_WIDE_CASE
        default:
            throw std::invalid_argument("generic wide: the format has no wide codec");
        }
        if (kernel_describe_target() != nullptr) return;
    }
}

} // namespace ninferno::ops::detail::generic
