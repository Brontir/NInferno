// The launch of the wide tile (Family::WideMma): a call's passes, each to its codec's kernels
// (generic_wide_launch.cuh), and the launch that prepares the activation before them.

#include "ops/generic/generic_wide_launch.cuh"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace ninferno::ops::detail::generic {

void launch_wide_prepare(WideOrder order, bool short_rows, const GemmArgs& a, int columns,
                         const wide::Activation& x, int flags, bool under, cudaStream_t stream) {
#if !defined(NINFERNO_BUILD_ARCH) || NINFERNO_BUILD_ARCH >= 80
    // The orders of wide_short_rows' codecs.
    auto kernel =
        short_rows
            ? (order == WideOrder::Nibbles ? wide::wide_prepare_kernel<WideOrder::Nibbles, true>
               : order == WideOrder::Lines ? wide::wide_prepare_kernel<WideOrder::Lines, true>
                                           : wide::wide_prepare_kernel<WideOrder::Straight, true>)
        : order == WideOrder::Halves   ? wide::wide_prepare_kernel<WideOrder::Halves>
        : order == WideOrder::Quarters ? wide::wide_prepare_kernel<WideOrder::Quarters>
        : order == WideOrder::Eighths  ? wide::wide_prepare_kernel<WideOrder::Eighths>
        : order == WideOrder::Nibbles  ? wide::wide_prepare_kernel<WideOrder::Nibbles>
        : order == WideOrder::Pairs    ? wide::wide_prepare_kernel<WideOrder::Pairs>
        : order == WideOrder::Lines    ? wide::wide_prepare_kernel<WideOrder::Lines>
                                       : wide::wide_prepare_kernel<WideOrder::Straight>;
    const int ctas    = wide_prepare_ctas(wide_unit_tokens(a.tokens, columns));
    const auto shared = static_cast<std::size_t>(wide::prepare_shared(a.k));
    // Keep each physical kernel's dynamic-smem request and carveout
    // separate, even where short and full rows use the same packet loop.
    int kind        = short_rows ? 1 : 0;
    const int steps = wide::packet_steps(a.k, ctas, device_class().sms);
    if (steps) {
        const auto packet = [order]<int I>() {
            static_assert(kWideOrders == 7);
            return order == WideOrder::Halves     ? wide::wide_packet_kernel<WideOrder::Halves, I>
                   : order == WideOrder::Quarters ? wide::wide_packet_kernel<WideOrder::Quarters, I>
                   : order == WideOrder::Eighths  ? wide::wide_packet_kernel<WideOrder::Eighths, I>
                   : order == WideOrder::Nibbles  ? wide::wide_packet_kernel<WideOrder::Nibbles, I>
                   : order == WideOrder::Pairs    ? wide::wide_packet_kernel<WideOrder::Pairs, I>
                   : order == WideOrder::Lines    ? wide::wide_packet_kernel<WideOrder::Lines, I>
                                               : wide::wide_packet_kernel<WideOrder::Straight, I>;
        };
        kernel = steps == 2 ? packet.template operator()<2>() : packet.template operator()<4>();
        kind   = steps == 2 ? 2 : 3;
    }
    static ::ninferno::PerDevice<wide::AskedSplit> asked[4][kWideOrders];
    wide::ask_device(asked[kind][static_cast<int>(order)], kernel, wide::kPrepareMost, under);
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
    const auto launch  = wide_collect_launch(work, device_class().sms);
    using Args         = wide::CallArgs<Gated>;
    const auto collect = [groups = launch.groups]<int Columns>() {
        if (groups > wide_collect_groups(Columns))
            return wide::wide_collect_kernel<Columns, Args, Columns / 16>;
        return groups == 1 ? wide::wide_collect_kernel<Columns, Args, 1>
                           : wide::wide_collect_kernel<Columns, Args>;
    };
    const auto kernel = width == 0   ? collect.template operator()<kWideColumns[0]>()
                        : width == 1 ? collect.template operator()<kWideColumns[1]>()
                                     : collect.template operator()<kWideColumns[2]>();
    static ::ninferno::PerDevice<wide::AskedSplit> asked[3][std::size(kWideColumns)];
    const int kind = launch.groups == 1                                  ? 0
                     : launch.groups > wide_collect_groups(work.columns) ? 2
                                                                         : 1;
    wide::ask_device(asked[kind][width], kernel, 0, work.under);
    CUDA_CHECK(pdl::launch_dependent({dim3(static_cast<unsigned>(launch.ctas)),
                                      dim3(static_cast<unsigned>(32 * launch.warps)),
                                      kWideOutputBytes, stream},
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
#ifndef NINFERNO_WITHOUT_NVFP4
        if (fp4_pairs_take(codec, epilogue, args.rows)) {
            launch_fp4_pairs(epilogue, pass, workspace, stream);
            if (kernel_describe_target() != nullptr) return;
            continue;
        }
#endif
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
