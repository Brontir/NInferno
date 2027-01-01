#pragma once

// The launch of the wide tile (generic_wide.cuh) on a codec's weights. A translation unit a family
// of codecs (generic_wide_kquant.cu, _ggml32.cu, _codebook.cu) instantiates launch_wide_codec,
// which generic_wide.cu calls.

#include "core/device.h"
#include "core/kernel_occupancy.h"
#include "core/pdl.cuh"
#include "core/per_device.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_wide.h"
#include "ops/generic/generic_wide_call.cuh"

#include <cstddef>
#include <iterator>
#include <mutex>
#include <stdexcept>

namespace ninferno::ops::detail::generic {

namespace wide {

// The kernel's codec of a weight codec, by NINFERNO_WIDE_CODECS.
template <WeightCodec>
struct CodecOf;
#define NINFERNO_WIDE_CODEC_OF(CODEC, TYPE)                                                        \
    template <>                                                                                    \
    struct CodecOf<WeightCodec::CODEC> {                                                           \
        using type = TYPE;                                                                         \
    };
NINFERNO_WIDE_CODECS(NINFERNO_WIDE_CODEC_OF)
#undef NINFERNO_WIDE_CODEC_OF

// The split of an SM's memory that a kernel of the wide tile asked for last on a device: the
// driver's, as every kernel has it at first, or kCarveout per cent shared. Asked and noted under
// its lock, so that the note is what the kernel has.
struct AskedSplit {
    mutable std::mutex lock;
    mutable int percent = cudaSharedmemCarveoutDefault;

    AskedSplit() = default;

    // A per-device value is copied before any thread asks through it.
    AskedSplit(const AskedSplit& other) noexcept : percent(other.percent) {}

    AskedSplit& operator=(const AskedSplit& other) noexcept {
        percent = other.percent;
        return *this;
    }
};

// What a kernel of the wide tile asks of a device: once, dynamic shared memory up to `most` bytes
// where it takes more than a kernel has by default; and for the pass at hand its split of an SM's
// memory, kCarveout where the pass's kernels run `under` one another (wide_begins_under) and the
// driver's elsewhere, asked for anew when the last pass had the other. The caller owns the slot,
// as that of allow_dynamic_smem. Two threads that launch passes of both kinds on one device at
// once may each launch with the other's split: that pass is slower and no different, and the
// next one asks again.
template <class Kernel>
void ask_device(::ninferno::PerDevice<AskedSplit>& slot, Kernel kernel, std::size_t most,
                bool under) {
    const AskedSplit& asked = slot.get([&](int) {
        if (most > 0) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(most)));
        }
        return AskedSplit{};
    });
    const int split         = under ? kCarveout : static_cast<int>(cudaSharedmemCarveoutDefault);
    const std::lock_guard guard(asked.lock);
    if (asked.percent != split) {
        CUDA_CHECK(
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, split));
        asked.percent = split;
    }
}

} // namespace wide

// The launch that prepares the call's activation for units of `columns` tokens (generic_wide.cu);
// `under`: the tile begins under it (WideGrid::under).
void launch_wide_prepare(WideOrder order, bool short_rows, const GemmArgs& args, int columns,
                         const wide::Activation& x, int flags, bool under, cudaStream_t stream);

// The launch that adds up what the tile's CTAs left, where none of them stores it
// (WideGrid::collectors; generic_wide.cu).
template <bool Gated>
void launch_wide_collect(const wide::CallArgs<Gated>& a, const WideGrid& work,
                         const wide::Activation& x, cudaStream_t stream);

namespace {

template <class C, int Columns, bool Gated>
void launch_pass(const wide::CallArgs<Gated>& a, const WideGrid& work, WorkspaceArena* workspace,
                 cudaStream_t stream) {
    // 96 columns leave no registers for the second code run.
    constexpr bool kPaired = (Columns < 96 && std::is_same_v<C, wide::Nvfp4<C::kShort>>);
    using Codec            = std::conditional_t<kPaired, wide::Nvfp4<C::kShort, true>, C>;
    const auto kernel      = wide::wide_kernel<Codec, Columns, wide::CallArgs<Gated>>;
    const dim3 grid(static_cast<unsigned>(work.ctas()));
    constexpr std::size_t kShared = kWideOutputBytes + Codec::kTable;
    if (KernelResources* described = kernel_describe_target()) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        describe_kernel(*described, attributes, grid, kWideThreads, kShared, false);
        return;
    }
    if (workspace == nullptr) throw std::invalid_argument("generic wide: no workspace");
    auto scope         = workspace->scope();
    const WidePlanes p = wide_planes(work);
    wide::Activation x;
    x.values = static_cast<std::uint8_t*>(workspace->alloc_bytes(p.values, 256).data);
    x.scales = static_cast<float*>(workspace->alloc_bytes(p.scales, 256).data);
    // Parts handed over; and the flags of those a CTA of the tile waits for.
    if (p.sums > 0) x.sums = static_cast<uint4*>(workspace->alloc_bytes(p.sums, 256).data);
    if (p.flags > 0) x.flags = static_cast<unsigned*>(workspace->alloc_bytes(p.flags, 256).data);
    launch_wide_prepare(C::kOrder, C::kShort, a, Columns, x,
                        static_cast<int>(p.flags / sizeof(unsigned)), work.under, stream);
    static ::ninferno::PerDevice<wide::AskedSplit> asked;
    wide::ask_device(asked, kernel, kShared, work.under);
    // Under the preparation where the pass is one for it (wide::kCarveout), else behind it.
    CUDA_CHECK(pdl::launch({grid, dim3(kWideThreads), kShared, stream}, work.under, false, kernel,
                           a, x, work));
    if (work.collectors() > 0) launch_wide_collect(a, work, x, stream);
}

// By the units' width, which the grid chose.
template <class C, bool Gated>
void launch_pass(const wide::CallArgs<Gated>& a, Epilogue epilogue, WorkspaceArena* workspace,
                 cudaStream_t stream) {
    static_assert(std::size(kWideColumns) == 3);
    WideGrid work = wide_launch_grid(a.k, a.rows, epilogue, a.tokens);
    work.ahead    = wide::kAsksAhead<C> && wide_asks_ahead(work, device_class().sms);
    work.under    = pdl::supported() && wide_begins_under(work, a.tokens, device_class().sms);
    work.early    = work.under ? wide_early_ctas(a.tokens, device_class().sms) : 0;
    if (work.columns == kWideColumns[0]) {
        launch_pass<C, kWideColumns[0]>(a, work, workspace, stream);
    } else if (work.columns == kWideColumns[1]) {
        launch_pass<C, kWideColumns[1]>(a, work, workspace, stream);
    } else {
        launch_pass<C, kWideColumns[2]>(a, work, workspace, stream);
    }
}

} // namespace

template <WeightCodec Codec>
void launch_wide_codec(Epilogue epilogue, const GemmArgs& args, WorkspaceArena* workspace,
                       cudaStream_t stream) {
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 80
    // No FP16 m16n8k16 MMA on this architecture: wide_refusal admits nothing.
    throw std::logic_error("generic wide: this build has no kernels of it");
#else
    const auto launch = [&]<class C>() {
        if (epilogue == Epilogue::SwiGlu) {
            launch_pass<C>(wide::CallArgs<true>{args}, epilogue, workspace, stream);
        } else {
            launch_pass<C>(wide::CallArgs<false>{args, epilogue == Epilogue::AddResidual ? 1 : 0},
                           epilogue, workspace, stream);
        }
    };
    using C = typename wide::CodecOf<Codec>::type;
    if constexpr (wide_short_rows(Codec)) {
        if (args.k % kWideStageK != 0) {
            if constexpr (C::kRowNumbers)
                return launch.template operator()<typename C::AsShort>();
            else
                return launch.template operator()<wide::ShortRows<C>>();
        }
    }
    launch.template operator()<C>();
#endif
}

} // namespace ninferno::ops::detail::generic
