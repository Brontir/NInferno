#pragma once

// The launch of the wide tile (generic_wide.cuh) on a codec's weights. A translation unit a family
// of codecs (generic_wide_kquant.cu, _ggml32.cu, _codebook.cu) instantiates launch_wide_codec, which
// generic_wide.cu calls.

#include "core/device.h"
#include "core/kernel_occupancy.h"
#include "core/pdl.cuh"
#include "core/per_device.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_wide.h"
#include "ops/generic/generic_wide_call.cuh"

#include <cstddef>
#include <iterator>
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

} // namespace wide

// The launch that prepares the call's activation for units of `columns` tokens (generic_wide.cu).
void launch_wide_prepare(WideOrder order, const GemmArgs& args, int columns,
                         const wide::Activation& x, int flags, cudaStream_t stream);

// The launch that adds up what the tile's CTAs left, where none of them stores it
// (WideGrid::collectors; generic_wide.cu).
template <bool Gated>
void launch_wide_collect(const wide::CallArgs<Gated>& a, const WideGrid& work,
                         const wide::Activation& x, cudaStream_t stream);

namespace {

template <class C, int Columns, bool Gated>
void launch_pass(const wide::CallArgs<Gated>& a, const WideGrid& work, WorkspaceArena* workspace,
                 cudaStream_t stream) {
    const auto kernel = wide::wide_kernel<C, Columns, wide::CallArgs<Gated>>;
    const dim3 grid(static_cast<unsigned>(work.ctas()));
    constexpr std::size_t kShared = kWideOutputBytes + C::kTable;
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
    launch_wide_prepare(C::kOrder, a, Columns, x, static_cast<int>(p.flags / sizeof(unsigned)),
                        stream);
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, kShared);
    // Behind the preparation, not beside it. A kernel that starts on an SM before the one ahead has
    // left it keeps that one's split of the SM's memory, and the preparation's, all shared, leaves
    // no L1 for the activation that this kernel's eight warps read together: an RTX 5090 took 163 us
    // for 93 (3840x3840, 1024 tokens).
    CUDA_CHECK(pdl::launch({grid, dim3(kWideThreads), kShared, stream}, false, false, kernel, a, x,
                           work));
    if (work.collectors() > 0) launch_wide_collect(a, work, x, stream);
}

// By the units' width, which the grid chose.
template <class C, bool Gated>
void launch_pass(const wide::CallArgs<Gated>& a, Epilogue epilogue, WorkspaceArena* workspace,
                 cudaStream_t stream) {
    static_assert(std::size(kWideColumns) == 3);
    WideGrid work = wide_launch_grid(a.k, a.rows, epilogue, a.tokens);
    work.ahead    = wide::kAsksAhead && wide_asks_ahead(work, device_class().sms);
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
    using C = typename wide::CodecOf<Codec>::type;
    if (epilogue == Epilogue::SwiGlu) {
        launch_pass<C>(wide::CallArgs<true>{args}, epilogue, workspace, stream);
    } else {
        launch_pass<C>(wide::CallArgs<false>{args, epilogue == Epilogue::AddResidual ? 1 : 0},
                       epilogue, workspace, stream);
    }
#endif
}

} // namespace ninferno::ops::detail::generic
