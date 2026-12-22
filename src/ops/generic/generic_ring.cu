// The int8 ring tile of the verify widths (Family::RingMma): the instances of generic_ring.cuh's
// kernel for the codecs of NINFERNO_RING_CODECS, their epilogues and their launch.

#include "core/device.h"
#include "core/device_class.h"
#include "core/pdl.cuh"
#include "core/per_device.h"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_ring.cuh"
#include "ops/generic/generic_ring.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninferno::ops::detail::generic {

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 80

// No int8 m16n8k32 MMA and no cp.async on this architecture: ring_refusal admits nothing.
void launch_ring(WeightCodec, Epilogue, const GemmArgs&, WorkspaceArena*, cudaStream_t) {
    throw std::logic_error("generic ring: this build has no kernels of it");
}

#else

namespace ring {

// The call as the kernel reads it (generic_ring.cuh Args): its weight rows and its outputs. Gated
// is SwiGLU, whose grid rows are eight of the gate, then the same eight of the up factor.
template <bool Gated>
struct CallArgs : GemmArgs {
    int add_residual = 0; // AddResidual, else Store (Gated: neither)

    // The parent row behind grid row r. The rows past the last repeat it: summed, never stored.
    __device__ __forceinline__ int row(int r) const {
        if constexpr (Gated) {
            const int l = min((r >> 4) * 8 + (r & 7), rows - 1);
            return row_begin + l + ((r & 8) != 0 ? up_offset : 0);
        } else {
            return row_begin + min(r, rows - 1);
        }
    }

    // A lane's outputs: sum[n] holds grid rows r (0, 1) and r + 8 (2, 3) at tokens 8n + t and the
    // one after it.
    template <int NT>
    __device__ __forceinline__ void store(int r, int t, const float (&sum)[NT][4]) const {
#    pragma unroll
        for (int half = 0; half < (Gated ? 1 : 2); ++half) {
            const int l = Gated ? (r >> 4) * 8 + (r & 7) : r + 8 * half;
            if (l >= rows) return;
#    pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                const int token = (i >> 1) * 8 + t + (i & 1);
                if (token >= tokens) return;
                const float value = sum[i >> 1][2 * half + (i & 1)];
                if constexpr (Gated) {
                    store_output<Epilogue::SwiGlu>(
                        *this, l, token, generic_gate(*this, value) * sum[i >> 1][2 + (i & 1)]);
                } else if (add_residual != 0) {
                    store_output<Epilogue::AddResidual>(*this, l, token, value);
                } else {
                    store_output<Epilogue::Store>(*this, l, token, value);
                }
            }
        }
    }
};

} // namespace ring

namespace {

template <class C, int NT, bool Gated>
void launch_tile(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                 cudaStream_t stream) {
    const auto kernel = ring::ring_kernel<C, NT, ring::CallArgs<Gated>>;
    const auto shared =
        static_cast<std::size_t>(l.shape.stages * ring::stage_bytes<C>(l.shape.warps, 8 * NT));
    const dim3 grid(static_cast<unsigned>(l.tiles * l.shape.parts));
    if (KernelResources* described = kernel_describe_target()) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        describe_kernel(*described, attributes, grid, l.shape.threads(), shared, false);
        return;
    }
    // The launch's shape decides the shared memory: the kernel may take all a block can have.
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, device_class().smem_per_block_optin);
    CUDA_CHECK(pdl::launch_dependent({grid, dim3(l.shape.threads()), shared, stream}, kernel, a, x,
                                     l.shape));
}

template <class C, bool Gated, int... Tiles>
void launch_columns(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                    cudaStream_t stream, std::integer_sequence<int, Tiles...>) {
    ((l.columns == 8 * (Tiles + 1) ? launch_tile<C, Tiles + 1>(a, x, l, stream) : void()), ...);
}

// One slice of the call, at most kRingMaxColumns tokens: the activation into the workspace, then
// the tile. A kernel describe reads the tile's launch only.
template <class C, bool Gated>
void launch_slice(const ring::CallArgs<Gated>& a, const RingLaunch& l, WorkspaceArena* workspace,
                  cudaStream_t stream) {
    const std::make_integer_sequence<int, kRingMaxColumns / 8> every{};
    if (kernel_describe_target() != nullptr) {
        launch_columns<C>(a, ring::Activation{}, l, stream, every);
        return;
    }
    if (workspace == nullptr) throw std::invalid_argument("generic ring: no workspace");
    auto scope          = workspace->scope();
    const RingPlanes p  = ring_planes(l, a.k);
    const auto allocate = [&](std::size_t bytes) {
        return bytes > 0 ? workspace->alloc_bytes(bytes, 256).data : nullptr;
    };
    ring::Activation x;
    x.codes  = static_cast<std::uint8_t*>(allocate(p.codes));
    x.scales = static_cast<float*>(allocate(p.scales));
    x.sums   = static_cast<std::uint16_t*>(allocate(p.sums));
    x.parts  = static_cast<float4*>(allocate(p.parts));
    x.flags  = static_cast<int*>(allocate(p.flags));
    if (!C::kMin) x.sums = nullptr;
    const int flags = x.flags != nullptr ? l.tiles : 0;
    const int tasks = std::max(a.k / 32 * a.tokens, flags);
    const dim3 blocks(
        static_cast<unsigned>((tasks + ring::kQuantizeThreads - 1) / ring::kQuantizeThreads));
    CUDA_CHECK(pdl::launch_dependent(
        {blocks, dim3(ring::kQuantizeThreads), 0, stream}, ring::ring_quantize_kernel,
        static_cast<const __nv_bfloat16*>(a.x), a.ldx, a.k, a.tokens, C::kPair, x, flags));
    launch_columns<C>(a, x, l, stream, every);
}

template <class C>
void launch_codec(Epilogue epilogue, const GemmArgs& args, const RingLaunch& l,
                  WorkspaceArena* workspace, cudaStream_t stream) {
    if (epilogue == Epilogue::SwiGlu) {
        launch_slice<C>(ring::CallArgs<true>{args}, l, workspace, stream);
    } else {
        launch_slice<C>(ring::CallArgs<false>{args, epilogue == Epilogue::AddResidual ? 1 : 0}, l,
                        workspace, stream);
    }
}

void launch_any_codec(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                      const RingLaunch& l, WorkspaceArena* workspace, cudaStream_t stream) {
    switch (codec) {
#    define NINFERNO_RING_CASE(CODEC, TYPE)                                                        \
    case WeightCodec::CODEC:                                                                       \
        return launch_codec<TYPE>(epilogue, args, l, workspace, stream);
        NINFERNO_RING_CODECS(NINFERNO_RING_CASE)
#    undef NINFERNO_RING_CASE
    default:
        break;
    }
    throw std::invalid_argument("generic ring: the format has no ring codec");
}

} // namespace

void launch_ring(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                 WorkspaceArena* workspace, cudaStream_t stream) {
    for (int first = 0; first < args.tokens; first += kRingMaxColumns) {
        const GemmArgs part =
            token_slice(args, first, std::min(kRingMaxColumns, args.tokens - first));
        launch_any_codec(codec, epilogue, part,
                         ring_launch(args.k, args.rows, epilogue, part.tokens), workspace, stream);
        if (kernel_describe_target() != nullptr) return;
    }
}

#endif

} // namespace ninferno::ops::detail::generic
