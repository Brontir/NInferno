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
void launch_ring(int, WeightCodec, Epilogue, const GemmArgs&, WorkspaceArena*, cudaStream_t) {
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
    //
    // A call of one output segment without an epilogue flag has a path of its own: a CTA has
    // nothing else to issue at its last tile's end, so a small call sees every instruction here
    // (RTX 5090, Q4_K 3840x4096 at 8 tokens: 9.44 us by the general path, 9.18 by this).
    template <int NT>
    __device__ __forceinline__ void store(int r, int t, const float (&sum)[NT][4]) const {
        if (segments == 1 && relu2 == 0 && gelu_gate == 0) {
            store_rows<true>(r, t, sum);
        } else {
            store_rows<false>(r, t, sum);
        }
    }

    template <bool Plain, int NT>
    __device__ __forceinline__ void store_rows(int r, int t, const float (&sum)[NT][4]) const {
#    pragma unroll
        for (int half = 0; half < (Gated ? 1 : 2); ++half) {
            const int l = Gated ? (r >> 4) * 8 + (r & 7) : r + 8 * half;
            if (l >= rows) return;
#    pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                const int token = (i >> 1) * 8 + t + (i & 1);
                if (token >= tokens) break;
                // The up factor of a gated row, else unused.
                store_value<Plain>(l, token, sum[i >> 1][2 * half + (i & 1)],
                                   sum[i >> 1][2 + (i & 1)]);
            }
        }
    }

    // The general path's operations in its order (store_output), so the same bytes.
    template <bool Plain>
    __device__ __forceinline__ void store_value(int l, int token, float value, float up) const {
        if constexpr (Plain) {
            auto* p =
                static_cast<__nv_bfloat16*>(out[0]) + static_cast<std::int64_t>(token) * ld[0] + l;
            if constexpr (Gated) {
                value = generic_silu(value) * up;
            } else if (add_residual != 0) {
                value = __fadd_rn(value, __bfloat162float(*p));
            }
            *p = __float2bfloat16_rn(value);
        } else if constexpr (Gated) {
            store_output<Epilogue::SwiGlu>(*this, l, token, generic_gate(*this, value) * up);
        } else if (add_residual != 0) {
            store_output<Epilogue::AddResidual>(*this, l, token, value);
        } else {
            store_output<Epilogue::Store>(*this, l, token, value);
        }
    }
};

} // namespace ring

namespace {

template <class C, int Columns, int Rows, int Superblocks, bool Gated>
void launch_tile(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                 cudaStream_t stream) {
    constexpr RingTile tile{Columns, Rows, Superblocks};
    const auto kernel = ring::ring_kernel<C, Columns, Rows, Superblocks, ring::CallArgs<Gated>>;
    const std::size_t shared{ring_shared_bytes(ring::shared_of<C>(), tile)};
    const dim3 grid(static_cast<unsigned>(l.grid.ctas));
    if (KernelResources* described = kernel_describe_target()) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        describe_kernel(*described, attributes, grid, tile.threads(), shared, false);
        return;
    }
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, shared);
    CUDA_CHECK(
        pdl::launch_dependent({grid, dim3(tile.threads()), shared, stream}, kernel, a, x, l.grid));
}

// The kernel of the launch's tile, where schedule `Schedule` has it at this width.
template <class C, int Columns, int Schedule, bool Gated>
void launch_schedule(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                     cudaStream_t stream) {
    constexpr RingTile tile = ring_schedule_tile(Schedule, Columns);
    if constexpr (ring_compiled(ring::shared_of<C>(), Schedule, Columns)) {
        if (l.tile == tile) launch_tile<C, Columns, tile.rows, tile.superblocks>(a, x, l, stream);
    }
}

template <class C, bool Gated, int... Tiles>
void launch_widths(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                   cudaStream_t stream, std::integer_sequence<int, Tiles...>) {
    (launch_schedule<C, 8 * (Tiles + 1), kRingPair>(a, x, l, stream), ...);
    (launch_schedule<C, 8 * (Tiles + 1), kRingSplit>(a, x, l, stream), ...);
}

// One slice of the call, at most kRingMaxColumns tokens: the activation into the workspace, then
// the tile. The quantizer has as many threads as blocks to quantize, and enough that the parts it
// also sets take each four stores at most. A kernel describe reads the tile's launch only.
template <class C, bool Gated>
void launch_slice(const ring::CallArgs<Gated>& a, const RingLaunch& l, WorkspaceArena* workspace,
                  cudaStream_t stream) {
    const std::make_integer_sequence<int, kRingMaxColumns / 8> every{};
    if (kernel_describe_target() != nullptr) {
        launch_widths<C>(a, ring::Activation{}, l, stream, every);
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
    const int parts   = static_cast<int>(p.parts / sizeof(float4));
    const int threads = std::max(a.k / 32 * a.tokens, (parts + 3) / 4);
    const dim3 blocks(
        static_cast<unsigned>((threads + ring::kQuantizeThreads - 1) / ring::kQuantizeThreads));
    CUDA_CHECK(pdl::launch_dependent({blocks, dim3(ring::kQuantizeThreads), 0, stream},
                                     ring::ring_quantize_kernel,
                                     static_cast<const __nv_bfloat16*>(a.x), a.ldx, a.k, a.tokens,
                                     l.tile.columns, C::kPair, C::kOrder, x, parts));
    launch_widths<C>(a, x, l, stream, every);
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
#    define NINFERNO_RING_CASE(CODEC, TYPE, ROW_BYTES, MINS, TABLE_BYTES)                          \
    case WeightCodec::CODEC:                                                                       \
        static_assert(ring::shared_of<TYPE>() == RingCodec{ROW_BYTES, MINS, TABLE_BYTES});         \
        return launch_codec<TYPE>(epilogue, args, l, workspace, stream);
        NINFERNO_RING_CODECS(NINFERNO_RING_CASE)
#    undef NINFERNO_RING_CASE
    default:
        break;
    }
    throw std::invalid_argument("generic ring: the format has no ring codec");
}

} // namespace

void launch_ring(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                 WorkspaceArena* workspace, cudaStream_t stream) {
    for (int first = 0; first < args.tokens; first += kRingMaxColumns) {
        const GemmArgs part =
            token_slice(args, first, std::min(kRingMaxColumns, args.tokens - first));
        launch_any_codec(codec, epilogue, part,
                         ring_launch(schedule, codec, args.k, args.rows, epilogue, part.tokens),
                         workspace, stream);
        if (kernel_describe_target() != nullptr) return;
    }
}

#endif

} // namespace ninferno::ops::detail::generic
