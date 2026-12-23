#pragma once

// The launch of the int8 ring tile (generic_ring.cuh) on a codec's weights: the call as the kernel
// reads it with its epilogues, the kernels of the codec, their launch. A translation unit a codec
// (generic_ring_q4k.cu and the rest) instantiates launch_ring_codec: the kernels of four codecs in
// one took ptxas nine minutes. generic_ring.cu calls them.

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

namespace ring {

// The kernel's codec of a weight codec, by NINFERNO_RING_CODECS.
template <WeightCodec>
struct CodecOf;
#define NINFERNO_RING_CODEC_OF(CODEC, TYPE, ROW_BYTES, MINS, TABLE_BYTES)                          \
    template <>                                                                                    \
    struct CodecOf<WeightCodec::CODEC> {                                                           \
        using type = TYPE;                                                                         \
        static_assert(shared_of<type>() == RingCodec{ROW_BYTES, MINS, TABLE_BYTES});               \
    };
NINFERNO_RING_CODECS(NINFERNO_RING_CODEC_OF)
#undef NINFERNO_RING_CODEC_OF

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

    // A lane's outputs: sum[n] holds grid rows r (0, 1) and r + 8 (2, 3) at the tile's columns
    // 8n + 2c and the one after it, two tokens or the planes of one.
    //
    // A call of one output segment without an epilogue flag has a path of its own: a CTA has
    // nothing else to issue at its last tile's end, so a small call sees every instruction here
    // (RTX 5090, Q4_K 3840x4096 at 8 tokens: 9.44 us by the general path, 9.18 by this).
    template <int Planes, int NT>
    __device__ __forceinline__ void store(int r, int c, const float (&sum)[NT][4]) const {
        if (segments == 1 && relu2 == 0 && gelu_gate == 0) {
            store_rows<true, Planes>(r, c, sum);
        } else {
            store_rows<false, Planes>(r, c, sum);
        }
    }

    template <bool Plain, int Planes, int NT>
    __device__ __forceinline__ void store_rows(int r, int c, const float (&sum)[NT][4]) const {
        // The lane's i-th token of row r + 8 half.
        const auto value = [&](int i, int half) {
            if constexpr (Planes == 2) {
                return sum[i][2 * half] + sum[i][2 * half + 1];
            } else {
                return sum[i >> 1][2 * half + (i & 1)];
            }
        };
#pragma unroll
        for (int half = 0; half < (Gated ? 1 : 2); ++half) {
            const int l = Gated ? (r >> 4) * 8 + (r & 7) : r + 8 * half;
            if (l >= rows) return;
#pragma unroll
            for (int i = 0; i < 2 * NT / Planes; ++i) {
                const int token = Planes == 2 ? 4 * i + c : (i >> 1) * 8 + 2 * c + (i & 1);
                if (token >= tokens) break;
                // The up factor of a gated row, else unused.
                store_value<Plain>(l, token, value(i, half), value(i, 1));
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

template <class C, int Columns, int Rows, int Superblocks, int Planes, bool Direct, bool Gated>
void launch_tile(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                 cudaStream_t stream) {
    const auto kernel =
        ring::ring_kernel<C, Columns, Rows, Superblocks, Planes, Direct, ring::CallArgs<Gated>>;
    const auto shared = static_cast<std::size_t>(ring_shared_bytes(ring::shared_of<C>(), l.tile));
    const dim3 grid(static_cast<unsigned>(l.grid.ctas));
    if (KernelResources* described = kernel_describe_target()) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        describe_kernel(*described, attributes, grid, l.tile.threads(), shared, false);
        return;
    }
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, shared);
    CUDA_CHECK(pdl::launch_dependent({grid, dim3(l.tile.threads()), shared, stream}, kernel, a, x,
                                     l.grid));
}

// The kernel of the launch's tile, where the schedule gives that tile `Columns` columns: without
// codes in `x` the form that quantizes them, where the tile has one (ring_direct).
template <class C, int Schedule, int Columns, bool Gated>
void launch_width(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                  cudaStream_t stream) {
    constexpr RingCodec codec = ring::shared_of<C>();
    if constexpr (Schedule == kRingSplit ? ring_split_compiled(codec, Columns)
                                         : Columns >= ring_columns(Schedule, 1)) {
        constexpr RingTile tile = ring_schedule_tile(codec, Schedule, Columns);
        static_assert(ring_shared_bytes(codec, tile) <= kRingBlockBytes,
                      "the tile's two stages do not fit a block");
        if (!(l.tile == tile)) return;
        if constexpr (ring_direct(tile)) {
            if (x.codes == nullptr) {
                launch_tile<C, Columns, tile.rows, tile.superblocks, tile.planes, true>(a, x, l,
                                                                                        stream);
                return;
            }
        }
        launch_tile<C, Columns, tile.rows, tile.superblocks, tile.planes, false>(a, x, l, stream);
    }
}

template <class C, bool Gated, int... Eights>
void launch_kernel(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                   cudaStream_t stream, std::integer_sequence<int, Eights...>) {
    (launch_width<C, kRingA8, 8 * (Eights + 1)>(a, x, l, stream), ...);
    (launch_width<C, kRingSplit, 8 * (Eights + 1)>(a, x, l, stream), ...);
    (launch_width<C, kRingExact, 8 * (Eights + 1)>(a, x, l, stream), ...);
}

// One pass of the call: the tile alone where it quantizes its activation itself (a kernel describe
// takes it so), else the quantizer into the workspace, then the tile. The quantizer has as many
// threads as blocks to quantize, and enough that the parts it also sets take each four stores at
// most.
template <class C, bool Gated>
void launch_pass(const ring::CallArgs<Gated>& a, const RingLaunch& l, WorkspaceArena* workspace,
                 cudaStream_t stream) {
    const std::make_integer_sequence<int, kRingMaxColumns / 8> eights{};
    const RingPlanes p = ring_planes(l, a.k);
    if (kernel_describe_target() != nullptr) {
        launch_kernel<C>(a, ring::Activation{}, l, stream, eights);
        return;
    }
    if (workspace == nullptr) throw std::invalid_argument("generic ring: no workspace");
    if (ring_direct(l.tile) && p.parts <= workspace->page().signal_bytes) {
        const ring::Activation own{.parts = static_cast<float4*>(workspace->page().signals)};
        launch_kernel<C>(a, own, l, stream, eights);
        return;
    }
    auto scope          = workspace->scope();
    const auto allocate = [&](std::size_t bytes) {
        return bytes > 0 ? workspace->alloc_bytes(bytes, 256).data : nullptr;
    };
    ring::Activation x;
    x.codes           = static_cast<std::uint8_t*>(allocate(p.codes));
    x.scales          = static_cast<float*>(allocate(p.scales));
    x.sums            = static_cast<std::uint16_t*>(allocate(p.sums));
    x.parts           = static_cast<float4*>(allocate(p.parts));
    const int parts   = static_cast<int>(p.parts / sizeof(float4));
    const int threads = std::max(a.k / 32 * a.tokens, (parts + 3) / 4);
    const dim3 blocks(
        static_cast<unsigned>((threads + ring::kQuantizeThreads - 1) / ring::kQuantizeThreads));
    const auto quantize =
        l.tile.planes == 2 ? ring::ring_quantize_kernel<2> : ring::ring_quantize_kernel<1>;
    CUDA_CHECK(pdl::launch_dependent({blocks, dim3(ring::kQuantizeThreads), 0, stream}, quantize,
                                     static_cast<const __nv_bfloat16*>(a.x), a.ldx, a.k, a.tokens,
                                     l.tile.columns, C::kPair, C::kOrder, x, parts));
    launch_kernel<C>(a, x, l, stream, eights);
}

} // namespace

template <WeightCodec Codec>
void launch_ring_codec(Epilogue epilogue, const GemmArgs& args, const RingLaunch& l,
                       WorkspaceArena* workspace, cudaStream_t stream) {
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 80
    // No int8 m16n8k32 MMA and no cp.async on this architecture: ring_refusal admits nothing.
    throw std::logic_error("generic ring: this build has no kernels of it");
#else
    using C = typename ring::CodecOf<Codec>::type;
    if (epilogue == Epilogue::SwiGlu) {
        launch_pass<C>(ring::CallArgs<true>{args}, l, workspace, stream);
    } else {
        launch_pass<C>(ring::CallArgs<false>{args, epilogue == Epilogue::AddResidual ? 1 : 0}, l,
                       workspace, stream);
    }
#endif
}

} // namespace ninferno::ops::detail::generic
