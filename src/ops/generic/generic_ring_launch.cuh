#pragma once

// The launch of the int8 ring tile (generic_ring.cuh) on a codec's weights: the call as the kernel
// reads it with its epilogues, the kernels of the codec, their launch. A translation unit a codec
// (generic_ring_q4k.cu and the rest) instantiates launch_ring_codec: the kernels of four codecs in
// one took ptxas nine minutes. generic_ring.cu calls them.

#include "core/device.h"
#include "core/device_class.h"
#include "core/kernel_occupancy.h"
#include "core/pdl.cuh"
#include "core/per_device.h"
#include "core/weight_walk.h"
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
#define NINFERNO_RING_CODEC_OF(CODEC, TYPE, ROW_BYTES, MINS, TABLE_BYTES, GROUP, DECODE)           \
    template <>                                                                                    \
    struct CodecOf<WeightCodec::CODEC> {                                                           \
        using type = TYPE;                                                                         \
        static_assert(shared_of<type>() == RingCodec{ROW_BYTES, MINS, TABLE_BYTES} &&              \
                      type::kGroup == GROUP);                                                      \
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

    // A lane's outputs of grid rows r and r + 8: FloatSums or ExactSums (generic_ring.cuh).
    //
    // A call of one output segment without an epilogue flag has a path of its own: a CTA has
    // nothing else to issue at its last tile's end, so a small call sees every instruction here
    // (RTX 5090, Q4_K 3840x4096 at 8 tokens: 9.44 us by the general path, 9.18 by this).
    template <class Sums>
    __device__ __forceinline__ void store(int r, const Lane& lane, const Sums& sums) const {
        if (segments == 1 && relu2 == 0 && gelu_gate == 0) {
            store_rows<true>(r, lane, sums);
        } else {
            store_rows<false>(r, lane, sums);
        }
    }

    template <bool Plain, class Sums>
    __device__ __forceinline__ void store_rows(int r, const Lane& lane, const Sums& sums) const {
#pragma unroll
        for (int half = 0; half < (Gated ? 1 : 2); ++half) {
            const int l = Gated ? (r >> 4) * 8 + (r & 7) : r + 8 * half;
            if (l >= rows) return;
#pragma unroll
            for (int i = 0; i < Sums::kTokens; ++i) {
                const int token = Sums::token(lane, i);
                if (token >= tokens) break;
                // The up factor of a gated row, else unused.
                store_value<Plain>(l, token, sums.value(lane, i, half), sums.value(lane, i, 1));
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

// The quantizer of the launch, into `x` (generic_ring.cu, one copy for the codecs' files).
void launch_ring_quantizer(const GemmArgs& args, const RingLaunch& launch,
                           const ring::ActivationLayout& layout, const ring::Activation& x,
                           cudaStream_t stream);

namespace {

// The call as a companion of its graph reads the weight ahead of it (core/weight_walk.h).
template <bool Gated>
WalkCall walk_call(const ring::CallArgs<Gated>& a, const RingLaunch& l) {
    const std::int32_t blocks = a.k / kRingStageK;
    WalkCall call{.blocks      = blocks,
                  .rows        = a.rows,
                  .first_row   = a.row_begin,
                  .up_offset   = a.up_offset,
                  .gated       = Gated ? 1 : 0,
                  .tile_rows   = l.tile.rows,
                  .step_blocks = l.tile.superblocks,
                  .tiles       = l.grid.tiles,
                  .steps       = l.grid.steps,
                  .shares      = l.grid.ctas};
    const std::uint8_t* const planes[] = {a.codes, a.high, a.scales};
    for (int p = 0; p < 3; ++p) {
        const std::int32_t bytes = l.plane_bytes[p];
        if (bytes != 0) { call.planes[p] = {planes[p], blocks * bytes, bytes}; }
    }
    return call;
}

// Whether the CTAs an SM holds of a launch leave the companion of its graph a CTA's registers and
// shared memory (kRingCompanionRegisters, kRingCompanionBytes). The 16-bit tiles of 48 and 64
// columns leave no registers.
inline bool ring_leaves_companion(const cudaFuncAttributes& kernel, const RingLaunch& l,
                                  std::size_t shared) {
    const DeviceClass& board = device_class();
    const int threads        = l.tile.threads();
    const int most           = resident_ctas_per_sm(
        board, {kernel.numRegs, kernel.sharedSizeBytes, threads, shared, true});
    const int held = std::min(most, (l.grid.ctas + board.sms - 1) / board.sms);
    return held * threads * ((kernel.numRegs + 7) / 8 * 8) + kRingCompanionRegisters <=
               board.registers_per_sm &&
           held * (kernel.sharedSizeBytes + shared + 1024) + kRingCompanionBytes <=
               board.smem_per_sm;
}

// ring_smem begins where a tile's own shared memory ends, and its tables need a multiple of 1024
// there (entry_address): a tile keeps none.
template <class Kernel>
bool tables_aligned(Kernel kernel) {
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    if (attributes.sharedSizeBytes % 1024 != 0) {
        throw std::logic_error("generic ring: a tile with shared memory of its own");
    }
    return true;
}

template <class C, int Columns, int Rows, int Superblocks, int Planes, bool Direct, bool Gated>
void launch_tile(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                 cudaStream_t stream) {
    const auto kernel =
        ring::ring_kernel<C, Columns, Rows, Superblocks, Planes, Direct, ring::CallArgs<Gated>>;
    // What the launch's geometry asks for (ring_block_bytes): the tile's bytes at least.
    const auto shared = static_cast<std::size_t>(l.block_bytes);
    if (l.block_bytes < ring_shared_bytes(ring::shared_of<C>(), l.tile)) {
        throw std::logic_error("generic ring: a block smaller than its tile");
    }
    const dim3 grid(static_cast<unsigned>(l.grid.ctas));
    if (KernelResources* described = kernel_describe_target()) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        describe_kernel(*described, attributes, grid, l.tile.threads(), shared, false);
        return;
    }
    // To a block's most, not to this launch's bytes: those are the board's (ring_block_bytes), and
    // a selector's substitute of the device asks for other ones of the same kernel.
    static ::ninferno::PerDevice<bool> aligned, raised;
    (void)aligned.get([&](int) { return tables_aligned(kernel); });
    ::ninferno::allow_dynamic_smem(raised, kernel, kRingBlockBytes);
    bool room = true;
    if (WeightWalk::follows(stream)) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        // A tile that writes no marks leaves no room, whatever its registers (ring_marks).
        room = ring_marks(l.tile) && ring_leaves_companion(attributes, l, shared);
    }
    const WalkMarks marks = WeightWalk::marks(stream, walk_call(a, l), room, a.tokens);
    RingGrid work         = l.grid;
    work.marks            = marks.words;
    work.call             = marks.call;
    CUDA_CHECK(
        pdl::launch_dependent({grid, dim3(l.tile.threads()), shared, stream}, kernel, a, x, work));
}

// The kernel of the launch's tile, where that is the schedule's of `Columns` columns for a K of K:
// the form that quantizes the activation where the launch takes it (RingLaunch::direct). A 16-bit
// tile has one form (ring_direct).
template <class C, int Schedule, int Columns, int K, bool Gated>
void launch_width(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                  cudaStream_t stream) {
    constexpr RingCodec codec = ring::shared_of<C>();
    constexpr RingTile tile   = ring_schedule_tile(codec, Schedule, Columns, K);
    static_assert(ring_shared_bytes(codec, tile) <= kRingBlockBytes,
                  "the tile's two stages do not fit a block");
    if (!(l.tile == tile)) return;
    if constexpr (ring_direct(tile)) {
        if (l.direct) {
            launch_tile<C, Columns, tile.rows, tile.superblocks, tile.planes, true>(a, x, l,
                                                                                    stream);
            return;
        }
    }
    if constexpr (tile.planes == 1 || !ring_direct(tile)) {
        launch_tile<C, Columns, tile.rows, tile.superblocks, tile.planes, false>(a, x, l, stream);
    }
}

// The schedule's tiles of `Columns` columns: one, or one more for a long K.
template <class C, int Schedule, int Columns, bool Gated>
void launch_columns(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                    cudaStream_t stream) {
    constexpr RingCodec codec = ring::shared_of<C>();
    if constexpr (Columns <= ring_max_columns(Schedule) &&
                  (Schedule == kRingSplit ? ring_split_compiled(codec, Columns)
                                          : Columns >= ring_columns(Schedule, 1))) {
        constexpr int kShort = 2 * kRingStageK;
        launch_width<C, Schedule, Columns, kShort>(a, x, l, stream);
        if constexpr (!(ring_schedule_tile(codec, Schedule, Columns, kShort) ==
                        ring_schedule_tile(codec, Schedule, Columns, kRingAnyK))) {
            launch_width<C, Schedule, Columns, kRingAnyK>(a, x, l, stream);
        }
    }
}

template <class C, bool Gated, int... Eights>
void launch_kernel(const ring::CallArgs<Gated>& a, const ring::Activation& x, const RingLaunch& l,
                   cudaStream_t stream, std::integer_sequence<int, Eights...>) {
    (launch_columns<C, kRingA8, 8 * (Eights + 1)>(a, x, l, stream), ...);
    (launch_columns<C, kRingSplit, 8 * (Eights + 1)>(a, x, l, stream), ...);
    (launch_columns<C, kRingExact, 8 * (Eights + 1)>(a, x, l, stream), ...);
}

// One pass of the call: the tile alone where it quantizes its activation itself, its parts the
// arena's signals; else the quantizer into the workspace, then the tile. In an arena without as
// many signals an int8 tile runs after the quantizer, and one of 16 bits, which has no such form,
// on parts of the workspace set here.
template <class C, bool Gated>
void launch_pass(const ring::CallArgs<Gated>& a, RingLaunch l, WorkspaceArena* workspace,
                 cudaStream_t stream) {
    const std::make_integer_sequence<int, kRingMaxExactColumns / 8> eights{};
    const RingPlanes p = ring_planes(l, a.k);
    if (kernel_describe_target() != nullptr) {
        launch_kernel<C>(a, ring::Activation{}, l, stream, eights);
        return;
    }
    if (workspace == nullptr) throw std::invalid_argument("generic ring: no workspace");
    if (l.direct && p.parts <= workspace->page().signal_bytes) {
        const ring::Activation own{.parts = static_cast<uint4*>(workspace->page().signals)};
        launch_kernel<C>(a, own, l, stream, eights);
        return;
    }
    auto scope          = workspace->scope();
    const auto allocate = [&](std::size_t bytes) {
        return bytes > 0 ? workspace->alloc_bytes(bytes, 256).data : nullptr;
    };
    ring::Activation x;
    x.codes  = static_cast<std::uint8_t*>(allocate(p.codes));
    x.scales = static_cast<float*>(allocate(p.scales));
    x.sums   = static_cast<std::uint16_t*>(allocate(p.sums));
    x.parts  = static_cast<uint4*>(allocate(p.parts));
    l.direct = l.direct && l.tile.planes == 2;
    if (l.direct) {
        CUDA_CHECK(cudaMemsetAsync(x.parts, 0xff, p.parts, stream));
    } else {
        launch_ring_quantizer(a, l, {C::kPair, C::kOrder, C::kMins}, x, stream);
    }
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
