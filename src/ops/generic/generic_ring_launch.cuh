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
    struct WorkOf<TYPE> {                                                                          \
        static constexpr RingWork value{GROUP, DECODE};                                            \
    };                                                                                             \
    template <>                                                                                    \
    struct CodecOf<WeightCodec::CODEC> {                                                           \
        using type = TYPE;                                                                         \
        static_assert(shared_of<type>() ==                                                         \
                          RingCodec{ROW_BYTES, MINS, TABLE_BYTES, {GROUP, DECODE}} &&              \
                      type::kGroup == GROUP);                                                      \
    };
NINFERNO_RING_CODECS(NINFERNO_RING_CODEC_OF)
#undef NINFERNO_RING_CODEC_OF

// The call as the kernel reads it (generic_ring.cuh Args): its weight rows and its outputs. Gated
// is SwiGLU, whose grid rows are eight of the gate, then the same eight of the up factor.
template <bool Gated>
struct CallArgs : GemmArgs {
    static constexpr bool kPasses = false; // PassArgs
    int add_residual              = 0;     // AddResidual, else Store (Gated: neither)

    // The parent row behind grid row r. The rows past the last repeat it: summed, never stored.
    __device__ __forceinline__ int row(int r) const {
        if constexpr (Gated) {
            const int l = min((r >> 4) * 8 + (r & 7), rows - 1);
            return row_begin + l + ((r & 8) != 0 ? up_offset : 0);
        } else {
            return row_begin + min(r, rows - 1);
        }
    }

    // A lane's outputs of grid rows r and r + 8: FloatSums or ExactSums (generic_ring.cuh). The
    // values are store_output's (generic_gemm.cuh), operation by operation, so the same bytes.
    //
    // A CTA has nothing else to issue at its last tile's end, so a small call sees every
    // instruction here, and a tile of 64 columns has 32 outputs a lane. So a row's segment is
    // found once and not once an output, the epilogues share one path, and the residuals are asked
    // for together: one trip to the L2 a tile, not one a token (DECISIONS 149).
    // `skip`: the tokens of the passes before the CTA's own (PassArgs).
    template <class Sums>
    __device__ __forceinline__ void store(int r, const Lane& lane, const Sums& sums,
                                          int skip = 0) const {
        if constexpr (Gated) {
            store_rows<1>((r >> 4) * 8 + (r & 7), 0, lane, sums, skip);
        } else {
            store_pair(r, 8, lane, sums, skip);
        }
    }

protected:
    // A lane's outputs of rows l and l + apart (not Gated).
    template <class Sums>
    __device__ __forceinline__ void store_pair(int l, int apart, const Lane& lane, const Sums& sums,
                                               int skip) const {
        if constexpr (Sums::kRowsTogether) {
            store_rows<2>(l, 0, lane, sums, skip, apart);
        } else {
            store_rows<1>(l, 0, lane, sums, skip);
            store_rows<1>(l + apart, 1, lane, sums, skip);
        }
    }

    // The outputs of `Rows` rows, l and l + apart, whose sums are the lane's halves from `half` on.
    template <int Rows, class Sums>
    __device__ __forceinline__ void store_rows(int l, int half, const Lane& lane, const Sums& sums,
                                               int skip, int apart = 8) const {
        constexpr int kTokens = Sums::kTokens;
        Place place[Rows];
        float v[Rows][kTokens];
#pragma unroll
        for (int h = 0; h < Rows; ++h) {
            place[h] = place_of(l + apart * h, Sums::first_token(lane), skip);
#pragma unroll
            for (int i = 0; i < kTokens; ++i) v[h][i] = sums.value(lane, i, half + h);
        }
        if constexpr (Gated) {
#pragma unroll
            for (int i = 0; i < kTokens; ++i) v[0][i] = gate(v[0][i]) * sums.value(lane, i, 1);
        } else if (add_residual != 0) {
            // None is a zero: a register that a load may leave as it was would be kept through the
            // units' loop for it, twenty of them at 40 columns.
            __nv_bfloat16 before[Rows][kTokens];
#pragma unroll
            for (int h = 0; h < Rows; ++h) {
#pragma unroll
                for (int i = 0; i < kTokens; ++i) {
                    before[h][i] = __ushort_as_bfloat16(0);
                    if (Sums::ahead(i) < place[h].tokens)
                        before[h][i] = *place[h].at(Sums::ahead(i));
                }
            }
#pragma unroll
            for (int h = 0; h < Rows; ++h) {
#pragma unroll
                for (int i = 0; i < kTokens; ++i) {
                    v[h][i] = __fadd_rn(v[h][i], __bfloat162float(before[h][i]));
                }
            }
        } else if (relu2 != 0) {
#pragma unroll
            for (int h = 0; h < Rows; ++h) {
#pragma unroll
                for (int i = 0; i < kTokens; ++i) {
                    const float positive = fmaxf(v[h][i], 0.0F);
                    v[h][i]              = positive * positive;
                }
            }
        }
#pragma unroll
        for (int h = 0; h < Rows; ++h) {
#pragma unroll
            for (int i = 0; i < kTokens; ++i) {
                if (Sums::ahead(i) < place[h].tokens) {
                    *place[h].at(Sums::ahead(i)) = __float2bfloat16_rn(v[h][i]);
                }
            }
        }
    }

    // Where a lane's outputs of a row lie: that of its first token, the bytes from a token to the
    // next, and the call's tokens from its first on, none past the call's last row.
    struct Place {
        std::uint8_t* first;
        unsigned apart;
        int tokens;

        __device__ __forceinline__ __nv_bfloat16* at(int ahead) const {
            return reinterpret_cast<__nv_bfloat16*>(
                first + static_cast<std::uint64_t>(static_cast<unsigned>(ahead)) * apart);
        }
    };

    __device__ __forceinline__ Place place_of(int l, int token, int skip) const {
        void* to = out[0];
        int from = 0, stride = ld[0];
        if (segments > 1) {
#pragma unroll
            for (int s = 1; s < kMaxSegments; ++s) {
                if (s < segments && l >= segment_end[s - 1]) {
                    to     = out[s];
                    from   = segment_end[s - 1];
                    stride = ld[s];
                }
            }
        }
        const unsigned apart = 2U * static_cast<unsigned>(stride);
        auto* first = static_cast<std::uint8_t*>(to) + 2 * static_cast<std::int64_t>(l - from) +
                      static_cast<std::uint64_t>(static_cast<unsigned>(token + skip)) * apart;
        // One sum for the tokens' addresses: left to itself the compiler adds its parts at each.
        asm volatile("" : "+l"(first));
        return {first, apart, l < rows ? tokens - token : 0};
    }

    // generic_gate (generic_gemm.cuh) with one exponential and one division for both gates.
    __device__ __forceinline__ float gate(float v) const {
        constexpr float kTwoSqrt2Pi = 1.59576912160573071176F;
        const float u = gelu_gate != 0 ? kTwoSqrt2Pi * (v + 0.044715F * v * v * v) : v;
        return v / (1.0F + expf(-u));
    }
};

// NVFP4's rows by the lines of its scales. A line of 128 bytes holds the scales of eight rows that
// follow one another, for the 64 values of four blocks of 32 such rows, a group of 128
// (nvfp4_scale_offset): a tile of 32 rows that follow one another takes a quarter of each line it
// reads, and three more tiles read it again. With `lines` the tile's rows are eight of each of the
// four blocks, and it takes its lines whole. The rows of a group that the call does not fill stay
// in their order. Every row keeps its sums and its outputs, so the bytes are the same.
template <bool Gated>
struct LineArgs : CallArgs<Gated> {
    int lines = 0;

    // The call's row in place `l` of the tiles' order.
    __device__ __forceinline__ int line(int l) const {
        if (lines == 0 || (l | 127) >= this->rows) return l;
        return (l & ~127) | (l & 7) | ((l >> 5) & 3) << 3 | ((l >> 3) & 3) << 5;
    }

    __device__ __forceinline__ int row(int r) const {
        if constexpr (Gated) {
            const int l = min((r >> 4) * 8 + (r & 7), this->rows - 1);
            return this->row_begin + line(l) + ((r & 8) != 0 ? this->up_offset : 0);
        } else {
            return this->row_begin + line(min(r, this->rows - 1));
        }
    }

    template <class Sums>
    __device__ __forceinline__ void store(int r, const Lane& lane, const Sums& sums,
                                          int skip = 0) const {
        if constexpr (Gated) {
            this->template store_rows<1>(line((r >> 4) * 8 + (r & 7)), 0, lane, sums, skip);
        } else {
            const int l = line(r);
            this->store_pair(l, line(r + 8) - l, lane, sums, skip);
        }
    }
};

// The arguments of a codec's calls.
template <class C>
inline constexpr bool kTakesLines = false;
template <>
inline constexpr bool kTakesLines<Nvfp4> = kRingBuildArch < 89;

// Several passes of a call in one launch (ring_passes_together), `tokens` tokens each. A type of
// its own, so a kernel of its own: the one-pass kernels, which the rounds run, keep their code.
template <bool Gated>
struct PassArgs : CallArgs<Gated> {
    static constexpr bool kPasses = true;
    int passes                    = 1;
};

} // namespace ring

// The quantizer of the launch, into `x`, of whose parts it sets the first `parts` missing
// (generic_ring.cu, one copy for the codecs' files).
void launch_ring_quantizer(const GemmArgs& args, const RingLaunch& launch,
                           const ring::ActivationLayout& layout, const ring::Activation& x,
                           int parts, cudaStream_t stream);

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

// Whether a call's tiles take their rows by the lines of its scales (ring::LineArgs): where its
// matrices begin with a group of 128 rows, whatever their size. Calls of 1 to 8 tokens against rows
// in their order, seven matrices of 4 to 89 M values: RTX 3060 2 to 22 % shorter, RTX 3090 0 to 22
// (DECISIONS 472).
inline bool ring_takes_lines(const GemmArgs& a) {
    return a.row_begin % 128 == 0 && a.up_offset % 128 == 0;
}

template <class C, int Columns, int Rows, int Superblocks, int Planes, bool Direct, class Args>
void launch_tile(const Args& a, const ring::Activation& x, const RingLaunch& l,
                 cudaStream_t stream) {
    const auto kernel = ring::ring_kernel<C, Columns, Rows, Superblocks, Planes, Direct, Args>;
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
    if (!Args::kPasses && WeightWalk::follows(stream)) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        // A tile that writes no marks leaves no room, whatever its registers (ring_marks).
        room = ring_marks(ring::shared_of<C>(), ring::WorkOf<C>::value, l.tile) &&
               ring_leaves_companion(attributes, l, shared);
    }
    RingGrid work = l.grid;
    if constexpr (!Args::kPasses) {
        const WalkMarks marks = WeightWalk::marks(stream, walk_call(a, l), room, a.tokens);
        work.marks            = marks.words;
        work.call             = marks.call;
    }
    CUDA_CHECK(
        pdl::launch_dependent({grid, dim3(l.tile.threads()), shared, stream}, kernel, a, x, work));
}

// The kernel of the launch's tile, where that is the schedule's of `Columns` columns for a K of K:
// the form that quantizes the activation where the launch takes it (RingLaunch::direct). A 16-bit
// tile has one form (ring_direct).
template <class C, int Schedule, int Columns, int K, class Args>
void launch_width(const Args& a, const ring::Activation& x, const RingLaunch& l,
                  cudaStream_t stream) {
    constexpr RingCodec codec = ring::shared_of<C>();
    constexpr RingTile tile   = ring_schedule_tile(codec, Schedule, Columns, K);
    static_assert(ring_shared_bytes(codec, tile) <= kRingBlockBytes,
                  "the tile's two stages do not fit a block");
    if (!(l.tile == tile)) return;
    if constexpr (ring_direct(codec, tile)) {
        if (l.direct) {
            launch_tile<C, Columns, tile.rows, tile.superblocks, tile.planes, true>(a, x, l,
                                                                                    stream);
            return;
        }
    }
    if constexpr (tile.planes == 1 || !ring_direct(codec, tile)) {
        launch_tile<C, Columns, tile.rows, tile.superblocks, tile.planes, false>(a, x, l, stream);
    }
}

// The schedule's tiles of `Columns` columns: one, or one more for a long K.
template <class C, int Schedule, int Columns, class Args>
void launch_columns(const Args& a, const ring::Activation& x, const RingLaunch& l,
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

template <class C, class Args, int... Eights>
void launch_kernel(const Args& a, const ring::Activation& x, const RingLaunch& l,
                   cudaStream_t stream, std::integer_sequence<int, Eights...>) {
    (launch_columns<C, kRingA8, 8 * (Eights + 1)>(a, x, l, stream), ...);
    (launch_columns<C, kRingSplit, 8 * (Eights + 1)>(a, x, l, stream), ...);
    (launch_columns<C, kRingExact, 8 * (Eights + 1)>(a, x, l, stream), ...);
}

// The passes of the launch (RingLaunch::passes), most often one: the tile alone where it quantizes
// its activation itself, else the quantizer into the workspace, then the tile. The parts are the
// arena's signals where the tile sets them back. In an arena without as many an int8 tile runs
// after the quantizer, and one of 16 bits, which has no such form, on parts of the workspace set
// here.
template <class C, bool Gated>
void launch_passes(const ring::CallArgs<Gated>& a, RingLaunch l, WorkspaceArena* workspace,
                   cudaStream_t stream) {
    const auto launch = [&](const ring::Activation& x) {
        if (l.passes == 1) {
            constexpr std::make_integer_sequence<int, kRingMaxExactColumns / 8> kEights;
            if constexpr (ring::kTakesLines<C>) {
                launch_kernel<C>(ring::LineArgs<Gated>{a, ring_takes_lines(a) ? 1 : 0}, x, l,
                                 stream, kEights);
            } else {
                launch_kernel<C>(a, x, l, stream, kEights);
            }
            return;
        }
        ring::PassArgs<Gated> together{a};
        together.tokens = a.tokens / l.passes;
        together.passes = l.passes;
        launch_columns<C, kRingExact, kRingMaxColumns>(together, x, l, stream);
    };
    if (kernel_describe_target() != nullptr) {
        launch(ring::Activation{});
        return;
    }
    if (workspace == nullptr) throw std::invalid_argument("generic ring: no workspace");
    const RingPlanes p = ring_planes(l, a.k);
    const bool signals =
        ring_sets_back(l.tile, l.direct) && p.parts <= workspace->page().signal_bytes;
    auto* const held = static_cast<uint4*>(workspace->page().signals);
    if (l.direct && signals) {
        launch(ring::Activation{.parts = held});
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
    x.parts  = signals ? held : static_cast<uint4*>(allocate(p.parts));
    l.direct = l.direct && l.tile.planes == 2;
    if (l.direct) {
        CUDA_CHECK(cudaMemsetAsync(x.parts, 0xff, p.parts, stream));
    } else {
        launch_ring_quantizer(a, l, {C::kPair, C::kOrder, C::kMins}, x,
                              signals ? 0 : static_cast<int>(p.parts / sizeof(uint4)), stream);
    }
    launch(x);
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
        launch_passes<C>(ring::CallArgs<true>{args}, l, workspace, stream);
    } else {
        launch_passes<C>(ring::CallArgs<false>{args, epilogue == Epilogue::AddResidual ? 1 : 0}, l,
                         workspace, stream);
    }
#endif
}

} // namespace ninferno::ops::detail::generic
