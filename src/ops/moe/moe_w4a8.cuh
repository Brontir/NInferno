#pragma once

// The grouped W4A8 kernel of the generic MoE Op: the expert stages (GateUp, Up, Down) on int8
// tensor cores. It is the generic projection path's W4A8 tile (ops/generic/generic_w4a8.cuh) with
// the MoE addressing of moe_gemm.cuh:
//   weights  the codec decodes the job's expert rows to int8 in shared memory once per 128-value
//            K tile (row_base + l * row_step, + up_offset for the up set), as the dense W4A8 does;
//   columns  blockIdx.y is the job (GemmArgs::sub_tiles is 1), whose slots are the tile's columns;
//            GateUp / Up gather each slot's token through packed_token from the quantized x, Down
//            reads the slot's row of the quantized intermediate;
//   epilogue the register MMA's (moe_activation on the gate and up sums, biases, BF16 out).
// The activation is quantized beforehand (w4a8_quantize_kernel's codes: int8 per value, a binary32
// scale and the block's sum per 32 values) into the Op's workspace. K tiles accumulate in order and
// nothing splits K, so a slot's bytes do not depend on the call's T or on its job's width.
//
// On the register MMA the experts decode to f16 / bf16 and run on the FP32-accumulate tier
// (RTX 5090 255, 4090 165, 3090 71 TFLOP/s); here they run on the int8 tier (1027 / 660 / 284).

#include "core/device.h"
#include "ops/generic/generic_w4a8.cuh"
#include "ops/moe/moe_gemm.cuh"
#include "ops/moe/moe_internal.h"
#include "ops/moe/moe_r8.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace ninferno::ops::detail::moe {

// The tile of a job of Columns slots (moe_w4a8_tile): 64 x 64 on 2 x 2 warps is the dense W4A8's.
template <int Columns>
using MoeW4a8Tile = generic::W4a8Schedule<Columns, moe_w4a8_tile_rows(Columns),
                                          Columns == 64 ? 2 : 1, Columns == 32 ? 4 : 2>;

// Four complete K tiles, with no row tail. Keep the same decoder and output policy.
template <class C>
struct MoeW4a8FourDown : C {
    static constexpr bool kFourDown = true;
};

template <class C>
inline constexpr bool kMoeFourDown = requires { C::kFourDown; };

// The CTA's weight tile of one K tile: W4a8Weights with the MoE row map. Tile row n of a gated
// stage is the gate (even 8-row group) or up (odd group) row of local row w4a4_local_row(n).
template <class C, class S, int Threads, bool Gated>
struct MoeW4a8Weights {
    static constexpr int kSpan   = generic::w4a8_span<C>();
    static constexpr int kStride = generic::w4a8_stride<C>();
    static constexpr bool kAux   = C::kMin || generic::w4a8_halves<C>();
    static_assert(4 % (kSpan * kStride) == 0);
    static constexpr int kLoads = 4 / kSpan;
    static constexpr int kTasks = S::kBlockN * kLoads;
    static constexpr int kPer   = (kTasks + Threads - 1) / Threads;
    typename C::Raw raw[kPer];
    bool ok[kPer];

    __device__ static __forceinline__ int first_block(int q) {
        return q % kStride + (q / kStride) * kSpan * kStride;
    }

    // The plain kernel's load: the bank's planes (GemmArgs::w), rows from row_base.
    __device__ __forceinline__ void load(const GemmArgs& a, std::int64_t row_base, int block_row,
                                         int tid, int k_tile) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int task  = tid + i * Threads;
            const int n     = task / kLoads;
            const int local = generic::w4a4_local_row<Gated, S::kBlockN>(block_row, n);
            const int kb    = k_tile * 4 + first_block(task % kLoads);
            // A K of whole 32-value blocks only: the last tile's blocks past K stay zero (a span
            // codec is a superblock format, whose K is whole superblocks and tiles).
            ok[i] = task < kTasks && (kMoeFourDown<C> || (local < a.rows && kb * 32 < a.w.k));
            if (ok[i]) {
                const bool up = Gated && ((n >> 3) & 1);
                const int wrow =
                    static_cast<int>(row_base + static_cast<std::int64_t>(local) * a.row_step +
                                     (up ? a.up_offset : 0));
                raw[i] = C::load(a.w, wrow, kb);
            }
        }
    }

    // The relocated kernel's: the expert's planes (moe_expert_planes), its rows from 0.
    __device__ __forceinline__ void load(const GemmArgs& a, const generic::GemmArgs& planes,
                                         int block_row, int tid, int k_tile) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int task  = tid + i * Threads;
            const int n     = task / kLoads;
            const int local = generic::w4a4_local_row<Gated, S::kBlockN>(block_row, n);
            const int kb    = k_tile * 4 + first_block(task % kLoads);
            // A K of whole 32-value blocks only: the last tile's blocks past K stay zero (a span
            // codec is a superblock format, whose K is whole superblocks and tiles).
            ok[i] = task < kTasks && local < a.rows && kb * 32 < a.w.k;
            if (ok[i]) {
                const bool up  = Gated && ((n >> 3) & 1);
                const int wrow = static_cast<int>(static_cast<std::int64_t>(local) * a.row_step +
                                                  (up ? a.up_offset : 0));
                raw[i]         = C::load(planes, wrow, kb);
            }
        }
    }

    template <class B>
    __device__ __forceinline__ void store(const GemmArgs& a, const B& buf, int tid,
                                          const std::uint32_t* lut = nullptr) const {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int task = tid + i * Threads;
            if (task >= kTasks) continue;
            const int n = task / kLoads, j0 = first_block(task % kLoads);
            auto* row = buf.b_codes + n * 128;
            // What the codec makes of the loaded words, once: load() only loads, or every thread
            // would wait for its weights there (moe_r8_ready).
            const auto held = moe_r8_ready<C>(a.w, raw[i]);
#pragma unroll
            for (int sp = 0; sp < kSpan; ++sp) {
                const int j = j0 + sp * kStride;
                uint4 lo = make_uint4(0, 0, 0, 0), hi = lo;
                float scale = 0.0F, min = 0.0F, min_lo = 0.0F, min_hi = 0.0F;
                if (ok[i]) {
                    if constexpr (generic::w4a8_half_min<C>()) {
                        C::decode(held, sp, lo, hi, scale, min, min_lo, min_hi);
                    } else if constexpr (kSpan == 1) {
                        C::decode(held, lo, hi, scale, min);
                    } else if constexpr (generic::w4a8_lut_words<C>() > 0) {
                        C::decode(held, sp, lut, lo, hi, scale, min);
                    } else {
                        C::decode(held, sp, lo, hi, scale, min);
                    }
                }
                *reinterpret_cast<uint4*>(row + 16 * generic::w4a8_chunk(n, 2 * j))     = lo;
                *reinterpret_cast<uint4*>(row + 16 * generic::w4a8_chunk(n, 2 * j + 1)) = hi;
                if constexpr (requires { C::scale_row(n, j); }) {
                    static_assert(generic::w4a8_halves<C>() != C::kMin);
                    const int where = C::scale_row(n, j) * 2 + (n & 1);
                    reinterpret_cast<float2*>(buf.b_scale)[where] = make_float2(scale, min);
                } else {
                    buf.b_scale[n * 4 + j] = scale;
                    if constexpr (kAux) buf.b_min[n * 4 + j] = min;
                }
                if constexpr (generic::w4a8_half_min<C>()) {
                    *reinterpret_cast<float2*>(buf.b_hmin + n * 8 + 2 * j) =
                        make_float2(min_lo, min_hi);
                }
            }
        }
    }
};

// The activation tile of one K tile: row r of the tile is column col0 + r of the job (a slot),
// whose source row is its token (First: gathered through packed_token) or the slot itself.
template <class C, class S, int Threads, bool First, class B>
__device__ __forceinline__ void
moe_w4a8_load_activation(const GemmArgs& a, const MoeW4a8Activation& act, int col0, int count,
                         int tid, int k_tile, const B& buf) {
    static_assert((S::kBlockM * 8) % Threads == 0);
    const int k       = act.ld;
    const auto source = [&](int r) {
        if (r >= count) return 0;
        return First ? a.packed_token[col0 + r] : col0 + r;
    };
#pragma unroll
    for (int i = 0; i < S::kBlockM * 8 / Threads; ++i) {
        const int task = tid + i * Threads;
        const int r = task >> 3, c = task & 7;
        const bool ok = r < count;
        const auto* src =
            act.codes + static_cast<std::int64_t>(source(r)) * k + k_tile * 128 + c * 16;
        cp_async_zfill<16, Cache::cg>(buf.a_codes + r * 128 + 16 * generic::w4a8_chunk(r, c), src,
                                      ok ? 16 : 0);
    }
    constexpr int kPlanes = C::kMin ? 2 : 1;
    const int kb_row      = k / 32;
    for (int task = tid; task < S::kBlockM * kPlanes; task += Threads) {
        const int r = task / kPlanes, which = task % kPlanes;
        const bool ok    = r < count;
        const float* src = (which ? act.sums : act.scales) +
                           static_cast<std::int64_t>(source(r)) * kb_row + k_tile * 4;
        cp_async_zfill<16, Cache::cg>((which ? buf.a_sum : buf.a_scale) + r * 4, src, ok ? 16 : 0);
    }
}

// Whether a first stage holds the rows of its slots in registers (MoeW4a8Rows): 250 to 500
// instructions less a kernel, 1 to 14 % of a layer's time. Below sm_120 the 64-slot tile of a
// five- or six-bit K-quant has no registers left for them (Q6_K, 64 slots: +12 to +15 %).
template <class C, class S>
__host__ __device__ constexpr bool moe_w4a8_holds_rows() {
#if NINFERNO_HAS_NVFP4_MMA
    return true;
#else
    return S::kBlockM < 64 ||
           !(std::is_same_v<C, generic::W4a8Q45K<5>> || std::is_same_v<C, generic::W4a8Q6K>);
#endif
}

// A first stage's activation tile with the source rows of the thread's part of it read once, before
// the K loop: a slot's token is anywhere in x. The bytes moe_w4a8_load_activation brings.
template <class C, class S, int Threads>
struct MoeW4a8Rows {
    static constexpr int kPer    = S::kBlockM * 8 / Threads;
    static constexpr int kPlanes = C::kMin ? 2 : 1;
    static_assert(S::kBlockM * 8 % Threads == 0 && S::kBlockM * kPlanes <= Threads);
    int codes[kPer]; // -1: no slot
    int scales;      // of the scales or the sums

    __device__ __forceinline__ MoeW4a8Rows(const GemmArgs& a, int col0, int count, int tid) {
        const auto source = [&](int r) { return r < count ? a.packed_token[col0 + r] : -1; };
#pragma unroll
        for (int i = 0; i < kPer; ++i) { codes[i] = source((tid + i * Threads) >> 3); }
        scales = tid < S::kBlockM * kPlanes ? source(tid / kPlanes) : -1;
    }

    template <class B>
    __device__ __forceinline__ void load(const MoeW4a8Activation& act, int tid, int k_tile,
                                         const B& buf) const {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int task = tid + i * Threads;
            const int r = task >> 3, c = task & 7;
            const auto* src = act.codes + static_cast<std::int64_t>(max(codes[i], 0)) * act.ld +
                              k_tile * 128 + c * 16;
            cp_async_zfill<16, Cache::cg>(buf.a_codes + r * 128 + 16 * generic::w4a8_chunk(r, c),
                                          src, codes[i] >= 0 ? 16 : 0);
        }
        if (tid < S::kBlockM * kPlanes) {
            const int r = tid / kPlanes, which = tid % kPlanes;
            const float* src = (which ? act.sums : act.scales) +
                               static_cast<std::int64_t>(max(scales, 0)) * (act.ld / 32) +
                               k_tile * 4;
            cp_async_zfill<16, Cache::cg>((which ? buf.a_sum : buf.a_scale) + r * 4, src,
                                          scales >= 0 ? 16 : 0);
        }
    }
};

// Whether the tile holds its activation in registers (MoeW4a8HeldActivation): where there is no
// cp.async (Turing), and a copy is a load and a store that waits for its words, so that the next
// load of the thread waits too. Q6_K's tile of 64 slots has no registers left for it and copies
// behind its weights' loads (3 to 10 % slower held).
template <class C, class S>
__host__ __device__ constexpr bool moe_w4a8_holds_activation() {
#if NINFERNO_HAS_CP_ASYNC
    return false;
#else
    return S::kBlockM < 64 || !std::is_same_v<C, generic::W4a8Q6K>;
#endif
}

// The activation tile of a thread that loads its whole part of a K tile into registers at once,
// beside its weights, and stores it where they are decoded, behind products of the tile before.
// RTX 2080 Ti, a prompt's experts against copies: 16 slots -4 to -27 %, 32 -2 to -27 %, 64 -8 to
// -39 %.
template <class C, class S, int Threads, bool First>
struct MoeW4a8HeldActivation {
    static constexpr int kPer    = S::kBlockM * 8 / Threads;
    static constexpr int kPlanes = C::kMin ? 2 : 1;
    static_assert(S::kBlockM * 8 % Threads == 0 && S::kBlockM * kPlanes <= Threads);
    int rows[kPer], plane_row; // of the source; -1: no slot
    uint4 codes[kPer], plane;  // the plane: four scales or four sums

    __device__ __forceinline__ MoeW4a8HeldActivation(const GemmArgs& a, int col0, int count,
                                                     int tid) {
        const auto source = [&](int r) {
            return r >= count ? -1 : First ? a.packed_token[col0 + r] : col0 + r;
        };
#pragma unroll
        for (int i = 0; i < kPer; ++i) { rows[i] = source((tid + i * Threads) >> 3); }
        plane_row = tid < S::kBlockM * kPlanes ? source(tid / kPlanes) : -1;
    }

    __device__ __forceinline__ void load(const MoeW4a8Activation& act, int tid, int k_tile) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            codes[i] = *reinterpret_cast<const uint4*>(
                act.codes + static_cast<std::int64_t>(max(rows[i], 0)) * act.ld + k_tile * 128 +
                ((tid + i * Threads) & 7) * 16);
        }
        plane = *reinterpret_cast<const uint4*>(
            (tid % kPlanes ? act.sums : act.scales) +
            static_cast<std::int64_t>(max(plane_row, 0)) * (act.ld / 32) + k_tile * 4);
    }

    template <class B>
    __device__ __forceinline__ void store(int tid, const B& buf) const {
        const uint4 none = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int task = tid + i * Threads;
            const int r = task >> 3, c = task & 7;
            *reinterpret_cast<uint4*>(buf.a_codes + r * 128 + 16 * generic::w4a8_chunk(r, c)) =
                rows[i] >= 0 ? codes[i] : none;
        }
        if (tid < S::kBlockM * kPlanes) {
            const int r = tid / kPlanes;
            *reinterpret_cast<uint4*>((tid % kPlanes ? buf.a_sum : buf.a_scale) + r * 4) =
                plane_row >= 0 ? plane : none;
        }
    }
};

template <class C>
inline constexpr bool kMoePairDown = requires { C::kPairDown; };

template <class C>
inline constexpr bool kMoeLiveSlots = requires { C::kLiveSlots; };

// Grid: x = row blocks (kBlockN tile rows: kBlockN / 2 local rows of a gated stage), y = the job.
//
// Ahead: the weights stream two K tiles ahead in registers (two register sets, the loop unrolled
// by parity so each set is indexed statically): tile k + 2 loads while tile k multiplies and is
// decoded into shared memory at tile k + 1's decode step. A job of few slots (a 1024-token prefill
// call: about 32 per expert) multiplies too little per tile to cover one tile's load, and the
// shared-memory buffers (2 CTAs per SM on sm_120) cannot grow; registers can.
template <class C, class S, Stage St, int Flavor = generic::w4a8_classic_flavor<S>(),
          bool Ahead = false>
__global__ __launch_bounds__(S::kThreads) void moe_w4a8_kernel(GemmArgs a, MoeW4a8Activation act) {
    using Buf                 = generic::W4a8BufferOf<C, S>;
    constexpr bool kRelocated = false;
#include "ops/moe/moe_w4a8_body.inc"
}

template <class C, class S, Stage St, int Flavor = generic::w4a8_classic_flavor<S>(),
          bool Ahead = false>
__global__ __launch_bounds__(S::kThreads) void relocated_moe_w4a8(GemmArgs a,
                                                                  MoeW4a8Activation act) {
    using Buf                 = generic::W4a8BufferOf<C, S>;
    constexpr bool kRelocated = true;
#include "ops/moe/moe_w4a8_body.inc"
}

template <class C>
struct MoeW4a8PairStore : C {
    static constexpr bool kPairDown = true;
};

template <class C, Stage St, int Columns>
void moe_w4a8_launch_tile(const GemmArgs& args, const MoeW4a8Activation& act, dim3 grid,
                          cudaStream_t stream) {
    using S             = MoeW4a8Tile<Columns>;
    constexpr int kSmem = generic::W4a8BufferOf<C, S>::kSmem;
    if constexpr (kSmem > kMaxSharedBytesPerBlock) {
        throw std::invalid_argument("moe W4A8: the tile exceeds this build's shared memory");
    } else {
        // The superblock codecs (K quants: several blocks a load) gain, the 32-value block ones
        // (Q4_0, ggml32, MXFP4) do not (RTX 5090: Q4_K 1024-token call 682 -> 666 us,
        // Qwen3.6 35B prefill +1.0..1.6 %; Q4_0 788 -> 807 us, MXFP4 1176 -> 1196, Nemotron -0.5
        // %).
        constexpr bool kSuperblock = generic::w4a8_span<C>() > 1;
        // The narrower tiles take the schedule choices of the 64 x 64 one.
        constexpr int kFlavor = generic::w4a8_classic_flavor<MoeW4a8Tile<kJobColumns>>();
        // With late decode and paired Down stores, two sets of superblocks
        // live through the last products and spill. A single set suffices.
        constexpr bool kAhead =
            kSuperblock && (!kMoePairDown<C> || (kFlavor & generic::kW4a8DecodeMid) != 0);
        auto kernel = moe_w4a8_kernel<C, S, St, kFlavor, kAhead>;
        // The four complete visits can overlap the first activation with weight loads and
        // discard all tail tests. Restrict this larger loop body to the measured code path.
        if constexpr (NINFERNO_BUILD_ARCH == 120 && St == Stage::Down &&
                      ((Columns != kJobColumns && std::is_same_v<C, generic::W4a8Iq4Xs>) ||
                       std::is_same_v<C, MoeW4a8PairStore<generic::W4a8Iq4Xs>>)) {
            if (!args.expert_codes && args.row_step == 1 && args.w.k == 512 && act.ld == 512 &&
                args.rows % S::kBlockN == 0 && grid.x == unsigned(args.rows / S::kBlockN)) {
                kernel = moe_w4a8_kernel<MoeW4a8FourDown<C>, S, St, kFlavor, kAhead>;
            }
        }
        if (args.expert_codes != nullptr) {
            if constexpr (Columns == kJobColumns && !kMoePairDown<C>) {
                kernel = relocated_moe_w4a8<C, S, St, kFlavor, kSuperblock>;
            } else {
                throw std::invalid_argument("moe W4A8: relocated experts have the 64-slot tile");
            }
        }
        // How many CTAs an SM holds (moe_w4a8_ctas) goes by what each asks for and by how the SM
        // splits its memory. sm_75 has 64 KiB of shared memory an SM whatever the split.
        int smem       = kSmem;
        const int ctas = args.w4a8_ctas >= 0
                             ? args.w4a8_ctas
                             : moe_w4a8_ctas(Columns, args.w4a8_sum_clocks, args.w4a8_banks);
        if (ctas > 0) {
            smem = moe_w4a8_asked_bytes(kSmem, ctas);
            if constexpr (kSharedBytesPerSm > kMoeHalfSharedBytes) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 50));
            }
        }
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        kernel<<<grid, S::kThreads, smem, stream>>>(args, act);
        CUDA_CHECK(cudaGetLastError());
    }
}

inline bool moe_w4a8_can_pair_down(Stage stage, const GemmArgs& a) {
    return stage == Stage::Down && a.w4a8_columns == kJobColumns && a.expert_codes == nullptr &&
           a.row_step == 1 && a.rows % moe_w4a8_tile_rows(kJobColumns) == 0 && a.ldo % 2 == 0 &&
           reinterpret_cast<std::uintptr_t>(a.out_bf16) % alignof(__nv_bfloat162) == 0;
}

// A paired Down load of fragment Q4_K owns two consecutive K32 blocks. Gather their
// six-bit scale and minimum fields once, after issuing the independent weight loads.
struct MoeQ4KFragDown : W4a8Q4KFrag {
    static constexpr bool kLiveSlots = true;

    // A lane consumes the factors of two adjacent output rows. Present the
    // pair as one float4, as in Iq2PairedScales, with a minimum per row.
    __device__ __forceinline__ static int scale_row(int n, int j) {
        return (n >> 3) * 16 + (j << 2) + (((n >> 1) & 3) ^ (j & 2));
    }

    struct Held {
        uint4 qa, qb;
        unsigned d, meta;
    };

    __device__ static __forceinline__ Held ready(const generic::GemmArgs&, const Raw& r) {
        const auto h = r.head;
        unsigned s = h.y, m = h.z;
        if (r.j >= 4) {
            s = ((s >> 2) & 0x30303030U) | (h.w & 0x0f0f0f0fU);
            m = ((m >> 2) & 0x30303030U) | ((h.w >> 4) & 0x0f0f0f0fU);
        }
        const unsigned shift = (r.j & 2U) * 8;
        const unsigned meta  = ((s >> shift) & 0x3f3fU) | (((m >> shift) & 0x3f3fU) << 16);
        return {r.qa, r.qb, h.x, meta};
    }

    __device__ static __forceinline__ void decode(const Held& r, int sp, uint4& lo, uint4& hi,
                                                  float& scale, float& min) {
        lo    = nib(r.qa, sp * 4);
        hi    = nib(r.qb, sp * 4);
        scale = generic::half_bits(r.d) * static_cast<float>((r.meta >> (sp * 8)) & 63U);
        min =
            -(generic::half_bits(r.d >> 16) * static_cast<float>((r.meta >> (sp * 8 + 16)) & 63U));
    }
};

template <class C, Stage St>
void moe_w4a8_launch_stage(const GemmArgs& args, const MoeW4a8Activation& act, dim3 grid,
                           cudaStream_t stream) {
    if constexpr (!generic::w4a8_block_scaled<C>()) {
        if (args.w4a8_columns == 16) {
            return moe_w4a8_launch_tile<C, St, 16>(args, act, grid, stream);
        }
        if (args.w4a8_columns == 32) {
            return moe_w4a8_launch_tile<C, St, 32>(args, act, grid, stream);
        }
    }
    if (args.w4a8_columns != kJobColumns) {
        throw std::invalid_argument("moe W4A8: no tile of so many slots");
    }
    // A Down tile holds two consecutive rows per lane. Keep the existing decoder
    // for the formats measured with paired output stores.
    if constexpr (NINFERNO_BUILD_ARCH >= 80 && St == Stage::Down &&
                  (std::is_same_v<C, generic::W4a8Ggml32<generic::Ggml32::IQ4_NL>> ||
                   std::is_same_v<C, W4a8Iq3SHeld> || std::is_same_v<C, W4a8Q4KFrag> ||
                   std::is_same_v<C, generic::W4a8Q45K<4>> ||
                   std::is_same_v<C, generic::W4a8Iq4Xs>)) {
        if (moe_w4a8_can_pair_down(St, args)) {
            using Down = std::conditional_t<std::is_same_v<C, W4a8Q4KFrag>, MoeQ4KFragDown, C>;
            return moe_w4a8_launch_tile<MoeW4a8PairStore<Down>, St, kJobColumns>(args, act, grid,
                                                                                 stream);
        }
    }
    moe_w4a8_launch_tile<C, St, kJobColumns>(args, act, grid, stream);
}

template <class C>
void moe_w4a8_launch_codec(Stage stage, const GemmArgs& args, const MoeW4a8Activation& act,
                           dim3 grid, cudaStream_t stream) {
    switch (stage) {
    case Stage::GateUp:
        moe_w4a8_launch_stage<C, Stage::GateUp>(args, act, grid, stream);
        return;
    case Stage::Up:
        moe_w4a8_launch_stage<C, Stage::Up>(args, act, grid, stream);
        return;
    case Stage::Half:
        moe_w4a8_launch_stage<C, Stage::Half>(args, act, grid, stream);
        return;
    case Stage::Down:
        moe_w4a8_launch_stage<C, Stage::Down>(args, act, grid, stream);
        return;
    case Stage::Router:
        break;
    }
    throw std::invalid_argument("moe W4A8: the router stays on the register MMA");
}

} // namespace ninferno::ops::detail::moe
