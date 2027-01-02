#pragma once

// The wide tile (Family::WideMma): block-quantized weights times 16-bit activations in FP16, for
// the calls of a prefill.
//
// The arithmetic. A GeForce adds the products of an MMA to an FP16 at full rate and to an FP32 at
// half of it, and FP16 is enough where few additions follow one another:
//   - an activation is an FP16, its token's values below a power of two (wide_activation_bound);
//   - a weight is an FP16, in a power of two of its row that its superblocks' scales give;
//   - an output adds sixteen MMAs of sixteen products (an MMA of sm_86 and 89 adds twice, eight
//     products each), then a sum of those a superblock, then the sums of the parts of K. Beside
//     what its rounding to BF16 takes it is off by 0.6 of that at a K of 2816 and as much at 15360.
// The bound of the activations keeps any sum inside FP16.
//
// The memory. A warp multiplies 32 rows of the grid by a unit's tokens from its registers alone:
// codes and activations come straight from global memory, a step ahead, and the eight warps of a
// CTA, which read the same activations, meet in L1. No stage of shared memory, no barrier: shared
// memory took from L1 what the activations need.
//
// A CTA's work is a unit, or the first parts of one, or parts that units leave (WideGrid). Those it
// hands over, each by itself, in the workspace; the CTA that has a unit's first parts adds them up
// in their order, or, where none has, a second kernel does.

#include "core/pdl.cuh"
#include "ops/generic/generic_wide_codecs.cuh"
#include "ops/generic/generic_wide_shape.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::wide {

// The activation as the tile reads it (wide_prepare_kernel), and the sums CTAs leave one another.
//   values  FP16 [unit's tokens][K / 16][16 tokens][lane][8 tokens][4]: a K step of sixteen tokens
//           is 512 bytes, the B operands of two MMAs of a warp; a unit's four or six lie together.
//   scales  FP32 [token]: what turns the token's sums back.
//   sums    [handed part][wide_sum_chunks][thread] (WideGrid::handed_at).
//   flags   [handed part][warp]: 1 when the warp's sums have come.
struct Activation {
    std::uint8_t* values = nullptr;
    float* scales        = nullptr;
    uint4* sums          = nullptr;
    unsigned* flags      = nullptr;
};

inline constexpr int kPrepareThreads = 256;

// The shared memory of a preparing CTA, in bytes: what its warps found; and its two tokens as they
// were read, where that fits, so that they are read once (sm_86 and up lend a CTA 99 KiB).
// Reserve the same two rows of warp peaks so the shared-memory threshold stays unchanged.
inline constexpr int kPrepareFound = 2 * (kPrepareThreads / 32) * 4;
inline constexpr int kPrepareMost  = 99 * 1024;

[[nodiscard]] __host__ __device__ constexpr int prepare_shared(int k) {
    const int kept = kPrepareFound + 2 * k * 2;
    return kept <= kPrepareMost ? kept : kPrepareFound;
}

// Where a kernel may begin while the one before it still runs (pdl::supported), the tile of a
// short pass begins under its preparation (wide_begins_under), and the second kernel under the
// tile as everywhere. A kernel that begins on an SM before the one ahead has left it keeps that
// one's split of the SM's memory between shared memory and the L1. Left to the driver, the
// preparation's split is all shared, and the tile under it has no L1 for the activation that its
// eight warps read together: an RTX 5090 took 163 us for 93 (3840x3840, 1024 tokens). So the three
// kernels of such a pass ask for one split, kCarveout per cent of it shared (a hint: the
// preparation of a long K gets what it needs), and the tile's CTAs that begin at once ask for
// their first kAskedUnder superblocks of weights while they wait (wide_early_ctas). A cold call
// of Q4_K behind the preparation and under it, us (the RTX 5090 has more CTAs than SMs in the
// last and stays behind):
//
//                         RTX 5090        RTX 5070 Ti
//   2048x3840,  84 tokens  17.1  16.2      26.7  22.7
//   4096x3840,  84 tokens  27.1  25.7      35.5  33.8
//   4096x3840, 128 tokens  26.6  24.7      39.7  39.0
//   3840x15360, 84 tokens  60.6  58.3     100.8 100.0
//   4096x12288, 84 tokens  50.5  48.5      81.9  79.7
//   15360x3840, 84 tokens  51.6            83.3  78.8
//
// A fifth of the memory shared loses it again on the calls of many rows (15360x3840 on the RTX
// 5090: 53.0), a half everywhere. Every other pass launches as it does where no kernel begins
// under another, with the driver's split: the hint alone, behind a preparation without it, cost
// 2048x3840 at 84 tokens 5 % on the RTX 5070 Ti.
inline constexpr int kCarveout   = 12;
inline constexpr int kAskedUnder = 2;

// A flag of the sums a warp leaves another CTA. Relaxed, not weak: ptxas takes weak memory for
// unchanged within a kernel and drops a loop that waits for it.
__device__ __forceinline__ void raise(unsigned* flag) {
    __threadfence();
    asm volatile("st.relaxed.gpu.global.u32 [%0], 1;\n" ::"l"(flag) : "memory");
}

__device__ __forceinline__ void await(const unsigned* flag) {
    unsigned v = 0U;
    do {
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
    } while (v == 0U);
    __threadfence();
}

// The largest power of two not above a positive v; and one over a power of two.
__device__ __forceinline__ float power_below(float v) {
    return __uint_as_float(__float_as_uint(v) & 0x7f800000U);
}

__device__ __forceinline__ float inverse_power(float power) {
    return __uint_as_float(0x7f000000U - __float_as_uint(power));
}

// The smallest scale: of a token or a superblock of zeros.
inline constexpr float kLeast = 0x1p-100F;

__device__ __forceinline__ float first_value(unsigned pair) { return __uint_as_float(pair << 16); }

__device__ __forceinline__ float second_value(unsigned pair) {
    return __uint_as_float(pair & 0xffff0000U);
}

// The activation of a call for units of `columns` tokens, all of theirs (wide_unit_tokens), in
// `ctas` CTAs, and its `flags` flags at zero.
// Short: of ShortRows, whose last superblock the row does not fill.
template <WideOrder Order, bool Short = false>
__global__ void __launch_bounds__(kPrepareThreads)
    wide_prepare_kernel(const __nv_bfloat16* x, int ldx, int k, int tokens, int columns,
                        Activation out, int flags, int ctas) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies(); // the kernel before may still wait for flags at the same place
    const int thread = threadIdx.x;
    for (int i = blockIdx.x * kPrepareThreads + thread; i < flags; i += ctas * kPrepareThreads) {
        out.flags[i] = 0U;
    }
    const int first = wide_prepared_token(static_cast<int>(blockIdx.x));
    // Its tokens' factors; past the call's last token, zeros.
    const int padded     = Short ? wide_superblocks(k) * kWideStageK : k;
    const float half     = 0.5F * wide_activation_bound(padded);
    auto* const of_warps = reinterpret_cast<float*>(wide_smem);
    auto* const kept     = wide_smem + kPrepareFound;
    const bool keeps     = prepare_shared(k) > kPrepareFound;
    // Four warps per token, so the two peaks and both retained rows need one barrier.
    constexpr int per   = kPrepareThreads / 2;
    constexpr int warps = per / 32;
    const int mine      = first + 8 * (thread / per);
    float most          = 0.0F;
    if (mine < tokens) {
        const auto* const from =
            reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(mine) * ldx);
        for (int i = thread % per; i < k / 8; i += per) {
            const uint4 v = from[i];
            if (keeps) reinterpret_cast<uint4*>(kept)[(thread / per) * (k / 8) + i] = v;
            const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                most = fmaxf(most, fmaxf(fabsf(first_value(w[j])), fabsf(second_value(w[j]))));
            }
        }
    }
    // fmaxf starts from positive zero and ignores NaNs. The unsigned bits order these peaks.
#if __CUDA_ARCH__ >= 800
    most = __uint_as_float(__reduce_max_sync(0xffffffffU, __float_as_uint(most)));
#else
#    pragma unroll
    for (int apart = 16; apart > 0; apart >>= 1) {
        most = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, apart));
    }
#endif
    if ((thread & 31) == 0) of_warps[thread >> 5] = most;
    __syncthreads();
    float by[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        float peak = kLeast;
#pragma unroll
        for (int i = 0; i < warps; ++i) peak = fmaxf(peak, of_warps[e * warps + i]);
        const float power = power_below(peak);
        by[e]             = half * inverse_power(power);
        if (thread == 0 && first + 8 * e < tokens) {
            out.scales[first + 8 * e] = power * inverse_power(half);
        }
    }

    const int column = first % columns, step = wide_step_bytes(columns);
    auto* const to = reinterpret_cast<uint4*>(out.values +
                                              static_cast<std::size_t>(first / columns) * step *
                                                  static_cast<unsigned>(padded / 16) +
                                              column / 16 * 512 + column % 16 * 64);
    // One K step of these two tokens takes four consecutive uint4s. Let four lanes
    // write them together, filling both sectors. The next step is at least 1 KiB away.
    for (int p = thread; p < padded / 4; p += kPrepareThreads) {
        const int i = p / 4, c = p % 4;
        const int value = (i >> 4) * kWideStageK + wide_value(Order, c, i & 15);
        uint2 four[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int token = first + 8 * e;
            four[e]         = make_uint2(0U, 0U);
            if (token < tokens && (!Short || value < k)) {
                const __nv_bfloat16* const row = x + static_cast<std::int64_t>(token) * ldx;
                uint2 v;
                if constexpr (Order == WideOrder::Pairs) {
                    unsigned two[2]; // values 0 and 2 of the four, then 1 and 3
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int at = value + wide_value_apart(Order, j);
                        two[j] = keeps ? *reinterpret_cast<const unsigned*>(kept + 2 * (e * k + at))
                                       : *reinterpret_cast<const unsigned*>(row + at);
                    }
                    v = make_uint2(__byte_perm(two[0], two[1], 0x5410U),
                                   __byte_perm(two[0], two[1], 0x7632U));
                } else {
                    v = keeps ? *reinterpret_cast<const uint2*>(kept + 2 * (e * k + value))
                              : *reinterpret_cast<const uint2*>(row + value);
                }
                four[e] =
                    make_uint2(two_halves(first_value(v.x) * by[e], second_value(v.x) * by[e]),
                               two_halves(first_value(v.y) * by[e], second_value(v.y) * by[e]));
            }
        }
        to[static_cast<std::size_t>(i) * (step / 16) + c] =
            make_uint4(four[0].x, four[0].y, four[1].x, four[1].y);
    }
}

// Sixteen rows by eight tokens by sixteen values of K, added to an FP16 each.
__device__ __forceinline__ void multiply(unsigned (&sum)[2], const unsigned (&w)[4], uint2 x) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
        "{%0,%1};\n"
        : "+r"(sum[0]), "+r"(sum[1])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(x.x), "r"(x.y));
}

__device__ __forceinline__ unsigned added(unsigned a, unsigned b) {
    return bits_of(__hadd2(half2_of(a), half2_of(b)));
}

__device__ __forceinline__ __half2 twice(float v) {
    const __half h = __float2half(v);
    return __halves2half2(h, h);
}

// The power of two a superblock wants its row's sums in: above codec's `largest`.
template <class C>
__device__ __forceinline__ float unit_of(const typename C::Head& head) {
    return 2.0F * power_below(fmaxf(C::largest(head), kLeast));
}

// The sums of a warp's lane: rows q and q + 8 of each sixteen (i), tokens 2c and 2c + 1 of each
// eight (n), and the rows' units.
inline constexpr int kSixteens = kWideWarpRows / 16;
static_assert(kSixteens == 2);

template <int Eights>
struct Sums {
    unsigned at[kSixteens][Eights][2];
    float unit[kSixteens][2];
};

// Adds a part's sums to those of the parts before it, in the larger of their units.
template <int Eights>
__device__ __forceinline__ void add_part(Sums<Eights>& total, const Sums<Eights>& part) {
    __half2 mine[kSixteens][2], theirs[kSixteens][2];
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float larger = fmaxf(total.unit[f][i], part.unit[f][i]);
            const float by     = inverse_power(larger);
            mine[f][i]         = twice(total.unit[f][i] * by);
            theirs[f][i]       = twice(part.unit[f][i] * by);
            total.unit[f][i]   = larger;
        }
    }
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
        for (int n = 0; n < Eights; ++n) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                total.at[f][n][i] =
                    bits_of(__hfma2(half2_of(part.at[f][n][i]), theirs[f][i],
                                    __hmul2(half2_of(total.at[f][n][i]), mine[f][i])));
            }
        }
    }
}

// A lane's sums of a handed part, on their way through memory: its chunks lie a CTA's threads
// apart.
template <int Eights>
__device__ __forceinline__ void store_part(const Sums<Eights>& part, uint4* to) {
    static_assert(wide_sum_chunks(8 * Eights) == Eights + 1);
#pragma unroll
    for (int n = 0; n < Eights; ++n) {
        to[n * kWideThreads] =
            make_uint4(part.at[0][n][0], part.at[0][n][1], part.at[1][n][0], part.at[1][n][1]);
    }
    to[Eights * kWideThreads] =
        make_uint4(__float_as_uint(part.unit[0][0]), __float_as_uint(part.unit[0][1]),
                   __float_as_uint(part.unit[1][0]), __float_as_uint(part.unit[1][1]));
}

// first counts groups of eight tokens. Row units follow the full set of groups.
template <int Eights, int PlaneEights = Eights>
__device__ __forceinline__ void load_part(Sums<Eights>& part, const uint4* from, int first = 0) {
#pragma unroll
    for (int n = 0; n < Eights; ++n) {
        const uint4 v    = from[(first + n) * kWideThreads];
        part.at[0][n][0] = v.x, part.at[0][n][1] = v.y;
        part.at[1][n][0] = v.z, part.at[1][n][1] = v.w;
    }
    const uint4 v   = from[PlaneEights * kWideThreads];
    part.unit[0][0] = __uint_as_float(v.x), part.unit[0][1] = __uint_as_float(v.y);
    part.unit[1][0] = __uint_as_float(v.z), part.unit[1][1] = __uint_as_float(v.w);
}

// Whether this tree's boards ask ahead for a codec (wide_asks_ahead): RTX 40.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH == 89
template <class C>
inline constexpr bool kAsksAhead = C::kAhead;
#else
template <class C>
inline constexpr bool kAsksAhead = false;
#endif

// A codec's numbers of a superblock (ShortRows counts quarters): how far one is from the next of
// its row, how many a row has, and what is added to go from superblock s of a row to s + 1.
template <class C>
inline constexpr unsigned kBlockStep = C::kShort ? 4U : 1U;

template <class C, class Args>
__device__ __forceinline__ unsigned row_blocks(const Args& a, const WideGrid& grid) {
    if constexpr (C::kRowNumbers) return C::kNumbers;
    // A row's bytes may go on past its K (Q8 to whole 128 values): what its blocks say.
    return static_cast<unsigned>(C::kShort ? a.groups_per_row * 32 / kWideQuarterK
                                           : grid.superblocks);
}

template <class C>
__device__ __forceinline__ unsigned onward(const WideGrid& grid, int s) {
    if constexpr (C::kShort) {
        return kBlockStep<C> + (s + 2 == grid.superblocks ? C::kTail : 0U);
    } else {
        return 1U;
    }
}

// The lines of a weight row's superblock, by an instruction that waits for nothing.
template <class C, class Args>
__device__ __forceinline__ void prefetch_superblock(const Args& a, unsigned block) {
    if constexpr (C::kRowNumbers) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(C::codes_at(a, block)));
        return;
    }
    const auto lines = [&](const std::uint8_t* plane, unsigned bytes) {
#pragma unroll
        for (unsigned at = 0; at < bytes; at += 128) {
            asm volatile("prefetch.global.L2 [%0];"
                         :
                         : "l"(plane + (block * (bytes / kBlockStep<C>)+at)));
        }
    };
    lines(a.codes, C::kPlanes.codes);
    lines(a.high, C::kPlanes.high);
    lines(a.scales, C::kPlanes.scales);
}

// The tile, on units of Columns tokens. Args is the call (generic_wide_call.cuh): a.row(r), the
// weight row behind row r of the grid, and a.store, its outputs.
template <class C, int Columns, class Args>
__global__ void __launch_bounds__(kWideThreads, 1)
    wide_kernel(const Args a, const Activation x, const WideGrid grid) {
    constexpr int kEights = Columns / 8, kStepBytes = wide_step_bytes(Columns);
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int q = lane >> 2, c = lane & 3;
    if constexpr (C::kTable > 0) {
        C::tables(thread);
        __syncthreads();
    }
    // Where handed part `at` has the lane's sums, and its warp's flag.
    const auto sums_of = [&](int at) {
        return x.sums + static_cast<std::size_t>(at) * wide_sum_chunks(Columns) * kWideThreads +
               thread;
    };
    const auto flag_of = [&](int at) { return x.flags + at * kWideWarps + warp; };

    WidePiece piece     = grid.piece(blockIdx.x);
    const bool hands    = piece.next > 0; // its parts are other CTAs' to add up
#if NINFERNO_HAS_PDL
    // One of the first CTAs of a tile under its preparation is on its SM while the activation is
    // still being prepared (launch_pass). The weights wait for no one: it asks the L2 for the
    // first superblocks it will read, a row a thread, and only then waits for the preparation. A
    // CTA that begins when the preparation has left asks for nothing here: it reads at once, and
    // the asks before its reads cost a call 3 to 12 % (Q4_K to Q6_K, RTX 5090). With every CTA
    // asking, Q6_K 1024x4096 at 128 tokens took 15.4 us there for 15.1 behind the preparation,
    // and takes 14.6 so.
    if (static_cast<int>(blockIdx.x) < grid.early) {
        const unsigned first = static_cast<unsigned>(a.row(grid.row_of(piece.unit) + thread)) *
                                   row_blocks<C>(a, grid) +
                               static_cast<unsigned>(piece.first * grid.part) * kBlockStep<C>;
        // The superblock that a short row does not fill may reach past the plane.
        const int whole = C::kShort ? grid.superblocks - 1 : grid.superblocks;
        const int many =
            min(kAskedUnder, min(piece.last * grid.part, whole) - piece.first * grid.part);
        for (int s = 0; s < many; ++s) {
            prefetch_superblock<C>(a, first + static_cast<unsigned>(s) * kBlockStep<C>);
        }
    }
    pdl::wait_for_dependencies();
#endif
    Sums<kEights> total = {};             // of the unit's parts so far
    int row0 = 0, token0 = 0;
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) total.unit[f][0] = total.unit[f][1] = kLeast;
    for (;;) {
        row0            = grid.row_of(piece.unit) + warp * kWideWarpRows;
        token0          = grid.token_of(piece.unit);
        const int begin = piece.first * grid.part;
        const int end   = min(piece.last * grid.part, grid.superblocks);

        // The lanes load a run of four K steps, or a step, while the MMAs before it run; the loads
        // lie between products, where a lane waits for the tensor unit anyway. Where they lie
        // decides the speed: a warp has six barriers for all it loads, so a wait is for the latest
        // load on its barrier, and one asked for just before a wait costs a trip to the L2.
        // A 32-column IQ2 codec keeps four steps. The table lookups hide a step's loads
        // behind the preceding run's products. The first three steps are ready on entry,
        // and each run asks for its last step and the first three of the run after it.
        // 96 columns leave room for two steps. The other tiles keep two whole runs.
        constexpr int kHeld      = Columns == 96 ? 2 : Columns == 32 && C::kOneRun ? 4 : 8;
        constexpr bool kRunAhead = kHeld == 8;
        // The loop's body holds a superblock's four runs, so that a codec knows in each which half
        // of a word is its own. Where it held two, gone through twice, the compiler asked which
        // pass it was at every step (a branch a step in IQ3_S, 250 copies of registers in Q2_K on
        // sm_120). The codecs without kAllRuns keep that at 64 columns and fewer: there the four
        // runs let it sink the loads to their uses, and the calls took up to 10 % longer.
        constexpr int kPairsOfRuns = !kRunAhead || C::kAllRuns ? 2 : 1;

        // The weights: of rows q and q + 8 of either sixteen, the codes of two runs.
        unsigned block[kSixteens][2]; // in the weight
        typename C::Head head[kSixteens][2];
        typename C::Scales scales[kSixteens][2];
        typename C::Run runs[2][kSixteens][2];
#pragma unroll
        for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                block[f][i] = static_cast<unsigned>(a.row(row0 + 16 * f + 8 * i + q)) *
                                  row_blocks<C>(a, grid) +
                              begin * kBlockStep<C>;
                if constexpr (C::kShort) {
                    if (begin + 1 == grid.superblocks) block[f][i] |= C::kTail;
                }
                head[f][i]    = C::head(a, c, block[f][i]);
                runs[0][f][i] = C::run(a, c, block[f][i], 0, {});
            }
        }
        // The activation, of kHeld steps.
        const std::uint8_t* from =
            x.values +
            (static_cast<std::size_t>(token0 / Columns) * static_cast<unsigned>(grid.superblocks) +
             begin) *
                (16 * kStepBytes) +
            lane * 16;
        uint2 values[kHeld][kEights];
        // Of eights n and n + 1.
        const auto ask = [&](int step, int n) {
            const uint4 v = *reinterpret_cast<const uint4*>(from + step * kStepBytes + n / 2 * 512);
            values[step % kHeld][n]     = make_uint2(v.x, v.y);
            values[step % kHeld][n + 1] = make_uint2(v.z, v.w);
        };
#pragma unroll
        for (int step = 0; step < (kRunAhead ? 4 : kHeld - 1); ++step) {
#pragma unroll
            for (int n = 0; n < kEights; n += 2) ask(step, n);
        }
        Sums<kEights> sum = {}; // of a part
#pragma unroll
        for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                sum.unit[f][i] = unit_of<C>(head[f][i]);
                scales[f][i]   = C::scales(c, head[f][i], inverse_power(sum.unit[f][i]));
            }
        }

        int handed = piece.next - (piece.last - piece.first); // the part, where it is handed over
        int left   = min(grid.part, end - begin);             // of its superblocks
        for (int s = begin;; ++s) {
            // To the superblock after this one; what is read past a piece's last one nobody uses.
            const unsigned ahead = s + 1 < end ? onward<C>(grid, s) : 0U;
            // Here once, or the compiler does it in every run.
            __syncwarp();
            if (kAsksAhead<C> && grid.ahead && s + 1 < end) {
                prefetch_superblock<C>(a, static_cast<unsigned>(a.row(row0 + lane)) *
                                                  row_blocks<C>(a, grid) +
                                              (s + 1) * kBlockStep<C>);
            }
#pragma unroll(kPairsOfRuns)
            for (int u0 = 0; u0 < 4; u0 += 2) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int u = u0 | r;
                    // What the run after this one multiplies.
                    const auto ask_codes = [&](int f, int i) {
                        const unsigned of = block[f][i] + (r > 0 && u == 3 ? ahead : 0U);
                        runs[1 - r][f][i] =
                            C::run(a, c, of, r == 0 ? u0 | 1 : (u0 + 2) & 3, runs[r][f][i]);
                    };
                    const auto ask_heads = [&] {
                        if (r > 0 || u != 2) return;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            head[i / 2][i % 2] = C::head(a, c, block[i / 2][i % 2] + ahead);
                        }
                    };
                    if constexpr (!kRunAhead) {
#pragma unroll
                        for (int n = 0; n < kEights; n += 2) ask(4 * r + kHeld - 1, n);
#pragma unroll
                        for (int i = 0; i < 4; ++i) ask_codes(i / 2, i % 2);
                        ask_heads();
                    }
#pragma unroll
                    for (int step = 0; step < 4; ++step) {
#pragma unroll
                        for (int f = 0; f < kSixteens; ++f) {
                            unsigned w[4];
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                unsigned two[2];
                                C::weights(runs[r][f][i], scales[f][i], u, step, two);
                                w[i]     = two[0];
                                w[i + 2] = two[1];
                            }
                            // The compiler takes no load across it.
                            if constexpr (kRunAhead) __syncwarp();
#pragma unroll
                            for (int n = 0; n < kEights; ++n) {
                                multiply(sum.at[f][n], w, values[(4 * r + step) % kHeld][n]);
                                if constexpr (kRunAhead) {
                                    // The codes, then the activation: a load every other product,
                                    // or every one where there are few.
                                    constexpr int kEvery = Columns == 64 ? 2 : 1;
                                    const int at         = (step * kSixteens + f) * kEights + n;
                                    const int k = at / kEvery, of_values = k - 4;
                                    if (at == 2) ask_heads();
                                    if (at % kEvery + 1 != kEvery) continue;
                                    if (of_values < 0) {
                                        ask_codes(k / 2, k % 2);
                                    } else if (of_values < 2 * kEights) {
                                        ask(4 * (r + 1) + of_values / (kEights / 2),
                                            of_values % (kEights / 2) * 2);
                                    }
                                } else if (step < 3 && f + 1 == kSixteens && n % 2 == 1) {
                                    ask(4 * r + step + kHeld, n - 1);
                                }
                            }
                        }
                    }
                }
                from += 8 * kStepBytes;
            }
            const bool closes = --left == 0;
            if (closes) {
                if (hands) {
                    store_part(sum, sums_of(handed));
                    if (grid.own > 0) {
                        __threadfence();
                        __syncwarp();
                        if (lane == 0) raise(flag_of(handed));
                    }
                    ++handed;
                } else {
                    add_part(total, sum);
                }
                if (s + 1 == end) break;
                left = min(grid.part, end - s - 1);
#pragma unroll
                for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
                    for (int n = 0; n < kEights; ++n) sum.at[f][n][0] = sum.at[f][n][1] = 0U;
                }
            }
            // The next superblock: its scales in its rows' units, which grow where they must. A
            // part begins with its own.
            float scale[kSixteens][2]; // of the sums so far
            bool grows = false;
#pragma unroll
            for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    block[f][i] += onward<C>(grid, s);
                    const float wanted = unit_of<C>(head[f][i]), unit = sum.unit[f][i];
                    const bool more = wanted > kWideGrowth * unit;
                    sum.unit[f][i]  = closes || more ? wanted : unit;
                    const float by  = inverse_power(sum.unit[f][i]);
                    scale[f][i]     = unit * by;
                    scales[f][i]    = C::scales(c, head[f][i], by);
                    grows |= more;
                }
            }
            if (__builtin_expect(grows && !closes, 0)) {
#pragma unroll
                for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const __half2 by = twice(scale[f][i]);
#pragma unroll
                        for (int n = 0; n < kEights; ++n) {
                            sum.at[f][n][i] = bits_of(__hmul2(half2_of(sum.at[f][n][i]), by));
                        }
                    }
                }
            }
        }
        if (piece.next == piece.end) break;
        piece = grid.rest(piece.next, piece.end);
    }
    pdl::trigger_dependents();
    if (hands) return;

    // The parts other CTAs have summed.
    for (int p = piece.last; p < grid.parts; ++p) {
        const int at = grid.handed_at(piece.unit, p);
        await(flag_of(at));
        Sums<kEights> part;
        load_part(part, sums_of(at));
        add_part(total, part);
    }
    a.store(row0, token0, total, x.scales, warp, lane);
}

// The outputs of the units that no CTA of the tile stores (WideGrid::own of 0), from their parts.
template <int Columns, class Args, int kGroups = wide_collect_groups(Columns)>
__global__ void wide_collect_kernel(const Args a, const Activation x, const WideGrid grid) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    static_assert(Columns % (16 * kGroups) == 0);
    constexpr int kEights = Columns / (8 * kGroups), kTogether = 3;
    const int lane = threadIdx.x & 31;
    const int at   = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (at >= grid.collectors() * kGroups) return;
    const int unit = grid.whole + at / (kGroups * kWideWarps), warp = at % kWideWarps;
    const int first = at / kWideWarps % kGroups * kEights;
    const int token = grid.token_of(unit) + first * 8;
    if (kGroups > 1 && token >= a.tokens) return;
    const uint4* const from = x.sums +
                              static_cast<std::size_t>(grid.handed_at(unit, 0)) *
                                  wide_sum_chunks(Columns) * kWideThreads +
                              warp * 32 + lane;
    Sums<kEights> total = {};
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) total.unit[f][0] = total.unit[f][1] = kLeast;
    for (int added = 0; added < grid.parts; added += kTogether) {
        Sums<kEights> parts[kTogether];
#pragma unroll
        for (int i = 0; i < kTogether; ++i) {
            if (added + i < grid.parts) {
                load_part<kEights, Columns / 8>(parts[i],
                                                from + static_cast<std::size_t>(added + i) *
                                                           wide_sum_chunks(Columns) * kWideThreads,
                                                first);
            }
        }
#pragma unroll
        for (int i = 0; i < kTogether; ++i) {
            if (added + i < grid.parts) add_part(total, parts[i]);
        }
    }
    // The local warp owns the scratch, even when two warps work on the same row set.
    a.store(grid.row_of(unit) + warp * kWideWarpRows, token, total, x.scales,
            kGroups == 1 ? warp : threadIdx.x >> 5, lane);
}

} // namespace ninferno::ops::detail::generic::wide
#pragma once

// A call as the wide tile reads it (generic_wide.cuh Args): its weight rows and its outputs.

#include "ops/generic/generic_gemm.cuh"


#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::wide {

// Gated is SwiGLU, whose grid rows are eight of the gate, then the same eight of the up factor.
template <bool Gated>
struct CallArgs : GemmArgs {
    int add_residual = 0; // AddResidual, else Store (Gated: neither)

    // The weight row behind grid row r. The rows past the last repeat it: summed, never stored.
    __device__ __forceinline__ int row(int r) const {
        if constexpr (Gated) {
            return row_begin + min((r >> 4) * 8 + (r & 7), rows - 1) +
                   ((r & 8) != 0 ? up_offset : 0);
        } else {
            return row_begin + min(r, rows - 1);
        }
    }

    // The outputs of a warp. A lane has the sums of rows q and q + 8 of either sixteen for tokens
    // 2c and 2c + 1 of each eight; through shared memory it gets those of eight rows that follow
    // one another, for the same two tokens (Gated: for one of them, both factors), and writes them.
    template <int Eights>
    __device__ __forceinline__ void store(int grid_row, int token0, const Sums<Eights>& sums,
                                          const float* scales, int warp, int lane) const {
        // Run (eight rows r, tokens 2c and 2c + 1 of eight e) is lane 8r + 2c + e's.
        const auto run_of      = [](int r, int c, int e) { return 8 * r + 2 * c + e; };
        constexpr int kWritten = Gated ? 1 : 2;                 // tokens of a run a lane writes
        const int eight        = Gated ? lane >> 4 : lane >> 3; // of the output's rows
        const int e            = Gated ? (lane >> 3) & 1 : lane & 1;
        const int c            = Gated ? (lane >> 1) & 3 : (lane >> 1) & 3;
        const int odd          = Gated ? lane & 1 : 0;
        const int first        = (Gated ? grid_row / 2 : grid_row) + 8 * eight;
        const Place place      = place_of(first);
        const int column       = 8 * e + 2 * c + odd; // of sixteen tokens
        // The runs that are not eight values together, on sixteen bytes, for the end: in memory.
        const bool apart = first + 8 > rows || place_of(first + 7).segment != place.segment ||
                           !aligned(place.at) || place.ld % 8 != 0;
        float stack[Eights / 2 * kWritten * 8];
        float* later = stack;
        asm volatile("" : "+l"(later));

        auto* const words = reinterpret_cast<unsigned*>(wide_smem) + warp * kWideWarpWords;
        auto* const units = reinterpret_cast<float*>(words) + 32 * 8;
#pragma unroll
        for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
            for (int i = 0; i < 2; ++i) units[16 * f + 8 * i + (lane >> 2)] = sums.unit[f][i];
        }
        // What the lane needs of its tokens, asked for at once: one wait.
        float by[Eights / 2][kWritten];
        uint4 before[Eights / 2][kWritten] = {};
#pragma unroll
        for (int n = 0; n < Eights / 2; ++n) {
#pragma unroll
            for (int j = 0; j < kWritten; ++j) {
                const int token = token0 + 16 * n + column + j;
                by[n][j]        = scales[min(token, tokens - 1)];
                if (!Gated && add_residual != 0 && !apart && token < tokens) {
                    before[n][j] = *reinterpret_cast<const uint4*>(place.at + token * place.ld);
                }
            }
        }
        __syncwarp();
        float unit[Gated ? 2 : 1][8];
        load_run(units + (Gated ? 16 * eight : 8 * eight), unit[0]);
        if constexpr (Gated) load_run(units + 16 * eight + 8, unit[1]);
#pragma unroll
        for (int n = 0; n < Eights / 2; ++n) {
            __syncwarp();
#pragma unroll
            for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        words[8 * run_of(2 * f + i, lane & 3, t) + (lane >> 2)] =
                            sums.at[f][2 * n + t][i];
                    }
                }
            }
            __syncwarp();
            if (token0 + 16 * n + column >= tokens) continue;
            unsigned pairs[Gated ? 2 : 1][8];
            load_run(words + 8 * run_of(Gated ? 2 * eight : eight, c, e), pairs[0]);
            if constexpr (Gated) load_run(words + 8 * run_of(2 * eight + 1, c, e), pairs[1]);
#pragma unroll
            for (int j = 0; j < kWritten; ++j) {
                const int token = token0 + 16 * n + column + j;
                if (token >= tokens) break;
                const auto value = [&](int factor, int r) {
                    const float2 two = __half22float2(half2_of(pairs[factor][r]));
                    return ((Gated ? odd : j) == 0 ? two.x : two.y) * unit[factor][r] * by[n][j];
                };
                float run[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if constexpr (Gated) {
                        run[r] = generic_gate(*this, value(0, r)) * value(1, r);
                    } else {
                        run[r] = value(0, r);
                    }
                }
                if (__builtin_expect(apart, 0)) {
                    auto* const to = reinterpret_cast<uint4*>(later + 8 * (kWritten * n + j));
                    to[0]          = reinterpret_cast<const uint4*>(run)[0];
                    to[1]          = reinterpret_cast<const uint4*>(run)[1];
                } else {
                    write(run, before[n][j], place.at + token * place.ld);
                }
            }
        }
        if (!apart) return;
        for (int n = 0; n < Eights / 2 * kWritten; ++n) {
            const int token = token0 + 16 * (n / kWritten) + column + n % kWritten;
            for (int r = 0; r < 8 && first + r < rows && token < tokens; ++r) {
                const Place one         = place_of(first + r);
                __nv_bfloat16* const at = one.at + token * one.ld;
                *at                     = __float2bfloat16_rn(finished(later[8 * n + r], *at));
            }
        }
    }

private:
    struct Place {
        __nv_bfloat16* at; // of token 0
        std::int64_t ld;
        int segment;
    };

    // Where output row l lies.
    __device__ __forceinline__ Place place_of(int l) const {
        int s = 0;
#pragma unroll
        for (int i = 0; i < kMaxSegments - 1; ++i) {
            s += i + 1 < segments && l >= segment_end[i] ? 1 : 0;
        }
        return {static_cast<__nv_bfloat16*>(out[s]) + l - (s == 0 ? 0 : segment_end[s - 1]), ld[s],
                s};
    }

    template <class T>
    __device__ __forceinline__ static void load_run(const T* from, T (&to)[8]) {
        static_assert(sizeof(T) == 4);
        const auto* const at                = reinterpret_cast<const uint4*>(from);
        *reinterpret_cast<uint4*>(to)       = at[0];
        *(reinterpret_cast<uint4*>(to) + 1) = at[1];
    }

    __device__ __forceinline__ static bool aligned(const __nv_bfloat16* p) {
        return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0;
    }

    // What the epilogue makes of a sum, before its one rounding.
    __device__ __forceinline__ float finished(float value, __nv_bfloat16 before) const {
        if constexpr (!Gated) {
            if (add_residual != 0) return __fadd_rn(value, __bfloat162float(before));
            if (relu2 != 0) {
                const float r = fmaxf(value, 0.0F);
                return r * r;
            }
        }
        return value;
    }

    // Eight rows of a token that lie together, on sixteen bytes.
    __device__ __forceinline__ void write(const float (&run)[8], uint4 before,
                                          __nv_bfloat16* to) const {
        const auto* const old = reinterpret_cast<const __nv_bfloat162*>(&before);
        uint4 out;
        auto* const pair = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            pair[i] = __floats2bfloat162_rn(finished(run[2 * i], old[i].x),
                                            finished(run[2 * i + 1], old[i].y));
        }
        *reinterpret_cast<uint4*>(to) = out;
    }
};

} // namespace ninferno::ops::detail::generic::wide

namespace ninferno::ops::detail::generic::wide {
// One lane gathers the four values that a single product packet
// needs from each token. Keep those values through the peak reduction.
// An iteration handles four 256-element superblocks per row.
#if !defined(NINFERNO_BUILD_ARCH) || NINFERNO_BUILD_ARCH >= 80
template <WideOrder Order, int Iter>
__global__ __launch_bounds__(kPrepareThreads) void wide_packet_kernel(const __nv_bfloat16* x,
                                                                      int ldx, int k, int tokens,
                                                                      int columns, Activation out,
                                                                      int flags, int ctas) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int tid = threadIdx.x;
    for (int i = blockIdx.x * kPrepareThreads + tid; i < flags; i += ctas * kPrepareThreads)
        out.flags[i] = 0U;
    const int first  = wide_prepared_token(blockIdx.x);
    const int padded = wide_superblocks(k) * kWideStageK;
    // Each power-of-two step halves the bound exactly.
    const float half = __uint_as_float(__float_as_uint(.5f * wide_activation_bound(1)) -
                                       ((32U - __clz(padded - 1)) << 23));
    uint2 words[2][Iter];
    const int c = tid & 3, step = tid >> 2;
    const int part = wide_value(Order, c, step & 15);
    auto* peaks    = reinterpret_cast<unsigned*>(wide_smem);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = first + 8 * r;
        auto mx       = __float2bfloat162_rn(0.f);
#pragma unroll
        for (int i = 0; i < Iter; ++i) {
            const int pos = ((step >> 4) + 4 * i) * kWideStageK + part;
            uint2 v{};
            if (row < tokens && pos < k) {
                const auto* src = x + static_cast<std::int64_t>(row) * ldx + pos;
                if constexpr (Order == WideOrder::Pairs) {
                    const auto a = *reinterpret_cast<const unsigned*>(src);
                    const auto b = *reinterpret_cast<const unsigned*>(src + 16);
                    v = make_uint2(__byte_perm(a, b, 0x5410U), __byte_perm(a, b, 0x7632U));
                } else
                    v = *reinterpret_cast<const uint2*>(src);
            }
            words[r][i] = v;
            mx          = __hmax2(mx, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)));
            mx          = __hmax2(mx, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        }
        const float2 pair = __bfloat1622float2(mx);
        const auto best   = __reduce_max_sync(0xffffffffU, __float_as_uint(fmaxf(pair.x, pair.y)));
        if ((tid & 31) == 0) peaks[8 * r + (tid >> 5)] = best;
    }
    __syncthreads();
    float by[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int lane   = tid & 31;
        const auto best  = __reduce_max_sync(0xffffffffU, lane < 8 ? peaks[8 * r + lane] : 0U);
        const auto power = power_below(fmaxf(kLeast, __uint_as_float(best)));
        by[r]            = half * inverse_power(power);
        if (tid == 0 && first + 8 * r < tokens)
            out.scales[first + 8 * r] = power * inverse_power(half);
    }
    const int column = first % columns, rowbytes = wide_step_bytes(columns);
    auto* dst = reinterpret_cast<uint4*>(
        out.values + static_cast<std::size_t>(first / columns) * rowbytes * (padded / 16) +
        column / 16 * 512 + column % 16 * 64);
#pragma unroll
    for (int i = 0; i < Iter; ++i) {
        const int at = step + i * 64;
        if (at >= padded / 16) continue;
        uint2 packet[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int pos = ((step >> 4) + 4 * i) * kWideStageK + part;
            const auto v  = words[r][i];
            packet[r] =
                (first + 8 * r < tokens && pos < k)
                    ? make_uint2(two_halves(first_value(v.x) * by[r], second_value(v.x) * by[r]),
                                 two_halves(first_value(v.y) * by[r], second_value(v.y) * by[r]))
                    : make_uint2(0, 0);
        }
        dst[static_cast<std::size_t>(at) * (rowbytes / 16) + c] =
            make_uint4(packet[0].x, packet[0].y, packet[1].x, packet[1].y);
    }
}
#endif
// Keep the two rows in registers when at least one full pass
// is useful and at most two waves have to revisit the input.
inline int packet_steps(int k, int ctas, int sms) {
    if (k < 4 * kWideStageK || k > 16 * kWideStageK || ctas > 2 * sms) return 0;
    return k <= 8 * kWideStageK ? 2 : 4;
}
}
