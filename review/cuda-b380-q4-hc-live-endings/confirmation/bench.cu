// ninferno::ops - the int8 form of the Qwen4 hyper-connection mix (int8_mix.h), in three kernels:
//
// BF16 weights take the same tiles in BF16 (kPlainBf16).
//
//   down_kernel    a CTA = the rows of down (a warp sixteen; all, or a half or a quarter of them
//                  where the SMs would idle) x 32 columns x a 512-value slice of K, or a stream's
//                  four in turn. R' = R + 2 sigmoid(inject) block; gamma R' in int8, a scale a
//                  group of 32 values (w4a8's quantizer); the rows' partial dots.
//   reduce_kernel  a column's slices added up: 1 / rms of the streams, inject, silu(y) in two int8.
//                  Without programmatic dependent launch the up CTAs of a call of a few columns do
//                  so themselves.
//   up_kernel      a CTA = 64 channels of each stream x tiles of 32 columns in turn: the gate's
//                  dots, R' again and written, mixed = 1/4 sum_s R'_s / rms_s gamma_s
//                  sigmoid(gate).
//
// Neither the normalized residual nor the gate goes through memory, which holds the two projections
// of linear() back on every board: a call of 4096 columns moves 490 MB, not 790. Each sum has one
// order, so a column's bytes follow neither its call's width nor the cut into tiles, bands, slices
// and turns: a narrow call takes narrower tiles of the same arithmetic.
//
// In both tiles the residual of the next step is on its way while the tensor cores run on this one,
// and its loads leave as the last step's arrive: the memory never idles. That holds as long as no
// register is spilled (a spilled load is waited for, and the spills of a board of 3 MB of L2 went
// to its memory, 720 MB a call). Keep the general K loop free of calls that save live registers
// on sm_8x. The two-step Q8 specialization uses a neighbor shuffle in its unrolled code. Check
// its stack and spills when changing it.
#include "ops/qwen4_hc/int8_mix.h"

#include "core/arena.h"
#include "core/device.h" // CUDA_CHECK
#include "core/device_class.h"
#include "core/pdl.cuh"
#include "core/per_device.h"
#include "ops/common/arch_limits.h"
#include "ops/common/mma.cuh"
#include "ops/qwen4_hc/int8_cut.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::hc {
namespace {

constexpr int kSlice    = 512;        // K values whose sum stands by itself
constexpr int kTurn     = 4;          // slices a down CTA takes in turn: a stream's at H 2048
constexpr int kStep     = 256;        // K values a down CTA stages at once
constexpr int kPart     = 16;         // values a thread stages
constexpr int kWarps    = L / 16;     // of either tile
constexpr int kChunks   = kStep / 32; // of a step; of up's K too
constexpr int kInject   = 4; // down's warps that take the inject rows besides, one a scheduler
constexpr int kChannels = 4 * kWarps; // of a stream an up CTA
constexpr int kReducers = L + 32;
// Programmatic dependent launch: a CTA is on its SM long before its input is there, and a launch
// costs a call nothing. Without it a launch costs its start, and the first load waits for it.
constexpr bool kEarly = NINFERNO_BUILD_ARCH >= 90;
// The most columns whose slices the up CTAs add up, two rows a thread, without the reduce kernel.
constexpr int kReducedColumns = kEarly ? 0 : 32 * kWarps / (L / 2);
// The most columns of a call whose rows go in four bands. Us at eight in four / in two: RTX
// 5090 7.4 / 6.8, RTX 4090 11.5 / 11.6, RTX 3090 13.8 / 14.3.
constexpr int kQuarteredColumns = kEarly ? 4 : 8;

static_assert(L == kStep);

// What the reduce kernel leaves of a column for the up projection.
struct Column {
    std::int8_t lo[2][L]; // the codes' high and low bytes; for a BF16 up BF16 values
    float scale[kChunks];
    float sum[kChunks]; // scale x the codes' sum, for weights with a min
    float rstd[S];
};

static_assert(sizeof(Column) % 16 == 0);

struct Params {
    Int8Mix mix;
    int slices      = 1;       // a down CTA takes in turn: 1 or kTurn
    int tiles       = 1;       // an up CTA takes in turn
    float per_value = 0.0F;    // 1 / H
    float* part     = nullptr; // [T][K / kSlice / slices][rows]
    float* squares  = nullptr; // [T][K / kSlice / slices]
    Column* columns = nullptr; // [T]

    // Of a stream, what a down CTA takes.
    [[nodiscard]] __host__ __device__ int splits() const { return mix.hidden / (kSlice * slices); }
};

template <Fmt F>
constexpr bool kHasMin = F == Fmt::Q4K || F == Fmt::Q5K;

// BF16 weights meet BF16 activations, one rounding of gamma R' and one of lo, and their tensor
// cores add in FP32: no codes and no scales. An MMA then takes 16 values of K for 32, the same 32
// bytes of a row (a run), so what a lane loads and holds is laid out alike.
template <Fmt F>
constexpr bool kPlainBf16 = F == Fmt::Bf16;
template <Fmt F>
constexpr int kValueBytes = kPlainBf16<F> ? 2 : 1;
template <Fmt F>
constexpr int kRuns = kChunks * kValueBytes<F>; // of a step; of up's K too

__device__ __forceinline__ float rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// 1 / (1 + exp(-x)) within 3 ulp.
__device__ __forceinline__ float sigmoid_approx(float x) {
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634F));
    return rcp_approx(1.0F + e);
}

// The largest code: of gamma R' an int8, of lo the two of 256 high + low, each an operand of an
// int8 MMA of its own. (With lo in one the KL divergence from the exact mode grew by a quarter,
// with gamma R' in two it did not fall.)
constexpr float kResidualCodes = 127.0F;
constexpr float kLoCodes       = 127.0F * 256.0F + 127.0F;

// The multiplier that takes values up to amax to codes; amax becomes the codes' scale.
__device__ __forceinline__ float code_scale(float& amax, float codes) {
    amax            = fmaxf(amax, 1e-30F);
    const float inv = codes * rcp_approx(amax);
    amax *= 1.0F / codes;
    return inv;
}

__device__ __forceinline__ uint4 quantize(const float (&v)[kPart], float inv) {
    unsigned w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned c[4]; // the low byte of 1.5 x 2^23 + rint(v inv)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[j] = __float_as_uint(fmaf(v[4 * i + j], inv, 12582912.0F));
        }
        w[i] =
            __byte_perm(__byte_perm(c[0], c[1], 0x0040), __byte_perm(c[2], c[3], 0x0040), 0x5410);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// A thread's sixteen values of R' at a channel of a stream: their loads, then the values (h: the
// block's weight).
// HalfIn: of an FP16 residual, whose values are a kQwen4HcHalfUnit-th.
template <Qwen4HcEntry E, bool HalfIn = false>
struct Entry {
    static constexpr int kResidualBytes = HalfIn ? 2 : 4;
    static constexpr bool kCombine = E == Qwen4HcEntry::Combine;
    static constexpr bool kPlain   = E == Qwen4HcEntry::Plain;
    static constexpr bool kWiden   = E == Qwen4HcEntry::Widen;
    std::conditional_t<HalfIn, uint2, float4> x[kPart / 4];
    uint4 b[kPart / 8];

    // The block's values beside the residual's from channel c of a stream of column t on.
    static __device__ __forceinline__ const __nv_bfloat16* block(const Int8Mix& m, long long t,
                                                                 int stream, int c) {
        return m.block + (kWiden ? (t * S + stream) * m.hidden : t * m.hidden) + c;
    }

    // The residual's value `at`.
    static __device__ __forceinline__ const std::uint8_t* residual(const Int8Mix& m, long long at) {
        return static_cast<const std::uint8_t*>(m.residual) + at * kResidualBytes;
    }

    __device__ __forceinline__ void load(const std::uint8_t* residual, const __nv_bfloat16* block) {
        if constexpr (HalfIn) {
#pragma unroll
            for (int i = 0; i < kPart / 8; ++i) {
                const uint4 v = reinterpret_cast<const uint4*>(residual)[i];
                x[2 * i]      = make_uint2(v.x, v.y);
                x[2 * i + 1]  = make_uint2(v.z, v.w);
            }
        } else if constexpr (kCombine || kPlain) {
#pragma unroll
            for (int i = 0; i < kPart / 4; ++i) {
                x[i] = reinterpret_cast<const float4*>(residual)[i];
            }
        }
        if constexpr (!kPlain) {
#pragma unroll
            for (int i = 0; i < kPart / 8; ++i) { b[i] = reinterpret_cast<const uint4*>(block)[i]; }
        }
    }

    __device__ __forceinline__ void values(float h, float (&r)[kPart]) const {
#pragma unroll
        for (int i = 0; i < kPart / 4; ++i) {
            const uint4 u    = b[i / 2];
            const unsigned v = i % 2 ? u.z : u.x, w = i % 2 ? u.w : u.y;
            const float y[4] = {bf16_lo(v), bf16_hi(v), bf16_lo(w), bf16_hi(w)};
            float z[4];
            if constexpr (HalfIn) {
                const float2 low  = __half22float2(*reinterpret_cast<const __half2*>(&x[i].x));
                const float2 high = __half22float2(*reinterpret_cast<const __half2*>(&x[i].y));
                z[0] = low.x * kQwen4HcHalfUnit, z[1] = low.y * kQwen4HcHalfUnit;
                z[2] = high.x * kQwen4HcHalfUnit, z[3] = high.y * kQwen4HcHalfUnit;
            } else {
                z[0] = x[i].x, z[1] = x[i].y, z[2] = x[i].z, z[3] = x[i].w;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                r[4 * i + j] = kCombine ? fmaf(h, y[j], z[j]) : kPlain ? z[j] : y[j];
            }
        }
    }
};

// The sums of a chunk's products with codes of one plane, or of two: 256 high + low.
template <int P>
__device__ __forceinline__ void mma_codes(float (&f)[4], const unsigned (&w)[4],
                                          const uint2 (&x)[P]) {
    int d[P][4];
#pragma unroll
    for (int i = 0; i < 4 * P; ++i) { d[i / 4][i % 4] = int_accumulator_zero(); }
    mma_s8(d[0][0], d[0][1], d[0][2], d[0][3], w[0], w[1], w[2], w[3], x[0].x, x[0].y);
    if constexpr (P == 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { f[i] = int_accumulator_to_float(d[0][i]); }
    } else if constexpr (kBiasedIntAccumulators) {
        mma_s8(d[1][0], d[1][1], d[1][2], d[1][3], w[0], w[1], w[2], w[3], x[1].x, x[1].y);
#pragma unroll
        for (int i = 0; i < 4; ++i) { // the low sum's bias goes with the high one's
            f[i] = fmaf(__int_as_float(d[0][i]) - (12582912.0F + 12582912.0F / 256.0F), 256.0F,
                        __int_as_float(d[1][i]));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) { d[0][i] <<= 8; }
        mma_s8(d[0][0], d[0][1], d[0][2], d[0][3], w[0], w[1], w[2], w[3], x[1].x, x[1].y);
#pragma unroll
        for (int i = 0; i < 4; ++i) { f[i] = static_cast<float>(d[0][i]); }
    }
}

// Two rows' words of a chunk of 32 values, eight bytes a lane, against the columns whose codes for
// the lane stand at act[plane] (pitch bytes a column): acc[nt][4] (the MMA's C layout) += the rows'
// scales x the columns' x the products' sums. `on` drops the lanes of another scale.
template <int P, int NT>
__device__ __forceinline__ void add_chunk(const unsigned (&w)[4], float2 rows, unsigned on,
                                          const std::int8_t* const (&act)[P], int pitch,
                                          const float* scale, float (&acc)[NT][4]) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        uint2 x[P];
#pragma unroll
        for (int p = 0; p < P; ++p) {
            x[p] = *reinterpret_cast<const uint2*>(act[p] + nt * 8 * pitch);
            x[p].x &= on;
            x[p].y &= on;
        }
        float f[4];
        mma_codes(f, w, x);
        const float2 as = *reinterpret_cast<const float2*>(scale + nt * 8);
        acc[nt][0]      = fmaf(rows.x, as.x * f[0], acc[nt][0]);
        acc[nt][1]      = fmaf(rows.x, as.y * f[1], acc[nt][1]);
        acc[nt][2]      = fmaf(rows.y, as.x * f[2], acc[nt][2]);
        acc[nt][3]      = fmaf(rows.y, as.y * f[3], acc[nt][3]);
    }
}

// A BF16 run of two rows against the columns whose values for the lane stand at act (pitch bytes a
// column).
template <int NT>
__device__ __forceinline__ void add_run(const unsigned (&w)[4], const std::int8_t* act, int pitch,
                                        float (&acc)[NT][4]) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const uint2 x = *reinterpret_cast<const uint2*>(act + nt * 8 * pitch);
        mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], w[0], w[1], w[2], w[3], x.x, x.y);
    }
}

__device__ __forceinline__ void store_bf16(std::int8_t* to, const float (&v)[kPart]) {
#pragma unroll
    for (int i = 0; i < kPart / 8; ++i) {
        const float* u               = &v[8 * i];
        const __nv_bfloat162 pair[4] = {
            __floats2bfloat162_rn(u[0], u[1]), __floats2bfloat162_rn(u[2], u[3]),
            __floats2bfloat162_rn(u[4], u[5]), __floats2bfloat162_rn(u[6], u[7])};
        reinterpret_cast<uint4*>(to)[i] = *reinterpret_cast<const uint4*>(pair);
    }
}

// The residual's values in FP16 (kQwen4HcHalfUnit).
__device__ __forceinline__ void store_half(__half* to, const float (&v)[kPart]) {
    constexpr float kBy = 1.0F / kQwen4HcHalfUnit;
#pragma unroll
    for (int i = 0; i < kPart / 8; ++i) {
        const float* u        = &v[8 * i];
        const __half2 pair[4] = {
            __floats2half2_rn(u[0] * kBy, u[1] * kBy), __floats2half2_rn(u[2] * kBy, u[3] * kBy),
            __floats2half2_rn(u[4] * kBy, u[5] * kBy), __floats2half2_rn(u[6] * kBy, u[7] * kBy)};
        reinterpret_cast<uint4*>(to)[i] = *reinterpret_cast<const uint4*>(pair);
    }
}

template <Fmt D, int NB, bool Pair = false>
struct DownStage {
    // Pair stages both K steps separately. A thread exchanges its peak with its
    // adjacent lane, so only the square sum has to survive until the barrier.
    static constexpr int kSlots  = Pair ? 2 * NB : NB;
    static constexpr int kSlices = Pair ? 1 : kTurn;
    using Part                   = std::conditional_t<Pair, float, float2>;
    std::int8_t act[kSlots][kValueBytes<D> * kStep + 16]; // an MMA's columns in banks apart
    float scale[Pair ? 2 * kChunks : kChunks][NB];
    Part parts[kSlots][kStep / kPart + 1]; // a staging thread's largest value and sum of squares
    // the inject rows: codes, scales, and a slice's products by the warp
    uint2 rows[S][kValueBytes<D> * kSlices * kSlice / 8];
    __half row_scale[S][kSlices * kSlice / 32];
    float inject[kInject][S][NB];
    float gamma[kTurn * kSlice]; // Pair reads gamma directly and allocates up to here
    // each thread's sums over the slices before the last; not there in a CTA of one slice
    float total[NB / 2][32 * kWarps];
};

// Whether a CTA asks for all its weights before it waits for its input, not for four chunks more as
// it computes. Without the early launch the input would come behind them, and a CTA that takes
// slices in turn has no registers for it.
template <int Warps>
constexpr bool kWholeSlice = kEarly && Warps < kWarps;

// Warps: all of a tile's rows', or of a band of a half or a quarter of them, whose threads stage
// more pieces each.
template <Fmt D, int NT, Qwen4HcEntry E, int Warps, bool Pair = false, bool HalfIn = false>
__global__ void __launch_bounds__(32 * Warps, 1) down_kernel(Params a) {
    using Run            = Entry<E, HalfIn>;
    constexpr int kBytes = kValueBytes<D>, kStepRuns = kRuns<D>;
    constexpr int NB = 8 * NT, kPieces = kStep / kPart, kPitch = kBytes * kStep + 16;
    static_assert(!Pair || (D == Fmt::Q8 && NT == 1 && E == Qwen4HcEntry::Combine && Warps == 8 &&
                            !kEarly && kSlice == 2 * kStep));
    constexpr bool kWhole = kWholeSlice<Warps>;
    constexpr int kHeld =
        kWhole ? kBytes * kSlice / 32 : kStepRuns + 4; // runs of weights in registers
    constexpr int kOwn   = (NB * kPieces + 32 * Warps - 1) / (32 * Warps); // a thread's pieces
    constexpr int kApart = 2 * Warps; // columns from one of them to the next
    extern __shared__ __align__(16) char shared[];
    auto& stage      = *reinterpret_cast<DownStage<D, NB, Pair>*>(shared);
    const Int8Mix& m = a.mix;
    const WRef& down = m.down;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    const int first = blockIdx.y * NB, columns = min(m.tokens - first, NB);
    const int k0 = blockIdx.x * (Pair ? 1 : a.slices) * kSlice, stream = k0 / m.hidden;
    const int t = tid / kPieces, piece = tid % kPieces; // the thread's (first) part of a step
    const long long row = 16 * (blockIdx.z * Warps + warp) + g;
    const bool injects  = m.rows > L && blockIdx.z == 0;
    if (!Pair && tid < a.slices * kSlice / 4) {
        *reinterpret_cast<float4*>(stage.gamma + 4 * tid) =
            __ldg(reinterpret_cast<const float4*>(m.gamma + k0) + tid);
    }
    if (injects) {
        const int n = tid % S, at = tid / S;
        for (int i = at; i < kBytes * (Pair ? 1 : a.slices) * kSlice / 16; i += 32 * Warps / S) {
            *reinterpret_cast<uint4*>(&stage.rows[n][2 * i]) =
                __ldg(reinterpret_cast<const uint4*>(down.codes + (L + n) * down.row_stride +
                                                     kBytes * k0) +
                      i);
        }
        if (!kPlainBf16<D> && at < (Pair ? 1 : a.slices) * kSlice / 32) {
            stage.row_scale[n][at] = reinterpret_cast<const __half*>(
                down.scales)[static_cast<long long>(L + n) * down.blocks + (k0 >> 5) + at];
        }
    }
    // The weights: a lane's words of its two rows laid out as the MMA's A fragment, and the rows'
    // scales, two binary16 a word.
    const auto* codes =
        reinterpret_cast<const uint2*>(down.codes + row * down.row_stride + kBytes * k0) + q;
    const auto* scales =
        reinterpret_cast<const uint2*>(down.scales) + (row * down.blocks + (k0 >> 5)) / 4;
    unsigned w[kHeld][4];
    uint2 sa[kHeld / 4], sb[kHeld / 4];
    const auto load = [&](int from, int to) { // runs `from` .. + 3 of the CTA's K as w[to ..]
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint2 u = __ldg(codes + 4 * (from + i));
            const uint2 v = __ldg(codes + 4 * (from + i) + down.row_stride);
            w[to + i][0] = u.x, w[to + i][1] = v.x, w[to + i][2] = u.y, w[to + i][3] = v.y;
        }
        if constexpr (!kPlainBf16<D>) {
            sa[to / 4] = __ldg(scales + from / 4);
            sb[to / 4] = __ldg(scales + from / 4 + 2 * down.blocks);
        }
    };
#pragma unroll
    for (int i = 0; i < (kWhole ? kHeld : 4); i += 4) { load(i, i); }
    const auto residual = [&](int o, int step) {
        return Run::residual(m, static_cast<long long>(first + t + o * kApart) * S * m.hidden + k0 +
                                    kStep * step + kPart * piece);
    };
    const auto block = [&](int o, int step) {
        return Run::block(m, first + t + o * kApart, stream,
                          k0 - stream * m.hidden + kStep * step + kPart * piece);
    };
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    Run raw[kOwn] = {};
    float h[kOwn] = {};
#pragma unroll
    for (int o = 0; o < kOwn; ++o) {
        if (t + o * kApart < columns) {
            raw[o].load(residual(o, 0), block(o, 0));
            if constexpr (Run::kCombine) {
                h[o] = m.inject[static_cast<long long>(first + t + o * kApart) * S + stream];
            }
        }
    }
#pragma unroll
    for (int o = 0; o < kOwn; ++o) { h[o] = 2.0F * sigmoid_approx(h[o]); }

    // The thread's values of the step ahead, normalized but for their rms.
    constexpr int kSteps = kSlice / kStep; // of a slice
    const int steps      = kWhole ? kSteps : (Pair ? 1 : a.slices) * kSteps;
    float r[kOwn][kPart], amax[kOwn];
    const auto prepare = [&](int step) {
        const auto* gamma = reinterpret_cast<const float4*>((Pair ? m.gamma + k0 : stage.gamma) +
                                                            kStep * step + kPart * piece);
#pragma unroll
        for (int o = 0; o < kOwn; ++o) {
            const int own = t + o * kApart;
            if (own >= NB) { break; }
            raw[o].values(h[o], r[o]);
            if (step + 1 < steps && own < columns) {
                raw[o].load(residual(o, step + 1), block(o, step + 1));
            }
            float squares = 0.0F;
#pragma unroll
            for (int v = 0; v < kPart; ++v) { squares = fmaf(r[o][v], r[o][v], squares); }
            float largest = 0.0F;
#pragma unroll
            for (int v = 0; v < kPart / 4; ++v) {
                const float4 y = gamma[v];
                float* x       = &r[o][4 * v];
                x[0] *= y.x, x[1] *= y.y, x[2] *= y.z, x[3] *= y.w;
                if constexpr (!kPlainBf16<D>) {
                    largest = fmaxf(largest, fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])),
                                                   fmaxf(fabsf(x[2]), fabsf(x[3]))));
                }
            }
            amax[o] = largest;
            if constexpr (Pair) {
                stage.parts[step * NB + own][piece] = squares;
            } else {
                stage.parts[own][piece] = make_float2(largest, squares);
            }
        }
    };
    if constexpr (!Pair) { __syncthreads(); } // gamma
    prepare(0);

    float acc[NT][4] = {}, squares = 0.0F, slice_squares = 0.0F, inject = 0.0F;
    const auto add_inject = [&] { // a slice's
        if (tid >= S * NB) { return; }
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < kInject; ++i) { sum += stage.inject[i][tid / NB][tid % NB]; }
        inject += sum;
    };
#pragma unroll((kWhole || Pair) ? kSteps : 1)
    for (int i = 0; i < steps; ++i) {
        const bool more = i + 1 < steps;
        const int held  = kWhole ? kStepRuns * i : 0; // where the step's weights stand
        const int base = Pair ? i * NB : 0, off = Pair ? i * kChunks : 0;
        float peer = 0.0F;
        if constexpr (Pair) {
            // The staging lanes are complete warps and a 32-value group
            // consists of two consecutive lanes. Converge before the shuffle.
            peer = __shfl_xor_sync(0xffffffffU, tid < NB * kPieces ? amax[0] : 0.0F, 1);
        } else {
            __syncthreads(); // the parts are there, the step before is read
            if (i > 0 && i % 2 == 0 && injects) { add_inject(); }
            if (tid < NB) {
#pragma unroll
                for (int v = 0; v < kPieces; ++v) { slice_squares += stage.parts[tid][v].y; }
            }
        }
#pragma unroll
        for (int o = 0; o < kOwn; ++o) {
            const int own = t + o * kApart;
            if (own >= NB) { break; }
            if constexpr (kPlainBf16<D>) {
                store_bf16(&stage.act[base + own][kBytes * kPart * piece], r[o]);
                continue;
            }
            if constexpr (!Pair) { peer = stage.parts[own][piece ^ 1].x; }
            float scale     = fmaxf(amax[o], peer);
            const float inv = code_scale(scale, kResidualCodes);
            *reinterpret_cast<uint4*>(&stage.act[base + own][kPart * piece]) = quantize(r[o], inv);
            if (piece % 2 == 0) { stage.scale[off + piece / 2][own] = scale; }
        }
        __syncthreads();
        if constexpr (Pair) {
            if (tid < NB) {
#pragma unroll
                for (int v = 0; v < kPieces; ++v) { slice_squares += stage.parts[base + tid][v]; }
            }
        }
#pragma unroll
        for (int j = 0; j < kStepRuns; ++j) {
            if (!kWhole && j % 4 == 0 && (j + 4 < kStepRuns || more)) {
                load(kStepRuns * i + j + 4, j + 4);
            }
            if constexpr (kPlainBf16<D>) {
                add_run(w[held + j], &stage.act[base + g][32 * j + 8 * q], kPitch, acc);
            } else {
                const uint2 rows = sa[(held + j) / 4], after = sb[(held + j) / 4];
                const unsigned u                = j % 4 < 2 ? rows.x : rows.y;
                const unsigned v                = j % 4 < 2 ? after.x : after.y;
                const std::int8_t* const act[1] = {&stage.act[base + g][32 * j + 8 * q]};
                add_chunk(
                    w[held + j],
                    make_float2(half_word(u >> (16 * (j % 2))), half_word(v >> (16 * (j % 2)))),
                    ~0U, act, kPitch, &stage.scale[off + j][2 * q], acc);
            }
        }
        if constexpr (!kWhole) {
#pragma unroll
            for (int v = 0; v < 16; ++v) { w[v / 4][v % 4] = w[kStepRuns + v / 4][v % 4]; }
            if constexpr (!kPlainBf16<D>) {
                sa[0] = sa[kChunks / 4];
                sb[0] = sb[kChunks / 4];
            }
        }
        if (injects && warp < kInject) { // the warp's runs of the step for the inject rows
            float part[NT][4] = {};
#pragma unroll
            for (int v = 0; v < kStepRuns / kInject; ++v) {
                const int chunk     = kStepRuns / kInject * warp + v;
                const uint2 u       = stage.rows[g % S][4 * (kStepRuns * i + chunk) + q];
                const unsigned x[4] = {u.x, 0U, u.y, 0U};
                if constexpr (kPlainBf16<D>) {
                    add_run(x, &stage.act[base + g][32 * chunk + 8 * q], kPitch, part);
                } else {
                    const float scale = __half2float(stage.row_scale[g % S][kChunks * i + chunk]);
                    const std::int8_t* const act[1] = {&stage.act[base + g][32 * chunk + 8 * q]};
                    add_chunk(x, make_float2(scale, 0.0F), ~0U, act, kPitch,
                              &stage.scale[off + chunk][2 * q], part);
                }
            }
            if (g < S) {
#pragma unroll
                for (int e = 0; e < 2 * NT; ++e) {
                    float& to = stage.inject[warp][g][8 * (e >> 1) + 2 * q + (e & 1)];
                    to        = (i % 2 ? to : 0.0F) + part[e >> 1][e & 1];
                }
            }
        }
        if (i % 2 == 1) { // a slice's sums join those before it, however many a CTA takes
            squares += slice_squares;
            slice_squares = 0.0F;
            if (Warps == kWarps && a.slices > 1) {
#pragma unroll
                for (int v = 0; v < 4 * NT; ++v) {
                    float& sum = stage.total[v][tid];
                    acc[v / 4][v % 4] += i > 1 ? sum : 0.0F;
                    if (more) {
                        sum               = acc[v / 4][v % 4];
                        acc[v / 4][v % 4] = 0.0F;
                    }
                }
            }
        }
        if (more) { prepare(i + 1); }
    }
    float* part = a.part + (static_cast<long long>(first) * gridDim.x + blockIdx.x) * m.rows;
    const long long column = static_cast<long long>(gridDim.x) * m.rows;
    if (injects) {
        __syncthreads();
        add_inject();
        if (tid < S * NB && tid % NB < columns) { part[tid % NB * column + L + tid / NB] = inject; }
    }
    if (tid < columns && blockIdx.z == 0) {
        a.squares[static_cast<long long>(first + tid) * gridDim.x + blockIdx.x] = squares;
    }
    part += 2 * q * column + row;
#pragma unroll
    for (int e = 0; e < 2 * NT; ++e) {
        if (8 * (e >> 1) + 2 * q + (e & 1) < columns) {
            part[0] = acc[e >> 1][e & 1];
            part[8] = acc[e >> 1][2 + (e & 1)];
        }
        part += (e & 1 ? 7 : 1) * column;
    }
}

// `Rows` rows' sums over the slices of each of N streams, in order, four slices of each on their
// way at once. Four slices are one term of the sum, whether a CTA took them in turn (kTurn) or each
// had its own.
template <int Rows, int N>
__device__ __forceinline__ void add_slices(const Params& a, const float* from, long long stride,
                                           float (&sums)[N][Rows], int splits) {
    for (int j = 0; j < splits; j += 4) {
        float v[N][4][Rows] = {};
#pragma unroll
        for (int i = 0; i < 4 * N; ++i) {
            const float* at = from + (static_cast<long long>(i / 4) * splits + j + i % 4) * stride;
            float* to       = v[i / 4][i % 4];
            if (j + i % 4 >= splits) { continue; }
            if constexpr (Rows == 2) {
                const float2 two = *reinterpret_cast<const float2*>(at);
                to[0] = two.x, to[1] = two.y;
            } else {
                to[0] = *at;
            }
        }
#pragma unroll
        for (int i = 0; i < N * Rows; ++i) {
            const int s = i / Rows, k = i % Rows;
            float& sum = sums[s][k];
            sum        = a.slices == 1 ? sum + (v[s][0][k] + v[s][1][k] + v[s][2][k] + v[s][3][k])
                                       : sum + v[s][0][k] + v[s][1][k] + v[s][2][k] + v[s][3][k];
        }
    }
}

// 1 / rms of a stream of a column.
__device__ __forceinline__ float column_rstd(const Params& a, int column, int stream, int splits) {
    float sum[1][1] = {};
    add_slices(a, a.squares + (static_cast<long long>(column) * S + stream) * splits, 1, sum,
               splits);
    return rsqrtf(sum[0][0] * a.per_value + a.mix.eps);
}

// `Rows` rows of a column from `row` on: each stream's sum, and after the barrier the streams'
// mean, each by its 1 / rms.
template <int Rows>
struct Mean {
    float dots[S][Rows] = {};
    float y[Rows]       = {};

    __device__ __forceinline__ void load(const Params& a, int column, int row, int splits) {
        const long long rows = a.mix.rows;
        add_slices(a, a.part + static_cast<long long>(column) * S * splits * rows + row, rows, dots,
                   splits);
    }

    __device__ __forceinline__ void add(const float* rstd) {
#pragma unroll
        for (int i = 0; i < S * Rows; ++i) {
            y[i % Rows] = fmaf(rstd[i / Rows], dots[i / Rows][i % Rows], y[i % Rows]);
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) { y[i] *= 1.0F / S; }
    }
};

// silu of a lane's `Rows` rows of lo in two int8, 256 high + low, under one scale for the 32 rows
// of 32 / Rows lanes; sum: scale x the 32 codes' sum.
template <int Rows, bool Sum>
struct LoCodes {
    std::int8_t high[Rows], low[Rows];
    float scale = 0.0F, sum = 0.0F;

    __device__ __forceinline__ explicit LoCodes(float (&y)[Rows]) {
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            y[i] *= sigmoid_approx(y[i]);
            scale = fmaxf(scale, fabsf(y[i]));
        }
// The maximum is over nonnegative magnitudes, whose unsigned
// float representations have the same ordering.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (Rows == 1)
            scale = __uint_as_float(__reduce_max_sync(0xffffffffU, __float_as_uint(scale)));
        else
#endif
        {
#pragma unroll
            for (int o = 16 / Rows; o > 0; o >>= 1)
                scale = fmaxf(scale, __shfl_xor_sync(0xffffffffU, scale, o));
        }
        const float inv = code_scale(scale, kLoCodes);
        int codes       = 0;
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const int code = __float2int_rn(y[i] * inv), upper = (code + 128) >> 8;
            high[i] = static_cast<std::int8_t>(upper);
            low[i]  = static_cast<std::int8_t>(code - 256 * upper);
            codes += code;
        }
        if constexpr (Sum) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (Rows == 1)
                codes = __reduce_add_sync(0xffffffffU, codes);
            else
#endif
            {
#pragma unroll
                for (int o = 16 / Rows; o > 0; o >>= 1)
                    codes += __shfl_xor_sync(0xffffffffU, codes, o);
            }
            sum = scale * static_cast<float>(codes);
        }
    }
};

// A warp a group of 32 of lo, and one for the inject rows.
// The normal 2048-wide stream has one four-slice turn or four
// independent dots. Retain the dynamic reduction for larger streams.
template <int Splits, Fmt F>
__global__ void __launch_bounds__(kReducers) reduce_kernel(Params a) {
    const int splits = Splits ? Splits : a.splits();
    const Int8Mix& m = a.mix;
    __shared__ float rstd[S];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int t = blockIdx.x, tid = threadIdx.x;
    Column& out = a.columns[t];
    Mean<1> row;
    if (tid < S) {
        rstd[tid]     = column_rstd(a, t, tid, splits);
        out.rstd[tid] = rstd[tid];
    }
    if (tid < m.rows) { row.load(a, t, tid, splits); }
    __syncthreads();
    row.add(rstd);

    if (tid >= L) {
        if (tid < m.rows) { m.inject_out[t * S + (tid - L)] = row.y[0]; }
        return;
    }
    if constexpr (kPlainBf16<F>) {
        reinterpret_cast<__nv_bfloat16*>(out.lo)[tid] =
            __float2bfloat16(row.y[0] * sigmoid_approx(row.y[0]));
        return;
    }
    // Only the affine weight formats read the group sum.
    constexpr bool Sum = kHasMin<F>;
    const LoCodes<1, Sum> lo(row.y);
    out.lo[0][tid] = lo.high[0];
    out.lo[1][tid] = lo.low[0];
    if (tid % 32 == 0) {
        out.scale[tid / 32] = lo.scale;
        if constexpr (Sum) out.sum[tid / 32] = lo.sum;
    }
}

// The lane's eight values of a chunk of up as int8 codes c, worth scale c - low.
template <Fmt F>
__device__ __forceinline__ uint2 int8_codes(const Raw<F>& r, int k, float& scale, float& low) {
    low = 0.0F;
    if constexpr (F == Fmt::Q8) {
        scale = half_word(r.s);
        return r.q;
    } else if constexpr (F == Fmt::Q6K) {
        const int pair   = (k & 127) >> 5; // which bits of its bytes
        const int nibble = pair >= 2 ? 4 : 0;
        const auto word  = [&](unsigned l, unsigned h) {
            const unsigned v =
                ((l >> nibble) & 0x0f0f0f0fU) | (((h >> (2 * pair)) & 0x03030303U) << 4);
            return ((v | 0x80808080U) - 0x20202020U) ^ 0x80808080U; // each byte less 32
        };
        scale = half_word(r.d) * static_cast<float>(r.sc);
        return make_uint2(word(r.ql.x, r.qh.x), word(r.ql.y, r.qh.y));
    } else {
        const int sub = (k & 255) >> 5, nibble = (sub & 1) * 4;
        float sc, mn;
        kq_scale_min(r.head, sub, sc, mn);
        scale   = half_word(r.head.x) * sc;
        low     = half_word(r.head.x >> 16) * mn;
        uint2 c = make_uint2((r.q.x >> nibble) & 0x0f0f0f0fU, (r.q.y >> nibble) & 0x0f0f0f0fU);
        if constexpr (F == Fmt::Q5K) {
            c.x |= ((r.h.x >> sub) & 0x01010101U) << 4;
            c.y |= ((r.h.y >> sub) & 0x01010101U) << 4;
        }
        return c;
    }
}

template <Fmt F, int NB>
struct UpStage {
    static constexpr int kStream = kChannels + 4, kColumn = S * kStream + 4; // banks apart
    static constexpr int kHalves = F == Fmt::Q6K ? 2 : 1; // scales a chunk of a row
    static constexpr int kPlanes = kPlainBf16<F> ? 1 : 2; // of lo
    static constexpr int kPitch  = 2 * L / kPlanes + 16;  // bytes a column of one
    float x[NB][kColumn];                                 // R' / rms
    std::int8_t lo[kPlanes][NB][kPitch];
    float scale[kChunks][NB];
    float sum[kHasMin<F> ? kChunks : 1][NB];
    float rstd[kReducedColumns > 0 ? kReducedColumns : 1][S]; // of the columns it reduces itself
    // of a lane's two rows, by [chunk][warp][g]
    float2 row_scale[kPlainBf16<F> ? 1 : kHalves * kChunks][kWarps][8];
    float2 row_low[kHasMin<F> ? kChunks : 1][kWarps][8];
};

// The reduce kernel's part for up to kReducedColumns columns, by an up CTA for itself; the first
// CTA leaves the inject rows too.
template <Fmt F, int Splits, class Stage>
__device__ __forceinline__ void reduce_columns(const Params& a, Stage& stage) {
    constexpr int kThreads = L / 2; // a column's
    const int splits       = Splits ? Splits : a.splits();
    const Int8Mix& m       = a.mix;
    const int tid = threadIdx.x, column = tid / kThreads, row = 2 * (tid % kThreads);
    const bool live    = column < m.tokens;
    const bool injects = tid < S / 2 * m.tokens && blockIdx.x == 0 && m.rows > L;
    Mean<2> two, apart;
    if (live) { two.load(a, column, row, splits); }
    if (injects) { apart.load(a, tid / (S / 2), L + 2 * (tid % (S / 2)), splits); }
    if (tid < S * m.tokens) {
        stage.rstd[tid / S][tid % S] = column_rstd(a, tid / S, tid % S, splits);
    }
    __syncthreads();
    two.add(stage.rstd[column]);
    if (injects) {
        apart.add(stage.rstd[tid / (S / 2)]);
        reinterpret_cast<float2*>(m.inject_out)[tid] = make_float2(apart.y[0], apart.y[1]);
    }
    if constexpr (kPlainBf16<F>) {
        if (live) {
            *reinterpret_cast<__nv_bfloat162*>(&stage.lo[0][column][2 * row]) =
                __floats2bfloat162_rn(two.y[0] * sigmoid_approx(two.y[0]),
                                      two.y[1] * sigmoid_approx(two.y[1]));
        }
        return;
    }
    const LoCodes<2, kHasMin<F>> lo(two.y); // in every warp, as in the reduce kernel
    if (!live) { return; }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        stage.lo[0][column][row + i]                  = lo.high[i];
        stage.lo[Stage::kPlanes - 1][column][row + i] = lo.low[i];
    }
    if (row % 32 == 0) {
        stage.scale[row / 32][column] = lo.scale;
        if constexpr (kHasMin<F>) { stage.sum[row / 32][column] = lo.sum; }
    }
}

// Reduction: -1 consumes the reduced columns, 0 handles arbitrary
// partial counts in CTA, 4 specializes the common short stream.
template <Fmt F, int NT, Qwen4HcEntry E, int Reduction, int TileWarps = 0, Kept K = Kept::Full>
__global__ void __launch_bounds__(32 * (TileWarps ? TileWarps : kWarps), 1) up_kernel(Params a) {
    constexpr bool Reduces = Reduction >= 0;
    constexpr bool Tile    = TileWarps != 0;
    constexpr int Channels = Tile ? 4 * TileWarps : kChannels;
    static_assert(!Tile || (F == Fmt::Q8 && NT == 1 && E == Qwen4HcEntry::Combine));
    using Stage      = UpStage<F, 8 * NT>;
    using Run        = Entry<E, K == Kept::Half>;
    constexpr int NB = 8 * NT, kPieces = S * Channels / kPart; // a column's
    static_assert(Channels % kPart == 0 && NB * (L / kPart) <= 32 * (Tile ? TileWarps : kWarps));
    extern __shared__ __align__(16) char shared[];
    auto& stage      = *reinterpret_cast<Stage*>(shared);
    const Int8Mix& m = a.mix;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    const int c0 = blockIdx.x * Channels, in = 4 * warp + (g & 3), sa = g >> 2;
    // The lane's two rows: a channel of streams sa and sa + 2.
    const int ra = sa * m.hidden + c0 + in, rb = ra + 2 * m.hidden;
    // A single tile needs the row scales only once. Each row has
    // eight half scales. Fetch them as a pair of vectors per lane.
    uint4 u4{}, v4{};
    if constexpr (Tile) {
        const auto* scales = reinterpret_cast<const uint4*>(m.up.scales);
        u4                 = __ldg(scales + ra);
        v4                 = __ldg(scales + rb);
    }
    const unsigned sa4[] = {u4.x, u4.y, u4.z, u4.w}, sb4[] = {v4.x, v4.y, v4.z, v4.w};
    unsigned w[kRuns<F>][4];
#pragma unroll
    for (int i = 0; i < kRuns<F>; ++i) {
        if constexpr (Tile) {
            const auto* codes = reinterpret_cast<const uint2*>(m.up.codes) + 4 * i + q;
            const uint2 u = __ldg(codes + (L / 8) * ra), v = __ldg(codes + (L / 8) * rb);
            w[i][0] = u.x, w[i][1] = v.x, w[i][2] = u.y, w[i][3] = v.y;
        } else if constexpr (kPlainBf16<F>) {
            // A load a word: two words of one load do not lie as the product wants them.
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                w[i][j] = __ldg(reinterpret_cast<const unsigned*>(
                                    m.up.codes + (j & 1 ? rb : ra) * m.up.row_stride) +
                                8 * i + 2 * q + (j >> 1));
            }
        } else {
            const int k = 32 * i + 8 * q;
            float2 scale, low;
            const uint2 u = int8_codes<F>(load_raw<F>(m.up, ra, k), k, scale.x, low.x);
            const uint2 v = int8_codes<F>(load_raw<F>(m.up, rb, k), k, scale.y, low.y);
            w[i][0] = u.x, w[i][1] = v.x, w[i][2] = u.y, w[i][3] = v.y;
            if (q % (4 / Stage::kHalves) == 0) {
                stage.row_scale[Stage::kHalves * i + q / 2][warp][g] = scale;
                if constexpr (kHasMin<F>) { stage.row_low[i][warp][g] = low; }
            }
        }
    }
    const float ga = m.gamma[ra], gb = m.gamma[rb];
    // The thread's part of a tile: sixteen channels of a stream, sixteen codes, a group's scale.
    const int t = tid / kPieces, piece = tid % kPieces;
    const int stream = piece / (kPieces / S), c = piece % (kPieces / S) * kPart;
    int first     = Tile ? 0 : blockIdx.y * a.tiles * NB;
    const int end = Tile ? m.tokens : min(m.tokens, first + a.tiles * NB);
    long long value = (static_cast<long long>(first + t) * S + stream) * m.hidden + c0 + c;
    const __nv_bfloat16* block = Run::block(m, first + t, stream, c0 + c);
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();

    Run raw;
    uint4 codes[2];
    float inject = 0.0F, rs = 0.0F;
    float2 group = {};
    // Whether the thread has a part of this tile: of 16 columns or 8 half of them or a quarter do.
    const auto stages = [&] { return t < NB && first + t < end; };
    const auto load   = [&] {
        if (stages()) {
            raw.load(Run::residual(m, value), block);
            if constexpr (!Reduces) {
                const Column& from = a.columns[first + t];
                if constexpr (!Tile) {
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        codes[p] = kPlainBf16<F>
                                       ? reinterpret_cast<const uint4*>(from.lo)[2 * piece + p]
                                       : reinterpret_cast<const uint4*>(from.lo[p])[piece];
                    }
                }
                rs = from.rstd[stream];
            }
            if constexpr (Run::kCombine) {
                inject = m.inject[static_cast<long long>(first + t) * S + stream];
            }
        }
        if (!Reduces && !kPlainBf16<F> && tid < NB * kChunks && first + tid / kChunks < end) {
            const Column& from = a.columns[first + tid / kChunks];
            group.x            = from.scale[tid % kChunks];
            if constexpr (kHasMin<F>) { group.y = from.sum[tid % kChunks]; }
        }
    };
    load();
    if constexpr (Tile && !Reduces) {
        // A shorter CTA still stages both complete 256-byte activation planes.
        constexpr int pieces = L / kPart;
        const int col = tid / pieces, slot = tid % pieces;
        if (col < end) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                *reinterpret_cast<uint4*>(&stage.lo[i][col][kPart * slot]) =
                    reinterpret_cast<const uint4*>(a.columns[col].lo[i])[slot];
            }
        }
    }
    if constexpr (Reduces) {
        reduce_columns<F, Reduction>(a, stage);
        if (stages()) { rs = stage.rstd[t][stream]; }
    }
#pragma unroll 1
    for (;;) {
        if (stages()) {
            float r[kPart];
            raw.values(Run::kCombine ? 2.0F * sigmoid_approx(inject) : 1.0F, r);
            if constexpr (K != Kept::Full) {
                store_half(static_cast<__half*>(m.residual_out) + value, r);
            } else if constexpr (!Run::kPlain) {
                auto* to = reinterpret_cast<float4*>(static_cast<float*>(m.residual_out) + value);
#pragma unroll
                for (int i = 0; i < kPart / 4; ++i) {
                    to[i] = make_float4(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]);
                }
            }
            auto* x = reinterpret_cast<float4*>(&stage.x[t][stream * Stage::kStream + c]);
#pragma unroll
            for (int i = 0; i < kPart / 4; ++i) {
                x[i] = make_float4(r[4 * i] * rs, r[4 * i + 1] * rs, r[4 * i + 2] * rs,
                                   r[4 * i + 3] * rs);
            }
            if constexpr (!Reduces && !Tile) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    auto* lo = kPlainBf16<F> ? &stage.lo[0][t][2 * kPart * piece + 16 * p]
                                             : &stage.lo[p % Stage::kPlanes][t][kPart * piece];
                    *reinterpret_cast<uint4*>(lo) = codes[p];
                }
            }
        }
        if (!Reduces && !kPlainBf16<F> && tid < NB * kChunks) {
            stage.scale[tid % kChunks][tid / kChunks] = group.x;
            if constexpr (kHasMin<F>) { stage.sum[tid % kChunks][tid / kChunks] = group.y; }
        }
        const int here = first, columns = min(end - first, NB);
        first += NB;
        if (!Tile && first < end) {
            value += static_cast<long long>(NB) * S * m.hidden;
            block += static_cast<long long>(Run::kWiden ? NB * S : NB) * m.hidden;
            load();
        }
        __syncthreads();

        float acc[NT][4] = {};
#pragma unroll
        for (int i = 0; i < kRuns<F>; ++i) {
            if constexpr (kPlainBf16<F>) {
                add_run(w[i], &stage.lo[0][g][32 * i + 8 * q], Stage::kPitch, acc);
            } else {
                const std::int8_t* const lo[2] = {&stage.lo[0][g][32 * i + 8 * q],
                                                  &stage.lo[Stage::kPlanes - 1][g][32 * i + 8 * q]};
#pragma unroll
                for (int v = 0; v < Stage::kHalves; ++v) {
                    const unsigned on = Stage::kHalves == 1 || q / 2 == v ? ~0U : 0U;
                    float2 rows;
                    if constexpr (Tile) {
                        const int shift = 16 * (i & 1);
                        rows            = make_float2(half_word(sa4[i / 2] >> shift),
                                                      half_word(sb4[i / 2] >> shift));
                    } else {
                        rows = stage.row_scale[Stage::kHalves * i + v][warp][g];
                    }
                    add_chunk(w[i], rows, on, lo, Stage::kPitch, &stage.scale[i][2 * q], acc);
                }
                if constexpr (kHasMin<F>) {
                    const float2 low = stage.row_low[i][warp][g];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const float2 s =
                            *reinterpret_cast<const float2*>(&stage.sum[i][8 * nt + 2 * q]);
                        acc[nt][0] = fmaf(-low.x, s.x, acc[nt][0]);
                        acc[nt][1] = fmaf(-low.x, s.y, acc[nt][1]);
                        acc[nt][2] = fmaf(-low.y, s.x, acc[nt][2]);
                        acc[nt][3] = fmaf(-low.y, s.y, acc[nt][3]);
                    }
                }
            }
        }
        // Each lane leaves its two streams' part of the mean in the place of the first.
#pragma unroll
        for (int e = 0; e < 2 * NT; ++e) {
            float* v = &stage.x[8 * (e >> 1) + 2 * q + (e & 1)][sa * Stage::kStream + in];
            *v       = v[0] * (ga * sigmoid_approx(acc[e >> 1][e & 1])) +
                 v[2 * Stage::kStream] * (gb * sigmoid_approx(acc[e >> 1][2 + (e & 1)]));
        }
        __syncthreads();
        if (const int at = tid / (Channels / 4), four = tid % (Channels / 4); at < columns) {
            const float4 u = *reinterpret_cast<const float4*>(&stage.x[at][4 * four]);
            const float4 v =
                *reinterpret_cast<const float4*>(&stage.x[at][Stage::kStream + 4 * four]);
            const __nv_bfloat162 mean[2] = {
                __floats2bfloat162_rn((u.x + v.x) * (1.0F / S), (u.y + v.y) * (1.0F / S)),
                __floats2bfloat162_rn((u.z + v.z) * (1.0F / S), (u.w + v.w) * (1.0F / S))};
            *reinterpret_cast<uint2*>(m.mixed + static_cast<long long>(here + at) * m.hidden + c0 +
                                      4 * four) = *reinterpret_cast<const uint2*>(mean);
        }
        if (Tile || first >= end) { break; }
        __syncthreads();
    }
}

template <Fmt D, Fmt F, int NT, Qwen4HcEntry E, Kept K = Kept::Full>
void launch(Params a, int bands, cudaStream_t stream) {
    constexpr bool kHalfIn = K == Kept::Half;
    const int tokens = a.mix.tokens, hidden = a.mix.hidden;
    const int tiles = (tokens + 8 * NT - 1) / (8 * NT), slices = hidden / kSlice;
    const int groups = hidden / kChannels;
    using Down       = DownStage<D, 8 * NT>;
    using Up         = UpStage<F, 8 * NT>;
    const auto down  = [&](auto warps) {
        constexpr int W = decltype(warps)::value;
        static PerDevice<bool> raised;
        constexpr auto kernel = down_kernel<D, NT, E, W, false, kHalfIn>;
        allow_dynamic_smem(raised, kernel, sizeof(Down));
        CUDA_CHECK(
            pdl::launch_dependent({dim3(S * slices / a.slices, tiles, kWarps / W), dim3(32 * W),
                                   a.slices > 1 ? sizeof(Down) : offsetof(Down, total), stream},
                                  kernel, a));
    };
    bool paired = false;
    if constexpr (D == Fmt::Q8 && F == Fmt::Q8 && NT == 1 && E == Qwen4HcEntry::Combine &&
                  K == Kept::Full && !kEarly && NINFERNO_BUILD_ARCH >= 80) {
        if (bands >= 2 && tokens <= 8 && a.slices == 1 && a.splits() == 4 && a.mix.rows == L + S) {
            using Short = DownStage<D, 8, true>;
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(S * slices, 1, kWarps / 8), dim3(32 * 8), offsetof(Short, gamma), stream},
                down_kernel<D, NT, E, 8, true>, a));
            paired = true;
        }
    }
    if (!paired) {
        if constexpr (NT == 1) {
            if (bands == 4) { down(std::integral_constant<int, kWarps / 4>{}); }
        }
        if (bands == 2) { down(std::integral_constant<int, kWarps / 2>{}); }
        if (bands == 1) { down(std::integral_constant<int, kWarps>{}); }
    }
    constexpr bool q8 = D == Fmt::Q8 && F == Fmt::Q8 && NT == 1 && E == Qwen4HcEntry::Combine &&
                        K == Kept::Full && !kEarly && NINFERNO_BUILD_ARCH >= 80;
    const auto tile = [&] {
        if constexpr (q8) {
            if (tokens <= 8 && a.mix.up.blocks == kChunks && a.mix.up.row_stride == L &&
                reinterpret_cast<std::uintptr_t>(a.mix.up.scales) % 16 == 0) {
                return q8_tile(hidden, tokens, a.splits(), device_class().sms);
            }
        }
        return Q8Tile::Generic;
    }();
    const auto up = [&](auto reduces) {
        constexpr int Reduction = decltype(reduces)::value;
        if constexpr (q8 && Reduction != 0) {
            if (tile != Q8Tile::Generic) {
                const auto narrow = [&](auto warps) {
                    constexpr int W = decltype(warps)::value;
                    CUDA_CHECK(pdl::launch_dependent(
                        {dim3(hidden / (4 * W)), dim3(32 * W), offsetof(Up, row_scale), stream},
                        up_kernel<F, NT, E, Reduction, W>, a));
                };
                // Staging needs 128 threads. Reducing needs 128 a column.
                if constexpr (Reduction == 4) {
                    if (tokens > 2) { return narrow(std::integral_constant<int, 16>{}); }
                    if (tokens == 2) { return narrow(std::integral_constant<int, 8>{}); }
                }
                return narrow(std::integral_constant<int, 4>{});
            }
        }
        constexpr auto kernel = up_kernel<F, NT, E, decltype(reduces)::value, 0, K>;
        static PerDevice<bool> raised;
        allow_dynamic_smem(raised, kernel, sizeof(Up));
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(groups, (tiles + a.tiles - 1) / a.tiles), dim3(32 * kWarps), sizeof(Up), stream},
            kernel, a));
    };
    if constexpr (NT == 1 && kReducedColumns > 0) {
        if (tokens <= kReducedColumns && tile != Q8Tile::Separate) {
            // Without K-quant unpacking, Init and Plain spend more time on
            // this reduction with fixed splits. Keep those two layouts dynamic.
            if constexpr ((F != Fmt::Q8 && F != Fmt::Bf16) || E == Qwen4HcEntry::Combine ||
                          E == Qwen4HcEntry::Widen) {
                if (a.splits() == 4) return up(std::integral_constant<int, 4>{});
            }
            return up(std::integral_constant<int, 0>{});
        }
    }
    const auto reduce = a.splits() == 1   ? reduce_kernel<1, F>
                        : a.splits() == 4 ? reduce_kernel<4, F>
                                          : reduce_kernel<0, F>;
    CUDA_CHECK(pdl::launch_dependent({dim3(tokens), dim3(kReducers), 0, stream}, reduce, a));
    up(std::integral_constant<int, -1>{});
}

template <Fmt D, Fmt F, int NT>
void launch(const Params& a, int bands, cudaStream_t stream) {
    switch (a.mix.entry) {
    case Qwen4HcEntry::Combine:
        switch (a.mix.kept) {
        case Kept::Full:
            return launch<D, F, NT, Qwen4HcEntry::Combine>(a, bands, stream);
        case Kept::Narrowed:
            return launch<D, F, NT, Qwen4HcEntry::Combine, Kept::Narrowed>(a, bands, stream);
        case Kept::Half:
            return launch<D, F, NT, Qwen4HcEntry::Combine, Kept::Half>(a, bands, stream);
        }
    case Qwen4HcEntry::Init:
        return launch<D, F, NT, Qwen4HcEntry::Init>(a, bands, stream);
    case Qwen4HcEntry::Widen:
        return launch<D, F, NT, Qwen4HcEntry::Widen>(a, bands, stream);
    case Qwen4HcEntry::Plain:
        return launch<D, F, NT, Qwen4HcEntry::Plain>(a, bands, stream);
    }
}

// Whether a build has the tiles of a pair of formats: none without tensor cores (it never takes the
// form, int8_mix_takes), and of BF16 none where they do not take it.
template <Fmt D, Fmt F>
constexpr bool kBuilt = NINFERNO_BUILD_ARCH >= (kPlainBf16<D> || kPlainBf16<F> ? 80 : 75);

// The most columns a tile takes, in eights: four where its stages fit a block's shared memory, two
// in Turing's 64 KB.
template <Fmt D, Fmt F>
constexpr int most_eights() {
    if (!kBuilt<D, F>) { return 0; }
    const std::size_t stage = std::max(sizeof(DownStage<D, 32>), sizeof(UpStage<F, 32>));
    return stage <= kMaxSharedBytesPerBlock ? 4 : 2;
}

Cut cut_for(const Int8Mix& mix, int most_eights) {
    const CutCall call{.tokens            = mix.tokens,
                       .slices            = S * mix.hidden / kSlice,
                       .turn              = mix.hidden / kSlice % kTurn == 0 ? kTurn : 1,
                       .groups            = mix.hidden / kChannels,
                       .eights            = most_eights,
                       .four_bands_tokens = kQuarteredColumns,
                       .down_bytes   = static_cast<std::size_t>(mix.down.row_stride) * mix.rows,
                       .up_bytes     = static_cast<std::size_t>(mix.up.row_stride) * S * mix.hidden,
                       .column_bytes = mix.hidden * (S * (mix.kept == Kept::Half ? sizeof(__half)
                                                                                 : sizeof(float)) +
                                                     sizeof(*mix.block))};
    const DeviceClass& board = device_class();
    return cut_of(call, {.sms = board.sms, .l2_bytes = class_l2_bytes(board), .early = kEarly});
}

template <Fmt D, Fmt F>
void launch(Params a, cudaStream_t stream) {
    if constexpr (most_eights<D, F>() > 0) {
        const Cut cut = cut_for(a.mix, most_eights<D, F>());
        a.slices      = cut.slices;
        a.tiles       = cut.tiles;
        a.per_value   = 1.0F / static_cast<float>(a.mix.hidden);
        if (cut.eights == 1) { return launch<D, F, 1>(a, cut.bands, stream); }
        if (cut.eights == 2) { return launch<D, F, 2>(a, cut.bands, stream); }
        launch<D, F, most_eights<D, F>()>(a, cut.bands, stream);
    }
}



// The last trunk head only needs one column per prompt ending. The
// carried residual still feeds MTP and checkpoint consumers at every
// token. Gather the live inputs in extra blocks of its export.
struct TerminalRows {
    int col[8];
};
__global__ void hc_terminal_pack(const __half2* res, const __nv_bfloat162* block,
                                 const float* inject, __nv_bfloat162* out, int pairs,
                                 TerminalRows rows, __half* compact_res, __nv_bfloat16* compact_block,
                                 float* compact_inject) {
    constexpr int width=2048/2;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pairs) {
        const int rel=i-pairs, dst=rel/1280, src=rows.col[dst], offset=rel%1280;
        if(offset<1024)
            reinterpret_cast<uint4*>(compact_res)[1024*dst+offset]=
                reinterpret_cast<const uint4*>(res)[1024*src+offset];
        else{
            const int k=offset-1024;
            reinterpret_cast<uint4*>(compact_block)[256*dst+k]=
                reinterpret_cast<const uint4*>(block)[256*src+k];
            if(k<S)compact_inject[S*dst+k]=inject[S*src+k];
        }
        return;
    }
    constexpr float u=kQwen4HcHalfUnit;
    const int row=i/width;
    const float h=2.f*sigmoid_approx(inject[row]);
    const float2 b=__bfloat1622float2(block[(row/S)*width+i%width]);
    const float2 a=__half22float2(res[i]);
    const float2 r=__half22float2(__floats2half2_rn(fmaf(h,b.x,a.x*u)/u,fmaf(h,b.y,a.y*u)/u));
    out[i]=__floats2bfloat162_rn(r.x*u,r.y*u);
}

__global__ void hc_terminal_scatter(TerminalRows rows,const uint4* in,uint4* out){
    out[rows.col[blockIdx.x]*256+threadIdx.x]=in[blockIdx.x*256+threadIdx.x];
}

template <class Four>
__global__ void residual_bf16_kernel(const Four* in, __nv_bfloat162* out, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        float4 v;
        if constexpr (std::is_same_v<Four, float4>) {
            v = in[i];
        } else {
            constexpr float unit = ops::kQwen4HcHalfUnit;
            const uint2 two      = in[i];
            const float2 a       = __half22float2(*reinterpret_cast<const __half2*>(&two.x));
            const float2 b       = __half22float2(*reinterpret_cast<const __half2*>(&two.y));
            v                    = make_float4(a.x * unit, a.y * unit, b.x * unit, b.y * unit);
        }
        out[2 * i]     = __floats2bfloat162_rn(v.x, v.y);
        out[2 * i + 1] = __floats2bfloat162_rn(v.z, v.w);
    }
}


void stock(const Int8Mix& m, float* scratch, __nv_bfloat16* out, cudaStream_t s) {
 Params a{};a.mix=m;
 a.part=scratch;
 a.squares=scratch+16*m.rows*m.tokens;
 a.columns=(Column*)(a.squares+16*m.tokens);
 launch<Fmt::Q8,Fmt::Q8>(a,s);
 int q=2048*m.tokens;
 residual_bf16_kernel<uint2><<<std::min((q+255)/256,1024),256,0,s>>>((const uint2*)m.residual_out,(__nv_bfloat162*)out,q);
}

void selected(const Int8Mix& m,TerminalRows rows,int n,float* scratch,__nv_bfloat16* out,
              __half* saved,__nv_bfloat16* block,float* inject,__nv_bfloat16* mixed,cudaStream_t s) {
    const bool single=n==1;
    const int c=rows.col[0],pairs=4096*m.tokens;
    hc_terminal_pack<<<pairs/256+(single?0:n*5),256,0,s>>>(
        (const __half2*)m.residual,(const __nv_bfloat162*)m.block,m.inject,(__nv_bfloat162*)out,pairs,rows,saved,block,inject);
    Params a{};a.mix=m;
    a.mix.tokens=n;
    a.mix.residual=single?(const __half*)m.residual+c*8192:saved;
    a.mix.block=single?m.block+c*2048:block;
    a.mix.inject=single?m.inject+c*4:inject;
    a.mix.mixed=single?m.mixed+c*2048:mixed;
    a.part=scratch;
    a.squares=scratch+16*m.rows*n;
    a.columns=(Column*)(a.squares+16*n);
    launch<Fmt::Q8,Fmt::Q8>(a,s);
    if(!single)hc_terminal_scatter<<<n,256,0,s>>>(rows,(const uint4*)mixed,(uint4*)m.mixed);
}

} // namespace
}
#include "shared.h"
using namespace std;
#define CK(v) ok(v)
#define EQ(v,i) check(v,to_string(i))
namespace ninferno{
void cuda_check(cudaError_t v,const char* e,const char* f,int l){if(v!=cudaSuccess){fprintf(stderr,"%s %s:%d %s\n",e,f,l,cudaGetErrorString(v));exit(2);}}
int current_device_ordinal_or_none() noexcept {return 0;}
int current_device_ordinal(){return 0;}
const string* substituted_device_class_key() noexcept{return nullptr;}
const DeviceClass* substituted_device_class()noexcept{return nullptr;}
DeviceClass gpu;
const DeviceClass& current_device_class(){return gpu;}
size_t class_l2_bytes(const DeviceClass& d)noexcept{return d.l2_bytes;}
}
using namespace ninferno::ops::hc;
__global__ void oracle(const __half* r,const bf* block,const float* logits,bf* dst,int n){
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n)return;
 int h=i/2048,c=i%2048;
 float ex,v;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex):"f"(-1.4426950408889634F*logits[h]));
 asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(v):"f"(ex+1.f));
 float z=__fmaf_rn(2*v,__bfloat162float(block[h/4*2048+c]),16*__half2float(r[i]));
 dst[i]=__float2bfloat16_rn(__half2float(__float2half_rn(z/16))*16);
}
int main(int argc,char** argv){
 int seed=init(argc,argv); auto& rng=gen;
 cudaDeviceProp p{};CK(cudaGetDeviceProperties(&p,0));ninferno::gpu.sms=p.multiProcessorCount;ninferno::gpu.l2_bytes=p.l2CacheSize;
 FILE* f=fopen("head.bin","rb");EQ(f!=nullptr,0);
 vector<unsigned char> dc(2097152),uc(2097152),dsc(131072),usc(131072);vector<float> gc(8192);
 auto get=[&](auto& w,auto& sc){
   for(int i=0;i<65536;i++){
    EQ(fread(sc.data()+i*2,2,1,f)==1,i);EQ(fread(w.data()+i*32,32,1,f)==1,i);
   }
   
 };
 get(dc,dsc);EQ(fread(gc.data(),4,8192,f)==8192,0);
 for(auto&v:gc)v+=1.f;get(uc,usc);fclose(f);Buf<unsigned char>d(dc),u(uc),ds(dsc),us(usc);Buf<float>gamma(gc);

    puts("tokens,readers,target,mode,before_us,after_us,ratio,samples");
    for(int t:{64,128,255,511,512,513,701,768,1024,1535,2048,3072,4095,4096}) {
        int n=t*8192;
        vector<__half>r0(n);
        vector<float>j0(t*4);
        vector<bf>x0(t*2048);
        for(auto&v:r0)v=__float2half_rn((int(rng()%2049)-1024)/2048.f);
        for(auto&v:j0)v=(int(rng()%1025)-512)/42.f;
        for(auto&v:x0)v=__float2bfloat16_rn((int(rng()%2049)-1024)/512.f);
        Buf<__half>r(r0),z(n),saved(8*8192);
        Buf<float>j(j0),inject(8*4),scratch(16*t*257+t*1024);
        Buf<bf>x(x0),dst(n+16),ref(n),mix(t*2048+16),block(8*2048),mixed(8*2048);
        Int8Mix m{};
        m.down={d.p,nullptr,ds.p,8192,256};m.up={u.p,nullptr,us.p,256,8};
        m.rows=256;m.hidden=2048;m.tokens=t;m.eps=1e-6f;m.kept=Kept::Half;
        m.residual=r.p;m.block=x.p;m.inject=j.p;m.gamma=gamma.p;m.residual_out=z.p;m.mixed=mix.p;
        oracle<<<n/256,256>>>(r.p,x.p,j.p,ref.p,n);
        auto left=[&](cudaStream_t s){stock(m,scratch.p,dst.p,s);};
        left(nullptr);ok(cudaGetLastError());ok(cudaDeviceSynchronize());
        auto carry=ref.get(),past=dst.get(),all=mix.get();
        check(!memcmp(carry.data(),past.data(),n*2),"stock carry");
        for(int readers=1;readers<=8;++readers){
            TerminalRows rows{};
            vector<bool>wanted(t);
            for(int i=0;i<readers;++i){
                int lo=t*i/readers,hi=t*(i+1)/readers;
                int col=lo+rng()%(hi-lo);
                if(i==readers-1&&(readers%2||t%2==0))col=t-1;
                if(i==0&&readers>1&&t%2)col=0;
                wanted[col]=true;rows.col[i]=col;
            }
            auto right=[&](cudaStream_t s){selected(m,rows,readers,scratch.p,dst.p,saved.p,block.p,inject.p,mixed.p,s);};
            ok(cudaMemset(dst.p,0x55,dst.n*2));ok(cudaMemset(mix.p,0x55,mix.n*2));
            ok(cudaMemset(z.p,0x55,z.n*2));ok(cudaMemset(scratch.p,0x55,scratch.n*4));
            right(nullptr);ok(cudaGetLastError());ok(cudaDeviceSynchronize());
            string info=to_string(t)+","+to_string(readers)+","+to_string(t>=512);
            auto now=dst.get(),got=mix.get();
            check(!memcmp(now.data(),carry.data(),n*2),"carry "+info);
            for(int k=n;k<n+16;++k)check(((unsigned short*)now.data())[k]==0x5555,"guard");
            for(int i=0;i<t;++i){
                if(wanted[i])check(!memcmp(got.data()+i*2048,all.data()+i*2048,4096),"mix "+info);
                else for(int k=0;k<2048;++k)if(((unsigned short*)got.data())[i*2048+k]!=0x5555)throw runtime_error("inactive "+info);
            }
            for(int i=t*2048;i<t*2048+16;++i)check(((unsigned short*)got.data())[i]==0x5555,"mix guard");
            bench(left,right,info,1);
        }
    }
}
