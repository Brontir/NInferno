// The grouped wide tile: a prompt's experts in FP16, sums too (generic_wide.cuh's arithmetic), on
// the jobs the plan wrote. Each token's activation is prepared once, below a power of two of its
// own, and a job gathers its tokens from that copy.
#include "core/pdl.cuh"
#include "core/per_device.h"
#include "ops/generic/generic_wide_call.cuh"
#include "ops/moe/moe_gemm.cuh"

#include <type_traits>

namespace ninferno::ops::detail::moe {

namespace wide = generic::wide;

namespace {

// A token's row of the copy, FP16 [superblock][pair of K steps][lane column c][8 values]: four
// lanes read 64 bytes that lie together, and a load brings two steps.
inline constexpr int kPairBytes = 64;
inline constexpr int kPairs     = 8; // of a superblock

inline constexpr int kKeptBytes = generic::wide_sum_chunks(64) * 16 * generic::kWideThreads;
// A codec's table lies where the dense tile has it (wide::Grid), and the sums behind it.
template <class C>
inline constexpr int kKeptAt = C::kTable > 0 ? generic::kWideOutputBytes + C::kTable : 0;

inline constexpr int kPrepareWarps = 4; // of a CTA, a token each

// Q4_K in fragment order: a superblock's 16 bytes of head as published, then each half's 64 bytes
// of nibbles as four chunks of 16, the q-th of bytes 16i + 4q .. + 3 (i = 0 .. 3). A lane has two
// chunks of one half, so that it needs the scales of four blocks.
struct Q4KFrag : wide::Q45K<4> {
    using Base = wide::Q45K<4>;

    struct Scales {
        Base::Scales of[2]; // of the half's blocks 0 and 1, 2 and 3
    };

    using Run = uint2;

    // Of a step, by its run's place: the half's two pairs of blocks in turn, then the second chunk.
    __host__ __device__ static constexpr int value(int c, int step) {
        const int u = step >> 2;
        return 128 * (c >> 1) + 64 * (u & 1) + 32 * ((step >> 1) & 1) + 16 * (step & 1) +
               8 * (c & 1) + 4 * (u >> 1);
    }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        const int half = c & 2;
        return {{Base::scales(half, h, by), Base::scales(half + 1, h, by)}};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return wide::plane_load<uint2>(a.codes, block, kBytes,
                                       16 + 32 * c + 16 * (u >> 1) + 8 * (u & 1));
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned low          = (step & 1) != 0 ? r.y : r.x;
        const unsigned* const block = s.of[u & 1].block;
        if (step < 2) {
            wide::scaled_rest<8>(low & 0x0f0f0f0fU, block[0], out);
        } else {
            wide::scaled_rest<128>(low & 0xf0f0f0f0U, block[1], out);
        }
    }
};

#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89
// Two runs of a chunk are 16 bytes in a row, which one load reads; the second run keeps its half.
struct Q4KPaired : Q4KFrag {
    using Run = uint4;

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& before) {
        if ((u & 1) != 0) return before;
        return wide::plane_load<uint4>(a.codes, block, kBytes, 16 + 32 * c + 16 * (u >> 1));
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        Q4KFrag::weights((u & 1) != 0 ? make_uint2(r.z, r.w) : make_uint2(r.x, r.y), s, u, step,
                         out);
    }
};
#endif

// The same values of K a step from a block as ggml stores it, so that a bank gives the same bytes
// in either layout: a run's two words lie 16 bytes apart.
struct Q4KPublished : Q4KFrag {
    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        const int at = 16 + 64 * (c >> 1) + 32 * (u & 1) + 8 * (c & 1) + 4 * (u >> 1);
        return make_uint2(wide::plane_load<unsigned>(a.codes, block, kBytes, at),
                          wide::plane_load<unsigned>(a.codes, block, kBytes, at + 16));
    }
};

// IQ3_XXS in fragment order: of each half's 32 indices, four values each, the q-th chunk of eight
// bytes has indices 4j + q. A lane keeps the dense codec's two blocks; a run is four indices of one
// chunk, 16 values apart.
struct Iq3XxsFrag : wide::Iq3Xxs {
    __host__ __device__ static constexpr int value(int c, int step) {
        return 64 * c + 16 * (step & 3) + 4 * (step >> 2);
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return wide::plane_load<unsigned>(a.codes, block, 64, 32 * (c >> 1) + 8 * u + 4 * (c & 1));
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned at = (step == 0 ? r << 3 : r >> (8 * step - 3)) & 0x7f8U;
        signed_weights(at, sign_pairs(s.signs[step >> 1] >> (16 * (step & 1))),
                       wide::both(s.pair, step >= 2), u, out);
    }
};

struct Iq3XxsPublished : Iq3XxsFrag {
    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        const uint4 v       = wide::plane_load<uint4>(a.codes, block, 64, 16 * c);
        const unsigned pick = 0x0040U + 0x0011U * u;
        return __byte_perm(__byte_perm(v.x, v.y, pick), __byte_perm(v.z, v.w, pick), 0x5410U);
    }
};

// IQ2_S in fragment order: of each half's 16 indices first the eight even ones and their signs,
// then the odd ones (core/ggml_frag.h). A lane keeps the dense codec's two blocks: four even
// indices and their signs for two runs, then the four odd ones.
struct Iq2SFrag : wide::Iq2S {
    // The index of a step among those of its two runs.
    __host__ __device__ static constexpr int index_of(int u, int step) {
        return 2 * (u & 1) + (step >> 1);
    }

    __host__ __device__ static constexpr int value(int c, int step) {
        const int u = step >> 2;
        return 64 * c + 16 * index_of(u, step & 3) + 8 * (u >> 1) + 4 * (step & 1);
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& before) {
        if ((u & 1) != 0) return before;
        const int at = 32 * (c >> 1) + 16 * (u >> 1) + 4 * (c & 1);
        return {wide::plane_load<unsigned>(a.codes, block, 72, at),
                wide::plane_load<unsigned>(a.codes, block, 72, at + 8)};
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const int i = index_of(u, step);
        const unsigned index =
            ((r.low >> (8 * i)) & 255U) | (((s.more >> (2 * (2 * i + (u >> 1)))) & 3U) << 8);
        signed_weights(16U * index + 8U * (step & 1), sign_pairs((r.signs >> (8 * i)) & 255U),
                       scale_of(s, i), step & 1, out);
    }
};

// The same values of K a step from a bank as published, so that either layout gives the same bytes.
struct Iq2SPublished : Iq2SFrag {
    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& before) {
        if ((u & 1) != 0) return before;
        const auto every_other = [&](int at) {
            const uint2 v = wide::plane_load<uint2>(a.codes, block, 72, at + 8 * c);
            return __byte_perm(v.x, v.y, u == 0 ? 0x6420U : 0x7531U);
        };
        return {every_other(0), every_other(32)};
    }
};

// NVFP4's head with the row's factor as the tile keeps it: one over a divisor, a call of the
// compiler's that saves every register of the loop around it, is asked for before the loop.
template <class C>
__device__ __forceinline__ typename C::Head head_of(const generic::GemmArgs& w, int c,
                                                    unsigned block, float unit) {
    if constexpr (C::kRowNumbers) {
        const int have        = C::quarters(w, block);
        const int at          = 4 * (static_cast<int>(C::quarter_of(block)) + (c < have ? c : 0));
        const unsigned scales = *reinterpret_cast<const unsigned*>(
            w.scales + generic::nvfp4_scale_offset(w, static_cast<int>(C::row_of(block)), at));
        return {c < have ? scales : 0U, unit};
    } else {
        return C::head(w, c, block);
    }
}

// The first of the four values of K that a lane's column multiplies at a step.
template <class C>
__host__ __device__ constexpr int value_of(int c, int step) {
    if constexpr (requires { C::value(c, step); }) {
        return C::value(c, step);
    } else {
        static_assert(C::kOrder != generic::WideOrder::Pairs);
        return generic::wide_value(C::kOrder, c, step);
    }
}

// The copy may take the place of x: a token's row waits in shared memory (prepare_bytes) between
// its reading and its writing.
template <class C>
__global__ void __launch_bounds__(32 * kPrepareWarps)
    moe_wide_prepare(const __nv_bfloat16* x, int ldx, int k, int tokens, std::uint8_t* values,
                     float* scales) {
    const int warp = threadIdx.x >> 5, token = blockIdx.x * kPrepareWarps + warp;
    if (token >= tokens) return;
    const int lane   = threadIdx.x & 31;
    const int padded = generic::wide_superblocks(k) * generic::kWideStageK;
    const auto* from = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(token) * ldx);
    auto* const row  = wide::wide_smem + warp * padded * 2;
    float most       = 0.0F;
    for (int i = lane; i < padded / 8; i += 32) {
        const uint4 v                    = i < k / 8 ? from[i] : make_uint4(0U, 0U, 0U, 0U);
        reinterpret_cast<uint4*>(row)[i] = v;
        const unsigned pairs[4]          = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            most = fmaxf(most, fmaxf(fabsf(wide::first_value(pairs[j])),
                                     fabsf(wide::second_value(pairs[j]))));
        }
    }
    most = __uint_as_float(__reduce_max_sync(0xffffffffU, __float_as_uint(most)));
    __syncwarp();
    const float half  = 0.5F * generic::wide_activation_bound(padded);
    const float power = wide::power_below(fmaxf(most, wide::kLeast));
    const float by    = half * wide::inverse_power(power);
    if (lane == 0) scales[token] = power * wide::inverse_power(half);
    auto* const to =
        reinterpret_cast<uint4*>(values + static_cast<std::size_t>(token) * padded * 2);
    // Lane 4p + c: pair p of column c.
    const int p = lane >> 2, c = lane & 3;
    const int first = value_of<C>(c, 2 * p), second = value_of<C>(c, 2 * p + 1);
    for (int s = 0; s < padded / generic::kWideStageK; ++s) {
        const auto four = [&](int value) {
            const uint2 v =
                *reinterpret_cast<const uint2*>(row + 2 * (generic::kWideStageK * s + value));
            return make_uint2(
                wide::two_halves(wide::first_value(v.x) * by, wide::second_value(v.x) * by),
                wide::two_halves(wide::first_value(v.y) * by, wide::second_value(v.y) * by));
        };
        const uint2 one = four(first), two = four(second);
        to[32 * s + lane] = make_uint4(one.x, one.y, two.x, two.y);
    }
}

// Value pairs are either adjacent quartets, or the two quartets a
// partner lane would need from each of our aligned eight-value words.
template <class C>
constexpr int quartet_distance() {
    const auto offset = [](int lane, int side) {
        return value_of<C>(lane & 3, 2 * (lane >> 2) + side);
    };
    for (int mask : {0, 8, 16}) {
        bool valid = true;
        for (int i = 0; i < 32; ++i) {
            const int a = offset(i, 0), b = offset(i, 1);
            if (mask == 0) {
                valid &= b == a + 4 && (a & 7) == 0;
            } else {
                valid &= offset(i ^ mask, 0) == (a ^ 4) && offset(i ^ mask, 1) == (b ^ 4) &&
                         (a & 7) == (b & 7);
            }
        }
        if (valid) return mask;
    }
    return -1;
}

template <class C>
inline constexpr int kQuarterShift = quartet_distance<C>();

template <class C, bool Direct>
__global__ void prepare_superblocks(const __nv_bfloat16* x, int ldx, int k, std::uint8_t* values,
                                    float* scales) {
    constexpr int partner = kQuarterShift<C>;
    static_assert(partner >= 0);
    constexpr int block = generic::kWideStageK;
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int steps  = blockDim.x / 32;
    const int first  = value_of<C>(lane & 3, 2 * (lane >> 2));
    const int second = value_of<C>(lane & 3, 2 * (lane >> 2) + 1);
    const auto* from = x + static_cast<std::int64_t>(row) * ldx + block * warp;
    const int live   = k - block * warp;
    uint4 v;
    if constexpr (Direct && partner != 0) {
        const auto read = [&](int pos) {
            return pos < live ? *reinterpret_cast<const uint2*>(from + pos) : make_uint2(0, 0);
        };
        const uint2 a = read(first), b = read(second);
        v = make_uint4(a.x, a.y, b.x, b.y);
    } else {
        const int at = (first & 4) ? second - 4 : first;
        v = at < live ? *reinterpret_cast<const uint4*>(from + at) : make_uint4(0, 0, 0, 0);
    }
    const unsigned words[] = {v.x, v.y, v.z, v.w};
    float most             = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        most = fmaxf(
            most, fmaxf(fabsf(wide::first_value(words[i])), fabsf(wide::second_value(words[i]))));
    }
    __shared__ unsigned peaks[kMoeWideMostK / block];
    const unsigned here = __reduce_max_sync(0xffffffffU, __float_as_uint(most));
    if (lane == 0) peaks[warp] = here;
    // The destination may be the source. Finish all reads before any store.
    __syncthreads();
    const unsigned peak = __reduce_max_sync(0xffffffffU, lane < steps ? peaks[lane] : 0U);
    const float power   = wide::power_below(fmaxf(__uint_as_float(peak), wide::kLeast));
    // The bound halves once for every doubling of the padded width.
    const int shift      = 32 - __clz(steps - 1);
    constexpr float base = 0.5F * generic::wide_activation_bound(block);
    const float half     = __uint_as_float(__float_as_uint(base) - (shift << 23));
    const float by       = half * wide::inverse_power(power);
    if (threadIdx.x == 0) scales[row] = power * wide::inverse_power(half);
    const auto pair = [&](unsigned a) {
        return wide::two_halves(wide::first_value(a) * by, wide::second_value(a) * by);
    };
    uint4 r = make_uint4(pair(v.x), pair(v.y), pair(v.z), pair(v.w));
    if constexpr (partner != 0 && !Direct) {
        const bool hi     = (first & 4) != 0;
        const unsigned lo = __shfl_xor_sync(0xffffffffU, hi ? r.x : r.z, partner);
        const unsigned up = __shfl_xor_sync(0xffffffffU, hi ? r.y : r.w, partner);
        r                 = hi ? make_uint4(lo, up, r.z, r.w) : make_uint4(r.x, r.y, lo, up);
    }
    const auto index = static_cast<std::size_t>(row) * blockDim.x + threadIdx.x;
    reinterpret_cast<uint4*>(values)[index] = r;
}

} }
