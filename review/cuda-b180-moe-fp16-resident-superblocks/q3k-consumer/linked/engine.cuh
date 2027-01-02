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

// One warp per 256 inputs keeps eight values per lane across the token's peak.
// The four values of a step are contiguous. Adjacent steps in a pair can share a load.
template <class C>
constexpr bool adjacent_quartets() {
    for (int c = 0; c < 4; ++c) {
        for (int step = 0; step < 16; step += 2) {
            const int a = value_of<C>(c, step);
            if ((a & 7) != 0 || value_of<C>(c, step + 1) != a + 4) return false;
        }
    }
    return true;
}

template <class C>
inline constexpr bool kAdjacentQuartets = adjacent_quartets<C>();

template <class C>
__global__ void prepare_superblocks(const __nv_bfloat16* x, int ldx, int k, std::uint8_t* values,
                                    float* scales) {
    static_assert(kMoeWideMostK <= 32 * generic::kWideStageK);
    constexpr int block = generic::kWideStageK;
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int steps  = blockDim.x / 32;
    const int first  = value_of<C>(lane & 3, 2 * (lane >> 2));
    const int second = value_of<C>(lane & 3, 2 * (lane >> 2) + 1);
    const auto* from = x + static_cast<std::int64_t>(row) * ldx + block * warp;
    const int live   = k - block * warp;
    uint4 v;
    if constexpr (!kAdjacentQuartets<C>) {
        const auto read = [&](int pos) {
            return pos < live ? *reinterpret_cast<const uint2*>(from + pos) : make_uint2(0, 0);
        };
        const uint2 a = read(first), b = read(second);
        v = make_uint4(a.x, a.y, b.x, b.y);
    } else {
        v = first < live ? *reinterpret_cast<const uint4*>(from + first) : make_uint4(0, 0, 0, 0);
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
    const uint4 r    = make_uint4(pair(v.x), pair(v.y), pair(v.z), pair(v.w));
    const auto index = static_cast<std::size_t>(row) * blockDim.x + threadIdx.x;
    reinterpret_cast<uint4*>(values)[index] = r;
}

// At eight superblocks the four-row staging buffer reaches 16 KiB. Keep that copy
// for shorter rows and streaming transfers. Budget the input and output, one
// float scale per token and one activation buffer of cache headroom.
bool use_superblock_pack(int steps, int tokens, std::size_t cache) {
    const std::size_t row = steps * generic::kWideStageK * sizeof(__nv_bfloat16);
    return steps >= 8 && static_cast<std::size_t>(tokens) * (3 * row + sizeof(float)) <= cache;
}

// The token whose copy a slot multiplies.
__device__ __forceinline__ int copy_of(const GemmArgs& a, int slot) {
    return a.packed_token != nullptr ? a.packed_token[slot] : slot;
}

// The end of a CTA: a lane's sums of its tokens and rows to their place, through `kept`, its place
// in shared memory. output_row(f, i): the row of the lane's rows f, i.
template <Stage S, int Eights, class Row>
__device__ __forceinline__ void store_rows(const GemmArgs& a, const wide::Sums<Eights>& sum,
                                           uint4* kept, const float* token_scales, int col0,
                                           int count, const Row& output_row) {
    const int c     = threadIdx.x & 3;
    const auto cell = [&](int slot, int row) {
        return static_cast<__nv_bfloat16*>(a.out_bf16) + static_cast<std::int64_t>(slot) * a.ldo +
               row;
    };
    if constexpr (S == Stage::Down) {
#pragma unroll
        for (int n = 0; n < Eights; ++n) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int column = 8 * n + 2 * c + t;
                if (column >= count) continue;
                const float by = token_scales[copy_of(a, col0 + column)];
#pragma unroll
                for (int f = 0; f < wide::kSixteens; ++f) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        if (output_row(f, i) >= a.rows) continue;
                        const float2 two = __half22float2(wide::half2_of(sum.at[f][n][i]));
                        *cell(col0 + column, output_row(f, i)) =
                            __float2bfloat16_rn((t == 0 ? two.x : two.y) * sum.unit[f][i] * by);
                    }
                }
            }
        }
        return;
    }
    // The activation, a turn of a loop for a pair of tokens by the lane's two rows of a sixteen.
    // With every output spelt out the code left the SM's cache at each CTA's end: a gate and up of
    // NVFP4 took 18 % longer (RTX 3090, 2,048 by 2,048 values).
    wide::store_part(sum, kept);
    const auto word = [&](int at, int i) {
        return reinterpret_cast<const unsigned*>(kept + at * generic::kWideThreads)[i];
    };
#pragma unroll 1
    for (int v = 0; v < Eights * wide::kSixteens; ++v) {
        const int n = v / wide::kSixteens, f = v % wide::kSixteens, column = 8 * n + 2 * c;
        if (column >= count) break;
        if (output_row(f, 0) >= a.rows) continue;
        float value[2][2]; // of row i, token t
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float unit = __uint_as_float(word(Eights, 2 * f + i));
            const float2 two = __half22float2(wide::half2_of(word(n, 2 * f + i)));
            value[i][0]      = two.x * unit;
            value[i][1]      = two.y * unit;
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            if (column + t >= count) break;
            const int slot  = col0 + column + t;
            const float by  = token_scales[copy_of(a, slot)];
            const float one = value[0][t] * by, other = value[1][t] * by;
            if constexpr (S == Stage::Half) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    auto* const to = cell(slot, output_row(f, i));
                    if (output_row(f, i) < a.rows) *to = moe_half(a, i == 0 ? one : other, to);
                }
                continue;
            }
            if constexpr (S == Stage::GateUp) {
                *cell(slot, output_row(f, 0)) = __float2bfloat16_rn(moe_activation(a, one, other));
            } else {
                *cell(slot, output_row(f, 0)) = __float2bfloat16_rn(moe_up_activation(a, one));
                if (output_row(f, 1) < a.rows) {
                    *cell(slot, output_row(f, 1)) =
                        __float2bfloat16_rn(moe_up_activation(a, other));
                }
            }
        }
    }
}

// A job's tokens (at most 8 * Eights) by 256 rows of the grid: of GateUp eight of the gate, then
// the same eight of the up.
template <class C, Stage S, int Eights>
__device__ __forceinline__ void wide_tile(const GemmArgs& a, const generic::GemmArgs& w,
                                          int first_row, const std::uint8_t* values,
                                          const float* token_scales, int col0, int count) {
    constexpr int kSixteens  = wide::kSixteens;
    constexpr unsigned kStep = C::kShort ? 4U : 1U;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane >> 2, c = lane & 3;
    const int superblocks = generic::wide_superblocks(w.k);
    const int local0 =
        static_cast<int>(blockIdx.x) * generic::kWideRows + warp * generic::kWideWarpRows;
    constexpr bool kGated = S == Stage::GateUp;
    // The output row of the lane's rows f, i.
    const auto output_row = [&](int f, int i) {
        return kGated ? local0 / 2 + 8 * f + q : local0 + 16 * f + 8 * i + q;
    };
    const auto weight_row = [&](int f, int i) {
        return first_row + min(output_row(f, i), a.rows - 1) * a.row_step +
               (kGated && i == 1 ? a.up_offset : 0);
    };
    // A codec's number of a row's first superblock, a row.
    unsigned row_blocks = static_cast<unsigned>(superblocks);
    if constexpr (C::kRowNumbers) row_blocks = C::kNumbers;
    // Where the lane's token of each eight lies in the copy, in pairs of steps.
    unsigned at[Eights];
#pragma unroll
    for (int n = 0; n < Eights; ++n) {
        const int token = copy_of(a, col0 + min(8 * n + q, count - 1));
        at[n] = static_cast<unsigned>(token) * static_cast<unsigned>(superblocks * kPairs);
    }
    typename C::Head head[kSixteens][2];
    typename C::Scales scales[kSixteens][2];
    typename C::Run runs[2][kSixteens][2];
    unsigned block[kSixteens][2];
    float unit[kSixteens][2]; // of NVFP4's rows
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            block[f][i] = static_cast<unsigned>(weight_row(f, i)) * row_blocks;
            if constexpr (C::kShort) {
                if (superblocks == 1) block[f][i] |= C::kTail;
            }
            unit[f][i] =
                C::kRowNumbers ? generic::Nvfp4Decoder::row_scale(w, weight_row(f, i)) : 1.0F;
            head[f][i]    = head_of<C>(w, c, block[f][i], unit[f][i]);
            runs[0][f][i] = C::run(w, c, block[f][i], 0, {});
        }
    }
    uint4 x[4][Eights]; // of the pairs of steps of two runs
    const std::uint8_t* from = values + c * 16;
    // A superblock's runs lie in a line or two, so that memory is asked once in a superblock's time
    // and idles for the rest of it. A gate/up of few slots waits for its weights, and where the
    // superblock is large it asks for the next one's codes early on sm_89; nobody reads the word
    // that comes. 12 to 13 % less time at 32 tokens there in Q4_K and IQ3_S (RTX 4070 Ti SUPER). It
    // costs 5 % with 64 slots, 15 % in Q5_K, 6 to 10 % in the formats of 64 to 96 bytes, and in
    // Q4_K half the time again on sm_86 (RTX 3090).
    const auto touch = [&]([[maybe_unused]] int f, [[maybe_unused]] int i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
        constexpr bool kQ4 = std::is_base_of_v<wide::Q45K<4>, C>;
        if constexpr ((kQ4 || std::is_same_v<wide::Iq3S, C>) && S != Stage::Down && Eights == 4) {
            (void)*reinterpret_cast<const volatile unsigned*>(
                static_cast<const std::uint8_t*>(w.codes) + (block[f][i] + 1) * C::kPlanes.codes +
                (kQ4 ? 16 : 0) + 32 * c);
        }
#endif
    };
    // Pair `pair` of a superblock whose row begins `skip` bytes on.
    const auto ask = [&](int pair, int n, int skip) {
        x[pair & 3][n] = *reinterpret_cast<const uint4*>(
            from + skip + static_cast<std::size_t>(at[n]) * kPairBytes + pair * kPairBytes);
    };
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int n = 0; n < Eights; ++n) ask(pair, n, 0);
    }
    wide::Sums<Eights> sum = {};
    auto* const kept       = reinterpret_cast<uint4*>(wide::wide_smem + kKeptAt<C>) + threadIdx.x;
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sum.unit[f][i] = wide::unit_of<C>(head[f][i]);
            scales[f][i]   = C::scales(c, head[f][i], wide::inverse_power(sum.unit[f][i]));
        }
    }
#pragma unroll 1
    for (int s = 0;; ++s) {
        const bool last = s + 1 == superblocks;
        unsigned ahead  = last ? 0U : kStep;
        if constexpr (C::kShort) {
            if (s + 2 == superblocks) ahead += C::kTail;
        }
        const int onward = last ? 0 : kPairs * kPairBytes;
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r          = u & 1;
            const auto ask_codes = [&](int f, int i) {
                const unsigned of = block[f][i] + (u == 3 ? ahead : 0U);
                runs[1 - r][f][i] = C::run(w, c, of, (u + 1) & 3, runs[r][f][i]);
            };
#pragma unroll
            for (int step = 0; step < 4; ++step) {
#pragma unroll
                for (int f = 0; f < kSixteens; ++f) {
                    unsigned words[4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        unsigned two[2];
                        C::weights(runs[r][f][i], scales[f][i], u, step, two);
                        words[i]     = two[0];
                        words[i + 2] = two[1];
                    }
                    // The compiler takes no load across it.
                    __syncwarp();
#pragma unroll
                    for (int n = 0; n < Eights; ++n) {
                        const uint4 v = x[(2 * r + (step >> 1)) & 3][n];
                        wide::multiply(sum.at[f][n], words,
                                       (step & 1) == 0 ? make_uint2(v.x, v.y)
                                                       : make_uint2(v.z, v.w));
                        constexpr int kEvery = Eights == 8 ? 2 : 1;
                        const int mma        = (step * kSixteens + f) * Eights + n;
                        const int k = mma / kEvery, of_values = k - 4;
                        if (mma == 2 && u == 2) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                head[i / 2][i % 2] = head_of<C>(w, c, block[i / 2][i % 2] + ahead,
                                                                unit[i / 2][i % 2]);
                            }
                        }
                        if (mma == 1 && u == 0 && !last) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) touch(i / 2, i % 2);
                        }
                        if (mma % kEvery + 1 != kEvery) continue;
                        if (of_values < 0) {
                            ask_codes(k / 2, k % 2);
                        } else if (of_values < 2 * Eights) {
                            // The next run's pairs, the two halves of a line. Past the last
                            // superblock nobody uses them: they come from this one.
                            ask(2 * ((u + 1) & 3) + of_values % 2, of_values / 2,
                                u == 3 ? onward : 0);
                        }
                    }
                }
            }
        }
        from += kPairs * kPairBytes;
        if (s > 0) {
            wide::Sums<Eights> before;
            wide::load_part(before, kept);
            wide::add_part(sum, before);
        }
        if (last) break;
        wide::store_part(sum, kept);
#pragma unroll
        for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
            for (int n = 0; n < Eights; ++n) sum.at[f][n][0] = sum.at[f][n][1] = 0U;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                block[f][i] += ahead;
                sum.unit[f][i] = wide::unit_of<C>(head[f][i]);
                scales[f][i]   = C::scales(c, head[f][i], wide::inverse_power(sum.unit[f][i]));
            }
        }
    }
    store_rows<S>(a, sum, kept, token_scales, col0, count, output_row);
}

// Whether narrow_tile asks for a superblock of the format at once and not run by run. The runs of
// these two share sectors, and between two of them L1 has lost the line: IQ2_S took 481 us run by
// run and 371 at once (RTX 4070 Ti SUPER, 135 tokens). The loads of the others at once hold up the
// reads of shared memory and the products: 1,152 and 1,018 us in NVFP4 (RTX 3060).
// The gate and up of IQ3_S on RTX 50 want it too (RTX 5090, 32 tokens: 134 and 104 us).
template <class C, Stage S>
inline constexpr bool kAtOnce =
    std::is_same_v<C, Iq2SFrag> || std::is_same_v<C, Iq2SPublished> ||
    std::is_same_v<C, wide::Iq2Xs> ||
    (std::is_same_v<C, wide::Iq3S> && S != Stage::Down && NINFERNO_BUILD_ARCH >= 120);

// wide_tile for a job of one or two eights. A run's products are so few that the next one's weights
// are late if the run asks for them: here it asks for the same run of the next superblock. The sums
// of the superblocks before stay in registers. One CTA fills an SM here too: with several, the
// superblocks on their way want more lines than L1 has.
template <class C, Stage S, int Eights>
__device__ __forceinline__ void narrow_tile(const GemmArgs& a, const generic::GemmArgs& w,
                                            int first_row, const std::uint8_t* values,
                                            const float* token_scales, int col0, int count) {
    constexpr int kSixteens = wide::kSixteens;
    constexpr bool kGated   = S == Stage::GateUp;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane >> 2, c = lane & 3;
    const int superblocks = generic::wide_superblocks(w.k);
    const int local0 =
        static_cast<int>(blockIdx.x) * generic::kWideRows + warp * generic::kWideWarpRows;
    // As in wide_tile.
    const auto output_row = [&](int f, int i) {
        return kGated ? local0 / 2 + 8 * f + q : local0 + 16 * f + 8 * i + q;
    };
    const auto weight_row = [&](int f, int i) {
        return first_row + min(output_row(f, i), a.rows - 1) * a.row_step +
               (kGated && i == 1 ? a.up_offset : 0);
    };
    unsigned row_blocks = static_cast<unsigned>(superblocks);
    if constexpr (C::kRowNumbers) row_blocks = C::kNumbers;
    unsigned at[Eights];
#pragma unroll
    for (int n = 0; n < Eights; ++n) {
        const int token = copy_of(a, col0 + min(8 * n + q, count - 1));
        at[n] = static_cast<unsigned>(token) * static_cast<unsigned>(superblocks * kPairs);
    }
    float unit[kSixteens][2]; // of NVFP4's rows
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            unit[f][i] =
                C::kRowNumbers ? generic::Nvfp4Decoder::row_scale(w, weight_row(f, i)) : 1.0F;
        }
    }

    struct Superblock {
        typename C::Head head[kSixteens][2];
        typename C::Run run[kSixteens][2][4];
    };

    const auto block_of = [&](int s, int f, int i) {
        unsigned block = static_cast<unsigned>(weight_row(f, i)) * row_blocks +
                         static_cast<unsigned>(s) * (C::kShort ? 4U : 1U);
        if constexpr (C::kShort) {
            if (s + 1 == superblocks) block |= C::kTail;
        }
        return block;
    };
    const auto ask_head = [&](int s, Superblock& of, int f, int i) {
        of.head[f][i] = head_of<C>(w, c, block_of(s, f, i), unit[f][i]);
    };
    const auto ask_run = [&](int s, Superblock& of, int u, int f, int i) {
        of.run[f][i][u] =
            C::run(w, c, block_of(s, f, i), u, u > 0 ? of.run[f][i][u - 1] : typename C::Run{});
    };
    uint4 x[4][Eights]; // of the pairs of steps of two runs
    const auto ask_x = [&](int s, int pair, int n) {
        x[pair & 3][n] = *reinterpret_cast<const uint4*>(
            values + c * 16 + static_cast<std::size_t>(at[n] + s * kPairs + pair) * kPairBytes);
    };
    const auto ask = [&](int s, Superblock& of) {
#pragma unroll
        for (int k = 0; k < 4; ++k) ask_head(s, of, k / 2, k % 2);
#pragma unroll
        for (int k = 0; k < 16; ++k) ask_run(s, of, k / 4, k % 4 / 2, k % 2);
    };
    Superblock now, next;
    ask(0, now);
#pragma unroll
    for (int j = 0; j < 2 * Eights; ++j) ask_x(0, j % 2, j / 2);
    wide::Sums<Eights> sum, before;
#pragma unroll 1
    for (int s = 0;; ++s) {
        const bool last = s + 1 == superblocks;
        // Past the last superblock nobody uses what is asked for: it comes from this one.
        const int onward = last ? s : s + 1;
        if constexpr (kAtOnce<C, S>) {
            if (!last) ask(s + 1, next);
        }
        typename C::Scales scales[kSixteens][2];
#pragma unroll
        for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
            for (int n = 0; n < Eights; ++n) sum.at[f][n][0] = sum.at[f][n][1] = 0U;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                sum.unit[f][i] = wide::unit_of<C>(now.head[f][i]);
                scales[f][i]   = C::scales(c, now.head[f][i], wide::inverse_power(sum.unit[f][i]));
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int step = 0; step < 4; ++step) {
#pragma unroll
                for (int f = 0; f < kSixteens; ++f) {
                    unsigned words[4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        unsigned two[2];
                        C::weights(now.run[f][i][u], scales[f][i], u, step, two);
                        words[i]     = two[0];
                        words[i + 2] = two[1];
                    }
#pragma unroll
                    for (int n = 0; n < Eights; ++n) {
                        const uint4 v = x[2 * (u & 1) + (step >> 1)][n];
                        wide::multiply(sum.at[f][n], words,
                                       (step & 1) == 0 ? make_uint2(v.x, v.y)
                                                       : make_uint2(v.z, v.w));
                        // Between two products a read: this run of the next superblock, and the
                        // pairs of the run after this one.
                        const int k = (step * kSixteens + f) * Eights + n, of = k - 4;
                        if (of >= 0 && of < 2 * Eights) {
                            ask_x(u == 3 ? onward : s, 2 * ((u + 1) & 3) + of % 2, of / 2);
                        }
                        if constexpr (kAtOnce<C, S>) continue;
                        if (k < 4) ask_run(onward, next, u, k / 2, k % 2);
                        if (u == 0 && k >= 8 * Eights - 2) {
                            ask_head(onward, next, k & 1, 0);
                            ask_head(onward, next, k & 1, 1);
                        }
                    }
                }
            }
        }
        if (s > 0) wide::add_part(sum, before);
        if (last) break;
        before = sum;
        now    = next;
    }
    store_rows<S>(a, sum, reinterpret_cast<uint4*>(wide::wide_smem + kKeptAt<C>) + threadIdx.x,
                  token_scales, col0, count, output_row);
}

// kFew: of a call where many jobs are short (launch).
template <class C, Stage S, bool kRelocated, bool kFew>
__global__ void __launch_bounds__(generic::kWideThreads, 1)
    moe_wide_kernel(GemmArgs a, const std::uint8_t* values, const float* scales) {
    const int job = blockIdx.y;
    if (job >= *a.job_total) return;
    const int count = a.job_count[job], col0 = a.job_begin[job], expert = a.job_expert[job];
    if constexpr (C::kTable > 0) {
        C::tables(threadIdx.x);
        __syncthreads();
    }
    const auto run = [&](const generic::GemmArgs& w, int first_row) {
        if constexpr (kFew) {
            if (count <= 8) {
                return narrow_tile<C, S, 1>(a, w, first_row, values, scales, col0, count);
            }
            if (count <= 16) {
                return narrow_tile<C, S, 2>(a, w, first_row, values, scales, col0, count);
            }
        }
        if (count > 32) {
            wide_tile<C, S, 8>(a, w, first_row, values, scales, col0, count);
        } else {
            wide_tile<C, S, 4>(a, w, first_row, values, scales, col0, count);
        }
    };
    if constexpr (kRelocated) {
        run(moe_expert_planes<true>(a, expert), 0);
    } else {
        run(a.w, expert * a.expert_rows);
    }
}

// One kernel's launch over `grid`.
template <class C, Stage S, bool kRelocated, bool kFew>
void launch_tile(const GemmArgs& a, const std::uint8_t* values, const float* scales, dim3 grid,
                 cudaStream_t stream) {
    constexpr int kShared = kKeptAt<C> + kKeptBytes;
    const auto kernel     = moe_wide_kernel<C, S, kRelocated, kFew>;
    if constexpr (C::kTable > 0) {
        static ::ninferno::PerDevice<bool> sized;
        ::ninferno::allow_dynamic_smem(sized, kernel, kShared);
    }
    CUDA_CHECK(pdl::launch({grid, dim3(generic::kWideThreads), kShared, stream}, false, false,
                           kernel, a, values, scales));
}


namespace proposed {
// The end of a CTA: a lane's sums of its tokens and rows to their place, through `kept`, its place
// in shared memory. output_row(f, i): the row of the lane's rows f, i.
template <Stage S, int Eights, class Row>
__device__ __forceinline__ void store_rows(const GemmArgs& a, const wide::Sums<Eights>& sum,
                                           uint4* kept, const float* token_scales, int col0,
                                           int count, const Row& output_row) {
    const int c     = threadIdx.x & 3;
    const auto cell = [&](int slot, int row) {
        return static_cast<__nv_bfloat16*>(a.out_bf16) + static_cast<std::int64_t>(slot) * a.ldo +
               row;
    };
    if constexpr (S == Stage::Down) {
#pragma unroll
        for (int n = 0; n < Eights; ++n) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int column = 8 * n + 2 * c + t;
                if (column >= count) continue;
                const float by = token_scales[copy_of(a, col0 + column)];
#pragma unroll
                for (int f = 0; f < wide::kSixteens; ++f) {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        if (output_row(f, i) >= a.rows) continue;
                        const float2 two = __half22float2(wide::half2_of(sum.at[f][n][i]));
                        *cell(col0 + column, output_row(f, i)) =
                            __float2bfloat16_rn((t == 0 ? two.x : two.y) * sum.unit[f][i] * by);
                    }
                }
            }
        }
        return;
    }
    // The activation, a turn of a loop for a pair of tokens by the lane's two rows of a sixteen.
    // With every output spelt out the code left the SM's cache at each CTA's end: a gate and up of
    // NVFP4 took 18 % longer (RTX 3090, 2,048 by 2,048 values).
    if constexpr (S == Stage::GateUp && Eights <= 2) {
    #pragma unroll
        for (int n = 0; n < Eights; ++n) {
    #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int column = n * 8 + 2 * c + t;
                if (column >= count) continue;
                const int slot = col0 + column;
                const float by = token_scales[copy_of(a, slot)];
    #pragma unroll
                for (int f = 0; f < wide::kSixteens; ++f) {
                    if (output_row(f, 0) >= a.rows) continue;
                    const float2 x                = __half22float2(wide::half2_of(sum.at[f][n][0]));
                    const float2 y                = __half22float2(wide::half2_of(sum.at[f][n][1]));
                    const float g                 = (t == 0 ? x.x : x.y) * sum.unit[f][0] * by;
                    const float u                 = (t == 0 ? y.x : y.y) * sum.unit[f][1] * by;
                    *cell(slot, output_row(f, 0)) = __float2bfloat16_rn(moe_activation(a, g, u));
                }
            }
        }
        return;
    }
    wide::store_part(sum, kept);
    const auto word = [&](int at, int i) {
        return reinterpret_cast<const unsigned*>(kept + at * generic::kWideThreads)[i];
    };
#pragma unroll 1
    for (int v = 0; v < Eights * wide::kSixteens; ++v) {
        const int n = v / wide::kSixteens, f = v % wide::kSixteens, column = 8 * n + 2 * c;
        if (column >= count) break;
        if (output_row(f, 0) >= a.rows) continue;
        float value[2][2]; // of row i, token t
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float unit = __uint_as_float(word(Eights, 2 * f + i));
            const float2 two = __half22float2(wide::half2_of(word(n, 2 * f + i)));
            value[i][0]      = two.x * unit;
            value[i][1]      = two.y * unit;
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            if (column + t >= count) break;
            const int slot  = col0 + column + t;
            const float by  = token_scales[copy_of(a, slot)];
            const float one = value[0][t] * by, other = value[1][t] * by;
            if constexpr (S == Stage::Half) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    auto* const to = cell(slot, output_row(f, i));
                    if (output_row(f, i) < a.rows) *to = moe_half(a, i == 0 ? one : other, to);
                }
                continue;
            }
            if constexpr (S == Stage::GateUp) {
                *cell(slot, output_row(f, 0)) = __float2bfloat16_rn(moe_activation(a, one, other));
            } else {
                *cell(slot, output_row(f, 0)) = __float2bfloat16_rn(moe_up_activation(a, one));
                if (output_row(f, 1) < a.rows) {
                    *cell(slot, output_row(f, 1)) =
                        __float2bfloat16_rn(moe_up_activation(a, other));
                }
            }
        }
    }
}

// A job's tokens (at most 8 * Eights) by 256 rows of the grid: of GateUp eight of the gate, then
// the same eight of the up.
template <class C, Stage S, int Eights>
__device__ __forceinline__ void wide_tile(const GemmArgs& a, const generic::GemmArgs& w,
                                          int first_row, const std::uint8_t* values,
                                          const float* token_scales, int col0, int count) {
    constexpr int kSixteens  = wide::kSixteens;
    constexpr unsigned kStep = C::kShort ? 4U : 1U;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane >> 2, c = lane & 3;
    const int superblocks = generic::wide_superblocks(w.k);
    const int local0 =
        static_cast<int>(blockIdx.x) * generic::kWideRows + warp * generic::kWideWarpRows;
    constexpr bool kGated = S == Stage::GateUp;
    // The output row of the lane's rows f, i.
    const auto output_row = [&](int f, int i) {
        return kGated ? local0 / 2 + 8 * f + q : local0 + 16 * f + 8 * i + q;
    };
    const auto weight_row = [&](int f, int i) {
        return first_row + min(output_row(f, i), a.rows - 1) * a.row_step +
               (kGated && i == 1 ? a.up_offset : 0);
    };
    // A codec's number of a row's first superblock, a row.
    unsigned row_blocks = static_cast<unsigned>(superblocks);
    if constexpr (C::kRowNumbers) row_blocks = C::kNumbers;
    // Where the lane's token of each eight lies in the copy, in pairs of steps.
    unsigned at[Eights];
#pragma unroll
    for (int n = 0; n < Eights; ++n) {
        const int token = copy_of(a, col0 + min(8 * n + q, count - 1));
        at[n] = static_cast<unsigned>(token) * static_cast<unsigned>(superblocks * kPairs);
    }
    typename C::Head head[kSixteens][2];
    typename C::Scales scales[kSixteens][2];
    typename C::Run runs[2][kSixteens][2];
    unsigned block[kSixteens][2];
    float unit[kSixteens][2]; // of NVFP4's rows
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            block[f][i] = static_cast<unsigned>(weight_row(f, i)) * row_blocks;
            if constexpr (C::kShort) {
                if (superblocks == 1) block[f][i] |= C::kTail;
            }
            unit[f][i] =
                C::kRowNumbers ? generic::Nvfp4Decoder::row_scale(w, weight_row(f, i)) : 1.0F;
            head[f][i]    = head_of<C>(w, c, block[f][i], unit[f][i]);
            runs[0][f][i] = C::run(w, c, block[f][i], 0, {});
        }
    }
    uint4 x[4][Eights]; // of the pairs of steps of two runs
    const std::uint8_t* from = values + c * 16;
    // A superblock's runs lie in a line or two, so that memory is asked once in a superblock's time
    // and idles for the rest of it. A gate/up of few slots waits for its weights, and where the
    // superblock is large it asks for the next one's codes early on sm_89; nobody reads the word
    // that comes. 12 to 13 % less time at 32 tokens there in Q4_K and IQ3_S (RTX 4070 Ti SUPER). It
    // costs 5 % with 64 slots, 15 % in Q5_K, 6 to 10 % in the formats of 64 to 96 bytes, and in
    // Q4_K half the time again on sm_86 (RTX 3090).
    const auto touch = [&]([[maybe_unused]] int f, [[maybe_unused]] int i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
        constexpr bool kQ4 = std::is_base_of_v<wide::Q45K<4>, C>;
        if constexpr ((kQ4 || std::is_same_v<wide::Iq3S, C>) && S != Stage::Down && Eights == 4) {
            (void)*reinterpret_cast<const volatile unsigned*>(
                static_cast<const std::uint8_t*>(w.codes) + (block[f][i] + 1) * C::kPlanes.codes +
                (kQ4 ? 16 : 0) + 32 * c);
        }
#endif
    };
    // Pair `pair` of a superblock whose row begins `skip` bytes on.
    const auto ask = [&](int pair, int n, int skip) {
        x[pair & 3][n] = *reinterpret_cast<const uint4*>(
            from + skip + static_cast<std::size_t>(at[n]) * kPairBytes + pair * kPairBytes);
    };
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
        for (int n = 0; n < Eights; ++n) ask(pair, n, 0);
    }
    wide::Sums<Eights> sum = {};
    auto* const kept       = reinterpret_cast<uint4*>(wide::wide_smem + kKeptAt<C>) + threadIdx.x;
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sum.unit[f][i] = wide::unit_of<C>(head[f][i]);
            scales[f][i]   = C::scales(c, head[f][i], wide::inverse_power(sum.unit[f][i]));
        }
    }
#pragma unroll 1
    for (int s = 0;; ++s) {
        const bool last = s + 1 == superblocks;
        unsigned ahead  = last ? 0U : kStep;
        if constexpr (C::kShort) {
            if (s + 2 == superblocks) ahead += C::kTail;
        }
        const int onward = last ? 0 : kPairs * kPairBytes;
        __syncwarp();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r          = u & 1;
            const auto ask_codes = [&](int f, int i) {
                const unsigned of = block[f][i] + (u == 3 ? ahead : 0U);
                runs[1 - r][f][i] = C::run(w, c, of, (u + 1) & 3, runs[r][f][i]);
            };
#pragma unroll
            for (int step = 0; step < 4; ++step) {
#pragma unroll
                for (int f = 0; f < kSixteens; ++f) {
                    unsigned words[4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        unsigned two[2];
                        C::weights(runs[r][f][i], scales[f][i], u, step, two);
                        words[i]     = two[0];
                        words[i + 2] = two[1];
                    }
                    // The compiler takes no load across it.
                    __syncwarp();
#pragma unroll
                    for (int n = 0; n < Eights; ++n) {
                        const uint4 v = x[(2 * r + (step >> 1)) & 3][n];
                        wide::multiply(sum.at[f][n], words,
                                       (step & 1) == 0 ? make_uint2(v.x, v.y)
                                                       : make_uint2(v.z, v.w));
                        constexpr int kEvery = Eights == 8 ? 2 : 1;
                        const int mma        = (step * kSixteens + f) * Eights + n;
                        const int k = mma / kEvery, of_values = k - 4;
                        if (mma == 2 && u == 2) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                head[i / 2][i % 2] = head_of<C>(w, c, block[i / 2][i % 2] + ahead,
                                                                unit[i / 2][i % 2]);
                            }
                        }
                        if (mma == 1 && u == 0 && !last) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) touch(i / 2, i % 2);
                        }
                        if (mma % kEvery + 1 != kEvery) continue;
                        if (of_values < 0) {
                            ask_codes(k / 2, k % 2);
                        } else if (of_values < 2 * Eights) {
                            // The next run's pairs, the two halves of a line. Past the last
                            // superblock nobody uses them: they come from this one.
                            ask(2 * ((u + 1) & 3) + of_values % 2, of_values / 2,
                                u == 3 ? onward : 0);
                        }
                    }
                }
            }
        }
        from += kPairs * kPairBytes;
        if (s > 0) {
            wide::Sums<Eights> before;
            wide::load_part(before, kept);
            wide::add_part(sum, before);
        }
        if (last) break;
        wide::store_part(sum, kept);
#pragma unroll
        for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
            for (int n = 0; n < Eights; ++n) sum.at[f][n][0] = sum.at[f][n][1] = 0U;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                block[f][i] += ahead;
                sum.unit[f][i] = wide::unit_of<C>(head[f][i]);
                scales[f][i]   = C::scales(c, head[f][i], wide::inverse_power(sum.unit[f][i]));
            }
        }
    }
    store_rows<S>(a, sum, kept, token_scales, col0, count, output_row);
}

// Whether narrow_tile asks for a superblock of the format at once and not run by run. The runs of
// these two share sectors, and between two of them L1 has lost the line: IQ2_S took 481 us run by
// run and 371 at once (RTX 4070 Ti SUPER, 135 tokens). The loads of the others at once hold up the
// reads of shared memory and the products: 1,152 and 1,018 us in NVFP4 (RTX 3060).
// The gate and up of IQ3_S on RTX 50 want it too (RTX 5090, 32 tokens: 134 and 104 us).
template <class C, Stage S>
inline constexpr bool kAtOnce =
    std::is_same_v<C, Iq2SFrag> || std::is_same_v<C, Iq2SPublished> ||
    std::is_same_v<C, wide::Iq2Xs> ||
    (std::is_same_v<C, wide::Iq3S> && S != Stage::Down && NINFERNO_BUILD_ARCH >= 120);

// wide_tile for a job of one or two eights. A run's products are so few that the next one's weights
// are late if the run asks for them: here it asks for the same run of the next superblock. The sums
// of the superblocks before stay in registers. One CTA fills an SM here too: with several, the
// superblocks on their way want more lines than L1 has.
template <class C, Stage S, int Eights>
__device__ __forceinline__ void narrow_tile(const GemmArgs& a, const generic::GemmArgs& w,
                                            int first_row, const std::uint8_t* values,
                                            const float* token_scales, int col0, int count) {
    constexpr int kSixteens = wide::kSixteens;
    constexpr bool kGated   = S == Stage::GateUp;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane >> 2, c = lane & 3;
    const int superblocks = generic::wide_superblocks(w.k);
    const int local0 =
        static_cast<int>(blockIdx.x) * generic::kWideRows + warp * generic::kWideWarpRows;
    // As in wide_tile.
    const auto output_row = [&](int f, int i) {
        return kGated ? local0 / 2 + 8 * f + q : local0 + 16 * f + 8 * i + q;
    };
    const auto weight_row = [&](int f, int i) {
        return first_row + min(output_row(f, i), a.rows - 1) * a.row_step +
               (kGated && i == 1 ? a.up_offset : 0);
    };
    unsigned row_blocks = static_cast<unsigned>(superblocks);
    if constexpr (C::kRowNumbers) row_blocks = C::kNumbers;
    unsigned at[Eights];
#pragma unroll
    for (int n = 0; n < Eights; ++n) {
        const int token = copy_of(a, col0 + min(8 * n + q, count - 1));
        at[n] = static_cast<unsigned>(token) * static_cast<unsigned>(superblocks * kPairs);
    }
    float unit[kSixteens][2]; // of NVFP4's rows
#pragma unroll
    for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            unit[f][i] =
                C::kRowNumbers ? generic::Nvfp4Decoder::row_scale(w, weight_row(f, i)) : 1.0F;
        }
    }

    struct Superblock {
        typename C::Head head[kSixteens][2];
        typename C::Run run[kSixteens][2][4];
    };

    const auto block_of = [&](int s, int f, int i) {
        unsigned block = static_cast<unsigned>(weight_row(f, i)) * row_blocks +
                         static_cast<unsigned>(s) * (C::kShort ? 4U : 1U);
        if constexpr (C::kShort) {
            if (s + 1 == superblocks) block |= C::kTail;
        }
        return block;
    };
    const auto ask_head = [&](int s, Superblock& of, int f, int i) {
        of.head[f][i] = head_of<C>(w, c, block_of(s, f, i), unit[f][i]);
    };
    const auto ask_run = [&](int s, Superblock& of, int u, int f, int i) {
        of.run[f][i][u] =
            C::run(w, c, block_of(s, f, i), u, u > 0 ? of.run[f][i][u - 1] : typename C::Run{});
    };
    uint4 x[4][Eights]; // of the pairs of steps of two runs
    const auto ask_x = [&](int s, int pair, int n) {
        x[pair & 3][n] = *reinterpret_cast<const uint4*>(
            values + c * 16 + static_cast<std::size_t>(at[n] + s * kPairs + pair) * kPairBytes);
    };
    const auto ask = [&](int s, Superblock& of) {
#pragma unroll
        for (int k = 0; k < 4; ++k) ask_head(s, of, k / 2, k % 2);
#pragma unroll
        for (int k = 0; k < 16; ++k) ask_run(s, of, k / 4, k % 4 / 2, k % 2);
    };
    Superblock now, next;
    ask(0, now);
#pragma unroll
    for (int j = 0; j < 2 * Eights; ++j) ask_x(0, j % 2, j / 2);
    wide::Sums<Eights> sum, before;
#pragma unroll 1
    for (int s = 0;; ++s) {
        const bool last = s + 1 == superblocks;
        // Past the last superblock nobody uses what is asked for: it comes from this one.
        const int onward = last ? s : s + 1;
        if constexpr (kAtOnce<C, S>) {
            if (!last) ask(s + 1, next);
        }
        typename C::Scales scales[kSixteens][2];
#pragma unroll
        for (int f = 0; f < kSixteens; ++f) {
#pragma unroll
            for (int n = 0; n < Eights; ++n) sum.at[f][n][0] = sum.at[f][n][1] = 0U;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                sum.unit[f][i] = wide::unit_of<C>(now.head[f][i]);
                scales[f][i]   = C::scales(c, now.head[f][i], wide::inverse_power(sum.unit[f][i]));
            }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int step = 0; step < 4; ++step) {
#pragma unroll
                for (int f = 0; f < kSixteens; ++f) {
                    unsigned words[4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        unsigned two[2];
                        C::weights(now.run[f][i][u], scales[f][i], u, step, two);
                        words[i]     = two[0];
                        words[i + 2] = two[1];
                    }
#pragma unroll
                    for (int n = 0; n < Eights; ++n) {
                        const uint4 v = x[2 * (u & 1) + (step >> 1)][n];
                        wide::multiply(sum.at[f][n], words,
                                       (step & 1) == 0 ? make_uint2(v.x, v.y)
                                                       : make_uint2(v.z, v.w));
                        // Between two products a read: this run of the next superblock, and the
                        // pairs of the run after this one.
                        const int k = (step * kSixteens + f) * Eights + n, of = k - 4;
                        if (of >= 0 && of < 2 * Eights) {
                            ask_x(u == 3 ? onward : s, 2 * ((u + 1) & 3) + of % 2, of / 2);
                        }
                        if constexpr (kAtOnce<C, S>) continue;
                        if (k < 4) ask_run(onward, next, u, k / 2, k % 2);
                        if (u == 0 && k >= 8 * Eights - 2) {
                            ask_head(onward, next, k & 1, 0);
                            ask_head(onward, next, k & 1, 1);
                        }
                    }
                }
            }
        }
        if (s > 0) wide::add_part(sum, before);
        if (last) break;
        before = sum;
        now    = next;
    }
    store_rows<S>(a, sum, reinterpret_cast<uint4*>(wide::wide_smem + kKeptAt<C>) + threadIdx.x,
                  token_scales, col0, count, output_row);
}

// kFew: of a call where many jobs are short (launch).
template <class C, Stage S, bool kRelocated, bool kFew>
__global__ void __launch_bounds__(generic::kWideThreads, 1)
    moe_wide_kernel(GemmArgs a, const std::uint8_t* values, const float* scales) {
    const int job = blockIdx.y;
    if (job >= *a.job_total) return;
    const int count = a.job_count[job], col0 = a.job_begin[job], expert = a.job_expert[job];
    if constexpr (C::kTable > 0) {
        C::tables(threadIdx.x);
        __syncthreads();
    }
    const auto run = [&](const generic::GemmArgs& w, int first_row) {
        if constexpr (kFew) {
            if (count <= 8) {
                return narrow_tile<C, S, 1>(a, w, first_row, values, scales, col0, count);
            }
            if (count <= 16) {
                return narrow_tile<C, S, 2>(a, w, first_row, values, scales, col0, count);
            }
        }
        if (count > 32) {
            wide_tile<C, S, 8>(a, w, first_row, values, scales, col0, count);
        } else {
            wide_tile<C, S, 4>(a, w, first_row, values, scales, col0, count);
        }
    };
    if constexpr (kRelocated) {
        run(moe_expert_planes<true>(a, expert), 0);
    } else {
        run(a.w, expert * a.expert_rows);
    }
}

// One kernel's launch over `grid`.
template <class C, Stage S, bool kRelocated, bool kFew>
void launch_tile(const GemmArgs& a, const std::uint8_t* values, const float* scales, dim3 grid,
                 cudaStream_t stream) {
    constexpr int kShared = kKeptAt<C> + kKeptBytes;
    const auto kernel     = moe_wide_kernel<C, S, kRelocated, kFew>;
    if constexpr (C::kTable > 0) {
        static ::ninferno::PerDevice<bool> sized;
        ::ninferno::allow_dynamic_smem(sized, kernel, kShared);
    }
    CUDA_CHECK(pdl::launch({grid, dim3(generic::kWideThreads), kShared, stream}, false, false,
                           kernel, a, values, scales));
}


} } }
