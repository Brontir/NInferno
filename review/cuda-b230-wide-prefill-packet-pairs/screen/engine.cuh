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

template <WideOrder Order, bool Short = false>
__global__ void __launch_bounds__(kPrepareThreads)
    wide_peak_kernel(const __nv_bfloat16* x, int ldx, int k, int tokens, int columns,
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
    const float half     = __uint_as_float(__float_as_uint(0.5F * wide_activation_bound(1)) -
                                           ((32U - __clz(padded - 1)) << 23));
    auto* const of_warps = reinterpret_cast<float*>(wide_smem);
    auto* const kept     = wide_smem + kPrepareFound;
    const bool keeps     = prepare_shared(k) > kPrepareFound;
    // Four warps per token, so the two peaks and both retained rows need one barrier.
    constexpr int per   = kPrepareThreads / 2;
    constexpr int warps = per / 32;
    const int mine      = first + 8 * (thread / per);
    auto m              = __float2bfloat162_rn(0.0F);
    if (mine < tokens) {
        const auto* const from =
            reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(mine) * ldx);
        for (int i = thread % per; i < k / 8; i += per) {
            const uint4 v = from[i];
            if (keeps) reinterpret_cast<uint4*>(kept)[(thread / per) * (k / 8) + i] = v;
            const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                m = __hmax2(m, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&w[j])));
            }
        }
    }
    const auto pair = __bfloat1622float2(m);
    float most      = fmaxf(pair.x, pair.y);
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

}
