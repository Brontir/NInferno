#pragma once
#include "ops/common/dflash_rope.cuh"
#include "ops/kernel/rope.cuh"
#include "ops/rmsnorm_rope/d128.cuh"
#include "ops/rmsnorm_rope/d256.cuh"
#include <cuda_bf16.h>
#include <cstdint>

namespace ninferno::ops {
// The last two warps prepare all 64 angles and gains while the first eight normalize
// independent heads. Every lane of each producer reads a different frequency.
inline constexpr int kD128HeadThreads  = 8 * kWarpSize;
inline constexpr int kD128Pairs        = 64;
inline constexpr int kD128BlockThreads = kD128HeadThreads + kD128Pairs;
static __device__ __align__(128) const DflashRopeFrequencies kD128Frequencies = kDflashRopeTable;

template <int QHeads, int KHeads>
__global__ __launch_bounds__(kD128BlockThreads) void rmsnorm_rope_d128_kernel(
    const std::int32_t* __restrict__ positions, const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm, __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k) {
    static_assert(QHeads % 8 == 0 && KHeads >= 1 && KHeads <= 8);
    constexpr int kQueryCta = QHeads / 8;
    const int token         = blockIdx.x;
    const bool query        = static_cast<int>(blockIdx.y) < kQueryCta;
    const int tid           = threadIdx.x;
    const int head          = (query ? static_cast<int>(blockIdx.y) * 8 : 0) + tid / kWarpSize;
    const int lane          = tid % kWarpSize;
    auto* data              = reinterpret_cast<__nv_bfloat162*>(query ? q : k);
    const auto* weight      = reinterpret_cast<const __nv_bfloat162*>(query ? q_norm : k_norm);
    __shared__ __align__(16) float cos_cache[kD128Pairs], sin_cache[kD128Pairs];
    __shared__ __nv_bfloat162 weight_cache[kD128Pairs];

    const auto base = (std::int64_t(token) * (query ? QHeads : KHeads) + head) * kD128Pairs;
    const bool live = tid < kD128HeadThreads && (query || head < KHeads);
    detail::D128Scaled scaled{};
    if (live) { scaled = detail::d128_scale(data[base + lane], data[base + lane + 32]); }
    if (tid >= kD128HeadThreads) {
        const int pair         = tid - kD128HeadThreads;
        weight_cache[pair]     = weight[pair];
        const double frequency = __ldg(kD128Frequencies.values + pair);
        rope_angle_sincos(static_cast<double>(positions[token]) * frequency, sin_cache + pair,
                          cos_cache + pair);
    }
    // The partially filled key CTA still needs both producers. No warp leaves before this point.
    __syncthreads();
    if (!live) return;
    const auto out = detail::rmsnorm_rope_d128_head(
        scaled, weight_cache[lane], weight_cache[lane + 32], cos_cache, sin_cache, lane);
    data[base + lane] = out.first;
    data[base + lane + 32] = out.second;
}

// Every warp reads all 32 distinct text frequencies. Read one aligned 128-byte span
// with coalesced loads. Standalone kernels keep the existing constant-space table.
static __device__ __align__(128) const TextRopeFrequencies kFusedTextFrequencies = kTextRopeTable;

// A short row gives each warp one head. On wider rows a warp shares
// its coefficients and gain reads across two adjacent heads. All supported
// query and key counts are even, so a pair cannot cross either boundary.
template <int QHeads, int KHeads, int Warps, int PerWarp = 1>
__global__ __launch_bounds__(Warps * 32) void rmsnorm_rope_d256_text_kernel(
    const std::int32_t* __restrict__ positions, const __nv_bfloat162* __restrict__ q_norm,
    const __nv_bfloat162* __restrict__ k_norm, const __nv_bfloat162* __restrict__ q_in,
    const __nv_bfloat162* __restrict__ k_in, __nv_bfloat162* __restrict__ q_out,
    __nv_bfloat162* __restrict__ k_out, std::int32_t tokens) {
    constexpr int kPairs    = 128;
    constexpr int kHalfPair = 16;
    constexpr int kCombined = QHeads + KHeads;
    static_assert(PerWarp == 1 || PerWarp == 2);
    static_assert(QHeads % PerWarp == 0 && KHeads % PerWarp == 0);
    int token, combined, lane;
    if constexpr (PerWarp == 1) {
        constexpr int kGroups = (kCombined + Warps - 1) / Warps;
        token                 = static_cast<int>(blockIdx.x) / kGroups;
        if (token >= tokens) { return; }
        const int group = static_cast<int>(blockIdx.x) % kGroups;
        lane            = static_cast<int>(threadIdx.x) & 31;
        const int warp  = static_cast<int>(threadIdx.x) >> 5;
        combined        = group * Warps + warp;
        if (combined >= kCombined) { return; }
    } else {
        // Flatten consecutive tokens so a partial group wastes at most three
        // warps across the entire grid. The working-set guard bounds stripe.
        lane             = static_cast<int>(threadIdx.x) & 31;
        const int warp   = static_cast<int>(threadIdx.x) >> 5;
        const int stripe = (blockIdx.x * Warps + warp) * PerWarp;
        token            = stripe / kCombined;
        combined         = stripe % kCombined;
        if (token >= tokens) return;
    }

    const bool query                          = combined < QHeads;
    const int head                            = query ? combined : combined - QHeads;
    const int heads                           = query ? QHeads : KHeads;
    const __nv_bfloat162* __restrict__ input  = query ? q_in : k_in;
    const __nv_bfloat162* __restrict__ weight = query ? q_norm : k_norm;
    __nv_bfloat162* __restrict__ output       = query ? q_out : k_out;

    const std::int64_t base = (static_cast<std::int64_t>(token) * heads + head) * kPairs;
    __nv_bfloat162 first[PerWarp];
#pragma unroll
    for (int h = 0; h < PerWarp; ++h) {
        const auto normalized =
            detail::rmsnorm_rope_d256_normalize(input, weight, base + h * kPairs, lane);
        first[h] = normalized.pair[0];
#pragma unroll
        for (int k = 1; k < 4; ++k) output[base + lane + h * kPairs + k * 32] = normalized.pair[k];
    }

    // Lanes l and l+16 rotate the same two channel pairs. Each computes one angle, then
    // sends its coefficients to the other.
    const bool low = lane < kHalfPair;
    const int pair = (lane & (kHalfPair - 1)) * 2 + (low ? 0 : 1);
    float s, c;
    const float frequency = __ldg(kFusedTextFrequencies.values + pair);
    sincosf(static_cast<float>(positions[token]) * frequency, &s, &c);
    const float other_s = __shfl_xor_sync(kFullWarpMask, s, kHalfPair);
    const float other_c = __shfl_xor_sync(kFullWarpMask, c, kHalfPair);
#pragma unroll
    for (int h = 0; h < PerWarp; ++h)
        output[base + lane + h * kPairs] =
            detail::rmsnorm_rope_d256_rotate(first[h], low ? c : other_c, low ? other_c : c,
                                             low ? s : other_s, low ? other_s : s, lane);
}

} // namespace ninferno::ops
