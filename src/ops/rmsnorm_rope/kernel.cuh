#pragma once
#include "ops/common/dflash_rope.cuh"
#include "ops/kernel/rope.cuh"
#include "ops/rmsnorm_rope/d128.cuh"
#include "ops/rmsnorm_rope/d256.cuh"
#include <cuda_bf16.h>
#include <cstdint>

namespace ninferno::ops {
// A CTA owns up to eight heads of one token, one warp per complete head. The pair form spends
// QHeads / 8 CTAs on the query heads and ceil(KHeads / 8) on the key heads (32/8: four and one;
// 16/2: two and one, the key CTA with two live warps); the single-K form (QHeads 0) uses one CTA.
template <int QHeads, int KHeads>
__global__ __launch_bounds__(256) void rmsnorm_rope_d128_kernel(
    const std::int32_t* __restrict__ positions, const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm, __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k) {
    static_assert(QHeads % 8 == 0 && KHeads >= 1 && KHeads <= 8);
    constexpr int kPairs    = 64;
    constexpr int kQueryCta = QHeads / 8;
    const int token         = blockIdx.x;
    const bool query        = static_cast<int>(blockIdx.y) < kQueryCta;
    const int head =
        (query ? static_cast<int>(blockIdx.y) * 8 : 0) + static_cast<int>(threadIdx.x) / 32;
    const int lane     = threadIdx.x % 32;
    auto* data         = reinterpret_cast<__nv_bfloat162*>(query ? q : k);
    const auto* weight = reinterpret_cast<const __nv_bfloat162*>(query ? q_norm : k_norm);
    __shared__ float cos_cache[kPairs];
    __shared__ float sin_cache[kPairs];
    __shared__ __nv_bfloat162 weight_cache[kPairs];
    if (threadIdx.x < kPairs) {
        const int pair = threadIdx.x;
        dflash_rope_sincos(positions, token, pair, &sin_cache[pair], &cos_cache[pair]);
        weight_cache[pair] = weight[pair];
    }
    __syncthreads();
    if (!query && head >= KHeads) { return; }
    const std::int64_t base =
        (static_cast<std::int64_t>(token) * (query ? QHeads : KHeads) + head) * kPairs;
    const auto out    = detail::rmsnorm_rope_d128_head(data[base + lane], data[base + lane + 32],
                                                       weight_cache[lane], weight_cache[lane + 32],
                                                       cos_cache, sin_cache, lane);
    data[base + lane] = out.first;
    data[base + lane + 32] = out.second;
}

// Every warp reads all 32 distinct text frequencies. Read one aligned 128-byte span
// with coalesced loads. Standalone kernels keep the existing constant-space table.
static __device__ __align__(128) const TextRopeFrequencies kFusedTextFrequencies = kTextRopeTable;

// Text form: D=256 heads, rotary width 64, out of place. One warp owns one head; HeadsPerBlock
// warps share a block. The Q and K heads of one token are laid out as one combined range so a
// single grid covers both tensors and no head group is left half empty.
template <int QHeads, int KHeads, int HeadsPerBlock>
__global__ __launch_bounds__(HeadsPerBlock * 32) void rmsnorm_rope_d256_text_kernel(
    const std::int32_t* __restrict__ positions, const __nv_bfloat162* __restrict__ q_norm,
    const __nv_bfloat162* __restrict__ k_norm, const __nv_bfloat162* __restrict__ q_in,
    const __nv_bfloat162* __restrict__ k_in, __nv_bfloat162* __restrict__ q_out,
    __nv_bfloat162* __restrict__ k_out, std::int32_t tokens) {
    constexpr int kPairs    = 128;
    constexpr int kHalfPair = 16;
    constexpr int kCombined = QHeads + KHeads;
    constexpr int kGroups   = (kCombined + HeadsPerBlock - 1) / HeadsPerBlock;

    const int token = static_cast<int>(blockIdx.x) / kGroups;
    if (token >= tokens) { return; }
    const int group    = static_cast<int>(blockIdx.x) % kGroups;
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int combined = group * HeadsPerBlock + warp;
    if (combined >= kCombined) { return; }

    const bool query                          = combined < QHeads;
    const int head                            = query ? combined : combined - QHeads;
    const int heads                           = query ? QHeads : KHeads;
    const __nv_bfloat162* __restrict__ input  = query ? q_in : k_in;
    const __nv_bfloat162* __restrict__ weight = query ? q_norm : k_norm;
    __nv_bfloat162* __restrict__ output       = query ? q_out : k_out;

    const std::int64_t base = (static_cast<std::int64_t>(token) * heads + head) * kPairs;
    const auto normalized   = detail::rmsnorm_rope_d256_normalize(input, weight, base, lane);
#pragma unroll
    for (int k = 1; k < 4; ++k) { output[base + lane + k * 32] = normalized.pair[k]; }

    // Lanes l and l+16 rotate the same two channel pairs. Each computes one angle, then
    // sends its coefficients to the other.
    const bool low = lane < kHalfPair;
    const int pair = (lane & (kHalfPair - 1)) * 2 + (low ? 0 : 1);
    float s, c;
    const float frequency = __ldg(kFusedTextFrequencies.values + pair);
    sincosf(static_cast<float>(positions[token]) * frequency, &s, &c);
    const float other_s = __shfl_xor_sync(kFullWarpMask, s, kHalfPair);
    const float other_c = __shfl_xor_sync(kFullWarpMask, c, kHalfPair);
    output[base + lane] =
        detail::rmsnorm_rope_d256_rotate(normalized.pair[0], low ? c : other_c, low ? other_c : c,
                                         low ? s : other_s, low ? other_s : s, lane);
}

} // namespace ninferno::ops
