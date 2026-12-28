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

    const int coefficient_pair = (lane & (kHalfPair - 1)) * 2;
    float s0 = 0.0F, c0 = 0.0F, s1 = 0.0F, c1 = 0.0F;
    fixed_sincos<RopeKernelMode::Text1D>(positions, tokens, token, coefficient_pair, &s0, &c0);
    fixed_sincos<RopeKernelMode::Text1D>(positions, tokens, token, coefficient_pair + 1, &s1, &c1);
    output[base + lane] =
        detail::rmsnorm_rope_d256_rotate(normalized.pair[0], c0, c1, s0, s1, lane);
}

// Shared coefficients from d1fc3bb28 for packed text heads. The two
// halves of the warp each compute one sine/cosine pair for both.
template <RopeKernelMode Mode = RopeKernelMode::Text1D, bool Generic = false>
__device__ __forceinline__ void
store_text_rope_head(const std::int32_t* positions, int tokens, int token,
                     const detail::RmsnormRopeD256Head& normalized, __nv_bfloat162* output,
                     std::int64_t base, int lane, float theta = 1.e7f) {
    constexpr int kHalfPair = 16;
#pragma unroll
    for (int k = 1; k < 4; ++k) { output[base + lane + k * 32] = normalized.pair[k]; }

    // Lanes l and l+16 rotate the same two channel pairs. Each computes one angle, then
    // sends its coefficients to the other.
    const bool low = lane < kHalfPair;
    const int pair = (lane & (kHalfPair - 1)) * 2 + (low ? 0 : 1);
    float s, c;
    // Single-plane RoPE uses runtime frequencies for head counts
    // outside the text specializations. Keep its original evaluation.
    if constexpr (Generic) {
        int axis;
        float exponent;
        generic_axis_frequency(Mode == RopeKernelMode::Text1D ? 1 : 3, 256, 64, pair, &axis,
                               &exponent);
        const float frequency = powf(theta, exponent);
        const float angle     = float(positions[axis * tokens + token]) * frequency;
        sincosf(angle, &s, &c);
    } else
        fixed_sincos<Mode>(positions, tokens, token, pair, &s, &c);
    const float other_s = __shfl_xor_sync(kFullWarpMask, s, kHalfPair);
    const float other_c = __shfl_xor_sync(kFullWarpMask, c, kHalfPair);
    // Generic RoPE rounds the sine product first in the upper
    // half. Preserve this BF16 boundary explicitly across compilers.
    if constexpr (Generic) {
        const auto local = __bfloat1622float2(normalized.pair[0]);
        const auto remote =
            __bfloat1622float2(__shfl_xor_sync(kFullWarpMask, normalized.pair[0], kHalfPair));
        if (low)
            output[base + lane] = __floats2bfloat162_rn(local.x * c - remote.x * s,
                                                        local.y * other_c - remote.y * other_s);
        else
            output[base + lane] =
                __floats2bfloat162_rn(__fmaf_rn(local.x, other_c, __fmul_rn(remote.x, other_s)),
                                      __fmaf_rn(local.y, c, __fmul_rn(remote.y, s)));
    } else
        output[base + lane] = detail::rmsnorm_rope_d256_rotate(
            normalized.pair[0], low ? c : other_c, low ? other_c : c, low ? s : other_s,
            low ? other_s : s, lane);
}

// One warp transfers a gate or V head and normalizes its Q or K
// partner from [Q | K | gate | V]. Two warps per CTA divide every
// supported Q+K head count exactly.
template <int QHeads, int KHeads, int HeadsPerBlock>
__global__ __launch_bounds__(HeadsPerBlock * 32) void mtp_unpack_rope_kernel(
    const std::int32_t* __restrict__ positions, const __nv_bfloat162* __restrict__ q_norm,
    const __nv_bfloat162* __restrict__ k_norm, const __nv_bfloat162* __restrict__ packed,
    __nv_bfloat162* __restrict__ q_out, __nv_bfloat162* __restrict__ k_out,
    uint2* __restrict__ gate, uint2* __restrict__ value, int tokens) {
    constexpr int kPairs    = 128;
    constexpr int kCombined = QHeads + KHeads;
    constexpr int kGroups   = (kCombined + HeadsPerBlock - 1) / HeadsPerBlock;
    const int token         = blockIdx.x / kGroups;
    const int lane          = threadIdx.x & 31;
    const int combined      = (blockIdx.x % kGroups) * HeadsPerBlock + threadIdx.x / 32;
    if (combined >= kCombined) return;
    const bool query = combined < QHeads;
    const int head   = query ? combined : combined - QHeads;
    const int heads  = query ? QHeads : KHeads;
    const int base   = (token * heads + head) * kPairs;
    const int src    = (2 * token * kCombined + combined) * kPairs;
    auto* out        = query ? q_out : k_out;
    auto* aux        = query ? gate : value;
    const auto* side = reinterpret_cast<const uint2*>(packed + src + kCombined * kPairs);
    const auto a = side[lane], b = side[lane + 32];
    const auto normalized =
        detail::rmsnorm_rope_d256_normalize(packed, query ? q_norm : k_norm, src, lane);
    aux[base / 2 + lane]      = a;
    aux[base / 2 + lane + 32] = b;
    store_text_rope_head(positions, tokens, token, normalized, out, base, lane);
}

template <RopeKernelMode Mode, bool Generic>
__global__ void mtp_plane_rope_kernel(const std::int32_t* __restrict__ positions,
                                      const __nv_bfloat162* __restrict__ gain,
                                      const __nv_bfloat162* __restrict__ input,
                                      __nv_bfloat162* __restrict__ output, int tokens,
                                      float theta) {
    const int token       = blockIdx.y;
    const int lane        = threadIdx.x & 31;
    const int head        = (token * gridDim.x + blockIdx.x) * 2 + threadIdx.x / 32;
    const int base        = 128 * head;
    const auto normalized = detail::rmsnorm_rope_d256_normalize(input, gain, base, lane);
    store_text_rope_head<Mode, Generic>(positions, tokens, token, normalized, output, base, lane,
                                        theta);
}

// The packed parent has Q/K in its first half and gate/V in
// its second. A key warp reads the corresponding tail of each half.
template <RopeKernelMode Mode>
__global__ void mtp_unpack_kv_kernel(const std::int32_t* __restrict__ positions,
                                     const __nv_bfloat162* __restrict__ gain,
                                     const __nv_bfloat162* __restrict__ packed,
                                     __nv_bfloat162* __restrict__ key, uint2* __restrict__ value,
                                     int half_pairs, int tokens) {
    const int token  = blockIdx.y;
    const int lane   = threadIdx.x & 31;
    const int head   = blockIdx.x * 2 + threadIdx.x / 32;
    const int heads  = gridDim.x * 2;
    const int src    = (2 * token + 1) * half_pairs - (heads - head) * 128;
    const int base   = (token * heads + head) * 128;
    const auto* side = reinterpret_cast<const uint2*>(packed + src + half_pairs);
    const auto a = side[lane], b = side[lane + 32];
    const auto normalized       = detail::rmsnorm_rope_d256_normalize(packed, gain, src, lane);
    value[base / 2 + lane]      = a;
    value[base / 2 + lane + 32] = b;
    store_text_rope_head<Mode>(positions, tokens, token, normalized, key, base, lane);
}


} // namespace ninferno::ops
