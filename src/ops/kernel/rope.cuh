#pragma once

// Implements: include/ninferno/ops/rope.h
// Fixed matches: BF16 Qwen3.6 Text 24Q/4K and 16Q/2K at D/R=256/64, DFlash 32Q/8K at
// D/R=128/128, plus packed Vision 16Q/16K at D/R=72/72 (other Vision heads take the generic kernel). One CTA owns one token and shares its
// rotary coefficients across heads.

#include "ops/common/dflash_rope.cuh"
#include "ops/kernel/rope_limits.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace ninferno::ops {

enum class RopeKernelMode : std::int32_t {
    Text1D,
    DflashText1D,
    TextMrope,
    Vision2D,
};

struct TextRopeFrequencies {
    float values[32];
};

inline constexpr TextRopeFrequencies kTextRopeTable{{
    1.000000000e+00F, 6.042963902e-01F, 3.651741273e-01F, 2.206734069e-01F, 1.333521432e-01F,
    8.058421878e-02F, 4.869675252e-02F, 2.942727176e-02F, 1.778279410e-02F, 1.074607828e-02F,
    6.493816316e-03F, 3.924189758e-03F, 2.371373706e-03F, 1.433012570e-03F, 8.659643234e-04F,
    5.232991147e-04F, 3.162277660e-04F, 1.910952975e-04F, 1.154781985e-04F, 6.978305849e-05F,
    4.216965034e-05F, 2.548296748e-05F, 1.539926526e-05F, 9.305720409e-06F, 5.623413252e-06F,
    3.398208329e-06F, 2.053525026e-06F, 1.240937761e-06F, 7.498942093e-07F, 4.531583638e-07F,
    2.738419634e-07F, 1.654817100e-07F,
}};

static __device__ __constant__ TextRopeFrequencies kTextRopeInvFrequency = kTextRopeTable;

static __device__ __constant__ float kVisionRopeInvFrequency[18] = {
    1.000000000e+00F, 5.994842503e-01F, 3.593813664e-01F, 2.154434690e-01F, 1.291549665e-01F,
    7.742636827e-02F, 4.641588834e-02F, 2.782559402e-02F, 1.668100537e-02F, 1.000000000e-02F,
    5.994842503e-03F, 3.593813664e-03F, 2.154434690e-03F, 1.291549665e-03F, 7.742636827e-04F,
    4.641588834e-04F, 2.782559402e-04F, 1.668100537e-04F,
};

template <RopeKernelMode Mode>
__device__ __forceinline__ void fixed_axis_frequency(int pair, int* axis, float* frequency) {
    if constexpr (Mode == RopeKernelMode::Vision2D) {
        *axis      = pair / 18;
        *frequency = kVisionRopeInvFrequency[pair % 18];
    } else {
        *axis      = Mode == RopeKernelMode::TextMrope ? pair % 3 : 0;
        *frequency = kTextRopeInvFrequency.values[pair];
    }
}

template <RopeKernelMode Mode>
__device__ __forceinline__ void fixed_sincos(const std::int32_t* positions, int tokens, int token,
                                             int pair, float* sine, float* cosine) {
    if constexpr (Mode == RopeKernelMode::DflashText1D) {
        dflash_rope_sincos(positions, token, pair, sine, cosine);
    } else {
        int axis = 0;
        float frequency;
        fixed_axis_frequency<Mode>(pair, &axis, &frequency);
        const float angle =
            static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) *
            frequency;
        sincosf(angle, sine, cosine);
    }
}

template <int HeadDim, int Half>
__device__ __forceinline__ void apply_rope_head(__nv_bfloat16* data, std::int64_t token_stride,
                                                int head, int token, int lane, float c0, float c1,
                                                float s0, float s1) {
    constexpr int kHalfPair = Half / 2;
    if (lane >= kHalfPair) { return; }
    const std::int64_t base =
        static_cast<std::int64_t>(token) * token_stride + static_cast<std::int64_t>(head) * HeadDim;
    auto* data2         = reinterpret_cast<__nv_bfloat162*>(data + base);
    const float2 first  = __bfloat1622float2(data2[lane]);
    const float2 second = __bfloat1622float2(data2[lane + kHalfPair]);
    data2[lane] = __floats2bfloat162_rn(first.x * c0 - second.x * s0, first.y * c1 - second.y * s1);
    data2[lane + kHalfPair] =
        __floats2bfloat162_rn(second.x * c0 + first.x * s0, second.y * c1 + first.y * s1);
}

// Two half-warps each hold one 64-channel rotation. Load the independent
// head halves while the first warp prepares the token's 32 angles.
template <RopeKernelMode Mode, int QHeads, int KHeads, int Threads>
__global__ void rope_text_kernel(const std::int32_t* positions, __nv_bfloat16* q, __nv_bfloat16* k,
                                 std::int32_t tokens, std::int64_t q_stride,
                                 std::int64_t k_stride) {
    constexpr int groups = Threads / 16;
    constexpr int total  = QHeads + KHeads;
    constexpr int rounds = (total + groups - 1) / groups;
    static_assert(Threads % 32 == 0 && rounds > 0);
    const int token    = blockIdx.x;
    const int group    = threadIdx.x / 16;
    const int lane     = threadIdx.x % 16;
    const auto address = [&](int head) {
        const bool query       = head < QHeads;
        const std::int64_t off = std::int64_t(token) * (query ? q_stride : k_stride) +
                                 256 * (query ? head : head - QHeads);
        return reinterpret_cast<__nv_bfloat162*>((query ? q : k) + off) + lane;
    };
    __nv_bfloat162 a[rounds], b[rounds];
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        const int head = group + i * groups;
        if (head < total) {
            const auto* p = address(head);
            a[i]          = p[0];
            b[i]          = p[16];
        }
    }
    __shared__ float cosine[32], sine[32];
    if (threadIdx.x < 32)
        fixed_sincos<Mode>(positions, tokens, token, threadIdx.x, sine + threadIdx.x,
                           cosine + threadIdx.x);
    __syncthreads();
    const float c0 = cosine[2 * lane], c1 = cosine[2 * lane + 1];
    const float s0 = sine[2 * lane], s1 = sine[2 * lane + 1];
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        const int head = group + i * groups;
        if (head < total) {
            auto* p        = address(head);
            const float2 x = __bfloat1622float2(a[i]);
            const float2 y = __bfloat1622float2(b[i]);
            p[0]           = __floats2bfloat162_rn(x.x * c0 - y.x * s0, x.y * c1 - y.y * s1);
            p[16]          = __floats2bfloat162_rn(y.x * c0 + x.x * s0, y.y * c1 + x.y * s1);
        }
    }
}

template <RopeKernelMode Mode, int QHeads, int KHeads, bool Flatten = false>
__global__ void rope_fixed_kernel(const std::int32_t* positions, __nv_bfloat16* q, __nv_bfloat16* k,
                                  std::int32_t tokens, std::int64_t q_token_stride,
                                  std::int64_t k_token_stride) {
    constexpr int kHeadDim = Mode == RopeKernelMode::Vision2D       ? 72
                             : Mode == RopeKernelMode::DflashText1D ? 128
                                                                    : 256;
    constexpr int kHalf    = Mode == RopeKernelMode::Vision2D       ? 36
                             : Mode == RopeKernelMode::DflashText1D ? 64
                                                                    : 32;
    const int token        = static_cast<int>(blockIdx.x);
    if (token >= tokens) { return; }

    __shared__ float cos_cache[kHalf];
    __shared__ float sin_cache[kHalf];
    if (threadIdx.x < kHalf) {
        const int pair = static_cast<int>(threadIdx.x);
        fixed_sincos<Mode>(positions, tokens, token, pair, &sin_cache[pair], &cos_cache[pair]);
    }
    __syncthreads();

    if constexpr (Flatten) {
        static_assert(Mode == RopeKernelMode::Vision2D);
        // Flatten the 18 pairs per head so that 14 lanes in every warp no longer sit idle.
        constexpr int per_head = kHalf / 2;
        for (int item = threadIdx.x; item < (QHeads + KHeads) * per_head; item += blockDim.x) {
            const int head   = item / per_head;
            const int lane   = item % per_head;
            const bool query = head < QHeads;
            apply_rope_head<kHeadDim, kHalf>(query ? q : k, query ? q_token_stride : k_token_stride,
                                             query ? head : head - QHeads, token, lane,
                                             cos_cache[2 * lane], cos_cache[2 * lane + 1],
                                             sin_cache[2 * lane], sin_cache[2 * lane + 1]);
        }
        return;
    }
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int block_warps = static_cast<int>(blockDim.x) >> 5;
    float c0 = 0.0F, c1 = 0.0F, s0 = 0.0F, s1 = 0.0F;
    if (lane < kHalf / 2) {
        const int pair = lane * 2;
        c0             = cos_cache[pair];
        c1             = cos_cache[pair + 1];
        s0             = sin_cache[pair];
        s1             = sin_cache[pair + 1];
    }
    for (int combined_head = warp; combined_head < QHeads + KHeads; combined_head += block_warps) {
        if (combined_head < QHeads) {
            apply_rope_head<kHeadDim, kHalf>(q, q_token_stride, combined_head, token, lane, c0, c1,
                                             s0, s1);
        } else {
            apply_rope_head<kHeadDim, kHalf>(k, k_token_stride, combined_head - QHeads, token, lane,
                                             c0, c1, s0, s1);
        }
    }
}

template <RopeKernelMode Mode, int QHeads, int KHeads, int HeadsPerBlock>
__global__ void rope_fixed_split_kernel(const std::int32_t* positions, __nv_bfloat16* q,
                                        __nv_bfloat16* k, std::int32_t tokens,
                                        std::int64_t q_token_stride, std::int64_t k_token_stride) {
    static_assert(Mode == RopeKernelMode::DflashText1D);
    constexpr int kHeadDim       = 128;
    constexpr int kHalf          = 64;
    constexpr int kCombinedHeads = QHeads + KHeads;
    constexpr int kHeadGroups    = (kCombinedHeads + HeadsPerBlock - 1) / HeadsPerBlock;
    const int token              = static_cast<int>(blockIdx.x) / kHeadGroups;
    const int head_group         = static_cast<int>(blockIdx.x) % kHeadGroups;
    if (token >= tokens) { return; }

    __shared__ float cos_cache[kHalf];
    __shared__ float sin_cache[kHalf];
    if (threadIdx.x < kHalf) {
        const int pair = static_cast<int>(threadIdx.x);
        fixed_sincos<Mode>(positions, tokens, token, pair, &sin_cache[pair], &cos_cache[pair]);
    }
    __syncthreads();

    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int local_head    = static_cast<int>(threadIdx.x) >> 5;
    const int combined_head = head_group * HeadsPerBlock + local_head;
    if (local_head >= HeadsPerBlock || combined_head >= kCombinedHeads) { return; }
    const int pair = lane * 2;
    const float c0 = cos_cache[pair];
    const float c1 = cos_cache[pair + 1];
    const float s0 = sin_cache[pair];
    const float s1 = sin_cache[pair + 1];
    if (combined_head < QHeads) {
        apply_rope_head<kHeadDim, kHalf>(q, q_token_stride, combined_head, token, lane, c0, c1, s0,
                                         s1);
    } else {
        apply_rope_head<kHeadDim, kHalf>(k, k_token_stride, combined_head - QHeads, token, lane, c0,
                                         c1, s0, s1);
    }
}

__device__ __forceinline__ void generic_axis_frequency(int axes, int head_dim, int rotary_dim,
                                                       int pair, int* axis, float* exponent) {
    if (axes == 2 && head_dim == rotary_dim) {
        // Qwen's Vision rotary: the first quarter of the pairs takes the row, the second the
        // column, each with the frequencies of a head half as wide (72: 18 + 18 of 36).
        const int quarter = rotary_dim / 4;
        *axis             = pair / quarter;
        const int local   = pair % quarter;
        *exponent         = -2.0F * static_cast<float>(local) / static_cast<float>(2 * quarter);
    } else {
        *axis     = axes == 3 ? pair % 3 : 0;
        *exponent = -2.0F * static_cast<float>(pair) / static_cast<float>(rotary_dim);
    }
}

// Short generic R64. Issue both input loads before the CTA forms its
// rotary coefficients. A warp consumes one complete head, with one
// scalar pair per lane even for odd token strides.
static __global__ void rope_r64_kernel(const std::int32_t* positions, int axes, __nv_bfloat16* q,
                                       __nv_bfloat16* k, int head_dim, float theta, int q_heads,
                                       int k_heads, int tokens, std::int64_t q_stride,
                                       std::int64_t k_stride, const float* inv, float scale) {
    const int token  = blockIdx.x;
    const int pair   = threadIdx.x & 31;
    const int head   = blockIdx.y * kRopeTileHeads + threadIdx.x / 32;
    const bool live  = head < q_heads + k_heads;
    __nv_bfloat16* p = nullptr;
    float a = 0.f, b = 0.f;
    if (live) {
        const bool query  = head < q_heads;
        const auto row    = std::int64_t(token) * (query ? q_stride : k_stride);
        const auto offset = std::int64_t(query ? head : head - q_heads) * head_dim;
        p                 = (query ? q : k) + row + offset + pair;
        a                 = __bfloat162float(p[0]);
        b                 = __bfloat162float(p[32]);
    }
    __shared__ float sine[32], cosine[32];
    if (threadIdx.x < 32) {
        int axis;
        float exponent;
        generic_axis_frequency(axes, head_dim, 64, pair, &axis, &exponent);
        const float frequency = inv ? inv[pair] : powf(theta, exponent);
        const float angle     = float(positions[std::int64_t(axis) * tokens + token]) * frequency;
        float s, c;
        sincosf(angle, &s, &c);
        sine[pair]   = inv ? s * scale : s;
        cosine[pair] = inv ? c * scale : c;
    }
    __syncthreads();
    if (live) {
        const float s = sine[pair], c = cosine[pair];
        // Contract the cosine term in both halves as in the scalar
        // fallback. Swapping the rounded product can change BF16 bits.
        p[0]  = __float2bfloat16_rn(__fmaf_rn(a, c, -__fmul_rn(b, s)));
        p[32] = __float2bfloat16_rn(__fmaf_rn(b, c, __fmul_rn(a, s)));
    }
}

template <bool Packed = false>
static __global__ void
rope_generic_kernel(const std::int32_t* positions, std::int32_t axes, __nv_bfloat16* q,
                    __nv_bfloat16* k, std::int32_t head_dim, std::int32_t rotary_dim, float theta,
                    std::int32_t q_heads, std::int32_t k_heads, std::int32_t tokens,
                    std::int64_t q_token_stride, std::int64_t k_token_stride,
                    const float* inverse_frequencies = nullptr, float coefficient_scale = 1.0F) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= tokens) { return; }
    const int half = rotary_dim / 2;
    __shared__ float cos_cache[kRopeMaxHalf];
    __shared__ float sin_cache[kRopeMaxHalf];
    if (threadIdx.x < static_cast<unsigned>(half)) {
        const int pair = static_cast<int>(threadIdx.x);
        if (inverse_frequencies != nullptr) {
            // rope_scaled: the caller's frequencies (Text modes), both coefficients scaled.
            const int axis = axes == 3 ? pair % 3 : 0;
            const float angle =
                static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) *
                inverse_frequencies[pair];
            float sine, cosine;
            sincosf(angle, &sine, &cosine);
            sin_cache[pair] = sine * coefficient_scale;
            cos_cache[pair] = cosine * coefficient_scale;
        } else if (axes == 1 && head_dim == 128 && rotary_dim == 128 && theta == 1.0e7F) {
            fixed_sincos<RopeKernelMode::DflashText1D>(positions, tokens, token, pair,
                                                       &sin_cache[pair], &cos_cache[pair]);
        } else {
            int axis       = 0;
            float exponent = 0.0F;
            generic_axis_frequency(axes, head_dim, rotary_dim, pair, &axis, &exponent);
            const float frequency = powf(theta, exponent);
            const float angle =
                static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) *
                frequency;
            sincosf(angle, &sin_cache[pair], &cos_cache[pair]);
        }
    }
    __syncthreads();

    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int block_warps = static_cast<int>(blockDim.x) >> 5;
    for (int combined_head = warp; combined_head < q_heads + k_heads;
         combined_head += block_warps) {
        const bool is_q             = combined_head < q_heads;
        const int head              = is_q ? combined_head : combined_head - q_heads;
        __nv_bfloat16* data         = is_q ? q : k;
        const std::int64_t stride_t = is_q ? q_token_stride : k_token_stride;
        const std::int64_t base     = static_cast<std::int64_t>(token) * stride_t +
                                  static_cast<std::int64_t>(head) * head_dim;
        if constexpr (Packed) {
            auto* p = reinterpret_cast<__nv_bfloat162*>(data + base);
            for (int i = lane; i < half / 2; i += 32) {
                const float2 a = __bfloat1622float2(p[i]);
                const float2 b = __bfloat1622float2(p[i + half / 2]);
                const float c0 = cos_cache[2 * i], c1 = cos_cache[2 * i + 1];
                const float s0 = sin_cache[2 * i], s1 = sin_cache[2 * i + 1];
                p[i]            = __floats2bfloat162_rn(a.x * c0 - b.x * s0, a.y * c1 - b.y * s1);
                p[i + half / 2] = __floats2bfloat162_rn(b.x * c0 + a.x * s0, b.y * c1 + a.y * s1);
            }
        } else {
            for (int pair = lane; pair < half; pair += 32) {
                const float first        = __bfloat162float(data[base + pair]);
                const float second       = __bfloat162float(data[base + pair + half]);
                const float c            = cos_cache[pair];
                const float s            = sin_cache[pair];
                data[base + pair]        = __float2bfloat16_rn(first * c - second * s);
                data[base + pair + half] = __float2bfloat16_rn(second * c + first * s);
            }
        }
    }
}

// One item handles two consecutive Q/K rotary pairs and one V pair.
// The intermediate BF16 rounding matches separate bias and RoPE calls.
template <int D>
__global__ void vision_bias_rope_kernel(const std::int32_t* positions, const __nv_bfloat162* bias,
                                        __nv_bfloat162* packed, int t, int pairs, float theta) {
    constexpr int half = D / 2, quarter = D / 4;
    const int token = blockIdx.x;
    __shared__ float ss[half], cc[half];
    if (threadIdx.x < half) {
        const int i = threadIdx.x;
        if constexpr (D == 72) {
            fixed_sincos<RopeKernelMode::Vision2D>(positions, t, token, i, ss + i, cc + i);
        } else {
            int axis;
            float exponent;
            generic_axis_frequency(2, D, D, i, &axis, &exponent);
            const float freq = powf(theta, exponent);
            const float pos  = float(positions[std::int64_t(axis) * t + token]);
            sincosf(pos * freq, ss + i, cc + i);
        }
    }
    __syncthreads();
    auto* row      = packed + std::int64_t(token) * pairs * 3;
    const auto add = [&](int i) {
        const auto a = __bfloat1622float2(row[i]), b = __bfloat1622float2(bias[i]);
        return __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
    };
    for (int item = threadIdx.x; item < pairs; item += blockDim.x) {
        const int head = item / quarter, lane = item % quarter;
        const int i    = head * half + lane;
        const auto a   = __bfloat1622float2(add(i));
        const auto b   = __bfloat1622float2(add(i + quarter));
        const auto v   = add(2 * pairs + item);
        const float c0 = cc[2 * lane], c1 = cc[2 * lane + 1], s0 = ss[2 * lane],
                    s1 = ss[2 * lane + 1];
        row[i]         = __floats2bfloat162_rn(a.x * c0 - b.x * s0, a.y * c1 - b.y * s1);
        if constexpr (D == 72)
            row[i + quarter] = __floats2bfloat162_rn(__fmaf_rn(a.x, s0, __fmul_rn(b.x, c0)),
                                                     __fmaf_rn(a.y, s1, __fmul_rn(b.y, c1)));
        else
            row[i + quarter] = __floats2bfloat162_rn(__fmaf_rn(b.x, c0, __fmul_rn(a.x, s0)),
                                                     __fmaf_rn(b.y, c1, __fmul_rn(a.y, s1)));
        row[2 * pairs + item] = v;
    }
}

} // namespace ninferno::ops
