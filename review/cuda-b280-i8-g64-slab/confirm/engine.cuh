#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/generic/generic_gemm.h"
namespace ninferno::ops::detail::generic {
// Position of value v of a 64-group in the activation's k-permutation.
__host__ __device__ constexpr int i8_position(int v) {
    return 32 * ((v >> 3) & 1) + 16 * (v & 1) + 4 * (v >> 4) + ((v >> 1) & 3);
}

// One thread per (token, group) of the padded token range: the group's int8 codes rint(x*127/amax)
// in the k-permutation, the scale amax/127 and the codes' integer sum, [groups][padded tokens].
// The group and the CTA are the kernel's own constants below, which its indexing, its launch
// bounds, its launch and the cost model's counts (the asserts after it) all read.
constexpr int kI8QuantGroup   = 64;  // values a thread quantizes: one activation scale group
constexpr int kI8QuantThreads = 256; // threads a CTA
using I8QuantCodes            = unsigned[kI8QuantGroup / 4]; // a group's int8 codes, packed
constexpr int kI8QuantLoads   = kI8QuantGroup * sizeof(__nv_bfloat16) / sizeof(uint4);
constexpr int kI8QuantStores  = sizeof(I8QuantCodes) / sizeof(uint4);

__global__ __launch_bounds__(kI8QuantThreads) void i8_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int tokens, int padded,
    std::int8_t* __restrict__ codes, float* __restrict__ scales, int* __restrict__ sums) {
    const int groups         = k / kI8QuantGroup;
    const std::int64_t task  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (task >= static_cast<std::int64_t>(padded) * groups) return;
    const int group = static_cast<int>(task / padded);
    const int token = static_cast<int>(task - static_cast<std::int64_t>(group) * padded);
    I8QuantCodes words = {};
    float amax         = 0.0F;
    int qsum           = 0;
    if (token < tokens) {
        float v[kI8QuantGroup];
        const auto* p = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(token) * ldx +
                                                       group * kI8QuantGroup);
#pragma unroll
        for (int i = 0; i < kI8QuantLoads; ++i) {
            const uint4 w       = p[i];
            const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[8 * i + 2 * j]     = __uint_as_float(u[j] << 16);
                v[8 * i + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000U);
            }
        }
#pragma unroll
        for (int i = 0; i < kI8QuantGroup; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
#pragma unroll
        for (int i = 0; i < kI8QuantGroup; ++i) {
            const int q   = max(-127, min(127, __float2int_rn(v[i] * inv)));
            const int pos = i8_position(i);
            words[pos >> 2] |= (static_cast<unsigned>(q) & 0xffU) << (8 * (pos & 3));
            qsum += q;
        }
    }
    auto* dst = reinterpret_cast<uint4*>(codes + static_cast<std::int64_t>(token) * k +
                                         group * kI8QuantGroup);
#pragma unroll
    for (int i = 0; i < kI8QuantStores; ++i)
        dst[i] = make_uint4(words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
    scales[task] = amax / 127.0F;
    sums[task]   = qsum;
}

// Four lanes load a 64-value group. The lane index is the t field
// of the product's byte permutation. Each CTA still quantizes 256 groups.
// The padded token count is a multiple of 256, so every CTA belongs to
// one group and four sweeps cover the slab without a partial warp.
static_assert(i8_padded_tokens(1) == kI8QuantThreads);
__global__ __launch_bounds__(kI8QuantThreads) void i8_group_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int tokens, int padded,
    std::int8_t* __restrict__ codes, float* __restrict__ scales, int* __restrict__ sums) {
    constexpr int Width = 4;
    constexpr int per   = kI8QuantGroup / Width;
    static_assert(kI8QuantGroup == Width * 16);
    const auto base = static_cast<std::int64_t>(blockIdx.x) * kI8QuantThreads;
    const int group = static_cast<int>(base / padded);
    const int row   = static_cast<int>(base - static_cast<std::int64_t>(group) * padded);

    const int lane = threadIdx.x & (Width - 1);
#pragma unroll 1
    for (int it = 0; it < Width; ++it) {
        const int token         = row + (threadIdx.x / Width) + it * kI8QuantThreads / Width;
        const auto first        = static_cast<std::int64_t>(token) * ldx + group * 64 + lane * per;
        const auto at           = static_cast<std::int64_t>(token) * k + group * 64;
        float peak              = 0.f;
        unsigned words[per / 4] = {};
        int sum                 = 0;
        if (token < tokens) {
            float v[per];
            float peaks[4] = {};
#pragma unroll
            for (int i = 0; i < per / 8; ++i) {
                const auto p       = reinterpret_cast<const uint4*>(x + first)[i];
                const unsigned w[] = {p.x, p.y, p.z, p.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float lo             = __uint_as_float(w[j] << 16),
                          hi             = __uint_as_float(w[j] & 0xffff0000U);
                    v[8 * i + 2 * j]     = lo;
                    v[8 * i + 2 * j + 1] = hi;
                    peaks[j]             = fmaxf(peaks[j], fmaxf(fabsf(lo), fabsf(hi)));
                }
            }
            peak              = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
            constexpr int one = 0x01010101;
            const auto mask   = 0xfU << (threadIdx.x & 28);
            peak              = fmaxf(peak, __shfl_xor_sync(mask, peak, 2, 4));
            peak              = fmaxf(peak, __shfl_xor_sync(mask, peak, 1, 4));
            const float inv   = peak > 0.f ? 127.f / peak : 0.f;
#pragma unroll
            for (int i = 0; i < per / 4; ++i) {
                unsigned word = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int pos = 8 * (i >> 1) + (i & 1);
                    const int q   = max(-127, min(127, __float2int_rn(v[pos + 2 * j] * inv)));
                    word |= (static_cast<unsigned>(q) & 0xffU) << (8 * j);
                }
                words[i] = word;
                sum      = __dp4a(static_cast<int>(word), one, sum);
            }
            sum += __shfl_xor_sync(mask, sum, 2, 4);
            sum += __shfl_xor_sync(mask, sum, 1, 4);
        }
        auto* p = reinterpret_cast<unsigned*>(codes + at);
#pragma unroll
        for (int i = 0; i < 4; ++i) p[i * 4 + lane] = words[i];
        if (lane == 0) {
            const auto idx = static_cast<std::int64_t>(group) * padded + token;
            scales[idx]    = peak / 127.f;
            sums[idx]      = sum;
        }
    }
}

// Keep both small grids and the widths covered by the relative
// ranking on their original kernel.
auto i8_packer(std::int64_t tasks, int tokens) {
    const auto blocks = tasks / kI8QuantThreads;
    return tokens > 128 && blocks >= 2LL * device_class().sms ? i8_group_kernel
                                                              : i8_quantize_kernel;
}
}
