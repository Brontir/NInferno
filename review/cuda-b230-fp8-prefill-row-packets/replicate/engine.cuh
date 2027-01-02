#include "ops/common/math.cuh"
#include "ops/common/warp_magnitude.cuh"
#include <cuda_fp8.h>
namespace ninferno::ops::detail::generic {
constexpr int kQuantThreads=256,kQuantWarps=8,kBK=128;
__global__ __launch_bounds__(kQuantWarps *
                             32) void fp8_block_quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                                                int ldx, int k, int tokens,
                                                                std::uint8_t* __restrict__ codes,
                                                                float* __restrict__ scales) {
    const int groups = k / kBK;
    const int task   = static_cast<int>(blockIdx.x) * kQuantWarps + (threadIdx.x >> 5);
    const int lane   = threadIdx.x & 31;
    if (task >= tokens * groups) return;
    const int token   = task / groups;
    const int group   = task - token * groups;
    const uint2 raw   = *reinterpret_cast<const uint2*>(x + static_cast<std::int64_t>(token) * ldx +
                                                        group * kBK + lane * 4);
    const float2 v0   = bf16x2_bits_to_float2(raw.x);
    const float2 v1   = bf16x2_bits_to_float2(raw.y);
    float m           = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
    m                 = warp_max(m);
    const float scale = m > 0.0F ? m / 448.0F : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    const auto lo       = __nv_cvt_float2_to_fp8x2(make_float2(v0.x * inverse, v0.y * inverse),
                                                   __NV_SATFINITE, __NV_E4M3);
    const auto hi       = __nv_cvt_float2_to_fp8x2(make_float2(v1.x * inverse, v1.y * inverse),
                                                   __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<std::uint32_t*>(codes + static_cast<std::int64_t>(token) * k + group * kBK +
                                      lane * 4) =
        static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
    if (lane == 0) scales[static_cast<std::int64_t>(token) * groups + group] = scale;
}

__global__ __launch_bounds__(kQuantThreads,
                             2) void fp8_row_quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                                             int ldx, int k,
                                                             std::uint8_t* __restrict__ codes,
                                                             float* __restrict__ scales) {
    __shared__ float maxima[kQuantThreads / 32];
    const int token   = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const auto* from  = reinterpret_cast<const uint2*>(x + static_cast<std::int64_t>(token) * ldx);
    auto* to          = reinterpret_cast<unsigned*>(codes + static_cast<std::int64_t>(token) * k);
    const int quarter = k / 4;

    auto held = __float2bfloat162_rn(0.0F);
    for (int i = tid; i < quarter; i += kQuantThreads) {
        const uint2 v = load_ldg<uint2>(from + i);
        held          = __hmax2(held, __habs2(load_vec<__nv_bfloat162>(&v.x)));
        held          = __hmax2(held, __habs2(load_vec<__nv_bfloat162>(&v.y)));
    }
    const float2 pair = __bfloat1622float2(held);
    const float most  = warp_max(fmaxf(pair.x, pair.y));
    if (lane == 0) maxima[tid >> 5] = most;
    __syncthreads();
    const float largest = warp_max(lane < kQuantThreads / 32 ? maxima[lane] : 0.0F);
    const float scale   = largest > 0.0F ? largest / 448.0F : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    const auto encode   = [&](unsigned bits) {
        const float2 v = bf16x2_bits_to_float2(bits);
        return static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
            make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3));
    };
    for (int i = tid; i < quarter; i += kQuantThreads) {
        const uint2 v = load_ldg<uint2>(from + i);
        to[i]         = encode(v.x) | (encode(v.y) << 16);
    }
    if (tid == 0) scales[token] = scale;
}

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

__global__ __launch_bounds__(kQuantWarps *
                             32) void fp8_flat_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                      int k, int tokens,
                                                      std::uint8_t* __restrict__ codes,
                                                      float* __restrict__ scales) {
    const int groups = k / kBK;
    const int task   = static_cast<int>(blockIdx.x) * kQuantWarps + (threadIdx.x >> 5);
    const int lane   = threadIdx.x & 31;
    if (task >= tokens * groups) return;
    const std::int64_t out = static_cast<std::int64_t>(task) * kBK + lane * 4;
    std::int64_t in        = out;
    if (ldx != k) in += static_cast<std::int64_t>(task / groups) * (ldx - k);
    const uint2 raw     = *reinterpret_cast<const uint2*>(x + in);
    const float2 v0     = bf16x2_bits_to_float2(raw.x);
    const float2 v1     = bf16x2_bits_to_float2(raw.y);
    float m             = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
    m                   = warp_max_magnitude(m);
    const float scale   = m > 0.0F ? m / 448.0F : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    const auto lo       = __nv_cvt_float2_to_fp8x2(make_float2(v0.x * inverse, v0.y * inverse),
                                                   __NV_SATFINITE, __NV_E4M3);
    const auto hi       = __nv_cvt_float2_to_fp8x2(make_float2(v1.x * inverse, v1.y * inverse),
                                                   __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<std::uint32_t*>(codes + out) =
        static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
    if (lane == 0) scales[task] = scale;
}

template <int Packets>
__global__ __launch_bounds__(kQuantThreads,
                             2) void fp8_keep_kernel(const __nv_bfloat16* __restrict__ x, int ldx,
                                                     int k, std::uint8_t* __restrict__ codes,
                                                     float* __restrict__ scales) {
    __shared__ float maxima[kQuantThreads / 32];
    const int token   = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const auto* from  = reinterpret_cast<const uint2*>(x + static_cast<std::int64_t>(token) * ldx);
    auto* to          = reinterpret_cast<unsigned*>(codes + static_cast<std::int64_t>(token) * k);
    const int quarter = k / 4;

    uint2 stash[Packets == 0 ? 1 : Packets];
    auto held = __float2bfloat162_rn(0.0F);

#pragma unroll
    for (int j = 0; j < (Packets == 0 ? (quarter + kQuantThreads - 1) / kQuantThreads : Packets);
         ++j) {
        const int i = tid + j * kQuantThreads;
        if (i >= quarter) break;
        const uint2 v = load_ldg<uint2>(from + i);
        if constexpr (Packets != 0) stash[j] = v;
        held = __hmax2(held, __habs2(load_vec<__nv_bfloat162>(&v.x)));
        held = __hmax2(held, __habs2(load_vec<__nv_bfloat162>(&v.y)));
    }
    const float2 pair = __bfloat1622float2(held);
    const float most  = warp_max_magnitude(fmaxf(pair.x, pair.y));
    if (lane == 0) maxima[tid >> 5] = most;
    __syncthreads();
    const float largest = warp_max_magnitude(lane < kQuantThreads / 32 ? maxima[lane] : 0.0F);
    const float scale   = largest > 0.0F ? largest / 448.0F : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    const auto encode   = [&](unsigned bits) {
        const float2 v = bf16x2_bits_to_float2(bits);
        return static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
            make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3));
    };

#pragma unroll
    for (int j = 0; j < (Packets == 0 ? (quarter + kQuantThreads - 1) / kQuantThreads : Packets);
         ++j) {
        const int i = tid + j * kQuantThreads;
        if (i >= quarter) break;
        const uint2 v = Packets == 0 ? load_ldg<uint2>(from + i) : stash[j];
        to[i]         = encode(v.x) | (encode(v.y) << 16);
    }
    if (tid == 0) scales[token] = scale;
}

template <int Sweep>
__global__ __launch_bounds__(kI8QuantThreads) void i8_striped_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int tokens, int padded,
    std::int8_t* __restrict__ codes, float* __restrict__ scales, int* __restrict__ sums) {
    constexpr int width = 8;
    const int groups    = k / kI8QuantGroup;
    const int lane      = threadIdx.x & (width - 1);
    const auto start = static_cast<std::int64_t>(blockIdx.x) * (kI8QuantThreads / width) * Sweep +
                       (threadIdx.x >> 3);
#pragma unroll 1
    for (int it = 0; it < Sweep; ++it) {
        const auto task = start + it * (kI8QuantThreads / width);
        const int group = static_cast<int>(task / padded);
        const int token = static_cast<int>(task - static_cast<std::int64_t>(group) * padded);
        unsigned lo = 0, hi = 0;
        float m = 0.0F;
        int sum = 0;
        if (token < tokens) {
            const auto v = *reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(token) * ldx + group * kI8QuantGroup + lane * 8);
            float2 pairs[4] = {bf16x2_bits_to_float2(v.x), bf16x2_bits_to_float2(v.y),
                               bf16x2_bits_to_float2(v.z), bf16x2_bits_to_float2(v.w)};
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fmaxf(fabsf(pairs[j].x), fabsf(pairs[j].y)));
            const unsigned mask = 0xffU << (threadIdx.x & 24);
            m                   = warp_max<width>(m, mask);
            const float inv     = m > 0.0F ? 127.f / m : 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int a = max(-127, min(127, __float2int_rn(pairs[j].x * inv)));
                const int b = max(-127, min(127, __float2int_rn(pairs[j].y * inv)));
                lo |= (static_cast<unsigned>(a) & 255U) << (8 * j);
                hi |= (static_cast<unsigned>(b) & 255U) << (8 * j);
            }
            sum = __dp4a(static_cast<int>(lo), 0x01010101,
                         __dp4a(static_cast<int>(hi), 0x01010101, 0));
#pragma unroll
            for (int j = 4; j > 0; j >>= 1) sum += __shfl_xor_sync(mask, sum, j, width);
        }
        auto* dst = reinterpret_cast<unsigned*>(codes + static_cast<std::int64_t>(token) * k +
                                                group * kI8QuantGroup);
        dst[i8_position(lane * 8) / 4]     = lo;
        dst[i8_position(lane * 8 + 1) / 4] = hi;
        if (lane == 0) {
            scales[task] = m / 127.f;
            sums[task]   = sum;
        }
    }
}

}
