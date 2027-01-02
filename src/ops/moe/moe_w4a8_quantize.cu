// The grouped W4A8's activation quantizer (moe_w4a8.cuh): rows at a stride of K rounded up to
// whole 128-value tiles, the padding zero.
#include "core/device.h"
#include "ops/generic/generic_w4a8.cuh"
#include "ops/moe/moe_internal.h"
#include "ops/moe/moe_route.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninferno::ops::detail::moe {

namespace {

// A small pack spans at most 64 of the narrower CTAs. Avoid the
// dynamic row division when each G32 block has the same linear
// address on both sides. Larger batches keep the wide CTA.
constexpr int kFlatThreads = 128;

bool flat_pack(int ldx, int k, int ld, std::int64_t tasks) {
    return ldx == k && k == ld && tasks <= 64 * kFlatThreads;
}

#if NINFERNO_BUILD_ARCH >= 80
// A warp a block for short activations. One contiguous load and one
// contiguous store per warp. Keep both integer reductions within it.
constexpr int kPackWarps = 8;

bool short_pack(std::int64_t tasks, int sms) { return tasks <= 2 * kPackWarps * sms; }

template <bool MX, bool Flat>
__global__ void warp_pack(const __nv_bfloat16* __restrict__ x, int ldx, int k, int ld, int tasks,
                          std::int8_t* __restrict__ codes, float* __restrict__ scales,
                          float* __restrict__ sums) {
    const int task = blockIdx.x * kPackWarps + threadIdx.x / 32;
    if (task >= tasks) return;
    const int lane   = threadIdx.x & 31;
    const int blocks = ld / 32;
    const int row    = Flat ? 0 : task / blocks;
    const int col    = Flat ? task * 32 : (task - row * blocks) * 32;
    std::int8_t code = 0;
    float scale      = 0.0F;
    int sum          = 0;
    if (Flat || col < k) {
        const auto at = static_cast<std::int64_t>(row) * ldx + col + lane;
        const float v = __uint_as_float(static_cast<unsigned>(__bfloat16_as_ushort(x[at])) << 16);
        // fmaxf with zero drops NaNs, as in the serial max. Nonnegative
        // float bits have the same ordering as unsigned integers.
        const unsigned mag = __float_as_uint(fmaxf(0.0F, fabsf(v)));
        const float amax   = __uint_as_float(__reduce_max_sync(0xffffffffU, mag));
        if constexpr (MX) {
            if (amax > 0.0F) {
                const unsigned bits = __float_as_uint(amax * (1.0F / 448.0F));
                int e           = static_cast<int>(bits >> 23) + ((bits & 0x7fffffU) != 0 ? 1 : 0);
                e               = max(1, min(253, e));
                scale           = __uint_as_float(static_cast<unsigned>(e) << 23);
                const float inv = __uint_as_float(static_cast<unsigned>(254 - e) << 23);
                code            = static_cast<std::int8_t>(
                    __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
            }
        } else {
            const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
            const int q     = max(-127, min(127, __float2int_rn(v * inv)));
            code            = static_cast<std::int8_t>(q);
            sum             = __reduce_add_sync(0xffffffffU, q);
            scale           = amax / 127.0F;
        }
    }
    codes[task * 32 + lane] = code;
    if (lane == 0) {
        scales[task] = scale;
        if constexpr (!MX) sums[task] = scale * static_cast<float>(sum);
    }
}

// Consume a whole number of aligned sixteen-byte loads per lane. Exchange only
// the peak and the sum of the signed codes.
__global__ __launch_bounds__(128) void pair_s8(const __nv_bfloat16* __restrict__ x,
                                               std::int64_t tasks, std::int8_t* __restrict__ codes,
                                               float* __restrict__ scales,
                                               float* __restrict__ sums) {
    constexpr int Lanes = 2;
    constexpr int width = 16;
    const int part      = threadIdx.x % Lanes;
    const auto task = static_cast<std::int64_t>(blockIdx.x) * (128 / Lanes) + threadIdx.x / Lanes;
    if (task >= tasks) return;
    const unsigned mask = ((1U << Lanes) - 1U) << (threadIdx.x & (32 - Lanes));
    const auto at       = task * 32 + part * width;
    float v[width];
    float peak = 0.0F;
#    pragma unroll
    for (int j = 0; j < width / 8; ++j) {
        const auto w        = *reinterpret_cast<const uint4*>(x + at + 8 * j);
        const unsigned p[4] = {w.x, w.y, w.z, w.w};
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[8 * j + 2 * i]     = __uint_as_float(p[i] << 16);
            v[8 * j + 2 * i + 1] = __uint_as_float(p[i] & 0xffff0000U);
            peak = fmaxf(peak, fmaxf(fabsf(v[8 * j + 2 * i]), fabsf(v[8 * j + 2 * i + 1])));
        }
    }
#    pragma unroll
    for (int i = Lanes / 2; i > 0; i >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, i, Lanes));
    const float inv = peak > 0.0F ? 127.0F / peak : 0.0F;
    int sum         = 0;
    unsigned packed[width / 4];
#    pragma unroll
    for (int i = 0; i < width / 4; ++i) {
        unsigned b[4];
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float q = __fmul_rn(v[4 * i + j], inv);
            b[j]          = static_cast<unsigned>(max(-127, min(127, __float2int_rn(q))));
        }
        packed[i] =
            __byte_perm(__byte_perm(b[0], b[1], 0x40), __byte_perm(b[2], b[3], 0x40), 0x5410);
        sum = __dp4a(static_cast<int>(packed[i]), 0x01010101, sum);
    }
#    pragma unroll
    for (int d = Lanes / 2; d > 0; d >>= 1) sum += __shfl_xor_sync(mask, sum, d, Lanes);
    if (part == 0) {
        const float scale = peak / 127.0F;
        scales[task]      = scale;
        sums[task]        = scale * static_cast<float>(sum);
    }

    *reinterpret_cast<uint4*>(codes + at) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
}

// Two threads per group. Avoid startup on small packs and streaming
// reads plus writes when the buffers cannot fit together in L2.
bool pair_s8_pack(std::int64_t tasks, int sms, std::size_t cache) {
    constexpr int bytes = 32 * (sizeof(__nv_bfloat16) + sizeof(std::int8_t)) + 2 * sizeof(float);
    return sms > 0 && tasks >= 1024LL * sms && static_cast<std::uint64_t>(tasks) <= cache / bytes;
}

template <bool MX>
void launch_short_pack(const void* x, int ldx, int k, int tasks, const MoeW4a8Buffers& out,
                       cudaStream_t stream) {
    const int grid = (tasks + kPackWarps - 1) / kPackWarps;
    auto kernel    = ldx == k && k == out.ld ? warp_pack<MX, true> : warp_pack<MX, false>;
    kernel<<<grid, kPackWarps * 32, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), ldx, k,
                                                 out.ld, tasks, out.codes, out.scales, out.sums);
}
#endif

// One thread per (row, 32-value block of ld): quantize_x_task.
template <bool Flat>
__global__ __launch_bounds__(Flat ? kFlatThreads : 256) void moe_w4a8_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int ld, int rows,
    std::int8_t* __restrict__ codes, float* __restrict__ scales, float* __restrict__ sums) {
    const int blocks = ld / 32;
    const std::int64_t task =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (task >= static_cast<std::int64_t>(rows) * blocks) return;
    if constexpr (Flat) {
        quantize_x_task(x + task * 32, 32, 32, 32, 0, codes + task * 32, scales + task,
                        sums + task);
    } else {
        quantize_x_task(x, ldx, k, ld, task, codes, scales, sums);
    }
}

#ifndef NINFERNO_WITHOUT_NVFP4
// Four lanes take contiguous parts of one G32 block. Using a row
// dimension keeps the padded tail of an MXFP4 expert out of the input.
__global__ __launch_bounds__(96) void packed_mx8(const __nv_bfloat16* __restrict__ x, int ldx,
                                                 int k, int ld, std::int8_t* __restrict__ codes,
                                                 float* __restrict__ scales) {
    const auto row = static_cast<std::int64_t>(blockIdx.y);
    const int b    = blockIdx.x * 24 + threadIdx.x / 4;
    if (b >= ld / 32) return;
    const int lane    = threadIdx.x & 3;
    const auto task   = row * (ld / 32) + b;
    unsigned words[2] = {}, e = 0;
    if (b < k / 32) {
        const auto* p          = x + row * ldx + 32 * b + lane * 8;
        const auto a           = *reinterpret_cast<const uint4*>(p);
        const unsigned data[4] = {a.x, a.y, a.z, a.w};
        float2 v[4];
        float most = 0.0F;
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] =
                make_float2(__uint_as_float(data[i] << 16), __uint_as_float(data[i] & 0xffff0000U));
            most = fmaxf(most, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
        }
        const unsigned mask = 15U << (threadIdx.x & 28);
        most                = fmaxf(most, __shfl_xor_sync(mask, most, 2, 4));
        most                = fmaxf(most, __shfl_xor_sync(mask, most, 1, 4));
        if (most > 0.0F) {
            const unsigned bits = __float_as_uint(most * (1.0F / 448.0F));
            e                   = max(1U, min(253U, (bits >> 23) + ((bits & 0x7fffffU) != 0)));
            const float inv     = __uint_as_float((254U - e) << 23);
            const auto two      = [&](int i) {
                return static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
                    make_float2(v[i].x * inv, v[i].y * inv), __NV_SATFINITE, __NV_E4M3));
            };
            words[0] = two(0) | (two(1) << 16);
            words[1] = two(2) | (two(3) << 16);
        }
    }
    *reinterpret_cast<uint2*>(codes + task * 32 + lane * 8) = make_uint2(words[0], words[1]);
    if (lane == 0) scales[task] = __uint_as_float(e << 23);
}

// Leave packs through one wave (four threads per group), and those
// streaming beyond L2, on the ordinary path.
bool use_packed_mx8(std::int64_t tasks, int sms, std::size_t cache) {
    constexpr int bytes = 32 * (sizeof(__nv_bfloat16) + sizeof(std::int8_t)) + sizeof(float);
    return sms > 0 && tasks > 512LL * sms && static_cast<std::uint64_t>(tasks) <= cache / bytes;
}
#endif

// One thread per (row, 32-value block of ld): E4M3 codes in value order and the block's scale.
template <bool Flat>
__global__ __launch_bounds__(Flat ? kFlatThreads : 256) void moe_mx8_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int k, int ld, int rows,
    std::int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int blocks = ld / 32;
    const std::int64_t task =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (task >= static_cast<std::int64_t>(rows) * blocks) return;
    const int row     = Flat ? 0 : static_cast<int>(task / blocks);
    const int block   = static_cast<int>(task - static_cast<std::int64_t>(row) * blocks);
    unsigned words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float scale       = 0.0F;
    if (Flat || block * 32 < k) {
        float v[32];
        generic::w4a8_load_block(x + static_cast<std::int64_t>(row) * ldx + block * 32, v);
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
        if (amax > 0.0F) {
            // 2^e >= amax / 448: the exponent of amax / 448, one up unless it is a power of two;
            // e in [1, 253] keeps 2^e and 2^-e normal.
            const unsigned bits = __float_as_uint(amax * (1.0F / 448.0F));
            int e               = static_cast<int>(bits >> 23) + ((bits & 0x7fffffU) != 0 ? 1 : 0);
            e                   = max(1, min(253, e));
            scale               = __uint_as_float(static_cast<unsigned>(e) << 23);
            const float inv     = __uint_as_float(static_cast<unsigned>(254 - e) << 23);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[4 * i] * inv, v[4 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[4 * i + 2] * inv, v[4 * i + 3] * inv), __NV_SATFINITE, __NV_E4M3);
                words[i] = static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16);
            }
        }
    }
    auto* dst = reinterpret_cast<uint4*>(codes + static_cast<std::int64_t>(row) * ld + block * 32);
    dst[0]    = make_uint4(words[0], words[1], words[2], words[3]);
    dst[1]    = make_uint4(words[4], words[5], words[6], words[7]);
    scales[task] = scale;
}

} // namespace

void launch_moe_mx8_quantize(const void* x, int ldx, int k, int rows, const MoeW4a8Buffers& out,
                             cudaStream_t stream) {
    if (rows <= 0) return;
    const std::int64_t tasks = static_cast<std::int64_t>(rows) * (out.ld / 32);
#if NINFERNO_BUILD_ARCH >= 80
    if (short_pack(tasks, device_class().sms)) {
        launch_short_pack<true>(x, ldx, k, static_cast<int>(tasks), out, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
#ifndef NINFERNO_WITHOUT_NVFP4
    if (k < out.ld && rows <= 65535 &&
        use_packed_mx8(tasks, device_class().sms, class_l2_bytes(device_class()))) {
        const dim3 grid((out.ld / 32 + 23) / 24, rows);
        packed_mx8<<<grid, 96, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), ldx, k, out.ld,
                                            out.codes, out.scales);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    if (flat_pack(ldx, k, out.ld, tasks)) {
        const auto grid = static_cast<unsigned>((tasks + kFlatThreads - 1) / kFlatThreads);
        moe_mx8_quantize_kernel<true><<<grid, kFlatThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), ldx, k, out.ld, rows, out.codes, out.scales);
    } else {
        const auto grid = static_cast<unsigned>((tasks + 255) / 256);
        moe_mx8_quantize_kernel<false><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x), ldx, k, out.ld, rows, out.codes, out.scales);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_moe_w4a8_quantize(const void* x, int ldx, int k, int rows, const MoeW4a8Buffers& out,
                              cudaStream_t stream) {
    if (rows <= 0) return;
    const std::int64_t tasks = static_cast<std::int64_t>(rows) * (out.ld / 32);
#if NINFERNO_BUILD_ARCH >= 80
    if (short_pack(tasks, device_class().sms)) {
        launch_short_pack<false>(x, ldx, k, static_cast<int>(tasks), out, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (ldx == k && k == out.ld &&
        pair_s8_pack(tasks, device_class().sms, class_l2_bytes(device_class()))) {
        const auto grid = static_cast<unsigned>((tasks + 63) / 64);
        pair_s8<<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), tasks, out.codes,
                                          out.scales, out.sums);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    if (flat_pack(ldx, k, out.ld, tasks)) {
        const auto grid = static_cast<unsigned>((tasks + kFlatThreads - 1) / kFlatThreads);
        moe_w4a8_quantize_kernel<true>
            <<<grid, kFlatThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), ldx, k,
                                                out.ld, rows, out.codes, out.scales, out.sums);
    } else {
        const auto grid = static_cast<unsigned>((tasks + 255) / 256);
        moe_w4a8_quantize_kernel<false>
            <<<grid, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(x), ldx, k, out.ld, rows,
                                       out.codes, out.scales, out.sums);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::moe
