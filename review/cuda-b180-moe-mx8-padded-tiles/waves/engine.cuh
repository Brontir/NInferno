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

// The grouped experts of an NVFP4 bank on the four-bit tensor cores, the activation as the sum of
// two NVFP4 rows (sm_120a).
//
//   * The quantizer writes a row x as f^-1 (q1 s1 + q2 s2): a power of two f for the whole row, and
//     per sixteen values two E2M1 codes with an E4M3 scale each. The second pair is of what the
//     first left over, and of a few pairs of scales the one with the least error is kept, so an
//     activation keeps about as much as eight bits keep.
//   * A CTA is a job of up to 128 slots against 256 weight rows, on 4 x 4 warps: what bounds the
//     call is the bytes that the SMs take from L2, and a CTA reads its rows and slots once for all
//     their products. The weights of a K step of 128 are staged once and multiplied with both rows
//     of the activation. Of a gated expert the 256 rows are 128 gate and 128 up rows, and a warp
//     has both of its output rows.
//   * A K of an odd number of 64s ends in half a step: its other half is zeros.
//   * Every sum runs over K in one order, first row before second, whatever the job.
#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/generic/generic_w4a8.cuh"
#include "ops/moe/moe_gemm.cuh"

#include <stdexcept>

#ifndef NINFERNO_WITHOUT_NVFP4
#    include "ops/fp4_pairs/nvfp4_a4_terms.cuh"
#endif

namespace ninferno::ops::detail::moe {

#ifndef NINFERNO_WITHOUT_NVFP4
namespace {

constexpr int kSlots = kMoeA4x2Slots, kTileRows = 256;
constexpr int kWarpsM = 4, kWarpsN = 4, kThreads = kWarpsM * kWarpsN * 32;
constexpr int kMmaM = kSlots / kWarpsM / 16, kMmaN = kTileRows / kWarpsN / 8;
constexpr int kTerms      = kNvfp4Terms;
constexpr int kStepK      = 128;
constexpr int kStages     = 2;          // K steps in shared memory: one multiplied, one on its way
constexpr int kCodeBytes  = kStepK / 2; // a row's codes of one K step
constexpr int kPieces     = kCodeBytes / 16;
constexpr int kScaleSteps = 2; // the K steps that 32 bytes of a slot's scales serve

// ---- the activation ----------------------------------------------------------------------------

// A CTA a row: its largest value first, then a thread a group of sixteen. Past K the plane holds
// zeros up to `ld`.
__global__ __launch_bounds__(256) void stock_a4x2(const __nv_bfloat16* __restrict__ x,
                                                                int ldx, int k, int ld,
                                                                std::uint8_t* __restrict__ codes,
                                                                std::uint8_t* __restrict__ scales,
                                                                float* __restrict__ factors) {
    __shared__ float part[8];
    const int tid = threadIdx.x, warp = tid >> 5, groups = k / 16;
    const std::int64_t row = blockIdx.x;
    const auto load        = [&](int group, float2(&v)[8]) {
        const __nv_bfloat16* from = x + row * ldx + group * 16;
        const uint4 a = load_vec<uint4>(from), b = load_vec<uint4>(from + 8);
        const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#    pragma unroll
        for (int p = 0; p < 8; ++p) { v[p] = bf16x2_bits_to_float2(words[p]); }
    };
    float most = 0.0F;
    float2 v[8];
#    pragma unroll 1
    for (int g = tid; g < groups; g += 256) {
        load(g, v);
#    pragma unroll
        for (int p = 0; p < 8; ++p) { most = fmaxf(most, fmaxf(fabsf(v[p].x), fabsf(v[p].y))); }
    }
#    pragma unroll
    for (int s = 16; s > 0; s >>= 1) { most = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, s)); }
    if ((tid & 31) == 0) { part[warp] = most; }
    __syncthreads();
#    pragma unroll
    for (int w = 0; w < 8; ++w) { most = fmaxf(most, part[w]); }
    const auto [factor, inverse] = nvfp4_term_factor(most);
    const int stride    = ld / 32;
#    pragma unroll 1
    for (int g = tid; g < ld / 16; g += 256) {
        const bool live = g < groups;
        if (live) { load(g, v); }
#    pragma unroll
        for (int p = 0; p < 8; ++p) {
            v[p] = {live ? v[p].x * factor : 0.0F, live ? v[p].y * factor : 0.0F};
        }
        Nvfp4QuantizedK16 terms[kTerms]{};
        if (live) { take_terms(v, terms); }
#    pragma unroll
        for (int term = 0; term < kTerms; ++term) {
            const Nvfp4QuantizedK16& q = terms[term];
            store_vec(codes + row * ld + term * (ld / 2) + g * 8,
                      make_uint2(q.codes_lo, q.codes_hi));
            // The scales of a K step lie together, both rows', for a CTA to fetch whole sectors.
            scales[row * stride * 4 + (g / 4) * 8 + term * 4 + g % 4] = q.scale;
        }
    }
    if (tid == 0) { factors[row * stride] = inverse; }
}

// A CTA a row: its largest value first, then a thread a group of sixteen. Past K the plane holds
// zeros up to `ld`.
template <bool Keep>
__global__ __launch_bounds__(256) void moe_a4x2_quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                                                int ldx, int k, int ld,
                                                                std::uint8_t* __restrict__ codes,
                                                                std::uint8_t* __restrict__ scales,
                                                                float* __restrict__ factors) {
    __shared__ unsigned part[8];
    const int tid = threadIdx.x, warp = tid >> 5, groups = k / 16;
    const std::int64_t row = blockIdx.x;
    const auto load        = [&](int group, float2(&v)[8]) {
        const __nv_bfloat16* from = x + row * ldx + group * 16;
        const uint4 a = load_vec<uint4>(from), b = load_vec<uint4>(from + 8);
        const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#    pragma unroll
        for (int p = 0; p < 8; ++p) { v[p] = bf16x2_bits_to_float2(words[p]); }
    };
    float most = 0.0F;
    float2 v[8];
    const auto sample = [&](int g) {
        load(g, v);
#    pragma unroll
        for (int p = 0; p < 8; ++p) { most = fmaxf(most, fmaxf(fabsf(v[p].x), fabsf(v[p].y))); }
    };
    // Up to 4,096 values fit in one group per thread. Keep that group
    // through the peak reduction instead of reading the same row twice.
    if constexpr (Keep) {
        if (tid < groups) sample(tid);
    } else {
#    pragma unroll 1
        for (int g = tid; g < groups; g += 256) sample(g);
    }
    const int lane      = tid & 31;
    const unsigned peak = __reduce_max_sync(0xffffffffU, __float_as_uint(most));
    if (lane == 0) part[warp] = peak;
    __syncthreads();
    const unsigned row_max =
        __reduce_max_sync(0xffffffffU, lane < blockDim.x / 32 ? part[lane] : 0U);
    const auto [factor, inverse] = nvfp4_term_factor(__uint_as_float(row_max));
    const int stride             = ld / 32;
    const auto emit              = [&](int g) {
        const bool live = g < groups;
        if constexpr (!Keep) {
            if (live) load(g, v);
        }
#    pragma unroll
        for (int p = 0; p < 8; ++p) {
            v[p] = {live ? v[p].x * factor : 0.0F, live ? v[p].y * factor : 0.0F};
        }
        Nvfp4QuantizedK16 terms[kTerms]{};
        if (live) { take_terms(v, terms); }
#    pragma unroll
        for (int term = 0; term < kTerms; ++term) {
            const Nvfp4QuantizedK16& q = terms[term];
            store_vec(codes + row * ld + term * (ld / 2) + g * 8,
                      make_uint2(q.codes_lo, q.codes_hi));
            // The scales of a K step lie together, both rows', for a CTA to fetch whole sectors.
            scales[row * stride * 4 + (g / 4) * 8 + term * 4 + g % 4] = q.scale;
        }
    };
    if constexpr (Keep) {
        if (tid < ld / 16) emit(tid);
    } else {
#    pragma unroll 1
        for (int g = tid; g < ld / 16; g += 256) emit(g);
    }
    if (tid == 0) { factors[row * stride] = inverse; }
}

// Four lanes take contiguous parts of one G32 block. Using a row
// dimension keeps the padded tail of an MXFP4 expert out of the input.
__global__ __launch_bounds__(128) void packed_mx8(const __nv_bfloat16* __restrict__ x, int ldx,
                                                  int k, int ld, std::int8_t* __restrict__ codes,
                                                  float* __restrict__ scales) {
    const auto row = static_cast<std::int64_t>(blockIdx.y);
    const int b    = blockIdx.x * 32 + threadIdx.x / 4;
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
#pragma unroll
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
__global__ __launch_bounds__(128) void pair_mx8(const __nv_bfloat16* __restrict__ x, int ldx, int k,
                                                int ld, std::int8_t* __restrict__ codes,
                                                float* __restrict__ scales) {
    const auto row = static_cast<std::int64_t>(blockIdx.y);
    const int b    = blockIdx.x * 64 + threadIdx.x / 2;
    if (b >= ld / 32) return;
    const int lane    = threadIdx.x & 1;
    const auto task   = row * (ld / 32) + b;
    unsigned words[4] = {}, e = 0;
    if (b < k / 32) {
        const auto* p          = x + row * ldx + 32 * b + lane * 16;
        const auto a           = *reinterpret_cast<const uint4*>(p);
        const auto c           = *reinterpret_cast<const uint4*>(p + 8);
        const unsigned data[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        float2 v[8];
        float most = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] =
                make_float2(__uint_as_float(data[i] << 16), __uint_as_float(data[i] & 0xffff0000U));
            most = fmaxf(most, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
        }
        const unsigned mask = 3U << (threadIdx.x & 30);
        most                = fmaxf(most, __shfl_xor_sync(mask, most, 1, 2));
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
            words[2] = two(4) | (two(5) << 16);
            words[3] = two(6) | (two(7) << 16);
        }
    }
    *reinterpret_cast<uint4*>(codes + task * 32 + lane * 16) =
        make_uint4(words[0], words[1], words[2], words[3]);
    if (lane == 0) scales[task] = __uint_as_float(e << 23);
}

template <int Threads>
__global__ __launch_bounds__(Threads) void partial_mx8(const __nv_bfloat16* __restrict__ x, int ldx,
                                                       int k, int ld,
                                                       std::int8_t* __restrict__ codes,
                                                       float* __restrict__ scales) {
    const auto row = static_cast<std::int64_t>(blockIdx.y);
    const int b    = blockIdx.x * (Threads / 4) + threadIdx.x / 4;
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
#pragma unroll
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

}
#endif
}
