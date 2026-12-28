#include "core/weight.h"
#include "ops/linear_pair/q8/q8_pair_kernels.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {

constexpr int kRows          = 1024;
constexpr int kHidden        = 2048;
constexpr int kGroupsPerRow  = kHidden / 32;
constexpr int kValuesPerLane = 8;

template <int RowsPerCta>
__global__ __launch_bounds__(RowsPerCta * 32, 2) void q8_pair_k2048_decode_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ first_codes,
    const std::uint8_t* __restrict__ first_scales, const std::uint8_t* __restrict__ second_codes,
    const std::uint8_t* __restrict__ second_scales, __nv_bfloat16* __restrict__ first_out,
    __nv_bfloat16* __restrict__ second_out) {
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int row        = static_cast<int>(blockIdx.x) * RowsPerCta + warp;
    const auto* code_a   = first_codes + static_cast<std::int64_t>(row) * kHidden;
    const auto* code_b   = second_codes + static_cast<std::int64_t>(row) * kHidden;
    const auto* scales_a = first_scales + static_cast<std::int64_t>(row) * kGroupsPerRow * 2;
    const auto* scales_b = second_scales + static_cast<std::int64_t>(row) * kGroupsPerRow * 2;

    float first  = 0.0f;
    float second = 0.0f;
#pragma unroll
    for (int phase = 0; phase < kHidden / (32 * kValuesPerLane); ++phase) {
        const int offset = (phase * 32 + lane) * kValuesPerLane;
        // Four adjacent lanes share the same scale address.
        const int scale_offset        = (phase * 8 + lane / 4) * 2;
        const auto scale_a            = __half2float(load_vec<__half>(scales_a + scale_offset));
        const auto scale_b            = __half2float(load_vec<__half>(scales_b + scale_offset));
        const uint2 a                 = load_vec<uint2>(code_a + offset);
        const uint2 b                 = load_vec<uint2>(code_b + offset);
        const uint4 xv                = load_vec<uint4>(x + offset);
        const unsigned activations[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            auto decode = [&](uint2 q) {
                // At 1152, FP16 has unit spacing. Flip the sign bit of
                // each byte in the mantissa and subtract 1152 exactly.
                constexpr unsigned bias = 0x64806480u;
                const unsigned v        = (p < 2 ? q.x : q.y) >> (16 * (p & 1));
                const auto bits         = bias ^ __byte_perm(v, 0, 0x4140);
                return __hsub2(half2_from_bits(bits), half2_from_bits(bias));
            };
            const auto codes_a = decode(a);
            const auto codes_b = decode(b);
            const auto values  = bf16x2_bits_to_float2(activations[p]);
            first              = fmaf(__low2float(codes_a) * scale_a, values.x, first);
            second             = fmaf(__low2float(codes_b) * scale_b, values.x, second);
            first              = fmaf(__high2float(codes_a) * scale_a, values.y, first);
            second             = fmaf(__high2float(codes_b) * scale_b, values.y, second);
        }
    }

    first  = warp_reduce_sum(first);
    second = warp_reduce_sum(second);
    if (lane == 0) {
        first_out[row]  = __float2bfloat16_rn(first);
        second_out[row] = __float2bfloat16_rn(second);
    }
}

template <int RowsPerCta>
void launch_decode(const Tensor& x, const Weight& first_weight, const Weight& second_weight,
                   Tensor& first_out, Tensor& second_out, cudaStream_t stream) {
    if (x.ne[0] != kHidden || x.ne[1] != 1 || first_out.ne[0] != kRows || first_out.ne[1] != 1 ||
        second_out.ne[0] != kRows || second_out.ne[1] != 1 || first_weight.n != kRows ||
        first_weight.k != kHidden || second_weight.n != kRows || second_weight.k != kHidden) {
        throw std::invalid_argument("Q8 pair decode requires [1024,2048] and T=1");
    }
    static_assert((kRows % RowsPerCta) == 0);
    q8_pair_k2048_decode_kernel<RowsPerCta><<<kRows / RowsPerCta, RowsPerCta * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const std::uint8_t*>(first_weight.qdata),
        static_cast<const std::uint8_t*>(first_weight.scales),
        static_cast<const std::uint8_t*>(second_weight.qdata),
        static_cast<const std::uint8_t*>(second_weight.scales),
        static_cast<__nv_bfloat16*>(first_out.data), static_cast<__nv_bfloat16*>(second_out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void q8_pair_decode_r4_launch(const Tensor& x, const Weight& first_weight,
                              const Weight& second_weight, Tensor& first_out, Tensor& second_out,
                              cudaStream_t stream) {
    launch_decode<4>(x, first_weight, second_weight, first_out, second_out, stream);
}

void q8_pair_decode_r8_launch(const Tensor& x, const Weight& first_weight,
                              const Weight& second_weight, Tensor& first_out, Tensor& second_out,
                              cudaStream_t stream) {
    launch_decode<8>(x, first_weight, second_weight, first_out, second_out, stream);
}

void q8_pair_decode_r16_launch(const Tensor& x, const Weight& first_weight,
                               const Weight& second_weight, Tensor& first_out, Tensor& second_out,
                               cudaStream_t stream) {
    launch_decode<16>(x, first_weight, second_weight, first_out, second_out, stream);
}

} // namespace ninferno::ops::detail
