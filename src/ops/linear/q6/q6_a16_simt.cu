#include "ops/linear/q6/q6_launch.h"
#include "ops/linear/q6/q6_simt_launch.cuh"
#include "ops/linear/q6/q6_instances.cuh"

namespace ninferno::ops::detail {
namespace {
// The entire tile fits in one warp per row. A phase reads 256 codes
// and their high bits, then reuses eight decoded values per lane across
// all tokens. No shared-memory handoff or partial stage is necessary.
template <int T>
__global__ __launch_bounds__(256) void q6_a16_live_kernel(Q6LinearOperands a, LinearBf16Output y) {
    const int lane          = threadIdx.x & 31;
    const int row           = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int phases        = a.k / 256;
    const std::int64_t code = std::int64_t(row) * (a.padded_k / 8) + lane;
    float acc[T]            = {};
#pragma unroll 2
    for (int i = 0; i < phases; ++i) {
        const int off     = i * 32;
        const auto packed = load_vec<unsigned>(a.codes + (code + off) * 4);
        const auto high   = load_vec<unsigned short>(a.high + (code + off) * 2);
        const auto scale  = load_vec<unsigned short>(a.scales + ((code + off) >> 3) * 2);
        float q[8];
        Q6SimtDecodeAtom::decode_eight(packed, high, scale, q);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const auto v     = load_vec<uint4>(a.x + std::int64_t(t) * a.k + (lane + off) * 8);
            const float2 x[] = {bf16x2_bits_to_float2(v.x), bf16x2_bits_to_float2(v.y),
                                bf16x2_bits_to_float2(v.z), bf16x2_bits_to_float2(v.w)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[t] = fmaf(q[j * 2], x[j].x, acc[t]);
                acc[t] = fmaf(q[j * 2 + 1], x[j].y, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sum = warp_reduce_sum(acc[t]);
        if (lane == 0) y.store(row, t, sum);
    }
}

template <class Schedule>
void launch_q6_one_tile(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    constexpr int T = Schedule::kBlockTokens;
    static_assert(Schedule::kBlockRows == 8 && Schedule::kWarpsPerRow == 1);
    const auto a = q6_linear_operands(x, weight);
    const LinearBf16Output y{static_cast<__nv_bfloat16*>(out.data), weight.n};
    if (a.tokens == T && a.k % 256 == 0 && a.rows % 8 == 0) {
        validate_q6_operands(a);
        q6_a16_live_kernel<T><<<a.rows / 8, 256, 0, stream>>>(a, y);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    launch_q6_a16_simt<Schedule>(a, y, LinearIdentityEpilogue{}, stream);
}
} // namespace


void launch_q6_a16_simt_r8_t4(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream) {
    launch_q6_one_tile<q6_instances::SimtR8T4>(x, weight, out, stream);
}

void launch_q6_a16_gemv_r4_w2_g16(const Tensor& x, const Weight& weight, Tensor& out,
                                  cudaStream_t stream) {
    launch_q6_a16_gemv<q6_instances::GemvR4W2G16>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_simt_r8_t5(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream) {
    launch_q6_one_tile<q6_instances::SimtR8T5>(x, weight, out, stream);
}

void launch_q6_a16_simt_r8_t6(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream) {
    launch_q6_one_tile<q6_instances::SimtR8T6>(x, weight, out, stream);
}

} // namespace ninferno::ops::detail
