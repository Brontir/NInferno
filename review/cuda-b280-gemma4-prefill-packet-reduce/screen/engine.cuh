#include "ops/gemma4_moe/gemma4_moe_common.cuh"
namespace ninferno::ops::detail::gemma4 {
// ---- reduction ----------------------------------------------------------------------------------
__global__ __launch_bounds__(kHidden /
                             8) void reduce_kernel(const __nv_bfloat16* __restrict__ expert_out,
                                                   const int* __restrict__ packed_index,
                                                   const float* __restrict__ route_weights,
                                                   __nv_bfloat16* __restrict__ out) {
    const int token = static_cast<int>(blockIdx.x);
    const int h     = static_cast<int>(threadIdx.x) * 8;
    float value[8]  = {};
#pragma unroll
    for (int rank = 0; rank < kTopK; ++rank) {
        const int assignment = token * kTopK + rank;
        const float weight   = route_weights[assignment];
        float y[8];
        bf16x8_to_float(
            load_vec<uint4>(expert_out +
                            static_cast<std::int64_t>(packed_index[assignment]) * kHidden + h),
            y);
#pragma unroll
        for (int i = 0; i < 8; ++i) { value[i] = fmaf(weight, y[i], value[i]); }
    }
    const uint4 packed{pack_bf16x2(value[0], value[1]), pack_bf16x2(value[2], value[3]),
                       pack_bf16x2(value[4], value[5]), pack_bf16x2(value[6], value[7])};
    store_vec(out + static_cast<std::int64_t>(token) * kHidden + h, packed);
}

// Eight assignments per token, 256-byte-aligned metadata planes.
// Every warp reads the same four packets. Each lane accumulates
// a disjoint range of output channels, in the original rank order.
template <int Threads, int Lanes>
__global__ __launch_bounds__(Threads) void gather_ranked(
    const __nv_bfloat16* __restrict__ expert_out, const int* __restrict__ packed_index,
    const float* __restrict__ route_weights, __nv_bfloat16* __restrict__ out) {
    static_assert(kTopK == 8);
    const int token = blockIdx.x;
    const int h     = (blockIdx.y * Threads + threadIdx.x) * Lanes;
    if (h >= kHidden) return;
    const auto p0         = load_vec<int4>(packed_index + token * 8);
    const auto p1         = load_vec<int4>(packed_index + token * 8 + 4);
    const auto w0         = load_vec<float4>(route_weights + token * 8);
    const auto w1         = load_vec<float4>(route_weights + token * 8 + 4);
    const int indices[]   = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const float weights[] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float v[Lanes]        = {};
#pragma unroll
    for (int r = 0; r < kTopK; r++) {
        const auto* row = expert_out + static_cast<std::int64_t>(indices[r]) * kHidden + h;
        if constexpr (Lanes == 8) {
            const auto u       = load_vec<uint4>(row);
            const unsigned p[] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const auto f = bf16x2_bits_to_float2(p[j]);
                v[2 * j]     = fmaf(weights[r], f.x, v[2 * j]);
                v[2 * j + 1] = fmaf(weights[r], f.y, v[2 * j + 1]);
            }
        } else {
            const auto u  = load_vec<uint2>(row);
            const auto lo = bf16x2_bits_to_float2(u.x);
            const auto hi = bf16x2_bits_to_float2(u.y);
            v[0]          = fmaf(weights[r], lo.x, v[0]);
            v[1]          = fmaf(weights[r], lo.y, v[1]);
            v[2]          = fmaf(weights[r], hi.x, v[2]);
            v[3]          = fmaf(weights[r], hi.y, v[3]);
        }
    }
    auto* dst = out + static_cast<std::int64_t>(token) * kHidden + h;
    if constexpr (Lanes == 8) {
        store_vec(dst, make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                                  pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7])));
    } else {
        store_vec(dst, make_uint2(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3])));
    }
}}
