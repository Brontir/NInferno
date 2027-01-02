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
constexpr int kGatherThreads = 128;
constexpr int kGatherLanes   = 4;
static_assert(kHidden % kGatherLanes == 0);

__global__ __launch_bounds__(kGatherThreads) void gather_ranked_kernel(
    const __nv_bfloat16* __restrict__ expert_out, const int* __restrict__ packed_index,
    const float* __restrict__ route_weights, __nv_bfloat16* __restrict__ out) {
    static_assert(kTopK == 8);
    const int token = blockIdx.x;
    const int h     = (blockIdx.y * kGatherThreads + threadIdx.x) * kGatherLanes;
    if (h >= kHidden) return;
    const auto p0         = load_vec<int4>(packed_index + token * 8);
    const auto p1         = load_vec<int4>(packed_index + token * 8 + 4);
    const auto w0         = load_vec<float4>(route_weights + token * 8);
    const auto w1         = load_vec<float4>(route_weights + token * 8 + 4);
    const int indices[]   = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const float weights[] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float v[kGatherLanes] = {};
#pragma unroll
    for (int r = 0; r < kTopK; r++) {
        const auto* row = expert_out + static_cast<std::int64_t>(indices[r]) * kHidden + h;
        const auto u    = load_vec<uint2>(row);
        const auto lo   = bf16x2_bits_to_float2(u.x);
        const auto hi   = bf16x2_bits_to_float2(u.y);
        v[0]            = fmaf(weights[r], lo.x, v[0]);
        v[1]            = fmaf(weights[r], lo.y, v[1]);
        v[2]            = fmaf(weights[r], hi.x, v[2]);
        v[3]            = fmaf(weights[r], hi.y, v[3]);
    }
    auto* dst = out + static_cast<std::int64_t>(token) * kHidden + h;
    store_vec(dst, make_uint2(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3])));
}
// The ordinary CTA owns all 2816 channels. Use 512-channel
// strips only while at least half the SMs have no work.
bool gather_strips(int tokens) { return tokens <= device_class().sms / 2; }

void launch_reduction(int tokens, const __nv_bfloat16* expert_out, const int* packed_index,
                      const float* route_weights, __nv_bfloat16* out, cudaStream_t stream) {
    if (gather_strips(tokens)) {
        constexpr int per = kGatherLanes * kGatherThreads;
        const dim3 grid(tokens, (kHidden + per - 1) / per);
        gather_ranked_kernel<<<grid, kGatherThreads, 0, stream>>>(expert_out, packed_index,
                                                                  route_weights, out);
    } else {
        reduce_kernel<<<tokens, kHidden / 8, 0, stream>>>(expert_out, packed_index, route_weights,
                                                          out);
    }
    CUDA_CHECK(cudaGetLastError());
}

}
