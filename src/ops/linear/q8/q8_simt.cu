#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/common/two_warp_projection.cuh"
#include "ops/linear/q8/q8_simt_launch.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_launch.h"

namespace ninferno::ops::detail {
namespace {

// One warp owns the row. The four consumers of a G32 scale ask
// for it together. No other lane needs a copy of these eight codes.
template <int Columns, bool WholePhases>
__device__ __forceinline__ void q8_register_columns(Q8LinearOperands a, LinearBf16Output out,
                                                    int row, int token) {
    const int lane    = threadIdx.x & 31;
    const auto* code  = a.codes + static_cast<std::int64_t>(row) * a.padded_k;
    const auto* scale = a.scales + static_cast<std::int64_t>(row) * (a.padded_k / 16);
    const auto* x     = a.x + static_cast<std::int64_t>(token) * a.k;
    float sums[Columns]{};
    const auto step = [&](int k) {
        const uint2 bytes = load_ldg<uint2>(code + k);
        const float d =
            __half2float(__ushort_as_half(load_ldg<std::uint16_t>(scale + (k / 32) * 2)));
        float weights[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned z = (j < 4 ? bytes.x : bytes.y) >> ((j & 3) * 8);
            weights[j]       = static_cast<float>(static_cast<std::int8_t>(z)) * d;
        }
#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            const uint4 b = load_ldg<uint4>(x + static_cast<std::int64_t>(t) * a.k + k);
            const float2 v[]{bf16x2_bits_to_float2(b.x), bf16x2_bits_to_float2(b.y),
                             bf16x2_bits_to_float2(b.z), bf16x2_bits_to_float2(b.w)};
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sums[t] = fmaf(weights[j], (j & 1) ? v[j / 2].y : v[j / 2].x, sums[t]);
        }
    };
    const int phases = a.k / 256;
#pragma unroll 4
    for (int p = 0; p < phases; ++p) step(p * 256 + lane * 8);
    if constexpr (!WholePhases) {
        // K is a multiple of 64. Every participating lane owns all eight bytes.
        const int k = phases * 256 + lane * 8;
        if (k < a.k) step(k);
    }
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float val = warp_reduce_sum(sums[t]);
        if (lane == 0) out.store(row, token + t, val);
    }
}

template <int Last, bool WholePhases>
__global__ __launch_bounds__(256) void q8_register_tiles(Q8LinearOperands a, LinearBf16Output out,
                                                         int token_begin) {
    const int row   = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int token = token_begin + blockIdx.y * 4;
    if constexpr (Last < 4) {
        if (a.tokens - token < 4) {
            q8_register_columns<Last, WholePhases>(a, out, row, token);
            return;
        }
    }
    q8_register_columns<4, WholePhases>(a, out, row, token);
}

void launch_q8_register_tiles(Q8LinearOperands a, LinearBf16Output out, cudaStream_t stream) {
    validate_q8_operands(a);
    for_each_token_slice(a.tokens, 4, [&](int begin, int count) {
        const dim3 grid(a.rows / 8, div_up(count, 4));
        const auto launch = [&]<int Last>() {
            if (a.k % 256 == 0)
                q8_register_tiles<Last, true><<<grid, 256, 0, stream>>>(a, out, begin);
            else
                q8_register_tiles<Last, false><<<grid, 256, 0, stream>>>(a, out, begin);
            CUDA_CHECK(cudaGetLastError());
        };
        switch (count % 4) {
        case 1:
            launch.template operator()<1>();
            break;
        case 2:
            launch.template operator()<2>();
            break;
        case 3:
            launch.template operator()<3>();
            break;
        default:
            launch.template operator()<4>();
            break;
        }
    });
}

} // namespace

void launch_q8_a16_simt_r8_t4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    // With several tiles in flight, an incomplete final column group should not
    // constrain the earlier groups. The single-tile and split-pair paths remain staged.
    const auto a = q8_linear_operands(x, w);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    if (a.tokens > 4 && a.rows % 8 == 0 && a.k % 64 == 0) {
        launch_q8_register_tiles(a, output, stream);
        return;
    }
    launch_q8_a16_simt<q8_instances::SimtR8T4>(a, output, LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_simt_r8_t8(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_simt<q8_instances::SimtR8T8>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

namespace {
struct Q8TwoWarpDecode {
    static __device__ __forceinline__ void load(const Q8LinearOperands& a, std::int64_t chunk,
                                                float (&q)[8]) {
        const auto word = load_vec<uint2>(a.codes + chunk * 8);
        const float scale =
            __half2float(__ushort_as_half(load_vec<unsigned short>(a.scales + (chunk / 4) * 2)));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const auto v = (i < 4 ? word.x : word.y) >> ((i & 3) * 8);
            q[i]         = float(static_cast<std::int8_t>(v)) * scale;
        }
    }
};
} // namespace

void launch_q8_a16_simt_r4_t4_w2_g16_s2(const Tensor& x, const Weight& w, Tensor& out,
                                        cudaStream_t stream) {
    const auto a = q8_linear_operands(x, w);
    const LinearBf16Output y{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    validate_q8_operands(a);
    if (try_two_warp_projection<Q8N1024K5120::kInputRows, 1, Q8TwoWarpDecode>(a, y, stream)) return;
    launch_q8_a16_simt<q8_instances::SimtR4T4W2G16S2>(a, y, LinearIdentityEpilogue{}, stream);
}
} // namespace ninferno::ops::detail
