#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/common/two_warp_projection.cuh"
#include "ops/linear/q8/q8_simt_launch.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_launch.h"

namespace ninferno::ops::detail {
void launch_q8_a16_simt_r8_t4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_simt<q8_instances::SimtR8T4>(
        q8_linear_operands(x, w),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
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
