#include "ops/linear/common/two_warp_projection.cuh"
#include "ops/linear/q4/q4_instance_launch.cuh"

namespace ninferno::ops::detail {

namespace {
struct Q4TwoWarpDecode {
    static __device__ __forceinline__ void load(const Q4LinearOperands& a, std::int64_t chunk,
                                                float (&q)[8]) {
        const auto word  = load_vec<unsigned>(a.codes + chunk * 4);
        const auto scale = load_vec<unsigned short>(a.scales + (chunk / 8) * 2);
        Q4SimtDecodeAtom::decode_eight(word, scale, q);
    }
};
} // namespace

void launch_q4_a16_simt_r4_t4_w2_g8_s2(const Tensor& x, const Weight& w, Tensor& out,
                                       cudaStream_t stream) {
    const auto a = q4_linear_operands(x, w);
    const LinearBf16Output y{static_cast<__nv_bfloat16*>(out.data), w.n};
    validate_q4_operands(a);
    if (try_two_warp_projection<5120, 2, Q4TwoWarpDecode>(a, y, stream)) return;
    launch_q4_a16_simt<q4_instances::SimtR4T4W2G8S2>(a, y, LinearIdentityEpilogue{}, stream);
}

void launch_q4_a16_simt_r4_t1_w2_g8_s2(const Tensor& x, const Weight& w, Tensor& out,
                                       cudaStream_t stream) {
    launch_q4_a16_simt_instance<q4_instances::SimtR4T1W2G8S2>(x, w, out, stream);
}

} // namespace ninferno::ops::detail
