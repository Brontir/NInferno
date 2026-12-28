#include "ops/linear_add/q5/q5_linear_add_kernels.h"
#include "core/device_class.h"
#include "ops/linear/q5/q5_instances.cuh"
#include "ops/linear/q5/q5_sliced_k_launch.cuh"


namespace ninferno::ops::detail {
namespace {
template <class Schedule>
void launch_sliced(const Tensor& x, const Weight& w, Tensor& residual, cudaStream_t stream) {
    auto* data        = static_cast<__nv_bfloat16*>(residual.data);
    const auto stride = std::int64_t(residual.nb[1] / sizeof(__nv_bfloat16));
    launch_q5_a16_sliced_k_mma<Schedule>(q5_linear_operands(x, w),
                                         LinearBf16StridedOutput{data, stride, 0},
                                         LinearResidualAddEpilogue{{data, stride, 0}}, stream);
}

template <int Blocks>
using ResidualRefill = Q5A16SlicedKMmaSchedule<32, 32, 4, 1, Cache::cg, Cache::ca, Blocks, 0, 32,
                                               Q5SlicedKReduction::Linear, true>;
} // namespace

void q5_linear_add_sliced_r16_t8_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                        cudaStream_t stream) {
    launch_sliced<q5_instances::SlicedR16T8W4S2>(x, w, residual, stream);
}

// Verify widths: the 8-token tile staging four activation columns (its B fragments past the call's
// tokens are zero) with K split over eight warps, against the split2 SIMT whose cost grows with
// every column. Qwen3.8-27B MTP3 at 24K, decode tok/s: RTX 5090 170.0 -> 186.4 /
// 186.7 (four K-warps 186.8 / 185.8), RTX 4090 107.6 -> 118.4 (four K-warps 107.5).
void q5_linear_add_sliced_r16_t8_c4_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                           cudaStream_t stream) {
    launch_sliced<Q5A16SlicedKMmaSchedule<16, 8, 8, 2, Cache::cg, Cache::ca, 2, 0, 4>>(
        x, w, residual, stream);
}

void q5_linear_add_sliced_r16_t16_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                         cudaStream_t stream) {
    launch_sliced<q5_instances::SlicedR16T16W4S2>(x, w, residual, stream);
}

void q5_linear_add_sliced_r16_t24_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                         cudaStream_t stream) {
    launch_sliced<q5_instances::SlicedR16T24W4S2>(x, w, residual, stream);
}

void q5_linear_add_sliced_r32_t32_w4_s2_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                               cudaStream_t stream) {
    launch_sliced<q5_instances::SlicedR32T32W4S2>(x, w, residual, stream);
}

void q5_linear_add_sliced_r32_t24_pairwise_launch(const Tensor& x, const Weight& w,
                                                  Tensor& residual, cudaStream_t stream) {
    launch_sliced<q5_instances::SlicedR32T24W4S2Pairwise>(x, w, residual, stream);
}

void q5_linear_add_sliced_r32_t32_w4_s1_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                               cudaStream_t stream) {
    if (x.ne[1] % 32 != 0 && w.n % 32 == 0 && w.k == w.padded_shape[1] && w.k % 256 == 0 &&
        aligned_to(w.scales, 8)) {
        const auto& device = device_class();
        const auto grid    = static_cast<std::int64_t>(w.n / 32) * div_up(x.ne[1], 32);
        if (device.features.mma_bf16_native && device.sms > 0 && grid > device.wave(2)) {
            // Moving activations to registers can reduce residency from three
            // CTAs to two. Relax the register cap only if the resulting waves
            // need fewer CTA slots per SM, including the incomplete last wave.
            const auto slots = [&](int blocks) {
                return blocks * div_up(grid, device.wave(blocks));
            };
            if (slots(2) < slots(3))
                return launch_sliced<ResidualRefill<2>>(x, w, residual, stream);
            return launch_sliced<ResidualRefill<3>>(x, w, residual, stream);
        }
    }
    launch_sliced<q5_instances::SlicedR32T32W4S1>(x, w, residual, stream);
}

void q5_linear_add_sliced_r32_t32_w2_s2_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                               cudaStream_t stream) {
    launch_sliced<q5_instances::SlicedR32T32W2S2>(x, w, residual, stream);
}

void q5_linear_add_sliced_r32_t64_w2_s1_launch(const Tensor& x, const Weight& w, Tensor& residual,
                                               cudaStream_t stream) {
    launch_sliced<q5_instances::SlicedR32T64W2S1>(x, w, residual, stream);
}
} // namespace ninferno::ops::detail
