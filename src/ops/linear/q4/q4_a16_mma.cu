#include "ops/linear/q4/q4_instance_launch.cuh"
#include "core/device_class.h"

namespace ninferno::ops::detail {

void launch_q4_a16_mma_r64_t48(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR64T48K64Wr16Wt16S2A2B2>(x, w, out, stream);
}

void launch_q4_a16_mma_r64_t72(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR64T72K64Wr32Wt24S2A2B2>(x, w, out, stream);
}

void launch_q4_a16_mma_r64_t80(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR64T80K64Wr16Wt40S2A2B1>(x, w, out, stream);
}

void launch_q4_a16_mma_r64_t96(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR64T96K64Wr32Wt16S2A2B1>(x, w, out, stream);
}

void launch_q4_a16_mma_r64_t112(const Tensor& x, const Weight& w, Tensor& out,
                                cudaStream_t stream) {
    // Complete and partial column tiles favor different fragment mappings.
    if (x.ne[1] % 112 == 0) {
        launch_q4_a16_mma_instance<q4_instances::MmaR64T112K64Wr16Wt112S2A2B1>(x, w, out, stream);
    } else {
        launch_q4_a16_mma_instance<q4_instances::MmaR64T112K64Wr32Wt16S2A2B1>(x, w, out, stream);
    }
}

void launch_q4_a16_mma_r64_t120(const Tensor& x, const Weight& w, Tensor& out,
                                cudaStream_t stream) {
    // Complete and partial column tiles favor different fragment mappings.
    if (x.ne[1] % 120 == 0) {
        launch_q4_a16_mma_instance<q4_instances::MmaR64T120K64Wr16Wt120S2A2B1>(x, w, out, stream);
    } else {
        launch_q4_a16_mma_instance<q4_instances::MmaR64T120K64Wr32Wt24S2A2B1>(x, w, out, stream);
    }
}

void launch_q4_a16_mma_r64_t128(const Tensor& x, const Weight& w, Tensor& out,
                                cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR64T128K64Wr64Wt32S2A2B1>(x, w, out, stream);
}

void launch_q4_a16_mma_r32_t32_k128_s2_a2(const Tensor& x, const Weight& w, Tensor& out,
                                          cudaStream_t stream) {
    // A warp owns a full token strip. With two strips, cold weights can
    // favor the staged tile. Wider grids repeat packed reads across CTAs.
    using Direct      = q4_instances::MmaR64T32K64Register;
    const auto strips = div_up(x.ne[1], Direct::kBlockTokens);
    if (strips > 2 && strips <= Direct::kWarps && w.k == w.padded_shape[1] &&
        w.n % Direct::kBlockRows == 0) {
        const auto& device = device_class();
        const auto blocks  = std::int64_t(w.n / Direct::kBlockRows) * strips;
        // Doubling the row strip must leave enough work to assign
        // a second CTA to a majority of SMs.
        if (device.features.mma_bf16_native && device.sms > 0 &&
            blocks > device.sms + device.sms / 2)
            return launch_q4_a16_mma_instance<Direct>(x, w, out, stream);
    }
    launch_q4_a16_mma_instance<q4_instances::MmaR32T32K128S2A2>(x, w, out, stream);
}

void launch_q4_a16_mma_r64_t64_k128_s2_a1(const Tensor& x, const Weight& w, Tensor& out,
                                          cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR64T64K128S2A1>(x, w, out, stream);
}

void launch_q4_a16_mma_r32_t128_k64_s2_a2(const Tensor& x, const Weight& w, Tensor& out,
                                          cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR32T128K64S2A2>(x, w, out, stream);
}

void launch_q4_a16_mma_r32_t32_k64_wr16_wt16_s3_a3_b2(const Tensor& x, const Weight& w, Tensor& out,
                                                      cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR32T32K64Wr16Wt16S3A3B2>(x, w, out, stream);
}

void launch_q4_a16_mma_r32_t64_k64_wr16_wt32_s2_a2_b2(const Tensor& x, const Weight& w, Tensor& out,
                                                      cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR32T64K64Wr16Wt32S2A2B2>(x, w, out, stream);
}

void launch_q4_a16_mma_r32_t64_k64_wr16_wt32_s3_a3_b2(const Tensor& x, const Weight& w, Tensor& out,
                                                      cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR32T64K64Wr16Wt32S3A3B2>(x, w, out, stream);
}

void launch_q4_a16_mma_r64_t64_k64_wr32_wt16_s2_a2_b2(const Tensor& x, const Weight& w, Tensor& out,
                                                      cudaStream_t stream) {
    launch_q4_a16_mma_instance<q4_instances::MmaR64T64K64Wr32Wt16S2A2B2>(x, w, out, stream);
}

} // namespace ninferno::ops::detail
