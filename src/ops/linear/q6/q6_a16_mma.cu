#include "ops/linear/q6/q6_launch.h"
#include "core/device_class.h"
#include "ops/linear/q6/q6_mma_launch.cuh"
#include "ops/linear/q6/q6_instances.cuh"

namespace ninferno::ops::detail {

void launch_q6_a16_mma_r64_t40_k128(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T40K128>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_mma_r64_t48_k128(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T48K128>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_mma_r64_t56_k128(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T56K128>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_mma_r64_t64_k128(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T64K128>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_mma_r64_t72_k128(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    const auto p = q6_linear_operands(x, weight);
    const LinearBf16Output y{static_cast<__nv_bfloat16*>(out.data), weight.n};
    // Keep the 64-row scale working set at most 8 KiB. Full weight tiles
    // allow two groups to share a scale load even when the last tokens are masked.
    const int scale_bytes =
        (p.k / Q6RowSplitStorage::kGroupK) * Q6RowSplitStorage::kScaleBytesPerGroup;
    if (p.rows % 64 == 0 && p.k == p.padded_k && scale_bytes <= 128 &&
        device_class().features.mma_bf16_native) {
        return launch_q6_a16_mma<q6_instances::PairedR64T72>(p, y, LinearIdentityEpilogue{},
                                                             stream);
    }
    launch_q6_a16_mma<q6_instances::MmaR64T72K128>(p, y, LinearIdentityEpilogue{}, stream);
}

void launch_q6_a16_mma_r64_t80(const Tensor& x, const Weight& weight, Tensor& out,
                               cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T80>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_mma_r64_t96(const Tensor& x, const Weight& weight, Tensor& out,
                               cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T96>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_mma_r64_t128(const Tensor& x, const Weight& weight, Tensor& out,
                                cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T128>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_mma_r64_t112(const Tensor& x, const Weight& weight, Tensor& out,
                                cudaStream_t stream) {
    const auto operands = q6_linear_operands(x, weight);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), weight.n};
    // The full tile and the capacity tail have different measured warp mappings.
    if (x.ne[1] % 112 == 0)
        launch_q6_a16_mma<q6_instances::MmaR64T112>(operands, output, LinearIdentityEpilogue{},
                                                    stream);
    else
        launch_q6_a16_mma<q6_instances::MmaR64T112Partial>(operands, output,
                                                           LinearIdentityEpilogue{}, stream);
}

void launch_q6_a16_mma_r64_t16_k128(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T16K128>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_mma_r64_t24_k128(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T24K128>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

void launch_q6_a16_mma_r64_t32_k128(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    launch_q6_a16_mma<q6_instances::MmaR64T32K128>(
        q6_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, LinearIdentityEpilogue{},
        stream);
}

} // namespace ninferno::ops::detail
