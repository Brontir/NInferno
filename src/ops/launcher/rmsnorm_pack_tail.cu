#include "ops/launcher/rmsnorm_pack_tail.h"

#include "core/device.h"
#include "ops/kernel/rmsnorm_pack_tail.cuh"

namespace ninferno::ops::detail {

void rmsnorm_pack_tail_launch(const Tensor& input, const Tensor& weight, Tensor& output,
                              cudaStream_t stream) {
    const dim3 grid(input.ne[1] - 1, input.ne[2]);
    const auto* x = static_cast<const __nv_bfloat162*>(input.data);
    const auto* w = static_cast<const __nv_bfloat162*>(weight.data);
    auto* out     = static_cast<__nv_bfloat162*>(output.data);
    if (input.ne[0] == 2048)
        rmsnorm_pack_tail_2048<<<grid, 256, 0, stream>>>(x, w, out, input.ne[1]);
    else
        rmsnorm_pack_tail_kernel<512, 5120><<<grid, 512, 0, stream>>>(x, w, out, input.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
