#include "ops/launcher/rmsnorm_pack_tail.h"

#include "core/device.h"
#include "ops/kernel/rmsnorm_pack_tail.cuh"

namespace ninferno::ops::detail {

void rmsnorm_pack_tail_launch(const Tensor& input, const Tensor& weight, Tensor& output,
                              cudaStream_t stream) {
    constexpr int threads = 512;
    const dim3 grid(input.ne[1] - 1, input.ne[2]);
    const auto launch = [&]<int Rows>() {
        rmsnorm_pack_tail_kernel<threads, Rows>
            <<<grid, threads, 0, stream>>>(static_cast<const __nv_bfloat162*>(input.data),
                                           static_cast<const __nv_bfloat162*>(weight.data),
                                           static_cast<__nv_bfloat162*>(output.data), input.ne[1]);
    };
    if (input.ne[0] == 2048)
        launch.template operator()<2048>();
    else
        launch.template operator()<5120>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
