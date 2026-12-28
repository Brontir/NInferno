#include "ops/launcher/layer_norm.h"

#include "ops/kernel/layer_norm.cuh"
#include "core/device.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninferno::ops::detail {

void layer_norm_launch(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps,
                       Tensor& out, cudaStream_t stream) {
    constexpr int block        = 256;
    constexpr int vision_block = 128;
    const std::int64_t rows    = x.numel() / x.ne[0];
    if (rows > std::numeric_limits<unsigned>::max()) {
        throw std::overflow_error("layer_norm: launch grid exceeds CUDA limit");
    }
    const bool paired = x.ne[0] == 1152 && ((reinterpret_cast<std::uintptr_t>(x.data) |
                                             reinterpret_cast<std::uintptr_t>(weight.data) |
                                             reinterpret_cast<std::uintptr_t>(bias.data) |
                                             reinterpret_cast<std::uintptr_t>(out.data)) &
                                            0x3u) == 0;
    if (paired) {
        constexpr int warps = vision_block / 32;
        const unsigned grid = static_cast<unsigned>((rows + warps - 1) / warps);
        layer_norm_d1152_warp_kernel<vision_block>
            <<<grid, vision_block, 0, stream>>>(static_cast<const __nv_bfloat162*>(x.data),
                                                static_cast<const __nv_bfloat162*>(weight.data),
                                                static_cast<const __nv_bfloat162*>(bias.data),
                                                static_cast<__nv_bfloat162*>(out.data), rows, eps);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    layer_norm_kernel<block><<<static_cast<unsigned>(rows), block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const __nv_bfloat16*>(bias.data), static_cast<__nv_bfloat16*>(out.data),
        x.ne[0], rows, eps);
    CUDA_CHECK(cudaGetLastError());
}

void bias_residual_layer_norm_launch(Tensor& x, const Tensor& projected, const Tensor& branch_bias,
                                     const Tensor& weight, const Tensor& bias, float eps,
                                     Tensor& out, cudaStream_t stream) {
    const auto run = [&]<int D, int Block>() {
        constexpr int per = D == 1152 ? Block / 32 : 1;
        const auto t      = x.ne[1];
        const auto grid   = 1 + (t - 1) / per;
        const auto input  = [](const Tensor& a) {
            return static_cast<const __nv_bfloat16*>(a.data);
        };
        bias_residual_layer_norm_kernel<D, Block><<<grid, Block, 0, stream>>>(
            static_cast<__nv_bfloat16*>(x.data), input(projected), input(branch_bias),
            input(weight), input(bias), eps, static_cast<__nv_bfloat16*>(out.data), t);
    };
    switch (x.ne[0]) {
    case 768:
        run.template operator()<768, 256>();
        break;
    case 1024:
        run.template operator()<1024, 256>();
        break;
    case 1152:
        run.template operator()<1152, 64>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void patch_position_layer_norm_launch(Tensor& x, const Tensor& table, const Tensor& indices,
                                      const Tensor& coefficients, const Tensor& patch_bias,
                                      const Tensor& weight, const Tensor& bias, float eps,
                                      Tensor& out, cudaStream_t stream) {
    const auto run = [&]<int D, int Block>() {
        constexpr int per = D == 1152 ? Block / 32 : 1;
        const int rows    = x.ne[1];
        const auto input  = [](const Tensor& t) {
            return static_cast<const __nv_bfloat16*>(t.data);
        };
        bias_residual_layer_norm_kernel<D, Block, true><<<1 + (rows - 1) / per, Block, 0, stream>>>(
            static_cast<__nv_bfloat16*>(x.data), input(table), input(patch_bias), input(weight),
            input(bias), eps, static_cast<__nv_bfloat16*>(out.data), rows,
            static_cast<const std::int32_t*>(indices.data),
            static_cast<const float*>(coefficients.data));
    };
    switch (x.ne[0]) {
    case 768:
        run.template operator()<768, 256>();
        break;
    case 1024:
        run.template operator()<1024, 256>();
        break;
    case 1152:
        run.template operator()<1152, 64>();
        break;
    case 1280:
        run.template operator()<1280, 256>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
