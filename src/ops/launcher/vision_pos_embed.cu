#include "ops/launcher/vision_pos_embed.h"

#include "ops/common/math.h"
#include "ops/launcher/add_bias.h"
#include "ops/kernel/vision_pos_embed.cuh"
#include "core/device.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ninferno::ops::detail {
namespace {

constexpr int kD1152Pairs         = 1152 / 2;
constexpr int kSmallPTargetBlocks = 4096;
constexpr int kWarpPairs          = 32;

int small_p_tiles(int patches) {
    return std::min(div_up(kD1152Pairs, kWarpPairs),
                    std::max(1, div_up(kSmallPTargetBlocks, patches)));
}

} // namespace

void vision_pos_embed_add_launch(const Tensor& table, const Tensor& indices, const Tensor& weights,
                                 Tensor& x, cudaStream_t stream) {
    constexpr int block = 128;
    const bool paired =
        x.ne[0] == 1152 &&
        ((reinterpret_cast<std::uintptr_t>(table.data) | reinterpret_cast<std::uintptr_t>(x.data)) &
         0x3u) == 0;
    if (paired) {
        if (x.ne[1] < 1024) {
            const int tiles     = small_p_tiles(x.ne[1]);
            const unsigned grid = static_cast<unsigned>(x.ne[1] * tiles);
            vision_pos_embed_add_d1152_warp_kernel<<<grid, 32, 0, stream>>>(
                static_cast<const __nv_bfloat162*>(table.data),
                static_cast<const std::int32_t*>(indices.data),
                static_cast<const float*>(weights.data), static_cast<__nv_bfloat162*>(x.data),
                x.ne[1], tiles);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        vision_pos_embed_add_d1152_kernel<block>
            <<<static_cast<unsigned>(x.ne[1]), block, 0, stream>>>(
                static_cast<const __nv_bfloat162*>(table.data),
                static_cast<const std::int32_t*>(indices.data),
                static_cast<const float*>(weights.data), static_cast<__nv_bfloat162*>(x.data),
                x.ne[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int64_t n = x.numel();
    const int grid       = static_cast<int>(std::min<std::int64_t>(
        div_up(n, static_cast<std::int64_t>(block)), std::numeric_limits<int>::max()));
    vision_pos_embed_add_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(table.data),
        static_cast<const std::int32_t*>(indices.data), static_cast<const float*>(weights.data),
        static_cast<__nv_bfloat16*>(x.data), x.ne[0], x.ne[1], table.ne[1], n);
    CUDA_CHECK(cudaGetLastError());
}

void vision_pos_embed_add_bias_launch(const Tensor& table, const Tensor& indices,
                                      const Tensor& weights, const Tensor& bias, Tensor& x,
                                      cudaStream_t stream) {
    const auto addresses = reinterpret_cast<std::uintptr_t>(table.data) |
                           reinterpret_cast<std::uintptr_t>(bias.data) |
                           reinterpret_cast<std::uintptr_t>(x.data);
    if ((x.ne[0] & 1) != 0 || (addresses & (alignof(__nv_bfloat162) - 1)) != 0) {
        add_bias_launch(bias, x, stream);
        vision_pos_embed_add_launch(table, indices, weights, x, stream);
        return;
    }
    const auto launch = [&]<int Pairs, int Block>() {
        using Pack       = Bf16PairPack<Pairs>;
        const int groups = x.ne[0] / (2 * Pairs);
        const dim3 grid(div_up(groups, Block), std::min(x.ne[1], 65535));
        vision_pos_embed_add_bias_kernel<<<grid, Block, 0, stream>>>(
            static_cast<const Pack*>(table.data), static_cast<const std::int32_t*>(indices.data),
            static_cast<const float*>(weights.data), static_cast<const Pack*>(bias.data),
            static_cast<Pack*>(x.data), groups, x.ne[1]);
    };
    // Share each corner lookup across adjacent features once the grid is large enough.
    if (x.ne[0] >= 512 && x.ne[0] % 8 == 0 && x.ne[1] >= 256 && addresses % 16 == 0)
        launch.template operator()<2, 128>();
    else
        launch.template operator()<1, 128>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
