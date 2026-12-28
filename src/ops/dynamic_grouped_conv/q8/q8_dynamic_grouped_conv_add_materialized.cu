#include "ops/linear/q8/q8_geometry.h"
#include "core/weight.h"
#include "ops/dynamic_grouped_conv/q8/q8_dynamic_grouped_conv_add_kernels.h"
#include "core/device.h"
#include "ops/linear/q8/q8_schedule.cuh"
#include "ops/linear/q8/q8_launch.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"
#include <cuda_bf16.h>
#include <array>
#include <algorithm>
#include <utility>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {
constexpr int kRows = 5120, kGroups = 320;

__device__ __forceinline__ void finish_value(int row, int col, int width, float current,
                                             float previous, const __nv_bfloat16* base,
                                             const __nv_bfloat16* delta, __nv_bfloat16* residual) {
    const int index = col * kRows + row, di = col * 2 * kGroups + row / 16;
    float value = fmaf(__bfloat162float(base[2 * kRows + row]) + __bfloat162float(delta[di]),
                       current, __bfloat162float(residual[index]));
    if (col % width != 0)
        value =
            fmaf(__bfloat162float(base[3 * kRows + row]) + __bfloat162float(delta[di + kGroups]),
                 previous, value);
    residual[index] = __float2bfloat16_rn(value);
}

using Launch = Q8Launch;

template <int InputRows, int TileColumns>
void tiled_projection(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    constexpr int Warps =
        InputRows == 4096 ? (TileColumns <= 40 ? 8 : 4) : (TileColumns <= 32 ? 8 : 4);
    constexpr Cache Activation =
        InputRows == 4096 && ((TileColumns > 24 && TileColumns <= 40) || TileColumns > 48)
            ? Cache::cg
            : Cache::ca;
    using Geometry    = Q8LinearGeometry<kRows, InputRows>;
    using Schedule    = Q8A16SlicedKMmaSchedule<TileColumns, Warps, 1, Warps == 8 ? 2 : 3,
                                                Q8ScaleAccess::Shared, Activation>;
    const int columns = x.ne[1];
    LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), kRows};
    const dim3 grid(kRows / 16, (columns + TileColumns - 1) / TileColumns);
    launch_q8_a16_sliced_k_mma<
        typename Schedule::template with_problem<Geometry::kInputRows, TileColumns, false>,
        Q8SlicedKIdentityRows>(q8_linear_operands(x, weight), output, LinearIdentityEpilogue{},
                               stream);
    CUDA_CHECK(cudaGetLastError());
}

// Live columns stay dynamic; only the eight-column MMA accumulator layout is specialized.
template <int C, std::size_t... I>
constexpr auto make_launchers(std::index_sequence<I...>) {
    return std::array<Launch, sizeof...(I)>{&tiled_projection<C, 8 * (1 + static_cast<int>(I))>...};
}

constexpr auto attention = make_launchers<4096>(std::make_index_sequence<11>{});
constexpr auto mlp       = make_launchers<17408>(std::make_index_sequence<11>{});

__global__ void finish_kernel(const __nv_bfloat16* projected, const __nv_bfloat16* base,
                              const __nv_bfloat16* delta, __nv_bfloat16* residual, int width) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x, col = blockIdx.y;
    if (row >= kRows) return;
    const int index = col * kRows + row;
    finish_value(row, col, width, __bfloat162float(projected[index]),
                 col % width ? __bfloat162float(projected[index - kRows]) : 0.0f, base, delta,
                 residual);
}

// A lane updates a 2-by-2 tile. The current projection and both
// base taps are reused by the second column. A final odd column
// never reads across the batch boundary.
__global__ void finish_tile_kernel(const __nv_bfloat16* projected, const __nv_bfloat16* base,
                                   const __nv_bfloat16* delta, __nv_bfloat16* residual, int width) {
    constexpr int stride = kRows / 2;
    const int row        = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos        = blockIdx.y * 2;
    const int col        = blockIdx.z * width + pos;
    const int i          = col * stride + row;
    const int g          = col * 2 * kGroups + row / 8;
    const auto get       = [](const __nv_bfloat16* p, int j) {
        return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(p)[j]);
    };
    const auto tap = [](float2 s, float2 b, float w, float2 v) {
        return make_float2(fmaf(b.x + w, v.x, s.x), fmaf(b.y + w, v.y, s.y));
    };
    const float2 a = get(base, 2 * stride + row), b = get(base, 3 * stride + row);
    const float2 z = get(projected, i);
    auto v         = tap(get(residual, i), a, __bfloat162float(delta[g]), z);
    if (pos > 0) v = tap(v, b, __bfloat162float(delta[g + kGroups]), get(projected, i - stride));
    reinterpret_cast<__nv_bfloat162*>(residual)[i] = __floats2bfloat162_rn(v.x, v.y);
    if (pos + 1 < width) {
        auto y = tap(get(residual, i + stride), a, __bfloat162float(delta[g + 2 * kGroups]),
                     get(projected, i + stride));
        y      = tap(y, b, __bfloat162float(delta[g + 3 * kGroups]), z);
        reinterpret_cast<__nv_bfloat162*>(residual)[i + stride] = __floats2bfloat162_rn(y.x, y.y);
    }
}

void materialized(Q8DynamicConvAddSchedule schedule, const Tensor& x, const Weight& weight,
                  const Tensor& base, const Tensor& delta, Tensor& residual, Tensor& projected,
                  cudaStream_t stream) {
    const int tokens  = x.ne[1] * x.ne[2];
    const Tensor flat = x.view({x.ne[0], tokens});
    Tensor result     = projected.view({kRows, tokens});
    switch (schedule) {
    case Q8DynamicConvAddSchedule::TiledMma: {
        const auto& launchers = x.ne[0] == 4096 ? attention : mlp;
        launchers[(tokens - 1) / 8](flat, weight, result, stream);
        break;
    }
    case Q8DynamicConvAddSchedule::MmaK128:
        launch_q8_a16_mma_r64x32_t64_k128_a1(flat, weight, result, stream);
        break;
    }
    // A tiled lane computes four residual values. Only complete
    // column pairs share both base taps. Leave the scalar epilogue
    // for sparse grids that cannot amortize the extra work per lane.
    if ((x.ne[1] / 2) * x.ne[2] < 16) {
        const dim3 grid((kRows + 255) / 256, tokens);
        finish_kernel<<<grid, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(projected.data),
                                                static_cast<const __nv_bfloat16*>(base.data),
                                                static_cast<const __nv_bfloat16*>(delta.data),
                                                static_cast<__nv_bfloat16*>(residual.data),
                                                x.ne[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(kRows / 128, (x.ne[1] + 1) / 2, x.ne[2]);
    finish_tile_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(projected.data),
        static_cast<const __nv_bfloat16*>(base.data), static_cast<const __nv_bfloat16*>(delta.data),
        static_cast<__nv_bfloat16*>(residual.data), x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void q8_dynamic_grouped_conv_add_materialized_launch(Q8DynamicConvAddSchedule schedule,
                                                     const Tensor& x, const Weight& weight,
                                                     const Tensor& base, const Tensor& delta,
                                                     Tensor& residual, Tensor& projected,
                                                     cudaStream_t stream) {
    materialized(schedule, x, weight, base, delta, residual, projected, stream);
}
} // namespace ninferno::ops::detail
