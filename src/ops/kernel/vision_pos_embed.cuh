#pragma once

#include "ops/common/bf16_vector.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

__global__ void vision_pos_embed_add_d1152_warp_kernel(const __nv_bfloat162* table,
                                                       const std::int32_t* indices,
                                                       const float* weights, __nv_bfloat162* x,
                                                       std::int32_t patches,
                                                       std::int32_t tiles_per_patch) {
    constexpr int pairs = 1152 / 2;
    const int lane      = static_cast<int>(threadIdx.x);
    const int patch     = static_cast<int>(blockIdx.x) / tiles_per_patch;
    const int tile      = static_cast<int>(blockIdx.x) - patch * tiles_per_patch;
    if (patch >= patches) { return; }

    const std::int64_t control = static_cast<std::int64_t>(patch) * 4 + lane;
    const int lane_index       = lane < 4 ? indices[control] : 0;
    const float lane_weight    = lane < 4 ? weights[control] : 0.0f;
    int corner_indices[4];
    float corner_weights[4];
#pragma unroll
    for (int corner = 0; corner < 4; ++corner) {
        corner_indices[corner] = __shfl_sync(0xffffffffu, lane_index, corner);
        corner_weights[corner] = __shfl_sync(0xffffffffu, lane_weight, corner);
    }

    const std::int64_t x_base = static_cast<std::int64_t>(patch) * pairs;
    for (int pair = tile * 32 + lane; pair < pairs; pair += tiles_per_patch * 32) {
        float lo = 0.0f;
        float hi = 0.0f;
#pragma unroll
        for (int corner = 0; corner < 4; ++corner) {
            const float2 value = __bfloat1622float2(
                table[static_cast<std::int64_t>(corner_indices[corner]) * pairs + pair]);
            lo += value.x * corner_weights[corner];
            hi += value.y * corner_weights[corner];
        }
        const __nv_bfloat162 residual = x[x_base + pair];
        x[x_base + pair] =
            __floats2bfloat162_rn(__low2float(residual) + lo, __high2float(residual) + hi);
    }
}

template <int Block>
__launch_bounds__(Block) __global__
    void vision_pos_embed_add_d1152_kernel(const __nv_bfloat162* table, const std::int32_t* indices,
                                           const float* weights, __nv_bfloat162* x,
                                           std::int32_t patches) {
    constexpr int d     = 1152;
    constexpr int pairs = d / 2;
    const int patch     = static_cast<int>(blockIdx.x);
    if (patch >= patches) { return; }
    __shared__ std::int32_t corner_indices[4];
    __shared__ float corner_weights[4];
    if (threadIdx.x < 4) {
        const std::int64_t control  = static_cast<std::int64_t>(patch) * 4 + threadIdx.x;
        corner_indices[threadIdx.x] = indices[control];
        corner_weights[threadIdx.x] = weights[control];
    }
    __syncthreads();

    const std::int64_t x_base = static_cast<std::int64_t>(patch) * pairs;
    for (int pair = static_cast<int>(threadIdx.x); pair < pairs; pair += Block) {
        float lo = 0.0f;
        float hi = 0.0f;
#pragma unroll
        for (int corner = 0; corner < 4; ++corner) {
            const float2 value = __bfloat1622float2(
                table[static_cast<std::int64_t>(corner_indices[corner]) * pairs + pair]);
            lo += value.x * corner_weights[corner];
            hi += value.y * corner_weights[corner];
        }
        const __nv_bfloat162 residual = x[x_base + pair];
        x[x_base + pair] =
            __floats2bfloat162_rn(__low2float(residual) + lo, __high2float(residual) + hi);
    }
}

__global__ void vision_pos_embed_add_kernel(const __nv_bfloat16* table, const std::int32_t* indices,
                                            const float* weights, __nv_bfloat16* x, std::int32_t d,
                                            std::int32_t patches, std::int32_t table_rows,
                                            std::int64_t n) {
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t linear = start; linear < n; linear += stride) {
        const std::int32_t row   = static_cast<std::int32_t>(linear % d);
        const std::int32_t patch = static_cast<std::int32_t>(linear / d);
        float position           = 0.0f;
#pragma unroll
        for (int corner = 0; corner < 4; ++corner) {
            const std::int64_t control = static_cast<std::int64_t>(patch) * 4 + corner;
            const std::int32_t index   = indices[control];
            if (index >= 0 && index < table_rows) {
                position += __bfloat162float(table[static_cast<std::int64_t>(index) * d + row]) *
                            weights[control];
            }
        }
        x[linear] = __float2bfloat16_rn(__bfloat162float(x[linear]) + position);
    }
}

// One CTA owns a tile in one patch. Each warp has uniform corner reads.
// Preserve both BF16 rounding steps, including the patch bias before adding
// the interpolated position. The caller guarantees valid corner indices.
template <int Pairs>
__global__ void vision_pos_embed_add_bias_kernel(const Bf16PairPack<Pairs>* table,
                                                 const std::int32_t* indices, const float* weights,
                                                 const Bf16PairPack<Pairs>* bias,
                                                 Bf16PairPack<Pairs>* x, int groups, int patches) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= groups) { return; }
    for (std::int64_t patch = blockIdx.y; patch < patches; patch += gridDim.y) {
        const auto i = patch * groups + row;
        auto v       = x[i];
        const auto b = bias[row];
        float lo[Pairs]{}, hi[Pairs]{};
#pragma unroll
        for (int p = 0; p < Pairs; ++p) {
            v.pair[p] = __floats2bfloat162_rn(__low2float(v.pair[p]) + __low2float(b.pair[p]),
                                              __high2float(v.pair[p]) + __high2float(b.pair[p]));
        }
#pragma unroll
        for (int corner = 0; corner < 4; ++corner) {
            const auto c       = 4 * patch + corner;
            const auto offset  = static_cast<std::int64_t>(indices[c]) * groups + row;
            const auto values  = table[offset];
            const float weight = weights[c];
#pragma unroll
            for (int p = 0; p < Pairs; ++p) {
                const float2 a = __bfloat1622float2(values.pair[p]);
                lo[p] += a.x * weight;
                hi[p] += a.y * weight;
            }
        }
#pragma unroll
        for (int p = 0; p < Pairs; ++p) {
            v.pair[p] = __floats2bfloat162_rn(__low2float(v.pair[p]) + lo[p],
                                              __high2float(v.pair[p]) + hi[p]);
        }
        x[i] = v;
    }
}

} // namespace ninferno::ops
