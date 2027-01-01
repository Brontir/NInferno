#pragma once

// A rotated D256 row shared by standalone K8V4 append and the grouped attention kernel.
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/nvfp4_group16_codec.cuh"

namespace ninferno::ops {

template <typename Geometry, bool Split = false>
__device__ __forceinline__ void kv_cache_append_full_k8v4_row(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    __half* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, int token, int kv_head,
    int physical_page, int page_offset, int lane, float* scratch, int plane = 0) {
    constexpr unsigned FullMask = 0xffffffffU;
    // The short standalone launch assigns CTA rows, grouped append uses warp pairs.
    if (!Split || plane == 0) {
        float values[8];
        float local_absmax = 0.0F;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            values[r]   = __bfloat162float(k[kv_cache_fp8_src_index<Geometry>(kv_head, d, token)]);
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (float value : values) local_absmax = fmaxf(local_absmax, fabsf(value));
        const auto k_quant = kv_cache_fp8_quant_params(warp_max(local_absmax, FullMask));
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            cache_k[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_offset)] =
                kv_cache_fp8_quant_code(values[r], k_quant.inverse_scale);
        }
        if (lane == 0) {
            scale_k[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_offset)] =
                k_quant.scale;
        }
    }
    if (!Split || plane == 1) {
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            values[r] = __bfloat162float(v[kv_cache_nvfp4_src_index<Geometry>(kv_head, d, token)]);
        }
        normalized_hadamard_d256_inplace(values, lane);
        kv_cache_store_rotated_nvfp4<Geometry>(values, scratch, cache_v, scale_v, physical_page,
                                               kv_head, page_offset, lane);
    }
}

} // namespace ninferno::ops
