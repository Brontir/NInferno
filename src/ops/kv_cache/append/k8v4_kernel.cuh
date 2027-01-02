#pragma once

// Asymmetric K8V4 append kernel. K uses the existing row-256 E4M3 cache codec; V uses the
// group-16 packed E2M1 cache codec. Both operands receive the fixed FP32 D256 Hadamard rotation.

#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/append/geometry.cuh"
#include "ops/kv_cache/k8v4_row.cuh"
#include "ops/kv_cache/append/nvfp4_kernel.cuh"

namespace ninferno::ops {

// Only standalone append uses this layout. A lane owns eight
// consecutive features, including both halves of a rotated FP4
// scale group together with its neighbor. Keep the grouped route's
// shared-memory contract separate.
template <class Geometry>
__device__ __forceinline__ void
append_k8v4_packet(const __nv_bfloat16* k, const __nv_bfloat16* v, std::uint8_t* cache_k,
                   std::uint8_t* cache_v, __half* scale_k, std::uint8_t* scale_v, int token,
                   int kv_head, int physical_page, int page_offset, int lane) {
    {
        float x[8];
        load_rotated_packet<true>(k + kv_cache_fp8_src_index<Geometry>(kv_head, 0, token), lane, x);
        float largest = 0.f;
#pragma unroll
        for (float value : x) largest = fmaxf(largest, fabsf(value));
        const auto params = kv_cache_fp8_quant_params(warp_max(largest));
        auto* codes = cache_k + kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, 8 * lane,
                                                                  page_offset);
        unsigned lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            lo |= static_cast<unsigned>(kv_cache_fp8_quant_code(x[i], params.inverse_scale))
                  << (8 * i);
            hi |= static_cast<unsigned>(kv_cache_fp8_quant_code(x[4 + i], params.inverse_scale))
                  << (8 * i);
        }
        store_vec(codes, make_uint2(lo, hi));
        if (!lane)
            scale_k[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_offset)] =
                params.scale;
    }
    {
        float x[8];
        load_rotated_packet<true>(v + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                                  x);
        store_rotated_packet<Geometry>(x, cache_v, scale_v, physical_page, kv_head, page_offset,
                                       lane);
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false, bool Split = false,
          bool Packet = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_k8v4_kernel(const __nv_bfloat16* __restrict__ k,
                                          const __nv_bfloat16* __restrict__ v,
                                          const std::int32_t* __restrict__ positions,
                                          Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                          std::uint8_t* __restrict__ cache_v,
                                          __half* __restrict__ scale_k,
                                          std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int Warps         = Split ? kKVRotatedSplitWarps : 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens = metadata.valid_tokens(width);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int unit   = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units  = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    if constexpr (Packet) {
        static_assert(!Split);
        append_k8v4_packet<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                     physical_page, position & kPagedKVPageMask, lane);
    } else {
        __shared__ float scratch[Warps][kKVCacheNvfp4HeadDim];
        kv_cache_append_full_k8v4_row<Geometry, Split>(
            k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head, physical_page,
            position & kPagedKVPageMask, lane, scratch[warp], static_cast<int>(blockIdx.y));
    }
}

template <typename Geometry, typename Metadata, bool Packet = false>
__launch_bounds__(256) __global__ void kv_cache_append_full_k8v4_page_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    __half* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    constexpr int Warps         = 8;
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens        = metadata.valid_tokens(width);
    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int kv_head       = static_cast<int>(blockIdx.y);
    const int base_position = positions[0];
    const int tile_position =
        (base_position / TokensPerTile + static_cast<int>(blockIdx.x)) * TokensPerTile;
    const int token_begin = max(0, tile_position - base_position);
    const int token_end   = min(tokens, tile_position + TokensPerTile - base_position);
    const int token       = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page  = lane == 0 ? block_table[tile_position >> kPagedKVPageShift] : 0;
    physical_page      = __shfl_sync(FullMask, physical_page, 0);
    const int position = base_position + token;
    if constexpr (Packet) {
        append_k8v4_packet<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token, kv_head,
                                     physical_page, position & kPagedKVPageMask, lane);
    } else {
        __shared__ float scratch[Warps][kKVCacheNvfp4HeadDim];
        kv_cache_append_full_k8v4_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                                kv_head, physical_page, position & kPagedKVPageMask,
                                                lane, scratch[warp]);
    }
}

} // namespace ninferno::ops
