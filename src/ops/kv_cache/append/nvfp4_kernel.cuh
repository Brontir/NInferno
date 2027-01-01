#pragma once

#include "ops/common/memory.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/append/geometry.cuh"
#include "ops/kv_cache/append/packet.cuh"
#include "ops/kv_cache/nvfp4_group16_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops {

template <typename Geometry>
__device__ __forceinline__ void store_rotated_packet(const float (&values)[8], std::uint8_t* codes,
                                                     std::uint8_t* scales, int physical_page,
                                                     int kv_head, int page_offset, int lane) {
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = values[2 * j], y = values[2 * j + 1];
        pairs[j] = make_float2(x, y);
        largest  = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}

template <typename Geometry, bool Split = false>
__device__ __forceinline__ void kv_cache_append_full_nvfp4_row(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, int token, int kv_head,
    int physical_page, int page_offset, int lane) {
    if (!Split || blockIdx.y == 0) {
        float values[8];
        load_rotated_packet(k + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_k, scale_k, physical_page, kv_head,
                                       page_offset, lane);
    }
    if (!Split || blockIdx.y == 1) {
        float values[8];
        load_rotated_packet(v + kv_cache_nvfp4_src_index<Geometry>(kv_head, 0, token), lane,
                            values);
        store_rotated_packet<Geometry>(values, cache_v, scale_v, physical_page, kv_head,
                                       page_offset, lane);
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false, bool Split = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_nvfp4_kernel(const __nv_bfloat16* __restrict__ k,
                                           const __nv_bfloat16* __restrict__ v,
                                           const std::int32_t* __restrict__ positions,
                                           Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                           std::uint8_t* __restrict__ cache_v,
                                           std::uint8_t* __restrict__ scale_k,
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
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_nvfp4_row<Geometry, Split>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                                    kv_head, physical_page,
                                                    position & kPagedKVPageMask, lane);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_cache_append_full_nvfp4_page_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    const int tokens            = metadata.valid_tokens(width);
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int base_position     = positions[0];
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
    kv_cache_append_full_nvfp4_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, token,
                                             kv_head, physical_page, position & kPagedKVPageMask,
                                             lane);
}

} // namespace ninferno::ops
