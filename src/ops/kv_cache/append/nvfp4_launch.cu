#include "ops/kv_cache/append/launch.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kv_cache/append/nvfp4_kernel.cuh"

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr int kBlock = 256;

template <typename Geometry, bool MultiBatch, typename CacheView, typename Metadata>
void launch_nvfp4_for(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                      Metadata metadata, cudaStream_t stream) {
    const auto tokens = static_cast<std::int32_t>(k.ne[2]);
    auto* cache_k     = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* cache_v     = static_cast<std::uint8_t*>(cache.v_pages.data);
    auto* scale_k     = static_cast<std::uint8_t*>(cache.k_scale_pages.data);
    auto* scale_v     = static_cast<std::uint8_t*>(cache.v_scale_pages.data);
    const int batch   = MultiBatch ? k.ne[3] : 1;
    const auto rows   = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
    // Full append accepts contiguous byte views, including shifted code buffers.
    if (((reinterpret_cast<std::uintptr_t>(cache_v) | reinterpret_cast<std::uintptr_t>(cache_k)) &
         3u) != 0) {
        constexpr int FillWarps = kBlock / 32;
        const dim3 grid(static_cast<unsigned>(div_up(rows, static_cast<std::int64_t>(FillWarps))),
                        1, batch);
        kv_cache_append_full_nvfp4_kernel<Geometry, Metadata, MultiBatch, false, true>
            <<<grid, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(k.data),
                                          static_cast<const __nv_bfloat16*>(v.data),
                                          static_cast<const std::int32_t*>(positions.data),
                                          metadata, cache_k, cache_v, scale_k, scale_v, tokens);
    } else if (kv_split_rotated_planes(rows * batch, device_class().sms)) {
        const dim3 grid(static_cast<unsigned>(rows / kKVRotatedSplitWarps), 2, batch);
        kv_cache_append_full_nvfp4_kernel<Geometry, Metadata, MultiBatch, true>
            <<<grid, kKVRotatedSplitWarps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k.data),
                static_cast<const __nv_bfloat16*>(v.data),
                static_cast<const std::int32_t*>(positions.data), metadata, cache_k, cache_v,
                scale_k, scale_v, tokens);
    } else if (!MultiBatch && tokens >= kKVCacheAppendPageTileMinTokens && Geometry::KVHeads == 2) {
        constexpr int TokensPerTile = 8;
        const int max_tiles         = div_up(tokens + TokensPerTile - 1, TokensPerTile);
        const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>(Geometry::KVHeads));
        kv_cache_append_full_nvfp4_page_kernel<Geometry, Metadata><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const std::int32_t*>(positions.data), metadata, cache_k, cache_v, scale_k,
            scale_v, tokens);
    } else {
        constexpr int FillWarps = kBlock / 32;
        const dim3 grid(static_cast<unsigned>(div_up(rows, static_cast<std::int64_t>(FillWarps))),
                        1, batch);
        kv_cache_append_full_nvfp4_kernel<Geometry, Metadata, MultiBatch>
            <<<grid, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(k.data),
                                          static_cast<const __nv_bfloat16*>(v.data),
                                          static_cast<const std::int32_t*>(positions.data),
                                          metadata, cache_k, cache_v, scale_k, scale_v, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool MultiBatch = false, typename CacheView, typename Metadata>
void dispatch_nvfp4(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                    Metadata metadata, cudaStream_t stream) {
    if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads) {
        launch_nvfp4_for<KVCacheAppendD256Kv4, MultiBatch>(k, v, positions, cache, metadata,
                                                           stream);
        return;
    }
    launch_nvfp4_for<KVCacheAppendD256Kv2, MultiBatch>(k, v, positions, cache, metadata, stream);
}

} // namespace

void kv_cache_append_nvfp4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  PagedKVLayerView cache, cudaStream_t stream) {
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data)};
    dispatch_nvfp4(k, v, positions, cache, metadata, stream);
}

void kv_cache_append_nvfp4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& table_rows,
                                        PagedKVBatchLayerView cache, cudaStream_t stream) {
    const auto launch = [&]<bool Masked>() {
        const PagedKVBatchMetadata<Masked> metadata{
            .tables = static_cast<const std::int32_t*>(cache.block_tables.data),
            .valid_columns =
                Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
            .table_rows   = static_cast<const std::int32_t*>(table_rows.data),
            .table_stride = cache.block_tables.ne[0],
        };
        if (k.ne[3] > 1) {
            dispatch_nvfp4<true>(k, v, positions, cache, metadata, stream);
            return;
        }
        dispatch_nvfp4(k, v, positions, cache, metadata, stream);
    };
    if (valid_columns.data == nullptr) {
        launch.template operator()<false>();
    } else {
        launch.template operator()<true>();
    }
}

} // namespace ninferno::ops::detail
