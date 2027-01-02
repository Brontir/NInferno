// ninferno::ops::detail - asymmetric FP8-K/NVFP4-V append launch ownership.
#include "ops/kv_cache/append/launch.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kv_cache/append/k8v4_kernel.cuh"

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail {
namespace {

constexpr int kBlock = 256;

template <typename Geometry, bool MultiBatch, typename CacheView, typename Metadata>
void launch_k8v4_for(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                     Metadata metadata, cudaStream_t stream) {
    const auto tokens = static_cast<std::int32_t>(k.ne[2]);
    auto* cache_k     = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* cache_v     = static_cast<std::uint8_t*>(cache.v_pages.data);
    auto* scale_k     = static_cast<__half*>(cache.k_scale_pages.data);
    auto* scale_v     = static_cast<std::uint8_t*>(cache.v_scale_pages.data);
    const int batch   = MultiBatch ? k.ne[3] : 1;
    const auto rows   = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
    if ((reinterpret_cast<std::uintptr_t>(cache_v) & 3u) != 0) {
        throw std::invalid_argument("kv_cache_append_k8v4: a code plane off a 4-byte address");
    }
    const int sms = device_class().sms;
    // One warp per K/V row. A masked batch has no host-visible count.
    const bool packet =
        !std::is_same_v<Metadata, PagedKVBatchMetadata<true>> && rows * batch >= 32LL * sms &&
        ((reinterpret_cast<std::uintptr_t>(k.data) | reinterpret_cast<std::uintptr_t>(v.data)) &
         15U) == 0 &&
        (reinterpret_cast<std::uintptr_t>(cache_k) & 7U) == 0;
    if (kv_split_rotated_planes(rows * batch, sms)) {
        const dim3 grid(static_cast<unsigned>(rows / kKVRotatedSplitWarps), 2, batch);
        kv_cache_append_full_k8v4_kernel<Geometry, Metadata, MultiBatch, true>
            <<<grid, kKVRotatedSplitWarps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k.data),
                static_cast<const __nv_bfloat16*>(v.data),
                static_cast<const std::int32_t*>(positions.data), metadata, cache_k, cache_v,
                scale_k, scale_v, tokens);
    } else if (!MultiBatch && tokens >= kKVCacheAppendPageTileMinTokens && Geometry::KVHeads == 2) {
        constexpr int TokensPerTile = 8;
        const int max_tiles         = div_up(tokens + TokensPerTile - 1, TokensPerTile);
        const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>(Geometry::KVHeads));
        const auto kernel = packet ? kv_cache_append_full_k8v4_page_kernel<Geometry, Metadata, true>
                                   : kv_cache_append_full_k8v4_page_kernel<Geometry, Metadata>;
        kernel<<<grid, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(k.data),
                                            static_cast<const __nv_bfloat16*>(v.data),
                                            static_cast<const std::int32_t*>(positions.data),
                                            metadata, cache_k, cache_v, scale_k, scale_v, tokens);
    } else {
        constexpr int FillWarps = kBlock / 32;
        const dim3 grid(static_cast<unsigned>(div_up(rows, static_cast<std::int64_t>(FillWarps))),
                        1, batch);
        const auto kernel =
            packet ? kv_cache_append_full_k8v4_kernel<Geometry, Metadata, MultiBatch, false, true>
                   : kv_cache_append_full_k8v4_kernel<Geometry, Metadata, MultiBatch>;
        kernel<<<grid, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(k.data),
                                            static_cast<const __nv_bfloat16*>(v.data),
                                            static_cast<const std::int32_t*>(positions.data),
                                            metadata, cache_k, cache_v, scale_k, scale_v, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool MultiBatch = false, typename CacheView, typename Metadata>
void dispatch_k8v4(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                   Metadata metadata, cudaStream_t stream) {
    if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads) {
        launch_k8v4_for<KVCacheAppendD256Kv4, MultiBatch>(k, v, positions, cache, metadata, stream);
        return;
    }
    launch_k8v4_for<KVCacheAppendD256Kv2, MultiBatch>(k, v, positions, cache, metadata, stream);
}

} // namespace

void kv_cache_append_k8v4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                 PagedKVLayerView cache, cudaStream_t stream) {
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data)};
    dispatch_k8v4(k, v, positions, cache, metadata, stream);
}

void kv_cache_append_k8v4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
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
            dispatch_k8v4<true>(k, v, positions, cache, metadata, stream);
            return;
        }
        dispatch_k8v4(k, v, positions, cache, metadata, stream);
    };
    if (valid_columns.data == nullptr) {
        launch.template operator()<false>();
    } else {
        launch.template operator()<true>();
    }
}

} // namespace ninferno::ops::detail
