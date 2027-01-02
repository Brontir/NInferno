#include "ops/kv_cache/append/launch.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kv_cache/append/kernel.cuh"
#include "ops/kv_cache/append/projected_prefix.cuh"

#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {

constexpr int kBlock = 256;

// Both row-wise FP8 and grouped INT8 give a warp one token-head. Give small grids two rows a CTA,
// bounded by one CTA per SM. A partial eight-warp CTA rarely benefits.
int quantized_append_warps(std::int64_t rows, std::int64_t batch) {
    return rows >= 8 && rows * batch <= 2LL * device_class().sms ? 2 : kBlock / 32;
}

template <typename Geometry, typename CacheView, typename Metadata>
void launch_full(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                 Metadata metadata, cudaStream_t stream) {
    const auto tokens = static_cast<std::int32_t>(k.ne[2]);
    Tensor& cache_k   = cache.k_pages;
    Tensor& cache_v   = cache.v_pages;
    if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        Tensor& cache_k_scale = cache.k_scale_pages;
        Tensor& cache_v_scale = cache.v_scale_pages;
        // A single prompt can use two independent warp packets per
        // block, keeping more CTAs available than the eight-row grid.
        const bool packets =
            tokens >= 16 && kv_cache_i8_packets(k.data, v.data, cache_k.data, cache_v.data);
        if (!packets && tokens >= kKVCacheAppendPageTileMinTokens && Geometry::KVHeads == 2) {
            constexpr int TokensPerTile = 8;
            const int max_tiles         = div_up(tokens + TokensPerTile - 1, TokensPerTile);
            const dim3 fill_grid(static_cast<unsigned>(max_tiles),
                                 static_cast<unsigned>(Geometry::KVHeads));
            kv_cache_append_full_fp8_page_kernel<Geometry, Metadata>
                <<<fill_grid, kBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::uint8_t*>(cache_k.data),
                    static_cast<std::uint8_t*>(cache_v.data),
                    static_cast<__half*>(cache_k_scale.data),
                    static_cast<__half*>(cache_v_scale.data), tokens);
        } else {
            const std::int64_t rows = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
            const int warps         = packets ? 2 : quantized_append_warps(rows, 1);
            const int blocks = static_cast<int>(div_up(rows, static_cast<std::int64_t>(warps)));
            const auto fn = packets ? kv_cache_append_full_fp8_kernel<Geometry, Metadata, 2, true>
                            : warps == 2 ? kv_cache_append_full_fp8_kernel<Geometry, Metadata, 2>
                                         : kv_cache_append_full_fp8_kernel<Geometry, Metadata>;
            fn<<<blocks, warps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k.data),
                static_cast<const __nv_bfloat16*>(v.data),
                static_cast<const std::int32_t*>(positions.data), metadata,
                static_cast<std::uint8_t*>(cache_k.data), static_cast<std::uint8_t*>(cache_v.data),
                static_cast<__half*>(cache_k_scale.data), static_cast<__half*>(cache_v_scale.data),
                tokens);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (cache.storage == KvCacheStorage::Int8Group64) {
        const bool packet     = kv_cache_i8_packets(k.data, v.data, cache_k.data, cache_v.data);
        Tensor& cache_k_scale = cache.k_scale_pages;
        Tensor& cache_v_scale = cache.v_scale_pages;
        if (tokens >= kKVCacheAppendPageTileMinTokens && Geometry::KVHeads == 2) {
            constexpr int TokensPerTile = 8;
            const int max_tiles         = div_up(tokens + TokensPerTile - 1, TokensPerTile);
            const dim3 fill_grid(static_cast<unsigned>(max_tiles),
                                 static_cast<unsigned>(Geometry::KVHeads));
            const auto fn = packet ? kv_cache_append_full_i8_page_kernel<Geometry, Metadata, true>
                                   : kv_cache_append_full_i8_page_kernel<Geometry, Metadata>;
            fn<<<fill_grid, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(k.data),
                                                 static_cast<const __nv_bfloat16*>(v.data),
                                                 static_cast<const std::int32_t*>(positions.data),
                                                 metadata, static_cast<std::int8_t*>(cache_k.data),
                                                 static_cast<std::int8_t*>(cache_v.data),
                                                 static_cast<__half*>(cache_k_scale.data),
                                                 static_cast<__half*>(cache_v_scale.data), tokens);
        } else {
            const int warps               = quantized_append_warps(k.ne[2] * Geometry::KVHeads, 1);
            const std::int64_t fill_units = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
            const int fill_grid =
                static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(warps)));
            const auto fn = packet ? kv_cache_append_full_i8_kernel<Geometry, Metadata, false, true>
                                   : kv_cache_append_full_i8_kernel<Geometry, Metadata>;
            fn<<<fill_grid, warps * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k.data),
                static_cast<const __nv_bfloat16*>(v.data),
                static_cast<const std::int32_t*>(positions.data), metadata,
                static_cast<std::int8_t*>(cache_k.data), static_cast<std::int8_t*>(cache_v.data),
                static_cast<__half*>(cache_k_scale.data), static_cast<__half*>(cache_v_scale.data),
                tokens);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int Block         = Geometry::KVHeads == 4 ? 128 : 96;
    constexpr int VecElems      = 8;
    const std::int64_t elements = static_cast<std::int64_t>(tokens) * Geometry::KVHeads *
                                  (kKVCacheAppendFullHeadDim / VecElems);
    const int fill_grid = static_cast<int>(div_up(elements, static_cast<std::int64_t>(Block)));
    kv_cache_append_full_bf16_kernel<Geometry, Metadata><<<fill_grid, Block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(positions.data), metadata,
        static_cast<__nv_bfloat16*>(cache_k.data), static_cast<__half*>(cache_v.data), tokens);
    CUDA_CHECK(cudaGetLastError());
}

void validate_plan(const Tensor& k, const KVCacheAppendPrefixPlan& plan) {
    if (plan.tokens != k.ne[2] || plan.min_count < 0 || plan.max_count < plan.min_count ||
        plan.max_count > plan.tokens) {
        throw std::invalid_argument("kv_cache_append_prefix: inconsistent plan");
    }
}

void launch_paged(const Tensor& k, const Tensor& v, const Tensor& positions, const Tensor& counts,
                  const Tensor& table_rows, PagedKVBatchLayerView cache,
                  const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    validate_plan(k, plan);
    if (plan.max_count == 0) return;
    if (cache.storage == KvCacheStorage::Int8Group64) {
        const auto append = [&]<int Elements, bool Split = false>() {
            constexpr int TokensPerBlock = kBlock / (kKVCacheAppendPrefixHeads * 128 / Elements);
            const dim3 grid(1 + (plan.max_count - 1) / TokensPerBlock, k.ne[3], Split ? 2 : 1);
            kv_cache_append_prefix_paged_i8_kernel<Elements, Split><<<grid, kBlock, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k.data),
                static_cast<const __nv_bfloat16*>(v.data),
                static_cast<const std::int32_t*>(positions.data),
                static_cast<const std::int32_t*>(counts.data),
                static_cast<const std::int32_t*>(table_rows.data),
                static_cast<std::int8_t*>(cache.k_pages.data),
                static_cast<std::int8_t*>(cache.v_pages.data),
                static_cast<__half*>(cache.k_scale_pages.data),
                static_cast<__half*>(cache.v_scale_pages.data),
                static_cast<const std::int32_t*>(cache.block_tables.data), cache.k_pages.ne[2],
                cache.block_tables.ne[0], plan.min_count, plan.max_count, plan.tokens);
        };
        // Use eight values per lane through 128 scheduled columns.
        if (static_cast<std::int64_t>(plan.max_count) * k.ne[3] <= 128) {
            // Give the two planes separate CTAs only when both
            // grids fit at most one CTA per SM together.
            const auto blocks = std::int64_t(1 + (plan.max_count - 1) / 2) * k.ne[3];
            if (2 * blocks <= device_class().sms)
                append.template operator()<8, true>();
            else
                append.template operator()<8>();
        } else {
            append.template operator()<16>();
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto* cache_k       = static_cast<__nv_bfloat16*>(cache.k_pages.data);
    auto* cache_v       = static_cast<__half*>(cache.v_pages.data);
    const auto* input_k = static_cast<const __nv_bfloat16*>(k.data);
    const auto* input_v = static_cast<const __nv_bfloat16*>(v.data);
    const auto* pos     = static_cast<const std::int32_t*>(positions.data);
    const auto* count   = static_cast<const std::int32_t*>(counts.data);
    const auto* rows    = static_cast<const std::int32_t*>(table_rows.data);
    const auto* tables  = static_cast<const std::int32_t*>(cache.block_tables.data);

    const auto copy = [&]<int HeadDim, int Elements>() {
        constexpr int TokensPerBlock = kBlock / (kKVCacheAppendPrefixHeads * HeadDim / Elements);
        const dim3 grid(1 + (plan.max_count - 1) / TokensPerBlock, k.ne[3], 1);
        kv_cache_append_prefix_paged_kernel<HeadDim, Elements><<<grid, kBlock, 0, stream>>>(
            input_k, input_v, pos, count, rows, cache_k, cache_v, tables, cache.k_pages.ne[2],
            cache.block_tables.ne[0], plan.min_count, plan.max_count, plan.tokens);
        CUDA_CHECK(cudaGetLastError());
    };
    // Give each lane one contiguous vector while the grid is short.
    // Wide prefixes amortize the scattered loads across more tokens.
    const auto launch = [&]<int HeadDim>() {
        if (static_cast<std::int64_t>(plan.max_count) * k.ne[3] <= 128) {
            copy.template operator()<HeadDim, 8>();
        } else {
            copy.template operator()<HeadDim, 16>();
        }
    };
    if (cache.head_dim == 128) {
        launch.template operator()<128>();
    } else if (cache.head_dim == 64) {
        launch.template operator()<64>();
    } else {
        throw std::invalid_argument("kv_cache_append_prefix: unsupported paged head_dim");
    }
}

template <int Capacity>
void launch_cyclic_profile(const Tensor& k, const Tensor& v, const Tensor& positions,
                           const Tensor& counts, const Tensor& lanes, CyclicKVCacheLayerView cache,
                           const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    if (plan.max_count == 0) return;
    if (cache.int8) {
        const auto append = [&]<int Elements, bool Split = false>() {
            constexpr int TokensPerBlock = kBlock / (kKVCacheAppendPrefixHeads * 128 / Elements);
            const dim3 grid(1 + (plan.max_count - 1) / TokensPerBlock, k.ne[3], Split ? 2 : 1);
            kv_cache_append_prefix_cyclic_i8_kernel<Capacity, Elements, Split>
                <<<grid, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(k.data),
                                              static_cast<const __nv_bfloat16*>(v.data),
                                              static_cast<const std::int32_t*>(positions.data),
                                              static_cast<const std::int32_t*>(counts.data),
                                              static_cast<const std::int32_t*>(lanes.data),
                                              static_cast<std::int8_t*>(cache.k.data),
                                              static_cast<std::int8_t*>(cache.v.data),
                                              plan.min_count, plan.max_count, plan.tokens,
                                              static_cast<int>(cache.padded_capacity));
        };
        // Use eight values per lane through 128 scheduled columns.
        if (static_cast<std::int64_t>(plan.max_count) * k.ne[3] <= 128) {
            // Give the two planes separate CTAs only when both
            // grids fit at most one CTA per SM together.
            const auto blocks = std::int64_t(1 + (plan.max_count - 1) / 2) * k.ne[3];
            if (2 * blocks <= device_class().sms)
                append.template operator()<8, true>();
            else
                append.template operator()<8>();
        } else {
            append.template operator()<16>();
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto* cache_k       = static_cast<__nv_bfloat16*>(cache.k.data);
    auto* cache_v       = static_cast<__half*>(cache.v.data);
    const auto* input_k = static_cast<const __nv_bfloat16*>(k.data);
    const auto* input_v = static_cast<const __nv_bfloat16*>(v.data);
    const auto* pos     = static_cast<const std::int32_t*>(positions.data);
    const auto* count   = static_cast<const std::int32_t*>(counts.data);
    const auto* lane    = static_cast<const std::int32_t*>(lanes.data);
    const int padded    = static_cast<int>(cache.padded_capacity);

    const auto launch = [&]<int HeadDim, int Threads, int Heads = kKVCacheAppendPrefixHeads>() {
        constexpr int UnitsPerToken = Heads * HeadDim / 8;
        const dim3 grid((plan.max_count * UnitsPerToken + Threads - 1) / Threads, k.ne[3], 1);
        kv_cache_append_prefix_cyclic_kernel<HeadDim, Capacity, Threads, Heads>
            <<<grid, Threads, 0, stream>>>(input_k, input_v, pos, count, lane, cache_k, cache_v,
                                           plan.min_count, plan.max_count, plan.tokens, padded);
        CUDA_CHECK(cudaGetLastError());
    };
    // A half-token per CTA exposes enough independent copies for decode prefixes. At
    // larger envelopes, one token per CTA reduces scheduling cost without serializing copies.
    const bool small = plan.max_count * k.ne[3] <= 128;
    if (cache.num_kv_heads == 2) {
        // Qwen4's DFlash2 drafter (D128, 2 heads): 32 units a token, one token a 32-thread CTA.
        launch.template operator()<128, 32, 2>();
    } else if (cache.head_dim == 64) {
        if (small) {
            launch.template operator()<64, 32>();
        } else {
            launch.template operator()<64, 64>();
        }
    } else if (small) {
        launch.template operator()<128, 64>();
    } else {
        launch.template operator()<128, 128>();
    }
}

void launch_cyclic(const Tensor& k, const Tensor& v, const Tensor& positions, const Tensor& counts,
                   const Tensor& lanes, CyclicKVCacheLayerView cache,
                   const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    validate_plan(k, plan);
    switch (cache.capacity) {
    case 2048:
        launch_cyclic_profile<2048>(k, v, positions, counts, lanes, cache, plan, stream);
        return;
    case 4096:
        launch_cyclic_profile<4096>(k, v, positions, counts, lanes, cache, plan, stream);
        return;
    default:
        throw std::invalid_argument("kv_cache_append_prefix: unsupported cyclic capacity");
    }
}

} // namespace

void kv_cache_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                            PagedKVLayerView cache, cudaStream_t stream) {
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data)};
    if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads) {
        launch_full<KVCacheAppendD256Kv4>(k, v, positions, cache, metadata, stream);
        return;
    }
    launch_full<KVCacheAppendD256Kv2>(k, v, positions, cache, metadata, stream);
}

void kv_cache_append_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  const Tensor& valid_columns, const Tensor& table_rows,
                                  PagedKVBatchLayerView cache, cudaStream_t stream) {
    if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        kv_cache_append_k8v4_batch_launch(k, v, positions, valid_columns, table_rows, cache,
                                          stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        kv_cache_append_nvfp4_batch_launch(k, v, positions, valid_columns, table_rows, cache,
                                           stream);
        return;
    }
    const auto launch = [&]<bool Masked>() {
        const PagedKVBatchMetadata<Masked> metadata{
            .tables = static_cast<const std::int32_t*>(cache.block_tables.data),
            .valid_columns =
                Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
            .table_rows   = static_cast<const std::int32_t*>(table_rows.data),
            .table_stride = cache.block_tables.ne[0],
        };
        if (cache.storage == KvCacheStorage::BFloat16 && k.ne[3] > 1) {
            const auto append = [&]<class Geometry>() {
                // One warp per head, one independent input and block table per sequence.
                // Two-warp CTAs expose more parallelism on short requests.
                // Keep the grid within half a wave before rounding each request.
                const auto rows = k.ne[2] * Geometry::KVHeads;
                const int warps =
                    rows >= 8 && rows * k.ne[3] <= device_class().sms ? 2 : kBlock / 32;
                const dim3 grid(div_up(rows, warps), 1, k.ne[3]);
                kv_cache_append_full_bf16_kernel<Geometry, PagedKVBatchMetadata<Masked>, true>
                    <<<grid, 32 * warps, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(k.data),
                        static_cast<const __nv_bfloat16*>(v.data),
                        static_cast<const std::int32_t*>(positions.data), metadata,
                        static_cast<__nv_bfloat16*>(cache.k_pages.data),
                        static_cast<__half*>(cache.v_pages.data), k.ne[2]);
            };
            if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads)
                append.template operator()<KVCacheAppendD256Kv4>();
            else
                append.template operator()<KVCacheAppendD256Kv2>();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (cache.storage == KvCacheStorage::Fp8E4M3Row256 && k.ne[3] > 1) {
            const auto append = [&]<class Geometry>() {
                const int rows  = k.ne[2] * Geometry::KVHeads;
                const int warps = quantized_append_warps(rows, k.ne[3]);
                const dim3 grid(div_up(rows, warps), 1, k.ne[3]);
                // Below SM89 E4M3 conversion is software. The two live
                // packets increase pressure there without paired conversions.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 89
                const bool packets =
                    k.ne[2] >= 128 && warps == 8 &&
                    kv_cache_i8_packets(k.data, v.data, cache.k_pages.data, cache.v_pages.data);
#else
                constexpr bool packets = false;
#endif
                const auto fn =
                    packets      ? kv_cache_append_full_fp8_batch_kernel<Geometry, Masked, 8, true>
                    : warps == 2 ? kv_cache_append_full_fp8_batch_kernel<Geometry, Masked, 2>
                                 : kv_cache_append_full_fp8_batch_kernel<Geometry, Masked>;
                fn<<<grid, warps * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::uint8_t*>(cache.k_pages.data),
                    static_cast<std::uint8_t*>(cache.v_pages.data),
                    static_cast<__half*>(cache.k_scale_pages.data),
                    static_cast<__half*>(cache.v_scale_pages.data), k.ne[2]);
            };
            if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads)
                append.template operator()<KVCacheAppendD256Kv4>();
            else
                append.template operator()<KVCacheAppendD256Kv2>();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (cache.storage == KvCacheStorage::Int8Group64 && k.ne[3] > 1) {
            const auto append = [&]<class Geometry>() {
                const int warps = quantized_append_warps(k.ne[2] * Geometry::KVHeads, k.ne[3]);
                const dim3 grid(div_up(k.ne[2] * Geometry::KVHeads, warps), 1, k.ne[3]);
                using Tables = PagedKVBatchMetadata<Masked>;
                const bool packet =
                    kv_cache_i8_packets(k.data, v.data, cache.k_pages.data, cache.v_pages.data);
                const auto fn = packet
                                    ? kv_cache_append_full_i8_kernel<Geometry, Tables, true, true>
                                    : kv_cache_append_full_i8_kernel<Geometry, Tables, true>;
                fn<<<grid, warps * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::int8_t*>(cache.k_pages.data),
                    static_cast<std::int8_t*>(cache.v_pages.data),
                    static_cast<__half*>(cache.k_scale_pages.data),
                    static_cast<__half*>(cache.v_scale_pages.data), k.ne[2]);
            };
            if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads)
                append.template operator()<KVCacheAppendD256Kv4>();
            else
                append.template operator()<KVCacheAppendD256Kv2>();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads) {
            launch_full<KVCacheAppendD256Kv4>(k, v, positions, cache, metadata, stream);
            return;
        }
        launch_full<KVCacheAppendD256Kv2>(k, v, positions, cache, metadata, stream);
    };
    if (valid_columns.data == nullptr) {
        launch.template operator()<false>();
    } else {
        launch.template operator()<true>();
    }
}

KVCacheAppendPrefixPlan
kv_cache_append_prefix_resolve_plan(std::int32_t tokens,
                                    KVCacheAppendPrefixExecutionEnvelope envelope) {
    if (tokens < 1) {
        throw std::invalid_argument("kv_cache_append_prefix plan: T must be positive");
    }
    if (envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<std::uint32_t>(tokens)) {
        throw std::invalid_argument("kv_cache_append_prefix plan: invalid execution envelope");
    }
    return {
        .tokens    = tokens,
        .min_count = static_cast<std::int32_t>(envelope.min_count),
        .max_count = static_cast<std::int32_t>(envelope.max_count),
    };
}

void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& table_rows,
                                   PagedKVBatchLayerView cache, const KVCacheAppendPrefixPlan& plan,
                                   cudaStream_t stream) {
    launch_paged(k, v, positions, counts, table_rows, cache, plan, stream);
}

void kv_cache_append_prefix_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& counts, const Tensor& lanes,
                                   CyclicKVCacheLayerView cache,
                                   const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    launch_cyclic(k, v, positions, counts, lanes, cache, plan, stream);
}

namespace {

ProjectedPrefix projected_prefix(const KVCachePrefixProjection& source, const Tensor& positions,
                                 const Tensor& counts, const Tensor& selectors, const Tensor& keys,
                                 const Tensor& values, const Tensor* tables, int capacity,
                                 int pitch, const KVCacheAppendPrefixPlan& plan) {
    const auto bf16 = [](const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); };
    const auto i32  = [](const Tensor& t) { return static_cast<const std::int32_t*>(t.data); };
    return ProjectedPrefix{bf16(source.k),
                           bf16(source.v),
                           bf16(source.k_bias),
                           bf16(source.v_bias),
                           bf16(source.k_norm),
                           static_cast<const float*>(source.inv_freq.data),
                           i32(positions),
                           i32(counts),
                           i32(selectors),
                           tables ? i32(*tables) : nullptr,
                           static_cast<__nv_bfloat16*>(keys.data),
                           static_cast<__half*>(values.data),
                           source.k.nb[1] / 2,
                           source.v.nb[1] / 2,
                           plan.tokens,
                           plan.min_count,
                           plan.max_count,
                           capacity,
                           pitch,
                           source.eps,
                           source.rotary_scale};
}

} // namespace

void append_projected_prefix_launch(const KVCachePrefixProjection& source, const Tensor& positions,
                                    const Tensor& counts, const Tensor& selectors,
                                    const Tensor& keys, const Tensor& values, const Tensor* tables,
                                    int capacity, int pitch, const KVCacheAppendPrefixPlan& plan,
                                    cudaStream_t stream, const Tensor* key_scales,
                                    const Tensor* value_scales) {
    if (plan.max_count == 0) return;
    const auto p = projected_prefix(source, positions, counts, selectors, keys, values, tables,
                                    capacity, pitch, plan);
    const dim3 grid(plan.max_count, positions.ne[1]);
    if (!tables && keys.dtype == DType::BF16 &&
        source.transform == KVCachePrefixProjection::Transform::DraftRope) {
        append_draft_ring_kernel<<<grid, 256, 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto launch = [&]<int D, bool Rotate = true, class Params>(const Params& params) {
        if (tables) {
            append_projected_prefix_kernel<D, true, Params, Rotate>
                <<<grid, 256, 0, stream>>>(params);
        } else {
            append_projected_prefix_kernel<D, false, Params, Rotate>
                <<<grid, 256, 0, stream>>>(params);
        }
    };
    if (keys.dtype == DType::I8) {
        // Ring scales follow each lane's codes. Only paged caches pass separate planes.
        const QuantizedPrefix q{p, key_scales ? static_cast<__half*>(key_scales->data) : nullptr,
                                value_scales ? static_cast<__half*>(value_scales->data) : nullptr};
        if (source.transform == KVCachePrefixProjection::Transform::DraftFold) {
            launch.template operator()<128, false>(q);
        } else {
            launch.template operator()<128>(q);
        }
    } else if (source.k_norm.ne[0] == 128) {
        launch.template operator()<128>(p);
    } else {
        launch.template operator()<64>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

void append_projected_layers_launch(std::span<const KVCachePrefixLayer> layers,
                                    const Tensor& positions, const Tensor& counts,
                                    const Tensor& lanes, const Tensor& table_rows,
                                    const KVCacheAppendPrefixPlan& plan, cudaStream_t stream) {
    if (plan.max_count == 0) return;
    PrefixGroup group{};
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        if (const auto* ring = std::get_if<CyclicKVCacheLayerView>(&layer.cache)) {
            group.layers[i] = projected_prefix(layer.source, positions, counts, lanes, ring->k,
                                               ring->v, nullptr, static_cast<int>(ring->capacity),
                                               static_cast<int>(ring->padded_capacity), plan);
        } else {
            const auto& paged = std::get<PagedKVBatchLayerView>(layer.cache);
            group.layers[i]   = projected_prefix(layer.source, positions, counts, table_rows,
                                                 paged.k_pages, paged.v_pages, &paged.block_tables,
                                                 paged.block_tables.ne[0], paged.k_pages.ne[2], plan);
        }
    }
    const dim3 grid(plan.max_count, positions.ne[1], static_cast<unsigned>(layers.size()));
    if (layers.front().source.k_norm.ne[0] == 128) {
        append_projected_layers_kernel<128><<<grid, 256, 0, stream>>>(group);
    } else {
        append_projected_layers_kernel<64><<<grid, 256, 0, stream>>>(group);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
