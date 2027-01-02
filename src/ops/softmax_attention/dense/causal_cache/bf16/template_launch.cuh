#pragma once

#include "core/per_device.h"
#include "core/tensor.h"
#include "core/device.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/grouped_mma.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/key_major_volta.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/tiled_mma.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/tiled_volta.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/merge.cuh"
#include "ops/common/arch_limits.h"
#include "ops/softmax_attention/common/causal_merge_shape.h"
#include "core/device_class.h"
#include <stdexcept>

namespace ninferno::ops::detail {

template <class Geometry, bool Writable>
void validate_bf16_kv_operands(const CausalAttentionOperands& p,
                               const Bf16KvCacheView<Writable>& cache) {
    if (p.head_dim != Geometry::kHeadDim || cache.head_dim != Geometry::kHeadDim ||
        p.query_heads != Geometry::QHeads || cache.kv_heads != Geometry::KVHeads ||
        !aligned_to(p.q, 16) || !aligned_to(p.out, 16) || !aligned_to(cache.keys, 16) ||
        !aligned_to(cache.values, 16) || !p.positions || !cache.tables || p.width <= 0 ||
        p.batch < 1 || p.batch > kMaxGridYZ || cache.table_stride <= 0 || p.visible_capacity <= 0 ||
        static_cast<std::int64_t>(p.visible_capacity) >
            static_cast<std::int64_t>(cache.table_stride) * kPagedKVPageSize ||
        (cache.valid_columns && !cache.table_rows))
        throw std::invalid_argument("BF16 KV template operands do not match its geometry/layout");
}

template <int Bytes, auto Kernel>
int bf16_kv_dynamic_shared() {
    static_assert(Bytes <= kMaxSharedBytesPerBlock);
    if constexpr (Bytes > kStaticSharedBytesPerBlock) {
        static ::ninferno::PerDevice<bool> status;
        ::ninferno::allow_dynamic_smem(status, Kernel, Bytes);
    }
    return Bytes;
}

// AlignedCapable: the instance the invariant route profile launches (Grouped32); only it builds
// the aligned kernel and merge.
template <class G, class S, bool MultiBatch, bool Masked, bool Writable, class Input,
          bool AlignedCapable = false, bool KeyMask = false, bool Sides = false>
void launch_bf16_kv_grouped_mma(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache,
                                Input input, Bf16KvPartition partition, CausalPartialView partials,
                                cudaStream_t stream, CausalKeyBlockMask key_mask = {}) {
    static_assert(!KeyMask || !AlignedCapable);
    static_assert(!Sides || (MultiBatch && Masked && !AlignedCapable));
    static_assert(Writable == Input::writes_cache);
    validate_bf16_kv_operands<G>(p, cache);
    if ((S::kFixedWidth && p.width != S::kFixedWidth) || partition.capacity < 1 ||
        partition.capacity > 256 || partition.normal_target < 1 || partition.long_target < 1 ||
        partition.key_rows != S::kKeyRows || (partition.aligned && !AlignedCapable) ||
        (partition.aligned ? Bf16KvPartition::aligned_live(p.visible_capacity)
                           : partition.live(p.visible_capacity))
                .splits > partition.capacity ||
        !partials.acc || !partials.maximum || !partials.sum ||
        (!Sides && MultiBatch != (p.batch > 1)) || Sides != (p.places != nullptr) ||
        Masked != (cache.valid_columns != nullptr))
        throw std::invalid_argument("BF16 grouped attention: invalid partition or metadata");
    if constexpr (Input::writes_cache) {
        if (!input.k || !input.v) throw std::invalid_argument("BF16 grouped append requires K/V");
    }
    const auto launch = [&]<bool Aligned>() {
        static constexpr auto kernel =
            bf16_kv_grouped_mma_kernel<G, S, MultiBatch, Masked, Input, Aligned, KeyMask, Sides>;
        constexpr int bytes   = sizeof(Bf16KvGroupedStorage<G, S>);
        int dynamic           = 0;
        if constexpr (bytes > kStaticSharedBytesPerBlock)
            dynamic = bf16_kv_dynamic_shared<bytes, kernel>();
        const dim3 grid(G::KVHeads * div_up(p.width * G::GroupSize, S::kQueryRows),
                        partition.capacity, p.batch);
        kernel<<<grid, S::kThreads, dynamic, stream>>>(
            p.q, input, p.positions, cache.keys, cache.values, cache.tables, cache.valid_columns,
            cache.table_rows, cache.table_stride, p.width, p.scale, partition, partials, key_mask,
            p.places);
        CUDA_CHECK(cudaGetLastError());
    };
    if constexpr (AlignedCapable) {
        if (partition.aligned) return launch.template operator()<true>();
    }
    launch.template operator()<false>();
}

// Volta's width-1 decode (key_major_volta.cuh): the GroupedDecode instance's partition and
// partials, read by the same merge.
template <class G, bool MultiBatch, bool Masked, bool Writable, class Input>
void launch_bf16_kv_key_major_volta(const CausalAttentionOperands& p,
                                    Bf16KvCacheView<Writable> cache, Input input,
                                    Bf16KvPartition partition, CausalPartialView partials,
                                    cudaStream_t stream) {
    static_assert(Writable == Input::writes_cache && kBf16KvVoltaKeyMajor<G>);
    validate_bf16_kv_operands<G>(p, cache);
    if (p.width != 1 || partition.aligned || partition.key_rows != kBf16KvVoltaStepKeys ||
        partition.capacity < 1 || partition.capacity > 256 || partition.normal_target < 1 ||
        partition.long_target < 1 ||
        partition.live(p.visible_capacity).splits > partition.capacity || !partials.acc ||
        !partials.maximum || !partials.sum || MultiBatch != (p.batch > 1) ||
        Masked != (cache.valid_columns != nullptr))
        throw std::invalid_argument("BF16 Volta decode: invalid partition or metadata");
    if constexpr (Input::writes_cache) {
        if (!input.k || !input.v) throw std::invalid_argument("BF16 Volta decode requires K/V");
    }
    const dim3 grid(G::KVHeads, partition.capacity, p.batch);
    bf16_kv_key_major_volta_kernel<G, MultiBatch, Masked, Input>
        <<<grid, kBf16KvVoltaWarps * 32, 0, stream>>>(
            p.q, input, p.positions, cache.keys, cache.values, cache.tables, cache.valid_columns,
            cache.table_rows, cache.table_stride, p.scale, partition, partials);
    CUDA_CHECK(cudaGetLastError());
}

template <class G, class S, bool MultiBatch, bool Masked, bool Writable,
          bool AlignedCapable = false>
void launch_bf16_kv_merge(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache,
                          Bf16KvPartition partition, CausalPartialView partials,
                          cudaStream_t stream) {
    if (partition.capacity > S::kThreads)
        throw std::invalid_argument("BF16 merge capacity exceeds the reduction block");
    if (!aligned_to(partials.acc, 16))
        throw std::invalid_argument("BF16 merge: the partials need 16-byte alignment");
    const int columns = p.width * p.batch;
    if (partition.capacity <= 4 && (AlignedCapable || !partition.aligned)) {
        const dim3 grid(G::QHeads * 4, p.width, p.batch);
        bf16_stripe_merge_kernel<G><<<grid, 32, 0, stream>>>(partials, p.positions,
                                                             Masked ? cache.valid_columns : nullptr,
                                                             p.width, partition, p.out, p.gate);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // The column chunk by the law of causal_merge_shape.h: the grid, the splits and the SMs.
    const int d_chunk = causal_merge_d_chunk(S::kDChunk, false, G::QHeads, columns,
                                             partition.capacity, device_class().sms);
    const auto launch = [&]<bool Aligned, class Schedule>() {
        const dim3 grid(G::QHeads, div_up(G::kHeadDim, Schedule::kDChunk), columns);
        // One CTA per full 256-column row. Use direct column owners
        // only for the upper half of the short-statistics capacity.
        const auto fold = [&]() {
            if constexpr (Schedule::kDChunk == 256) {
                if (partition.capacity >= 8 && partition.capacity <= 16)
                    return bf16_kv_merge_kernel<G, Schedule, MultiBatch, Masked, Aligned, true,
                                                true>;
            }
            return partition.capacity <= 16
                       ? bf16_kv_merge_kernel<G, Schedule, MultiBatch, Masked, Aligned, true>
                       : bf16_kv_merge_kernel<G, Schedule, MultiBatch, Masked, Aligned, false>;
        }();
        fold<<<grid, Schedule::kThreads, 0, stream>>>(partials.acc, partials.maximum, partials.sum,
                                                      p.positions, cache.valid_columns, p.width,
                                                      p.batch, partition, p.out, p.gate);
        CUDA_CHECK(cudaGetLastError());
    };
    const auto shaped = [&]<bool Aligned>() {
        if constexpr (S::kDChunk > kCausalMergeNarrowDChunk) {
            if (d_chunk == kCausalMergeNarrowDChunk)
                return launch.template
                operator()<Aligned, Bf16KvMergeSchedule<kCausalMergeNarrowDChunk, S::kThreads>>();
        }
        launch.template operator()<Aligned, S>();
    };
    if constexpr (AlignedCapable) {
        if (partition.aligned) return shaped.template operator()<true>();
    } else {
        if (partition.aligned)
            throw std::invalid_argument("BF16 merge: aligned splits need the aligned instance");
    }
    shaped.template operator()<false>();
}

template <class Geometry, class Schedule, bool KeyMask = false>
void launch_bf16_kv_tiled_mma(const CausalAttentionOperands& p, Bf16KvReadView cache,
                              cudaStream_t stream, CausalKeyBlockMask key_mask = {}) {
    validate_bf16_kv_operands<Geometry>(p, cache);
    if (p.batch != 1)
        throw std::invalid_argument("BF16 tiled attention requires a complete single-row query");
    const auto launch = [&]<class Metadata>(Metadata metadata) {
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 75
        // Volta: the same partition on mma.m8n8k4 (tiled_volta.cuh, #1255), 64 query rows a CTA
        // whatever the plan's tile (Tiled128 included).
        // A key mask takes the MMA kernel's FMA emulation instead.
        if constexpr (Geometry::kHeadDim == 256 && !KeyMask) {
            static constexpr auto kernel = bf16_kv_tiled_volta_kernel<Geometry, Metadata>;
            const int bytes =
                bf16_kv_dynamic_shared<bf16_kv_volta_tiled_shared_bytes<Geometry>, kernel>();
            const dim3 grid(div_up(p.width, kBf16KvVoltaTiledRows), Geometry::QHeads);
            kernel<<<grid, kBf16KvVoltaTiledThreads, bytes, stream>>>(
                p.q, cache.keys, cache.values, metadata, p.positions, p.scale, p.out, p.width);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#endif
        static constexpr auto kernel =
            bf16_kv_tiled_mma_kernel<Geometry, Schedule, Metadata, KeyMask>;
        const int bytes =
            bf16_kv_dynamic_shared<bf16_kv_tiled_shared_bytes<Geometry, Schedule>, kernel>();
        const dim3 grid(div_up(p.width, Schedule::kQueryRows), Geometry::QHeads);
        kernel<<<grid, Schedule::kThreads, bytes, stream>>>(p.q, cache.keys, cache.values, metadata,
                                                            p.positions, p.scale, p.out, p.width,
                                                            key_mask);
        CUDA_CHECK(cudaGetLastError());
    };
    if (!cache.table_rows) {
        launch(PagedKVDirectMetadata{cache.tables});
    } else if (cache.valid_columns) {
        launch(PagedKVBatchMetadata<true>{cache.tables, cache.valid_columns, cache.table_rows,
                                          cache.table_stride});
    } else {
        launch(PagedKVBatchMetadata<false>{cache.tables, nullptr, cache.table_rows,
                                           cache.table_stride});
    }
}

} // namespace ninferno::ops::detail
