// ninferno::ops - causal cached Softmax Attention validation and finite route dispatch.
#include "ninferno/ops/softmax_attention.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/sigmoid_mul.h"

#include "core/layout.h"
#include "core/paged_kv_storage.h"
#include "core/weight_walk.h"
#include "ops/common/tensor_checks.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/launch.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/launch.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/plan.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/launch.h"
#include "ops/softmax_attention/dense/causal_cache/k8v4/plan.h"
#include "ops/softmax_attention/dense/causal_cache/k8v4/launch.h"
#include "ops/softmax_attention/dense/causal_cache/kv_move.h"
#include "ops/softmax_attention/dense/causal_cache/plan_rules.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops {

namespace {

constexpr std::int32_t kHeadDim             = detail::kCausalHeadDim;
constexpr float kExpectedScale              = 0.0625f;

void require_causal_geometry(AttentionHeadGeometry geometry, const char* op) {
    if (!valid_attention_head_geometry(geometry) || geometry.head_dim != kHeadDim ||
        !detail::causal_geometry_supported(geometry.query_heads, geometry.kv_heads)) {
        // Which geometries are, said before any launch (the one list, causal_geometry.h).
        std::string listed;
        for (const detail::CausalHeadPair pair : detail::kCausalHeadPairs) {
            listed += (listed.empty() ? "" : ", ") + std::to_string(pair.query_heads) + "/" +
                      std::to_string(pair.kv_heads);
        }
        // Its kind (#312): a geometry no attention has is not a call; a valid one without a kernel
        // is not compiled.
        const auto kind = valid_attention_head_geometry(geometry) ? detail::CausalRestriction::Coverage
                                                                  : detail::CausalRestriction::Semantic;
        throw std::invalid_argument(std::string(op) + ": unsupported head geometry " +
                                    std::to_string(geometry.query_heads) + "/" +
                                    std::to_string(geometry.kv_heads) + " x " +
                                    std::to_string(geometry.head_dim) + " (query/KV heads x head_dim; " +
                                    "supported: " + listed + " x " +
                                    std::to_string(detail::kCausalHeadDim) + ") (" +
                                    detail::causal_restriction_name(kind) + ")");
    }
}

std::uint32_t validate_cache(const PagedKVLayerView& cache, std::int32_t kv_heads, const char* op) {
    PagedKVStorageLayout layout{};
    try {
        layout = paged_kv_storage_layout(cache.storage, kHeadDim);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or storage");
    }
    if (cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or storage");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_table.ne[0];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    if (cache.k_pages.dtype != layout.key.data_dtype ||
        cache.v_pages.dtype != layout.value.data_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache data dtype");
    }
    require_shape(cache.k_pages, layout.key.data_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache k pages");
    require_shape(cache.v_pages, layout.value.data_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache v pages");
    require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
    require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    if (cache.block_table.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block table must be I32");
    }
    require_shape(cache.block_table, logical_pages, 1, 1, 1, op, "block table");
    require_contiguous_nonnull(cache.block_table, op, "block table");

    const auto validate_scale = [&](const Tensor& tensor, const PagedKVVectorLayout& vector,
                                    const char* name) {
        if (!vector.has_scale()) {
            if (tensor.data != nullptr) {
                throw std::invalid_argument(std::string(op) +
                                            ": unscaled KV cache must not have scales");
            }
            return;
        }
        if (tensor.dtype != vector.scale_dtype) {
            throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
        }
        require_shape(tensor, vector.scale_leading_extent, kPagedKVPageSize, kv_heads,
                      physical_pages, op, name);
        require_contiguous_nonnull(tensor, op, name);
    };
    validate_scale(cache.k_scale_pages, layout.key, "cache k scale pages");
    validate_scale(cache.v_scale_pages, layout.value, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

std::uint32_t validate_batch_cache(const PagedKVBatchLayerView& cache, std::int32_t kv_heads,
                                   const char* op) {
    PagedKVStorageLayout layout{};
    try {
        layout = paged_kv_storage_layout(cache.storage, kHeadDim);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or storage");
    }
    if (cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or storage");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_tables.ne[0];
    const std::int32_t table_rows     = cache.block_tables.ne[1];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 || table_rows <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    if (cache.k_pages.dtype != layout.key.data_dtype ||
        cache.v_pages.dtype != layout.value.data_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache data dtype");
    }
    require_shape(cache.k_pages, layout.key.data_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache k pages");
    require_shape(cache.v_pages, layout.value.data_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache v pages");
    require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
    require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    if (cache.block_tables.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block tables must be I32");
    }
    require_shape(cache.block_tables, logical_pages, table_rows, 1, 1, op, "block tables");
    require_contiguous_nonnull(cache.block_tables, op, "block tables");

    const auto validate_scale = [&](const Tensor& tensor, const PagedKVVectorLayout& vector,
                                    const char* name) {
        if (!vector.has_scale()) {
            if (tensor.data != nullptr) {
                throw std::invalid_argument(std::string(op) +
                                            ": unscaled KV cache must not have scales");
            }
            return;
        }
        if (tensor.dtype != vector.scale_dtype) {
            throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
        }
        require_shape(tensor, vector.scale_leading_extent, kPagedKVPageSize, kv_heads,
                      physical_pages, op, name);
        require_contiguous_nonnull(tensor, op, name);
    };
    validate_scale(cache.k_scale_pages, layout.key, "cache k scale pages");
    validate_scale(cache.v_scale_pages, layout.value, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

void validate_envelope(CausalAttentionExecutionEnvelope envelope, const PagedKVLayerView& cache,
                       std::int32_t tokens, const char* op) {
    const std::uint32_t capacity = validate_cache(cache, cache.num_kv_heads, op);
    if (envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope");
    }
    if (envelope.max_visible_keys < static_cast<std::uint32_t>(tokens)) {
        throw std::invalid_argument(std::string(op) + ": execution envelope is shorter than T");
    }
}

void validate_attention_tensors(const Tensor& q, const Tensor& positions, const Tensor& out,
                                AttentionHeadGeometry geometry, const PagedKVLayerView& cache,
                                CausalAttentionExecutionEnvelope envelope, float scale,
                                const char* op) {
    require_causal_geometry(geometry, op);
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": positions must be I32");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(256)");
    }
    const std::int32_t q_heads  = geometry.query_heads;
    const std::int32_t kv_heads = geometry.kv_heads;
    const std::int32_t tokens   = q.ne[2];
    if (tokens <= 0) { throw std::invalid_argument(std::string(op) + ": T must be positive"); }
    require_shape(q, kHeadDim, q_heads, tokens, 1, op, "q");
    require_shape(positions, tokens, 1, 1, 1, op, "positions");
    require_shape(out, kHeadDim, q_heads, tokens, 1, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    validate_envelope(envelope, cache, tokens, op);
}

void validate_batched_attention_tensors(const Tensor& q, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& kv_table_rows,
                                        const Tensor& out, const PagedKVBatchLayerView& cache,
                                        AttentionHeadGeometry geometry,
                                        CausalAttentionExecutionEnvelope envelope, float scale,
                                        const char* op) {
    require_causal_geometry(geometry, op);
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    const bool masked = valid_columns.data != nullptr;
    if (positions.dtype != DType::I32 || kv_table_rows.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument(std::string(op) + ": batch metadata must be I32");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(256)");
    }
    const std::int32_t q_heads  = geometry.query_heads;
    const std::int32_t kv_heads = geometry.kv_heads;
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    if (const auto refusal =
            detail::causal_domain_refusal(q_heads, kv_heads, batch, width, width, envelope)) {
        throw std::invalid_argument(detail::causal_refusal_message(op, *refusal));
    }
    require_shape(q, kHeadDim, q_heads, width, batch, op, "q");
    require_shape(positions, width, batch, 1, 1, op, "positions");
    if (masked) { require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns"); }
    require_shape(kv_table_rows, batch, 1, 1, 1, op, "KV table rows");
    require_shape(out, kHeadDim, q_heads, width, batch, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    if (masked) { require_contiguous_nonnull(valid_columns, op, "valid columns"); }
    require_contiguous_nonnull(kv_table_rows, op, "KV table rows");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    const std::uint32_t capacity = validate_batch_cache(cache, kv_heads, op);
    if (cache.block_tables.ne[1] < batch || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity ||
        (!masked && envelope.max_visible_keys < static_cast<std::uint32_t>(width))) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope or table");
    }
}

// The keys and values a call reads, for the companion of the graph it is captured in
// (core/weight_walk.h): of a length in the middle of the graph's.
void tell_companion(KvCacheStorage storage, std::int32_t kv_heads, std::int32_t batch,
                    CausalAttentionExecutionEnvelope envelope, cudaStream_t stream) {
    if (!WeightWalk::follows(stream)) return;
    const PagedKVStorageLayout layout = paged_kv_storage_layout(storage, kHeadDim);
    const std::uint64_t keys =
        (std::uint64_t{envelope.min_visible_keys} + envelope.max_visible_keys) / 2;
    WeightWalk::passes(stream, keys * static_cast<std::uint64_t>(kv_heads) *
                                   static_cast<std::uint64_t>(batch) *
                                   (layout.key.physical_bytes() + layout.value.physical_bytes()));
}

} // namespace

bool causal_softmax_attention_supports(AttentionHeadGeometry geometry) noexcept {
    return valid_attention_head_geometry(geometry) && geometry.head_dim == kHeadDim &&
           detail::causal_geometry_supported(geometry.query_heads, geometry.kv_heads);
}

std::size_t causal_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_width,
    std::int32_t max_width, DeviceExecutionView execution) {
    require_causal_geometry(geometry, "causal_softmax_attention workspace");
    const std::int32_t q_heads  = geometry.query_heads;
    const std::int32_t kv_heads = geometry.kv_heads;
    try {
        (void)paged_kv_storage_layout(cache_storage, kHeadDim);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument(
            "causal_softmax_attention workspace: a KV storage the kernels do not read at this head "
            "size (not compiled)");
    }
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("causal_softmax_attention workspace: no multiprocessors");
    }
    if (const auto refusal = detail::causal_domain_refusal(q_heads, kv_heads, batch_size, min_width,
                                                           max_width, envelope)) {
        throw std::invalid_argument(
            detail::causal_refusal_message("causal_softmax_attention workspace", *refusal));
    }

    if (cache_storage == KvCacheStorage::BFloat16)
        return detail::bf16_kv_workspace_bytes(q_heads, kv_heads, batch_size, min_width, max_width,
                                               envelope, execution.multiprocessor_count);

    if (cache_storage == KvCacheStorage::Fp8E4M3Row256)
        return detail::fp8_kv_workspace_bytes(q_heads, kv_heads, batch_size, min_width, max_width,
                                              envelope, execution.multiprocessor_count);

    if (cache_storage == KvCacheStorage::Int8Group64)
        return detail::int8_kv_workspace_bytes(q_heads, kv_heads, batch_size, min_width, max_width,
                                               envelope, execution.multiprocessor_count);

    if (cache_storage == KvCacheStorage::Nvfp4Group16)
        return detail::nvfp4_kv_workspace_bytes(q_heads, kv_heads, batch_size, min_width, max_width,
                                                envelope, execution.multiprocessor_count);

    return detail::k8v4_kv_workspace_bytes(q_heads, kv_heads, batch_size, min_width, max_width,
                                           envelope, execution.multiprocessor_count);
}

// FUSION-SITE: kv_write_attention
void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution, const Tensor* gate,
                              const Tensor* places) {
    constexpr const char* op = "causal_softmax_attention";
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument(std::string(op) + ": SM count must be positive");
    }
    validate_batched_attention_tensors(q, positions, valid_columns, kv_table_rows, out, cache,
                                       geometry, envelope, scale, op);
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("causal_softmax_attention: k/v must be BF16");
    }
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    const std::int32_t kv_heads = geometry.kv_heads;
    require_shape(k, kHeadDim, kv_heads, width, batch, op, "k");
    require_shape(v, kHeadDim, kv_heads, width, batch, op, "v");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
    if (gate) {
        if (gate->dtype != DType::BF16)
            throw std::invalid_argument("causal_softmax_attention: gate must be BF16");
        require_shape(*gate, kHeadDim, q.ne[1], width, batch, op, "gate");
        require_contiguous_nonnull(*gate, op, "gate");
    }
    if (places) {
        if (places->dtype != DType::I32)
            throw std::invalid_argument("causal_softmax_attention: places must be I32");
        require_shape(*places, width, batch, 1, 1, op, "places");
        require_contiguous_nonnull(*places, op, "places");
        if (valid_columns.data == nullptr || width < 2 || width > detail::kCausalMaxBatchedWidth)
            throw std::invalid_argument("causal_softmax_attention: places need 2 to 16 columns "
                                        "and the live ones");
        // The prompt kernel, every call's under the prefill profile (causal_prompt_takes), knows
        // one chain a row.
        if (invariant_routes_active() || prefill_routes_active())
            throw std::invalid_argument("causal_softmax_attention: no places under the invariant "
                                        "or the prefill route profile");
    }

    tell_companion(cache.storage, kv_heads, batch, envelope, execution.stream);
    bool gated = false;
    if (cache.storage == KvCacheStorage::BFloat16) {
        gated = detail::bf16_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows,
                                                 scale, cache, envelope, workspace, out, execution,
                                                 gate, places);
    } else if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        gated = detail::fp8_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows,
                                                scale, cache, envelope, workspace, out, execution,
                                                gate, places);
    } else if (cache.storage == KvCacheStorage::Int8Group64) {
        gated = detail::int8_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows,
                                                 scale, cache, envelope, workspace, out, execution,
                                                 gate, places);
    } else if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        detail::nvfp4_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                          cache, envelope, workspace, out, execution, places);
    } else {
        detail::k8v4_kv_append_attention(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                         cache, envelope, workspace, out, execution, places);
    }
    if (gate && !gated) sigmoid_mul(*gate, out, execution.stream);
}

void causal_kv_move(std::span<const PagedKVBatchLayerView> layers, const Tensor& kv_table_rows,
                    const Tensor& from, const Tensor& to, cudaStream_t stream) {
    const auto fail = [](const char* what) {
        throw std::invalid_argument(std::string("causal_kv_move: ") + what);
    };
    if (layers.empty()) { fail("no layers"); }
    const PagedKVBatchLayerView& first = layers.front();
    const PagedKVStorageLayout layout  = paged_kv_storage_layout(first.storage, first.head_dim);
    if (first.num_kv_heads <= 0 || first.block_tables.data == nullptr) { fail("invalid cache"); }
    for (const PagedKVBatchLayerView& layer : layers) {
        if (layer.storage != first.storage || layer.head_dim != first.head_dim ||
            layer.num_kv_heads != first.num_kv_heads ||
            layer.block_tables.data != first.block_tables.data) {
            fail("the layers are not of one cache");
        }
        if (layer.k_pages.data == nullptr || layer.v_pages.data == nullptr ||
            (layer.k_scale_pages.data != nullptr) != layout.key.has_scale() ||
            (layer.v_scale_pages.data != nullptr) != layout.value.has_scale()) {
            fail("a layer without its planes");
        }
    }
    for (const Tensor* t : {&kv_table_rows, &from, &to}) {
        if (t->dtype != DType::I32 || t->data == nullptr || !t->is_contiguous() || t->ne[0] <= 0 ||
            t->ne[0] != from.ne[0] || t->numel() != t->ne[0]) {
            fail("rows, from and to must be I32 [B]");
        }
    }
    detail::causal_kv_move_launch(layers, kv_table_rows, from, to, stream);
}

void causal_softmax_attention_cached(const Tensor& q, const Tensor& positions,
                                     AttentionHeadGeometry geometry, float scale,
                                     const PagedKVLayerView& cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, Tensor& out,
                                     DeviceExecutionView execution) {
    constexpr const char* op = "causal_softmax_attention_cached";
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument(std::string(op) + ": SM count must be positive");
    }
    validate_attention_tensors(q, positions, out, geometry, cache, envelope, scale, op);

    tell_companion(cache.storage, geometry.kv_heads, 1, envelope, execution.stream);
    if (cache.storage == KvCacheStorage::BFloat16) {
        detail::bf16_kv_cached_attention(q, positions, scale, cache, envelope, workspace, out,
                                         execution);
        return;
    }

    if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        detail::fp8_kv_cached_attention(q, positions, scale, cache, envelope, workspace, out,
                                        execution);
        return;
    }

    if (cache.storage == KvCacheStorage::Int8Group64) {
        detail::int8_kv_cached_attention(q, positions, scale, cache, envelope, workspace, out,
                                         execution);
        return;
    }

    if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        detail::nvfp4_kv_cached_attention(q, positions, scale, cache, envelope, workspace, out,
                                          execution);
        return;
    }

    detail::k8v4_kv_cached_attention(q, positions, scale, cache, envelope, workspace, out,
                                     execution);
}

} // namespace ninferno::ops
