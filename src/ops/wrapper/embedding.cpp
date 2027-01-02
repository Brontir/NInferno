// ninferno::ops - embedding wrapper: public api validation and qtype dispatch.
#include "ninferno/ops/embedding.h"
#include "ninferno/ops/scalar.h"

#include "ops/common/math.h"
#include "ops/common/tensor_checks.h"
#include "ops/generic/route_table.h" // qtype_name
#include "ops/linear/fp8/fp8_format.h"
#include "ops/generic/generic_gemm.h"
#include "ops/launcher/prepare_masked_block.h"
#include "ops/launcher/embed_gather.h" // detail::embed_gather_*_launch
#include "core/weight_view.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b) {
    if (b != 0 && a > std::numeric_limits<std::uint64_t>::max() / b) {
        throw std::overflow_error("embedding: weight payload size overflows uint64");
    }
    return a * b;
}

std::int32_t align_up_i32(std::int32_t x, std::int32_t m) {
    const std::int64_t y = round_up(static_cast<std::int64_t>(x), static_cast<std::int64_t>(m));
    if (y > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("embedding: padded shape overflows int32");
    }
    return static_cast<std::int32_t>(y);
}

void require_ids_shape(const Tensor& ids) {
    if (ids.ne[1] != 1 || ids.ne[2] != 1 || ids.ne[3] != 1) {
        throw std::invalid_argument("embedding: ids must have shape [T]");
    }
}

void require_out_shape(const Tensor& ids, const Tensor& out) {
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("embedding: out must have shape [d,T]");
    }
    if (out.ne[1] != ids.ne[0]) {
        throw std::invalid_argument("embedding: out T dimension must match ids");
    }
}

void require_weight_2d(const Weight& table) {
    if (table.ndim != 2) { throw std::invalid_argument("embedding: table must be 2-D [vocab,d]"); }
    if (table.shape[0] <= 0 || table.shape[1] <= 0) {
        throw std::invalid_argument("embedding: table shape must be positive");
    }
}

void require_dense_metadata(const Weight& table, const Tensor& out) {
    if (table.layout != QuantLayout::Contiguous) {
        throw std::invalid_argument("embedding: BF16 table must be Contiguous");
    }
    require_weight_2d(table);
    if (table.shape[1] != out.ne[0]) {
        throw std::invalid_argument("embedding: dense table d must match out.ne[0]");
    }
    if (table.qhigh != nullptr || table.high_plane_bytes != 0) {
        throw std::invalid_argument("embedding: dense table high plane must be null");
    }
    const std::uint64_t expected =
        checked_mul_u64(checked_mul_u64(static_cast<std::uint64_t>(table.shape[0]),
                                        static_cast<std::uint64_t>(table.shape[1])),
                        2);
    if (table.payload_bytes != 0 && table.payload_bytes < expected) {
        throw std::invalid_argument("embedding: dense payload is too small");
    }
}

void require_q6_metadata(const Weight& table, const Tensor& out) {
    if (table.layout != QuantLayout::RowSplit) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 table must be RowSplit");
    }
    require_weight_2d(table);
    if (table.group_size != 64 || table.group != 64) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 table group must be 64");
    }
    if (table.scale_dtype != DType::FP16) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 table scale dtype must be FP16");
    }
    if (table.padded_shape[0] != table.shape[0] ||
        table.padded_shape[1] != align_up_i32(table.shape[1], 128)) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 padded shape is invalid");
    }
    if (table.shape[1] != out.ne[0]) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 table d must match out.ne[0]");
    }
    const std::uint64_t kg = static_cast<std::uint64_t>(table.padded_shape[1] / 64);
    const std::uint64_t nibble_plane_bytes =
        checked_mul_u64(checked_mul_u64(static_cast<std::uint64_t>(table.shape[0]), kg), 32);
    const std::uint64_t high_plane_bytes =
        checked_mul_u64(checked_mul_u64(static_cast<std::uint64_t>(table.shape[0]), kg), 16);
    const std::uint64_t scale_plane_bytes =
        checked_mul_u64(checked_mul_u64(static_cast<std::uint64_t>(table.shape[0]), kg), 2);
    const std::uint64_t high_plane_off = ((nibble_plane_bytes + 255u) / 256u) * 256u;
    const std::uint64_t scale_plane_off =
        high_plane_off + ((high_plane_bytes + 255u) / 256u) * 256u;
    const std::uint64_t expected = scale_plane_off + scale_plane_bytes;
    if (table.payload_bytes != 0 && table.payload_bytes < expected) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 payload is too small");
    }
    if (table.qdata == nullptr || table.qhigh == nullptr || table.scales == nullptr) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 planes must be non-null");
    }
    if (table.high_plane_bytes < high_plane_bytes) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 high plane is too small");
    }
}

void require_q8_metadata(const Weight& table, const Tensor& out) {
    if (table.layout != QuantLayout::RowSplit) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 table must be RowSplit");
    }
    require_weight_2d(table);
    if (table.group_size != 32 || table.group != 32) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 table group must be 32");
    }
    if (table.scale_dtype != DType::FP16) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 table scale dtype must be FP16");
    }
    if (table.padded_shape[0] != table.shape[0] ||
        table.padded_shape[1] != align_up_i32(table.shape[1], 128)) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 padded shape is invalid");
    }
    if (table.shape[1] != out.ne[0]) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 table d must match out.ne[0]");
    }
    const std::uint64_t kg = static_cast<std::uint64_t>(table.padded_shape[1] / 32);
    const std::uint64_t code_plane_bytes =
        checked_mul_u64(checked_mul_u64(static_cast<std::uint64_t>(table.shape[0]), kg), 32);
    const std::uint64_t scale_plane_bytes =
        checked_mul_u64(checked_mul_u64(static_cast<std::uint64_t>(table.shape[0]), kg), 2);
    const std::uint64_t scale_plane_off = ((code_plane_bytes + 255u) / 256u) * 256u;
    const std::uint64_t expected        = scale_plane_off + scale_plane_bytes;
    if (table.payload_bytes != 0 && table.payload_bytes < expected) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 payload is too small");
    }
    if (table.qdata == nullptr || table.scales == nullptr) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 planes must be non-null");
    }
    if (table.qhigh != nullptr || table.high_plane_bytes != 0) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 high plane must be empty");
    }
}

void require_fp8_metadata(const Weight& table, const Tensor& out) {
    constexpr std::int32_t kVocabulary = 248320;
    constexpr std::int32_t kHidden     = 5120;
    if (table.n != kVocabulary || table.k != kHidden || out.ne[0] != kHidden) {
        throw std::invalid_argument("embedding: unsupported FP8 table shape");
    }
    if ((reinterpret_cast<std::uintptr_t>(out.data) &
         (static_cast<std::uintptr_t>(alignof(std::uint32_t)) - 1)) != 0) {
        throw std::invalid_argument("embedding: FP8 output must be 4-byte aligned");
    }
    (void)detail::validate_fp8_weight(table, "embedding");
}

bool is_empty_T(const Tensor& ids, const Tensor& out) { return ids.ne[0] == 0 || out.ne[1] == 0; }

void require_non_empty_tensors(const Tensor& ids, const Tensor& out) {
    if (!ids.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("embedding: ids/out must be contiguous");
    }
    if (ids.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("embedding: ids/out data must be non-null");
    }
}

} // namespace

bool try_gemma4_ple_lookup(const Tensor& ids, const Weight& table, const Tensor& weight, float eps,
                           float projection_scale, float embedding_scale, float input_scale,
                           Tensor& projection, cudaStream_t stream) {
    const auto width  = weight.ne[0];
    const auto rows   = projection.ne[0];
    const auto tokens = ids.ne[0];
    const bool dense  = table.qtype == QType::BF16;
    // Longer gathers can saturate the mapped link. For narrow Q8 slices
    // the separate scale-plane transactions dominate the saved launch.
    if ((!dense && (table.qtype != QType::Q8_G32_FP16 || width < 256)) ||
        (width != 64 && width != 128 && width != 256 && width != 512) || rows < 3072 ||
        rows % width || rows % 128 || tokens < 1 || tokens > 3 ||
        std::int64_t(tokens) * rows > 32768)
        return false;
    require_ids_shape(ids);
    require_out_shape(ids, projection);
    require_non_empty_tensors(ids, projection);
    if (ids.dtype != DType::I32 || !table.qdata) {
        throw std::invalid_argument("gemma4_ple_lookup: expected I32 ids and a non-null table");
    }
    if (dense)
        require_dense_metadata(table, projection);
    else
        require_q8_metadata(table, projection);
    const auto alignment = reinterpret_cast<std::uintptr_t>(table.qdata) |
                           reinterpret_cast<std::uintptr_t>(projection.data) |
                           reinterpret_cast<std::uintptr_t>(ids.data) |
                           reinterpret_cast<std::uintptr_t>(weight.data) |
                           (dense ? 0 : reinterpret_cast<std::uintptr_t>(table.scales));
    if (alignment % 4) return false;
    detail::gemma4_ple_lookup_launch(ids, table, weight, eps, projection_scale, embedding_scale,
                                     input_scale, projection, stream);
    return true;
}

void embedding(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream) {
    if (ids.dtype != DType::I32) { throw std::invalid_argument("embedding: ids must be I32"); }
    if (out.dtype != DType::BF16) { throw std::invalid_argument("embedding: out must be BF16"); }

    (void)numel_allow_zero(ids, "embedding", "ids");
    (void)numel_allow_zero(out, "embedding", "out");
    require_ids_shape(ids);
    require_out_shape(ids, out);

    switch (table.qtype) {
    case QType::BF16: {
        require_dense_metadata(table, out);
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        if (table.qdata == nullptr) {
            throw std::invalid_argument("embedding: dense table data must be non-null");
        }
        const Tensor dense = as_dense(table);
        detail::embed_gather_dense_launch(ids, dense, out, stream);
    } break;
    case QType::Q6_G64_FP16:
        require_q6_metadata(table, out);
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        detail::embed_gather_q6_launch(ids, table, out, stream);
        break;
    case QType::Q8_G32_FP16:
        require_q8_metadata(table, out);
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        detail::embed_gather_q8_launch(ids, table, out, stream);
        break;
    case QType::FP8_E4M3FN_ROW_BF16:
        require_fp8_metadata(table, out);
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        detail::embed_gather_fp8_launch(ids, table, out, stream);
        break;
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_Q3_K:
    case QType::GGML_Q2_K:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_Q4_0:
    case QType::GGML_Q4_1:
    case QType::GGML_Q5_0:
    case QType::GGML_Q5_1:
    case QType::GGML_IQ4_NL:
    case QType::GGML_IQ2_XXS:
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ1_S:
    case QType::GGML_IQ1_M:
    case QType::GGML_TQ1_0:
    case QType::GGML_TQ2_0:
    case QType::GGML_Q1_0:
    case QType::GGML_Q2_0:
        if (table.shape[1] != out.ne[0]) {
            throw std::invalid_argument("embedding: ggml table d must match out.ne[0]");
        }
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        detail::embed_gather_generic_launch(ids, table, out, stream);
        break;
    default:
        // Any other format the generic projection path decodes (Q4/Q5 G64, Q3, zero-point int4,
        // ...): a checkpoint's embedding is gathered in the format it was published in.
        if (!detail::generic::supports(table)) {
            throw std::invalid_argument(
                "embedding: the token table is stored as " +
                detail::generic::format_label(table.qtype) +
                " in a layout this build cannot read; reconvert the model with this build's "
                "ninferno-convert");
        }
        if (table.k != out.ne[0]) {
            throw std::invalid_argument("embedding: table width must match out.ne[0]");
        }
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        detail::embed_gather_generic_launch(ids, table, out, stream);
    }
}

bool try_embedding_norm(const Tensor& ids, const Weight& table, float scale, const Tensor& weight,
                        float eps, Tensor& x, Tensor& out, cudaStream_t stream) {
    const auto d     = x.ne[0];
    const auto t     = ids.ne[0];
    const bool dense = table.qtype == QType::BF16;
    if ((dense ? scale != 1.f : table.qtype != QType::Q8_G32_FP16) || d < 1536 || d > 6144 ||
        d % 128 || t < 1 || t > 1024)
        return false;
    // A dense lookup reads a full activation plane and writes two.
    // Once this traffic dominates launch cost, the separate vector
    // gather wins some displaced-row cases.
    if (dense && std::int64_t(d) * t > (1 << 20)) return false;
    require_ids_shape(ids);
    require_out_shape(ids, x);
    require_non_empty_tensors(ids, x);
    if (ids.dtype != DType::I32 || !table.qdata) {
        throw std::invalid_argument("embedding_norm: expected I32 ids and a non-null table");
    }
    if (dense)
        require_dense_metadata(table, x);
    else
        require_q8_metadata(table, x);
    if (reinterpret_cast<std::uintptr_t>(ids.data) % 4 ||
        reinterpret_cast<std::uintptr_t>(table.qdata) % (dense ? 4 : 2) ||
        (!dense && reinterpret_cast<std::uintptr_t>(table.scales) % 2))
        return false;
    return detail::embedding_norm_launch(ids, table, scale, weight, eps, x, out, stream);
}

namespace {

void validate_masked_embedding(const Tensor& anchors, const Tensor& lengths, Tensor valid_columns,
                               std::int32_t mask_id, Tensor& ids, Tensor& positions, Tensor& out,
                               bool full) {
    detail::validate_masked_block(anchors, lengths, valid_columns, mask_id, ids, positions);
    if (full && (overlaps(valid_columns, anchors) || overlaps(valid_columns, lengths))) {
        throw std::invalid_argument("full_masked_embedding: extent overlaps input");
    }
    const Tensor flat_ids = ids.view({ids.ne[0] * ids.ne[1]});
    require_out_shape(flat_ids, out);
    require_non_empty_tensors(flat_ids, out);
    if (out.dtype != DType::BF16 || out.ne[0] <= 0 || overlaps(out, ids) ||
        overlaps(out, positions) || overlaps(out, anchors) || overlaps(out, lengths) ||
        overlaps(out, valid_columns)) {
        throw std::invalid_argument("masked_embedding: invalid or overlapping output");
    }
}

void build_masked_embedding(const Tensor& anchors, const Tensor& lengths, Tensor valid_columns,
                            std::int32_t mask_id, const Weight& table, Tensor& ids,
                            Tensor& positions, Tensor& out, bool full, cudaStream_t stream) {
    validate_masked_embedding(anchors, lengths, valid_columns, mask_id, ids, positions, out, full);
    const Tensor flat_ids = ids.view({ids.ne[0] * ids.ne[1]});
    const auto bases =
        reinterpret_cast<std::uintptr_t>(out.data) | reinterpret_cast<std::uintptr_t>(table.qdata);
    if (table.qtype == QType::BF16 && out.ne[0] % 8 == 0 && bases % 16 == 0) {
        require_dense_metadata(table, out);
        if (!table.qdata) throw std::invalid_argument("masked_embedding: null table");
        detail::masked_embedding_dense_launch(anchors, lengths, valid_columns, mask_id, table, ids,
                                              positions, out, full, stream);
        return;
    }
    const bool q6  = table.qtype == QType::Q6_G64_FP16;
    const bool q8  = table.qtype == QType::Q8_G32_FP16;
    const bool fp8 = table.qtype == QType::FP8_E4M3FN_ROW_BF16;
    // Q6 reads a halfword of nibbles per quartet. Q8 and FP8 read full words.
    if ((q6 || q8 || fp8) && out.ne[0] >= 2048 && out.ne[0] % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(out.data) % 8 == 0 &&
        reinterpret_cast<std::uintptr_t>(table.qdata) % (q6 ? 2 : 4) == 0) {
        if (q6)
            require_q6_metadata(table, out);
        else if (q8)
            require_q8_metadata(table, out);
        else
            require_fp8_metadata(table, out);
        detail::masked_embedding_quant_launch(anchors, lengths, valid_columns, mask_id, table, ids,
                                              positions, out, full, stream);
        return;
    }
    if (full) fill_i32(valid_columns, ids.ne[0], stream);
    detail::prepare_masked_block_launch(anchors, lengths, valid_columns, mask_id, ids, positions,
                                        ids.ne[0], stream);
    embedding(flat_ids, table, out, stream);
}

} // namespace

bool try_masked_embedding_rms(const Tensor& anchors, const Tensor& lengths, Tensor& valid_columns,
                              std::int32_t mask_id, const Weight& table, Tensor& ids,
                              Tensor& positions, Tensor& out, const Tensor& gain, Tensor& normed,
                              float eps, bool full, cudaStream_t stream) {
    const int d      = out.ne[0];
    const bool dense = table.qtype == QType::BF16;
    const bool q6    = table.qtype == QType::Q6_G64_FP16;
    if (!(dense || q6 || table.qtype == QType::Q8_G32_FP16) || d < 2048 ||
        d > (dense ? 8192 : 4096) || d % 128 || ids.ne[0] < 2 || !std::isfinite(eps) || eps <= 0 ||
        !table.qdata ||
        !aligned_to(table.qdata, dense ? 8
                                 : q6  ? 2
                                       : 4))
        return false;
    validate_masked_embedding(anchors, lengths, valid_columns, mask_id, ids, positions, out, full);
    const auto plane = [&](const Tensor& x, int cols) {
        return x.data && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[0] == d &&
               x.ne[1] == cols && x.ne[2] == 1 && x.ne[3] == 1 && aligned_to(x.data, 4);
    };
    if (!plane(gain, 1) || !plane(normed, out.ne[1]) || !aligned_to(out.data, 4) ||
        overlaps(gain, normed) || overlaps(gain, out) || overlaps(gain, ids) ||
        overlaps(gain, positions) || (full && overlaps(gain, valid_columns)) ||
        overlaps(normed, out) || overlaps(normed, ids) || overlaps(normed, positions) ||
        overlaps(normed, anchors) || overlaps(normed, lengths) || overlaps(normed, valid_columns))
        return false;
    if (dense)
        require_dense_metadata(table, out);
    else if (q6)
        require_q6_metadata(table, out);
    else
        require_q8_metadata(table, out);
    const auto values = std::size_t(table.shape[0]) * d;
    const auto writes = [&](const void* ptr, std::size_t size) {
        const auto touches = [&](const Tensor& x) {
            return overlaps(ptr, size, x.data, x.bytes());
        };
        return touches(normed) || touches(out) || touches(ids) || touches(positions) ||
               (full && touches(valid_columns));
    };
    if (writes(table.qdata, dense ? 2 * values
                            : q6  ? values / 2
                                  : values) ||
        (q6 && writes(table.qhigh, values / 4)) ||
        (!dense && writes(table.scales, 2 * values / (q6 ? 64 : 32))))
        return false;
    detail::masked_rms_launch(anchors, lengths, valid_columns, mask_id, table, ids, positions, out,
                              gain, normed, eps, full, stream);
    return true;
}

void masked_embedding(const Tensor& anchors, const Tensor& lengths, const Tensor& valid_columns,
                      std::int32_t mask_id, const Weight& table, Tensor& ids, Tensor& positions,
                      Tensor& out, cudaStream_t stream) {
    build_masked_embedding(anchors, lengths, valid_columns, mask_id, table, ids, positions, out,
                           false, stream);
}

void full_masked_embedding(const Tensor& anchors, const Tensor& lengths, Tensor& valid_columns,
                           std::int32_t mask_id, const Weight& table, Tensor& ids,
                           Tensor& positions, Tensor& out, cudaStream_t stream) {
    build_masked_embedding(anchors, lengths, valid_columns, mask_id, table, ids, positions, out,
                           true, stream);
}

bool try_embedding_with_hidden(const Tensor& ids, const Weight& table, const Tensor& hidden,
                               float scale, Tensor& out, cudaStream_t stream) {
    require_ids_shape(ids);
    require_out_shape(ids, hidden);
    require_out_shape(ids, out);
    const int d = hidden.ne[0];
    if (ids.dtype != DType::I32 || hidden.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        d <= 0 || out.ne[0] != 2LL * d || !std::isfinite(scale)) {
        throw std::invalid_argument("embedding with hidden: invalid shape, type or scale");
    }
    const bool dense = table.qtype == QType::BF16;
    const bool q6    = table.qtype == QType::Q6_G64_FP16;
    const bool q8    = table.qtype == QType::Q8_G32_FP16;
    const bool fp8   = table.qtype == QType::FP8_E4M3FN_ROW_BF16;
    if (!(dense || q6 || q8 || fp8) || ids.ne[0] < 1 || ids.ne[0] > 8 || d % 4 != 0 ||
        !ids.is_contiguous() || !hidden.is_contiguous() || !out.is_contiguous() ||
        !aligned_to(hidden.data, 8) || !aligned_to(out.data, 8) ||
        !aligned_to(table.qdata, dense ? 8
                                 : q6  ? 2
                                       : 4))
        return false;
    require_non_empty_tensors(ids, hidden);
    if (overlaps(out, hidden) || overlaps(out, ids)) {
        throw std::invalid_argument("embedding with hidden: output overlaps input");
    }
    if (dense)
        require_dense_metadata(table, hidden);
    else if (q6)
        require_q6_metadata(table, hidden);
    else if (q8)
        require_q8_metadata(table, hidden);
    else
        require_fp8_metadata(table, hidden);
    detail::embed_with_hidden_launch(ids, table, hidden, scale, out, stream);
    return true;
}

namespace {
bool try_embed_join(const Tensor& ids, const Weight& table, const Tensor& wa, const Tensor& hidden,
                    const Tensor& wb, float eps, Tensor& out, bool offset, cudaStream_t stream) {
    const int d = hidden.ne[0], t = ids.ne[0];
    const bool dense = table.qtype == QType::BF16;
    const bool q6    = table.qtype == QType::Q6_G64_FP16;
    const bool width = offset ? d >= 1024 && d <= 8192 : d > 2048 && d <= 3072;
    if (!(dense || q6 || table.qtype == QType::Q8_G32_FP16) || !width || d % 128 || t < 1 ||
        t > 16 || !std::isfinite(eps) || eps <= 0 || !table.qdata ||
        !aligned_to(table.qdata, dense ? 8
                                 : q6  ? 2
                                       : 4))
        return false;
    const auto plane = [](const Tensor& x, DType type, int rows, int cols) {
        return x.dtype == type && x.ne[0] == rows && x.ne[1] == cols && x.ne[2] == 1 &&
               x.ne[3] == 1 && x.data && x.is_contiguous() && aligned_to(x.data, 4);
    };
    if (!plane(ids, DType::I32, t, 1) || !plane(hidden, DType::BF16, d, t) ||
        !plane(wa, DType::BF16, d, 1) || !plane(wb, DType::BF16, d, 1) ||
        !plane(out, DType::BF16, 2 * d, t) || overlaps(ids, out) || overlaps(hidden, out) ||
        overlaps(wa, out) || overlaps(wb, out))
        return false;
    if (dense)
        require_dense_metadata(table, hidden);
    else if (q6)
        require_q6_metadata(table, hidden);
    else
        require_q8_metadata(table, hidden);
    const auto values = std::size_t(table.shape[0]) * d;
    const auto writes = [&](const void* ptr, std::size_t bytes) {
        return overlaps(ptr, bytes, out.data, out.bytes());
    };
    if (writes(table.qdata, dense ? 2 * values
                            : q6  ? values / 2
                                  : values) ||
        (q6 && writes(table.qhigh, values / 4)) ||
        (!dense && writes(table.scales, 2 * values / (q6 ? 64 : 32))))
        return false;
    detail::embed_norm_concat_launch(ids, table, wa, hidden, wb, eps, out, offset, stream);
    return true;
}
} // namespace

bool try_embedding_norm_concat(const Tensor& ids, const Weight& table, const Tensor& wa,
                               const Tensor& hidden, const Tensor& wb, float eps, Tensor& out,
                               cudaStream_t stream) {
    return try_embed_join(ids, table, wa, hidden, wb, eps, out, false, stream);
}

bool try_embedding_mtp_pack(const Tensor& ids, const Weight& table, const Tensor& wa,
                            const Tensor& hidden, const Tensor& wb, float eps, Tensor& out,
                            cudaStream_t stream) {
    return try_embed_join(ids, table, wa, hidden, wb, eps, out, true, stream);
}

} // namespace ninferno::ops
