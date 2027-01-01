#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninferno {

// Existing dense Op ABI uses Weight axes directly; callers establish BF16/FP32 and layout.
inline Tensor as_dense(const Weight& weight) {
    const auto dtype = weight.qtype == QType::FP32 ? DType::FP32 : DType::BF16;
    auto* data       = const_cast<void*>(weight.qdata);
    switch (weight.ndim) {
    case 1:
        return Tensor(data, dtype, {weight.shape[0]});
    case 2:
        return Tensor(data, dtype, {weight.shape[0], weight.shape[1]});
    case 3:
        return Tensor(data, dtype, {weight.shape[0], weight.shape[1], weight.shape[2]});
    default:
        return Tensor(data, dtype,
                      {weight.shape[0], weight.shape[1], weight.shape[2], weight.shape[3]});
    }
}

// Geometry describes one complete encoded parent. Regions address its logical elements;
// padding and scale words do not belong to that element domain.
struct WeightGeometry {
    QType format       = QType::BF16;
    QuantLayout layout = QuantLayout::Contiguous;
    std::vector<std::uint64_t> shape;
    std::uint64_t elements            = 0;
    std::uint64_t bytes               = 0;
    std::uint64_t alignment           = 256;
    std::uint64_t padded_columns      = 0;
    std::uint64_t group_size          = 0;
    std::uint64_t code_bytes_per_row  = 0;
    std::uint64_t high_bytes_per_row  = 0;
    std::uint64_t scale_bytes_per_row = 0;
    std::uint64_t code_bytes          = 0;
    std::uint64_t high_offset         = 0;
    std::uint64_t high_bytes          = 0;
    std::uint64_t scale_offset        = 0;
    std::uint64_t scale_bytes         = 0;
    std::uint64_t divisor_offset      = 0;
    std::uint64_t divisor_count       = 1;
    std::uint64_t order_offset        = 0; // RowGroupZpOrdered: the K int32 column indices
};

// The layout the converter stores a matrix of `format` in (convert/planner.cpp): the layout an
// artifact's weight of that format has, and what a weight descriptor without bytes assumes
// (ops/generic/route_query.h).
[[nodiscard]] QuantLayout default_weight_layout(QType format) noexcept;

[[nodiscard]] WeightGeometry weight_geometry(QType format, QuantLayout layout,
                                             std::span<const std::uint64_t> shape,
                                             std::uint64_t divisors = 1);
[[nodiscard]] std::uint64_t weight_element_count(std::span<const std::uint64_t> shape);

struct WeightParent {
    WeightGeometry geometry;
    const std::byte* data      = nullptr;
    float weight_scale_divisor = 0.0F;
    // On the device: where the bound of a matrix lies that kernels sum in FP16, on the device too
    // (core/weight_peak.h). Of a BF16 matrix the largest magnitude of its values, of a row-scaled
    // FP8 one the largest sum of 128 codes. Null: not known.
    const float* peak = nullptr;
};

// Whether an upload finds WeightParent::peak of an object: a BF16 matrix, and on a build for RTX 40
// a row-scaled FP8 one (the only one whose kernels read it).
[[nodiscard]] bool weight_has_peak(const WeightGeometry& geometry) noexcept;

// A parent for a plan or a query, without bytes: addresses never read, distinct by `index`, and in
// place of NVFP4's divisor and a BF16 matrix's peak ones that say they are there.
[[nodiscard]] WeightParent described_weight_parent(WeightGeometry geometry,
                                                   std::uintptr_t index = 0);

struct WeightRegion {
    const WeightParent* parent = nullptr;
    std::uint64_t begin        = 0;
    std::uint64_t end          = 0;
};

struct WeightView {
    std::vector<std::uint64_t> shape;
    std::vector<WeightRegion> parts;
};

// Coalesce adjacent logical regions without moving their bytes. Fails for a gather or
// multiple parents; those remain explicit inputs for a consumer supporting that form.
[[nodiscard]] WeightRegion contiguous_weight_region(const WeightView& view);
[[nodiscard]] bool is_complete_weight(const WeightView& view);
[[nodiscard]] std::uint64_t weight_scale_offset(const WeightGeometry& geometry, std::uint64_t row,
                                                std::uint64_t group);

struct WeightRowPlanes {
    const std::byte* codes        = nullptr;
    const std::byte* high         = nullptr;
    const std::byte* scales       = nullptr;
    std::uint64_t row_begin       = 0;
    std::uint64_t row_count       = 0;
    std::uint64_t code_row_bytes  = 0;
    std::uint64_t high_row_bytes  = 0;
    std::uint64_t scale_row_bytes = 0;
    // NVFP4 keeps the parent scale base; use its row origin and block geometry.
    bool swizzled_scales = false;
};

[[nodiscard]] WeightRowPlanes weight_row_planes(const WeightRegion& region);
// Whether a layout's rows lie one after another in each of its planes. Row- and block-scaled FP8
// and NVFP4 parents are read whole (native_weight).
[[nodiscard]] bool weight_layout_has_rows(QuantLayout layout) noexcept;
// The geometry a parent of the leading `rows` rows alone has (a table stored in ranking order of
// which a reader takes the first rows: the proposal head under a drafter that asks fewer). None
// where the layout has no such rows or `rows` is not below the parent's.
[[nodiscard]] std::optional<WeightGeometry> weight_row_prefix(const WeightGeometry& parent,
                                                              std::uint64_t rows);
[[nodiscard]] Tensor weight_tensor(const WeightView& view,
                                   std::initializer_list<std::int32_t> internal_shape);
// Existing Weight ABI: complete quantized parents, direct regions, and RowSplit row views.
// Arbitrary FP8/NVFP4 regions use their explicit planes until a native consumer supports them.
[[nodiscard]] Weight native_weight(const WeightView& view, float input_divisor = 0.0F);

} // namespace ninferno
