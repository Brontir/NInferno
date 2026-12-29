#pragma once

#include "core/weight.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninferno::ops::detail {

// The formats the FP8 kernels read: E4M3 codes and one multiplier a row, a BF16 or an FP32 word.
constexpr bool fp8_row_scaled(QType qtype) {
    return qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::FP8_E4M3FN_ROW_F32;
}

struct Fp8WeightGeometry {
    std::uint64_t code_plane_bytes;
    std::uint64_t scale_plane_offset;
    std::uint64_t scale_plane_bytes;
    std::uint64_t required_payload_bytes;
};

Fp8WeightGeometry validate_fp8_weight(const Weight& weight, const char* operation);

} // namespace ninferno::ops::detail
