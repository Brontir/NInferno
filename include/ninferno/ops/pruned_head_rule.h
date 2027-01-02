#pragma once

// Which calls of an output head leave out the rows that cannot win (ops/pruned_head.h). The
// engine's verify and the price of a round ask the same rule (spec/round_cost.h). No device, no Op.

#include "ninferno/types.h"

#include <cstdint>

namespace ninferno::ops {

// The widest call, in columns: as far as it was timed.
inline constexpr std::int32_t kPrunedHeadColumns = 32;
// The format of the copy that such a call reads whole in the head's place, two fifths of its bytes.
inline constexpr QType kHeadCopyFormat = QType::Q6_G64_FP16;

// Whether a head can have a bound: BF16, whole groups along K, whole vectors along the rows, on a
// device whose tensor cores take BF16 (`mma_bf16_native`, core/device_class.h).
[[nodiscard]] constexpr bool head_bound_supports(QType format, std::int64_t rows, std::int64_t k,
                                                 bool mma_bf16_native) noexcept {
    return format == QType::BF16 && rows > 0 && rows % 8 == 0 && k > 0 && k % 128 == 0 &&
           mma_bf16_native;
}

// Whether an engine keeps one: not for a head so small that its kernels cost what it saves in
// reading. Three fifths of the head's bytes less are read, for four kernels more: 15 to 20 us on an
// RTX 5090, in which it reads 55 MB of a head.
[[nodiscard]] constexpr bool head_bound_pays(QType format, std::int64_t rows, std::int64_t k,
                                             bool mma_bf16_native) noexcept {
    constexpr std::int64_t kSmallestHead = std::int64_t{64} << 20;
    return head_bound_supports(format, rows, k, mma_bf16_native) && 2 * rows * k >= kSmallestHead;
}

// Whether a verify over `columns` columns leaves rows of the head out, where the engine has given
// its bound the memory.
[[nodiscard]] constexpr bool head_prunes(QType format, std::int64_t rows, std::int64_t k,
                                         std::int64_t columns, bool mma_bf16_native) noexcept {
    return columns > 0 && columns <= kPrunedHeadColumns &&
           head_bound_pays(format, rows, k, mma_bf16_native);
}

} // namespace ninferno::ops
