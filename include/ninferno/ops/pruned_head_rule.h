#pragma once

// Which calls of an output head leave out the rows that cannot win (ops/pruned_head.h). The
// engine's verify and the price of a round ask the same rule (spec/round_cost.h). No device, no Op.

#include "core/format_facts.h"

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

// Who multiplies hidden states by a model's output head: the step that verifies nothing, a round's
// verify, or a drafter that scores its drafts with the target's head.
enum class HeadPhase { PlainStep, Verify, Drafter };

// The phases whose calls read a bound in an engine family (spec::EngineSupport::prunes).
struct HeadPhases {
    bool plain_step = false;
    bool verify     = false;
    bool drafter    = false;

    [[nodiscard]] constexpr bool has(HeadPhase phase) const noexcept {
        return phase == HeadPhase::PlainStep ? plain_step
               : phase == HeadPhase::Verify  ? verify
                                             : drafter;
    }

    friend bool operator==(const HeadPhases&, const HeadPhases&) = default;
};

// What a call reads whole of a head. The rows it computes from the head behind a bound are its
// own affair: they depend on the text.
struct HeadRead {
    bool bound          = false; // the copy and its rows' errors (HeadBound), not the head
    std::uint64_t bytes = 0;     // of a BF16 head; 0 for a head of another format
};

// A call of `columns` columns in `phase` of a family that prunes in `family`, where the engine has
// given the bound its memory. The one rule for the engine and for the price of its steps.
[[nodiscard]] constexpr HeadRead head_read(const HeadPhases& family, HeadPhase phase, QType format,
                                           std::int64_t rows, std::int64_t k, std::int64_t columns,
                                           bool mma_bf16_native) noexcept {
    if (format != QType::BF16 || rows <= 0 || k <= 0) { return {}; }
    const auto values = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(k);
    if (family.has(phase) && columns > 0 && columns <= kPrunedHeadColumns &&
        head_bound_pays(format, rows, k, mma_bf16_native)) {
        // kHeadCopyFormat: 64 codes of six bits and a binary16 scale; an FP32 error a row.
        return {.bound = true, .bytes = values / 64 * 50 + static_cast<std::uint64_t>(rows) * 4};
    }
    return {.bytes = 2 * values};
}

} // namespace ninferno::ops
