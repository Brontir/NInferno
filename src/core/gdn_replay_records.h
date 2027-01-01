#pragma once

#include "core/layout.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace ninferno {

struct GdnReplayRecordSpec {
    std::int32_t layers          = 0;
    std::int32_t record_capacity = 0;
    std::int32_t width           = 0;
    std::int32_t conv_channels   = 0;
    std::int32_t qk_heads        = 0;
    std::int32_t value_heads     = 0;
    std::int32_t key_dim         = 0;
    std::int32_t value_dim       = 0;
};

struct GdnReplayRecordLayout {
    GdnReplayRecordSpec spec;
    TensorRegion conv;
    TensorRegion key;
    TensorRegion value;
    TensorRegion gate;

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
};

[[nodiscard]] GdnReplayRecordLayout plan_gdn_replay_records(LayoutBuilder& builder,
                                                            const GdnReplayRecordSpec& spec);

struct GdnReplayRecordLayer {
    Tensor conv;  // BF16 [conv_channels, width, rows]
    Tensor key;   // BF16 [key_dim, qk_heads, width, rows]
    Tensor value; // BF16 [value_dim, value_heads, width, rows]
    Tensor gate;  // FP32 [2, value_heads, width, rows], ordered {g, beta}
};

/**
 * Bound non-owning all-layer ReplaySSM transition records.
 *
 * Layer and physical record row share the outer index `layer * record_capacity + row` in every
 * plane. The object owns no allocation and stores no active-row or valid-prefix metadata.
 */
struct GdnReplayRecords {
    Tensor conv;
    Tensor key;
    Tensor value;
    Tensor gate;
    GdnReplayRecordSpec spec;

    GdnReplayRecords() = default;
    GdnReplayRecords(DeviceSpan backing, const GdnReplayRecordLayout& layout);

    [[nodiscard]] GdnReplayRecordLayer layer(std::int32_t layer, std::int32_t rows) const;

    // The same storage laid out for `rows` rows of `width` columns, at most as many columns as all
    // its rows have: a speculative round verified at that width records, and its fold replays,
    // through this view.
    [[nodiscard]] GdnReplayRecords laid_out(std::int32_t rows, std::int32_t width) const;
};

/**
 * The accepted transitions that rounds left for the next round's call to fold (GdnOwedFolds): keys,
 * values and {g,beta} as a round records them, `width` columns for each of `record_capacity`
 * places, and a word a state slot, zero where the slot owes nothing. No convolution rows: the
 * history is committed with the round.
 */
struct GdnOwedRecordLayout {
    GdnReplayRecordSpec spec;
    TensorRegion key;
    TensorRegion value;
    TensorRegion gate;
    TensorRegion slots;
};

[[nodiscard]] GdnOwedRecordLayout plan_gdn_owed_records(LayoutBuilder& builder,
                                                        const GdnReplayRecordSpec& spec,
                                                        std::int32_t state_slots);

} // namespace ninferno
