#pragma once

#include <cstdint>

namespace ninferno::ops {

// One hidden-state tile in either an independent continuation or an MTP round.
template <class Element>
struct SpeculativeHiddenColumns {
    const Element* hidden;
    const std::int32_t* selectors;
    const std::int32_t* destinations;
    Element* selected;
    Element* store;
    int rows;
    int cols;

    __device__ __forceinline__ void copy(int batch, int row) const {
        if (row >= rows) return;
        const int col           = selectors[batch];
        const int dest          = destinations[batch];
        const std::int64_t slot = static_cast<std::int64_t>(batch) * rows + row;
        Element value;
        if (col >= 0 && col < cols) {
            value          = hidden[(static_cast<std::int64_t>(batch) * cols + col) * rows + row];
            selected[slot] = value;
        } else {
            // Match a skipped selection followed by scatter of the old output.
            value = selected[slot];
        }
        store[static_cast<std::int64_t>(dest) * rows + row] = value;
    }
};

} // namespace ninferno::ops
