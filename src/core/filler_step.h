#pragma once

// Where the filler of a timed row reads the timer's buffer (TuneTimer::evict and project).

#include <algorithm>
#include <cstddef>

namespace ninferno {

// A run of the buffer's bytes.
struct BufferPart {
    std::size_t at = 0, bytes = 0;
};

// What is read before launch `i` of a row, half of the buffer, so one L2 of the two it holds: the
// projection before the launch reads the first `projection` bytes, as many whole `turn`s of its
// kernel as fit in them and in the half, the eviction before that the rest. The halves take turns:
// a byte is read again only when a whole L2 of others has been read since, whatever the row
// launches between two steps.
//
// A call's time is its row's less that of a row of fillers alone. The two rows must therefore read
// the filler's bytes from the same place. Where the projection read a part of what the next step
// evicted with, the row of fillers found that part in the L2 and the call's row, whose weight had
// driven it out, did not, and the call paid for it: 54 of 166 us for a weight of 100 MB on an RTX
// 4090, 35 of 103 on an RTX 5090.
struct FillerStep {
    BufferPart evicted, projected;
};

[[nodiscard]] constexpr FillerStep filler_step(std::size_t buffer, std::size_t projection,
                                               std::size_t turn, int i) noexcept {
    constexpr std::size_t kWord = 16; // of the kernels that read it, a turn a multiple of it
    const std::size_t half      = buffer / 2 / kWord * kWord;
    const std::size_t first     = std::min(projection, half) / turn * turn;
    const std::size_t from      = static_cast<std::size_t>(i % 2) * half;
    return {.evicted = {from + first, half - first}, .projected = {from, first}};
}

} // namespace ninferno
