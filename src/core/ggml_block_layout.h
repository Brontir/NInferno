#pragma once

// Where each ggml_planes_v1 plane's bytes sit in a published ggml block (the converter splits a
// block so, convert/gguf_model.cpp), and the way back: a row of a stored bank (GgmlBlocks,
// GgmlPlanes or GgmlFrag) as the published blocks ggml's own decoders read (the expert offload's
// CPU experts, ops/host_moe).

#include "core/weight.h"

#include <cstdint>

namespace ninferno {

struct GgmlBlockRanges {
    std::uint32_t size;                 // the published block's bytes
    std::uint32_t code_begin, code_end; // codes: the code plane
    std::uint32_t high_begin, high_end; // the high plane (scale bytes, sign words, qh)
    std::uint32_t d_begin, d_end;       // d (and dmin; IQ4_XS: d, scales_h): the scale plane
    std::uint32_t halves_end;           // d_begin .. halves_end: binary16 words
};

// The ranges of a ggml block format (GgmlBlocks' Q4_K / Q5_K: the whole block is the code
// plane). Throws for a format that is not a ggml block format.
[[nodiscard]] GgmlBlockRanges ggml_block_ranges(QType format);

// Row `row` of a bank of `format` with K = `k` values a row, stored in `layout` (GgmlBlocks,
// GgmlPlanes or GgmlFrag) with its planes at `code`, `high` and `scale` (each row-major, their
// rows code_row / high_row / scale_row bytes), as published blocks into `out` (k / block values
// blocks). Throws for a layout or format it does not read.
void ggml_published_row(QType format, QuantLayout layout, std::uint64_t k,
                        const std::uint8_t* code, const std::uint8_t* high,
                        const std::uint8_t* scale, std::uint64_t row, std::uint8_t* out);

} // namespace ninferno
