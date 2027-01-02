#include "core/ggml_block_layout.h"

#include "core/format_facts.h"
#include "core/ggml_frag.h"

#include <cstring>
#include <stdexcept>
#if defined(__x86_64__) || defined(_M_X64)
#    include <emmintrin.h>
#endif
#include <string>

namespace ninferno {

namespace {
constexpr GgmlBlockRanges ranges_for(QType format) {
    switch (format) {
    case QType::GGML_Q4_K:
        return {144, 0, 144, 0, 0, 0, 4, 4};
    case QType::GGML_Q5_K:
        return {176, 0, 176, 0, 0, 0, 4, 4};
    case QType::GGML_Q6_K:
        return {210, 0, 192, 192, 208, 208, 210, 210}; // ql qh scales d
    case QType::GGML_Q3_K:
        return {110, 0, 96, 96, 108, 108, 110, 110}; // hmask qs scales d
    case QType::GGML_IQ4_XS:
        return {136, 8, 136, 4, 8, 0, 4, 2}; // d scales_h scales_l qs
    case QType::GGML_IQ3_XXS:
        return {98, 2, 66, 66, 98, 0, 2, 2}; // d qs scales_and_signs
    case QType::GGML_IQ3_S:
        return {110, 2, 106, 106, 110, 0, 2, 2}; // d qs qh signs scales
    case QType::GGML_Q4_0:                       // d qs
    case QType::GGML_IQ4_NL:
        return {18, 2, 18, 0, 0, 0, 2, 2};
    case QType::GGML_Q4_1:
        return {20, 4, 20, 0, 0, 0, 4, 4}; // d m qs
    case QType::GGML_Q5_0:
        return {22, 6, 22, 2, 6, 0, 2, 2}; // d qh qs
    case QType::GGML_Q5_1:
        return {24, 8, 24, 4, 8, 0, 4, 4}; // d m qh qs
    case QType::GGML_IQ2_XXS:
        return {66, 2, 66, 0, 0, 0, 2, 2}; // d qs
    case QType::GGML_IQ2_XS:
        return {74, 2, 66, 66, 74, 0, 2, 2}; // d qs scales
    case QType::GGML_IQ2_S:
        return {82, 2, 74, 74, 82, 0, 2, 2}; // d qs signs qh scales
    case QType::GGML_IQ1_S:
        return {50, 2, 34, 34, 50, 0, 2, 2}; // d qs qh
    case QType::GGML_IQ1_M:
        return {56, 0, 32, 32, 48, 48, 56, 48}; // qs qh scales
    case QType::GGML_TQ1_0:
        return {54, 0, 52, 0, 0, 52, 54, 54}; // qs qh d
    case QType::GGML_TQ2_0:
        return {66, 0, 64, 0, 0, 64, 66, 66}; // qs d
    case QType::GGML_Q1_0:                    // d qs
    case QType::GGML_Q2_0:
        return {18, 2, 18, 0, 0, 0, 2, 2};
    case QType::GGML_Q2_K:
        return {84, 16, 80, 0, 16, 80, 84, 84}; // scales qs d dmin
    default:
        break;
    }
    throw std::invalid_argument("ggml_block_ranges: not a ggml block format");
}

// The fixed widths and offsets let the compiler lower each
// field to scalar or vector moves, even on unaligned rows.
template <QType F>
void restore_planes(std::uint64_t k, const std::uint8_t* code, const std::uint8_t* high,
                    const std::uint8_t* scale, std::uint64_t row, std::uint8_t* out) {
    constexpr auto r  = ranges_for(F);
    constexpr auto cb = r.code_end - r.code_begin, hb = r.high_end - r.high_begin,
                   db          = r.d_end - r.d_begin;
    const std::uint64_t blocks = k / ggml_block_values(F);
    for (std::uint64_t b = 0; b < blocks; b++) {
        const auto at = row * blocks + b;
        auto* dst     = out + b * r.size;
        std::memcpy(dst + r.code_begin, code + at * cb, cb);
        if constexpr (hb) std::memcpy(dst + r.high_begin, high + at * hb, hb);
        if constexpr (db) std::memcpy(dst + r.d_begin, scale + at * db, db);
    }
}
} // namespace

GgmlBlockRanges ggml_block_ranges(QType format) { return ranges_for(format); }

void ggml_published_row(QType format, QuantLayout layout, std::uint64_t k, const std::uint8_t* code,
                        const std::uint8_t* high, const std::uint8_t* scale, std::uint64_t row,
                        std::uint8_t* out) {
    // The engine's MXFP4 (core/weight.h BlockScaleK32E8M0: codes with element 2i in byte i's low
    // nibble, then the E8M0 exponents) as ggml's block_mxfp4: the exponent, then 16 bytes whose
    // byte j holds element j (low nibble) and element j + 16 (high nibble).
    if (format == QType::MXFP4) {
        if (layout != QuantLayout::BlockScaleK32E8M0 || k % 32 != 0) {
            throw std::invalid_argument(
                "ggml_published_row: MXFP4 needs its own block-scale layout");
        }
        const std::uint64_t blocks = k / 32;
        const std::uint8_t* c      = code + row * (k / 2);
        const std::uint8_t* e      = scale + row * blocks;
#if defined(__x86_64__) || defined(_M_X64)
        const __m128i mask = _mm_set1_epi8(15);
        for (std::uint64_t b = 0; b < blocks; ++b) {
            const auto v      = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + b * 16));
            const auto lo     = _mm_and_si128(v, mask);
            const auto hi     = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
            const auto first  = _mm_unpacklo_epi8(lo, hi);
            const auto second = _mm_unpackhi_epi8(lo, hi);
            auto* dst         = out + b * 17;
            dst[0]            = e[b];
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 1),
                             _mm_or_si128(first, _mm_slli_epi16(second, 4)));
        }
#else
        const auto nibble          = [](const std::uint8_t* b, unsigned m) {
            return static_cast<std::uint8_t>((b[m >> 1] >> ((m & 1U) * 4U)) & 15U);
        };
        for (std::uint64_t b = 0; b < blocks; ++b) {
            std::uint8_t* o        = out + b * 17;
            const std::uint8_t* in = c + b * 16;
            o[0]                   = e[b];
            for (unsigned j = 0; j < 16; ++j) {
                o[1 + j] = static_cast<std::uint8_t>(nibble(in, j) | (nibble(in, j + 16) << 4));
            }
        }
#endif
        return;
    }
    if (layout == QuantLayout::GgmlPlanes) {
        switch (format) {
        case QType::GGML_Q6_K:
            return restore_planes<QType::GGML_Q6_K>(k, code, high, scale, row, out);
        case QType::GGML_Q3_K:
            return restore_planes<QType::GGML_Q3_K>(k, code, high, scale, row, out);
        case QType::GGML_IQ4_XS:
            return restore_planes<QType::GGML_IQ4_XS>(k, code, high, scale, row, out);
        case QType::GGML_IQ3_XXS:
            return restore_planes<QType::GGML_IQ3_XXS>(k, code, high, scale, row, out);
        case QType::GGML_IQ3_S:
            return restore_planes<QType::GGML_IQ3_S>(k, code, high, scale, row, out);
        case QType::GGML_Q4_0:
            return restore_planes<QType::GGML_Q4_0>(k, code, high, scale, row, out);
        case QType::GGML_IQ4_NL:
            return restore_planes<QType::GGML_IQ4_NL>(k, code, high, scale, row, out);
        case QType::GGML_Q4_1:
            return restore_planes<QType::GGML_Q4_1>(k, code, high, scale, row, out);
        case QType::GGML_Q5_0:
            return restore_planes<QType::GGML_Q5_0>(k, code, high, scale, row, out);
        case QType::GGML_Q5_1:
            return restore_planes<QType::GGML_Q5_1>(k, code, high, scale, row, out);
        case QType::GGML_IQ2_XXS:
            return restore_planes<QType::GGML_IQ2_XXS>(k, code, high, scale, row, out);
        case QType::GGML_IQ2_XS:
            return restore_planes<QType::GGML_IQ2_XS>(k, code, high, scale, row, out);
        case QType::GGML_IQ2_S:
            return restore_planes<QType::GGML_IQ2_S>(k, code, high, scale, row, out);
        case QType::GGML_IQ1_S:
            return restore_planes<QType::GGML_IQ1_S>(k, code, high, scale, row, out);
        case QType::GGML_IQ1_M:
            return restore_planes<QType::GGML_IQ1_M>(k, code, high, scale, row, out);
        case QType::GGML_TQ1_0:
            return restore_planes<QType::GGML_TQ1_0>(k, code, high, scale, row, out);
        case QType::GGML_TQ2_0:
            return restore_planes<QType::GGML_TQ2_0>(k, code, high, scale, row, out);
        case QType::GGML_Q1_0:
            return restore_planes<QType::GGML_Q1_0>(k, code, high, scale, row, out);
        case QType::GGML_Q2_0:
            return restore_planes<QType::GGML_Q2_0>(k, code, high, scale, row, out);
        case QType::GGML_Q2_K:
            return restore_planes<QType::GGML_Q2_K>(k, code, high, scale, row, out);
        default:
            break;
        }
    }
    const GgmlBlockRanges r    = ggml_block_ranges(format);
    const std::uint64_t blocks = k / ggml_block_values(format);
    const std::uint64_t cb = r.code_end - r.code_begin, hb = r.high_end - r.high_begin,
                        db = r.d_end - r.d_begin;
    const std::uint8_t* c  = code + row * blocks * cb;
    // Fragment order back to the published code bytes, a row at a time.
    std::uint8_t unfrag[4096];
    if (layout == QuantLayout::GgmlFrag) {
        if (blocks * cb > sizeof(unfrag)) {
            throw std::invalid_argument("ggml_published_row: a row longer than 4 KiB of codes");
        }
        ggml_frag_row(format, k, c, unfrag, false);
        c = unfrag;
    } else if (layout != QuantLayout::GgmlPlanes && layout != QuantLayout::GgmlBlocks) {
        throw std::invalid_argument("ggml_published_row: not a ggml block layout");
    }
    if (cb == r.size) { // whole blocks (Q4_K, Q5_K)
        std::memcpy(out, c, blocks * cb);
        return;
    }
    const std::uint8_t* h = high + row * blocks * hb;
    const std::uint8_t* d = scale + row * blocks * db;
    for (std::uint64_t b = 0; b < blocks; ++b) {
        std::uint8_t* o = out + b * r.size;
        std::memcpy(o + r.code_begin, c + b * cb, cb);
        if (hb) std::memcpy(o + r.high_begin, h + b * hb, hb);
        if (db) std::memcpy(o + r.d_begin, d + b * db, db);
    }
    // IQ1_M keeps d in the top nibbles of its scale words (the high plane): nothing apart.
}

} // namespace ninferno
