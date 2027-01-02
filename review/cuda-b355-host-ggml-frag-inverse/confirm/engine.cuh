#include "core/ggml_frag.h"

#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#if defined(__x86_64__) || defined(_M_X64)
#    include <emmintrin.h>
#endif

namespace ninferno {
namespace {

// Chunk q of a 64-byte span at `base` takes word q of each of the span's four 16-byte rows.
template <std::size_t N>
constexpr void transpose64(std::array<std::uint8_t, N>& m, std::uint32_t base) {
    for (std::uint32_t q = 0; q < 4; ++q)
        for (std::uint32_t i = 0; i < 4; ++i)
            for (std::uint32_t t = 0; t < 4; ++t)
                m[base + 16 * q + 4 * i + t] = static_cast<std::uint8_t>(base + 16 * i + 4 * q + t);
}

constexpr std::array<std::uint8_t, 64> q40_map() {
    std::array<std::uint8_t, 64> m{};
    transpose64(m, 0);
    return m;
}

constexpr std::array<std::uint8_t, 144> q4k_map() {
    std::array<std::uint8_t, 144> m{};
    for (std::uint32_t i = 0; i < 16; ++i) m[i] = static_cast<std::uint8_t>(i);
    transpose64(m, 16);
    transpose64(m, 80);
    return m;
}

constexpr std::array<std::uint8_t, 64> iq3xxs_map() {
    std::array<std::uint8_t, 64> m{};
    for (std::uint32_t h = 0; h < 2; ++h)
        for (std::uint32_t q = 0; q < 4; ++q)
            for (std::uint32_t j = 0; j < 8; ++j)
                m[32 * h + 8 * q + j] = static_cast<std::uint8_t>(32 * h + 4 * j + q);
    return m;
}

constexpr std::array<std::uint8_t, 72> iq2s_map() {
    std::array<std::uint8_t, 72> m{};
    for (std::uint32_t h = 0; h < 2; ++h)
        for (std::uint32_t b = 0; b < 2; ++b)
            for (std::uint32_t j = 0; j < 8; ++j) {
                m[32 * h + 16 * b + j]     = static_cast<std::uint8_t>(16 * h + b + 2 * j);
                m[32 * h + 16 * b + 8 + j] = static_cast<std::uint8_t>(32 + 16 * h + b + 2 * j);
            }
    for (std::uint32_t i = 64; i < 72; ++i) m[i] = static_cast<std::uint8_t>(i);
    return m;
}

constexpr auto kQ40    = q40_map();
constexpr auto kQ4K    = q4k_map();
constexpr auto kIq3Xxs = iq3xxs_map();
constexpr auto kIq2S   = iq2s_map();

const std::uint8_t* map_of(QType format) noexcept {
    switch (format) {
    case QType::GGML_Q4_0: return kQ40.data();
    case QType::GGML_Q4_K: return kQ4K.data();
    case QType::GGML_IQ3_XXS: return kIq3Xxs.data();
    case QType::GGML_IQ2_S: return kIq2S.data();
    default: return nullptr;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
// Inverse maps only. Q4 uses a 4 by 4 transpose of words.
// IQ3_XXS interleaves four octets, IQ2_S two pairs of octets.
void restore_fragment(QType format, const std::uint8_t* in, std::uint8_t* out) {
    auto load = [](const std::uint8_t* x) {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
    };
    auto store = [](std::uint8_t* x, __m128i v) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x), v);
    };
    if (format == QType::GGML_IQ2_S || format == QType::GGML_IQ3_XXS) {
        for (int i = 0; i < 2; ++i) {
            auto a = load(in + 32 * i), b = load(in + 32 * i + 16);
            if (format == QType::GGML_IQ2_S) {
                store(out + 16 * i, _mm_unpacklo_epi8(a, b));
                store(out + 16 * i + 32, _mm_unpackhi_epi8(a, b));
            } else {
                auto p = _mm_unpacklo_epi8(a, _mm_srli_si128(a, 8));
                auto q = _mm_unpacklo_epi8(b, _mm_srli_si128(b, 8));
                store(out + 32 * i, _mm_unpacklo_epi16(p, q));
                store(out + 32 * i + 16, _mm_unpackhi_epi16(p, q));
            }
        }
        if (format == QType::GGML_IQ2_S) std::memcpy(out + 64, in + 64, 8);
        return;
    }
    const bool whole = format == QType::GGML_Q4_K;
    if (whole) store(out, load(in));
    for (int i = whole ? 16 : 0; i < (whole ? 144 : 64); i += 64) {
        auto a = load(in + i), b = load(in + i + 16), c = load(in + i + 32), d = load(in + i + 48);
        auto u = _mm_unpacklo_epi32(a, b), v = _mm_unpackhi_epi32(a, b);
        auto w = _mm_unpacklo_epi32(c, d), x = _mm_unpackhi_epi32(c, d);
        store(out + i, _mm_unpacklo_epi64(u, w));
        store(out + i + 16, _mm_unpackhi_epi64(u, w));
        store(out + i + 32, _mm_unpacklo_epi64(v, x));
        store(out + i + 48, _mm_unpackhi_epi64(v, x));
    }
}
#endif
} // namespace

bool ggml_frag_format(QType format) noexcept { return map_of(format) != nullptr; }

bool ggml_frag_w4a8(QType format) noexcept {
    return format == QType::GGML_Q4_0 || format == QType::GGML_Q4_K;
}

QuantLayout ggml_published_layout(QType format) noexcept {
    return format == QType::GGML_Q4_K || format == QType::GGML_Q5_K ? QuantLayout::GgmlBlocks
                                                                     : QuantLayout::GgmlPlanes;
}

std::uint32_t ggml_frag_unit_bytes(QType format) noexcept {
    switch (format) {
    case QType::GGML_Q4_0: return 64;
    case QType::GGML_Q4_K: return 144;
    case QType::GGML_IQ3_XXS: return 64;
    case QType::GGML_IQ2_S: return 72;
    default: return 0;
    }
}

std::uint32_t ggml_frag_source(QType format, std::uint32_t i) noexcept {
    const auto* map = map_of(format);
    return map != nullptr && i < ggml_frag_unit_bytes(format) ? map[i] : 0;
}

void ggml_frag_row(QType format, std::uint64_t k, const std::uint8_t* in, std::uint8_t* out,
                   bool to_frag) {
    const auto* map   = map_of(format);
    const auto values = ggml_block_values(format);
    if (map == nullptr || values == 0 || k == 0 || k % values != 0) {
        throw std::invalid_argument("ggml_frag_v1: no map for format " +
                                    std::to_string(static_cast<int>(format)) + " at K " +
                                    std::to_string(k));
    }
    const std::uint64_t unit   = ggml_frag_unit_bytes(format);
    const std::uint64_t blocks = k / values;
    // Q4_0 maps whole four-block spans; the row's other formats map every superblock.
    const std::uint64_t units     = format == QType::GGML_Q4_0 ? blocks / 4 : blocks;
    const std::uint64_t row_bytes =
        format == QType::GGML_Q4_K ? blocks * 144 : blocks * ggml_plane_bytes(format).code;
    for (std::uint64_t u = 0; u < units; ++u) {
        const std::uint8_t* src = in + u * unit;
        std::uint8_t* dst       = out + u * unit;
#if defined(__x86_64__) || defined(_M_X64)
        if (!to_frag && (format == QType::GGML_Q4_K || format == QType::GGML_Q4_0 ||
                         format == QType::GGML_IQ2_S || format == QType::GGML_IQ3_XXS)) {
            restore_fragment(format, src, dst);
            continue;
        }
#endif
        for (std::uint64_t i = 0; i < unit; ++i) {
            if (to_frag) {
                dst[i] = src[map[i]];
            } else {
                dst[map[i]] = src[i];
            }
        }
    }
    const std::uint64_t mapped = units * unit;
    if (mapped < row_bytes) { std::memcpy(out + mapped, in + mapped, row_bytes - mapped); }
}

} // namespace ninferno

namespace ninferno {
void old_row(QType format, std::uint64_t k, const std::uint8_t* in, std::uint8_t* out,
                   bool to_frag) {
    const auto* map   = map_of(format);
    const auto values = ggml_block_values(format);
    if (map == nullptr || values == 0 || k == 0 || k % values != 0) {
        throw std::invalid_argument("ggml_frag_v1: no map for format " +
                                    std::to_string(static_cast<int>(format)) + " at K " +
                                    std::to_string(k));
    }
    const std::uint64_t unit   = ggml_frag_unit_bytes(format);
    const std::uint64_t blocks = k / values;
    // Q4_0 maps whole four-block spans; the row's other formats map every superblock.
    const std::uint64_t units     = format == QType::GGML_Q4_0 ? blocks / 4 : blocks;
    const std::uint64_t row_bytes =
        format == QType::GGML_Q4_K ? blocks * 144 : blocks * ggml_plane_bytes(format).code;
    for (std::uint64_t u = 0; u < units; ++u) {
        const std::uint8_t* src = in + u * unit;
        std::uint8_t* dst       = out + u * unit;
        for (std::uint64_t i = 0; i < unit; ++i) {
            if (to_frag) {
                dst[i] = src[map[i]];
            } else {
                dst[map[i]] = src[i];
            }
        }
    }
    const std::uint64_t mapped = units * unit;
    if (mapped < row_bytes) { std::memcpy(out + mapped, in + mapped, row_bytes - mapped); }
}

} // namespace ninferno

#include "core/ggml_block_layout.h"

#include "core/format_facts.h"
#include "core/ggml_frag.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace ninferno {

GgmlBlockRanges old_ranges(QType format) {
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
    throw std::invalid_argument("old_ranges: not a ggml block format");
}

void old_publish(QType format, QuantLayout layout, std::uint64_t k, const std::uint8_t* code,
                        const std::uint8_t* high, const std::uint8_t* scale, std::uint64_t row,
                        std::uint8_t* out) {
    // The engine's MXFP4 (core/weight.h BlockScaleK32E8M0: codes with element 2i in byte i's low
    // nibble, then the E8M0 exponents) as ggml's block_mxfp4: the exponent, then 16 bytes whose
    // byte j holds element j (low nibble) and element j + 16 (high nibble).
    if (format == QType::MXFP4) {
        if (layout != QuantLayout::BlockScaleK32E8M0 || k % 32 != 0) {
            throw std::invalid_argument(
                "old_publish: MXFP4 needs its own block-scale layout");
        }
        const std::uint64_t blocks = k / 32;
        const std::uint8_t* c      = code + row * (k / 2);
        const std::uint8_t* e      = scale + row * blocks;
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
        return;
    }
    const GgmlBlockRanges r    = old_ranges(format);
    const std::uint64_t blocks = k / ggml_block_values(format);
    const std::uint64_t cb = r.code_end - r.code_begin, hb = r.high_end - r.high_begin,
                        db = r.d_end - r.d_begin;
    const std::uint8_t* c  = code + row * blocks * cb;
    // Fragment order back to the published code bytes, a row at a time.
    std::uint8_t unfrag[4096];
    if (layout == QuantLayout::GgmlFrag) {
        if (blocks * cb > sizeof(unfrag)) {
            throw std::invalid_argument("old_publish: a row longer than 4 KiB of codes");
        }
        old_row(format, k, c, unfrag, false);
        c = unfrag;
    } else if (layout != QuantLayout::GgmlPlanes && layout != QuantLayout::GgmlBlocks) {
        throw std::invalid_argument("old_publish: not a ggml block layout");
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

#include "core/ggml_block_layout.h"

#include "core/format_facts.h"
#include "core/ggml_frag.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace ninferno {

GgmlBlockRanges ggml_block_ranges(QType format) {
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
        return;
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
