#pragma once

// The arithmetic of the 16-bit ring schedule (generic_ring.cuh, kRingExact) on the host, in the
// same FP32 and int32 operations: the bytes a call has to give, whatever its width, its cut over
// CTAs and its board. For token t and weight row r, with W = d * scale * code - dmin * min:
//
//   s      m / 32639 of each superblock, m the largest |x| of its 256 values
//   unit   2^(ilogb(the token's largest s) + 15)
//   q      the low 16 bits of fma(x, 32639 / m, 1.5 x 2^23), 256 h + l with h and l of int8
//   H, L   a superblock's sums of scale * code * h and of scale * code * l, int32
//   MH, ML its sums of min * h and of min * l
//   c      fma(d, fma(H, 256, L), -dmin * fma(MH, 256, ML)); where a block has a d of its own,
//          fma(d_b, 256 h_b + l_b, c) from block to block, h_b and l_b the block's sums
//   u, v   c * s / unit rounded to an integer, and what that leaves in units of 2^-22, both summed
//          over the superblocks in int32
//   value  fma(v, 2^-22, u) * unit
//
// No order of additions is in it: the sums are of integers.

#include "ops/quantized_weight.h"

#include "core/format_facts.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninferno::test::ring_exact {

namespace qw = quantized_weight;

inline constexpr int kStage   = 256;
inline constexpr float kRound = 12582912.0F; // 1.5 x 2^23

// A superblock of a weight row: a scale and a min for each 16 values, d of each block of 32 (of the
// superblock, but for a format whose blocks have their own: `block_d`, and the scales are ones).
struct Superblock {
    std::array<std::int8_t, kStage> codes{};
    std::array<int, 16> scales{};
    std::array<int, 16> mins{};
    std::array<float, 8> d{};
    float dmin   = 0.0F;
    bool block_d = false;
};

// The integers of a superblock. Its codes come from the fixture's logical weight, which every
// projection test trusts, over the unit its heads give.
inline Superblock superblock(const qw::PackedWeight& w, std::int32_t row, std::int32_t s) {
    const QType q           = w.weight.qtype;
    const std::size_t at    = static_cast<std::size_t>(row) * (w.weight.k / kStage) + s;
    const std::uint8_t* raw = w.payload.data();
    const auto half         = [&](std::size_t offset) {
        return qw::detail::f16_to_f32(qw::detail::load_u16_le(w.payload, offset));
    };
    const std::uint8_t* high   = raw + w.high_plane_offset;
    const std::size_t scale_at = w.scale_plane_offset;
    Superblock b;
    // One scale or min for both halves of a block.
    const auto both = [](std::array<int, 16>& of, int block, int v) {
        of[2 * block] = of[2 * block + 1] = v;
    };
    switch (q) {
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K: {
        const std::size_t head = at * (q == QType::GGML_Q5_K ? 176 : 144);
        const std::uint8_t* v  = raw + head + 4;
        b.d.fill(half(head));
        b.dmin = half(head + 2);
        for (int j = 0; j < 4; ++j) {
            both(b.scales, j, v[j] & 63);
            both(b.scales, 4 + j, (v[8 + j] & 15) | ((v[j] >> 6) << 4));
            both(b.mins, j, v[4 + j] & 63);
            both(b.mins, 4 + j, (v[8 + j] >> 4) | ((v[4 + j] >> 6) << 4));
        }
        break;
    }
    case QType::GGML_Q6_K:
        b.d.fill(half(scale_at + at * 2));
        for (int g = 0; g < 16; ++g) b.scales[g] = static_cast<std::int8_t>(high[at * 16 + g]);
        break;
    case QType::GGML_Q3_K:
        b.d.fill(half(scale_at + at * 2));
        for (int g = 0; g < 16; ++g) {
            const std::uint8_t* v = high + at * 12;
            b.scales[g]           = (((v[g % 8] >> (4 * (g / 8))) & 15) |
                           (((v[8 + g % 4] >> (2 * (g / 4))) & 3) << 4)) -
                          32;
        }
        break;
    case QType::GGML_Q2_K:
        b.d.fill(half(scale_at + at * 4));
        b.dmin = half(scale_at + at * 4 + 2);
        for (int g = 0; g < 16; ++g) {
            b.scales[g] = high[at * 16 + g] & 15;
            b.mins[g]   = high[at * 16 + g] >> 4;
        }
        break;
    case QType::GGML_IQ4_XS:
        b.d.fill(half(scale_at + at * 4));
        for (int j = 0; j < 8; ++j) {
            const int top = qw::detail::load_u16_le(w.payload, scale_at + at * 4 + 2);
            both(b.scales, j,
                 (((high[at * 4 + j / 2] >> (4 * (j % 2))) & 15) | (((top >> (2 * j)) & 3) << 4)) -
                     32);
        }
        break;
    case QType::GGML_IQ3_XXS: // d (ls + 1/2) / 2
        b.d.fill(0.25F * half(scale_at + at * 2));
        for (int j = 0; j < 8; ++j) both(b.scales, j, 2 * (high[at * 32 + 4 * j + 3] >> 4) + 1);
        break;
    case QType::GGML_IQ3_S:
        b.d.fill(half(scale_at + at * 2));
        for (int j = 0; j < 8; ++j) {
            both(b.scales, j, 2 * ((high[at * 4 + j / 2] >> (4 * (j % 2))) & 15) + 1);
        }
        break;
    case QType::GGML_IQ2_XXS: // d (ls + 1/2) / 4, ls above a block's signs
        b.d.fill(0.125F * half(scale_at + at * 2));
        for (int j = 0; j < 8; ++j) both(b.scales, j, 2 * (raw[at * 64 + 8 * j + 7] >> 4) + 1);
        break;
    case QType::GGML_IQ2_XS:
    case QType::GGML_IQ2_S:
        b.d.fill(0.125F * half(scale_at + at * 2));
        for (int g = 0; g < 16; ++g) {
            b.scales[g] = 2 * ((high[at * 8 + g / 2] >> (4 * (g % 2))) & 15) + 1;
        }
        break;
    case QType::GGML_IQ1_S: // d (2 ls + 1) (grid +- 1/8): the codes are 8 grid +- 1
        b.d.fill(0.125F * half(scale_at + at * 2));
        for (int j = 0; j < 8; ++j)
            both(b.scales, j, 2 * ((high[at * 16 + 2 * j + 1] >> 4) & 7) + 1);
        break;
    case QType::GGML_IQ1_M: { // d a nibble a word, over four scales of three bits
        int words[4], bits = 0;
        for (int i = 0; i < 4; ++i) {
            words[i] = qw::detail::load_u16_le(w.payload, scale_at + at * 8 + 2 * i);
            bits |= (words[i] >> 12) << (4 * i);
        }
        b.d.fill(0.125F * qw::detail::f16_to_f32(static_cast<std::uint16_t>(bits)));
        for (int g = 0; g < 16; ++g) b.scales[g] = 2 * ((words[g / 4] >> (3 * (g % 4))) & 7) + 1;
        break;
    }
    case QType::Q8_G32_FP16:
    case QType::GGML_IQ4_NL:
    case QType::GGML_Q4_0: // the codes 16 (q - 8), of a sixteenth of d
        b.block_d = true;
        b.scales.fill(1);
        for (int j = 0; j < 8; ++j) {
            b.d[j] = (q == QType::GGML_Q4_0 ? 0.0625F : 1.0F) * half(scale_at + (at * 8 + j) * 2);
        }
        break;
    default:
        throw std::invalid_argument("exact ring reference: a format without a ring codec");
    }
    for (int i = 0; i < kStage; ++i) {
        if (q == QType::Q8_G32_FP16) {
            b.codes[i] = static_cast<std::int8_t>(raw[at * kStage + i]);
            continue;
        }
        const double unit  = static_cast<double>(b.d[i / 32]) * b.scales[i / 16];
        const double value = qw::logical_weight_fp64(w, row, s * kStage + i) +
                             static_cast<double>(b.dmin) * b.mins[i / 16];
        b.codes[i] = static_cast<std::int8_t>(unit == 0.0 ? 0L : std::lrint(value / unit));
    }
    return b;
}

// The activation [tokens, K] in codes, a scale a superblock (a NaN where it is not finite) and a
// unit a token.
struct Activation {
    std::int32_t k = 0, tokens = 0;
    std::vector<std::int16_t> high, low;
    std::vector<float> scales, units;
};

inline Activation quantize(const std::vector<std::uint16_t>& x, std::int32_t k,
                           std::int32_t tokens) {
    using qw::detail::bits_float;
    using qw::detail::float_bits;
    const std::size_t stages = static_cast<std::size_t>(k) / kStage;
    Activation a{.k = k, .tokens = tokens};
    a.high.resize(x.size());
    a.low.resize(x.size());
    a.scales.resize(static_cast<std::size_t>(tokens) * stages);
    a.units.resize(static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) {
        float largest = 0.0F;
        bool finite   = true;
        for (std::size_t s = 0; s < stages; ++s) {
            const std::size_t from = (static_cast<std::size_t>(t) * stages + s) * kStage;
            std::uint32_t m        = 0;
            for (int i = 0; i < kStage; ++i) {
                m = std::max(m, static_cast<std::uint32_t>(x[from + i] & 0x7fffU) << 16);
            }
            const bool ends     = m < 0x7f800000U;
            const bool zeros    = !ends || m < 0x08800000U; // 2^-110
            const float inverse = zeros ? 0.0F : 32639.0F / bits_float(m);
            const float scale   = zeros ? 0.0F : bits_float(m) / 32639.0F;
            for (int i = 0; i < kStage; ++i) {
                const float v         = qw::detail::bf16_to_f32(x[from + i]);
                const std::uint32_t q = float_bits(std::fma(v, inverse, kRound));
                a.low[from + i]       = static_cast<std::int8_t>(q & 255U);
                a.high[from + i]      = static_cast<std::int8_t>(((q + 128U) >> 8) & 255U);
            }
            a.scales[static_cast<std::size_t>(t) * stages + s] =
                ends ? scale : std::numeric_limits<float>::quiet_NaN();
            largest = std::max(largest, scale);
            finite  = finite && ends;
        }
        const int e = largest > 0.0F ? std::min(std::ilogb(largest) + 15, 126) : 0;
        a.units[t]  = finite ? std::ldexp(1.0F, e) : std::numeric_limits<float>::quiet_NaN();
    }
    return a;
}

// The values [tokens, rows] before the epilogue. `most`, where given, takes the largest sums of
// magnitudes met: of u, and of v.
inline std::vector<float> values(const qw::PackedWeight& w, const Activation& x,
                                 std::array<std::int64_t, 2>* most = nullptr) {
    using qw::detail::float_bits;
    const std::int32_t rows = w.weight.n, stages = x.k / kStage;
    std::vector<float> out(static_cast<std::size_t>(x.tokens) * rows);
    std::vector<std::array<std::int32_t, 2>> sums(static_cast<std::size_t>(x.tokens));
    std::vector<std::array<std::int64_t, 2>> sizes(static_cast<std::size_t>(x.tokens));
    const auto integer = [](float v) {
        return static_cast<std::int32_t>(float_bits(v) - float_bits(kRound));
    };
    const auto joined = [](int high, int low) {
        return std::fma(static_cast<float>(high), 256.0F, static_cast<float>(low));
    };
    for (std::int32_t r = 0; r < rows; ++r) {
        std::fill(sums.begin(), sums.end(), std::array<std::int32_t, 2>{});
        std::fill(sizes.begin(), sizes.end(), std::array<std::int64_t, 2>{});
        for (std::int32_t s = 0; s < stages; ++s) {
            const Superblock b = superblock(w, r, s);
            for (std::int32_t t = 0; t < x.tokens; ++t) {
                const float unit = x.units[t];
                if (!(unit > 0.0F)) continue; // a NaN's outputs are NaNs
                const std::size_t at = (static_cast<std::size_t>(t) * stages + s) * kStage;
                float c              = 0.0F;
                int h = 0, l = 0, min_h = 0, min_l = 0, block_h = 0, block_l = 0;
                for (int g = 0; g < 16; ++g) {
                    int dot_h = 0, dot_l = 0, sum_h = 0, sum_l = 0;
                    for (int i = 16 * g; i < 16 * g + 16; ++i) {
                        dot_h += b.codes[i] * x.high[at + i];
                        dot_l += b.codes[i] * x.low[at + i];
                        sum_h += x.high[at + i];
                        sum_l += x.low[at + i];
                    }
                    h += b.scales[g] * dot_h;
                    l += b.scales[g] * dot_l;
                    min_h += b.mins[g] * sum_h;
                    min_l += b.mins[g] * sum_l;
                    block_h += dot_h;
                    block_l += dot_l;
                    if (g % 2 == 0) continue;
                    if (b.block_d) {
                        c = std::fma(b.d[g / 2], static_cast<float>(256 * block_h + block_l), c);
                    }
                    block_h = block_l = 0;
                }
                if (!b.block_d) {
                    c = std::fma(b.d[0], joined(h, l), -b.dmin * joined(min_h, min_l));
                }
                const float scale = x.scales[static_cast<std::size_t>(t) * stages + s] / unit;
                const float whole = std::fma(c, scale, kRound);
                const float rest  = std::fma(c, scale, kRound - whole);
                const std::int32_t parts[2] = {integer(whole),
                                               integer(std::fma(rest, 0x1p22F, kRound))};
                for (int i = 0; i < 2; ++i) {
                    // As the board adds: modulo 2^32.
                    sums[t][i] = static_cast<std::int32_t>(static_cast<std::uint32_t>(sums[t][i]) +
                                                           static_cast<std::uint32_t>(parts[i]));
                    sizes[t][i] += std::abs(static_cast<std::int64_t>(parts[i]));
                }
            }
        }
        for (std::int32_t t = 0; t < x.tokens; ++t) {
            out[static_cast<std::size_t>(t) * rows + r] =
                std::fma(static_cast<float>(sums[t][1]), 0x1p-22F, static_cast<float>(sums[t][0])) *
                x.units[t];
            if (most == nullptr) continue;
            for (int i = 0; i < 2; ++i) (*most)[i] = std::max((*most)[i], sizes[t][i]);
        }
    }
    return out;
}

} // namespace ninferno::test::ring_exact
