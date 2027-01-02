#pragma once

// The arithmetic of the 16-bit ring schedule (generic_ring.cuh, kRingExact) on the host, in the
// same FP32 and integer operations: the bytes a call has to give, whatever its width, its cut over
// CTAs and its board. For token t and weight row r, with W = d * scale * code - dmin * min:
//
//   S      of each superblock, its scale in units of 2^-24: the whole part of m * (2^24 / 32639),
//          and one more, m the largest |x| of its 256 values
//   q      the low 16 bits of fma(x, 2^24 / S, 1.5 x 2^23), 256 h + l with h and l of int8
//   H, L   a superblock's sums of scale * code * h and of scale * code * l, int32
//   MH, ML its sums of min * h and of min * l
//   c      fma(64 d, fma(H, 256, L), -64 dmin * fma(MH, 256, ML)); where a block has a d of its
//          own, fma(d_b, 256 h_b + l_b, c) from block to block, h_b and l_b the block's sums, and
//          64 times the last; and so from group to group of 16 values where a group has
//   value  the int64 sum of rint(c) * S over the superblocks, 2^32 u + v with v an int32, as
//          fma(u, 4, 2^-30 v); of 2^51 and more a NaN
//
// NaNs are the values of a token with an |x| of kValueLimit or more, an infinity or a NaN, a value
// with a |c| of 2^31 and one whose parts rint(c) * S have 2^62 or more between them, their signs
// aside. No order of additions is in it: the sums are of integers. A call may give a NaN too:
//   `loose`    where the parts have 2^51 or more between them and more than one CTA adds them up;
//   `bounded`  whatever the CTAs, in any row of a token that has a |c| of 2^31 in one, or in one a
//              largest |c| that times the largest S is past 2^62 for all the superblocks. A CTA
//              goes by these, for two rows at once, and knows no more: parts that cancel, or of
//              which one is large, may have less than 2^62 between them.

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
    // NVFP4: a scale of its own for each 16 values, and d is not used.
    std::array<float, 16> group_d{};
    bool grouped = false;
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
    case QType::Q4_G64_FP16: // a d for two blocks
        b.block_d = true;
        b.scales.fill(1);
        for (int j = 0; j < 8; ++j) b.d[j] = 0.0625F * half(scale_at + (at * 4 + j / 2) * 2);
        break;
    case QType::U4_G32_ZP_FP16: // the codes less their group's zero
    case QType::U4_G128_ZP_FP16:
        b.block_d = true;
        b.scales.fill(1);
        for (int j = 0; j < 8; ++j) {
            const int blocks = format_facts(q).u4_zp_group / 32;
            b.d[j]           = half(scale_at + (at * (8 / blocks) + j / blocks) * 2);
        }
        break;
    case QType::NVFP4: { // twice the E2M1 codes, of half the E4M3 scale over the row's divisor
        b.grouped             = true;
        const float half_unit = 0.5F * (1.0F / w.weight.weight_scale_divisor);
        for (int g = 0; g < 16; ++g) {
            const std::size_t tile =
                static_cast<std::size_t>(row / 128) * (w.weight.k / 64) + s * 4 + g / 4;
            const std::uint8_t e4m3 =
                raw[scale_at + tile * 512 + row % 32 * 16 + row % 128 / 32 * 4 + g % 4];
            b.group_d[g] = static_cast<float>(qw::detail::decode_e4m3fn(e4m3)) * half_unit;
        }
        break;
    }
    default:
        throw std::invalid_argument("exact ring reference: a format without a ring codec");
    }
    for (int i = 0; i < kStage; ++i) {
        if (q == QType::Q8_G32_FP16) {
            b.codes[i] = static_cast<std::int8_t>(raw[at * kStage + i]);
            continue;
        }
        const double unit  = b.grouped ? static_cast<double>(b.group_d[i / 16])
                                       : static_cast<double>(b.d[i / 32]) * b.scales[i / 16];
        const double value = qw::logical_weight_fp64(w, row, s * kStage + i) +
                             static_cast<double>(b.dmin) * b.mins[i / 16];
        b.codes[i] = static_cast<std::int8_t>(unit == 0.0 ? 0L : std::lrint(value / unit));
    }
    return b;
}

// The activation [tokens, K] in codes and a scale a superblock, negative for one without.
struct Activation {
    std::int32_t k = 0, tokens = 0;
    std::vector<std::int16_t> high, low;
    std::vector<std::int32_t> scales;
};

inline constexpr float kValueLimit = 4.0e6F;

inline Activation quantize(const std::vector<std::uint16_t>& x, std::int32_t k,
                           std::int32_t tokens) {
    using qw::detail::float_bits;
    Activation a{.k = k, .tokens = tokens};
    a.high.resize(x.size());
    a.low.resize(x.size());
    a.scales.resize(x.size() / kStage);
    for (std::size_t s = 0; s < a.scales.size(); ++s) {
        const std::size_t from = s * kStage;
        std::uint32_t m        = 0;
        for (int i = 0; i < kStage; ++i) {
            m = std::max(m, static_cast<std::uint32_t>(x[from + i] & 0x7fffU) << 16);
        }
        const float largest = qw::detail::bits_float(m);
        const bool holds    = largest < kValueLimit;
        const std::int32_t scale =
            holds ? static_cast<std::int32_t>(largest * (0x1p24F / 32639.0F)) + 1
                  : std::numeric_limits<std::int32_t>::min();
        const float inverse = holds ? 0x1p24F / static_cast<float>(scale) : 0.0F;
        for (int i = 0; i < kStage; ++i) {
            const std::uint32_t q =
                float_bits(std::fma(qw::detail::bf16_to_f32(x[from + i]), inverse, kRound));
            a.low[from + i]  = static_cast<std::int8_t>(q & 255U);
            a.high[from + i] = static_cast<std::int8_t>(((q + 128U) >> 8) & 255U);
        }
        a.scales[s] = scale;
    }
    return a;
}

// The values [tokens, rows] before the epilogue, and which of them are loose and bounded.
struct Values {
    std::vector<float> at;
    std::vector<bool> loose, bounded;
};

inline Values values(const qw::PackedWeight& w, const Activation& x) {
    const std::int32_t rows = w.weight.n, stages = x.k / kStage;
    const auto tokens = static_cast<std::size_t>(x.tokens);
    Values out;
    out.at.resize(tokens * rows);
    out.loose.resize(out.at.size());
    out.bounded.resize(out.at.size());
    std::vector<std::uint64_t> sums(tokens); // modulo 2^64: the sums where `sizes` are below 2^62
    std::vector<double> sizes(tokens);
    std::vector<float> most_dot(tokens), most_scale(tokens);
    std::vector<bool> spoiled(tokens), past(tokens);
    for (std::size_t s = 0; s < x.scales.size(); ++s) {
        const std::size_t t = s / stages;
        if (x.scales[s] < 0) spoiled[t] = true;
        most_scale[t] = std::max(most_scale[t], static_cast<float>(x.scales[s]));
    }
    const auto joined = [](int high, int low) {
        return std::fma(static_cast<float>(high), 256.0F, static_cast<float>(low));
    };
    for (std::int32_t r = 0; r < rows; ++r) {
        std::fill(sums.begin(), sums.end(), 0);
        std::fill(sizes.begin(), sizes.end(), 0.0);
        std::fill(most_dot.begin(), most_dot.end(), 0.0F);
        for (std::int32_t s = 0; s < stages; ++s) {
            const Superblock b = superblock(w, r, s);
            for (std::int32_t t = 0; t < x.tokens; ++t) {
                if (spoiled[t]) continue;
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
                    if (b.grouped) {
                        c = std::fma(b.group_d[g], static_cast<float>(256 * dot_h + dot_l), c);
                        continue;
                    }
                    if (g % 2 == 0) continue;
                    if (b.block_d) {
                        c = std::fma(b.d[g / 2], static_cast<float>(256 * block_h + block_l), c);
                    }
                    block_h = block_l = 0;
                }
                c           = b.block_d || b.grouped ? 64.0F * c
                                                     : std::fma(64.0F * b.d[0], joined(h, l),
                                                                -64.0F * b.dmin * joined(min_h, min_l));
                most_dot[t] = std::max(most_dot[t], std::fabs(c));
                if (most_dot[t] >= 0x1p31F) continue; // a NaN already
                const std::int64_t part = static_cast<std::int64_t>(std::nearbyint(c)) *
                                          x.scales[static_cast<std::size_t>(t) * stages + s];
                sums[t] += static_cast<std::uint64_t>(part);
                sizes[t] += std::fabs(static_cast<double>(part));
            }
        }
        for (std::int32_t t = 0; t < x.tokens; ++t) {
            const auto sum       = static_cast<std::int64_t>(sums[t]);
            const std::size_t at = static_cast<std::size_t>(t) * rows + r;
            const bool holds     = !spoiled[t] && most_dot[t] < 0x1p31F && sizes[t] < 0x1p62 &&
                               std::fabs(static_cast<double>(sum)) < 0x1p51;
            const auto low  = static_cast<std::int32_t>(sums[t]);
            const auto high = static_cast<std::int32_t>(holds ? (sum - low) >> 32 : 0);
            out.at[at] =
                holds ? std::fma(static_cast<float>(high), 4.0F, static_cast<float>(low) * 0x1p-30F)
                      : std::numeric_limits<float>::quiet_NaN();
            out.loose[at] = sizes[t] >= 0x1p51;
            // By half of the 2^62: a CTA's product is a rounded one.
            past[t] = past[t] || most_dot[t] >= 0x1p31F ||
                      static_cast<double>(most_dot[t]) * most_scale[t] * stages >= 0x1p61;
        }
    }
    for (std::size_t i = 0; i < out.bounded.size(); ++i) out.bounded[i] = past[i / rows];
    return out;
}

} // namespace ninferno::test::ring_exact
